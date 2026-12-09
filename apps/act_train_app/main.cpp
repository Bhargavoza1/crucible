// act_train_app (Phase 13): ACT (temper/act/act_policy.h: ResNet-18 + CVAE + DETR
// transformer, action chunks) trained in the engine from record_app's demo files. No
// Python except the one-time ResNet-18 weight export:
//
//   python ../tools/act_export_resnet18.py runs/resnet18_imagenet.ckpt
//   ./apps/act_train_app --demos demos/openarm_handover.bin --backbone runs/resnet18_imagenet.ckpt
//       --out runs/ho_act.act         (one line)
//   ./apps/vla_eval_app --task openarm_handover --act runs/ho_act.act --eval_envs 500       (closed loop)
//
// Data (apps/act_train_app/act_data.h): the task, image size and frame rate come from the demo
// files (--demos a.bin[,b.bin ...], all of one task); the expert's successful episodes;
// held out: the first file's episodes i % --val_every (50) == 0, of which the first
// --val_episodes (20) are scored after each epoch. A frame: the --cameras (default the
// task's student cameras: 0,1,3 for the OpenArm two-hand tasks) images, the state (the
// task's first state numbers of obs; the joint velocities left out unless --velocity
// true: ACT uses joint positions), the label: the expert's next --chunk (50) actions.
// Read --pool (32) episodes at a time on --threads (8) threads, one group ahead.
//
// Model (ACT's defaults): --dim 512, --heads 8, --ff 3200, --enc_layers 4, --dec_layers 1,
// --cvae_layers 4, --latent 32. Loss: L1 + --kl_weight (10) KL. AdamW (weight decay
// --weight_decay 1e-4): --lr (1e-4) for the transformer and heads, --lr_backbone (1e-5)
// for ResNet-18 (0: frozen, faster); --max_grad (0 = off) clips the gradient norm;
// --batch (64), --epochs (10), random image shifts of up to --shift (4) pixels (DrQ;
// 0 = off), --seed (1). --init FILE: go on from an act checkpoint (its config, cameras
// and state normalization; a new optimizer).
//
// Writes --out (runs/act.act) after every epoch (with --keep_epochs true also
// <out without .act>_e<N>.act) and <out without .act>_metrics.json. Each epoch's held-out
// numbers (z = 0, as when running): the L1 of the whole chunk and of its first action,
// and how often the first action's grippers have the expert's sign.
// --check FILE: no training; the model (new, or --init's) and 4 held-out frames with
// its answers (running: z = 0; training: the CVAE with fixed eps, and the KL) to FILE, for
// tools/act_check_torch.py: the same network built from torch's own layers must give
// the same numbers.
// Options: demos, backbone, out, init, cameras, chunk, dim, heads, ff, enc_layers,
// dec_layers, cvae_layers, latent, kl_weight, batch, lr, lr_backbone, weight_decay,
// max_grad, epochs, shift, val_every, val_episodes, max_episodes, pool, threads, seed,
// log_every, velocity, keep_epochs, check.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "act_train_app/act_data.h"
#include "common/vision_task.h"
#include "forge/util/config.h"
#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/act/act_ops.h"
#include "temper/act/act_policy.h"
#include "temper/common/checkpoint.h"
#include "temper/optim/adam.h"

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(item);
    return out;
}

std::vector<int> split_ints(const std::string& s) {
    std::vector<int> out;
    for (const auto& x : split(s)) out.push_back(std::stoi(x));
    return out;
}

std::string stem(const std::string& p, const char* ext) {
    const size_t n = std::strlen(ext);
    return p.size() > n && p.compare(p.size() - n, n, ext) == 0 ? p.substr(0, p.size() - n) : p;
}

struct Metrics {
    double l1 = 0, l1_first = 0, grip_right = 0;
};

// Held-out frames, z = 0 (as when running).
Metrics evaluate(temper::ActPolicy& pol, const act_train_app::Group& v, const pipeline::VisionTask& task, int B,
                 forge::DeviceBuffer<float>& dstate, forge::DeviceBuffer<uint8_t>& dimg, cudaStream_t s) {
    const temper::ActConfig& k = pol.config();
    const int S = k.state_dim, X = k.xdim(), A = k.act;
    const size_t fb = size_t(k.cams) * k.size * k.size * 3;
    std::vector<float> pred(size_t(B) * X);
    Metrics m;
    double grips = 0;
    for (size_t r0 = 0; r0 < v.n; r0 += size_t(B)) {
        const int n = int(std::min<size_t>(size_t(B), v.n - r0));
        CUDA_CHECK(cudaMemcpyAsync(dstate.data(), v.state.data() + r0 * S, size_t(n) * S * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dimg.data(), v.images.data() + r0 * fb, size_t(n) * fb, cudaMemcpyHostToDevice, s));
        const float* y = pol.predict(dstate.data(), dimg.data(), n, s);
        CUDA_CHECK(cudaMemcpyAsync(pred.data(), y, size_t(n) * X * 4, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int i = 0; i < n; ++i) {
            const float* p = pred.data() + size_t(i) * X;
            const float* t = v.label.data() + (r0 + size_t(i)) * X;
            for (int j = 0; j < X; ++j) m.l1 += std::fabs(double(p[j]) - t[j]);
            for (int j = 0; j < A; ++j) m.l1_first += std::fabs(double(p[j]) - t[j]);
            for (int gcol : task.grips) {
                grips += 1;
                m.grip_right += (p[gcol] > 0.0f) == (t[gcol] > 0.0f);
            }
        }
    }
    m.l1 /= double(v.n) * X;
    m.l1_first /= double(v.n) * A;
    m.grip_right /= std::max(1.0, grips);
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        forge::Config cfg = forge::Config::from_cli(argc, argv);
        const std::vector<std::string> demos = split(cfg.get_string("demos", ""));
        const std::string backbone = cfg.get_string("backbone", "");
        const std::string out = cfg.get_string("out", "runs/act.act"), init = cfg.get_string("init", "");
        const std::string cams_s = cfg.get_string("cameras", "");
        temper::ActConfig k;
        k.chunk = cfg.get_int("chunk", 50);
        k.dim = cfg.get_int("dim", 512);
        k.heads = cfg.get_int("heads", 8);
        k.ff = cfg.get_int("ff", 3200);
        k.enc_layers = cfg.get_int("enc_layers", 4);
        k.dec_layers = cfg.get_int("dec_layers", 1);
        k.cvae_layers = cfg.get_int("cvae_layers", 4);
        k.latent = cfg.get_int("latent", 32);
        const float kl_weight = cfg.get_float("kl_weight", 10.0f);
        const int B = cfg.get_int("batch", 64), epochs = cfg.get_int("epochs", 10), shift = cfg.get_int("shift", 4);
        const float lr = cfg.get_float("lr", 1e-4f), lr_bb = cfg.get_float("lr_backbone", 1e-5f);
        const float wd = cfg.get_float("weight_decay", 1e-4f), max_grad = cfg.get_float("max_grad", 0.0f);
        const int val_every = cfg.get_int("val_every", 50), val_episodes = cfg.get_int("val_episodes", 20);
        const int max_episodes = cfg.get_int("max_episodes", 0), pool = cfg.get_int("pool", 32);
        const int threads = cfg.get_int("threads", 8), seed = cfg.get_int("seed", 1);
        const int log_every = cfg.get_int("log_every", 200);
        const bool velocity = cfg.get_bool("velocity", false), keep_epochs = cfg.get_bool("keep_epochs", false);
        const std::string check = cfg.get_string("check", "");
        for (const auto& key : cfg.unused_keys()) std::fprintf(stderr, "warning: unknown option '%s' (typo?)\n", key.c_str());
        if (B <= 0 || epochs < 0 || shift < 0 || val_episodes <= 0) throw std::runtime_error("batch, val_episodes > 0; epochs, shift >= 0");

        // the model's config: --init's, or from the options and the demo files
        std::unique_ptr<temper::Checkpoint> init_ck;
        std::vector<int> cams;
        if (!init.empty()) {
            init_ck = std::make_unique<temper::Checkpoint>(temper::Checkpoint::load(init));
            k = temper::ActPolicy::config_from(*init_ck);
            cams = init_ck->layer_sizes.at("act.cameras");
        }
        // the task from the first file (index only its header: max_episodes 1)
        if (demos.empty()) throw std::runtime_error("--demos a.bin[,b.bin ...] is needed");
        const std::string task_name = forge::index_demo_file(demos[0], 1).task;
        const pipeline::VisionTask& task = pipeline::vision_task(task_name);
        if (cams.empty()) cams = split_ints(cams_s.empty() ? task.student_cameras : cams_s);
        if (init_ck && init_ck->task != task.name)
            throw std::runtime_error(init + ": a model for " + init_ck->task + ", the demos are " + task.name);
        const auto t_load = Clock::now();
        const act_train_app::Dataset data = act_train_app::load_dataset(demos, max_episodes, val_every, cams, task.state, k.chunk);
        k.cams = int(cams.size()), k.size = data.size, k.act = data.act, k.state_dim = task.state;
        if (init_ck) {
            const temper::ActConfig c = temper::ActPolicy::config_from(*init_ck);
            if (c.size != k.size || c.act != k.act || c.state_dim != k.state_dim)
                throw std::runtime_error(init + ": other image size, actions or state than the demos");
        }
        std::printf("act_train_app: %s, %zu demo file(s): %zu training episodes (%zu frames), %zu held out; "
                    "cameras", task.name.c_str(), demos.size(), data.train.size(), data.frames(data.train),
                    data.val.size());
        for (int c : cams) std::printf(" %d", c);
        std::printf(" at %dx%d, a frame every %d steps (indexed in %.1f s)\n", data.size, data.size, data.every,
                    since(t_load));

        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreate(&s));
        std::unique_ptr<temper::ActPolicy> pol;
        if (init_ck) {
            pol = std::make_unique<temper::ActPolicy>(*init_ck, B, true);
        } else {
            pol = std::make_unique<temper::ActPolicy>(k, cams, task.name, B, true, uint64_t(seed));
            if (backbone == "none") {
                std::printf("act_train_app: ResNet-18 from random weights (--backbone none)\n");
            } else {
                if (backbone.empty())
                    throw std::runtime_error("--backbone runs/resnet18_imagenet.ckpt (tools/act_export_resnet18.py), "
                                             "or --backbone none for random weights");
                pol->load_backbone(temper::Checkpoint::load(backbone));
            }
            std::vector<float> mean, stdev;
            act_train_app::state_stats(data, velocity, task.vel_begin, task.vel_end, mean, stdev);
            pol->set_state_norm(mean, stdev);
        }
        pol->set_train_backbone(lr_bb > 0.0f);
        std::vector<temper::Tensor*> p, g, bp, bg;
        pol->params(p, g);
        pol->backbone_params(bp, bg);
        temper::AdamOptions ao;
        ao.lr = lr;
        ao.weight_decay = wd;
        temper::Adam adam(p, g, ao);
        ao.lr = lr_bb;
        std::unique_ptr<temper::Adam> adam_bb;
        if (lr_bb > 0.0f) adam_bb = std::make_unique<temper::Adam>(bp, bg, ao);
        std::vector<temper::Tensor*> all_g = g;
        if (adam_bb) all_g.insert(all_g.end(), bg.begin(), bg.end());
        temper::GradClip clip(all_g);

        // held out: the first val_episodes held-out episodes, unpacked once
        const std::vector<act_train_app::EpisodeRef> vref(data.val.begin(),
                                                    data.val.begin() + std::min<long>(val_episodes, long(data.val.size())));
        act_train_app::Group val;
        act_train_app::unpack(data, vref, threads, val);
        const temper::ActConfig& kc = pol->config();
        std::printf("act_train_app: ACT %.1f M parameters (ResNet-18 %s), %d tokens (%d a camera), chunk %d, d %d, "
                    "%d + %d layers, CVAE %d; batch %d, lr %g, backbone lr %g; held out: %zu frames of %zu episodes\n",
                    pol->num_params() / 1e6, adam_bb ? "trained" : "frozen", pol->tokens(), pol->image_tokens(),
                    kc.chunk, kc.dim, kc.enc_layers, kc.dec_layers, kc.cvae_layers, B, lr, lr_bb, val.n, vref.size());
        std::fflush(stdout);

        const int S = kc.state_dim, X = kc.xdim(), C = kc.cams, L = kc.latent;
        const size_t fb = data.frame_bytes();
        forge::DeviceBuffer<float> dstate(size_t(B) * S), dlabel(size_t(B) * X), deps(size_t(B) * L);
        forge::DeviceBuffer<float> dgrad(size_t(B) * X), dsums(2);
        forge::DeviceBuffer<uint8_t> dimg(size_t(B) * fb);
        forge::DeviceBuffer<int> dshift(size_t(B) * C * 2);
        std::vector<float> hstate(size_t(B) * S), hlabel(size_t(B) * X), heps(size_t(B) * L);
        std::vector<uint8_t> himg(size_t(B) * fb);
        std::vector<int> hshift(size_t(B) * C * 2);
        std::mt19937_64 rng(uint64_t(seed) * 7919 + 3);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::uniform_int_distribution<int> ushift(0, 2 * shift);

        if (!check.empty()) {  // the model and its answers on 4 held-out frames (tools/act_check_torch.py)
            const int n = int(std::min<size_t>(4, std::min<size_t>(size_t(B), val.n)));
            temper::Checkpoint ck;
            pol->save(ck);
            std::vector<float> im(size_t(n) * fb), act_in(size_t(n) * X), ep(size_t(n) * L), y(size_t(n) * X);
            for (size_t i = 0; i < im.size(); ++i) im[i] = float(val.images[i]);
            std::copy(val.label.begin(), val.label.begin() + long(act_in.size()), act_in.begin());
            for (auto& z : ep) z = gauss(rng);
            ck.layer_sizes["check"] = {n};
            ck.arrays["check.images"] = im;
            ck.arrays["check.state"] = std::vector<float>(val.state.begin(), val.state.begin() + long(size_t(n) * S));
            ck.arrays["check.actions"] = act_in;
            ck.arrays["check.eps"] = ep;
            CUDA_CHECK(cudaMemcpy(dimg.data(), val.images.data(), size_t(n) * fb, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dstate.data(), val.state.data(), size_t(n) * S * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dlabel.data(), act_in.data(), act_in.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(deps.data(), ep.data(), ep.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemsetAsync(dsums.data(), 0, 2 * sizeof(float), s));
            const float* yt = pol->forward_train(dstate.data(), dimg.data(), nullptr, 0, dlabel.data(), deps.data(), n,
                                                 dsums.data() + 1, s);
            CUDA_CHECK(cudaMemcpyAsync(y.data(), yt, y.size() * 4, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            ck.arrays["check.train"] = y;
            ck.arrays["check.kl"] = {dsums.download()[1]};
            const float* yp = pol->predict(dstate.data(), dimg.data(), n, s);
            CUDA_CHECK(cudaMemcpyAsync(y.data(), yp, y.size() * 4, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            ck.arrays["check.predict"] = y;
            ck.save(check);
            std::printf("act_train_app: wrote %s (the model and its answers on %d held-out frames); now:\n"
                        "  python ../tools/act_check_torch.py %s\n", check.c_str(), n, check.c_str());
            return 0;
        }
        const std::string base = stem(out, ".act");
        std::string metrics = "[";
        auto save = [&](int epoch, const Metrics& m) {
            temper::Checkpoint ck;
            pol->save(ck);
            ck.iteration = epoch;
            ck.seed = uint64_t(seed);
            ck.optimizer_steps = adam.steps();
            ck.save(out);
            if (keep_epochs) ck.save(base + "_e" + std::to_string(epoch) + ".act");
            char line[256];
            std::snprintf(line, sizeof(line), "%s{\"epoch\": %d, \"val_l1\": %.6f, \"val_l1_first\": %.6f, \"val_grip_right\": %.5f}",
                          metrics.size() > 1 ? ", " : "", epoch, m.l1, m.l1_first, m.grip_right);
            metrics += line;
            std::ofstream(base + "_metrics.json") << metrics << "]\n";
        };
        auto report = [&](int epoch, double secs) {
            const Metrics m = evaluate(*pol, val, task, B, dstate, dimg, s);
            std::printf("epoch %3d: held out L1 %.4f (first action %.4f), grippers right %.1f%% | %.0f s\n", epoch, m.l1,
                        m.l1_first, 100.0 * m.grip_right, secs);
            std::fflush(stdout);
            return m;
        };
        if (epochs == 0) {
            report(0, 0.0);
            return 0;
        }
        report(0, 0.0);
        act_train_app::Loader loader(data, pool, threads, uint64_t(seed));
        long long step = 0;
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            const auto t0 = Clock::now();
            auto tl = Clock::now();
            double sum_l1 = 0, sum_kl = 0, wait = 0;
            int n_log = 0;
            loader.start_epoch(epoch);
            for (;;) {
                const auto tw = Clock::now();
                std::unique_ptr<act_train_app::Group> grp = loader.next();
                wait += since(tw);
                if (!grp) break;
                std::vector<size_t> perm(grp->n);
                std::iota(perm.begin(), perm.end(), size_t(0));
                std::shuffle(perm.begin(), perm.end(), rng);
                for (size_t b0 = 0; b0 + size_t(B) <= grp->n; b0 += size_t(B)) {  // full batches (the rest: dropped)
                    for (int i = 0; i < B; ++i) {
                        const size_t r = perm[b0 + size_t(i)];
                        std::memcpy(himg.data() + size_t(i) * fb, grp->images.data() + r * fb, fb);
                        std::memcpy(hstate.data() + size_t(i) * S, grp->state.data() + r * S, size_t(S) * 4);
                        std::memcpy(hlabel.data() + size_t(i) * X, grp->label.data() + r * X, size_t(X) * 4);
                    }
                    for (auto& z : heps) z = gauss(rng);
                    for (auto& z : hshift) z = ushift(rng);
                    dimg.upload(himg);
                    dstate.upload(hstate);
                    dlabel.upload(hlabel);
                    deps.upload(heps);
                    if (shift > 0) dshift.upload(hshift);
                    CUDA_CHECK(cudaMemsetAsync(dsums.data(), 0, 2 * sizeof(float), s));
                    const float* pred = pol->forward_train(dstate.data(), dimg.data(), shift > 0 ? dshift.data() : nullptr,
                                                           shift, dlabel.data(), deps.data(), B, dsums.data() + 1, s);
                    temper::act::l1_loss(pred, dlabel.data(), B * X, dgrad.data(), dsums.data(), s);
                    pol->backward(dgrad.data(), kl_weight, s);
                    const float* scale = nullptr;
                    if (max_grad > 0.0f) {
                        clip.compute(max_grad, s);
                        scale = clip.scale();
                    }
                    adam.step(s, scale);
                    if (adam_bb) adam_bb->step(s, scale);
                    float sums[2];
                    CUDA_CHECK(cudaMemcpyAsync(sums, dsums.data(), sizeof(sums), cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    if (!std::isfinite(sums[0]) || !std::isfinite(sums[1]))
                        throw std::runtime_error("the loss is not finite at step " + std::to_string(step + 1) +
                                                 " (lower --lr, or --max_grad 1)");
                    sum_l1 += sums[0], sum_kl += sums[1];
                    ++n_log;
                    if (++step == 1) {
                        size_t free_b = 0, total_b = 0;
                        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                        std::printf("act_train_app: GPU memory in use %.2f of %.2f GB\n", (total_b - free_b) / 1e9,
                                    total_b / 1e9);
                    }
                    if (log_every > 0 && step % log_every == 0) {
                        const double dt = since(tl);
                        std::printf("  step %7lld (epoch %d): L1 %.4f, KL %.3f | %.1f steps/s, %.0f frames/s "
                                    "(waited for data %.1f s)\n",
                                    step, epoch, sum_l1 / n_log, sum_kl / n_log, n_log / dt, n_log * B / dt, wait);
                        std::fflush(stdout);
                        sum_l1 = sum_kl = wait = 0;
                        n_log = 0;
                        tl = Clock::now();
                    }
                }
            }
            save(epoch, report(epoch, since(t0)));
        }
        std::printf("act_train_app: wrote %s\n", out.c_str());
        CUDA_CHECK(cudaStreamDestroy(s));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "act_train_app: error: %s\n", e.what());
        return 1;
    }
}
