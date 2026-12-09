// vla_rl_finetune_app (Phase 12): RL fine-tuning of the OpenArm VLA in the engine, by ReinFlow
// (temper/vla/reinflow.h) and PPO. No Python: the VLA runs on temper (VlaPolicy), its
// weights from tools/vla_export_temper.py:
//
//   python ../tools/vla_export_temper.py runs/ho_vla_st_e20.pt runs/ho_vla_st_e20.vla
//   ./apps/vla_rl_finetune_app --load runs/ho_vla_st_e20.vla --out runs/ho_vla_rl.vla
//   ./apps/vla_rl_finetune_app --load runs/ho_vla_rl.vla --iters 0 --eval_envs 500     # eval only
//   ./apps/vla_eval_app --task openarm_handover --vla runs/ho_vla_rl_best.vla --flow_steps 4
//
// The task is the checkpoint's (openarm_pick_place, openarm_stack, openarm_handover).
// The policy: a decision every --exec (4) steps with fresh camera images; the VLA's
// frozen encoders turn images + state into cond; the flow runs --steps (4) Euler steps
// from noise, each with Gaussian noise of a learned size (the noise net, sigma in
// [--sigma_min 0.01, --sigma_max 0.10], start --sigma_init 0.04): an exact
// log-likelihood of the chain, so PPO can train the velocity net and the noise net.
// The robot runs the first exec actions of the chunk. The evaluation runs the plain
// flow (no noise net, --steps steps), fresh start noise each decision: as vla_eval_app --vla.
// The critic: an MLP 256-256 on the whole obs and the episode time (rl_finetune_app's).
// Each iteration: a rollout of --horizon (16) decisions in --envs (256) envs (the envs
// keep running between iterations; a decision's reward is the sum of its steps'; an
// episode that ends inside a decision ends the decision there, and the rest of its steps
// hold the new episode's arms still: rl_finetune_app's rule), GAE (gamma --gamma 0.99 per step,
// gamma^exec per decision; lambda --lambda 0.95), then --epochs (4) passes over shuffled
// minibatches of --minibatch (1024) decisions: PPO's clipped loss (clip --clip 0.2) on
// the chains' log-likelihood; the velocity net's Adam lr --lr (3e-6: log pi is very
// sensitive to it, sigma is small), the noise net's
// --noise_lr (1e-4), the gradient norm clipped at --max_grad (0.5); a pass stops early
// when the mean KL passes 1.5 --target_kl (0.02). The critic: its own Adam (--critic_lr
// 3e-4), every pass. The first --critic_warmup (10) iterations train only the critic.
// Every --eval_every (10) iterations, at the start and at the end: --eval_envs (500)
// episodes from the test starts (--eval_seed 1000, as vla_eval_app); --out is written then
// (a VLA checkpoint: vla_eval_app --vla reads it; the noise net is in it too, for --load to
// go on), and <out without .vla>_best.vla when the eval is the best so far.
// Options: load, out, envs, horizon, iters, epochs, minibatch, lr, noise_lr, critic_lr,
// gamma, lambda, clip, target_kl, max_grad, critic_warmup, steps, exec, sigma_min,
// sigma_max, sigma_init, eval_every, eval_envs, eval_seed, seed, backend.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "common/vision_task.h"
#include "forge/env/env.h"
#include "forge/util/config.h"
#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/algos/ppo/ppo_math.h"
#include "temper/common/checkpoint.h"
#include "temper/nn/mlp.h"
#include "temper/optim/adam.h"
#include "temper/vla/reinflow.h"
#include "temper/vla/vla_ops.h"
#include "temper/vla/vla_policy.h"

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
const pipeline::VisionTask* task = nullptr;

// The VLA's camera images of all envs: [N][cams][S][S][3], the copy out of the atlas
// on all CPU threads.
std::unique_ptr<pipeline::CameraRig> square_rig(const forge::RobotModel& m, int N, int size) {
    if (!task->square())
        throw std::runtime_error("vla_rl_finetune_app: the VLA takes square images; " + task->name +
                                 "'s cameras are not square (p15j's real cameras)");
    return task->make_rig(m, N, task->image_sizes(size));
}
struct Eyes {
    std::unique_ptr<pipeline::CameraRig> rig;
    std::vector<int> cams;
    size_t one;
    int threads;
    Eyes(const forge::RobotModel& m, int N, int size, const std::vector<int>& c)
        : rig(square_rig(m, N, size)), cams(c), one(size_t(size) * size * 3),
          threads(std::max(1, std::min({int(std::thread::hardware_concurrency()), 32, N}))) {}
    void look(const forge::Env::HostCopy& h, int N, int D, uint8_t* img) {
        rig->render(h, D);
        const size_t C = cams.size();
        auto work = [&](int k) {
            for (int e = int(int64_t(N) * k / threads); e < int(int64_t(N) * (k + 1) / threads); ++e)
                for (size_t j = 0; j < C; ++j) rig->camera().copy_rgb(e, cams[j], img + (size_t(e) * C + j) * one);
        };
        std::vector<std::thread> pool;
        for (int k = 1; k < threads; ++k) pool.emplace_back(work, k);
        work(0);
        for (auto& t : pool) t.join();
    }
};

void copy_state(const float* obs, int D, int N, float* out) {
    for (int e = 0; e < N; ++e)
        std::copy(obs + size_t(e) * D, obs + size_t(e) * D + task->state, out + size_t(e) * task->state);
}

struct EvalResult {
    int episodes = 0, done = 0;
    double steps_done = 0, seconds = 0;
};

// Every env runs one episode from its start; the plain flow with 'steps' Euler steps.
EvalResult evaluate(temper::VlaPolicy& vla, int steps, int exec, uint64_t seed, int envs, forge::EnvBackend backend,
                    uint64_t rng_seed) {
    auto env = forge::make_env(task->env_options(envs, seed, backend));
    const int N = env->num_envs(), D = env->obs_dim(), A = task->act, X = vla.config().xdim();
    const bool gpu = backend == forge::EnvBackend::kGpu;
    Eyes eyes(env->model(), N, vla.config().size, vla.cameras());
    std::vector<uint8_t> img(size_t(N) * eyes.cams.size() * eyes.one);
    std::vector<float> st(size_t(N) * task->state), noise(size_t(N) * X), plan(size_t(N) * X), act(size_t(N) * A);
    forge::DeviceBuffer<float> dst(st.size()), dnoise(noise.size()), dact(gpu ? act.size() : 0);
    forge::DeviceBuffer<uint8_t> dimg(img.size());
    std::mt19937_64 rng(rng_seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<char> ended(N, 0);
    EvalResult r;
    const auto t0 = Clock::now();
    forge::Env::HostCopy h;
    env->download(h);
    for (int t = 0; r.episodes < N && t < 2 * task->max_steps; ++t) {
        const int k = t % exec;
        if (k == 0) {
            eyes.look(h, N, D, img.data());
            copy_state(h.obs.data(), D, N, st.data());
            for (auto& z : noise) z = gauss(rng);
            dimg.upload(img), dst.upload(st), dnoise.upload(noise);
            const float* y = vla.sample(dst.data(), dimg.data(), dnoise.data(), N, steps, nullptr);
            CUDA_CHECK(cudaMemcpy(plan.data(), y, plan.size() * 4, cudaMemcpyDeviceToHost));
        }
        for (int e = 0; e < N; ++e)
            std::copy(plan.begin() + size_t(e) * X + size_t(k) * A, plan.begin() + size_t(e) * X + size_t(k + 1) * A,
                      act.begin() + size_t(e) * A);
        if (gpu) {
            dact.upload(act);
            env->step(dact.data());
        } else {
            env->step(act.data());
        }
        env->download(h);
        for (int e = 0; e < N; ++e) {
            if (ended[e] || !(h.terminated[e] || h.truncated[e])) continue;
            ended[e] = 1;
            ++r.episodes;
            if (task->done_ok(h.final_obs.data() + size_t(e) * D, h.terminated[e] != 0)) {
                ++r.done;
                r.steps_done += t + 1;
            }
        }
    }
    r.seconds = since(t0);
    return r;
}

void print_eval(const char* who, const EvalResult& r) {
    std::printf("%s: done (%s) %d / %d (%.1f%%), mean %.0f steps (%.1f s)\n", who, task->done_text.c_str(), r.done,
                r.episodes, 100.0 * r.done / std::max(1, r.episodes), r.steps_done / std::max(1, r.done), r.seconds);
    std::fflush(stdout);
}

// The loaded checkpoint with the trained velocity net and the noise net: a VLA file
// (vla_eval_app --vla, vla_rl_finetune_app --load); the export's test data is dropped (it was for the
// weights before fine-tuning).
void save(const temper::Checkpoint& base, temper::VlaPolicy& vla, temper::ReinFlow& rf, int iter,
          const std::string& path) {
    temper::Checkpoint k = base;
    for (auto it = k.arrays.begin(); it != k.arrays.end();)
        it = it->first.rfind("vla.test.", 0) == 0 ? k.arrays.erase(it) : std::next(it);
    k.layer_sizes.erase("vla.test");
    vla.save_velocity(k);
    rf.save(k);
    k.iteration = iter;
    k.save(path);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        forge::Config cfg = forge::Config::from_cli(argc, argv);
        const std::string load = cfg.get_string("load", "");
        if (load.empty()) throw std::runtime_error("--load <file.vla> (tools/vla_export_temper.py) is needed");
        const size_t dot = load.rfind(".vla");
        const std::string stem = dot == std::string::npos ? load : load.substr(0, dot);
        const std::string out = cfg.get_string("out", stem + "_rl.vla");
        const int N = cfg.get_int("envs", 256), T = cfg.get_int("horizon", 16), iters = cfg.get_int("iters", 200);
        const int epochs = cfg.get_int("epochs", 4), Bm = cfg.get_int("minibatch", 1024);
        const float lr = cfg.get_float("lr", 3e-6f), noise_lr = cfg.get_float("noise_lr", 1e-4f);
        const float critic_lr = cfg.get_float("critic_lr", 3e-4f);
        const float gamma_step = cfg.get_float("gamma", 0.99f), lambda = cfg.get_float("lambda", 0.95f);
        const float clip_eps = cfg.get_float("clip", 0.2f), target_kl = cfg.get_float("target_kl", 0.02f);
        const float max_grad = cfg.get_float("max_grad", 0.5f);
        const int critic_warmup = cfg.get_int("critic_warmup", 10);
        const int K = cfg.get_int("steps", 4), exec = cfg.get_int("exec", 4);
        temper::ReinFlowOptions ro;
        ro.steps = K;
        ro.sigma_min = cfg.get_float("sigma_min", 0.01f);
        ro.sigma_max = cfg.get_float("sigma_max", 0.10f);
        ro.sigma_init = cfg.get_float("sigma_init", 0.04f);
        const int eval_every = cfg.get_int("eval_every", 10), eval_envs = cfg.get_int("eval_envs", 500);
        const int eval_seed = cfg.get_int("eval_seed", 1000), seed = cfg.get_int("seed", 1);
        const std::string backend_s = cfg.get_string("backend", "gpu");
        for (const auto& k : cfg.unused_keys()) std::fprintf(stderr, "warning: unknown option '%s' (typo?)\n", k.c_str());
        if (backend_s != "gpu" && backend_s != "cpu") throw std::runtime_error("backend must be gpu or cpu");
        const forge::EnvBackend backend = backend_s == "gpu" ? forge::EnvBackend::kGpu : forge::EnvBackend::kCpu;
        const bool gpu = backend == forge::EnvBackend::kGpu;

        const temper::Checkpoint ck = temper::Checkpoint::load(load);
        task = pipeline::find_vision_task(ck.task);
        if (!task) throw std::runtime_error(load + ": task '" + ck.task + "' is not a vision task");
        if (!task->make_rig) throw std::runtime_error("this build has no cameras");
        const int maxb = std::max({N, Bm, eval_envs});
        temper::VlaPolicy vla(ck, maxb);
        const temper::VlaConfig& vc = vla.config();
        if (vc.state_dim != task->state || vc.act != task->act)
            throw std::runtime_error(load + ": not a " + task->name + " VLA (state or action size)");
        if (exec < 1 || exec > vc.chunk) throw std::runtime_error("exec must be 1 .. the chunk");
        temper::ReinFlow rf(vla, std::max(N, Bm), ro, uint64_t(seed));
        if (ck.layer_sizes.count("reinflow")) {
            rf.load(ck);
            std::printf("vla_rl_finetune_app: the noise net from %s (going on)\n", load.c_str());
        }
        const int X = vc.xdim(), CD = vla.cond_dim(), CI = task->critic(), A = task->act;
        const int XS = (K + 1) * X;
        const float gamma = std::pow(gamma_step, float(exec));
        std::printf("vla_rl_finetune_app: %s VLA %s (cameras", task->name.c_str(), load.c_str());
        for (int c : vla.cameras()) std::printf(" %d", c);
        std::printf(" at %dx%d, chunk %d x %d, runs %d of each), ReinFlow %d steps, sigma %.3f .. %.3f; %d envs x %d "
                    "decisions per iteration, minibatch %d, lr %.1e / noise %.1e, %.2f M parameters\n",
                    vc.size, vc.size, vc.chunk, vc.act, exec, K, ro.sigma_min, ro.sigma_max, N, T, Bm, double(lr),
                    double(noise_lr), double(vla.num_params()) / 1e6);
        std::fflush(stdout);

        double best = -1.0;
        auto run_eval = [&](int iter) {
            if (eval_envs <= 0) return;
            const EvalResult r = evaluate(vla, K, exec, uint64_t(eval_seed), eval_envs, backend, uint64_t(seed));
            char who[64];
            std::snprintf(who, sizeof(who), "eval after %d iterations", iter);
            print_eval(who, r);
            const double rate = double(r.done) / std::max(1, r.episodes);
            if (iter > 0) save(ck, vla, rf, iter, out);
            if (rate > best) {
                best = rate;
                if (iter > 0) {
                    const size_t d = out.rfind(".vla");
                    const std::string bp = (d == std::string::npos ? out : out.substr(0, d)) + "_best.vla";
                    save(ck, vla, rf, iter, bp);
                    std::printf("  best so far: wrote %s\n", bp.c_str());
                }
            }
        };
        run_eval(0);
        if (iters <= 0) return 0;

        // ---- training setup ----
        auto env = forge::make_env(task->env_options(N, uint64_t(seed), backend));
        const int D = env->obs_dim();
        if (env->act_dim() != A || D != task->obs) throw std::runtime_error("env sizes do not match the task");
        Eyes eyes(env->model(), N, vc.size, vla.cameras());
        temper::Mlp critic({CI, 256, 256, 1}, std::max(N, Bm), uint64_t(seed) * 77 + 5);
        critic.init_orthogonal(1.0f, uint64_t(seed) * 77 + 6);
        std::vector<temper::Tensor*> P, G, Pv, Gv, Pn, Gn, Pc, Gc;
        rf.params(P, G);
        {
            std::vector<temper::Tensor*> vp, vg;
            vla.velocity_net().params(vp, vg);
            const size_t nv = vp.size();
            Pv.assign(P.begin(), P.begin() + long(nv)), Gv.assign(G.begin(), G.begin() + long(nv));
            Pn.assign(P.begin() + long(nv), P.end()), Gn.assign(G.begin() + long(nv), G.end());
        }
        critic.params(Pc, Gc);
        temper::AdamOptions oa, on, oc;
        oa.lr = lr, on.lr = noise_lr, oc.lr = critic_lr;
        temper::Adam adam_v(Pv, Gv, oa), adam_n(Pn, Gn, on), adam_c(Pc, Gc, oc);
        temper::GradClip clip(G), clip_c(Gc);

        const size_t R = size_t(T) * N;  // decisions per rollout, row t N + e
        forge::DeviceBuffer<float> dcond(R * CD), dxs(R * XS), dlogp(static_cast<size_t>(N)), dx0(size_t(N) * X),
            deps(size_t(N) * K * X), dst(size_t(N) * task->state), dact(gpu ? size_t(N) * A : 0);
        forge::DeviceBuffer<float> mcond(size_t(Bm) * CD), mxs(size_t(Bm) * XS), mlp(static_cast<size_t>(Bm)), mcoef(static_cast<size_t>(Bm)),
            mcobs(size_t(std::max(N, Bm)) * CI), mdv(size_t(std::max(N, Bm)));
        forge::DeviceBuffer<int> midx(static_cast<size_t>(Bm));
        forge::DeviceBuffer<uint8_t> dimg(size_t(N) * eyes.cams.size() * eyes.one);
        std::vector<uint8_t> img(dimg.size());
        std::vector<float> st(size_t(N) * task->state), x0(size_t(N) * X), eps(size_t(N) * K * X), xs(size_t(N) * XS),
            lp(static_cast<size_t>(N)), act(size_t(N) * A);
        std::vector<float> logp_old(R), cobs(R * CI), value(R), reward(R), adv(R), ret(R), last_cobs(size_t(N) * CI),
            last_value(static_cast<size_t>(N));
        std::vector<int> done(R);
        std::vector<float> cmean(static_cast<size_t>(CI), 0.0f), cstd(static_cast<size_t>(CI), 1.0f);
        bool cnorm = false;
        std::vector<int> ep_step(N, 0);
        std::vector<char> ended(N, 0);
        std::vector<double> ep_ret(N, 0.0);
        std::mt19937_64 rng(uint64_t(seed) * 1000003ull + 17);
        std::normal_distribution<float> gauss(0.0f, 1.0f);

        // critic values of n rows of raw critic obs
        auto critic_values = [&](const float* raw, size_t n, float* outv) {
            std::vector<float> c(size_t(std::max(N, Bm)) * CI);
            for (size_t s = 0; s < n; s += size_t(std::max(N, Bm))) {
                const size_t m = std::min(size_t(std::max(N, Bm)), n - s);
                for (size_t i = 0; i < m; ++i)
                    for (int j = 0; j < CI; ++j) c[i * CI + j] = (raw[(s + i) * CI + j] - cmean[j]) / cstd[j];
                CUDA_CHECK(cudaMemcpy(mcobs.data(), c.data(), m * CI * 4, cudaMemcpyHostToDevice));
                const float* v = critic.forward(mcobs.data(), int(m), nullptr);
                CUDA_CHECK(cudaMemcpy(outv + s, v, m * 4, cudaMemcpyDeviceToHost));
            }
        };

        forge::Env::HostCopy h;
        env->download(h);
        for (int iter = 1; iter <= iters; ++iter) {
            const auto t0 = Clock::now();
            int episodes = 0, dones = 0;
            double ret_sum = 0, sigma_sum = 0;
            // ---- rollout ----
            for (int t = 0; t < T; ++t) {
                const size_t row0 = size_t(t) * N;
                eyes.look(h, N, D, img.data());
                copy_state(h.obs.data(), D, N, st.data());
                dimg.upload(img), dst.upload(st);
                const float* cond = vla.condition(dst.data(), dimg.data(), N, nullptr);
                CUDA_CHECK(cudaMemcpy(dcond.data() + row0 * CD, cond, size_t(N) * CD * 4, cudaMemcpyDeviceToDevice));
                for (auto& z : x0) z = gauss(rng);
                for (auto& z : eps) z = gauss(rng);
                dx0.upload(x0), deps.upload(eps);
                rf.sample(dcond.data() + row0 * CD, dx0.data(), deps.data(), N, dxs.data() + row0 * XS, dlogp.data(),
                          nullptr);
                CUDA_CHECK(cudaMemcpy(xs.data(), dxs.data() + row0 * XS, xs.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(lp.data(), dlogp.data(), lp.size() * 4, cudaMemcpyDeviceToHost));
                float sm = 0;
                CUDA_CHECK(cudaMemcpy(&sm, rf.sigma_mean(), 4, cudaMemcpyDeviceToHost));
                sigma_sum += sm;
                for (int e = 0; e < N; ++e) {
                    const size_t row = row0 + size_t(e);
                    logp_old[row] = lp[size_t(e)];
                    for (int j = 0; j < task->obs; ++j) cobs[row * CI + j] = h.obs[size_t(e) * D + j];
                    cobs[row * CI + task->obs] = float(ep_step[e]) / float(task->max_steps);
                    reward[row] = 0.0f;
                    done[row] = 0;
                    ended[e] = 0;
                }
                for (int k = 0; k < exec; ++k) {
                    for (int e = 0; e < N; ++e) {
                        float* a = &act[size_t(e) * A];
                        if (ended[e]) {  // the new episode waits for its first decision: still, open
                            task->hold_still(a);
                        } else {
                            const float* xK = &xs[size_t(e) * XS + size_t(K) * X + size_t(k) * A];
                            for (int j = 0; j < A; ++j) a[j] = std::fmin(std::fmax(xK[j], -1.0f), 1.0f);
                        }
                    }
                    if (gpu) {
                        dact.upload(act);
                        env->step(dact.data());
                    } else {
                        env->step(act.data());
                    }
                    env->download(h);
                    for (int e = 0; e < N; ++e) {
                        ++ep_step[e];
                        if (ended[e]) continue;
                        const size_t row = row0 + size_t(e);
                        reward[row] += h.reward[e];
                        ep_ret[e] += h.reward[e];
                        if (h.terminated[e] || h.truncated[e]) {
                            ended[e] = 1;
                            done[row] = 1;
                            ep_step[e] = 0;
                            ++episodes;
                            dones += task->done_ok(h.final_obs.data() + size_t(e) * D, h.terminated[e] != 0);
                            ret_sum += ep_ret[e];
                            ep_ret[e] = 0.0;
                        }
                    }
                }
            }
            for (int e = 0; e < N; ++e) {
                for (int j = 0; j < task->obs; ++j) last_cobs[size_t(e) * CI + j] = h.obs[size_t(e) * D + j];
                last_cobs[size_t(e) * CI + task->obs] = float(ep_step[e]) / float(task->max_steps);
            }
            const double t_roll = since(t0);
            if (!cnorm) {  // the critic's input normalization, from the first rollout
                for (int j = 0; j < CI; ++j) {
                    double m = 0, v = 0;
                    for (size_t i = 0; i < R; ++i) m += cobs[i * CI + j];
                    m /= double(R);
                    for (size_t i = 0; i < R; ++i) v += (cobs[i * CI + j] - m) * (cobs[i * CI + j] - m);
                    cmean[size_t(j)] = float(m);
                    cstd[size_t(j)] = float(std::max(std::sqrt(v / double(R)), 1e-2));
                }
                cnorm = true;
            }
            // ---- values, GAE ----
            critic_values(cobs.data(), R, value.data());
            critic_values(last_cobs.data(), size_t(N), last_value.data());
            for (int e = 0; e < N; ++e)
                temper::gae_env(&reward[size_t(e)], &done[size_t(e)], &value[size_t(e)], last_value[size_t(e)], T, N, gamma,
                                lambda, &adv[size_t(e)], &ret[size_t(e)]);
            double am = 0, av = 0;
            for (float a : adv) am += a;
            am /= double(R);
            for (float a : adv) av += (a - am) * (a - am);
            const float as = float(std::sqrt(av / double(R)) + 1e-8);
            // ---- updates ----
            const bool train_actor = iter > critic_warmup;
            std::vector<int> order(R);
            std::iota(order.begin(), order.end(), 0);
            double pl_sum = 0, kl_sum = 0, cf_sum = 0, vl_sum = 0;
            int pl_n = 0, vl_n = 0, epochs_done = 0;
            std::vector<float> lp_new(static_cast<size_t>(Bm)), coef(static_cast<size_t>(Bm)), cb(size_t(Bm) * CI), dv(static_cast<size_t>(Bm));
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(order.begin(), order.end(), rng);
                double kl_ep = 0;
                int kl_n = 0;
                for (size_t s = 0; s + size_t(Bm) <= R || s == 0; s += size_t(Bm)) {
                    const int m = int(std::min(size_t(Bm), R - s));
                    if (m <= 0) break;
                    midx.upload(std::vector<int>(order.begin() + long(s), order.begin() + long(s) + m));
                    // critic
                    for (int i = 0; i < m; ++i)
                        for (int j = 0; j < CI; ++j)
                            cb[size_t(i) * CI + j] = (cobs[size_t(order[s + size_t(i)]) * CI + j] - cmean[j]) / cstd[j];
                    CUDA_CHECK(cudaMemcpy(mcobs.data(), cb.data(), size_t(m) * CI * 4, cudaMemcpyHostToDevice));
                    const float* v = critic.forward(mcobs.data(), m, nullptr);
                    std::vector<float> vh(static_cast<size_t>(m));
                    CUDA_CHECK(cudaMemcpy(vh.data(), v, size_t(m) * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < m; ++i) {
                        const float d = vh[size_t(i)] - ret[size_t(order[s + size_t(i)])];
                        dv[size_t(i)] = d / float(m);
                        vl_sum += 0.5 * d * d / m;
                    }
                    ++vl_n;
                    CUDA_CHECK(cudaMemcpy(mdv.data(), dv.data(), size_t(m) * 4, cudaMemcpyHostToDevice));
                    critic.backward(mdv.data(), m, nullptr);
                    clip_c.compute(max_grad, nullptr);
                    adam_c.step(nullptr, clip_c.scale());
                    if (!train_actor) continue;
                    // actor: the chains' log-likelihood under the current nets, PPO's coefficients
                    temper::vla::gather_rows(dcond.data(), CD, midx.data(), m, mcond.data(), nullptr);
                    temper::vla::gather_rows(dxs.data(), XS, midx.data(), m, mxs.data(), nullptr);
                    rf.log_prob(mcond.data(), mxs.data(), m, mlp.data(), nullptr);
                    CUDA_CHECK(cudaMemcpy(lp_new.data(), mlp.data(), size_t(m) * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < m; ++i) {
                        const size_t row = size_t(order[s + size_t(i)]);
                        const float a = (adv[row] - float(am)) / as;
                        const temper::PpoSampleOut o =
                            temper::ppo_sample(lp_new[size_t(i)], logp_old[row], a, 0.0f, 0.0f, clip_eps, 0.0f, 1.0f / float(m));
                        coef[size_t(i)] = o.g_logp;
                        pl_sum += o.policy_loss / m;
                        kl_ep += o.approx_kl;
                        cf_sum += o.clipped / m;
                        ++kl_n;
                    }
                    ++pl_n;
                    mcoef.upload(std::vector<float>(coef.begin(), coef.begin() + m));
                    rf.backward(mcond.data(), mxs.data(), mcoef.data(), m, nullptr);
                    clip.compute(max_grad, nullptr);
                    adam_v.step(nullptr, clip.scale());
                    adam_n.step(nullptr, clip.scale());
                }
                ++epochs_done;
                if (train_actor) {
                    const double kl = kl_ep / std::max(1, kl_n);
                    kl_sum += kl;
                    if (kl > 1.5 * target_kl) break;  // the policy moved enough this iteration
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::printf("iter %4d: %4d episodes ended, %4d done (%5.1f%%), return %7.2f | %s value %.4f policy %+.4f kl "
                        "%.4f clip %.3f, %d epochs | sigma %.4f | %.1f s (rollout %.1f s)\n",
                        iter, episodes, dones, 100.0 * dones / std::max(1, episodes), ret_sum / std::max(1, episodes),
                        train_actor ? "" : "critic only,", vl_sum / std::max(1, vl_n), pl_sum / std::max(1, pl_n),
                        kl_sum / std::max(1, epochs_done), cf_sum / std::max(1, pl_n), epochs_done, sigma_sum / T,
                        since(t0), t_roll);
            std::fflush(stdout);
            if (eval_every > 0 && (iter % eval_every == 0 || iter == iters)) run_eval(iter);
        }
        if (eval_envs <= 0) save(ck, vla, rf, iters, out);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vla_rl_finetune_app: %s\n", e.what());
        return 1;
    }
}
