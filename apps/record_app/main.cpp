// record_app (Phase 9b): records a task's scripted expert into a demonstration
// file (forge/env/demo_file.h) for imitation learning.
//
//   ./record_app --config ../configs/panda_pick.txt --episodes 10000 --out demos/pick.bin
//   ./record_app --task panda_pick --num_envs 256 --backend cpu --episodes 512 --out demos/small.bin
//
// DART noise (--noise, default 0.2): each episode draws a noise level s uniform in
// [0, noise]; the env runs expert + Gaussian(0, s) (clipped to [-1, 1]), and the
// file keeps both the expert's action (the label) and the executed one. The noise
// shows the learner states a little off the expert's path, with the expert's fix
// as the label (Laskey et al. 2017, DART). --noise 0 records clean runs.
// Success per episode: the vision tasks (apps/common/vision_task: openarm_pick_place,
// openarm_stack, ...) by their done rule (VisionTask::done_ok: openarm_pick_place the cube
// in the tray, the arm back home; openarm_stack the tower red, green, blue on the spot,
// both hands home); panda_pick(_color): the cube is more than 8 cm above its rest height
// at the end. --only_success true drops the failed episodes and runs on until
// --episodes successful ones are written.
// Camera images (Phase 9c, builds with flux): --images true records the task's
// cameras (panda_pick: front and wrist) every --image_every steps (2) at
// --image_size x --image_size pixels (64) into the file (version 2, zlib; a task whose cameras
// have their real sizes, p15p's openarm_drawer: camera 0 --image_size wide, each camera its real
// size times the same scale (1280: the real 1280 x 720 head, 960 x 600 wrists), each image
// top-left in a tile of the largest size, the rest black).
// A vision task: its cameras (VisionTask::make_rig; the OpenArm tasks: head, left wrist,
// ceiling, right wrist). With VisionTask::stream_frames (openarm_stack) each env's frames
// go into its own zlib stream as they are rendered (several cores), not kept raw: its
// episodes are long (up to 800 steps, 1024 envs x 400 frames x 4 images of 128 x 128
// would be about 80 GB of memory).
// Mistakes with recovery (vision tasks with grippers, VisionTask::grips; off by default): DART
// noise keeps the arm near the expert's path, so the demos show little recovery from
// bigger errors. --push_prob P: an episode is pushed with probability P: once, at a
// random step in 10-299, for push_steps/2 .. --push_steps (20) steps, every move and
// turn action is a random constant in +-0.35 (both arms; the grippers stay the
// expert's), then the expert takes over and recovers. --slip_prob P: with probability
// P a gripper opens for --slip_steps (6) steps after it has been closed (the expert's
// grip) for 10-59 steps: the held cube slips or drops, the expert picks it up again.
// The labels (expert) are always the expert's action, also during a mistake; the
// executed actions are what ran. With --only_success only the recovered episodes are
// kept. Prints how many episodes were pushed or slipped and how many of them succeeded.
// --student_images true (a vision task; p15v): the file keeps exactly what dagger_app's
// student sees: only its cameras (--student_cameras, default the task's: openarm_drawer
// 0,1,3), each rendered at --image_size (camera 0's width, each camera its real shape),
// halved, then the camera's effects at that size (as dagger_app's rollouts). Each image is
// top-left in a tile of the largest. Writes <out>.student (the cameras, image_size and
// image_every) for dagger_app --demos, which checks it. Pure IK data for BC:
//   ./record_app --config ../configs/openarm_drawer.txt --episodes 20000 --noise 0 --images true
//       --student_images true --image_size 192 --image_every 1 --out demos/dr_ik.bin
// Options: the env keys (task, num_envs, seed, physics_dt, decimation, solver,
// backend), episodes, out, noise, only_success, images, image_every, image_size,
// student_images, student_cameras, push_prob, push_steps, slip_prob, slip_steps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <zlib.h>

#include "common/vision_task.h"
#include "forge/env/demo_file.h"
#include "forge/env/env.h"
#include "forge/util/config.h"
#ifdef CRUCIBLE_HAS_CUDA
#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#endif
#ifdef CRUCIBLE_HAS_FLUX
#include "camera_rig.h"
#endif

namespace {

// Did the episode succeed, from its final obs (and how it ended)? Only tasks with a known rule.
bool episode_success(const pipeline::VisionTask* vt, const std::string& task, const float* final_obs, bool terminated) {
    if (vt) return vt->done_ok(final_obs, terminated);  // a vision task: its done rule
    // panda_pick(_color) (Phase 9, not a vision task): the (target) cube's z (obs 26) - rest height > 8 cm
    if (task == "panda_pick" || task == "panda_pick_color") return final_obs[26] - 0.025f > 0.08f;
    return false;
}

// One zlib stream: an episode's frames compressed as they come (openarm_stack).
class FrameStream {
public:
    FrameStream() {
        z_ = z_stream{};
        if (deflateInit(&z_, 1) != Z_OK) throw std::runtime_error("zlib deflateInit failed");
    }
    ~FrameStream() { deflateEnd(&z_); }
    FrameStream(const FrameStream&) = delete;
    FrameStream& operator=(const FrameStream&) = delete;
    void add(const uint8_t* data, size_t n) { pump(data, n, Z_NO_FLUSH); }
    std::vector<uint8_t> finish() {  // the stream; then ready for the next episode
        pump(nullptr, 0, Z_FINISH);
        std::vector<uint8_t> done(out_.begin(), out_.end());
        out_.clear();
        out_.shrink_to_fit();
        deflateReset(&z_);
        return done;
    }

private:
    void pump(const uint8_t* data, size_t n, int flush) {
        z_.next_in = const_cast<Bytef*>(data);
        z_.avail_in = uInt(n);
        uint8_t buf[1 << 16];
        int ret;
        do {
            z_.next_out = buf;
            z_.avail_out = sizeof(buf);
            ret = deflate(&z_, flush);
            if (ret == Z_STREAM_ERROR) throw std::runtime_error("zlib deflate failed");
            out_.insert(out_.end(), buf, buf + (sizeof(buf) - z_.avail_out));
        } while (z_.avail_out == 0 || (flush == Z_FINISH && ret != Z_STREAM_END));
    }
    z_stream z_;
    std::vector<uint8_t> out_;
};

}  // namespace

#ifdef CRUCIBLE_HAS_FLUX
// env e's camera images into one frame of the demo file: camera c's width(c) x height(c) image
// top-left in its im.width x im.height tile (p15p: cameras of different sizes), the rest black
// p15q: through the rig's camera effects (CameraRig::finish; null: none)
void copy_frame(const flux::BatchCamera& cams, const pipeline::CameraRig* rig, int e, const forge::DemoImages& im,
                uint8_t* frame) {
    const size_t tile = size_t(im.width) * im.height * 3;
    std::vector<uint8_t> one;
    for (int c = 0; c < im.cameras; ++c) {
        uint8_t* t = frame + size_t(c) * tile;
        const int w = cams.width(c), h = cams.height(c);
        if (w == im.width && h == im.height) {
            cams.copy_rgb(e, c, t);
            if (rig) rig->finish(e, c, t, w, h);
            continue;
        }
        one.resize(size_t(w) * h * 3);
        cams.copy_rgb(e, c, one.data());
        if (rig) rig->finish(e, c, one.data(), w, h);
        std::memset(t, 0, tile);
        for (int y = 0; y < h; ++y) std::memcpy(t + size_t(y) * im.width * 3, one.data() + size_t(y) * w * 3, size_t(w) * 3);
    }
}
// --student_images (p15v): the student's cameras 'ids', each rendered at RS (camera id's
// size), halved to SS (in ids' order), then the camera's effects at that size: as
// dagger_app's rollout makes its student images. Each top-left in its tile.
void copy_student_frame(const flux::BatchCamera& cams, const pipeline::CameraRig* rig, int e,
                        const forge::DemoImages& im, const std::vector<int>& ids, const pipeline::ImageSizes& RS,
                        const pipeline::ImageSizes& SS, uint8_t* frame) {
    const size_t tile = size_t(im.width) * im.height * 3;
    std::vector<uint8_t> full(RS.max_bytes()), half(SS.max_bytes());
    for (size_t j = 0; j < ids.size(); ++j) {
        const int cam = ids[j], w = SS.w[j], h = SS.h[j];
        cams.copy_rgb(e, cam, full.data());
        pipeline::halve(full.data(), RS.w[size_t(cam)], RS.h[size_t(cam)], half.data());
        if (rig) rig->finish(e, cam, half.data(), w, h);
        uint8_t* t = frame + j * tile;
        std::memset(t, 0, tile);
        for (int y = 0; y < h; ++y) std::memcpy(t + size_t(y) * im.width * 3, half.data() + size_t(y) * w * 3, size_t(w) * 3);
    }
}
#endif

int main(int argc, char** argv) {
    try {
        forge::Config cfg = forge::Config::from_cli(argc, argv);
        const forge::EnvOptions eopt = forge::EnvOptions::from_config(cfg, CRUCIBLE_ASSET_DIR);
        const int want = cfg.get_int("episodes", 1000);
        const std::string out = cfg.get_string("out", "demos.bin");
        const float noise = cfg.get_float("noise", 0.2f);
        const bool only_success = cfg.get_bool("only_success", false);
        const bool images = cfg.get_bool("images", false);
        const int image_every = cfg.get_int("image_every", 2), image_size = cfg.get_int("image_size", 64);
        const float push_prob = cfg.get_float("push_prob", 0.0f), slip_prob = cfg.get_float("slip_prob", 0.0f);
        const int push_steps = cfg.get_int("push_steps", 20), slip_steps = cfg.get_int("slip_steps", 6);
        const bool student_images = cfg.get_bool("student_images", false);
        const std::string student_cams_txt = cfg.get_string("student_cameras", "");
        // keys of other apps in a shared config file (algo, ppo.*) are fine here
        for (const auto& k : cfg.unused_keys())
            if (k.rfind("ppo.", 0) != 0 && k.rfind("sac.", 0) != 0 && k != "algo" && k != "max_iterations" &&
                k != "save_every")
                std::fprintf(stderr, "warning: unknown config key '%s' (typo?)\n", k.c_str());
        if (want <= 0 || noise < 0.0f) throw std::runtime_error("episodes must be > 0 and noise >= 0");
        if (images && (image_every <= 0 || image_size <= 0)) throw std::runtime_error("image_every and image_size must be > 0");
        if (push_prob < 0.0f || push_prob > 1.0f || slip_prob < 0.0f || slip_prob > 1.0f || push_steps < 2 || slip_steps < 1)
            throw std::runtime_error("push_prob and slip_prob in 0..1, push_steps >= 2, slip_steps >= 1");
        const pipeline::VisionTask* vt = pipeline::find_vision_task(eopt.task);  // null: not a vision task
        const bool panda = eopt.task == "panda_pick" || eopt.task == "panda_pick_color";
        // the gripper actions (the rest are moves and turns): vision tasks only
        const std::vector<int> grips = vt ? vt->grips : std::vector<int>{};
        if ((push_prob > 0.0f || slip_prob > 0.0f) && grips.empty())
            throw std::runtime_error("--push_prob / --slip_prob: only vision tasks with grippers (" +
                                     pipeline::vision_task_list() + ")");
#ifndef CRUCIBLE_HAS_FLUX
        if (images) throw std::runtime_error("--images needs a build with -DBUILD_FLUX=ON");
#endif
        if (images && !panda && !(vt && vt->make_rig))
            throw std::runtime_error("--images: only panda_pick, panda_pick_color and the vision tasks (" +
                                     pipeline::vision_task_list() + ") have cameras");
        if (student_images && !(images && vt && vt->make_rig))
            throw std::runtime_error("--student_images: needs --images true and a vision task");
        // the student's cameras (--student_images): as dagger_app parses --student_cameras
        std::vector<int> sids;
        if (student_images) {
            std::stringstream ss(student_cams_txt.empty() ? vt->student_cameras : student_cams_txt);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const int c = std::stoi(tok);
                if (c < 0 || c >= vt->cameras)
                    throw std::runtime_error("student_cameras: camera ids are 0-" + std::to_string(vt->cameras - 1));
                sids.push_back(c);
            }
            if (sids.empty()) throw std::runtime_error("student_cameras: give at least one camera id");
        }

        auto env = forge::make_env(eopt);
        if (!env->has_expert()) throw std::runtime_error("task '" + eopt.task + "' has no scripted expert");
        const int N = env->num_envs(), D = env->obs_dim(), A = env->act_dim();
        std::printf("record_app: task %s, %d envs (%s), obs %d, act %d, DART noise up to %.2f -> %s\n",
                    eopt.task.c_str(), N, eopt.backend == forge::EnvBackend::kGpu ? "gpu" : "cpu", D, A, noise, out.c_str());

        const bool gpu = eopt.backend == forge::EnvBackend::kGpu;
        std::vector<float> expert(size_t(N) * A), run(size_t(N) * A);
#ifdef CRUCIBLE_HAS_CUDA
        forge::DeviceBuffer<float> dact(gpu ? size_t(N) * A : 0);
#endif
        auto get_expert = [&]() {
            if (!gpu) return env->expert_actions(expert.data());
#ifdef CRUCIBLE_HAS_CUDA
            env->expert_actions(dact.data());
            CUDA_CHECK(cudaMemcpyAsync(expert.data(), dact.data(), expert.size() * 4, cudaMemcpyDeviceToHost,
                                       static_cast<cudaStream_t>(env->stream())));
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(env->stream())));
#endif
        };
        auto step = [&]() {
            if (!gpu) return env->step(run.data());
#ifdef CRUCIBLE_HAS_CUDA
            CUDA_CHECK(cudaMemcpyAsync(dact.data(), run.data(), run.size() * 4, cudaMemcpyHostToDevice,
                                       static_cast<cudaStream_t>(env->stream())));
            env->step(dact.data());
#endif
        };

        forge::DemoImages im;
#ifdef CRUCIBLE_HAS_FLUX
        std::unique_ptr<PickCameraRig> rig;           // panda_pick(_color): front and wrist
        std::unique_ptr<pipeline::CameraRig> vt_rig;  // a vision task's cameras
        const flux::BatchCamera* cams = nullptr;
        pipeline::ImageSizes RS, SS;  // --student_images: the render sizes, the student's (halved)
        if (images && vt && student_images) {
            RS = vt->image_sizes(image_size, true);
            SS = RS.half().of(sids);
            for (int k = 0; k < SS.cams(); ++k)
                if (std::min(SS.w[size_t(k)], SS.h[size_t(k)]) < 36)
                    throw std::runtime_error("image_size: every student image must be at least 36 x 36 (dagger_app's "
                                             "rule); " + std::to_string(image_size) + " makes " + SS.text());
            vt_rig = vt->make_rig(env->model(), N, RS);
            im = forge::DemoImages{SS.cams(), SS.max_w(), SS.max_h(), image_every};
            std::printf("record_app: the student's images (cameras %s): rendered %s, kept halved %s (each top-left "
                        "in a %d x %d tile)\n",
                        student_cams_txt.empty() ? vt->student_cameras.c_str() : student_cams_txt.c_str(),
                        RS.text().c_str(), SS.text().c_str(), im.width, im.height);
            cams = &vt_rig->camera();
        } else if (images && vt) {
            // each camera its real shape (p15p: the drawer's head 16:9, wrists 16:10; camera 0
            // --image_size wide); the file keeps one size: each image top-left in a tile of the
            // largest, the rest black
            const pipeline::ImageSizes sz = vt->image_sizes(image_size);
            vt_rig = vt->make_rig(env->model(), N, sz);
            im = forge::DemoImages{vt->cameras, *std::max_element(sz.w.begin(), sz.w.end()),
                                   *std::max_element(sz.h.begin(), sz.h.end()), image_every};
            if (!vt->square())
                std::printf("record_app: camera images %s (each top-left in a %d x %d tile of the file)\n",
                            sz.text().c_str(), im.width, im.height);
            cams = &vt_rig->camera();
        } else if (images) {
            rig = std::make_unique<PickCameraRig>(env->model(), N, image_size, FLUX_SHADER_DIR);
            im = forge::DemoImages{PickCameraRig::kCameras, image_size, image_size, image_every};
            cams = &rig->camera();
        }
        if (images)
            std::printf("record_app: images: %d cameras x %d x %d every %d steps, rendered on %s\n", im.cameras,
                        im.width, im.height, image_every, cams->device_name());
        double render_s = 0.0, copy_s = 0.0;
        long long frames_rendered = 0;
#endif
        // VisionTask::stream_frames (openarm_stack): each env's frames into its own zlib stream as
        // they are rendered
        const bool stream = images && vt && vt->stream_frames;
        std::vector<std::unique_ptr<FrameStream>> zs(stream ? N : 0);
        for (auto& z : zs) z = std::make_unique<FrameStream>();
        std::vector<int> frames(N, 0);
        [[maybe_unused]] const int nthreads = std::max(1, int(std::thread::hardware_concurrency()));
        forge::DemoWriter writer(out, eopt.task, D, A, im);
        if (student_images) {  // p15v: what dagger_app --demos checks
            std::FILE* sf = std::fopen((out + ".student").c_str(), "w");
            if (!sf) throw std::runtime_error("cannot write " + out + ".student");
            std::fprintf(sf, "student_cameras %s\nimage_size %d\nimage_every %d\n",
                         student_cams_txt.empty() ? vt->student_cameras.c_str() : student_cams_txt.c_str(), image_size,
                         image_every);
            std::fclose(sf);
        }
        std::vector<forge::DemoEpisode> cur(N);
        std::vector<float> level(N);
        std::mt19937 rng(static_cast<unsigned>(eopt.seed) * 7919u + 1u);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        for (int e = 0; e < N; ++e) level[e] = noise * uni(rng);
        // per env: this episode's planned mistakes (--push_prob, --slip_prob)
        struct Mishap {
            int push_at = -1, push_len = 0;  // push: first step, steps
            std::vector<float> push;         // the pushed actions [A] (grippers unused)
            int slip_after = -1, slip_left = 0, slip_dim = -1;  // slip: after this many closed steps
            std::vector<int> closed;                            // per gripper: steps closed so far
            bool pushed = false, slipped = false;
        };
        std::vector<Mishap> mis(N);
        auto plan_mishap = [&](int e) {  // draws nothing when both are off (old runs stay the same)
            Mishap m;
            m.closed.assign(grips.size(), 0);
            if (push_prob > 0.0f && uni(rng) < push_prob) {
                m.push_at = 10 + std::min(289, int(uni(rng) * 290.0f));
                m.push_len = push_steps / 2 + std::min(push_steps - push_steps / 2, int(uni(rng) * float(push_steps - push_steps / 2 + 1)));
                m.push.resize(size_t(A));
                for (auto& x : m.push) x = 0.35f * (2.0f * uni(rng) - 1.0f);
            }
            if (slip_prob > 0.0f && uni(rng) < slip_prob) m.slip_after = 10 + std::min(49, int(uni(rng) * 50.0f));
            mis[size_t(e)] = std::move(m);
        };
        for (int e = 0; e < N; ++e) plan_mishap(e);
        int pushed_n = 0, pushed_ok = 0, slipped_n = 0, slipped_ok = 0;
        forge::Env::HostCopy h;
        env->download(h);
        int written = 0, finished = 0, succeeded = 0;
        const auto t0 = std::chrono::steady_clock::now();
        auto t_print = t0;
        while (written < want) {
            get_expert();
            for (int e = 0; e < N; ++e)
                for (int k = 0; k < A; ++k) {
                    const size_t i = size_t(e) * A + k;
                    run[i] = std::clamp(expert[i] + level[e] * gauss(rng), -1.0f, 1.0f);
                }
            for (int e = 0; e < N; ++e) {  // the planned mistakes (labels stay the expert's)
                Mishap& m = mis[size_t(e)];
                const int t = int(cur[e].reward.size());
                float* r = run.data() + size_t(e) * A;
                const float* x = expert.data() + size_t(e) * A;
                if (m.push_at >= 0 && t >= m.push_at && t < m.push_at + m.push_len) {
                    for (int k = 0; k < A; ++k)
                        if (std::find(grips.begin(), grips.end(), k) == grips.end()) r[k] = m.push[size_t(k)];
                    m.pushed = true;
                }
                if (m.slip_after >= 0 && !m.slipped)
                    for (size_t g = 0; g < grips.size(); ++g) {
                        m.closed[g] = x[grips[g]] > 0.0f ? m.closed[g] + 1 : 0;
                        if (m.closed[g] >= m.slip_after) {
                            m.slipped = true, m.slip_dim = grips[g], m.slip_left = slip_steps;
                            break;
                        }
                    }
                if (m.slip_left > 0) r[m.slip_dim] = -1.0f, --m.slip_left;  // open: the cube slips
            }
#ifdef CRUCIBLE_HAS_FLUX
            if (cams) {  // camera frames of the envs at a recorded step (before the step, with its obs)
                bool any = false;
                for (int e = 0; e < N && !any; ++e) any = cur[e].reward.size() % size_t(image_every) == 0;
                if (any) {
                    const auto r0 = std::chrono::steady_clock::now();
                    if (vt_rig)
                        vt_rig->render(h, D);
                    else
                        rig->render(h.qpos.data(), h.obs.data(), D);
                    const auto r1 = std::chrono::steady_clock::now();
                    render_s += std::chrono::duration<double>(r1 - r0).count();
                    ++frames_rendered;
                    if (stream) {  // copy and compress on all cores, env by env
                        std::vector<std::thread> pool;
                        for (int t = 0; t < nthreads; ++t)
                            pool.emplace_back([&, t]() {
                                std::vector<uint8_t> frame(im.frame_bytes());
                                for (int e = t; e < N; e += nthreads) {
                                    if (cur[e].reward.size() % size_t(image_every) != 0) continue;
                                    if (student_images)
                                        copy_student_frame(*cams, vt_rig.get(), e, im, sids, RS, SS, frame.data());
                                    else
                                        copy_frame(*cams, vt_rig.get(), e, im, frame.data());
                                    zs[size_t(e)]->add(frame.data(), frame.size());
                                    ++frames[size_t(e)];
                                }
                            });
                        for (auto& th : pool) th.join();
                    } else {
                        for (int e = 0; e < N; ++e) {
                            if (cur[e].reward.size() % size_t(image_every) != 0) continue;
                            auto& img = cur[e].images;
                            const size_t at = img.size();
                            img.resize(at + im.frame_bytes());
                            if (student_images)
                                copy_student_frame(*cams, vt_rig.get(), e, im, sids, RS, SS, img.data() + at);
                            else
                                copy_frame(*cams, vt_rig.get(), e, im, img.data() + at);
                        }
                    }
                    copy_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r1).count();
                }
            }
#endif
            for (int e = 0; e < N; ++e) {
                auto& ep = cur[e];
                ep.obs.insert(ep.obs.end(), h.obs.begin() + size_t(e) * D, h.obs.begin() + size_t(e + 1) * D);
                ep.expert.insert(ep.expert.end(), expert.begin() + size_t(e) * A, expert.begin() + size_t(e + 1) * A);
                ep.executed.insert(ep.executed.end(), run.begin() + size_t(e) * A, run.begin() + size_t(e + 1) * A);
            }
            step();
            env->download(h);
#ifdef CRUCIBLE_HAS_FLUX
            if (vt_rig) vt_rig->note_step(h);  // p15q: a new look per episode
#endif
            // Episodes that ended this step: compress their images on all cores at
            // once (all envs often end together), then write them in env order.
            std::vector<int> done;
            for (int e = 0; e < N; ++e) {
                cur[e].reward.push_back(h.reward[e]);
                if (h.terminated[e] || h.truncated[e]) done.push_back(e);
            }
            std::vector<int> keep;
            for (int e : done) {
                auto& ep = cur[e];
                ep.final_obs.assign(h.final_obs.begin() + size_t(e) * D, h.final_obs.begin() + size_t(e + 1) * D);
                ep.success = episode_success(vt, eopt.task, ep.final_obs.data(), h.terminated[e] != 0);
                ep.noise = level[e];
                ++finished;
                succeeded += ep.success;
                if (mis[size_t(e)].pushed) ++pushed_n, pushed_ok += ep.success;
                if (mis[size_t(e)].slipped) ++slipped_n, slipped_ok += ep.success;
                if ((ep.success || !only_success) && written + int(keep.size()) < want) keep.push_back(e);
            }
            std::vector<std::vector<uint8_t>> packed(keep.size());
            if (stream) {  // finish every ended env's stream (kept or not: the next episode starts empty)
                for (int e : done) {
                    std::vector<uint8_t> z = zs[size_t(e)]->finish();
                    const auto it = std::find(keep.begin(), keep.end(), e);
                    if (it != keep.end()) {
                        const int want_frames = (cur[size_t(e)].steps() + image_every - 1) / image_every;
                        if (frames[size_t(e)] != want_frames)
                            throw std::runtime_error("record_app: env " + std::to_string(e) + " recorded " +
                                                     std::to_string(frames[size_t(e)]) + " frames, its episode needs " +
                                                     std::to_string(want_frames));
                        packed[size_t(it - keep.begin())] = std::move(z);
                    }
                    frames[size_t(e)] = 0;
                }
            } else if (im.cameras > 0 && !keep.empty()) {
                const int nt = std::max(1, std::min(int(keep.size()), int(std::thread::hardware_concurrency())));
                std::vector<std::thread> pool;
                for (int t = 0; t < nt; ++t)
                    pool.emplace_back([&, t]() {
                        for (size_t k = size_t(t); k < keep.size(); k += size_t(nt))
                            packed[k] = forge::DemoWriter::compress_images(cur[keep[k]].images);
                    });
                for (auto& th : pool) th.join();
            }
            for (size_t k = 0; k < keep.size(); ++k) {
                writer.write(cur[keep[k]], im.cameras > 0 ? &packed[k] : nullptr);
                ++written;
            }
            for (int e : done) {
                cur[e] = forge::DemoEpisode{};
                level[e] = noise * uni(rng);
                plan_mishap(e);
            }
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - t_print).count() >= 5.0) {
                t_print = now;
                std::printf("record_app: %d / %d episodes written, success %.1f%% of %d finished", written, want,
                            finished ? 100.0 * succeeded / finished : 0.0, finished);
#ifdef CRUCIBLE_HAS_FLUX
                if (frames_rendered > 0)
                    std::printf("; images: %lld renders, %.1f ms render + %.1f ms copy each", frames_rendered,
                                1000.0 * render_s / frames_rendered, 1000.0 * copy_s / frames_rendered);
#endif
                std::printf("\n");
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("record_app: done: %d episodes in %s (%.1f s); success %d of %d finished (%.1f%%)\n", written,
                    out.c_str(), s, succeeded, finished, finished ? 100.0 * succeeded / finished : 0.0);
        if (push_prob > 0.0f || slip_prob > 0.0f)
            std::printf("record_app: mistakes: pushed %d finished episodes (%d succeeded, %.1f%%), slipped %d (%d "
                        "succeeded, %.1f%%)\n",
                        pushed_n, pushed_ok, pushed_n ? 100.0 * pushed_ok / pushed_n : 0.0, slipped_n, slipped_ok,
                        slipped_n ? 100.0 * slipped_ok / slipped_n : 0.0);
#ifdef CRUCIBLE_HAS_FLUX
        if (cams && frames_rendered > 0)
            std::printf("record_app: images: %lld renders of %d envs x %d cameras, %.1f ms render + %.1f ms copy each "
                        "(%.0f images/s); stored %.1f MB of %.1f MB raw (zlib %.1fx)\n",
                        frames_rendered, N, im.cameras, 1000.0 * render_s / frames_rendered,
                        1000.0 * copy_s / frames_rendered,
                        double(frames_rendered) * N * im.cameras / (render_s + copy_s), writer.image_bytes_stored() / 1e6,
                        writer.image_bytes_raw() / 1e6,
                        double(writer.image_bytes_raw()) / std::max<size_t>(1, writer.image_bytes_stored()));
#endif
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
