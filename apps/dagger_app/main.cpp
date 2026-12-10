// dagger_app (Phase 10): DAgger distillation of the OpenArm VLA (the teacher: an
// ONNX graph from tools/vla_openarm.py, run by ONNX Runtime) into the small CNN + GRU
// student (temper/algos/student: 64 x 64 images, trained in our engine).
//
//   ./dagger_app --teacher runs/oa_vla12_d1.onnx --out runs/student.bin
//   ./dagger_app --load runs/student.bin --rounds 0 --eval_envs 500      # closed loop only
//
// Decisions: every --exec (3) env steps the driver takes fresh camera images and
// plans an action chunk (the teacher's length, 12 steps); the robot runs the first
// --exec actions of it, then decides again. The student's GRU steps once per
// decision: its memory carries from one decision to the next. The student sees the
// cell's cameras --student_cameras (0,1,2: head, left wrist, ceiling) at 64 x 64
// (the 128 x 128 renders halved) and the arm's state (obs 0-23); its head gives the
// whole chunk (Tanh, chunk x 5 numbers).
// Rounds (--rounds, default 6), each on new starts (seed --data_seed + round):
//   round 0: the TEACHER drives --teacher_envs (1024) envs, one episode each;
//   later rounds: the STUDENT drives --envs (512) envs (DAgger)
// and at every decision the teacher labels the state with the chunk it plans there
// (one call, fresh flow noise: one plan from one state). Each decision is kept (the
// state, the label chunk, the student's images; 37 KB): round 0's in the teacher
// buffer (up to --teacher_frames decisions, 100 000: 3.7 GB of RAM; kept for good),
// the student rounds' in the DAgger buffer (--dagger_frames, 100 000; oldest
// episodes dropped). A failed student episode is long (it runs to the step limit):
// so that the student's failures do not crowd out the teacher's work, every window
// comes from the teacher buffer with probability --teacher_frac (0.5; 1 while the
// DAgger buffer is empty), and every episode of a buffer is picked equally often,
// whatever its length.
// Training: after each round --train_steps (1500) Adam steps (lr --lr 3e-4,
// gradient norm clipped at 1) on --batch (32) windows of --seq (16) decisions,
// through the GRU (BPTT; the GRU only ever uses the current and earlier decisions):
// MSE of the chunk vs the teacher's, on every decision of a window that starts at an
// episode's start, else after the first --burn_in (5) decisions (the memory warmed
// up). Random shifts of 4 pixels. The state is normalized by the teacher buffer's
// mean / std. Each round prints how often its episodes ended done (cube in the tray,
// arm home). At the end: the student in --eval_envs (500) envs of the test starts
// (--eval_seed 1000, as vla_eval_app); with --eval_teacher true also the teacher on the
// same starts and decisions every --exec steps.
// Writes --out (checkpoint: the student, its state mean / std, cameras, exec) after
// every round.
// --task openarm_stack (Phase 11): the two-arm tower task instead (state obs 0-47,
// 10 actions per step, default student cameras 0,1,3: head and both wrists; done =
// the tower built and both hands home, as vla_eval_app). The info file's "task" line must
// match. Example:
//   ./dagger_app --task openarm_stack --teacher runs/st5_d1_e1.onnx --exec 4 --out runs/st_student.bin
// --record FILE (with the eval): every eval episode of the student as a demo file
// (record_app's format, no images): obs every step, "expert" = the teacher's action
// planned in that state (it labels every decision), "executed" = the student's action.
// Then: python tools/read_demos.py FILE --npz FILE.npz (joint positions: obs 0-17).
//   ./dagger_app --task openarm_stack --teacher runs/st5_d3_e7.onnx --load runs/st_student.bin
//       --rounds 0 --eval_envs 4 --record runs/st_student_track.bin
// --aux_weight W (openarm_stack; default 1 there, 0 = off; pick-place: off): the
// student also guesses from its images where each cube is (x y z and the yaw as
// sin / cos of 4 x yaw: a cube looks the same every 90 degrees; 15 numbers, normalized
// by the teacher buffer's mean / std, from obs 48-68) at every decision, an MSE loss
// of weight W added to the chunk's. The exact cube positions make the CNN learn to
// find the cubes (without it the stack student copied the start, then froze: it never
// learned to see them). The guess is not used to act.
// --teacher_round true (with --load): round 0 is a teacher round anyway (the teacher
// drives --teacher_envs, its episodes fill the teacher buffer), so a loaded student
// keeps training on the teacher's clean episodes too (without it, --load trains only
// on the student's own: a 5.6% stack student fell to 0% after one such round).
// --dagger_train_steps N: the Adam steps of the rounds the student drives (default:
// --train_steps), e.g. 20000 for round 0, 4000 for each DAgger round.
// --keep_rounds true: also keep each round's student as <out>_r<round>.bin (out
// without .bin: runs/st.bin -> runs/st_r3.bin), so the best round can be picked by
// its eval (the rounds' students differ a lot; the last is not always the best).
// --reset_every N (test, 0 = off): when the student drives, its GRU memory is reset to
// zero every N decisions (as each --seq window starts in training). Training sees the
// memory at most --seq decisions after a reset, a stack episode runs 110-200: if a
// student does better with --reset_every 16, its memory drifts on long episodes.
// --teacher_noise zero (default fresh): the teacher's flow starts from zero noise, so
// it gives the same chunk for the same state. With fresh noise every call samples a
// different plan, and the student's MSE learns their average (timid, small moves:
// the stack student's late moves were 0.021 vs the teacher's 0.075). The stack VLA
// does as well with zero noise (vla_eval_app --noise zero: 71.0% vs 70%). The teacher still
// drives round 0 with this noise.
// --teacher expert (p15b): the task's scripted expert is the teacher (no ONNX, no
// noise): behavior cloning in round 0 (the expert drives --teacher_envs envs), then
// DAgger (the student drives, the expert labels every state it visits). The expert
// gives one action per state, so chunk 1 and a decision every step (exec 1); the
// cameras are rendered with camera 0 --image_size (128) wide and halved for the student
// (p15p: each camera at its real shape, e.g. openarm_drawer 512: head 512 x 288, wrists
// 384 x 240, the student 256 x 144 and 192 x 120; a multiple of 64; p15q: what the cameras
// see is drawn anew every episode: room, light and shadows, colours, camera mounts and
// lenses, camera effects; CRUCIBLE_LOOK=nominal or off for a fixed look, apps/common/
// scene_look.h). The drawer
// task at 30 Hz, BC + DAgger (a window of --seq 32 decisions is about 1 s):
//   ./dagger_app --task openarm_drawer --teacher expert --teacher_envs 400 --envs 256 --rounds 6
//       --seq 32 --burn_in 8 --train_steps 20000 --dagger_train_steps 4000 --keep_rounds true
//       --out runs/dr_student.bin
// --teacher <a student .bin> (p15d): a trained CNN + GRU student is the teacher (e.g.
// the RL-tuned 64 x 64 drawer student), to distill it into a student with bigger
// images: the same DAgger (round 0 the teacher drives, then the student drives and the
// teacher labels), the teacher acting as it does in rl_finetune_app (its own cameras at its own
// size, rendered at twice that and halved, its GRU memory per env, its mean action,
// no noise). Chunk 1 and exec 1 (a teacher from dagger_app --teacher expert or
// rl_finetune_app). The student's size: camera 0 --image_size / 2 wide (512: a 256 x 256 student;
// openarm_drawer, p15p: each camera its real shape, 512 -> 256 x 144 and 192 x 120). E.g.
//   ./dagger_app --task openarm_drawer --teacher runs/dr16_rl_best.bin --image_size 512
//       --teacher_envs 200 --envs 128 --rounds 20 --seq 32 --burn_in 8 --batch 2 ...
// Options: task (openarm_pick_place | openarm_stack | openarm_handover | openarm_drawer), teacher (an .onnx, a student .bin or expert), image_size, info, device (ONNX Runtime: cpu | cuda), student_cameras, exec,
// envs, teacher_envs, rounds, data_seed, teacher_frames, dagger_frames, teacher_frac,
// train_steps, batch, seq, burn_in, lr, seed, out, load, eval_envs, eval_seed,
// eval_teacher, record, aux_weight, progress_every (p15w: a line every N Adam steps, 1000), teacher_round, dagger_train_steps, keep_rounds, reset_every, teacher_noise, backend (gpu |
// cpu env), camera_video (p15f: during the eval, a video of env 0's cameras, all of
// them, 2 per row at the render size, one frame per decision; needs ffmpeg; e.g.
// --rounds 0 --load <student> --eval_envs 1 --camera_video cams.mp4), dagger_max_steps (p15e: the student's DAgger episodes end after this many
// steps, 0 = the task's limit: with big images a round of stuck 900-step episodes is
// envs x 900 x 3 images in RAM; at 256 x 256, 128 envs x 900 = 68 GB).
// --gpu_images true (p15y): the students' images (the student's, a student teacher's)
// made on the GPU from the renderer's atlas shared with CUDA (common/rig_gpu.h: the same
// bytes as the CPU path; no trip to the host and back). Needs flux with CUDA interop.
// --demos FILE (p15v): BC from IK data on disk instead of the teacher driving in round 0:
// record_app --student_images's file (only the student's cameras, already at its size,
// with the cameras' effects: what a rollout here makes), read --demo_group (256) episodes
// at a time (the next group loads while this one trains; RAM stays small whatever the
// file's size), --demo_steps Adam steps per group (0: each decision about twice). Needs
// --teacher expert (the file's labels are the expert's; DAgger rounds label with it too)
// and the file's <FILE>.student to match --student_cameras and --image_size. Round 0
// (no --load) is BC on the file; with --load, every round is DAgger, its teacher windows
// from the file. Your pipeline: IK data, BC, DAgger, RL:
//   ./record_app --config ../configs/openarm_drawer.txt --episodes 20000 --noise 0 --images true
//       --student_images true --image_size 192 --image_every 1 --out demos/dr_ik.bin
//   ./dagger_app --task openarm_drawer --teacher expert --image_size 192 --demos demos/dr_ik.bin
//       --rounds 1 --seq 32 --burn_in 8 --train_steps 40000 --out runs/dr_bc.bin
//   ./dagger_app --task openarm_drawer --teacher expert --image_size 192 --demos demos/dr_ik.bin
//       --load runs/dr_bc.bin --rounds 6 --envs 256 --seq 32 --burn_in 8 --dagger_train_steps 4000
//       --keep_rounds true --out runs/dr_dagger.bin
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "common/student_sizes.h"
#include "common/camera_share.h"
#include "common/rig_gpu.h"
#include "common/vision_task.h"
#include "../vla_eval_app/vla_model.h"
#include "forge/env/demo_file.h"
#include "forge/env/env.h"
#include "forge/util/config.h"
#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/algos/student/student_ops.h"
#include "temper/algos/student/student_policy.h"
#include "temper/common/checkpoint.h"
#include "temper/optim/adam.h"

namespace {

using vla::Clock;
using vla::since;
// The task (apps/common/vision_task.h), set once in main from --task.
const pipeline::VisionTask* task = nullptr;
using pipeline::halve;

// <teacher without .onnx>_openarm.txt (vla_openarm.py --onnx): "cameras 0 1", "text ..."
struct Info {
    std::vector<int> cameras;
    std::vector<float> text;
    std::string task;  // empty in files from before openarm_stack (then openarm_pick_place)
};
Info read_info(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path + " (written by vla_openarm.py --onnx)");
    Info info;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "cameras") {
            int c;
            while (ss >> c) info.cameras.push_back(c);
        } else if (key == "task") {
            ss >> info.task;
        } else if (key == "text") {
            float v;
            while (ss >> v) info.text.push_back(v);
        }
    }
    if (info.cameras.empty() || info.text.empty()) throw std::runtime_error(path + ": needs 'cameras' and 'text'");
    const std::string for_task = info.task.empty() ? std::string("openarm_pick_place") : info.task;
    if (for_task != task->name)
        throw std::runtime_error(path + ": a teacher for " + for_task + ", not " + task->name + " (use --task " + for_task +
                                 ")");
    return info;
}

std::vector<int> parse_cameras(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const int c = std::stoi(tok);
        if (c < 0 || c >= task->cameras)
            throw std::runtime_error("camera ids are 0-" + std::to_string(task->cameras - 1));
        out.push_back(c);
    }
    if (out.empty()) throw std::runtime_error("student_cameras: give at least one camera id");
    return out;
}


// One episode's decisions.
struct Episode {
    int T = 0;                        // decisions
    std::vector<float> state, label;  // [T][task->state] raw, [T][chunk * task->act]
    std::vector<float> aux;           // [T][aux_dim] raw (aux_dim 0: empty)
    std::vector<uint8_t> img;         // [T][student cams][s][s][3]
};

struct Buffer {
    std::deque<Episode> eps;
    size_t frames = 0, cap = 100000;  // decisions
    void add(Episode&& e) {
        frames += size_t(e.T);
        eps.push_back(std::move(e));
        while (frames > cap && eps.size() > 1) {
            frames -= size_t(eps.front().T);
            eps.pop_front();
        }
    }
};

struct Ctx {
    vla::Model* teacher = nullptr;  // null (and no tstudent): the task's scripted expert is the teacher
    // a student as the teacher (p15d): its policy, cameras, image size, state normalization
    temper::StudentPolicy* tstudent = nullptr;
    std::vector<int> tcams;
    pipeline::ImageSizes trender;  // every camera's render size for it (its cameras: half; p15p)
    std::vector<float> tmean, tstd;
    pipeline::ImageSizes render;  // every camera's render size (the student sees half; p15p: each camera its own)
    int chunk = 1;                // the label's actions
    Info info;
    std::vector<int> scams;  // the student's cameras
    int exec = 3;            // env steps per decision
    temper::StudentPolicy* student = nullptr;
    std::vector<float> mean, stdev;  // state normalization
    int aux_dim = 0;                 // the student's aux head (0: none)
    float aux_weight = 0.0f;         // its loss weight in training (0: not trained)
    std::vector<float> aux_mean, aux_std;
    int reset_every = 0;  // the student's GRU memory to zero every N decisions (0: never)
    bool teacher_zero_noise = false;  // the teacher's flow from zero noise (else fresh)
    forge::EnvBackend backend = forge::EnvBackend::kGpu;
    cudaStream_t stream = nullptr;
    std::mt19937_64 rng{1};
    bool gpu_images = false;  // p15y: the students' images made on the GPU from the shared atlas
};

struct RolloutResult {
    int episodes = 0, done = 0;
    double steps_done = 0, seconds = 0;
};

// Every env runs one episode from its start. Driver: the student (student_acts) or
// the teacher; a decision every c.exec steps. The teacher labels every decision
// when 'rec' or 'track' is set (or plans, when it drives). track: every episode, every
// step to a demo file (obs, the teacher's action, the executed action).
// max_steps (> 0): an episode still running then is cut (counted as not done; its
// decisions so far are recorded): a DAgger round's stuck episodes, which would else
// keep every env's images in memory up to the task's limit.
// cam_video (p15f): env 0's camera images, all the task's cameras side by side at the
// render size (2 per row, each in a cell of the largest size, top left; p15p), one frame per
// decision, raw RGB to ffmpeg, until its episode ends.
RolloutResult rollout(Ctx& c, bool student_acts, uint64_t seed, int envs, Buffer* rec,
                      forge::DemoWriter* track = nullptr, int max_steps = 0, FILE* cam_video = nullptr) {
    auto env = forge::make_env(task->env_options(envs, seed, c.backend));
    const int N = env->num_envs(), D = env->obs_dim();
    const bool gpu = c.backend == forge::EnvBackend::kGpu;
    const pipeline::ImageSizes& RS = c.render;                 // every camera's render size
    const pipeline::ImageSizes SS = RS.half().of(c.scams);     // the student's images
    const size_t sframe = SS.total();                          // one decision's student images
    const int TC = c.teacher ? int(c.info.cameras.size()) : 0, SC = int(c.scams.size());
    const int C = c.chunk, E = c.teacher ? c.teacher->text_dim : 0, CA = C * task->act;
    const bool need_teacher = rec || track || !student_acts;
    pipeline::camera_share() = c.gpu_images;  // p15y: the rigs below share their atlas with CUDA
    const std::unique_ptr<pipeline::CameraRig> rig = task->make_rig(env->model(), N, RS);
    // a student teacher (p15d): its images rendered at twice its size and halved, as it was
    // trained (a second rig when that differs from the student's render size)
    const int TSC = c.tstudent ? int(c.tcams.size()) : 0;
    const pipeline::ImageSizes TSS = TSC ? c.trender.half().of(c.tcams) : pipeline::ImageSizes{};
    const size_t tframe = TSS.total();
    std::unique_ptr<pipeline::CameraRig> trig;
    if (c.tstudent && !(c.trender == RS)) trig = task->make_rig(env->model(), N, c.trender);
    pipeline::CameraRig& tr_rig = trig ? *trig : *rig;
    pipeline::camera_share() = false;
    // p15y --gpu_images: the student's (and a student teacher's) images made on the GPU
    // (the same bytes as the CPU path below); the host copy of the atlas only where it is
    // still read (an ONNX teacher's images, the camera video)
    std::unique_ptr<pipeline::RigGpuImages> sgpu, tgpu;
    if (c.gpu_images) {
        sgpu = std::make_unique<pipeline::RigGpuImages>(*rig, N, task->cameras, c.scams, RS);
        if (c.tstudent) tgpu = std::make_unique<pipeline::RigGpuImages>(tr_rig, N, task->cameras, c.tcams, c.trender);
        rig->camera().set_host_copy(c.teacher != nullptr || cam_video != nullptr);
        if (trig) trig->camera().set_host_copy(false);
    }
    std::vector<uint8_t> tsimg(size_t(N) * tframe);
    const int threads = std::max(1, std::min({int(std::thread::hardware_concurrency()), 32, N}));
    std::vector<std::vector<uint8_t>> tfull_t(size_t(threads), std::vector<uint8_t>(TSC ? c.trender.max_bytes() : 0));
    std::vector<float> tnst(TSC ? size_t(N) * task->state : 0);
    const int TH = c.tstudent ? c.tstudent->config().hidden : 0;
    forge::DeviceBuffer<float> tdstate(TSC ? size_t(N) * task->state : 0), thid(size_t(N) * TH);
    forge::DeviceBuffer<uint8_t> tdimg(size_t(N) * tframe);
    const size_t tone = TC ? RS.bytes(0) : 0;  // an ONNX teacher: square images, all the same
    std::vector<uint8_t> timg(size_t(N) * TC * tone), simg(size_t(N) * sframe);
    std::vector<std::vector<uint8_t>> full_t(size_t(threads), std::vector<uint8_t>(RS.max_bytes()));
    std::vector<float> st(size_t(N) * task->state), tx(size_t(N) * E), noise(size_t(N) * CA), tchunk(size_t(N) * CA),
        plan(size_t(N) * CA), act(size_t(N) * task->act), nst(size_t(N) * task->state);
    for (int e = 0; e < N; ++e) std::copy(c.info.text.begin(), c.info.text.end(), tx.begin() + size_t(e) * E);
    const int H = c.student->config().hidden;
    forge::DeviceBuffer<float> dact(gpu ? size_t(N) * task->act : 0),
        dexp(gpu && !c.teacher && !c.tstudent ? size_t(N) * task->act : 0),
        dstate(size_t(N) * task->state), hid(size_t(N) * H);
    forge::DeviceBuffer<uint8_t> dimg(size_t(N) * sframe);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<char> ended(N, 0);
    std::vector<Episode> cur(rec ? N : 0);
    std::vector<forge::DemoEpisode> tr(track ? N : 0);
    RolloutResult r;
    const auto t0 = Clock::now();
    forge::Env::HostCopy h;
    env->download(h);
    for (int t = 0, d = 0; r.episodes < N && t < 2 * task->max_steps; ++t) {
        const int k = t % c.exec;
        if (k == 0) {  // a decision: fresh images, a new chunk
            rig->render(h, D);
            if (trig) trig->render(h, D);
            if (cam_video && !ended[0]) {  // env 0's cameras, 2 per row (p15f)
                const int nc = task->cameras, cols = std::min(2, nc), rows = (nc + cols - 1) / cols;
                const int CW = RS.max_w(), CH = RS.max_h();  // a cell: the largest camera
                const size_t row_bytes = size_t(cols) * CW * 3;
                std::vector<uint8_t> grid(row_bytes * size_t(rows) * CH, 0), one(RS.max_bytes());
                for (int j = 0; j < nc; ++j) {
                    rig->camera().copy_rgb(0, j, one.data());
                    rig->finish(0, j, one.data(), RS.w[size_t(j)], RS.h[size_t(j)]);  // as the cameras would
                    const int gx = j % cols, gy = j / cols, W = RS.w[size_t(j)];
                    for (int y = 0; y < RS.h[size_t(j)]; ++y)
                        std::memcpy(grid.data() + (size_t(gy) * CH + y) * row_bytes + size_t(gx) * CW * 3,
                                    one.data() + size_t(y) * W * 3, size_t(W) * 3);
                }
                std::fwrite(grid.data(), 1, grid.size(), cam_video);
            }
            // each env's images (copy out of the atlas, halve, the camera's effects) on all CPU
            // threads (p15q: the effects made this the slow part; each env is its own work)
            auto images = [&](int part) {
                std::vector<uint8_t>& tf = tfull_t[size_t(part)];
                std::vector<uint8_t>& fu = full_t[size_t(part)];
                for (int e = int(int64_t(N) * part / threads); e < int(int64_t(N) * (part + 1) / threads); ++e) {
                    size_t o = size_t(e) * tframe;  // each camera's image in turn (p15p)
                    for (int j = 0; j < (tgpu ? 0 : TSC); ++j) {
                        const int cam = c.tcams[size_t(j)];
                        tr_rig.camera().copy_rgb(e, cam, tf.data());
                        halve(tf.data(), c.trender.w[size_t(cam)], c.trender.h[size_t(cam)], tsimg.data() + o);
                        tr_rig.finish(e, cam, tsimg.data() + o, TSS.w[size_t(j)], TSS.h[size_t(j)]);
                        o += TSS.bytes(j);
                    }
                    for (int j = 0; j < TC; ++j)
                        rig->camera().copy_rgb(e, c.info.cameras[j], timg.data() + (size_t(e) * TC + j) * tone);
                    o = size_t(e) * sframe;
                    for (int j = 0; j < (sgpu ? 0 : SC); ++j) {
                        const int cam = c.scams[size_t(j)];
                        rig->camera().copy_rgb(e, cam, fu.data());
                        halve(fu.data(), RS.w[size_t(cam)], RS.h[size_t(cam)], simg.data() + o);
                        rig->finish(e, cam, simg.data() + o, SS.w[size_t(j)], SS.h[size_t(j)]);  // p15q: the camera's effects
                        o += SS.bytes(j);
                    }
                }
            };
            if (!sgpu || TC > 0) {
                std::vector<std::thread> pool;
                for (int part = 1; part < threads; ++part) pool.emplace_back(images, part);
                images(0);
                for (auto& th : pool) th.join();
            }
            if (sgpu) {  // p15y: the student's images on the GPU; the host copy only for the buffer
                sgpu->run(dimg.data(), c.stream);
                if (rec)
                    CUDA_CHECK(cudaMemcpyAsync(simg.data(), dimg.data(), simg.size(), cudaMemcpyDeviceToHost, c.stream));
                if (tgpu) tgpu->run(tdimg.data(), c.stream);
                CUDA_CHECK(cudaStreamSynchronize(c.stream));
            }
            for (int e = 0; e < N; ++e)
                std::copy(h.obs.begin() + size_t(e) * D, h.obs.begin() + size_t(e) * D + task->state,
                          st.begin() + size_t(e) * task->state);
            if (need_teacher && c.teacher) {
                for (auto& z : noise) z = c.teacher_zero_noise ? 0.0f : gauss(c.rng);
                c.teacher->run(N, timg.data(), st.data(), tx.data(), noise.data(), tchunk.data());
            } else if (need_teacher && c.tstudent) {  // a student teacher (p15d): its mean action
                for (size_t i = 0; i < st.size(); ++i)
                    tnst[i] = (st[i] - c.tmean[i % task->state]) / c.tstd[i % task->state];
                CUDA_CHECK(cudaMemcpyAsync(tdstate.data(), tnst.data(), tnst.size() * 4, cudaMemcpyHostToDevice, c.stream));
                if (!tgpu)
                    CUDA_CHECK(cudaMemcpyAsync(tdimg.data(), tsimg.data(), tsimg.size(), cudaMemcpyHostToDevice, c.stream));
                const float* th0 = d == 0 ? nullptr : thid.data();
                const float* ta = c.tstudent->forward(tdstate.data(), tdimg.data(), nullptr, nullptr, th0, 1, N, c.stream);
                CUDA_CHECK(cudaMemcpyAsync(tchunk.data(), ta, tchunk.size() * 4, cudaMemcpyDeviceToHost, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(thid.data(), c.tstudent->last_hidden(), thid.size() * 4,
                                           cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaStreamSynchronize(c.stream));
            } else if (need_teacher) {  // the scripted expert: its action for this state (chunk 1)
                if (gpu) {
                    env->expert_actions(dexp.data());
                    const auto es = static_cast<cudaStream_t>(env->stream());
                    CUDA_CHECK(cudaMemcpyAsync(tchunk.data(), dexp.data(), tchunk.size() * 4, cudaMemcpyDeviceToHost, es));
                    CUDA_CHECK(cudaStreamSynchronize(es));
                } else {
                    env->expert_actions(tchunk.data());
                }
            }
            if (student_acts) {
                for (size_t i = 0; i < st.size(); ++i) nst[i] = (st[i] - c.mean[i % task->state]) / c.stdev[i % task->state];
                CUDA_CHECK(
                    cudaMemcpyAsync(dstate.data(), nst.data(), nst.size() * 4, cudaMemcpyHostToDevice, c.stream));
                if (!sgpu)
                    CUDA_CHECK(cudaMemcpyAsync(dimg.data(), simg.data(), simg.size(), cudaMemcpyHostToDevice, c.stream));
                const bool reset = d == 0 || (c.reset_every > 0 && d % c.reset_every == 0);
                const float* h0 = reset ? nullptr : hid.data();
                const float* a = c.student->forward(dstate.data(), dimg.data(), nullptr, nullptr, h0, 1, N, c.stream);
                CUDA_CHECK(cudaMemcpyAsync(plan.data(), a, plan.size() * 4, cudaMemcpyDeviceToHost, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(hid.data(), c.student->last_hidden(), hid.size() * 4,
                                           cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaStreamSynchronize(c.stream));
            } else {
                plan = tchunk;
            }
            if (rec)
                for (int e = 0; e < N; ++e) {
                    if (ended[e]) continue;
                    Episode& ep = cur[e];
                    ep.state.insert(ep.state.end(), st.begin() + size_t(e) * task->state,
                                    st.begin() + size_t(e + 1) * task->state);
                    ep.label.insert(ep.label.end(), tchunk.begin() + size_t(e) * CA,
                                    tchunk.begin() + size_t(e + 1) * CA);
                    ep.img.insert(ep.img.end(), simg.begin() + size_t(e) * sframe, simg.begin() + size_t(e + 1) * sframe);
                    if (c.aux_dim > 0) {
                        const size_t at = ep.aux.size();
                        ep.aux.resize(at + size_t(task->aux_dim));
                        task->aux(h.obs.data() + size_t(e) * D, ep.aux.data() + at);
                    }
                    ++ep.T;
                }
            ++d;
        }
        for (int e = 0; e < N; ++e)  // action k of the current chunk
            std::copy(plan.begin() + size_t(e) * CA + size_t(k) * task->act,
                      plan.begin() + size_t(e) * CA + size_t(k + 1) * task->act, act.begin() + size_t(e) * task->act);
        if (track)
            for (int e = 0; e < N; ++e) {
                if (ended[e]) continue;
                auto& ep = tr[e];
                const auto o = h.obs.begin() + size_t(e) * D;
                ep.obs.insert(ep.obs.end(), o, o + D);
                const auto x = tchunk.begin() + size_t(e) * CA + size_t(k) * task->act;
                ep.expert.insert(ep.expert.end(), x, x + task->act);
                const auto a = act.begin() + size_t(e) * task->act;
                ep.executed.insert(ep.executed.end(), a, a + task->act);
            }
        if (gpu) {
            dact.upload(act);
            env->step(dact.data());
        } else {
            env->step(act.data());
        }
        env->download(h);
        rig->note_step(h);  // p15q: a new look per episode
        if (trig) trig->note_step(h);
        const bool cut = max_steps > 0 && t + 1 >= max_steps;
        for (int e = 0; e < N; ++e) {
            if (ended[e]) continue;
            if (track) tr[e].reward.push_back(h.reward[e]);
            if (cut && !(h.terminated[e] || h.truncated[e])) {  // still running at max_steps: cut, not done
                ended[e] = 1;
                ++r.episodes;
                if (rec) {
                    rec->add(std::move(cur[e]));
                    cur[e] = Episode{};
                }
                continue;
            }
            if (!(h.terminated[e] || h.truncated[e])) continue;
            ended[e] = 1;
            ++r.episodes;
            const float* fo = h.final_obs.data() + size_t(e) * D;
            const bool ok = task->done_ok(fo, h.terminated[e] != 0);
            if (ok) {
                ++r.done;
                r.steps_done += t + 1;
            }
            if (track) {
                tr[e].final_obs.assign(fo, fo + D);
                tr[e].success = ok;
                track->write(tr[e]);
                tr[e] = forge::DemoEpisode{};
            }
            if (rec) {
                rec->add(std::move(cur[e]));
                cur[e] = Episode{};
            }
        }
    }
    r.seconds = since(t0);
    return r;
}

// --demos (p15v): record_app --student_images's file, read a group of episodes at a time.
// Each pass over the file takes every episode once, in a new random order.
struct DemoSource {
    forge::DemoIndex index;
    pipeline::ImageSizes SS;  // the student's images (each top-left in the file's tile)
    int group = 256;
    std::vector<int> order;
    size_t next = 0;
    std::mt19937_64 rng;
    size_t frames = 0;  // all the file's decisions
    std::vector<int> pick() {
        std::vector<int> ids;
        const int n = std::min(group, int(index.episodes.size()));
        while (int(ids.size()) < n) {
            if (next >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                next = 0;
            }
            ids.push_back(order[next++]);
        }
        return ids;
    }
    // index episode i as the rollouts' Episode (state: obs 0..state-1, label: the expert's
    // action, aux from the obs, the student's images)
    Episode episode(std::FILE* f, int i) const {
        const forge::DemoIndexEpisode& d = index.episodes[size_t(i)];
        if (d.frames != d.steps)
            throw std::runtime_error(index.path + ": an episode has " + std::to_string(d.frames) + " frames for " +
                                     std::to_string(d.steps) + " steps (record it with --image_every 1)");
        const std::vector<uint8_t> raw = forge::read_demo_images(f, index, d);
        const int D = index.obs_cols, T = d.steps, X = task->aux_dim;
        const size_t tile = size_t(index.images.width) * index.images.height * 3, fb = index.images.frame_bytes();
        Episode ep;
        ep.T = T;
        ep.state.resize(size_t(T) * task->state);
        ep.label = d.expert;
        if (X > 0) ep.aux.resize(size_t(T) * X);
        ep.img.resize(size_t(T) * SS.total());
        for (int t = 0; t < T; ++t) {
            const float* o = d.obs.data() + size_t(t) * D;
            std::copy(o, o + task->state, ep.state.begin() + size_t(t) * task->state);
            if (X > 0) task->aux(o, ep.aux.data() + size_t(t) * X);
            uint8_t* dst = ep.img.data() + size_t(t) * SS.total();
            for (int j = 0; j < SS.cams(); ++j) {
                const uint8_t* src = raw.data() + size_t(t) * fb + size_t(j) * tile;
                const size_t row = size_t(SS.w[size_t(j)]) * 3;
                for (int y = 0; y < SS.h[size_t(j)]; ++y)
                    std::memcpy(dst + size_t(y) * row, src + size_t(y) * index.images.width * 3, row);
                dst += SS.bytes(j);
            }
        }
        return ep;
    }
    // the next group, decoded on 'threads' threads (each its own file handle)
    Buffer load(int threads) {
        const std::vector<int> ids = pick();
        std::vector<Episode> eps(ids.size());
        const int nt = std::max(1, std::min(threads, int(ids.size())));
        std::vector<std::thread> pool;
        std::vector<std::exception_ptr> err(static_cast<size_t>(nt));
        for (int k = 0; k < nt; ++k)
            pool.emplace_back([&, k]() {
                try {
                    std::FILE* f = std::fopen(index.path.c_str(), "rb");
                    if (!f) throw std::runtime_error("cannot open " + index.path);
                    for (size_t i = size_t(k); i < ids.size(); i += size_t(nt)) eps[i] = episode(f, ids[i]);
                    std::fclose(f);
                } catch (...) {
                    err[size_t(k)] = std::current_exception();
                }
            });
        for (auto& th : pool) th.join();
        for (auto& e : err)
            if (e) std::rethrow_exception(e);
        Buffer b;
        b.cap = size_t(-1);
        for (auto& e : eps) b.add(std::move(e));
        return b;
    }
};

// Host staging of one training batch, time major (row k * B + b), and its device copy.
struct TrainBatch {
    std::vector<float> state, label, mask, aux;
    std::vector<uint8_t> img;
    std::vector<int> shifts;
    forge::DeviceBuffer<float> dstate, dlabel, dmask, dy, loss, count, daux, dauxy, aux_loss;
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<int> dshifts;
    TrainBatch(int L, int B, int out, int cams, size_t frame, int aux_dim) {
        const size_t n = size_t(L) * B;
        state.resize(n * task->state), label.resize(n * out), mask.resize(n), img.resize(n * frame);
        aux.resize(n * aux_dim);
        shifts.resize(n * cams * 2);
        dstate.resize(state.size()), dlabel.resize(label.size()), dmask.resize(n), dy.resize(label.size());
        loss.resize(1), count.resize(1), dimg.resize(img.size()), dshifts.resize(shifts.size());
        daux.resize(aux.size()), dauxy.resize(aux.size()), aux_loss.resize(1);
    }
};

// Episodes of a buffer with at least L decisions, each picked equally often.
struct Picker {
    std::vector<const Episode*> eps;
    Picker(const Buffer& b, int L) {
        for (const auto& e : b.eps)
            if (e.T >= L) eps.push_back(&e);
    }
    const Episode& pick(std::mt19937_64& rng) const {
        return *eps[std::uniform_int_distribution<size_t>(0, eps.size() - 1)(rng)];
    }
};

struct TrainLoss {
    double chunk = 0, aux = 0;  // means over the steps
};

// p15w: a progress line every 'every' Adam steps of a round (a long round printed nothing
// until its end): steps done, the loss over the last ones, time so far, time left
struct Progress {
    int done = 0, total = 0, every = 1000, round = 0;
    double sum = 0, aux = 0;
    int n = 0;
    Clock::time_point t0 = Clock::now();
    void step(double l, double la) {
        ++done, ++n, sum += l, aux += la;
        if (every <= 0 || (done % every != 0 && done != total)) return;
        const double s = since(t0), left = done > 0 ? s / done * (total - done) : 0.0;
        std::printf("round %d: step %d / %d, loss %.4f, aux loss %.4f (the last %d steps); %.1f min, about %.1f min left\n",
                    round, done, total, sum / n, aux / n, n, s / 60.0, left / 60.0);
        std::fflush(stdout);
        sum = aux = 0.0, n = 0;
    }
};

// 'steps' Adam steps on windows of the two buffers. Returns the mean losses.
TrainLoss train(Ctx& c, const Buffer& teach, const Buffer& dag, float teacher_frac, temper::Adam& adam,
                temper::GradClip& clip, TrainBatch& tb, int steps, int L, int B, int burn_in,
                Progress* prog = nullptr) {
    const Picker pt(teach, L), pd(dag, L);
    if (pt.eps.empty() && pd.eps.empty()) throw std::runtime_error("no episode has --seq decisions");
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    const int out = c.student->config().act_dim;
    const size_t frame = c.student->config().frame_bytes();
    std::uniform_int_distribution<int> shift(0, 2 * temper::StudentPolicy::kShiftPad);
    const bool use_aux = c.aux_dim > 0 && c.aux_weight > 0.0f;
    const int X = c.aux_dim;
    double sum = 0, aux_sum = 0;
    for (int it = 0; it < steps; ++it) {
        float masked = 0;
        for (int b = 0; b < B; ++b) {
            const bool from_teacher = pd.eps.empty() || (!pt.eps.empty() && u01(c.rng) < teacher_frac);
            const Episode& ep = (from_teacher ? pt : pd).pick(c.rng);
            const int s0 = std::uniform_int_distribution<int>(0, ep.T - L)(c.rng);
            for (int k = 0; k < L; ++k) {
                const size_t row = size_t(k) * B + b, t = size_t(s0 + k);
                for (int j = 0; j < task->state; ++j)
                    tb.state[row * task->state + j] = (ep.state[t * task->state + j] - c.mean[j]) / c.stdev[j];
                std::memcpy(&tb.label[row * out], &ep.label[t * out], size_t(out) * sizeof(float));
                std::memcpy(&tb.img[row * frame], &ep.img[t * frame], frame);
                if (use_aux)
                    for (int j = 0; j < X; ++j)
                        tb.aux[row * X + j] = (ep.aux[t * X + j] - c.aux_mean[j]) / c.aux_std[j];
                tb.mask[row] = (s0 == 0 || k >= burn_in) ? 1.0f : 0.0f;
                masked += tb.mask[row];
            }
        }
        for (auto& v : tb.shifts) v = shift(c.rng);
        auto up = [&](void* dst, const void* src, size_t bytes) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, c.stream));
        };
        up(tb.dstate.data(), tb.state.data(), tb.state.size() * 4);
        up(tb.dlabel.data(), tb.label.data(), tb.label.size() * 4);
        up(tb.dmask.data(), tb.mask.data(), tb.mask.size() * 4);
        up(tb.dimg.data(), tb.img.data(), tb.img.size());
        up(tb.dshifts.data(), tb.shifts.data(), tb.shifts.size() * 4);
        up(tb.count.data(), &masked, 4);
        CUDA_CHECK(cudaMemsetAsync(tb.loss.data(), 0, 4, c.stream));
        if (use_aux) {
            up(tb.daux.data(), tb.aux.data(), tb.aux.size() * 4);
            CUDA_CHECK(cudaMemsetAsync(tb.aux_loss.data(), 0, 4, c.stream));
        }
        const float* y = c.student->forward(tb.dstate.data(), tb.dimg.data(), tb.dshifts.data(), nullptr, nullptr, L, B,
                                            c.stream);
        temper::student::masked_mse(y, tb.dlabel.data(), tb.dmask.data(), tb.count.data(), L * B, out, tb.dy.data(),
                                    tb.loss.data(), c.stream);
        if (use_aux)
            temper::student::masked_mse(c.student->aux(), tb.daux.data(), tb.dmask.data(), tb.count.data(), L * B, X,
                                        tb.dauxy.data(), tb.aux_loss.data(), c.stream);
        c.student->backward(tb.dy.data(), c.stream, use_aux ? tb.dauxy.data() : nullptr, c.aux_weight);
        clip.compute(1.0f, c.stream);
        adam.step(c.stream, clip.scale());
        float l = 0, la = 0;
        CUDA_CHECK(cudaMemcpyAsync(&l, tb.loss.data(), 4, cudaMemcpyDeviceToHost, c.stream));
        if (use_aux) CUDA_CHECK(cudaMemcpyAsync(&la, tb.aux_loss.data(), 4, cudaMemcpyDeviceToHost, c.stream));
        CUDA_CHECK(cudaStreamSynchronize(c.stream));  // also: the host buffers are free again
        sum += l;
        aux_sum += la;
        if (prog) prog->step(l, la);
    }
    return TrainLoss{sum / std::max(1, steps), aux_sum / std::max(1, steps)};
}

// --demos (p15v): 'steps' Adam steps, the teacher's windows from the file, a group of
// episodes at a time (per_group steps each; the next group loads meanwhile).
TrainLoss train_demos(Ctx& c, DemoSource& src, const Buffer& dag, float teacher_frac, temper::Adam& adam,
                      temper::GradClip& clip, TrainBatch& tb, int steps, int L, int B, int burn_in, int per_group,
                      int threads, Progress* prog) {
    TrainLoss sum;
    int done = 0;
    std::future<Buffer> next = std::async(std::launch::async, [&]() { return src.load(threads); });
    while (done < steps) {
        const Buffer group = next.get();
        const int n = std::min(per_group, steps - done);
        if (done + n < steps) next = std::async(std::launch::async, [&]() { return src.load(threads); });
        const TrainLoss l = train(c, group, dag, teacher_frac, adam, clip, tb, n, L, B, burn_in, prog);
        sum.chunk += l.chunk * n, sum.aux += l.aux * n;
        done += n;
    }
    sum.chunk /= std::max(1, steps), sum.aux /= std::max(1, steps);
    return sum;
}

void save(Ctx& c, const std::string& path, int round) {
    temper::Checkpoint k;
    k.algo = "student";
    k.task = task->name;
    k.obs_dim = task->obs;
    k.act_dim = task->act;
    k.iteration = round;
    c.student->save(k);
    k.layer_sizes["student_run"] = c.scams;  // the cameras, then exec
    k.layer_sizes["student_run"].push_back(c.exec);
    k.arrays["state_mean"] = c.mean;
    k.arrays["state_std"] = c.stdev;
    if (c.aux_dim > 0) {
        k.arrays["aux_mean"] = c.aux_mean;
        k.arrays["aux_std"] = c.aux_std;
    }
    k.save(path);
}

void print(const char* who, const RolloutResult& r) {
    std::printf("%s: done (%s) %d / %d (%.1f%%), mean %.0f steps (%.0f s)\n", who,
                task->done_text.c_str(), r.done,
                r.episodes, 100.0 * r.done / std::max(1, r.episodes), r.steps_done / std::max(1, r.done), r.seconds);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        forge::Config cfg = forge::Config::from_cli(argc, argv);
        task = &pipeline::vision_task(cfg.get_string("task", "openarm_pick_place"));
        const std::string teacher_path = cfg.get_string("teacher", "runs/oa_vla12_d1.onnx");
        const bool expert = teacher_path == "expert";  // the task's scripted expert teaches (p15b)
        const bool student_teacher =  // a trained student teaches (p15d)
            teacher_path.size() > 4 && teacher_path.compare(teacher_path.size() - 4, 4, ".bin") == 0;
        const int image_size = cfg.get_int("image_size", 128);
        const size_t dot = teacher_path.rfind(".onnx");
        const std::string base = dot == std::string::npos ? teacher_path : teacher_path.substr(0, dot);
        const std::string info_path = cfg.get_string("info", base + "_openarm.txt");
        const std::string device = cfg.get_string("device", "cpu"), backend = cfg.get_string("backend", "gpu");
        std::vector<int> scams = parse_cameras(cfg.get_string("student_cameras", task->student_cameras));
        int exec = cfg.get_int("exec", expert || student_teacher ? 1 : 3);
        const int envs = cfg.get_int("envs", 512), teacher_envs = cfg.get_int("teacher_envs", 1024);
        const int rounds = cfg.get_int("rounds", 6), data_seed = cfg.get_int("data_seed", 5000);
        const int teacher_frames = cfg.get_int("teacher_frames", 100000);
        const int dagger_frames = cfg.get_int("dagger_frames", 100000);
        const float teacher_frac = cfg.get_float("teacher_frac", 0.5f);
        const int train_steps = cfg.get_int("train_steps", 1500), B = cfg.get_int("batch", 32);
        const int dagger_train_steps = cfg.get_int("dagger_train_steps", train_steps);
        const bool teacher_round = cfg.get_bool("teacher_round", false);
        const bool keep_rounds = cfg.get_bool("keep_rounds", false);
        const int reset_every = cfg.get_int("reset_every", 0);
        // the student's DAgger episodes end after this many steps (p15e; 0: the task's limit)
        const int dagger_max_steps = cfg.get_int("dagger_max_steps", 0);
        const std::string teacher_noise = cfg.get_string("teacher_noise", "fresh");
        const int L = cfg.get_int("seq", 16), burn_in = cfg.get_int("burn_in", 5);
        const float lr = cfg.get_float("lr", 3e-4f);
        const int seed = cfg.get_int("seed", 1);
        const std::string out = cfg.get_string("out", "runs/student.bin"), load = cfg.get_string("load", "");
        const int eval_envs = cfg.get_int("eval_envs", 500), eval_seed = cfg.get_int("eval_seed", 1000);
        const bool eval_teacher = cfg.get_bool("eval_teacher", false);
        const std::string record = cfg.get_string("record", "");
        // p15f: a video of env 0's cameras during the eval (needs ffmpeg)
        const std::string camera_video = cfg.get_string("camera_video", "");
        // p15v: BC from IK data on disk (record_app --student_images)
        const std::string demos = cfg.get_string("demos", "");
        const int demo_group = cfg.get_int("demo_group", 256), demo_steps_opt = cfg.get_int("demo_steps", 0);
        // p15w: a progress line every this many Adam steps (0: none)
        const int progress_every = cfg.get_int("progress_every", 1000);
        const bool aux_given = cfg.has("aux_weight");
        float aux_weight = cfg.get_float("aux_weight", task->aux_dim > 0 ? 1.0f : 0.0f);
        for (const auto& k : cfg.unused_keys())
            std::fprintf(stderr, "warning: unknown option '%s' (typo?)\n", k.c_str());
        if (backend != "gpu" && backend != "cpu") throw std::runtime_error("backend must be gpu or cpu");
        if (!record.empty() && eval_envs <= 0) throw std::runtime_error("--record needs --eval_envs > 0");
        if (teacher_noise != "fresh" && teacher_noise != "zero")
            throw std::runtime_error("teacher_noise must be fresh or zero");
        if (aux_weight < 0.0f) throw std::runtime_error("aux_weight must be >= 0");
        if (aux_weight > 0.0f && task->aux_dim == 0) throw std::runtime_error("--aux_weight: " + task->name + " has no aux targets");
        if (device != "cpu" && device != "cuda") throw std::runtime_error("device must be cpu or cuda");
        if (dagger_train_steps < 0 || train_steps < 0) throw std::runtime_error("train steps must be >= 0");
        if (envs <= 0 || teacher_envs <= 0 || rounds < 0 || B <= 0 || L <= 0 || burn_in < 0 || burn_in >= L)
            throw std::runtime_error("bad sizes (envs, teacher_envs, rounds, batch, seq, burn_in < seq)");

        Ctx c;
        std::unique_ptr<vla::Model> onnx;
        std::unique_ptr<temper::StudentPolicy> tstudent;
        // the render sizes (the student sees half): camera 0 --image_size wide, each camera its
        // real shape (p15p: openarm_drawer 512 -> head 512 x 288, wrists 384 x 240; students
        // 256 x 144 and 192 x 120)
        auto render_sizes = [&](int width) {
            const pipeline::ImageSizes s = task->image_sizes(width, true);
            for (int k = 0; k < s.cams(); ++k)
                if (std::min(s.w[size_t(k)], s.h[size_t(k)]) < 72)
                    throw std::runtime_error("image_size: every camera's image must be at least 72 x 72 (the student's "
                                             "36 x 36); " + std::to_string(width) + " makes " + s.text());
            return s;
        };
        if (student_teacher) {
            c.render = render_sizes(image_size);
            const temper::Checkpoint k = temper::Checkpoint::load(teacher_path);
            if (k.task != task->name) throw std::runtime_error(teacher_path + ": a student for " + k.task + ", not " + task->name);
            const temper::StudentConfig tc = temper::StudentPolicy::config_from(k);
            auto it = k.layer_sizes.find("student_run");
            if (it == k.layer_sizes.end() || it->second.size() < 2) throw std::runtime_error(teacher_path + ": no student_run");
            if (tc.state_dim != task->state || tc.act_dim != task->act || it->second.back() != 1)
                throw std::runtime_error(teacher_path + ": the teacher must act every step with one action (chunk 1, exec 1) "
                                                        "on " + task->name + "'s state");
            const int tmax = rounds > 0 ? std::max({envs, teacher_envs, eval_envs, 1}) : std::max(1, eval_envs);
            tstudent = std::make_unique<temper::StudentPolicy>(tc, tmax, 1);
            tstudent->load(k);
            c.tstudent = tstudent.get();
            c.tcams.assign(it->second.begin(), it->second.end() - 1);
            c.trender = task->image_sizes(pipeline::render_width_for(*task, tc, c.tcams, teacher_path), true);
            c.tmean = k.array("state_mean");
            c.tstd = k.array("state_std");
            c.chunk = 1;
        } else if (expert) {
            c.render = render_sizes(image_size);
            c.chunk = 1;
        } else {
            c.info = read_info(info_path);
            onnx = std::make_unique<vla::Model>(teacher_path, device == "cuda");
            const vla::Model& teacher = *onnx;
            if (int(c.info.cameras.size()) != teacher.cams || teacher.size % 2 != 0)
                throw std::runtime_error("the teacher's cameras do not match its info file");
            if (int(c.info.text.size()) != teacher.text_dim) throw std::runtime_error("text vector size does not match");
            if (teacher.state_dim != task->state || teacher.act != task->act)
                throw std::runtime_error("the teacher takes state " + std::to_string(teacher.state_dim) + " and gives " +
                                         std::to_string(teacher.act) + " actions; " + task->name + " needs " +
                                         std::to_string(task->state) + " and " + std::to_string(task->act));
            if (!task->square())
                throw std::runtime_error("an ONNX VLA teacher takes square images; " + task->name +
                                         "'s cameras are not square (use --teacher expert or a student .bin)");
            c.teacher = onnx.get();
            c.render = render_sizes(teacher.size);
            c.chunk = teacher.chunk;
        }
        c.backend = backend == "gpu" ? forge::EnvBackend::kGpu : forge::EnvBackend::kCpu;
        c.gpu_images = cfg.get_bool("gpu_images", false);  // p15y
        if (c.gpu_images) std::printf("dagger_app: the students' images made on the GPU (--gpu_images true)\n");
        c.rng.seed(uint64_t(seed));
        CUDA_CHECK(cudaStreamCreate(&c.stream));
        // buffers for what this run does (p15h): with --rounds 0 only the eval's envs
        const int max_tb = rounds > 0 ? std::max({envs, teacher_envs, eval_envs, L * B}) : std::max(1, eval_envs);
        std::unique_ptr<temper::StudentPolicy> student;
        if (!load.empty() && !aux_given) {  // --load: the default follows the checkpoint
            const temper::StudentConfig lc = temper::StudentPolicy::config_from(temper::Checkpoint::load(load));
            if (lc.aux_dim == 0) aux_weight = 0.0f;
        }
        temper::StudentConfig sc{task->state, int(scams.size()), 0, c.chunk * task->act, 256,
                                 aux_weight > 0.0f ? task->aux_dim : 0};
        sc = pipeline::with_images(sc, c.render.half().of(scams), *task);
        if (!load.empty()) {
            const temper::Checkpoint k = temper::Checkpoint::load(load);
            sc = temper::StudentPolicy::config_from(k);
            auto it = k.layer_sizes.find("student_run");
            if (it == k.layer_sizes.end() || it->second.size() < 2) throw std::runtime_error(load + ": no student_run");
            scams.assign(it->second.begin(), it->second.end() - 1);
            exec = it->second.back();
            student = std::make_unique<temper::StudentPolicy>(sc, max_tb, uint64_t(seed));
            student->load(k);
            c.mean = k.array("state_mean");
            c.stdev = k.array("state_std");
            if (sc.aux_dim > 0) {
                c.aux_mean = k.array("aux_mean");
                c.aux_std = k.array("aux_std");
            }
            if (aux_weight > 0.0f && sc.aux_dim != task->aux_dim)
                throw std::runtime_error(load + ": this student has no aux head (use --aux_weight 0)");
        } else {
            student = std::make_unique<temper::StudentPolicy>(sc, max_tb, uint64_t(seed));
        }
        if (sc.state_dim != task->state) throw std::runtime_error("the student is not for " + task->name);
        if (sc.act_dim != c.chunk * task->act)
            throw std::runtime_error("the student's chunk does not fit this teacher (the expert: chunk 1)");
        if (!(pipeline::student_images(sc) == c.render.half().of(scams))) {
            if (!load.empty()) pipeline::render_width_for(*task, sc, scams, load);  // throws: retrain
            throw std::runtime_error("the student's images (" + pipeline::student_images(sc).text() +
                                     ") do not fit this teacher and --image_size (cameras " +
                                     c.render.half().of(scams).text() + " after halving; --image_size = 2 x the "
                                     "student's camera 0 width at its real shape)");
        }
        if (exec < 1 || exec > c.chunk) throw std::runtime_error("exec must be 1 .. the chunk length (the expert: 1)");
        c.scams = scams;
        c.exec = exec;
        c.reset_every = std::max(0, reset_every);
        c.teacher_zero_noise = teacher_noise == "zero";
        c.aux_dim = sc.aux_dim;
        c.aux_weight = sc.aux_dim > 0 ? aux_weight : 0.0f;
        c.student = student.get();
        DemoSource src;
        int demo_steps = 0;
        const int load_threads = std::max(1, std::min(int(std::thread::hardware_concurrency()), 16));
        if (!demos.empty()) {  // p15v: the file must hold what this student sees, labeled by the expert
            if (!expert) throw std::runtime_error("--demos: needs --teacher expert (its labels are the expert's)");
            if (demo_group < 1 || demo_steps_opt < 0) throw std::runtime_error("demo_group >= 1, demo_steps >= 0");
            src.index = forge::index_demo_file(demos);
            const forge::DemoIndex& x = src.index;
            src.SS = c.render.half().of(scams);
            if (x.task != task->name || x.obs_dim != task->obs || x.act_dim != task->act)
                throw std::runtime_error(demos + ": task " + x.task + " (obs " + std::to_string(x.obs_dim) + ", act " +
                                         std::to_string(x.act_dim) + "), not " + task->name);
            if (x.episodes.empty()) throw std::runtime_error(demos + ": no episodes");
            if (x.images.cameras != src.SS.cams() || x.images.width != src.SS.max_w() ||
                x.images.height != src.SS.max_h() || x.images.every != exec)
                throw std::runtime_error(demos + ": its images (" + std::to_string(x.images.cameras) + " cameras in " +
                                         std::to_string(x.images.width) + " x " + std::to_string(x.images.height) +
                                         " tiles, every " + std::to_string(x.images.every) + " steps) are not this "
                                         "student's (" + src.SS.text() + ", every " + std::to_string(exec) +
                                         " steps): record it with record_app --student_images true, the same "
                                         "--image_size and --image_every " + std::to_string(exec));
            std::ifstream sf(demos + ".student");
            if (!sf) throw std::runtime_error("--demos: no " + demos + ".student (record_app --student_images writes it)");
            std::string key, val, file_cams;
            int file_size = 0;
            while (sf >> key >> val) {
                if (key == "student_cameras") file_cams = val;
                if (key == "image_size") file_size = std::stoi(val);
            }
            if (parse_cameras(file_cams) != scams || file_size != image_size)
                throw std::runtime_error(demos + ": recorded with cameras " + file_cams + " at --image_size " +
                                         std::to_string(file_size) + "; this run: --student_cameras / --image_size " +
                                         std::to_string(image_size) + " must be the same");
            for (const auto& e : x.episodes) src.frames += size_t(e.steps);
            src.group = demo_group;
            src.order.resize(x.episodes.size());
            for (size_t i = 0; i < src.order.size(); ++i) src.order[i] = int(i);
            src.next = src.order.size();  // shuffled before the first pick
            src.rng.seed(uint64_t(data_seed) * 7919u + 3u);
            const double avg = double(src.frames) / double(x.episodes.size());
            demo_steps = demo_steps_opt > 0 ? demo_steps_opt
                                            : std::max(1, int(std::lround(2.0 * std::min(demo_group, int(x.episodes.size())) *
                                                                          avg / double(L * B))));
            std::printf("dagger_app: demos %s: %zu episodes, %zu decisions (%.0f per episode), %.1f GB of images "
                        "unpacked; groups of %d episodes, %d Adam steps each\n",
                        demos.c_str(), x.episodes.size(), src.frames, avg,
                        double(src.frames) * double(src.SS.total()) / (1024.0 * 1024.0 * 1024.0),
                        std::min(demo_group, int(x.episodes.size())), demo_steps);
        }
        std::string cams_txt;
        for (int k : scams) cams_txt += (cams_txt.empty() ? "" : ",") + std::to_string(k);
        char teacher_txt[256];
        if (student_teacher) {
            std::string tc_txt;
            for (int k : c.tcams) tc_txt += (tc_txt.empty() ? "" : ",") + std::to_string(k);
            std::snprintf(teacher_txt, sizeof(teacher_txt), "the student %s (%.2f M parameters, cameras %s at %s)",
                          teacher_path.c_str(), double(c.tstudent->num_params()) / 1e6, tc_txt.c_str(),
                          pipeline::student_images(c.tstudent->config()).text().c_str());
        } else if (expert)
            std::snprintf(teacher_txt, sizeof(teacher_txt), "the scripted expert (one action per state)");
        else
            std::snprintf(teacher_txt, sizeof(teacher_txt), "%s (cameras %d..., %dx%d, chunk %d, ONNX Runtime on %s)",
                          teacher_path.c_str(), c.info.cameras[0], c.render.w[0], c.render.h[0], c.chunk, device.c_str());
        std::printf("dagger_app: teacher %s; student CNN + GRU "
                    "%.2f M parameters (cameras %s at %s, GRU %d, chunk %d); a decision every %d steps%s\n",
                    teacher_txt, double(student->num_params()) / 1e6, cams_txt.c_str(),
                    pipeline::student_images(sc).text().c_str(), sc.hidden,
                    sc.act_dim / task->act, exec, load.empty() ? "" : (", from " + load).c_str());
        if (c.aux_weight > 0.0f)
            std::printf("dagger_app: aux head: the objects' pose from the images (%s' aux targets, %d numbers), "
                        "loss weight %.2f\n",
                        task->name.c_str(), c.aux_dim, double(c.aux_weight));
        const bool teacher_first = load.empty() || teacher_round;
        char round0[64];
        if (teacher_first && !demos.empty()) std::snprintf(round0, sizeof(round0), "BC on the demos");
        else if (teacher_first) std::snprintf(round0, sizeof(round0), "the teacher drives %d envs", teacher_envs);
        else std::snprintf(round0, sizeof(round0), "the student drives %d envs", envs);
        std::printf("dagger_app: %d rounds (round 0: %s; then the student %d), %d Adam steps (%d in the "
                    "student's rounds) of %d x %d-decision windows (burn-in %d, %.0f%% from the teacher's episodes); "
                    "buffers %d + %d decisions\n",
                    rounds, round0, envs, train_steps, dagger_train_steps, B, L, burn_in, 100.0 * teacher_frac,
                    teacher_frames, dagger_frames);
        {  // RAM (p15e): the images dominate; a round keeps every running episode's until it ends
            const double frame = double(sc.frame_bytes()), gb = 1.0 / (1024.0 * 1024.0 * 1024.0);
            const int dsteps = dagger_max_steps > 0 ? std::min(dagger_max_steps, task->max_steps) : task->max_steps;
            const double bufs = double(teacher_frames + dagger_frames) * frame * gb;
            const double round_peak = double(std::max(envs * dsteps, teacher_envs * task->max_steps / 3)) * frame * gb;
            std::printf("dagger_app: RAM for images: buffers up to %.1f GB, a round's running episodes up to %.1f GB "
                        "(%d envs x %d steps; --dagger_max_steps cuts it)\n",
                        bufs, round_peak, envs, dsteps);
            std::fflush(stdout);
        }

        std::vector<temper::Tensor*> P, G;
        student->params(P, G);
        temper::Adam adam(P, G, temper::AdamOptions{lr});
        temper::GradClip clip(G);
        TrainBatch tb(L, B, sc.act_dim, sc.cams, sc.frame_bytes(), sc.aux_dim);
        Buffer teach, dag;
        teach.cap = size_t(teacher_frames);
        dag.cap = size_t(dagger_frames);
        for (int round = 0; round < rounds; ++round) {
            const bool student_acts = round > 0 || (!load.empty() && !teacher_round);
            const int steps = student_acts ? dagger_train_steps : train_steps;
            if (!demos.empty() && !student_acts) {  // p15v: BC on the file, no rollout
                std::printf("round %d: BC on %s (%zu episodes)\n", round, demos.c_str(), src.index.episodes.size());
            } else {
                const RolloutResult r = rollout(c, student_acts, uint64_t(data_seed + round),
                                                student_acts ? envs : teacher_envs, student_acts ? &dag : &teach,
                                                nullptr, student_acts ? dagger_max_steps : 0);
                char who[96];
                std::snprintf(who, sizeof(who), "round %d, %s drives", round,
                              student_acts ? "the student" : "the teacher");
                print(who, r);
            }
            if (c.mean.empty() && !demos.empty()) {  // p15v: normalization from all the file's decisions
                const int X = c.aux_dim;
                std::vector<double> m(task->state, 0.0), v(task->state, 0.0), am(X, 0.0), av(X, 0.0);
                std::vector<float> a(size_t(std::max(1, task->aux_dim)));
                size_t n = 0;
                const int D = src.index.obs_cols;
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& ep : src.index.episodes)
                        for (int t = 0; t < ep.steps; ++t) {
                            const float* o = ep.obs.data() + size_t(t) * D;
                            if (X > 0) task->aux(o, a.data());
                            if (pass == 0) {
                                ++n;
                                for (int j = 0; j < task->state; ++j) m[j] += o[j];
                                for (int j = 0; j < X; ++j) am[j] += a[size_t(j)];
                            } else {
                                for (int j = 0; j < task->state; ++j) v[j] += (o[j] - m[j]) * (o[j] - m[j]);
                                for (int j = 0; j < X; ++j) av[j] += (a[size_t(j)] - am[j]) * (a[size_t(j)] - am[j]);
                            }
                        }
                    if (pass == 0) {
                        for (auto& q : m) q /= double(std::max<size_t>(1, n));
                        for (auto& q : am) q /= double(std::max<size_t>(1, n));
                    }
                }
                c.mean.resize(task->state), c.stdev.resize(task->state);
                for (int j = 0; j < task->state; ++j) {
                    c.mean[j] = float(m[j]);
                    c.stdev[j] = float(std::sqrt(v[j] / double(std::max<size_t>(1, n))) + 1e-6);
                }
                if (X > 0) {
                    c.aux_mean.resize(X), c.aux_std.resize(X);
                    for (int j = 0; j < X; ++j) {
                        c.aux_mean[j] = float(am[j]);
                        c.aux_std[j] = float(std::sqrt(av[j] / double(std::max<size_t>(1, n))) + 1e-3);
                    }
                }
            }
            if (c.mean.empty()) {  // state normalization from the teacher's decisions
                std::vector<double> m(task->state, 0.0), v(task->state, 0.0);
                size_t n = 0;
                for (const auto& ep : teach.eps)
                    for (int t = 0; t < ep.T; ++t, ++n)
                        for (int j = 0; j < task->state; ++j) m[j] += ep.state[size_t(t) * task->state + j];
                for (auto& x : m) x /= double(std::max<size_t>(1, n));
                for (const auto& ep : teach.eps)
                    for (int t = 0; t < ep.T; ++t)
                        for (int j = 0; j < task->state; ++j) {
                            const double q = ep.state[size_t(t) * task->state + j] - m[j];
                            v[j] += q * q;
                        }
                c.mean.resize(task->state);
                c.stdev.resize(task->state);
                for (int j = 0; j < task->state; ++j) {
                    c.mean[j] = float(m[j]);
                    c.stdev[j] = float(std::sqrt(v[j] / double(std::max<size_t>(1, n))) + 1e-6);
                }
            }
            if (c.aux_dim > 0 && c.aux_mean.empty()) {  // aux normalization, the same way
                const int X = c.aux_dim;
                std::vector<double> m(X, 0.0), v(X, 0.0);
                size_t n = 0;
                for (const auto& ep : teach.eps)
                    for (int t = 0; t < ep.T; ++t, ++n)
                        for (int j = 0; j < X; ++j) m[j] += ep.aux[size_t(t) * X + j];
                for (auto& x : m) x /= double(std::max<size_t>(1, n));
                for (const auto& ep : teach.eps)
                    for (int t = 0; t < ep.T; ++t)
                        for (int j = 0; j < X; ++j) {
                            const double q = ep.aux[size_t(t) * X + j] - m[j];
                            v[j] += q * q;
                        }
                c.aux_mean.resize(X);
                c.aux_std.resize(X);
                for (int j = 0; j < X; ++j) {
                    c.aux_mean[j] = float(m[j]);
                    c.aux_std[j] = float(std::sqrt(v[j] / double(std::max<size_t>(1, n))) + 1e-3);
                }
            }
            const auto t0 = Clock::now();
            Progress prog;
            prog.total = steps, prog.round = round, prog.every = progress_every;
            const TrainLoss loss =
                demos.empty() ? train(c, teach, dag, teacher_frac, adam, clip, tb, steps, L, B, burn_in, &prog)
                              : train_demos(c, src, dag, teacher_frac, adam, clip, tb, steps, L, B, burn_in, demo_steps,
                                            load_threads, &prog);
            char aux_txt[48] = "";
            if (c.aux_weight > 0.0f) std::snprintf(aux_txt, sizeof(aux_txt), ", aux loss %.4f", loss.aux);
            if (demos.empty())
                std::printf("round %d: buffers %zu + %zu episodes (%zu + %zu decisions); %d Adam steps, loss %.4f%s "
                            "(%.0f s)\n",
                            round, teach.eps.size(), dag.eps.size(), teach.frames, dag.frames, steps, loss.chunk,
                            aux_txt, since(t0));
            else
                std::printf("round %d: demos %zu episodes (%zu decisions) + DAgger buffer %zu episodes (%zu decisions); "
                            "%d Adam steps, loss %.4f%s (%.0f s)\n",
                            round, src.index.episodes.size(), src.frames, dag.eps.size(), dag.frames, steps, loss.chunk,
                            aux_txt, since(t0));
            std::fflush(stdout);
            save(c, out, round);
            if (keep_rounds) {
                const bool bin = out.size() > 4 && out.compare(out.size() - 4, 4, ".bin") == 0;
                const std::string kept =
                    (bin ? out.substr(0, out.size() - 4) : out) + "_r" + std::to_string(round) + ".bin";
                save(c, kept, round);
                std::printf("round %d: kept %s\n", round, kept.c_str());
            }
        }
        if (rounds > 0) std::printf("wrote %s\n", out.c_str());
        if (eval_envs > 0) {
            if (c.mean.empty()) throw std::runtime_error("nothing trained or loaded to evaluate");
            std::unique_ptr<forge::DemoWriter> writer;
            if (!record.empty()) writer = std::make_unique<forge::DemoWriter>(record, task->name, task->obs, task->act);
            FILE* cam = nullptr;
            if (!camera_video.empty()) {  // all the task's cameras of env 0, 2 per row, at the render size
                const forge::EnvOptions eo = task->env_options(1, 0, c.backend);
                const int fps = std::max(1, int(std::lround(1.0 / (double(eo.physics_dt) * eo.decimation) / c.exec)));
                const int cols = std::min(2, task->cameras), rows = (task->cameras + cols - 1) / cols;
                const std::string cmd = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " +
                                        std::to_string(cols * c.render.max_w()) + "x" +
                                        std::to_string(rows * c.render.max_h()) + " -r " +
                                        std::to_string(fps) + " -i - -c:v libx264 -preset veryfast -crf 18 "
                                        "-pix_fmt yuv420p \"" + camera_video + "\"";
                cam = popen(cmd.c_str(), "w");
                if (!cam) throw std::runtime_error("cannot start ffmpeg for --camera_video");
            }
            print("eval: student",
                  rollout(c, true, uint64_t(eval_seed), eval_envs, nullptr, writer.get(), 0, cam));
            if (cam) {
                pclose(cam);
                std::printf("wrote %s: env 0's %d cameras (%s), %s (each top left in its cell)\n", camera_video.c_str(),
                            task->cameras,
                            task->name == "openarm_drawer" || task->name == "openarm_stack" ||
                                    task->name == "openarm_handover"
                                ? "head, left wrist / ceiling, right wrist"
                                : "the task's order",
                            c.render.text().c_str());
            }
            if (writer)
                std::printf("recorded %d episodes (obs, the teacher's action, the student's action) to %s\n",
                            writer->episodes(), record.c_str());
            if (eval_teacher) print("eval: teacher", rollout(c, false, uint64_t(eval_seed), eval_envs, nullptr));
        }
        cudaStreamDestroy(c.stream);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
