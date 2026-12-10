#pragma once
// The vision tasks of the learning pipeline (refactor after Phase 11): everything the
// pipeline apps need to know about one task, in ONE place.
//
//   record_app (demos) -> VLA (vla_openarm.py) -> vla_eval_app (closed loop, DAgger)
//   -> dagger_app (CNN + GRU student) -> rl_finetune_app (PPO fine-tune); sandbox_app
//   --vla / --student shows the policies
//
// A new vision task: its task file in forge/env/tasks/ (physics, obs, reward, expert),
// a camera rig if it needs a new scene (apps/record_app/), and one entry in
// make_vision_tasks() (vision_task.cpp). The apps take everything else from here.
// (panda_pick and panda_pick_color, Phase 9, are older tasks with their own code in
// record_app and vla_eval_app; they are not pipeline tasks.)
//
// Builds without flux too (record_app headless): then make_rig is null
// (vision_task.cpp compiled with CRUCIBLE_NO_CAMERAS).
#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "common/image_look.h"
#include "forge/env/env.h"
#ifndef CRUCIBLE_NO_CAMERAS
#include "flux/batch_camera.h"
#else
namespace flux {
class BatchCamera;
}
#endif

namespace pipeline {

// Each camera's image size (p15p: cameras may differ: openarm_drawer's head 16:9, wrists 16:10).
struct ImageSizes {
    std::vector<int> w, h;  // per camera
    int cams() const { return int(w.size()); }
    size_t bytes(int c) const { return size_t(w[size_t(c)]) * size_t(h[size_t(c)]) * 3; }  // RGB8
    size_t total() const {  // all cameras' bytes
        size_t n = 0;
        for (int c = 0; c < cams(); ++c) n += bytes(c);
        return n;
    }
    int max_w() const { return w.empty() ? 0 : *std::max_element(w.begin(), w.end()); }
    int max_h() const { return h.empty() ? 0 : *std::max_element(h.begin(), h.end()); }
    size_t max_bytes() const { return size_t(max_w()) * size_t(max_h()) * 3; }  // fits any one camera's image
    ImageSizes half() const;                            // each / 2 (the students' 2x supersampling)
    ImageSizes of(const std::vector<int>& ids) const;   // these cameras only, in this order
    bool operator==(const ImageSizes& o) const { return w == o.w && h == o.h; }
    std::string text() const;                           // "256x144, 192x120, ..."
};

// The cameras of a task: draws all envs' images from the host copy of the state.
class CameraRig {
public:
    virtual ~CameraRig() = default;
    virtual void render(const forge::Env::HostCopy& h, int obs_dim) = 0;
    virtual const flux::BatchCamera& camera() const = 0;
    // p15q: what the real camera does to an image (blur, colour, noise: scene_look.h's
    // ImageLook), on env's camera cam's image after copy_rgb (and the apps' halving), in
    // place, any size. Thread safe. Default: nothing.
    virtual void finish(int env, int cam, uint8_t* rgb, int w, int h) const { (void)env, (void)cam, (void)rgb, (void)w, (void)h; }
    // p15q: call after every env step (h: just downloaded), also the steps it does not render:
    // the rig sees which episodes ended (a new episode: a new look at the next render)
    virtual void note_step(const forge::Env::HostCopy& h) { (void)h; }
    // p15y: what finish applies, for the GPU path (common/rig_gpu.h): env's camera cam's look
    // (null: finish does nothing) and the frame number finish passes it (the last render's)
    virtual const ImageLook* image_look(int env, int cam) const { (void)env, (void)cam; return nullptr; }
    virtual uint64_t look_frame() const { return 0; }
    // For rl_finetune_app --timing: seconds in forward kinematics / the Vulkan draw so far
    // (0 when the rig does not count them).
    virtual double fk_seconds() const { return 0.0; }
    virtual double draw_seconds() const { return 0.0; }
};

struct VisionTask {
    std::string name;            // forge's task name (EnvOptions::task)
    int act = 0;                 // action numbers per step
    int state = 0;               // the policy's state: the first 'state' numbers of obs (VLA and student)
    int vel_begin = 0, vel_end = 0;  // the joint velocities inside the state (act_train_app leaves them out)
    int obs = 0;                 // the full obs (the critic sees it, with the episode time)
    int max_steps = 0;           // episode limit
    int cameras = 0;             // camera ids 0 .. cameras - 1
    std::string student_cameras; // dagger_app's default --student_cameras ("0,1,3")
    float physics_dt = 0.002f;   // as the task's config file
    int decimation = 10;
    std::string done_text;       // what "done" means, for the eval lines
    // true when the episode ended in success: final obs, terminated (not a time limit)
    bool (*done_ok)(const float* final_obs, bool terminated) = nullptr;
    // The new episode's actions before its first decision (rl_finetune_app, sandbox): hold still.
    void (*hold_still)(float* act) = nullptr;
    // The aux head's targets from obs (dagger_app; aux_dim numbers). 0 / null: none.
    int aux_dim = 0;
    void (*aux)(const float* obs, float* out) = nullptr;
    // Env::set_task_input starts (rl_finetune_app --start_mix): how many numbers (0 = none) and
    // what they are, in order.
    int start_mix_dim = 0;
    std::string start_mix_names;
    // Each camera's real image size (p15p; openarm_drawer: the head ZED 1280 x 720, the wrists'
    // B0495 960 x 600); empty: square images, all the same. The apps' --image_size is camera
    // 0's width; every camera is its real size times the same scale (image_sizes()).
    std::vector<std::array<int, 2>> real_size;
    // The images of num_envs envs at sizes s (image_sizes()). null in a build without cameras
    // (CRUCIBLE_NO_CAMERAS).
    std::unique_ptr<CameraRig> (*make_rig)(const forge::RobotModel& m, int num_envs, const ImageSizes& s) = nullptr;

    // record_app: the gripper actions (--push_prob keeps them, --slip_prob opens one);
    // stream_frames: each env's frames go into its own zlib stream as they are rendered
    // (long episodes: keeping them raw would not fit in memory)
    std::vector<int> grips;
    bool stream_frames = false;

    // vla_eval_app: where a failed episode stopped. 'progress' holds progress_dim numbers per env:
    // progress_reset() at the episode start, progress_step() with each obs before a step;
    // at a failure fail_kind() names the stage it reached and fail_detail() prints the
    // numbers (without a newline). Strips: one column per strip_every steps, envs 0 ..
    // strip_envs - 1 only (0 = all).
    int progress_dim = 0;
    void (*progress_reset)(float* progress) = nullptr;
    void (*progress_step)(const float* obs, float* progress) = nullptr;
    const char* (*fail_kind)(const float* progress, const float* final_obs) = nullptr;
    std::string (*fail_detail)(const forge::RobotModel& m, const float* progress, const float* final_obs) = nullptr;
    int strip_every = 10, strip_envs = 0;
    // the VLA's info file (_openarm.txt) must name the task (false: files from before the
    // 'task' line are taken as this task)
    bool info_needs_task = true;

    forge::EnvOptions env_options(int envs, uint64_t seed, forge::EnvBackend backend) const;
    // Every camera's image size with camera 0 'width' wide (real_size scaled by width /
    // real width 0; square tasks: width x width). Throws when a size is not a whole number, or
    // (even = true: images rendered at twice the student's size and halved) is odd.
    ImageSizes image_sizes(int width, bool even = false) const;
    // The width of camera 0 that makes camera 'cam' 'w' wide (image_sizes(that)); throws when
    // there is no whole one.
    int width_for(int cam, int w) const;
    bool square() const { return real_size.empty(); }
    int critic() const { return obs + 1; }  // rl_finetune_app's critic input: obs + episode time
};

// The task by name; throws, listing the known tasks, for an unknown one.
const VisionTask& vision_task(const std::string& name);
// The task by name, or null.
const VisionTask* find_vision_task(const std::string& name);
std::vector<std::string> vision_task_names();
std::string vision_task_list();  // "openarm_pick_place, openarm_stack, openarm_handover, openarm_drawer"

// 2 x 2 box filter: [H][W][3] -> [H/2][W/2][3] (the students' 2x supersampled images;
// W and H even)
void halve(const uint8_t* in, int W, int H, uint8_t* out);
inline void halve(const uint8_t* in, int S, uint8_t* out) { halve(in, S, S, out); }

}  // namespace pipeline
