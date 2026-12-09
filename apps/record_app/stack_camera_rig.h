#pragma once
// Camera images of the two-arm OpenArm Cell envs (Phase 11 openarm_stack, Phase 12
// openarm_handover): the cell (both arms) from its meshes (openarm_cell.cmesh, the camera
// level of detail), the task's boxes in their colors (the stack's cubes, the handover's
// block), the drawn-only boxes (room floor, the gray spot), from the four cameras (head,
// left wrist, ceiling, right wrist; OpenArmStackTask::cameras, the same in both tasks),
// by flux::BatchCamera. Forward kinematics on the host from
// qpos, so it works with both env backends.
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "flux/batch_camera.h"
#include "forge/dynamics/robot_work.h"
#include "forge/env/tasks/openarm_stack.h"

// p15q: what the drawer's look randomization needs (all off: as before)
struct StackRigExtras {
    int env_quads = 0;          // per env, kept until changed (set_env_quads): the room
    bool shadows = false;       // each env's shadow map (flux BatchCameraOptions::shadows)
    int shadow_tile = 256;
    flux::Vec3 shadow_center{0, 0, 0}, shadow_half{1, 1, 1};
    bool lit_quads = false;     // the quads lit by the env's light (and shadowed)
};

class StackCameraRig {
public:
    using Extras = StackRigExtras;
    // A camera's small mount error (p15q), in its own frame: moved right, up, forward (m),
    // then turned by yaw (about its up), pitch (about its right), roll (about its view) (rad).
    struct ViewOffset {
        float right = 0, up = 0, forward = 0, yaw = 0, pitch = 0, roll = 0;
    };
    // The cameras of one env from its qpos (runs forward kinematics into w): kCameras views.
    using CamerasFn = std::function<void(const forge::ModelView& mv, const float* qpos, forge::DynamicsWork& w,
                                         flux::CameraView* out)>;
    // width[c] x height[c]: camera c's image (p15p: kCameras sizes). lod (p15g): the .cmesh's level of detail the
    // cameras draw: 0 all of the meshes' triangles (as the viewer), 1 the small one
    // (faster). cams (p15j): where the cameras are (null: OpenArmStackTask::cameras, the
    // cell's; openarm_drawer passes its real robot's)
    StackCameraRig(const forge::RobotModel& m, int num_envs, const std::vector<int>& width, const std::vector<int>& height,
                   const std::string& shader_dir,
                   const std::string& cmesh, int lod = 1, CamerasFn cams = nullptr, const Extras& extras = Extras{});
    // qpos: num_envs * nq (host); then the images are in camera()
    // obs (num_envs x obs_dim): needed when the task has boxes that follow the obs (the
    // handover's target border)
    void render(const float* qpos, const float* obs = nullptr, int obs_dim = 0);
    const flux::BatchCamera& camera() const { return *cam_; }
    // A real lens per env for camera cam (p15o, flux/lens.h, in this rig's image pixels):
    // that camera is then rendered as a pinhole wide enough for its lens and bent through it.
    void set_lens(int cam, const std::vector<flux::Lens>& per_env);
    void set_lens(int cam, int env, const flux::Lens& lens);  // one env's (p15q: a new episode's)
    // p15q: with a map made by lens_map() (shared: a few lenses for many envs)
    using LensMap = std::shared_ptr<const std::vector<float>>;
    LensMap lens_map(int cam, const flux::Lens& lens) const;
    void set_lens(int cam, int env, const flux::Lens& lens, LensMap map);
    // p15q, per env: its quads (Extras::env_quads of them; fewer: the rest empty), its light,
    // its links' colour changes (mesh_links() of them: rgb gains and a lift, linear light),
    // camera cam's mount error
    void set_env_quads(int env, const std::vector<flux::Quad>& quads);
    void set_lighting(int env, const flux::LightingSettings& s) { cam_->set_lighting(env, s); }
    void set_tints(int env, const std::vector<std::array<float, 4>>& per_link);
    void set_view_offset(int env, int cam, const ViewOffset& o);
    const std::vector<std::string>& mesh_links() const { return mesh_links_; }
    static constexpr int kCameras = forge::OpenArmStackTask::kCameras;
    // Seconds spent in render() so far: forward kinematics + quads (host), and the Vulkan
    // draw + copy of the atlas to the host. For timing only (rl_finetune_app --timing).
    double fk_seconds = 0, draw_seconds = 0;

private:
    const forge::RobotModel& m_;
    forge::OpenArmStackTask::Params p_;
    CamerasFn cams_;
    int n_ = 0;
    std::vector<int> mesh_bodies_, boxes_;  // the drawn boxes (m.boxes indices)
    std::vector<std::string> mesh_links_;
    Extras extras_;
    std::vector<float> tints_;               // empty: none set; else num_envs * links * 4
    std::vector<ViewOffset> offsets_;        // empty: none; else num_envs * kCameras
    std::vector<forge::RobotModel::VisualBox> moving_;  // drawn boxes that follow the obs (obs_xy >= 0)
    std::unique_ptr<flux::BatchCamera> cam_;
    forge::RobotWork work_;
    forge::DynamicsWork w_;
    std::vector<float> poses_;
    int quads_per_env_ = 0;
    std::vector<flux::Quad> quads_;
    std::vector<flux::CameraView> views_;
    std::vector<float> render_fovy_;  // per image (env * kCameras + cam): > 0: the lens's pinhole render
};
