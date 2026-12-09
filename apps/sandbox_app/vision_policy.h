#pragma once
// Camera-driven policies in the sandbox, so a trained policy can be watched:
//   --student FILE   the CNN + GRU student (dagger_app's checkpoint; temper, cuDNN)
//   --vla FILE.onnx  the VLA (tools/vla_openarm.py --onnx; ONNX Runtime), --exec N
//   --vla FILE.vla   the VLA on temper (vla_export_temper.py, vla_rl_finetune_app), --exec N, --flow_steps N
//   --vla FILE.act   ACT on temper (act_train_app, Phase 13); temporal ensembling by default
//                    (--ensemble 0.01; --ensemble -1: --exec N actions of each chunk instead)
// for the vision tasks of apps/common/vision_task (openarm_pick_place, openarm_stack):
// their cameras, state and action sizes and hold-still action come from there.
// All envs decide together every 'exec' steps (one clock, as rl_finetune_app and dagger_app;
// an env whose episode starts between decisions holds still, gripper open, until
// the next one): at a decision the task's cameras render (the off-screen camera rig, 128 x 128; the student's
// halved to 64 x 64), the policy plans an action chunk, and the env runs the next
// 'exec' actions of it (the student: its own exec, from the checkpoint; the VLA:
// --exec), then decides again. The student's GRU memory carries from one decision to
// the next and starts from zero when its env starts a new episode. The VLA uses
// fresh flow noise at every decision (as vla_eval_app).
#include <memory>
#include <string>
#include <vector>

#include "forge/env/env.h"

namespace sandbox {

class VisionPolicy {
public:
    virtual ~VisionPolicy() = default;
    // h: the envs after the last step (obs, qpos; host). new_episode[e]: env e has
    // just started an episode (all envs before the first step). actions: host
    // [num_envs][VisionTask::act].
    virtual void act(const forge::Env::HostCopy& h, const std::vector<char>& new_episode, float* actions) = 0;
    virtual std::string describe() const = 0;
};

// Throw when the build lacks what they need (temper with cuDNN; ONNX Runtime).
// task: a vision task (the checkpoint must be for it)
std::unique_ptr<VisionPolicy> make_student_policy(const forge::RobotModel& m, int num_envs, const std::string& path,
                                                  const std::string& task);
// task: a vision task (the model must be for it: its _openarm.txt, or the .vla's task);
// noise: fresh (new flow noise at every plan) or zero (noise 0: the same answer for the same input);
// flow_steps: Euler steps of a .vla (0: the checkpoint's); ensemble >= 0: temporal
// ensembling with weight exp(-ensemble i) (any of them; -1: off)
std::unique_ptr<VisionPolicy> make_vla_policy(const forge::RobotModel& m, int num_envs, const std::string& path,
                                              int exec, const std::string& task, const std::string& noise,
                                              int flow_steps, float ensemble);

}  // namespace sandbox
