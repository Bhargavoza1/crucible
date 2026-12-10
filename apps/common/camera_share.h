#pragma once
// p15y: whether the camera rigs made from now on share their atlas with CUDA
// (flux::BatchCameraOptions::cuda_share). dagger_app / rl_finetune_app --gpu_images set
// it before make_rig; the rigs read it when they make their BatchCamera.
namespace pipeline {

inline bool& camera_share() {
    static bool on = false;
    return on;
}

}  // namespace pipeline
