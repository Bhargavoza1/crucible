#pragma once
// A camera rig's student images made on the GPU (p15y, patch 3 of the renderer interop):
// from the rig's shared atlas (flux::BatchCamera cuda_share, pipeline::camera_share()),
// each camera's image through its lens, halved, with its look (CameraRig::image_look):
// the same bytes as the apps' CPU path (copy_rgb, halve, finish), straight into the
// student's input on the device. Per env: the cameras 'cams' in turn, each at the half of
// its render size (what ImageSizes::half().of(cams) lays out).
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "common/gpu_look.h"
#include "common/vision_task.h"

namespace pipeline {

class RigGpuImages {
public:
    // rig: made with camera_share() on; cameras: the task's (tiles per env); RS: every
    // camera's render size
    RigGpuImages(const CameraRig& rig, int num_envs, int cameras, const std::vector<int>& cams, const ImageSizes& RS);
    // after rig.render(): all envs' images into out (device, num_envs * frame_bytes()), on s.
    // The caller finishes s (e.g. its cudaStreamSynchronize) before the next render.
    void run(uint8_t* out, cudaStream_t s);
    size_t frame_bytes() const { return frame_; }

private:
    const CameraRig& rig_;
    int n_;
    std::vector<int> cams_;
    size_t frame_ = 0;
    GpuImages gl_;
};

}  // namespace pipeline
