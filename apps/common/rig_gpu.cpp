#include "common/rig_gpu.h"

#include <stdexcept>

namespace pipeline {

RigGpuImages::RigGpuImages(const CameraRig& rig, int num_envs, int cameras, const std::vector<int>& cams,
                           const ImageSizes& RS)
    : rig_(rig), n_(num_envs), cams_(cams) {
    if (!rig.camera().cuda_pixels())
        throw std::runtime_error("RigGpuImages: the rig's camera does not share its atlas (pipeline::camera_share())");
    const ImageSizes SS = RS.half().of(cams);
    frame_ = SS.total();
    std::vector<GpuImage> imgs;
    imgs.reserve(size_t(num_envs) * cams.size());
    for (int e = 0; e < num_envs; ++e) {
        size_t o = size_t(e) * frame_;
        for (size_t j = 0; j < cams.size(); ++j) {
            const int cam = cams[j];
            GpuImage im;
            im.tile = e * cameras + cam;
            im.rw = RS.w[size_t(cam)], im.rh = RS.h[size_t(cam)], im.half = true, im.out = o;
            imgs.push_back(im);
            o += SS.bytes(int(j));
        }
    }
    gl_.set_images(imgs);
}

void RigGpuImages::run(uint8_t* out, cudaStream_t s) {
    const flux::BatchCamera& cam = rig_.camera();
    static const ImageLook kOff{};
    int i = 0;
    for (int e = 0; e < n_; ++e)
        for (const int c : cams_) {
            // a new episode may bring a new lens and look: only changed ones are uploaded
            gl_.set_lens(i, cam.image_lens_map(e, c));
            const ImageLook* l = rig_.image_look(e, c);
            gl_.set_look(i, l ? *l : kOff);
            ++i;
        }
    GpuAtlas a;
    a.pixels = cam.cuda_pixels(), a.width = cam.atlas_width();
    a.tile_w = cam.tile_width(), a.tile_h = cam.tile_height(), a.tiles_per_row = cam.tiles_per_row();
    gl_.run(a, rig_.look_frame(), out, s);
}

}  // namespace pipeline
