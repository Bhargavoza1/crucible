#pragma once
// The camera images on the GPU (p15y, patch 1 of the renderer interop): what the CPU path
// makes for each image, from the rendered atlas, without a trip to the host:
//   flux::BatchCamera::copy_rgb   the tile (RGBA8) to RGB8, through its lens map if any
//                                 (bilinear, flux/lens_remap.h)
//   pipeline::halve               optionally halved (2 x 2 average, rounded)
//   pipeline::ImageLook::apply    the camera's effects at the final size (blur, gains,
//                                 vignette, flicker, noise, saturation, gamma / black level)
// The same arithmetic in the same order, each float operation rounded on its own (no
// fused multiply-adds, as the CPU build: x86-64 without FMA), the same tables and noise
// hash: the images equal the CPU's (tests/gpu/apps/test_gpu_look_gpu.cu checks it).
//
// Use: set_images once (which tile, its render and final size, where it goes in the
// output), set_lens with the images' lens maps (uploaded once per map: images that share
// a map share its copy), set_looks when an episode's look changes (only changed looks are
// uploaded), then run per frame on the device atlas.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "common/image_look.h"

namespace pipeline {

struct GpuImage {
    int tile = 0;        // the atlas tile (env * cameras + camera)
    int rw = 0, rh = 0;  // its render size (copy_rgb's: the camera's width, height)
    bool half = false;   // halved after the lens: rw / 2 x rh / 2
    size_t out = 0;      // where its RGB8 goes in run's output (bytes)
};

struct GpuAtlas {
    const uint8_t* pixels = nullptr;  // device, RGBA8
    int width = 0;                    // in pixels (its row: width * 4 bytes)
    int tile_w = 0, tile_h = 0, tiles_per_row = 1;
};

class GpuImages {
public:
    GpuImages();
    ~GpuImages();
    GpuImages(const GpuImages&) = delete;
    GpuImages& operator=(const GpuImages&) = delete;

    void set_images(const std::vector<GpuImage>& images);
    // image i's lens map (rw x rh x 2 floats; null: none). Maps are kept by address: the
    // same map (e.g. a shared_ptr's) is uploaded once.
    void set_lens(int image, const std::vector<float>* map);
    // image i's look (off: the image as halved); uploads it if it changed
    void set_look(int image, const ImageLook& look);
    // all images, frame 'frame' (ImageLook::apply's), into out (device; set_images'
    // offsets), on stream s
    void run(const GpuAtlas& atlas, uint64_t frame, uint8_t* out, cudaStream_t s);
    // image i's final size
    int out_w(int i) const;
    int out_h(int i) const;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace pipeline
