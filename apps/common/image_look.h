#pragma once
// ImageLook (p15y: its own header, from scene_look.h, so the GPU path gpu_look.cu can use it
// without the camera rigs): the camera's processing of one image (CPU, in place, any size):
// defocus blur, white balance and exposure, vignetting, light flicker and sensor noise (new
// every frame), gamma, black level, saturation. scene_look.h's DrawerLook draws them.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pipeline {

struct ImageLook {
    bool on = false;
    float blur = 0.0f;                    // gaussian sigma, pixels of a 256-wide image (scaled with the width)
    float gain[3] = {1.0f, 1.0f, 1.0f};   // white balance x exposure (linear light)
    float vignette = 0.0f;                // corners (r = 1) times 1 - vignette
    float noise_read = 0.0f;              // sensor noise (linear light): sigma^2 = shot * L + read^2,
    float noise_shot = 0.0f;              //   a new pattern every frame
    float gamma = 1.0f;                   // display values: out^gamma
    float lift = 0.0f;                    // black level: lift + (1 - lift) * out
    float saturation = 1.0f;
    float flicker = 0.0f;                 // each frame's brightness times 1 +- flicker (uniform)
    uint64_t seed = 0;                    // the noise's (with the frame number)
    // In place on an RGB8 image (w x h, row 0 = top). frame: the render's number. Thread
    // safe (const; its scratch is per thread).
    void apply(uint8_t* rgb, int w, int h, uint64_t frame) const;
    // apply's parts, shared with the GPU path (p15y: gpu_look.cu makes the same images):
    // the blur's kernel for a w-wide image (its radius r, k[0..2r]; 0: no blur), the
    // display curve (byte for each of kCurve + 1 display values), a frame's noise key and
    // its flicker factor.
    static constexpr int kCurve = 2048;
    int blur_kernel(int w, float k[17]) const;
    void curve(uint8_t out[kCurve + 1]) const;
    uint64_t frame_key(uint64_t frame) const;
    float frame_flicker(uint64_t key0) const;
};

// The tables apply uses (p15y: copied to the GPU): byte -> linear light (256), linear
// light -> display value (srgb_n + 1, nearest at i / srgb_n), standard normal numbers
// (noise_n, picked by a hash).
struct LookTables {
    const float* to_lin;
    const float* to_srgb;
    int srgb_n;
    const float* normal;
    int noise_n;
};
LookTables look_tables();

enum class LookMode { kOff, kNominal, kRandom };
LookMode look_mode();          // CRUCIBLE_LOOK
uint64_t look_seed();          // CRUCIBLE_LOOK_SEED
const char* look_name(LookMode m);

}  // namespace pipeline
