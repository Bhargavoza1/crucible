#pragma once
// One image through its lens (p15y): bilinear from a rendered RGBA8 tile, by a map of
// source positions (x, y per output pixel, pixel centers at +0.5), into RGB8. The CPU
// path (BatchCamera::copy_rgb) and the GPU one's test (tests/gpu/apps/test_gpu_look_gpu.cu)
// share it: apps/common/gpu_look.cu does the same per pixel.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace flux {

// src: the atlas; stride: its row in bytes; (tx, ty): the tile's corner; W x H (>= 2 x 2):
// the image; map: 2 floats per output pixel; out: W x H x 3
inline void lens_remap_rgba(const uint8_t* src, size_t stride, int tx, int ty, int W, int H, const float* map,
                            uint8_t* out) {
    const float* m = map;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x, m += 2) {
            const float sx = std::fmin(std::fmax(m[0] - 0.5f, 0.0f), float(W - 1));
            const float sy = std::fmin(std::fmax(m[1] - 0.5f, 0.0f), float(H - 1));
            const int x0 = std::min(int(sx), W - 2), y0 = std::min(int(sy), H - 2);
            const float ax = sx - float(x0), ay = sy - float(y0);
            const uint8_t* p00 = src + size_t(ty + y0) * stride + size_t(tx + x0) * 4;
            const uint8_t* p10 = p00 + 4;
            const uint8_t* p01 = p00 + stride;
            const uint8_t* p11 = p01 + 4;
            uint8_t* o = out + (size_t(y) * W + x) * 3;
            for (int c = 0; c < 3; ++c) {
                const float top = float(p00[c]) + ax * (float(p10[c]) - float(p00[c]));
                const float bot = float(p01[c]) + ax * (float(p11[c]) - float(p01[c]));
                o[c] = uint8_t(std::lround(top + ay * (bot - top)));
            }
        }
}

}  // namespace flux
