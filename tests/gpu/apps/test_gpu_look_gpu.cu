// p15y: the camera images on the GPU (apps/common/gpu_look.cu) equal the CPU path's:
// flux::lens_remap_rgba (BatchCamera::copy_rgb's lens), the halving (pipeline::halve) and
// ImageLook::apply, on a random atlas with random lens maps and random looks (blur on and
// off, noise, flicker, gamma, ...), every byte.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "common/gpu_look.h"
#include "flux/lens_remap.h"

namespace {

using pipeline::GpuImage;
using pipeline::ImageLook;

// pipeline::halve (apps/common/vision_task.cpp), the same arithmetic
void halve_cpu(const uint8_t* in, int W, int H, uint8_t* out) {
    const int w = W / 2, h = H / 2;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                const int s = in[((2 * y) * W + 2 * x) * 3 + c] + in[((2 * y) * W + 2 * x + 1) * 3 + c] +
                              in[((2 * y + 1) * W + 2 * x) * 3 + c] + in[((2 * y + 1) * W + 2 * x + 1) * 3 + c];
                out[(y * w + x) * 3 + c] = uint8_t((s + 2) / 4);
            }
}

ImageLook random_look(std::mt19937& g, int kind) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    ImageLook l;
    l.on = kind != 0;
    if (!l.on) return l;
    l.blur = kind == 1 ? 0.0f : 0.3f + 3.0f * u(g);  // kind 1: no blur; else up to 8 px radius
    for (float& x : l.gain) x = 0.7f + 0.6f * u(g);
    l.vignette = 0.4f * u(g);
    l.noise_read = 0.02f * u(g), l.noise_shot = 0.01f * u(g);
    l.gamma = 0.85f + 0.3f * u(g), l.lift = 0.05f * u(g), l.saturation = 0.7f + 0.6f * u(g);
    l.flicker = 0.05f * u(g);
    l.seed = g();
    return l;
}

}  // namespace

TEST(GpuLook, SameBytesAsTheCpuPath) {
    // an atlas of 6 envs x 4 cameras, tiles 96 x 60; the cameras' sizes as openarm_drawer's
    // (head 16:9, wrists 16:10), halved and not, through a lens and not
    const int envs = 6, cams = 4, TW = 96, TH = 60, per_row = 5;
    const int tiles = envs * cams, rows = (tiles + per_row - 1) / per_row;
    const int AW = per_row * TW, AH = rows * TH;
    const int rw[cams] = {96, 72, 72, 72}, rh[cams] = {54, 45, 45, 45};
    std::mt19937 g(7);
    std::vector<uint8_t> atlas(size_t(AW) * AH * 4);
    for (auto& b : atlas) b = uint8_t(g());
    // lens maps: smooth (a barrel bend around the middle) with some points outside the
    // image (the clamps); one map shared by every head image, each wrist its own
    auto make_map = [&](int W, int H, float k) {
        std::vector<float> m(size_t(W) * H * 2);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const float nx = (x + 0.5f) / W - 0.5f, ny = (y + 0.5f) / H - 0.5f, r2 = nx * nx + ny * ny;
                m[2 * (size_t(y) * W + x)] = (0.5f + nx * (1 + k * r2)) * W;
                m[2 * (size_t(y) * W + x) + 1] = (0.5f + ny * (1 + k * r2)) * H;
            }
        return m;
    };
    const std::vector<float> head_map = make_map(rw[0], rh[0], 0.35f);
    std::vector<std::vector<float>> wrist_maps;
    for (int e = 0; e < envs; ++e)
        for (int c = 1; c < cams; ++c) wrist_maps.push_back(make_map(rw[c], rh[c], -0.2f + 0.08f * float(c + e)));

    for (int half = 0; half < 2; ++half) {
        std::vector<GpuImage> imgs;
        std::vector<const std::vector<float>*> maps;
        std::vector<ImageLook> looks;
        size_t out = 0;
        for (int e = 0; e < envs; ++e)
            for (int c = 0; c < cams; ++c) {
                GpuImage im;
                im.tile = e * cams + c, im.rw = rw[c], im.rh = rh[c], im.half = half == 1, im.out = out;
                out += size_t(half ? rw[c] / 2 : rw[c]) * size_t(half ? rh[c] / 2 : rh[c]) * 3;
                imgs.push_back(im);
                const int t = e * cams + c;
                maps.push_back(t % 5 == 4 ? nullptr : c == 0 ? &head_map : &wrist_maps[size_t(e * (cams - 1) + c - 1)]);
                looks.push_back(random_look(g, t % 7 == 0 ? 0 : t % 7 == 1 ? 1 : 2));
            }
        pipeline::GpuImages gl;
        gl.set_images(imgs);
        for (size_t i = 0; i < imgs.size(); ++i) gl.set_lens(int(i), maps[i]), gl.set_look(int(i), looks[i]);
        uint8_t *d_atlas = nullptr, *d_out = nullptr;
        ASSERT_EQ(cudaMalloc(&d_atlas, atlas.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_out, out), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_atlas, atlas.data(), atlas.size(), cudaMemcpyHostToDevice), cudaSuccess);
        pipeline::GpuAtlas a;
        a.pixels = d_atlas, a.width = AW, a.tile_w = TW, a.tile_h = TH, a.tiles_per_row = per_row;
        size_t bytes = 0, differ = 0;
        int worst = 0;
        for (uint64_t frame : {uint64_t(1), uint64_t(12345)}) {  // two frames: new noise, new flicker
            gl.run(a, frame, d_out, nullptr);
            std::vector<uint8_t> got(out);
            ASSERT_EQ(cudaMemcpy(got.data(), d_out, out, cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t i = 0; i < imgs.size(); ++i) {
                const GpuImage& im = imgs[i];
                const int tx = (im.tile % per_row) * TW, ty = (im.tile / per_row) * TH;
                std::vector<uint8_t> rgb(size_t(im.rw) * im.rh * 3);
                if (maps[i]) {
                    flux::lens_remap_rgba(atlas.data(), size_t(AW) * 4, tx, ty, im.rw, im.rh, maps[i]->data(), rgb.data());
                } else {
                    for (int y = 0; y < im.rh; ++y)
                        for (int x = 0; x < im.rw; ++x)
                            for (int ch = 0; ch < 3; ++ch)
                                rgb[(size_t(y) * im.rw + x) * 3 + ch] = atlas[(size_t(ty + y) * AW + tx + x) * 4 + ch];
                }
                int w = im.rw, h = im.rh;
                if (im.half) {
                    std::vector<uint8_t> hv(size_t(w / 2) * (h / 2) * 3);
                    halve_cpu(rgb.data(), w, h, hv.data());
                    rgb.swap(hv), w /= 2, h /= 2;
                }
                ASSERT_EQ(gl.out_w(int(i)), w);
                ASSERT_EQ(gl.out_h(int(i)), h);
                looks[i].apply(rgb.data(), w, h, frame);
                for (size_t k = 0; k < rgb.size(); ++k) {
                    const int d = std::abs(int(rgb[k]) - int(got[im.out + k]));
                    ++bytes, differ += d != 0, worst = std::max(worst, d);
                }
            }
        }
        std::printf("gpu_look (%s): %zu bytes, %zu differ from the CPU's, at most by %d\n", half ? "halved" : "full size",
                    bytes, differ, worst);
        EXPECT_EQ(differ, 0u) << "the GPU images must be the CPU's, byte for byte";
        cudaFree(d_atlas), cudaFree(d_out);
    }
}
