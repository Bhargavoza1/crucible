// p15y, patch 2 of the renderer interop: BatchCamera's atlas shared with CUDA
// (cuda_share). On a real render (boxes, two camera sizes, a lens), the atlas CUDA reads
// equals the host's byte for byte; with the host copy off it still updates; and the GPU
// images made from it (apps/common/gpu_look.cu) equal the CPU path's (copy_rgb, halve,
// ImageLook::apply) on that render.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "common/gpu_look.h"
#include "flux/batch_camera.h"
#include "flux/lens.h"

using namespace flux;

namespace {

void halve_cpu(const uint8_t* in, int W, int H, uint8_t* out) {  // pipeline::halve
    const int w = W / 2, h = H / 2;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                const int s = in[((2 * y) * W + 2 * x) * 3 + c] + in[((2 * y) * W + 2 * x + 1) * 3 + c] +
                              in[((2 * y + 1) * W + 2 * x) * 3 + c] + in[((2 * y + 1) * W + 2 * x + 1) * 3 + c];
                out[(y * w + x) * 3 + c] = uint8_t((s + 2) / 4);
            }
}

struct Scene {
    static constexpr int kEnvs = 3, kCams = 2;
    BatchCamera cam;
    std::vector<Quad> quads;
    std::vector<CameraView> views;
    static BatchCameraOptions options() {
        BatchCameraOptions o;
        o.num_envs = kEnvs, o.num_cams = kCams;
        o.cam_width = {96, 72}, o.cam_height = {54, 45};  // the drawer's shapes (16:9, 16:10)
        o.quads_per_env = 6;
        o.shader_dir = FLUX_SHADER_DIR;
        o.validation = false;
        o.cuda_share = true;
        return o;
    }
    Scene() : cam(options()), quads(size_t(kEnvs) * 6), views(size_t(kEnvs) * kCams) {
        for (int e = 0; e < kEnvs; ++e) {
            for (int c = 0; c < kCams; ++c) {
                CameraView& v = views[size_t(e * kCams + c)];
                v.eye = {0.4f * float(c), -0.6f, 0.7f}, v.target = {0.0f, 0.0f, 0.05f}, v.up = {0, 0, 1};
                v.fovy = 0.9f;
            }
        }
        place(0.0f);
        // a lens on env 1's camera 0 (k1 barrel; rendered wider as the drawer's are)
        Lens L;
        L.fx = 80.0f, L.fy = 80.0f, L.cx = 48.0f, L.cy = 27.0f, L.k1 = -0.15f;
        const float fovy = lens_render_fovy(L, 96, 54);
        cam.set_lens(1, 0, L, fovy);
        views[size_t(1 * kCams + 0)].fovy = fovy;
    }
    void place(float shift) {  // each env a box of its own colour and place
        for (int e = 0; e < kEnvs; ++e) {
            const float rgb[3] = {0.2f + 0.3f * float(e), 0.8f - 0.2f * float(e), 0.4f};
            box_quads({0.05f * float(e) + shift, 0.02f * float(e), 0.05f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                      {0.06f, 0.05f, 0.05f}, rgb, quads.data() + size_t(e) * 6);
        }
    }
    void render() { cam.render(nullptr, nullptr, nullptr, nullptr, quads.data(), views.data()); }
    size_t atlas_bytes() const { return size_t(cam.atlas_width()) * cam.atlas_height() * 4; }
    std::vector<uint8_t> cuda_atlas() const {
        std::vector<uint8_t> a(atlas_bytes());
        EXPECT_EQ(cudaMemcpy(a.data(), cam.cuda_pixels(), a.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        return a;
    }
};

}  // namespace

TEST(CameraShare, CudaSeesTheSameAtlas) {
    Scene s;
    ASSERT_NE(s.cam.cuda_pixels(), nullptr);
    s.render();
    const std::vector<uint8_t> dev = s.cuda_atlas();
    const uint8_t* host = s.cam.pixels();
    size_t differ = 0, lit = 0;
    for (size_t i = 0; i < dev.size(); ++i) differ += dev[i] != host[i], lit += host[i] != 0;
    std::printf("camera share: atlas %d x %d, %zu bytes, %zu differ\n", s.cam.atlas_width(), s.cam.atlas_height(),
                dev.size(), differ);
    EXPECT_GT(lit, dev.size() / 2) << "the render drew something";
    EXPECT_EQ(differ, 0u);
    // host copy off: CUDA's atlas still follows the scene, the host's stays as it was
    const std::vector<uint8_t> before(host, host + dev.size());
    s.cam.set_host_copy(false);
    s.place(0.12f);
    s.render();
    const std::vector<uint8_t> moved = s.cuda_atlas();
    size_t changed = 0, host_changed = 0;
    for (size_t i = 0; i < moved.size(); ++i) changed += moved[i] != dev[i], host_changed += s.cam.pixels()[i] != before[i];
    EXPECT_GT(changed, 1000u) << "the boxes moved: CUDA's atlas must change";
    EXPECT_EQ(host_changed, 0u) << "no host copy: pixels() unchanged";
    // and back on: both the same again
    s.cam.set_host_copy(true);
    s.render();
    const std::vector<uint8_t> again = s.cuda_atlas();
    size_t differ2 = 0;
    for (size_t i = 0; i < again.size(); ++i) differ2 += again[i] != s.cam.pixels()[i];
    EXPECT_EQ(differ2, 0u);
}

// the whole GPU path on a real render: shared atlas -> lens -> halve -> look, against
// copy_rgb -> halve -> apply on the host
TEST(CameraShare, GpuImagesFromTheRenderAreTheCpus) {
    Scene s;
    s.render();
    std::mt19937 g(11);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<pipeline::GpuImage> imgs;
    std::vector<pipeline::ImageLook> looks;
    size_t out = 0;
    for (int e = 0; e < Scene::kEnvs; ++e)
        for (int c = 0; c < Scene::kCams; ++c) {
            pipeline::GpuImage im;
            im.tile = e * Scene::kCams + c, im.rw = s.cam.width(c), im.rh = s.cam.height(c), im.half = true;
            im.out = out;
            out += size_t(im.rw / 2) * size_t(im.rh / 2) * 3;
            imgs.push_back(im);
            pipeline::ImageLook l;
            l.on = (e + c) % 3 != 0;
            l.blur = 1.5f * u(g), l.gain[0] = 0.9f + 0.2f * u(g), l.gain[1] = 1.0f, l.gain[2] = 0.95f;
            l.vignette = 0.3f * u(g), l.noise_read = 0.01f, l.noise_shot = 0.005f, l.gamma = 0.95f, l.lift = 0.02f;
            l.saturation = 0.9f, l.flicker = 0.03f, l.seed = g();
            looks.push_back(l);
        }
    pipeline::GpuImages gl;
    gl.set_images(imgs);
    for (size_t i = 0; i < imgs.size(); ++i)
        gl.set_lens(int(i), s.cam.image_lens_map(int(i) / Scene::kCams, int(i) % Scene::kCams)), gl.set_look(int(i), looks[i]);
    uint8_t* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, out), cudaSuccess);
    pipeline::GpuAtlas a;
    a.pixels = s.cam.cuda_pixels(), a.width = s.cam.atlas_width();
    a.tile_w = s.cam.tile_width(), a.tile_h = s.cam.tile_height(), a.tiles_per_row = s.cam.tiles_per_row();
    const uint64_t frame = 42;
    gl.run(a, frame, d_out, nullptr);
    std::vector<uint8_t> got(out);
    ASSERT_EQ(cudaMemcpy(got.data(), d_out, out, cudaMemcpyDeviceToHost), cudaSuccess);
    size_t bytes = 0, differ = 0;
    for (size_t i = 0; i < imgs.size(); ++i) {
        const int e = int(i) / Scene::kCams, c = int(i) % Scene::kCams, W = s.cam.width(c), H = s.cam.height(c);
        std::vector<uint8_t> full(size_t(W) * H * 3), half(size_t(W / 2) * (H / 2) * 3);
        s.cam.copy_rgb(e, c, full.data());
        halve_cpu(full.data(), W, H, half.data());
        looks[i].apply(half.data(), W / 2, H / 2, frame);
        for (size_t k = 0; k < half.size(); ++k) ++bytes, differ += half[k] != got[imgs[i].out + k];
    }
    std::printf("camera share -> gpu_look: %zu bytes, %zu differ from the CPU path\n", bytes, differ);
    EXPECT_EQ(differ, 0u);
    cudaFree(d_out);
}
