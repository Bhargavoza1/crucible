// p15o: a real lens on BatchCamera (flux/lens.h). The math: undistort is distort's inverse.
// The image: a small red box far off the axis lands where the lens model says (its red
// pixels' center within 1 px of project_lens), and that is far from where a pinhole would
// put it (the test sees the distortion). Runs on any Vulkan device (also lavapipe).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "flux/batch_camera.h"
#include "flux/lens.h"

using namespace flux;

namespace {

// a real ZED Mini's raw right lens at HD720 (openarm_drawer's kHeadRaw), scaled to 160 x 90
Lens zed(int W) {
    const float s = float(W) / 1280.0f;
    Lens L;
    L.fx = L.fy = 701.2f * s, L.cx = 665.295f * s, L.cy = 343.014f * s;
    L.k1 = -0.171044f, L.k2 = 0.0255164f, L.p1 = 2e-4f, L.p2 = -1e-4f;  // small tangential terms too
    return L;
}

TEST(Lens, UndistortInvertsDistort) {
    const Lens L = zed(1280);
    float worst = 0.0f;
    for (int i = -10; i <= 10; ++i)
        for (int j = -10; j <= 10; ++j) {
            const float xu = 0.11f * i, yu = 0.06f * j;  // up to 1.1 x 0.6 (past the image's corners)
            float xd, yd, bx, by;
            lens_distort(L, xu, yu, xd, yd);
            lens_undistort(L, xd, yd, bx, by);
            worst = std::fmax(worst, std::fmax(std::fabs(bx - xu), std::fabs(by - yu)));
        }
    std::printf("lens: undistort(distort(x)) worst error %.2e\n", worst);
    EXPECT_LT(worst, 1e-5f);
    // the field of view through the image's middle row and column (as datasheets give it)
    float xl, xr, yt, yb, t;
    lens_undistort(L, (0.0f - L.cx) / L.fx, 0.0f, xl, t);
    lens_undistort(L, (1280.0f - L.cx) / L.fx, 0.0f, xr, t);
    lens_undistort(L, 0.0f, (0.0f - L.cy) / L.fy, t, yt);
    lens_undistort(L, 0.0f, (720.0f - L.cy) / L.fy, t, yb);
    const float deg = 57.29578f;
    const float hfov = (std::atan(-xl) + std::atan(xr)) * deg, vfov = (std::atan(-yt) + std::atan(yb)) * deg;
    std::printf("lens: the raw 1280 x 720 image sees %.1f x %.1f deg (a pinhole with fx 701: %.1f x %.1f)\n", hfov, vfov,
                2.0f * std::atan(640.0f / 701.2f) * deg, 2.0f * std::atan(360.0f / 701.2f) * deg);
    EXPECT_GT(hfov, 90.0f) << "barrel distortion: wider than the pinhole's 84.8 deg";
    EXPECT_LT(hfov, 102.5f) << "Stereolabs' maximum for the ZED Mini: 102 deg";
}

TEST(Lens, ImageLandsWhereTheLensSays) {
    const int W = 160, H = 90;
    BatchCameraOptions o;
    o.num_envs = 1, o.num_cams = 1, o.width = W, o.height = H, o.quads_per_env = 6;
    o.shader_dir = FLUX_SHADER_DIR;
    BatchCamera cam(o);
    const Lens L = zed(W);
    const float fovy = lens_render_fovy(L, W, H);
    cam.set_lens(0, 0, L, fovy);
    CameraView v;  // 1 m over the floor, looking down, +y up in the image
    v.eye = {0.0f, 0.0f, 1.0f}, v.target = {0.0f, 0.0f, 0.0f}, v.up = {0.0f, 1.0f, 0.0f}, v.fovy = fovy;
    const forge::Vec3 c{0.75f, -0.38f, 0.0f}, h{0.04f, 0.04f, 0.004f};  // far off the axis: lower right
    const float red[3] = {0.9f, 0.1f, 0.1f};
    Quad q[6];
    box_quads(c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, h, red, q);
    cam.render(nullptr, nullptr, nullptr, nullptr, q, &v);
    std::vector<uint8_t> img(size_t(W) * H * 3);
    cam.copy_rgb(0, 0, img.data());
    double sx = 0, sy = 0, n = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = img.data() + (size_t(y) * W + x) * 3;
            if (p[0] > 150 && p[1] < 80 && p[2] < 80) sx += x + 0.5, sy += y + 0.5, n += 1;
        }
    ASSERT_GT(n, 0) << "the box is in the image";
    float lx, ly;
    ASSERT_TRUE(cam.project_lens(0, 0, v, c + forge::Vec3{0, 0, h.z}, lx, ly));
    // where a pinhole with the lens's own focal length and center would put it
    const float px = L.cx + L.fx * c.x / (1.0f - h.z), py = L.cy + L.fy * (-c.y) / (1.0f - h.z);
    std::printf("lens: red box at (%.2f, %.2f) px (%.0f px); the lens model says (%.2f, %.2f); a pinhole (%.2f, %.2f)\n",
                sx / n, sy / n, n, lx, ly, px, py);
    EXPECT_GT(n, 20) << "enough pixels for a center";
    EXPECT_NEAR(sx / n, lx, 1.0);
    EXPECT_NEAR(sy / n, ly, 1.0);
    EXPECT_GT(std::hypot(px - lx, py - ly), 4.0f) << "the distortion moves it (else the test would not see a lens)";
}

}  // namespace
