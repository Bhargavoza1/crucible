// p15q: each env its own lighting, shadow map tile and link colours (flux/batch_camera.h).
//   - a post casts its shadow where its env's sun puts it, and only in its own env
//   - a darker sun darkens only its env; a link's tint changes only its env's colour
//   - lit quads (the room) are lit by their env's light and shadowed by the mesh
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "flux/batch_camera.h"
#include "flux/robot_mesh.h"

using namespace flux;

namespace {

// link 0: a white 1.2 m floor plate at z = 0; link 1: a gray post 6 cm square, 0 .. 0.3 m
// high, at (0, 0) (its link frame = the world at pose identity)
RobotMesh plate_and_post() {
    RobotMesh m;
    m.links = {"plate", "post"};
    MeshLod lod;
    auto quad = [&](Vec3 c, Vec3 u, Vec3 v, uint8_t g, uint32_t link) {
        const Vec3 n = forge::normalize(forge::cross(u, v));
        const uint32_t b = uint32_t(lod.vertices.size());
        const float cs[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (const auto& k : cs) {
            const Vec3 p = c + u * k[0] + v * k[1];
            MeshVertex x{};
            x.pos[0] = p.x, x.pos[1] = p.y, x.pos[2] = p.z;
            x.normal[0] = n.x, x.normal[1] = n.y, x.normal[2] = n.z;
            x.rgba[0] = x.rgba[1] = x.rgba[2] = g, x.rgba[3] = 255;
            x.link = link;
            lod.vertices.push_back(x);
        }
        for (uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) lod.indices.push_back(b + i);
    };
    quad({0, 0, 0}, {0.6f, 0, 0}, {0, 0.6f, 0}, 230, 0);
    const float h = 0.03f, z = 0.15f;
    quad({0, 0, 2 * z}, {h, 0, 0}, {0, h, 0}, 128, 1);  // top
    quad({h, 0, z}, {0, h, 0}, {0, 0, z}, 128, 1);
    quad({-h, 0, z}, {0, 0, z}, {0, h, 0}, 128, 1);
    quad({0, h, z}, {0, 0, z}, {h, 0, 0}, 128, 1);
    quad({0, -h, z}, {h, 0, 0}, {0, 0, z}, 128, 1);
    m.lods.push_back(lod);
    return m;
}

CameraView top_view() {
    CameraView v;
    v.eye = {0, 0, 1.2f};
    v.target = {0, 0, 0};
    v.up = {0, 1, 0};
    v.fovy = 0.9f;
    return v;
}

const float kIdentity2[2 * 2 * 12] = {
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,  // env 0: plate, post
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,  // env 1
};

struct Shot {
    BatchCamera cam;
    explicit Shot(bool shadows, bool lit_quads = false, int quads = 0) : cam(options(shadows, lit_quads, quads)) {
        cam.set_robot_mesh(plate_and_post(), 0);
    }
    static BatchCameraOptions options(bool shadows, bool lit_quads, int quads) {
        BatchCameraOptions o;
        o.num_envs = 2;
        o.width = o.height = 96;
        o.quads_per_env = quads;
        o.shader_dir = FLUX_SHADER_DIR;
        o.shadows = shadows;
        o.shadow_tile = 256;
        o.shadow_center = {0, 0, 0.15f};
        o.shadow_half = {0.6f, 0.6f, 0.2f};
        o.lit_quads = lit_quads;
        return o;
    }
    // mean gray of the 3 x 3 pixels around where world point p lands in env's image
    float gray(int env, Vec3 p) {
        float x, y;
        EXPECT_TRUE(cam.project(top_view(), p, x, y));
        std::vector<uint8_t> img(96 * 96 * 3);
        cam.copy_rgb(env, 0, img.data());
        double s = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const uint8_t* q = img.data() + (size_t(int(y) + dy) * 96 + size_t(int(x) + dx)) * 3;
                s += (q[0] + q[1] + q[2]) / 3.0;
            }
        return float(s / 9.0);
    }
};

LightingSettings sun_from(Vec3 toward_sun) {
    LightingSettings s;
    s.sun_dir = forge::normalize(toward_sun);
    return s;
}

TEST(EnvLighting, EachEnvItsOwnShadow) {
    Shot s(true);
    // env 0: the sun from +x, 45 deg up: the post's shadow toward -x (its top 0.3 m up: to
    // x = -0.3); env 1: from -x: toward +x
    s.cam.set_lighting(0, sun_from({1, 0, 1}));
    s.cam.set_lighting(1, sun_from({-1, 0, 1}));
    const CameraView v = top_view(), views[2] = {v, v};
    s.cam.render(nullptr, nullptr, nullptr, nullptr, nullptr, views, kIdentity2);
    const Vec3 west{-0.15f, 0, 0}, east{0.15f, 0, 0}, away{0, 0.3f, 0};
    const float w0 = s.gray(0, west), e0 = s.gray(0, east), w1 = s.gray(1, west), e1 = s.gray(1, east);
    const float a0 = s.gray(0, away), a1 = s.gray(1, away);
    std::printf("shadows: env 0 (sun from +x) west %.0f east %.0f, away %.0f; env 1 (from -x) west %.0f east %.0f, "
                "away %.0f\n", w0, e0, a0, w1, e1, a1);
    EXPECT_LT(w0, e0 - 30) << "env 0: the shadow is west of the post";
    EXPECT_LT(e1, w1 - 30) << "env 1: east";
    EXPECT_NEAR(e0, a0, 6) << "env 0's east is lit (env 1's shadow is not in env 0)";
    EXPECT_NEAR(w1, a1, 6) << "env 1's west is lit";
}

TEST(EnvLighting, NoShadowsWithoutTheOption) {
    Shot s(false);
    s.cam.set_lighting(0, sun_from({1, 0, 1}));
    const CameraView v = top_view(), views[2] = {v, v};
    s.cam.render(nullptr, nullptr, nullptr, nullptr, nullptr, views, kIdentity2);
    EXPECT_NEAR(s.gray(0, {-0.15f, 0, 0}), s.gray(0, {0.15f, 0, 0}), 4) << "as before p15q: no shadows";
}

TEST(EnvLighting, LightAndTintPerEnv) {
    Shot s(false);
    LightingSettings dim;
    dim.sun_intensity *= 0.4f;
    dim.sky = dim.sky * 0.4f, dim.ground = dim.ground * 0.4f;
    s.cam.set_lighting(1, dim);
    // tints: env 0 as is; env 1's post red (gains 1, 0.2, 0.2), its plate as is
    const float tints[2 * 2 * 4] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0.2f, 0.2f, 0};
    const CameraView v = top_view(), views[2] = {v, v};
    s.cam.render(nullptr, nullptr, nullptr, nullptr, nullptr, views, kIdentity2, tints);
    const Vec3 floor{0.2f, 0.2f, 0}, top{0, 0, 0.3f};
    const float f0 = s.gray(0, floor), f1 = s.gray(1, floor);
    std::printf("env 0 floor %.0f, env 1 (dim) floor %.0f\n", f0, f1);
    EXPECT_LT(f1, f0 - 30) << "the dim env is darker";
    std::vector<uint8_t> img(96 * 96 * 3);
    float x, y;
    ASSERT_TRUE(s.cam.project(v, top, x, y));
    s.cam.copy_rgb(0, 0, img.data());
    const size_t at = (size_t(y) * 96 + size_t(x)) * 3;
    const int p0[3] = {img[at], img[at + 1], img[at + 2]};
    EXPECT_LT(std::abs(p0[0] - p0[1]), 6) << "env 0's post gray";
    s.cam.copy_rgb(1, 0, img.data());
    const int p1[3] = {img[at], img[at + 1], img[at + 2]};
    std::printf("post top: env 0 %d %d %d, env 1 (red tint) %d %d %d\n", p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
    EXPECT_GT(p1[0], p1[1] + 25) << "env 1's post red";
}

TEST(EnvLighting, LitQuadsTakeTheEnvsLightAndShadow) {
    Shot s(true, true, 1);
    s.cam.set_lighting(0, sun_from({1, 0, 1}));
    LightingSettings dim = sun_from({1, 0, 1});
    dim.sun_intensity *= 0.4f;
    dim.sky = dim.sky * 0.4f, dim.ground = dim.ground * 0.4f;
    s.cam.set_lighting(1, dim);
    // a white quad 1 mm above the plate, west of the post (in its shadow in both envs) to x -0.4
    Quad q[2];
    for (int e = 0; e < 2; ++e) q[e] = Quad{{-0.25f, 0, 0.001f}, {0.15f, 0, 0}, {0, 0.25f, 0}, {0.9f, 0.9f, 0.9f, 1}, 0};
    const CameraView v = top_view(), views[2] = {v, v};
    s.cam.render(nullptr, nullptr, nullptr, nullptr, q, views, kIdentity2);
    const float sh0 = s.gray(0, {-0.15f, 0, 0}), lit0 = s.gray(0, {-0.15f, 0.2f, 0}), lit1 = s.gray(1, {-0.15f, 0.2f, 0});
    std::printf("lit quad: env 0 shadowed %.0f lit %.0f, env 1 (dim) lit %.0f\n", sh0, lit0, lit1);
    EXPECT_LT(sh0, lit0 - 30) << "the post's shadow falls on the quad";
    EXPECT_LT(lit1, lit0 - 30) << "the quad takes its env's light";
}

}  // namespace
