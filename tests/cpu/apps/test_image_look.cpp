// p15q: the camera effects (apps/common/scene_look.h, ImageLook) on CPU.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "common/scene_look.h"

using pipeline::ImageLook;

namespace {

std::vector<uint8_t> flat(int w, int h, uint8_t v) { return std::vector<uint8_t>(size_t(w) * h * 3, v); }
double lin(double d) { return std::pow(d / 255.0, 2.2); }  // about sRGB

TEST(ImageLook, OffAndNeutralKeepTheImage) {
    std::vector<uint8_t> img(64 * 36 * 3);
    for (size_t i = 0; i < img.size(); ++i) img[i] = uint8_t((i * 37) % 256);
    std::vector<uint8_t> a = img;
    ImageLook off;
    off.apply(a.data(), 64, 36, 1);
    EXPECT_EQ(a, img) << "off: nothing";
    ImageLook neutral;
    neutral.on = true;  // every effect at its neutral value
    neutral.apply(a.data(), 64, 36, 1);
    int worst = 0;
    for (size_t i = 0; i < img.size(); ++i) worst = std::max(worst, std::abs(int(a[i]) - int(img[i])));
    EXPECT_LE(worst, 1) << "neutral: within rounding";
}

TEST(ImageLook, GainAndVignette) {
    ImageLook L;
    L.on = true;
    L.gain[0] = L.gain[1] = L.gain[2] = 0.5f;
    auto a = flat(64, 36, 180);
    L.apply(a.data(), 64, 36, 1);
    EXPECT_NEAR(lin(a[0]) / lin(180), 0.5, 0.03) << "half the light";
    ImageLook V;
    V.on = true;
    V.vignette = 0.4f;
    auto b = flat(101, 101, 180);
    V.apply(b.data(), 101, 101, 1);
    const double center = lin(b[(50 * 101 + 50) * 3]), corner = lin(b[0]);
    std::printf("vignette 0.4: corner / center %.3f (linear)\n", corner / center);
    EXPECT_NEAR(corner / center, 0.6, 0.03);
}

TEST(ImageLook, NoiseIsNewEveryFrameAndAsStrongAsSet) {
    ImageLook L;
    L.on = true;
    L.noise_read = 0.01f;
    L.seed = 7;
    const auto base = flat(128, 128, 128);
    auto a = base, b = base, c = base;
    L.apply(a.data(), 128, 128, 1);
    L.apply(b.data(), 128, 128, 1);
    L.apply(c.data(), 128, 128, 2);
    EXPECT_EQ(a, b) << "the same frame: the same pattern";
    EXPECT_NE(a, c) << "the next frame: a new one";
    double s = 0, s2 = 0;
    for (uint8_t v : a) s += lin(v), s2 += lin(v) * lin(v);
    const double n = double(a.size()), m = s / n, sd = std::sqrt(s2 / n - m * m);
    std::printf("noise 0.01 (linear): mean %.4f (clean %.4f), sigma %.4f\n", m, lin(128), sd);
    EXPECT_NEAR(m, lin(128), 0.003);
    EXPECT_NEAR(sd, 0.01, 0.003) << "8-bit rounding adds a little";
}

TEST(ImageLook, FlickerMovesWholeFrames) {
    ImageLook L;
    L.on = true;
    L.flicker = 0.03f;
    L.seed = 3;
    double lo = 1e9, hi = 0;
    for (uint64_t f = 0; f < 40; ++f) {
        auto a = flat(32, 32, 150);
        L.apply(a.data(), 32, 32, f);
        for (uint8_t v : a) EXPECT_EQ(v, a[0]) << "one factor for the whole frame";
        const double r = lin(a[0]) / lin(150);
        lo = std::min(lo, r), hi = std::max(hi, r);
    }
    std::printf("flicker 0.03: brightness %.3f .. %.3f over 40 frames\n", lo, hi);
    EXPECT_GT(lo, 0.95);
    EXPECT_LT(hi, 1.05);
    EXPECT_GT(hi - lo, 0.02) << "it does change";
}

TEST(ImageLook, BlurSpreadsAndKeepsTheLight) {
    ImageLook L;
    L.on = true;
    L.blur = 1.0f;  // at 256 wide: sigma 1 px
    std::vector<uint8_t> a(256 * 16 * 3, 0);
    for (int y = 0; y < 16; ++y)
        for (int c = 0; c < 3; ++c) a[(size_t(y) * 256 + 128) * 3 + size_t(c)] = 255;
    double before = 0;
    for (uint8_t v : a) before += lin(v);
    L.apply(a.data(), 256, 16, 1);
    double after = 0;
    for (uint8_t v : a) after += lin(v);
    EXPECT_GT(a[(8 * 256 + 129) * 3], 60) << "the next column gets light";
    EXPECT_LT(a[(8 * 256 + 128) * 3], 255);
    EXPECT_NEAR(after / before, 1.0, 0.05) << "blur moves light, it does not make it";
}

}  // namespace
