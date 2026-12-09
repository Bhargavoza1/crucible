// Phase 10: the CNN + GRU student policy (temper/algos/student).
//   - one step at a time (T = 1, its last hidden state fed back) gives the same
//     actions as the whole sequence at once
//   - it learns a task that needs memory and the camera: the image at step 0 is red
//     or blue, later images are gray noise; the label at every step is +1 (red) or -1
//     (blue). Only the GRU can carry the color to the later steps.
#ifdef TEMPER_HAS_CUDNN
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/device_buffer.h"
#include "temper/algos/student/student_ops.h"
#include "temper/algos/student/student_policy.h"
#include "temper/common/checkpoint.h"
#include "temper/optim/adam.h"

using namespace temper;

namespace {

TEST(StudentPolicy, StepByStepEqualsSequence) {
    // as distill_app: 3 cameras, a 12-step chunk of 5 actions
    const int T = 6, B = 4, S = 40, cams = 3, A = 60;
    StudentConfig cfg{8, cams, S, A, 32};
    StudentPolicy pol(cfg, T * B, 3);
    std::mt19937 g(1);
    std::uniform_int_distribution<int> u(0, 255);
    std::normal_distribution<float> n(0.0f, 1.0f);
    const size_t frame = size_t(cams) * S * S * 3;
    std::vector<uint8_t> img(size_t(T) * B * frame);
    for (auto& v : img) v = uint8_t(u(g));
    std::vector<float> st(size_t(T) * B * 8);
    for (auto& v : st) v = n(g);
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, h(size_t(B) * 32);
    dimg.upload(img);
    dst.upload(st);
    const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, T, B, nullptr);
    forge::DeviceBuffer<float> whole_d(size_t(T) * B * A);
    CUDA_CHECK(cudaMemcpy(whole_d.data(), y, whole_d.size() * 4, cudaMemcpyDeviceToDevice));
    const auto whole = whole_d.download();
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        const float* a = pol.forward(dst.data() + size_t(t) * B * 8, dimg.data() + size_t(t) * B * frame, nullptr,
                                     nullptr, t == 0 ? nullptr : h.data(), 1, B, nullptr);
        std::vector<float> step(size_t(B) * A);
        CUDA_CHECK(cudaMemcpy(step.data(), a, step.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < step.size(); ++i)
            worst = std::max(worst, double(std::fabs(step[i] - whole[size_t(t) * B * A + i])));
        CUDA_CHECK(cudaMemcpy(h.data(), pol.last_hidden(), size_t(B) * 32 * 4, cudaMemcpyDeviceToDevice));
    }
    EXPECT_LT(worst, 1e-5) << "acting one decision at a time = the sequence";
}

TEST(StudentPolicy, LearnsAColorItSawAtTheStart) {
    const int T = 8, B = 32, S = 40;
    StudentConfig cfg{4, 1, S, 5, 64};
    StudentPolicy pol(cfg, T * B, 7);
    std::mt19937 g(2);
    std::uniform_int_distribution<int> u(100, 156);
    std::vector<uint8_t> img(size_t(T) * B * S * S * 3);
    std::vector<float> label(size_t(T) * B * 5, 0.0f), st(size_t(T) * B * 4, 0.0f), mask(size_t(T) * B, 0.0f);
    auto fill = [&]() {
        for (int b = 0; b < B; ++b) {
            const bool red = g() % 2 == 0;
            for (int t = 0; t < T; ++t) {
                uint8_t* p = img.data() + (size_t(t) * B + b) * S * S * 3;
                for (int k = 0; k < S * S; ++k) {
                    if (t == 0) {
                        p[3 * k] = red ? 230 : 20, p[3 * k + 1] = 20, p[3 * k + 2] = red ? 20 : 230;
                    } else {
                        p[3 * k] = p[3 * k + 1] = p[3 * k + 2] = uint8_t(u(g));
                    }
                }
                label[(size_t(t) * B + b) * 5] = red ? 0.8f : -0.8f;
                mask[size_t(t) * B + b] = t >= 2 ? 1.0f : 0.0f;  // scored only where the color is gone
            }
        }
    };
    std::vector<Tensor*> P, G;
    pol.params(P, G);
    Adam adam(P, G, AdamOptions{1e-3f});
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, dlab, dmask, dy(size_t(T) * B * 5), loss(1), count(1);
    dst.upload(st);
    const float cnt = float(B * (T - 2));
    count.upload(std::vector<float>{cnt});
    float last = 1e9f;
    for (int it = 0; it < 400; ++it) {
        fill();
        dimg.upload(img);
        dlab.upload(label);
        dmask.upload(mask);
        CUDA_CHECK(cudaMemset(loss.data(), 0, 4));
        const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, T, B, nullptr);
        student::masked_mse(y, dlab.data(), dmask.data(), count.data(), T * B, 5, dy.data(), loss.data(), nullptr);
        pol.backward(dy.data(), nullptr);
        adam.step(nullptr);
        last = loss.download()[0];
    }
    std::printf("student memory task: loss after 400 steps %.4f (guessing: %.4f)\n", last, 0.64f / 5.0f);
    EXPECT_LT(last, 0.01f) << "remembers the first frame's color through the GRU";
}

// p15j / p15l: images wider than high (openarm_drawer's real cameras, 16:10).
// 1. Every pixel reaches the actions: on an untrained student, changing only the left-most,
//    right-most, top or bottom 8 pixel lines changes the output (a width / height mix-up in
//    the image layout or the convolutions' sizes would cut off a side or read out of place).
// 2. It learns from both edges: a bright band in the left-most or the right-most 12 columns
//    (outside a centered square of the image's height) gives +-0.8. The same task on a
//    square image is the control: the wide one must learn as well as it.
// 3. The checkpoint keeps the height (a square student's sizes are written as before).
namespace {
// one forward of B images, the first action number of each
std::vector<float> first_actions(StudentPolicy& pol, const std::vector<uint8_t>& img, int B, int act) {
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst(size_t(B) * 4);
    CUDA_CHECK(cudaMemset(dst.data(), 0, dst.size() * 4));
    dimg.upload(img);
    const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
    std::vector<float> a(size_t(B) * act);
    std::vector<float> out(static_cast<size_t>(B));
    CUDA_CHECK(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) out[size_t(b)] = a[size_t(b) * act];
    return out;
}
// 400 Adam steps on the band task (W x H images, batch 64); returns the last loss
float band_task(int W, int H) {
    const int B = 64;
    StudentPolicy pol(StudentConfig{4, 1, W, 5, 32, 0, H}, B, 5);
    std::mt19937 g(3);
    std::uniform_int_distribution<int> u(100, 156);
    std::vector<uint8_t> img(size_t(B) * W * H * 3);
    std::vector<float> label(size_t(B) * 5, 0.0f), st(size_t(B) * 4, 0.0f), mask(size_t(B), 1.0f);
    std::vector<Tensor*> P, G;
    pol.params(P, G);
    Adam adam(P, G, AdamOptions{1e-3f});
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, dlab, dmask, dy(size_t(B) * 5), loss(1), count(1);
    dst.upload(st);
    dmask.upload(mask);
    count.upload(std::vector<float>{float(B)});
    float last = 1e9f;
    for (int it = 0; it < 400; ++it) {
        for (int b = 0; b < B; ++b) {
            uint8_t* p = img.data() + size_t(b) * W * H * 3;
            const bool right = g() % 2 == 0;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const bool band = right ? x >= W - 12 : x < 12;
                    const uint8_t v = band ? 240 : uint8_t(u(g));
                    for (int c = 0; c < 3; ++c) p[(size_t(y) * W + x) * 3 + c] = v;
                }
            label[size_t(b) * 5] = right ? 0.8f : -0.8f;
        }
        dimg.upload(img);
        dlab.upload(label);
        CUDA_CHECK(cudaMemset(loss.data(), 0, 4));
        const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
        student::masked_mse(y, dlab.data(), dmask.data(), count.data(), B, 5, dy.data(), loss.data(), nullptr);
        pol.backward(dy.data(), nullptr);
        adam.step(nullptr);
        last = loss.download()[0];
    }
    return last;
}
}  // namespace

// Every image edge, one line wide, reaches the actions (p15q: full_view; before it the
// encoder never saw the last 7-15 rows and columns). A blind edge changes nothing in any
// network; a seen one can still change very little in one random network (its ReLUs cut
// that line off), so each edge takes the largest change over 3 random students.
TEST(StudentPolicy, WideImagesSeeEveryEdge) {
    const int B = 1;
    for (const auto& wh : {std::array<int, 2>{80, 50}, {64, 36}, {48, 40}, {64, 64}, {192, 120}}) {
        const int W = wh[0], H = wh[1];
        StudentConfig cfg{4, 1, W, 5, 32, 0, H};
        EXPECT_EQ(cfg.h(), H);
        EXPECT_EQ(cfg.frame_bytes(), size_t(W) * H * 3);
        struct Edge { const char* name; int x0, x1, y0, y1; };
        const Edge edges[4] = {{"left", 0, 1, 0, H}, {"right", W - 1, W, 0, H}, {"top", 0, W, 0, 1}, {"bottom", 0, W, H - 1, H}};
        float most[4] = {0, 0, 0, 0};
        for (uint64_t seed : {5u, 6u, 7u}) {
            StudentPolicy pol(cfg, B, seed);
            std::mt19937 g{static_cast<unsigned>(seed)};
            std::uniform_int_distribution<int> u(0, 255);
            std::vector<uint8_t> base(size_t(W) * H * 3);
            for (auto& v : base) v = uint8_t(u(g));
            const float a0 = first_actions(pol, base, B, 5)[0];
            for (int k = 0; k < 4; ++k) {
                const Edge& ed = edges[k];
                std::vector<uint8_t> img = base;
                for (int y = ed.y0; y < ed.y1; ++y)
                    for (int x = ed.x0; x < ed.x1; ++x)
                        for (int c = 0; c < 3; ++c) img[(size_t(y) * W + x) * 3 + c] = uint8_t(255 - img[(size_t(y) * W + x) * 3 + c]);
                most[k] = std::max(most[k], std::fabs(first_actions(pol, img, B, 5)[0] - a0));
            }
        }
        for (int k = 0; k < 4; ++k) {
            std::printf("student %d x %d: the %s line changed: the action moved up to %.6f (3 students)\n", W, H,
                        edges[k].name, most[k]);
            EXPECT_GT(most[k], 1e-5f) << W << " x " << H << ": the " << edges[k].name << " line does not reach the actions";
        }
    }
}

// Before p15q (full_view false, and every older checkpoint): a 64 x 64 image's last 7 rows
// never reach the actions; such checkpoints still load as they were trained
TEST(StudentPolicy, OldLayoutMissedTheLastRows) {
    const int W = 64, H = 64;
    StudentConfig old{4, 1, W, 5, 32};
    old.full_view = false;
    StudentPolicy pol(old, 1, 5);
    std::mt19937 g(9);
    std::uniform_int_distribution<int> u(0, 255);
    std::vector<uint8_t> base(size_t(W) * H * 3);
    for (auto& v : base) v = uint8_t(u(g));
    const float a0 = first_actions(pol, base, 1, 5)[0];
    std::vector<uint8_t> img = base;
    for (size_t i = size_t(H - 7) * W * 3; i < img.size(); ++i) img[i] = uint8_t(255 - img[i]);
    EXPECT_EQ(first_actions(pol, img, 1, 5)[0], a0) << "the old layout's blind rows";
    Checkpoint k;
    pol.save(k);
    EXPECT_EQ(k.layer_sizes.count("student_view"), 0u) << "written as before p15q";
    EXPECT_FALSE(StudentPolicy::config_from(k).full_view);
    StudentPolicy back(StudentPolicy::config_from(k), 1, 9);
    back.load(k);
    EXPECT_EQ(first_actions(back, base, 1, 5)[0], a0);
    StudentPolicy now(StudentConfig{4, 1, W, 5, 32}, 1, 9);
    EXPECT_THROW(now.load(k), std::runtime_error) << "a full_view student does not take an old checkpoint";
    Checkpoint k2;
    now.save(k2);
    EXPECT_TRUE(StudentPolicy::config_from(k2).full_view);
}

TEST(StudentPolicy, WideImagesLearnBothSides) {
    const float wide = band_task(80, 50), square = band_task(50, 50);
    std::printf("student band task (left / right 12 columns), loss after 400 steps: 80 x 50 %.4f, 50 x 50 %.4f "
                "(guessing: %.4f)\n", wide, square, 0.64f / 5.0f);
    EXPECT_LT(square, 0.02f) << "the control (square) did not learn: the task, not the shape";
    EXPECT_LT(wide, 0.02f) << "the wide student did not learn what the square one did";
}

TEST(StudentPolicy, WideImagesCheckpoint) {
    const int B = 4, W = 80, H = 50;
    StudentPolicy pol(StudentConfig{4, 1, W, 5, 32, 0, H}, B, 5);
    std::mt19937 g(5);
    std::uniform_int_distribution<int> u(0, 255);
    std::vector<uint8_t> img(size_t(B) * W * H * 3);
    for (auto& v : img) v = uint8_t(u(g));
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst(size_t(B) * 4);
    CUDA_CHECK(cudaMemset(dst.data(), 0, dst.size() * 4));
    dimg.upload(img);
    // the checkpoint keeps the height; loading gives the same actions
    Checkpoint k;
    pol.save(k);
    EXPECT_EQ(k.layer_sizes["student"], (std::vector<int>{4, 1, W, 5, 32, 0, H}));
    const StudentConfig kc = StudentPolicy::config_from(k);
    EXPECT_EQ(kc.size, W);
    EXPECT_EQ(kc.h(), H);
    StudentPolicy back(kc, B, 9);
    back.load(k);
    const float* y1 = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
    std::vector<float> a1(size_t(B) * 5), a2(a1.size());
    CUDA_CHECK(cudaMemcpy(a1.data(), y1, a1.size() * 4, cudaMemcpyDeviceToHost));
    const float* y2 = back.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
    CUDA_CHECK(cudaMemcpy(a2.data(), y2, a2.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a1.size(); ++i) EXPECT_FLOAT_EQ(a1[i], a2[i]);
    // a square student (height 0 or = width) is written as before p15j: 5 sizes without an aux head
    for (int h : {0, 40}) {
        StudentPolicy sq(StudentConfig{4, 1, 40, 5, 32, 0, h}, 1, 1);
        Checkpoint q;
        sq.save(q);
        EXPECT_EQ(q.layer_sizes["student"], (std::vector<int>{4, 1, 40, 5, 32})) << "height " << h;
    }
    // a different height does not load
    StudentPolicy other(StudentConfig{4, 1, W, 5, 32, 0, 40}, 1, 1);
    EXPECT_THROW(other.load(k), std::runtime_error);
}

// The encoders' sizes. Old layout (p15j-p15p, full_view false): the 256 x 160 student had one
// extra stride-2 conv and a 6 x 12 last map, the square 256 two and 4 x 4. p15q (full_view):
// padded stride-2 convs halve each side rounding up, so the drawer's head 256 x 144 goes
// 128 x 72, 64 x 36, 32 x 18, one extra (min side 18 >= 12) 16 x 9, the last 3x3 conv 14 x 7;
// a wrist 192 x 120: 96 x 60, 48 x 30, 24 x 15, extra 12 x 8, last 10 x 6.
TEST(StudentPolicy, DrawerSizeParameters) {
    auto count = [](const StudentConfig& c) {
        StudentPolicy p(c, 1, 1);
        return p.num_params();
    };
    const size_t convs = (3 * 25 * 32 + 32) + (32 * 9 * 64 + 64) + (64 * 9 * 64 + 64) * 2;  // c1 c2 c3, c4
    const size_t extra = 64 * 9 * 64 + 64;
    auto lin = [](int h, int w) { return size_t(h * w * 64) * 256 + 256; };
    StudentConfig wide{16, 1, 256, 16, 256, 0, 160}, sq{16, 1, 256, 16, 256};
    wide.full_view = sq.full_view = false;
    const size_t rest = count(sq) - (convs + 2 * extra + lin(4, 4));  // LayerNorm, state, core, GRU, head
    EXPECT_EQ(count(wide), convs + extra + lin(6, 12) + rest) << "old layout, p15j's numbers";
    const StudentConfig head{16, 1, 256, 16, 256, 0, 144}, wrist{16, 1, 192, 16, 256, 0, 120};
    EXPECT_TRUE(head.full_view);
    EXPECT_EQ(count(head), convs + extra + lin(7, 14) + rest);
    EXPECT_EQ(count(wrist), convs + extra + lin(6, 10) + rest);
    std::printf("drawer student encoders: head 256 x 144 %.2f M, wrist 192 x 120 %.2f M parameters\n",
                double(convs + extra + lin(7, 14)) / 1e6, double(convs + extra + lin(6, 10)) / 1e6);
}

namespace {
// p15p: two cameras of different sizes, as the drawer's head and wrists
StudentConfig two_sizes() {
    StudentConfig c{4, 2, 64, 5, 32, 0, 36};
    c.cam_w = {64, 48};
    c.cam_h = {36, 40};
    return c;
}
}  // namespace

// p15q: the encoders in chunks of 64 frames (backward runs each chunk again) give the same
// actions and the same gradients as all 160 frames at once
TEST(StudentPolicy, ChunkedEqualsWhole) {
    const int T = 10, B = 16, TB = T * B, A = 5;
    StudentConfig cfg = two_sizes();
    cfg.aux_dim = 3;
    StudentPolicy whole(cfg, TB, 11, TB), chunked(cfg, TB, 11, 64);
    std::mt19937 g(12);
    std::uniform_int_distribution<int> u(0, 255), sh(0, 2 * StudentPolicy::kShiftPad);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> img(size_t(TB) * cfg.frame_bytes());
    for (auto& v : img) v = uint8_t(u(g));
    std::vector<float> st(size_t(TB) * 4), dy(size_t(TB) * A), daux(size_t(TB) * 3);
    for (auto& v : st) v = nd(g);
    for (auto& v : dy) v = nd(g);
    for (auto& v : daux) v = nd(g);
    std::vector<int> shifts(size_t(TB) * cfg.cams * 2);
    for (auto& v : shifts) v = sh(g);
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, ddy, ddaux;
    forge::DeviceBuffer<int> dsh;
    dimg.upload(img), dst.upload(st), ddy.upload(dy), ddaux.upload(daux), dsh.upload(shifts);
    auto run = [&](StudentPolicy& p, std::vector<float>& y, std::vector<std::vector<float>>& grads) {
        const float* a = p.forward(dst.data(), dimg.data(), dsh.data(), nullptr, nullptr, T, B, nullptr);
        y.resize(size_t(TB) * A);
        CUDA_CHECK(cudaMemcpy(y.data(), a, y.size() * 4, cudaMemcpyDeviceToHost));
        p.backward(ddy.data(), nullptr, ddaux.data(), 0.5f);
        std::vector<Tensor*> P, G;
        p.params(P, G);
        for (auto* t : G) grads.push_back(t->download());
    };
    std::vector<float> y1, y2;
    std::vector<std::vector<float>> g1, g2;
    run(whole, y1, g1);
    run(chunked, y2, g2);
    double worst_y = 0;
    for (size_t i = 0; i < y1.size(); ++i) worst_y = std::max(worst_y, double(std::fabs(y1[i] - y2[i])));
    EXPECT_LT(worst_y, 1e-5) << "the same actions";
    ASSERT_EQ(g1.size(), g2.size());
    double worst = 0;
    for (size_t k = 0; k < g1.size(); ++k) {
        double scale = 1e-6;
        for (float v : g1[k]) scale = std::max(scale, double(std::fabs(v)));
        for (size_t i = 0; i < g1[k].size(); ++i) worst = std::max(worst, double(std::fabs(g1[k][i] - g2[k][i])) / scale);
    }
    std::printf("student in 64-frame chunks vs 160 at once: actions differ by %.2e, gradients by %.2e (of each "
                "tensor's largest)\n", worst_y, worst);
    EXPECT_LT(worst, 1e-3) << "the same gradients (only the sums' order differs)";
}

TEST(StudentPolicy, PerCameraSizes) {
    const StudentConfig cfg = two_sizes();
    const size_t b0 = size_t(64) * 36 * 3, b1 = size_t(48) * 40 * 3;
    EXPECT_EQ(cfg.cam_bytes(0), b0);
    EXPECT_EQ(cfg.cam_bytes(1), b1);
    EXPECT_EQ(cfg.cam_offset(1), b0);
    EXPECT_EQ(cfg.frame_bytes(), b0 + b1);
    const int B = 2;
    StudentPolicy pol(cfg, B, 5);
    std::mt19937 g(6);
    std::uniform_int_distribution<int> u(0, 255);
    std::vector<uint8_t> base(size_t(B) * cfg.frame_bytes());
    for (auto& v : base) v = uint8_t(u(g));
    forge::DeviceBuffer<float> dst(size_t(B) * 4);
    CUDA_CHECK(cudaMemset(dst.data(), 0, dst.size() * 4));
    forge::DeviceBuffer<uint8_t> dimg;
    auto run = [&](const std::vector<uint8_t>& img) {
        dimg.upload(img);
        const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
        std::vector<float> a(size_t(B) * 5);
        CUDA_CHECK(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
        return a;
    };
    const std::vector<float> a0 = run(base);
    // each camera's last row (env 1, the second frame): its own size, its own place
    struct Part { const char* name; size_t at, bytes; };
    const Part parts[2] = {{"camera 0 (64 x 36), bottom", cfg.frame_bytes() + b0 - size_t(64) * 3, size_t(64) * 3},
                           {"camera 1 (48 x 40), bottom", 2 * cfg.frame_bytes() - size_t(48) * 3, size_t(48) * 3}};
    for (const Part& p : parts) {
        std::vector<uint8_t> img = base;
        for (size_t i = 0; i < p.bytes; ++i) img[p.at + i] = uint8_t(255 - img[p.at + i]);
        const std::vector<float> a = run(img);
        std::printf("student 2 cameras: %s changed: env 1 action %.6f -> %.6f, env 0 %.6f -> %.6f\n", p.name, a0[5],
                    a[5], a0[0], a[0]);
        EXPECT_GT(std::fabs(a[5] - a0[5]), 1e-5f) << p.name << " does not reach env 1's actions";
        EXPECT_FLOAT_EQ(a[0], a0[0]) << p.name << " leaked into env 0";
    }
    // the checkpoint keeps every camera's size; a uniform student of the same cameras does not load it
    Checkpoint k;
    pol.save(k);
    EXPECT_EQ(k.layer_sizes["student_cams"], (std::vector<int>{64, 36, 48, 40}));
    const StudentConfig kc = StudentPolicy::config_from(k);
    EXPECT_TRUE(kc.same_images(cfg));
    StudentPolicy back(kc, B, 9);
    back.load(k);
    dimg.upload(base);
    const float* y = back.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
    std::vector<float> a2(size_t(B) * 5);
    CUDA_CHECK(cudaMemcpy(a2.data(), y, a2.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a2.size(); ++i) EXPECT_FLOAT_EQ(a2[i], a0[i]);
    StudentPolicy uniform(StudentConfig{4, 2, 64, 5, 32, 0, 36}, 1, 1);
    EXPECT_THROW(uniform.load(k), std::runtime_error);
    StudentConfig bad = cfg;
    bad.cam_w = {64};
    EXPECT_THROW(StudentPolicy(bad, 1, 1), std::runtime_error);
}

// the label is in camera 1 only (a bright band left or right), camera 0 is noise: the
// student must read camera 1 at its own size and place
TEST(StudentPolicy, PerCameraLearnsFromTheSecondCamera) {
    const StudentConfig cfg = two_sizes();
    const int B = 64, W = 48, H = 40;
    StudentPolicy pol(cfg, B, 5);
    std::mt19937 g(7);
    std::uniform_int_distribution<int> u(100, 156);
    const size_t frame = cfg.frame_bytes(), off = cfg.cam_offset(1);
    std::vector<uint8_t> img(size_t(B) * frame);
    std::vector<float> label(size_t(B) * 5, 0.0f), st(size_t(B) * 4, 0.0f), mask(size_t(B), 1.0f);
    std::vector<Tensor*> P, G;
    pol.params(P, G);
    Adam adam(P, G, AdamOptions{1e-3f});
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, dlab, dmask, dy(size_t(B) * 5), loss(1), count(1);
    dst.upload(st);
    dmask.upload(mask);
    count.upload(std::vector<float>{float(B)});
    float last = 1e9f;
    for (int it = 0; it < 400; ++it) {
        for (int b = 0; b < B; ++b) {
            uint8_t* f = img.data() + size_t(b) * frame;
            for (size_t i = 0; i < off; ++i) f[i] = uint8_t(u(g));  // camera 0: noise
            const bool right = g() % 2 == 0;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const bool band = right ? x >= W - 10 : x < 10;
                    const uint8_t v = band ? 240 : uint8_t(u(g));
                    for (int c = 0; c < 3; ++c) f[off + (size_t(y) * W + x) * 3 + c] = v;
                }
            label[size_t(b) * 5] = right ? 0.8f : -0.8f;
        }
        dimg.upload(img);
        dlab.upload(label);
        CUDA_CHECK(cudaMemset(loss.data(), 0, 4));
        const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
        student::masked_mse(y, dlab.data(), dmask.data(), count.data(), B, 5, dy.data(), loss.data(), nullptr);
        pol.backward(dy.data(), nullptr);
        adam.step(nullptr);
        last = loss.download()[0];
    }
    std::printf("student 2 cameras (64 x 36, 48 x 40), the band in camera 1: loss after 400 steps %.4f (guessing "
                "%.4f)\n", last, 0.64f / 5.0f);
    EXPECT_LT(last, 0.02f);
}

}  // namespace
#endif
