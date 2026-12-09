// Phase 10: the CNN + GRU student policy (temper/algos/student).
//   - one step at a time (T = 1, its last hidden state fed back) gives the same
//     actions as the whole sequence at once
//   - it learns a task that needs memory and the camera: the image at step 0 is red
//     or blue, later images are gray noise; the label at every step is +1 (red) or -1
//     (blue). Only the GRU can carry the color to the later steps.
#ifdef TEMPER_HAS_CUDNN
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

// p15j: images wider than high (openarm_drawer's real cameras, 16:10). The encoder sees the
// whole width: a white dot in the right-most 15 columns or the left-most 15 (both outside
// a centered square of the image's height) is told apart. The height is saved in the
// checkpoint (a square student's sizes are written as before).
TEST(StudentPolicy, WideImages) {
    const int B = 64, W = 80, H = 50;
    StudentConfig cfg{4, 1, W, 5, 32, 0, H};
    EXPECT_EQ(cfg.h(), H);
    EXPECT_EQ(cfg.image_bytes(), size_t(W) * H * 3);
    StudentPolicy pol(cfg, B, 5);
    std::mt19937 g(3);
    std::uniform_int_distribution<int> u(100, 156), col(0, 14), row(0, H - 1);
    std::vector<uint8_t> img(size_t(B) * W * H * 3);
    std::vector<float> label(size_t(B) * 5, 0.0f), st(size_t(B) * 4, 0.0f), mask(size_t(B), 1.0f);
    auto fill = [&]() {
        for (int b = 0; b < B; ++b) {
            uint8_t* p = img.data() + size_t(b) * W * H * 3;
            for (int k = 0; k < W * H; ++k) p[3 * k] = p[3 * k + 1] = p[3 * k + 2] = uint8_t(u(g));
            const bool right = g() % 2 == 0;
            const int x0 = right ? W - 15 + col(g) % 13 : col(g) % 13, y0 = row(g) % (H - 2);
            for (int y = y0; y < y0 + 3; ++y)
                for (int x = x0; x < x0 + 3; ++x)
                    for (int c = 0; c < 3; ++c) p[(size_t(y) * W + x) * 3 + c] = 255;
            label[size_t(b) * 5] = right ? 0.8f : -0.8f;
        }
    };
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
        fill();
        dimg.upload(img);
        dlab.upload(label);
        CUDA_CHECK(cudaMemset(loss.data(), 0, 4));
        const float* y = pol.forward(dst.data(), dimg.data(), nullptr, nullptr, nullptr, 1, B, nullptr);
        student::masked_mse(y, dlab.data(), dmask.data(), count.data(), B, 5, dy.data(), loss.data(), nullptr);
        pol.backward(dy.data(), nullptr);
        adam.step(nullptr);
        last = loss.download()[0];
    }
    std::printf("student wide images (80 x 50): left / right dot, loss after 400 steps %.4f (guessing: %.4f)\n", last,
                0.64f / 5.0f);
    EXPECT_LT(last, 0.02f) << "sees both edges of a wide image";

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

// p15j: the drawer's 256 x 160 student: one extra stride-2 conv (its shorter side is 160),
// so its last map is 6 x 12; the encoder's Linear then has 6 * 12 * 64 inputs.
TEST(StudentPolicy, DrawerSizeParameters) {
    auto count = [](const StudentConfig& c) {
        StudentPolicy p(c, 1, 1);
        return p.num_params();
    };
    const StudentConfig wide{16, 1, 256, 16, 256, 0, 160}, sq{16, 1, 256, 16, 256};
    const size_t convs = (3 * 25 * 32 + 32) + (32 * 9 * 64 + 64) + (64 * 9 * 64 + 64) * 2;  // c1 c2 c3, c4
    const size_t lin_wide = size_t(6 * 12 * 64) * 256 + 256, lin_sq = size_t(4 * 4 * 64) * 256 + 256;
    const size_t extra = 64 * 9 * 64 + 64;
    // wide: 1 extra conv, square 256: 2; the rest (LayerNorm, state, core, GRU, head) the same
    EXPECT_EQ(count(wide) - count(sq), (convs + extra + lin_wide) - (convs + 2 * extra + lin_sq));
}

}  // namespace
#endif
