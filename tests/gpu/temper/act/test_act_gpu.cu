// Phase 13: ACT in temper (temper/act/act_policy.h) on a tiny random model (d 32, 2
// cameras of 32 x 32: one token each, 2 decoder layers so the layer-to-layer gradient
// path is tested too).
//   GradientMatchesFiniteDifferences: every tensor's gradient (backbone included) of
//       L = sum(chunk R) + kl_weight KL, against central differences along the gradient
//   PredictRowsAreIndependent: a batch's rows equal the same samples run one by one
//       (no mixing between samples in the token copies or the attention)
//   SaveLoadGivesTheSameModel: a saved and loaded model (running only) predicts the same
//   TrainingLowersTheLoss: 60 AdamW steps on one batch lower its L1 + KL loss a lot
//   ResNet18GradientMatchesFiniteDifferences: the backbone alone at 32 x 32
//   DumpGradientsForTorch: with CRUCIBLE_ACT_DUMP=FILE set, writes the tiny model (as in
//       GradientMatchesFiniteDifferences), its inputs, outputs and every gradient to FILE
//       for tools/act_check_torch.py --grads (PyTorch autograd, tensor by tensor);
//       skipped otherwise
#ifdef TEMPER_HAS_CUDNN
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/act/act_ops.h"
#include "temper/act/act_policy.h"
#include "temper/nn/resnet.h"
#include "temper/optim/adam.h"

using namespace temper;

namespace {

std::vector<float> randv(size_t n, uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

ActConfig tiny() {
    ActConfig k;
    k.cams = 2, k.size = 32, k.chunk = 3, k.act = 2, k.state_dim = 5;
    k.dim = 32, k.heads = 4, k.ff = 48, k.enc_layers = 2, k.dec_layers = 2, k.cvae_layers = 1, k.latent = 4;
    return k;
}

struct Batch {
    int B;
    forge::DeviceBuffer<float> state, actions, eps, R, kl;
    forge::DeviceBuffer<uint8_t> images;
    std::vector<float> r;
    Batch(const ActConfig& k, int b, uint64_t seed) : B(b) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> u(0, 255);
        std::vector<uint8_t> im(size_t(B) * k.cams * k.size * k.size * 3);
        for (auto& x : im) x = uint8_t(u(rng));
        images.upload(im);
        state.upload(randv(size_t(B) * k.state_dim, seed + 1));
        std::vector<float> a = randv(size_t(B) * k.xdim(), seed + 2, 0.5f);
        for (auto& x : a) x = std::max(-1.0f, std::min(1.0f, x));
        actions.upload(a);
        eps.upload(randv(size_t(B) * k.latent, seed + 3));
        r = randv(size_t(B) * k.xdim(), seed + 4);
        R.upload(r);
        kl.resize(1);
    }
};

double objective(ActPolicy& p, Batch& b, float kl_weight) {
    CUDA_CHECK(cudaMemset(b.kl.data(), 0, 4));
    const float* y = p.forward_train(b.state.data(), b.images.data(), nullptr, 0, b.actions.data(), b.eps.data(), b.B,
                                     b.kl.data(), nullptr);
    std::vector<float> h(b.r.size());
    CUDA_CHECK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
    double s = 0;
    for (size_t i = 0; i < h.size(); ++i) s += double(h[i]) * b.r[i];
    return s + double(kl_weight) * b.kl.download()[0];
}

// L(p + h u) - L(p - h u) / 2h = |g| for u = g / |g|, each tensor.
void check_tensors(const std::vector<Tensor*>& p, const std::vector<Tensor*>& g, const std::string& what,
                   const std::function<double()>& loss) {
    for (size_t t = 0; t < p.size(); ++t) {
        const std::vector<float> p0 = p[t]->download(), gv = g[t]->download();
        double gn = 0;
        for (float x : gv) gn += double(x) * x;
        gn = std::sqrt(gn);
        if (gn < 1e-5) {
            // A zero gradient must be real: the loss does not move when the tensor does
            // (the key biases; decoder layer 0's self-attention, whose input is 0, so
            // every query reads the same value row).
            std::vector<float> q = p0;
            std::mt19937_64 rng(11 + t);
            std::normal_distribution<float> nd(0.0f, 0.1f);
            for (auto& x : q) x += nd(rng);
            const double l0 = loss();
            p[t]->upload(q);
            const double l1 = loss();
            p[t]->upload(p0);
            EXPECT_NEAR(l1, l0, 1e-4 * (1.0 + std::fabs(l0))) << what << " tensor " << t << ": gradient 0, but the loss moves";
            continue;
        }
        const double h = std::min(0.05, std::max(1e-4, 0.02 / gn));
        auto at = [&](double step) {
            std::vector<float> q(p0.size());
            for (size_t i = 0; i < q.size(); ++i) q[i] = float(p0[i] + step * gv[i] / gn);
            p[t]->upload(q);
            return loss();
        };
        // central differences at h and h / 2, and Richardson's (4 D(h/2) - D(h)) / 3, which
        // cancels their h^2 error (the curvature of softmax and LayerNorm)
        const double d1 = (at(h) - at(-h)) / (2.0 * h), d2 = (at(0.5 * h) - at(-0.5 * h)) / h;
        const double num = (4.0 * d2 - d1) / 3.0;
        p[t]->upload(p0);
        // 6%: this net's ReLU and max-pool kinks bend finite differences by a few percent
        // (the exact check, PyTorch autograd tensor by tensor, agrees to 1e-5:
        // DumpGradientsForTorch); a wrong or missing term is off by far more
        EXPECT_NEAR(num, gn, 0.06 * gn + 3e-4) << what << " tensor " << t << " (" << p0.size() << " numbers, h " << h
                                               << ", D(h) " << d1 << ", D(h/2) " << d2 << ")";
    }
}

// Every tensor += N(0, sd) (small: a big change makes the net very curved): away from torch's start (zero attention biases), where decoder
// layer 0's first LayerNorm sees an all-zero input (variance 0: a huge, very curved
// gradient that finite differences cannot follow).
void jiggle(const std::vector<Tensor*>& p, float sd, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    for (Tensor* t : p) {
        std::vector<float> v = t->download();
        for (auto& x : v) x += nd(rng);
        t->upload(v);
    }
}

}  // namespace

TEST(Act, GradientMatchesFiniteDifferences) {
    const ActConfig k = tiny();
    ActPolicy pol(k, {0, 2}, "test", 4, true, 7);
    ASSERT_EQ(pol.image_tokens(), 1);
    ASSERT_EQ(pol.tokens(), 2 + 2);
    pol.set_state_norm(std::vector<float>(5, 0.1f), std::vector<float>(5, 2.0f));
    Batch b(k, 3, 100);
    const float w = 0.5f;
    std::vector<Tensor*> p, g, bp, bg;
    pol.params(p, g);
    pol.backbone_params(bp, bg);
    jiggle(p, 0.02f, 77);
    objective(pol, b, w);
    pol.backward(b.R.data(), w, nullptr);
    auto loss = [&]() { return objective(pol, b, w); };
    check_tensors(p, g, "act", loss);
    check_tensors(bp, bg, "backbone", loss);
}

TEST(Act, PredictRowsAreIndependent) {
    const ActConfig k = tiny();
    ActPolicy pol(k, {0, 1}, "test", 4, false, 9);
    Batch b(k, 3, 200);
    const int X = k.xdim();
    std::vector<float> all(size_t(3) * X);
    CUDA_CHECK(cudaMemcpy(all.data(), pol.predict(b.state.data(), b.images.data(), 3, nullptr), all.size() * 4,
                          cudaMemcpyDeviceToHost));
    const size_t img_row = size_t(k.cams) * k.size * k.size * 3;
    for (int i = 0; i < 3; ++i) {
        std::vector<float> one(static_cast<size_t>(X));
        const float* y = pol.predict(b.state.data() + size_t(i) * k.state_dim, b.images.data() + size_t(i) * img_row, 1,
                                     nullptr);
        CUDA_CHECK(cudaMemcpy(one.data(), y, one.size() * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < X; ++j) EXPECT_NEAR(one[size_t(j)], all[size_t(i) * X + j], 2e-5) << "row " << i << " " << j;
    }
}

TEST(Act, SaveLoadGivesTheSameModel) {
    const ActConfig k = tiny();
    ActPolicy pol(k, {1, 0}, "openarm_handover", 4, true, 13);
    pol.set_state_norm(std::vector<float>(5, 0.3f), std::vector<float>(5, 1.5f));
    Checkpoint c;
    pol.save(c);
    const std::string path = ::testing::TempDir() + "crucible_act_test.act";
    c.save(path);
    const Checkpoint c2 = Checkpoint::load(path);
    ASSERT_TRUE(ActPolicy::is_act(c2));
    ActPolicy run(c2, 4, false);
    EXPECT_EQ(run.cameras(), std::vector<int>({1, 0}));
    EXPECT_EQ(run.task(), "openarm_handover");
    EXPECT_EQ(run.config().to_sizes(), k.to_sizes());
    Batch b(k, 2, 300);
    std::vector<float> y1(size_t(2) * k.xdim()), y2(y1.size());
    CUDA_CHECK(cudaMemcpy(y1.data(), pol.predict(b.state.data(), b.images.data(), 2, nullptr), y1.size() * 4,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y2.data(), run.predict(b.state.data(), b.images.data(), 2, nullptr), y2.size() * 4,
                          cudaMemcpyDeviceToHost));
    EXPECT_EQ(y1, y2);
    ActPolicy train_again(c2, 4, true);  // the CVAE's weights are in the file too
    std::remove(path.c_str());
}

TEST(Act, TrainingLowersTheLoss) {
    const ActConfig k = tiny();
    ActPolicy pol(k, {0, 1}, "test", 8, true, 17);
    Batch b(k, 8, 400);
    std::vector<Tensor*> p, g, bp, bg;
    pol.params(p, g);
    pol.backbone_params(bp, bg);
    AdamOptions ao;
    ao.lr = 1e-3f;
    ao.weight_decay = 1e-4f;
    Adam adam(p, g, ao);
    ao.lr = 1e-4f;
    Adam adam_bb(bp, bg, ao);
    forge::DeviceBuffer<float> sums(2), grad(size_t(b.B) * k.xdim());
    double first = 0, last = 0, first_l1 = 0, last_l1 = 0;
    for (int step = 0; step < 60; ++step) {
        CUDA_CHECK(cudaMemset(sums.data(), 0, 8));
        const float* y = pol.forward_train(b.state.data(), b.images.data(), nullptr, 0, b.actions.data(), b.eps.data(),
                                           b.B, sums.data() + 1, nullptr);
        act::l1_loss(y, b.actions.data(), b.B * k.xdim(), grad.data(), sums.data(), nullptr);
        pol.backward(grad.data(), 10.0f, nullptr);
        adam.step(nullptr);
        adam_bb.step(nullptr);
        const auto s = sums.download();
        const double loss = s[0] + 10.0 * s[1];
        ASSERT_TRUE(std::isfinite(loss));
        if (step == 0) first = loss, first_l1 = s[0];
        last = loss, last_l1 = s[0];
    }
    EXPECT_LT(last, 0.5 * first) << "first " << first << ", last " << last;
    EXPECT_LT(last_l1, first_l1) << "L1: first " << first_l1 << ", last " << last_l1;
}

TEST(Act, ResNet18GradientMatchesFiniteDifferences) {
    const int n = 2, S = 32;
    ResNet18 net(S, n, true, 3);
    ASSERT_EQ(net.out_height(), 1);
    forge::DeviceBuffer<float> x, R;
    x.upload(randv(size_t(n) * 3 * S * S, 1));
    const auto r = randv(size_t(n) * ResNet18::kOut, 2);
    R.upload(r);
    auto loss = [&]() {
        const float* y = net.forward(x.data(), n, nullptr);
        std::vector<float> h(r.size());
        CUDA_CHECK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
        double s = 0;
        for (size_t i = 0; i < h.size(); ++i) s += double(h[i]) * r[i];
        return s;
    };
    loss();
    net.backward(R.data(), nullptr);
    std::vector<Tensor*> p, g;
    net.params(p, g);
    ASSERT_EQ(p.size(), 20u);  // ResNet-18's 20 convs
    check_tensors(p, g, "resnet", loss);
}
TEST(Act, DumpGradientsForTorch) {
    const char* path = std::getenv("CRUCIBLE_ACT_DUMP");
    if (!path || !*path) GTEST_SKIP() << "set CRUCIBLE_ACT_DUMP=FILE to write the PyTorch gradient check file";
    const ActConfig k = tiny();
    ActPolicy pol(k, {0, 2}, "test", 4, true, 7);
    pol.set_state_norm(std::vector<float>(5, 0.1f), std::vector<float>(5, 2.0f));
    Batch b(k, 3, 100);
    const float w = 0.5f;
    std::vector<Tensor*> p, g;
    pol.params(p, g);
    jiggle(p, 0.02f, 77);
    CUDA_CHECK(cudaMemset(b.kl.data(), 0, 4));
    const float* y = pol.forward_train(b.state.data(), b.images.data(), nullptr, 0, b.actions.data(), b.eps.data(), b.B,
                                       b.kl.data(), nullptr);
    std::vector<float> pred(b.r.size());
    CUDA_CHECK(cudaMemcpy(pred.data(), y, pred.size() * 4, cudaMemcpyDeviceToHost));
    pol.backward(b.R.data(), w, nullptr);
    Checkpoint c;
    pol.save(c);
    pol.save_grads(c);
    const std::vector<uint8_t> im = b.images.download();
    c.arrays["check.images"] = std::vector<float>(im.begin(), im.end());
    c.arrays["check.state"] = b.state.download();
    c.arrays["check.actions"] = b.actions.download();
    c.arrays["check.eps"] = b.eps.download();
    c.arrays["check.R"] = b.r;
    c.arrays["check.kl_weight"] = {w};
    c.arrays["check.train"] = pred;
    c.arrays["check.kl"] = b.kl.download();
    c.layer_sizes["check"] = {b.B};
    c.save(path);
    std::printf("wrote %s: python tools/act_check_torch.py --grads %s\n", path, path);
}
#endif
