// Phase 12: ReinFlow (temper/vla/reinflow.h) on a small random VLA.
//   LogProbMatchesSample: the log-likelihood of sampled chains, recomputed by
//       log_prob(), is the one sample() gave; sigma starts at sigma_init
//   GradientMatchesFiniteDifferences: backward()'s gradients of sum_b coef_b log pi_b
//       against central differences along each tensor's gradient (velocity net and
//       noise net)
//   GradientStepRaisesLogProb: a small gradient step on coef = -1 (maximize log pi of
//       the chains) raises their log-likelihood (the sign is right end to end)
#ifdef TEMPER_HAS_CUDNN
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/device_buffer.h"
#include "gpu/temper/vla/random_vla.h"
#include "temper/vla/reinflow.h"
#include "temper/vla/vla_policy.h"

using namespace temper;

namespace {

struct Rig {
    VlaConfig k;
    Checkpoint c;
    std::unique_ptr<VlaPolicy> vla;
    std::unique_ptr<ReinFlow> rf;
    forge::DeviceBuffer<float> cond, xs, logp, x0, eps, coef;
    forge::DeviceBuffer<uint8_t> img;
    forge::DeviceBuffer<float> state;
    int B = 5;

    explicit Rig(int steps = 3) {
        k.cams = 2, k.size = 40, k.text_dim = 16, k.chunk = 3, k.act = 4, k.state_dim = 6, k.flow_steps = 5;
        c = vla_test::random_vla(k);
        vla = std::make_unique<VlaPolicy>(c, 8);
        ReinFlowOptions o;
        o.steps = steps;
        o.hidden = 32;
        rf = std::make_unique<ReinFlow>(*vla, 8, o, 7);
        const auto im = vla_test::random_images(size_t(B) * k.cams * k.size * k.size * 3, 1);
        std::vector<uint8_t> u8(im.begin(), im.end());
        img.upload(u8);
        state.upload(vla_test::randf(size_t(B) * k.state_dim, 2));
        const float* cd = vla->condition(state.data(), img.data(), B, nullptr);
        cond.resize(size_t(B) * vla->cond_dim());
        CUDA_CHECK(cudaMemcpy(cond.data(), cd, cond.size() * 4, cudaMemcpyDeviceToDevice));
        x0.upload(vla_test::randf(size_t(B) * k.xdim(), 3));
        eps.upload(vla_test::randf(size_t(B) * steps * k.xdim(), 4));
        xs.resize(size_t(B) * (steps + 1) * k.xdim());
        logp.resize(size_t(B));
        rf->sample(cond.data(), x0.data(), eps.data(), B, xs.data(), logp.data(), nullptr);
    }
    // sum_b coef_b log pi_b under the current weights (double on the host)
    double objective(const std::vector<float>& cf) {
        forge::DeviceBuffer<float> lp(static_cast<size_t>(B));
        rf->log_prob(cond.data(), xs.data(), B, lp.data(), nullptr);
        const auto h = lp.download();
        double f = 0;
        for (int b = 0; b < B; ++b) f += double(cf[size_t(b)]) * h[size_t(b)];
        return f;
    }
};

TEST(ReinFlowGpu, LogProbMatchesSample) {
    Rig s;
    const auto sampled = s.logp.download();
    forge::DeviceBuffer<float> lp(static_cast<size_t>(s.B));
    s.rf->log_prob(s.cond.data(), s.xs.data(), s.B, lp.data(), nullptr);
    const auto again = lp.download();
    for (int b = 0; b < s.B; ++b) EXPECT_NEAR(again[size_t(b)], sampled[size_t(b)], 1e-3) << "row " << b;
    float sm = 0;
    CUDA_CHECK(cudaMemcpy(&sm, s.rf->sigma_mean(), 4, cudaMemcpyDeviceToHost));
    std::printf("ReinFlowGpu: log pi of %d chains %.2f ... %.2f, mean sigma %.4f (init %.4f)\n", s.B, sampled[0],
                sampled[size_t(s.B - 1)], sm, s.rf->options().sigma_init);
    EXPECT_NEAR(sm, s.rf->options().sigma_init, 0.005f);
}

TEST(ReinFlowGpu, GradientMatchesFiniteDifferences) {
    // Per tensor, a directional derivative: move ALL its weights along its gradient g by
    // +-h g / |g| and compare (f+ - f-) / 2h with |g|, h sized so f moves by about 0.1.
    // Single weights are too weak a signal: log pi of a chain is about 70, its float32
    // sum is good to about 1e-4.
    // The noise net's last layer starts at 0.01 x its init (sigma at sigma_init
    // everywhere), which makes the gradients into its hidden layers 100 x too small to
    // measure: here it gets normal-size random weights first.
    Rig s;
    std::vector<Tensor*> P, G;
    s.rf->params(P, G);
    // vel net: Linear 0 (W, b), 2, 4, 6 -> P[0..7]; noise net: Linear 0, 2, 4 -> P[8..13]
    ASSERT_EQ(P.size(), size_t(14));
    P[12]->upload(vla_test::randf(P[12]->size(), 99, 0.15f));
    const std::vector<float> cf = {0.7f, -1.3f, 0.4f, 1.1f, -0.2f};
    forge::DeviceBuffer<float> dcf;
    dcf.upload(cf);
    s.rf->backward(s.cond.data(), s.xs.data(), dcf.data(), s.B, nullptr);
    double worst = 0;
    for (size_t t = 0; t < P.size(); ++t) {
        const auto g = G[t]->download();
        double norm = 0;
        for (float u : g) norm += double(u) * u;
        norm = std::sqrt(norm);
        if (norm < 1e-6) continue;
        const auto w0 = P[t]->download();
        const double h = std::min(0.05, std::max(1e-5, 0.05 / norm));
        auto moved = [&](double sign) {
            std::vector<float> w(w0);
            for (size_t i = 0; i < w.size(); ++i) w[i] = float(w0[i] + sign * h * g[i] / norm);
            P[t]->upload(w);
            return s.objective(cf);
        };
        const double fp = moved(1.0), fm = moved(-1.0);
        P[t]->upload(w0);
        const double num = (fp - fm) / (2.0 * h);
        const double err = std::fabs(num - norm) / norm;
        worst = std::max(worst, err);
        std::printf("ReinFlowGpu: tensor %2zu (%s, %zu numbers): |g| %.4g, along g numerically %.4g, error %.2e\n", t,
                    t < 8 ? "velocity net" : "noise net", g.size(), norm, num, err);
        EXPECT_LT(err, 0.03) << "tensor " << t;
    }
    std::printf("ReinFlowGpu: worst relative error along the gradients %.2e\n", worst);
}

TEST(ReinFlowGpu, GradientStepRaisesLogProb) {
    // One small plain gradient step on loss = -sum log pi raises sum log pi (the sign,
    // end to end). Small: log pi is very sensitive to the velocity net (sigma 0.04), so
    // a large step overshoots (vla_rl_finetune_app's lr is small for the same reason).
    Rig s;
    const std::vector<float> cf(size_t(s.B), -1.0f);
    forge::DeviceBuffer<float> dcf;
    dcf.upload(cf);
    const double before = -s.objective(cf);
    std::vector<Tensor*> P, G;
    s.rf->params(P, G);
    s.rf->backward(s.cond.data(), s.xs.data(), dcf.data(), s.B, nullptr);
    double n2 = 0;
    std::vector<std::vector<float>> gs;
    for (Tensor* g : G) {
        gs.push_back(g->download());
        for (float u : gs.back()) n2 += double(u) * u;
    }
    const double alpha = 1e-3 / std::sqrt(n2);  // all weights together move by 1e-3
    for (size_t t = 0; t < P.size(); ++t) {
        auto w = P[t]->download();
        for (size_t i = 0; i < w.size(); ++i) w[i] = float(w[i] - alpha * gs[t][i]);
        P[t]->upload(w);
    }
    const double after = -s.objective(cf);
    std::printf("ReinFlowGpu: sum log pi %.4f -> %.4f after a gradient step of length 1e-3 (|g| %.3g, first order %+.4f)\n",
                before, after, std::sqrt(n2), 1e-3 * std::sqrt(n2));
    EXPECT_GT(after, before);
}

}  // namespace

#endif  // TEMPER_HAS_CUDNN
