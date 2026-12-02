// Phase 12: ReinFlow (temper/vla/reinflow.h) on a small random VLA.
//   LogProbMatchesSample: the log-likelihood of sampled chains, recomputed by
//       log_prob(), is the one sample() gave; sigma starts at sigma_init
//   GradientMatchesFiniteDifferences: backward()'s gradients of sum_b coef_b log pi_b
//       against central differences, for weights of the velocity net and the noise net
//   AdamStepRaisesLogProb: one Adam step on coef = -1 (maximize log pi of the chains)
//       raises their log-likelihood (the sign is right end to end)
#ifdef TEMPER_HAS_CUDNN
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/device_buffer.h"
#include "gpu/temper/vla/random_vla.h"
#include "temper/optim/adam.h"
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
    Rig s;
    const std::vector<float> cf = {0.7f, -1.3f, 0.4f, 1.1f, -0.2f};
    forge::DeviceBuffer<float> dcf;
    dcf.upload(cf);
    s.rf->backward(s.cond.data(), s.xs.data(), dcf.data(), s.B, nullptr);
    std::vector<Tensor*> P, G;
    s.rf->params(P, G);
    // vel net: Linear 0 (W, b), 2, 4, 6 -> P[0..7]; noise net: Linear 0, 2, 4 -> P[8..13]
    ASSERT_EQ(P.size(), size_t(14));
    int checked = 0;
    double worst = 0;
    for (size_t t : {size_t(0), size_t(1), size_t(6), size_t(7), size_t(8), size_t(12), size_t(13)}) {
        const auto g = G[t]->download();
        // the 3 largest gradients of this tensor (tiny ones are lost in float32 noise)
        std::vector<size_t> idx(g.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(),
                          [&](size_t a, size_t b) { return std::fabs(g[a]) > std::fabs(g[b]); });
        for (int j = 0; j < 3; ++j) {
            const size_t i = idx[size_t(j)];
            auto w = P[t]->download();
            const float w0 = w[i], h = 1e-3f * std::max(1.0f, std::fabs(w0));
            w[i] = w0 + h;
            P[t]->upload(w);
            const double fp = s.objective(cf);
            w[i] = w0 - h;
            P[t]->upload(w);
            const double fm = s.objective(cf);
            w[i] = w0;
            P[t]->upload(w);
            const double num = (fp - fm) / (2.0 * double(h));
            const double err = std::fabs(num - double(g[i])) / (std::fabs(double(g[i])) + 1e-2);
            worst = std::max(worst, err);
            EXPECT_LT(err, 0.05) << "tensor " << t << " index " << i << ": backward " << g[i] << ", numeric " << num;
            ++checked;
        }
    }
    std::printf("ReinFlowGpu: %d gradients against central differences, worst relative error %.2e\n", checked, worst);
}

TEST(ReinFlowGpu, AdamStepRaisesLogProb) {
    Rig s;
    const std::vector<float> cf(size_t(s.B), -1.0f);  // loss = -sum log pi
    forge::DeviceBuffer<float> dcf;
    dcf.upload(cf);
    const double before = -s.objective(cf);
    std::vector<Tensor*> P, G;
    s.rf->params(P, G);
    AdamOptions ao;
    ao.lr = 1e-3f;
    Adam adam(P, G, ao);
    s.rf->backward(s.cond.data(), s.xs.data(), dcf.data(), s.B, nullptr);
    adam.step(nullptr);
    const double after = -s.objective(cf);
    std::printf("ReinFlowGpu: sum log pi %.3f -> %.3f after one Adam step\n", before, after);
    EXPECT_GT(after, before);
}

}  // namespace

#endif  // TEMPER_HAS_CUDNN
