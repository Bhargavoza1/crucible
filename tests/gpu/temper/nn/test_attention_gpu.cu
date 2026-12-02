// Phase 13: attention and DETR transformer layers (temper/nn/attention.h, transformer.h),
// ResNet-18's max pooling (temper/nn/resnet.h).
//   AttentionCore.MatchesCpu: softmax(Q K^T s) V against a double CPU answer; the three
//       input gradients against CPU central differences (double) of sum(O R)
//   MultiHeadAttention.GradientMatchesFiniteDifferences, EncoderLayer.*, DecoderLayer.*:
//       every weight tensor's gradient and the input / position / memory gradients of
//       L = sum(y R) against central differences along the gradient (GPU, float)
//   MaxPool2d.MatchesCpu: forward and backward (the gradient goes to the window's max)
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/nn/attention.h"
#include "temper/nn/transformer.h"
#ifdef TEMPER_HAS_CUDNN
#include "temper/nn/resnet.h"
#endif

using namespace temper;

namespace {

std::vector<float> randv(size_t n, uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}

// CPU attention in double: O = softmax(Q K^T s) V per (b, h); layouts as the GPU's.
std::vector<double> cpu_attention(const std::vector<double>& Q, const std::vector<double>& K, const std::vector<double>& V,
                                  int B, int H, int Tq, int Tk, int dh, double s) {
    const int D = H * dh;
    std::vector<double> O(size_t(B) * Tq * D, 0.0);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < Tq; ++i) {
                std::vector<double> sc(static_cast<size_t>(Tk));
                double mx = -1e300;
                for (int j = 0; j < Tk; ++j) {
                    double a = 0;
                    for (int c = 0; c < dh; ++c)
                        a += Q[(size_t(b) * Tq + i) * D + h * dh + c] * K[(size_t(b) * Tk + j) * D + h * dh + c];
                    sc[size_t(j)] = a * s;
                    mx = std::max(mx, sc[size_t(j)]);
                }
                double z = 0;
                for (auto& x : sc) z += (x = std::exp(x - mx));
                for (int c = 0; c < dh; ++c) {
                    double o = 0;
                    for (int j = 0; j < Tk; ++j) o += sc[size_t(j)] / z * V[(size_t(b) * Tk + j) * D + h * dh + c];
                    O[(size_t(b) * Tq + i) * D + h * dh + c] = o;
                }
            }
    return O;
}

// Checks, for each (name, tensor, gradient): L(p + h u) - L(p - h u) / 2h = |g| for
// u = g / |g| (the directional derivative along the gradient). L is evaluated on the
// GPU (float), so h is not tiny; a tolerance of 3% + an absolute floor.
struct Probe {
    std::string name;
    float* p;      // device
    const float* g;  // device (the analytic gradient, already computed)
    size_t n;
};
void check_directional(const std::vector<Probe>& probes, const std::function<double()>& loss, double rel = 0.03,
                       double floor = 2e-4) {
    for (const Probe& pr : probes) {
        std::vector<float> p(pr.n), g(pr.n);
        CUDA_CHECK(cudaMemcpy(p.data(), pr.p, pr.n * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g.data(), pr.g, pr.n * 4, cudaMemcpyDeviceToHost));
        double gn = 0;
        for (float x : g) gn += double(x) * x;
        gn = std::sqrt(gn);
        if (gn < 1e-6) {
            // A zero gradient must be real: the loss does not move when the tensor
            // does (the key bias: softmax ignores a shift shared by all keys).
            std::vector<float> q = p;
            std::mt19937_64 rng(5);
            std::normal_distribution<float> nd(0.0f, 0.1f);
            for (auto& x : q) x += nd(rng);
            const double l0 = loss();
            CUDA_CHECK(cudaMemcpy(pr.p, q.data(), pr.n * 4, cudaMemcpyHostToDevice));
            const double l1 = loss();
            CUDA_CHECK(cudaMemcpy(pr.p, p.data(), pr.n * 4, cudaMemcpyHostToDevice));
            EXPECT_NEAR(l1, l0, 1e-4 * (1.0 + std::fabs(l0))) << pr.name << ": gradient 0, but the loss moves";
            continue;
        }
        const double h = std::min(0.05, std::max(1e-4, 0.02 / gn));
        auto at = [&](double sgn) {
            std::vector<float> q(pr.n);
            for (size_t i = 0; i < pr.n; ++i) q[i] = float(p[i] + sgn * h * g[i] / gn);
            CUDA_CHECK(cudaMemcpy(pr.p, q.data(), pr.n * 4, cudaMemcpyHostToDevice));
            return loss();
        };
        const double num = (at(1.0) - at(-1.0)) / (2.0 * h);
        CUDA_CHECK(cudaMemcpy(pr.p, p.data(), pr.n * 4, cudaMemcpyHostToDevice));
        EXPECT_NEAR(num, gn, rel * gn + floor) << pr.name << " (|g| " << gn << ", h " << h << ")";
    }
}

}  // namespace

TEST(AttentionCore, MatchesCpu) {
    const int B = 2, H = 3, Tq = 5, Tk = 7, dh = 8, D = H * dh;
    const double s = 1.0 / std::sqrt(double(dh));
    const auto q = randv(size_t(B) * Tq * D, 1), k = randv(size_t(B) * Tk * D, 2), v = randv(size_t(B) * Tk * D, 3);
    const auto r = randv(size_t(B) * Tq * D, 4);
    forge::DeviceBuffer<float> dq, dk, dv, dr, O(size_t(B) * Tq * D), P(size_t(B) * H * Tq * Tk);
    forge::DeviceBuffer<float> gQ(q.size()), gK(k.size()), gV(v.size()), dS(P.size());
    dq.upload(q), dk.upload(k), dv.upload(v), dr.upload(r);
    attn::core_forward(dq.data(), dk.data(), dv.data(), O.data(), P.data(), B, H, Tq, Tk, dh, float(s), nullptr);
    attn::core_backward(dq.data(), dk.data(), dv.data(), P.data(), dr.data(), gQ.data(), gK.data(), gV.data(), dS.data(),
                        B, H, Tq, Tk, dh, float(s), nullptr);
    const std::vector<float> o = O.download(), gq = gQ.download(), gk = gK.download(), gv = gV.download();
    std::vector<double> Qd(q.begin(), q.end()), Kd(k.begin(), k.end()), Vd(v.begin(), v.end());
    const auto ref = cpu_attention(Qd, Kd, Vd, B, H, Tq, Tk, dh, s);
    for (size_t i = 0; i < ref.size(); ++i) ASSERT_NEAR(o[i], ref[i], 1e-5) << "O[" << i << "]";
    // the gradients of sum(O R): central differences in double
    auto L = [&]() {
        const auto Od = cpu_attention(Qd, Kd, Vd, B, H, Tq, Tk, dh, s);
        double sum = 0;
        for (size_t i = 0; i < Od.size(); ++i) sum += Od[i] * r[i];
        return sum;
    };
    auto check = [&](std::vector<double>& X, const std::vector<float>& g, const char* name) {
        for (size_t i = 0; i < X.size(); ++i) {
            const double x0 = X[i], e = 1e-6;
            X[i] = x0 + e;
            const double lp = L();
            X[i] = x0 - e;
            const double lm = L();
            X[i] = x0;
            ASSERT_NEAR(g[i], (lp - lm) / (2 * e), 2e-4) << name << "[" << i << "]";
        }
    };
    check(Qd, gq, "dQ");
    check(Kd, gk, "dK");
    check(Vd, gv, "dV");
}

TEST(MultiHeadAttention, GradientMatchesFiniteDifferences) {
    const int d = 16, H = 4, B = 2, Tq = 3, Tk = 5;
    MultiHeadAttention m(d, H, B, Tq, Tk, 11);
    forge::DeviceBuffer<float> qi, ki, vi, R, gq(size_t(B) * Tq * d), gk(size_t(B) * Tk * d), gv(size_t(B) * Tk * d);
    qi.upload(randv(size_t(B) * Tq * d, 1));
    ki.upload(randv(size_t(B) * Tk * d, 2));
    vi.upload(randv(size_t(B) * Tk * d, 3));
    const auto r = randv(size_t(B) * Tq * d, 4);
    R.upload(r);
    auto loss = [&]() {
        const float* y = m.forward(qi.data(), ki.data(), vi.data(), B, Tq, Tk, nullptr);
        std::vector<float> h(size_t(B) * Tq * d);
        CUDA_CHECK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
        return dot(h, r);
    };
    loss();
    m.backward(R.data(), gq.data(), gk.data(), gv.data(), nullptr);
    std::vector<Tensor*> p, g;
    m.params(p, g);
    std::vector<Probe> probes;
    const char* names[8] = {"Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo"};
    for (size_t i = 0; i < p.size(); ++i) probes.push_back({names[i], p[i]->data(), g[i]->data(), p[i]->size()});
    probes.push_back({"q_in", qi.data(), gq.data(), qi.size()});
    probes.push_back({"k_in", ki.data(), gk.data(), ki.size()});
    probes.push_back({"v_in", vi.data(), gv.data(), vi.size()});
    check_directional(probes, loss);
}

TEST(EncoderLayer, GradientMatchesFiniteDifferences) {
    const int d = 16, H = 4, ff = 24, B = 2, T = 5;
    EncoderLayer e(d, H, ff, B, T, 21);
    e.xavier(5);
    forge::DeviceBuffer<float> x, pos, R, dpos(size_t(B) * T * d);
    x.upload(randv(size_t(B) * T * d, 1));
    pos.upload(randv(size_t(T) * d, 2));
    const auto r = randv(size_t(B) * T * d, 3);
    R.upload(r);
    auto loss = [&]() {
        const float* y = e.forward(x.data(), pos.data(), B, T, nullptr);
        std::vector<float> h(size_t(B) * T * d);
        CUDA_CHECK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
        return dot(h, r);
    };
    loss();
    CUDA_CHECK(cudaMemset(dpos.data(), 0, dpos.size() * 4));
    const float* dx = e.backward(R.data(), dpos.data(), nullptr);
    forge::DeviceBuffer<float> gx(x.size()), gpos(pos.size());
    CUDA_CHECK(cudaMemcpy(gx.data(), dx, gx.size() * 4, cudaMemcpyDeviceToDevice));
    {  // pos is shared by the samples: its gradient is the sum over the batch
        std::vector<float> a = dpos.download(), s(pos.size(), 0.0f);
        for (int b = 0; b < B; ++b)
            for (size_t i = 0; i < s.size(); ++i) s[i] += a[size_t(b) * s.size() + i];
        gpos.upload(s);
    }
    std::vector<Tensor*> p, g;
    e.params(p, g);
    std::vector<Probe> probes;
    for (size_t i = 0; i < p.size(); ++i) probes.push_back({"param " + std::to_string(i), p[i]->data(), g[i]->data(), p[i]->size()});
    probes.push_back({"x", x.data(), gx.data(), x.size()});
    probes.push_back({"pos", pos.data(), gpos.data(), pos.size()});
    check_directional(probes, loss);
}

TEST(DecoderLayer, GradientMatchesFiniteDifferences) {
    const int d = 16, H = 4, ff = 24, B = 2, Tq = 3, Tk = 6;
    DecoderLayer e(d, H, ff, B, Tq, Tk, 31);
    e.xavier(6);
    forge::DeviceBuffer<float> t, qpos, mem, mpos, R;
    forge::DeviceBuffer<float> dqpos(size_t(B) * Tq * d), dmem(size_t(B) * Tk * d), dmpos(size_t(B) * Tk * d);
    t.upload(randv(size_t(B) * Tq * d, 1));
    qpos.upload(randv(size_t(Tq) * d, 2));
    mem.upload(randv(size_t(B) * Tk * d, 3));
    mpos.upload(randv(size_t(Tk) * d, 4));
    const auto r = randv(size_t(B) * Tq * d, 5);
    R.upload(r);
    auto loss = [&]() {
        const float* y = e.forward(t.data(), qpos.data(), mem.data(), mpos.data(), B, Tq, Tk, nullptr);
        std::vector<float> h(size_t(B) * Tq * d);
        CUDA_CHECK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
        return dot(h, r);
    };
    loss();
    for (auto* b : {&dqpos, &dmem, &dmpos}) CUDA_CHECK(cudaMemset(b->data(), 0, b->size() * 4));
    const float* dt = e.backward(R.data(), true, dqpos.data(), dmem.data(), dmpos.data(), nullptr);
    forge::DeviceBuffer<float> gt(t.size()), gqpos(qpos.size()), gmpos(mpos.size());
    CUDA_CHECK(cudaMemcpy(gt.data(), dt, gt.size() * 4, cudaMemcpyDeviceToDevice));
    auto batch_sum = [&](forge::DeviceBuffer<float>& acc, forge::DeviceBuffer<float>& out) {
        std::vector<float> a = acc.download(), s(out.size(), 0.0f);
        for (int b = 0; b < B; ++b)
            for (size_t i = 0; i < s.size(); ++i) s[i] += a[size_t(b) * s.size() + i];
        out.upload(s);
    };
    batch_sum(dqpos, gqpos);
    batch_sum(dmpos, gmpos);
    std::vector<Tensor*> p, g;
    e.params(p, g);
    std::vector<Probe> probes;
    for (size_t i = 0; i < p.size(); ++i) probes.push_back({"param " + std::to_string(i), p[i]->data(), g[i]->data(), p[i]->size()});
    probes.push_back({"t", t.data(), gt.data(), t.size()});
    probes.push_back({"qpos", qpos.data(), gqpos.data(), qpos.size()});
    probes.push_back({"mem", mem.data(), dmem.data(), mem.size()});
    probes.push_back({"mpos", mpos.data(), gmpos.data(), mpos.size()});
    check_directional(probes, loss);
}

#ifdef TEMPER_HAS_CUDNN
TEST(MaxPool2d, MatchesCpu) {
    const int n = 2, C = 3, H = 7, W = 6, k = 3, s = 2, p = 1;
    MaxPool2d mp(C, H, W, k, s, p);
    mp.reserve(n);
    const int Ho = mp.out_height(), Wo = mp.out_width();
    ASSERT_EQ(Ho, 4);
    ASSERT_EQ(Wo, 3);
    const auto x = randv(size_t(n) * C * H * W, 1), dy = randv(size_t(n) * C * Ho * Wo, 2);
    forge::DeviceBuffer<float> dx_in, y(size_t(n) * C * Ho * Wo), ddy, dx(x.size());
    dx_in.upload(x);
    ddy.upload(dy);
    mp.forward(dx_in.data(), y.data(), n, nullptr);
    mp.backward(ddy.data(), dx.data(), n, nullptr);
    const auto yh = y.download(), gx = dx.download();
    std::vector<double> ref_dx(x.size(), 0.0);
    for (int pl = 0; pl < n * C; ++pl)
        for (int oy = 0; oy < Ho; ++oy)
            for (int ox = 0; ox < Wo; ++ox) {
                float best = -1e30f;
                int arg = -1;
                for (int a = 0; a < k; ++a)
                    for (int b = 0; b < k; ++b) {
                        const int iy = oy * s - p + a, ix = ox * s - p + b;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                        const float v = x[size_t(pl) * H * W + size_t(iy) * W + ix];
                        if (arg < 0 || v > best) best = v, arg = iy * W + ix;
                    }
                const size_t o = size_t(pl) * Ho * Wo + size_t(oy) * Wo + ox;
                EXPECT_EQ(yh[o], best);
                ref_dx[size_t(pl) * H * W + size_t(arg)] += dy[o];
            }
    for (size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(gx[i], ref_dx[i], 1e-6) << i;
}
#endif
