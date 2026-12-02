// Phase 12: the VLA in temper (temper::VlaPolicy), for RL fine-tuning in the engine.
//   GeluGpu, ChannelAffineGpu: the new layers against the CPU answer key (double)
//   VlaGpu.MatchesReference: a small VLA with random weights, the whole sampler on
//       the GPU against a double CPU forward written here from tools/vla_train.py
//   VlaGpu.MatchesPyTorch: a real exported VLA (tools/vla_export_temper.py) against
//       PyTorch's own chunks for the test inputs stored in the file. Needs the file:
//         CRUCIBLE_VLA=runs/ho_vla_st_e20.vla ./tests/tests_gpu --gtest_filter='VlaGpu.*'
//       (skipped without CRUCIBLE_VLA). Also prints the sampler's time for 500 envs.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "forge/util/device_buffer.h"
#include "temper/common/checkpoint.h"
#include "temper/nn/activations.h"
#include "temper/nn/channel_affine.h"
#include "temper/nn/reference_cpu.h"
#ifdef TEMPER_HAS_CUDNN
#include "temper/vla/vla_policy.h"
#endif

using namespace temper;

namespace {

std::vector<float> randf(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}
double max_abs(const std::vector<float>& a, const std::vector<double>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(double(a[i]) - b[i]));
    return e;
}

TEST(GeluGpu, MatchesReference) {
    const int batch = 7, dim = 300;
    const auto x = randf(size_t(batch) * dim, 1, 2.0f), dy = randf(size_t(batch) * dim, 2);
    forge::DeviceBuffer<float> dx_in, y, ddy, dx;
    dx_in.upload(x), ddy.upload(dy);
    y.resize(x.size()), dx.resize(x.size());
    Gelu g(dim);
    g.forward(dx_in.data(), y.data(), batch, nullptr);
    g.backward(ddy.data(), dx.data(), batch, nullptr);
    std::vector<double> ry(x.size()), rdx(x.size());
    for (size_t i = 0; i < x.size(); ++i) ry[i] = ref::gelu(x[i]), rdx[i] = dy[i] * ref::gelu_grad(x[i]);
    EXPECT_LT(max_abs(y.download(), ry), 1e-5);
    EXPECT_LT(max_abs(dx.download(), rdx), 1e-5);
}

TEST(ChannelAffineGpu, MatchesReference) {
    const int batch = 5, C = 6, HW = 35;
    const auto x = randf(size_t(batch) * C * HW, 3), dy = randf(size_t(batch) * C * HW, 4);
    const auto sc = randf(C, 5), sh = randf(C, 6);
    ChannelAffine f(C, HW);
    f.scale.upload(sc), f.shift.upload(sh);
    forge::DeviceBuffer<float> dxin, y, ddy, dx;
    dxin.upload(x), ddy.upload(dy);
    y.resize(x.size()), dx.resize(x.size());
    f.forward(dxin.data(), y.data(), batch, nullptr);
    f.backward(ddy.data(), dx.data(), batch, nullptr);
    std::vector<double> ry(x.size()), rdx(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const int c = int((i / HW) % C);
        ry[i] = double(x[i]) * sc[size_t(c)] + sh[size_t(c)];
        rdx[i] = double(dy[i]) * sc[size_t(c)];
    }
    EXPECT_LT(max_abs(y.download(), ry), 1e-5);
    EXPECT_LT(max_abs(dx.download(), rdx), 1e-5);
}

#ifdef TEMPER_HAS_CUDNN

// ---- a double CPU forward of tools/vla_train.py's Vla (the answer key) ----
struct RefVla {
    const Checkpoint& c;
    VlaConfig k;
    std::vector<double> a(const std::string& n) const {
        const auto& v = c.array("vla." + n);
        return {v.begin(), v.end()};
    }
    // cond of one sample: images uint8 [cams][S][S][3], state raw [state_dim]
    std::vector<double> condition(const float* img, const float* state) const {
        const int S = k.size;
        const std::vector<double> text = a("text");
        std::vector<double> cond;
        for (int cam = 0; cam < k.cams; ++cam) {
            const std::string p = "enc." + std::to_string(cam) + ".";
            std::vector<double> x(size_t(3) * S * S);
            for (int ch = 0; ch < 3; ++ch)
                for (int i = 0; i < S; ++i)
                    for (int j = 0; j < S; ++j)
                        x[(size_t(ch) * S + i) * S + j] = img[((size_t(cam) * S + i) * S + j) * 3 + ch] / 255.0;
            std::vector<double> g;
            ref::linear_forward(text, a(p + "film.weight"), a(p + "film.bias"), 1, k.text_dim, 256, g);
            int H = S;
            auto conv = [&](std::vector<double>& v, int Cin, int Cout, int ks, int st, const char* n) {
                ref::ConvShape s{Cin, H, H, Cout, ks, st, 0};
                std::vector<double> y;
                ref::conv2d_forward(v, a(p + n + ".weight"), a(p + n + ".bias"), 1, s, y);
                H = s.Ho();
                v = y;
            };
            auto film = [&](std::vector<double>& v, int which) {
                const size_t hw = v.size() / 64;
                for (size_t i = 0; i < v.size(); ++i) {
                    const size_t ch = i / hw;
                    v[i] = v[i] * (1.0 + g[128 * size_t(which) + ch]) + g[128 * size_t(which) + 64 + ch];
                }
            };
            auto relu = [](std::vector<double>& v) {
                for (auto& u : v) u = std::max(u, 0.0);
            };
            conv(x, 3, 32, 5, 2, "c1"), relu(x);
            conv(x, 32, 64, 3, 2, "c2"), film(x, 0), relu(x);
            conv(x, 64, 64, 3, 2, "c3"), relu(x);
            conv(x, 64, 64, 3, 1, "c4"), film(x, 1), relu(x);
            std::vector<double> f, fl;
            ref::linear_forward(x, a(p + "fc.0.weight"), a(p + "fc.0.bias"), 1, int(x.size()), 256, f);
            ref::layernorm_forward(f, a(p + "fc.1.weight"), a(p + "fc.1.bias"), 1, 256, 1e-5, fl);
            cond.insert(cond.end(), fl.begin(), fl.end());
        }
        const auto mean = a("mean"), sd = a("std");
        std::vector<double> s(size_t(k.state_dim)), h, t;
        for (int i = 0; i < k.state_dim; ++i) s[size_t(i)] = (state[i] - mean[size_t(i)]) / sd[size_t(i)];
        ref::linear_forward(s, a("state.0.weight"), a("state.0.bias"), 1, k.state_dim, 128, h);
        ref::linear_forward(text, a("text.0.weight"), a("text.0.bias"), 1, k.text_dim, 128, t);
        for (auto& u : h) cond.push_back(std::max(u, 0.0));
        for (auto& u : t) cond.push_back(std::max(u, 0.0));
        return cond;
    }
    std::vector<double> sample(const float* img, const float* state, const float* noise, int steps) const {
        const auto cond = condition(img, state);
        const int X = k.xdim();
        std::vector<double> x(noise, noise + X);
        for (int s = 0; s < steps; ++s) {
            std::vector<double> in(x);
            const double t = double(s) / steps;
            for (int j = 0; j < 32; ++j) in.push_back(std::sin(t * std::exp(std::log(1000.0) * j / 31.0)));
            for (int j = 0; j < 32; ++j) in.push_back(std::cos(t * std::exp(std::log(1000.0) * j / 31.0)));
            in.insert(in.end(), cond.begin(), cond.end());
            std::vector<double> h = in, y;
            const int dims[5] = {int(in.size()), 512, 512, 512, X};
            for (int l = 0; l < 4; ++l) {
                ref::linear_forward(h, a("vel." + std::to_string(2 * l) + ".weight"), a("vel." + std::to_string(2 * l) + ".bias"),
                                    1, dims[l], dims[l + 1], y);
                if (l < 3)
                    for (auto& u : y) u = ref::gelu(u);
                h = y;
            }
            for (int i = 0; i < X; ++i) x[size_t(i)] += h[size_t(i)] / steps;
        }
        for (auto& u : x) u = std::min(std::max(u, -1.0), 1.0);
        return x;
    }
};

// A random small VLA as tools/vla_export_temper.py writes it.
Checkpoint random_vla(const VlaConfig& k) {
    Checkpoint c;
    c.algo = "vla", c.task = "test";
    c.layer_sizes["vla"] = {k.cams, k.size, k.text_dim, k.chunk, k.act, k.state_dim, k.flow_steps};
    for (int i = 0; i < k.cams; ++i) c.layer_sizes["vla.cameras"].push_back(i);
    unsigned seed = 10;
    auto put = [&](const std::string& n, size_t size, float scale) { c.arrays["vla." + n] = randf(size, ++seed, scale); };
    int H = k.size, n4 = 0;
    for (int cam = 0; cam < k.cams; ++cam) {
        const std::string p = "enc." + std::to_string(cam) + ".";
        const int cin[4] = {3, 32, 64, 64}, cout[4] = {32, 64, 64, 64}, ks[4] = {5, 3, 3, 3}, st[4] = {2, 2, 2, 1};
        H = k.size;
        for (int l = 0; l < 4; ++l) {
            const std::string n = p + "c" + std::to_string(l + 1);
            put(n + ".weight", size_t(cout[l]) * cin[l] * ks[l] * ks[l], 1.0f / std::sqrt(float(cin[l] * ks[l] * ks[l])));
            put(n + ".bias", size_t(cout[l]), 0.1f);
            H = (H - ks[l]) / st[l] + 1;
        }
        n4 = 64 * H * H;
        put(p + "film.weight", size_t(256) * k.text_dim, 0.1f);
        put(p + "film.bias", 256, 0.1f);
        put(p + "fc.0.weight", size_t(256) * n4, 1.0f / std::sqrt(float(n4)));
        put(p + "fc.0.bias", 256, 0.1f);
        put(p + "fc.1.weight", 256, 1.0f);
        put(p + "fc.1.bias", 256, 0.1f);
    }
    put("state.0.weight", size_t(128) * k.state_dim, 0.3f);
    put("state.0.bias", 128, 0.1f);
    put("text.0.weight", size_t(128) * k.text_dim, 0.3f);
    put("text.0.bias", 128, 0.1f);
    const int in = k.xdim() + 64 + 256 * k.cams + 256;
    const int dims[5] = {in, 512, 512, 512, k.xdim()};
    for (int l = 0; l < 4; ++l) {
        put("vel." + std::to_string(2 * l) + ".weight", size_t(dims[l + 1]) * dims[l], 1.0f / std::sqrt(float(dims[l])));
        put("vel." + std::to_string(2 * l) + ".bias", size_t(dims[l + 1]), 0.05f);
    }
    put("mean", size_t(k.state_dim), 0.5f);
    c.arrays["vla.std"] = std::vector<float>(size_t(k.state_dim), 0.7f);
    c.arrays["vla.std"][1] = 1e30f;  // a column the model never sees (--no_velocity)
    put("text", size_t(k.text_dim), 1.0f);
    return c;
}

std::vector<float> random_images(size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> d(0, 255);
    std::vector<float> v(n);
    for (auto& x : v) x = float(d(g));
    return v;
}

// Run the GPU sampler on host inputs (images as uint8 values in floats).
std::vector<float> gpu_sample(VlaPolicy& p, const std::vector<float>& img, const std::vector<float>& state,
                              const std::vector<float>& noise, int B, int steps) {
    std::vector<uint8_t> u8(img.size());
    for (size_t i = 0; i < img.size(); ++i) u8[i] = uint8_t(img[i]);
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, dn;
    dimg.upload(u8), dst.upload(state), dn.upload(noise);
    const float* out = p.sample(dst.data(), dimg.data(), dn.data(), B, steps, nullptr);
    std::vector<float> h(size_t(B) * p.config().xdim());
    CUDA_CHECK(cudaMemcpy(h.data(), out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

TEST(VlaGpu, MatchesReference) {
    VlaConfig k;
    k.cams = 2, k.size = 40, k.text_dim = 16, k.chunk = 3, k.act = 4, k.state_dim = 6, k.flow_steps = 5;
    const Checkpoint c = random_vla(k);
    const int B = 3;
    VlaPolicy p(c, 8);
    EXPECT_EQ(p.cond_dim(), 256 * 2 + 256);
    const auto img = random_images(size_t(B) * k.cams * k.size * k.size * 3, 1);
    const auto state = randf(size_t(B) * k.state_dim, 2), noise = randf(size_t(B) * k.xdim(), 3);
    const RefVla r{c, k};
    for (int steps : {5, 2}) {
        const auto got = gpu_sample(p, img, state, noise, B, steps);
        double e = 0;
        for (int b = 0; b < B; ++b) {
            const auto want = r.sample(img.data() + size_t(b) * k.cams * k.size * k.size * 3,
                                       state.data() + size_t(b) * k.state_dim, noise.data() + size_t(b) * k.xdim(), steps);
            for (int i = 0; i < k.xdim(); ++i) e = std::max(e, std::fabs(double(got[size_t(b) * k.xdim() + i]) - want[size_t(i)]));
        }
        std::printf("VlaGpu: random VLA, %d steps: max difference to the CPU answer key %.2e\n", steps, e);
        EXPECT_LT(e, 1e-4) << steps << " steps";
    }    // more rows than the encoders' slice (kEncBatch): rows on both sides of the cut
    const int NB = VlaPolicy::kEncBatch + 5;
    VlaPolicy pb(c, NB);
    const auto img2 = random_images(size_t(NB) * k.cams * k.size * k.size * 3, 4);
    const auto state2 = randf(size_t(NB) * k.state_dim, 5), noise2 = randf(size_t(NB) * k.xdim(), 6);
    const auto got = gpu_sample(pb, img2, state2, noise2, NB, k.flow_steps);
    double e = 0;
    for (int b : {0, VlaPolicy::kEncBatch - 1, VlaPolicy::kEncBatch, NB - 1}) {
        const auto want = r.sample(img2.data() + size_t(b) * k.cams * k.size * k.size * 3,
                                   state2.data() + size_t(b) * k.state_dim, noise2.data() + size_t(b) * k.xdim(),
                                   k.flow_steps);
        for (int i = 0; i < k.xdim(); ++i) e = std::max(e, std::fabs(double(got[size_t(b) * k.xdim() + i]) - want[size_t(i)]));
    }
    std::printf("VlaGpu: random VLA, %d rows (encoders in slices of %d): max difference %.2e\n", NB,
                VlaPolicy::kEncBatch, e);
    EXPECT_LT(e, 1e-4);
}

TEST(VlaGpu, MatchesPyTorch) {
    const char* path = std::getenv("CRUCIBLE_VLA");
    if (!path) GTEST_SKIP() << "set CRUCIBLE_VLA to a file from tools/vla_export_temper.py";
    const Checkpoint c = Checkpoint::load(path);
    const VlaConfig k = VlaPolicy::config_from(c);
    const auto& t = c.layer_sizes.at("vla.test");
    const int B = t[0];
    {
        VlaPolicy p(c, B);
        std::printf("VlaGpu: %s: %s, cameras %zu at %dx%d, chunk %d x %d, %.2f M parameters\n", path, p.task().c_str(),
                    p.cameras().size(), k.size, k.size, k.chunk, k.act, double(p.num_params()) / 1e6);
        const char* names[2] = {"vla.test.chunk_a", "vla.test.chunk_b"};
        for (int i = 0; i < 2; ++i) {
            const auto got = gpu_sample(p, c.array("vla.test.images"), c.array("vla.test.state"), c.array("vla.test.noise"), B, t[1 + i]);
            const auto& want = c.array(names[i]);
            ASSERT_EQ(got.size(), want.size());
            double e = 0;
            for (size_t j = 0; j < got.size(); ++j) e = std::max(e, std::fabs(double(got[j]) - double(want[j])));
            std::printf("VlaGpu: %d flow steps: max difference to PyTorch %.2e\n", t[1 + i], e);
            EXPECT_LT(e, 1e-3) << t[1 + i] << " steps";
        }
    }  // free p before the big one
    // speed: 500 envs (vla_app's eval), the model's flow steps
    const int N = 500;
    std::vector<float> img(size_t(N) * k.cams * k.size * k.size * 3, 128.0f), st(size_t(N) * k.state_dim, 0.0f),
        nz(size_t(N) * k.xdim(), 0.0f);
    VlaPolicy big(c, N);
    gpu_sample(big, img, st, nz, N, 0);  // warm-up
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dst, dn;
    dimg.upload(std::vector<uint8_t>(img.size(), 128)), dst.upload(st), dn.upload(nz);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    const int reps = 10;
    for (int r = 0; r < reps; ++r) big.sample(dst.data(), dimg.data(), dn.data(), N, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("VlaGpu: %d envs, %d flow steps: %.1f ms per call (vla_app's ONNX Runtime on the CPU: about 300 ms); "
                "GPU memory in use %.2f GB\n", N, k.flow_steps, ms, double(total_b - free_b) / 1e9);
}

#endif  // TEMPER_HAS_CUDNN

}  // namespace
