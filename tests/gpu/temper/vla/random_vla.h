#pragma once
// Test helpers (Phase 12): a random small VLA checkpoint as tools/vla_export_temper.py
// writes it, random inputs. tests_gpu only.
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "temper/common/checkpoint.h"
#include "temper/vla/vla_policy.h"

namespace vla_test {

using temper::Checkpoint;
using temper::VlaConfig;

inline std::vector<float> randf(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// A random small VLA as tools/vla_export_temper.py writes it.
inline Checkpoint random_vla(const VlaConfig& k) {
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

inline std::vector<float> random_images(size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> d(0, 255);
    std::vector<float> v(n);
    for (auto& x : v) x = float(d(g));
    return v;
}

}  // namespace vla_test
