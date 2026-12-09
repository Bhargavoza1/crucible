#pragma once
// vla_eval_app's ACT (Phase 13): act_train_app's checkpoint run by temper::ActPolicy on the GPU
// (z = 0, as ACT runs). The cameras and task come from the checkpoint; there is no text
// and no noise (run()'s are not read). The envs go through the model in slices of
// --act_batch rows (ResNet-18's activations of all envs' images at once would not fit).
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/act/act_policy.h"
#include "temper/common/checkpoint.h"
#include "vla_model.h"

namespace vla {

struct ActModel : Policy {
    std::unique_ptr<temper::ActPolicy> net;
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dstate;
    int slice = 0;

    ActModel(const temper::Checkpoint& c, int max_batch) : slice(max_batch) {
        net = std::make_unique<temper::ActPolicy>(c, max_batch, false);
        const temper::ActConfig& k = net->config();
        cams = k.cams, size = k.size, text_dim = 0, chunk = k.chunk, state_dim = k.state_dim, act = k.act;
        dimg.resize(size_t(max_batch) * cams * size * size * 3);
        dstate.resize(size_t(max_batch) * state_dim);
    }

    void run(int n, uint8_t* images, float* state, float*, float*, float* out) override {
        const auto t0 = Clock::now();
        const size_t fb = size_t(cams) * size * size * 3, X = size_t(chunk) * act;
        for (int r0 = 0; r0 < n; r0 += slice) {
            const int m = std::min(slice, n - r0);
            CUDA_CHECK(cudaMemcpy(dimg.data(), images + size_t(r0) * fb, size_t(m) * fb, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dstate.data(), state + size_t(r0) * state_dim, size_t(m) * state_dim * sizeof(float),
                                  cudaMemcpyHostToDevice));
            const float* y = net->predict(dstate.data(), dimg.data(), m, nullptr);
            CUDA_CHECK(cudaMemcpy(out + size_t(r0) * X, y, size_t(m) * X * sizeof(float), cudaMemcpyDeviceToHost));
        }
        seconds += since(t0);
        ++calls;
    }
};

}  // namespace vla
