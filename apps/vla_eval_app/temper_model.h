#pragma once
// vla_eval_app's VLA on temper (Phase 12): tools/vla_export_temper.py's checkpoint run by
// temper::VlaPolicy on the GPU (no ONNX Runtime): the same sampler, about 15 times
// faster than ONNX Runtime on the CPU. The text vector, cameras and task come from the
// checkpoint (the instruction is fixed per task; run()'s text is not read).
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "forge/util/cuda_check.h"
#include "forge/util/device_buffer.h"
#include "temper/common/checkpoint.h"
#include "temper/vla/vla_policy.h"
#include "vla_model.h"

namespace vla {

struct TemperModel : Policy {
    std::unique_ptr<temper::VlaPolicy> net;
    int steps = 0;  // Euler steps (0: the checkpoint's)
    forge::DeviceBuffer<uint8_t> dimg;
    forge::DeviceBuffer<float> dstate, dnoise;

    TemperModel(const temper::Checkpoint& c, int max_batch, int flow_steps) : steps(flow_steps) {
        net = std::make_unique<temper::VlaPolicy>(c, max_batch);
        const temper::VlaConfig& k = net->config();
        cams = k.cams, size = k.size, text_dim = k.text_dim, chunk = k.chunk, state_dim = k.state_dim, act = k.act;
    }

    void run(int n, uint8_t* images, float* state, float*, float* noise, float* out) override {
        const auto t0 = Clock::now();
        dimg.upload(std::vector<uint8_t>(images, images + size_t(n) * cams * size * size * 3));
        dstate.upload(std::vector<float>(state, state + size_t(n) * state_dim));
        dnoise.upload(std::vector<float>(noise, noise + size_t(n) * chunk * act));
        const float* y = net->sample(dstate.data(), dimg.data(), dnoise.data(), n, steps, nullptr);
        CUDA_CHECK(cudaMemcpy(out, y, size_t(n) * chunk * act * sizeof(float), cudaMemcpyDeviceToHost));
        seconds += since(t0);
        ++calls;
    }
};

}  // namespace vla
