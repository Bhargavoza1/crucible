#include "temper/nn/channel_affine.h"

#include <stdexcept>
#include <vector>

#include "forge/util/cuda_check.h"

namespace temper {

namespace {

__global__ void channel_affine_kernel(const float* x, float* y, const float* scale, const float* shift, size_t n,
                                      int C, int HW) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = int((i / size_t(HW)) % size_t(C));
    y[i] = x[i] * scale[c] + (shift ? shift[c] : 0.0f);
}

int blocks(size_t n) { return int((n + 255) / 256); }

}  // namespace

ChannelAffine::ChannelAffine(int C, int HW) : scale(1, C), shift(1, C), C_(C), HW_(HW) {
    if (C <= 0 || HW <= 0) throw std::runtime_error("ChannelAffine: bad sizes");
    scale.upload(std::vector<float>(size_t(C), 1.0f));
    shift.upload(std::vector<float>(size_t(C), 0.0f));
}

void ChannelAffine::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    const size_t n = size_t(batch) * C_ * HW_;
    if (n == 0) return;
    channel_affine_kernel<<<blocks(n), 256, 0, stream>>>(x, y, scale.data(), shift.data(), n, C_, HW_);
    KERNEL_CHECK();
}

void ChannelAffine::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    const size_t n = size_t(batch) * C_ * HW_;
    if (n == 0 || !dx) return;
    channel_affine_kernel<<<blocks(n), 256, 0, stream>>>(dy, dx, scale.data(), nullptr, n, C_, HW_);
    KERNEL_CHECK();
}

}  // namespace temper
