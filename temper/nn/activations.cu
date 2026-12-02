#include "temper/nn/activations.h"

#include <stdexcept>

#include "forge/util/cuda_check.h"

namespace temper {

namespace {

__global__ void elu_forward_kernel(const float* x, float* y, size_t n, float alpha) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = v > 0.0f ? v : alpha * expm1f(v);
}

__global__ void elu_backward_kernel(const float* x, const float* dy, float* dx, size_t n, float alpha) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    dx[i] = dy[i] * (v > 0.0f ? 1.0f : alpha * expf(v));
}

__global__ void relu_forward_kernel(const float* x, float* y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i], 0.0f);
}

__global__ void relu_backward_kernel(const float* x, const float* dy, float* dx, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
}

__global__ void tanh_forward_kernel(const float* x, float* y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(x[i]);
}

__global__ void tanh_backward_kernel(const float* y, const float* dy, float* dx, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = dy[i] * (1.0f - y[i] * y[i]);
}

__global__ void gelu_forward_kernel(const float* x, float* y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678f));
}

__global__ void gelu_backward_kernel(const float* x, const float* dy, float* dx, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const float cdf = 0.5f * (1.0f + erff(v * 0.70710678f));
    const float pdf = 0.39894228f * expf(-0.5f * v * v);
    dx[i] = dy[i] * (cdf + v * pdf);
}

int blocks(size_t n) { return int((n + 255) / 256); }

}  // namespace

void Elu::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    x_ = x;
    const size_t n = size_t(batch) * dim_;
    if (n == 0) return;
    elu_forward_kernel<<<blocks(n), 256, 0, stream>>>(x, y, n, alpha_);
    KERNEL_CHECK();
}

void Elu::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    if (!x_) throw std::runtime_error("Elu::backward before forward");
    const size_t n = size_t(batch) * dim_;
    if (n == 0 || !dx) return;
    elu_backward_kernel<<<blocks(n), 256, 0, stream>>>(x_, dy, dx, n, alpha_);
    KERNEL_CHECK();
}

void Relu::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    x_ = x;
    const size_t n = size_t(batch) * dim_;
    if (n == 0) return;
    relu_forward_kernel<<<blocks(n), 256, 0, stream>>>(x, y, n);
    KERNEL_CHECK();
}

void Relu::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    if (!x_) throw std::runtime_error("Relu::backward before forward");
    const size_t n = size_t(batch) * dim_;
    if (n == 0 || !dx) return;
    relu_backward_kernel<<<blocks(n), 256, 0, stream>>>(x_, dy, dx, n);
    KERNEL_CHECK();
}

void Tanh::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    y_ = y;
    const size_t n = size_t(batch) * dim_;
    if (n == 0) return;
    tanh_forward_kernel<<<blocks(n), 256, 0, stream>>>(x, y, n);
    KERNEL_CHECK();
}

void Tanh::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    if (!y_) throw std::runtime_error("Tanh::backward before forward");
    const size_t n = size_t(batch) * dim_;
    if (n == 0 || !dx) return;
    tanh_backward_kernel<<<blocks(n), 256, 0, stream>>>(y_, dy, dx, n);
    KERNEL_CHECK();
}

void Gelu::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    x_ = x;
    const size_t n = size_t(batch) * dim_;
    if (n == 0) return;
    gelu_forward_kernel<<<blocks(n), 256, 0, stream>>>(x, y, n);
    KERNEL_CHECK();
}

void Gelu::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    if (!x_) throw std::runtime_error("Gelu::backward before forward");
    const size_t n = size_t(batch) * dim_;
    if (n == 0 || !dx) return;
    gelu_backward_kernel<<<blocks(n), 256, 0, stream>>>(x_, dy, dx, n);
    KERNEL_CHECK();
}

}  // namespace temper
