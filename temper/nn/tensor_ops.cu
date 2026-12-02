#include "temper/nn/tensor_ops.h"

#include "forge/util/cuda_check.h"

namespace temper {
namespace ops {

namespace {

constexpr int kThreads = 256;
int blocks(size_t n) { return int((n + kThreads - 1) / kThreads); }

__global__ void add_kernel(const float* a, const float* b, float* out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_to_kernel(float* dst, const float* src, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void add_row_kernel(const float* x, const float* row, float* out, size_t total, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) out[i] = x[i] + row[i % n];
}

__global__ void sum_rows_kernel(const float* x, float* out, int rows, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int b = 0; b < rows; ++b) s += x[size_t(b) * n + i];
    out[i] = s;
}

__global__ void add_relu_kernel(const float* a, const float* b, float* out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(0.0f, a[i] + b[i]);
}

__global__ void relu_grad_kernel(const float* out, const float* dy, float* d, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = out[i] > 0.0f ? dy[i] : 0.0f;
}

__global__ void fill_kernel(float* x, float v, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

}  // namespace

void add(const float* a, const float* b, float* out, size_t n, cudaStream_t stream) {
    if (!n) return;
    add_kernel<<<blocks(n), kThreads, 0, stream>>>(a, b, out, n);
    KERNEL_CHECK();
}

void add_to(float* dst, const float* src, size_t n, cudaStream_t stream) {
    if (!n) return;
    add_to_kernel<<<blocks(n), kThreads, 0, stream>>>(dst, src, n);
    KERNEL_CHECK();
}

void add_row(const float* x, const float* row, float* out, int rows, size_t n, cudaStream_t stream) {
    const size_t total = size_t(rows) * n;
    if (!total) return;
    add_row_kernel<<<blocks(total), kThreads, 0, stream>>>(x, row, out, total, n);
    KERNEL_CHECK();
}

void sum_rows(const float* x, float* out, int rows, size_t n, cudaStream_t stream) {
    if (!n) return;
    sum_rows_kernel<<<blocks(n), kThreads, 0, stream>>>(x, out, rows, n);
    KERNEL_CHECK();
}

void add_relu(const float* a, const float* b, float* out, size_t n, cudaStream_t stream) {
    if (!n) return;
    add_relu_kernel<<<blocks(n), kThreads, 0, stream>>>(a, b, out, n);
    KERNEL_CHECK();
}

void relu_grad(const float* out, const float* dy, float* d, size_t n, cudaStream_t stream) {
    if (!n) return;
    relu_grad_kernel<<<blocks(n), kThreads, 0, stream>>>(out, dy, d, n);
    KERNEL_CHECK();
}

void fill(float* x, float v, size_t n, cudaStream_t stream) {
    if (!n) return;
    fill_kernel<<<blocks(n), kThreads, 0, stream>>>(x, v, n);
    KERNEL_CHECK();
}

}  // namespace ops
}  // namespace temper
