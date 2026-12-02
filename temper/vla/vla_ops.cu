#include "temper/vla/vla_ops.h"

#include "forge/util/cuda_check.h"

namespace temper {
namespace vla {

namespace {

__global__ void normalize_kernel(const float* x, const float* mean, const float* std, float* y, size_t n, int cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = int(i % size_t(cols));
    y[i] = (x[i] - mean[c]) / std[c];
}

__global__ void fill_rows_kernel(const float* row, float* dst, int dst_ld, int col, size_t n, int cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t r = i / size_t(cols);
    const int c = int(i % size_t(cols));
    dst[r * size_t(dst_ld) + col + c] = row[c];
}

__global__ void clamp_kernel(const float* x, float* y, int n, float lo, float hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fminf(fmaxf(x[i], lo), hi);
}

__global__ void gather_rows_kernel(const float* src, int cols, const int* idx, size_t n, float* dst) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t r = i / size_t(cols), c = i % size_t(cols);
    dst[i] = src[size_t(idx[r]) * cols + c];
}

int blocks(size_t n) { return int((n + 255) / 256); }

}  // namespace

void normalize(const float* x, const float* mean, const float* std, float* y, int rows, int cols,
               cudaStream_t stream) {
    const size_t n = size_t(rows) * cols;
    if (n == 0) return;
    normalize_kernel<<<blocks(n), 256, 0, stream>>>(x, mean, std, y, n, cols);
    KERNEL_CHECK();
}

void fill_rows(const float* row, float* dst, int dst_ld, int col, int rows, int cols, cudaStream_t stream) {
    const size_t n = size_t(rows) * cols;
    if (n == 0) return;
    fill_rows_kernel<<<blocks(n), 256, 0, stream>>>(row, dst, dst_ld, col, n, cols);
    KERNEL_CHECK();
}

void clamp(const float* x, float* y, int n, float lo, float hi, cudaStream_t stream) {
    if (n <= 0) return;
    clamp_kernel<<<blocks(size_t(n)), 256, 0, stream>>>(x, y, n, lo, hi);
    KERNEL_CHECK();
}

void gather_rows(const float* src, int cols, const int* idx, int n, float* dst, cudaStream_t stream) {
    const size_t total = size_t(n) * cols;
    if (total == 0) return;
    gather_rows_kernel<<<blocks(total), 256, 0, stream>>>(src, cols, idx, total, dst);
    KERNEL_CHECK();
}

}  // namespace vla
}  // namespace temper
