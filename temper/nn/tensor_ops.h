#pragma once
// Elementwise helpers for networks that are not a plain chain of layers (Phase 13: the
// transformer and ResNet of ACT). All asynchronous on 'stream', deterministic.
#include <cuda_runtime.h>

namespace temper {
namespace ops {

// out[i] = a[i] + b[i]  (out may be a or b)
void add(const float* a, const float* b, float* out, size_t n, cudaStream_t stream);
// dst[i] += src[i]
void add_to(float* dst, const float* src, size_t n, cudaStream_t stream);
// out[b][i] = x[b][i] + row[i], b < rows, i < n  (one row added to every row)
void add_row(const float* x, const float* row, float* out, int rows, size_t n, cudaStream_t stream);
// out[i] = sum over b < rows of x[b][i]  (fixed order)
void sum_rows(const float* x, float* out, int rows, size_t n, cudaStream_t stream);
// out = max(0, a + b) (ResNet's residual join)
void add_relu(const float* a, const float* b, float* out, size_t n, cudaStream_t stream);
// d = dy where out > 0, else 0 (the gradient of add_relu for both inputs)
void relu_grad(const float* out, const float* dy, float* d, size_t n, cudaStream_t stream);
// x[i] = v
void fill(float* x, float v, size_t n, cudaStream_t stream);

}  // namespace ops
}  // namespace temper
