#pragma once
// GPU helpers for the VLA (Phase 12). Asynchronous on 'stream'.
#include <cuda_runtime.h>

namespace temper {
namespace vla {

// y[r][c] = (x[r][c] - mean[c]) / std[c]   (rows x cols)
void normalize(const float* x, const float* mean, const float* std, float* y, int rows, int cols,
               cudaStream_t stream);
// dst[r][col + c] = row[c]  (one row into a block of columns of every row: rows x cols)
void fill_rows(const float* row, float* dst, int dst_ld, int col, int rows, int cols, cudaStream_t stream);
// y[i] = clamp(x[i], lo, hi), i < n
void clamp(const float* x, float* y, int n, float lo, float hi, cudaStream_t stream);
// dst[r][c] = src[idx[r]][c]  (n rows of 'cols' numbers; idx device)
void gather_rows(const float* src, int cols, const int* idx, int n, float* dst, cudaStream_t stream);

}  // namespace vla
}  // namespace temper
