#pragma once
// GPU helpers for training the student (Phase 10). Asynchronous on 'stream'.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace temper {
namespace student {

// Mean squared error over the rows with mask[row] = 1 (mask null: all rows):
//   dy = 2 mask (pred - target) / (n cols),  n = number of masked rows (read from
//   'count', device: one float, the caller's sum of the mask)
//   loss_sum (device, one float) += sum mask (pred - target)^2 / (n cols)
// Deterministic (one block, fixed order). loss_sum may be null.
void masked_mse(const float* pred, const float* target, const float* mask, const float* count, int rows, int cols,
                float* dy, float* loss_sum, cudaStream_t stream);

// dst[i] += w * src[i], i < n.
void add_scaled(float* dst, const float* src, int n, float w, cudaStream_t stream);

// One camera's images of 'batch' frames to the encoder's input (p15p: cameras of different
// sizes): in = frame 0's bytes, each frame frame_bytes long; this camera's uint8 H x W x 3
// image at byte cam_offset of each frame -> out float [batch][3][H][W] in 0..1. shifts:
// [batch][cams][2] (x, y pixels, 0 .. 2 pad; this camera's at index cam) or null: the image
// moved by shift - pad, edges repeated (as bc::images_to_input).
void camera_to_input(const uint8_t* in, int batch, size_t frame_bytes, size_t cam_offset, int H, int W, const int* shifts,
                     int cam, int cams, int pad, float* out, cudaStream_t stream);

}  // namespace student
}  // namespace temper
