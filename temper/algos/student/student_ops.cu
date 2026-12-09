#include "temper/algos/student/student_ops.h"

#include "forge/util/cuda_check.h"

namespace temper {
namespace student {

namespace {

__global__ void masked_mse_kernel(const float* pred, const float* target, const float* mask, const float* count,
                                  int rows, int cols, float* dy, float* loss_sum) {
    __shared__ float part[256];
    const float n = mask ? fmaxf(*count, 1.0f) : float(rows);
    const float inv = 1.0f / (n * float(cols));
    float s = 0.0f;
    for (int i = threadIdx.x; i < rows * cols; i += blockDim.x) {
        const float m = mask ? mask[i / cols] : 1.0f;
        const float e = pred[i] - target[i];
        dy[i] = 2.0f * m * e * inv;
        s += m * e * e;
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0 && loss_sum) *loss_sum += part[0] * inv;
}

__global__ void camera_kernel(const uint8_t* in, int batch, size_t frame_bytes, size_t cam_offset, int H, int W,
                              const int* shifts, int cam, int cams, int pad, float* out) {
    const size_t total = size_t(batch) * 3 * H * W;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    // i walks out: [n][ch][y][x]
    const int x = int(i % W);
    const int y = int((i / W) % H);
    const int ch = int((i / (size_t(W) * H)) % 3);
    const int n = int(i / (size_t(W) * H * 3));
    int sy = y, sx = x;
    if (shifts) {
        const int* s = shifts + (size_t(n) * cams + cam) * 2;
        sx = min(max(x + s[0] - pad, 0), W - 1);
        sy = min(max(y + s[1] - pad, 0), H - 1);
    }
    out[i] = float(in[size_t(n) * frame_bytes + cam_offset + (size_t(sy) * W + sx) * 3 + ch]) * (1.0f / 255.0f);
}

__global__ void add_scaled_kernel(float* dst, const float* src, int n, float w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += w * src[i];
}

}  // namespace

void camera_to_input(const uint8_t* in, int batch, size_t frame_bytes, size_t cam_offset, int H, int W, const int* shifts,
                     int cam, int cams, int pad, float* out, cudaStream_t stream) {
    const size_t total = size_t(batch) * 3 * H * W;
    if (total == 0) return;
    camera_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, batch, frame_bytes, cam_offset, H, W, shifts, cam,
                                                                    cams, pad, out);
    KERNEL_CHECK();
}

void add_scaled(float* dst, const float* src, int n, float w, cudaStream_t stream) {
    if (n <= 0) return;
    add_scaled_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n, w);
    KERNEL_CHECK();
}

void masked_mse(const float* pred, const float* target, const float* mask, const float* count, int rows, int cols,
                float* dy, float* loss_sum, cudaStream_t stream) {
    masked_mse_kernel<<<1, 256, 0, stream>>>(pred, target, mask, count, rows, cols, dy, loss_sum);
    KERNEL_CHECK();
}

}  // namespace student
}  // namespace temper
