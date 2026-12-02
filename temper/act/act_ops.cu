#include "temper/act/act_ops.h"

#include "forge/util/cuda_check.h"

namespace temper {
namespace act {

namespace {

constexpr int kThreads = 256;
int blocks(size_t n) { return int((n + kThreads - 1) / kThreads); }

// i over tok [B][cams hw][C]
__global__ void maps_to_tokens_kernel(const float* feat, float* tok, int B, int cams, int C, int hw) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(B) * cams * hw * C;
    if (i >= total) return;
    const int c = int(i % C);
    const size_t t = i / C;  // token index over B (cams hw)
    const int j = int(t % (size_t(cams) * hw));
    const int b = int(t / (size_t(cams) * hw));
    const int cam = j / hw, p = j % hw;
    tok[i] = feat[((size_t(cam) * B + b) * C + c) * hw + p];
}

__global__ void maps_from_tokens_kernel(const float* tok, float* feat, int B, int cams, int C, int hw) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(B) * cams * hw * C;
    if (i >= total) return;
    const int p = int(i % hw);
    const int c = int((i / hw) % C);
    const size_t row = i / (size_t(hw) * C);  // cam B + b
    const int b = int(row % B), cam = int(row / B);
    feat[i] = tok[((size_t(b) * cams + cam) * hw + p) * C + c];
}

__global__ void copy_tokens_kernel(const float* src, int src_T, int src_off, float* dst, int dst_T, int dst_off,
                                   int count, int B, int d) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(B) * count * d;
    if (i >= total) return;
    const int c = int(i % d);
    const int j = int((i / d) % count);
    const int b = int(i / (size_t(d) * count));
    dst[(size_t(b) * dst_T + dst_off + j) * d + c] = src[(size_t(b) * src_T + src_off + j) * d + c];
}

__global__ void fill_token_kernel(const float* row, float* dst, int T, int slot, int B, int d) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(B) * d) return;
    const int c = int(i % d), b = int(i / d);
    dst[(size_t(b) * T + slot) * d + c] = row[c];
}

__global__ void build_positions_kernel(const float* extra, const float* sine, const float* cam, float* pos, int cams,
                                       int hw, int d) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(2 + cams * hw) * d;
    if (i >= total) return;
    const int c = int(i % d), r = int(i / d);
    if (r < 2) {
        pos[i] = extra[size_t(r) * d + c];
    } else {
        const int j = r - 2, k = j / hw, p = j % hw;
        pos[i] = sine[size_t(p) * d + c] + cam[size_t(k) * d + c];
    }
}

__global__ void position_grads_kernel(const float* dpos, float* d_extra, float* d_cam, int cams, int hw, int d) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n_extra = size_t(2) * d, total = n_extra + size_t(cams) * d;
    if (i >= total) return;
    if (i < n_extra) {
        d_extra[i] = dpos[i];
        return;
    }
    const size_t k = i - n_extra;
    const int c = int(k % d), cm = int(k / d);
    float s = 0.0f;
    for (int p = 0; p < hw; ++p) s += dpos[(size_t(2) + size_t(cm) * hw + p) * d + c];
    d_cam[k] = s;
}

// One block: z for every (b, l), the KL summed in a fixed order.
__global__ void latent_sample_kernel(const float* ml, const float* eps, float* z, float* kl_sum, int B, int L) {
    __shared__ float red[kThreads];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < B * L; i += blockDim.x) {
        const int b = i / L, l = i % L;
        const float mu = ml[size_t(b) * 2 * L + l], lv = ml[size_t(b) * 2 * L + L + l];
        z[i] = mu + expf(0.5f * lv) * eps[i];
        acc += 1.0f + lv - mu * mu - expf(lv);
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if (int(threadIdx.x) < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0 && kl_sum) kl_sum[0] += -0.5f * red[0] / float(B);
}

__global__ void latent_backward_kernel(const float* ml, const float* eps, const float* dz, float w, float* dml, int B,
                                       int L) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(B) * L) return;
    const int b = int(i / L), l = int(i % L);
    const float mu = ml[size_t(b) * 2 * L + l], lv = ml[size_t(b) * 2 * L + L + l];
    const float g = dz ? dz[i] : 0.0f, e = eps ? eps[i] : 0.0f;
    dml[size_t(b) * 2 * L + l] = g + w * mu / float(B);
    dml[size_t(b) * 2 * L + L + l] = g * e * 0.5f * expf(0.5f * lv) + w * 0.5f * (expf(lv) - 1.0f) / float(B);
}

__global__ void l1_kernel(const float* pred, const float* target, int n, float* dpred, float* loss_sum) {
    __shared__ float red[kThreads];
    float acc = 0.0f;
    const float inv = 1.0f / float(n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = pred[i] - target[i];
        dpred[i] = e > 0.0f ? inv : (e < 0.0f ? -inv : 0.0f);
        acc += fabsf(e);
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if (int(threadIdx.x) < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0 && loss_sum) loss_sum[0] += red[0] * inv;
}

}  // namespace

void maps_to_tokens(const float* feat, float* tok, int B, int cams, int C, int hw, cudaStream_t stream) {
    const size_t n = size_t(B) * cams * hw * C;
    if (!n) return;
    maps_to_tokens_kernel<<<blocks(n), kThreads, 0, stream>>>(feat, tok, B, cams, C, hw);
    KERNEL_CHECK();
}

void maps_from_tokens(const float* tok, float* feat, int B, int cams, int C, int hw, cudaStream_t stream) {
    const size_t n = size_t(B) * cams * hw * C;
    if (!n) return;
    maps_from_tokens_kernel<<<blocks(n), kThreads, 0, stream>>>(tok, feat, B, cams, C, hw);
    KERNEL_CHECK();
}

void copy_tokens(const float* src, int src_T, int src_off, float* dst, int dst_T, int dst_off, int count, int B,
                 int d, cudaStream_t stream) {
    const size_t n = size_t(B) * count * d;
    if (!n) return;
    copy_tokens_kernel<<<blocks(n), kThreads, 0, stream>>>(src, src_T, src_off, dst, dst_T, dst_off, count, B, d);
    KERNEL_CHECK();
}

void fill_token(const float* row, float* dst, int T, int slot, int B, int d, cudaStream_t stream) {
    const size_t n = size_t(B) * d;
    if (!n) return;
    fill_token_kernel<<<blocks(n), kThreads, 0, stream>>>(row, dst, T, slot, B, d);
    KERNEL_CHECK();
}

void build_positions(const float* extra, const float* sine, const float* cam, float* pos, int cams, int hw, int d,
                     cudaStream_t stream) {
    const size_t n = size_t(2 + cams * hw) * d;
    build_positions_kernel<<<blocks(n), kThreads, 0, stream>>>(extra, sine, cam, pos, cams, hw, d);
    KERNEL_CHECK();
}

void position_grads(const float* dpos, float* d_extra, float* d_cam, int cams, int hw, int d, cudaStream_t stream) {
    const size_t n = size_t(2 + cams) * d;
    position_grads_kernel<<<blocks(n), kThreads, 0, stream>>>(dpos, d_extra, d_cam, cams, hw, d);
    KERNEL_CHECK();
}

void latent_sample(const float* ml, const float* eps, float* z, float* kl_sum, int B, int L, cudaStream_t stream) {
    latent_sample_kernel<<<1, kThreads, 0, stream>>>(ml, eps, z, kl_sum, B, L);
    KERNEL_CHECK();
}

void latent_backward(const float* ml, const float* eps, const float* dz, float kl_weight, float* dml, int B, int L,
                     cudaStream_t stream) {
    const size_t n = size_t(B) * L;
    if (!n) return;
    latent_backward_kernel<<<blocks(n), kThreads, 0, stream>>>(ml, eps, dz, kl_weight, dml, B, L);
    KERNEL_CHECK();
}

void l1_loss(const float* pred, const float* target, int n, float* dpred, float* loss_sum, cudaStream_t stream) {
    if (n <= 0) return;
    l1_kernel<<<1, kThreads, 0, stream>>>(pred, target, n, dpred, loss_sum);
    KERNEL_CHECK();
}

}  // namespace act
}  // namespace temper
