#pragma once
// GPU helpers for ACT (Phase 13). Asynchronous on 'stream', deterministic.
#include <cuda_runtime.h>

namespace temper {
namespace act {

// Backbone maps to tokens: feat [cams B][C][hw] (row cam B + b: the camera-major order
// of bc::images_to_input) -> tok [B][cams hw][C] (sample b's tokens: camera 0's hw
// pixels, then camera 1's, ...). maps_from_tokens is the inverse (the gradient).
void maps_to_tokens(const float* feat, float* tok, int B, int cams, int C, int hw, cudaStream_t stream);
void maps_from_tokens(const float* tok, float* feat, int B, int cams, int C, int hw, cudaStream_t stream);

// dst[b][dst_off + j][:] = src[b][src_off + j][:]  for b < B, j < count (d numbers a token;
// src has src_T tokens a sample, dst dst_T)
void copy_tokens(const float* src, int src_T, int src_off, float* dst, int dst_T, int dst_off, int count, int B,
                 int d, cudaStream_t stream);
// dst[b][slot][:] = row[:]  for b < B
void fill_token(const float* row, float* dst, int T, int slot, int B, int d, cudaStream_t stream);

// The encoder's positions [2 + cams hw][d]: rows 0, 1 = extra (the latent's and the
// state's, learned); row 2 + c hw + p = sine[p] + cam[c] (DETR's fixed sine of pixel p,
// plus a learned per-camera row).
void build_positions(const float* extra, const float* sine, const float* cam, float* pos, int cams, int hw, int d,
                     cudaStream_t stream);
// Their gradients from dpos [2 + cams hw][d] (already summed over the batch):
// d_extra = rows 0, 1; d_cam[c] = sum over p of row 2 + c hw + p.
void position_grads(const float* dpos, float* d_extra, float* d_cam, int cams, int hw, int d, cudaStream_t stream);

// The CVAE's latent: ml [B][2L] = (mu | logvar), eps [B][L] standard normal:
//   z = mu + exp(logvar / 2) eps
//   kl_sum[0] += KL = mean over b of -1/2 sum_l (1 + logvar - mu^2 - exp(logvar))
// (ACT's kl_divergence: summed over the latent, averaged over the batch). kl_sum may be null.
void latent_sample(const float* ml, const float* eps, float* z, float* kl_sum, int B, int L, cudaStream_t stream);
// dml from dz (through z) plus kl_weight dKL:
//   dmu     = dz + w mu / B
//   dlogvar = dz eps exp(logvar / 2) / 2 + w (exp(logvar) - 1) / (2 B)
void latent_backward(const float* ml, const float* eps, const float* dz, float kl_weight, float* dml, int B, int L,
                     cudaStream_t stream);

// L1 loss over n numbers (F.l1_loss, mean): dpred = sign(pred - target) / n,
// loss_sum[0] += sum |pred - target| / n (one block: deterministic; null: skipped).
void l1_loss(const float* pred, const float* target, int n, float* dpred, float* loss_sum, cudaStream_t stream);

}  // namespace act
}  // namespace temper
