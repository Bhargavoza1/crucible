#pragma once
// Multi-head attention (Phase 13: ACT, the transformer policy), as
// torch.nn.MultiheadAttention(d, heads, batch_first=True) without masks or dropout:
//   Q = q_in Wq^T + bq,  K = k_in Wk^T + bk,  V = v_in Wv^T + bv          (d x d each)
//   per head h (the columns h dh .. (h + 1) dh, dh = d / heads):
//       P = softmax(Q_h K_h^T / sqrt(dh))   (over the keys),  O_h = P V_h
//   y = O Wo^T + bo
// Tokens are rows: sample b's token t is row b T + t of a [B T][d] matrix, so the four
// projections are Linear layers on B T rows. The core softmax(Q K^T) V is one kernel
// (one block per query, head and sample: Tk scores in shared memory), its backward two
// kernels (per query: dQ and dS; per key: dK and dV). No atomics: the same inputs give
// the same numbers run to run. The CPU answer key is in tests/gpu/temper/nn
// (test_attention_gpu.cu, double).
//
// Weights as torch: Wq, Wk, Wv are the three d x d blocks of in_proj_weight (3d x d,
// xavier uniform over the whole 3d x d matrix), biases 0; Wo: Linear's default
// (uniform +-1 / sqrt(d)), bo = 0. xavier() re-draws every weight matrix xavier uniform
// (DETR's Transformer._reset_parameters, which ACT's main transformer uses).
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "temper/nn/linear.h"
#include "temper/nn/tensor.h"

namespace temper {

namespace attn {
// O = softmax(Q K^T scale) V for every (b, h). Q, O: [B Tq][H dh]; K, V: [B Tk][H dh];
// P: [B][H][Tq][Tk] (kept for backward).
void core_forward(const float* Q, const float* K, const float* V, float* O, float* P, int B, int H, int Tq, int Tk,
                  int dh, float scale, cudaStream_t stream);
// The gradients of core_forward: dQ, dK, dV (layouts of Q, K, V; overwritten) from dO.
// dS: [B][H][Tq][Tk] scratch.
void core_backward(const float* Q, const float* K, const float* V, const float* P, const float* dO, float* dQ,
                   float* dK, float* dV, float* dS, int B, int H, int Tq, int Tk, int dh, float scale,
                   cudaStream_t stream);
}  // namespace attn

// Uniform in [-bound, bound] from 'seed' into W (host draw, then upload).
void fill_uniform(Tensor& W, float bound, uint64_t seed);

class MultiHeadAttention {
public:
    // Buffers for up to max_batch samples of up to max_tq queries and max_tk keys;
    // train = false: no gradient buffers (forward only; backward throws).
    MultiHeadAttention(int d, int heads, int max_batch, int max_tq, int max_tk, uint64_t seed, bool train = true);
    int dim() const { return d_; }
    int heads() const { return H_; }

    // q_in [B Tq][d], k_in and v_in [B Tk][d] (device; kept until backward). Returns y
    // [B Tq][d], valid until the next forward.
    const float* forward(const float* q_in, const float* k_in, const float* v_in, int B, int Tq, int Tk,
                         cudaStream_t stream);
    // dy [B Tq][d] -> the gradients of the three inputs (overwritten; any may be null)
    // and of the weights (overwritten), for the last forward.
    void backward(const float* dy, float* dq_in, float* dk_in, float* dv_in, cudaStream_t stream);
    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);
    void xavier(uint64_t seed);

    Linear q, k, v, o;

private:
    int d_, H_, dh_, max_b_, max_tq_, max_tk_;
    bool train_;
    int B_ = 0, Tq_ = 0, Tk_ = 0;
    Tensor Q_, K_, V_, O_, P_, y_, dO_, dQ_, dK_, dV_, dS_;
};

}  // namespace temper
