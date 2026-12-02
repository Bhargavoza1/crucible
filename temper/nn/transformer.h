#pragma once
// DETR's transformer layers (Phase 13: ACT), post-norm (normalize_before = False, ACT's
// setting), ReLU feed-forward, no dropout. Positions are added to the queries and keys
// of every attention (not the values), as DETR:
//
//   EncoderLayer(x, pos):    a = SelfAttn(q = k = x + pos, v = x)
//                            x1 = LN1(x + a)
//                            y  = LN2(x1 + W2 relu(W1 x1 + b1) + b2)
//   DecoderLayer(t, qpos, mem, mpos):
//                            a  = SelfAttn(q = k = t + qpos, v = t);           t1 = LN1(t + a)
//                            c  = CrossAttn(q = t1 + qpos, k = mem + mpos, v = mem); t2 = LN2(t1 + c)
//                            y  = LN3(t2 + FFN(t2))
//
// Rows: sample b's token i is row b T + i. pos / qpos / mpos: one row per token, the same
// for every sample ([T][d]). backward() returns the input gradient (an internal buffer,
// valid until the next backward) and ADDS the gradients of the position inputs (and, for
// the decoder, of mem) to the given [B T][d] accumulators (null: not needed). Weight
// gradients are overwritten, as every Layer's. train = false: no gradient buffers (forward
// only, as for running a trained policy on many envs at once).
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "temper/nn/activations.h"
#include "temper/nn/attention.h"
#include "temper/nn/layernorm.h"
#include "temper/nn/linear.h"
#include "temper/nn/tensor.h"

namespace temper {

class EncoderLayer {
public:
    EncoderLayer(int d, int heads, int ff, int max_batch, int max_t, uint64_t seed, bool train = true);
    // x [B T][d] (kept until backward), pos [T][d]. Returns y [B T][d].
    const float* forward(const float* x, const float* pos, int B, int T, cudaStream_t stream);
    // dy -> dx (returned); dpos_acc [B T][d] += d(x + pos) through the query and key
    // projections (null: skipped).
    const float* backward(const float* dy, float* dpos_acc, cudaStream_t stream);
    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);
    void xavier(uint64_t seed);  // DETR's _reset_parameters

    MultiHeadAttention attn;
    Linear l1, l2;
    LayerNorm n1, n2;

private:
    int d_, ff_, rows_ = 0;
    Relu relu_;
    // x + pos, x + a, LN1, W1 x1 + b1, relu, FFN out, x1 + f, out
    Tensor xp_, r1_, x1_, h_, hr_, f_, r2_, y_;
    Tensor g1_, g2_, ghr_, gh_, gq_, gk_, gv_, dx_;
};

class DecoderLayer {
public:
    DecoderLayer(int d, int heads, int ff, int max_batch, int max_tq, int max_tk, uint64_t seed, bool train = true);
    // t [B Tq][d], qpos [Tq][d], mem [B Tk][d], mpos [Tk][d]. Returns [B Tq][d].
    const float* forward(const float* t, const float* qpos, const float* mem, const float* mpos, int B, int Tq,
                         int Tk, cudaStream_t stream);
    // dy -> dt (returned; null when need_dt is false: the first layer's input is a
    // constant); dqpos_acc [B Tq][d] +=, dmem_acc [B Tk][d] +=, dmpos_acc [B Tk][d] +=
    // (each null: skipped).
    const float* backward(const float* dy, bool need_dt, float* dqpos_acc, float* dmem_acc, float* dmpos_acc,
                          cudaStream_t stream);
    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);
    void xavier(uint64_t seed);

    MultiHeadAttention self_attn, cross_attn;
    Linear l1, l2;
    LayerNorm n1, n2, n3;

private:
    int d_, ff_, rq_ = 0, rk_ = 0;
    Relu relu_;
    Tensor tp_, r1_, t1_, t1p_, mp_, r2_, t2_, h_, hr_, f_, r3_, y_;
    Tensor ga_, gb_, gc_, g3_, ghr_, gh_, gq_, gk_, gv_, gmk_, gmv_, dt_;
};

}  // namespace temper
