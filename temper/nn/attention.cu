#include "temper/nn/attention.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

#include "forge/util/cuda_check.h"

namespace temper {

namespace attn {

namespace {

constexpr unsigned kFull = 0xffffffffu;

__device__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}

// Every thread of the block gets the result (blockDim a multiple of 32, at most 1024).
// Fixed order: the same inputs give the same sum.
__device__ float block_max(float v, float* red) {
    v = warp_max(v);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < int(blockDim.x / 32); ++w) r = fmaxf(r, red[w]);
    __syncthreads();  // red is reused by the next reduction
    return r;
}

__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < int(blockDim.x / 32); ++w) r += red[w];
    __syncthreads();
    return r;
}

// One block per (query i, head h, sample b). Shared: q (dh), the Tk scores.
__global__ void forward_kernel(const float* Q, const float* K, const float* V, float* O, float* P, int H, int Tq,
                               int Tk, int dh, float scale) {
    const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * dh;
    extern __shared__ float sm[];
    float* q = sm;
    float* s = sm + dh;
    __shared__ float red[32];
    const float* qr = Q + (size_t(b) * Tq + i) * D + h * dh;
    for (int c = threadIdx.x; c < dh; c += blockDim.x) q[c] = qr[c];
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < Tk; j += blockDim.x) {
        const float* kr = K + (size_t(b) * Tk + j) * D + h * dh;
        float a = 0.0f;
        for (int c = 0; c < dh; ++c) a += q[c] * kr[c];
        a *= scale;
        s[j] = a;
        mx = fmaxf(mx, a);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < Tk; j += blockDim.x) {
        const float e = expf(s[j] - mx);
        s[j] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum, red);
    float* pr = P + ((size_t(b) * H + h) * Tq + i) * Tk;
    for (int j = threadIdx.x; j < Tk; j += blockDim.x) {
        s[j] *= inv;
        pr[j] = s[j];
    }
    __syncthreads();
    float* orow = O + (size_t(b) * Tq + i) * D + h * dh;
    for (int c = threadIdx.x; c < dh; c += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < Tk; ++j) a += s[j] * V[(size_t(b) * Tk + j) * D + h * dh + c];
        orow[c] = a;
    }
}

// Per (query i, head h, sample b): dP_j = dO_i . V_j, dS_j = P_j (dP_j - sum_k P_k dP_k),
// dQ_i = scale sum_j dS_j K_j. Shared: dO_i (dh), dS (Tk).
__global__ void backward_q_kernel(const float* K, const float* V, const float* P, const float* dO, float* dQ,
                                  float* dS, int H, int Tq, int Tk, int dh, float scale) {
    const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * dh;
    extern __shared__ float sm[];
    float* g = sm;
    float* ds = sm + dh;
    __shared__ float red[32];
    const float* gr = dO + (size_t(b) * Tq + i) * D + h * dh;
    for (int c = threadIdx.x; c < dh; c += blockDim.x) g[c] = gr[c];
    __syncthreads();
    const float* pr = P + ((size_t(b) * H + h) * Tq + i) * Tk;
    float t = 0.0f;
    for (int j = threadIdx.x; j < Tk; j += blockDim.x) {
        const float* vr = V + (size_t(b) * Tk + j) * D + h * dh;
        float a = 0.0f;
        for (int c = 0; c < dh; ++c) a += g[c] * vr[c];
        ds[j] = a;
        t += pr[j] * a;
    }
    t = block_sum(t, red);
    float* dsr = dS + ((size_t(b) * H + h) * Tq + i) * Tk;
    for (int j = threadIdx.x; j < Tk; j += blockDim.x) {
        ds[j] = pr[j] * (ds[j] - t);
        dsr[j] = ds[j];
    }
    __syncthreads();
    float* dq = dQ + (size_t(b) * Tq + i) * D + h * dh;
    for (int c = threadIdx.x; c < dh; c += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < Tk; ++j) a += ds[j] * K[(size_t(b) * Tk + j) * D + h * dh + c];
        dq[c] = scale * a;
    }
}

// Per (key j, head h, sample b): dK_j = scale sum_i dS_ij Q_i, dV_j = sum_i P_ij dO_i.
__global__ void backward_kv_kernel(const float* Q, const float* P, const float* dO, const float* dS, float* dK,
                                   float* dV, int H, int Tq, int Tk, int dh, float scale) {
    const int j = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * dh;
    const float* pc = P + (size_t(b) * H + h) * Tq * Tk + j;  // P[b][h][i][j] = pc[i Tk]
    const float* sc = dS + (size_t(b) * H + h) * Tq * Tk + j;
    for (int c = threadIdx.x; c < dh; c += blockDim.x) {
        float k = 0.0f, v = 0.0f;
        for (int i = 0; i < Tq; ++i) {
            const size_t row = (size_t(b) * Tq + i) * D + h * dh + c;
            k += sc[size_t(i) * Tk] * Q[row];
            v += pc[size_t(i) * Tk] * dO[row];
        }
        dK[(size_t(b) * Tk + j) * D + h * dh + c] = scale * k;
        dV[(size_t(b) * Tk + j) * D + h * dh + c] = v;
    }
}

constexpr int kThreads = 128;

void check(int B, int H, int Tq, int Tk, int dh) {
    if (B <= 0 || H <= 0 || Tq <= 0 || Tk <= 0 || dh <= 0) throw std::runtime_error("attention: bad sizes");
    if (B > 65535 || H > 65535) throw std::runtime_error("attention: batch or heads > 65535");
    const size_t smem = size_t(dh + Tk) * sizeof(float);
    if (smem > 48 * 1024) throw std::runtime_error("attention: " + std::to_string(Tk) + " keys do not fit in shared memory");
}

}  // namespace

void core_forward(const float* Q, const float* K, const float* V, float* O, float* P, int B, int H, int Tq, int Tk,
                  int dh, float scale, cudaStream_t stream) {
    check(B, H, Tq, Tk, dh);
    const dim3 grid{unsigned(Tq), unsigned(H), unsigned(B)};
    forward_kernel<<<grid, kThreads, size_t(dh + Tk) * sizeof(float), stream>>>(Q, K, V, O, P, H, Tq, Tk, dh, scale);
    KERNEL_CHECK();
}

void core_backward(const float* Q, const float* K, const float* V, const float* P, const float* dO, float* dQ,
                   float* dK, float* dV, float* dS, int B, int H, int Tq, int Tk, int dh, float scale,
                   cudaStream_t stream) {
    check(B, H, Tq, Tk, dh);
    const dim3 gq{unsigned(Tq), unsigned(H), unsigned(B)};
    backward_q_kernel<<<gq, kThreads, size_t(dh + Tk) * sizeof(float), stream>>>(K, V, P, dO, dQ, dS, H, Tq, Tk, dh,
                                                                                 scale);
    KERNEL_CHECK();
    const dim3 gk{unsigned(Tk), unsigned(H), unsigned(B)};
    const int t = dh <= 32 ? 32 : (dh <= 64 ? 64 : 128);
    backward_kv_kernel<<<gk, t, 0, stream>>>(Q, P, dO, dS, dK, dV, H, Tq, Tk, dh, scale);
    KERNEL_CHECK();
}

}  // namespace attn

void fill_uniform(Tensor& W, float bound, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-bound, bound);
    std::vector<float> h(W.size());
    for (auto& x : h) x = u(rng);
    W.upload(h);
}

MultiHeadAttention::MultiHeadAttention(int d, int heads, int max_batch, int max_tq, int max_tk, uint64_t seed,
                                       bool train)
    : q(d, d, seed), k(d, d, seed + 1), v(d, d, seed + 2), o(d, d, seed + 3), d_(d), H_(heads),
      dh_(heads > 0 ? d / heads : 0), max_b_(max_batch), max_tq_(max_tq), max_tk_(max_tk), train_(train) {
    if (heads <= 0 || d % heads != 0) throw std::runtime_error("MultiHeadAttention: d must be a multiple of heads");
    if (max_batch <= 0 || max_tq <= 0 || max_tk <= 0) throw std::runtime_error("MultiHeadAttention: bad sizes");
    // torch: in_proj_weight (3d x d) xavier uniform, in_proj_bias 0, out_proj.bias 0
    const float in_bound = std::sqrt(6.0f / float(d + 3 * d));
    fill_uniform(q.W, in_bound, seed + 11);
    fill_uniform(k.W, in_bound, seed + 12);
    fill_uniform(v.W, in_bound, seed + 13);
    q.b.zero();
    k.b.zero();
    v.b.zero();
    o.b.zero();
    const int rq = max_batch * max_tq, rk = max_batch * max_tk;
    Q_.resize(rq, d);
    O_.resize(rq, d);
    y_.resize(rq, d);
    K_.resize(rk, d);
    V_.resize(rk, d);
    P_.resize(max_batch * heads * max_tq, max_tk);
    if (train) {
        dO_.resize(rq, d);
        dQ_.resize(rq, d);
        dK_.resize(rk, d);
        dV_.resize(rk, d);
        dS_.resize(max_batch * heads * max_tq, max_tk);
    }
    CUDA_CHECK(cudaDeviceSynchronize());  // the zero() calls above ran on the default stream
}

void MultiHeadAttention::xavier(uint64_t seed) {
    const float in_bound = std::sqrt(6.0f / float(4 * d_)), out_bound = std::sqrt(6.0f / float(2 * d_));
    fill_uniform(q.W, in_bound, seed + 1);
    fill_uniform(k.W, in_bound, seed + 2);
    fill_uniform(v.W, in_bound, seed + 3);
    fill_uniform(o.W, out_bound, seed + 4);
}

const float* MultiHeadAttention::forward(const float* q_in, const float* k_in, const float* v_in, int B, int Tq,
                                         int Tk, cudaStream_t stream) {
    if (B > max_b_ || Tq > max_tq_ || Tk > max_tk_)
        throw std::runtime_error("MultiHeadAttention: batch " + std::to_string(B) + ", " + std::to_string(Tq) +
                                 " queries, " + std::to_string(Tk) + " keys: more than allocated");
    B_ = B, Tq_ = Tq, Tk_ = Tk;
    q.forward(q_in, Q_.data(), B * Tq, stream);
    k.forward(k_in, K_.data(), B * Tk, stream);
    v.forward(v_in, V_.data(), B * Tk, stream);
    attn::core_forward(Q_.data(), K_.data(), V_.data(), O_.data(), P_.data(), B, H_, Tq, Tk, dh_,
                       1.0f / std::sqrt(float(dh_)), stream);
    o.forward(O_.data(), y_.data(), B * Tq, stream);
    return y_.data();
}

void MultiHeadAttention::backward(const float* dy, float* dq_in, float* dk_in, float* dv_in, cudaStream_t stream) {
    if (!train_) throw std::runtime_error("MultiHeadAttention: built forward only (train = false)");
    if (B_ == 0) throw std::runtime_error("MultiHeadAttention: backward before forward");
    o.backward(dy, dO_.data(), B_ * Tq_, stream);
    attn::core_backward(Q_.data(), K_.data(), V_.data(), P_.data(), dO_.data(), dQ_.data(), dK_.data(), dV_.data(),
                        dS_.data(), B_, H_, Tq_, Tk_, dh_, 1.0f / std::sqrt(float(dh_)), stream);
    q.backward(dQ_.data(), dq_in, B_ * Tq_, stream);
    k.backward(dK_.data(), dk_in, B_ * Tk_, stream);
    v.backward(dV_.data(), dv_in, B_ * Tk_, stream);
}

void MultiHeadAttention::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    q.params(p, g);
    k.params(p, g);
    v.params(p, g);
    o.params(p, g);
}

}  // namespace temper
