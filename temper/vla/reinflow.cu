#include "temper/vla/reinflow.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "forge/util/cuda_check.h"
#include "temper/algos/bc/bc_ops.h"
#include "temper/algos/student/student_ops.h"
#include "temper/nn/activations.h"
#include "temper/nn/linear.h"

namespace temper {

namespace {

constexpr float kHalfLog2Pi = 0.91893853320467274f;

// Row b of the chain at step k: x = x_k, xn = x_{k+1} (both inside xs, ld = (K + 1) X),
// v, n (ld X): the velocity and the noise net's raw output at x_k.
struct StepArgs {
    int B, X, K;
    float smin, smax;
};

__device__ inline float sigma_of(float n, float smin, float smax) {
    return smin + (smax - smin) / (1.0f + expf(-n));
}

// x_{k+1} = x_k + v / K + sigma eps; logp += log N(x_{k+1}; mu, sigma^2); sigma_sum += sigma
__global__ void chain_kernel(StepArgs a, const float* x, float* xn, int ld, const float* v, const float* n,
                             const float* eps, int eps_ld, float* logp, float* sigma_sum) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= a.B) return;
    float lp = 0.0f, ss = 0.0f;
    for (int d = 0; d < a.X; ++d) {
        const float s = sigma_of(n[size_t(b) * a.X + d], a.smin, a.smax);
        const float z = eps[size_t(b) * eps_ld + d];
        xn[size_t(b) * ld + d] = x[size_t(b) * ld + d] + v[size_t(b) * a.X + d] / float(a.K) + s * z;
        lp += -0.5f * z * z - logf(s) - kHalfLog2Pi;
        ss += s;
    }
    logp[b] += lp;
    atomicAdd(sigma_sum, ss);
}

__global__ void logp_kernel(StepArgs a, const float* x, const float* xn, int ld, const float* v, const float* n,
                            float* logp) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= a.B) return;
    float lp = 0.0f;
    for (int d = 0; d < a.X; ++d) {
        const float s = sigma_of(n[size_t(b) * a.X + d], a.smin, a.smax);
        const float mu = x[size_t(b) * ld + d] + v[size_t(b) * a.X + d] / float(a.K);
        const float z = (xn[size_t(b) * ld + d] - mu) / s;
        lp += -0.5f * z * z - logf(s) - kHalfLog2Pi;
    }
    logp[b] += lp;
}

// dv = coef z / (sigma K),  dn = coef (z^2 - 1) / sigma * (smax - smin) s (1 - s)
__global__ void grad_kernel(StepArgs a, const float* x, const float* xn, int ld, const float* v, const float* n,
                            const float* coef, float* dv, float* dn) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(a.B) * a.X) return;
    const size_t b = i / size_t(a.X), d = i % size_t(a.X);
    const float sg = 1.0f / (1.0f + expf(-n[i]));
    const float s = a.smin + (a.smax - a.smin) * sg;
    const float mu = x[b * ld + d] + v[i] / float(a.K);
    const float z = (xn[b * ld + d] - mu) / s;
    const float c = coef[b];
    dv[i] = c * z / (s * float(a.K));
    dn[i] = c * (z * z - 1.0f) / s * (a.smax - a.smin) * sg * (1.0f - sg);
}

__global__ void divide_kernel(const float* x, float* y, float d) { y[0] = x[0] / d; }

int blocks(size_t n) { return int((n + 255) / 256); }

}  // namespace

ReinFlow::ReinFlow(VlaPolicy& vla, int max_batch, const ReinFlowOptions& o, uint64_t seed)
    : vla_(vla), opt_(o), X_(vla.config().xdim()), max_batch_(max_batch) {
    if (o.steps < 1 || !(o.sigma_min > 0.0f) || !(o.sigma_max > o.sigma_min) || !(o.sigma_init > o.sigma_min) ||
        !(o.sigma_init < o.sigma_max) || o.hidden < 1)
        throw std::runtime_error("ReinFlow: bad options (need 0 < sigma_min < sigma_init < sigma_max, steps >= 1)");
    if (max_batch > vla.max_batch()) throw std::runtime_error("ReinFlow: max_batch > the VLA's max_batch");
    const int in = vla.vel_in_dim();
    noise_.add(std::make_unique<Linear>(in, o.hidden, seed * 1000 + 1));
    noise_.add(std::make_unique<Relu>(o.hidden));
    noise_.add(std::make_unique<Linear>(o.hidden, o.hidden, seed * 1000 + 2));
    noise_.add(std::make_unique<Relu>(o.hidden));
    auto last = std::make_unique<Linear>(o.hidden, X_, seed * 1000 + 3);
    {  // small weights, bias at sigma_init: sigma starts near sigma_init everywhere
        std::vector<float> w = last->W.download();
        for (auto& u : w) u *= 0.01f;
        last->W.upload(w);
        const double p = double(o.sigma_init - o.sigma_min) / double(o.sigma_max - o.sigma_min);
        last->b.upload(std::vector<float>(size_t(X_), float(std::log(p / (1.0 - p)))));
    }
    noise_.add(std::move(last));
    noise_.allocate(max_batch);
    vla_.velocity_net().params(vel_p_, vel_g_);
    noise_.params(noise_p_, noise_g_);
    for (Tensor* t : vel_p_) acc_.emplace_back(t->rows, t->cols);
    for (Tensor* t : noise_p_) acc_.emplace_back(t->rows, t->cols);
    xk_.resize(max_batch, X_);
    dv_.resize(max_batch, X_);
    ds_.resize(max_batch, X_);
    sigma_sum_.resize(1);
    sigma_mean_.resize(1);
}

const float* ReinFlow::step(const float* cond, const float* xs, int k, int B, cudaStream_t stream) {
    const int K = opt_.steps;
    bc::copy_columns(xs, (K + 1) * X_, k * X_, xk_.data(), X_, 0, B, X_, stream);
    v_ = vla_.velocity(xk_.data(), cond, k, K, B, stream);
    n_ = noise_.forward(vla_.velocity_input(), B, stream);
    return v_;
}

void ReinFlow::sample(const float* cond, const float* x0, const float* eps, int B, float* xs, float* logp,
                      cudaStream_t stream) {
    if (B > max_batch_) throw std::runtime_error("ReinFlow: batch > max_batch");
    const int K = opt_.steps, ld = (K + 1) * X_;
    bc::copy_columns(x0, X_, 0, xs, ld, 0, B, X_, stream);
    CUDA_CHECK(cudaMemsetAsync(logp, 0, size_t(B) * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(sigma_sum_.data(), 0, sizeof(float), stream));
    const StepArgs a{B, X_, K, opt_.sigma_min, opt_.sigma_max};
    for (int k = 0; k < K; ++k) {
        step(cond, xs, k, B, stream);
        chain_kernel<<<blocks(size_t(B)), 256, 0, stream>>>(a, xs + k * X_, xs + (k + 1) * X_, ld, v_, n_, eps + k * X_,
                                                             K * X_, logp, sigma_sum_.data());
        KERNEL_CHECK();
    }
    divide_kernel<<<1, 1, 0, stream>>>(sigma_sum_.data(), sigma_mean_.data(), float(size_t(B) * K * X_));
    KERNEL_CHECK();
}

void ReinFlow::log_prob(const float* cond, const float* xs, int B, float* logp, cudaStream_t stream) {
    if (B > max_batch_) throw std::runtime_error("ReinFlow: batch > max_batch");
    const int K = opt_.steps, ld = (K + 1) * X_;
    CUDA_CHECK(cudaMemsetAsync(logp, 0, size_t(B) * sizeof(float), stream));
    const StepArgs a{B, X_, K, opt_.sigma_min, opt_.sigma_max};
    for (int k = 0; k < K; ++k) {
        step(cond, xs, k, B, stream);
        logp_kernel<<<blocks(size_t(B)), 256, 0, stream>>>(a, xs + k * X_, xs + (k + 1) * X_, ld, v_, n_, logp);
        KERNEL_CHECK();
    }
}

void ReinFlow::backward(const float* cond, const float* xs, const float* coef, int B, cudaStream_t stream) {
    if (B > max_batch_) throw std::runtime_error("ReinFlow: batch > max_batch");
    const int K = opt_.steps, ld = (K + 1) * X_;
    for (auto& t : acc_) t.zero(stream);
    const StepArgs a{B, X_, K, opt_.sigma_min, opt_.sigma_max};
    for (int k = 0; k < K; ++k) {
        step(cond, xs, k, B, stream);
        grad_kernel<<<blocks(size_t(B) * X_), 256, 0, stream>>>(a, xs + k * X_, xs + (k + 1) * X_, ld, v_, n_, coef,
                                                                 dv_.data(), ds_.data());
        KERNEL_CHECK();
        vla_.velocity_net().backward(dv_.data(), B, stream, nullptr);
        noise_.backward(ds_.data(), B, stream, nullptr);
        size_t i = 0;
        for (Tensor* g : vel_g_) student::add_scaled(acc_[i++].data(), g->data(), int(g->size()), 1.0f, stream);
        for (Tensor* g : noise_g_) student::add_scaled(acc_[i++].data(), g->data(), int(g->size()), 1.0f, stream);
    }
}

void ReinFlow::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    p.insert(p.end(), vel_p_.begin(), vel_p_.end());
    p.insert(p.end(), noise_p_.begin(), noise_p_.end());
    for (auto& t : acc_) g.push_back(&t);
}

void ReinFlow::save(Checkpoint& c) {
    c.layer_sizes["reinflow"] = {opt_.steps, opt_.hidden};
    c.arrays["reinflow.sigma"] = {opt_.sigma_min, opt_.sigma_max, opt_.sigma_init};
    for (size_t k = 0; k < noise_p_.size(); ++k) c.arrays["reinflow.noise." + std::to_string(k)] = noise_p_[k]->download();
}

void ReinFlow::load(const Checkpoint& c) {
    auto it = c.layer_sizes.find("reinflow");
    if (it == c.layer_sizes.end() || it->second.size() != 2 || it->second[1] != opt_.hidden)
        throw std::runtime_error("ReinFlow::load: the checkpoint has no noise net of this size");
    for (size_t k = 0; k < noise_p_.size(); ++k) noise_p_[k]->upload(c.array("reinflow.noise." + std::to_string(k)));
}

}  // namespace temper
