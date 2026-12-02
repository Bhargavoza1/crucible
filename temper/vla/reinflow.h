#pragma once
// ReinFlow (Zhang et al., NeurIPS 2025): RL fine-tuning of a flow-matching policy
// (Phase 12: the OpenArm VLA, temper::VlaPolicy). A small noise net adds learned
// Gaussian noise to every Euler step of the flow, so the chain of K steps is a Markov
// process with an exact log-likelihood, and PPO can train it:
//
//   x_0 = noise ~ N(0, I)
//   x_{k+1} = mu_k + sigma_k * eps_k,   mu_k = x_k + v(x_k, k / K, cond) / K
//   sigma_k = sigma_min + (sigma_max - sigma_min) * sigmoid(n(x_k, k / K, cond))
//   log pi(chain) = sum_k sum_d log N(x_{k+1,d}; mu_{k,d}, sigma_{k,d}^2)
//   the action chunk = clamp(x_K, -1, 1)
//
// v is the VLA's velocity net (trained); n is the noise net (trained; input the same
// as v's: [x | time features | cond]): Linear 256, ReLU, Linear 256, ReLU, Linear
// chunk act, its last layer small at start so sigma starts near sigma_init everywhere.
// The image encoders and the state branch stay frozen, so a rollout keeps only cond
// (VlaPolicy::condition) and the chain x_0 .. x_K per decision.
// The evaluation runs the plain flow (no noise net): VlaPolicy::sample with K steps.
//
// Gradients (backward): for coef[b] = dL/d(log pi_b) (PPO's per-sample g_logp), the
// gradients of sum_b coef[b] log pi_b over the K steps, summed into grads() (the step
// k needs v and n at x_k again: one forward and backward per step).
//   z = (x_{k+1} - mu_k) / sigma_k:
//   d log N / d v       = z / (sigma K)
//   d log N / d sigma   = (z^2 - 1) / sigma,  d sigma / d n = (sigma_max - sigma_min) s (1 - s)
#include <cstdint>
#include <memory>
#include <vector>

#include "temper/common/checkpoint.h"
#include "temper/nn/sequential.h"
#include "temper/nn/tensor.h"
#include "temper/vla/vla_policy.h"

namespace temper {

struct ReinFlowOptions {
    int steps = 4;  // K
    float sigma_min = 0.01f, sigma_max = 0.10f, sigma_init = 0.04f;
    int hidden = 256;
};

class ReinFlow {
public:
    ReinFlow(VlaPolicy& vla, int max_batch, const ReinFlowOptions& o, uint64_t seed);

    // Sample B chains: cond [B][cond_dim], x0 [B][X], eps [B][K][X] (standard normal),
    // all device. Writes xs [B][(K + 1) X] (x_0 .. x_K) and logp [B] (device), and the
    // mean sigma of the chains (device, one float, for logs) into sigma_mean().
    void sample(const float* cond, const float* x0, const float* eps, int B, float* xs, float* logp,
                cudaStream_t stream);
    // log pi of B stored chains under the current nets: logp [B] (device).
    void log_prob(const float* cond, const float* xs, int B, float* logp, cudaStream_t stream);
    // grads() = d/d(params) of sum_b coef[b] log pi_b (coef device [B]), the K steps summed.
    void backward(const float* cond, const float* xs, const float* coef, int B, cudaStream_t stream);

    // The trained parameters (the VLA's velocity net, then the noise net) and their
    // gradients (backward()'s sums: give these to Adam and GradClip).
    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);
    const float* sigma_mean() const { return sigma_mean_.data(); }
    int steps() const { return opt_.steps; }
    int xdim() const { return X_; }
    const ReinFlowOptions& options() const { return opt_; }
    Sequential& noise_net() { return noise_; }

    // The noise net to / from checkpoint arrays "reinflow.noise.0", ... and
    // layer_sizes["reinflow"] = {steps, hidden} (the sigma bounds as arrays).
    void save(Checkpoint& c);
    void load(const Checkpoint& c);

private:
    const float* step(const float* cond, const float* xs, int k, int B, cudaStream_t stream);  // v, n at x_k

    VlaPolicy& vla_;
    ReinFlowOptions opt_;
    int X_, max_batch_;
    Sequential noise_;
    std::vector<Tensor*> vel_p_, vel_g_, noise_p_, noise_g_;
    std::vector<Tensor> acc_;  // the summed gradients, one per parameter (vel_p_ then noise_p_)
    Tensor xk_, dv_, ds_;      // [max_batch][X]
    forge::DeviceBuffer<float> sigma_sum_, sigma_mean_;
    const float* v_ = nullptr;  // the last step(): v and the noise net's raw output
    const float* n_ = nullptr;
};

}  // namespace temper
