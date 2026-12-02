#pragma once
// The OpenArm VLA (tools/vla_train.py's Vla) in temper (Phase 12: RL fine-tuning of the
// VLA in the engine, no PyTorch). Weights come from a crucible checkpoint written by
// tools/vla_export_temper.py from the PyTorch .pt file.
//
//   per camera (FilmEncoder): Conv 3->32 5x5/2, ReLU, Conv 32->64 3x3/2, FiLM, ReLU,
//              Conv 64->64 3x3/2, ReLU, Conv 64->64 3x3/1, FiLM, ReLU, Linear -> 256,
//              LayerNorm
//   state:     (state - mean) / std, Linear state_dim -> 128, ReLU
//   text:      Linear text_dim -> 128, ReLU
//   cond:      [cam 0 | cam 1 | ... | state | text]  (256 cams + 256 numbers)
//   velocity:  [x (chunk act) | time features (64) | cond] -> Linear 512, GELU,
//              Linear 512, GELU, Linear 512, GELU, Linear chunk act
//   sample:    x = noise; for k < steps: x += velocity(x, k / steps, cond) / steps;
//              the chunk = clamp(x, -1, 1)   (Euler from noise at t = 0 to t = 1)
//
// The instruction is fixed per task (the checkpoint's text vector), so FiLM's scale
// and shift and the text branch are constants: computed once at load (host, double).
// The encoders run forward only here; the velocity net has backward (RL fine-tuning
// trains it: velocity_net()).
//
// Images: uint8 [B][cams][size][size][3], as the camera rigs and demo files give them.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "temper/common/checkpoint.h"
#include "temper/nn/sequential.h"
#include "temper/nn/tensor.h"

namespace temper {

struct VlaConfig {
    int cams = 0, size = 0, text_dim = 0, chunk = 0, act = 0, state_dim = 0, flow_steps = 0;
    int xdim() const { return chunk * act; }
};

class VlaPolicy {
public:
    static constexpr int kFeature = 256, kStateHidden = 128, kTextHidden = 128, kTime = 64, kHidden = 512;
    // The image encoders run on at most this many rows at a time (forward only, no
    // gradient buffers): their activations at 128 x 128 are about 2 MB per image, so
    // their memory stays the same for any batch.
    static constexpr int kEncBatch = 128;

    // Weights from 'c' (tools/vla_export_temper.py); buffers for up to max_batch rows.
    VlaPolicy(const Checkpoint& c, int max_batch);
    static VlaConfig config_from(const Checkpoint& c);
    static bool is_vla(const Checkpoint& c) { return c.layer_sizes.count("vla") > 0; }

    const VlaConfig& config() const { return cfg_; }
    const std::vector<int>& cameras() const { return cameras_; }  // the cell's camera ids, in input order
    const std::string& task() const { return task_; }
    int cond_dim() const { return cond_dim_; }
    int vel_in_dim() const { return cfg_.xdim() + kTime + cond_dim_; }
    int max_batch() const { return max_batch_; }

    // The condition of B rows: state raw [B][state_dim] (device; normalized here),
    // images device uint8. Returns device [B][cond_dim], valid until the next call.
    const float* condition(const float* state, const uint8_t* images, int B, cudaStream_t stream);
    // The velocity at x [B][xdim] (device), flow step k of 'steps' (t = k / steps), for the
    // condition 'cond' [B][cond_dim]. Returns device [B][xdim], valid until the next
    // velocity() call; velocity_net().backward() then gives the gradients of this call.
    const float* velocity(const float* x, const float* cond, int k, int steps, int B, cudaStream_t stream);
    // The whole sampler: chunk device [B][xdim] in [-1, 1] from noise [B][xdim] (device),
    // with 'steps' Euler steps (0: the checkpoint's flow_steps). Valid until the next call.
    const float* sample(const float* state, const uint8_t* images, const float* noise, int B, int steps,
                        cudaStream_t stream);

    Sequential& velocity_net() { return vel_; }
    // The velocity net's input of the last velocity() call, device [B][vel_in_dim]:
    // [x | time features | cond] (ReinFlow's noise net reads the same input).
    const float* velocity_input() const { return vin_.data(); }
    size_t num_params();

    // The velocity net's weights to / from checkpoint arrays "vla.vel.0.weight", ...
    // (the PyTorch names: RL fine-tuning saves only what it trains); load_velocity
    // reads them from a checkpoint that has them.
    void save_velocity(Checkpoint& c);
    void load_velocity(const Checkpoint& c);

private:
    const float* time_row(int k, int steps);  // device [kTime]: time_features(k / steps), cached

    VlaConfig cfg_;
    std::vector<int> cameras_;
    std::string task_;
    int max_batch_, cond_dim_;
    std::vector<std::unique_ptr<Sequential>> enc_;
    Sequential state_, vel_;
    std::vector<Layer*> vel_linear_;  // the 4 Linear layers of vel_ (save / load)
    Tensor mean_, std_, text_feat_;   // 1 x state_dim, 1 x state_dim, 1 x kTextHidden
    Tensor img_, st_, cond_, vin_, x_, out_;  // img_: [cams * kEncBatch][3 size size]
    std::map<std::pair<int, int>, Tensor> time_rows_;
};

}  // namespace temper
