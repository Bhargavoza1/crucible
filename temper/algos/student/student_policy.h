#pragma once
// CNN + GRU student policy (Phase 10: distilled from the OpenArm VLA, then RL
// fine-tuned). Small and fast: camera images at 64 x 64 (the VLA's 128 x 128 halved), or
// any width x height (p15j: openarm_drawer's 16:10 real-camera shape, e.g. 256 x 160).
//
//   per camera:  Conv 3->32 5x5/2, ReLU, Conv 32->64 3x3/2, ReLU, Conv 64->64 3x3/2,
//                ReLU, [128 and up (p15d): Conv 64->64 3x3/2, ReLU, once per doubling of
//                the shorter side: 128 once, 256 twice (256 x 160: once)], Conv 64->64
//                3x3/1, ReLU, Linear -> 256,
//                LayerNorm (BcPolicy's)
//   state:       Linear state_dim -> 128, ReLU
//   core:        [cam 0 | cam 1 | state] -> Linear hidden, ReLU -> GRU hidden
//   head:        Linear hidden, ReLU, Linear act_dim, Tanh (distill_app: act_dim = an
//                action chunk, chunk x 5 numbers: the next steps' actions)
//   aux (aux_dim > 0 only): [cam 0 | cam 1 | state] -> Linear 256, ReLU, Linear aux_dim:
//                a per-frame guess of things the images show (distill_app, openarm_stack:
//                the cubes' positions and yaw), trained by its own loss so the encoders
//                must learn to find them. Not used to act.
//
// Sequences, time major: frame (t, b) is row t * B + b of every input. The encoders
// see all T * B frames at once; the GRU runs through the T steps (temper::Gru, BPTT
// in backward). reset [T * B] (1 = an episode starts at that frame) zeroes the
// memory there. Acting: T = 1, h0 = each env's memory, then last_hidden(). Images
// go in as uint8 [T * B][cams][height][width][3]; shifts as BcPolicy (DrQ, training).
#include <cstdint>
#include <memory>
#include <vector>

#include "temper/common/checkpoint.h"
#include "temper/nn/gru.h"
#include "temper/nn/sequential.h"
#include "temper/nn/tensor.h"

namespace temper {

struct StudentConfig {
    int state_dim = 24;
    int cams = 2;
    int size = 64;     // image width, at least 36
    int act_dim = 5;
    int hidden = 256;  // GRU size
    int aux_dim = 0;   // the aux head's outputs (0: no aux head)
    int height = 0;    // image height, at least 36 (0: = size, square; p15j)
    int h() const { return height > 0 ? height : size; }
    size_t image_bytes() const { return size_t(size) * h() * 3; }  // one camera's image (RGB8)
};

class StudentPolicy {
public:
    static constexpr int kFeature = 256, kStateHidden = 128;
    static constexpr int kShiftPad = 4;
    static constexpr int kAuxHidden = 256;

    // Buffers for up to max_tb frames per forward (T * B). Weights as PyTorch's
    // defaults, from 'seed'.
    StudentPolicy(const StudentConfig& cfg, int max_tb, uint64_t seed);

    // state: device [T * B][state_dim] (normalized); images: device uint8; shifts:
    // device int [T * B][cams][2] or null; reset: device [T * B] or null; h0: device
    // [B][hidden] or null (zeros). Returns the action means, device [T * B][act_dim],
    // valid until the next forward.
    const float* forward(const float* state, const uint8_t* images, const int* shifts, const float* reset,
                         const float* h0, int T, int B, cudaStream_t stream);
    const float* last_hidden() const;  // device [B][hidden]: the GRU state after the last forward's last step
    // The aux head's outputs of the last forward, device [T * B][aux_dim] (null: no aux head).
    const float* aux() const { return aux_out_; }
    // dy = dL/d(action means), device [T * B][act_dim]. Fills every parameter gradient.
    // daux = dL/d(aux outputs), device [T * B][aux_dim] or null (then the aux head's
    // gradients are not touched); its gradient into the encoders is scaled by aux_weight.
    void backward(const float* dy, cudaStream_t stream, const float* daux = nullptr, float aux_weight = 1.0f);

    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);
    size_t num_params();
    const StudentConfig& config() const { return cfg_; }
    int max_tb() const { return max_tb_; }

    // Weights to / from checkpoint arrays "student.0", ... (params() order; the aux head
    // last) and layer_sizes["student"] = {state_dim, cams, size, act_dim, hidden} (then
    // aux_dim, when there is an aux head: older checkpoints load as aux_dim 0; then the
    // height when the images are not square (p15j): aux_dim is written then, 0 or not).
    void save(Checkpoint& c);
    void load(const Checkpoint& c);
    static StudentConfig config_from(const Checkpoint& c);

private:
    StudentConfig cfg_;
    int max_tb_, cat_dim_, T_ = 0, B_ = 0;
    std::vector<std::unique_ptr<Sequential>> enc_;
    Sequential state_, pre_, head_, aux_;
    Gru gru_;
    Tensor img_;                  // [cams * max_tb][3 * height * width]
    Tensor cat_, dcat_;           // [max_tb][cat_dim]
    Tensor gy_, dgy_, dpre_;      // GRU output and gradients [max_tb][hidden]
    Tensor denc_, dstate_;
    Tensor daux_cat_;  // [max_tb][cat_dim]: the aux head's gradient into cat_
    const float* aux_out_ = nullptr;
};

}  // namespace temper
