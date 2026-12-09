#pragma once
// CNN + GRU student policy (Phase 10: distilled from the OpenArm VLA, then RL
// fine-tuned). Small and fast: camera images at 64 x 64 (the VLA's 128 x 128 halved), or
// any width x height (p15j), each camera its own (p15p: openarm_drawer's real shapes, the
// head 16:9 and the wrists 16:10, e.g. 256 x 144 and 192 x 120).
//
//   per camera (the stride-2 convs padded 2 / 1 so every pixel counts, p15q: full_view):
//                Conv 3->32 5x5/2, ReLU, Conv 32->64 3x3/2, ReLU, Conv 64->64 3x3/2,
//                ReLU, [bigger images (p15d): Conv 64->64 3x3/2, ReLU, while the map's
//                shorter side is 12 or more (p15p): 128 once, 256 twice, 256 x 144 and
//                192 x 120 once], Conv 64->64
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
// go in as uint8 [T * B][frame], a frame: each camera's [height][width][3] in turn (p15p: each
// camera its own size; all the same: [cams][height][width][3]); shifts as BcPolicy (DrQ, training).
#include <cstddef>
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
    // p15p: each camera its own image size (cams values each; empty: size x h() for all)
    std::vector<int> cam_w{}, cam_h{};
    // p15q: the stride-2 convs padded (5x5: 2, 3x3: 1) so every pixel reaches the features.
    // Without (p15d-p15p, and every checkpoint from before p15q): each valid stride-2 conv
    // drops its input's last row and column when they do not fit, and over the chain the
    // encoder never saw the last 7-15 rows and columns (64 x 64: 7, 256 x 144: 15).
    bool full_view = true;
    int h() const { return height > 0 ? height : size; }
    int w_of(int c) const { return cam_w.empty() ? size : cam_w[size_t(c)]; }
    int h_of(int c) const { return cam_h.empty() ? h() : cam_h[size_t(c)]; }
    size_t cam_bytes(int c) const { return size_t(w_of(c)) * h_of(c) * 3; }  // camera c's image (RGB8)
    size_t cam_offset(int c) const {  // where camera c's image starts in a frame
        size_t o = 0;
        for (int k = 0; k < c; ++k) o += cam_bytes(k);
        return o;
    }
    size_t frame_bytes() const { return cam_offset(cams); }  // all cameras' images of one frame
    bool same_images(const StudentConfig& o) const {
        if (cams != o.cams || full_view != o.full_view) return false;
        for (int c = 0; c < cams; ++c)
            if (w_of(c) != o.w_of(c) || h_of(c) != o.h_of(c)) return false;
        return true;
    }
};

class StudentPolicy {
public:
    static constexpr int kFeature = 256, kStateHidden = 128;
    static constexpr int kShiftPad = 4;
    static constexpr int kAuxHidden = 256;
    // p15q: the camera encoders run on at most this many frames at a time. Training keeps
    // only each frame's features, then backward runs each chunk again (forward, then
    // backward: activation checkpointing), so the encoders' GPU memory does not grow with
    // T * B (the drawer's 256 x 144 + 2 x 192 x 120 images: about 18 MB per frame, so 512
    // frames at once were about 10 GB). The same numbers as one big batch.
    static constexpr int kEncChunk = 64;

    // Buffers for up to max_tb frames per forward (T * B). Weights as PyTorch's
    // defaults, from 'seed'.
    // enc_chunk: the encoders' chunk (kEncChunk; tests compare chunked with whole)
    StudentPolicy(const StudentConfig& cfg, int max_tb, uint64_t seed, int enc_chunk = kEncChunk);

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
    // height when the images are not square (p15j): aux_dim is written then, 0 or not);
    // per-camera sizes (p15p) in layer_sizes["student_cams"] = {w0, h0, w1, h1, ...};
    // full_view (p15q) as layer_sizes["student_view"] = {1} (missing: an older one, false).
    void save(Checkpoint& c);
    void load(const Checkpoint& c);
    static StudentConfig config_from(const Checkpoint& c);

private:
    StudentConfig cfg_;
    int max_tb_, cat_dim_, T_ = 0, B_ = 0;
    std::vector<std::unique_ptr<Sequential>> enc_;
    Sequential state_, pre_, head_, aux_;
    Gru gru_;
    Tensor img_;                  // an encoder chunk's input: camera c's [chunk][3][h][w] at img_off_[c]
    std::vector<size_t> img_off_;
    int chunk_ = 1;               // the encoders' batch (kEncChunk or less)
    std::vector<std::vector<Tensor>> enc_gsum_;  // per encoder: its gradients summed over the chunks
    const uint8_t* images_ = nullptr;  // the last forward's (backward runs the chunks again)
    const int* shifts_ = nullptr;
    void encode(int c, int r0, int n, cudaStream_t stream);  // chunk [r0, r0 + n) of camera c into cat_
    Tensor cat_, dcat_;           // [max_tb][cat_dim]
    Tensor gy_, dgy_, dpre_;      // GRU output and gradients [max_tb][hidden]
    Tensor denc_, dstate_;
    Tensor daux_cat_;  // [max_tb][cat_dim]: the aux head's gradient into cat_
    const float* aux_out_ = nullptr;
};

}  // namespace temper
