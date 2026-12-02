#pragma once
// ACT, Action Chunking with Transformers (Zhao et al. 2023, "Learning Fine-Grained
// Bimanual Manipulation with Low-Cost Hardware"), in temper (Phase 13): trained and run
// in the engine, no PyTorch. The network of the paper's code (detr_vae.py, DETR's
// transformer), with ACT's defaults:
//
//   images:  per camera ResNet-18 (ImageNet weights, frozen batch norm, ONE backbone
//            shared by the cameras) -> layer4 map [512][S/32][S/32] -> a 1x1 projection
//            to d: one token per pixel (128 x 128 images: 16 tokens a camera)
//   state:   (state - mean) / std -> Linear d: one token
//   latent:  z (32) -> Linear d: one token. Training: z from the CVAE encoder (below);
//            running: z = 0 (the prior's mean)
//   encoder: [latent, state, image tokens] (2 + cams hw tokens), 4 post-norm layers
//            (d 512, 8 heads, FFN 3200, ReLU); positions added to queries and keys:
//            2 learned rows for latent and state, DETR's 2D sine for the pixels (+ a
//            learned row per camera, zero at the start: ACT gives every camera the same
//            sine; ours can tell them apart)
//   decoder: chunk queries (learned query positions, inputs 0), self-attention +
//            cross-attention to the encoder output, 1 layer (ACT's code builds 7 but, as
//            LeRobot found, only the first one's output was used), final LayerNorm
//   head:    Linear d -> act per query: the chunk [chunk][act]
//   CVAE encoder (training only): [cls, state, expert chunk] (2 + chunk tokens, fixed
//            sinusoid positions), 4 post-norm layers, cls output -> Linear 2 x 32 =
//            (mu, log var); z = mu + exp(log var / 2) eps
//   loss:    L1(chunk, expert chunk) + kl_weight (10) KL(N(mu, var) || N(0, 1))
//
// Not in this version: dropout (ACT: 0.1; the demo sets here are large) and the
// padding mask (our chunks repeat the episode's last action instead: no padding).
//
// Weights: torch's initialization (DETR's xavier for the main transformer, torch defaults
// for the rest, N(0, 1) for the learned embeddings). The backbone starts from
// tools/act_export_resnet18.py's file (torchvision's ImageNet weights), or random.
//
// Images: uint8 [B][cams][S][S][3] (the camera rigs' and demo files' layout), ImageNet
// normalized inside. State: the raw first state_dim obs numbers (normalized inside by
// the stored mean / std; act_train_app sets std = 1e30 for the joint velocities, so they
// read as 0: ACT uses joint positions only).
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "temper/common/checkpoint.h"
#include "temper/nn/channel_affine.h"
#include "temper/nn/layernorm.h"
#include "temper/nn/linear.h"
#include "temper/nn/resnet.h"
#include "temper/nn/tensor.h"
#include "temper/nn/transformer.h"

namespace temper {

struct ActConfig {
    int cams = 0, size = 0, chunk = 0, act = 0, state_dim = 0;
    int dim = 512, heads = 8, ff = 3200, enc_layers = 4, dec_layers = 1, cvae_layers = 4, latent = 32;
    int xdim() const { return chunk * act; }
    std::vector<int> to_sizes() const {
        return {cams, size, chunk, act, state_dim, dim, heads, ff, enc_layers, dec_layers, cvae_layers, latent};
    }
    static ActConfig from_sizes(const std::vector<int>& v);
};

class ActPolicy {
public:
    struct NamedTensor {
        std::string name;
        Tensor* p;  // the weights
        Tensor* g;  // their gradient (empty when train = false)
    };
    // A new model (random weights). train = false: running only (no CVAE, no gradients).
    ActPolicy(const ActConfig& k, std::vector<int> cameras, std::string task, int max_batch, bool train,
              uint64_t seed);
    // From act_train_app's checkpoint. train = true needs the CVAE's weights in it.
    ActPolicy(const Checkpoint& c, int max_batch, bool train);
    ~ActPolicy();
    ActPolicy(const ActPolicy&) = delete;
    ActPolicy& operator=(const ActPolicy&) = delete;

    static ActConfig config_from(const Checkpoint& c);
    static bool is_act(const Checkpoint& c) { return c.layer_sizes.count("act") > 0; }

    // The backbone from tools/act_export_resnet18.py's checkpoint ("resnet." arrays).
    void load_backbone(const Checkpoint& c);
    // The state's normalization (host; state_dim numbers each).
    void set_state_norm(const std::vector<float>& mean, const std::vector<float>& stdev);
    const std::vector<float>& state_mean() const { return mean_h_; }
    const std::vector<float>& state_std() const { return std_h_; }
    // false: backward() stops at the input projection (a frozen backbone: faster).
    void set_train_backbone(bool on) { train_backbone_ = on; }

    // Training forward. state raw [B][state_dim], images uint8 (as above), shifts int
    // [B][cams][2] in [0, 2 pad] (DrQ random shifts; null: none), actions: the expert
    // chunk [B][chunk act], eps [B][latent] standard normal; all device. kl_sum[0] += the
    // batch's KL (device; null: skipped). Returns the chunk [B][chunk act] (device, valid
    // until the next forward).
    const float* forward_train(const float* state, const uint8_t* images, const int* shifts, int pad,
                               const float* actions, const float* eps, int B, float* kl_sum, cudaStream_t stream);
    // The gradients of loss = (what gave dpred: d loss / d chunk) + kl_weight KL for the
    // last forward_train. Weight gradients are overwritten.
    void backward(const float* dpred, float kl_weight, cudaStream_t stream);
    // Running: z = 0. Returns the chunk [B][chunk act] (device).
    const float* predict(const float* state, const uint8_t* images, int B, cudaStream_t stream);

    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);           // all but the backbone
    void backbone_params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);  // the backbone's convs
    size_t num_params();

    // config, cameras, task, every weight ("act." names; the backbone "act.backbone."),
    // the state's mean / std
    void save(Checkpoint& c) const;
    // The last backward's gradients, as "grad." + the same names (tests; the PyTorch
    // gradient check of tools/act_check_torch.py --grads)
    void save_grads(Checkpoint& c) const;

    const ActConfig& config() const { return cfg_; }
    const std::vector<int>& cameras() const { return cameras_; }
    const std::string& task() const { return task_; }
    int max_batch() const { return max_batch_; }
    int tokens() const { return T_; }
    int image_tokens() const { return hw_; }  // per camera

private:
    void build(uint64_t seed);
    void encode_inputs(const float* state, const uint8_t* images, const int* shifts, int pad, int B,
                       cudaStream_t stream);
    const float* run_transformer(int B, cudaStream_t stream);

    ActConfig cfg_;
    std::vector<int> cameras_;
    std::string task_;
    int max_batch_ = 0, hw_ = 0, T_ = 0, Tc_ = 0;
    bool train_ = false, train_backbone_ = true;
    int last_B_ = 0;
    bool last_train_ = false;
    const float* eps_ = nullptr;

    std::unique_ptr<ResNet18> backbone_;
    std::unique_ptr<ChannelAffine> imagenet_;
    std::unique_ptr<Linear> input_proj_, state_proj_, latent_out_, head_;
    std::vector<std::unique_ptr<EncoderLayer>> enc_;
    std::vector<std::unique_ptr<DecoderLayer>> dec_;
    std::unique_ptr<LayerNorm> dec_norm_;
    Tensor extra_pos_, cam_emb_, query_, d_extra_, d_cam_, d_query_;
    // CVAE (train only)
    std::unique_ptr<Linear> cvae_joint_, cvae_action_, cvae_latent_;
    std::vector<std::unique_ptr<EncoderLayer>> cvae_enc_;
    Tensor cls_, d_cls_, cvae_pos_;

    std::vector<NamedTensor> named_;  // save / load (not the backbone)
    std::vector<float> mean_h_, std_h_;
    Tensor mean_, std_, sine_, pos_, zeros_;
    // forward buffers
    Tensor img_, tok512_, proj_, sn_, prop_, z_, lat_, src_, hn_, pred_;
    Tensor cja_, caa_, cvin_, first_, ml_;
    // backward buffers
    Tensor gh_, gt_, dmem_, dqpos_, dpos_, dpos_sum_, dlat_, dprop_, dproj_, dtok512_, dfeat_;
    Tensor dz_, dml_, dfirst_, dcv_, dcja_, dcaa_;
};

}  // namespace temper
