#pragma once
// ResNet-18 (He et al. 2016; torchvision.models.resnet18) without its pooling and fc head,
// as ACT's backbone (Phase 13): the feature map of layer4.
//
//   conv1 7x7/2 (3 -> 64), bn1, ReLU, max pool 3x3/2
//   layer1..layer4: 2 BasicBlocks each, 64 / 128 / 256 / 512 channels (layers 2-4 start
//   with stride 2 and a 1x1/2 conv + bn shortcut)
//   BasicBlock(x) = ReLU(bn2(conv2(ReLU(bn1(conv1(x))))) + shortcut(x))
//
// Batch norm is FROZEN, as in ACT / DETR (FrozenBatchNorm2d): a fixed per-channel scale
// and shift (scale = w / sqrt(running_var + 1e-5), shift = b - running_mean scale), not
// trained. The convs have no bias (kept at 0, not trained). Input [n][3][S][S] (ImageNet
// normalized), output [n][512][S/32][S/32] (128 x 128 -> 4 x 4).
//
// Weights: tools/act_export_resnet18.py writes torchvision's ImageNet weights as a
// checkpoint with arrays "<prefix>conv1.weight", "<prefix>bn1.scale", "<prefix>bn1.shift",
// "<prefix>layer1.0.conv1.weight", ..., "<prefix>layer2.0.downsample.0.weight",
// "<prefix>layer2.0.downsample.1.scale", ... (torchvision's names, batch norm folded).
// Without them: torchvision's random init (kaiming normal, fan out), batch norm 1 / 0.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "forge/util/device_buffer.h"
#include "temper/common/checkpoint.h"
#include "temper/nn/activations.h"
#include "temper/nn/channel_affine.h"
#include "temper/nn/conv2d.h"
#include "temper/nn/layer.h"
#include "temper/nn/tensor.h"

namespace temper {

// Max pooling, k x k, stride s, padding p (padding never wins, as torch). Backward is a
// gather per input pixel (no atomics: deterministic).
class MaxPool2d : public Layer {
public:
    MaxPool2d(int C, int H, int W, int k, int stride, int pad);
    int in_dim() const override { return C_ * H_ * W_; }
    int out_dim() const override { return C_ * Ho_ * Wo_; }
    int out_height() const { return Ho_; }
    int out_width() const { return Wo_; }
    void forward(const float* x, float* y, int batch, cudaStream_t stream) override;
    void backward(const float* dy, float* dx, int batch, cudaStream_t stream) override;
    void params(std::vector<Tensor*>&, std::vector<Tensor*>&) override {}
    void reserve(int max_batch);  // the argmax buffer

private:
    int C_, H_, W_, k_, s_, p_, Ho_, Wo_;
    forge::DeviceBuffer<int> arg_;  // per output: the input index (within its channel plane) that won
};

class ResNet18 {
public:
    static constexpr int kOut = 512;
    // Input S x S (S >= 32), buffers for max_batch images; train = false: no gradient
    // buffers (forward only).
    ResNet18(int S, int max_batch, bool train, uint64_t seed);
    ~ResNet18();
    ResNet18(const ResNet18&) = delete;
    ResNet18& operator=(const ResNet18&) = delete;

    int out_height() const { return oh_; }
    int out_width() const { return ow_; }
    int max_batch() const { return max_batch_; }
    // x [n][3 S S] (kept until backward) -> [n][512 oh ow]
    const float* forward(const float* x, int n, cudaStream_t stream);
    // dy [n][512 oh ow] -> the conv weights' gradients (no input gradient: the images)
    void backward(const float* dy, cudaStream_t stream);
    // The trained tensors (conv weights; batch norm and the zero conv biases are not).
    void params(std::vector<Tensor*>& p, std::vector<Tensor*>& g);

    // Weights from / to checkpoint arrays prefix + torchvision's names (see above).
    void load(const Checkpoint& c, const std::string& prefix);
    void save(Checkpoint& c, const std::string& prefix) const;
    // the conv weights' gradients under the same names (tests)
    void save_grads(Checkpoint& c, const std::string& prefix) const;
    static bool has_weights(const Checkpoint& c, const std::string& prefix) {
        return c.arrays.count(prefix + "conv1.weight") > 0;
    }

private:
    struct Unit;  // conv + frozen batch norm (+ ReLU)
    struct Block;
    int S_, max_batch_, oh_ = 0, ow_ = 0, n_ = 0;
    bool train_;
    std::unique_ptr<Unit> stem_;
    std::unique_ptr<MaxPool2d> pool_;
    Tensor pool_out_, stem_grad_;
    std::vector<std::unique_ptr<Block>> blocks_;
};

}  // namespace temper
