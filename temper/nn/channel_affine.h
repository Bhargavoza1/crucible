#pragma once
// Per-channel scale and shift of conv feature maps (Phase 12: FiLM in the VLA's image
// encoders, with the instruction fixed, so scale and shift are constants):
//   x, y: [batch][C][HW] (PyTorch's NCHW order, one sample per row)
//   y[n][c][i] = x[n][c][i] * scale[c] + shift[c]
//   dx = dy * scale. scale and shift are not trained (params() is empty).
#include "temper/nn/layer.h"

namespace temper {

class ChannelAffine : public Layer {
public:
    // scale 1, shift 0 until set
    ChannelAffine(int C, int HW);
    int in_dim() const override { return C_ * HW_; }
    int out_dim() const override { return C_ * HW_; }
    int channels() const { return C_; }
    void forward(const float* x, float* y, int batch, cudaStream_t stream) override;
    void backward(const float* dy, float* dx, int batch, cudaStream_t stream) override;
    void params(std::vector<Tensor*>&, std::vector<Tensor*>&) override {}

    Tensor scale, shift;  // 1 x C

private:
    int C_, HW_;
};

}  // namespace temper
