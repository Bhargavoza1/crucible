#include "temper/nn/resnet.h"

#include <cmath>
#include <random>
#include <stdexcept>

#include "forge/util/cuda_check.h"
#include "temper/nn/tensor_ops.h"

namespace temper {

// ---- max pooling --------------------------------------------------------------------

namespace {

__global__ void maxpool_forward_kernel(const float* x, float* y, int* arg, int planes, int H, int W, int Ho, int Wo,
                                       int k, int s, int p) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(planes) * Ho * Wo;
    if (i >= total) return;
    const int ox = int(i % Wo), oy = int((i / Wo) % Ho);
    const size_t plane = i / (size_t(Ho) * Wo);
    const float* xp = x + plane * H * W;
    float best = -INFINITY;
    int where = -1;
    for (int dy = 0; dy < k; ++dy) {
        const int iy = oy * s - p + dy;
        if (iy < 0 || iy >= H) continue;
        for (int dx = 0; dx < k; ++dx) {
            const int ix = ox * s - p + dx;
            if (ix < 0 || ix >= W) continue;
            const float v = xp[iy * W + ix];
            if (v > best || where < 0) best = v, where = iy * W + ix;
        }
    }
    y[i] = best;
    arg[i] = where;
}

__global__ void maxpool_backward_kernel(const float* dy, const int* arg, float* dx, int planes, int H, int W, int Ho,
                                        int Wo, int k, int s, int p) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(planes) * H * W;
    if (i >= total) return;
    const int ix = int(i % W), iy = int((i / W) % H);
    const size_t plane = i / (size_t(H) * W);
    const int me = iy * W + ix;
    // outputs whose window holds (iy, ix): oy s - p <= iy <= oy s - p + k - 1
    const int oy0 = max(0, (iy + p - k + s) / s), oy1 = min(Ho - 1, (iy + p) / s);
    const int ox0 = max(0, (ix + p - k + s) / s), ox1 = min(Wo - 1, (ix + p) / s);
    float g = 0.0f;
    for (int oy = oy0; oy <= oy1; ++oy)
        for (int ox = ox0; ox <= ox1; ++ox) {
            const size_t o = plane * Ho * Wo + size_t(oy) * Wo + ox;
            if (arg[o] == me) g += dy[o];
        }
    dx[i] = g;
}

int blocks(size_t n) { return int((n + 255) / 256); }

}  // namespace

MaxPool2d::MaxPool2d(int C, int H, int W, int k, int stride, int pad)
    : C_(C), H_(H), W_(W), k_(k), s_(stride), p_(pad) {
    if (C <= 0 || H <= 0 || W <= 0 || k <= 0 || stride <= 0 || pad < 0 || pad >= k)
        throw std::runtime_error("MaxPool2d: bad sizes");
    Ho_ = (H + 2 * pad - k) / stride + 1;
    Wo_ = (W + 2 * pad - k) / stride + 1;
    if (Ho_ <= 0 || Wo_ <= 0) throw std::runtime_error("MaxPool2d: the image is too small");
}

void MaxPool2d::reserve(int max_batch) { arg_.resize(size_t(max_batch) * out_dim()); }

void MaxPool2d::forward(const float* x, float* y, int batch, cudaStream_t stream) {
    const size_t total = size_t(batch) * out_dim();
    if (total > arg_.size()) throw std::runtime_error("MaxPool2d: batch > reserve()");
    if (!total) return;
    maxpool_forward_kernel<<<blocks(total), 256, 0, stream>>>(x, y, arg_.data(), batch * C_, H_, W_, Ho_, Wo_, k_, s_,
                                                              p_);
    KERNEL_CHECK();
}

void MaxPool2d::backward(const float* dy, float* dx, int batch, cudaStream_t stream) {
    if (!dx) return;
    const size_t total = size_t(batch) * in_dim();
    if (!total) return;
    maxpool_backward_kernel<<<blocks(total), 256, 0, stream>>>(dy, arg_.data(), dx, batch * C_, H_, W_, Ho_, Wo_, k_,
                                                               s_, p_);
    KERNEL_CHECK();
}

// ---- ResNet-18 ----------------------------------------------------------------------

// conv (no bias) + frozen batch norm (+ ReLU)
struct ResNet18::Unit {
    std::string conv_name, bn_name;
    std::unique_ptr<Conv2d> conv;
    std::unique_ptr<ChannelAffine> bn;
    std::unique_ptr<Relu> relu;  // null: no ReLU
    Tensor yc, yb, ya, g_yb, g_yc;

    Unit(std::string cname, std::string bname, int C, int H, int W, int K, int k, int stride, int pad, bool with_relu,
         int max_batch, bool train, uint64_t seed, const std::shared_ptr<forge::DeviceBuffer<char>>& ws)
        : conv_name(std::move(cname)), bn_name(std::move(bname)) {
        conv = std::make_unique<Conv2d>(C, H, W, K, k, stride, pad, seed);
        // the 20 convs run one after another: one workspace, algorithms within 256 MB of it
        conv->share_workspace(ws);
        conv->set_workspace_limit(size_t(256) << 20);
        conv->set_forward_only(!train);
        // torchvision: kaiming_normal_(mode="fan_out", nonlinearity="relu"); no bias
        std::mt19937_64 rng(seed * 7919 + 17);
        std::normal_distribution<float> nd(0.0f, std::sqrt(2.0f / float(K * k * k)));
        std::vector<float> w(conv->W.size());
        for (auto& v : w) v = nd(rng);
        conv->W.upload(w);
        conv->b.upload(std::vector<float>(conv->b.size(), 0.0f));
        const int HW = conv->out_height() * conv->out_width();
        bn = std::make_unique<ChannelAffine>(K, HW);  // scale 1, shift 0 until loaded
        const int n = conv->out_dim();
        if (with_relu) relu = std::make_unique<Relu>(n);
        yc.resize(max_batch, n);
        yb.resize(max_batch, n);
        if (with_relu) ya.resize(max_batch, n);
        if (train) {
            g_yc.resize(max_batch, n);
            if (with_relu) g_yb.resize(max_batch, n);
        }
    }
    int out_dim() const { return conv->out_dim(); }
    const float* out() const { return relu ? ya.data() : yb.data(); }
    const float* forward(const float* x, int n, cudaStream_t s) {
        conv->forward(x, yc.data(), n, s);
        bn->forward(yc.data(), yb.data(), n, s);
        if (relu) relu->forward(yb.data(), ya.data(), n, s);
        return out();
    }
    // dy at the output -> dx (overwritten; null: none) and the conv's weight gradient
    void backward(const float* dy, float* dx, int n, cudaStream_t s) {
        const float* g = dy;
        if (relu) {
            relu->backward(dy, g_yb.data(), n, s);
            g = g_yb.data();
        }
        bn->backward(g, g_yc.data(), n, s);
        conv->backward(g_yc.data(), dx, n, s);
    }
    void load(const Checkpoint& c, const std::string& prefix) {
        auto get = [&](const std::string& name, size_t n) -> const std::vector<float>& {
            const auto& v = c.array(prefix + name);
            if (v.size() != n)
                throw std::runtime_error("ResNet18: '" + prefix + name + "' has " + std::to_string(v.size()) +
                                         " numbers, expected " + std::to_string(n));
            return v;
        };
        conv->W.upload(get(conv_name + ".weight", conv->W.size()));
        bn->scale.upload(get(bn_name + ".scale", bn->scale.size()));
        bn->shift.upload(get(bn_name + ".shift", bn->shift.size()));
    }
    void save_grads(Checkpoint& c, const std::string& prefix) const {
        c.arrays[prefix + conv_name + ".weight"] = conv->dW.download();
    }
    void save(Checkpoint& c, const std::string& prefix) const {
        c.arrays[prefix + conv_name + ".weight"] = conv->W.download();
        c.arrays[prefix + bn_name + ".scale"] = bn->scale.download();
        c.arrays[prefix + bn_name + ".shift"] = bn->shift.download();
    }
};

struct ResNet18::Block {
    std::unique_ptr<Unit> u1, u2, down;
    Tensor out, g, ga, gd, gin;
    int in_dim = 0;

    Block(const std::string& name, int C, int H, int W, int K, int stride, int max_batch, bool train, uint64_t seed,
          const std::shared_ptr<forge::DeviceBuffer<char>>& ws) {
        u1 = std::make_unique<Unit>(name + ".conv1", name + ".bn1", C, H, W, K, 3, stride, 1, true, max_batch, train,
                                    seed, ws);
        const int Ho = u1->conv->out_height(), Wo = u1->conv->out_width();
        u2 = std::make_unique<Unit>(name + ".conv2", name + ".bn2", K, Ho, Wo, K, 3, 1, 1, false, max_batch, train,
                                    seed + 1, ws);
        if (stride != 1 || C != K)
            down = std::make_unique<Unit>(name + ".downsample.0", name + ".downsample.1", C, H, W, K, 1, stride, 0,
                                          false, max_batch, train, seed + 2, ws);
        in_dim = C * H * W;
        out.resize(max_batch, u2->out_dim());
        if (train) {
            g.resize(max_batch, u2->out_dim());
            ga.resize(max_batch, u1->out_dim());
            gin.resize(max_batch, in_dim);
            if (down) gd.resize(max_batch, in_dim);
        }
    }
    int out_h() const { return u2->conv->out_height(); }
    int out_w() const { return u2->conv->out_width(); }
    const float* forward(const float* x, int n, cudaStream_t s) {
        const float* a = u1->forward(x, n, s);
        const float* b = u2->forward(a, n, s);
        const float* id = down ? down->forward(x, n, s) : x;
        ops::add_relu(b, id, out.data(), size_t(n) * u2->out_dim(), s);
        return out.data();
    }
    // dy at the output -> gin (the input's gradient) and the weights' gradients
    const float* backward(const float* dy, int n, cudaStream_t s) {
        ops::relu_grad(out.data(), dy, g.data(), size_t(n) * u2->out_dim(), s);
        u2->backward(g.data(), ga.data(), n, s);
        u1->backward(ga.data(), gin.data(), n, s);
        if (down) {
            down->backward(g.data(), gd.data(), n, s);
            ops::add_to(gin.data(), gd.data(), size_t(n) * in_dim, s);
        } else {
            ops::add_to(gin.data(), g.data(), size_t(n) * in_dim, s);
        }
        return gin.data();
    }
    void units(std::vector<Unit*>& u) {
        u.push_back(u1.get());
        u.push_back(u2.get());
        if (down) u.push_back(down.get());
    }
};

ResNet18::ResNet18(int S, int max_batch, bool train, uint64_t seed) : S_(S), max_batch_(max_batch), train_(train) {
    if (S < 32 || max_batch <= 0) throw std::runtime_error("ResNet18: images of at least 32 x 32, max_batch > 0");
    auto ws = std::make_shared<forge::DeviceBuffer<char>>();
    stem_ = std::make_unique<Unit>("conv1", "bn1", 3, S, S, 64, 7, 2, 3, true, max_batch, train, seed, ws);
    const int h1 = stem_->conv->out_height(), w1 = stem_->conv->out_width();
    pool_ = std::make_unique<MaxPool2d>(64, h1, w1, 3, 2, 1);
    pool_->reserve(max_batch);
    pool_out_.resize(max_batch, pool_->out_dim());
    if (train) stem_grad_.resize(max_batch, stem_->out_dim());
    int C = 64, H = pool_->out_height(), W = pool_->out_width();
    const int widths[4] = {64, 128, 256, 512};
    uint64_t sd = seed + 100;
    for (int L = 0; L < 4; ++L)
        for (int b = 0; b < 2; ++b) {
            const int stride = (L > 0 && b == 0) ? 2 : 1;
            auto blk = std::make_unique<Block>("layer" + std::to_string(L + 1) + "." + std::to_string(b), C, H, W,
                                               widths[L], stride, max_batch, train, sd, ws);
            sd += 10;
            C = widths[L], H = blk->out_h(), W = blk->out_w();
            blocks_.push_back(std::move(blk));
        }
    oh_ = H, ow_ = W;
    CUDA_CHECK(cudaDeviceSynchronize());
}

ResNet18::~ResNet18() = default;

const float* ResNet18::forward(const float* x, int n, cudaStream_t s) {
    if (n > max_batch_) throw std::runtime_error("ResNet18: batch > max_batch");
    n_ = n;
    const float* h = stem_->forward(x, n, s);
    pool_->forward(h, pool_out_.data(), n, s);
    h = pool_out_.data();
    for (auto& b : blocks_) h = b->forward(h, n, s);
    return h;
}

void ResNet18::backward(const float* dy, cudaStream_t s) {
    if (!train_) throw std::runtime_error("ResNet18: built forward only (train = false)");
    if (n_ == 0) throw std::runtime_error("ResNet18: backward before forward");
    const float* g = dy;
    for (size_t i = blocks_.size(); i-- > 0;) g = blocks_[i]->backward(g, n_, s);
    // g: the gradient at the pool's output (the first block's input)
    pool_->backward(g, stem_grad_.data(), n_, s);
    stem_->backward(stem_grad_.data(), nullptr, n_, s);
}

void ResNet18::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    std::vector<Unit*> u{stem_.get()};
    for (auto& b : blocks_) b->units(u);
    for (Unit* x : u) {
        p.push_back(&x->conv->W);
        g.push_back(&x->conv->dW);
    }
}

void ResNet18::load(const Checkpoint& c, const std::string& prefix) {
    std::vector<Unit*> u{stem_.get()};
    for (auto& b : blocks_) b->units(u);
    for (Unit* x : u) x->load(c, prefix);
}

void ResNet18::save(Checkpoint& c, const std::string& prefix) const {
    std::vector<Unit*> u{stem_.get()};
    for (auto& b : blocks_) b->units(u);
    for (Unit* x : u) x->save(c, prefix);
}

void ResNet18::save_grads(Checkpoint& c, const std::string& prefix) const {
    std::vector<Unit*> u{stem_.get()};
    for (auto& b : blocks_) b->units(u);
    for (Unit* x : u) x->save_grads(c, prefix);
}

}  // namespace temper
