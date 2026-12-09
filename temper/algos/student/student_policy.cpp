#include "temper/algos/student/student_policy.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "forge/util/cuda_check.h"
#include "temper/algos/bc/bc_ops.h"
#include "temper/algos/student/student_ops.h"
#include "temper/nn/activations.h"
#include "temper/nn/conv2d.h"
#include "temper/nn/layernorm.h"
#include "temper/nn/linear.h"

namespace temper {

StudentPolicy::StudentPolicy(const StudentConfig& cfg, int max_tb, uint64_t seed, int enc_chunk)
    : cfg_(cfg), max_tb_(max_tb), gru_(cfg.hidden, cfg.hidden, seed * 1000 + 999) {
    if (cfg.state_dim <= 0 || cfg.act_dim <= 0 || cfg.cams < 0 || cfg.hidden <= 0 || cfg.aux_dim < 0 || max_tb <= 0)
        throw std::runtime_error("StudentPolicy: bad sizes");
    if (cfg.height < 0) throw std::runtime_error("StudentPolicy: bad image height");
    if (!cfg.cam_w.empty() && (int(cfg.cam_w.size()) != cfg.cams || int(cfg.cam_h.size()) != cfg.cams))
        throw std::runtime_error("StudentPolicy: cam_w / cam_h: one size per camera");
    for (int c = 0; c < cfg.cams; ++c)
        if (cfg.w_of(c) < 36 || cfg.h_of(c) < 36) throw std::runtime_error("StudentPolicy: images must be at least 36 x 36");
    if (cfg.height == cfg.size) cfg_.height = 0;  // square: one way to write it (checkpoints as before)
    uint64_t s = seed * 1000;
    if (enc_chunk <= 0) throw std::runtime_error("StudentPolicy: enc_chunk must be > 0");
    chunk_ = std::min(max_tb, enc_chunk);
    size_t img_total = 0;
    for (int c = 0; c < cfg.cams; ++c) {
        const int W = cfg.w_of(c), H = cfg.h_of(c);
        img_off_.push_back(img_total);
        img_total += size_t(chunk_) * 3 * H * W;
        auto e = std::make_unique<Sequential>();
        const int p5 = cfg.full_view ? 2 : 0, p3 = cfg.full_view ? 1 : 0;  // p15q: every pixel seen
        auto c1 = std::make_unique<Conv2d>(3, H, W, 32, 5, 2, p5, ++s);
        auto c2 = std::make_unique<Conv2d>(32, c1->out_height(), c1->out_width(), 64, 3, 2, p3, ++s);
        auto c3 = std::make_unique<Conv2d>(64, c2->out_height(), c2->out_width(), 64, 3, 2, p3, ++s);
        const int n1 = c1->out_dim(), n2 = c2->out_dim(), n3 = c3->out_dim();
        int h = c3->out_height(), w = c3->out_width();
        e->add(std::move(c1));
        e->add(std::make_unique<Relu>(n1));
        e->add(std::move(c2));
        e->add(std::make_unique<Relu>(n2));
        e->add(std::move(c3));
        e->add(std::make_unique<Relu>(n3));
        // bigger images (p15d): one more Conv 64->64 3x3/2 + ReLU while the map's shorter side
        // is 12 or more, so the last map stays small and the Linear too (p15p: by the map, so a
        // 192 x 120 wrist gets one too, a 4 x 8 map, not 11 x 20 with 3.6 M Linear weights; the
        // same as p15d's "one per doubling of the shorter side from 128" for the sizes used
        // before: 64: 0, 128: 1, 256: 2, 256 x 160: 1; it differs at 105-127 and 209-255)
        while (std::min(h, w) >= 12) {
            auto cx = std::make_unique<Conv2d>(64, h, w, 64, 3, 2, p3, ++s);
            h = cx->out_height(), w = cx->out_width();
            const int nx = cx->out_dim();
            e->add(std::move(cx));
            e->add(std::make_unique<Relu>(nx));
        }
        auto c4 = std::make_unique<Conv2d>(64, h, w, 64, 3, 1, 0, ++s);  // stride 1: sees all as it is
        const int n4 = c4->out_dim();
        e->add(std::move(c4));
        e->add(std::make_unique<Relu>(n4));
        e->add(std::make_unique<Linear>(n4, kFeature, ++s));
        e->add(std::make_unique<LayerNorm>(kFeature));
        e->allocate(chunk_);
        std::vector<Tensor*> ep, eg;
        e->params(ep, eg);
        std::vector<Tensor> sums(eg.size());
        for (size_t k = 0; k < eg.size(); ++k) sums[k].resize(eg[k]->rows, eg[k]->cols);
        enc_gsum_.push_back(std::move(sums));
        enc_.push_back(std::move(e));
    }
    state_.add(std::make_unique<Linear>(cfg.state_dim, kStateHidden, ++s));
    state_.add(std::make_unique<Relu>(kStateHidden));
    state_.allocate(max_tb);
    cat_dim_ = kFeature * cfg.cams + kStateHidden;
    pre_.add(std::make_unique<Linear>(cat_dim_, cfg.hidden, ++s));
    pre_.add(std::make_unique<Relu>(cfg.hidden));
    pre_.allocate(max_tb);
    gru_.allocate(max_tb);
    head_.add(std::make_unique<Linear>(cfg.hidden, cfg.hidden, ++s));
    head_.add(std::make_unique<Relu>(cfg.hidden));
    head_.add(std::make_unique<Linear>(cfg.hidden, cfg.act_dim, ++s));
    head_.add(std::make_unique<Tanh>(cfg.act_dim));
    head_.allocate(max_tb);
    if (cfg.aux_dim > 0) {  // seeds after the head's: a student without aux is as before
        aux_.add(std::make_unique<Linear>(cat_dim_, kAuxHidden, ++s));
        aux_.add(std::make_unique<Relu>(kAuxHidden));
        aux_.add(std::make_unique<Linear>(kAuxHidden, cfg.aux_dim, ++s));
        aux_.allocate(max_tb);
        daux_cat_.resize(max_tb, cat_dim_);
    }
    if (img_total > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("StudentPolicy: a chunk's images are too many floats for one tensor");
    if (cfg.cams > 0) img_.resize(1, int(img_total));
    cat_.resize(max_tb, cat_dim_);
    dcat_.resize(max_tb, cat_dim_);
    gy_.resize(max_tb, cfg.hidden);
    dgy_.resize(max_tb, cfg.hidden);
    dpre_.resize(max_tb, cfg.hidden);
    denc_.resize(max_tb, kFeature);
    dstate_.resize(max_tb, kStateHidden);
}

const float* StudentPolicy::forward(const float* state, const uint8_t* images, const int* shifts, const float* reset,
                                    const float* h0, int T, int B, cudaStream_t stream) {
    const int TB = T * B;
    if (TB > max_tb_) throw std::runtime_error("StudentPolicy: T * B > max_tb");
    T_ = T, B_ = B;
    if (cfg_.cams > 0) {
        if (!images) throw std::runtime_error("StudentPolicy: this policy needs images");
        images_ = images, shifts_ = shifts;  // backward runs the chunks again (they must stay valid)
        for (int c = 0; c < cfg_.cams; ++c)
            for (int r0 = 0; r0 < TB; r0 += chunk_) encode(c, r0, std::min(chunk_, TB - r0), stream);
    }
    const float* h = state_.forward(state, TB, stream);
    bc::copy_columns(h, kStateHidden, 0, cat_.data(), cat_dim_, cfg_.cams * kFeature, TB, kStateHidden, stream);
    if (cfg_.aux_dim > 0) aux_out_ = aux_.forward(cat_.data(), TB, stream);
    const float* p = pre_.forward(cat_.data(), TB, stream);
    gru_.forward(p, h0, reset, T, B, gy_.data(), stream);
    return head_.forward(gy_.data(), TB, stream);
}

void StudentPolicy::encode(int c, int r0, int n, cudaStream_t stream) {
    const size_t frame = cfg_.frame_bytes();
    float* in = img_.data() + img_off_[size_t(c)];
    student::camera_to_input(images_ + size_t(r0) * frame, n, frame, cfg_.cam_offset(c), cfg_.h_of(c), cfg_.w_of(c),
                             shifts_ ? shifts_ + size_t(r0) * cfg_.cams * 2 : nullptr, c, cfg_.cams, kShiftPad, in, stream);
    const float* f = enc_[size_t(c)]->forward(in, n, stream);
    bc::copy_columns(f, kFeature, 0, cat_.data() + size_t(r0) * cat_dim_, cat_dim_, c * kFeature, n, kFeature, stream);
}

const float* StudentPolicy::last_hidden() const {
    return gy_.data() + size_t(T_ > 0 ? T_ - 1 : 0) * B_ * cfg_.hidden;
}

void StudentPolicy::backward(const float* dy, cudaStream_t stream, const float* daux, float aux_weight) {
    const int TB = T_ * B_;
    head_.backward(dy, TB, stream, dgy_.data());
    gru_.backward(dgy_.data(), nullptr, dpre_.data(), nullptr, stream);
    pre_.backward(dpre_.data(), TB, stream, dcat_.data());
    if (daux && cfg_.aux_dim > 0) {  // dcat += aux_weight * the aux head's gradient
        aux_.backward(daux, TB, stream, daux_cat_.data());
        student::add_scaled(dcat_.data(), daux_cat_.data(), TB * cat_dim_, aux_weight, stream);
    }
    for (int c = 0; c < cfg_.cams; ++c) {
        bc::copy_columns(dcat_.data(), cat_dim_, c * kFeature, denc_.data(), kFeature, 0, TB, kFeature, stream);
        // chunk by chunk from the last (its activations are still there from forward); the
        // others run forward again first. Each chunk's gradients add up in enc_gsum_.
        std::vector<Tensor*> ep, eg;
        enc_[size_t(c)]->params(ep, eg);
        auto& sum = enc_gsum_[size_t(c)];
        const int last = (TB - 1) / chunk_ * chunk_;
        for (int r0 = last; r0 >= 0; r0 -= chunk_) {
            const int n = std::min(chunk_, TB - r0);
            if (r0 != last) {
                // the features it writes are the same as before (cat_ is not used again)
                encode(c, r0, n, stream);
            }
            enc_[size_t(c)]->backward(denc_.data() + size_t(r0) * kFeature, n, stream, nullptr);
            for (size_t k = 0; k < eg.size(); ++k) {
                if (r0 == last)
                    CUDA_CHECK(cudaMemcpyAsync(sum[k].data(), eg[k]->data(), eg[k]->size() * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                else
                    student::add_scaled(sum[k].data(), eg[k]->data(), int(eg[k]->size()), 1.0f, stream);
            }
        }
    }
    bc::copy_columns(dcat_.data(), cat_dim_, cfg_.cams * kFeature, dstate_.data(), kStateHidden, 0, TB, kStateHidden,
                     stream);
    state_.backward(dstate_.data(), TB, stream, nullptr);
}

void StudentPolicy::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    for (size_t c = 0; c < enc_.size(); ++c) {  // the encoders' gradients: their sums over the chunks
        std::vector<Tensor*> eg;
        enc_[c]->params(p, eg);
        for (auto& t : enc_gsum_[c]) g.push_back(&t);
    }
    state_.params(p, g);
    pre_.params(p, g);
    gru_.params(p, g);
    head_.params(p, g);
    if (cfg_.aux_dim > 0) aux_.params(p, g);
}

size_t StudentPolicy::num_params() {
    std::vector<Tensor*> p, g;
    params(p, g);
    size_t n = 0;
    for (auto* t : p) n += t->size();
    return n;
}

void StudentPolicy::save(Checkpoint& c) {
    c.layer_sizes["student"] = {cfg_.state_dim, cfg_.cams, cfg_.size, cfg_.act_dim, cfg_.hidden};
    if (cfg_.aux_dim > 0 || cfg_.height > 0) c.layer_sizes["student"].push_back(cfg_.aux_dim);
    if (cfg_.height > 0) c.layer_sizes["student"].push_back(cfg_.height);
    if (!cfg_.cam_w.empty()) {
        std::vector<int> wh;
        for (int k = 0; k < cfg_.cams; ++k) wh.push_back(cfg_.cam_w[size_t(k)]), wh.push_back(cfg_.cam_h[size_t(k)]);
        c.layer_sizes["student_cams"] = wh;
    }
    if (cfg_.full_view) c.layer_sizes["student_view"] = {1};
    std::vector<Tensor*> p, g;
    params(p, g);
    for (size_t k = 0; k < p.size(); ++k) c.arrays["student." + std::to_string(k)] = p[k]->download();
}

StudentConfig StudentPolicy::config_from(const Checkpoint& c) {
    auto it = c.layer_sizes.find("student");
    if (it == c.layer_sizes.end() || it->second.size() < 5 || it->second.size() > 7)
        throw std::runtime_error("checkpoint has no student policy");
    const auto& v = it->second;
    StudentConfig k{v[0], v[1], v[2], v[3], v[4], v.size() >= 6 ? v[5] : 0, v.size() == 7 ? v[6] : 0};
    auto fv = c.layer_sizes.find("student_view");  // p15q; missing: before it
    k.full_view = fv != c.layer_sizes.end() && !fv->second.empty() && fv->second[0] == 1;
    auto pc = c.layer_sizes.find("student_cams");  // p15p
    if (pc != c.layer_sizes.end()) {
        if (int(pc->second.size()) != 2 * k.cams) throw std::runtime_error("checkpoint: bad student_cams");
        for (int i = 0; i < k.cams; ++i) k.cam_w.push_back(pc->second[size_t(2 * i)]), k.cam_h.push_back(pc->second[size_t(2 * i + 1)]);
    }
    return k;
}

void StudentPolicy::load(const Checkpoint& c) {
    const StudentConfig k = config_from(c);
    if (k.state_dim != cfg_.state_dim || k.cams != cfg_.cams || !k.same_images(cfg_) || k.act_dim != cfg_.act_dim ||
        k.hidden != cfg_.hidden || k.aux_dim != cfg_.aux_dim)
        throw std::runtime_error("StudentPolicy::load: checkpoint sizes do not match this policy");
    std::vector<Tensor*> p, g;
    params(p, g);
    for (size_t i = 0; i < p.size(); ++i) p[i]->upload(c.array("student." + std::to_string(i)));
}

}  // namespace temper
