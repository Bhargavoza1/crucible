#include "temper/vla/vla_policy.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "temper/algos/bc/bc_ops.h"
#include "temper/algos/student/student_ops.h"
#include "temper/nn/activations.h"
#include "temper/nn/channel_affine.h"
#include "temper/nn/conv2d.h"
#include "temper/nn/layernorm.h"
#include "temper/nn/linear.h"
#include "temper/vla/vla_ops.h"

namespace temper {

namespace {

const std::vector<float>& arr(const Checkpoint& c, const std::string& name) { return c.array("vla." + name); }

void upload(Tensor& t, const Checkpoint& c, const std::string& name) {
    const auto& v = arr(c, name);
    if (v.size() != t.size())
        throw std::runtime_error("vla checkpoint: '" + name + "' has " + std::to_string(v.size()) + " numbers, the net needs " +
                                 std::to_string(t.size()));
    t.upload(v);
}

// y = W x + b (W rows x cols, row major), in double
std::vector<double> affine(const std::vector<float>& W, const std::vector<float>& b, const std::vector<float>& x) {
    const size_t rows = b.size(), cols = x.size();
    if (W.size() != rows * cols) throw std::runtime_error("vla checkpoint: a text layer has the wrong size");
    std::vector<double> y(rows);
    for (size_t r = 0; r < rows; ++r) {
        double s = b[r];
        for (size_t k = 0; k < cols; ++k) s += double(W[r * cols + k]) * x[k];
        y[r] = s;
    }
    return y;
}

}  // namespace

VlaConfig VlaPolicy::config_from(const Checkpoint& c) {
    auto it = c.layer_sizes.find("vla");
    if (it == c.layer_sizes.end() || it->second.size() != 7)
        throw std::runtime_error("checkpoint has no VLA (write one with tools/vla_export_temper.py)");
    const auto& v = it->second;
    VlaConfig k;
    k.cams = v[0], k.size = v[1], k.text_dim = v[2], k.chunk = v[3], k.act = v[4], k.state_dim = v[5], k.flow_steps = v[6];
    return k;
}

VlaPolicy::VlaPolicy(const Checkpoint& c, int max_batch)
    : cfg_(config_from(c)), task_(c.task), max_batch_(max_batch) {
    if (cfg_.cams <= 0 || cfg_.size < 36 || cfg_.text_dim <= 0 || cfg_.xdim() <= 0 || cfg_.state_dim <= 0 ||
        cfg_.flow_steps <= 0 || max_batch <= 0)
        throw std::runtime_error("VlaPolicy: bad sizes");
    auto cams = c.layer_sizes.find("vla.cameras");
    if (cams != c.layer_sizes.end()) cameras_ = cams->second;
    if (int(cameras_.size()) != cfg_.cams) throw std::runtime_error("VlaPolicy: the checkpoint's camera list does not match");
    const std::vector<float> text = arr(c, "text");  // a copy: small
    if (int(text.size()) != cfg_.text_dim) throw std::runtime_error("VlaPolicy: the text vector has the wrong size");

    // image encoders (forward only), FiLM from the fixed text vector
    const int S = cfg_.size;
    for (int cam = 0; cam < cfg_.cams; ++cam) {
        const std::string p = "enc." + std::to_string(cam) + ".";
        auto c1 = std::make_unique<Conv2d>(3, S, S, 32, 5, 2, 0, 1);
        auto c2 = std::make_unique<Conv2d>(32, c1->out_height(), c1->out_width(), 64, 3, 2, 0, 1);
        auto c3 = std::make_unique<Conv2d>(64, c2->out_height(), c2->out_width(), 64, 3, 2, 0, 1);
        auto c4 = std::make_unique<Conv2d>(64, c3->out_height(), c3->out_width(), 64, 3, 1, 0, 1);
        Conv2d* convs[4] = {c1.get(), c2.get(), c3.get(), c4.get()};
        const char* names[4] = {"c1", "c2", "c3", "c4"};
        for (int k = 0; k < 4; ++k) {
            upload(convs[k]->W, c, p + names[k] + ".weight");
            upload(convs[k]->b, c, p + names[k] + ".bias");
        }
        const std::vector<double> g = affine(arr(c, p + "film.weight"), arr(c, p + "film.bias"), text);  // 4 x 64
        if (g.size() != 256) throw std::runtime_error("VlaPolicy: FiLM must give 4 x 64 numbers");
        auto film = [&](int which, int HW) {  // which 0: after conv 2, 1: after conv 4
            auto f = std::make_unique<ChannelAffine>(64, HW);
            std::vector<float> sc(64), sh(64);
            for (int i = 0; i < 64; ++i) {
                sc[size_t(i)] = float(1.0 + g[size_t(128 * which + i)]);
                sh[size_t(i)] = float(g[size_t(128 * which + 64 + i)]);
            }
            f->scale.upload(sc);
            f->shift.upload(sh);
            return f;
        };
        const int n1 = c1->out_dim(), n2 = c2->out_dim(), n3 = c3->out_dim(), n4 = c4->out_dim();
        const int hw2 = c2->out_height() * c2->out_width(), hw4 = c4->out_height() * c4->out_width();
        auto e = std::make_unique<Sequential>();
        e->add(std::move(c1));
        e->add(std::make_unique<Relu>(n1));
        e->add(std::move(c2));
        e->add(film(0, hw2));
        e->add(std::make_unique<Relu>(n2));
        e->add(std::move(c3));
        e->add(std::make_unique<Relu>(n3));
        e->add(std::move(c4));
        e->add(film(1, hw4));
        e->add(std::make_unique<Relu>(n4));
        auto fc = std::make_unique<Linear>(n4, kFeature, 1);
        upload(fc->W, c, p + "fc.0.weight");
        upload(fc->b, c, p + "fc.0.bias");
        e->add(std::move(fc));
        auto ln = std::make_unique<LayerNorm>(kFeature);
        upload(ln->gamma, c, p + "fc.1.weight");
        upload(ln->beta, c, p + "fc.1.bias");
        e->add(std::move(ln));
        e->allocate(std::min(max_batch, kEncBatch), false);  // frozen: forward only, in slices
        enc_.push_back(std::move(e));
    }

    // state branch, text branch (a constant row)
    auto sl = std::make_unique<Linear>(cfg_.state_dim, kStateHidden, 1);
    upload(sl->W, c, "state.0.weight");
    upload(sl->b, c, "state.0.bias");
    state_.add(std::move(sl));
    state_.add(std::make_unique<Relu>(kStateHidden));
    state_.allocate(max_batch);
    std::vector<double> tf = affine(arr(c, "text.0.weight"), arr(c, "text.0.bias"), text);
    if (int(tf.size()) != kTextHidden) throw std::runtime_error("VlaPolicy: the text branch must give 128 numbers");
    std::vector<float> tff(tf.size());
    for (size_t i = 0; i < tf.size(); ++i) tff[i] = float(std::max(tf[i], 0.0));
    text_feat_.resize(1, kTextHidden);
    text_feat_.upload(tff);
    mean_.resize(1, cfg_.state_dim);
    std_.resize(1, cfg_.state_dim);
    upload(mean_, c, "mean");
    upload(std_, c, "std");
    cond_dim_ = kFeature * cfg_.cams + kStateHidden + kTextHidden;

    // velocity net (trainable)
    const int dims[5] = {vel_in_dim(), kHidden, kHidden, kHidden, cfg_.xdim()};
    for (int k = 0; k < 4; ++k) {
        auto l = std::make_unique<Linear>(dims[k], dims[k + 1], 1);
        upload(l->W, c, "vel." + std::to_string(2 * k) + ".weight");
        upload(l->b, c, "vel." + std::to_string(2 * k) + ".bias");
        vel_linear_.push_back(l.get());
        vel_.add(std::move(l));
        if (k < 3) vel_.add(std::make_unique<Gelu>(kHidden));
    }
    vel_.allocate(max_batch);

    img_.resize(cfg_.cams * std::min(max_batch, kEncBatch), 3 * S * S);
    st_.resize(max_batch, cfg_.state_dim);
    cond_.resize(max_batch, cond_dim_);
    vin_.resize(max_batch, vel_in_dim());
    x_.resize(max_batch, cfg_.xdim());
    out_.resize(max_batch, cfg_.xdim());
}

const float* VlaPolicy::time_row(int k, int steps) {
    auto key = std::make_pair(k, steps);
    auto it = time_rows_.find(key);
    if (it != time_rows_.end()) return it->second.data();
    // tools/vla_train.py time_features: f = exp(linspace(0, ln 1000, 32)), a = t f, [sin a | cos a]
    const double t = double(k) / double(steps);
    std::vector<float> row(kTime);
    const int n = kTime / 2;
    for (int j = 0; j < n; ++j) {
        const double f = std::exp(std::log(1000.0) * double(j) / double(n - 1));
        row[size_t(j)] = float(std::sin(t * f));
        row[size_t(n + j)] = float(std::cos(t * f));
    }
    Tensor& r = time_rows_[key];
    r.resize(1, kTime);
    r.upload(row);
    return r.data();
}

const float* VlaPolicy::condition(const float* state, const uint8_t* images, int B, cudaStream_t stream) {
    if (B > max_batch_) throw std::runtime_error("VlaPolicy: batch > max_batch");
    const int S = cfg_.size;
    const size_t img_row = size_t(cfg_.cams) * S * S * 3;  // one row of 'images' (uint8)
    for (int b0 = 0; b0 < B; b0 += kEncBatch) {  // the encoders in slices of kEncBatch rows
        const int n = std::min(kEncBatch, B - b0);
        bc::images_to_input(images + size_t(b0) * img_row, n, cfg_.cams, S, S, nullptr, 0, img_.data(), stream);
        const size_t per_cam = size_t(n) * 3 * S * S;
        for (int cam = 0; cam < cfg_.cams; ++cam) {
            const float* f = enc_[size_t(cam)]->forward(img_.data() + cam * per_cam, n, stream);
            bc::copy_columns(f, kFeature, 0, cond_.data() + size_t(b0) * cond_dim_, cond_dim_, cam * kFeature, n,
                             kFeature, stream);
        }
    }
    vla::normalize(state, mean_.data(), std_.data(), st_.data(), B, cfg_.state_dim, stream);
    const float* h = state_.forward(st_.data(), B, stream);
    bc::copy_columns(h, kStateHidden, 0, cond_.data(), cond_dim_, cfg_.cams * kFeature, B, kStateHidden, stream);
    vla::fill_rows(text_feat_.data(), cond_.data(), cond_dim_, cfg_.cams * kFeature + kStateHidden, B, kTextHidden,
                   stream);
    return cond_.data();
}

const float* VlaPolicy::velocity(const float* x, const float* cond, int k, int steps, int B, cudaStream_t stream) {
    if (B > max_batch_) throw std::runtime_error("VlaPolicy: batch > max_batch");
    const int X = cfg_.xdim(), D = vel_in_dim();
    bc::copy_columns(x, X, 0, vin_.data(), D, 0, B, X, stream);
    vla::fill_rows(time_row(k, steps), vin_.data(), D, X, B, kTime, stream);
    bc::copy_columns(cond, cond_dim_, 0, vin_.data(), D, X + kTime, B, cond_dim_, stream);
    return vel_.forward(vin_.data(), B, stream);
}

const float* VlaPolicy::sample(const float* state, const uint8_t* images, const float* noise, int B, int steps,
                               cudaStream_t stream) {
    if (steps <= 0) steps = cfg_.flow_steps;
    const int X = cfg_.xdim();
    const float* cond = condition(state, images, B, stream);
    CUDA_CHECK(cudaMemcpyAsync(x_.data(), noise, size_t(B) * X * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (int k = 0; k < steps; ++k) {
        const float* v = velocity(x_.data(), cond, k, steps, B, stream);
        student::add_scaled(x_.data(), v, B * X, 1.0f / float(steps), stream);
    }
    vla::clamp(x_.data(), out_.data(), B * X, -1.0f, 1.0f, stream);
    return out_.data();
}

size_t VlaPolicy::num_params() {
    std::vector<Tensor*> p, g;
    for (auto& e : enc_) e->params(p, g);
    state_.params(p, g);
    vel_.params(p, g);
    size_t n = 0;
    for (auto* t : p) n += t->size();
    return n + size_t(4 * 64 * cfg_.cams) + size_t(kTextHidden);  // + FiLM and text, folded into constants
}

void VlaPolicy::save_velocity(Checkpoint& c) {
    for (size_t k = 0; k < vel_linear_.size(); ++k) {
        auto* l = static_cast<Linear*>(vel_linear_[k]);
        c.arrays["vla.vel." + std::to_string(2 * k) + ".weight"] = l->W.download();
        c.arrays["vla.vel." + std::to_string(2 * k) + ".bias"] = l->b.download();
    }
}

void VlaPolicy::load_velocity(const Checkpoint& c) {
    for (size_t k = 0; k < vel_linear_.size(); ++k) {
        auto* l = static_cast<Linear*>(vel_linear_[k]);
        upload(l->W, c, "vel." + std::to_string(2 * k) + ".weight");
        upload(l->b, c, "vel." + std::to_string(2 * k) + ".bias");
    }
}

}  // namespace temper
