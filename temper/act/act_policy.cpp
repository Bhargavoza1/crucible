#include "temper/act/act_policy.h"

#include <cmath>
#include <random>
#include <stdexcept>

#include "forge/util/cuda_check.h"
#include "temper/act/act_ops.h"
#include "temper/algos/bc/bc_ops.h"
#include "temper/nn/attention.h"
#include "temper/nn/tensor_ops.h"
#include "temper/vla/vla_ops.h"

namespace temper {

namespace {

constexpr int kFeat = ResNet18::kOut;  // 512 backbone channels

void fill_normal(Tensor& t, float stdev, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, stdev);
    std::vector<float> h(t.size());
    for (auto& x : h) x = nd(rng);
    t.upload(h);
}

// DETR's PositionEmbeddingSine(d / 2, temperature 10000, normalize = True) of an h x w
// map: [h w][d], pixel p = i w + j; channels [0, d/2): of y, [d/2, d): of x; within each
// half, channel 2m: sin(v / t_m), 2m + 1: cos(v / t_m), t_m = 10000^(2m / (d/2)),
// v = (row or column + 1) / (h or w + 1e-6) 2 pi.
std::vector<float> sine_2d(int h, int w, int d) {
    const int npf = d / 2;
    const double two_pi = 6.283185307179586;
    std::vector<float> out(size_t(h) * w * d);
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j) {
            const double y = double(i + 1) / (double(h) + 1e-6) * two_pi;
            const double x = double(j + 1) / (double(w) + 1e-6) * two_pi;
            float* row = out.data() + (size_t(i) * w + j) * d;
            for (int k = 0; k < npf; ++k) {
                const double t = std::pow(10000.0, 2.0 * double(k / 2) / double(npf));
                row[k] = float(k % 2 == 0 ? std::sin(y / t) : std::cos(y / t));
                row[npf + k] = float(k % 2 == 0 ? std::sin(x / t) : std::cos(x / t));
            }
        }
    return out;
}

// ACT's get_sinusoid_encoding_table(n, d): row p, column j: p / 10000^(2 (j / 2) / d),
// sin for even j, cos for odd.
std::vector<float> sinusoid_table(int n, int d) {
    std::vector<float> out(size_t(n) * d);
    for (int p = 0; p < n; ++p)
        for (int j = 0; j < d; ++j) {
            const double a = double(p) / std::pow(10000.0, 2.0 * double(j / 2) / double(d));
            out[size_t(p) * d + j] = float(j % 2 == 0 ? std::sin(a) : std::cos(a));
        }
    return out;
}

using Named = std::vector<ActPolicy::NamedTensor>;
void add_linear(Named& n, const std::string& name, Linear& l) {
    n.push_back({name + ".weight", &l.W, &l.dW});
    n.push_back({name + ".bias", &l.b, &l.db});
}
void add_norm(Named& n, const std::string& name, LayerNorm& l) {
    n.push_back({name + ".weight", &l.gamma, &l.dgamma});
    n.push_back({name + ".bias", &l.beta, &l.dbeta});
}
void add_mha(Named& n, const std::string& name, MultiHeadAttention& a) {
    add_linear(n, name + ".q", a.q);
    add_linear(n, name + ".k", a.k);
    add_linear(n, name + ".v", a.v);
    add_linear(n, name + ".o", a.o);
}
void add_encoder(Named& n, const std::string& name, EncoderLayer& e) {
    add_mha(n, name + ".attn", e.attn);
    add_linear(n, name + ".l1", e.l1);
    add_linear(n, name + ".l2", e.l2);
    add_norm(n, name + ".n1", e.n1);
    add_norm(n, name + ".n2", e.n2);
}
void add_decoder(Named& n, const std::string& name, DecoderLayer& e) {
    add_mha(n, name + ".self", e.self_attn);
    add_mha(n, name + ".cross", e.cross_attn);
    add_linear(n, name + ".l1", e.l1);
    add_linear(n, name + ".l2", e.l2);
    add_norm(n, name + ".n1", e.n1);
    add_norm(n, name + ".n2", e.n2);
    add_norm(n, name + ".n3", e.n3);
}

}  // namespace

ActConfig ActConfig::from_sizes(const std::vector<int>& v) {
    if (v.size() != 12) throw std::runtime_error("act config: expected 12 numbers");
    ActConfig k;
    k.cams = v[0], k.size = v[1], k.chunk = v[2], k.act = v[3], k.state_dim = v[4], k.dim = v[5], k.heads = v[6];
    k.ff = v[7], k.enc_layers = v[8], k.dec_layers = v[9], k.cvae_layers = v[10], k.latent = v[11];
    return k;
}

ActConfig ActPolicy::config_from(const Checkpoint& c) {
    auto it = c.layer_sizes.find("act");
    if (it == c.layer_sizes.end()) throw std::runtime_error("checkpoint has no ACT model (act_train_app writes one)");
    return ActConfig::from_sizes(it->second);
}

ActPolicy::ActPolicy(const ActConfig& k, std::vector<int> cameras, std::string task, int max_batch, bool train,
                     uint64_t seed)
    : cfg_(k), cameras_(std::move(cameras)), task_(std::move(task)), max_batch_(max_batch), train_(train) {
    build(seed);
}

ActPolicy::ActPolicy(const Checkpoint& c, int max_batch, bool train)
    : cfg_(config_from(c)), task_(c.task), max_batch_(max_batch), train_(train) {
    auto cams = c.layer_sizes.find("act.cameras");
    if (cams != c.layer_sizes.end()) cameras_ = cams->second;
    build(1);
    for (auto& [name, t, g] : named_) {
        (void)g;
        const auto& v = c.array("act." + name);
        if (v.size() != t->size())
            throw std::runtime_error("act checkpoint: '" + name + "' has " + std::to_string(v.size()) +
                                     " numbers, the model needs " + std::to_string(t->size()));
        t->upload(v);
    }
    backbone_->load(c, "act.backbone.");
    set_state_norm(c.array("act.mean"), c.array("act.std"));
}

ActPolicy::~ActPolicy() = default;

void ActPolicy::build(uint64_t seed) {
    const ActConfig& k = cfg_;
    if (k.cams <= 0 || int(cameras_.size()) != k.cams) throw std::runtime_error("ActPolicy: the camera list must have cams ids");
    if (k.size < 32 || k.chunk <= 0 || k.act <= 0 || k.state_dim <= 0 || k.latent <= 0 || k.ff <= 0)
        throw std::runtime_error("ActPolicy: bad sizes");
    if (k.dim <= 0 || k.heads <= 0 || k.dim % k.heads != 0 || k.dim % 4 != 0)
        throw std::runtime_error("ActPolicy: dim must be a multiple of heads and of 4");
    if (k.enc_layers <= 0 || k.dec_layers <= 0 || k.cvae_layers <= 0) throw std::runtime_error("ActPolicy: layers > 0");
    if (max_batch_ <= 0) throw std::runtime_error("ActPolicy: max_batch > 0");
    const int B = max_batch_, S = k.size, d = k.dim, C = k.cams, L = k.latent;

    backbone_ = std::make_unique<ResNet18>(S, B * C, train_, seed + 1);
    hw_ = backbone_->out_height() * backbone_->out_width();
    T_ = 2 + C * hw_;
    Tc_ = 2 + k.chunk;
    // ImageNet normalization: (x - mean) / std per color
    imagenet_ = std::make_unique<ChannelAffine>(3, S * S);
    const float im_mean[3] = {0.485f, 0.456f, 0.406f}, im_std[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> sc(3), sh(3);
    for (int c = 0; c < 3; ++c) sc[size_t(c)] = 1.0f / im_std[c], sh[size_t(c)] = -im_mean[c] / im_std[c];
    imagenet_->scale.upload(sc);
    imagenet_->shift.upload(sh);

    input_proj_ = std::make_unique<Linear>(kFeat, d, seed + 2);
    state_proj_ = std::make_unique<Linear>(k.state_dim, d, seed + 3);
    latent_out_ = std::make_unique<Linear>(L, d, seed + 4);
    head_ = std::make_unique<Linear>(d, k.act, seed + 5);
    for (int l = 0; l < k.enc_layers; ++l) {
        enc_.push_back(std::make_unique<EncoderLayer>(d, k.heads, k.ff, B, T_, seed + 1000 + 100 * l, train_));
        enc_.back()->xavier(seed + 5000 + 100 * l);
    }
    for (int l = 0; l < k.dec_layers; ++l) {
        dec_.push_back(std::make_unique<DecoderLayer>(d, k.heads, k.ff, B, k.chunk, T_, seed + 2000 + 100 * l, train_));
        dec_.back()->xavier(seed + 6000 + 100 * l);
    }
    dec_norm_ = std::make_unique<LayerNorm>(d);
    extra_pos_.resize(2, d);
    fill_normal(extra_pos_, 1.0f, seed + 7);
    cam_emb_.resize(C, d);
    cam_emb_.upload(std::vector<float>(cam_emb_.size(), 0.0f));
    query_.resize(k.chunk, d);
    fill_normal(query_, 1.0f, seed + 8);

    add_linear(named_, "input_proj", *input_proj_);
    add_linear(named_, "state_proj", *state_proj_);
    add_linear(named_, "latent_out", *latent_out_);
    add_linear(named_, "head", *head_);
    for (int l = 0; l < k.enc_layers; ++l) add_encoder(named_, "enc." + std::to_string(l), *enc_[size_t(l)]);
    for (int l = 0; l < k.dec_layers; ++l) add_decoder(named_, "dec." + std::to_string(l), *dec_[size_t(l)]);
    add_norm(named_, "dec_norm", *dec_norm_);
    named_.push_back({"extra_pos", &extra_pos_, &d_extra_});
    named_.push_back({"cam_embed", &cam_emb_, &d_cam_});
    named_.push_back({"query_embed", &query_, &d_query_});

    mean_h_.assign(size_t(k.state_dim), 0.0f);
    std_h_.assign(size_t(k.state_dim), 1.0f);
    mean_.resize(1, k.state_dim);
    std_.resize(1, k.state_dim);
    mean_.upload(mean_h_);
    std_.upload(std_h_);
    sine_.resize(hw_, d);
    sine_.upload(sine_2d(backbone_->out_height(), backbone_->out_width(), d));
    pos_.resize(T_, d);
    zeros_.resize(B * k.chunk, d);
    zeros_.upload(std::vector<float>(zeros_.size(), 0.0f));

    img_.resize(C * B, 3 * S * S);
    tok512_.resize(B * C * hw_, kFeat);
    proj_.resize(B * C * hw_, d);
    sn_.resize(B, k.state_dim);
    prop_.resize(B, d);
    z_.resize(B, L);
    lat_.resize(B, d);
    src_.resize(B * T_, d);
    hn_.resize(B * k.chunk, d);
    pred_.resize(B * k.chunk, k.act);

    if (train_) {
        cvae_joint_ = std::make_unique<Linear>(k.state_dim, d, seed + 9);
        cvae_action_ = std::make_unique<Linear>(k.act, d, seed + 10);
        cvae_latent_ = std::make_unique<Linear>(d, 2 * L, seed + 11);
        for (int l = 0; l < k.cvae_layers; ++l)  // torch defaults (ACT's build_encoder: no xavier)
            cvae_enc_.push_back(std::make_unique<EncoderLayer>(d, k.heads, k.ff, B, Tc_, seed + 3000 + 100 * l, true));
        cls_.resize(1, d);
        fill_normal(cls_, 1.0f, seed + 12);
        d_cls_.resize(1, d);
        cvae_pos_.resize(Tc_, d);
        cvae_pos_.upload(sinusoid_table(Tc_, d));
        add_linear(named_, "cvae.joint", *cvae_joint_);
        add_linear(named_, "cvae.action", *cvae_action_);
        add_linear(named_, "cvae.latent_proj", *cvae_latent_);
        for (int l = 0; l < k.cvae_layers; ++l) add_encoder(named_, "cvae.enc." + std::to_string(l), *cvae_enc_[size_t(l)]);
        named_.push_back({"cvae.cls", &cls_, &d_cls_});

        cja_.resize(B, d);
        caa_.resize(B * k.chunk, d);
        cvin_.resize(B * Tc_, d);
        first_.resize(B, d);
        ml_.resize(B, 2 * L);

        d_extra_.resize(2, d);
        d_cam_.resize(C, d);
        d_query_.resize(k.chunk, d);
        gh_.resize(B * k.chunk, d);
        gt_.resize(B * k.chunk, d);
        dmem_.resize(B * T_, d);
        dqpos_.resize(B * k.chunk, d);
        dpos_.resize(B * T_, d);
        dpos_sum_.resize(T_, d);
        dlat_.resize(B, d);
        dprop_.resize(B, d);
        dproj_.resize(B * C * hw_, d);
        dtok512_.resize(B * C * hw_, kFeat);
        dfeat_.resize(C * B, kFeat * hw_);
        dz_.resize(B, L);
        dml_.resize(B, 2 * L);
        dfirst_.resize(B, d);
        dcv_.resize(B * Tc_, d);
        dcja_.resize(B, d);
        dcaa_.resize(B * k.chunk, d);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void ActPolicy::load_backbone(const Checkpoint& c) {
    if (!ResNet18::has_weights(c, "resnet."))
        throw std::runtime_error("no ResNet-18 weights in this file (write them with tools/act_export_resnet18.py)");
    backbone_->load(c, "resnet.");
}

void ActPolicy::set_state_norm(const std::vector<float>& mean, const std::vector<float>& stdev) {
    if (int(mean.size()) != cfg_.state_dim || int(stdev.size()) != cfg_.state_dim)
        throw std::runtime_error("ActPolicy: the state's mean / std must have state_dim numbers");
    mean_h_ = mean;
    std_h_ = stdev;
    mean_.upload(mean);
    std_.upload(stdev);
}

void ActPolicy::encode_inputs(const float* state, const uint8_t* images, const int* shifts, int pad, int B,
                              cudaStream_t s) {
    if (B <= 0 || B > max_batch_) throw std::runtime_error("ActPolicy: batch must be 1 .. max_batch");
    const int C = cfg_.cams, S = cfg_.size;
    bc::images_to_input(images, B, C, S, S, shifts, pad, img_.data(), s);  // [cams B][3 S S] in [0, 1]
    imagenet_->forward(img_.data(), img_.data(), C * B, s);                // in place (elementwise)
    const float* feat = backbone_->forward(img_.data(), C * B, s);
    act::maps_to_tokens(feat, tok512_.data(), B, C, kFeat, hw_, s);
    input_proj_->forward(tok512_.data(), proj_.data(), B * C * hw_, s);
    vla::normalize(state, mean_.data(), std_.data(), sn_.data(), B, cfg_.state_dim, s);
    state_proj_->forward(sn_.data(), prop_.data(), B, s);
}

// src = [latent, state, image tokens]; the encoder, the decoder, the head. z_ is set.
const float* ActPolicy::run_transformer(int B, cudaStream_t s) {
    const int d = cfg_.dim, C = cfg_.cams, K = cfg_.chunk;
    latent_out_->forward(z_.data(), lat_.data(), B, s);
    act::copy_tokens(lat_.data(), 1, 0, src_.data(), T_, 0, 1, B, d, s);
    act::copy_tokens(prop_.data(), 1, 0, src_.data(), T_, 1, 1, B, d, s);
    act::copy_tokens(proj_.data(), C * hw_, 0, src_.data(), T_, 2, C * hw_, B, d, s);
    act::build_positions(extra_pos_.data(), sine_.data(), cam_emb_.data(), pos_.data(), C, hw_, d, s);
    const float* x = src_.data();
    for (auto& e : enc_) x = e->forward(x, pos_.data(), B, T_, s);
    const float* t = zeros_.data();
    for (auto& e : dec_) t = e->forward(t, query_.data(), x, pos_.data(), B, K, T_, s);
    dec_norm_->forward(t, hn_.data(), B * K, s);
    head_->forward(hn_.data(), pred_.data(), B * K, s);
    return pred_.data();
}

const float* ActPolicy::forward_train(const float* state, const uint8_t* images, const int* shifts, int pad,
                                      const float* actions, const float* eps, int B, float* kl_sum, cudaStream_t s) {
    if (!train_) throw std::runtime_error("ActPolicy: built for running only (train = false)");
    const int d = cfg_.dim, K = cfg_.chunk, L = cfg_.latent;
    encode_inputs(state, images, shifts, pad, B, s);
    // CVAE encoder: [cls, state, the expert chunk] -> (mu, log var) -> z
    cvae_joint_->forward(sn_.data(), cja_.data(), B, s);
    cvae_action_->forward(actions, caa_.data(), B * K, s);
    act::fill_token(cls_.data(), cvin_.data(), Tc_, 0, B, d, s);
    act::copy_tokens(cja_.data(), 1, 0, cvin_.data(), Tc_, 1, 1, B, d, s);
    act::copy_tokens(caa_.data(), K, 0, cvin_.data(), Tc_, 2, K, B, d, s);
    const float* x = cvin_.data();
    for (auto& e : cvae_enc_) x = e->forward(x, cvae_pos_.data(), B, Tc_, s);
    act::copy_tokens(x, Tc_, 0, first_.data(), 1, 0, 1, B, d, s);
    cvae_latent_->forward(first_.data(), ml_.data(), B, s);
    act::latent_sample(ml_.data(), eps, z_.data(), kl_sum, B, L, s);
    eps_ = eps;
    last_B_ = B;
    last_train_ = true;
    return run_transformer(B, s);
}

const float* ActPolicy::predict(const float* state, const uint8_t* images, int B, cudaStream_t s) {
    encode_inputs(state, images, nullptr, 0, B, s);
    ops::fill(z_.data(), 0.0f, size_t(B) * cfg_.latent, s);
    last_B_ = B;
    last_train_ = false;
    return run_transformer(B, s);
}

void ActPolicy::backward(const float* dpred, float kl_weight, cudaStream_t s) {
    if (!train_ || !last_train_) throw std::runtime_error("ActPolicy: backward needs a forward_train first");
    const int B = last_B_, d = cfg_.dim, C = cfg_.cams, K = cfg_.chunk, L = cfg_.latent;
    head_->backward(dpred, gh_.data(), B * K, s);
    dec_norm_->backward(gh_.data(), gt_.data(), B * K, s);
    ops::fill(dmem_.data(), 0.0f, size_t(B) * T_ * d, s);
    ops::fill(dqpos_.data(), 0.0f, size_t(B) * K * d, s);
    ops::fill(dpos_.data(), 0.0f, size_t(B) * T_ * d, s);
    const float* g = gt_.data();
    for (size_t l = dec_.size(); l-- > 0;) g = dec_[l]->backward(g, l > 0, dqpos_.data(), dmem_.data(), dpos_.data(), s);
    g = dmem_.data();
    for (size_t l = enc_.size(); l-- > 0;) g = enc_[l]->backward(g, dpos_.data(), s);
    // g: d src [B][T][d]; the positions' and queries' gradients (summed over the batch)
    ops::sum_rows(dpos_.data(), dpos_sum_.data(), B, size_t(T_) * d, s);
    act::position_grads(dpos_sum_.data(), d_extra_.data(), d_cam_.data(), C, hw_, d, s);
    ops::sum_rows(dqpos_.data(), d_query_.data(), B, size_t(K) * d, s);
    act::copy_tokens(g, T_, 0, dlat_.data(), 1, 0, 1, B, d, s);
    act::copy_tokens(g, T_, 1, dprop_.data(), 1, 0, 1, B, d, s);
    act::copy_tokens(g, T_, 2, dproj_.data(), C * hw_, 0, C * hw_, B, d, s);
    // latent -> CVAE encoder
    latent_out_->backward(dlat_.data(), dz_.data(), B, s);
    act::latent_backward(ml_.data(), eps_, dz_.data(), kl_weight, dml_.data(), B, L, s);
    cvae_latent_->backward(dml_.data(), dfirst_.data(), B, s);
    ops::fill(dcv_.data(), 0.0f, size_t(B) * Tc_ * d, s);
    act::copy_tokens(dfirst_.data(), 1, 0, dcv_.data(), Tc_, 0, 1, B, d, s);
    const float* gc = dcv_.data();
    for (size_t l = cvae_enc_.size(); l-- > 0;) gc = cvae_enc_[l]->backward(gc, nullptr, s);
    act::copy_tokens(gc, Tc_, 0, dfirst_.data(), 1, 0, 1, B, d, s);
    ops::sum_rows(dfirst_.data(), d_cls_.data(), B, size_t(d), s);
    act::copy_tokens(gc, Tc_, 1, dcja_.data(), 1, 0, 1, B, d, s);
    cvae_joint_->backward(dcja_.data(), nullptr, B, s);
    act::copy_tokens(gc, Tc_, 2, dcaa_.data(), K, 0, K, B, d, s);
    cvae_action_->backward(dcaa_.data(), nullptr, B * K, s);
    // state token, image tokens -> backbone
    state_proj_->backward(dprop_.data(), nullptr, B, s);
    input_proj_->backward(dproj_.data(), train_backbone_ ? dtok512_.data() : nullptr, B * C * hw_, s);
    if (train_backbone_) {
        act::maps_from_tokens(dtok512_.data(), dfeat_.data(), B, C, kFeat, hw_, s);
        backbone_->backward(dfeat_.data(), s);
    }
}

void ActPolicy::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    if (!train_) throw std::runtime_error("ActPolicy: no gradients (train = false)");
    input_proj_->params(p, g);
    state_proj_->params(p, g);
    latent_out_->params(p, g);
    head_->params(p, g);
    for (auto& e : enc_) e->params(p, g);
    for (auto& e : dec_) e->params(p, g);
    dec_norm_->params(p, g);
    p.push_back(&extra_pos_);
    g.push_back(&d_extra_);
    p.push_back(&cam_emb_);
    g.push_back(&d_cam_);
    p.push_back(&query_);
    g.push_back(&d_query_);
    cvae_joint_->params(p, g);
    cvae_action_->params(p, g);
    cvae_latent_->params(p, g);
    for (auto& e : cvae_enc_) e->params(p, g);
    p.push_back(&cls_);
    g.push_back(&d_cls_);
}

void ActPolicy::backbone_params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) { backbone_->params(p, g); }

size_t ActPolicy::num_params() {
    size_t n = 0;
    for (auto& x : named_) n += x.p->size();
    std::vector<Tensor*> p, g;
    backbone_->params(p, g);
    for (auto* t : p) n += t->size();
    return n;
}

void ActPolicy::save(Checkpoint& c) const {
    c.algo = "act";
    c.task = task_;
    c.obs_dim = cfg_.state_dim;
    c.act_dim = cfg_.act;
    c.layer_sizes["act"] = cfg_.to_sizes();
    c.layer_sizes["act.cameras"] = cameras_;
    for (const auto& x : named_) c.arrays["act." + x.name] = x.p->download();
    backbone_->save(c, "act.backbone.");
    c.arrays["act.mean"] = mean_h_;
    c.arrays["act.std"] = std_h_;
}

void ActPolicy::save_grads(Checkpoint& c) const {
    if (!train_) throw std::runtime_error("ActPolicy: no gradients (train = false)");
    for (const auto& x : named_) c.arrays["grad." + x.name] = x.g->download();
    backbone_->save_grads(c, "grad.backbone.");
}

}  // namespace temper
