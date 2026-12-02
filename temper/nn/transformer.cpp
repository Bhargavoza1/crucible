#include "temper/nn/transformer.h"

#include <cmath>
#include <stdexcept>

#include "temper/nn/tensor_ops.h"

namespace temper {

namespace {

void xavier_linear(Linear& l, uint64_t seed) {
    fill_uniform(l.W, std::sqrt(6.0f / float(l.in_dim() + l.out_dim())), seed);
}

}  // namespace

// ---- encoder layer ----------------------------------------------------------------------

EncoderLayer::EncoderLayer(int d, int heads, int ff, int max_batch, int max_t, uint64_t seed, bool train)
    : attn(d, heads, max_batch, max_t, max_t, seed, train), l1(d, ff, seed + 101), l2(ff, d, seed + 102), n1(d), n2(d),
      d_(d), ff_(ff), relu_(ff) {
    const int R = max_batch * max_t;
    for (Tensor* t : {&xp_, &r1_, &x1_, &f_, &r2_, &y_}) t->resize(R, d);
    for (Tensor* t : {&h_, &hr_}) t->resize(R, ff);
    if (train) {
        for (Tensor* t : {&g1_, &g2_, &gq_, &gk_, &gv_, &dx_}) t->resize(R, d);
        for (Tensor* t : {&ghr_, &gh_}) t->resize(R, ff);
    }
}

void EncoderLayer::xavier(uint64_t seed) {
    attn.xavier(seed);
    xavier_linear(l1, seed + 11);
    xavier_linear(l2, seed + 12);
}

const float* EncoderLayer::forward(const float* x, const float* pos, int B, int T, cudaStream_t s) {
    rows_ = B * T;
    if (size_t(rows_) * d_ > xp_.size()) throw std::runtime_error("EncoderLayer: more rows than allocated");
    ops::add_row(x, pos, xp_.data(), B, size_t(T) * d_, s);
    const float* a = attn.forward(xp_.data(), xp_.data(), x, B, T, T, s);
    ops::add(x, a, r1_.data(), size_t(rows_) * d_, s);
    n1.forward(r1_.data(), x1_.data(), rows_, s);
    l1.forward(x1_.data(), h_.data(), rows_, s);
    relu_.forward(h_.data(), hr_.data(), rows_, s);
    l2.forward(hr_.data(), f_.data(), rows_, s);
    ops::add(x1_.data(), f_.data(), r2_.data(), size_t(rows_) * d_, s);
    n2.forward(r2_.data(), y_.data(), rows_, s);
    return y_.data();
}

const float* EncoderLayer::backward(const float* dy, float* dpos_acc, cudaStream_t s) {
    if (rows_ == 0) throw std::runtime_error("EncoderLayer: backward before forward");
    if (dx_.size() == 0) throw std::runtime_error("EncoderLayer: built forward only (train = false)");
    const size_t n = size_t(rows_) * d_;
    n2.backward(dy, g2_.data(), rows_, s);                // d r2
    l2.backward(g2_.data(), ghr_.data(), rows_, s);       // FFN
    relu_.backward(ghr_.data(), gh_.data(), rows_, s);
    l1.backward(gh_.data(), g1_.data(), rows_, s);
    ops::add_to(g1_.data(), g2_.data(), n, s);            // d x1 = residual + FFN path
    n1.backward(g1_.data(), g2_.data(), rows_, s);        // d r1 (= d a = d x residual)
    attn.backward(g2_.data(), gq_.data(), gk_.data(), gv_.data(), s);
    ops::add(g2_.data(), gv_.data(), dx_.data(), n, s);
    ops::add_to(gq_.data(), gk_.data(), n, s);            // d (x + pos)
    ops::add_to(dx_.data(), gq_.data(), n, s);
    if (dpos_acc) ops::add_to(dpos_acc, gq_.data(), n, s);
    return dx_.data();
}

void EncoderLayer::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    attn.params(p, g);
    l1.params(p, g);
    l2.params(p, g);
    n1.params(p, g);
    n2.params(p, g);
}

// ---- decoder layer ----------------------------------------------------------------------

DecoderLayer::DecoderLayer(int d, int heads, int ff, int max_batch, int max_tq, int max_tk, uint64_t seed, bool train)
    : self_attn(d, heads, max_batch, max_tq, max_tq, seed, train),
      cross_attn(d, heads, max_batch, max_tq, max_tk, seed + 50, train), l1(d, ff, seed + 101), l2(ff, d, seed + 102),
      n1(d), n2(d), n3(d), d_(d), ff_(ff), relu_(ff) {
    const int RQ = max_batch * max_tq, RK = max_batch * max_tk;
    for (Tensor* t : {&tp_, &r1_, &t1_, &t1p_, &r2_, &t2_, &f_, &r3_, &y_}) t->resize(RQ, d);
    for (Tensor* t : {&h_, &hr_}) t->resize(RQ, ff);
    mp_.resize(RK, d);
    if (train) {
        for (Tensor* t : {&ga_, &gb_, &gc_, &g3_, &gq_, &gk_, &gv_, &dt_}) t->resize(RQ, d);
        for (Tensor* t : {&ghr_, &gh_}) t->resize(RQ, ff);
        for (Tensor* t : {&gmk_, &gmv_}) t->resize(RK, d);
    }
}

void DecoderLayer::xavier(uint64_t seed) {
    self_attn.xavier(seed);
    cross_attn.xavier(seed + 50);
    xavier_linear(l1, seed + 11);
    xavier_linear(l2, seed + 12);
}

const float* DecoderLayer::forward(const float* t, const float* qpos, const float* mem, const float* mpos, int B,
                                   int Tq, int Tk, cudaStream_t s) {
    rq_ = B * Tq, rk_ = B * Tk;
    if (size_t(rq_) * d_ > tp_.size() || size_t(rk_) * d_ > mp_.size())
        throw std::runtime_error("DecoderLayer: more rows than allocated");
    const size_t nq = size_t(rq_) * d_;
    ops::add_row(t, qpos, tp_.data(), B, size_t(Tq) * d_, s);
    const float* a = self_attn.forward(tp_.data(), tp_.data(), t, B, Tq, Tq, s);
    ops::add(t, a, r1_.data(), nq, s);
    n1.forward(r1_.data(), t1_.data(), rq_, s);
    ops::add_row(t1_.data(), qpos, t1p_.data(), B, size_t(Tq) * d_, s);
    ops::add_row(mem, mpos, mp_.data(), B, size_t(Tk) * d_, s);
    const float* c = cross_attn.forward(t1p_.data(), mp_.data(), mem, B, Tq, Tk, s);
    ops::add(t1_.data(), c, r2_.data(), nq, s);
    n2.forward(r2_.data(), t2_.data(), rq_, s);
    l1.forward(t2_.data(), h_.data(), rq_, s);
    relu_.forward(h_.data(), hr_.data(), rq_, s);
    l2.forward(hr_.data(), f_.data(), rq_, s);
    ops::add(t2_.data(), f_.data(), r3_.data(), nq, s);
    n3.forward(r3_.data(), y_.data(), rq_, s);
    return y_.data();
}

const float* DecoderLayer::backward(const float* dy, bool need_dt, float* dqpos_acc, float* dmem_acc,
                                    float* dmpos_acc, cudaStream_t s) {
    if (rq_ == 0) throw std::runtime_error("DecoderLayer: backward before forward");
    if (dt_.size() == 0) throw std::runtime_error("DecoderLayer: built forward only (train = false)");
    const size_t nq = size_t(rq_) * d_, nk = size_t(rk_) * d_;
    n3.backward(dy, g3_.data(), rq_, s);                   // d r3
    l2.backward(g3_.data(), ghr_.data(), rq_, s);
    relu_.backward(ghr_.data(), gh_.data(), rq_, s);
    l1.backward(gh_.data(), ga_.data(), rq_, s);
    ops::add_to(ga_.data(), g3_.data(), nq, s);            // d t2
    n2.backward(ga_.data(), gb_.data(), rq_, s);           // d r2 (= d c = d t1 residual)
    cross_attn.backward(gb_.data(), gq_.data(), gmk_.data(), gmv_.data(), s);
    ops::add_to(gb_.data(), gq_.data(), nq, s);            // d t1 = residual + d (t1 + qpos)
    if (dqpos_acc) ops::add_to(dqpos_acc, gq_.data(), nq, s);
    if (dmem_acc) {
        ops::add_to(dmem_acc, gmk_.data(), nk, s);
        ops::add_to(dmem_acc, gmv_.data(), nk, s);
    }
    if (dmpos_acc) ops::add_to(dmpos_acc, gmk_.data(), nk, s);
    n1.backward(gb_.data(), gc_.data(), rq_, s);           // d r1 (= d a = d t residual)
    self_attn.backward(gc_.data(), gq_.data(), gk_.data(), gv_.data(), s);
    ops::add_to(gq_.data(), gk_.data(), nq, s);            // d (t + qpos)
    if (dqpos_acc) ops::add_to(dqpos_acc, gq_.data(), nq, s);
    if (!need_dt) return nullptr;
    ops::add(gc_.data(), gv_.data(), dt_.data(), nq, s);
    ops::add_to(dt_.data(), gq_.data(), nq, s);
    return dt_.data();
}

void DecoderLayer::params(std::vector<Tensor*>& p, std::vector<Tensor*>& g) {
    self_attn.params(p, g);
    cross_attn.params(p, g);
    l1.params(p, g);
    l2.params(p, g);
    n1.params(p, g);
    n2.params(p, g);
    n3.params(p, g);
}

}  // namespace temper
