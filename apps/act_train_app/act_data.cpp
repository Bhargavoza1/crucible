#include "act_train_app/act_data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <random>
#include <stdexcept>

namespace act_train_app {

int Dataset::frames(const EpisodeRef& r) const {
    const auto& e = ep(r);
    return std::min(e.frames, (e.steps + every - 1) / every);
}

size_t Dataset::frames(const std::vector<EpisodeRef>& eps) const {
    size_t n = 0;
    for (const auto& r : eps) n += size_t(frames(r));
    return n;
}

Dataset load_dataset(const std::vector<std::string>& paths, int max_episodes, int val_every, const std::vector<int>& cams,
                     int state, int chunk) {
    if (paths.empty()) throw std::runtime_error("no demo files (--demos a.bin[,b.bin ...])");
    if (val_every <= 0 || chunk <= 0 || state <= 0) throw std::runtime_error("val_every, chunk and state must be > 0");
    Dataset d;
    d.cams = cams;
    d.state = state;
    d.chunk = chunk;
    for (size_t i = 0; i < paths.size(); ++i) {
        forge::DemoIndex x = forge::index_demo_file(paths[i], i == 0 ? max_episodes : 0, state);
        if (x.images.cameras == 0) throw std::runtime_error(paths[i] + ": no camera images (record_app --images true)");
        if (x.images.width != x.images.height) throw std::runtime_error(paths[i] + ": images must be square");
        if (i == 0) {
            d.task = x.task;
            d.size = x.images.width;
            d.every = x.images.every;
            d.all_cams = x.images.cameras;
            d.act = x.act_dim;
        } else if (x.task != d.task || x.images.width != d.size || x.images.every != d.every ||
                   x.images.cameras != d.all_cams || x.act_dim != d.act) {
            throw std::runtime_error(paths[i] + ": another task or other image settings than " + paths[0]);
        }
        for (int e = 0; e < int(x.episodes.size()); ++e) {
            if (!x.episodes[size_t(e)].success || x.episodes[size_t(e)].frames == 0) continue;
            const EpisodeRef r{int(i), e};
            (i == 0 && e % val_every == 0 ? d.val : d.train).push_back(r);
        }
        d.files.push_back(std::move(x));
    }
    if (cams.empty()) throw std::runtime_error("no cameras");
    for (int c : cams)
        if (c < 0 || c >= d.all_cams)
            throw std::runtime_error("camera " + std::to_string(c) + ": the files have cameras 0-" +
                                     std::to_string(d.all_cams - 1));
    if (d.train.empty() || d.val.empty()) throw std::runtime_error("need training and held-out episodes (val_every?)");
    return d;
}

void state_stats(const Dataset& d, bool velocity, int vel_begin, int vel_end, std::vector<float>& mean,
                 std::vector<float>& stdev) {
    const int S = d.state;
    std::vector<double> m(size_t(S), 0.0), v(size_t(S), 0.0);
    double n = 0;
    auto each = [&](auto&& f) {
        for (const auto& r : d.train) {
            const auto& e = d.ep(r);
            const int F = d.frames(r);
            for (int k = 0; k < F; ++k) f(e.obs.data() + size_t(k) * d.every * S);
        }
    };
    each([&](const float* o) {
        for (int c = 0; c < S; ++c) m[size_t(c)] += o[c];
        n += 1;
    });
    for (auto& x : m) x /= n;
    each([&](const float* o) {
        for (int c = 0; c < S; ++c) {
            const double q = o[c] - m[size_t(c)];
            v[size_t(c)] += q * q;
        }
    });
    mean.resize(size_t(S));
    stdev.resize(size_t(S));
    for (int c = 0; c < S; ++c) {
        mean[size_t(c)] = float(m[size_t(c)]);
        stdev[size_t(c)] = float(std::sqrt(v[size_t(c)] / n) + 1e-6);
        if (!velocity && c >= vel_begin && c < vel_end) stdev[size_t(c)] = 1e30f;
    }
}

void unpack(const Dataset& d, const std::vector<EpisodeRef>& eps, int threads, Group& g) {
    const int S = d.state, A = d.act, K = d.chunk, C = int(d.cams.size());
    const size_t fb = d.frame_bytes(), one = size_t(d.size) * d.size * 3, all_fb = one * size_t(d.all_cams);
    std::vector<size_t> off(eps.size() + 1, 0);
    for (size_t i = 0; i < eps.size(); ++i) off[i + 1] = off[i] + size_t(d.frames(eps[i]));
    g.n = off.back();
    g.images.resize(g.n * fb);
    g.state.resize(g.n * size_t(S));
    g.label.resize(g.n * size_t(K) * A);
    threads = std::max(1, std::min(threads, int(eps.size())));
    std::vector<std::exception_ptr> errors(static_cast<size_t>(threads));
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; ++w)
        pool.emplace_back([&, w]() {
            std::vector<std::FILE*> fs(d.files.size(), nullptr);
            try {
                for (size_t i = size_t(w); i < eps.size(); i += size_t(threads)) {
                    const EpisodeRef& r = eps[i];
                    const auto& file = d.files[size_t(r.file)];
                    std::FILE*& f = fs[size_t(r.file)];
                    if (!f) f = std::fopen(file.path.c_str(), "rb");
                    if (!f) throw std::runtime_error("cannot open " + file.path);
                    const auto& e = d.ep(r);
                    const std::vector<uint8_t> raw = forge::read_demo_images(f, file, e);
                    const int F = d.frames(r);
                    for (int k = 0; k < F; ++k) {
                        const size_t row = off[i] + size_t(k);
                        for (int j = 0; j < C; ++j)
                            std::memcpy(g.images.data() + row * fb + size_t(j) * one,
                                        raw.data() + size_t(k) * all_fb + size_t(d.cams[size_t(j)]) * one, one);
                        const int t = k * d.every;
                        std::memcpy(g.state.data() + row * S, e.obs.data() + size_t(t) * S, size_t(S) * sizeof(float));
                        for (int q = 0; q < K; ++q) {
                            const int s = std::min(t + q, e.steps - 1);
                            std::memcpy(g.label.data() + (row * K + size_t(q)) * A, e.expert.data() + size_t(s) * A,
                                        size_t(A) * sizeof(float));
                        }
                    }
                }
            } catch (...) {
                errors[size_t(w)] = std::current_exception();
            }
            for (std::FILE* f : fs)
                if (f) std::fclose(f);
        });
    for (auto& t : pool) t.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
}

Loader::Loader(const Dataset& d, int pool, int threads, uint64_t seed)
    : d_(d), pool_(std::max(1, pool)), threads_(std::max(1, threads)), seed_(seed) {}

Loader::~Loader() { stop(); }

void Loader::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        quit_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(m_);
    quit_ = false;
    ready_.reset();
    done_ = true;
}

void Loader::start_epoch(int epoch) {
    stop();
    std::vector<EpisodeRef> order = d_.train;
    std::mt19937_64 rng(seed_ * 1000003ull + uint64_t(epoch));
    std::shuffle(order.begin(), order.end(), rng);
    {
        std::lock_guard<std::mutex> lk(m_);
        done_ = false;
        error_ = nullptr;
    }
    worker_ = std::thread([this, order = std::move(order)]() {
        try {
            for (size_t g0 = 0; g0 < order.size(); g0 += size_t(pool_)) {
                const std::vector<EpisodeRef> eps(order.begin() + long(g0),
                                                  order.begin() + long(std::min(order.size(), g0 + size_t(pool_))));
                auto grp = std::make_unique<Group>();
                unpack(d_, eps, threads_, *grp);
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return !ready_ || quit_; });
                if (quit_) return;
                ready_ = std::move(grp);
                cv_.notify_all();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(m_);
            error_ = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(m_);
        done_ = true;
        cv_.notify_all();
    });
}

std::unique_ptr<Group> Loader::next() {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [&] { return ready_ || done_; });
    if (error_) std::rethrow_exception(error_);
    std::unique_ptr<Group> g = std::move(ready_);
    cv_.notify_all();
    return g;  // null: the epoch is over
}

}  // namespace act_train_app
