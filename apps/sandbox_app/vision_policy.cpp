#include "vision_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

#include "common/vision_task.h"
#ifdef CRUCIBLE_HAS_STUDENT
#include <cuda_runtime.h>

#include "forge/util/cuda_check.h"
#include "common/student_sizes.h"
#include "forge/util/device_buffer.h"
#include "temper/algos/student/student_policy.h"
#include "temper/common/checkpoint.h"
#include "temper/act/act_policy.h"
#include "temper/vla/vla_policy.h"
#endif
#ifdef CRUCIBLE_HAS_ORT
#include "../vla_eval_app/vla_model.h"
#endif

namespace sandbox {

namespace {

using pipeline::VisionTask;

// Shared: one clock for all envs, as rl_finetune_app and dagger_app run the policy: every
// exec steps all envs decide (one render for all). An env whose episode starts
// between two decisions holds still with the gripper open until the next one (rl_finetune_app
// does the same), and starts it with an empty memory. (Per-env clocks drifted apart
// after the resets and rendered every step: 3x the camera work.)
class ChunkPolicy : public VisionPolicy {
public:
    // task: its actions per step (VisionTask::act), cameras and hold-still action; the
    // images: every camera's render size (task.image_sizes(); p15p)
    ChunkPolicy(const forge::RobotModel& m, int n, const pipeline::ImageSizes& sizes, int chunk, int exec,
                const VisionTask& task)
        : task_(task), n_(n), chunk_(chunk), exec_(exec), act_(task.act), wait_(n, 0), fresh_(n, 1),
          plan_(size_t(n) * chunk * task.act, 0.0f), sizes_(sizes), rig_(task.make_rig(m, n, sizes)) {
        if (exec < 1 || exec > chunk) throw std::runtime_error("exec must be 1 .. the chunk length");
    }
    // a VLA's or ACT's images: square, all cameras size x size
    static pipeline::ImageSizes square_sizes(const VisionTask& task, int size) {
        if (!task.square())
            throw std::runtime_error("this policy takes square images; " + task.name +
                                     "'s cameras are not square (their real shapes): use a student");
        return task.image_sizes(size);
    }
    // k >= 0: ACT's temporal ensembling (as vla_eval_app --ensemble): every env plans at every
    // step; its action is the weighted mean of its plans' actions for this step over the
    // last chunk steps of its episode, weight exp(-k i), i = 0 for the oldest plan.
    void set_ensemble(float k) {
        ensemble_ = k;
        if (k >= 0.0f) {
            hist_.assign(size_t(chunk_) * n_ * chunk_ * act_, 0.0f);
            age_.assign(size_t(n_), 0);
        }
    }
    void act(const forge::Env::HostCopy& h, const std::vector<char>& new_episode, float* actions) override {
        rig_->note_step(h);  // p15q: a new look per episode
        if (ensemble_ >= 0.0f) {
            act_ensemble(h, new_episode, actions);
            return;
        }
        for (int e = 0; e < n_; ++e)
            if (new_episode[e]) fresh_[e] = 1, wait_[e] = step_ != 0;  // a new episode waits for the next decision
        if (step_ == 0) {
            rig_->render(h, task_.obs);
            const std::vector<char> all(n_, 1);
            plan(h, fresh_, all);
            for (int e = 0; e < n_; ++e) fresh_[e] = 0, wait_[e] = 0;
        }
        for (int e = 0; e < n_; ++e) {
            float* out = actions + size_t(e) * act_;
            if (wait_[e]) {  // the task's hold-still action (OpenArm: every arm still, gripper open)
                task_.hold_still(out);
            } else {
                const float* a = plan_.data() + (size_t(e) * chunk_ + step_) * act_;
                std::copy(a, a + act_, out);
            }
        }
        step_ = (step_ + 1) % exec_;
    }

protected:
    // Fill plan_ rows (chunk x act) of the envs with decide[e]; the rig has rendered.
    virtual void plan(const forge::Env::HostCopy& h, const std::vector<char>& new_episode,
                      const std::vector<char>& decide) = 0;
    const flux::BatchCamera& cams() const { return rig_->camera(); }
    const pipeline::CameraRig& rig() const { return *rig_; }
    const VisionTask& task_;
    int n_, chunk_, exec_, act_, step_ = 0;
    std::vector<char> wait_, fresh_;  // waiting for the next decision; starts an episode at it
    std::vector<float> plan_;
    pipeline::ImageSizes sizes_;  // every camera's render size
    float ensemble_ = -1.0f;

private:
    void act_ensemble(const forge::Env::HostCopy& h, const std::vector<char>& new_episode, float* actions) {
        rig_->render(h, task_.obs);
        const std::vector<char> all(n_, 1);
        plan(h, new_episode, all);
        const size_t row = size_t(chunk_) * act_;
        for (int e = 0; e < n_; ++e) {
            if (new_episode[e]) age_[size_t(e)] = 0;  // a new episode: no earlier plans
            const int t = age_[size_t(e)], s0 = std::max(0, t - chunk_ + 1);
            std::copy(plan_.begin() + e * row, plan_.begin() + (e + 1) * row,
                      hist_.begin() + (size_t(t % chunk_) * n_ + size_t(e)) * row);
            for (int a = 0; a < act_; ++a) {
                double num = 0.0, den = 0.0;
                for (int sp = s0; sp <= t; ++sp) {
                    const double w = std::exp(-double(ensemble_) * double(sp - s0));
                    num += w * hist_[(size_t(sp % chunk_) * n_ + size_t(e)) * row + size_t(t - sp) * act_ + a];
                    den += w;
                }
                actions[size_t(e) * act_ + a] = float(num / den);
            }
            ++age_[size_t(e)];
        }
    }
    std::vector<float> hist_;  // [chunk][n][chunk][act]: each env's plans of its last chunk steps
    std::vector<int> age_;     // steps into each env's episode
    std::unique_ptr<pipeline::CameraRig> rig_;
};

#ifdef CRUCIBLE_HAS_STUDENT
class StudentPolicy : public ChunkPolicy {
public:
    // the task's state (obs 0 .. VisionTask::state - 1) and actions (VisionTask::act per step)
    StudentPolicy(const forge::RobotModel& m, int n, const temper::Checkpoint& k, const temper::StudentConfig& sc,
                  std::vector<int> cams, int exec, std::string path, const VisionTask& task)
        : ChunkPolicy(m, n, task.image_sizes(pipeline::render_width_for(task, sc, cams, path), true),
                      sc.act_dim / task.act, exec, task),
          state_(task.state),
          obs_dim_(task.obs),
          cfg_(sc),
          cams_(std::move(cams)), path_(std::move(path)), pol_(sc, n, 1), mean_(k.array("state_mean")),
          std_(k.array("state_std")) {
        if (sc.state_dim != state_ || sc.act_dim % act_ != 0 || int(mean_.size()) != state_)
            throw std::runtime_error(path_ + ": the student's state or action size does not fit its task");
        pol_.load(k);
        CUDA_CHECK(cudaStreamCreate(&stream_));
        full_.resize(sizes_.max_bytes());
        simg_.resize(size_t(n) * sc.frame_bytes());
        st_.resize(size_t(n) * state_);
        out_.resize(size_t(n) * sc.act_dim);
        dimg_.resize(simg_.size());
        dst_.resize(st_.size());
        hid_.resize(size_t(n) * sc.hidden);
        CUDA_CHECK(cudaMemset(hid_.data(), 0, hid_.size() * sizeof(float)));
    }
    ~StudentPolicy() override { cudaStreamDestroy(stream_); }
    std::string describe() const override {
        std::string c;
        for (int k : cams_) c += (c.empty() ? "" : ",") + std::to_string(k);
        return "student " + path_ + " (CNN + GRU " + std::to_string(cfg_.hidden) + ", cameras " + c + " at " +
               pipeline::student_images(cfg_).text() + ", chunk " + std::to_string(chunk_) +
               ", runs " + std::to_string(exec_) + " of each)";
    }

protected:
    void plan(const forge::Env::HostCopy& h, const std::vector<char>& new_episode,
              const std::vector<char>& decide) override {
        const int C = int(cams_.size());
        const size_t frame = cfg_.frame_bytes();
        for (int e = 0; e < n_; ++e)
            for (int j = 0; j < C; ++j) {  // each camera's image in turn (p15p: each its own size)
                const int k = cams_[size_t(j)];
                cams().copy_rgb(e, k, full_.data());
                uint8_t* o = simg_.data() + size_t(e) * frame + cfg_.cam_offset(j);
                pipeline::halve(full_.data(), sizes_.w[size_t(k)], sizes_.h[size_t(k)], o);
                rig().finish(e, k, o, cfg_.w_of(j), cfg_.h_of(j));  // p15q: the camera's effects
            }
        for (int e = 0; e < n_; ++e)
            for (int j = 0; j < state_; ++j)
                st_[size_t(e) * state_ + j] = (h.obs[size_t(e) * obs_dim_ + j] - mean_[j]) / std_[j];
        const size_t H = size_t(cfg_.hidden);
        for (int e = 0; e < n_; ++e)  // a new episode starts with an empty memory
            if (new_episode[e]) CUDA_CHECK(cudaMemsetAsync(hid_.data() + e * H, 0, H * sizeof(float), stream_));
        CUDA_CHECK(cudaMemcpyAsync(dimg_.data(), simg_.data(), simg_.size(), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dst_.data(), st_.data(), st_.size() * 4, cudaMemcpyHostToDevice, stream_));
        const float* y = pol_.forward(dst_.data(), dimg_.data(), nullptr, nullptr, hid_.data(), 1, n_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(out_.data(), y, out_.size() * 4, cudaMemcpyDeviceToHost, stream_));
        for (int e = 0; e < n_; ++e)  // only the deciding envs' memory moves on
            if (decide[e])
                CUDA_CHECK(cudaMemcpyAsync(hid_.data() + e * H, pol_.last_hidden() + e * H, H * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const size_t row = size_t(chunk_) * act_;
        for (int e = 0; e < n_; ++e)
            if (decide[e]) std::copy(out_.begin() + e * row, out_.begin() + (e + 1) * row, plan_.begin() + e * row);
    }

private:
    int state_, obs_dim_;
    temper::StudentConfig cfg_;
    std::vector<int> cams_;
    std::string path_;
    temper::StudentPolicy pol_;
    std::vector<float> mean_, std_, st_, out_;
    std::vector<uint8_t> full_, simg_;
    forge::DeviceBuffer<uint8_t> dimg_;
    forge::DeviceBuffer<float> dst_, hid_;
    cudaStream_t stream_ = nullptr;
};
#endif

#ifdef CRUCIBLE_HAS_STUDENT
// The VLA on temper (Phase 12): a .vla checkpoint (tools/vla_export_temper.py, or
// vla_rl_finetune_app's RL fine-tuned one) sampled on the GPU by temper::VlaPolicy, as
// vla_eval_app --vla. Cameras, instruction and task come from the checkpoint.
class TemperVlaPolicy : public ChunkPolicy {
public:
    TemperVlaPolicy(const forge::RobotModel& m, int n, const temper::Checkpoint& c, const temper::VlaConfig& k,
                    int exec, std::string path, const VisionTask& task, bool zero_noise, int flow_steps)
        : ChunkPolicy(m, n, square_sizes(task, k.size), k.chunk, exec, task), net_(c, n), path_(std::move(path)), obs_dim_(task.obs),
          zero_noise_(zero_noise), steps_(flow_steps > 0 ? flow_steps : k.flow_steps) {
        for (int cam : net_.cameras())
            if (cam < 0 || cam >= task.cameras) throw std::runtime_error(path_ + ": a camera id the task does not have");
        CUDA_CHECK(cudaStreamCreate(&stream_));
        const int C = int(net_.cameras().size());
        const size_t one = size_t(k.size) * k.size * 3;
        img_.resize(size_t(n) * C * one);
        st_.resize(size_t(n) * k.state_dim);
        noise_.assign(size_t(n) * k.xdim(), 0.0f);  // zero_noise: stays 0
        out_.resize(noise_.size());
        dimg_.resize(img_.size());
        dst_.resize(st_.size());
        dnoise_.resize(noise_.size());
    }
    ~TemperVlaPolicy() override { cudaStreamDestroy(stream_); }
    std::string describe() const override {
        const temper::VlaConfig& k = net_.config();
        return "VLA " + path_ + " (temper, " + std::to_string(k.cams) + " cameras " + std::to_string(k.size) + "x" +
               std::to_string(k.size) + ", chunk " + std::to_string(chunk_) + ", runs " + std::to_string(exec_) +
               " of each, " + std::to_string(steps_) + " flow steps, " + (zero_noise_ ? "zero" : "fresh") + " noise)";
    }

protected:
    void plan(const forge::Env::HostCopy& h, const std::vector<char>&, const std::vector<char>& decide) override {
        const temper::VlaConfig& k = net_.config();
        const std::vector<int>& cam_ids = net_.cameras();
        const int C = int(cam_ids.size()), S = k.state_dim;
        const size_t one = size_t(k.size) * k.size * 3;
        for (int e = 0; e < n_; ++e)
            for (int j = 0; j < C; ++j) cams().copy_rgb(e, cam_ids[j], img_.data() + (size_t(e) * C + j) * one);
        for (int e = 0; e < n_; ++e)  // the state: obs 0 .. S-1 (raw; normalized in the net)
            std::copy(h.obs.begin() + size_t(e) * obs_dim_, h.obs.begin() + size_t(e) * obs_dim_ + S,
                      st_.begin() + size_t(e) * S);
        if (!zero_noise_)
            for (auto& z : noise_) z = gauss_(rng_);
        CUDA_CHECK(cudaMemcpyAsync(dimg_.data(), img_.data(), img_.size(), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dst_.data(), st_.data(), st_.size() * 4, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dnoise_.data(), noise_.data(), noise_.size() * 4, cudaMemcpyHostToDevice, stream_));
        const float* y = net_.sample(dst_.data(), dimg_.data(), dnoise_.data(), n_, steps_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(out_.data(), y, out_.size() * 4, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const size_t row = size_t(chunk_) * act_;
        for (int e = 0; e < n_; ++e)
            if (decide[e]) std::copy(out_.begin() + e * row, out_.begin() + (e + 1) * row, plan_.begin() + e * row);
    }

private:
    temper::VlaPolicy net_;
    std::string path_;
    int obs_dim_;
    bool zero_noise_;
    int steps_;
    cudaStream_t stream_ = nullptr;
    std::vector<uint8_t> img_;
    std::vector<float> st_, noise_, out_;
    forge::DeviceBuffer<uint8_t> dimg_;
    forge::DeviceBuffer<float> dst_, dnoise_;
    std::mt19937_64 rng_{1};
    std::normal_distribution<float> gauss_{0.0f, 1.0f};
};
#endif

#ifdef CRUCIBLE_HAS_STUDENT
// ACT on temper (Phase 13): act_train_app's checkpoint, run by temper::ActPolicy (z = 0),
// as vla_eval_app --act. Cameras and task come from the checkpoint.
class TemperActPolicy : public ChunkPolicy {
public:
    TemperActPolicy(const forge::RobotModel& m, int n, const temper::Checkpoint& c, const temper::ActConfig& k,
                    int exec, std::string path, const VisionTask& task)
        : ChunkPolicy(m, n, square_sizes(task, k.size), k.chunk, exec, task), net_(c, n, false), path_(std::move(path)),
          obs_dim_(task.obs) {
        for (int cam : net_.cameras())
            if (cam < 0 || cam >= task.cameras) throw std::runtime_error(path_ + ": a camera id the task does not have");
        CUDA_CHECK(cudaStreamCreate(&stream_));
        img_.resize(size_t(n) * k.cams * k.size * k.size * 3);
        st_.resize(size_t(n) * k.state_dim);
        out_.resize(size_t(n) * k.xdim());
        dimg_.resize(img_.size());
        dst_.resize(st_.size());
    }
    ~TemperActPolicy() override { cudaStreamDestroy(stream_); }
    std::string describe() const override {
        const temper::ActConfig& k = net_.config();
        std::string how = ensemble_ >= 0.0f ? "temporal ensembling k " + std::to_string(ensemble_)
                                            : "runs " + std::to_string(exec_) + " of each";
        return "ACT " + path_ + " (temper, " + std::to_string(k.cams) + " cameras " + std::to_string(k.size) + "x" +
               std::to_string(k.size) + ", chunk " + std::to_string(chunk_) + ", " + how + ")";
    }

protected:
    void plan(const forge::Env::HostCopy& h, const std::vector<char>&, const std::vector<char>& decide) override {
        const temper::ActConfig& k = net_.config();
        const std::vector<int>& ids = net_.cameras();
        const int C = int(ids.size()), S = k.state_dim;
        const size_t one = size_t(k.size) * k.size * 3;
        for (int e = 0; e < n_; ++e)
            for (int j = 0; j < C; ++j) cams().copy_rgb(e, ids[size_t(j)], img_.data() + (size_t(e) * C + j) * one);
        for (int e = 0; e < n_; ++e)  // the state: obs 0 .. S-1 (raw; normalized in the net)
            std::copy(h.obs.begin() + size_t(e) * obs_dim_, h.obs.begin() + size_t(e) * obs_dim_ + S,
                      st_.begin() + size_t(e) * S);
        CUDA_CHECK(cudaMemcpyAsync(dimg_.data(), img_.data(), img_.size(), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dst_.data(), st_.data(), st_.size() * 4, cudaMemcpyHostToDevice, stream_));
        const float* y = net_.predict(dst_.data(), dimg_.data(), n_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(out_.data(), y, out_.size() * 4, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const size_t row = size_t(chunk_) * act_;
        for (int e = 0; e < n_; ++e)
            if (decide[e]) std::copy(out_.begin() + e * row, out_.begin() + (e + 1) * row, plan_.begin() + e * row);
    }

private:
    temper::ActPolicy net_;
    std::string path_;
    int obs_dim_;
    cudaStream_t stream_ = nullptr;
    std::vector<uint8_t> img_;
    std::vector<float> st_, out_;
    forge::DeviceBuffer<uint8_t> dimg_;
    forge::DeviceBuffer<float> dst_;
};
#endif

#ifdef CRUCIBLE_HAS_ORT
// <onnx without .onnx>_openarm.txt: "cameras 0 1", "task NAME" (none: openarm_pick_place), "text ..."
void read_info(const std::string& path, std::vector<int>& cams, std::vector<float>& text, std::string& task) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path + " (written by vla_openarm.py --onnx)");
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "cameras") {
            int c;
            while (ss >> c) cams.push_back(c);
        } else if (key == "task") {
            ss >> task;
        } else if (key == "text") {
            float v;
            while (ss >> v) text.push_back(v);
        }
    }
    if (cams.empty() || text.empty()) throw std::runtime_error(path + ": needs 'cameras' and 'text'");
    if (task.empty()) task = "openarm_pick_place";  // files from before the 'task' line
}

class VlaPolicy : public ChunkPolicy {
public:
    VlaPolicy(const forge::RobotModel& m, int n, std::unique_ptr<vla::Model> model, std::vector<int> cams,
              std::vector<float> text, int exec, std::string path, const VisionTask& task, bool zero_noise)
        : ChunkPolicy(m, n, square_sizes(task, model->size), model->chunk, exec, task), model_(std::move(model)),
          cams_(std::move(cams)),
          path_(std::move(path)), obs_dim_(task.obs), zero_noise_(zero_noise) {
        if (model_->cams != int(cams_.size()) || model_->text_dim != int(text.size()))
            throw std::runtime_error(path_ + ": the model does not match its _openarm.txt");
        const size_t one = size_t(model_->size) * model_->size * 3;
        img_.resize(size_t(n) * cams_.size() * one);
        st_.resize(size_t(n) * model_->state_dim);
        tx_.resize(size_t(n) * text.size());
        for (int e = 0; e < n; ++e) std::copy(text.begin(), text.end(), tx_.begin() + size_t(e) * text.size());
        noise_.assign(size_t(n) * chunk_ * act_, 0.0f);  // zero_noise: stays 0
        out_.resize(noise_.size());
    }
    std::string describe() const override {
        return "VLA " + path_ + " (" + std::to_string(cams_.size()) + " cameras " + std::to_string(model_->size) + "x" +
               std::to_string(model_->size) + ", chunk " + std::to_string(chunk_) + ", runs " + std::to_string(exec_) +
               " of each, " + (zero_noise_ ? "zero" : "fresh") + " noise)";
    }

protected:
    void plan(const forge::Env::HostCopy& h, const std::vector<char>&, const std::vector<char>& decide) override {
        const int C = int(cams_.size());
        const size_t one = size_t(model_->size) * model_->size * 3;
        for (int e = 0; e < n_; ++e)
            for (int j = 0; j < C; ++j) cams().copy_rgb(e, cams_[j], img_.data() + (size_t(e) * C + j) * one);
        const int S = model_->state_dim;  // the state: obs 0 .. S-1
        for (int e = 0; e < n_; ++e)
            std::copy(h.obs.begin() + size_t(e) * obs_dim_, h.obs.begin() + size_t(e) * obs_dim_ + S,
                      st_.begin() + size_t(e) * S);
        if (!zero_noise_)  // fresh: new noise at every plan; zero: the flow's middle path (as vla_eval_app --noise)
            for (auto& z : noise_) z = gauss_(rng_);
        model_->run(n_, img_.data(), st_.data(), tx_.data(), noise_.data(), out_.data());
        const size_t row = size_t(chunk_) * act_;
        for (int e = 0; e < n_; ++e)
            if (decide[e]) std::copy(out_.begin() + e * row, out_.begin() + (e + 1) * row, plan_.begin() + e * row);
    }

private:
    std::unique_ptr<vla::Model> model_;
    std::vector<int> cams_;
    std::string path_;
    int obs_dim_;
    bool zero_noise_;
    std::vector<uint8_t> img_;
    std::vector<float> st_, tx_, noise_, out_;
    std::mt19937_64 rng_{1};
    std::normal_distribution<float> gauss_{0.0f, 1.0f};
};
#endif

}  // namespace

std::unique_ptr<VisionPolicy> make_student_policy(const forge::RobotModel& m, int num_envs, const std::string& path,
                                                  const std::string& task) {
#ifdef CRUCIBLE_HAS_STUDENT
    const temper::Checkpoint k = temper::Checkpoint::load(path);
    if (k.task != task)
        throw std::runtime_error(path + ": a checkpoint for task '" + k.task + "', not '" + task + "'");
    const temper::StudentConfig sc = temper::StudentPolicy::config_from(k);
    auto it = k.layer_sizes.find("student_run");
    if (it == k.layer_sizes.end() || it->second.size() < 2)
        throw std::runtime_error(path + ": no student_run (cameras, exec): made by an older dagger_app");
    std::vector<int> cams(it->second.begin(), it->second.end() - 1);
    return std::make_unique<StudentPolicy>(m, num_envs, k, sc, cams, it->second.back(), path,
                                           pipeline::vision_task(task));
#else
    (void)m, (void)num_envs, (void)path, (void)task;
    throw std::runtime_error("--student needs a build with CUDA and cuDNN (temper's Conv2d)");
#endif
}

std::unique_ptr<VisionPolicy> make_vla_policy(const forge::RobotModel& m, int num_envs, const std::string& path,
                                              int exec, const std::string& task, const std::string& noise,
                                              int flow_steps, float ensemble) {
    if (noise != "fresh" && noise != "zero") throw std::runtime_error("noise must be fresh or zero");
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".act") == 0) {  // ACT (act_train_app)
#ifdef CRUCIBLE_HAS_STUDENT
        if (flow_steps > 0) throw std::runtime_error("--flow_steps is for a VLA (ACT has no flow)");
        const temper::Checkpoint c = temper::Checkpoint::load(path);
        if (!temper::ActPolicy::is_act(c)) throw std::runtime_error(path + ": not an ACT checkpoint");
        const temper::ActConfig k = temper::ActPolicy::config_from(c);
        if (c.task != task) throw std::runtime_error(path + ": an ACT for " + c.task + ", but the scene runs " + task);
        const VisionTask& vt = pipeline::vision_task(task);
        if (k.state_dim != vt.state || k.act != vt.act) throw std::runtime_error(path + ": state or act size of another task");
        auto p = std::make_unique<TemperActPolicy>(m, num_envs, c, k, exec, path, vt);
        p->set_ensemble(ensemble);
        return p;
#else
        (void)m, (void)num_envs, (void)exec, (void)ensemble;
        throw std::runtime_error("--vla FILE.act needs a build with CUDA and cuDNN (temper)");
#endif
    }
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".vla") == 0) {  // temper's checkpoint
#ifdef CRUCIBLE_HAS_STUDENT
        const temper::Checkpoint c = temper::Checkpoint::load(path);
        if (!temper::VlaPolicy::is_vla(c)) throw std::runtime_error(path + ": not a VLA checkpoint");
        const temper::VlaConfig k = temper::VlaPolicy::config_from(c);
        if (c.task != task) throw std::runtime_error(path + ": a VLA for " + c.task + ", but the scene runs " + task);
        const VisionTask& vt = pipeline::vision_task(task);
        if (k.state_dim != vt.state || k.act != vt.act)
            throw std::runtime_error(path + ": state " + std::to_string(k.state_dim) + ", act " + std::to_string(k.act) +
                                     "; " + task + " needs " + std::to_string(vt.state) + ", " + std::to_string(vt.act));
        auto p = std::make_unique<TemperVlaPolicy>(m, num_envs, c, k, exec, path, vt, noise == "zero", flow_steps);
        p->set_ensemble(ensemble);
        return p;
#else
        (void)m, (void)num_envs, (void)exec, (void)flow_steps;
        throw std::runtime_error("--vla FILE.vla needs a build with CUDA and cuDNN (temper)");
#endif
    }
    if (flow_steps > 0) throw std::runtime_error("--flow_steps needs a .vla file (the ONNX graph has its steps built in)");
#ifdef CRUCIBLE_HAS_ORT
    const size_t dot = path.rfind(".onnx");
    std::vector<int> cams;
    std::vector<float> text;
    std::string model_task;
    read_info((dot == std::string::npos ? path : path.substr(0, dot)) + "_openarm.txt", cams, text, model_task);
    if (model_task != task)
        throw std::runtime_error(path + ": a VLA for " + model_task + ", but the scene runs " + task);
    const VisionTask& vt = pipeline::vision_task(task);
    auto model = std::make_unique<vla::Model>(path, false);
    if (model->state_dim != vt.state || model->act != vt.act)
        throw std::runtime_error(path + ": state " + std::to_string(model->state_dim) + ", act " +
                                 std::to_string(model->act) + "; " + task + " needs " + std::to_string(vt.state) +
                                 ", " + std::to_string(vt.act));
    auto p = std::make_unique<VlaPolicy>(m, num_envs, std::move(model), cams, text, exec, path, vt, noise == "zero");
    p->set_ensemble(ensemble);
    return p;
#else
    (void)m, (void)num_envs, (void)path, (void)exec, (void)task, (void)noise, (void)ensemble;
    throw std::runtime_error("--vla FILE.onnx needs a build with ONNX Runtime (-DONNXRUNTIME_DIR=...)");
#endif
}

}  // namespace sandbox
