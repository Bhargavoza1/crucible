#include "stack_camera_rig.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "flux/robot_mesh.h"
#include "forge/dynamics/articulated.h"
#include "common/camera_share.h"

namespace {
// The cameras need only the two hands (OpenArmStackTask::cameras): any OpenArm cell
// model works (openarm_stack's 3 cubes, openarm_handover's block)
forge::OpenArmStackTask::Params camera_params(const forge::RobotModel& m) {
    forge::OpenArmStackTask::Params p;
    p.hand = m.body_index("openarm_left_ee_base_link");
    p.hand_r = m.body_index("openarm_right_ee_base_link");
    if (p.hand < 0 || p.hand_r < 0) throw std::runtime_error("StackCameraRig: needs both ee_base_links");
    return p;
}
}  // namespace

StackCameraRig::StackCameraRig(const forge::RobotModel& m, int num_envs, const std::vector<int>& width,
                               const std::vector<int>& height,
                               const std::string& shader_dir, const std::string& cmesh, int lod, CamerasFn cams,
                               const Extras& extras)
    : m_(m), p_(camera_params(m)), cams_(std::move(cams)), n_(num_envs), extras_(extras), work_(m), w_(work_.view()) {
    if (extras.env_quads < 0) throw std::runtime_error("StackCameraRig: env_quads must be >= 0");
    if (!cams_)
        cams_ = [p = p_](const forge::ModelView& mv, const float* q, forge::DynamicsWork& w, flux::CameraView* out) {
            forge::OpenArmStackTask::Camera c[kCameras];
            forge::OpenArmStackTask::cameras(p, mv, q, w, c);  // runs forward kinematics
            for (int k = 0; k < kCameras; ++k) out[k] = flux::CameraView{c[k].eye, c[k].target, c[k].up, c[k].fovy};
        };
    const flux::RobotMesh mesh = flux::load_robot_mesh(cmesh);
    mesh_links_ = mesh.links;
    for (const std::string& name : mesh.links) {
        const auto it = std::find(m.body_name.begin(), m.body_name.end(), name);
        if (it == m.body_name.end()) throw std::runtime_error(cmesh + ": link '" + name + "' is not a body of the model");
        mesh_bodies_.push_back(int(it - m.body_name.begin()));
    }
    for (size_t k = 0; k < m.boxes.size(); ++k)
        if (m.boxes[k].drawn) boxes_.push_back(int(k));
    flux::BatchCameraOptions o;
    o.cuda_share = pipeline::camera_share();  // p15y: --gpu_images
    o.num_envs = num_envs;
    o.num_cams = kCameras;
    if (int(width.size()) != kCameras || int(height.size()) != kCameras)
        throw std::runtime_error("StackCameraRig: one image size per camera");
    o.cam_width = width, o.cam_height = height;
    o.points_per_env = 0;
    for (const auto& vb : m.visuals)
        if (vb.obs_xy >= 0) moving_.push_back(vb);  // the handover's target border
    quads_per_env_ = 6 * int(boxes_.size() + moving_.size()) + extras.env_quads;
    o.quads_per_env = quads_per_env_;
    o.shadows = extras.shadows;
    o.shadow_tile = extras.shadow_tile;
    o.shadow_center = extras.shadow_center;
    o.shadow_half = extras.shadow_half;
    o.lit_quads = extras.lit_quads;
    o.shader_dir = shader_dir;
    o.clear_color[0] = o.clear_color[1] = o.clear_color[2] = 0.25f;  // the cell's black walls (as openarm_pick_place)
    cam_ = std::make_unique<flux::BatchCamera>(o);
    if (lod < 0 || lod >= int(mesh.lods.size())) throw std::runtime_error(cmesh + ": no level of detail " + std::to_string(lod));
    cam_->set_robot_mesh(mesh, lod);
    std::vector<flux::Quad> fixed;  // the other drawn-only boxes: the same in every env
    for (const auto& vb : m.visuals) {
        if (vb.obs_xy >= 0) continue;
        flux::Quad q[6];
        flux::box_quads({vb.center.x, vb.center.y, vb.center.z}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                        {vb.half.x, vb.half.y, vb.half.z}, vb.rgb, q);
        fixed.insert(fixed.end(), q, q + 6);
    }
    cam_->set_static_quads(fixed);
    poses_.resize(size_t(num_envs) * mesh_bodies_.size() * 12);
    quads_.assign(size_t(num_envs) * quads_per_env_, flux::Quad{});  // zero quads draw nothing
    views_.resize(size_t(num_envs) * kCameras);
}

void StackCameraRig::render(const float* qpos, const float* obs, int obs_dim) {
    if (!moving_.empty() && !obs) throw std::runtime_error("StackCameraRig: this task's drawn boxes follow the obs: pass it");
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const forge::ModelView mv = m_.view();
    const size_t nl = mesh_bodies_.size();
    for (int e = 0; e < n_; ++e) {
        const float* q = qpos + size_t(e) * m_.nq;
        cams_(mv, q, w_, &views_[size_t(e) * kCameras]);  // runs forward kinematics
        if (!render_fovy_.empty())
            for (int c = 0; c < kCameras; ++c)
                if (render_fovy_[size_t(e) * kCameras + c] > 0.0f)
                    views_[size_t(e) * kCameras + c].fovy = render_fovy_[size_t(e) * kCameras + c];
        if (!offsets_.empty())  // p15q: the mounts' errors, in each camera's frame
            for (int c = 0; c < kCameras; ++c) {
                const ViewOffset& d = offsets_[size_t(e) * kCameras + c];
                flux::CameraView& v = views_[size_t(e) * kCameras + c];
                forge::Vec3 f = forge::normalize(v.target - v.eye);
                forge::Vec3 r = forge::normalize(forge::cross(f, v.up));
                forge::Vec3 u = forge::cross(r, f);
                v.eye = v.eye + r * d.right + u * d.up + f * d.forward;
                auto turn = [](forge::Vec3 x, forge::Vec3 axis, float a) {  // Rodrigues, axis unit
                    return x * std::cos(a) + forge::cross(axis, x) * std::sin(a) +
                           axis * (forge::dot(axis, x) * (1.0f - std::cos(a)));
                };
                f = turn(f, u, d.yaw), r = turn(r, u, d.yaw);
                f = turn(f, r, d.pitch), u = turn(u, r, d.pitch);
                u = turn(u, f, d.roll);
                v.target = v.eye + f;
                v.up = u;
            }
        for (size_t k = 0; k < nl; ++k) {
            const int b = mesh_bodies_[k];
            const forge::Mat3 R = forge::quat_to_mat3(forge::load_quat(w_.xquat + 4 * b));
            float* o = poses_.data() + (size_t(e) * nl + k) * 12;
            for (int r = 0; r < 3; ++r) {
                o[4 * r + 0] = R(r, 0), o[4 * r + 1] = R(r, 1), o[4 * r + 2] = R(r, 2);
                o[4 * r + 3] = w_.xpos[3 * b + r];
            }
        }
        flux::Quad* cq = &quads_[size_t(e) * quads_per_env_];
        const bool shaded = !extras_.lit_quads;  // lit quads: the light shades them
        for (size_t k = 0; k < boxes_.size(); ++k) {
            const auto& bx = m_.boxes[size_t(boxes_[k])];
            const forge::Quat qb = forge::load_quat(w_.xquat + 4 * bx.body);
            const forge::Vec3 c = forge::load3(w_.xpos + 3 * bx.body) + forge::rotate(qb, bx.pos);
            const forge::Mat3 R = forge::quat_to_mat3(qb * bx.rot);
            flux::box_quads(c, forge::col(R, 0), forge::col(R, 1), forge::col(R, 2), {bx.half.x, bx.half.y, bx.half.z},
                            bx.rgb, cq + 6 * k, shaded);
        }
        for (size_t k = 0; k < moving_.size(); ++k) {  // boxes at obs[obs_xy], obs[obs_xy + 1] of the env
            const auto& vb = moving_[k];
            const float* o = obs + size_t(e) * obs_dim;
            flux::box_quads({vb.center.x + o[vb.obs_xy], vb.center.y + o[vb.obs_xy + 1], vb.center.z}, {1, 0, 0},
                            {0, 1, 0}, {0, 0, 1}, {vb.half.x, vb.half.y, vb.half.z}, vb.rgb,
                            cq + 6 * (boxes_.size() + k), shaded);
        }
    }
    const auto t1 = Clock::now();
    cam_->render(nullptr, nullptr, nullptr, nullptr, quads_.data(), views_.data(), poses_.data(),
                 tints_.empty() ? nullptr : tints_.data());
    fk_seconds += std::chrono::duration<double>(t1 - t0).count();
    draw_seconds += std::chrono::duration<double>(Clock::now() - t1).count();
}

void StackCameraRig::set_lens(int cam, const std::vector<flux::Lens>& per_env) {
    if (cam < 0 || cam >= kCameras || int(per_env.size()) != n_) throw std::runtime_error("StackCameraRig::set_lens: bad sizes");
    if (render_fovy_.empty()) render_fovy_.assign(size_t(n_) * kCameras, 0.0f);
    for (int e = 0; e < n_; ++e) {
        const float fovy =
            per_env[size_t(e)].on() ? flux::lens_render_fovy(per_env[size_t(e)], cam_->width(cam), cam_->height(cam)) : 0.0f;
        render_fovy_[size_t(e) * kCameras + cam] = fovy;
        cam_->set_lens(e, cam, per_env[size_t(e)], fovy);
    }
}

void StackCameraRig::set_lens(int cam, int env, const flux::Lens& lens) { set_lens(cam, env, lens, lens_map(cam, lens)); }

StackCameraRig::LensMap StackCameraRig::lens_map(int cam, const flux::Lens& lens) const {
    if (cam < 0 || cam >= kCameras) throw std::runtime_error("StackCameraRig::lens_map: no such camera");
    if (!lens.on()) return nullptr;
    const int W = cam_->width(cam), H = cam_->height(cam);
    return std::make_shared<const std::vector<float>>(flux::lens_map(lens, W, H, flux::lens_render_fovy(lens, W, H)));
}

void StackCameraRig::set_lens(int cam, int env, const flux::Lens& lens, LensMap map) {
    if (cam < 0 || cam >= kCameras || env < 0 || env >= n_) throw std::runtime_error("StackCameraRig::set_lens: bad image");
    if (render_fovy_.empty()) render_fovy_.assign(size_t(n_) * kCameras, 0.0f);
    const float fovy = lens.on() ? flux::lens_render_fovy(lens, cam_->width(cam), cam_->height(cam)) : 0.0f;
    render_fovy_[size_t(env) * kCameras + cam] = fovy;
    cam_->set_lens(env, cam, lens, fovy, std::move(map));
}

void StackCameraRig::set_env_quads(int env, const std::vector<flux::Quad>& quads) {
    if (env < 0 || env >= n_ || int(quads.size()) > extras_.env_quads)
        throw std::runtime_error("StackCameraRig::set_env_quads: bad env or too many quads");
    flux::Quad* q = &quads_[size_t(env) * quads_per_env_ + size_t(quads_per_env_ - extras_.env_quads)];
    for (int k = 0; k < extras_.env_quads; ++k) q[k] = k < int(quads.size()) ? quads[size_t(k)] : flux::Quad{};
}

void StackCameraRig::set_tints(int env, const std::vector<std::array<float, 4>>& per_link) {
    const size_t nl = mesh_bodies_.size();
    if (env < 0 || env >= n_ || per_link.size() != nl) throw std::runtime_error("StackCameraRig::set_tints: bad env or sizes");
    if (tints_.empty()) {
        tints_.resize(size_t(n_) * nl * 4);
        for (size_t i = 0; i < size_t(n_) * nl; ++i) tints_[4 * i] = tints_[4 * i + 1] = tints_[4 * i + 2] = 1.0f;
    }
    for (size_t k = 0; k < nl; ++k)
        for (int c = 0; c < 4; ++c) tints_[(size_t(env) * nl + k) * 4 + size_t(c)] = per_link[k][size_t(c)];
}

void StackCameraRig::set_view_offset(int env, int cam, const ViewOffset& o) {
    if (env < 0 || env >= n_ || cam < 0 || cam >= kCameras) throw std::runtime_error("StackCameraRig::set_view_offset: bad image");
    if (offsets_.empty()) offsets_.assign(size_t(n_) * kCameras, ViewOffset{});
    offsets_[size_t(env) * kCameras + cam] = o;
}
