#include "common/vision_task.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#ifndef CRUCIBLE_NO_CAMERAS
#include "record_app/openarm_camera_rig.h"
#include "record_app/stack_camera_rig.h"
#include "common/scene_look.h"
#endif
#include "forge/env/tasks/openarm_drawer.h"
#include "forge/env/tasks/openarm_handover.h"
#include "forge/env/tasks/openarm_pick_place.h"
#include "forge/env/tasks/openarm_stack.h"

namespace pipeline {

namespace {

using PickPlace = forge::OpenArmPickPlaceTask;
using Stack = forge::OpenArmStackTask;
using Handover = forge::OpenArmHandoverTask;
using Drawer = forge::OpenArmDrawerTask;

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

#ifndef CRUCIBLE_NO_CAMERAS
std::string cell_mesh() { return std::string(CRUCIBLE_ASSET_DIR) + "/robots/openarm/openarm_cell.cmesh"; }
// openarm_drawer's cell: the cabinet, both drawers and the markers too (tools/drawer_to_cmesh.py)
std::string drawer_mesh() { return std::string(CRUCIBLE_ASSET_DIR) + "/robots/openarm/openarm_drawer.cmesh"; }
// The cameras' level of detail (p15g): the task's default, or CRUCIBLE_CAMERA_LOD (0 all of
// the meshes' triangles, as the viewer; 1 the small one: faster, but the drawer's cabinet,
// drawers and handles are boxes there and its handles flat, and the cabinet's top fights
// the drawer's box in depth: stripes)
int camera_lod(int task_default) {
    const char* v = std::getenv("CRUCIBLE_CAMERA_LOD");
    if (!v || !*v) return task_default;
    const int lod = std::atoi(v);
    if (lod != 0 && lod != 1) throw std::runtime_error("CRUCIBLE_CAMERA_LOD must be 0 or 1");
    return lod;
}
#endif

// ---- openarm_pick_place (Phase 10) -------------------------------------------------
// obs: TCP 18-20, cube 24-26, cube - TCP 31-33, cube - tray center 36-37
bool pick_place_placed(const float* o) {
    return std::fabs(o[36]) < 0.06f && std::fabs(o[37]) < 0.06f && o[26] < 0.031f;
}
// the episode finished (terminated: placed and the arm home), the cube in the tray, resting,
// the TCP up (a broken env's final obs is all zeros)
bool pick_place_done(const float* fo, bool terminated) {
    if (!terminated) return false;
    return std::fabs(fo[36]) < 0.06f && std::fabs(fo[37]) < 0.06f && fo[26] < 0.031f && fo[20] > 0.08f;
}

// progress: closest pads - cube (m), the cube's highest z, ever placed (0 / 1)
void pick_place_reset(float* p) { p[0] = 1e9f, p[1] = 0.0f, p[2] = 0.0f; }
void pick_place_step(const float* ob, float* p) {
    p[0] = std::min(p[0], std::sqrt(ob[31] * ob[31] + ob[32] * ob[32] + ob[33] * ob[33]));
    p[1] = std::max(p[1], ob[26]);
    if (pick_place_placed(ob)) p[2] = 1.0f;
}
const char* pick_place_kind(const float* p, const float* fo) {
    const bool lifted = p[1] >= PickPlace::kHalf + 0.02f;
    return !lifted && p[0] > 0.02f    ? "never reached the cube"
           : !lifted                  ? "reached, never lifted it"
           : p[2] == 0.0f             ? "lifted, never put it in the tray"
           : !pick_place_placed(fo)   ? "put it in the tray, then moved it out"
                                      : "placed, did not go home";
}
std::string pick_place_detail(const forge::RobotModel& m, const float* p, const float* fo) {
    const auto prm = PickPlace::make_params(m);
    const forge::Vec3 home{prm.home_tcp[0], prm.home_tcp[1], prm.home_tcp[2]};
    const forge::Vec3 tcp{fo[18], fo[19], fo[20]};
    return fmt("closest pads-cube %.1f cm, cube max %.1f cm up; at the end cube - tray (%.1f, %.1f) cm, cube %.1f cm "
               "up, TCP %.1f cm from home",
               100.0f * p[0], 100.0f * (p[1] - PickPlace::kHalf), 100.0f * fo[36], 100.0f * fo[37],
               100.0f * (fo[26] - PickPlace::kHalf), 100.0f * forge::length(tcp - home));
}

#ifndef CRUCIBLE_NO_CAMERAS
int square_size(const ImageSizes& s) {
    for (int c = 0; c < s.cams(); ++c)
        if (s.w[size_t(c)] != s.h[size_t(c)] || s.w[size_t(c)] != s.w[0])
            throw std::runtime_error("this task's cameras make square images, all the same size");
    return s.w[0];
}
const ImageSizes& square_checked(const ImageSizes& s) {
    square_size(s);
    return s;
}
class PickPlaceRig : public CameraRig {
public:
    PickPlaceRig(const forge::RobotModel& m, int n, const ImageSizes& s)
        : rig_(m, n, square_size(s), FLUX_SHADER_DIR, cell_mesh()) {}
    void render(const forge::Env::HostCopy& h, int obs_dim) override {
        rig_.render(h.qpos.data(), h.obs.data(), obs_dim);
    }
    const flux::BatchCamera& camera() const override { return rig_.camera(); }

private:
    OpenArmCameraRig rig_;
};
#endif

// ---- openarm_stack (Phase 11) ------------------------------------------------------
// obs: TCPs 36-38 and 42-44; red 48, green 55, blue 62 (xyz first); the spot (0.41, 0)
constexpr int kTcpL = 36, kTcpR = 42, kRed = 48, kGreen = 55, kBlue = 62;
constexpr float kSpotX = 0.41f, kSpotY = 0.0f;

bool stack_on(const float* a, const float* u) {  // cube a on cube u: 1.8 cm in x y, 4 cm +- 5 mm up
    return std::hypot(a[0] - u[0], a[1] - u[1]) < 0.018f && std::fabs(a[2] - u[2] - 0.04f) < 0.005f;
}
// tower height from an obs: 0 none, 1 red on the spot, 2 + green on red, 3 + blue on green
int stack_tower(const float* o) {
    const float *r = o + kRed, *g = o + kGreen, *b = o + kBlue;
    if (!(std::hypot(r[0] - kSpotX, r[1] - kSpotY) < 0.025f && r[2] < 0.025f)) return 0;
    if (!stack_on(g, r)) return 1;
    return stack_on(b, g) ? 3 : 2;
}
// the episode finished (terminated: the tower built, both hands home), and the final obs
// agree: the tower red, green, blue on the spot, both TCPs up (a broken env's final obs is
// all zeros)
bool stack_done(const float* fo, bool terminated) {
    return terminated && stack_tower(fo) == 3 && fo[kTcpL + 2] > 0.12f && fo[kTcpR + 2] > 0.12f;
}

// The aux targets of one obs: per cube x y z, sin and cos of 4 x yaw (15 numbers).
void stack_aux(const float* o, float* out) {
    for (int c = 0; c < 3; ++c) {
        const float* q = o + kRed + 7 * c;  // x y z, quat w x y z
        const float yaw = std::atan2(2.0f * (q[3] * q[6] + q[4] * q[5]), 1.0f - 2.0f * (q[5] * q[5] + q[6] * q[6]));
        float* a = out + 5 * c;
        a[0] = q[0], a[1] = q[1], a[2] = q[2];
        a[3] = std::sin(4.0f * yaw), a[4] = std::cos(4.0f * yaw);
    }
}

// progress: the highest tower so far, the highest cube z so far
void stack_reset(float* p) { p[0] = 0.0f, p[1] = 0.0f; }
void stack_step(const float* ob, float* p) {
    p[0] = std::max(p[0], float(stack_tower(ob)));
    for (int c : {kRed, kGreen, kBlue}) p[1] = std::max(p[1], ob[c + 2]);
}
const char* stack_kind(const float* p, const float* fo) {
    const int end_tower = stack_tower(fo), max_tower = int(p[0]);
    const bool lifted = p[1] >= Stack::kHalf + 0.02f;
    return end_tower == 3   ? "tower built, hands not home"
           : max_tower == 3 ? "tower built, then knocked down"
           : max_tower == 2 ? "red + green placed, blue never on top"
           : max_tower == 1 ? "red placed, green never on it"
           : lifted         ? "lifted a cube, red never on the spot"
                            : "never lifted a cube";
}
std::string stack_detail(const forge::RobotModel&, const float* p, const float* fo) {
    return fmt("tower %d at the end (max %d), red - spot (%.1f, %.1f) cm, TCPs %.1f / %.1f cm up", stack_tower(fo),
               int(p[0]), 100.0f * (fo[kRed] - kSpotX), 100.0f * (fo[kRed + 1] - kSpotY), 100.0f * fo[kTcpL + 2],
               100.0f * fo[kTcpR + 2]);
}

#ifndef CRUCIBLE_NO_CAMERAS
StackCameraRig::CamerasFn drawer_cameras(const forge::RobotModel& m) {
    const Drawer::Params p = Drawer::make_params(m);
    return [p](const forge::ModelView& mv, const float* q, forge::DynamicsWork& w, flux::CameraView* out) {
        Drawer::Camera c[Drawer::kCameras];
        Drawer::cameras(p, mv, q, w, c);  // runs forward kinematics
        for (int k = 0; k < Drawer::kCameras; ++k) out[k] = flux::CameraView{c[k].eye, c[k].target, c[k].up, c[k].fovy};
    };
}
class StackRig : public CameraRig {
public:
    StackRig(const forge::RobotModel& m, int n, const ImageSizes& s)
        : rig_(m, n, square_checked(s).w, s.h, FLUX_SHADER_DIR, cell_mesh()) {}
    void render(const forge::Env::HostCopy& h, int obs_dim) override { rig_.render(h.qpos.data(), h.obs.data(), obs_dim); }
    const flux::BatchCamera& camera() const override { return rig_.camera(); }
    double fk_seconds() const override { return rig_.fk_seconds; }
    double draw_seconds() const override { return rig_.draw_seconds; }

private:
    StackCameraRig rig_;
};
// openarm_drawer: its own cmesh (the cabinet, drawers and markers) and its own cameras (p15j:
// the real robot's mounts and lenses; p15p: each camera its real shape, the head 16:9 and the
// wrists 16:10: OpenArmDrawerTask::cameras)
class DrawerRig : public CameraRig {
public:
    // full detail by default (p15g): the cameras see the CAD's cabinet, drawers and handles
    // and the robot's meshes as the viewer does (the real cameras will)
    // p15q: the look (scene_look.h, CRUCIBLE_LOOK): room, light, shadows, colours, mounts,
    // lenses (the head's as p15o, CRUCIBLE_HEAD_LENS), camera effects; a new one per episode
    // p15r: the images are late (DrawerLook::delay: a camera's frame is 1-2 steps old when
    // the policy sees it): the cameras show the state of that many steps ago (between two
    // steps: their joints interpolated); note_step keeps the last kHistory steps' states.
    DrawerRig(const forge::RobotModel& m, int n, const ImageSizes& s)
        : m_(m), n_(n), mode_(look_mode()),
          rig_(m, n, s.w, s.h, FLUX_SHADER_DIR, drawer_mesh(), camera_lod(0), drawer_cameras(m), DrawerLook::extras(mode_)),
          look_(rig_, n, s.w, s.h, mode_) {}
    void note_step(const forge::Env::HostCopy& h) override {
        const size_t nq = size_t(m_.nq);
        if (pending_.empty()) pending_.assign(size_t(n_), 0);
        if (hist_.empty()) hist_.assign(kHistory, h.qpos);  // the first state: as if it had been there
        else {
            std::rotate(hist_.rbegin(), hist_.rbegin() + 1, hist_.rend());  // hist_[k]: k steps ago
            hist_[0] = h.qpos;
        }
        for (size_t e = 0; e < h.terminated.size() && e < pending_.size(); ++e)
            if (h.terminated[e] || (e < h.truncated.size() && h.truncated[e])) {
                // an env whose step ended its episode now shows its new episode: a new look, and no
                // late frames from the last one
                pending_[e] = 1;
                for (size_t k = 1; k < kHistory; ++k)
                    std::copy(h.qpos.begin() + long(e * nq), h.qpos.begin() + long((e + 1) * nq), hist_[k].begin() + long(e * nq));
            }
        noted_ = true;
    }
    void render(const forge::Env::HostCopy& h, int obs_dim) override {
        if (!noted_) note_step(h);  // an app that does not call note_step: this state, once
        noted_ = false;
        for (size_t e = 0; e < pending_.size(); ++e)
            if (pending_[e]) look_.new_episode(int(e)), pending_[e] = 0;
        const size_t nq = size_t(m_.nq);
        late_.resize(h.qpos.size());
        for (int e = 0; e < n_; ++e) {
            const float d = std::fmin(look_.delay(e), float(kHistory - 1));
            const int k = std::min(int(d), int(kHistory) - 2);
            const float f = d - float(k);
            const float* a = hist_[size_t(k)].data() + size_t(e) * nq;
            const float* b = hist_[size_t(k) + 1].data() + size_t(e) * nq;
            float* o = late_.data() + size_t(e) * nq;
            for (size_t i = 0; i < nq; ++i) o[i] = a[i] + f * (b[i] - a[i]);
            for (int body = 0; body < m_.nbody(); ++body)  // free joints' quaternions back to unit length
                if (m_.jtype[size_t(body)] == forge::kJointFree) {
                    float* qq = o + m_.qadr[size_t(body)] + 3;
                    const float l = std::sqrt(qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]);
                    if (l > 0.0f)
                        for (int c = 0; c < 4; ++c) qq[c] /= l;
                }
        }
        rig_.render(late_.data(), h.obs.data(), obs_dim);
        ++frame_;
    }
    const flux::BatchCamera& camera() const override { return rig_.camera(); }
    void finish(int env, int cam, uint8_t* rgb, int w, int h) const override { look_.finish(env, cam, rgb, w, h, frame_); }
    const ImageLook* image_look(int env, int cam) const override { return &look_.image_look(env, cam); }
    uint64_t look_frame() const override { return frame_; }
    double fk_seconds() const override { return rig_.fk_seconds; }
    double draw_seconds() const override { return rig_.draw_seconds; }

private:
    static constexpr size_t kHistory = 3;  // states kept: now, 1 and 2 steps ago
    const forge::RobotModel& m_;
    int n_;
    LookMode mode_;
    StackCameraRig rig_;
    DrawerLook look_;
    uint64_t frame_ = 0;
    std::vector<char> pending_;  // per env: a new look at the next render
    std::vector<std::vector<float>> hist_;  // the last kHistory steps' qpos (all envs), [0] now
    std::vector<float> late_;               // the qpos the cameras show
    bool noted_ = false;
};
#endif

// ---- openarm_handover (Phase 12) ---------------------------------------------------
// obs: TCPs 36-38 and 42-44, openings 41 and 47; the block 48 (xyz, then quat w x y z);
// the target 55-56 (the block's start mirrored: the border's center); the meeting point M
// (0.40, 0, 0.10)
constexpr int kHoOpenL = 41, kHoOpenR = 47, kHoBlock = 48, kHoTarget = Handover::kObsTarget;
constexpr float kHoMeet[3] = {0.40f, 0.0f, 0.10f};

float ho_dist(const float* a, const float* b) { return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); }
bool ho_closed(float opening) { return opening > 0.14f && opening < 0.30f; }  // the expert's holding range
bool ho_placed(const float* o) {
    const float* b = o + kHoBlock;
    return std::hypot(b[0] - o[kHoTarget], b[1] - o[kHoTarget + 1]) < 0.025f && b[2] < 0.025f;
}
// The stage of an obs (from positions and finger openings: about Handover::stage, which
// uses the pads' contacts): 0 start, 1 the left holds it up, 2 at M, 3 both hold, 4 the
// right holds it alone, 5 placed
int ho_stage(const float* o) {
    if (ho_placed(o)) return 5;
    const float* b = o + kHoBlock;
    const bool l = ho_closed(o[kHoOpenL]) && ho_dist(b, o + kTcpL) < 0.05f && b[2] > 0.035f;
    const bool r = ho_closed(o[kHoOpenR]) && ho_dist(b, o + kTcpR) < 0.05f && b[2] > 0.035f;
    if (r) return l ? 3 : 4;
    if (!l) return 0;
    return ho_dist(b, kHoMeet) < 0.02f ? 2 : 1;
}
// the episode finished (terminated: placed, both hands home), and the final obs agree:
// the block in the border, both TCPs up (a broken env's final obs is all zeros)
bool ho_done(const float* fo, bool terminated) {
    return terminated && ho_placed(fo) && fo[kTcpL + 2] > 0.12f && fo[kTcpR + 2] > 0.12f;
}
// The aux targets of one obs: the block's x y z, sin and cos of 2 x yaw (it looks the same
// turned by pi), the target's x y: 7 numbers.
void ho_aux(const float* o, float* out) {
    const float* q = o + kHoBlock;  // x y z, quat w x y z
    const float yaw = std::atan2(2.0f * (q[3] * q[6] + q[4] * q[5]), 1.0f - 2.0f * (q[5] * q[5] + q[6] * q[6]));
    out[0] = q[0], out[1] = q[1], out[2] = q[2];
    out[3] = std::sin(2.0f * yaw), out[4] = std::cos(2.0f * yaw);
    out[5] = o[kHoTarget], out[6] = o[kHoTarget + 1];
}
// progress: the highest stage so far, the block's highest z so far
void ho_reset(float* p) { p[0] = 0.0f, p[1] = 0.0f; }
void ho_step(const float* ob, float* p) {
    p[0] = std::max(p[0], float(ho_stage(ob)));
    p[1] = std::max(p[1], ob[kHoBlock + 2]);
}
const char* ho_kind(const float* p, const float*) {
    const int s = int(p[0]);
    return s == 5   ? "placed, hands not home"
           : s == 4 ? "handed over, never placed"
           : s == 3 ? "both held it, the left never let go"
           : s == 2 ? "at the meeting point, the right never took it"
           : s == 1 ? "lifted, never at the meeting point"
           : p[1] >= Handover::kHalfYZ + 0.02f ? "lifted it, dropped it"
                                               : "never lifted the block";
}
std::string ho_detail(const forge::RobotModel&, const float* p, const float* fo) {
    const float* b = fo + kHoBlock;
    return fmt("stage %d at the end (max %d), block - target (%.1f, %.1f) cm, %.1f cm up, TCPs %.1f / %.1f cm up",
               ho_stage(fo), int(p[0]), 100.0f * (b[0] - fo[kHoTarget]), 100.0f * (b[1] - fo[kHoTarget + 1]),
               100.0f * (b[2] - Handover::kHalfYZ), 100.0f * fo[kTcpL + 2], 100.0f * fo[kTcpR + 2]);
}

// ---- openarm_drawer (Phase 14) -----------------------------------------------------
// obs (p15c, openarm_drawer.h): TCPs at kObsHand (left) and + 6 (right), openings at + 5 and
// + 11; the target (red) marker (xyz, then quat w x y z), the other (blue) one; drawer 1's
// and drawer 2's opening. The student's state: the real robot's 16 numbers (obs 0-15).
// World: drawer 1's floor top at z 0.11; the cabinet's front at Params::cab (p15n: x 0.585,
// y 0.10; p15s: moved up to +-3 cm, turned up to +-5 degrees per episode), 0.17 deep, 0.20 wide.
constexpr int kDrTcpL = Drawer::kObsHand, kDrTcpR = Drawer::kObsHand + 6, kDrOpenR = Drawer::kObsHand + 11,
              kDrTarget = Drawer::kObsMarker, kDrOther = Drawer::kObsMarker + 7, kDrD1 = Drawer::kObsDrawer,
              kDrD2 = Drawer::kObsDrawer + 1;

bool dr_in(const float* m) {  // a marker in drawer 1 (open or shut), from its center
    static const Drawer::Params dp;  // the cabinet's place (its default)
    // p15s: the cabinet moves up to cab_shift and turns up to cab_turn per episode (the obs
    // does not have its place): the box grows by that (+ 2 cm for the turn: 0.17 * sin 5 deg)
    const float g = dp.cab_shift + 0.02f;
    const float x0 = dp.cab[0] - dp.open_max - 0.02f - g, x1 = dp.cab[0] + 0.19f + g, y0 = dp.cab[1] - 0.10f - g,
                y1 = dp.cab[1] + 0.10f + g;
    return m[2] > 0.10f && m[2] < 0.16f && m[0] > x0 && m[0] < x1 && m[1] > y0 && m[1] < y1;
}
bool dr_held(const float* o) {  // the right hand holds the target up
    const float* m = o + kDrTarget;
    return o[kDrOpenR] > 0.01f && o[kDrOpenR] < 0.14f && ho_dist(m, o + kDrTcpR) < 0.06f && m[2] > 0.04f;
}
// The stage of an obs (about Drawer::stage): 0 start, 1 drawer 1 open (>= 10 cm), 2 the
// target held, 3 the target in drawer 1, 4 drawer 1 shut with it inside
int dr_stage(const float* o) {
    if (dr_in(o + kDrTarget) && !dr_held(o)) return o[kDrD1] < 0.01f ? 4 : 3;
    if (dr_held(o)) return 2;
    return o[kDrD1] >= 0.10f ? 1 : 0;
}
// finished (terminated: the target in, drawer 1 shut, hands home), and the final obs agree
// (a broken env's final obs is all zeros: its TCPs at z 0; p15k: the real home is low, the
// TCPs at 14 and 17 cm)
bool dr_done(const float* fo, bool terminated) {
    return terminated && dr_stage(fo) == 4 && !dr_in(fo + kDrOther) && fo[kDrD2] < 0.02f && fo[kDrTcpL + 2] > 0.05f &&
           fo[kDrTcpR + 2] > 0.05f;
}
// The aux targets: the target marker's x y z, sin and cos of 2 x yaw (it looks about the
// same turned by pi), drawer 1's opening: 6 numbers.
void dr_aux(const float* o, float* out) {
    const float* q = o + kDrTarget;
    const float yaw = std::atan2(2.0f * (q[3] * q[6] + q[4] * q[5]), 1.0f - 2.0f * (q[5] * q[5] + q[6] * q[6]));
    out[0] = q[0], out[1] = q[1], out[2] = q[2];
    out[3] = std::sin(2.0f * yaw), out[4] = std::cos(2.0f * yaw);
    out[5] = o[kDrD1];
}
// progress: the highest stage so far, the target's highest z so far
void dr_reset(float* p) { p[0] = 0.0f, p[1] = 0.0f; }
void dr_step(const float* ob, float* p) {
    p[0] = std::max(p[0], float(dr_stage(ob)));
    p[1] = std::max(p[1], ob[kDrTarget + 2]);
}
const char* dr_kind(const float* p, const float* fo) {
    const int s = int(p[0]);
    return dr_stage(fo) == 4 ? "drawer shut with it, hands not home"
           : s == 4          ? "drawer shut with it, then opened again"
           : s == 3          ? "the marker in the drawer, never shut"
           : s == 2          ? "held the marker, never in the drawer"
           : p[1] > 0.05f    ? "lifted the marker, dropped it"
           : s == 1          ? "drawer open, never lifted the marker"
                             : "drawer never opened";
}
std::string dr_detail(const forge::RobotModel&, const float* p, const float* fo) {
    const float* m = fo + kDrTarget;
    return fmt("stage %d at the end (max %d), marker (%.1f, %.1f, %.1f) cm, drawer 1 %.1f cm open, TCPs %.1f / %.1f cm up",
               dr_stage(fo), int(p[0]), 100.0f * m[0], 100.0f * m[1], 100.0f * m[2], 100.0f * fo[kDrD1],
               100.0f * fo[kDrTcpL + 2], 100.0f * fo[kDrTcpR + 2]);
}
// Hold still (p15c's joint actions): no joint steps, both grippers open.
void dr_hold_still(float* x) {
    for (int j = 0; j < Drawer::kActDim; ++j) x[j] = 0.0f;
    x[Drawer::act_off(0) + Drawer::kArm] = x[Drawer::act_off(1) + Drawer::kArm] = -1.0f;
}

// ---- shared ----------------------------------------------------------------------
// Both OpenArm tasks: 5 numbers per arm (TCP move 3, turn, gripper): still, open.
void openarm_hold_still(float* x, int act) {
    for (int j = 0; j < act; ++j) x[j] = j % 5 == 4 ? -1.0f : 0.0f;
}

#ifndef CRUCIBLE_NO_CAMERAS
template <typename Rig>
std::unique_ptr<CameraRig> make(const forge::RobotModel& m, int n, const ImageSizes& s) {
    if (s.cams() == 0) throw std::runtime_error("make_rig: no image sizes");
    return std::make_unique<Rig>(m, n, s);
}
#define VISION_RIG(R) make<R>
#else
#define VISION_RIG(R) nullptr
#endif

// The pipeline's tasks: add a new one here.
std::vector<VisionTask> make_vision_tasks() {
    std::vector<VisionTask> t;
    {
        VisionTask p;
        p.name = PickPlace::kName;
        p.act = 5, p.state = 24, p.obs = PickPlace::kObsDim, p.max_steps = PickPlace::kMaxEpisodeSteps;
        p.vel_begin = 9, p.vel_end = 18;
        p.cameras = PickPlace::kCameras, p.student_cameras = "0,1,2";
        p.done_text = "cube in the tray, arm home";
        p.done_ok = pick_place_done;
        p.hold_still = [](float* x) { openarm_hold_still(x, 5); };
        p.make_rig = VISION_RIG(PickPlaceRig);
        p.grips = {4};
        p.progress_dim = 3, p.progress_reset = pick_place_reset, p.progress_step = pick_place_step;
        p.fail_kind = pick_place_kind, p.fail_detail = pick_place_detail;
        p.strip_every = 10, p.strip_envs = 0;
        p.info_needs_task = false;  // its VLA files are older than the 'task' line
        t.push_back(std::move(p));
    }
    {
        VisionTask s;
        s.name = Stack::kName;
        s.act = 10, s.state = 48, s.obs = Stack::kObsDim, s.max_steps = Stack::kMaxEpisodeSteps;
        s.vel_begin = 18, s.vel_end = 36;
        s.cameras = Stack::kCameras, s.student_cameras = "0,1,3";
        s.done_text = "tower built, hands home";
        s.done_ok = stack_done;
        s.hold_still = [](float* x) { openarm_hold_still(x, 10); };
        s.aux_dim = 15, s.aux = stack_aux;
        s.start_mix_dim = Stack::kTaskInputDim;
        s.start_mix_names = "red placed, red + green placed, a cube at the edge";
        s.make_rig = VISION_RIG(StackRig);
        s.grips = {4, 9};
        s.stream_frames = true;  // up to 800 steps
        s.progress_dim = 2, s.progress_reset = stack_reset, s.progress_step = stack_step;
        s.fail_kind = stack_kind, s.fail_detail = stack_detail;
        s.strip_every = 20, s.strip_envs = 256;  // 800-step episodes: fewer frames and envs
        t.push_back(std::move(s));
    }
    {
        VisionTask h;
        h.name = Handover::kName;
        h.act = 10, h.state = 48, h.obs = Handover::kObsDim, h.max_steps = Handover::kMaxEpisodeSteps;
        h.vel_begin = 18, h.vel_end = 36;
        h.cameras = Handover::kCameras, h.student_cameras = "0,1,3";
        h.done_text = "block in the border, hands home";
        h.done_ok = ho_done;
        h.hold_still = [](float* x) { openarm_hold_still(x, 10); };
        h.aux_dim = 7, h.aux = ho_aux;
        h.make_rig = VISION_RIG(StackRig);  // the same cell and cameras
        h.grips = {4, 9};
        h.stream_frames = true;  // up to 800 steps
        h.progress_dim = 2, h.progress_reset = ho_reset, h.progress_step = ho_step;
        h.fail_kind = ho_kind, h.fail_detail = ho_detail;
        h.strip_every = 20, h.strip_envs = 256;
        t.push_back(std::move(h));
    }
    {
        VisionTask d;
        d.name = Drawer::kName;
        // p15c: the real robot's layout: 16 joint steps / grippers, 16 joint positions / openings
        d.act = Drawer::kActDim, d.state = Drawer::kRobotDim, d.obs = Drawer::kObsDim, d.max_steps = Drawer::kMaxEpisodeSteps;
        d.physics_dt = Drawer::kPhysicsDt, d.decimation = Drawer::kDecimation;  // 30 Hz (p15a)
        d.vel_begin = 0, d.vel_end = 0;  // no velocities in the state (the real robot gives positions)
        d.cameras = Drawer::kCameras, d.student_cameras = "0,1,3";
        // the real cameras' sizes (p15p): the head ZED 1280 x 720, the wrists 960 x 600 (the
        // ceiling camera, for videos only: as a wrist's)
        d.real_size = {{Drawer::kHeadRawW_i, Drawer::kHeadRawH_i}, {Drawer::kWristW_i, Drawer::kWristH_i},
                       {Drawer::kWristW_i, Drawer::kWristH_i}, {Drawer::kWristW_i, Drawer::kWristH_i}};
        d.done_text = "red marker in drawer 1, drawer shut, hands home";
        d.done_ok = dr_done;
        d.hold_still = dr_hold_still;
        d.aux_dim = 6, d.aux = dr_aux;
        d.make_rig = VISION_RIG(DrawerRig);
        d.grips = {Drawer::act_off(1) + Drawer::kArm, Drawer::act_off(0) + Drawer::kArm};  // 7, 15
        d.stream_frames = true;  // up to 900 steps (about 280 when done)
        d.progress_dim = 2, d.progress_reset = dr_reset, d.progress_step = dr_step;
        d.fail_kind = dr_kind, d.fail_detail = dr_detail;
        d.strip_every = 20, d.strip_envs = 256;
        t.push_back(std::move(d));
    }
    return t;
}

const std::vector<VisionTask>& all() {
    static const std::vector<VisionTask> tasks = make_vision_tasks();
    return tasks;
}

}  // namespace

forge::EnvOptions VisionTask::env_options(int envs, uint64_t seed, forge::EnvBackend backend) const {
    forge::EnvOptions eo;
    eo.task = name;
    eo.num_envs = envs;
    eo.seed = seed;
    eo.backend = backend;
    eo.physics_dt = physics_dt;
    eo.decimation = decimation;
    eo.asset_dir = CRUCIBLE_ASSET_DIR;
    return eo;
}

ImageSizes VisionTask::image_sizes(int width, bool even) const {
    ImageSizes out;
    if (width <= 0) throw std::runtime_error(name + ": image width must be > 0");
    for (int c = 0; c < cameras; ++c) {
        int w = width, h = width;
        if (!real_size.empty()) {
            const int rw = real_size[size_t(c)][0], rh = real_size[size_t(c)][1], r0 = real_size[0][0];
            if ((width * rw) % r0 != 0 || (width * rh) % r0 != 0)
                throw std::runtime_error(fmt("%s: image width %d does not give camera %d a whole size (its real %d x %d; "
                                             "use a multiple of 64)",
                                             name.c_str(), width, c, rw, rh));
            w = width * rw / r0, h = width * rh / r0;
        }
        if (even && (w % 2 != 0 || h % 2 != 0))
            throw std::runtime_error(fmt("%s: camera %d's image %d x %d must be even both ways (it is halved for the "
                                         "student; use a multiple of 64)",
                                         name.c_str(), c, w, h));
        out.w.push_back(w), out.h.push_back(h);
    }
    return out;
}

int VisionTask::width_for(int cam, int w) const {
    if (cam < 0 || cam >= cameras) throw std::runtime_error(fmt("%s: no camera %d", name.c_str(), cam));
    if (real_size.empty()) return w;
    const int rw = real_size[size_t(cam)][0], r0 = real_size[0][0];
    if ((w * r0) % rw != 0)
        throw std::runtime_error(fmt("%s: no camera 0 width makes camera %d %d wide", name.c_str(), cam, w));
    return w * r0 / rw;
}

ImageSizes ImageSizes::half() const {
    ImageSizes o;
    for (int c = 0; c < cams(); ++c) o.w.push_back(w[size_t(c)] / 2), o.h.push_back(h[size_t(c)] / 2);
    return o;
}

ImageSizes ImageSizes::of(const std::vector<int>& ids) const {
    ImageSizes o;
    for (int c : ids) {
        if (c < 0 || c >= cams()) throw std::runtime_error("ImageSizes::of: no camera " + std::to_string(c));
        o.w.push_back(w[size_t(c)]), o.h.push_back(h[size_t(c)]);
    }
    return o;
}

std::string ImageSizes::text() const {
    std::string t;
    for (int c = 0; c < cams(); ++c)
        t += (c ? ", " : "") + std::to_string(w[size_t(c)]) + "x" + std::to_string(h[size_t(c)]);
    return t;
}

const VisionTask* find_vision_task(const std::string& name) {
    for (const VisionTask& t : all())
        if (t.name == name) return &t;
    return nullptr;
}

const VisionTask& vision_task(const std::string& name) {
    if (const VisionTask* t = find_vision_task(name)) return *t;
    throw std::runtime_error("no vision task '" + name + "' (known: " + vision_task_list() + ")");
}

std::vector<std::string> vision_task_names() {
    std::vector<std::string> n;
    for (const VisionTask& t : all()) n.push_back(t.name);
    return n;
}

std::string vision_task_list() {
    std::string known;
    for (const VisionTask& t : all()) known += (known.empty() ? "" : ", ") + t.name;
    return known;
}

void halve(const uint8_t* in, int W, int H, uint8_t* out) {
    const int w = W / 2, h = H / 2;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                const int s = in[((2 * y) * W + 2 * x) * 3 + c] + in[((2 * y) * W + 2 * x + 1) * 3 + c] +
                              in[((2 * y + 1) * W + 2 * x) * 3 + c] + in[((2 * y + 1) * W + 2 * x + 1) * 3 + c];
                out[(y * w + x) * 3 + c] = uint8_t((s + 2) / 4);
            }
}

}  // namespace pipeline
