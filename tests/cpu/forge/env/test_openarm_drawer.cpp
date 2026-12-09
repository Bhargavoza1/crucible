// Phase 14: openarm_drawer (the left hand opens drawer 1, the right hand puts the red
// marker in it, the left hand closes it).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "forge/env/env.h"
#include "forge/env/tasks/openarm_drawer.h"

using namespace forge;

namespace {

using T = OpenArmDrawerTask;

EnvOptions drawer_opts(int n, uint64_t seed = 1) {
    EnvOptions o;
    o.task = "openarm_drawer";
    o.num_envs = n;
    o.seed = seed;
    o.backend = EnvBackend::kCpu;
    o.asset_dir = std::string(CRUCIBLE_SOURCE_DIR) + "/assets";
    o.physics_dt = T::kPhysicsDt;  // configs/openarm_drawer.txt: 30 Hz control
    o.decimation = T::kDecimation;
    return o;
}
// control steps: n steps at the old 50 Hz -> the same time at kControlHz (p15a)
constexpr int at50(int n) { return n * T::kControlHz / 50; }
Vec3 at(const float* o, int i) { return {o[i], o[i + 1], o[i + 2]}; }
constexpr int kTcp[2] = {T::kObsHand, T::kObsHand + 6};
constexpr int A = T::kActDim;
// still, both grippers open (p15c: joint steps 0)
std::vector<float> hold_open(int n) {
    std::vector<float> a(size_t(n) * A, 0.0f);
    for (int e = 0; e < n; ++e)
        for (int s = 0; s < 2; ++s) a[size_t(e) * A + T::act_off(s) + T::kArm] = -1.0f;
    return a;
}

std::vector<int> stages(const Env& env, const T::Params& p, const Env::HostCopy& h, int n) {
    std::vector<float> ctrl(size_t(n) * 18, 0.0f);
    EnvView v;
    v.model = env.model().view();
    v.state.qpos = const_cast<float*>(h.qpos.data());
    v.ctrl = ctrl.data(), v.nu = 18;
    std::vector<int> s(static_cast<size_t>(n));
    for (int e = 0; e < n; ++e) {
        T::Fk f;
        forward_kinematics(v.model, v.qpos(e), f.w);
        s[size_t(e)] = T::stage(p, v, e, f);
    }
    return s;
}

// Sizes; hands home, fingers open; drawers closed; both markers flat on the right half
// (world y < 0), apart; stage 0.
TEST(OpenArmDrawer, ShapesAndStart) {
    const int N = 128;
    auto env = make_env_cpu(drawer_opts(N));
    EXPECT_EQ(env->obs_dim(), 96);
    EXPECT_EQ(env->act_dim(), 16);
    EXPECT_EQ(env->model().nq, 18 + 3 + 2 + 14) << "arms, cabinet (x, y, turn), 2 drawers, 2 free markers";
    const T::Params p = T::make_params(env->model());
    Env::HostCopy h;
    env->download(h);
    for (int e = 0; e < N; ++e) {
        const float* o = h.obs.data() + size_t(e) * 96;
        // the real start (p15k): each arm within start_noise of one of the recorded starts
        for (int s = 0; s < 2; ++s) {
            float best = 1e9f;
            for (int i = 0; i < OpenArmDrawerStarts::kCount; ++i) {
                float worst = 0.0f;
                for (int k = 0; k < T::kArm; ++k) {
                    const int r = T::act_off(s) + k;
                    worst = std::fmax(worst, std::fabs(o[T::kObsRobot + r] - OpenArmDrawerStarts::kState[i][r]));
                }
                best = std::fmin(best, worst);
            }
            // p15r: read with its calibration offset and noise
            EXPECT_LE(best, p.start_noise + p.q_cal + 6.0f * p.q_noise + 1e-4f) << "env " << e << " side " << s;
        }
        for (int k = 0; k < T::kMarkers; ++k) {
            const Vec3 x = at(o, T::kObsMarker + 7 * k);
            EXPECT_NEAR(x.z, T::kMarkerR, 1e-4f);
            EXPECT_LT(x.y, -0.03f) << "env " << e << " marker " << k;
        }
        EXPECT_GT(length(at(o, T::kObsMarker) - at(o, T::kObsMarker + 7)), 0.05f);
        // the real robot's state (p15c): right arm's joints then its gripper, then the left's
        for (int s = 0; s < 2; ++s) {  // p15r: the robot state read with its calibration offset and noise
            for (int k = 0; k < T::kArm; ++k)
                EXPECT_NEAR(o[T::kObsRobot + T::act_off(s) + k], o[T::kObsQ + 9 * s + k], p.q_cal + 6.0f * p.q_noise)
                    << "side " << s << " joint " << k;
            EXPECT_NEAR(o[T::kObsRobot + T::act_off(s) + T::kArm], T::gripper_state(s, o[T::kObsHand + 6 * s + 5]),
                        6.0f * p.grip_noise)
                << "side " << s;
        }
        EXPECT_NEAR(o[T::kObsDrawer], 0.0f, 1e-5f);
        EXPECT_NEAR(o[T::kObsDrawer + 1], 0.0f, 1e-5f);
    }
    const auto s = stages(*env, p, h, N);
    for (int e = 0; e < N; ++e) EXPECT_EQ(s[size_t(e)], int(T::kStart));
}

// The start (p15k): home is the real starts' mean posture (the TCPs low in front: left
// beside the cabinet, right over the markers' side); every one of the 204 real starts fits
// our scene (no fingertip in the table or the cabinet: else our table or cabinet would not
// be where Kartik's are; one comes within start_clear, 7 mm from drawer 1's front, and is
// drawn again at reset), and the resets use most of them.
TEST(OpenArmDrawer, RealStartPose) {
    const int N = 256;
    auto env = make_env_cpu(drawer_opts(N));
    const RobotModel& m = env->model();
    const T::Params p = T::make_params(m);
    for (int s = 0; s < 2; ++s) {
        const Vec3 h = T::home_of(p, s);
        std::printf("openarm_drawer: %s home TCP (%.3f, %.3f, %.3f)\n", s == 0 ? "left" : "right", h.x, h.y, h.z);
        EXPECT_NEAR(h.x, 0.45f, 0.02f);
        EXPECT_NEAR(h.y, s == 0 ? 0.358f : -0.312f, 0.02f);
        EXPECT_NEAR(h.z, s == 0 ? 0.138f : 0.173f, 0.02f);
    }
    Env::HostCopy h;
    env->download(h);
    std::vector<float> q(h.qpos.begin(), h.qpos.begin() + m.nq);
    T::Params touch = p;  // start_clear 0: a fingertip in the table or a box
    touch.start_clear = 0.0f;
    int inside = 0, near = 0;
    for (int i = 0; i < OpenArmDrawerStarts::kCount; ++i) {
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < T::kArm; ++k) q[size_t(p.q[s][k])] = OpenArmDrawerStarts::kState[i][T::act_off(s) + k];
            // the fingers as recorded (p15m)
            const float g = std::fmin(std::fabs(OpenArmDrawerStarts::kState[i][T::act_off(s) + T::kArm]) / T::kGripperReal,
                                      T::kFingerOpenReal);
            q[size_t(p.q[s][7])] = q[size_t(p.q[s][8])] = (s == 0 ? 1.0f : -1.0f) * g;
        }
        T::Fk f;
        forward_kinematics(m.view(), q.data(), f.w);
        if (!T::start_clear(touch, f)) {
            ++inside;
            std::printf("openarm_drawer: real start %d puts a fingertip in our table or cabinet\n", i);
        } else if (!T::start_clear(p, f)) {
            ++near;
        }
    }
    std::printf("openarm_drawer: of %d real starts, %d put a fingertip in our table or cabinet, %d come within %.0f mm\n",
                OpenArmDrawerStarts::kCount, inside, near, 1000.0 * p.start_clear);
    EXPECT_EQ(inside, 0);
    EXPECT_LE(near, 2);
    // the resets: near a real start each (ShapesAndStart checks how near); many different ones
    std::vector<int> used(OpenArmDrawerStarts::kCount, 0);
    for (int e = 0; e < N; ++e) {
        const float* o = h.obs.data() + size_t(e) * 96;
        int best = 0;
        float bd = 1e9f;
        for (int i = 0; i < OpenArmDrawerStarts::kCount; ++i) {
            float d = 0.0f;
            for (int r = 0; r < 16; ++r)
                if (r != T::act_off(0) + T::kArm && r != T::act_off(1) + T::kArm)
                    d = std::fmax(d, std::fabs(o[T::kObsRobot + r] - OpenArmDrawerStarts::kState[i][r]));
            if (d < bd) bd = d, best = i;
        }
        used[size_t(best)] = 1;
    }
    int n_used = 0;
    for (int u : used) n_used += u;
    std::printf("openarm_drawer: %d envs used %d of the real starts\n", N, n_used);
    EXPECT_GT(n_used, 120) << "256 draws from 204: about 146 different ones";
}

// Hands still for 2 s: the markers stay where they are, the drawers stay closed, the
// cabinet does not move from its episode's place (p15s: its joints hold it within 0.1 mm;
// the turn: within 0.5 mrad, 0.1 mm at its back).
TEST(OpenArmDrawer, SceneAtRest) {
    const int N = 16;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a = hold_open(N);
    Env::HostCopy h0, h;
    env->download(h0);
    for (int t = 0; t < at50(100); ++t) env->step(a.data());
    env->download(h);
    const int nq = env->model().nq;
    float worst_m = 0, worst_d = 0, worst_c = 0;
    for (int e = 0; e < N; ++e) {
        const float* q0 = h0.qpos.data() + size_t(e) * nq;
        const float* q = h.qpos.data() + size_t(e) * nq;
        for (int k = 0; k < T::kMarkers; ++k)
            for (int i = 0; i < 3; ++i) worst_m = std::fmax(worst_m, std::fabs(q[p.marker_q[k] + i] - q0[p.marker_q[k] + i]));
        for (int d = 0; d < T::kDrawers; ++d) worst_d = std::fmax(worst_d, std::fabs(q[p.drawer_q[d]]));
        worst_c = std::fmax(worst_c, std::fabs(q[p.cab_qx] - q0[p.cab_qx]));
        worst_c = std::fmax(worst_c, std::fabs(q[p.cab_qy] - q0[p.cab_qy]));
        worst_c = std::fmax(worst_c, 0.17f * std::fabs(q[p.cab_qr] - q0[p.cab_qr]));
    }
    std::printf("openarm_drawer at rest: marker moved %.4f m, drawer %.4f m, cabinet %.5f m\n", worst_m, worst_d, worst_c);
    EXPECT_LT(worst_m, 0.003f);
    EXPECT_LT(worst_d, 0.002f);
    EXPECT_LT(worst_c, 0.0003f);
}

// The scripted expert's left hand pinches drawer 1's handle and pulls it open (10 cm or
// more) in 90% or more of the envs within 6 s.
TEST(OpenArmDrawer, ExpertOpensDrawer) {
    const int N = 32;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(N * A);
    std::vector<float> most(N, 0.0f);
    Env::HostCopy h;
    const int nq = env->model().nq;
    for (int t = 0; t < at50(300); ++t) {
        env->expert_actions(a.data());
        env->step(a.data());
        env->download(h);
        for (int e = 0; e < N; ++e) most[size_t(e)] = std::fmax(most[size_t(e)], h.qpos[size_t(e) * nq + p.drawer_q[0]]);
    }
    int open = 0;
    for (int e = 0; e < N; ++e) open += most[size_t(e)] >= p.exp_reopen;
    std::printf("openarm_drawer expert: drawer 1 opened in %d / %d envs\n", open, N);
    EXPECT_GE(open, N * 9 / 10);
}

// The scripted expert does the whole task (drawer open, red marker dropped in, drawer
// closed, hands home in the start posture) in 85% or more of the envs (about 98%; demos keep only the
// successful episodes: record_app --only_success true); every stage is counted.
TEST(OpenArmDrawer, ExpertDoesTask) {
    const int N = 32;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(N * A);
    std::vector<int> ended(N, 0), best(N, 0);
    Env::HostCopy h;
    env->read_reward_terms();
    int done = 0, steps_done = 0, done_all = 0;
    double ret = 0;
    for (int t = 0; t < T::kMaxEpisodeSteps; ++t) {
        env->expert_actions(a.data());
        env->step(a.data());
        env->download(h);
        const auto s = stages(*env, p, h, N);
        for (int e = 0; e < N; ++e) {
            done_all += h.terminated[e];
            if (ended[e]) continue;
            if (!(h.terminated[e] || h.truncated[e])) {
                best[size_t(e)] = std::max(best[size_t(e)], s[size_t(e)]);
                continue;
            }
            ended[e] = 1;
            if (h.terminated[e]) {
                best[size_t(e)] = T::kDone;
                ++done, steps_done += t + 1;
                ret += env->last_return()[e];
            }
        }
    }
    const auto m = env->read_reward_terms();
    const auto& names = env->reward_term_names();
    ASSERT_EQ(names.size(), 11u);
    ASSERT_EQ(names[9], "progress");
    ASSERT_EQ(names[10], "grip_switch");
    const char* stage_name[T::kStages] = {"start", "opened", "held", "in drawer", "closed", "done"};
    std::printf("openarm_drawer expert: %d / %d done (mean %d steps); stages reached:", done, N,
                steps_done / std::max(1, done));
    for (int k = 1; k < T::kStages; ++k) {
        int c = 0;
        for (int e = 0; e < N; ++e) c += best[size_t(e)] >= k;
        std::printf(" %s %d", stage_name[k], c);
    }
    std::printf("\nper done episode:");
    for (size_t k = 0; k < m.size(); ++k)
        std::printf(" %s %.2f", names[k].c_str(), m[k] * T::kMaxEpisodeSteps * N / std::max(1, done_all));
    std::printf("; return %.2f\n", ret / std::max(1, done));
    EXPECT_GE(done, N * 85 / 100);
    // p15w: the expert's few gripper switches (left about 6, right about 3; 2 per full switch
    // x 0.05) cost under 1.5 per episode
    EXPECT_GT(m[10] * T::kMaxEpisodeSteps * N / std::max(1, done_all), -1.5);
}

// p15s: each episode places the cabinet anew (+-3 cm in x and y, +-5 degrees), the envs
// differ, and the cabinet stays at its place while the expert pulls drawer 1 open (its
// joints' limits are moved per env: without that they would pull it back to the middle).
TEST(OpenArmDrawer, CabinetPlacedPerEpisode) {
    const int N = 32;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    const int nq = env->model().nq;
    Env::HostCopy h0, h;
    env->download(h0);
    float min_x = 1, max_x = -1, min_y = 1, max_y = -1, min_t = 1, max_t = -1;
    for (int e = 0; e < N; ++e) {
        const float* q = h0.qpos.data() + size_t(e) * nq;
        EXPECT_LE(std::fabs(q[p.cab_qx]), p.cab_shift + 1e-6f);
        EXPECT_LE(std::fabs(q[p.cab_qy]), p.cab_shift + 1e-6f);
        EXPECT_LE(std::fabs(q[p.cab_qr]), p.cab_turn + 1e-6f);
        min_x = std::fmin(min_x, q[p.cab_qx]), max_x = std::fmax(max_x, q[p.cab_qx]);
        min_y = std::fmin(min_y, q[p.cab_qy]), max_y = std::fmax(max_y, q[p.cab_qy]);
        min_t = std::fmin(min_t, q[p.cab_qr]), max_t = std::fmax(max_t, q[p.cab_qr]);
    }
    EXPECT_GT(max_x - min_x, p.cab_shift) << "32 draws from +-3 cm spread over more than 3 cm";
    EXPECT_GT(max_y - min_y, p.cab_shift);
    EXPECT_GT(max_t - min_t, p.cab_turn);
    std::vector<float> a(size_t(N) * A);
    std::vector<float> most(size_t(N), 0.0f);
    float worst = 0.0f;
    for (int t = 0; t < at50(300); ++t) {  // 6 s: the left hand opens drawer 1 (ExpertOpensDrawer)
        env->expert_actions(a.data());
        env->step(a.data());
        env->download(h);
        for (int e = 0; e < N; ++e) {
            const float* q0 = h0.qpos.data() + size_t(e) * nq;
            const float* q = h.qpos.data() + size_t(e) * nq;
            worst = std::fmax(worst, std::fabs(q[p.cab_qx] - q0[p.cab_qx]));
            worst = std::fmax(worst, std::fabs(q[p.cab_qy] - q0[p.cab_qy]));
            worst = std::fmax(worst, 0.17f * std::fabs(q[p.cab_qr] - q0[p.cab_qr]));
            most[size_t(e)] = std::fmax(most[size_t(e)], q[p.drawer_q[0]]);
        }
    }
    int opened = 0;
    for (int e = 0; e < N; ++e) opened += most[size_t(e)] >= p.exp_reopen;
    std::printf("openarm_drawer cabinet: x %.3f..%.3f, y %.3f..%.3f m, turn %.3f..%.3f rad; moved at most %.5f m "
                "while drawer 1 opened (%d / %d open)\n",
                min_x, max_x, min_y, max_y, min_t, max_t, worst, opened, N);
    EXPECT_LT(worst, 0.0003f);
    EXPECT_GE(opened, N * 9 / 10);
}

// CRUCIBLE_ROBOT_NOISE for one env's making (Params read it then)
struct NoiseEnv {
    explicit NoiseEnv(const char* v) { setenv("CRUCIBLE_ROBOT_NOISE", v, 1); }
    ~NoiseEnv() { unsetenv("CRUCIBLE_ROBOT_NOISE"); }
};
const char* kJointName[16] = {"right j1", "right j2", "right j3", "right j4", "right j5", "right j6", "right j7", "right grip",
                              "left j1",  "left j2",  "left j3",  "left j4",  "left j5",  "left j6",  "left j7",  "left grip"};

// Drawer 1, pulled open by the expert and let go, stays where it is (dry joint friction,
// 4 N) while the right hand carries the marker over (steps 3-4.6 s, until the marker is in:
// then the left hand closes it). p15t: the expert pulls straight along the drawer
// (write_action_straight; each axis capped on its own bent the pull, the plan drifted along
// the bar and below it, and the opened fingers caught the handle when letting go): 0 mm
// (nominal robot), 1 mm (robot noise), with the cabinet moved and turned (before p15t,
// cabinet fixed: 3.3 mm and up to 3 cm).
float drawer_moved_after_let_go(int N) {
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(size_t(N) * A);
    std::vector<float> d0(size_t(N), 0.0f);
    std::vector<int> dropped(size_t(N), 0);
    Env::HostCopy h;
    const int nq = env->model().nq;
    float worst = 0.0f;
    int open = 0;
    for (int t = 0; t <= at50(230); ++t) {
        env->expert_actions(a.data());
        env->step(a.data());
        env->download(h);
        const auto st = stages(*env, p, h, N);
        for (int e = 0; e < N; ++e) {
            const float d = h.qpos[size_t(e) * nq + p.drawer_q[0]];
            if (st[size_t(e)] >= 3) dropped[size_t(e)] = 1;  // the marker is in: the left hand may close it now
            if (t == at50(150)) d0[size_t(e)] = d, open += d > p.open_ok;
            if (t > at50(150) && d0[size_t(e)] > p.open_ok && !dropped[size_t(e)])
                worst = std::fmax(worst, std::fabs(d - d0[size_t(e)]));
        }
    }
    std::printf("openarm_drawer: %d / %d drawers open at 3 s; moved at most %.4f m after\n", open, N, worst);
    EXPECT_GE(open, N * 9 / 10);
    return worst;
}
TEST(OpenArmDrawer, DrawerStaysOpenWhenLetGo) {
    float nominal = 0.0f;
    {
        NoiseEnv off("off");
        nominal = drawer_moved_after_let_go(16);
    }
    const float noisy = drawer_moved_after_let_go(16);
    std::printf("openarm_drawer: the let-go moves drawer 1 up to %.1f mm (nominal robot), %.1f mm (robot noise)\n",
                1000 * nominal, 1000 * noisy);
    EXPECT_LT(nominal, 0.005f);
    EXPECT_LT(noisy, 0.005f);
}

// The expert's grippers do not flicker (open, close, open ... in a few steps): over a
// whole episode the left hand's gripper action changes at most 10 times (bar: close, let
// go, open; twice) and the right's at most 6 (pick, drop); it was 12+ and 6+ when the
// left re-gripped the bar at the closed drawer and the right went part open / wide open
// near the drawer after the drop.
TEST(OpenArmDrawer, GrippersDoNotFlicker) {
    const int N = 8;
    auto env = make_env_cpu(drawer_opts(N));
    std::vector<float> a(N * A), last(N * 2, -1.0f);
    std::vector<int> changes(N * 2, 0), ended(N, 0);
    Env::HostCopy h;
    for (int t = 0; t < at50(700); ++t) {
        env->expert_actions(a.data());
        for (int e = 0; e < N; ++e)
            for (int s = 0; s < 2; ++s) {
                const float g = a[size_t(e) * A + T::act_off(s) + T::kArm];
                if (!ended[size_t(e)] && std::fabs(g - last[size_t(e) * 2 + s]) > 0.3f) ++changes[size_t(e) * 2 + s];
                last[size_t(e) * 2 + s] = g;
            }
        env->step(a.data());
        env->download(h);
        for (int e = 0; e < N; ++e) ended[size_t(e)] |= h.terminated[e] | h.truncated[e];
    }
    int worst_l = 0, worst_r = 0;
    for (int e = 0; e < N; ++e) worst_l = std::max(worst_l, changes[size_t(e) * 2]), worst_r = std::max(worst_r, changes[size_t(e) * 2 + 1]);
    std::printf("openarm_drawer: gripper action changes per episode, at most: left %d, right %d\n", worst_l, worst_r);
    EXPECT_LE(worst_l, 10);
    EXPECT_LE(worst_r, 6);
}

// p15x: the right hand picks the red marker on the first try: the pads close around its
// middle and it stays in the grip while lifted. Before (the TCP's grasp height 17 mm) the
// pads squeezed the round marker out from above in 9 of 64 envs (close, lose it, open,
// close again: the gripper flickered in the IK data); now 1 of 64.
TEST(OpenArmDrawer, PickHoldsFirstTry) {
    const int N = 64;
    auto env = make_env_cpu(drawer_opts(N, 7));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(size_t(N) * A), prev(N, -1.0f);
    std::vector<int> sw(N, 0), ended(N, 0), lifted(N, 0);
    Env::HostCopy h;
    const int nq = env->model().nq;
    for (int t = 0; t < 10 * T::kControlHz; ++t) {  // 10 s: the pick and the carry
        env->expert_actions(a.data());
        for (int e = 0; e < N; ++e) {
            const float g = a[size_t(e) * A + T::act_off(1) + T::kArm];
            if (!ended[e] && t > 0 && ((g > 0.0f) != (prev[e] > 0.0f))) ++sw[e];
            prev[e] = g;
        }
        env->step(a.data());
        env->download(h);
        for (int e = 0; e < N; ++e) {
            if (h.terminated[e] || h.truncated[e]) ended[e] = 1;
            if (!ended[e] && h.qpos[size_t(e) * nq + p.marker_q[T::kTarget] + 2] > 0.10f) lifted[e] = 1;
        }
    }
    int retry = 0, up = 0;
    for (int e = 0; e < N; ++e) retry += sw[e] > 2, up += lifted[e];
    std::printf("openarm_drawer pick: %d / %d envs needed a second grasp; the marker lifted 10 cm in %d\n", retry, N, up);
    EXPECT_LE(retry, 4);
    EXPECT_EQ(up, N);
}

// The hands collide as their meshes (p14l, p14m): 3 boxes on each finger's blade (the tip
// keeps its pad spheres), 3 on each hand housing, none drawn; the middle of a finger (5 cm
// below its joint) is inside one of its boxes.
TEST(OpenArmDrawer, HandsCollideAsTheirMeshes) {
    auto env = make_env_cpu(drawer_opts(1));
    const RobotModel& m = env->model();
    for (const char* side : {"left", "right"}) {
        const std::string pre = std::string("openarm_") + side + "_ee_";
        int nf = 0, nh = 0;
        bool mid = false;
        const int inner = m.body_index(pre + "inner_finger"), outer = m.body_index(pre + "outer_finger"),
                  hand = m.body_index(pre + "base_link");
        for (const auto& b : m.boxes) {
            if (b.body == inner || b.body == outer) {
                ++nf;
                EXPECT_FALSE(b.drawn);
                const Vec3 q = Vec3{0.009f, b.body == inner ? (side[0] == 'l' ? -0.006f : 0.006f) : (side[0] == 'l' ? 0.006f : -0.006f), -0.065f} - b.pos;
                mid |= std::fabs(q.x) <= b.half.x && std::fabs(q.y) <= b.half.y && std::fabs(q.z) <= b.half.z;
                EXPECT_GT(b.pos.z, -0.09f) << "no box at the tip (the pads grip)";
            }
            if (b.body == hand) ++nh;
        }
        EXPECT_EQ(nf, 16) << side;
        EXPECT_EQ(nh, 5) << side;
        EXPECT_TRUE(mid) << side << ": a finger's middle collides";
    }
}

// Holding still earns no progress (the potential only moves with the state).
TEST(OpenArmDrawer, ProgressHoldingStill) {
    const int N = 16;
    auto env = make_env_cpu(drawer_opts(N));
    std::vector<float> a = hold_open(N);
    for (int t = 0; t < at50(50); ++t) env->step(a.data());  // p15r: the arms settle (they sag: no gravity feed-forward)
    env->read_reward_terms();
    for (int t = 0; t < at50(100); ++t) env->step(a.data());
    const auto m = env->read_reward_terms();
    std::printf("openarm_drawer progress, holding still: mean per step %.2e\n", m[9]);
    EXPECT_LT(std::fabs(m[9]), 1e-3);
}

}  // namespace

// The joint actions (p15c): action 1 on one joint moves that joint's target by kJointStep
// (and the arm follows), the other joints' targets stay; a gripper +1 closes its fingers.
TEST(OpenArmDrawer, JointActionsStepTargets) {
    const int N = 1;
    auto env = make_env_cpu(drawer_opts(N));
    Env::HostCopy h0, h;
    env->download(h0);
    std::vector<float> a = hold_open(N);
    a[size_t(T::act_off(1) + 3)] = 1.0f;  // right elbow (joint 4)
    a[size_t(T::act_off(0) + T::kArm)] = 1.0f;  // left gripper: close
    const int steps = 5;
    for (int t = 0; t < steps; ++t) env->step(a.data());
    env->download(h);
    const float* o0 = h0.obs.data();
    const float* o = h.obs.data();
    const float moved = o[T::kObsRobot + T::act_off(1) + 3] - o0[T::kObsRobot + T::act_off(1) + 3];
    std::printf("openarm_drawer: right elbow target +%.2f rad, moved %.3f rad; left opening %.3f -> %.3f\n",
                steps * T::kJointStep, moved, o0[T::kObsRobot + T::act_off(0) + T::kArm],
                o[T::kObsRobot + T::act_off(0) + T::kArm]);
    EXPECT_GT(o0[T::kObsRobot + T::act_off(0) + T::kArm], 0.3f) << "left gripper open: + (the real robot's sign)";
    EXPECT_LT(o0[T::kObsRobot + T::act_off(1) + T::kArm], -0.3f) << "right gripper open: -";
    EXPECT_GT(moved, 0.5f * steps * T::kJointStep);
    EXPECT_LT(moved, 1.2f * steps * T::kJointStep);
    for (int k = 0; k < T::kArm; ++k) {
        if (k == 3) continue;
        EXPECT_NEAR(o[T::kObsRobot + T::act_off(0) + k], o0[T::kObsRobot + T::act_off(0) + k], 0.03f) << "left " << k;
    }
    EXPECT_LT(o[T::kObsRobot + T::act_off(0) + T::kArm], 0.5f * o0[T::kObsRobot + T::act_off(0) + T::kArm]);
}

namespace {
// A frame: rotation and position (URDF joint origins: rpy = Rz(yaw) Ry(pitch) Rx(roll)).
struct Frame {
    Mat3 R = mat3_identity();
    Vec3 p{0, 0, 0};
};
Frame urdf(float x, float y, float z, float roll = 0, float pitch = 0, float yaw = 0) {
    const float cr = std::cos(roll), sr = std::sin(roll), cp = std::cos(pitch), sp = std::sin(pitch),
                cy = std::cos(yaw), sy = std::sin(yaw);
    Frame f;
    f.R = mat3_from_rows({cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                         {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr}, {-sp, cp * sr, cp * cr});
    f.p = {x, y, z};
    return f;
}
Frame operator*(const Frame& a, const Frame& b) { return Frame{a.R * b.R, a.p + a.R * b.p}; }
// An optical frame (x image right, y image down, z forward) as a camera: eye, forward, image up
void expect_camera(const T::Camera& c, const Frame& f, const char* what) {
    const Vec3 fwd = normalize(c.target - c.eye), up = normalize(c.up);
    EXPECT_LT(length(c.eye - f.p), 1e-4f) << what << ": eye";
    EXPECT_LT(length(fwd - col(f.R, 2)), 1e-4f) << what << ": forward";
    EXPECT_LT(length(up - col(f.R, 1) * -1.0f), 1e-4f) << what << ": image up";
}
}  // namespace

// The cameras are the real OpenArm v2's (p15j): the mounts multiplied out here from the raw
// fixed joints of enactic/openarm_description's v2.urdf (assets/robot/openarm_v2.0/urdf/example),
// moved into our world by the arms' base (checked on both arms' link1); the lenses' fields of
// view from the B0495's fx and the ZED Mini's (HD720).
TEST(OpenArmDrawer, RealCameraMounts) {
    auto env = make_env_cpu(drawer_opts(1));
    const RobotModel& m = env->model();
    const T::Params p = T::make_params(m);
    Env::HostCopy h;
    env->download(h);
    T::Fk f;
    T::Camera cams[T::kCameras];
    T::cameras(p, m.view(), h.qpos.data(), f.w, cams);
    // v2.urdf: body_link0 -> {left, right}_base_link (0, +-0.03, 0.697) -> link1 (0, +-0.0625, 0)
    const Frame body;  // body_link0 in v2's world
    Frame ours = body;  // body_link0 in our world: from both arms' link1
    for (int s = 0; s < 2; ++s) {
        const float side = s == 0 ? 1.0f : -1.0f;
        const int b = m.body_index(s == 0 ? "openarm_left_link1" : "openarm_right_link1");
        ASSERT_GE(b, 0);
        const Vec3 v2_link1 = (body * urdf(0, side * 0.03f, 0.697f) * urdf(0, side * 0.0625f, 0)).p;
        const Vec3 off = load3(f.w.xpos + 3 * b) - v2_link1;
        if (s == 0) ours.p = off;
        EXPECT_LT(length(off - ours.p), 1e-5f) << "both arms' bases move the same way";
    }
    std::printf("openarm_drawer: our world = v2's body_link0 + (%.4f, %.4f, %.4f)\n", ours.p.x, ours.p.y, ours.p.z);
    // head: camera_mount_point, the zed_mount cradle's seat, the ZED's screw hole, its center,
    // the right lens, its optical frame
    const Frame center = ours * urdf(0.03f, 0, 0.743f) *
                         urdf(0.0263085336684006f, 0.00869000000000031f, 0.065829226007701f, 0, 1.08210413623648f, 0) *
                         urdf(0.00119247f, -0.007723415f, 8.746e-05f) * urdf(0, 0, 0.01325f);
    const Frame optical = urdf(0, 0, 0, -1.5707963267948966f, 0, -1.5707963267948966f);
    expect_camera(cams[0], center * urdf(0, T::kHeadLens < 0 ? -0.0315f : 0.0315f, 0) * optical, "head");
    // wrists: ee_base_link -> camera_base_link (the mount joint) -> the B0495's optical frame
    for (int s = 0; s < 2; ++s) {
        const float side = s == 0 ? 1.0f : -1.0f;
        const int b = s == 0 ? p.hand : p.hand_r;
        Frame hand;
        hand.R = quat_to_mat3(load_quat(f.w.xquat + 4 * b));
        hand.p = load3(f.w.xpos + 3 * b);
        const Frame cam = hand *
                          urdf(0.025805634973858804f, side * 0.0302992910802171f, -0.0708394678624522f,
                               side * 2.76630289465212f, 0.21158515473039968f, -side * 0.08254745346156953f) *
                          urdf(0, 0, 0.033650006075352935f, 0, 0, 1.5707963267948966f);
        expect_camera(cams[s == 0 ? 1 : 3], cam, s == 0 ? "left wrist" : "right wrist");
    }
    // lenses: vertical fields of view (p15p: each camera its real shape)
    const float deg = 57.29578f;
    EXPECT_NEAR(cams[0].fovy * deg, 52.13f, 0.02f) << "ZED Mini HD720 (fx 736), 720 px high";
    EXPECT_NEAR(cams[1].fovy * deg, 52.89f, 0.02f) << "B0495 (fy 603.024), 600 px high";
    EXPECT_NEAR(cams[3].fovy * deg, 52.89f, 0.02f);
    EXPECT_EQ(T::kWristW_i, 960) << "the B0495's 960 x 600";
    EXPECT_EQ(T::kWristH_i, 600);
    EXPECT_EQ(T::kHeadRawW_i, 1280) << "the ZED Mini's HD720, whole (p15p)";
    EXPECT_EQ(T::kHeadRawH_i, 720);
    const float hfov_wrist = 2.0f * std::atan(std::tan(0.5f * cams[1].fovy) * T::kWristW_i / T::kWristH_i) * deg;
    EXPECT_NEAR(hfov_wrist, 77.04f, 0.02f) << "the B0495: 2 atan(480 / 603.024)";
}



// p15r: the robot's state (obs 0-15) is read as the real robot reads it: a calibration offset
// per joint and episode (the same every step) and a new small noise every step; the true
// joints (obs 16-33) are exact; CRUCIBLE_ROBOT_NOISE=off: the reading is exact.
TEST(OpenArmDrawer, RobotStateReadWithNoise) {
    const int N = 4;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    ASSERT_TRUE(p.robot_noise) << "on by default";
    std::vector<float> a = hold_open(N);
    Env::HostCopy h;
    std::vector<double> off0(16), sum(16, 0.0), sum2(16, 0.0);
    const int steps = 40;
    for (int t = 0; t < steps; ++t) {
        env->step(a.data());
        env->download(h);
        const float* o = h.obs.data();  // env 0
        for (int s = 0; s < 2; ++s)
            for (int k = 0; k < T::kArm; ++k) {
                const int r = T::act_off(s) + k;
                const double d = double(o[T::kObsRobot + r]) - double(o[T::kObsQ + 9 * s + k]);
                sum[size_t(r)] += d, sum2[size_t(r)] += d * d;
            }
    }
    double worst_sd = 0, biggest_off = 0;
    for (int r = 0; r < 16; ++r) {
        if (r == T::kArm || r == T::kArm + 8) continue;
        const double m = sum[size_t(r)] / steps, sd = std::sqrt(std::max(0.0, sum2[size_t(r)] / steps - m * m));
        EXPECT_LE(std::fabs(m), p.q_cal + 1e-4) << kJointName[r] << ": the offset";
        EXPECT_NEAR(sd, p.q_noise, 0.5 * p.q_noise) << kJointName[r] << ": the per-step noise";
        worst_sd = std::max(worst_sd, sd), biggest_off = std::max(biggest_off, std::fabs(m));
    }
    std::printf("openarm_drawer reading: calibration offsets up to %.2f mrad, noise %.3f mrad (set %.2f, %.3f)\n",
                1000 * biggest_off, 1000 * worst_sd, 1000 * p.q_cal, 1000 * p.q_noise);
    EXPECT_GT(biggest_off, 0.2 * p.q_cal) << "the offsets are there";
    NoiseEnv off("off");
    auto clean = make_env_cpu(drawer_opts(N));
    clean->download(h);
    for (int e = 0; e < N; ++e)
        for (int s = 0; s < 2; ++s)
            for (int k = 0; k < T::kArm; ++k)
                EXPECT_EQ(h.obs[size_t(e) * 96 + T::kObsRobot + T::act_off(s) + k], h.obs[size_t(e) * 96 + T::kObsQ + 9 * s + k]);
}

// p15r: no gravity feed-forward (as the real robot): the arms held at their start sag below
// their targets as the real ones do (Kartik Rana's recordings, tools/real_motion_check.py:
// the elbows 22 mrad while still, the wrists' pitch 13, mirrored); LeRobot's default gains
TEST(OpenArmDrawer, ArmsSagLikeTheRealOnes) {
    NoiseEnv off("off");
    const int N = 8;
    auto env = make_env_cpu(drawer_opts(N));
    Env::HostCopy h0, h;
    env->download(h0);
    std::vector<float> a = hold_open(N);  // the targets stay at the start posture
    for (int t = 0; t < T::kControlHz; ++t) env->step(a.data());  // 1 s
    env->download(h);
    double elbow = 0, wrist = 0;
    for (int e = 0; e < N; ++e)
        for (int s = 0; s < 2; ++s) {
            const float* o0 = h0.obs.data() + size_t(e) * 96;
            const float* o = h.obs.data() + size_t(e) * 96;
            // target (the start) - measured, the real robot's sign convention (its recordings)
            elbow += (o0[T::kObsQ + 9 * s + 3] - o[T::kObsQ + 9 * s + 3]) / (2 * N);
            wrist += std::fabs(o0[T::kObsQ + 9 * s + 5] - o[T::kObsQ + 9 * s + 5]) / (2 * N);
        }
    std::printf("openarm_drawer sag after 1 s still: elbows %.1f mrad (real 22), wrists' pitch %.1f mrad (real 13)\n",
                1000 * elbow, 1000 * wrist);
    EXPECT_GT(elbow, 0.010);
    EXPECT_LT(elbow, 0.035);
    EXPECT_GT(wrist, 0.006);
    EXPECT_LT(wrist, 0.025);
}
