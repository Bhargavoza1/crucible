// Phase 14: openarm_drawer (the left hand opens drawer 1, the right hand puts the red
// marker in it, the left hand closes it).
#include <algorithm>
#include <cmath>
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
    EXPECT_EQ(env->model().nq, 18 + 1 + 2 + 14) << "arms, cabinet, 2 drawers, 2 free markers";
    const T::Params p = T::make_params(env->model());
    Env::HostCopy h;
    env->download(h);
    for (int e = 0; e < N; ++e) {
        const float* o = h.obs.data() + size_t(e) * 96;
        EXPECT_LT(length(at(o, kTcp[0]) - T::home_of(p, 0)), 0.03f) << "env " << e;
        EXPECT_LT(length(at(o, kTcp[1]) - T::home_of(p, 1)), 0.03f) << "env " << e;
        for (int k = 0; k < T::kMarkers; ++k) {
            const Vec3 x = at(o, T::kObsMarker + 7 * k);
            EXPECT_NEAR(x.z, T::kMarkerR, 1e-4f);
            EXPECT_LT(x.y, -0.03f) << "env " << e << " marker " << k;
        }
        EXPECT_GT(length(at(o, T::kObsMarker) - at(o, T::kObsMarker + 7)), 0.05f);
        // the real robot's state (p15c): right arm's joints then its gripper, then the left's
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < T::kArm; ++k)
                EXPECT_EQ(o[T::kObsRobot + T::act_off(s) + k], o[T::kObsQ + 9 * s + k]) << "side " << s << " joint " << k;
            EXPECT_FLOAT_EQ(o[T::kObsRobot + T::act_off(s) + T::kArm], T::gripper_state(s, o[T::kObsHand + 6 * s + 5]))
                << "side " << s;
        }
        EXPECT_NEAR(o[T::kObsDrawer], 0.0f, 1e-5f);
        EXPECT_NEAR(o[T::kObsDrawer + 1], 0.0f, 1e-5f);
    }
    const auto s = stages(*env, p, h, N);
    for (int e = 0; e < N; ++e) EXPECT_EQ(s[size_t(e)], int(T::kStart));
}

// Hands still for 2 s: the markers stay where they are, the drawers stay closed, the
// cabinet does not move (its joint holds it within 0.1 mm).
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
        worst_c = std::fmax(worst_c, std::fabs(q[p.cab_q]));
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
// successful episodes: collect_app --only_success true); every stage is counted.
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
    ASSERT_EQ(names.size(), 10u);
    ASSERT_EQ(names[9], "progress");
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
}

// Drawer 1, pulled open by the expert and let go, stays where it is (dry joint friction,
// 4 N): it moves less than 3 mm while the right hand carries the marker over (steps
// 3-4.6 s, until the marker is in: then the left hand closes it).
TEST(OpenArmDrawer, DrawerStaysOpenWhenLetGo) {
    const int N = 16;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(N * A);
    std::vector<float> d0(N, 0.0f);
    std::vector<int> dropped(N, 0);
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
    EXPECT_LT(worst, 0.003f);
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
