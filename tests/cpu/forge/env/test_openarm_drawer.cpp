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
    o.physics_dt = 0.002f;  // configs/openarm_drawer.txt
    o.decimation = 10;
    return o;
}
Vec3 at(const float* o, int i) { return {o[i], o[i + 1], o[i + 2]}; }
constexpr int kTcp[2] = {36, 42};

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
    EXPECT_EQ(env->obs_dim(), 74);
    EXPECT_EQ(env->act_dim(), 10);
    EXPECT_EQ(env->model().nq, 18 + 1 + 2 + 14) << "arms, cabinet, 2 drawers, 2 free markers";
    const T::Params p = T::make_params(env->model());
    Env::HostCopy h;
    env->download(h);
    for (int e = 0; e < N; ++e) {
        const float* o = h.obs.data() + size_t(e) * 74;
        EXPECT_LT(length(at(o, kTcp[0]) - T::home_of(p, 0)), 0.03f) << "env " << e;
        EXPECT_LT(length(at(o, kTcp[1]) - T::home_of(p, 1)), 0.03f) << "env " << e;
        for (int k = 0; k < T::kMarkers; ++k) {
            const Vec3 x = at(o, T::kObsMarker + 7 * k);
            EXPECT_NEAR(x.z, T::kMarkerR, 1e-4f);
            EXPECT_LT(x.y, -0.03f) << "env " << e << " marker " << k;
        }
        EXPECT_GT(length(at(o, T::kObsMarker) - at(o, T::kObsMarker + 7)), 0.05f);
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
    std::vector<float> a(N * 10, 0.0f);
    for (int e = 0; e < N; ++e) a[size_t(e) * 10 + 4] = a[size_t(e) * 10 + 9] = -1.0f;
    Env::HostCopy h0, h;
    env->download(h0);
    for (int t = 0; t < 100; ++t) env->step(a.data());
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
    std::vector<float> a(N * 10);
    std::vector<float> most(N, 0.0f);
    Env::HostCopy h;
    const int nq = env->model().nq;
    for (int t = 0; t < 300; ++t) {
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
    std::vector<float> a(N * 10);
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
        if (t == 700) {  // a done episode takes ~430 steps: say where the others are
            const int nq = env->model().nq;
            for (int e = 0; e < N && e < 6; ++e) {
                if (ended[e]) continue;
                const float* o = h.obs.data() + size_t(e) * 74;
                float jl = 0.0f;
                for (int k = 0; k < 7; ++k) jl = std::fmax(jl, std::fabs(h.qpos[size_t(e) * nq + p.q[0][k]] - p.start[k]));
                std::printf("  step 700 env %d stage %d: drawer 1 %.3f, L tcp (%.3f %.3f %.3f) %.3f from home, joints %.2f "
                            "from start, open %.2f | R tcp (%.3f %.3f %.3f) open %.2f | marker (%.3f %.3f %.3f)\n",
                            e, s[size_t(e)], o[62], o[36], o[37], o[38], length(at(o, 36) - T::home_of(p, 0)), jl, o[41],
                            o[42], o[43], o[44], o[47], o[48], o[49], o[50]);
            }
        }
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
// 120-190, before the marker is dropped in).
TEST(OpenArmDrawer, DrawerStaysOpenWhenLetGo) {
    const int N = 16;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    std::vector<float> a(N * 10);
    std::vector<float> d0(N, 0.0f);
    Env::HostCopy h;
    const int nq = env->model().nq;
    float worst = 0.0f;
    int open = 0;
    for (int t = 0; t <= 190; ++t) {
        env->expert_actions(a.data());
        env->step(a.data());
        env->download(h);
        for (int e = 0; e < N; ++e) {
            const float d = h.qpos[size_t(e) * nq + p.drawer_q[0]];
            if (t == 120) d0[size_t(e)] = d, open += d > p.open_ok;
            if (t > 120 && d0[size_t(e)] > p.open_ok) worst = std::fmax(worst, std::fabs(d - d0[size_t(e)]));
        }
    }
    std::printf("openarm_drawer: %d / %d drawers open at step 120; moved at most %.4f m after\n", open, N, worst);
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
    std::vector<float> a(N * 10), last(N * 2, -1.0f);
    std::vector<int> changes(N * 2, 0), ended(N, 0);
    Env::HostCopy h;
    for (int t = 0; t < 700; ++t) {
        env->expert_actions(a.data());
        for (int e = 0; e < N; ++e)
            for (int s = 0; s < 2; ++s) {
                const float g = a[size_t(e) * 10 + 5 * s + 4];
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

// The arms start in the real robot's start pose (Params::start_q, from the
// NIATphysicalAI/openarm_marker_drawer_3cam demos; the right arm mirrored), within the
// reset noise.
TEST(OpenArmDrawer, StartsInRealRobotPose) {
    const int N = 8;
    auto env = make_env_cpu(drawer_opts(N));
    const T::Params p = T::make_params(env->model());
    Env::HostCopy h;
    env->download(h);
    const int nq = env->model().nq;
    float worst = 0.0f;
    for (int e = 0; e < N; ++e)
        for (int s = 0; s < 2; ++s)
            for (int k = 0; k < 7; ++k) {
                const float want = s == 0 ? p.start_q[k] : p.sgn[k] * p.start_q[k];
                worst = std::fmax(worst, std::fabs(h.qpos[size_t(e) * nq + p.q[s][k]] - want));
            }
    std::printf("openarm_drawer: start joints at most %.3f rad from the real robot's start\n", worst);
    EXPECT_LE(worst, p.home_joint_noise + 1e-5f);
    EXPECT_NEAR(p.home_tcp[2], 0.156f, 0.01f);  // the hands low in front, as on the real robot
}

// Holding still earns no progress (the potential only moves with the state).
TEST(OpenArmDrawer, ProgressHoldingStill) {
    const int N = 16;
    auto env = make_env_cpu(drawer_opts(N));
    std::vector<float> a(N * 10, 0.0f);
    for (int e = 0; e < N; ++e) a[size_t(e) * 10 + 4] = a[size_t(e) * 10 + 9] = -1.0f;
    env->read_reward_terms();
    for (int t = 0; t < 100; ++t) env->step(a.data());
    const auto m = env->read_reward_terms();
    std::printf("openarm_drawer progress, holding still: mean per step %.2e\n", m[9]);
    EXPECT_LT(std::fabs(m[9]), 1e-3);
}

}  // namespace
