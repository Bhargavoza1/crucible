// replay_app (p15r): plays the real robot's recorded targets through the sim's openarm_drawer
// (the CPU env, one episode at a time from its own real start: the task input), so the sim's
// arms can be compared with the real ones on the same targets. tools/real_motion_check.py
// writes the targets (--export_csv) and measures both (--csv on this program's output):
// the lag, the steady offset while still (the sag without a gravity feed-forward), the jitter.
//
//   python tools/real_motion_check.py --export_csv runs/real_targets.csv
//   ./apps/replay_app --in runs/real_targets.csv --out runs/sim_replay.csv
//   python tools/real_motion_check.py --csv runs/sim_replay.csv
//
// Each frame's target becomes the action that moves the commanded target there (the arms:
// (target - commanded) / kJointStep, cut to +-1 as any action; the grippers: the action
// whose finger target is the target's opening, the leader's past-closed part cut off). The
// row of frame t + 1 is the sim's state after frame t's step; frame 0 is the start.
// CRUCIBLE_ROBOT_NOISE=off for the nominal robot (no random gains or dead time); the state
// written is the true one (no reading noise either way).
// Options: in, out, episodes (0: all), the env's physics as configs/openarm_drawer.txt.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "forge/env/env.h"
#include "forge/env/tasks/openarm_drawer.h"
#include "forge/util/config.h"

namespace {

using T = forge::OpenArmDrawerTask;
constexpr int kR = T::kRobotDim;

struct Episode {
    int id = 0;
    std::vector<std::vector<float>> a, s;  // per frame: the 16 targets, the 16 measured
};

std::vector<Episode> read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::string line;
    std::getline(in, line);  // header
    std::map<int, Episode> eps;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<float> v;
        while (std::getline(ss, cell, ',')) v.push_back(std::stof(cell));
        if (v.size() != size_t(2 + 2 * kR)) throw std::runtime_error(path + ": a row must have 34 numbers");
        Episode& e = eps[int(v[0])];
        e.id = int(v[0]);
        e.a.emplace_back(v.begin() + 2, v.begin() + 2 + kR);
        e.s.emplace_back(v.begin() + 2 + kR, v.end());
    }
    std::vector<Episode> out;
    for (auto& kv : eps) out.push_back(std::move(kv.second));
    return out;
}

// the true robot state from an obs: the arms' joints (exact, obs kObsQ) and the grippers
void robot_state(const float* o, float* r) {
    for (int s = 0; s < T::kSides; ++s) {
        for (int k = 0; k < T::kArm; ++k) r[T::act_off(s) + k] = o[T::kObsQ + T::kJoints * s + k];
        r[T::act_off(s) + T::kArm] = T::gripper_state(s, o[T::kObsHand + 6 * s + 5]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        forge::Config cfg = forge::Config::from_cli(argc, argv);
        const std::string in = cfg.get_string("in", "runs/real_targets.csv");
        const std::string out = cfg.get_string("out", "runs/sim_replay.csv");
        const int max_eps = cfg.get_int("episodes", 0);
        for (const auto& k : cfg.unused_keys()) std::fprintf(stderr, "warning: unknown option '%s' (typo?)\n", k.c_str());
        const std::vector<Episode> eps = read_csv(in);
        forge::EnvOptions eo;
        eo.task = "openarm_drawer";
        eo.num_envs = 1;
        eo.seed = 1;
        eo.backend = forge::EnvBackend::kCpu;
        eo.physics_dt = T::kPhysicsDt;
        eo.decimation = T::kDecimation;
        eo.asset_dir = CRUCIBLE_ASSET_DIR;
        eo.max_episode_steps = 1000000;  // the recordings' own length (not the task's 900)
        auto env = forge::make_env_cpu(eo);
        const T::Params p = T::make_params(env->model());
        std::printf("replay_app: %zu episodes from %s; robot noise %s\n", eps.size(), in.c_str(),
                    p.robot_noise ? "on (CRUCIBLE_ROBOT_NOISE=off for the nominal robot)" : "off");
        std::ofstream o(out);
        if (!o) throw std::runtime_error("cannot write " + out);
        o << "episode,frame";
        for (int k = 0; k < kR; ++k) o << ",a" << k;
        for (int k = 0; k < kR; ++k) o << ",s" << k;
        o << "\n";
        forge::Env::HostCopy h;
        std::vector<float> act(T::kActDim), cmd(kR), st(kR);
        double worst_start = 0;
        int done = 0;
        for (const Episode& ep : eps) {
            if (max_eps > 0 && done >= max_eps) break;
            // its real start: the nearest of the 204 (the arms' joints)
            int best = 0;
            float bd = 1e9f;
            for (int i = 0; i < forge::OpenArmDrawerStarts::kCount; ++i) {
                float d = 0;
                for (int r = 0; r < kR; ++r)
                    if (r != T::kArm && r != T::kArm + 8)
                        d = std::fmax(d, std::fabs(ep.s[0][size_t(r)] - forge::OpenArmDrawerStarts::kState[i][r]));
                if (d < bd) bd = d, best = i;
            }
            worst_start = std::fmax(worst_start, bd);
            const float start = float(best);
            env->set_task_input(&start);
            env->reset_all();
            env->download(h);
            robot_state(h.obs.data(), cmd.data());  // the commanded targets start at the measured posture
            auto write = [&](int frame, const float* sim) {
                o << ep.id << "," << frame;
                for (int k = 0; k < kR; ++k) o << "," << ep.a[size_t(frame)][size_t(k)];
                for (int k = 0; k < kR; ++k) o << "," << sim[k];
                o << "\n";
            };
            robot_state(h.obs.data(), st.data());
            write(0, st.data());
            for (size_t t = 0; t + 1 < ep.a.size(); ++t) {
                const std::vector<float>& tgt = ep.a[t];
                for (int s = 0; s < T::kSides; ++s) {
                    for (int k = 0; k < T::kArm; ++k) {
                        const int i = T::act_off(s) + k;
                        const float a = std::fmax(-1.0f, std::fmin(1.0f, (tgt[size_t(i)] - cmd[size_t(i)]) / T::kJointStep));
                        act[size_t(i)] = a;
                        cmd[size_t(i)] = std::fmax(p.jlo[s][k], std::fmin(p.jhi[s][k], cmd[size_t(i)] + T::kJointStep * a));
                    }
                    const int g = T::act_off(s) + T::kArm;
                    const float finger = std::fabs(tgt[size_t(g)]) / T::kGripperReal;
                    act[size_t(g)] = std::fmax(-1.0f, std::fmin(1.0f, 1.0f - 2.0f * finger / p.finger_open));
                }
                env->step(act.data());
                env->download(h);
                robot_state(h.obs.data(), st.data());
                write(int(t + 1), st.data());
                if (h.terminated[0] || h.truncated[0]) {
                    std::printf("episode %d: the env ended its episode at frame %zu (the rest not replayed)\n", ep.id, t + 1);
                    break;
                }
            }
            if (++done % 20 == 0) std::printf("  %d episodes\n", done), std::fflush(stdout);
        }
        std::printf("wrote %s: %d episodes (their starts within %.1f mrad of a real start)\n", out.c_str(), done,
                    1000.0 * worst_start);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "replay_app: %s\n", e.what());
        return 1;
    }
}
