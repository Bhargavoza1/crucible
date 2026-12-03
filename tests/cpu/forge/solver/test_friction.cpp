// Phase 14: friction per shape (RobotModel shapes' friction, ConstraintModel::add_plane's).
// A contact's friction is the env's friction times the larger factor of its two shapes
// (MuJoCo's rule for geom friction). A box slid at 1 m/s stops after about
// v^2 / (2 mu g).
#include <cmath>

#include <gtest/gtest.h>

#include "forge/dynamics/robot_work.h"
#include "forge/robots/actuators.h"
#include "forge/solver/constrained_dynamics.h"
#include "forge/solver/constraint_model.h"
#include "forge/solver/constraint_work.h"

using namespace forge;

namespace {

// how far a 5 cm cube slides on the floor from 1 m/s (box factor fb, floor factor ff)
float slide(float fb, float ff) {
    RobotModel m;
    add_free_box(m, "cube", {0.025f, 0.025f, 0.025f}, 0.2f);
    m.boxes[0].friction = fb;
    ConstraintOptions o;
    o.timestep = 0.002f;
    ConstraintModel cm(m, o);
    cm.add_ground(ff);
    RobotWork work(m);
    DynamicsWork w = work.view();
    ConstraintWorkHost cwh(cm);
    ConstraintWork cw = cwh.view();
    std::vector<float> q = m.qpos0(), qd(6, 0.0f), qacc(6);
    q[2] = 0.025f;
    for (int t = 0; t < 100; ++t)  // settle
        step_constrained(m.view(), cm.view(), ActuatorView{}, q.data(), qd.data(), nullptr, nullptr, w, cw, qacc.data(),
                         0.002f);
    const float x0 = q[0];
    qd[0] = 1.0f;
    for (int t = 0; t < 1000; ++t)
        EXPECT_EQ(step_constrained(m.view(), cm.view(), ActuatorView{}, q.data(), qd.data(), nullptr, nullptr, w, cw,
                                   qacc.data(), 0.002f),
                  kDynamicsOk);
    EXPECT_NEAR(qd[0], 0.0f, 1e-3f) << "stopped";
    return q[0] - x0;
}

TEST(Friction, PerShapeFactorsMaxOfThePair) {
    const float g = 9.81f;
    const float d1 = slide(1.0f, 1.0f), d03 = slide(0.3f, 0.3f), dmix = slide(0.3f, 1.0f);
    std::printf("slide from 1 m/s: mu 1 %.4f m, mu 0.3 %.4f m, box 0.3 on floor 1 %.4f m\n", d1, d03, dmix);
    EXPECT_NEAR(d1, 1.0f / (2.0f * 1.0f * g), 0.3f * 1.0f / (2.0f * g));
    EXPECT_NEAR(d03, 1.0f / (2.0f * 0.3f * g), 0.3f * 1.0f / (2.0f * 0.3f * g));
    EXPECT_NEAR(dmix, d1, 1e-4f) << "the pair uses the larger factor";
}

}  // namespace
