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
#include "forge/robots/urdf.h"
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

// Dry joint friction (RobotModel::dof_frictionloss, MuJoCo's friction loss): a 1 kg slider
// pushed with less than the friction loss does not move; with more, it speeds up at
// (F - loss) / m; left alone while sliding, it stops.
const char* kSlider = R"(<robot name="s"><link name="base"/>
  <link name="slider"><inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link>
  <joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/><axis xyz="1 0 0"/>
    <limit lower="-10" upper="10" effort="100" velocity="10"/></joint>
</robot>)";

float slider_speed(float push, float loss, float v0, int steps) {
    RobotModel m = parse_urdf(kSlider, UrdfOptions{});
    m.dof_frictionloss.assign(size_t(m.nv), loss);
    ConstraintOptions o;
    o.timestep = 0.002f;
    ConstraintModel cm(m, o);
    EXPECT_EQ(cm.view().nfriction, loss > 0.0f ? 1 : 0);
    RobotWork work(m);
    DynamicsWork w = work.view();
    ConstraintWorkHost cwh(cm);
    ConstraintWork cw = cwh.view();
    std::vector<float> q = m.qpos0(), qd(size_t(m.nv), v0), qacc(size_t(m.nv)), tau(size_t(m.nv), push);
    for (int t = 0; t < steps; ++t)
        EXPECT_EQ(step_constrained(m.view(), cm.view(), ActuatorView{}, q.data(), qd.data(), tau.data(), nullptr, w, cw,
                                   qacc.data(), 0.002f),
                  kDynamicsOk);
    return qd[0];
}

TEST(Friction, DryJointFriction) {
    const float held = slider_speed(1.5f, 2.0f, 0.0f, 500);   // 1 s, push below the loss
    const float moves = slider_speed(3.0f, 2.0f, 0.0f, 500);  // push 1 N over the loss: ~1 m/s after 1 s
    const float free = slider_speed(3.0f, 0.0f, 0.0f, 500);   // no friction: 3 m/s
    const float stops = slider_speed(0.0f, 2.0f, 0.5f, 500);  // 0.5 m/s, no push: stops in ~0.25 s
    std::printf("slider: held %.4f m/s, pushed over %.3f m/s, free %.3f m/s, coasting %.4f m/s\n", held, moves, free, stops);
    EXPECT_LT(std::fabs(held), 0.02f);
    EXPECT_NEAR(moves, 1.0f, 0.1f);
    EXPECT_NEAR(free, 3.0f, 0.01f);
    EXPECT_LT(std::fabs(stops), 0.02f);
}

}  // namespace
