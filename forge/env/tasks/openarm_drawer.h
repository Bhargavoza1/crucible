#pragma once
// openarm_drawer (Phase 14): OpenArm v2 cell, both arms. A small cabinet with two
// stacked drawers stands on the left half of the table, drawer fronts facing the robot;
// two whiteboard markers lie on the right half: one white with a blue cap, one black
// with a red cap. The left hand opens the top drawer (drawer 1), the right hand puts the
// red marker (kTarget) in it, the left hand closes the drawer, both hands go home. The
// blue marker is a distractor (it must stay out of the drawer). No language: always the
// red marker, always drawer 1.
//
// The arms, actions, control and IK are openarm_handover's (the cameras: the real
// robot's mounts and lenses, p15j: see cameras()) (the right arm is
// the left's mirror image across y = 0), changed for this scene's reach: the TCP box goes
// up to 0.34 m and down to y = -0.20 in the arm frame; the hand points down below 0.22 m
// (approach_z_lo / hi 0.22 / 0.30); the IK's rest posture (the posture its null space pulls
// to) is the arm with its TCP low in front (work_goal), not the start posture, so both
// arms reach the cabinet and across the middle; within 4-10 cm of home it blends to the
// start posture (gain 0.5), and within 4 cm its joint targets are the start posture's,
// so a hand sent home ends in the start pose. Start (p15k): one of the real robot's 204
// recorded start postures (Kartik Rana's NIATphysicalAI/openarm_marker_drawer_3cam, the
// first frame of each episode: openarm_drawer_starts.h); home: their mean: the hands low in
// front, beside the cabinet (left) and over the markers' side (right), the TCPs at about
// (0.45, +0.36, 0.14) and (0.45, -0.31, 0.17), fingers forward; the head camera sees both.
//
// The cabinet (the CAD model: 200 x 170 x 210 mm, handles 47 mm out of the drawer fronts;
// drawn from its STL parts, nothing left out: tools/drawer_to_cmesh.py makes
// openarm_drawer.cmesh) stands with its front face at x = 0.585, centered at y = 0.10 (p15n:
// where Kartik Rana's is: fitted to its corners and handles in his head camera's frame, the
// camera checked on his recordings' gripper positions; x 0.57-0.60 by the fit's table height;
// before: x 0.53, y 0.12, 4-7 cm too near, and his wrist cameras saw its front where ours saw
// its side). p15s: with randomize, each episode moves it (its frame's origin, the front face's
// middle on the table) by up to +-3 cm in x and y and turns it by up to +-5 degrees about the
// vertical there (cab_shift, cab_turn: the real cabinet is put down by hand; the range is an
// assumption, not measured). The table's front edge is at x = 0.273 (kTableFront: fitted the same way; the
// physics' table is still the whole z = 0 plane, nothing reaches behind the edge). It
// is a body on three joints (slide x, slide y, hinge z), each held to its episode's value
// within +-0.1 mm (+-0.5 mrad) by its limits, moved per env (EnvView::rand_limit_shift;
// solver contacts need a body that can move); each drawer is its child on a slide joint along -x (opening toward the robot, 0
// to 13 cm, dry friction 4 N, damping 5 N s/m). Collision: boxes cut to the CAD sizes (the cabinet's walls,
// bottom, shelf and top; each drawer's front, floor, walls and its D-shaped handle: the
// grip bar and both legs). The cabinet and drawers touch the arms, the pads and the
// markers, not the table and not each other (contype 8, conaffinity 2 | 4 | 16); the parts
// nothing reaches (the cabinet's back, bottom and shelf, drawer 2's inside) do not
// collide. A marker: a round capsule, 18 mm thick, 135 mm end to end, 20 g, contype 1 |
// 16, conaffinity 1; it rolls (its turning is damped: no rolling friction in the solver);
// drawn (the cmesh) as two cylinders: the body (95 mm) and the cap (40 mm, 19 mm).
// Friction per material (the env's friction 0.8-1.2 times the larger factor of the two
// shapes): rubber finger pads 1.0, the table 0.5, the arms' housings 0.4, wood 0.35, the
// marker's plastic 0.3.
//
//   action (16, p15c: the real robot's layout, LeRobot's bi_openarm_follower order): right
//      arm joints 1-7, right gripper, left arm joints 1-7, left gripper. A joint: its
//      position target moves kJointStep (0.1 rad) * a per step (a cut to +-1: at most 3
//      rad/s), from the last target, kept in the joint's range; a gripper: -1 open, +1
//      closed. (Before p15c: TCP moves through the IK, 10 numbers; the expert still plans
//      that way, and its IK's joint targets become its action.) On the real robot the
//      policy's wrapper does the same: each joint's target starts at the measured position
//      and moves kJointStep * a per step (16 absolute targets to the robot, at 30 Hz); a
//      gripper's target is gripper_state() of finger_open * (1 - a) / 2.
//   obs (96): the real robot's state (0-15, the action's order: joint positions in rad,
//      each gripper as the real robot reports it: gripper_state(), motor rad, 0 closed); joint positions (16-33), joint
//      velocities (34-51), per hand (left, right) TCP position (3), sin and cos of the turn
//      (2), finger opening (1) (52-63); the target (red) marker's position (3) and
//      quaternion w x y z (4, w >= 0) (64-70), the blue one's (71-77), drawer 1's and
//      drawer 2's opening (m, 78-79), last action (80-95). A policy for the real robot
//      sees only 0-15 (the student's state) and the cameras.
//   stages (stage(); task_state keeps the highest per episode, max_stage()):
//      0 start, 1 drawer 1 open (>= 10 cm), 2 the right hand holds the red marker, 3 the
//      red marker in drawer 1 (resting inside it, held by neither hand), 4 drawer 1
//      closed (< 1 cm) with it inside, 5 done. Every stage is a state check.
//   done: the red marker in drawer 1, the blue one not, drawer 1 closed, drawer 2 closed
//      (< 2 cm), both hands open, back within 4 cm of home, each arm joint within 0.1 rad
//      of the start posture (the recordings' mean: their last frames end there too, mean
//      within 0.19 rad).
//   control: 30 Hz (physics 1/600 s x 20; p15a: the real OpenArm's recordings run at 30 fps).
//      The motors (p15r: as the real robot, measured on Kartik Rana's recordings with
//      tools/real_motion_check.py): LeRobot's OpenArm defaults kp 240 240 240 240 24 31 25,
//      kd 5 5 3 5 0.3 0.3 0.3, the gripper kp 25 kd 0.3 (its motor's units; the finger
//      joint's x kGripperReal^2), and NO gravity feed-forward (the real follower's elbows
//      sit 22 mrad below their targets while still, its wrists 13: its PD holds the arm
//      against gravity; before p15r the sim compensated gravity fully). The expert asks
//      for the sag on top (it sees the true state, as a teleoperator watching the arm).
//      The gains are always LeRobot's defaults, never randomized (p15s: the real robot runs
//      them as they are; the replay of its recordings matched them without changes).
//   robot noise (p15r; CRUCIBLE_ROBOT_NOISE=off: none), drawn per episode: a dead time
//      of 0-30 ms between the action and the motors (the policy's compute; the motors' own response is the physics): the target in effect over
//      a step is the time-average of the last and this step's (the real one switches within
//      the step); the robot's state (0-15) read with a calibration offset per
//      joint (+-5 mrad: an assumption, not measurable from the recordings) and per-step noise
//      (0.15 mrad, the real reading's jitter; the grippers 0.1).
//   episode: ends (terminated) when done; at most 900 steps (30 s).
//   reward: success +20 at the done step; penalties per second, both arms: joint_limits,
//      arms, table, push (a marker sliding on the table, not held), approach (a hand fast
//      near a marker it does not hold), jerk, action_rate (openarm_handover's weights; the
//      joints only); grip_switch (p15w: w_grip_switch x each gripper action's change per
//      step, 0.05: a full open <-> close switch costs 0.1, a flicker of dozens costs several;
//      the +20 for success dwarfs the few switches the task needs);
//      wrong (-5 per second the blue marker is in drawer 1). progress (dense,
//      potential-based, w_progress 1): before the red marker is in: up to 1 (the left
//      hand at drawer 1's handle while it is closed) + up to 4 (drawer 1's opening) +
//      the right hand's part: up to 1 (at the red marker), +2 holding it, + up to 4
//      (carried near the place point above the open drawer); once it is in: 20 + up to
//      4 (drawer 1 closing) + up to 1 (the left hand at the handle while it is open) +
//      up to 2 per hand (home, once closed). At most about 31.
//   reset: both arms at one of the 204 real start postures (random), each joint +- 0.03
//      rad (uniform, kept in the joint's range), the fingers as that start's grippers
//      (p15m: mostly fully open, some part open or closed); one whose fingertips come within
//      1 cm of the table or the cabinet is drawn again (p15k), both
//      drawers closed; the markers flat on the right half (x 0.36-0.44, y -0.10 to
//      -0.26: where the right hand picks them reliably; 6 cm or more apart), each long side within +-30 degrees of the right arm's
//      preferred grip there; which one is nearer: random. Randomization: table friction
//      0.6-1.2, marker mass x0.5-2.
//   expert (scripted, true state; each arm in its arm frame). About 98 in 100 episodes
//      end done (CPU, 64 envs: 64; with record_app's DART noise ~88%); collect demos with --only_success true. The tilted
//      hand holds the round marker by its lowest pads; it lifts it slowly the first few cm.
//     left:  drawer 1 open less than 10 cm (or holding the
//            bar and below open_goal), the marker not in   -> fingers part open, over the
//                                                            grip bar, down (one finger in
//                                                            the handle's opening), pinch
//                                                            the bar, pull to ~12 cm, let go
//            the marker in (and still, after its drop),
//            the right hand clear                          -> pinch it again, push it closed
//            else                                          -> part open, straight up 10 cm,
//                                                            then wide open, home
//     right: holding the red marker, the drawer open
//            >= 10 cm and the left hand home               -> high (0.33 m) over the drop
//                                                            point (the marker along y); within
//                                                            2 cm of it, its low end over the
//                                                            walls: fingers wide open at once,
//                                                            it falls in (the hand never goes
//                                                            down into the drawer)
//            holding it, else                              -> carry it high (0.33 m) to the
//                                                            wait point and wait
//            the red marker on the table                  -> pick it (its middle under
//                                                            the lowest pads)
//            else                                          -> wide open, up, home
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "forge/dynamics/articulated.h"
#include "forge/dynamics/robot_work.h"
#include "forge/env/env_view.h"
#include "forge/env/tasks/openarm_drawer_starts.h"
#include "forge/math/quat.h"
#include "forge/robots/actuators.h"
#include "forge/robots/ik.h"
#include "forge/robots/urdf.h"
#include "forge/solver/constraint_model.h"
#include "forge/solver/constraints.h"
#include "forge/util/rng.h"

namespace forge {

struct OpenArmDrawerTask {
    static constexpr const char* kName = "openarm_drawer";
    static constexpr const char* kUrdf = "robots/openarm/openarm_cell_bimanual.urdf";
    static constexpr bool kFloating = false;
    static constexpr int kArm = 7, kJoints = 9, kSides = 2, kPads = 10, kMaxQ = 40, kMaxCaps = 24;
    static constexpr float kPadOut = 0.0025f;  // pads stand this far out of the finger face (p14p)
    static constexpr int kObsDim = 96, kActDim = 16, kMaxEpisodeSteps = 900;  // 30 s
    // obs blocks (p15c): the real robot's state, joint positions, velocities, the hands (6 each),
    // marker k at kObsMarker + 7 k, the drawers, the last action
    static constexpr int kObsRobot = 0, kObsQ = 16, kObsQd = 34, kObsHand = 52, kObsMarker = 64, kObsDrawer = 78,
                         kObsLast = 80;
    // the action / robot state (p15c): arm s's joints at act_off(s) .. + 6, its gripper at + 7
    // (right arm first, as the real robot's recordings)
    static constexpr int kRobotDim = 16;
    FORGE_HD static int act_off(int s) { return s == 1 ? 0 : 8; }
    static constexpr float kJointStep = 0.1f;  // rad per step at action 1 (3 rad/s at 30 Hz)
    // A gripper in the robot's state, as the real robot reports it (LeRobot's gripper.pos): the
    // gripper motor's angle, 0 closed, open toward + on the left and - on the right (as our
    // finger joints), 60 deg (1.047 rad) fully open where our finger joint is at 0.7854.
    // Taken as linear (the real linkage may not be: check with a real recording).
    static constexpr float kGripperReal = 1.0471976f / 0.7854f;
    // Open (p15m): the finger joint's full range (0.7854 rad = the real motor's 1.047 rad): the
    // real robot opens this far (Kartik Rana's recordings start there: right -1.047, left
    // +1.047 in 191 and 194 of 204 episodes); before: 0.5, the fingers half open in the
    // wrist cameras' view, where the real ones are out of it.
    static constexpr float kFingerOpenReal = 0.7854f;
    FORGE_HD static float gripper_state(int s, float opening) { return kGripperReal * ms(s) * opening; }

    // 30 Hz control (p15a, was 50): the configs' physics_dt x decimation must match
    static constexpr int kControlHz = 30, kDecimation = 20;
    static constexpr float kPhysicsDt = 1.0f / 600.0f;
    // task_state: the arm joints' velocities before this step's physics (14, jerk), the
    // progress potential after the last step (1), the highest stage this episode (1); p15r:
    // the commanded targets (18: what the policy asked for, ctrl's layout; the motors get
    // them after the dead time), last step's (18), the dead time (1: the share of a step the
    // last target stays in effect), the reading's calibration offsets (16, the robot state's
    // order), the grip offsets (2, per side, finger rad toward closed)
    static constexpr int kCmdSlot = 16, kPrevCmdSlot = 34, kDelaySlot = 52, kCalSlot = 53, kGripSlot = 69;
    static constexpr int kTaskState = 71, kPhiSlot = 14, kStageSlot = 15;
    // task input (p15r, replay_app): 1 number, a real start's index (0 .. 203: that start
    // exactly, no start noise; < 0 or no input: random, as before)
    static constexpr int kTaskInputDim = 1;
    // the motors (p15r: LeRobot's OpenArm defaults; the fingers: the gripper motor's 25 / 0.3
    // in the finger joint's units, x kGripperReal^2)
    static constexpr float kKp[7] = {240, 240, 240, 240, 24, 31, 25};
    static constexpr float kKv[7] = {5.0f, 5.0f, 3.0f, 5.0f, 0.3f, 0.3f, 0.3f};
    static constexpr float kGripKp = 25.0f, kGripKv = 0.3f;
    static constexpr int kMarkers = 2, kBlue = 0, kRed = 1;
    // the marker that goes in the drawer and the distractor (the obs lists the target first)
    static constexpr int kTarget = kRed, kOther = kBlue;
    static constexpr float kMarkerHalfX = 0.0675f, kMarkerR = 0.009f;  // the marker: half length (its x), radius
    static constexpr int kDrawers = 2;
    // the drawers' sliding resistance: dry friction (frictionloss, N; it holds still under a
    // smaller push) plus damping
    static constexpr float kDrawerFriction = 4.0f;  // N
    static constexpr float kDrawerDamping = 5.0f;   // N s / m
    static constexpr float kMarkerRollDamping = 5e-5f;  // N m s / rad, on each turning dof of a marker
    // friction factors per material (Phase 14; a contact: the env's friction x the larger of its
    // two shapes'): pad on marker or handle 1.0, marker on table 0.5, on wood 0.35
    static constexpr float kFrictionPad = 1.0f, kFrictionArm = 0.4f, kFrictionWood = 0.35f, kFrictionMarker = 0.3f,
                           kFrictionTable = 0.5f;
    enum { kStart = 0, kOpened, kHeld, kInDrawer, kClosed, kDone, kStages };

    // ---- the cabinet (cabinet frame: x 0 at the front face, back at 0.17; y 0 at the
    // middle, +-0.1; z 0 on the table; the drawers' frames are the same at opening 0) ----
    struct BoxDef {
        float c[3], h[3];  // center, half sizes
    };
    static constexpr int kCabBoxes = 6, kDrawerBoxes = 8;
    static constexpr float kDrawerDz = -0.1016f;  // drawer 2 (bottom) is drawer 1 moved down by this
    FORGE_HD static BoxDef cabinet_box(int k) {
        const BoxDef b[kCabBoxes] = {
            {{0.085f, 0.09625f, 0.105f}, {0.085f, 0.00375f, 0.105f}},     // left wall (+y)
            {{0.085f, -0.09625f, 0.105f}, {0.085f, 0.00375f, 0.105f}},    // right wall
            {{0.16625f, 0.0f, 0.105f}, {0.00375f, 0.0925f, 0.105f}},      // back
            {{0.08125f, 0.0f, 0.00325f}, {0.08125f, 0.0925f, 0.00325f}},  // bottom
            {{0.08125f, 0.0f, 0.1057f}, {0.08125f, 0.0925f, 0.0025f}},    // shelf between the drawers
            {{0.08125f, 0.0f, 0.2075f}, {0.08125f, 0.0925f, 0.0025f}},    // top
        };
        return b[k];
    }
    // drawer d (0: top, drawer 1; 1: bottom, drawer 2): box k in its frame
    FORGE_HD static BoxDef drawer_box(int d, int k) {
        const float dz = d == 0 ? 0.0f : kDrawerDz;
        const BoxDef b[kDrawerBoxes] = {
            {{-0.0015f, 0.0f, 0.1584f}, {0.006f, 0.1f, 0.0516f}},           // front (top drawer's)
            // floor (top 0.1101). The CAD floor is 5 mm thick; the box goes 25 mm down (into the
            // empty space over the drawer below; drawers do not touch each other): a dropped
            // marker sinks ~1.5 cm into it for a moment, and a thin box would let it through
            {{0.0835f, 0.0f, 0.0976f + dz}, {0.079f, 0.0924f, 0.0125f}},
            {{0.0835f, 0.0899f, 0.1562f + dz}, {0.079f, 0.0025f, 0.0461f}},  // left wall
            {{0.0835f, -0.0899f, 0.1562f + dz}, {0.079f, 0.0025f, 0.0461f}},  // right wall
            {{0.16f, 0.0f, 0.1562f + dz}, {0.0025f, 0.0874f, 0.0461f}},     // back wall
            // the handle (the CAD's D shape, 10 mm thick): the grip bar 9 mm deep x 74 mm, 37 mm
            // in front of the drawer front, held by two legs 10 mm wide (the opening between them:
            // 72 mm x 37 mm)
            {{-0.0491f, 0.0f, 0.1546f + dz}, {0.0045f, 0.037f, 0.005f}},      // grip bar
            {{-0.02755f, 0.041f, 0.1546f + dz}, {0.02005f, 0.005f, 0.005f}},  // left leg
            {{-0.02755f, -0.041f, 0.1546f + dz}, {0.02005f, 0.005f, 0.005f}}, // right leg
        };
        BoxDef r = b[k];
        if (d == 1 && k == 0) r = BoxDef{{-0.0015f, 0.0f, 0.05235f}, {0.006f, 0.1f, 0.05235f}};  // bottom front
        return r;
    }
    FORGE_HD static float floor_top(int d) { return 0.1101f + (d == 0 ? 0.0f : kDrawerDz); }
    // the drawer's inside (its frame): x, y ranges inside its walls
    static constexpr float kInsideX0 = 0.0045f, kInsideX1 = 0.1575f, kInsideY = 0.0874f;

    struct Params {
        int q[kSides][kJoints] = {}, d[kSides][kJoints] = {};
        float sgn[kJoints] = {-1, -1, -1, 1, -1, -1, -1, -1, -1};  // right joint = sgn * the mirrored left joint
        IkJoints ik;
        float start[kSides][kJoints] = {};  // the start posture (arm frame: the right's mirrored, sgn), fingers
        float home_turn[kSides] = {};        // the hand's turn there (arm frame)
        int hand = 0, hand_r = 0;
        int cab_body = 0, cab_qx = 0, cab_qy = 0, cab_qr = 0;  // p15s: slide x, slide y, hinge z
        int drawer_body[kDrawers] = {}, drawer_q[kDrawers] = {}, drawer_d[kDrawers] = {};
        int marker_body[kMarkers] = {}, marker_q[kMarkers] = {}, marker_d[kMarkers] = {};
        float tcp[3] = {-0.00143f, 0.0f, -0.1635f};
        float home_tcp[kSides][3] = {};  // the TCP at the start posture (arm frame)
        float turn0 = 0.0f;
        // the scene
        float cab[3] = {0.585f, 0.10f, 0.0f};  // the cabinet frame's origin (world): front face, middle, table (p15n)
        float cab_shift = 0.03f, cab_turn = 0.0872665f;  // p15s, randomize: +- this in x and y (m), turned +- (rad)
        float open_max = 0.13f;     // drawer travel
        float open_goal = 0.12f;    // the expert opens drawer 1 this far
        float open_ok = 0.10f;      // stage 1, and the right hand may place from here
        float closed_ok = 0.01f, closed_other = 0.02f;  // done: drawer 1, drawer 2 closed
        float place_x = 0.045f, place_y = 0.0f;  // the place point: drawer 1's frame (the open part; toward the right arm)
        float inside_margin = -0.001f;  // negative: a marker lying against a wall (contact sinks it ~1 mm) is in
        // where the markers spawn (the right arm's frame): the part of openarm_stack's area the
        // tilted hand picks the round marker from reliably (not far out, not near the arm's
        // base, 10 cm or more from the middle / the drawer)
        float area_x[2] = {0.36f, 0.44f}, area_y[2] = {0.10f, 0.26f};
        float hole_x = 0.36f, hole_y[2] = {0.03f, 0.24f};
        float corner_x = 0.45f, corner_y = -0.02f;
        float marker_gap = 0.06f, spawn_yaw = 0.52f;
        float box_lo[3] = {0.22f, -0.20f, 0.012f}, box_hi[3] = {0.60f, 0.45f, 0.34f};
        float turn_c[3] = {-1.52f, 0.689f, 3.142f};
        float max_turn = 1.0f;
        bool keep_level = false;  // holding a marker: point the hand so it stays level (openarm_handover's rule)
        float pick_down[2] = {1.0f, 1.25f};
        float approach_z_lo = 0.22f, approach_z_hi = 0.30f;
        // the IK's rest posture is found from the cell's home joints through this TCP (the start
        // posture before p15k: beside and above the cabinet), then to work_goal: the posture the
        // expert was made with (from the real start the IK would end in another, the wrist near
        // its limits)
        float rest_via[3] = {0.50f, 0.28f, 0.32f};
        // move (m) and turn (rad) at action 1, per control step: the 50 Hz values x 50 / 30, so
        // the same action is the same speed (m/s) at 30 Hz, and the expert's speeds still hold
        float move = 0.02f * 50.0f / float(kControlHz), turn = 0.1f * 50.0f / float(kControlHz), finger_open = kFingerOpenReal,
              max_speed = 0.35f;
        int ik_steps = 3;
        float posture_gain = 0.2f, upright_gain = 0.5f;
        float home_posture_gain = 0.5f, home_near = 0.04f, home_far = 0.10f;  // near home: pull to the start posture
        float work_goal[3] = {0.42f, 0.10f, 0.16f};  // the IK's rest posture: the arm's TCP here (left arm frame)
        float start_noise = 0.03f;  // a real start + this much (uniform, rad) per joint
        // a start whose fingertips (pads, TCP) come nearer than this to the table or the
        // cabinet's and drawers' boxes (handles included) is drawn again (the real starts' lowest
        // fingertip: 2.4 cm over the table; start_noise moves a fingertip up to ~1.5 cm)
        float start_clear = 0.01f;
        int start_tries = 20;
        float done_dist = 0.04f, done_joint = 0.10f;  // done: TCP this near home, each arm joint this near (rad) the start
        // reward (openarm_handover's)
        float w_success = 20.0f, w_wrong = 5.0f;
        float w_limits = 2.0f, limit_soft = 0.95f, w_arms = 2.0f, w_table = 10.0f, table_touch = 0.002f;
        float w_push = 80.0f, w_approach = 4.0f, approach_speed = 0.15f, approach_dist = 0.06f;
        float w_jerk = 1e-5f, w_rate = 1.0f;
        float w_grip_switch = 0.05f;  // p15w: per unit of a gripper action's change in one step
        float w_progress = 1.0f, phi_in = 20.0f, phi_reach = 1.0f, phi_grasp = 2.0f, phi_carry = 2.0f,
              phi_drawer = 4.0f, phi_home = 2.0f;
        float phi_reach_dist = 0.10f, phi_carry_far = 0.20f, phi_carry_near = 0.02f, phi_home_dist = 0.05f;
        int ncap = 0;
        int cap_body[kMaxCaps] = {}, cap_side[kMaxCaps] = {};
        float cap_pos[kMaxCaps][3] = {}, cap_axis[kMaxCaps][3] = {}, cap_r[kMaxCaps] = {}, cap_hl[kMaxCaps] = {};
        float lim_lo[kSides][kArm] = {}, lim_hi[kSides][kArm] = {};
        float jlo[kSides][kArm] = {}, jhi[kSides][kArm] = {};  // the joints' ranges (the targets stay inside)
        float touch = 0.002f;
        int pad_body[kSides][kPads] = {}, pad_side[kSides][kPads] = {};
        float pad_pos[kSides][kPads][3] = {}, pad_r[kSides][kPads] = {};
        // expert
        // finger opening (finger joint, rad): the pads' gap is about 0.19 * opening - 2 * kPadOut;
        // an 18 mm marker fills it at about 0.12, the 10 mm handle bar at about 0.08 (p14p)
        float exp_hold_lo = 0.012f, exp_hold_hi = 0.14f, exp_empty = 0.02f, exp_hold_dist = 0.06f;  // holding a marker
        // the handle: the left hand pinches the grip bar at its middle (+ pinch_dy, pinch_dz),
        // the closing axis turned pinch_turn from the preferred turn (about 20 degrees from x:
        // the finger behind the bar fits the 38 mm gap to the drawer front with its real
        // shape, p14n), the fingers open bar_open around it
        float pinch_dy = 0.0f, pinch_dz = 0.0f, pinch_turn = -0.40f;
        // (the pads stand kPadOut out of the faces, p14p: the bar fills them at about 0.08, held
        // below bar_open - bar_held)
        float bar_open = 0.12f, bar_hold_hi = 0.13f, bar_tol = 0.012f, bar_held = 0.025f;
        float exp_xy = 0.006f, exp_turn = 0.08f, exp_z = 0.005f;
        // the left hand closes on the bar within this height of its middle (p15n: with the cabinet
        // further away the stretched arm's tilted hand rests a finger on the bar 5.5 mm above it;
        // the 10 mm bar is still between the pads; aiming lower does not get it down)
        float bar_z = 0.008f;
        // the TCP's lowest grasp height (p15x: 14 mm, was 17: higher, the pads closed above the
        // round marker's middle and squeezed it out of the grip while lifting: 9 of 64 envs
        // closed, lost it and closed again, up to 80 gripper switches in an episode of the IK
        // data; at 14 mm 1 of 64. 12 mm: also 1, but the pads touch the table more)
        float grasp_z_min = 0.014f, pick_shift = 0.022f;
        // over the marker (within pick_preshape_xy) the right hand closes its fingers to pick_open
        // before the grasp (p15m: from the real full opening, 0.785, closing pushed the round
        // marker away: 5 grasps in one episode; the pick was made with 0.5)
        float pick_open = 0.5f, pick_preshape_xy = 0.06f;
        float hover_dz = 0.06f, carry_z = 0.33f, return_z = 0.27f;
        float place_xy = 0.02f, place_gain = 0.25f, place_speed = 0.12f, carry_speed = 0.25f, release_open = 0.16f;
        float lift_speed = 0.1f, lift_slow_z = 0.08f, settled_speed = 0.02f;  // settled_speed: the dropped marker has stopped (m/s)  // lift the picked marker this slowly up to this TCP height
        // drop the marker when it is within place_xy of the drop point and its low end this high
        // (world z), at once. drop_still (m/s; off: 100) would also wait for the marker to stop
        // swinging: an ACT policy cannot see that in its images, so it learned to hover and
        // never let go (0 / 50, the drop was "wait or open" from the same picture)
        float drop_clear = 0.22f, drop_still = 100.0f;
        float wait_dy = 0.22f;                // the wait point: the place point moved this far toward the right arm
        float handle_hover = 0.08f;           // above the bar before going down to it
        float turn_first = 0.3f;              // to the handle: still to turn more than this (rad): slower and higher
        float leave_dz = 0.02f;               // leaving the handle: part open up to handle_hover + this, then wide open (wide open lower, a finger hits the drawer front)
        float drawer_tol = 0.004f;            // closing: the drawer this near 0: let go
        float drawer_regrip = 0.008f;         // still on the bar, push again only past this (opening the fingers moves the drawer ~1 mm: no grip / let-go loop)
        float meet_turn = -1.5707963f;        // closing axis along x: pinching the bar, placing the marker
        float expert_speed = 0.4f, expert_return_speed = 0.3f, expert_land_speed = 0.1f, expert_pull_speed = 0.25f;
        float slow_dist = 0.04f, slow_min = 0.1f;
        float turn_near_lo = 0.04f, turn_near_hi = 0.10f;
        float clear_dist = 0.12f, clear_z = 0.22f;  // the right hand clear of the drawer (to close it)
        float clear_home = 0.05f;             // the left hand clear: this near home
        float exp_reopen = 0.10f, exp_place_open = 0.10f;  // the left opens drawer 1 again below this; the right places above this
        bool randomize = true;
        float friction_lo = 0.8f, friction_hi = 1.2f, mass_lo = 0.5f, mass_hi = 2.0f;
        // p15r: the motors and the robot's noise (see the file's top)
        float gravity_comp = 0.0f;  // the share of gravity the motors' feed-forward holds (the real one: 0)
        bool robot_noise = true;    // CRUCIBLE_ROBOT_NOISE=off: false
        float delay_max = 0.9f;     // the dead time, a share of a step (0.9: 30 ms)
        // closed finger targets this far past closed (rad). 0: the real policy's wrapper sends
        // exactly closed (gripper_state 0), and the sim then holds the marker as the real robot
        // does (its finger stops at about 0.24 rad: 0.32 rad of the motor; the recordings: 0.31-
        // 0.34); A wider range (-0.03 .. 0.06) made the
        // expert's right hand lose the marker in 1 of 3 episodes (squeezed out of the tilted grip).
        float grip_lo = 0.0f, grip_hi = 0.0f;
        float q_cal = 0.005f;       // calibration offset per joint, +- (rad)
        float q_noise = 0.00015f, grip_noise = 0.0001f;  // reading noise per step (rad, Gaussian sigma)
        float kp_arm[kArm] = {kKp[0], kKp[1], kKp[2], kKp[3], kKp[4], kKp[5], kKp[6]};  // the arm motors' kp (a device copy)
    };

    // ---- host ----
    static void urdf_options(UrdfOptions&) {}
    static std::vector<int> joint_bodies(const RobotModel& m, int side) {
        const std::string s = side == 0 ? "openarm_left_" : "openarm_right_";
        std::vector<int> j;
        for (int k = 1; k <= kArm; ++k) j.push_back(m.joint_index(s + "joint" + std::to_string(k)));
        j.push_back(m.joint_index(s + "finger_joint1"));
        j.push_back(m.joint_index(s + "finger_joint2"));
        for (int b : j)
            if (b < 0) throw std::runtime_error("openarm_drawer: needs " + s + "joint1-7 and finger_joint1-2");
        return j;
    }
    // A body on a slide (or, hinge: a hinge) joint (axis in the parent frame), uniform box
    // inertia; returns it.
    static int add_slide_body(RobotModel& m, const std::string& name, int parent, Vec3 axis, Vec3 pos, float mass,
                              Vec3 half, float lo, float hi, bool hinge = false) {
        const int b = m.nbody();
        m.body_name.push_back(name);
        m.joint_name.push_back(name + (hinge ? "_hinge" : "_slide"));
        m.parent.push_back(parent);
        m.jtype.push_back(hinge ? kJointRevolute : kJointPrismatic);
        m.qadr.push_back(m.nq);
        m.dadr.push_back(m.nv);
        m.dof_body.push_back(b);
        m.jaxis.insert(m.jaxis.end(), {axis.x, axis.y, axis.z});
        m.body_pos.insert(m.body_pos.end(), {pos.x, pos.y, pos.z});
        m.body_quat.insert(m.body_quat.end(), {0.0f, 0.0f, 0.0f, 1.0f});
        m.mass.push_back(mass);
        m.com.insert(m.com.end(), {0.0f, 0.0f, 0.0f});
        const float x2 = half.x * half.x, y2 = half.y * half.y, z2 = half.z * half.z;
        m.inertia.insert(m.inertia.end(), {mass * (y2 + z2) / 3.0f, 0.0f, 0.0f, 0.0f, mass * (x2 + z2) / 3.0f, 0.0f, 0.0f,
                                           0.0f, mass * (x2 + y2) / 3.0f});
        m.joint_lower.push_back(lo);
        m.joint_upper.push_back(hi);
        m.joint_effort.push_back(0.0f);
        m.joint_damping.push_back(0.0f);
        m.joint_limited.push_back(true);
        if (!m.dof_armature.empty()) m.dof_armature.push_back(0.0f);
        if (!m.dof_damping.empty()) m.dof_damping.push_back(0.0f);
        m.nq += 1;
        m.nv += 1;
        return b;
    }
    static void edit_model(RobotModel& m) {
        // collision filter (as openarm_handover): the arms touch each other, not themselves
        auto side_mask = [&](int body, int& ct, int& ca) {
            const std::string& n = m.body_name[size_t(body)];
            if (n.find("openarm_left") != std::string::npos) ct = 3, ca = 4;
            if (n.find("openarm_right") != std::string::npos) ct = 5, ca = 2;
        };
        for (auto& c : m.capsules) side_mask(c.body, c.contype, c.conaffinity);
        for (auto& sp : m.spheres) side_mask(sp.body, sp.contype, sp.conaffinity);
        // friction per material (factors; a contact uses the larger of its two shapes', times
        // the env's friction, 0.8-1.2): rubber finger pads 1.0, the arms' housings 0.4
        for (auto& c : m.capsules) c.friction = kFrictionArm;
        for (auto& sp : m.spheres) sp.friction = kFrictionPad;
        // The hands' and fingers' shapes as their meshes (p14l). The URDF gives each finger
        // one capsule at its root and three 4 mm pad spheres at its tip, and the hand housing
        // one sphere: the middle 5 cm of a finger collided with nothing (drawn fingers went into
        // the drawer front and the marker). Boxes fitted to the meshes (openarm_cell.cmesh) in
        // slices along the finger (7.4 mm) and the hand (16 mm), each slice's bounds; the finger
        // boxes inset 3 mm sideways (the finger is a slanted strut: a slice's bounds stick out
        // past the mesh, and a finger stopped on a handle leg that its mesh cleared by 4 mm).
        // Up to ~3 mm of a drawn finger can still go into something. The finger tips keep the pads
        // alone (p14m: a tip box face-to-face with the thin grip bar and the round marker gave
        // box-box / box-capsule contacts that slipped: no drawer opened, markers slid out);
        // the blades' boxes sit behind the pads' surface, out of a grasp's way.
        // The finger tip's face (p14p): the 3 pads are 2 cm apart, so a marker could sink between
        // them. Two smaller pads per finger fill the gaps (1 cm apart), rubber, the same row.
        // (A capsule through the pads made the marker squeeze out of the tilted grip.)
        {
            std::vector<RobotModel::Sphere> extra;
            for (const auto& sp : m.spheres) {
                const std::string& n = m.body_name[size_t(sp.body)];
                if (n.find("_finger") == std::string::npos || fabsf(sp.pos.x) > 1e-4f) continue;  // the middle pad
                for (float dx : {-0.01f, 0.01f}) {
                    RobotModel::Sphere q = sp;
                    q.pos.x += dx;
                    q.radius -= 0.001f;
                    extra.push_back(q);
                }
            }
            for (const auto& q : extra) m.spheres.push_back(q);
            // The soft contact lets a squeezed marker sink ~3 mm into the pads. The pads sit
            // flush with the drawn finger face, so that 3 mm showed as the marker inside the
            // finger. Real fingers carry rubber pads: move ours 2.5 mm out of the face.
            for (auto& sp : m.spheres) {
                if (m.body_name[size_t(sp.body)].find("_finger") == std::string::npos) continue;
                sp.pos.y += sp.pos.y > 0.0f ? kPadOut : -kPadOut;
            }
        }
        struct HandBox {
            const char* body;
            float c[3], h[3];
            bool tip;
        };
        static const HandBox kHandBoxes[] = {
            {"openarm_left_ee_inner_finger", {0.0100f, -0.0010f, -0.0837f}, {0.0145f, 0.0046f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {0.0100f, -0.0041f, -0.0763f}, {0.0145f, 0.0039f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {0.0073f, -0.0055f, -0.0689f}, {0.0171f, 0.0044f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {-0.0001f, -0.0061f, -0.0616f}, {0.0226f, 0.0050f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {-0.0101f, -0.0070f, -0.0542f}, {0.0133f, 0.0058f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {-0.0145f, -0.0068f, -0.0469f}, {0.0090f, 0.0113f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {-0.0145f, -0.0076f, -0.0396f}, {0.0090f, 0.0108f, 0.0037f}, false},
            {"openarm_left_ee_inner_finger", {-0.0145f, -0.0042f, -0.0322f}, {0.0090f, 0.0095f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {0.0100f, 0.0011f, -0.0837f}, {0.0145f, 0.0047f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {0.0100f, 0.0041f, -0.0763f}, {0.0145f, 0.0042f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {0.0073f, 0.0054f, -0.0689f}, {0.0171f, 0.0044f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {-0.0003f, 0.0061f, -0.0616f}, {0.0224f, 0.0050f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {-0.0101f, 0.0070f, -0.0542f}, {0.0134f, 0.0058f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {-0.0145f, 0.0069f, -0.0469f}, {0.0090f, 0.0113f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {-0.0145f, 0.0075f, -0.0396f}, {0.0090f, 0.0108f, 0.0037f}, false},
            {"openarm_left_ee_outer_finger", {-0.0145f, 0.0042f, -0.0322f}, {0.0090f, 0.0095f, 0.0037f}, false},
            {"openarm_left_ee_base_link", {0.0141f, 0.0068f, -0.1025f}, {0.0310f, 0.0349f, 0.0080f}, false},
            {"openarm_left_ee_base_link", {0.0066f, 0.0016f, -0.0865f}, {0.0385f, 0.0461f, 0.0080f}, false},
            {"openarm_left_ee_base_link", {0.0066f, 0.0031f, -0.0705f}, {0.0385f, 0.0496f, 0.0080f}, false},
            {"openarm_left_ee_base_link", {0.0066f, 0.0033f, -0.0545f}, {0.0385f, 0.0492f, 0.0080f}, false},
            {"openarm_left_ee_base_link", {0.0066f, -0.0023f, -0.0385f}, {0.0385f, 0.0341f, 0.0080f}, false},
            {"openarm_right_ee_inner_finger", {0.0100f, 0.0010f, -0.0837f}, {0.0145f, 0.0046f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {0.0100f, 0.0041f, -0.0763f}, {0.0145f, 0.0039f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {0.0073f, 0.0055f, -0.0689f}, {0.0171f, 0.0044f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {-0.0001f, 0.0061f, -0.0616f}, {0.0226f, 0.0050f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {-0.0101f, 0.0070f, -0.0542f}, {0.0133f, 0.0058f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {-0.0145f, 0.0068f, -0.0469f}, {0.0090f, 0.0113f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {-0.0145f, 0.0076f, -0.0396f}, {0.0090f, 0.0108f, 0.0037f}, false},
            {"openarm_right_ee_inner_finger", {-0.0145f, 0.0042f, -0.0322f}, {0.0090f, 0.0095f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {0.0100f, -0.0011f, -0.0837f}, {0.0145f, 0.0047f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {0.0100f, -0.0041f, -0.0763f}, {0.0145f, 0.0042f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {0.0073f, -0.0054f, -0.0689f}, {0.0171f, 0.0044f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {-0.0003f, -0.0061f, -0.0616f}, {0.0224f, 0.0050f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {-0.0101f, -0.0070f, -0.0542f}, {0.0134f, 0.0058f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {-0.0145f, -0.0069f, -0.0469f}, {0.0090f, 0.0113f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {-0.0145f, -0.0075f, -0.0396f}, {0.0090f, 0.0108f, 0.0037f}, false},
            {"openarm_right_ee_outer_finger", {-0.0145f, -0.0042f, -0.0322f}, {0.0090f, 0.0095f, 0.0037f}, false},
            {"openarm_right_ee_base_link", {0.0141f, -0.0068f, -0.1025f}, {0.0310f, 0.0349f, 0.0080f}, false},
            {"openarm_right_ee_base_link", {0.0066f, -0.0016f, -0.0865f}, {0.0385f, 0.0461f, 0.0080f}, false},
            {"openarm_right_ee_base_link", {0.0066f, -0.0031f, -0.0705f}, {0.0385f, 0.0496f, 0.0080f}, false},
            {"openarm_right_ee_base_link", {0.0066f, -0.0033f, -0.0545f}, {0.0385f, 0.0492f, 0.0080f}, false},
            {"openarm_right_ee_base_link", {0.0066f, 0.0023f, -0.0385f}, {0.0385f, 0.0341f, 0.0080f}, false},
        };
        for (const HandBox& hb : kHandBoxes) {
            const int b = m.body_index(hb.body);
            if (b < 0) continue;
            RobotModel::Box bx{b, {hb.c[0], hb.c[1], hb.c[2]}, quat_identity(), {hb.h[0], hb.h[1], hb.h[2]}};
            bx.drawn = false;  // the cmesh draws the hand
            side_mask(b, bx.contype, bx.conaffinity);
            bx.friction = hb.tip ? kFrictionPad : kFrictionArm;
            m.boxes.push_back(bx);
        }
        const Params p0{};
        // the cabinet, held in place by its joints' limits (p15s: slide x, slide y, hinge z; each
        // env's place: the limits moved by rand_limit_shift); the drawers on it
        const int cab_x = add_slide_body(m, "cabinet_x", -1, {1, 0, 0}, {p0.cab[0], p0.cab[1], p0.cab[2]}, 0.1f,
                                         {0.01f, 0.01f, 0.01f}, -1e-4f, 1e-4f);
        const int cab_y = add_slide_body(m, "cabinet_y", cab_x, {0, 1, 0}, {0, 0, 0}, 0.1f, {0.01f, 0.01f, 0.01f},
                                         -1e-4f, 1e-4f);
        const int cab = add_slide_body(m, "cabinet", cab_y, {0, 0, 1}, {0, 0, 0}, 3.0f, {0.085f, 0.1f, 0.105f},
                                       -5e-4f, 5e-4f, true);
        // collide: false for the parts nothing can reach (the cabinet's back, bottom and shelf;
        // the inside of drawer 2, which stays closed): drawn only, out of the solver
        auto solid = [&](int body, const BoxDef& d, const float* rgb, bool collide = true) {
            RobotModel::Box bx{body, {d.c[0], d.c[1], d.c[2]}, quat_identity(), {d.h[0], d.h[1], d.h[2]}};
            bx.drawn = false;  // drawn from openarm_drawer.cmesh (the CAD model's meshes)
            bx.contype = collide ? 8 : 0, bx.conaffinity = collide ? 2 | 4 | 16 : 0;
            bx.friction = kFrictionWood;
            for (int i = 0; i < 3; ++i) bx.rgb[i] = rgb[i];
            m.boxes.push_back(bx);
        };
        const float wood[3] = {0.72f, 0.56f, 0.38f}, front[3] = {0.80f, 0.66f, 0.47f}, inside[3] = {0.62f, 0.48f, 0.32f},
                    bar[3] = {0.25f, 0.25f, 0.27f};
        for (int k = 0; k < kCabBoxes; ++k) solid(cab, cabinet_box(k), wood, k == 0 || k == 1 || k == 5);  // walls, top
        for (int d = 0; d < kDrawers; ++d) {
            const int b = add_slide_body(m, d == 0 ? "drawer1" : "drawer2", cab, {-1, 0, 0}, {0, 0, 0}, 0.4f,
                                         {0.08f, 0.1f, 0.05f}, 0.0f, p0.open_max);
            for (int k = 0; k < kDrawerBoxes; ++k)
                solid(b, drawer_box(d, k), k == 0 ? front : (k >= 5 ? bar : inside), d == 0 || k == 0 || k >= 5);
        }
        // the markers: a free body with a collision capsule (round, 135 mm end to end; long
        // side: x); drawn from openarm_drawer.cmesh (white or black body, blue or red cap)
        const Quat z_to_x = quat_from_axis_angle(Vec3{0, 1, 0}, 1.5707963f);
        for (int k = 0; k < kMarkers; ++k) {
            // add_free_box's body and box inertia (close to the cylinder's); the box itself goes
            const int b = add_free_box(m, k == kBlue ? "marker_blue" : "marker_red",
                                       {kMarkerHalfX, kMarkerR, kMarkerR}, 0.02f);
            m.boxes.pop_back();
            RobotModel::Capsule col{b, {0, 0, 0}, z_to_x, kMarkerR, kMarkerHalfX - kMarkerR, 1 | 16, 1};
            col.friction = kFrictionMarker;
            m.capsules.push_back(col);
        }
        m.validate();
        m.dof_armature.assign(size_t(m.nv), 0.0f);
        m.dof_damping.assign(size_t(m.nv), 0.0f);
        const float arm[kJoints] = {0.016f, 0.016f, 0.030f, 0.030f, 0.002f, 0.002f, 0.002f, 0.002f, 0.002f};
        const float damp[kJoints] = {1.0f, 1.0f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.6f, 0.6f};
        for (int s = 0; s < kSides; ++s) {
            const std::vector<int> j = joint_bodies(m, s);
            for (int k = 0; k < kJoints; ++k) {
                m.dof_armature[size_t(m.dadr[j[k]])] = arm[k];
                m.dof_damping[size_t(m.dadr[j[k]])] = damp[k];
            }
        }
        // the cabinet's joints: as its one slide before p15s (the hinge's: kg m^2, N m s / rad)
        for (int b : {cab_x, cab_y, cab}) m.dof_armature[size_t(m.dadr[b])] = 1.0f, m.dof_damping[size_t(m.dadr[b])] = 500.0f;
        for (int d = 0; d < kDrawers; ++d) {
            const int b = m.body_index(d == 0 ? "drawer1" : "drawer2");
            m.dof_armature[size_t(m.dadr[b])] = 0.05f, m.dof_damping[size_t(m.dadr[b])] = kDrawerDamping;
        }
        // dry friction on each drawer's slide: it stays where it is let go and does not drift
        m.dof_frictionloss.assign(size_t(m.nv), 0.0f);
        for (int d = 0; d < kDrawers; ++d)
            m.dof_frictionloss[size_t(m.dadr[m.body_index(d == 0 ? "drawer1" : "drawer2")])] = kDrawerFriction;
        // a marker rolls, but not far: damping on its turning (no rolling friction in the solver)
        for (int k = 0; k < kMarkers; ++k) {
            const int b = m.body_index(k == kBlue ? "marker_blue" : "marker_red");
            for (int i = 3; i < 6; ++i) m.dof_damping[size_t(m.dadr[b] + i)] = kMarkerRollDamping;
        }
        m.visuals.push_back({{0.55f, 0.0f, -1.015f}, {0.75f, 0.6f, 0.01f}, {0.42f, 0.43f, 0.45f}, -1});  // room floor
        m.name = "openarm_drawer";  // viewers draw it with openarm_drawer.cmesh (tools/drawer_to_cmesh.py)
        m.view_target = {0.42f, 0.05f, 0.10f};
        m.view_distance = 1.2f, m.view_yaw = 0.0f, m.view_pitch = 0.55f;
    }
    static Params make_params(const RobotModel& m) {
        Params p;
        if (const char* rn = std::getenv("CRUCIBLE_ROBOT_NOISE"))  // p15r: on (default) | off
            p.robot_noise = std::string(rn) != "off";
        if (m.nq > kMaxQ) throw std::runtime_error("openarm_drawer: nq too large");
        for (int s = 0; s < kSides; ++s) {
            const std::vector<int> j = joint_bodies(m, s);
            for (int k = 0; k < kJoints; ++k) p.q[s][k] = m.qadr[j[k]], p.d[s][k] = m.dadr[j[k]];
            for (int k = 0; k < kArm; ++k) {
                const int b = j[size_t(k)];
                const float lo = m.joint_lower[size_t(b)], hi = m.joint_upper[size_t(b)];
                const float mid = 0.5f * (lo + hi), half = 0.5f * (hi - lo) * p.limit_soft;
                p.lim_lo[s][k] = m.joint_limited[size_t(b)] ? mid - half : -1e9f;
                p.lim_hi[s][k] = m.joint_limited[size_t(b)] ? mid + half : 1e9f;
                p.jlo[s][k] = m.joint_limited[size_t(b)] ? lo : -1e9f;
                p.jhi[s][k] = m.joint_limited[size_t(b)] ? hi : 1e9f;
            }
        }
        p.hand = m.body_index("openarm_left_ee_base_link");
        p.hand_r = m.body_index("openarm_right_ee_base_link");
        if (p.hand < 0 || p.hand_r < 0) throw std::runtime_error("openarm_drawer: needs both ee_base_links");
        p.cab_body = m.body_index("cabinet");
        if (p.cab_body < 0) throw std::runtime_error("openarm_drawer: needs the cabinet (edit_model)");
        p.cab_qx = m.qadr[m.body_index("cabinet_x")];
        p.cab_qy = m.qadr[m.body_index("cabinet_y")];
        p.cab_qr = m.qadr[p.cab_body];
        for (int d = 0; d < kDrawers; ++d) {
            const int b = m.body_index(d == 0 ? "drawer1" : "drawer2");
            if (b < 0) throw std::runtime_error("openarm_drawer: needs drawer1 and drawer2 (edit_model)");
            p.drawer_body[d] = b, p.drawer_q[d] = m.qadr[b], p.drawer_d[d] = m.dadr[b];
        }
        for (int k = 0; k < kMarkers; ++k) {
            const int b = m.body_index(k == kBlue ? "marker_blue" : "marker_red");
            if (b < 0) throw std::runtime_error("openarm_drawer: needs the markers (edit_model)");
            p.marker_body[k] = b, p.marker_q[k] = m.qadr[b], p.marker_d[k] = m.dadr[b];
        }
        // start postures (p15k): the real robot's (OpenArmDrawerStarts), each arm in the arm
        // frame (the right's joints mirrored: sgn); home: their mean, its TCP and turn
        const std::vector<int> armj = joint_bodies(m, 0);
        std::vector<float> q(size_t(m.nq), 0.0f);
        for (int b = 0; b < m.nbody(); ++b)
            if (m.jtype[b] == kJointFree) q[size_t(m.qadr[b] + 3)] = 1.0f;
        Fk f;
        for (int s = 0; s < kSides; ++s) {
            const int r = act_off(s);  // its numbers in the real robot's order
            for (int k = 0; k < kArm; ++k) {
                double mean = 0.0;
                for (int i = 0; i < OpenArmDrawerStarts::kCount; ++i) {
                    const float x = OpenArmDrawerStarts::kState[i][r + k];
                    if (x < p.jlo[s][k] || x > p.jhi[s][k])
                        throw std::runtime_error("openarm_drawer: a real start is out of a joint's range");
                    mean += s == 0 ? x : p.sgn[k] * x;
                }
                p.start[s][k] = float(mean / OpenArmDrawerStarts::kCount);
                q[size_t(p.q[0][k])] = p.start[s][k];
            }
            p.start[s][7] = p.start[s][8] = p.finger_open;
            forward_kinematics(m.view(), q.data(), f.w);
            const Vec3 hs = tcp_pos(p, f);
            p.home_tcp[s][0] = hs.x, p.home_tcp[s][1] = hs.y, p.home_tcp[s][2] = hs.z;
            p.home_turn[s] = hand_turn(p, f);
        }
        {  // the IK's rest posture: home joints -> rest_via -> work_goal (below)
            const float home[kArm] = {0.0f, 0.0f, 0.0f, 1.5707963f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < kArm; ++k) q[size_t(p.q[0][k])] = home[k];
            p.ik = make_ik_joints(m, std::vector<int>(armj.begin(), armj.begin() + kArm),
                                  std::vector<float>(home, home + kArm));
            const Vec3 h0{p.rest_via[0], p.rest_via[1], p.rest_via[2]};
            for (int it = 0; it < 200; ++it) ik_to(p, m.view(), h0, p.turn0, 1, q.data(), f, true, p.pick_down[0]);
            for (int it = 0; it < 50; ++it) ik_to(p, m.view(), h0, p.turn0, 1, q.data(), f, false, p.pick_down[0]);
        }
        // the IK's rest posture: the arm at work_goal (in front, low), not the start: a pull to
        // the start posture would cut the arms' reach toward the cabinet and across the middle
        for (int it = 0; it < 200; ++it)
            ik_to(p, m.view(), Vec3{p.work_goal[0], p.work_goal[1], p.work_goal[2]}, turn_pref(p, p.work_goal[0], p.work_goal[1]), 1,
                  q.data(), f, true, p.pick_down[0]);
        std::vector<float> rest(static_cast<size_t>(kArm));
        for (int k = 0; k < kArm; ++k) rest[size_t(k)] = q[size_t(p.q[0][k])];
        p.ik = make_ik_joints(m, std::vector<int>(armj.begin(), armj.begin() + kArm), rest);
        int np[kSides] = {0, 0};
        for (const auto& sp : m.spheres) {
            const std::string& n = m.body_name[size_t(sp.body)];
            const int s = n.find("openarm_left") != std::string::npos ? 0 : 1;
            if (np[s] == kPads) throw std::runtime_error("openarm_drawer: expected 10 pads per hand");
            const int k = np[s]++;
            p.pad_body[s][k] = sp.body;
            p.pad_side[s][k] = n.find("inner") != std::string::npos ? 0 : 1;
            p.pad_pos[s][k][0] = sp.pos.x, p.pad_pos[s][k][1] = sp.pos.y, p.pad_pos[s][k][2] = sp.pos.z;
            p.pad_r[s][k] = sp.radius;
        }
        if (np[0] != kPads || np[1] != kPads) throw std::runtime_error("openarm_drawer: expected 10 pads per hand");
        for (const auto& c : m.capsules) {
            const std::string& n = m.body_name[size_t(c.body)];
            const int s = n.find("openarm_left") != std::string::npos ? 0 : (n.find("openarm_right") != std::string::npos ? 1 : -1);
            bool moves = false;
            for (int b = c.body; b >= 0; b = m.parent[size_t(b)]) moves = moves || m.jtype[size_t(b)] != kJointFixed;
            if (s < 0 || !moves) continue;
            if (p.ncap == kMaxCaps) throw std::runtime_error("openarm_drawer: too many capsules");
            const int k = p.ncap++;
            const Vec3 ax = rotate(c.rot, Vec3{0, 0, 1});
            p.cap_body[k] = c.body, p.cap_side[k] = s;
            p.cap_pos[k][0] = c.pos.x, p.cap_pos[k][1] = c.pos.y, p.cap_pos[k][2] = c.pos.z;
            p.cap_axis[k][0] = ax.x, p.cap_axis[k][1] = ax.y, p.cap_axis[k][2] = ax.z;
            p.cap_r[k] = c.radius, p.cap_hl[k] = c.half_length;
        }
        return p;
    }
    static Actuators make_actuators(const RobotModel& m) {
        Actuators a;
        const float g2 = kGripperReal * kGripperReal;  // the gripper motor's gains in finger joint units
        const float kp[kJoints] = {kKp[0], kKp[1], kKp[2], kKp[3], kKp[4], kKp[5], kKp[6], kGripKp * g2, kGripKp * g2};
        const float kv[kJoints] = {kKv[0], kKv[1], kKv[2], kKv[3], kKv[4], kKv[5], kKv[6], kGripKv * g2, kGripKv * g2};
        for (int s = 0; s < kSides; ++s) {
            const std::vector<int> j = joint_bodies(m, s);
            for (int k = 0; k < kJoints; ++k) a.add_position(m, m.joint_name[size_t(j[k])], kp[k], kv[k], 0.0f, 0.0f);
        }
        return a;
    }
    static void setup_constraints(ConstraintModel& c) {
        c.opt.impratio = 10.0f;
        c.opt.capsule_box_both_ends = true;  // a dropped marker sinks into the drawer's floor for a moment
        c.add_ground(kFrictionTable);
    }

    // ---- cameras (host, p15j: the real OpenArm v2's): 0 head, 1 left wrist, 2 ceiling, 3 right wrist
    //
    // Mounts: enactic/openarm_description, assets/robot/openarm_v2.0/urdf/example/v2.urdf
    // (preset v2 cell_bimanual), its fixed joints multiplied out (tools: none needed, all
    // fixed). Its arms' base links are ours moved by (-0.185, 0, +0.362) (same rotation,
    // same joints), so a frame there is ours moved back:
    //   head: the ZED Mini on the body's camera_mount_point (0.03, 0, 0.743 over
    //      body_link0), the zed_mount cradle (seat 0.0263, 0.0087, 0.0658, pitched 1.0821 rad
    //      = 62 deg down), the ZED's screw hole (0.00119, -0.00772, 0.00009), its center
    //      (z +0.01325), a lens (y -+0.0315; 63 mm baseline). The right lens's optical frame
    //      in our world: (0.25365, -0.03053, 0.45204), looking (0.46947, 0, -0.88295) (62 deg
    //      down), image up (0.88295, 0, 0.46947). The left lens: y +0.03247.
    //   wrist: the Arducam B0495 on the pinch gripper, its optical frame in the hand's
    //      ee_base_link: (0.018236, side 0.018549, -0.101449), looking (-0.224951,
    //      -side 0.349183, -0.909653), image up (0.97437, -side 0.080615, -0.21001)
    //      (side +1 left, -1 right).
    // Lenses (pinhole, no distortion):
    //   wrist: B0495 (openarm_description assets/sensor/b0495/config/cam_param): 960 x 600,
    //      fx = fy = 603.024, center (480, 300): 77.0 x 52.9 deg.
    //   head (p15o): ZED Mini at HD720 (1280 x 720), the RAW image of the right lens (OpenArm's
    //      setup reads the ZED as a plain video device, /dev/camera_head_stereo: no ZED SDK, no
    //      rectification; Kartik Rana's head_right frames show its barrel distortion): pinhole
    //      + Brown-Conrady distortion, kHeadRaw (a real ZED Mini's factory [RIGHT_CAM_HD]
    //      calibration, published in openvslam issue 143: fx 701.2, center (665.3, 343.0), k1
    //      -0.1710, k2 0.0255; Kartik's own unit differs: each env's lens is drawn around it,
    //      kHeadRawJitter; his file SN<serial>.conf would narrow that): about 95 x 57 deg, the
    //      whole 16:9 image (p15p: each camera its own shape; p15j-p15o cut it to 16:10). (p15j
    //      had the rectified image, fx 736: 82 x 52 deg; head_fovy(), the pinhole the camera rig
    //      renders without a lens, CRUCIBLE_HEAD_LENS=pinhole.)
    // The ceiling camera is not on the real robot (it is for videos only): straight down,
    // 92 deg wide.
    struct Camera {
        Vec3 eye, target, up;
        float fovy;  // rad, vertical
    };
    static constexpr int kCameras = 4;
    static constexpr float kTableFront = 0.273f;  // the real table's front edge (world x, p15n; drawn: tools/drawer_to_cmesh.py)
    // the real images (p15p): the head ZED's 1280 x 720 (16:9), the wrists' B0495 960 x 600 (16:10)
    static constexpr int kHeadRawW_i = 1280, kHeadRawH_i = 720, kWristW_i = 960, kWristH_i = 600;
    static constexpr float kHeadFx = 736.0f, kHeadCutH = 720.0f;     // the rectified head image: fx, height (px)
    static constexpr float kWristFy = 603.024182f, kWristH = 600.0f;  // the wrist images
    static constexpr int kHeadLens = -1;  // the ZED lens: -1 right, +1 left
    // the head camera's raw lens (p15o), in the raw HD720 image's pixels
    struct RawLens {
        float fx, fy, cx, cy, k1, k2, k3, p1, p2;
    };
    static constexpr float kHeadRawW = 1280.0f, kHeadRawH = 720.0f;
    static constexpr RawLens kHeadRaw{701.2f, 701.2f, 665.295f, 343.014f, -0.171044f, 0.0255164f, 0.0f, 0.0f, 0.0f};
    // each env's lens: kHeadRaw +- these (uniform): focal x (1 +- f), center +- c px, k1, k2
    // (the published unit's two lenses differ by 0.3% in f, 39 / 18 px in the center, 0.003 in k1)
    struct RawLensJitter {
        float f, c, k1, k2;
    };
    static constexpr RawLensJitter kHeadRawJitter{0.04f, 25.0f, 0.02f, 0.01f};
    static float head_fovy() { return 2.0f * std::atan(0.5f * kHeadCutH / kHeadFx); }
    static float wrist_fovy() { return 2.0f * std::atan(0.5f * kWristH / kWristFy); }
    static void cameras(const Params& p, const ModelView& m, const float* qpos, DynamicsWork& w, Camera* out) {
        const Vec3 head{0.253645f, kHeadLens < 0 ? -0.030533f : 0.032467f, 0.452038f};
        out[0] = Camera{head, head + Vec3{0.469472f, 0.0f, -0.882948f}, {0.882948f, 0.0f, 0.469472f}, head_fovy()};
        const float ceiling_hfov = 92.0f * 0.01745329f;
        out[2] = Camera{{0.245f, 0.0f, 0.795f}, {0.245f, 0.0f, -0.205f}, {1.0f, 0.0f, 0.0f},
                        2.0f * std::atan(std::tan(0.5f * ceiling_hfov) * float(kWristH_i) / float(kWristW_i))};
        forward_kinematics(m, qpos, w);
        auto wrist = [&](int body, float side) {
            const Vec3 h = load3(w.xpos + 3 * body);
            const Mat3 R = quat_to_mat3(load_quat(w.xquat + 4 * body));
            const Vec3 eye = h + R * Vec3{0.018236f, side * 0.018549f, -0.101449f};
            return Camera{eye, eye + R * Vec3{-0.224951f, -side * 0.349183f, -0.909653f},
                          R * Vec3{0.97437f, -side * 0.080615f, -0.21001f}, wrist_fovy()};
        };
        out[1] = wrist(p.hand, 1.0f);
        out[3] = wrist(p.hand_r, -1.0f);
    }

    // ---- per env: openarm_handover's arm-frame helpers ----
    struct Fk {
        float xpos[3 * kMaxBodies], xquat[4 * kMaxBodies];
        SpatialVec S[kMaxDofs];
        DynamicsWork w{xpos, xquat, S, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    };
    FORGE_HD static float ms(int side) { return side == 0 ? 1.0f : -1.0f; }
    FORGE_HD static Vec3 mirror(int side, Vec3 v) { return Vec3{v.x, ms(side) * v.y, v.z}; }
    FORGE_HD static Vec3 tcp_vec(const Params& p) { return Vec3{p.tcp[0], p.tcp[1], p.tcp[2]}; }
    FORGE_HD static Vec3 axis_for_turn(float t) { return Vec3{-sinf(t), cosf(t), 0.0f}; }
    FORGE_HD static Vec3 dir_for_turn(float t) { return Vec3{cosf(t), sinf(t), 0.0f}; }  // pointing, level
    FORGE_HD static Vec3 approach_for_turn(const Params& p, float t, float z, float down0) {
        float s = fminf(fmaxf((z - p.approach_z_lo) / (p.approach_z_hi - p.approach_z_lo), 0.0f), 1.0f);
        s = s * s * (3.0f - 2.0f * s);
        const float down = (1.0f - s) * down0;
        const float c = cosf(down);
        return Vec3{c * cosf(t), c * sinf(t), -sinf(down)};
    }
    FORGE_HD static float wrap_pi(float a) {
        while (a > 3.14159265f) a -= 6.2831853f;
        while (a < -3.14159265f) a += 6.2831853f;
        return a;
    }
    FORGE_HD static Vec3 tcp_pos(const Params& p, const Fk& f) {
        return load3(f.xpos + 3 * p.hand) + rotate(load_quat(f.xquat + 4 * p.hand), tcp_vec(p));
    }
    FORGE_HD static float hand_turn(const Params& p, const Fk& f) {
        const Vec3 a = rotate(load_quat(f.xquat + 4 * p.hand), Vec3{0, 1, 0});
        const float t = atan2f(-a.x, a.y);
        return p.turn0 + wrap_pi(t - p.turn0);
    }
    // the sag each arm joint's PD leaves without a gravity feed-forward (p15r): its gravity
    // torque at qpos / its kp, times 1 - gravity_comp
    FORGE_HD static void gravity_sag(const Params& p, const EnvView& v, int e, float sag[kSides][kArm]) {
        float gt[kMaxDofs];
        Fk fk;
        forward_kinematics(v.model, v.qpos(e), fk.w);
        gravity_torques(v.model, fk.w, 0, gt);
        for (int s = 0; s < kSides; ++s)
            for (int k = 0; k < kArm; ++k) sag[s][k] = (1.0f - p.gravity_comp) * gt[p.d[s][k]] / p.kp_arm[k];
    }
    FORGE_HD static void arm_qpos(const Params& p, const EnvView& v, int e, int s, bool plan, float* qa) {
        const float* q = v.qpos(e);
        for (int i = 0; i < v.model.nq; ++i) qa[i] = q[i];
        const float* ctrl = commanded(v, e);  // p15r: the commanded targets (the motors get them later)
        float sag[kSides][kArm] = {};
        // the plan: the posture the commanded targets mean (the expert asks for the sag on top
        // of it; the PD's sag is not part of the plan)
        if (plan && p.gravity_comp != 1.0f) gravity_sag(p, v, e, sag);
        for (int k = 0; k < kJoints; ++k) {
            const float x = plan && k < kArm ? ctrl[s * kJoints + k] - sag[s][k] : q[p.q[s][k]];
            qa[p.q[0][k]] = s == 0 ? x : p.sgn[k] * x;
        }
    }
    FORGE_HD static Vec3 marker_pos(const Params& p, const EnvView& v, int e, int k) {
        return load3(v.qpos(e) + p.marker_q[k]);
    }
    FORGE_HD static Quat marker_quat(const Params& p, const EnvView& v, int e, int k) {
        return normalize(load_quat_wxyz(v.qpos(e) + p.marker_q[k] + 3));
    }
    FORGE_HD static Vec3 marker_axis(const Params& p, const EnvView& v, int e, int k) {  // world: the long side
        return rotate(marker_quat(p, v, e, k), Vec3{1, 0, 0});
    }
    FORGE_HD static float marker_yaw(const Params& p, const EnvView& v, int e, int k) {
        const Vec3 a = marker_axis(p, v, e, k);
        return atan2f(a.y, a.x);
    }
    FORGE_HD static float drawer_open(const Params& p, const EnvView& v, int e, int d) {
        return v.qpos(e)[p.drawer_q[d]];
    }
    // the cabinet frame (p15s: moved and turned per episode): its origin (world) and its turn
    // about z
    FORGE_HD static Vec3 cab_origin(const Params& p, const EnvView& v, int e) {
        const float* q = v.qpos(e);
        return Vec3{p.cab[0] + q[p.cab_qx], p.cab[1] + q[p.cab_qy], p.cab[2]};
    }
    FORGE_HD static float cab_yaw(const Params& p, const EnvView& v, int e) { return v.qpos(e)[p.cab_qr]; }
    FORGE_HD static Vec3 turn_z(Vec3 a, float t) {  // a turned by t about z
        const float c = cosf(t), s = sinf(t);
        return Vec3{c * a.x - s * a.y, s * a.x + c * a.y, a.z};
    }
    // a world direction in the cabinet frame
    FORGE_HD static Vec3 to_cab(const Params& p, const EnvView& v, int e, Vec3 w) { return turn_z(w, -cab_yaw(p, v, e)); }
    // a point of drawer d's frame in the world (the drawer pulled out by its opening)
    FORGE_HD static Vec3 drawer_point(const Params& p, const EnvView& v, int e, int d, Vec3 local) {
        return cab_origin(p, v, e) + turn_z(Vec3{local.x - drawer_open(p, v, e, d), local.y, local.z}, cab_yaw(p, v, e));
    }
    FORGE_HD static Vec3 handle_point(const Params& p, const EnvView& v, int e, int d) {  // the bar's middle
        const BoxDef b = drawer_box(d, 5);
        return drawer_point(p, v, e, d, Vec3{b.c[0], b.c[1], b.c[2]});
    }
    // where the expert puts the red marker (world, its center): drawer 1's open part
    FORGE_HD static Vec3 place_point(const Params& p, const EnvView& v, int e) {
        return drawer_point(p, v, e, 0, Vec3{p.place_x, p.place_y, floor_top(0) + kMarkerR});
    }
    FORGE_HD static float opening(const Params& p, const EnvView& v, int e, int s) {
        return ms(s) * 0.5f * (v.qpos(e)[p.q[s][7]] + v.qpos(e)[p.q[s][8]]);
    }
    FORGE_HD static Vec3 clamp_ws(const Params& p, Vec3 t) {
        t.x = fminf(fmaxf(t.x, p.box_lo[0]), p.box_hi[0]);
        t.y = fminf(fmaxf(t.y, p.box_lo[1]), p.box_hi[1]);
        t.z = fminf(fmaxf(t.z, p.box_lo[2]), p.box_hi[2]);
        return t;
    }
    FORGE_HD static float turn_pref(const Params& p, float x, float y) {
        return p.turn_c[0] + p.turn_c[1] * x + p.turn_c[2] * y;
    }
    FORGE_HD static float clamp_turn(const Params& p, float x, float y, float t) {
        const float c = turn_pref(p, x, y);
        return fminf(fmaxf(t, c - p.max_turn), c + p.max_turn);
    }
    FORGE_HD static bool in_area(const Params& p, float x, float y) {  // arm frame
        if (x < p.area_x[0] || x > p.area_x[1] || y < p.area_y[0] || y > p.area_y[1]) return false;
        if (x < p.hole_x && y > p.hole_y[0] && y < p.hole_y[1]) return false;
        return !(x > p.corner_x && y < p.corner_y);
    }
    FORGE_HD static void ik_to(const Params& p, const ModelView& m, Vec3 t, float turn, int steps, float* qa, Fk& f,
                               bool pull_all = false, float down0 = 1.5707963f, const Vec3* level = nullptr,
                               float home_w = 0.0f, int side = 0) {
        IkOptions o;
        IkResult r;
        // near home (home_w > 0) the null space pulls toward the start posture instead of
        // the work posture, so a hand sent home ends in the arm's start pose
        IkJoints jt = p.ik;
        for (int c = 0; c < jt.n; ++c) jt.posture[c] += home_w * (p.start[side][c] - jt.posture[c]);
        const float gain = p.posture_gain + home_w * (p.home_posture_gain - p.posture_gain);
        for (int k = 0; k < steps; ++k) {
            const bool pull = pull_all || k == 0 || k < steps - 2;
            o.posture_gain = pull || home_w > 0.0f ? gain : 0.0f;
            forward_kinematics(m, qa, f.w);
            ik_step_axis(m, f.w, p.hand, tcp_vec(p), t, Vec3{0, 1, 0}, axis_for_turn(turn), Vec3{0, 0, -1},
                         level ? *level : approach_for_turn(p, turn, t.z, down0),
                         pull || level ? p.upright_gain : 0.0f, jt, qa, o, r);
        }
    }
    FORGE_HD static void hand_state(const Params& p, const EnvView& v, int e, int s, bool plan, Vec3& h, float& turn) {
        float qa[kMaxQ];
        arm_qpos(p, v, e, s, plan, qa);
        Fk f;
        forward_kinematics(v.model, qa, f.w);
        h = mirror(s, tcp_pos(p, f));
        turn = ms(s) * hand_turn(p, f);
    }
    FORGE_HD static Vec3 home_arm(const Params& p, int s) {  // arm frame
        return Vec3{p.home_tcp[s][0], p.home_tcp[s][1], p.home_tcp[s][2]};
    }
    FORGE_HD static Vec3 home_of(const Params& p, int s) { return mirror(s, home_arm(p, s)); }  // world

    // Hand s holds marker k (fingers in the holding range, the marker between the pads):
    // the expert's test (the pads' contacts lag the closing fingers).
    FORGE_HD static bool holding(const Params& p, const EnvView& v, int e, int s, int k) {
        const float op = opening(p, v, e, s);
        if (op < p.exp_hold_lo || op > p.exp_hold_hi) return false;
        float qa[kMaxQ];
        arm_qpos(p, v, e, s, false, qa);
        Fk fm;
        forward_kinematics(v.model, qa, fm.w);
        // the fingers stopped on something (an empty hand closes to 0) and the marker is near the TCP
        return length(mirror(s, marker_pos(p, v, e, k)) - tcp_pos(p, fm)) < p.exp_hold_dist;
    }
    // Holding a marker, the pointing that keeps it level (openarm_handover's rule: the
    // planned pointing turned by the marker's tilt). Arm frame. False otherwise.
    FORGE_HD static bool level_pointing(const Params& p, const EnvView& v, int e, int s, const Fk& fp, Vec3& out) {
        int k = -1;
        for (int m = 0; m < kMarkers && k < 0; ++m)
            if (holding(p, v, e, s, m)) k = m;
        if (k < 0) return false;
        const Vec3 pt = rotate(load_quat(fp.xquat + 4 * p.hand), Vec3{0, 0, -1});
        const Mat3 R = quat_to_mat3(marker_quat(p, v, e, k));
        Vec3 u = mirror(s, col(R, 1));
        {
            const Vec3 c = mirror(s, col(R, 2));
            if (fabsf(c.z) > fabsf(u.z)) u = c;
        }
        if (u.z < 0.0f) u = u * -1.0f;
        const Vec3 ax = cross(u, Vec3{0, 0, 1});
        const float sn = length(ax), cs = u.z;
        if (sn < 1e-6f) {
            out = pt;
            return true;
        }
        const Vec3 kk = ax / sn;
        out = pt * cs + cross(kk, pt) * sn + kk * (dot(kk, pt) * (1.0f - cs));
        return true;
    }

    // The TCP moves a (10: per arm dx dy dz, turn, gripper; the action before p15c) through the
    // IK: each arm's joint targets (7) and finger target, from the current targets. The
    // expert plans this way; its joint targets become its action.
    // homing[s] (p15k): arm s is on its way home (go_home past the hand's last job): only then
    // near home the IK pulls to the start posture and the joint targets go to its joints.
    FORGE_HD static void cart_targets(const Params& p, const EnvView& v, int e, const float* a, float tgt[kSides][kArm + 1],
                                      const bool* homing = nullptr) {
        for (int s = 0; s < kSides; ++s) {
            const float* as = a + 5 * s;
            float qa[kMaxQ];
            arm_qpos(p, v, e, s, true, qa);
            Fk f;
            forward_kinematics(v.model, qa, f.w);
            const Vec3 h = tcp_pos(p, f);
            float m[4];
            for (int k = 0; k < 4; ++k) m[k] = fminf(fmaxf(as[k], -p.max_speed), p.max_speed);
            const Vec3 t = clamp_ws(p, Vec3{h.x + p.move * m[0], h.y + p.move * ms(s) * m[1], h.z + p.move * m[2]});
            const float turn = clamp_turn(p, t.x, t.y, hand_turn(p, f) + p.turn * ms(s) * m[3]);
            Vec3 level;
            const bool hold = p.keep_level && level_pointing(p, v, e, s, f, level);
            // the start posture's pull: full within home_near of home, none past home_far; the
            // joint targets go the same part of the way to the start posture's (p15k: the IK's
            // hand pointing rules near the table would keep it from the real start, fingers forward)
            const float dh = length(t - home_arm(p, s));
            const float hw = homing && homing[s] ? fminf(fmaxf((p.home_far - dh) / (p.home_far - p.home_near), 0.0f), 1.0f)
                                                 : 0.0f;
            ik_to(p, v.model, t, turn, p.ik_steps, qa, f, false, p.pick_down[s], hold ? &level : nullptr, hw, s);
            for (int k = 0; k < kArm; ++k) {
                float j = qa[p.q[0][k]];
                j += hw * (p.start[s][k] - j);
                tgt[s][k] = s == 0 ? j : p.sgn[k] * j;
            }
            tgt[s][kArm] = fminf(fmaxf(as[4], -1.0f), 1.0f);
        }
    }

    // The commanded targets (p15r: what the policy asked for; ctrl holds what the motors get)
    FORGE_HD static float* commanded(const EnvView& v, int e) {
        return v.task_state ? v.task_state + size_t(e) * kTaskState + kCmdSlot : v.ctrl + size_t(e) * v.nu;
    }
    // a standard normal number (Box-Muller)
    FORGE_HD static float gauss(Rng& r) {
        const float u1 = fmaxf(r.uniform(), 1e-7f), u2 = r.uniform();
        return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }
    // a (16, the real robot's order): each joint's target moves kJointStep * a (cut to +-1)
    // from its last commanded target, inside the joint's range; the grippers -1 open, +1
    // closed. The motors get it after the dead time, the grip offset on closed fingers; p15r.
    FORGE_HD static void apply_action(const Params& p, const EnvView& v, int e, const float* a) {
        float* ctrl = v.ctrl + size_t(e) * v.nu;
        float* cmd = commanded(v, e);
        float* ts = v.task_state ? v.task_state + size_t(e) * kTaskState : nullptr;
        if (ts)
            for (int k = 0; k < kSides * kJoints; ++k) ts[kPrevCmdSlot + k] = cmd[k];
        float close[kSides];
        for (int s = 0; s < kSides; ++s) {
            const float* as = a + act_off(s);
            for (int k = 0; k < kArm; ++k) {
                const float t = cmd[s * kJoints + k] + kJointStep * fminf(fmaxf(as[k], -1.0f), 1.0f);
                cmd[s * kJoints + k] = fminf(fmaxf(t, p.jlo[s][k]), p.jhi[s][k]);
            }
            const float g = fminf(fmaxf(as[kArm], -1.0f), 1.0f);
            cmd[s * kJoints + 7] = cmd[s * kJoints + 8] = ms(s) * p.finger_open * 0.5f * (1.0f - g);
            close[s] = 0.5f * (1.0f + g);
        }
        if (ts) {  // what the motors get: last step's target for the dead time's share, the grip offset
            const float fr = ts[kDelaySlot];
            for (int k = 0; k < kSides * kJoints; ++k) ctrl[k] = cmd[k] + fr * (ts[kPrevCmdSlot + k] - cmd[k]);
            for (int s = 0; s < kSides; ++s) {
                const float off = -ms(s) * ts[kGripSlot + s] * close[s];
                ctrl[s * kJoints + 7] += off, ctrl[s * kJoints + 8] += off;
            }
        }
        Fk f;
        forward_kinematics(v.model, v.qpos(e), f.w);
        gravity_torques(v.model, f.w, 0, v.tau(e));
        if (p.gravity_comp != 1.0f)  // p15r: the real motors have no gravity feed-forward (0)
            for (int i = 0; i < v.model.nv; ++i) v.tau(e)[i] *= p.gravity_comp;
        if (v.task_state)
            for (int s = 0; s < kSides; ++s)
                for (int k = 0; k < kArm; ++k) v.task_state[size_t(e) * kTaskState + s * kArm + k] = v.qvel(e)[p.d[s][k]];
    }

    FORGE_HD static void observe(const Params& p, const EnvView& v, int e, float* o) {
        const float* q = v.qpos(e);
        const float* qd = v.qvel(e);
        for (int s = 0; s < kSides; ++s) {
            for (int k = 0; k < kArm; ++k) o[kObsRobot + act_off(s) + k] = q[p.q[s][k]];
            o[kObsRobot + act_off(s) + kArm] = gripper_state(s, opening(p, v, e, s));
            for (int k = 0; k < kJoints; ++k) {
                o[kObsQ + s * kJoints + k] = q[p.q[s][k]];
                o[kObsQd + s * kJoints + k] = qd[p.d[s][k]];
            }
        }
        for (int s = 0; s < kSides; ++s) {
            Vec3 h;
            float turn;
            hand_state(p, v, e, s, false, h, turn);
            float* os = o + kObsHand + 6 * s;
            os[0] = h.x, os[1] = h.y, os[2] = h.z;
            os[3] = sinf(turn), os[4] = cosf(turn);
            os[5] = opening(p, v, e, s);
        }
        for (int k = 0; k < kMarkers; ++k) {
            const int mk = k == 0 ? kTarget : kOther;
            const Vec3 x = marker_pos(p, v, e, mk);
            Quat mq = marker_quat(p, v, e, mk);
            if (mq.w < 0.0f) mq = Quat{-mq.x, -mq.y, -mq.z, -mq.w};
            float* om = o + kObsMarker + 7 * k;
            om[0] = x.x, om[1] = x.y, om[2] = x.z;
            om[3] = mq.w, om[4] = mq.x, om[5] = mq.y, om[6] = mq.z;
        }
        for (int d = 0; d < kDrawers; ++d) o[kObsDrawer + d] = drawer_open(p, v, e, d);
        for (int k = 0; k < kActDim; ++k) o[kObsLast + k] = v.last_action[size_t(e) * kActDim + k];
        // p15r: the robot's state as the real robot reads it: its calibration offsets and a
        // new noise every step (only 0-15, what a real policy sees; the rest stays exact)
        if (p.robot_noise && v.task_state) {
            const float* cal = v.task_state + size_t(e) * kTaskState + kCalSlot;
            Rng r(v.seed ^ 0x51A7Eull, uint64_t(e), (uint64_t(v.episode_index[e]) << 20) + uint64_t(v.episode_step[e]));
            for (int k = 0; k < kRobotDim; ++k) {
                const bool grip = k == kArm || k == kArm + 8;
                o[kObsRobot + k] += cal[k] + (grip ? p.grip_noise : p.q_noise) * gauss(r);
            }
        }
    }

    // hand s (world FK of the real qpos in f) holds marker k: pads of both fingers touch it
    FORGE_HD static bool grasped(const Params& p, const EnvView& v, int e, const Fk& f, int s, int k) {
        const Vec3 x = marker_pos(p, v, e, k);
        const Vec3 ax = marker_axis(p, v, e, k);
        const float hl = kMarkerHalfX - kMarkerR;  // the capsule's segment
        bool side[2] = {false, false};
        for (int i = 0; i < kPads; ++i) {
            const int b = p.pad_body[s][i];
            const Vec3 sc = load3(f.xpos + 3 * b) + rotate(load_quat(f.xquat + 4 * b),
                                                            Vec3{p.pad_pos[s][i][0], p.pad_pos[s][i][1], p.pad_pos[s][i][2]});
            const float t = fminf(fmaxf(dot(sc - x, ax), -hl), hl);
            if (length(sc - (x + ax * t)) <= p.pad_r[s][i] + kMarkerR + p.touch) side[p.pad_side[s][i]] = true;
        }
        return side[0] && side[1];
    }
    // Marker k resting inside drawer d (its center within the drawer's walls, low on the
    // floor, the long side level), held by neither hand.
    FORGE_HD static bool in_drawer(const Params& p, const EnvView& v, int e, const Fk& f, int k, int d) {
        const Vec3 x = marker_pos(p, v, e, k);
        const Vec3 o = drawer_point(p, v, e, d, Vec3{0, 0, 0});
        const Vec3 l = to_cab(p, v, e, x - o);  // drawer frame
        const float m = kMarkerR + p.inside_margin;
        if (l.x < kInsideX0 + m || l.x > kInsideX1 - m || fabsf(l.y) > kInsideY - m) return false;
        if (l.z < floor_top(d) || l.z > floor_top(d) + 0.035f) return false;
        return !grasped(p, v, e, f, 0, k) && !grasped(p, v, e, f, 1, k);
    }
    FORGE_HD static bool hand_home(const Params& p, const EnvView& v, int e, int s) {
        Vec3 h;
        float turn;
        hand_state(p, v, e, s, false, h, turn);
        if (opening(p, v, e, s) <= p.finger_open - 0.1f || length(h - home_of(p, s)) >= p.done_dist) return false;
        float qa[kMaxQ];  // and the arm back in its start posture (not only its TCP)
        arm_qpos(p, v, e, s, false, qa);
        for (int k = 0; k < kArm; ++k)
            if (fabsf(qa[p.q[0][k]] - p.start[s][k]) > p.done_joint) return false;
        return true;
    }
    FORGE_HD static bool done(const Params& p, const EnvView& v, int e, const Fk& f) {
        return drawer_open(p, v, e, 0) < p.closed_ok && drawer_open(p, v, e, 1) < p.closed_other &&
               in_drawer(p, v, e, f, kTarget, 0) && !in_drawer(p, v, e, f, kOther, 0) && hand_home(p, v, e, 0) &&
               hand_home(p, v, e, 1);
    }
    // The stage of a state (header). f: forward kinematics of the env's qpos.
    FORGE_HD static int stage(const Params& p, const EnvView& v, int e, const Fk& f) {
        if (done(p, v, e, f)) return kDone;
        const bool in = in_drawer(p, v, e, f, kTarget, 0);
        if (in) return drawer_open(p, v, e, 0) < p.closed_ok ? kClosed : kInDrawer;
        if (grasped(p, v, e, f, 1, kTarget)) return kHeld;
        return drawer_open(p, v, e, 0) >= p.open_ok ? kOpened : kStart;
    }
    // the highest stage of the env's episode so far (task_state; -1 without it)
    FORGE_HD static int max_stage(const EnvView& v, int e) {
        return v.task_state ? int(v.task_state[size_t(e) * kTaskState + kStageSlot]) : -1;
    }
    FORGE_HD static bool failed(const Params& p, const EnvView& v, int e) {
        Fk f;
        forward_kinematics(v.model, v.qpos(e), f.w);
        return done(p, v, e, f);
    }
    FORGE_HD static bool success(const Params& p, const EnvView& v, int e) { return failed(p, v, e); }

    // ---- reward ----
    static constexpr int kRewardTerms = 11;
    static const char* reward_term_name(int k) {
        static const char* const n[kRewardTerms] = {"success",     "wrong",    "joint_limits", "arms",
                                                    "table",       "push",     "approach",     "jerk",
                                                    "action_rate", "progress", "grip_switch"};
        return n[k];
    }
    FORGE_HD static float potential(const Params& p, const EnvView& v, int e, const Fk& f) {
        Vec3 h[kSides];
        for (int s = 0; s < kSides; ++s) {
            float turn;
            hand_state(p, v, e, s, false, h[s], turn);
        }
        const float q1 = fminf(fmaxf(drawer_open(p, v, e, 0) / p.open_goal, 0.0f), 1.0f);
        const float dh = length(h[0] - handle_point(p, v, e, 0));
        const float reach_handle = p.phi_reach * (1.0f - tanhf(dh / p.phi_reach_dist));
        if (in_drawer(p, v, e, f, kTarget, 0)) {
            float phi = p.phi_in + p.phi_drawer * (1.0f - q1);
            if (drawer_open(p, v, e, 0) >= p.closed_ok)
                phi += reach_handle;
            else
                for (int s = 0; s < kSides; ++s)
                    phi += p.phi_home * (1.0f - tanhf(length(h[s] - home_of(p, s)) / p.phi_home_dist));
            return phi;
        }
        float phi = p.phi_drawer * q1 + (q1 < 1.0f ? reach_handle * (1.0f - q1) : 0.0f);
        const Vec3 x = marker_pos(p, v, e, kTarget);
        if (grasped(p, v, e, f, 1, kTarget)) {
            const float d = length(x - place_point(p, v, e));
            phi += p.phi_reach + p.phi_grasp + p.phi_carry * (1.0f - tanhf(d / p.phi_carry_far)) +
                   p.phi_carry * (1.0f - tanhf(d / p.phi_carry_near));
        } else {
            phi += p.phi_reach * (1.0f - tanhf(length(x - h[1]) / p.phi_reach_dist));
        }
        return phi;
    }
    FORGE_HD static float combine_terms(const Params&, const float* t) {
        float r = 0.0f;
        for (int k = 0; k < kRewardTerms; ++k) r += t[k];
        return r;
    }
    FORGE_HD static float segment_dist2(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2) {
        float w[4];
        seg_weights(p1, q1, p2, q2, w);
        const Vec3 d = (p1 + (q1 - p1) * w[0]) - (p2 + (q2 - p2) * w[1]);
        return dot(d, d);
    }
    FORGE_HD static void capsule_ends(const Params& p, const Fk& f, int k, Vec3& a, Vec3& b) {
        const int bd = p.cap_body[k];
        const Quat q = load_quat(f.xquat + 4 * bd);
        const Vec3 c = load3(f.xpos + 3 * bd) + rotate(q, Vec3{p.cap_pos[k][0], p.cap_pos[k][1], p.cap_pos[k][2]});
        const Vec3 ax = rotate(q, Vec3{p.cap_axis[k][0], p.cap_axis[k][1], p.cap_axis[k][2]}) * p.cap_hl[k];
        a = c - ax, b = c + ax;
    }
    FORGE_HD static void reward_terms(const Params& p, const EnvView& v, int e, const float* act, float* t) {
        const float dt = 1.0f / float(kControlHz);
        const float* q = v.qpos(e);
        const float* qd = v.qvel(e);
        Fk f;
        forward_kinematics(v.model, q, f.w);
        for (int k = 0; k < kRewardTerms; ++k) t[k] = 0.0f;
        if (done(p, v, e, f)) t[0] = p.w_success;
        if (in_drawer(p, v, e, f, kOther, 0)) t[1] = -p.w_wrong * dt;
        float over = 0.0f;
        for (int s = 0; s < kSides; ++s)
            for (int k = 0; k < kArm; ++k) {
                const float j = q[p.q[s][k]];
                over += fmaxf(p.lim_lo[s][k] - j, 0.0f) + fmaxf(j - p.lim_hi[s][k], 0.0f);
            }
        t[2] = -p.w_limits * over * dt;
        bool arms = false, table = false;
        for (int i = 0; i < p.ncap; ++i) {
            Vec3 a1, b1;
            capsule_ends(p, f, i, a1, b1);
            table = table || fminf(a1.z, b1.z) - p.cap_r[i] <= p.table_touch;
            if (p.cap_side[i] != 0) continue;
            for (int j = 0; j < p.ncap && !arms; ++j) {
                if (p.cap_side[j] != 1) continue;
                Vec3 a2, b2;
                capsule_ends(p, f, j, a2, b2);
                const float rr = p.cap_r[i] + p.cap_r[j];
                arms = segment_dist2(a1, b1, a2, b2) < rr * rr;
            }
        }
        for (int s = 0; s < kSides && !table; ++s)
            for (int k = 0; k < kPads && !table; ++k) {
                const int b = p.pad_body[s][k];
                const Vec3 sc = load3(f.xpos + 3 * b) + rotate(load_quat(f.xquat + 4 * b),
                                                                Vec3{p.pad_pos[s][k][0], p.pad_pos[s][k][1], p.pad_pos[s][k][2]});
                table = sc.z - p.pad_r[s][k] <= p.table_touch;
            }
        t[3] = arms ? -p.w_arms * dt : 0.0f;
        t[4] = table ? -p.w_table * dt : 0.0f;
        for (int k = 0; k < kMarkers; ++k) {
            const Vec3 x = marker_pos(p, v, e, k);
            const bool held = grasped(p, v, e, f, 0, k) || grasped(p, v, e, f, 1, k);
            const float* bv = qd + p.marker_d[k];
            if (!held && x.z < kMarkerR + 0.01f) t[5] -= p.w_push * sqrtf(bv[0] * bv[0] + bv[1] * bv[1]) * dt;
            for (int s = 0; s < kSides; ++s) {
                if (grasped(p, v, e, f, s, k)) continue;
                Vec3 h;
                float turn;
                hand_state(p, v, e, s, false, h, turn);
                if (length(x - h) >= p.approach_dist) continue;
                const float lead = 0.01f;
                float qa[kMaxQ];
                arm_qpos(p, v, e, s, false, qa);
                for (int j = 0; j < kArm; ++j) qa[p.q[0][j]] += lead * (s == 0 ? 1.0f : p.sgn[j]) * qd[p.d[s][j]];
                Fk fa;
                forward_kinematics(v.model, qa, fa.w);
                const float speed = length(mirror(s, tcp_pos(p, fa)) - h) / lead;
                t[6] -= p.w_approach * fmaxf(0.0f, speed - p.approach_speed) * dt;
            }
        }
        if (v.task_state) {
            const float* q0 = v.task_state + size_t(e) * kTaskState;
            float s2 = 0.0f;
            for (int s = 0; s < kSides; ++s)
                for (int k = 0; k < kArm; ++k) {
                    const float acc = (qd[p.d[s][k]] - q0[s * kArm + k]) / dt;
                    s2 += acc * acc;
                }
            t[7] = -p.w_jerk * s2 * dt;
        }
        const float* prev = v.prev_action + size_t(e) * kActDim;
        float r2 = 0.0f;
        for (int s = 0; s < kSides; ++s)  // the joints' steps (not the grippers)
            for (int k = 0; k < kArm; ++k) {
                const int i = act_off(s) + k;
                r2 += (act[i] - prev[i]) * (act[i] - prev[i]);
            }
        t[8] = -p.w_rate * r2 * dt;
        float g1 = 0.0f;  // p15w: the grippers' action changes (not per second: per switch)
        for (int s = 0; s < kSides; ++s) g1 += fabsf(act[act_off(s) + kArm] - prev[act_off(s) + kArm]);
        t[10] = -p.w_grip_switch * g1;
        if (v.task_state) {
            float* ts = v.task_state + size_t(e) * kTaskState;
            if (p.w_progress != 0.0f) {
                const float phi = potential(p, v, e, f);
                t[9] = p.w_progress * (phi - ts[kPhiSlot]);
                ts[kPhiSlot] = phi;
            }
            ts[kStageSlot] = fmaxf(ts[kStageSlot], float(stage(p, v, e, f)));
        }
    }
    FORGE_HD static float reward(const Params& p, const EnvView& v, int e, const float* a) {
        float t[kRewardTerms];
        reward_terms(p, v, e, a, t);
        return combine_terms(p, t);
    }

    // ---- reset ----
    // The two markers' segments (centers c, unit long sides a, half length hl): their
    // closest points' distance.
    FORGE_HD static float marker_gap(Vec3 c1, Vec3 a1, Vec3 c2, Vec3 a2) {
        const float hl = kMarkerHalfX;
        return sqrtf(segment_dist2(c1 - a1 * hl, c1 + a1 * hl, c2 - a2 * hl, c2 + a2 * hl));
    }
    // Distance from world point x to a box (center, half sizes in body b's frame).
    FORGE_HD static float box_distance(const Fk& f, int b, const BoxDef& d, Vec3 x) {
        const Quat qb = load_quat(f.xquat + 4 * b);
        const Vec3 l = rotate(conjugate(qb), x - load3(f.xpos + 3 * b)) - Vec3{d.c[0], d.c[1], d.c[2]};
        const Vec3 o{fmaxf(fabsf(l.x) - d.h[0], 0.0f), fmaxf(fabsf(l.y) - d.h[1], 0.0f), fmaxf(fabsf(l.z) - d.h[2], 0.0f)};
        return length(o);
    }
    // The hands' fingertips (pads and TCP, world) are start_clear or more from the table and
    // from every box of the cabinet and the drawers (handles included), at their poses in f (p15k).
    FORGE_HD static bool start_clear(const Params& p, const Fk& f) {
        const float c = p.start_clear;
        auto clear = [&](Vec3 x, float r) {
            if (x.z - r < c) return false;
            for (int k = 0; k < kCabBoxes; ++k)
                if (box_distance(f, p.cab_body, cabinet_box(k), x) - r < c) return false;
            for (int d = 0; d < kDrawers; ++d)
                for (int k = 0; k < kDrawerBoxes; ++k)
                    if (box_distance(f, p.drawer_body[d], drawer_box(d, k), x) - r < c) return false;
            return true;
        };
        for (int s = 0; s < kSides; ++s) {
            for (int i = 0; i < kPads; ++i) {
                const int b = p.pad_body[s][i];
                const Vec3 x = load3(f.xpos + 3 * b) +
                               rotate(load_quat(f.xquat + 4 * b), Vec3{p.pad_pos[s][i][0], p.pad_pos[s][i][1], p.pad_pos[s][i][2]});
                if (!clear(x, p.pad_r[s][i])) return false;
            }
            const int h = s == 0 ? p.hand : p.hand_r;
            if (!clear(load3(f.xpos + 3 * h) + rotate(load_quat(f.xquat + 4 * h), tcp_vec(p)), 0.0f))  // tcp y = 0: both hands
                return false;
        }
        return true;
    }
    FORGE_HD static void reset(const Params& p, const EnvView& v, int e, Rng& rng) {
        float* q = v.qpos(e);
        float* ctrl = v.ctrl + size_t(e) * v.nu;
        // the markers: in the right arm's area (arm frame: y >= area_y[0]), each long side
        // along the right hand's pointing at its preferred turn there (+- spawn_yaw), the
        // two apart by marker_gap or more
        Vec3 c[kMarkers], ax[kMarkers];
        for (int k = 0; k < kMarkers; ++k) {
            c[k] = Vec3{0.40f, k == 0 ? 0.12f : 0.25f, 0.0f};
            ax[k] = dir_for_turn(turn_pref(p, c[k].x, c[k].y));
            for (int tries = 0; tries < 128; ++tries) {
                const float cx = rng.uniform(p.area_x[0], p.area_x[1]);
                const float cy = rng.uniform(p.area_y[0], p.area_y[1]);
                const float t = turn_pref(p, cx, cy) + rng.uniform(-p.spawn_yaw, p.spawn_yaw);
                const Vec3 a = dir_for_turn(t);
                if (!in_area(p, cx, cy)) continue;
                if (k == 1 && marker_gap(Vec3{cx, cy, 0}, a, c[0], ax[0]) < p.marker_gap) continue;
                c[k] = Vec3{cx, cy, 0.0f}, ax[k] = a;
                break;
            }
        }
        for (int k = 0; k < kMarkers; ++k) {
            // arm frame -> world: the right arm's mirror (y -> -y); the yaw likewise
            const float yaw = atan2f(-ax[k].y, ax[k].x);
            float* mq = q + p.marker_q[k];
            mq[0] = c[k].x, mq[1] = -c[k].y, mq[2] = kMarkerR;
            mq[3] = cosf(0.5f * yaw), mq[4] = 0.0f, mq[5] = 0.0f, mq[6] = sinf(0.5f * yaw);
        }
        for (int d = 0; d < kDrawers; ++d) q[p.drawer_q[d]] = 0.0f;
        const int given = v.task_input && v.task_input[0] >= 0.0f
                              ? int(fminf(v.task_input[0], float(OpenArmDrawerStarts::kCount - 1)))
                              : -1;  // p15r: replay_app's start
        // the cabinet's place (p15s; its own stream: the rest of reset draws as before): with
        // randomize, moved and turned; replay_app's start (given): where the real one stood
        {
            Rng rc(v.seed ^ 0xCAB1E7ull, uint64_t(e), uint64_t(v.episode_index ? v.episode_index[e] : 0));
            const bool move = p.randomize && given < 0;
            const float cx = move ? rc.uniform(-p.cab_shift, p.cab_shift) : 0.0f;
            const float cy = move ? rc.uniform(-p.cab_shift, p.cab_shift) : 0.0f;
            const float ct = move ? rc.uniform(-p.cab_turn, p.cab_turn) : 0.0f;
            q[p.cab_qx] = cx, q[p.cab_qy] = cy, q[p.cab_qr] = ct;
            if (v.rand_limit_shift) {
                float* sh = v.rand_limit_shift + size_t(e) * v.model.nq;
                sh[p.cab_qx] = cx, sh[p.cab_qy] = cy, sh[p.cab_qr] = ct;
            }
        }
        // the arms (p15k): a real start (random) + start_noise per joint, inside the joint's
        // range; drawn again while a fingertip is near the table or the cabinet (after
        // start_tries: the mean start, which is clear)
        for (int attempt = 0; attempt < p.start_tries; ++attempt) {
            const bool mean = given < 0 && attempt == p.start_tries - 1;
            int pick = int(rng.uniform() * float(OpenArmDrawerStarts::kCount));
            if (pick >= OpenArmDrawerStarts::kCount) pick = OpenArmDrawerStarts::kCount - 1;
            if (given >= 0) pick = given;
            for (int s = 0; s < kSides; ++s) {
                for (int k = 0; k < kArm; ++k) {
                    // the real start's joint (as the robot reports it: not mirrored) + the noise
                    const float j = mean ? (s == 0 ? p.start[s][k] : p.sgn[k] * p.start[s][k])
                                         : openarm_drawer_start(pick, act_off(s) + k) +
                                               (given >= 0 ? 0.0f : rng.uniform(-p.start_noise, p.start_noise));
                    q[p.q[s][k]] = fminf(fmaxf(j, p.jlo[s][k]), p.jhi[s][k]);
                }
                // the fingers: the real start's gripper (its motor angle -> finger joint), or open
                const float g = mean ? p.finger_open : fabsf(openarm_drawer_start(pick, act_off(s) + kArm)) / kGripperReal;
                q[p.q[s][7]] = q[p.q[s][8]] = ms(s) * fminf(fmaxf(g, 0.0f), kFingerOpenReal);
            }
            Fk f;
            forward_kinematics(v.model, q, f.w);
            if (mean || given >= 0 || start_clear(p, f)) break;
        }
        for (int s = 0; s < kSides; ++s)
            for (int k = 0; k < kJoints; ++k) ctrl[s * kJoints + k] = q[p.q[s][k]];
        if (v.task_state) {
            float* ts = v.task_state + size_t(e) * kTaskState;
            // p15r: the commanded targets start at the measured posture (as the real wrapper's)
            for (int k = 0; k < kSides * kJoints; ++k) ts[kCmdSlot + k] = ts[kPrevCmdSlot + k] = ctrl[k];
            // the robot's noise for this episode (its own stream: the rest of reset draws as before)
            Rng rn(v.seed ^ 0x4E015Eull, uint64_t(e), uint64_t(v.episode_index[e]));
            const bool on = p.robot_noise;
            ts[kDelaySlot] = on ? rn.uniform(0.0f, p.delay_max) : 0.0f;
            for (int k = 0; k < kRobotDim; ++k) {
                const bool grip = k == kArm || k == kArm + 8;
                ts[kCalSlot + k] = on && !grip ? rn.uniform(-p.q_cal, p.q_cal) : 0.0f;
            }
            for (int s = 0; s < kSides; ++s) ts[kGripSlot + s] = on ? rn.uniform(p.grip_lo, p.grip_hi) : 0.0f;
            // p15s: the gains stay LeRobot's defaults (no random factor)
            if (v.rand_kp) v.rand_kp[e] = 1.0f;
            if (v.rand_kv) v.rand_kv[e] = 1.0f;
            Fk f;
            forward_kinematics(v.model, q, f.w);
            ts[kPhiSlot] = potential(p, v, e, f);
            ts[kStageSlot] = 0.0f;
        }
        if (!p.randomize) return;
        if (v.rand_friction) v.rand_friction[e] = rng.uniform(p.friction_lo, p.friction_hi);
        if (v.rand_body_scale) {
            float* sc = v.rand_body_scale + size_t(v.model.nbody) * e;
            for (int b = 0; b < v.model.nbody; ++b) sc[b] = 1.0f;
            for (int k = 0; k < kMarkers; ++k) sc[p.marker_body[k]] = rng.uniform(p.mass_lo, p.mass_hi);
        }
    }

    // ---- expert ----
    // one axis of the expert's move (openarm_stack's approach())
    FORGE_HD static float approach(const Params& p, float d, float cap) {
        if (p.slow_dist <= 0.0f) return fminf(fmaxf(d / p.move, -cap), cap);
        const float ad = fabsf(d);
        const float sv = fminf(fmaxf(cap * ad / p.slow_dist, fminf(cap, p.slow_min)), cap);
        return copysignf(fminf(ad / p.move, sv), d);
    }
    // The turn (arm frame) for picking a marker (long-side yaw 'yaw'): closing across the
    // long side, the one of the two nearest 'pref' (openarm_handover's)
    FORGE_HD static float grip_turn(const Params& p, float yaw, float pref) {
        float d = wrap_pi(yaw - pref);
        d -= 3.14159265f * rintf(d / 3.14159265f);
        float want = pref + d;
        while (want > pref + p.max_turn) want -= 3.14159265f;
        while (want < pref - p.max_turn) want += 3.14159265f;
        return want;
    }
    // finger action for an opening (ctrl = finger_open * (1 - g) / 2)
    FORGE_HD static float grip_for(const Params& p, float op) { return 1.0f - 2.0f * op / p.finger_open; }
    // Hand s's planned TCP and turn (arm frame), measured TCP and turn.
    struct ArmNow {
        Vec3 h, hm;
        float plan_turn, turn_m, open;
        float target_open;  // the fingers' commanded opening (p15m: closing = it is below open)
    };
    FORGE_HD static ArmNow arm_now(const Params& p, const EnvView& v, int e, int s) {
        ArmNow n;
        float qa[kMaxQ];
        arm_qpos(p, v, e, s, true, qa);
        Fk f;
        forward_kinematics(v.model, qa, f.w);
        n.h = tcp_pos(p, f), n.plan_turn = hand_turn(p, f);
        arm_qpos(p, v, e, s, false, qa);
        forward_kinematics(v.model, qa, f.w);
        n.hm = tcp_pos(p, f), n.turn_m = hand_turn(p, f);
        n.open = opening(p, v, e, s);
        n.target_open = fabsf(commanded(v, e)[s * kJoints + 7]);
        return n;
    }
    FORGE_HD static void write_action(const Params& p, int s, const ArmNow& n, Vec3 goal, float turn_goal, float grip,
                                      float speed, float speed_z, float* a) {
        a[0] = approach(p, goal.x - n.h.x, speed);
        a[1] = ms(s) * approach(p, goal.y - n.h.y, speed);
        a[2] = approach(p, goal.z - n.h.z, speed_z);
        a[3] = ms(s) * fminf(fmaxf(wrap_pi(turn_goal - n.plan_turn) / p.turn, -speed), speed);
        a[4] = grip;
    }
    // As write_action, but the TCP moves straight toward 'goal' (p15t): one factor scales all
    // three axes to the speed cap (write_action caps each axis on its own, which bends a
    // slanted move: a pull along a turned drawer drifted the plan along the bar).
    FORGE_HD static void write_action_straight(const Params& p, int s, const ArmNow& n, Vec3 goal, float turn_goal,
                                               float grip, float speed, float* a) {
        write_action(p, s, n, goal, turn_goal, grip, speed, speed, a);
        const Vec3 m = goal - n.h;
        const float big = fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fabsf(m.z)) / p.move;
        const float k = big > speed ? speed / big : 1.0f;
        a[0] = k * m.x / p.move;
        a[1] = ms(s) * k * m.y / p.move;
        a[2] = k * m.z / p.move;
    }
    // Home (arm frame): let go first (fingers open past 'open_lo'), out of the drawer or
    // off the handle straight up (to 'up_z' when the hand is low within 'near' of 'by',
    // arm frame), then up to return_z, over home, down to home.
    // grip_near: the gripper action while near 'by' (the left opens only part way at the
    // handle: wide open, a finger pushes the drawer front).
    // Returns true on the last stretch (over home at return_z, then down to it): the hand has
    // left 'by' (p15k: cart_targets then blends to the start posture near home).
    FORGE_HD static bool go_home(const Params& p, int s, const ArmNow& n, float open_lo, Vec3 by, float up_z, float* a,
                                 float grip_near = -1.0f, float exit_dx = 0.0f, float exit_zone = 0.01f) {
        const Vec3 home = home_arm(p, s);
        Vec3 goal = n.h;
        float turn_goal = n.plan_turn;
        const float dhome = sqrtf((n.h.x - home.x) * (n.h.x - home.x) + (n.h.y - home.y) * (n.h.y - home.y));
        const bool near = fabsf(n.hm.x - by.x) < 0.06f && fabsf(n.hm.y - by.y) < 0.10f && n.hm.z < up_z - 0.01f;
        float grip = -1.0f;
        const float want_x = by.x + exit_dx;  // exit_dx != 0: first move along x to here (out from under the handle / the cabinet top)
        const bool exit_x = exit_dx > 0.0f ? n.hm.x < want_x - 0.003f : n.hm.x > want_x + 0.003f;
        bool last = false;
        if (near) grip = grip_near;
        if (near && exit_dx != 0.0f && exit_x && n.hm.z < by.z + exit_zone)
            goal = Vec3{n.h.x + (want_x - n.hm.x), n.h.y, n.h.z};
        else if (n.open < open_lo)
            goal = n.h;
        else if (near)  // straight up, centered on 'by' (a finger left pressed on the bar or a leg would drag the drawer)
            goal = exit_dx == 0.0f ? Vec3{n.h.x + (by.x - n.hm.x), n.h.y + (by.y - n.hm.y), up_z} : Vec3{n.h.x, n.h.y, up_z};
        else if (dhome > 0.04f && n.h.z < p.return_z - 0.005f)
            goal = Vec3{n.h.x, n.h.y, p.return_z};
        else if (dhome > 0.04f) {
            // over 'by' (up at up_z, just out of 'near'), keep the height until out of its box: going
            // down to return_z there made 'near' true again, up, down, ... (the hand shook, p14q)
            const bool over_by = fabsf(n.hm.x - by.x) < 0.07f && fabsf(n.hm.y - by.y) < 0.11f;
            goal = Vec3{home.x, home.y, over_by ? fmaxf(n.h.z, p.return_z) : p.return_z};
            const float tp = turn_pref(p, n.h.x, n.h.y);  // keep a comfortable turn on the way
            turn_goal = dhome > 0.10f ? fminf(fmaxf(n.plan_turn, tp - 0.4f), tp + 0.4f) : p.home_turn[s];
            last = true;
        }
        else
            goal = home, turn_goal = p.home_turn[s], last = true;
        write_action(p, s, n, goal, turn_goal, grip, p.expert_return_speed, p.expert_return_speed, a);
        return last;
    }
    // The left hand on drawer 1's handle: a pinch of the grip bar. The closing axis is turned
    // ~20 degrees from x (the hand comes in from the side and forward, so its body stays off
    // the drawer front): one finger goes into the handle's opening behind the bar, the other
    // in front of it; the fingers close on the bar; the hand slides the drawer to 'want' (m)
    // and lets go (opening only part way: wide open, the back finger would push the front).
    // (p15s: in the cabinet frame: the pinch turns with the cabinet)
    FORGE_HD static Vec3 pinch_point(const Params& p, const EnvView& v, int e) {
        return handle_point(p, v, e, 0) + turn_z(Vec3{0.0f, p.pinch_dy, p.pinch_dz}, cab_yaw(p, v, e));
    }
    FORGE_HD static float pinch_turn(const Params& p, const EnvView& v, int e, Vec3 g) {
        return turn_pref(p, g.x, g.y) + p.pinch_turn + cab_yaw(p, v, e);
    }
    // the left hand (measured TCP hm, arm frame = world; finger opening op) has the bar between its pads
    FORGE_HD static bool on_bar(const Params& p, const EnvView& v, int e, Vec3 hm, float op) {
        const Vec3 l = to_cab(p, v, e, hm - pinch_point(p, v, e));  // cabinet frame: x across the bar, y along it
        return op > p.exp_empty && op < p.bar_hold_hi && fabsf(l.x) < p.bar_tol && fabsf(l.y) < 0.025f &&
               fabsf(l.z) < p.bar_tol;
    }
    FORGE_HD static void drawer_job(const Params& p, const EnvView& v, int e, float want, float* a) {
        const ArmNow n = arm_now(p, v, e, 0);
        const Vec3 g = pinch_point(p, v, e);
        const float cur = drawer_open(p, v, e, 0);
        const float dx = n.hm.x - g.x, dy = n.hm.y - g.y, dz = n.hm.z - g.z;
        const float dxy = sqrtf(dx * dx + dy * dy);
        const float pt = pinch_turn(p, v, e, g);
        const float dturn = fabsf(wrap_pi(pt - n.turn_m));
        const float part_open = grip_for(p, p.bar_open);
        // on the way: while the hand still has to turn a lot, move slower and 5 cm higher (a
        // fast turn and move together made the IK dip the hand ~2 cm and come back up: it
        // looked like shaking)
        const bool turning = dturn > p.turn_first;
        Vec3 goal{g.x, g.y, g.z + p.handle_hover + (turning ? 0.05f : 0.0f)};
        float grip = part_open, turn_goal = pt, speed = p.expert_speed * (turning ? 0.5f : 1.0f), sz = speed;
        bool pulling = false;
        if (on_bar(p, v, e, n.hm, n.open) && n.open < p.bar_open - p.bar_held) {  // holding the bar
            const bool opening = want > 0.0f;
            const bool past = opening ? cur >= want : cur <= p.drawer_tol;
            const float d = (opening ? want + 0.01f : -0.01f) - cur;  // the drawer opens along the cabinet's -x
            grip = past ? part_open : 1.0f;
            // along the drawer by d, back onto the bar's middle across it (the cabinet's y) and in z
            const Vec3 off = to_cab(p, v, e, g - n.hm);
            goal = past ? n.h : n.h + turn_z(Vec3{-d, off.y, off.z}, cab_yaw(p, v, e));
            turn_goal = n.plan_turn;
            speed = p.expert_pull_speed;
            pulling = !past;  // straight along the drawer (p15t)
        } else if (dxy < p.exp_xy && dturn < p.exp_turn && fabsf(dz) < p.bar_z) {
            goal = n.h, grip = 1.0f;  // around the bar: close
        } else if ((dxy < p.exp_xy && dturn < p.exp_turn) || (dz < p.handle_hover - 0.01f && dxy < 2.0f * p.exp_xy)) {
            goal = g, sz = 2.0f * p.expert_land_speed;  // over it, turned: down
        } else if (dz < p.handle_hover - 0.02f) {
            goal = Vec3{n.h.x, n.h.y, g.z + p.handle_hover};  // low but not over it: up first (a finger may be in the handle)
        }
        if (pulling) write_action_straight(p, 0, n, goal, turn_goal, grip, speed, a);
        else write_action(p, 0, n, goal, turn_goal, grip, speed, sz, a);
    }
    // The right hand picks the red marker at its middle (openarm_handover's pick).
    FORGE_HD static void pick_job(const Params& p, const EnvView& v, int e, float* a) {
        const int s = 1;
        const ArmNow n = arm_now(p, v, e, s);
        const Vec3 c = mirror(s, marker_pos(p, v, e, kTarget));
        const float pref = turn_pref(p, c.x, c.y);
        const Vec3 ax = mirror(s, marker_axis(p, v, e, kTarget));
        const float want = grip_turn(p, atan2f(ax.y, ax.x), pref);
        const float grasp_z = fmaxf(c.z, p.grasp_z_min);
        // the tilted hand's lowest pads (the ones that touch the marker) sit behind the TCP: put
        // them at the marker's middle, so it does not swing in the grip
        const Vec3 cg = Vec3{c.x, c.y, c.z} + dir_for_turn(want) * p.pick_shift;
        const float dxy = sqrtf((cg.x - n.hm.x) * (cg.x - n.hm.x) + (cg.y - n.hm.y) * (cg.y - n.hm.y));
        const float dturn = fabsf(wrap_pi(want - n.turn_m));
        const float dz = n.hm.z - grasp_z;
        Vec3 goal{cg.x, cg.y, grasp_z + p.hover_dz};
        float w = fminf(fmaxf((p.turn_near_hi - dxy) / (p.turn_near_hi - p.turn_near_lo), 0.0f), 1.0f);
        w = w * w * (3.0f - 2.0f * w);
        // over the marker: the fingers part closed to pick_open (p15m), else wide open
        const float pre = dxy < p.pick_preshape_xy ? grip_for(p, p.pick_open) : -1.0f;
        float turn_goal = pref + w * (want - pref), grip = pre;
        if (n.open <= p.exp_empty) {  // closed on nothing: up, open
            goal = Vec3{n.h.x, n.h.y, fmaxf(n.h.z, grasp_z + p.hover_dz)}, turn_goal = n.plan_turn;
        } else if ((dxy < p.exp_xy && dturn < p.exp_turn && fabsf(dz) < p.exp_z) ||
                   (n.target_open < p.pick_open - 0.05f && fabsf(dz) < 2.0f * p.exp_z && dxy < 2.0f * p.exp_xy)) {
            goal = n.h, grip = 1.0f, turn_goal = n.plan_turn;
        } else if ((dxy < p.exp_xy && dturn < p.exp_turn) ||
                   (dz < p.hover_dz - 0.01f && dxy < 2.0f * p.exp_xy && dturn < 2.0f * p.exp_turn)) {
            goal = Vec3{cg.x, cg.y, grasp_z};
        }
        write_action(p, s, n, goal, turn_goal, grip, p.expert_speed, p.expert_speed, a);
    }
    // The right hand holding the red marker: carry it high (carry_z) to the wait point (beside
    // the drawer) or, 'place', over the drop point, then open the fingers wide and let it fall
    // in. The hand never goes down into the drawer (it cannot catch on it or drag it).
    FORGE_HD static void place_job(const Params& p, const EnvView& v, int e, bool place, float* a) {
        const int s = 1;
        const ArmNow n = arm_now(p, v, e, s);
        const Vec3 c = mirror(s, marker_pos(p, v, e, kTarget));
        const Vec3 pp = mirror(s, place_point(p, v, e));
        const Vec3 tc = place ? pp : pp + Vec3{0.0f, p.wait_dy, 0.0f};  // arm frame: +y is away from the drawer
        const Vec3 off = n.hm - c;
        const float ex = tc.x - c.x, ey = tc.y - c.y, dt = sqrtf(ex * ex + ey * ey);
        const float carry = p.carry_z;  // the TCP's height while carrying and when letting go
        Vec3 goal = n.h;
        float grip = 1.0f, turn_goal = n.plan_turn;
        const bool lifted = n.hm.z > carry - 0.03f;
        if (lifted) turn_goal = p.meet_turn;  // turn once up (the marker along y)
        // the marker's lowest point (it hangs tilted in the grip): let go only when it is clear of the drawer
        const float low = c.z - kMarkerHalfX * fabsf(marker_axis(p, v, e, kTarget).z) - kMarkerR;
        const float* mv = v.qvel(e) + p.marker_d[kTarget];  // the marker's velocity (drop_still)
        const bool clear = low > p.drop_clear && sqrtf(mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]) < p.drop_still;
        if (!lifted && dt > 0.03f)
            goal = Vec3{n.h.x, n.h.y, carry};  // up first
        else if (dt > 0.03f)
            goal = Vec3{tc.x + off.x, tc.y + off.y, carry};
        else if (!place || dt > p.place_xy || !clear)  // near: move by the marker's measured error
            goal = Vec3{n.h.x + p.place_gain * ex, n.h.y + p.place_gain * ey, carry};
        else
            goal = n.h, grip = -1.0f;  // drop: fingers wide open
        // the first few cm up slowly: a fast start shakes the round marker out of the tilted grip
        const float up_speed = n.hm.z < p.lift_slow_z ? p.lift_speed : p.carry_speed;
        write_action(p, s, n, goal, turn_goal, grip, dt < 0.03f ? p.place_speed : p.carry_speed, up_speed, a);
    }
    // The expert's plan: TCP moves (10 numbers, cart_targets' layout).
    // homing (p15k, may be null): each arm on the last stretch home (go_home)
    FORGE_HD static void expert_cart(const Params& p, const EnvView& v, int e, float* a, bool* homing = nullptr) {
        bool hm[kSides] = {false, false};
        Fk f;
        forward_kinematics(v.model, v.qpos(e), f.w);
        const float d1 = drawer_open(p, v, e, 0);
        const bool hr = holding(p, v, e, 1, kTarget);
        Vec3 hand[kSides];
        for (int s = 0; s < kSides; ++s) {
            float t;
            hand_state(p, v, e, s, false, hand[s], t);
        }
        const bool left_home = length(hand[0] - home_of(p, 0)) < p.clear_home;
        const Vec3 pp = place_point(p, v, e);
        // the right hand out of the drawer's way: away from the place point and high, or home (p15k:
        // the real home is low, 17 cm)
        const bool right_clear = length(hand[1] - pp) > p.clear_dist &&
                                 (hand[1].z > p.clear_z || length(hand[1] - home_of(p, 1)) < p.clear_home);
        // left
        const Vec3 handle = handle_point(p, v, e, 0);
        const bool holds_bar = on_bar(p, v, e, hand[0], opening(p, v, e, 0)) && opening(p, v, e, 0) < p.bar_open - p.bar_held;
        // in: with the drawer open, the left starts closing only once the dropped marker has
        // stopped (a bouncing marker flips in / not in, and the left hand with it); once it
        // holds the bar or the drawer is mostly shut, the marker moves with the drawer
        const float* tv = v.qvel(e) + p.marker_d[kTarget];
        const bool in = in_drawer(p, v, e, f, kTarget, 0) &&
                        (holds_bar || d1 < p.open_ok || sqrtf(tv[0] * tv[0] + tv[1] * tv[1] + tv[2] * tv[2]) < p.settled_speed);
        if (!in && (d1 < p.exp_reopen || (holds_bar && d1 < p.open_goal)))
            drawer_job(p, v, e, p.open_goal, a);
        else if (in && (d1 > p.closed_ok || (holds_bar && d1 > p.drawer_regrip)) && right_clear)
            drawer_job(p, v, e, 0.0f, a);
        else  // let go part way, straight up off the handle, home
            hm[0] = go_home(p, 0, arm_now(p, v, e, 0), p.bar_open - p.bar_held, handle,
                            handle.z + p.handle_hover + p.leave_dz, a, grip_for(p, p.bar_open));
        // right
        const Vec3 tgt = marker_pos(p, v, e, kTarget);
        if (hr)
            place_job(p, v, e, d1 >= p.exp_place_open && left_home, a + 5);
        else if (!in && tgt.z < kMarkerR + 0.01f)
            pick_job(p, v, e, a + 5);
        else
        {
            // under the cabinet's top (past its front): back out along -x first, else straight up
            // (p15s: the front face's x at the hand's y; the cabinet may be turned)
            const Vec3 co = cab_origin(p, v, e);
            const float cyaw = cab_yaw(p, v, e);
            const float front = co.x - tanf(cyaw) * (hand[1].y - co.y);
            const Vec3 by = mirror(1, pp);
            const float exit = hand[1].x > front - 0.04f ? (front - 0.06f) - by.x : 0.0f;
            // the hand let go high over the drawer: fingers wide open (one command, no part-open
            // step near the drawer: switching made them open and close), then home
            hm[1] = go_home(p, 1, arm_now(p, v, e, 1), p.finger_open - 0.1f, by, p.carry_z, a + 5, -1.0f, exit, 0.12f);
        }
        if (homing) homing[0] = hm[0], homing[1] = hm[1];
    }
    // The expert's action (16, p15c): its planned TCP moves through the IK (cart_targets),
    // each joint's step to that target / kJointStep (cut to +-1: the same move, as long as
    // it is under 3 rad/s), its grippers as planned.
    FORGE_HD static void expert(const Params& p, const EnvView& v, int e, float* a) {
        float c[10];
        bool homing[kSides];
        expert_cart(p, v, e, c, homing);
        float tgt[kSides][kArm + 1];
        cart_targets(p, v, e, c, tgt, homing);
        const float* ctrl = commanded(v, e);
        // p15r: no gravity feed-forward: the PD holds each joint below its target by the joint's
        // gravity torque / kp; the expert (true state, as a teleoperator watching the arm) asks
        // that much more, the gravity torque at the current posture (the rest of it: comp)
        float sag[kSides][kArm] = {};
        if (p.gravity_comp != 1.0f) gravity_sag(p, v, e, sag);
        for (int s = 0; s < kSides; ++s) {
            for (int k = 0; k < kArm; ++k) {
                const float want = fminf(fmaxf(tgt[s][k] + sag[s][k], p.jlo[s][k]), p.jhi[s][k]);
                a[act_off(s) + k] = fminf(fmaxf((want - ctrl[s * kJoints + k]) / kJointStep, -1.0f), 1.0f);
            }
            a[act_off(s) + kArm] = tgt[s][kArm];
        }
    }
};

}  // namespace forge
