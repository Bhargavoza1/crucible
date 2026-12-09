#include "forge/solver/constraint_model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "forge/dynamics/articulated.h"
#include "forge/dynamics/robot_work.h"

namespace forge {

namespace {

// True if body b or one of its ancestors has a moving joint.
bool body_moves(const RobotModel& m, int b) {
    for (int k = b; k >= 0; k = m.parent[k])
        if (m.jtype[k] != kJointFixed) return true;
    return false;
}

// A shape with contype 0 and conaffinity 0 touches nothing (Phase 13: drawn-only boxes,
// as the markers' colored parts): left out of the solver.
bool touches_nothing(int contype, int conaffinity) { return contype == 0 && conaffinity == 0; }

// The host side of shapes_touch / touches_ground (constraints.h): MuJoCo's filter.
bool masks_touch(const int* a, const int* b) { return (a[0] & b[1]) != 0 || (b[0] & a[1]) != 0; }
bool mask_touches_ground(const int* a) { return (a[0] & 1) != 0; }

// In-place Cholesky solve in double (host only, small n).
void solve_spd(std::vector<double> A, int n, std::vector<double>& x) {
    for (int j = 0; j < n; ++j) {
        double s = A[j * n + j];
        for (int k = 0; k < j; ++k) s -= A[j * n + k] * A[j * n + k];
        if (s <= 0) throw std::runtime_error("compute_invweight0: mass matrix not positive definite");
        A[j * n + j] = std::sqrt(s);
        for (int i = j + 1; i < n; ++i) {
            double t = A[i * n + j];
            for (int k = 0; k < j; ++k) t -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = t / A[j * n + j];
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < i; ++k) x[i] -= A[i * n + k] * x[k];
        x[i] /= A[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int k = i + 1; k < n; ++k) x[i] -= A[k * n + i] * x[k];
        x[i] /= A[i * n + i];
    }
}

}  // namespace

void compute_invweight0(const RobotModel& m, std::vector<float>& bw, std::vector<float>& dw) {
    const int nv = m.nv, nb = m.nbody();
    bw.assign(2 * nb, 0.0f);
    dw.assign(nv, 0.0f);
    if (nv == 0) return;
    const ModelView mv = m.view();
    RobotWork work(m);
    DynamicsWork w = work.view();
    const std::vector<float> q0 = m.qpos0();
    forward_kinematics(mv, q0.data(), w);
    body_inertias(mv, w);
    mass_matrix(mv, w);
    std::vector<double> M(work.M.begin(), work.M.end());

    // a^T M^-1 a for a row a of length nv.
    auto quad = [&](const std::vector<double>& a) {
        std::vector<double> x = a;
        solve_spd(M, nv, x);
        double s = 0;
        for (int i = 0; i < nv; ++i) s += a[i] * x[i];
        return s;
    };

    for (int b = 0; b < nb; ++b) {
        if (!body_moves(m, b)) continue;
        const Mat3 R = quat_to_mat3(load_quat(w.xquat + 4 * b));
        const Vec3 c = load3(w.xpos + 3 * b) + R * load3(m.com.data() + 3 * b);  // center of mass, world
        double tran = 0, rot = 0;
        for (int axis = 0; axis < 6; ++axis) {
            std::vector<double> a(nv, 0.0);
            for (int k = b; k >= 0; k = m.parent[k]) {
                if (m.jtype[k] == kJointFixed) continue;
                for (int i = m.dadr[k]; i < m.dadr[k] + joint_nv(m.jtype[k]); ++i) {
                    const SpatialVec& S = w.S[i];
                    const Vec3 v = S.lin + cross(S.ang, c);  // velocity of point c
                    const Vec3 u = axis < 3 ? v : S.ang;
                    const int k3 = axis % 3;
                    a[i] = k3 == 0 ? u.x : (k3 == 1 ? u.y : u.z);
                }
            }
            (axis < 3 ? tran : rot) += quad(a) / 3.0;
        }
        bw[2 * b] = static_cast<float>(tran);
        bw[2 * b + 1] = static_cast<float>(rot);
    }

    for (int b = 0; b < nb; ++b) {
        const int t = m.jtype[b];
        if (t == kJointFixed) continue;
        const int d0 = m.dadr[b];
        auto unit = [&](int i) {
            std::vector<double> a(nv, 0.0);
            a[i] = 1.0;
            return quad(a);
        };
        if (t == kJointFree) {
            const double tr = (unit(d0) + unit(d0 + 1) + unit(d0 + 2)) / 3.0;
            const double ro = (unit(d0 + 3) + unit(d0 + 4) + unit(d0 + 5)) / 3.0;
            for (int k = 0; k < 3; ++k) {
                dw[d0 + k] = static_cast<float>(tr);
                dw[d0 + 3 + k] = static_cast<float>(ro);
            }
        } else {
            dw[d0] = static_cast<float>(unit(d0));
        }
    }
}

ConstraintModel::ConstraintModel(const RobotModel& m, const ConstraintOptions& o) : opt(o), nbody(m.nbody()), nv(m.nv), nq(m.nq) {
    for (int b = 0; b < m.nbody(); ++b) {
        const int t = m.jtype[b];
        if ((t == kJointRevolute || t == kJointPrismatic) && m.joint_limited[b]) {
            if (!(m.joint_lower[b] < m.joint_upper[b]))
                throw std::runtime_error("joint '" + m.joint_name[b] + "': limit lower must be below upper");
            limit_qadr.push_back(m.qadr[b]);
            limit_dadr.push_back(m.dadr[b]);
            limit_lower.push_back(m.joint_lower[b]);
            limit_upper.push_back(m.joint_upper[b]);
        }
    }
    if (!m.dof_frictionloss.empty())
        for (int d = 0; d < m.nv; ++d)
            if (m.dof_frictionloss[size_t(d)] > 0.0f) {
                friction_dadr.push_back(d);
                friction_loss.push_back(m.dof_frictionloss[size_t(d)]);
            }
    for (const auto& s : m.spheres) {
        if (!body_moves(m, s.body)) continue;  // welded to the world: MuJoCo skips it too
        if (touches_nothing(s.contype, s.conaffinity)) continue;
        sphere_body.push_back(s.body);
        sphere_pos.insert(sphere_pos.end(), {s.pos.x, s.pos.y, s.pos.z});
        sphere_radius.push_back(s.radius);
        sphere_mask.insert(sphere_mask.end(), {s.contype, s.conaffinity});
        sphere_friction.push_back(s.friction);
    }
    for (const auto& bx : m.boxes) {
        if (!body_moves(m, bx.body)) continue;
        if (touches_nothing(bx.contype, bx.conaffinity)) continue;
        box_body.push_back(bx.body);
        box_pos.insert(box_pos.end(), {bx.pos.x, bx.pos.y, bx.pos.z});
        box_quat.insert(box_quat.end(), {bx.rot.x, bx.rot.y, bx.rot.z, bx.rot.w});
        box_half.insert(box_half.end(), {bx.half.x, bx.half.y, bx.half.z});
        box_mask.insert(box_mask.end(), {bx.contype, bx.conaffinity});
        box_friction.push_back(bx.friction);
    }
    for (const auto& cp : m.capsules) {  // all: one welded to the world still touches free boxes
        if (touches_nothing(cp.contype, cp.conaffinity)) continue;
        capsule_body.push_back(cp.body);
        capsule_pos.insert(capsule_pos.end(), {cp.pos.x, cp.pos.y, cp.pos.z});
        capsule_quat.insert(capsule_quat.end(), {cp.rot.x, cp.rot.y, cp.rot.z, cp.rot.w});
        capsule_size.insert(capsule_size.end(), {cp.radius, cp.half_length});
        capsule_mask.insert(capsule_mask.end(), {cp.contype, cp.conaffinity});
        capsule_friction.push_back(cp.friction);
    }
    // Phase 10d: the sphere and capsule pairs that may touch
    auto may_touch = [&](int b1, const int* m1, int b2, const int* m2) {
        if (b1 == b2 || m.parent[size_t(b1)] == b2 || m.parent[size_t(b2)] == b1) return false;
        if (!body_moves(m, b1) && !body_moves(m, b2)) return false;
        return (m1[0] & m2[1]) != 0 || (m2[0] & m1[1]) != 0;
    };
    const int ns = int(sphere_body.size()), nc = int(capsule_body.size());
    for (int k = 0; k < ns; ++k)
        for (int j = k + 1; j < ns; ++j)
            if (may_touch(sphere_body[k], &sphere_mask[2 * k], sphere_body[j], &sphere_mask[2 * j]))
                pair_ss.insert(pair_ss.end(), {k, j});
    for (int k = 0; k < ns; ++k)
        for (int j = 0; j < nc; ++j)
            if (may_touch(sphere_body[k], &sphere_mask[2 * k], capsule_body[j], &capsule_mask[2 * j]))
                pair_sc.insert(pair_sc.end(), {k, j});
    for (int k = 0; k < nc; ++k)
        for (int j = k + 1; j < nc; ++j)
            if (may_touch(capsule_body[k], &capsule_mask[2 * k], capsule_body[j], &capsule_mask[2 * j]))
                pair_cc.insert(pair_cc.end(), {k, j});
    // Phase 13: the parent of each body and which bodies move, for max_rows (the pair
    // tests of the contact slots, on the host)
    parent_of = m.parent;
    moves.resize(size_t(m.nbody()));
    for (int b = 0; b < m.nbody(); ++b) moves[size_t(b)] = body_moves(m, b) ? 1 : 0;
    compute_invweight0(m, body_invweight0, dof_invweight0);
}

void ConstraintModel::add_plane(Vec3 n, Vec3 p, float friction) {
    const float len = length(n);
    if (!(len > 0.0f)) throw std::runtime_error("add_plane: zero normal");
    n = n / len;
    plane_normal.insert(plane_normal.end(), {n.x, n.y, n.z});
    plane_point.insert(plane_point.end(), {p.x, p.y, p.z});
    plane_friction.push_back(friction);
}

void ConstraintModel::set_heightfield(int nx, int ny, float cell, float x0, float y0, std::vector<float> heights) {
    if (nx < 2 || ny < 2 || !(cell > 0.0f)) throw std::runtime_error("set_heightfield: needs nx, ny >= 2 and cell > 0");
    if (heights.size() != size_t(nx) * ny) throw std::runtime_error("set_heightfield: heights must have nx * ny values");
    hf_nx = nx;
    hf_ny = ny;
    hf_cell = cell;
    hf_x0 = x0;
    hf_y0 = y0;
    hf_heights = std::move(heights);
}

int ConstraintModel::max_rows() const {
    const int rows_per_contact = opt.friction > 0.0f ? 4 : 1;
    const int nground = static_cast<int>(plane_point.size() / 3) + (hf_heights.empty() ? 0 : 1);
    const int nsphere = static_cast<int>(sphere_radius.size()), nbox = static_cast<int>(box_body.size());
    const int nplane = static_cast<int>(plane_point.size() / 3);
    const int ncap = static_cast<int>(capsule_body.size());
    // Only the pairs the contact slots can emit (constraints.h: the same tests, Phase 13):
    // not on one body or a parent and its child, the shapes' filters let them touch. A box
    // touches a plane with at most 4 corners (MuJoCo mjc_PlaneBox); a capsule touches a
    // plane or a box with at most 2 points (mjc_PlaneCapsule, mjc_CapsuleBox); two boxes
    // with at most 8 points (mjraw_BoxBox); a sphere pair or a sphere-capsule pair with 1,
    // a capsule pair with 2 (parallel).
    auto related = [&](int b1, int b2) {
        return b1 == b2 || parent_of[size_t(b1)] == b2 || parent_of[size_t(b2)] == b1;
    };
    long contacts = 0;
    for (int s = 0; s < nsphere; ++s) {
        if (mask_touches_ground(&sphere_mask[2 * s])) contacts += nground;
        for (int k = 0; k < nbox; ++k)
            if (!related(sphere_body[size_t(s)], box_body[size_t(k)]) && masks_touch(&sphere_mask[2 * s], &box_mask[2 * k]))
                contacts += 1;
    }
    for (int k = 0; k < nbox; ++k) {
        if (mask_touches_ground(&box_mask[2 * k])) contacts += 4L * nplane;
        for (int j = k + 1; j < nbox; ++j)
            if (!related(box_body[size_t(k)], box_body[size_t(j)]) && masks_touch(&box_mask[2 * k], &box_mask[2 * j]))
                contacts += 8;
    }
    for (int c = 0; c < ncap; ++c) {
        if (moves[size_t(capsule_body[size_t(c)])] && mask_touches_ground(&capsule_mask[2 * c])) contacts += 2L * nplane;
        for (int k = 0; k < nbox; ++k)
            if (!related(capsule_body[size_t(c)], box_body[size_t(k)]) &&
                masks_touch(&capsule_mask[2 * c], &box_mask[2 * k]))
                contacts += 2;
    }
    contacts += long(pair_ss.size() / 2) + long(pair_sc.size() / 2) + 2L * long(pair_cc.size() / 2);
    return static_cast<int>(friction_dadr.size()) + 2 * static_cast<int>(limit_qadr.size()) +
           rows_per_contact * static_cast<int>(contacts);
}

ConstraintView ConstraintModel::view() const {
    ConstraintView v;
    v.nbody = nbody;
    v.nv = nv;
    v.nlimit = static_cast<int>(limit_qadr.size());
    v.limit_qadr = limit_qadr.data();
    v.limit_dadr = limit_dadr.data();
    v.limit_lower = limit_lower.data();
    v.limit_upper = limit_upper.data();
    v.nsphere = static_cast<int>(sphere_radius.size());
    v.sphere_body = sphere_body.data();
    v.nfriction = int(friction_dadr.size());
    v.friction_dadr = friction_dadr.data();
    v.friction_loss = friction_loss.data();
    v.sphere_pos = sphere_pos.data();
    v.sphere_radius = sphere_radius.data();
    v.nplane = static_cast<int>(plane_point.size() / 3);
    v.plane_normal = plane_normal.data();
    v.plane_point = plane_point.data();
    v.nbox = static_cast<int>(box_body.size());
    v.box_body = box_body.data();
    v.box_pos = box_pos.data();
    v.box_quat = box_quat.data();
    v.box_half = box_half.data();
    v.ncapsule = static_cast<int>(capsule_body.size());
    v.capsule_body = capsule_body.data();
    v.capsule_pos = capsule_pos.data();
    v.capsule_quat = capsule_quat.data();
    v.capsule_size = capsule_size.data();
    v.sphere_mask = sphere_mask.data();
    v.box_mask = box_mask.data();
    v.capsule_mask = capsule_mask.data();
    v.sphere_friction = sphere_friction.data();
    v.box_friction = box_friction.data();
    v.capsule_friction = capsule_friction.data();
    v.plane_friction = plane_friction.data();
    v.npair_ss = int(pair_ss.size() / 2);
    v.npair_sc = int(pair_sc.size() / 2);
    v.npair_cc = int(pair_cc.size() / 2);
    v.pair_ss = pair_ss.data();
    v.pair_sc = pair_sc.data();
    v.pair_cc = pair_cc.data();
    if (!hf_heights.empty()) v.hfield = HeightfieldView{hf_nx, hf_ny, hf_cell, hf_x0, hf_y0, hf_heights.data()};
    v.body_invweight0 = body_invweight0.data();
    v.dof_invweight0 = dof_invweight0.data();

    // MuJoCo getsolparam + mj_makeImpedance, "standard" (positive) solref.
    const float timeconst = std::max(opt.solref[0], 2.0f * opt.timestep);
    const float dampratio = opt.solref[1];
    for (int i = 0; i < 5; ++i) v.solimp[i] = opt.solimp[i];
    // MuJoCo clamps solimp: dmin, dmax in [0.0001, 0.9999], width >= 0, mid in [0.0001, 0.9999], power >= 1.
    v.solimp[0] = std::min(0.9999f, std::max(0.0001f, v.solimp[0]));
    v.solimp[1] = std::min(0.9999f, std::max(0.0001f, v.solimp[1]));
    v.solimp[2] = std::max(0.0f, v.solimp[2]);
    v.solimp[3] = std::min(0.9999f, std::max(0.0001f, v.solimp[3]));
    v.solimp[4] = std::max(1.0f, v.solimp[4]);
    const float dmax = v.solimp[1];
    v.K = 1.0f / std::max(1e-15f, dmax * dmax * timeconst * timeconst * dampratio * dampratio);
    v.B = 2.0f / std::max(1e-15f, dmax * timeconst);
    v.friction = opt.friction;
    v.impratio = opt.impratio;
    v.capsule_box_both_ends = opt.capsule_box_both_ends ? 1 : 0;
    v.max_rows = max_rows();
    v.max_iterations = opt.max_iterations;
    return v;
}

}  // namespace forge
