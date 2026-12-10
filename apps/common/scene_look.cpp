#include "common/scene_look.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace pipeline {

// ---- ImageLook ---------------------------------------------------------------------

namespace {

float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float linear_to_srgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; }

struct Luts {
    float to_lin[256];
    static constexpr int kN = 16384;  // linear 0..1 -> display 0..1 (nearest: under 1/1000 off)
    float to_srgb[kN + 1];
    static constexpr int kNoise = 4096;  // standard normal numbers (the noise picks them by hash)
    float normal[kNoise];
    Luts() {
        for (int i = 0; i < 256; ++i) to_lin[i] = srgb_to_linear(float(i) / 255.0f);
        for (int i = 0; i <= kN; ++i) to_srgb[i] = linear_to_srgb((float(i) + 0.5f) / float(kN));
        // the normal distribution's quantiles at evenly spaced probabilities (Acklam's
        // inverse, refined by one Newton step): an exact normal histogram
        for (int i = 0; i < kNoise; ++i) normal[i] = inverse_normal((double(i) + 0.5) / double(kNoise));
    }
    float srgb(float lin) const {
        const int i = int(std::min(std::max(lin, 0.0f), 1.0f) * float(kN));
        return to_srgb[std::min(i, kN)];
    }
    static float inverse_normal(double p) {
        static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                   1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
        static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                   6.680131188771972e+01, -1.328068155288572e+01};
        static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                   -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
        static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                   3.754408661907416e+00};
        double x;
        if (p < 0.02425) {
            const double q = std::sqrt(-2 * std::log(p));
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        } else if (p > 1 - 0.02425) {
            const double q = std::sqrt(-2 * std::log(1 - p));
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        } else {
            const double q = p - 0.5, r = q * q;
            x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
                (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
        }
        const double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;  // one Newton step
        return float(x - e * std::sqrt(2.0 * 3.14159265358979) * std::exp(x * x / 2));
    }
};
const Luts& luts() {
    static const Luts l;
    return l;
}

// a standard normal number from a counter (no state: any thread, any order)
inline uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

LookTables look_tables() {
    const Luts& L = luts();
    return LookTables{L.to_lin, L.to_srgb, Luts::kN, L.normal, Luts::kNoise};
}

int ImageLook::blur_kernel(int w, float k[17]) const {
    const float sigma = blur * float(w) / 256.0f;
    if (!(sigma > 0.05f)) return 0;
    const int r = std::min(8, int(std::ceil(2.5f * sigma)));
    float ks = 0;
    for (int i = -r; i <= r; ++i) ks += (k[i + r] = std::exp(-0.5f * float(i * i) / (sigma * sigma)));
    for (int i = 0; i <= 2 * r; ++i) k[i] /= ks;
    return r;
}

void ImageLook::curve(uint8_t out[kCurve + 1]) const {
    for (int i = 0; i <= kCurve; ++i) {
        const float v = float(i) / float(kCurve);
        const float o = lift + (1.0f - lift) * (gamma == 1.0f ? v : std::pow(v, gamma));
        out[i] = uint8_t(std::min(std::max(o, 0.0f), 1.0f) * 255.0f + 0.5f);
    }
}

uint64_t ImageLook::frame_key(uint64_t frame) const { return mix64(seed ^ (frame * 0x2545f4914f6cdd1dull)); }

float ImageLook::frame_flicker(uint64_t key0) const {
    return 1.0f + flicker * (float(mix64(key0 ^ 0xf11cull) >> 40) * (2.0f / 16777216.0f) - 1.0f);
}

void ImageLook::apply(uint8_t* rgb, int w, int h, uint64_t frame) const {
    if (!on || w <= 0 || h <= 0) return;
    const Luts& L = luts();
    const size_t n = size_t(w) * size_t(h);
    thread_local std::vector<float> img, tmp;
    img.resize(3 * n), tmp.resize(3 * n);
    {
        float* __restrict__ im = img.data();
        const float* __restrict__ lut = L.to_lin;
        for (size_t i = 0; i < 3 * n; ++i) im[i] = lut[rgb[i]];
    }
    float k[17];
    if (const int r = blur_kernel(w, k)) {  // separable gaussian, edges repeated; whole rows at a time (vectorizes)
        const size_t row = size_t(w) * 3;
        thread_local std::vector<float> pad;
        pad.resize(size_t(w + 2 * r) * 3);
        for (int y = 0; y < h; ++y) {  // across: the row with its edge pixels repeated r times
            const float* src = img.data() + size_t(y) * row;
            for (int x = -r; x < w + r; ++x) {
                const float* p = src + size_t(std::min(std::max(x, 0), w - 1)) * 3;
                float* d = pad.data() + size_t(x + r) * 3;
                d[0] = p[0], d[1] = p[1], d[2] = p[2];
            }
            float* out = tmp.data() + size_t(y) * row;
            for (size_t q = 0; q < row; ++q) out[q] = 0.0f;
            for (int i = 0; i <= 2 * r; ++i) {
                const float* p = pad.data() + size_t(i) * 3;
                const float ki = k[i];
                for (size_t q = 0; q < row; ++q) out[q] += ki * p[q];
            }
        }
        for (int y = 0; y < h; ++y) {  // down: whole rows
            float* out = img.data() + size_t(y) * row;
            for (size_t q = 0; q < row; ++q) out[q] = 0.0f;
            for (int i = -r; i <= r; ++i) {
                const float* p = tmp.data() + size_t(std::min(std::max(y + i, 0), h - 1)) * row;
                const float ki = k[i + r];
                for (size_t q = 0; q < row; ++q) out[q] += ki * p[q];
            }
        }
    }
    // display-value curve (gamma, black level) as a table
    constexpr int kG = kCurve;  // display value -> the output byte (nearest: under 1/8 of a step off)
    uint8_t cv_table[kG + 1];
    curve(cv_table);
    const bool noisy = noise_read > 0.0f || noise_shot > 0.0f;
    const uint64_t key0 = frame_key(frame);
    // flicker: this frame's brightness, 1 +- flicker (uniform; mains-powered lights and the
    // camera's auto exposure)
    const float fl = frame_flicker(key0);
    // locals: rgb is uint8_t*, which may alias anything, so the compiler would reload every
    // member and pointer after each store
    const float iw = 2.0f / float(w), ih = 2.0f / float(h), vig = 0.5f * vignette, sat = saturation;
    const float g0 = gain[0] * fl, g1 = gain[1] * fl, g2 = gain[2] * fl, shot = noise_shot, read2 = noise_read * noise_read;
    const float* __restrict__ src = img.data();
    uint8_t* __restrict__ dst = rgb;
    const uint8_t* __restrict__ cv = cv_table;
    for (int y = 0; y < h; ++y) {
        const float dy = (float(y) + 0.5f) * ih - 1.0f;
        for (int x = 0; x < w; ++x) {
            const float dx = (float(x) + 0.5f) * iw - 1.0f;
            const float v = 1.0f - vig * (dx * dx + dy * dy);  // the corners: r^2 = 2 -> 1 - vignette
            const size_t p = 3 * (size_t(y) * size_t(w) + size_t(x));
            float lin[3] = {src[p] * g0 * v, src[p + 1] * g1 * v, src[p + 2] * g2 * v};
            if (noisy) {  // one hash per pixel: three 12-bit picks of the normal table
                const uint64_t r = mix64(key0 + p);
                for (int c = 0; c < 3; ++c)
                    lin[c] += std::sqrt(shot * std::max(lin[c], 0.0f) + read2) *
                              L.normal[(r >> (12 * c)) & uint64_t(Luts::kNoise - 1)];
            }
            const float d0 = L.srgb(lin[0]), d1 = L.srgb(lin[1]), d2 = L.srgb(lin[2]);
            const float Y = 0.299f * d0 + 0.587f * d1 + 0.114f * d2;
            const float d[3] = {d0, d1, d2};
            for (int c = 0; c < 3; ++c) {  // saturation, then the gamma / black level curve (nearest)
                const int i = int(std::min(std::max(Y + sat * (d[c] - Y), 0.0f), 1.0f) * float(kG) + 0.5f);
                dst[p + size_t(c)] = cv[i];
            }
        }
    }
}

LookMode look_mode() {
    const char* e = std::getenv("CRUCIBLE_LOOK");
    const std::string m = e && *e ? e : "random";
    if (m == "random") return LookMode::kRandom;
    if (m == "nominal") return LookMode::kNominal;
    if (m == "off") return LookMode::kOff;
    throw std::runtime_error("CRUCIBLE_LOOK must be random, nominal or off");
}

uint64_t look_seed() {
    const char* e = std::getenv("CRUCIBLE_LOOK_SEED");
    return e && *e ? std::strtoull(e, nullptr, 10) : 1ull;
}

const char* look_name(LookMode m) {
    return m == LookMode::kRandom ? "random" : m == LookMode::kNominal ? "nominal" : "off";
}

}  // namespace pipeline

#ifndef CRUCIBLE_NO_CAMERAS
#include "forge/env/tasks/openarm_drawer.h"
#include "forge/util/rng.h"

namespace pipeline {

namespace {

using Drawer = forge::OpenArmDrawerTask;
using forge::Vec3;
constexpr float kDeg = 0.017453293f;

struct Rgb {
    float r, g, b;
};
// a colour around c: each channel times 1 +- j
Rgb jitter(forge::Rng& g, Rgb c, float j) {
    auto f = [&](float x) { return std::min(1.0f, x * g.uniform(1.0f - j, 1.0f + j)); };
    return {f(c.r), f(c.g), f(c.b)};
}
template <size_t N>
Rgb pick(forge::Rng& g, const Rgb (&palette)[N]) {
    return palette[std::min(N - 1, size_t(g.uniform() * float(N)))];
}

// display colours (sRGB, as the meshes'); lit by the env's light
const Rgb kWalls[] = {{0.92f, 0.92f, 0.90f}, {0.93f, 0.90f, 0.82f}, {0.78f, 0.79f, 0.80f}, {0.85f, 0.45f, 0.18f},
                      {0.70f, 0.80f, 0.88f}, {0.75f, 0.85f, 0.72f}, {0.85f, 0.78f, 0.65f}, {0.55f, 0.38f, 0.22f},
                      {0.36f, 0.37f, 0.40f}};
const Rgb kFloors[] = {{0.35f, 0.35f, 0.37f}, {0.18f, 0.18f, 0.20f}, {0.50f, 0.35f, 0.20f}, {0.75f, 0.74f, 0.70f},
                       {0.25f, 0.30f, 0.40f}, {0.45f, 0.42f, 0.38f}};
// furniture: cardboard, black, white, gray, wood
const Rgb kFurniture[] = {{0.66f, 0.50f, 0.32f}, {0.08f, 0.08f, 0.09f}, {0.90f, 0.90f, 0.88f}, {0.50f, 0.50f, 0.52f},
                          {0.55f, 0.38f, 0.22f}};

flux::Quad quad(Vec3 c, Vec3 u, Vec3 v, Rgb k) {
    return flux::Quad{{c.x, c.y, c.z}, {u.x, u.y, u.z}, {v.x, v.y, v.z}, {k.r, k.g, k.b, 1.0f}, 0.0f};
}

// The table in the drawer's mesh (tools/drawer_to_cmesh.py, Kartik's): its top at z 0, x
// kTableFront .. 0.94, y -0.445 .. 1.0; the robot's body around x 0, |y| < 0.7
constexpr float kTableBack = 0.94f, kTableRight = -0.445f, kTableLeft = 1.0f;

// The room of one env (kRoomQuads at most)
std::vector<flux::Quad> room(forge::Rng& g, bool nominal) {
    std::vector<flux::Quad> q;
    const float floor_z = nominal ? -0.75f : -g.uniform(0.70f, 0.80f);
    const float xb = kTableBack + (nominal ? 1.0f : g.uniform(0.3f, 2.0f));
    const float xf = -(nominal ? 1.5f : g.uniform(0.8f, 2.5f));
    const float yl = kTableLeft + (nominal ? 1.0f : g.uniform(0.3f, 2.0f));
    const float yr = std::min(kTableRight, -0.7f) - (nominal ? 1.0f : g.uniform(0.3f, 2.0f));
    const float top = floor_z + (nominal ? 2.8f : g.uniform(2.5f, 3.2f));
    const float cx = 0.5f * (xb + xf), cy = 0.5f * (yl + yr), hx = 0.5f * (xb - xf), hy = 0.5f * (yl - yr);
    const float cz = 0.5f * (floor_z + top), hz = 0.5f * (top - floor_z);
    const Rgb floor_c = nominal ? Rgb{0.20f, 0.20f, 0.22f} : jitter(g, pick(g, kFloors), 0.08f);
    q.push_back(quad({cx, cy, floor_z}, {hx, 0, 0}, {0, hy, 0}, floor_c));
    q.push_back(quad({cx, cy, top}, {hx, 0, 0}, {0, hy, 0}, nominal ? Rgb{0.9f, 0.9f, 0.9f} : jitter(g, kWalls[0], 0.05f)));
    // the walls: back (+x), front (-x, behind the robot), left (+y), right (-y)
    struct Wall {
        Vec3 c, along;  // center, unit along
        float half;     // half length
        Vec3 in;        // into the room
    };
    const Wall walls[4] = {{{xb, cy, cz}, {0, 1, 0}, hy, {-1, 0, 0}},
                           {{xf, cy, cz}, {0, 1, 0}, hy, {1, 0, 0}},
                           {{cx, yl, cz}, {1, 0, 0}, hx, {0, -1, 0}},
                           {{cx, yr, cz}, {1, 0, 0}, hx, {0, 1, 0}}};
    const Rgb nominal_wall{0.85f, 0.85f, 0.84f};  // nominal: plain light gray walls, a dark floor, nothing else
    for (int k = 0; k < 4; ++k) {
        const Wall& w = walls[k];
        const Rgb c = nominal ? nominal_wall : jitter(g, pick(g, kWalls), 0.06f);
        q.push_back(quad(w.c, w.along * w.half, {0, 0, hz}, c));
    }
    // furniture on the floor: around the table, not under it, not at the robot
    const int boxes = nominal ? 0 : int(g.uniform(2.0f, 9.0f));
    for (int b = 0; b < std::min(boxes, 8); ++b) {
        Vec3 c, h;
        float yaw = 0;
        bool ok = false;
        {
            for (int t = 0; t < 20 && !ok; ++t) {
                h = {g.uniform(0.1f, 0.45f), g.uniform(0.1f, 0.45f), g.uniform(0.15f, 0.65f)};
                yaw = g.uniform(0.0f, 1.5708f);
                const float rr = std::hypot(h.x, h.y);  // its footprint's radius
                c = {g.uniform(xf + rr, xb - rr), g.uniform(yr + rr, yl - rr), 0};
                const bool table = c.x > Drawer::kTableFront - rr - 0.05f && c.x < kTableBack + rr + 0.05f &&
                                   c.y > kTableRight - rr - 0.05f && c.y < kTableLeft + rr + 0.05f;
                const bool robot = c.x < Drawer::kTableFront + rr && std::fabs(c.y) < 0.7f + rr;
                ok = !table && !robot && xb - xf > 2 * rr && yl - yr > 2 * rr;
            }
        }
        if (!ok) continue;
        c.z = floor_z + h.z;
        const Rgb col = jitter(g, pick(g, kFurniture), 0.08f);
        const float rgb[3] = {col.r, col.g, col.b};
        flux::Quad f[6];
        flux::box_quads(c, {std::cos(yaw), std::sin(yaw), 0}, {-std::sin(yaw), std::cos(yaw), 0}, {0, 0, 1}, h, rgb, f,
                        false);
        q.insert(q.end(), f, f + 6);
    }
    if (int(q.size()) > DrawerLook::kRoomQuads) q.resize(size_t(DrawerLook::kRoomQuads));
    return q;
}

// mesh links -> colour groups
enum Group { kTable, kCabinet, kMarkerRed, kMarkerBlue, kArm, kHousing, kFinger, kGroups };
int group_of(const std::string& n) {
    auto ends = [&](const char* s) {
        const std::string t(s);
        return n.size() >= t.size() && n.compare(n.size() - t.size(), t.size(), t) == 0;
    };
    if (n == "openarm_cell") return kTable;
    if (n == "cabinet" || n == "drawer1" || n == "drawer2") return kCabinet;
    if (n == "marker_red") return kMarkerRed;
    if (n == "marker_blue") return kMarkerBlue;
    if (ends("_ee_base_link")) return kHousing;
    if (ends("_finger")) return kFinger;
    return kArm;
}
// per group: overall gain range, each channel's +-, lift range (linear light)
struct TintRange {
    float g0, g1, ch, l0, l1;
};
const TintRange kTints[kGroups] = {
    {0.85f, 1.03f, 0.03f, 0.0f, 0.0f},   // table (and the robot's body pillar)
    {0.60f, 1.80f, 0.06f, 0.0f, 0.02f},  // cabinet, drawers, handles
    {0.80f, 1.20f, 0.05f, 0.0f, 0.01f},  // red marker
    {0.80f, 1.20f, 0.05f, 0.0f, 0.01f},  // blue marker
    {0.80f, 1.20f, 0.04f, 0.0f, 0.02f},  // arm links
    {0.70f, 1.60f, 0.05f, 0.0f, 0.04f},  // gripper housing
    {0.85f, 1.05f, 0.03f, 0.0f, 0.02f},  // fingers
};

// Nominal: fitted to Kartik's head frames: his lit table about 175 / 255, its shadows about
// 133 / 255 (edges about 1 cm soft), so the ambient light is about 55 % of the lit table's (in
// linear light); the shadows fall toward +y and -x: the main light from -y, +x, about 55 deg
// up. Random: around that.
flux::LightingSettings light(forge::Rng& g, bool nominal) {
    flux::LightingSettings s;
    const Vec3 sky{0.150f, 0.155f, 0.165f}, ground{0.080f, 0.078f, 0.075f};
    s.sun_dir = forge::normalize(Vec3{0.256f, -0.513f, 0.819f});
    s.sun_intensity = 1.0f;
    s.sun_color = {1.0f, 0.97f, 0.92f};
    s.sky = sky, s.ground = ground, s.exposure = 0.88f;
    s.shadow_soft = 1.5f;  // texels of the 256 tile (7 mm): his shadows' edges are a centimetre or so
    if (nominal) return s;
    const float el = g.uniform(40.0f, 88.0f) * kDeg, az = g.uniform(0.0f, 360.0f) * kDeg;
    s.sun_dir = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
    s.sun_intensity = g.uniform(0.6f, 1.6f);
    const float t = g.uniform();  // warm (about 3000 K) .. cool (about 6500 K)
    const Vec3 warm{1.0f, 0.88f, 0.74f}, cool{0.88f, 0.94f, 1.0f};
    s.sun_color = warm + (cool - warm) * t;
    const float ks = g.uniform(0.6f, 1.6f), kg = g.uniform(0.6f, 1.6f);
    s.sky = {sky.x * ks * g.uniform(0.95f, 1.05f), sky.y * ks * g.uniform(0.95f, 1.05f), sky.z * ks * g.uniform(0.95f, 1.05f)};
    s.ground = ground * kg;
    s.exposure = 0.88f * g.uniform(0.75f, 1.3f);
    s.shadow_soft = g.uniform(0.8f, 3.0f);
    return s;
}

ImageLook draw_image_look(forge::Rng& g, bool head, LookMode mode, uint64_t seed) {
    ImageLook L;
    L.seed = seed;
    if (mode == LookMode::kOff) return L;
    L.on = true;
    if (mode == LookMode::kNominal) {
        L.blur = head ? 0.4f : 0.8f, L.vignette = head ? 0.35f : 0.15f;  // the head: his frames' top 0.84 x the middle (linear)
        L.noise_read = 0.004f, L.noise_shot = 0.001f, L.lift = 0.03f, L.saturation = 0.9f, L.flicker = 0.01f;
        return L;
    }
    L.blur = head ? g.uniform(0.0f, 0.7f) : g.uniform(0.2f, 1.3f);
    const float wb[3] = {g.uniform(0.92f, 1.08f), g.uniform(0.92f, 1.08f), g.uniform(0.92f, 1.08f)};
    const float mean = (wb[0] + wb[1] + wb[2]) / 3.0f, ex = g.uniform(0.85f, 1.15f);
    for (int c = 0; c < 3; ++c) L.gain[c] = wb[c] / mean * ex;
    L.vignette = head ? g.uniform(0.1f, 0.5f) : g.uniform(0.0f, 0.3f);
    L.noise_read = g.uniform(0.002f, 0.008f);
    L.noise_shot = g.uniform(0.0f, 0.003f);
    L.gamma = g.uniform(0.85f, 1.15f);
    L.lift = g.uniform(0.0f, 0.06f);
    L.saturation = g.uniform(0.7f, 1.15f);
    L.flicker = g.uniform(0.0f, 0.03f);
    return L;
}

// the head's raw ZED lens (p15o): kHeadRaw, jittered by kHeadRawJitter when 'jit', in a
// w-wide image
flux::Lens head_lens(forge::Rng& rng, bool jit, int w, int h) {
    const float s = float(w) / Drawer::kHeadRawW;
    if (std::fabs(Drawer::kHeadRawH * s - float(h)) > 0.5f)
        throw std::runtime_error("the drawer's head camera: its image is 16:9 (the raw 1280 x 720 scaled)");
    const Drawer::RawLens& b = Drawer::kHeadRaw;
    const Drawer::RawLensJitter& j = Drawer::kHeadRawJitter;
    const float df = jit ? rng.uniform(-j.f, j.f) : 0.0f, dcx = jit ? rng.uniform(-j.c, j.c) : 0.0f,
                dcy = jit ? rng.uniform(-j.c, j.c) : 0.0f, dk1 = jit ? rng.uniform(-j.k1, j.k1) : 0.0f,
                dk2 = jit ? rng.uniform(-j.k2, j.k2) : 0.0f;
    flux::Lens L;
    L.fx = b.fx * (1.0f + df) * s, L.fy = b.fy * (1.0f + df) * s;
    L.cx = (b.cx + dcx) * s, L.cy = (b.cy + dcy) * s;
    L.k1 = b.k1 + dk1, L.k2 = b.k2 + dk2, L.k3 = b.k3, L.p1 = b.p1, L.p2 = b.p2;
    return L;
}
// a wrist B0495 near its pinhole (fy 603.024 at 960 x 600, centered), a little distorted
flux::Lens wrist_lens(forge::Rng& g, int w, int h) {
    const float s = float(w) / float(Drawer::kWristW_i), f = Drawer::kWristFy * s * g.uniform(0.97f, 1.03f);
    flux::Lens L;
    L.fx = L.fy = f;
    L.cx = 0.5f * float(w) + g.uniform(-12.0f, 12.0f) * s, L.cy = 0.5f * float(h) + g.uniform(-12.0f, 12.0f) * s;
    L.k1 = g.uniform(-0.06f, 0.02f), L.k2 = g.uniform(-0.02f, 0.02f);
    return L;
}

std::string head_lens_mode() {
    const char* e = std::getenv("CRUCIBLE_HEAD_LENS");
    const std::string m = e && *e ? e : "random";
    if (m != "random" && m != "fixed" && m != "pinhole") throw std::runtime_error("CRUCIBLE_HEAD_LENS must be random, fixed or pinhole");
    return m;
}

constexpr int kLensBank = 16;  // random looks: each episode one of these per camera (their maps are big)
constexpr uint64_t kLookKey = 0x4c4f4f4bull;  // "LOOK"

}  // namespace

StackCameraRig::Extras DrawerLook::extras(LookMode mode) {
    StackCameraRig::Extras x;
    if (mode == LookMode::kOff) return x;
    x.env_quads = kRoomQuads;
    x.shadows = true;
    x.shadow_tile = 256;
    // the work area: the table from the robot to past the cabinet, up to the raised arms
    x.shadow_center = {0.45f, 0.0f, 0.3f};
    x.shadow_half = {0.55f, 0.65f, 0.35f};
    x.lit_quads = true;
    return x;
}

DrawerLook::DrawerLook(StackCameraRig& rig, int num_envs, const std::vector<int>& w, const std::vector<int>& h,
                       LookMode mode)
    : rig_(rig), n_(num_envs), w_(w), h_(h), mode_(mode), seed_(look_seed()) {
    if (int(w.size()) != kCams || int(h.size()) != kCams) throw std::runtime_error("DrawerLook: one size per camera");
    episode_.assign(size_t(n_), 0);
    delay_.assign(size_t(n_), 0.0f);
    images_.assign(size_t(n_) * kCams, ImageLook{});
    for (const std::string& name : rig.mesh_links()) link_group_.push_back(group_of(name));
    // the head lens (all modes; CRUCIBLE_HEAD_LENS): off: each env its own, as p15o
    const std::string hl = head_lens_mode();
    if (hl != "pinhole") {
        if (mode_ == LookMode::kRandom && hl == "random") {
            for (int k = 0; k < kLensBank; ++k) {
                forge::Rng g(0x4c454e53ull, uint64_t(1000000 + k), seed_);  // "LENS"
                const flux::Lens L = head_lens(g, true, w_[0], h_[0]);
                head_bank_.push_back({L, rig_.lens_map(0, L)});
            }
        } else if (hl == "fixed" || mode_ == LookMode::kNominal) {
            forge::Rng g(0, 0, 0);
            const flux::Lens L = head_lens(g, false, w_[0], h_[0]);
            head_bank_.push_back({L, rig_.lens_map(0, L)});
        } else {  // off, random lens: p15o's per-env lenses
            for (int e = 0; e < n_; ++e) {
                forge::Rng g(0x4c454e53ull, uint64_t(e), 0);
                rig_.set_lens(0, e, head_lens(g, true, w_[0], h_[0]));
            }
        }
    }
    if (mode_ == LookMode::kRandom)
        for (int k = 0; k < kLensBank; ++k) {
            forge::Rng g(0x57524953ull, uint64_t(k), seed_);  // "WRIS"
            const flux::Lens L = wrist_lens(g, w_[1], h_[1]);
            wrist_bank_.push_back({L, rig_.lens_map(1, L), rig_.lens_map(3, L)});
        }
    for (int e = 0; e < n_; ++e) draw(e);
}

void DrawerLook::new_episode(int env) {
    if (mode_ == LookMode::kRandom) draw(env);
}

void DrawerLook::draw(int e) {
    const uint32_t ep = episode_[size_t(e)]++;
    forge::Rng g(seed_ ^ kLookKey, uint64_t(e), ep);
    if (!head_bank_.empty()) {
        const HeadLens& hl = head_bank_[std::min(head_bank_.size() - 1, size_t(g.uniform() * float(head_bank_.size())))];
        rig_.set_lens(0, e, hl.lens, hl.map);
    }
    if (mode_ == LookMode::kOff) return;
    const bool nominal = mode_ == LookMode::kNominal;
    delay_[size_t(e)] = nominal ? 1.5f : g.uniform(1.0f, 2.0f);
    rig_.set_lighting(e, light(g, nominal));
    rig_.set_env_quads(e, room(g, nominal));
    std::vector<std::array<float, 4>> tints(link_group_.size(), std::array<float, 4>{1.0f, 1.0f, 1.0f, 0.0f});
    if (!nominal) {
        std::array<float, 4> group[kGroups];
        for (int k = 0; k < kGroups; ++k) {
            const TintRange& r = kTints[k];
            const float base = g.uniform(r.g0, r.g1);
            for (int c = 0; c < 3; ++c) group[k][size_t(c)] = base * g.uniform(1.0f - r.ch, 1.0f + r.ch);
            group[k][3] = g.uniform(r.l0, r.l1);
        }
        for (size_t l = 0; l < link_group_.size(); ++l) tints[l] = group[link_group_[l]];
    }
    rig_.set_tints(e, tints);
    for (int c = 0; c < kCams; ++c) {
        StackCameraRig::ViewOffset o;
        if (!nominal && c != 2) {  // camera 2: the cell's ceiling camera (not on the real robot)
            const float d = c == 0 ? 0.01f : 0.002f, a = 1.0f * kDeg;
            o.right = g.uniform(-d, d), o.up = g.uniform(-d, d), o.forward = g.uniform(-d, d);
            o.yaw = g.uniform(-a, a), o.pitch = g.uniform(-a, a), o.roll = g.uniform(-a, a);
        }
        rig_.set_view_offset(e, c, o);
        images_[size_t(e) * kCams + size_t(c)] =
            draw_image_look(g, c == 0, mode_, mix64(seed_ ^ (uint64_t(e) << 20) ^ (uint64_t(c) << 52) ^ ep));
    }
    if (!wrist_bank_.empty()) {  // each wrist its own lens from the bank
        for (int c : {1, 3}) {
            const WristLens& wl = wrist_bank_[std::min(wrist_bank_.size() - 1, size_t(g.uniform() * float(wrist_bank_.size())))];
            rig_.set_lens(c, e, wl.lens, c == 1 ? wl.map1 : wl.map3);
        }
    }
}

void DrawerLook::finish(int env, int cam, uint8_t* rgb, int w, int h, uint64_t frame) const {
    images_[size_t(env) * kCams + size_t(cam)].apply(rgb, w, h, frame);
}

}  // namespace pipeline
#endif
