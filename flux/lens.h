#pragma once
// A real lens for flux::BatchCamera (p15o): OpenCV's pinhole + Brown-Conrady distortion model,
// the one camera calibration files use (the ZED SDK's SN<serial>.conf: fx fy cx cy k1 k2 k3
// p1 p2). A camera with a lens is rendered as a wider pinhole image and bent through the
// lens when its image is copied out (BatchCamera::set_lens): each output pixel reads the
// pinhole pixel its ray goes through.
//
// Coordinates: pixel (u, v) of the output image, u right, v down, pixel centers at +0.5.
// The normalized distorted point (xd, yd) = ((u - cx) / fx, (v - cy) / fy); the ray's
// direction in the camera frame (x right, y down, z forward) is (xu, yu, 1), with
//   r2 = xu^2 + yu^2, radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3,
//   xd = xu radial + 2 p1 xu yu + p2 (r2 + 2 xu^2),
//   yd = yu radial + p1 (r2 + 2 yu^2) + 2 p2 xu yu.
#include <cmath>
#include <vector>

namespace flux {

struct Lens {
    float fx = 0, fy = 0, cx = 0, cy = 0;  // pixels of the output image (fx = 0: no lens)
    float k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0;
    bool on() const { return fx > 0.0f && fy > 0.0f; }
};

// The ray (xu, yu) -> where it lands, normalized (xd, yd).
inline void lens_distort(const Lens& L, float xu, float yu, float& xd, float& yd) {
    const float r2 = xu * xu + yu * yu, radial = 1.0f + r2 * (L.k1 + r2 * (L.k2 + r2 * L.k3));
    xd = xu * radial + 2.0f * L.p1 * xu * yu + L.p2 * (r2 + 2.0f * xu * xu);
    yd = yu * radial + L.p1 * (r2 + 2.0f * yu * yu) + 2.0f * L.p2 * xu * yu;
}

// The inverse: a landing point (xd, yd) -> its ray (xu, yu). Fixed-point iteration (as
// OpenCV's undistortPoints), then Newton steps on the full model; returns the remaining
// error (normalized units; < 1e-6 for the lenses used here).
inline float lens_undistort(const Lens& L, float xd, float yd, float& xu, float& yu) {
    xu = xd, yu = yd;
    for (int it = 0; it < 20; ++it) {
        const float r2 = xu * xu + yu * yu, radial = 1.0f + r2 * (L.k1 + r2 * (L.k2 + r2 * L.k3));
        const float dx = 2.0f * L.p1 * xu * yu + L.p2 * (r2 + 2.0f * xu * xu);
        const float dy = L.p1 * (r2 + 2.0f * yu * yu) + 2.0f * L.p2 * xu * yu;
        xu = (xd - dx) / radial, yu = (yd - dy) / radial;
    }
    for (int it = 0; it < 4; ++it) {  // Newton (numeric Jacobian)
        float ex, ey;
        lens_distort(L, xu, yu, ex, ey);
        ex -= xd, ey -= yd;
        const float h = 1e-4f;
        float ax, ay, bx, by;
        lens_distort(L, xu + h, yu, ax, ay);
        lens_distort(L, xu, yu + h, bx, by);
        const float j00 = (ax - xd - ex) / h, j10 = (ay - yd - ey) / h, j01 = (bx - xd - ex) / h, j11 = (by - yd - ey) / h;
        const float det = j00 * j11 - j01 * j10;
        if (std::fabs(det) < 1e-12f) break;
        xu -= (j11 * ex - j01 * ey) / det;
        yu -= (-j10 * ex + j00 * ey) / det;
    }
    float ex, ey;
    lens_distort(L, xu, yu, ex, ey);
    return std::sqrt((ex - xd) * (ex - xd) + (ey - yd) * (ey - yd));
}

// The widest ray the output image (W x H) sees: max |xu| and |yu| over its border, so a
// pinhole render covering them covers the whole lens image.
inline void lens_extent(const Lens& L, int W, int H, float& max_xu, float& max_yu) {
    max_xu = max_yu = 0.0f;
    auto at = [&](float u, float v) {
        float xu, yu;
        lens_undistort(L, (u - L.cx) / L.fx, (v - L.cy) / L.fy, xu, yu);
        max_xu = std::fmax(max_xu, std::fabs(xu)), max_yu = std::fmax(max_yu, std::fabs(yu));
    };
    const int n = 64;
    for (int i = 0; i <= n; ++i) {
        const float s = float(i) / n;
        at(s * W, 0.0f), at(s * W, float(H)), at(0.0f, s * H), at(float(W), s * H);
    }
}

// The pinhole render (W x H, square pixels, centered) that covers the lens image: its
// vertical field of view (rad), with 'margin' (relative) to spare.
inline float lens_render_fovy(const Lens& L, int W, int H, float margin = 0.02f) {
    float mx, my;
    lens_extent(L, W, H, mx, my);
    const float t = std::fmax(my, mx * float(H) / float(W)) * (1.0f + margin);
    return 2.0f * std::atan(t);
}

// Where each output pixel (W x H, through lens L) reads the pinhole render (W x H, vertical
// field of view render_fovy, square pixels, centered): 2 floats per pixel (x, y in render
// pixels, centers at +0.5), row after row.
inline std::vector<float> lens_map(const Lens& L, int W, int H, float render_fovy) {
    std::vector<float> m(size_t(W) * H * 2);
    const float f = 0.5f * float(H) / std::tan(0.5f * render_fovy);
    for (int v = 0; v < H; ++v)
        for (int u = 0; u < W; ++u) {
            float xu, yu;
            lens_undistort(L, (u + 0.5f - L.cx) / L.fx, (v + 0.5f - L.cy) / L.fy, xu, yu);
            float* o = m.data() + (size_t(v) * W + u) * 2;
            o[0] = 0.5f * W + xu * f, o[1] = 0.5f * H + yu * f;
        }
    return m;
}

}  // namespace flux
