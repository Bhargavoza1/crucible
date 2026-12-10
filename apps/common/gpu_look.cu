// The camera images on the GPU (p15y): see gpu_look.h. Every float operation is the
// CPU's, rounded on its own (__fadd_rn, __fmul_rn, ...: the compiler may not fuse them),
// so the bytes match pipeline::ImageLook::apply and flux::lens_remap_rgba.
#include "common/gpu_look.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pipeline {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gpu_look: ") + what + ": " + cudaGetErrorString(e));
}

struct DevImg {
    const float* map;      // lens map (null: none)
    long long a, f, out;   // offsets: the render-size RGB8, the final size's floats, the output
    long long b;           // the final size's RGB8 (== a when not halved; the same buffer)
    int tile, rw, rh, ow, oh, half, look;  // look: 1 if its look is on
};

struct DevLook {
    float k[17];
    float vig, sat, shot, read2;
    int r, noisy;
    unsigned char curve[ImageLook::kCurve + 1];
};

struct DevFrame {
    float g[3];
    unsigned long long key0;
};

__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// copy_rgb: the tile through its lens (lens_remap_rgba) or as it is
__global__ void k_copy(const DevImg* imgs, const unsigned char* atlas, long long stride, int tile_w, int tile_h,
                       int per_row, unsigned char* rgb) {
    const DevImg im = imgs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= im.rw * im.rh) return;
    const int x = i % im.rw, y = i / im.rw;
    const int tx = (im.tile % per_row) * tile_w, ty = (im.tile / per_row) * tile_h;
    unsigned char* o = rgb + im.a + 3ll * i;
    if (!im.map) {
        const unsigned char* p = atlas + (long long)(ty + y) * stride + (long long)(tx + x) * 4;
        o[0] = p[0], o[1] = p[1], o[2] = p[2];
        return;
    }
    const int W = im.rw, H = im.rh;
    const float* m = im.map + 2ll * i;
    const float sx = fminf(fmaxf(__fsub_rn(m[0], 0.5f), 0.0f), float(W - 1));
    const float sy = fminf(fmaxf(__fsub_rn(m[1], 0.5f), 0.0f), float(H - 1));
    const int x0 = min(int(sx), W - 2), y0 = min(int(sy), H - 2);
    const float ax = __fsub_rn(sx, float(x0)), ay = __fsub_rn(sy, float(y0));
    const unsigned char* p00 = atlas + (long long)(ty + y0) * stride + (long long)(tx + x0) * 4;
    const unsigned char* p10 = p00 + 4;
    const unsigned char* p01 = p00 + stride;
    const unsigned char* p11 = p01 + 4;
    for (int c = 0; c < 3; ++c) {
        const float top = __fadd_rn(float(p00[c]), __fmul_rn(ax, __fsub_rn(float(p10[c]), float(p00[c]))));
        const float bot = __fadd_rn(float(p01[c]), __fmul_rn(ax, __fsub_rn(float(p11[c]), float(p01[c]))));
        o[c] = (unsigned char)lroundf(__fadd_rn(top, __fmul_rn(ay, __fsub_rn(bot, top))));
    }
}

// halve: 2 x 2 average, (sum + 2) / 4
__global__ void k_halve(const DevImg* imgs, const unsigned char* a, unsigned char* b) {
    const DevImg im = imgs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!im.half || i >= im.ow * im.oh) return;
    const int x = i % im.ow, y = i / im.ow, W = im.rw;
    const unsigned char* in = a + im.a;
    for (int c = 0; c < 3; ++c) {
        const int s = in[((2 * y) * W + 2 * x) * 3 + c] + in[((2 * y) * W + 2 * x + 1) * 3 + c] +
                      in[((2 * y + 1) * W + 2 * x) * 3 + c] + in[((2 * y + 1) * W + 2 * x + 1) * 3 + c];
        b[im.b + 3ll * i + c] = (unsigned char)((s + 2) / 4);
    }
}

// the look's first steps: bytes to linear light, then the blur across (edges repeated)
__global__ void k_lin_across(const DevImg* imgs, const DevLook* looks, const unsigned char* b, const float* to_lin,
                             float* tmp) {
    const DevImg im = imgs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!im.look || i >= im.ow * im.oh) return;
    const DevLook& L = looks[blockIdx.y];
    if (L.r == 0) return;
    const int x = i % im.ow, y = i / im.ow, w = im.ow;
    const unsigned char* row = b + im.b + 3ll * y * w;
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (int j = 0; j <= 2 * L.r; ++j) {
            const int xs = min(max(x + j - L.r, 0), w - 1);
            acc = __fadd_rn(acc, __fmul_rn(L.k[j], to_lin[row[3 * xs + c]]));
        }
        tmp[im.f + 3ll * i + c] = acc;
    }
}

// the blur down
__global__ void k_down(const DevImg* imgs, const DevLook* looks, const float* tmp, float* img) {
    const DevImg im = imgs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!im.look || i >= im.ow * im.oh) return;
    const DevLook& L = looks[blockIdx.y];
    if (L.r == 0) return;
    const int x = i % im.ow, y = i / im.ow, w = im.ow, h = im.oh;
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (int j = -L.r; j <= L.r; ++j) {
            const int ys = min(max(y + j, 0), h - 1);
            acc = __fadd_rn(acc, __fmul_rn(L.k[j + L.r], tmp[im.f + 3ll * (ys * w + x) + c]));
        }
        img[im.f + 3ll * i + c] = acc;
    }
}

__device__ __forceinline__ float srgb(const float* to_srgb, int n, float lin) {
    const int i = int(__fmul_rn(fminf(fmaxf(lin, 0.0f), 1.0f), float(n)));
    return to_srgb[min(i, n)];
}

// the rest of the look per pixel (ImageLook::apply's last loop), or the bytes as they are
__global__ void k_final(const DevImg* imgs, const DevLook* looks, const DevFrame* frames, const unsigned char* b,
                        const float* img, const float* to_lin, const float* to_srgb, int srgb_n, const float* normal,
                        int noise_n, unsigned char* out) {
    const DevImg im = imgs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= im.ow * im.oh) return;
    const unsigned char* src8 = b + im.b + 3ll * i;
    unsigned char* dst = out + im.out + 3ll * i;
    if (!im.look) {
        dst[0] = src8[0], dst[1] = src8[1], dst[2] = src8[2];
        return;
    }
    const DevLook& L = looks[blockIdx.y];
    const DevFrame F = frames[blockIdx.y];
    const int w = im.ow, h = im.oh, x = i % w, y = i / w;
    const float iw = __fdiv_rn(2.0f, float(w)), ih = __fdiv_rn(2.0f, float(h));
    const float dy = __fsub_rn(__fmul_rn(__fadd_rn(float(y), 0.5f), ih), 1.0f);
    const float dx = __fsub_rn(__fmul_rn(__fadd_rn(float(x), 0.5f), iw), 1.0f);
    const float v = __fsub_rn(1.0f, __fmul_rn(L.vig, __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy))));
    float s[3];
    for (int c = 0; c < 3; ++c) s[c] = L.r ? img[im.f + 3ll * i + c] : to_lin[src8[c]];
    float lin[3];
    for (int c = 0; c < 3; ++c) lin[c] = __fmul_rn(__fmul_rn(s[c], F.g[c]), v);
    if (L.noisy) {
        const unsigned long long r = mix64(F.key0 + 3ull * (unsigned long long)i);
        for (int c = 0; c < 3; ++c) {
            const float sd = __fsqrt_rn(__fadd_rn(__fmul_rn(L.shot, fmaxf(lin[c], 0.0f)), L.read2));
            lin[c] = __fadd_rn(lin[c], __fmul_rn(sd, normal[(r >> (12 * c)) & (unsigned long long)(noise_n - 1)]));
        }
    }
    const float d0 = srgb(to_srgb, srgb_n, lin[0]), d1 = srgb(to_srgb, srgb_n, lin[1]),
                d2 = srgb(to_srgb, srgb_n, lin[2]);
    const float Y = __fadd_rn(__fadd_rn(__fmul_rn(0.299f, d0), __fmul_rn(0.587f, d1)), __fmul_rn(0.114f, d2));
    const float d[3] = {d0, d1, d2};
    for (int c = 0; c < 3; ++c) {
        const float t = fminf(fmaxf(__fadd_rn(Y, __fmul_rn(L.sat, __fsub_rn(d[c], Y))), 0.0f), 1.0f);
        const int k = int(__fadd_rn(__fmul_rn(t, float(ImageLook::kCurve)), 0.5f));
        dst[c] = L.curve[k];
    }
}

}  // namespace

struct GpuImages::Impl {
    std::vector<GpuImage> images;
    std::vector<DevImg> dev;            // host mirror of d_imgs
    std::vector<DevLook> looks;         // host mirror of d_looks
    std::vector<ImageLook> look_src;    // per image: its look (for the per-frame gains, key)
    std::vector<DevFrame> frames;
    std::vector<int> ow, oh;
    std::vector<std::pair<const std::vector<float>*, float*>> maps;  // uploaded maps by address
    DevImg* d_imgs = nullptr;
    DevLook* d_looks = nullptr;
    DevFrame* d_frames = nullptr;
    unsigned char* d_a = nullptr;  // the render-size RGB8, then the halved ones
    float *d_tmp = nullptr, *d_img = nullptr;
    float *d_to_lin = nullptr, *d_to_srgb = nullptr, *d_normal = nullptr;
    int srgb_n = 0, noise_n = 0, max_r = 0, max_o = 0;
    bool imgs_dirty = true, looks_dirty = true;

    void free_buffers() {
        cudaFree(d_imgs), cudaFree(d_looks), cudaFree(d_frames), cudaFree(d_a), cudaFree(d_tmp), cudaFree(d_img);
        d_imgs = nullptr, d_looks = nullptr, d_frames = nullptr, d_a = nullptr, d_tmp = d_img = nullptr;
    }
};

GpuImages::GpuImages() : d_(std::make_unique<Impl>()) {
    const LookTables t = look_tables();
    d_->srgb_n = t.srgb_n, d_->noise_n = t.noise_n;
    check(cudaMalloc(&d_->d_to_lin, 256 * sizeof(float)), "tables");
    check(cudaMalloc(&d_->d_to_srgb, size_t(t.srgb_n + 1) * sizeof(float)), "tables");
    check(cudaMalloc(&d_->d_normal, size_t(t.noise_n) * sizeof(float)), "tables");
    check(cudaMemcpy(d_->d_to_lin, t.to_lin, 256 * sizeof(float), cudaMemcpyHostToDevice), "tables");
    check(cudaMemcpy(d_->d_to_srgb, t.to_srgb, size_t(t.srgb_n + 1) * sizeof(float), cudaMemcpyHostToDevice), "tables");
    check(cudaMemcpy(d_->d_normal, t.normal, size_t(t.noise_n) * sizeof(float), cudaMemcpyHostToDevice), "tables");
}

GpuImages::~GpuImages() {
    d_->free_buffers();
    for (auto& m : d_->maps) cudaFree(m.second);
    cudaFree(d_->d_to_lin), cudaFree(d_->d_to_srgb), cudaFree(d_->d_normal);
}

void GpuImages::set_images(const std::vector<GpuImage>& images) {
    Impl& d = *d_;
    if (images.empty() || images.size() > 65535) throw std::invalid_argument("gpu_look: 1-65535 images");
    d.free_buffers();
    d.images = images;
    const size_t n = images.size();
    d.dev.assign(n, DevImg{});
    d.looks.assign(n, DevLook{});
    d.look_src.assign(n, ImageLook{});
    d.frames.assign(n, DevFrame{});
    d.ow.resize(n), d.oh.resize(n);
    long long a = 0, b = 0, f = 0;
    d.max_r = d.max_o = 0;
    for (size_t i = 0; i < n; ++i) {
        const GpuImage& g = images[i];
        if (g.rw < 2 || g.rh < 2) throw std::invalid_argument("gpu_look: images must be at least 2 x 2");
        DevImg& e = d.dev[i];
        e.map = nullptr, e.tile = g.tile, e.rw = g.rw, e.rh = g.rh, e.half = g.half ? 1 : 0, e.look = 0;
        e.ow = g.half ? g.rw / 2 : g.rw, e.oh = g.half ? g.rh / 2 : g.rh;
        d.ow[i] = e.ow, d.oh[i] = e.oh;
        e.a = a, a += 3ll * g.rw * g.rh;
        e.f = f, f += 3ll * e.ow * e.oh;
        e.out = (long long)g.out;
        d.max_r = std::max(d.max_r, g.rw * g.rh), d.max_o = std::max(d.max_o, e.ow * e.oh);
    }
    b = a;  // halved images: their own bytes after all the render-size ones (one buffer)
    for (size_t i = 0; i < n; ++i) {
        DevImg& e = d.dev[i];
        if (e.half) e.b = b, b += 3ll * e.ow * e.oh;
        else e.b = e.a;
    }
    check(cudaMalloc(&d.d_imgs, n * sizeof(DevImg)), "images");
    check(cudaMalloc(&d.d_looks, n * sizeof(DevLook)), "looks");
    check(cudaMalloc(&d.d_frames, n * sizeof(DevFrame)), "frames");
    check(cudaMalloc(&d.d_a, size_t(b)), "buffers");
    check(cudaMalloc(&d.d_tmp, size_t(f) * sizeof(float)), "buffers");
    check(cudaMalloc(&d.d_img, size_t(f) * sizeof(float)), "buffers");
    d.imgs_dirty = d.looks_dirty = true;
}

void GpuImages::set_lens(int image, const std::vector<float>* map) {
    Impl& d = *d_;
    if (image < 0 || image >= int(d.dev.size())) throw std::out_of_range("gpu_look: no such image");
    DevImg& e = d.dev[size_t(image)];
    float* dm = nullptr;
    if (map) {
        if (map->size() != size_t(e.rw) * size_t(e.rh) * 2) throw std::invalid_argument("gpu_look: the map is not this image's");
        for (auto& m : d.maps)
            if (m.first == map) dm = m.second;
        if (!dm) {
            check(cudaMalloc(&dm, map->size() * sizeof(float)), "lens map");
            check(cudaMemcpy(dm, map->data(), map->size() * sizeof(float), cudaMemcpyHostToDevice), "lens map");
            d.maps.emplace_back(map, dm);
        }
    }
    if (e.map != dm) e.map = dm, d.imgs_dirty = true;
}

void GpuImages::set_look(int image, const ImageLook& look) {
    Impl& d = *d_;
    if (image < 0 || image >= int(d.dev.size())) throw std::out_of_range("gpu_look: no such image");
    const size_t i = size_t(image);
    const ImageLook& old = d.look_src[i];
    const bool same = old.on == look.on && old.blur == look.blur && std::memcmp(old.gain, look.gain, sizeof(look.gain)) == 0 &&
                      old.vignette == look.vignette && old.noise_read == look.noise_read &&
                      old.noise_shot == look.noise_shot && old.gamma == look.gamma && old.lift == look.lift &&
                      old.saturation == look.saturation && old.flicker == look.flicker && old.seed == look.seed;
    if (same && d.dev[i].look == (look.on ? 1 : 0)) return;
    d.look_src[i] = look;
    DevImg& e = d.dev[i];
    e.look = look.on ? 1 : 0;
    d.imgs_dirty = true;
    if (!look.on) return;
    DevLook& L = d.looks[i];
    std::memset(&L, 0, sizeof(L));
    L.r = look.blur_kernel(e.ow, L.k);
    L.vig = 0.5f * look.vignette, L.sat = look.saturation;
    L.shot = look.noise_shot, L.read2 = look.noise_read * look.noise_read;
    L.noisy = (look.noise_read > 0.0f || look.noise_shot > 0.0f) ? 1 : 0;
    look.curve(L.curve);
    d.looks_dirty = true;
}

int GpuImages::out_w(int i) const { return d_->ow.at(size_t(i)); }
int GpuImages::out_h(int i) const { return d_->oh.at(size_t(i)); }

void GpuImages::run(const GpuAtlas& atlas, uint64_t frame, uint8_t* out, cudaStream_t s) {
    Impl& d = *d_;
    const unsigned n = unsigned(d.dev.size());
    if (!n) throw std::logic_error("gpu_look: set_images first");
    if (d.imgs_dirty)
        check(cudaMemcpyAsync(d.d_imgs, d.dev.data(), n * sizeof(DevImg), cudaMemcpyHostToDevice, s), "images"),
            d.imgs_dirty = false;
    if (d.looks_dirty)
        check(cudaMemcpyAsync(d.d_looks, d.looks.data(), n * sizeof(DevLook), cudaMemcpyHostToDevice, s), "looks"),
            d.looks_dirty = false;
    for (unsigned i = 0; i < n; ++i) {  // this frame's gains (flicker) and noise key, as apply makes them
        const ImageLook& l = d.look_src[i];
        if (!d.dev[i].look) continue;
        const uint64_t key0 = l.frame_key(frame);
        const float fl = l.frame_flicker(key0);
        DevFrame& F = d.frames[i];
        F.key0 = key0;
        for (int c = 0; c < 3; ++c) F.g[c] = l.gain[c] * fl;
    }
    check(cudaMemcpyAsync(d.d_frames, d.frames.data(), n * sizeof(DevFrame), cudaMemcpyHostToDevice, s), "frames");
    const int T = 256;
    const long long stride = (long long)atlas.width * 4;
    k_copy<<<dim3(unsigned((d.max_r + T - 1) / T), n), T, 0, s>>>(d.d_imgs, atlas.pixels, stride, atlas.tile_w,
                                                                  atlas.tile_h, atlas.tiles_per_row, d.d_a);
    const dim3 g(unsigned((d.max_o + T - 1) / T), n);
    k_halve<<<g, T, 0, s>>>(d.d_imgs, d.d_a, d.d_a);
    k_lin_across<<<g, T, 0, s>>>(d.d_imgs, d.d_looks, d.d_a, d.d_to_lin, d.d_tmp);
    k_down<<<g, T, 0, s>>>(d.d_imgs, d.d_looks, d.d_tmp, d.d_img);
    k_final<<<g, T, 0, s>>>(d.d_imgs, d.d_looks, d.d_frames, d.d_a, d.d_img, d.d_to_lin, d.d_to_srgb, d.srgb_n,
                            d.d_normal, d.noise_n, out);
    check(cudaGetLastError(), "kernels");
}

}  // namespace pipeline
