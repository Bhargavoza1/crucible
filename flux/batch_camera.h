#pragma once
// Offscreen camera images for many envs at once (Phase 9c, doc 4.3).
//
// Every env has num_cams cameras. All their images are drawn into ONE offscreen
// color image (the atlas), one tile of width x height pixels per (env, camera):
// tile t = env * num_cams + cam, at column t % tiles_per_row, row t / tiles_per_row.
// Each tile shows that env alone: the static quads (floor, same for all envs),
// the env's own opaque quads (a cube: quads_per_env of them) and its points
// (robot skeleton spheres: points_per_env of them), seen from that camera.
// Drawn with the viewer's pipelines (sphere sprites, flat quads), so a tile looks
// like the sandbox at low resolution.
//
// Host path: the points and quads are copied from the host each frame, and
// render() waits for the GPU and copies the atlas back to the host (pixels(), in
// HOST_CACHED memory: the CPU reads it at normal speed; write-combined memory, the
// usual upload kind, made reading 33 MB per frame take seconds on an NVIDIA GPU).
// No window: works on any Vulkan device (also CPU drivers such as lavapipe).
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flux/camera.h"
#include "flux/lens.h"
#include "flux/lighting.h"
#include "flux/memory.h"
#include "flux/pipeline/quad_pipeline.h"
#include "flux/robot_mesh.h"

namespace flux {

class Context;
class ParticlePipeline;
class MeshDrawer;
class SharedBuffer;

// The 6 faces of a box (center c, unit axes ax ay az, half sizes h) as opaque quads,
// shaded by face (top brightest; shaded = false: all the colour as given, for lit quads,
// p15q), into out[0..5].
inline void box_quads(Vec3 c, Vec3 ax, Vec3 ay, Vec3 az, Vec3 h, const float rgb[3], Quad* out, bool shaded = true) {
    const Vec3 axes[3] = {ax, ay, az};
    const float hs[3] = {h.x, h.y, h.z};
    int k = 0;
    for (int a = 0; a < 3; ++a)
        for (int s = -1; s <= 1; s += 2) {
            const Vec3 n = axes[a] * (hs[a] * float(s));
            const Vec3 u = axes[(a + 1) % 3] * hs[(a + 1) % 3], v = axes[(a + 2) % 3] * hs[(a + 2) % 3];
            const float shade = !shaded || a == 2 ? 1.0f : (a == 0 ? 0.85f : 0.7f);
            out[k++] = Quad{{c.x + n.x, c.y + n.y, c.z + n.z}, {u.x, u.y, u.z}, {v.x, v.y, v.z},
                            {rgb[0] * shade, rgb[1] * shade, rgb[2] * shade, 1.0f}, 0.0f};
        }
}

struct CameraView {
    Vec3 eye{0, 0, 1}, target{0, 0, 0}, up{0, 0, 1};
    float fovy = 0.8f;  // rad, vertical
};

struct BatchCameraOptions {
    int num_envs = 1, num_cams = 1;
    int width = 64, height = 64;  // pixels per image
    // p15p: each camera its own image size (num_cams values each; empty: width x height for
    // all). Each tile of the atlas is then the largest of them; camera c's image is its
    // top-left width(c) x height(c).
    std::vector<int> cam_width, cam_height;
    int points_per_env = 0, quads_per_env = 0;
    float color_height = 1.0f;    // sphere color: blue at z = 0, orange at this height (m)
    float z_near = 0.02f, z_far = 10.0f;
    float clear_color[3] = {0.55f, 0.62f, 0.70f};  // background (sky)
    bool validation = false;
    std::string shader_dir;
    // p15q: each env its own lighting (set_lighting) and, with shadows, its own shadow map:
    // a shadow_tile x shadow_tile tile of one atlas, drawn from the env's sun, covering the box
    // shadow_center +- shadow_half (outside it: lit). The robot mesh casts the shadows;
    // the mesh and (lit_quads) the env's quads receive them.
    bool shadows = false;
    int shadow_tile = 256;
    Vec3 shadow_center{0.0f, 0.0f, 0.0f}, shadow_half{1.0f, 1.0f, 1.0f};
    // p15q: the env's quads lit by its lighting (quad_lit.frag), not flat colours
    bool lit_quads = false;
    // p15y: render() also copies the atlas into GPU memory CUDA reads directly
    // (cuda_pixels(); flux/interop/shared_buffer.h). Needs flux built with
    // FLUX_HAS_INTEROP (CUDA on Linux), CUDA and Vulkan on the same GPU.
    bool cuda_share = false;
};

class BatchCamera {
public:
    explicit BatchCamera(const BatchCameraOptions& opt);
    ~BatchCamera();
    BatchCamera(const BatchCamera&) = delete;
    BatchCamera& operator=(const BatchCamera&) = delete;

    // Quads drawn in every tile before everything else (the floor). Call at setup.
    void set_static_quads(const std::vector<Quad>& quads);
    // Robot mesh drawn in every tile (Phase 10). Call at setup. lod 1 = the small one.
    void set_robot_mesh(const RobotMesh& mesh, int lod = 1);

    // p15q: env's lighting (the sun, sky, ground, exposure; its shadow map follows its sun).
    // Default: LightingSettings{} for every env.
    void set_lighting(int env, const LightingSettings& s);
    const LightingSettings& lighting(int env) const { return env_light_[size_t(env)]; }

    // Draws all tiles and copies the atlas to the host. Waits for the GPU.
    //   px, py, pz, radius: num_envs * points_per_env values, env after env
    //   quads: num_envs * quads_per_env opaque quads, env after env (may be null if 0)
    //   views: num_envs * num_cams cameras, env after env
    //   mesh_poses: after set_robot_mesh, num_envs * links * 12 floats (world link
    //   poses, 3 rows of R | t); null = no mesh this frame
    //   mesh_tints (p15q): null, or num_envs * links * 4 floats: per link rgb gains and a
    //   lift (linear light: base * gain + lift)
    void render(const float* px, const float* py, const float* pz, const float* radius, const Quad* quads,
                const CameraView* views, const float* mesh_poses = nullptr, const float* mesh_tints = nullptr);

    // The atlas after render(): RGBA8, atlas_width() * atlas_height() * 4 bytes, row 0 = top.
    // (With set_host_copy(false): not updated.)
    const uint8_t* pixels() const;
    // p15y, cuda_share: the same atlas in device memory (null without cuda_share). Done when
    // render() returns; finish reading it (e.g. cudaStreamSynchronize) before the next render.
    const uint8_t* cuda_pixels() const;
    // p15y, cuda_share: whether render() still copies the atlas to the host too (default
    // true: pixels() and copy_rgb work; false: only cuda_pixels(), no PCIe transfer). A
    // render option (const: the apps reach the camera through CameraRig::camera()).
    void set_host_copy(bool on) const { host_copy_ = on; }
    bool host_copy() const { return host_copy_ || !shared_; }
    // p15y: image (env, cam)'s lens map (null: no lens), for the GPU path (gpu_look.h)
    const std::vector<float>* image_lens_map(int env, int cam) const {
        const size_t t = size_t(env * opt_.num_cams + cam);
        return lens_map_.empty() || !lens_map_[t] ? nullptr : lens_map_[t].get();
    }
    int tiles_per_row() const { return tiles_per_row_; }
    int tile_width() const { return opt_.width; }
    int tile_height() const { return opt_.height; }
    int atlas_width() const { return tiles_per_row_ * opt_.width; }
    int atlas_height() const { return tile_rows_ * opt_.height; }
    // camera cam's image size (p15p: options' cam_width / cam_height, else width x height)
    int width(int cam) const { return cam_w_[size_t(cam)]; }
    int height(int cam) const { return cam_h_[size_t(cam)]; }
    // One image as RGB8 (width(cam) * height(cam) * 3 bytes, row 0 = top) into out. Through its lens
    // when it has one (set_lens: each pixel bilinear from the pinhole render).
    void copy_rgb(int env, int cam, uint8_t* out) const;
    // A real lens for image (env, cam) (p15o, flux/lens.h; in this image's pixels): its view
    // must then be rendered with field of view render_fovy (lens_render_fovy: a pinhole
    // render that covers the lens image), and copy_rgb bends it through the lens. A lens
    // with fx = 0 removes it.
    void set_lens(int env, int cam, const Lens& lens, float render_fovy);
    // p15q: with its map made already (lens_map(lens, width(cam), height(cam), render_fovy)),
    // shared with other images that use the same lens (a few lenses for many envs)
    void set_lens(int env, int cam, const Lens& lens, float render_fovy, std::shared_ptr<const std::vector<float>> map);
    const Lens& lens(int env, int cam) const { return lens_[size_t(env * opt_.num_cams + cam)]; }
    // Where a world point lands in image (env, cam) through its lens (the view as rendered;
    // without a lens: project()). Returns false if it is behind the camera.
    bool project_lens(int env, int cam, const CameraView& view, Vec3 p, float& x, float& y) const;
    // Where a world point lands in the image of (env, cam): pixel x, y (x right, y
    // down, pixel centers at +0.5). Returns false if it is behind the camera. Without cam:
    // camera 0's size.
    bool project(const CameraView& view, Vec3 p, float& x, float& y) const { return project(0, view, p, x, y); }
    bool project(int cam, const CameraView& view, Vec3 p, float& x, float& y) const;

    const BatchCameraOptions& options() const { return opt_; }
    const char* device_name() const { return device_name_.c_str(); }

private:
    void create_targets();
    void create_render_pass();
    Mat4 view_proj(const CameraView& v, int cam) const;

    BatchCameraOptions opt_;
    std::vector<int> cam_w_, cam_h_;  // per camera
    int tiles_ = 0, tiles_per_row_ = 0, tile_rows_ = 0;
    std::unique_ptr<Context> ctx_;
    std::string device_name_;
    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
    Image color_, depth_;
    VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
    std::unique_ptr<ParticlePipeline> points_pipeline_;
    std::unique_ptr<QuadPipeline> floor_pipeline_, solid_pipeline_, lit_pipeline_;
    // the meshes' (and lit quads') lighting: one slot per env, sRGB encoded; with shadows a
    // shadow atlas, one tile per env (p15q)
    std::unique_ptr<Lighting> lighting_;
    std::vector<LightingSettings> env_light_;
    std::vector<Mat4> light_vp_;  // per env: its sun's view of the shadow box
    int shadow_per_row_ = 1, shadow_rows_ = 1;
    void shadow_tile_uv(int env, float out[4]) const;
    std::unique_ptr<MeshDrawer> mesh_;
    HostBuffer point_buf_, quad_buf_, static_buf_, readback_;
    std::unique_ptr<SharedBuffer> shared_;  // p15y, cuda_share
    mutable bool host_copy_ = true;
    uint32_t static_count_ = 0;
    std::vector<Lens> lens_;                // per image (env * num_cams + cam)
    // per image: lens_map (null: no lens); shared by images with the same lens (p15q)
    std::vector<std::shared_ptr<const std::vector<float>>> lens_map_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
};

}  // namespace flux
