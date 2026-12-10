#include "flux/batch_camera.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "flux/context.h"
#ifdef FLUX_HAS_INTEROP
#include "flux/interop/shared_buffer.h"
#endif
#include "flux/lens_remap.h"
#include "flux/lighting.h"
#include "flux/pipeline/mesh_pipeline.h"
#include "flux/pipeline/particle_pipeline.h"
#include "flux/vk_check.h"

namespace flux {

#ifndef FLUX_HAS_INTEROP
// without CUDA sharing: never made (cuda_share throws), only for unique_ptr's destructor
class SharedBuffer {
public:
    VkBuffer buffer() const { return VK_NULL_HANDLE; }
    void* cuda_ptr() const { return nullptr; }
};
#endif

BatchCamera::BatchCamera(const BatchCameraOptions& opt) : opt_(opt) {
    if (opt.num_envs <= 0 || opt.num_cams <= 0 || (opt.cam_width.empty() && (opt.width <= 0 || opt.height <= 0)))
        throw std::invalid_argument("BatchCamera: envs, cameras, width and height must be > 0");
    if (opt.points_per_env < 0 || opt.quads_per_env < 0) throw std::invalid_argument("BatchCamera: negative counts");
    if (opt.cam_width.empty() != opt.cam_height.empty() ||
        (!opt.cam_width.empty() && (int(opt.cam_width.size()) != opt.num_cams || int(opt.cam_height.size()) != opt.num_cams)))
        throw std::invalid_argument("BatchCamera: cam_width and cam_height: one size per camera, both or neither");
    cam_w_ = opt.cam_width.empty() ? std::vector<int>(size_t(opt.num_cams), opt.width) : opt.cam_width;
    cam_h_ = opt.cam_height.empty() ? std::vector<int>(size_t(opt.num_cams), opt.height) : opt.cam_height;
    for (int c = 0; c < opt.num_cams; ++c)
        if (cam_w_[size_t(c)] <= 0 || cam_h_[size_t(c)] <= 0) throw std::invalid_argument("BatchCamera: image sizes must be > 0");
    opt_.width = *std::max_element(cam_w_.begin(), cam_w_.end());  // a tile: the largest image
    opt_.height = *std::max_element(cam_h_.begin(), cam_h_.end());
    ContextOptions co;
    co.validation = opt.validation;
#ifdef FLUX_HAS_INTEROP
    co.interop = opt.cuda_share;  // p15y: loads the fd export functions
    if (opt.cuda_share) {         // and the GPU CUDA uses (its current device)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
            throw std::runtime_error("BatchCamera: cuda_share: no CUDA device");
        DeviceUuid u;
        std::memcpy(u.data(), prop.uuid.bytes, u.size());
        co.required_uuid = u;
    }
#else
    if (opt.cuda_share) throw std::runtime_error("BatchCamera: cuda_share needs flux built with CUDA interop");
#endif
    ctx_ = std::make_unique<Context>(co);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx_->physical, &props);
    device_name_ = props.deviceName;

    // Tile layout: about square, within the device's largest image size.
    const int max_dim = static_cast<int>(props.limits.maxImageDimension2D);
    tiles_ = opt.num_envs * opt.num_cams;
    tiles_per_row_ = std::max(1, int(std::ceil(std::sqrt(double(tiles_)))));
    tiles_per_row_ = std::min(tiles_per_row_, std::max(1, max_dim / opt_.width));
    tile_rows_ = (tiles_ + tiles_per_row_ - 1) / tiles_per_row_;
    if (tile_rows_ * opt_.height > max_dim || tiles_per_row_ * opt_.width > max_dim)
        throw std::runtime_error("BatchCamera: too many images for one atlas (" + std::to_string(tiles_) + " of " +
                                 std::to_string(opt_.width) + "x" + std::to_string(opt_.height) + ")");

    depth_format_ = pick_depth_format(*ctx_);
    create_render_pass();
    create_targets();
    points_pipeline_ = std::make_unique<ParticlePipeline>(ctx_->device, render_pass_, opt.shader_dir);
    floor_pipeline_ = std::make_unique<QuadPipeline>(ctx_->device, render_pass_, opt.shader_dir, false);
    solid_pipeline_ = std::make_unique<QuadPipeline>(ctx_->device, render_pass_, opt.shader_dir, true);

    // lighting (p15q: per env, and its shadow tile)
    uint32_t sw = 0, sh = 0;
    if (opt.shadows) {
        if (opt.shadow_tile < 16) throw std::invalid_argument("BatchCamera: shadow_tile must be >= 16");
        shadow_per_row_ = std::max(1, int(std::ceil(std::sqrt(double(opt.num_envs)))));
        shadow_rows_ = (opt.num_envs + shadow_per_row_ - 1) / shadow_per_row_;
        sw = uint32_t(shadow_per_row_ * opt.shadow_tile), sh = uint32_t(shadow_rows_ * opt.shadow_tile);
        if (int(sw) > max_dim || int(sh) > max_dim)
            throw std::runtime_error("BatchCamera: the shadow atlas is too big (smaller shadow_tile)");
    }
    lighting_ = std::make_unique<Lighting>(*ctx_, opt.num_envs, sw, sh, true);  // the atlas is UNORM: encode sRGB in the shader
    env_light_.assign(size_t(opt.num_envs), LightingSettings{});
    light_vp_.resize(size_t(opt.num_envs));
    for (int e = 0; e < opt.num_envs; ++e) set_lighting(e, env_light_[size_t(e)]);
    if (opt.lit_quads)
        lit_pipeline_ = std::make_unique<QuadPipeline>(ctx_->device, render_pass_, opt.shader_dir, true,
                                                       VK_SAMPLE_COUNT_1_BIT, lighting_->set_layout());

    // Point buffer: 5 regions (px, py, pz, radius, env_id) like the viewer. env_id stays 0:
    // the env grid offset is off (spacing 0), every tile shows its env at its true place.
    const size_t npts = std::max<size_t>(1, size_t(opt.num_envs) * opt.points_per_env);
    point_buf_ = create_host_buffer(*ctx_, npts * 4 * ParticlePipeline::kNumBindings, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    std::memset(point_buf_.mapped, 0, npts * 4 * ParticlePipeline::kNumBindings);
    const size_t nq = std::max<size_t>(1, size_t(opt.num_envs) * opt.quads_per_env);
    quad_buf_ = create_host_buffer(*ctx_, nq * sizeof(Quad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    readback_ = create_host_buffer(*ctx_, VkDeviceSize(atlas_width()) * atlas_height() * 4,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);  // cached: the CPU reads it
#ifdef FLUX_HAS_INTEROP
    if (opt.cuda_share)  // p15y: the atlas for CUDA, in device memory
        shared_ = std::make_unique<SharedBuffer>(*ctx_, VkDeviceSize(atlas_width()) * atlas_height() * 4,
                                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT);
#endif

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = ctx_->queue_family;
    VK_CHECK(vkCreateCommandPool(ctx_->device, &pci, nullptr, &pool_));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(ctx_->device, &ai, &cmd_));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx_->device, &fi, nullptr, &fence_));
}

BatchCamera::~BatchCamera() {
    if (!ctx_) return;
    VkDevice d = ctx_->device;
    vkDeviceWaitIdle(d);
    shared_.reset();  // p15y: before the Context goes
    vkDestroyFence(d, fence_, nullptr);
    vkDestroyCommandPool(d, pool_, nullptr);
    destroy(*ctx_, point_buf_);
    destroy(*ctx_, quad_buf_);
    destroy(*ctx_, static_buf_);
    destroy(*ctx_, readback_);
    mesh_.reset();
    lighting_.reset();
    points_pipeline_.reset();
    floor_pipeline_.reset();
    solid_pipeline_.reset();
    lit_pipeline_.reset();
    vkDestroyFramebuffer(d, framebuffer_, nullptr);
    destroy(*ctx_, color_);
    destroy(*ctx_, depth_);
    vkDestroyRenderPass(d, render_pass_, nullptr);
    ctx_.reset();
}

void BatchCamera::create_render_pass() {
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;  // copied to the host after the pass
    att[1].format = depth_format_;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    sub.pDepthStencilAttachment = &depth_ref;
    VkSubpassDependency dep[2]{};
    // the previous frame's copy (transfer read) and depth writes before this frame writes
    dep[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dep[0].dstSubpass = 0;
    dep[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dep[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    // color writes done before the copy reads the image
    dep[1].srcSubpass = 0;
    dep[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dep[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = 2;
    ci.pAttachments = att;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = 2;
    ci.pDependencies = dep;
    VK_CHECK(vkCreateRenderPass(ctx_->device, &ci, nullptr, &render_pass_));
}

void BatchCamera::create_targets() {
    const uint32_t w = static_cast<uint32_t>(atlas_width()), h = static_cast<uint32_t>(atlas_height());
    color_ = create_image(*ctx_, w, h, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    depth_ = create_image(*ctx_, w, h, depth_format_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkImageView views[2] = {color_.view, depth_.view};
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    ci.renderPass = render_pass_;
    ci.attachmentCount = 2;
    ci.pAttachments = views;
    ci.width = w;
    ci.height = h;
    ci.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx_->device, &ci, nullptr, &framebuffer_));
}

void BatchCamera::set_robot_mesh(const RobotMesh& mesh, int lod) {
    if (!mesh_)
        mesh_ = std::make_unique<MeshDrawer>(*ctx_, render_pass_, opt_.shader_dir, 1, lighting_->set_layout(),
                                             VK_SAMPLE_COUNT_1_BIT,
                                             opt_.shadows ? lighting_->shadow_pass() : VK_NULL_HANDLE);
    mesh_->set_mesh(mesh, lod);
}

void BatchCamera::set_lighting(int env, const LightingSettings& s) {
    if (env < 0 || env >= opt_.num_envs) throw std::out_of_range("BatchCamera::set_lighting: no such env");
    env_light_[size_t(env)] = s;
    light_vp_[size_t(env)] = Lighting::sun_view_proj(s.sun_dir, opt_.shadow_center, opt_.shadow_half);
}

void BatchCamera::shadow_tile_uv(int env, float out[4]) const {
    if (!opt_.shadows) {
        out[0] = out[1] = 0.0f, out[2] = out[3] = 1.0f;
        return;
    }
    const float W = float(shadow_per_row_), H = float(shadow_rows_);
    const int tx = env % shadow_per_row_, ty = env / shadow_per_row_;
    out[0] = float(tx) / W, out[1] = float(ty) / H, out[2] = float(tx + 1) / W, out[3] = float(ty + 1) / H;
}

void BatchCamera::set_static_quads(const std::vector<Quad>& quads) {
    vkDeviceWaitIdle(ctx_->device);
    destroy(*ctx_, static_buf_);
    static_count_ = static_cast<uint32_t>(quads.size());
    if (quads.empty()) return;
    static_buf_ = create_host_buffer(*ctx_, quads.size() * sizeof(Quad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    std::copy(quads.begin(), quads.end(), static_cast<Quad*>(static_buf_.mapped));
}

Mat4 BatchCamera::view_proj(const CameraView& v, int cam) const {
    return perspective(v.fovy, float(width(cam)) / float(height(cam)), opt_.z_near, opt_.z_far) *
           look_at(v.eye, v.target, v.up);
}

bool BatchCamera::project(int cam, const CameraView& view, Vec3 p, float& x, float& y) const {
    const Mat4 m = view_proj(view, cam);
    const float in[4] = {p.x, p.y, p.z, 1.0f};
    float c[4] = {0, 0, 0, 0};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) c[r] += m.at(r, k) * in[k];
    if (c[3] <= 0.0f) return false;
    x = (0.5f * c[0] / c[3] + 0.5f) * float(width(cam));
    y = (0.5f * c[1] / c[3] + 0.5f) * float(height(cam));  // Vulkan clip y points down
    return true;
}

void BatchCamera::render(const float* px, const float* py, const float* pz, const float* radius, const Quad* quads,
                         const CameraView* views, const float* mesh_poses, const float* mesh_tints) {
    const int E = opt_.num_envs, P = opt_.points_per_env, Q = opt_.quads_per_env;
    const bool draw_mesh = mesh_ && mesh_->has_mesh() && mesh_poses;
    if (draw_mesh) mesh_->set_poses(0, mesh_poses, E, mesh_tints);  // render() waits for the GPU: one slot is enough
    for (int e = 0; e < E; ++e) {  // each env's lighting (p15q); eye: its first camera (lit quads' highlights)
        float tile[4];
        shadow_tile_uv(e, tile);
        lighting_->update(e, light_vp_[size_t(e)], views[size_t(e) * opt_.num_cams].eye, opt_.shadows,
                          env_light_[size_t(e)], tile);
    }
    const size_t npts = size_t(E) * P, region = std::max<size_t>(1, npts) * 4;
    char* base = static_cast<char*>(point_buf_.mapped);
    if (npts) {
        std::memcpy(base + 0 * region, px, npts * 4);
        std::memcpy(base + 1 * region, py, npts * 4);
        std::memcpy(base + 2 * region, pz, npts * 4);
        std::memcpy(base + 3 * region, radius, npts * 4);
    }
    if (Q > 0) std::memcpy(quad_buf_.mapped, quads, size_t(E) * Q * sizeof(Quad));

    VK_CHECK(vkResetCommandBuffer(cmd_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
    if (opt_.shadows && draw_mesh) {  // p15q: each env's shadow map, from its sun, into its tile
        lighting_->begin_shadow(cmd_);
        const int T = opt_.shadow_tile;
        for (int e = 0; e < E; ++e) {
            const int tx = (e % shadow_per_row_) * T, ty = (e / shadow_per_row_) * T;
            const VkViewport vp{float(tx), float(ty), float(T), float(T), 0.0f, 1.0f};
            const VkRect2D sc{{tx, ty}, {uint32_t(T), uint32_t(T)}};
            vkCmdSetViewport(cmd_, 0, 1, &vp);
            vkCmdSetScissor(cmd_, 0, 1, &sc);
            mesh_->draw_shadow(cmd_, 0, light_vp_[size_t(e)], false, 0.0f, 1, 1, e, 1);
        }
        lighting_->end_shadow(cmd_);
    }
    VkClearValue clear[2]{};
    clear[0].color = {{opt_.clear_color[0], opt_.clear_color[1], opt_.clear_color[2], 1.0f}};
    clear[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rp.renderPass = render_pass_;
    rp.framebuffer = framebuffer_;
    rp.renderArea = {{0, 0}, {uint32_t(atlas_width()), uint32_t(atlas_height())}};
    rp.clearValueCount = 2;
    rp.pClearValues = clear;
    vkCmdBeginRenderPass(cmd_, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkBuffer pbufs[ParticlePipeline::kNumBindings];
    VkDeviceSize poffs[ParticlePipeline::kNumBindings];
    for (uint32_t i = 0; i < ParticlePipeline::kNumBindings; ++i) {
        pbufs[i] = point_buf_.buffer;
        poffs[i] = VkDeviceSize(i) * region;
    }
    const Vec3 up_world{0, 0, 1};
    for (int t = 0; t < tiles_; ++t) {
        const int e = t / opt_.num_cams;
        const CameraView& cv = views[t];
        const int cam = t % opt_.num_cams, cw = width(cam), ch = height(cam);
        const int tx = (t % tiles_per_row_) * opt_.width, ty = (t / tiles_per_row_) * opt_.height;
        const VkViewport vp{float(tx), float(ty), float(cw), float(ch), 0.0f, 1.0f};
        const VkRect2D sc{{tx, ty}, {uint32_t(cw), uint32_t(ch)}};
        vkCmdSetViewport(cmd_, 0, 1, &vp);
        vkCmdSetScissor(cmd_, 0, 1, &sc);
        const Mat4 m = view_proj(cv, cam);
        VkDeviceSize zero = 0;
        if (static_count_ > 0) {
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, floor_pipeline_->pipeline);
            vkCmdPushConstants(cmd_, floor_pipeline_->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), &m);
            vkCmdBindVertexBuffers(cmd_, 0, 1, &static_buf_.buffer, &zero);
            vkCmdDraw(cmd_, 6, static_count_, 0, 0);
        }
        if (Q > 0) {
            const QuadPipeline& qp = lit_pipeline_ ? *lit_pipeline_ : *solid_pipeline_;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, qp.pipeline);
            if (lit_pipeline_) {
                const VkDescriptorSet ls = lighting_->set(e);
                vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, qp.layout, 0, 1, &ls, 0, nullptr);
            }
            vkCmdPushConstants(cmd_, qp.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), &m);
            vkCmdBindVertexBuffers(cmd_, 0, 1, &quad_buf_.buffer, &zero);
            vkCmdDraw(cmd_, 6, uint32_t(Q), 0, uint32_t(e * Q));
        }
        if (draw_mesh) mesh_->draw(cmd_, 0, m, cv.eye, false, 0.0f, 1, 1, e, 1, lighting_->set(e));
        if (P > 0) {
            ParticlePushConstants pc{};
            pc.view_proj = m;
            const Vec3 fwd = forge::normalize(cv.target - cv.eye);
            Vec3 right = forge::cross(fwd, cv.up);
            if (forge::length(right) < 1e-6f) right = forge::cross(fwd, up_world);
            right = forge::normalize(right);
            const Vec3 cup = forge::cross(right, fwd);
            const float r4[4] = {right.x, right.y, right.z, 0.0f}, u4[4] = {cup.x, cup.y, cup.z, 0.0f};
            const float g4[4] = {0.0f, 1.0f, 1.0f, std::max(opt_.color_height, 1e-3f)};  // no env grid offset
            std::memcpy(pc.cam_right, r4, sizeof(r4));
            std::memcpy(pc.cam_up, u4, sizeof(u4));
            std::memcpy(pc.grid, g4, sizeof(g4));
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, points_pipeline_->pipeline);
            vkCmdPushConstants(cmd_, points_pipeline_->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdBindVertexBuffers(cmd_, 0, ParticlePipeline::kNumBindings, pbufs, poffs);
            vkCmdDraw(cmd_, 6, uint32_t(P), 0, uint32_t(e * P));
        }
    }
    vkCmdEndRenderPass(cmd_);

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {uint32_t(atlas_width()), uint32_t(atlas_height()), 1};
    if (host_copy_ || !shared_)
        vkCmdCopyImageToBuffer(cmd_, color_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_.buffer, 1, &copy);
    if (shared_)  // p15y: the same bytes for CUDA (done when the fence below signals)
        vkCmdCopyImageToBuffer(cmd_, color_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shared_->buffer(), 1, &copy);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd_));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    VK_CHECK(vkResetFences(ctx_->device, 1, &fence_));
    VK_CHECK(vkQueueSubmit(ctx_->queue, 1, &si, fence_));
    VK_CHECK(vkWaitForFences(ctx_->device, 1, &fence_, VK_TRUE, UINT64_MAX));
    invalidate(*ctx_, readback_);
}

const uint8_t* BatchCamera::pixels() const { return static_cast<const uint8_t*>(readback_.mapped); }

const uint8_t* BatchCamera::cuda_pixels() const {
    return shared_ ? static_cast<const uint8_t*>(shared_->cuda_ptr()) : nullptr;
}

void BatchCamera::set_lens(int env, int cam, const Lens& lens, float render_fovy) {
    set_lens(env, cam, lens, render_fovy,
             lens.on() && width(cam) >= 2 && height(cam) >= 2
                 ? std::make_shared<const std::vector<float>>(lens_map(lens, width(cam), height(cam), render_fovy))
                 : nullptr);
}

void BatchCamera::set_lens(int env, int cam, const Lens& lens, float render_fovy,
                           std::shared_ptr<const std::vector<float>> map) {
    (void)render_fovy;  // the map was made for it (the caller renders the view with it)
    if (env < 0 || env >= opt_.num_envs || cam < 0 || cam >= opt_.num_cams)
        throw std::out_of_range("BatchCamera::set_lens: no such image");
    if (lens.on() && (width(cam) < 2 || height(cam) < 2)) throw std::invalid_argument("BatchCamera::set_lens: image too small");
    const size_t t = size_t(env * opt_.num_cams + cam);
    if (lens_.empty()) lens_.resize(size_t(tiles_)), lens_map_.resize(size_t(tiles_));
    lens_[t] = lens;
    if (lens.on() && (!map || map->size() != size_t(width(cam)) * size_t(height(cam)) * 2))
        throw std::invalid_argument("BatchCamera::set_lens: the map is not this image's");
    lens_map_[t] = lens.on() ? std::move(map) : nullptr;
}

bool BatchCamera::project_lens(int env, int cam, const CameraView& v, Vec3 p, float& x, float& y) const {
    const size_t t = size_t(env * opt_.num_cams + cam);
    if (lens_.empty() || !lens_[t].on()) return project(cam, v, p, x, y);
    const Vec3 f = forge::normalize(v.target - v.eye);
    const Vec3 r = forge::normalize(forge::cross(f, v.up));  // image right
    const Vec3 d = forge::cross(r, f);                         // image up
    const Vec3 q = p - v.eye;
    const float z = forge::dot(q, f);
    if (z <= 0.0f) return false;
    float xd, yd;
    lens_distort(lens_[t], forge::dot(q, r) / z, -forge::dot(q, d) / z, xd, yd);
    x = lens_[t].cx + lens_[t].fx * xd, y = lens_[t].cy + lens_[t].fy * yd;
    return true;
}

void BatchCamera::copy_rgb(int env, int cam, uint8_t* out) const {
    if (env < 0 || env >= opt_.num_envs || cam < 0 || cam >= opt_.num_cams)
        throw std::out_of_range("BatchCamera::copy_rgb: no such image");
    const int t = env * opt_.num_cams + cam;
    const int tx = (t % tiles_per_row_) * opt_.width, ty = (t / tiles_per_row_) * opt_.height;
    const uint8_t* src = pixels();
    const size_t stride = size_t(atlas_width()) * 4;
    if (!lens_map_.empty() && lens_map_[size_t(t)]) {  // through the lens: bilinear from the render
        lens_remap_rgba(src, stride, tx, ty, width(cam), height(cam), lens_map_[size_t(t)]->data(), out);
        return;
    }
    const int W = width(cam), H = height(cam);
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = src + size_t(ty + y) * stride + size_t(tx) * 4;
        for (int x = 0; x < W; ++x) {
            uint8_t* o = out + (size_t(y) * W + x) * 3;
            o[0] = row[4 * x], o[1] = row[4 * x + 1], o[2] = row[4 * x + 2];
        }
    }
}

}  // namespace flux
