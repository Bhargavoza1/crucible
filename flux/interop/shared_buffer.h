#pragma once
// A Vulkan buffer that CUDA reads and writes directly (p15y, patch 2 of the renderer
// interop; the memory part of SharedParticles, any size): device-local memory exported as
// an opaque fd and imported by CUDA. BatchCamera copies its atlas into one (cuda_share),
// so CUDA kernels read the frame without a trip to the host.
//
// No semaphore: whoever uses it waits on each side. BatchCamera::render waits for its
// fence (the copy is done when render returns); the CUDA reader must finish (e.g.
// cudaStreamSynchronize) before the next render overwrites the buffer.
#include <cstddef>

#include <cuda_runtime.h>
#include <vulkan/vulkan.h>

namespace flux {

class Context;

class SharedBuffer {
public:
    // Throws if the device cannot export memory, or CUDA cannot import it (CUDA and Vulkan
    // on different GPUs).
    SharedBuffer(const Context& ctx, VkDeviceSize bytes, VkBufferUsageFlags usage);
    ~SharedBuffer();
    SharedBuffer(const SharedBuffer&) = delete;
    SharedBuffer& operator=(const SharedBuffer&) = delete;

    VkBuffer buffer() const { return buffer_; }
    void* cuda_ptr() const { return cuda_ptr_; }
    VkDeviceSize size() const { return bytes_; }

private:
    const Context& ctx_;
    VkDeviceSize bytes_ = 0, alloc_size_ = 0;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    cudaExternalMemory_t cuda_mem_ = nullptr;
    void* cuda_ptr_ = nullptr;
};

}  // namespace flux
