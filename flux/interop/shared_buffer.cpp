#include "flux/interop/shared_buffer.h"

#include <unistd.h>  // close()

#include <stdexcept>
#include <string>

#include "flux/context.h"
#include "flux/memory.h"
#include "flux/vk_check.h"
#include "forge/util/cuda_check.h"

namespace flux {

namespace {
constexpr VkExternalMemoryHandleTypeFlagBits kMemHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
}  // namespace

SharedBuffer::SharedBuffer(const Context& ctx, VkDeviceSize bytes, VkBufferUsageFlags usage) : ctx_(ctx), bytes_(bytes) {
    if (!ctx.interop_on) throw std::runtime_error("SharedBuffer: Context was made without interop");
    if (bytes == 0) throw std::invalid_argument("SharedBuffer: size must be > 0");
    // as SharedParticles::create_buffer: can this buffer be exported as an opaque fd?
    VkPhysicalDeviceExternalBufferInfo q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
    q.usage = usage;
    q.handleType = kMemHandle;
    VkExternalBufferProperties qp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(ctx_.physical, &q, &qp);
    if (!(qp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
        throw std::runtime_error("SharedBuffer: this Vulkan device cannot export buffer memory as an fd");

    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = kMemHandle;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &ext;
    bi.size = bytes;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx_.device, &bi, nullptr, &buffer_));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx_.device, buffer_, &req);
    alloc_size_ = req.size;
    // dedicated allocation, as NVIDIA recommends for CUDA sharing (CUDA told so too)
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.buffer = buffer_;
    VkExportMemoryAllocateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    export_info.pNext = &dedicated;
    export_info.handleTypes = kMemHandle;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &export_info;
    ai.allocationSize = alloc_size_;
    ai.memoryTypeIndex = find_memory_type(ctx_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(ctx_.device, &ai, nullptr, &memory_));
    VK_CHECK(vkBindBufferMemory(ctx_.device, buffer_, memory_, 0));

    VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gi.memory = memory_;
    gi.handleType = kMemHandle;
    int fd = -1;
    VK_CHECK(ctx_.vkGetMemoryFdKHR(ctx_.device, &gi, &fd));
    cudaExternalMemoryHandleDesc md{};
    md.type = cudaExternalMemoryHandleTypeOpaqueFd;
    md.handle.fd = fd;
    md.size = alloc_size_;
    md.flags = cudaExternalMemoryDedicated;
    const cudaError_t err = cudaImportExternalMemory(&cuda_mem_, &md);
    if (err != cudaSuccess) {
        close(fd);  // on success CUDA owns the fd
        cudaGetLastError();
        throw std::runtime_error(std::string("SharedBuffer: CUDA cannot import Vulkan memory (") +
                                 cudaGetErrorString(err) + "). Are CUDA and Vulkan on the same GPU?");
    }
    cudaExternalMemoryBufferDesc bd{};
    bd.offset = 0;
    bd.size = bytes;
    CUDA_CHECK(cudaExternalMemoryGetMappedBuffer(&cuda_ptr_, cuda_mem_, &bd));
}

SharedBuffer::~SharedBuffer() {
    cudaDeviceSynchronize();
    vkDeviceWaitIdle(ctx_.device);
    if (cuda_ptr_) cudaFree(cuda_ptr_);
    if (cuda_mem_) cudaDestroyExternalMemory(cuda_mem_);
    if (buffer_) vkDestroyBuffer(ctx_.device, buffer_, nullptr);
    if (memory_) vkFreeMemory(ctx_.device, memory_, nullptr);
}

}  // namespace flux
