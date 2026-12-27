// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include "common/logging.h"
#include "common/settings.h"
#include "common/oot_longshot.h"
#include "common/steady_clock.h"
#include "common/thread.h"
#include "core/frontend/emu_window.h"
#include "video_core/host_shaders/blit_color_float_frag_spv.h"
#include "video_core/host_shaders/full_screen_triangle_vert_spv.h"
#include "video_core/overlay_surface.h"
#ifdef HAS_LSFG
#include "video_core/renderer_vulkan/present/lsfg_common.h"
#endif
#include "video_core/renderer_vulkan/vk_lsfg_arm64_oot.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#if SNAPRYU_DIAGNOSTICS
#include "video_core/renderer_vulkan/vk_queue_lock_trace.h"
#endif
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef SNAPRYU_NVN_HOST
#include "nvnh_memory_guard.h"
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace Vulkan {


namespace {

constexpr size_t MAX_FRAMES_IN_FLIGHT = 7;

bool BakDiagEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("DM_VK_BAK_DIAG");
        return e && std::atoi(e) != 0;
    }();
    return on;
}

// bak122 (12-07, log only, DM_VK_BAK_DIAG=1): where the present thread's time goes, one line every 10 s ("pm122"). DK with LSFG on showed
// game frames of 70-100 ms about once a second while the GPU had room; the present chain per real frame is: copy + vkQueuePresentKHR of the
// generated frame, CPU wait for its fence, pacing wait until the original's time, copy + vkQueuePresentKHR of the original. This splits it.
struct Pm122 {
    using Clock = std::chrono::steady_clock;
    Clock::time_point window{}, last_present{}, last_real{};
    u64 real = 0, generated = 0, discarded = 0;
    double pace_sum = 0, pace_max = 0, fence_sum = 0, fence_max = 0, copy_sum = 0, copy_max = 0;
    double acq_max = 0, sub_max = 0, pres_max = 0;
    double gap_max = 0, real_gap_max = 0;
    u32 gap_over25 = 0, gap_over50 = 0, real_over40 = 0, real_over66 = 0;
    size_t depth_max = 0;
};
Pm122 g_pm122;   // present thread only
std::atomic<u64> g_pm122_rf_n{0}, g_pm122_rf_ns{0}, g_pm122_rf_max_ns{0};   // GetRenderFrame (compositor / LSFG threads)

double Pm122Ms(Pm122::Clock::time_point a, Pm122::Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void Pm122NoteRenderFrameWait(u64 ns) {
    if (!BakDiagEnabled()) {
        return;
    }
    g_pm122_rf_n.fetch_add(1, std::memory_order_relaxed);
    g_pm122_rf_ns.fetch_add(ns, std::memory_order_relaxed);
    u64 prev = g_pm122_rf_max_ns.load(std::memory_order_relaxed);
    while (ns > prev && !g_pm122_rf_max_ns.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
    }
}

void Pm122Tick() {
    if (!BakDiagEnabled()) {
        return;
    }
    auto& s = g_pm122;
    const auto now = Pm122::Clock::now();
    if (s.window.time_since_epoch().count() == 0) {
        s.window = now;
        return;
    }
    if (Pm122Ms(s.window, now) < 10000.0) {
        return;
    }
    const u64 rf_n = g_pm122_rf_n.exchange(0, std::memory_order_relaxed);
    const u64 rf_ns = g_pm122_rf_ns.exchange(0, std::memory_order_relaxed);
    const u64 rf_max = g_pm122_rf_max_ns.exchange(0, std::memory_order_relaxed);
    LOG_INFO(Render_Vulkan,
             "pm122 ({:.1f} s): presents real {} generated {} discarded {} | present gap max {:.1f} ms, >25 ms {}, >50 ms {} | "
             "real-to-real gap max {:.1f} ms, >40 ms {}, >66 ms {} | pacing wait {:.0f} ms (max {:.1f}) | generated fence wait {:.0f} ms (max {:.1f}) | "
             "copy+present {:.0f} ms (max {:.1f}, acq {:.1f}, sub {:.1f}, pres {:.1f}) | queue depth max {} | GetRenderFrame waits {} {:.0f} ms (max {:.1f})",
             Pm122Ms(s.window, now) / 1000.0, s.real, s.generated, s.discarded, s.gap_max, s.gap_over25, s.gap_over50,
             s.real_gap_max, s.real_over40, s.real_over66, s.pace_sum, s.pace_max, s.fence_sum, s.fence_max, s.copy_sum, s.copy_max,
             s.acq_max, s.sub_max, s.pres_max, s.depth_max, rf_n, double(rf_ns) / 1e6, double(rf_max) / 1e6);
    const auto last_present = s.last_present, last_real = s.last_real;
    s = Pm122{};
    s.window = now;
    s.last_present = last_present;
    s.last_real = last_real;
}

#ifdef HAS_LSFG
static_assert(MAX_FRAMES_IN_FLIGHT <= LSFG_MAX_TARGETS);
#endif

bool FrameGenerationPresentationRequested() {
    return Settings::values.frame_gen.GetValue();
}

bool CanStoreToFrame(const vk::PhysicalDevice& physical_device, VkFormat format) {
#ifdef HAS_LSFG
    if (!Settings::values.frame_gen.GetValue()) {
        return false;
    }
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
#else
    return false;
#endif
}

bool CanBlitToSwapchain(const vk::PhysicalDevice& physical_device, VkFormat format) {
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
}

[[nodiscard]] VkImageSubresourceLayers MakeImageSubresourceLayers() {
    return VkImageSubresourceLayers{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
}

[[nodiscard]] VkImageBlit MakeImageBlit(s32 frame_width, s32 frame_height, s32 swapchain_width,
                                        s32 swapchain_height) {
    return VkImageBlit{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = frame_width,
                    .y = frame_height,
                    .z = 1,
                },
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = swapchain_width,
                    .y = swapchain_height,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] VkImageCopy MakeImageCopy(u32 frame_width, u32 frame_height, u32 swapchain_width,
                                        u32 swapchain_height) {
    return VkImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .extent =
            {
                .width = (std::min)(frame_width, swapchain_width),
                .height = (std::min)(frame_height, swapchain_height),
                .depth = 1,
            },
    };
}

} // Anonymous namespace

PresentManager::PresentManager(const vk::Instance& instance_,
                               Core::Frontend::EmuWindow& render_window_, const Device& device_,
                               MemoryAllocator& memory_allocator_, Scheduler& scheduler_,
                               Swapchain& swapchain_, vk::SurfaceKHR& surface_)
    : instance{instance_}, render_window{render_window_}, device{device_},
      memory_allocator{memory_allocator_}, scheduler{scheduler_}, swapchain{swapchain_},
      surface{surface_},
      blit_supported{CanBlitToSwapchain(device.GetPhysical(), swapchain.GetImageViewFormat())},
      storage_supported{CanStoreToFrame(device.GetPhysical(), swapchain.GetImageFormat())},
      use_present_thread{Settings::values.async_presentation.GetValue() ||
                         FrameGenerationPresentationRequested()} {
    SetImageCount();

    auto& dld = device.GetLogical();
    cmdpool = dld.CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags =
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    auto cmdbuffers = cmdpool.Allocate(image_count);

    frames.resize(image_count);
    for (u32 i = 0; i < frames.size(); i++) {
        Frame& frame = frames[i];
        frame.index = i;
        frame.cmdbuf = vk::CommandBuffer{cmdbuffers[i], device.GetDispatchLoader()};
        frame.render_ready = dld.CreateSemaphore({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        });
        frame.present_done = dld.CreateFence({
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        });
        free_queue.push_back(&frame);
    }

    InitOverlayResources();

    if (use_present_thread) {
        present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
    }
}

PresentManager::~PresentManager() {
    VideoCore::OverlaySurface::Instance().SetVulkanCompositorActive(false);
    VideoCore::OverlaySurface::Instance().Clear();
    NotifyShutdown();
    StopThread();
    DestroyOverlayResources();
}

namespace {

constexpr u32 kOverlayMaxW = VideoCore::OverlaySurface::MaxWidth;
constexpr u32 kOverlayMaxH = VideoCore::OverlaySurface::MaxHeight;
constexpr u64 kOverlaySlotBytes = u64{kOverlayMaxW} * u64{kOverlayMaxH} * 4ULL;
constexpr u32 kOverlaySlots = 2;

bool VulkanOverlayAllowed() {
#ifdef _WIN32
    static const bool allowed = [] {
        const char* const value = std::getenv("DM_VK_OVERLAY");
        return !(value != nullptr && value[0] == '0' && value[1] == '\0');
    }();
    return allowed;
#else
    return false;
#endif
}

struct OverlayPushConstants {
    float sx;
    float sy;
    float ox;
    float oy;
};

} // namespace

void PresentManager::InitOverlayResources() {
    if (!VulkanOverlayAllowed()) {
        return;
    }
    try {
        const auto& logical = device.GetLogical();
        const auto& dld = device.GetDispatchLoader();
        const VkDevice vk_dev = *logical;

        // Allocate a persistently-mapped HOST_VISIBLE|HOST_COHERENT staging buffer directly via
        // Vulkan so PresentThread never calls into single-threaded VMA.
        const VkBufferCreateInfo buf_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = kOverlaySlotBytes * kOverlaySlots,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        vk::Check(dld.vkCreateBuffer(vk_dev, &buf_ci, nullptr, &overlay_staging_buf));
        VkMemoryRequirements mem_req{};
        dld.vkGetBufferMemoryRequirements(vk_dev, overlay_staging_buf, &mem_req);
        const auto mem_props = device.GetPhysical().GetMemoryProperties().memoryProperties;
        constexpr VkMemoryPropertyFlags kWant =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        u32 mem_type = UINT32_MAX;
        for (u32 i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((mem_req.memoryTypeBits & (1U << i)) != 0 &&
                (mem_props.memoryTypes[i].propertyFlags & kWant) == kWant) {
                mem_type = i;
                break;
            }
        }
        if (mem_type == UINT32_MAX) {
            throw vk::Exception(VK_ERROR_OUT_OF_HOST_MEMORY);
        }
        const VkMemoryAllocateInfo alloc_ci{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = nullptr,
            .allocationSize = mem_req.size,
            .memoryTypeIndex = mem_type,
        };
        vk::Check(dld.vkAllocateMemory(vk_dev, &alloc_ci, nullptr, &overlay_staging_mem));
        vk::Check(dld.vkBindBufferMemory(vk_dev, overlay_staging_buf, overlay_staging_mem, 0));
        void* mapped = nullptr;
        vk::Check(dld.vkMapMemory(vk_dev, overlay_staging_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
        overlay_staging_ptr = static_cast<u8*>(mapped);

        overlay_image = memory_allocator.CreateImage({
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .extent = {kOverlayMaxW, kOverlayMaxH, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        overlay_image_view = logical.CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *overlay_image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .components =
                {
                    .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        });
        overlay_sampler = logical.CreateSampler({
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .mipLodBias = 0.0f,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_FALSE,
            .compareOp = VK_COMPARE_OP_NEVER,
            .minLod = 0.0f,
            .maxLod = 0.0f,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .unnormalizedCoordinates = VK_FALSE,
        });

        const VkDescriptorSetLayoutBinding binding{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = nullptr,
        };
        overlay_dset_layout = logical.CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = 1,
            .pBindings = &binding,
        });
        const VkDescriptorPoolSize pool_size{
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
        };
        overlay_dpool = logical.CreateDescriptorPool({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        });
        const VkDescriptorSetLayout raw_layout = *overlay_dset_layout;
        overlay_dsets = overlay_dpool.Allocate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = *overlay_dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &raw_layout,
        });
        overlay_dset = overlay_dsets[0];

        const VkDescriptorImageInfo image_info{
            .sampler = *overlay_sampler,
            .imageView = *overlay_image_view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = overlay_dset,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &image_info,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        logical.UpdateDescriptorSets(write, {});

        const VkPushConstantRange push_range{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            .offset = 0,
            .size = sizeof(OverlayPushConstants),
        };
        overlay_pipeline_layout = logical.CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = &raw_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        });
        overlay_vert_shader = BuildShader(device, FULL_SCREEN_TRIANGLE_VERT_SPV);
        overlay_frag_shader = BuildShader(device, BLIT_COLOR_FLOAT_FRAG_SPV);

        RebuildOverlaySwapchainResources();
        overlay_enabled = true;
        VideoCore::OverlaySurface::Instance().SetVulkanCompositorActive(true);
        LOG_INFO(Render_Vulkan,
                 "Vulkan in-frame performance overlay enabled ({}x{}, DM_VK_OVERLAY=0 restores Qt layered window)",
                 kOverlayMaxW, kOverlayMaxH);
    } catch (const std::exception& e) {
        LOG_WARNING(Render_Vulkan,
                    "Failed to initialize Vulkan in-frame performance overlay ({}); falling back to Qt window",
                    e.what());
        DestroyOverlayResources();
    }
}

void PresentManager::ClearOverlaySwapchainResources() {
    overlay_framebuffers.clear();
    overlay_swapchain_views.clear();
}

void PresentManager::RebuildOverlaySwapchainResources() {
    ClearOverlaySwapchainResources();
    const std::size_t sc_count = swapchain.GetImageCount();
    const VkExtent2D sc_extent = swapchain.GetExtent();
    const VkFormat sc_format = swapchain.GetImageFormat();
    if (sc_count == 0 || sc_extent.width == 0 || sc_extent.height == 0 ||
        sc_format == VK_FORMAT_UNDEFINED) {
        return;
    }
    const auto& logical = device.GetLogical();
    if (!overlay_render_pass || !overlay_pipeline || overlay_swapchain_format != sc_format) {
        overlay_pipeline.reset();
        overlay_render_pass.reset();
        const VkAttachmentDescription color_att{
            .flags = 0,
            .format = sc_format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        };
        const VkAttachmentReference color_ref{
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        const VkSubpassDescription subpass{
            .flags = 0,
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .inputAttachmentCount = 0,
            .pInputAttachments = nullptr,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_ref,
            .pResolveAttachments = nullptr,
            .pDepthStencilAttachment = nullptr,
            .preserveAttachmentCount = 0,
            .pPreserveAttachments = nullptr,
        };
        const std::array<VkSubpassDependency, 2> deps{{
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL,
                .dstSubpass = 0,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = 0,
                .dstAccessMask =
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
            },
            {
                .srcSubpass = 0,
                .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = 0,
                .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
            },
        }};
        overlay_render_pass = logical.CreateRenderPass({
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .attachmentCount = 1,
            .pAttachments = &color_att,
            .subpassCount = 1,
            .pSubpasses = &subpass,
            .dependencyCount = static_cast<u32>(deps.size()),
            .pDependencies = deps.data(),
        });

        const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = *overlay_vert_shader,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = *overlay_frag_shader,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
        }};
        const VkPipelineVertexInputStateCreateInfo vertex_input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .vertexBindingDescriptionCount = 0,
            .pVertexBindingDescriptions = nullptr,
            .vertexAttributeDescriptionCount = 0,
            .pVertexAttributeDescriptions = nullptr,
        };
        const VkPipelineInputAssemblyStateCreateInfo input_assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .primitiveRestartEnable = VK_FALSE,
        };
        const VkPipelineViewportStateCreateInfo viewport_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .viewportCount = 1,
            .pViewports = nullptr,
            .scissorCount = 1,
            .pScissors = nullptr,
        };
        const VkPipelineRasterizationStateCreateInfo rasterization{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .depthClampEnable = VK_FALSE,
            .rasterizerDiscardEnable = VK_FALSE,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_CLOCKWISE,
            .depthBiasEnable = VK_FALSE,
            .depthBiasConstantFactor = 0.0f,
            .depthBiasClamp = 0.0f,
            .depthBiasSlopeFactor = 0.0f,
            .lineWidth = 1.0f,
        };
        const VkPipelineMultisampleStateCreateInfo multisample{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            .sampleShadingEnable = VK_FALSE,
            .minSampleShading = 0.0f,
            .pSampleMask = nullptr,
            .alphaToCoverageEnable = VK_FALSE,
            .alphaToOneEnable = VK_FALSE,
        };
        const VkPipelineColorBlendAttachmentState blend_att{
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        const VkPipelineColorBlendStateCreateInfo color_blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .logicOpEnable = VK_FALSE,
            .logicOp = VK_LOGIC_OP_COPY,
            .attachmentCount = 1,
            .pAttachments = &blend_att,
            .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
        };
        const std::array<VkDynamicState, 2> dyn_states{
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        const VkPipelineDynamicStateCreateInfo dynamic_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .dynamicStateCount = static_cast<u32>(dyn_states.size()),
            .pDynamicStates = dyn_states.data(),
        };
        overlay_pipeline = logical.CreateGraphicsPipeline({
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stageCount = static_cast<u32>(stages.size()),
            .pStages = stages.data(),
            .pVertexInputState = &vertex_input,
            .pInputAssemblyState = &input_assembly,
            .pTessellationState = nullptr,
            .pViewportState = &viewport_state,
            .pRasterizationState = &rasterization,
            .pMultisampleState = &multisample,
            .pDepthStencilState = nullptr,
            .pColorBlendState = &color_blend,
            .pDynamicState = &dynamic_state,
            .layout = *overlay_pipeline_layout,
            .renderPass = *overlay_render_pass,
            .subpass = 0,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = 0,
        });
        overlay_swapchain_format = sc_format;
    }

    overlay_swapchain_views.reserve(sc_count);
    overlay_framebuffers.reserve(sc_count);
    for (std::size_t i = 0; i < sc_count; ++i) {
        auto view = logical.CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = swapchain.GetImageIndex(i),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = sc_format,
            .components =
                {
                    .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        });
        const VkImageView raw_view = *view;
        auto fb = logical.CreateFramebuffer({
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderPass = *overlay_render_pass,
            .attachmentCount = 1,
            .pAttachments = &raw_view,
            .width = sc_extent.width,
            .height = sc_extent.height,
            .layers = 1,
        });
        overlay_swapchain_views.push_back(std::move(view));
        overlay_framebuffers.push_back(std::move(fb));
    }
}

void PresentManager::DestroyOverlayResources() {
    overlay_enabled = false;
    overlay_visible = false;
    overlay_image_initialized = false;
    if (!HasFailed()) {
        std::scoped_lock lock{scheduler.submit_mutex};
        static_cast<void>(device.GetLogical().WaitIdle());
    }
    ClearOverlaySwapchainResources();
    overlay_pipeline.reset();
    overlay_render_pass.reset();
    overlay_frag_shader.reset();
    overlay_vert_shader.reset();
    overlay_pipeline_layout.reset();
    overlay_dset = VK_NULL_HANDLE;
    overlay_dsets = {};
    overlay_dpool.reset();
    overlay_dset_layout.reset();
    overlay_sampler.reset();
    overlay_image_view.reset();
    overlay_image.reset();
    const auto& dld = device.GetDispatchLoader();
    const VkDevice vk_dev = *device.GetLogical();
    if (overlay_staging_ptr != nullptr && overlay_staging_mem != VK_NULL_HANDLE) {
        dld.vkUnmapMemory(vk_dev, overlay_staging_mem);
        overlay_staging_ptr = nullptr;
    }
    if (overlay_staging_buf != VK_NULL_HANDLE) {
        dld.vkDestroyBuffer(vk_dev, overlay_staging_buf, nullptr);
        overlay_staging_buf = VK_NULL_HANDLE;
    }
    if (overlay_staging_mem != VK_NULL_HANDLE) {
        dld.vkFreeMemory(vk_dev, overlay_staging_mem, nullptr);
        overlay_staging_mem = VK_NULL_HANDLE;
    }
}

void PresentManager::NotifyShutdown() {
    {
        std::scoped_lock lock{queue_mutex, free_mutex, pacing_mutex};
        shutting_down.store(true, std::memory_order_release);
    }
    swapchain.NotifyShutdown();
    if (present_thread.joinable()) {
        present_thread.request_stop();
    }
    frame_cv.notify_all();
    free_cv.notify_all();
    pacing_cv.notify_all();
}

void PresentManager::StopThread() {
    if (present_thread.joinable()) {
        present_thread.request_stop();
        frame_cv.notify_all();
        free_cv.notify_all();
        pacing_cv.notify_all();
        present_thread.join();
    }
}

void PresentManager::SetFailure(VkResult result) {
#ifdef SNAPRYU_NVN_HOST
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        nvnh_memory_latch(NVNH_STOP_INTERNAL, result, "presentation allocation", 0);
#endif
    {
        std::scoped_lock lock{queue_mutex, free_mutex, pacing_mutex};
        if (HasFailed())
            return;
        failure.store(result, std::memory_order_release);
    }
    frame_cv.notify_all();
    free_cv.notify_all();
    pacing_cv.notify_all();
    try {
        LOG_CRITICAL(Render_Vulkan, "Presentation stopped: {} (VkResult={})",
                     vk::Exception{result}.what(), static_cast<int>(result));
    } catch (const std::bad_alloc&) {
        // Waking blocked workers must not depend on allocating a log message.
    }
#ifdef SNAPRYU_NVN_HOST
    nvnh_guard_notify();
#endif
}

bool PresentManager::WaitFrameFence(Frame* frame, std::stop_token token) {
    while (!HasFailed() && !IsShuttingDown() && !token.stop_requested()) {
        const VkResult result = frame->present_done.Wait(10'000'000);
        if (result == VK_TIMEOUT)
            continue;
        vk::Check(result);
        return !HasFailed() && !IsShuttingDown() && !token.stop_requested();
    }
    return false;
}

Frame* PresentManager::GetRenderFrame() try {
    const auto pm122_t0 = Pm122::Clock::now();   // bak122
    struct Pm122RfScope {
        Pm122::Clock::time_point t0;
        ~Pm122RfScope() { Pm122NoteRenderFrameWait(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Pm122::Clock::now() - t0).count())); }
    } pm122_scope{pm122_t0};

    // Wait for free presentation frames
    std::unique_lock lock{free_mutex};
    free_cv.wait(lock, [this] { return HasFailed() || IsShuttingDown() || !free_queue.empty(); });
    if (HasFailed() || IsShuttingDown())
        return nullptr;

    // Take the frame from the queue
    Frame* frame = free_queue.front();
    free_queue.pop_front();

    // Wait for the presentation to be finished so all frame resources are free
    lock.unlock();
    if (!WaitFrameFence(frame))
        return nullptr;
    frame->present_done.Reset();

    return frame;
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
    return nullptr;
}

Frame* PresentManager::TryGetRenderFrame(u32 width, u32 height, bool reserve_original) try {
    std::unique_lock lock{free_mutex, std::try_to_lock};
    if (!lock || HasFailed() || IsShuttingDown() || free_queue.empty()) {
        return nullptr;
    }
    // OoT Auto may skip display of the interpolation, preserving the last
    // pooled frame for the next original. Generation still advances history.
    if (reserve_original && free_queue.size() == 1) {
        return nullptr;
    }
    for (auto it = free_queue.begin(); it != free_queue.end(); ++it) {
        Frame* frame = *it;
        // Only the normal original-frame path may initialize or resize a pooled image.
        // Preparing it here can drain the whole renderer, even when its fence is ready.
        if (!frame->image || frame->width != width || frame->height != height) {
            continue;
        }
        const auto status = frame->present_done.GetStatus();
        if (status == VK_NOT_READY) {
            continue;
        }
        vk::Check(status);
        frame->present_done.Reset();
        free_queue.erase(it);
        return frame;
    }
    return nullptr;
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
    return nullptr;
}

void PresentManager::Present(Frame* frame, s64 not_before_ns, bool generated,
                             s64 original_after_ns) {
    frame->not_before_ns = not_before_ns;
    frame->original_after_ns = original_after_ns;
    frame->generated = generated;
    frame->discard = false;
    EnqueueFrame(frame);
}

void PresentManager::DiscardRenderedFrame(Frame* frame) {
    frame->not_before_ns = 0;
    frame->original_after_ns = 0;
    frame->generated = false;
    frame->discard = true;
    EnqueueFrame(frame);
}

void PresentManager::RetireDiscardedFrame(Frame* frame) {
    const VkSemaphore ready = *frame->render_ready;
    constexpr VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                              .pNext = nullptr,
                              .waitSemaphoreCount = 1,
                              .pWaitSemaphores = &ready,
                              .pWaitDstStageMask = &stage,
                              .commandBufferCount = 0,
                              .pCommandBuffers = nullptr,
                              .signalSemaphoreCount = 0,
                              .pSignalSemaphores = nullptr};
#if SNAPRYU_DIAGNOSTICS
    QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::PresentDiscard};
#endif
    std::scoped_lock lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
    queue_trace.Acquired();
#endif
    vk::Check(device.GetGraphicsQueue().Submit(submit, *frame->present_done));
}

// bak131: a generated frame filled on the LSFG queue (vk_lsfg_arm64.cpp Q1Generate) signals render_ready there. Nothing on the main
// queue may wait for it on the GPU (that would hold the game's and the compositor's later work behind the generation), so:
//  - shown frame: wait here on the CPU, at most wait_ns, for the LSFG queue to finish it; then the copy's wait on render_ready is
//    already satisfied;
//  - not finished in wait_ns (late) or discarded: not shown; its render_ready is consumed by an empty submit on the LSFG queue,
//    which signals present_done, and the original that follows is not held for it.
// Returns true when the frame was retired here. One line every 10 s.
static bool Bak131LsfgFrame(const Device& device, Scheduler& scheduler, Frame* frame, u64 wait_ns) {
    if (!frame->wait_timeline) {
        return false;
    }
    static u64 ready{}, late{}, discarded{}, waits{};
    static double wait_sum{}, wait_max{};
    static auto since = std::chrono::steady_clock::now();
    const VkSemaphore timeline = frame->wait_timeline;
    const u64 value = frame->wait_value;
    frame->wait_timeline = VK_NULL_HANDLE;
    bool retire = frame->discard;
    // The generation may have spent part of its budget waiting for the worker
    // or the present thread. Retire expired pairs on their own queue as usual.
    const s64 deadline = std::exchange(frame->oot_original_due_ns, 0);
    if (deadline && !retire) {
        const auto remaining = OotLsfgCadence::Remaining(deadline, Common::SteadyClockSignedNs());
        wait_ns = (std::min)(wait_ns, static_cast<u64>(remaining));
        retire = !wait_ns;
    }
    if (!retire) {
        const auto t0 = std::chrono::steady_clock::now();
        const VkSemaphoreWaitInfo wait_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .pNext = nullptr, .flags = 0,
                                            .semaphoreCount = 1, .pSemaphores = &timeline, .pValues = &value};
        const VkResult r = device.GetDispatchLoader().vkWaitSemaphores(*device.GetLogical(), &wait_info, wait_ns);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        wait_sum += ms;
        wait_max = (std::max)(wait_max, ms);
        ++waits;
        if (r == VK_SUCCESS && (!deadline || Common::SteadyClockSignedNs() < deadline)) {
            ++ready;
        } else {
            retire = true;
            ++late;
            if (r != VK_TIMEOUT && r != VK_SUCCESS) {
                LOG_WARNING(Render_Vulkan, "bak131: waiting for the generated frame's LSFG queue value {} failed (result {}); not shown", value, int(r));
            }
        }
    } else {
        ++discarded;
    }
    if (retire) {
        const VkSemaphore render_ready = *frame->render_ready;
        constexpr VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = nullptr,
                                  .waitSemaphoreCount = 1, .pWaitSemaphores = &render_ready, .pWaitDstStageMask = &stage,
                                  .commandBufferCount = 0, .pCommandBuffers = nullptr,
                                  .signalSemaphoreCount = 0, .pSignalSemaphores = nullptr};
        std::scoped_lock lock{scheduler.submit_mutex};
        vk::Check(device.GetDispatchLoader().vkQueueSubmit(device.GetLsfgQueue(), 1, &submit, *frame->present_done));
    }
    if (BakDiagEnabled()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - since >= std::chrono::seconds(10)) {
            LOG_INFO(Render_Vulkan, "bak131 ({:.1f} s): generated frames from the LSFG queue: shown {}, late and dropped {} (not done {} ms after due), "
                                    "discarded {}; CPU wait for them avg {:.2f} ms, max {:.2f} ms (present thread only)",
                     std::chrono::duration<double>(now - since).count(), ready, late, wait_ns / 1'000'000, discarded,
                     waits ? wait_sum / double(waits) : 0.0, wait_max);
            ready = late = discarded = waits = 0;
            wait_sum = wait_max = 0;
            since = now;
        }
    }
    return retire;
}

void PresentManager::EnqueueFrame(Frame* frame) try {
#ifdef SNAPRYU_NVN_HOST
    if (nvnh_memory_stopped()) {
        StopForMemoryPressure();
        return;
    }
#endif
    if (HasFailed())
        return;
    if (use_present_thread) {
        scheduler.Record([this, frame](vk::CommandBuffer) {
            std::unique_lock lock{queue_mutex};
            if (HasFailed())
                return;
            present_queue.push_back(frame);
            frame_cv.notify_one();
        });
    } else {
        scheduler.WaitWorker();
        if (Bak131LsfgFrame(device, scheduler, frame, 5'000'000'000ULL)) {   // bak131
        } else if (frame->discard) {
            RetireDiscardedFrame(frame);
        } else {
            CopyToSwapchain(frame);
        }
        free_queue.push_back(frame);
    }
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
}

size_t PresentManager::MaxExtraFrames() const {
    return image_count - 1;
}

void PresentManager::RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat image_view_format,
                                   VkRenderPass rd) {
    auto& dld = device.GetLogical();

    frame->width = width;
    frame->height = height;

    const VkImageUsageFlags storage_usage =
        storage_supported ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0;

    frame->image = memory_allocator.CreateImage({
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = swapchain.GetImageFormat(),
        .extent =
            {
                .width = width,
                .height = height,
                .depth = 1,
            },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | storage_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });

    // viewusage: with frame generation on, frames carry STORAGE usage for the B8G8R8A8_UNORM storage view, and a view
    // made without VkImageViewUsageCreateInfo inherits every usage of the image. When the sampled/attachment view format
    // is sRGB, explicitly omit STORAGE usage. SNAPRYU_VIEW_USAGE=0: the view as before
    static const bool view_usage = [] { const char* e = std::getenv("SNAPRYU_VIEW_USAGE"); return !(e && *e == '0'); }();
    const VkImageViewUsageCreateInfo view_usage_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    frame->image_view = dld.CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = (view_usage && storage_supported) ? &view_usage_ci : nullptr,
        .flags = 0,
        .image = *frame->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = image_view_format,
        .components =
            {
                .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                .a = VK_COMPONENT_SWIZZLE_IDENTITY,
            },
        .subresourceRange =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    });

    frame->storage_view = vk::ImageView{};
    if (storage_supported) {
        frame->storage_view = dld.CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *frame->image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = swapchain.GetImageFormat(),
            .components =
                {
                    .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        });
    }

    const VkImageView image_view{*frame->image_view};
    frame->framebuffer = dld.CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = rd,
        .attachmentCount = 1,
        .pAttachments = &image_view,
        .width = width,
        .height = height,
        .layers = 1,
    });
}

void PresentManager::WaitPresent() {
    if (!use_present_thread) {
        return;
    }

    // Wait for the present queue to be empty
    {
        std::unique_lock queue_lock{queue_mutex};
        frame_cv.wait(queue_lock, [this] { return HasFailed() || IsShuttingDown() || present_queue.empty(); });
    }
    if (IsShuttingDown()) {
        return;
    }

    // The above condition will be satisfied when the last frame is taken from the queue.
    // To ensure that frame has been presented as well take hold of the swapchain
    // mutex.
    std::scoped_lock swapchain_lock{swapchain_mutex};
}

bool ForceLsfgCpuPacing() {
    static const bool forced = [] {
        const char* const value = std::getenv("DM_LSFG_CPU_PACE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return forced;
}

s64 QueryDisplayRefreshPeriodNs(const Core::Frontend::EmuWindow& render_window) {
#ifdef _WIN32
    const auto info = render_window.GetWindowInfo();
    HWND hwnd = nullptr;
    if (info.type == Core::Frontend::WindowSystemType::Windows) {
        hwnd = static_cast<HWND>(info.render_surface);
    }
    const HMONITOR monitor = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
                                  : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    if (monitor != nullptr) {
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(monitor, &mi)) {
            DEVMODEW dm{};
            dm.dmSize = sizeof(dm);
            if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) &&
                dm.dmDisplayFrequency >= 24 && dm.dmDisplayFrequency <= 1000) {
                return 1'000'000'000LL / static_cast<s64>(dm.dmDisplayFrequency);
            }
        }
    }
#else
    (void)render_window;
#endif
    return 0;
}

s64 PresentManager::DisplayRefreshPeriodNs() const {
    return QueryDisplayRefreshPeriodNs(render_window);
}

void PresentManager::PresentThread(std::stop_token token) try {
    Common::SetCurrentThreadName("VulkanPresent");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
    Common::SetCurrentThreadToPerformanceCores();
    const bool force_cpu_pace = ForceLsfgCpuPacing();
    bool original_pacing_authoritative = false;
    bool original_skip_due = false;
    s64 display_period_ns = 0;
    auto last_display_probe = Pm122::Clock::time_point{};
    s64 logged_period_ns = -1;
    int logged_present_mode = -1;
    int logged_hw_fifo = -1;
    s64 movie_slot = 0;
    while (!token.stop_requested() && !HasFailed() && !IsShuttingDown()) {
        std::unique_lock lock{queue_mutex};
        // Wait for presentation frames
        frame_cv.wait(lock, token, [this] { return HasFailed() || IsShuttingDown() || !present_queue.empty(); });
        if (!token.stop_requested() && !HasFailed() && !IsShuttingDown()) {
            // Take the frame and notify anyone waiting
            g_pm122.depth_max = (std::max)(g_pm122.depth_max, present_queue.size());   // bak122
            Frame* frame = present_queue.front();
            present_queue.pop_front();
            frame_cv.notify_one();

            // By exchanging the lock ownership we take the swapchain lock
            // before the queue lock goes out of scope. This way the swapchain
            // lock in WaitPresent is guaranteed to occur after here.
            static_cast<void>(std::exchange(lock, std::unique_lock{swapchain_mutex}));
            s64 due_ns = frame->not_before_ns;
            if (reset_remote_pacing.exchange(false, std::memory_order_acq_rel) || frame->discard) {
                original_not_before_ns = 0;
                original_pacing_authoritative = false;
                original_skip_due = false;
            }
            if (!frame->discard && !frame->generated && original_skip_due) {
                due_ns = 0;
                original_not_before_ns = 0;
                original_pacing_authoritative = false;
                original_skip_due = false;
            } else if (!frame->discard && !frame->generated && original_not_before_ns > 0) {
                due_ns = original_pacing_authoritative
                             ? original_not_before_ns
                             : (std::max)(due_ns, original_not_before_ns);
                original_not_before_ns = 0;
                original_pacing_authoritative = false;
            }
            // A FIFO present may block with the NVN submit mutex held. Keep
            // a 60 Hz source from building a burst of queued presents, and
            // leave the mutex available between calls for the next replay.
            if (!frame->generated && !frame->discard && !due_ns &&
                Common::OotLongshot::GpuActive(Settings::GetCurrentProgramID()) &&
                device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP &&
                swapchain.GetPresentMode() == VK_PRESENT_MODE_FIFO_KHR &&
                Common::OotLongshot::MoviePlaying(Common::SteadyClockSignedNs())) {
                const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                constexpr s64 period = 16'666'667;
                if (!movie_slot || now >= movie_slot + 2 * period) {
                    movie_slot = now;
                } else {
                    movie_slot += period;
                    due_ns = (std::max)(movie_slot, now + s64{1'500'000});
                }
            } else {
                movie_slot = 0;
            }
            if (due_ns > 0) {
                const auto due = std::chrono::steady_clock::time_point{
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::nanoseconds{due_ns})};
                const auto pm_p0 = Pm122::Clock::now();   // bak122
                std::unique_lock pace_lock{pacing_mutex};
                pacing_cv.wait_until(pace_lock, token, due, [this] { return HasFailed() || IsShuttingDown(); });
                const double pm_pace = Pm122Ms(pm_p0, Pm122::Clock::now());
                g_pm122.pace_sum += pm_pace;
                g_pm122.pace_max = (std::max)(g_pm122.pace_max, pm_pace);
                if (token.stop_requested() || HasFailed() || IsShuttingDown()) {
                    break;
                }
            }
            // bak131: a generated frame from the LSFG queue that is not done half an interval after it was due is dropped
            const bool bak131_frame = frame->wait_timeline != VK_NULL_HANDLE;
            const s64 oot_deadline = frame->oot_original_due_ns;
            // Bananza on Turnip: leave time for the history copy and optical flow.
            // Limit the present thread's wait to three quarters of an input frame.
            // Never block queue 0 on unfinished queue 1 work. A late frame is
            // retired on its own queue and the original can still be shown.
            const bool bananza_pair = bak131_frame && frame->generated && !frame->discard &&
                                      device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP &&
                                      Settings::GetCurrentProgramID() == 0x040074A01BF12000ULL;
            const s64 half = std::clamp(frame->original_after_ns, s64{4'000'000}, s64{50'000'000});
            const u64 b131_wait = bananza_pair ? (std::min)(half + half / 2, s64{25'000'000}) : half;
            if (Bak131LsfgFrame(device, scheduler, frame, b131_wait)) {
                ++g_pm122.discarded;   // bak122
            } else if (frame->discard) {
                RetireDiscardedFrame(frame);
                ++g_pm122.discarded;   // bak122
            } else {
                const auto pm_c0 = Pm122::Clock::now();   // bak122: copy into the swapchain image and vkQueuePresentKHR
                CopyToSwapchain(frame);
                const auto pm_c1 = Pm122::Clock::now();
                {
                    auto& s = g_pm122;
                    const double copy = Pm122Ms(pm_c0, pm_c1);
                    s.copy_sum += copy;
                    s.copy_max = (std::max)(s.copy_max, copy);
                    if (s.last_present.time_since_epoch().count() != 0) {
                        const double gap = Pm122Ms(s.last_present, pm_c1);
                        s.gap_max = (std::max)(s.gap_max, gap);
                        s.gap_over25 += gap > 25.0;
                        s.gap_over50 += gap > 50.0;
                    }
                    s.last_present = pm_c1;
                    if (frame->generated) {
                        ++s.generated;
                    } else {
                        ++s.real;
                        if (s.last_real.time_since_epoch().count() != 0) {
                            const double gap = Pm122Ms(s.last_real, pm_c1);
                            s.real_gap_max = (std::max)(s.real_gap_max, gap);
                            s.real_over40 += gap > 40.0;
                            s.real_over66 += gap > 66.0;
                        }
                        s.last_real = pm_c1;
                    }
                }
                if (bananza_pair && due_ns > 0 && frame->original_after_ns > 0) {
                    // A timeline wait can consume the entire first half. Space the
                    // original from the generated present, but spend only what is
                    // left of this input period, leaving 2 ms for the next copy.
                    // After a spike never budget more than one 25 Hz frame.
                    const s64 ready_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             pm_c1.time_since_epoch()).count();
                    const s64 period_ns = (std::min)(2 * half, s64{40'000'000});
                    const s64 remaining_ns = due_ns + period_ns - 2'000'000 - ready_ns;
                    original_not_before_ns = ready_ns + std::clamp(remaining_ns, s64{0}, half);
                    original_pacing_authoritative = true;
                    original_skip_due = false;
                } else if (frame->generated && frame->original_after_ns > 0) {
                    if (last_display_probe.time_since_epoch().count() == 0 ||
                        Pm122Ms(last_display_probe, pm_c1) >= 5000.0) {
                        display_period_ns = QueryDisplayRefreshPeriodNs(render_window);
                        last_display_probe = pm_c1;
                    }
                    const VkPresentModeKHR mode = swapchain.GetPresentMode();
                    const bool is_fifo = mode == VK_PRESENT_MODE_FIFO_KHR ||
                                         mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
                    // On a FIFO swapchain where 1 hardware VBlank matches half a game interval
                    // (e.g. 60 Hz display for 30->60 FPS, or 120 Hz for 60->120 FPS), hardware FIFO
                    // already spaces generated and original frames at exact VBlank cadence.
                    // Sleeping on the CPU before the original double-paces against VBlank, causing
                    // missed VBlanks (30 ms gaps), full present_queue depth, and bak123 skips.
                    const bool hw_fifo_paced =
                        !force_cpu_pace && is_fifo && display_period_ns > 0 &&
                        frame->original_after_ns < (display_period_ns * 185) / 100;
                    if (display_period_ns != logged_period_ns || int(mode) != logged_present_mode ||
                        int(hw_fifo_paced) != logged_hw_fifo) {
                        logged_period_ns = display_period_ns;
                        logged_present_mode = int(mode);
                        logged_hw_fifo = int(hw_fifo_paced);
                        const double hz = display_period_ns > 0 ? 1e9 / double(display_period_ns) : 0.0;
                        LOG_INFO(Render_Vulkan,
                                 "LSFG present pacing: display {:.1f} Hz ({:.2f} ms), present_mode={}, mode={} (DM_LSFG_CPU_PACE={})",
                                 hz, double(display_period_ns) / 1e6, int(mode),
                                 hw_fifo_paced ? "hardware-FIFO" : "cpu-timed",
                                 force_cpu_pace ? 1 : 0);
                    }
                    if (hw_fifo_paced) {
                        original_not_before_ns = 0;
                        original_pacing_authoritative = false;
                        original_skip_due = true;
                    } else if (bak131_frame) {
                        // High-refresh FIFO (e.g. 120 Hz for 30->60 FPS) or non-FIFO mode:
                        // bak131 already waited on q1_sem before CopyToSwapchain, so anchor to
                        // pm_c1 with a half-refresh lead so the original reliably catches its target VBlank.
                        const s64 lead_ns = (is_fifo && display_period_ns > 0)
                                                ? std::clamp(display_period_ns / 2, s64{2'500'000}, s64{4'500'000})
                                                : s64{2'500'000};
                        const s64 pace_ns = (std::max)(s64{0}, frame->original_after_ns - lead_ns);
                        original_not_before_ns =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                pm_c1.time_since_epoch())
                                .count() +
                            pace_ns;
                        if (oot_deadline) {
                            original_not_before_ns = (std::min)(original_not_before_ns, oot_deadline);
                        }
                        original_pacing_authoritative = true;
                        original_skip_due = false;
                    } else {
                        // Submitted before its queued generation finished on the GPU: pace the
                        // next original from the moment this copy really completed.
                        const auto pm_f0 = Pm122::Clock::now();   // bak122
                        const bool pm_ok = WaitFrameFence(frame, token);
                        const double pm_fence = Pm122Ms(pm_f0, Pm122::Clock::now());
                        g_pm122.fence_sum += pm_fence;
                        g_pm122.fence_max = (std::max)(g_pm122.fence_max, pm_fence);
                        if (!pm_ok)
                            return;
                        original_not_before_ns =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count() +
                            frame->original_after_ns;
                        original_pacing_authoritative = false;
                        original_skip_due = false;
                    }
                }
            }

            // Free the frame for reuse
            {
                std::scoped_lock fl{free_mutex};
                free_queue.push_back(frame);
                free_cv.notify_one();
            }
            Pm122Tick();   // bak122: one line every 10 s
        }
    }
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
}

// scwait: hold submit_mutex and wait for device idle before Swapchain::Create destroys old swapchain/semaphores
// while the NVN host or scheduler may still be submitting on the graphics queue. DM_VK_SWAPCHAIN_WAIT=0: off.
void PresentManager::RecreateSwapchain(Frame* frame, const char* why) {
    static const bool wait = [] { const char* e = std::getenv("DM_VK_SWAPCHAIN_WAIT"); return !(e && *e == '0'); }();
    static u64 count{};
    const u32 old_w = swapchain.GetWidth(), old_h = swapchain.GetHeight();
    const auto t0 = std::chrono::steady_clock::now();
    if (wait) {
        std::scoped_lock lock{scheduler.submit_mutex};
        const VkResult r = device.GetLogical().WaitIdle();
        const double waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOG_INFO(Render_Vulkan, "scwait: swapchain recreation #{} ({}): {}x{} -> {}x{}, device idle under the submit lock after {:.2f} ms (result {})",
                 ++count, why, old_w, old_h, frame->width, frame->height, waited_ms, int(r));
        ClearOverlaySwapchainResources();
        swapchain.Create(*surface, frame->width, frame->height);
    } else {
        LOG_INFO(Render_Vulkan, "scwait: swapchain recreation #{} ({}): {}x{} -> {}x{}, no wait (DM_VK_SWAPCHAIN_WAIT=0)",
                 ++count, why, old_w, old_h, frame->width, frame->height);
        ClearOverlaySwapchainResources();
        swapchain.Create(*surface, frame->width, frame->height);
    }
    if (overlay_enabled) {
        RebuildOverlaySwapchainResources();
    }
    blit_supported = CanBlitToSwapchain(device.GetPhysical(), swapchain.GetImageViewFormat());
    SetImageCount();
}

void PresentManager::SetImageCount() {
    // We cannot have more than 7 images in flight at any given time.
    // FRAMES_IN_FLIGHT is 8, and the cache TICKS_TO_DESTROY is 8.
    // Mali drivers will give us 6.
#ifdef HAS_LSFG
    const size_t generations = Settings::FrameGenMaxGenerations();
    const size_t queued_composites = Settings::values.frame_gen_queue_target.GetValue() + 1;
    image_count =
        std::clamp<size_t>((generations + 1) * queued_composites, swapchain.GetImageCount(),
                           MAX_FRAMES_IN_FLIGHT);
#else
    image_count = std::min<size_t>(swapchain.GetImageCount(), MAX_FRAMES_IN_FLIGHT);
#endif
    if (FrameGenerationPresentationRequested()) {
        image_count = std::clamp<size_t>(image_count, 6, MAX_FRAMES_IN_FLIGHT);
    }
}

void PresentManager::CopyToSwapchain(Frame* frame) {
    bool requires_recreation = false;

    while (true) {
        try {
            // Recreate surface and swapchain if needed.
            if (requires_recreation) {
#ifdef __ANDROID__
                surface = CreateSurface(instance, render_window.GetWindowInfo());
#endif
                RecreateSwapchain(frame, "surface lost");
            }

            // Draw to swapchain.
            return CopyToSwapchainImpl(frame);
        } catch (const vk::Exception& except) {
            if (except.GetResult() != VK_ERROR_SURFACE_LOST_KHR) {
                throw;
            }

            requires_recreation = true;
        }
    }
}

void PresentManager::CopyToSwapchainImpl(Frame* frame) {
    if (IsShuttingDown()) {
        return;
    }

    // If the size of the incoming frames has changed, recreate the swapchain
    // to account for that.
    const bool is_suboptimal = swapchain.NeedsRecreation();
    const bool size_changed =
        swapchain.GetWidth() != frame->width || swapchain.GetHeight() != frame->height;
    if (is_suboptimal || size_changed) {
        RecreateSwapchain(frame, size_changed ? "frame size changed" : "suboptimal or out of date");
    }

    const auto pm_acq0 = Pm122::Clock::now();
    while (swapchain.AcquireNextImage()) {
        if (IsShuttingDown()) {
            return;
        }
        RecreateSwapchain(frame, "acquire asked for it");
    }
    if (IsShuttingDown()) {
        return;
    }
    g_pm122.acq_max = (std::max)(g_pm122.acq_max, Pm122Ms(pm_acq0, Pm122::Clock::now()));

    const vk::CommandBuffer cmdbuf{frame->cmdbuf};
    cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });

    const VkImage image{swapchain.CurrentImage()};
    const VkExtent2D extent = swapchain.GetExtent();
    const std::array pre_barriers{
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
    };
    const std::array post_barriers{
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
    };

    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT, {},
                           {}, {}, pre_barriers);

    if (frame->width == extent.width && frame->height == extent.height) {
        cmdbuf.CopyImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
    } else if (blit_supported) {
        cmdbuf.BlitImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         MakeImageBlit(frame->width, frame->height, extent.width, extent.height),
                         VK_FILTER_LINEAR);
    } else {
        cmdbuf.CopyImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
    }

    // Upload updated performance overlay pixels if the Qt UI published a new generation.
    if (overlay_enabled) {
        u32 snap_w = 0, snap_h = 0;
        s32 snap_mx = 14, snap_my = 14;
        bool snap_vis = false;
        u64 snap_gen = overlay_generation;
        if (VideoCore::OverlaySurface::Instance().TrySnapshot(
                overlay_generation, overlay_cpu_scratch, snap_w, snap_h, snap_mx, snap_my,
                snap_vis, snap_gen)) {
            overlay_generation = snap_gen;
            overlay_visible = snap_vis;
            overlay_w = snap_w;
            overlay_h = snap_h;
            overlay_margin_x = snap_mx;
            overlay_margin_y = snap_my;
            if (snap_vis && snap_w > 0 && snap_h > 0 && !overlay_cpu_scratch.empty() &&
                overlay_staging_ptr != nullptr) {
                const u64 upload_bytes =
                    (std::min)(u64(overlay_cpu_scratch.size()), kOverlaySlotBytes);
                const u64 slot_offset = u64(overlay_upload_slot) * kOverlaySlotBytes;
                std::memcpy(overlay_staging_ptr + slot_offset, overlay_cpu_scratch.data(),
                            static_cast<std::size_t>(upload_bytes));
                const VkImageMemoryBarrier to_dst{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .oldLayout = overlay_image_initialized
                                     ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                     : VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *overlay_image,
                    .subresourceRange =
                        {
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0,
                            .levelCount = 1,
                            .baseArrayLayer = 0,
                            .layerCount = 1,
                        },
                };
                cmdbuf.PipelineBarrier(
                    overlay_image_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                              : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, {}, {}, {}, to_dst);
                const VkBufferImageCopy region{
                    .bufferOffset = slot_offset,
                    .bufferRowLength = snap_w,
                    .bufferImageHeight = snap_h,
                    .imageSubresource = MakeImageSubresourceLayers(),
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {snap_w, snap_h, 1},
                };
                cmdbuf.CopyBufferToImage(overlay_staging_buf, *overlay_image,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
                const VkImageMemoryBarrier to_sample{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *overlay_image,
                    .subresourceRange =
                        {
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0,
                            .levelCount = 1,
                            .baseArrayLayer = 0,
                            .layerCount = 1,
                        },
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, {}, {}, {},
                                       to_sample);
                overlay_image_initialized = true;
                overlay_upload_slot = (overlay_upload_slot + 1U) % kOverlaySlots;
            }
        }
    }

    const std::size_t sc_index = swapchain.GetImageIndex();
    const bool draw_overlay = overlay_enabled && overlay_visible && overlay_image_initialized &&
                              overlay_w > 0 && overlay_h > 0 && extent.width > 0 &&
                              extent.height > 0 && sc_index < overlay_framebuffers.size() &&
                              overlay_pipeline && overlay_render_pass;
    if (draw_overlay) {
        const VkImageMemoryBarrier to_color{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, {}, {}, {}, to_color);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               {}, {}, {}, post_barriers[1]);

        const u32 draw_w = (std::min)(overlay_w, extent.width);
        const u32 draw_h = (std::min)(overlay_h, extent.height);
        const s32 max_x = s32(extent.width - draw_w);
        const s32 max_y = s32(extent.height - draw_h);
        const s32 pos_x = (std::clamp)(max_x - overlay_margin_x, s32{0}, max_x);
        const s32 pos_y = (std::clamp)(overlay_margin_y, s32{0}, max_y);

        const VkRenderPassBeginInfo rp_bi{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = *overlay_render_pass,
            .framebuffer = *overlay_framebuffers[sc_index],
            .renderArea =
                {
                    .offset = {0, 0},
                    .extent = extent,
                },
            .clearValueCount = 0,
            .pClearValues = nullptr,
        };
        cmdbuf.BeginRenderPass(rp_bi, VK_SUBPASS_CONTENTS_INLINE);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *overlay_pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *overlay_pipeline_layout, 0,
                                  overlay_dset, {});
        const OverlayPushConstants push{
            .sx = float(draw_w) / float(kOverlayMaxW),
            .sy = float(draw_h) / float(kOverlayMaxH),
            .ox = 0.0f,
            .oy = 0.0f,
        };
        cmdbuf.PushConstants(*overlay_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, push);
        const VkViewport vp{
            .x = float(pos_x),
            .y = float(pos_y),
            .width = float(draw_w),
            .height = float(draw_h),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const VkRect2D scissor{
            .offset = {pos_x, pos_y},
            .extent = {draw_w, draw_h},
        };
        cmdbuf.SetViewport(0, vp);
        cmdbuf.SetScissor(0, scissor);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
    } else {
        // Transition swapchain image to PRESENT_SRC_KHR and frame->image to GENERAL with
        // BOTTOM_OF_PIPE_BIT / dstAccessMask=0 per Vulkan spec so subsequent NVN graphics submits
        // on the shared graphics queue are never stalled.
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, {},
                               {}, {}, post_barriers);
    }

    cmdbuf.End();

    const VkSemaphore present_semaphore = swapchain.CurrentPresentSemaphore();
    const VkSemaphore render_semaphore = swapchain.CurrentRenderSemaphore();
    const std::array wait_semaphores = {present_semaphore, *frame->render_ready};

    static constexpr std::array<VkPipelineStageFlags, 2> wait_stage_masks{
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
    };

    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 2U,
        .pWaitSemaphores = wait_semaphores.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = 1,
        .pCommandBuffers = cmdbuf.address(),
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &render_semaphore,
    };

    // Submit the image copy/blit to the swapchain
    const auto pm_sub0 = Pm122::Clock::now();
    {
#if SNAPRYU_DIAGNOSTICS
        QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::PresentCopy};
#endif
        std::scoped_lock submit_lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
        queue_trace.Acquired();
#endif
        switch (const VkResult result =
                    device.GetGraphicsQueue().Submit(submit_info, *frame->present_done)) {
        case VK_SUCCESS:
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
    }
    const auto pm_pres0 = Pm122::Clock::now();
    g_pm122.sub_max = (std::max)(g_pm122.sub_max, Pm122Ms(pm_sub0, pm_pres0));

    // Present
    // Count only accepted presentation requests, in both threaded and direct paths.
    // Retired/late frames and failed or out-of-date presents do not inflate FPS.
    const bool accepted = swapchain.Present(render_semaphore);
    g_pm122.pres_max = (std::max)(g_pm122.pres_max, Pm122Ms(pm_pres0, Pm122::Clock::now()));
    if (accepted) {
        (frame->generated ? generated_presents : original_presents)
            .fetch_add(1, std::memory_order_relaxed);
#if SNAPRYU_DIAGNOSTICS
        ReportPresentationSpacing(frame);
#endif
    }
}

#if SNAPRYU_DIAGNOSTICS
void PresentManager::ReportPresentationSpacing(const Frame* frame) {
    const auto now = std::chrono::steady_clock::now();
    if (perf_present_window.time_since_epoch().count() == 0) perf_present_window = now;
    const double requested_ms = double(frame->not_before_ns - perf_last_requested_ns) / 1e6;
    if (perf_last_generated && !frame->generated && requested_ms > 0.0) {
        const double gap_ms = std::chrono::duration<double, std::milli>(now - perf_last_present).count();
        ++perf_pairs;
        perf_pair_gap_ms += gap_ms;
        perf_requested_gap_ms += requested_ms;
        perf_compressed_pairs += gap_ms < requested_ms * 0.5;
    }
    perf_last_present = now;
    perf_last_requested_ns = frame->not_before_ns;
    perf_last_generated = frame->generated;
    if (std::chrono::duration<double>(now - perf_present_window).count() < 5.0) return;
    const double pairs = static_cast<double>(perf_pairs);
    LOG_INFO(Render_Vulkan, "SNAPRYU_PRESENT_SPACING generated_to_original_pairs={} "
        "requested_gap_avg_ms={:.3f} accepted_gap_avg_ms={:.3f} "
        "compressed_below_half_requested={} scanout_verified=false",
        perf_pairs, perf_pairs ? perf_requested_gap_ms / pairs : 0.0,
        perf_pairs ? perf_pair_gap_ms / pairs : 0.0, perf_compressed_pairs);
    perf_present_window = now;
    perf_pairs = perf_compressed_pairs = 0;
    perf_pair_gap_ms = perf_requested_gap_ms = 0.0;
}
#endif

} // namespace Vulkan
