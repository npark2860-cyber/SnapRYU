// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/oot_longshot.h"
#include "common/settings.h"
#include "video_core/host_shaders/vulkan_fidelityfx_fsr_vert_spv.h"
#include "video_core/host_shaders/vulkan_npu_quicksr_pack_comp_spv.h"
#include "video_core/host_shaders/vulkan_oot_sharp_frag_spv.h"
#include "video_core/host_shaders/vulkan_npu_quicksr_present_frag_spv.h"
#include "video_core/nvn/nvn_shader_bridge.h"
#include "video_core/renderer_vulkan/present/quicksr_npu.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

std::atomic<u64> g_last_inframe_quicksr_ns{0};

u64 NowSteadyNs() noexcept {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

// Only the profiled game's unscaled NVN2 images have these byte layouts. Preserve
// the shader path for resampling, AA intermediates and other titles or drivers.
bool OotSharpTransfer(const Device& device, QuickSrDetail::Preset preset) {
    return preset == QuickSrDetail::Preset::Sharp &&
           device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP &&
           Common::OotLongshot::GpuActive(Settings::GetCurrentProgramID());
}

// The compute pack path can return RGB data from the previous use of a slot on
// X1-85. Copy the current source in the same command buffer and use the existing
// Finish / NVN2 split fence before reading it. No extra queue submission.
void CopyOotSharpInput(vk::CommandBuffer cmd, VkImage image, VkBuffer dst, VkExtent2D size) {
    const VkMemoryBarrier source{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, source);
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {size.width, size.height, 1},
    };
    cmd.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_GENERAL, dst, region);
    const VkMemoryBarrier host{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT,
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, host);
}

// In-place RGBA8 / RGB9E5 -> NHWC RGB8. Read all four source bytes before
// compacting each pixel. The NPU still binds exactly three bytes per pixel.
void PackOotSharpInput(u8* data, size_t pixels, bool hdr) {
    if (!hdr) {
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 16 <= pixels; i += 16) {
            const auto rgba = vld4q_u8(data + 4 * i);
            const uint8x16x3_t rgb{{rgba.val[0], rgba.val[1], rgba.val[2]}};
            vst3q_u8(data + 3 * i, rgb);
        }
#endif
        for (; i < pixels; ++i) {
            const auto r = data[4 * i], g = data[4 * i + 1], b = data[4 * i + 2];
            data[3 * i] = r;
            data[3 * i + 1] = g;
            data[3 * i + 2] = b;
        }
        return;
    }

    // Each RGB9E5 component is mantissa * 2^(exponent - 24). Apply the
    // vulkan_npu_quicksr_pack.comp HDR curve once per possible component.
    static const auto rgb9e5 = [] {
        std::array<u8, 32 * 512> table{};
        for (u32 i = 0; i < table.size(); ++i) {
            const f32 x = std::ldexp(static_cast<f32>(i & 511u), static_cast<int>(i >> 9) - 24);
            table[i] = static_cast<u8>(255.0f * std::sqrt(x / (1.0f + x)) + 0.5f);
        }
        return table;
    }();
    for (size_t i = 0; i < pixels; ++i) {
        u32 pixel;
        std::memcpy(&pixel, data + i * 4, sizeof(pixel));
        const auto row = rgb9e5.data() + (pixel >> 27) * 512;
        data[3 * i] = row[pixel & 511u];
        data[3 * i + 1] = row[(pixel >> 9) & 511u];
        data[3 * i + 2] = row[(pixel >> 18) & 511u];
    }
}

struct PackPushConstants {
    f32 crop_offset_x;
    f32 crop_offset_y;
    f32 crop_scale_x;
    f32 crop_scale_y;
    u32 dst_w;
    u32 dst_h;
    u32 hdr_mode;
    u32 pad1;
};
static_assert(sizeof(PackPushConstants) == 32);

struct PresentPushConstants {
    f32 crop_offset_x;
    f32 crop_offset_y;
    f32 crop_scale_x;
    f32 crop_scale_y;
    u32 hr_w;
    u32 hr_h;
    u32 out_w;
    u32 out_h;
    f32 rcas_sharpness;
    f32 ssaa_blend;
    u32 exact_1to1;
    u32 bypass_npu;
    u32 frame_index;
    u32 flags;
};
static_assert(sizeof(PresentPushConstants) == 56);

vk::Buffer CreateQuickSrStorageBuffer(MemoryAllocator& allocator, VkDeviceSize size,
                                      MemoryUsage usage) {
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    return allocator.CreateBuffer(ci, usage);
}

u32 ReadMaxInputHeightCap() noexcept {
    if (const char* env = std::getenv("SNAPRYU_QUICKSR_MAX_RES"); env && *env) {
        const int v = std::atoi(env);
        if (v >= 360 && v <= 1080) {
            return static_cast<u32>(v);
        }
    }
    return 900u;
}

} // namespace

VkExtent2D QuickSrNpu::ChooseInputBucket(u32 src_w, u32 src_h) noexcept {
    const u32 max_h = ReadMaxInputHeightCap();
    const u32 safe_w = std::max(src_w, 64u);
    const u32 safe_h = std::max(src_h, 64u);
    const f32 aspect = static_cast<f32>(safe_w) / static_cast<f32>(safe_h);

    // Canonical 16:9 buckets (all widths divisible by 4 for coalesced 4-pixel GPU pack quads).
    // Prevents QNN context recompile thrash from Switch dynamic-resolution +/-8px jitter.
    if (std::abs(aspect - (16.0f / 9.0f)) < 0.14f) {
        if (safe_h <= 384u || max_h <= 384u) {
            return {640u, 360u};
        }
        if (safe_h <= 500u || max_h <= 500u) {
            return {856u, 480u};
        }
        if (safe_h <= 580u || max_h <= 580u) {
            return {960u, 540u};
        }
        if (safe_h <= 760u || max_h <= 760u) {
            return {1280u, 720u};
        }
        return {1600u, 900u};
    }

    // Non-16:9 aspect (e.g., 4:3, 16:10, 21:9): snap height to 64px grid and width to multiple of 4.
    const u32 clamped_h = std::clamp(((safe_h + 32u) / 64u) * 64u, 360u, max_h);
    const u32 raw_w = static_cast<u32>(std::round(static_cast<f32>(clamped_h) * aspect));
    const u32 aligned_w = std::clamp(((raw_w + 2u) / 4u) * 4u, 480u, 1600u);
    return {aligned_w, clamped_h};
}

void QuickSrNpu::MarkActiveInGamePass() noexcept {
    g_last_inframe_quicksr_ns.store(NowSteadyNs(), std::memory_order_relaxed);
}

bool QuickSrNpu::WasActiveInGamePassRecently() noexcept {
    const u64 last = g_last_inframe_quicksr_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        return false;
    }
    const u64 now = NowSteadyNs();
    return now >= last && (now - last) < 500'000'000ULL;
}

bool QuickSrNpu::IsLinearHdrFormat(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R16G16B16_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
        return true;
    default:
        return false;
    }
}

// A FastRPC allocation is the only backing of each imported VkBuffer. No
// staging image, mapped VMA alias or CPU pixel loop is used on this path.
struct QuickSrNpu::SharedRing {
    using Runtime = QuickSrDetail::PcHexagonQuickSrRuntime;
    struct Buffer {
        VkBuffer handle{};
        VkDeviceMemory memory{};
        u8* data{};
    };
    const Device& device;
    std::array<Buffer, kRingSize> inputs{}, outputs{};
    std::unique_ptr<Runtime> retired_owner;
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
    struct Draw {
        PFN_vkCmdBeginRendering begin;
        PFN_vkCmdEndRendering end;
        VkPipeline pipe;
        VkPipelineLayout layout;
        void Pack(vk::CommandBuffer cmd, VkDescriptorSet set, const PackPushConstants& pc) const {
            const VkExtent2D size{pc.dst_w / 4, pc.dst_h};
            const VkRect2D bounds{{}, size};
            const VkViewport vp{0, 0, float(size.width), float(size.height), 0, 1};
            const VkRenderingInfo ri{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                     .renderArea = bounds, .layerCount = 1};
            const VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, before);
            begin(*cmd, &ri);
            cmd.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            cmd.SetViewport(0, vp);
            cmd.SetScissor(0, bounds);
            cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, set, {});
            cmd.PushConstants(layout, VK_SHADER_STAGE_FRAGMENT_BIT, pc);
            cmd.Draw(3, 1, 0, 0);
            end(*cmd);
            const VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                VK_PIPELINE_STAGE_HOST_BIT, 0, host);
        }
    } draw{};
    size_t stamp_count{};
    u32 generation{};
    u32 accepted{};
    u32 stale{};
    explicit SharedRing(const Device& dev) : device{dev} {}

    ~SharedRing() {
        const auto& api = device.GetDispatchLoader();
        const VkDevice dev = *device.GetLogical();
        for (auto* buffers : {&inputs, &outputs}) {
            for (auto& b : *buffers) {
                if (b.handle) api.vkDestroyBuffer(dev, b.handle, nullptr);
                if (b.memory) api.vkFreeMemory(dev, b.memory, nullptr);
            }
        }
        // retired_owner (and its ORT allocations) is destroyed after this body.
    }

    bool Create(Runtime& runtime, VkExtent2D size) {
        const auto& api = device.GetDispatchLoader();
        const VkDevice dev = *device.GetLogical();
        if (!device.GetLoadedExtensions().contains(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) ||
            !api.vkGetDeviceProcAddr) return false;
        auto host_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            api.vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
        if (!host_props) return false;
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ext};
        device.GetPhysical().GetProperties2(props);
        const VkDeviceSize align = ext.minImportedHostPointerAlignment;
        if (!align || (align & (align - 1)) || !size.width || (size.width % 4) || !size.height)
            return false;
        const auto mp = device.GetPhysical().GetMemoryProperties(nullptr).memoryProperties;
        constexpr auto flag = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        const VkExternalMemoryBufferCreateInfo external{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, flag};
        stamp_count = size_t(Common::DivCeil(size.width, 64u)) * Common::DivCeil(size.height, 16u);
        auto create = [&](Buffer& b, size_t index, VkDeviceSize length) {
            if (!length || length > props.properties.limits.maxStorageBufferRange) return false;
            const VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external, 0, length,
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (api.vkCreateBuffer(dev, &ci, nullptr, &b.handle) != VK_SUCCESS) return false;
            VkMemoryRequirements req{};
            api.vkGetBufferMemoryRequirements(dev, b.handle, &req);
            if (!req.size || req.size > UINT64_MAX - (align - 1)) return false;
            const VkDeviceSize bytes = (req.size + align - 1) & ~(align - 1);
            b.data = runtime.AllocateOotTensor(index, bytes);
            if (!b.data || reinterpret_cast<uintptr_t>(b.data) % align) return false;
            VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            if (host_props(dev, flag, b.data, &host) != VK_SUCCESS) return false;
            constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for (u32 k = 0; k < mp.memoryTypeCount; ++k) {
                if (!(host.memoryTypeBits & req.memoryTypeBits & (1u << k)) ||
                    (mp.memoryTypes[k].propertyFlags & flags) != flags) continue;
                const VkImportMemoryHostPointerInfoEXT import{
                    VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr, flag, b.data};
                const VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &import, bytes, k};
                if (api.vkAllocateMemory(dev, &ai, nullptr, &b.memory) != VK_SUCCESS) continue;
                return api.vkBindBufferMemory(dev, b.handle, b.memory, 0) == VK_SUCCESS;
            }
            return false;
        };
        for (size_t i = 0; i < kRingSize; ++i) {
            if (!create(inputs[i], i*2, runtime.InputBytes() + stamp_count * sizeof(u32)) ||
                !create(outputs[i], i*2+1, runtime.OutputBytes() + 16)) return false;
            std::memset(inputs[i].data + runtime.InputBytes(), 0, stamp_count * sizeof(u32));
            std::memset(outputs[i].data + runtime.OutputBytes(), 0, 16);
        }
        return true;
    }

    u32 Next() {
        if (!++generation) ++generation;
        return generation;
    }
    bool Current(size_t slot, size_t bytes) {
        const auto* tags = reinterpret_cast<const u32*>(inputs[slot].data + bytes);
        if (!std::all_of(tags, tags + stamp_count, [this](u32 value){ return value == generation; })) {
            if (++stale <= 4 || stale % 100 == 0)
                LOG_WARNING(Render_Vulkan, "OoT R19 rejected stale GPU pack {} slot {} generation {}",
                            stale, slot, generation);
            return false;
        }
        if (++accepted == 1 || accepted % 300 == 0)
            LOG_INFO(Render_Vulkan, "OoT R19 shared GPU pack {} accepted, {} stale, {} stamps",
                     accepted, stale, stamp_count);
        return true;
    }
};

void QuickSrNpu::PrepareSharedRing(const Device& device) {
    if (!m_oot_sharp_transfer || m_shared_checked || !m_runtime ||
        m_runtime->State() != QuickSrDetail::RuntimeState::Ready) return;
    m_shared_checked = true;
    const char* enabled = std::getenv("SNAPRYU_OOT_ZERO_COPY");
    if ((!enabled || enabled[0] != '0') && OotSharpTransfer(device, m_preset)) {
        try {
            auto ring = std::make_unique<SharedRing>(device);
            if (m_cmd_begin_rendering && m_cmd_end_rendering && ring->Create(*m_runtime, m_lr_extent)) {
                // Reuse the present descriptor layout, with a separate set for the input.
                const VkDescriptorPoolSize sizes[] = {
                    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kDescRingSize},
                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kDescRingSize}};
                ring->pool = device.GetLogical().CreateDescriptorPool(VkDescriptorPoolCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    .maxSets = kDescRingSize, .poolSizeCount = 2, .pPoolSizes = sizes});
                const std::vector<VkDescriptorSetLayout> layouts(kDescRingSize, *m_present_layout);
                ring->sets = CreateWrappedDescriptorSets(ring->pool, layouts);
                ring->draw = {m_cmd_begin_rendering, m_cmd_end_rendering,
                              GetOrCreateDynamicPipeline(device, VK_FORMAT_UNDEFINED),
                              *m_present_pipe_layout};
                m_shared_ring = std::move(ring);
                LOG_INFO(Render_Vulkan, "OoT R19 Sharp {}x{}: QnnHtpShared Vulkan imports 3+3, {}",
                         m_lr_extent.width, m_lr_extent.height, m_external_mode ? "NVN2" : "present");
                return;
            }
        } catch (const std::exception& e) {
            LOG_WARNING(Render_Vulkan, "OoT R19 HTP shared import unavailable: {}", e.what());
        }
        m_runtime->DropOotAllocations();
        LOG_WARNING(Render_Vulkan, "OoT R19 Sharp: using R18 input conversion");
    }
    if (!m_in_ring[0]) AllocateLegacyRing();
}

QuickSrNpu::QuickSrNpu(const Device& device, MemoryAllocator& memory_allocator, size_t image_count,
                       VkExtent2D target_extent, QuickSrDetail::Preset preset, bool external_mode)
    : m_memory_allocator{memory_allocator}, m_image_count{std::max<size_t>(image_count, 1)},
      m_out_extent{std::max(target_extent.width, 64u), std::max(target_extent.height, 64u)},
      m_preset{preset}, m_external_mode{external_mode} {
    InitializePipelines(device);
    if (!m_external_mode) {
        InitializeOutputTargets(device);
    }
    LOG_INFO(Render_Vulkan, "QuickSR NPU pass initialized ({}): preset={}, output={}x{}, images={}",
             m_external_mode ? "in-frame NDSR/DLSS" : "present", QuickSrDetail::PresetTag(m_preset),
             m_out_extent.width, m_out_extent.height, m_image_count);
}

QuickSrNpu::~QuickSrNpu() {
    m_shared_ring.reset();
    m_runtime.reset();
}

bool QuickSrNpu::CanServe(size_t image_count, VkExtent2D target_extent,
                          QuickSrDetail::Preset preset) const noexcept {
    if (preset != m_preset || image_count > m_image_count) {
        return false;
    }
    if (target_extent.width != m_out_extent.width || target_extent.height != m_out_extent.height) {
        return false;
    }
    if (m_runtime && m_runtime->PerfMode() != NpuShared::SelectPcHtpPerfMode()) {
        return false;
    }
    return true;
}

bool QuickSrNpu::IsNpuActive() const noexcept {
    return m_runtime && m_runtime->State() == QuickSrDetail::RuntimeState::Ready;
}

void QuickSrNpu::InitializePipelines(const Device& device) {
    m_linear_sampler = CreateBilinearSampler(device);
    m_pack_shader = BuildShader(device, VULKAN_NPU_QUICKSR_PACK_COMP_SPV);
    m_vert_shader = BuildShader(device, VULKAN_FIDELITYFX_FSR_VERT_SPV);
    m_present_shader = BuildShader(device, VULKAN_NPU_QUICKSR_PRESENT_FRAG_SPV);

    const std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<u32>(kDescRingSize * 2)},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<u32>(kDescRingSize * 2)},
    }};
    m_descriptor_pool = device.GetLogical().CreateDescriptorPool(VkDescriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = static_cast<u32>(kDescRingSize * 2),
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });

    const std::array<VkDescriptorSetLayoutBinding, 2> pack_bindings{{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    m_pack_layout = device.GetLogical().CreateDescriptorSetLayout(VkDescriptorSetLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<u32>(pack_bindings.size()),
        .pBindings = pack_bindings.data(),
    });

    const std::array<VkDescriptorSetLayoutBinding, 2> present_bindings{{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    }};
    m_present_layout =
        device.GetLogical().CreateDescriptorSetLayout(VkDescriptorSetLayoutCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = static_cast<u32>(present_bindings.size()),
            .pBindings = present_bindings.data(),
        });

    const std::vector<VkDescriptorSetLayout> pack_layouts(kDescRingSize, *m_pack_layout);
    const std::vector<VkDescriptorSetLayout> present_layouts(kDescRingSize, *m_present_layout);
    m_pack_sets = CreateWrappedDescriptorSets(m_descriptor_pool, pack_layouts);
    m_present_sets = CreateWrappedDescriptorSets(m_descriptor_pool, present_layouts);

    const VkPushConstantRange pack_pc_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PackPushConstants),
    };
    m_pack_pipe_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = m_pack_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pack_pc_range,
    });

    const VkComputePipelineCreateInfo pack_ci{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = *m_pack_shader,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
        .layout = *m_pack_pipe_layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    };
    m_pack_pipeline = device.GetLogical().CreateComputePipeline(pack_ci);

    m_present_renderpass = CreateWrappedRenderPass(device, VK_FORMAT_R8G8B8A8_UNORM);

    const VkPushConstantRange present_pc_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PresentPushConstants),
    };
    m_present_pipe_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = m_present_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &present_pc_range,
    });

    m_present_pipeline = CreateWrappedPipeline(device, m_present_renderpass, m_present_pipe_layout,
                                               std::tie(m_vert_shader, m_present_shader));

    if (const auto gdpa = device.GetDispatchLoader().vkGetDeviceProcAddr) {
        const VkDevice vk_dev = *device.GetLogical();
        m_cmd_begin_rendering =
            reinterpret_cast<PFN_vkCmdBeginRendering>(gdpa(vk_dev, "vkCmdBeginRendering"));
        m_cmd_end_rendering =
            reinterpret_cast<PFN_vkCmdEndRendering>(gdpa(vk_dev, "vkCmdEndRendering"));
        if (!m_cmd_begin_rendering || !m_cmd_end_rendering) {
            m_cmd_begin_rendering =
                reinterpret_cast<PFN_vkCmdBeginRendering>(gdpa(vk_dev, "vkCmdBeginRenderingKHR"));
            m_cmd_end_rendering =
                reinterpret_cast<PFN_vkCmdEndRendering>(gdpa(vk_dev, "vkCmdEndRenderingKHR"));
        }
    }
}

void QuickSrNpu::InitializeOutputTargets(const Device& device) {
    m_targets.resize(m_image_count);
    for (auto& target : m_targets) {
        target.image = CreateWrappedImage(m_memory_allocator, m_out_extent,
                                          VK_FORMAT_R8G8B8A8_UNORM);
        target.image_view =
            CreateWrappedImageView(device, target.image, VK_FORMAT_R8G8B8A8_UNORM);
        target.framebuffer = CreateWrappedFramebuffer(device, m_present_renderpass,
                                                      target.image_view, m_out_extent);
        target.initialized = false;
    }
}

VkPipeline QuickSrNpu::GetOrCreateDynamicPipeline(const Device& device, VkFormat color_format) {
    if (const auto it = m_dyn_pipelines.find(color_format); it != m_dyn_pipelines.end()) {
        return *it->second;
    }
    // The Sharp pack draw has no attachment. It writes the HTP tensor via an SSBO.
    const bool pack = color_format == VK_FORMAT_UNDEFINED;
    vk::ShaderModule writer;
    if (pack) writer = BuildShader(device, VULKAN_OOT_SHARP_FRAG_SPV);
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = *m_vert_shader,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = pack ? *writer : *m_present_shader,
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
    const VkPipelineMultisampleStateCreateInfo multisampling{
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
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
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
        .attachmentCount = pack ? 0u : 1u,
        .pAttachments = pack ? nullptr : &blend_att,
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
    };
    const std::array<VkDynamicState, 2> dyn_states{VK_DYNAMIC_STATE_VIEWPORT,
                                                   VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dyn_states.size()),
        .pDynamicStates = dyn_states.data(),
    };
    const VkPipelineRenderingCreateInfo rendering_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .pNext = nullptr,
        .viewMask = 0,
        .colorAttachmentCount = pack ? 0u : 1u,
        .pColorAttachmentFormats = pack ? nullptr : &color_format,
        .depthAttachmentFormat = VK_FORMAT_UNDEFINED,
        .stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
    };
    const VkGraphicsPipelineCreateInfo pipe_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering_ci,
        .flags = 0,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic_state,
        .layout = *m_present_pipe_layout,
        .renderPass = VK_NULL_HANDLE,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    };
    vk::Pipeline pipe = device.GetLogical().CreateGraphicsPipeline(pipe_ci);
    const VkPipeline raw = *pipe;
    m_dyn_pipelines.emplace(color_format, std::move(pipe));
    return raw;
}

void QuickSrNpu::EnsureExternalFallbackTarget(const Device& device, VkExtent2D extent, bool hdr) {
    const VkFormat fmt = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    if (m_ext_fb_image && m_ext_fb_extent.width == extent.width &&
        m_ext_fb_extent.height == extent.height && m_ext_fb_format == fmt) {
        return;
    }
    if (m_ext_fb_image) {
        device.GetLogical().WaitIdle();
    }
    if (m_ext_fb_format != fmt || !m_ext_fb_renderpass) {
        m_ext_fb_renderpass = CreateWrappedRenderPass(device, fmt);
        m_ext_fb_pipeline = CreateWrappedPipeline(device, m_ext_fb_renderpass,
                                                  m_present_pipe_layout,
                                                  std::tie(m_vert_shader, m_present_shader));
    }
    const VkImageCreateInfo img_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    m_ext_fb_image = m_memory_allocator.CreateImage(img_ci);
    m_ext_fb_view = CreateWrappedImageView(device, m_ext_fb_image, fmt);
    m_ext_fb_framebuffer =
        CreateWrappedFramebuffer(device, m_ext_fb_renderpass, m_ext_fb_view, extent);
    m_ext_fb_extent = extent;
    m_ext_fb_format = fmt;
    m_ext_fb_initialized = false;
}

void QuickSrNpu::PackTransferredInput(u8* data, bool hdr) {
    PackOotSharpInput(data, m_in_bytes / 3u, hdr);
    if (!m_oot_transfer_logged) {
        LOG_INFO(Render_Vulkan, "OoT R19 QuickSR Sharp: {} direct input {}x{} ({})",
                 m_external_mode ? "NVN2" : "present", m_lr_extent.width, m_lr_extent.height,
                 hdr ? "RGB9E5" : "RGBA8");
        m_oot_transfer_logged = true;
    }
}

void QuickSrNpu::RebuildNpuBuffers(const Device& device, VkExtent2D lr_extent, bool defer_retire) {
    if (m_shared_ring) {
        if (defer_retire) {
            if (m_retired_shared.size() >= 2) {
                device.GetLogical().WaitIdle();
                m_retired_shared.clear();
            }
            m_shared_ring->retired_owner = std::move(m_runtime);
            m_retired_shared.push_back(std::move(m_shared_ring));
        } else {
            device.GetLogical().WaitIdle();
            m_shared_ring.reset();
        }
    }
    m_shared_checked = false;
    const bool had_buffers = static_cast<bool>(m_in_ring[0]);
    if (had_buffers) {
        if (defer_retire) {
            if (m_retired_buffers.size() > 18) {
                device.GetLogical().WaitIdle();
                m_retired_buffers.clear();
            }
            for (size_t i = 0; i < kRingSize; ++i) {
                if (m_in_ring[i]) {
                    m_retired_buffers.push_back(std::move(m_in_ring[i]));
                }
                if (m_out_ring[i]) {
                    m_retired_buffers.push_back(std::move(m_out_ring[i]));
                }
            }
        } else {
            device.GetLogical().WaitIdle();
        }
    }
    m_runtime.reset();

    m_lr_extent = lr_extent;
    m_hr_extent = {lr_extent.width * 2u, lr_extent.height * 2u};
    m_in_bytes = static_cast<size_t>(m_lr_extent.width) * m_lr_extent.height * 3u;
    m_out_bytes = static_cast<size_t>(m_hr_extent.width) * m_hr_extent.height * 3u;

    m_oot_sharp_transfer = OotSharpTransfer(device, m_preset);
    m_oot_transfer_logged = false;
    if (!m_external_mode || !m_oot_sharp_transfer) AllocateLegacyRing();
    m_ring_idx = 0;

    m_runtime = std::make_unique<QuickSrDetail::PcHexagonQuickSrRuntime>(
        m_preset, m_lr_extent.width, m_lr_extent.height, m_oot_sharp_transfer);
}

void QuickSrNpu::AllocateLegacyRing() {
    const size_t input_size = m_oot_sharp_transfer ? (m_in_bytes / 3u) * 4u : m_in_bytes;

    // Pad output SSBO by +16 bytes so branchless 2-pixel/3-pixel word loads at the right/bottom
    // edge in vulkan_npu_quicksr_present.frag are always strictly in-bounds.
    for (size_t i = 0; i < kRingSize; ++i) {
        m_in_ring[i] =
            CreateQuickSrStorageBuffer(m_memory_allocator, input_size, MemoryUsage::Download);
        m_out_ring[i] =
            CreateQuickSrStorageBuffer(m_memory_allocator, m_out_bytes + 16u, MemoryUsage::Upload);
        if (!m_out_ring[i].Mapped().empty()) {
            std::memset(m_out_ring[i].Mapped().data(), 0, m_out_bytes + 16u);
            m_out_ring[i].Flush();
        }
    }
}

VkImageView QuickSrNpu::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                             VkImage source_image, VkImageView source_image_view,
                             VkExtent2D input_image_extent,
                             const Common::Rectangle<f32>& crop_rect, bool nvn_rgba8) {
    const f32 crop_off_x = (std::min)(crop_rect.left, crop_rect.right);
    const f32 crop_off_y = (std::min)(crop_rect.top, crop_rect.bottom);
    const f32 crop_sc_x = std::max(std::abs(crop_rect.right - crop_rect.left), 1e-4f);
    const f32 crop_sc_y = std::max(std::abs(crop_rect.bottom - crop_rect.top), 1e-4f);

    const u32 src_w =
        static_cast<u32>(std::round(crop_sc_x * static_cast<f32>(input_image_extent.width)));
    const u32 src_h =
        static_cast<u32>(std::round(crop_sc_y * static_cast<f32>(input_image_extent.height)));
    const VkExtent2D desired = ChooseInputBucket(src_w, src_h);

    if (m_lr_extent.width == 0 || m_lr_extent.height == 0) {
        scheduler.Finish();
        RebuildNpuBuffers(device, desired);
        m_pending_bucket = desired;
        m_pending_bucket_frames = 0;
    } else if (desired.width != m_lr_extent.width || desired.height != m_lr_extent.height) {
        if (desired.width == m_pending_bucket.width && desired.height == m_pending_bucket.height) {
            if (++m_pending_bucket_frames >= 15u) {
                scheduler.Finish();
                RebuildNpuBuffers(device, desired);
                m_pending_bucket_frames = 0;
            }
        } else {
            m_pending_bucket = desired;
            m_pending_bucket_frames = 1;
        }
    } else {
        m_pending_bucket = desired;
        m_pending_bucket_frames = 0;
    }

    PrepareSharedRing(device);
    const bool direct = static_cast<bool>(m_shared_ring);
    const size_t slot = m_ring_idx;
    m_ring_idx = (m_ring_idx + 1u) % kRingSize;

    const size_t d_idx = m_desc_idx;
    m_desc_idx = (m_desc_idx + 1u) % kDescRingSize;

    auto& target = m_targets[image_index % m_targets.size()];
    const VkImage out_image = *target.image;
    const bool out_was_init = target.initialized;
    target.initialized = true;

    const VkDescriptorSet pack_ds = direct ? m_shared_ring->sets[d_idx] : m_pack_sets[d_idx];
    const VkDescriptorSet present_ds = m_present_sets[d_idx];

    const VkDescriptorImageInfo src_img_info{*m_linear_sampler, source_image_view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo in_buf_info{
        direct ? m_shared_ring->inputs[slot].handle : *m_in_ring[slot], 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo out_buf_info{
        direct ? m_shared_ring->outputs[slot].handle : *m_out_ring[slot], 0, VK_WHOLE_SIZE};

    const std::array<VkWriteDescriptorSet, 4> writes{{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pack_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_img_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pack_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &in_buf_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, present_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_img_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, present_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &out_buf_info, nullptr},
    }};
    device.GetLogical().UpdateDescriptorSets(writes, {});

    bool use_npu = false;
    if (m_runtime && m_runtime->State() == QuickSrDetail::RuntimeState::Ready) {
        const PackPushConstants pack_pc{
            .crop_offset_x = crop_off_x,
            .crop_offset_y = crop_off_y,
            .crop_scale_x = crop_sc_x,
            .crop_scale_y = crop_sc_y,
            .dst_w = m_lr_extent.width,
            .dst_h = m_lr_extent.height,
            .hdr_mode = 0u,
            .pad1 = direct ? m_shared_ring->Next() : 0u,
        };
        const bool transfer = !direct && m_oot_sharp_transfer && nvn_rgba8 &&
                              input_image_extent.width == m_lr_extent.width &&
                              input_image_extent.height == m_lr_extent.height &&
                              crop_off_x == 0.0f && crop_off_y == 0.0f &&
                              crop_sc_x == 1.0f && crop_sc_y == 1.0f;
        const VkBuffer input = in_buf_info.buffer;
        const auto draw = direct ? m_shared_ring->draw : SharedRing::Draw{};
        const VkPipeline pack_pipe = *m_pack_pipeline;
        const VkPipelineLayout pack_pl = *m_pack_pipe_layout;
        const u32 groups_x = Common::DivCeil(m_lr_extent.width >> 2u, 16u);
        const u32 groups_y = Common::DivCeil(m_lr_extent.height, 16u);

        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.InvalidateState();
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
            if (direct) {
                draw.Pack(cmdbuf, pack_ds, pack_pc);
                return;
            }
            if (transfer) {
                CopyOotSharpInput(cmdbuf, source_image, input, input_image_extent);
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pack_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, pack_pl, 0, pack_ds, {});
            cmdbuf.PushConstants(pack_pl, VK_SHADER_STAGE_COMPUTE_BIT, pack_pc);
            cmdbuf.Dispatch(groups_x, groups_y, 1u);
            const VkMemoryBarrier host_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                   0, host_bar);
        });
        scheduler.Finish();

        if (!direct) m_in_ring[slot].Invalidate();
        const auto in_map = direct ? std::span<u8>{m_shared_ring->inputs[slot].data, m_in_bytes}
                                   : m_in_ring[slot].Mapped();
        const auto out_map = direct ? std::span<u8>{m_shared_ring->outputs[slot].data, m_out_bytes}
                                    : m_out_ring[slot].Mapped();
        if (in_map.size() >= m_in_bytes && out_map.size() >= m_out_bytes &&
            (!direct || m_shared_ring->Current(slot, m_in_bytes))) {
            if (transfer) {
                PackTransferredInput(in_map.data(), false);
                m_in_ring[slot].Flush();
            }
            use_npu = m_runtime->RunInto(in_map.data(), m_in_bytes, out_map.data(), m_out_bytes);
            if (use_npu) {
                if (!direct) m_out_ring[slot].Flush();
            }
        }
    }

    // Reuse SnapRYU's existing sharpening slider (default 25 -> 0.25 subtle RCAS, 100+ -> 1.0 max).
    const f32 rcas_sharpness =
        std::clamp(static_cast<f32>(Settings::values.fsr_sharpening_slider.GetValue()) / 100.0f,
                   0.0f, 1.0f);
    const bool exact_1to1 =
        (m_hr_extent.width == m_out_extent.width && m_hr_extent.height == m_out_extent.height);
    const f32 down_ratio = static_cast<f32>(m_hr_extent.height) /
                           static_cast<f32>(std::max(m_out_extent.height, 1u));
    const f32 ssaa_blend =
        down_ratio > 1.05f ? std::clamp((down_ratio - 1.0f) * 0.30f, 0.08f, 0.22f) : 0.0f;

    const PresentPushConstants present_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .hr_w = m_hr_extent.width,
        .hr_h = m_hr_extent.height,
        .out_w = m_out_extent.width,
        .out_h = m_out_extent.height,
        .rcas_sharpness = rcas_sharpness,
        .ssaa_blend = ssaa_blend,
        .exact_1to1 = exact_1to1 ? 1u : 0u,
        .bypass_npu = use_npu ? 0u : 1u,
        .frame_index = m_frame_counter++,
        .flags = 0u,
    };

    const VkPipeline present_pipe = *m_present_pipeline;
    const VkPipelineLayout present_pl = *m_present_pipe_layout;
    const VkRenderPass rp = *m_present_renderpass;
    const VkFramebuffer fb = *target.framebuffer;
    const VkExtent2D out_ext = m_out_extent;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.InvalidateState();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (!use_npu) {
            TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
        } else {
            const VkMemoryBarrier npu_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, npu_bar);
        }
        TransitionImageLayout(cmdbuf, out_image, VK_IMAGE_LAYOUT_GENERAL,
                              out_was_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED);
        BeginRenderPass(cmdbuf, rp, fb, out_ext);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, present_pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, present_pl, 0, present_ds, {});
        cmdbuf.PushConstants(present_pl, VK_SHADER_STAGE_FRAGMENT_BIT, present_pc);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
        TransitionImageLayout(cmdbuf, out_image, VK_IMAGE_LAYOUT_GENERAL);
    });
    scheduler.InvalidateState();

    return *target.image_view;
}

bool QuickSrNpu::RecordExternalPack(const Device& device, VkCommandBuffer raw_cmdbuf,
                                    const nvn_eden_dlss_params& params) {
    m_ext_pending_valid = false;
    if (!raw_cmdbuf || !params.color_view || !params.out_image || params.color_w == 0 ||
        params.color_h == 0 || params.out_w == 0 || params.out_h == 0) {
        return false;
    }

    const u32 src_w = (params.rect[2] >= params.rect[0])
                          ? (params.rect[2] - params.rect[0] + 1u)
                          : params.color_w;
    const u32 src_h = (params.rect[3] >= params.rect[1])
                          ? (params.rect[3] - params.rect[1] + 1u)
                          : params.color_h;
    const VkExtent2D desired = ChooseInputBucket(src_w, src_h);

    if (m_lr_extent.width == 0 || m_lr_extent.height == 0) {
        RebuildNpuBuffers(device, desired, true);
        m_pending_bucket = desired;
        m_pending_bucket_frames = 0;
    } else if (desired.width != m_lr_extent.width || desired.height != m_lr_extent.height) {
        if (desired.width == m_pending_bucket.width && desired.height == m_pending_bucket.height) {
            if (++m_pending_bucket_frames >= 15u) {
                RebuildNpuBuffers(device, desired, true);
                m_pending_bucket_frames = 0;
            }
        } else {
            m_pending_bucket = desired;
            m_pending_bucket_frames = 1;
        }
    } else {
        m_pending_bucket = desired;
        m_pending_bucket_frames = 0;
    }

    // While QNN HTP context is compiling/loading on background thread, return false cleanly
    // so the NVN2 caller falls back to GSR1 without stalling the command buffer.
    if (!m_runtime || m_runtime->State() != QuickSrDetail::RuntimeState::Ready) {
        return false;
    }

    PrepareSharedRing(device);
    const bool direct = static_cast<bool>(m_shared_ring);
    const size_t slot = m_ring_idx;
    m_ring_idx = (m_ring_idx + 1u) % kRingSize;
    const size_t d_idx = m_desc_idx;
    m_desc_idx = (m_desc_idx + 1u) % kDescRingSize;

    const auto src_view = reinterpret_cast<VkImageView>(params.color_view);
    const VkFormat in_fmt = static_cast<VkFormat>(params.mv_base[0]);
    const VkFormat out_fmt = static_cast<VkFormat>(params.out_vk_format);
    const bool hdr_mode = IsLinearHdrFormat(in_fmt) || IsLinearHdrFormat(out_fmt);
    const bool square_out = (params.reset & 2u) != 0u;

    const VkDescriptorSet pack_ds = direct ? m_shared_ring->sets[d_idx] : m_pack_sets[d_idx];
    const VkDescriptorSet present_ds = m_present_sets[d_idx];
    const VkDescriptorImageInfo src_img_info{*m_linear_sampler, src_view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo in_buf_info{
        direct ? m_shared_ring->inputs[slot].handle : *m_in_ring[slot], 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo out_buf_info{
        direct ? m_shared_ring->outputs[slot].handle : *m_out_ring[slot], 0, VK_WHOLE_SIZE};

    const std::array<VkWriteDescriptorSet, 4> writes{{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pack_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_img_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pack_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &in_buf_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, present_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_img_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, present_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &out_buf_info, nullptr},
    }};
    device.GetLogical().UpdateDescriptorSets(writes, {});

    const f32 crop_off_x = static_cast<f32>(params.rect[0]) / static_cast<f32>(params.color_w);
    const f32 crop_off_y = static_cast<f32>(params.rect[1]) / static_cast<f32>(params.color_h);
    const f32 crop_sc_x = static_cast<f32>(src_w) / static_cast<f32>(params.color_w);
    const f32 crop_sc_y = static_cast<f32>(src_h) / static_cast<f32>(params.color_h);

    const PackPushConstants pack_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .dst_w = m_lr_extent.width,
        .dst_h = m_lr_extent.height,
        .hdr_mode = hdr_mode ? 1u : 0u,
        .pad1 = direct ? m_shared_ring->Next() : 0u,
    };

    vk::CommandBuffer cmdbuf{raw_cmdbuf, device.GetDispatchLoader()};
    const u32 groups_x = Common::DivCeil(m_lr_extent.width >> 2u, 16u);
    const u32 groups_y = Common::DivCeil(m_lr_extent.height, 16u);
    m_ext_pending_transfer = !direct && m_oot_sharp_transfer && params.color_image &&
                             in_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                             params.color_w == m_lr_extent.width &&
                             params.color_h == m_lr_extent.height &&
                             params.rect[0] == 0 && params.rect[1] == 0 &&
                             src_w == m_lr_extent.width && src_h == m_lr_extent.height;
    if (direct) {
        m_shared_ring->draw.Pack(cmdbuf, pack_ds, pack_pc);
    } else if (m_ext_pending_transfer) {
        CopyOotSharpInput(cmdbuf, reinterpret_cast<VkImage>(params.color_image),
                          *m_in_ring[slot], m_lr_extent);
    } else {
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_pack_pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_pack_pipe_layout, 0, pack_ds, {});
        cmdbuf.PushConstants(*m_pack_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, pack_pc);
        cmdbuf.Dispatch(groups_x, groups_y, 1u);

        const VkMemoryBarrier host_bar{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               host_bar);
    }

    m_ext_pending_slot = slot;
    m_ext_pending_desc = d_idx;
    m_ext_pending_hdr = hdr_mode;
    m_ext_pending_square_out = square_out;
    m_ext_pending_valid = true;
    return true;
}

bool QuickSrNpu::RunAndRecordExternalPresent(const Device& device, VkCommandBuffer raw_cmdbuf,
                                             const nvn_eden_dlss_params& params) {
    if (!m_ext_pending_valid || !raw_cmdbuf || !params.out_image || !m_runtime) {
        m_ext_pending_valid = false;
        return false;
    }
    m_ext_pending_valid = false;

    const size_t slot = m_ext_pending_slot;
    const size_t d_idx = m_ext_pending_desc;
    const bool hdr_mode = m_ext_pending_hdr;
    const bool square_out = m_ext_pending_square_out;

    const bool direct = static_cast<bool>(m_shared_ring);
    if (direct && !m_shared_ring->Current(slot, m_in_bytes)) return false;
    if (!direct) m_in_ring[slot].Invalidate();
    const auto in_map = direct ? std::span<u8>{m_shared_ring->inputs[slot].data, m_in_bytes}
                               : m_in_ring[slot].Mapped();
    const auto out_map = direct ? std::span<u8>{m_shared_ring->outputs[slot].data, m_out_bytes}
                                : m_out_ring[slot].Mapped();
    if (in_map.size() < m_in_bytes || out_map.size() < m_out_bytes) {
        return false;
    }
    if (m_ext_pending_transfer) {
        PackTransferredInput(in_map.data(), true);
        m_in_ring[slot].Flush();
    }
    if (!m_runtime->RunInto(in_map.data(), m_in_bytes, out_map.data(), m_out_bytes)) {
        return false;
    }
    if (!direct) m_out_ring[slot].Flush();

    const u32 dst_x = params.rect[4];
    const u32 dst_y = params.rect[5];
    const u32 dst_w = (params.rect[6] >= params.rect[4])
                          ? (params.rect[6] - params.rect[4] + 1u)
                          : params.out_w;
    const u32 dst_h = (params.rect[7] >= params.rect[5])
                          ? (params.rect[7] - params.rect[5] + 1u)
                          : params.out_h;
    const u32 src_w = (params.rect[2] >= params.rect[0])
                          ? (params.rect[2] - params.rect[0] + 1u)
                          : params.color_w;
    const u32 src_h = (params.rect[3] >= params.rect[1])
                          ? (params.rect[3] - params.rect[1] + 1u)
                          : params.color_h;
    const f32 crop_off_x = static_cast<f32>(params.rect[0]) / static_cast<f32>(params.color_w);
    const f32 crop_off_y = static_cast<f32>(params.rect[1]) / static_cast<f32>(params.color_h);
    const f32 crop_sc_x = static_cast<f32>(src_w) / static_cast<f32>(params.color_w);
    const f32 crop_sc_y = static_cast<f32>(src_h) / static_cast<f32>(params.color_h);

    const f32 rcas_sharpness =
        std::clamp(static_cast<f32>(Settings::values.fsr_sharpening_slider.GetValue()) / 100.0f,
                   0.0f, 1.0f);
    const bool exact_1to1 = (m_hr_extent.width == dst_w && m_hr_extent.height == dst_h);
    const f32 down_ratio =
        static_cast<f32>(m_hr_extent.height) / static_cast<f32>(std::max(dst_h, 1u));
    const f32 ssaa_blend =
        down_ratio > 1.05f ? std::clamp((down_ratio - 1.0f) * 0.30f, 0.08f, 0.22f) : 0.0f;

    const u32 flags = (hdr_mode ? 1u : 0u) | (square_out ? 2u : 0u);
    const PresentPushConstants present_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .hr_w = m_hr_extent.width,
        .hr_h = m_hr_extent.height,
        .out_w = dst_w,
        .out_h = dst_h,
        .rcas_sharpness = rcas_sharpness,
        .ssaa_blend = ssaa_blend,
        .exact_1to1 = exact_1to1 ? 1u : 0u,
        .bypass_npu = 0u,
        .frame_index = m_frame_counter++,
        .flags = flags,
    };

    vk::CommandBuffer cmdbuf{raw_cmdbuf, device.GetDispatchLoader()};
    const VkMemoryBarrier npu_bar{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                           npu_bar);

    const VkDescriptorSet present_ds = m_present_sets[d_idx];
    const auto dst_view = reinterpret_cast<VkImageView>(params.out_view);
    const VkFormat dst_fmt = static_cast<VkFormat>(params.out_vk_format);

    if (dst_view != VK_NULL_HANDLE && m_cmd_begin_rendering && m_cmd_end_rendering) {
        // Direct dynamic-rendering draw straight into the game's HDR/SDR colour attachment
        // (avoids intermediate copy and Turnip RGBA16F storage-image coherency hazards).
        const VkPipeline dyn_pipe = GetOrCreateDynamicPipeline(device, dst_fmt);
        const VkRect2D rect{{static_cast<s32>(dst_x), static_cast<s32>(dst_y)}, {dst_w, dst_h}};
        const VkViewport viewport{
            .x = static_cast<f32>(dst_x),
            .y = static_cast<f32>(dst_y),
            .width = static_cast<f32>(dst_w),
            .height = static_cast<f32>(dst_h),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const VkRenderingAttachmentInfo color_att{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .pNext = nullptr,
            .imageView = dst_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .resolveMode = VK_RESOLVE_MODE_NONE,
            .resolveImageView = VK_NULL_HANDLE,
            .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {},
        };
        const VkRenderingInfo render_info{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderArea = rect,
            .layerCount = 1,
            .viewMask = 0,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_att,
            .pDepthAttachment = nullptr,
            .pStencilAttachment = nullptr,
        };
        m_cmd_begin_rendering(raw_cmdbuf, &render_info);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
        cmdbuf.SetViewport(0, viewport);
        cmdbuf.SetScissor(0, rect);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_present_pipe_layout, 0,
                                  present_ds, {});
        cmdbuf.PushConstants(*m_present_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, present_pc);
        cmdbuf.Draw(3, 1, 0, 0);
        m_cmd_end_rendering(raw_cmdbuf);
    } else {
        // Fallback offscreen render target + 1:1 format-converting blit to out_image.
        const VkExtent2D dst_ext{dst_w, dst_h};
        EnsureExternalFallbackTarget(device, dst_ext, hdr_mode);
        TransitionImageLayout(cmdbuf, *m_ext_fb_image, VK_IMAGE_LAYOUT_GENERAL,
                              m_ext_fb_initialized ? VK_IMAGE_LAYOUT_GENERAL
                                                   : VK_IMAGE_LAYOUT_UNDEFINED);
        m_ext_fb_initialized = true;
        BeginRenderPass(cmdbuf, *m_ext_fb_renderpass, *m_ext_fb_framebuffer, dst_ext);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_ext_fb_pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_present_pipe_layout, 0,
                                  present_ds, {});
        cmdbuf.PushConstants(*m_present_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, present_pc);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
        TransitionImageLayout(cmdbuf, *m_ext_fb_image, VK_IMAGE_LAYOUT_GENERAL);

        const VkImageBlit region{
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0}, {static_cast<s32>(dst_w), static_cast<s32>(dst_h), 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{static_cast<s32>(dst_x), static_cast<s32>(dst_y), 0},
                           {static_cast<s32>(dst_x + dst_w), static_cast<s32>(dst_y + dst_h), 1}},
        };
        cmdbuf.BlitImage(*m_ext_fb_image, VK_IMAGE_LAYOUT_GENERAL,
                         reinterpret_cast<VkImage>(params.out_image), VK_IMAGE_LAYOUT_GENERAL,
                         region, VK_FILTER_NEAREST);
    }

    MarkActiveInGamePass();
    return true;
}

} // namespace Vulkan
