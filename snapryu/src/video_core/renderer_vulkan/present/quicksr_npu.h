// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/frame_gen/npu/quicksr_npu_runtime.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

struct nvn_eden_dlss_params;

namespace Vulkan {

class Device;
class Scheduler;

class QuickSrNpu {
public:
    explicit QuickSrNpu(const Device& device, MemoryAllocator& memory_allocator,
                        size_t image_count, VkExtent2D target_extent,
                        QuickSrDetail::Preset preset, bool external_mode = false);
    ~QuickSrNpu();

    QuickSrNpu(const QuickSrNpu&) = delete;
    QuickSrNpu& operator=(const QuickSrNpu&) = delete;
    QuickSrNpu(QuickSrNpu&&) = delete;
    QuickSrNpu& operator=(QuickSrNpu&&) = delete;

    VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                     VkImage source_image, VkImageView source_image_view,
                     VkExtent2D input_image_extent, const Common::Rectangle<f32>& crop_rect,
                     bool nvn_rgba8);

    // In-frame Switch 2 NDSR / OP_DLSS 2-stage execution:
    // Stage 1: records Pack CS into raw_cmdbuf when NPU is Ready (starts async compile & returns
    // false on cold frames so caller runs GSR1 without stall).
    // Stage 2: (after caller flushed & waited for Stage 1 GPU fence) runs Hexagon HTP QuickSRNet
    // synchronously, then renders upscaled result directly into params.out_image / out_view.
    bool RecordExternalPack(const Device& device, VkCommandBuffer raw_cmdbuf,
                            const nvn_eden_dlss_params& params);
    bool RunAndRecordExternalPresent(const Device& device, VkCommandBuffer raw_cmdbuf,
                                     const nvn_eden_dlss_params& params);

    static void MarkActiveInGamePass() noexcept;
    static bool WasActiveInGamePassRecently() noexcept;

    [[nodiscard]] bool CanServe(size_t image_count, VkExtent2D target_extent,
                                QuickSrDetail::Preset preset) const noexcept;
    [[nodiscard]] QuickSrDetail::Preset Preset() const noexcept {
        return m_preset;
    }
    [[nodiscard]] bool IsNpuActive() const noexcept;

private:
    static constexpr size_t kRingSize = 3;
    static constexpr size_t kDescRingSize = 12;

    static VkExtent2D ChooseInputBucket(u32 src_w, u32 src_h) noexcept;
    static bool IsLinearHdrFormat(VkFormat fmt) noexcept;
    void InitializePipelines(const Device& device);
    void InitializeOutputTargets(const Device& device);
    void EnsureExternalFallbackTarget(const Device& device, VkExtent2D extent, bool hdr);
    VkPipeline GetOrCreateDynamicPipeline(const Device& device, VkFormat color_format);
    struct SharedRing;
    void PrepareSharedRing(const Device& device);
    void AllocateLegacyRing();
    void PackTransferredInput(u8* data, bool hdr);
    void RebuildNpuBuffers(const Device& device, VkExtent2D lr_extent, bool defer_retire = false);

    MemoryAllocator& m_memory_allocator;
    size_t m_image_count;
    VkExtent2D m_out_extent{};
    QuickSrDetail::Preset m_preset;
    bool m_external_mode{false};

    VkExtent2D m_lr_extent{};
    VkExtent2D m_hr_extent{};
    size_t m_in_bytes{0};
    size_t m_out_bytes{0};

    VkExtent2D m_pending_bucket{};
    u32 m_pending_bucket_frames{0};

    std::unique_ptr<QuickSrDetail::PcHexagonQuickSrRuntime> m_runtime;

    vk::Sampler m_linear_sampler;
    vk::ShaderModule m_pack_shader;
    vk::ShaderModule m_vert_shader;
    vk::ShaderModule m_present_shader;

    vk::DescriptorPool m_descriptor_pool;
    vk::DescriptorSetLayout m_pack_layout;
    vk::DescriptorSetLayout m_present_layout;
    vk::PipelineLayout m_pack_pipe_layout;
    vk::PipelineLayout m_present_pipe_layout;
    vk::Pipeline m_pack_pipeline;
    std::unique_ptr<SharedRing> m_shared_ring;
    std::vector<std::unique_ptr<SharedRing>> m_retired_shared;
    bool m_shared_checked{};
    vk::RenderPass m_present_renderpass;
    vk::Pipeline m_present_pipeline;

    PFN_vkCmdBeginRendering m_cmd_begin_rendering{};
    PFN_vkCmdEndRendering m_cmd_end_rendering{};
    std::unordered_map<VkFormat, vk::Pipeline> m_dyn_pipelines;

    // Fallback offscreen target when dynamic rendering or COLOR_ATTACHMENT is unavailable in NDSR
    vk::RenderPass m_ext_fb_renderpass;
    vk::Pipeline m_ext_fb_pipeline;
    vk::Image m_ext_fb_image;
    vk::ImageView m_ext_fb_view;
    vk::Framebuffer m_ext_fb_framebuffer;
    VkExtent2D m_ext_fb_extent{};
    VkFormat m_ext_fb_format{VK_FORMAT_UNDEFINED};
    bool m_ext_fb_initialized{false};

    std::array<vk::Buffer, kRingSize> m_in_ring;
    std::array<vk::Buffer, kRingSize> m_out_ring;
    std::vector<vk::Buffer> m_retired_buffers;
    size_t m_ring_idx{0};

    vk::DescriptorSets m_pack_sets;
    vk::DescriptorSets m_present_sets;
    size_t m_desc_idx{0};

    // Pending Stage 1 -> Stage 2 handoff state (serialized by NvnBridge mutex)
    size_t m_ext_pending_slot{0};
    size_t m_ext_pending_desc{0};
    bool m_ext_pending_valid{false};
    bool m_ext_pending_transfer{false};
    bool m_oot_sharp_transfer{false};
    bool m_oot_transfer_logged{false};
    bool m_ext_pending_hdr{false};
    bool m_ext_pending_square_out{false};

    struct OutputTarget {
        vk::Image image;
        vk::ImageView image_view;
        vk::Framebuffer framebuffer;
        bool initialized{false};
    };
    std::vector<OutputTarget> m_targets;

    u32 m_frame_counter{0};
};

} // namespace Vulkan
