// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/frame_gen/npu/fsr4_npu_runtime.h"
#include "video_core/host_shaders/vulkan_fsr4_npu_posta_comp_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_npu_pre_comp_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_npu_rcas_comp_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_npu_rcas_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_mulr_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_pre_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_pass0_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_post_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_rcas_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_mv_frag_spv.h"
#include "video_core/host_shaders/vulkan_fsr4_img_down_frag_spv.h"
#include "video_core/host_shaders/vulkan_fidelityfx_fsr_vert_spv.h"
#ifdef SNAPRYU_NVN_HOST
#include "video_core/nvn/nvn_shader_bridge.h"
#endif
#include "video_core/renderer_vulkan/present/fsr4_npu.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

std::atomic<s64> g_last_game_pass_ns{0};

// FSR4 objects in the process: each one is its own history chain, NPU (HTP) session and slot set.
// Logged at creation and destruction ("FSR4_OBJ"), so a log shows how many serve the output.
std::atomic<u64> g_fsr4_created{0};
std::atomic<int> g_fsr4_live{0};
std::atomic<int> g_fsr4_live_present{0};
// The present object that drew last; a draw by another one is a switch between states (logged).
std::atomic<u64> g_fsr4_last_drawer{0};
std::atomic<u64> g_fsr4_drawer_switches{0};

s64 SteadyNowNs() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct PrePushConstants {
    f32 crop_offset_x;
    f32 crop_offset_y;
    f32 crop_scale_x;
    f32 crop_scale_y;
    f32 jitter_x;
    f32 jitter_y;
    f32 mv_scale_x;
    f32 mv_scale_y;
    f32 sub_uv_off_x;
    f32 sub_uv_off_y;
    f32 exposure;
    f32 reset;
    f32 rcp_s_in;
    u32 lr_w;
    u32 lr_h;
    u32 os_w;
    u32 os_h;
    u32 has_mv;
    u32 in_xor_mask;
    u32 skip_pass0;
};
static_assert(sizeof(PrePushConstants) == 80);

struct PostPushConstants {
    f32 crop_offset_x;
    f32 crop_offset_y;
    f32 crop_scale_x;
    f32 crop_scale_y;
    f32 jitter_x;
    f32 jitter_y;
    f32 sub_uv_off_x;
    f32 sub_uv_off_y;
    f32 exposure;
    f32 s_out;
    f32 bfloor;
    f32 bftau;
    u32 lr_w;
    u32 lr_h;
    u32 os_w;
    u32 os_h;
    u32 out_xor_mask;
    u32 bypass_npu;
};
static_assert(sizeof(PostPushConstants) == 72);

struct RcasPushConstants {
    u32 os_w;
    u32 os_h;
    f32 exposure;
    f32 rcas_atten;
    u32 marker{0};   // diagnostic square (vulkan_fsr4_npu_rcas.comp): 0 none, 1 red, 2 yellow, 3 green
    u32 mask_bad{0}; // bak111 WORKAROUND: the fragment RCAS replaces history samples post cannot produce
    u32 hdr_unmap{0}; // bak116: the image RCAS takes the output back to scene light (t / (1 - max(t)))
};
static_assert(sizeof(RcasPushConstants) == 28);

// bak108: SNAPRYU_FSR4_DEDICATED (default 1): every FSR4 buffer and image in its own VkDeviceMemory
// (the column probe found foreign RGBA16F data in the history buffer; each allocation is logged)
bool Fsr4Dedicated() {
    static const bool on = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_DEDICATED");
        const bool v = e && e[0] == '1';   // bak111: default off (bak108's dedicated allocation changed nothing)
        LOG_INFO(Render_Vulkan, "FSR4 allocations: {} (SNAPRYU_FSR4_DEDICATED={})",
                 v ? "dedicated VkDeviceMemory each" : "shared VMA blocks", e ? e : "unset");
        return v;
    }();
    return on;
}

vk::Buffer CreateStorageBuffer(MemoryAllocator& allocator, VkDeviceSize size, MemoryUsage usage) {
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
    return allocator.CreateBuffer(ci, usage, Fsr4Dedicated());
}

// Omit VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT so Adreno X1-85 Turnip never attaches UBWC fast-clear
// metadata to compute-written storage images sampled in VK_IMAGE_LAYOUT_GENERAL.
// bak102: also no UBWC at all. On X1-85 (Turnip a7xx_gen2, supports_uav_ubwc) these storage images
// were UBWC-compressed and the blit kept sampling content from earlier frames (diag square showed
// colours of earlier modes). Turnip tu_image_init disables UBWC (tiling kept) for a MUTABLE_FORMAT
// image whose format list is not UBWC-compatible: R16G16B16A16_SFLOAT has no fd6 UBWC compat class,
// and neither format has a swap, so the image stays tiled, uncompressed.
// SNAPRYU_FSR4_NOUBWC=0: the old creation.
bool Fsr4NoUbwc() {
    static const bool on = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_NOUBWC");
        return !(e && e[0] == '0');
    }();
    return on;
}

vk::Image CreateStorageOutputImage(MemoryAllocator& allocator, VkExtent2D dimensions,
                                   VkFormat format) {
    static const std::array<VkFormat, 2> no_ubwc_formats{VK_FORMAT_R16G16B16A16_SFLOAT,
                                                         VK_FORMAT_R16G16B16A16_UINT};
    const bool no_ubwc = Fsr4NoUbwc() && format == VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(no_ubwc_formats.size()),
        .pViewFormats = no_ubwc_formats.data(),
    };
    const VkImageCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = no_ubwc ? &format_list : nullptr,
        .flags = no_ubwc ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : 0u,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {.width = dimensions.width, .height = dimensions.height, .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    return allocator.CreateImage(ci, Fsr4Dedicated());
}

vk::PipelineLayout CreateComputePipelineLayout(const Device& device,
                                               const vk::DescriptorSetLayout& set_layout,
                                               u32 push_constant_bytes) {
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_constant_bytes,
    };
    const VkPipelineLayoutCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    };
    return device.GetLogical().CreatePipelineLayout(ci);
}

// bak104: RCAS as a fragment pass into a colour attachment (one target per swapchain image_index),
// recorded like FSR1's RCAS stage (fsr.cpp Draw): post's history writes made visible to the fragment
// stage, TransitionImageLayout, BeginRenderPass, Draw(3), EndRenderPass, TransitionImageLayout.
struct RcasFragRecord {
    bool on{false};
    VkImage image{};
    bool image_was_init{false};
    VkFramebuffer framebuffer{};
    VkRenderPass renderpass{};
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    VkDescriptorSet set{};
    VkExtent2D extent{};
};

void RecordRcasFrag(vk::CommandBuffer& cmdbuf, const RcasFragRecord& r, const RcasPushConstants& pc) {
    const VkMemoryBarrier hist_bar{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           0, hist_bar);
    TransitionImageLayout(cmdbuf, r.image, VK_IMAGE_LAYOUT_GENERAL,
                          r.image_was_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED);
    BeginRenderPass(cmdbuf, r.renderpass, r.framebuffer, r.extent);
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, r.pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, r.set, {});
    cmdbuf.PushConstants(r.layout, VK_SHADER_STAGE_FRAGMENT_BIT, pc);
    cmdbuf.Draw(3, 1, 0, 0);
    cmdbuf.EndRenderPass();
    TransitionImageLayout(cmdbuf, r.image, VK_IMAGE_LAYOUT_GENERAL);
}

VkImageMemoryBarrier MakeColorBarrier(VkImage image, VkImageLayout old_layout,
                                      VkImageLayout new_layout, VkAccessFlags src_access,
                                      VkAccessFlags dst_access) {
    return VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    };
}

// bak112: the image path (vulkan_fsr4_img_*.frag): shared push constants of the mulr/pre/pass0/post passes
struct ImgPushConstants {
    f32 crop_offset_x;
    f32 crop_offset_y;
    f32 crop_scale_x;
    f32 crop_scale_y;
    f32 sub_uv_off_x;
    f32 sub_uv_off_y;
    f32 exposure;
    f32 reset;
    f32 rcp_s_in;
    f32 s_out;
    u32 lr_w;
    u32 lr_h;
    u32 os_w;
    u32 os_h;
    u32 in_xor_mask;
    u32 out_xor_mask;
    u32 bypass_npu;
    u32 pad0;
    // bak116 (RecordExternalImages; zero on the present path): vulkan_fsr4_img_common.glsl
    f32 jitter_x{0.0f};   // LR pixels
    f32 jitter_y{0.0f};
    f32 mv_scale_x{0.0f};
    f32 mv_scale_y{0.0f};
    u32 has_mv{0};
    u32 hdr_map{0};
    u32 pad1{0};
    u32 pad2{0};
};
static_assert(sizeof(ImgPushConstants) == 104);

// bak116: vulkan_fsr4_img_mv.frag
struct MvPushConstants {
    f32 m[16];
    f32 scene_w, scene_h;
    f32 jitter_x, jitter_y;
    f32 flip_y;
    f32 depth_m1;
    f32 lr_w, lr_h;
    f32 map_x, map_y;   // bak117: scene pixels per LR pixel
};
static_assert(sizeof(MvPushConstants) == 104);

// bak119: vulkan_fsr4_img_down.frag
struct DownPushConstants {
    f32 src_w, src_h, dst_w, dst_h;
};
static_assert(sizeof(DownPushConstants) == 16);

bool Fsr4ImagesEnv() {
    static const bool on = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_IMAGES");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Each pass rewrites its whole target: UNDEFINED -> GENERAL, contents discarded, stored. The external
// dependencies cover the previous use (sampled, copied or written) and the next reads (sampled, copied).
vk::RenderPass CreateImgRenderPass(const Device& device, std::initializer_list<VkFormat> formats) {
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkAttachmentReference> refs;
    for (const VkFormat format : formats) {
        refs.push_back({static_cast<u32>(attachments.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
        attachments.push_back(VkAttachmentDescription{
            .flags = 0,
            .format = format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
        });
    }
    const VkSubpassDescription subpass{
        .flags = 0,
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .inputAttachmentCount = 0,
        .pInputAttachments = nullptr,
        .colorAttachmentCount = static_cast<u32>(refs.size()),
        .pColorAttachments = refs.data(),
        .pResolveAttachments = nullptr,
        .pDepthStencilAttachment = nullptr,
        .preserveAttachmentCount = 0,
        .pPreserveAttachments = nullptr,
    };
    const std::array<VkSubpassDependency, 2> deps{{
        {
            .srcSubpass = VK_SUBPASS_EXTERNAL,
            .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dependencyFlags = 0,
        },
        {
            .srcSubpass = 0,
            .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            .dependencyFlags = 0,
        },
    }};
    return device.GetLogical().CreateRenderPass(VkRenderPassCreateInfo{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = static_cast<u32>(deps.size()),
        .pDependencies = deps.data(),
    });
}

vk::Framebuffer CreateImgFramebuffer(const Device& device, const vk::RenderPass& rp,
                                     std::initializer_list<VkImageView> views, VkExtent2D extent) {
    const std::vector<VkImageView> v(views);
    return device.GetLogical().CreateFramebuffer(VkFramebufferCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = *rp,
        .attachmentCount = static_cast<u32>(v.size()),
        .pAttachments = v.data(),
        .width = extent.width,
        .height = extent.height,
        .layers = 1,
    });
}

// A fullscreen-triangle pipeline (the FSR vertex shader) with n colour attachments, no blending
vk::Pipeline CreateImgPipeline(const Device& device, const vk::RenderPass& rp,
                               const vk::PipelineLayout& layout, const vk::ShaderModule& vs,
                               const vk::ShaderModule& fs, u32 attachments) {
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, *vs,
         "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         *fs, "main", nullptr},
    }};
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    const VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    const VkPipelineRasterizationStateCreateInfo raster{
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
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT,
        VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_FALSE};
    std::vector<VkPipelineColorBlendAttachmentState> blend(attachments);
    for (auto& b : blend) {
        b = VkPipelineColorBlendAttachmentState{};
        b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    const VkPipelineColorBlendStateCreateInfo color_blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_COPY,
        .attachmentCount = attachments,
        .pAttachments = blend.data(),
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
    };
    constexpr std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
        static_cast<u32>(dynamic_states.size()), dynamic_states.data()};
    return device.GetLogical().CreateGraphicsPipeline(VkGraphicsPipelineCreateInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport,
        .pRasterizationState = &raster,
        .pMultisampleState = &multisample,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic,
        .layout = *layout,
        .renderPass = *rp,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    });
}

vk::PipelineLayout CreateImgPipelineLayout(const Device& device, const vk::DescriptorSetLayout& set_layout,
                                           u32 push_constant_bytes) {
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = push_constant_bytes,
    };
    return device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
}

// One image-path render pass: begin (viewport/scissor = extent), bind, push, fullscreen triangle, end
void RecordImgPass(vk::CommandBuffer& cmdbuf, VkRenderPass rp, VkFramebuffer fb, VkExtent2D extent,
                   VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet set,
                   const ImgPushConstants& pc) {
    BeginRenderPass(cmdbuf, rp, fb, extent);
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, set, {});
    cmdbuf.PushConstants(layout, VK_SHADER_STAGE_FRAGMENT_BIT, pc);
    cmdbuf.Draw(3, 1, 0, 0);
    cmdbuf.EndRenderPass();
}

} // Anonymous namespace

void Fsr4Npu::MarkGamePassActiveNow() noexcept {
    g_last_game_pass_ns.store(SteadyNowNs(), std::memory_order_relaxed);
}

bool Fsr4Npu::WasActiveInGamePassRecently() noexcept {
    const s64 last = g_last_game_pass_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        return false;
    }
    return (SteadyNowNs() - last) < 150'000'000LL; // 150 ms
}

Fsr4Npu::Fsr4Npu(const Device& device, MemoryAllocator& memory_allocator, size_t image_count,
                 VkExtent2D target_extent, u32 source_height, bool for_external_dlss, bool external_images,
                 u32 source_width)
    : m_memory_allocator{memory_allocator}, m_image_count{std::max<size_t>(image_count, 4)},
      m_object_id{g_fsr4_created.fetch_add(1, std::memory_order_relaxed) + 1},
      m_for_external_dlss{for_external_dlss || external_images} {
    m_ext_images = external_images;
    for_external_dlss = m_for_external_dlss;
    const int live = g_fsr4_live.fetch_add(1, std::memory_order_relaxed) + 1;
    const int live_present = for_external_dlss
                                 ? g_fsr4_live_present.load(std::memory_order_relaxed)
                                 : g_fsr4_live_present.fetch_add(1, std::memory_order_relaxed) + 1;
    LOG_INFO(Render_Vulkan,
             "FSR4_OBJ created #{} ({}): live {} (present {}), swapchain images {} -> slots {}, target {}x{}, source height {}",
             m_object_id, external_images ? "TotK in-frame pass (bak116)" : for_external_dlss ? "Switch 2 DLSS pass" : "present", live, live_present,
             image_count, m_image_count * 2, target_extent.width, target_extent.height, source_height);
    if (!for_external_dlss && live_present > 1) {
        LOG_WARNING(Render_Vulkan, "FSR4_OBJ {} present FSR4 objects live at once: the output would alternate between states",
                    live_present);
    }
    auto tier = Fsr4Detail::PcHexagonFsr4Runtime::ChooseBestAvailableTier(
        target_extent.height > 0 ? target_extent.height : 1080u, source_height);
    if (external_images && source_width) {   // bak119: the tier the scene fills 1:1 (1280x720 -> 1440, 960x536 -> 1080)
        if (const auto t = Fsr4Detail::PcHexagonFsr4Runtime::TierForScene(source_width, source_height)) {
            tier = *t;
            LOG_INFO(Render_Vulkan, "bak119: TotK FSR4 tier {} from the scene {}x{} (its model input taken 1:1; the FSR4 Quality setting is not used here)",
                     Fsr4Detail::GetTierSpec(tier).tag, source_width, source_height);
        } else {
            LOG_INFO(Render_Vulkan, "bak119: TotK FSR4: no tier's model input fits the scene {}x{} 1:1: tier {} by the FSR4 Quality setting / output (the scene is resampled)",
                     source_width, source_height, Fsr4Detail::GetTierSpec(tier).tag);
        }
    }
    // The external image path already has a worker and a fence per slot. A
    // second asynchronous queue would acknowledge input before writing output.
    using Mode = Fsr4Detail::InferenceMode;
    const auto inference_mode = external_images ? Mode::SameFrame
                              : for_external_dlss ? Mode::Queued : Mode::Configured;
    m_runtime = std::make_unique<Fsr4Detail::PcHexagonFsr4Runtime>(tier, inference_mode);

    const auto& spec = m_runtime->Spec();
    {   // bak113: the tier and where it came from (SNAPRYU_FSR4_TIER, the FSR4 Quality setting, or Auto)
        const char* tier_src = "Auto";
        (void)Fsr4Detail::PcHexagonFsr4Runtime::FixedTier(&tier_src);
        LOG_INFO(Render_Vulkan, "FSR4 tier: {} ({}x{} -> {}x{}) from {} (target height {}, source height {}), NPU performance {}",
                 spec.tag, spec.lr_w, spec.lr_h, spec.os_w, spec.os_h, tier_src, target_extent.height,
                 source_height, m_runtime->PerfMode());
    }
    m_lr_extent = VkExtent2D{spec.lr_w, spec.lr_h};
    m_os_extent = VkExtent2D{spec.os_w, spec.os_h};
    m_in_bytes = static_cast<size_t>(spec.lr_w) * spec.lr_h * 16;
    m_out_bytes = static_cast<size_t>(spec.os_w) * spec.os_h * 8;

    const VkDeviceSize os_pixels = static_cast<VkDeviceSize>(spec.os_w) * spec.os_h;
    m_weights_buffer = CreateStorageBuffer(m_memory_allocator, 1056, MemoryUsage::Upload);
    for (size_t i = 0; i < 2; ++i) {
        m_rec_buffers[i] =
            CreateStorageBuffer(m_memory_allocator, os_pixels * 4, MemoryUsage::DeviceLocal);
        m_hist_buffers[i] =
            CreateStorageBuffer(m_memory_allocator, os_pixels * 8, MemoryUsage::DeviceLocal);
    }
    m_reproj_buffer =
        CreateStorageBuffer(m_memory_allocator, os_pixels * 8, MemoryUsage::DeviceLocal);
    m_dist_buffer =
        CreateStorageBuffer(m_memory_allocator, os_pixels * 4, MemoryUsage::DeviceLocal);

    for (size_t i = 0; i < kNpuRingSize; ++i) {
        m_outq_ring[i].buffer =
            CreateStorageBuffer(m_memory_allocator, m_in_bytes, MemoryUsage::Download);
        m_npu_out_ring[i] =
            CreateStorageBuffer(m_memory_allocator, m_out_bytes, MemoryUsage::Upload);
        if (!m_npu_out_ring[i].Mapped().empty()) {
            std::memset(m_npu_out_ring[i].Mapped().data(), 0x80, m_out_bytes);
            m_npu_out_ring[i].Flush();
        }
    }

    // Two slots per swapchain image, used in draw order: a slot is written again only after
    // 2x the images in flight, also when several layers draw through this one state per present.
    m_slots.resize(m_image_count * 2);
    for (auto& slot : m_slots) {
        slot.image =
            CreateStorageOutputImage(m_memory_allocator, m_os_extent, VK_FORMAT_R16G16B16A16_SFLOAT);
        slot.image_view =
            CreateWrappedImageView(device, slot.image, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    LOG_INFO(Render_Vulkan, "FSR4 images: {} ({} images, SNAPRYU_FSR4_NOUBWC={})",
             Fsr4NoUbwc() ? "compression off" : "old creation", m_slots.size(),
             Fsr4NoUbwc() ? "unset/1" : "0");

    InitializePipelines(device);
    if (!for_external_dlss || external_images) {
        InitializeRcasFrag(device);
        InitializeImagePath(device);
    }
    if (external_images) {   // bak120: the one-frame-behind mode's fences and NPU worker
        for (auto& f : m_ext_fences) {
            f = device.GetLogical().CreateFence({VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0});
        }
        m_ext_worker = std::thread([this] { ExtWorkerLoop(); });
    }
    if (!for_external_dlss) {
        InitializeProbe(device);
    }
}

// bak107 (SNAPRYU_FSR4_DUMP=1, measurement only): one pixel column per stage per frame, copied with
// plain transfer commands into a small host-visible buffer (ring of 8) and checked on the CPU once
// the GPU has finished that frame (never waited on). A full-width white line crosses every column.
// The bak106 compute probe is gone (it ended in VK_ERROR_DEVICE_LOST).
namespace {
float HalfToFloat(u16 h) {
    const u32 sign = (h >> 15) & 1u;
    const u32 exp = (h >> 10) & 0x1fu;
    const u32 mant = h & 0x3ffu;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        v = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
    }
    return sign ? -v : v;
}
float RemoveMuLaw(float m) {
    return std::max((std::exp(8.51788f * std::max(m, 0.0f)) - 1.0f) / 150.0f, 0.0f);
}
constexpr u32 kColSrcRows = 2160;
} // namespace

void Fsr4Npu::InitializeProbe(const Device& /*device*/) {
    static const bool env_on = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_DUMP");
        return e && e[0] == '1';
    }();
    m_probe_on = env_on && m_rcas_frag && !m_frag_targets.empty();
    if (!m_probe_on) {
        return;
    }
    const VkDeviceSize size = kColSrcRows * 4ull + 6ull * m_os_extent.height * 8ull; // src | 5 hist columns | out
    for (auto& slot : m_colprobe) {
        slot.buffer = CreateStorageBuffer(m_memory_allocator, size, MemoryUsage::Download);
    }
    LOG_INFO(Render_Vulkan, "FSR4 column probe on (SNAPRYU_FSR4_DUMP=1): the middle column of source, history and output every frame, white rows logged as FSR4_WHITE");
}

void Fsr4Npu::ProbeRecord(Scheduler& scheduler, VkImage src_image, u32 src_w, u32 src_h,
                          size_t hist_idx, size_t target, int diag_mode, VkImage hist_image) {
    auto& slot = m_colprobe[m_colprobe_idx];
    if (slot.pending) {
        return; // its frame not checked yet: skip this one rather than overwrite
    }
    m_colprobe_idx = (m_colprobe_idx + 1) % m_colprobe.size();
    const u32 os_w = m_os_extent.width;
    const u32 os_h = m_os_extent.height;
    const u32 sh = std::min<u32>(src_h, kColSrcRows);
    const u32 sx = src_w / 2;
    const u32 cx = os_w / 2;
    const VkDeviceSize s1 = kColSrcRows * 4ull;
    const VkDeviceSize s2 = s1 + 5ull * os_h * 8ull;
    // bak108: five history columns (x = 0, 640, 1280, 1920, 2559 at 2560 wide), column-major
    const std::array<u32, 5> hx{0u, os_w / 4, os_w / 2, os_w * 3 / 4, os_w - 1};
    std::vector<VkBufferCopy> hist_regions(5ull * os_h);
    for (u32 c = 0; c < 5; ++c) {
        for (u32 y = 0; y < os_h; ++y) {
            hist_regions[c * os_h + y] = VkBufferCopy{(static_cast<VkDeviceSize>(y) * os_w + hx[c]) * 8ull,
                                                      s1 + (static_cast<VkDeviceSize>(c) * os_h + y) * 8ull, 8};
        }
    }
    const VkBuffer dst = *slot.buffer;
    const VkBuffer hist = *m_hist_buffers[hist_idx];
    const VkImage out_image = *m_frag_targets[target].image;
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=, hist_regions = std::move(hist_regions)](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier in_bar{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, in_bar);
        const VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        const VkBufferImageCopy src_copy{0, 0, 0, layer, {static_cast<s32>(sx), 0, 0}, {1, sh, 1}};
        cmdbuf.CopyImageToBuffer(src_image, VK_IMAGE_LAYOUT_GENERAL, dst, src_copy);
        if (hist_image != VK_NULL_HANDLE) {   // bak112: the history image, one 1-pixel-wide column per region
            std::array<VkBufferImageCopy, 5> cols{};
            for (u32 c = 0; c < 5; ++c) {
                cols[c] = VkBufferImageCopy{s1 + static_cast<VkDeviceSize>(c) * os_h * 8ull, 0, 0, layer,
                                            {static_cast<s32>(hx[c]), 0, 0}, {1, os_h, 1}};
            }
            cmdbuf.CopyImageToBuffer(hist_image, VK_IMAGE_LAYOUT_GENERAL, dst, cols);
        } else {
            cmdbuf.CopyBuffer(hist, dst, hist_regions);
        }
        const VkBufferImageCopy out_copy{s2, 0, 0, layer, {static_cast<s32>(cx), 0, 0}, {1, os_h, 1}};
        cmdbuf.CopyImageToBuffer(out_image, VK_IMAGE_LAYOUT_GENERAL, dst, out_copy);
        const VkMemoryBarrier out_bar{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, out_bar);
    });
    slot.pending = true;
    slot.tick = scheduler.CurrentTick();
    slot.frame = m_frame_counter;
    slot.mode = diag_mode;
    slot.src_h = sh;
}

void Fsr4Npu::ProbeReadback(Scheduler& scheduler) {
    auto& sem = scheduler.GetMasterSemaphore();
    sem.Refresh();
    const u32 os_h = m_os_extent.height;
    for (auto& slot : m_colprobe) {
        if (!slot.pending || !sem.IsFree(slot.tick)) {
            continue;
        }
        slot.pending = false;
        slot.buffer.Invalidate();
        const auto mapped = slot.buffer.Mapped();
        const u8* base = mapped.data();
        const u32 sh = slot.src_h;
        std::vector<std::array<float, 3>> cols[3];
        cols[0].resize(sh);
        cols[1].resize(os_h);
        cols[2].resize(os_h);
        std::array<u32, 3> hist_words_first{};
        for (u32 y = 0; y < sh; ++y) {
            const u8* p = base + y * 4ull;
            cols[0][y] = {p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f};
        }
        const u8* h1_all = base + kColSrcRows * 4ull;          // 5 history columns, column-major
        const u8* h1 = h1_all + 2ull * os_h * 8ull;             // the middle one (x = os_w/2)
        const u8* h2 = h1_all + 5ull * os_h * 8ull;
        for (u32 y = 0; y < os_h; ++y) {
            u16 hv[4];
            std::memcpy(hv, h1 + y * 8ull, 8);
            cols[1][y] = {RemoveMuLaw(HalfToFloat(hv[0])), RemoveMuLaw(HalfToFloat(hv[1])),
                          RemoveMuLaw(HalfToFloat(hv[2]))};
            std::memcpy(hv, h2 + y * 8ull, 8);
            cols[2][y] = {HalfToFloat(hv[0]), HalfToFloat(hv[1]), HalfToFloat(hv[2])};
        }
        auto white = [](const std::array<float, 3>& c) {
            return c[0] > 0.95f && c[1] > 0.95f && c[2] > 0.95f;
        };
        std::array<std::string, 3> lists;
        std::array<int, 3> first{-1, -1, -1};
        bool any = false;
        for (size_t s = 0; s < 3; ++s) {
            const auto& c = cols[s];
            const int n = static_cast<int>(c.size());
            int found = 0;
            for (int y = 0; y < n; ++y) {
                if (!white(c[y])) {
                    continue;
                }
                const bool above = y < 6 || !white(c[y - 6]);
                const bool below = y + 6 >= n || !white(c[y + 6]);
                if (!above || !below) {
                    continue;
                }
                if (found < 16) {
                    lists[s] += (found ? "," : "") + std::to_string(y);
                }
                if (first[s] < 0) {
                    first[s] = y;
                }
                ++found;
            }
            if (found) {
                any = true;
                ++m_probe_hits[s];
            }
        }
        ++m_probe_stat_frames;
        const s64 now = SteadyNowNs();
        if (m_probe_stat_t == 0) {
            m_probe_stat_t = now;
        }
        if (now - m_probe_stat_t >= 10'000'000'000LL) {
            LOG_INFO(Render_Vulkan, "FSR4_WHITE_STATS frames={} with white rows: src={} hist={} out={}",
                     m_probe_stat_frames, m_probe_hits[0], m_probe_hits[1], m_probe_hits[2]);
            m_probe_stat_frames = 0;
            m_probe_hits = {};
            m_probe_stat_t = now;
        }
        if (!any) {
            continue;
        }
        auto around = [&](size_t s) {
            if (first[s] < 0) {
                return std::string("-");
            }
            std::string r;
            const int n = static_cast<int>(cols[s].size());
            for (int y = std::max(0, first[s] - 2); y <= std::min(n - 1, first[s] + 2); ++y) {
                const auto& c = cols[s][y];
                r += fmt::format("{}:({:.3f},{:.3f},{:.3f}) ", y, c[0], c[1], c[2]);
            }
            return r;
        };
        std::string raw = "-";
        if (first[1] >= 0) {
            u32 w[2];
            raw.clear();
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = first[1] + dy;
                if (yy < 0 || yy >= static_cast<int>(os_h)) {
                    continue;
                }
                raw += fmt::format("y{}:", yy);
                for (u32 c = 0; c < 5; ++c) {
                    std::memcpy(w, h1_all + (static_cast<u64>(c) * os_h + yy) * 8ull, 8);
                    raw += fmt::format(" [{}]{:08x}/{:08x}", c, w[0], w[1]);
                }
                raw += ' ';
            }
        }
        static u64 logged = 0;
        if (++logged <= 300 || logged % 100 == 0) {
            LOG_INFO(Render_Vulkan, "FSR4_WHITE f={} mode={} src_rows=[{}] hist_rows=[{}] out_rows=[{}] | src {}| hist {}raw {} | out {}",
                     slot.frame, slot.mode, lists[0], lists[1], lists[2], around(0), around(1), raw,
                     around(2));
        }
        if (m_colprobe_dumps_left > 0) {
            --m_colprobe_dumps_left;
            const char* d = std::getenv("SNAPRYU_FSR4_DUMP_DIR");
            const std::filesystem::path dir{d ? d : "fsr4_dump"};
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            std::ofstream f(dir / ("col_f" + std::to_string(slot.frame) + "_m" +
                                   std::to_string(slot.mode) + ".txt"));
            if (f) {
                f << "row src_r src_g src_b hist_r hist_g hist_b out_r out_g out_b\n";
                const u32 n = std::max<u32>(sh, os_h);
                for (u32 y = 0; y < n; ++y) {
                    f << y;
                    for (size_t s = 0; s < 3; ++s) {
                        if (y < cols[s].size()) {
                            f << ' ' << cols[s][y][0] << ' ' << cols[s][y][1] << ' ' << cols[s][y][2];
                        } else {
                            f << " - - -";
                        }
                    }
                    f << '\n';
                }
            }
        }
    }
}

void Fsr4Npu::InitializeRcasFrag(const Device& device) {
    static const bool on = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_RCAS_FRAG");
        return !(e && e[0] == '0');
    }();
    m_rcas_frag = on;
    if (!on) {
        LOG_INFO(Render_Vulkan, "FSR4 RCAS: compute (SNAPRYU_FSR4_RCAS_FRAG=0)");
        return;
    }
    const size_t n = m_image_count;
    m_rcas_vert_shader = BuildShader(device, VULKAN_FIDELITYFX_FSR_VERT_SPV);
    m_rcas_frag_shader = BuildShader(device, VULKAN_FSR4_NPU_RCAS_FRAG_SPV);
    m_rcas_renderpass = CreateWrappedRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT);
    m_rcas_frag_set_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, VK_SHADER_STAGE_FRAGMENT_BIT);
    m_rcas_frag_pool =
        CreateWrappedDescriptorPool(device, n, n, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
    const std::vector<VkDescriptorSetLayout> layouts(n, *m_rcas_frag_set_layout);
    m_rcas_frag_sets = CreateWrappedDescriptorSets(m_rcas_frag_pool, layouts);
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(RcasPushConstants),
    };
    m_rcas_frag_pipe_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = m_rcas_frag_set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    m_rcas_frag_pipeline = CreateWrappedPipeline(device, m_rcas_renderpass, m_rcas_frag_pipe_layout,
                                                 std::tie(m_rcas_vert_shader, m_rcas_frag_shader));
    m_frag_targets.resize(n);
    const bool probe_env = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_DUMP");
        return e && e[0] == '1';
    }();
    for (auto& t : m_frag_targets) {
        if (probe_env || Fsr4Dedicated()) {   // bak107 probe copies (TRANSFER_SRC); bak108 dedicated
            t.image = m_memory_allocator.CreateImage(VkImageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .extent = {m_os_extent.width, m_os_extent.height, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            }, Fsr4Dedicated());
        } else {
            t.image = CreateWrappedImage(m_memory_allocator, m_os_extent, VK_FORMAT_R16G16B16A16_SFLOAT);
        }
        t.image_view = CreateWrappedImageView(device, t.image, VK_FORMAT_R16G16B16A16_SFLOAT);
        t.framebuffer = CreateWrappedFramebuffer(device, m_rcas_renderpass, t.image_view, m_os_extent);
    }
    LOG_INFO(Render_Vulkan, "FSR4 RCAS: fragment pass ({} targets by image_index, {}x{}; SNAPRYU_FSR4_RCAS_FRAG=0 compute)",
             n, m_os_extent.width, m_os_extent.height);
}

void Fsr4Npu::InitializeImagePath(const Device& device) {
    m_img_on = Fsr4ImagesEnv() && m_rcas_frag && !m_frag_targets.empty();
    if (!m_img_on) {
        LOG_INFO(Render_Vulkan, "FSR4 path: storage buffers + compute (SNAPRYU_FSR4_IMAGES={}{})",
                 Fsr4ImagesEnv() ? "unset/1" : "0", m_rcas_frag ? "" : ", fragment RCAS off");
        return;
    }
    const VkExtent2D lr = m_lr_extent;
    const VkExtent2D os = m_os_extent;
    auto make = [&](VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) {
        ImgTex t;
        t.image = m_memory_allocator.CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {extent.width, extent.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        t.view = CreateWrappedImageView(device, t.image, format);
        return t;
    };
    constexpr VkImageUsageFlags ca = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_img_mulr = make(lr, VK_FORMAT_R32G32B32A32_SFLOAT, ca);
    for (size_t i = 0; i < 2; ++i) {
        m_img_hist[i] = make(os, VK_FORMAT_R16G16B16A16_SFLOAT, ca | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        m_img_rec[i] = make(os, VK_FORMAT_R8G8B8A8_UNORM, ca | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    }
    m_img_reproj = make(os, VK_FORMAT_R16G16B16A16_SFLOAT, ca);
    m_img_dist = make(os, VK_FORMAT_R16G16_SFLOAT, ca);
    m_img_q = make(lr, VK_FORMAT_R32G32B32A32_UINT,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    m_img_npu = make(os, VK_FORMAT_R32G32_UINT,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    m_img_rp_mulr = CreateImgRenderPass(device, {VK_FORMAT_R32G32B32A32_SFLOAT});
    m_img_rp_pre = CreateImgRenderPass(device, {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16_SFLOAT});
    m_img_rp_q = CreateImgRenderPass(device, {VK_FORMAT_R32G32B32A32_UINT});
    m_img_rp_post = CreateImgRenderPass(device, {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM});
    m_img_fb_mulr = CreateImgFramebuffer(device, m_img_rp_mulr, {*m_img_mulr.view}, lr);
    m_img_fb_pre = CreateImgFramebuffer(device, m_img_rp_pre, {*m_img_reproj.view, *m_img_dist.view}, os);
    m_img_fb_q = CreateImgFramebuffer(device, m_img_rp_q, {*m_img_q.view}, lr);
    for (size_t p = 0; p < 2; ++p) {
        m_img_fb_post[p] = CreateImgFramebuffer(device, m_img_rp_post,
                                                {*m_img_hist[p ^ 1].view, *m_img_rec[p ^ 1].view}, os);
    }

    m_img_mulr_fs = BuildShader(device, VULKAN_FSR4_IMG_MULR_FRAG_SPV);
    m_img_pre_fs = BuildShader(device, VULKAN_FSR4_IMG_PRE_FRAG_SPV);
    m_img_q_fs = BuildShader(device, VULKAN_FSR4_IMG_PASS0_FRAG_SPV);
    m_img_post_fs = BuildShader(device, VULKAN_FSR4_IMG_POST_FRAG_SPV);
    m_img_rcas_fs = BuildShader(device, VULKAN_FSR4_IMG_RCAS_FRAG_SPV);

    constexpr VkDescriptorType cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr VkShaderStageFlags fs = VK_SHADER_STAGE_FRAGMENT_BIT;
    m_img_l_mulr = CreateWrappedDescriptorSetLayout(device, {cis}, fs);
    // bak116: binding 4 the motion vectors (m_img_mv; the mulr image, never read, on the present path)
    m_img_l_pre = CreateWrappedDescriptorSetLayout(device, {cis, cis, cis, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, cis}, fs);
    m_img_l_post = CreateWrappedDescriptorSetLayout(device, {cis, cis, cis}, fs);
    m_img_l_rcas = CreateWrappedDescriptorSetLayout(device, {cis}, fs);
    m_img_pl_mulr = CreateImgPipelineLayout(device, m_img_l_mulr, sizeof(ImgPushConstants));
    m_img_pl_pre = CreateImgPipelineLayout(device, m_img_l_pre, sizeof(ImgPushConstants));
    m_img_pl_post = CreateImgPipelineLayout(device, m_img_l_post, sizeof(ImgPushConstants));
    m_img_pl_rcas = CreateImgPipelineLayout(device, m_img_l_rcas, sizeof(RcasPushConstants));
    m_img_pipe_mulr = CreateImgPipeline(device, m_img_rp_mulr, m_img_pl_mulr, m_rcas_vert_shader, m_img_mulr_fs, 1);
    m_img_pipe_pre = CreateImgPipeline(device, m_img_rp_pre, m_img_pl_pre, m_rcas_vert_shader, m_img_pre_fs, 2);
    m_img_pipe_q = CreateImgPipeline(device, m_img_rp_q, m_img_pl_pre, m_rcas_vert_shader, m_img_q_fs, 1);
    m_img_pipe_post = CreateImgPipeline(device, m_img_rp_post, m_img_pl_post, m_rcas_vert_shader, m_img_post_fs, 2);
    // RCAS into the bak104 targets (m_rcas_renderpass: one RGBA16F attachment, GENERAL)
    m_img_pipe_rcas = CreateImgPipeline(device, m_rcas_renderpass, m_img_pl_rcas, m_rcas_vert_shader, m_img_rcas_fs, 1);

    const u32 n_mulr = static_cast<u32>(kDescRingSize);
    const u32 n_mv = m_ext_images ? static_cast<u32>(kDescRingSize) + 1u : 0u;   // bak116 (+1 bak119: the downscale's set)
    const std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {cis, n_mulr + 2 * 4 + 3 + 2 + n_mv},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    }};
    m_img_pool = device.GetLogical().CreateDescriptorPool(VkDescriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = n_mulr + 2 + 1 + 2 + n_mv,
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });
    const std::vector<VkDescriptorSetLayout> mulr_layouts(kDescRingSize, *m_img_l_mulr);
    const std::array<VkDescriptorSetLayout, 2> pre_layouts{*m_img_l_pre, *m_img_l_pre};
    const std::array<VkDescriptorSetLayout, 1> post_layouts{*m_img_l_post};
    const std::array<VkDescriptorSetLayout, 2> rcas_layouts{*m_img_l_rcas, *m_img_l_rcas};
    m_img_mulr_sets = CreateWrappedDescriptorSets(m_img_pool, mulr_layouts);
    m_img_pre_sets = CreateWrappedDescriptorSets(m_img_pool, pre_layouts);
    m_img_post_sets = CreateWrappedDescriptorSets(m_img_pool, post_layouts);
    m_img_rcas_sets = CreateWrappedDescriptorSets(m_img_pool, rcas_layouts);
    if (m_ext_images) {   // bak116: the motion-vector pass (vulkan_fsr4_img_mv.frag), RG16F at the LR size
        m_img_mv = make(lr, VK_FORMAT_R16G16_SFLOAT, ca | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        m_img_rp_mv = CreateImgRenderPass(device, {VK_FORMAT_R16G16_SFLOAT});
        m_img_fb_mv = CreateImgFramebuffer(device, m_img_rp_mv, {*m_img_mv.view}, lr);
        m_img_mv_fs = BuildShader(device, VULKAN_FSR4_IMG_MV_FRAG_SPV);
        m_img_l_mv = CreateWrappedDescriptorSetLayout(device, {cis}, fs);
        m_img_pl_mv = CreateImgPipelineLayout(device, m_img_l_mv, sizeof(MvPushConstants));
        m_img_pipe_mv = CreateImgPipeline(device, m_img_rp_mv, m_img_pl_mv, m_rcas_vert_shader, m_img_mv_fs, 1);
        const std::vector<VkDescriptorSetLayout> mv_layouts(kDescRingSize, *m_img_l_mv);
        m_img_mv_sets = CreateWrappedDescriptorSets(m_img_pool, mv_layouts);
        // bak119: the downscale (vulkan_fsr4_img_down.frag) into an RGBA16F target (the RCAS render pass's format)
        m_img_down_fs = BuildShader(device, VULKAN_FSR4_IMG_DOWN_FRAG_SPV);
        m_img_l_down = CreateWrappedDescriptorSetLayout(device, {cis}, fs);
        m_img_pl_down = CreateImgPipelineLayout(device, m_img_l_down, sizeof(DownPushConstants));
        m_img_pipe_down = CreateImgPipeline(device, m_rcas_renderpass, m_img_pl_down, m_rcas_vert_shader, m_img_down_fs, 1);
        const std::array<VkDescriptorSetLayout, 1> down_layouts{*m_img_l_down};
        m_img_down_sets = CreateWrappedDescriptorSets(m_img_pool, down_layouts);
    }

    // The fixed sets: texelFetch only, the nearest sampler; images in GENERAL
    std::vector<VkDescriptorImageInfo> infos;
    infos.reserve(16);
    std::vector<VkWriteDescriptorSet> writes;
    auto img = [&](VkDescriptorSet set, u32 binding, VkImageView view) {
        infos.push_back({*m_nearest_sampler, view, VK_IMAGE_LAYOUT_GENERAL});
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1, cis,
                          &infos.back(), nullptr, nullptr});
    };
    const VkDescriptorBufferInfo wts_info{*m_weights_buffer, 0, VK_WHOLE_SIZE};
    for (size_t p = 0; p < 2; ++p) {
        img(m_img_pre_sets[p], 0, *m_img_mulr.view);
        img(m_img_pre_sets[p], 1, *m_img_hist[p].view);
        img(m_img_pre_sets[p], 2, *m_img_rec[p].view);
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_img_pre_sets[p], 3, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wts_info, nullptr});
        img(m_img_pre_sets[p], 4, m_ext_images ? *m_img_mv.view : *m_img_mulr.view);   // bak116
        img(m_img_rcas_sets[p], 0, *m_img_hist[p ^ 1].view);
    }
    img(m_img_post_sets[0], 0, *m_img_mulr.view);
    img(m_img_post_sets[0], 1, *m_img_npu.view);
    img(m_img_post_sets[0], 2, *m_img_reproj.view);
    device.GetLogical().UpdateDescriptorSets(writes, {});

    LOG_INFO(Render_Vulkan,
             "FSR4 path: images + render passes (mulr {}x{} RGBA32F, pre MRT, pass0 -> RGBA32_UINT -> outq copy, npu_out copy -> R32G32_UINT, "
             "post MRT hist RGBA16F / rec RGBA8 ping-pong, RCAS from the history image; SNAPRYU_FSR4_IMAGES=0 storage buffers)",
             lr.width, lr.height);
}

// bak120: the NPU worker (one frame behind, stage 3/4): the queued slot's part is waited for on its fence, then the NPU runs
// on its input synchronously (this thread is the only caller of the runtime in this mode) into m_npu_out_ring[slot]
void Fsr4Npu::ExtWorkerLoop() {
    for (;;) {
        size_t slot;
        {
            std::unique_lock lk{m_ext_mu};
            m_ext_cv.wait(lk, [this] { return m_ext_stop || !m_ext_jobs.empty(); });
            if (m_ext_stop) {
                return;
            }
            slot = m_ext_jobs.front();
            m_ext_jobs.pop_front();
        }
        VkResult w = VK_TIMEOUT;
        for (int i = 0; i < 20 && w == VK_TIMEOUT; ++i) {   // up to 2 s, in steps that see a stop
            w = m_ext_fences[slot].Wait(100'000'000ull);
            if (m_ext_stop) {
                return;
            }
        }
        bool ok = false;
        float ms = 0.0f;
        if (w == VK_SUCCESS) {
            const auto t0 = std::chrono::steady_clock::now();
            m_outq_ring[slot].buffer.Invalidate();
            ok = m_runtime->SubmitOrRun(m_outq_ring[slot].buffer.Mapped(), m_npu_out_ring[slot].Mapped());
            m_npu_out_ring[slot].Flush();
            ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } else {
            LOG_WARNING(Render_Vulkan, "bak120: TotK FSR4 worker: the input part of slot {} did not complete ({}): that frame without the NPU",
                        slot, static_cast<int>(w));
        }
        {
            std::scoped_lock lk{m_ext_mu};
            m_ext_slot_ms[slot] = ms;
            m_ext_slot_state[slot].store(ok ? 2 : 3, std::memory_order_release);
        }
        m_ext_cv.notify_all();
    }
}

Fsr4Npu::~Fsr4Npu() {
    if (m_ext_worker.joinable()) {   // bak120
        {
            std::scoped_lock lk{m_ext_mu};
            m_ext_stop = true;
        }
        m_ext_cv.notify_all();
        m_ext_worker.join();
    }
    const int live = g_fsr4_live.fetch_sub(1, std::memory_order_relaxed) - 1;
    const int live_present = m_for_external_dlss
                                 ? g_fsr4_live_present.load(std::memory_order_relaxed)
                                 : g_fsr4_live_present.fetch_sub(1, std::memory_order_relaxed) - 1;
    LOG_INFO(Render_Vulkan, "FSR4_OBJ destroyed #{} after {} frames: live {} (present {})",
             m_object_id, m_frame_counter, live, live_present);
}

bool Fsr4Npu::CanServe(size_t image_count, VkExtent2D target_extent) const noexcept {
    if (!m_runtime || m_for_external_dlss || std::max<size_t>(image_count, 4) > m_image_count) {
        return false;
    }
    const auto desired = Fsr4Detail::PcHexagonFsr4Runtime::ChooseBestAvailableTier(
        target_extent.height > 0 ? target_extent.height : 1080u, 0u);
    if (Fsr4Detail::detail::SelectPcHtpPerfMode() != m_runtime->PerfMode()) {
        return false;   // bak113: the NPU Performance setting changed
    }
    if (Fsr4Detail::PcHexagonFsr4Runtime::FixedTier()) {
        return desired == m_runtime->ActiveTier();   // bak113: a fixed quality is followed both ways
    }
    return static_cast<u32>(desired) <= static_cast<u32>(m_runtime->ActiveTier());
}

int Fsr4Npu::ExtTierForScene(u32 scene_w, u32 scene_h) noexcept {   // bak119
    const auto t = Fsr4Detail::PcHexagonFsr4Runtime::TierForScene(scene_w, scene_h);
    return t ? static_cast<int>(*t) : -1;
}

bool Fsr4Npu::MatchesSceneTier(int tier) const noexcept {
    return m_runtime && static_cast<int>(m_runtime->ActiveTier()) == tier &&
           m_runtime->PerfMode() == Fsr4Detail::detail::SelectPcHtpPerfMode();
}

bool Fsr4Npu::IsNpuActive() const noexcept {
    return m_runtime && m_runtime->State() == Fsr4Detail::RuntimeState::Ready;
}

bool Fsr4Npu::ShouldUpgradeTier(u32 target_height, u32 source_height) const noexcept {
    if (!m_runtime) {
        return false;
    }
    const auto desired = Fsr4Detail::PcHexagonFsr4Runtime::ChooseBestAvailableTier(
        target_height > 0 ? target_height : 1080u, source_height);
    const auto active = m_runtime->ActiveTier();
    // bak113: the caller (Layer::ConfigureDraw) recreates the state at once (Finish + WaitIdle) when
    // this is true: a changed NPU Performance setting, a fixed FSR4 Quality that differs either way,
    // or in Auto a higher tier (monotonic upward promotion prevents thrashing with dynamic resolution)
    const char* tier_src = "Auto";
    const bool fixed = Fsr4Detail::PcHexagonFsr4Runtime::FixedTier(&tier_src).has_value();
    const std::string perf = Fsr4Detail::detail::SelectPcHtpPerfMode();
    const bool perf_changed = perf != m_runtime->PerfMode();
    const bool tier_changed = fixed ? desired != active
                                    : static_cast<u32>(desired) > static_cast<u32>(active);
    if (perf_changed || tier_changed) {
        LOG_INFO(Render_Vulkan, "FSR4 state recreated: tier {} -> {} ({}), NPU performance {} -> {}",
                 Fsr4Detail::GetTierSpec(active).tag, Fsr4Detail::GetTierSpec(desired).tag, tier_src,
                 m_runtime->PerfMode(), perf);
    }
    return perf_changed || tier_changed;
}

void Fsr4Npu::InitializePipelines(const Device& device) {
    m_linear_sampler = CreateWrappedSampler(device, VK_FILTER_LINEAR);
    m_nearest_sampler = CreateWrappedSampler(device, VK_FILTER_NEAREST);

    m_pre_shader = BuildShader(device, VULKAN_FSR4_NPU_PRE_COMP_SPV);
    m_post_shader = BuildShader(device, VULKAN_FSR4_NPU_POSTA_COMP_SPV);
    m_rcas_shader = BuildShader(device, VULKAN_FSR4_NPU_RCAS_COMP_SPV);

    m_pre_layout = CreateWrappedDescriptorSetLayout(
        device,
        {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, // 0: u_color
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, // 1: u_mv
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 2: wb
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 3: recp
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 4: hst
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 5: rpj
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 6: disto
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 7: outq
        },
        VK_SHADER_STAGE_COMPUTE_BIT);

    m_post_layout = CreateWrappedDescriptorSetLayout(
        device,
        {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, // 0: u_color
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 1: npu
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 2: rpj
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 3: distd
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 4: recout
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         // 5: hist
        },
        VK_SHADER_STAGE_COMPUTE_BIT);

    m_rcas_layout = CreateWrappedDescriptorSetLayout(
        device,
        {
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 0: inc (hist)
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 1: u_out_img
        },
        VK_SHADER_STAGE_COMPUTE_BIT);

    const size_t total_sets = kDescRingSize * 3;
    const std::array<VkDescriptorPoolSize, 3> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<u32>(kDescRingSize * 4)},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<u32>(kDescRingSize * 14)},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, static_cast<u32>(kDescRingSize * 2)},
    }};
    m_descriptor_pool = device.GetLogical().CreateDescriptorPool(VkDescriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = static_cast<u32>(total_sets),
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });

    VkDescriptorSetLayout pre_l = *m_pre_layout;
    VkDescriptorSetLayout post_l = *m_post_layout;
    VkDescriptorSetLayout rcas_l = *m_rcas_layout;
    for (auto& dt : m_desc_ring) {
        dt.pre_sets = CreateWrappedDescriptorSets(m_descriptor_pool, {&pre_l, 1});
        dt.post_sets = CreateWrappedDescriptorSets(m_descriptor_pool, {&post_l, 1});
        dt.rcas_sets = CreateWrappedDescriptorSets(m_descriptor_pool, {&rcas_l, 1});
    }

    m_pre_pipe_layout =
        CreateComputePipelineLayout(device, m_pre_layout, sizeof(PrePushConstants));
    m_post_pipe_layout =
        CreateComputePipelineLayout(device, m_post_layout, sizeof(PostPushConstants));
    m_rcas_pipe_layout =
        CreateComputePipelineLayout(device, m_rcas_layout, sizeof(RcasPushConstants));

    m_pre_pipeline = CreateWrappedComputePipeline(device, m_pre_pipe_layout, *m_pre_shader);
    m_post_pipeline = CreateWrappedComputePipeline(device, m_post_pipe_layout, *m_post_shader);
    m_rcas_pipeline = CreateWrappedComputePipeline(device, m_rcas_pipe_layout, *m_rcas_shader);
}

void Fsr4Npu::EnsureUploaded(const Device& /*device*/, vk::CommandBuffer cmdbuf) {
    if (!m_weights_uploaded && m_runtime && m_runtime->HasPass0Weights()) {
        const auto wb = m_runtime->Pass0Weights();
        auto mapped = m_weights_buffer.Mapped();
        if (mapped.size() >= wb.size()) {
            std::memcpy(mapped.data(), wb.data(), wb.size());
            m_weights_buffer.Flush();
            m_weights_uploaded = true;
        }
    }
    if (!m_initialized_gpu_state) {
        const VkDeviceSize os_pixels =
            static_cast<VkDeviceSize>(m_os_extent.width) * m_os_extent.height;
        for (size_t i = 0; i < 2; ++i) {
            cmdbuf.FillBuffer(*m_rec_buffers[i], 0, os_pixels * 4, 0x80808080u);
            cmdbuf.FillBuffer(*m_hist_buffers[i], 0, os_pixels * 8, 0u);
        }
        cmdbuf.FillBuffer(*m_reproj_buffer, 0, os_pixels * 8, 0u);
        cmdbuf.FillBuffer(*m_dist_buffer, 0, os_pixels * 4, 0u);

        const VkMemoryBarrier fill_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, fill_barrier);
        m_initialized_gpu_state = true;
    }
}

size_t Fsr4Npu::AcquireAndWriteDescriptors(const Device& device, VkImageView color_view,
                                           VkImageView mv_view, VkImageView out_img_view,
                                           size_t parity, size_t outq_slot, size_t npu_in_slot) {
    const size_t idx = m_desc_ring_idx;
    m_desc_ring_idx = (m_desc_ring_idx + 1) % kDescRingSize;
    auto& dt = m_desc_ring[idx];
    const size_t next_parity = parity ^ 1u;

    const std::array<VkDescriptorImageInfo, 4> img_infos{{
        {*m_linear_sampler, color_view, VK_IMAGE_LAYOUT_GENERAL},
        {*m_nearest_sampler, mv_view ? mv_view : color_view, VK_IMAGE_LAYOUT_GENERAL},
        {*m_linear_sampler, color_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, out_img_view, VK_IMAGE_LAYOUT_GENERAL},
    }};

    const std::array<VkDescriptorBufferInfo, 12> buf_infos{{
        {*m_weights_buffer, 0, VK_WHOLE_SIZE},
        {*m_rec_buffers[parity], 0, VK_WHOLE_SIZE},
        {*m_hist_buffers[parity], 0, VK_WHOLE_SIZE},
        {*m_reproj_buffer, 0, VK_WHOLE_SIZE},
        {*m_dist_buffer, 0, VK_WHOLE_SIZE},
        {*m_outq_ring[outq_slot].buffer, 0, VK_WHOLE_SIZE},
        // PostA buffers
        {*m_npu_out_ring[npu_in_slot], 0, VK_WHOLE_SIZE},
        {*m_reproj_buffer, 0, VK_WHOLE_SIZE},
        {*m_dist_buffer, 0, VK_WHOLE_SIZE},
        {*m_rec_buffers[next_parity], 0, VK_WHOLE_SIZE},
        {*m_hist_buffers[next_parity], 0, VK_WHOLE_SIZE},
        // RCAS buffer
        {*m_hist_buffers[next_parity], 0, VK_WHOLE_SIZE},
    }};

    const std::array<VkWriteDescriptorSet, 16> writes{{
        // Pre (8 bindings)
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_infos[0], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_infos[1], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[0], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[1], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 4, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[2], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 5, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[3], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 6, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[4], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.pre_sets[0], 7, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[5], nullptr},
        // PostA (6 bindings)
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_infos[2], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[6], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[7], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[8], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 4, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[9], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.post_sets[0], 5, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[10], nullptr},
        // RCAS (2 bindings)
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.rcas_sets[0], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_infos[11], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dt.rcas_sets[0], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_infos[3], nullptr, nullptr},
    }};
    device.GetLogical().UpdateDescriptorSets(writes, {});
    return idx;
}

VkImageView Fsr4Npu::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                          VkImage source_image, VkImageView source_image_view,
                          VkExtent2D input_image_extent, const Common::Rectangle<f32>& crop_rect) {
    (void)image_index; // slots go in draw order (m_frame_counter), see the constructor
    const size_t slot_idx = static_cast<size_t>(m_frame_counter % m_slots.size());
    auto& slot = m_slots[slot_idx];
    {   // which state drew: a change between consecutive present draws is logged (first 16, then every 600th)
        const u64 prev = g_fsr4_last_drawer.exchange(m_object_id, std::memory_order_relaxed);
        if (prev != 0 && prev != m_object_id) {
            const u64 n = g_fsr4_drawer_switches.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || n % 600 == 0) {
                LOG_INFO(Render_Vulkan, "FSR4_OBJ draw switched #{} -> #{} (switch {}, live present {})",
                         prev, m_object_id, n, g_fsr4_live_present.load(std::memory_order_relaxed));
            }
        }
    }
    const size_t parity = static_cast<size_t>(m_frame_counter & 1u);

    if (m_probe_on) {   // bak107: columns of earlier frames the GPU has finished (never waits)
        ProbeReadback(scheduler);
    }

    const bool npu_ready = IsNpuActive() && m_runtime->HasPass0Weights();
    auto& sem = scheduler.GetMasterSemaphore();

    // Poll Vulkan timeline semaphore so completed GPU Pass-0 buffers actually reach Hexagon HTP!
    bool refreshed_sem = false;
    if (npu_ready && !m_runtime->IsSyncMode()) {
        for (size_t i = 0; i < kNpuRingSize; ++i) {
            if (m_outq_ring[i].pending_for_npu && !sem.IsFree(m_outq_ring[i].gpu_tick)) {
                sem.Refresh();
                refreshed_sem = true;
                break;
            }
        }

        // Submit ONLY the freshest GPU-completed slot to Hexagon HTP and retire older ones
        std::optional<size_t> newest_ready;
        u64 newest_frame = 0;
        for (size_t i = 0; i < kNpuRingSize; ++i) {
            auto& outq = m_outq_ring[i];
            if (outq.pending_for_npu && sem.IsFree(outq.gpu_tick)) {
                outq.pending_for_npu = false;
                if (!newest_ready || outq.frame_id >= newest_frame) {
                    newest_ready = i;
                    newest_frame = outq.frame_id;
                }
            }
        }
        if (newest_ready) {
            auto& outq = m_outq_ring[*newest_ready];
            outq.buffer.Invalidate();
            (void)m_runtime->SubmitOrRun(outq.buffer.Mapped(), {});
        }

        const size_t next_npu_slot = (m_npu_read_idx + 1) % kNpuRingSize;
        if (m_runtime->FetchLatestOutput(m_fetched_npu_gen,
                                         m_npu_out_ring[next_npu_slot].Mapped())) {
            m_npu_out_ring[next_npu_slot].Flush();
            m_npu_read_idx = next_npu_slot;
        }
    }

    // Select a non-in-flight outq slot so GPU Pass-0 never overwrites a pending buffer
    size_t outq_slot = m_outq_write_idx;
    bool have_free_outq = true;
    if (npu_ready && !m_runtime->IsSyncMode()) {
        have_free_outq = false;
        if (!refreshed_sem) {
            sem.Refresh();
        }
        for (size_t attempt = 0; attempt < kNpuRingSize; ++attempt) {
            const size_t cand = (m_outq_write_idx + attempt) % kNpuRingSize;
            if (!m_outq_ring[cand].pending_for_npu && sem.IsFree(m_outq_ring[cand].gpu_tick)) {
                outq_slot = cand;
                m_outq_write_idx = (cand + 1) % kNpuRingSize;
                have_free_outq = true;
                break;
            }
        }
    } else {
        m_outq_write_idx = (m_outq_write_idx + 1) % kNpuRingSize;
    }
    const size_t npu_in_slot = m_npu_read_idx;

    const size_t desc_idx = AcquireAndWriteDescriptors(
        device, source_image_view, VK_NULL_HANDLE, *slot.image_view, parity, outq_slot,
        npu_in_slot);

    const bool extent_changed = (m_last_input_extent.width != input_image_extent.width) ||
                                (m_last_input_extent.height != input_image_extent.height) ||
                                (std::abs(m_last_crop.left - crop_rect.left) > 1e-4f) ||
                                (std::abs(m_last_crop.right - crop_rect.right) > 1e-4f) ||
                                (std::abs(m_last_crop.top - crop_rect.top) > 1e-4f) ||
                                (std::abs(m_last_crop.bottom - crop_rect.bottom) > 1e-4f);
    // Diagnostic (SNAPRYU_FSR4_DIAG_CYCLE=1): every 10 s the next of three modes, each logged once:
    // 0 full FSR4; 1 NPU output used, temporal history reset every frame (no accumulation);
    // 2 spatial only (NPU output ignored, history reset every frame). Splits "temporal wiring" from
    // "NPU output" from "the passes themselves" in one run. Off: mode 0 always
    static const bool diag_cycle = [] { const char* e = std::getenv("SNAPRYU_FSR4_DIAG_CYCLE"); return e && e[0] == '1'; }();
    int diag_mode = 0;
    if (diag_cycle) {
        static const auto t0 = std::chrono::steady_clock::now();
        // each mode held SNAPRYU_FSR4_DIAG_SECS (default 30) and shown by a square at the top left: red full, yellow no history, green no NPU
        static const long long secs = [] { const char* e = std::getenv("SNAPRYU_FSR4_DIAG_SECS"); const long long v = e ? std::atoll(e) : 0; return v > 0 ? v : 30LL; }();
        diag_mode = static_cast<int>((std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() / secs) % 3);
        static int logged = -1;
        if (diag_mode != logged) {
            logged = diag_mode;
            static const char* const names[3] = {"0 full FSR4", "1 NPU output, no temporal history", "2 spatial only, no NPU, no history"};
            LOG_INFO(Render_Vulkan, "FSR4_DIAG_CYCLE mode {}", names[diag_mode]);
        }
    }
    // The present path has no motion vectors and no jitter. FSR4's temporal blend is built for engine
    // MVs + jitter (the fsr4-hexagon reference takes them from the game's DLSS inputs and warps the
    // history with them every frame): reprojecting history in place made the learned blend flip between
    // history and the current frame under camera motion, heavy flicker. So by default the history is
    // reset every frame here (the NPU's learned upscale kernel is kept, its temporal blend has nothing
    // stale to pull in). SNAPRYU_FSR4_PRESENT_TEMPORAL=1: temporal accumulation as before. The Switch 2
    // DLSS path (RecordExternalDlss, real MVs and jitter) keeps its temporal accumulation
    static const bool present_temporal = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_PRESENT_TEMPORAL");
        const bool on = e && e[0] == '1';
        LOG_INFO(Render_Vulkan, "FSR4 present path: {} (SNAPRYU_FSR4_PRESENT_TEMPORAL={})",
                 on ? "temporal accumulation (no motion vectors)" : "per-frame, history reset every frame (no motion vectors)",
                 e ? e : "unset");
        return on;
    }();
    const bool reset_history = (m_frame_counter == 0) || extent_changed || diag_mode != 0 || !present_temporal;
    m_last_input_extent = input_image_extent;
    m_last_crop = crop_rect;

    const auto qp = m_runtime->GetQuantParams();
    // Preserve signed crop_rect orientation so NVN bottom-up (FlipV) frames stay upright!
    const f32 crop_off_x = crop_rect.left;
    const f32 crop_off_y = crop_rect.top;
    const f32 crop_sc_x = crop_rect.right - crop_rect.left;
    const f32 crop_sc_y = crop_rect.bottom - crop_rect.top;

    const f32 src_crop_w = std::abs(crop_sc_x) * static_cast<f32>(input_image_extent.width);
    const f32 src_crop_h = std::abs(crop_sc_y) * static_cast<f32>(input_image_extent.height);
    const f32 sub_off_x = (src_crop_w > static_cast<f32>(m_lr_extent.width) * 1.15f)
                              ? (0.25f * crop_sc_x / static_cast<f32>(m_lr_extent.width))
                              : 0.0f;
    const f32 sub_off_y = (src_crop_h > static_cast<f32>(m_lr_extent.height) * 1.15f)
                              ? (0.25f * crop_sc_y / static_cast<f32>(m_lr_extent.height))
                              : 0.0f;

    // bak113: the "Use NPU" setting (fsr4_use_npu), read every frame: off is diag mode 2's spatial-only
    // path (no pass 0, no NPU run, post without the NPU output)
    const bool npu_setting = Settings::values.fsr4_use_npu.GetValue();
    {
        static int logged_npu = -1;
        if (logged_npu != static_cast<int>(npu_setting)) {
            logged_npu = static_cast<int>(npu_setting);
            LOG_INFO(Render_Vulkan, "FSR4 Use NPU: {}", npu_setting ? "on (model upscale)" : "off (spatial only, no NPU run)");
        }
    }
    const bool use_npu_output = npu_ready && npu_setting &&
        (m_runtime->IsSyncMode() || m_runtime->HasAnyCompletedOutput()) && diag_mode != 2;
    // Diag mode 2 (spatial only) skips the NPU run too, not only its output
    const bool write_pass0 =
        npu_ready && npu_setting && (m_runtime->IsSyncMode() || have_free_outq) && diag_mode != 2;
    if (diag_mode == 2) {
        static bool logged_skip = false;
        if (!logged_skip) {
            logged_skip = true;
            LOG_INFO(Render_Vulkan, "FSR4_DIAG_CYCLE mode 2: NPU run skipped (no pass 0, no HTP)");
        }
    }

    const PrePushConstants pre_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .jitter_x = 0.0f,
        .jitter_y = 0.0f,
        .mv_scale_x = 0.0f,
        .mv_scale_y = 0.0f,
        .sub_uv_off_x = sub_off_x,
        .sub_uv_off_y = sub_off_y,
        .exposure = 1.0f,
        .reset = reset_history ? 1.0f : 0.0f,
        .rcp_s_in = 1.0f / qp.pass0_scale,
        .lr_w = m_lr_extent.width,
        .lr_h = m_lr_extent.height,
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .has_mv = 0u,
        .in_xor_mask = qp.in_xor_mask,
        .skip_pass0 = write_pass0 ? 0u : 1u,
    };

    const PostPushConstants post_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .jitter_x = 0.0f,
        .jitter_y = 0.0f,
        .sub_uv_off_x = sub_off_x,
        .sub_uv_off_y = sub_off_y,
        .exposure = 1.0f,
        .s_out = qp.s_out,
        .bfloor = 0.0f,
        .bftau = 0.0f,
        .lr_w = m_lr_extent.width,
        .lr_h = m_lr_extent.height,
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .out_xor_mask = qp.out_xor_mask,
        .bypass_npu = use_npu_output ? 0u : 1u,
    };

    // bak111 WORKAROUND (not a root fix): SNAPRYU_FSR4_MASK_BAD (default 1, 0 off) makes the fragment RCAS
    // replace history samples post cannot produce (foreign 4 KB page runs) with the nearest valid one
    static const bool mask_bad = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_MASK_BAD");
        const bool on = !(e && e[0] == '0');
        LOG_INFO(Render_Vulkan, "FSR4 RCAS: invalid-sample masking {} (workaround; SNAPRYU_FSR4_MASK_BAD={})",
                 on ? "on" : "off", e ? e : "unset");
        return on;
    }();
    const f32 stops = static_cast<f32>(Settings::values.fsr_sharpening_slider.GetValue()) / 100.0f;
    const RcasPushConstants rcas_pc{
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .exposure = 1.0f,
        .rcas_atten = std::exp2(-stops),
        .marker = diag_cycle ? static_cast<u32>(diag_mode + 1) : 0u,
        .mask_bad = mask_bad ? 1u : 0u,
    };

    const u32 lr_groups_x = Common::DivCeil(m_lr_extent.width, 8u);
    const u32 lr_groups_y = Common::DivCeil(m_lr_extent.height, 8u);
    const u32 os_groups_x = Common::DivCeil(m_os_extent.width, 8u);
    const u32 os_groups_y = Common::DivCeil(m_os_extent.height, 8u);

    VkImage out_image = *slot.image;
    const bool slot_was_init = slot.initialized;
    slot.initialized = true;

    VkPipeline pre_pipe = *m_pre_pipeline;
    VkPipeline post_pipe = *m_post_pipeline;
    VkPipeline rcas_pipe = *m_rcas_pipeline;
    VkPipelineLayout pre_pl = *m_pre_pipe_layout;
    VkPipelineLayout post_pl = *m_post_pipe_layout;
    VkPipelineLayout rcas_pl = *m_rcas_pipe_layout;
    VkDescriptorSet pre_ds = m_desc_ring[desc_idx].pre_sets[0];
    VkDescriptorSet post_ds = m_desc_ring[desc_idx].post_sets[0];
    VkDescriptorSet rcas_ds = m_desc_ring[desc_idx].rcas_sets[0];

    // bak104: RCAS into this image_index's colour attachment (Layer waited for its previous use,
    // layer.cpp:116, before this Draw), reading the history post writes this frame
    RcasFragRecord frag{};
    VkImageView frag_view = VK_NULL_HANDLE;
    if (m_rcas_frag && !m_frag_targets.empty()) {
        const size_t t = image_index % m_frag_targets.size();
        auto& target = m_frag_targets[t];
        const VkDescriptorBufferInfo hist_info{*m_hist_buffers[parity ^ 1u], 0, VK_WHOLE_SIZE};
        const VkWriteDescriptorSet write{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_rcas_frag_sets[t], 0, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hist_info, nullptr};
        device.GetLogical().UpdateDescriptorSets(std::array{write}, {});
        frag = RcasFragRecord{
            .on = true,
            .image = *target.image,
            .image_was_init = target.initialized,
            .framebuffer = *target.framebuffer,
            .renderpass = *m_rcas_renderpass,
            .pipeline = *m_rcas_frag_pipeline,
            .layout = *m_rcas_frag_pipe_layout,
            .set = m_rcas_frag_sets[t],
            .extent = m_os_extent,
        };
        target.initialized = true;
        frag_view = *target.image_view;
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    // Classic vkCmdBindDescriptorSets unbinds VK_EXT_descriptor_buffer on cmdbuf; invalidate
    // Scheduler state before and after so downstream passes rebind cleanly!
    scheduler.InvalidateState();

    // bak105: SNAPRYU_FSR4_SPLIT_POST (default 1): in sync mode, submit and wait between post and the
    // RCAS fragment pass, so RCAS reads post's history after a queue submission boundary
    static const bool split_post_env = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_SPLIT_POST");
        const bool on = !(e && e[0] == '0');
        LOG_INFO(Render_Vulkan, "FSR4: {} (SNAPRYU_FSR4_SPLIT_POST={})",
                 on ? "submit between post and RCAS (all modes, fragment RCAS)" : "post and RCAS in one submission",
                 e ? e : "unset");
        return on;
    }();
    const bool split_post = split_post_env && frag.on;

    if (m_img_on && frag.on) {
        // bak112: the image path. Same push values as pre_pc/post_pc, the same NPU ring, sync/async and
        // split behaviour; every GPU-to-GPU hand-off is a colour attachment sampled by the next pass.
        const ImgPushConstants img_pc{
            .crop_offset_x = crop_off_x,
            .crop_offset_y = crop_off_y,
            .crop_scale_x = crop_sc_x,
            .crop_scale_y = crop_sc_y,
            .sub_uv_off_x = sub_off_x,
            .sub_uv_off_y = sub_off_y,
            .exposure = 1.0f,
            .reset = reset_history ? 1.0f : 0.0f,
            .rcp_s_in = 1.0f / qp.pass0_scale,
            .s_out = qp.s_out,
            .lr_w = m_lr_extent.width,
            .lr_h = m_lr_extent.height,
            .os_w = m_os_extent.width,
            .os_h = m_os_extent.height,
            .in_xor_mask = qp.in_xor_mask,
            .out_xor_mask = qp.out_xor_mask,
            .bypass_npu = use_npu_output ? 0u : 1u,
            .pad0 = 0u,
        };
        // the bak111 masking is a workaround for the SSBO path: off here unless SNAPRYU_FSR4_MASK_BAD=1
        static const bool img_mask = [] {
            const char* e = std::getenv("SNAPRYU_FSR4_MASK_BAD");
            return e && e[0] == '1';
        }();
        RcasPushConstants img_rcas_pc = rcas_pc;
        img_rcas_pc.mask_bad = img_mask ? 1u : 0u;
        frag.pipeline = *m_img_pipe_rcas;
        frag.layout = *m_img_pl_rcas;
        frag.set = m_img_rcas_sets[parity];

        const size_t mi = m_img_ring_idx;
        m_img_ring_idx = (m_img_ring_idx + 1) % kDescRingSize;
        const VkDescriptorSet mulr_set = m_img_mulr_sets[mi];
        {
            const VkDescriptorImageInfo info{*m_linear_sampler, source_image_view, VK_IMAGE_LAYOUT_GENERAL};
            const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mulr_set, 0, 0, 1,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &info, nullptr, nullptr};
            device.GetLogical().UpdateDescriptorSets(std::array{write}, {});
        }
        const bool first_use = !m_img_initialized;
        m_img_initialized = true;
        const VkExtent2D lr = m_lr_extent;
        const VkExtent2D os = m_os_extent;
        const VkRenderPass rp_mulr = *m_img_rp_mulr, rp_pre = *m_img_rp_pre, rp_q = *m_img_rp_q, rp_post = *m_img_rp_post;
        const VkFramebuffer fb_mulr = *m_img_fb_mulr, fb_pre = *m_img_fb_pre, fb_q = *m_img_fb_q,
                            fb_post = *m_img_fb_post[parity];
        const VkPipeline pipe_mulr = *m_img_pipe_mulr, pipe_pre = *m_img_pipe_pre, pipe_q = *m_img_pipe_q,
                         pipe_post = *m_img_pipe_post;
        const VkPipelineLayout pl_mulr = *m_img_pl_mulr, pl_pre = *m_img_pl_pre, pl_post = *m_img_pl_post;
        const VkDescriptorSet pre_set = m_img_pre_sets[parity], post_set = m_img_post_sets[0];
        const VkImage q_image = *m_img_q.image, npu_image = *m_img_npu.image;
        const std::array<VkImage, 2> hist_images{*m_img_hist[0].image, *m_img_hist[1].image};
        const std::array<VkImage, 2> rec_images{*m_img_rec[0].image, *m_img_rec[1].image};
        const VkBuffer outq_buf = *m_outq_ring[outq_slot].buffer;
        const VkBuffer npu_buf = *m_npu_out_ring[npu_in_slot];
        const bool upload_npu = use_npu_output;

        // prep: weights, the start state of the ping-pong images, the source, mulr, pre, pass0 (+ outq copy)
        auto record_front = [=, this, &device](vk::CommandBuffer cmdbuf) {
            EnsureUploaded(device, cmdbuf);
            if (first_use) {
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                std::array<VkImageMemoryBarrier, 5> to_general{};
                for (size_t i = 0; i < 2; ++i) {
                    to_general[i] = MakeColorBarrier(hist_images[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                                     VK_ACCESS_TRANSFER_WRITE_BIT);
                    to_general[2 + i] = MakeColorBarrier(rec_images[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                                         VK_ACCESS_TRANSFER_WRITE_BIT);
                }
                to_general[4] = MakeColorBarrier(npu_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                                 VK_ACCESS_TRANSFER_WRITE_BIT);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {},
                                       to_general);
                VkClearColorValue zero{};
                VkClearColorValue half{};
                half.float32[0] = half.float32[1] = half.float32[2] = half.float32[3] = 128.0f / 255.0f;
                for (size_t i = 0; i < 2; ++i) {
                    cmdbuf.ClearColorImage(hist_images[i], VK_IMAGE_LAYOUT_GENERAL, zero, range);
                    cmdbuf.ClearColorImage(rec_images[i], VK_IMAGE_LAYOUT_GENERAL, half, range);   // 0x80 bytes
                }
                cmdbuf.ClearColorImage(npu_image, VK_IMAGE_LAYOUT_GENERAL, zero, range);
                const VkMemoryBarrier clear_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, clear_bar);
            }
            TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
            RecordImgPass(cmdbuf, rp_mulr, fb_mulr, lr, pipe_mulr, pl_mulr, mulr_set, img_pc);
            RecordImgPass(cmdbuf, rp_pre, fb_pre, os, pipe_pre, pl_pre, pre_set, img_pc);
            if (write_pass0) {
                RecordImgPass(cmdbuf, rp_q, fb_q, lr, pipe_q, pl_pre, pre_set, img_pc);
                const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {lr.width, lr.height, 1}};
                cmdbuf.CopyImageToBuffer(q_image, VK_IMAGE_LAYOUT_GENERAL, outq_buf, copy);
                const VkMemoryBarrier host_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_ACCESS_HOST_READ_BIT};
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, host_bar);
            }
        };
        // the NPU output upload (host-written buffer -> image) when post uses it, then post (+ RCAS)
        auto record_back = [=](vk::CommandBuffer cmdbuf) {
            if (upload_npu) {
                const VkBufferMemoryBarrier host_bar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT,
                                                     VK_ACCESS_TRANSFER_READ_BIT, VK_QUEUE_FAMILY_IGNORED,
                                                     VK_QUEUE_FAMILY_IGNORED, npu_buf, 0, VK_WHOLE_SIZE};
                const auto to_dst = MakeColorBarrier(npu_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                                     VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, host_bar, to_dst);
                const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {os.width, os.height, 1}};
                cmdbuf.CopyBufferToImage(npu_buf, npu_image, VK_IMAGE_LAYOUT_GENERAL, copy);
                const auto to_read = MakeColorBarrier(npu_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, to_read);
            }
            RecordImgPass(cmdbuf, rp_post, fb_post, os, pipe_post, pl_post, post_set, img_pc);
            if (!split_post) {
                RecordRcasFrag(cmdbuf, frag, img_rcas_pc);
            }
        };

        static bool logged_img = false;
        if (!logged_img) {
            logged_img = true;
            LOG_INFO(Render_Vulkan, "FSR4 image path: first frame ({} mode, split {})",
                     (write_pass0 && m_runtime->IsSyncMode()) ? "sync" : "async/no-NPU", split_post ? "on" : "off");
        }
        if (write_pass0 && m_runtime->IsSyncMode()) {
            scheduler.Record(record_front);
            scheduler.Finish();
            m_outq_ring[outq_slot].buffer.Invalidate();
            (void)m_runtime->SubmitOrRun(m_outq_ring[outq_slot].buffer.Mapped(),
                                         m_npu_out_ring[npu_in_slot].Mapped());
            m_npu_out_ring[npu_in_slot].Flush();
            scheduler.InvalidateState();
            scheduler.Record(record_back);
        } else {
            scheduler.Record(record_front);
            scheduler.Record(record_back);
            if (write_pass0) {
                m_outq_ring[outq_slot].gpu_tick = scheduler.CurrentTick();
                m_outq_ring[outq_slot].frame_id = m_frame_counter;
                m_outq_ring[outq_slot].pending_for_npu = true;
            }
        }
        if (split_post) {
            scheduler.Finish();
            scheduler.InvalidateState();
            scheduler.Record([=](vk::CommandBuffer cmdbuf) { RecordRcasFrag(cmdbuf, frag, img_rcas_pc); });
        }
        if (m_probe_on) {   // bak112: the bak107 column probe reading the history image
            ProbeRecord(scheduler, source_image, input_image_extent.width, input_image_extent.height,
                        parity ^ 1u, image_index % m_frag_targets.size(), diag_mode, hist_images[parity ^ 1u]);
        }
        scheduler.InvalidateState();
        ++m_frame_counter;
        return frag_view;
    }

    if (write_pass0 && m_runtime->IsSyncMode()) {
        scheduler.Record([=, this, &device](vk::CommandBuffer cmdbuf) {
            EnsureUploaded(device, cmdbuf);
            TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pre_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, pre_pl, 0, pre_ds, {});
            cmdbuf.PushConstants(pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, pre_pc);
            cmdbuf.Dispatch(lr_groups_x, lr_groups_y, 1);
            const VkMemoryBarrier host_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, host_bar);
        });
        const auto t_wait = std::chrono::steady_clock::now();
        scheduler.Finish();
        const auto t_gpu = std::chrono::steady_clock::now();

        m_outq_ring[outq_slot].buffer.Invalidate();
        (void)m_runtime->SubmitOrRun(m_outq_ring[outq_slot].buffer.Mapped(),
                                     m_npu_out_ring[npu_in_slot].Mapped());
        m_npu_out_ring[npu_in_slot].Flush();
        {   // sync mode's cost per frame: the GPU wait plus the NPU run, every 10 s
            static u64 n = 0;
            static double sum_gpu = 0.0, sum_all = 0.0, max_all = 0.0;
            static auto t_log = std::chrono::steady_clock::now();
            const auto t_end = std::chrono::steady_clock::now();
            const double gpu_ms = std::chrono::duration<double, std::milli>(t_gpu - t_wait).count();
            const double all_ms = std::chrono::duration<double, std::milli>(t_end - t_wait).count();
            ++n; sum_gpu += gpu_ms; sum_all += all_ms; max_all = std::max(max_all, all_ms);
            if (t_end - t_log >= std::chrono::seconds(10)) {
                LOG_INFO(Render_Vulkan, "FSR4_SYNC_STATS frames={} wait avg={:.2f}ms (GPU {:.2f}ms, NPU {:.2f}ms) max={:.2f}ms",
                         n, sum_all / static_cast<double>(n), sum_gpu / static_cast<double>(n),
                         (sum_all - sum_gpu) / static_cast<double>(n), max_all);
                n = 0; sum_gpu = sum_all = max_all = 0.0; t_log = t_end;
            }
        }

        scheduler.InvalidateState();
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            const auto out_prep = MakeColorBarrier(
                out_image, slot_was_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, slot_was_init ? VK_ACCESS_SHADER_READ_BIT : 0,
                VK_ACCESS_SHADER_WRITE_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, out_prep);

            const VkMemoryBarrier in_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, in_bar);

            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, post_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, post_pl, 0, post_ds, {});
            cmdbuf.PushConstants(post_pl, VK_SHADER_STAGE_COMPUTE_BIT, post_pc);
            cmdbuf.Dispatch(os_groups_x, os_groups_y, 1);

            const VkMemoryBarrier mid_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, mid_bar);

            if (frag.on) {
                if (!split_post) {
                    RecordRcasFrag(cmdbuf, frag, rcas_pc);
                }
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, rcas_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, rcas_pl, 0, rcas_ds, {});
            cmdbuf.PushConstants(rcas_pl, VK_SHADER_STAGE_COMPUTE_BIT, rcas_pc);
            cmdbuf.Dispatch(os_groups_x, os_groups_y, 1);

            const auto img_bar = MakeColorBarrier(
                out_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, img_bar);
        });
        if (split_post) {
            const auto t_split = std::chrono::steady_clock::now();
            scheduler.Finish();
            scheduler.InvalidateState();
            scheduler.Record([=](vk::CommandBuffer cmdbuf) { RecordRcasFrag(cmdbuf, frag, rcas_pc); });
            static u64 n_split = 0;
            static double sum_split = 0.0, max_split = 0.0;
            static auto t_split_log = std::chrono::steady_clock::now();
            const auto t_now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t_now - t_split).count();
            ++n_split; sum_split += ms; max_split = std::max(max_split, ms);
            if (t_now - t_split_log >= std::chrono::seconds(10)) {
                LOG_INFO(Render_Vulkan, "FSR4_SPLIT_STATS frames={} post wait avg={:.2f}ms max={:.2f}ms",
                         n_split, sum_split / static_cast<double>(n_split), max_split);
                n_split = 0; sum_split = max_split = 0.0; t_split_log = t_now;
            }
        }
    } else {
        // Default high-FPS async pipelined PC mode (Adreno GPU and Hexagon HTP run concurrently)
        scheduler.Record([=, this, &device](vk::CommandBuffer cmdbuf) {
            EnsureUploaded(device, cmdbuf);
            TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
            const auto out_prep = MakeColorBarrier(
                out_image, slot_was_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, slot_was_init ? VK_ACCESS_SHADER_READ_BIT : 0,
                VK_ACCESS_SHADER_WRITE_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, out_prep);

            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pre_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, pre_pl, 0, pre_ds, {});
            cmdbuf.PushConstants(pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, pre_pc);
            cmdbuf.Dispatch(lr_groups_x, lr_groups_y, 1);

            const VkMemoryBarrier pre_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_HOST_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_HOST_BIT,
                                   0, pre_bar);

            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, post_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, post_pl, 0, post_ds, {});
            cmdbuf.PushConstants(post_pl, VK_SHADER_STAGE_COMPUTE_BIT, post_pc);
            cmdbuf.Dispatch(os_groups_x, os_groups_y, 1);

            const VkMemoryBarrier post_bar{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, post_bar);

            if (frag.on) {
                if (!split_post) {
                    RecordRcasFrag(cmdbuf, frag, rcas_pc);
                }
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, rcas_pipe);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, rcas_pl, 0, rcas_ds, {});
            cmdbuf.PushConstants(rcas_pl, VK_SHADER_STAGE_COMPUTE_BIT, rcas_pc);
            cmdbuf.Dispatch(os_groups_x, os_groups_y, 1);

            const auto img_bar = MakeColorBarrier(
                out_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, img_bar);
        });

        if (write_pass0) {
            m_outq_ring[outq_slot].gpu_tick = scheduler.CurrentTick();
            m_outq_ring[outq_slot].frame_id = m_frame_counter;
            m_outq_ring[outq_slot].pending_for_npu = true;
        }
        if (split_post) {   // bak105: the same submit between post and RCAS here (mode 2 / async)
            scheduler.Finish();
            scheduler.InvalidateState();
            scheduler.Record([=](vk::CommandBuffer cmdbuf) { RecordRcasFrag(cmdbuf, frag, rcas_pc); });
        }
    }

    if (m_probe_on && frag.on) {   // bak107: this frame's middle column of source, history and output
        ProbeRecord(scheduler, source_image, input_image_extent.width, input_image_extent.height,
                    parity ^ 1u, image_index % m_frag_targets.size(), diag_mode);
    }

    scheduler.InvalidateState();
    ++m_frame_counter;
    return frag_view != VK_NULL_HANDLE ? frag_view : *slot.image_view;
}

bool Fsr4Npu::RecordExternalDlss(const Device& device, VkCommandBuffer raw_cmdbuf,
                                 const nvn_eden_dlss_params& params) {
#ifdef SNAPRYU_NVN_HOST
    if (!Settings::values.fsr4_use_npu.GetValue() ||
        !raw_cmdbuf || !params.color_view || !params.out_image || params.color_w == 0 ||
        params.color_h == 0 || params.out_w == 0 || params.out_h == 0) {
        return false;
    }
    if (!IsNpuActive() || !m_runtime->HasPass0Weights()) {
        return false; // Let NVN2 replay_dlss use its native hardware blit until NPU is Ready
    }

    vk::CommandBuffer cmdbuf{raw_cmdbuf, device.GetDispatchLoader()};
    EnsureUploaded(device, cmdbuf);

    // Rotate across 4 slots; submit slot from 2 frames ago (guaranteed retired by NVN2 frame ring)
    const size_t outq_slot = m_outq_write_idx;
    const size_t retired_slot = (m_outq_write_idx + 2) % kNpuRingSize;
    m_outq_write_idx = (m_outq_write_idx + 1) % kNpuRingSize;
    if (m_frame_counter >= 2) {
        m_outq_ring[retired_slot].buffer.Invalidate();
        (void)m_runtime->SubmitOrRun(m_outq_ring[retired_slot].buffer.Mapped(), {});
    }

    const size_t next_npu_slot = (m_npu_read_idx + 1) % kNpuRingSize;
    if (m_runtime->FetchLatestOutput(m_fetched_npu_gen,
                                     m_npu_out_ring[next_npu_slot].Mapped())) {
        m_npu_out_ring[next_npu_slot].Flush();
        m_npu_read_idx = next_npu_slot;
    }
    const size_t npu_in_slot = m_npu_read_idx;

    const size_t slot_idx = static_cast<size_t>(m_frame_counter % m_slots.size());
    const size_t parity = static_cast<size_t>(m_frame_counter & 1u);
    auto& slot = m_slots[slot_idx];
    const bool slot_was_init = slot.initialized;
    slot.initialized = true;

    const auto color_view = reinterpret_cast<VkImageView>(params.color_view);
    const auto mv_view = reinterpret_cast<VkImageView>(params.mv_view);
    const auto dst_image = reinterpret_cast<VkImage>(params.out_image);

    const size_t desc_idx = AcquireAndWriteDescriptors(
        device, color_view, mv_view, *slot.image_view, parity, outq_slot, npu_in_slot);

    const auto qp = m_runtime->GetQuantParams();
    const f32 expo = (params.pre_exposure > 1e-5f) ? params.pre_exposure : 1.0f;
    const bool has_mv = (mv_view != VK_NULL_HANDLE);
    const u32 src_w = (params.rect[2] > params.rect[0])
                          ? (params.rect[2] - params.rect[0] + 1u)
                          : params.color_w;
    const u32 src_h = (params.rect[3] > params.rect[1])
                          ? (params.rect[3] - params.rect[1] + 1u)
                          : params.color_h;
    const f32 crop_off_x = static_cast<f32>(params.rect[0]) / static_cast<f32>(params.color_w);
    const f32 crop_off_y = static_cast<f32>(params.rect[1]) / static_cast<f32>(params.color_h);
    const f32 crop_sc_x = static_cast<f32>(src_w) / static_cast<f32>(params.color_w);
    const f32 crop_sc_y = static_cast<f32>(src_h) / static_cast<f32>(params.color_h);
    const f32 sub_off_x = (static_cast<f32>(src_w) > static_cast<f32>(m_lr_extent.width) * 1.15f)
                              ? (0.25f * crop_sc_x / static_cast<f32>(m_lr_extent.width))
                              : 0.0f;
    const f32 sub_off_y = (static_cast<f32>(src_h) > static_cast<f32>(m_lr_extent.height) * 1.15f)
                              ? (0.25f * crop_sc_y / static_cast<f32>(m_lr_extent.height))
                              : 0.0f;
    const f32 mv_sx = has_mv ? (params.mv_scale[0] / static_cast<f32>(src_w)) : 0.0f;
    const f32 mv_sy = has_mv ? (params.mv_scale[1] / static_cast<f32>(src_h)) : 0.0f;
    const bool reset = (params.reset != 0) || (m_frame_counter == 0);
    const bool use_npu = m_runtime->HasAnyCompletedOutput();

    const PrePushConstants pre_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .jitter_x = params.jitter[0],
        .jitter_y = params.jitter[1],
        .mv_scale_x = mv_sx,
        .mv_scale_y = mv_sy,
        .sub_uv_off_x = sub_off_x,
        .sub_uv_off_y = sub_off_y,
        .exposure = expo,
        .reset = reset ? 1.0f : 0.0f,
        .rcp_s_in = 1.0f / qp.pass0_scale,
        .lr_w = m_lr_extent.width,
        .lr_h = m_lr_extent.height,
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .has_mv = has_mv ? 1u : 0u,
        .in_xor_mask = qp.in_xor_mask,
        .skip_pass0 = 0u,
    };

    const PostPushConstants post_pc{
        .crop_offset_x = crop_off_x,
        .crop_offset_y = crop_off_y,
        .crop_scale_x = crop_sc_x,
        .crop_scale_y = crop_sc_y,
        .jitter_x = params.jitter[0],
        .jitter_y = params.jitter[1],
        .sub_uv_off_x = sub_off_x,
        .sub_uv_off_y = sub_off_y,
        .exposure = expo,
        .s_out = qp.s_out,
        .bfloor = 0.0f,
        .bftau = 0.0f,
        .lr_w = m_lr_extent.width,
        .lr_h = m_lr_extent.height,
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .out_xor_mask = qp.out_xor_mask,
        .bypass_npu = use_npu ? 0u : 1u,
    };

    const f32 stops = static_cast<f32>(Settings::values.fsr_sharpening_slider.GetValue()) / 100.0f;
    const RcasPushConstants rcas_pc{
        .os_w = m_os_extent.width,
        .os_h = m_os_extent.height,
        .exposure = expo,
        .rcas_atten = std::exp2(-stops),
    };

    const auto out_prep = MakeColorBarrier(
        *slot.image, slot_was_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL, slot_was_init ? VK_ACCESS_TRANSFER_READ_BIT : 0,
        VK_ACCESS_SHADER_WRITE_BIT);
    const VkMemoryBarrier pre_in_bar{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, pre_in_bar, nullptr, out_prep);

    const u32 lr_gx = Common::DivCeil(m_lr_extent.width, 8u);
    const u32 lr_gy = Common::DivCeil(m_lr_extent.height, 8u);
    const u32 os_gx = Common::DivCeil(m_os_extent.width, 8u);
    const u32 os_gy = Common::DivCeil(m_os_extent.height, 8u);

    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_pre_pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_pre_pipe_layout, 0,
                              m_desc_ring[desc_idx].pre_sets[0], {});
    cmdbuf.PushConstants(*m_pre_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, pre_pc);
    cmdbuf.Dispatch(lr_gx, lr_gy, 1);

    const VkMemoryBarrier mid_bar{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0,
                           mid_bar);

    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_post_pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_post_pipe_layout, 0,
                              m_desc_ring[desc_idx].post_sets[0], {});
    cmdbuf.PushConstants(*m_post_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, post_pc);
    cmdbuf.Dispatch(os_gx, os_gy, 1);

    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, mid_bar);

    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_rcas_pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_rcas_pipe_layout, 0,
                              m_desc_ring[desc_idx].rcas_sets[0], {});
    cmdbuf.PushConstants(*m_rcas_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, rcas_pc);
    cmdbuf.Dispatch(os_gx, os_gy, 1);

    // Blit/transfer upscaled RGBA16F output into game's OP_DLSS target image (GENERAL layout)
    const std::array<VkImageMemoryBarrier, 2> before_blit{{
        MakeColorBarrier(*slot.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
        MakeColorBarrier(dst_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT),
    }};
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before_blit);

    const s32 dst_x0 = static_cast<s32>(params.rect[4]);
    const s32 dst_y0 = static_cast<s32>(params.rect[5]);
    const s32 dst_x1 = (params.rect[6] > params.rect[4])
                           ? static_cast<s32>(params.rect[6] + 1u)
                           : static_cast<s32>(params.out_w);
    const s32 dst_y1 = (params.rect[7] > params.rect[5])
                           ? static_cast<s32>(params.rect[7] + 1u)
                           : static_cast<s32>(params.out_h);
    const VkImageBlit blit_region{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<s32>(m_os_extent.width),
                        static_cast<s32>(m_os_extent.height), 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{dst_x0, dst_y0, 0}, {dst_x1, dst_y1, 1}},
    };
    cmdbuf.BlitImage(*slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, blit_region, VK_FILTER_LINEAR);

    const std::array<VkImageMemoryBarrier, 2> after_blit{{
        MakeColorBarrier(*slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT),
        MakeColorBarrier(dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT),
    }};
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           {}, {}, after_blit);

    MarkGamePassActiveNow();
    ++m_frame_counter;
    return true;
#else
    (void)device;
    (void)raw_cmdbuf;
    (void)params;
    return false;
#endif
}

// bak116: TotK's in-frame FSR4 (gfx_vk_totkup.inc). The bak112 image path recorded into the NVN host's command
// buffer: every GPU-to-GPU hand-off is a colour attachment written by a fragment render pass and sampled by the next;
// the NPU's input and output stay host-visible buffers moved by transfer copies (as on the present path).
// The NVN host cannot wait for its own command buffer in the middle of recording it, so the NPU runs one frame
// behind, consistently: this call first finishes the previous frame (its pass 0 output, read once the caller saw
// that frame's commands complete, goes through the NPU synchronously here; then post with that frame's jitter and
// RCAS into the output image), then records this frame's mulr (HDR mapped into 0..1), motion vectors, pre (history
// reprojected by them) and pass 0. The picture returned is therefore the previous frame's scene, whole and
// self-consistent (its colour, motion, jitter and NPU output all from that frame); the HUD drawn over it is current.
int Fsr4Npu::RecordExternalImages(const Device& device, nvn_eden_fsr4_ext& p) {
#ifdef SNAPRYU_NVN_HOST
    p.ret_view = nullptr;
    p.ret_image = nullptr;
    p.ret_w = p.ret_h = 0;
    p.ret_npu = 0;
    p.ret_npu_ms = 0.0f;
    p.ret_block_ms = 0.0f;
    if (!m_ext_images || !m_img_on || m_frag_targets.empty() || !p.cmdbuf || !p.color_view ||
        !p.depth_view || p.color_w == 0 || p.color_h == 0) {
        return 0;
    }
    if (!IsNpuActive() || !m_runtime->HasPass0Weights()) {
        return 0;
    }
    if (p.stage == 4) {   // bak120: the input's part was sent (with its fence) or not: the worker takes it
        const size_t slot = m_ext.outq;
        // A skipped slot may still belong to a job from the previous lap.
        if (!m_ext.valid || !m_ext.wrote_q) {
            return 1;
        }
        if (p.fence_sent) {
            {
                std::scoped_lock lk{m_ext_mu};
                m_ext_slot_state[slot].store(1, std::memory_order_release);
                m_ext_jobs.push_back(slot);
            }
            m_ext_cv.notify_all();
        } else {
            m_ext_slot_state[slot].store(3, std::memory_order_release);
        }
        return 1;
    }
    vk::CommandBuffer cmdbuf{reinterpret_cast<VkCommandBuffer>(p.cmdbuf), device.GetDispatchLoader()};
    EnsureUploaded(device, cmdbuf);
    const auto qp = m_runtime->GetQuantParams();
    const VkExtent2D lr = m_lr_extent;
    const VkExtent2D os = m_os_extent;
    const bool npu_setting = Settings::values.fsr4_use_npu.GetValue();
    const VkMemoryBarrier all_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    auto full_barrier = [&] {
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, all_bar);
    };
    full_barrier();   // the scene's colour and depth are written; our images' previous readers are done

    if (!m_img_initialized) {   // the ping-pong images, the NPU image and the motion image: GENERAL, cleared
        m_img_initialized = true;
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        std::array<VkImageMemoryBarrier, 6> to_general{};
        for (size_t i = 0; i < 2; ++i) {
            to_general[i] = MakeColorBarrier(*m_img_hist[i].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                             VK_ACCESS_TRANSFER_WRITE_BIT);
            to_general[2 + i] = MakeColorBarrier(*m_img_rec[i].image, VK_IMAGE_LAYOUT_UNDEFINED,
                                                 VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        to_general[4] = MakeColorBarrier(*m_img_npu.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                         VK_ACCESS_TRANSFER_WRITE_BIT);
        to_general[5] = MakeColorBarrier(*m_img_mv.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                         VK_ACCESS_TRANSFER_WRITE_BIT);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, to_general);
        VkClearColorValue zero{};
        VkClearColorValue half{};
        half.float32[0] = half.float32[1] = half.float32[2] = half.float32[3] = 128.0f / 255.0f;
        for (size_t i = 0; i < 2; ++i) {
            cmdbuf.ClearColorImage(*m_img_hist[i].image, VK_IMAGE_LAYOUT_GENERAL, zero, range);
            cmdbuf.ClearColorImage(*m_img_rec[i].image, VK_IMAGE_LAYOUT_GENERAL, half, range);
        }
        cmdbuf.ClearColorImage(*m_img_npu.image, VK_IMAGE_LAYOUT_GENERAL, zero, range);
        cmdbuf.ClearColorImage(*m_img_mv.image, VK_IMAGE_LAYOUT_GENERAL, zero, range);
        full_barrier();
        m_ext.valid = false;
    }

    int result = 1;
    // bak118: p.stage 1 records this frame's input only; 2 finishes the input recorded last (this frame's, once the caller
    // split its submission there and waited for it: the same frame, no frame of delay); 0 both, one frame behind (bak116)
    // ---- the previous (stage 0) or this (stage 2) frame's input: NPU (CPU, synchronous), post, RCAS into the output image
    if (p.stage != 1 && m_ext.valid && p.prev_valid) {
        bool use_npu = false;
        if (p.stage == 3) {   // bak120: the worker's NPU output for the previous frame's input; waited for up to 8 ms when late
            if (m_ext.wrote_q && npu_setting) {
                const size_t slot = m_ext.outq;
                const auto t0 = std::chrono::steady_clock::now();
                {
                    std::unique_lock lk{m_ext_mu};
                    if (m_ext_cv.wait_for(lk, std::chrono::milliseconds(8), [&] {
                            return m_ext_slot_state[slot].load(std::memory_order_acquire) != 1;
                        })) {
                        use_npu = m_ext_slot_state[slot].load(std::memory_order_acquire) == 2;
                        if (use_npu) {
                            p.ret_npu_ms = m_ext_slot_ms[slot];
                        }
                    }
                }
                p.ret_block_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } else if (m_ext.wrote_q && p.prev_done && npu_setting) {
            auto& outq = m_outq_ring[m_ext.outq];
            const auto t0 = std::chrono::steady_clock::now();
            outq.buffer.Invalidate();
            use_npu = m_runtime->SubmitOrRun(outq.buffer.Mapped(), m_npu_out_ring[m_ext.outq].Mapped());
            m_npu_out_ring[m_ext.outq].Flush();
            p.ret_npu_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        ImgPushConstants ppc;
        std::memcpy(&ppc, m_ext.pc.data(), sizeof ppc);
        ppc.bypass_npu = use_npu ? 0u : 1u;
        if (use_npu) {   // the NPU output: host-written buffer -> R32G32_UINT image (post samples it)
            const VkBuffer npu_buf = *m_npu_out_ring[m_ext.outq];
            const VkBufferMemoryBarrier host_bar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT,
                                                 VK_ACCESS_TRANSFER_READ_BIT, VK_QUEUE_FAMILY_IGNORED,
                                                 VK_QUEUE_FAMILY_IGNORED, npu_buf, 0, VK_WHOLE_SIZE};
            const auto to_dst = MakeColorBarrier(*m_img_npu.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, host_bar, to_dst);
            const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {os.width, os.height, 1}};
            cmdbuf.CopyBufferToImage(npu_buf, *m_img_npu.image, VK_IMAGE_LAYOUT_GENERAL, copy);
            const auto to_read = MakeColorBarrier(*m_img_npu.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, to_read);
        }
        const size_t pp = m_ext.parity;
        RecordImgPass(cmdbuf, *m_img_rp_post, *m_img_fb_post[pp], os, *m_img_pipe_post, *m_img_pl_post,
                      m_img_post_sets[0], ppc);
        // bak117: the picture the game samples is exactly twice the scene on a padded axis (1920x1072 for a 960x536 scene):
        // the rows FSR4 made from padding stay out of it, and the game's own scaling maps the scene's rows onto its output
        // as it would its 536-row light target
        const VkExtent2D out_ext{m_ext.one_x ? std::min(os.width, 2u * m_ext.src_w) : os.width,
                                 m_ext.one_y ? std::min(os.height, 2u * m_ext.src_h) : os.height};
        if (!m_ext_out.image || m_ext_out_extent.width != out_ext.width || m_ext_out_extent.height != out_ext.height) {
            if (m_ext_out.image) {   // a new size: the old target may still be read by submitted frames
                device.GetLogical().WaitIdle();
            }
            m_ext_out.image = m_memory_allocator.CreateImage(VkImageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .extent = {out_ext.width, out_ext.height, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            });
            m_ext_out.view = CreateWrappedImageView(device, m_ext_out.image, VK_FORMAT_R16G16B16A16_SFLOAT);
            m_ext_out_fb = CreateWrappedFramebuffer(device, m_rcas_renderpass, m_ext_out.view, out_ext);
            m_ext_out_extent = out_ext;
            m_ext_out_init = false;
            LOG_INFO(Render_Vulkan, "bak117: TotK FSR4 output {}x{} (scene {}x{}, model {}x{} -> {}x{}{})", out_ext.width, out_ext.height,
                     m_ext.src_w, m_ext.src_h, lr.width, lr.height, os.width, os.height,
                     (m_ext.one_x || m_ext.one_y) ? ", the scene mapped 1:1 onto the model input, edge rows/columns padded" : "");
        }
        const f32 stops = static_cast<f32>(Settings::values.fsr_sharpening_slider.GetValue()) / 100.0f;
        RcasPushConstants rpc{
            .os_w = os.width,
            .os_h = os.height,
            .exposure = 1.0f,
            .rcas_atten = std::exp2(-stops),
        };
        rpc.hdr_unmap = ppc.hdr_map;
        const RcasFragRecord frag{
            .on = true,
            .image = *m_ext_out.image,
            .image_was_init = m_ext_out_init,
            .framebuffer = *m_ext_out_fb,
            .renderpass = *m_rcas_renderpass,
            .pipeline = *m_img_pipe_rcas,
            .layout = *m_img_pl_rcas,
            .set = m_img_rcas_sets[pp],
            .extent = out_ext,
        };
        m_ext_out_init = true;
        RecordRcasFrag(cmdbuf, frag, rpc);
        p.ret_view = reinterpret_cast<void*>(static_cast<VkImageView>(*m_ext_out.view));
        p.ret_image = reinterpret_cast<void*>(static_cast<VkImage>(*m_ext_out.image));
        p.ret_w = out_ext.width;
        p.ret_h = out_ext.height;
        // bak119: a model output wider than the game's scaling target (1440 tier: 2560x1440 for 1920x1080) is brought to the
        // target's width (height in proportion) by a Lanczos-2 render pass; the game's scaling draw then samples that image
        if (p.out_w && out_ext.width > p.out_w && m_img_pipe_down) {
            const VkExtent2D dn{p.out_w, std::max(1u, std::min(p.out_h ? p.out_h : out_ext.height,
                                                                (out_ext.height * p.out_w + out_ext.width / 2) / out_ext.width))};
            bool remade = false;
            if (!m_ext_down.image || m_ext_down_extent.width != dn.width || m_ext_down_extent.height != dn.height) {
                if (m_ext_down.image) {
                    device.GetLogical().WaitIdle();
                }
                m_ext_down.image = m_memory_allocator.CreateImage(VkImageCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .imageType = VK_IMAGE_TYPE_2D,
                    .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                    .extent = {dn.width, dn.height, 1},
                    .mipLevels = 1,
                    .arrayLayers = 1,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .tiling = VK_IMAGE_TILING_OPTIMAL,
                    .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                });
                m_ext_down.view = CreateWrappedImageView(device, m_ext_down.image, VK_FORMAT_R16G16B16A16_SFLOAT);
                m_ext_down_fb = CreateWrappedFramebuffer(device, m_rcas_renderpass, m_ext_down.view, dn);
                m_ext_down_extent = dn;
                m_ext_down_init = false;
                remade = true;
                LOG_INFO(Render_Vulkan, "bak119: TotK FSR4 output {}x{} brought to the game's scaling target {}x{} (Lanczos-2 render pass, linear light, clamped to the central taps)",
                         out_ext.width, out_ext.height, dn.width, dn.height);
            }
            if (remade || m_ext_down_src != static_cast<VkImageView>(*m_ext_out.view)) {   // after a remake (and its device wait): not in use
                m_ext_down_src = *m_ext_out.view;
                const VkDescriptorImageInfo info{*m_nearest_sampler, m_ext_down_src, VK_IMAGE_LAYOUT_GENERAL};
                const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_img_down_sets[0], 0, 0, 1,
                                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &info, nullptr, nullptr};
                device.GetLogical().UpdateDescriptorSets(std::array{write}, {});
            }
            full_barrier();   // RCAS's writes before the downscale reads them
            TransitionImageLayout(cmdbuf, *m_ext_down.image, VK_IMAGE_LAYOUT_GENERAL,
                                  m_ext_down_init ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED);
            m_ext_down_init = true;
            const DownPushConstants dpc{static_cast<f32>(out_ext.width), static_cast<f32>(out_ext.height),
                                        static_cast<f32>(dn.width), static_cast<f32>(dn.height)};
            BeginRenderPass(cmdbuf, *m_rcas_renderpass, *m_ext_down_fb, dn);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_img_pipe_down);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_img_pl_down, 0, m_img_down_sets[0], {});
            cmdbuf.PushConstants(*m_img_pl_down, VK_SHADER_STAGE_FRAGMENT_BIT, dpc);
            cmdbuf.Draw(3, 1, 0, 0);
            cmdbuf.EndRenderPass();
            TransitionImageLayout(cmdbuf, *m_ext_down.image, VK_IMAGE_LAYOUT_GENERAL);
            p.ret_view = reinterpret_cast<void*>(static_cast<VkImageView>(*m_ext_down.view));
            p.ret_image = reinterpret_cast<void*>(static_cast<VkImage>(*m_ext_down.image));
            p.ret_w = dn.width;
            p.ret_h = dn.height;
        }
        p.ret_npu = use_npu ? 1 : 0;
        result = 2;
        full_barrier();
    }
    if (p.stage == 2) {   // bak118: the finish alone
        MarkGamePassActiveNow();
        return result == 2 ? 2 : 0;
    }

    // ---- this frame: mulr, motion vectors, pre, pass 0 (copied into the NPU input buffer)
    const size_t parity = m_ext.valid && p.prev_valid ? (m_ext.parity ^ 1u) : 0u;
    const bool reset = p.reset != 0 || !(m_ext.valid && p.prev_valid);
    const bool has_mv = p.mv_ok != 0 && !reset;
    const u32 src_w = p.color_w, src_h = p.color_h;
    // bak117: a scene within 8 pixels of the model input on an axis (TotK's perf mod: 960x536 under the 960x540 input; the
    // game keeps heights a multiple of 8) maps onto LR pixels 1:1 on that axis, the missing rows padded by the clamped edge
    // (no resample); jitter and motion then stay in scene pixels there
    const bool one_x = src_w <= lr.width && lr.width - src_w <= 8;
    const bool one_y = src_h <= lr.height && lr.height - src_h <= 8;
    const f32 map_x = one_x ? 1.0f : static_cast<f32>(src_w) / static_cast<f32>(lr.width);
    const f32 map_y = one_y ? 1.0f : static_cast<f32>(src_h) / static_cast<f32>(lr.height);
    ImgPushConstants pc{
        .crop_offset_x = 0.0f,
        .crop_offset_y = 0.0f,
        .crop_scale_x = one_x ? static_cast<f32>(lr.width) / static_cast<f32>(src_w) : 1.0f,
        .crop_scale_y = one_y ? static_cast<f32>(lr.height) / static_cast<f32>(src_h) : 1.0f,
        .sub_uv_off_x = static_cast<f32>(src_w) > static_cast<f32>(lr.width) * 1.15f ? 0.25f / static_cast<f32>(lr.width) : 0.0f,
        .sub_uv_off_y = static_cast<f32>(src_h) > static_cast<f32>(lr.height) * 1.15f ? 0.25f / static_cast<f32>(lr.height) : 0.0f,
        .exposure = 1.0f,
        .reset = reset ? 1.0f : 0.0f,
        .rcp_s_in = 1.0f / qp.pass0_scale,
        .s_out = qp.s_out,
        .lr_w = lr.width,
        .lr_h = lr.height,
        .os_w = os.width,
        .os_h = os.height,
        .in_xor_mask = qp.in_xor_mask,
        .out_xor_mask = qp.out_xor_mask,
        .bypass_npu = 1u,
        .pad0 = 0u,
    };
    pc.jitter_x = p.jitter[0] / map_x;    // scene -> LR pixels (1:1 on a padded axis)
    pc.jitter_y = p.jitter[1] / map_y;
    pc.mv_scale_x = 1.0f;   // m_img_mv holds UV offsets
    pc.mv_scale_y = 1.0f;
    pc.has_mv = has_mv ? 1u : 0u;
    pc.hdr_map = 1u;

    const size_t mi = m_img_ring_idx;
    m_img_ring_idx = (m_img_ring_idx + 1) % kDescRingSize;
    {
        const VkDescriptorImageInfo cinfo{*m_linear_sampler, reinterpret_cast<VkImageView>(p.color_view),
                                          VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo dinfo{*m_nearest_sampler, reinterpret_cast<VkImageView>(p.depth_view),
                                          VK_IMAGE_LAYOUT_GENERAL};
        const std::array<VkWriteDescriptorSet, 2> writes{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_img_mulr_sets[mi], 0, 0, 1,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cinfo, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_img_mv_sets[mi], 0, 0, 1,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dinfo, nullptr, nullptr},
        }};
        device.GetLogical().UpdateDescriptorSets(writes, {});
    }
    RecordImgPass(cmdbuf, *m_img_rp_mulr, *m_img_fb_mulr, lr, *m_img_pipe_mulr, *m_img_pl_mulr,
                  m_img_mulr_sets[mi], pc);
    if (has_mv) {
        MvPushConstants mpc{};
        std::memcpy(mpc.m, p.mv_m, sizeof mpc.m);
        mpc.scene_w = static_cast<f32>(src_w);
        mpc.scene_h = static_cast<f32>(src_h);
        mpc.jitter_x = p.jitter[0];
        mpc.jitter_y = p.jitter[1];
        mpc.flip_y = p.flip_y;
        mpc.depth_m1 = p.depth_m1;
        mpc.lr_w = static_cast<f32>(lr.width);
        mpc.lr_h = static_cast<f32>(lr.height);
        mpc.map_x = map_x;
        mpc.map_y = map_y;
        BeginRenderPass(cmdbuf, *m_img_rp_mv, *m_img_fb_mv, lr);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_img_pipe_mv);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_img_pl_mv, 0, m_img_mv_sets[mi], {});
        cmdbuf.PushConstants(*m_img_pl_mv, VK_SHADER_STAGE_FRAGMENT_BIT, mpc);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
    }
    RecordImgPass(cmdbuf, *m_img_rp_pre, *m_img_fb_pre, os, *m_img_pipe_pre, *m_img_pl_pre,
                  m_img_pre_sets[parity], pc);
    const size_t outq_slot = m_ext_outq_idx;
    m_ext_outq_idx = (m_ext_outq_idx + 1) % kNpuRingSize;
    // bak120: a slot whose NPU run is still queued is not written again (that frame then has no NPU input)
    const bool q_ok = npu_setting && !(p.stage == 3 && m_ext_slot_state[outq_slot].load(std::memory_order_acquire) == 1);
    if (q_ok) {
        RecordImgPass(cmdbuf, *m_img_rp_q, *m_img_fb_q, lr, *m_img_pipe_q, *m_img_pl_pre, m_img_pre_sets[parity], pc);
        const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {lr.width, lr.height, 1}};
        cmdbuf.CopyImageToBuffer(*m_img_q.image, VK_IMAGE_LAYOUT_GENERAL, *m_outq_ring[outq_slot].buffer, copy);
        const VkMemoryBarrier host_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_HOST_READ_BIT};
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, host_bar);
    }
    full_barrier();
    m_ext.valid = true;
    m_ext.wrote_q = q_ok;
    p.ret_fence = nullptr;
    if (p.stage == 3 && q_ok) {   // bak120: the fence the caller sends this input's part with
        m_ext_slot_state[outq_slot].store(0, std::memory_order_release);
        m_ext_fences[outq_slot].Reset();
        p.ret_fence = reinterpret_cast<void*>(static_cast<VkFence>(*m_ext_fences[outq_slot]));
    }
    m_ext.parity = parity;
    m_ext.outq = outq_slot;
    m_ext.one_x = one_x;
    m_ext.one_y = one_y;
    m_ext.src_w = src_w;
    m_ext.src_h = src_h;
    std::memcpy(m_ext.pc.data(), &pc, sizeof pc);
    static_assert(sizeof(ImgPushConstants) == std::tuple_size_v<decltype(m_ext.pc)>);
    MarkGamePassActiveNow();
    ++m_frame_counter;
    return result;
#else
    (void)device;
    (void)p;
    return 0;
#endif
}

} // namespace Vulkan
