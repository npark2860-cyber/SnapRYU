// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak114 (TotK T1): see totk_fsr4.h.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/host_shaders/vulkan_totk_mv_comp_spv.h"
#include "video_core/memory_manager.h"
#include "video_core/nvn/nvn_shader_bridge.h"
#include "video_core/renderer_vulkan/present/fsr4_npu.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/totk_fsr4.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::TotkFsr4 {
namespace {

constexpr u64 kTotkTitle = 0x0100F2C0115B6000ULL;
constexpr u32 kZ32F = static_cast<u32>(Tegra::DepthFormat::Z32_FLOAT);
constexpr u32 kR11G11B10F = 0xE0;   // Tegra::RenderTargetFormat::B10G11R11_FLOAT
constexpr u32 kRGBA16F = 0xCA;      // Tegra::RenderTargetFormat::R16G16B16A16_FLOAT
constexpr u32 kCamBlock = 0x940;
constexpr size_t kRing = 8;

struct MvPush {
    float m[16];
    float vp_st[4];
    float vp_z[4];
    float jit_size[4];
};
static_assert(sizeof(MvPush) == 112);

struct PassInfo {
    u32 ncol{};
    u32 fmt0{};
    u32 w{};
    u64 col0{};
    u32 zfmt{};
    u64 zaddr{};
};

PassInfo ReadPass(const Tegra::Engines::Maxwell3D::Regs& regs) {
    PassInfo p{};
    p.ncol = regs.rt_control.count;
    if (p.ncol > 0) {
        const auto& rt = regs.rt[regs.rt_control.Map(0)];
        p.fmt0 = static_cast<u32>(rt.format);
        p.w = rt.width;
        p.col0 = rt.Address();
    }
    if (regs.zeta_enable) {
        p.zfmt = static_cast<u32>(regs.zeta.format);
        p.zaddr = regs.zeta.Address();
        if (p.ncol == 0) {
            p.w = regs.zeta_size.width;
        }
    }
    return p;
}

bool SamePass(const PassInfo& a, const PassInfo& b) {
    return a.ncol == b.ncol && a.col0 == b.col0 && a.zaddr == b.zaddr && a.w == b.w;
}

float Halton(u32 i, u32 b) {
    float f = 1.0f, r = 0.0f;
    for (; i; i /= b) {
        f /= static_cast<float>(b);
        r += f * static_cast<float>(i % b);
    }
    return r;
}

bool Inverse4(const double m[16], double o[16]) {   // row major
    double t[16];
    t[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    t[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    t[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    t[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    t[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    t[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    t[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    t[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    t[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    t[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    t[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    t[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    t[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    t[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    t[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    t[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    const double det = m[0] * t[0] + m[1] * t[4] + m[2] * t[8] + m[3] * t[12];
    if (!(std::abs(det) > 1e-30) || !std::isfinite(det)) {
        return false;
    }
    for (int i = 0; i < 16; ++i) {
        o[i] = t[i] / det;
    }
    return true;
}

// Views of the game's images, kept kRing frames after their last use (the GPU may still read them)
struct ViewEntry {
    VkImage image{};
    VkFormat format{};
    VkImageAspectFlags aspect{};
    vk::ImageView view;
    u64 last_frame{};
};

struct State {
    bool init_tried{};
    bool ready{};
    const Device* device{};
    MemoryAllocator* allocator{};
    // pipeline
    vk::ShaderModule shader;
    vk::DescriptorSetLayout dsl;
    vk::PipelineLayout layout;
    vk::Pipeline pipe;
    vk::Sampler nearest;
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
    size_t set_idx{};
    // motion image
    vk::Image mv;
    vk::ImageView mv_view;
    u32 mv_w{}, mv_h{};
    bool mv_fresh{};
    std::vector<ViewEntry> views;
    std::unique_ptr<Fsr4Npu> fsr4;
    // this frame
    u64 frame{};
    PassInfo cur{};
    bool have_cur{};
    int stage{};             // 0 nothing, 1 G-buffer seen, 2 armed, 3 ended (FSR4 recorded or given up)
    u32 gbuf_w{};
    u64 scene_zaddr{};
    VkImage color_img{}, depth_img{};
    VkExtent2D host{};
    u32 color_fmt{};
    float vp_st[4]{}, vp_z[2]{};
    float rscale{1.0f};
    double cam[16]{};
    bool cam_ok{};
    // across frames
    u64 prev_scene_zaddr{};
    double prev_cam[16]{};
    bool prev_cam_ok{};
    VkExtent2D prev_host{};
    u64 last_run_frame{~0ULL};
    u32 jframe{};
    float jx{}, jy{};        // the jitter this frame's scene draws take (host pixels)
    bool jit_ok{};
    int hold{};
    bool jit_used{};
    bool jit_emitted{};      // the viewport last emitted carries the jitter
    bool force_vp{};
    // stats
    u64 st_frames{}, st_armed{}, st_runs{}, st_nocam{}, st_notready{}, st_holds{};
    std::chrono::steady_clock::time_point t_log{std::chrono::steady_clock::now()};
};

std::optional<State>& Session() {
    static std::optional<State> state{std::in_place};
    return state;
}

State& S() {
    return *Session();
}

bool Active() {
    static const int env = [] {
        const char* e = std::getenv("SNAPRYU_FSR4_TOTK");
        return e && e[0] == '0' ? 0 : 1;
    }();
    if (!env || Settings::GetCurrentProgramID() != kTotkTitle) {
        return false;
    }
    return Settings::values.fsr4_use_npu.GetValue() &&
           Settings::values.scaling_filter.GetValue() == Settings::ScalingFilter::Fsr4Npu;
}

VkImageView ViewOf(State& s, VkImage image, VkFormat format, VkImageAspectFlags aspect) {
    for (auto& v : s.views) {
        if (v.image == image && v.format == format && v.aspect == aspect) {
            v.last_frame = s.frame;
            return *v.view;
        }
    }
    // drop entries unused for kRing frames
    std::erase_if(s.views, [&](const ViewEntry& v) { return v.last_frame + kRing < s.frame; });
    ViewEntry e;
    e.image = image;
    e.format = format;
    e.aspect = aspect;
    e.last_frame = s.frame;
    e.view = s.device->GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange{aspect, 0, 1, 0, 1},
    });
    const VkImageView raw = *e.view;
    s.views.push_back(std::move(e));
    return raw;
}

bool Init(State& s, const Device& device, MemoryAllocator& allocator) {
    if (s.init_tried) {
        return s.ready;
    }
    s.init_tried = true;
    s.device = &device;
    s.allocator = &allocator;
    s.shader = BuildShader(device, VULKAN_TOTK_MV_COMP_SPV);
    s.dsl = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        VK_SHADER_STAGE_COMPUTE_BIT);
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MvPush)};
    s.layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = s.dsl.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    s.pipe = CreateWrappedComputePipeline(device, s.layout, *s.shader);
    s.nearest = CreateWrappedSampler(device, VK_FILTER_NEAREST);
    s.pool = CreateWrappedDescriptorPool(
        device, kRing * 2, kRing,
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    const std::vector<VkDescriptorSetLayout> layouts(kRing, *s.dsl);
    s.sets = CreateWrappedDescriptorSets(s.pool, layouts);
    s.ready = true;
    LOG_INFO(Render_Vulkan, "bak114 TotK FSR4: on (camera motion vectors + jitter; SNAPRYU_FSR4_TOTK=0 off)");
    return true;
}

void EnsureMv(State& s, u32 w, u32 h) {
    if (s.mv_w == w && s.mv_h == h && s.mv) {
        return;
    }
    s.mv_view = vk::ImageView{};
    s.mv = s.allocator->CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16_SFLOAT,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    s.mv_view = CreateWrappedImageView(*s.device, s.mv, VK_FORMAT_R16G16_SFLOAT);
    s.mv_w = w;
    s.mv_h = h;
    s.mv_fresh = true;
}

void NextJitter(State& s) {
    s.jx = Halton(s.jframe % 16 + 1, 2) - 0.5f;   // in place (scene = output): 16 phases, as TotK Recomp's DLAA
    s.jy = Halton(s.jframe % 16 + 1, 3) - 0.5f;
    ++s.jframe;
}

// Records the motion pass and FSR4 on the armed scene. Returns false when it did not run.
bool RunFsr4(State& s, Scheduler& scheduler) {
    if (s.fsr4 && s.fsr4->ShouldUpgradeTier(s.host.height, s.host.height)) {
        scheduler.Finish();
        s.fsr4.reset();
        s.prev_cam_ok = false;
        s.last_run_frame = ~0ULL;
    }
    if (!s.fsr4 || s.fsr4->InputExtent().width == 0) {
        // the tier follows the FSR4 Quality setting (Auto: from the scene's height)
        s.fsr4 = std::make_unique<Fsr4Npu>(*s.device, *s.allocator, 4, s.host, s.host.height, true);
    }
    if (!s.fsr4->IsNpuActive()) {
        ++s.st_notready;
        return false;
    }
    const u32 w = s.host.width, h = s.host.height;
    if (s.mv && (s.mv_w != w || s.mv_h != h)) {
        scheduler.Finish();   // the old motion image may still be read by submitted work
    }
    EnsureMv(s, w, h);
    const VkFormat cfmt = s.color_fmt == kR11G11B10F ? VK_FORMAT_B10G11R11_UFLOAT_PACK32
                                                      : VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageView color_view = ViewOf(s, s.color_img, cfmt, VK_IMAGE_ASPECT_COLOR_BIT);
    const VkImageView depth_view = ViewOf(s, s.depth_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);

    // motion: m = prevVP * inverse(VP) (row major), uploaded column major
    const bool reset = !s.prev_cam_ok || !s.cam_ok || s.prev_host.width != w || s.prev_host.height != h ||
                       s.last_run_frame + 1 != s.frame;
    MvPush pc{};
    double inv[16], mm[16];
    const bool mat_ok = s.cam_ok && s.prev_cam_ok && Inverse4(s.cam, inv);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double v = 0.0;
            if (mat_ok) {
                for (int k = 0; k < 4; ++k) {
                    v += s.prev_cam[r * 4 + k] * inv[k * 4 + c];
                }
            } else {
                v = r == c ? 1.0 : 0.0;
            }
            mm[r * 4 + c] = v;
            pc.m[c * 4 + r] = static_cast<float>(v);
        }
    }
    (void)mm;
    std::memcpy(pc.vp_st, s.vp_st, sizeof pc.vp_st);
    pc.vp_z[0] = s.vp_z[0];
    pc.vp_z[1] = s.vp_z[1];
    pc.vp_z[2] = s.rscale;
    pc.vp_z[3] = (mat_ok && std::abs(s.vp_st[0]) > 1e-6f && std::abs(s.vp_st[1]) > 1e-6f &&
                  std::abs(s.vp_z[0]) > 1e-9f) ? 1.0f : 0.0f;
    const float ux = s.jit_used ? s.jx : 0.0f, uy = s.jit_used ? s.jy : 0.0f;
    pc.jit_size[0] = ux;
    pc.jit_size[1] = uy;
    pc.jit_size[2] = static_cast<float>(w);
    pc.jit_size[3] = static_cast<float>(h);
    if (!mat_ok) {
        ++s.st_nocam;
    }

    const VkDescriptorSet set = s.sets[s.set_idx];
    s.set_idx = (s.set_idx + 1) % kRing;
    const VkDescriptorImageInfo infos[2]{
        {*s.nearest, depth_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, *s.mv_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const std::array<VkWriteDescriptorSet, 2> writes{{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &infos[0], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &infos[1], nullptr, nullptr},
    }};
    s.device->GetLogical().UpdateDescriptorSets(writes, {});

    const VkExtent2D lr = s.fsr4->InputExtent();
    nvn_eden_dlss_params p{};
    p.color_image = reinterpret_cast<void*>(s.color_img);
    p.color_view = reinterpret_cast<void*>(color_view);
    p.color_w = w;
    p.color_h = h;
    p.out_image = reinterpret_cast<void*>(s.color_img);
    p.out_vk_format = static_cast<int32_t>(cfmt);
    p.out_w = w;
    p.out_h = h;
    p.mv_view = reinterpret_cast<void*>(*s.mv_view);
    p.mv_w = w;
    p.mv_h = h;
    p.rect[0] = 0;
    p.rect[1] = 0;
    p.rect[2] = w - 1;
    p.rect[3] = h - 1;
    p.rect[4] = 0;
    p.rect[5] = 0;
    p.rect[6] = w - 1;
    p.rect[7] = h - 1;
    p.mv_scale[0] = static_cast<float>(w);   // RecordExternalDlss divides by the source size: UV offsets stay
    p.mv_scale[1] = static_cast<float>(h);
    p.jitter[0] = ux * static_cast<float>(lr.width) / static_cast<float>(w);    // in the model's input pixels
    p.jitter[1] = uy * static_cast<float>(lr.height) / static_cast<float>(h);
    p.pre_exposure = 1.0f;
    p.reset = reset ? 1u : 0u;

    const bool fresh = s.mv_fresh;
    s.mv_fresh = false;
    const VkImage mv_img = *s.mv;
    const VkPipeline pipe = *s.pipe;
    const VkPipelineLayout layout = *s.layout;
    Fsr4Npu* const fsr4 = s.fsr4.get();
    const Device* const device = s.device;
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier all{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        if (fresh) {
            const VkImageMemoryBarrier to_general{
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED, mv_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                   all, {}, to_general);
        } else {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                   all);
        }
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, set, {});
        cmdbuf.PushConstants(layout, VK_SHADER_STAGE_COMPUTE_BIT, pc);
        cmdbuf.Dispatch((w + 7) / 8, (h + 7) / 8, 1);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, all);
        nvn_eden_dlss_params q = p;
        q.cmdbuf = reinterpret_cast<void*>(*cmdbuf);
        (void)fsr4->RecordExternalDlss(*device, *cmdbuf, q);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, all);
    });
    scheduler.InvalidateState();   // the game's next draw binds its pipeline and descriptors again
    static int logged = 0;
    if (logged++ < 4) {
        LOG_INFO(Render_Vulkan,
                 "bak114 TotK FSR4: scene {}x{} (fmt 0x{:X}) -> FSR4 {}x{} -> in place; jitter {:+.3f},{:+.3f} px; camera {}; reset {}",
                 w, h, s.color_fmt, lr.width, lr.height, ux, uy, mat_ok ? "ok" : "missing (zero motion)", reset);
    }
    return true;
}

} // namespace

void ReleaseDevice(const Device& device) {
    if (S().device == &device) {
        // Destroy views, images and pipelines in reverse construction order
        // while the allocator and the dispatch table still belong to this device.
        Session().emplace();
    }
}

bool BeforeConfigure(const Device& device, MemoryAllocator& allocator, Scheduler& scheduler,
                     const Tegra::Engines::Maxwell3D& m3d) {
    if (!Active()) {
        return false;
    }
    auto& s = S();
    if (!Init(s, device, allocator)) {
        return false;
    }
    const PassInfo p = ReadPass(m3d.regs);
    const bool new_pass = !s.have_cur || !SamePass(p, s.cur);
    if (new_pass) {
        s.cur = p;
        s.have_cur = true;
        if (s.stage == 0 && p.ncol >= 4 && p.zfmt == kZ32F && p.w >= 640) {
            s.stage = 1;
            s.gbuf_w = p.w;
            s.scene_zaddr = p.zaddr;
        } else if (s.stage == 2 && p.w > 0 && p.w * 4 <= s.gbuf_w) {
            // the bloom's start: FSR4 on the armed light target before this pass
            s.stage = 3;
            if (RunFsr4(s, scheduler)) {
                ++s.st_runs;
                s.last_run_frame = s.frame;
                s.prev_host = s.host;
            }
        }
    }
    // jitter: draws with last frame's scene depth until the scene ends
    const bool jit_now = s.jit_ok && s.stage < 3 && p.zaddr != 0 && p.zaddr == s.prev_scene_zaddr &&
                         m3d.regs.viewport_scale_offset_enabled;
    if (jit_now) {
        s.jit_used = true;
    }
    const bool invalidate = jit_now != s.jit_emitted || (jit_now && s.force_vp);
    s.jit_emitted = jit_now;
    if (jit_now) {
        s.force_vp = false;
    }
    return invalidate;
}

void AfterConfigure(const Tegra::Engines::Maxwell3D& m3d, const Tegra::MemoryManager& mem,
                    const Framebuffer* framebuffer) {
    if (!Active() || !S().ready) {
        return;
    }
    auto& s = S();
    if (s.stage < 1 || s.stage > 2) {
        return;
    }
    const auto& regs = m3d.regs;
    // the scene camera: the 0x940 vertex block of a draw with the scene depth (the last one before the scene ends)
    if (s.cur.zaddr == s.scene_zaddr) {
        const auto& cbs = m3d.state.shader_stages[0].const_buffers;
        for (const auto& cb : cbs) {
            if (cb.enabled && cb.size == kCamBlock && cb.address != 0) {
                float rows[16];
                mem.ReadBlockUnsafe(cb.address + 3 * 16, rows, sizeof rows);
                bool finite = true;
                for (float v : rows) {
                    finite = finite && std::isfinite(v);
                }
                if (finite) {
                    for (int i = 0; i < 16; ++i) {
                        s.cam[i] = rows[i];
                    }
                    s.cam_ok = true;
                }
                break;
            }
        }
    }
    if (s.stage == 1 && s.cur.ncol == 1 && (s.cur.fmt0 == kR11G11B10F || s.cur.fmt0 == kRGBA16F) &&
        s.cur.zfmt == kZ32F && s.cur.w == s.gbuf_w && s.cur.zaddr == s.scene_zaddr && framebuffer != nullptr &&
        framebuffer->NumImages() >= 2 && framebuffer->NumColorBuffers() == 1 && framebuffer->HasAspectDepthBit()) {
        s.stage = 2;
        s.color_img = framebuffer->Images()[0];
        s.depth_img = framebuffer->Images()[1];
        s.host = framebuffer->RenderArea();
        s.color_fmt = s.cur.fmt0;
        const auto& vt = regs.viewport_transform[0];
        s.vp_st[0] = vt.scale_x;
        s.vp_st[1] = vt.scale_y;
        s.vp_st[2] = vt.translate_x;
        s.vp_st[3] = vt.translate_y;
        s.vp_z[0] = vt.scale_z;
        s.vp_z[1] = vt.translate_z;
        s.rscale = s.cur.w > 0 ? static_cast<float>(s.host.width) / static_cast<float>(s.cur.w) : 1.0f;
        ++s.st_armed;
    }
}

void ApplyJitter(std::array<VkViewport, 16>& viewports) {
    auto& s = S();
    if (!s.jit_emitted) {
        return;
    }
    for (auto& v : viewports) {
        v.x += s.jx;
        v.y += s.jy;
    }
}

void Frame() {
    auto& s = S();
    if (!s.ready) {
        return;
    }
    ++s.st_frames;
    const bool ran = s.last_run_frame == s.frame;
    if (s.jit_used && !ran) {   // jittered but not resolved: that frame shook; no jitter for a second
        s.hold = 60;
        ++s.st_holds;
    }
    if (ran) {
        s.prev_cam_ok = s.cam_ok;
        std::memcpy(s.prev_cam, s.cam, sizeof s.prev_cam);
        NextJitter(s);
    } else {
        s.prev_cam_ok = false;
    }
    if (s.hold > 0) {
        --s.hold;
    }
    s.jit_ok = s.hold == 0 && ran && s.fsr4 && s.fsr4->IsNpuActive();
    s.prev_scene_zaddr = s.stage >= 2 ? s.scene_zaddr : 0;
    s.stage = 0;
    s.have_cur = false;
    s.cam_ok = false;
    s.jit_used = false;
    s.force_vp = true;
    ++s.frame;
    const auto now = std::chrono::steady_clock::now();
    if (now - s.t_log >= std::chrono::seconds(10)) {
        s.t_log = now;
        LOG_INFO(Render_Vulkan,
                 "bak114 TotK FSR4 last 10 s: frames {}, scene armed {}, FSR4 runs {}, no camera {}, NPU not ready {}, jitter holds {}",
                 s.st_frames, s.st_armed, s.st_runs, s.st_nocam, s.st_notready, s.st_holds);
        s.st_frames = s.st_armed = s.st_runs = s.st_nocam = s.st_notready = s.st_holds = 0;
    }
}

} // namespace Vulkan::TotkFsr4
