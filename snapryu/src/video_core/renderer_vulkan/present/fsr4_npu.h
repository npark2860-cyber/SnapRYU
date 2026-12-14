// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

struct nvn_eden_dlss_params;
struct nvn_eden_fsr4_ext;

namespace Vulkan {

class Device;
class Scheduler;

namespace Fsr4Detail {
class PcHexagonFsr4Runtime;
}

class Fsr4Npu {
public:
    explicit Fsr4Npu(const Device& device, MemoryAllocator& memory_allocator, size_t image_count,
                     VkExtent2D target_extent, u32 source_height = 0,
                     bool for_external_dlss = false,    // true: RecordExternalDlss only (cannot wait for the NPU)
                     bool external_images = false,      // bak116 (with for_external_dlss): RecordExternalImages only
                     u32 source_width = 0);             // bak119: with external_images, the tier from the scene size (1:1 input)
    ~Fsr4Npu();

    Fsr4Npu(const Fsr4Npu&) = delete;
    Fsr4Npu& operator=(const Fsr4Npu&) = delete;
    // Not movable: recorded command lambdas hold `this`, and the live-object count is per address.
    Fsr4Npu(Fsr4Npu&&) = delete;
    Fsr4Npu& operator=(Fsr4Npu&&) = delete;

    // Present-layer super-resolution entry point (Switch 1 & Switch 2 framebuffers).
    VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                     VkImage source_image, VkImageView source_image_view,
                     VkExtent2D input_image_extent, const Common::Rectangle<f32>& crop_rect);

    // Switch 2 OP_DLSS native entry point (records into NVN2 command buffer with real MVs & jitter).
    bool RecordExternalDlss(const Device& device, VkCommandBuffer raw_cmdbuf,
                            const nvn_eden_dlss_params& params);

    // bak116: TotK's in-frame pass (NVN host, gfx_vk_totkup.inc), on the bak112 image path with camera motion
    // vectors, jitter and temporal history, one frame behind (nvn_shader_bridge.h nvn_eden_fsr4_ext). 0/1/2 as
    // nvn_eden_fsr4_totk returns.
    int RecordExternalImages(const Device& device, nvn_eden_fsr4_ext& params);

    [[nodiscard]] VkExtent2D OutputExtent() const noexcept { return m_os_extent; }
    [[nodiscard]] VkExtent2D InputExtent() const noexcept { return m_lr_extent; }   // bak114: the model's input (LR) size
    // bak119: the tier TotK's in-frame pass takes for a scene (1:1 onto a model input), -1 when none fits
    [[nodiscard]] static int ExtTierForScene(u32 scene_w, u32 scene_h) noexcept;
    [[nodiscard]] bool MatchesSceneTier(int tier) const noexcept;
    [[nodiscard]] bool IsNpuActive() const noexcept;
    [[nodiscard]] bool ShouldUpgradeTier(u32 target_height, u32 source_height) const noexcept;
    // A present state kept across layer rebuilds serves a new swapchain when its frame slots cover
    // the image count and its tier is at least the one this output wants.
    [[nodiscard]] bool CanServe(size_t image_count, VkExtent2D target_extent) const noexcept;

    // Prevents running a redundant Present-layer FSR4 pass when Switch 2 OP_DLSS already upscaled
    // the current frame on the Hexagon HTP NPU.
    static void MarkGamePassActiveNow() noexcept;
    [[nodiscard]] static bool WasActiveInGamePassRecently() noexcept;

private:
    static constexpr size_t kNpuRingSize = 4;
    static constexpr size_t kDescRingSize = 16;

    void InitializePipelines(const Device& device);
    void InitializeRcasFrag(const Device& device);
    void EnsureUploaded(const Device& device, vk::CommandBuffer cmdbuf);
    size_t AcquireAndWriteDescriptors(const Device& device, VkImageView color_view,
                                      VkImageView mv_view, VkImageView out_img_view, size_t parity,
                                      size_t outq_slot, size_t npu_in_slot);

    MemoryAllocator& m_memory_allocator;
    size_t m_image_count;
    VkExtent2D m_lr_extent{};
    VkExtent2D m_os_extent{};
    size_t m_in_bytes{};
    size_t m_out_bytes{};

    std::unique_ptr<Fsr4Detail::PcHexagonFsr4Runtime> m_runtime;

    vk::Sampler m_linear_sampler;
    vk::Sampler m_nearest_sampler;

    vk::DescriptorPool m_descriptor_pool;
    vk::DescriptorSetLayout m_pre_layout;
    vk::DescriptorSetLayout m_post_layout;
    vk::DescriptorSetLayout m_rcas_layout;

    vk::PipelineLayout m_pre_pipe_layout;
    vk::PipelineLayout m_post_pipe_layout;
    vk::PipelineLayout m_rcas_pipe_layout;

    vk::ShaderModule m_pre_shader;
    vk::ShaderModule m_post_shader;
    vk::ShaderModule m_rcas_shader;

    vk::Pipeline m_pre_pipeline;
    vk::Pipeline m_post_pipeline;
    vk::Pipeline m_rcas_pipeline;

    vk::Buffer m_weights_buffer;
    std::array<vk::Buffer, 2> m_rec_buffers;
    std::array<vk::Buffer, 2> m_hist_buffers;
    vk::Buffer m_reproj_buffer;
    vk::Buffer m_dist_buffer;

    struct OutqSlot {
        vk::Buffer buffer;
        u64 gpu_tick{0};
        u64 frame_id{0};
        bool pending_for_npu{false};
    };
    std::array<OutqSlot, kNpuRingSize> m_outq_ring;
    std::array<vk::Buffer, kNpuRingSize> m_npu_out_ring;
    size_t m_outq_write_idx{0};
    size_t m_npu_read_idx{0};
    u64 m_fetched_npu_gen{0};

    struct DescTriple {
        vk::DescriptorSets pre_sets;
        vk::DescriptorSets post_sets;
        vk::DescriptorSets rcas_sets;
    };
    std::array<DescTriple, kDescRingSize> m_desc_ring;
    size_t m_desc_ring_idx{0};

    struct FrameSlot {
        vk::Image image;
        vk::ImageView image_view;
        bool initialized{false};
    };
    std::vector<FrameSlot> m_slots;

    // bak104: RCAS as a fragment pass, one colour attachment per swapchain image_index (FSR1's way)
    struct FragTarget {
        vk::Image image;
        vk::ImageView image_view;
        vk::Framebuffer framebuffer;
        bool initialized{false};
    };
    bool m_rcas_frag{false};
    vk::ShaderModule m_rcas_vert_shader;
    vk::ShaderModule m_rcas_frag_shader;
    vk::RenderPass m_rcas_renderpass;
    vk::DescriptorSetLayout m_rcas_frag_set_layout;
    vk::DescriptorPool m_rcas_frag_pool;
    vk::DescriptorSets m_rcas_frag_sets;
    vk::PipelineLayout m_rcas_frag_pipe_layout;
    vk::Pipeline m_rcas_frag_pipeline;
    std::vector<FragTarget> m_frag_targets;

    // bak106 (SNAPRYU_FSR4_DUMP=1, measurement only): white-row detection on the source, the history
    // and the RCAS target of every frame; images of the first frames with such rows saved to files
    void InitializeProbe(const Device& device);
    // bak107: one column per stage per frame via transfer copies (the bak106 compute probe is gone)
    void ProbeReadback(Scheduler& scheduler);
    void ProbeRecord(Scheduler& scheduler, VkImage src_image, u32 src_w, u32 src_h, size_t hist_idx,
                     size_t target, int diag_mode, VkImage hist_image = VK_NULL_HANDLE);
    struct ColProbeSlot {
        vk::Buffer buffer;
        bool pending{false};
        u64 tick{0};
        u64 frame{0};
        int mode{0};
        u32 src_h{0};
    };
    std::array<ColProbeSlot, 8> m_colprobe{};
    size_t m_colprobe_idx{0};
    int m_colprobe_dumps_left{20};
    struct ProbeFrame {
        bool valid{false};
        u64 frame{0};
        int mode{0};
        u32 src_w{0};
        u32 src_h{0};
        size_t hist_idx{0};
        size_t target{0};
        u64 tick{0};
    };
    bool m_probe_on{false};
    vk::ShaderModule m_probe_shader;
    vk::DescriptorSetLayout m_probe_set_layout;
    vk::DescriptorPool m_probe_pool;
    vk::DescriptorSets m_probe_sets;   // 0..5 row stats (2 frames x 3 stages), 6..8 dumps
    vk::PipelineLayout m_probe_pipe_layout;
    vk::Pipeline m_probe_pipeline;
    std::array<vk::Buffer, 2> m_probe_rows;
    std::array<ProbeFrame, 2> m_probe_frames{};
    vk::Buffer m_probe_dump_src;
    vk::Buffer m_probe_dump_hist;
    vk::Buffer m_probe_dump_out;
    int m_probe_dumps_left{20};
    s64 m_probe_last_dump_ns{0};
    u64 m_probe_stat_frames{0};
    std::array<u64, 3> m_probe_hits{};
    s64 m_probe_stat_t{0};

    // bak112: SNAPRYU_FSR4_IMAGES (default 1, present path only): FSR4's GPU-to-GPU intermediates as
    // images written by fragment render passes (FSR1's way), no storage buffers between the passes;
    // the NPU input/output stay host-visible buffers, moved by transfer copies. 0: the SSBO path above.
    void InitializeImagePath(const Device& device);
    bool m_img_on{false};
    bool m_img_initialized{false};
    struct ImgTex {
        vk::Image image;
        vk::ImageView view;
    };
    ImgTex m_img_mulr;                  // lr, RGBA32F: mu-law LR colour
    std::array<ImgTex, 2> m_img_hist;   // os, RGBA16F: history ping-pong
    std::array<ImgTex, 2> m_img_rec;    // os, RGBA8_UNORM: recurrent ping-pong
    ImgTex m_img_reproj;                // os, RGBA16F
    ImgTex m_img_dist;                  // os, RG16F
    ImgTex m_img_q;                     // lr, RGBA32_UINT: NPU input, copied into the outq buffer
    ImgTex m_img_npu;                   // os, R32G32_UINT: NPU output, copied from the npu_out buffer
    vk::RenderPass m_img_rp_mulr;
    vk::RenderPass m_img_rp_pre;
    vk::RenderPass m_img_rp_q;
    vk::RenderPass m_img_rp_post;
    vk::Framebuffer m_img_fb_mulr;
    vk::Framebuffer m_img_fb_pre;
    vk::Framebuffer m_img_fb_q;
    std::array<vk::Framebuffer, 2> m_img_fb_post;   // [parity]: writes hist/rec [parity ^ 1]
    vk::ShaderModule m_img_mulr_fs;
    vk::ShaderModule m_img_pre_fs;
    vk::ShaderModule m_img_q_fs;
    vk::ShaderModule m_img_post_fs;
    vk::ShaderModule m_img_rcas_fs;
    vk::DescriptorSetLayout m_img_l_mulr;   // u_color
    vk::DescriptorSetLayout m_img_l_pre;    // mulr, hist, rec, weights (pre and pass0)
    vk::DescriptorSetLayout m_img_l_post;   // mulr, npu, reproj
    vk::DescriptorSetLayout m_img_l_rcas;   // hist
    vk::PipelineLayout m_img_pl_mulr;
    vk::PipelineLayout m_img_pl_pre;
    vk::PipelineLayout m_img_pl_post;
    vk::PipelineLayout m_img_pl_rcas;
    vk::Pipeline m_img_pipe_mulr;
    vk::Pipeline m_img_pipe_pre;
    vk::Pipeline m_img_pipe_q;
    vk::Pipeline m_img_pipe_post;
    vk::Pipeline m_img_pipe_rcas;
    vk::DescriptorPool m_img_pool;
    vk::DescriptorSets m_img_mulr_sets;   // kDescRingSize, the source view changes per frame
    vk::DescriptorSets m_img_pre_sets;    // [parity]
    vk::DescriptorSets m_img_post_sets;   // 1
    vk::DescriptorSets m_img_rcas_sets;   // [parity]: hist [parity ^ 1]
    size_t m_img_ring_idx{0};

    // bak116: the TotK in-frame pass (RecordExternalImages): camera motion vectors by a fragment render pass into
    // m_img_mv (LR, RG16F; the pre/pass0 sets' binding 4), and the one-frame-behind state
    bool m_ext_images{false};
    ImgTex m_img_mv;
    vk::RenderPass m_img_rp_mv;
    vk::Framebuffer m_img_fb_mv;
    vk::ShaderModule m_img_mv_fs;
    vk::DescriptorSetLayout m_img_l_mv;   // the scene depth
    vk::PipelineLayout m_img_pl_mv;
    vk::Pipeline m_img_pipe_mv;
    vk::DescriptorSets m_img_mv_sets;     // kDescRingSize, the depth view changes per frame
    struct ExtPending {                   // the previous call's input, finished by the next call
        bool valid{false};
        bool wrote_q{false};              // pass 0 copied into m_outq_ring[outq]
        size_t parity{0};
        size_t outq{0};
        std::array<u8, 104> pc{};         // its ImgPushConstants (post runs with them)
        bool one_x{false}, one_y{false};  // bak117: its scene mapped 1:1 onto the model input on that axis (padded)
        u32 src_w{0}, src_h{0};
    } m_ext{};
    ImgTex m_ext_out;                     // bak117: the picture returned (RGBA16F), 2x the scene on a padded axis
    // bak119: a model output larger than the game's scaling target (1440 tier: 2560x1440 for a 1920x1080 output) is brought to
    // the target's size by a Lanczos-2 render pass (vulkan_fsr4_img_down.frag) into m_ext_down, which is returned instead
    ImgTex m_ext_down;
    vk::Framebuffer m_ext_down_fb;
    VkExtent2D m_ext_down_extent{};
    bool m_ext_down_init{false};
    vk::ShaderModule m_img_down_fs;
    vk::DescriptorSetLayout m_img_l_down;
    vk::PipelineLayout m_img_pl_down;
    vk::Pipeline m_img_pipe_down;
    vk::DescriptorSets m_img_down_sets;   // 1: m_ext_out (written again when m_ext_out is made again)
    VkImageView m_ext_down_src{};         // the view m_img_down_sets[0] holds
    // bak120: the NPU worker of the one-frame-behind mode (stage 3/4): a fence per NPU input slot (the slot's part is sent
    // with it), the worker waits for it, runs the NPU into m_npu_out_ring[slot] and marks the slot done
    void ExtWorkerLoop();
    std::array<vk::Fence, kNpuRingSize> m_ext_fences;
    std::array<std::atomic<int>, kNpuRingSize> m_ext_slot_state{};   // 0 none, 1 queued, 2 NPU output ready, 3 failed
    std::array<float, kNpuRingSize> m_ext_slot_ms{};
    std::deque<size_t> m_ext_jobs;
    std::mutex m_ext_mu;
    std::condition_variable m_ext_cv;
    std::atomic<bool> m_ext_stop{false};
    std::thread m_ext_worker;
    vk::Framebuffer m_ext_out_fb;
    VkExtent2D m_ext_out_extent{};
    bool m_ext_out_init{false};
    size_t m_ext_outq_idx{0};

    u64 m_object_id{0};
    bool m_for_external_dlss{false};
    bool m_initialized_gpu_state{false};
    bool m_weights_uploaded{false};
    u64 m_frame_counter{0};
    VkExtent2D m_last_input_extent{};
    Common::Rectangle<f32> m_last_crop{};
};

} // namespace Vulkan
