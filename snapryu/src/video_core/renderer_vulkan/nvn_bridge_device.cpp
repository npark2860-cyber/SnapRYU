// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/logging.h"
#include "common/settings.h"
#include "core/nvn/nvn_layer.h"
#include "video_core/nvn/nvn_shader_bridge.h"
#include "video_core/renderer_vulkan/nvn_bridge_device.h"
#include "common/oot_longshot.h"
#include "video_core/renderer_vulkan/present/fsr4_npu.h"
#include "video_core/renderer_vulkan/present/quicksr_npu.h"
#include "video_core/renderer_vulkan/vk_hang_watch.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/nvn_memory_coordinator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

#include "nvnh_vk.h"

namespace Vulkan::NvnBridge {

namespace {

std::atomic<const Device*> g_device{};
std::atomic<MemoryAllocator*> g_memory_allocator{};
std::atomic<Scheduler*> g_scheduler{};
std::atomic<PipelineCache*> g_pipeline_cache{};
std::atomic<u64> g_program_id{};
std::mutex g_dlss_fsr4_mutex;
std::unique_ptr<Fsr4Npu> g_dlss_fsr4;
u32 g_dlss_fsr4_target_h{};
std::unique_ptr<Fsr4Npu> g_totk_fsr4;   // bak116: TotK in-frame FSR4 (RunFsr4Totk), under g_dlss_fsr4_mutex
u64 g_totk_fsr4_key{};
std::unique_ptr<QuickSrNpu> g_ndsr_quicksr; // In-frame Switch 2 NDSR / OP_DLSS QuickSRNet NPU

// nvnh_vk_device::ext points here: the enabled extension names, kept until the next handover (the host reads them in vk_init)
std::vector<std::string> g_ext_names;
std::vector<const char*> g_ext_ptrs;

// The graphics queue's external synchronization (Vulkan spec: vkQueueSubmit and vkQueuePresentKHR on one queue must not run
// at once): Scheduler::submit_mutex, under which the scheduler's worker, the PresentManager, the swapchain and LSFG use it.
// Each NVN submission also takes a queue position, so stall reports (vk_hang_watch.h) count it among the queue's operations.
void QueueLock(void* ctx) {
    static_cast<std::mutex*>(ctx)->lock();
    (void)HangWatch::NextQueueSeq();
}

void QueueUnlock(void* ctx) {
    static_cast<std::mutex*>(ctx)->unlock();
}

const char* YesNo(bool value) {
    return value ? "yes" : "no";
}

bool HandOver(VkInstance instance, PFN_vkGetInstanceProcAddr gipa, const Device& device, Scheduler& scheduler) {
    nvnh_vk_device d{};
    d.inst = instance;
    d.pd = device.GetPhysical();
    d.dev = *device.GetLogical();
    d.qf = device.GetGraphicsFamily();
    device.GetDispatchLoader().vkGetDeviceQueue(d.dev, d.qf, 0, &d.q); // the queue the scheduler submits to
    d.gipa = gipa;

    const auto& loaded = device.GetLoadedExtensions();
    g_ext_names.assign(loaded.begin(), loaded.end());
    g_ext_ptrs.clear();
    for (const std::string& name : g_ext_names) {
        g_ext_ptrs.push_back(name.c_str());
    }
    d.ext = g_ext_ptrs.data();
    d.n_ext = static_cast<u32>(g_ext_ptrs.size());
    const auto has = [&loaded](const char* name) { return loaded.contains(name); };

    // The feature bits as the device was created with them: the chain passed to vkCreateDevice
    const VkPhysicalDeviceFeatures2& f2 = device.GetEnabledFeatures2();
    d.core = f2.features;
    for (auto* s = static_cast<const VkBaseInStructure*>(f2.pNext); s != nullptr; s = s->pNext) {
        switch (s->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
            d.timeline = reinterpret_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures*>(s)->timelineSemaphore != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
            d.dynrender = reinterpret_cast<const VkPhysicalDeviceDynamicRenderingFeatures*>(s)->dynamicRendering != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
            d.imageless =
                reinterpret_cast<const VkPhysicalDeviceImagelessFramebufferFeatures*>(s)->imagelessFramebuffer != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
            d.demote = reinterpret_cast<const VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*>(s)
                           ->shaderDemoteToHelperInvocation != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
            d.bda = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(s)->bufferDeviceAddress != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT:
            d.xfb = reinterpret_cast<const VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(s)->transformFeedback != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT:
            d.custom_border =
                reinterpret_cast<const VkPhysicalDeviceCustomBorderColorFeaturesEXT*>(s)->customBorderColors != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT:
            d.null_descriptor = reinterpret_cast<const VkPhysicalDeviceRobustness2FeaturesEXT*>(s)->nullDescriptor != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT:
            d.depth_clip_ctl =
                reinterpret_cast<const VkPhysicalDeviceDepthClipControlFeaturesEXT*>(s)->depthClipControl != VK_FALSE;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT:
            d.uint8_index = reinterpret_cast<const VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(s)->indexTypeUint8 != VK_FALSE;
            break;
        default:
            break;
        }
    }
    // An extension's feature bits count only with the extension enabled (Device::RemoveExtension can drop one and keep its
    // structure in the chain). Robustness2 and uint8 indices may be the KHR promotions, same structures
    d.xfb = d.xfb && has(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
    d.custom_border = d.custom_border && has(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    d.null_descriptor = d.null_descriptor && (has("VK_EXT_robustness2") || has("VK_KHR_robustness2"));
    d.depth_clip_ctl = d.depth_clip_ctl && has(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
    d.uint8_index = d.uint8_index && (has("VK_EXT_index_type_uint8") || has("VK_KHR_index_type_uint8"));

    d.queue_lock = QueueLock;
    d.queue_unlock = QueueUnlock;
    d.queue_ctx = &scheduler.submit_mutex;

    // The layer records draws and dispatches into the same command buffers (gfx_vk_core.c picked a graphics + compute family)
    const auto families = device.GetPhysical().GetQueueFamilyProperties();
    if (d.qf >= families.size() || (families[d.qf].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
        LOG_ERROR(Render_Vulkan, "NVN host layer: graphics queue family {} has no compute", d.qf);
    }
    // What the layer's vk_init stops on (gfx_vk_core.c vk_init_import), checked here so the boot can still fall back to Emulation
    if (!d.timeline || (!d.dynrender && !d.imageless)) {
        LOG_ERROR(Render_Vulkan, "NVN host layer: SnapRYU's device has {} enabled",
                  !d.timeline ? "no timeline semaphores" : "neither dynamic rendering nor imageless framebuffers");
        return false;
    }
    if (nvnh_vk_use_device(&d) != 0) {
        LOG_ERROR(Render_Vulkan, "NVN host layer refused SnapRYU's device: its Vulkan already started");
        return false;
    }
    if (auto* memory = device.GetNvnMemoryCoordinator()) {
        if (nvnh_memory_attach(memory->Api()) != 0)
            LOG_WARNING(Render_Vulkan, "NVN-F1 native observer attach rejected; ownership coverage is incomplete");
    }
    LOG_INFO(Render_Vulkan,
             "NVN host layer: SnapRYU's device, graphics queue family {}, {} extensions; timeline {}, dynamic "
             "rendering {}, imageless framebuffers {}, demote {}, buffer device address {}, transform feedback {}, "
             "custom border colours {}, null descriptors {}, depth clip control {}, uint8 indices {}, host memory "
             "import {}",
             d.qf, d.n_ext, YesNo(d.timeline), YesNo(d.dynrender), YesNo(d.imageless), YesNo(d.demote),
             YesNo(d.bda), YesNo(d.xfb), YesNo(d.custom_border), YesNo(d.null_descriptor),
             YesNo(d.depth_clip_ctl), YesNo(d.uint8_index), YesNo(has(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)));
    return true;
}

} // Anonymous namespace

void Attach(VkInstance instance, PFN_vkGetInstanceProcAddr gipa, const Device& device,
            MemoryAllocator& memory_allocator, Scheduler& scheduler, PipelineCache& pipeline_cache) {
    g_device.store(&device, std::memory_order_release);
    g_memory_allocator.store(&memory_allocator, std::memory_order_release);
    g_scheduler.store(&scheduler, std::memory_order_release);
    g_pipeline_cache.store(&pipeline_cache, std::memory_order_release);
    if (!device.IsNvnHostDevice() || !HandOver(instance, gipa, device, scheduler)) {
        if (Core::NvnLayer::Wanted()) {
            Core::NvnLayer::Refuse(device.IsNvnHostDevice()
                                       ? "the NVN layer could not take SnapRYU's Vulkan device"
                                       : "the renderer's device was made without the NVN layer (no window surface)");
        }
        return;
    }
    // NVN_HOST_BRIDGE.md 6 step 2 check, before any game code runs: the layer's vk_init on this device and one empty
    // submission through the layer (ring slot, timeline signal, completion thread)
    if (const char* test = std::getenv("SNAPRYU_NVN_VK_SELFTEST"); test != nullptr && test[0] == '1') {
        const int result = nvnh_vk_selftest();
        LOG_INFO(Render_Vulkan, "NVN host layer self-test: {}", result == 0 ? "passed" : "FAILED");
    }
    // The device is the layer's now: the game's NVN calls may reach it (the hooked definitions stop running the game's own code)
    Core::NvnLayer::GateOn();
}

void Detach() {
    nvnh_vk_archive_shutdown();
    g_pipeline_cache.store(nullptr, std::memory_order_release);
    g_scheduler.store(nullptr, std::memory_order_release);
    g_memory_allocator.store(nullptr, std::memory_order_release);
    g_device.store(nullptr, std::memory_order_release);
    g_program_id.store(0, std::memory_order_relaxed);
}

void FinishShutdown(VkResult idle_result) {
    {
        std::scoped_lock lock{g_dlss_fsr4_mutex};
        g_dlss_fsr4.reset();
        g_dlss_fsr4_target_h = 0;
        g_totk_fsr4.reset();   // bak116
        g_totk_fsr4_key = 0;
        g_ndsr_quicksr.reset();
    }
    if (!nvnh_vk_archive_finish_shutdown(idle_result == VK_SUCCESS)) {
        LOG_ERROR(Render_Vulkan, "NVN archive shutdown retained source references: device idle result {}",
                  static_cast<int>(idle_result));
    }
    nvnh_memory_detach();
}

const Device* GetDevice() {
    return g_device.load(std::memory_order_acquire);
}

Scheduler* GetScheduler() {
    return g_scheduler.load(std::memory_order_acquire);
}

PipelineCache* GetPipelineCache() {
    return g_pipeline_cache.load(std::memory_order_acquire);
}

u64 GetProgramId() {
    return g_program_id.load(std::memory_order_relaxed);
}

void SetProgramId(u64 program_id) {
    g_program_id.store(program_id, std::memory_order_relaxed);
}

int RunFsr4Dlss(const nvn_eden_dlss_params& params) {
    if (!Settings::values.fsr4_use_npu.GetValue()) {
        return 0;
    }
    static const int env_override = [] {
        const char* s = std::getenv("DM_VK_DLSS_FSR4");
        if (!s || !*s) return -1;
        return std::atoi(s) != 0 ? 1 : 0;
    }();
    if (env_override == 0) {
        return 0;
    }
    if (env_override < 0 && params.force_enable == 0 &&
        Settings::values.scaling_filter.GetValue() != Settings::ScalingFilter::Fsr4Npu) {
        return 0;
    }

    const Device* dev = g_device.load(std::memory_order_acquire);
    MemoryAllocator* alloc = g_memory_allocator.load(std::memory_order_acquire);
    if (!dev || !alloc || !params.cmdbuf || params.out_w == 0 || params.out_h == 0) {
        return 0;
    }

    std::scoped_lock lock{g_dlss_fsr4_mutex};
    if (!g_device.load(std::memory_order_relaxed)) {
        return 0;
    }
    // A pass that has not run for a while (the filter was switched away and back, or the game
    // stopped calling DLSS) holds a temporal history from then: made again, so its first frame resets
    // the history instead of blending a stale one into the new picture. Its objects are in no command
    // buffer still being recorded (it was not called meanwhile); the device wait covers submitted ones.
    static std::chrono::steady_clock::time_point last_call{};
    const auto now = std::chrono::steady_clock::now();
    const bool stale = g_dlss_fsr4 && now - last_call > std::chrono::milliseconds(500);
    last_call = now;
    if (stale) {
        LOG_INFO(Render_Vulkan, "FSR4 DLSS pass idle for over 500 ms: made again (history reset)");
    }
    if (!g_dlss_fsr4 || stale || g_dlss_fsr4_target_h != params.out_h ||
        g_dlss_fsr4->ShouldUpgradeTier(params.out_h, 0)) {
        if (g_dlss_fsr4) {
            (void)dev->GetLogical().WaitIdle();
            g_dlss_fsr4.reset();
        }
        g_dlss_fsr4 = std::make_unique<Fsr4Npu>(*dev, *alloc, 4,
                                                VkExtent2D{params.out_w, params.out_h}, 0u, true);
        g_dlss_fsr4_target_h = params.out_h;
    }
    return g_dlss_fsr4->RecordExternalDlss(
               *dev, reinterpret_cast<VkCommandBuffer>(params.cmdbuf), params)
               ? 1
               : 0;
}

// bak116: TotK's in-frame FSR4 (gfx_vk_totkup.inc). Its own state (a synchronous NPU session, the image path with
// motion vectors), made for the output size and the scene height; made again after 500 ms without a call (a stale
// history), when that size changes, or when the FSR4 Quality / NPU Performance setting asks for another tier.
int RunFsr4Totk(nvn_eden_fsr4_ext& params) {
    const bool finishing = params.stage == 2 || params.stage == 4;
    if (!finishing && (!Settings::values.fsr4_use_npu.GetValue() ||
                       Settings::values.scaling_filter.GetValue() != Settings::ScalingFilter::Fsr4Npu)) {
        return 0;
    }
    const Device* dev = g_device.load(std::memory_order_acquire);
    MemoryAllocator* alloc = g_memory_allocator.load(std::memory_order_acquire);
    if (!dev || !alloc || !params.cmdbuf || params.out_w == 0 || params.out_h == 0 || params.color_h == 0) {
        return 0;
    }
    std::scoped_lock lock{g_dlss_fsr4_mutex};
    if (!g_device.load(std::memory_order_relaxed)) {
        return 0;
    }
    const u64 key = (u64{params.out_w} << 48) | (u64{params.out_h} << 32) | (u64{params.color_w} << 16) | params.color_h;   // bak117: width too
    // The caller can wait for GPU completion between the two stages. Finish
    // with the same buffers and fence even if settings changed during that wait.
    if (finishing) {
        return g_totk_fsr4 && key == g_totk_fsr4_key
                   ? g_totk_fsr4->RecordExternalImages(*dev, params) : 0;
    }
    static std::chrono::steady_clock::time_point last_call{};
    const auto now = std::chrono::steady_clock::now();
    const bool stale = g_totk_fsr4 && now - last_call > std::chrono::milliseconds(500);
    last_call = now;
    // bak119: the tier follows the scene (1:1 onto a model input) when one fits; otherwise the FSR4 Quality setting as before
    const int scene_tier = Fsr4Npu::ExtTierForScene(params.color_w, params.color_h);
    const bool tier = g_totk_fsr4 && (scene_tier >= 0 ? !g_totk_fsr4->MatchesSceneTier(scene_tier)
                                                      : g_totk_fsr4->ShouldUpgradeTier(params.out_h, params.color_h));
    if (!g_totk_fsr4 || stale || key != g_totk_fsr4_key || tier) {
        if (g_totk_fsr4) {
            LOG_INFO(Render_Vulkan, "bak116: TotK FSR4 state made again ({})",
                     stale ? "idle over 500 ms" : tier ? "another tier or NPU performance" : "size changed");
            (void)dev->GetLogical().WaitIdle();
            g_totk_fsr4.reset();
        }
        g_totk_fsr4 = std::make_unique<Fsr4Npu>(*dev, *alloc, 4, VkExtent2D{params.out_w, params.out_h},
                                                params.color_h, true, true, params.color_w);
        g_totk_fsr4_key = key;
        params.prev_valid = 0;   // a new history
    }
    return g_totk_fsr4->RecordExternalImages(*dev, params);
}

int RunQuickSrNdsr(const nvn_eden_dlss_params* params, int stage) {
    const auto filter = Settings::values.scaling_filter.GetValue();
    const bool is_quicksr = filter == Settings::ScalingFilter::NpuQuickSrSharp ||
                            filter == Settings::ScalingFilter::NpuQuickSrQuality;
    if (stage == 0) {
        return is_quicksr ? 1 : 0;
    }
    if (!params || !params->cmdbuf || params->out_w == 0 || params->out_h == 0) {
        return 0;
    }
    if (stage == 1 && !is_quicksr) {
        return 0;
    }
    const Device* dev = g_device.load(std::memory_order_acquire);
    MemoryAllocator* alloc = g_memory_allocator.load(std::memory_order_acquire);
    if (!dev || !alloc) {
        return 0;
    }
    std::scoped_lock lock{g_dlss_fsr4_mutex};
    if (!g_device.load(std::memory_order_relaxed)) {
        return 0;
    }
    if (stage == 2) {
        return g_ndsr_quicksr && g_ndsr_quicksr->RunAndRecordExternalPresent(
                                     *dev, reinterpret_cast<VkCommandBuffer>(params->cmdbuf),
                                     *params)
                   ? 1
                   : 0;
    }
    const auto preset = (filter == Settings::ScalingFilter::NpuQuickSrQuality)
                            ? QuickSrDetail::Preset::Quality
                            : QuickSrDetail::Preset::Sharp;
    if (!g_ndsr_quicksr || g_ndsr_quicksr->Preset() != preset) {
        if (g_ndsr_quicksr) {
            (void)dev->GetLogical().WaitIdle();
            g_ndsr_quicksr.reset();
        }
        g_ndsr_quicksr = std::make_unique<QuickSrNpu>(
            *dev, *alloc, 4, VkExtent2D{params->out_w, params->out_h}, preset, true);
    }
    if (!g_ndsr_quicksr->RecordExternalPack(
            *dev, reinterpret_cast<VkCommandBuffer>(params->cmdbuf), *params)) {
        return 0;
    }
    // Positive still means successful pack to older DLLs. Only the matching
    // NVN2 build uses 2 to recognize the two in-game Sharp input profiles.
    const bool oot = preset == QuickSrDetail::Preset::Sharp &&
                     Common::OotLongshot::GpuActive(Settings::GetCurrentProgramID()) &&
                     dev->GetDriverID() == VK_DRIVER_ID_MESA_TURNIP &&
                     ((params->color_w == 960 && params->color_h == 540) ||
                      (params->color_w == 640 && params->color_h == 360));
    return oot ? 2 : 1;
}

} // namespace Vulkan::NvnBridge
