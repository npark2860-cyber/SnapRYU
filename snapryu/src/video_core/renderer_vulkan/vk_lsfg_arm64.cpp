// SPDX-License-Identifier: GPL-3.0-or-later
// Host adapter for the existing, unmodified LSFG ARM64 C ABI. No Anvil/ORT/QNN.
#include "video_core/renderer_vulkan/vk_lsfg_arm64.h"
#include "video_core/renderer_vulkan/vk_lsfg_arm64_oot.h"
#include "video_core/renderer_vulkan/vk_snap_go_capture.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include "common/env.h"
#include "common/fs/fs_util.h"
#include "common/logging.h"
#include "common/lsfg_runtime.h"
#include "common/oot_longshot.h"
#include "common/settings.h"
#include "common/steady_clock.h"
#include "video_core/frame_gen/lsfg_cemu.h"
#include "video_core/frame_gen/lossless_dll.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include <cstdlib>  // bak123: std::getenv (DM_LSFG_WAIT)
#if SNAPRYU_DIAGNOSTICS
#include <cstdlib>
#include <string_view>
#include "video_core/renderer_vulkan/vk_queue_lock_trace.h"
#endif
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vulkan_device.h"
#ifdef SNAPRYU_NVN_HOST
#include "nvnh_memory_guard.h"
#endif

namespace Vulkan {
namespace {
s64 Now() {
    return Common::SteadyClockSignedNs();
}
bool BakDiagEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("DM_VK_BAK_DIAG");
        return e && std::atoi(e) != 0;
    }();
    return on;
}
std::filesystem::path ExecutableDirectory() {
    std::array<wchar_t, 32768> path{};
    const auto size = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!size || size >= path.size()) throw std::runtime_error("Cannot locate executable");
    return std::filesystem::path(std::wstring(path.data(), size)).parent_path();
}
// Dependencies come only from the folder of SnapRYU.exe (user rule): no environment variable,
// no Eden data folder and no Steam installation is searched.
std::filesystem::path LosslessPath() {
    const auto local = ExecutableDirectory() / L"Lossless.dll";
    // Existing external-shader deployments keep their explicit file. If absent,
    // the self-contained DLL selects its embedded original shaders.
    return std::filesystem::is_regular_file(local) ? local : std::filesystem::path{};
}
VkImageMemoryBarrier Barrier(VkImage image, VkImageLayout old_layout, VkImageLayout new_layout,
                             VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.image = image; b.oldLayout = old_layout; b.newLayout = new_layout;
    b.srcAccessMask = src; b.dstAccessMask = dst;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}
#if SNAPRYU_DIAGNOSTICS
// SNAPRYU_LSFG_BISECT splits a crash that only happens with LSFG generating:
//   nodll  lsfg_arm64.dll never generates (no Initialize, no pipelines, no submits); the worker copies
//          the current frame into the output instead, the same path a failed generation takes.
//          Everything else in SnapRYU's LSFG path (copies, two presents per frame) stays.
//   drain  each generation is followed by drain() under submit_mutex, so its GPU work is complete
//          before anything else is submitted.
//   single nodll, and no generated frame is acquired or presented: the same copies are recorded,
//          then Composite presents the original once, as without LSFG (b101).
//   noshow nodll, and the generated frame is acquired, prepared, filled and flushed as usual but retired
//          with DiscardRenderedFrame instead of being presented (b103).
enum class LsfgBisect { Off, NoDll, Drain, Single, NoShow };
LsfgBisect BisectMode() {
    static const LsfgBisect mode = [] {
        const char* const value = std::getenv("SNAPRYU_LSFG_BISECT");
        const std::string_view v = value != nullptr ? value : "";
        return v == "nodll"    ? LsfgBisect::NoDll
               : v == "drain"  ? LsfgBisect::Drain
               : v == "single" ? LsfgBisect::Single
               : v == "noshow" ? LsfgBisect::NoShow
                               : LsfgBisect::Off;
    }();
    return mode;
}
const char* BisectName(LsfgBisect mode) {
    return mode == LsfgBisect::NoDll    ? "nodll"
           : mode == LsfgBisect::Drain  ? "drain"
           : mode == LsfgBisect::Single ? "single"
           : mode == LsfgBisect::NoShow ? "noshow"
                                        : "off";
}
bool BisectSkipsDll() {
    return BisectMode() == LsfgBisect::NoDll || BisectMode() == LsfgBisect::Single ||
           BisectMode() == LsfgBisect::NoShow;
}
#endif
vk::Image Image(MemoryAllocator& allocator, VkExtent2D extent, VkFormat format) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D; ci.format = format;
    ci.extent = {extent.width, extent.height, 1}; ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return allocator.CreateImage(ci);
}
// bak131: the commands of Transfer, also recorded into the LSFG queue's own command buffers.
void RecordTransfer(vk::CommandBuffer cmd, VkImage src, VkImage dst, VkExtent2D extent,
                    bool initialized, bool copy, VkExtent2D dest = {}) {
        if (!dest.width) dest = extent;
        const bool resize = dest.width != extent.width || dest.height != extent.height;
        const std::array before{
            Barrier(src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            Barrier(dst, initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    initialized ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT : 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT)};
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, {}, {}, before);
        constexpr VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        if (copy && !resize) {
            const VkImageCopy region{layer, {}, layer, {}, {extent.width, extent.height, 1}};
            cmd.CopyImage(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
        } else {
            const VkImageBlit region{layer, {{0,0,0},{s32(extent.width),s32(extent.height),1}},
                                     layer, {{0,0,0},{s32(dest.width),s32(dest.height),1}}};
            cmd.BlitImage(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region,
                          resize ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
        }
        const std::array after{
            Barrier(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT),
            Barrier(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)};
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, {}, {}, after);
}
void Transfer(Scheduler& scheduler, VkImage src, VkImage dst, VkExtent2D extent,
              bool initialized, bool copy, VkExtent2D dest = {}) {
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmd) {
        RecordTransfer(cmd, src, dst, extent, initialized, copy, dest);
    });
}
// Same rule as Eden's own frame generation (present/frame_gen.cpp ConfiguredFlowScale):
// auto follows the rendered/presented width in 5% steps, manual is the percent setting.
float FlowScale(VkExtent2D guest, u32 presented_width) {
    if (!Settings::values.frame_gen_flow_scale_auto.GetValue()) {
        return std::clamp(float(Settings::values.frame_gen_flow_scale.GetValue()) / 100.0f,
                          0.25f, 1.0f);
    }
    if (guest.width == 0 || presented_width == 0) return 1.0f;
    const float ratio = float(guest.width) * Settings::values.resolution_info.up_factor /
                        float(presented_width);
    return std::clamp(std::ceil(ratio * 20.0f) / 20.0f, 0.25f, 1.0f);
}
VkFormat EncodedFormat(VkFormat format) {
    if (format == VK_FORMAT_B8G8R8A8_SRGB) return VK_FORMAT_B8G8R8A8_UNORM;
    if (format == VK_FORMAT_R8G8B8A8_SRGB) return VK_FORMAT_R8G8B8A8_UNORM;
    return format;
}
} // namespace

struct Arm64Lsfg::Impl {
    VkInstance instance;
    const Device& device;
    MemoryAllocator& allocator;
    Scheduler& scheduler;
    PresentManager& present;
    Swapchain& swapchain;
    HMODULE library{};
    LsfgCemu* module{};
    LsfgCemuContext* context{};
    // bak131: 3 in LSFG-queue mode (the main queue writes frame id's slot while the LSFG queue may still read the
    // previous two), 2 otherwise.
    std::array<vk::Image, 3> history;
    u64 HistorySlots() const { return q1_on ? 3 : 2; }
    // bak131 (12-07): LSFG generation and the generated frame's copies run on a second graphics queue
    // (Device::GetLsfgQueue, its own GPU context), so the game and the compositor on queue 0 never wait for them.
    // That queue waits on the GPU for the main queue's tick of the frame (timeline); queue 0 never waits for it on
    // the GPU: the present thread waits on the CPU (vk_present_manager.cpp Bak131LsfgFrame) and drops a late
    // generated frame. DM_LSFG_QUEUE2=0, or no second queue, keeps everything on queue 0 as before.
    VkQueue q1{};
    bool q1_on{};
    vk::Semaphore q1_sem;            ///< timeline, value v = generation v done on the LSFG queue
    u64 q1_planned{};                ///< GPU thread: last value handed to the worker
    std::array<u64, 8> gen_value{};  ///< GPU thread: q1 value of generation id (id % 8)
    vk::CommandPool q1_pool;
    vk::CommandBuffers q1_cmds;      ///< 8 pairs (before generation, after generation)
    std::array<u64, 8> ring_val{};   ///< worker: q1 value each pair was last submitted with
    u64 ring_n{};                    ///< worker
    u64 reset_floor{};               ///< GPU thread: q1_planned at the last history reset
    std::atomic<u64> b131_slot_waits{}; // GPU thread increments, worker samples
    u64 b131_ring_waits{}, b131_fallbacks{}, b131_gens{};
    s64 b131_time{};
    vk::Image encoded_input, encoded_output, output;
    VkExtent2D extent{}, presentation{}, peak_guest{};
    VkFormat format{};
    float flow{};
    u64 sequence{};
    s64 last_time{};
    double interval{};
    OotLsfgCadence oot_cadence{};
    s64 oot_probe_ns{}, oot_display_ns{};
    unsigned oot_startup_frames{};
    bool oot_interrupted{};
    // Also set by the scheduler worker when a queued generation or reset fails.
    std::atomic<bool> failed{};
    bool allocated{};
    // bak123: encoded_output holds a generated frame (GENERAL layout). Was id > 2, wrong once a
    // generated frame can be skipped.
    bool encoded_output_ready{};
    // bak123: the generated frame takes a free presentation frame only if one is ready now
    // (TryGetRenderFrame); otherwise that generation is not shown and the original goes out at
    // once, so LSFG never holds the original frame, the GPU thread or the game. DM_LSFG_WAIT=1
    // restores the wait (GetRenderFrame). Host (GPU) thread only.
    int no_wait{-1};
    u64 b123_shown{}, b123_skipped{};
    s64 b123_time{};
    bool NoWait() {
        if (no_wait < 0) {
            const char* e = std::getenv("DM_LSFG_WAIT");
            no_wait = (e && std::atoi(e) != 0) ? 0 : 1;
            LOG_INFO(Render_Vulkan, "bak123: LSFG generated frame {}", no_wait
                     ? "only when a presentation frame is free now; otherwise skipped and the original shown at once (DM_LSFG_WAIT=1 restores the wait)"
                     : "waits for a presentation frame (DM_LSFG_WAIT=1, as before bak123)");
        }
        return no_wait != 0;
    }
    void Note123(bool shown) {
        if (!BakDiagEnabled()) return;
        ++(shown ? b123_shown : b123_skipped);
        const s64 now = Now();
        if (!b123_time) { b123_time = now; return; }
        if (now - b123_time < 10'000'000'000) return;
        LOG_INFO(Render_Vulkan, "bak123 ({:.1f} s): generated frames shown {}, skipped {} (no free presentation frame)",
                 double(now - b123_time) / 1e9, b123_shown, b123_skipped);
        b123_shown = b123_skipped = 0;
        b123_time = now;
    }
    bool logged{};     ///< Scheduler worker only.
    s64 stats_time{};  ///< Scheduler worker only.
#if SNAPRYU_DIAGNOSTICS
    u64 bisect_frames{};  ///< Scheduler worker only.
#endif
#define LSFG_PROC(name) decltype(&lsfg_cemu_##name) name{}
    LSFG_PROC(create); LSFG_PROC(set_enabled); LSFG_PROC(create_context);
    LSFG_PROC(generate_async); LSFG_PROC(reset_history); LSFG_PROC(drain);
    LSFG_PROC(destroy_context); LSFG_PROC(destroy); LSFG_PROC(get_stats);
#undef LSFG_PROC
    Impl(VkInstance i, const Device& d, MemoryAllocator& a, Scheduler& s,
         PresentManager& p, Swapchain& sc)
        : instance{i}, device{d}, allocator{a}, scheduler{s}, present{p}, swapchain{sc} {}
    static void Check(LsfgCemuStatus status, const LsfgCemuError& error) {
        if (status != LSFG_CEMU_OK) throw std::runtime_error(
            "LSFG status " + std::to_string(status) + ": " + error.message);
    }
    void Load() {
        if (module) return;
        // ABI v2 (generate_async), deployed as lsfg_arm64.dll with this host.
        const auto path = ExecutableDirectory() / L"lsfg_arm64.dll";
        // Its own imports resolve from its folder or System32 only (no PATH, no user DLL dirs).
        library = LoadLibraryExW(path.c_str(), nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!library) throw std::runtime_error("Cannot load lsfg_arm64.dll (Win32 " +
                                               std::to_string(GetLastError()) + ")");
#define LOAD(name) name = reinterpret_cast<decltype(name)>(GetProcAddress(library, "lsfg_cemu_" #name)); \
    if (!name) throw std::runtime_error("Missing LSFG export: " #name)
        LOAD(create); LOAD(set_enabled); LOAD(create_context); LOAD(generate_async); LOAD(reset_history);
        LOAD(drain); LOAD(destroy_context); LOAD(destroy); LOAD(get_stats);
#undef LOAD
        const auto lossless = LosslessPath();
        const auto& dispatch = device.GetDispatchLoader();
        LsfgCemuCreateInfo ci{};
        ci.struct_size = sizeof(ci); ci.abi_version = LSFG_CEMU_ABI_VERSION;
        ci.instance = instance; ci.physical_device = device.GetPhysical();
        ci.device = *device.GetLogical();
        ci.queue_family_index = device.GetGraphicsFamily();
        dispatch.vkGetDeviceQueue(ci.device, ci.queue_family_index, 0, &ci.queue);
        // bak131: the library gets the LSFG queue when there is one (it submits only to the queue it is given)
        q1 = device.GetLsfgQueue();
        const VkSemaphore master_timeline = scheduler.GetMasterSemaphore().TimelineHandle();
        q1_on = q1 != VK_NULL_HANDLE && master_timeline != VK_NULL_HANDLE && device.IsTimelineSemaphoreEnabled();
#if SNAPRYU_DIAGNOSTICS
        if (BisectMode() != LsfgBisect::Off) q1_on = false;
#endif
        if (q1_on) {
            ci.queue = q1;
            VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; type.initialValue = 0;
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            sci.pNext = &type;
            q1_sem = device.GetLogical().CreateSemaphore(sci);
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            pci.queueFamilyIndex = device.GetGraphicsFamily();
            q1_pool = device.GetLogical().CreateCommandPool(pci);
            q1_cmds = q1_pool.Allocate(16);
        }
        LOG_INFO(Render_Vulkan, "bak131: LSFG generation {}", q1_on
                 ? "on graphics queue 1, synchronized to the original with the GPU timeline (DM_LSFG_QUEUE2=0: one queue)"
                 : (q1 ? "on the main queue: no timeline semaphore (or LSFG_BISECT), as before bak131"
                       : "on the main queue as before bak131 (no second queue, or DM_LSFG_QUEUE2=0)"));
        ci.get_instance_proc_addr = dispatch.vkGetInstanceProcAddr;
        ci.get_device_proc_addr = dispatch.vkGetDeviceProcAddr;
        ci.lossless_dll_path = lossless.empty() ? nullptr : lossless.c_str();
        ci.gpu_wait_timeout_ns = 5'000'000'000ULL;
        ci.timeline_semaphore_enabled = device.IsTimelineSemaphoreEnabled();
        ci.shader_storage_image_extended_formats_enabled = device.HasStorageImageExtendedFormats();
        // Same choice as Eden's own frame generation (present/lsfg_shaders.cpp).
        const bool fp16 = device.IsFloat16Supported() && Settings::values.frame_gen_fp16.GetValue();
        ci.fp16_shaders_enabled = fp16 ? VK_TRUE : VK_FALSE;
        LsfgCemuError error{};
        Check(create(&ci, &module, &error), error);
        Check(set_enabled(module, VK_TRUE, &error), error);
        LOG_INFO(Render_Vulkan, "LSFG ARM64 module loaded: {}; original shader source: {}; Quality {} 2X; GPU only, queue-ordered",
                 Common::FS::PathToUTF8String(path),
                 lossless.empty() ? "embedded" : Common::FS::PathToUTF8String(lossless),
                 fp16 ? "FP16" : "FP32");
#if SNAPRYU_DIAGNOSTICS
        LOG_INFO(Render_Vulkan, "LSFG_BISECT mode={}", BisectName(BisectMode()));
#endif
    }
    void Fail(const char* what) noexcept {
        failed.store(true);
        Settings::LsfgRuntime::active.store(false);
        try {
            Settings::LsfgRuntime::Failure(what);
            LOG_ERROR(Render_Vulkan, "LSFG ARM64 unavailable; original frames only: {}", what);
        } catch (...) {
        }
    }
    void ResetHost() {
        sequence = 0; last_time = 0; interval = 0;
        oot_interrupted = false;
        encoded_output_ready = false;  // bak123: next use starts from UNDEFINED (always valid)
        reset_floor = q1_planned;      // bak131: generations before the reset may still read the history slots
        Settings::LsfgRuntime::active.store(false);
    }
    void Reset() {
        oot_cadence = {};
        ResetHistory();
    }
    void ResetHistory() {
        // History is reset on the worker, in queue order after the last queued generation.
        if (sequence && context) scheduler.Record([this](vk::CommandBuffer) { ResetModule(); });
        ResetHost();
    }
    static bool OotAutoEnabled(bool remote_only) {
        // Compact mode has its own presentation target independent of the local monitor.
        if (remote_only || !Common::OotLongshot::Active()) return false;
        static const bool enabled = Common::EnvBool("SNAPRYU_OOT_LSFG_AUTO", true);
        return enabled;
    }
    void InterruptOotHistory() {
        if (sequence && !oot_interrupted) {
            oot_interrupted = true;
            Settings::LsfgRuntime::active.store(false);
        }
    }
    bool OotAdmit(const Frame& frame) {
        const auto fmt = EncodedFormat(swapchain.GetImageFormat());
        if (frame.width < 128 || frame.height < 128 ||
            (fmt != VK_FORMAT_R8G8B8A8_UNORM && fmt != VK_FORMAT_B8G8R8A8_UNORM)) {
            oot_cadence = {};
            return false;
        }
        const auto now = Now();
        // A few slow boot-logo frames can otherwise compile the full LSFG
        // pipeline under the submit mutex before the first AV1 output. Let
        // the original cadence settle once, without touching playback speed.
        if (oot_startup_frames < 120 &&
            Common::OotLongshot::GpuActive(Settings::GetCurrentProgramID())) {
            ++oot_startup_frames;
            return false;
        }
        if (Common::OotLongshot::MoviePlaying(now)) {
            // Keep 60 Hz originals through the opening and its menu overlay.
            // Resume from fresh cadence and history after the decoder stops.
            oot_cadence = {};
            return false;
        }
        if (!oot_probe_ns || now - oot_probe_ns >= 5'000'000'000) {
            const auto period = present.DisplayRefreshPeriodNs();
            if (!oot_probe_ns || period != oot_display_ns) {
                LOG_INFO(Render_Vulkan, "OoT Longshot LSFG Auto: display {:.1f} Hz",
                         period > 0 ? 1e9 / double(period) : 60.0);
            }
            oot_display_ns = period;
            oot_probe_ns = now;
        }
        return oot_cadence.Admit(now, oot_display_ns);
    }
    // Scheduler worker.
    void ResetModule() noexcept {
        if (failed.load()) return;
        try {
#if SNAPRYU_DIAGNOSTICS
            QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::LsfgReset};
#endif
            std::scoped_lock lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
            queue_trace.Acquired();
#endif
            LsfgCemuError error{};
            Check(drain(context, 5'000'000'000ULL, &error), error);
            Check(reset_history(context, &error), error);
        } catch (const std::exception& e) {
            Fail(e.what());
        }
    }
    void Ensure(u32 width, u32 height, float next_flow) {
        Load();
        const auto native_format = swapchain.GetImageFormat();
        const auto next_format = EncodedFormat(native_format);
        if (allocated && (encoded_input || native_format == format) &&
            width == presentation.width && height == presentation.height &&
            next_format == format && next_flow == flow) return;
        // Queued generations and resets use the context and images replaced below.
        scheduler.Finish();
        scheduler.WaitWorker();
        WaitLsfgQueue("Ensure");  // bak131
        if (context) {
#if SNAPRYU_DIAGNOSTICS
            QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::LsfgDestroyContext};
#endif
            std::scoped_lock lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
            queue_trace.Acquired();
#endif
            LsfgCemuError error{};
            if (q1_on) Check(drain(context, 5'000'000'000ULL, &error), error);  // bak131
            Check(destroy_context(&context, &error), error);
        }
        if (next_format != VK_FORMAT_R8G8B8A8_UNORM && next_format != VK_FORMAT_B8G8R8A8_UNORM)
            throw std::runtime_error("LSFG ARM64 requires SDR RGBA/BGRA8 output");
        for (const auto fmt : {next_format, VK_FORMAT_R8G8B8A8_UNORM}) {
            const auto flags = device.GetPhysical().GetFormatProperties(fmt).optimalTilingFeatures;
            if ((flags & (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT)) !=
                (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT))
                throw std::runtime_error("LSFG color-conversion blit is unsupported");
        }
        presentation = {width, height};
        // Bananza already uses most of a 30 Hz GPU budget on Adreno. Limit
        // the optical flow and interpolation surfaces only. Keep the originals
        // and the format-preserving copies at the swapchain resolution.
        constexpr u32 bananza_flow_width = 768;
        if (Settings::GetCurrentProgramID() == 0x040074A01BF12000ULL &&
            device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP && width > bananza_flow_width &&
            (device.GetPhysical().GetFormatProperties(next_format).optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
            (device.GetPhysical().GetFormatProperties(VK_FORMAT_R8G8B8A8_UNORM).optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
            height = (std::max)(2u, 2 * static_cast<u32>(
                std::lround((bananza_flow_width * 0.5) * height / width)));
            width = bananza_flow_width;
        }
        extent = {width, height}; format = next_format; flow = next_flow;
        for (auto& image : history) image = Image(allocator, extent, VK_FORMAT_R8G8B8A8_UNORM);
        output = Image(allocator, extent, VK_FORMAT_R8G8B8A8_UNORM);
        // For a scaled UNORM pair the blit can change channel order and
        // size in one pass. The two full-size scratch copies are necessary
        // for SRGB, where a direct blit would apply a transfer function.
        const bool direct = q1_on && extent.width != presentation.width && native_format == format;
        if (direct) {
            encoded_input = {};
            encoded_output = {};
        } else {
            encoded_input = Image(allocator, presentation, format);
            encoded_output = Image(allocator, presentation, format);
        }
        allocated = true;
        LsfgCemuContextInfo ci{sizeof(ci), width, height, VK_FORMAT_R8G8B8A8_UNORM, flow};
        LsfgCemuError error{};
        Check(create_context(module, &ci, &context, &error), error);
        ResetHost();
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([image = *output](vk::CommandBuffer cmd) {
            const auto barrier = Barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                          0, VK_ACCESS_TRANSFER_WRITE_BIT);
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, barrier);
        });
        LOG_INFO(Render_Vulkan, "LSFG ARM64 processing {}x{}, presentation {}x{}, flow scale {}%, direct blit={}",
                 width, height, presentation.width, presentation.height, int(std::lround(flow * 100.0f)), direct);
    }
    bool Process(Frame* frame, const Layout::FramebufferLayout& layout, BlitScreen& blit,
                 VkExtent2D guest, SnapGoCapture* capture, bool remote_only) {
        if (failed.load()) {
            // A worker failure can land after the previous frame set active.
            Settings::LsfgRuntime::active.store(false);
            return false;
        }
        if (!Settings::values.frame_gen.GetValue() || Settings::LsfgRuntime::paused.load()) {
            if (sequence) Reset();
            else oot_cadence = {};
            return false;
        }
        const bool oot_auto = OotAutoEnabled(remote_only);
        // Admit before any history copy, frame ID or queue reservation. A
        // rejected original therefore makes no holes in the queue-1 ring.
        if (oot_auto && !OotAdmit(*frame)) {
            InterruptOotHistory();
            return false;
        }
        if (oot_interrupted) {
            // Do not drain while passing originals through. Resume with a new
            // first sample only after all older history reads retire.
            if (q1_on && q1_sem.GetCounter() < q1_planned) return false;
            if (sequence > 1) ResetHistory();
            else ResetHost();
        }
        peak_guest.width = (std::max)(peak_guest.width, guest.width);
        peak_guest.height = (std::max)(peak_guest.height, guest.height);
        Ensure(frame->width, frame->height, FlowScale(peak_guest, frame->width));
        const s64 now = Now();
        if (last_time && now - last_time > 1'000'000'000) Reset();
        const u64 id = sequence + 1;
        // bak131: slot id % 3 was last read by generation id - 2 (as its previous frame) on the LSFG queue.
        if (q1_on && (id > 3 || reset_floor)) {
            const u64 need = id > 3 ? gen_value[(id - 2) % 8] : reset_floor;
            if (q1_sem.GetCounter() < need) {
                if (oot_auto) {
                    // Do not advance the sequence or overwrite a slot still read by queue 1.
                    InterruptOotHistory();
                    return false;
                }
                ++b131_slot_waits;
                if (!q1_sem.Wait(need, 5'000'000'000ULL))
                    throw std::runtime_error("bak131: LSFG queue generation not done in 5 s");
            }
            if (id > 3) reset_floor = 0;
        }
        if (last_time) {
            const double dt = std::clamp(double(now - last_time), 8'000'000., 66'666'667.);
            interval = interval > 0.0 ? interval * .8 + dt * .2 : dt;
        }
        last_time = now;
        sequence = id;
        const u64 hn = HistorySlots();  // bak131
        // Copy into UNORM first to preserve encoded RGB bytes on an SRGB swapchain.
        // Only the subsequent UNORM-to-UNORM blit swaps BGRA/RGBA channels.
        VkImage source = *frame->image;
        if (encoded_input) {
            Transfer(scheduler, source, *encoded_input, presentation, id > 1, true);
            source = *encoded_input;
        }
        Transfer(scheduler, source, *history[id % hn], presentation, id > hn,
                 format == VK_FORMAT_R8G8B8A8_UNORM, extent);
        if (id == 1) return false;
        if (q1_on) {
            // The generated image belongs to the other queue. Keep the
            // original available to capture before signaling its semaphore.
            if (capture) capture->Single(frame, swapchain.GetImageFormat(), layout);
            return ProcessQ1(frame, layout, blit, id, remote_only, oot_auto);
        }
#if SNAPRYU_DIAGNOSTICS
        if (BisectMode() == LsfgBisect::Single) {
            scheduler.Flush();
            const LsfgCemuGenerateInfo single{sizeof(LsfgCemuGenerateInfo), *history[(id - 1) % 2],
                                              *history[id % 2], *output, id - 1, id, VK_NULL_HANDLE};
            scheduler.Record([this, single](vk::CommandBuffer cmd) { Generate(single, cmd); });
            return false;
        }
#endif
        // No CPU wait for the GPU here. The worker submits in FIFO order on the one
        // graphics queue: this frame's work, then the generation, then the generated
        // frame's copies recorded below.
        scheduler.Flush();
        const LsfgCemuGenerateInfo gi{sizeof(LsfgCemuGenerateInfo), *history[(id - 1) % hn],
                                      *history[id % hn], *output, id - 1, id, VK_NULL_HANDLE};
        scheduler.Record([this, gi](vk::CommandBuffer cmd) { Generate(gi, cmd); });
        // bak123: the generation above always runs (the library needs continuous frame IDs);
        // only showing it depends on a free presentation frame.
        const bool try_only = oot_auto || NoWait();
        Frame* generated = try_only ? present.TryGetRenderFrame(frame->width, frame->height, oot_auto)
                                   : present.GetRenderFrame();
        if (!generated) {
            if (!try_only)
                return true;
            Note123(false);
            scheduler.Flush(*frame->render_ready);
            if (remote_only) present.DiscardRenderedFrame(frame);
            else present.Present(frame);
            scheduler.DispatchWork();
            Settings::LsfgRuntime::active.store(true);
            return true;
        }
        if (try_only) Note123(true);
        blit.PrepareFrame(device, generated, layout);
        Transfer(scheduler, *output, *encoded_output, extent, encoded_output_ready,
                 format == VK_FORMAT_R8G8B8A8_UNORM, presentation);
        encoded_output_ready = true;
        Transfer(scheduler, *encoded_output, *generated->image, presentation, false, true);
        if (capture) {
            const s64 capture_half = s64(std::clamp(interval > 0 ? interval * .5 : 16'666'667.,
                                                   4'166'667., 50'000'000.));
            capture->Pair(generated, frame, swapchain.GetImageFormat(), layout, capture_half);
        }
        scheduler.Flush(*generated->render_ready);
        const s64 display_time = Now();
        const s64 half_interval = s64(std::clamp(interval > 0 ? interval * .5 : 16'666'667.,
                                                4'166'667., 50'000'000.));
        // The original follows half an interval after the generated frame is really
        // ready (as when this thread waited for the generation), not after its submit.
#if SNAPRYU_DIAGNOSTICS
        if (BisectMode() == LsfgBisect::NoShow) {
            present.DiscardRenderedFrame(generated);
        } else
#endif
        if (remote_only) present.DiscardRenderedFrame(generated);
        else present.Present(generated, display_time, true, half_interval);
        scheduler.Flush(*frame->render_ready);
        if (remote_only) present.DiscardRenderedFrame(frame);
        else present.Present(frame, display_time + half_interval, false);
        scheduler.DispatchWork();
        Settings::LsfgRuntime::active.store(true);
        return true;
    }
    // bak131: GPU thread. This frame's main-queue work (compositing, the copy into history) is submitted with
    // tick t; the worker then submits the generation and the generated frame's copies on the LSFG queue, waiting
    // there for t. Both the timeline and the generated frame's render_ready semaphore are signaled by SubmitSignal.
    bool ProcessQ1(Frame* frame, const Layout::FramebufferLayout& layout, BlitScreen& blit, u64 id,
                   bool remote_only, bool oot_auto) {
        const u64 hn = HistorySlots();
        // Signal the original in the same submission as its history copy.
        // Neither the library nor a second main-queue submission is needed
        // to release it when the generated frame misses its deadline.
        const u64 t = scheduler.Flush(*frame->render_ready);
        const u64 v = ++q1_planned;
        gen_value[id % 8] = v;
        const LsfgCemuGenerateInfo gi{sizeof(LsfgCemuGenerateInfo), *history[(id - 1) % hn],
                                      *history[id % hn], *output, id - 1, id, VK_NULL_HANDLE};
        const bool try_only = oot_auto || NoWait();
        Frame* generated = try_only ? present.TryGetRenderFrame(frame->width, frame->height, oot_auto)
                                    : present.GetRenderFrame();
        if (try_only) Note123(generated != nullptr);
        if (generated) blit.PrepareFrame(device, generated, layout);
        const VkImage target = generated ? *generated->image : VK_NULL_HANDLE;
        const VkSemaphore ready = generated ? *generated->render_ready : VK_NULL_HANDLE;
        const bool out_init = encoded_output_ready;
        if (generated) encoded_output_ready = true;
        const bool rgba = format == VK_FORMAT_R8G8B8A8_UNORM;
        scheduler.Record([this, gi, t, v, target, ready, out_init, rgba](vk::CommandBuffer) {
            Q1Generate(gi, t, v, target, ready, out_init, rgba);
        });
        const s64 half_interval = s64(std::clamp(interval > 0 ? interval * .5 : 16'666'667.,
                                                4'166'667., 50'000'000.));
        const s64 display_time = Now();
        if (generated) {
            generated->wait_timeline = *q1_sem;
            generated->wait_value = v;
            generated->oot_original_due_ns = oot_auto ? display_time + half_interval : 0;
            if (remote_only) present.DiscardRenderedFrame(generated);
            else present.Present(generated, display_time, true, half_interval);
        }
        if (remote_only) present.DiscardRenderedFrame(frame);
        else if (generated) present.Present(frame, display_time + half_interval, false);
        else present.Present(frame);
        scheduler.DispatchWork();
        Settings::LsfgRuntime::active.store(true);
        return true;
    }
    // bak131: scheduler worker. Everything submitted here goes to the LSFG queue under submit_mutex
    // (shared with Bak131LsfgFrame so SubmitSignal always precedes any retire wait on render_ready);
    // whatever fails, value v and render_ready are still signaled so present/GPU threads never hang.
    void Q1Generate(const LsfgCemuGenerateInfo& gi, u64 t, u64 v, VkImage target, VkSemaphore ready,
                    bool out_init, bool rgba) noexcept {
        const auto& dld = device.GetDispatchLoader();
        const VkSemaphore master = scheduler.GetMasterSemaphore().TimelineHandle();
        bool submitted = false;
        try {
            const u64 r = ring_n++ % 8;
            if (ring_val[r] && q1_sem.GetCounter() < ring_val[r]) {
                ++b131_ring_waits;
                if (!q1_sem.Wait(ring_val[r], 5'000'000'000ULL))
                    throw std::runtime_error("bak131: LSFG queue command buffer still in use after 5 s");
            }
            ring_val[r] = v;
            const vk::CommandBuffer before{q1_cmds[r * 2], dld};
            const vk::CommandBuffer after{q1_cmds[r * 2 + 1], dld};
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            std::scoped_lock lock{scheduler.submit_mutex};
            // 1) wait for the main queue's tick t (this frame's copy into history), then a full barrier
            before.Begin(bi);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            before.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, mb);
            before.End();
            {
                const VkCommandBuffer cb = *before;
                const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
                ti.waitSemaphoreValueCount = 1; ti.pWaitSemaphoreValues = &t;
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.pNext = &ti;
                si.waitSemaphoreCount = 1; si.pWaitSemaphores = &master; si.pWaitDstStageMask = &stage;
                si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                vk::Check(dld.vkQueueSubmit(q1, 1, &si, VK_NULL_HANDLE));
            }
            // 2) the generation, submitted by the library on the same queue
            bool generated_ok = false;
            if (!failed.load()) {
                try {
                    LsfgCemuError error{};
                    Check(generate_async(context, &gi, &error), error);
                    LogStats();
                    generated_ok = true;
                } catch (const std::exception& e) {
                    Fail(e.what());
                }
            }
            // 3) the generated frame's copies (or the current frame when the generation failed), then signal
            after.Begin(bi);
            if (!generated_ok) {
                ++b131_fallbacks;
                RecordTransfer(after, gi.current_image, gi.output_image, extent, true, true);
            }
            if (target && !encoded_output) {
                RecordTransfer(after, *output, target, extent, false, false, presentation);
            } else if (target) {
                RecordTransfer(after, *output, *encoded_output, extent, out_init, rgba, presentation);
                RecordTransfer(after, *encoded_output, target, presentation, false, true);
            }
            after.End();
            SubmitSignal(*after, v, ready);
            submitted = true;
            ++b131_gens;
            Log131();
        } catch (const std::exception& e) {
            Fail(e.what());
        }
        if (!submitted) {
            try {
                std::scoped_lock lock{scheduler.submit_mutex};
                SubmitSignal(VK_NULL_HANDLE, v, ready);
            } catch (...) {
            }
        }
    }
    // bak131: under submit_mutex. Signals the LSFG timeline with v and the generated frame's render_ready.
    void SubmitSignal(VkCommandBuffer cb, u64 v, VkSemaphore ready) {
        const VkSemaphore done = *q1_sem;
        const std::array<VkSemaphore, 2> sems{done, ready};
        const std::array<u64, 2> values{v, 0};
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.signalSemaphoreValueCount = ready ? 2 : 1; ti.pSignalSemaphoreValues = values.data();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ti;
        si.commandBufferCount = cb ? 1 : 0; si.pCommandBuffers = cb ? &cb : nullptr;
        si.signalSemaphoreCount = ready ? 2 : 1; si.pSignalSemaphores = sems.data();
        vk::Check(device.GetDispatchLoader().vkQueueSubmit(q1, 1, &si, VK_NULL_HANDLE));
    }
    // bak131: worker; one line every 10 s (DM_VK_BAK_DIAG=1).
    void Log131() {
        if (!BakDiagEnabled()) return;
        const s64 now = Now();
        if (!b131_time) { b131_time = now; return; }
        if (now - b131_time < 10'000'000'000) return;
        LOG_INFO(Render_Vulkan, "bak131 ({:.1f} s): LSFG queue generations {}, GPU thread waits for a history slot {}, worker waits for a command buffer {}, failed generations shown as the current frame {}",
                 double(now - b131_time) / 1e9, b131_gens, b131_slot_waits.exchange(0), b131_ring_waits, b131_fallbacks);
        b131_gens = b131_ring_waits = b131_fallbacks = 0;
        b131_time = now;
    }
    // bak131: GPU thread, after the worker is idle: everything handed to the LSFG queue is finished.
    void WaitLsfgQueue(const char* where) {
        if (!q1_on || !q1_planned) return;
        if (!q1_sem.Wait(q1_planned, 5'000'000'000ULL))
            LOG_ERROR(Render_Vulkan, "bak131: LSFG queue value {} not reached in 5 s ({})", q1_planned, where);
    }
    // Scheduler worker, between this frame's submit and the generated frame's copies,
    // which are recorded into cmd after this returns.
    void Generate(const LsfgCemuGenerateInfo& gi, vk::CommandBuffer cmd) noexcept {
#if SNAPRYU_DIAGNOSTICS
        if (BisectMode() != LsfgBisect::Off && ++bisect_frames % 600 == 1) {
            LOG_INFO(Render_Vulkan, "LSFG_BISECT mode={} frames={}", BisectName(BisectMode()),
                     bisect_frames);
        }
        if (!BisectSkipsDll() && !failed.load()) {
#else
        if (!failed.load()) {
#endif
            try {
#if SNAPRYU_DIAGNOSTICS
                QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::LsfgGenerate};
#endif
                std::scoped_lock lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
                queue_trace.Acquired();
#endif
                LsfgCemuError error{};
                Check(generate_async(context, &gi, &error), error);
#if SNAPRYU_DIAGNOSTICS
                if (BisectMode() == LsfgBisect::Drain) {
                    Check(drain(context, 5'000'000'000ULL, &error), error);
                }
#endif
                LogStats();
                return;
            } catch (const std::exception& e) {
                Fail(e.what());
            }
        }
        // The generated frame is already queued: show the current frame again instead of
        // a stale or undefined output.
        const std::array before{
            Barrier(gi.current_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            Barrier(gi.output_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT)};
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, {}, {}, before);
        constexpr VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        const VkImageCopy region{layer, {}, layer, {}, {extent.width, extent.height, 1}};
        cmd.CopyImage(gi.current_image, VK_IMAGE_LAYOUT_GENERAL, gi.output_image,
                      VK_IMAGE_LAYOUT_GENERAL, region);
        const auto after = Barrier(gi.output_image, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, after);
    }
    // Scheduler worker, under submit_mutex.
    void LogStats() {
        if (logged && !BakDiagEnabled()) return;
        const s64 now = Now();
        if (logged && now - stats_time < 10'000'000'000) return;
        LsfgCemuStats stats{}; stats.struct_size = sizeof(stats);
        LsfgCemuError error{};
        Check(get_stats(module, &stats, &error), error);
        if (!logged) {
            LOG_INFO(Render_Vulkan, "LSFG ARM64 real generation submitted: extracted={} shaders={} pipelines={} warmups={} outputs={}",
                     stats.shader_extraction_pass, stats.shader_modules, stats.compute_pipelines,
                     stats.warmup_generations, stats.generated_outputs);
            logged = true;
        } else {
            // previous_waits counts generations the GPU had not finished when the next
            // frame arrived; it stays near 0 when LSFG fits in the frame time.
            LOG_INFO(Render_Vulkan, "LSFG_ASYNC generations={} previous_waits={} history_resets={}",
                     stats.async_generations, stats.async_previous_waits, stats.history_resets);
        }
        stats_time = now;
    }
    bool Shutdown() {
        Settings::LsfgRuntime::active.store(false);
        if (allocated) {
            scheduler.Finish();
            scheduler.WaitWorker();
            WaitLsfgQueue("Shutdown");  // bak131
        }
#if SNAPRYU_DIAGNOSTICS
        QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::LsfgShutdown};
#endif
        std::scoped_lock lock{scheduler.submit_mutex};
#if SNAPRYU_DIAGNOSTICS
        queue_trace.Acquired();
#endif
        LsfgCemuError error{};
        if (context) {
            const auto status = drain(context, 5'000'000'000ULL, &error);
            if (status != LSFG_CEMU_OK && status != LSFG_CEMU_DEVICE_LOST) {
                LOG_ERROR(Render_Vulkan, "LSFG drain failed; retaining in-flight resources: {}", error.message);
                return false;
            }
            if (destroy_context(&context, &error) != LSFG_CEMU_OK) return false;
        }
        if (module && destroy(&module, &error) != LSFG_CEMU_OK) return false;
        if (library) { FreeLibrary(library); library = nullptr; }
        return true;
    }
};
Arm64Lsfg::Arm64Lsfg(VkInstance i, const Device& d, MemoryAllocator& a, Scheduler& s,
                     PresentManager& p, Swapchain& sc)
    : impl{std::make_unique<Impl>(i, d, a, s, p, sc)} {}
Arm64Lsfg::~Arm64Lsfg() {
    try { if (impl->Shutdown()) return; }
    catch (const std::exception& e) { LOG_ERROR(Render_Vulkan, "LSFG shutdown: {}", e.what()); }
    // A submitted GPU job must never outlive images or its DLL. On an unrecoverable
    // drain failure retain the bounded session until process exit/device teardown.
    (void)impl.release();
}
bool Arm64Lsfg::Process(Frame* frame, const Layout::FramebufferLayout& layout, BlitScreen& blit,
                        VkExtent2D guest, SnapGoCapture* capture, bool remote_only) {
    try { return impl->Process(frame, layout, blit, guest, capture, remote_only); }
    catch (const vk::Exception& e) {
#ifdef SNAPRYU_NVN_HOST
        if (nvnh_guard_enabled() && (e.GetResult() == VK_ERROR_OUT_OF_HOST_MEMORY ||
                                    e.GetResult() == VK_ERROR_OUT_OF_DEVICE_MEMORY)) throw;
#endif
        impl->Fail(e.what());
        return false;
    }
    catch (const std::bad_alloc& e) {
#ifdef SNAPRYU_NVN_HOST
        if (nvnh_guard_enabled()) throw;
#endif
        impl->Fail(e.what());
        return false;
    }
    catch (const std::exception& e) {
#ifdef SNAPRYU_NVN_HOST
        if (nvnh_memory_stopped()) throw;
#endif
        impl->Fail(e.what());
        return false;
    }
}
void Arm64Lsfg::Reset() { impl->Reset(); }
} // namespace Vulkan
