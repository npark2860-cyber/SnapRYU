// SPDX-License-Identifier: GPL-2.0-or-later

#if defined(SNAPRYU_NVN_HOST)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <exception>
#include <mutex>
#include <string>
#include <typeinfo>

#include <fmt/format.h>
#endif

#include <atomic>
#include <bit>
#include <cstring>

#include "common/logging.h"
#include "common/oot_longshot.h"
#include "common/settings.h"
#include "core/nvn/nvn_layer.h"
#include "core/nvn/oot_profile.h"

#if defined(SNAPRYU_NVN_HOST)
#include "common/cpu_features.h"
#include "common/env.h"
#include "common/host_memory.h"
#include "core/memory.h"
#include "core/nvn/nvn_gate.h"
#include "core/nvn/sv1.h"
#include "nvn_host/nvn_backend_loader.h"
#include "nvnh_policy.h"
#include "nvnh_api.h"
#endif

namespace Core::NvnLayer {

namespace {
std::atomic<bool> g_wanted{false};
std::atomic<u64> g_oot_counter{};
#if defined(_WIN32) && defined(SNAPRYU_NVN_HOST)
bool g_oot_set_range{};
#endif

void ResetOotProfile() {
#if defined(SNAPRYU_NVN_HOST)
    if (Common::OotLongshot::gpu_enabled.load(std::memory_order_acquire)) {
        Core::NvnBackend::SetOotGpu(false);
    }
#endif
    Common::OotLongshot::Reset();
    g_oot_counter.store(0, std::memory_order_release);
#if defined(_WIN32) && defined(SNAPRYU_NVN_HOST)
    if (g_oot_set_range) {
        const char* value = std::getenv("DM_VK_S48_MB");
        if (value && std::strcmp(value, "16") == 0) {
            _putenv_s("DM_VK_S48_MB", "");
        }
        g_oot_set_range = false;
    }
#endif
}
// Write faults on pages of the layer's pools that the layer did not cause (OnWatchedWrite): how many, and the first address
std::atomic<u64> g_foreign_faults{0};
std::atomic<u64> g_foreign_first{0};
// Faults on the same page again right after "run it again" (OnWatchedWrite), the longest run and where, neighbouring pages released
std::atomic<u64> g_repeat_faults{0};
std::atomic<u64> g_repeat_worst{0};
std::atomic<u64> g_repeat_addr{0};
std::atomic<u64> g_neighbour_releases{0};
// Per thread: the page OnWatchedWrite last let run again, when (QueryPerformanceCounter), and how many times in a row it came back at once
struct WatchRepeat {
    u64 page;
    s64 when;
    u64 count;
};
thread_local WatchRepeat t_repeat{};

#if defined(SNAPRYU_NVN_HOST)
// s23 (SetGuestMemory): [mem, mem + size) of the game's memory as one range of SnapRYU's backing memory, or null when a page of it is unmapped
// or its pages are not one physically contiguous run. The host layer imports a pool chunk there (nvnh_import_alias)
std::atomic<Core::Memory::Memory*> g_guest_memory{nullptr};

// s28 (SetBackingMemory): a range whose pages are runs of the backing that do not follow each other (it crosses two of the views the game mapped: the host
// layer's s13 bridges) gets a view of its own, those runs side by side (HostMemory::MapBackingRuns), and the layer imports that: the same physical pages, so
// the GPU sees what the game writes with no copy. Xenoblade 3 run 32 (11-12): its first bridge was copied, the copy's write watch faulted thousands of times a
// second, and the game froze 25 s later. Views are kept (an import can outlive its pool) and found again for the same range and pages; at most 64, of at most
// 256 MB and 64 runs each
std::atomic<Common::HostMemory*> g_backing{nullptr};
std::atomic<u64> g_content_backing_id{0};
extern "C" uint64_t snapryu_host_map_gen(void);
extern "C" uint64_t snapryu_map_ev_mark(void);
extern "C" uint64_t nvn_sparse_gen(void);

// F2: only atomic reads here; the producer also runs on the NCE fault path.
uint64_t ContentEpoch() {
    if (snapryu_map_ev_mark() == UINT64_MAX || nvnh_content_sparse_busy()) return UINT64_MAX;
    const u64 host = snapryu_host_map_gen(), sparse = nvn_sparse_gen();
    if (host >= UINT64_MAX - sparse) return UINT64_MAX;
    const u64 epoch = host + sparse;
    if (snapryu_map_ev_mark() == UINT64_MAX || nvnh_content_sparse_busy()) return UINT64_MAX;
    return epoch;
}

// Called only by the bounded normal-thread observer. No import, allocation or
// guest data read: GetPointerSilent resolves the stable backing view, including
// sparse aliases resolved through the native page table under its own lock.
int ContentResolve(u64 address, u64 length, nvnc_backing* out) {
    auto* memory = g_guest_memory.load(std::memory_order_acquire);
    auto* backing = g_backing.load(std::memory_order_acquire);
    const u64 id = g_content_backing_id.load(std::memory_order_acquire);
    if (!memory || !backing || !id || !length || length > 65536 || address > UINT64_MAX - length) return 0;
    const u64 base = reinterpret_cast<u64>(backing->BackingBasePointer());
    if (!base) return 0;
    u64 first = 0, covered = 0;
    while (covered < length) {
        const u64 a = address + covered;
        const u64 chunk = std::min<u64>(length - covered, 4096 - (a & 4095));
        auto* pointer = memory->GetPointerSilent(a);
        if (!pointer) {
            const u64 physical = nvnh_content_sparse_address(a, chunk);
            if (!physical || physical == a) break;
            pointer = memory->GetPointerSilent(physical);
        }
        const u64 value = reinterpret_cast<u64>(pointer);
        if (!pointer || value < base || (covered && value != first + covered)) break;
        if (!covered) first = value;
        covered += chunk;
    }
    if (!covered || id != g_content_backing_id.load(std::memory_order_acquire)) return 0;
    *out = nvnc_backing{id, first - base, covered};
    return 1;
}
constexpr size_t MaxStitchRuns = 64;
constexpr u64 MaxStitchSize = 256ULL << 20;

void* StitchRuns(Core::Memory::Memory& memory, u64 address, u64 size) {
    Common::HostMemory* const backing = g_backing.load(std::memory_order_acquire);
    if (backing == nullptr || size > MaxStitchSize) {
        return nullptr;
    }
    constexpr u64 Page = 4096;
    const u8* const backing_base = backing->BackingBasePointer();
    std::array<size_t, MaxStitchRuns> offsets{};
    std::array<size_t, MaxStitchRuns> lengths{};
    size_t count = 0;
    for (u64 at = 0; at < size; at += Page) {
        const u8* const pointer = memory.GetPointerSilent(address + at);
        if (pointer == nullptr || backing_base == nullptr || pointer < backing_base) {
            return nullptr;
        }
        const size_t offset = static_cast<size_t>(pointer - backing_base);
        if (count != 0 && offsets[count - 1] + lengths[count - 1] == offset) {
            lengths[count - 1] += Page;
            continue;
        }
        if (count == MaxStitchRuns) {
            return nullptr;
        }
        offsets[count] = offset;
        lengths[count] = Page;
        ++count;
    }
    return backing->MapBackingRuns(offsets.data(), lengths.data(), count);
}
void* ImportAlias(const void* mem, uint64_t size) {
    Core::Memory::Memory* const memory = g_guest_memory.load(std::memory_order_acquire);
    constexpr u64 Page = 4096;
    const u64 address = reinterpret_cast<u64>(mem);
    if (memory == nullptr || size == 0 || ((address | size) & (Page - 1)) != 0) {
        return nullptr;
    }
    u8* const base = memory->GetPointerSilent(address);
    if (base == nullptr) {
        return nullptr;
    }
    for (u64 offset = Page; offset < size; offset += Page) {
        if (memory->GetPointerSilent(address + offset) != base + offset) {
            return StitchRuns(*memory, address, size); // s28
        }
    }
    return base;
}
#endif

#if defined(SNAPRYU_NVN_HOST)
// The host layer's "[dm] ..." lines (dm_log_line, nvnh_rt.c) into SnapRYU's log; [RED] marks its errors
void HostLogLine(const char* line) {
    if (std::strstr(line, "[RED]") != nullptr) {
        LOG_ERROR(Render_Vulkan, "[nvn] {}", line);
    } else {
        LOG_INFO(Render_Vulkan, "[nvn] {}", line);
    }
}

static uint64_t GuestCounterNs() {
#if defined(HAS_NCE) && defined(__aarch64__)
    u64 c;
    asm volatile("mrs %0, cntvct_el0" : "=r"(c));
    const auto f = Common::g_wall_clock.GetGuestCNTFRQFactor();
    const u64 lo = static_cast<u64>(f), hi = static_cast<u64>(f >> 64);
    const u64 ticks = static_cast<u64>((static_cast<unsigned __int128>(c) * lo) >> 64) + c * hi;
    const u64 frq = Common::g_wall_clock.GetGuestCNTFRQ();
    return frq ? static_cast<u64>(static_cast<unsigned __int128>(ticks) * 1'000'000'000ULL / frq) : 0;
#else
    return 0;
#endif
}

static void InstallGuestClock() {
#if defined(HAS_NCE) && defined(__aarch64__)
    const bool on = Common::EnvBool("DM_NVN_GUEST_CLOCK", true) && Common::g_wall_clock.GetGuestCNTFRQ() != 0;
    if (on) {
        nvnh_set_guest_clock(GuestCounterNs);
    }
    LOG_INFO(Core, "guestclk: the NVN host's clock is {} (guest counter {} Hz; DM_NVN_GUEST_CLOCK)",
             on ? "the guest CPU counter (CNTVCT_EL0 at the guest CNTFRQ)" : "QueryPerformanceCounter",
             Common::g_wall_clock.GetGuestCNTFRQ());
#endif
}

void ReportLinkedOnce() {
    static bool reported = false;
    if (reported) {
        return;
    }
    reported = true;
    nvnh_set_log(HostLogLine);
    InstallGuestClock();
    const nvnh_force_t* force{};
    const size_t nforce = nvnh_force_entries(&force);
    LOG_INFO(Core, "NVN host layer linked: {} NVN functions, {} take-overs by symbol (first: {})",
             nvnh_nfunc(), nforce, nforce ? force[0].name : "-");
}

// ---- SNAPRYU_CXX_THROW_TRACE (diagnostic, off by default) ----
// Logs every C++ throw (libunwind on Windows ARM64 raises it as SEH exception 0x20474343, the first argument is the
// _Unwind_Exception) and every unhandled exception: thread, whether the NVN gate is on, type, what() for std::exception
// types, and the stack as module+RVA from the raise point (symbolize with llvm-symbolizer --relative-address).
// "1" logs to SnapRYU's log only. Any other value is also a file path the lines are appended to and flushed at once,
// because the log thread dies with the process when the exception is unhandled.
constexpr DWORD GccThrow = 0x20474343;
constexpr u64 LibcxxabiPrimaryClass = 0x434C4E47432B2B00ULL; // "CLNGC++\0"
// libc++abi, 64-bit: __cxa_exception has 96 bytes of fields before its _Unwind_Exception (SEH: class, cleanup,
// private_[6] = 64 bytes); exceptionType is its third field; the thrown object follows the header
constexpr ptrdiff_t TypeFromUnwind = -96 + 16;
constexpr ptrdiff_t ObjectFromUnwind = 64;
constexpr u32 MaxTraceRecords = 200;

std::mutex g_trace_mutex;
std::FILE* g_trace_file{};
std::atomic<u32> g_trace_records{0};
LPTOP_LEVEL_EXCEPTION_FILTER g_prev_filter{};

// The build has no RTTI (-fno-rtti), so the type is only known by its mangled name. what() is read only for types
// known to derive from std::exception at offset 0 (single inheritance): the standard ones and SnapRYU's own
bool IsStdExceptionAtZero(const char* mangled) {
    static constexpr const char* known[] = {
        "St9exception", "St13runtime_error", "St11logic_error", "St12out_of_range", "St16invalid_argument",
        "St12length_error", "St11range_error", "St14overflow_error", "St15underflow_error", "St12domain_error",
        "St9bad_alloc", "St20bad_array_new_length", "NSt3__112system_errorE", "NSt3__14__fs10filesystem16filesystem_errorE",
        "N6Vulkan2vk9ExceptionE", "N6Shader9ExceptionE", "N6Shader10LogicErrorE", "N6Shader12RuntimeErrorE",
        "N6Shader23NotImplementedExceptionE", "N6Shader15InvalidArgumentE"};
    for (const char* name : known) {
        if (std::strcmp(mangled, name) == 0) {
            return true;
        }
    }
    return false;
}

std::string TraceThreadName() {
    using GetDescription = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const auto get = reinterpret_cast<GetDescription>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "GetThreadDescription")));
    std::string name;
    PWSTR wide{};
    if (get != nullptr && SUCCEEDED(get(GetCurrentThread(), &wide)) && wide != nullptr) {
        for (const wchar_t* p = wide; *p != 0 && name.size() < 64; ++p) {
            name.push_back(*p < 0x80 ? static_cast<char>(*p) : '?');
        }
        LocalFree(wide);
    }
    return name;
}

void TraceStack(const CONTEXT& start, std::string& out) {
    CONTEXT ctx = start;
    for (int i = 0; i < 40 && ctx.Pc != 0; ++i) {
        const DWORD64 pc = ctx.Pc;
        HMODULE module{};
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(pc), &module)) {
            char path[MAX_PATH] = "?";
            GetModuleFileNameA(module, path, sizeof(path));
            const char* const slash = std::strrchr(path, '\\');
            out += fmt::format(" {}+{:#x}", slash != nullptr ? slash + 1 : path, pc - reinterpret_cast<DWORD64>(module));
        } else {
            out += fmt::format(" {:#x}", pc); // guest code or the gate block: no unwind data, the walk ends here
            break;
        }
        DWORD64 image_base{};
        auto* const function = RtlLookupFunctionEntry(pc, &image_base, nullptr);
        if (function == nullptr) {
            break;
        }
        void* handler_data{};
        DWORD64 establisher{};
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, function, &ctx, &handler_data, &establisher, nullptr);
        if (ctx.Pc == pc) {
            break;
        }
    }
}

void TraceRecord(const char* kind, EXCEPTION_POINTERS* ep) {
    const u32 n = g_trace_records.fetch_add(1, std::memory_order_relaxed);
    if (n >= MaxTraceRecords) {
        return;
    }
    const auto& rec = *ep->ExceptionRecord;
    std::string line = fmt::format("C++ throw trace #{} {}: thread {} '{}' gate {}", n, kind, GetCurrentThreadId(),
                                   TraceThreadName(), GateLive() ? "on" : "off");
    if (rec.ExceptionCode == GccThrow && rec.NumberParameters >= 1 && rec.ExceptionInformation[0] != 0) {
        const auto unwind = static_cast<uintptr_t>(rec.ExceptionInformation[0]);
        const u64 cls = *reinterpret_cast<const u64*>(unwind);
        if (cls == LibcxxabiPrimaryClass) {
            const auto* const type = *reinterpret_cast<const std::type_info* const*>(unwind + TypeFromUnwind);
            int status = -1;
            char* const demangled = type != nullptr ? abi::__cxa_demangle(type->name(), nullptr, nullptr, &status) : nullptr;
            line += fmt::format(" type {}", demangled != nullptr ? demangled : (type != nullptr ? type->name() : "?"));
            std::free(demangled);
            if (type != nullptr && IsStdExceptionAtZero(type->name())) {
                const auto* const e = reinterpret_cast<const std::exception*>(unwind + ObjectFromUnwind);
                line += fmt::format(" what \"{}\"", e->what());
            }
        } else {
            line += fmt::format(" exception class {:#x}", cls);
        }
    } else {
        line += fmt::format(" code {:#x} at {:#x}", static_cast<u32>(rec.ExceptionCode),
                            reinterpret_cast<uintptr_t>(rec.ExceptionAddress));
    }
    line += " stack:";
    TraceStack(*ep->ContextRecord, line);
    {
        std::scoped_lock lock{g_trace_mutex};
        if (g_trace_file != nullptr) {
            std::fputs(line.c_str(), g_trace_file);
            std::fputc('\n', g_trace_file);
            std::fflush(g_trace_file);
        }
    }
    LOG_CRITICAL(Core, "{}", line);
}

LONG CALLBACK ThrowTraceHandler(EXCEPTION_POINTERS* ep) {
    if (ep->ExceptionRecord->ExceptionCode == GccThrow) {
        TraceRecord("throw", ep);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

LONG WINAPI ThrowTraceUnhandled(EXCEPTION_POINTERS* ep) {
    TraceRecord("UNHANDLED", ep);
    return g_prev_filter != nullptr ? g_prev_filter(ep) : EXCEPTION_CONTINUE_SEARCH;
}

void InstallThrowTraceOnce() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* const value = std::getenv("SNAPRYU_CXX_THROW_TRACE");
        if (value == nullptr || *value == 0 || std::strcmp(value, "0") == 0) {
            return;
        }
        if (std::strcmp(value, "1") != 0) {
            g_trace_file = std::fopen(value, "a");
        }
        AddVectoredExceptionHandler(0, ThrowTraceHandler);
        g_prev_filter = SetUnhandledExceptionFilter(ThrowTraceUnhandled);
        LOG_INFO(Core, "SNAPRYU_CXX_THROW_TRACE: C++ throws and unhandled exceptions are logged{}",
                 g_trace_file != nullptr ? fmt::format(" and appended to {}", value) : std::string{});
    });
}
#endif
} // Anonymous namespace

#if defined(SNAPRYU_NVN_HOST)
void OutputAttach();   // nvn_output.cpp
void OutputShutdown(); // nvn_output.cpp
namespace {
void NoopNvnLog(const char*) noexcept {}
} // namespace
#endif

bool Available() {
#if defined(SNAPRYU_NVN_HOST)
    return true;
#else
    return false;
#endif
}

#if defined(SNAPRYU_NVN_HOST)
extern "C" void nvnh_set_title(unsigned long long id);   // s31 (host dm/snapryu/nvnh_rt.c)
#endif
bool RanInProcess() {   // u1
#if defined(SNAPRYU_NVN_HOST)
    return Core::NvnBackend::IsLoaded() || nvnh_vk_active() != 0;
#else
    return false;
#endif
}

void OnShutdown() {
    ResetOotProfile();
#if defined(SNAPRYU_NVN_HOST)
    OutputShutdown();
    Core::NvnBackend::SetFpsState(nullptr);
#endif
}

void DrainHostWork() {
#if defined(SNAPRYU_NVN_HOST)
    OutputShutdown();
    Core::NvnBackend::SetFpsState(nullptr);
    GateDrainHostWork();
    g_guest_memory.store(nullptr, std::memory_order_release);
    g_backing.store(nullptr, std::memory_order_release);
    g_content_backing_id.fetch_add(1, std::memory_order_acq_rel);
#endif
}

void PrepareProcessExit() {
#if defined(SNAPRYU_NVN_HOST)
    DrainHostWork();
    GateDetachHostHooks();
    __atomic_store_n(&nvnh_replay_thread_hook, nullptr, __ATOMIC_RELEASE);
    __atomic_store_n(&nvnh_cpu_class_hook, nullptr, __ATOMIC_RELEASE);
    if (Core::NvnBackend::IsLoaded()) {
        nvnh_set_guest_clock(nullptr);
        nvnh_set_log(&NoopNvnLog);
    }
#endif
}

namespace {

constexpr bool TitleRequiresEmulationGpuPath(u64 title_id) {
    // FINAL FANTASY XII: THE ZODIAC AGE (US/EU/KR & JP/Asian): SDK 5.4.0 subsdk0 movie/NvRm
    // sync spins with 0 passes on the NVN host layer, whereas Maxwell Vulkan emulation loads cleanly.
    return title_id == 0x0100EB100AB42000ULL || title_id == 0x0100BC000CB4A000ULL;
}

constexpr bool TitlePrefersNvnGpuPath(u64 title_id) {
    // FINAL FANTASY RESONANCE (WW & KR/Asian): requires the Switch 1 NVN host layer (occ-s3).
    return title_id == 0x0100606026F12000ULL || title_id == 0x0100B8A026F14000ULL;
}

} // namespace

void OnAppLoad(u64 title_id) {
    ResetOotProfile();
    g_wanted.store(false, std::memory_order_release);
#if defined(SNAPRYU_NVN_HOST)
    if (title_id == 0) {
        title_id = Settings::GetCurrentProgramID();
    }
    Core::NvnBackend::SetFpsState(nullptr);
    InstallThrowTraceOnce();
    GateBeginBoot();
    const char* const override_value = std::getenv("SNAPRYU_GPU_PATH");
    const std::string_view path = override_value ? override_value : "";
    if (path == "emulation") {
        LOG_INFO(Core, "GPU path: Emulation (SNAPRYU_GPU_PATH)");
        return;
    }
    if (path != "nvn" && TitleRequiresEmulationGpuPath(title_id)) {
        LOG_INFO(Core, "GPU path: Emulation (title policy {:016X}; SNAPRYU_GPU_PATH=nvn overrides)", title_id);
        return;
    }
    if (path != "nvn" &&
        Settings::values.nce_gpu_path.GetValue() != Settings::NceGpuPath::Nvn &&
        !TitlePrefersNvnGpuPath(title_id)) {
        LOG_INFO(Core, "GPU path: Emulation (nce_gpu_path)");
        return;
    }
    if (!Settings::IsNceEnabled()) {
        LOG_WARNING(Core, "GPU path: Emulation; NVN was asked for but NCE does not run this game");
        return;
    }
    if (Settings::values.renderer_backend.GetValue() != Settings::RendererBackend::Vulkan) {
        LOG_WARNING(Core, "GPU path: Emulation; NVN was asked for but the renderer is not Vulkan");
        return;
    }
    if (!Core::NvnBackend::SelectAndLoad(Settings::CurrentProgramIsSwitch2())) {
        LOG_WARNING(Core, "GPU path: Emulation; modular NVN backend DLL could not be loaded for this platform");
        return;
    }
    ReportLinkedOnce();
    if (nvnh_vk_active()) {
        LOG_WARNING(Core, "GPU path: Emulation; the NVN layer already ran in this process (restart SnapRYU to use NVN again)");
        return;
    }
    if (Settings::CurrentProgramIsSwitch2()) {
        nvnh_policy_set_channel(NVNH_CH_SWITCH2);
        LOG_INFO(Core, "GPU path: NVN host layer (Channel 2: Switch 2 / NVN2, dll={}, mode={})",
                 Core::NvnBackend::ActiveDllName(), nvnh_mode_name(nvnh_mode()));
#if defined(_WIN32)
        struct Nvn2Default { const char* name; const char* value; };
        static constexpr Nvn2Default nvn2_defaults[] = {{"TU_GS_ONCE", "1"}};
        std::string applied, kept;
        for (const Nvn2Default& d : nvn2_defaults) {
            if (const char* const have = std::getenv(d.name); have == nullptr) {
                _putenv_s(d.name, d.value);
                applied += fmt::format("{}{}={}", applied.empty() ? "" : ", ", d.name, d.value);
            } else {
                kept += fmt::format("{}{}={}", kept.empty() ? "" : ", ", d.name, have);
            }
        }
        _putenv_s("SNAPRYU_NVN2_HOST", "1");
        LOG_INFO(Core, "NVN2 defaults (as nvn2_run.bat): set {}; from the environment {} (a value in the environment overrides each)",
                 applied.empty() ? "none" : applied, kept.empty() ? "none" : kept);
#endif
    } else {
        nvnh_policy_set_channel(NVNH_CH_SWITCH1);
#if defined(_WIN32)
        _putenv_s("SNAPRYU_NVN2_HOST", "0");
#endif
        LOG_INFO(Core, "GPU path: NVN host layer (Channel 1: Switch 1 / NVN1, dll={}, mode={})",
                 Core::NvnBackend::ActiveDllName(), nvnh_mode_name(nvnh_mode()));
    }
    g_wanted.store(true, std::memory_order_release);
#endif
}

// s31: the title for the layer's per-title profile defaults (render_cond for TotK)
void SetTitleId(unsigned long long title_id) {
#if defined(SNAPRYU_NVN_HOST)
    if (Core::NvnBackend::IsLoaded()) {
        nvnh_set_title(title_id);
    }
#else
    (void)title_id;
#endif
}

bool Wanted() {
    return g_wanted.load(std::memory_order_acquire);
}

void Refuse(std::string_view why) {
    ResetOotProfile();
#if defined(SNAPRYU_NVN_HOST)
    if (!g_wanted.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    Core::NvnBackend::SetFpsState(nullptr);
    GateSetLive(false);
    LOG_WARNING(Core, "GPU path: Emulation; {}", why);
#else
    (void)why;
#endif
}

void OnModulesPlanned() {
#if defined(SNAPRYU_NVN_HOST)
    if (Wanted() && !GateBootstrapHooked()) {
        Refuse("no module of the game defines nvnBootstrapLoader");
    }
#endif
}

void GateOn() {
#if defined(SNAPRYU_NVN_HOST)
    if (!Wanted()) {
        return;
    }
    const size_t hooks = GateHookCount();
    if (hooks == 0) {
        Refuse("no NVN definition was taken over");
        return;
    }
    GateSetLive(true);
    LOG_INFO(Core, "NVN gate on: {} definitions taken over ({} without an original start to fall back to)", hooks,
             GateHooksWithoutStart());
    OutputAttach(); // step 6: the layer's presents go to the compositor (nvn_output.cpp)
#endif
}

bool OnWatchedWrite(u64 address) {
#if defined(SNAPRYU_NVN_HOST)
    if (!g_wanted.load(std::memory_order_acquire)) {
        return false;
    }
    // nvn_dirty.c registers on_fault with its first pool; it returns 2 when it just unprotected a watched page,
    // 1 when the page belongs to its pools and was already unprotected (with +/-8 B neighbour spans checked), or 0.
    const nvnh_fault_fn on_fault = nvnh_fault_hook();
    const int fault_res = on_fault != nullptr ? on_fault(reinterpret_cast<void*>(address), 1, nullptr) : 0;
    if (fault_res == 0) {
        return false;
    }
    constexpr u64 Page = 4096; // nvnh_posix.c getpagesize: the page nvn_dirty protects
    const u64 page = address & ~(Page - 1);
    if (fault_res == 2) {
        t_repeat = {page, 0, 0};
        return true;
    }
    // fault_res == 1: the page was already unprotected in nvn_dirty (another thread may have just unprotected it).
    // Only if the same thread faults on the same page again within ~2 ms do we release +/-Page neighbours and check VirtualQuery.
    static const s64 window = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f.QuadPart / 500;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    WatchRepeat& r = t_repeat;
    const bool again = r.page == page && now.QuadPart - r.when < window;
    r.when = now.QuadPart;
    if (!again) {
        r.page = page;
        r.count = 0;
        return true;
    }
    ++r.count;
    g_repeat_faults.fetch_add(1, std::memory_order_relaxed);
    if (r.count > g_repeat_worst.load(std::memory_order_relaxed)) {
        g_repeat_worst.store(r.count, std::memory_order_relaxed);
        g_repeat_addr.store(address, std::memory_order_relaxed);
    }
    if (on_fault(reinterpret_cast<void*>(page + Page), 1, nullptr) == 2) {
        g_neighbour_releases.fetch_add(1, std::memory_order_relaxed);
    }
    if (page >= Page && on_fault(reinterpret_cast<void*>(page - 1), 1, nullptr) == 2) {
        g_neighbour_releases.fetch_add(1, std::memory_order_relaxed);
    }
    MEMORY_BASIC_INFORMATION info{};
    constexpr DWORD Writable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if (VirtualQuery(reinterpret_cast<void*>(address), &info, sizeof(info)) != 0 && (info.Protect & Writable) != 0 &&
        (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0) {
        return true;
    }
    g_foreign_faults.fetch_add(1, std::memory_order_relaxed);
    u64 none = 0;
    g_foreign_first.compare_exchange_strong(none, address, std::memory_order_relaxed);
    return false;
#else
    (void)address;
    return false;
#endif
}

WatchStats GetWatchStats() {
    WatchStats s{};
    s.foreign = g_foreign_faults.load(std::memory_order_relaxed);
    s.foreign_first = g_foreign_first.load(std::memory_order_relaxed);
    s.repeats = g_repeat_faults.load(std::memory_order_relaxed);
    s.repeat_worst = g_repeat_worst.load(std::memory_order_relaxed);
    s.repeat_addr = g_repeat_addr.load(std::memory_order_relaxed);
    s.neighbours = g_neighbour_releases.load(std::memory_order_relaxed);
    return s;
}

void BeforeGuestWrite(u64 address, u64 size) {
#if defined(SNAPRYU_NVN_HOST)
    if (size == 0 || !g_wanted.load(std::memory_order_relaxed)) {
        return;
    }
    // nvn_dirty.c registers prep_write with its first pool (nothing to do before that)
    if (const nvnh_prep_fn prep = nvnh_write_prep_hook()) {
        prep(reinterpret_cast<void*>(address), static_cast<size_t>(size));
    }
#else
    (void)address;
    (void)size;
#endif
}

void ObserveGuestWrite(u64 address, u64 size) {
#if defined(SNAPRYU_NVN_HOST)
    if (size && g_wanted.load(std::memory_order_relaxed)) nvnc_cpu(address, size, NVNC_CPU_PRESTORE);
#else
    (void)address; (void)size;
#endif
}

void SetGuestMemory(Core::Memory::Memory& memory) {
#if defined(SNAPRYU_NVN_HOST)
    if (!Wanted()) {
        return;
    }
    g_guest_memory.store(&memory, std::memory_order_release);
    nvnh_set_import_alias(ImportAlias);
    const nvnc_resolver content{NVNC_ABI, sizeof(nvnc_resolver), ContentResolve, ContentEpoch};
    nvnc_set_resolver(&content);
    nvnc_start(Settings::CurrentProgramIsSwitch2());
    if (nvnc_active()) {
        nvnc_stats stats{}; nvnc_get_stats(&stats);
        LOG_INFO(Core, "NVN2 F2 content tracking: OBSERVE; metadata cap {} bytes; unobserved NCE stores remain Unknown; allocation and reconstruction policy unchanged", stats.metadata_bytes);
    }
#else
    (void)memory;
#endif
}

#if defined(SNAPRYU_NVN_HOST)
void StartOotProfile(u64 counter, bool reduced_docked) {
    // NVN2 latches its import range size at first use. Avoid pinning 32 MiB
    // per sparse range on this UMA profile. Respect an explicit user override.
#if defined(_WIN32)
    if (reduced_docked && std::getenv("DM_VK_S48_MB") == nullptr) {
        g_oot_set_range = _putenv_s("DM_VK_S48_MB", "16") == 0;
    }
#endif
    g_oot_counter.store(counter, std::memory_order_release);
    Common::OotLongshot::active.store(true, std::memory_order_release);
    const char* opt = std::getenv("SNAPRYU_OOT_GPU");
    const bool request_gpu = (!opt || std::strcmp(opt, "0") != 0) &&
        Settings::GetCurrentProgramID() == Common::OotLongshot::ProgramId && Wanted();
    const bool gpu = request_gpu && Core::NvnBackend::SetOotGpu(true);
    Common::OotLongshot::gpu_enabled.store(gpu, std::memory_order_release);
    LOG_INFO(Loader, "OoT Longshot R21: GPU extension {}",
             gpu ? "enabled (page lookup, mesh batching, pass ordering)" :
             request_gpu ? "unavailable, retained R2" : "disabled, retained R2");
    LOG_INFO(Loader, "OoT Longshot R21: guest output {}, scale control {}",
             reduced_docked ? "1280x720" : "game default", counter ? "after warmup" : "dynamic");
}

void ReportOotProfile(u64 ticket, u32 width, u32 height) {
    const auto address = g_oot_counter.load(std::memory_order_acquire);
    auto* const memory = g_guest_memory.load(std::memory_order_acquire);
    if (!address || !memory || !Wanted()) return;
    const auto* data = reinterpret_cast<const u32*>(memory->GetPointerSilent(address));
    if (!data) return;
    const auto read = [&](size_t i) { return __atomic_load_n(data + i, __ATOMIC_ACQUIRE); };
    const auto runs = read(0);
    LOG_INFO(Render_Vulkan, "OoT Longshot R21: present {} image {}x{}, dynamic runs {}, "
             "fixed path {}, scale written {:.3f}, game scale {:.3f}, reference {:.1f}",
             ticket, width, height, (std::min)(runs, 30U), runs == 31 && read(1) != 0,
             std::bit_cast<float>(read(1)), std::bit_cast<float>(read(2)), std::bit_cast<float>(read(3)));
}
#endif

void SetRealtimeState(u64 address) {
#if defined(SNAPRYU_NVN_HOST)
    Core::Memory::Memory* const memory = g_guest_memory.load(std::memory_order_acquire);
    u8* const p = Wanted() && memory ? memory->GetPointerSilent(address) : nullptr;
    if (!p) {
        LOG_WARNING(Core, "realtime game step: the state page at {:#x} has no host pointer; the game keeps its own steps", address);
        return;
    }
    Core::NvnBackend::SetFpsState(p);
    LOG_INFO(Core, "realtime game step: the host's frame step state is the guest page at {:#x}", address);
#else
    (void)address;
#endif
}

void SetBackingMemory(Common::HostMemory& backing) {
#if defined(SNAPRYU_NVN_HOST)
    if (!Wanted()) {
        return;
    }
    g_backing.store(&backing, std::memory_order_release);
    g_content_backing_id.fetch_add(1, std::memory_order_acq_rel);
#else
    (void)backing;
#endif
}

void SlowGateCall(Core::ArmInterface& cpu, u32 svc, Core::System& system) {
#if defined(SNAPRYU_NVN_HOST)
    Core::Sv1::StartWatchdog(system);   // sv1: once per run, log only
    GateSlowCall(cpu, svc, system);
#else
    (void)cpu;
    (void)system;
    LOG_CRITICAL(Core, "NVN S call {:#x} in a build without the NVN layer", svc);
#endif
}

void OnFrame() {
#if defined(SNAPRYU_NVN_HOST)
    if (!Wanted() || GateBootstrapCalled()) {
        return;
    }
    Refuse(GateLive() ? "the game drew a frame before calling nvnBootstrapLoader (not an NVN game)"
                      : "SnapRYU's device was never handed over to the NVN layer");
#endif
}

} // namespace Core::NvnLayer
