// SPDX-License-Identifier: GPL-3.0-or-later
#include "nvn_backend_loader.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "nvnh_api.h"
#include "nvnh_memory_guard.h"
#include "nvnh_policy.h"
#include "nvnh_vk.h"

extern "C" {
void (*nvnh_replay_thread_hook)(void){};
int (*nvnh_cpu_class_hook)(int* cpu){};
void (*nvnh_thread_cpu_hook)(char* out, size_t n, double secs){};
}

namespace {

struct BackendDispatchTable {
    // BSS variable pointers inside the loaded DLL
    std::uint8_t** p_dm_fps_state{};
    void (**p_nvnh_replay_thread_hook)(void){};
    int (**p_nvnh_cpu_class_hook)(int*){};
    void (**p_nvnh_thread_cpu_hook)(char*, size_t, double){};

    // Exported functions
    int (*dm_sdk_ounce)(void){};
    void (*nvn_pwait_enter)(int, const char*){};
    void (*nvn_pwait_leave)(int){};
    uint64_t (*nvn_sparse_gen)(void){};
    int (*nvnc_active)(void){};
    void (*nvnc_cpu)(uint64_t, uint64_t, unsigned){};
    void (*nvnc_get_stats)(nvnc_stats*){};
    int (*nvnc_set_resolver)(const nvnc_resolver*){};
    void (*nvnc_start)(int){};
    void* (*nvnh_bootstrap_loader)(const char*){};
    uint64_t (*nvnh_content_sparse_address)(uint64_t, uint64_t){};
    int (*nvnh_content_sparse_busy)(void){};
    int (*nvnh_counting)(void){};
    int (*nvnh_crash_sym)(uint64_t, char*, size_t){};
    nvnh_fault_fn (*nvnh_fault_hook)(void){};
    size_t (*nvnh_force_entries)(const nvnh_force_t**){};
    void (*nvnh_guard_check)(void){};
    int (*nvnh_guard_enabled)(void){};
    void (*nvnh_guard_notify)(void){};
    void (*nvnh_hang_dump)(const char*){};
    int (*nvnh_memory_attach)(const nvnh_memory_api*){};
    void (*nvnh_memory_detach)(void){};
    void (*nvnh_memory_detach_context)(const void*){};
    void (*nvnh_memory_latch)(int, int, const char*, uint64_t){};
    int (*nvnh_memory_stopped)(void){};
    nvnh_mode_t (*nvnh_mode)(void){};
    const char* (*nvnh_mode_name)(nvnh_mode_t){};
    const char* (*nvnh_name)(unsigned){};
    unsigned (*nvnh_nfunc)(void){};
    void (*nvnh_policy_set_channel)(nvnh_channel_t){};
    void (*nvnh_present_done)(uint64_t){};
    void (*nvnh_res_info)(unsigned[3]){};
    void (*nvnh_set_core_state)(int (*)(int*)){};
    void (*nvnh_set_defer_call)(nvnh_defer_fn){};
    void (*nvnh_set_defer_pending)(int (*)(void)){};
    void (*nvnh_set_eden_async)(int){};
    void (*nvnh_set_gates)(void* const*){};
    void (*nvnh_set_guest_clock)(uint64_t (*)(void)){};
    void (*nvnh_set_import_alias)(nvnh_alias_fn){};
    void (*nvnh_set_ksleep)(int (*)(uint64_t)){};
    void (*nvnh_set_log)(void (*)(const char*)){};
    void (*nvnh_set_native_image)(nvnh_native_image_fn){};
    void (*nvnh_set_nvn2)(int, const int*, const unsigned char*, unsigned){};
    void (*nvnh_set_output)(void (*)(const nvnh_frame*)){};
    void (*nvnh_set_sdk_major)(int){};
    void (*nvnh_set_title)(unsigned long long){};
    void* (*nvnh_slot)(unsigned){};
    void (*nvnh_tex_mark)(void){};
    void (*nvnh_vic_output_written)(void){};
    void (*nvnh_video_written)(uint64_t, uint64_t, uint64_t, uint32_t){};
    int (*nvnh_vk_active)(void){};
    int (*nvnh_vk_archive_finish_shutdown)(int){};
    void (*nvnh_vk_archive_shutdown)(void){};
    int (*nvnh_vk_selftest)(void){};
    int (*nvnh_vk_use_device)(const nvnh_vk_device*){};
    nvnh_prep_fn (*nvnh_write_prep_hook)(void){};
    int (*nvnh_xcx_legacy_sectors)(void){};
    void (*vk_crumbs_report)(void){};
};

std::mutex g_load_mutex;
std::atomic<Core::NvnBackend::BackendKind> g_active_kind{Core::NvnBackend::BackendKind::None};
std::atomic<std::uintptr_t> g_module_base{0};
std::atomic<std::size_t> g_module_size{0};
BackendDispatchTable g_api{};
#ifdef _WIN32
HMODULE g_module{};
#endif

void DllReplayThreadForwarder() {
    if (auto* fn = __atomic_load_n(&nvnh_replay_thread_hook, __ATOMIC_ACQUIRE)) {
        fn();
    }
}

int DllCpuClassForwarder(int* cpu) {
    auto* fn = __atomic_load_n(&nvnh_cpu_class_hook, __ATOMIC_ACQUIRE);
    return fn ? fn(cpu) : -1;
}

void DllThreadCpuForwarder(char* out, size_t n, double secs) {
    if (auto* fn = __atomic_load_n(&nvnh_thread_cpu_hook, __ATOMIC_ACQUIRE)) {
        fn(out, n, secs);
        return;
    }
    if (out && n > 0) {
        if (n > 1) {
            out[0] = '-';
            out[1] = '\0';
        } else {
            out[0] = '\0';
        }
    }
}

#ifdef _WIN32
std::filesystem::path ExeDir() {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0) {
            return {};
        }
        if (len < buf.size()) {
            buf.resize(len);
            return std::filesystem::path(buf).parent_path();
        }
        if (buf.size() >= 32768) {
            return {};
        }
        buf.resize(buf.size() * 2);
    }
}

template <typename PtrT>
bool BindSymbol(HMODULE mod, const char* name, PtrT& dst, bool required = true) {
    FARPROC proc = GetProcAddress(mod, name);
    if (!proc) {
        if (required) {
            LOG_CRITICAL(Core, "NvnBackend: missing required symbol '{}' in backend DLL", name);
        }
        dst = nullptr;
        return !required;
    }
    dst = reinterpret_cast<PtrT>(reinterpret_cast<void*>(proc));
    return true;
}

bool PageAllowsAccess(const MEMORY_BASIC_INFORMATION& mi, ULONG_PTR acc) noexcept {
    if (mi.State != MEM_COMMIT || (mi.Protect & PAGE_GUARD) != 0) {
        return false;
    }
    const DWORD p = mi.Protect & 0xff;
    if (acc == 1) {
        return p == PAGE_READWRITE || p == PAGE_WRITECOPY || p == PAGE_EXECUTE_READWRITE ||
               p == PAGE_EXECUTE_WRITECOPY;
    }
    if (acc == 8) {
        return p == PAGE_EXECUTE || p == PAGE_EXECUTE_READ || p == PAGE_EXECUTE_READWRITE ||
               p == PAGE_EXECUTE_WRITECOPY;
    }
    return p != 0 && p != PAGE_NOACCESS;
}

struct RetryState {
    std::uintptr_t last_pc{};
    std::uintptr_t last_va{};
    int reps{};
};
thread_local RetryState t_sw2_retry{};

LONG WINAPI Sw2DllTransientFaultHandler(EXCEPTION_POINTERS* ep) noexcept {
    const EXCEPTION_RECORD* er = ep ? ep->ExceptionRecord : nullptr;
    if (!er || er->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || er->NumberParameters < 2) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const auto base = g_module_base.load(std::memory_order_acquire);
    const auto size = g_module_size.load(std::memory_order_acquire);
    const auto pc = reinterpret_cast<std::uintptr_t>(er->ExceptionAddress);
    if (!base || pc < base || pc - base >= size) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const ULONG_PTR acc = er->ExceptionInformation[0];
    const auto va = static_cast<std::uintptr_t>(er->ExceptionInformation[1]);
    if (pc == t_sw2_retry.last_pc && va == t_sw2_retry.last_va) {
        if (++t_sw2_retry.reps > 8) {
            t_sw2_retry.reps = 0;
            return EXCEPTION_CONTINUE_SEARCH;
        }
    } else {
        t_sw2_retry.last_pc = pc;
        t_sw2_retry.last_va = va;
        t_sw2_retry.reps = 1;
    }
    MEMORY_BASIC_INFORMATION mi{};
    for (int ms = 0; ms <= 200; ++ms) {
        if (VirtualQuery(reinterpret_cast<LPCVOID>(va), &mi, sizeof(mi)) != 0 &&
            PageAllowsAccess(mi, acc)) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if (ms != 0) {
            Sleep(1);
        } else {
            SwitchToThread();
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

DWORD WINAPI InstallSw2DllFaultHandlerLate(LPVOID) noexcept {
    Sleep(20000);
    AddVectoredExceptionHandler(0, Sw2DllTransientFaultHandler);
    return 0;
}

void MaybeInstallSw2DllFaultHandler() noexcept {
    const char* catch_env = std::getenv("DM_CRASH_CATCH");
    if (!catch_env || !*catch_env || std::atoi(catch_env) == 0) {
        return;
    }
    const char* retry_env = std::getenv("DM_CRASH_RETRY");
    if (!retry_env || !*retry_env || std::atoi(retry_env) == 0) {
        return;
    }
    static std::atomic_flag installed = ATOMIC_FLAG_INIT;
    if (!installed.test_and_set(std::memory_order_acq_rel)) {
        if (HANDLE th = CreateThread(nullptr, 0, InstallSw2DllFaultHandlerLate, nullptr, 0, nullptr)) {
            CloseHandle(th);
        }
    }
}
#endif

} // namespace

namespace Core::NvnBackend {

bool SelectAndLoad(bool is_switch2) {
    std::scoped_lock lock{g_load_mutex};
    const BackendKind desired = is_switch2 ? BackendKind::Switch2 : BackendKind::Switch1;
    const BackendKind current = g_active_kind.load(std::memory_order_acquire);
    if (current != BackendKind::None) {
        if (current != desired) {
            LOG_WARNING(Core, "NvnBackend: process already loaded {}; restart required for {}",
                        ActiveDllName(), is_switch2 ? "snapryu_nvn_sw2.dll" : "snapryu_nvn_sw1.dll");
            return false;
        }
        return true;
    }

#ifdef _WIN32
    const HMODULE self_exe = GetModuleHandleW(nullptr);
    const HMODULE named_exe = GetModuleHandleW(L"SnapRYU.exe");
    if (self_exe == nullptr || named_exe != self_exe) {
        LOG_CRITICAL(Core,
                     "NvnBackend: executable must run under its canonical name 'SnapRYU.exe' so "
                     "modular backend DLL callback imports resolve to this process");
        return false;
    }

    const auto exe_dir = ExeDir();
    if (exe_dir.empty()) {
        LOG_CRITICAL(Core, "NvnBackend: could not resolve executable directory (Win32 error {})",
                     GetLastError());
        return false;
    }

    const wchar_t* dll_name = is_switch2 ? L"snapryu_nvn_sw2.dll" : L"snapryu_nvn_sw1.dll";
    const auto full_path = exe_dir / dll_name;
    HMODULE mod = LoadLibraryExW(full_path.c_str(), nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!mod) {
        LOG_CRITICAL(Core, "NvnBackend: failed to load '{}' (Win32 error {})",
                     Common::FS::PathToUTF8String(full_path), GetLastError());
        return false;
    }

    BackendDispatchTable t{};
    bool ok = true;
    ok &= BindSymbol(mod, "dm_fps_state", t.p_dm_fps_state);
    ok &= BindSymbol(mod, "nvnh_replay_thread_hook", t.p_nvnh_replay_thread_hook);
    ok &= BindSymbol(mod, "nvnh_cpu_class_hook", t.p_nvnh_cpu_class_hook);
    ok &= BindSymbol(mod, "nvnh_thread_cpu_hook", t.p_nvnh_thread_cpu_hook);

    ok &= BindSymbol(mod, "dm_sdk_ounce", t.dm_sdk_ounce);
    ok &= BindSymbol(mod, "nvn_pwait_enter", t.nvn_pwait_enter);
    ok &= BindSymbol(mod, "nvn_pwait_leave", t.nvn_pwait_leave);
    ok &= BindSymbol(mod, "nvn_sparse_gen", t.nvn_sparse_gen);
    ok &= BindSymbol(mod, "nvnc_active", t.nvnc_active);
    ok &= BindSymbol(mod, "nvnc_cpu", t.nvnc_cpu);
    ok &= BindSymbol(mod, "nvnc_get_stats", t.nvnc_get_stats);
    ok &= BindSymbol(mod, "nvnc_set_resolver", t.nvnc_set_resolver);
    ok &= BindSymbol(mod, "nvnc_start", t.nvnc_start);
    ok &= BindSymbol(mod, "nvnh_bootstrap_loader", t.nvnh_bootstrap_loader);
    ok &= BindSymbol(mod, "nvnh_content_sparse_address", t.nvnh_content_sparse_address);
    ok &= BindSymbol(mod, "nvnh_content_sparse_busy", t.nvnh_content_sparse_busy);
    ok &= BindSymbol(mod, "nvnh_counting", t.nvnh_counting);
    ok &= BindSymbol(mod, "nvnh_crash_sym", t.nvnh_crash_sym);
    ok &= BindSymbol(mod, "nvnh_fault_hook", t.nvnh_fault_hook);
    ok &= BindSymbol(mod, "nvnh_force_entries", t.nvnh_force_entries);
    ok &= BindSymbol(mod, "nvnh_guard_check", t.nvnh_guard_check);
    ok &= BindSymbol(mod, "nvnh_guard_enabled", t.nvnh_guard_enabled);
    ok &= BindSymbol(mod, "nvnh_guard_notify", t.nvnh_guard_notify);
    ok &= BindSymbol(mod, "nvnh_hang_dump", t.nvnh_hang_dump);
    ok &= BindSymbol(mod, "nvnh_memory_attach", t.nvnh_memory_attach);
    ok &= BindSymbol(mod, "nvnh_memory_detach", t.nvnh_memory_detach);
    ok &= BindSymbol(mod, "nvnh_memory_detach_context", t.nvnh_memory_detach_context);
    ok &= BindSymbol(mod, "nvnh_memory_latch", t.nvnh_memory_latch);
    ok &= BindSymbol(mod, "nvnh_memory_stopped", t.nvnh_memory_stopped);
    ok &= BindSymbol(mod, "nvnh_mode", t.nvnh_mode);
    ok &= BindSymbol(mod, "nvnh_mode_name", t.nvnh_mode_name);
    ok &= BindSymbol(mod, "nvnh_name", t.nvnh_name);
    ok &= BindSymbol(mod, "nvnh_nfunc", t.nvnh_nfunc);
    ok &= BindSymbol(mod, "nvnh_policy_set_channel", t.nvnh_policy_set_channel);
    ok &= BindSymbol(mod, "nvnh_present_done", t.nvnh_present_done);
    ok &= BindSymbol(mod, "nvnh_res_info", t.nvnh_res_info);
    ok &= BindSymbol(mod, "nvnh_set_core_state", t.nvnh_set_core_state);
    ok &= BindSymbol(mod, "nvnh_set_defer_call", t.nvnh_set_defer_call);
    ok &= BindSymbol(mod, "nvnh_set_defer_pending", t.nvnh_set_defer_pending, false);
    ok &= BindSymbol(mod, "nvnh_set_eden_async", t.nvnh_set_eden_async);
    ok &= BindSymbol(mod, "nvnh_set_gates", t.nvnh_set_gates);
    ok &= BindSymbol(mod, "nvnh_set_guest_clock", t.nvnh_set_guest_clock);
    ok &= BindSymbol(mod, "nvnh_set_import_alias", t.nvnh_set_import_alias);
    ok &= BindSymbol(mod, "nvnh_set_ksleep", t.nvnh_set_ksleep);
    ok &= BindSymbol(mod, "nvnh_set_log", t.nvnh_set_log);
    ok &= BindSymbol(mod, "nvnh_set_native_image", t.nvnh_set_native_image);
    ok &= BindSymbol(mod, "nvnh_set_nvn2", t.nvnh_set_nvn2);
    ok &= BindSymbol(mod, "nvnh_set_output", t.nvnh_set_output);
    ok &= BindSymbol(mod, "nvnh_set_sdk_major", t.nvnh_set_sdk_major);
    ok &= BindSymbol(mod, "nvnh_set_title", t.nvnh_set_title);
    ok &= BindSymbol(mod, "nvnh_slot", t.nvnh_slot);
    ok &= BindSymbol(mod, "nvnh_tex_mark", t.nvnh_tex_mark);
    ok &= BindSymbol(mod, "nvnh_vic_output_written", t.nvnh_vic_output_written);
    ok &= BindSymbol(mod, "nvnh_video_written", t.nvnh_video_written);
    ok &= BindSymbol(mod, "nvnh_vk_active", t.nvnh_vk_active);
    ok &= BindSymbol(mod, "nvnh_vk_archive_finish_shutdown", t.nvnh_vk_archive_finish_shutdown);
    ok &= BindSymbol(mod, "nvnh_vk_archive_shutdown", t.nvnh_vk_archive_shutdown);
    ok &= BindSymbol(mod, "nvnh_vk_selftest", t.nvnh_vk_selftest);
    ok &= BindSymbol(mod, "nvnh_vk_use_device", t.nvnh_vk_use_device);
    ok &= BindSymbol(mod, "nvnh_write_prep_hook", t.nvnh_write_prep_hook);
    ok &= BindSymbol(mod, "nvnh_xcx_legacy_sectors", t.nvnh_xcx_legacy_sectors);
    ok &= BindSymbol(mod, "vk_crumbs_report", t.vk_crumbs_report);

    if (!ok) {
        FreeLibrary(mod);
        return false;
    }

    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(mod);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
        reinterpret_cast<const char*>(mod) + dos->e_lfanew);
    g_module = mod;
    g_api = t;
    __atomic_store_n(g_api.p_nvnh_replay_thread_hook, &DllReplayThreadForwarder, __ATOMIC_RELEASE);
    __atomic_store_n(g_api.p_nvnh_cpu_class_hook, &DllCpuClassForwarder, __ATOMIC_RELEASE);
    __atomic_store_n(g_api.p_nvnh_thread_cpu_hook, &DllThreadCpuForwarder, __ATOMIC_RELEASE);
    g_module_base.store(reinterpret_cast<std::uintptr_t>(mod), std::memory_order_release);
    g_module_size.store(static_cast<std::size_t>(nt->OptionalHeader.SizeOfImage),
                        std::memory_order_release);
    g_active_kind.store(desired, std::memory_order_release);

    if (desired == BackendKind::Switch2) {
        MaybeInstallSw2DllFaultHandler();
    }

    LOG_INFO(Core, "NvnBackend: bound modular backend '{}' (base={:#x}, size={:#x})",
             ActiveDllName(), g_module_base.load(std::memory_order_relaxed),
             g_module_size.load(std::memory_order_relaxed));
    return true;
#else
    return false;
#endif
}

bool IsLoaded() noexcept {
    return g_active_kind.load(std::memory_order_acquire) != BackendKind::None;
}

BackendKind ActiveBackend() noexcept {
    return g_active_kind.load(std::memory_order_acquire);
}

std::string_view ActiveDllName() noexcept {
    switch (ActiveBackend()) {
    case BackendKind::Switch1:
        return "snapryu_nvn_sw1.dll";
    case BackendKind::Switch2:
        return "snapryu_nvn_sw2.dll";
    default:
        return "none";
    }
}

bool GetLoadedModuleSpan(std::uintptr_t& base, std::size_t& size) noexcept {
    if (!IsLoaded()) {
        base = 0;
        size = 0;
        return false;
    }
    base = g_module_base.load(std::memory_order_acquire);
    size = g_module_size.load(std::memory_order_acquire);
    return base != 0 && size != 0;
}

bool SetOotGpu(bool enable) noexcept {
    if (ActiveBackend() != BackendKind::Switch2 || !g_module) {
        return false;
    }
    int (*set_profile)(int) = nullptr;
    return BindSymbol(g_module, "vk_oot_gpu_v1", set_profile, false) &&
           set_profile && set_profile(enable ? 1 : 0) == 1;
}

void SetFpsState(std::uint8_t* ptr) noexcept {
    if (IsLoaded() && g_api.p_dm_fps_state != nullptr) {
        __atomic_store_n(g_api.p_dm_fps_state, ptr, __ATOMIC_RELEASE);
    }
}

} // namespace Core::NvnBackend

extern "C" {

int dm_sdk_ounce(void) {
    return Core::NvnBackend::IsLoaded() && g_api.dm_sdk_ounce ? g_api.dm_sdk_ounce() : 0;
}
void nvn_pwait_enter(int slot, const char* what) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvn_pwait_enter) {
        g_api.nvn_pwait_enter(slot, what);
    }
}
void nvn_pwait_leave(int slot) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvn_pwait_leave) {
        g_api.nvn_pwait_leave(slot);
    }
}
uint64_t nvn_sparse_gen(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvn_sparse_gen ? g_api.nvn_sparse_gen() : 0;
}
int nvnc_active(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnc_active ? g_api.nvnc_active() : 0;
}
void nvnc_cpu(uint64_t a, uint64_t l, unsigned o) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnc_cpu) {
        g_api.nvnc_cpu(a, l, o);
    }
}
void nvnc_get_stats(nvnc_stats* out) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnc_get_stats) {
        g_api.nvnc_get_stats(out);
    }
}
int nvnc_set_resolver(const nvnc_resolver* r) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnc_set_resolver ? g_api.nvnc_set_resolver(r) : -1;
}
void nvnc_start(int n) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnc_start) {
        g_api.nvnc_start(n);
    }
}
void* nvnh_bootstrap_loader(const char* name) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_bootstrap_loader
               ? g_api.nvnh_bootstrap_loader(name)
               : nullptr;
}
uint64_t nvnh_content_sparse_address(uint64_t a, uint64_t l) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_content_sparse_address
               ? g_api.nvnh_content_sparse_address(a, l)
               : a;
}
int nvnh_content_sparse_busy(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_content_sparse_busy
               ? g_api.nvnh_content_sparse_busy()
               : 0;
}
int nvnh_counting(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_counting ? g_api.nvnh_counting() : 0;
}
int nvnh_crash_sym(uint64_t a, char* s, size_t n) {
    if (!Core::NvnBackend::IsLoaded() || !g_api.nvnh_crash_sym) {
        if (s && n > 0) {
            s[0] = '\0';
        }
        return 0;
    }
    return g_api.nvnh_crash_sym(a, s, n);
}
nvnh_fault_fn nvnh_fault_hook(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_fault_hook ? g_api.nvnh_fault_hook()
                                                                 : nullptr;
}
size_t nvnh_force_entries(const nvnh_force_t** out) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_force_entries ? g_api.nvnh_force_entries(out)
                                                                    : 0;
}
void nvnh_guard_check(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_guard_check) {
        g_api.nvnh_guard_check();
    }
}
int nvnh_guard_enabled(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_guard_enabled ? g_api.nvnh_guard_enabled() : 0;
}
void nvnh_guard_notify(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_guard_notify) {
        g_api.nvnh_guard_notify();
    }
}
void nvnh_hang_dump(const char* why) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_hang_dump) {
        g_api.nvnh_hang_dump(why);
    }
}
int nvnh_memory_attach(const nvnh_memory_api* api) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_memory_attach ? g_api.nvnh_memory_attach(api)
                                                                    : -1;
}
void nvnh_memory_detach(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_memory_detach) {
        g_api.nvnh_memory_detach();
    }
}
void nvnh_memory_detach_context(const void* ctx) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_memory_detach_context) {
        g_api.nvnh_memory_detach_context(ctx);
    }
}
void nvnh_memory_latch(int r, int res, const char* site, uint64_t b) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_memory_latch) {
        g_api.nvnh_memory_latch(r, res, site, b);
    }
}
int nvnh_memory_stopped(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_memory_stopped ? g_api.nvnh_memory_stopped()
                                                                     : 0;
}
nvnh_mode_t nvnh_mode(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_mode ? g_api.nvnh_mode() : NVNH_MODE_DEFAULT;
}
const char* nvnh_mode_name(nvnh_mode_t m) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_mode_name ? g_api.nvnh_mode_name(m)
                                                                : "default";
}
const char* nvnh_name(unsigned i) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_name ? g_api.nvnh_name(i) : nullptr;
}
unsigned nvnh_nfunc(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_nfunc ? g_api.nvnh_nfunc() : 0;
}
void nvnh_policy_set_channel(nvnh_channel_t ch) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_policy_set_channel) {
        g_api.nvnh_policy_set_channel(ch);
    }
}
void nvnh_present_done(uint64_t n) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_present_done) {
        g_api.nvnh_present_done(n);
    }
}
void nvnh_res_info(unsigned out[3]) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_res_info) {
        g_api.nvnh_res_info(out);
    }
}
void nvnh_set_core_state(int (*fn)(int*)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_core_state) {
        g_api.nvnh_set_core_state(fn);
    }
}
void nvnh_set_defer_call(nvnh_defer_fn fn) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_defer_call) {
        g_api.nvnh_set_defer_call(fn);
    }
}
void nvnh_set_defer_pending(int (*fn)(void)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_defer_pending) {
        g_api.nvnh_set_defer_pending(fn);
    }
}
void nvnh_set_eden_async(int on) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_eden_async) {
        g_api.nvnh_set_eden_async(on);
    }
}
void nvnh_set_gates(void* const* gates) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_gates) {
        g_api.nvnh_set_gates(gates);
    }
}
void nvnh_set_guest_clock(uint64_t (*fn)(void)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_guest_clock) {
        g_api.nvnh_set_guest_clock(fn);
    }
}
void nvnh_set_import_alias(nvnh_alias_fn fn) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_import_alias) {
        g_api.nvnh_set_import_alias(fn);
    }
}
void nvnh_set_ksleep(int (*fn)(uint64_t)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_ksleep) {
        g_api.nvnh_set_ksleep(fn);
    }
}
void nvnh_set_log(void (*fn)(const char*)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_log) {
        g_api.nvnh_set_log(fn);
    }
}
void nvnh_set_native_image(nvnh_native_image_fn fn) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_native_image) {
        g_api.nvnh_set_native_image(fn);
    }
}
void nvnh_set_nvn2(int o, const int* v, const unsigned char* k, unsigned c) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_nvn2) {
        g_api.nvnh_set_nvn2(o, v, k, c);
    }
}
void nvnh_set_output(void (*fn)(const nvnh_frame*)) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_output) {
        g_api.nvnh_set_output(fn);
    }
}
void nvnh_set_sdk_major(int m) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_sdk_major) {
        g_api.nvnh_set_sdk_major(m);
    }
}
void nvnh_set_title(unsigned long long id) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_set_title) {
        g_api.nvnh_set_title(id);
    }
}
void* nvnh_slot(unsigned i) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_slot ? g_api.nvnh_slot(i) : nullptr;
}
void nvnh_tex_mark(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_tex_mark) {
        g_api.nvnh_tex_mark();
    }
}
void nvnh_vic_output_written(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_vic_output_written) {
        g_api.nvnh_vic_output_written();
    }
}
void nvnh_video_written(uint64_t a, uint64_t l, uint64_t pts, uint32_t id) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_video_written) {
        g_api.nvnh_video_written(a, l, pts, id);
    }
}
int nvnh_vk_active(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_vk_active ? g_api.nvnh_vk_active() : 0;
}
int nvnh_vk_archive_finish_shutdown(int idle) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_vk_archive_finish_shutdown
               ? g_api.nvnh_vk_archive_finish_shutdown(idle)
               : 1;
}
void nvnh_vk_archive_shutdown(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.nvnh_vk_archive_shutdown) {
        g_api.nvnh_vk_archive_shutdown();
    }
}
int nvnh_vk_selftest(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_vk_selftest ? g_api.nvnh_vk_selftest() : -1;
}
int nvnh_vk_use_device(const nvnh_vk_device* d) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_vk_use_device ? g_api.nvnh_vk_use_device(d)
                                                                    : -1;
}
nvnh_prep_fn nvnh_write_prep_hook(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_write_prep_hook ? g_api.nvnh_write_prep_hook()
                                                                      : nullptr;
}
int nvnh_xcx_legacy_sectors(void) {
    return Core::NvnBackend::IsLoaded() && g_api.nvnh_xcx_legacy_sectors
               ? g_api.nvnh_xcx_legacy_sectors()
               : 0;
}
void vk_crumbs_report(void) {
    if (Core::NvnBackend::IsLoaded() && g_api.vk_crumbs_report) {
        g_api.vk_crumbs_report();
    }
}

} // extern "C"
