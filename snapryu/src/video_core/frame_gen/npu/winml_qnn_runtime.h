// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Shared Windows 11 ARM64 Qualcomm Hexagon NPU (ORT + QNN HTP) process runtime.
// Supports both:
//   1. Zero-setup system Windows App Runtime 2.x + Windows ML Qualcomm QNN EP 2.x
//      (discovered via Win32 AppModel / WindowsApps and bound via ORT API v22 plugin EP).
//   2. Optional explicit user-supplied `npu/runtime/` directory (legacy ORT QNN DLL bundle).
//
// Includes ORT thread-pool spin suppression (keeping Oryon cores & TDP free for the game)
// and 5-tier progressive QNN HTP option fallback across Snapdragon X SKUs/drivers.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmacro-redefined"
#pragma clang diagnostic ignored "-Wshadow-uncaptured-local"
#endif
#include <onnxruntime_cxx_api.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

namespace Vulkan::NpuShared {

inline std::string SelectPcHtpPerfMode() {
    if (const char* env = std::getenv("SNAPRYU_FSR4_PERF"); env && *env) {
        const std::string_view v{env};
        if (v == "burst" || v == "sustained_high_performance" || v == "high_performance" ||
            v == "balanced") {
            return std::string{v};
        }
        if (v == "turbo") {
            return "burst";
        }
    }
    switch (Settings::values.fsr4_npu_perf.GetValue()) {
    case Settings::Fsr4NpuPerf::HighPerformance:
        return "high_performance";
    case Settings::Fsr4NpuPerf::Balanced:
        return "balanced";
    case Settings::Fsr4NpuPerf::SustainedHighPerformance:
        return "sustained_high_performance";
    case Settings::Fsr4NpuPerf::Burst:
    default:
        return "burst";
    }
}

#ifdef _WIN32

namespace fs = std::filesystem;

inline std::string PathToUtf8(const fs::path& p) noexcept {
    try {
        const auto u8 = p.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    } catch (...) {
        return "<path>";
    }
}

inline fs::path ExecutableDir() {
    std::array<wchar_t, 32768> buf{};
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) {
        return {};
    }
    return fs::path{std::wstring{buf.data(), n}}.parent_path();
}

enum class RuntimeBackend : u32 {
    None = 0,
    ManualDir = 1,   // User-supplied npu/runtime/ with classic AppendExecutionProvider("QNN")
    WinMlSystem = 2, // System WindowsAppRuntime 2.x + WinML QNN EP plugin (ORT API v22)
};

struct QnnPackageMatch {
    fs::path install_path;
    std::array<uint16_t, 4> version{0, 0, 0, 0};
    std::string version_string;
};

namespace detail {

inline std::string FormatVersion(const std::array<uint16_t, 4>& v) {
    return std::to_string(v[0]) + "." + std::to_string(v[1]) + "." + std::to_string(v[2]) + "." +
           std::to_string(v[3]);
}

inline bool ParseVersionFromDirName(const std::wstring& dir_name,
                                    std::array<uint16_t, 4>& out_ver) {
    // Pattern: <Name>_<major>.<minor>.<build>.<rev>_arm64__<pubid>
    const auto first_us = dir_name.find(L'_');
    if (first_us == std::wstring::npos) {
        return false;
    }
    const auto second_us = dir_name.find(L'_', first_us + 1);
    if (second_us == std::wstring::npos) {
        return false;
    }
    const std::wstring ver_str = dir_name.substr(first_us + 1, second_us - first_us - 1);
    std::array<uint16_t, 4> parts{0, 0, 0, 0};
    size_t start = 0;
    for (int i = 0; i < 4; ++i) {
        const auto dot = ver_str.find(L'.', start);
        const std::wstring token =
            (dot == std::wstring::npos) ? ver_str.substr(start) : ver_str.substr(start, dot - start);
        if (token.empty()) {
            return false;
        }
        try {
            parts[static_cast<size_t>(i)] = static_cast<uint16_t>(std::stoul(token));
        } catch (...) {
            return false;
        }
        if (dot == std::wstring::npos) {
            if (i < 3) {
                return false;
            }
        } else {
            start = dot + 1;
        }
    }
    out_ver = parts;
    return true;
}

inline bool IsArm64PackageName(const std::wstring& name) {
    return name.find(L"_arm64_") != std::wstring::npos ||
           name.find(L"_ARM64_") != std::wstring::npos;
}

inline std::vector<QnnPackageMatch> FindArm64PackagesByFamily(const wchar_t* family_name,
                                                              const wchar_t* required_rel_file) {
    std::vector<QnnPackageMatch> matches;

    using GetPackagesByFamilyFn =
        LONG(WINAPI*)(PCWSTR, UINT32*, PWSTR*, UINT32*, WCHAR*);
    using GetPackagePathByFullNameFn = LONG(WINAPI*)(PCWSTR, UINT32*, PWSTR);

    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    const auto fn_get_pkgs = k32 ? reinterpret_cast<GetPackagesByFamilyFn>(
                                       GetProcAddress(k32, "GetPackagesByPackageFamily"))
                                 : nullptr;
    const auto fn_get_path = k32 ? reinterpret_cast<GetPackagePathByFullNameFn>(
                                       GetProcAddress(k32, "GetPackagePathByFullName"))
                                 : nullptr;

    if (fn_get_pkgs && fn_get_path) {
        UINT32 count = 0;
        UINT32 buffer_len = 0;
        LONG rc = fn_get_pkgs(family_name, &count, nullptr, &buffer_len, nullptr);
        if (rc == ERROR_INSUFFICIENT_BUFFER && count > 0 && buffer_len > 0) {
            std::vector<PWSTR> full_names(count);
            std::vector<wchar_t> buffer(buffer_len);
            rc = fn_get_pkgs(family_name, &count, full_names.data(), &buffer_len, buffer.data());
            if (rc == ERROR_SUCCESS) {
                for (UINT32 i = 0; i < count; ++i) {
                    if (!full_names[i]) {
                        continue;
                    }
                    const std::wstring fn{full_names[i]};
                    if (!IsArm64PackageName(fn)) {
                        continue;
                    }
                    UINT32 path_len = 0;
                    LONG prc = fn_get_path(full_names[i], &path_len, nullptr);
                    if (prc != ERROR_INSUFFICIENT_BUFFER || path_len == 0) {
                        continue;
                    }
                    std::wstring path_buf(path_len, L'\0');
                    prc = fn_get_path(full_names[i], &path_len, path_buf.data());
                    if (prc != ERROR_SUCCESS) {
                        continue;
                    }
                    while (!path_buf.empty() && path_buf.back() == L'\0') {
                        path_buf.pop_back();
                    }
                    fs::path pkg_dir{path_buf};
                    std::error_code ec;
                    if (!fs::is_regular_file(pkg_dir / required_rel_file, ec)) {
                        continue;
                    }
                    QnnPackageMatch m;
                    m.install_path = std::move(pkg_dir);
                    if (ParseVersionFromDirName(fn, m.version)) {
                        m.version_string = FormatVersion(m.version);
                    } else {
                        m.version_string = "unknown";
                    }
                    matches.push_back(std::move(m));
                }
            }
        }
    }

    // Fallback: scan WindowsApps directly (handles Framework MSIX packages on unpackaged procs).
    if (matches.empty()) {
        const std::wstring family{family_name};
        const auto us = family.rfind(L'_');
        const std::wstring prefix =
            (us != std::wstring::npos) ? (family.substr(0, us) + L"_") : family;
        const fs::path winapps{L"C:\\Program Files\\WindowsApps"};
        std::error_code ec;
        for (const auto& entry :
             fs::directory_iterator(winapps, fs::directory_options::skip_permission_denied, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_directory(ec)) {
                continue;
            }
            const std::wstring name = entry.path().filename().wstring();
            if (name.rfind(prefix, 0) != 0 || !IsArm64PackageName(name)) {
                continue;
            }
            if (!fs::is_regular_file(entry.path() / required_rel_file, ec)) {
                continue;
            }
            QnnPackageMatch m;
            m.install_path = entry.path();
            if (ParseVersionFromDirName(name, m.version)) {
                m.version_string = FormatVersion(m.version);
            } else {
                m.version_string = "unknown";
            }
            matches.push_back(std::move(m));
        }
    }

    std::sort(matches.begin(), matches.end(),
              [](const QnnPackageMatch& a, const QnnPackageMatch& b) {
                  return a.version > b.version;
              });
    return matches;
}

inline fs::path GetEnvPath(const wchar_t* name) {
    std::array<wchar_t, 4096> buf{};
    const DWORD n = GetEnvironmentVariableW(name, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) {
        return fs::path{std::wstring{buf.data(), n}};
    }
    return {};
}

inline void AppendDspLibraryPath(const fs::path& dir) {
    const std::wstring dir_w = dir.wstring();
    for (const wchar_t* var : {L"ADSP_LIBRARY_PATH", L"CDSP_LIBRARY_PATH"}) {
        std::array<wchar_t, 4096> existing{};
        const DWORD n = GetEnvironmentVariableW(var, existing.data(), static_cast<DWORD>(existing.size()));
        std::wstring next = dir_w;
        if (n > 0 && n < existing.size()) {
            const std::wstring cur{existing.data(), n};
            if (cur.find(dir_w) != std::wstring::npos) {
                continue;
            }
            next += L";" + cur;
        }
        SetEnvironmentVariableW(var, next.c_str());
    }
}

inline std::optional<fs::path> FindManualRuntimeDirectory() {
    if (const auto env_dir = GetEnvPath(L"SNAPRYU_NPU_RUNTIME_DIR"); !env_dir.empty()) {
        std::error_code ec;
        if (fs::is_directory(env_dir, ec) && fs::is_regular_file(env_dir / L"onnxruntime.dll", ec) &&
            fs::is_regular_file(env_dir / L"QnnHtp.dll", ec)) {
            return env_dir;
        }
    }
    const fs::path exe = ExecutableDir();
    const std::array<fs::path, 4> candidates{{
        exe / L"npu" / L"runtime",
        exe / L"npu" / L"fsr4" / L"runtime",
        Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "npu" / "runtime",
        exe,
    }};
    std::error_code ec;
    for (const auto& c : candidates) {
        if (!c.empty() && fs::is_regular_file(c / L"onnxruntime.dll", ec) &&
            fs::is_regular_file(c / L"QnnHtp.dll", ec)) {
            return c;
        }
    }
    return std::nullopt;
}

inline std::optional<fs::path> DiscoverWindowsFastRpcDll(const fs::path& runtime_dir) {
    std::error_code ec;
    if (const auto env_rpc = GetEnvPath(L"SNAPRYU_QNN_RPC_DLL");
        !env_rpc.empty() && fs::is_regular_file(env_rpc, ec)) {
        return env_rpc;
    }
    if (!runtime_dir.empty() && fs::is_regular_file(runtime_dir / L"rpc-path.txt", ec)) {
        std::wifstream rpc_file{runtime_dir / L"rpc-path.txt"};
        std::wstring line;
        std::getline(rpc_file, line);
        while (!line.empty() &&
               (line.back() == L'\r' || line.back() == L'\n' || line.back() == L' ')) {
            line.pop_back();
        }
        fs::path p{line};
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p;
        }
    }
    if (!runtime_dir.empty() && fs::is_regular_file(runtime_dir / L"libcdsprpc.dll", ec)) {
        return runtime_dir / L"libcdsprpc.dll";
    }
    if (fs::is_regular_file(fs::path{L"C:\\Windows\\System32\\libcdsprpc.dll"}, ec)) {
        return fs::path{L"C:\\Windows\\System32\\libcdsprpc.dll"};
    }
    const fs::path repo{L"C:\\Windows\\System32\\DriverStore\\FileRepository"};
    if (fs::is_directory(repo, ec)) {
        fs::path best_path;
        fs::file_time_type best_time{};
        bool has_best = false;
        for (const auto& entry :
             fs::directory_iterator(repo, fs::directory_options::skip_permission_denied, ec)) {
            if (!entry.is_directory(ec)) {
                continue;
            }
            const std::wstring dirname = entry.path().filename().wstring();
            if (dirname.find(L"qcadsprpc") == std::wstring::npos &&
                dirname.find(L"qcnspmcdm") == std::wstring::npos) {
                continue;
            }
            const fs::path candidate = entry.path() / L"libcdsprpc.dll";
            if (fs::is_regular_file(candidate, ec)) {
                const auto mtime = fs::last_write_time(candidate, ec);
                if (!has_best || mtime > best_time) {
                    best_path = candidate;
                    best_time = mtime;
                    has_best = true;
                }
            }
        }
        if (has_best) {
            return best_path;
        }
    }
    return std::nullopt;
}

struct WinMlDiscovery {
    fs::path ort_dll_path;
    fs::path qnn_ep_dll_path;
    std::string ort_pkg_version;
    std::string qnn_pkg_version;
};

inline WinMlDiscovery DiscoverWinMlQnnPackages() {
    WinMlDiscovery out;
    std::error_code ec;

    for (const wchar_t* env_name : {L"SNAPRYU_ORT_DLL", L"NPU_PLAY_ORT_DLL"}) {
        if (auto p = GetEnvPath(env_name); !p.empty() && fs::is_regular_file(p, ec)) {
            out.ort_dll_path = std::move(p);
            out.ort_pkg_version = "env-override";
            break;
        }
    }
    for (const wchar_t* env_name : {L"SNAPRYU_QNN_EP_DLL", L"NPU_PLAY_QNN_DLL"}) {
        if (auto p = GetEnvPath(env_name); !p.empty() && fs::is_regular_file(p, ec)) {
            out.qnn_ep_dll_path = std::move(p);
            out.qnn_pkg_version = "env-override";
            break;
        }
    }

    if (out.ort_dll_path.empty()) {
        auto pkgs = FindArm64PackagesByFamily(L"Microsoft.WindowsAppRuntime.2_8wekyb3d8bbwe",
                                              L"onnxruntime.dll");
        if (!pkgs.empty()) {
            out.ort_dll_path = pkgs.front().install_path / L"onnxruntime.dll";
            out.ort_pkg_version = pkgs.front().version_string;
        }
    }

    if (out.qnn_ep_dll_path.empty()) {
        // Cover all Windows 11 ARM64 (24H2 / 25H2 / 26H2) WinML Qualcomm QNN EP package families.
        constexpr std::array<const wchar_t*, 4> kQnnFamilies{{
            L"Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_8wekyb3d8bbwe",
            L"Microsoft.WinML.Qualcomm.QNN.EP.2_8wekyb3d8bbwe",
            L"MicrosoftCorporationII.WinML.Qualcomm.QNN.EP.2_8wekyb3d8bbwe",
            L"MicrosoftCorporationII.WinML.Qualcomm.QNN.EP.1.8_8wekyb3d8bbwe",
        }};
        for (const wchar_t* fam : kQnnFamilies) {
            auto pkgs =
                FindArm64PackagesByFamily(fam, L"ExecutionProvider\\onnxruntime_providers_qnn.dll");
            if (!pkgs.empty()) {
                out.qnn_ep_dll_path = pkgs.front().install_path / L"ExecutionProvider" /
                                      L"onnxruntime_providers_qnn.dll";
                out.qnn_pkg_version = pkgs.front().version_string;
                break;
            }
        }
    }

    // Last-resort scan of WindowsApps for any future WinML QNN EP family name.
    if (out.qnn_ep_dll_path.empty()) {
        const fs::path winapps{L"C:\\Program Files\\WindowsApps"};
        std::vector<QnnPackageMatch> matches;
        for (const auto& entry :
             fs::directory_iterator(winapps, fs::directory_options::skip_permission_denied, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_directory(ec)) {
                continue;
            }
            const std::wstring name = entry.path().filename().wstring();
            if (name.find(L"WinML.Qualcomm.QNN.EP") == std::wstring::npos ||
                !IsArm64PackageName(name)) {
                continue;
            }
            const fs::path rel = L"ExecutionProvider\\onnxruntime_providers_qnn.dll";
            if (!fs::is_regular_file(entry.path() / rel, ec)) {
                continue;
            }
            QnnPackageMatch m;
            m.install_path = entry.path();
            if (ParseVersionFromDirName(name, m.version)) {
                m.version_string = FormatVersion(m.version);
            } else {
                m.version_string = "unknown";
            }
            matches.push_back(std::move(m));
        }
        std::sort(matches.begin(), matches.end(),
                  [](const QnnPackageMatch& a, const QnnPackageMatch& b) {
                      return a.version > b.version;
                  });
        if (!matches.empty()) {
            out.qnn_ep_dll_path = matches.front().install_path / L"ExecutionProvider" /
                                  L"onnxruntime_providers_qnn.dll";
            out.qnn_pkg_version = matches.front().version_string;
        }
    }

    return out;
}

inline int ReadForcedQnnTierEnv() noexcept {
    const char* v = std::getenv("SNAPRYU_QNN_TIER");
    if (!v || !*v) {
        return -1;
    }
    try {
        const int t = std::stoi(v);
        if (t >= 0 && t < 5) {
            return t;
        }
    } catch (...) {
    }
    return -1;
}

} // namespace detail

struct SharedProcessRuntime {
    std::mutex mutex;
    bool initialized{false};
    RuntimeBackend backend{RuntimeBackend::None};
    fs::path runtime_dir;
    fs::path ort_dll_path;
    fs::path qnn_ep_dll_path;
    std::string ort_version;
    std::string qnn_pkg_version;
    HMODULE rpc_mod{nullptr};
    HMODULE ort_mod{nullptr};
    DLL_DIRECTORY_COOKIE cookie{nullptr};
    const OrtApi* api{nullptr};
    std::unique_ptr<Ort::Env> env;
    const OrtEpDevice* npu_ep_device{nullptr};
    std::atomic<int> preferred_qnn_tier{0};
};

inline SharedProcessRuntime& GetSharedRuntime() {
    static SharedProcessRuntime instance;
    return instance;
}

inline bool HasAnyRuntimeAvailable() {
    auto& shared = GetSharedRuntime();
    {
        std::scoped_lock lock{shared.mutex};
        if (shared.initialized) {
            return true;
        }
    }
    if (detail::FindManualRuntimeDirectory().has_value()) {
        return true;
    }
    const auto winml = detail::DiscoverWinMlQnnPackages();
    return !winml.ort_dll_path.empty() && !winml.qnn_ep_dll_path.empty();
}

inline void CheckOrtStatus(const OrtApi* api, OrtStatus* status, const char* context) {
    if (!status) {
        return;
    }
    const std::string msg = api ? api->GetErrorMessage(status) : "unknown ORT error";
    const OrtErrorCode code = api ? api->GetErrorCode(status) : ORT_FAIL;
    if (api) {
        api->ReleaseStatus(status);
    }
    std::ostringstream oss;
    oss << context << " failed (ORT code " << static_cast<int>(code) << "): " << msg;
    throw std::runtime_error(oss.str());
}

inline bool InitManualRuntimeLocked(SharedProcessRuntime& shared, const fs::path& requested_dir,
                                    std::string& out_error) {
    std::error_code ec;
    const fs::path dir = fs::weakly_canonical(requested_dir, ec);
    const std::array<const wchar_t*, 5> required_dlls{{
        L"onnxruntime.dll",
        L"onnxruntime_providers_qnn.dll",
        L"onnxruntime_providers_shared.dll",
        L"QnnHtp.dll",
        L"QnnSystem.dll",
    }};
    for (const wchar_t* dll : required_dlls) {
        if (!fs::is_regular_file(dir / dll, ec)) {
            out_error = "Missing required NPU runtime DLL in " + PathToUtf8(dir);
            return false;
        }
    }

    const auto rpc_path = detail::DiscoverWindowsFastRpcDll(dir);
    if (!rpc_path) {
        out_error =
            "Qualcomm FastRPC driver (libcdsprpc.dll) not found in DriverStore or rpc-path.txt";
        return false;
    }

    detail::AppendDspLibraryPath(dir);

    constexpr DWORD kLoadFlags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                 LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                 LOAD_LIBRARY_SEARCH_USER_DIRS;
    DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(dir.c_str());
    if (!cookie) {
        out_error = "AddDllDirectory failed for NPU runtime";
        return false;
    }

    HMODULE rpc = GetModuleHandleW(L"libcdsprpc.dll");
    bool owns_rpc = false;
    if (!rpc) {
        rpc = LoadLibraryExW(rpc_path->c_str(), nullptr, kLoadFlags);
        owns_rpc = (rpc != nullptr);
    }
    if (!rpc) {
        RemoveDllDirectory(cookie);
        out_error = "Failed to load Qualcomm FastRPC DLL: " + PathToUtf8(*rpc_path);
        return false;
    }

    HMODULE ort = GetModuleHandleW(L"onnxruntime.dll");
    bool owns_ort = false;
    if (!ort) {
        ort = LoadLibraryExW((dir / L"onnxruntime.dll").c_str(), nullptr, kLoadFlags);
        owns_ort = (ort != nullptr);
    }
    if (!ort) {
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        RemoveDllDirectory(cookie);
        out_error = "Failed to load onnxruntime.dll from " + PathToUtf8(dir);
        return false;
    }

    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    const auto get_api_base =
        reinterpret_cast<GetApiBaseFn>(GetProcAddress(ort, "OrtGetApiBase"));
    if (!get_api_base) {
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        RemoveDllDirectory(cookie);
        out_error = "OrtGetApiBase missing in onnxruntime.dll";
        return false;
    }

    const OrtApiBase* base = get_api_base();
    const OrtApi* api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) {
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        RemoveDllDirectory(cookie);
        out_error = "Incompatible ONNX Runtime C API version (expected >= 1.24)";
        return false;
    }

    Ort::InitApi(api);
    try {
        shared.env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "snapryu-npu");
    } catch (const std::exception& e) {
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        RemoveDllDirectory(cookie);
        out_error = std::string{"Ort::Env init failed: "} + e.what();
        return false;
    }

    shared.backend = RuntimeBackend::ManualDir;
    shared.runtime_dir = dir;
    shared.ort_dll_path = dir / L"onnxruntime.dll";
    shared.qnn_ep_dll_path = dir / L"onnxruntime_providers_qnn.dll";
    shared.ort_version = base->GetVersionString() ? base->GetVersionString() : "unknown";
    shared.qnn_pkg_version = "local-bundle";
    shared.rpc_mod = owns_rpc ? rpc : nullptr;
    shared.ort_mod = owns_ort ? ort : nullptr;
    shared.cookie = cookie;
    shared.api = api;
    shared.npu_ep_device = nullptr;
    shared.initialized = true;
    LOG_INFO(Render_Vulkan,
             "Hexagon NPU runtime initialized [local bundle]: ORT {} + QNN HTP ({}), FastRPC={}",
             shared.ort_version, PathToUtf8(dir), PathToUtf8(*rpc_path));
    return true;
}

inline bool InitWinMlRuntimeLocked(SharedProcessRuntime& shared, std::string& out_error) {
    const auto disc = detail::DiscoverWinMlQnnPackages();
    if (disc.ort_dll_path.empty()) {
        out_error = "Windows App Runtime 2.x ARM64 (onnxruntime.dll) not found";
        return false;
    }
    if (disc.qnn_ep_dll_path.empty()) {
        out_error = "Windows ML Qualcomm QNN EP 2.x ARM64 (onnxruntime_providers_qnn.dll) not found";
        return false;
    }

    const fs::path qnn_dir = disc.qnn_ep_dll_path.parent_path();
    detail::AppendDspLibraryPath(qnn_dir);

    // Preload FastRPC if discoverable (some systems require it before QNN HTP opens DSP session).
    HMODULE rpc = GetModuleHandleW(L"libcdsprpc.dll");
    bool owns_rpc = false;
    if (!rpc) {
        if (const auto rpc_path = detail::DiscoverWindowsFastRpcDll(qnn_dir); rpc_path) {
            rpc = LoadLibraryExW(rpc_path->c_str(), nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                     LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                     LOAD_LIBRARY_SEARCH_USER_DIRS);
            owns_rpc = (rpc != nullptr);
        }
    }

    DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(qnn_dir.c_str());

    HMODULE ort = GetModuleHandleW(L"onnxruntime.dll");
    bool owns_ort = false;
    if (!ort) {
        ort = LoadLibraryExW(disc.ort_dll_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        owns_ort = (ort != nullptr);
    }
    if (!ort) {
        if (cookie) {
            RemoveDllDirectory(cookie);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        out_error = "Failed to load Windows ML onnxruntime.dll: " + PathToUtf8(disc.ort_dll_path);
        return false;
    }

    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    const auto get_api_base =
        reinterpret_cast<GetApiBaseFn>(GetProcAddress(ort, "OrtGetApiBase"));
    if (!get_api_base) {
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (cookie) {
            RemoveDllDirectory(cookie);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        out_error = "Windows ML onnxruntime.dll missing OrtGetApiBase";
        return false;
    }

    const OrtApiBase* base = get_api_base();
    const OrtApi* api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
    if (!api && base) {
        api = base->GetApi(22);
    }
    if (!api) {
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (cookie) {
            RemoveDllDirectory(cookie);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        out_error = "Windows ML onnxruntime.dll does not support ORT API v22+";
        return false;
    }

    Ort::InitApi(api);
    std::unique_ptr<Ort::Env> env;
    try {
        env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "snapryu-npu");
        if (api->DisableTelemetryEvents) {
            if (OrtStatus* st = api->DisableTelemetryEvents(static_cast<OrtEnv*>(*env))) {
                api->ReleaseStatus(st);
            }
        }
        CheckOrtStatus(api,
                       api->RegisterExecutionProviderLibrary(static_cast<OrtEnv*>(*env),
                                                             "QNNExecutionProvider",
                                                             disc.qnn_ep_dll_path.c_str()),
                       "RegisterExecutionProviderLibrary(QNNExecutionProvider)");

        const OrtEpDevice* const* ep_devices = nullptr;
        size_t num_devices = 0;
        CheckOrtStatus(api,
                       api->GetEpDevices(static_cast<OrtEnv*>(*env), &ep_devices, &num_devices),
                       "GetEpDevices");

        const OrtEpDevice* npu_dev = nullptr;
        for (size_t i = 0; i < num_devices; ++i) {
            const OrtEpDevice* ep = ep_devices[i];
            const char* name = api->EpDevice_EpName(ep);
            const OrtHardwareDevice* hw = api->EpDevice_Device(ep);
            if (name && hw && std::strcmp(name, "QNNExecutionProvider") == 0 &&
                api->HardwareDevice_Type(hw) == OrtHardwareDeviceType_NPU) {
                npu_dev = ep;
                break;
            }
        }
        if (!npu_dev) {
            throw std::runtime_error(
                "QNNExecutionProvider registered, but no OrtHardwareDeviceType_NPU device found");
        }

        shared.backend = RuntimeBackend::WinMlSystem;
        shared.runtime_dir = qnn_dir;
        shared.ort_dll_path = disc.ort_dll_path;
        shared.qnn_ep_dll_path = disc.qnn_ep_dll_path;
        shared.ort_version = base->GetVersionString() ? base->GetVersionString() : "unknown";
        shared.qnn_pkg_version = disc.qnn_pkg_version;
        shared.rpc_mod = owns_rpc ? rpc : nullptr;
        shared.ort_mod = owns_ort ? ort : nullptr;
        shared.cookie = cookie;
        shared.api = api;
        shared.env = std::move(env);
        shared.npu_ep_device = npu_dev;
        shared.initialized = true;
    } catch (const std::exception& e) {
        env.reset();
        if (owns_ort) {
            FreeLibrary(ort);
        }
        if (cookie) {
            RemoveDllDirectory(cookie);
        }
        if (owns_rpc) {
            FreeLibrary(rpc);
        }
        out_error = std::string{"WinML QNN init failed: "} + e.what();
        return false;
    }

    LOG_INFO(Render_Vulkan,
             "Hexagon NPU runtime initialized [Windows ML zero-setup]: ORT {} (pkg {}), QNN EP {}",
             shared.ort_version, disc.ort_pkg_version, disc.qnn_pkg_version);
    return true;
}

inline bool EnsureRuntimeInitialized(std::string& out_error) {
    auto& shared = GetSharedRuntime();
    std::scoped_lock lock{shared.mutex};
    if (shared.initialized) {
        return true;
    }

    const char* prefer_winml_env = std::getenv("SNAPRYU_NPU_PREFER_WINML");
    const bool prefer_winml = prefer_winml_env && prefer_winml_env[0] == '1';

    std::string err1;
    std::string err2;

    if (prefer_winml) {
        if (InitWinMlRuntimeLocked(shared, err1)) {
            return true;
        }
        if (const auto manual_dir = detail::FindManualRuntimeDirectory(); manual_dir) {
            if (InitManualRuntimeLocked(shared, *manual_dir, err2)) {
                return true;
            }
        }
    } else {
        // Prefer user-placed npu/runtime/ if present, otherwise auto-discover system Windows ML QNN EP.
        if (const auto manual_dir = detail::FindManualRuntimeDirectory(); manual_dir) {
            if (InitManualRuntimeLocked(shared, *manual_dir, err1)) {
                return true;
            }
            LOG_WARNING(Render_Vulkan,
                        "Local npu/runtime init failed ({}); trying system Windows ML QNN EP...",
                        err1);
        }
        if (InitWinMlRuntimeLocked(shared, err2)) {
            return true;
        }
    }

    out_error = !err2.empty() ? err2 : (!err1.empty() ? err1 : "No QNN NPU runtime found");
    return false;
}

constexpr int kNumQnnTiers = 5;

inline const char* QnnTierCacheTag(int tier) noexcept {
    switch (tier) {
    case 0:
        return "t0_tuned";
    case 1:
        return "t1_standard";
    case 2:
        return "t2_compat";
    case 3:
        return "t3_minimal";
    default:
        return "t4_winml_default";
    }
}

inline std::string QnnTierLabel(int tier, const std::string& perf_mode) {
    switch (tier) {
    case 0:
        return "tuned (vtcm=8, rpc=10, high, opt=3, " + perf_mode + ")";
    case 1:
        return "standard (auto-vtcm/rpc, high, opt=3, " + perf_mode + ")";
    case 2:
        return "compat (auto-vtcm/rpc, " + perf_mode + ")";
    case 3:
        return "minimal (htp)";
    default:
        return "winml-default";
    }
}

struct QnnSessionConfig {
    std::string perf_mode{"burst"};
    bool enable_fp16{true};
    bool enable_shared_mem{false};
    bool disable_io_quant_offload{false};
};

// Configures ORT thread-pool spin suppression, strict NPU-only execution, and the specified
// QNN HTP compatibility tier (0..4) on `opts`, supporting both ManualDir and WinMlSystem backends.
inline void ConfigureQnnSessionOptions(Ort::SessionOptions& opts, const QnnSessionConfig& cfg,
                                       int tier) {
    auto& shared = GetSharedRuntime();
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    // Prevent ORT worker threads from spin-waiting and stealing Oryon CPU / SoC TDP from the game.
    try {
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        opts.AddConfigEntry("session.inter_op.allow_spinning", "0");
        opts.AddConfigEntry("session.force_spinning_stop", "1");
    } catch (...) {
    }

    const char* fp16_flag = cfg.enable_fp16 ? "1" : "0";

    if (shared.backend == RuntimeBackend::WinMlSystem && shared.npu_ep_device != nullptr) {
        std::vector<const char*> keys;
        std::vector<const char*> vals;
        auto add = [&](const char* k, const char* v) {
            keys.push_back(k);
            vals.push_back(v);
        };
        if (tier <= 3) {
            add("backend_type", "htp");
            add("enable_htp_fp16_precision", fp16_flag);
            if (cfg.disable_io_quant_offload) {
                add("offload_graph_io_quantization", "0");
            }
            if (cfg.enable_shared_mem) {
                add("enable_htp_shared_memory_allocator", "1");
            }
        }
        if (tier <= 2) {
            add("htp_performance_mode", cfg.perf_mode.c_str());
        }
        if (tier <= 1) {
            add("htp_graph_finalization_optimization_mode", "3");
            add("qnn_context_priority", "high");
        }
        if (tier == 0) {
            add("vtcm_mb", "8");
            add("rpc_control_latency", "10");
        }
        const OrtEpDevice* dev = shared.npu_ep_device;
        CheckOrtStatus(
            shared.api,
            shared.api->SessionOptionsAppendExecutionProvider_V2(
                static_cast<OrtSessionOptions*>(opts), static_cast<OrtEnv*>(*shared.env), &dev, 1,
                keys.empty() ? nullptr : keys.data(), vals.empty() ? nullptr : vals.data(),
                keys.size()),
            "SessionOptionsAppendExecutionProvider_V2(QNNExecutionProvider NPU)");
        return;
    }

    // ManualDir classic QNN EP path (tier 4 maps to tier 3 minimal backend_path=QnnHtp.dll).
    std::unordered_map<std::string, std::string> provider_opts;
    provider_opts["backend_path"] = "QnnHtp.dll";
    provider_opts["profiling_level"] = "off";
    provider_opts["enable_htp_fp16_precision"] = fp16_flag;
    if (cfg.disable_io_quant_offload) {
        provider_opts["offload_graph_io_quantization"] = "0";
    }
    if (cfg.enable_shared_mem) {
        provider_opts["enable_htp_shared_memory_allocator"] = "1";
    }
    if (tier <= 2) {
        provider_opts["htp_performance_mode"] = cfg.perf_mode;
    }
    if (tier <= 1) {
        provider_opts["htp_graph_finalization_optimization_mode"] = "3";
        provider_opts["qnn_context_priority"] = "high";
    }
    if (tier == 0) {
        provider_opts["vtcm_mb"] = "8";
        provider_opts["rpc_control_latency"] = "10";
    }
    opts.AppendExecutionProvider("QNN", provider_opts);
}

inline int MaxSupportedQnnTiers() noexcept {
    auto& shared = GetSharedRuntime();
    return shared.backend == RuntimeBackend::WinMlSystem ? kNumQnnTiers : 4;
}

inline std::pair<int, int> GetQnnTierRange() noexcept {
    const int max_tiers = MaxSupportedQnnTiers();
    const int forced = detail::ReadForcedQnnTierEnv();
    if (forced >= 0 && forced < max_tiers) {
        return {forced, forced + 1};
    }
    const int start = std::clamp(
        GetSharedRuntime().preferred_qnn_tier.load(std::memory_order_acquire), 0, max_tiers - 1);
    return {start, max_tiers};
}

inline void RememberWorkingQnnTier(int tier) noexcept {
    if (detail::ReadForcedQnnTierEnv() < 0) {
        GetSharedRuntime().preferred_qnn_tier.store(tier, std::memory_order_release);
    }
}

#endif // _WIN32

} // namespace Vulkan::NpuShared
