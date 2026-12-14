// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Windows 11 ARM64 PC Hexagon HTP (V73 / V81) NPU Runtime for FSR4 Neural Super-Resolution.
// Designed specifically for Snapdragon X Elite / X Plus / N1X-class Windows PCs:
//   - Zero Android/mobile compromises (no TCP daemon, no battery-throttled voltage corners,
//     no efficiency-core pinning).
//   - Auto-discovers Windows DriverStore FastRPC (libcdsprpc.dll) across Snapdragon PC SKUs.
//   - Drives Hexagon HTP in PC Burst/Turbo performance mode (vtcm_mb=8, O=3, shared memory,
//     session.disable_cpu_ep_fallback=1) via dynamically loaded ONNX Runtime QNN EP + SSD cache.
//   - Automatically recompiles cached .ctx.onnx if moved between different Hexagon HTP SKUs
//     (e.g. V73 <-> V81), and stays 100% UTF-8/UTF-16 safe on non-ASCII Windows paths.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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

namespace Vulkan::Fsr4Detail {

enum class Tier : u32 {
    P720 = 0,  // 640x360  -> 1280x720
    P1080 = 1, // 960x540  -> 1920x1080
    P1440 = 2, // 1280x720 -> 2560x1440
};

struct TierSpec {
    Tier tier;
    u32 lr_w;
    u32 lr_h;
    u32 os_w;
    u32 os_h;
    const char* tag; // "720p", "1080p", "1440p"
};

inline constexpr std::array<TierSpec, 3> kTierSpecs{{
    {Tier::P720, 640, 360, 1280, 720, "720p"},
    {Tier::P1080, 960, 540, 1920, 1080, "1080p"},
    {Tier::P1440, 1280, 720, 2560, 1440, "1440p"},
}};

inline constexpr const TierSpec& GetTierSpec(Tier tier) noexcept {
    return kTierSpecs[static_cast<size_t>(tier)];
}

struct QuantParams {
    float pass0_scale{0.014884727f}; // 1 / rcp_s_in
    float s_out{0.303211570f};       // Pass-13 output scale
    u32 in_xor_mask{0x80808080u};    // UINT8(zp=128) by default; 0u for INT8(zp=0)
    u32 out_xor_mask{0x80808080u};
};

enum class RuntimeState : u32 {
    Warming = 0,
    Ready = 1,
    Unavailable = 2,
};

enum class InferenceMode { Configured, Queued, SameFrame };

#ifdef _WIN32

namespace detail {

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

inline std::optional<fs::path> FindModelDirectory() {
    if (const wchar_t* env_dir = _wgetenv(L"SNAPRYU_FSR4_MODEL_DIR"); env_dir && *env_dir) {
        std::error_code ec;
        fs::path p{env_dir};
        if (fs::is_directory(p, ec)) {
            return p;
        }
    }
    const fs::path exe = ExecutableDir();
    const std::array<fs::path, 4> candidates{{
        exe / L"npu" / L"fsr4",
        exe / L"npu" / L"models" / L"fsr4",
        Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "npu" / "fsr4",
        exe / L"npu" / L"models",
    }};
    std::error_code ec;
    for (const auto& c : candidates) {
        if (!c.empty() && fs::is_directory(c, ec)) {
            if (fs::is_regular_file(c / L"pass0_wb.raw", ec)) {
                return c;
            }
        }
    }
    for (const auto& c : candidates) {
        if (!c.empty() && fs::is_directory(c, ec)) {
            return c;
        }
    }
    return std::nullopt;
}

inline std::optional<fs::path> FindRuntimeDirectory() {
    if (const wchar_t* env_dir = _wgetenv(L"SNAPRYU_NPU_RUNTIME_DIR"); env_dir && *env_dir) {
        std::error_code ec;
        fs::path p{env_dir};
        if (fs::is_directory(p, ec)) {
            return p;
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
    if (const wchar_t* env_rpc = _wgetenv(L"SNAPRYU_QNN_RPC_DLL"); env_rpc && *env_rpc) {
        fs::path p{env_rpc};
        if (fs::is_regular_file(p, ec)) {
            return p;
        }
    }
    // 1. Check rpc-path.txt if present and valid on this machine
    if (fs::is_regular_file(runtime_dir / L"rpc-path.txt", ec)) {
        std::wifstream rpc_file{runtime_dir / L"rpc-path.txt"};
        std::wstring line;
        std::getline(rpc_file, line);
        while (!line.empty() && (line.back() == L'\r' || line.back() == L'\n' || line.back() == L' ')) {
            line.pop_back();
        }
        fs::path p{line};
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p;
        }
    }
    // 2. Check runtime_dir and System32 directly
    for (const fs::path& direct : {runtime_dir / L"libcdsprpc.dll",
                                   fs::path{L"C:\\Windows\\System32\\libcdsprpc.dll"}}) {
        if (fs::is_regular_file(direct, ec)) {
            return direct;
        }
    }
    // 3. Auto-discover from Windows 11 ARM64 DriverStore\FileRepository (Snapdragon X Elite / N1X)
    const fs::path repo{L"C:\\Windows\\System32\\DriverStore\\FileRepository"};
    if (fs::is_directory(repo, ec)) {
        fs::path best_path;
        fs::file_time_type best_time{};
        bool has_best = false;
        for (const auto& entry : fs::directory_iterator(repo, fs::directory_options::skip_permission_denied, ec)) {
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

struct SharedOrtProcessRuntime {
    std::mutex mutex;
    bool initialized{false};
    fs::path runtime_dir;
    HMODULE rpc_mod{nullptr};
    HMODULE ort_mod{nullptr};
    DLL_DIRECTORY_COOKIE cookie{nullptr};
    std::unique_ptr<Ort::Env> env;
};

inline SharedOrtProcessRuntime& GetSharedOrtRuntime() {
    static SharedOrtProcessRuntime instance;
    return instance;
}

inline bool EnsureOrtInitialized(const fs::path& requested_dir, std::string& out_error) {
    auto& shared = GetSharedOrtRuntime();
    std::scoped_lock lock{shared.mutex};
    if (shared.initialized) {
        return true;
    }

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

    const auto rpc_path = DiscoverWindowsFastRpcDll(dir);
    if (!rpc_path) {
        out_error = "Qualcomm FastRPC driver (libcdsprpc.dll) not found in DriverStore or rpc-path.txt";
        return false;
    }

    // Ensure Hexagon DSP skel search path includes runtime dir on Windows ARM64
    {
        std::wstring adsp = dir.wstring();
        wchar_t existing[2048]{};
        if (GetEnvironmentVariableW(L"ADSP_LIBRARY_PATH", existing, 2048) > 0) {
            adsp += L";" + std::wstring{existing};
        }
        SetEnvironmentVariableW(L"ADSP_LIBRARY_PATH", adsp.c_str());
        SetEnvironmentVariableW(L"CDSP_LIBRARY_PATH", adsp.c_str());
    }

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
        if (owns_rpc) FreeLibrary(rpc);
        RemoveDllDirectory(cookie);
        out_error = "Failed to load onnxruntime.dll from " + PathToUtf8(dir);
        return false;
    }

    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    const auto get_api_base = reinterpret_cast<GetApiBaseFn>(GetProcAddress(ort, "OrtGetApiBase"));
    if (!get_api_base) {
        if (owns_ort) FreeLibrary(ort);
        if (owns_rpc) FreeLibrary(rpc);
        RemoveDllDirectory(cookie);
        out_error = "OrtGetApiBase missing in onnxruntime.dll";
        return false;
    }

    const OrtApiBase* base = get_api_base();
    const OrtApi* api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) {
        if (owns_ort) FreeLibrary(ort);
        if (owns_rpc) FreeLibrary(rpc);
        RemoveDllDirectory(cookie);
        out_error = "Incompatible ONNX Runtime C API version (expected >= 1.24)";
        return false;
    }

    Ort::InitApi(api);
    try {
        shared.env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "snapryu-fsr4-npu");
    } catch (const std::exception& e) {
        if (owns_ort) FreeLibrary(ort);
        if (owns_rpc) FreeLibrary(rpc);
        RemoveDllDirectory(cookie);
        out_error = std::string{"Ort::Env init failed: "} + e.what();
        return false;
    }

    shared.runtime_dir = dir;
    shared.rpc_mod = owns_rpc ? rpc : nullptr;
    shared.ort_mod = owns_ort ? ort : nullptr;
    shared.cookie = cookie;
    shared.initialized = true;
    LOG_INFO(Render_Vulkan, "FSR4 NPU PC runtime initialized: ORT {} + QNN HTP ({}), FastRPC={}",
             base->GetVersionString(), PathToUtf8(dir), PathToUtf8(*rpc_path));
    return true;
}

// Minimal protobuf wire-format builder to wrap a raw QAIRT context binary (.bin)
// into a standard ONNX EPContext model (.ctx.onnx) loadable by ORT QNN EP.
class ProtoWriter {
public:
    void Varint(u64 v) {
        while (v >= 0x80u) {
            buf_.push_back(static_cast<u8>((v & 0x7Fu) | 0x80u));
            v >>= 7u;
        }
        buf_.push_back(static_cast<u8>(v));
    }
    void Tag(u32 field, u32 wire) { Varint((static_cast<u64>(field) << 3u) | wire); }
    void Int64Field(u32 field, s64 v) {
        Tag(field, 0);
        Varint(static_cast<u64>(v));
    }
    void BytesField(u32 field, std::span<const u8> data) {
        Tag(field, 2);
        Varint(data.size());
        buf_.insert(buf_.end(), data.begin(), data.end());
    }
    void StringField(u32 field, std::string_view s) {
        BytesField(field, std::span<const u8>{reinterpret_cast<const u8*>(s.data()), s.size()});
    }
    void SubMsg(u32 field, const ProtoWriter& sub) { BytesField(field, sub.buf_); }
    [[nodiscard]] const std::vector<u8>& Bytes() const noexcept { return buf_; }

private:
    std::vector<u8> buf_;
};

inline ProtoWriter MakeValueInfoProto(std::string_view name, s64 elem_type,
                                      std::initializer_list<s64> dims) {
    ProtoWriter shape;
    for (s64 d : dims) {
        ProtoWriter dim;
        dim.Int64Field(1, d);
        shape.SubMsg(1, dim);
    }
    ProtoWriter tensor_type;
    tensor_type.Int64Field(1, elem_type);
    tensor_type.SubMsg(2, shape);
    ProtoWriter type_proto;
    type_proto.SubMsg(1, tensor_type);
    ProtoWriter vi;
    vi.StringField(1, name);
    vi.SubMsg(2, type_proto);
    return vi;
}

inline ProtoWriter MakeAttrString(std::string_view name, std::string_view val) {
    ProtoWriter a;
    a.StringField(1, name);
    a.StringField(4, val);
    a.Int64Field(20, 3);
    return a;
}

inline ProtoWriter MakeAttrInt(std::string_view name, s64 val) {
    ProtoWriter a;
    a.StringField(1, name);
    a.Int64Field(3, val);
    a.Int64Field(20, 2);
    return a;
}

inline bool EnsureEpContextWrapperForRawBin(const fs::path& bin_path, const fs::path& out_ctx_onnx,
                                            const TierSpec& spec, bool is_signed_i8) {
    std::error_code ec;
    if (fs::is_regular_file(out_ctx_onnx, ec)) {
        return true;
    }
    const s64 dt = is_signed_i8 ? 3 : 2;
    ProtoWriter node;
    node.StringField(1, "input");
    node.StringField(2, "output");
    node.StringField(3, "fsr4_htp_ctx");
    node.StringField(4, "EPContext");
    node.StringField(7, "com.microsoft");
    node.SubMsg(5, MakeAttrInt("embed_mode", 0));
    node.SubMsg(5, MakeAttrString("ep_cache_context", PathToUtf8(bin_path.filename())));
    node.SubMsg(5, MakeAttrInt("main_context", 1));
    node.SubMsg(5, MakeAttrString("source", "QnnExecutionProvider"));

    ProtoWriter graph;
    graph.SubMsg(1, node);
    graph.StringField(2, std::string{"fsr4_"} + spec.tag);
    graph.SubMsg(11, MakeValueInfoProto("input", dt, {1, spec.lr_h, spec.lr_w, 16}));
    graph.SubMsg(12, MakeValueInfoProto("output", dt, {1, spec.os_h, spec.os_w, 8}));

    ProtoWriter opset_std;
    opset_std.StringField(1, "");
    opset_std.Int64Field(2, 17);
    ProtoWriter opset_ms;
    opset_ms.StringField(1, "com.microsoft");
    opset_ms.Int64Field(2, 1);

    ProtoWriter model;
    model.Int64Field(1, 8);
    model.SubMsg(8, opset_std);
    model.SubMsg(8, opset_ms);
    model.SubMsg(7, graph);

    std::ofstream out{out_ctx_onnx, std::ios::binary | std::ios::trunc};
    if (!out) {
        return false;
    }
    const auto& bytes = model.Bytes();
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return out.good();
}

inline QuantParams LoadQuantMeta(const fs::path& model_dir) {
    QuantParams qp{};
    std::error_code ec;
    const fs::path meta_path = model_dir / L"quant_meta.json";
    if (!fs::is_regular_file(meta_path, ec)) {
        return qp;
    }
    std::ifstream f{meta_path};
    if (!f) {
        return qp;
    }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::smatch m;
    if (std::regex_search(text, m, std::regex(R"("pass0_scale"\s*:\s*([0-9.eE+-]+))"))) {
        const float v = std::strtof(m[1].str().c_str(), nullptr);
        if (v > 1e-6f) {
            qp.pass0_scale = v;
        }
    }
    if (std::regex_search(text, m, std::regex(R"("s_out"\s*:\s*([0-9.eE+-]+))"))) {
        const float v = std::strtof(m[1].str().c_str(), nullptr);
        if (v > 1e-6f) {
            qp.s_out = v;
        }
    }
    if (std::regex_search(text, m, std::regex(R"("io_dtype"\s*:\s*"int8")"))) {
        qp.in_xor_mask = 0u;
        qp.out_xor_mask = 0u;
    }
    return qp;
}

// bak113: SNAPRYU_FSR4_PERF overrides the "NPU Performance" setting (fsr4_npu_perf)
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

} // namespace detail

class PcHexagonFsr4Runtime {
public:
    static constexpr size_t kRingSlots = 3;

    // Sync is the default: each frame waits for its own NPU result, so the post pass composes the
    // same frame's model output (blend weights, kernel, recurrent state) with that frame's inputs.
    // Async (SNAPRYU_FSR4_SYNC=0) composes a result 2-4 frames old, with no motion vectors in the
    // present path: heavy flicker. allow_sync false: the caller cannot wait (the Switch 2 DLSS pass
    // records into the game's command buffer), so it runs async whatever the setting.
    explicit PcHexagonFsr4Runtime(Tier requested_tier, bool allow_sync = true)
        : PcHexagonFsr4Runtime(requested_tier, allow_sync ? InferenceMode::Configured
                                                        : InferenceMode::Queued) {}

    PcHexagonFsr4Runtime(Tier requested_tier, InferenceMode mode)
        : m_tier{requested_tier}, m_perf_mode{detail::SelectPcHtpPerfMode()} {
        const char* sync_env = std::getenv("SNAPRYU_FSR4_SYNC");
        m_sync_mode = mode == InferenceMode::SameFrame ||
                      (mode == InferenceMode::Configured && !(sync_env && sync_env[0] == '0'));
        LOG_INFO(Render_Vulkan, "FSR4 NPU mode: {} (SNAPRYU_FSR4_SYNC={}{})",
                 m_sync_mode ? "sync, the same frame's NPU result" : "async, a result from earlier frames",
                 sync_env ? sync_env : "unset", mode == InferenceMode::Queued ? "; queued DLSS" :
                 mode == InferenceMode::SameFrame ? "; slot requires completed output" : "");
        LoadWeightsSync();
        m_worker = std::thread([this] { WorkerLoop(); });
    }

    ~PcHexagonFsr4Runtime() {
        {
            std::scoped_lock lock{m_mutex};
            m_stopping = true;
        }
        m_cv.notify_all();
        if (m_worker.joinable()) {
            m_worker.join();
        }
    }

    PcHexagonFsr4Runtime(const PcHexagonFsr4Runtime&) = delete;
    PcHexagonFsr4Runtime& operator=(const PcHexagonFsr4Runtime&) = delete;

    [[nodiscard]] Tier ActiveTier() const noexcept { return m_tier; }
    [[nodiscard]] const TierSpec& Spec() const noexcept { return GetTierSpec(m_tier); }
    [[nodiscard]] RuntimeState State() const noexcept {
        return m_state.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsSyncMode() const noexcept { return m_sync_mode; }
    // bak113: the QNN HTP performance mode this session was created with
    [[nodiscard]] const std::string& PerfMode() const noexcept { return m_perf_mode; }
    [[nodiscard]] bool HasPass0Weights() const noexcept { return !m_pass0_wb.empty(); }
    [[nodiscard]] std::span<const u8> Pass0Weights() const noexcept { return m_pass0_wb; }
    [[nodiscard]] QuantParams GetQuantParams() const noexcept {
        return {
            .pass0_scale = m_pass0_scale.load(std::memory_order_relaxed),
            .s_out = m_s_out.load(std::memory_order_relaxed),
            .in_xor_mask = m_in_xor_mask.load(std::memory_order_relaxed),
            .out_xor_mask = m_out_xor_mask.load(std::memory_order_relaxed),
        };
    }

    bool SubmitOrRun(std::span<const u8> src_in, std::span<u8> sync_dst_out) {
        if (State() != RuntimeState::Ready) {
            return false;
        }
        if (m_sync_mode) {
            std::scoped_lock lock{m_mutex};
            if (m_stopping || !m_session_ready || src_in.size() != m_in_bytes ||
                sync_dst_out.size() != m_out_bytes) {
                return false;
            }
            std::memcpy(m_ort_in_ptr, src_in.data(), m_in_bytes);
            try {
                RunSessionLocked();
            } catch (const std::exception& e) {
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                LOG_ERROR(Render_Vulkan, "FSR4 inference failed: {}", e.what());
                return false;
            }
            std::memcpy(sync_dst_out.data(), m_ort_out_ptr, m_out_bytes);
            return true;
        }

        std::unique_lock lock{m_mutex, std::try_to_lock};
        if (!lock.owns_lock() || m_stopping || src_in.size() != m_in_bytes) {
            return false;
        }
        m_pending_input.resize(m_in_bytes);
        std::memcpy(m_pending_input.data(), src_in.data(), m_in_bytes);
        m_has_pending = true;
        lock.unlock();
        m_cv.notify_one();
        return true;
    }

    bool FetchLatestOutput(u64& caller_gen, std::span<u8> dst_out) {
        const u64 latest = m_completed_gen.load(std::memory_order_acquire);
        if (latest == 0 || latest == caller_gen) {
            return false;
        }
        std::unique_lock lock{m_mutex, std::try_to_lock};
        if (!lock.owns_lock() || m_latest_output.size() != dst_out.size()) {
            return false;
        }
        std::memcpy(dst_out.data(), m_latest_output.data(), dst_out.size());
        caller_gen = m_completed_gen.load(std::memory_order_relaxed);
        return true;
    }

    [[nodiscard]] bool HasAnyCompletedOutput() const noexcept {
        return m_completed_gen.load(std::memory_order_acquire) != 0;
    }

    // bak113: where the tier comes from: SNAPRYU_FSR4_TIER, else the "FSR4 Quality" setting
    // (fsr4_quality), else Auto (output/source height). A fixed tier is followed down as well as up.
    static std::optional<Tier> FixedTier(const char** source = nullptr) {
        if (const char* env = std::getenv("SNAPRYU_FSR4_TIER"); env && *env) {
            const std::string_view v{env};
            if (source) *source = "SNAPRYU_FSR4_TIER";
            if (v == "720" || v == "720p") return Tier::P720;
            if (v == "1080" || v == "1080p") return Tier::P1080;
            if (v == "1440" || v == "1440p" || v == "qhd") return Tier::P1440;
        }
        if (source) *source = "setting FSR4 Quality";
        switch (Settings::values.fsr4_quality.GetValue()) {
        case Settings::Fsr4Quality::P720:
            return Tier::P720;
        case Settings::Fsr4Quality::P1080:
            return Tier::P1080;
        case Settings::Fsr4Quality::P1440:
            return Tier::P1440;
        default:
            break;
        }
        if (source) *source = "Auto";
        return std::nullopt;
    }

    static Tier ChooseBestAvailableTier(u32 target_height, u32 source_height = 0) {
        // Never crush >=540p Switch framebuffers down to 360p LR even in a 720p window!
        Tier ideal = Tier::P1080;
        if (target_height > 1200 || source_height > 900) {
            ideal = Tier::P1440;
        } else if (target_height <= 800 && source_height > 0 && source_height <= 450) {
            ideal = Tier::P720;
        }
        ideal = FixedTier().value_or(ideal);
        const auto available = AvailableTiers();
        if (available[static_cast<size_t>(ideal)]) return ideal;
        for (Tier cand : {Tier::P1440, Tier::P1080, Tier::P720}) {
            if (available[static_cast<size_t>(cand)]) {
                return cand;
            }
        }
        return ideal;
    }

    // bak119 (TotK's in-frame pass): the tier whose model input the scene fills 1:1 (each side equal or up to 8 pixels
    // smaller: TotK keeps heights a multiple of 8), when that tier's model is there; nullopt otherwise
    static std::optional<Tier> TierForScene(u32 scene_w, u32 scene_h) {
        for (Tier cand : {Tier::P1440, Tier::P1080, Tier::P720}) {
            const auto& sp = GetTierSpec(cand);
            if (scene_w <= sp.lr_w && sp.lr_w - scene_w <= 8 && scene_h <= sp.lr_h && sp.lr_h - scene_h <= 8 &&
                AvailableTiers()[static_cast<size_t>(cand)]) {
                return cand;
            }
        }
        return std::nullopt;
    }

private:
    static std::optional<detail::fs::path> ResolveQdqOnnxPath(const detail::fs::path& dir,
                                                              const TierSpec& spec) {
        std::error_code ec;
        const std::string tag{spec.tag};
        const std::array<detail::fs::path, 2> onnx_candidates{{
            dir / ("fsr4_" + tag + "_qdq.onnx"),
            dir / ("fsr4_" + tag + ".onnx"),
        }};
        for (const auto& p : onnx_candidates) {
            if (detail::fs::is_regular_file(p, ec)) {
                return p;
            }
        }
        return std::nullopt;
    }

    static std::optional<detail::fs::path> ResolveModelPath(const detail::fs::path& dir,
                                                            const TierSpec& spec) {
        std::error_code ec;
        const std::string tag{spec.tag};
        // Priority 1: Pre-cached ORT EPContext binary (.ctx.onnx) on NVMe SSD
        const std::array<detail::fs::path, 3> ctx_candidates{{
            dir / ("fsr4_" + tag + "_qdq.ctx.onnx"),
            dir / ("fsr4_" + tag + ".ctx.onnx"),
            dir / ("fsr4_" + tag + "_bin.ctx.onnx"),
        }};
        for (const auto& p : ctx_candidates) {
            if (detail::fs::is_regular_file(p, ec)) {
                return p;
            }
        }
        // Priority 2: QDQ ONNX graph (compiled on PC at first load and cached to .ctx.onnx)
        if (const auto onnx_p = ResolveQdqOnnxPath(dir, spec)) {
            return onnx_p;
        }
        // Priority 3: Raw QAIRT .bin context binary (auto-wrapped into .ctx.onnx)
        std::vector<detail::fs::path> bin_candidates{
            dir / ("fsr4_" + tag + ".bin"),
        };
        if (spec.tier == Tier::P1080) {
            bin_candidates.push_back(dir / "bin_cfnhwc.bin");
        }
        for (const auto& bin_p : bin_candidates) {
            if (detail::fs::is_regular_file(bin_p, ec)) {
                const auto wrapped = dir / ("fsr4_" + tag + "_bin.ctx.onnx");
                const QuantParams qp = detail::LoadQuantMeta(dir);
                const bool is_i8 = (bin_p.filename() == "bin_cfnhwc.bin") || (qp.in_xor_mask == 0u);
                if (detail::EnsureEpContextWrapperForRawBin(bin_p, wrapped, spec, is_i8)) {
                    return wrapped;
                }
            }
        }
        return std::nullopt;
    }

    // Both presentation and in-game passes check settings every frame. Cache
    // only the filesystem results so quality changes still apply immediately.
    static std::array<bool, 3> AvailableTiers() {
        using Clock = std::chrono::steady_clock;
        thread_local Clock::time_point expiry{};
        thread_local std::array<bool, 3> tiers{};
        const auto now = Clock::now();
        if (now >= expiry) {
            const auto dir = detail::FindModelDirectory();
            for (const auto tier : {Tier::P720, Tier::P1080, Tier::P1440}) {
                tiers[static_cast<size_t>(tier)] =
                    !dir || ResolveModelPath(*dir, GetTierSpec(tier)).has_value();
            }
            expiry = now + std::chrono::seconds{1};
        }
        return tiers;
    }

    void LoadWeightsSync() {
        const auto model_dir = detail::FindModelDirectory();
        if (!model_dir) {
            return;
        }
        const QuantParams qp = detail::LoadQuantMeta(*model_dir);
        m_pass0_scale.store(qp.pass0_scale, std::memory_order_relaxed);
        m_s_out.store(qp.s_out, std::memory_order_relaxed);
        m_in_xor_mask.store(qp.in_xor_mask, std::memory_order_relaxed);
        m_out_xor_mask.store(qp.out_xor_mask, std::memory_order_relaxed);

        std::error_code ec;
        const auto wb_path = *model_dir / L"pass0_wb.raw";
        if (!detail::fs::is_regular_file(wb_path, ec)) {
            return;
        }
        std::ifstream f{wb_path, std::ios::binary};
        if (!f) {
            return;
        }
        m_pass0_wb.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        if (m_pass0_wb.size() != 1056) {
            LOG_WARNING(Render_Vulkan, "FSR4 pass0_wb.raw unexpected size {} (expected 1056 bytes)",
                        m_pass0_wb.size());
            m_pass0_wb.clear();
        }
    }

    void RunSessionLocked() {
        m_session->Run(Ort::RunOptions{nullptr}, m_input_names_c.data(), m_inputs.data(),
                       m_inputs.size(), m_output_names_c.data(), m_outputs.data(),
                       m_outputs.size());
    }

    static std::unique_ptr<Ort::Session> CreateQnnSession(Ort::Env& env,
                                                          const detail::fs::path& model_path,
                                                          const detail::fs::path& model_dir,
                                                          const TierSpec& spec,
                                                          const std::string& perf_mode) {
        auto make_opts = [&](bool enable_ctx_dump) {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            if (enable_ctx_dump) {
                const auto cache_path =
                    model_dir / (std::string{"fsr4_"} + spec.tag + "_qdq.ctx.onnx");
                const std::string cache_utf8 = detail::PathToUtf8(cache_path);
                opts.AddConfigEntry("ep.context_enable", "1");
                opts.AddConfigEntry("ep.context_embed_mode", "0");
                opts.AddConfigEntry("ep.context_file_path", cache_utf8.c_str());
            }
            // Bare "QnnHtp.dll" resolves via AddDllDirectory (safe on non-ASCII Windows paths)
            opts.AppendExecutionProvider(
                "QNN",
                {
                    {"backend_path", "QnnHtp.dll"},
                    {"htp_performance_mode", perf_mode},
                    {"rpc_control_latency", "100"},
                    {"vtcm_mb", "8"},
                    {"htp_graph_finalization_optimization_mode", "3"},
                    {"enable_htp_fp16_precision", "1"},
                    {"offload_graph_io_quantization", "0"},
                    {"enable_htp_shared_memory_allocator", "1"},
                    {"profiling_level", "off"},
                });
            return opts;
        };

        const std::string model_utf8 = detail::PathToUtf8(model_path);
        const bool is_ctx = model_utf8.find(".ctx.onnx") != std::string::npos;
        try {
            auto opts = make_opts(!is_ctx);
            return std::make_unique<Ort::Session>(env, model_path.c_str(), opts);
        } catch (const std::exception& first_err) {
            // If a pre-cached .ctx.onnx came from a different Hexagon SKU (e.g. V73 -> V81),
            // purge the stale cache and recompile cleanly from fsr4_<tag>_qdq.onnx!
            const auto qdq_fallback = ResolveQdqOnnxPath(model_dir, spec);
            if (!is_ctx || !qdq_fallback) {
                throw;
            }
            LOG_WARNING(Render_Vulkan,
                        "FSR4 cached EPContext {} incompatible with current Hexagon HTP ({}); "
                        "recompiling from {}...",
                        detail::PathToUtf8(model_path.filename()), first_err.what(),
                        detail::PathToUtf8(qdq_fallback->filename()));
            std::error_code ec;
            detail::fs::remove(model_path, ec);
            const std::string prefix = std::string{"fsr4_"} + spec.tag + "_qdq.ctx";
            for (const auto& entry : detail::fs::directory_iterator(model_dir, ec)) {
                const std::string fn = detail::PathToUtf8(entry.path().filename());
                if (fn.find(prefix) == 0) {
                    detail::fs::remove(entry.path(), ec);
                }
            }
            auto opts = make_opts(true);
            return std::make_unique<Ort::Session>(env, qdq_fallback->c_str(), opts);
        }
    }

    void WorkerLoop() noexcept {
        try {
            const auto model_dir = detail::FindModelDirectory();
            const auto runtime_dir = detail::FindRuntimeDirectory();
            if (!model_dir || !runtime_dir || m_pass0_wb.empty()) {
                static std::atomic<bool> logged_missing{false};
                if (!logged_missing.exchange(true, std::memory_order_relaxed)) {
                    LOG_WARNING(
                        Render_Vulkan,
                        "FSR4 NPU artifacts not found (model_dir={}, runtime_dir={}). "
                        "Run tools/fsr4_npu/build_fsr4_pc.py to generate PC Hexagon HTP models; "
                        "using GPU FP32 spatial+RCAS fallback.",
                        model_dir ? detail::PathToUtf8(*model_dir) : "<missing npu/fsr4>",
                        runtime_dir ? detail::PathToUtf8(*runtime_dir) : "<missing npu/runtime>");
                }
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                return;
            }

            const TierSpec& spec = Spec();
            const auto model_path = ResolveModelPath(*model_dir, spec);
            if (!model_path) {
                LOG_WARNING(Render_Vulkan,
                            "FSR4 NPU model for tier {} ({}x{} -> {}x{}) not found in {}; "
                            "using GPU FP32 spatial+RCAS fallback.",
                            spec.tag, spec.lr_w, spec.lr_h, spec.os_w, spec.os_h,
                            detail::PathToUtf8(*model_dir));
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                return;
            }

            std::string err;
            if (!detail::EnsureOrtInitialized(*runtime_dir, err)) {
                LOG_WARNING(Render_Vulkan, "FSR4 NPU runtime unavailable: {}", err);
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                return;
            }

            auto& shared = detail::GetSharedOrtRuntime();
            const std::string perf_mode = m_perf_mode;
            const auto t_load = std::chrono::steady_clock::now();
            m_session = CreateQnnSession(*shared.env, *model_path, *model_dir, spec, perf_mode);

            bool using_shared_mem = false;
            try {
                m_mem_info = std::make_unique<Ort::MemoryInfo>(
                    "QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeDefault);
                m_allocator = std::make_unique<Ort::Allocator>(*m_session, *m_mem_info);
                using_shared_mem = true;
            } catch (...) {
                m_mem_info = std::make_unique<Ort::MemoryInfo>(
                    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
                m_allocator = std::make_unique<Ort::Allocator>(*m_session, *m_mem_info);
            }

            Ort::AllocatorWithDefaultOptions default_alloc;
            if (m_session->GetInputCount() < 1 || m_session->GetOutputCount() < 1) {
                throw std::runtime_error("FSR4 ONNX session must have >=1 input and >=1 output");
            }

            {
                auto in_name = m_session->GetInputNameAllocated(0, default_alloc);
                m_input_name = in_name.get();
                // The TypeInfo must outlive in_ti: GetTensorTypeAndShapeInfo() returns a non-owning
                // view into it (onnxruntime_cxx_api.h ConstTensorTypeAndShapeInfo). Taken from a
                // temporary, in_ti pointed at freed memory: a garbage element type ("input tensor must
                // be UINT8 or INT8"), garbage shapes (std::bad_alloc) and access violations in memcpy.
                const auto in_type = m_session->GetInputTypeInfo(0);
                auto in_ti = in_type.GetTensorTypeAndShapeInfo();
                auto in_shape = in_ti.GetShape();
                const auto in_dt = in_ti.GetElementType();
                if (in_dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 &&
                    in_dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
                    throw std::runtime_error("FSR4 NPU input tensor must be UINT8 or INT8");
                }
                m_in_xor_mask.store(
                    in_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? 0x80808080u : 0u,
                    std::memory_order_relaxed);
                m_in_bytes = in_ti.GetElementCount();
                if (m_in_bytes != static_cast<size_t>(spec.lr_w) * spec.lr_h * 16) {
                    throw std::runtime_error("FSR4 NPU input byte size mismatch for selected tier");
                }
                m_allocations.emplace_back(m_allocator->GetAllocation(m_in_bytes));
                m_ort_in_ptr = static_cast<u8*>(m_allocations.back().get());
                std::memset(m_ort_in_ptr, in_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? 0x80 : 0,
                            m_in_bytes);
                m_inputs.push_back(Ort::Value::CreateTensor(
                    *m_mem_info, m_ort_in_ptr, m_in_bytes, in_shape.data(), in_shape.size(), in_dt));
                m_input_names_c.push_back(m_input_name.c_str());
            }

            {
                auto out_name = m_session->GetOutputNameAllocated(0, default_alloc);
                m_output_name = out_name.get();
                const auto out_type = m_session->GetOutputTypeInfo(0);   // (outlives out_ti, as above)
                auto out_ti = out_type.GetTensorTypeAndShapeInfo();
                auto out_shape = out_ti.GetShape();
                const auto out_dt = out_ti.GetElementType();
                if (out_dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 &&
                    out_dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
                    throw std::runtime_error("FSR4 NPU output tensor must be UINT8 or INT8");
                }
                m_out_xor_mask.store(
                    out_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? 0x80808080u : 0u,
                    std::memory_order_relaxed);
                m_out_bytes = out_ti.GetElementCount();
                if (m_out_bytes != static_cast<size_t>(spec.os_w) * spec.os_h * 8) {
                    throw std::runtime_error("FSR4 NPU output byte size mismatch for selected tier");
                }
                m_allocations.emplace_back(m_allocator->GetAllocation(m_out_bytes));
                m_ort_out_ptr = static_cast<u8*>(m_allocations.back().get());
                std::memset(m_ort_out_ptr, 0, m_out_bytes);
                m_outputs.push_back(Ort::Value::CreateTensor(*m_mem_info, m_ort_out_ptr, m_out_bytes,
                                                             out_shape.data(), out_shape.size(),
                                                             out_dt));
                m_output_names_c.push_back(m_output_name.c_str());
            }

            // Warm up Hexagon HTP twice before publishing Ready
            RunSessionLocked();
            const auto t_warm = std::chrono::steady_clock::now();
            RunSessionLocked();
            const double warm_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm)
                    .count();
            const double init_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load)
                    .count();

            {
                std::scoped_lock lock{m_mutex};
                if (m_stopping) {
                    return;
                }
                m_latest_output.resize(m_out_bytes);
                m_session_ready = true;
                m_state.store(RuntimeState::Ready, std::memory_order_release);
            }
            LOG_INFO(Render_Vulkan,
                     "FSR4 NPU Ready [PC {} {}x{}->{}x{}]: model={}, perf={}, shared_mem={}, "
                     "mode={}, init={:.1f}ms, htp_exec={:.2f}ms",
                     spec.tag, spec.lr_w, spec.lr_h, spec.os_w, spec.os_h,
                     detail::PathToUtf8(model_path->filename()), perf_mode,
                     using_shared_mem ? "yes" : "no", m_sync_mode ? "sync" : "async", init_ms,
                     warm_ms);

            if (m_sync_mode) {
                return;
            }

            std::vector<u8> work_in(m_in_bytes);
            u64 stat_count = 0;
            double stat_sum_ms = 0.0;
            for (;;) {
                {
                    std::unique_lock lock{m_mutex};
                    m_cv.wait(lock, [this] { return m_stopping || m_has_pending; });
                    if (m_stopping) {
                        return;
                    }
                    std::memcpy(work_in.data(), m_pending_input.data(), m_in_bytes);
                    m_has_pending = false;
                }

                const auto t_run = std::chrono::steady_clock::now();
                std::memcpy(m_ort_in_ptr, work_in.data(), m_in_bytes);
                RunSessionLocked();
                const double exec_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              t_run)
                        .count();

                u64 gen = 0;
                {
                    std::scoped_lock lock{m_mutex};
                    if (m_stopping) {
                        return;
                    }
                    std::memcpy(m_latest_output.data(), m_ort_out_ptr, m_out_bytes);
                    gen = m_completed_gen.fetch_add(1, std::memory_order_release) + 1;
                }

                stat_sum_ms += exec_ms;
                if (++stat_count >= 300) {
                    LOG_INFO(Render_Vulkan,
                             "FSR4_NPU_STATS tier={} inferences={} avg_htp_ms={:.2f} last_ms={:.2f}",
                             spec.tag, gen, stat_sum_ms / static_cast<double>(stat_count), exec_ms);
                    stat_count = 0;
                    stat_sum_ms = 0.0;
                }
            }
        } catch (const std::exception& e) {
            LOG_ERROR(Render_Vulkan, "FSR4 NPU worker failed: {}", e.what());
            m_state.store(RuntimeState::Unavailable, std::memory_order_release);
        } catch (...) {
            LOG_ERROR(Render_Vulkan, "FSR4 NPU worker failed with unknown error");
            m_state.store(RuntimeState::Unavailable, std::memory_order_release);
        }
    }

    Tier m_tier;
    bool m_sync_mode{false};
    std::string m_perf_mode;
    std::atomic<RuntimeState> m_state{RuntimeState::Warming};
    std::atomic<float> m_pass0_scale{0.014884727f};
    std::atomic<float> m_s_out{0.303211570f};
    std::atomic<u32> m_in_xor_mask{0x80808080u};
    std::atomic<u32> m_out_xor_mask{0x80808080u};
    std::vector<u8> m_pass0_wb;

    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_stopping{false};
    bool m_session_ready{false};
    bool m_has_pending{false};
    std::vector<u8> m_pending_input;
    std::vector<u8> m_latest_output;
    std::atomic<u64> m_completed_gen{0};

    // Ordered for clean reverse destruction (tensors -> allocator -> session)
    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::MemoryInfo> m_mem_info;
    std::unique_ptr<Ort::Allocator> m_allocator;
    std::vector<Ort::MemoryAllocation> m_allocations;
    std::string m_input_name;
    std::string m_output_name;
    std::vector<const char*> m_input_names_c;
    std::vector<const char*> m_output_names_c;
    std::vector<Ort::Value> m_inputs;
    std::vector<Ort::Value> m_outputs;
    u8* m_ort_in_ptr{nullptr};
    u8* m_ort_out_ptr{nullptr};
    size_t m_in_bytes{0};
    size_t m_out_bytes{0};
    std::thread m_worker;
};

#else // !_WIN32

class PcHexagonFsr4Runtime {
public:
    explicit PcHexagonFsr4Runtime(Tier tier, bool = true) : m_tier{tier} {}
    PcHexagonFsr4Runtime(Tier tier, InferenceMode) : m_tier{tier} {}
    [[nodiscard]] Tier ActiveTier() const noexcept { return m_tier; }
    [[nodiscard]] const TierSpec& Spec() const noexcept { return GetTierSpec(m_tier); }
    [[nodiscard]] RuntimeState State() const noexcept { return RuntimeState::Unavailable; }
    [[nodiscard]] bool IsSyncMode() const noexcept { return false; }
    [[nodiscard]] bool HasPass0Weights() const noexcept { return false; }
    [[nodiscard]] std::span<const u8> Pass0Weights() const noexcept { return {}; }
    [[nodiscard]] QuantParams GetQuantParams() const noexcept { return {}; }
    bool SubmitOrRun(std::span<const u8>, std::span<u8>) { return false; }
    bool FetchLatestOutput(u64&, std::span<u8>) { return false; }
    [[nodiscard]] bool HasAnyCompletedOutput() const noexcept { return false; }
    static std::optional<Tier> TierForScene(u32, u32) { return std::nullopt; }   // bak119
    static Tier ChooseBestAvailableTier(u32 target_height, u32 source_height = 0) {
        if (target_height > 1200 || source_height > 900) return Tier::P1440;
        if (target_height <= 800 && source_height > 0 && source_height <= 450) return Tier::P720;
        return Tier::P1080;
    }

private:
    Tier m_tier;
};

#endif // _WIN32

} // namespace Vulkan::Fsr4Detail
