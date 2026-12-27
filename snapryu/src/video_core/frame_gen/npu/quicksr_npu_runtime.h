// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// In-process Qualcomm Hexagon NPU QuickSRNet (Small / Medium INT8 QAT, BSD-3-Clause) runtime.
// Features:
//   - Zero-setup Windows ML QNN EP auto-discovery (via winml_qnn_runtime.h) + local fallback
//   - Zero-Python dynamic resolution specialization + SHA-256 embedded QNN context cache
//   - Strict 100% QNNExecutionProvider proof via ORT Chrome Trace profiling on load
//   - 3-slot pre-bound ORT IoBinding ring directly onto Vulkan UMA host-mapped buffers (zero memcpy)

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "video_core/frame_gen/npu/quicksr_graph_cache.h"
#include "video_core/frame_gen/npu/winml_qnn_runtime.h"

namespace Vulkan::QuickSrDetail {

enum class Preset : u32 {
    Sharp = 0,   // QuickSRNet-Small INT8 (fast 3-layer, ~2.7 ms @ 720p->1440p)
    Quality = 1, // QuickSRNet-Medium INT8 (deep 6-layer, ~3.5 ms @ 720p->1440p)
};

enum class RuntimeState : u32 {
    Warming = 0,
    Ready = 1,
    Unavailable = 2,
};

inline const char* PresetTag(Preset p) noexcept {
    return p == Preset::Quality ? "quality" : "sharp";
}

inline const wchar_t* PresetModelFilename(Preset p) noexcept {
    return p == Preset::Quality ? L"quicksrnet-medium-rgb-x2-int8.onnx"
                                : L"quicksrnet-small-rgb-x2-int8.onnx";
}

#ifdef _WIN32

namespace detail {

inline std::optional<std::filesystem::path> FindQuickSrModelFile(Preset preset) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const wchar_t* fname = PresetModelFilename(preset);

    if (const auto env_dir = NpuShared::detail::GetEnvPath(L"SNAPRYU_QUICKSR_MODEL_DIR");
        !env_dir.empty()) {
        if (fs::is_regular_file(env_dir / fname, ec)) {
            return env_dir / fname;
        }
    }

    const fs::path exe = NpuShared::ExecutableDir();
    const fs::path user_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir);
    const std::array<fs::path, 6> candidates{{
        exe / L"npu" / L"models" / fname,
        exe / L"models" / fname,
        user_dir / "npu" / "models" / fname,
        user_dir / "models" / fname,
        exe / L"npu" / fname,
        exe / fname,
    }};
    for (const auto& c : candidates) {
        if (!c.empty() && fs::is_regular_file(c, ec)) {
            return c;
        }
    }
    return std::nullopt;
}

inline std::filesystem::path QuickSrCacheDir() {
    std::error_code ec;
    auto base = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "npu_qnn";
    std::filesystem::create_directories(base, ec);
    return base;
}

inline std::string ExtractJsonStringField(std::string_view obj, std::string_view key) {
    std::string quoted_key;
    quoted_key.reserve(key.size() + 2);
    quoted_key.push_back('"');
    quoted_key.append(key);
    quoted_key.push_back('"');
    size_t pos = 0;
    while (true) {
        const auto kpos = obj.find(quoted_key, pos);
        if (kpos == std::string_view::npos) {
            return {};
        }
        size_t cur = kpos + quoted_key.size();
        while (cur < obj.size() &&
               (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\r' || obj[cur] == '\n')) {
            ++cur;
        }
        if (cur >= obj.size() || obj[cur] != ':') {
            pos = kpos + quoted_key.size();
            continue;
        }
        ++cur;
        while (cur < obj.size() &&
               (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\r' || obj[cur] == '\n')) {
            ++cur;
        }
        if (cur >= obj.size() || obj[cur] != '"') {
            pos = cur;
            continue;
        }
        ++cur;
        const size_t val_start = cur;
        while (cur < obj.size() && obj[cur] != '"') {
            if (obj[cur] == '\\' && cur + 1 < obj.size()) {
                cur += 2;
            } else {
                ++cur;
            }
        }
        if (cur <= obj.size()) {
            return std::string(obj.substr(val_start, cur - val_start));
        }
        return {};
    }
}

inline std::map<std::string, int> ParseOrtProfileProviders(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open ORT profile trace");
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string json = ss.str();

    std::map<std::string, int> counts;
    const size_t n = json.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && json[i] != '{') {
            ++i;
        }
        if (i >= n) {
            break;
        }
        const size_t obj_start = i;
        int depth = 0;
        bool in_str = false;
        while (i < n) {
            const char c = json[i++];
            if (in_str) {
                if (c == '\\' && i < n) {
                    ++i;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') {
                    in_str = true;
                } else if (c == '{') {
                    ++depth;
                } else if (c == '}') {
                    if (--depth == 0) {
                        break;
                    }
                }
            }
        }
        const std::string_view obj(json.data() + obj_start, i - obj_start);
        if (ExtractJsonStringField(obj, "cat") != "Node") {
            continue;
        }
        const std::string prov = ExtractJsonStringField(obj, "provider");
        if (!prov.empty()) {
            counts[prov] += 1;
        }
    }
    return counts;
}

} // namespace detail

class PcHexagonQuickSrRuntime {
public:
    static constexpr size_t kBindingSlots = 3;

    PcHexagonQuickSrRuntime(Preset preset, u32 lr_w, u32 lr_h, bool oot_shared = false)
        : m_preset{preset}, m_oot_shared{oot_shared && preset == Preset::Sharp},
          m_lr_w{lr_w}, m_lr_h{lr_h}, m_hr_w{lr_w * 2}, m_hr_h{lr_h * 2},
          m_in_bytes{static_cast<size_t>(lr_w) * lr_h * 3},
          m_out_bytes{static_cast<size_t>(m_hr_w) * m_hr_h * 3},
          m_perf_mode{NpuShared::SelectPcHtpPerfMode()} {
        m_in_shape = {1, static_cast<int64_t>(m_lr_h), static_cast<int64_t>(m_lr_w), 3};
        m_out_shape = {1, static_cast<int64_t>(m_hr_h), static_cast<int64_t>(m_hr_w), 3};
        m_init_thread = std::thread([this] { InitWorker(); });
    }

    ~PcHexagonQuickSrRuntime() {
        m_stopping.store(true, std::memory_order_release);
        if (m_init_thread.joinable()) {
            m_init_thread.join();
        }
        std::scoped_lock lock{m_run_mutex};
        ReleaseOrtResources();
    }

    PcHexagonQuickSrRuntime(const PcHexagonQuickSrRuntime&) = delete;
    PcHexagonQuickSrRuntime& operator=(const PcHexagonQuickSrRuntime&) = delete;

    [[nodiscard]] Preset ActivePreset() const noexcept { return m_preset; }
    [[nodiscard]] u32 InputWidth() const noexcept { return m_lr_w; }
    [[nodiscard]] u32 InputHeight() const noexcept { return m_lr_h; }
    [[nodiscard]] u32 OutputWidth() const noexcept { return m_hr_w; }
    [[nodiscard]] u32 OutputHeight() const noexcept { return m_hr_h; }
    [[nodiscard]] size_t InputBytes() const noexcept { return m_in_bytes; }
    [[nodiscard]] size_t OutputBytes() const noexcept { return m_out_bytes; }
    [[nodiscard]] const std::string& PerfMode() const noexcept { return m_perf_mode; }
    [[nodiscard]] RuntimeState State() const noexcept {
        return m_state.load(std::memory_order_acquire);
    }

    // Shared allocations belong to the session. The Vulkan imports are released
    // before this runtime is destroyed. Never pass an ordinary CPU allocation
    // to QNN with the QnnHtpShared memory tag.
    u8* AllocateOotTensor(size_t index, size_t bytes) {
        if (!m_oot_shared || State() != RuntimeState::Ready ||
            index >= m_shared_ptrs.size() || !bytes || m_shared_ptrs[index]) return nullptr;
        if (!m_htp_alloc) {
            NpuShared::CheckOrtStatus(m_api, m_api->CreateMemoryInfo(
                "QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeDefault, &m_htp_info),
                "CreateMemoryInfo(QnnHtpShared)");
            NpuShared::CheckOrtStatus(m_api, m_api->CreateAllocator(m_session, m_htp_info, &m_htp_alloc),
                                     "CreateAllocator(QnnHtpShared)");
            int different = 1;
            const auto* actual = m_htp_alloc->Info(m_htp_alloc);
            NpuShared::CheckOrtStatus(m_api, m_api->CompareMemoryInfo(actual, m_htp_info, &different),
                                     "CompareMemoryInfo(HTP)");
            if (different || m_api->MemoryInfoGetDeviceMemType(actual) != OrtDeviceMemoryType_HOST_ACCESSIBLE)
                return nullptr;
        }
        void* ptr{};
        NpuShared::CheckOrtStatus(m_api, m_api->AllocatorAlloc(m_htp_alloc, bytes, &ptr),
                                 "AllocatorAlloc(HTP)");
        return m_shared_ptrs[index] = static_cast<u8*>(ptr);
    }

    void DropOotAllocations() noexcept {
        if (m_htp_alloc) {
            for (auto& p : m_shared_ptrs) {
                if (p) {
                    if (auto* err = m_api->AllocatorFree(m_htp_alloc, p)) m_api->ReleaseStatus(err);
                    p = nullptr;
                }
            }
            m_api->ReleaseAllocator(m_htp_alloc);
            m_htp_alloc = nullptr;
        }
        if (m_htp_info) {
            m_api->ReleaseMemoryInfo(m_htp_info);
            m_htp_info = nullptr;
        }
    }

    // Regular sessions retain the original CPU IoBinding path over
    // Vulkan UMA host-mapped buffers (`in_rgb` and `out_rgb`).
    bool RunInto(const u8* in_rgb, size_t in_bytes, u8* out_rgb, size_t out_bytes) noexcept {
        if (State() != RuntimeState::Ready || !in_rgb || !out_rgb || in_bytes < m_in_bytes ||
            out_bytes < m_out_bytes) {
            return false;
        }
        std::scoped_lock lock{m_run_mutex};
        if (m_stopping.load(std::memory_order_relaxed) || !m_session || !m_api) {
            return false;
        }
        try {
            const bool shared = m_htp_alloc && m_oot_shared;
            if (shared) {
                size_t i = 0;
                while (i < kBindingSlots && m_shared_ptrs[i*2] != in_rgb) ++i;
                if (i == kBindingSlots || m_shared_ptrs[i*2+1] != out_rgb) return false;
            }
            const OrtMemoryInfo* tensor_memory = shared ? m_htp_info : m_cpu_mem_info;
            BindingSlot* matched = nullptr;
            for (size_t i = 0; i < kBindingSlots; ++i) {
                if (m_slots[i].in_ptr == in_rgb && m_slots[i].out_ptr == out_rgb) {
                    matched = &m_slots[i];
                    break;
                }
            }
            if (!matched) {
                size_t idx = kBindingSlots;
                for (size_t i = 0; i < kBindingSlots; ++i) {
                    if (m_slots[i].in_ptr == nullptr) {
                        idx = i;
                        break;
                    }
                }
                if (idx == kBindingSlots) {
                    idx = m_next_evict;
                    m_next_evict = (m_next_evict + 1) % kBindingSlots;
                }
                matched = &m_slots[idx];

                if (matched->in_ptr != in_rgb) {
                    if (matched->in_val) {
                        m_api->ReleaseValue(matched->in_val);
                        matched->in_val = nullptr;
                    }
                    NpuShared::CheckOrtStatus(
                        m_api,
                        m_api->CreateTensorWithDataAsOrtValue(
                            tensor_memory, const_cast<u8*>(in_rgb), m_in_bytes, m_in_shape.data(),
                            4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &matched->in_val),
                        "CreateTensorWithDataAsOrtValue(in)");
                    if (!shared) {
                        NpuShared::CheckOrtStatus(
                            m_api,
                            m_api->BindInput(matched->binding, m_input_name.c_str(), matched->in_val),
                            "BindInput");
                    }
                    matched->in_ptr = in_rgb;
                }
                if (matched->out_ptr != out_rgb) {
                    if (matched->out_val) {
                        m_api->ReleaseValue(matched->out_val);
                        matched->out_val = nullptr;
                    }
                    NpuShared::CheckOrtStatus(
                        m_api,
                        m_api->CreateTensorWithDataAsOrtValue(
                            tensor_memory, out_rgb, m_out_bytes, m_out_shape.data(), 4,
                            ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &matched->out_val),
                        "CreateTensorWithDataAsOrtValue(out)");
                    if (!shared) {
                        NpuShared::CheckOrtStatus(
                            m_api,
                            m_api->BindOutput(matched->binding, m_output_name.c_str(),
                                              matched->out_val),
                            "BindOutput");
                    }
                    matched->out_ptr = out_rgb;
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            if (shared) {
                // Persist the tensor descriptors, not an IoBinding snapshot of the
                // first frame. Reusing a binding with FastRPC memory returned stale
                // input on ORT 1.24.4. Run consumes this slot's current OrtValues.
                const char* input[] = {m_input_name.c_str()};
                const char* output[] = {m_output_name.c_str()};
                OrtValue* result = matched->out_val;
                NpuShared::CheckOrtStatus(m_api, m_api->Run(m_session, m_run_opts, input,
                    &matched->in_val, 1, output, 1, &result), "Run(HTP shared)");
                if (result != matched->out_val) {
                    if (result) m_api->ReleaseValue(result);
                    throw std::runtime_error("Shared output was replaced");
                }
            } else {
                NpuShared::CheckOrtStatus(
                    m_api, m_api->RunWithBinding(m_session, m_run_opts, matched->binding),
                    "RunWithBinding");
            }
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();

            m_stat_sum_ms += ms;
            ++m_total_runs;
            if (++m_stat_count >= 300) {
                LOG_INFO(Render_Vulkan,
                         "QUICKSR_NPU_STATS preset={} {}x{}->{}x{} runs={} avg_htp_ms={:.2f} "
                         "last_ms={:.2f}",
                         PresetTag(m_preset), m_lr_w, m_lr_h, m_hr_w, m_hr_h, m_total_runs,
                         m_stat_sum_ms / static_cast<double>(m_stat_count), ms);
                m_stat_sum_ms = 0.0;
                m_stat_count = 0;
            }
            return true;
        } catch (const std::exception& e) {
            LOG_ERROR(Render_Vulkan, "QuickSR NPU inference failed: {}", e.what());
            m_state.store(RuntimeState::Unavailable, std::memory_order_release);
            return false;
        }
    }

private:
    struct BindingSlot {
        OrtIoBinding* binding{nullptr};
        OrtValue* in_val{nullptr};
        OrtValue* out_val{nullptr};
        const u8* in_ptr{nullptr};
        u8* out_ptr{nullptr};
    };

    void ReleaseOrtResources() noexcept {
        if (!m_api) {
            return;
        }
        for (auto& s : m_slots) {
            if (s.in_val) {
                m_api->ReleaseValue(s.in_val);
                s.in_val = nullptr;
            }
            if (s.out_val) {
                m_api->ReleaseValue(s.out_val);
                s.out_val = nullptr;
            }
            if (s.binding) {
                m_api->ReleaseIoBinding(s.binding);
                s.binding = nullptr;
            }
            s.in_ptr = nullptr;
            s.out_ptr = nullptr;
        }
        DropOotAllocations();
        if (m_run_opts) {
            m_api->ReleaseRunOptions(m_run_opts);
            m_run_opts = nullptr;
        }
        if (m_cpu_mem_info) {
            m_api->ReleaseMemoryInfo(m_cpu_mem_info);
            m_cpu_mem_info = nullptr;
        }
        if (m_session) {
            m_api->ReleaseSession(m_session);
            m_session = nullptr;
        }
    }

    void CreateVerifiedSession(const SpecializedGraphInfo& spec, const std::string& ctx_key,
                               const std::filesystem::path& cache_dir, bool allow_cache, int tier,
                               bool& out_cache_hit, double& out_proof_ms) {
        namespace fs = std::filesystem;
        auto& shared = NpuShared::GetSharedRuntime();
        m_api = shared.api;

        const fs::path qnn_dir = cache_dir / "qnn";
        std::error_code ec;
        fs::create_directories(qnn_dir, ec);

        const fs::path ctx_path = qnn_dir / (ctx_key + ".onnx");
        const fs::path ctx_hash_path = qnn_dir / (ctx_key + ".sha256");
        const fs::path pending_path =
            qnn_dir / (ctx_key + "." + detail::RandomHexSuffix() + ".pending.onnx");

        bool use_cached = false;
        if (allow_cache && fs::is_regular_file(ctx_path, ec) &&
            fs::is_regular_file(ctx_hash_path, ec)) {
            std::ifstream ifs(ctx_hash_path);
            std::string saved;
            std::getline(ifs, saved);
            while (!saved.empty() && (saved.back() == '\r' || saved.back() == '\n')) {
                saved.pop_back();
            }
            if (!saved.empty() && saved == Sha256File(ctx_path)) {
                use_cached = true;
            }
        }
        out_cache_hit = use_cached;

        Ort::SessionOptions opts;
        NpuShared::QnnSessionConfig qcfg{
            .perf_mode = m_perf_mode,
            .enable_fp16 = !spec.quantized,
            .enable_shared_mem = m_oot_shared,
            .disable_io_quant_offload = false,
        };
        NpuShared::ConfigureQnnSessionOptions(opts, qcfg, tier);

        const fs::path load_path = use_cached ? ctx_path : spec.onnx_path;
        if (!use_cached) {
            opts.AddConfigEntry("ep.context_enable", "1");
            opts.AddConfigEntry("ep.context_embed_mode", "1");
            const std::string pending_u8 = NpuShared::PathToUtf8(pending_path);
            opts.AddConfigEntry("ep.context_file_path", pending_u8.c_str());
        }

        const fs::path temp_dir =
            fs::temp_directory_path(ec) / ("snapryu-qsr-proof-" + detail::RandomHexSuffix());
        fs::create_directories(temp_dir, ec);
        struct CleanupGuard {
            fs::path dir;
            fs::path pending;
            ~CleanupGuard() {
                std::error_code e;
                fs::remove_all(dir, e);
                fs::remove(pending, e);
            }
        } guard{temp_dir, pending_path};

        const fs::path prof_prefix = temp_dir / L"ort";
        NpuShared::CheckOrtStatus(
            m_api,
            m_api->EnableProfiling(static_cast<OrtSessionOptions*>(opts), prof_prefix.c_str()),
            "EnableProfiling");

        NpuShared::CheckOrtStatus(
            m_api,
            m_api->CreateSession(static_cast<OrtEnv*>(*shared.env), load_path.c_str(),
                                 static_cast<OrtSessionOptions*>(opts), &m_session),
            "CreateSession(QuickSR QNN HTP)");

        OrtAllocator* allocator = nullptr;
        NpuShared::CheckOrtStatus(m_api, m_api->GetAllocatorWithDefaultOptions(&allocator),
                                  "GetAllocatorWithDefaultOptions");

        size_t num_in = 0, num_out = 0;
        NpuShared::CheckOrtStatus(m_api, m_api->SessionGetInputCount(m_session, &num_in),
                                  "SessionGetInputCount");
        NpuShared::CheckOrtStatus(m_api, m_api->SessionGetOutputCount(m_session, &num_out),
                                  "SessionGetOutputCount");
        if (num_in != 1 || num_out != 1) {
            throw std::runtime_error("Expected 1 input and 1 output on compiled QuickSR session");
        }

        char* in_name_ptr = nullptr;
        char* out_name_ptr = nullptr;
        NpuShared::CheckOrtStatus(m_api, m_api->SessionGetInputName(m_session, 0, allocator, &in_name_ptr),
                                  "SessionGetInputName");
        NpuShared::CheckOrtStatus(
            m_api, m_api->SessionGetOutputName(m_session, 0, allocator, &out_name_ptr),
            "SessionGetOutputName");
        m_input_name = in_name_ptr;
        m_output_name = out_name_ptr;
        (void)m_api->AllocatorFree(allocator, in_name_ptr);
        (void)m_api->AllocatorFree(allocator, out_name_ptr);

        // Strict 1-frame proof inference + ORT Chrome Trace verification (zero CPU fallback).
        OrtMemoryInfo* mem = nullptr;
        NpuShared::CheckOrtStatus(
            m_api, m_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem),
            "CreateCpuMemoryInfo(proof)");
        std::vector<u8> proof_in(m_in_bytes, 128);
        std::vector<u8> proof_out(m_out_bytes, 0);
        OrtValue* in_val = nullptr;
        OrtValue* out_val = nullptr;
        struct ProofGuard {
            const OrtApi* api;
            OrtValue* iv;
            OrtValue* ov;
            OrtMemoryInfo* mi;
            ~ProofGuard() {
                if (iv) api->ReleaseValue(iv);
                if (ov) api->ReleaseValue(ov);
                if (mi) api->ReleaseMemoryInfo(mi);
            }
        } pguard{m_api, nullptr, nullptr, mem};

        NpuShared::CheckOrtStatus(
            m_api,
            m_api->CreateTensorWithDataAsOrtValue(mem, proof_in.data(), proof_in.size(),
                                                  m_in_shape.data(), 4,
                                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &in_val),
            "CreateTensor(proof_in)");
        pguard.iv = in_val;
        NpuShared::CheckOrtStatus(
            m_api,
            m_api->CreateTensorWithDataAsOrtValue(mem, proof_out.data(), proof_out.size(),
                                                  m_out_shape.data(), 4,
                                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &out_val),
            "CreateTensor(proof_out)");
        pguard.ov = out_val;

        const char* in_names[] = {m_input_name.c_str()};
        const char* out_names[] = {m_output_name.c_str()};
        const auto t_proof = std::chrono::steady_clock::now();
        NpuShared::CheckOrtStatus(
            m_api, m_api->Run(m_session, nullptr, in_names, &in_val, 1, out_names, 1, &out_val),
            "Proof Run(QuickSR QNN HTP)");
        out_proof_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_proof)
                .count();

        char* prof_raw = nullptr;
        NpuShared::CheckOrtStatus(m_api, m_api->SessionEndProfiling(m_session, allocator, &prof_raw),
                                  "SessionEndProfiling");
        const std::string prof_str = prof_raw ? prof_raw : "";
        if (prof_raw) {
            (void)m_api->AllocatorFree(allocator, prof_raw);
        }

        const auto counts = detail::ParseOrtProfileProviders(fs::path{prof_str});
        const auto qnn_it = counts.find("QNNExecutionProvider");
        if (qnn_it == counts.end() || qnn_it->second <= 0) {
            throw std::runtime_error("Strict NPU proof failed: zero QNNExecutionProvider kernels");
        }
        for (const auto& [prov, cnt] : counts) {
            if (prov != "QNNExecutionProvider") {
                throw std::runtime_error("Strict NPU proof rejected CPU/partial fallback: " + prov);
            }
        }

        if (!use_cached && fs::is_regular_file(pending_path, ec)) {
            const std::string digest = Sha256File(pending_path);
            fs::remove(ctx_path, ec);
            fs::rename(pending_path, ctx_path, ec);
            if (!ec) {
                const fs::path tmp_hash =
                    qnn_dir / (ctx_key + "." + detail::RandomHexSuffix() + ".sha256.tmp");
                {
                    std::ofstream ofs(tmp_hash, std::ios::trunc);
                    ofs << digest << "\n";
                }
                fs::remove(ctx_hash_path, ec);
                fs::rename(tmp_hash, ctx_hash_path, ec);
            }
        }
    }

    void InitWorker() noexcept {
        try {
            const auto t_start = std::chrono::steady_clock::now();
            const auto model_file = detail::FindQuickSrModelFile(m_preset);
            if (!model_file) {
                LOG_WARNING(Render_Vulkan,
                            "QuickSR NPU model '{}' not found in npu/models/; using GPU fallback.",
                            NpuShared::PathToUtf8(std::filesystem::path{
                                PresetModelFilename(m_preset)}));
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                return;
            }

            std::string rt_err;
            // The Windows ML plugin on X1 does not export the HTP allocator.
            // This optional local directory is never searched for other presets
            // or titles. Respect a runtime already chosen by the user or host.
            if (m_oot_shared && !std::getenv("SNAPRYU_NPU_PREFER_WINML") &&
                !NpuShared::detail::FindManualRuntimeDirectory()) {
                const auto dir = NpuShared::ExecutableDir() / "npu" / "oot-runtime";
                std::error_code ec;
                if (std::filesystem::is_regular_file(dir / "onnxruntime.dll", ec)) {
                    auto& state = NpuShared::GetSharedRuntime();
                    std::scoped_lock lock{state.mutex};
                    if (!state.initialized && !NpuShared::InitManualRuntimeLocked(state, dir, rt_err)) {
                        LOG_WARNING(Render_Vulkan, "OoT R19 local QNN unavailable: {}", rt_err);
                    }
                }
            }
            if (!NpuShared::EnsureRuntimeInitialized(rt_err)) {
                LOG_WARNING(Render_Vulkan, "QuickSR NPU runtime unavailable: {}", rt_err);
                m_state.store(RuntimeState::Unavailable, std::memory_order_release);
                return;
            }

            if (m_stopping.load(std::memory_order_acquire)) {
                return;
            }

            const auto cache_dir = detail::QuickSrCacheDir();
            const auto spec = SpecializeOrLoadNhwcUint8(
                *model_file, static_cast<int>(m_lr_w), static_cast<int>(m_lr_h), cache_dir);

            auto& shared = NpuShared::GetSharedRuntime();
            const auto [start_tier, end_tier] = NpuShared::GetQnnTierRange();
            std::string last_err;
            bool created = false;
            bool cache_hit = false;
            double proof_ms = 0.0;
            int used_tier = start_tier;

            for (int tier = start_tier; tier < end_tier; ++tier) {
                if (m_stopping.load(std::memory_order_acquire)) {
                    return;
                }
                std::ostringstream ks;
                ks << "snapryu-qsr-ctx-v1|" << spec.source_sha256 << "|" << spec.derived_key << "|"
                   << m_lr_w << "x" << m_lr_h << "|q=" << (spec.quantized ? 1 : 0)
                   << "|be=" << static_cast<u32>(shared.backend) << "|ort=" << shared.ort_version
                   << "|qnn=" << shared.qnn_pkg_version << "|perf=" << m_perf_mode << "|"
                   << NpuShared::QnnTierCacheTag(tier);
                if (m_oot_shared) ks << "|oot-htp-shared=1";
                const std::string ctx_key = Sha256String(ks.str());

                try {
                    try {
                        CreateVerifiedSession(spec, ctx_key, cache_dir, true, tier, cache_hit,
                                              proof_ms);
                    } catch (const std::exception&) {
                        if (!cache_hit) {
                            ReleaseOrtResources();
                            throw;
                        }
                        ReleaseOrtResources();
                        std::error_code ec;
                        std::filesystem::remove(cache_dir / "qnn" / (ctx_key + ".onnx"), ec);
                        std::filesystem::remove(cache_dir / "qnn" / (ctx_key + ".sha256"), ec);
                        CreateVerifiedSession(spec, ctx_key, cache_dir, false, tier, cache_hit,
                                              proof_ms);
                    }
                    if (tier != start_tier) {
                        NpuShared::RememberWorkingQnnTier(tier);
                    }
                    used_tier = tier;
                    created = true;
                    break;
                } catch (const std::exception& ex) {
                    ReleaseOrtResources();
                    last_err = ex.what();
                    if (tier + 1 < end_tier) {
                        LOG_WARNING(Render_Vulkan,
                                    "QuickSR QNN HTP tier '{}' rejected ({}); retrying safer...",
                                    NpuShared::QnnTierLabel(tier, m_perf_mode), last_err);
                    }
                }
            }

            if (!created) {
                throw std::runtime_error(last_err.empty() ? "All QNN HTP tiers failed" : last_err);
            }

            NpuShared::CheckOrtStatus(
                m_api, m_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &m_cpu_mem_info),
                "CreateCpuMemoryInfo");
            for (size_t i = 0; i < kBindingSlots; ++i) {
                NpuShared::CheckOrtStatus(
                    m_api, m_api->CreateIoBinding(m_session, &m_slots[i].binding),
                    "CreateIoBinding");
            }
            NpuShared::CheckOrtStatus(m_api, m_api->CreateRunOptions(&m_run_opts),
                                      "CreateRunOptions");

            if (m_stopping.load(std::memory_order_acquire)) {
                return;
            }
            const double init_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
                    .count();
            m_state.store(RuntimeState::Ready, std::memory_order_release);
            LOG_INFO(Render_Vulkan,
                     "QuickSR NPU Ready [{} {}x{}->{}x{}]: backend={}, tier={}, cache={}, "
                     "init={:.1f}ms, htp_proof={:.2f}ms (100% QNNExecutionProvider)",
                     PresetTag(m_preset), m_lr_w, m_lr_h, m_hr_w, m_hr_h,
                     shared.backend == NpuShared::RuntimeBackend::WinMlSystem ? "WinML-zero-setup"
                                                                              : "local-bundle",
                     NpuShared::QnnTierLabel(used_tier, m_perf_mode), cache_hit ? "hit" : "compiled",
                     init_ms, proof_ms);
            if (m_oot_shared) {
                LOG_INFO(Render_Vulkan, "OoT R19 Sharp {}x{}: QNN enable_htp_shared_memory_allocator={} (tier {})",
                         m_lr_w, m_lr_h, used_tier <= 3 ? 1 : 0, used_tier);
            }
        } catch (const std::exception& e) {
            LOG_ERROR(Render_Vulkan, "QuickSR NPU init failed: {}", e.what());
            m_state.store(RuntimeState::Unavailable, std::memory_order_release);
        } catch (...) {
            LOG_ERROR(Render_Vulkan, "QuickSR NPU init failed with unknown error");
            m_state.store(RuntimeState::Unavailable, std::memory_order_release);
        }
    }

    Preset m_preset;
    const bool m_oot_shared;
    u32 m_lr_w;
    u32 m_lr_h;
    u32 m_hr_w;
    u32 m_hr_h;
    size_t m_in_bytes;
    size_t m_out_bytes;
    std::string m_perf_mode;
    std::array<int64_t, 4> m_in_shape{};
    std::array<int64_t, 4> m_out_shape{};

    std::atomic<RuntimeState> m_state{RuntimeState::Warming};
    std::atomic<bool> m_stopping{false};
    std::mutex m_run_mutex;

    const OrtApi* m_api{nullptr};
    OrtSession* m_session{nullptr};
    OrtMemoryInfo* m_cpu_mem_info{nullptr};
    OrtMemoryInfo* m_htp_info{};
    OrtAllocator* m_htp_alloc{};
    std::array<u8*, kBindingSlots * 2> m_shared_ptrs{};
    OrtRunOptions* m_run_opts{nullptr};
    std::string m_input_name;
    std::string m_output_name;
    std::array<BindingSlot, kBindingSlots> m_slots{};
    size_t m_next_evict{0};

    u64 m_total_runs{0};
    u64 m_stat_count{0};
    double m_stat_sum_ms{0.0};

    std::thread m_init_thread;
};

#else // !_WIN32

class PcHexagonQuickSrRuntime {
public:
    PcHexagonQuickSrRuntime(Preset preset, u32 lr_w, u32 lr_h, bool = false)
        : m_preset{preset}, m_lr_w{lr_w}, m_lr_h{lr_h}, m_hr_w{lr_w * 2}, m_hr_h{lr_h * 2} {}
    [[nodiscard]] Preset ActivePreset() const noexcept { return m_preset; }
    [[nodiscard]] u32 InputWidth() const noexcept { return m_lr_w; }
    [[nodiscard]] u32 InputHeight() const noexcept { return m_lr_h; }
    [[nodiscard]] u32 OutputWidth() const noexcept { return m_hr_w; }
    [[nodiscard]] u32 OutputHeight() const noexcept { return m_hr_h; }
    u8* AllocateOotTensor(size_t, size_t) { return nullptr; }
    void DropOotAllocations() noexcept {}
    [[nodiscard]] size_t InputBytes() const noexcept { return size_t(m_lr_w) * m_lr_h * 3; }
    [[nodiscard]] size_t OutputBytes() const noexcept { return size_t(m_hr_w) * m_hr_h * 3; }
    [[nodiscard]] std::string PerfMode() const noexcept { return "burst"; }
    [[nodiscard]] RuntimeState State() const noexcept { return RuntimeState::Unavailable; }
    bool RunInto(const u8*, size_t, u8*, size_t) noexcept { return false; }

private:
    Preset m_preset;
    u32 m_lr_w, m_lr_h, m_hr_w, m_hr_h;
};

#endif

} // namespace Vulkan::QuickSrDetail
