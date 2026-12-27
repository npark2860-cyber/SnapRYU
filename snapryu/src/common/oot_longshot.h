// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>

namespace Common::OotLongshot {

inline constexpr std::uint64_t ProgramId = 0x0400486024DEC000ULL;
inline constexpr std::array<std::uint8_t, 32> BuildId{
    0xe0, 0xf3, 0xcc, 0xfa, 0xf5, 0x00, 0x65, 0xae, 0x4e, 0xa0,
    0x1e, 0xb5, 0xae, 0xb1, 0x3b, 0x1a, 0x45, 0xda, 0x33, 0x48};

enum class Mode : int { Off = -1, Auto = 0, Performance = 50, Reduced = 75, Full = 100 };
inline constexpr Mode Default = Mode::Reduced;

constexpr Mode Decode(int value) {
    switch (value) {
    case 0: return Mode::Auto;
    case 50: return Mode::Performance;
    case 75: return Mode::Reduced;
    case 100: return Mode::Full;
    default: return Mode::Off;
    }
}

constexpr bool Uses720p(Mode mode, bool docked) {
    return docked && (mode == Mode::Performance || mode == Mode::Reduced);
}

constexpr bool Eligible(std::string_view module, std::uint64_t program,
                        const std::array<std::uint8_t, 32>& build, bool nce, bool nvn2,
                        bool planned, Mode mode) {
    return program == ProgramId && module == "main" && nce && nvn2 && planned &&
           build == BuildId && mode != Mode::Off;
}

// The frontend selects a mode before boot. Only the loader can activate it, after
// validating the effective main image. No renderer reads the requested mode.
inline std::atomic<Mode> requested{Default};
inline std::atomic<bool> active{false};
// Only enabled after the R3 backend has acknowledged the page table layout.
inline std::atomic<bool> gpu_enabled{false};

// A transient render stall does not turn an AV1 movie into a low-FPS source.
// The decoder and the presenter use the same host monotonic time domain.
inline std::atomic<std::int64_t> movie_frame_ns{0};

constexpr bool IsFullRateMovie(std::string_view codec, std::uint32_t width,
                               std::uint32_t height, std::uint32_t rate) {
    return (codec == "video/av1" || codec == "video/av01") &&
           width == 1920 && height == 1080 && rate == 60;
}

inline bool MoviePlaying(std::int64_t now) {
    const auto frame = movie_frame_ns.load(std::memory_order_acquire);
    // Allow presentation to lag decode, and expire even without an end packet.
    return frame > 0 && now >= frame && now - frame < 250'000'000;
}

inline bool GpuActive(std::uint64_t program) {
    return program == ProgramId && gpu_enabled.load(std::memory_order_acquire) &&
           active.load(std::memory_order_acquire);
}

inline bool Active() {
    return active.load(std::memory_order_acquire);
}

inline void Reset() {
    gpu_enabled.store(false, std::memory_order_release);
    active.store(false, std::memory_order_release);
    movie_frame_ns.store(0, std::memory_order_release);
}

} // namespace Common::OotLongshot
