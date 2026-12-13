// SPDX-FileCopyrightText: Copyright 2026 SnapRYU contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

#include "common/common_types.h"

namespace VideoCore {

/// Thread-safe bridge allowing the Qt performance overlay to hand off premultiplied BGRA8
/// pixels to the Vulkan presentation thread so the overlay can be alpha-blended directly
/// onto the swapchain image without creating a Win32 WS_EX_LAYERED popup HWND (which stalls
/// vkQueuePresentKHR by 60-95 ms under Windows 11 DWM + Turnip WDDM).
class OverlaySurface {
public:
    static constexpr u32 MaxWidth = 640;
    static constexpr u32 MaxHeight = 512;

    static OverlaySurface& Instance() {
        static OverlaySurface instance;
        return instance;
    }

    void SetVulkanCompositorActive(bool active) noexcept {
        vulkan_active.store(active, std::memory_order_release);
    }

    [[nodiscard]] bool IsVulkanCompositorActive() const noexcept {
        return vulkan_active.load(std::memory_order_acquire);
    }

    void Publish(const u8* bgra_premul, u32 width, u32 height, u32 stride_bytes, s32 margin_x,
                 s32 margin_y) {
        if (!bgra_premul || width == 0 || height == 0) {
            Clear();
            return;
        }
        const u32 clamped_w = width <= MaxWidth ? width : MaxWidth;
        const u32 clamped_h = height <= MaxHeight ? height : MaxHeight;
        const std::size_t row_bytes = std::size_t{clamped_w} * 4U;
        std::scoped_lock lock{mutex};
        pixels.resize(row_bytes * clamped_h);
        if (stride_bytes == row_bytes) {
            std::memcpy(pixels.data(), bgra_premul, pixels.size());
        } else {
            for (u32 y = 0; y < clamped_h; ++y) {
                std::memcpy(pixels.data() + std::size_t{y} * row_bytes,
                            bgra_premul + std::size_t{y} * stride_bytes, row_bytes);
            }
        }
        img_width = clamped_w;
        img_height = clamped_h;
        img_margin_x = margin_x;
        img_margin_y = margin_y;
        img_visible = true;
        const u64 next_gen = generation.load(std::memory_order_relaxed) + 1;
        generation.store(next_gen, std::memory_order_release);
    }

    void Clear() {
        std::scoped_lock lock{mutex};
        if (!img_visible && img_width == 0 && img_height == 0) {
            return;
        }
        pixels.clear();
        img_width = 0;
        img_height = 0;
        img_visible = false;
        const u64 next_gen = generation.load(std::memory_order_relaxed) + 1;
        generation.store(next_gen, std::memory_order_release);
    }

    [[nodiscard]] u64 Generation() const noexcept {
        return generation.load(std::memory_order_acquire);
    }

    /// Copies the latest overlay state if `generation` differs from `last_generation`.
    /// Returns true if a snapshot was taken (either updated pixels or visibility change).
    bool TrySnapshot(u64 last_generation, std::vector<u8>& out_pixels, u32& out_w, u32& out_h,
                     s32& out_margin_x, s32& out_margin_y, bool& out_visible, u64& out_gen) {
        const u64 cur_gen = generation.load(std::memory_order_acquire);
        if (cur_gen == last_generation) {
            return false;
        }
        std::scoped_lock lock{mutex};
        out_gen = generation.load(std::memory_order_relaxed);
        out_visible = img_visible;
        out_w = img_width;
        out_h = img_height;
        out_margin_x = img_margin_x;
        out_margin_y = img_margin_y;
        if (img_visible && !pixels.empty()) {
            out_pixels = pixels;
        } else {
            out_pixels.clear();
        }
        return true;
    }

private:
    OverlaySurface() = default;

    std::atomic<bool> vulkan_active{false};
    std::atomic<u64> generation{0};
    std::mutex mutex;
    std::vector<u8> pixels;
    u32 img_width{};
    u32 img_height{};
    s32 img_margin_x{14};
    s32 img_margin_y{14};
    bool img_visible{};
};

} // namespace VideoCore
