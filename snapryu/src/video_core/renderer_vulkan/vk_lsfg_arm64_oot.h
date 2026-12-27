// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>

namespace Vulkan {

// Longshot's LSFG Auto policy, sampled once per original, including originals
// that skip LSFG. No Vulkan state or swapchain image indices enter this clock.
class OotLsfgCadence {
public:
    [[nodiscard]] bool Admit(std::int64_t now, std::int64_t display_ns) noexcept {
        const auto elapsed = now - previous_ns;
        const auto gap = std::clamp<std::int64_t>(average_ns * 2, 100'000'000, 150'000'000);
        const bool continuous = previous_ns && elapsed > 0 && elapsed <= gap;
        previous_ns = now;
        if (!continuous) {
            average_ns = 0;
            generating = false;
            return false;
        }
        average_ns = average_ns ? (average_ns * 7 + elapsed) / 8 : elapsed;
        const auto pair_ns = display_ns > 0 ? display_ns * 2 : 1'000'000'000 / 30;
        generating = average_ns >= pair_ns * (generating ? 90 : 97) / 100;
        return generating;
    }

    [[nodiscard]] static constexpr std::int64_t Remaining(std::int64_t deadline,
                                                         std::int64_t now) noexcept {
        return (std::max)(std::int64_t{0}, deadline - now);
    }

private:
    std::int64_t previous_ns{};
    std::int64_t average_ns{};
    bool generating{};
};

} // namespace Vulkan
