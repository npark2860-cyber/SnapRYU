// SPDX-License-Identifier: GPL-3.0-or-later
// Two-part NVN1 vertex shader merger (VertexA + VertexB -> single VertexB program + trailing c1).
// Ported from modules/nvn_sw1/dm/gfx/tools/dmsh_build.py:545-570 (Catherine: Full Body SDK 8.2.1).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace VideoCommon::Nvn {

struct MergedVertexABResult {
    std::vector<std::uint8_t> program; // Merged 0x50-byte SPH + Part A (EXIT->BRA, SELF_BRA->NOP) + Part B
    std::span<const std::uint8_t> c1;  // Real c1 constant segment following Part B in code
};

namespace Detail {
[[nodiscard]] inline std::uint32_t ReadU32LE(std::span<const std::uint8_t> buf, std::size_t off) noexcept {
    std::uint32_t v{};
    if (off + 4 <= buf.size()) {
        std::memcpy(&v, buf.data() + off, 4);
    }
    return v;
}

struct VertexABLayout {
    std::uint32_t a_sph{};
    std::uint32_t a_len{};
    std::uint32_t b_sph{};
    std::uint32_t b_len{};
    std::span<const std::uint8_t> c1;
};

[[nodiscard]] inline std::optional<VertexABLayout> ParseVertexABLayout(
    std::span<const std::uint8_t> code,
    std::span<const std::uint8_t> control,
    bool* out_malformed = nullptr) noexcept {
    if (out_malformed) {
        *out_malformed = false;
    }
    if (code.size() < 0x80u || control.size() < 0x760u) {
        return std::nullopt;
    }
    if (ReadU32LE(code, 0) != 0x12345678u) {
        return std::nullopt;
    }
    const std::uint32_t w0 = ReadU32LE(code, 0x30u);
    if ((w0 & 0x1fu) != 1u || ((w0 >> 10) & 0xfu) != 0u) {
        return std::nullopt;
    }

    const std::uint32_t a_sph = ReadU32LE(control, 0x748u);
    const std::uint32_t a_len = ReadU32LE(control, 0x74cu);
    const std::uint32_t b_sph = ReadU32LE(control, 0x754u);
    const std::uint32_t b_len = ReadU32LE(control, 0x758u);
    if ((a_sph | a_len | b_sph | b_len) == 0u) {
        return std::nullopt;
    }

    const std::uint32_t c1_off_ctl = ReadU32LE(control, 0x700u);
    const bool b_sph_in_range = b_sph >= 0x80u && b_sph <= code.size() - 0x50u;
    const std::uint32_t bw0 = b_sph_in_range ? ReadU32LE(code, b_sph) : 0u;
    const bool valid =
        a_sph == 0x30u &&
        c1_off_ctl >= a_sph &&
        c1_off_ctl <= UINT32_MAX - 0x30u &&
        b_sph == c1_off_ctl + 0x30u &&
        b_sph_in_range &&
        (bw0 & 0x1fu) == 1u &&
        ((bw0 >> 10) & 0xfu) == 1u &&
        a_len >= 0x50u && ((a_len - 0x50u) % 32u) == 0u &&
        (a_len - 0x50u) <= 0x7fffffu &&
        b_len >= 0x50u && ((b_len - 0x50u) % 32u) == 0u &&
        a_len <= c1_off_ctl - a_sph &&
        a_len <= code.size() - a_sph &&
        b_len <= code.size() - b_sph;
    if (!valid) {
        if (out_malformed) {
            *out_malformed = true;
        }
        return std::nullopt;
    }

    const std::size_t c1_begin = static_cast<std::size_t>(b_sph) + b_len;
    const std::uint32_t code_sz_ctl = ReadU32LE(control, 0x704u);
    const std::size_t c1_end =
        (code_sz_ctl > 0u && code_sz_ctl <= code.size()) ? static_cast<std::size_t>(code_sz_ctl) : code.size();
    const auto c1_span = c1_begin < c1_end ? code.subspan(c1_begin, c1_end - c1_begin)
                                           : std::span<const std::uint8_t>{};
    return VertexABLayout{
        .a_sph = a_sph,
        .a_len = a_len,
        .b_sph = b_sph,
        .b_len = b_len,
        .c1 = c1_span,
    };
}
} // namespace Detail

[[nodiscard]] inline std::optional<std::span<const std::uint8_t>> TryVertexABC1(
    std::span<const std::uint8_t> code,
    std::span<const std::uint8_t> control) noexcept {
    if (const auto layout = Detail::ParseVertexABLayout(code, control); layout.has_value()) {
        return layout->c1;
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<MergedVertexABResult> TryMergeVertexAB(
    std::span<const std::uint8_t> code,
    std::span<const std::uint8_t> control,
    bool* out_malformed = nullptr) {
    const auto layout = Detail::ParseVertexABLayout(code, control, out_malformed);
    if (!layout.has_value()) {
        return std::nullopt;
    }

    std::array<std::uint32_t, 20> sa{};
    std::array<std::uint32_t, 20> sb{};
    std::memcpy(sa.data(), code.data() + layout->a_sph, 0x50u);
    std::memcpy(sb.data(), code.data() + layout->b_sph, 0x50u);

    std::array<std::uint32_t, 20> sph{};
    sph[0] = sb[0] | (sa[0] & ~(0xfu << 10));
    for (std::size_t i : {1u, 2u, 3u}) {
        sph[i] = (std::max)(sa[i] & 0xffffffu, sb[i] & 0xffffffu) | (sb[i] & ~0xffffffu);
    }
    sph[4] = sb[4];
    for (std::size_t i = 5; i < 20; ++i) {
        sph[i] = sa[i] | sb[i];
    }

    const std::size_t a_inst_bytes = layout->a_len - 0x50u;
    const std::size_t b_inst_bytes = layout->b_len - 0x50u;
    std::vector<std::uint8_t> merged(0x50u + a_inst_bytes + b_inst_bytes);
    std::memcpy(merged.data(), sph.data(), 0x50u);
    std::memcpy(merged.data() + 0x50u, code.data() + layout->a_sph + 0x50u, a_inst_bytes);
    std::memcpy(merged.data() + 0x50u + a_inst_bytes, code.data() + layout->b_sph + 0x50u, b_inst_bytes);

    constexpr std::uint64_t SELF_BRANCH_A = 0xE2400FFFFF87000FULL;
    constexpr std::uint64_t SELF_BRANCH_B = 0xE2400FFFFF07000FULL;
    constexpr std::uint64_t MAXWELL_NOP   = 0x50B0000000070F00ULL;

    std::uint8_t* const a_out = merged.data() + 0x50u;
    for (std::size_t o = 0; o + 8 <= a_inst_bytes; o += 8) {
        if ((o % 32u) == 0u) {
            continue;
        }
        std::uint64_t ins{};
        std::memcpy(&ins, a_out + o, 8);
        if ((ins >> 52) == 0xe30ull && (ins & 0x1full) == 0xfull) {
            const std::uint64_t rel = static_cast<std::uint64_t>(a_inst_bytes - (o + 8u)) & 0xffffffull;
            const std::uint64_t bra = (0xe24ull << 52) | (rel << 20) | (ins & 0xfffffull);
            std::memcpy(a_out + o, &bra, 8);
        } else if (ins == SELF_BRANCH_A || ins == SELF_BRANCH_B) {
            std::memcpy(a_out + o, &MAXWELL_NOP, 8);
        }
    }

    return MergedVertexABResult{
        .program = std::move(merged),
        .c1 = layout->c1,
    };
}

} // namespace VideoCommon::Nvn
