// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Common::OotLongshot {

// The caller also checks the active build, NVN2, Turnip and the address table.
// These are complete v131072 graphics combinations, not stage hashes shared
// between unrelated materials. Only the stage reading the records is changed.
template <class Hashes>
constexpr bool ExtraRecordStage(const Hashes& h, std::size_t stage) {
    if (h[0] || h[4]) return false;
    const auto vertex = [&](std::uint64_t vs, std::uint64_t fs) {
        return h[1] == vs && !h[2] && !h[3] && h[5] == fs;
    };
    const auto mesh = [&](std::uint64_t task, std::uint64_t ms, std::uint64_t fs) {
        return !h[1] && h[2] == task && h[3] == ms && h[5] == fs;
    };
    switch (stage) {
    case 1:
        return vertex(0x2c47a0c3dcc12d58ULL, 0x014c637e023dbed9ULL) ||
               vertex(0x9be7607dbc31836bULL, 0xdb68c2e27d3bce2fULL) ||
               // R21: additional material combinations of the same record reader.
               vertex(0xbf5b5d00c996b5c4ULL, 0xf81661db12cb2fbdULL) ||
               vertex(0xbf5b5d00c996b5c4ULL, 0xf7ba8f81e454e70cULL) ||
               vertex(0xbf5b5d00c996b5c4ULL, 0x458c86c81c4062d1ULL);
    case 3:
        return mesh(0x79fd427114935ab3ULL, 0x0cc031e47b91a78bULL, 0xc4a9495a97b2ae03ULL) ||
               mesh(0xb8628ef40ba956f6ULL, 0x459b746c63315fc5ULL, 0x41a89b6df7ab4188ULL) ||
               mesh(0xb8628ef40ba956f6ULL, 0x459b746c63315fc5ULL, 0x91f539a6c54c97dbULL) ||
               mesh(0, 0x54c988f814859655ULL, 0x5f43233f59d916f8ULL) ||
               mesh(0x6d9c0a5db0a0cc5eULL, 0x6230dd5a6cf7cb6bULL, 0x4c2adf37dca02161ULL) ||
               mesh(0, 0x783942ff8ee756e3ULL, 0xb06f83b97cde61c2ULL) ||
               mesh(0, 0x588e15549369795fULL, 0xf16638b51d8e93acULL); // distant trees
    case 5:
        return mesh(0xb8628ef40ba956f6ULL, 0xa4cdfe12cc78b22dULL, 0xc1205a0fd494806fULL) ||
               mesh(0xb8628ef40ba956f6ULL, 0x8f02e97823b13b2eULL, 0x0aed6b495c8f4accULL) ||
               vertex(0x0144d371fa7b1a30ULL, 0x1ef2b831599d036bULL) ||
               vertex(0x0a047557574c043dULL, 0x3186cbdab35cd14bULL);
    default: return false;
    }
}

constexpr bool ComputeReadRecords(std::uint64_t hash, const std::array<std::uint32_t, 3>& size,
                                  std::uint32_t shared) {
    if (shared != 0) return false;
    return (hash == 0x75d4369f3b1f5868ULL && size == std::array{8U, 4U, 4U}) ||
           (hash == 0x45384f519a8eacd3ULL && size == std::array{16U, 16U, 1U});
}

// One bit per 16-byte c0 descriptor. Exact v131072 Eden stage keys and
// dispatch layouts only. Non-Turnip devices retain the original R4 case.
constexpr std::uint32_t ComputeRecordMask(std::uint64_t hash,
                                          const std::array<std::uint32_t, 3>& size,
                                          std::uint32_t shared, bool turnip) {
    if (size[1] != 1 || size[2] != 1) return 0;
    const auto x = size[0];
    if (hash == 0x3677032bf766190dULL && x == 96 && shared == 8832) {
        return 0x7c00; // leaf, a0..e0
    }
    if (!turnip) return 0;
    switch (hash) {
    // R20: indirect camera-pan variants use different Eden keys and c0
    // records from the stationary leaf and impostor kernels below.
    case 0x7ca795b5fec46464ULL: // leaf, a0,b0,c0
        return x == 96 && shared == 8832 ? 0x1c00 : 0;
    case 0x414f7084c1556947ULL: // impostor, 80,90,c0
        return x == 32 && shared == 0 ? 0x1300 : 0;
    case 0x7f00139c57c67265ULL: // leaf, 90
        return x == 96 && shared == 8064 ? 0x0200 : 0;
    case 0x5ea74e193837ae71ULL: // leaf, 80,a0,b0,c0
        return x == 64 && shared == 3328 ? 0x1d00 : 0;
    case 0x5b6734d3da868c1fULL: // leaf, 60,70
        return x == 64 && shared == 0 ? 0x00c0 : 0;
    case 0x539ffb3f650a34acULL: // leaf, 90,b0
        return x == 96 && shared == 5760 ? 0x0a00 : 0;
    case 0xc40ba26b1ee666e4ULL: // impostor, 80,c0
        return x == 32 && shared == 0 ? 0x1100 : 0;
    case 0x516a852404d7c70dULL: // impostor, 80,90
        return x == 32 && shared == 0 ? 0x0300 : 0;
    case 0xa107e12b6771be48ULL: // NDSR, 110 only. Leave the counter at 120 alone.
        return x == 192 && shared == 7840 ? 0x20000 : 0;
    default:
        return 0;
    }
}

} // namespace Common::OotLongshot
