// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <stdint.h>
#include <string.h>

// Optional extension to the existing sorted table. Only the two padding words
// of each record are repurposed. A shader compiled before this extension can
// still search the original table. See gmem_lookup in spirv_emit_context.cpp.
#if DMSH_GMEM_MAP_ENTRIES != 4096 || DMSH_GMEM_MAP_ENTRY != 32
#error "OoT page index requires the 4096 x 32 byte NVN2 pool table"
#endif
enum {
    OOT_GMEM_BASE = DMSH_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY,
    OOT_GMEM_PAGES = 1 << 14,                   // 64 MiB window / 4 KiB
    OOT_GMEM_LEAF = OOT_GMEM_PAGES * 8,          // u64 device address of each page
    OOT_GMEM_MAX_LEAVES = 80,                   // at most 10 MiB extra per version
};
#define OOT_GMEM_ADDRESS_TAG UINT32_C(0x80000000)
typedef struct {
    uint32_t leaves, pages, uncovered;
} oot_gmem_stats;

// Source is a finalized, immutable list of disjoint ranges including entry 0.
// First call with dst == NULL to determine the exact allocation. When filling,
// dst must contain a copy of the base with zero padding and zeroed leaves.
// Never infer a translation across a range boundary. Partial pages and pages
// outside the budget retain address 0, requesting the ordinary binary search.
static inline oot_gmem_stats oot_gmem_index(const uint8_t *base, uint32_t count,
                                           uint8_t *dst, uint32_t capacity) {
    const uint64_t limit = UINT64_C(1) << 39;
    oot_gmem_stats stats = {0};
    uint32_t prev = UINT32_MAX;
    if (capacity > OOT_GMEM_MAX_LEAVES) capacity = OOT_GMEM_MAX_LEAVES;
    for (uint32_t i = 1; i < count && i < DMSH_GMEM_MAP_ENTRIES; ++i) {
        uint64_t range[3];
        memcpy(range, base + i * DMSH_GMEM_MAP_ENTRY, sizeof range);
        if (range[0] >= limit) break;
        uint32_t page = (uint32_t)((range[0] + 4095) >> 12);
        uint32_t end = (uint32_t)((range[1] < limit ? range[1] : limit) >> 12);
        while (page < end) {
            uint32_t window = page >> 14;
            if (window != prev) {
                if (stats.leaves >= capacity) {
                    stats.uncovered += end - page;
                    break;
                }
                if (dst) {
                    // L1 is indexed by guest bits [38:26]. Each offset is in
                    // u32 words from the start of the same storage buffer.
                    // R4's length check rejects the tagged word offset.
                    uint32_t offset = OOT_GMEM_ADDRESS_TAG |
                                      ((OOT_GMEM_BASE + stats.leaves * OOT_GMEM_LEAF) / 4);
                    memcpy(dst + (window >> 1) * 32 + 24 + (window & 1) * 4, &offset, 4);
                }
                ++stats.leaves;
                prev = window;
            }
            uint32_t stop = (window + 1) << 14;
            if (stop > end) stop = end;
            if (dst) {
                uint8_t *leaf = dst + OOT_GMEM_BASE + (stats.leaves - 1) * OOT_GMEM_LEAF;
                uint32_t from = page & (OOT_GMEM_PAGES - 1);
                for (uint32_t j = 0; j < stop - page; ++j) {
                    // The guest-to-device delta is unsigned and can wrap.
                    uint64_t gpu = ((uint64_t)(page + j) << 12) + range[2];
                    if (gpu > UINT64_MAX - 4095) gpu = 0;
                    memcpy(leaf + (from + j) * 8, &gpu, sizeof gpu);
                }
            }
            stats.pages += stop - page;
            page = stop;
        }
    }
    return stats;
}
