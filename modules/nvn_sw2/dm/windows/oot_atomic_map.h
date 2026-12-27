// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <stdint.h>
#include <string.h>
#include "../gfx/nvn/dmsh_abi.h"

typedef struct { uint64_t lo, hi, dst; } oot_bda_move;

// Translate every alias of an imported BDA, including sparse guest mappings.
// The derived table is private to this dispatch. It has no page index: a split
// changes the indices of later rows. Never modify a submitted table in place.
static inline int oot_remap_table(const uint8_t *base, uint32_t count,
                                   const oot_bda_move *moves, int nm, uint8_t *out) {
    if (!base || !out || !count || count > DMSH_GMEM_MAP_ENTRIES) return 0;
    for (int k = 0; k < nm; ++k) {
        const oot_bda_move *m = moves+k;
        if (!m->lo || !m->dst || m->lo >= m->hi || m->hi-m->lo > UINT64_MAX-m->dst ||
            ((m->lo | m->hi | m->dst) & 15)) return 0;
        for (int j = 0; j < k; ++j)
            if (m->lo < moves[j].hi && moves[j].lo < m->hi) return 0;
    }
    memset(out, 0, DMSH_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY);
    uint32_t n = 1;
    uint64_t end = 0;
    for (uint32_t i = 1; i < count; ++i) {
        uint64_t src[3];
        memcpy(src, base + i * DMSH_GMEM_MAP_ENTRY, sizeof src);
        uint64_t pos = src[0];
        if (pos < end || pos >= src[1]) return 0;
        end = src[1];
        while (pos < end) {
            uint64_t host = pos + src[2], len = end-pos, delta = src[2];
            if (n == DMSH_GMEM_MAP_ENTRIES || len > UINT64_MAX-host) return 0;
            for (int k = 0; k < nm; ++k) {
                const oot_bda_move *m = moves+k;
                if (host >= m->hi || host+len <= m->lo) continue;
                if (host < m->lo) {
                    len = m->lo-host;
                } else {
                    if (len > m->hi-host) len = m->hi-host;
                    delta = m->dst + (host-m->lo) - pos;
                    break;
                }
            }
            // Global 64- and 128-bit operations resolve the first word only.
            if (pos+len != end && ((pos+len) & 15)) return 0;
            uint64_t row[] = {pos, pos+len, delta};
            memcpy(out + n++ * DMSH_GMEM_MAP_ENTRY, row, sizeof row);
            pos += len;
        }
    }
    while (n < DMSH_GMEM_MAP_ENTRIES) memset(out + n++ * DMSH_GMEM_MAP_ENTRY, 0xff, 8);
    return 1;
}
