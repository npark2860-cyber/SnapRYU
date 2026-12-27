// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>
#include <string.h>

// Replay-thread only. Bounds enclose ALL writes touching each 4 KiB page,
// including hash collisions. The original ordered walk still tests the
// exact range and completion fence. No pointers into recycled slot storage.
enum { OOT_PAGES = 512, OOT_MAX_SPAN = 32 };
typedef struct { int first, end; } oot_span;
typedef struct { oot_span pages[OOT_PAGES]; int indexed, disabled; } oot_updates;

static inline unsigned oot_bucket(uint64_t page) {
    return (unsigned)((page * UINT64_C(0x9e3779b97f4a7c15)) >> 55);
}
static inline void oot_add_update(oot_updates *m, int i, uint64_t lo, uint64_t hi) {
    if (m->disabled) return;
    uint64_t first = lo >> 12, last = (hi-1) >> 12;
    if (i != m->indexed || hi <= lo || last-first >= OOT_MAX_SPAN) {
        m->disabled = 1;
        return;
    }
    for (uint64_t p = first; p <= last; ++p) {
        oot_span *s = &m->pages[oot_bucket(p)];
        if (!s->end) s->first = i;
        s->end = i+1;
    }
    m->indexed++;
}
static inline oot_span oot_window(const oot_updates *m, int count, uint64_t a, uint64_t n) {
    uint64_t first = a >> 12, last = (a+n-1) >> 12;
    if (m->disabled || count != m->indexed || !n || a+n <= a || last-first >= OOT_MAX_SPAN)
        return (oot_span){0,count};
    oot_span out = {count,0};
    for (uint64_t p = first; p <= last; ++p) {
        const oot_span *s = &m->pages[oot_bucket(p)];
        if (!s->end) continue;
        if (s->first < out.first) out.first = s->first;
        if (s->end > out.end) out.end = s->end;
    }
    if (!out.end) out.first = 0;
    return out;
}

// Reverse index for the submission's 256 pending reports. Retain the
// original list (including its full-list semantics) as the source of truth.
typedef struct { uint16_t head[512], prev[256]; int active; } oot_reports;
static inline void oot_reports_reset(oot_reports *r, int active) {
    r->active = active;
    if (active) memset(r->head, 0, sizeof r->head);
}
static inline void oot_reports_add(oot_reports *r, int index, uint64_t a) {
    unsigned b = oot_bucket(a >> 4);
    r->prev[index] = r->head[b];
    r->head[b] = (uint16_t)(index+1);
}
