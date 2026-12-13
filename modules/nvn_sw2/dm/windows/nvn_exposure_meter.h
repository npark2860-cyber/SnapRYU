#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    NVN_METER_BLOCK = 0x1040,
    NVN_METER_WORDS = 4,
    NVN_METER_BYTES = NVN_METER_WORDS * sizeof(uint32_t),
    NVN_METER_FIX = 1,
    NVN_METER_TRACE = 2,
    NVN_METER_HOLD = 4,
    NVN_METER_WAIT = 8,
    NVN_METER_FLASH_TRACE = 16,
    NVN_METER_SAMPLE_TRACE = NVN_METER_TRACE | NVN_METER_FLASH_TRACE,
    NVN_METER_MAX_WAIT_US = 4000,
};

enum nvn_meter_trace_status {
    NVN_METER_RECORDED,
    NVN_METER_NO_BINDING,
    NVN_METER_AMBIGUOUS_BINDING,
    NVN_METER_UNSUPPORTED_DISPATCH,
    NVN_METER_PREP_FAILED,
    NVN_METER_BIND_FAILED,
};

enum nvn_meter_cpu_result {
    NVN_METER_CPU_UNIDENTIFIED, NVN_METER_CPU_RANGE, NVN_METER_CPU_INVALID,
    NVN_METER_CPU_UNCACHED, NVN_METER_CPU_NVNGATE, NVN_METER_CPU_VKGATE,
    NVN_METER_CPU_POOLGATE, NVN_METER_CPU_STATE, NVN_METER_CPU_STALE,
    NVN_METER_CPU_SERIAL, NVN_METER_CPU_PENDING, NVN_METER_CPU_OTHER_GPU,
    NVN_METER_CPU_ALIAS, NVN_METER_CPU_NONZERO, NVN_METER_CPU_ZERO_NO_CACHE,
    NVN_METER_CPU_ZERO_STALE, NVN_METER_CPU_HELD, NVN_METER_CPU_CPU_WON,
    NVN_METER_CPU_WAIT_TIMEOUT, NVN_METER_CPU_AGED, NVN_METER_CPU_RESULT_COUNT,   // AGED: expage, the fixed-age value given
};

#if defined(DM_SNAPRYU)
typedef struct {
    uint64_t base, address, size, known, fence;
    uint32_t flags, words[NVN_METER_WORDS];
    unsigned buffer_api, result, observed;
} nvn_meter_cpu_read;

int vk_exposure_cpu_tracking(void);
int vk_exposure_cpu_begin(nvn_meter_cpu_read *read);
void vk_exposure_cpu_end(const nvn_meter_cpu_read *read);
uint64_t vk_exposure_invalidate_read(uint64_t base, uint64_t address, unsigned mode, nvn_meter_cpu_read *read);
#endif

static inline unsigned nvn_meter_shader(uint64_t key) {
    // Paired by hashing the v131072 title's ApplicationPackage compute stages
    // using both HeyListen's FNV-1a and NVN2 keys_hash's normalized SHA-256.
    if (key == UINT64_C(0x6e28359aa3558f61)) return 1;  // probe_analyze, 435a0138b9013040
    if (key == UINT64_C(0x77c4bfc0d562c310)) return 2;  // shadow_analyze, 592079442d7129da
    return 0;
}

static inline int nvn_meter_extent(uint64_t address, uint64_t requested, uint64_t bound,
                                   uint64_t offset) {
    return address && requested == NVN_METER_BLOCK && bound == requested &&
           !(address & 3) && !(offset & 3);
}

static inline int nvn_meter_nonzero(const uint32_t words[NVN_METER_WORDS]) {
    return (words[0] | words[1] | words[2] | words[3]) != 0;
}

static inline int nvn_meter_recent(uint64_t current, uint64_t sample) {
    return current >= sample && current - sample <= 1;
}

static inline unsigned nvn_meter_config(const char *zero, const char *hold, const char *trace,
                                        const char *wait, uint64_t *wait_ns) {
    unsigned mode = 0;
    *wait_ns = 0;
    if (!zero || !strcmp(zero, "1")) mode |= NVN_METER_FIX;
    if ((mode & NVN_METER_FIX) && (!hold || !strcmp(hold, "1"))) mode |= NVN_METER_HOLD;
    if (trace && !strcmp(trace, "1")) mode |= NVN_METER_TRACE;
    if (wait && *wait >= '0' && *wait <= '9') {
        char *end;
        const unsigned long us = strtoul(wait, &end, 10);
        if (!*end && us && us <= NVN_METER_MAX_WAIT_US) {
            mode |= NVN_METER_WAIT;
            *wait_ns = us * UINT64_C(1000);
        }
    }
    return mode;
}
