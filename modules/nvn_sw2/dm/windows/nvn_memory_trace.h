// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>
// Diagnostics only. No result, admission, retry or lifetime authority.
typedef struct {
    uint64_t begin_ns, end_ns, valid, usage, budget;
    uint64_t physical_total, physical_available, process_commit_available;
    uint64_t system_commit, system_commit_limit, process_private;
    uint32_t memory_type, heap;
} nvnt_sample;
typedef void (*nvnt_sampler)(nvnt_sample *);
typedef void (*nvnt_logger)(const char *);
uint64_t nvnt_begin(uint64_t pool, uint64_t bytes);
void nvnt_end(uint64_t id);
void nvnt_snapshot(const char *stage, nvnt_sampler sample);
void nvnt_attempt(unsigned attempt);
void nvnt_event(const char *op, const char *site, int32_t result,
                uint64_t memory, uint64_t object, uint64_t bytes, uint32_t type);
void nvnt_retire(uint64_t memory, uint64_t fence);
void nvnt_complete(const char *phase, uint64_t fence);
void nvnt_s48(uint64_t address, uint64_t bytes, int32_t result, uint64_t refaults, int cached);
void nvnt_failure(int32_t result, nvnt_logger log);
typedef struct {
    uint64_t submission, frame, submitted_fence, gpu_observed, cpu_completed;
    uint64_t main_cb, upload_cb, parent_tx;
    uint32_t part, accepted_parts, accepted_last, sent_last, command_buffers;
} nvnt_submit;
void nvnt_submission_failure(int32_t result, const nvnt_submit *submission,
                             nvnt_sampler sample, nvnt_logger log);
