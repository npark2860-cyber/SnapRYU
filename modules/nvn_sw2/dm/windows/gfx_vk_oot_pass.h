// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// OoT draw-pass ordering, after Longshot's pass_start_barrier. Only the replay
// thread records these transitions. Keep a recording-local witness of a real
// completed draw pass, not just an unchanged command buffer handle.
extern int nvnh_oot_gpu_active(void);
extern _Thread_local uint64_t g_bar_seq;

typedef struct {
    VkCommandBuffer cmd;
    uint64_t nondraw, full;
    int enabled, completed;
    uint64_t relaxed, fallback;
} oot_pass_state;

static _Thread_local oot_pass_state oot_pass;

static inline void oot_pass_reset(void) {
    // Submission reset also covers reuse of the same command buffer handle.
    const int on = nvnh_oot_gpu_active() && vk_eden_mode() &&
                   dm_env_bool("SNAPRYU_OOT_PASS_BARRIER", 1);
    if (on != oot_pass.enabled) {
        oot_pass = (oot_pass_state){.enabled = on};
        if (on) VKLOG("OoT pass barriers: fragment ordering enabled for consecutive draws");
    }
    oot_pass.cmd = VK_NULL_HANDLE;
    oot_pass.completed = 0;
}

// A guest barrier may be deferred or absorbed by S64. Either way it separates
// two stretches of draw-only work. Never relax across it.
static inline void oot_pass_invalidate(void) {
    oot_pass.cmd = VK_NULL_HANDLE;
    oot_pass.completed = 0;
}

static inline void oot_pass_finish(int ordinary_draws) {
    if (!oot_pass.enabled) return;
    oot_pass.completed = ordinary_draws && oot_pass.cmd != VK_NULL_HANDLE;
}

static inline void oot_pass_start(VkCommandBuffer cb, int eligible_target, int track_source) {
    if (!oot_pass.enabled) {
        vk_img_barrier_all(cb);
        return;
    }
    // S63 tracks transfers, clears, transform feedback and dispatches, including
    // query-result copies. A full barrier elsewhere also ends this sequence.
    const uint64_t other = vk_nondraw_seq();
    if (eligible_target && oot_pass.completed && cb == oot_pass.cmd &&
        other == oot_pass.nondraw && g_bar_seq == oot_pass.full) {
        const VkPipelineStageFlags fragments = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        const VkMemoryBarrier dependency = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        // Use the normal wrapper so pending dependencies merge and flush before
        // work. This isn't a full barrier and mustn't update S63's full epoch.
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, fragments,
                             0, 1, &dependency, 0, NULL, 0, NULL);
        ++oot_pass.relaxed;
    } else {
        vk_img_barrier_all(cb);
        ++oot_pass.fallback;
    }
    oot_pass.completed = 0;
    // A full barrier can begin a new chain. A pass beginning with a folded
    // attachment clear may qualify as a producer if ordinary draws follow.
    oot_pass.cmd = track_source ? cb : VK_NULL_HANDLE;
    oot_pass.nondraw = other;
    oot_pass.full = g_bar_seq;
    const uint64_t count = oot_pass.relaxed + oot_pass.fallback;
    if (count == 256 || !(count & 16383))
        VKLOG("OoT pass barriers: %llu fragment, %llu full path (including dedup)",
              (unsigned long long)oot_pass.relaxed, (unsigned long long)oot_pass.fallback);
}
