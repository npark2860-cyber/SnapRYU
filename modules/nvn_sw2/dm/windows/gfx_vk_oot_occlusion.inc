// OoT reads a samples-passed report to decide what is visible. Longshot keeps
// 4096 until every draw in that report has a measurement (vk_replay.cpp,
// occ_collect). A Vulkan query synthesized for an unrecorded draw measures
// nothing even though its availability bit is set.
#include "oot_occ2_resolve_comp.spv.h"

static VkPipeline g_oot_occ_pipe;
static uint64_t g_oot_occ_reports;
static uint64_t g_oot_occ_base_fence;
static uint8_t g_oot_occ_base_unknown[O2_NBASE];
static struct oot_occ_word {
    uint64_t serial_word;
    uint64_t missing;
} g_oot_occ_empty[OCC2_RING / 64];

// All accesses are on the replay thread.
static int oot_occ_enabled(void) {
#if defined(DM_SNAPRYU)
    if (g_occ2 != 3 || !nvnh_opt(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE)) return 0;
    static uint64_t session;
    const uint64_t current = nvnh_title_session();
    if (current != session) {
        session = current;
        memset(g_oot_occ_empty, 0, sizeof g_oot_occ_empty);
        memset(g_oot_occ_base_unknown, 0, sizeof g_oot_occ_base_unknown);
        g_oot_occ_reports = 0;
        g_oot_occ_base_fence = 0;
    }
    static int attempted;
    if (!attempted) {
        attempted = 1;
        VkShaderModule module;
        const VkShaderModuleCreateInfo mi = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof oot_occ2_resolve_comp_spv, .pCode = oot_occ2_resolve_comp_spv,
        };
        VkResult result = vkCreateShaderModule(V.dev, &mi, NULL, &module);
        if (result == VK_SUCCESS) {
            const VkComputePipelineCreateInfo ci = {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                          .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
                .layout = g_o2r.pl, .basePipelineIndex = -1,
            };
            result = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_oot_occ_pipe);
            vkDestroyShaderModule(V.dev, module, NULL);
        }
        if (result != VK_SUCCESS) {
            g_oot_occ_pipe = VK_NULL_HANDLE;
            VKLOG("oot-occlusion: Vulkan pipeline creation returned %d; using the original S3 resolve", result);
        } else {
            VKLOG("oot-occlusion: unmeasured reports stay visible (4096); SNAPRYU_OOT_OCC_UNKNOWN_VISIBLE=0 selects the original S3 resolve");
        }
    }
    return g_oot_occ_pipe != VK_NULL_HANDLE;
#else
    return 0;
#endif
}

static void oot_occ_mark_empty(uint64_t serial) {
    const uint64_t word = serial / 64;
    struct oot_occ_word *entry = &g_oot_occ_empty[word % (OCC2_RING / 64)];
    if (entry->serial_word != word) {
        entry->serial_word = word;
        entry->missing = 0;
    }
    entry->missing |= UINT64_C(1) << (serial % 64);
}

static int oot_occ_unknown(uint64_t lo, uint64_t hi, uint32_t base) {
    if (base != UINT32_MAX && g_oot_occ_base_unknown[base]) return 1;
    if (lo == hi) return base == UINT32_MAX;
    while (lo < hi) {
        const uint64_t word = lo / 64;
        const unsigned bit = (unsigned)(lo % 64);
        const unsigned count = (unsigned)(hi - lo < 64 - bit ? hi - lo : 64 - bit);
        const struct oot_occ_word *entry = &g_oot_occ_empty[word % (OCC2_RING / 64)];
        const uint64_t mask = (UINT64_MAX >> (64 - count)) << bit;
        if (entry->serial_word == word && (entry->missing & mask)) return 1;
        lo += count;
    }
    return 0;
}

// An operand in this dispatch cannot read its sibling report until the dispatch
// ends. Supply the same fallback as REC and PRED. Resolved operands read REC.
static void oot_occ_operand(uint32_t *w, const o2_opd *op) {
    if (op->t == 2 && (op->incomplete || oot_occ_unknown(op->a, op->b, op->c))) {
        w[0] = 0;
        w[1] = 4096;
        w[2] = 0;
    }
}
