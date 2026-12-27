// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// OoT R4. Adapted from the nxn1x HY3 experiment in Longshot's reference
// tree. Collect resolved bindings before changing any descriptor. A window
// lives on one command buffer and one queue. The original and the staged
// result are kept separately so a CPU write to an untouched byte survives.
#include "oot_merge_comp.spv.h"
#include "oot_atomic_map.h"
const uint8_t *vk_oot_gmem_base(VkBuffer buf, uint32_t *count);

VkBuffer vk_hy3_mem(VkDeviceSize n, VkDeviceSize align, VkDeviceSize *off);
void vk_hy3_rewind(void);
void vk_hy3_release_idle(void);
void vk_dsl_register(VkDescriptorSetLayout, const VkDescriptorSetLayoutBinding *, uint32_t);
void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws);
extern _Thread_local void (*vk_oot_stage_flush)(VkCommandBuffer);
enum { OOT_ATOMIC_RANGES = 32, OOT_ATOMIC_BINDS = 128 };
typedef struct {
    uint64_t lo, hi;
    VkDescriptorBufferInfo original, work, snapshot;
} oot_atomic_range;
typedef struct {
    uint64_t lo, hi;
    VkDescriptorBufferInfo bi;
    eden_entry *entry;
    int eligible;
} oot_atomic_bind;

static _Thread_local struct {
    VkCommandBuffer cb;
    eden_entry *raw;
    VkBuffer table;
    oot_atomic_range ranges[OOT_ATOMIC_RANGES];
    oot_atomic_bind binds[OOT_ATOMIC_BINDS];
    int count, nb, collecting, unsafe, dbuf, mode, trace;
    uint64_t dispatches, batches, copies, bytes, rejected, misses, reuse;
    uint64_t logged[64];
    unsigned nlogged;
} oot_at;
static struct {
    int state;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
} oot_merge;

static void oot_merge_destroy(void) {
    if (oot_merge.pipe) vkDestroyPipeline(V.dev, oot_merge.pipe, NULL);
    if (oot_merge.layout) vkDestroyPipelineLayout(V.dev, oot_merge.layout, NULL);
    if (oot_merge.dsl) vkDestroyDescriptorSetLayout(V.dev, oot_merge.dsl, NULL);
    memset(&oot_merge, 0, sizeof oot_merge);
}

// Called at teardown only after the device is idle and replay has stopped.
void vk_oot_atomic_shutdown(void) {
    oot_merge_destroy();
    vk_hy3_release_idle();
}

static int oot_merge_ready(void) {
    if (oot_merge.state) return oot_merge.state > 0;
    VkDescriptorSetLayoutBinding binds[3];
    for (int i = 0; i < 3; ++i)
        binds[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dsl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, binds};
    VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &oot_merge.dsl};
    VkShaderModuleCreateInfo code = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                     sizeof hy3_merge_comp_spv, hy3_merge_comp_spv};
    VkShaderModule shader;
    if (vkCreateDescriptorSetLayout(V.dev, &dsl, NULL, &oot_merge.dsl) ||
        vkCreatePipelineLayout(V.dev, &layout, NULL, &oot_merge.layout) ||
        vkCreateShaderModule(V.dev, &code, NULL, &shader)) goto failed;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader, "main", NULL},
        oot_merge.layout, VK_NULL_HANDLE, -1};
    VkResult result = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &oot_merge.pipe);
    vkDestroyShaderModule(V.dev, shader, NULL);
    if (result) goto failed;
    vk_dsl_register(oot_merge.dsl, binds, 3);
    oot_merge.state = 1;
    return 1;
failed:
    oot_merge_destroy();
    oot_merge.state = -1;
    VKLOG("OoT atomic: merge pipeline unavailable, keeping the original descriptors");
    return 0;
}

static void oot_atomic_barrier(VkCommandBuffer cb, VkPipelineStageFlags dst, VkAccessFlags access) {
    const VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, access};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst, 0, 1, &barrier, 0, NULL, 0, NULL);
}

static void oot_atomic_close(VkCommandBuffer cb) {
    if (!oot_at.count || cb != oot_at.cb) return;
    vk_oot_stage_flush = NULL;
    vk_pass_ts(0, 0, 0, 0, 0);
    oot_atomic_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, oot_merge.pipe);
    for (int i = 0; i < oot_at.count; ++i) {
        const oot_atomic_range *r = &oot_at.ranges[i];
        VkDescriptorSet set = vk_alloc_set(oot_merge.dsl);
        VkWriteDescriptorSet wr[3];
        VkDescriptorBufferInfo bi[] = {r->work, r->snapshot, r->original};
        for (int j = 0; j < 3; ++j)
            wr[j] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, j, 0, 1,
                                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[j], NULL};
        vkUpdateDescriptorSets(V.dev, 3, wr, 0, NULL);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, oot_merge.layout, 0, 1, &set, 0, NULL);
        vkCmdDispatch(cb, (uint32_t)((r->original.range + 1023) / 1024), 1, 1);
    }
    oot_atomic_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    vk_pass_ts(1, 0, 0, 0x4f4f5402u, 0);
    oot_at.cb = VK_NULL_HANDLE;
    oot_at.count = 0;
    uint64_t n = ++oot_at.batches;
    if (!(n & (n-1))) VKLOG("OoT atomic: %llu merges, %llu dispatches, %llu buffers (%.1f MiB), %llu reused, %llu conflicts, %llu allocation misses",
        (unsigned long long)n, (unsigned long long)oot_at.dispatches, (unsigned long long)oot_at.copies,
        oot_at.bytes / 1048576., (unsigned long long)oot_at.reuse, (unsigned long long)oot_at.rejected,
        (unsigned long long)oot_at.misses);
}

// A negative value denotes an unsupported partial alias. Only whole bindings
// inside the same original buffer can share a redirected descriptor.
static int oot_atomic_find(uint64_t lo, uint64_t hi) {
    for (int i = 0; i < oot_at.count; ++i) {
        const oot_atomic_range *r = &oot_at.ranges[i];
        if (lo < r->hi && r->lo < hi) return lo >= r->lo && hi <= r->hi ? i+1 : -1;
    }
    return 0;
}

static void oot_atomic_start(uint64_t key, const nvn_eden_pipeline_info *pi) {
    oot_at.collecting = oot_at.trace = 0;
    if (!nvnh_oot_gpu_active()) return;
    static int enabled = -1;
    if (enabled < 0) {
        const char *v = getenv("SNAPRYU_OOT_ATOMIC");
        // X1-85 measured a net loss with HY3. Only enable it for opt-in comparisons.
        enabled = v && *v == '2' ? 2 : v && *v == '1' ? 1 : 0;
        VKLOG("OoT atomic: mode %d (0 imported, 1 per dispatch, 2 shared)", enabled);
    }
    static unsigned seen;
    const uint32_t watch[] = {0xa0a84773u,0x39e60874u,0xbdf51d78u,0x4ef1f343u,0x50e30801u,0x1b4e4e55u};
    for (unsigned j=0; j<sizeof watch/sizeof *watch; ++j)
        if ((uint32_t)key == watch[j] && !(seen & (1u<<j))) {
            seen |= 1u<<j;
            oot_at.trace = 1;
        }
    oot_at.mode = enabled;
    if (!enabled) return;
    oot_at.nb = 0;
    oot_at.raw = NULL;
    oot_at.table = VK_NULL_HANDLE;
    oot_at.unsafe = nvn_meter_shader(key) != 0;
    oot_at.dbuf = pi->descriptor_buffer;
    oot_at.collecting = 1;
}

static void oot_atomic_add(const vkpool_t *p, VkDescriptorBufferInfo bi, eden_entry *entry, int atomic) {
    if (!oot_at.collecting || !p || !bi.range) return;
    if (oot_at.nb == OOT_ATOMIC_BINDS || bi.offset > p->hi-p->lo || bi.range > p->hi-p->lo-bi.offset) {
        oot_at.unsafe = 1;
        return;
    }
    uint64_t lo = p->lo + bi.offset;
    oot_at.binds[oot_at.nb++] = (oot_atomic_bind){lo, lo+bi.range, bi, entry,
        atomic && p->zero_copy && bi.range <= (16ull<<20) && !((bi.range | bi.offset) & 3)};
}

static void oot_atomic_exclude(uint64_t address, uint64_t size) {
    if (!oot_at.collecting || !address || !size) return;
    if (!vk_pool_has(address, size)) {
        uint64_t avail = 0, pa = nvn_vpool_phys(address, &avail);
        if (!pa || size > avail) { oot_at.unsafe = 1; return; }
        address = pa;
    }
    if (oot_at.nb == OOT_ATOMIC_BINDS || address > UINT64_MAX-size) { oot_at.unsafe = 1; return; }
    oot_at.binds[oot_at.nb++] = (oot_atomic_bind){.lo=address, .hi=address+size};
}

static int oot_atomic_redirect_raw(VkDeviceSize alignment) {
    uint32_t count = 0;
    const uint8_t *base = vk_oot_gmem_base(oot_at.table, &count);
    if (!base || !V.has_bda) return 0;
    oot_bda_move moves[OOT_ATOMIC_RANGES];
    for (int i = 0; i < oot_at.count; ++i) {
        const oot_atomic_range *r = &oot_at.ranges[i];
        VkDeviceAddress old = eden_bda(r->original.buffer), dst = eden_bda(r->work.buffer);
        if (!old || !dst) return 0;
        old += r->original.offset;
        // A sparse bridge may expose a second GPU allocation for these guest
        // addresses. Reject it unless the entire direct mapping agrees.
        uint64_t pos = r->lo;
        for (uint32_t j = 1; j < count && pos < r->hi; ++j) {
            uint64_t row[3];
            memcpy(row, base+j*DMSH_GMEM_MAP_ENTRY, sizeof row);
            if (row[1] <= pos) continue;
            if (row[0] > pos || pos+row[2] != old+(pos-r->lo)) return 0;
            pos = row[1];
        }
        if (pos < r->hi) return 0;
        moves[i] = (oot_bda_move){old, old+r->original.range, dst+r->work.offset};
    }
    VkDescriptorBufferInfo bi = {.range=DMSH_GMEM_MAP_ENTRY * DMSH_GMEM_MAP_ENTRIES};
    uint8_t *data = vk_scratch(bi.range, alignment, &bi.buffer, &bi.offset);
    if (!oot_remap_table(base, count, moves, oot_at.count, data)) return 0;
    if (oot_at.dbuf) {
        if (!eden_bda(bi.buffer)) return 0;
        eden_addr_of(oot_at.raw, &bi, VK_FORMAT_UNDEFINED);
    } else oot_at.raw->buffer = bi;
    return 1;
}

// No host memory is read for the atomic data. Snapshot and work both receive
// the GPU's current bytes. Delay descriptor edits until every alias was checked.
static void oot_atomic_prepare(VkCommandBuffer cb, uint64_t key) {
    if (!oot_at.collecting) return;
    if (g_dispatch_ind) oot_atomic_exclude(g_dispatch_indaddr, 12);
    oot_at.collecting = 0;
    if (oot_at.trace) VKLOG("OoT bind %016llx: %d bindings, unsafe=%d dbuf=%d",
        (unsigned long long)key, oot_at.nb, oot_at.unsafe, oot_at.dbuf);
    oot_at.trace = 0;
    if (oot_at.unsafe) {
        oot_atomic_close(cb);
        return;
    }
    if (oot_at.count && oot_at.cb != cb) return;
    // A range crossing an old boundary, a non-redirectable read (including
    // indirect group counts), or a remapped pool must see the merged data.
    for (int j = 0; j < oot_at.nb; ++j) {
        oot_atomic_bind *b = &oot_at.binds[j];
        int idx = oot_atomic_find(b->lo, b->hi);
        if (idx < 0 || (idx && (!b->entry || b->bi.buffer != oot_at.ranges[idx-1].original.buffer))) {
            ++oot_at.rejected;
            oot_atomic_close(cb);
            break;
        }
    }
    int before = oot_at.count;
    VkDeviceSize alignment = V.props.limits.minStorageBufferOffsetAlignment;
    if (alignment < 4) alignment = 4;
    for (int i = 0; i < oot_at.nb && oot_at.count < OOT_ATOMIC_RANGES; ++i) {
        oot_atomic_bind *b = &oot_at.binds[i];
        if (!b->eligible || oot_atomic_find(b->lo, b->hi)) continue;
        int safe = 1;
        for (int j = 0; j < oot_at.nb; ++j) {
            const oot_atomic_bind *other = &oot_at.binds[j];
            if (i == j || other->hi <= b->lo || other->lo >= b->hi) continue;
            if (!other->entry || other->lo < b->lo || other->hi > b->hi ||
                other->bi.buffer != b->bi.buffer || (other->lo - b->lo) % alignment) {
                safe = 0;
                break;
            }
        }
        if (!safe) { ++oot_at.rejected; continue; }
        if (!oot_merge_ready()) break;
        if (!oot_at.count) vk_hy3_rewind();
        VkDeviceSize len = b->bi.range;
        VkDeviceSize step = (len + alignment - 1) & ~(alignment-1), offset;
        VkBuffer arena = vk_hy3_mem(step + len, alignment, &offset);
        if (!arena || (oot_at.dbuf && !eden_bda(arena))) { ++oot_at.misses; continue; }
        oot_at.ranges[oot_at.count++] = (oot_atomic_range){b->lo, b->hi, b->bi,
            {arena,offset,len}, {arena,offset+step,len}};
    }
    if (!oot_at.count) return;
    if (oot_at.raw && !oot_atomic_redirect_raw(alignment)) {
        ++oot_at.rejected;
        oot_at.count = before;
        oot_atomic_close(cb);
        return;
    }
    vk_oot_stage_flush = NULL;  // staging's own work must not close the window
    oot_at.cb = cb;
    if (before != oot_at.count) {
        // Also orders WAR and WAW on arena reuse across submissions on V.q.
        vk_pass_ts(0,0,0,0,0);
        oot_atomic_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        for (int i = before; i < oot_at.count; ++i) {
            const oot_atomic_range *r = &oot_at.ranges[i];
            const VkBufferCopy region = {r->original.offset, r->work.offset, r->original.range};
            vkCmdCopyBuffer(cb, r->original.buffer, r->work.buffer, 1, &region);
            // Snapshot the staged copy so that S and P are identical even for
            // concurrently CPU-visible pages. Order the transfer read below.
            ++oot_at.copies;
            oot_at.bytes += r->original.range;
        }
        oot_atomic_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (int i = before; i < oot_at.count; ++i) {
            const oot_atomic_range *r = &oot_at.ranges[i];
            VkBufferCopy snapshot = {r->work.offset, r->snapshot.offset, r->work.range};
            vkCmdCopyBuffer(cb, r->work.buffer, r->snapshot.buffer, 1, &snapshot);
        }
        oot_atomic_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vk_pass_ts(1,0,0,0x4f4f5401u,0);
    }
    uint64_t bytes = 0;
    for (int i = 0; i < oot_at.nb; ++i) {
        oot_atomic_bind *b = &oot_at.binds[i];
        int idx = oot_atomic_find(b->lo, b->hi);
        if (idx <= 0 || !b->entry) continue;
        const oot_atomic_range *r = &oot_at.ranges[idx-1];
        VkDescriptorBufferInfo bi = {r->work.buffer, r->work.offset + b->lo-r->lo, b->bi.range};
        if (oot_at.dbuf) eden_addr_of(b->entry, &bi, VK_FORMAT_UNDEFINED);
        else b->entry->buffer = bi;
        bytes += bi.range;
        if (idx <= before) ++oot_at.reuse;
    }
    if (bytes) {
        ++oot_at.dispatches;
        if (oot_at.nlogged < 64) {
            unsigned j = 0;
            while (j < oot_at.nlogged && oot_at.logged[j] != key) ++j;
            if (j == oot_at.nlogged) {
                oot_at.logged[oot_at.nlogged++] = key;
                VKLOG("OoT atomic: %016llx using %llu bytes of staged bindings, %d new ranges, %d active",
                      (unsigned long long)key, (unsigned long long)bytes, oot_at.count-before, oot_at.count);
            }
        }
    } else if (!oot_at.raw) oot_atomic_close(cb);
}

static void oot_atomic_post(VkCommandBuffer cb) {
    if (!oot_at.count) return;
    if (oot_at.mode == 1) oot_atomic_close(cb);
    else vk_oot_stage_flush = oot_atomic_close;
}

// Eden may have moved an initial store before a dispatch. It must target
// exactly the same bytes as the subsequent storage buffer descriptor.
static void oot_atomic_first(uint64_t address, VkBuffer *buffer, VkDeviceSize *off) {
    int idx = oot_atomic_find(address, address+4);
    if (idx > 0) {
        const oot_atomic_range *r = &oot_at.ranges[idx-1];
        *buffer = r->work.buffer;
        *off = r->work.offset + (address-r->lo);
    }
}
