// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Longshot's mesh_conv_at_barrier adapted to NVN2 command records. Use this
// submission's scratch (retired with its fence), including the firstTask word
// consumed by the Eden shader. No cross-submission conversion cache.
extern int nvnh_oot_gpu_active(void);
extern _Thread_local void (*vk_oot_mesh_write)(VkBuffer, VkDeviceSize, VkDeviceSize);
extern int vk_ubd_overlaps(uint64_t a, uint64_t n);

enum { OOT_MESH_ITEMS = 8, OOT_MESH_RECORDS = 4096 };
typedef struct {
    const uint8_t *op;
    uint64_t address, stride;
    uint32_t count;
    VkBuffer src;
    VkDeviceSize src_offset;
    VkDescriptorBufferInfo args;
} oot_mesh_item;
// Built during NVN2's existing validated prescan; never walk a speculative
// command pointer. A serial disambiguates repeated calls to the same list.
typedef struct {
    const uint8_t *op;
    uint64_t address, stride;
    uint32_t count, serial, after, preceding;
} oot_mesh_plan_item;
static _Thread_local struct {
    oot_mesh_plan_item plan[256];
    uint32_t planned, cursor, scanned, serial, after, preceding;
    uint64_t early, same, cuts[OP_COUNT_];
    uint64_t writes, transfers, changed, mismatches, alias;
    oot_mesh_item items[OOT_MESH_ITEMS];
    VkCommandBuffer cmd;
    uint64_t generation;
    uint32_t count, next;
    int enabled;
    uint64_t batches, prepared, taken, fallback, invalidated, last;
    uint64_t grouped, blocked, unbound, singles;
} oot_mesh;

enum { OOT_PIPE_KNOWN = 1, OOT_PIPE_WRITE = 2 };
static unsigned oot_mesh_pipeline_flags(const nvn_eden_pipeline_info *pi) {
    unsigned flags = OOT_PIPE_KNOWN;
    for (uint32_t i = 0; i < pi->num_binds; ++i) {
        const nvn_eden_bind *b = &pi->binds[i];
        if (b->kind == NVN_EB_IMG || b->kind == NVN_EB_IMG_TBUF ||
            (b->kind == NVN_EB_SSBO &&
             (b->is_written || b->is_atomic || (b->cbuf == 0xff && !b->raw_readonly))))
            flags |= OOT_PIPE_WRITE;
    }
    return flags;
}

static void oot_mesh_drop(void) {
    vk_oot_mesh_write = NULL;
    oot_mesh.invalidated += oot_mesh.count - oot_mesh.next;
    oot_mesh.count = oot_mesh.next = 0;
}
// Unknown GPU writers always invalidate. For ordinary transfers compare the
// resolved VkBuffer plus byte range. Guest commands which can write through
// another mapping are also bounded by the command and address checks below.
static void oot_mesh_transfer(VkBuffer buf, VkDeviceSize offset, VkDeviceSize size) {
    for (unsigned i = oot_mesh.next; i < oot_mesh.count; ++i) {
        const oot_mesh_item *e = &oot_mesh.items[i];
        if (buf && e->src != buf) continue;
        const VkDeviceSize len = (e->count-1) * e->stride + 8;
        if (!buf || (offset < e->src_offset + len &&
                     (offset > e->src_offset || e->src_offset - offset < size))) {
            ++oot_mesh.transfers;
            oot_mesh_drop();
            return;
        }
    }
}

static void oot_mesh_begin(void) {
    oot_mesh_drop();
    oot_mesh.planned = oot_mesh.cursor = oot_mesh.scanned = 0;
    oot_mesh.serial = oot_mesh.after = oot_mesh.preceding = 0;
    int on = nvnh_oot_gpu_active() && vk_eden_mode();
    if (on) {
        static int mode = -1;
        if (mode < 0) {
            const char *e = getenv("DM_VK_OOT_MESH_BATCH");
            mode = !e || *e != '0';
            VKLOG("OoT mesh: indirect argument batching %s (DM_VK_OOT_MESH_BATCH=0 disables)", mode ? "on" : "off");
        }
        on = mode;
    }
    if (oot_mesh.enabled != on || g_tex_frame < oot_mesh.last) {
        oot_mesh.batches = oot_mesh.prepared = oot_mesh.taken = oot_mesh.fallback = oot_mesh.invalidated = 0;
        oot_mesh.grouped = oot_mesh.blocked = oot_mesh.unbound = oot_mesh.singles = 0;
        oot_mesh.writes = oot_mesh.transfers = oot_mesh.changed = oot_mesh.mismatches = oot_mesh.alias = 0;
        oot_mesh.early = oot_mesh.same = 0;
        memset(oot_mesh.cuts, 0, sizeof oot_mesh.cuts);
        oot_mesh.last = g_tex_frame;
    }
    oot_mesh.enabled = on;
    if (on && g_tex_frame - oot_mesh.last >= 120) {
        if (oot_mesh.taken + oot_mesh.fallback) {
            VKLOG("OoT mesh invalidations: shader %llu, transfer %llu, command %llu, mismatch %llu, report %llu",
                  (unsigned long long)oot_mesh.writes, (unsigned long long)oot_mesh.transfers, (unsigned long long)oot_mesh.changed,
                  (unsigned long long)oot_mesh.mismatches, (unsigned long long)oot_mesh.alias);
            VKLOG("OoT mesh plan: %llu early batches, %llu candidates following a peer, preceding list/report/barrier/dispatch/event %llu/%llu/%llu/%llu/%llu",
                  (unsigned long long)oot_mesh.early, (unsigned long long)oot_mesh.same,
                  (unsigned long long)oot_mesh.cuts[OP_END], (unsigned long long)oot_mesh.cuts[OP_REPORT_COUNTER],
                  (unsigned long long)oot_mesh.cuts[OP_BARRIER], (unsigned long long)oot_mesh.cuts[OP_DISPATCH],
                  (unsigned long long)oot_mesh.cuts[OP_SIGNAL_EVENT]);
        }
        VKLOG("OoT mesh: last %llu presents: %llu batches, %llu prepared, %llu used, %llu fallback, %llu unused, %llu additional draws sharing a batch, %llu blocked, %llu unresolved sources, %llu isolated draws",
              (unsigned long long)(g_tex_frame - oot_mesh.last), (unsigned long long)oot_mesh.batches,
              (unsigned long long)oot_mesh.prepared, (unsigned long long)oot_mesh.taken,
              (unsigned long long)oot_mesh.fallback, (unsigned long long)oot_mesh.invalidated,
              (unsigned long long)oot_mesh.grouped, (unsigned long long)oot_mesh.blocked,
              (unsigned long long)oot_mesh.unbound, (unsigned long long)oot_mesh.singles);
        oot_mesh.batches = oot_mesh.prepared = oot_mesh.taken = oot_mesh.fallback = oot_mesh.invalidated = 0;
        oot_mesh.grouped = oot_mesh.blocked = oot_mesh.unbound = oot_mesh.singles = 0;
        oot_mesh.writes = oot_mesh.transfers = oot_mesh.changed = oot_mesh.mismatches = oot_mesh.alias = 0;
        oot_mesh.early = oot_mesh.same = 0;
        memset(oot_mesh.cuts, 0, sizeof oot_mesh.cuts);
        oot_mesh.last = g_tex_frame;
    }
}

// Calls and jumps are traversed by ind_prescan, never followed here. Counter
// resets only change query state. Deferred uniform writes are rechecked at
// consumption and at the actual Vulkan destination on landing. Shader writers
// drop the remaining batch when the actual pipeline is selected.
static int oot_mesh_boundary(const uint8_t *p, op_hdr h) {
    switch (h.op) {
        case OP_REPORT_COUNTER: {
            if (g_occ2 < 2 || h.size < 24) return 1;
            uint64_t type;
            memcpy(&type, p+8, 8);
            return type != NVN_COUNTER_TYPE_SAMPLES_PASSED;
        }
        case OP_JUMP: case OP_CALL: case OP_END: case OP_DRAW: case OP_MULTI_DRAW:
        case OP_UPDATE_UB: case OP_RESET_COUNTER: case OP_CLEAR_COLOR: case OP_CLEAR_DS:
        case OP_COPY_STRIDE:
        case OP_BEGIN: case OP_DRAW_IDX: case OP_SET_RT: case OP_VIEWPORTS:
        case OP_RENDER_COND: case OP_RAST_DISCARD:
        case OP_SCISSOR: case OP_SCISSORS: case OP_DEPTH_RANGE: case OP_DEPTH_RANGES:
        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM:
        case OP_BIND_VBUF: case OP_BIND_VBUF1: case OP_BIND_UBO: case OP_BIND_UBO_SMALL:
        case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_TEX1: case OP_BIND_SAMP:
        case OP_BIND_IMG: case OP_STENCIL: case OP_POLY_OFFSET: case OP_BLEND_COLOR:
        case OP_ALPHA_REF: case OP_PUSH_CONST: case OP_DEPTH_CLAMP: case OP_PRIM_RESTART:
        case OP_PATCH_SIZE: case OP_DEPTH_BOUNDS: case OP_VP_SWIZZLE:
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: return 0;
        default: return 1;
    }
}

// NVN2 s2/s3 queues a 16-byte samples-passed write. Replay supplies the
// resolved address before recording the report. Only cross reports when both
// addresses belong to physical pools and the pending bytes are disjoint.
// A resolve dispatch also invalidates the batch at the Vulkan command.
static void oot_mesh_report(uint64_t address) {
    if (oot_mesh.next == oot_mesh.count) return;
    int safe = address && address <= UINT64_MAX - 16 && vk_pool_has(address, 16);
    for (unsigned i = oot_mesh.next; safe && i < oot_mesh.count; ++i) {
        const oot_mesh_item *e = &oot_mesh.items[i];
        const uint64_t size = (e->count - 1) * e->stride + 8;
        safe = vk_pool_has(e->address, size) &&
               (address >= e->address + size || e->address >= address + 16);
    }
    if (!safe) { ++oot_mesh.alias; oot_mesh_drop(); }
}

static void oot_mesh_plan(const uint8_t *p, op_hdr h) {
    if (oot_mesh.planned >= sizeof oot_mesh.plan / sizeof *oot_mesh.plan) return;
    ++oot_mesh.scanned;
    uint64_t address, stride = 8;
    unsigned count = 1;
    if (h.op == OP_DRAW && h.size >= 8 + offsetof(p_draw, ind)) {
        p_draw t;
        const p_draw *d = draw_rec(p+8, h.size, &t);
        if (d->prim != DM_PRIM_MESH_TASKS || !d->ind || d->mdi_cnt || d->count > 1) return;
        address = d->ind;
    } else if (h.op == OP_MULTI_DRAW && h.size >= 8 + sizeof(p_multi_draw)) {
        p_multi_draw m;
        memcpy(&m, p+8, sizeof m);
        if (m.prim != DM_PRIM_MESH_TASKS || !m.ind || m.max <= 0 || m.max > OOT_MESH_RECORDS) return;
        count = (unsigned)m.max;
        address = m.ind;
        if (count > 1 && m.stride > 0) stride = (uint64_t)m.stride;
    } else {
        if (oot_mesh_boundary(p, h)) {
            oot_mesh.after = oot_mesh.scanned;
            oot_mesh.preceding = h.op;
        }
        return;
    }
    if ((address & 3) || stride < 8 || stride > UINT32_MAX || (stride & 3) ||
        address > UINT64_MAX - (count - 1) * stride - 8) return;
    if (oot_mesh.planned && oot_mesh.plan[oot_mesh.planned-1].after == oot_mesh.after) ++oot_mesh.same;
    else if (oot_mesh.preceding < OP_COUNT_) ++oot_mesh.cuts[oot_mesh.preceding];
    oot_mesh.plan[oot_mesh.planned++] = (oot_mesh_plan_item){p, address, stride, count,
        oot_mesh.scanned, oot_mesh.after, oot_mesh.preceding};
}

static void oot_mesh_convert(const uint8_t *op, int early) {
    oot_mesh_drop();
    if (!oot_mesh.enabled || oot_mesh.cursor >= oot_mesh.planned) return;
    if (g_tf_on || g_tf_in_pass || g_rc_skip) { ++oot_mesh.blocked; return; }
    unsigned n = 0, records = 0;
    const uint32_t after = oot_mesh.plan[oot_mesh.cursor].after;
    for (unsigned i = oot_mesh.cursor; i < oot_mesh.planned && n < OOT_MESH_ITEMS; ++i) {
        const oot_mesh_plan_item *e = &oot_mesh.plan[i];
        if (e->after != after || records + e->count > OOT_MESH_RECORDS) break;
        oot_mesh.items[n++] = (oot_mesh_item){.op=e->op, .address=e->address, .stride=e->stride, .count=e->count};
        records += e->count;
    }
    if (!n) return;
    if (!early) {
        // S64 can defer a game's barrier. The first indirect draw must close
        // its pass anyway. Only batch here if another draw can share the copy.
        if (n < 2 || oot_mesh.items[0].op != op) { ++oot_mesh.singles; return; }
        vk_end_pass();
    } else if (S.pass_open) return;
    // g_rcg_on selects a predicate for the draw. Only g_rcg_cb denotes an
    // actual open conditional block. The original per-draw copy is likewise
    // unconditional; rcg_begin is still issued solely at the draw.
    if (g_rcg_cb) { ++oot_mesh.blocked; return; }
    VkCommandBuffer cb = vk_cmd();
    VkDeviceSize alignment = V.props.limits.minStorageBufferOffsetAlignment;
    if (alignment < 4) alignment = 4;
    // Resolve every source first: its first materialization can record work.
    for (unsigned i = 0; i < n; ++i) {
        oot_mesh_item *e = &oot_mesh.items[i];
        const uint64_t size = (e->count - 1) * e->stride + 8;
        if (vk_ubd_overlaps(e->address, size) || vk_occ2_unres_in(e->address, size) ||
            !vk_buf_at(e->address, size, &e->src, &e->src_offset) ||
            (e->src_offset & 3)) { ++oot_mesh.unbound; n = i; break; }
    }
    if (!n || cb != vk_cmd_peek() || S.pass_open) return;
    vk_img_barrier_all(cb);
    for (unsigned i = 0; i < n; ++i) {
        oot_mesh_item *e = &oot_mesh.items[i];
        e->args.range = 16ull * e->count;
        uint32_t *dst = vk_scratch(e->args.range, alignment, &e->args.buffer, &e->args.offset);
        // Per-draw descriptor points at {count, 1, 1, firstTask}. The GPU owns
        // both guest words. In particular never read the count on the CPU.
        for (unsigned j = 0; j < e->count; ++j) dst[4*j+1] = dst[4*j+2] = 1;
        for (unsigned base = 0; base < e->count; base += 64) {
            VkBufferCopy regions[128];
            unsigned len = e->count - base > 64 ? 64 : e->count - base;
            for (unsigned k = 0; k < len; ++k) {
                VkDeviceSize src = e->src_offset + (base + k) * e->stride;
                VkDeviceSize to = e->args.offset + (base + k) * 16ull;
                regions[2*k] = (VkBufferCopy){src, to, 4};
                regions[2*k+1] = (VkBufferCopy){src+4, to+12, 4};
            }
            vkCmdCopyBuffer(cb, e->src, e->args.buffer, 2 * len, regions);
        }
    }
    vk_img_barrier_all(cb);
    oot_mesh.cmd = cb;
    oot_mesh.generation = g_cmd_gen;
    vk_oot_mesh_write = oot_mesh_transfer;
    oot_mesh.count = n;
    oot_mesh.prepared += n;
    ++oot_mesh.batches;
    if (early) ++oot_mesh.early;
}

// Rescan after a possible writer as in Longshot. Never close an unrelated
// render pass just for speculation. If a pass is still open, delay until
// the first indirect draw, which already requires the conversion.
static void oot_mesh_replay(const uint8_t *p, op_hdr h) {
    ++oot_mesh.serial;
    if (oot_mesh.next < oot_mesh.count && oot_mesh_boundary(p, h)) oot_mesh_drop();
    while (oot_mesh.cursor < oot_mesh.planned && oot_mesh.plan[oot_mesh.cursor].serial < oot_mesh.serial)
        ++oot_mesh.cursor;
    if (oot_mesh.cursor >= oot_mesh.planned) return;
    const oot_mesh_plan_item *e = &oot_mesh.plan[oot_mesh.cursor];
    if (e->serial == oot_mesh.serial && e->op != p) {
        oot_mesh_drop();
        oot_mesh.planned = 0;
        return;
    }
    if (e->after + 1 == oot_mesh.serial && !S.pass_open && !oot_mesh_boundary(p, h))
        oot_mesh_convert(p, 1);
}

static int oot_mesh_take(const uint8_t *op, uint64_t address, uint64_t stride, unsigned count,
                         VkBuffer src, VkDeviceSize offset, VkDescriptorBufferInfo *args) {
    if (!oot_mesh.enabled) return 0;
    if (oot_mesh.cursor >= oot_mesh.planned || oot_mesh.plan[oot_mesh.cursor].op != op ||
        oot_mesh.plan[oot_mesh.cursor].serial != oot_mesh.serial) {
        oot_mesh_drop();
        ++oot_mesh.fallback;
        return 0;
    }
    if (oot_mesh.next == oot_mesh.count) oot_mesh_convert(op, 0);
    if (oot_mesh.next < oot_mesh.count) {
        if (oot_mesh.cmd != vk_cmd_peek() || oot_mesh.generation != g_cmd_gen || g_tf_on || g_tf_in_pass)
            ++oot_mesh.changed;
        else {
            oot_mesh_item *e = &oot_mesh.items[oot_mesh.next];
            if (e->op == op && e->address == address && e->stride == stride && e->count == count &&
                e->src == src && e->src_offset == offset && !vk_ubd_overlaps(address, (e->count-1)*e->stride + 8)) {
                *args = e->args;
                if (oot_mesh.next) ++oot_mesh.grouped;
                if (++oot_mesh.next == oot_mesh.count) vk_oot_mesh_write = NULL;
                ++oot_mesh.taken;
                return 1;
            }
            ++oot_mesh.mismatches;
        }
    }
    oot_mesh_drop();
    ++oot_mesh.fallback;
    return 0;
}
