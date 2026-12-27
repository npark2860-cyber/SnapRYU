// SPDX-License-Identifier: GPL-3.0-or-later
// Build with the same -D/-include/-I flags as the SW2 gfx_vk_exec.c target,
// adding -UNDEBUG. Uses the actual NVN command ABI and a mock GPU copy.
#include "../gfx_vk.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#undef VKLOG
#define VKLOG(...) ((void)0)

static struct { int pass_open; } S;
static uint64_t g_cmd_gen, g_tex_frame, seq;
static int g_tf_on, g_tf_in_pass, g_rc_skip, on, pending, bars;
static VkCommandBuffer g_rcg_cb;
static _Alignas(4096) uint8_t stream[4096];
static uint32_t guest[8192], scratch[65536];
static size_t used;
static VkCommandBuffer cmd = (VkCommandBuffer)1;
static const VkBuffer source = (VkBuffer)2, dest = (VkBuffer)3;
vkdev_t V;
_Thread_local void (*vk_oot_mesh_write)(VkBuffer, VkDeviceSize, VkDeviceSize);
int g_occ2 = 3;
int vk_pool_has(uint64_t addr, uint64_t n) { return addr < sizeof guest && n <= sizeof guest - addr; }
int vk_occ2_unres_in(uint64_t addr, uint64_t n) { return 0; }
int nvnh_oot_gpu_active(void) { return on; }
int vk_eden_mode(void) { return 1; }
int vk_ubd_overlaps(uint64_t addr, uint64_t n) { return pending; }
void vk_end_pass(void) { S.pass_open = 0; g_rcg_cb = VK_NULL_HANDLE; }
VkCommandBuffer vk_cmd(void) { return cmd; }
VkCommandBuffer vk_cmd_peek(void) { return cmd; }
uint64_t vk_nondraw_seq(void) { return seq; }
void vk_img_barrier_all(VkCommandBuffer cb) { assert(cb == cmd && !S.pass_open); ++bars; }
int vk_buf_at(uint64_t addr, uint64_t n, VkBuffer *buf, VkDeviceSize *off) {
    if (addr >= sizeof guest || n > sizeof guest - addr) return 0;
    *buf = source;
    *off = addr;
    return 1;
}
void *vk_scratch(VkDeviceSize n, VkDeviceSize align, VkBuffer *b, VkDeviceSize *off) {
    used = (used + align - 1) & ~(align - 1);
    assert(used + n <= sizeof scratch);
    *off = used;
    used += n;
    *b = dest;
    return (uint8_t*)scratch + *off;
}
static VKAPI_ATTR void VKAPI_CALL copy(VkCommandBuffer cb, VkBuffer src, VkBuffer dst,
                                        uint32_t n, const VkBufferCopy *r) {
    assert(cb == cmd && src == source && dst == dest && !S.pass_open && n <= 128);
    ++seq;
    for (unsigned j = 0; j < n; ++j) {
        assert(r[j].size == 4 && r[j].srcOffset + 4 <= sizeof guest && r[j].dstOffset + 4 <= used);
        memcpy((uint8_t*)scratch + r[j].dstOffset, (uint8_t*)guest + r[j].srcOffset, 4);
    }
}
PFN_vkCmdCopyBuffer vkCmdCopyBuffer = copy;
#include "../oot_mesh_batch.h"

static size_t pos;
static uint8_t *emit(uint32_t op, const void *data, uint32_t n) {
    op_hdr h = {op, n + 8};
    uint8_t *p = stream + pos;
    assert(pos + h.size <= sizeof stream && !(n & 7));
    memcpy(p, &h, sizeof h);
    if (n) memcpy(p + 8, data, n);
    pos += h.size;
    return p;
}
static op_hdr read_header(const uint8_t *p) {
    op_hdr h;
    memcpy(&h, p, sizeof h);
    return h;
}
static void start(void) {
    oot_mesh_begin();
    if (!oot_mesh.enabled) return;
    for (size_t i = 0; i < pos; ) {
        op_hdr h = read_header(stream+i);
        assert(h.size >= 8 && i+h.size <= pos);
        oot_mesh_plan(stream+i, h);
        i += h.size;
    }
    oot_mesh_replay(stream, read_header(stream));
    oot_mesh_replay(stream+16, read_header(stream+16));
}
static void advance_to_second(uint8_t *mid, uint8_t *b) {
    oot_mesh_replay(mid, read_header(mid));
    oot_mesh_replay(b, read_header(b));
}
int main(void) {
    nvn_eden_bind binds[2] = {{.kind=NVN_EB_SSBO, .cbuf=0xff}, {.kind=NVN_EB_TEX}};
    nvn_eden_pipeline_info info = {.num_binds=2, .binds=binds};
    assert(oot_mesh_pipeline_flags(&info) & OOT_PIPE_WRITE);
    binds[0].raw_readonly = 1;
    assert(!(oot_mesh_pipeline_flags(&info) & OOT_PIPE_WRITE));
    binds[0].is_atomic = 1;
    assert(oot_mesh_pipeline_flags(&info) & OOT_PIPE_WRITE);
    binds[0].is_atomic = 0;
    binds[1].kind = NVN_EB_IMG;
    assert(oot_mesh_pipeline_flags(&info) & OOT_PIPE_WRITE);
    binds[1].kind = NVN_EB_SSBO;
    binds[1].is_written = 1;
    assert(oot_mesh_pipeline_flags(&info) & OOT_PIPE_WRITE);
    V.props.limits.minStorageBufferOffsetAlignment = 256;
    uint64_t word = 0;
    p_draw one = {.prim=DM_PRIM_MESH_TASKS, .ind=8};
    p_multi_draw multi = {.ind=64, .cnt=32, .stride=12, .max=65, .prim=DM_PRIM_MESH_TASKS};
    guest[2] = 19;
    guest[3] = 357;
    for (unsigned i = 0; i < 65; ++i) {
        guest[16+3*i] = 2*i;
        guest[17+3*i] = 101+i;
    }
    emit(OP_BARRIER, &word, 8);
    uint8_t *a = emit(OP_DRAW, &one, sizeof one);
    uint8_t *mid = emit(OP_RENDER_COND, &word, 8);
    uint8_t *b = emit(OP_MULTI_DRAW, &multi, sizeof multi);
    emit(OP_END, NULL, 0);
    start();
    assert(!oot_mesh.enabled && !bars && !used);
    on = 1;
    start();
    if (getenv("DM_VK_OOT_MESH_BATCH") && *getenv("DM_VK_OOT_MESH_BATCH") == '0') {
        assert(!oot_mesh.enabled && !bars && !used);
        puts("PASS mesh disabled");
        return 0;
    }
    assert(oot_mesh.count == 2 && oot_mesh.prepared == 2 && bars == 2 && seq == 3);
    VkDescriptorBufferInfo desc;
    assert(oot_mesh_take(a, 8, 8, 1, source, 8, &desc));
    assert(desc.buffer == dest && desc.range == 16 && desc.offset == 0);
    assert(scratch[0] == 19 && scratch[1] == 1 && scratch[2] == 1 && scratch[3] == 357);
    advance_to_second(mid, b);
    assert(oot_mesh_take(b, 64, 12, 65, source, 64, &desc));
    assert(oot_mesh.taken == 2 && oot_mesh.grouped == 1);
    assert(desc.offset == 256 && desc.range == 65 * 16);
    for (unsigned i = 0; i < 65; ++i) {
        unsigned j = (unsigned)desc.offset / 4 + i * 4;
        assert(scratch[j] == 2*i && scratch[j+1] == 1 && scratch[j+2] == 1 && scratch[j+3] == 101+i);
    }
    g_rcg_cb = cmd;
    start();
    assert(!oot_mesh.count);
    S.pass_open = 1; // deferred game barrier
    assert(oot_mesh_take(a, 8, 8, 1, source, 8, &desc) && !S.pass_open);
    assert(vk_oot_mesh_write);
    vk_oot_mesh_write(dest, 64, 16);
    vk_oot_mesh_write(source, 48, 16);
    vk_oot_mesh_write(source, 64+64*12+8, VK_WHOLE_SIZE);
    assert(oot_mesh.count == 2);
    vk_oot_mesh_write(source, 63, 2);
    assert(!oot_mesh.count && !vk_oot_mesh_write);
    advance_to_second(mid, b);
    assert(!oot_mesh_take(b, 64, 12, 65, source, 64, &desc));
    start();
    vk_oot_mesh_write(VK_NULL_HANDLE, 0, 0);
    assert(!oot_mesh.count && !vk_oot_mesh_write);
    start();
    ++g_cmd_gen;
    assert(!oot_mesh_take(a, 8, 8, 1, source, 8, &desc));
    start();
    cmd = (VkCommandBuffer)4;
    assert(!oot_mesh_take(a, 8, 8, 1, source, 8, &desc));
    start();
    assert(!oot_mesh_take(a, 8, 8, 1, source, 16, &desc));
    pending = 1;
    start();
    assert(!oot_mesh.count);
    pending = 0;
    g_tf_on = 1;
    start();
    assert(!oot_mesh.count);
    g_tf_on = 0;
    const uint32_t stop[] = {OP_DISPATCH,OP_BARRIER,OP_REPORT_COUNTER,
                             OP_COPY_B2B,OP_SIGNAL_EVENT,OP_TF_STATE,OP_COUNT_,UINT32_MAX};
    for (unsigned i = 0; i < sizeof stop / sizeof *stop; ++i) {
        memcpy(mid, &stop[i], 4);
        start();
        assert(oot_mesh.planned == 2 && oot_mesh.count == 1);
    }
    const uint32_t cross[] = {OP_BEGIN,OP_JUMP,OP_CALL,OP_RESET_COUNTER,OP_UPDATE_UB,OP_CLEAR_COLOR};
    for (unsigned i=0; i<sizeof cross/sizeof *cross; ++i) {
        memcpy(mid, &cross[i], 4);
        start();
        assert(oot_mesh.count == 2 && oot_mesh_take(a,8,8,1,source,8,&desc));
        advance_to_second(mid, b);
        pending = cross[i] == OP_UPDATE_UB;
        assert(oot_mesh_take(b,64,12,65,source,64,&desc) == !pending);
        pending = 0;
    }
    start();
    uint64_t report[] = {0, NVN_COUNTER_TYPE_SAMPLES_PASSED, 2048};
    assert(!oot_mesh_boundary((const uint8_t *)report, (op_hdr){OP_REPORT_COUNTER,24}));
    g_occ2 = 1;
    assert(oot_mesh_boundary((const uint8_t *)report, (op_hdr){OP_REPORT_COUNTER,24}));
    g_occ2 = 3;
    oot_mesh_report(2048);
    assert(oot_mesh.count == 2);
    oot_mesh_report(64-8);
    assert(!oot_mesh.count);
    start();
    oot_mesh_replay(a,read_header(a));
    oot_mesh_replay(mid,read_header(mid));
    assert(!oot_mesh.planned && !oot_mesh.count);
    oot_mesh_begin();
    oot_mesh_plan(a, (op_hdr){OP_DRAW,8});
    assert(!oot_mesh.planned);
    multi.stride = INT64_MAX;
    memcpy(b+8, &multi, sizeof multi);
    oot_mesh_plan(b,read_header(b));
    assert(!oot_mesh.planned);
    multi.stride = 12;
    multi.ind = UINT64_MAX-3;
    memcpy(b+8, &multi, sizeof multi);
    oot_mesh_plan(b,read_header(b));
    assert(!oot_mesh.planned);
    on = 0;
    oot_mesh_begin();
    assert(!oot_mesh.enabled && !oot_mesh.taken);
    puts("PASS OoT mesh gate, barriers, count/firstTask, 65 records, conditional/deferred draw, GMEM hazards and bounds");
    return 0;
}
