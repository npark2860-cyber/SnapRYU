#include "nvn_replay_lease.h"
#include "nvn_memory_transfer.h"
// Windows port (from the Android port's), Vulkan backend: device, memory pools, submissions, completion (see gfx_vk.h).
//   Memory pools: NVN gives the GPU the game's own memory (GPU address = CPU address). Where the driver offers VK_EXT_external_memory_host, each pool's own pages
//   are imported as a VkBuffer (the Android port replaced them with an AHardwareBuffer's instead): the game's pointer is GPU memory. A pool the driver refuses keeps
//   its pages and gets a GPU copy refreshed before every submission (vk_pools_sync), correct but slow, reported once.
//   Submissions: a ring of slots, each with a command pool (upload + main command buffers), descriptor pools, scratch memory and objects freed once the GPU has
//   passed it. A submission signals a timeline semaphore with its fence; a completion thread waits for it and then applies what the CPU may see of its work
//   (event writes, counter reports), as nvn_mtl.m does in its completion handler.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "gfx_vk.h"
#include "nvn_hmap.h"
#include "nvn_dirty.h"
#include "nvn_timestamp.h"   // r79: counter timestamps are 614.4 MHz ticks (384 per 625 ns), as hle_nvn.c nvnDeviceGetTimestampInNanoseconds reads them
#include <dlfcn.h>
#include <errno.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/clonefile.h>
#include <time.h>
#include <unistd.h>

#define VK_DEF(f) PFN_##f f;
VK_FNS(VK_DEF) VK_DEV_FNS(VK_DEF)
static PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr;
// s63 (apply_s63.py has the reasoning): GPU work recorded so far (all threads), counted by wrappers over the device's vkCmd* entry points that read or
// write memory, and over command buffer begin / end; vk_img_barrier_all leaves out a full barrier with none since the last one in the same command buffer
static _Atomic int g_s63_mode;   // s64a: default 0 (run 93: no change in fps or GPU time)
//   // DM_VK_S63 (gfx_vk_exec.c x_read, live): 1 dedup, 2 write-only source access
static uint64_t g_s63_work, g_s63_kept, g_s63_skip;
static _Thread_local uint64_t tl_nondraw;   // passbar (gfx_vk_exec.c begin_pass): GPU work other than draws this thread recorded (copies, fills, clears, dispatches, transform feedback)
int vk_set_barrier_mode(int mode) {
    int old = atomic_load_explicit(&g_s63_mode, memory_order_relaxed);
    if (old != mode) {
        __atomic_add_fetch(&g_s63_work, 1, __ATOMIC_RELAXED);
        atomic_store_explicit(&g_s63_mode, mode, memory_order_release);
    }
    return old;
}
#define S63_WORK_0() do { if (atomic_load_explicit(&g_s63_mode, memory_order_relaxed) & 1) \
    __atomic_add_fetch(&g_s63_work, 1, __ATOMIC_RELAXED); } while (0)
// cbar2: back-to-back memory-only barriers merged per command buffer and flushed right before the next GPU work in that buffer. DM_VK_CBAR2=0 off
typedef struct { VkCommandBuffer cb; VkPipelineStageFlags src, dst; VkAccessFlags sa, da; int n; } bpend_t;
enum { BPEND_N = 16 };
static bpend_t g_bpend[BPEND_N]; static _Atomic int g_nbpend; static pthread_mutex_t g_bpend_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_bmerge_held, g_bmerge_rec, g_bmerge_abs;
static int g_cbar2 = -1;
static int cbar2_on(void) { if (g_cbar2 < 0) g_cbar2 = dm_env_bool("DM_VK_CBAR2", 1); return g_cbar2; }
static PFN_vkCmdPipelineBarrier s63o_vkCmdPipelineBarrier;
// cbguard: tracks command buffer recording state from begin/end and logs any barrier into an ended buffer. DM_VK_CBGUARD=0 off
enum { CBG_N = 8192 };
static _Atomic(uintptr_t) g_cbg_key[CBG_N]; static _Atomic int g_cbg_st[CBG_N];
static int cbg_on(void) { static int on = -1; if (on < 0) on = dm_env_bool("DM_VK_CBGUARD", 1); return on; }
static int cbg_slot(VkCommandBuffer cb, int insert) {
    const uintptr_t k = (uintptr_t)cb; if (!k) return -1;
    size_t i = (size_t)(((uint64_t)k * 0x9E3779B97F4A7C15ull) >> 51) & (CBG_N - 1);
    for (int p = 0; p < CBG_N; p++, i = (i + 1) & (CBG_N - 1)) {
        uintptr_t cur = atomic_load_explicit(&g_cbg_key[i], memory_order_acquire);
        if (cur == k) return (int)i;
        if (!cur) { if (!insert) return -1; uintptr_t z = 0; if (atomic_compare_exchange_strong(&g_cbg_key[i], &z, k) || z == k) return (int)i; }
    }
    return -1;
}
static void cbg_set(VkCommandBuffer cb, int recording) { if (!cbg_on()) return; const int i = cbg_slot(cb, 1); if (i >= 0) atomic_store_explicit(&g_cbg_st[i], recording, memory_order_release); }
static int cbg_refuse(VkCommandBuffer cb, const char *where, VkPipelineStageFlags s, VkPipelineStageFlags d, uint32_t nb, uint32_t ni) {
    if (!cbg_on()) return 0;
    const int i = cbg_slot(cb, 0); if (i < 0 || atomic_load_explicit(&g_cbg_st[i], memory_order_acquire)) return 0;
    static _Atomic uint64_t n; const uint64_t c = atomic_fetch_add(&n, 1) + 1;
    if (c <= 16 || !(c & (c - 1))) { VKLOG("cbguard: a %s barrier into command buffer %p, which is not recording (ended); recorded as before, log only (stages %#x -> %#x, %u buffer and %u image barriers; %llu so far; DM_VK_CBGUARD=0 off)",
        where, (void *)cb, (unsigned)s, (unsigned)d, nb, ni, (unsigned long long)c); }
    return 0;
}
static void bpend_flush(VkCommandBuffer cb) {
    if (!atomic_load_explicit(&g_nbpend, memory_order_acquire)) return;
    bpend_t p = {0}; pthread_mutex_lock(&g_bpend_mu);
    for (int i = 0; i < BPEND_N; i++) if (g_bpend[i].n && g_bpend[i].cb == cb) { p = g_bpend[i]; g_bpend[i].n = 0; atomic_fetch_sub(&g_nbpend, 1); break; }
    pthread_mutex_unlock(&g_bpend_mu);
    if (!p.n) return;
    if (cbg_refuse(cb, "held", p.src, p.dst, 0, 0)) return;
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, p.sa, p.da};
    PFN_vkCmdPipelineBarrier f = s63o_vkCmdPipelineBarrier ? s63o_vkCmdPipelineBarrier : vkCmdPipelineBarrier;
    f(cb, p.src, p.dst, 0, 1, &m, 0, NULL, 0, NULL); g_bmerge_rec++;
}
static VkCommandBuffer g_main_cb; static int g_main_dirty;
static inline void main_mark_dirty(VkCommandBuffer cb) { if (cb && cb == g_main_cb) g_main_dirty = 1; }
static int bpend_hold(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags sa, VkAccessFlags da) {
    if (!cbar2_on() || !cb) return 0;
    main_mark_dirty(cb);
    pthread_mutex_lock(&g_bpend_mu); int k = -1, fr = -1;
    for (int i = 0; i < BPEND_N && k < 0; i++) { if (g_bpend[i].n && g_bpend[i].cb == cb) k = i; else if (!g_bpend[i].n && fr < 0) fr = i; }
    if (k < 0 && fr < 0) { pthread_mutex_unlock(&g_bpend_mu); return 0; }
    if (k >= 0) { bpend_t *p = &g_bpend[k]; p->src |= src; p->dst |= dst; p->sa |= sa; p->da |= da; p->n++; g_bmerge_abs++; }
    else { g_bpend[fr] = (bpend_t){cb, src, dst, sa, da, 1}; atomic_fetch_add(&g_nbpend, 1); }
    g_bmerge_held++; pthread_mutex_unlock(&g_bpend_mu); return 1;
}
#if defined(DM_SNAPRYU)
_Thread_local void (*vk_oot_stage_flush)(VkCommandBuffer);
#define OOT_STAGE_END(cb) do { if (vk_oot_stage_flush) vk_oot_stage_flush(cb); } while (0)
#else
#define OOT_STAGE_END(cb) ((void)0)
#endif
#define S63_WORK() do { OOT_STAGE_END(cb); main_mark_dirty(cb); S63_WORK_0(); bpend_flush(cb); } while (0)
// The pass hazard counter still covers every non-draw command. A queued
// conversion only depends on writes to its source buffers. Image-only
// operations and transfers to unrelated scratch do not alter those bytes.
#if defined(DM_SNAPRYU)
_Thread_local void (*vk_oot_mesh_write)(VkBuffer, VkDeviceSize, VkDeviceSize);
#define OOT_BUFFER_WRITE(b,o,n) do { if (vk_oot_mesh_write) vk_oot_mesh_write(b,o,n); } while (0)
#define OOT_COPY_WRITES(b,n,r) do { if (vk_oot_mesh_write) { \
    for (uint32_t j = 0; j < (n) && vk_oot_mesh_write; ++j) \
        vk_oot_mesh_write(b, (r)[j].dstOffset, (r)[j].size); } } while (0)
#else
#define OOT_BUFFER_WRITE(b,o,n) ((void)0)
#define OOT_COPY_WRITES(b,n,r) ((void)0)
#endif
static PFN_vkCmdCopyBuffer s63o_vkCmdCopyBuffer; static void VKAPI_PTR s63w_vkCmdCopyBuffer(VkCommandBuffer cb, VkBuffer a, VkBuffer b, uint32_t n, const VkBufferCopy *r) { OOT_COPY_WRITES(b,n,r); tl_nondraw++; S63_WORK(); s63o_vkCmdCopyBuffer(cb, a, b, n, r); }
static PFN_vkCmdCopyBufferToImage s63o_vkCmdCopyBufferToImage; static void VKAPI_PTR s63w_vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer a, VkImage b, VkImageLayout l, uint32_t n, const VkBufferImageCopy *r) { tl_nondraw++; S63_WORK(); s63o_vkCmdCopyBufferToImage(cb, a, b, l, n, r); }
static PFN_vkCmdCopyImageToBuffer s63o_vkCmdCopyImageToBuffer; static void VKAPI_PTR s63w_vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage a, VkImageLayout l, VkBuffer b, uint32_t n, const VkBufferImageCopy *r) { OOT_BUFFER_WRITE(b,0,VK_WHOLE_SIZE); tl_nondraw++; S63_WORK(); s63o_vkCmdCopyImageToBuffer(cb, a, l, b, n, r); }
static PFN_vkCmdCopyImage s63o_vkCmdCopyImage; static void VKAPI_PTR s63w_vkCmdCopyImage(VkCommandBuffer cb, VkImage a, VkImageLayout la, VkImage b, VkImageLayout lb, uint32_t n, const VkImageCopy *r) { tl_nondraw++; S63_WORK(); s63o_vkCmdCopyImage(cb, a, la, b, lb, n, r); }
static PFN_vkCmdBlitImage s63o_vkCmdBlitImage; static void VKAPI_PTR s63w_vkCmdBlitImage(VkCommandBuffer cb, VkImage a, VkImageLayout la, VkImage b, VkImageLayout lb, uint32_t n, const VkImageBlit *r, VkFilter f) { tl_nondraw++; S63_WORK(); s63o_vkCmdBlitImage(cb, a, la, b, lb, n, r, f); }
static PFN_vkCmdResolveImage s63o_vkCmdResolveImage; static void VKAPI_PTR s63w_vkCmdResolveImage(VkCommandBuffer cb, VkImage a, VkImageLayout la, VkImage b, VkImageLayout lb, uint32_t n, const VkImageResolve *r) { tl_nondraw++; S63_WORK(); s63o_vkCmdResolveImage(cb, a, la, b, lb, n, r); }
static PFN_vkCmdFillBuffer s63o_vkCmdFillBuffer; static void VKAPI_PTR s63w_vkCmdFillBuffer(VkCommandBuffer cb, VkBuffer a, VkDeviceSize o, VkDeviceSize s, uint32_t v) { OOT_BUFFER_WRITE(a,o,s); tl_nondraw++; S63_WORK(); s63o_vkCmdFillBuffer(cb, a, o, s, v); }
static PFN_vkCmdUpdateBuffer s63o_vkCmdUpdateBuffer; static void VKAPI_PTR s63w_vkCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer a, VkDeviceSize o, VkDeviceSize s, const void *p) { OOT_BUFFER_WRITE(a,o,s); tl_nondraw++; S63_WORK(); s63o_vkCmdUpdateBuffer(cb, a, o, s, p); }
static PFN_vkCmdClearColorImage s63o_vkCmdClearColorImage; static void VKAPI_PTR s63w_vkCmdClearColorImage(VkCommandBuffer cb, VkImage a, VkImageLayout l, const VkClearColorValue *c, uint32_t n, const VkImageSubresourceRange *r) { tl_nondraw++; S63_WORK(); s63o_vkCmdClearColorImage(cb, a, l, c, n, r); }
static PFN_vkCmdClearDepthStencilImage s63o_vkCmdClearDepthStencilImage; static void VKAPI_PTR s63w_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage a, VkImageLayout l, const VkClearDepthStencilValue *c, uint32_t n, const VkImageSubresourceRange *r) { tl_nondraw++; S63_WORK(); s63o_vkCmdClearDepthStencilImage(cb, a, l, c, n, r); }
static PFN_vkCmdClearAttachments s63o_vkCmdClearAttachments; static void VKAPI_PTR s63w_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment *a, uint32_t nr, const VkClearRect *r) { S63_WORK(); s63o_vkCmdClearAttachments(cb, na, a, nr, r); }
static PFN_vkCmdBeginRenderPass s63o_vkCmdBeginRenderPass; static void VKAPI_PTR s63w_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *i, VkSubpassContents c) { S63_WORK(); s63o_vkCmdBeginRenderPass(cb, i, c); }
static PFN_vkCmdEndRenderPass s63o_vkCmdEndRenderPass; static void VKAPI_PTR s63w_vkCmdEndRenderPass(VkCommandBuffer cb) { S63_WORK(); s63o_vkCmdEndRenderPass(cb); }
static PFN_vkCmdBeginRendering s63o_vkCmdBeginRendering; static void VKAPI_PTR s63w_vkCmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo *i) { S63_WORK(); s63o_vkCmdBeginRendering(cb, i); }
static PFN_vkCmdEndRendering s63o_vkCmdEndRendering; static void VKAPI_PTR s63w_vkCmdEndRendering(VkCommandBuffer cb) { S63_WORK(); s63o_vkCmdEndRendering(cb); }
static PFN_vkCmdDraw s63o_vkCmdDraw; static void VKAPI_PTR s63w_vkCmdDraw(VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, uint32_t d) { S63_WORK(); s63o_vkCmdDraw(cb, a, b, c, d); }
static PFN_vkCmdDrawIndexed s63o_vkCmdDrawIndexed; static void VKAPI_PTR s63w_vkCmdDrawIndexed(VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e) { S63_WORK(); s63o_vkCmdDrawIndexed(cb, a, b, c, d, e); }
static PFN_vkCmdDrawIndirect s63o_vkCmdDrawIndirect; static void VKAPI_PTR s63w_vkCmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { S63_WORK(); s63o_vkCmdDrawIndirect(cb, b, o, n, s); }
static PFN_vkCmdDrawIndexedIndirect s63o_vkCmdDrawIndexedIndirect; static void VKAPI_PTR s63w_vkCmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s) { S63_WORK(); s63o_vkCmdDrawIndexedIndirect(cb, b, o, n, s); }
static PFN_vkCmdDrawIndirectCount s63o_vkCmdDrawIndirectCount; static void VKAPI_PTR s63w_vkCmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cb2, VkDeviceSize co, uint32_t n, uint32_t s) { S63_WORK(); s63o_vkCmdDrawIndirectCount(cb, b, o, cb2, co, n, s); }
static PFN_vkCmdDrawIndexedIndirectCount s63o_vkCmdDrawIndexedIndirectCount; static void VKAPI_PTR s63w_vkCmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cb2, VkDeviceSize co, uint32_t n, uint32_t s) { S63_WORK(); s63o_vkCmdDrawIndexedIndirectCount(cb, b, o, cb2, co, n, s); }
static PFN_vkCmdDispatch s63o_vkCmdDispatch; static void VKAPI_PTR s63w_vkCmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) { OOT_BUFFER_WRITE(VK_NULL_HANDLE,0,0); tl_nondraw++; S63_WORK(); s63o_vkCmdDispatch(cb, x, y, z); }
static PFN_vkCmdDispatchIndirect s63o_vkCmdDispatchIndirect; static void VKAPI_PTR s63w_vkCmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) { OOT_BUFFER_WRITE(VK_NULL_HANDLE,0,0); tl_nondraw++; S63_WORK(); s63o_vkCmdDispatchIndirect(cb, b, o); }
static PFN_vkCmdResetQueryPool s63o_vkCmdResetQueryPool; static void VKAPI_PTR s63w_vkCmdResetQueryPool(VkCommandBuffer cb, VkQueryPool q, uint32_t f, uint32_t n) { main_mark_dirty(cb); S63_WORK_0(); bpend_flush(cb); s63o_vkCmdResetQueryPool(cb, q, f, n); }
static PFN_vkCmdWriteTimestamp s63o_vkCmdWriteTimestamp; static void VKAPI_PTR s63w_vkCmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits s, VkQueryPool q, uint32_t i) { main_mark_dirty(cb); S63_WORK_0(); bpend_flush(cb); s63o_vkCmdWriteTimestamp(cb, s, q, i); }
static PFN_vkCmdBeginQuery s63o_vkCmdBeginQuery; static void VKAPI_PTR s63w_vkCmdBeginQuery(VkCommandBuffer cb, VkQueryPool q, uint32_t i, VkQueryControlFlags f) { S63_WORK(); s63o_vkCmdBeginQuery(cb, q, i, f); }
static PFN_vkCmdEndQuery s63o_vkCmdEndQuery; static void VKAPI_PTR s63w_vkCmdEndQuery(VkCommandBuffer cb, VkQueryPool q, uint32_t i) { S63_WORK(); s63o_vkCmdEndQuery(cb, q, i); }
static PFN_vkCmdBeginTransformFeedbackEXT s63o_vkCmdBeginTransformFeedbackEXT; static void VKAPI_PTR s63w_vkCmdBeginTransformFeedbackEXT(VkCommandBuffer cb, uint32_t f, uint32_t n, const VkBuffer *b, const VkDeviceSize *o) { OOT_BUFFER_WRITE(VK_NULL_HANDLE,0,0); tl_nondraw++; S63_WORK(); s63o_vkCmdBeginTransformFeedbackEXT(cb, f, n, b, o); }
static PFN_vkCmdEndTransformFeedbackEXT s63o_vkCmdEndTransformFeedbackEXT; static void VKAPI_PTR s63w_vkCmdEndTransformFeedbackEXT(VkCommandBuffer cb, uint32_t f, uint32_t n, const VkBuffer *b, const VkDeviceSize *o) { OOT_BUFFER_WRITE(VK_NULL_HANDLE,0,0); tl_nondraw++; S63_WORK(); s63o_vkCmdEndTransformFeedbackEXT(cb, f, n, b, o); }
static void VKAPI_PTR s63w_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags f, uint32_t nm, const VkMemoryBarrier *m, uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    if (nb || ni) OOT_STAGE_END(cb);
    main_mark_dirty(cb); S63_WORK_0();
    if (!f && !nb && !ni && nm <= 1) {   // cbar2: memory only: held, merged with the next ones until GPU work in cb
        VkAccessFlags sa = 0, da = 0; if (nm) { sa = m[0].srcAccessMask; da = m[0].dstAccessMask; }
        if (bpend_hold(cb, s, d, sa, da)) return; }
    if (cbg_refuse(cb, "direct", s, d, nb, ni)) return;   // cbguard
    bpend_flush(cb); s63o_vkCmdPipelineBarrier(cb, s, d, f, nm, m, nb, b, ni, im); }
static void bpend_drop(VkCommandBuffer cb) {
    if (!atomic_load_explicit(&g_nbpend, memory_order_acquire)) return;
    pthread_mutex_lock(&g_bpend_mu); for (int i = 0; i < BPEND_N; i++) if (g_bpend[i].n && g_bpend[i].cb == cb) { g_bpend[i].n = 0; atomic_fetch_sub(&g_nbpend, 1); } pthread_mutex_unlock(&g_bpend_mu);
}
static PFN_vkBeginCommandBuffer s63o_vkBeginCommandBuffer; static VkResult VKAPI_PTR s63w_vkBeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *i) { S63_WORK_0(); bpend_drop(cb); const VkResult r = s63o_vkBeginCommandBuffer(cb, i); cbg_set(cb, r == VK_SUCCESS); return r; }
static PFN_vkEndCommandBuffer s63o_vkEndCommandBuffer; static VkResult VKAPI_PTR s63w_vkEndCommandBuffer(VkCommandBuffer cb) { S63_WORK(); const VkResult r = s63o_vkEndCommandBuffer(cb); cbg_set(cb, 0); return r; }
void vk_bar_flush(VkCommandBuffer cb) { OOT_STAGE_END(cb); bpend_flush(cb); }   // cbar2: before GPU work recorded through no wrapper (gfx_vk_exec.c mesh draws)
uint64_t vk_bmerge(int k) { return k == 0 ? g_bmerge_held : k == 1 ? g_bmerge_rec : g_bmerge_abs; }
uint64_t vk_nondraw_seq(void) { return tl_nondraw; }
void vk_nondraw_note(void) { OOT_BUFFER_WRITE(VK_NULL_HANDLE,0,0); tl_nondraw++; }
#undef OOT_COPY_WRITES
#undef OOT_BUFFER_WRITE
void vk_s63_counts(uint64_t *kept, uint64_t *left) { *kept = __atomic_load_n(&g_s63_kept, __ATOMIC_RELAXED); *left = __atomic_load_n(&g_s63_skip, __ATOMIC_RELAXED); }
#define S63_I(f) if (f && f != s63w_##f) { s63o_##f = f; f = s63w_##f; }
static void s63_wrap(void) { static int wrapped; if (wrapped) return; wrapped = 1; S63_I(vkCmdCopyBuffer) S63_I(vkCmdCopyBufferToImage) S63_I(vkCmdCopyImageToBuffer) S63_I(vkCmdCopyImage) S63_I(vkCmdBlitImage) S63_I(vkCmdResolveImage) S63_I(vkCmdFillBuffer) S63_I(vkCmdUpdateBuffer) S63_I(vkCmdClearColorImage) S63_I(vkCmdClearDepthStencilImage) S63_I(vkCmdClearAttachments) S63_I(vkCmdBeginRenderPass) S63_I(vkCmdEndRenderPass) S63_I(vkCmdBeginRendering) S63_I(vkCmdEndRendering) S63_I(vkCmdDraw) S63_I(vkCmdDrawIndexed) S63_I(vkCmdDrawIndirect) S63_I(vkCmdDrawIndexedIndirect) S63_I(vkCmdDrawIndirectCount) S63_I(vkCmdDrawIndexedIndirectCount) S63_I(vkCmdDispatch) S63_I(vkCmdDispatchIndirect) S63_I(vkCmdResetQueryPool) S63_I(vkCmdWriteTimestamp) S63_I(vkCmdBeginQuery) S63_I(vkCmdEndQuery) S63_I(vkCmdBeginTransformFeedbackEXT) S63_I(vkCmdEndTransformFeedbackEXT) S63_I(vkCmdPipelineBarrier) S63_I(vkBeginCommandBuffer) S63_I(vkEndCommandBuffer) }   // after the device's entry points are loaded
void vk_s63_wrap(void) { if (V.dev) s63_wrap(); }
vkdev_t V;
PFN_vkGetInstanceProcAddr vk_gipa(void) { return p_vkGetInstanceProcAddr; }
pthread_mutex_t g_vk_queue_mu = PTHREAD_MUTEX_INITIALIZER;   // VkQueue access is externally synchronized: submissions and presents
#if defined(DM_SNAPRYU)
// SnapRYU (NVN_HOST_BRIDGE.md §4.3): the device and queue are the emulator's (its Vulkan backend's), and so is the queue's lock, Scheduler::submit_mutex,
// under which its scheduler and PresentManager submit to the same graphics queue. Set by nvnh_vk_use_device before the layer's first vk_init
#include "../snapryu/nvnh_api.h"
#include "../snapryu/nvnh_vk.h"
static nvnh_vk_device g_imp;
static int g_imp_set;
int nvnh_vk_use_device(const nvnh_vk_device *d) {
    if (V.dev) { VKLOG("[RED] SnapRYU device handed over after the NVN layer's vk_init ran (on an earlier boot's device or its own): ignored"); return -1; }
    g_imp = *d; g_imp_set = 1; return 0;
}
int nvnh_vk_active(void) { return V.dev != VK_NULL_HANDLE; }
// NVN_HOST_BRIDGE.md §6 step 2: vk_init on SnapRYU's device, then one empty submission the layer's own way (a ring slot, the timeline signal, the completion thread)
int nvnh_vk_selftest(void) {
    uint64_t t0 = now_ns();
    mtl_sub_begin(); uint64_t f = mtl_sub_commit(); int ok = mtl_wait(f, 2000000000ull);
    VKLOG("%sself-test: an empty submission (timeline value %llu) %s in %.2f ms", ok ? "" : "[RED] ", (unsigned long long)f, ok ? "completed" : "did not complete", (double)(now_ns() - t0) / 1e6);
    return ok ? 0 : -1;
}
#endif
// The queue lock: the host's own mutex, or the emulator's (SnapRYU)
void vk_queue_lock(void) {
#if defined(DM_SNAPRYU)
    if (g_imp_set && g_imp.queue_lock) { g_imp.queue_lock(g_imp.queue_ctx); return; }
#endif
    pthread_mutex_lock(&g_vk_queue_mu);
}
void vk_queue_unlock(void) {
#if defined(DM_SNAPRYU)
    if (g_imp_set && g_imp.queue_unlock) { g_imp.queue_unlock(g_imp.queue_ctx); return; }
#endif
    pthread_mutex_unlock(&g_vk_queue_mu);
}

uint32_t vk_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < V.mem.memoryTypeCount; i++)
        if ((bits >> i & 1) && (V.mem.memoryTypes[i].propertyFlags & want) == want && !(V.mem.memoryTypes[i].propertyFlags & avoid)) return i;
    for (uint32_t i = 0; i < V.mem.memoryTypeCount; i++) if ((bits >> i & 1) && (V.mem.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

static int has_ext(const VkExtensionProperties *e, uint32_t n, const char *name) { for (uint32_t i = 0; i < n; i++) if (!strcmp(e[i].extensionName, name)) return 1; return 0; }
static int is_on(const char *const *on, uint32_t n, const char *name) { for (uint32_t i = 0; i < n; i++) if (!strcmp(on[i], name)) return 1; return 0; }
// a feature struct as vk_init queries it (sType, pNext, then VkBool32s; the largest, descriptor indexing, has 20); featx: its VkBool32s, all off if it is not chained
typedef struct { VkBaseOutStructure h; VkBool32 b[24]; } featx_t;
static VkBool32 *featx(featx_t *x, uint32_t n, VkStructureType s) { static VkBool32 off[24]; for (uint32_t i = 0; i < n; i++) if (x[i].h.sType == s) return x[i].b; return off; }   // (off: only 0 is written to it)

static void completion_start(void);
static void slots_init(void);
static VKAPI_ATTR VkBool32 VKAPI_CALL vk_validation_msg(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *d, void *u) {
    (void)type; (void)u;   // each distinct message ID logged its first 3 times
    enum { NID = 512 }; static int32_t ids[NID]; static uint8_t cnt[NID]; static int nid; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu); int k = 0; for (; k < nid; k++) if (ids[k] == d->messageIdNumber) break;
    if (k == nid && nid < NID) ids[nid++] = d->messageIdNumber;
    int show = k < NID && cnt[k] < 3; if (k < NID && cnt[k] < 255) cnt[k]++; pthread_mutex_unlock(&mu);
    if (show) VKLOG("[RED] validation %s: %s", sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error" : "warning", d->pMessage);
    return VK_FALSE;
}

#if defined(DM_SNAPRYU)
static int imp_has(const char *name) { for (uint32_t i = 0; i < g_imp.n_ext; i++) if (!strcmp(g_imp.ext[i], name)) return 1; return 0; }
// vk_init on SnapRYU's device: what the host's own vk_init reads from the device it creates (below), read from the one the emulator created. The capability flags
// are what that device was created with (extensions enabled, features turned on), not what the GPU could do: the host may use only what is enabled
static void vk_init_import(void) {
    p_vkGetInstanceProcAddr = g_imp.gipa;
    V.inst = g_imp.inst; V.pd = g_imp.pd; V.dev = g_imp.dev; V.q = g_imp.q; V.qf = g_imp.qf;
#define VK_LOADI_IMP(f) f = (PFN_##f)p_vkGetInstanceProcAddr(V.inst, #f);
    VK_FNS(VK_LOADI_IMP)
    vkGetPhysicalDeviceProperties(V.pd, &V.props); vkGetPhysicalDeviceMemoryProperties(V.pd, &V.mem);
    { uint32_t d = V.props.driverVersion;
      VKLOG("GPU %s (vendor %#x, device %#x), Vulkan %u.%u.%u, driver %u.%u.%u (%#x): SnapRYU's device and graphics queue (family %u)", V.props.deviceName, V.props.vendorID, V.props.deviceID,
            VK_API_VERSION_MAJOR(V.props.apiVersion), VK_API_VERSION_MINOR(V.props.apiVersion), VK_API_VERSION_PATCH(V.props.apiVersion), d >> 22, d >> 12 & 0x3ff, d & 0xfff, d, V.qf); }
    VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    { VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp}; vkGetPhysicalDeviceProperties2(V.pd, &p2); }
    { extern int g_vk_turnip; g_vk_turnip = dp.driverID == VK_DRIVER_ID_MESA_TURNIP; }
    // full quads (r59): SnapRYU does not enable VK_KHR_shader_quad_control; on Turnip the mode is declared without it, as the host's own device does there
    { const char *e = getenv("DM_VK_FULLQUAD"); V.has_quad = !(e && *e == '0') && dp.driverID == VK_DRIVER_ID_MESA_TURNIP ? 2 : 0; }
    int v12 = V.props.apiVersion >= VK_API_VERSION_1_2;
    if (!g_imp.timeline) die("[vk] SnapRYU's device has no timeline semaphores enabled: every submission of the NVN layer signals one");
    V.has_dynrender = g_imp.dynrender;
    V.has_imageless = g_imp.imageless && (v12 || imp_has("VK_KHR_create_renderpass2"));
    V.has_demote = g_imp.demote;
    if (!V.has_imageless && !V.has_dynrender) die("[vk] SnapRYU's device has neither dynamic rendering nor imageless framebuffers enabled: passes cannot be begun");
    V.has_xfb = g_imp.xfb; V.has_custom_border = g_imp.custom_border; V.has_robust2 = g_imp.null_descriptor; V.has_depth_clip_ctl = g_imp.depth_clip_ctl;
    V.has_dtiming = 0;          // presentation is SnapRYU's (§4.5)
    V.has_depth_clip_en = 0;    // r99c DM_VK_DEPTH_CLIP needs VK_EXT_depth_clip_enable, which SnapRYU does not enable
    V.has_host_import = imp_has("VK_EXT_external_memory_host");
    if (V.has_host_import) { VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &hp}; vkGetPhysicalDeviceProperties2(V.pd, &p2); V.host_align = hp.minImportedHostPointerAlignment; }
    V.has_bc = g_imp.core.textureCompressionBC; V.has_astc = g_imp.core.textureCompressionASTC_LDR; V.has_gs = g_imp.core.geometryShader; V.has_tess = g_imp.core.tessellationShader;
    V.has_dbounds = g_imp.core.depthBounds;
    V.max_aniso = g_imp.core.samplerAnisotropy ? V.props.limits.maxSamplerAnisotropy : 1.0f;
    V.has_bda = g_imp.bda;
    if (!g_imp.uint8_index) VKLOG("[RED] SnapRYU's device has no VK_EXT_index_type_uint8: 8-bit index draws are invalid (gfx_vk_exec.c)");
    vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)p_vkGetInstanceProcAddr(V.inst, "vkGetDeviceProcAddr");
#define VK_LOADD_IMP(f) f = (PFN_##f)vkGetDeviceProcAddr(V.dev, #f); if (!f) f = (PFN_##f)vkGetDeviceProcAddr(V.dev, #f "KHR"); if (!f) f = (PFN_##f)p_vkGetInstanceProcAddr(V.inst, #f);
    VK_DEV_FNS(VK_LOADD_IMP)
    s63_wrap();   // s63, cbar2, cbguard, passbar
    if (V.has_host_import) V.get_host_ptr_props = vkGetDeviceProcAddr(V.dev, "vkGetMemoryHostPointerPropertiesEXT");
    VkPipelineCacheCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};   // the host's own pipelines (blits, clears); the game's are Eden's (shader lane)
    VKCHK(vkCreatePipelineCache(V.dev, &pci, NULL, &V.pcache));
    VKLOG("%s, Vulkan %u.%u, driver %#x (SnapRYU's device, %u extensions); BC %s, ASTC %s, geometry shaders %s, nullDescriptor %s, custom border colours %s, depth clip control %s, transform feedback %s, "
          "dynamic rendering %s, imageless framebuffers %s, buffer device address %s, host memory import %s (alignment %#llx)",
          V.props.deviceName, VK_API_VERSION_MAJOR(V.props.apiVersion), VK_API_VERSION_MINOR(V.props.apiVersion), V.props.driverVersion, g_imp.n_ext,
          V.has_bc ? "yes" : "no", V.has_astc ? "yes" : "no", V.has_gs ? "yes" : "no", V.has_robust2 ? "yes" : "no", V.has_custom_border ? "yes" : "no", V.has_depth_clip_ctl ? "yes" : "no", V.has_xfb ? "yes" : "no",
          V.has_dynrender ? "yes" : "no", V.has_imageless ? "yes" : "no", V.has_bda ? "yes" : "no", V.has_host_import ? "yes" : "no", (unsigned long long)V.host_align);
    slots_init();
    completion_start();
    if (dm_sdk_ounce()) (void)vk_sparse_tiles_ok();   // NVN2 (11-16): the 2D sparse tiles line at the device's making, not only at the first big texture
}
#endif
void vk_init(void) {
    static int done; if (done) return; done = 1;
#if defined(DM_SNAPRYU)
    if (g_imp_set) { vk_init_import(); return; }
    // the gate goes live only after the handover (Core::NvnLayer::GateOn): a layer call without SnapRYU's device is a bug, not a reason for a device of its own
    die("[vk] the NVN layer was called before SnapRYU handed over its Vulkan device");
#endif
    void *lib = dlopen("vulkan-1.dll", RTLD_NOW | RTLD_LOCAL);
    if (!lib) die("[vk] vulkan-1.dll: %s", dlerror());
    p_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    vkCreateInstance = (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    const char *iext[] = {"VK_KHR_surface", "VK_KHR_win32_surface", "VK_EXT_debug_utils"};
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "dmhost", 1, "nxnative", 1, VK_API_VERSION_1_3};
    // DM_VK_VALIDATE=1: Khronos's validation layer, which the APK carries only when built with it (mkapk.py --extra-so); its messages go to the log
    int validate = getenv("DM_VK_VALIDATE") && atoi(getenv("DM_VK_VALIDATE"));
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, validate ? 1u : 0u, layers, validate ? 3u : 2u, iext};
    VkResult ir = vkCreateInstance(&ici, NULL, &V.inst);
    if (ir && validate) { VKLOG("[RED] validation layer not available (%d): running without it", ir); validate = 0; ici.enabledLayerCount = 0; ici.enabledExtensionCount = 2; ir = vkCreateInstance(&ici, NULL, &V.inst); }
    VKCHK(ir);
    if (validate) {
        PFN_vkCreateDebugUtilsMessengerEXT mk = (PFN_vkCreateDebugUtilsMessengerEXT)p_vkGetInstanceProcAddr(V.inst, "vkCreateDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mi = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, NULL, 0,
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, vk_validation_msg, NULL};
        VkDebugUtilsMessengerEXT m; if (mk && !mk(V.inst, &mi, NULL, &m)) VKLOG("validation layer on");
    }
#define VK_LOADI(f) f = (PFN_##f)p_vkGetInstanceProcAddr(V.inst, #f);
    VK_FNS(VK_LOADI)
    uint32_t n = 1; VKCHK(vkEnumeratePhysicalDevices(V.inst, &n, &V.pd)); if (!n) die("[vk] no GPU");
    vkGetPhysicalDeviceProperties(V.pd, &V.props); vkGetPhysicalDeviceMemoryProperties(V.pd, &V.mem);
    // the device names itself before any check below can stop: a Moto g 5G 2024's log (Adreno 619) ended at the timeline check with no GPU or driver named.
    // driver: as Qualcomm encodes it (VK_MAKE_VERSION: 512.530.0), with the raw value for other vendors
    { uint32_t d = V.props.driverVersion;
      VKLOG("GPU %s (vendor %#x, device %#x), Vulkan %u.%u.%u, driver %u.%u.%u (%#x)", V.props.deviceName, V.props.vendorID, V.props.deviceID, VK_API_VERSION_MAJOR(V.props.apiVersion),
            VK_API_VERSION_MINOR(V.props.apiVersion), VK_API_VERSION_PATCH(V.props.apiVersion), d >> 22, d >> 12 & 0x3ff, d & 0xfff, d); }
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(V.pd, &qn, NULL);
    VkQueueFamilyProperties qp[16]; if (qn > 16) qn = 16; vkGetPhysicalDeviceQueueFamilyProperties(V.pd, &qn, qp);
    V.qf = 0; while (V.qf < qn && (qp[V.qf].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) V.qf++;
    if (V.qf == qn) die("[vk] no graphics + compute queue");
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(V.pd, NULL, &ne, NULL);
    VkExtensionProperties *ex = calloc(ne, sizeof *ex); vkEnumerateDeviceExtensionProperties(V.pd, NULL, &ne, ex);
    const char *want[] = {"VK_KHR_swapchain", "VK_EXT_external_memory_host", "VK_EXT_custom_border_color",
                          "VK_EXT_robustness2", "VK_EXT_depth_clip_control", "VK_EXT_provoking_vertex", "VK_EXT_index_type_uint8", "VK_EXT_transform_feedback",
                          "VK_GOOGLE_display_timing"};
    const char *on[64]; uint32_t non = 0;
    for (unsigned i = 0; i < sizeof want / sizeof *want; i++) if (has_ext(ex, ne, want[i])) on[non++] = want[i]; else VKLOG("device has no %s", want[i]);
    // r59: fragment shaders that shuffle across lanes ask for whole quads (gfx_vk_shader.c spv_full_quads); DM_VK_FULLQUAD=0: not asked
    { const char *e = getenv("DM_VK_FULLQUAD"); V.has_quad = 0;
      int qx = has_ext(ex, ne, "VK_KHR_shader_quad_control"); VkPhysicalDeviceShaderQuadControlFeaturesKHR q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
      if (qx) { VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q}; vkGetPhysicalDeviceFeatures2(V.pd, &f); }
      // Turnip's WDDM backend lists only the extensions it names (tu_knl_wddm.cc), and VK_KHR_shader_quad_control is not one; its SPIR-V front end still
      // takes RequireFullQuadsKHR without it (spirv_to_nir.c: an unlisted capability is a warning). On Turnip the mode is declared then (2: forced)
      VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
      { VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp}; vkGetPhysicalDeviceProperties2(V.pd, &p2); }
      { extern int g_vk_turnip; g_vk_turnip = dp.driverID == VK_DRIVER_ID_MESA_TURNIP; }   // r129: on Turnip the bind cache is kept across passes (gfx_vk_exec.c begin_pass)
      if (!(e && *e == '0') && non < 64 && qx && q.shaderQuadControl) { on[non++] = "VK_KHR_shader_quad_control"; V.has_quad = 1; }
      else if (!(e && *e == '0') && dp.driverID == VK_DRIVER_ID_MESA_TURNIP) V.has_quad = 2;
      VKLOG("full quads for shuffling fragment shaders: %s (VK_KHR_shader_quad_control %s, shaderQuadControl %u, driver id %d, DM_VK_FULLQUAD %s, %u device extensions)",
            V.has_quad == 1 ? "yes" : V.has_quad == 2 ? "yes, declared without the extension (Turnip)" : "no", qx ? "listed" : "not listed", (unsigned)q.shaderQuadControl, (int)dp.driverID, e ? e : "unset", ne); }
    // A Vulkan 1.1 or 1.2 device (Legion Y700 2023, Adreno 730: its stock driver reports 1.1) has what the replay uses from 1.2 / 1.3 as extensions: they are enabled
    // when present, so the features chained below and the functions loaded by their KHR names are valid there. A 1.3 device needs none of them
    int v12 = V.props.apiVersion >= VK_API_VERSION_1_2, v13 = V.props.apiVersion >= VK_API_VERSION_1_3; uint32_t npromo = 0;
    static const char *promo12[] = {"VK_KHR_create_renderpass2", "VK_KHR_imageless_framebuffer", "VK_KHR_image_format_list", "VK_KHR_depth_stencil_resolve", "VK_KHR_timeline_semaphore",
        "VK_KHR_shader_float16_int8", "VK_KHR_8bit_storage", "VK_EXT_descriptor_indexing", "VK_EXT_scalar_block_layout", "VK_KHR_uniform_buffer_standard_layout",
        "VK_KHR_shader_float_controls", "VK_KHR_spirv_1_4", "VK_KHR_vulkan_memory_model", "VK_KHR_separate_depth_stencil_layouts", "VK_EXT_host_query_reset",
        "VK_KHR_sampler_mirror_clamp_to_edge", "VK_KHR_draw_indirect_count", "VK_KHR_buffer_device_address", "VK_EXT_shader_viewport_index_layer", "VK_EXT_sampler_filter_minmax",
        "VK_KHR_shader_subgroup_extended_types", "VK_KHR_shader_atomic_int64", "VK_KHR_driver_properties"};
    static const char *promo13[] = {"VK_EXT_image_robustness", "VK_KHR_dynamic_rendering", "VK_KHR_synchronization2", "VK_EXT_shader_demote_to_helper_invocation",
        "VK_EXT_subgroup_size_control", "VK_KHR_copy_commands2", "VK_KHR_maintenance4", "VK_KHR_format_feature_flags2", "VK_EXT_extended_dynamic_state",
        "VK_KHR_zero_initialize_workgroup_memory", "VK_KHR_shader_terminate_invocation", "VK_EXT_inline_uniform_block", "VK_EXT_pipeline_creation_cache_control",
        "VK_EXT_texel_buffer_alignment", "VK_EXT_4444_formats", "VK_KHR_shader_integer_dot_product", "VK_EXT_private_data"};
    for (unsigned i = 0; !v12 && i < sizeof promo12 / sizeof *promo12 && non < 64; i++) if (has_ext(ex, ne, promo12[i])) { on[non++] = promo12[i]; npromo++; }
    for (unsigned i = 0; !v13 && i < sizeof promo13 / sizeof *promo13 && non < 64; i++) if (has_ext(ex, ne, promo13[i])) { on[non++] = promo13[i]; npromo++; }
    // features: what the replay uses when the device has it. VkPhysicalDeviceVulkan11/12/13Features are valid only on a 1.2 / 1.3 device (a 1.1 driver ignores
    // them and nothing would be enabled); below that, the same features come through Vulkan 1.1's own structs and those of the extensions enabled above (xf)
    static const struct { const char *ext; VkStructureType s; } XF[] = {   // ext NULL: Vulkan 1.1 core, VkPhysicalDeviceVulkan11Features's members
        {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}, {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES},
        {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES}, {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES},
        {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES}, {NULL, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES},
        {"VK_KHR_imageless_framebuffer", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES}, {"VK_KHR_timeline_semaphore", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES},
        {"VK_KHR_shader_float16_int8", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES}, {"VK_KHR_8bit_storage", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES},
        {"VK_EXT_descriptor_indexing", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES}, {"VK_EXT_scalar_block_layout", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES},
        {"VK_KHR_uniform_buffer_standard_layout", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES}, {"VK_KHR_vulkan_memory_model", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES},
        {"VK_KHR_separate_depth_stencil_layouts", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES}, {"VK_EXT_host_query_reset", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES},
        {"VK_KHR_buffer_device_address", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES}, {"VK_KHR_shader_subgroup_extended_types", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES},
        {"VK_KHR_shader_atomic_int64", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES},   // (mirror clamp, indirect count, minmax, viewport layer: the extension is the feature)
        {"VK_KHR_dynamic_rendering", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES}, {"VK_KHR_synchronization2", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES},
        {"VK_EXT_shader_demote_to_helper_invocation", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES}, {"VK_EXT_subgroup_size_control", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES},
        {"VK_KHR_maintenance4", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES}, {"VK_KHR_zero_initialize_workgroup_memory", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES},
        {"VK_KHR_shader_terminate_invocation", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES}, {"VK_EXT_inline_uniform_block", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES},
        {"VK_EXT_pipeline_creation_cache_control", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES}, {"VK_KHR_shader_integer_dot_product", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES},
        {"VK_EXT_private_data", VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES}};   // (VK_EXT_image_robustness: robustImageAccess stays off, as on 1.3)
    uint32_t nxf = sizeof XF / sizeof *XF; featx_t xf[sizeof XF / sizeof *XF]; memset(xf, 0, sizeof xf); VkBaseOutStructure *xs = NULL;
    for (int i = (int)nxf - 1; i >= 0; i--) if (XF[i].ext ? is_on(on, non, XF[i].ext) : !v12) { xf[i].h.sType = XF[i].s; xf[i].h.pNext = xs; xs = &xf[i].h; }
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, xs};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, v13 ? (void *)&f13 : xs};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 ff = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, v12 ? (void *)&f11 : xs};
    vkGetPhysicalDeviceFeatures2(V.pd, &ff);
    if (!(v12 ? f12.timelineSemaphore : featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)[0]))
        die("[vk] the device has no timeline semaphores (Vulkan 1.2 or VK_KHR_timeline_semaphore): every submission signals one");
    // dynamic rendering is 1.3 or its extension with the feature on; a loaded pointer does not tell, since the loader hands out a trampoline for core functions the driver lacks
    V.has_dynrender = v13 ? f13.dynamicRendering : featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES)[0];
    // imageless framebuffers need render pass 2 (gfx_vk_exec.c rp_get): core in 1.2, else its extension
    V.has_imageless = v12 ? f12.imagelessFramebuffer : featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES)[0] && is_on(on, non, "VK_KHR_create_renderpass2");
    V.has_demote = v13 ? f13.shaderDemoteToHelperInvocation : featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES)[0] && is_on(on, non, "VK_EXT_shader_demote_to_helper_invocation");   // r83
    VKLOG("demote to helper invocation: %s (r83: discards before shuffles in fragment shaders, DM_VK_DEMOTE=0 off)", V.has_demote ? "yes" : "no");
    if (!V.has_imageless && !V.has_dynrender) die("[vk] the device has neither dynamic rendering nor imageless framebuffers with render pass 2: passes cannot be begun");
    if (!v13) VKLOG("Vulkan %u.%u device: %u extensions enabled for the features promoted to 1.2 / 1.3; dynamic rendering %s", VK_API_VERSION_MAJOR(V.props.apiVersion),
                    VK_API_VERSION_MINOR(V.props.apiVersion), npromo, V.has_dynrender ? "yes" : "no (render pass objects only)");
    VkPhysicalDeviceCustomBorderColorFeaturesEXT fcb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceRobustness2FeaturesEXT fr2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT, &fcb};
    VkPhysicalDeviceDepthClipControlFeaturesEXT fdc = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, &fr2};
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT fu8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT, &fdc};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT fxf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, &fu8};
    VkPhysicalDeviceFeatures2 fx = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fxf};
    vkGetPhysicalDeviceFeatures2(V.pd, &fx);
    // transform feedback (NVN BeginTransformFeedback; gfx_vk_exec.c xfb_*): Xenoblade Chronicles 3 captures particle state with it
    V.has_xfb = fxf.transformFeedback && has_ext(ex, ne, "VK_EXT_transform_feedback"); fxf.geometryStreams = 0;
    fr2.robustBufferAccess2 = 0; fr2.robustImageAccess2 = 0;   // nullDescriptor only: unbound slots read 0 without a dummy
    V.has_custom_border = fcb.customBorderColors && has_ext(ex, ne, "VK_EXT_custom_border_color");
    V.has_robust2 = fr2.nullDescriptor && has_ext(ex, ne, "VK_EXT_robustness2");
    V.has_depth_clip_ctl = fdc.depthClipControl && has_ext(ex, ne, "VK_EXT_depth_clip_control");
    V.has_dtiming = has_ext(ex, ne, "VK_GOOGLE_display_timing");
    V.has_host_import = has_ext(ex, ne, "VK_EXT_external_memory_host");
    if (V.has_host_import) { VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &hp}; vkGetPhysicalDeviceProperties2(V.pd, &p2); V.host_align = hp.minImportedHostPointerAlignment; }   // frame pacing on the display (gfx_vk_present.c pace_*)
    V.has_bc = ff.features.textureCompressionBC; V.has_astc = ff.features.textureCompressionASTC_LDR; V.has_gs = ff.features.geometryShader; V.has_tess = ff.features.tessellationShader; V.has_dbounds = ff.features.depthBounds;
    V.max_aniso = V.props.limits.maxSamplerAnisotropy;
    // enable: everything the shaders may use that the device has
    VkPhysicalDeviceFeatures en = ff.features; en.robustBufferAccess = 0; en.shaderFloat64 = 0;
    V.has_bda = v12 ? f12.bufferDeviceAddress : featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)[0] && is_on(on, non, "VK_KHR_buffer_device_address");   // raw global memory's pool table (vk_gmem_map)
    f12.bufferDeviceAddressCaptureReplay = 0; f12.bufferDeviceAddressMultiDevice = 0;
    featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)[1] = featx(xf, nxf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)[2] = 0;   // (its extension's: the same two)
    f13.robustImageAccess = 0;
    fcb.pNext = NULL; fr2.pNext = V.has_custom_border ? (void *)&fcb : NULL; fdc.pNext = V.has_robust2 ? (void *)&fr2 : (V.has_custom_border ? (void *)&fcb : NULL);
    fu8.pNext = V.has_depth_clip_ctl ? (void *)&fdc : fdc.pNext;
    fxf.pNext = &fu8;
    VkBaseOutStructure *t = ff.pNext; while (t->pNext) t = t->pNext;   // the queried chain (core / promoted features), then the extensions'
    t->pNext = V.has_xfb ? (VkBaseOutStructure *)&fxf : (VkBaseOutStructure *)&fu8;
    // r99c DM_VK_DEPTH_CLIP=1 (at start, A/B): draws with NVN's depth clamp keep depth clipping on (VK_EXT_depth_clip_enable), so the near plane still cuts triangles
    // whose vertices lie behind the eye. Turnip turns the near and far clip off with the clamp (tu_pipeline.cc GRAS_CL_CNTL), and Adreno then draws only part of a
    // mesh around the camera (Bayonetta 3's Cheshire tint: a hard octagon, both drivers; NVIDIA covers the screen). Vulkan's switch is the near and far plane together
    VkPhysicalDeviceDepthClipEnableFeaturesEXT fdce = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    { const char *e = getenv("DM_VK_DEPTH_CLIP"); V.has_depth_clip_en = 0;
      if (e && atoi(e) && non < 64 && has_ext(ex, ne, "VK_EXT_depth_clip_enable")) { VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fdce}; vkGetPhysicalDeviceFeatures2(V.pd, &q);
          if (fdce.depthClipEnable) { on[non++] = "VK_EXT_depth_clip_enable"; fdce.pNext = ff.pNext; V.has_depth_clip_en = 1; } }
      if (e && atoi(e)) VKLOG("r99c: depth clip kept on with depth clamp: %s", V.has_depth_clip_en ? "yes" : "no (the device has no VK_EXT_depth_clip_enable)"); }
    VkPhysicalDeviceShaderQuadControlFeaturesKHR fq = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR, V.has_depth_clip_en ? (void *)&fdce : ff.pNext, VK_TRUE};
    VkPhysicalDeviceFeatures2 enf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, V.has_quad ? (void *)&fq : V.has_depth_clip_en ? (void *)&fdce : ff.pNext, en};
    float prio = 1;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, V.qf, 1, &prio};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enf, 0, 1, &qci, 0, NULL, non, on, NULL};
    VKCHK(vkCreateDevice(V.pd, &dci, NULL, &V.dev));
    vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)p_vkGetInstanceProcAddr(V.inst, "vkGetDeviceProcAddr");
#define VK_LOADD(f) f = (PFN_##f)vkGetDeviceProcAddr(V.dev, #f); if (!f) f = (PFN_##f)vkGetDeviceProcAddr(V.dev, #f "KHR"); if (!f) f = (PFN_##f)p_vkGetInstanceProcAddr(V.inst, #f);   // a promoted function by its extension's name (Vulkan 1.1 / 1.2 devices)
    VK_DEV_FNS(VK_LOADD)
    s63_wrap();   // s63, cbar2, cbguard, passbar
    vkGetDeviceQueue(V.dev, V.qf, 0, &V.q);
    if (V.has_host_import) V.get_host_ptr_props = vkGetDeviceProcAddr(V.dev, "vkGetMemoryHostPointerPropertiesEXT");
    VkPipelineCacheCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    char path[1024]; const char *root = getenv("DM_ROOT"); void *data = NULL; size_t dn = 0;
    if (root && !dm_env_bool("DM_VK_NOPCACHE", 0)) { snprintf(path, sizeof path, "%s/vk_pipeline_cache.bin", root); FILE *f = fopen(path, "rb");   // DM_VK_NOPCACHE=1: start empty
        if (f) { fseek(f, 0, SEEK_END); dn = (size_t)ftell(f); fseek(f, 0, SEEK_SET); data = malloc(dn); if (fread(data, 1, dn, f) != dn) dn = 0; fclose(f); } }
    pci.initialDataSize = dn; pci.pInitialData = data;
    if (vkCreatePipelineCache(V.dev, &pci, NULL, &V.pcache)) { pci.initialDataSize = 0; pci.pInitialData = NULL; VKCHK(vkCreatePipelineCache(V.dev, &pci, NULL, &V.pcache)); }
    free(data); free(ex);
    VKLOG("%s, Vulkan %u.%u, driver %#x; BC %s, ASTC %s, geometry shaders %s, nullDescriptor %s, custom border colours %s, depth clip control %s, transform feedback %s, host memory import %s (alignment %#llx); pipeline cache %zu bytes",
          V.props.deviceName, VK_API_VERSION_MAJOR(V.props.apiVersion), VK_API_VERSION_MINOR(V.props.apiVersion), V.props.driverVersion,
          V.has_bc ? "yes" : "no", V.has_astc ? "yes" : "no", V.has_gs ? "yes" : "no", V.has_robust2 ? "yes" : "no", V.has_custom_border ? "yes" : "no", V.has_depth_clip_ctl ? "yes" : "no", V.has_xfb ? "yes" : "no", V.has_host_import ? "yes" : "no", (unsigned long long)V.host_align, dn);
    slots_init();
    completion_start();
}
void vk_pipeline_cache_save(void) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static size_t last;
    const char *root = getenv("DM_ROOT"); if (!root || !V.pcache) return;
    pthread_mutex_lock(&mu);
    size_t n = 0; if (vkGetPipelineCacheData(V.dev, V.pcache, &n, NULL) || !n || n == last) { pthread_mutex_unlock(&mu); return; }   // unchanged since the last save
    last = n; pthread_mutex_unlock(&mu);
    void *d = malloc(n); if (vkGetPipelineCacheData(V.dev, V.pcache, &n, d)) { free(d); return; }
    char path[1024], tmp[1100]; snprintf(path, sizeof path, "%s/vk_pipeline_cache.bin", root); snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (f) { fwrite(d, 1, n, f); fclose(f); if (renamex_np(tmp, path, 0)) VKLOG("[RED] pipeline cache: %s not replaced", path); }   // r53: the CRT rename fails over an existing file (the cache stayed 36 bytes since 11-03)
    free(d);
}

// ---------------- memory pools ----------------
#define MAXPOOL 16384   // s32: was 4096 (TotK run 48: 2900 chunks at 97 s, and die() at the limit)
static vkpool_t g_pool[MAXPOOL]; static int g_npool;
static pthread_rwlock_t g_pool_mu = PTHREAD_RWLOCK_INITIALIZER;
// Writers retain registry identity across allocation recovery. Readers (including
// CPU copyback/completion) remain able to progress while the physical lock is free.
static nvnr_gate g_pool_writers = NVNR_GATE_INITIALIZER;
#include <sched.h>
// s33 (TotK run 49, 11-13): the replay thread spent about 2/3 of its samples in ntdll waits under pool_find's pthread_rwlock_rdlock: winpthreads' rwlock
// takes an internal mutex even for readers, so each lookup the per-thread cache misses (thousands a frame) met the other threads' lookups in the kernel.
// Now a reader takes the lock with one atomic on a counter (spinning, then yielding, only while a writer holds or waits for it); writers (pools added, made,
// released: rare) are serialized by a mutex, announce themselves so new readers wait, and wait for the readers inside to leave. A thread taking the lock again
// inside its own hold just counts (as the rwlock let readers). DM_VK_S33_LOCK=0: the rwlock as before
enum { PL_W = 1 << 30 };
static int g_pl_state;   // PL_W: a writer holds or waits; low bits: readers inside
static pthread_mutex_t g_pl_wmu = PTHREAD_MUTEX_INITIALIZER;
static __thread int g_pl_depth, g_pl_mode;
static int pl_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_S33_LOCK"); on = !e || !*e || atoi(e) != 0; } return on; }
static void pl_pause(int *n) {
#if defined(__aarch64__)
    if (++*n < 64) { __asm__ volatile("yield"); return; }
#else
    if (++*n < 64) return;
#endif
    sched_yield();
}
// s47: times the memory pool lookups' slow parts (TotK fast travel 11-13, run 64: 12.9 s and 11.2 s freezes in the Eden draws' vertex-buffer lookups).
// Slow lookups (pool_find past its per-thread cache), its full scans, bridge_make, pool_make (its import, its first copy), the locks' waits, pool_ord_make. DM_VK_S47=0: off
static int s47_on(void) { static int on = -1; if (on < 0) on = dm_env_bool("DM_VK_S47", 0); return on; }   // s54: default off (DM_VK_S47=1 on)
enum { S47_FIND, S47_SCAN, S47_BRIDGE, S47_MAKE, S47_IMPORT, S47_COPY, S47_WAITW, S47_WAITR, S47_ORD, S47_N };
static uint64_t g_s47_ns[S47_N], g_s47_n[S47_N];
static void s47_add(int k, uint64_t ns) { __atomic_fetch_add(&g_s47_ns[k], ns, __ATOMIC_RELAXED); __atomic_fetch_add(&g_s47_n[k], 1, __ATOMIC_RELAXED); }
static void pool_rdlock(void) {
    if (g_pl_depth++) return;
    g_pl_mode = 1;
    if (!pl_on()) { pthread_rwlock_rdlock(&g_pool_mu); return; }
    uint64_t t47 = 0;   // s47
    for (int n = 0;;) {
        int s = __atomic_load_n(&g_pl_state, __ATOMIC_RELAXED);
        if (s & PL_W) { if (!t47 && s47_on()) t47 = now_ns(); pl_pause(&n); continue; }
        if (__atomic_compare_exchange_n(&g_pl_state, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) { if (t47) s47_add(S47_WAITR, now_ns() - t47); return; }
    }
}
static int pool_tryrdlock(void) {
    if (g_pl_depth) { g_pl_depth++; return 1; }
    if (!pl_on()) {
        if (pthread_rwlock_tryrdlock(&g_pool_mu)) return 0;
    } else {
        int s = __atomic_load_n(&g_pl_state, __ATOMIC_RELAXED);
        if ((s & PL_W) || !__atomic_compare_exchange_n(&g_pl_state, &s, s + 1, 1,
                                                        __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 0;
    }
    g_pl_mode = g_pl_depth = 1;
    return 1;
}
static void pool_wrlock(void) {
    if (g_pl_depth++) return;
    g_pl_mode = 2;
    nvnr_lock(&g_pool_writers);
    if (!pl_on()) { pthread_rwlock_wrlock(&g_pool_mu); return; }
    uint64_t t47 = s47_on() ? now_ns() : 0;   // s47
    pthread_mutex_lock(&g_pl_wmu);
    __atomic_fetch_or(&g_pl_state, PL_W, __ATOMIC_SEQ_CST);
    for (int n = 0; __atomic_load_n(&g_pl_state, __ATOMIC_ACQUIRE) != PL_W;) pl_pause(&n);
    if (t47) s47_add(S47_WAITW, now_ns() - t47);
}
static void pool_unlock(void) {
    if (--g_pl_depth) return;
    if (!pl_on()) { pthread_rwlock_unlock(&g_pool_mu); if (g_pl_mode == 2) nvnr_unlock(&g_pool_writers); return; }
    if (g_pl_mode == 2) { __atomic_fetch_and(&g_pl_state, ~PL_W, __ATOMIC_RELEASE); pthread_mutex_unlock(&g_pl_wmu); nvnr_unlock(&g_pool_writers); }
    else __atomic_fetch_sub(&g_pl_state, 1, __ATOMIC_RELEASE);
}
static uint32_t g_pool_gen;   // bumped under the write lock when a pool is added or removed: vk_pool_of's per-thread cache holds while it is unchanged
// g_pool's indices by lo, remade under the write lock whenever a pool is added or removed: vk_pool_of searches it. A linear scan of g_pool behind the per-thread
// cache was 18% of the profiler's samples of Super Mario Bros. Wonder's replay in its first level (a draw looks up more pools than the cache holds); with the
// search its world map's replay took 4.2 ms a frame instead of 4.6-4.9
static uint16_t g_pool_ord[MAXPOOL];
static uint64_t g_pool_pmax_hi[MAXPOOL], g_pool_min_lo = ~0ull, g_pool_max_hi;
static int pool_ord_cmp(const void *a, const void *b) { uint64_t x = g_pool[*(const uint16_t *)a].lo, y = g_pool[*(const uint16_t *)b].lo; return x < y ? -1 : x > y; }
// s10 (SnapRYU lane A, 2026-11-12): pools over the same memory, one a GPU copy (its import refused) and one imported. pool_find took whichever the per-thread
// cache or the search by lo met first, so a range in the shared memory was read and written through the copy at some lookups and through the game's own pages
// at others (Bayonetta 3's title in SnapRYU: a refused 80 MB pool lies 48 MB over an imported one, and the masked head lost its body in the runs where the copy
// was made first). A range several pools hold is now looked up the same way every time: an imported pool, else one with no buffer yet (made at this use and,
// if it is refused too, the others tried: vk_pool_of), a copy last. g_pool_ovl[i]: g_pool[i] shares memory with another pool (with g_pool_ord)
static uint8_t g_pool_ovl[MAXPOOL];
static uint64_t g_ovl_pick, g_ovl_alt;   // lookups the rule sent to another pool than the search found; copies replaced by an imported pool at a first use
static void pool_ord_make_0(void);
static void pool_ord_make(void) { uint64_t t = s47_on() ? now_ns() : 0; pool_ord_make_0(); if (t) s47_add(S47_ORD, now_ns() - t); }   // s47: timed
static void pool_ord_make_0(void) { for (int i = 0; i < g_npool; i++) g_pool_ord[i] = (uint16_t)i; qsort(g_pool_ord, (size_t)g_npool, sizeof *g_pool_ord, pool_ord_cmp);
    uint64_t pm = 0;
    for (int i = 0; i < g_npool; i++) { uint64_t h = g_pool[g_pool_ord[i]].hi; if (h > pm) pm = h; g_pool_pmax_hi[i] = pm; }
    __atomic_store_n(&g_pool_min_lo, g_npool ? g_pool[g_pool_ord[0]].lo : ~0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&g_pool_max_hi, pm, __ATOMIC_RELEASE);
    memset(g_pool_ovl, 0, sizeof g_pool_ovl);
    for (int a = 0; a < g_npool; a++) for (int b = a + 1; b < g_npool && g_pool[g_pool_ord[b]].lo < g_pool[g_pool_ord[a]].hi; b++) g_pool_ovl[g_pool_ord[a]] = g_pool_ovl[g_pool_ord[b]] = 1; }
// The pool writer calls this immediately after a single append or swap-delete.
// Keep the same order as pool_ord_make, including its tie policy (fall back
// to qsort on equal keys). Rebuild prefix maxima and overlap flags before
// the caller publishes the new generation. No cached pool pointers survive.
static void pool_ord_change(int removed) {
#if defined(DM_SNAPRYU)
    extern int vk_oot_sharp_playing(void);
    if (vk_oot_sharp_playing() && g_npool && !s47_on()) {
        int out = 0, inserted = 0;
        const int appending = removed < 0;
        const int nold = g_npool + (appending ? -1 : 1);
        const int last = g_npool - 1;
        int at = nold;
        for (int j = 0; j < nold; ++j) {
            int k = g_pool_ord[j];
            if (k == removed) continue;
            if (k == g_npool) k = removed; // old tail moved into the hole
            if (appending && !inserted && g_pool[k].lo >= g_pool[last].lo) {
                at = j;
                inserted = 1;
            }
            g_pool_ord[out++] = (uint16_t)k;
        }
        if (appending) {
            memmove(g_pool_ord+at+1, g_pool_ord+at, (size_t)(nold-at)*sizeof *g_pool_ord);
            g_pool_ord[at] = (uint16_t)last;
        }
        uint64_t pm = 0;
        for (int i = 0; i < g_npool; ++i) {
            const int k = g_pool_ord[i];
            const vkpool_t *p = &g_pool[k];
            if (i && p->lo <= g_pool[g_pool_ord[i-1]].lo) { pool_ord_make(); return; }
            // An earlier interval covers this start iff the previous prefix
            // maximum exceeds it. The next start is the earliest later one.
            g_pool_ovl[k] = pm > p->lo ||
                (i+1 < g_npool && g_pool[g_pool_ord[i+1]].lo < p->hi);
            if (p->hi > pm) pm = p->hi;
            g_pool_pmax_hi[i] = pm;
        }
        __atomic_store_n(&g_pool_min_lo, g_pool[g_pool_ord[0]].lo, __ATOMIC_RELEASE);
        __atomic_store_n(&g_pool_max_hi, pm, __ATOMIC_RELEASE);
        return;
    }
#else
    (void)removed;
#endif
    pool_ord_make();
}
// s11: g_sub: per-view chunks pool_make added for a chunk refused because it spans mapped views (s12: SnapRYU's pools are made per view anyway; this is the fallback)
// (s12: s11's put-back of a copy into the game's memory is gone: in run 12b it put 3.7 MB of stale copy over the game's pages, and the game then read through
// pointers into unmapped memory 478k times and stopped drawing its characters)
enum { MERGE_N = 16 };
static struct { uint64_t lo, hi; } g_sub[MERGE_N]; static int g_nsub;   // under the write lock
static int g_nbridge;   // s13: bridges made (s32: live ones: mtl_pool_del uncounts a deleted pool's)
static int g_bridging;   // s13: pool_make makes the chunk a copy (a bridge across two mapped views, bridge_make)
static int pool_is_sub(const vkpool_t *p) { for (int k = 0; k < g_nsub; k++) if (g_sub[k].lo == p->lo && g_sub[k].hi == p->hi) return 1; return 0; }
// s10: imported, not made yet, copied; s11: a per-view chunk refused too (never made: p->retry ~0)
static int pool_rank(const vkpool_t *p) { return p->buf && p->zero_copy ? 0 : !p->buf ? (p->retry == ~0ull ? 4 : 1) : 2; }
static const VkBufferUsageFlags POOL_USAGE0 = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
#define POOL_USAGE (POOL_USAGE0 | (V.has_xfb ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT : 0) | (V.has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0))   // any pool range may be a transform feedback buffer, or reached by raw global memory (vk_gmem_map)
static VkMemoryAllocateFlagsInfo g_pool_af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};   // with POOL_USAGE's device address bit
static void pool_gpu_addr(vkpool_t *p) { if (V.has_bda) { VkBufferDeviceAddressInfo i = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, p->buf}; p->gpu = vkGetBufferDeviceAddress(V.dev, &i); } }
// Zero copy: the pages of [mem, mem+size) imported as a VkBuffer's memory (VK_EXT_external_memory_host), the game's pages staying where they are. 0 on success
static int pool_zero_copy_at(vkpool_t *p, uint8_t *mem, uint64_t size);
// s23: a pool chunk is imported through SnapRYU's alias of its pages in the backing memory (nvnh_import_alias), not at the game's address. The driver locks the
// virtual range it imports (it cannot be unmapped while the import lives, and a finalized pool's import is freed only once the GPU is past it), while SnapRYU unmaps
// and splits the game's views whenever the game remaps its memory. Xenoblade 3 froze leaving its title (11-12): UnmapViewOfFile2 failed on a view, SnapRYU's
// placeholders were out of step after that, the game's next mapping failed and two guest threads looped on the missing memory. The backing is one view SnapRYU never
// unmaps while the game runs, over the same physical pages. Without an alias (a page unmapped, or not contiguous), or refused there, at the game's address as before.
// DM_VK_S23_ALIAS=0: always at the game's address
// s48: memory pool chunks bound into big imports of SnapRYU's backing memory (TotK run 65, 11-13: a WDDM host import costs ~20 ms a call whatever its size,
// and 1,666 of them, one per chunk at its first GPU use, froze the field builds and the play). An aligned range of the backing (one view of the whole section,
// which s23 imports through) is imported once and kept; a chunk inside it is a buffer bound at its offset. DM_VK_S48_MB=<n> (default 32, a power of two;
// 0 off), DM_VK_S48_SPARSE=0: s29's sparse bridges import their pieces alone as before. Under the pool write lock (pool_make's callers), as the table
enum { S48_MAXR = 512 };
static struct { uint64_t lo, hi; VkDeviceMemory mem; uint32_t type; int bad, nb; } g_s48[S48_MAXR];   // nb: buffers bound into it (s48_mem), less the chunks pool_release let go
#if defined(DM_SNAPRYU)
static int32_t g_s48_trace_result[S48_MAXR]; // original result, never retry authority
#endif
static int g_s48_n; static uint64_t g_s48_bytes, g_s48_binds, g_s48_alone;
// NVN2 (Switch 2 boots): a chunk bound into a range owns no memory (s48_bind: p->mem stays NULL), so r78's release of an idle imported chunk freed nothing while its
// range lived: HWAoI 11-16 counted 2036 MB of imported chunks while Turnip held 3092 MB of host imports (TU_DEBUG=bos vkImportHost). nb counts the buffers bound into a
// range (s48_mem, every caller); pool_release takes back a chunk's (s48_unref). Only the memory pressure check (nvn2_pressure) frees ranges no buffer holds
// (s48_free_idle), so steady play keeps today's behaviour: a released chunk made again binds into its range with no new import. Buffers bound otherwise (s29's sparse
// pieces, chunks dropped by other paths) are never taken back, so their ranges stay. Switch 1 never frees a range, as before
static int g_s48_last;   // the range s48_mem used last (s48_bind)
static uint64_t g_rel_owned;   // NVN2 pressure: bytes of released chunks that had memory of their own (pool_release)
static uint64_t g_s48_freed, g_s48_freed_n, g_s48_reimp;   // ranges freed (bytes, count); ranges imported again after a free
static uint64_t g_s48_gone[64]; static unsigned g_s48_gone_i;   // the starts of the last ranges freed (a re-import is one of them)
static void s48_unref(int k) { if (k >= 0 && k < g_s48_n && g_s48[k].nb > 0) g_s48[k].nb--; }
// Under the pool write lock, at a submission start (g_cur set): up to maxn ranges no buffer holds are freed with the current submission (vk_defer_free_buffer; every
// buffer bound into them was taken back by pool_release, which deferred its destroy to this submission or an earlier one, so those go first). Returns the bytes
// NVN2 diagnostic (11-16): each range's holders (pool chunks and sparse bridges bound into it, their bytes) against its count, up to 48 lines (under the pool lock)
static void s48_dump(void) {
    uint64_t live[S48_MAXR] = {0}; uint32_t nchunk[S48_MAXR] = {0}, nbr[S48_MAXR] = {0};
    for (int i = 0; i < g_npool; i++) { const vkpool_t *p = &g_pool[i]; if (!p->buf) continue;
        if (p->s48 > 0 && p->s48 <= S48_MAXR) { if (p->bridge || p->s48b) nbr[p->s48 - 1]++; else { nchunk[p->s48 - 1]++; live[p->s48 - 1] += p->hi - p->lo; } }
        if (p->s48b > 0 && p->s48b <= S48_MAXR) nbr[p->s48b - 1]++;
        if (p->s48c > 0 && p->s48c <= S48_MAXR) nbr[p->s48c - 1]++;
        if (p->s48d > 0 && p->s48d <= S48_MAXR) nbr[p->s48d - 1]++; }
    int nl = 0;
    for (int k = 0; k < g_s48_n && nl < 48; k++) { if (!g_s48[k].mem) continue; nl++;
        VKLOG("NVN2 s48 range %#llx +%llu MB: count %d, pool chunks %u (%.1f MB), sparse bridges %u%s", (unsigned long long)g_s48[k].lo, (unsigned long long)((g_s48[k].hi - g_s48[k].lo) >> 20),
              g_s48[k].nb, nchunk[k], live[k] / 1048576.0, nbr[k], g_s48[k].nb != (int)(nchunk[k] + nbr[k]) ? " (the count differs: holders not in the pool table)" : ""); }
}
static uint64_t s48_free_idle(int maxn) {
    uint64_t got = 0;
    for (int k = 0; k < g_s48_n && maxn > 0; k++) {
        if (g_s48[k].nb || g_s48[k].bad || !g_s48[k].mem) continue;
        vk_defer_free_buffer(VK_NULL_HANDLE, g_s48[k].mem);
        const uint64_t n = g_s48[k].hi - g_s48[k].lo; g_s48_bytes -= n; g_s48_freed += n; g_s48_freed_n++; got += n; maxn--;
        g_s48_gone[g_s48_gone_i++ % 64] = g_s48[k].lo;
        g_s48[k].lo = g_s48[k].hi = 0; g_s48[k].mem = VK_NULL_HANDLE; g_s48[k].type = 0; g_s48[k].bad = 0; g_s48[k].nb = 0;   // (lo == hi == 0: a free slot)
    }
    return got;
}
// s67 (apply_s67.py): s48 range imports, their ns, zero-copy pool imports, their ns, pools made of chunks (s12); taken per frame by s67_sub
static uint64_t g_s67_ev[5];
static uint64_t s48_blk(void) {
    static uint64_t b = 1;
    if (b == 1) { const char *e = getenv("DM_VK_S48_MB"); long mb = e && *e ? atol(e) : 32; b = mb > 0 ? (uint64_t)mb << 20 : 0; if (b & (b - 1)) b = 32ull << 20;
        VKLOG("s48: memory pool chunks %s (DM_VK_S48_MB=0 off)", b ? "bound into imports of the backing memory, one per aligned range" : "imported one by one (off)");
        if (b) VKLOG("s48: range size %llu MB", (unsigned long long)(b >> 20)); }
    return b;
}
static int s48_sparse_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_S48_SPARSE"); on = !e || !*e || atoi(e) != 0; } return on; }
static const char *s48_allocate(uint64_t lo, uint64_t hi, uint32_t bits, uint32_t *type,
                                VkDeviceMemory *mem, VkResult *result) {
    VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    *result = NVNH_HOST_PROPERTIES((PFN_vkGetMemoryHostPointerPropertiesEXT)V.get_host_ptr_props,
        V.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)(uintptr_t)lo, &hp);
    if (*result || !hp.memoryTypeBits) return "no host pointer properties";
    *type = vk_mem_type(hp.memoryTypeBits & bits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (*type == UINT32_MAX) return "no memory type";
    VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        V.has_bda ? &g_pool_af : NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        (void *)(uintptr_t)lo};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, hi - lo, *type};
    *result = vkAllocateMemory(V.dev, &ai, NULL, mem);
    if (!*result) return NULL;
    *mem = VK_NULL_HANDLE;
    return "the driver refused it";
}

#if defined(DM_SNAPRYU)
// Only import backing memory here. Guest addresses, buffer creation, binding and
// address-table publication remain on the replay thread. A job owns no guest
// pointer and never takes the pool lock, so the consumer can join it under that lock.
// The first address table belongs to the menu. A second wave of buffer
// addresses arrives while the selected save loads, before the first 3D draw.
enum { OOT_INTRO, OOT_LOAD, OOT_IN_GAME, OOT_TABLE_MIN = 128 };
static _Atomic int g_oot_phase;
enum { OOT_PLAN_MAX = 128, OOT_EXACT_MAX = 16 };
typedef struct { uint64_t lo, hi; } oot_span_t;
static struct {
    pthread_t thread;
    int running, stopped, n, next, made, exact, n_exact, hits;
    uint32_t generation, exact_generation, bits, type;
    uint64_t lo, hi, bytes, ns;
    VkDeviceMemory mem;
    _Atomic int ready;
    struct { uint64_t lo, size; uint32_t type; VkDeviceMemory mem; } single[OOT_EXACT_MAX];
    oot_span_t plan[OOT_PLAN_MAX];
} g_opening;
static _Atomic int g_opening_used;

static void *oot_import(void *unused) {
    (void)unused;
    const uint64_t t = now_ns();
    VkResult result = VK_SUCCESS;
    g_opening.mem = VK_NULL_HANDLE;
    s48_allocate(g_opening.lo, g_opening.hi, g_opening.bits, &g_opening.type,
                 &g_opening.mem, &result);
    g_opening.ns += now_ns() - t;
    atomic_store_explicit(&g_opening.ready, 1, memory_order_release);
    return NULL;
}

// The pool writer serializes both adoption and a competing demand import.
// A rejected speculative allocation must not poison the normal retry path.
static void oot_join_import(int discard) {
    if (!g_opening.running) return;
    pthread_join(g_opening.thread, NULL);
    g_opening.running = 0;
    if (!g_opening.mem) return;
    if (!discard && g_opening.exact && g_opening.n_exact < OOT_EXACT_MAX) {
        const int i = g_opening.n_exact++;
        g_opening.single[i].lo = g_opening.lo;
        g_opening.single[i].size = g_opening.hi - g_opening.lo;
        g_opening.single[i].type = g_opening.type;
        g_opening.single[i].mem = g_opening.mem;
        g_opening.mem = VK_NULL_HANDLE;
        g_opening.bytes += g_opening.single[i].size;
        return;
    }
    int k = 0;
    while (k < g_s48_n && (g_s48[k].lo || g_s48[k].hi)) ++k;
    if (discard || g_opening.exact || k == S48_MAXR) {
        vkFreeMemory(V.dev, g_opening.mem, NULL);
    } else {
        if (k == g_s48_n) ++g_s48_n;
        g_s48[k].lo = g_opening.lo;
        g_s48[k].hi = g_opening.hi;
        g_s48[k].type = g_opening.type;
        g_s48[k].mem = g_opening.mem;
        g_s48[k].bad = g_s48[k].nb = 0;
        g_s48_trace_result[k] = VK_SUCCESS;
        const uint64_t size = g_opening.hi - g_opening.lo;
        g_s48_bytes += size;
        g_opening.bytes += size;
        ++g_opening.made;
        nvnt_s48(g_opening.lo, size, VK_SUCCESS, g_s48_reimp, 0);
    }
    g_opening.mem = VK_NULL_HANDLE;
}

static int oot_span_busy(uint64_t lo, uint64_t hi) {
    for (int k = 0; k < g_s48_n; ++k)
        if (lo < g_s48[k].hi && g_s48[k].lo < hi) return 1;
    return 0;
}

// Direct imports have one owner. Hand them over only after the actual buffer
// requirements and backing alias have been revalidated by pool_zero_copy_at0.
static VkDeviceMemory oot_take_single(uint64_t lo, uint64_t size, uint32_t type) {
    for (int i = 0; i < g_opening.n_exact; ++i) {
        if (g_opening.single[i].lo == lo && g_opening.single[i].size == size &&
            g_opening.single[i].type == type && g_opening.single[i].mem) {
            VkDeviceMemory m = g_opening.single[i].mem;
            g_opening.single[i].mem = VK_NULL_HANDLE;
            ++g_opening.hits;
            return m;
        }
    }
    return VK_NULL_HANDLE;
}

static void oot_free_singles(void) {
    for (int i = 0; i < g_opening.n_exact; ++i)
        if (g_opening.single[i].mem) vkFreeMemory(V.dev, g_opening.single[i].mem, NULL);
    g_opening.n_exact = 0;
}
#endif
// [al, al + size) of the backing in an imported range: its memory and offset there. 0 = got; the range is imported here when none holds it yet
#if defined(DM_SNAPRYU)
extern int nvnh_oot_gpu_active(void);
static _Atomic int oot_stream_on;
void vk_oot_stream_begin(void) {
    if (!atomic_load(&oot_stream_on) && nvnh_oot_gpu_active() &&
        atomic_load(&g_oot_phase) == OOT_IN_GAME && atomic_load(&g_opening_used) &&
        dm_env_bool("SNAPRYU_OOT_STREAM", 1)) {
        atomic_store(&oot_stream_on, 1);
        VKLOG("OoT R18: Sharp stream active");
    }
}
int vk_oot_sharp_playing(void) {
    return atomic_load_explicit(&oot_stream_on, memory_order_relaxed) &&
           nvnh_oot_gpu_active() && atomic_load(&g_oot_phase) == OOT_IN_GAME;
}
static void oot_lookahead(int current, uint64_t block, uint32_t bits);
#endif
static int s48_mem(uint8_t *al, uint64_t size, uint32_t bits, VkDeviceSize align, VkDeviceMemory *mem, VkDeviceSize *off) {
    const uint64_t B = s48_blk(); if (!B || !size || !V.has_host_import || !V.get_host_ptr_props) return -1;
    const uint64_t a = (uint64_t)(uintptr_t)al, e = a + size;
#if defined(DM_SNAPRYU)
    if (g_opening.running && (a & ~(B - 1)) < g_opening.hi &&
        g_opening.lo < ((e + B - 1) & ~(B - 1))) {
        const int streaming = atomic_load(&oot_stream_on);
        // A larger demand takes precedence over the prediction. Do not
        // turn a spanning chunk into a separate, overlapping host import.
        const int miss = streaming && (a < g_opening.lo || e > g_opening.hi);
        const uint64_t started = now_ns();
        const int made = g_opening.made;
        oot_join_import(miss);
        if (streaming && g_opening.made > made) {
            static unsigned hits;
            if (++hits <= 64)
                VKLOG("OoT R18: stream hit %u, wait %.2f ms", hits, (now_ns() - started) / 1e6);
        }
    }
#endif
    int k = 0; while (k < g_s48_n && !(a >= g_s48[k].lo && e <= g_s48[k].hi)) k++;
    if (k == g_s48_n) {
        uint64_t lo = a & ~(B - 1), hi = (e + B - 1) & ~(B - 1), cut[1];
        if (nvnh_range_views((const void *)(uintptr_t)lo, hi - lo, cut, 1)) {
            // Padding can cross a Windows allocation boundary even when the chunk fits.
            // Only cache an import for the actual, aligned range in that case.
            lo = a; hi = e;
            if ((V.host_align && ((lo | size) & (V.host_align - 1))) ||
                nvnh_range_views(al, size, cut, 1)) { g_s48_alone++; return -1; }
        }
        for (int j = 0; j < g_s48_n; j++) if (lo < g_s48[j].hi && g_s48[j].lo < hi) { g_s48_alone++; return -1; }   // it would overlap a range made before
        { int d = 0; while (d < g_s48_n && (g_s48[d].lo || g_s48[d].hi)) d++; k = d; }   // NVN2: a slot s48_unref freed, else a new one
        if (k == S48_MAXR) { g_s48_alone++; return -1; }
        g_s48[k].lo = lo; g_s48[k].hi = hi; g_s48[k].mem = VK_NULL_HANDLE; g_s48[k].type = 0; g_s48[k].bad = 1; g_s48[k].nb = 0; if (k == g_s48_n) g_s48_n++;   // (bad until imported: a refusal is remembered)
        const char *why = NULL; uint64_t t0 = now_ns(); uint32_t type = UINT32_MAX;
        VkResult trace_result=VK_SUCCESS;
        why = s48_allocate(lo, hi, bits, &type, &g_s48[k].mem, &trace_result);
        if (!why) { g_s48[k].bad = 0; g_s48[k].type = type; g_s48_bytes += hi - lo;
                for (unsigned q = 0; q < 64 && q < g_s48_gone_i; q++) if (g_s48_gone[q] == lo) {   // NVN2: a range the pressure check freed, imported again
                    g_s48_gone[q] = 0; g_s48_reimp++;
                    static int nr; static uint64_t lt; uint64_t tn = now_ns(); if (nr < 8 || tn - lt > 10000000000ull) { nr++; lt = tn;
                        VKLOG("NVN2 memory pressure: s48 range %#llx +%#llx imported again after it was freed (%llu so far)", (unsigned long long)lo, (unsigned long long)(hi - lo), (unsigned long long)g_s48_reimp); }
                    break; } }
#if defined(DM_SNAPRYU)
        g_s48_trace_result[k]=why && trace_result==VK_SUCCESS ? INT32_MAX : trace_result;
        nvnt_s48(lo,hi-lo,g_s48_trace_result[k],g_s48_reimp,0);
#endif
        uint64_t dt0 = now_ns() - t0;
        __atomic_fetch_add(&g_s67_ev[0], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g_s67_ev[1], dt0, __ATOMIC_RELAXED);   // s67
        static int nl, nb; double ms = dt0 / 1e6;
        if (why ? nb++ < 32 : nl++ < 48) VKLOG("%ss48: backing range %#llx +%#llx %s in %.1f ms (%d ranges, %.0f MB imported; chunk %#llx +%#llx; %llu chunks bound so far, %llu imported alone)",
            why ? "[RED] " : "", (unsigned long long)lo, (unsigned long long)(hi - lo), why ? why : "imported", ms, g_s48_n, g_s48_bytes / 1048576.0, (unsigned long long)a,
            (unsigned long long)size, (unsigned long long)g_s48_binds, (unsigned long long)g_s48_alone);
    }
#if defined(DM_SNAPRYU)
    if (g_s48[k].bad) nvnt_s48(g_s48[k].lo,g_s48[k].hi-g_s48[k].lo,g_s48_trace_result[k],g_s48_reimp,1);
#endif
    if (g_s48[k].bad || !(bits >> g_s48[k].type & 1) || (align && (a - g_s48[k].lo) % align)) { g_s48_alone++; return -1; }
#if defined(DM_SNAPRYU)
    if (!g_s48[k].nb && atomic_load_explicit(&oot_stream_on, memory_order_relaxed))
        oot_lookahead(k, B, bits);
#endif
    *mem = g_s48[k].mem; *off = a - g_s48[k].lo; g_s48_binds++; g_s48[k].nb++; g_s48_last = k;
    { uint64_t q = g_s48_binds; if (q >= 256 && !(q & (q - 1))) VKLOG("s48: %llu chunks bound into %d ranges (%.0f MB imported), %llu imported alone", (unsigned long long)q, g_s48_n,
        g_s48_bytes / 1048576.0, (unsigned long long)g_s48_alone); }
    return 0;
}
// pool p's chunk [al, al + size) of the backing as a buffer in an imported range. 0 = made (p->buf, p->zero_copy; p->mem stays VK_NULL_HANDLE: the range's)
static int s48_bind(vkpool_t *p, uint8_t *al, uint64_t size) {
    if (!s48_blk() || !V.has_host_import) return -1;
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, 0, size, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m; VkDeviceSize o;
    if (vkCreateBuffer(V.dev, &bi, NULL, &b)) return -1;
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req);
    if (s48_mem(al, req.size > size ? req.size : size, req.memoryTypeBits, req.alignment, &m, &o)) { vkDestroyBuffer(V.dev, b, NULL); return -1; }
    const int k = g_s48_last;
    if (vkBindBufferMemory(V.dev, b, m, o)) { g_s48[k].nb--; vkDestroyBuffer(V.dev, b, NULL); return -1; }
    p->buf = b; p->mem = VK_NULL_HANDLE; p->zero_copy = 1; p->s48 = k + 1; pool_gpu_addr(p);
    return 0;
}
static int pool_zero_copy(vkpool_t *p, uint8_t *mem, uint64_t size) {
#if defined(DM_SNAPRYU)
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_S23_ALIAS"); on = !e || !*e || atoi(e) != 0; }
    uint8_t *al = on ? (uint8_t *)nvnh_import_alias(mem, size) : NULL;
    if (al) {
        int r = s48_bind(p, al, size) ? pool_zero_copy_at(p, al, size) : 0; static int n_ok, n_bad;   // s48: into a range first
        if (!r) { if (!n_ok++) VKLOG("s23: memory pool chunks are imported through SnapRYU's backing memory, not at the game's addresses (first: %p +%#llx at %p; DM_VK_S23_ALIAS=0 off)",
            (void *)mem, (unsigned long long)size, (void *)al); return 0; }
        if (r == -1) return r;
        if (n_bad++ < 8) VKLOG("[RED] s23: memory pool chunk %p +%#llx: its import through SnapRYU's backing at %p failed (%d); imported at the game's address", (void *)mem,
            (unsigned long long)size, (void *)al, r);
    } else if (on) { static int n_none; if (n_none++ < 8) VKLOG("s23: memory pool chunk %p +%#llx is not one range of SnapRYU's backing memory (a page unmapped, or not contiguous): imported at the game's address",
        (void *)mem, (unsigned long long)size); }
#endif
    return pool_zero_copy_at(p, mem, size);
}
static int pool_zero_copy_at0(vkpool_t *p, uint8_t *mem, uint64_t size);
static int pool_zero_copy_at(vkpool_t *p, uint8_t *mem, uint64_t size) {   // s67: counted and timed
    uint64_t t = now_ns(); int r = pool_zero_copy_at0(p, mem, size);
    __atomic_fetch_add(&g_s67_ev[2], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g_s67_ev[3], now_ns() - t, __ATOMIC_RELAXED); return r;
}
static int pool_zero_copy_at0(vkpool_t *p, uint8_t *mem, uint64_t size) {
    if (!V.has_host_import || !V.get_host_ptr_props) return -1;
    if (V.host_align && (((uintptr_t)mem | size) & (V.host_align - 1))) return -3;
    VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (NVNH_HOST_PROPERTIES((PFN_vkGetMemoryHostPointerPropertiesEXT)V.get_host_ptr_props, V.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, mem, &hp) || !hp.memoryTypeBits) return -6;
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, 0, size, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &p->buf)) return -2;
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, p->buf, &req);
    VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, V.has_bda ? &g_pool_af : NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, mem};
    uint32_t type = vk_mem_type(hp.memoryTypeBits & req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, size, type};
#if defined(DM_SNAPRYU)
    if (type == UINT32_MAX) nvnh_memory_local_reject(__func__, "no-compatible-import-memory-type", size);
#endif
    VkResult allocated;
#if defined(DM_SNAPRYU)
    if (g_opening.n_exact && req.size <= size &&
        (p->mem = oot_take_single((uintptr_t)mem, size, type)) != VK_NULL_HANDLE)
        allocated = VK_SUCCESS;
    else
#endif
        allocated = type == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT : vkAllocateMemory(V.dev, &ai, NULL, &p->mem);
    if (allocated != VK_SUCCESS || vkBindBufferMemory(V.dev, p->buf, p->mem, 0) != VK_SUCCESS) {
        // Only a successful allocation transfers ownership. A failed bind must
        // release that memory before an exact import retry or copied fallback.
        vkDestroyBuffer(V.dev, p->buf, NULL);
        if (allocated == VK_SUCCESS) vkFreeMemory(V.dev, p->mem, NULL);
        p->buf = VK_NULL_HANDLE; p->mem = VK_NULL_HANDLE;
        return -2;
    }
    p->zero_copy = 1; pool_gpu_addr(p);
    return 0;
}
#if defined(DM_SNAPRYU)
// s29: a bridge (s13: a range across two of a pool's per-view chunks) as one sparse buffer over two pieces imported through SnapRYU's backing alias (s23), one on
// each side of the view boundary it crosses (vkpool_t mem and mem2), when SnapRYU's device was made with sparseBinding (Qualcomm's driver offers it; Turnip only
// where its backend sets has_sparse) and its graphics queue binds sparse memory. The GPU reads and writes the game's own pages through one buffer: no copy before
// each submission, no write watch, nothing copied back. The two views' pages are not adjacent in the backing and the driver refuses one import across two views
// (0xc000000d), so bridges were copies, and Xenoblade 3 run 32 (11-12) froze on a copied bridge's write watch. Fully bound, no residency: only sparseBinding is
// needed. Each piece must be whole sparse blocks: bridge_make places the bridge so (sparse_fit). Otherwise, or when a step fails, the bridge is made as before
// (s25 alias, s28 copy). DM_VK_S29_SPARSE=0: off
static int g_sparse = -1;   // -1: not looked at yet, 0 off, 1 on
static VkDeviceSize g_sparse_align; static uint32_t g_sparse_types;
static PFN_vkQueueBindSparse p_vkQueueBindSparse;
static int sparse_ok(void) {
    if (g_sparse >= 0) return g_sparse;
    const char *why = NULL, *e = getenv("DM_VK_S29_SPARSE");
    if (e && *e && !atoi(e)) why = "DM_VK_S29_SPARSE=0";
    else if (!g_imp_set || !g_imp.core.sparseBinding) why = "SnapRYU's device was made without sparseBinding (its driver does not offer it)";
    else if (!V.has_host_import || !V.get_host_ptr_props) why = "no host memory import";
    if (!why) { VkQueueFamilyProperties qp[16]; uint32_t n = 16; vkGetPhysicalDeviceQueueFamilyProperties(V.pd, &n, qp);
        if (V.qf >= n || !(qp[V.qf].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) why = "its graphics queue does not bind sparse memory"; }
    if (!why && !(p_vkQueueBindSparse = (PFN_vkQueueBindSparse)vkGetDeviceProcAddr(V.dev, "vkQueueBindSparse"))) why = "no vkQueueBindSparse";
    if (!why) { PFN_vkGetPhysicalDeviceExternalBufferProperties ebp = (PFN_vkGetPhysicalDeviceExternalBufferProperties)p_vkGetInstanceProcAddr(V.inst, "vkGetPhysicalDeviceExternalBufferProperties");
        VkPhysicalDeviceExternalBufferInfo bi = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO, NULL, VK_BUFFER_CREATE_SPARSE_BINDING_BIT, POOL_USAGE, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
        VkExternalBufferProperties bp = {VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        if (!ebp) why = "no vkGetPhysicalDeviceExternalBufferProperties";
        else { ebp(V.pd, &bi, &bp); if (!(bp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) why = "its driver imports no host memory for sparse buffers"; } }
    if (!why) {   // the sparse block size and the memory types such a buffer takes, from a probe buffer
        VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, VK_BUFFER_CREATE_SPARSE_BINDING_BIT, 4u << 20, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
        VkBuffer b = VK_NULL_HANDLE;
        if (vkCreateBuffer(V.dev, &bi, NULL, &b)) why = "a sparse buffer could not be made";
        else { VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req); vkDestroyBuffer(V.dev, b, NULL); g_sparse_align = req.alignment; g_sparse_types = req.memoryTypeBits;
            if (!g_sparse_align || (g_sparse_align & (g_sparse_align - 1)) || g_sparse_align > (1u << 20) || (V.host_align > g_sparse_align)) why = "its sparse block size is not usable";
            else if (vk_mem_type(g_sparse_types, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0) == UINT32_MAX)
                why = "no host-visible coherent memory type for the sparse buffer"; } }
    g_sparse = !why;
    VKLOG("s29: bridges as sparse buffers %s%s (sparse block %llu KB, memory types %#x; DM_VK_S29_SPARSE=0 off)", why ? "off: " : "on", why ? why : "", (unsigned long long)(g_sparse_align >> 10), g_sparse_types);
    return g_sparse;
}
// NVN2 sparse layered images (gfx_vk_tex.c s2sp_*): sparse image binding needs only the device's sparseBinding, a queue that binds sparse memory and vkQueueBindSparse
// (sparse_ok above also asks for the host memory import that s29's buffers need; these images take device memory)
int vk_sparse_bind_ok(void) {
    static int ok = -1; if (ok >= 0) return ok;
    ok = 0;
    if (g_imp_set && g_imp.core.sparseBinding) {
        VkQueueFamilyProperties qp[16]; uint32_t n = 16; vkGetPhysicalDeviceQueueFamilyProperties(V.pd, &n, qp);
        if (V.qf < n && (qp[V.qf].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) {
            if (!p_vkQueueBindSparse) p_vkQueueBindSparse = (PFN_vkQueueBindSparse)vkGetDeviceProcAddr(V.dev, "vkQueueBindSparse");
            ok = p_vkQueueBindSparse != NULL; } }
    VKLOG("NVN2 sparse: sparse image binding %s", ok ? "available" : "not available (sparseBinding, a sparse queue or vkQueueBindSparse missing)");
    return ok;
}
// NVN2 2D sparse tiles (gfx_vk_tex.c s2tile_*, the emu's UsesSparseTiles): images with residency need SnapRYU's device made with sparseResidencyImage2D (the emu enables it on
// Turnip) and the standard 2D block shape (a 64 KiB block of the standard texel shape for each size, which a guest sparse texture's 64 KB tile matches). Logged once
int vk_sparse_tiles_ok(void) {
    static int ok = -1; if (ok >= 0) return ok;
    int res = 0;
#if defined(DM_SNAPRYU)
    res = g_imp_set && g_imp.core.sparseResidencyImage2D;
#endif
    const VkPhysicalDeviceSparseProperties *sp = &V.props.sparseProperties;
    ok = vk_sparse_bind_ok() && res && sp->residencyStandard2DBlockShape;
    VKLOG("NVN2 sparse tiles: %s (sparseResidencyImage2D enabled %d, residencyStandard2DBlockShape %d, residencyNonResidentStrict %d, residencyAlignedMipSize %d)",
        ok ? "available" : "not available: big 2D images in sparse pools take whole memory", res, sp->residencyStandard2DBlockShape, sp->residencyNonResidentStrict, sp->residencyAlignedMipSize);
    return ok;
}
// bak83: NVN2 sparse tiles shared by physical memory (gfx_vk_tex.c ps_*) bind one memory range into several images (and several places of one), which takes
// sparseResidencyAliased on the device (Eden enables the core features its driver offers; our Turnip offers it: _xfer/tile_probe/feat_probe.txt) and SPARSE_ALIASED images
int vk_sparse_aliased_ok(void) {
    static int ok = -1; if (ok >= 0) return ok;
    int en = 0;
#if defined(DM_SNAPRYU)
    en = g_imp_set && g_imp.core.sparseResidencyAliased;
#endif
    ok = en;
    VKLOG("NVN2 sparse tiles: aliased residency %s (sparseResidencyAliased enabled %d)", ok ? "available" : "not available: tiles are not shared by physical memory", en);
    return ok;
}
void vk_image_sparse_reqs(VkImage img, uint32_t *n, VkSparseImageMemoryRequirements *r) {
    static PFN_vkGetImageSparseMemoryRequirements f; if (!f) f = (PFN_vkGetImageSparseMemoryRequirements)vkGetDeviceProcAddr(V.dev, "vkGetImageSparseMemoryRequirements");
    if (!f) { *n = 0; return; }
    f(V.dev, img, n, r);
}
// Bound before the submission that uploads and samples the memory is recorded further (the replay thread, as the emu path's BindLayers waits for its fence)
int vk_bind_sparse_wait(const VkBindSparseInfo *bs) {
    if (!vk_sparse_bind_ok()) return -1;
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f = VK_NULL_HANDLE;
    if (vkCreateFence(V.dev, &fi, NULL, &f)) return -2;
    vk_queue_lock(); VkResult r = p_vkQueueBindSparse(V.q, 1, bs, f); vk_queue_unlock();
    if (r) { vkDestroyFence(V.dev, f, NULL); return -3; }
    if (vkWaitForFences(V.dev, 1, &f, VK_TRUE, 2000000000ull) != VK_SUCCESS) return -4;   // a bind still pending: its fence is kept
    vkDestroyFence(V.dev, f, NULL); return 0;
}
// s29: [*lo, *hi), the bridge bridge_make wants for [addr, addr + len) across the end b of chunk p, moved onto whole sparse blocks on each side of b, inside the two
// views that meet at b. Left as it is when that cannot hold the range (a view too short there) or b is not where two views meet
static void sparse_fit(const vkpool_t *p, uint64_t addr, uint64_t len, uint64_t *lo, uint64_t *hi) {
    if (!sparse_ok()) return;
    const uint64_t a = g_sparse_align, b = p->hi; uint64_t c[8]; int n;
    if (b <= *lo || b >= *hi) return;
    if (nvnh_range_views((const void *)(uintptr_t)(b - 0x1000), 0x2000, c, 8) != 1 || c[0] != 0x1000) return;
    uint64_t vlo = *lo, vhi = *hi;
    if ((n = nvnh_range_views((const void *)(uintptr_t)vlo, b - vlo, c, 8)) > 0) { if (n >= 8) return; vlo += c[n - 1]; }
    if ((n = nvnh_range_views((const void *)(uintptr_t)b, vhi - b, c, 8)) > 0) vhi = b + c[0];
    const uint64_t l = b - (b - vlo) / a * a, h = b + (vhi - b) / a * a;
    if (l > addr || h < addr + len || l >= b || h <= b) return;
    *lo = l; *hi = h;
}
#include "oot_sparse_bridge.h"
extern int nvnh_oot_gpu_active(void);
// s29: the bridge [lo, hi) as one sparse buffer over its two pieces. 0: made (p->buf, p->mem, p->mem2); negative: not, nothing kept (the bridge is made as before)
static int sparse_bridge(vkpool_t *p, uint64_t lo, uint64_t hi) {
    if (!sparse_ok()) return -8;
    static int nlog; const char *step = NULL; uint64_t c[2]; int rc = 0;
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory m[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}; uint64_t n[2] = {0, 0}; uint8_t *at[2] = {NULL, NULL};
    VkDeviceMemory m48[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}; VkDeviceSize o48[2] = {0, 0};   // s48: a piece in an imported range (never freed here)
    int r48[2] = {-1, -1};   // NVN2 (11-16): the range each s48 piece binds into, given back (s48_unref) with the bridge, so a range no buffer holds can be freed
    const int cuts = nvnh_range_views((const void *)(uintptr_t)lo, hi - lo, c, 2);
    if (cuts == 2 && p->bridge && p->serial && nvnh_oot_gpu_active() && s48_sparse_on() && s48_blk() &&
        oot_sparse_views(p, lo, hi)) return 0;
    if (cuts != 1) { rc = -9; step = "it is not two views meeting once"; }
    else { n[0] = c[0]; n[1] = hi - lo - c[0]; if (n[0] % g_sparse_align || n[1] % g_sparse_align) { rc = -10; step = "its pieces are not whole sparse blocks"; } }
    for (int k = 0; k < 2 && !rc; k++) if (!(at[k] = (uint8_t *)nvnh_import_alias((const void *)(uintptr_t)(lo + (k ? n[0] : 0)), n[k]))) { rc = -11; step = "a piece is not one range of SnapRYU's backing memory"; }
    VkMemoryRequirements req = {0};
    if (!rc) { VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, VK_BUFFER_CREATE_SPARSE_BINDING_BIT, hi - lo, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
        if (vkCreateBuffer(V.dev, &bi, NULL, &buf)) { buf = VK_NULL_HANDLE; rc = -12; step = "making the sparse buffer"; }
        else { vkGetBufferMemoryRequirements(V.dev, buf, &req); if (!req.alignment || n[0] % req.alignment || n[1] % req.alignment) { rc = -10; step = "its pieces are not whole sparse blocks of this buffer"; } } }
    for (int k = 0; k < 2 && !rc; k++) {
        VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (NVNH_HOST_PROPERTIES((PFN_vkGetMemoryHostPointerPropertiesEXT)V.get_host_ptr_props, V.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, at[k], &hp)) { rc = -13; step = "the piece's host pointer properties"; break; }
        uint32_t type = vk_mem_type(hp.memoryTypeBits & req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, V.has_bda ? &g_pool_af : NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, at[k]};
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, n[k], type};
        if (type == UINT32_MAX) { rc = -14; step = "no memory type both the piece and the sparse buffer take"; }
        else if (s48_sparse_on() && !s48_mem(at[k], n[k], req.memoryTypeBits, req.alignment, &m48[k], &o48[k])) { m[k] = m48[k]; r48[k] = g_s48_last; }   // s48
        else if (vkAllocateMemory(V.dev, &ai, NULL, &m[k])) { m[k] = VK_NULL_HANDLE; rc = -15; step = "importing a piece"; }
    }
    if (!rc) {
        VkSparseMemoryBind sb[2] = {{0, n[0], m[0], o48[0], 0}, {n[0], n[1], m[1], o48[1], 0}};   // (s48: offsets in ranges)
        VkSparseBufferMemoryBindInfo bb = {buf, 2, sb};
        VkBindSparseInfo bs = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, NULL, 0, NULL, 1, &bb, 0, NULL, 0, NULL, 0, NULL};
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f = VK_NULL_HANDLE;
        if (vkCreateFence(V.dev, &fi, NULL, &f)) { rc = -16; step = "making a fence"; }
        else { vk_queue_lock(); VkResult r = p_vkQueueBindSparse(V.q, 1, &bs, f); vk_queue_unlock();
            if (r) { rc = -17; step = "vkQueueBindSparse"; vkDestroyFence(V.dev, f, NULL); }
            else if (vkWaitForFences(V.dev, 1, &f, VK_TRUE, 2000000000ull) != VK_SUCCESS) {   // a bind still pending: its buffer, memory and fence are kept (never used)
                if (nlog++ < 16) VKLOG("[RED] s29: bridge %#llx +%#llx: the sparse bind did not finish in 2 s: made as before", (unsigned long long)lo, (unsigned long long)(hi - lo));
                return -18; }
            else vkDestroyFence(V.dev, f, NULL); }
    }
    if (rc) {
        if (buf) vkDestroyBuffer(V.dev, buf, NULL);
        for (int k = 0; k < 2; k++) if (m[k] && m[k] != m48[k]) vkFreeMemory(V.dev, m[k], NULL);   // (s48: a range's memory stays)
        for (int k = 0; k < 2; k++) if (r48[k] >= 0) s48_unref(r48[k]);   // (its count back: the piece is not kept)
        if (nlog++ < 16) VKLOG("%ss29: bridge %#llx +%#llx: %s (%d): made as before", rc <= -11 ? "[RED] " : "", (unsigned long long)lo, (unsigned long long)(hi - lo), step, rc);
        return rc;
    }
    p->buf = buf; p->mem = m48[0] ? VK_NULL_HANDLE : m[0]; p->mem2 = m48[1] ? VK_NULL_HANDLE : m[1]; p->zero_copy = 1; pool_gpu_addr(p);
    p->s48 = r48[0] + 1; p->s48b = r48[1] + 1;   // NVN2 (11-16): its ranges, given back where the pool's chunks give theirs (pool_release, mtl_pool_del)   // (s48: a range's memory is never freed with the pool)
    if (nlog++ < 16) VKLOG("s29: bridge %#llx +%#llx is one sparse buffer over two pieces imported through SnapRYU's backing (%#llx + %#llx, views meeting at %#llx): not copied",
        (unsigned long long)lo, (unsigned long long)(hi - lo), (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)(lo + n[0]));
    return 0;
}
// s30c: a self-test of s29 at start. The first memory pool the game makes across a mapped-view boundary gets a sparse bridge over one sparse block on each
// side of its first boundary; the GPU copies 4 KB either side of the seam into host memory and that is compared with the game's own bytes (read only: nothing
// is written into the game's memory). Logs "s30c:" once per process: whether bridges can be sparse here (the s29 line comes with it) and whether the GPU reads
// the right pages on both sides. Bayonetta 3 (11-13): a copied bridge across such a boundary lost the GPU's writes and drew stale buildings in some runs.
// DM_VK_S30C_SELFTEST=0: off
static void s30c_selftest(uint64_t base, uint64_t size, const uint64_t *cut, int nc) {
    static int done;
    if (done || !g_imp_set) return;   // (sparse_ok decides once: never before SnapRYU's device is known)
    const char *e = getenv("DM_VK_S30C_SELFTEST");
    if (e && *e && !atoi(e)) { done = 1; return; }
    if (!sparse_ok()) { done = 1; VKLOG("s30c: sparse self-test skipped: bridges cannot be sparse buffers here (the s29 line says why)"); return; }
    const uint64_t a = g_sparse_align; const VkDeviceSize n = 0x2000;
    for (int k = 0; k < nc; k++) {
        uint64_t next = k + 1 < nc ? cut[k + 1] : size, c[2];
        if (cut[k] < a || next - cut[k] < a || a < n / 2) continue;
        uint64_t b = base + cut[k], lo = b - a, hi = b + a;
        if (nvnh_range_views((const void *)(uintptr_t)lo, hi - lo, c, 2) != 1 || c[0] != a) continue;
        done = 1;
        vkpool_t t; memset(&t, 0, sizeof t); t.lo = lo; t.hi = hi; t.base = base; t.end = base + size; t.bridge = 1;
        int rc = sparse_bridge(&t, lo, hi);
        if (rc) { VKLOG("[RED] s30c: sparse self-test at the view boundary %#llx: no sparse bridge (%d, the s29 line says why)", (unsigned long long)b, rc); return; }
        VkBuffer rb = VK_NULL_HANDLE; VkDeviceMemory rm = VK_NULL_HANDLE; void *rp = NULL; VkCommandPool cp = VK_NULL_HANDLE; VkCommandBuffer cb = VK_NULL_HANDLE; VkFence f = VK_NULL_HANDLE;
        const char *step = NULL;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (vkCreateBuffer(V.dev, &bi, NULL, &rb)) { rb = VK_NULL_HANDLE; step = "a readback buffer"; }
        if (!step) { VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, rb, &req);
            uint32_t ty = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, ty};
            if (ty == UINT32_MAX || vkAllocateMemory(V.dev, &ai, NULL, &rm)) { rm = VK_NULL_HANDLE; step = "readback memory"; }
            else if (vkBindBufferMemory(V.dev, rb, rm, 0) || vkMapMemory(V.dev, rm, 0, VK_WHOLE_SIZE, 0, &rp)) step = "mapping the readback memory"; }
        if (!step) { VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, V.qf};
            if (vkCreateCommandPool(V.dev, &pi, NULL, &cp)) { cp = VK_NULL_HANDLE; step = "a command pool"; } }
        if (!step) { VkCommandBufferAllocateInfo ci = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (vkAllocateCommandBuffers(V.dev, &ci, &cb)) step = "a command buffer"; }
        if (!step) { VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; if (vkCreateFence(V.dev, &fi, NULL, &f)) { f = VK_NULL_HANDLE; step = "a fence"; } }
        if (!step) {
            VkCommandBufferBeginInfo bb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            vkBeginCommandBuffer(cb, &bb);
            VkBufferCopy cr = {a - n / 2, 0, n}; vkCmdCopyBuffer(cb, t.buf, rb, 1, &cr);
            VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            vk_f0_result(vkEndCommandBuffer(cb), "vkEndCommandBuffer(pool-bridge)", 0);
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
            vk_queue_lock(); VkResult r = vkQueueSubmit(V.q, 1, &si, f); vk_queue_unlock();
            vk_f0_result(r, "vkQueueSubmit(pool-bridge)", 0);
            if (r) step = "the submission";
            else if (vkWaitForFences(V.dev, 1, &f, VK_TRUE, 2000000000ull) != VK_SUCCESS) {   // still pending: everything is kept (never used again)
                VKLOG("[RED] s30c: sparse self-test at the view boundary %#llx: the GPU copy did not finish in 2 s", (unsigned long long)b); return; }
        }
        if (step) VKLOG("[RED] s30c: sparse self-test at the view boundary %#llx: %s failed", (unsigned long long)b, step);
        else {
            const uint8_t *g = (const uint8_t *)(uintptr_t)(b - n / 2), *v = (const uint8_t *)rp; uint64_t bad = 0, first = 0;
            for (uint64_t i = 0; i < n; i++) if (g[i] != v[i]) { if (!bad++) first = i; }
            uint64_t nz = 0; for (uint64_t i = 0; i < n; i++) nz += g[i] != 0;
            if (!bad) VKLOG("s30c: sparse self-test at the view boundary %#llx (pool %#llx +%#llx, sparse block %llu KB): the GPU reads the game's bytes on both sides (%llu of %llu nonzero): sparse bridges work",
                (unsigned long long)b, (unsigned long long)base, (unsigned long long)size, (unsigned long long)(a >> 10), (unsigned long long)nz, (unsigned long long)n);
            else VKLOG("[RED] s30c: sparse self-test at the view boundary %#llx: %llu of %llu bytes differ, first at seam %+lld (the game may have written meanwhile; if it is a whole side, the bind is wrong)",
                (unsigned long long)b, (unsigned long long)bad, (unsigned long long)n, (long long)first - (long long)(n / 2));
        }
        if (f) vkDestroyFence(V.dev, f, NULL);
        (void)cp;   // s30c: kept, as the host's other command pools (vkDestroyCommandPool is not in gfx_vk.h's entry-point list)
        if (rb) vkDestroyBuffer(V.dev, rb, NULL);
        if (rm) vkFreeMemory(V.dev, rm, NULL);
        vkDestroyBuffer(V.dev, t.buf, NULL); vkFreeMemory(V.dev, t.mem, NULL); vkFreeMemory(V.dev, t.mem2, NULL);
        return;
    }
}
#endif
// s25: a bridge (s13: a range across two of a pool's per-view chunks) is imported through SnapRYU's backing alias (s23) when its pages are one range there, instead
// of copied. The import WDDM refused across two of the game's views (s12) is one view in the backing, so the bridge is the same memory as the chunks beside it:
// no copy refreshed before each submission, and nothing copied back over what the GPU wrote through those chunks (a copied bridge's copy-back put its stale copy
// there). Xenoblade 3 run 30 (11-12): the first copied bridge, 37 ms after it was made, an access violation in the completion thread's copy. -7: copied as before
// (no alias: the two views' pages are not adjacent in the backing). DM_VK_S25_BRIDGE=0: always copied
static int bridge_zero_copy(vkpool_t *p, uint8_t *mem, uint64_t size) {
#if defined(DM_SNAPRYU)
    if (!sparse_bridge(p, (uint64_t)(uintptr_t)mem, (uint64_t)(uintptr_t)mem + size)) return 0;   // s29
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_S25_BRIDGE"); on = !e || !*e || atoi(e) != 0; }
    uint8_t *al = on ? (uint8_t *)nvnh_import_alias(mem, size) : NULL;
    int r = al ? (s48_bind(p, al, size) ? pool_zero_copy_at(p, al, size) : 0) : -7;   // s48: into a range first
    static int n; if (on && n++ < 16) VKLOG("%ss25: bridge %p +%#llx %s (%d)", r ? "[RED] " : "", (void *)mem, (unsigned long long)size,
        !al ? "is not one range of SnapRYU's backing memory: copied" : r ? "refused through SnapRYU's backing: copied" : "imported through SnapRYU's backing, not copied", r);
    return r ? -7 : 0;
#else
    (void)p; (void)mem; (void)size; return -7;
#endif
}
// (r78's big pools in chunks by stride, made for a Switch 2 game's 2.4 GB pool on a Mac, are deleted: s13, NPARK 11-12. SnapRYU makes a pool one chunk per
// mapped view: mtl_pool_add)
static int pool_lazy(void); static uint64_t g_reg_bytes, g_zc_bytes, g_cp_bytes;   // (r77, below)
// nvn_dirty_defrag: the Android port maps a zero-copy pool's dma-buf again in one piece; an imported pool is the game's own pages, nothing to map. 0 = done
int vk_pool_remap_ro(void *mem, size_t len) {
    int rc = 0; uint64_t done = 0;
    pool_rdlock();
    for (int i = 0; i < g_npool && !rc; i++) {
        vkpool_t *p = &g_pool[i]; if (p->base != (uint64_t)(uintptr_t)mem || p->end - p->base != len) continue;
        if (p->buf && !p->zero_copy && !p->shadow) { rc = -1; break; }   // (no buffer yet, r77: nothing mapped either)
        done += p->hi - p->lo;
    }
    pool_unlock();
    return !rc && done == len ? 0 : -1;
}
// Pools over ZC_CHUNK are made of chunks of at most that size, each a pool entry with a buffer of its own (the Android port's limit for its hardware buffers, kept: DK's
// 9 GB pool is more than one buffer's maxStorageBufferRange anyway). A range across two chunks has no buffer (vk_pool_of)
#define ZC_CHUNK 0x10000000ull
// Pages both the CPU and the GPU wrote while a submission ran: pools_copy_back used to leave the whole page as the CPU wrote it (copying it back put old bytes over the
// game's new ones: r14), and the next sync then put the CPU's page over the GPU's copy, so the GPU's writes there were lost (DK, 11-04: the terrain's triangles, which its
// geometry shader writes to memory, flickered in and out; 400-600 such pages every 120 submissions, 150-350 more from raw global memory). Merged word by word instead: the
// content the page had at the sync is kept when the CPU first writes it (the dirty tracking's fault, before the page is made writable: snap_hook), and a word the GPU
// changed from it goes back unless the CPU changed that word too (then the CPU's stays). A page with no snapshot of this sync is left as before.
// SNAP_N slots by page hash, a later page taking a slot over: a slot's first snapshot of the current sync is kept (the page's first write after it)
enum { SNAP_N = 16384, SNAP_PG = 4096 };
typedef struct { _Atomic uint64_t seq, page, taken; uint8_t d[SNAP_PG]; } snap_t;
static snap_t *g_snaps; static _Atomic uint64_t g_snap_epoch;   // epoch: the dirty clock at the end of the latest sync (vk_pools_sync), which the completion thread's copy-back runs under
static _Atomic uint64_t g_snap_taken; static uint64_t g_mg_pages, g_mg_words, g_mg_both, g_mg_none;
static inline unsigned snap_slot(uint64_t pg) { return (unsigned)(((pg >> 12) * 0x9E3779B97F4A7C15ull) >> (64 - 14)); }
static void snap_hook(uintptr_t a, size_t len, uint64_t now) {   // the fault path: atomics and memcpy only
    snap_t *s = g_snaps; if (len != SNAP_PG || !s) return;
    s += snap_slot(a); uint64_t q = atomic_load(&s->seq), ep = atomic_load(&g_snap_epoch);
    if ((q & 1) || (atomic_load(&s->page) == a && atomic_load(&s->taken) >= ep)) return;   // being written; or this sync's first already kept
    if (!atomic_compare_exchange_strong(&s->seq, &q, q + 1)) return;
    if (atomic_load(&s->page) == a && atomic_load(&s->taken) >= ep) { atomic_store(&s->seq, q + 2); return; }
    atomic_store(&s->page, a); atomic_store(&s->taken, now); memcpy(s->d, (const void *)a, SNAP_PG);
    atomic_store(&s->seq, q + 2); atomic_fetch_add(&g_snap_taken, 1);
}
// [a, e) in one page of pool p, which the CPU wrote after the sync: the GPU's words merged into the guest's page. 0 = no snapshot of this sync (left as it is)
void dm_guest_write_prepare(void *addr, size_t len);
static int snap_merge(const vkpool_t *p, uint64_t a, uint64_t e) {
    uint64_t pg = a & ~(uint64_t)(SNAP_PG - 1); if (!g_snaps) return 0;
    snap_t *s = g_snaps + snap_slot(pg); static uint8_t base[SNAP_PG];   // (the completion thread alone)
    uint64_t q = atomic_load(&s->seq);
    if ((q & 1) || atomic_load(&s->page) != pg || atomic_load(&s->taken) < atomic_load(&g_snap_epoch)) { g_mg_none++; return 0; }
    memcpy(base, s->d, SNAP_PG);
    if (atomic_load(&s->seq) != q) { g_mg_none++; return 0; }
    g_mg_pages++;
    uint64_t lo = a & ~3ull, hi = (e + 3) & ~3ull; if (lo < p->lo) lo = p->lo; if (hi > p->hi) hi = p->hi; if (hi > pg + SNAP_PG) hi = pg + SNAP_PG;
#if defined(DM_SNAPRYU)
    if (hi > lo) nvnc_cpu(lo, hi - lo, NVNC_GPU_WRITEBACK); // possible partial merge, no CPU-generation promotion
#endif
    for (uint64_t x = lo; x + 4 <= hi; x += 4) { uint32_t b, sv, gv; memcpy(&b, base + (x - pg), 4); memcpy(&sv, p->shadow + (x - p->lo), 4);
        if (sv == b) continue;
        memcpy(&gv, (const void *)(uintptr_t)x, 4);
        if (gv == b) { dm_guest_write_prepare((void *)(uintptr_t)x, 4); memcpy((void *)(uintptr_t)x, &sv, 4); g_mg_words++; } else g_mg_both++; }   // (prepare: the page may be protected again)
    return 1;
}
static void pool_add_one(const void *mem, uint64_t size, uint64_t base, uint64_t end);
// DM_VK_ZEROCOPY_MAX_MB=<n>: pools bigger than n MB are copied, not zero-copy, and kept whole (a copied pool takes no hardware buffer, so no chunks). The Legion Y700
// 2023's gralloc aborts the process (no error returned) allocating a hardware buffer for Unicorn Overlord's 860 MB pool, while its pools up to 250 MB are fine
static int zc_over(uint64_t size) { static uint64_t m = 1; if (m == 1) { const char *e = getenv("DM_VK_ZEROCOPY_MAX_MB"); m = e && atoi(e) > 0 ? (uint64_t)atoi(e) << 20 : 0; } return m && size > m; }
void mtl_pool_add(const void *mem, uint64_t size) {
    vk_init();
    if (!size) return;
#if defined(DM_SNAPRYU)
    // s12: SnapRYU maps each block its kernel's page heap hands out (at most 1 GB physically contiguous) as a view of its own, and the driver refuses an import
    // across two views (0xc000000d). r78's chunks by stride (deleted) crossed them: Bayonetta 3's title had an 80 MB chunk refused and copied, and the masked head lost its body
    // when that copy came first. So a pool is made one chunk per mapped view, each imported at its first GPU use; a range across two views has no buffer (as one
    // across two chunks). A view over ZC_CHUNK is not cut further: Windows has no hardware-buffer limit (a binding's range is bounded by the device, not the chunk)
    if (!(((uintptr_t)mem | size) & 0xfff)) {
        uint64_t cut[16]; int nc = nvnh_range_views(mem, size, cut, 16);
        if (nc || size > ZC_CHUNK) {
            uint64_t a = (uint64_t)(uintptr_t)mem, from = 0; int nx = 0;
            // NVN2 (Switch 2 boots only, dm_sdk_ounce): a view over S2_VIEW_MAX is cut further, inside the view, into S2_CHUNK chunks, each imported at its first GPU use.
            // HWAoI (11-15 run 2): one 2 GB view (0x3285000000) was one chunk; with 1460 MB already imported its import was refused (-2; the driver's limit near 3.4 GB,
            // r77 above), so it was copied, and the budget released and re-copied the 2 GB copy 29 times (0.6-1.8 s with the GPU idle each time). In chunks, only
            // what the GPU reads as buffers is imported; a range across two chunks of one view gets a bridge (s13), which imports within the view.
            // Switch 1 keeps one chunk per view (s12, s13). DM_VK_S2_CHUNK_MB=0 off
            static uint64_t s2c = 1; if (s2c == 1) { const char *e = getenv("DM_VK_S2_CHUNK_MB"); s2c = (uint64_t)(e && *e ? atoll(e) : 64) << 20; }
            const uint64_t S2_VIEW_MAX = 512ull << 20;
            const int s2 = dm_sdk_ounce() && s2c && !(s2c & 0xfff);
            for (int k = 0; k <= nc; k++) { uint64_t to = k < nc ? cut[k] : size;
                if (s2 && to - from > S2_VIEW_MAX) {
                    for (uint64_t o = from; o < to; o += s2c) { uint64_t e = to - o < s2c ? to : o + s2c; pool_add_one((const uint8_t *)mem + o, e - o, a, a + size); nx++; }
                } else if (to > from) pool_add_one((const uint8_t *)mem + from, to - from, a, a + size);
                from = to; }
            if (nx) VKLOG("NVN2 s12: memory pool %p +%#llx: views over %llu MB cut into %llu MB chunks inside the view (%d such chunks), each made at its first GPU use (DM_VK_S2_CHUNK_MB=0 off)",
                mem, (unsigned long long)size, (unsigned long long)(S2_VIEW_MAX >> 20), (unsigned long long)(s2c >> 20), nx);
            VKLOG("s12: memory pool %p +%#llx: %d chunk%s, one per mapped view, each made at its first GPU use (%.1f MB in pools)", mem, (unsigned long long)size, nc + 1,
                nc ? "s" : "", g_reg_bytes / 1048576.0);
            __atomic_fetch_add(&g_s67_ev[4], 1, __ATOMIC_RELAXED);   // s67
            s30c_selftest(a, size, cut, nc);   // s30c: once per process, at the first pool across a view boundary
            return; } }
#endif
    uint64_t a = (uint64_t)(uintptr_t)mem, c = ((a | size) & 0xfff) || zc_over(size) ? size : ZC_CHUNK;
    for (uint64_t o = 0; o < size; o += c) pool_add_one((const uint8_t *)mem + o, size - o < c ? size - o : c, a, a + size);
    if (size > c) VKLOG("memory pool %p +%#llx: %llu chunks of at most %#llx", mem, (unsigned long long)size, (unsigned long long)((size + c - 1) / c), c);
}
// r77: a chunk's GPU buffer is made on its first GPU use (vk_pool_of), not when the game makes the pool. Imported or copied whole up front, every pool pinned or
// duplicated all of the game's pool memory: Hyrule Warriors: Age of Imprisonment (11-08) has 5 GB of pools, much of it texture storage the GPU never reads as a buffer
// (textures are uploaded from the CPU's pages through the scratch buffers). 3.4 GB were imported and the driver refused more (0xc0000017), 1.5 GB more were copied,
// and at about 210 s of a battle the GPU's share of system memory (7.8 GB, half the RAM) ran out. Raw global memory reaches the chunks made so far (vk_gmem_map is
// rebuilt when one is made). DM_VK_POOL_LAZY=0: every chunk made when the pool is, as before
static pthread_once_t pool_lazy_once = PTHREAD_ONCE_INIT;
static int pool_lazy_override = -1;
static void pool_lazy_configure(void) {
    const char *value = getenv("DM_VK_POOL_LAZY");
    if (value && *value) pool_lazy_override = atoi(value) != 0;
}
#if defined(DM_SNAPRYU)
static void oot_log_eager_pools(void) {
    VKLOG("OoT: lazy pool allocation with buffer-addressed ranges + >=512 MB non-texture scan in vk_gmem_map (DM_VK_POOL_LAZY=0 restores full eager allocation)");
}
#endif
static int pool_lazy(void) {
    pthread_once(&pool_lazy_once, pool_lazy_configure);
    if (pool_lazy_override >= 0) return pool_lazy_override;
#if defined(DM_SNAPRYU)
    if (nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS)) {
        static pthread_once_t noted = PTHREAD_ONCE_INIT;
        pthread_once(&noted, oot_log_eager_pools);
        return 1;
    }
#endif
    return 1;
}
static uint64_t g_reg_bytes, g_zc_bytes, g_cp_bytes;   // pool memory registered; made zero-copy, made copied (under the write lock)
static uint64_t g_sync_bytes, g_sync_full; static int g_shadow_pools;   // (defined below: a chunk copied at its first use counts as a sync)
static VkResult shadow_range(vkpool_t *p, uint64_t off, uint64_t n, int inval);
extern uint64_t g_nsubs;   // submissions begun (mtl_sub_begin): a chunk's last use (used) and its next try after a failure (retry) count in them
static uint64_t g_pool_ser;   // serials, under the write lock: a chunk made again gets a new one (caches of views over its buffer key on it)
// NVN2 copied pools: exact byte comparison, and waits narrowed to work that may
// access a copy or change its guest source. No extra mirror or staging allocation.
// DM_VK_POOL_SYNC_MODE bits: 1 differential copies, 2 dependency waits (default 3).
static int g_pool_sync_mode = 3;
static pthread_once_t g_pool_sync_once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t g_pool_sync_fence;
static uint64_t g_pool_sync_narrow, g_pool_sync_fullwait;
static int g_pool_compare_valid = 1;   // a refused command buffer may have lost its host-read barrier
static int g_pool_demand = 1, g_pool_demand_active;
static uint64_t g_pool_sync_epoch, g_pool_demand_pending;
static uint64_t g_pool_deferred_bytes, g_pool_demand_bytes, g_pool_guard_bytes;
static void pool_sync_deferred(vkpool_t *p, int guard);
static void pool_sync_pending(uint64_t lo, uint64_t hi);
extern uint64_t g_ns_poolsync;
static void pool_sync_init(void) {
    const char *e = getenv("DM_VK_POOL_SYNC_MODE");
    if (e && *e && atoi(e) >= 0 && atoi(e) <= 3) g_pool_sync_mode = atoi(e);
    e = getenv("DM_VK_POOL_DEMAND"); if (e && *e) g_pool_demand = atoi(e) != 0;
    VKLOG("NVN2 copied-pool synchronization: mode %d (1 exact differential copies, 2 dependency waits; DM_VK_POOL_SYNC_MODE=0 legacy)", g_pool_sync_mode);
    VKLOG("NVN2 copied-pool demand refresh: %s (DM_VK_POOL_DEMAND=0 eager; raw addressing and early submission refresh pending copies)", g_pool_demand ? "on" : "off");
}
static int pool_sync_mode(void) {
    if (!dm_sdk_ounce()) return 0;
    pthread_once(&g_pool_sync_once, pool_sync_init);
    return g_pool_sync_mode;
}
static void pool_fence_max(_Atomic uint64_t *dst, uint64_t fence) {
    uint64_t old = atomic_load(dst);
    while (old < fence && !atomic_compare_exchange_weak(dst, &old, fence)) {}
}
static void pool_used(vkpool_t *p) {
    if (g_pool_demand_active && p->shadow && vk_sub_open()) pool_sync_deferred(p, 0);
    p->used = g_nsubs;
    if (dm_sdk_ounce() && p->shadow && vk_sub_open()) pool_fence_max(&g_pool_sync_fence, mtl_last_fence() + 1);
}
static uint64_t g_rel_bytes, g_rel_n;   // r78: chunk memory released, chunks released
// r78: chunks not used for idle submissions, the longest unused first, until want bytes are released (under the write lock). The buffer goes once the GPU is past the
// current submission (deferred); the entry stays, with no buffer, and its next use makes it again (vk_pool_of): an imported chunk is the game's own pages, a copied one
// is copied again from them (the GPU's writes were copied back after each submission). Returns the bytes released
static uint64_t g_gmem_sub;   // r78: the submission that last bound raw global memory's pool table (vk_gmem_map): its chunks are reached with no lookup
static uint64_t g_gmem_rebuilds;   // NVN2 memory report: raw global memory pool tables built (vk_gmem_map)
static int g_rel_zc_only;     // NVN2: pool_budget on a Switch 2 boot releases imported chunks only (see pool_budget)
static uint32_t g_pool_addr_gen;
static uint64_t pool_release(uint64_t want, uint64_t idle, int now) {   // now: destroyed at once (none of them is in a submission in flight or being recorded)
    uint64_t got = 0;
    int addr_released = 0;
    while (got < want) {
        vkpool_t *o = NULL;
        for (int i = 0; i < g_npool; i++) {
            vkpool_t *p = &g_pool[i];
            if (!p->buf || (g_rel_zc_only && !p->zero_copy) || p->used + idle >= g_nsubs) continue;
#if defined(DM_SNAPRYU)
            if (nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS) && __atomic_load_n(&p->addr_given, __ATOMIC_RELAXED) != 0 &&
                g_gmem_sub + idle >= g_nsubs && !(idle >= 300 && g_zc_bytes > (2800ull << 20) && p->used + 600 < g_nsubs)) continue;
#endif
            if (!o || p->used < o->used) o = p;
        }
        if (!o) break;
        uint64_t n = o->hi - o->lo;
        if (now) { vkDestroyBuffer(V.dev, o->buf, NULL); if (o->mem) vkFreeMemory(V.dev, o->mem, NULL); if (o->mem2) vkFreeMemory(V.dev, o->mem2, NULL); }
        else { vk_defer_free_buffer(o->buf, o->mem); if (o->mem2) vk_defer_free_buffer(VK_NULL_HANDLE, o->mem2); }   // (mem2: a sparse bridge's second piece, s29)
        if (o->zero_copy) g_zc_bytes -= n; else g_cp_bytes -= n;
        if (o->s48) { s48_unref(o->s48 - 1); o->s48 = 0; }   // NVN2: its range freed when no chunk holds it
        if (o->s48b) { s48_unref(o->s48b - 1); o->s48b = 0; }   // (a sparse bridge's second piece, 11-16)
        if (o->s48c) { s48_unref(o->s48c - 1); o->s48c = 0; }
        if (o->s48d) { s48_unref(o->s48d - 1); o->s48d = 0; }
        if (o->mem) g_rel_owned += n;   // (memory of its own: freed with it)
        o->buf = VK_NULL_HANDLE; o->mem = VK_NULL_HANDLE; o->mem2 = VK_NULL_HANDLE; o->shadow = NULL; o->zero_copy = 0; o->synced = 0; o->gpu = 0; o->noncoh = 0; o->retry = 0;
#if defined(DM_SNAPRYU)
        if (__atomic_load_n(&o->addr_given, __ATOMIC_RELAXED) == 2) {
            __atomic_store_n(&o->addr_given, 1, __ATOMIC_RELEASE);
            addr_released = 1;
        }
#endif
        got += n; g_rel_bytes += n; g_rel_n++;
    }
    if (got) __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE);
#if defined(DM_SNAPRYU)
    if (addr_released) __atomic_fetch_add(&g_pool_addr_gen, 1, __ATOMIC_RELEASE);
#endif
    return got;
}
// r78: pool chunks made are kept under DM_VK_POOL_BUDGET_MB (default 2048; 0 = no limit): over it, every 32 submissions, chunks unused for 300 submissions are released.
// HWAoI with r77 (11-08) made 256 MB chunks one after another up to the 3.4 GB the driver would import, then a copied one, and died when the next could be neither
// NVN2 (Switch 2 boots): the host's device memory by kind every 30 s, with the driver's heap usage and budget (VK_EXT_memory_budget, where the device reports it).
// HWAoI 11-15 ran out of device memory after 759 s ("FATAL vkAllocateMemory ... failed: -2", Windows event 0xc0000409) with 2358 MB of pools imported and 1305 MB of textures
static void vk_slot_stats(uint64_t o[8]);   // (below, with the submission slots)
static uint64_t g_press_n;   // NVN2 pressure trims (nvn2_pressure)
static int g_scr_squeeze;    // NVN2 pressure: recycles that trim scratch down to its floor (scratch_trim)
static uint64_t pipes_built_now(void);   // (below, after g_vkst's declaration)
uint64_t g_views_freed;   // image views given to vk_defer_free_view (gfx_vk_tex.c counts those it makes)
#if defined(DM_SNAPRYU)
void nvn_eden_pipeline_counts(uint64_t out[2]);   // video_core/nvn/nvn_shader_bridge.cpp
#endif
// Query VK_EXT_memory_budget once via a cached entry point; returns 1 when at least one heap reports a non-zero budget.
int vk_query_heap_budgets(VkPhysicalDeviceMemoryProperties *mp_out, VkPhysicalDeviceMemoryBudgetPropertiesEXT *bg_out) {
    static PFN_vkGetPhysicalDeviceMemoryProperties2 gmp2;
    static int checked;
    if (!checked) {
        gmp2 = p_vkGetInstanceProcAddr ? (PFN_vkGetPhysicalDeviceMemoryProperties2)p_vkGetInstanceProcAddr(V.inst, "vkGetPhysicalDeviceMemoryProperties2") : NULL;
        checked = 1;
    }
    if (!gmp2) return 0;
    memset(bg_out, 0, sizeof *bg_out);
    bg_out->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, bg_out};
    gmp2(V.pd, &mp);
    if (mp_out) *mp_out = mp.memoryProperties;
    for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; i++)
        if (bg_out->heapBudget[i]) return 1;
    return 0;
}
// The heap with the highest usage against its budget: 1 and its usage and budget, 0 when the device reports no budget (VK_EXT_memory_budget absent)
static int vk_heap_worst(uint64_t *use, uint64_t *bud) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp;
    VkPhysicalDeviceMemoryProperties mp;
    if (!vk_query_heap_budgets(&mp, &bp)) return 0;
    int got = 0; *use = *bud = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; i++) {
        if (!bp.heapBudget[i]) continue;
        if (!got || (double)bp.heapUsage[i] / (double)bp.heapBudget[i] > (double)*use / (double)*bud) { *use = bp.heapUsage[i]; *bud = bp.heapBudget[i]; got = 1; }
    }
    return got;
}
typedef struct { int on, hi, lo; } nvn2_pressure_limits;
static nvn2_pressure_limits g_nvn2_limits = {1, 85, 80};
static pthread_once_t g_nvn2_limits_once = PTHREAD_ONCE_INIT;
static void nvn2_limits_init(void) {
    nvn2_pressure_limits *limits = &g_nvn2_limits;
    const char *e = getenv("DM_VK_S2_PRESSURE"); limits->on = !(e && *e == '0');
    e = getenv("DM_VK_S2_PRESSURE_HI"); if (e && atoi(e) > 0 && atoi(e) <= 100) limits->hi = atoi(e);
    e = getenv("DM_VK_S2_PRESSURE_LO"); if (e && atoi(e) > 0 && atoi(e) <= 100) limits->lo = atoi(e);
    if (limits->lo > limits->hi) limits->lo = limits->hi;
}
static const nvn2_pressure_limits *nvn2_limits(void) {
    pthread_once(&g_nvn2_limits_once, nvn2_limits_init);
    return &g_nvn2_limits;
}
#if defined(DM_SNAPRYU)
// Two adjacent, live imports predict just one more block. The pool writer
// owns the opening worker after the load phase. No guest buffer, address or
// binding is created speculatively. A single job can retain at most 32 MiB.
static void oot_lookahead(int current, uint64_t block, uint32_t bits) {
    if (block != (16ull << 20) || !bits || !nvnh_oot_gpu_active() ||
        !g_opening.stopped || !g_opening.bits || g_opening.n_exact ||
        atomic_load(&g_oot_phase) != OOT_IN_GAME) return;
    const uint64_t begin = g_s48[current].lo, lo = g_s48[current].hi;
    if (!begin || begin % block ||
        (lo - begin != block && (lo - begin != 2 * block || !dm_env_bool("SNAPRYU_OOT_PAIRED_STREAM", 1))) ||
        lo > UINT64_MAX - block ||
        oot_span_busy(lo, lo + block)) return;
    int sequential = 0;
    for (int j = 0; j < g_s48_n; ++j) {
        if (g_s48[j].hi == begin && g_s48[j].nb > 0 && g_s48[j].mem &&
            begin - g_s48[j].lo >= block) { sequential = 1; break; }
    }
    if (!sequential) return;
    if (g_opening.running) {
        if (!atomic_load_explicit(&g_opening.ready, memory_order_acquire)) return;
        oot_join_import(1);
    }
    uint64_t use, budget, cut[1];
    const nvn2_pressure_limits *limits = nvn2_limits();
    if (!limits->on || !vk_heap_worst(&use, &budget) || !budget) return;
    const uint64_t ceiling = budget / 100 * (uint64_t)(limits->hi + 4 < 90 ? limits->hi + 4 : 90);
    // R20: the camera streams consecutive host ranges even when the normal
    // trim threshold is already active. Allow the following block if
    // the *post-import* reserve still covers Sharp and pressure recovery.
    const int regular = use < ceiling && ceiling - use >= block + (8ull << 20);
    if (!regular && (limits->hi != 85 || limits->lo != 80 ||
        !vk_oot_sharp_playing() || use >= budget || budget - use < block + (512ull << 20) ||
        use + block >= budget / 100 * 93 ||
        !dm_env_bool("SNAPRYU_OOT_STREAM_RESERVE", 1))) return;
    if (nvnh_range_views((const void *)(uintptr_t)begin, lo - begin + block, cut, 1) ||
        !nvnh_range_readable((const void *)(uintptr_t)lo, block)) return;
    if (!regular) {
        static unsigned under_pressure;
        if (++under_pressure == 1)
            VKLOG("OoT R20: one-block Sharp stream, %.1f MiB remaining after import",
                  (budget - use - block) / 1048576.0);
    }
    g_opening.exact = 0;
    g_opening.lo = lo;
    g_opening.hi = lo + block;
    // One driver allocation for two consecutive 16 MiB ranges. A 32 MiB
    // allocation must fit in the same view and keep all pressure reserves.
    // Launch a single worker. Do not predict across a live or unreadable span.
    if (limits->hi == 85 && limits->lo == 80 && vk_oot_sharp_playing() &&
        dm_env_bool("SNAPRYU_OOT_PAIRED_STREAM", 1) && lo <= UINT64_MAX - 2 * block &&
        use < budget && budget - use >= 2 * block + (512ull << 20) &&
        use + 2 * block < budget / 100 * 92 && !oot_span_busy(lo + block, lo + 2 * block) &&
        !nvnh_range_views((const void *)(uintptr_t)begin, lo - begin + 2 * block, cut, 1) &&
        nvnh_range_readable((const void *)(uintptr_t)(lo + block), block)) {
        g_opening.hi += block;
        static int noted;
        if (!noted) { noted = 1; VKLOG("OoT R21: contiguous 32 MiB Sharp stream"); }
    }
    g_opening.bits = bits;
    atomic_store_explicit(&g_opening.ready, 0, memory_order_relaxed);
    if (!pthread_create(&g_opening.thread, NULL, oot_import, NULL))
        g_opening.running = 1;
}
#endif
uint64_t vk_nvn2_memory_need(uint64_t extra) {
    uint64_t use, budget;
    if (!dm_sdk_ounce()) return 0;
    const nvn2_pressure_limits *limits = nvn2_limits();
    if (!limits->on || !vk_heap_worst(&use, &budget) || !budget) return 0;
    // Includes both allocators because this is the driver's heap usage. Keep room
    // for command recording and the 4 MiB preservation buffer before allocating.
    uint64_t reserve = extra > UINT64_MAX - (8ull << 20) ? UINT64_MAX : extra + (8ull << 20);
    uint64_t projected = use > UINT64_MAX - reserve ? UINT64_MAX : use + reserve;
    return projected >= budget / 100 * (uint64_t)limits->hi ? projected - budget / 100 * (uint64_t)limits->lo : 0;
}
#if defined(DM_SNAPRYU)
// Normal pressure can hand expensive snapshots to the existing F4C worker.
// Never defer failure recovery, custom budgets or an exhausted host/heap.
int vk_oot_can_defer_archive(void) {
    if (!vk_oot_sharp_playing()) return 0;
    const nvn2_pressure_limits *limits = nvn2_limits();
    if (!limits->on || limits->hi != 85 || limits->lo != 80 ||
        !dm_env_bool("SNAPRYU_OOT_ASYNC_ARCHIVE", 1)) return 0;
    uint64_t use, budget, host[4];
    extern int nvnh_memory_pressure_sample(uint64_t out[4]);
    return vk_heap_worst(&use, &budget) && budget && use < budget / 100 * 93 &&
        budget - use >= (512ull << 20) && nvnh_memory_pressure_sample(host) &&
        host[1] >= (192ull << 20) && host[2] >= (192ull << 20);
}
#endif
// the driver's heap usage and budget (VK_EXT_memory_budget) as text, "" when the device does not report them
// Returns 1 when a heap's usage is at 90% of its budget or more, 0 when none is, -1 when the device reports no budget (VK_EXT_memory_budget absent)
static int vk_heap_text(char *heaps, int cap) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp;
    VkPhysicalDeviceMemoryProperties mp;
    int o = 0, full = -1; heaps[0] = 0;
    if (vk_query_heap_budgets(&mp, &bp)) {
        for (uint32_t i = 0; i < mp.memoryHeapCount && i < 4 && o < cap - 48; i++) {
            o += snprintf(heaps + o, (size_t)(cap - o), " heap%u %.0f/%.0f MB", i, bp.heapUsage[i] / 1048576.0, bp.heapBudget[i] / 1048576.0);
            if (bp.heapBudget[i]) { if (full < 0) full = 0; if (bp.heapUsage[i] * 10 >= bp.heapBudget[i] * 9) full = 1; }
        }
    }
    return full;
}
static void nvn2_mem_report(void) {
    if (!dm_mem_diag_on()) return;
    static uint64_t last; uint64_t now = now_ns(); if (!last) last = now;
    if (now - last < 30000000000ull) return;
    last = now;
    uint64_t t[5]; vk_tex_mem_stats(t);
    static uint32_t gen0; static uint64_t rb0; uint32_t gen = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE); uint64_t rb = g_gmem_rebuilds;   // since the last line
    char heaps[256]; vk_heap_text(heaps, (int)sizeof heaps);
    VKLOG("NVN2 memory: pools zero-copy %.0f MB, copied %.0f MB (%d chunks); images %llu, %.0f MB (evicted over their memory %llu, for memory %llu); NVN2 sparse layers %.0f MB; pool table changes %u, raw global memory tables built %llu (since the last line); driver heaps (usage/budget):%s",
        g_zc_bytes / 1048576.0, g_cp_bytes / 1048576.0, g_npool, (unsigned long long)t[0], t[1] / 1048576.0, (unsigned long long)t[2], (unsigned long long)t[3], t[4] / 1048576.0,
        gen - gen0, (unsigned long long)(rb - rb0), heaps[0] ? heaps : " (not reported)");
    gen0 = gen; rb0 = rb;
    uint64_t ss[8]; vk_slot_stats(ss);
    extern uint64_t g_views_made, g_c1_bufs;
    uint64_t ep[2] = {0, 0};
#if defined(DM_SNAPRYU)
    nvn_eden_pipeline_counts(ep);
#endif
    extern uint64_t g_c1_arena_bytes, g_s24_skips, g_s24_upskips;
    void vk_tex_cpu_stats(uint64_t out[8]); uint64_t vk_replay_ns(void);
    uint64_t cs[8]; vk_tex_cpu_stats(cs); const uint64_t rp = vk_replay_ns(); static uint64_t cs0[8], rp0;   // NVN2 CPU split, ms since the last line
    void vk_tex_tiles_stats(uint64_t out[6]); uint64_t ts[6]; vk_tex_tiles_stats(ts); static uint64_t ts0[6];
    extern uint64_t g_nvnh_vq, g_nvnh_hm; static uint64_t vq0, hm0; const uint64_t vq = g_nvnh_vq, hm = g_nvnh_hm;   // bak84: hm, answers from the host's map
#if defined(DM_SNAPRYU)
    void vk_tex_s24_range_stats(uint64_t out[4]); uint64_t rs[4]; vk_tex_s24_range_stats(rs);
#else
    uint64_t rs[4] = {0, 0, 0, 0};
#endif
    static uint64_t rs0[4];   // bak82: readable answers kept by range, asked again, ring overflows; the uploads' guard time (part of the readable queries', not of the s24 checks')
    const double s24ms = (double)(cs[2] - cs0[2]) / 1e6, rdms = (double)(cs[4] - cs0[4]) / 1e6, uprd = (double)(rs[3] - rs0[3]) / 1e6;
    VKLOG("NVN2 CPU (ms in the last 30 s): replay %.0f, packaged uploads %.0f (page-table copies %.0f), s24 checks %.0f (readable queries %.0f, %.0f of it for uploads: %llu queries, answered from the host map %llu, VirtualQuery %llu, %llu answers cached; "
          "readable kept by range %llu, re-queried %llu, ring overflow %llu; hashing and the rest %.0f), sparse layers %.0f, sparse tiles %.0f",
        (rp - rp0) / 1e6, (cs[0] - cs0[0]) / 1e6, (cs[1] - cs0[1]) / 1e6, s24ms, rdms, uprd, (unsigned long long)(cs[5] - cs0[5]), (unsigned long long)(hm - hm0),
        (unsigned long long)(vq - vq0), (unsigned long long)(cs[6] - cs0[6]), (unsigned long long)(rs[0] - rs0[0]), (unsigned long long)(rs[1] - rs0[1]), (unsigned long long)(rs[2] - rs0[2]),
        s24ms - (rdms - uprd), (cs[3] - cs0[3]) / 1e6, (ts[5] - ts0[5]) / 1e6);
    vq0 = vq; hm0 = hm; memcpy(rs0, rs, sizeof rs);
    {   // bak89: copied pools (synced bytes, GPU-written pages reverted by a sync) and where indirect arguments / render conditions live
        static int pl; int np = 0; uint64_t tot = 0;
        pool_rdlock();
        for (int i = 0; i < g_npool; i++) { vkpool_t *p = &g_pool[i]; if (!p->shadow) continue; tot += p->dg_sync;
            if ((p->dg_sync || p->dg_rev) && np++ < 8) VKLOG("NVN2 copied pool %#llx +%#llx (NVN flags %#x, %s): synced %.1f MB, GPU-written pages reverted by a sync %.1f KB (last 30 s, reverts sampled every 8th submission)",
                (unsigned long long)p->lo, (unsigned long long)(p->hi - p->lo), p->flags, p->span ? "tracked: dirty blocks" : (pool_sync_mode() & 1) ? "untracked: exact block comparison" : "untracked: whole at every sync", p->dg_sync / 1048576.0, p->dg_rev / 1024.0);
            p->dg_sync = p->dg_rev = 0; }
        pool_unlock();
        void vk_pool_kind_stats(uint64_t out[3][5]); extern uint64_t g_pd_rev_total; uint64_t pk[3][5]; vk_pool_kind_stats(pk);
        VKLOG("NVN2 pool kinds so far: indirect args (no pool/zero-copy/s48/copied/bridge) %llu/%llu/%llu/%llu/%llu, render conditions %llu/%llu/%llu/%llu/%llu; GPU-written bytes reverted by syncs so far %.1f KB; copied pools synced %.0f MB in 30 s",
              (unsigned long long)pk[0][0], (unsigned long long)pk[0][1], (unsigned long long)pk[0][2], (unsigned long long)pk[0][3], (unsigned long long)pk[0][4],
              (unsigned long long)pk[1][0], (unsigned long long)pk[1][1], (unsigned long long)pk[1][2], (unsigned long long)pk[1][3], (unsigned long long)pk[1][4], g_pd_rev_total / 1024.0, tot / 1048576.0);
        (void)pl; }
    {   // bak86: first-invocation stores the host made; images kept as the only copy of GPU-written pools' CPU content, storages zero-filled again
        extern uint64_t g_fs_pre, g_fs_miss; void vk_tex_unc_stats(uint64_t out[2]); uint64_t us[2]; vk_tex_unc_stats(us); static uint64_t fs0, fm0, us0[2];
        VKLOG("NVN2 (last 30 s): first_store host pre-stores %llu (no buffer %llu); evictions: kept (GPU-only content) %llu, zero-filled again %llu",
              (unsigned long long)(g_fs_pre - fs0), (unsigned long long)(g_fs_miss - fm0), (unsigned long long)(us[0] - us0[0]), (unsigned long long)(us[1] - us0[1]));
        fs0 = g_fs_pre; fm0 = g_fs_miss; memcpy(us0, us, sizeof us); }
    VKLOG("NVN2 sparse tiles: %llu images, %llu tiles bound, %.0f MiB bound (tails included); uploads %.1f MB in the last 30 s (%.0f MB in all)", (unsigned long long)ts[0],
        (unsigned long long)ts[1], ts[2] / 1048576.0, (ts[3] - ts0[3]) / 1048576.0, ts[3] / 1048576.0);
    memcpy(cs0, cs, sizeof cs); rp0 = rp; memcpy(ts0, ts, sizeof ts);
    int s48live = 0; for (int k = 0; k < g_s48_n; k++) if (g_s48[k].mem) s48live++;
    VKLOG("NVN2 memory (host objects): scratch blocks %llu, %.0f MB (one submission's use: high-water %.1f MB); main command buffers %llu (most in a slot %llu), upload %llu (most %llu); "
          "descriptor pools %llu; image views made %llu, freed %llu; c1 buffers %llu (blocks %.0f MB); pipelines: Eden graphics %llu, compute %llu, host-made %llu; "
          "s48 ranges %d, %.0f MB imported (freed %llu, %.0f MB; imported again %llu); pressure trims %llu; s24 storage not readable: checks %llu, uploads %llu skipped",
        (unsigned long long)ss[0], ss[1] / 1048576.0, ss[2] / 1048576.0, (unsigned long long)ss[3], (unsigned long long)ss[4], (unsigned long long)ss[5], (unsigned long long)ss[6],
        (unsigned long long)ss[7], (unsigned long long)g_views_made, (unsigned long long)g_views_freed, (unsigned long long)g_c1_bufs, g_c1_arena_bytes / 1048576.0,
        (unsigned long long)ep[0], (unsigned long long)ep[1], (unsigned long long)pipes_built_now(),
        s48live, g_s48_bytes / 1048576.0, (unsigned long long)g_s48_freed_n, g_s48_freed / 1048576.0, (unsigned long long)g_s48_reimp, (unsigned long long)g_press_n,
        (unsigned long long)g_s24_skips, (unsigned long long)g_s24_upskips);
}
// NVN2 (Switch 2 boots): the driver's heaps are kept under their budget before a refusal happens. HWAoI 11-16 06:44: heap0 at 6982 of its 6972 MB budget, a submission
// refused at its end (vkEndCommandBuffer -1), and 1.5 s later an access violation in the driver (also after the 11-15 refusal); the 33-minute run before it held at
// 93-97% with no refusal. At most every 250 ms: a heap at DM_VK_S2_PRESSURE_HI percent of its budget or more (default 85) starts trimming, which goes on at each check
// until every heap is at DM_VK_S2_PRESSURE_LO or less (default 80). Each check takes, in order, until the excess over LO is covered:
// (a) imported pool chunks unused for 60 submissions, then every s48 range no buffer holds,
// (b) up to 512 MiB of completed idle image allocations with recoverable contents, (c) scratch down to its 32 MiB floor
// in the next recycles of every slot (scratch_trim). c1 blocks hold live constants and uploads use scratch: nothing else is let go. The driver's usage reflects the
// deferred frees a submission or more later; a check that leaves usage over LO is followed by the next. DM_VK_S2_PRESSURE=0 off
static int nslot_on(void);
int g_nvn2_heap_pct;   // bak91: the worst heap's use in % of its budget at the last pressure check (0 until measured)
static void nvn2_pressure(void) {
    const nvn2_pressure_limits *limits = nvn2_limits();
    const int on = limits->on, hi = limits->hi, lo = limits->lo;
    static uint64_t last, interval = 250000000ull; static int trimming; uint64_t now = now_ns();
    if (!on || now - last < interval) return;
    last = now;
    uint64_t use, bud; if (!vk_heap_worst(&use, &bud) || !bud) return;
    g_nvn2_heap_pct = (int)(use * 100 / bud);
    { static uint64_t heap_t; if (dm_mem_diag_on() && use * 100 >= bud * 85ull && now - heap_t >= 5000000000ull) { heap_t = now;   // NVN2 (11-16): the climb, every 5 s at 85% or more
        VKLOG("NVN2 heap: %.0f of %.0f MB (%.0f%%; trims from %d%% to %d%%, %s)", use / 1048576.0, bud / 1048576.0, 100.0 * (double)use / (double)bud, hi, lo, trimming ? "trimming" : "not trimming"); } }
    if (use * 100 <= bud * (uint64_t)lo) { trimming = 0; interval = 250000000ull; return; }
    if (!trimming && use * 100 < bud * (uint64_t)hi) { interval = 250000000ull; return; }
    trimming = 1;
    const uint64_t want = use - bud * (uint64_t)lo / 100;
    pool_wrlock();
    const uint64_t w0 = g_rel_owned;
    g_rel_zc_only = 1; uint64_t a = pool_release(want, 60, 0); g_rel_zc_only = 0;
    const uint64_t s48n0 = g_s48_freed_n;
    const uint64_t own = g_rel_owned - w0, s48f = s48_free_idle(S48_MAXR);   // NVN2 (11-16): every range no buffer holds (was 2 a check)
    const uint64_t s48n = g_s48_freed_n - s48n0;
    { static uint64_t dump_t; if (dm_mem_diag_on() && (!dump_t || now - dump_t >= 30000000000ull)) { dump_t = now; s48_dump(); } }
    pool_unlock();
    uint64_t freed = s48f + own, b = 0;   // (a chunk bound into a range frees nothing itself: its range when no buffer holds it; a chunk imported alone, its own memory)
    // Protect the recent working set; the shorter critical window still requires
    // completed GPU work and recoverable contents. The return value is physical memory freed.
    const uint64_t img_idle = use * 100 >= bud * 95ull ? 2 : 8;   // completed images only; GPU contents now have lossless backing
    if (freed < want) { uint64_t w = want - freed; b = vk_tex_evict_mem(w < (512ull << 20) ? w : (512ull << 20), img_idle); }
    const int squeeze = (freed + b < want) && (use * 100 >= bud * 90ull || interval == 250000000ull);
    if (squeeze) g_scr_squeeze = 2 * nslot_on();   // (two recycles of each of the slots in use)
    // Adaptive backoff: avoid 4 Hz pool_wrlock + scratch squeeze churn in the safe 80-89%
    // plateau when little memory is reclaimable, while keeping >=90% trims responsive so
    // Windows does not hit the PR138 low-memory paging cliff.
    if (freed + b >= (16ull << 20) || use * 100 >= bud * 93ull) {
        interval = 250000000ull;
    } else if (use * 100 >= bud * 90ull) {
        interval = 500000000ull;
    } else {
        interval = interval < 2000000000ull ? interval * 2 : 4000000000ull;
    }
    g_press_n++;
    // NVN2 diagnostic (11-16): what the images take, at the first trim and every 30 s while trimming goes on (Eden's own allocations are not reachable from here: its VMA
    // stats file, vma_stats.json, is written by Eden, not counted in this line)
    { static uint64_t attr_t; if (dm_mem_diag_on() && (!attr_t || now - attr_t >= 30000000000ull)) { attr_t = now; vk_tex_mem_attrib(); } }
    static int nl; static uint64_t lastlog;
    if (nl < 16 || now - lastlog > 30000000000ull) { nl++; lastlog = now;
        VKLOG("[RED] NVN2 memory pressure: heap at %.0f of %.0f MB (%.0f%%, trims from %d%% to %d%%): imported chunks %.1f MB released, %.1f MB of memory freed (s48 ranges %.1f MB in %llu ranges, "
            "chunks alone %.1f MB), idle images %.1f MB reclaimed (idle %llu presents or more)%s (trim %llu)",
            use / 1048576.0, bud / 1048576.0, 100.0 * (double)use / (double)bud, hi, lo, a / 1048576.0, (s48f + own) / 1048576.0, s48f / 1048576.0, (unsigned long long)s48n, own / 1048576.0,
            b / 1048576.0, (unsigned long long)img_idle, g_scr_squeeze ? ", scratch to its floor" : "", (unsigned long long)g_press_n); }
}
// NVN2 (11-16, MKW: vkBeginCommandBuffer and the scratch block's vkAllocateMemory refused with -2 between two pressure checks, and the host ended at its VKCHK): a host
// allocation or command buffer begin refused for memory (-1 / -2) on a Switch 2 boot first trims at once, in the critical mode: recoverable images by the 2-present
// age (up to 512 MB), every s48 range no buffer holds, imported chunks unused for 60 submissions, scratch to its floor; then the call is made once more. The pool parts
// run only when this thread holds no pool lock (g_pl_depth 0) or holds it for writing: under a read lock pool_wrlock would return without write access
static uint64_t nvn2_emergency(const char *site, VkResult rc) {
    if (!dm_sdk_ounce()) return 0;
    const uint64_t img = vk_tex_evict_oom(512ull << 20);
    uint64_t a = 0, own = 0, s48f = 0, s48n = 0; int pooled = 0;
    if (g_pl_depth == 0 || g_pl_mode == 2) {
        pool_wrlock();
        const uint64_t w0 = g_rel_owned, n0 = g_s48_freed_n;
        g_rel_zc_only = 1; a = pool_release(1ull << 30, 60, 0); g_rel_zc_only = 0;
        own = g_rel_owned - w0; s48f = s48_free_idle(S48_MAXR); s48n = g_s48_freed_n - n0;
        pool_unlock(); pooled = 1;
    }
    g_scr_squeeze = 2 * nslot_on();
    VKLOG("[RED] NVN2 memory: %s refused (%d): critical trim at once: image memory %.1f MB reclaimed (2 presents), s48 ranges %.1f MB in %llu ranges, imported chunks %.1f MB released "
          "(%.1f MB of their own memory)%s, scratch to its floor; trying once more", site, (int)rc, img / 1048576.0, s48f / 1048576.0, (unsigned long long)s48n, a / 1048576.0,
          own / 1048576.0, pooled ? "" : " (pool parts skipped: a pool read lock held here)");
    return img + s48f + own;
}
static int nvn2_mem_err(VkResult r) { return (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) && dm_sdk_ounce(); }
// vkBeginCommandBuffer with one retry. A begin that failed leaves the command buffer in no defined recording state, so it is reset first: the slots' pools are made with
// VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT (slots_init), which makes vkResetCommandBuffer valid, and the buffer is not pending (it was being begun)
static VkResult nvn2_begin(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi, const char *site) {
    VkResult r = vkBeginCommandBuffer(cb, bi);
    if (!nvn2_mem_err(r)) return r;
    nvn2_emergency(site, r);
    vkResetCommandBuffer(cb, 0);
    r = vkBeginCommandBuffer(cb, bi);
    VKLOG("%sNVN2 memory: %s after the critical trim: %d", r ? "[RED] " : "", site, (int)r);
    return r;
}
static VkResult nvn2_alloc(const VkMemoryAllocateInfo *ai, VkDeviceMemory *m, const char *site) {
    VkResult r = vkAllocateMemory(V.dev, ai, NULL, m);
    if (!nvn2_mem_err(r)) return r;
    nvn2_emergency(site, r);
    r = vkAllocateMemory(V.dev, ai, NULL, m);
    VKLOG("%sNVN2 memory: %s after the critical trim: %d", r ? "[RED] " : "", site, (int)r);
    return r;
}
static void pool_budget(void) {
    static uint64_t cap = 1; if (cap == 1) { const char *e = getenv("DM_VK_POOL_BUDGET_MB"); cap = (uint64_t)(e && *e ? atoll(e) : 2048) << 20; }
    if (dm_sdk_ounce()) { nvn2_mem_report(); nvn2_pressure(); }
    // NVN2 (Switch 2 boots only): imported bytes alone count, since copies are not released here (below) and would otherwise keep every idle imported chunk released
    const int zo = dm_sdk_ounce();
    if (!cap || (g_nsubs & 31) || (zo ? g_zc_bytes : g_zc_bytes + g_cp_bytes) <= cap) return;   // (read without the lock: a hint)
    pool_wrlock();
    // NVN2 (Switch 2 boots only): copied chunks are not released here. pools_copy_back writes back the GPU's writes only in the ranges a submission records
    // (s->gw); render targets and other GPU-written texture storage in a copied chunk exist only in the copy, and a released copy is made again from the CPU's
    // pages (HWAoI 11-15 run 2: a 2 GB copy released and re-copied 29 times, each a 0.6-1.8 s stall). Imported chunks are the game's own pages: released as before
    g_rel_zc_only = zo;
    uint64_t t = zo ? g_zc_bytes : g_zc_bytes + g_cp_bytes, got = t > cap ? pool_release(t - cap + (cap >> 3), 300, 0) : 0;
    g_rel_zc_only = 0;
    pool_unlock();
    if (got) { static int n; if (n++ < 32) VKLOG("r78: pool chunks over the budget (%.0f MB made, budget %.0f MB): %.1f MB unused for 300 submissions released (%llu chunks so far, made again at their next use)",
        t / 1048576.0, cap / 1048576.0, got / 1048576.0, (unsigned long long)g_rel_n); }
}
// s28: a copied pool of at most DM_VK_S28_UNTRACKED_MB (default 4; 0 = all tracked, as before) is never write-protected: copied whole at each sync instead.
// Protecting a copied pool's pages to copy only what the CPU wrote cost Xenoblade 3 run 32 (11-12) a storm of write faults from its first copied bridge (2.4k
// a second and rising), then a freeze 25 s later with a guest thread faulting on one store over and over. A bridge is about 2 MB: a copy is well under a ms
static int pool_tracked(const vkpool_t *p) {
#if defined(DM_SNAPRYU)
    static int64_t lim = -1; if (lim < 0) { const char *e = getenv("DM_VK_S28_UNTRACKED_MB"); int64_t mb = e && *e ? atoll(e) : 4; lim = mb > 0 ? mb << 20 : 0; }
    if (p->hi - p->lo <= (uint64_t)lim) { static int said; if (!said) { said = 1; VKLOG("s28: copied pools of up to %lld MB are not write-protected, %s at each sync (first: %p +%#llx; DM_VK_S28_UNTRACKED_MB=0 off)",
        (long long)(lim >> 20), (pool_sync_mode() & 1) ? "compared exactly by block" : "copied whole", (void *)(uintptr_t)p->lo, (unsigned long long)(p->hi - p->lo)); } return 0; }
#endif
    (void)p; return 1;
}
static void s47_big(const char *what, uint64_t a, uint64_t l, uint64_t ns);
#if defined(DM_SNAPRYU)
static void pool_trace_sample(nvnt_sample *s) {
    extern uint64_t nvnh_memory_diagnostic_sample(uint64_t out[6]);
    uint64_t os[6]={0};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp;
    VkPhysicalDeviceMemoryProperties mp;
    if (vk_query_heap_budgets(&mp, &bp)) {
        uint32_t h=UINT32_MAX;
        if(s->memory_type<mp.memoryTypeCount)h=mp.memoryTypes[s->memory_type].heapIndex;
        if(h>=mp.memoryHeapCount) {
            h=UINT32_MAX;
            for(uint32_t i=0;i<mp.memoryHeapCount && i<VK_MAX_MEMORY_HEAPS;i++)
                if(bp.heapBudget[i] && (h==UINT32_MAX || (double)bp.heapUsage[i]/bp.heapBudget[i]>(double)bp.heapUsage[h]/bp.heapBudget[h]))h=i;
        }
        if(h<VK_MAX_MEMORY_HEAPS && bp.heapBudget[h]){s->heap=h;s->usage=bp.heapUsage[h];s->budget=bp.heapBudget[h];s->valid|=1;}
    }
    s->valid|=nvnh_memory_diagnostic_sample(os);
    s->physical_total=os[0];s->physical_available=os[1];s->process_commit_available=os[2];
    s->system_commit=os[3];s->system_commit_limit=os[4];s->process_private=os[5];
}
static void pool_trace_log(const char *line) { VKLOG("%s",line); }
#endif
// Publish no buffer until allocation, binding and mapping all succeed. In
// particular, completion readers must not see a provisional buffer during recovery.
static VkResult pool_shadow_allocate(uint64_t size, VkBuffer *buffer,
                                     VkDeviceMemory *memory, void **mapping,
                                     uint32_t *memory_type, VkDeviceSize *allocation_size) {
    VkBuffer b=VK_NULL_HANDLE; VkDeviceMemory m=VK_NULL_HANDLE; void *map=NULL;
    VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,NULL,0,size,POOL_USAGE,VK_SHARING_MODE_EXCLUSIVE};
    VkResult r=vkCreateBuffer(V.dev,&bi,NULL,&b);
    if (r!=VK_SUCCESS) return r;
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev,b,&req);
    *allocation_size=req.size;
    // Preserve the existing cached/coherent memory-type policy.
    static int shadow_uncached = -1; if (shadow_uncached < 0) shadow_uncached = dm_env_bool("DM_VK_SHADOW_UNCACHED", 0);
    uint32_t type=shadow_uncached?UINT32_MAX:vk_mem_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,0);
    if (type==UINT32_MAX) type=vk_mem_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0);
    if (type>=V.mem.memoryTypeCount || !(req.memoryTypeBits & (1u<<type))) {
#if defined(DM_SNAPRYU)
        nvnt_event("local_type_reject",__func__,VK_ERROR_FEATURE_NOT_PRESENT,0,(uint64_t)b,req.size,type);
#endif
        vkDestroyBuffer(V.dev,b,NULL); return VK_ERROR_FEATURE_NOT_PRESENT;
    }
#if defined(DM_SNAPRYU)
    nvnt_event("required_memory_type",__func__,0,0,(uint64_t)b,req.size,type);
    nvnt_snapshot("selected_required_heap",pool_trace_sample);
#endif
    VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,V.has_bda?&g_pool_af:NULL,req.size,type};
    r=vkAllocateMemory(V.dev,&ai,NULL,&m);
    const int allocated=r==VK_SUCCESS;
    if (r==VK_SUCCESS) r=vkBindBufferMemory(V.dev,b,m,0);
    if (r==VK_SUCCESS) r=vkMapMemory(V.dev,m,0,VK_WHOLE_SIZE,0,&map);
    if (r!=VK_SUCCESS) {
        vkDestroyBuffer(V.dev,b,NULL);
        if (allocated) vkFreeMemory(V.dev,m,NULL);
        return r;
    }
    *buffer=b; *memory=m; *mapping=map; *memory_type=type; return VK_SUCCESS;
}
#if defined(DM_SNAPRYU)
static void reclaim_completed_slots(void);
#endif
static uint64_t pool_allocation_recover(uint64_t want) {
    // Every caller owns a write hold, possibly nested. Keep that exact depth,
    // registry indices (including a not-yet-published bridge), and replay cursor.
    if (!g_pl_depth || g_pl_mode!=2 || !nvnr_suspend(&g_pool_writers))
        die("[vk] pool allocation recovery requires exclusive registry ownership");
    const int depth=g_pl_depth;
    nvnr_submission saved; vk_sub_suspend(&saved);
    g_pl_depth=1; pool_unlock();
#if defined(DM_SNAPRYU)
    reclaim_completed_slots();
#endif
    const uint64_t freed=vk_tex_recover_pool(want);
    pool_wrlock(); g_pl_depth=depth;
    vk_sub_resume(&saved);
    if (!nvnr_resume(&g_pool_writers)) die("[vk] pool allocation recovery lost registry ownership");
    return freed;
}
static uint32_t pool_shadow_required(vkpool_t *p, uint64_t size) {
    uint32_t ty=UINT32_MAX; VkDeviceSize allocation_size=size;
    void *mapping=NULL;
    p->buf=VK_NULL_HANDLE; p->mem=VK_NULL_HANDLE; p->shadow=NULL;
#if defined(DM_SNAPRYU)
    nvnt_attempt(1);nvnt_snapshot("required_attempt_1",pool_trace_sample);
#endif
    VkResult result=pool_shadow_allocate(size,&p->buf,&p->mem,&mapping,&ty,&allocation_size);
    if (nvn2_mem_err(result)) {
#if defined(DM_SNAPRYU)
        nvnt_snapshot("before_recovery",pool_trace_sample);
        nvnt_event("recovery_begin",__func__,result,0,0,allocation_size,ty);
#endif
        const uint64_t freed=pool_allocation_recover(allocation_size);
#if defined(DM_SNAPRYU)
        nvnt_event("recovery_return",__func__,0,0,0,freed,UINT32_MAX);
        nvnt_attempt(2);nvnt_snapshot("required_attempt_2",pool_trace_sample);
#endif
        result=pool_shadow_allocate(size,&p->buf,&p->mem,&mapping,&ty,&allocation_size);
        VKLOG("NVN2 F4E pool allocation retry: bytes=%llu reclaimed=%llu result=%d; same command, registry retained",
            (unsigned long long)allocation_size,(unsigned long long)freed,result);
    }
    if (result!=VK_SUCCESS) {
#if defined(DM_SNAPRYU)
        nvnt_snapshot("terminal_failure",pool_trace_sample);
        nvnt_failure(result,pool_trace_log);
#endif
        die("[vk] required pool buffer unavailable: address=%p bytes=%llu result=%d; command not continued",(void *)(uintptr_t)p->lo,(unsigned long long)size,result);
    }
    p->shadow=mapping;
    VkMemoryPropertyFlags tf=V.mem.memoryTypes[ty].propertyFlags;
    p->noncoh=!(tf&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    return ty;
}
static void pool_make_0(vkpool_t *p, int late);
static void pool_make(vkpool_t *p, int late) {   // s47: timed
#if defined(DM_SNAPRYU)
    uint64_t trace=nvnt_begin(p->lo,p->hi-p->lo);
#endif
    uint64_t t = s47_on() ? now_ns() : 0, a = p->lo, l = p->hi - p->lo; pool_make_0(p, late);
#if defined(DM_SNAPRYU)
    nvnt_end(trace);
#endif
    if (t) { uint64_t d = now_ns() - t; s47_add(S47_MAKE, d); s47_big(!p->buf ? "pool_make (no buffer)" : p->zero_copy ? "pool_make (zero-copy)" : "pool_make (copied)", a, l, d); } }
static void pool_make_0(vkpool_t *p, int late) {   // the chunk's buffer: imported, else a GPU copy; under the write lock
    const void *mem = (const void *)(uintptr_t)p->lo; uint64_t size = p->hi - p->lo; p->serial = ++g_pool_ser; p->retry = 0; p->s48 = 0; p->s48b = 0; p->s48c = 0; p->s48d = 0;   // (s48_bind sets it)
    uint64_t t47i = s47_on() ? now_ns() : 0;   // s47
    static int no_zc = -1; if (no_zc < 0) no_zc = dm_env_bool("DM_VK_NO_ZEROCOPY", 0);
    int zc = ((uintptr_t)mem & 0xfff) || (size & 0xfff) ? -3 : g_bridging || p->bridge ? bridge_zero_copy(p, (uint8_t *)mem, size) : no_zc ? -4 : zc_over(p->end - p->base) ? -5 : pool_zero_copy(p, (uint8_t *)mem, size);
    if (t47i) s47_add(S47_IMPORT, now_ns() - t47i);   // s47
    if (zc == -2) { static int unprot = -1; if (unprot < 0) unprot = dm_env_bool("DM_VK_POOL_UNPROTECT", 1); if (unprot) {   // r139 (OoT 11-11): Turnip's WDDM import refuses a range with read-only pages
        // (0xc000000d; r115 saw the first 13 pages of a refused chunk read-only: the dirty-page tracking's write protection). Make them writable the way a host write does
        // (dm_guest_write_prepare: unprotected and stamped dirty) and import again; the copied fallback refreshes the copy from CPU memory and loses what the GPU wrote there
        void dm_guest_write_prepare(void *addr, size_t len); dm_guest_write_prepare((void *)(uintptr_t)mem, size);
        zc = pool_zero_copy(p, (uint8_t *)mem, size);
        static int n139; if (n139++ < 16) VKLOG("r139: memory pool chunk %p +%#llx refused, its write-protected pages made writable and the import tried again: %s (DM_VK_POOL_UNPROTECT=0 off)", mem, (unsigned long long)size, zc ? "refused still" : "imported"); } }
    if (zc == -2) {   // r78: the driver refused it. Chunks unused for idle_subs submissions are in no submission in flight (NSLOT) nor in this one (every use this submission
        // stamps them: the descriptor set caches last one submission), so they are destroyed at once and the import tried again; copied only if it is refused still.
        // Not at once while raw global memory's pool table was bound lately (it reaches chunks with no lookup): deferred, and this chunk copied meanwhile
        const uint64_t idle_subs = (uint64_t)nslot_on() + 4 > 16 ? (uint64_t)nslot_on() + 4 : 16;
        int now = g_gmem_sub + idle_subs < g_nsubs; uint64_t r = pool_release(size > (64ull << 20) ? 2 * size : 128ull << 20, idle_subs, now);
        if (r && now) zc = pool_zero_copy(p, (uint8_t *)mem, size);
        static int n; if (n++ < 16) VKLOG("r78: memory pool chunk %p +%#llx not imported (made: zero-copy %.0f MB, copied %.0f MB): %.1f MB of unused chunks released %s%s", mem, (unsigned long long)size,
            g_zc_bytes / 1048576.0, g_cp_bytes / 1048576.0, r / 1048576.0, now ? "at once, imported again: " : "after this submission (raw global memory in use)", now ? (zc ? "refused still, copied" : "done") : ""); }
    if (zc && pool_is_sub(p)) {   // s11: a per-view chunk refused too is not copied a second time: it stays without a buffer, and the copy serves its ranges
        p->retry = ~0ull; static int nl; if (nl++ < 8) VKLOG("[RED] s11: per-view memory pool chunk %p +%#llx refused too (%d): its ranges stay with the copy", mem, (unsigned long long)size, zc);
        return; }
#if defined(DM_SNAPRYU)
    if (zc == -2) { static int nd; if (nd++ < 4) { char rg[1400]; nvnh_range_regions(mem, size, rg, sizeof rg);   // s10: why the driver refused it (views, protection)
        VKLOG("s10: refused memory pool chunk %p +%#llx, region by region: %s", mem, (unsigned long long)size, rg); } }
#endif
    if (zc) {
        static int said; if (!said++) VKLOG("[RED] memory pool %p +%#llx could not be zero-copy (%d): a GPU copy is refreshed before each submission (slow)", mem, (unsigned long long)size, zc);
        uint32_t ty=pool_shadow_required(p,size);
        VkMemoryPropertyFlags tf=V.mem.memoryTypes[ty].propertyFlags;
        { static int said_ty; if (!said_ty++) VKLOG("copied pools: memory type %u (%s%s%s)", ty, tf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? "cached" : "uncached",
            tf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ? ", coherent" : ", not coherent: flushed and invalidated by range", tf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? ", device-local" : ""); }
        pool_gpu_addr(p);
        if (!g_snaps && (g_snaps = calloc(SNAP_N, sizeof *g_snaps))) nvn_dirty_set_snap_hook(snap_hook);   // (snap_merge)
        if (late) {   // made during a submission's recording, after its sync (mtl_sub_begin): copied whole now, as the sync's first copy of a pool is
            uint64_t t47c = s47_on() ? now_ns() : 0;   // s47
            uint8_t *lo = (uint8_t *)(uintptr_t)p->lo; uint64_t st = nvn_dirty_now();
            if (!p->span && pool_tracked(p)) p->span = nvn_dirty_span(lo, size);   // (s28)
            if (p->span) nvn_dirty_protect(lo, size);
            memcpy(p->shadow, lo, size); shadow_range(p, 0, size, 0); g_sync_bytes += size; g_sync_full++; p->synced = 1; p->stamp0 = p->stamp = st; p->sync_epoch = g_pool_sync_epoch; g_shadow_pools = 1; if (t47c) s47_add(S47_COPY, now_ns() - t47c); }
    }
    if (zc) g_cp_bytes += size; else g_zc_bytes += size;
    static int nlog; static uint64_t mark = 256ull << 20; int big = g_zc_bytes + g_cp_bytes >= mark; if (big) mark += 256ull << 20;
    if (nlog++ < 32 || big) VKLOG("memory pool %p +%#llx: %s%s (zero-copy %.1f MB, copied %.1f MB, of %.1f MB in pools)", mem, (unsigned long long)size, zc ? "copied" : "zero-copy",
        late ? " at its first GPU use (r77)" : "", g_zc_bytes / 1048576.0, g_cp_bytes / 1048576.0, g_reg_bytes / 1048576.0);
#if defined(DM_SNAPRYU)
    // s11: refused because it spans SnapRYU's mapped views (its kernel's page heap hands out at most 1 GB physically contiguous, each block mapped as a view of
    // its own; s10's dump: two allocation bases, 74 + 6 MB): one more chunk per view, each imported at its first use. A range inside one view is looked up
    // there (pool_rank), only a range across views uses the copy
    if (zc == -2 && p->shadow && p >= g_pool && p < g_pool + g_npool) {
        uint64_t cut[8]; int nc = nvnh_range_views(mem, size, cut, 8), added = 0; uint64_t from = 0;
        for (int k = 0; nc && k <= nc && g_npool < MAXPOOL && g_nsub < MERGE_N; k++) { uint64_t to = k < nc ? cut[k] : size;
            int had = 0; for (int j = 0; j < g_nsub; j++) if (g_sub[j].lo == p->lo + from && g_sub[j].hi == p->lo + to) had = 1;
            if (!had && to > from && !((from | to) & 0xfff)) { vkpool_t *s = &g_pool[g_npool++]; memset(s, 0, sizeof *s);
                s->lo = p->lo + from; s->hi = p->lo + to; s->base = p->base; s->end = p->end; s->flags = p->flags; s->serial = ++g_pool_ser;
                g_sub[g_nsub].lo = s->lo; g_sub[g_nsub].hi = s->hi; g_nsub++; added++; }
            from = to; }
        if (added) { pool_ord_make(); VKLOG("s11: memory pool chunk %p +%#llx spans %d mapped views: %d chunks added, one per view, each imported at its first use", mem, (unsigned long long)size, nc + 1, added); } }
#endif
}
static void pool_add_one(const void *mem, uint64_t size, uint64_t base, uint64_t end) {
    const int lazy = pool_lazy();
    pool_wrlock();
    if (g_npool == MAXPOOL) { pool_unlock(); die("[vk] too many memory pools"); }
    vkpool_t *p = &g_pool[g_npool]; memset(p, 0, sizeof *p);
    p->lo = (uint64_t)(uintptr_t)mem; p->hi = p->lo + size; p->base = base; p->end = end; p->serial = ++g_pool_ser;
    g_reg_bytes += size;
    if (!lazy) pool_make(p, 0);
    g_npool++; pool_ord_change(-1); __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE);
    pool_unlock();
    if (lazy) { static int nlog; if (nlog++ < 24) VKLOG("memory pool %p +%#llx: registered, its GPU buffer made at its first GPU use (r77; %.1f MB in pools)", mem, (unsigned long long)size, g_reg_bytes / 1048576.0); }
}
#if defined(DM_SNAPRYU)
static void large_addr_pool_drop(uint64_t base);
#endif
void mtl_pool_del(const void *mem) {
#if defined(DM_SNAPRYU)
    large_addr_pool_drop((uint64_t)(uintptr_t)mem);
#endif
    pool_wrlock();
    for (int i = 0; i < g_npool; i++) if (g_pool[i].base == (uint64_t)(uintptr_t)mem)   // s11: the pool's per-view chunk records
        for (int k = 0; k < g_nsub; k++) if (g_sub[k].lo == g_pool[i].lo && g_sub[k].hi == g_pool[i].hi) g_sub[k--] = g_sub[--g_nsub];
    pool_unlock();
    for (;;) {   // every chunk of the pool
        pool_wrlock();
        int i = 0; while (i < g_npool && g_pool[i].base != (uint64_t)(uintptr_t)mem) i++;
        if (i == g_npool) { pool_unlock(); return; }
        vkpool_t p = g_pool[i]; g_pool[i] = g_pool[--g_npool]; if (p.bridge && g_nbridge > 0) g_nbridge--;   /* s32 */ if (p.buf) { if (p.zero_copy) g_zc_bytes -= p.hi - p.lo; else g_cp_bytes -= p.hi - p.lo; } pool_ord_change(i); __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE);
        if (p.s48) s48_unref(p.s48 - 1);   // NVN2 (11-16): a finalized pool's chunks gave nothing back, so their ranges stayed held (MKW: 1536 MB of ranges, 267 MB
        if (p.s48b) s48_unref(p.s48b - 1); //  of chunks). Only nvn2_pressure frees a range (s48_free_idle), so Switch 1 keeps every range as before
        if (p.s48c) s48_unref(p.s48c - 1);
        if (p.s48d) s48_unref(p.s48d - 1);
        pool_unlock();
        if (p.buf) vk_defer_free_buffer(p.buf, p.mem);   // (none: never used by the GPU, r77) an imported pool's pages stay the game's
        if (p.mem2) vk_defer_free_buffer(VK_NULL_HANDLE, p.mem2);   // s29: a sparse bridge's second piece, after its buffer
    }
}
static void s47_big(const char *what, uint64_t a, uint64_t l, uint64_t ns) {   // s47: one pool operation over 10 ms
    if (ns < 10000000ull) return;
    static int n; if (n++ < 64) VKLOG("[RED] s47: %s %#llx +%#llx took %.1f ms (%d pools, %d bridges)", what, (unsigned long long)a, (unsigned long long)l, ns / 1e6, g_npool, g_nbridge); }
static void s47_report(void) {   // s47: every 2 s, when the slow parts took over 20 ms in all
    static uint64_t last; uint64_t now = now_ns(); if (!last) last = now;
    if (now - last < 2000000000ull) return;
    double s = (now - last) / 1e9; last = now;
    uint64_t ns[S47_N], n[S47_N];
    for (int k = 0; k < S47_N; k++) { ns[k] = __atomic_exchange_n(&g_s47_ns[k], 0, __ATOMIC_RELAXED); n[k] = __atomic_exchange_n(&g_s47_n[k], 0, __ATOMIC_RELAXED); }
    if (ns[S47_FIND] + ns[S47_BRIDGE] + ns[S47_MAKE] + ns[S47_WAITW] + ns[S47_ORD] < 20000000ull) return;
#define S47_A(k) (unsigned long long)n[k], ns[k] / 1e6
    VKLOG("s47: pool lookups, last %.1f s: slow lookups %llu %.1f ms (full scans %llu %.1f ms), bridge_make %llu %.1f ms, pool_make %llu %.1f ms (import %llu %.1f ms, first copy %llu %.1f ms), "
        "lock waits: write %llu %.1f ms, read %llu %.1f ms; index remade %llu %.1f ms; %d pools, %d bridges (DM_VK_S47=0 off)", s, S47_A(S47_FIND), S47_A(S47_SCAN), S47_A(S47_BRIDGE),
        S47_A(S47_MAKE), S47_A(S47_IMPORT), S47_A(S47_COPY), S47_A(S47_WAITW), S47_A(S47_WAITR), S47_A(S47_ORD), g_npool, g_nbridge);
#undef S47_A
}
static vkpool_t *pool_find(uint64_t addr, uint64_t len) {   // (a chunk with no buffer yet too, r77)
    // the last pools this thread found, while none was added or removed: 4-entry MRU + 256-entry L1D hash cache (2,707+ pools in NVN2)
    static __thread struct { uint32_t gen; vkpool_t *p[4]; vkpool_t *ht[256]; } c;   // gen: g_pool_gen + 1 (0: empty)
    uint32_t g = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) + 1;
    const unsigned hslot = (unsigned)(((addr >> 16) ^ (addr >> 24)) & 255u);
    if (c.gen == g) {
        vkpool_t *hp = c.ht[hslot];
        if (hp && addr >= hp->lo && addr + len <= hp->hi && (!g_pool_ovl[hp - g_pool] || !pool_rank(hp))) return hp;
        for (int i = 0; i < 4; i++) { vkpool_t *p = c.p[i]; if (p && addr >= p->lo && addr + len <= p->hi && (!g_pool_ovl[p - g_pool] || !pool_rank(p))) { c.ht[hslot] = p; return p; } }   // (s10: shared memory searched)
    }
    vkpool_t *r = NULL; uint64_t t47 = s47_on() ? now_ns() : 0, t47s = 0;   // s47
    pool_rdlock();
    int lo = 0, hi = g_npool;   // the last pool by lo that starts at or below addr
    while (lo < hi) { int m = (lo + hi) / 2; if (g_pool[g_pool_ord[m]].lo <= addr) lo = m + 1; else hi = m; }
    if (lo > 0) { vkpool_t *p = &g_pool[g_pool_ord[lo - 1]]; if (addr + len <= p->hi) r = p; }
    if (!r && t47) t47s = now_ns();   // s47
    if (!r)   // O(log N + K) backward walk via prefix-max g_pool_pmax_hi (replaces O(N) full scan over 2,707 pools)
        for (int j = lo - 1; j >= 0 && g_pool_pmax_hi[j] > addr; j--) {
            vkpool_t *p = &g_pool[g_pool_ord[j]];
            if (addr + len <= p->hi) { r = p; break; }
        }
    if (r && g_pool_ovl[r - g_pool] && pool_rank(r)) {   // s10: memory other pools share: the best-ranked pool holding the range (a tie keeps the one found)
        vkpool_t *f = r;
        for (int j = lo - 1; j >= 0 && g_pool_pmax_hi[j] > addr; j--) {
            vkpool_t *q = &g_pool[g_pool_ord[j]];
            if (q != r && addr + len <= q->hi && pool_rank(q) < pool_rank(r)) r = q;
        }
        if (r != f) __atomic_fetch_add(&g_ovl_pick, 1, __ATOMIC_RELAXED); }
    pool_unlock();
    if (t47) { uint64_t e = now_ns(); s47_add(S47_FIND, e - t47); if (t47s) s47_add(S47_SCAN, e - t47s); s47_big("lookup", addr, len, e - t47); s47_report(); }   // s47
    if (r) { if (c.gen != g) { memset(&c, 0, sizeof c); c.gen = g; } c.ht[hslot] = r; memmove(&c.p[1], &c.p[0], 3 * sizeof *c.p); c.p[0] = r; }
    return r;
}
#if defined(DM_SNAPRYU)
// s13: a range across two of a pool's per-view chunks (s12; run 13b: a 10 KB range at 9.3 s had no buffer) gets a copy of the memory around it ("bridge", 1 MB
// either side), made at this lookup and refreshed before each submission as every copy is. Ranges inside one view still go to the imported chunks (pool_rank:
// imported before copied), so the bridge serves only ranges across the boundary. It sees the CPU's writes (its pages are watched, as every copy's) but not the
// GPU's through the imported chunks beside it. Under the write lock it takes; NULL: none (no pool there, no GPU memory, or BRIDGE_MAX bridges made)
enum { BRIDGE_PAD = 1u << 20, BRIDGE_MAX = 1024 };   // s32: was 64
// s32 (TotK run 48, 11-13): once BRIDGE_MAX (then 64, and bridges of deleted pools kept counting) was reached at 97 s, every draw reading a range across two
// views ran bridge_make again: a scan of all chunks, the write lock (the replay thread then sat in ntdll waits, contended with the other threads' lookups),
// two more scans, then NULL; the replay took 23 ms a frame in the field. Now this thread remembers lookups that found nothing: a range in no pool while no pool
// was added or removed (g_pool_gen; *neg 1), and a range no bridge could be made for, for 60 submissions (*neg 2). DM_VK_S32_NEG=0: off
enum { NEG_N = 64 };
static __thread struct { uint64_t addr, len, until; uint32_t gen; uint8_t kind; } g_neg[NEG_N];
static __thread uint64_t g_neg_hits;
static int neg_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_S32_NEG"); on = !e || !*e || atoi(e) != 0; } return on; }
static unsigned neg_slot(uint64_t a, uint64_t l) { return (unsigned)(((a ^ (l << 40)) * 0x9E3779B97F4A7C15ull) >> 58); }   // NEG_N = 64 slots
static int neg_hit(uint64_t a, uint64_t l) {
    if (!neg_on()) return 0;
    unsigned s = neg_slot(a, l);
    if (!g_neg[s].kind || g_neg[s].addr != a || g_neg[s].len != l) return 0;
    int hit = g_neg[s].kind == 1 ? g_neg[s].gen == __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) : (uint64_t)g_nsubs < g_neg[s].until;
    if (hit) { uint64_t k = ++g_neg_hits; if (k >= 4096 && !(k & (k - 1))) VKLOG("s32: %llu pool lookups on this thread answered by its cache of misses (this one %#llx +%#llx: %s)",
        (unsigned long long)k, (unsigned long long)a, (unsigned long long)l, g_neg[s].kind == 1 ? "in no pool" : "no bridge can be made"); }
    return hit;
}
static void neg_put(uint64_t a, uint64_t l, int kind, uint32_t gen) {
    if (!neg_on()) return;
    unsigned s = neg_slot(a, l); g_neg[s].addr = a; g_neg[s].len = l; g_neg[s].kind = (uint8_t)kind; g_neg[s].gen = gen; g_neg[s].until = (uint64_t)g_nsubs + 60;
}
static vkpool_t *bridge_make_0(uint64_t addr, uint64_t len, int *neg);
static vkpool_t *bridge_make(uint64_t addr, uint64_t len, int *neg) {   // s47: timed
    uint64_t t = s47_on() ? now_ns() : 0; vkpool_t *r = bridge_make_0(addr, len, neg);
    if (t) { uint64_t d = now_ns() - t; s47_add(S47_BRIDGE, d); s47_big(r ? "bridge_make (a bridge)" : *neg == 1 ? "bridge_make (in no pool)" : "bridge_make (none made)", addr, len, d); }
    return r; }
static vkpool_t *bridge_make_0(uint64_t addr, uint64_t len, int *neg) {
    vkpool_t *r = NULL; const vkpool_t *p = NULL; int cross = 0;
    pool_rdlock();   // most misses are in no pool: no write lock for them (O(log N + K) via g_pool_ord + g_pool_pmax_hi)
    { int lo = 0, hi = g_npool;
      while (lo < hi) { int m = (lo + hi) >> 1; if (g_pool[g_pool_ord[m]].lo <= addr) lo = m + 1; else hi = m; }
      for (int j = lo - 1; j >= 0 && g_pool_pmax_hi[j] > addr && !cross; j--) {
          const vkpool_t *q = &g_pool[g_pool_ord[j]];
          if (addr < q->hi && addr + len > q->hi && addr + len <= q->end) cross = 1;
      } }
    pool_unlock();
    if (!cross) { *neg = 1; return NULL; }
    pool_wrlock();
    for (int i = 0; i < g_npool && !r; i++) { vkpool_t *q = &g_pool[i]; if (q->buf && addr >= q->lo && addr + len <= q->hi) r = q; }   // one made meanwhile
    for (int i = 0; i < g_npool && !r && !p; i++) if (addr >= g_pool[i].lo && addr < g_pool[i].hi && addr + len > g_pool[i].hi && addr + len <= g_pool[i].end) p = &g_pool[i];
    if (!r && p && g_npool < MAXPOOL && g_nbridge < BRIDGE_MAX) {
        uint64_t lo = addr > p->base + BRIDGE_PAD ? (addr - BRIDGE_PAD) & ~0xfffull : p->base, hi = (addr + len + BRIDGE_PAD + 0xfff) & ~0xfffull; if (hi > p->end) hi = p->end;
        sparse_fit(p, addr, len, &lo, &hi);   // s29: on whole sparse blocks either side of the view boundary, when bridges can be sparse buffers
        vkpool_t *b = &g_pool[g_npool]; memset(b, 0, sizeof *b);
        b->lo = lo; b->hi = hi; b->base = p->base; b->end = p->end; b->flags = p->flags; b->bridge = 1;   // (s29: made again as a bridge after a release)
        g_bridging = 1; pool_make(b, 1); g_bridging = 0;
        g_npool++; g_nbridge++; pool_ord_change(-1); __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE);
        static int nl; if (nl++ < 16) VKLOG("s13: range %#llx +%#llx crosses two mapped views of memory pool %p: a bridge %#llx +%#llx made for it, %s (%d bridges)",   // s30c: says which
            (unsigned long long)addr, (unsigned long long)len, (void *)(uintptr_t)b->base, (unsigned long long)lo, (unsigned long long)(hi - lo),
            b->mem2 ? "a sparse buffer (not copied)" : !b->buf ? "not made yet" : b->zero_copy ? "zero-copy" : "copied", g_nbridge);
        if (b->buf) r = b; }
    else if (!r && p) {
        die("[vk] required pool range has no bridge capacity: address=%#llx bytes=%llu bridges=%d chunks=%d; command not continued",
            (unsigned long long)addr,(unsigned long long)len,g_nbridge,g_npool);
    }
    if (r) r->used = g_nsubs;
    pool_unlock();
    return r;
}
#endif
// r77: the pool chunk holding [addr, addr+len), its GPU buffer made now if it has none yet (pool_make). The chunk may have gone between the search and the write
// lock (mtl_pool_del moves entries): searched again. Each lookup stamps the chunk's last use (pool_release)
vkpool_t *vk_pool_of(uint64_t addr, uint64_t len) {
    if ((len ? len : 1) > UINT64_MAX - addr) return NULL;
    if (addr < __atomic_load_n(&g_pool_min_lo, __ATOMIC_ACQUIRE) || addr >= __atomic_load_n(&g_pool_max_hi, __ATOMIC_ACQUIRE)) return NULL;
#if defined(DM_SNAPRYU)
    uint32_t g0 = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE);   // s32
    if (neg_hit(addr, len ? len : 1)) return NULL;
#endif
    for (int tries = 0; tries < 8; tries++) {
        vkpool_t *r = pool_find(addr, len ? len : 1);
        if (r && r->buf) { pool_used(r); return r; }
#if defined(DM_SNAPRYU)
        if (!r) { int neg = 0; vkpool_t *b = bridge_make(addr, len ? len : 1, &neg); if (!b && neg) neg_put(addr, len ? len : 1, neg, g0); if (b) pool_used(b); return b; }   // s13 (s32: misses remembered): across two mapped views, or in no pool (then NULL as before)
#else
        if (!r) return NULL;
#endif
        int ok = 0;
        pool_wrlock();
        { uint64_t ser = r->serial;
            if (r < g_pool + g_npool && r->serial == ser && addr >= r->lo && addr + len <= r->hi) { ok = 1; if (!r->buf && r->retry <= g_nsubs) { pool_make(r, 1); __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE); }
                // s10/s11: over memory other pools share, the best-ranked one holding the range that has a buffer (the pool made at this use may rank below
                // another: a per-view chunk refused too)
                if (g_pool_ovl[r - g_pool]) for (int i = 0; i < g_npool; i++) { vkpool_t *q = &g_pool[i];
                    if (q != r && q->buf && addr >= q->lo && addr + len <= q->hi && (!r->buf || pool_rank(q) < pool_rank(r))) { r = q; g_ovl_alt++; } }
                // A failed optional per-view import is valid only if a real
                // overlapping buffer supplies this exact required range.
                if (!r->buf) die("[vk] required pool range has no backing buffer: address=%#llx bytes=%llu",(unsigned long long)addr,(unsigned long long)len); } }
        if (r) pool_used(r);
        pool_unlock();
        if (ok) return r;
    }
    return NULL;
}
extern uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail);
extern uint64_t nvn_sparse_gen(void);
extern int nvn_vpool_gmem_runs(uint64_t (*out)[3], int max);
uint32_t vk_pool_gen(void) { return __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE); }   // pools added or removed (gfx_vk_exec.c's descriptor set memo: vk_pool_of's results hold while it is unchanged)
int vk_pool_has(uint64_t addr, uint64_t len) { return addr ? pool_find(addr, len ? len : 1) != NULL : 0; }
int vk_buf_at(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off) {
    uint64_t want = len ? len : 1;
    vkpool_t *p = vk_pool_of(addr, want);
    if (!p && dm_sdk_ounce()) {
        uint64_t avail = 0, pa = nvn_vpool_phys(addr, &avail);
        if (pa && avail >= want) {
            p = vk_pool_of(pa, want);
            if (p) { *buf = p->buf; *off = pa - p->lo; return 1; }
        }
    }
    if (!p) return 0;
    *buf = p->buf; *off = addr - p->lo; return 1;
}
int mtl_addr(uint64_t addr, uint64_t len, void **buf, uint64_t *off) {
    // Shader code is read through the contiguous CPU mapping. Only GPU bindings
    // need one VkBuffer covering the full range.
    const uint64_t bytes = len ? len : 1;
    if (bytes > UINT64_MAX - addr) return 0;
    pool_rdlock();
    int lo = 0, hi = g_npool;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (g_pool[g_pool_ord[mid]].lo <= addr) lo = mid + 1; else hi = mid;
    }
    while (lo > 0) {
        const vkpool_t *p = &g_pool[g_pool_ord[--lo]];
        if (addr >= p->hi || addr + bytes > p->end) continue;
        const uint64_t base = p->lo;
        int crosses = addr + bytes > p->hi;
        pool_unlock();
        if (buf) *buf = (void *)(uintptr_t)base;
        if (off) *off = addr - base;
        if (crosses) {
            static unsigned reported;
            if (__atomic_fetch_add(&reported, 1, __ATOMIC_RELAXED) < 4)
                VKLOG("CPU pool span %#llx +%#llx resolved across chunks", (unsigned long long)addr, (unsigned long long)len);
        }
        return 1;
    }
    pool_unlock();
    return 0;
}
void mtl_alias_drop_pool(const void *pool) { void vk_tex_drop_pool(const void *); vk_tex_drop_pool(pool); }
// r48 (rebase onto the newer upstream): the backend calls hle_nvn.c / hle_hid.c added since. This backend keeps its own GPU-write tracking (vk_gpu_wrote) and has no
// sparse tile heap, residency set or frame-step GPU clock ramp, so these keep upstream's contract without acting on it.
void mtl_pool_gpu_written(const void *pool) { pool_t *p = (pool_t *)pool; if (p) atomic_store_explicit(&p->gpu_written, 1, memory_order_relaxed); }   // the flag, as nvn_mtl.m sets it
void mtl_sp_phys_gone(const void *mem, uint64_t size) { (void)mem; (void)size; }
int mtl_probe_ramp_on(void) { const char *e = getenv("DM_FSTEP_PROBE_RAMP"); return e ? atoi(e) != 0 : 1; }   // nvn_mtl.m's default: on
void dm_gfx_restop(void) { LOG("DM_CTL restop: this backend has no residency set"); }
// The NVN flags of the pool at mem (hle_nvn.c, after mtl_pool_add): a copied pool the CPU maps uncached (CPU_UNCACHED, 0x2) is one the game writes and the GPU reads;
// the game reads GPU results from cached memory, so such a pool is not copied back after each submission
void vk_pool_set_flags(const void *mem, int flags) {
    pool_rdlock();
    for (int i = 0; i < g_npool; i++) if (g_pool[i].base == (uint64_t)(uintptr_t)mem) g_pool[i].flags = flags;
    pool_unlock();
}
// Raw global memory (binding kind DMSH_KIND_GMEM_MAP; nvn_mtl.m gmem_map_gpu, the same table): a shader that loads or stores at an address it read from memory, which the
// translator could tie to no storage buffer (Ryujinx GlobalToStorage.TryGenerateRawStorageOp), finds the pool holding the address here and goes through a physical storage
// buffer pointer to the pool's buffer. Bound empty before (all reads 0, stores dropped): DK's gsys vertex shader resets its terrain's indirect draw records this way every frame,
// and the cave's walls and floor were dark (11-04). Layout (dmsh_abi.h DMSH_GMEM_MAP_*): sorted by start, entry 0 empty, then the pools as disjoint ranges {start, end, the
// buffer's device address less its guest address}, unused entries starting at ~0. Rebuilt when the pools change (the replay thread only); the replaced table is freed
// when the submission recording now completes
typedef struct { uint64_t lo, hi, delta; } gmem_ent_t;
static int gmem_ent_cmp(const void *x, const void *y) {
    const gmem_ent_t *a = x, *b = y;
    return a->lo < b->lo ? -1 : a->lo > b->lo ? 1 : (a->hi < b->hi ? -1 : a->hi > b->hi ? 1 : 0);
}
void vk_pool_note_addr(const void *mem, uint64_t size) {
#if defined(DM_SNAPRYU)
    if (!mem || !size || !nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS)) return;
    const uint64_t lo = (uint64_t)(uintptr_t)mem;
    const uint64_t hi = size > UINT64_MAX - lo ? UINT64_MAX : lo + size;
    if (hi <= __atomic_load_n(&g_pool_min_lo, __ATOMIC_ACQUIRE) ||
        lo >= __atomic_load_n(&g_pool_max_hi, __ATOMIC_ACQUIRE)) return;
    static __thread uint64_t last_lo, last_hi;
    static __thread uint32_t last_gen;
    const uint32_t gen = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) + 1;
    if (last_gen == gen && lo >= last_lo && hi <= last_hi) return;
    int bumped = 0;
    uint64_t cache_lo = 0, cache_hi = 0;
    int cache_ok = 0;
    pool_rdlock();
    int l = 0, r = g_npool;
    while (l < r) {
        int m = l + (r - l) / 2;
        if (g_pool[g_pool_ord[m]].lo < hi) l = m + 1;
        else r = m;
    }
    for (int j = l - 1; j >= 0 && g_pool_pmax_hi[j] > lo; j--) {
        vkpool_t *p = &g_pool[g_pool_ord[j]];
        if (p->hi <= lo || p->lo >= hi) continue;
        if (__atomic_load_n(&p->addr_given, __ATOMIC_RELAXED) == 0) {
            __atomic_store_n(&p->addr_given, 1, __ATOMIC_RELEASE);
            bumped = 1;
        }
        if (!cache_ok && lo >= p->lo && hi <= p->hi && !g_pool_ovl[p - g_pool]) {
            cache_lo = p->lo;
            cache_hi = p->hi;
            cache_ok = 1;
        }
    }
    pool_unlock();
    if (cache_ok) {
        last_lo = cache_lo;
        last_hi = cache_hi;
        last_gen = gen;
    }
    if (bumped) __atomic_fetch_add(&g_pool_addr_gen, 1, __ATOMIC_RELEASE);
#else
    (void)mem; (void)size;
#endif
}
#if defined(DM_SNAPRYU)
enum { LARGE_ADDR_POOLS = 4, LARGE_BM_WORDS = 1024 };   // 1024 * 64 * 64 KB = 4 GiB per pool
typedef struct {
    uint64_t lo, hi;
    uint64_t tex_bm[LARGE_BM_WORDS];
} large_addr_pool_t;
static large_addr_pool_t g_large_ap[LARGE_ADDR_POOLS];
static uint64_t g_large_ap_min_lo = ~0ull, g_large_ap_max_hi = 0;

static void large_addr_pool_drop(uint64_t base) {
    if (!base) return;
    for (int i = 0; i < LARGE_ADDR_POOLS; i++) {
        if (__atomic_load_n(&g_large_ap[i].lo, __ATOMIC_ACQUIRE) == base) {
            __atomic_store_n(&g_large_ap[i].hi, 0, __ATOMIC_RELEASE);
            __atomic_store_n(&g_large_ap[i].lo, 0, __ATOMIC_RELEASE);
            for (int w = 0; w < LARGE_BM_WORDS; w++) __atomic_store_n(&g_large_ap[i].tex_bm[w], 0, __ATOMIC_RELAXED);
        }
    }
}

void vk_pool_note_large_addr(const void *mem, uint64_t size) {
    if (!mem || !size || !nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS)) return;
    const uint64_t lo = (uint64_t)(uintptr_t)mem, hi = lo + size;
    for (int i = 0; i < LARGE_ADDR_POOLS; i++) {
        uint64_t cur = __atomic_load_n(&g_large_ap[i].lo, __ATOMIC_ACQUIRE);
        if (cur == lo) return;
        if (cur == 0) {
            uint64_t exp = 0;
            if (__atomic_compare_exchange_n(&g_large_ap[i].lo, &exp, lo, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                for (int w = 0; w < LARGE_BM_WORDS; w++) __atomic_store_n(&g_large_ap[i].tex_bm[w], 0, __ATOMIC_RELAXED);
                __atomic_store_n(&g_large_ap[i].hi, hi, __ATOMIC_RELEASE);
                uint64_t mlo = __atomic_load_n(&g_large_ap_min_lo, __ATOMIC_RELAXED);
                while (lo < mlo && !__atomic_compare_exchange_n(&g_large_ap_min_lo, &mlo, lo, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
                uint64_t mhi = __atomic_load_n(&g_large_ap_max_hi, __ATOMIC_RELAXED);
                while (hi > mhi && !__atomic_compare_exchange_n(&g_large_ap_max_hi, &mhi, hi, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
                __atomic_fetch_add(&g_pool_addr_gen, 1, __ATOMIC_RELEASE);
                VKLOG("OoT large buffer-addressed pool registered for non-texture vk_gmem_map scan: %p +%#llx", mem, (unsigned long long)size);
                return;
            }
        }
    }
}

void vk_pool_note_large_tex(const void *mem, uint64_t size) {
    if (!mem || size < 0x20000ull || !nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS)) return;
    const uint64_t tlo = (uint64_t)(uintptr_t)mem, thi = tlo + size;
    if (thi <= __atomic_load_n(&g_large_ap_min_lo, __ATOMIC_ACQUIRE) ||
        tlo >= __atomic_load_n(&g_large_ap_max_hi, __ATOMIC_ACQUIRE)) return;
    for (int i = 0; i < LARGE_ADDR_POOLS; i++) {
        const uint64_t plo = __atomic_load_n(&g_large_ap[i].lo, __ATOMIC_ACQUIRE);
        const uint64_t phi = __atomic_load_n(&g_large_ap[i].hi, __ATOMIC_ACQUIRE);
        if (!plo || phi <= plo || tlo < plo || thi > phi) continue;
        const uint64_t b0 = ((tlo - plo) + 0xFFFFull) >> 16;
        uint64_t b1 = (thi - plo) >> 16;
        if (b1 > (uint64_t)LARGE_BM_WORDS * 64) b1 = (uint64_t)LARGE_BM_WORDS * 64;
        for (uint64_t b = b0; b < b1; b++) {
            __atomic_fetch_or(&g_large_ap[i].tex_bm[b >> 6], 1ull << (b & 63), __ATOMIC_RELAXED);
        }
        return;
    }
}

int vk_pool_has_large_addr(uint64_t *lo_out, uint64_t *hi_out) {
    const uint64_t hi = __atomic_load_n(&g_large_ap_max_hi, __ATOMIC_ACQUIRE);
    if (!hi) return 0;
    const uint64_t lo = __atomic_load_n(&g_large_ap_min_lo, __ATOMIC_ACQUIRE);
    if (lo >= hi) return 0;
    if (lo_out) *lo_out = lo;
    if (hi_out) *hi_out = hi;
    return 1;
}


// Coalesce only adjoining ranges that normal S48 would already import. Never
// stretch across a hole, an existing allocation, or a Windows view boundary.
static void oot_plan_add(uint64_t lo, uint64_t hi) {
    const uint64_t cap = 128ull << 20;
    if (!lo || hi <= lo || hi - lo > cap || oot_span_busy(lo, hi)) return;
    for (int i = 0; i < g_opening.n; ++i) {
        oot_span_t *r = &g_opening.plan[i];
        if (lo > r->hi || hi < r->lo) continue;
        if (lo >= r->lo && hi <= r->hi) return;
        const uint64_t l = lo < r->lo ? lo : r->lo, h = hi > r->hi ? hi : r->hi;
        if (h - l > cap) continue;
        lo = l;
        hi = h;
        *r = g_opening.plan[--g_opening.n];
        --i;
    }
    if (g_opening.n < OOT_PLAN_MAX)
        g_opening.plan[g_opening.n++] = (oot_span_t){lo, hi};
}

static void oot_plan_opening(uint64_t block) {
    const uint64_t mask = block - 1;
    g_opening.n = g_opening.next = 0;
    for (int i = 0; i < g_npool; ++i) {
        const vkpool_t *p = &g_pool[i];
        if (p->buf || p->bridge || __atomic_load_n(&p->addr_given, __ATOMIC_ACQUIRE) != 1) continue;
        const uint64_t size = p->hi - p->lo;
        if (!size || size > (128ull << 20) || ((p->lo | size) & 4095)) continue;
        const uint64_t a = (uintptr_t)nvnh_import_alias((void *)(uintptr_t)p->lo, size);
        if (a && a <= UINT64_MAX - size - mask)
            oot_plan_add(a & ~mask, (a + size + mask) & ~mask);
    }
}

// Some buffers straddle two occupied ranges. They would require one direct
// import each on the skip frame. Only stage the exact contiguous alias.
static void oot_plan_singles(void) {
    g_opening.n = g_opening.next = 0;
    // The 305 MiB opening buffer and several cross-range buffers are
    // already mandatory for the first raw draw. Bound speculative ownership.
    uint64_t budget = 640ull << 20;
    for (int j = 0; j < g_opening.n_exact; ++j) budget -= g_opening.single[j].size;
    for (int i = 0; i < g_npool && g_opening.n + g_opening.n_exact < OOT_EXACT_MAX; ++i) {
        const vkpool_t *p = &g_pool[i];
        if (p->buf || p->bridge || __atomic_load_n(&p->addr_given, __ATOMIC_ACQUIRE) != 1) continue;
        const uint64_t size = p->hi - p->lo;
        if (!size || size > budget || ((p->lo | size) & 4095)) continue;
        const uint64_t a = (uintptr_t)nvnh_import_alias((void *)(uintptr_t)p->lo, size);
        if (!a || a > UINT64_MAX - size || (V.host_align && ((a | size) & (V.host_align - 1)))) continue;
        int covered = 0;
        for (int j = 0; j < g_s48_n; ++j)
            if (a >= g_s48[j].lo && a + size <= g_s48[j].hi) { covered = 1; break; }
        for (int j = 0; j < g_opening.n_exact; ++j)
            if (g_opening.single[j].lo == a && g_opening.single[j].size == size) covered = 1;
        for (int j = 0; j < g_opening.n; ++j)
            if (g_opening.plan[j].lo == a && g_opening.plan[j].hi == a + size) covered = 1;
        const uint64_t mask = s48_blk() - 1;
        if (covered || a > UINT64_MAX - size - mask ||
            !oot_span_busy(a & ~mask, (a + size + mask) & ~mask)) continue;
        g_opening.plan[g_opening.n++] = (oot_span_t){a, a + size};
        budget -= size;
    }
}

// The first 3D frame on X1-85 allocates several large ordinary device-local
// images. These are allocation sizes observed on both render scales, in 4 KiB
// pages. They are hints only. No image handle, data, binding or layout is shared.
static const uint32_t oot_image_pages[] = {
    76610, 16448, 16512, 16706, 6732, 6426, 6732, 6426, 8514,
};
enum { OOT_IMAGE_COUNT = sizeof(oot_image_pages) / sizeof(oot_image_pages[0]) };
static struct {
    pthread_t thread;
    uint32_t type;
    int started;
    uint64_t begin, elapsed;
    _Atomic int cancel, available;
    _Atomic(VkDeviceMemory) memory[OOT_IMAGE_COUNT];
} g_load_images;

static void *oot_allocate_images(void *unused) {
    (void)unused;
    extern int nvnh_memory_pressure_sample(uint64_t out[4]);
    uint64_t use = 0, budget = 0, host[4] = {0};
    // Respect the Windows commit limit as well as Vulkan's device budget.
    if (!nvnh_memory_pressure_sample(host) || host[2] < (1280ull << 20)) return NULL;
    if (!vk_heap_worst(&use, &budget) || use >= budget ||
        budget - use < (2048ull << 20) || vk_nvn2_memory_need(640ull << 20)) return NULL;
    for (int i = 0; i < OOT_IMAGE_COUNT && !atomic_load(&g_load_images.cancel); ++i) {
        const VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL,
            (VkDeviceSize)oot_image_pages[i] << 12, g_load_images.type};
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(V.dev, &ai, NULL, &mem) != VK_SUCCESS) break;
        atomic_store(&g_load_images.memory[i], mem);
    }
    g_load_images.elapsed = now_ns() - g_load_images.begin;
    return NULL;
}

// Called with the pool writer held. The worker never takes this lock. Waiting
// until the new addresses arrive keeps unused menu sessions free of reserves.
static void oot_start_images(void) {
    extern int g_vk_turnip;
    if (g_load_images.started || !g_vk_turnip || V.props.vendorID != 0x5143 ||
        V.props.deviceID != 0x43050c01 || g_opening.bytes < (192ull << 20)) return;
    g_load_images.type = vk_mem_type(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (g_load_images.type == UINT32_MAX) return;
    g_load_images.begin = now_ns();
    g_load_images.started = pthread_create(&g_load_images.thread, NULL, oot_allocate_images, NULL) ? -1 : 1;
}

static void oot_publish_images(int discard) {
    if (g_load_images.started != 1) return;
    atomic_store(&g_load_images.cancel, 1);
    const uint64_t before = now_ns();
    pthread_join(g_load_images.thread, NULL);
    g_load_images.started = -1;
    if (!discard) {
        uint64_t bytes = 0;
        for (int i = 0; i < OOT_IMAGE_COUNT; ++i)
            if (atomic_load(&g_load_images.memory[i])) bytes += (uint64_t)oot_image_pages[i] << 12;
        VKLOG("OoT R16 image reserve: %.1f MiB, %.1f ms worker, %.1f ms final wait",
              bytes / 1048576., g_load_images.elapsed / 1e6, (now_ns() - before) / 1e6);
    }
    atomic_store_explicit(&g_load_images.available, 1, memory_order_release);
}

// Called only for standalone allocations with a plain VkMemoryAllocateInfo.
// A miss (including a failed speculative allocation) uses the normal allocator.
static VkDeviceMemory oot_match_image(VkDeviceSize size, uint32_t type, int take) {
    if (!atomic_load_explicit(&g_load_images.available, memory_order_acquire) ||
        type != g_load_images.type) return VK_NULL_HANDLE;
    for (int i = 0; i < OOT_IMAGE_COUNT; ++i) {
        if (size != ((VkDeviceSize)oot_image_pages[i] << 12)) continue;
        VkDeviceMemory mem = take ? atomic_exchange(&g_load_images.memory[i], VK_NULL_HANDLE)
                                  : atomic_load(&g_load_images.memory[i]);
        if (mem) return mem;
    }
    return VK_NULL_HANDLE;
}

static void oot_release_images(void) {
    if (!atomic_exchange(&g_load_images.available, 0)) return;
    uint64_t released = 0;
    for (int i = 0; i < OOT_IMAGE_COUNT; ++i) {
        VkDeviceMemory mem = atomic_exchange(&g_load_images.memory[i], VK_NULL_HANDLE);
        if (mem) {
            released += (uint64_t)oot_image_pages[i] << 12;
            vkFreeMemory(V.dev, mem, NULL);
        }
    }
    VKLOG("OoT R16 image reserve: %.1f MiB unused", released / 1048576.);
}

// Poll once per movie frame or menu present. Only a single allocation may
// be in flight. Idle menu frames do not rebuild the plan.
static void oot_poll_imports(void) {
    if (!nvnh_oot_gpu_active() || !nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS) ||
        !V.has_host_import || !V.get_host_ptr_props || !V.has_bda || g_pl_depth) return;
    const uint64_t block = s48_blk();
    if (block != (16ull << 20) && block != (32ull << 20)) return;
    pool_wrlock();
    if (g_opening.stopped) goto done;
    if (g_opening.running) {
        if (!atomic_load_explicit(&g_opening.ready, memory_order_acquire)) goto done;
        oot_join_import(0);
    }
    if (!g_opening.bits) {
        if (!dm_env_bool("DM_VK_S23_ALIAS", 1) || dm_env_bool("DM_VK_NO_ZEROCOPY", 0)) goto stop;
        VkExternalMemoryBufferCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
        VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext, 0, 4096, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
        VkBuffer buffer;
        if (vkCreateBuffer(V.dev, &info, NULL, &buffer)) goto stop;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(V.dev, buffer, &req);
        vkDestroyBuffer(V.dev, buffer, NULL);
        if (!req.memoryTypeBits) goto stop;
        g_opening.bits = req.memoryTypeBits;
        atomic_store_explicit(&g_opening_used, 1, memory_order_release);
    }
    if (atomic_load_explicit(&g_oot_phase, memory_order_relaxed) == OOT_LOAD) {
        oot_start_images();
        if (g_load_images.started == 1 && now_ns() - g_load_images.begin > 6000000000ull) {
            oot_publish_images(1);
            oot_release_images();
        }
    }
    if (g_opening.next == g_opening.n) {
        const uint32_t gen = __atomic_load_n(&g_pool_addr_gen, __ATOMIC_ACQUIRE);
        if (gen != g_opening.generation) {
            g_opening.generation = gen;
            g_opening.exact = 0;
            oot_plan_opening(block);
        } else if (gen != g_opening.exact_generation) {
            g_opening.exact_generation = gen;
            g_opening.exact = 1;
            oot_plan_singles();
        } else goto done;
    }
    while (g_opening.next < g_opening.n) {
        const oot_span_t r = g_opening.plan[g_opening.next++];
        uint64_t cut[1];
        if ((!g_opening.exact && oot_span_busy(r.lo, r.hi)) ||
            nvnh_range_views((void *)(uintptr_t)r.lo, r.hi - r.lo, cut, 1)) continue;
        // Total speculative ownership for the second address table only.
        if (atomic_load_explicit(&g_oot_phase, memory_order_relaxed) == OOT_LOAD &&
            r.hi - r.lo + g_opening.bytes > (768ull << 20)) continue;
        g_opening.lo = r.lo;
        g_opening.hi = r.hi;
        atomic_store_explicit(&g_opening.ready, 0, memory_order_relaxed);
        if (pthread_create(&g_opening.thread, NULL, oot_import, NULL)) goto stop;
        g_opening.running = 1;
        break;
    }
    goto done;
stop:
    g_opening.stopped = 1;
done:
    pool_unlock();
}

void vk_oot_opening(void) {
    if (atomic_load_explicit(&g_oot_phase, memory_order_relaxed) == OOT_INTRO)
        oot_poll_imports();
}

static void oot_end_opening(void) {
    pool_wrlock();
    if (g_opening.stopped) {
        pool_unlock();
        return;
    }
    g_opening.stopped = 1;
    const uint64_t t = now_ns();
    oot_join_import(0);
    VKLOG("OoT R16 movie imports: %d ranges + %d direct, %.1f MB, %.1f ms in worker, %.1f ms final wait",
          g_opening.made, g_opening.n_exact, g_opening.bytes / 1048576., g_opening.ns / 1e6, (now_ns() - t) / 1e6);
    pool_unlock();
}

void vk_oot_opening_shutdown(void) {
    if (!atomic_load_explicit(&g_opening_used, memory_order_acquire)) return;
    pool_wrlock();
    atomic_store_explicit(&g_oot_phase, OOT_IN_GAME, memory_order_release);
    g_opening.stopped = 1;
    atomic_store(&oot_stream_on, 0);
    oot_join_import(1);
    oot_publish_images(1);
    oot_release_images();
    oot_free_singles();
    pool_unlock();
}

static void oot_scan_large_addr_pools(void) {
    if (!vk_pool_has_large_addr(NULL, NULL)) return;
    int bumped = 0;
    pool_rdlock();
    for (int i = 0; i < g_npool; i++) {
        vkpool_t *p = &g_pool[i];
        if (p->buf || p->bridge || __atomic_load_n(&p->addr_given, __ATOMIC_RELAXED) != 0) continue;
        for (int k = 0; k < LARGE_ADDR_POOLS; k++) {
            const uint64_t plo = __atomic_load_n(&g_large_ap[k].lo, __ATOMIC_ACQUIRE);
            const uint64_t phi = __atomic_load_n(&g_large_ap[k].hi, __ATOMIC_ACQUIRE);
            if (!plo || phi <= plo || p->lo < plo || p->hi > phi) continue;
            const uint64_t b0 = (p->lo - plo) >> 16;
            uint64_t b1 = (p->hi - plo) >> 16;
            if (b1 > (uint64_t)LARGE_BM_WORDS * 64) b1 = (uint64_t)LARGE_BM_WORDS * 64;
            int has_buf_data = 0;
            for (uint64_t b = b0; b < b1 && !has_buf_data; b++) {
                if ((__atomic_load_n(&g_large_ap[k].tex_bm[b >> 6], __ATOMIC_RELAXED) >> (b & 63)) & 1ull) continue;
                const uint64_t addr = plo + (b << 16);
                if (addr < p->lo || addr + 0x10000ull > p->hi) continue;
                const uint64_t *w = (const uint64_t *)(uintptr_t)addr;
                for (int q = 0; q < 8192; q += 8) {
                    if (w[q] | w[q + 1] | w[q + 2] | w[q + 3] | w[q + 4] | w[q + 5] | w[q + 6] | w[q + 7]) {
                        has_buf_data = 1;
                        break;
                    }
                }
            }
            if (has_buf_data) {
                __atomic_store_n(&p->addr_given, 1, __ATOMIC_RELEASE);
                bumped = 1;
            }
            break;
        }
    }
    pool_unlock();
    if (bumped) __atomic_fetch_add(&g_pool_addr_gen, 1, __ATOMIC_RELEASE);
}
#else
void vk_pool_note_large_addr(const void *mem, uint64_t size) { (void)mem; (void)size; }
void vk_pool_note_large_tex(const void *mem, uint64_t size) { (void)mem; (void)size; }
int vk_pool_has_large_addr(uint64_t *lo_out, uint64_t *hi_out) { (void)lo_out; (void)hi_out; return 0; }
#endif

static VkBuffer g_gmem_buf; static VkDeviceMemory g_gmem_mem; static uint64_t g_gmem_gen;
#if defined(DM_SNAPRYU)
#include "oot_gmem_index.h"
extern int nvnh_oot_gpu_active(void);
static VkDeviceSize g_gmem_bytes;
static int g_gmem_oot;
static uint8_t g_oot_gmem_base[OOT_GMEM_BASE];
static uint32_t g_oot_gmem_count;

// R21: all map construction and retirement is serialized by the replay
// thread. Keep at most three old coherent index buffers. The retiring
// submission may still bind the old table even after a newer one is built.
typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize bytes;
    uint64_t retire;
} oot_map_slot;
static oot_map_slot oot_maps[3];
static uint64_t oot_map_hits, oot_map_same;
static int oot_map_enabled(void) {
    return vk_sub_open() && vk_oot_sharp_playing() &&
           dm_env_bool("SNAPRYU_OOT_MAP_REUSE", 1);
}
static int oot_map_allowed(void) {
    const nvn2_pressure_limits *limits = nvn2_limits();
    return limits->on && limits->hi == 85 && limits->lo == 80 &&
           g_nvn2_heap_pct > 0 && g_nvn2_heap_pct < 93;
}
static void oot_map_free(oot_map_slot *s) {
    vkDestroyBuffer(V.dev, s->buffer, NULL);
    vkFreeMemory(V.dev, s->memory, NULL);
    *s = (oot_map_slot){0};
}
static void oot_map_idle(void) {
    for (int j=0; j<3; ++j) if (oot_maps[j].buffer) oot_map_free(&oot_maps[j]);
}
static int oot_map_take(VkDeviceSize bytes, VkBuffer *b, VkDeviceMemory *m, void **map) {
    const uint64_t done = vk_fence_done();
    const int keep = oot_map_allowed();
    int hit = 0;
    for (int j=0; j<3; ++j) {
        oot_map_slot *s = &oot_maps[j];
        if (!s->buffer || s->retire > done) continue;
        if (!keep || bytes != s->bytes) { oot_map_free(s); continue; }
        if (hit) continue;
        if (vkMapMemory(V.dev, s->memory, 0, VK_WHOLE_SIZE, 0, map) != VK_SUCCESS) {
            oot_map_free(s);
            continue;
        }
        *b = s->buffer;
        *m = s->memory;
        *s = (oot_map_slot){0};
        hit = 1;
        ++oot_map_hits;
    }
    return hit;
}
static int oot_map_keep(VkBuffer b, VkDeviceMemory m, VkDeviceSize bytes) {
    const uint64_t last = mtl_last_fence();
    if (!b || !m || last == UINT64_MAX || !oot_map_allowed() || bytes <= OOT_GMEM_BASE ||
        bytes > OOT_GMEM_BASE + OOT_GMEM_MAX_LEAVES * OOT_GMEM_LEAF) return 0;
    for (int j=0; j<3; ++j) {
        if (oot_maps[j].buffer) continue;
        oot_maps[j] = (oot_map_slot){b, m, bytes, last+1};
        return 1;
    }
    return 0;
}
const uint8_t *vk_oot_gmem_base(VkBuffer buf, uint32_t *count) {
    if (!g_gmem_oot || !buf || buf != g_gmem_buf || !g_oot_gmem_count) return NULL;
    *count = g_oot_gmem_count;
    return g_oot_gmem_base;
}
#endif

// Try the indexed buffer before falling back to the ordinary 128 KiB table.
// None of these objects have been submitted, so a failed attempt can be
// released immediately. Old successful versions still retire with the GPU.
static VkResult gmem_allocate(VkDeviceSize bytes, VkBuffer *b, VkDeviceMemory *m, void **map) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VkResult result = vkCreateBuffer(V.dev, &bi, NULL, b);
    if (result != VK_SUCCESS) return result;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, *b, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &g_pool_af, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
    result = ai.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT : vkAllocateMemory(V.dev, &ai, NULL, m);
    if (result != VK_SUCCESS) {
        vkDestroyBuffer(V.dev, *b, NULL);
        return result;
    }
    result = vkBindBufferMemory(V.dev, *b, *m, 0);
    if (result == VK_SUCCESS) result = vkMapMemory(V.dev, *m, 0, VK_WHOLE_SIZE, 0, map);
    if (result != VK_SUCCESS) {
        vkDestroyBuffer(V.dev, *b, NULL);
        vkFreeMemory(V.dev, *m, NULL);
    }
    return result;
}

int vk_gmem_map(VkBuffer *buf, VkDeviceSize *size) {
#if defined(DM_SNAPRYU)
    nvnc_unknown(NVNC_UNKNOWN_RAW); // arbitrary addressing has no proven destination inventory
#endif
    enum { N = DMSH_GMEM_MAP_ENTRIES, E = DMSH_GMEM_MAP_ENTRY };
    *size = (VkDeviceSize)N * E;
    if (!V.has_bda) return 0;
#if defined(DM_SNAPRYU)
    if (nvnh_opt(NVNH_OPT_OOT_EAGER_POOLS)) {
        if (atomic_load_explicit(&g_oot_phase, memory_order_relaxed) == OOT_INTRO)
            oot_end_opening();
        static uint64_t g_large_scan_sub = ~0ull;
        if (g_large_scan_sub == ~0ull || g_nsubs >= g_large_scan_sub + 16) {
            g_large_scan_sub = g_nsubs;
            oot_scan_large_addr_pools();
        }
        static uint32_t g_gmem_addr_seen;
        static uint64_t g_gmem_addr_made;
        const uint32_t agen = __atomic_load_n(&g_pool_addr_gen, __ATOMIC_ACQUIRE);
        if (agen != g_gmem_addr_seen) {
            g_gmem_addr_seen = agen;
            const uint64_t prep_start = now_ns();
            uint64_t todo[256];
            uint64_t made_now = 0;
            for (;;) {
                int nt = 0;
                pool_rdlock();
                for (int i = 0; i < g_npool && nt < 256; i++) {
                    vkpool_t *p = &g_pool[i];
                    if (__atomic_load_n(&p->addr_given, __ATOMIC_ACQUIRE) == 1) {
                        __atomic_store_n(&p->addr_given, 2, __ATOMIC_RELEASE);
                        if (!p->buf) todo[nt++] = p->lo;
                    }
                }
                pool_unlock();
                if (!nt) break;
                for (int i = 0; i < nt; i++) {
                    if (vk_pool_of(todo[i], 1)) made_now++;
                }
            }
            const int phase = atomic_load_explicit(&g_oot_phase, memory_order_acquire);
            if (phase != OOT_IN_GAME && (phase == OOT_INTRO || made_now >= OOT_TABLE_MIN)) {
                pool_wrlock();
                if (phase == OOT_LOAD) {
                    g_opening.stopped = 1;
                    oot_join_import(0);
                    oot_publish_images(0);
                    VKLOG("OoT R16 save imports: %d ranges + %d direct, %.1f MB, %.1f ms in worker",
                          g_opening.made, g_opening.n_exact, g_opening.bytes / 1048576., g_opening.ns / 1e6);
                }
                if (g_opening.n_exact) {
                    VKLOG("OoT R16: used %d of %d direct imports", g_opening.hits, g_opening.n_exact);
                    oot_free_singles();
                }
                if (phase == OOT_INTRO && made_now >= OOT_TABLE_MIN && g_opening.bits &&
                    nvnh_oot_gpu_active() && atomic_load(&g_oot_phase) == OOT_INTRO) {
                    // Discard the old work list, never the adopted S48 entries.
                    g_opening.n = g_opening.next = g_opening.exact = 0;
                    g_opening.made = g_opening.hits = 0;
                    g_opening.ns = g_opening.bytes = 0;
                    g_opening.generation = g_opening.exact_generation = agen;
                    g_opening.stopped = 0;
                    atomic_store_explicit(&g_oot_phase, OOT_LOAD, memory_order_release);
                } else {
                    atomic_store_explicit(&g_oot_phase, OOT_IN_GAME, memory_order_release);
                }
                pool_unlock();
            }
            if (made_now) {
                g_gmem_addr_made += made_now;
                static int nlog;
                if (nlog++ < 16) {
                    VKLOG("OoT gmem_map: materialized %llu buffer-addressed pool chunks (%llu total; zero-copy %.1f MB, copied %.1f MB, of %.1f MB registered) in %.2f ms",
                          (unsigned long long)made_now, (unsigned long long)g_gmem_addr_made,
                          g_zc_bytes / 1048576.0, g_cp_bytes / 1048576.0, g_reg_bytes / 1048576.0, (now_ns() - prep_start) / 1e6);
                }
            }
        }
    }
#endif
    pool_sync_pending(0, UINT64_MAX);   // even a cached map can address any copied pool
    // Raw addressing can reach any copied buffer, including on a cached table
    // hit. Its addresses cannot be narrowed to the ordinary binding lookups.
    if (dm_sdk_ounce() && vk_sub_open()) pool_fence_max(&g_pool_sync_fence, mtl_last_fence() + 1);
    g_gmem_sub = g_nsubs;   // (r78 pool_release)
    const uint64_t sgen = dm_sdk_ounce() ? nvn_sparse_gen() : 0;
    uint64_t gen = (((uint64_t)__atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) << 32) | (sgen & 0xffffffffull)) + 1ull;   // + 1: 0 is never built
#if defined(DM_SNAPRYU)
    const int oot = nvnh_oot_gpu_active();
    if (g_gmem_buf && g_gmem_gen == gen && g_gmem_oot == oot) {
        *buf = g_gmem_buf;
        *size = g_gmem_bytes;
        return 1;
    }
#else
    if (g_gmem_buf && g_gmem_gen == gen) { *buf = g_gmem_buf; return 1; }
#endif
    uint64_t (*vruns)[3] = NULL;
    int nvruns = 0, nv_added = 0;
    gmem_ent_t *ents = calloc((size_t)(2 * N), sizeof *ents);
    int nents = 0;
    if (ents && dm_sdk_ounce()) {
        vruns = calloc(N, sizeof *vruns);
        if (vruns) {
            nvruns = nvn_vpool_gmem_runs(vruns, N);
            for (int i = 0; i < nvruns && nents < 2 * N; i++) {
                uint64_t v_lo = vruns[i][0], v_hi = vruns[i][1], ph_lo = vruns[i][2];
                for (uint64_t off = 0, len = v_hi - v_lo; off < len && nents < 2 * N;) {
                    uint64_t cur_ph = ph_lo + off;
                    vkpool_t *p = vk_pool_of(cur_ph, 1);
                    if (!p || !p->gpu || p->hi <= cur_ph) { off += 0x1000; continue; }
                    uint64_t step = p->hi - cur_ph;
                    if (step > len - off) step = len - off;
                    uint64_t cur_v = v_lo + off;
                    ents[nents++] = (gmem_ent_t){cur_v, cur_v + step, (uint64_t)p->gpu + (cur_ph - p->lo) - cur_v};
                    nv_added++;
                    off += step;
                }
            }
            free(vruns);
        }
    }
    VkBuffer b; VkDeviceMemory m; void *map = NULL;
#if defined(DM_SNAPRYU)
    // Size the optional index only after merging the actual ranges, including
    // sparse aliases. Other titles keep writing directly into their VkBuffer.
    void *staging = oot ? malloc(OOT_GMEM_BASE) : NULL;
    map = staging;
#endif
    if (!map) VKCHK(gmem_allocate(*size, &b, &m, &map));
    uint8_t *t = map; memset(t, 0, (size_t)*size);
    for (int k = 1; k < N; k++) memset(t + (size_t)k * E, 0xff, 8);
    int n = 1, over = 0; uint64_t end = 0;
    pool_rdlock();
    gen = (((uint64_t)__atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) << 32) | ((dm_sdk_ounce() ? nvn_sparse_gen() : 0) & 0xffffffffull)) + 1ull;
    if (ents) {
        for (int k = 0; k < g_npool && nents < 2 * N; k++) {
            const vkpool_t *p = &g_pool[g_pool_ord[k]];
            uint64_t lo = p->lo > end ? p->lo : end, hi = p->hi;
            if (!p->gpu || lo >= hi) continue;
            ents[nents++] = (gmem_ent_t){lo, hi, (uint64_t)p->gpu - p->lo};
            end = hi;
        }
        pool_unlock();
        if (nents > 1) qsort(ents, (size_t)nents, sizeof *ents, gmem_ent_cmp);
        end = 0;
        for (int k = 0; k < nents; k++) {
            uint64_t lo = ents[k].lo > end ? ents[k].lo : end, hi = ents[k].hi;
            if (lo >= hi) continue;
            if (n > 1) {
                uint64_t prev[3]; memcpy(prev, t + (size_t)(n - 1) * E, sizeof prev);
                if (prev[1] == lo && prev[2] == ents[k].delta) {
                    prev[1] = hi; memcpy(t + (size_t)(n - 1) * E, prev, sizeof prev);
                    end = hi; continue;
                }
            }
            if (n == N) { over++; continue; }
            uint64_t e[3] = {lo, hi, ents[k].delta}; memcpy(t + (size_t)n++ * E, e, sizeof e); end = hi;
        }
        free(ents);
    } else {
        for (int k = 0; k < g_npool; k++) {
            const vkpool_t *p = &g_pool[g_pool_ord[k]];
            uint64_t lo = p->lo > end ? p->lo : end, hi = p->hi;
            if (!p->gpu || lo >= hi) continue;
            if (n == N) { over++; continue; }
            uint64_t e[3] = {lo, hi, (uint64_t)p->gpu - p->lo}; memcpy(t + (size_t)n++ * E, e, sizeof e); end = hi;
        }
        pool_unlock();
    }
#if defined(DM_SNAPRYU)
    const int reuse = staging && oot_map_enabled();
    const VkDeviceSize old_size = g_gmem_bytes;
    const int old_oot = g_gmem_oot;
    // A pool generation can change without changing a single translation.
    // Equality includes every range, limit, delta and unused entry. Do not
    // reuse a fallback table if the previous indexed allocation failed.
    if (reuse && old_oot && g_gmem_buf && old_size > OOT_GMEM_BASE &&
        g_oot_gmem_count == (uint32_t)n && !over &&
        !memcmp(g_oot_gmem_base, t, OOT_GMEM_BASE)) {
        free(staging);
        g_gmem_gen = gen;
        *buf = g_gmem_buf;
        *size = old_size;
        ++oot_map_same;
        return 1;
    }
    g_oot_gmem_count = 0;
    if (staging) {
        memcpy(g_oot_gmem_base, t, OOT_GMEM_BASE);
        g_oot_gmem_count = n;
        const uint32_t limit = V.props.limits.maxStorageBufferRange;
        const uint32_t capacity = limit > OOT_GMEM_BASE ? (limit - OOT_GMEM_BASE) / OOT_GMEM_LEAF : 0;
        oot_gmem_stats index = oot_gmem_index(t, n, NULL, capacity);
        *size += index.leaves * OOT_GMEM_LEAF;
        VkResult result = reuse && oot_map_take(*size, &b, &m, &map) ?
                          VK_SUCCESS : gmem_allocate(*size, &b, &m, &map);
        if (result != VK_SUCCESS && index.leaves && result != VK_ERROR_DEVICE_LOST) {
            static int warned;
            if (!warned++) VKLOG("OoT gmem: optional page index unavailable (%d), using sorted ranges", result);
            *size = OOT_GMEM_BASE;
            index.uncovered += index.pages;
            index.pages = index.leaves = 0;
            result = gmem_allocate(*size, &b, &m, &map);
        }
        VKCHK(result);
        memcpy(map, t, OOT_GMEM_BASE);
        if (index.leaves) {
            memset((uint8_t *)map + OOT_GMEM_BASE, 0, index.leaves * OOT_GMEM_LEAF);
            oot_gmem_index(t, n, map, index.leaves);
        }
        free(staging);
        vkUnmapMemory(V.dev, m);
        static uint64_t builds;
        ++builds;
        if (reuse && !(builds % 128))
            VKLOG("OoT R21: %llu index builds, %llu retired buffers reused, %llu identical maps",
                  (unsigned long long)builds, (unsigned long long)oot_map_hits, (unsigned long long)oot_map_same);
        if (!(builds & (builds - 1)))
            VKLOG("OoT gmem: build %llu, %d ranges, %u leaves, %u full pages indexed, %u over budget, %llu bytes",
                  (unsigned long long)builds, n - 1, index.leaves, index.pages, index.uncovered, (unsigned long long)*size);
    }
    g_gmem_bytes = *size;
    g_gmem_oot = oot;
#endif
    if (over) VKRED_ONCE(94, "raw global memory: %d more memory pools than the %d entries of the pool table; addresses in them are not reached", over, N - 1);
#if defined(DM_SNAPRYU)
    if (reuse && old_oot && oot_map_keep(g_gmem_buf, g_gmem_mem, old_size)) g_gmem_buf = VK_NULL_HANDLE;
#endif
    if (g_gmem_buf) vk_defer_free_buffer(g_gmem_buf, g_gmem_mem);
    g_gmem_buf = b; g_gmem_mem = m; g_gmem_gen = gen; g_gmem_rebuilds++;
    { static int said, vp_said;
      if (said++ < 4 || (nv_added > 0 && vp_said++ < 4))
          VKLOG("raw global memory: pool table of %d ranges (%d virtual-pool runs; pool gen %u, sparse gen %u)", n - 1, nv_added, (unsigned)((gen - 1) >> 32), (unsigned)((gen - 1) & 0xffffffffu)); }
    *buf = b; return 1;
}
static uint64_t g_sync_bytes, g_sync_full, g_back_bytes, g_back_cmp, g_back_skip;
static uint64_t g_sync_cmp, g_sync_same, g_sync_ranges, g_sync_inval_failed;
static uint64_t g_gml_logs, g_gml_full, g_gml_pages, g_gml_back, g_gml_skip; uint64_t g_sbufu_w;   // raw global memory's write logs read (ran out of slots), pages in copied pools, copied back, left (the CPU wrote them after the sync); draws whose shader writes a storage buffer named in uniform memory (gfx_vk_exec.c: not copied back)   // copied pools: bytes copied by the incremental sync, full copies; bytes copied back, bytes compared for it
static uint64_t g_pool_unknown_write_start;   // preserve waits for writes whose range is unavailable
// a non-coherent copy: the CPU's writes made visible to the GPU (flush) or the GPU's to the CPU (invalidate), the range widened to whole atoms
static VkResult shadow_range(vkpool_t *p, uint64_t off, uint64_t n, int inval) {
    if (!p->noncoh || !n) return VK_SUCCESS;
    VkDeviceSize a = V.props.limits.nonCoherentAtomSize ? V.props.limits.nonCoherentAtomSize : 1, lo = off / a * a, hi = off + n, size = p->hi - p->lo;
    VkMappedMemoryRange r = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, p->mem, lo, hi >= size ? VK_WHOLE_SIZE : (hi + a - 1) / a * a - lo};
    return inval ? vkInvalidateMappedMemoryRanges(V.dev, 1, &r) : vkFlushMappedMemoryRanges(V.dev, 1, &r);
}
// Copied pools: the guest's bytes into the GPU copy. The first sync copies the whole pool; later ones copy only the 64 KB blocks with pages the CPU wrote since the last
// sync (nvn_dirty's write-protect tracking: a block is protected again before it is copied, so a write during the copy is caught by the next sync). An 860 MB
// pool copied whole at every submission (Unicorn Overlord on a Legion Y700 2023) ran at a few frames a second
// bak89 (11-16, NPARK's replay video: whole structures drawn every other frame): copied pools are synced from guest memory before each submission; a range GPU work
// wrote in the copy that was not copied back would be put back to the guest's older bytes. Every 8th submission, before a sync copies over the copy, the 4 KB pages
// of it that GPU work wrote recently (the vk_gpu_wrote ring: dispatch storage buffers, copies) and that differ between the copy and guest memory are counted as
// reverted (dg_rev); bytes synced per pool (dg_sync). Logging only, NVN2 boots; DM_VK_POOL_DIAG=0 off
int vk_gpu_written_recent(uint64_t a, uint64_t n);
uint64_t g_pd_rev_total;
static int pool_diag_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_POOL_DIAG", dm_mem_diag_on()) && dm_sdk_ounce(); return v; }
static void pool_diag_rev(vkpool_t *p, uint64_t off, uint64_t n) {   // before memcpy(p->shadow + off, guest + off, n)
    if (!pool_diag_on() || (g_nsubs & 7)) return;
    for (uint64_t o = off; o < off + n; o += 4096) { const uint64_t m = off + n - o < 4096 ? off + n - o : 4096;
        if (vk_gpu_written_recent(p->lo + o, m) && memcmp(p->shadow + o, (const void *)(uintptr_t)(p->lo + o), m)) { p->dg_rev += m; g_pd_rev_total += m; } }
}
static void pool_sync_copy(vkpool_t *p, uint64_t off, uint64_t n, int compare) {
    const uint8_t *guest = (const uint8_t *)(uintptr_t)p->lo;
    // Dependencies have completed, including GPU -> CPU copy-back. Invalidate
    // non-coherent memory before comparing; never trust a stale CPU cache line.
    if (compare && shadow_range(p, off, n, 1) != VK_SUCCESS) { compare = 0; g_sync_inval_failed++; }
    if (!compare) {
        if (p->synced) pool_diag_rev(p, off, n);
        memcpy(p->shadow + off, guest + off, n); shadow_range(p, off, n, 0);
        g_sync_bytes += n; p->dg_sync += n;
        if (!off && n == p->hi - p->lo) g_sync_full++;
        return;
    }
    uint64_t end = off + n, run = end, first = end, last = off, copied = 0;
    for (uint64_t at = off; at < end;) {
        uint64_t len = end - at < 4096 ? end - at : 4096;
        g_sync_cmp += len;
        int same = !memcmp(p->shadow + at, guest + at, (size_t)len);
        if (same) g_sync_same += len;
        if (!same && run == end) run = at;
        uint64_t next = at + len;
        if (run != end && (same || next == end)) {
            uint64_t stop = same ? at : next, bytes = stop - run;
            pool_diag_rev(p, run, bytes); memcpy(p->shadow + run, guest + run, (size_t)bytes);
            if (first == end) first = run;
            last = stop; copied += bytes; g_sync_ranges++; run = end;
        }
        at = next;
    }
    // One enclosing flush, rather than a driver call for every changed page.
    // The whole range was invalidated above, so unchanged neighbours are valid.
    if (copied) shadow_range(p, first, last - first, 0);
    g_sync_bytes += copied; p->dg_sync += copied;
}
static VkResult wait_fence(uint64_t f);
static void pool_sync_one(vkpool_t *p, int differential) {   // pool write lock held; prior completion has finished
    uint64_t use = __atomic_load_n(&p->last_binding_fence, __ATOMIC_ACQUIRE);
    if (use && use <= mtl_last_fence() && use > vk_fence_done()) (void)wait_fence(use);
    enum { BLK = 64 << 10 };
    uint8_t *lo = (uint8_t *)(uintptr_t)p->lo; uint64_t size = p->hi - p->lo, st = nvn_dirty_now();
    if (!p->span && pool_tracked(p) && (p->span = nvn_dirty_span(lo, size))) p->synced = 0;
    if (!p->synced || !p->span) {
        if (p->span) nvn_dirty_protect(lo, size);
        pool_sync_copy(p, 0, size, differential && p->synced);
        p->synced = 1; p->stamp0 = p->stamp = st;
    } else {
        // Keep two-generation dirty tracking: faults can publish a generation
        // after the preceding sync has inspected the block.
        for (uint64_t off = 0; off < size; off += BLK) {
            uint64_t n = size - off < BLK ? size - off : BLK;
            if (!nvn_dirty_since_span(p->span, lo + off, n, p->stamp0)) continue;
            nvn_dirty_protect(lo + off, n); pool_sync_copy(p, off, n, differential);
        }
        p->stamp0 = p->stamp; p->stamp = st;
    }
    p->sync_epoch = g_pool_sync_epoch;
}
static void pool_refresh_deferred(vkpool_t *p, int guard) {   // pool write lock held
    if (!p->shadow || p->sync_epoch == g_pool_sync_epoch || (p->span && p->synced)) return;
    int deferred = p->synced;   // a newly made, uninitialized pool is a first copy, not a skipped scan
    uint64_t bytes = p->hi - p->lo;
    pool_sync_one(p, (pool_sync_mode() & 1) && g_pool_compare_valid);
    if (deferred) {
        if (g_pool_demand_pending) g_pool_demand_pending--;
        if (guard) g_pool_guard_bytes += bytes; else g_pool_demand_bytes += bytes;
    }
}
static void pool_sync_deferred(vkpool_t *p, int guard) {
    if (!g_pool_demand_active || !p->shadow || p->sync_epoch == g_pool_sync_epoch) return;
    nvf0_scope diag; vk_f0_begin(&diag, NVF0_POOL_SYNC, p->hi - p->lo);
    uint64_t started = now_ns();
    pool_wrlock(); pool_refresh_deferred(p, guard); pool_unlock();
    g_ns_poolsync += now_ns() - started;
    vk_f0_end(&diag, 0);
}
static void pool_sync_pending(uint64_t lo, uint64_t hi) {
    if (!g_pool_demand_active || !g_pool_demand_pending) return;
    nvf0_scope diag; vk_f0_begin(&diag, NVF0_POOL_SYNC, 0);
    uint64_t started = now_ns();
    pool_wrlock();
    for (int i = 0; i < g_npool; i++) {
        vkpool_t *p = &g_pool[i];
        if (p->lo < hi && lo < p->hi) pool_refresh_deferred(p, 1);
    }
    pool_unlock(); g_ns_poolsync += now_ns() - started;
    vk_f0_end(&diag, 0);
}
static void pool_demand_report(void) {
    if (!dm_mem_diag_on() || !dm_sdk_ounce() || !g_nsubs || g_nsubs % 120) return;
    static uint64_t d0, u0, g0;
    uint64_t deferred = g_pool_deferred_bytes - d0, used = g_pool_demand_bytes - u0, guarded = g_pool_guard_bytes - g0;
    VKLOG("NVN2 pool demand: deferred %.1f MiB, refreshed at use %.1f MiB, refreshed by safety guards %.1f MiB, unused comparison avoided %.1f MiB (last 120 submissions)",
        deferred / 1048576.0, used / 1048576.0, guarded / 1048576.0,
        (deferred > used + guarded ? deferred - used - guarded : 0) / 1048576.0);
    d0 = g_pool_deferred_bytes; u0 = g_pool_demand_bytes; g0 = g_pool_guard_bytes;
}
void nvn_dirty_set_sync_mark(uint64_t gen);
void vk_pools_sync(VkCommandBuffer cb) {
    (void)cb;
    nvn_dirty_set_sync_mark(nvn_dirty_now());   // combined1120: faults from here on are this sync window's (fault-ahead)
    int differential = (pool_sync_mode() & 1) && g_pool_compare_valid;
    pool_wrlock();   // excludes the completion thread while stamps/copies change
    for (int i = 0; i < g_npool; i++) {
        vkpool_t *p = &g_pool[i]; if (!p->shadow) continue;
        // Do not re-enable small-bridge page protection (s28). Only defer an
        // initialized untracked copy; every first binding refreshes the WHOLE
        // pool, since several callers intentionally request only an address.
        if (g_pool_demand_active && p->synced && !p->span && !pool_tracked(p)) {
            g_pool_deferred_bytes += p->hi - p->lo; g_pool_demand_pending++; continue;
        }
        pool_sync_one(p, differential);
    }
    pool_unlock();
    atomic_store(&g_snap_epoch, nvn_dirty_now());   // snapshots from here on are of this sync's content (snap_hook / snap_merge)
    if (!dm_mem_diag_on()) return;
    { static uint64_t ns, said = ~0ull; uint64_t k = __atomic_load_n(&g_ovl_pick, __ATOMIC_RELAXED);   // s10, every 600 syncs when it moved
      if (++ns % 600 == 0 && k != said) { said = k; VKLOG("s10: lookups in memory that a copied pool shares with another, sent to the imported or not yet made one: %llu (copies replaced at a first use: %llu)", (unsigned long long)k, (unsigned long long)g_ovl_alt); } }
    static uint64_t n, last, lastb, lastc, lasts; if (++n % 120 == 0) { VKLOG("copied pools, last 120 submissions: %.1f MB synced, %.1f MB copied back of %.1f MB compared (%.1f MB left: the CPU wrote them after the sync), %llu full copies so far", (g_sync_bytes - last) / 1048576.0, (g_back_bytes - lastb) / 1048576.0, (g_back_cmp - lastc) / 1048576.0, (g_back_skip - lasts) / 1048576.0, (unsigned long long)g_sync_full); last = g_sync_bytes; lastb = g_back_bytes; lastc = g_back_cmp; lasts = g_back_skip;
        if (dm_sdk_ounce()) { static uint64_t cmp0, same0, range0, narrow0, wait0;
        VKLOG("NVN2 pool sync cost: compared %.1f MiB, unchanged %.1f MiB skipped, changed runs %llu; dependency waits narrowed %llu, latest required %llu; invalidation failures %llu",
            (g_sync_cmp - cmp0) / 1048576.0, (g_sync_same - same0) / 1048576.0, (unsigned long long)(g_sync_ranges - range0),
            (unsigned long long)(g_pool_sync_narrow - narrow0), (unsigned long long)(g_pool_sync_fullwait - wait0), (unsigned long long)g_sync_inval_failed);
        cmp0 = g_sync_cmp; same0 = g_sync_same; range0 = g_sync_ranges; narrow0 = g_pool_sync_narrow;
        wait0 = g_pool_sync_fullwait; }
        static uint64_t l0, l1, l2, l3, l4, l5; VKLOG("raw global memory stores, last 120 submissions: %llu write logs (%llu ran out of slots), %llu pages in copied pools, %llu differed and were copied back, %llu left (the CPU wrote them after the sync); draws writing a storage buffer named in uniform memory (not copied back) %llu",
            (unsigned long long)(g_gml_logs - l0), (unsigned long long)(g_gml_full - l1), (unsigned long long)(g_gml_pages - l2), (unsigned long long)(g_gml_back - l3), (unsigned long long)(g_gml_skip - l4), (unsigned long long)(g_sbufu_w - l5));
        l0 = g_gml_logs; l1 = g_gml_full; l2 = g_gml_pages; l3 = g_gml_back; l4 = g_gml_skip; l5 = g_sbufu_w;
        static uint64_t m0, m1, m2, m3, m4; uint64_t tk = atomic_load(&g_snap_taken);
        VKLOG("pages both the CPU and the GPU wrote, last 120 submissions: %llu merged word by word (%llu words from the GPU, %llu words both wrote: the CPU's kept), %llu without a snapshot of the sync (left as the CPU wrote them); %llu snapshots taken",
            (unsigned long long)(g_mg_pages - m0), (unsigned long long)(g_mg_words - m1), (unsigned long long)(g_mg_both - m2), (unsigned long long)(g_mg_none - m3), (unsigned long long)(tk - m4));
        m0 = g_mg_pages; m1 = g_mg_words; m2 = g_mg_both; m3 = g_mg_none; m4 = tk; }
}
// Copied pools after a submission: what the GPU wrote, back into the guest's pages. A pool never synced yet is left alone (its copy holds nothing of the game's).
// A CPU-uncached pool (vk_pool_set_flags) takes back only the ranges the submission's GPU writes covered (sub_gpu_wrote):
// copying 860 MB back after every submission held Unicorn Overlord to a few frames a second
struct vksub; static void pools_copy_back(const struct vksub *s);

// ---------------- submission slots ----------------
// slot12 (OoT 11-21, replaydiag: 6 submissions a frame, so with 6 slots submission k of a frame waited for submission k of the frame before to complete: 4.5-6.6 ms
// a frame of the replay thread waiting while the GPU was busy only 19-22 ms of a 27-31 ms frame). The arrays are sized for 12; DM_VK_NSLOT=<1..12> uses fewer
// (6: as before). Only the slots in use are taken, so their per-slot rings (upload buffers) grow only when used
#define NSLOT 12
// rptfix: 6 in use by default again (11-21 10:2x: with 12 the GPU results reached the game a frame later and OoT flashed white; at 6 no flash, no slower: the slot wait
// was the completion thread, which rptfix lightens). DM_VK_NSLOT=12 to test
static int g_nslot = -1;
static int nslot_on(void) { if (g_nslot < 0) { const char *e = getenv("DM_VK_NSLOT"); int n = e && *e ? atoi(e) : 6; g_nslot = n < 1 ? 1 : n > NSLOT ? NSLOT : n;
    VKLOG("slot12: %d submission slots in use (DM_VK_NSLOT=<1..%d>; 6 as before)", g_nslot, NSLOT); } return g_nslot; }
int vk_nslot_in_use(void) { return nslot_on(); }
#define MAIN_CBS 32   // (allocated as used: DM_VK_PASS_SPLIT cuts inside passes as well)
// GPU time: a timestamp at the start and end of each submission's main command buffer (one queue: their sum is the time the GPU was busy)
static VkQueryPool g_tsq; uint64_t g_gpu_ns;
// gpupart (NPARK 11-27): a timestamp at the top of each part of a submission and at its bottom (parts go to the GPU as the replay ends them): the GPU time inside
// the parts, without the gaps between them where it waits for the CPU (g_gpu_ns spans the whole submission, gaps included). Read at the submission's completion
static VkQueryPool g_ptq; static int g_ptn[NSLOT], g_pt_open[NSLOT]; uint64_t g_gpu_pure_ns, g_gpu_parts;
// spikecap (NPARK 11-29, DK: now and then one frame with 50-70 ms of GPU work, no new pipelines or uploads): a line for a frame whose pure GPU work (the parts'
// timestamps, gaps left out) is over twice the recent mean and over 20 ms: each part's GPU time and where it began in the replay thread's stream (passes,
// draws, dispatches counted from the frame's first part), with the frame before it for comparison. Log only; SNAPRYU_SPIKECAP=0 / DM_VK_SPIKECAP=0 off
enum { SPK_PARTS = 16, SPK_LINES = 300, SPK_MIN_MS = 20 };
typedef struct { uint64_t passes, draws, dispatches; } spike_pos;
typedef struct { uint64_t frame, busy; int n; uint64_t ns[SPK_PARTS]; spike_pos pos[SPK_PARTS]; } spike_frame;
static spike_pos g_spk_pos[NSLOT][MAIN_CBS];   // the replay thread writes a part's start; the completion thread reads it after the submission completed
static spike_frame g_spk, g_spk_prev;   // the completion thread only
static double g_spk_mean;
static void spike_mark(int slot, int part);   // (below, after g_vkst)
// Timestamp counters (ReportCounter TIMESTAMP): each writes a GPU timestamp where it is in the command stream (CQ per slot), and at completion it gets the guest
// clock now less how long before the submission's end the GPU passed it. They used to all get the completion time of their submission: a game timing its GPU
// work between two counters read 0 when both were in one submission and the gap between completions (our CPU replay included) when not. Xenoblade Chronicles 3
// sizes its frame by that time (dynamic resolution): its main pass went between 960x544 and 776x440 every few frames while the camera turned; with GPU times
// the size holds steady
enum { CQ = 64 };
static VkQueryPool g_cq;
// bak130 (12-07, log only): the GPU frame time the game reads. Timestamp reports (counter types 0 / 0x10) are written into the game's memory by the
// completion thread below; per frame (the submission's c->frame) the span from the first to the last one written is the GPU time the game can measure,
// which includes any other work on the queue between them (SnapRYU's LSFG). Totals for SnapRYU (nvn_display.cpp, read through snapryu_t130):
// [0] frames with a span, [1] spans summed (us), [2] frames whose span was over 33.4 ms, [3] timestamp reports written, [4] the game's own GPU time
// (g_gpu_ns, its submissions' first to last GPU timestamp) in us. Completion thread only, except the reads
static uint64_t g130[5], g130_frame = UINT64_MAX, g130_lo, g130_hi;
void snapryu_t130(uint64_t out[5]);
void snapryu_t130(uint64_t out[5]) { for (int i = 0; i < 5; i++) out[i] = __atomic_load_n(&g130[i], __ATOMIC_RELAXED); }
static int b130_diag_on(void) {
    static long gen_seen = -1; static int v = 0;
    long gen = dm_env_gen;
    if (gen != gen_seen) { v = dm_env_bool("DM_VK_BAK_DIAG", 0); gen_seen = gen; }
    return v;
}
static void b130_ts(uint64_t frame, uint64_t ts) {
    if (!b130_diag_on()) return;
    static int once; if (!once++) VKLOG("bak130: the game's timestamp-report span per frame on (log only; SnapRYU prints it on its bak126 freeze lines)");
    if (frame != g130_frame) {
        if (g130_frame != UINT64_MAX && g130_hi > g130_lo) {
            const uint64_t us = nvn_timestamp_to_ns(g130_hi - g130_lo) / 1000;
            __atomic_fetch_add(&g130[0], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g130[1], us, __ATOMIC_RELAXED);
            if (us > 33400) __atomic_fetch_add(&g130[2], 1, __ATOMIC_RELAXED);
        }
        g130_frame = frame; g130_lo = g130_hi = ts;
    }
    if (ts < g130_lo) g130_lo = ts; if (ts > g130_hi) g130_hi = ts;
    __atomic_fetch_add(&g130[3], 1, __ATOMIC_RELAXED);
}
// r50: NVN SAMPLES_PASSED counters as Vulkan occlusion queries (was a fixed 1 << 20: DK's skin SSS read 64x visibility, skin glowed red). After a reset every
// pass with draws gets one query, begun at its first draw and ended at the pass end, a report or a reset; the completion thread sums them per reset (epoch)
enum { OQ = 4096 };   // r50b: 512 overflowed once in DK (a submission with more counted passes)
static VkQueryPool g_oq; static VkQueryControlFlags g_oq_flags;
static int g_oq_counting, g_oq_active = -1; static uint32_t g_oq_epoch, g_oq_lost_ep = ~0u;   // replay thread
int g_occdiag, g_occ2;
enum { OQ_S1SPAN = 0x7fffffff };
static void occ_sub_begin(void); static void occ2_span_end(void); static void occd_ovf(void);
static _Thread_local uint64_t g_occ2_slo, g_occ2_shi;
static _Thread_local int g_occ2_act = -1; static _Thread_local VkCommandBuffer g_occ2_cb;
static void occ2_report(uint64_t addr); static void occ2_reset(void); static void occ2_bound(void); static int occ2_counting(void);
static void occ2_resolve(int why); static void occ2_dropped(void); enum { O2R_PASS, O2R_PART, O2R_SUB, O2R_FORCED, O2R_JOIN, O2R_READ, O2R_N };
static void occ2_opp(int why); static int occ2_unres_in(uint64_t a, uint64_t n);
enum { RQ_HALF = 0x40000000u, POST_HALF = 9 };
#define SCRATCH_BLOCK (8u << 20)
typedef struct { VkBuffer b; VkDeviceMemory m; uint8_t *p; VkDeviceSize size, used; } scratch_blk;
typedef struct { int kind; void *a; void *b; } dfree_t;   // 0 buffer+memory, 1 image+memory, 2 view
typedef struct { int kind; volatile uint32_t *val; uint32_t mode, v; uint64_t addr; uint32_t type; int q; uint32_t wseq; uint64_t key, kf, key2;
                 uint64_t s1lo, s1hi; uint32_t pf; uint8_t s1, od; } post_op;   // q: a timestamp counter's query in g_cq, or -1
enum { POST_EXPOSURE_METER = 6 };
enum { GW_SUB = 256, GW_EXACT = 64 };
struct vksub {
    uint64_t content_sub; // F2 independent observation identity, copied into completion records
    VkCommandPool pool; VkCommandBuffer up, main; int up_used;
    nvf0_submission f0;   // observation; never used for replay or lifetime decisions
    VkCommandBuffer mains[MAIN_CBS]; int nmain_alloc, nmain_used, cb_err;
    VkCommandBuffer ups[MAIN_CBS]; int nup_alloc, nup_used; int nmain_sent;   // upload command buffers in order (one per part sent early), main buffers already submitted   // the submission's main command buffers in order (vk_cmd_split); main = the one being recorded
    uint64_t fence;   // the fence this slot last committed with (0 = never)
    int queries_initialized; // unused queries stay reset across reuse of this slot
    uint32_t pass_queries_written;
    int ncq;          // timestamp counter queries used in this submission (g_cq)
    int noq;          // occlusion queries used in this submission (g_oq)
    scratch_blk *blk; int nblk, capblk;
    uint64_t scr_peak; uint32_t scr_age;   // NVN2 scratch_trim: the most this slot used in its recent recycles, recycles since it was set
    VkDescriptorPool *dp; int ndp, capdp, dp_cur;
    uint32_t dp_used[9], dp_sets; int dp_counted; int no_ts;   // what pool dp_cur has given out (vk_alloc_set)
    dfree_t *df; int ndf, capdf;
    post_op *post; int npost, cappost;
    struct { uint64_t lo, hi; } gw[GW_SUB]; int ngw;
    struct { uint64_t lo, hi; uint32_t pgen; } gw_exact[GW_EXACT]; uint32_t post_gen;
    uint64_t gw_bm[4]; int gw_mru[4];   // O(1) 1 MiB bloom bitmap + 4-slot MRU for sub_gpu_wrote / vk_sub_gw_overlaps
    struct { uint64_t lo, hi; uint32_t seq; } *wr; int nwr, capwr, wr_over; uint32_t wseq;   // combined1120: this submission's GPU writes in command order (counter/event reports land before later ones)
    const uint32_t **gml; int ngml, capgml;   // raw global memory: the write logs of this submission's draws and dispatches (vk_gml_note), read by pools_copy_back   // GPU writes into pool memory in this submission (sub_gpu_wrote), for pools_copy_back: nearby ones merged, and once full each joins the nearest
};
static vksub_t g_slot[NSLOT]; static int g_cur = -1; uint64_t g_cmd_gen;   // g_cmd_gen: main command buffers begun (gfx_vk_exec.c bind cache)
static void pool_sync_host_barrier(const vksub_t *s, VkCommandBuffer cb, int final) {
    int unknown = s->ngml || g_sbufu_w != g_pool_unknown_write_start || g_gmem_sub == g_nsubs;
    if (!unknown && !s->ngw) return;
    pool_rdlock();
    const int imported = g_zc_bytes != 0;
    pool_unlock();
    if (imported) {
        // Guest aliases may reach the same imported pages through different VkBuffers.
        // Publish device writes before the host observes completion, including a sent
        // part whose final command buffer is later rejected. No queue wait is needed here.
        VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &host, 0, NULL, 0, NULL);
        return;
    }
    if (!final || !(pool_sync_mode() & 1)) return;
    VkBufferMemoryBarrier barriers[64]; uint32_t count = 0;
    pool_rdlock();
    for (int i = 0; i < g_npool; i++) {
        const vkpool_t *p = &g_pool[i]; if (!p->shadow) continue;
        int written = unknown;
        for (int k = 0; !written && k < s->ngw; k++) written = s->gw[k].lo < p->hi && p->lo < s->gw[k].hi;
        if (!written) continue;
        barriers[count++] = (VkBufferMemoryBarrier){VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            p->buf, 0, VK_WHOLE_SIZE};
        if (count == 64) {
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, count, barriers, 0, NULL);
            count = 0;
        }
    }
    if (count) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, count, barriers, 0, NULL);
    pool_unlock();
}
// Windows: every pool takes back only the ranges its submission's GPU writes covered (sub_gpu_wrote: copies, fills, texture → buffer copies, transform feedback,
// storage buffers of dispatches, storage buffers and storage texel buffers a draw's shader writes), and of those only the 4 KB pages that differ from the guest's:
// the guest's pages are write-protected by the dirty tracking, so a page written back costs a fault and is copied again at the next sync. Copying every
// whole pool back after each submission held DK (about 1.2 GB of copied pools: Turnip on Windows has no VK_EXT_external_memory_host) to 7-8 s a frame with
// 1 ms of GPU work. DM_VK_COPYBACK_FULL=1: the whole pool as before (CPU-uncached pools still by range)
// Raw global memory's stores (vk_gmem_map) land in the copied pools' GPU copies at addresses only the GPU knew: each shader that makes them also puts every guest page it
// wrote in a write log (dmsh_abi.h DMSH_GMEM_LOG_*; Ryujinx GlobalToStorage.TryGenerateRawStorageOp, nvn_mtl.m gml_read reads the same logs), and those pages come back
// like the other GPU writes. Not copied back, the guest kept its old bytes there, and the next sync of a block the CPU wrote put them over the GPU's (DK, 11-04: holes in
// the cave's walls). A log that ran out of slots is counted (its other pages are not known). Under g_pool_mu's read lock; the completion thread alone
static int u64_cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
// s25: a page the copy-back writes into the game's memory is made writable and stamped first (dm_guest_write_prepare, as every host write), instead of
// being written while nvn_dirty may hold it read-only. Since s23 its protection really applies (the game's view is no longer an imported, locked range), and
// the completion thread's write faulted: run 30 (Xenoblade 3, 11-12) crashed in this memcpy, the fault not taken by SnapRYU's handler
void dm_guest_write_prepare(void *addr, size_t len);
static void gml_copy_back(const struct vksub *s) {
    enum { SLOTS = 1 << DMSH_GMEM_LOG_LOG2, PG = 4096 };
    static uint64_t *pg; static size_t cap; size_t n = 0;
    for (int i = 0; i < s->ngml; i++) { const uint32_t *w = s->gml[i]; g_gml_logs++; g_gml_full += w[0] != 0;
        for (int k = 1; k <= SLOTS; k++) if (w[k]) { if (n == cap) { cap = cap ? 2 * cap : 4096; pg = realloc(pg, cap * sizeof *pg); } pg[n++] = w[k]; } }
    if (!n) return;
    qsort(pg, n, sizeof *pg, u64_cmp);
    for (size_t i = 0; i < n; i++) { if (i && pg[i] == pg[i - 1]) continue;
        uint64_t a = pg[i] << 12; const vkpool_t *p = NULL;
        int lo = 0, hi = g_npool;   // the pool by lo that starts at or below a (vk_pool_of's search, under the lock held here)
        while (lo < hi) { int m = (lo + hi) / 2; if (g_pool[g_pool_ord[m]].lo <= a) lo = m + 1; else hi = m; }
        if (lo > 0 && a + PG <= g_pool[g_pool_ord[lo - 1]].hi) p = &g_pool[g_pool_ord[lo - 1]];
        if (!p || !p->shadow || !p->synced) continue;
        g_gml_pages++;
        shadow_range((vkpool_t *)p, a - p->lo, PG, 1);
        if (p->span && nvn_dirty_since_span(p->span, (const void *)(uintptr_t)a, PG, p->stamp)) { if (!snap_merge(p, a, a + PG)) g_gml_skip++; continue; }   // as pools_copy_back's pages
        const uint8_t *src = p->shadow + (a - p->lo);
        if (memcmp((const void *)(uintptr_t)a, src, PG)) { dm_guest_write_prepare((void *)(uintptr_t)a, PG); memcpy((void *)(uintptr_t)a, src, PG); g_gml_back++; g_back_bytes += PG; } }
}
static int copyback_full(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_COPYBACK_FULL", 0); return v; }
static void pools_copy_back(const struct vksub *s) {
    const int full = copyback_full();
    enum { PG = 4096 };
    pool_rdlock();
    for (int i = 0; i < g_npool; i++) { vkpool_t *p = &g_pool[i]; if (!p->shadow || !p->synced) continue;
        if (full && !(p->flags & 0x2)) { shadow_range(p, 0, p->hi - p->lo, 1); dm_guest_write_prepare((void *)(uintptr_t)p->lo, p->hi - p->lo); memcpy((void *)(uintptr_t)p->lo, p->shadow, p->hi - p->lo); g_back_bytes += p->hi - p->lo; continue; }
        for (int k = 0; k < s->ngw; k++) { uint64_t lo = s->gw[k].lo > p->lo ? s->gw[k].lo : p->lo, hi = s->gw[k].hi < p->hi ? s->gw[k].hi : p->hi;
            if (lo >= hi) continue;
            shadow_range(p, lo - p->lo, hi - lo, 1); g_back_cmp += hi - lo;
            for (uint64_t a = lo; a < hi; ) { uint64_t e = (a & ~(uint64_t)(PG - 1)) + PG; if (e > hi) e = hi;
                const uint8_t *src = p->shadow + (a - p->lo);
                // A page the CPU wrote after this submission's sync holds newer bytes than the copy: left as it is. This runs on the completion thread while the game goes on;
                // copying the page back put old bytes over the game's new ones (DK, 11-04: command records written after the sync came back as old records, floats and zeros,
                // and the replay CALLed garbage). The next sync (vk_pools_sync waits for this copy-back) is the latest one, so p->stamp is this submission's
                if (p->span && nvn_dirty_since_span(p->span, (const void *)(uintptr_t)a, e - a, p->stamp)) { if (!snap_merge(p, a, e)) g_back_skip += e - a; a = e; continue; }
                if (memcmp((const void *)(uintptr_t)a, src, e - a)) { dm_guest_write_prepare((void *)(uintptr_t)a, e - a); memcpy((void *)(uintptr_t)a, src, e - a); g_back_bytes += e - a; }
                a = e; } } }
    if (!full) gml_copy_back(s);
    pool_unlock();
}
static VkCommandBuffer g_slot_main_cb(void) { return g_slot[g_cur].main; }
// DM_VK_PASS_TIMES=1: a timestamp before and after every render pass (the replay's per-frame line then lists the passes that cost the most GPU time)
enum { PASSQ = 512 };   // passes (and, 11-04 r22, dispatches) timed per submission; 128 ran out in DK gameplay
static VkQueryPool g_pq;
static int g_pass_times_requested;
int vk_pass_times_active(void) { return g_pq != VK_NULL_HANDLE; }
#define VK_TS_DISPATCH 0xC0FFEEu   // pass_meta.fmt of a timed dispatch (gfx_vk_exec.c dispatch): w, h = its group counts, draws = the low 32 bits of the shader key
#define VK_TS_OCC2 0x0CC2u
static uint64_t g_o2_gpu_ns, g_o2_gpu_n;
static void occd_present(void);
static void o3f_present(void);
typedef struct { uint32_t w, h, fmt, draws, fidx; } pass_meta;   // fidx: the pass's place in its frame (submissions are cut every DM_VK_CB_DRAWS draws)
enum { FPASSQ = 1024 }; static int g_fpass;   // passes of the frame so far
static uint64_t g_r138_nf;   // completed frames with NVN submissions
void vk_pass_frame(void) {
#if defined(DM_SNAPRYU)
    if (atomic_load_explicit(&g_oot_phase, memory_order_acquire) == OOT_LOAD) {
        oot_poll_imports();
    } else if (atomic_load_explicit(&g_load_images.available, memory_order_acquire)) {
        oot_release_images();
    }
#endif
    g_fpass = 0; if (g_occdiag) occd_present(); if (g_occ2 >= 2) { occ2_bound(); o3f_present(); } }   // a present: the next pass is the frame's first
static pass_meta g_pmeta[NSLOT][PASSQ]; static int g_npass[NSLOT];
static double g_pacc[FPASSQ]; static uint32_t g_pcnt[FPASSQ]; static pass_meta g_plast[FPASSQ]; static int g_pmax;
// r138 (diagnostic, DM_VK_PASS_TIMES): the timed passes grouped by what they are, not by their place in the frame (the frame's pass list changes, so one place mixed
// different passes): size, format and draw count 0 / 1 / 2-99 / 100-999 / 1000+; dispatches by shader key and group counts. Every report prints all groups with GPU ms
// and passes per frame, and the GPU time of the submissions outside the timed passes
typedef struct { uint32_t w, h, fmt, b, key; double ms; uint64_t n, dr; } r138_grp;
enum { R138N = 1024 };
static r138_grp g_r138[R138N]; static int g_r138_full; static uint64_t g_r138_gpu0, g_r138_nf0;
static void r138_add(const pass_meta *m, double ms) {
    int dsp = m->fmt == VK_TS_DISPATCH; uint32_t d = dsp ? 0 : m->draws & 0xffff, b = dsp ? 0 : d == 0 ? 0 : d == 1 ? 1 : d < 100 ? 2 : d < 1000 ? 3 : 4, key = dsp ? m->draws : 0;
    uint32_t hs = ((m->w * 73856093u) ^ (m->h * 19349663u) ^ (m->fmt * 83492791u) ^ (b * 2654435761u) ^ key) & (R138N - 1);
    for (int i = 0; i < R138N; i++, hs = (hs + 1) & (R138N - 1)) { r138_grp *g = &g_r138[hs];
        if (g->n && g->w == m->w && g->h == m->h && g->fmt == m->fmt && g->b == b && g->key == key) { g->ms += ms; g->n++; g->dr += d; return; }
        if (!g->n) { g->w = m->w; g->h = m->h; g->fmt = m->fmt; g->b = b; g->key = key; g->ms = ms; g->n = 1; g->dr = d; return; } }
    g_r138_full++;
}
static void r138_report(void) {
    uint64_t nf = g_r138_nf - g_r138_nf0; if (!nf) return;
    static int ix[R138N]; int n = 0; double tot = 0;
    for (int i = 0; i < R138N; i++) if (g_r138[i].n) { int j = n++; while (j > 0 && g_r138[ix[j - 1]].ms < g_r138[i].ms) { ix[j] = ix[j - 1]; j--; } ix[j] = i; tot += g_r138[i].ms; }
    double busy = (double)(g_gpu_ns - g_r138_gpu0) / 1e6 / (double)nf;
    VKLOG("r138: pass groups (last %llu completed frames, per frame): %d groups, %.2f ms in timed passes, GPU busy %.2f ms, outside timed passes %.2f ms%s", (unsigned long long)nf, n, tot / (double)nf, busy,
          busy - tot / (double)nf, g_r138_full ? " (group table full: some passes not counted)" : "");
    static const char *bn[5] = {"0", "1", "2-99", "100-999", "1000+"};
    for (int k = 0; k < n; k++) { const r138_grp *g = &g_r138[ix[k]];
        if (g->fmt == VK_TS_DISPATCH) VKLOG("r138:   %6.2f ms %6.2f a frame: dispatch ..%08x, %ux%u groups", g->ms / (double)nf, (double)g->n / (double)nf, g->key, g->w, g->h);
        else if (g->fmt == 0x4f4f5401u || g->fmt == 0x4f4f5402u)
            VKLOG("r138:   %6.3f ms %6.2f a frame: OoT atomic %s", g->ms / (double)nf, (double)g->n / (double)nf,
                  g->fmt == 0x4f4f5401u ? "copy" : "merge");
        else if (g->fmt == VK_TS_OCC2) VKLOG("r138:   %6.3f ms %6.2f a frame: occlusion resolve points (occ-s3fast)", g->ms / (double)nf, (double)g->n / (double)nf);
        else VKLOG("r138:   %6.2f ms %6.2f a frame: %ux%u fmt %u, draws %s (%.0f on average)", g->ms / (double)nf, (double)g->n / (double)nf, g->w, g->h, g->fmt, bn[g->b], (double)g->dr / (double)g->n); }
    memset(g_r138, 0, sizeof g_r138); g_r138_full = 0; g_r138_gpu0 = g_gpu_ns; g_r138_nf0 = g_r138_nf;
}   // by the pass's place in its frame (the completion thread adds)
static int pass_times_on(void) { return vk_pass_times_active(); }
void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws) {
    if (!pass_times_on() || g_cur < 0) return; int *n = &g_npass[g_cur]; if (*n >= PASSQ) return;
    const uint32_t query = (uint32_t)(*n * 2 + end);
    vkCmdWriteTimestamp(g_slot_main_cb(), end ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_pq, (uint32_t)g_cur * PASSQ * 2 + query);
    g_slot[g_cur].pass_queries_written = query + 1;
    if (end) { g_pmeta[g_cur][*n] = (pass_meta){w, h, fmt, draws, (uint32_t)(g_fpass < FPASSQ - 1 ? g_fpass : FPASSQ - 1)}; (*n)++; g_fpass++; }
}
void vk_pass_report(void) {   // the most expensive passes since the last report, then the counters start again
    if (!pass_times_on()) return;
    r138_report();   // r138
    static int idx[FPASSQ]; int m = g_pmax; for (int i = 0; i < m; i++) idx[i] = i;
    for (int i = 0; i < m; i++) for (int j = i + 1; j < m; j++) if (g_pcnt[idx[j]] && (!g_pcnt[idx[i]] || g_pacc[idx[j]] / g_pcnt[idx[j]] > g_pacc[idx[i]] / g_pcnt[idx[i]])) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    double tot = 0, tcs = 0; int ncs = 0; for (int i = 0; i < m; i++) if (g_pcnt[i]) { tot += g_pacc[i] / g_pcnt[i]; if (g_plast[i].fmt == VK_TS_DISPATCH) { tcs += g_pacc[i] / g_pcnt[i]; ncs++; } }
    char b[1600]; int o = snprintf(b, sizeof b, "passes by GPU time (%d passes, %.2f ms in passes per frame; of them %d dispatches, %.2f ms):", m, tot, ncs, tcs);
    for (int i = 0; i < m && i < 12 && o < (int)sizeof b - 80; i++) { int k = idx[i]; if (!g_pcnt[k]) continue;
        if (g_plast[k].fmt == VK_TS_DISPATCH) { o += snprintf(b + o, sizeof b - (size_t)o, " #%d %.2f ms (dispatch ..%08x, %ux%u groups);", k, g_pacc[k] / g_pcnt[k], g_plast[k].draws, g_plast[k].w, g_plast[k].h); continue; }
        o += snprintf(b + o, sizeof b - (size_t)o, " #%d %.2f ms (%ux%u fmt %u, %u draws over %u px wide);", k, g_pacc[k] / g_pcnt[k], g_plast[k].w, g_plast[k].h, g_plast[k].fmt, g_plast[k].draws & 0xffff, g_plast[k].draws >> 16); }
    { extern uint64_t g_nvn_discards[2]; static uint64_t pd0, pd1;
      uint64_t color = __atomic_load_n(&g_nvn_discards[0], __ATOMIC_RELAXED);
      uint64_t depth = __atomic_load_n(&g_nvn_discards[1], __ATOMIC_RELAXED);
      o += snprintf(b + o, sizeof b - (size_t)o, " discards since: colour %llu, depth %llu", (unsigned long long)(color - pd0), (unsigned long long)(depth - pd1));
      pd0 = color; pd1 = depth; }
    VKLOG("%s", b);
    memset(g_pacc, 0, sizeof g_pacc); memset(g_pcnt, 0, sizeof g_pcnt); g_pmax = 0;
}
// one submission at a time: the game's (hle_nvn.c holds its own lock around them) and the backend's own (texel readback, present)
static nvnr_gate g_sub_lock = NVNR_GATE_INITIALIZER;
static _Thread_local int g_sub_owned;
static uint64_t g_fence;   // fence of the last commit
static VkSemaphore g_timeline;
static pthread_mutex_t g_done_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_done;
static uint64_t g_cur_frame;
// F0 milestones are observed lower bounds, not synchronization primitives.
static _Atomic int g_f0_on = -1;
static _Atomic uint64_t g_f0_ids, g_f0_errors, g_f0_scope_drops;
static _Atomic uint64_t g_f0_submitted, g_f0_gpu_observed, g_f0_present_done;
static __thread nvf0_submission *g_f0_sub;
static __thread nvf0_scope *g_f0_scope;
typedef struct { _Atomic uint64_t calls, ns, self, max, slow, failed; } f0_cost;
static f0_cost g_f0_cost[NVF0_KIND_COUNT];
static const char *const g_f0_names[NVF0_KIND_COUNT] = {
    "slot-wait", "pool-wait", "pool-sync", "trim", "save-or-release", "restore",
    "image-allocation", "archive-transfer", "gpu-wait", "copyback", "mirror", "completion"
};
static void f0_max(_Atomic uint64_t *dst, uint64_t value) {
    uint64_t old = atomic_load_explicit(dst, memory_order_relaxed);
    while (old < value && !atomic_compare_exchange_weak_explicit(dst, &old, value, memory_order_relaxed, memory_order_relaxed)) {}
}
int vk_f0_enabled(void) {
    if (!dm_sdk_ounce()) return 0;
    int on = atomic_load_explicit(&g_f0_on, memory_order_relaxed);
    if (on < 0) {
        int wanted = dm_env_bool("DM_VK_FOUNDATION_F0", dm_mem_diag_on());
        if (atomic_compare_exchange_strong(&g_f0_on, &on, wanted)) {
            on = wanted;
            if (on) VKLOG("NVN2 F0 diagnostics: on, schema 1; policy unchanged; DM_VK_FOUNDATION_F0=0 disables; cumulative timings, self excludes instrumented children only");
        }
    }
    return on;
}
static nvf0_submission f0_submission(void) {
    nvf0_submission s = {0};
    if (vk_f0_enabled()) { s.id = atomic_fetch_add(&g_f0_ids, 1) + 1; s.frame = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED); }
    return s;
}
void vk_f0_begin(nvf0_scope *s, uint32_t kind, uint64_t bytes) {
    memset(s, 0, sizeof *s);
    if (!vk_f0_enabled()) return;
    uint64_t id = atomic_fetch_add(&g_f0_ids, 1) + 1;
    if (!nvf0_enter(s, &g_f0_scope, id, kind, now_ns(), g_f0_sub ? g_f0_sub->id : 0,
                   g_f0_sub && g_f0_sub->id ? g_f0_sub->frame : __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED), bytes)) atomic_fetch_add(&g_f0_scope_drops, 1);
}
void vk_f0_end(nvf0_scope *s, int32_t result) {
    if (!s->id) return;
    if (!nvf0_leave(s, &g_f0_scope, now_ns())) { atomic_fetch_add(&g_f0_scope_drops, 1); return; }
    f0_cost *c = &g_f0_cost[s->kind];
    atomic_fetch_add(&c->calls, 1); atomic_fetch_add(&c->ns, s->elapsed); atomic_fetch_add(&c->self, s->self_ns); f0_max(&c->max, s->elapsed);
    uint64_t slow = 0, failed = 0;
    if (s->elapsed >= 50000000ull) slow = atomic_fetch_add(&c->slow, 1) + 1;
    if (result != 0) failed = atomic_fetch_add(&c->failed, 1) + 1;
    uint64_t n = failed ? failed : slow;
    if (n && (n <= 24 || !(n & (n - 1))))
        VKLOG("NVN2 F0 span: op=%llu parent=%llu sub=%llu frame=%llu kind=%s bytes=%llu status=%d inclusive_ms=%.3f self_ms=%.3f children_ms=%.3f slow=%llu failed=%llu",
            (unsigned long long)s->id, (unsigned long long)s->parent, (unsigned long long)s->submission, (unsigned long long)s->frame,
            g_f0_names[s->kind], (unsigned long long)s->bytes, result, s->elapsed / 1e6, s->self_ns / 1e6, s->child_ns / 1e6,
            (unsigned long long)slow, (unsigned long long)failed);
}
VkResult vk_f0_result(VkResult result, const char *site, uint32_t part) {
#if defined(DM_SNAPRYU)
    nvnc_error(part, result);
#endif
    if (result == VK_ERROR_DEVICE_LOST) { void vk_ck_report(void); vk_ck_report(); }   // gpuck: the queue's last checkpoints (gfx_vk_exec.c)
    if (result >= 0 || !vk_f0_enabled()) return result;
    uint64_t event = atomic_fetch_add(&g_f0_errors, 1) + 1;
    nvf0_error(g_f0_sub, result, site, part, event);
    if (event <= 64 || !(event & (event - 1)))
        VKLOG("[RED] NVN2 F0 failure: event=%llu sub=%llu frame=%llu call=%s part=%u result=%d first_result=%d first_part=%u accepted_parts=%u accepted_last=%u submitted_fence=%llu gpu_observed=%llu cpu_completed=%llu present_done_ticket=%llu",
            (unsigned long long)event, (unsigned long long)(g_f0_sub ? g_f0_sub->id : 0),
            (unsigned long long)(g_f0_sub ? g_f0_sub->frame : __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED)), site, part, result,
            g_f0_sub ? g_f0_sub->first_result : result, g_f0_sub ? g_f0_sub->first_part : part,
            g_f0_sub ? g_f0_sub->accepted_parts : 0, g_f0_sub ? g_f0_sub->accepted_last_part : 0,
            (unsigned long long)atomic_load(&g_f0_submitted), (unsigned long long)atomic_load(&g_f0_gpu_observed),
            (unsigned long long)vk_fence_done(), (unsigned long long)atomic_load(&g_f0_present_done));
    return result;   // exact driver result; callers keep their existing decisions
}
void vk_f0_present_done(uint64_t ticket) { if (vk_f0_enabled()) f0_max(&g_f0_present_done, ticket); }
void vk_f0_report(void) {
#if defined(DM_SNAPRYU)
    if (nvnc_active()) {
        nvnc_stats c; nvnc_get_stats(&c);
#define NC(x) (unsigned long long)c.x
        VKLOG("NVN2 F2 events: queued=%llu consumed=%llu backlog=%llu lost=%llu unknown_epoch=%llu metadata=%llu drain_ms=%.3f max_ms=%.3f bounded=%llu",
            NC(queued),NC(consumed),NC(backlog),NC(dropped),NC(unknown_epoch),NC(metadata_bytes),c.drain_ns/1e6,c.drain_max_ns/1e6,NC(bounded_yields));
        VKLOG("NVN2 F2 ranges: raw=%llu coalesced=%llu pending=%llu passes=%llu range_lost=%llu lifecycle_lost=%llu; tails continued, not discarded",
            NC(range_raw), NC(range_coalesced), NC(range_pending), NC(range_passes), NC(range_dropped), NC(queue_dropped));
        VKLOG("NVN2 F2 sources: cpu=%llu faults=%llu flush=%llu gpu_writeback=%llu cpu_bytes=%llu writeback_bytes=%llu device_bytes=%llu unresolved_bytes=%llu aliases=%llu",
            NC(cpu_events),NC(fault_events),NC(flush_events),NC(writebacks),NC(cpu_bytes),NC(writeback_bytes),NC(device_bytes),NC(unresolved_bytes),NC(alias_hits));
        VKLOG("NVN2 F2 records: pools=%llu images=%llu regions=%llu observed_cpu=%llu observed_gpu=%llu observed_mixed=%llu; authority=Unknown NCE_actual_store_exclusion=0",
            NC(pools),NC(images),NC(regions),NC(observed_cpu_regions),NC(observed_gpu_regions),NC(observed_mixed_regions));
        VKLOG("NVN2 F2 execution: intents=%llu accepted=%llu rejected=%llu gpu_done=%llu cpu_done=%llu first_error=%d sub=%llu part=%llu",
            NC(intents),NC(accepted_intents),NC(rejected_intents),NC(gpu_completed),NC(cpu_completed),c.first_error,NC(first_error_sub),NC(first_error_part));
        VKLOG("NVN2 F2 uploads: cpu_source_intents=%llu; transport does not increment cpu_gen or prove guest-source validity", NC(upload_intents));
        VKLOG("NVN2 F2 protection: checks=%llu pool_written=%llu bytes=%llu no_image_intent=%llu proven_false=0; repeated observations, not unique reclaimable bytes",
            NC(pool_protected_checks),NC(pool_protected_true),NC(pool_protected_bytes),NC(no_image_write_checks));
        VKLOG("NVN2 F2 unknown: reasons=%#llx unsupported=%llu; mapping/order/coverage uncertainty never authorizes reclamation",
            NC(unknown_reasons),NC(unsupported_events));
#undef NC
    }
#endif
    if (!vk_f0_enabled()) return;
    VKLOG("NVN2 F0 progress: submitted_fence=%llu gpu_observed=%llu cpu_completed=%llu present_done_ticket=%llu errors=%llu scope_drops=%llu; present tickets are a separate domain",
        (unsigned long long)atomic_load(&g_f0_submitted), (unsigned long long)atomic_load(&g_f0_gpu_observed),
        (unsigned long long)vk_fence_done(), (unsigned long long)atomic_load(&g_f0_present_done),
        (unsigned long long)atomic_load(&g_f0_errors), (unsigned long long)atomic_load(&g_f0_scope_drops));
    for (int i = 0; i < NVF0_KIND_COUNT; i++) {
        f0_cost *c = &g_f0_cost[i]; uint64_t calls = atomic_load(&c->calls); if (!calls) continue;
        VKLOG("NVN2 F0 cost: kind=%s calls=%llu inclusive_ms=%.3f self_ms=%.3f max_ms=%.3f slow=%llu failed=%llu (cumulative, inclusive overlaps parents)",
            g_f0_names[i], (unsigned long long)calls, atomic_load(&c->ns) / 1e6, atomic_load(&c->self) / 1e6,
            atomic_load(&c->max) / 1e6, (unsigned long long)atomic_load(&c->slow), (unsigned long long)atomic_load(&c->failed));
    }
}
// ---------------- s56: GPU -> guest write-back of render targets ----------------
// (lane A, 2026-11-13; the Mac's rt_mirror: nvn_mtl.m rt_mirror_add / mirror_readback / mirror_rb_land, nvn-objects.md.) Tears of the Kingdom bakes its terrain tiles
// (260x260 RG8, 9 levels, MINIMAL_LAYOUT, a CPU-cached pool) by rendering into them; here the result lived only in the VkImage and the pool memory stayed 0, and the
// game later moves the tiles with memcpy and re-creates the textures at the new address, which took their contents from that memory: giant black tiles.
// At the end of a pass (gfx_vk_exec.c s56_pass_end) each colour attachment that qualifies (vk_s56_mirror: 2D or 2D array, one sample, an uncompressed colour format
// nvn_tex_mirror_b2t writes, not COMPRESSIBLE / LINEAR / LINEAR_RENDER_TARGET / IMAGE / DISPLAY / VIDEO_DECODE / SPARSE, a pool with CPU access, not on the packaged
// path, at most 8 MB) has the level and layers it drew copied into a host-visible staging buffer (kept for reuse, s56_buf_get) in the same submission. The submission's
// fence seals the pending mirrors (s56_seal, mtl_sub_commit). The completion thread lands them (s56_land: nvn_tex_mirror_b2t swizzles into the storage, unprotecting and
// stamping it) right after the GPU passed that fence and before the fence is published (g_done) and before the submission's event and counter writes: whatever tells
// the guest that the work finished (nvnSyncWait, nvnQueueFinish, an acquire, an event or report value) comes after the landing, and nothing waits for a fence here.
// Within one submission a newer mirror whose range covers an older one replaces it (the last drawing of a range wins); across submissions they land in order.
// The dirty tracker's view of CPU writes between the pass and its completion is counted (on the hardware the GPU's write lands after such a write too);
// DM_VK_S56_CPU_DROP=1 drops such a mirror instead. A range no longer tracked at landing (its pool finalized) is not written.
// Switch: profile key 3 (dm_profile_key, nvnh_rt.c): DM_VK_S56=0/1, else the title's default (Tears of the Kingdom on, every other title off). Off, none of this runs
typedef struct { VkBuffer b; VkDeviceMemory m; uint8_t *p; VkDeviceSize size; int coh; } s56_buf;
typedef struct { tex_t t; unsigned level, layer0, n; uint32_t w, h; size_t row, img; uint64_t lo, hi, stamp, ticket; s56_buf buf; int lin; size_t stride; } s56_mir;   // z4: lin, stride   // ticket 0: its submission is still being recorded
enum { S56_FLAGS, S56_TARGET, S56_MSAA, S56_FORMAT, S56_POOL, S56_PACKAGED, S56_RANGE, S56_SIZE, S56_ALLOC, S56_NREASON };
static const char *const g_s56_why[S56_NREASON] = {"texture flags", "target", "multisampled", "format", "pool", "packaged", "level/layer/shape", "over 8 MB", "staging buffer"};
static pthread_mutex_t g_s56_mu = PTHREAD_MUTEX_INITIALIZER;   // the pending list and the kept staging buffers; never held while waiting for a fence
static s56_mir *g_s56_q; static int g_s56_n, g_s56_cap;
static s56_buf g_s56_keep[16]; static int g_s56_nkeep; static VkDeviceSize g_s56_keep_bytes;
static _Atomic uint64_t g_s56_alias, g_s56_normal, g_s56_land_max;   // s56b
static _Atomic uint64_t g_s56_mirrors, g_s56_bytes, g_s56_landed, g_s56_land_ns, g_s56_super, g_s56_failed, g_s56_gone, g_s56_cpu, g_s56_cpu_dropped, g_s56_dropsub, g_s56_skip[S56_NREASON];
static int s56_on(void) { return dm_profile_key(3); }
// s70 (apply_s70.py): DM_VK_S56_IMG=1 lets s56 mirror IMAGE / COMPRESSIBLE targets up to DM_VK_S56_IMG_MAX (default 512) in width and height (XC3 save thumbnails)
static _Atomic uint64_t g_s70_img, g_s70_bytes;
static uint64_t g_s70_key[32]; static _Atomic uint64_t g_s70_kn[32], g_s70_kb[32]; static _Atomic int g_s70_nk;   // s70b: mirrors and bytes per (w, h, format)
static int s70_max(void) { static int v = -1; if (v < 0) { const char *m = getenv("DM_VK_S56_IMG_MAX");
#if defined(DM_SNAPRYU)
    const int on = nvnh_opt(NVNH_OPT_S56_IMG_WB) != 0;
    v = on ? (m && *m && atoi(m) > 0 ? atoi(m) : 512) : 0;
    VKLOG("s70: s56 for IMAGE targets, and IMAGE|COMPRESSIBLE ones not drawn steadily (s70c/s70d), %s (policy s56_img_wb=%d, max %d)", v ? "on" : "off", on, v);
#else
    extern int dm_title_default_key(int key); const char *e = getenv("DM_VK_S56_IMG");
    const int td = dm_title_default_key(7), on = e && *e ? atoi(e) != 0 : td > 0;
    v = on ? (m && *m && atoi(m) > 0 ? atoi(m) : 512) : 0;
    VKLOG("s70: s56 for IMAGE targets, and IMAGE|COMPRESSIBLE ones not drawn steadily (s70c/s70d), %s (DM_VK_S56_IMG %s, max %d)", v ? "on" : "off",
          e && *e ? "from the environment" : td >= 0 ? "the title's default" : "unset, off", v);
#endif
    } return v; }
// s70c: per storage address, the last frame (present) a target was drawn and its run of consecutive frames; first-case logging per address
typedef struct { const void *mem; uint64_t last; uint32_t hist; uint8_t logged; } s70c_ent;   // s70d: hist bit i = drawn in frame last - i
static s70c_ent g_s70c[2048]; static _Atomic uint64_t g_s70c_steady;
static int s70d_hits(int n) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_S56_IMG_STEADY_HITS"); v = e && *e && atoi(e) > 0 ? atoi(e) : 3; } return v < n ? v : n; }
static int s70c_steady_n(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_S56_IMG_STEADY"); v = e && *e && atoi(e) > 0 ? atoi(e) : 4;
    VKLOG("s70c: IMAGE|COMPRESSIBLE targets drawn in at least %d of the previous %d frames are not mirrored (DM_VK_S56_IMG_STEADY_HITS, DM_VK_S56_IMG_STEADY; s70d)", s70d_hits(v), v); } return v; }
static s70c_ent *s70c_get(const void *mem) {
    unsigned i = (unsigned)((((uint64_t)(uintptr_t)mem >> 8) * 0x9E3779B97F4A7C15ull) >> 53) & 2047;
    for (unsigned j = 0; j < 2048; j++, i = (i + 1) & 2047) { if (g_s70c[i].mem == mem) return &g_s70c[i]; if (!g_s70c[i].mem) { g_s70c[i].mem = mem; return &g_s70c[i]; } }
    return NULL;
}
// s70e: per kind (w, h, format, flags) the same frame history; the frame a storage was first drawn (or first after an idle stretch) is mirrored
typedef struct { uint64_t key, last; uint32_t hist; _Atomic uint64_t skipped; } s70e_kind;
static s70e_kind g_s70e[128]; static int g_s70e_n;
static int s70e_first_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_S56_IMG_FIRST"); v = !(e && *e && atoi(e) == 0); } return v; }
static uint64_t s70e_idle(void) { static int64_t v = -1; if (v < 0) { const char *e = getenv("DM_VK_S56_IMG_IDLE"); v = e && *e && atoi(e) > 0 ? atoi(e) : 120;
    VKLOG("s70e: steadiness per kind and per storage; a storage's first draw or first after %lld idle frames is mirrored (DM_VK_S56_IMG_FIRST=%d, DM_VK_S56_IMG_IDLE)", (long long)v, s70e_first_on()); } return (uint64_t)v; }
static s70e_kind *s70e_get(uint64_t key) {
    for (int i = 0; i < g_s70e_n; i++) if (g_s70e[i].key == key) return &g_s70e[i];
    if (g_s70e_n < 128) { s70e_kind *k = &g_s70e[g_s70e_n++]; k->key = key; return k; }
    return NULL;
}
static void s70e_tick(uint64_t *last, uint32_t *hist, uint64_t f) {
    if (!*hist) { *hist = 1; *last = f; } else if (*last != f) { uint64_t d = f - *last; *hist = d >= 32 ? 1u : *hist << d | 1u; *last = f; }
}
typedef struct { const void *mem; uint64_t grace; } s70e_grace;
static s70e_grace g_s70e_g[2048];
static int s70c_fresh(const tex_t *t) {   // s70e: 1 = mirror this IMAGE|COMPRESSIBLE target
    s70c_ent *e = s70c_get(t->mem); if (!e) return 0;
    const uint64_t f = g_r138_nf, idle = s70e_idle();
    const uint32_t w = t->d.width ? t->d.width : 1, h = t->d.height ? t->d.height : 1;
    const uint64_t key = (uint64_t)w << 44 | (uint64_t)(h & 0xffff) << 28 | (uint64_t)(t->d.flags & 0xfff) << 16 | (uint64_t)(t->d.format & 0xffff);
    s70e_kind *k = s70e_get(key);
    // the grace frame: a storage's first draw, or its first after >= idle frames without one
    s70e_grace *g = &g_s70e_g[e - g_s70c];
    const int is_new = !e->hist, was_idle = e->hist && f - e->last >= idle;
    if (s70e_first_on() && (is_new || was_idle)) g->grace = f + 1;   // (+1: 0 = none)
    s70e_tick(&e->last, &e->hist, f);
    if (k) s70e_tick(&k->last, &k->hist, f);
    const int n = s70c_steady_n() < 31 ? s70c_steady_n() : 31, hits = s70d_hits(n);
    const int own = __builtin_popcount((e->hist >> 1) & ((1u << n) - 1u)) >= hits, kind = k && __builtin_popcount((k->hist >> 1) & ((1u << n) - 1u)) >= hits;
    const int grace = g->grace == f + 1;
    const int ok = grace || !(own || kind);
    if (!ok) { atomic_fetch_add(&g_s70c_steady, 1); if (k) atomic_fetch_add(&k->skipped, 1); }
    if (ok && w == 320 && h == 180 && t->d.format == 0x25) {   // s70e: every mirror decision for a 320x180 RGBA8 storage
        static int nl; if (nl < 400) { nl++; VKLOG("s70e: 320x180 RGBA8 storage %p flags %#x mirrored at frame %llu: %s", t->mem, t->d.flags, (unsigned long long)f,
                                                   grace ? (is_new ? "first draw" : was_idle ? "first after idle" : "grace frame") : "not steady"); } }
    return ok;
}
// z4: LINEAR / LINEAR_RENDER_TARGET targets (pitch layout) written back too; DM_VK_Z4 (default on for every title, 0 off). Non-linear targets follow s56_on()
int vk_z4_on(void) { return dm_profile_key(4); }   // nvnh_rt.c: key 4 = DM_VK_Z4 (env, else the title's default, else the build's)
static int s56_any(void) { return s56_on() || vk_z4_on(); }
static _Atomic uint64_t g_z4_mirrors, g_z4_bytes, g_z4_landed, g_z4_skip[S56_NREASON];
static void z4_skip(int why, const tex_t *t) {
    atomic_fetch_add(&g_z4_skip[why], 1);
    static _Atomic int seen[S56_NREASON];
    if (!atomic_exchange(&seen[why], 1)) VKLOG("z4: linear write-back skipped (%s), first case: texture %ux%u format %#x target %d levels %u samples %u flags %#x stride %u, pool flags %#x, size %llu",
        g_s56_why[why], t->d.width, t->d.height, t->d.format, t->d.target, t->d.levels, t->d.samples, t->d.flags, t->d.stride, t->pool ? t->pool->flags : 0, (unsigned long long)t->L.size);
}
static int s56_cpu_drop(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_S56_CPU_DROP"); v = e && atoi(e) != 0; } return v; }
int vk_tex_s56_packaged(const tex_t *t);   // gfx_vk_tex.c
static int s56_buf_get(VkDeviceSize n, s56_buf *out) {   // a kept buffer of the size class, else a new one (HOST_CACHED where the device has it: the CPU reads it)
    VkDeviceSize c = 4096; while (c < n) c <<= 1;
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < g_s56_nkeep; i++) if (g_s56_keep[i].size == c) { *out = g_s56_keep[i]; g_s56_keep[i] = g_s56_keep[--g_s56_nkeep]; g_s56_keep_bytes -= c; pthread_mutex_unlock(&g_s56_mu); return 1; }
    pthread_mutex_unlock(&g_s56_mu);
    s56_buf b; memset(&b, 0, sizeof b); b.size = c;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, c, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &b.b) != VK_SUCCESS) return 0;
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, b.b, &rq);
    uint32_t ty = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (ty == UINT32_MAX) ty = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (ty == UINT32_MAX) ty = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, ty};
    void *p = NULL;
    if (ty == UINT32_MAX || vkAllocateMemory(V.dev, &ai, NULL, &b.m) != VK_SUCCESS) { vkDestroyBuffer(V.dev, b.b, NULL); return 0; }
    if (vkBindBufferMemory(V.dev, b.b, b.m, 0) != VK_SUCCESS || vkMapMemory(V.dev, b.m, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) { vkDestroyBuffer(V.dev, b.b, NULL); vkFreeMemory(V.dev, b.m, NULL); return 0; }
    b.p = p; b.coh = (V.mem.memoryTypes[ty].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    *out = b; return 1;
}
// Under g_s56_mu. gpu_done: its submission completed (landing); else it is in the open submission's command buffers (superseded, or the submission was refused): kept
// (any later copy into it is recorded after that one and ordered by the barriers around every copy) or freed once the GPU has passed the open submission
static void s56_buf_put_locked(const s56_buf *b, int gpu_done) {
    if (g_s56_nkeep < 16 && g_s56_keep_bytes + b->size <= (16u << 20)) { g_s56_keep[g_s56_nkeep++] = *b; g_s56_keep_bytes += b->size; return; }
    if (gpu_done) { vkDestroyBuffer(V.dev, b->b, NULL); vkFreeMemory(V.dev, b->m, NULL); }
    else vk_defer_free_buffer(b->b, b->m);
}
static void s56_del_locked(int i) { memmove(&g_s56_q[i], &g_s56_q[i + 1], (size_t)(g_s56_n - i - 1) * sizeof *g_s56_q); g_s56_n--; }
// z3: one line for each distinct kind of skipped texture (and depth target), up to 96 kinds
static int z3_new_kind(int why, const tex_t *t) {
    static uint64_t kinds[96]; static int nk; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    uint64_t k = (uint64_t)why * 0x9E3779B97F4A7C15ull ^ ((uint64_t)t->d.width << 1) ^ ((uint64_t)t->d.height << 17) ^ ((uint64_t)t->d.depth << 33) ^ ((uint64_t)t->d.format << 41) ^
                 ((uint64_t)t->d.target << 49) ^ ((uint64_t)t->d.levels << 53) ^ ((uint64_t)t->d.flags << 57) ^ ((uint64_t)(t->pool ? t->pool->flags : 0) * 0xC2B2AE3D27D4EB4Full);
    int fresh = 0;
    pthread_mutex_lock(&mu);
    int i = 0; while (i < nk && kinds[i] != k) i++;
    if (i == nk && nk < 96) { kinds[nk++] = k; fresh = 1; }
    pthread_mutex_unlock(&mu);
    return fresh;
}
void vk_z3_depth(const tex_t *t) {   // gfx_vk_exec.c s56_pass_end: the pass's depth/stencil attachment (s56 never mirrors these)
    if (!t->mem || !t->pool || (t->pool->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL))) return;
    if (z3_new_kind(-1, t)) VKLOG("z3: depth target in a CPU-accessible pool (not written back): texture %ux%ux%u format %#x target %d levels %u samples %u flags %#x, pool flags %#x, storage %p",
        t->d.width, t->d.height, t->d.depth, t->d.format, t->d.target, t->d.levels, t->d.samples, t->d.flags, t->pool->flags, (void *)t->mem);
}
static void s56_skip(int why, const tex_t *t) {
    atomic_fetch_add(&g_s56_skip[why], 1);
    if (why != S56_POOL && z3_new_kind(why, t)) VKLOG("z3: s56 skips (%s): texture %ux%ux%u format %#x target %d levels %u samples %u flags %#x, pool flags %#x, storage %p", g_s56_why[why],
        t->d.width, t->d.height, t->d.depth, t->d.format, t->d.target, t->d.levels, t->d.samples, t->d.flags, t->pool ? t->pool->flags : 0, (void *)t->mem);
    static _Atomic int seen[S56_NREASON];
    if (!atomic_exchange(&seen[why], 1)) VKLOG("s56: write-back skipped (%s), first case: texture %ux%ux%u format %#x target %d levels %u samples %u flags %#x, pool flags %#x%s", g_s56_why[why],
        t->d.width, t->d.height, t->d.depth, t->d.format, t->d.target, t->d.levels, t->d.samples, t->d.flags, t->pool ? t->pool->flags : 0, t->mem ? "" : " (no storage)");
}
// gfx_vk_exec.c s56_pass_end, on the replay thread inside the open submission, after the pass ended: level and layers [layer0, layer0 + n) of the attachment's image
static void z4_mirror(const tex_t *t, vkimg_t *im, unsigned level, unsigned layer0, unsigned n);
void vk_s56_mirror(const tex_t *t, vkimg_t *im, unsigned level, unsigned layer0, unsigned n) {
    if ((t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) && vk_z4_on()) { z4_mirror(t, im, level, layer0, n); return; }   // z4
    if (!s56_on()) return;   // z4 on, s56 off for this title: only linear targets
    int bw = 0, bh = 0, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh), why = -1;
    const vkfmt_t *f = vk_fmt(t->d.format), *fi = vk_fmt(im->nvn_format);
    const pool_t *pl = t->pool;
    uint32_t w = im->w >> level ? im->w >> level : 1, h = im->h >> level ? im->h >> level : 1;
    size_t row = (size_t)w * (size_t)(bpb > 0 ? bpb : 0), img = row * h, bytes = img * n;
    if (!t->mem || !pl || (pl->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL))) why = S56_POOL;
    else if (t->d.flags & (NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_IMAGE |
                           NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE | NVN_TEXTURE_FLAGS_SPARSE) &
             ~(s70_max() && (int)w <= s70_max() && (int)h <= s70_max() && s70c_fresh(t) && (w == 320 && h == 180 && t->d.format == 0x25) ?
               (uint32_t)(NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE) : 0u)) why = S56_FLAGS;   // s70: only save thumbnail (320x180 RGBA8) when fresh
    else if (t->d.target != NVN_TEXTURE_TARGET_2D && t->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) why = S56_TARGET;
    else if (t->d.samples > 1 || im->samples > 1) why = S56_MSAA;
    else if (bpb <= 0 || bw != 1 || bh != 1 || (bpb & (bpb - 1)) || !f || !fi || f->depth || f->stencil || f->compressed || f->bpb != bpb || fi->bpb != bpb ||
             im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) why = S56_FORMAT;
    else if (t->has_layout || vk_tex_s56_packaged(t)) why = S56_PACKAGED;
    else if (im->w != (t->d.width ? t->d.width : 1) || im->h != (t->d.height ? t->d.height : 1) || im->d != 1 || !t->d.levels || level >= t->d.levels || level >= im->levels ||
             !n || layer0 + n > im->layers || im->layout != VK_IMAGE_LAYOUT_GENERAL || !t->L.layer_size) why = S56_RANGE;
    else if (bytes > (8u << 20)) why = S56_SIZE;
    if (why >= 0) { s56_skip(why, t); return; }
    if (t->d.flags & (NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE)) {   // s70: the first mirror of each size / format; s70b: counted per kind
        uint64_t k = (uint64_t)w << 44 | (uint64_t)(h & 0xffff) << 28 | (uint64_t)(t->d.flags & 0xfff) << 16 | (uint64_t)(t->d.format & 0xffff); int ns = atomic_load(&g_s70_nk), ki = -1;   // s70c: flags in the kind
        for (int i = 0; i < ns; i++) if (g_s70_key[i] == k) { ki = i; break; }
        if (ki >= 0) { atomic_fetch_add(&g_s70_kn[ki], 1); atomic_fetch_add(&g_s70_kb[ki], (uint64_t)bytes); }
        if (ki < 0 && ns < 32) { g_s70_key[ns] = k; atomic_store(&g_s70_kn[ns], 1); atomic_store(&g_s70_kb[ns], (uint64_t)bytes); atomic_store(&g_s70_nk, ns + 1); }
        s70c_ent *le = s70c_get(t->mem);   // s70c: the first mirror of each storage address
        if (le && !le->logged) { le->logged = 1; VKLOG("s70: s56 mirrors an IMAGE/COMPRESSIBLE target %ux%u format %#x flags %#x level %u layers %u, pool flags %#x, storage %p", w, h, t->d.format, t->d.flags, level, n, pl->flags, t->mem); }
        atomic_fetch_add(&g_s70_img, 1); atomic_fetch_add(&g_s70_bytes, (uint64_t)bytes); }
    // the guest range it writes (for the alias / superseding and dirty checks): from the level in the first layer to its end in the last one
    uint64_t lvo = nvn_tex_level_offset(&t->d, level), lve = level + 1 < t->d.levels ? nvn_tex_level_offset(&t->d, level + 1) : t->L.layer_size;
    if (lve <= lvo || lve > t->L.layer_size || (uint64_t)(layer0 + n - 1) * t->L.layer_size + lve > t->L.size) { s56_skip(S56_RANGE, t); return; }
    uint64_t lo = (uint64_t)(uintptr_t)t->mem + (uint64_t)layer0 * t->L.layer_size + lvo, hi = (uint64_t)(uintptr_t)t->mem + (uint64_t)(layer0 + n - 1) * t->L.layer_size + lve;
    s56_buf b; if (!s56_buf_get(bytes, &b)) { s56_skip(S56_ALLOC, t); return; }
    VkCommandBuffer cb = vk_cmd();
    vk_img_barrier_all(cb);   // after the pass's attachment writes
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, level, layer0, n}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b.b, 1, &c);
    VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};   // the copy made visible to the CPU's read at landing
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
    vk_img_barrier_all(cb);   // before what comes next writes the image again
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < g_s56_n; )   // the open submission's mirrors whose range this one covers: replaced (the last drawing of the range wins)
        if (!g_s56_q[i].ticket && g_s56_q[i].lo >= lo && g_s56_q[i].hi <= hi) { s56_buf_put_locked(&g_s56_q[i].buf, 0); s56_del_locked(i); atomic_fetch_add(&g_s56_super, 1); }
        else i++;
    if (g_s56_n == g_s56_cap) { int nc = g_s56_cap ? 2 * g_s56_cap : 64; s56_mir *nq = realloc(g_s56_q, (size_t)nc * sizeof *nq);
        if (!nq) { s56_buf_put_locked(&b, 0); pthread_mutex_unlock(&g_s56_mu); s56_skip(S56_ALLOC, t); return; }
        g_s56_q = nq; g_s56_cap = nc; }
    s56_mir *m = &g_s56_q[g_s56_n++];
    m->lin = 0; m->stride = 0; m->t = *t; m->level = level; m->layer0 = layer0; m->n = n; m->w = w; m->h = h; m->row = row; m->img = img; m->lo = lo; m->hi = hi; m->stamp = nvn_dirty_now(); m->ticket = 0; m->buf = b;
    pthread_mutex_unlock(&g_s56_mu);
    atomic_fetch_add(&g_s56_mirrors, 1); atomic_fetch_add(&g_s56_bytes, bytes);
    { static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 4) VKLOG("s56: write-back of texture %ux%u format %#x flags %#x level %u layers %u+%u (pool flags %#x): copied out at the pass end, written into its storage when the GPU is done",
        t->d.width, t->d.height, t->d.format, t->d.flags, level, layer0, n, pl->flags); }
}
// z4: a linear target: one level, one layer, rows of the texture's stride (nvn_tex.c: layer_size = stride * h). Copied out tight; s56_land writes each row's
// width*bpb bytes at storage + y*stride (the padding is left alone, as on the hardware)
static void z4_mirror(const tex_t *t, vkimg_t *im, unsigned level, unsigned layer0, unsigned n) {
    int bw = 0, bh = 0, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh), why = -1;
    const vkfmt_t *f = vk_fmt(t->d.format), *fi = vk_fmt(im->nvn_format);
    const pool_t *pl = t->pool;
    uint32_t w = im->w, h = im->h;
    size_t row = (size_t)w * (size_t)(bpb > 0 ? bpb : 0), stride = h ? (size_t)(t->L.layer_size / h) : 0;
    if (!t->mem || !pl || (pl->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL))) why = S56_POOL;
    else if (t->d.flags & (NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE | NVN_TEXTURE_FLAGS_SPARSE)) why = S56_FLAGS;
    else if (t->d.target != NVN_TEXTURE_TARGET_2D) why = S56_TARGET;
    else if (t->d.samples > 1 || im->samples > 1) why = S56_MSAA;
    else if (bpb <= 0 || bw != 1 || bh != 1 || (bpb & (bpb - 1)) || !f || !fi || f->depth || f->stencil || f->compressed || f->bpb != bpb || fi->bpb != bpb ||
             im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) why = S56_FORMAT;
    else if (t->has_layout) why = S56_PACKAGED;
    else if (level || layer0 || n != 1 || im->w != (t->d.width ? t->d.width : 1) || im->h != (t->d.height ? t->d.height : 1) || im->d != 1 || im->layers != 1 ||
             im->layout != VK_IMAGE_LAYOUT_GENERAL || !h || stride < row || (uint64_t)stride * (h - 1) + row > t->L.size) why = S56_RANGE;
    else if ((uint64_t)stride * h > (8u << 20)) why = S56_SIZE;
    if (why >= 0) { z4_skip(why, t); return; }
    uint64_t lo = (uint64_t)(uintptr_t)t->mem, hi = lo + (uint64_t)stride * (h - 1) + row;
    size_t bytes = row * h;
    s56_buf b; if (!s56_buf_get(bytes, &b)) { z4_skip(S56_ALLOC, t); return; }
    VkCommandBuffer cb = vk_cmd();
    vk_img_barrier_all(cb);   // after the pass's attachment writes
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b.b, 1, &c);
    VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
    vk_img_barrier_all(cb);   // before what comes next writes the image again
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < g_s56_n; )   // the open submission's mirrors whose range this one covers: replaced (the last drawing of the range wins)
        if (!g_s56_q[i].ticket && g_s56_q[i].lo >= lo && g_s56_q[i].hi <= hi) { s56_buf_put_locked(&g_s56_q[i].buf, 0); s56_del_locked(i); atomic_fetch_add(&g_s56_super, 1); }
        else i++;
    if (g_s56_n == g_s56_cap) { int nc = g_s56_cap ? 2 * g_s56_cap : 64; s56_mir *nq = realloc(g_s56_q, (size_t)nc * sizeof *nq);
        if (!nq) { s56_buf_put_locked(&b, 0); pthread_mutex_unlock(&g_s56_mu); z4_skip(S56_ALLOC, t); return; }
        g_s56_q = nq; g_s56_cap = nc; }
    s56_mir *m = &g_s56_q[g_s56_n++];
    m->t = *t; m->level = 0; m->layer0 = 0; m->n = 1; m->w = w; m->h = h; m->row = row; m->img = bytes; m->lo = lo; m->hi = hi; m->stamp = nvn_dirty_now(); m->ticket = 0; m->buf = b;
    m->lin = 1; m->stride = stride;
    pthread_mutex_unlock(&g_s56_mu);
    atomic_fetch_add(&g_s56_mirrors, 1); atomic_fetch_add(&g_s56_bytes, bytes); atomic_fetch_add(&g_z4_mirrors, 1); atomic_fetch_add(&g_z4_bytes, bytes);
    { static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 8) VKLOG("z4: write-back of linear texture %ux%u format %#x flags %#x stride %zu (pool flags %#x, storage %p): copied out at the pass end, rows written into its storage when the GPU is done",
        t->d.width, t->d.height, t->d.format, t->d.flags, stride, pl->flags, (void *)t->mem); }
}
// Every 10 s, when anything happened (from mtl_sub_commit, one thread at a time under g_sub_lock)
static void s56_report(void) {
    static uint64_t last; uint64_t t = now_ns();
    if (!last) { last = t; return; }
    if (t - last < 10000000000ull) return;
    double s = (t - last) / 1e9; last = t;
    uint64_t mi = atomic_exchange(&g_s56_mirrors, 0), by = atomic_exchange(&g_s56_bytes, 0), la = atomic_exchange(&g_s56_landed, 0), ns = atomic_exchange(&g_s56_land_ns, 0),
             su = atomic_exchange(&g_s56_super, 0), fa = atomic_exchange(&g_s56_failed, 0), go = atomic_exchange(&g_s56_gone, 0), cp = atomic_exchange(&g_s56_cpu, 0),
             cd = atomic_exchange(&g_s56_cpu_dropped, 0), ds = atomic_exchange(&g_s56_dropsub, 0), sk[S56_NREASON], skn = 0;
    for (int i = 0; i < S56_NREASON; i++) { sk[i] = atomic_exchange(&g_s56_skip[i], 0); skn += sk[i]; }
    uint64_t zm = atomic_exchange(&g_z4_mirrors, 0), zb = atomic_exchange(&g_z4_bytes, 0), zl = atomic_exchange(&g_z4_landed, 0), zk[S56_NREASON], zkn = 0;   // z4
    for (int i = 0; i < S56_NREASON; i++) { zk[i] = atomic_exchange(&g_z4_skip[i], 0); zkn += zk[i]; }
    if (zm || zl || zkn) {
        char zb2[300]; int zo = 0; zb2[0] = 0;
        for (int i = 0; i < S56_NREASON && zo < (int)sizeof zb2 - 48; i++) if (zk[i]) zo += snprintf(zb2 + zo, sizeof zb2 - (size_t)zo, "%s%s %llu", zo ? ", " : "", g_s56_why[i], (unsigned long long)zk[i]);
        VKLOG("z4: last %.0f s: linear %llu (%.2f MB), landed %llu; linear skipped by reason {%s}", s, (unsigned long long)zm, zb / 1048576.0, (unsigned long long)zl, zb2);
    }
    { uint64_t im70 = atomic_exchange(&g_s70_img, 0), by70 = atomic_exchange(&g_s70_bytes, 0);
      if (im70) { char kb[1600]; int ko = 0; kb[0] = 0; int nk = atomic_load(&g_s70_nk);   // s70b: per (w, h, format)
          for (int i = 0; i < nk && ko < (int)sizeof kb - 64; i++) { uint64_t c = atomic_exchange(&g_s70_kn[i], 0), b = atomic_exchange(&g_s70_kb[i], 0); if (!c) continue;
              ko += snprintf(kb + ko, sizeof kb - (size_t)ko, "%s%ux%u flags %#x fmt %#x: %llu (%.2f MB)", ko ? ", " : "", (unsigned)(g_s70_key[i] >> 44), (unsigned)(g_s70_key[i] >> 28 & 0xffff),
                             (unsigned)(g_s70_key[i] >> 16 & 0xfff), (unsigned)(g_s70_key[i] & 0xffff), (unsigned long long)c, b / 1048576.0); }
          VKLOG("s70: last %.0f s: img %llu (%.2f MB) of the s56 mirrors were IMAGE targets; by kind: %s", s, (unsigned long long)im70, by70 / 1048576.0, ko ? kb : "-"); }
      uint64_t st70 = atomic_exchange(&g_s70c_steady, 0);
      if (st70) { char sb[1600]; int so = 0; sb[0] = 0;   // s70e: per kind
          for (int i = 0; i < g_s70e_n && so < (int)sizeof sb - 64; i++) { uint64_t c = atomic_exchange(&g_s70e[i].skipped, 0); if (!c) continue; uint64_t q = g_s70e[i].key;
              so += snprintf(sb + so, sizeof sb - (size_t)so, "%s%ux%u flags %#x fmt %#x: %llu", so ? ", " : "", (unsigned)(q >> 44), (unsigned)(q >> 28 & 0xffff), (unsigned)(q >> 16 & 0xfff),
                             (unsigned)(q & 0xffff), (unsigned long long)c); }
          VKLOG("s70c: last %.0f s: skipped steady %llu (IMAGE|COMPRESSIBLE mirrors refused: drawn steadily); by kind: %s", s, (unsigned long long)st70, so ? sb : "-"); } }
    if (!mi && !la && !su && !fa && !go && !cp && !ds && !skn) return;
    char b[400]; int o = 0; b[0] = 0;
    for (int i = 0; i < S56_NREASON && o < (int)sizeof b - 48; i++) if (sk[i]) o += snprintf(b + o, sizeof b - (size_t)o, "%s%s %llu", o ? ", " : "", g_s56_why[i], (unsigned long long)sk[i]);
    pthread_mutex_lock(&g_s56_mu); int pend = g_s56_n; pthread_mutex_unlock(&g_s56_mu);
    VKLOG("s56: write-back last %.0f s: mirrors %llu, %.2f MB, landed %llu (on the completion thread before the fence is published, so before SyncWait/Finish/acquire/events see it), waited 0 ms, landing took %.2f ms; "
          "superseded in their submission %llu, refused by b2t %llu, pool gone %llu, CPU wrote the range meanwhile %llu (dropped %llu, DM_VK_S56_CPU_DROP), submission refused %llu, pending %d; skipped by reason {%s}",
          s, (unsigned long long)mi, by / 1048576.0, (unsigned long long)la, ns / 1e6, (unsigned long long)su, (unsigned long long)fa, (unsigned long long)go, (unsigned long long)cp, (unsigned long long)cd,
          (unsigned long long)ds, pend, b);
    VKLOG("s56b: last %.0f s: layers written through the backing alias %llu, the normal way (a page busy, or no alias: unprotect) %llu; longest landing %.2f ms; protected pages stamped without unprotect %llu",
          s, (unsigned long long)atomic_exchange(&g_s56_alias, 0), (unsigned long long)atomic_exchange(&g_s56_normal, 0), atomic_exchange(&g_s56_land_max, 0) / 1e6, (unsigned long long)nvn_dirty_gpu_write_prot());
}
// mtl_sub_commit, with the submission's fence (refused: the driver refused its command buffer, nothing was copied)
static void s56_seal(uint64_t f, int refused) {
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < g_s56_n; ) {
        if (g_s56_q[i].ticket) { i++; continue; }
        if (!refused) { pool_fence_max(&g_pool_sync_fence, f); g_s56_q[i++].ticket = f; continue; }
        s56_buf_put_locked(&g_s56_q[i].buf, 0); s56_del_locked(i); atomic_fetch_add(&g_s56_dropsub, 1);
    }
    pthread_mutex_unlock(&g_s56_mu);
    s56_report();
}
// The completion thread, once the GPU passed fence f and before its post-ops and g_done: every sealed mirror up to f is swizzled into its texture's storage, in order
static void s56_land(uint64_t f) {
    pthread_mutex_lock(&g_s56_mu);
    if (!g_s56_n) { pthread_mutex_unlock(&g_s56_mu); return; }
    uint64_t t0 = now_ns(); int cpu_drop = s56_cpu_drop();
    for (int i = 0; i < g_s56_n; ) {
        s56_mir *m = &g_s56_q[i];
        if (!m->ticket || m->ticket > f) { i++; continue; }
        if (!m->buf.coh) { VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, m->buf.m, 0, VK_WHOLE_SIZE}; vkInvalidateMappedMemoryRanges(V.dev, 1, &mr); }
        if (!nvn_dirty_tracked((const void *)(uintptr_t)m->lo, (size_t)(m->hi - m->lo))) atomic_fetch_add(&g_s56_gone, 1);   // its pool was finalized: the memory is not the texture's any more
        else {
            uint64_t a = (m->lo + 4095) & ~4095ull, e = m->hi & ~4095ull;   // pages wholly inside the range (an edge page is shared with the neighbours)
            int cpu = e > a && nvn_dirty_since((const void *)(uintptr_t)a, (size_t)(e - a), m->stamp);
            if (cpu) atomic_fetch_add(&g_s56_cpu, 1);
            if (cpu && cpu_drop) atomic_fetch_add(&g_s56_cpu_dropped, 1);
            else {
                NVNcopyRegion r = {0, 0, 0, (int)m->w, (int)m->h, (int)m->n};
                int nal = 0, nno = 0; uint64_t l0 = now_ns();
                int nvn_tex_mirror_b2t_alias(const tex_t *, unsigned, unsigned, const NVNcopyRegion *, const uint8_t *, size_t, size_t, int *, int *);
                int nvn_tex_mirror_lin_alias(const tex_t *, const uint8_t *, size_t, uint32_t, size_t, int *, int *);
                int rc56 = m->lin ? nvn_tex_mirror_lin_alias(&m->t, m->buf.p, m->row, m->h, m->stride, &nal, &nno)   // z4: rows at the texture's stride
                                  : nvn_tex_mirror_b2t_alias(&m->t, m->level, m->layer0, &r, m->buf.p, m->row, m->img, &nal, &nno);   // s56b: through the backing alias
                if (!rc56 && m->lin) atomic_fetch_add(&g_z4_landed, 1);
                { uint64_t d56 = now_ns() - l0, mx = atomic_load(&g_s56_land_max); atomic_fetch_add(&g_s56_alias, (uint64_t)nal); atomic_fetch_add(&g_s56_normal, (uint64_t)nno);
                  while (d56 > mx && !atomic_compare_exchange_weak(&g_s56_land_max, &mx, d56)) {} }
                if (rc56) {
                    atomic_fetch_add(&g_s56_failed, 1);
                    static int nf; if (nf++ < 4) VKLOG("[RED] s56: write-back of texture %ux%u format %#x level %u refused by nvn_tex_mirror_b2t: not written", m->t.d.width, m->t.d.height, m->t.d.format, m->level);
                } else {
                    atomic_fetch_add(&g_s56_landed, 1);
                    uint64_t now = nvn_dirty_now();   // the later mirrors over this range: this write is not a CPU write to them
                    for (int j = i + 1; j < g_s56_n; j++) if (g_s56_q[j].lo < m->hi && m->lo < g_s56_q[j].hi) g_s56_q[j].stamp = now;
                }
            }
        }
        s56_buf_put_locked(&m->buf, 1); s56_del_locked(i);
    }
    atomic_fetch_add(&g_s56_land_ns, now_ns() - t0);
    pthread_mutex_unlock(&g_s56_mu);
}
static void gpupart_begin(vksub_t *s) {   // a part's first command buffer begun (mtl_sub_begin, vk_cmd_split)
    if (!g_ptq || g_cur < 0 || g_ptn[g_cur] >= MAIN_CBS) return;
    const uint32_t q = ((uint32_t)g_cur * MAIN_CBS + (uint32_t)g_ptn[g_cur]) * 2;
    vkCmdResetQueryPool(s->main, g_ptq, q, 2);
    vkCmdWriteTimestamp(s->main, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_ptq, q);
    g_pt_open[g_cur] = 1;
    spike_mark(g_cur, g_ptn[g_cur]);
}
static void gpupart_end(vksub_t *s) {   // right before the part's last command buffer ends (vk_cmd_split, mtl_sub_commit)
    if (!g_ptq || g_cur < 0 || !g_pt_open[g_cur]) return;
    const uint32_t q = ((uint32_t)g_cur * MAIN_CBS + (uint32_t)g_ptn[g_cur]) * 2;
    vkCmdWriteTimestamp(s->main, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ptq, q + 1);
    g_pt_open[g_cur] = 0;
    g_ptn[g_cur]++;
}
// latq (NPARK 11-27, DK with its controller held at interval 1: the game waits ~15 ms a frame in nvnSyncWait for its own submission): where the time from the
// game's submit to its sync's release goes, per frame: 0 the submit waiting for the replay thread (the frame's last submission), 1 the GPU idle while the frame
// is replayed (gaps between its parts and between its submissions on the GPU), 2 the frame's last part on the GPU (the tail after the replay ends), 3 the
// completion thread from seeing the GPU done to releasing the syncs (copy-backs, mirrors, reports). Each value has one writer thread; one line every 300 frames
// with the mean and the largest frame. Log only
enum { LQ_N = 4, LQ_RING = 512 };
typedef struct { uint64_t frame, cur, ring[LQ_RING], ring_f[LQ_RING]; } latq_acc;
static latq_acc g_lq[LQ_N];
static void latq_put(int k, uint64_t frame, uint64_t ns, int sum) {
    latq_acc *const a = &g_lq[k];
    if (a->frame != frame) {
        a->frame = frame;
        a->cur = 0;
    }
    a->cur = sum ? a->cur + ns : ns;
    a->ring[frame % LQ_RING] = a->cur;
    a->ring_f[frame % LQ_RING] = frame;
}
void vk_latq_submit_wait(uint64_t ns) { latq_put(0, __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED), ns, 0); }   // hle_nvn.c s46_main: a submit's wait for the replay thread
static void latq_line(uint64_t frame) {
    if (!dm_perf_log_on()) return;
    static uint64_t at;
    if (frame < at + 300) return;
    at = frame;
    static const char *const nm[LQ_N] = {"submit -> replay start", "GPU idle during the replay", "last part's GPU tail", "GPU done -> syncs released"};
    char line[512];
    int o = 0;
    for (int k = 0; k < LQ_N; k++) {
        uint64_t tot = 0, mx = 0, n = 0;
        for (uint64_t f = frame > 300 ? frame - 300 : 0; f < frame; f++) {
            const latq_acc *const a = &g_lq[k];
            if (a->ring_f[f % LQ_RING] != f) continue;
            const uint64_t v = a->ring[f % LQ_RING];
            tot += v;
            n++;
            if (v > mx) mx = v;
        }
        o += snprintf(line + o, sizeof line - (size_t)o, "%s%s %.2f ms (max %.2f)", k ? ", " : "", nm[k], n ? tot / 1e6 / (double)n : 0.0, mx / 1e6);
    }
    VKLOG("latq: per frame (last 300 frames): %s", line);
}
static int spikecap_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("SNAPRYU_SPIKECAP");
        if (!e || !*e) e = getenv("DM_VK_SPIKECAP");
        v = !(e && *e == '0');
    }
    return v;
}
static int spike_parts_text(char *b, size_t n, const spike_frame *f) {   // "ms @passes/draws/dispatches" per part, from the frame's first part
    int o = 0;
    for (int i = 0; i < f->n && o >= 0 && (size_t)o < n; i++) {
        const spike_pos *p = &f->pos[i], *z = &f->pos[0];
        o += snprintf(b + o, n - (size_t)o, "%s%.1f@%llu/%llu/%llu", i ? " " : "", f->ns[i] / 1e6, (unsigned long long)(p->passes - z->passes),
                      (unsigned long long)(p->draws - z->draws), (unsigned long long)(p->dispatches - z->dispatches));
    }
    return o;
}
static void spike_flush(void) {   // the frame's last part is in: compare it with the recent mean
    if (!g_spk.n) return;
    static int lines;
    const double ms = g_spk.busy / 1e6;
    if (g_spk_mean > 0 && ms > SPK_MIN_MS && ms > 2 * g_spk_mean && lines < SPK_LINES) {
        lines++;
        char now[200], prev[200];
        spike_parts_text(now, sizeof now, &g_spk);
        spike_parts_text(prev, sizeof prev, &g_spk_prev);
        VKLOG("spikecap: frame %llu GPU work %.1f ms (recent mean %.1f) in %d parts (ms@passes/draws/dispatches of the replay thread): %s | frame before %.1f ms: %s",
              (unsigned long long)g_spk.frame, ms, g_spk_mean, g_spk.n, now, g_spk_prev.busy / 1e6, prev);
    }
    g_spk_mean = g_spk_mean > 0 ? g_spk_mean * 0.95 + ms * 0.05 : ms;
    g_spk_prev = g_spk;
}
static void spike_part(uint64_t frame, int slot, int part, uint64_t ns) {   // the completion thread: one part's GPU time
    if (!spikecap_on()) return;
    if (frame != g_spk.frame) {
        spike_flush();
        memset(&g_spk, 0, sizeof g_spk);
        g_spk.frame = frame;
    }
    g_spk.busy += ns;
    if (g_spk.n >= SPK_PARTS) return;
    g_spk.ns[g_spk.n] = ns;
    g_spk.pos[g_spk.n] = g_spk_pos[slot][part];
    g_spk.n++;
}
static uint64_t g_lq_prev_end, g_lq_prev_frame;   // the previous submission's last GPU timestamp and its frame (completion thread)
static void gpupart_read(int slot, uint64_t frame) {   // the submission completed
    if (!g_ptq || slot < 0) return;
    const double per = V.props.limits.timestampPeriod;
    uint64_t first = 0, last = 0, sum = 0, tail = 0;
    for (int i = 0; i < g_ptn[slot]; i++) {
        uint64_t t[2];
        if (vkGetQueryPoolResults(V.dev, g_ptq, ((uint32_t)slot * MAIN_CBS + (uint32_t)i) * 2, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS || t[1] <= t[0]) continue;
        const uint64_t ns = (uint64_t)((double)(t[1] - t[0]) * per);
        g_gpu_pure_ns += ns;
        g_gpu_parts++;
        spike_part(frame, slot, i, ns);
        if (!first) first = t[0];
        last = t[1];
        sum += ns;
        tail = ns;
    }
    if (!first) return;
    const uint64_t span = (uint64_t)((double)(last - first) * per);
    uint64_t idle = span > sum ? span - sum : 0;
    if (g_lq_prev_frame == frame && g_lq_prev_end && first > g_lq_prev_end) idle += (uint64_t)((double)(first - g_lq_prev_end) * per);   // the gap after the frame's previous submission
    g_lq_prev_end = last;
    g_lq_prev_frame = frame;
    latq_put(1, frame, idle, 1);
    latq_put(2, frame, tail, 0);
}
static void occ2_init(void);
static void slots_init(void) {
    VkSemaphoreTypeCreateInfo ti = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    VKCHK(vkCreateSemaphore(V.dev, &si, NULL, &g_timeline));
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2 * NSLOT};
    if (V.props.limits.timestampComputeAndGraphics && vkCreateQueryPool(V.dev, &qi, NULL, &g_tsq)) g_tsq = VK_NULL_HANDLE;
    { VkQueryPoolCreateInfo pqi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2 * NSLOT * MAIN_CBS};   // gpupart
      const char *ge = getenv("DM_VK_GPUPART");   // two timestamps a part (latq and the gpupart line); DM_VK_GPUPART=0 off
      if ((ge && *ge == '0') || !g_tsq || vkCreateQueryPool(V.dev, &pqi, NULL, &g_ptq)) g_ptq = VK_NULL_HANDLE; }
    VkQueryPoolCreateInfo cqi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, NSLOT * CQ};
    if (!g_tsq || vkCreateQueryPool(V.dev, &cqi, NULL, &g_cq)) g_cq = VK_NULL_HANDLE;
    { int64_t vk_occ_fixed(void); const char *e = getenv("DM_VK_OQ"); int vk_occ_keyed_on(void);
      if ((!e || atoi(e)) && (vk_occ_fixed() < 0 || vk_occ_keyed_on())) { /* rptfix: real queries only with DM_VK_OCC_FIXED=-1 (occkey: or the keyed counts) */ VkQueryPoolCreateInfo oi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_OCCLUSION, NSLOT * OQ}; if (vkCreateQueryPool(V.dev, &oi, NULL, &g_oq)) g_oq = VK_NULL_HANDLE; }
      VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; vkGetPhysicalDeviceFeatures2(V.pd, &f); g_oq_flags = f.features.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
      VKLOG("occlusion queries: %s%s", g_oq ? "on" : "off (rptfix DM_VK_OCC_FIXED, DM_VK_OQ=0 or no pool: a fixed count)", g_oq && g_oq_flags ? " (precise)" : "");
      occ2_init(); }
    const char *timers = getenv("DM_VK_PASS_TIMES");
    int default_on = 0;
#ifdef DM_SNAPRYU
    extern int nvnh_default_pass_times(void);
    default_on = nvnh_default_pass_times();
#endif
    g_pass_times_requested = timers && *timers ? atoi(timers) != 0 : default_on;
    if (g_pass_times_requested) {
        VkQueryPoolCreateInfo pq = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0,
                                    VK_QUERY_TYPE_TIMESTAMP, NSLOT * PASSQ * 2};
        VkResult result = g_tsq ? vkCreateQueryPool(V.dev, &pq, NULL, &g_pq) : VK_ERROR_FEATURE_NOT_PRESENT;
        if (result != VK_SUCCESS) g_pq = VK_NULL_HANDLE;
        VKLOG("DM_VK_PASS_TIMES=1 (%s): timestamp pool %s, VkResult %d, capacity %u pass pairs/submission",
              timers && *timers ? "environment" : "HWAoI title default",
              g_pq ? "active" : "unavailable", (int)result, (unsigned)PASSQ);
    }
    for (int i = 0; i < NSLOT; i++) {
        // not TRANSIENT, and reset by command buffer (see slot_recycle)
        VkCommandPoolCreateInfo ci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, V.qf};
        VKCHK(vkCreateCommandPool(V.dev, &ci, NULL, &g_slot[i].pool));
        VkCommandBuffer cb[2]; VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, g_slot[i].pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
        VKCHK(vkAllocateCommandBuffers(V.dev, &ai, cb)); g_slot[i].up = g_slot[i].ups[0] = cb[0]; g_slot[i].main = g_slot[i].mains[0] = cb[1]; g_slot[i].nmain_alloc = 1; g_slot[i].nup_alloc = 1;
    }
}
int vk_oq_real(void) { return g_oq != VK_NULL_HANDLE || g_occ2 >= 2; }
uint64_t vk_fence_done(void) { return __atomic_load_n(&g_done, __ATOMIC_ACQUIRE); }   // written under g_done_mu (for the waiters) with a release store
static VkResult wait_fence(uint64_t f) {
    if (!f) return VK_SUCCESS;
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &g_timeline, &f};
    return vkWaitSemaphores(V.dev, &wi, UINT64_MAX);
}
// The slot's command buffers are reset on the completion thread once its submission is done (completion_main), not when the replay begins them again: an
// implicit reset at vkBeginCommandBuffer took 7% of Xenoblade Chronicles 3's replay thread at a submission's start and more at every part (its battles
// replay ~3,000 draws a frame on a thread that is the frame's limit). The slot is then taken only after the completion thread has passed it (mtl_wait, g_done)
// rather than as soon as the GPU has. DM_VK_X_NOPRERESET=1 (start-up): reset as they are begun
static int g_prereset = -1;
int mtl_wait(uint64_t fence, uint64_t timeout_ns);
static uint64_t g_ss_slot_ns;   // s15: waited for a free slot
static void ss_begin(void), ss_begun(void), ss_end(uint64_t c0, uint64_t qs);   // s15 (below, before mtl_sub_commit)
int rd_on(void); void vk_rd_start(void), vk_rd_mark(int k); extern uint64_t g_rd_ns[64], g_rd_n[64]; extern int g_rdiag;   // replaydiag (gfx_vk_exec.c)
static uint64_t g_scr_hw;   // the most scratch one submission used (slot_recycle; NVN2 memory report)
// NVN2 (Switch 2 boots): a slot keeps scratch blocks for the most it used in its last 300 recycles, at least 32 MB; the blocks past that are freed at once (slot_recycle
// runs once the GPU is past the slot's last submission, so none is in use). HWAoI 11-16 (587 s, out of device memory): 352 MB in 43 blocks, kept after one submission
// that used 195 MB at 137 s, while the driver's heap stayed at 95-97% of its budget. Blocks are taken first-fit in order, so the first ones stay
static uint64_t g_scr_freed, g_scr_freed_n;
static void scratch_trim(vksub_t *s, uint64_t used) {
    if (used >= s->scr_peak) { s->scr_peak = used; s->scr_age = 0; } else if (++s->scr_age > 300) { s->scr_peak = used; s->scr_age = 0; }
    if (g_scr_squeeze > 0) { g_scr_squeeze--; s->scr_peak = 0; s->scr_age = 0; }   // NVN2 pressure (nvn2_pressure): down to the floor
    const uint64_t keep = s->scr_peak > (32ull << 20) ? s->scr_peak : (32ull << 20);
    uint64_t have = 0; int k = 0;
    while (k < s->nblk && have < keep) have += s->blk[k++].size;
    if (k >= s->nblk) return;
    uint64_t freed = 0; int n = s->nblk - k;
    for (int i = k; i < s->nblk; i++) { vkDestroyBuffer(V.dev, s->blk[i].b, NULL); vkFreeMemory(V.dev, s->blk[i].m, NULL); freed += s->blk[i].size; }
    s->nblk = k; g_scr_freed += freed; g_scr_freed_n += (uint64_t)n;
    static int nl; if (nl++ < 8) VKLOG("NVN2 scratch: a slot freed %d blocks (%.1f MB) past its recent need (%.1f MB kept; %.0f MB freed so far)", n, freed / 1048576.0, have / 1048576.0, g_scr_freed / 1048576.0);
}
// NVN2 memory report: scratch blocks and their bytes, the high-water use, main / upload command buffers allocated in all and in the fullest slot, descriptor pools
static void vk_slot_stats(uint64_t o[8]) {
    memset(o, 0, 8 * sizeof *o); o[2] = g_scr_hw;
    for (int k = 0; k < NSLOT; k++) { const vksub_t *s = &g_slot[k];
        for (int i = 0; i < s->nblk; i++) { o[0]++; o[1] += s->blk[i].size; }
        o[3] += (uint64_t)s->nmain_alloc; if ((uint64_t)s->nmain_alloc > o[4]) o[4] = (uint64_t)s->nmain_alloc;
        o[5] += (uint64_t)s->nup_alloc; if ((uint64_t)s->nup_alloc > o[6]) o[6] = (uint64_t)s->nup_alloc;
        o[7] += (uint64_t)s->ndp; }
}
// Caller owns submission state. Retirement requires CPU publication as well as
// GPU completion; never consume a pending free as budget credit.
static unsigned slot_release_deferred(vksub_t *s, unsigned limit, uint64_t deadline) {
    unsigned count=0;
    while (count<(unsigned)s->ndf && count<limit && (!deadline || now_ns()<deadline)) {
        dfree_t *d=&s->df[count];
        if (d->kind == 0) { vkDestroyBuffer(V.dev, (VkBuffer)d->a, NULL); if (d->b) vkFreeMemory(V.dev, (VkDeviceMemory)d->b, NULL); }
        else if (d->kind == 1) { vkDestroyImage(V.dev, (VkImage)d->a, NULL); if (d->b) vkFreeMemory(V.dev, (VkDeviceMemory)d->b, NULL); }
        else if (d->kind == 4) { void img_sub_free_(void *); vkDestroyImage(V.dev, (VkImage)d->a, NULL); img_sub_free_(d->b); }
        else if (d->kind == 2) vkDestroyImageView(V.dev, (VkImageView)d->a, NULL);
        else if (d->kind == 3) vkDestroyBufferView(V.dev, (VkBufferView)d->a, NULL);
        ++count;
    }
    s->ndf-=(int)count;
    if (count && s->ndf) memmove(s->df,s->df+count,(size_t)s->ndf*sizeof *s->df);
    return count;
}
#if defined(DM_SNAPRYU)
static void reclaim_completed_slots(void) {
    if (nvnr_trylock(&g_sub_lock)) return;
    const uint64_t done=vk_fence_done(), deadline=now_ns()+3000000ull;
    unsigned released=0, pending=0;
    for (unsigned i=0;i<NSLOT;i++) {
        vksub_t *s=&g_slot[i];
        if ((int)i==g_cur || !s->fence || s->fence>done) { pending+=(unsigned)s->ndf; continue; }
        released+=slot_release_deferred(s,256-released,deadline);
        pending+=(unsigned)s->ndf;
    }
    nvnr_unlock(&g_sub_lock);
    if (released) {
        static _Atomic uint64_t batches, entries;
        const uint64_t total=atomic_fetch_add(&entries,released)+released;
        const uint64_t batch=atomic_fetch_add(&batches,1)+1;
        if (batch<=16 || !(batch&(batch-1)))
            VKLOG("NVN2 F4B completed retirement: entries=%u remaining=%u cpu_done=%llu total_entries=%llu; no wait or speculative byte credit",
                released,pending,(unsigned long long)done,(unsigned long long)total);
    }
}
#endif
// pwait (NPARK 11-22: with the window sent to the back, the presents stopped for 9 s before the 00:44 crash, and nothing in the log said where they waited): the
// waits of the present path, each in a slot while it waits (nvn_pwait_enter / leave: the present manager's acquire, queue present, pacing and frame fence, the
// render thread's free frame and present queue, the replay's submission slot); a thread looks at them every 100 ms and logs a wait still going at 0.5, 1, 2, 4, 8,
// 16 s and every 16 s after, with the other waits going at that moment (the chain), and a wait over 0.5 s again when it ends. DM_VK_PWAIT=0 off
extern uint64_t g_tex_frame;   // (gfx_vk_tex.c: the present count)
enum { PW_N = 12 };
static struct { _Atomic(const char *) what; _Atomic uint64_t since; _Atomic uint32_t tid; _Atomic int step; } g_pw[PW_N];
static _Atomic int g_pw_on = -1;
static int pwait_on(void) { int v = atomic_load(&g_pw_on); if (v < 0) { const char *e = getenv("DM_VK_PWAIT"); v = !(e && *e == '0'); atomic_store(&g_pw_on, v); } return v; }
static void *pwait_main(void *a) {
    (void)a; static const double marks[] = {0.5, 1, 2, 4, 8, 16};
    for (;;) {
        struct timespec ts = {0, 100000000}; nanosleep(&ts, NULL);
        const uint64_t now = now_ns();
        for (int i = 0; i < PW_N; i++) {
            const char *w = atomic_load(&g_pw[i].what); const uint64_t t0 = atomic_load(&g_pw[i].since); if (!w || !t0 || now < t0) continue;
            const double s = (now - t0) / 1e9; const int st = atomic_load(&g_pw[i].step);
            const double due = st < 6 ? marks[st] : 16.0 * (st - 4);
            if (s < due) continue;
            atomic_store(&g_pw[i].step, st + 1);
            char others[400]; int on = 0; others[0] = 0;
            for (int k = 0; k < PW_N; k++) { if (k == i) continue; const char *o = atomic_load(&g_pw[k].what); const uint64_t ok = atomic_load(&g_pw[k].since);
                if (o && ok && now >= ok && on < (int)sizeof others - 80) on += snprintf(others + on, sizeof others - (size_t)on, " %s %.0f ms;", o, (now - ok) / 1e6); }
            VKLOG("[RED] pwait: %s has waited %.1f s (thread %#x, present %llu); also waiting:%s", w, s, (unsigned)atomic_load(&g_pw[i].tid), (unsigned long long)g_tex_frame, on ? others : " nothing");
            if (st == 1) { void vk_crumbs_report(void); vk_crumbs_report(); }
        }
    }
    return NULL;
}
void nvn_pwait_enter(int slot, const char *what) {
    if (slot < 0 || slot >= PW_N || !pwait_on()) return;
    static _Atomic int started; if (!atomic_exchange(&started, 1)) { pthread_t t; if (!pthread_create(&t, NULL, pwait_main, NULL)) pthread_detach(t);
        VKLOG("pwait: present-path waits watched (logged when one goes past 0.5 s; DM_VK_PWAIT=0 off)"); }
    atomic_store(&g_pw[slot].step, 0); atomic_store(&g_pw[slot].tid, (uint32_t)(uintptr_t)pthread_self()); atomic_store(&g_pw[slot].since, now_ns()); atomic_store(&g_pw[slot].what, what);
}
void nvn_pwait_leave(int slot) {
    if (slot < 0 || slot >= PW_N || !pwait_on()) return;
    const char *w = atomic_load(&g_pw[slot].what); const uint64_t t0 = atomic_load(&g_pw[slot].since);
    atomic_store(&g_pw[slot].what, NULL); atomic_store(&g_pw[slot].since, 0);
    if (w && t0) { const uint64_t d = now_ns() - t0; if (d >= 500000000ull) VKLOG("[RED] pwait: %s ended after %.2f s (present %llu)", w, d / 1e9, (unsigned long long)g_tex_frame); }
}
static void slot_recycle(vksub_t *s) {   // the GPU has passed this slot's last submission: free what it held, rewind its allocators
    if (g_prereset < 0) { const char *e = getenv("DM_VK_X_NOPRERESET"); g_prereset = !(e && atoi(e)); }
    uint64_t w0 = now_ns();
    if (rd_on() && s->fence && g_prereset) {   // replaydiag: the GPU fence (slot 40), then the completion thread's g_done after it (slot 41)
        wait_fence(s->fence); const uint64_t w1 = now_ns(); g_rd_ns[40] += w1 - w0; g_rd_n[40]++;
        mtl_wait(s->fence, ~0ull); g_rd_ns[41] += now_ns() - w1; g_rd_n[41]++;
    } else
    if (g_prereset) mtl_wait(s->fence, ~0ull); else wait_fence(s->fence);
    { static uint64_t n, ns, mx; uint64_t d = now_ns() - w0; ns += d; g_ss_slot_ns += d; if (d > mx) mx = d;   // r53 measure: the replay waiting for a free submission slot
      if (!(++n % 2400)) { VKLOG("submission slots: waited %.2f ms a submission for a free slot (max %.1f ms, last 2400)", ns / 2.4e9, mx / 1e6); ns = mx = 0; } }
    slot_release_deferred(s,UINT_MAX,0);
    { uint64_t u = 0; for (int i = 0; i < s->nblk; i++) u += s->blk[i].used; if (u > g_scr_hw) g_scr_hw = u;   // (NVN2 memory report)
      if (dm_sdk_ounce()) scratch_trim(s, u); }
    for (int i = 0; i < s->nblk; i++) s->blk[i].used = 0;
    for (int i = 0; i < s->ndp; i++) vkResetDescriptorPool(V.dev, s->dp[i], 0);
    s->dp_cur = 0; s->dp_counted = -1;
    // The pool is not reset: each command buffer is reset as it is begun again (the pool allows it). A reset of the transient pool made Adreno's driver free the
    // command memory and map it again as the next submission grew (ioctl, mmap and munmap): in Xenoblade Chronicles 3's battles the submission's start took 21%
    // of the replay thread, now 9%, and frames went from about 42 to 38 ms
}
static vksub_t *cur(void) { if (g_cur < 0) die("[vk] no open submission"); return &g_slot[g_cur]; }
int vk_sub_open(void) { return g_cur >= 0; }
void vk_sub_suspend(nvnr_submission *saved) {
    *saved=(nvnr_submission){0};
    if (!g_sub_owned || !vk_sub_open()) return;
    if (!nvnr_suspend(&g_sub_lock)) die("[vk] nested replay suspension");
    *saved=(nvnr_submission){g_fence,g_cur,g_slot[g_cur].nmain_sent,1};
    nvnr_unlock(&g_sub_lock);
}
void vk_sub_resume(const nvnr_submission *saved) {
    if (!saved->active) return;
    if (nvnr_lock(&g_sub_lock)) die("[vk] replay resume lock failed");
    if (!g_sub_owned || g_cur!=saved->slot || g_fence!=saved->fence ||
        g_slot[g_cur].nmain_sent!=saved->accepted_parts)
        die("[vk] suspended replay transaction changed");
    if (!nvnr_resume(&g_sub_lock)) die("[vk] replay resume lost ownership");
}
// A long submission is recorded into several command buffers, submitted together in order: Adreno's driver refuses a command buffer past some size at
// vkEndCommandBuffer (VK_ERROR_OUT_OF_HOST_MEMORY), which NEO's handheld frames reached at about the 712th draw. The caller has ended the render pass.
uint64_t g_s61_sent, g_s61_sub_ns;   // s61 (gfx_vk_exec.c s61_log): parts submitted early, time in their queue lock and vkQueueSubmit
extern int g_ss_on; static uint64_t g_ss_part_n, g_ss_part_lock, g_ss_part_sub, g_ss_main_lock;   // s19 (with the s15 probe): waits for the queue lock
uint64_t g_st_gpuw_ns, g_st_gpuw_n, g_st_split_ns, g_st_split_n;
static inline uint64_t core_tick_ns(void) {
#if defined(__aarch64__)
    static uint64_t q; if (!q) { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); q = (1000000000ull << 32) / f; }
    uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); return (uint64_t)(((unsigned __int128)c * q) >> 32);
#else
    return now_ns();
#endif
}
static inline void gw_bm_mark(uint64_t bm[4], uint64_t lo, uint64_t hi) {
    if (hi <= lo) return;
    uint64_t mb0 = lo >> 20, mb1 = (hi - 1) >> 20;
    if (mb1 - mb0 >= 256) { bm[0] = bm[1] = bm[2] = bm[3] = ~0ull; return; }
    for (uint64_t mb = mb0; mb <= mb1; mb++) {
        uint32_t b = (uint32_t)((mb * 0x9E3779B97F4A7C15ull) >> 56);
        bm[b >> 6] |= 1ull << (b & 63);
    }
}
static inline int gw_bm_may_hit(const uint64_t bm[4], uint64_t a, uint64_t n) {
    if (!n) return 0;
    uint64_t mb0 = a >> 20, mb1 = (a + n - 1) >> 20;
    if (mb1 - mb0 > 16) return 1;
    for (uint64_t mb = mb0; mb <= mb1; mb++) {
        uint32_t b = (uint32_t)((mb * 0x9E3779B97F4A7C15ull) >> 56);
        if (bm[b >> 6] & (1ull << (b & 63))) return 1;
    }
    return 0;
}
void vk_cmd_split(void) {
    vksub_t *s = cur(); if (s->nmain_used == MAIN_CBS || s->nup_used == MAIN_CBS) return;
    const uint64_t sp_t0 = core_tick_ns();
    if (g_occ2 >= 2) occ2_opp(O2R_PART);
    pool_sync_host_barrier(s, s->main, 0);
    gpupart_end(s);   // gpupart
    if (vk_f0_result(vkEndCommandBuffer(s->main), "vkEndCommandBuffer(part-main)", s->nmain_used) < 0) { s->cb_err = 1; static int n; if (n++ < 3) VKLOG("[RED] a part of a long submission was refused at its end (part %d)", s->nmain_used); }
    // what is recorded so far goes to the GPU now, as a submission of its own (with its uploads first): Adreno refuses a single submission past about
    // 700 draws (NEO's handheld frames: VK_ERROR_OUT_OF_HOST_MEMORY at vkEndCommandBuffer whatever the draws were, and in one command buffer or several)
    static long split_gen = -1; static int send = 1;
    long gen = dm_env_gen;
    if (gen != split_gen) { split_gen = gen; send = dm_env_bool("DM_VK_SUBMIT_SPLIT", 1); }
    if (send && !s->cb_err) {
        { void vk_rpt_flush(void); vk_rpt_flush(); }   // replay2: the reports recorded so far are in memory before this part reaches the GPU
        // Freeze still-unused copied sources before any part can write guest
        // memory through a different physical alias. Later parts must not read
        // those sources on the CPU concurrently with this submission's GPU work.
        pool_sync_pending(0, UINT64_MAX);
        VkCommandBuffer cbs[2]; uint32_t n = 0;
        if (s->up_used) { vk_img_barrier_all(s->up); if (vk_f0_result(vkEndCommandBuffer(s->up), "vkEndCommandBuffer(part-upload)", s->nmain_used) < 0) s->cb_err = 1; cbs[n++] = s->up; }
        cbs[n++] = s->main;
        if (!s->cb_err) {
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, n, cbs, 0, NULL};
            uint64_t s61t = now_ns();   // s61
            uint64_t q0 = g_ss_on > 0 ? now_ns() : 0; vk_queue_lock(); uint64_t q1 = g_ss_on > 0 ? now_ns() : 0;
            VkResult r = vkQueueSubmit(V.q, 1, &si, VK_NULL_HANDLE); vk_queue_unlock();
            vk_f0_result(r, "vkQueueSubmit(part)", s->nmain_used);
#if defined(DM_SNAPRYU)
            nvnc_accept(s->content_sub, s->nmain_used, s->nmain_used, r);
#endif
            g_s61_sent++; g_s61_sub_ns += now_ns() - s61t;   // s61
            if (g_ss_on > 0) { g_ss_part_n++; g_ss_part_lock += q1 - q0; g_ss_part_sub += now_ns() - q1; }   // s19: a part's wait for the queue lock (SnapRYU: Scheduler::submit_mutex) and its submit
            if (r) {
#if defined(DM_SNAPRYU)
                const nvnt_submit trace={.submission=s->f0.id,.frame=__atomic_load_n(&g_cur_frame,__ATOMIC_RELAXED),
                    .submitted_fence=atomic_load(&g_f0_submitted),.gpu_observed=atomic_load(&g_f0_gpu_observed),.cpu_completed=vk_fence_done(),
                    .main_cb=(uint64_t)s->main,.upload_cb=s->up_used?(uint64_t)s->up:0,
                    .part=s->nmain_used,.accepted_parts=s->f0.accepted_parts,.accepted_last=s->f0.accepted_last_part,
                    .sent_last=s->nmain_sent,.command_buffers=n};
                nvnt_submission_failure(r,&trace,pool_trace_sample,pool_trace_log);
#endif
                void vk_ck_report(void); void vk_crumbs_report(void); vk_ck_report(); vk_crumbs_report(); die("[vk] vkQueueSubmit (part): %d (device lost?)", r);
            }
            nvf0_accepted(&s->f0, s->nmain_used, 1);
            { static int n; if (n++ < 3) VKLOG("a long submission: part %d sent early", s->nmain_used); }
            s->nmain_sent = s->nmain_used;
            if (s->up_used) {   // the next part records its uploads into a fresh upload buffer
                if (s->nup_used == s->nup_alloc) { VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                    VKCHK(vkAllocateCommandBuffers(V.dev, &ai, &s->ups[s->nup_alloc])); s->nup_alloc++; }
                s->up = s->ups[s->nup_used++]; s->up_used = 0;
            }
        }
    }
    if (s->nmain_used == s->nmain_alloc) { VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VKCHK(vkAllocateCommandBuffers(V.dev, &ai, &s->mains[s->nmain_alloc])); s->nmain_alloc++; }
    s->main = s->mains[s->nmain_used++]; g_main_cb = s->main;
#if defined(DM_SNAPRYU)
    nvnc_part((unsigned)s->nmain_used);
#endif
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; VKCHK(nvn2_begin(s->main, &bi, "vkBeginCommandBuffer (main)")); g_cmd_gen++; g_main_dirty = 0;
    gpupart_begin(s);   // gpupart
    g_st_split_ns += core_tick_ns() - sp_t0; g_st_split_n++;
}   // outside a submission nothing may be recorded (present, a pool finalized between frames)
// Split the current command buffer, submit all work recorded so far with a fence, wait for GPU completion,
// and begin a fresh command buffer. Used by in-frame synchronous Hexagon NPU upscaling (QuickSR NDSR/DLSS).
#if defined(DM_SNAPRYU)
// A changing WDDM budget can put a 6 GiB working set over the 89% warning
// while there is still room for one more guest capture. No second replay,
// present credit, extra buffer import or change to the eviction policy.
static int oot_can_prepare_sharp(int measured) {
    if (measured <= 0 || measured >= 93) return 0;
    if (measured < 89) return 1;
    const nvn2_pressure_limits *limits = nvn2_limits();
    uint64_t used, budget;
    if (!limits->on || limits->hi != 85 || limits->lo != 80 ||
        !vk_heap_worst(&used, &budget) || !budget || used >= budget ||
        used >= budget / 100 * 93 || budget - used < (512ull << 20)) return 0;
    static int reported;
    if (!reported) {
        reported = 1;
        VKLOG("OoT R19: bounded Sharp preparation, %.1f MiB available", (budget - used) / 1048576.0);
    }
    return 1;
}
#endif

int vk_cmd_split_wait(int sharp) {
    vksub_t *s = cur();
    if (!s || s->nmain_used == MAIN_CBS || s->nup_used == MAIN_CBS || s->cb_err) return 0;
    const uint64_t sp_t0 = core_tick_ns();
    if (g_occ2 >= 2) occ2_opp(O2R_PART);
    pool_sync_host_barrier(s, s->main, 0);
    gpupart_end(s);
    if (vk_f0_result(vkEndCommandBuffer(s->main), "vkEndCommandBuffer(part-wait-main)", s->nmain_used) < 0) {
        s->cb_err = 1;
        return 0;
    }
    { void vk_rpt_flush(void); vk_rpt_flush(); }
    pool_sync_pending(0, UINT64_MAX);
    VkCommandBuffer cbs[2]; uint32_t n = 0;
    if (s->up_used) {
        vk_img_barrier_all(s->up);
        if (vk_f0_result(vkEndCommandBuffer(s->up), "vkEndCommandBuffer(part-wait-upload)", s->nmain_used) < 0) {
            s->cb_err = 1;
            return 0;
        }
        cbs[n++] = s->up;
    }
    cbs[n++] = s->main;

    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(V.dev, &fci, NULL, &fence) != VK_SUCCESS) return 0;

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, n, cbs, 0, NULL};
    uint64_t s61t = now_ns();
    uint64_t q0 = g_ss_on > 0 ? now_ns() : 0; vk_queue_lock(); uint64_t q1 = g_ss_on > 0 ? now_ns() : 0;
    VkResult r = vkQueueSubmit(V.q, 1, &si, fence); vk_queue_unlock();
    vk_f0_result(r, "vkQueueSubmit(part-wait)", s->nmain_used);
#if defined(DM_SNAPRYU)
    nvnc_accept(s->content_sub, s->nmain_used, s->nmain_used, r);
#endif
    g_s61_sent++; g_s61_sub_ns += now_ns() - s61t;
    if (g_ss_on > 0) { g_ss_part_n++; g_ss_part_lock += q1 - q0; g_ss_part_sub += now_ns() - q1; }
    if (r != VK_SUCCESS) {
        vkDestroyFence(V.dev, fence, NULL);
        die("[vk] vkQueueSubmit (part-wait): %d (device lost?)", r);
    }
#if defined(DM_SNAPRYU)
    if (sharp && atomic_load(&oot_stream_on) && nvnh_oot_gpu_active() &&
        dm_env_bool("SNAPRYU_OOT_PREPARE", 1) && oot_can_prepare_sharp(g_nvn2_heap_pct)) {
        void nvn_oot_pack_submitted(void);
        nvn_oot_pack_submitted();
    }
#endif
    VkResult wr = vkWaitForFences(V.dev, 1, &fence, VK_TRUE, 2000000000ULL);
    vkDestroyFence(V.dev, fence, NULL);
    nvf0_accepted(&s->f0, s->nmain_used, 1);
    s->nmain_sent = s->nmain_used;
    if (s->up_used) {
        if (s->nup_used == s->nup_alloc) {
            VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            VKCHK(vkAllocateCommandBuffers(V.dev, &ai, &s->ups[s->nup_alloc]));
            s->nup_alloc++;
        }
        s->up = s->ups[s->nup_used++];
        s->up_used = 0;
    }
    if (s->nmain_used == s->nmain_alloc) {
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VKCHK(vkAllocateCommandBuffers(V.dev, &ai, &s->mains[s->nmain_alloc]));
        s->nmain_alloc++;
    }
    s->main = s->mains[s->nmain_used++];
    g_main_cb = s->main;
#if defined(DM_SNAPRYU)
    nvnc_part((unsigned)s->nmain_used);
#endif
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VKCHK(nvn2_begin(s->main, &bi, "vkBeginCommandBuffer (main-wait)"));
    g_cmd_gen++;
    g_main_dirty = 0;
    gpupart_begin(s);
    g_st_split_ns += core_tick_ns() - sp_t0;
    g_st_split_n++;
    return wr == VK_SUCCESS ? 1 : 0;
}
VkCommandBuffer vk_cmd(void) { VkCommandBuffer cb = cur()->main; g_main_dirty = 1; return cb; }
VkCommandBuffer vk_cmd_peek(void) { return cur()->main; }
int vk_main_dirty(void) { return g_main_dirty; }
int vk_cmd_parts_left(void) { vksub_t *s = cur(); return MAIN_CBS - (s->nmain_used > s->nup_used ? s->nmain_used : s->nup_used); }   // parts vk_cmd_split can still begin (gfx_vk_exec.c pass splits)
uint64_t g_up_gen;   // upload command buffers begun (gfx_vk_tex.c lin_copy: once per upload buffer)
VkCommandBuffer vk_upload_cmd(void) {
    vksub_t *s = cur();
    if (!s->up_used) { VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; VKCHK(nvn2_begin(s->up, &bi, "vkBeginCommandBuffer (upload)")); s->up_used = 1; g_up_gen++; }
    return s->up;
}
#if defined(DM_SNAPRYU)
// OoT atomic staging is recorded only in main command buffers under g_sub_lock.
// Every part is submitted in order to V.q. The caller must finish the preceding
// merge before rewinding, then order ALL_COMMANDS -> TRANSFER before the next
// copies, including the first copies of a new submission. No CPU mapping, slot
// recycling or whole-device waits are needed to reuse these bytes.
enum { OOT_HY3_CAPACITY = 64u << 20 };
static struct {
    VkDevice device;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize used;
    uint64_t generation, retry_ns;
} g_hy3_arena;

void vk_hy3_rewind(void) {
    if (!g_sub_owned || g_cur < 0 || !nvnh_oot_gpu_active()) return;
    g_hy3_arena.used = 0;
    g_hy3_arena.generation = g_cmd_gen;
}

// Optional optimization. Do not evict guest resources or retry an allocation
// for every descriptor if the device is under memory pressure.
static int hy3_arena_create(void) {
    const uint64_t now = now_ns();
    if (now < g_hy3_arena.retry_ns) return 0;
    g_hy3_arena.retry_ns = now + 1000000000ull;
    if (vk_nvn2_memory_need(OOT_HY3_CAPACITY)) return 0;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, OOT_HY3_CAPACITY,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | (V.has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0),
        VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b;
    if (vkCreateBuffer(V.dev, &bi, NULL, &b) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, b, &req);
    const uint32_t type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        V.has_bda ? &g_pool_af : NULL, req.size, type};
    VkDeviceMemory m;
    if (type == UINT32_MAX || req.size > OOT_HY3_CAPACITY ||
        vkAllocateMemory(V.dev, &ai, NULL, &m) != VK_SUCCESS) {
        vkDestroyBuffer(V.dev, b, NULL);
        return 0;
    }
    if (vkBindBufferMemory(V.dev, b, m, 0) != VK_SUCCESS) {
        vkDestroyBuffer(V.dev, b, NULL);
        vkFreeMemory(V.dev, m, NULL);
        return 0;
    }
    g_hy3_arena.device = V.dev;
    g_hy3_arena.buffer = b;
    g_hy3_arena.memory = m;
    VKLOG("OoT atomic staging: shared %u MiB device-local buffer", OOT_HY3_CAPACITY >> 20);
    return 1;
}

VkBuffer vk_hy3_mem(VkDeviceSize n, VkDeviceSize al, VkDeviceSize *off) {
    if (!off || !n || n > OOT_HY3_CAPACITY || !g_sub_owned || g_cur < 0 ||
        !V.dev || !V.q || !nvnh_oot_gpu_active() || g_hy3_arena.generation != g_cmd_gen)
        return VK_NULL_HANDLE;
    if (!al) al = 256;
    if (al > OOT_HY3_CAPACITY) return VK_NULL_HANDLE;
    const VkDeviceSize start = (g_hy3_arena.used + al - 1) / al * al;
    if (start > OOT_HY3_CAPACITY - n || n > V.props.limits.maxStorageBufferRange)
        return VK_NULL_HANDLE;
    if (!g_hy3_arena.buffer && !hy3_arena_create()) return VK_NULL_HANDLE;
    if (g_hy3_arena.device != V.dev) return VK_NULL_HANDLE;
    g_hy3_arena.used = start + n;
    *off = start;
    return g_hy3_arena.buffer;
}

// Called by the shutdown path only after replay has stopped and the device is idle.
void vk_hy3_release_idle(void) {
    oot_map_idle();
    if (g_hy3_arena.buffer) {
        if (g_hy3_arena.device != V.dev) return;
        vkDestroyBuffer(V.dev, g_hy3_arena.buffer, NULL);
        vkFreeMemory(V.dev, g_hy3_arena.memory, NULL);
    }
    memset(&g_hy3_arena, 0, sizeof g_hy3_arena);
}
#endif
void *vk_scratch(VkDeviceSize n, VkDeviceSize align, VkBuffer *buf, VkDeviceSize *off) {
    vksub_t *s = cur(); if (!align) align = 16;
    for (int i = 0; i < s->nblk; i++) {
        scratch_blk *b = &s->blk[i]; VkDeviceSize o = (b->used + align - 1) & ~(align - 1);
        if (o + n <= b->size) { b->used = o + n; *buf = b->b; *off = o; return b->p + o; }
    }
    if (s->nblk == s->capblk) { s->capblk = s->capblk ? 2 * s->capblk : 8; s->blk = realloc(s->blk, s->capblk * sizeof *s->blk); }
    scratch_blk *b = &s->blk[s->nblk++]; memset(b, 0, sizeof *b);
    static VkDeviceSize blk = 0; if (!blk) { const char *e = getenv("DM_VK_SCRATCH_MB"); blk = e && atoi(e) > 0 ? (VkDeviceSize)atoi(e) << 20 : SCRATCH_BLOCK; }
    b->size = n > blk ? (n + 0xffff) & ~0xffffull : blk;
#if defined(DM_SNAPRYU)
    // SnapRYU: with buffer device address on (Eden's descriptor-buffer mode, lane B) Eden's descriptors may name a scratch range by address, so the block has one
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, b->size, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
#else
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, b->size, POOL_USAGE & ~VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};   // (no device address: its memory is not allocated for one, and the pool table never names it)
#endif
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b->b));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b->b, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
#if defined(DM_SNAPRYU)
    if (V.has_bda) ai.pNext = &g_pool_af;
#endif
    VKCHK(nvn2_alloc(&ai, &b->m, "a scratch block's vkAllocateMemory")); VKCHK(vkBindBufferMemory(V.dev, b->b, b->m, 0));
    void *m; VKCHK(vkMapMemory(V.dev, b->m, 0, VK_WHOLE_SIZE, 0, &m)); b->p = m;
    b->used = n; *buf = b->b; *off = 0; return b->p;
}
VkDeviceSize vk_buf_size(VkBuffer b) {   // r133 (gfx_vk_exec.c DM_VK_X_POFS): a scratch block of the open submission's or a memory pool chunk's buffer size, 0 when not known
    if (g_cur >= 0) { vksub_t *s = &g_slot[g_cur]; for (int i = 0; i < s->nblk; i++) if (s->blk[i].b == b) return s->blk[i].size; }
    for (int i = 0; i < g_npool; i++) if (g_pool[i].buf == b) return g_pool[i].hi - g_pool[i].lo;
    return 0;
}
static void df_add(int kind, void *a, void *b) {
    if (g_cur < 0) {   // outside a submission (a pool finalized between frames): after everything submitted so far
#if defined(DM_SNAPRYU)
        if ((kind==0 || kind==1) && b) nvnt_retire((uint64_t)b,g_fence);
#endif
        wait_fence(g_fence);
#if defined(DM_SNAPRYU)
        nvnt_complete("gpu_completed",g_fence);
#endif
        if (kind == 0) { vkDestroyBuffer(V.dev, (VkBuffer)a, NULL); if (b) vkFreeMemory(V.dev, (VkDeviceMemory)b, NULL); }
        else if (kind == 1) { vkDestroyImage(V.dev, (VkImage)a, NULL); if (b) vkFreeMemory(V.dev, (VkDeviceMemory)b, NULL); }
        else if (kind == 4) { void img_sub_free_(void *); vkDestroyImage(V.dev, (VkImage)a, NULL); img_sub_free_(b); }
        else if (kind == 2) vkDestroyImageView(V.dev, (VkImageView)a, NULL);
        else vkDestroyBufferView(V.dev, (VkBufferView)a, NULL);
        return;
    }
    vksub_t *s = cur(); if (s->ndf == s->capdf) { s->capdf = s->capdf ? 2 * s->capdf : 64; s->df = realloc(s->df, s->capdf * sizeof *s->df); }
    s->df[s->ndf++] = (dfree_t){kind, a, b};
#if defined(DM_SNAPRYU)
    // A shared-image suballocation does not retire the whole backing block.
    if ((kind == 0 || kind == 1) && b) {
        nvnt_retire((uint64_t)b,0); // actual fence is assigned only at submission
        nvnh_memory_retire((VkDeviceMemory)b);
    }
#endif
}
// Image memory. Small images share blocks: each allocation the driver makes is a mapping of the process (Adreno maps them all), and a game with thousands of textures
// ran towards the kernel's per-process mapping limit (Xenoblade Chronicles 3: about 9,400 driver mappings in its first area, 2,216 of them 172 KB). Images up to
// IMG_SLOT_MAX take a slot of a block (64 slots, 2 MB to IMG_BLOCK bytes), in size classes 2^(k/2) x 4 KB apart (a slot is at most 41% larger than the image); larger ones, or
// ones that need more than 4 KB alignment, get memory of their own
enum { IMG_REGULAR = 18, IMG_OOT_TIGHT = 20, IMG_CLASSES = 28, IMG_BLOCK = 32 << 20 };
#define IMG_SLOT_MAX ((VkDeviceSize)2 << 20)
typedef struct imgblk { VkDeviceMemory m; uint32_t type, cls, nslot, nfree; uint64_t bits[128]; struct imgblk *next; } imgblk;   // bits: 1 = slot free
#include "nvn_zero_share.h"
typedef struct { imgblk *b; uint32_t slot; VkDeviceMemory zero_memory; } imgsub;
static vkz_tab g_zero_memory;
static imgblk *g_imgblk[IMG_CLASSES]; static pthread_mutex_t g_imgblk_mu = PTHREAD_MUTEX_INITIALIZER;
// Fill the most occupied compatible block first. List order (newest first)
// otherwise scatters returning slots and lets a few live images pin many blocks.
static imgblk *img_block_reuse(int cls, uint32_t type) {
    imgblk *best=NULL;
    for (imgblk *b=g_imgblk[cls];b;b=b->next)
        if (b->type==type && b->nfree && (!best ||
            (uint64_t)b->nfree*best->nslot<(uint64_t)best->nfree*b->nslot)) best=b;
    return best;
}
static VkDeviceSize img_class_size(int c) {
    // R21: the 1,096 KiB and 2,108 KiB camera textures previously pinned
    // 1,536 KiB and 3,072 KiB slots. The extra classes have independent
    // lists, including when Sharp stops while old images are still live.
    static const uint16_t tight_kib[IMG_CLASSES - IMG_OOT_TIGHT] = {
        320, 576, 672, 1152, 1792, 2112, 2240, 2688,
    };
    if (c >= IMG_OOT_TIGHT) return (VkDeviceSize)tight_kib[c - IMG_OOT_TIGHT] << 10;
    return (c & 1 ? 6144ull : 4096ull) << (c >> 1);
}
// The original 18 size classes end at 1.5 MiB. Camera turns repeatedly
// allocate ~2.0-2.7 MiB images. Use the same completion-protected allocator
// for these, with four slots per block and no address or image aliasing.
static int img_size_class(const VkMemoryRequirements *req) {
    int c = 0;
    while (c < IMG_REGULAR && img_class_size(c) < req->size) ++c;
#if defined(DM_SNAPRYU)
    if (req->size > (256ull << 10) && req->size <= (2688ull << 10) &&
        req->alignment && req->alignment <= 4096 &&
        atomic_load_explicit(&oot_stream_on, memory_order_relaxed) && nvnh_oot_gpu_active() &&
        dm_env_bool("SNAPRYU_OOT_TIGHT_IMAGES", 1)) {
        const VkDeviceSize before = img_class_size(c + (req->size > img_class_size(c)));
        for (int j = IMG_OOT_TIGHT; j < IMG_CLASSES; ++j) {
            const VkDeviceSize unit = img_class_size(j);
            if (unit >= before) break;
            if (unit >= req->size && !(unit % req->alignment)) return j;
        }
    }
#endif
    if (c < IMG_REGULAR && req->size <= IMG_SLOT_MAX && req->alignment <= 4096) return c;
#if defined(DM_SNAPRYU)
    if (c == IMG_REGULAR && req->size <= (3ull << 20) &&
        atomic_load_explicit(&oot_stream_on, memory_order_relaxed) && nvnh_oot_gpu_active()) {
        if (req->size > img_class_size(c)) ++c;
        if (req->alignment && !(img_class_size(c) % req->alignment)) return c;
    }
#endif
    return IMG_CLASSES;
}
static VkDeviceSize img_block_size(int c, uint32_t type) {
    const VkDeviceSize unit = img_class_size(c);
    VkDeviceSize bytes = unit * (c >= IMG_OOT_TIGHT && unit < (512ull << 10) ? 8 : c >= IMG_REGULAR ? 4 : 64);
    if (bytes < (2 << 20)) bytes = 2 << 20;
    if (bytes > IMG_BLOCK) bytes = IMG_BLOCK;
#if defined(DM_SNAPRYU)
    bytes = nvnh_memory_block_size(type, bytes, c >= IMG_REGULAR ? unit : (2ull << 20), unit);
#endif
    return bytes / unit * unit;
}
uint64_t vk_image_memory_growth(const VkMemoryRequirements *req, uint32_t type) {
    const int c = img_size_class(req);
    if (c == IMG_CLASSES) {
#if defined(DM_SNAPRYU)
        if (oot_match_image(req->size, type, 0)) return 0;
#endif
        return req->size;
    }
    pthread_mutex_lock(&g_imgblk_mu);
    imgblk *b = img_block_reuse(c,type);
    int reuse = b != NULL; pthread_mutex_unlock(&g_imgblk_mu);
    if (reuse) return 0;
    return img_block_size(c, type);
}
VkDeviceMemory vk_image_memory(const VkMemoryRequirements *req, uint32_t type, VkDeviceSize *off, void **sub) {
    *off = 0; *sub = NULL;
    const int c = img_size_class(req);
    if (c == IMG_CLASSES) {   // memory of its own
#if defined(DM_SNAPRYU)
        VkDeviceMemory staged = oot_match_image(req->size, type, 1);
        if (staged) return staged;
#endif
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req->size, type}; VkDeviceMemory m;
        return vkAllocateMemory(V.dev, &ai, NULL, &m) ? VK_NULL_HANDLE : m;
    }
    imgsub *s = calloc(1, sizeof *s);
    if (!s) return VK_NULL_HANDLE;
    pthread_mutex_lock(&g_imgblk_mu);
    imgblk *b = img_block_reuse(c,type);
    if (!b) {
        b = calloc(1, sizeof *b);
        if (!b) { pthread_mutex_unlock(&g_imgblk_mu); free(s); return VK_NULL_HANDLE; }
        b->type = type; b->cls = (uint32_t)c;
        VkDeviceSize bs = img_block_size(c, type);
        b->nslot = (uint32_t)(bs / img_class_size(c));
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, (VkDeviceSize)b->nslot * img_class_size(c), type};
        if (vkAllocateMemory(V.dev, &ai, NULL, &b->m)) { pthread_mutex_unlock(&g_imgblk_mu); free(b); free(s); return VK_NULL_HANDLE; }
        for (uint32_t i = 0; i < b->nslot; i++) b->bits[i >> 6] |= 1ull << (i & 63);
        b->nfree = b->nslot; b->next = g_imgblk[c]; g_imgblk[c] = b;
    }
    uint32_t i = 0; while (!b->bits[i >> 6]) i += 64; i += (uint32_t)__builtin_ctzll(b->bits[i >> 6]);
    b->bits[i >> 6] &= ~(1ull << (i & 63)); b->nfree--;
    pthread_mutex_unlock(&g_imgblk_mu);
    s->b = b; s->slot = i; *sub = s; *off = (VkDeviceSize)i * img_class_size(c);
    return b->m;
}
// The image table serializes lookup/publication. Completion threads can drop
// references concurrently, so the allocator mutex protects the shared table.
int vk_image_zero_lookup(VkImage image, const void *key, uint32_t length,
                         VkDeviceMemory *memory, void **allocation) {
    imgsub *s=calloc(1,sizeof *s);
    if (!s) return 0;
    pthread_mutex_lock(&g_imgblk_mu);
    int i=vkz_ref(&g_zero_memory,key,length);
    if (i>=0) s->zero_memory=(VkDeviceMemory)(uintptr_t)g_zero_memory.e[i].h;
    pthread_mutex_unlock(&g_imgblk_mu);
    if (i<0) { free(s);return 0; }
    VkResult r=vkBindImageMemory(V.dev,image,s->zero_memory,0);
    if (r) {
        pthread_mutex_lock(&g_imgblk_mu);
        int last=vkz_unref(&g_zero_memory,(uint64_t)(uintptr_t)s->zero_memory);
        pthread_mutex_unlock(&g_imgblk_mu);
        if (last==1) vkFreeMemory(V.dev,s->zero_memory,NULL);
        free(s);return 0;
    }
    *memory=s->zero_memory;*allocation=s;
    static uint64_t joins;
    if (++joins<=16 || !(joins&(joins-1))) {
        uint64_t images,allocations,bytes,saved;pthread_mutex_lock(&g_imgblk_mu);
        vkz_stats(&g_zero_memory,&images,&allocations,&bytes,&saved);pthread_mutex_unlock(&g_imgblk_mu);
        VKLOG("PR138 zero-shared: %llu images, %llu allocations, %llu bytes, %llu saved",(unsigned long long)images,(unsigned long long)allocations,(unsigned long long)bytes,(unsigned long long)saved);
    }
    return 1;
}
int vk_image_zero_publish(VkDeviceMemory memory, uint64_t bytes,
                          const void *key, uint32_t length, void **allocation) {
    if (*allocation) return 0; // A zero allocation must not share small-image slots.
    imgsub *s=calloc(1,sizeof *s);if (!s) return 0;
    pthread_mutex_lock(&g_imgblk_mu);
    int i=vkz_add(&g_zero_memory,key,length,(uint64_t)(uintptr_t)memory,bytes);
    pthread_mutex_unlock(&g_imgblk_mu);
    if (i<0) { free(s);return 0; }
    s->zero_memory=memory;*allocation=s;return 1;
}
static uint64_t image_zero_free(imgsub *s) {
    pthread_mutex_lock(&g_imgblk_mu);
    int i=vkz_find_h(&g_zero_memory,(uint64_t)(uintptr_t)s->zero_memory);
    if (i<0) die("[vk] zero-image allocation reference missing");
    uint64_t bytes=g_zero_memory.e[i].size;
    int last=vkz_unref(&g_zero_memory,(uint64_t)(uintptr_t)s->zero_memory);
    if (!g_zero_memory.n) { free(g_zero_memory.e);g_zero_memory.e=NULL;g_zero_memory.cap=0; }
    pthread_mutex_unlock(&g_imgblk_mu);
    if (last==1) vkFreeMemory(V.dev,s->zero_memory,NULL);
    free(s);return last==1 ? bytes : 0;
}
uint64_t vk_image_zero_bytes(void) {
    uint64_t bytes;pthread_mutex_lock(&g_imgblk_mu);
    vkz_stats(&g_zero_memory,NULL,NULL,&bytes,NULL);
    pthread_mutex_unlock(&g_imgblk_mu);return bytes;
}
static void img_sub_free(imgsub *s) {   // called only after the owning submission's CPU completion
    if (s->zero_memory) { image_zero_free(s);return; }
    pthread_mutex_lock(&g_imgblk_mu);
    imgblk *b=s->b; b->bits[s->slot>>6]|=1ull<<(s->slot&63); b->nfree++;
    // One warm empty block per type/class is enough for reuse. An empty block
    // has no live slot or pending retirement; never relocate any live image.
    if (b->nfree==b->nslot) {
        int spare=0;
        for (imgblk *p=g_imgblk[b->cls];p;p=p->next)
            if (p!=b && p->type==b->type && p->nfree==p->nslot) { spare=1; break; }
        if (spare) {
            imgblk **at=&g_imgblk[b->cls];while (*at && *at!=b) at=&(*at)->next;
            if (*at) { *at=b->next;vkFreeMemory(V.dev,b->m,NULL);free(b); }
        }
    }
    pthread_mutex_unlock(&g_imgblk_mu); free(s);
}
uint64_t vk_image_allocation_size(void *allocation, uint64_t bytes, uint32_t *live_slots) {
    if (!allocation) { *live_slots = 1; return bytes; }
    imgsub *s = allocation;
    pthread_mutex_lock(&g_imgblk_mu);
    if (s->zero_memory) {
        int i=vkz_find_h(&g_zero_memory,(uint64_t)(uintptr_t)s->zero_memory);
        if (i<0) die("[vk] zero-image accounting reference missing");
        *live_slots=(uint32_t)g_zero_memory.e[i].refs;bytes=g_zero_memory.e[i].size;
        pthread_mutex_unlock(&g_imgblk_mu);return bytes;
    }
    *live_slots = s->b->nslot - s->b->nfree;
    bytes = img_class_size((int)s->b->cls) * s->b->nslot;
    pthread_mutex_unlock(&g_imgblk_mu);
    return bytes;
}
uint64_t vk_image_trim_empty(void) {
    uint64_t bytes = 0;
    pthread_mutex_lock(&g_imgblk_mu);
    for (int c = 0; c < IMG_CLASSES; c++) {
        imgblk **at = &g_imgblk[c];
        while (*at) {
            imgblk *b = *at;
            if (b->nfree != b->nslot) { at = &b->next; continue; }
            *at = b->next; bytes += img_class_size(c) * b->nslot;
            vkFreeMemory(V.dev, b->m, NULL); free(b);
        }
    }
    pthread_mutex_unlock(&g_imgblk_mu);
    return bytes;
}
uint64_t vk_image_release_completed(VkImage image, VkDeviceMemory memory, void *allocation, uint64_t bytes) {
    vkDestroyImage(V.dev, image, NULL);
    if (!allocation) { if (memory) vkFreeMemory(V.dev, memory, NULL); return memory ? bytes : 0; }
    imgsub *s = allocation;
    if (s->zero_memory) return image_zero_free(s);
    imgblk *b = s->b;
    pthread_mutex_lock(&g_imgblk_mu);
    b->bits[s->slot >> 6] |= 1ull << (s->slot & 63); b->nfree++;
    uint64_t freed = 0;
    if (b->nfree == b->nslot) {
        imgblk **at = &g_imgblk[b->cls]; while (*at && *at != b) at = &(*at)->next;
        if (*at) { *at = b->next; freed = img_class_size((int)b->cls) * b->nslot; vkFreeMemory(V.dev, b->m, NULL); free(b); }
    }
    pthread_mutex_unlock(&g_imgblk_mu); free(s);
    return freed;
}
void vk_defer_free_buffer(VkBuffer b, VkDeviceMemory m) { df_add(0, (void *)b, (void *)m); }
void vk_defer_free_image_sub(VkImage i, void *sub) { df_add(4, (void *)i, sub); }
void img_sub_free_(void *s) { img_sub_free((imgsub *)s); }
void vk_defer_free_image(VkImage i, VkDeviceMemory m) { df_add(1, (void *)i, (void *)m); }
void vk_defer_free_view(VkImageView v) { g_views_freed++; df_add(2, (void *)v, NULL); }
void vk_defer_free_bview(VkBufferView v) { df_add(3, (void *)v, NULL); }   // r75 (df_add and the submission's free list already handled kind 3)
// Descriptor pools: the allocator counts what each set takes and moves to a new pool before any count runs out. Adreno's driver does not refuse an
// allocation past a pool's sizes: it succeeds and the submission then fails as a whole at vkEndCommandBuffer (VK_ERROR_OUT_OF_HOST_MEMORY; NEO's
// handheld frames with 32-slot texture arrays crossed the old 8192 combined-sampler limit at about the 712th draw)
enum { DP_SETS = 4096 };
static const uint32_t DP_CAP[9] = {[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC] = 16384, [VK_DESCRIPTOR_TYPE_SAMPLER] = 1024, [VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER] = 65536, [VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE] = 1024,
    [VK_DESCRIPTOR_TYPE_STORAGE_IMAGE] = 2048, [VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER] = 4096, [VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER] = 2048,
    [VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] = 32768, [VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] = 4096};
static nvn_hmap g_dsl_need = {.klen = sizeof(VkDescriptorSetLayout)}; static pthread_mutex_t g_dsl_mu = PTHREAD_MUTEX_INITIALIZER;
void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n) {   // what one set of this layout takes, by type
    uint32_t *need = calloc(9, sizeof *need);
    for (uint32_t i = 0; i < n; i++) if ((uint32_t)b[i].descriptorType < 9) need[b[i].descriptorType] += b[i].descriptorCount;
    pthread_mutex_lock(&g_dsl_mu); nvn_hm_put(&g_dsl_need, &l, need); pthread_mutex_unlock(&g_dsl_mu);
}
VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout l) {
    vksub_t *s = cur();
    static __thread struct { VkDescriptorSetLayout l; const uint32_t *need; } tl_dsl[16];
    const unsigned dslot = (unsigned)(((uintptr_t)l * 0x9E3779B97F4A7C15ull) >> 60);
    const uint32_t *need;
    if (tl_dsl[dslot].l == l && tl_dsl[dslot].need) need = tl_dsl[dslot].need;
    else {
        pthread_mutex_lock(&g_dsl_mu); need = nvn_hm_get(&g_dsl_need, &l); pthread_mutex_unlock(&g_dsl_mu);
        if (need) { tl_dsl[dslot].l = l; tl_dsl[dslot].need = need; }
    }
    for (;;) {
        if (s->dp_cur == s->ndp) {
            VkDescriptorPoolSize sz[9]; uint32_t nz = 0;
            for (int t = 0; t < 9; t++) if (DP_CAP[t]) sz[nz++] = (VkDescriptorPoolSize){(VkDescriptorType)t, DP_CAP[t]};
            VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, DP_SETS, nz, sz};
            if (s->ndp == s->capdp) { s->capdp = s->capdp ? 2 * s->capdp : 4; s->dp = realloc(s->dp, s->capdp * sizeof *s->dp); }
            VKCHK(vkCreateDescriptorPool(V.dev, &pi, NULL, &s->dp[s->ndp++]));
        }
        if (s->dp_cur != s->dp_counted) { memset(s->dp_used, 0, sizeof s->dp_used); s->dp_sets = 0; s->dp_counted = s->dp_cur; }
        int fits = s->dp_sets < DP_SETS;
        if (need) for (int t = 0; t < 9 && fits; t++) if (need[t] && s->dp_used[t] + need[t] > DP_CAP[t]) fits = 0;
        if (!fits) { s->dp_cur++; continue; }
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, s->dp[s->dp_cur], 1, &l};
        VkDescriptorSet set; VkResult r = vkAllocateDescriptorSets(V.dev, &ai, &set);
        if (r == VK_SUCCESS) { s->dp_sets++; if (need) for (int t = 0; t < 9; t++) s->dp_used[t] += need[t]; return set; }
        if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) die("[vk] vkAllocateDescriptorSets: %d", r);
        s->dp_cur++;
    }
}

// ---------------- submissions: begin, CPU-visible effects, commit ----------------
static void post(post_op o) { vksub_t *s = cur(); o.wseq = s->wseq; s->post_gen++; if (s->npost == s->cappost) { s->cappost = s->cappost ? 2 * s->cappost : 64; s->post = realloc(s->post, s->cappost * sizeof *s->post); } s->post[s->npost++] = o; }
void mtl_init(void) { vk_init(); }
static int g_shadow_pools;
uint64_t g_ns_subwait, g_ns_poolsync, g_nsubs;   // r30: time a submission's start waited for the last one (copied pools), time syncing the copies, submissions
#if defined(DM_SNAPRYU)
// replay2 (11-21; rptfix replaydiag: the content observer drain 4.6 ms a frame of the replay thread): nvn_memory_content.c is an observation ledger only ("F2
// observation only. None of these records authorizes an upload, free or writeback"): nothing decides from it (nvnc_probe is called by its tests alone, nvnc_get_stats
// by log lines), its producers are lock-free bounded queues that need no consumer to stay correct (a full queue only marks the ledger Unknown), and nvnc_drain is
// a single consumer behind its own trylock. So it has no ordering duty for the next recording, and it runs on a thread of its own, woken at each submission's
// start (requests while it drains fold into one more pass). DM_VK_DRAIN_ASYNC=0: drained on the replay thread at each submission's start as before
static int drain_async_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_DRAIN_ASYNC"); v = !(e && *e == '0'); VKLOG("replay2: content observer drain %s (DM_VK_DRAIN_ASYNC=%d)", v ? "on its own thread" : "on the replay thread", v); } return v; }
static pthread_mutex_t g_drq_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_drq_cv = PTHREAD_COND_INITIALIZER; static int g_drq, g_drq_started;
static void *drain_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "dm-vk-observer");
    for (;;) {
        pthread_mutex_lock(&g_drq_mu); while (!g_drq) pthread_cond_wait(&g_drq_cv, &g_drq_mu); g_drq = 0; pthread_mutex_unlock(&g_drq_mu);
        const int rd = g_rdiag > 0; nvnc_stats cs0 = {0}; if (rd) nvnc_get_stats(&cs0); const uint64_t t0 = rd ? now_ns() : 0;
        nvnc_drain(8192, 1024);
        if (rd) { g_rd_ns[49] += now_ns() - t0; g_rd_n[49]++; nvnc_stats cs1 = {0}; nvnc_get_stats(&cs1); g_rd_n[18] += cs1.consumed >= cs0.consumed ? cs1.consumed - cs0.consumed : 0; }
    }
    return NULL;
}
static void drain_request(void) {
    pthread_mutex_lock(&g_drq_mu);
    if (!g_drq_started) { pthread_t t; if (pthread_create(&t, NULL, drain_main, NULL)) { pthread_mutex_unlock(&g_drq_mu); nvnc_drain(8192, 1024); return; } pthread_detach(t); g_drq_started = 1; }
    g_drq = 1; pthread_cond_signal(&g_drq_cv); pthread_mutex_unlock(&g_drq_mu);
}
#endif
void mtl_sub_begin(void) {
    ss_begin();   // s15
    vk_init();
    const int rd = rd_on(); if (rd) vk_rd_start();   // replaydiag (DM_VK_REPLAYDIAG=1): slots 0-8 below
#if defined(DM_SNAPRYU)
    if (dm_sdk_ounce() && nvnh_memory_policy(NVNH_POLICY_ENABLE,0)) reclaim_completed_slots();
    if (rd) vk_rd_mark(0);   // replaydiag: slot reclaim
    if (drain_async_on()) { drain_request(); if (rd) vk_rd_mark(17); }   // replay2: the drain on its own thread (slot 17: the request only)
    else { nvnc_stats cs0 = {0}; if (rd) nvnc_get_stats(&cs0);
      nvnc_drain(8192, 1024); // bounded observer, outside the submission/owner locks
      if (rd) { vk_rd_mark(17); nvnc_stats cs1 = {0}; nvnc_get_stats(&cs1); g_rd_n[18] += cs1.consumed >= cs0.consumed ? cs1.consumed - cs0.consumed : 0; } }
#else
    if (rd) vk_rd_mark(0);
#endif
    if (dm_sdk_ounce()) {
        vk_tex_archive_prepare(); vk_tex_preserve_poll(0);
        extern uint64_t g_tex_frame;
        static uint64_t budget_frame=UINT64_MAX, cache_budget;
        if (budget_frame!=g_tex_frame) {
            uint64_t use=0; cache_budget=0;
            vk_heap_worst(&use,&cache_budget); budget_frame=g_tex_frame;
            vk_tex_pressure_update(use,cache_budget);
        }
        vk_tex_trim_released(cache_budget);
    }
#if defined(DM_SNAPRYU)
    if (dm_sdk_ounce() && nvnh_memory_policy(NVNH_POLICY_ENABLE,1)) {
        const uint64_t need=nvnh_memory_policy(NVNH_POLICY_TAKE_PRESSURE,0);
        if (need) {
            vk_tex_preserve_poll(need);
            const uint64_t freed=vk_tex_reclaim_completed(need);
            nvnh_memory_policy(NVNH_POLICY_RECLAIMED,freed);
        }
    }
#endif
    if (rd) vk_rd_mark(1);   // replaydiag: texture archive / preserve / trim, memory pressure
    nvnr_lock(&g_sub_lock);
    g_sub_owned=1;
    // the next slot of the ring (g_cur is -1 between submissions, so it cannot say where the ring is: every submission took slot 0 and waited in slot_recycle
    // for the one before to finish on the GPU, which kept the replay of a frame from overlapping the GPU work of the last)
    static int next; if (next >= nslot_on()) next = 0; g_cur = next; next = (next + 1) % nslot_on(); vksub_t *s = &g_slot[g_cur];   // slot12: the slots in use
    g_main_cb = s->main;
    nvf0_submission diag = f0_submission(); g_f0_sub = &diag;
    nvf0_scope slot_wait; vk_f0_begin(&slot_wait, NVF0_SLOT_WAIT, 0);
    nvn_pwait_enter(6, "replay: a submission slot (slot_recycle, the GPU)");   // pwait
    slot_recycle(s);
    nvn_pwait_leave(6);   // pwait
    vk_f0_end(&slot_wait, 0);
    s->f0 = diag; g_f0_sub = &s->f0;
    if (rd) vk_rd_mark(2);   // replaydiag: submission lock, slot_recycle
    g_npass[g_cur] = 0;
#if defined(DM_SNAPRYU)
    s->content_sub = nvnc_sub_begin();
#endif
    s->npost = 0; s->up_used = 0; s->ngw = 0; s->ngml = 0; s->nwr = 0; s->wr_over = 0; s->wseq = 0; s->post_gen = 0; memset(s->gw_exact, 0, sizeof s->gw_exact); memset(s->gw_bm, 0, sizeof s->gw_bm); s->gw_mru[0] = s->gw_mru[1] = s->gw_mru[2] = s->gw_mru[3] = -1;   // (combined1120)
    g_pool_unknown_write_start = g_sbufu_w;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    s->main = s->mains[0]; s->nmain_used = 1; s->cb_err = 0; s->up = s->ups[0]; s->nup_used = 1; s->nmain_sent = 0; g_main_cb = s->main;
    VKCHK(nvn2_begin(s->main, &bi, "vkBeginCommandBuffer (main)")); g_cmd_gen++; g_main_dirty = 0;
    g_pool_sync_epoch = g_nsubs + 1; g_pool_demand_pending = 0;
    // Mirrors finish in completion_main before g_done is published. Keep the
    // latest-completion wait below when mirrors are enabled, but they do not
    // require scanning copied pools that this submission never uses.
    g_pool_demand_active = (pool_sync_mode() & 1) && g_pool_demand && g_pool_compare_valid &&
        !copyback_full();
    static int demand_previous = -1;
    if (demand_previous != g_pool_demand_active && dm_sdk_ounce()) {
        VKLOG("NVN2 pool demand effective: %s; mode %d, requested %d, comparison valid %d, full copyback %d, mirror completion wait %d",
            g_pool_demand_active ? "active" : "eager", pool_sync_mode(), g_pool_demand,
            g_pool_compare_valid, copyback_full(), s56_any());
        demand_previous = g_pool_demand_active;
    }
    // copied pools: what the game wrote before submitting goes into the GPU copy before any part of the submission can reach the GPU (DM_VK_CB_DRAWS sends
    // parts early; synced at the commit, those parts read the copy as the last submission left it), and only once no earlier submission still reads it
    if (rd) vk_rd_mark(3);   // replaydiag: command buffer begun
    if (rd) vk_rd_mark(4);
    pool_rdlock(); int shadow = 0, first_sync = 0; for (int i = 0; i < g_npool; i++) if (g_pool[i].shadow) { shadow = 1; first_sync |= !g_pool[i].synced; } pool_unlock();
    g_shadow_pools = shadow;
    if (rd) { vk_rd_mark(5); g_rd_n[9] += (uint64_t)g_npool; }   // replaydiag: the pool scan (slot 9 counts the pools scanned)
    uint64_t dependency = g_fence;
    if ((pool_sync_mode() & 2) && !first_sync && !s56_any() && !copyback_full()) {
        dependency = atomic_load(&g_pool_sync_fence);
        if (dependency > g_fence) dependency = g_fence;
    }
    if (shadow) {
      if (dependency < g_fence) g_pool_sync_narrow++; else g_pool_sync_fullwait++;
      uint64_t t0 = now_ns();
      nvf0_scope pool_wait, pool_sync; vk_f0_begin(&pool_wait, NVF0_POOL_WAIT, 0);
      if (dependency && !mtl_wait(dependency, ~0ull)) die("[vk] copied-pool synchronization dependency did not complete");
      vk_f0_end(&pool_wait, 0);
      uint64_t t1 = now_ns(); vk_f0_begin(&pool_sync, NVF0_POOL_SYNC, 0);
      vk_pools_sync(NULL); vk_f0_end(&pool_sync, 0); uint64_t t2 = now_ns();   // completion includes copy-back, not just the GPU fence
      g_ns_subwait += t1 - t0; g_ns_poolsync += t2 - t1; }   // r30: measured (NPARK: GPU 50 %)
    if (rd) vk_rd_mark(6);   // replaydiag: copied-pool wait and sync
    g_nsubs++; pool_budget();   // r78
    if (rd) vk_rd_mark(7);   // replaydiag: pool_budget
    if (g_tsq) { vkCmdResetQueryPool(s->main, g_tsq, 2 * (uint32_t)g_cur, 2); vkCmdWriteTimestamp(s->main, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_tsq, 2 * (uint32_t)g_cur); }
    g_ptn[g_cur] = 0;
    g_pt_open[g_cur] = 0;
    gpupart_begin(s);   // gpupart
    // On first use (and after a dropped submission) initialize the entire range.
    // Afterwards only the prefix written by the last use needs another reset.
    uint32_t cq_reset = s->queries_initialized ? (uint32_t)s->ncq : CQ;
    uint32_t oq_reset = s->queries_initialized ? (uint32_t)(s->noq < OQ ? s->noq : OQ) : OQ;
    if (g_cq && cq_reset) vkCmdResetQueryPool(s->main, g_cq, (uint32_t)g_cur * CQ, cq_reset);
    s->ncq = 0;
    s->noq = 0; if (g_oq) { if (g_oq_active >= 0) { VKRED_ONCE(99, "occlusion query still active at a submission start"); g_oq_active = -1; } if (oq_reset) vkCmdResetQueryPool(s->main, g_oq, (uint32_t)g_cur * OQ, oq_reset); }
    const uint32_t pass_reset = s->queries_initialized ? s->pass_queries_written : PASSQ * 2;
    if (pass_times_on() && pass_reset)
        vkCmdResetQueryPool(s->main, g_pq, (uint32_t)g_cur * PASSQ * 2, pass_reset);
    s->pass_queries_written = 0;
    g_npass[g_cur] = 0;
    vk_exec_reset();
    if (g_occdiag || g_occ2) occ_sub_begin();
    if (rd) vk_rd_mark(8);   // replaydiag: timestamps, query resets, the rest
    ss_begun();   // s15
}
extern int nvn_in_vpool(uint64_t a);
void mtl_sub_event(volatile uint32_t *val, uint32_t mode, uint32_t v) {
    if (dm_sdk_ounce() && val && !vk_pool_of((uint64_t)(uintptr_t)val, 4)) {
        uint64_t avail = 0, pa = nvn_vpool_phys((uint64_t)(uintptr_t)val, &avail);
        if (pa && avail >= 4) val = (volatile uint32_t *)(uintptr_t)pa;
        else if (nvn_in_vpool((uint64_t)(uintptr_t)val)) return;
    }
    post((post_op){1, val, mode, v, 0, 0, -1});
}
static void oq_end(void) {   // inside the pass (or outside, for none) the query was begun in
    if (g_occ2 >= 2) { vk_occ2_end(); return; }
    if (g_occ2) { occ2_span_end(); return; }
    if (g_oq_active < 0) return;
    vkCmdEndQuery(vk_cmd(), g_oq, (uint32_t)g_oq_active); post((post_op){4, NULL, 0, g_oq_epoch, 0, 0, g_oq_active}); g_oq_active = -1;
}
void vk_oq_draw(VkCommandBuffer cb) {   // gfx_vk_exec.c draw and draw_indexed, with the pass open
    if (g_occ2) return;
    if (!g_oq || !g_oq_counting || g_oq_active >= 0) return;
    vksub_t *s = cur();
    if (s->noq >= OQ) { if (g_oq_lost_ep != g_oq_epoch) { g_oq_lost_ep = g_oq_epoch; post((post_op){4, NULL, 1, g_oq_epoch, 0, 0, -1}); } VKRED_ONCE(100, "occlusion queries: more than %d passes counted in one submission", OQ); if (g_occdiag) occd_ovf(); return; }
    g_oq_active = g_cur * OQ + s->noq++; vkCmdBeginQuery(cb, g_oq, (uint32_t)g_oq_active, g_oq_flags);
}
void vk_oq_pass_end(void) { oq_end(); }
static void occ2_reset_at(void); static uint64_t g_od_sub_rst;
void vk_oq_reset(uint32_t type) {
    if (g_occ2 >= 2) { if (type == NVN_COUNTER_TYPE_SAMPLES_PASSED) { occ2_reset(); g_od_sub_rst++; } return; }
    if (!g_oq || type != NVN_COUNTER_TYPE_SAMPLES_PASSED) return;
    oq_end(); g_oq_epoch++; g_oq_counting = 1;
    if (g_occ2) occ2_reset_at();
}
// rptfix (OoT 11-21; HeyListen engine/gpu/vk/vk_replay.cpp NOP_REPORT_COUNTER): counter reports written into the game's memory as the replay reaches them, in stream
// order, instead of by the completion thread after the submission's fence. OoT reads report words that are new every frame; written after the fence, a read before
// that found the memory's old value: its sun visibility followed the occlusion counts (the light trembled; DM_VK_OQ=0 "much better", not gone, its constant still late),
// and the completion thread's ~1,500-2,000 occlusion writes a frame held the submission slots (4-5 ms of the replay's wait).
static uint64_t gpu_ticks(void);
uint64_t guest_ns(void);
int64_t vk_occ_fixed(void) {
    static int64_t v = INT64_MIN;
    if (v == INT64_MIN) {
        const char *e = getenv("DM_VK_OCC_FIXED");
        int def = 4096;
#if defined(DM_SNAPRYU)
        int nvnh_oot_upscale_standin(void);
        if (nvnh_oot_upscale_standin()) def = 0;
#endif
        v = e && *e ? atoll(e) : def; if (v < 0) v = -1;
        VKLOG("rptfix: occlusion reports %s (DM_VK_OCC_FIXED=<n>; -1 real queries written after the fence)", v >= 0 ? "a constant written at replay" : "real queries, written after the fence"); }
    return v;
}
static int ts_replay_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_TS_REPLAY"); v = e && *e == '1'; if (v) VKLOG("rptfix: timestamps written at replay on a 0.1 x clock from each present (DM_VK_TS_REPLAY=1)"); } return v; }
int vk_ts_replay_on(void) { return ts_replay_on(); }
uint64_t g_rpt_now, g_rpt_late;   // reports written at replay; left to the completion thread (a GPU write over them in flight)
typedef struct { uint64_t addr, v0, ticks, gwseq; uint32_t type, wseq, npost, ord; } rpt_q;
static rpt_q *g_rq; static uint32_t g_nrq, g_caprq; uint64_t g_rq_flushes, g_rq_runs, g_rq_lo, g_rq_hi;   // lo/hi: the queued reports' bytes (sub_gpu_wrote)
static int rpt_batch_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_RPT_BATCH"); v = !(e && *e == '0'); VKLOG("replay2: replay-time reports %s (DM_VK_RPT_BATCH=%d)", v ? "queued and written once per submission" : "written one by one (rptfix)", v); } return v; }
void vk_rpt_flush(void);
static int report_now(uint64_t addr, uint64_t v0, uint64_t ticks, uint32_t type, int batch) {
    int vk_gpu_pending(uint64_t a, uint64_t n);
    if (addr && batch && rpt_batch_on() && g_cur >= 0) {   // replay2
        vksub_t *s = cur(); extern uint64_t g_gw_seq;
        if (g_nrq == g_caprq) { uint32_t c = g_caprq ? 2 * g_caprq : 1024; void *p = realloc(g_rq, (size_t)c * sizeof *g_rq); if (!p) goto one; g_rq = p; g_caprq = c; }
        if (!g_nrq || addr < g_rq_lo) g_rq_lo = addr; if (!g_nrq || addr + 16 > g_rq_hi) g_rq_hi = addr + 16;
        g_rq[g_nrq] = (rpt_q){addr, v0, ticks, g_gw_seq, type, s->wseq, (uint32_t)s->npost, g_nrq}; g_nrq++; s->post_gen++;
        return 1;
    }
one:
    if (!addr || vk_gpu_pending(addr, 16)) { g_rpt_late++; return 0; }
    if (type & RQ_HALF) {   // occ-s2: placeholder visible count (4096) until GPU occ2_resolve writes the true count
#if defined(DM_SNAPRYU)
        nvnc_cpu(addr, 16, NVNC_GPU_WRITEBACK);
#endif
        const uint64_t v = 4096;
        dm_guest_write_prepare((void *)(uintptr_t)addr, 16);
        memcpy((void *)(uintptr_t)addr, &v, 8);
        memcpy((void *)(uintptr_t)(addr + 8), &ticks, 8);
        g_rpt_now++; return 1;
    }
    const uint64_t rec[2] = {v0, ticks};
#if defined(DM_SNAPRYU)
    nvnc_cpu(addr, sizeof rec, NVNC_GPU_WRITEBACK);
#endif
    dm_guest_write_prepare((void *)(uintptr_t)addr, sizeof rec);
    memcpy((void *)(uintptr_t)addr, rec, sizeof rec);
    g_rpt_now++; return 1;
}
static uint64_t ts_replay_ticks(void) {   // HeyListen's: base = this present's first report; then 0.1 x the real time since
    extern uint64_t g_tex_frame; static uint64_t frame = UINT64_MAX, base;
    const uint64_t ns = guest_ns(); if (frame != g_tex_frame) { frame = g_tex_frame; base = ns; }
    return nvn_timestamp_from_ns(base + (ns - base) / 10);
}
int vk_occ_keyed_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_OCC_KEYED"); v = !(e && *e == '0') && vk_occ_fixed() >= 0;
    VKLOG("occkey: occlusion reports %s (DM_VK_OCC_KEYED=%s)", v ? "take the real count of the same report one frame before, written at replay" : "as DM_VK_OCC_FIXED says", e && *e ? e : "1 (default)"); } return v; }
enum { OCCK_N = 8192 };
typedef struct { uint64_t key, frame, val; } occk_e;
static occk_e g_occk[OCCK_N]; static pthread_mutex_t g_occk_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_occk_hit, g_occk_miss, g_occk_put, g_occk_flip, g_occk_zero, g_occk_logf, g_occk_ahit;
uint64_t g_occ_key, g_occ_key2;   // gfx_vk_exec.c (key2: occaddr): the key of the report being replayed (0: none)
static int occk_get(uint64_t key, uint64_t frame, uint64_t *v, int count) {
    int ok = 0; pthread_mutex_lock(&g_occk_mu);
    for (unsigned k = 0, i = (unsigned)(key * 0x9E3779B97F4A7C15ull >> 51); k < 16; k++, i = (i + 1) & (OCCK_N - 1)) {
        const occk_e *e = &g_occk[i]; if (e->key != key) { if (!e->key) break; continue; }
        if (e->frame + 3 >= frame) { *v = e->val; ok = 1; } break; }
    if (count || ok) { if (ok) { g_occk_hit++; g_occk_zero += !*v; } else g_occk_miss++; }
    pthread_mutex_unlock(&g_occk_mu);
    extern uint64_t g_tex_frame;
    if (g_tex_frame >= g_occk_logf + 600) { g_occk_logf = g_tex_frame;
        if (dm_perf_log_on())
            VKLOG("occkey: last 600 presents: reports with a count of their key %llu (of them 0 samples %llu; by their own address, occaddr, %llu), without one (the fixed value) %llu; counts stored %llu, zero/non-zero flips of a key %llu",
                  (unsigned long long)g_occk_hit, (unsigned long long)g_occk_zero, (unsigned long long)g_occk_ahit, (unsigned long long)g_occk_miss, (unsigned long long)g_occk_put, (unsigned long long)g_occk_flip);
        g_occk_hit = g_occk_zero = g_occk_miss = g_occk_put = g_occk_flip = g_occk_ahit = 0; }
    return ok;
}
static void occk_put(uint64_t key, uint64_t frame, uint64_t v) {   // the completion thread
    pthread_mutex_lock(&g_occk_mu);
    occk_e *best = NULL;
    for (unsigned k = 0, i = (unsigned)(key * 0x9E3779B97F4A7C15ull >> 51); k < 16; k++, i = (i + 1) & (OCCK_N - 1)) {
        occk_e *e = &g_occk[i]; if (e->key == key || !e->key) { best = e; break; } if (!best || e->frame < best->frame) best = e; }
    if (best->key == key) { if (frame < best->frame) { pthread_mutex_unlock(&g_occk_mu); return; } g_occk_flip += (best->val != 0) != (v != 0); }
    best->key = key; best->frame = frame; best->val = v; g_occk_put++;
    pthread_mutex_unlock(&g_occk_mu);
}
static int occ_land_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_OCC_LAND"); v = e && *e == '1';
    VKLOG("occland: occlusion reports %s (DM_VK_OCC_LAND=%s)", v ? "keyed at replay, then the submission's own count written after its fence" : "keyed at replay only", e && *e ? e : "0 (default)"); } return v; }
void mtl_sub_counter(uint64_t addr, uint32_t type) {
    if (dm_sdk_ounce() && addr && !vk_pool_of(addr, 16)) {
        uint64_t avail = 0, pa = nvn_vpool_phys(addr, &avail);
        if (pa && avail >= 16) addr = pa;
        else if (nvn_in_vpool(addr)) return;
    }
    if (type == NVN_COUNTER_TYPE_SAMPLES_PASSED && g_occ2 >= 2) { occ2_report(addr); return; }
    vksub_t *s = cur(); int q = -1;
    if (type == NVN_COUNTER_TYPE_SAMPLES_PASSED && g_oq && vk_occ_keyed_on()) {   // occkey
        static int addr_on = -1; if (addr_on < 0) { const char *e = getenv("DM_VK_OCC_ADDR"); addr_on = !(e && *e == '0'); VKLOG("occaddr: a report's own address first %s (DM_VK_OCC_ADDR)", addr_on ? "on" : "off"); }
        extern uint64_t g_tex_frame, g_occ_key2; const uint64_t key = g_occ_key, key2 = addr_on ? g_occ_key2 : 0; uint64_t v;
        if (key2 && occk_get(key2, g_tex_frame, &v, 0)) g_occk_ahit++;
        else if (!key || !occk_get(key, g_tex_frame, &v, 1)) v = (uint64_t)vk_occ_fixed();
        const int ok = report_now(addr, v, gpu_ticks(), type, 1);
        post_op o = {2, NULL, ok ? 7u : 0u, g_oq_epoch, addr, type, -1, 0, key, g_tex_frame, key2};
        oq_end(); post(o);   // the real count for the table (mode 0: not written at replay, written as before)
        return;
    }
    if (type == NVN_COUNTER_TYPE_SAMPLES_PASSED && vk_occ_fixed() >= 0 && report_now(addr, (uint64_t)vk_occ_fixed(), gpu_ticks(), type, 1)) return;   // rptfix (replay2: queued)
    if (type != NVN_COUNTER_TYPE_SAMPLES_PASSED && type != 0 && type != 0x10 && report_now(addr, 0, gpu_ticks(), type, 1)) return;   // rptfix: not measured, 0 (replay2: queued)
    if ((type == 0 || type == 0x10) && ts_replay_on()) { const uint64_t t = ts_replay_ticks(); if (report_now(addr, DM_GAME_RENDER_COND ? 0 : t, t, type, 0)) return; }   // rptfix test (not queued: its fallback is a GPU timestamp)
    if (g_oq && type == NVN_COUNTER_TYPE_SAMPLES_PASSED) { oq_end(); post((post_op){2, NULL, 0, g_oq_epoch, addr, type, -1}); return; }
    if (g_cq && (type == 0 || type == 0x10) && s->ncq < CQ) { q = g_cur * CQ + s->ncq++; vkCmdWriteTimestamp(vk_cmd(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_cq, (uint32_t)q); }
    post((post_op){2, NULL, 0, 0, addr, type, q});
}

// ---------------- occ-s1 / occ-s2 / occ-s3: stream-order GPU occlusion resolve & conditional rendering ----------------
int g_vk_hqr;
enum { OCC2_RING = 1 << 16, OCC2_CHUNK = 1 << 12, OCC2_NCK = OCC2_RING / OCC2_CHUNK };
static VkQueryPool g_occ2_q; static PFN_vkResetQueryPool g_occ2_hreset;
static struct { uint64_t lap, fence; } g_occ2_ck[OCC2_NCK];
static uint64_t g_occ2_win_lo;
static uint64_t g_o2_bits[OCC2_RING / 64];
static struct { uint64_t q, sub_q, sub_max, resets, waits, wait_ns, red, longw, lost, cb_off; } g_o2;
static int g_occ2_redn;
static void occ2_red(const char *what, uint64_t a, uint64_t b) { g_o2.red++; if (g_occ2_redn++ < 16) VKLOG("[RED] occ-s1: %s (%llu, %llu)", what, (unsigned long long)a, (unsigned long long)b); }
static int occ2_s2_init(int want);
static void occ2_init(void) {
    const char *e = getenv("DM_VK_OCC2");
    int want = 0;
#if defined(DM_SNAPRYU)
    { int nvnh_oot_upscale_standin(void); if (!(e && *e) && nvnh_oot_upscale_standin()) { e = "s3"; VKLOG("occ-s3: Ocarina of Time title default (DM_VK_OCC2 unset; =0 the old path)"); } }
    if (!(e && *e) && nvnh_opt(NVNH_OPT_OCC_S3)) {
        e = "s3";
        VKLOG("occ-s3: title default from its policy (occ_s3; DM_VK_OCC2=0 the old path)");
    }
#endif
    if (!(e && *e)) {
        e = "s3";
        VKLOG("occ-s3: default for every title (occs3all; DM_VK_OCC2=0 the old path)");
    }
    if (e && *e) {
        if ((e[0] == 's' || e[0] == 'S') && e[1] >= '1' && e[1] <= '3' && !e[2]) want = e[1] - '0';
        else if (strcmp(e, "0")) want = -1;
    }
    if (want < 0) VKLOG("[RED] occ-s2: DM_VK_OCC2=%s is not known in this build (0, s1, s2, s3): the old path", e);
    if (want <= 0) return;
    if (want == 1 && !g_oq) { VKLOG("occ-s1: DM_VK_OCC2=s1 not taken: the old path has no occlusion queries to compare with"); return; }
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_OCCLUSION, OCC2_RING};
    if (vkCreateQueryPool(V.dev, &qi, NULL, &g_occ2_q) != VK_SUCCESS) { g_occ2_q = VK_NULL_HANDLE; VKLOG("[RED] occ-s1: the 64K occlusion query ring could not be made: the old path"); return; }
    if (g_vk_hqr) { g_occ2_hreset = (PFN_vkResetQueryPool)vkGetDeviceProcAddr(V.dev, "vkResetQueryPool"); if (!g_occ2_hreset) g_occ2_hreset = (PFN_vkResetQueryPool)vkGetDeviceProcAddr(V.dev, "vkResetQueryPoolEXT"); }
    if (want >= 2) { g_occ2 = occ2_s2_init(want); if (g_occ2 < 2) { g_occ2 = 0; VKLOG("[RED] occ-s2: DM_VK_OCC2=s%d not taken (above): the old path", want); } return; }
    g_occ2 = 1;
    VKLOG("occ-s1: DM_VK_OCC2=s1: one occlusion query per draw by stream serial (ring %d, chunks of %d)", OCC2_RING, OCC2_CHUNK);
}
static int occ2_prep(uint64_t lo, uint64_t hi) {
    if (hi <= lo) return 1;
    const uint64_t cur_f = g_fence + 1; int ok = 1;
    for (uint64_t c = lo / OCC2_CHUNK; c <= (hi - 1) / OCC2_CHUNK; c++) {
        const unsigned i = (unsigned)(c % OCC2_NCK); const uint64_t lap = c / OCC2_NCK + 1;
        if (g_occ2_ck[i].lap == lap) continue;
        if (g_occ2_ck[i].lap > lap) { ok = 0; continue; }
        const uint64_t f = g_occ2_ck[i].fence;
        if (f >= cur_f) { occ2_red("a chunk's previous lap is still in the open submission: its draws not counted", c, f); ok = 0; continue; }
        if (f > vk_fence_done()) { const uint64_t t0 = now_ns(); g_o2.waits++;
            if (!mtl_wait(f, 2000000000ull)) { occ2_red("the wait for a chunk's previous lap did not end in 2 s: its draws not counted", c, f); ok = 0; continue; }
            g_o2.wait_ns += now_ns() - t0; }
        if (g_occ2_hreset) g_occ2_hreset(V.dev, g_occ2_q, i * OCC2_CHUNK, OCC2_CHUNK);
        else vkCmdResetQueryPool(vk_upload_cmd(), g_occ2_q, i * OCC2_CHUNK, OCC2_CHUNK);
        memset(&g_o2_bits[i * (OCC2_CHUNK / 64)], 0, OCC2_CHUNK / 8);
        __atomic_store_n(&g_occ2_ck[i].lap, lap, __ATOMIC_RELEASE); g_occ2_ck[i].fence = cur_f; g_o2.resets++;
    }
    return ok;
}
static void occ2_mark(uint64_t lo, uint64_t hi) {
    if (hi <= lo) return; const uint64_t cur_f = g_fence + 1;
    for (uint64_t c = lo / OCC2_CHUNK; c <= (hi - 1) / OCC2_CHUNK; c++) g_occ2_ck[c % OCC2_NCK].fence = cur_f;
}
void vk_occ2_end(void) {
    if (g_occ2_act < 0) return;
    if (g_cur >= 0 && g_occ2_cb != g_slot_main_cb()) g_o2.cb_off++;
    vkCmdEndQuery(g_occ2_cb, g_occ2_q, (uint32_t)g_occ2_act); g_occ2_act = -1;
}
void vk_occ2_begin(VkCommandBuffer cb, uint64_t ser) {
    if (!g_occ2) return;
    const int counting = g_occ2 >= 2 ? occ2_counting() : g_oq_counting;
    if (!counting) return;
    if (g_occ2 == 1) { if (g_oq_active < 0) { g_oq_active = OQ_S1SPAN; g_occ2_slo = ser; }
        g_occ2_shi = ser + 1; }
    if (g_occ2_act >= 0) vk_occ2_end();
    const unsigned i = (unsigned)(ser / OCC2_CHUNK % OCC2_NCK); const uint64_t lap = ser / OCC2_RING + 1; const uint32_t slot = (uint32_t)(ser % OCC2_RING);
    if (g_occ2_ck[i].lap != lap && !occ2_prep(ser, ser + 1)) return;
    g_occ2_ck[i].fence = g_fence + 1; g_o2.q++; g_o2.sub_q++; g_o2_bits[slot >> 6] |= 1ull << (slot & 63);
    g_occ2_act = (int)slot; g_occ2_cb = cb;
    vkCmdBeginQuery(cb, g_occ2_q, (uint32_t)g_occ2_act, g_oq_flags);
}
static void occ2_span_end(void) {
    vk_occ2_end();
    if (g_oq_active != OQ_S1SPAN) return;
    (void)occ2_prep(g_occ2_slo, g_occ2_shi); occ2_mark(g_occ2_slo, g_occ2_shi);
    post((post_op){4, NULL, 2, g_oq_epoch, g_occ2_slo, 0, -1, 0, g_occ2_shi}); g_oq_active = -1;
}
static void occ2_reset_at(void) { g_occ2_win_lo = vk_occ2_serial(); }
static uint64_t *g_o2buf;
static uint64_t occ2_sum(uint64_t lo, uint64_t hi, uint64_t *unrec) {
    if (!g_o2buf && !(g_o2buf = malloc(2 * sizeof *g_o2buf * OCC2_RING))) { if (unrec) *unrec += hi - lo; return 0; }
    uint64_t sum = 0, un = 0;
    while (lo < hi) { const uint32_t f = (uint32_t)(lo % OCC2_RING); const uint32_t n = (uint32_t)(hi - lo < OCC2_RING - f ? hi - lo : OCC2_RING - f);
        const VkResult r = vkGetQueryPoolResults(V.dev, g_occ2_q, f, n, (size_t)n * 16, g_o2buf, 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (r != VK_SUCCESS && r != VK_NOT_READY) un += n;
        else for (uint32_t k = 0; k < n; k++) { if (g_o2buf[2 * k + 1]) sum += g_o2buf[2 * k]; else un++; }
        lo += n; }
    if (unrec) *unrec += un;
    return sum;
}
static uint64_t g_od_ft[16], g_od_frames, g_od_slow;
static void occd_present(void) {
    extern uint64_t g_tex_frame; static uint64_t t0; const uint64_t t = now_ns(), pf = g_tex_frame;
    if (t0) { uint64_t ns = t - t0; if (ns >= 1ull << 40) ns = (1ull << 40) - 1;
        __atomic_store_n(&g_od_ft[pf & 15], (pf & 0xffffff) << 40 | ns, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_od_frames, 1, __ATOMIC_RELAXED); if (ns > 33000000ull) __atomic_fetch_add(&g_od_slow, 1, __ATOMIC_RELAXED); }
    t0 = t;
}
typedef struct { uint64_t a, f, pf, ser, nsub; uint32_t res; } occd_w;
typedef struct { uint64_t pg, f; } occd_pg;
enum { ODW_N = 1 << 15 };
static occd_w *g_odw; static occd_pg *g_odp; static uint32_t g_odw_n, g_odp_n; static uint64_t g_odw_full;
static int g_odw_lost;
static inline uint32_t odh(uint64_t k) { return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 49); }
static occd_w *odw_find(uint64_t a) { for (uint32_t i = odh(a >> 4), k = 0; k < ODW_N; k++, i = (i + 1) & (ODW_N - 1)) { if (g_odw[i].a == a) return &g_odw[i]; if (!g_odw[i].a) return NULL; } return NULL; }
static occd_pg *odp_find(uint64_t pg) { for (uint32_t i = odh(pg), k = 0; k < ODW_N; k++, i = (i + 1) & (ODW_N - 1)) { if (g_odp[i].pg == pg + 1) return &g_odp[i]; if (!g_odp[i].pg) return NULL; } return NULL; }
#if defined(DM_SNAPRYU)
// Full report history (including resolved entries), independent of the
// live pending list. Rebuilt by the same sequence of inserts as g_odp.
static struct { uint64_t lo, hi; uint32_t pages; } g_oot_odp;
#endif
static void odw_put(const occd_w *w) {
    uint32_t i = odh(w->a >> 4); while (g_odw[i].a && g_odw[i].a != w->a) i = (i + 1) & (ODW_N - 1);
    if (!g_odw[i].a) g_odw_n++; g_odw[i] = *w;
    const uint64_t pg = w->a >> 12; uint32_t j = odh(pg); while (g_odp[j].pg && g_odp[j].pg != pg + 1) j = (j + 1) & (ODW_N - 1);
    if (!g_odp[j].pg) {
#if defined(DM_SNAPRYU)
        if (nvnh_oot_gpu_active()) {
            if (!g_odp_n || pg < g_oot_odp.lo) g_oot_odp.lo = pg;
            if (!g_odp_n || pg > g_oot_odp.hi) g_oot_odp.hi = pg;
            g_oot_odp.pages++;
        }
#endif
        g_odp_n++; g_odp[j].pg = pg + 1; g_odp[j].f = 0;
    }
    if (w->f > g_odp[j].f) g_odp[j].f = w->f;
}
static void occd_rebuild(void) {
    const uint64_t done = vk_fence_done(); occd_w *old = malloc(sizeof *old * ODW_N); if (!old) return;
    memcpy(old, g_odw, sizeof *old * ODW_N); memset(g_odw, 0, sizeof *g_odw * ODW_N); memset(g_odp, 0, sizeof *g_odp * ODW_N); g_odw_n = g_odp_n = 0;
#if defined(DM_SNAPRYU)
    g_oot_odp.pages = 0;
#endif
    for (uint32_t i = 0; i < ODW_N; i++) if (old[i].a && old[i].f > done) odw_put(&old[i]);
    free(old);
}
static void occd_word_add(uint64_t a, uint64_t ser) {
    extern uint64_t g_tex_frame;
    if (!a) return;
    if (!g_odw) { g_odw = calloc(ODW_N, sizeof *g_odw); g_odp = calloc(ODW_N, sizeof *g_odp); if (!g_odw || !g_odp) { free(g_odw); free(g_odp); g_odw = NULL; g_odp = NULL; return; } }
    if ((g_odw_n + 1) * 2 > ODW_N || (g_odp_n + 1) * 2 > ODW_N) occd_rebuild();
    if ((g_odw_n + 1) * 2 > ODW_N || (g_odp_n + 1) * 2 > ODW_N) { g_odw_full++; g_odw_lost = 1; return; }
    const occd_w w = {a, g_fence + 1, g_tex_frame, ser, g_nsubs, 0}; odw_put(&w);
}
static struct { uint64_t reads, hit, words, sub[3], pres[3], dmin, dsum; } g_odr[4];
void vk_occd_read(uint64_t a, uint64_t n, int kind) {
    extern uint64_t g_tex_frame;
    if (!g_odw || !n || kind < 0 || kind > 3) return;
    g_odr[kind].reads++;
    const uint64_t done = vk_fence_done(); const occd_w *best = NULL; uint64_t nw = 0;
    uint64_t pg = a >> 12, pg1 = (a + n - 1) >> 12; if (pg1 - pg > 4096) pg1 = pg + 4096;
#if defined(DM_SNAPRYU)
    // Only clip empty prefixes/suffixes. Test the original capped range
    // and retain the full scan for incomplete or mixed-title indexes.
    if (g_odp_n && g_oot_odp.pages == g_odp_n && nvnh_oot_gpu_active()) {
        if (pg < g_oot_odp.lo) pg = g_oot_odp.lo;
        if (pg1 > g_oot_odp.hi) pg1 = g_oot_odp.hi;
    }
#endif
    for (; pg <= pg1; pg++) { const occd_pg *p = odp_find(pg); if (!p || p->f <= done) continue;
        const uint64_t lo = (pg << 12 > a ? pg << 12 : a) & ~15ull, hi = (pg + 1) << 12 < a + n ? (pg + 1) << 12 : a + n;
        for (uint64_t w = lo; w < hi; w += 16) { const occd_w *e = odw_find(w); if (!e || e->f <= done) continue;
            if (g_occ2 >= 2 && kind && e->res) continue;
            nw++; if (!best || e->ser > best->ser) best = e; } }
    if (!best) return;
    const uint64_t ds = g_nsubs - best->nsub, dp = g_tex_frame - best->pf, dd = vk_occ2_serial() - best->ser;
    g_odr[kind].hit++; g_odr[kind].words += nw; g_odr[kind].sub[ds > 2 ? 2 : ds]++; g_odr[kind].pres[dp > 2 ? 2 : dp]++;
    if (g_odr[kind].hit == 1 || dd < g_odr[kind].dmin) g_odr[kind].dmin = dd; g_odr[kind].dsum += dd;
}
int vk_occ_report_words(uint64_t a, uint64_t n) {
    if (!g_odw) return -1;
    int c = 0;
    for (uint64_t w = a & ~15ull; w < a + n && w < a + (64u << 10); w += 16) c += odw_find(w) != NULL;
    return c;
}
static uint64_t g_od_sub_rep, g_od_sub_ser0, g_od_sub_pe0, g_od_ovf_sub, g_od_ovf_n, g_od_ovf_at[4];
static void occd_ovf(void) {
    if (g_od_ovf_sub == g_nsubs) return;
    g_od_ovf_sub = g_nsubs; g_od_ovf_at[0] = vk_occ2_serial() - g_od_sub_ser0; g_od_ovf_at[1] = g_vk_pends - g_od_sub_pe0; g_od_ovf_at[2] = g_od_sub_rep; g_od_ovf_at[3] = g_od_sub_rst;
}

#include "occ2_resolve_comp.spv.h"
enum { O2_NREC = 1 << 16, O2_NBASE = 4096, O2_NCP = 4096, O2_NEAR = 1024, O2_NQ = 64, O2_NSTG = 1 << 15 };
enum { O2W_RES = 0, O2W_REC = OCC2_RING * 4, O2W_BASE = O2W_REC + O2_NREC * 4, O2W_PRED = O2W_BASE + O2_NBASE * 2, O2W_STG = O2W_PRED + O2_NREC + O2_NCP, O2W_N = O2W_STG + O2_NSTG * 4 };
_Static_assert(O2W_REC == 262144 && O2W_BASE == 524288 && O2W_PRED == 532480 && O2W_STG == 602112, "occ-s2 / occ-s3fast: layout matches occ2_resolve.comp");
static struct { VkBuffer buf; VkDeviceMemory mem; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int zeroed; } g_o2r;
static PFN_vkCmdCopyQueryPoolResults g_o2_cqr; static PFN_vkCmdBeginConditionalRenderingEXT g_o3_cbeg; static PFN_vkCmdEndConditionalRenderingEXT g_o3_cend;
typedef struct { uint64_t addr, ticks, rseq, lo, hi; uint32_t base, incomplete; } o2_rep;
typedef struct { uint32_t t; uint64_t a, b; uint32_t c, incomplete; } o2_opd;
typedef struct { uint32_t pw; o2_opd x, y; } o2_cond;
static o2_rep *g_o2p; static uint32_t g_o2p_n, g_o2p_cap;
#if defined(DM_SNAPRYU)
// Replay-thread only. A disjoint interval rules out every 16-byte report in
// the pending list. Overlap, gaps and wrapping addresses keep the exact scan.
static struct { uint64_t lo, hi; int valid; } g_oot_pending;
static void oot_pending_append(uint64_t addr) {
    if (!nvnh_oot_gpu_active() || addr > UINT64_MAX - 16) {
        g_oot_pending.valid = 0;
    } else if (!g_o2p_n) {
        g_oot_pending.lo = addr;
        g_oot_pending.hi = addr + 16;
        g_oot_pending.valid = 1;
    } else if (g_oot_pending.valid) {
        if (addr < g_oot_pending.lo) g_oot_pending.lo = addr;
        if (addr + 16 > g_oot_pending.hi) g_oot_pending.hi = addr + 16;
    }
}
static int oot_pending_disjoint(uint64_t addr, uint64_t size) {
    return g_oot_pending.valid && size <= UINT64_MAX - addr &&
           (addr >= g_oot_pending.hi || addr + size <= g_oot_pending.lo) &&
           nvnh_oot_gpu_active();
}
#endif
static o2_cond g_o2q[O2_NQ]; static uint32_t g_o2q_n;
static struct { uint64_t rseq1, fence; uint32_t pi; uint8_t st; } g_o2s[O2_NREC];
static struct { uint64_t lo, cut; uint32_t base; int counting; } g_o2w = {0, 0, ~0u, 0};
int vk_occ2_is_counting(void) { return g_occ2 >= 2 && g_o2w.counting; }
static uint64_t g_o2_rseq; static uint32_t g_o2_nb, g_o3_ncp; static int g_o2_forcing;
static struct { uint64_t rep, nores, longw, res[O2R_N], defer, disp, slots, empty, words, copies, runs, dup, outside, adv, over;
                uint64_t kept, qruns, regions, ns, bars, must; } g_o2c;
static struct { uint64_t pf, f; } g_o2_pff[16];
static struct { uint64_t waits, ns, unreach, skip; } g_o2b;
static struct { uint64_t forced, defer, outring, waits, wait_ns, blocks; } g_o3;
enum { O3F_RING = 32, O3F_NA = 256 };
typedef struct { uint64_t pf; uint32_t ms10, ev, drawn, skip, flips, bw, bskip, res, gpuc, nfa; uint64_t bns, fa[4]; uint8_t spike; } o3f_fr;
static struct {
    o3f_fr r[O3F_RING]; uint64_t tprev, dtprev, bw, bns, bskip, res, gpuc;
    struct { uint64_t pf; uint8_t spike; } spk[64];
    struct { uint64_t a; int last; uint8_t kind; uint32_t ecur, fcur; uint64_t espk, ecalm, fspk, fcalm; } at[O3F_NA]; uint32_t nat, full;
    uint64_t frames, spikes, ev[2], fl[2], bw2[2], bns2[2], sw[2], slow;
} g_o3f;
static int g_o2_redn;
static void o2_red(const char *what, uint64_t a, uint64_t b) { if (g_o2_redn++ < 16) VKLOG("[RED] occ-s2: %s (%#llx, %llu)", what, (unsigned long long)a, (unsigned long long)b); }
void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
static int occ2_s2_init(int want) {
    int lvl = want;
    g_o2_cqr = (PFN_vkCmdCopyQueryPoolResults)vkGetDeviceProcAddr(V.dev, "vkCmdCopyQueryPoolResults");
    if (!g_o2_cqr) { VKLOG("[RED] occ-s2: the device has no vkCmdCopyQueryPoolResults"); return 0; }
    if (lvl >= 3) {
        int ext = 0;
#if defined(DM_SNAPRYU)
        if (g_imp_set) ext = imp_has("VK_EXT_conditional_rendering");
#endif
        if (ext) {
            g_o3_cbeg = (PFN_vkCmdBeginConditionalRenderingEXT)vkGetDeviceProcAddr(V.dev, "vkCmdBeginConditionalRenderingEXT");
            g_o3_cend = (PFN_vkCmdEndConditionalRenderingEXT)vkGetDeviceProcAddr(V.dev, "vkCmdEndConditionalRenderingEXT");
        }
        if (!g_o3_cbeg || !g_o3_cend) {
            g_o3_cbeg = NULL; g_o3_cend = NULL; lvl = 2;
            VKLOG("occ-s3: VK_EXT_conditional_rendering is %s on the device: DM_VK_OCC2=s3 runs as s2 (render conditions on the CPU, as before)", ext ? "enabled but its entry points are missing" : "not enabled");
        }
    }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)O2W_N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                             (lvl >= 3 ? VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT : 0), VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &g_o2r.buf)) { g_o2r.buf = VK_NULL_HANDLE; VKLOG("[RED] occ-s2: the resolve buffer could not be made"); return 0; }
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_o2r.buf, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)};
    if (vkAllocateMemory(V.dev, &ai, NULL, &g_o2r.mem) || vkBindBufferMemory(V.dev, g_o2r.buf, g_o2r.mem, 0)) { VKLOG("[RED] occ-s2: no device-local memory for the resolve buffer"); return 0; }
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_o2r.dsl)) { VKLOG("[RED] occ-s2: descriptor set layout failed"); return 0; }
    vk_dsl_register(g_o2r.dsl, b, 2);
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_o2r.dsl, 0, NULL};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_o2r.pl)) { VKLOG("[RED] occ-s2: pipeline layout failed"); return 0; }
    VkShaderModule m; VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof occ2_resolve_comp_spv, occ2_resolve_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) { VKLOG("[RED] occ-s2: shader module failed"); return 0; }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_o2r.pl, VK_NULL_HANDLE, -1};
    const VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_o2r.pipe); vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { g_o2r.pipe = VK_NULL_HANDLE; VKLOG("[RED] occ-s2: compute pipeline failed (%d)", r); return 0; }
    VKLOG("occ-s%d: DM_VK_OCC2=s%d: samples-passed reports resolved on the GPU in stream order (per-draw queries on the 64K ring, chunks reset %s, %s; one copy of the query results, one compute "
          "dispatch and the guest words copied from a device-local ring per resolve point; no atomics), the counter word written by the GPU only, the old substitutes off on this path%s; "
          "landing bound: the previous present's reports land before each present (log every 600 presents)", lvl, want,
          g_occ2_hreset ? "from the host" : "by vkCmdResetQueryPool in the part's upload command buffer", g_oq_flags ? "precise" : "not precise (no occlusionQueryPrecise)",
          lvl >= 3 ? "; render conditions on such reports evaluated by the GPU (VK_EXT_conditional_rendering)" : "");
    return lvl;
}
static int occ2_counting(void) { return g_o2w.counting; }
uint64_t vk_occ2_rseq(void) { return g_o2_rseq; }
static void occ2_reset(void) {
    vk_occ2_end(); const uint64_t s = vk_occ2_serial();
    g_o2w.lo = g_o2w.cut = s; g_o2w.base = ~0u; g_o2w.counting = 1;
}
static int occ2_run_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_OCC_RUN");
        v = !(e && *e == '0');
        VKLOG("occ-s3: samples-passed reports before any reset open the counting window: %s (DM_VK_OCC_RUN)", v ? "on" : "off");
    }
    return v;
}
static void occ2_run_start(uint64_t ser) {
    if (!occ2_run_on()) return;
    g_o2w.lo = g_o2w.cut = ser; g_o2w.base = ~0u; g_o2w.counting = 1;
    static int said; if (!said++) VKLOG("occ-s3: a samples-passed report came before any reset: the counting window opens at it (the game compares its reports)");
}
static void occ2_report(uint64_t addr) {
    extern uint64_t g_tex_frame;
    vk_occ2_end();
    const uint64_t ser = vk_occ2_serial(), rs = g_o2_rseq++, ticks = gpu_ticks();
    (void)report_now(addr, 0, ticks, NVN_COUNTER_TYPE_SAMPLES_PASSED | RQ_HALF, 1);
    o2_rep r = {addr, ticks, rs, ser, ser, ~0u, 0};
    if (g_o2w.counting) { r.lo = g_o2w.cut; r.base = g_o2w.base; } else { g_o2c.nores++; occ2_run_start(ser); }
    if (g_o2p_n == g_o2p_cap) { const uint32_t c = g_o2p_cap ? 2 * g_o2p_cap : 1024; void *p = realloc(g_o2p, (size_t)c * sizeof *g_o2p); if (!p) die("[vk] occ-s2: no memory for the pending reports"); g_o2p = p; g_o2p_cap = c; }
    if (g_o2p_n >= O2_NREC / 2) { g_o2c.over++; o2_red("more than 32K reports since the last resolve point (one pass): their records would collide", addr, g_o2p_n); }
    const unsigned i = (unsigned)(rs % O2_NREC); g_o2s[i].rseq1 = rs + 1; g_o2s[i].st = 1; g_o2s[i].pi = g_o2p_n; g_o2s[i].fence = g_fence + 1;
#if defined(DM_SNAPRYU)
    oot_pending_append(addr);
#endif
    g_o2p[g_o2p_n++] = r; g_o2c.rep++; g_od_sub_rep++;
    occd_word_add(addr, ser);
    { const unsigned k = (unsigned)(g_tex_frame & 15); if (g_o2_pff[k].pf != g_tex_frame) { g_o2_pff[k].pf = g_tex_frame; g_o2_pff[k].f = 0; } g_o2_pff[k].f = g_fence + 1; }
}
static int o2_cmp_addr(const void *x, const void *y) { const o2_rep *a = *(o2_rep *const *)x, *b = *(o2_rep *const *)y; return a->addr < b->addr ? -1 : a->addr > b->addr ? 1 : a->rseq < b->rseq ? -1 : a->rseq > b->rseq; }
typedef struct { VkBuffer b; VkBufferCopy r; } o2_cp;
static int o2_cmp_buf(const void *x, const void *y) { const o2_cp *a = x, *b = y; const uintptr_t p = (uintptr_t)a->b, q = (uintptr_t)b->b; return p < q ? -1 : p > q ? 1 : a->r.dstOffset < b->r.dstOffset ? -1 : a->r.dstOffset > b->r.dstOffset; }
static void o2_put_opd(uint32_t *w, const o2_opd *o) {
    w[0] = o->t;
    if (o->t == 0) { w[1] = (uint32_t)o->a; w[2] = (uint32_t)(o->a >> 32); }
    else if (o->t == 1) w[1] = (uint32_t)o->a;
    else { w[1] = (uint32_t)(o->a % OCC2_RING); w[2] = (uint32_t)(o->b - o->a); w[3] = o->c; }
}
#include "gfx_vk_oot_occlusion.inc"
typedef struct { uint64_t lo, hi; } o2_run;
static int o2_cmp_run(const void *x, const void *y) { const o2_run *a = x, *b = y; return a->lo < b->lo ? -1 : a->lo > b->lo; }
enum { O2_GAP = 256 };
void vk_gpu_wrote(uint64_t a, uint64_t n);
static void occ2_resolve(int why) {
    if (g_occ2 < 2 || g_cur < 0 || !g_o2r.pipe) return;
    const uint64_t now = vk_occ2_serial();
    const int adv = g_o2w.counting && now - g_o2w.cut > OCC2_RING / 4;
    if (!g_o2p_n && !g_o2q_n && !adv) return;
    const uint64_t t0 = now_ns();
    const int oot = oot_occ_enabled();
    uint64_t lo = UINT64_MAX, hi = 0;
#define O2_SPAN(l, h) do { if ((h) > (l)) { if ((l) < lo) lo = (l); if ((h) > hi) hi = (h); } } while (0)
    for (uint32_t i = 0; i < g_o2p_n; i++) O2_SPAN(g_o2p[i].lo, g_o2p[i].hi);
    for (uint32_t i = 0; i < g_o2q_n; i++) { if (g_o2q[i].x.t == 2) O2_SPAN(g_o2q[i].x.a, g_o2q[i].x.b); if (g_o2q[i].y.t == 2) O2_SPAN(g_o2q[i].y.a, g_o2q[i].y.b); }
    if (adv) O2_SPAN(g_o2w.cut, now);
#undef O2_SPAN
    if (hi > lo && now - lo > OCC2_RING - OCC2_CHUNK) {
        const uint64_t nlo = now - (OCC2_RING - OCC2_CHUNK); o2_red("a samples-passed window longer than the ring between two resolve points: its oldest draws not counted", nlo, now - lo);
        for (uint32_t i = 0; i < g_o2p_n; i++) {
            o2_rep *r = &g_o2p[i];
            if (r->hi <= r->lo || r->lo >= nlo) continue;
            r->incomplete = 1;
            r->lo = nlo < r->hi ? nlo : r->hi;
            g_o2c.longw++;
        }
        for (uint32_t i = 0; i < g_o2q_n; i++) {
            o2_opd *ops[] = {&g_o2q[i].x, &g_o2q[i].y};
            for (unsigned j = 0; j < 2; j++) {
                o2_opd *op = ops[j];
                if (op->t != 2 || op->a >= nlo || op->a == op->b) continue;
                op->incomplete = 1;
                op->a = nlo < op->b ? nlo : op->b;
            }
        }
        lo = nlo;
    }
    static o2_run *rn; static uint32_t rn_cap; uint32_t nr = 0;
    { const uint32_t rmax = g_o2p_n + 2 * g_o2q_n + 1;
      if (rmax > rn_cap) { void *p = realloc(rn, sizeof *rn * rmax); if (!p) die("[vk] occ-s3fast: no memory for a resolve's runs"); rn = p; rn_cap = rmax; } }
#define O2_RUN(l, h) do { if ((h) > (l)) { rn[nr].lo = (l); rn[nr].hi = (h); nr++; } } while (0)
    for (uint32_t i = 0; i < g_o2p_n; i++) O2_RUN(g_o2p[i].lo, g_o2p[i].hi);
    for (uint32_t i = 0; i < g_o2q_n; i++) { if (g_o2q[i].x.t == 2) O2_RUN(g_o2q[i].x.a, g_o2q[i].x.b); if (g_o2q[i].y.t == 2) O2_RUN(g_o2q[i].y.a, g_o2q[i].y.b); }
    if (adv) O2_RUN(g_o2w.cut < lo ? lo : g_o2w.cut, now);
#undef O2_RUN
    if (nr > 1) qsort(rn, nr, sizeof *rn, o2_cmp_run);
    { uint32_t m = 0;
      for (uint32_t i = 0; i < nr; i++) {
          if (m && rn[i].lo <= rn[m - 1].hi + O2_GAP) { if (rn[i].hi > rn[m - 1].hi) rn[m - 1].hi = rn[i].hi; continue; }
          rn[m++] = rn[i]; }
      nr = m; }
    VkCommandBuffer cb = vk_cmd();
    vk_occ2_end();
    int adv_bad = 0;
    { int unsafe = 0;
      static uint8_t *rbad; static uint32_t rbad_cap;
      if (nr > rbad_cap) { void *p = realloc(rbad, nr); if (!p) die("[vk] occaudit: no memory for a resolve's run flags"); rbad = p; rbad_cap = nr; }
      for (uint32_t r = 0; r < nr; r++) {
          rbad[r] = 0;
          (void)occ2_prep(rn[r].lo, rn[r].hi); occ2_mark(rn[r].lo, rn[r].hi);
          for (uint64_t s = rn[r].lo; s < rn[r].hi; s++) { const uint32_t k = (uint32_t)(s % OCC2_RING);
              if (g_occ2_ck[k / OCC2_CHUNK].lap != s / OCC2_RING + 1) { unsafe = 1; rbad[r] = 1; continue; }
              if (g_o2_bits[k >> 6] >> (k & 63) & 1) continue;
              if (oot) oot_occ_mark_empty(s);
              vkCmdBeginQuery(cb, g_occ2_q, k, 0); vkCmdEndQuery(cb, g_occ2_q, k); g_o2_bits[k >> 6] |= 1ull << (k & 63); g_o2c.empty++; } }
      if (unsafe) {
          o2_red("a resolve's span holds slots of a chunk not reset for their lap: the windows over them counted empty", lo, hi - lo);
#define O2_BAD(l, h) ({ int _b = 0; for (uint32_t _r = 0; _r < nr && !_b; _r++) _b = rbad[_r] && (l) < rn[_r].hi && rn[_r].lo < (h); _b; })
          for (uint32_t i = 0; i < g_o2p_n; i++) {
              o2_rep *r = &g_o2p[i];
              if (r->hi > r->lo && O2_BAD(r->lo, r->hi)) { r->incomplete = 1; r->lo = r->hi; }
          }
          for (uint32_t i = 0; i < g_o2q_n; i++) {
              o2_opd *ops[] = {&g_o2q[i].x, &g_o2q[i].y};
              for (unsigned j = 0; j < 2; j++) {
                  o2_opd *op = ops[j];
                  if (op->t == 2 && op->a < op->b && O2_BAD(op->a, op->b)) { op->incomplete = 1; op->a = op->b; }
              }
          }
          if (adv && O2_BAD(g_o2w.cut, now)) adv_bad = 1;
#undef O2_BAD
          { uint32_t m = 0; for (uint32_t r = 0; r < nr; r++) if (!rbad[r]) rn[m++] = rn[r]; nr = m; }
          if (!nr) lo = hi = now; } }
    static o2_rep **srt; static uint32_t srt_cap; static o2_cp *cps; static VkBufferCopy *rgs; static struct { uint64_t lo, hi; } *runs; static uint32_t *stg;
    if (g_o2p_n > srt_cap) { void *a = realloc(srt, sizeof *srt * g_o2p_n), *b2 = a ? realloc(cps, sizeof *cps * g_o2p_n) : NULL; if (a) srt = a; if (b2) cps = b2;
        void *c2 = b2 ? realloc(rgs, sizeof *rgs * g_o2p_n) : NULL; if (c2) rgs = c2; void *d2 = c2 ? realloc(runs, sizeof *runs * g_o2p_n) : NULL; if (d2) runs = d2;
        void *e2 = d2 ? realloc(stg, sizeof *stg * g_o2p_n) : NULL; if (e2) stg = e2;
        if (!a || !b2 || !c2 || !d2 || !e2) die("[vk] occ-s2: no memory for a resolve's copies"); srt_cap = g_o2p_n; }
    uint32_t ncp = 0, nrun = 0, nstg = 0;
    for (uint32_t i = 0; i < g_o2p_n; i++) { srt[i] = &g_o2p[i]; stg[i] = ~0u; }
    if (g_o2p_n > 1) qsort(srt, g_o2p_n, sizeof *srt, o2_cmp_addr);
    for (uint32_t i = 0; i < g_o2p_n; i++) {
        const o2_rep *r = srt[i];
        if (i + 1 < g_o2p_n && srt[i + 1]->addr == r->addr) { g_o2c.dup++; continue; }
        VkBuffer db; VkDeviceSize dof;
        if (!r->addr || !vk_buf_at(r->addr, 16, &db, &dof)) { g_o2c.outside++; o2_red("a samples-passed report outside the memory pools: not written", r->addr, r->rseq); continue; }
        VkDeviceSize src;
        if (nstg < O2_NSTG) { stg[r - g_o2p] = nstg; src = (VkDeviceSize)(O2W_STG + 4 * nstg) * 4; nstg++; }
        else src = (VkDeviceSize)(O2W_REC + 4 * (r->rseq % O2_NREC)) * 4;
        cps[ncp++] = (o2_cp){db, {src, dof, 16}};
        if (nrun && runs[nrun - 1].hi == r->addr) runs[nrun - 1].hi = r->addr + 16; else { runs[nrun].lo = r->addr; runs[nrun].hi = r->addr + 16; nrun++; }
        if (g_odw) { occd_w *w = odw_find(r->addr); if (w) w->res = 1; }
    }
    const uint32_t ne = g_o2p_n + g_o2q_n + (adv ? 1u : 0u);
    const VkDeviceSize al = V.props.limits.minStorageBufferOffsetAlignment ? V.props.limits.minStorageBufferOffsetAlignment : 16, pbytes = (VkDeviceSize)(4 + 16 * ne) * 4;
    VkBuffer pb; VkDeviceSize po; uint32_t *P = vk_scratch(pbytes, al, &pb, &po); memset(P, 0, (size_t)pbytes); P[0] = ne;
    VkPipeline pipeline = g_o2r.pipe;
    uint32_t k = 0;
    for (uint32_t i = 0; i < g_o2p_n; i++, k++) { const o2_rep *r = &g_o2p[i]; uint32_t *e = P + 4 + 16 * k;
        e[0] = 0; e[1] = (uint32_t)(r->lo % OCC2_RING); e[2] = (uint32_t)(r->hi - r->lo); e[3] = r->base; e[4] = (uint32_t)(r->rseq % O2_NREC); e[5] = (uint32_t)r->ticks; e[6] = (uint32_t)(r->ticks >> 32);
        e[7] = stg[i];
        if (oot && (r->incomplete || oot_occ_unknown(r->lo, r->hi, r->base))) {
            e[8] = 1;
            pipeline = g_oot_occ_pipe;
            g_oot_occ_reports++;
        }
    }
    for (uint32_t i = 0; i < g_o2q_n; i++, k++) {
        uint32_t *e = P + 4 + 16 * k;
        e[0] = 2; e[1] = g_o2q[i].pw;
        o2_put_opd(e + 2, &g_o2q[i].x);
        o2_put_opd(e + 8, &g_o2q[i].y);
        if (oot) {
            oot_occ_operand(e + 2, &g_o2q[i].x);
            oot_occ_operand(e + 8, &g_o2q[i].y);
        }
    }
    if (adv) { uint32_t *e = P + 4 + 16 * k; const uint32_t bo = g_o2_nb++ % O2_NBASE; const uint64_t c0 = adv_bad ? now : g_o2w.cut < lo ? lo : g_o2w.cut;
        if (c0 != g_o2w.cut) g_o2c.longw++;
        if (oot) {
            g_oot_occ_base_unknown[bo] = c0 != g_o2w.cut || oot_occ_unknown(c0, now, g_o2w.base);
            g_oot_occ_base_fence = g_fence + 1;
        }
        e[0] = 1; e[1] = (uint32_t)(c0 % OCC2_RING); e[2] = (uint32_t)(now - c0); e[3] = g_o2w.base; e[4] = bo; g_o2w.cut = now; g_o2w.base = bo; g_o2c.adv++; }
    vk_bar_flush(cb);
    vk_pass_ts(0, 0, 0, VK_TS_OCC2, 0);
    if (!g_o2r.zeroed) { vkCmdFillBuffer(cb, g_o2r.buf, 0, VK_WHOLE_SIZE, 0); g_o2r.zeroed = 1;
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); g_o2c.bars++; }
    if (nr) { S63_WORK_0(); tl_nondraw++;
        const VkQueryResultFlags fl = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT;
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t f0 = (uint32_t)(rn[r].lo % OCC2_RING); const uint64_t n = rn[r].hi - rn[r].lo; const uint32_t n0 = (uint32_t)(n < (uint64_t)(OCC2_RING - f0) ? n : (uint64_t)(OCC2_RING - f0));
            g_o2_cqr(cb, g_occ2_q, f0, n0, g_o2r.buf, (VkDeviceSize)(O2W_RES + 4 * f0) * 4, 16, fl); g_o2c.qruns++;
            if (n > n0) { g_o2_cqr(cb, g_occ2_q, 0, (uint32_t)(n - n0), g_o2r.buf, (VkDeviceSize)O2W_RES * 4, 16, fl); g_o2c.qruns++; }
            g_o2c.slots += n; } }
    { VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); g_o2c.bars++; }
    VkDescriptorSet set = vk_alloc_set(g_o2r.dsl);
    VkDescriptorBufferInfo bi[2] = {{pb, po, pbytes}, {g_o2r.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL},
                                  {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL}};
    vkUpdateDescriptorSets(V.dev, 2, wr, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_o2r.pl, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, (ne + 63) / 64, 1, 1); g_o2c.disp++;
    vk_img_barrier_all(cb); g_o2c.bars++;
    uint32_t nreg = 0;
    if (ncp > 1) qsort(cps, ncp, sizeof *cps, o2_cmp_buf);
    for (uint32_t i = 0; i < ncp;) { uint32_t j = i, m = 0;
        while (j < ncp && cps[j].b == cps[i].b) {
            if (m && rgs[m - 1].dstOffset + rgs[m - 1].size == cps[j].r.dstOffset && rgs[m - 1].srcOffset + rgs[m - 1].size == cps[j].r.srcOffset) rgs[m - 1].size += cps[j].r.size;
            else rgs[m++] = cps[j].r;
            j++; }
        vkCmdCopyBuffer(cb, g_o2r.buf, cps[i].b, m, rgs); g_o2c.copies++; nreg += m; i = j; }
    if (ncp) { vk_img_barrier_all(cb); g_o2c.bars++; }
    vk_pass_ts(1, 0, 0, VK_TS_OCC2, 0);
    for (uint32_t i = 0; i < nrun; i++) vk_gpu_wrote(runs[i].lo, runs[i].hi - runs[i].lo);
    g_o2c.words += ncp; g_o2c.runs += nrun; g_o2c.regions += nreg; g_o2c.res[why < O2R_N ? why : 0]++;
    for (uint32_t i = 0; i < g_o2p_n; i++) { const unsigned s = (unsigned)(g_o2p[i].rseq % O2_NREC); if (g_o2s[s].rseq1 == g_o2p[i].rseq + 1) { g_o2s[s].st = 2; g_o2s[s].fence = g_fence + 1; } }
#if defined(DM_SNAPRYU)
    g_oot_pending.valid = 0;
#endif
    g_o2p_n = 0; g_o2q_n = 0; g_odw_lost = 0;
    g_o2c.ns += now_ns() - t0; g_o3f.res++;
}
static int occ2_must(void) {
    const uint64_t now = vk_occ2_serial();
    if (g_o2q_n) return 1;
    if (g_o2w.counting && now - g_o2w.cut > OCC2_RING / 4) return 1;
    if (g_o2p_n >= O2_NREC / 8) return 1;
    if (g_o2p_n && now - g_o2p[0].lo > OCC2_RING / 2) return 1;
    return 0;
}
static void occ2_opp(int why) {
    if (g_occ2 < 2 || (!g_o2p_n && !g_o2q_n && !(g_o2w.counting && vk_occ2_serial() - g_o2w.cut > OCC2_RING / 4))) return;
    if (g_o2_forcing) { occ2_resolve(O2R_FORCED); return; }
    const int must = occ2_must();
    if (must || vk_o3p_want(vk_occ2_serial(), g_o2p_n ? g_o2p[0].rseq : g_o2_rseq, g_o2_rseq)) { if (must) g_o2c.must++; occ2_resolve(why); }
    else g_o2c.kept++;
}
void vk_occ2_pass_end(void) { occ2_opp(O2R_PASS); }
void vk_occ2_opp(void) { occ2_opp(O2R_PASS); }
static int occ2_unres_in(uint64_t a, uint64_t n) {
    if (g_occ2 < 2 || !g_o2p_n || !n) return 0;
    if (!g_odw || g_odw_lost || n / 16 > g_o2p_n) {
#if defined(DM_SNAPRYU)
        if (oot_pending_disjoint(a, n)) return 0;
#endif
        for (uint32_t i = 0; i < g_o2p_n; i++)
            if (g_o2p[i].addr < a + n && a < g_o2p[i].addr + 16) return 1;
        return 0;
    }
    const uint64_t done = vk_fence_done(); uint64_t pg = a >> 12, pg1 = (a + n - 1) >> 12;
    for (; pg <= pg1; pg++) { const occd_pg *p = odp_find(pg); if (!p || p->f <= done) continue;
        const uint64_t lo = (pg << 12 > a ? pg << 12 : a) & ~15ull, hi = (pg + 1) << 12 < a + n ? (pg + 1) << 12 : a + n;
        for (uint64_t w = lo; w < hi; w += 16) { const occd_w *e = odw_find(w); if (e && e->f > done && !e->res) return 1; } }
    return 0;
}
int vk_occ2_unres_in(uint64_t a, uint64_t n) { return occ2_unres_in(a, n); }
static void occ2_consume(uint64_t a, uint64_t n, int dst) {
    (void)dst;
    if (g_occ2 < 2 || !n || !occ2_unres_in(a, n)) return;
    vk_end_pass_land(); occ2_resolve(O2R_READ);
}
void vk_occ2_bind_read(uint64_t a, uint64_t n) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_OCC_BINDREAD");
        on = !(e && *e == '0');
        if (g_occ2 >= 2) VKLOG("occ-s3: buffer binds over a pending report resolve it first: %s (DM_VK_OCC_BINDREAD)", on ? "on" : "off");
    }
    if (on) occ2_consume(a, n, 0);
}
static void occ2_overwrite(uint64_t a, uint64_t n) {
    vk_rc_occ_overwrite(a, n);
}
static void occ2_dropped(void) {
    const uint64_t cur_f = g_fence + 1; uint32_t n = 0;
    for (unsigned i = 0; i < OCC2_NCK; i++) if (g_occ2_ck[i].fence == cur_f) {
        g_occ2_ck[i].lap = 0;
        memset(&g_o2_bits[i * (OCC2_CHUNK / 64)], 0, OCC2_CHUNK / 8);
        if (g_oot_occ_pipe) memset(g_oot_occ_empty + i * (OCC2_CHUNK / 64), 0, (OCC2_CHUNK / 64) * sizeof *g_oot_occ_empty);
        n++;
    }
    if (g_oot_occ_base_fence == cur_f && g_o2w.base != UINT32_MAX)
        g_oot_occ_base_unknown[g_o2w.base] = 1;
    for (unsigned i = 0; i < O2_NREC; i++) if (g_o2s[i].st && g_o2s[i].fence == cur_f) g_o2s[i].st = 0;
#if defined(DM_SNAPRYU)
    g_oot_pending.valid = 0;
#endif
    g_o2p_n = 0; g_o2q_n = 0; g_odw_lost = 0;
    if (n) o2_red("a refused submission: its query ring chunks are reset again before their next use", cur_f, n);
}
static void occ2_bound(void) {
    extern uint64_t g_tex_frame; const uint64_t pf = g_tex_frame;
    if (!pf) return;
    const unsigned k = (unsigned)((pf - 1) & 15); if (g_o2_pff[k].pf != pf - 1 || !g_o2_pff[k].f) return;
    const uint64_t f = g_o2_pff[k].f; if (f <= vk_fence_done()) return;
    if (f > mtl_last_fence()) { g_o2b.unreach++; return; }
    { extern volatile long dm_env_gen; static long gen = -1; static int on = 1;
      if (gen != dm_env_gen) { gen = dm_env_gen; const char *e = getenv("DM_VK_OCC_BOUND"); const int n = !(e && *e == '0');
          if (n != on) VKLOG("occ-s3fast: landing bound %s (DM_VK_OCC_BOUND, live)", n ? "on: the previous present's reports land before each present" : "off (A/B): not waited for, counted as would-wait"); on = n; }
      if (!on) { g_o2b.skip++; g_o3f.bskip++; return; } }
    const uint64_t t0 = now_ns(); const int landed = mtl_wait(f, 2000000000ull); g_o2b.waits++; g_o2b.ns += now_ns() - t0;
    if (!landed) o2_red("occaudit #12: the landing bound gave up after 2 s: the previous present's reports not landed when the guest goes on", f, vk_fence_done());
    g_o3f.bw++; g_o3f.bns += now_ns() - t0;
}
void vk_end_pass(void);
static void o3_force(void) {
    const uint64_t r0 = g_o2c.res[O2R_FORCED];
    g_o2_forcing = 1; vk_end_pass(); if (g_o2p_n || g_o2q_n) occ2_resolve(O2R_FORCED); g_o2_forcing = 0;
    if (g_o2c.res[O2R_FORCED] != r0) g_o3.forced++;
}
static int o3_in(uint64_t r) { return r < g_o2_rseq && g_o2_rseq - r <= O2_NREC - O2_NEAR && g_o2s[r % O2_NREC].rseq1 == r + 1 && g_o2s[r % O2_NREC].st; }
static void o3_opd(o2_opd *o, uint64_t r) {
    const unsigned i = (unsigned)(r % O2_NREC);
    if (g_o2s[i].st == 1) { const o2_rep *p = &g_o2p[g_o2s[i].pi]; *o = (o2_opd){2, p->lo, p->hi, p->base, p->incomplete}; }
    else *o = (o2_opd){1, i, 0, 0, 0};
}
int vk_occ3_pred(const vk_occ3_q *q, uint32_t *off) {
    if (g_occ2 < 3 || !g_o3_cbeg) return 0;
    if (!o3_in(q->rx) || (q->yrep && !o3_in(q->ry))) { g_o3.outring++; return 0; }
    const unsigned ix = (unsigned)(q->rx % O2_NREC);
    if (!q->yrep && !q->yc) {
        if (g_o2s[ix].st == 1) { o3_force(); if (g_o2s[ix].st == 1) { g_o3.defer++; return 0; } }
        *off = (uint32_t)(O2W_PRED + ix) * 4; g_o3f.gpuc++; return 1;
    }
    if (g_o2q_n == O2_NQ) o3_force();
    if (g_o2q_n == O2_NQ) { g_o3.defer++; return 0; }
    o2_cond c; c.pw = O2_NREC + g_o3_ncp++ % O2_NCP; o3_opd(&c.x, q->rx);
    if (q->yrep) o3_opd(&c.y, q->ry); else c.y = (o2_opd){0, q->yc, 0, 0, 0};
    g_o2q[g_o2q_n++] = c;
    o3_force();
    if (g_o2q_n) { g_o3.defer++; return 0; }
    *off = (uint32_t)(O2W_PRED + c.pw) * 4; g_o3f.gpuc++; return 1;
}
int vk_occ3_wait(uint64_t r) {
    if (g_occ2 < 2) return 0;
    const unsigned i = (unsigned)(r % O2_NREC); if (g_o2s[i].rseq1 != r + 1 || g_o2s[i].st != 2) return 0;
    const uint64_t f = g_o2s[i].fence; if (f <= vk_fence_done()) return 1;
    if (f > mtl_last_fence()) return 0;
    const uint64_t t0 = now_ns(); const int ok = mtl_wait(f, 2000000000ull); g_o3.waits++; g_o3.wait_ns += now_ns() - t0; return ok;
}
void vk_occ3_begin(VkCommandBuffer cb, uint32_t off, int inv) {
    const VkConditionalRenderingFlagsEXT fl = inv ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
    VkConditionalRenderingBeginInfoEXT bi = {VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, NULL, g_o2r.buf, off, fl};
    g_o3_cbeg(cb, &bi); __atomic_fetch_add(&g_o3.blocks, 1, __ATOMIC_RELAXED);
}
void vk_occ3_end(VkCommandBuffer cb) { if (g_o3_cend) g_o3_cend(cb); }
static o3f_fr *o3f_cur(void) { extern uint64_t g_tex_frame; o3f_fr *e = &g_o3f.r[g_tex_frame % O3F_RING]; if (e->pf != g_tex_frame + 1) { memset(e, 0, sizeof *e); e->pf = g_tex_frame + 1; } return e; }
void vk_o3f_cond_note(uint64_t addr, int kind, int skip) {
    if (g_occ2 < 2) return;
    o3f_fr *e = o3f_cur(); e->ev++; if (skip) e->skip++; else e->drawn++;
    uint32_t h = (uint32_t)((addr >> 4) * 0x9E3779B1u) & (O3F_NA - 1);
    for (uint32_t k = 0; k < O3F_NA; k++, h = (h + 1) & (O3F_NA - 1)) {
        if (g_o3f.at[h].a == addr) break;
        if (!g_o3f.at[h].a) { if (g_o3f.nat * 4 >= O3F_NA * 3) { g_o3f.full++; return; } g_o3f.at[h].a = addr; g_o3f.at[h].last = -1; g_o3f.at[h].kind = (uint8_t)kind; g_o3f.nat++; break; } }
    if (g_o3f.at[h].a != addr) { g_o3f.full++; return; }
    g_o3f.at[h].ecur++;
    if (g_o3f.at[h].last >= 0 && g_o3f.at[h].last != (skip != 0)) { g_o3f.at[h].fcur++; e->flips++; if (e->nfa < 4) e->fa[e->nfa++] = addr; }
    g_o3f.at[h].last = skip != 0;
}
static void o3f_present(void) {
    extern uint64_t g_tex_frame; const uint64_t t = now_ns(), pf = g_tex_frame;
    o3f_fr *e = o3f_cur(); e->bw = (uint32_t)g_o3f.bw; e->bns = g_o3f.bns; e->bskip = (uint32_t)g_o3f.bskip; e->res = (uint32_t)g_o3f.res; e->gpuc = (uint32_t)g_o3f.gpuc;
    g_o3f.bw = 0; g_o3f.bns = 0; g_o3f.bskip = 0; g_o3f.res = 0; g_o3f.gpuc = 0;
    int spike = 0;
    if (g_o3f.tprev) { const uint64_t dt = t - g_o3f.tprev; e->ms10 = (uint32_t)(dt / 100000ull);
        spike = dt > 33000000ull || (g_o3f.dtprev && 2 * dt > 3 * g_o3f.dtprev); g_o3f.dtprev = dt; g_o3f.frames++; g_o3f.spikes += (uint64_t)spike; }
    g_o3f.tprev = t; e->spike = (uint8_t)spike; g_o3f.spk[pf & 63].pf = pf + 1; g_o3f.spk[pf & 63].spike = (uint8_t)spike;
    g_o3f.ev[spike] += e->ev; g_o3f.fl[spike] += e->flips; g_o3f.bw2[spike] += e->bw; g_o3f.bns2[spike] += e->bns; g_o3f.sw[spike] += e->bw > 0; g_o3f.slow += e->ms10 > 330;
    for (uint32_t i = 0; i < O3F_NA; i++) if (g_o3f.at[i].a && (g_o3f.at[i].ecur || g_o3f.at[i].fcur)) {
        if (spike) { g_o3f.at[i].espk += g_o3f.at[i].ecur; g_o3f.at[i].fspk += g_o3f.at[i].fcur; } else { g_o3f.at[i].ecalm += g_o3f.at[i].ecur; g_o3f.at[i].fcalm += g_o3f.at[i].fcur; }
        g_o3f.at[i].ecur = g_o3f.at[i].fcur = 0; }
}
static void occ2_log(double f, uint64_t ne, uint64_t ng) {
    uint64_t gh = 0, gw = 0; for (int i = 0; i < 4; i++) { gh += g_odr[i].hit; gw += g_odr[i].words; }
    const uint64_t gpn = __atomic_load_n(&g_o2_gpu_ns, __ATOMIC_RELAXED), gpc = __atomic_load_n(&g_o2_gpu_n, __ATOMIC_RELAXED);
    static uint64_t gpn0, gpc0;
    const uint64_t sm = g_o2.sub_max > g_o2.sub_q ? g_o2.sub_max : g_o2.sub_q, red = g_o2.red + g_o2c.longw + g_o2c.outside + g_o2c.over + g_o2.cb_off + gh;
    uint64_t np = 0; for (int i = 0; i < O2R_N; i++) np += g_o2c.res[i];
    const int L = g_occ2;
    if (dm_perf_log_on() || red) {
        VKLOG("%socc-s%d (1/3) last %.0f presents: samples-passed reports %llu (%.0f a frame), written by the GPU %llu (dup %llu); resolve points %llu (%.1f a frame): pass %llu, part %llu, sub %llu, forced %llu, read %llu; empty queries %llu",
              red ? "[RED] " : "", L, f, (unsigned long long)g_o2c.rep, g_o2c.rep / f, (unsigned long long)g_o2c.words, (unsigned long long)g_o2c.dup, (unsigned long long)np, np / f,
              (unsigned long long)g_o2c.res[O2R_PASS], (unsigned long long)g_o2c.res[O2R_PART], (unsigned long long)g_o2c.res[O2R_SUB], (unsigned long long)g_o2c.res[O2R_FORCED], (unsigned long long)g_o2c.res[O2R_READ], (unsigned long long)g_o2c.empty);
        char gp[96]; if (gpc > gpc0) snprintf(gp, sizeof gp, "%.3f ms a frame", (gpn - gpn0) / 1e6 / f); else snprintf(gp, sizeof gp, "not measured");
        VKLOG("%socc-s%d (2/3) per-draw queries %.0f a frame (max sub %llu, resets %llu, ring waits %llu); landing waits %llu (%.2f ms); RED (longw %llu, outside %llu, over %llu, ring %llu, cboff %llu, early-gpu-read %llu/%llu); replay %.2f ms, GPU %.2f ms, resolve CPU %.3f ms, GPU %s",
              red ? "[RED] " : "", L, g_o2.q / f, (unsigned long long)sm, (unsigned long long)g_o2.resets, (unsigned long long)g_o2.waits, (unsigned long long)g_o2b.waits, g_o2b.ns / 1e6,
              (unsigned long long)g_o2c.longw, (unsigned long long)g_o2c.outside, (unsigned long long)g_o2c.over, (unsigned long long)g_o2.red, (unsigned long long)g_o2.cb_off, (unsigned long long)gh, (unsigned long long)gw,
              ne / 1e6 / f, ng / 1e6 / f, g_o2c.ns / 1e6 / f, gp);
        vk_o3p_log(f);
        if (g_occ2 >= 3) { const uint64_t c[6] = {g_o3.forced, g_o3.defer, g_o3.outring, g_o3.waits, g_o3.wait_ns, g_o3.blocks}; vk_occ3_exec_log(f, c); }
    }
    if (g_oot_occ_reports) {
        VKLOG("oot-occlusion: %llu incomplete visibility reports used 4096 in the last %.0f presents",
              (unsigned long long)g_oot_occ_reports, f);
        g_oot_occ_reports = 0;
    }
    gpn0 = gpn; gpc0 = gpc;
    memset(&g_o2c, 0, sizeof g_o2c); memset(&g_o2b, 0, sizeof g_o2b); memset(&g_o3, 0, sizeof g_o3); memset(g_odr, 0, sizeof g_odr); g_odw_full = 0;
    const uint64_t sq = g_o2.sub_q; memset(&g_o2, 0, sizeof g_o2); g_o2.sub_q = sq;
    g_o3f.frames = g_o3f.spikes = g_o3f.slow = 0; memset(g_o3f.sw, 0, sizeof g_o3f.sw); memset(g_o3f.ev, 0, sizeof g_o3f.ev); memset(g_o3f.fl, 0, sizeof g_o3f.fl); memset(g_o3f.bw2, 0, sizeof g_o3f.bw2); memset(g_o3f.bns2, 0, sizeof g_o3f.bns2);
    for (uint32_t i = 0; i < O3F_NA; i++) { g_o3f.at[i].espk = g_o3f.at[i].ecalm = g_o3f.at[i].fspk = g_o3f.at[i].fcalm = 0; }
    g_o3f.full = 0;
}
extern struct { uint64_t draws, skip_prog, skip_rt, skip_pipe, passes, folded, dispatches, pipes_built, rt_kept, ns_exec, ns_desc, ns_pipe, max_pass_draws; } g_vkst;
static void occ_log(double f) {
    static uint64_t ne0, ng0;
    const uint64_t ne = g_vkst.ns_exec, ng = g_gpu_ns;
    if (g_occ2 >= 2) occ2_log(f, ne - ne0, ng - ng0);
    ne0 = ne; ng0 = ng;
}
static void occ_sub_begin(void) {
    extern uint64_t g_tex_frame;
    if (g_occdiag && g_od_ovf_sub && g_od_ovf_sub + 1 == g_nsubs && g_od_ovf_n < 32) { g_od_ovf_n++;
        VKLOG("[RED] occ-s0: occlusion query overflow context: submission %llu (present %llu)", (unsigned long long)g_od_ovf_sub, (unsigned long long)g_tex_frame); }
    g_od_sub_ser0 = vk_occ2_serial(); g_od_sub_pe0 = g_vk_pends; g_od_sub_rep = 0; g_od_sub_rst = 0;
    if (g_occ2) { if (g_occ2_act >= 0) { occ2_red("a per-draw query still active at a submission start", (uint64_t)g_occ2_act, g_nsubs); g_occ2_act = -1; }
        if (g_o2.sub_q > g_o2.sub_max) g_o2.sub_max = g_o2.sub_q; g_o2.sub_q = 0; }
    static uint64_t last; if (!last) last = g_tex_frame;
    if (g_tex_frame >= last + 600) { occ_log((double)(g_tex_frame - last)); last = g_tex_frame; }
}
// r89: the full barrier names the device's own kinds of access instead of MEMORY_READ / MEMORY_WRITE: the same scope for work on the queue (ALL_COMMANDS holds no host
// stage, and host writes before a submission are visible to it anyway). Inferred, Turnip's source not at hand: Turnip reads MEMORY_WRITE with ALL_COMMANDS as host writes as
// well and invalidates its L2 (UCHE) at every such barrier, and Hyrule Warriors: Age of Imprisonment records 450-513 passes and up to 372 dispatches a frame, each with one.
// DM_VK_BAR (bits, default 3): 1 these masks, 2 dispatches after a dispatch ordered by compute-only barriers (gfx_vk_exec.c dispatch); 0 the old full masks everywhere
_Thread_local uint64_t g_bar_seq;   // full barriers recorded so far (dispatch: no other one since the previous dispatch's)
// r107 (diagnostic, after Lucas dkb-pc-recomp 9b12091): full barriers, in-order buffer copies and fills per second, and how many copies/fills came right after another
// one's closing barrier with no barrier, draw or dispatch between (their opening barrier repeats that one). Logged about every 10 s when DM_VK_PERF_LOG=1.
static struct { uint64_t bars, copies, fills, bytes, adj, seq, draws, disp, t0; VkCommandBuffer cb; } g_r107;
static uint64_t pipes_built_now(void) { return g_vkst.pipes_built; }   // (NVN2 memory report)
static void spike_mark(int slot, int part) {   // spikecap: where a part begins (the replay thread, gpupart_begin)
    if (slot < 0 || slot >= NSLOT || part < 0 || part >= MAIN_CBS) return;
    g_spk_pos[slot][part] = (spike_pos){g_vkst.passes, g_vkst.draws, g_vkst.dispatches};
}
static void r107_open(VkCommandBuffer cb, uint64_t n, int fill) {
    if (!dm_perf_log_on()) return;
    if (fill) g_r107.fills++; else g_r107.copies++; g_r107.bytes += n;
    if (cb == g_r107.cb && g_bar_seq == g_r107.seq && g_vkst.draws == g_r107.draws && g_vkst.dispatches == g_r107.disp) g_r107.adj++;
}
static void r107_close(VkCommandBuffer cb) { if (!dm_perf_log_on()) return; g_r107.cb = cb; g_r107.seq = g_bar_seq; g_r107.draws = g_vkst.draws; g_r107.disp = g_vkst.dispatches; }
static void r107_tick(void) {
    if (!dm_perf_log_on() || (g_r107.bars & 1023)) return;
    uint64_t t = now_ns(); if (!g_r107.t0) { g_r107.t0 = t; return; }
    if (t - g_r107.t0 < 10000000000ull) return;
    static uint64_t b0, c0, f0, y0, a0; double s = (t - g_r107.t0) / 1e9;
    VKLOG("r107: per second (last %.1f s): full barriers %.0f, buffer copies %.0f (%.0f KB) and fills %.0f, of which %.0f right after another one's closing barrier",
          s, (g_r107.bars - b0) / s, (g_r107.copies - c0) / s, (g_r107.bytes - y0) / s / 1024, (g_r107.fills - f0) / s, (g_r107.adj - a0) / s);
    { static uint64_t k0, s0; int mode = atomic_load_explicit(&g_s63_mode, memory_order_relaxed);
      VKLOG("s63: full barriers kept %llu, left out %llu (last %.1f s; DM_VK_S63=%d: 1 dedup, 2 write-only source)", (unsigned long long)(g_s63_kept - k0),
            (unsigned long long)(g_s63_skip - s0), s, mode); k0 = g_s63_kept; s0 = g_s63_skip; }   // s63
    b0 = g_r107.bars; c0 = g_r107.copies; f0 = g_r107.fills; y0 = g_r107.bytes; a0 = g_r107.adj; g_r107.t0 = t;
}
int vk_bar_mode(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_BAR"); v = e ? atoi(e) & 3 : 3; VKLOG("r89: barriers %s, dispatches after a dispatch %s (DM_VK_BAR=%d; 0 = the old full masks)", v & 1 ? "with the device's access kinds" : "with MEMORY_READ / MEMORY_WRITE", v & 2 ? "ordered compute-only" : "after a full barrier", v); }
    return v;
}
VkAccessFlags vk_dev_access(void) {
    VkAccessFlags m = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (V.has_xfb) m |= VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
    if (g_occ2 >= 3) m |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
    return m;
}
void vk_img_barrier_all(VkCommandBuffer cb) {
    static _Thread_local VkCommandBuffer lcb; static _Thread_local uint64_t lwork;   // s63: this thread's last kept full barrier
    const int mode = atomic_load_explicit(&g_s63_mode, memory_order_acquire);
    const uint64_t w = (mode & 1) ? __atomic_load_n(&g_s63_work, __ATOMIC_RELAXED) : 0;
    if ((mode & 1) && cb == lcb && w == lwork) { __atomic_fetch_add(&g_s63_skip, 1, __ATOMIC_RELAXED); return; }   // s63: no work since the last one in this command buffer
    VkAccessFlags m = (vk_bar_mode() & 1) ? vk_dev_access() : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    VkAccessFlags src = m;
    if (mode & 2) {   // s63: only writes are made available (reads need no availability operation; the execution dependency orders them)
        const VkAccessFlags wr = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
        src = (vk_bar_mode() & 1) ? (m & wr) : VK_ACCESS_MEMORY_WRITE_BIT;
    }
    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, src, m};
    if (!bpend_hold(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, src, m))   // cbar2: held and merged with the barriers next to it
        (s63o_vkCmdPipelineBarrier ? s63o_vkCmdPipelineBarrier : vkCmdPipelineBarrier)(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, NULL, 0, NULL);
    if (mode & 1) { lcb = cb; lwork = w; } else lcb = VK_NULL_HANDLE;
    __atomic_fetch_add(&g_s63_kept, 1, __ATOMIC_RELAXED);   // (the barrier itself is not counted as work)
    g_bar_seq++; g_r107.bars++; r107_tick();
}
void vk_gpu_wrote(uint64_t a, uint64_t n);
void mtl_sub_copy(uint64_t src, uint64_t dst, uint64_t n) {
    VkBuffer sb, db; VkDeviceSize so, dof;
    if (!n) return;
    if (!vk_buf_at(src, n, &sb, &so) || !vk_buf_at(dst, n, &db, &dof)) { VKRED_ONCE(1, "buffer copy outside the memory pools (%#llx → %#llx, %llu bytes)", (unsigned long long)src, (unsigned long long)dst, (unsigned long long)n); return; }
    occ2_consume(src, n, 0);
    occ2_consume(dst, n, 1); occ2_overwrite(dst, n);
    if (g_occdiag || g_occ2 >= 2) vk_occd_read(src, n, 1);
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd(); r107_open(cb, n, 0); vk_img_barrier_all(cb);
    VkBufferCopy r = {so, dof, n}; vkCmdCopyBuffer(cb, sb, db, 1, &r);
    vk_img_barrier_all(cb); vk_gpu_wrote(dst, n); r107_close(cb);
}
void mtl_sub_fill(uint64_t dst, uint64_t n, uint32_t value) {
    VkBuffer db; VkDeviceSize dof;
    if (!n) return;
    if (!vk_buf_at(dst, n, &db, &dof)) { VKRED_ONCE(2, "buffer fill outside the memory pools"); return; }
    occ2_consume(dst, n, 1); occ2_overwrite(dst, n);
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd(); r107_open(cb, n, 1); vk_img_barrier_all(cb);
    vkCmdFillBuffer(cb, db, dof, n & ~3ull, value);
    vk_img_barrier_all(cb); vk_gpu_wrote(dst, n); r107_close(cb);
}
// an inline uniform update (UpdateUniformBuffer): the bytes are taken at record time, copied in GPU order from scratch memory
// Inline uniform updates (UpdateUniformBuffer) are deferred instead of ending the render pass (as nvn_mtl.m's ubd_*): a copy cannot run inside a pass, and
// ending it stores every attachment and loads it again in the next pass, which on a tiler is a round trip of the whole tile memory per update (Unity updates
// before nearly every draw: NEO had about 145 passes for 148 draws a frame). NVN applies the update in command order, so a draw after it whose uniform
// binding overlaps it reads a shadow: memory with the deferred updates applied in order (vk_ubd_shadow). The real copies are made in order when a pass
// ends anyway, and at the end of the submission (vk_ubd_land), so later passes, copies, dispatches and the CPU see them as before.
typedef struct { uint64_t lo, hi; VkBuffer sb; VkDeviceSize so; const uint8_t *p; } ubd_t;
enum { UBD_MAX = 512 };
uint64_t g_ubd_watch; int g_ubd_wn;   // DM_VK_UBD_WATCH (gfx_vk_exec.c x_read)
// the watched word's memory, logged when it differs from the last time it was looked at (a CPU write shows up between two of these)
void vk_watch_poll(const char *where) {
    static uint64_t last_a; static uint32_t last; extern uint64_t g_tex_frame; uint32_t m; float o, v;
    if (!g_ubd_watch || g_ubd_wn <= 0) return;
    memcpy(&m, (const void *)(uintptr_t)g_ubd_watch, 4); if (last_a == g_ubd_watch && m == last) return;
    memcpy(&o, &last, 4); memcpy(&v, &m, 4); g_ubd_wn--;
    VKLOG("ubd watch: memory at %#llx is %g (%s %g), seen at %s, present %llu, fence %llu", (unsigned long long)g_ubd_watch, v, last_a == g_ubd_watch ? "was" : "first look, last",
          o, where, (unsigned long long)g_tex_frame, (unsigned long long)g_fence);
    last_a = g_ubd_watch; last = m;
}
static ubd_t g_ubd[UBD_MAX]; static int g_nubd; uint64_t g_ubd_gen = 1, g_ubd_landed, g_ubd_shadows, g_ubd_bytes, g_ns_submit, g_ubd_superseded;
void vk_end_pass_land(void);
void vk_sub_update(uint64_t dst, const void *data, uint64_t n) {
    VkBuffer db, sb; VkDeviceSize dof, so;
    if (!n) return;
    if (!vk_buf_at(dst, n, &db, &dof)) { VKRED_ONCE(3, "uniform update outside the memory pools"); return; }
    // an update of exactly the range of a deferred one supersedes it: the older one goes (Unity rewrites the same few constant buffers before every draw,
    // so the list keeps about one entry per buffer region, which keeps the landing to a few copies and the shadows cheap to build)
    for (int i = g_nubd - 1; i >= 0; i--) if (g_ubd[i].lo == dst && g_ubd[i].hi == dst + n) { memmove(&g_ubd[i], &g_ubd[i + 1], sizeof *g_ubd * (size_t)(g_nubd - i - 1)); g_nubd--; g_ubd_superseded++; break; }
    if (g_nubd == UBD_MAX) vk_end_pass_land();   // too many distinct ranges: they land now
    uint8_t *p = vk_scratch(n, 4, &sb, &so); memcpy(p, data, n);
    g_ubd[g_nubd++] = (ubd_t){dst, dst + n, sb, so, p}; g_ubd_gen++;
    vk_watch_poll("update");
    if (g_ubd_watch && g_ubd_wn > 0 && dst <= g_ubd_watch && g_ubd_watch + 4 <= dst + n) { float v, m; memcpy(&v, p + (g_ubd_watch - dst), 4); memcpy(&m, (const void *)(uintptr_t)g_ubd_watch, 4); g_ubd_wn--;
        VKLOG("ubd watch: inline update %#llx +%llu sets %#llx to %g (memory %g)", (unsigned long long)dst, (unsigned long long)n, (unsigned long long)g_ubd_watch, v, m); }
}
// the draw bisection (gfx_vk_exec.c draw_allowed): the outcome of this submission
extern int g_bis_on, g_bis_lo, g_bis_hi, g_bis_trace, g_bis_var; void vk_bisect_reset_count(void);
static void vk_bisect_result(int ok) {
    static int done, draws_seen; extern uint32_t g_sub_ops[64]; int nd = (int)(g_sub_ops[25] + g_sub_ops[26]);
    if (done) {   // the found draw: one change per submission, then the draw is no longer traced
        if (g_bis_trace >= 0) {
            static const char *what[] = {"as recorded", "depth bias values 0", "no depth bias", "dummy textures", "vertex offset 0", "zero vertex buffer", "in a new pass", "skipped alone (the rest drawn)", "without their fragment shader", "with zero uniform buffers", "with their quad draws skipped", "with all but their quad draws skipped"};
            VKLOG("bisection: draws from %d on %s: %s", g_bis_trace, what[g_bis_var], ok ? "ACCEPTED" : "refused");
            if (++g_bis_var > 11) { g_bis_trace = -1; g_bis_var = 0; }
        }
        vk_bisect_reset_count(); return; }
    if (!g_bis_on) { if (!ok) { g_bis_on = 1; g_bis_lo = 0; g_bis_hi = nd + 1; draws_seen = nd; VKLOG("bisecting the refused submission's %d draws", nd); } vk_bisect_reset_count(); return; }
    int mid = (g_bis_lo + g_bis_hi) / 2;
    if (ok) g_bis_lo = mid; else g_bis_hi = mid;
    if (g_bis_hi - g_bis_lo <= 1) { done = 1; g_bis_on = 0; g_bis_trace = g_bis_lo; VKLOG("bisection: draw %d of %d is the first the driver refuses (traced in the next submission)", g_bis_lo, draws_seen); }
    vk_bisect_reset_count();
}
void vk_ubd_land_drop(void) { g_nubd = 0; g_ubd_gen++; }
// Landed updates still in flight: their copies are queued but the GPU may not have run them, so memory may not hold them yet; a shadow built on the
// CPU (vk_ubd_read) applies them over memory until their submission completes. Without this a shadow mixed the newest update with the frame before's
// memory (shadows detached from moving characters, far pedestrians flickering).
typedef struct { uint64_t lo, hi, fence; const uint8_t *data; } ubd_infl_t;   // data: the update's bytes in its submission's scratch memory, which is not reused before that submission completes
static ubd_infl_t *g_infl; static int g_ninfl, g_capinfl;
#if defined(DM_SNAPRYU)
#include "oot_replay.h"
static oot_updates g_oot_updates;
#endif
static void infl_prune(void) {
    uint64_t done = vk_fence_done(); int o = 0;
    for (int i = 0; i < g_ninfl; i++) if (g_infl[i].fence > done) g_infl[o++] = g_infl[i];
#if defined(DM_SNAPRYU)
    // After compaction even untouched pages may refer to different indices.
    if (o != g_ninfl && (g_oot_updates.indexed || g_oot_updates.disabled))
        memset(&g_oot_updates, 0, sizeof g_oot_updates);
#endif
    g_ninfl = o;
}
static void sub_gpu_wrote(uint64_t a, uint64_t n);
void vk_ubd_land(VkCommandBuffer cb) {   // outside a render pass
    if (!g_nubd) return;
    infl_prune();
    for (int i = 0; i < g_nubd; i++) {
        if (g_ninfl == g_capinfl) { g_capinfl = g_capinfl ? 2 * g_capinfl : 256; g_infl = realloc(g_infl, sizeof *g_infl * (size_t)g_capinfl); }
        // (the bytes used to be copied into the heap here: a malloc, memcpy and free of up to 64 KB per update, for bytes the scratch memory keeps anyway)
        g_infl[g_ninfl++] = (ubd_infl_t){g_ubd[i].lo, g_ubd[i].hi, g_fence + 1, g_ubd[i].p};   // the fence of the submission being recorded
    }
    vk_img_barrier_all(cb);
    for (int i = 0; i < g_nubd; i++) { VkBuffer db; VkDeviceSize dof; if (vk_buf_at(g_ubd[i].lo, g_ubd[i].hi - g_ubd[i].lo, &db, &dof)) {
        for (int j = i - 1; j >= 0; --j) {
            if (g_ubd[j].hi <= g_ubd[i].lo || g_ubd[i].hi <= g_ubd[j].lo) continue;
            VkBufferMemoryBarrier barrier = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, db, dof, g_ubd[i].hi - g_ubd[i].lo};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, NULL, 1, &barrier, 0, NULL);
            break;
        }
        VkBufferCopy r = {g_ubd[i].so, dof, g_ubd[i].hi - g_ubd[i].lo}; vkCmdCopyBuffer(cb, g_ubd[i].sb, db, 1, &r); sub_gpu_wrote(g_ubd[i].lo, g_ubd[i].hi - g_ubd[i].lo); } }
    vk_img_barrier_all(cb);
    g_ubd_landed += (uint64_t)g_nubd; g_nubd = 0; g_ubd_gen++;
}
int vk_ubd_overlaps(uint64_t a, uint64_t n) { for (int i = 0; i < g_nubd; i++) if (g_ubd[i].lo < a + n && a < g_ubd[i].hi) return 1; return 0; }
// GPU writes to pool memory (buffer copies and fills, texture → buffer copies, storage buffers of dispatches) whose submission may not have completed:
// until it has, a CPU read of that memory (vk_ubd_read: a shadow, a handle in a uniform buffer) may see the bytes from before them or after them
typedef struct { uint64_t lo, hi, fence, seq; } gpuw_t; enum { GW_MAX = 1024 };   // seq (replay2): g_gw_seq when listed, so a batched report knows which writes were recorded before it
static gpuw_t g_gw[GW_MAX]; static int g_ngw; uint64_t g_ubd_racy, g_gw_seq;
static uint64_t g_ssbo_ro_n, g_ssbo_ro_bytes, g_ssbo_cut_n, g_ssbo_cut_bytes;
static inline void gw_mru_promote(vksub_t *s, int k) {
    if (s->gw_mru[0] == k) return;
    int pos = 3;
    for (int i = 1; i < 4; i++) if (s->gw_mru[i] == k) { pos = i; break; }
    for (int i = pos; i > 0; i--) s->gw_mru[i] = s->gw_mru[i - 1];
    s->gw_mru[0] = k;
}
static void sub_gpu_wrote_0(uint64_t a, uint64_t n) {   // into the open submission's list (pools_copy_back)
    { if (g_rq_hi > g_rq_lo && a < g_rq_hi && g_rq_lo < a + n) vk_rpt_flush(); }   // replay2: a GPU write over queued reports: they are in memory before it is recorded
    const int have_sub = g_cur >= 0 && n != 0;
    const unsigned eslot = (unsigned)(((a >> 6) ^ (n >> 6)) & (GW_EXACT - 1));
    if (have_sub) {
        vksub_t *s = &g_slot[g_cur];
        if (s->gw_exact[eslot].hi > s->gw_exact[eslot].lo && a >= s->gw_exact[eslot].lo && a + n <= s->gw_exact[eslot].hi) {
            if (s->gw_exact[eslot].pgen != s->post_gen) {
                s->gw_exact[eslot].pgen = s->post_gen;
                if (s->nwr == s->capwr && !s->wr_over) { int cp = s->capwr ? 2 * s->capwr : 256; void *v = cp <= 65536 ? realloc(s->wr, (size_t)cp * sizeof *s->wr) : NULL; if (v) { s->wr = v; s->capwr = cp; } else s->wr_over = 1; }
                s->wseq++; if (!s->wr_over) { s->wr[s->nwr].lo = a; s->wr[s->nwr].hi = a + n; s->wr[s->nwr].seq = s->wseq; s->nwr++; }
            }
            return;
        }
    }
#if defined(DM_SNAPRYU)
    nvnc_range_intent(a, n); // includes deferred inline updates at their actual copy command
#endif
    if (!have_sub) return;
    { vksub_t *w = &g_slot[g_cur];   // combined1120: in command order, for the reports recorded before it
      if (w->nwr == w->capwr && !w->wr_over) { int cp = w->capwr ? 2 * w->capwr : 256; void *v = cp <= 65536 ? realloc(w->wr, (size_t)cp * sizeof *w->wr) : NULL; if (v) { w->wr = v; w->capwr = cp; } else w->wr_over = 1; }
      w->wseq++; if (!w->wr_over) { w->wr[w->nwr].lo = a; w->wr[w->nwr].hi = a + n; w->wr[w->nwr].seq = w->wseq; w->nwr++; }
      w->gw_exact[eslot].lo = a; w->gw_exact[eslot].hi = a + n; w->gw_exact[eslot].pgen = w->post_gen; }
    vksub_t *s = &g_slot[g_cur]; uint64_t lo = a, hi = a + n;
    // O(1) MRU fast path: check the 4 most-recently-updated coalesced ranges before scanning s->gw[0..ngw-1]
    int best = -1; uint64_t bd = ~0ull;
    for (int m = 0; m < 4; m++) {
        const int k = s->gw_mru[m];
        if (k < 0 || k >= s->ngw) continue;
        if (lo >= s->gw[k].lo && hi <= s->gw[k].hi) { gw_mru_promote(s, k); return; }
        uint64_t d = lo > s->gw[k].hi ? lo - s->gw[k].hi : s->gw[k].lo > hi ? s->gw[k].lo - hi : 0;
        if (d < bd) { bd = d; best = k; }
    }
    if (best < 0 || bd > 65536) {
        for (int k = 0; k < s->ngw; k++) { uint64_t d = lo > s->gw[k].hi ? lo - s->gw[k].hi : s->gw[k].lo > hi ? s->gw[k].lo - hi : 0; if (d < bd) { bd = d; best = k; if (!d) break; } }
    }
    if (best >= 0 && (bd <= 65536 || s->ngw == GW_SUB)) {
        gw_mru_promote(s, best);
        if (lo >= s->gw[best].lo && hi <= s->gw[best].hi) return;
        if (lo < s->gw[best].lo) s->gw[best].lo = lo; if (hi > s->gw[best].hi) s->gw[best].hi = hi;
        lo = s->gw[best].lo; hi = s->gw[best].hi;
    } else { best = s->ngw; s->gw[best].lo = lo; s->gw[best].hi = hi; s->ngw++; gw_mru_promote(s, best); }
    gw_bm_mark(s->gw_bm, lo, hi);
    // Copy-back visits all copied overlaps of the merged range, including gaps
    // coalesced above. Keep their baseline current even if a different imported
    // buffer was selected for the write. This only records work, before submit.
    pool_sync_pending(lo, hi);
}
static void sub_gpu_wrote(uint64_t a, uint64_t n) {
    const uint64_t t0 = core_tick_ns();
    sub_gpu_wrote_0(a, n);
    g_st_gpuw_ns += core_tick_ns() - t0; g_st_gpuw_n++;
}
void vk_sub_wrote(uint64_t a, uint64_t n) {
    { void vk_tbuf_wrote(uint64_t, uint64_t); vk_tbuf_wrote(a, n); }   // r150 (gfx_vk_tex.c)
    if (g_ubd_watch && g_ubd_wn > 0 && a <= g_ubd_watch && g_ubd_watch < a + n) { g_ubd_wn--; VKLOG("ubd watch: shader write %#llx +%llu covers %#llx", (unsigned long long)a, (unsigned long long)n, (unsigned long long)g_ubd_watch); }
    sub_gpu_wrote(a, n); }
void vk_gml_note2(const uint32_t *log, int atomic, uint64_t key) {   // a raw global memory write log, cleared, for this submission's copy-back (gml_copy_back): the scratch memory holding it lives until then
    (void)atomic; (void)key;
    if (g_cur < 0) return; vksub_t *s = &g_slot[g_cur];
    if (s->ngml == s->capgml) { s->capgml = s->capgml ? 2 * s->capgml : 256; s->gml = realloc(s->gml, (size_t)s->capgml * sizeof *s->gml); }
    if (!s->gml) die("[vk] raw global memory write log list allocation failed");
    s->gml[s->ngml++] = log;
}
void vk_gml_note(const uint32_t *log) { vk_gml_note2(log, 0, 0); }   // a draw's shader writes (gfx_vk_exec.c stage_set): copied back only, not a pending write for CPU reads
void vk_gpu_wrote(uint64_t a, uint64_t n) {
#if defined(DM_SNAPRYU)
    nvnc_range_intent(a, n); // before legacy ring deduplication
#endif
    { void vk_tbuf_wrote(uint64_t, uint64_t); vk_tbuf_wrote(a, n); }   // r150 (gfx_vk_tex.c): before the early return below
    vk_watch_poll("gpu write");
    if (g_ubd_watch && g_ubd_wn > 0 && a <= g_ubd_watch && g_ubd_watch < a + n) { float m; memcpy(&m, (const void *)(uintptr_t)g_ubd_watch, 4); g_ubd_wn--;
        VKLOG("ubd watch: GPU write %#llx +%llu covers %#llx (memory now %g)", (unsigned long long)a, (unsigned long long)n, (unsigned long long)g_ubd_watch, m); }
    uint64_t f = g_fence + 1;
    for (int i = g_ngw - 1; i >= 0 && g_gw[i].fence == f; i--) if (g_gw[i].lo <= a && a + n <= g_gw[i].hi) return;
    if (g_ngw == GW_MAX) { uint64_t done = vk_fence_done(); int o = 0; for (int i = 0; i < g_ngw; i++) if (g_gw[i].fence > done) g_gw[o++] = g_gw[i]; g_ngw = o; }
    if (g_ngw == GW_MAX) { memmove(g_gw, g_gw + 1, sizeof *g_gw * (GW_MAX - 1)); g_ngw--; }
    g_gw[g_ngw++] = (gpuw_t){a, a + n, f, ++g_gw_seq};
    sub_gpu_wrote(a, n);
}
static int ssbo_all(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("SNAPRYU_SSBO_WRITES");
        if (!e || !*e) e = getenv("DM_VK_SSBO_WRITES");
        v = e && !strcmp(e, "all");
        VKLOG("hybrid2: storage buffer bindings %s (SNAPRYU_SSBO_WRITES=%s)", v ? "of a dispatch all taken as written, whole (as before)" :
              "taken as written only when the shader writes them, a dispatch's only as far as its stores reach", e && *e ? e : "written (default)");
    }
    return v;
}
void vk_ssbo_bound(int st, uint64_t a, uint64_t n, int written, int indirect, int has_reach, uint64_t reach) {
    if (ssbo_all()) { if (st == 5) vk_gpu_wrote(a, n); else if (written) vk_sub_wrote(a, n); return; }
    if (!written) { g_ssbo_ro_n++; g_ssbo_ro_bytes += n; return; }
    if (written > 0 && !indirect && has_reach && reach < n) { g_ssbo_cut_n++; g_ssbo_cut_bytes += n - reach; n = reach; }
    if (!n) return;
    if (st == 5) vk_gpu_wrote(a, n); else vk_sub_wrote(a, n);
}
int vk_sub_gw_overlaps(uint64_t a, uint64_t n) {
    if (g_cur < 0) return 0; const vksub_t *s = &g_slot[g_cur];
    if (!s->ngw || !gw_bm_may_hit(s->gw_bm, a, n)) return 0;
    for (int k = 0; k < s->ngw; k++) if (s->gw[k].lo < a + n && a < s->gw[k].hi) return 1;
    return 0;
}
uint64_t vk_fence_next(void) { return g_fence + 1; }
uint64_t vk_sub_wver(void) {
    if (g_cur < 0) return ~0ull; const vksub_t *s = &g_slot[g_cur];
    return ((uint64_t)s->wseq << 24) ^ (uint64_t)s->ngml ^ ((uint64_t)g_nsubs << 44);
}
int vk_gpu_written_recent(uint64_t a, uint64_t n) {   // bak89: any entry of the ring of GPU writes, finished or not
    for (int i = g_ngw - 1; i >= 0; i--) if (g_gw[i].lo < a + n && a < g_gw[i].hi) return 1;
    return 0;
}
// bak89: where an address GPU-driven drawing reads lives (indirect arguments, render conditions): the pool kind, once per address (40 lines), and counts per kind
static uint64_t g_pk_n[3][5];   // [indirect args, render condition, other][no pool, zero-copy, s48 range, copied, sparse bridge]
void vk_pool_kind_note(uint64_t a, int what) {
    if (!dm_mem_diag_on()) return;
    static uint64_t seen[256]; static int ns, nl;
    static struct { uint64_t lo, hi; uint32_t pgen; int k; } lk[3];
    if (what < 0 || what > 2) what = 2;
    const uint32_t pg = vk_pool_gen();
    if (nl >= 40 && lk[what].pgen == pg && a >= lk[what].lo && a + 4 <= lk[what].hi) { g_pk_n[what][lk[what].k]++; return; }
    vkpool_t *p = vk_pool_of(a, 4);
    if (!p && dm_sdk_ounce()) {
        uint64_t pavail = 0, pa = nvn_vpool_phys(a, &pavail);
        if (pa && pavail >= 4) p = vk_pool_of(pa, 4);
    }
    const int k = !p ? 0 : p->shadow ? 3 : p->bridge ? 4 : (p->s48 || p->s48b) ? 2 : 1; g_pk_n[what][k]++;
    if (p) { lk[what].lo = p->lo; lk[what].hi = p->hi; lk[what].pgen = pg; lk[what].k = k; }
    if (nl >= 40) return;
    for (int i = 0; i < ns; i++) if (seen[i] == a) return;
    if (ns < 256) seen[ns++] = a;
    if (nl++ >= 40) return;
    static const char *const kn[5] = {"in no pool", "zero-copy", "an s48 range", "a COPIED pool", "a sparse bridge"}, *const wn[3] = {"indirect draw arguments", "render condition", "other"};
    VKLOG("NVN2 pool kind: %s at %#llx: %s%s (pool %#llx +%#llx, NVN flags %#x%s)", wn[what], (unsigned long long)a, kn[k], p && p->shadow && !p->span ? ", untracked: copied whole at every sync" : "",
          (unsigned long long)(p ? p->lo : 0), (unsigned long long)(p ? p->hi - p->lo : 0), p ? p->flags : 0, p && p->shadow ? "" : "");
}
void vk_pool_kind_stats(uint64_t out[3][5]) { memcpy(out, g_pk_n, sizeof g_pk_n); }
static int pid_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_POOL_ID_DIAG"); v = dm_sdk_ounce() && dm_mem_diag_on() && !(e && *e == '0'); } return v; }
static struct { uint64_t lo, hi, plo, key; VkBuffer buf; int kind; } g_pid[64]; static int g_pid_n, g_pid_w;
static uint64_t g_pid_same, g_pid_diff;
static int pid_slot(uint64_t key) { static const uint64_t ks[5] = {0xe04783bda5a52269ull, 0x2ce9071c2f22d74full, 0x0823b08c2027a38dull, 0xfb3fdaea2e0f1779ull, 0x5fea9b7ddb30e8a8ull};
    for (int i = 0; i < 5; i++) if (ks[i] == key) return i; return -1; }
static int pid_kind(const vkpool_t *p) { return !p ? 0 : p->shadow ? 3 : p->bridge ? 4 : (p->s48 || p->s48b) ? 2 : 1; }
static const char *const g_pid_kn[5] = {"no pool", "zero-copy", "s48 range", "COPIED pool", "sparse bridge"};
void vk_pool_id_ssbo(uint64_t key, uint64_t a, uint64_t n) {
    const int s = pid_slot(key); if (s < 0 || !a || !pid_on()) return;
    vkpool_t *p = vk_pool_of(a, n ? n : 1); if (!p) p = vk_pool_of(a, 1);
    const int i = g_pid_w; g_pid_w = (g_pid_w + 1) % 64; if (g_pid_n < 64) g_pid_n++;
    g_pid[i].lo = a; g_pid[i].hi = a + (n ? n : 1); g_pid[i].buf = p ? p->buf : VK_NULL_HANDLE; g_pid[i].plo = p ? p->lo : 0; g_pid[i].key = key; g_pid[i].kind = pid_kind(p);
    static int nl[5]; if (nl[s]++ < 16) VKLOG("bak91c pool id: dispatch %016llx writes %#llx +%#llx: %s (pool %#llx..%#llx, buffer %p)", (unsigned long long)key, (unsigned long long)a, (unsigned long long)n,
        g_pid_kn[pid_kind(p)], (unsigned long long)(p ? p->lo : 0), (unsigned long long)(p ? p->hi : 0), p ? (void *)p->buf : NULL);
}
void vk_pool_id_args(uint64_t a, int len, int dispatch) {
    if (!a || !pid_on() || !g_pid_n) return;
    int hit = -1; for (int j = 0; j < g_pid_n; j++) { int i = (g_pid_w - 1 - j + 128) % 64; if (a >= g_pid[i].lo && a < g_pid[i].hi) { hit = i; break; } }
    if (hit < 0) return;
    vkpool_t *p = vk_pool_of(a, (uint64_t)len); VkBuffer b = p ? p->buf : VK_NULL_HANDLE;
    if (b == g_pid[hit].buf) g_pid_same++;
    else { g_pid_diff++; static int nr; if (nr++ < 16) VKLOG("[RED] bak91c pool id: indirect %s arguments at %#llx read through %s (pool %#llx..%#llx, buffer %p), but dispatch %016llx wrote them through %s (pool from %#llx, buffer %p): two buffers over the same pages (%llu so far)",
        dispatch ? "dispatch" : "draw", (unsigned long long)a, g_pid_kn[pid_kind(p)], (unsigned long long)(p ? p->lo : 0), (unsigned long long)(p ? p->hi : 0), p ? (void *)p->buf : NULL,
        (unsigned long long)g_pid[hit].key, g_pid_kn[g_pid[hit].kind], (unsigned long long)g_pid[hit].plo, (void *)g_pid[hit].buf, (unsigned long long)g_pid_diff); }
    static uint64_t t; const uint64_t ns = now_ns(); if (ns - t >= 10000000000ull) { t = ns;
        VKLOG("bak91c pool id: indirect arguments inside a scenery shader's written range: same buffer %llu, a different buffer %llu", (unsigned long long)g_pid_same, (unsigned long long)g_pid_diff); }
}
static int gw_pending_from(uint64_t done) { int lo = 0, hi = g_ngw; while (lo < hi) { int m = (lo + hi) / 2; if (g_gw[m].fence > done) hi = m; else lo = m + 1; } return lo; }
int vk_gpu_pending(uint64_t a, uint64_t n) {
    if (!g_ngw) return 0;
    const uint64_t done = vk_fence_done(); const int from = gw_pending_from(done);
    for (int i = g_ngw - 1; i >= from; i--) if (g_gw[i].lo < a + n && a < g_gw[i].hi) return 1;
    return 0;
}
// replay2 (see report_now): the queued replay-time reports of the open submission, written into the game's memory now
static int rq_cmp(const void *x, const void *y) { const rpt_q *a = x, *b = y; return a->addr < b->addr ? -1 : a->addr > b->addr ? 1 : a->ord < b->ord ? -1 : a->ord > b->ord; }
static void vk_rpt_flush_(vksub_t *s, const uint32_t n);
void vk_rpt_flush(void) {
    if (!g_nrq) return;
    g_rq_lo = g_rq_hi = 0;
    if (g_cur < 0) { g_nrq = 0; return; }
    vksub_t *s = &g_slot[g_cur]; const uint32_t n = g_nrq; g_nrq = 0; g_rq_flushes++;
    const uint64_t rt0 = g_rdiag > 0 ? now_ns() : 0;   // replaydiag slot 48
    vk_rpt_flush_(s, n);
    if (rt0) { g_rd_ns[48] += now_ns() - rt0; g_rd_n[48]++; }
}
static void vk_rpt_flush_(vksub_t *s, const uint32_t n) {
    const uint64_t done = vk_fence_done(); uint64_t lo = ~0ull, hi = 0, seqmax = 0; int sorted = 1;
    for (uint32_t i = 0; i < n; i++) { if (g_rq[i].addr < lo) lo = g_rq[i].addr; if (g_rq[i].addr + 16 > hi) hi = g_rq[i].addr + 16; if (g_rq[i].gwseq > seqmax) seqmax = g_rq[i].gwseq;
        if (i && g_rq[i].addr < g_rq[i - 1].addr) sorted = 0; }
    const int gfrom = gw_pending_from(done); int hit = 0; for (int i = g_ngw - 1; i >= gfrom && !hit; i--) if (g_gw[i].seq <= seqmax && g_gw[i].lo < hi && lo < g_gw[i].hi) hit = 1;
    uint32_t nlate = 0;
    if (hit) for (uint32_t k = 0; k < n; k++) { rpt_q *q = &g_rq[k];
        for (int i = g_ngw - 1; i >= gfrom; i--) if (g_gw[i].seq <= q->gwseq && g_gw[i].lo < q->addr + 16 && q->addr < g_gw[i].hi) { q->type |= 0x80000000u; nlate++; break; } }
    if (nlate) {   // back among the post ops at their own places (last first: an earlier one at the same place ends up before it)
        if (s->npost + (int)nlate > s->cappost) { int c = s->cappost ? s->cappost : 64; while (c < s->npost + (int)nlate) c *= 2; s->post = realloc(s->post, (size_t)c * sizeof *s->post); if (!s->post) die("[vk] post op list"); s->cappost = c; }
        for (uint32_t k = n; k-- > 0;) { const rpt_q *q = &g_rq[k]; if (!(q->type & 0x80000000u)) continue;
            const int at = (int)q->npost < s->npost ? (int)q->npost : s->npost;
            memmove(s->post + at + 1, s->post + at, (size_t)(s->npost - at) * sizeof *s->post);
            s->post[at] = (q->type & RQ_HALF) ? (post_op){2, NULL, POST_HALF, 0, q->addr, q->type & 0x3fffffffu, -1, q->wseq, q->ticks, 0, 0}
                                              : (post_op){2, NULL, 8, 0, q->addr, q->type & 0x7fffffffu, -1, q->wseq, q->v0, 0, 0}; s->npost++; }   // occkey: mode 8, the queued value itself
        g_rpt_late += nlate;
    }
    if (!sorted) qsort(g_rq, n, sizeof *g_rq, rq_cmp);
    // runs of reports over adjacent pages: one prepare (dirty tracking: the pages made writable and marked) and one ledger record each
    const uint64_t PGM = 4095;
    for (uint32_t i = 0; i < n;) {
        if (g_rq[i].type & 0x80000000u) { i++; continue; }
        uint64_t rlo = g_rq[i].addr, rhi = rlo + 16; uint32_t j = i + 1;
        while (j < n && ((g_rq[j].type & 0x80000000u) || (g_rq[j].addr & ~PGM) <= ((rhi - 1) & ~PGM) + PGM + 1)) { if (!(g_rq[j].type & 0x80000000u) && g_rq[j].addr + 16 > rhi) rhi = g_rq[j].addr + 16; j++; }
#if defined(DM_SNAPRYU)
        nvnc_cpu(rlo, rhi - rlo, NVNC_GPU_WRITEBACK);
#endif
        dm_guest_write_prepare((void *)(uintptr_t)rlo, (size_t)(rhi - rlo));
        for (uint32_t k = i; k < j; k++) if (!(g_rq[k].type & 0x80000000u)) { const uint64_t rec[2] = {g_rq[k].v0, g_rq[k].ticks};
            if (g_rq[k].type & RQ_HALF) {
                const uint64_t v = 4096;
                memcpy((void *)(uintptr_t)g_rq[k].addr, &v, 8);
                memcpy((void *)(uintptr_t)(g_rq[k].addr + 8), &rec[1], 8);
            } else memcpy((void *)(uintptr_t)g_rq[k].addr, rec, sizeof rec);
            g_rpt_now++; }
        g_rq_runs++; i = j;
    }
}
static void ubd_copy_guest(uint64_t a, uint64_t n, uint8_t *dst, const uint8_t *base) {
    if (base) { memcpy(dst, base, n); return; }
    if (dm_sdk_ounce() && !vk_pool_of(a, n) && nvn_in_vpool(a)) {
        uint64_t done = 0;
        while (done < n) {
            uint64_t av = 0, pa = nvn_vpool_phys(a + done, &av);
            if (!pa || !av) { memset(dst + done, 0, n - done); return; }
            uint64_t take = av < (n - done) ? av : (n - done);
            memcpy(dst + done, (const void *)(uintptr_t)pa, take);
            done += take;
        }
        return;
    }
    memcpy(dst, (const void *)(uintptr_t)a, n);
}
// what a GPU read of [a, a + n) sees at this point of the command stream, into dst (memory, then the deferred updates in order)
static void ubd_read_base(uint64_t a, uint64_t n, uint8_t *dst, const uint8_t *base) {   // ubosnap: base = the bytes the read starts from (NULL: guest memory, as before)
    if (g_nrq) vk_rpt_flush();   // replay2: a GPU read at this point of the stream sees the reports recorded before it
    if (g_occdiag || g_occ2 >= 2) vk_occd_read(a, n, 0);
    if (vk_gpu_pending(a, n)) { static int k; g_ubd_racy++; if (k < 20) { k++; int cov = 0; for (int i = 0; i < g_nubd; i++) if (g_ubd[i].lo <= a && a + n <= g_ubd[i].hi) cov = 1;
        VKLOG("[RED] a CPU read of %#llx +%llu (%s) overlaps a GPU write not known to be complete", (unsigned long long)a, (unsigned long long)n, cov ? "covered by a deferred update" : "partly from memory"); } }
    ubd_copy_guest(a, n, dst, base);
    if (g_ninfl) { uint64_t done = vk_fence_done();
        int first = 0, end = g_ninfl;
#if defined(DM_SNAPRYU)
        if (end >= 16 && nvnh_oot_gpu_active()) {
            // Appending (or reallocating) leaves existing indices intact.
            oot_updates *m = &g_oot_updates;
            for (int j = m->indexed; !m->disabled && j < end; ++j)
                oot_add_update(m, j, g_infl[j].lo, g_infl[j].hi);
            const oot_span span = oot_window(m, end, a, n);
            first = span.first;
            end = span.end;
        }
#endif
        for (int i = first; i < end; i++) { if (g_infl[i].fence <= done) continue; uint64_t lo = g_infl[i].lo > a ? g_infl[i].lo : a, hi = g_infl[i].hi < a + n ? g_infl[i].hi : a + n;
            if (lo < hi) memcpy(dst + (lo - a), g_infl[i].data + (lo - g_infl[i].lo), hi - lo); } }
    for (int i = 0; i < g_nubd; i++) { uint64_t lo = g_ubd[i].lo > a ? g_ubd[i].lo : a, hi = g_ubd[i].hi < a + n ? g_ubd[i].hi : a + n;
        if (lo < hi) memcpy(dst + (lo - a), g_ubd[i].p + (lo - g_ubd[i].lo), hi - lo); }
}
void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst) { ubd_read_base(a, n, dst, NULL); }
void vk_ubd_read_from(uint64_t a, uint64_t n, uint8_t *dst, const uint8_t *base) { ubd_read_base(a, n, dst, base); }   // ubosnap: the in-flight and deferred updates over a snapshot
// a uniform binding [a, a + n) that deferred updates overlap: its shadow (0 when none overlaps). Shadows are kept per (address, size) until the next update.
int vk_ubd_shadow(uint64_t a, uint64_t n, VkBuffer *buf, VkDeviceSize *off) {
    if (!g_nubd || !vk_ubd_overlaps(a, n)) return 0;   // (a binding no deferred update touches reads memory on the GPU, after the in-flight copies: no shadow needed)
    enum { NC = 64 }; static _Thread_local struct { uint64_t a, n, gen; VkBuffer b; VkDeviceSize o; } c[NC];
    unsigned k = (unsigned)((a ^ n * 0x9E3779B97F4A7C15ull) >> 6) % NC;
    extern int g_x_noshc; if (c[k].a == a && c[k].n == n && c[k].gen == g_ubd_gen && !g_x_noshc) { *buf = c[k].b; *off = c[k].o; return 1; }
    uint8_t *d = vk_scratch(n, V.props.limits.minUniformBufferOffsetAlignment, buf, off); vk_ubd_read(a, n, d); __atomic_fetch_add(&g_ubd_bytes, n, __ATOMIC_RELAXED);
    c[k].a = a; c[k].n = n; c[k].gen = g_ubd_gen; c[k].b = *buf; c[k].o = *off; __atomic_fetch_add(&g_ubd_shadows, 1, __ATOMIC_RELAXED);
    return 1;
}
void mtl_sub_index(const uint64_t *h, int n) { (void)h; (void)n; }
void mtl_exec_rest(const uint64_t *h, int n) { (void)h; (void)n; }

// completion: a queue of committed submissions, each with its CPU-visible effects
typedef struct cpend { uint64_t fence, frame, content_sub; nvf0_submission f0; post_op *ops; int n; int slot, rslot; int npass; pass_meta pmeta[PASSQ]; struct cpend *next;
    uint64_t metrics_ticket;
} cpend;
static cpend *g_ch, *g_ct; static pthread_mutex_t g_cmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_ccv = PTHREAD_COND_INITIALIZER;
static int g_frame_metrics;
static _Atomic uint64_t g_metrics_last_present;

void vk_frame_metrics_present(uint64_t ticket) {
    if (g_frame_metrics) atomic_store_explicit(&g_metrics_last_present, ticket, memory_order_relaxed);
#if defined(DM_SNAPRYU)
    if (!(ticket % 120u)) vk_exposure_cpu_report(ticket);
#endif
}

uint64_t guest_ns(void);
static uint64_t gpu_ticks(void) { uint64_t g = guest_ns(); if (!g) g = now_ns(); return nvn_timestamp_from_ns(g); }   // r79: was g * 12 / 625 (19.2 MHz): GPU spans read 32x short through nvnDeviceGetTimestampInNanoseconds
// GPU time per NVN frame (the sum of its submissions' timestamp spans), for the timing line's GPU column: the frame a submission belongs to is the one being replayed
static uint64_t g_frame_gpu[64], g_frame_gpu_of[64];
void mtl_set_frame(uint64_t f) { __atomic_store_n(&g_cur_frame, f, __ATOMIC_RELAXED); }
double mtl_gpu_ms(uint64_t f) { return g_frame_gpu_of[f % 64] == f + 1 ? g_frame_gpu[f % 64] / 1e6 : -1; }
// s67 (apply_s67.py): per NVN frame, what its submissions held (s67_sub, vk_submit on the replay thread) and, once a later frame's submission completes,
// one line for a frame whose GPU time (as mtl_gpu_ms) is >= DM_VK_S67_GPU_MS (default 60, 0 off; s67_done on the completion thread)
typedef struct { uint64_t of, passes, draws, exec_ns, ev[5]; uint32_t subs, parts; } s67_rec;
static s67_rec g_s67[64];
static void s67_sub(uint64_t frame) {
    static uint64_t pp, pd, pe, ps, pv[5];
    s67_rec *r = &g_s67[frame % 64]; if (r->of != frame + 1) { memset(r, 0, sizeof *r); r->of = frame + 1; }
    r->subs++; r->parts += 1 + (uint32_t)(g_s61_sent - ps); r->passes += g_vkst.passes - pp; r->draws += g_vkst.draws - pd; r->exec_ns += g_vkst.ns_exec - pe;
    for (int i = 0; i < 5; i++) { uint64_t v = __atomic_load_n(&g_s67_ev[i], __ATOMIC_RELAXED); r->ev[i] += v - pv[i]; pv[i] = v; }
    ps = g_s61_sent; pp = g_vkst.passes; pd = g_vkst.draws; pe = g_vkst.ns_exec;
}
static double s67_thr(void) { static double t = -1; if (t < 0) { const char *e = getenv("DM_VK_S67_GPU_MS"); t = e && *e ? atof(e) : 60; if (t < 0) t = 0; } return t; }
typedef struct { double ms; pass_meta m; } s67_top_t;
static s67_top_t g_s67_top[5]; static int g_s67_ntop; static uint64_t g_s67_pf = ~0ull, g_s67_t0, g_s67_t1;
static void s67_pass(double ms, const pass_meta *m) {   // the completion thread, DM_VK_PASS_TIMES=1 only: the frame's 5 most expensive passes
    int i; if (g_s67_ntop < 5) i = g_s67_ntop++; else { if (g_s67_top[4].ms >= ms) return; i = 4; }
    while (i > 0 && g_s67_top[i - 1].ms < ms) { g_s67_top[i] = g_s67_top[i - 1]; i--; }
    g_s67_top[i].ms = ms; g_s67_top[i].m = *m;
}
static void s67_span(uint64_t a, uint64_t b) { if (!g_s67_t0 || a < g_s67_t0) g_s67_t0 = a; if (b > g_s67_t1) g_s67_t1 = b; }
static int pass_times_on(void);
static void s67_done(uint64_t pf) {
    double thr = s67_thr(), g; if (thr <= 0 || pf == ~0ull || (g = mtl_gpu_ms(pf)) < thr) return;
    static int nlog; if (nlog >= 4000) return; nlog++;
    s67_rec r = g_s67[pf % 64]; if (r.of != pf + 1) memset(&r, 0, sizeof r);
    char top[480]; int o = 0;
    if (!pass_times_on()) o = snprintf(top, sizeof top, "%s", g_pass_times_requested ?
                                      "n/a (timestamp pool unavailable)" : "n/a (DM_VK_PASS_TIMES=0)");
    else for (int i = 0; i < g_s67_ntop && o < (int)sizeof top - 80; i++) { const pass_meta *m = &g_s67_top[i].m;
        if (m->fmt == VK_TS_DISPATCH) o += snprintf(top + o, sizeof top - (size_t)o, "%s%.1f ms dispatch ..%08x %ux%u (#%u)", i ? ", " : "", g_s67_top[i].ms, m->draws, m->w, m->h, m->fidx);
        else o += snprintf(top + o, sizeof top - (size_t)o, "%s%.1f ms %ux%u fmt %u, %u draws (#%u)", i ? ", " : "", g_s67_top[i].ms, m->w, m->h, m->fmt, m->draws & 0xffffu, m->fidx); }
    if (!o) snprintf(top, sizeof top, "-");
    VKLOG("s67: frame %llu GPU %.1f ms (first start to last end %.1f ms): passes %llu, draws %llu, submissions %u in %u parts, replay %.1f ms; "
          "s48 range imports %llu (%.1f ms), zero-copy pool imports %llu (%.1f ms), pools made of chunks %llu; top passes %s",
          (unsigned long long)pf, g, g_s67_t1 > g_s67_t0 ? (double)(g_s67_t1 - g_s67_t0) * V.props.limits.timestampPeriod / 1e6 : 0.0, (unsigned long long)r.passes,
          (unsigned long long)r.draws, r.subs, r.parts, r.exec_ns / 1e6, (unsigned long long)r.ev[0], r.ev[1] / 1e6, (unsigned long long)r.ev[2], r.ev[3] / 1e6,
          (unsigned long long)r.ev[4], top);
}
static void s67_frame(uint64_t f) {
    if (f == g_s67_pf) return;
    s67_done(g_s67_pf);
    // Only the completion thread owns the pass accumulators. Report before
    // adding timestamps from the first submission of the next frame.
    if (g_s67_pf != ~0ull) {
        ++g_r138_nf;
        if (pass_times_on() && g_r138_nf % 120 == 0) vk_pass_report();
    }
    g_s67_pf = f;
    g_s67_ntop = 0;
    g_s67_t0 = g_s67_t1 = 0;
}
double vk_gpu_ms_recent(void) {   // the latest finished frame's GPU time among the last 8 (-1: none known)
    uint64_t f = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED);
    for (uint64_t k = 2; k < 8 && k <= f; k++) { double g = mtl_gpu_ms(f - k); if (g >= 0) return g; }
    return -1;
}
static uint64_t g_report_later;
static void report_later_mask(const vksub_t *s, uint32_t seq, uint64_t a, uint32_t n, uint8_t *m) {
    memset(m, 0, n); if (!s || s->wr_over) return;
    for (int i = 0; i < s->nwr; i++) { if (s->wr[i].seq <= seq) continue; const uint64_t lo = s->wr[i].lo, hi = s->wr[i].hi; if (hi <= a || lo >= a + n) continue;
        for (uint32_t b = 0; b < n; b++) if (a + b >= lo && a + b < hi) m[b] = 1; }
}

typedef struct {
    uint32_t words[NVN_METER_WORDS];  // the only bytes written by the GPU
    uint64_t address, pool_base, pool_serial, shader, present, map_gen, session;
    uint64_t trace_frame, recorded_ns, submitted_ns;
    unsigned mode;
    unsigned trace_status, matches;
    int staged, copied, aged;   // aged: expage, its words copied for the fixed-age history
    const struct meter_pre *pre;   // meterzero: the block as the dispatch found it (NULL when not taken)
} exposure_readback;

typedef struct {
    uint64_t address, pool_base, pool_serial, shader, map_gen, session;
    uint64_t submitted, submitted_frame, completed, cached_frame, restored_through;
    uint32_t words[NVN_METER_WORDS];
} exposure_sample;

static exposure_sample g_exposure_samples[8];
static pthread_mutex_t g_exposure_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned g_exposure_options;
static uint64_t g_exposure_wait_ns;
static pthread_once_t g_exposure_once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t g_exposure_policy_session, g_exposure_zero_session, g_exposure_hold_session;

enum { EXPOSURE_CPU_TRACK = NVN_METER_HOLD | NVN_METER_WAIT | NVN_METER_SAMPLE_TRACE };

#if defined(DM_SNAPRYU)
static const char *const exposure_cpu_result[NVN_METER_CPU_RESULT_COUNT] = {
    "unidentified", "range_mismatch", "invalid_mapping", "cpu_uncached", "nvn_gate_busy",
    "vk_gate_busy", "pool_gate_busy", "state_busy", "stale_tracking", "pool_serial_mismatch",
    "meter_pending", "other_gpu_pending", "unsafe_alias", "nonzero", "zero_no_cache",
    "zero_stale", "held", "cpu_write_won", "wait_timeout", "aged",
};
static _Atomic uint64_t g_exposure_cpu_session, g_exposure_cpu_api[2];
static _Atomic uint64_t g_exposure_cpu_status[NVN_METER_CPU_RESULT_COUNT];
static _Atomic uint64_t g_exposure_cpu_address[sizeof g_exposure_samples / sizeof *g_exposure_samples];

int vk_exposure_cpu_tracking(void) {
    const uint64_t session = atomic_load_explicit(&g_exposure_cpu_session, memory_order_acquire);
    return session && session == nvnh_title_session();
}

int vk_exposure_cpu_begin(nvn_meter_cpu_read *read) {
    atomic_fetch_add_explicit(&g_exposure_cpu_api[read->buffer_api], 1, memory_order_relaxed);
    for (unsigned i = 0; i < sizeof g_exposure_cpu_address / sizeof *g_exposure_cpu_address; i++) {
        const uint64_t at = atomic_load_explicit(&g_exposure_cpu_address[i], memory_order_relaxed);
        if (!at || !read->address || !read->size) continue;
        if (at == read->address) { read->known = at; break; }
        if (at < read->address ? read->address - at < NVN_METER_BLOCK : at - read->address < read->size)
            read->known = at;
    }
    return read->known || read->size == NVN_METER_BLOCK || read->size == 0xc0;
}

void vk_exposure_cpu_end(const nvn_meter_cpu_read *read) {
    const uint64_t count = atomic_fetch_add_explicit(&g_exposure_cpu_status[read->result], 1, memory_order_relaxed);
    if (count >= 2) return;
    const char *api = read->buffer_api ? "buffer" : "pool";
    const char *state = exposure_cpu_result[read->result];
    VKLOG("exposure meter CPU read: api=%s state=%s base=%#llx addr=%#llx size=%#llx known=%#llx flags=%#x fence=%llu",
          api, state, (unsigned long long)read->base, (unsigned long long)read->address,
          (unsigned long long)read->size, (unsigned long long)read->known, read->flags, (unsigned long long)read->fence);
}

void vk_exposure_cpu_report(uint64_t ticket) {
    if (!vk_exposure_cpu_tracking()) return;
    char values[1024];
    size_t used = 0;
    for (unsigned i = 0; i < NVN_METER_CPU_RESULT_COUNT; i++)
        used += (size_t)snprintf(values + used, sizeof values - used, " %s=%llu", exposure_cpu_result[i],
                 (unsigned long long)atomic_load_explicit(&g_exposure_cpu_status[i], memory_order_relaxed));
    const unsigned long long pool = atomic_load_explicit(&g_exposure_cpu_api[0], memory_order_relaxed);
    const unsigned long long buffer = atomic_load_explicit(&g_exposure_cpu_api[1], memory_order_relaxed);
    VKLOG("exposure meter CPU summary: present=%llu pool_calls=%llu buffer_calls=%llu%s",
          (unsigned long long)ticket, pool, buffer, values);
}

static void exposure_cpu_publish(const exposure_readback *r, const exposure_sample *s) {
    if (r->session != nvnh_title_session()) return;
    if (atomic_load_explicit(&g_exposure_cpu_session, memory_order_relaxed) != r->session) {
        atomic_store_explicit(&g_exposure_cpu_session, 0, memory_order_release);
        for (unsigned i = 0; i < 2; i++) atomic_store_explicit(&g_exposure_cpu_api[i], 0, memory_order_relaxed);
        for (unsigned i = 0; i < NVN_METER_CPU_RESULT_COUNT; i++)
            atomic_store_explicit(&g_exposure_cpu_status[i], 0, memory_order_relaxed);
        for (unsigned i = 0; i < sizeof g_exposure_cpu_address / sizeof *g_exposure_cpu_address; i++)
            atomic_store_explicit(&g_exposure_cpu_address[i], 0, memory_order_relaxed);
        atomic_store_explicit(&g_exposure_cpu_session, r->session, memory_order_release);
    }
    atomic_store_explicit(&g_exposure_cpu_address[s - g_exposure_samples], r->address, memory_order_relaxed);
}
#endif

static int exposure_first(_Atomic uint64_t *last, uint64_t session) {
    uint64_t prior = atomic_load_explicit(last, memory_order_relaxed);
    while (prior < session) {
        if (atomic_compare_exchange_weak_explicit(last, &prior, session,
                                                  memory_order_relaxed, memory_order_relaxed)) return 1;
    }
    return 0;
}

static void exposure_init(void) {
    const unsigned options = nvn_meter_config(getenv("DM_VK_EXPOSURE_METER"), getenv("DM_VK_EXPOSURE_HOLD"),
        getenv("DM_VK_EXPOSURE_TRACE"), getenv("DM_VK_EXPOSURE_WAIT_US"), &g_exposure_wait_ns);
    atomic_store(&g_exposure_options, options);
}

int vk_exposure_mode(void) {
#if defined(DM_SNAPRYU)
    int nvnh_oot_upscale_standin(void);
    if (!nvnh_oot_upscale_standin() || !dm_sdk_ounce()) return 0;
    pthread_once(&g_exposure_once, exposure_init);
    unsigned mode = atomic_load(&g_exposure_options);
    if (exposure_first(&g_exposure_policy_session, nvnh_title_session()))
        VKLOG("exposure meter policy: zero=%u hold=%u wait_us=%llu",
              !!(mode & NVN_METER_FIX), !!(mode & NVN_METER_HOLD),
              (unsigned long long)(g_exposure_wait_ns / 1000));
    return (int)mode;
#else
    return 0;
#endif
}

void vk_exposure_trace_skipped(uint64_t shader, unsigned mode, unsigned matches, unsigned reason) {
    (void)shader; (void)mode; (void)matches; (void)reason;
}

enum { EXPAGE_ADDR = 8, EXPAGE_HIST = 16 };
static struct { uint64_t addr, frame[EXPAGE_HIST]; uint32_t w[EXPAGE_HIST][NVN_METER_WORDS]; unsigned head, n; } g_expage[EXPAGE_ADDR];
static pthread_mutex_t g_expage_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_expage_st[8], g_expage_age[10], g_expage_lag[10];
int expage_n(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_EXPOSURE_AGE"); v = e && *e ? atoi(e) : 2; if (v < 0) v = 0; if (v > 6) v = 6;
        VKLOG("expage: the exposure meter read gets the newest result at least %d frames old%s (DM_VK_EXPOSURE_AGE, 0 off)", v, v ? "" : ": off"); }
    return v;
}
int vk_expage_writer_strict(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_EXPAGE_WRITER");
        v = !(e && !strcmp(e, "any"));
        VKLOG("meterfix: a meter block takes %s (DM_VK_EXPAGE_WRITER=%s)", v ? "only its writer's results (a named meter shader before any other)" : "every dispatch's copy, as before", e && *e ? e : "one (default)");
    }
    return v;
}
static struct { uint64_t key[4]; int named, told; uint64_t dropped; } g_expw[EXPAGE_ADDR];
static int expage_writer_drop(int k, uint64_t addr, uint64_t key) {
    const int named = nvn_meter_shader(key) != 0;
    int n = 0, known = 0;
    for (int i = 0; i < 4; i++) { if (g_expw[k].key[i] == key) known = 1; if (g_expw[k].key[i]) n++; }
    if (!known && n < 4) { g_expw[k].key[n] = key; n++; }
    if (named) g_expw[k].named = 1;
    if (n > 1 && !g_expw[k].told) {
        g_expw[k].told = 1;
        VKLOG("[RED] meterfix: meter block %#llx has %d writers: %016llx %016llx %016llx %016llx (a named meter shader's results are kept)", (unsigned long long)addr, n,
              (unsigned long long)g_expw[k].key[0], (unsigned long long)g_expw[k].key[1], (unsigned long long)g_expw[k].key[2], (unsigned long long)g_expw[k].key[3]);
    }
    if (!vk_expage_writer_strict() || named || !g_expw[k].named) return 0;
    if (!(g_expw[k].dropped++ % 2000)) VKLOG("meterfix: %llu results of a non-meter dispatch dropped for block %#llx (its named meter shader writes it)", (unsigned long long)g_expw[k].dropped, (unsigned long long)addr);
    return 1;
}
static void expage_put(uint64_t addr, uint64_t frame, const uint32_t w[NVN_METER_WORDS], uint64_t key) {
    if (!addr) return;
    pthread_mutex_lock(&g_expage_mu);
    int k = -1, fr = -1;
    for (int i = 0; i < EXPAGE_ADDR; i++) { if (g_expage[i].addr == addr) { k = i; break; } if (fr < 0 && !g_expage[i].addr) fr = i; }
    if (k < 0) {
        k = fr >= 0 ? fr : (int)(addr >> 4) % EXPAGE_ADDR;
        memset(&g_expage[k], 0, sizeof g_expage[k]);
        memset(&g_expw[k], 0, sizeof g_expw[k]);
        g_expage[k].addr = addr;
    }
    if (expage_writer_drop(k, addr, key)) { pthread_mutex_unlock(&g_expage_mu); return; }
    if (g_expage[k].n) { const unsigned last = (g_expage[k].head + EXPAGE_HIST - 1) % EXPAGE_HIST; if (frame < g_expage[k].frame[last]) g_expage[k].n = 0; }
    if (g_expage[k].n) { const unsigned last = (g_expage[k].head + EXPAGE_HIST - 1) % EXPAGE_HIST;
        if (g_expage[k].frame[last] == frame) { memcpy(g_expage[k].w[last], w, sizeof g_expage[k].w[last]); pthread_mutex_unlock(&g_expage_mu); return; } }
    const unsigned h = g_expage[k].head; g_expage[k].frame[h] = frame; memcpy(g_expage[k].w[h], w, sizeof g_expage[k].w[h]);
    g_expage[k].head = (h + 1) % EXPAGE_HIST; if (g_expage[k].n < EXPAGE_HIST) g_expage[k].n++;
    pthread_mutex_unlock(&g_expage_mu);
}
#if defined(DM_SNAPRYU)
static int expage_store(uint64_t address, const uint32_t w[NVN_METER_WORDS]) {
#if defined(__aarch64__) && defined(__SIZEOF_INT128__)
    if (address & 15) return 0;
    static struct { uint64_t a; void *alias; } cache[8]; static pthread_mutex_t cmu = PTHREAD_MUTEX_INITIALIZER;
    const uint64_t t0 = now_ns(); const uint64_t page = address & ~UINT64_C(4095);
    uint8_t *mapped = nvnh_import_alias((const void *)(uintptr_t)page, 4096); if (!mapped) return 0;
    void *alias = mapped + (address - page); int known = 0;
    pthread_mutex_lock(&cmu); for (int i = 0; i < 8; i++) if (cache[i].a == address && cache[i].alias == alias) { known = 1; break; } pthread_mutex_unlock(&cmu);
    if (!known) {
        const uint64_t t1 = now_ns();
        if (((uintptr_t)alias & 15) || !nvnh_range_writable(alias, NVN_METER_BYTES)) return 0;
        const uint64_t t2 = now_ns(); static _Atomic int slow;
        if (t2 - t0 > 1000000 && atomic_fetch_add(&slow, 1) < 10) VKLOG("expage: alias for %#llx: %.2f ms to map, %.2f ms to query", (unsigned long long)address, (t1 - t0) / 1e6, (t2 - t1) / 1e6);
        pthread_mutex_lock(&cmu); int k = 0; while (k < 7 && cache[k].a && cache[k].a != address) k++; cache[k].a = address; cache[k].alias = alias; pthread_mutex_unlock(&cmu);
    }
    __uint128_t v; memcpy(&v, w, sizeof v); __atomic_store_n((__uint128_t *)alias, v, __ATOMIC_RELEASE);
    return 1;
#else
    (void)address; (void)w; return 0;
#endif
}
static _Atomic uint64_t g_expage_want[4];
static _Atomic int g_expage_want_any;
static void expage_want(uint64_t a) {
    for (int i = 0; i < 4; i++) { if (atomic_load(&g_expage_want[i]) == a) return; }
    for (int i = 0; i < 4; i++) { uint64_t z = 0; if (atomic_compare_exchange_strong(&g_expage_want[i], &z, a)) { atomic_store_explicit(&g_expage_want_any, 1, memory_order_relaxed); VKLOG("expage: the game reads the meter block %#llx, which no meter dispatch fills: its writer is looked for", (unsigned long long)a); return; } }
}
int vk_expage_has_wanted(void) { return atomic_load_explicit(&g_expage_want_any, memory_order_relaxed) != 0; }
uint64_t vk_expage_wanted(uint64_t lo, uint64_t hi) {
    for (int i = 0; i < 4; i++) { const uint64_t a = atomic_load_explicit(&g_expage_want[i], memory_order_relaxed); if (a && a >= lo && a + NVN_METER_BYTES <= hi) return a; }
    return 0;
}
int vk_exposure_age_read(uint64_t address, nvn_meter_cpu_read *read) {
    const int age = expage_n(); if (!age) return 0;
    const uint64_t now = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED);
    uint32_t w[NVN_METER_WORDS]; int why = 6, have = 0; uint64_t got = 0, newest = 0;
    pthread_mutex_lock(&g_expage_mu);
    for (int i = 0; i < EXPAGE_ADDR; i++) {
        if (g_expage[i].addr != address) continue;
        for (unsigned q = 0; q < g_expage[i].n; q++) {
            const unsigned j = (g_expage[i].head + EXPAGE_HIST - 1 - q) % EXPAGE_HIST; const uint64_t f = g_expage[i].frame[j];
            if (f > newest) newest = f;
            if (f + (uint64_t)age <= now && !have) { have = 1; got = f; memcpy(w, g_expage[i].w[j], sizeof w); }
        }
        why = !g_expage[i].n ? 6 : newest > now ? 4 : !have ? 2 : now - got > 600 ? 3 : 0;
        break;
    }
    pthread_mutex_unlock(&g_expage_mu);
    if (why == 6) expage_want(address);
    if (!why) { const uint64_t t0 = now_ns(); if (!expage_store(address, w)) why = 5; const uint64_t dt = now_ns() - t0;
        static _Atomic uint64_t firsts, slow; if (!why && !atomic_fetch_add(&firsts, 1)) VKLOG("expage: first fixed-age value written (frame %llu, result of frame %llu, %.3f ms)", (unsigned long long)now, (unsigned long long)got, dt / 1e6);
        if (dt > 1000000 && atomic_fetch_add(&slow, 1) < 20) VKLOG("expage: a store took %.2f ms (the write preparation waited)", dt / 1e6); }
    pthread_mutex_lock(&g_expage_mu);
    const uint64_t n = ++g_expage_st[0];
    if (newest && newest <= now) g_expage_lag[now - newest < 9 ? now - newest : 9]++;
    if (!why) { g_expage_st[1]++; g_expage_age[now - got < 9 ? now - got : 9]++; } else g_expage_st[why]++;
    if (n <= 2 || !(n % 2000)) {
        char a[96], l[96]; int oa = 0, ol = 0;
        for (int i = 0; i < 10; i++) { oa += snprintf(a + oa, sizeof a - oa, "%s%llu", i ? "/" : "", (unsigned long long)g_expage_age[i]); ol += snprintf(l + ol, sizeof l - ol, "%s%llu", i ? "/" : "", (unsigned long long)g_expage_lag[i]); }
        VKLOG("expage: %llu meter reads, %llu given the value %d+ frames old (ages 0..9+: %s), as before: %llu none that old, %llu too old, %llu history ahead of the game, %llu no alias, %llu no history; replay lag behind the game 0..9+: %s",
              (unsigned long long)n, (unsigned long long)g_expage_st[1], age, a, (unsigned long long)g_expage_st[2], (unsigned long long)g_expage_st[3],
              (unsigned long long)g_expage_st[4], (unsigned long long)g_expage_st[5], (unsigned long long)g_expage_st[6], l);
    }
    pthread_mutex_unlock(&g_expage_mu);
    if (!why && read) { read->result = NVN_METER_CPU_AGED; memcpy(read->words, w, sizeof read->words); read->observed = 1; }
    return !why;
}
#endif
typedef struct meter_pre { uint32_t guest[NVN_METER_WORDS]; int game, refreshed; } meter_pre;
enum { MZ_BLOCKS = 8, MZ_HIST = 4 };
static struct { uint64_t addr; uint32_t w[MZ_HIST][NVN_METER_WORDS]; unsigned n; } g_mz[MZ_BLOCKS];
static pthread_mutex_t g_mz_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_mz_st[4];
static _Thread_local const meter_pre *g_mz_pending;
int vk_meter_zero_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_METER_ZERO");
        v = e && *e == '1';
        VKLOG("meterzero: a meter dispatch %s (DM_VK_METER_ZERO)", v ? "starts from a zeroed block, as before" : "starts from the block as it stands, the game's CPU writes copied to the GPU first");
    }
    return v;
}
static void mz_put(uint64_t addr, const uint32_t w[NVN_METER_WORDS]) {
    pthread_mutex_lock(&g_mz_mu);
    int k = -1;
    for (int i = 0; i < MZ_BLOCKS && k < 0; i++) if (g_mz[i].addr == addr) k = i;
    for (int i = 0; i < MZ_BLOCKS && k < 0; i++) if (!g_mz[i].addr) { k = i; g_mz[i].addr = addr; g_mz[i].n = 0; }
    if (k >= 0) {
        memcpy(g_mz[k].w[g_mz[k].n % MZ_HIST], w, sizeof g_mz[k].w[0]);
        g_mz[k].n++;
    }
    pthread_mutex_unlock(&g_mz_mu);
}
static int mz_game_wrote(uint64_t addr, const uint32_t g[NVN_METER_WORDS]) {
    int r = -1;
    pthread_mutex_lock(&g_mz_mu);
    for (int i = 0; i < MZ_BLOCKS; i++) {
        if (g_mz[i].addr != addr || !g_mz[i].n) continue;
        r = 1;
        const unsigned n = g_mz[i].n < MZ_HIST ? g_mz[i].n : MZ_HIST;
        for (unsigned j = 0; j < n; j++) if (!memcmp(g_mz[i].w[j], g, sizeof g_mz[i].w[j])) r = 0;
    }
    pthread_mutex_unlock(&g_mz_mu);
    return r;
}
void vk_meter_pre(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, uint64_t address, int copy) {
    VkBuffer dst;
    VkDeviceSize dst_offset;
    meter_pre *pre = vk_scratch(sizeof *pre, 16, &dst, &dst_offset);
    memset(pre, 0, sizeof *pre);
    memcpy(pre->guest, (const void *)(uintptr_t)address, sizeof pre->guest);
    pre->game = mz_game_wrote(address, pre->guest);
    g_mz_st[0]++;
    if (pre->game == 1) g_mz_st[1]++;
    if (pre->game < 0) g_mz_st[3]++;
    VkBufferMemoryBarrier b = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, buffer, offset, NVN_METER_BYTES};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &b, 0, NULL);
    if (copy && pre->game != 0) {
        vkCmdUpdateBuffer(cb, buffer, offset, NVN_METER_BYTES, pre->guest);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &b, 0, NULL);
        pre->refreshed = 1;
        g_mz_st[2]++;
    }
    b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &b, 0, NULL);
    g_mz_pending = pre;
    static uint64_t logged;
    if (g_tex_frame >= logged + 600) {
        logged = g_tex_frame;
        if (dm_perf_log_on())
            VKLOG("meterzero: present %llu: %llu meter dispatches, %llu found the game's own CPU write in the block, %llu of them copied to the block's GPU copy, %llu with no GPU result yet",
                  (unsigned long long)g_tex_frame, (unsigned long long)g_mz_st[0], (unsigned long long)g_mz_st[1], (unsigned long long)g_mz_st[2], (unsigned long long)g_mz_st[3]);
    }
}
void vk_exposure_sample(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset,
                        uint64_t address, uint64_t pool_base, uint64_t pool_serial,
                        uint64_t shader, unsigned mode, int staged, int copied) {
    VkBuffer dst;
    VkDeviceSize dst_offset;
    exposure_readback *readback = vk_scratch(sizeof *readback, _Alignof(exposure_readback), &dst, &dst_offset);
    *readback = (exposure_readback){
        .address = address, .pool_base = pool_base, .pool_serial = pool_serial,
        .shader = shader, .present = g_tex_frame, .mode = mode, .staged = staged, .copied = copied,
        .matches = 1,
    };
#if defined(DM_SNAPRYU)
    if (mode & (NVN_METER_FIX | EXPOSURE_CPU_TRACK)) readback->session = nvnh_title_session();
    if (mode & EXPOSURE_CPU_TRACK) readback->map_gen = nvnh_map_gen();
#endif
    readback->aged = expage_n() > 0;
    readback->pre = g_mz_pending;
    g_mz_pending = NULL;
    if ((mode & NVN_METER_SAMPLE_TRACE) || readback->aged || readback->pre) {
        const VkBufferMemoryBarrier computed = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer, .offset = offset, .size = NVN_METER_BYTES,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, NULL, 1, &computed, 0, NULL);
        const VkBufferCopy copy = {offset, dst_offset, NVN_METER_BYTES};
        vkCmdCopyBuffer(cb, buffer, dst, 1, &copy);
        const VkBufferMemoryBarrier host = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = dst, .offset = dst_offset, .size = NVN_METER_BYTES,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, NULL, 1, &host, 0, NULL);
    }
    post((post_op){.kind = POST_EXPOSURE_METER, .val = readback->words});
}

static exposure_sample *exposure_slot(const exposure_readback *r) {
    exposure_sample *oldest = &g_exposure_samples[0];
    for (unsigned i = 0; i < sizeof g_exposure_samples / sizeof *g_exposure_samples; i++) {
        exposure_sample *s = &g_exposure_samples[i];
        if (s->address == r->address) {
            oldest = s;
            break;
        }
        if (s->submitted < oldest->submitted) oldest = s;
    }
    if (oldest->address != r->address || oldest->pool_base != r->pool_base ||
        oldest->pool_serial != r->pool_serial || oldest->shader != r->shader ||
        oldest->map_gen != r->map_gen || oldest->session != r->session) {
        *oldest = (exposure_sample){.address = r->address, .pool_base = r->pool_base,
                                    .pool_serial = r->pool_serial, .shader = r->shader,
                                    .map_gen = r->map_gen, .session = r->session};
    }
    return oldest;
}

enum { LW_N = 16 };
static struct { _Atomic uint64_t addr, fence; } g_lw[LW_N];
static _Atomic uint64_t g_lw_st[5], g_lw_ns, g_lw_max;
int vk_landwait_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_EXPOSURE_LAND");
#if defined(DM_SNAPRYU)
        v = e && *e ? (*e != '0') : !nvnh_opt(NVNH_OPT_ASYNC_REPLAY);
#else
        v = !(e && *e == '0');
#endif
        VKLOG("landwait: a meter read gets %s (DM_VK_EXPOSURE_LAND)", v ? "what its last submitted writer landed, that one submission waited for, no gate" : "expage's fixed-age value, as before");
    }
    return v;
}
static void lw_note(uint64_t addr, uint64_t fence) {
    if (!addr || !fence) return;
    int free_slot = -1;
    for (int i = 0; i < LW_N; i++) {
        const uint64_t a = atomic_load_explicit(&g_lw[i].addr, memory_order_acquire);
        if (a == addr) {
            uint64_t f = atomic_load_explicit(&g_lw[i].fence, memory_order_relaxed);
            while (fence > f && !atomic_compare_exchange_weak(&g_lw[i].fence, &f, fence)) {}
            return;
        }
        if (!a && free_slot < 0) free_slot = i;
    }
    if (free_slot < 0) return;
    uint64_t z = 0;
    if (atomic_compare_exchange_strong(&g_lw[free_slot].addr, &z, addr)) atomic_store_explicit(&g_lw[free_slot].fence, fence, memory_order_release);
    else lw_note(addr, fence);
}
int vk_landwait_read(uint64_t addr) {
    if (!vk_landwait_on()) return 0;
    uint64_t fence = 0;
    for (int i = 0; i < LW_N; i++) if (atomic_load_explicit(&g_lw[i].addr, memory_order_acquire) == addr) { fence = atomic_load_explicit(&g_lw[i].fence, memory_order_acquire); break; }
    const uint64_t n = atomic_fetch_add(&g_lw_st[0], 1) + 1;
    if (!fence) {
        atomic_fetch_add(&g_lw_st[3], 1);
#if defined(DM_SNAPRYU)
        expage_want(addr);
#endif
        return 0;
    }
    else if (vk_fence_done() >= fence) atomic_fetch_add(&g_lw_st[1], 1);
    else {
        const uint64_t t0 = now_ns();
        int late = 0;
        pthread_mutex_lock(&g_done_mu);
        while (__atomic_load_n(&g_done, __ATOMIC_ACQUIRE) < fence) {
            const uint64_t spent = now_ns() - t0;
            if (spent >= 100000000ull) { late = 1; break; }
#if defined(_WIN32)
            const struct _timespec64 remaining = {0, (long)(100000000ull - spent)};
            if (pthread_cond_timedwait64_relative_np(&g_done_cv, &g_done_mu, &remaining)) { late = __atomic_load_n(&g_done, __ATOMIC_ACQUIRE) < fence; break; }
#else
            pthread_cond_wait(&g_done_cv, &g_done_mu);
#endif
        }
        pthread_mutex_unlock(&g_done_mu);
        const uint64_t dt = now_ns() - t0;
        atomic_fetch_add(&g_lw_st[2], 1);
        atomic_fetch_add(&g_lw_ns, dt);
        uint64_t m = atomic_load(&g_lw_max);
        while (dt > m && !atomic_compare_exchange_weak(&g_lw_max, &m, dt)) {}
        if (late) atomic_fetch_add(&g_lw_st[4], 1);
    }
    if (n <= 2 || !(n % 2000))
        VKLOG("landwait: %llu meter reads, %llu landed already, %llu waited (%.2f ms in all, longest %.2f), %llu no writer known, %llu past 100 ms",
              (unsigned long long)n, (unsigned long long)atomic_load(&g_lw_st[1]), (unsigned long long)atomic_load(&g_lw_st[2]), atomic_load(&g_lw_ns) / 1e6,
              atomic_load(&g_lw_max) / 1e6, (unsigned long long)atomic_load(&g_lw_st[3]), (unsigned long long)atomic_load(&g_lw_st[4]));
    return 1;
}
static void exposure_submitted(const exposure_readback *r, uint64_t frame, uint64_t fence, int accepted) {
    if (!(r->mode & EXPOSURE_CPU_TRACK) || r->matches != 1 || !r->address) return;
    pthread_mutex_lock(&g_exposure_mu);
    exposure_sample *s = exposure_slot(r);
    s->submitted = accepted ? fence : 0;
    s->submitted_frame = frame;
    if (!accepted) memset(s->words, 0, sizeof s->words);
#if defined(DM_SNAPRYU)
    if (accepted) exposure_cpu_publish(r, s);
#endif
    pthread_mutex_unlock(&g_exposure_mu);
}

static void exposure_done(const exposure_readback *r, uint64_t fence) {
    if ((r->mode & NVN_METER_FIX) && r->matches == 1 && r->trace_status == NVN_METER_RECORDED &&
        exposure_first(&g_exposure_zero_session, r->session))
        VKLOG("exposure meter zero: shader=%016llx addr=%#llx fence=%llu bytes=%u",
              (unsigned long long)r->shader, (unsigned long long)r->address,
              (unsigned long long)fence, (unsigned)NVN_METER_BYTES);
    if (r->mode & NVN_METER_TRACE)
        VKLOG("exposure meter: frame=%llu shader=%016llx addr=%#llx fence=%llu raw_words=%08x,%08x,%08x,%08x "
              "path=%s fix=%u",
              (unsigned long long)r->present, (unsigned long long)r->shader,
              (unsigned long long)r->address, (unsigned long long)fence,
              r->words[0], r->words[1], r->words[2], r->words[3],
              r->copied ? "copy" : r->staged ? "hy3" : "import", !!(r->mode & NVN_METER_FIX));
    if (!(r->mode & EXPOSURE_CPU_TRACK)) return;

    pthread_mutex_lock(&g_exposure_mu);
    for (unsigned i = 0; i < sizeof g_exposure_samples / sizeof *g_exposure_samples; i++) {
        exposure_sample *s = &g_exposure_samples[i];
        if (s->address != r->address || s->pool_base != r->pool_base ||
            s->pool_serial != r->pool_serial || s->shader != r->shader ||
            s->map_gen != r->map_gen || s->session != r->session ||
            s->submitted != fence) continue;
        s->completed = fence;
        break;
    }
    pthread_mutex_unlock(&g_exposure_mu);
}

#if defined(DM_SNAPRYU)
static unsigned exposure_hold(exposure_sample *s, uint64_t frame, unsigned mode, nvn_meter_cpu_read *read) {
#if defined(__aarch64__) && defined(__SIZEOF_INT128__)
    if (!__atomic_always_lock_free(NVN_METER_BYTES, NULL) || (s->address & 15) ||
        !s->completed || s->submitted != s->completed || s->map_gen != nvnh_map_gen() ||
        s->session != nvnh_title_session()) return NVN_METER_CPU_ALIAS;
    const uint64_t page = s->address & ~UINT64_C(4095);
    uint8_t *mapped = nvnh_import_alias((const void *)(uintptr_t)page, 4096);
    if (!mapped) return NVN_METER_CPU_ALIAS;
    void *alias = mapped + (s->address - page);
    if (((uintptr_t)alias & 15) || !nvnh_range_writable(alias, NVN_METER_BYTES) ||
        nvnh_map_gen() != s->map_gen) return NVN_METER_CPU_ALIAS;
    __uint128_t cached;
    memcpy(&cached, s->words, sizeof cached);
    const __uint128_t observed = __atomic_load_n((const __uint128_t *)alias, __ATOMIC_ACQUIRE);
    if (read) {
        memcpy(read->words, &observed, sizeof read->words);
        read->observed = 1;
    }
    if (!(mode & NVN_METER_HOLD)) return observed ? NVN_METER_CPU_NONZERO : NVN_METER_CPU_ZERO_NO_CACHE;
    if (observed) {
        if (observed != cached || s->restored_through != s->completed) {
            memcpy(s->words, &observed, sizeof s->words);
            s->cached_frame = frame;
            s->restored_through = 0;
        }
        return NVN_METER_CPU_NONZERO;
    } else if (cached && nvn_meter_recent(frame, s->cached_frame)) {
        __uint128_t expected = 0;
        dm_guest_write_prepare((void *)(uintptr_t)s->address, NVN_METER_BYTES);
        if (nvnh_map_gen() != s->map_gen || nvnh_title_session() != s->session) return NVN_METER_CPU_STALE;
        const int held = __atomic_compare_exchange_n((__uint128_t *)alias, &expected, cached, 0,
                                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        if (held) {
            s->restored_through = s->completed;
        } else if (expected) {
            memcpy(s->words, &expected, sizeof s->words);
            s->cached_frame = frame;
            s->restored_through = 0;
        }
        if (held && (exposure_first(&g_exposure_hold_session, s->session) || (g_exposure_options & NVN_METER_TRACE)))
            VKLOG("exposure meter hold: frame=%llu addr=%#llx completed_fence=%llu cached_frame=%llu",
                  (unsigned long long)frame, (unsigned long long)s->address,
                  (unsigned long long)s->completed, (unsigned long long)s->cached_frame);
        return held ? NVN_METER_CPU_HELD : NVN_METER_CPU_CPU_WON;
    }
    return cached ? NVN_METER_CPU_ZERO_STALE : NVN_METER_CPU_ZERO_NO_CACHE;
#else
    (void)s; (void)frame; (void)mode; (void)read;
    return NVN_METER_CPU_ALIAS;
#endif
}

uint64_t vk_exposure_invalidate_read(uint64_t base, uint64_t address, unsigned mode, nvn_meter_cpu_read *read) {
    uint64_t wait_target = 0;
    if (nvnr_trylock(&g_sub_lock)) {
        if (read) read->result = NVN_METER_CPU_VKGATE;
        if (mode & NVN_METER_TRACE) VKLOG("exposure meter invalidate candidate: skipped Vulkan replay gate busy");
        return 0;
    }
    const uint64_t done = vk_fence_done();
    if (g_cur >= 0 || !pool_tryrdlock()) {
        if (read) read->result = g_cur >= 0 ? NVN_METER_CPU_VKGATE : NVN_METER_CPU_POOLGATE;
        goto unlock_replay;
    }
    if (pthread_mutex_trylock(&g_exposure_mu)) {
        if (read) read->result = NVN_METER_CPU_STATE;
        goto unlock_pool;
    }
    const uint64_t frame = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED);
    const uint64_t map_gen = nvnh_map_gen();
    const uint64_t session = nvnh_title_session();
    for (unsigned i = 0; i < sizeof g_exposure_samples / sizeof *g_exposure_samples; i++) {
        exposure_sample *s = &g_exposure_samples[i];
        if (s->address != address) continue;
        if (s->pool_base != base) {
            if (read) read->result = NVN_METER_CPU_SERIAL;
            continue;
        }
        if (!s->submitted || s->map_gen != map_gen || s->session != session ||
            !nvn_meter_recent(frame, s->submitted_frame)) {
            if (read) read->result = NVN_METER_CPU_STALE;
            continue;
        }
        const vkpool_t *pool = NULL;
        for (int k = 0; k < g_npool; k++) {
            const vkpool_t *p = &g_pool[k];
            if (p->serial == s->pool_serial && p->base == base &&
                address >= p->lo && address < p->hi && p->hi - address >= NVN_METER_BLOCK) {
                pool = p;
                break;
            }
        }
        if (!pool) {
            if (read) read->result = NVN_METER_CPU_SERIAL;
            break;
        }
        if ((mode & NVN_METER_WAIT) && s->submitted > done) wait_target = s->submitted;
        const int ready = done >= s->submitted && s->completed == s->submitted;
        const int safe_hold = ready && !pool->bridge && done >= g_fence;
        if (read) {
            read->fence = s->submitted;
            read->result = !ready ? NVN_METER_CPU_PENDING : pool->bridge ? NVN_METER_CPU_ALIAS :
                           done < g_fence ? NVN_METER_CPU_OTHER_GPU : NVN_METER_CPU_UNCACHED;
        }
        if (g_exposure_options & NVN_METER_TRACE)
            VKLOG("exposure meter invalidate: frame=%llu addr=%#llx fence=%llu state=%s",
                  (unsigned long long)frame, (unsigned long long)address,
                  (unsigned long long)s->submitted, !ready ? "pending_or_unavailable" :
                  !safe_hold && (mode & NVN_METER_HOLD) ? "hold_skipped_unsafe" : "ready");
        if (safe_hold && ((mode & NVN_METER_HOLD) || (read && (read->flags & NVN_MEMORY_POOL_FLAGS_CPU_CACHED)))) {
            const unsigned result = exposure_hold(s, frame, mode, read);
            if (read) read->result = result;
        }
        break;
    }
    pthread_mutex_unlock(&g_exposure_mu);
unlock_pool:
    pool_unlock();
unlock_replay:
    nvnr_unlock(&g_sub_lock);
    return wait_target;
}

uint64_t vk_exposure_invalidate(uint64_t base, uint64_t address, unsigned mode) {
    return vk_exposure_invalidate_read(base, address, mode, NULL);
}

uint64_t vk_exposure_wait_budget_ns(void) { pthread_once(&g_exposure_once, exposure_init); return g_exposure_wait_ns; }
int vk_exposure_wait(uint64_t fence, uint64_t start_ns) {
    static _Atomic uint64_t calls, timeouts, contentions, total_ns;
    const uint64_t begin = now_ns();
    if (!g_exposure_wait_ns) return 0;
    if (begin - start_ns < g_exposure_wait_ns && vk_fence_done() >= fence) return 1;
    int contended = 0;
#if defined(_WIN32)
    if (begin - start_ns < g_exposure_wait_ns) {
        contended = pthread_mutex_trylock(&g_done_mu) != 0;
        if (!contended) {
            while (g_done < fence) {
                const uint64_t spent = now_ns() - start_ns;
                if (spent >= g_exposure_wait_ns) break;
                const struct _timespec64 remaining = {0, (long)(g_exposure_wait_ns - spent)};
                if (pthread_cond_timedwait64_relative_np(&g_done_cv, &g_done_mu, &remaining)) break;
            }
            pthread_mutex_unlock(&g_done_mu);
        }
    }
#else
    if (begin - start_ns < g_exposure_wait_ns)
        (void)mtl_wait(fence, g_exposure_wait_ns - (begin - start_ns));
#endif
    const int ok = vk_fence_done() >= fence && now_ns() - start_ns < g_exposure_wait_ns;
    const uint64_t elapsed = now_ns() - begin;
    const uint64_t n = atomic_fetch_add(&calls, 1) + 1;
    const uint64_t cut = ok || contended ? atomic_load(&timeouts) : atomic_fetch_add(&timeouts, 1) + 1;
    const uint64_t busy = ok || !contended ? atomic_load(&contentions) : atomic_fetch_add(&contentions, 1) + 1;
    const uint64_t sum = atomic_fetch_add(&total_ns, elapsed) + elapsed;
    if ((g_exposure_options & NVN_METER_TRACE) || n <= 2 || !(n & (n - 1)))
        VKLOG("exposure meter wait: fence=%llu outcome=%s us=%llu waits=%llu timeouts=%llu contended=%llu total_us=%llu",
              (unsigned long long)fence, ok ? "completed" : contended ? "contended" : "budget",
              (unsigned long long)(elapsed / 1000), (unsigned long long)n,
              (unsigned long long)cut, (unsigned long long)busy, (unsigned long long)(sum / 1000));
    return ok;
}
#endif

static void *completion_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "dm-vk-complete");
    if (dm_env_bool("DM_NVN_THREAD_PRIO", 1)) setpriority(PRIO_PROCESS, 0, -10);
    uint32_t oq_ep = ~0u; uint64_t oq_sum = 0; int oq_n = 0, oq_lost = 0, oq_logged = 0;   // r50: the current counter epoch's samples (vk_oq_reset)
    uint64_t metrics_ticket = 0, metrics_seq = 0, metrics_ns = 0;
    unsigned metrics_submits = 0, metrics_samples = 0;
    for (;;) {
        pthread_mutex_lock(&g_cmu);
        while (!g_ch) pthread_cond_wait(&g_ccv, &g_cmu);
        cpend *c = g_ch; pthread_mutex_unlock(&g_cmu);
        g_f0_sub = &c->f0;
        nvf0_scope completion, gpu_wait; vk_f0_begin(&completion, NVF0_COMPLETION, 0);
        vk_f0_begin(&gpu_wait, NVF0_GPU_WAIT, 0);
        const VkResult completion_result = wait_fence(c->fence);
        if (completion_result != VK_SUCCESS) {
            VKLOG("[RED] completion_main: wait_fence(%llu, frame %llu) failed with VkResult=%d",
                  (unsigned long long)c->fence, (unsigned long long)c->frame, (int)completion_result);
            void vk_ck_report(void); void vk_crumbs_report(void); vk_ck_report(); vk_crumbs_report();
        }
        const uint64_t lq_seen = now_ns();   // latq: the GPU done, as this thread sees it
#if defined(DM_SNAPRYU)
        void nvn_trace_gpu_completion(uint64_t fence, int reports_done);
        nvn_trace_gpu_completion(c->fence, 0);
        nvnc_gpu_done(c->content_sub);
        nvnt_complete("gpu_completed",c->fence);
        unsigned content_origin = nvnc_origin_push(NVNC_GPU_WRITEBACK);
#endif
        if (c->f0.id) f0_max(&g_f0_gpu_observed, c->fence);
        vk_f0_end(&gpu_wait, 0);
        const int crd = g_rdiag > 0; uint64_t ct = crd ? now_ns() : 0;
#define CRD(k) do { if (crd) { const uint64_t tn = now_ns(); g_rd_ns[k] += tn - ct; g_rd_n[k]++; ct = tn; } } while (0)
        s67_frame(c->frame);   // s67: a later frame: the one before has ended on the GPU
        const int measure = c->metrics_ticket != 0;
        if (measure) {
            if (metrics_submits && metrics_ticket != c->metrics_ticket) {
                VKLOG("FRAME_METRICS gpu seq=%llu ticket=%llu samples=%u submits=%u gpu_ns=%llu",
                      (unsigned long long)++metrics_seq, (unsigned long long)metrics_ticket,
                      metrics_samples, metrics_submits, (unsigned long long)metrics_ns);
                metrics_submits = metrics_samples = 0;
                metrics_ns = 0;
            }
            metrics_ticket = c->metrics_ticket;
            ++metrics_submits;
        }
        if (g_shadow_pools && c->rslot >= 0) { nvf0_scope copyback; vk_f0_begin(&copyback, NVF0_COPYBACK, 0);
            pools_copy_back(&g_slot[c->rslot]); vk_f0_end(&copyback, 0); }
        if (s56_any()) { nvf0_scope mirror; vk_f0_begin(&mirror, NVF0_MIRROR, 0);
            s56_land(c->fence); vk_f0_end(&mirror, 0); }   // s56: render targets written back into their storage, before the event / counter writes and g_done
        CRD(43);   // copy-backs, mirrors
        uint64_t tend = 0, tbeg = 0;
        gpupart_read(c->slot, c->frame);   // gpupart, latq
        if (g_tsq && c->slot >= 0) { uint64_t t[2]; if (vkGetQueryPoolResults(V.dev, g_tsq, 2 * (uint32_t)c->slot, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            tend = t[1]; tbeg = t[0];
            if (measure && tend >= tbeg) {
                metrics_ns += (uint64_t)((double)(tend - tbeg) * V.props.limits.timestampPeriod);
                ++metrics_samples;
            }
            if (t[1] > t[0])
            { uint64_t ns = (uint64_t)((double)(t[1] - t[0]) * V.props.limits.timestampPeriod); g_gpu_ns += ns; __atomic_fetch_add(&g130[4], ns / 1000, __ATOMIC_RELAXED); int k = (int)(c->frame % 64);   // bak130: g130[4]
              if (g_frame_gpu_of[k] != c->frame + 1) { g_frame_gpu[k] = 0; g_frame_gpu_of[k] = c->frame + 1; } g_frame_gpu[k] += ns; s67_span(t[0], t[1]); } } }
        if (g_pq && pass_times_on() && c->slot >= 0) {   // this submission's passes
            int np = c->npass; uint64_t t[PASSQ * 2];
            if (np && vkGetQueryPoolResults(V.dev, g_pq, (uint32_t)(c->slot * PASSQ * 2), (uint32_t)np * 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                for (int i = 0; i < np; i++) if (t[2 * i + 1] > t[2 * i]) { int f = (int)c->pmeta[i].fidx; g_pacc[f] += (double)(t[2 * i + 1] - t[2 * i]) * V.props.limits.timestampPeriod / 1e6; g_pcnt[f]++; g_plast[f] = c->pmeta[i]; if (f + 1 > g_pmax) g_pmax = f + 1; r138_add(&c->pmeta[i], (double)(t[2 * i + 1] - t[2 * i]) * V.props.limits.timestampPeriod / 1e6); s67_pass((double)(t[2 * i + 1] - t[2 * i]) * V.props.limits.timestampPeriod / 1e6, &c->pmeta[i]);
                    if (c->pmeta[i].fmt == VK_TS_OCC2) { __atomic_fetch_add(&g_o2_gpu_ns, (uint64_t)((double)(t[2 * i + 1] - t[2 * i]) * V.props.limits.timestampPeriod), __ATOMIC_RELAXED); __atomic_fetch_add(&g_o2_gpu_n, 1, __ATOMIC_RELAXED); } }
        }
        uint64_t now = c->n ? gpu_ticks() : 0;
        uint64_t occlusion[OQ], counter[CQ];
        int got_occlusion = 0, got_counter = 0;
        if (c->slot >= 0) {
            const vksub_t *slot = &g_slot[c->slot];
            if (slot->noq && g_oq)
                got_occlusion = vkGetQueryPoolResults(V.dev, g_oq, c->slot * OQ, (uint32_t)(slot->noq < OQ ? slot->noq : OQ),
                    sizeof occlusion, occlusion, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
            if (slot->ncq && tend && g_cq)
                got_counter = vkGetQueryPoolResults(V.dev, g_cq, c->slot * CQ, slot->ncq,
                    sizeof counter, counter, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
        }
        CRD(44);   // replaydiag: s67, timestamps, pass times, query results
        for (int i = 0; i < c->n; i++) {
            post_op *o = &c->ops[i];
            if (o->kind == POST_EXPOSURE_METER) {
                const exposure_readback *readback = (const exposure_readback *)(uintptr_t)o->val;
                if (completion_result == VK_SUCCESS && !c->f0.dropped) {
                    exposure_done(readback, c->fence);
                    if (readback->matches == 1 && readback->pre) mz_put(readback->address, readback->words);
                    if (readback->aged && readback->matches == 1) expage_put(readback->address, readback->present, readback->words, readback->shader);
                }
                continue;
            }
            if (o->kind == 1) {
#if defined(DM_SNAPRYU)
                nvnc_cpu((uint64_t)(uintptr_t)o->val, sizeof *o->val, NVNC_GPU_WRITEBACK);
#endif
                { uint8_t m[4]; report_later_mask(c->rslot >= 0 ? &g_slot[c->rslot] : NULL, o->wseq, (uint64_t)(uintptr_t)o->val, 4, m);
                  if (m[0] | m[1] | m[2] | m[3]) { g_report_later++; continue; } }
                dm_guest_write_prepare((void *)o->val, sizeof *o->val);
                if (o->mode == 1) *o->val += o->v; else *o->val = o->v; continue; }
            if (o->kind == 4) { if (o->v != oq_ep) { oq_ep = o->v; oq_sum = 0; oq_n = 0; oq_lost = 0; }   // ops complete in order: one epoch at a time
                if (o->mode == 2) { oq_sum += occ2_sum(o->addr, o->key, NULL); oq_n++; continue; }
                uint64_t r = 0; if (o->q < 0 || o->mode) oq_lost = 1; else if (got_occlusion) { oq_sum += occlusion[o->q % OQ]; oq_n++; } else if (vkGetQueryPoolResults(V.dev, g_oq, (uint32_t)o->q, 1, 8, &r, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) { oq_sum += r; oq_n++; } else oq_lost = 1;
                continue; }
            uint64_t oqv = vk_occ_fixed() >= 0 ? (uint64_t)vk_occ_fixed() : 1u << 20;
            if (g_oq && o->type == NVN_COUNTER_TYPE_SAMPLES_PASSED && o->mode != 8 && o->mode != POST_HALF) {
                if (o->v != oq_ep) { oq_ep = o->v; oq_sum = 0; oq_n = 0; oq_lost = 0; }
                oqv = oq_lost && !oq_sum ? 1 : oq_sum;
                if (oq_logged < 8) { oq_logged++; VKLOG("occlusion report %#llx: %llu samples (%d queries%s)", (unsigned long long)o->addr, (unsigned long long)oqv, oq_n, oq_lost ? ", some lost" : ""); }
                if (o->key && o->mode != 8) { occk_put(o->key, o->kf, oqv); if (o->key2) occk_put(o->key2, o->kf, oqv); }
                if (o->mode == 7 && !occ_land_on()) continue; }
            uint64_t ts = now, tq;
            if (o->q >= 0 && tend) {
                if (got_counter) tq = counter[o->q % CQ];
                else if (vkGetQueryPoolResults(V.dev, g_cq, (uint32_t)o->q, 1, 8, &tq, 8,
                                               VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) tq = UINT64_MAX;
            }
            if (o->q >= 0 && tend && tq <= tend) {
                uint64_t back = (uint64_t)((double)(tend - tq) * V.props.limits.timestampPeriod * 384 / 625); if (back < now) ts = now - back; }
            // render_cond: a timestamp report's counter field is 0, as on the GPU (gfx_vk_exec.c render_cond evaluates conditions on it)
            uint64_t rec[2] = {o->type == 0 || o->type == 0x10 ? (DM_GAME_RENDER_COND ? 0 : ts) : o->type == NVN_COUNTER_TYPE_SAMPLES_PASSED ? oqv : 0, ts};
            if ((o->type == 0 || o->type == 0x10) && o->mode != 8) b130_ts(c->frame, ts);   // bak130 (log only)
            if (o->mode == 8) rec[0] = o->key;   // occkey / replay2: a replay-time report left to this thread keeps the value it was queued with
            if (o->mode == POST_HALF) rec[1] = o->key;   // occ-s2: the queued timestamp, bytes 8..15 only (the counter word is the GPU's)
#if defined(DM_SNAPRYU)
            nvnc_cpu(o->addr, sizeof rec, NVNC_GPU_WRITEBACK);
#endif
            { uint8_t m[16]; report_later_mask(c->rslot >= 0 ? &g_slot[c->rslot] : NULL, o->wseq, o->addr, 16, m);
              if (o->mode == POST_HALF) memset(m, 1, 8);   // occ-s2: the counter word is not this thread's to write
              int any = 0, all = 1; for (int b = 0; b < 16; b++) { any |= m[b]; all &= m[b]; }
              if (all) { g_report_later++; continue; }
              dm_guest_write_prepare((void *)(uintptr_t)o->addr, sizeof rec);
              if (!any) memcpy((void *)(uintptr_t)o->addr, rec, sizeof rec);
              else { g_report_later++; for (int b = 0; b < 16; b++) if (!m[b]) ((volatile uint8_t *)(uintptr_t)o->addr)[b] = ((const uint8_t *)rec)[b]; } }
        }
        pthread_mutex_lock(&g_cmu); g_ch = c->next; if (!g_ch) g_ct = NULL; pthread_mutex_unlock(&g_cmu);
        if (g_prereset > 0 && c->rslot >= 0) { vksub_t *s = &g_slot[c->rslot];   // its command buffers reset here (slot_recycle); the slot is not taken before g_done passes this fence
            if (s->fence == c->fence) { for (int i = 0; i < s->nmain_alloc; i++) vkResetCommandBuffer(s->mains[i], 0); for (int i = 0; i < s->nup_alloc; i++) vkResetCommandBuffer(s->ups[i], 0); } }
#if defined(DM_SNAPRYU)
        nvnc_origin_pop(content_origin);
        nvn_trace_gpu_completion(c->fence, 1);
        nvnc_cpu_done(c->content_sub); // copyback, mirror landing and reports finished
        nvnt_complete("cpu_completed",c->fence);
#endif
        CRD(46); if (crd) g_rd_n[47] += (uint64_t)c->n;
#undef CRD
        pthread_mutex_lock(&g_done_mu); if (c->fence > g_done) __atomic_store_n(&g_done, c->fence, __ATOMIC_RELEASE); pthread_cond_broadcast(&g_done_cv); pthread_mutex_unlock(&g_done_mu);
        latq_put(3, c->frame, now_ns() - lq_seen, 0);   // latq: the syncs released
        latq_line(c->frame);
        vk_f0_end(&completion, 0);
        if (c->f0.first_error_event && (c->f0.first_error_event <= 64 || !(c->f0.first_error_event & (c->f0.first_error_event - 1))))
            VKLOG("NVN2 F0 completion: sub=%llu frame=%llu fence=%llu error_event=%llu first_result=%d first_part=%u accepted_parts=%u accepted_last_part=%u dropped=%d final_buffers=%u gpu_observed=%llu cpu_completed=%llu present_done_ticket=%llu",
                (unsigned long long)c->f0.id, (unsigned long long)c->f0.frame, (unsigned long long)c->fence,
                (unsigned long long)c->f0.first_error_event, c->f0.first_result, c->f0.first_part,
                c->f0.accepted_parts, c->f0.accepted_last_part, c->f0.dropped, c->f0.final_buffers,
                (unsigned long long)atomic_load(&g_f0_gpu_observed), (unsigned long long)vk_fence_done(),
                (unsigned long long)atomic_load(&g_f0_present_done));
        g_f0_sub = NULL;
        free(c->ops); free(c);
    }
    return NULL;
}
static void completion_start(void) {
    const char *metrics_flag = getenv("DM_VK_FRAME_METRICS");
    g_frame_metrics = metrics_flag && !strcmp(metrics_flag, "1");
    pthread_t t;
    if (pthread_create(&t, NULL, completion_main, NULL)) die("[vk] completion thread");
    pthread_detach(t);
}
// s15 (diagnostic, DM_VK_SLOWSUB=<ms>, off by default): a submission over that many ms logs where its time went: its start (and the wait for a free slot), the
// replay of its lists by record op (gfx_vk_exec.c ss_mark), its commit (and vkQueueSubmit with the queue lock, SnapRYU's submit_mutex: SnapRYU's present holds it
// across vkQueuePresentKHR); this thread's cycles, as ms at the cycles per ns of the normal submissions (a wall time far over it is time the thread did not run),
// the process's page faults, and the replay's own counters (descriptor sets, pipeline keys, new pipelines, texture uploads). First 120 slow ones, then every 40th
extern int g_ss_on; extern uint64_t g_ss_ns[64], g_ss_n[64]; extern const char *const g_op_names[64]; extern uint64_t g_pkg_n, g_pkg_ns;
void vk_ss_counts(uint64_t *cyc, uint64_t *faults);   // gfx_vk_present.c (Windows)
static uint64_t g_ss_thr, g_ss_b0, g_ss_b1, g_ss_v0[8], g_ss_cal_cyc, g_ss_cal_ns, g_ss_nslow, g_ss_nall, g_ss_nnorm, g_ss_norm_ns[64], g_ss_norm_n[64], g_ss_norm_wall;
static void ss_snap(uint64_t v[8]) { vk_ss_counts(&v[0], &v[1]); v[2] = g_vkst.ns_desc; v[3] = g_vkst.ns_pipe; v[4] = g_vkst.pipes_built; v[5] = g_pkg_ns; v[6] = g_pkg_n; v[7] = g_ss_slot_ns; }
int vk_slowsub_enabled(void) {
    if (g_ss_on < 0) {
        double ms = dm_env_f64("DM_VK_SLOWSUB", 0);
        g_ss_thr = ms > 0 ? (uint64_t)(ms * 1e6) : 0;
        g_ss_on = g_ss_thr > 0;
        if (g_ss_on) VKLOG("s15: submissions over %.1f ms are logged with where their time went (DM_VK_SLOWSUB)", ms);
    }
    return g_ss_on > 0;
}
static void ss_begin(void) {
    if (!vk_slowsub_enabled()) return;
    g_ss_b0 = now_ns(); ss_snap(g_ss_v0); memset(g_ss_ns, 0, sizeof g_ss_ns); memset(g_ss_n, 0, sizeof g_ss_n);
    { extern uint64_t g_ss_dr[8], g_ss_drn[8]; memset(g_ss_dr, 0, sizeof g_ss_dr); memset(g_ss_drn, 0, sizeof g_ss_drn); }   // s18
    g_ss_part_n = g_ss_part_lock = g_ss_part_sub = g_ss_main_lock = 0;   // s19
}
static void ss_begun(void) { if (g_ss_on > 0) g_ss_b1 = now_ns(); }
static void ss_end(uint64_t c0, uint64_t qs) {
    if (g_ss_on <= 0) return;
    uint64_t e = now_ns(), v[8], wall = e - g_ss_b0; ss_snap(v); for (int i = 0; i < 8; i++) v[i] -= g_ss_v0[i];
    g_ss_nall++;
    if (wall < g_ss_thr) {
        if (wall < g_ss_thr / 2) { g_ss_cal_cyc += v[0]; g_ss_cal_ns += wall; }
        for (int i = 0; i < 64; i++) { g_ss_norm_ns[i] += g_ss_ns[i]; g_ss_norm_n[i] += g_ss_n[i]; }
        g_ss_nnorm++; g_ss_norm_wall += wall;
        if (!(g_ss_nall % 1200)) VKLOG("s15: %llu submissions, %llu slow; normal ones %.2f ms each, %.3f cycles per ns", (unsigned long long)g_ss_nall, (unsigned long long)g_ss_nslow,
            g_ss_norm_wall / 1e6 / (double)g_ss_nnorm, g_ss_cal_ns ? (double)g_ss_cal_cyc / (double)g_ss_cal_ns : 0.0);
        return; }
    if (++g_ss_nslow > 120 && g_ss_nslow % 40) return;
    double cpn = g_ss_cal_ns ? (double)g_ss_cal_cyc / (double)g_ss_cal_ns : 0; uint64_t ops = 0; for (int i = 0; i < 64; i++) ops += g_ss_ns[i];
    char top[900]; int o = 0; uint64_t taken = 0;
    for (int k = 0; k < 8; k++) {
        int b = -1; for (int i = 0; i < 64; i++) if (!(taken >> i & 1) && g_ss_ns[i] && (b < 0 || g_ss_ns[i] > g_ss_ns[b])) b = i;
        if (b < 0) break; taken |= 1ull << b; double nn = g_ss_nnorm ? (double)g_ss_nnorm : 1;
        o += snprintf(top + o, sizeof top - (size_t)o, " %s %.2f ms/%llu (normal %.2f/%.0f);", g_op_names[b] ? g_op_names[b] : "?", g_ss_ns[b] / 1e6, (unsigned long long)g_ss_n[b], g_ss_norm_ns[b] / 1e6 / nn, g_ss_norm_n[b] / nn);
        if (o >= (int)sizeof top - 80) break; }
    VKLOG("s15: slow submission %.1f ms (%llu of %llu): start %.2f (slot wait %.2f), lists %.2f (ops %.2f), commit %.2f (vkQueueSubmit with the queue lock %.2f); thread CPU ~%.1f ms (%.1f Mcycles), page faults %llu; descriptor sets %.2f ms, pipeline keys %.2f ms (new pipelines %llu), texture uploads %.2f ms (%llu); ops:%s",
          wall / 1e6, (unsigned long long)g_ss_nslow, (unsigned long long)g_ss_nall, (g_ss_b1 - g_ss_b0) / 1e6, v[7] / 1e6, (c0 - g_ss_b1) / 1e6, ops / 1e6, (e - c0) / 1e6, qs / 1e6,
          cpn > 0 ? v[0] / cpn / 1e6 : -1.0, v[0] / 1e6, (unsigned long long)v[1], v[2] / 1e6, v[3] / 1e6, (unsigned long long)v[4], v[5] / 1e6, (unsigned long long)v[6], top);
    { extern uint64_t g_ss_dr[8], g_ss_drn[8];   // s18: the non-indexed draws by part (gfx_vk_exec.c draw)
        VKLOG("s18: DRAW parts: quad conversion %.2f ms/%llu, prepare_draw %.2f/%llu, command buffer+queries %.2f/%llu, indirect %.2f/%llu, quads %.2f/%llu, plain %.2f/%llu",
              g_ss_dr[0] / 1e6, (unsigned long long)g_ss_drn[0], g_ss_dr[1] / 1e6, (unsigned long long)g_ss_drn[1], g_ss_dr[2] / 1e6, (unsigned long long)g_ss_drn[2],
              g_ss_dr[3] / 1e6, (unsigned long long)g_ss_drn[3], g_ss_dr[4] / 1e6, (unsigned long long)g_ss_drn[4], g_ss_dr[5] / 1e6, (unsigned long long)g_ss_drn[5]); }
    VKLOG("s19: queue lock (SnapRYU: Scheduler::submit_mutex): %llu early parts waited %.2f ms for it and took %.2f ms to submit; the final submit waited %.2f ms for it",
          (unsigned long long)g_ss_part_n, g_ss_part_lock / 1e6, g_ss_part_sub / 1e6, g_ss_main_lock / 1e6);
}
uint64_t mtl_sub_commit(void) {
    uint64_t ss_c0 = g_ss_on > 0 ? now_ns() : 0;   // s15
    const int rd = rd_on(); if (rd) vk_rd_start();   // replaydiag: slots 10-16
    vksub_t *s = cur();
    vk_end_pass_land();
    if (g_occ2 >= 2) occ2_resolve(O2R_SUB);
    vk_rpt_flush();   // replay2: this submission's replay-time reports, before its completion guards (post ops) and vkQueueSubmit
    if (rd) vk_rd_mark(10);   // replaydiag: the open pass ended (and the reports written: replay2)
    pool_demand_report();
    pool_sync_host_barrier(s, s->main, 1);
    gpupart_end(s);   // gpupart
    if (g_tsq) vkCmdWriteTimestamp(s->main, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_tsq, 2 * (uint32_t)g_cur + 1);
    if (rd) vk_rd_mark(11);   // replaydiag: pool demand report, host barrier, end timestamp
    VkResult raw_end = vk_f0_result(vkEndCommandBuffer(s->main), "vkEndCommandBuffer(final-main)", s->nmain_used);
    if (rd) vk_rd_mark(12);   // replaydiag: vkEndCommandBuffer
    VkResult er = raw_end; if (s->cb_err && er >= 0) er = VK_ERROR_OUT_OF_HOST_MEMORY;
    s->f0.dropped = er < 0;   // keep the legacy policy result separate from the actual driver result
    if (s->f0.id && er < 0 && (s->f0.first_error_event <= 64 || !(s->f0.first_error_event & (s->f0.first_error_event - 1))))
        VKLOG("NVN2 F0 drop: sub=%llu frame=%llu error_event=%llu first_site=%s first_result=%d first_part=%u final_end=%d legacy_policy_result=%d accepted_parts=%u accepted_last_part=%u recorded_parts=%d",
            (unsigned long long)s->f0.id, (unsigned long long)s->f0.frame, (unsigned long long)s->f0.first_error_event,
            s->f0.first_site ? s->f0.first_site : "unknown", s->f0.first_result, s->f0.first_part, raw_end, er,
            s->f0.accepted_parts, s->f0.accepted_last_part, s->nmain_used);
    if (er < 0) {   // the driver refused something recorded in it: logged with what the submission held, then it is dropped and the game goes on
        if (g_occ2 >= 2) occ2_dropped();
        if (dm_sdk_ounce() && g_pool_compare_valid) {
            g_pool_compare_valid = 0;   // exact comparisons require an executed host-read barrier
            VKLOG("NVN2 pool sync: differential copies disabled after command-buffer failure; full copies retained until restart");
        }
        extern uint32_t g_sub_ops[64]; char ops[600]; int o = 0;
        for (int i = 0; i < 64 && o < (int)sizeof ops - 16; i++) if (g_sub_ops[i]) o += snprintf(ops + o, sizeof ops - (size_t)o, " %d:%u", i, g_sub_ops[i]);
        static int n; if (n++ < 3) VKLOG("[RED] vkEndCommandBuffer failed (%d): submission dropped; record ops (op:count)%s", er, ops);
        // NVN2 (Switch 2 boots): a memory code (out of host or device memory) with a driver heap at 90% of its budget or more is taken as an allocation failure and not
        // bisected: bisection drops ranges of the game's draws in the following submissions to find a draw the driver refuses. Only this submission is dropped. Adreno's
        // refusal of a too-big submission is a memory code too, so with the heaps under 90% (or no budget reported) it is bisected as before. HWAoI 11-15 (526 s, heap0
        // at 97% of its budget): a part refused at its end, bisection began, and the process stalled and faulted in the driver 12 s later
        int s2mem = 0;
        if (dm_sdk_ounce() && (er == VK_ERROR_OUT_OF_HOST_MEMORY || er == VK_ERROR_OUT_OF_DEVICE_MEMORY)) {
            char heaps[256]; int full = vk_heap_text(heaps, (int)sizeof heaps); s2mem = full > 0;
            static int nm; if (nm++ < 8) VKLOG("[RED] NVN2: the submission was refused with a memory code (%d): %s; driver heaps (usage/budget):%s", er,
                full > 0 ? "a heap is at 90% of its budget or more: dropped, not bisected" : full == 0 ? "the heaps are under 90% of their budget: bisected" : "no budget reported: bisected",
                heaps[0] ? heaps : " (not reported)"); }
        if (!s2mem) vk_bisect_result(0);
        if (s->nmain_sent) {   // parts already sent may still run: nothing more is submitted (the submission below only signals its fence)
            // NVN2: the open upload buffer (begun after the last part sent) is ended, so no command buffer of the slot is left recording when it is begun again
            // (vkBeginCommandBuffer on a recording buffer: VUID-vkBeginCommandBuffer-commandBuffer-00049). Its uploads go nowhere, as the rest of the submission
            if (dm_sdk_ounce() && s->up_used) { VkResult ue = vk_f0_result(vkEndCommandBuffer(s->up), "vkEndCommandBuffer(dropped-upload)", s->nmain_used); if (ue < 0) { static int nu; if (nu++ < 4) VKLOG("[RED] NVN2: the dropped submission's upload buffer did not end either (%d)", ue); } }
            s->nmain_sent = s->nmain_used; s->up_used = 0; s->cb_err = 0; s->no_ts = 1; vk_ubd_land_drop();
        } else {
            vkResetCommandPool(V.dev, s->pool, 0); VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            s->main = s->mains[0]; s->nmain_used = 1; s->cb_err = 0; s->no_ts = 1; g_main_cb = s->main;   // no timestamps: the slot's queries still hold an older submission's
            if (s->nup_used > 1) { s->up = s->ups[0]; s->nup_used = 1; }
            VKCHK(nvn2_begin(s->main, &bi, "vkBeginCommandBuffer (main)")); g_cmd_gen++; g_main_dirty = 0; s->up_used = 0; vk_ubd_land_drop();
            VKCHK(vk_f0_result(vkEndCommandBuffer(s->main), "vkEndCommandBuffer(empty-recovery)", s->nmain_used));
        }
    }
    else vk_bisect_result(1);
    { extern uint32_t g_sub_ops[64]; memset(g_sub_ops, 0, sizeof g_sub_ops); }
    if (s->up_used) { vk_img_barrier_all(s->up); VKCHK(vk_f0_result(vkEndCommandBuffer(s->up), "vkEndCommandBuffer(final-upload)", s->nmain_used)); }
    if (rd) vk_rd_mark(13);   // replaydiag: refusal handling, the upload buffer ended
    uint64_t f = ++g_fence;
    if (dm_sdk_ounce()) {
        // Guest-source writes may happen through imported aliases, raw stores,
        // mirrors, or completion operations even when no copied buffer was bound.
        // Do not narrow writes using virtual-address overlap: a distinct guest
        // address may alias the same physical pages. Any buffer write is a guard.
        int post_writes = 0;
        for (int i = 0; i < s->npost; ++i)
            if (s->post[i].kind == 1 || (s->post[i].kind == 2 && (s->post[i].mode != 7 || occ_land_on()))) { post_writes = 1; break; }   // (occkey: mode 7 writes no memory unless occland)
        int needs_completion = s->ngw || post_writes || s->ngml || g_sbufu_w != g_pool_unknown_write_start ||
            g_gmem_sub == g_nsubs || s56_any() || copyback_full();
        if (needs_completion) pool_fence_max(&g_pool_sync_fence, f);
    }
    if (g_ubd_watch && g_ubd_wn > 0) { extern uint64_t g_tex_frame; vk_watch_poll("submit"); g_ubd_wn--; VKLOG("ubd watch: submit fence %llu, present %llu, %d deferred updates open", (unsigned long long)f, (unsigned long long)g_tex_frame, g_nubd); }
    VkCommandBuffer cbs[1 + MAIN_CBS]; uint32_t ncb = 0; if (s->up_used) cbs[ncb++] = s->up; for (int i = s->nmain_sent; i < s->nmain_used; i++) cbs[ncb++] = s->mains[i];
    VkTimelineSemaphoreSubmitInfo ts = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 0, NULL, 1, &f};
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts, 0, NULL, NULL, ncb, cbs, 1, &g_timeline};
    if (rd) vk_rd_mark(14);   // replaydiag: completion guards, buffers listed
    uint64_t t0 = now_ns(); vk_queue_lock();
    if (g_ss_on > 0) g_ss_main_lock = now_ns() - t0;   // s19
    VkResult r = vkQueueSubmit(V.q, 1, &si, VK_NULL_HANDLE); vk_queue_unlock(); uint64_t qs_ns = now_ns() - t0; g_ns_submit += qs_ns;
    vk_f0_result(r, "vkQueueSubmit(final)", s->nmain_used);
    if (rd) vk_rd_mark(15);   // replaydiag: queue lock and vkQueueSubmit
#if defined(DM_SNAPRYU)
    if (er >= 0) nvnc_accept(s->content_sub, (unsigned)s->nmain_sent + 1, (unsigned)s->nmain_used, r);
    nvnc_sub_end(); // a signal-only recovery never accepts the missing commands
#endif
    if (r) { void vk_ck_report(void); void vk_crumbs_report(void); vk_ck_report(); vk_crumbs_report(); die("[vk] vkQueueSubmit: %d (device lost?)", r); }
    if (er >= 0) nvf0_accepted(&s->f0, s->nmain_used, s->nmain_used - s->nmain_sent);
    s->f0.fence = f; s->f0.final_buffers = ncb;
    if (s->f0.id) f0_max(&g_f0_submitted, f);
    s->fence = f;
#if defined(DM_SNAPRYU)
    // Bind diagnostic retirement records to the actual assigned fence, never a
    // prediction based on g_fence while a submission is still being recorded.
    int trace_n=s->ndf<256?s->ndf:256;
    for(int i=0;i<trace_n;i++) if((s->df[i].kind==0 || s->df[i].kind==1) && s->df[i].b)
        nvnt_event("retire_fence",__func__,0,(uint64_t)s->df[i].b,f,0,UINT32_MAX);
    if(s->ndf>trace_n)nvnt_event("retire_fence_truncated",__func__,0,0,f,(uint64_t)(s->ndf-trace_n),UINT32_MAX);
#endif
    if (s56_any()) s56_seal(f, er < 0);   // s56: this submission's write-backs land when it completes (refused: dropped)
    cpend *c = calloc(1, sizeof *c); c->fence = f; c->frame = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED); c->n = s->npost; c->rslot = g_cur; c->slot = s->no_ts ? -1 : g_cur; s->queries_initialized = !s->no_ts && er >= 0; s->no_ts = 0;
    c->f0 = s->f0;   // independent of ring-slot reuse once CPU completion is published
    if (g_frame_metrics)
        c->metrics_ticket = atomic_load_explicit(&g_metrics_last_present, memory_order_relaxed) + 1;
    c->content_sub = s->content_sub;
    c->npass = g_npass[g_cur]; memcpy(c->pmeta, g_pmeta[g_cur], sizeof(pass_meta) * (size_t)c->npass);
    s67_sub(c->frame);   // s67
    if (s->npost) {
        c->ops = malloc(s->npost * sizeof *c->ops);
        memcpy(c->ops, s->post, s->npost * sizeof *c->ops);
        if (er >= 0 && vk_landwait_on())
            for (int i = 0; i < c->n; i++) {
                if (c->ops[i].kind != POST_EXPOSURE_METER) continue;
                const exposure_readback *readback = (const exposure_readback *)(uintptr_t)c->ops[i].val;
                if (readback->matches == 1) lw_note(readback->address, c->fence);
            }
        const unsigned exposure_tracking = atomic_load(&g_exposure_options) & EXPOSURE_CPU_TRACK;
        if (exposure_tracking) {
            for (int i = 0; i < c->n; i++) {
                if (c->ops[i].kind != POST_EXPOSURE_METER) continue;
                exposure_readback *readback = (exposure_readback *)(uintptr_t)c->ops[i].val;
                exposure_submitted(readback, c->frame, c->fence, er >= 0);
            }
        }
    }
    pthread_mutex_lock(&g_cmu); if (g_ct) g_ct->next = c; else g_ch = c; g_ct = c; pthread_cond_signal(&g_ccv); pthread_mutex_unlock(&g_cmu);
    s->npost = 0; g_cur = -1; g_main_cb = VK_NULL_HANDLE; g_main_dirty = 0; g_pool_demand_active = 0;
    g_f0_sub = NULL;
    g_sub_owned=0;
    nvnr_unlock(&g_sub_lock);
    if (rd) vk_rd_mark(16);   // replaydiag: completion record handed to the completion thread
    ss_end(ss_c0, qs_ns);   // s15
    return f;
}
// s58b: a command buffer of the backend's own (gfx_vk_present.c s58's ring copy), submitted as a host submission: it takes the next fence
// (g_fence), signals the timeline with it, and the completion thread passes it in order, so g_done and every deferred free cover it.
// Outside a submission only (g_sub_lock); fence: an extra VkFence to signal, or VK_NULL_HANDLE
uint64_t vk_submit_extra(VkCommandBuffer cb, VkFence fence) {
    nvnr_lock(&g_sub_lock);
    nvf0_submission diag = f0_submission(), *previous = g_f0_sub; g_f0_sub = &diag;
    uint64_t f = ++g_fence;
    if (dm_sdk_ounce()) pool_fence_max(&g_pool_sync_fence, f);   // external commands have no binding inventory
    VkTimelineSemaphoreSubmitInfo ts = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 0, NULL, 1, &f};
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts, 0, NULL, NULL, 1, &cb, 1, &g_timeline};
    vk_queue_lock(); VkResult r = vkQueueSubmit(V.q, 1, &si, fence); vk_queue_unlock();
    vk_f0_result(r, "vkQueueSubmit(backend)", 0);
    if (r) { void vk_ck_report(void); void vk_crumbs_report(void); vk_ck_report(); vk_crumbs_report(); die("[vk] s58b: vkQueueSubmit (backend command buffer): %d (device lost?)", r); }
    diag.fence = f; diag.final_buffers = 1;
    if (diag.id) f0_max(&g_f0_submitted, f);
    cpend *c = calloc(1, sizeof *c); c->fence = f; c->frame = __atomic_load_n(&g_cur_frame, __ATOMIC_RELAXED); c->slot = -1; c->rslot = -1;
    c->f0 = diag;
    pthread_mutex_lock(&g_cmu); if (g_ct) g_ct->next = c; else g_ch = c; g_ct = c; pthread_cond_signal(&g_ccv); pthread_mutex_unlock(&g_cmu);
    g_f0_sub = previous;
    nvnr_unlock(&g_sub_lock);
    return f;
}
uint64_t mtl_last_fence(void) { return g_fence; }
int mtl_wait(uint64_t fence, uint64_t timeout_ns) {
    // A poll observes completion (including host writeback) without entering an OS wait.
    if (__atomic_load_n(&g_done, __ATOMIC_ACQUIRE) >= fence) return 1;
    if (!timeout_ns) return 0;
    struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl);
    uint64_t ns = (uint64_t)dl.tv_nsec + (timeout_ns > 3600ull * 1000000000ull ? 3600ull * 1000000000ull : timeout_ns);
    dl.tv_sec += (time_t)(ns / 1000000000ull); dl.tv_nsec = (long)(ns % 1000000000ull);
    pthread_mutex_lock(&g_done_mu);
    while (g_done < fence) if (pthread_cond_timedwait(&g_done_cv, &g_done_mu, &dl)) break;
    int ok = g_done >= fence; pthread_mutex_unlock(&g_done_mu);
    return ok;
}
void mtl_finish(void) { mtl_wait(g_fence, ~0ull); }
void mtl_drain(void) { mtl_finish(); vk_pipeline_cache_save(); }
