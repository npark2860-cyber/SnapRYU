// Windows port (from the Android port's): the Vulkan backend behind the replay interface of nvn_mtl.h (what nvn_mtl.m implements on Metal).
// Files: gfx_vk_core.c (device, memory pools, submissions, completion), gfx_vk_tex.c (formats, textures, samplers, registration tables),
// gfx_vk_shader.c (shader bundle, modules, layouts), gfx_vk_exec.c (command replay: passes, pipelines, descriptors, draws, copies), gfx_vk_present.c (window, swapchain).
// Version 1 is correct-first: whole-pipeline barriers between passes, full pipelines with a small dynamic state set, descriptor sets per draw.
#pragma once
#define VK_NO_PROTOTYPES
#include "video_core/nvn/nvn_shader_bridge.h"   // SnapRYU (lane B): Eden shaders
#include <vulkan/vulkan.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include "dm.h"
#include "nvn_obj.h"
#include "nvn_mtl.h"
#include "nvn_foundation_diag.h"
#if defined(DM_SNAPRYU)
#include "nvn_memory_content.h"
#include "nvnh_policy.h"
#include "nvn_exposure_meter.h"
#endif

// Foundation F0: NVN2-only observation; never changes resource/sync decisions.
int vk_f0_enabled(void);
void vk_f0_begin(nvf0_scope *scope, uint32_t kind, uint64_t bytes);
void vk_f0_end(nvf0_scope *scope, int32_t result);
VkResult vk_f0_result(VkResult result, const char *site, uint32_t part);
void vk_f0_report(void);
void vk_f0_present_done(uint64_t ticket);

#define VKLOG(...) LOG("[vk] " __VA_ARGS__)
#define VKRED_ONCE(id, ...) do { static int once_##id; if (!once_##id++) LOG("[RED] [vk] " __VA_ARGS__); } while (0)
#define VKCHK(x) do { VkResult r_ = (x); if (r_ < 0) die("[vk] %s failed: %d (%s:%d)", #x, r_, __FILE__, __LINE__); } while (0)   // (the site: several share one text)

// ---- Vulkan entry points (loaded from vulkan-1.dll: the loader, which picks the driver VK_DRIVER_FILES names, Turnip by default) ----
#define VK_FNS(X) \
    X(vkCreateInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceFormatProperties) X(vkGetPhysicalDeviceImageFormatProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR) \
    X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceSupportKHR)
#define VK_DEV_FNS(X) \
    X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkBindImageMemory) X(vkGetBufferMemoryRequirements) \
    X(vkGetImageMemoryRequirements) X(vkCreateImage) X(vkDestroyImage) X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler) X(vkMapMemory) X(vkFlushMappedMemoryRanges) X(vkInvalidateMappedMemoryRanges) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkUnmapMemory) X(vkResetCommandPool) X(vkResetCommandBuffer) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkDeviceWaitIdle) \
    X(vkCreateSemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) X(vkCreateFence) X(vkWaitForFences) X(vkResetFences) X(vkDestroyFence) \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) \
    X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) X(vkCmdClearAttachments) X(vkCmdResolveImage) \
    X(vkCreateRenderPass) X(vkCreateRenderPass2) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdBindVertexBuffers) X(vkCmdBindIndexBuffer) \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdSetBlendConstants) X(vkCmdSetStencilReference) X(vkCmdSetStencilCompareMask) X(vkCmdSetStencilWriteMask) \
    X(vkCmdSetDepthBias) X(vkCmdSetDepthBounds) X(vkCmdSetLineWidth) X(vkCmdDraw) X(vkCmdPushConstants) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect) X(vkCmdDrawIndirectCount) X(vkCmdDrawIndexedIndirectCount) X(vkCmdDispatch) X(vkCmdDispatchIndirect) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkCreateGraphicsPipelines) X(vkDestroyPipeline) X(vkCreateComputePipelines) X(vkCreatePipelineCache) \
    X(vkDestroyDescriptorSetLayout) X(vkDestroyPipelineLayout) \
    X(vkGetPipelineCacheData) X(vkCreateDescriptorPool) X(vkResetDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateBufferView) X(vkDestroyBufferView) X(vkGetBufferDeviceAddress) \
    X(vkCreateQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults) X(vkCmdBeginQuery) X(vkCmdEndQuery) \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR) X(vkQueuePresentKHR) \
    X(vkCmdBindTransformFeedbackBuffersEXT) X(vkCmdBeginTransformFeedbackEXT) X(vkCmdEndTransformFeedbackEXT) \
    X(vkGetRefreshCycleDurationGOOGLE) X(vkGetPastPresentationTimingGOOGLE)
#define VK_DECL(f) extern PFN_##f f;
VK_FNS(VK_DECL) VK_DEV_FNS(VK_DECL)

// ---- device ----
typedef struct {
    VkInstance inst; VkPhysicalDevice pd; VkDevice dev; VkQueue q; uint32_t qf;
    VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties mem;
    VkPipelineCache pcache;
    int has_bc, has_astc, has_gs, has_depth_clip_ctl, has_custom_border, has_robust2, has_xfb, has_bda, has_imageless, has_dtiming, has_dynrender, has_quad, has_tess, has_dbounds, has_demote, has_depth_clip_en;
    float max_aniso;
    int has_host_import; VkDeviceSize host_align; PFN_vkVoidFunction get_host_ptr_props;   // VK_EXT_external_memory_host (gfx_vk_core.c pool_zero_copy)
} vkdev_t;
extern vkdev_t V;
uint32_t vk_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);
int vk_query_heap_budgets(VkPhysicalDeviceMemoryProperties *mp_out, VkPhysicalDeviceMemoryBudgetPropertiesEXT *bg_out);
int vk_slowsub_enabled(void);
void vk_s63_wrap(void);
static inline VkCompareOp vk_cmp_op(int f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }
void vk_init(void);   // once, from mtl_init or the first use
void vk_tex_preserve_poll(uint64_t need);
int vk_tex_preserve_enabled(void);
typedef struct nvnr_submission { uint64_t fence; int slot, accepted_parts, active; } nvnr_submission;
void vk_sub_suspend(nvnr_submission *saved);
void vk_sub_resume(const nvnr_submission *saved);
void vk_tex_archive_prepare(void); // bounded transfer reserve, before memory pressure

// ---- memory pools (gfx_vk_core.c): the guest's pool memory is GPU memory where the driver can import it (VK_EXT_external_memory_host), else a GPU copy ----
typedef struct { uint64_t lo, hi; VkBuffer buf; VkDeviceMemory mem; void *ahb; int zero_copy; uint8_t *shadow; uint64_t serial, base, end; int flags, synced, noncoh; uint16_t s48d; uint64_t stamp, stamp0, sync_epoch; const void *span; VkDeviceAddress gpu; uint64_t used, retry, last_binding_fence; VkDeviceMemory mem2; int bridge; int s48; int s48b; uint8_t addr_given; uint16_t s48c; uint64_t dg_sync, dg_rev; } vkpool_t;   // sync_epoch: submission in which the copied contents were refreshed; serial: unique per pool made (caches of views over a pool's buffer key on it); [base, end): the game's pool, of which [lo, hi) is one chunk (ZC_CHUNK); flags: the NVN pool's (vk_pool_set_flags); synced, stamp, stamp0, span: a copied pool's incremental sync
void vk_pool_note_addr(const void *mem, uint64_t size);
void vk_pool_note_large_addr(const void *mem, uint64_t size);
void vk_pool_note_large_tex(const void *mem, uint64_t size);
int vk_pool_has(uint64_t addr, uint64_t len);
int vk_pool_has_large_addr(uint64_t *lo_out, uint64_t *hi_out);
vkpool_t *vk_pool_of(uint64_t addr, uint64_t len);   // the pool containing [addr, addr+len), NULL if none
int vk_buf_at(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off);   // GPU buffer + offset of a pool address range
int vk_pool_remap_ro(void *mem, size_t len);
// Tracked copies refresh at submission begin; NVN2 untracked copies may refresh on first binding, before GPU access.
void vk_pools_sync(VkCommandBuffer cb);
uint32_t vk_pool_gen(void);

// ---- submissions (gfx_vk_core.c) ----
typedef struct vksub vksub_t;
VkCommandBuffer vk_cmd(void);          // the current submission's main command buffer (recording)
VkCommandBuffer vk_cmd_peek(void);     // same handle without marking main dirty (for conditional preparation such as vk_tex_prepare)
int vk_main_dirty(void);
int vk_sub_open(void);                 // a submission is being recorded
VkCommandBuffer vk_upload_cmd(void);   // the current submission's upload command buffer (runs before the main one)
#if defined(DM_SNAPRYU)
void vk_oot_opening(void);
void vk_oot_opening_shutdown(void);
#endif
int vk_gmem_map(VkBuffer *buf, VkDeviceSize *size);
void vk_gml_note(const uint32_t *log);   // its write log, copied back after the submission (gfx_vk_core.c gml_copy_back)   // raw global memory: the memory pool table (dmsh_abi.h DMSH_GMEM_MAP_*), 0 when the device has no buffer device address
void *vk_scratch(VkDeviceSize n, VkDeviceSize align, VkBuffer *buf, VkDeviceSize *off);   // host-visible memory that lives until this submission completes
#if defined(DM_SNAPRYU)
int vk_exposure_mode(void);
void vk_exposure_trace_skipped(uint64_t shader, unsigned mode, unsigned matches, unsigned reason);
void vk_exposure_sample(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset,
                        uint64_t address, uint64_t pool_base, uint64_t pool_serial,
                        uint64_t shader, unsigned mode, int staged, int copied);
int vk_exposure_age_read(uint64_t address, nvn_meter_cpu_read *read);
int expage_n(void);
int vk_expage_has_wanted(void);
uint64_t vk_expage_wanted(uint64_t lo, uint64_t hi);
int vk_expage_writer_strict(void);
int vk_meter_zero_on(void);
void vk_meter_pre(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, uint64_t addr, int copied);
int vk_landwait_read(uint64_t addr);
uint64_t vk_exposure_invalidate_read(uint64_t base, uint64_t address, unsigned mode, nvn_meter_cpu_read *read);
uint64_t vk_exposure_invalidate(uint64_t base, uint64_t address, unsigned mode);
uint64_t vk_exposure_wait_budget_ns(void);
int vk_exposure_wait(uint64_t fence, uint64_t start_ns);
int vk_exposure_cpu_tracking(void);
int vk_exposure_cpu_begin(nvn_meter_cpu_read *read);
void vk_exposure_cpu_end(const nvn_meter_cpu_read *read);
void vk_exposure_cpu_report(uint64_t ticket);
void nvn_pwait_enter(int slot, const char *what);
void nvn_pwait_leave(int slot);
#endif
void vk_bar_flush(VkCommandBuffer cb);
uint64_t vk_bmerge(int k);
void vk_nondraw_note(void);
uint64_t vk_nondraw_seq(void);
int vk_set_barrier_mode(int mode);
void vk_s63_counts(uint64_t *kept, uint64_t *left);
int vk_pass_times_active(void);
void vk_rpt_flush(void);
int64_t vk_occ_fixed(void);
int vk_occ_keyed_on(void);
int vk_occ_report_words(uint64_t a, uint64_t n);
void vk_ubd_read_from(uint64_t a, uint64_t n, uint8_t *dst, const uint8_t *base);
uint64_t vk_sub_wver(void);
int vk_sub_gw_overlaps(uint64_t a, uint64_t n);
void vk_ssbo_bound(int st, uint64_t a, uint64_t n, int written, int indirect, int have_reach, uint64_t reach);
void vk_pool_id_ssbo(uint64_t key, uint64_t a, uint64_t n);
void vk_pool_id_args(uint64_t a, int len, int dispatch);
void vk_rc_occ_overwrite(uint64_t a, uint64_t n);
void vk_latq_submit_wait(uint64_t ns);
void vk_ck_report(void);
int rd_on(void);
void vk_rd_start(void);
void vk_rd_mark(int k);
void vk_rd_log(double frames);
extern int g_rdiag;
extern uint64_t g_rd_ns[64], g_rd_n[64];
int vk_nslot_in_use(void);
void vk_tex_mem_stats(uint64_t out[5]);   // NVN2 memory report (gfx_vk_core.c): live images, their bytes, evicted over their memory, evicted under memory pressure, NVN2 sparse layers' bytes
int vk_sparse_tiles_ok(void);   // NVN2 2D sparse tiles (gfx_vk_tex.c s2tile_*): sparse binding, sparseResidencyImage2D enabled and the standard 2D block shape (logged once)
void vk_image_sparse_reqs(VkImage img, uint32_t *n, VkSparseImageMemoryRequirements *r);   // vkGetImageSparseMemoryRequirements (0 when the entry point is missing)
uint64_t vk_tex_evict_mem(uint64_t want, uint64_t idle);
uint64_t vk_tex_evict_oom(uint64_t want); // actual allocation failure: may reclaim the recent working set, preserving contents
void vk_tex_mem_attrib(void);   // NVN2 diagnostic: the non-sparse images' device bytes by class and the 20 largest (nvn2_pressure)   // NVN2 memory pressure (gfx_vk_core.c nvn2_pressure): idle re-makeable images dropped, up to want bytes; 0 when g_img_mu is busy
int vk_sparse_bind_ok(void);   // NVN2 sparse layers: the device binds sparse image memory (sparseBinding, a graphics queue with sparse binding, vkQueueBindSparse)
int vk_bind_sparse_wait(const VkBindSparseInfo *bs);   // vkQueueBindSparse under the queue lock, waited for (2 s); 0 = done
void vk_queue_lock(void);
void vk_queue_unlock(void);
void vk_defer_free_buffer(VkBuffer b, VkDeviceMemory m);   // destroyed once the GPU has passed the current submission
void vk_defer_free_image(VkImage i, VkDeviceMemory m);
VkDeviceMemory vk_image_memory(const VkMemoryRequirements *req, uint32_t type, VkDeviceSize *off, void **sub);   // NULL on failure; *sub: a slot of a shared block, or NULL (memory of its own)
uint64_t vk_image_memory_growth(const VkMemoryRequirements *req, uint32_t type); // estimated NEW allocation bytes; zero when an existing free slot fits
void vk_defer_free_image_sub(VkImage i, void *sub);
uint64_t vk_image_release_completed(VkImage i, VkDeviceMemory m, void *sub, uint64_t bytes); // caller has proved all uses completed
uint64_t vk_image_allocation_size(void *sub, uint64_t bytes, uint32_t *live_slots);
uint64_t vk_image_trim_empty(void);
uint64_t vk_nvn2_memory_need(uint64_t extra); // bytes to reclaim before a large allocation (NVN2 only)
void vk_defer_free_view(VkImageView v);
VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout l);    // from this submission's descriptor pools
int vk_oq_real(void);   // r52: SAMPLES_PASSED reports are measured (r50's occlusion queries; 0 with DM_VK_OQ=0, whose fixed counter is not a measurement)
extern int g_occdiag, g_occ2;
extern uint64_t g_vk_pends;   // gfx_vk_exec.c: the replay thread's pass ends
void vk_occ2_begin(VkCommandBuffer cb, uint64_t ser); void vk_occ2_end(void); uint64_t vk_occ2_serial(void);
void vk_occd_read(uint64_t a, uint64_t n, int kind);
void vk_occ2_bind_read(uint64_t a, uint64_t n);   // occ-s3: a buffer bind over a pending report word resolves it first
typedef struct { uint64_t rx, ry, yc; int yrep; } vk_occ3_q;
void vk_occ2_pass_end(void); uint64_t vk_occ2_rseq(void); int vk_occ2_is_counting(void);
int vk_occ3_pred(const vk_occ3_q *q, uint32_t *off); int vk_occ3_wait(uint64_t r); void vk_occ3_begin(VkCommandBuffer cb, uint32_t off, int inv); void vk_occ3_end(VkCommandBuffer cb);
void vk_occ3_exec_log(double f, const uint64_t *core);
int vk_o3p_want(uint64_t ser, uint64_t plo, uint64_t phi); void vk_occ2_opp(void); int vk_occ2_unres_in(uint64_t a, uint64_t n); void vk_o3f_cond_note(uint64_t addr, int kind, int skip);
void vk_o3p_log(double f);
uint64_t vk_fence_done(void);   // highest submission with GPU work AND CPU copy-back/mirrors/post ops completed
void vk_frame_metrics_present(uint64_t ticket);

// ---- formats and textures (gfx_vk_tex.c) ----
typedef struct { VkFormat vk; VkComponentMapping swz; uint8_t kind; uint8_t depth, stencil, compressed, is_int, is_sint, bw, bh, bpb; } vkfmt_t;
const vkfmt_t *vk_fmt(int nvn_format);   // NULL when the format has no Vulkan counterpart on this device
typedef struct vkimg vkimg_t;
struct s2sparse;   // NVN2 sparse layered images (gfx_vk_tex.c s2sp_*)
struct vkimg {
    uint64_t residency_id; // image incarnation independent of optional F2 observation
    uint64_t content_id; // F2 stable observation incarnation, not a resource handle
    struct nvn_img_archive *archive; // lossless backing; a bounded clean copy may remain while resident
    uint64_t content_serial;         // increment before every possible write; validates retained file contents
    struct archive_save_job *preserve; // pins record and GPU source until collection
    uint64_t preserve_after;
    int preserve_orphan;
    int zero_shared; // Shared read-only zero backing; writes require private backing.
    VkImageCreateInfo zero_create; // Pointer-free dense creation snapshot.
    struct vkimg *zero_retired_next;
    void *zero_retired_views;
    uint64_t allocation_bytes;       // actual VkMemoryRequirements, not guest layout / sparse virtual size
    uint64_t residency_key;          // bounded eviction history; never used to identify image contents
    uint32_t residency_idle;         // learned reuse interval for normal pressure; critical reclamation still uses fences
    uint8_t released_hint;           // API object finalized; a cache hint, NEVER content/lifetime proof
    uint8_t no_storage_upgrade;      // r72: img_upgrade refused or format cannot take STORAGE_BIT
    uint8_t rdi_first;               // slot12 replaydiag: first use since made, 0 none yet, 1 a GPU write, 2 a read
    uint16_t rdi_slot;               // slot12 replaydiag: its entry in the new-image table (gfx_vk_tex.c rdi_*) + 1, 0 untracked
    uint32_t rdi_gen;                // slot12 replaydiag: the table window it was counted in
    struct s2tile *s2t;   // NVN2 2D sparse tiles (gfx_vk_tex.c s2tile_*)
    const void *rd_mem; uint64_t rd_len, rd_gen, rd_ev; int rd_ok;
    const void *unc_pool;   // bak86: the pool of an uncompressed texture cpu_first_use took (the CPU's writes); once the GPU wrote that pool, its only copy is this image   // NVN2 s24 guard (gfx_vk_tex.c s24_readable): its storage's last "readable" answer and the generation it was taken at
    struct s2sparse *s2sp;   // NVN2: a sparse layered image (memory per layer, bound as the game maps its storage); NULL for every other image
    VkImageUsageFlags usage; VkImageCreateFlags cflags;   // as created (an imageless framebuffer names them)
    VkImage img; VkDeviceMemory mem; void *sub; VkFormat fmt; VkImageViewType vtype; VkImageAspectFlags aspect;
    uint32_t w, h, d, layers, levels, samples; int target, nvn_format;
    VkImageLayout layout;           // version 1 keeps every image in GENERAL after its first use
    int packaged;                   // filled from guest memory (deswizzled upload), re-uploaded when its pages change
    uint64_t pkg_stamp; const void *pkg_span; uint64_t pkg_seen; uint64_t pkg_sgen;   // pkg_sgen: NVN2, the page-table generation at the upload of a texture in a vmode-2 pool
    uint64_t pkg_vhash, pkg_vframe;   // s24 (gfx_vk_tex.c pkg_verify): sampled words of its storage at the upload, and the present it was last checked at
    uint64_t pkg_tser;   // s27 (gfx_vk_tex.c): the texture object (serial) its storage was last uploaded or checked for
    nvn_texdesc pkg_d;              // r44: the description it was uploaded with (DM_VK_TEXDUMP raw blocks)
    const uint8_t *pkg_mem; size_t pkg_len; uint64_t pkg_used; int pkg_released; uint64_t cc_ser;   // its storage, the present it was last drawn at, protection given up (vk_tex_sweep); cc_ser: r73, the last serial cpu_first_use looked at
    uint64_t no_pkg_ser, no_pkg_cwgen;   // lock-free fast path in vk_tex: non-packaged serial verified at g_cw_gen
    uint64_t video_seq;                  // NVN2 (nx2:vdecsvc): sequence of the last CPU-decoded video frame uploaded into this image
    uint64_t used;                  // the present it was last looked up at (vk_tex: evict_overlaps)
    uint64_t made;                  // NVN2 (11-16): the present it was made at (img_evict_idle's minimum age)
    uint64_t gaddr; int refs;       // NVN2 (11-16): its storage's guest address; storage keys beyond the first that share it (sparse_share), each dropped once before the image
    uint64_t fdz_frame;             // depth images: 1 + the present at which a fragment shader that replaces depth last wrote it (gfx_vk_exec.c fdz)
    int gpu_w;                      // the GPU wrote it: an attachment, a storage image, a copy or clear destination (gfx_vk_exec.c); lin_copy keeps that until the CPU writes its storage
    int keep_gw;                    // bak91 (NVN2): kept by evict_overlaps although a newer texture was made over its memory (its contents exist only on the GPU); its bytes are in g_keep_gw_bytes
    uint64_t clr_pend, clr_fence;   // clrorder (diagnostic, 11-21, Lichii #185): a clear folded into the next pass's load op not yet begun (its sequence); the submission of its last clear recorded in the main command buffer
    int ovw;                        // relovl (11-21): a newer image over its memory was written by the GPU while it was kept (keep_gw): its contents are gone on the Switch too, dropped by ovw_sweep
    uint64_t lin_stamp; const void *lin_span; const uint8_t *lin_mem; size_t lin_len;   // lin_copy: the storage watched since the GPU wrote it
    uint64_t lin_gen;               // linear textures: the upload command buffer (g_up_gen) that last copied it from its pool (vk_tex: lin_copy)
    uint64_t depth_sub;   // the submission (gfx_vk_exec.c g_set_epoch) whose passes last used it as their depth attachment
    uint64_t depth_cut;   // and the command buffer within it (gfx_vk_exec.c g_cuts)
    int fixed_fmt;   // created with a format list (DM_VK_UBWC): views only in its format or its sRGB twin
    VkFormat fmt2;   // with fixed_fmt: the other format of its list (its sRGB twin), VK_FORMAT_UNDEFINED when the list is its format alone
    VkImageView full;               // a view of the whole image as created
    VkBufferView tbuf;              // buffer textures: a texel buffer view of the pool
    uint64_t last_use;              // submission fence of the last use
    int external_use;               // presented/read outside tracked NVN submissions: keep resident until its pool goes
    uint64_t pool; int64_t off, size; int flags;   // its storage (pool, offset, layout size) and NVN texture flags: images over the same memory find each other
    struct vkimg *ovl[8]; int novl;   // the other images over some of the same memory (a texture of another description over it: on the Switch it sees these texels)
    uint64_t wseq, rseen;             // when it was last rendered to (gfx_vk_tex.c g_wseq); the newest overlapping write already reported
    uint64_t wpres;                   // NVN2 diagnostic: 1 + the present (g_tex_frame) it was last rendered to as an attachment, 0 never
    uint64_t first_rf;                // pipeskip: 1 + the present it was first rendered to as an attachment, 0 never (Longshot targets_persistent)
    nvn_texdesc kd;                   // NVN2 diagnostic: the description it was made for ([alias] stale read: what differs)
};
vkimg_t *vk_tex(const tex_t *t);                                 // the image of a texture object (created, uploaded or refreshed as needed)
vkimg_t *vk_tex_peek(const tex_t *t);                            // NVN2 diagnostic: its image if one exists (by storage key), nothing made or uploaded
void vk_tex_gpu_mark(const tex_t *t);
void vk_tex_content_changed(vkimg_t *im); // conservative write invalidation, including uploads/copies/attachments
VkImageView vk_tbuf_rows_view(const tex_t *t);
VkBufferView vk_tbuf_copy_view(const tex_t *t);   // r75: a texture buffer below the texel-buffer alignment, through an aligned copy
void vk_defer_free_bview(VkBufferView v);   // r75   // r74: a texture buffer as 2D rows of NVN_TBUF_ROW texels (gfx_vk_tex.c)   // r72: the GPU wrote this texture (an attachment, a storage image, a copy or clear destination): mtl_tex_gpu_owned
void vk_lrz_forget(vkimg_t *im);                                 // an image is being dropped: the pass code forgets it (gfx_vk_exec.c)
int vk_window_bottom_up(void);                                   // the game draws in lower-left origin mode: its window image is stored bottom-up (gfx_vk_exec.c)
enum vk_view_role { VK_VIEW_SAMPLED, VK_VIEW_ATTACHMENT, VK_VIEW_STORAGE };
VkImageView vk_tex_view(const tex_t *t, const view_t *v, int dim, int arrayed, int as_attachment, vkimg_t **img_out);   // a view for sampling / storage / rendering
void vk_watch(const vkimg_t *im, const char *what);   // DM_VK_WATCH (gfx_vk_exec.c)
extern _Thread_local int g_treg_is_cur;
extern _Thread_local int g_vk_storage_want;
extern _Thread_local int g_storage_ro;
int vk_tex_is_static_pkg(const vkimg_t *im, const tex_t *t);
int vk_tex_static_still_ok(vkimg_t *im, uint64_t tser);
void vk_clrdiag_fold(vkimg_t *im);
void vk_clrdiag_done(vkimg_t *im);
void vk_res_note_scene(uint32_t w, uint32_t h);
void vk_gwr_add(const void *mem, uint64_t size);
void vk_tex_watch_add(uint64_t serial, uint64_t lo, uint64_t hi);
void vk_rdi_log(void);
vkimg_t *vk_tex_by_id(int tid, const view_t **view_out, const tex_t **tex_out);   // registered texture ID → image (NULL if none)
VkSampler vk_samp_by_id(int sid);
extern __thread VkFormat vk_view_fmt; extern __thread uint32_t vk_view_layers;   // the format and layer count of the view vk_tex_view last returned on this thread
VkImageView vk_dummy_view(int dim, int arrayed, int ms, int storage, int is_int);
VkSampler vk_dummy_sampler(void);
int vk_samp_cmp(int sid);   // r46: the registered sampler's compare mode (-1 not registered)
VkSampler vk_samp_cmp_variant(int sid, int want);   // r46: the sampler with compare on (want 1) or off (0), other parameters as registered
enum oot_lighting_pass { OOT_LIGHT_NONE, OOT_TREE_SHADOW, OOT_LOCAL_SHADOW, OOT_VOLUME_FOG, OOT_FOG_COMPOSITE };
enum oot_lighting_pass vk_oot_lighting_pass(int stage, uint64_t shader);
VkSampler vk_oot_lighting_sampler(enum oot_lighting_pass pass, int sid, int dref, VkImageAspectFlags aspect, VkSampler original);
VkBufferView vk_dummy_tbuf(int storage);
void vk_end_pass_land(void);   // vk_end_pass, then the deferred uniform updates land (before copies, dispatches, the submission's end)
void vk_img_barrier_all(VkCommandBuffer cb);   // version 1: one global memory barrier (all images stay in GENERAL)
void vk_tex_prepare(VkCommandBuffer cb, vkimg_t *im);   // first use: transition from UNDEFINED to GENERAL (and upload a packaged texture)

// ---- shaders (gfx_vk_shader.c) ----
enum { RK_SUPPORT, RK_CBUF, RK_C1, RK_DRV, RK_SBUF, RK_UBO_PTR, RK_SBUF_UBO, RK_TEX, RK_TBUF, RK_IMG, RK_IMG_TBUF, RK_TEX_C2A, RK_TEX_UBO, RK_TBUF_UBO, RK_IMG_UBO, RK_GMEM_MAP, RK_GMEM_LOG, RK_UNKNOWN = 255 };   // RK_GMEM_*: 15, 16 (shader_vk.py KIND)
enum { RD_UBO, RD_SSBO, RD_SAMPLED, RD_STORAGE, RD_TBUF, RD_STORAGE_TBUF, RD_IMAGE, RD_SAMPLER };
enum { RS_NONE, RS_TEX, RS_SLOT, RS_ID, RS_UBO };
typedef struct __attribute__((packed)) { uint8_t kind, desc, dim, flags; uint16_t binding, count; int16_t reg; uint8_t samp, fmt; int32_t off, samp_arg; } dmsv_bind;
// DMSV flags: the writer bit takes precedence. Older bundles cannot distinguish
// an absent resource record from a read-only one and have no confirmed-read bit.
static inline int vk_bundle_ssbo_access(unsigned flags) {
    if (flags & 4) return 1;
    return (flags & 16) ? 0 : -1;
}
void vk_ssbo_bound(int stage, uint64_t address, uint64_t size, int written,
                   int indirect, int has_reach, uint64_t reach);
_Static_assert(sizeof(dmsv_bind) == 20, "dmsv_bind");
typedef struct {
    uint64_t key; int stage;          // NVN stage: 0 vertex 1 fragment 2 geometry 3 tess control 4 tess eval 5 compute
    VkShaderModule mod;
    VkDescriptorSetLayout dsl; int set;   // the set this stage's bindings were moved to (vertex 0, fragment 1, geometry 2, compute 0)
    int nbind; const dmsv_bind *b;
    const uint8_t *c1; uint32_t c1_len; VkBuffer c1_buf; VkDeviceSize c1_off;
    uint32_t local[3];
    uint8_t dyn[96]; int ndyn;          // bindings of uniform buffers bound with a dynamic offset (gfx_vk_exec.c stage_set), and their count
    int xfb; uint32_t xfb_stride[4];    // a vertex shader that captures transform feedback (its SPIR-V has the Xfb execution mode), and each buffer's stride
    const struct nvn_xfb_layout *xfb_layout;   // s30b, Eden mode: the layout its control section declares (gfx_vk_shader.c vk_shader_xfb), which also sets the two above
    uint32_t *spv, nspv;                // its SPIR-V as the module was made from it, for the variants below
    struct { uint64_t um, im; uint32_t xo; int fd; VkShaderModule mod; uint32_t xp, xr; } var[8]; int nvar;   // variants whose sampled bindings (bit = index in b) of an integer view read uint (um) / int (im) texels,
                                                                                    // that declare the vec4 outputs xo (bit = location) the next stage reads, and (fd) that write gl_FragDepth = gl_FragCoord.z
                                                                                    // (xp, geometry: those of xo it passes on from the vertex shader, spv_gs_pass, read at xr; vertex: outputs also written at xr, spv_vs_dup)
    int layer_out;                      // r76: a vertex, geometry or tessellation shader that writes gl_Layer (BuiltIn Layer)
    int depth_repl;                     // a fragment shader that writes gl_FragDepth (DepthReplacing / DepthGreater / DepthLess)
    uint32_t in_locs, out_locs;         // the vec4 (or per-vertex vec4) inputs and outputs it declares, by location
    uint64_t dref[2];                   // r46: bindings 0-127 whose image type is a depth image (the translator's shadow samplers, read with Dref)
    int setmemo;                        // gfx_vk_exec.c stage_set: 1 its set may be memoized per stage, 2 not (it reads handles or addresses from uniform buffer memory), 0 not known yet
    struct nvn_eden_shader *eden;       // SnapRYU (lane B): the shader for Eden's recompiler (video_core/nvn/nvn_shader_bridge.h); with it the fields above from mod on are unused
} vkshader_t;
vkshader_t *vk_shader(uint64_t key, int stage);   // NULL when the bundle has no such shader (Eden mode: when SetShaders gave no readable code for the key)
int vk_shader_stage(uint64_t key);   // the shader's NVN stage, -1 unknown
int vk_eden_mode(void);   // SnapRYU (lane B): 1 = NVN shaders go through Eden's recompiler and pipeline cache (default), 0 = the shaders.dmsv bundle (DM_VK_EDEN=0, bring-up A/B only)
VkShaderModule vk_shader_module(vkshader_t *s, uint64_t um, uint64_t im, uint32_t xo, int fd, uint32_t xp, uint32_t xr);   // the module, or its variant (integer views; extra outputs, xp of them passed on from the vertex shader; fragment depth written)
void vk_shaders_open(const char *path);
VkBuffer vk_support_buffer(void);
VkBuffer vk_zero_buffer(void);
VkBuffer vk_wsink_buffer(void);   // rptfix: written bindings with nowhere to go (gfx_vk_shader.c)

// ---- replay (gfx_vk_exec.c) ----
void vk_exec_reset(void);   // per submission
void vk_end_pass(void);     // close an open render pass
int vk_rec_pass_state(void);
int vk_cbar_next_dispatch(const uint8_t *q);
void vk_rd_log(double frames);

// ---- presentation (gfx_vk_present.c) ----
void vk_present_init(void);
uint64_t vk_present(const tex_t *t, double period, const int crop[4]);

// F1 observes actual allocation boundaries without patching the Vulkan dispatch.
#if defined(DM_SNAPRYU)
#include "nvn_memory_observe.h"
#else
#define NVNH_HOST_PROPERTIES(f,d,t,p,r) (f)(d,t,p,r)
#endif

uint64_t vk_tex_reclaim_completed(uint64_t want); // owner-safe cheap cohorts, no preservation I/O
uint64_t vk_tex_recover_pool(uint64_t want); // bounded pending preservation; caller releases pool/submission locks
void vk_tex_trim_released(uint64_t budget); // bounded recreatable cache, before submission locks

// PR #138 zero backing; release through the ordinary image allocation token.
int vk_image_zero_lookup(VkImage image,const void *key,uint32_t length,VkDeviceMemory *memory,void **allocation);
int vk_image_zero_publish(VkDeviceMemory memory,uint64_t bytes,const void *key,uint32_t length,void **allocation);
uint64_t vk_image_zero_bytes(void);
void vk_tex_own(vkimg_t *im);
void vk_tex_pressure_update(uint64_t usage,uint64_t budget);
