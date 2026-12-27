// Android port, Vulkan backend: the command replay (mtl_exec, see gfx_vk.h and nvn_obj.h's record format).
// State records update a shadow of the NVN state; a draw or dispatch turns it into a pipeline (cached by everything that shapes it), descriptor sets (one per
// stage, filled from the shader's reflection: uniform slots, the shader's c1, the driver's c0 / c2 segments, textures and samplers by handle, images, storage
// buffers) and the draw. Render passes open lazily at the first draw or clear after SetRenderTargets and close before anything that is not drawing.
// Version 1 orders everything with whole-pipeline barriers around passes, copies and dispatches.
#include "gfx_vk.h"
#include "nvn_hmap.h"
#include "../gfx/tex/nvn_deswizzle.h"
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

VkPipelineLayout vk_pipeline_layout(VkDescriptorSetLayout sets[5], int nsets);
void vk_shader_c1(vkshader_t *s, VkBuffer *buf, VkDeviceSize *off, VkDeviceSize *len);
VkBufferView vk_tbuf_view(const tex_t *t);
void vk_sub_update(uint64_t dst, const void *data, uint64_t n);
int prog_key(const prog_t *p, unsigned st, uint8_t key[8]);

// ---------------- NVN state shadow ----------------
static struct {
    const prog_t *prog; vkshader_t *sh[6]; int prog_ok;
    p_bind_buf ubo[6][16], ssbo[6][16];
    uint64_t ubo_snap[6][16];   // ubosnap: snapshot ref of the binding's marker (hle_nvn.c: its bytes at the submit), 0 none
    uint64_t tex[6][256], samp[6][128], img[6][32];
    blend_st blend[8]; color_st color; chmask_st chmask; ms_st ms; poly_st poly; ds_st ds;
    uint32_t vattr[16]; vs_st vstream[16]; NVNbufferRange vbuf[16];
    float vp[16][4]; float dnear, dfar, dnear_m[16], dfar_m[16]; p_scissor sc, sc_m[16]; int sc_set;
    uint16_t vp_set, sc_m_set, dr_m_set; uint32_t vpm_gen;
    uint8_t vp_sw[16][4];   // vp_sw: viewport swizzles XOR the identity (p_vp_swizzle)
    int sref[2], smask[2], swmask[2];
    p_poly_offset pofs; float blendc[4], alpha_ref; int depth_clamp, rast_discard, prim_restart;
    int patch_n, db_on; float db_lo, db_hi;   // r69: SetPatchSize, SetDepthBounds
    int tex_base, samp_base;   // r90: where the bound texture / sampler pool's IDs start in the host table (OP_SET_TEX_POOL / OP_SET_SAMP_POOL), for handles read from uniform buffers
    uint8_t push[2][DMSH_PUSH_SIZE];   // NVN2 push constants (OP_PUSH_CONST): block 0 graphics/compute mirror for legacy/GSR readers
    uint8_t push_gfx[6][DMSH_PUSH_SIZE], push_cs[2][DMSH_PUSH_SIZE], push_cs_set[2];   // NVN2 per-stage graphics and dual-block compute push constants
    tex_t rt_col[8], rt_dep; view_t rt_cview[8], rt_dview; uint8_t rt_has_col[8], rt_has_cview[8], rt_has_dep, rt_has_dview; int rt_n; uint32_t rt_bad[8];   // rt_bad: the first word of a colour slot that is not a texture object (traces)
    int64_t row_stride, image_stride;
    // the open render pass
    int pass_open; uint32_t pass_w, pass_h; VkFormat cfmt[8], dfmt; VkImageAspectFlags daspect; uint32_t samples; int ncol;
    VkPipeline bound_pipe; int rp_pass;   // rp_pass: the open pass began with vkCmdBeginRenderPass
} S;
static p_tf_bind g_tf[4]; static uint64_t g_tf_off[4]; static int g_tf_on, g_tf_in_pass; static uint32_t g_tf_verts;   // transform feedback: buffers, bytes written into each, capture on, a capture in the open pass (xfb_begin), vertices captured since Begin
static int g_rc_skip;   // a render-enable block evaluated false is active (persists per NVN queue)
static int g_rcg_on, g_rcg_inv, g_rcg_binv; static uint32_t g_rcg_off, g_rcg_boff; static VkCommandBuffer g_rcg_cb;   // occ-s3: GPU conditional rendering state
static int g_depth_zero = 1, g_lower_left;
void mtl_set_depth_zero(int on) { g_depth_zero = on; }
void mtl_set_origin_lower_left(int on) { g_lower_left = on; }
static int g_queue_ll;   // the queue's SET_WINDOW_ORIGIN raster flip (hle_nvn.c, per submission): it reverses the winding only, as nvn_mtl.m front_ccw
void mtl_set_queue_origin_lower_left(int on) { g_queue_ll = on != 0; }
// NVN's upper-left mode has clip space y up (as Metal and D3D): it is drawn with a flipped viewport over the same top-left rectangle, lower-left mode without
// one; the scissor is then never flipped and the winding follows nvn_mtl.m's. Drawn the other way, every blit flipped the picture (NEO docked: upside down)
// and the winding had to be inverted. DM_VK_FLIPY=0 brings the old way back
#include <dlfcn.h>
static int g_flipy;
// Lower-left mode then stores the window image bottom-up (GL's rows), so the present flips it as nvn_mtl.m does (Celeste's MonoGame keeps NVN's default lower-left origin)
int vk_window_bottom_up(void) { return g_lower_left && g_flipy; }
static void state_reset(void) {
    memset(&S, 0, sizeof S);
    S.dnear = 0; S.dfar = 1;
    for (int i = 0; i < 16; i++) { S.dnear_m[i] = 0; S.dfar_m[i] = 1; }
    S.chmask.mask = 0xffffffffu;
    S.color.logic_op = 3;
    S.poly.front = 1; S.poly.mode = 2;
    S.ds.dw = 1; S.ds.df = 2; S.ds.sf_f = S.ds.sf_b = 8; S.ds.fail_f = S.ds.zfail_f = S.ds.zpass_f = S.ds.fail_b = S.ds.zfail_b = S.ds.zpass_b = 1;
    S.smask[0] = S.smask[1] = S.swmask[0] = S.swmask[1] = 0xff;
    for (int i = 0; i < 8; i++) { S.blend[i].target = i; S.blend[i].src_rgb = S.blend[i].src_a = 2; S.blend[i].dst_rgb = S.blend[i].dst_a = 1; S.blend[i].eq_rgb = S.blend[i].eq_a = 1; }
}
// r72 (Switch 1 thread's audit, 11-07): the replay's NVN state per queue, as nvn_mtl.m mtl_queue_activate.
typedef struct vq_state { uint64_t serial; typeof(S) s; p_tf_bind tf[4]; uint64_t tf_off[4]; int tf_on, rc_skip, rcg_on, rcg_inv; uint32_t rcg_off; struct vq_state *next; } vq_state;
static vq_state *g_vq, *g_vq_cur;
void mtl_queue_activate(uint64_t serial) {
    if (g_vq_cur && g_vq_cur->serial == serial) return;
    if (g_vq_cur) { g_vq_cur->s = S; memcpy(g_vq_cur->tf, g_tf, sizeof g_tf); memcpy(g_vq_cur->tf_off, g_tf_off, sizeof g_tf_off); g_vq_cur->tf_on = g_tf_on; g_vq_cur->rc_skip = g_rc_skip; g_vq_cur->rcg_on = g_rcg_on; g_vq_cur->rcg_inv = g_rcg_inv; g_vq_cur->rcg_off = g_rcg_off; }
    vq_state *q = g_vq; while (q && q->serial != serial) q = q->next;
    if (q) { S = q->s; memcpy(g_tf, q->tf, sizeof g_tf); memcpy(g_tf_off, q->tf_off, sizeof g_tf_off); g_tf_on = q->tf_on; g_rc_skip = q->rc_skip; g_rcg_on = q->rcg_on; g_rcg_inv = q->rcg_inv; g_rcg_off = q->rcg_off; }
    else {
        q = calloc(1, sizeof *q); if (!q) { VKRED_ONCE(110, "queue state allocation failed: the queues share one state"); return; }
        q->serial = serial; q->next = g_vq;
        if (g_vq) { state_reset(); memset(g_tf, 0, sizeof g_tf); memset(g_tf_off, 0, sizeof g_tf_off); g_tf_on = 0; g_rc_skip = 0; g_rcg_on = g_rcg_inv = 0; g_rcg_off = 0; }   // (the first queue keeps the state as it is)
        g_vq = q;
        { static int n; if (++n == 2) VKLOG("r72: a second NVN queue submits: each queue keeps its own bindings and state"); }
    }
    S.pass_open = 0; S.bound_pipe = VK_NULL_HANDLE; g_rcg_cb = VK_NULL_HANDLE;
    g_vq_cur = q;
}
void mtl_queue_forget(uint64_t serial) {
    vq_state **pp = &g_vq; while (*pp && (*pp)->serial != serial) pp = &(*pp)->next;
    if (!*pp) return;
    vq_state *q = *pp; *pp = q->next;
    if (g_vq_cur == q) { g_vq_cur = NULL; state_reset(); memset(g_tf, 0, sizeof g_tf); memset(g_tf_off, 0, sizeof g_tf_off); g_tf_on = 0; g_rc_skip = 0; g_rcg_on = g_rcg_inv = 0; g_rcg_off = 0; g_rcg_cb = VK_NULL_HANDLE; }
    free(q);
}
void mtl_prog_forget(const prog_t *p) {
    if (S.prog == p) S.prog = NULL;
    for (vq_state *q = g_vq; q; q = q->next) if (q->s.prog == p) q->s.prog = NULL;
}
static void prewarm_start(void);
static uint64_t g_set_epoch = 1;   // the submission the descriptor set cache belongs to (stage_set)
static int32_t g_pass_bb[4];   // bounding box of the scissors the open pass's draws used (x0 y0 x1 y1)
static int g_cb_draws;   // draws in the command buffer being recorded (vk_cmd_split after DM_VK_CB_DRAWS draws, 0 = never)
// s61 (DM_VK_S61_MAXCUT, live): the cap on ordinary cuts (was 15); counters of begin_pass's cuts, logged every 2 s from vk_exec_reset (s61_log)
static int g_s61_maxcut = 15; static uint64_t g_s61_subs, g_s61_cuts, g_s61_cutdraws, g_s61_refused, g_s61_cap, g_s61_t0;
// s64a (apply_s64a.py): pass ends by op, OP_BARRIER flags, draws per pass, attachment sampling in the pass after a barrier-ended one (logged in s61_log)
static uint64_t g_s64_end[64], g_s64_passes, g_s64_bar, g_s64_bar_open, g_s64_bit[32], g_s64_dpp[7], g_s64_ab_n, g_s64_ab_fb; static int g_s64_afterbar, g_s64_fb;
extern const char *const g_op_names[64];
// s64 (apply_s64.py): an OP_BARRIER with a pass open waits (pending) for the next draw, which keeps the pass unless it reads one of its attachments
static int g_s65_on, g_s65_rdpass; static uint64_t g_s65_rdp, g_s65_rddraws, g_s65_rdsplit, g_s65_cut;   // s65 (apply_s65.py): rd-only passes, passes ended by an rd toggle, areas cut
static int g_s64_on, g_s64_pend, g_s64_pwrite; static uint64_t g_s64_npend, g_s64_kept, g_s64_fbend, g_s64_opend;
static int s64_draw_feedback(int prim, int sampled_only);   // gfx_vk_eden.inc
extern uint64_t g_s61_sent, g_s61_sub_ns;   // gfx_vk_core.c vk_cmd_split: parts submitted early, time in their vkQueueSubmit
static int g_psplit, g_psplit_depth, g_psplit_now, g_ord_parts, g_setsplit;   // DM_VK_PASS_SPLIT / _DEPTH (prepare_draw); g_psplit_now: the pass being begun goes on with the one just ended (begin_pass cuts before it);
                                                                    // g_ord_parts: ordinary DM_VK_CB_DRAWS cuts in this submission, kept to the old 15 (MAIN_CBS was 16): the extra parts are for pass splits
static int g_var_now;   // the bisection's change for the draw being recorded (see g_bis_var)
static int g_tracing;   // the draw being recorded is the one the bisection found (its descriptors are logged)
// replay counters, printed by gfx_vk_present.c every 600 presents when DM_VK_PERF_LOG=1 (draws done and skipped by reason, passes, clears folded into load ops, dispatches)
struct { uint64_t draws, skip_prog, skip_rt, skip_pipe, passes, folded, dispatches, pipes_built, rt_kept, ns_exec, ns_desc, ns_pipe, max_pass_draws; } g_vkst; static uint64_t g_pass_draws;   // ns_*: time in the replay, its descriptor sets, its pipeline keys and lookups
// r80 (diagnostic): pipelines made where a draw or dispatch waits for them (the replay thread), for the long-frame line (hle_nvn.c reads mtl_create_stats /
// mtl_create_ns; they were 0 stubs in gfx_vk_win_glue.c); one taking 100 ms or more is logged with its shaders. Also: the prewarm's end, and the viewports drawn into
// each target size (to see a dynamic resolution that draws part of a fixed target)
static uint64_t g_r80_pso, g_r80_pso_ns, g_r80_pw_have, g_r80_pw_fail, g_r80_pw_t0; static int g_r80_pw_live;
void mtl_create_stats(uint64_t *l, uint64_t *p) { *l = 0; *p = __atomic_load_n(&g_r80_pso, __ATOMIC_RELAXED); }
void mtl_create_ns(uint64_t *l, uint64_t *p) { *l = 0; *p = __atomic_load_n(&g_r80_pso_ns, __ATOMIC_RELAXED); }
struct pkey; struct vkshader; static void r80_made(uint64_t t0, const struct pkey *k, const struct vkshader *cs);
static struct { int pw, ph, vw, vh; uint64_t n; } g_r80_vp[16]; static int g_r80_nvp; static uint64_t g_r80_vp_lost;   // replay thread
static inline void r80_vp(int pw, int ph, float w, float h) {
    if (pw < 960) return; int vw = (int)(w + 0.5f), vh = (int)(h + 0.5f);
    for (int i = 0; i < g_r80_nvp; i++) if (g_r80_vp[i].pw == pw && g_r80_vp[i].ph == ph && g_r80_vp[i].vw == vw && g_r80_vp[i].vh == vh) { g_r80_vp[i].n++; return; }
    if (g_r80_nvp < 16) g_r80_vp[g_r80_nvp++] = (typeof(g_r80_vp[0])){pw, ph, vw, vh, 1}; else g_r80_vp_lost++;
}
// r131 (diagnostic): what a frame's draws are and how much state is set between them, counted (no per-draw log lines: DM_VK_TRACE_FRAME on a 3,400 draw submission
// froze the game for 20 s). Two live switches split the GPU's time per draw: DM_VK_X_SC1=1 gives every draw a one pixel scissor (what is left is state loading and
// vertex work), DM_VK_X_DUP=N (1..8) issues each plain draw N more times with no state set in between (what is added is the draw alone). Draws with a geometry or
// tessellation shader, rasterizer discard, transform feedback or a storage binding in the vertex or fragment stage are not issued again (they write memory), and
// indirect draws and quads are not either. DM_VK_X_CENSUS=1 prints the two lines without a switch
static int g_x_sc1, g_x_dup, g_x_census, g_r131_dupok;
// r135 (diagnostic): what a vertex / index buffer bind costs per draw. DM_VK_X_VB=1 (live): before each plain draw of the r131 DM_VK_X_DUP class, the first bound vertex
// buffer is bound again as it is (Turnip does not filter it: a new vertex buffer draw state group per draw). DM_VK_X_IB=1: the index buffer likewise before each such indexed
// draw (Turnip keeps its address for the draw packet, which carries it anyway). The picture stays the same
static int g_x_vb, g_x_ib; static struct { uint64_t vb, ib; } g_r135;
static void r135_force(VkCommandBuffer cb, int indexed);
// r142 (diagnostic): DM_VK_X_MERGE=<vertex shader key hex> (live). A plain indexed draw of that vertex shader (the r131 DM_VK_X_DUP class, one instance) that follows the
// previous one directly (same command buffer and pass) with the same pipeline, descriptor sets, vertex buffers, index buffer and draw parameters, only other dynamic offsets,
// is not drawn: the instance count of the first draw of the run (an indirect draw with its arguments in scratch memory) goes up by one. Every instance reads the first draw's
// offsets, so the picture is wrong on purpose: this measures what one draw per run would save
static uint64_t g_x_merge;
static struct { uint64_t runs, single, merged, brk_seq, brk_state, brk_mesh, notok; } g_r142;
// r151 (diagnostic): DM_VK_X_IRUN=<vertex shader key hex> (live). The r133 windows for that vertex shader and its fragment shader, with the in-window offsets of each draw
// given per instance (vertex binding 17, locations 28-31, uvec4; the vertex shader passes the fragment words on, flat, at locations 28-29) in place of the push constants.
// A plain indexed draw that follows the previous one directly with the same state (pipeline, sets and their window bases, buffers, dynamic state) and mesh becomes one more
// instance of that run's indirect draw, its offsets the next entry of the run's instance stream. The picture stays the same
static uint64_t g_x_irun; static int g_irun_on;
// r152 (diagnostic): DM_VK_X_IRUN=<key>[,<key>...] (up to 16) or =auto (live). auto: a vertex shader is taken once, in one frame, DM_VK_X_IRUN_MIN (default 32) of
// its draws would have continued a run (r151_draw's test with the dynamic offsets left out, r152_note); it stays taken. Counters per vertex shader in the r152 lines
static uint64_t g_irun_keys[16]; static int g_nirun, g_irun_auto, g_irun_min = 32, g_r152_cand;
typedef struct { uint64_t key, frame; uint32_t cnt; int qual; uint64_t draws, runs, brk_win, brk_state, p[4]; } r152_e;
static r152_e g_r152[256];
static r152_e *r152_get(uint64_t key, int add) { uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 56);
    for (int i = 0; i < 256; i++, h = (h + 1) & 255) { if (g_r152[h].key == key) return &g_r152[h]; if (!g_r152[h].key) { if (!add) return NULL; g_r152[h].key = key; return &g_r152[h]; } }
    return NULL; }
static int irun_want(uint64_t key) { for (int i = 0; i < g_nirun; i++) if (g_irun_keys[i] == key) return 1; if (!g_irun_auto) return 0; r152_e *e = r152_get(key, 0); return e && e->qual; }
static int g_r153_cap, g_r153_n; static struct { const void *c, *z; uint64_t vs, fs; } g_r153_seen[512];
static void r152_read(void) { const char *e = getenv("DM_VK_X_IRUN"); g_nirun = 0; g_irun_auto = 0;
    { const char *q = getenv("DM_VK_LOG_UPLOADS"); g_r153_cap = q && atoi(q) ? (atoi(q) > 1 ? atoi(q) : 60) : 0; }   // r153
    if (e && !strncmp(e, "auto", 4)) g_irun_auto = 1;
    else for (const char *q = e; q && *q && g_nirun < 16;) { char *x; uint64_t v = strtoull(q, &x, 16); if (x == q) break; if (v) g_irun_keys[g_nirun++] = v; if (*x != ',') break; q = x + 1; }
    g_x_irun = (uint64_t)(g_irun_auto || g_nirun); e = getenv("DM_VK_X_IRUN_MIN"); g_irun_min = e && atoi(e) > 0 ? atoi(e) : 32; }
static struct { uint64_t runs, draws, inst, brk_seq, brk_state, brk_mesh, brk_full, notok, novar; } g_r151;
#define IRUN_CAP 128
// r143 (diagnostic): DM_VK_X_VSTAB=1 (live): draws per frame by vertex + fragment shader pair, the 24 most drawn every 600 presents, with how many of them have a
// geometry shader or a storage binding: which groups to leave out with DM_VK_X_SKIPVS to measure their GPU time
static int g_x_vstab;
typedef struct { uint64_t vs, fs, n, gs, st; } r143_e;
enum { R143N = 2048 };
static r143_e g_r143[R143N]; static uint64_t g_r143_full;
static void r143_note(int st) {
    uint64_t vs = S.sh[0] ? S.sh[0]->key : 0, fs = S.sh[1] ? S.sh[1]->key : 0; uint32_t h = (uint32_t)((vs ^ (fs * 0x9e3779b97f4a7c15ull)) >> 20) & (R143N - 1);
    for (int i = 0; i < R143N; i++, h = (h + 1) & (R143N - 1)) { r143_e *e = &g_r143[h];
        if (!e->n) { e->vs = vs; e->fs = fs; }
        else if (e->vs != vs || e->fs != fs) continue;
        e->n++; e->gs += !!S.sh[2]; e->st += (uint64_t)!!st; return; }
    g_r143_full++;
}
static void r143_report(void) {
    uint64_t tot = 0; int used = 0; for (int i = 0; i < R143N; i++) if (g_r143[i].n) { tot += g_r143[i].n; used++; }
    VKLOG("r143: draws per frame (last 600 presents) by vertex + fragment shader: %.0f draws in %d pairs%s; the most drawn:", (double)tot / 600, used, g_r143_full ? " (table full: some not counted)" : "");
    static char done[R143N]; memset(done, 0, sizeof done);
    for (int k = 0; k < 24; k++) { int b = -1; for (int i = 0; i < R143N; i++) if (g_r143[i].n && !done[i] && (b < 0 || g_r143[i].n > g_r143[b].n)) b = i;
        if (b < 0) break; done[b] = 1; r143_e *e = &g_r143[b];
        VKLOG("r143:  vs %016llx fs %016llx draws %.1f (geometry shader %.1f, storage binding %.1f)", (unsigned long long)e->vs, (unsigned long long)e->fs, (double)e->n / 600, (double)e->gs / 600, (double)e->st / 600); }
    memset(g_r143, 0, sizeof g_r143); g_r143_full = 0;
}
static struct { uint64_t idx, dir, ind, quad, gs, tes, rd, inst, stor, isum, ib[5], pipe, dset, dsets, dset_ofs, vb, ibind, vp, sc, dup, dupx; } g_r131;
static inline int r131_draw(int indexed, uint32_t count, uint32_t inst, int xf) {   // counts a plain draw; how many more times it is issued
    if (indexed) g_r131.idx++; else g_r131.dir++; g_r131.inst += inst > 1; g_r131.isum += count; g_r131.ib[count <= 32 ? 0 : count <= 128 ? 1 : count <= 512 ? 2 : count <= 2048 ? 3 : 4]++;
    if (!g_x_dup) return 0; if (!g_r131_dupok || xf) { g_r131.dupx++; return 0; } g_r131.dup += (uint64_t)g_x_dup; return g_x_dup;
}
// r132 (diagnostic): what another per-draw channel costs on the GPU, beside the dynamic uniform buffer offsets. DM_VK_X_PUSH=1 (live): pipelines whose fragment shader
// has a colour 0 (and no alpha test) get a variant that adds the first fragment push constant word, read as a float, to colour 0's alpha (gfx_vk_shader.c spv_push_read);
// every such draw sets that word (0, so the picture stays the same). DM_VK_X_INST=1 (live): plain draws with one instance and no base instance, whose vertex bindings are
// all per vertex and whose vertex shader reads no instance index, get a different first instance each (the driver segment's base instance stays 0)
static int g_x_push, g_x_inst, g_r132_instok;
static struct { uint64_t push, pushx, inst, instx; } g_r132;
static int r132_vs_inst(const vkshader_t *s) {   // 1 when the vertex shader reads gl_InstanceIndex, gl_BaseInstance or InstanceId (or its code is not known)
    static struct { const vkshader_t *s; int r; } t[1024];
    uint32_t h = (uint32_t)(((uintptr_t)s >> 4) * 2654435761u) & 1023;
    for (int i = 0; i < 1024; i++, h = (h + 1) & 1023) { if (t[h].s == s) return t[h].r; if (!t[h].s) break; }
    int r = 1;
    if (s->spv && s->nspv > 5) { r = 0; for (uint32_t i = 5; i < s->nspv;) { uint32_t n = s->spv[i] >> 16, op = s->spv[i] & 0xffff; if (!n || i + n > s->nspv) { r = 1; break; }
        if (op == 71 && n >= 4 && s->spv[i + 2] == 11 && (s->spv[i + 3] == 43 || s->spv[i + 3] == 6 || s->spv[i + 3] == 4425)) { r = 1; break; }
        if (op == 54) break;
        i += n; } }
    if (!t[h].s) { t[h].s = s; t[h].r = r; }
    return r;
}
static inline uint32_t r132_binst(uint32_t bi, uint32_t inst) {   // the first instance a plain draw is issued with
    if (!g_x_inst) return bi; if (!g_r132_instok || inst != 1 || bi) { g_r132.instx++; return bi; } g_r132.inst++; return 1u + (uint32_t)(g_r132.inst & 0xfff);
}
// r133 (diagnostic): one shader's constant buffers read at a pushed offset instead of a new dynamic offset per draw. DM_VK_X_POFS=<vertex shader key, hex> (live; 0 off):
// pipelines with that vertex shader take variants of it and of their fragment shader (gfx_vk_shader.c spv_pofs) that add a push constant word to the vec4 index of every
// read of their game constant buffers (dynamic, the first 8 by binding). Such a buffer is bound with a 64 KB range from a window base, given as its dynamic offset, that
// moves only when a draw's block leaves the window; the draw pushes its offset in the window (in vec4s): vertex words 4-11, fragment words 12-19. The picture stays the same
VkDeviceSize vk_buf_size(VkBuffer b); VkPipelineLayout vk_pipeline_layout_pofs(VkDescriptorSetLayout sets[5], int nsets);
static uint64_t g_x_pofs; static int g_pofs_st[2]; static uint32_t g_pofs_words[20];
// r134 (diagnostic controls for r133): DM_VK_X_POFS_MODE=1: every converted draw reads the block of the first converted draw since its window was placed (the window
// moves only when the buffer or the set epoch changes; the picture of those objects is wrong, reads stay in the bound range). DM_VK_X_POFS_VS / DM_VK_X_POFS_FS=<hex
// mask of slots, the dynamic buffers in binding order>: only those slots are converted (0: all, as r133); the shader variant and pipeline differ per mask
static int g_pofs_mode; static uint32_t g_pofs_m[2];
#define POFS_TAG(st) (g_pofs_st[st] ? 1 + (int)g_pofs_m[st] * 2 : 0)
typedef struct { VkBuffer buf; uint64_t N, R, S; int conv; } pofs_slot_t;
static pofs_slot_t g_pofs_slot[2][8]; static struct { VkBuffer buf; uint64_t base, epoch, o0; } g_pofs_win[2][8];
static struct { uint64_t draws, vs, fs, conv, moves; } g_r133;
static int r133_ok(vkshader_t *s, uint32_t m, int irun) {   // the shader's variant could be made (cached per shader and slot mask, r134, and r151 instance-stream form)
    static struct { const vkshader_t *s; uint32_t m; int r; } t[256]; uint32_t mk = m | (irun ? 0x100u : 0);
    uint32_t h = (uint32_t)((((uintptr_t)s >> 4) ^ mk) * 2654435761u) & 255;
    for (int i = 0; i < 256; i++, h = (h + 1) & 255) { if (t[h].s == s && t[h].m == mk) return t[h].r; if (!t[h].s) break; }
    int r = vk_shader_module(s, 0, 0, 0, 8 | (irun ? 16 : 0) | (int)(m << 8), 0, 0) != s->mod;
    if (!t[h].s) { t[h].s = s; t[h].m = mk; t[h].r = r; }
    VKLOG("r133: shader %016llx stage %d slots %#x: %s variant %s", (unsigned long long)s->key, s->stage, m, irun ? "r151 instance-stream" : "pushed-offset", r ? "made" : "NOT made (left as it is)");
    return r;
}
static void vk_r131_log(void) {   // every 600 presents, from vk_r80_log
    static typeof(g_r131) p; static uint64_t pd; typeof(g_r131) c = g_r131; uint64_t d = g_vkst.draws;
    static typeof(g_r132) q; typeof(g_r132) e = g_r132;   // r132
    static typeof(g_r133) q3; typeof(g_r133) e3 = g_r133;   // r133
    if (g_x_census || g_x_pofs)
        VKLOG("r133: per frame (last 600 presents): DM_VK_X_POFS=%016llx: draws converted %.0f (vertex stage %.0f, fragment stage %.0f), buffers read at a pushed offset %.0f, window moves %.0f; r134 mode %d slots %#x / %#x",
              (unsigned long long)g_x_pofs, (double)(e3.draws - q3.draws) / 600, (double)(e3.vs - q3.vs) / 600, (double)(e3.fs - q3.fs) / 600, (double)(e3.conv - q3.conv) / 600, (double)(e3.moves - q3.moves) / 600, g_pofs_mode, g_pofs_m[0], g_pofs_m[1]);
    q3 = e3;
    if (g_x_census || g_x_push || g_x_inst)
        VKLOG("r132: per frame (last 600 presents): DM_VK_X_PUSH=%d: draws that set the push constant %.0f, draws that do not %.0f; DM_VK_X_INST=%d: plain draws given a first instance %.0f, plain draws not %.0f",
              g_x_push, (double)(e.push - q.push) / 600, (double)(e.pushx - q.pushx) / 600, g_x_inst, (double)(e.inst - q.inst) / 600, (double)(e.instx - q.instx) / 600);
    q = e;
    if (g_x_census || g_x_sc1 || g_x_dup) {
#define R131(f) ((double)(c.f - p.f) / 600)
        VKLOG("r131: draws per frame (last 600 presents): %.0f; plain indexed %.0f, plain not indexed %.0f, indirect %.0f, quads %.0f; with a geometry shader %.0f, tessellated %.0f, rasterizer discard %.0f, instanced %.0f, with a storage binding %.0f; indices per plain draw %.0f; plain draws by index count: up to 32 %.0f, up to 128 %.0f, up to 512 %.0f, up to 2048 %.0f, more %.0f",
              (double)(d - pd) / 600, R131(idx), R131(dir), R131(ind), R131(quad), R131(gs), R131(tes), R131(rd), R131(inst), R131(stor),
              c.idx + c.dir > p.idx + p.dir ? (double)(c.isum - p.isum) / (double)(c.idx + c.dir - p.idx - p.dir) : 0.0, R131(ib[0]), R131(ib[1]), R131(ib[2]), R131(ib[3]), R131(ib[4]));
        VKLOG("r131: state calls per frame (last 600 presents): pipeline binds %.0f, descriptor binds %.0f (%.0f sets; %.0f of the binds with the same sets, only offsets differ), vertex buffer binds %.0f, index buffer binds %.0f, viewports %.0f, scissors %.0f; DM_VK_X_SC1=%d DM_VK_X_DUP=%d: draws issued again %.0f, plain draws not issued again %.0f",
              R131(pipe), R131(dset), R131(dsets), R131(dset_ofs), R131(vb), R131(ibind), R131(vp), R131(sc), g_x_sc1, g_x_dup, R131(dup), R131(dupx));
#undef R131
    }
    { static typeof(g_r135) q5; typeof(g_r135) e5 = g_r135;   // r135
      if (g_x_census || g_x_vb || g_x_ib) VKLOG("r135: per frame (last 600 presents): DM_VK_X_VB=%d vertex buffer binds repeated %.0f; DM_VK_X_IB=%d index buffer binds repeated %.0f",
                                                g_x_vb, (double)(e5.vb - q5.vb) / 600, g_x_ib, (double)(e5.ib - q5.ib) / 600);
      q5 = e5; }
    { static typeof(g_r142) q6; typeof(g_r142) e6 = g_r142;   // r142
      if (g_x_merge) VKLOG("r142: per frame (last 600 presents): DM_VK_X_MERGE=%016llx runs %.0f (of one draw %.0f), draws merged into them %.0f; runs ended by another draw, pass or command buffer %.0f, other state %.0f, other mesh or draw parameters %.0f; draws of that shader outside the class %.0f",
                           (unsigned long long)g_x_merge, (double)(e6.runs - q6.runs) / 600, (double)(e6.single - q6.single) / 600, (double)(e6.merged - q6.merged) / 600,
                           (double)(e6.brk_seq - q6.brk_seq) / 600, (double)(e6.brk_state - q6.brk_state) / 600, (double)(e6.brk_mesh - q6.brk_mesh) / 600, (double)(e6.notok - q6.notok) / 600);
      q6 = e6; }
    { static typeof(g_r151) q7; typeof(g_r151) e7 = g_r151;   // r151
      if (g_x_irun) VKLOG("r151: per frame (last 600 presents): DM_VK_X_IRUN %d vertex shaders listed, auto %d: runs %.0f, draws in them %.0f (draws with the game's own instances %.0f); runs ended by another draw, pass or command buffer %.0f, other state %.0f, other mesh or draw parameters %.0f, full %.0f; draws of that shader not taken %.0f (no shader variant %.0f)",
                          g_nirun, g_irun_auto, (double)(e7.runs - q7.runs) / 600, (double)(e7.draws - q7.draws) / 600, (double)(e7.inst - q7.inst) / 600, (double)(e7.brk_seq - q7.brk_seq) / 600,
                          (double)(e7.brk_state - q7.brk_state) / 600, (double)(e7.brk_mesh - q7.brk_mesh) / 600, (double)(e7.brk_full - q7.brk_full) / 600, (double)(e7.notok - q7.notok) / 600, (double)(e7.novar - q7.novar) / 600);
      if (g_x_irun) for (int i = 0; i < 256; i++) { r152_e *x = &g_r152[i]; if (!x->key || x->draws == x->p[0]) continue;   // r152
          VKLOG("r152: per frame (last 600 presents): vertex shader %016llx%s: draws %.0f, runs %.0f; runs ended by a window move %.0f, by other state %.0f", (unsigned long long)x->key, x->qual ? " (auto)" : "",
                (double)(x->draws - x->p[0]) / 600, (double)(x->runs - x->p[1]) / 600, (double)(x->brk_win - x->p[2]) / 600, (double)(x->brk_state - x->p[3]) / 600);
          x->p[0] = x->draws; x->p[1] = x->runs; x->p[2] = x->brk_win; x->p[3] = x->brk_state; }
      q7 = e7; }
    if (g_x_vstab) r143_report(); else if (g_r143_full || g_r143[0].n) { memset(g_r143, 0, sizeof g_r143); g_r143_full = 0; }   // r143
    p = c; pd = d;
}
void vk_r80_log(void) {   // every 600 presents (gfx_vk_present.c): the most used viewports in targets 960 wide or more, then the table starts again
    vk_r131_log();   // r131
    if (!g_r80_nvp) return; char b[900]; int o = 0;
    for (int k = 0; k < 6 && k < g_r80_nvp; k++) { int m = k; for (int i = k + 1; i < g_r80_nvp; i++) if (g_r80_vp[i].n > g_r80_vp[m].n) m = i;
        typeof(g_r80_vp[0]) t = g_r80_vp[k]; g_r80_vp[k] = g_r80_vp[m]; g_r80_vp[m] = t;
        o += snprintf(b + o, sizeof b - (size_t)o, "%s%dx%d in %dx%d: %llu", k ? ", " : "", g_r80_vp[k].vw, g_r80_vp[k].vh, g_r80_vp[k].pw, g_r80_vp[k].ph, (unsigned long long)g_r80_vp[k].n); }
    VKLOG("r80: viewports (last 600 presents, draws per viewport in its target)%s %s%s", "", b, g_r80_vp_lost ? " (more sizes not counted)" : "");
    g_r80_nvp = 0; g_r80_vp_lost = 0;
}
// The per-draw timers (about 10 a draw, ~3,000 draws a frame): the arm64 counter register read directly, a few ns against clock_gettime's ~20-40, in ns
static inline uint64_t tick(void) {
#if defined(__aarch64__)
    static uint64_t q; if (!q) { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); q = (1000000000ull << 32) / f; }
    uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); return (uint64_t)(((unsigned __int128)c * q) >> 32);
#else
    return now_ns();
#endif
}
static int draw_timers_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("SNAPRYU_DRAW_TIMERS");
        if (!e || !*e) e = getenv("DM_VK_DRAW_TIMERS");
        v = e && *e ? dm_env_bool(getenv("SNAPRYU_DRAW_TIMERS") ? "SNAPRYU_DRAW_TIMERS" : "DM_VK_DRAW_TIMERS", 0) : dm_perf_log_on();
    }
    return v;
}
static int sw2_perf_on(void) { return nvnh_opt(NVNH_OPT_SW2_PERF) != 0; }
int g_rdiag = -1; uint64_t g_rd_ns[64], g_rd_n[64]; static _Thread_local uint64_t g_rd_t0;
int rd_on(void) { if (g_rdiag < 0) g_rdiag = dm_env_bool("DM_VK_REPLAYDIAG", 0); return g_rdiag > 0; }
void vk_rd_start(void) { g_rd_t0 = tick(); }
void vk_rd_mark(int k) { uint64_t t = tick(); if ((unsigned)k < 64) { g_rd_ns[k] += t - g_rd_t0; g_rd_n[k]++; } g_rd_t0 = t; }
static inline void rd_start(void) { g_rd_t0 = tick(); }
static inline void rd_mark(int k) { uint64_t t = tick(); if ((unsigned)k < 64) { g_rd_ns[k] += t - g_rd_t0; g_rd_n[k]++; } g_rd_t0 = t; }
// Measurement switches, read again at every submission so DM_CTL "env" lines change them while the game runs (never for normal play: they draw wrong):
// DM_VK_X_NOBAR=1 no barrier before a pass, DM_VK_X_DEPTH=1 depth neither loaded nor stored, DM_VK_X_COLOR=1 colour not loaded unless cleared
int g_vk_turnip; static int g_x_passbc = -1;   // r129: the device is Turnip (gfx_vk_core.c); DM_VK_PASS_BC_RESET (x_read): -1 unset, 1 the bind cache emptied at every pass, 0 never
static int g_x_nobar, g_x_depth, g_x_color, g_x_cbdraws, g_x_tracepass = -1, g_sub_pass;   // DM_VK_TRACE_PASS=n: log every draw of the submission's pass n (once)
static struct { uint64_t key; int pass; unsigned hits; } g_skip[8]; static int g_nskip;
// r81 DM_VK_OPLOG=WxH (live, diagnostic): for the next 8 SET_RT whose first target (colour 0, else depth) has that size, the record ops replayed until the next SET_RT are counted
// and logged ("oplog:"), with the draws a false render condition dropped: to see what a game does in a pass that has no draws (Bayonetta 3's 800x448 effect target)
static char g_oplog_sz[32]; static int g_oplog_n, g_oplog_seg; static unsigned g_oplog_cnt[OP_COUNT_], g_oplog_rcskip;
static int g_x_listpasses;
uint64_t vk_replay_ns(void) { return g_vkst.ns_exec; }   // the replay time so far (gfx_vk_present.c: a frame's cost for the adaptive rate)
// s45 (TotK run 61, 11-13: a frame's replay 13.5 ms on the game's thread, ~4,900 indexed draws at 1.95 us): replay fast paths in Eden mode, DM_VK_S45=<bits>
// (live, default 15): 1 the pipeline key kept while no op that can change its inputs ran (g_s45_kgen), 2 Eden's dynamic state not recorded again, 4 the depth
// bounds likewise, 8 driver segments reused while their inputs' generations hold (gfx_vk_eden.inc). DM_VK_S45_VERIFY=1 (live): computed as before and compared.
// The record ops that cannot change an input of the pipeline key (eden_fill_state reads S's states, formats, shaders); every other op counts in g_s45_kgen
#define S45_B(o) (1ull << (o))
#define S45_KSAFE (S45_B(OP_END) | S45_B(OP_JUMP) | S45_B(OP_BEGIN) | S45_B(OP_CALL) | S45_B(OP_SIGNAL_EVENT) | S45_B(OP_REPORT_COUNTER) | S45_B(OP_RESET_COUNTER) | \
    S45_B(OP_FENCE_SYNC) | S45_B(OP_UPDATE_UB) | S45_B(OP_VIEWPORTS) | S45_B(OP_SCISSOR) | S45_B(OP_SCISSORS) | S45_B(OP_DEPTH_RANGE) | S45_B(OP_DEPTH_RANGES) | \
    S45_B(OP_BIND_VBUF) | S45_B(OP_BIND_VBUF1) | S45_B(OP_BIND_UBO) | S45_B(OP_BIND_UBO_SMALL) | S45_B(OP_BIND_SSBO) | S45_B(OP_BIND_TEX) | S45_B(OP_BIND_SAMP) | \
    S45_B(OP_BIND_IMG) | S45_B(OP_BIND_TEX1) | S45_B(OP_STENCIL) | S45_B(OP_POLY_OFFSET) | S45_B(OP_BLEND_COLOR) | S45_B(OP_PUSH_CONST) | S45_B(OP_COPY_STRIDE) | \
    S45_B(OP_TF_BIND) | S45_B(OP_DRAW) | S45_B(OP_DRAW_IDX) | S45_B(OP_MULTI_DRAW))
static int g_s45_on = 15, g_s45_verify, g_s45_logged; static uint64_t g_s45_kgen, g_s45_list;
static uint64_t g_s45_nk[2], g_s45_ns[2], g_s45_nd[2], g_s45_bad[3];   // kept / made: key, Eden state, driver segments; mismatches (verify)
// flicker experiments (DM_CTL env lines, read every submission): DM_VK_X_NOSETC no descriptor set reuse, DM_VK_X_NODRVC no driver segment reuse, DM_VK_X_LANDCUT deferred
// uniform updates land at each cut, DM_VK_X_NOKEEP no pass kept for the same targets, DM_VK_X_NOSHC no shadow reuse
static int g_fdz = 1;  // DM_VK_FDZ (live): fragment-depth variants for draws on depth written by fragment shaders (pipeline key fdz)
static int g_deq = 0, g_deq_dir;   // r57 DM_VK_DEPTH_EQ=<units> (r61: 0 = off by default; the bias let surfaces behind pass, Bayonetta 3 hair tips flickered with draw order): depth EQUAL without depth writes tested as LEQUAL / GEQUAL with that much bias towards the camera (prepare_draw deq)
static int g_dither64;   // r58 DM_VK_DITHER64=1 (test): 64x64 fragment textures read as zeros (tex_desc_for)
static int g_atest = 1;  // r56 DM_VK_ALPHA=0: no alpha test (the colour state's function and nvnCommandBufferSetAlphaRef ignored, as before)
int vk_spv_alt_has(const vkshader_t *s);   // r146 (gfx_vk_shader.c)
static int g_x_nosetc, g_x_nodrvc, g_x_landcut, g_x_nokeep, g_x_nobc, g_x_cutany, g_lrz_touch, g_xfb_on = 1, g_x_nogs, g_x_nodb, g_spv_alt; int g_x_noshc;   // g_xfb_on: DM_VK_XFB=0 captures no transform feedback (A/B)
static int g_x_nosetmemo, g_x_setverify;   // DM_VK_X_NOSETMEMO=1 (live, A/B): no per-stage set memo; DM_VK_X_SETVERIFY=1 (live): one memo hit in 64 checked (see stage_set)
static int g_cmp_fix; static uint64_t g_cmp_n;   // r46 (cmp_check)
static int g_x_allmask; static uint64_t g_x_texfs, g_x_texfs_mask; static int g_rd_touch = 1, g_x_rdkeep, g_x_nskipvs; static uint64_t g_x_skipvs[8];   // DM_VK_RD_TOUCH, DM_VK_X_RDKEEP, DM_VK_X_SKIPVS (see prepare_draw)
static char g_x_tracesize[40], g_x_traceframe[40]; static int g_x_traceframe_on;
// DM_VK_WATCH=<pool offset, hex>[#n] (live): log the next n (20) uses of images at that offset of their pool (attachment, sampled, copy), with the pass and present
// numbers, to find what fills a texture a pass reads
static long long g_watch_off = -1; static int g_watch_n; extern uint64_t g_tex_frame;
static const void *g_ndsr_im; static int g_ndsr_wn;   // r27: the NDSR output image after a blit into it, its next uses logged (what overwrites it)
// DM_VK_UBO_LOG=<shader key, hex>[#n] (live): log the next n (40) uniform buffers that shader reads (present, stage, register, address, a hash and the first 16 words)
static uint64_t g_ubolog_key; static int g_ubolog_n;
// DM_VK_UBO_LOG_FROM=<byte offset> (live): the words logged start there (512 bytes from it), and words whose memory differs from what the draw reads
// (deferred updates, in-flight copies) are listed after them as +offset mem=value. DM_VK_UBD_WATCH=<address hex>[#n] (live, gfx_vk_core.c): log the next n (200)
// inline uniform updates and GPU writes that cover that address
// DM_VK_HWWATCH=<address hex>[,<address hex>][#n] (live, r49, hwwatch_win.c): log the next n (16) CPU stores to those addresses (hardware watchpoints): pc, lr, value, backtrace
static int g_ubolog_from; extern uint64_t g_ubd_watch;
static void ubo_log(const vkshader_t *s, int st, int reg, uint64_t a, uint64_t n) {
    if (!g_ubolog_key || s->key != g_ubolog_key || g_ubolog_n <= 0) return;
    g_ubolog_n--; uint8_t buf[4096]; if (n > sizeof buf) n = sizeof buf; void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst); vk_ubd_read(a, n, buf);
    uint64_t h = dm_fnv1a64(buf, (size_t)n); float f[16] = {0}; memcpy(f, buf, n < 64 ? n : 64);
    char t[4096]; int k = 0; uint32_t w0 = (uint32_t)g_ubolog_from / 4, nw = (uint32_t)(n < (uint64_t)g_ubolog_from + 512 ? n : (uint64_t)g_ubolog_from + 512) / 4; (void)f;   // 512 bytes from DM_VK_UBO_LOG_FROM, as floats
    if (w0) k += snprintf(t + k, sizeof t - k, "@+%#x ", g_ubolog_from);
    for (uint32_t i = w0; i < nw && k < (int)sizeof t - 24; i++) { float v; memcpy(&v, buf + 4 * i, 4); k += snprintf(t + k, sizeof t - k, "%s%g", i > w0 ? (i % 4 ? " " : " | ") : "", v); }
    { const uint8_t *mem = (const uint8_t *)(uintptr_t)a; int nd = 0;   // memory itself where it differs from what the draw reads
      for (uint32_t i = w0; i < nw && k < (int)sizeof t - 40 && nd < 32; i++) if (memcmp(mem + 4 * i, buf + 4 * i, 4)) { float v; memcpy(&v, mem + 4 * i, 4); k += snprintf(t + k, sizeof t - k, "%s+%#x mem=%g", nd++ ? " " : " || ", 4 * i, v); } }
    if (st == 0 && reg == 0 && S.vbuf[0].address) {   // the vertex stream 0 the draw reads, hashed the same way (CPU view at replay)
        uint64_t vn = S.vbuf[0].size > sizeof buf ? sizeof buf : S.vbuf[0].size; memcpy(buf, (const void *)(uintptr_t)S.vbuf[0].address, vn);
        uint64_t vh = dm_fnv1a64(buf, (size_t)vn);
        float v[6] = {0}; memcpy(v, buf, vn < 24 ? vn : 24);
        if (S.rt_has_dep) VKLOG("ubo: present %llu pass %d depth target pool %#llx+%#llx serial %llu; depth test %d func %d", (unsigned long long)g_tex_frame, g_sub_pass - 1,
                                (unsigned long long)(uintptr_t)S.rt_dep.pool, (unsigned long long)S.rt_dep.off, (unsigned long long)S.rt_dep.serial, S.ds.dt, S.ds.df);
        VKLOG("ubo: present %llu vertex stream 0 %#llx +%llu hash %016llx: %g %g %g %g %g %g", (unsigned long long)g_tex_frame, (unsigned long long)S.vbuf[0].address, (unsigned long long)S.vbuf[0].size,
              (unsigned long long)vh, v[0], v[1], v[2], v[3], v[4], v[5]);
        void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst); vk_ubd_read(a, n, buf); }
    VKLOG("ubo: present %llu pass %d stage %d c%d %#llx +%llu hash %016llx: %s", (unsigned long long)g_tex_frame, g_sub_pass - 1, st, reg, (unsigned long long)a, (unsigned long long)n, (unsigned long long)h, t);
}
// DM_VK_TEXDUMP=<pool hex>+<offset hex> (read when a pass dump starts; the trace prints both): during the dump, the first sampled image there is blitted (level 0, up to 6 layers)
// into RGBA16F images and dumped with the passes, so a compressed texture (BC6H cube maps...) can be looked at decoded by the GPU
static long long g_td_off = -1; static unsigned long long g_td_pool; static vkimg_t *g_td_im; static int g_td_done;
void vk_texdump_note(vkimg_t *im) { if (g_td_off >= 0 && !g_td_done && !g_td_im && im && im->off == g_td_off && im->pool == g_td_pool) g_td_im = im; }
void vk_watch(const vkimg_t *im, const char *what) {
    if (im && im == g_ndsr_im && g_ndsr_wn > 0) { g_ndsr_wn--; VKLOG("NDSR watch: present %llu pass %d (%ux%u): %s", (unsigned long long)g_tex_frame, g_sub_pass - 1, S.pass_w, S.pass_h, what); }
    if (g_watch_off < 0 || !im || im->off != g_watch_off || g_watch_n <= 0) return;
    g_watch_n--; VKLOG("watch: present %llu pass %d (%ux%u): %s %ux%u fmt %d pool %#llx+%#llx (image %p, nvn flags %#x, %d overlapping)", (unsigned long long)g_tex_frame, g_sub_pass - 1, S.pass_w, S.pass_h, what, im->w, im->h, im->fmt,
                       (unsigned long long)im->pool, (unsigned long long)im->off, (const void *)im, im->flags, im->novl);
}
static int g_rc_real = 1;   // r52 DM_VK_RC_OCC (conditional rendering, see rc_value)
extern volatile long dm_env_gen;   // r53 compat/posix_win.c
// r136: DM_VK_TRACE_PASS=-2 (list the passes) and DM_VK_TRACE_FRAME end only after a submission of at least DM_VK_TRACE_MIN passes (default 64, live): Hyrule Warriors:
// Age of Imprisonment submits a 2x1 pass on its own before the frame, which used to take the listing; the -2 listing also logs one line per draw (r136_draw)
static int r136_min(void) { const char *e = getenv("DM_VK_TRACE_MIN"); return e && *e ? atoi(e) : 64; }
static void r136_small(int np) { static int n; if (n++ < 8) VKLOG("r136: that submission had %d passes (under DM_VK_TRACE_MIN=%d): the next one is listed or traced too", np, r136_min()); }
// s30a: the DM_CTL file (env DM_CTL) polled by the replay itself: SnapRYU builds no host HID service, so dm/host/hle_hid.c ctl_main never runs there.
// At most every 100 ms, at a submission's start (x_read), its new complete lines are read; "env K=V" is applied with setenv here, on the replay thread
// (nvnh_posix.c bumps dm_env_gen, so x_read reads the switches again at once). Blank lines and # comments are skipped; other commands (keys, shot, dump)
// are logged as not supported. Read from the file's start; DM_CTL_FROM_END=1: from its size at the first poll
#include <stdio.h>
static void ctl_poll(void) {
    static int state; static char path[512]; static long long off; static uint64_t last;   // state: 0 not looked yet, 1 polling, -1 no DM_CTL
    if (state < 0) return;
    if (!state) {
        const char *p = getenv("DM_CTL");
        if (!p || !*p || strlen(p) >= sizeof path) { state = -1; return; }
        strcpy(path, p); state = 1;
        const char *fe = getenv("DM_CTL_FROM_END");
        if (fe && atoi(fe)) { FILE *f0 = fopen(path, "rb"); if (f0) { if (!fseek(f0, 0, SEEK_END)) { long e = ftell(f0); if (e > 0) off = e; } fclose(f0); } }
        VKLOG("s30a: DM_CTL: env lines read from %s at submissions (from byte %lld; other commands are not supported in SnapRYU)", path, off);
    }
    uint64_t t = now_ns(); if (last && t - last < 100000000ull) return; last = t;
    FILE *f = fopen(path, "rb"); if (!f) return;
    char buf[4096]; size_t n = 0;
    if (!fseek(f, (long)off, SEEK_SET)) n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    if (!n) return;
    buf[n] = 0;
    size_t used = 0;
    for (;;) {
        char *s = buf + used, *nl = memchr(s, '\n', n - used);
        if (!nl) break;
        used = (size_t)(nl - buf) + 1; *nl = 0;
        size_t L = strlen(s); while (L && (s[L - 1] == '\r' || s[L - 1] == ' ' || s[L - 1] == '\t')) s[--L] = 0;
        while (*s == ' ' || *s == '\t') s++;
        if (!*s || *s == '#') continue;
        if (!strncmp(s, "env ", 4)) {
            char *k = s + 4; while (*k == ' ') k++;
            char *eq = strchr(k, '=');
            if (!eq || eq == k) { VKLOG("s30a: DM_CTL: env line without K=V: %s", s); continue; }
            *eq = 0; setenv(k, eq + 1, 1);
            VKLOG("s30a: DM_CTL: env %s=%s", k, eq + 1);
        } else { static int said; if (said++ < 8) VKLOG("s30a: DM_CTL: \"%s\" is not supported in SnapRYU (env lines only)", s); }
    }
    if (!used && n == sizeof buf - 1) { VKLOG("s30a: DM_CTL: a line of more than %u bytes skipped", (unsigned)(sizeof buf - 1)); used = n; }
    off += (long long)used;
}
static void x_read(void) { ctl_poll(); int r136_np = g_sub_pass; g_sub_pass = 0;   // r53: the switches are read again only after an environment change (was 37 getenv calls a submission)
    if (g_x_listpasses) { g_x_listpasses = 0; if (r136_np >= r136_min()) setenv("DM_VK_TRACE_PASS", "-1", 1); else r136_small(r136_np); }   // r136: a small submission does not end the listing
    if (g_x_traceframe_on) { g_x_traceframe_on = 0; if (r136_np >= r136_min()) setenv("DM_VK_TRACE_FRAME", "", 1); else r136_small(r136_np); }   // r136   // one submission traced
    { static long seen = -1; long gen = dm_env_gen; if (gen == seen) return; seen = gen; }
    { const char *e45 = getenv("DM_VK_S45"), *v45 = getenv("DM_VK_S45_VERIFY"); int on = e45 && *e45 ? (int)strtol(e45, NULL, 0) : 15, vf = v45 && atoi(v45) != 0;   // s45 (live)
      if (on != g_s45_on || vf != g_s45_verify || !g_s45_logged) { g_s45_logged = 1;
          VKLOG("s45: replay fast paths 0x%x (1 pipeline key, 2 Eden state, 4 depth bounds, 8 driver segments; DM_VK_S45, live)%s", on, vf ? ", each checked against the full path (DM_VK_S45_VERIFY=1)" : ""); }
      g_s45_on = on; g_s45_verify = vf; g_s45_kgen++; }
    int dm_title_default_key(int key);   // s62 (host dm/snapryu/nvnh_rt.c): the title's default when the variable is unset or empty (DM_CTL still overrides it)
    const char *c = getenv("DM_VK_CB_DRAWS"); int tcb = dm_title_default_key(6), tca = dm_title_default_key(5); g_x_cbdraws = c && *c ? atoi(c) : tcb >= 0 ? tcb : 128;
    { static int said; if (!said) { said = 1; VKLOG("s62: title defaults: CUTANY %d, CB_DRAWS %d (-1: none, the build's: 0 / 128; DM_VK_X_CUTANY / DM_VK_CB_DRAWS override them, live)", tca, tcb); } }
    { const char *m = getenv("DM_VK_S61_MAXCUT"); int v = m && *m ? atoi(m) : 15; v = v < 0 ? 0 : v > 30 ? 30 : v;   // s61 (live)
      if (v != g_s61_maxcut) VKLOG("s61: at most %d ordinary cuts per submission (DM_VK_S61_MAXCUT, live; 15 before s61)", v); g_s61_maxcut = v; }
    { const char *pb = getenv("DM_VK_PASS_BC_RESET"); g_x_passbc = pb && *pb ? atoi(pb) != 0 : -1; static int was = -2; int m = g_x_passbc > 0 || (g_x_passbc < 0 && !g_vk_turnip);   // r129
      if (m != was) { was = m; VKLOG("r129: bind cache emptied at every pass: %s (%s; DM_VK_PASS_BC_RESET=1 every pass, 0 never, live)", m ? "yes" : "no", g_x_passbc >= 0 ? "DM_VK_PASS_BC_RESET" : g_vk_turnip ? "Turnip" : "not Turnip"); } }
    const char *fy = getenv("DM_VK_FLIPY"); g_flipy = !(fy && !atoi(fy));   // on unless DM_VK_FLIPY=0
    { const char *ro = getenv("DM_VK_RC_OCC"); g_rc_real = !(ro && !atoi(ro)); }   // r52: on unless DM_VK_RC_OCC=0 (see rc_value)
    const char *tp = getenv("DM_VK_TRACE_PASS"); g_x_tracepass = tp ? atoi(tp) : -1;
    { const char *e = getenv("DM_VK_SKIP_FS"); g_nskip = 0;   // r60 (live): draws whose shaders include one of these keys are not drawn: <key>[@pass][,...]
      for (const char *q = e; q && *q && g_nskip < 8;) { char *n; uint64_t k = strtoull(q, &n, 16); if (n == q) break; int ps = -1; if (*n == '@') ps = (int)strtol(n + 1, &n, 10);
          if (k) { g_skip[g_nskip].key = k; g_skip[g_nskip].pass = ps; g_skip[g_nskip].hits = 0; g_nskip++; } while (*n && *n != ',') n++; q = *n ? n + 1 : n; }
      if (e && *e) VKLOG("DM_VK_SKIP_FS: %d shader keys", g_nskip); }
    { const char *e = getenv("DM_VK_OPLOG"); snprintf(g_oplog_sz, sizeof g_oplog_sz, "%s", e && strcmp(e, "0") ? e : ""); g_oplog_n = g_oplog_sz[0] ? 8 : 0; g_oplog_seg = 0; }   // r81 (live)
    { const char *w = getenv("DM_VK_WATCH"); static char last[40]; if (!w || !*w || !strcmp(w, "0")) g_watch_off = -1;
      else if (strcmp(w, last)) { g_watch_off = strtoll(w, NULL, 16); const char *h = strchr(w, '#'); g_watch_n = h ? atoi(h + 1) : 20; }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    { const char *w = getenv("DM_VK_UBO_LOG"); static char last[40]; if (!w || !*w || !strcmp(w, "0")) g_ubolog_key = 0;
      else if (strcmp(w, last)) { g_ubolog_key = strtoull(w, NULL, 16); const char *h = strchr(w, '#'); g_ubolog_n = h ? atoi(h + 1) : 40; }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    { const char *w = getenv("DM_VK_UBO_LOG_FROM"); long v = w ? strtol(w, NULL, 0) : 0; g_ubolog_from = v > 0 && v < 4096 ? (int)(v & ~3L) : 0; }
    { extern uint64_t g_ubd_watch; extern int g_ubd_wn; const char *w = getenv("DM_VK_UBD_WATCH"); static char last[40]; if (!w || !*w || !strcmp(w, "0")) g_ubd_watch = 0;
      else if (strcmp(w, last)) { g_ubd_watch = strtoull(w, NULL, 16); const char *h = strchr(w, '#'); g_ubd_wn = h ? atoi(h + 1) : 200;
        if (!vk_pool_of(g_ubd_watch, 4)) { VKLOG("[RED] DM_VK_UBD_WATCH %#llx is in no memory pool: off", (unsigned long long)g_ubd_watch); g_ubd_watch = 0; } }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    { const char *w = getenv("DM_VK_HWWATCH"); static char last[64]; void dm_hwwatch_set(uint64_t a0, uint64_t a1, int n);   // r49: hwwatch_win.c
      if (strcmp(w ? w : "", last)) {
          if (!w || !*w || !strcmp(w, "0")) dm_hwwatch_set(0, 0, 0);
          else { char *e; uint64_t a0 = strtoull(w, &e, 16), a1 = *e == ',' ? strtoull(e + 1, &e, 16) : 0; const char *h = strchr(w, '#'); dm_hwwatch_set(a0, a1, h ? atoi(h + 1) : 16); } }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    { const char *tf = getenv("DM_VK_TRACE_FRAME"); snprintf(g_x_traceframe, sizeof g_x_traceframe, "%s", tf && strcmp(tf, "0") ? tf : ""); }
    { const char *tz = getenv("DM_VK_TRACE_SIZE"); snprintf(g_x_tracesize, sizeof g_x_tracesize, "%s", tz ? tz : ""); } const char *e; g_x_nobar = (e = getenv("DM_VK_X_NOBAR")) && atoi(e); g_x_depth = (e = getenv("DM_VK_X_DEPTH")) && atoi(e); g_x_color = (e = getenv("DM_VK_X_COLOR")) && atoi(e);
    g_x_nosetc = (e = getenv("DM_VK_X_NOSETC")) && atoi(e); g_x_nodrvc = (e = getenv("DM_VK_X_NODRVC")) && atoi(e); g_x_landcut = (e = getenv("DM_VK_X_LANDCUT")) && atoi(e);
    g_x_nokeep = (e = getenv("DM_VK_X_NOKEEP")) && atoi(e); g_x_nobc = (e = getenv("DM_VK_X_NOBC")) && atoi(e); g_x_noshc = (e = getenv("DM_VK_X_NOSHC")) && atoi(e); g_x_cutany = (e = getenv("DM_VK_X_CUTANY")) && *e ? atoi(e) != 0 : dm_title_default_key(5) > 0;   /* s62 */
    { int v = (e = getenv("DM_VK_S63")) && *e ? atoi(e) & 3 : (nvnh_opt(NVNH_OPT_BARRIER_MODE) & 3);
      { int s65 = (e = getenv("DM_VK_S65")) && *e && atoi(e) != 0; if (s65 != g_s65_on) VKLOG("s65: rasterizer-discard passes %s (DM_VK_S65=%d, live)", s65 ? "get a 32x32 render area" : "cover the whole target, as before", s65); g_s65_on = s65; }
      { int s64 = (e = getenv("DM_VK_S64")) && *e ? atoi(e) : nvnh_opt(NVNH_OPT_BARRIER_POLICY);
        if (s64 < 0) s64 = 0; if (s64 > 2) s64 = 2;
        if (s64 != g_s64_on) VKLOG("s64: barrier pass policy %d (0 end pass, 1 defer unless attachment read, 2 sampled-only feedback; DM_VK_S64, live)", s64);
        g_s64_on = s64; }
      const int old_s63 = vk_set_barrier_mode(v);
      if (v != old_s63) { if (v) vk_s63_wrap(); VKLOG("s63: full barriers: %s, %s (DM_VK_S63=%d, live)", v & 1 ? "left out with no work since the last" : "all kept", v & 2 ? "write-only source access" : "source access as before", v); } }
    g_x_nogs = (e = getenv("DM_VK_X_NOGS")) && atoi(e); g_x_sc1 = (e = getenv("DM_VK_X_SC1")) && atoi(e); g_x_vb = (e = getenv("DM_VK_X_VB")) && atoi(e); g_x_ib = (e = getenv("DM_VK_X_IB")) && atoi(e);   /* r135 */ { int v = (e = getenv("DM_VK_X_DUP")) ? atoi(e) : 0; g_x_dup = v < 0 ? 0 : v > 8 ? 8 : v; } g_x_census = (e = getenv("DM_VK_X_CENSUS")) && atoi(e); g_x_push = (e = getenv("DM_VK_X_PUSH")) && atoi(e); g_x_inst = (e = getenv("DM_VK_X_INST")) && atoi(e);   /* r132 */ g_x_pofs = (e = getenv("DM_VK_X_POFS")) ? strtoull(e, NULL, 16) : 0; g_pofs_mode = (e = getenv("DM_VK_X_POFS_MODE")) ? atoi(e) : 0; /* r142 */ g_x_merge = (e = getenv("DM_VK_X_MERGE")) ? strtoull(e, NULL, 16) : 0; /* r151, r152 */ r152_read(); /* r143 */ g_x_vstab = (e = getenv("DM_VK_X_VSTAB")) && atoi(e);
    g_pofs_m[0] = (e = getenv("DM_VK_X_POFS_VS")) ? (uint32_t)strtoul(e, NULL, 16) & 0xff : 0; g_pofs_m[1] = (e = getenv("DM_VK_X_POFS_FS")) ? (uint32_t)strtoul(e, NULL, 16) & 0xff : 0;   /* r134 */   /* r133 */   /* r131 */ g_x_nodb = (e = getenv("DM_VK_NODB")) && atoi(e); g_spv_alt = (e = getenv("DM_VK_SPV_ALT")) && atoi(e); g_rd_touch = !((e = getenv("DM_VK_RD_TOUCH")) && !atoi(e));
    g_lrz_touch = !((e = getenv("DM_VK_LRZ_TOUCH")) && !atoi(e)); g_fdz = !((e = getenv("DM_VK_FDZ")) && !atoi(e)); g_atest = !((e = getenv("DM_VK_ALPHA")) && *e == '0'); if ((e = getenv("DM_VK_DEPTH_EQ"))) g_deq = atoi(e); g_dither64 = (e = getenv("DM_VK_DITHER64")) && atoi(e); g_xfb_on = !((e = getenv("DM_VK_XFB")) && !atoi(e));
    { int ps = nvnh_opt(NVNH_OPT_PASS_SPLIT); g_psplit = (e = getenv("DM_VK_PASS_SPLIT")) && *e ? atoi(e) : (ps > 0 ? ps : 0); }
    g_setsplit = (e = getenv("DM_VK_SETSPLIT")) && atoi(e); g_psplit_depth = (e = getenv("DM_VK_PASS_SPLIT_DEPTH")) && atoi(e);
    g_x_allmask = (e = getenv("DM_VK_X_ALLMASK")) && atoi(e);
    { int f = (e = getenv("DM_VK_CMP_FIX")) && atoi(e); if (f != g_cmp_fix) VKLOG("DM_VK_CMP_FIX=%d (mismatches so far %llu)", f, (unsigned long long)g_cmp_n); g_cmp_fix = f; }   // r46
    { const char *q = getenv("DM_VK_X_TEXFS"); char *n = NULL; g_x_texfs = q ? strtoull(q, &n, 16) : 0; g_x_texfs_mask = n && *n == ':' ? strtoull(n + 1, NULL, 16) : ~0ull; }
    g_x_rdkeep = (e = getenv("DM_VK_X_RDKEEP")) && *e ? atoi(e) != 0 : nvnh_opt(NVNH_OPT_RD_KEEP) != 0;
    g_x_nosetmemo = (e = getenv("DM_VK_X_NOSETMEMO")) && atoi(e); g_x_setverify = (e = getenv("DM_VK_X_SETVERIFY")) && atoi(e);
    g_x_nskipvs = 0; for (const char *q = getenv("DM_VK_X_SKIPVS"); q && *q && g_x_nskipvs < 8;) { char *n; uint64_t v = strtoull(q, &n, 16); if (n == q) break; if (v) g_x_skipvs[g_x_nskipvs++] = v; q = *n ? n + 1 : n; }
    (void)rd_on(); }
// ---------------- conditional rendering (profile render_cond) ----------------
#define RC_PEND 256
#if defined(DM_SNAPRYU)
#include "oot_replay.h"
static oot_reports g_oot_reports;
_Static_assert(RC_PEND == 256, "OoT report index capacity");
#endif
static struct { uint64_t addr; int kind; } g_rc_pend[RC_PEND]; static int g_rc_npend;   // reports replayed in this submission: kind 1 = timestamp (counter 0), 2 = another counter (unknown)
// r52: a condition on a samples-passed report (r50's real occlusion queries) is evaluated from its value once the submission that last reported there has completed.
// timestamp: 0 = occlusion/other report, 1 = timestamp report, 2 = overwritten by a buffer copy/clear/update (read guest memory directly).
typedef struct { uint64_t a, f; int timestamp; uint64_t rs; } rc_occ_t;
uint64_t g_vk_pends;
static rc_occ_t *g_rc_occ; static uint32_t g_rc_ocap, g_rc_on;   // addresses ever written by a non-timestamp report (open addressing, a power of two)
static uint64_t g_rc_n[7];   // census: conditions, evaluated false, occlusion values real / this submission / in flight / not measured, draws and clears dropped
static rc_occ_t *rc_occ_find(uint64_t a) {
    if (!g_rc_ocap) return NULL;
    for (uint32_t i = (uint32_t)(a >> 4) & (g_rc_ocap - 1);; i = (i + 1) & (g_rc_ocap - 1)) { if (g_rc_occ[i].a == a) return &g_rc_occ[i]; if (!g_rc_occ[i].a) return NULL; }
}
static void rc_occ_set(uint64_t a, uint64_t f, int timestamp, uint64_t rs) {
    rc_occ_t *e = rc_occ_find(a); if (e) { e->f = f; e->timestamp = timestamp; e->rs = rs; return; }
    if ((g_rc_on + 1) * 2 > g_rc_ocap) {
        uint32_t oc = g_rc_ocap;
        const uint64_t done = vk_fence_done();
        const uint64_t rnow = oc >= 65536 && g_occ2 >= 2 ? vk_occ2_rseq() : 0;
        uint32_t live = 0;
        if (oc >= 65536) {
            for (uint32_t i = 0; i < oc; i++) {
                const rc_occ_t *o = &g_rc_occ[i];
                if (!o->a || o->timestamp == 2) continue;
                const int rs_live = o->rs && !o->timestamp && o->rs - 1 < rnow && rnow - (o->rs - 1) <= 64000;
                if (o->f == ~0ull || o->f > done || rs_live) live++;
            }
        } else live = g_rc_on;
        uint32_t nc = !oc ? 4096 : (oc >= 65536 && (live + 1) * 2 <= oc ? oc : oc * 2);
        rc_occ_t *old = g_rc_occ, *t = calloc(nc, sizeof *t); if (!t) die("[vk] no memory for the report address table");
        uint32_t kept = 0;
        for (uint32_t i = 0; i < oc; i++) {
            if (!old[i].a) continue;
            if (oc >= 65536) {
                const rc_occ_t *o = &old[i];
                const int rs_live = o->rs && !o->timestamp && o->rs - 1 < rnow && rnow - (o->rs - 1) <= 64000;
                if (o->timestamp == 2 || (o->f != ~0ull && o->f <= done && !rs_live)) continue;
            }
            uint32_t j = (uint32_t)(old[i].a >> 4) & (nc - 1);
            while (t[j].a) j = (j + 1) & (nc - 1);
            t[j] = old[i]; kept++;
        }
        g_rc_occ = t; g_rc_ocap = nc; g_rc_on = kept; free(old);
    }
    uint32_t i = (uint32_t)(a >> 4) & (g_rc_ocap - 1); while (g_rc_occ[i].a) i = (i + 1) & (g_rc_ocap - 1);
    g_rc_occ[i] = (rc_occ_t){a, f, timestamp, rs}; g_rc_on++;
}
void vk_rc_occ_overwrite(uint64_t a, uint64_t n) {
    if (!g_rc_ocap || !n) return;
    const uint64_t cur = mtl_last_fence() + 1;
    if (n <= 4096) {
        for (uint64_t w = a & ~15ull; w < a + n; w += 16) {
            rc_occ_t *e = rc_occ_find(w);
            if (e && e->f != ~0ull) { e->rs = 0; e->f = cur; e->timestamp = 0; }
        }
        return;
    }
    for (uint32_t i = 0; i < g_rc_ocap; i++) {
        rc_occ_t *e = &g_rc_occ[i];
        if (e->a && e->a + 16 > a && e->a < a + n && e->f != ~0ull) { e->rs = 0; e->f = cur; e->timestamp = 0; }
    }
}
static void rc_note(uint64_t a, int kind, uint64_t rs) {   // kind 1 = timestamp (counter 0), 2 = samples passed, 3 = another counter (written as 0)
    const int keyed = kind == 2 && g_occ2 < 2 && vk_occ_keyed_on();
    uint64_t fence = kind == 1 || (kind == 2 && (vk_oq_real() || keyed)) ? mtl_last_fence() + 1 : ~0ull;
    rc_occ_set(a, fence, kind == 1, kind == 2 ? rs : 0);
#if defined(DM_SNAPRYU)
    if (g_oot_reports.active) {
        for (int j = g_oot_reports.head[oot_bucket(a >> 4)]; j; j = g_oot_reports.prev[j-1]) {
            if (g_rc_pend[j-1].addr == a) { g_rc_pend[j-1].kind = kind; return; }
        }
        if (g_rc_npend < RC_PEND) oot_reports_add(&g_oot_reports, g_rc_npend, a);
    } else
#endif
    for (int i = 0; i < g_rc_npend; i++) if (g_rc_pend[i].addr == a) { g_rc_pend[i].kind = kind; return; }
    if (g_rc_npend < RC_PEND) { g_rc_pend[g_rc_npend].addr = a; g_rc_pend[g_rc_npend++].kind = kind; }
}
// r50: every NVN counter type the game resets or reports, counted
static void cnt_note(int rep, uint64_t t, uint64_t ad) {
    if (!dm_perf_log_on()) return;
    static uint64_t n[2][18], tot; static uint32_t seen[2]; int k = t <= 0x10 ? (int)t : 17; n[rep][k]++;
    if (!(seen[rep] >> k & 1)) { seen[rep] |= 1u << k; VKLOG("counter %s type %#llx first seen%s (addr %#llx)", rep ? "report" : "reset", (unsigned long long)t, k == 0 || k == 1 || k == 16 ? "" : " [not measured: reports write 0]", (unsigned long long)ad); }
    if (!(++tot & 0x3fff)) { char b[640]; int m = 0; for (int r = 0; r < 2; r++) for (int i = 0; i < 18; i++) if (n[r][i] && m < (int)sizeof b - 40) m += snprintf(b + m, sizeof b - m, " %c%x=%llu", r ? 'R' : 'Z', i, (unsigned long long)n[r][i]); VKLOG("counter calls:%s", b); }
}
static int rc_value(uint64_t a, uint64_t *v) {   // 0 = unknown at replay time
    if (vk_occ_report_words(a, 8)) vk_rpt_flush();   // replay2: flush any replay-time report covering this counter before reading memory
    int start = g_rc_npend - 1;
#if defined(DM_SNAPRYU)
    if (g_oot_reports.active) {
        int j = g_oot_reports.head[oot_bucket(a >> 4)];
        while (j && g_rc_pend[j-1].addr != a) j = g_oot_reports.prev[j-1];
        start = j-1;
    }
#endif
    for (int i = start; i >= 0; i--) {
        if (g_rc_pend[i].addr == a) {
            if (g_rc_pend[i].kind == 1) { *v = 0; return 1; }
            if (g_rc_pend[i].kind == 2 && g_occ2 < 2 && vk_occ_keyed_on()) { *v = *(const volatile uint64_t *)(uintptr_t)a; return 1; }
            g_rc_n[3]++; return 0;
        }
    }
    const rc_occ_t *e = rc_occ_find(a);
    if (e) {
        if (e->timestamp == 2) { *v = *(const volatile uint64_t *)(uintptr_t)a; return 1; }
        if (e->timestamp == 1) { *v = e->f > vk_fence_done() ? 0 : *(const volatile uint64_t *)(uintptr_t)a; return 1; }
        uint64_t f = e->f;
        if (f == ~0ull || !g_rc_real) { g_rc_n[5]++; return 0; }
        if (f > vk_fence_done() && (g_occ2 >= 2 || !vk_occ_keyed_on())) { g_rc_n[f == mtl_last_fence() + 1 ? 3 : 4]++; return 0; }
        g_rc_n[2]++; *v = *(const volatile uint64_t *)(uintptr_t)a; return 1;
    }
    *v = *(const volatile uint64_t *)(uintptr_t)a; return 1;
}
// bak88 (11-16, NPARK: MKW's terrain and whole structures flicker; bak83: 41722 of 94208 conditions false, every one read from guest memory): per condition address
// (up to 512), how often it was evaluated, enabled and dropped, unknown, how often its outcome flipped from the previous evaluation, and how often a GPU write
// (a dispatch's storage buffers or a copy, vk_gpu_pending) covering its words was still unfinished when it was read; and the dropped operations split into draws
// and clears. Every 30 s the 10 addresses with the most flips. Logging only; NVN2 boots; DM_VK_RC_DIAG=0 off
typedef struct { uint64_t a; uint32_t ev, en, dr, unk, flips, pend; uint8_t last; uint64_t lx, ly; } rc_diag_t;
enum { RCD_N = 1024 };
static rc_diag_t g_rcd[RCD_N]; static uint32_t g_rcd_n; static uint64_t g_rcd_drop_draw, g_rcd_drop_clear, g_rcd_t, g_rcd_full;
static int rcd_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_RC_DIAG", dm_mem_diag_on()) && dm_sdk_ounce(); return v; }
int vk_gpu_pending(uint64_t a, uint64_t n);
static void rcd_note(uint64_t a, int known, int skip, uint64_t x, uint64_t y) {
    uint32_t i = (uint32_t)((a >> 3) * 0x9E3779B1u) & (RCD_N - 1);
    while (g_rcd[i].a && g_rcd[i].a != a) i = (i + 1) & (RCD_N - 1);
    rc_diag_t *d = &g_rcd[i];
    if (!d->a) { if (g_rcd_n >= RCD_N / 2) { g_rcd_full++; return; } d->a = a; g_rcd_n++; d->last = 0xff; }
    const uint8_t out = known ? (uint8_t)skip : 2;
    d->ev++; if (!known) d->unk++; else if (skip) d->dr++; else d->en++;
    if (d->last != 0xff && d->last != out) d->flips++;
    d->last = out; d->lx = x; d->ly = y;
    if (vk_gpu_pending(a, 32)) d->pend++;
}
static void rcd_report(void) {
    const uint64_t t = now_ns(); if (t - g_rcd_t < 30000000000ull) return; g_rcd_t = t;
    VKLOG("render_cond diag: %u condition addresses (%llu not tracked: table full); dropped so far: draws %llu, clears %llu; top 10 by outcome flips:",
          g_rcd_n, (unsigned long long)g_rcd_full, (unsigned long long)g_rcd_drop_draw, (unsigned long long)g_rcd_drop_clear);
    uint32_t top[10]; int nt = 0;
    for (uint32_t i = 0; i < RCD_N; i++) { if (!g_rcd[i].a || !g_rcd[i].ev) continue;
        int p = nt < 10 ? nt++ : 9; if (p == 9 && nt == 10 && g_rcd[top[9]].flips >= g_rcd[i].flips) continue;
        top[p] = i; while (p > 0 && g_rcd[top[p - 1]].flips < g_rcd[top[p]].flips) { uint32_t s = top[p]; top[p] = top[p - 1]; top[p - 1] = s; p--; } }
    for (int j = 0; j < nt; j++) { const rc_diag_t *d = &g_rcd[top[j]];
        VKLOG("render_cond diag: %#llx: evaluated %u, drawing %u, dropped %u, unknown %u, flips %u, read while a GPU write to it was unfinished %u; last values %#llx / %#llx",
              (unsigned long long)d->a, d->ev, d->en, d->dr, d->unk, d->flips, d->pend, (unsigned long long)d->lx, (unsigned long long)d->ly); }
}
// bak127 (12-07, log only): running totals for SnapRYU's bak126 freeze lines (nvn_display.cpp, read through snapryu_rc127): conditions evaluated from memory,
// evaluated false, unknown (drawn), read while a GPU write covering the condition's words was still unfinished (vk_gpu_pending), and draws/clears dropped (g_rc_n[6]).
// Written on the replay thread, read on SnapRYU's GPU thread (relaxed).
static uint64_t g127_rc[4];
void snapryu_rc127(uint64_t out[5]);
void snapryu_rc127(uint64_t out[5]) {
    for (int i = 0; i < 4; i++) out[i] = __atomic_load_n(&g127_rc[i], __ATOMIC_RELAXED);
    out[4] = __atomic_load_n(&g_rc_n[6], __ATOMIC_RELAXED);
}
typedef struct { uint64_t rx, ry, yc; uint8_t yrep, ymem, inv; } rcg_t;
static struct { uint64_t cond, gpu, flag, ts, mem, fb, gd, gc; } g_o3c;
static int rcg_rs_ok(const rc_occ_t *e, uint64_t rnow) { return e && !e->timestamp && e->rs && e->rs - 1 < rnow && rnow - (e->rs - 1) <= 64000; }
static int rcg_class(const p_render_cond *rc, const rc_occ_t *ex, const rc_occ_t *ey, uint64_t rnow, rcg_t *g) {
    if (g_occ2 < 3 || rc->mode >= 2 || !g_rc_real) return 0;
    const int xr = rcg_rs_ok(ex, rnow), yr = rcg_rs_ok(ey, rnow);
    memset(g, 0, sizeof *g); g->inv = rc->mode == 0;
    if (xr && yr) { g->rx = ex->rs - 1; g->ry = ey->rs - 1; g->yrep = 1; return 1; }
    if (xr && !ey) { g->rx = ex->rs - 1; g->yc = *(const volatile uint64_t *)(uintptr_t)(rc->addr + 16); g->ymem = 1; return 1; }
    if (yr && !ex) { g->rx = ey->rs - 1; g->yc = *(const volatile uint64_t *)(uintptr_t)rc->addr; g->ymem = 1; return 1; }
    return 0;
}
static void rcg_census(const rc_occ_t *ex, const rc_occ_t *ey) {
    if ((ex && ex->rs) || (ey && ey->rs)) g_o3c.fb++;
    else if ((ex && ex->timestamp) || (ey && ey->timestamp)) g_o3c.ts++;
    else if (ex || ey) g_o3c.flag++;
    else g_o3c.mem++;
}
static int rcg_apply(const rcg_t *g) {
    vk_occ3_q q = {g->rx, g->ry, g->yc, g->yrep}; uint32_t off = 0;
    if (!vk_occ3_pred(&q, &off)) return 0;
    g_rcg_on = 1; g_rcg_off = off; g_rcg_inv = g->inv; g_rc_skip = 0; g_o3c.gpu++;
    return 1;
}
static int rcg_try(const p_render_cond *rc, const rc_occ_t *ex, const rc_occ_t *ey) {
    rcg_t g; g_o3c.cond++;
    if (rcg_class(rc, ex, ey, vk_occ2_rseq(), &g) && rcg_apply(&g)) return 1;
    rcg_census(ex, ey);
    const rc_occ_t *r = ex && ex->rs ? ex : ey && ey->rs ? ey : NULL;
    if (r) (void)vk_occ3_wait(r->rs - 1);
    return 0;
}
static void rcg_end(void) { if (!g_rcg_cb) return; vk_occ3_end(g_rcg_cb); g_rcg_cb = VK_NULL_HANDLE; }
static void rcg_begin(VkCommandBuffer cb, int clear) {
    if (!g_rcg_on || S.pass_open != 1) return;
    if (clear) __atomic_fetch_add(&g_o3c.gc, 1, __ATOMIC_RELAXED); else __atomic_fetch_add(&g_o3c.gd, 1, __ATOMIC_RELAXED);
    if (g_rcg_cb) { if (g_rcg_cb == cb && g_rcg_boff == g_rcg_off && g_rcg_binv == g_rcg_inv) return; rcg_end(); }
    vk_occ3_begin(cb, g_rcg_off, g_rcg_inv); g_rcg_cb = cb; g_rcg_boff = g_rcg_off; g_rcg_binv = g_rcg_inv;
}
static void rcg_settle(void) { if (g_rcg_cb && (!g_rcg_on || g_rcg_boff != g_rcg_off || g_rcg_binv != g_rcg_inv)) rcg_end(); }
void vk_occ3_exec_log(double f, const uint64_t *c) {
    VKLOG("occ-s3 (1/2) render conditions %.1f a frame: on the GPU %.1f (forced resolves %.2f, not taken: deferred %.2f, outring %.2f), CPU flag %.1f, CPU ts %.1f, CPU mem %.1f",
          g_o3c.cond / f, g_o3c.gpu / f, c[0] / f, c[1] / f, c[2] / f, g_o3c.flag / f, g_o3c.ts / f, g_o3c.mem / f);
    VKLOG("occ-s3 (2/2) fallback %.2f a frame (cpu waits %.2f, %.2f ms); conditional blocks %.1f a frame for gated draws %.0f, gated clears %.1f",
          g_o3c.fb / f, c[3] / f, c[4] / 1e6 / f, c[5] / f, g_o3c.gd / f, g_o3c.gc / f);
    memset(&g_o3c, 0, sizeof g_o3c);
}
static void render_cond_note(const p_render_cond *rc, int known, int skip, uint64_t x, uint64_t y) {
    __atomic_fetch_add(&g127_rc[0], 1, __ATOMIC_RELAXED); if (skip) __atomic_fetch_add(&g127_rc[1], 1, __ATOMIC_RELAXED);
    if (!known) __atomic_fetch_add(&g127_rc[2], 1, __ATOMIC_RELAXED); if (vk_gpu_pending(rc->addr, 24)) __atomic_fetch_add(&g127_rc[3], 1, __ATOMIC_RELAXED);
    if (rcd_on()) { rcd_note(rc->addr, known, skip, x, y); rcd_report(); void vk_pool_kind_note(uint64_t, int); vk_pool_kind_note(rc->addr, 1); }
    g_rc_n[1] += (uint64_t)skip;
    if (dm_perf_log_on() && !(++g_rc_n[0] & 0xfff)) VKLOG("render_cond: %llu conditions, %llu false; occlusion values %llu real, %llu this submission, %llu in flight, %llu not measured%s; %llu draws and clears dropped",
        (unsigned long long)g_rc_n[0], (unsigned long long)g_rc_n[1], (unsigned long long)g_rc_n[2], (unsigned long long)g_rc_n[3], (unsigned long long)g_rc_n[4],
        (unsigned long long)g_rc_n[5], g_rc_real ? "" : " (DM_VK_RC_OCC=0)", (unsigned long long)g_rc_n[6]);
}
static void render_cond(const p_render_cond *rc) {
    g_rcg_on = 0;
    if (rc->mode >= 2) { g_rc_skip = rc->mode == 3; return; }
    const rc_occ_t *ex = rc_occ_find(rc->addr), *ey = rc_occ_find(rc->addr + 16);
    if (g_occ2 >= 3 && rcg_try(rc, ex, ey)) { render_cond_note(rc, 1, 0, 0, 0); return; }
    uint64_t x = 0, y = 0; int known = rc_value(rc->addr, &x) & rc_value(rc->addr + 16, &y);
    g_rc_skip = known && (rc->mode ? x == y : x != y);
    render_cond_note(rc, known, g_rc_skip, x, y);
    if (g_occ2 >= 2) {
        const int k = (ex && ex->timestamp == 1) || (ey && ey->timestamp == 1) ? 1 : (ex && !ex->rs) || (ey && !ey->rs) ? 2 : 0;
        if (k) vk_o3f_cond_note(rc->addr, k, g_rc_skip);
    }
}

static void s61_log(void) {   // s61: every 2 s, at a submission's start when DM_VK_PERF_LOG=1
    if (!dm_perf_log_on()) return;
    uint64_t t = now_ns(); g_s61_subs++; if (!g_s61_t0) { g_s61_t0 = t; return; } if (t - g_s61_t0 < 2000000000ull) return;
    static uint64_t sent0, ns0; double n = g_s61_subs ? (double)g_s61_subs : 1;
    VKLOG("s61: last %.1f s: %llu submissions; parts sent early %llu (%.2f a submission, their submits %.3f ms a submission); ordinary cuts %llu (%.0f draws before each), "
          "due but refused by the depth rule %llu pass starts, past the cap of %d %llu (DM_VK_CB_DRAWS %d%s)", (t - g_s61_t0) / 1e9, (unsigned long long)g_s61_subs,
          (unsigned long long)(g_s61_sent - sent0), (g_s61_sent - sent0) / n, (g_s61_sub_ns - ns0) / 1e6 / n, (unsigned long long)g_s61_cuts,
          g_s61_cuts ? (double)g_s61_cutdraws / (double)g_s61_cuts : 0.0, (unsigned long long)g_s61_refused, g_s61_maxcut, (unsigned long long)g_s61_cap, g_x_cbdraws, g_x_cutany ? ", DM_VK_X_CUTANY=1" : "");
    { char b[600]; int o = 0; uint64_t c[64]; memcpy(c, g_s64_end, sizeof c);   // s64a: the ops that ended passes, most first
      for (int k = 0; k < 10 && o < (int)sizeof b - 40; k++) { int m = -1; for (int i = 0; i < 64; i++) if (c[i] && (m < 0 || c[i] > c[m])) m = i; if (m < 0) break;
          o += snprintf(b + o, sizeof b - (size_t)o, "%s%s %.1f", k ? ", " : "", m == 63 ? "end" : g_op_names[m] ? g_op_names[m] : "?", c[m] / n); c[m] = 0; }
      char fb[400]; int p = 0; for (int i = 0; i < 32 && p < (int)sizeof fb - 24; i++) if (g_s64_bit[i]) p += snprintf(fb + p, sizeof fb - (size_t)p, "%s0x%x %.1f", p ? ", " : "", 1u << i, g_s64_bit[i] / n);
      VKLOG("s64a: per submission: passes %.1f, ended by %s; OP_BARRIER %.1f (%.1f with a pass open), flag bits %s; draws per pass 0:%.1f 1:%.1f 2-3:%.1f 4-7:%.1f 8-15:%.1f 16-63:%.1f 64+:%.1f; "
            "passes right after a barrier-ended pass %.1f, of them sampling one of their own attachments %.1f",
            g_s64_passes / n, o ? b : "-", g_s64_bar / n, g_s64_bar_open / n, p ? fb : "-", g_s64_dpp[0] / n, g_s64_dpp[1] / n, g_s64_dpp[2] / n, g_s64_dpp[3] / n, g_s64_dpp[4] / n,
            g_s64_dpp[5] / n, g_s64_dpp[6] / n, g_s64_ab_n / n, g_s64_ab_fb / n);
      VKLOG("s65: per submission: rd-only passes %.1f with %.1f draws (render area cut %.1f), passes ended where rasterizer discard toggles %.1f (DM_VK_S65=%d, live)", g_s65_rdp / n, g_s65_rddraws / n, g_s65_cut / n, g_s65_rdsplit / n, g_s65_on);
      g_s65_rdp = g_s65_rddraws = g_s65_cut = g_s65_rdsplit = 0;
      VKLOG("s64: per submission: barriers kept pending %.1f, passes kept %.1f, ended by feedback %.1f, by another op %.1f (DM_VK_S64=%d, live)", g_s64_npend / n, g_s64_kept / n, g_s64_fbend / n, g_s64_opend / n, g_s64_on);
      g_s64_npend = g_s64_kept = g_s64_fbend = g_s64_opend = 0;
      memset(g_s64_end, 0, sizeof g_s64_end); memset(g_s64_bit, 0, sizeof g_s64_bit); memset(g_s64_dpp, 0, sizeof g_s64_dpp); g_s64_passes = g_s64_bar = g_s64_bar_open = g_s64_ab_n = g_s64_ab_fb = 0; }
    sent0 = g_s61_sent; ns0 = g_s61_sub_ns; g_s61_subs = g_s61_cuts = g_s61_cutdraws = g_s61_refused = g_s61_cap = 0; g_s61_t0 = t;
}
static int g_pass_mesh = -1;
#if defined(DM_SNAPRYU)
#include "gfx_vk_oot_pass.h"
// The long compute-only NVN submit has no begin_pass to trigger S61.
// Count work only within this submission, on the replay thread.
static uint64_t g_oot_dispatch_base;
static int g_oot_first_compute;
static int g_oot_chunk_budget;
int vk_oot_sharp_playing(void);
// Frame and fence of the OoT compute prefix. Both are owned by replay.
static uint64_t g_oot_compute_frame, g_oot_compute_fence;
#endif
void vk_exec_reset(void) {   // a new submission: NVN state persists on its queue (vq_state), open pass/epoch reset here
    s61_log();   // s61 (the counters of the submission before)
    g_s64_pend = 0; g_s64_pwrite = 0;   // s64: a new submission has no pass
    static int inited; if (!inited) { inited = 1; state_reset(); prewarm_start(); }
    g_rc_npend = 0; g_pass_mesh = -1; g_rcg_cb = VK_NULL_HANDLE;
    S.pass_open = 0; S.bound_pipe = VK_NULL_HANDLE; g_cb_draws = 0; g_ord_parts = 0; g_psplit_now = 0; g_set_epoch++; x_read();
#if defined(DM_SNAPRYU)
    oot_pass_reset();
    oot_reports_reset(&g_oot_reports, nvnh_oot_gpu_active() && vk_eden_mode());
    // Large geometry bursts starve the GPU before the Sharp input is due.
    // Only use existing pass boundaries, with the driver's LRZ fixup enabled.
    g_oot_chunk_budget = vk_oot_sharp_playing() && vk_eden_mode() && g_lrz_touch &&
        !g_x_cutany && g_x_cbdraws == 128 && g_s61_maxcut >= 8 &&
        dm_env_bool("DM_VK_SUBMIT_SPLIT", 1) && dm_env_bool("SNAPRYU_OOT_CHUNKS", 1) ?
        (dm_env_bool("SNAPRYU_OOT_GEOMETRY_WINDOW", 1) ? 4 : 1) : 0;
    g_oot_dispatch_base = g_vkst.dispatches;
    g_oot_first_compute = nvnh_oot_gpu_active() && vk_eden_mode() &&
        g_x_cbdraws > 0 && g_s61_maxcut > 0 && dm_env_bool("DM_VK_SUBMIT_SPLIT", 1) &&
        dm_env_bool("SNAPRYU_OOT_EARLY_COMPUTE", 1);
#endif
}

// ---------------- render passes ----------------
// A pass is begun lazily: begin_pass() only sets it up (pass_open 2), and the first command that must run inside it begins it (pass_commit, pass_open 1).
// Until then a clear of a whole attachment becomes that attachment's load op, so a tiler clears in tile memory instead of loading the
// attachment from memory and clearing it with a draw; a pass that is set up and never used is dropped.
static VkRenderingAttachmentInfo P_ca[8], P_da, P_sa; static VkRenderingInfo P_ri; static int P_cleared;
// Render passes. Adreno's driver spent about 40 µs in each vkCmdBeginRendering (a quarter of the replay thread in Xenoblade Chronicles 3's battles, 128 passes a
// frame); a VkRenderPass is made once per set of formats and load operations, and an imageless framebuffer once per set of attachment descriptions, and passes
// then begin with vkCmdBeginRenderPass (the battle's replay went from about 20 to 17.5 ms a frame). Pipelines are made against a compatible render pass (the same
// formats, every load operation LOAD). DM_VK_RP=0 (start-up): dynamic rendering
typedef struct { uint32_t ncol, cfmt[8], cload[8], dfmt, dload, sload, dstore, samples; } rpkey;
typedef struct { VkRenderPass rp; uint32_t w, h, layers, n; struct { uint32_t usage, flags, w, h, layers, fmt, fmt2; } a[9]; } fbkey;   // fmt2: a format-listed image's second format (an imageless framebuffer names the image's whole list)
static nvn_hmap g_rps = {.klen = sizeof(rpkey)}, g_fbs = {.klen = sizeof(fbkey)}; static pthread_mutex_t g_rp_mu = PTHREAD_MUTEX_INITIALIZER;
// Without dynamic rendering (a Vulkan 1.1 / 1.2 device, V.has_dynrender) passes must be render pass objects, whatever DM_VK_RP says (vk_init refuses a device with neither)
static int rp_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RP"); on = V.has_imageless && (!V.has_dynrender || !(e && !atoi(e))); VKLOG("passes: %s", on ? "render pass objects with imageless framebuffers" : "dynamic rendering"); } return on; }
static int fmt_has_depth(uint32_t f) { return f && f != VK_FORMAT_S8_UINT; }
static int fmt_has_stencil(uint32_t f) { return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT; }
static VkRenderPass rp_get(const rpkey *k) {
    pthread_mutex_lock(&g_rp_mu); VkRenderPass rp = nvn_hm_get(&g_rps, k);
    if (!rp) {
        VkAttachmentDescription2 ad[9]; VkAttachmentReference2 cr[8], dr; uint32_t na = 0;
        for (uint32_t i = 0; i < k->ncol; i++) {
            if (!k->cfmt[i]) { cr[i] = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT}; continue; }
            ad[na] = (VkAttachmentDescription2){VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, NULL, 0, (VkFormat)k->cfmt[i], (VkSampleCountFlagBits)k->samples, (VkAttachmentLoadOp)k->cload[i], VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
            cr[i] = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, na++, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT};
        }
        if (k->dfmt) {
            int hd = fmt_has_depth(k->dfmt), hs = fmt_has_stencil(k->dfmt);
            ad[na] = (VkAttachmentDescription2){VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, NULL, 0, (VkFormat)k->dfmt, (VkSampleCountFlagBits)k->samples,
                hd ? (VkAttachmentLoadOp)k->dload : VK_ATTACHMENT_LOAD_OP_DONT_CARE, hd ? (VkAttachmentStoreOp)k->dstore : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                hs ? (VkAttachmentLoadOp)k->sload : VK_ATTACHMENT_LOAD_OP_DONT_CARE, hs ? (VkAttachmentStoreOp)k->dstore : VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
            dr = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, na++, VK_IMAGE_LAYOUT_GENERAL, (hd ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (hs ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)};
        }
        VkSubpassDescription2 sd = {VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, NULL, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, NULL, k->ncol, cr, NULL, k->dfmt ? &dr : NULL, 0, NULL};
        VkSubpassDependency2 dep = {VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2, NULL, 0, 0,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT, 0};
        VkRenderPassCreateInfo2 ci = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, NULL, 0, na, ad, 1, &sd, 1, &dep, 0, NULL};
        if (vkCreateRenderPass2(V.dev, &ci, NULL, &rp)) { VKRED_ONCE(70, "vkCreateRenderPass2 failed"); rp = VK_NULL_HANDLE; } else nvn_hm_put(&g_rps, k, rp);
    }
    pthread_mutex_unlock(&g_rp_mu); return rp;
}
static VkRenderPass rp_compat(uint32_t ncol, const uint32_t *cfmt, uint32_t dfmt, uint32_t samples) {   // for pipelines: every load operation LOAD
    rpkey k; memset(&k, 0, sizeof k); k.ncol = ncol; for (uint32_t i = 0; i < ncol && i < 8; i++) { k.cfmt[i] = cfmt[i]; k.cload[i] = VK_ATTACHMENT_LOAD_OP_LOAD; }
    k.dfmt = dfmt; k.dload = k.sload = VK_ATTACHMENT_LOAD_OP_LOAD; k.dstore = VK_ATTACHMENT_STORE_OP_STORE; k.samples = samples ? samples : 1; return rp_get(&k);
}
static VkFramebuffer fb_get(const fbkey *k) {
    pthread_mutex_lock(&g_rp_mu); VkFramebuffer fb = nvn_hm_get(&g_fbs, k);
    if (!fb) {
        VkFramebufferAttachmentImageInfo ai[9]; VkFormat vf[9][2];
        for (uint32_t i = 0; i < k->n; i++) { vf[i][0] = (VkFormat)k->a[i].fmt; vf[i][1] = (VkFormat)k->a[i].fmt2;
            ai[i] = (VkFramebufferAttachmentImageInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO, NULL, k->a[i].flags, k->a[i].usage, k->a[i].w, k->a[i].h, k->a[i].layers, k->a[i].fmt2 ? 2u : 1u, vf[i]}; }
        VkFramebufferAttachmentsCreateInfo aci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO, NULL, k->n, ai};
        VkFramebufferCreateInfo ci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, &aci, VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT, k->rp, k->n, NULL, k->w, k->h, k->layers};
        if (vkCreateFramebuffer(V.dev, &ci, NULL, &fb)) { VKRED_ONCE(71, "vkCreateFramebuffer failed"); fb = VK_NULL_HANDLE; } else nvn_hm_put(&g_fbs, k, fb);
    }
    pthread_mutex_unlock(&g_rp_mu); return fb;
}
// the attachments begin_pass found, for the render pass begin: each colour slot's (and the depth's) image, view, view format and layers, size at the view's level
static struct { vkimg_t *im; VkImageView v; uint32_t fmt, layers, w, h; } P_att[9];

// Before a pass that goes on with a depth buffer (loads it), one texel of its depth is copied out: a transfer read makes Adreno's driver drop the buffer's
// low-resolution depth (LRZ), which it otherwise kept from earlier passes even within one command buffer. NEO's menu → field wipe drew whole 32x32 squares of
// its old frame brown for two frames (the overlay's tiles rejected); with the read, never. Copying the colour target out instead, or a barrier alone, did not help.
// Depth-only buffers too: 13 Sentinels: Aegis Rim draws its frame (206 sprites, depth test off) and then copies it to the window in one quad, both passes on one
// D32; the quad's second triangle came out as a checkerboard of stale bins in every frame (either diagonal; a command-buffer cut or this read cleared it, the
// depth attachment not loaded did not). write: the texel is also written back (unchanged), a transfer write. DM_VK_LRZ_TOUCH=0 (a DM_CTL "env" line) leaves both touches out
static void lrz_touch(vkimg_t *im, int write) {
    static VkBuffer b; static VkDeviceMemory m;
    if (!im || !(im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || im->samples > 1) return;   // (multisampled images cannot be copied to a buffer)
    if (!b) { VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0)); }
    if (write) vk_tex_own(im);
    VkCommandBuffer cb = vk_cmd();
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c); vk_img_barrier_all(cb);   // (begin_pass's barrier already ordered it after the writes)
    // Unchanged 1x1 texel round-trip solely invalidates Adreno's hardware LRZ state on g_lrz_prev:
    // do not call vk_tex_content_changed(im), which would falsely mark aliased dynamic-resolution
    // depth targets as overwritten (relovl) and fire [RED] clrorder while the new pass's clear is parked.
    if (write) { vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c); vk_img_barrier_all(cb); }
}
// The depth image of the last pass that had one. When a pass draws with another, that one gets the texel written back: Adreno otherwise applied its LRZ in later
// passes on other depth buffers and rejected whole triangles there. Xenoblade Chronicles 3's cloud layer (one 720-index dome drawn into a 200x112 target, its D32
// depth downsampled from the scene's 776x440 D24S8 by a shader writing gl_FragDepth) lost whole triangles while the camera turned and kept losing them with the
// camera still at some angles: a primitive-ID dump showed whole triangles missing, triangles reaching past the screen edge kept, the same with the dome's depth
// forced to a constant; the dome drawn with gl_FragDepth written (no LRZ for it) lost none in 47 frames. Reading the dome's depth buffer before its pass (the
// read above), or writing it back, did not help; writing back every depth buffer before every pass that loads one did (0 broken frames of 53 against 17 of 46,
// GPU +1 ms), as did writing back only the one a pass switches away from (0 genuine drops in about 140 frames, GPU +0.6-0.8 ms of 13-18)
static vkimg_t *g_lrz_prev;
void vk_lrz_forget(vkimg_t *im) { if (g_lrz_prev == im) g_lrz_prev = NULL; }   // an image dropped (gfx_vk_tex.c img_drop)
// r89: a pass begun by a draw whose later draws keep its viewport 0 and scissor (the records looked at up to where the pass ends) gets the area they can touch as its render
// area instead of the whole target: Hyrule Warriors: Age of Imprisonment draws its dynamic resolution (784x441 to 1120x630) inside 1600x900 targets, and its one-draw
// passes took 0.3-1.3 ms of GPU each (DM_VK_PASS_TIMES); a tiled pass loads and stores its whole area. Not for a pass that clears in its load ops (NVN clears the whole
// target) or has a clear, DrawTexture, swizzle change or other viewport or scissor later. The viewport is widened by 32 pixels for points and wide lines
// (the scissor still bounds it). DM_VK_PASS_AREA=0: the whole target, as before
static const uint8_t *g_xo_next; static uint32_t g_xo_op;   // the record after the one replayed now, and its op (exec_ops)
static uint64_t g_parea_n, g_parea_kept;
int dm_nvn_jump_ok(const void *t);   // hle_nvn.c
static int rt_same(const p_set_rt *r); static VkRect2D scissor_rect(void);
static int parea_scan(void) {   // 1: no record up to the pass's end changes viewport 0 or the scissor
    const uint8_t *q = g_xo_next; if (!q) return 0;
    for (int i = 0; i < 4096; i++) {
        op_hdr h; memcpy(&h, q, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) return 0;
        const uint8_t *a = q + 8;
        switch (h.op) {
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!dm_nvn_jump_ok(t)) return 0; q = t; continue; }
        case OP_END: case OP_CALL: case OP_CLEAR_COLOR: case OP_CLEAR_DS: case OP_DRAW_TEX: case OP_VP_SWIZZLE: case OP_SCISSORS: return 0;
        case OP_VIEWPORTS: { const p_viewports *v = (const p_viewports *)a; if (v->first + v->n > 1) return 0; if (v->first <= 0 && v->first + v->n > 0 && memcmp(v->v[-v->first], S.vp[0], 16)) return 0; break; }
        case OP_SCISSOR: if (!S.sc_set || memcmp(a, &S.sc, sizeof S.sc)) return 0; break;
        case OP_SET_RT: if (!rt_same((const p_set_rt *)a)) return 1; break;
        case OP_BARRIER: case OP_COPY_B2T: case OP_COPY_T2B: case OP_COPY_T2T: case OP_CLEAR_TEX: return 1;   // (these always end the pass)
        default: break;
        }
        q += h.size;
    }
    return 0;
}
// s65: 1 when nothing up to the end of the rasterizer-discard pass being begun would draw into its attachments (a clear or DrawTexture); the scan
// stops, safe, at a record that ends the pass (rasterizer discard set 0, SET_RT, BARRIER, copies, dispatch, the list's end) and unsafe at anything it cannot follow
static int s65_scan(void) {
    const uint8_t *q = g_xo_next; if (!q) return 0;
    for (int i = 0; i < 4096; i++) {
        op_hdr h; memcpy(&h, q, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) return 0;
        const uint8_t *a = q + 8;
        switch (h.op) {
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!dm_nvn_jump_ok(t)) return 0; q = t; continue; }
        case OP_CALL: case OP_CLEAR_COLOR: case OP_CLEAR_DS: case OP_DRAW_TEX: return 0;
        case OP_END: case OP_SET_RT: case OP_BARRIER: case OP_COPY_B2T: case OP_COPY_T2B: case OP_COPY_T2T: case OP_CLEAR_TEX: case OP_CLEAR_BUF: case OP_COPY_B2B: case OP_DISPATCH: return 1;
        case OP_RAST_DISCARD: if (!((const p_rast_discard *)a)->on) return 1; break;
        default: break;
        }
        q += h.size;
    }
    return 0;
}
static void pass_area(void) {
    if (S.pass_open == 2 && S.rast_discard && !g_x_rdkeep && (g_xo_op == OP_DRAW || g_xo_op == OP_DRAW_IDX || g_xo_op == OP_MULTI_DRAW)) {   // s65
        g_s65_rdpass = 1;
        int clr = 0; for (uint32_t i = 0; i < P_ri.colorAttachmentCount; i++) clr |= P_ca[i].imageView && P_ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
        clr |= (P_ri.pDepthAttachment && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) || (P_ri.pStencilAttachment && P_sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
        if (g_s65_on && !clr && s65_scan()) { P_ri.renderArea = (VkRect2D){{0, 0}, {S.pass_w < 32 ? S.pass_w : 32, S.pass_h < 32 ? S.pass_h : 32}}; g_s65_cut++; return; }
    }
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_PASS_AREA"); on = !e || atoi(e) != 0; }
    if (!on || S.pass_open != 2 || (g_xo_op != OP_DRAW && g_xo_op != OP_DRAW_IDX && g_xo_op != OP_MULTI_DRAW)) return;
    if ((S.vp_set & ~1u) || (S.sc_m_set & ~1u)) return;
    for (uint32_t i = 0; i < P_ri.colorAttachmentCount; i++) if (P_ca[i].imageView && P_ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) return;
    if ((P_ri.pDepthAttachment && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) || (P_ri.pStencilAttachment && P_sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)) return;
    double x = S.vp[0][0], y = S.vp[0][1], w = S.vp[0][2], h = S.vp[0][3];
    if (w == 0 && h == 0) return;
    if (g_lower_left && !g_flipy) { y = (double)S.pass_h - y; h = -h; } else if (!g_lower_left && g_flipy) { y = y + h; h = -h; }   // as set_dynamic
    { uint32_t sw; memcpy(&sw, S.vp_sw[0], 4); if (sw == 0x100) { y += h; h = -h; } else if (sw) return; }
    double x0 = floor(fmin(x, x + w)) - 32, x1 = ceil(fmax(x, x + w)) + 32, y0 = floor(fmin(y, y + h)) - 32, y1 = ceil(fmax(y, y + h)) + 32;
    VkRect2D sc = scissor_rect();
    x0 = fmax(x0, (double)sc.offset.x); y0 = fmax(y0, (double)sc.offset.y); x1 = fmin(x1, (double)sc.offset.x + sc.extent.width); y1 = fmin(y1, (double)sc.offset.y + sc.extent.height);
    x0 = fmax(x0, 0); y0 = fmax(y0, 0); x1 = fmin(x1, (double)S.pass_w); y1 = fmin(y1, (double)S.pass_h);
    if (x1 <= x0 || y1 <= y0) return;
    if ((x1 - x0) * (y1 - y0) * 10 > (double)S.pass_w * S.pass_h * 9) return;   // most of the target: as before
    if (!parea_scan()) { g_parea_kept++; return; }
    P_ri.renderArea = (VkRect2D){{(int32_t)x0, (int32_t)y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
    uint64_t n = ++g_parea_n; if (n <= 4 || !(n & (n - 1))) VKLOG("r89: pass %ux%u drawn in %ux%u at %d,%d: render area cut to it (%llu so far, %llu kept whole for a later viewport, scissor or clear; DM_VK_PASS_AREA=0 off)",
        S.pass_w, S.pass_h, P_ri.renderArea.extent.width, P_ri.renderArea.extent.height, P_ri.renderArea.offset.x, P_ri.renderArea.offset.y, (unsigned long long)n, (unsigned long long)g_parea_kept);
}
static void ck_mark(VkCommandBuffer cb, int kind, uint64_t k0, uint64_t k1, uint32_t w, uint32_t h);
// 0: no pass could be begun (no render pass or framebuffer, and no dynamic rendering to fall back on): the caller records nothing that needs one
static int pass_commit(void) {
    if (S.pass_open != 2) return S.pass_open == 1;
    vkimg_t *dim = S.daspect ? P_att[8].im : NULL;
    if (g_lrz_touch && dim && g_lrz_prev && g_lrz_prev != dim) lrz_touch(g_lrz_prev, 1);
    if (dim) g_lrz_prev = dim;
    if (g_lrz_touch && dim && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) lrz_touch(dim, 0);
    { void vk_tbuf_fresh(VkCommandBuffer cb); vk_tbuf_fresh(vk_cmd()); }   // r150 (gfx_vk_tex.c): texture buffer copies the GPU wrote since, made again before the pass
    void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(0, 0, 0, 0, 0);
    pass_area();   // r89
    for (uint32_t i = 0; i < P_ri.colorAttachmentCount; i++) if (P_ca[i].imageView && P_att[i].im) {
        P_att[i].im->wpres = g_tex_frame + 1; if (!P_att[i].im->first_rf) P_att[i].im->first_rf = g_tex_frame + 1;
        if (P_ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) vk_clrdiag_done(P_att[i].im);
    }
    if ((P_ri.pDepthAttachment || P_ri.pStencilAttachment) && P_att[8].im) {
        P_att[8].im->wpres = g_tex_frame + 1; if (!P_att[8].im->first_rf) P_att[8].im->first_rf = g_tex_frame + 1;
        if ((P_ri.pDepthAttachment && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) || (P_ri.pStencilAttachment && P_sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
            vk_clrdiag_done(P_att[8].im);
    }
    if (S.ncol > 0 && S.daspect != 0) vk_res_note_scene(S.pass_w, S.pass_h);
    ck_mark(vk_cmd(), 1, S.sh[0] ? S.sh[0]->key : 0, S.sh[1] ? S.sh[1]->key : 0, S.pass_w, S.pass_h);
    if (rp_on()) {
        rpkey k; memset(&k, 0, sizeof k); k.ncol = P_ri.colorAttachmentCount; k.samples = S.samples ? S.samples : 1;
        fbkey fk; memset(&fk, 0, sizeof fk); VkImageView views[9]; VkClearValue cv[9]; uint32_t na = 0;
        for (uint32_t i = 0; i < k.ncol; i++) if (P_ca[i].imageView) {
            k.cfmt[i] = P_att[i].fmt; k.cload[i] = P_ca[i].loadOp; cv[na] = P_ca[i].clearValue; views[na] = P_ca[i].imageView;
            fk.a[na].usage = P_att[i].im->usage; fk.a[na].flags = P_att[i].im->cflags; fk.a[na].w = P_att[i].w; fk.a[na].h = P_att[i].h; fk.a[na].layers = P_att[i].layers;
            fk.a[na].fmt = P_att[i].im->fmt2 ? (uint32_t)P_att[i].im->fmt : P_att[i].fmt; fk.a[na].fmt2 = (uint32_t)P_att[i].im->fmt2; na++; }   // (a format-listed image (DM_VK_UBWC): its whole list, as imageless framebuffers require)
        if (P_ri.pDepthAttachment || P_ri.pStencilAttachment) {
            k.dfmt = P_att[8].fmt; k.dload = P_da.loadOp; k.sload = P_sa.imageView ? P_sa.loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE; k.dstore = P_da.storeOp;
            cv[na] = P_da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? P_da.clearValue : P_sa.clearValue; if (P_sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) cv[na].depthStencil.stencil = P_sa.clearValue.depthStencil.stencil;
            views[na] = P_da.imageView;
            fk.a[na].usage = P_att[8].im->usage; fk.a[na].flags = P_att[8].im->cflags; fk.a[na].w = P_att[8].w; fk.a[na].h = P_att[8].h; fk.a[na].layers = P_att[8].layers; fk.a[na].fmt = P_att[8].fmt; na++; }
        VkRenderPass rp = rp_get(&k);
        fk.rp = rp_compat(k.ncol, k.cfmt, k.dfmt, k.samples); fk.w = S.pass_w; fk.h = S.pass_h;   /* r89: the target's size (the render area may be cut, pass_area) */ fk.layers = P_ri.layerCount; fk.n = na;
        VkFramebuffer fb = rp && fk.rp ? fb_get(&fk) : VK_NULL_HANDLE;
        if (fb) { VkRenderPassAttachmentBeginInfo abi = {VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO, NULL, na, views};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, &abi, rp, fb, P_ri.renderArea, na, cv};
            vkCmdBeginRenderPass(vk_cmd(), &rbi, VK_SUBPASS_CONTENTS_INLINE); S.rp_pass = 1; }
        else if (V.has_dynrender) { vkCmdBeginRendering(vk_cmd(), &P_ri); S.rp_pass = 0; }
        else { VKRED_ONCE(76, "render pass or framebuffer failed without dynamic rendering: pass skipped"); return 0; }   // (still pass_open 2: vk_end_pass drops it)
    } else { vkCmdBeginRendering(vk_cmd(), &P_ri); S.rp_pass = 0; }
    S.pass_open = 1; g_vkst.passes++; g_sub_pass++;
    // the bind cache starts empty in each pass on the Qualcomm driver: it did not keep the state a pass's draws set for the next pass (XC3 drew its lighting black). r129: kept on Turnip,
    // which keeps the bound state for the whole command buffer as Vulkan says (the host's own binds inside a submission, the masked clear and vk_cmd_split, move g_cmd_gen themselves)
    { extern uint64_t g_cmd_gen; if (g_x_passbc > 0 || (g_x_passbc < 0 && !g_vk_turnip)) g_cmd_gen++; }
    if (g_x_tracepass == -2) { g_x_listpasses = 1; VKLOG("--- pass %d: %ux%u, colour formats %d %d, depth format %d", g_sub_pass - 1, S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1], S.dfmt); }
    if (g_x_traceframe[0]) {   // DM_VK_TRACE_FRAME=WxH[:fmt[:fmt]] (live): trace every pass of the next submission whose targets match (a whole effect chain in one log)
        char b[48]; snprintf(b, sizeof b, "%ux%u:%d:%d", S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1]);
        g_x_tracepass = !strncmp(b, g_x_traceframe, strlen(g_x_traceframe)) ? g_sub_pass - 1 : -1; g_x_traceframe_on = 1; }
    if (g_x_tracesize[0] && g_x_tracepass < 0) {   // DM_VK_TRACE_SIZE=WxH[:format[:format]] (live): trace the next pass whose first colour target is that (passes are numbered anew each frame)
        char b[48]; snprintf(b, sizeof b, "%ux%u:%d:%d", S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1]);
        const char *h = strchr(g_x_tracesize, '#'); size_t l = h ? (size_t)(h - g_x_tracesize) : strlen(g_x_tracesize);   // #n: the (n+1)th such pass
        if (!strncmp(b, g_x_tracesize, l)) { if (h && atoi(h + 1) > 0) { snprintf(g_x_tracesize + l, sizeof g_x_tracesize - l, "#%d", atoi(h + 1) - 1); setenv("DM_VK_TRACE_SIZE", g_x_tracesize, 1); }
            else { g_x_tracepass = g_sub_pass - 1; g_x_tracesize[0] = 0; setenv("DM_VK_TRACE_SIZE", "", 1); } } }
    if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) VKLOG("=== traced pass %d: %ux%u, colour formats %d %d, depth format %d", g_x_tracepass, S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1], S.dfmt); g_pass_draws = 0; g_pass_bb[0] = g_pass_bb[1] = INT32_MAX; g_pass_bb[2] = g_pass_bb[3] = INT32_MIN;
    return 1;
}
void vk_ubd_land(VkCommandBuffer cb); int vk_ubd_shadow(uint64_t a, uint64_t n, VkBuffer *buf, VkDeviceSize *off); void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst);
// DM_VK_PASSDUMP=1 (a DM_CTL "env" line; =N waits N - 1 presents first): the next submissions' passes each leave their first colour target in a buffer (up to 48 passes), written as
// DM_ROOT/pass_NN.ppm when the GPU is done (RGBA8 as is, RGBA16F clamped to 0..1, with its NaN / infinite pixel count logged)
// DM_VK_PASSDUMP_SKIP=n (read when a dump starts): leave out each submission's first n passes, to reach a frame's later passes (Xenoblade Chronicles 3's title frame has about 200);
// =WxH: start at the first pass of that size (pass numbers move by tens from frame to frame)
// DM_VK_PASSDUMP_SIZE=WxH[,WxH...] (read when a dump starts): only passes whose first colour target has one of these sizes, over every submission of the frame (no depth),
// to follow one effect's targets when the pass numbers move from frame to frame (Xenoblade Chronicles 3's 384x216 clouds)
// DM_VK_PASSDUMP_FRAMES=N (read when a dump starts): keep dumping for N presents (up to 96 dumps in all), to catch an effect that is wrong in single frames
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; uint32_t w, h; VkFormat f; uint64_t fence; int pass; uint64_t present; int rt; uint64_t k0, k1; int kind, nf; } pdump_t;   // k0 k1 kind: NVN2 diagnostic (the pass's program's first two shader keys; kind 1 the NDSR input)   // rt: r45 colour target number
enum { PD_MAX = 96 };
static pdump_t g_pd[PD_MAX]; static int g_npd, g_pd_state, g_pd_skip, g_pd_frames; static char g_pd_size[128], g_pd_from[32];   // state 0 off, 1 dumping this submission's passes, 2 waiting to write
static uint32_t g_pd_ndsr_w, g_pd_ndsr_h; static int g_pd_ndsr_tick = -1;
static int g_pd_stream, g_pd_serial; static vkimg_t *g_pd_ndsr_out;   // NVN2 diagnostic: DM_VK_PASSDUMP_SIZE=ndsr* streams statistics (vk_pass_dump_poll); the NDSR output image (ndsr_blit)   // NVN2 diagnostic: DM_VK_PASSDUMP_SIZE=ndsr follows the last NDSR input's size (ndsr_blit); the dump present its input was last taken at
static int g_pd_every, g_pd_perframe, g_pd_tick, g_pd_inframe;   // NVN2 diagnostic: DM_VK_PASSDUMP_EVERY=n (only every n-th present of the dump), DM_VK_PASSDUMP_PERFRAME=n (at most n passes a present)
static void pass_dump_depth(void);
static void texdump_flush(void);
static void pass_dump_rt(int ci);
static void pass_dump(void) {
    texdump_flush();
    if (g_pd_state == 1 && g_sub_pass - 1 < g_pd_skip) return;   // (a submission with fewer passes dumps nothing, and the next one is tried)
    if (g_pd_state == 1 && g_pd_from[0]) { char wh[32]; snprintf(wh, sizeof wh, "%ux%u", S.pass_w, S.pass_h); if (strcmp(wh, g_pd_from)) return; g_pd_from[0] = 0; }
    if (!g_pd_size[0]) pass_dump_depth();
    if (g_pd_state != 1 || g_npd >= PD_MAX || !S.ncol || !S.rt_has_col[0]) return;
    vkimg_t *im = vk_tex(&S.rt_col[0]);
    if (im && g_pd_stream) {   // NVN2 diagnostic: =ndsr: targets of the current NDSR input's size (any format), any of 64x64 or smaller (an exposure / luminance chain, unverified) and the NDSR
        // output; =ndsrout: the NDSR output only (passes after the NDSR that draw over it)
        const int o = g_pd_ndsr_out && im == g_pd_ndsr_out;
        if (!(o || (!strcmp(g_pd_size, "ndsr") && ((im->w == g_pd_ndsr_w && im->h == g_pd_ndsr_h) || (im->w <= 64 && im->h <= 64))))) return;
    } else if (im && g_pd_size[0]) { char wh[32]; snprintf(wh, sizeof wh, "%ux%u", im->w, im->h); const char *f = strstr(g_pd_size, wh); size_t l = strlen(wh);
        if (!f || (f != g_pd_size && f[-1] != ',') || (f[l] && f[l] != ',')) return;
        const char *dd = getenv("DM_VK_PASSDUMP_DEPTH"); if (dd && atoi(dd)) pass_dump_depth(); }   // DM_VK_PASSDUMP_DEPTH=1: the size-filtered passes' depth too
    if (g_pd_every > 1 && g_pd_tick % g_pd_every) return;   // (read when a dump starts; the 96 dumps spread over the presents)
    if (g_pd_perframe > 0 && g_pd_inframe >= g_pd_perframe) return;
    g_pd_inframe++;
    pass_dump_rt(0);
    if (g_pd_stream && g_pd_ndsr_out && im == g_pd_ndsr_out && g_npd && g_pd[g_npd - 1].kind == 0) g_pd[g_npd - 1].kind = 4;   // NVN2 diagnostic: a pass that draws over the NDSR output
    { const char *a = getenv("DM_VK_PASSDUMP_ALL"); if (a && atoi(a)) for (int ci = 1; ci < S.ncol && ci < 8; ci++) pass_dump_rt(ci); }   // r45 DM_VK_PASSDUMP_ALL=1: every colour target of the pass
}
static void pass_dump_rt(int ci) {   // r45: colour target ci of the pass (pass_dump)
    if (g_npd >= PD_MAX || !S.rt_has_col[ci]) return;
    vkimg_t *im = vk_tex(&S.rt_col[ci]);
    if (!im || (im->fmt != VK_FORMAT_R8G8B8A8_UNORM && im->fmt != VK_FORMAT_R8G8B8A8_SRGB && im->fmt != VK_FORMAT_R16G16B16A16_SFLOAT && im->fmt != VK_FORMAT_B8G8R8A8_UNORM &&
                                                    im->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 && im->fmt != VK_FORMAT_R16_SFLOAT && im->fmt != VK_FORMAT_R8_UNORM && im->fmt != VK_FORMAT_A2B10G10R10_UNORM_PACK32 && im->fmt != VK_FORMAT_R32G32B32A32_SFLOAT)) return;   // pkm1: RGBA32F too
    const view_t *cv = S.rt_has_cview[ci] ? &S.rt_cview[ci] : NULL;   // the view's level and layer (a cube face of an array, a mip)
    uint32_t lv = cv && cv->set_levels ? cv->base_level : 0, ly = cv && cv->set_layers ? cv->min_layer : 0, w = dm_mip_dim(im->w, lv), h = dm_mip_dim(im->h, lv);
    if (lv >= im->levels || ly >= im->layers) lv = ly = 0, w = im->w, h = im->h;
    uint32_t bpp = im->fmt == VK_FORMAT_R32G32B32A32_SFLOAT ? 16 : im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : im->fmt == VK_FORMAT_R16_SFLOAT ? 2 : im->fmt == VK_FORMAT_R8_UNORM ? 1 : 4; VkDeviceSize n = (VkDeviceSize)w * h * bpp;
    pdump_t *d = &g_pd[g_npd++]; d->rt = 0; d->w = w; d->h = h; d->f = im->fmt; d->pass = g_sub_pass - 1; d->present = g_tex_frame; d->rt = ci;
    { uint8_t k[8]; d->k0 = d->k1 = 0; d->kind = 0; d->nf = im->nvn_format; d->fence = 0;   // NVN2 diagnostic: the shader keys of the program bound last in the pass
      for (unsigned s = 0; s < 2 && S.prog; s++) if (prog_key(S.prog, s, k)) { uint64_t v = 0; for (int q = 0; q < 8; q++) v = v << 8 | k[q]; if (s) d->k1 = v; else d->k0 = v; } }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
}
static void pd_capture_img(vkimg_t *im, int kind) {   // NVN2 diagnostic: level 0, layer 0 of an image into the dump (kind 1: the NDSR input at its dispatch); its statistics are logged when written
    if (g_npd >= PD_MAX || !im || (im->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 && im->fmt != VK_FORMAT_R16G16B16A16_SFLOAT && im->fmt != VK_FORMAT_R8G8B8A8_UNORM && im->fmt != VK_FORMAT_R32G32B32A32_SFLOAT &&
                         im->fmt != VK_FORMAT_R8G8B8A8_SRGB && im->fmt != VK_FORMAT_B8G8R8A8_UNORM && im->fmt != VK_FORMAT_B8G8R8A8_SRGB && im->fmt != VK_FORMAT_A2B10G10R10_UNORM_PACK32)) return;
    const uint32_t w = im->w, h = im->h, bpp = im->fmt == VK_FORMAT_R32G32B32A32_SFLOAT ? 16 : im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4; const VkDeviceSize n = (VkDeviceSize)w * h * bpp;
    pdump_t *d = &g_pd[g_npd++]; memset(d, 0, sizeof *d); d->w = w; d->h = h; d->f = im->fmt; d->pass = g_sub_pass - 1; d->present = g_tex_frame; d->kind = kind; d->nf = im->nvn_format;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
}
void vk_pd_present(vkimg_t *im) {   // NVN2 diagnostic (gfx_vk_present.c mtl_present): at each sampled present of a DM_VK_PASSDUMP_SIZE=ndsr* dump, the image handed to the screen (kind 3)
    if (g_pd_state != 1 || !g_pd_stream || !im || (g_pd_every > 1 && g_pd_tick % g_pd_every)) return;
    void mtl_sub_begin(void); uint64_t mtl_sub_commit(void); const int op = !vk_sub_open(); if (op) mtl_sub_begin();
    pd_capture_img(im, 3); if (op) mtl_sub_commit();
}
static void texraw(const vkimg_t *im, uint32_t lv, uint32_t ly) {   // r44 DM_VK_TEXDUMP of an ASTC texture: the guest's blocks of that level and layer, deswizzled as the upload does, as a .astc file for a CPU decoder
    static const uint8_t bd[14][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    if (!im->pkg_mem || im->fmt < VK_FORMAT_ASTC_4x4_UNORM_BLOCK || im->fmt > VK_FORMAT_ASTC_12x12_SRGB_BLOCK) { VKLOG("texraw: no guest blocks (packaged %d, format %d)", im->packaged, im->fmt); return; }
    int k = (im->fmt - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) / 2; uint32_t w = dm_mip_dim(im->w, lv), h = dm_mip_dim(im->h, lv), bx = (w + bd[k][0] - 1) / bd[k][0], by = (h + bd[k][1] - 1) / bd[k][1];
    size_t pitch = (size_t)bx * 16; uint8_t *buf = malloc(pitch * by); if (!buf) return;
    if (nvn_deswizzle(&im->pkg_d, lv, ly, im->pkg_mem, buf, pitch)) { VKLOG("texraw: deswizzle refused"); free(buf); return; }
    const char *root = getenv("DM_ROOT"); char path[1024]; snprintf(path, sizeof path, "%s/texraw_L%02u_M%u.astc", root ? root : ".", ly, lv);
    uint8_t hd[16] = {0x13, 0xab, 0xa1, 0x5c, bd[k][0], bd[k][1], 1, (uint8_t)w, (uint8_t)(w >> 8), (uint8_t)(w >> 16), (uint8_t)h, (uint8_t)(h >> 8), (uint8_t)(h >> 16), 1, 0, 0};
    FILE *f = fopen(path, "wb"); if (f) { fwrite(hd, 1, 16, f); fwrite(buf, 1, pitch * by, f); fclose(f); }
    VKLOG("texraw: layer %u level %u %ux%u, %ux%u blocks (%s) → %s", ly, lv, w, h, bd[k][0], bd[k][1], im->fmt & 1 ? "UNORM" : "sRGB", path); free(buf);
}
static void texdump_flush(void) {   // DM_VK_TEXDUMP: outside a render pass (pass_dump runs after its end)
    vkimg_t *im = g_td_im; if (!im || g_pd_state != 1) return; g_td_im = NULL; g_td_done = 1;
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, im->fmt, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) { VKLOG("texdump: format %d cannot be blitted", im->fmt); return; }
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    const char *le = getenv("DM_VK_TEXDUMP_LAYER"), *ve = getenv("DM_VK_TEXDUMP_LEVEL"); uint32_t l0 = le ? (uint32_t)atoi(le) : 0, lv = ve ? (uint32_t)atoi(ve) : 0;   // r44: first layer, level
    if (lv >= im->levels) lv = im->levels - 1; uint32_t tw = dm_mip_dim(im->w, lv), th = dm_mip_dim(im->h, lv);
    for (uint32_t ly = l0; ly < im->layers && ly < l0 + 6 && g_npd < PD_MAX; ly++) {
        texraw(im, lv, ly);
        VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, {tw, th, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
        VkImage ti; VKCHK(vkCreateImage(V.dev, &ic, NULL, &ti)); VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, ti, &rq);
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VkDeviceMemory tm; VKCHK(vkAllocateMemory(V.dev, &ma, NULL, &tm)); VKCHK(vkBindImageMemory(V.dev, ti, tm, 0));
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ti, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        VkImageBlit r = {{VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {{0, 0, 0}, {(int32_t)tw, (int32_t)th, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)tw, (int32_t)th, 1}}};
        vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, ti, VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST); vk_img_barrier_all(cb);
        pdump_t *d = &g_pd[g_npd++]; d->rt = 0; d->w = tw; d->h = th; d->f = VK_FORMAT_R16G16B16A16_SFLOAT; d->pass = -100 - (int)(ly - l0); d->present = g_tex_frame;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)tw * th * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
        VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {tw, th, 1}};
        vkCmdCopyImageToBuffer(cb, ti, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
        vk_defer_free_image(ti, tm);
    }
    VKLOG("texdump: %ux%u fmt %d layers %u levels %u at pool %#llx+%#llx, level %u layers from %u: dumps with pass -100 - (layer - first)", im->w, im->h, im->fmt, im->layers, im->levels, (unsigned long long)im->pool, (unsigned long long)im->off, lv, l0);
}
static void pass_dump_depth(void) {   // the pass's depth (D24S8 / D32 / D16) as a pdump_t with f = the depth format; written as a grayscale stretched between its min and max
    if (g_pd_state != 1 || g_npd >= PD_MAX || !S.rt_has_dep) return;
    vkimg_t *im = vk_tex(&S.rt_dep); if (!im || !(im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) return;
    uint32_t bpp = im->fmt == VK_FORMAT_D16_UNORM ? 2 : 4; VkDeviceSize n = (VkDeviceSize)im->w * im->h * bpp;
    pdump_t *d = &g_pd[g_npd++]; d->rt = 0; d->w = im->w; d->h = im->h; d->f = im->fmt; d->pass = g_sub_pass - 1; d->present = g_tex_frame;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {im->w, im->h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
}
static inline float half2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, f;
    if (!e) { if (!m) f = s; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = s | ((e + 112) << 23) | (m << 13); } } else if (e == 31) f = s | 0x7f800000 | (m << 13); else f = s | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r; }
// r37 DM_VK_EXPO_LOG=N (live, 0 = off): every N presents, the first colour target of each 1x1 pass of the next frame (up to 8: the auto-exposure results) is copied
// and logged 10 presents later as "expo:" lines (values as floats)
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; VkFormat f; int pass; uint32_t lv; uint64_t present; } expo_t;
static expo_t g_ex[8]; static int g_nex, g_ex_state; static uint64_t g_ex_at;
static void expo_grab(void) {
    if (g_ex_state != 1 || g_nex >= 8 || S.pass_w != 1 || S.pass_h != 1 || !S.ncol || !S.rt_has_col[0]) return;
    vkimg_t *im = vk_tex(&S.rt_col[0]); if (!im) return;
    uint32_t bpp = im->fmt == VK_FORMAT_R32G32B32A32_SFLOAT ? 16 : im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : im->fmt == VK_FORMAT_R16_SFLOAT ? 2 :
                   im->fmt == VK_FORMAT_R32_SFLOAT || im->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || im->fmt == VK_FORMAT_R8G8B8A8_UNORM || im->fmt == VK_FORMAT_R16G16_SFLOAT ? 4 : 0;
    if (!bpp) { VKLOG("expo: present %llu pass %d: format %d not decoded", (unsigned long long)g_tex_frame, g_sub_pass - 1, im->fmt); return; }
    const view_t *cv = S.rt_has_cview[0] ? &S.rt_cview[0] : NULL;
    uint32_t lv = cv && cv->set_levels ? cv->base_level : 0, ly = cv && cv->set_layers ? cv->min_layer : 0;
    if (lv >= im->levels || ly >= im->layers) lv = ly = 0;
    expo_t *e = &g_ex[g_nex++]; e->f = im->fmt; e->pass = g_sub_pass - 1; e->lv = lv; e->present = g_tex_frame;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &e->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, e->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &e->m)); VKCHK(vkBindBufferMemory(V.dev, e->b, e->m, 0)); VKCHK(vkMapMemory(V.dev, e->m, 0, VK_WHOLE_SIZE, 0, &e->p)); memset(e->p, 0, 16);
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {0, 0, 0}, {1, 1, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, e->b, 1, &c); vk_img_barrier_all(cb);
}
static void expo_poll(void) {
    static long env_gen = -1; static int every;
    if (env_gen != dm_env_gen) { env_gen = dm_env_gen; every = dm_env_int("DM_VK_EXPO_LOG", 0); }
    if (g_ex_state == 0) { if (every > 0 && g_tex_frame % (uint64_t)every == 0) g_ex_state = 1, g_nex = 0; return; }
    if (g_ex_state == 1) { g_ex_state = 2; g_ex_at = g_tex_frame + 10; return; }
    if (g_tex_frame < g_ex_at) return;
    VKLOG("expo: present %llu: %d 1x1 passes", (unsigned long long)(g_nex ? g_ex[0].present : g_tex_frame), g_nex);
    for (int i = 0; i < g_nex; i++) {
        expo_t *e = &g_ex[i]; const uint8_t *b = e->p; float v[4] = {0}; int nv = 4;
        if (e->f == VK_FORMAT_R32G32B32A32_SFLOAT) memcpy(v, b, 16);
        else if (e->f == VK_FORMAT_R16G16B16A16_SFLOAT) { for (int c = 0; c < 4; c++) { uint16_t h; memcpy(&h, b + 2 * c, 2); v[c] = half2f(h); } }
        else if (e->f == VK_FORMAT_R16G16_SFLOAT) { for (int c = 0; c < 2; c++) { uint16_t h; memcpy(&h, b + 2 * c, 2); v[c] = half2f(h); } nv = 2; }
        else if (e->f == VK_FORMAT_R16_SFLOAT) { uint16_t h; memcpy(&h, b, 2); v[0] = half2f(h); nv = 1; }
        else if (e->f == VK_FORMAT_R32_SFLOAT) { memcpy(v, b, 4); nv = 1; }
        else if (e->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32) { uint32_t w; memcpy(&w, b, 4); v[0] = half2f((uint16_t)((w & 0x7ff) << 4)); v[1] = half2f((uint16_t)((w >> 11 & 0x7ff) << 4)); v[2] = half2f((uint16_t)((w >> 22 & 0x3ff) << 5)); nv = 3; }
        else { for (int c = 0; c < 4; c++) v[c] = b[c] / 255.f; }
        VKLOG("expo:   pass %d level %u format %d: %.6g %.6g %.6g %.6g (%d values)", e->pass, e->lv, e->f, v[0], v[1], v[2], v[3], nv);
        vkDestroyBuffer(V.dev, e->b, NULL); vkFreeMemory(V.dev, e->m, NULL);
    }
    g_nex = 0; g_ex_state = 0;
}
// r41 DM_VK_IND_LOG=N (live, 0 = off): every N presents, the indexed indirect draws of the next frame (up to 16; DM_VK_IND_KEY=<vertex key> only those) have their
// arguments and index data copied at the end of their pass and logged 10 presents later as "ind:" lines. Donkey Kong Bananza: does the triangle list the terrain
// geometry shader 5d537f76 appends (read by the colour pass d6614139) hold each triangle once, three times (Turnip runs a geometry shader once per output vertex), or garbage?
typedef struct { VkBuffer ab, ib; VkDeviceSize ao, io; uint32_t isz, win, pass; uint64_t key, gind, gib; VkBuffer b; VkDeviceMemory m; void *p; } ind_t;
static ind_t g_in[256]; static int g_nin, g_in_copied, g_in_state; static uint64_t g_in_at, g_in_present;
static uint64_t ind_want_key(void) {
    static long env_gen = -1; static uint64_t want;
    if (env_gen != dm_env_gen) { env_gen = dm_env_gen; const char *k = getenv("DM_VK_IND_KEY"); want = k ? strtoull(k, NULL, 16) : 0; }
    return want;
}
static void ind_note(const p_draw_idx *d, uint32_t isz) {
    uint64_t vkey = S.sh[0] ? S.sh[0]->key : 0;   // (SnapRYU Eden mode: the program's first key when the vertex stage has no vkshader)
    if (!vkey && S.prog) { uint8_t k8[8]; if (prog_key(S.prog, 0, k8)) for (int i = 0; i < 8; i++) vkey = vkey << 8 | k8[i]; }
    if (g_in_state != 1 || g_nin >= 256 || !vkey) return;
    uint64_t want = ind_want_key(); if (want && vkey != want) return;
    ind_t *e = &g_in[g_nin]; memset(e, 0, sizeof *e);
    if (!vk_buf_at(d->ind, 20, &e->ab, &e->ao)) return;
    static const uint32_t wins[] = {65536, 16384, 4096, 1024}; for (int i = 0; i < 4 && !e->win && g_nin < 16; i++) if (vk_buf_at(d->ibuf, wins[i], &e->ib, &e->io)) e->win = wins[i];
    if (!e->win && g_nin < 16) return;
    e->isz = isz; e->pass = (uint32_t)(g_sub_pass - 1); e->key = vkey; e->gind = d->ind; e->gib = d->ibuf; g_nin++;
}
// r144 (diagnostic): with DM_VK_IND_LOG the indirect quads (r62 ixc) are noted too (isz 0): the game's record {count, instances, first, base instance} and the
// converted VkDrawIndexedIndirectCommand are copied at the pass end like the indexed ones and logged as "r144:" lines (Hyrule Warriors: Age of Imprisonment's lamp
// glows: their indirect quad passes change no pixel; record count 0 = the effect compute, nonzero = the conversion or the draw)
static void r144_note(uint64_t ind, VkBuffer ob, VkDeviceSize oo, int ok) {
    if (g_in_state != 1 || g_nin >= 256 || !S.sh[0]) return;
    uint64_t want = ind_want_key(); if (want && S.sh[0]->key != want) return;
    ind_t *e = &g_in[g_nin]; memset(e, 0, sizeof *e);
    if (!vk_buf_at(ind, 20, &e->ab, &e->ao) && !vk_buf_at(ind, 16, &e->ab, &e->ao)) return;
    e->ib = ob; e->io = oo; e->win = 20; e->isz = 0; e->pass = (uint32_t)(g_sub_pass - 1); e->key = S.sh[0]->key; e->gind = ind; e->gib = (uint64_t)ok; g_nin++;
}
static void ind_grab(void) {   // vk_end_pass: copy what this pass's noted draws read (outside the pass, after a full barrier)
    if (g_in_state != 1 || g_in_copied >= g_nin) return;
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    for (; g_in_copied < g_nin; g_in_copied++) { ind_t *e = &g_in[g_in_copied];
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 32 + e->win, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &e->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, e->b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &e->m)); VKCHK(vkBindBufferMemory(V.dev, e->b, e->m, 0)); VKCHK(vkMapMemory(V.dev, e->m, 0, VK_WHOLE_SIZE, 0, &e->p)); memset(e->p, 0xee, 32 + e->win);
        VkBufferCopy c0 = {e->ao, 0, 20}, c1 = {e->io, 32, e->win};
        vkCmdCopyBuffer(cb, e->ab, e->b, 1, &c0); if (e->win) vkCmdCopyBuffer(cb, e->ib, e->b, 1, &c1); }
    vk_img_barrier_all(cb);
}
static int ind_cmp(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static void ind_poll(void) {
    static long env_gen = -1; static int every;
    if (env_gen != dm_env_gen) { env_gen = dm_env_gen; every = dm_env_int("DM_VK_IND_LOG", 0); }
    if (g_in_state == 0) { if (every > 0 && g_tex_frame % (uint64_t)every == 0) g_in_state = 1, g_nin = g_in_copied = 0, g_in_present = g_tex_frame; return; }
    if (g_in_state == 1) { g_in_state = 2; g_in_at = g_tex_frame + 10; return; }
    if (g_tex_frame < g_in_at) return;
    VKLOG("ind: present %llu: %d indexed indirect draws (%d copied)", (unsigned long long)g_in_present, g_nin, g_in_copied);
    uint32_t cmax = 0, cbig = 0; char cl[700]; int cn = 0;
    for (int i = 0; i < g_in_copied; i++) {
        ind_t *e = &g_in[i]; const uint32_t *a = e->p; const uint8_t *ix = (const uint8_t *)e->p + 32;
        if (a[0] > cmax) cmax = a[0]; if (a[0] > 7520) cbig++;
        cn += snprintf(cl + cn, sizeof cl - cn, " %u", a[0]); if (cn > 600 || i + 1 == g_in_copied) { VKLOG("ind: counts to draw %d:%s", i, cl); cn = 0; }
        if (!e->isz) { const uint32_t *o = (const uint32_t *)((const uint8_t *)e->p + 32);   // r144: an indirect quad
            VKLOG("r144: pass %u vertex %016llx quad record at %#llx: count %u instances %u first %u base instance %u -> indexed count %u instances %u first index %u vertex offset %d first instance %u%s",
                  e->pass, (unsigned long long)e->key, (unsigned long long)e->gind, a[0], a[1], a[2], a[3], o[0], o[1], o[2], (int32_t)o[3], o[4], e->gib ? "" : " (draw not allowed)");
            vkDestroyBuffer(V.dev, e->b, NULL); vkFreeMemory(V.dev, e->m, NULL); continue; }
        if (!e->win) { vkDestroyBuffer(V.dev, e->b, NULL); vkFreeMemory(V.dev, e->m, NULL); continue; }
        uint32_t cnt = a[0], inst = a[1], first = a[2], fin = a[4]; int32_t vo = (int32_t)a[3];
        VKLOG("ind:   pass %u vertex %016llx args at %#llx: count %u instances %u first %u vertex offset %d first instance %u; index buffer %#llx (%u-byte indices)",
              e->pass, (unsigned long long)e->key, (unsigned long long)e->gind, cnt, inst, first, vo, fin, (unsigned long long)e->gib, e->isz);
        uint64_t avail = e->win / e->isz; uint64_t n = cnt; if ((uint64_t)first >= avail) n = 0; else if (first + n > avail) n = avail - first;
        uint32_t ntri = (uint32_t)(n / 3), mx = 0, zero = 0, ee = 0; uint64_t *t = ntri ? malloc(sizeof *t * ntri) : NULL; char s[600]; int k = 0;
        for (uint32_t q = 0; q < ntri; q++) { uint32_t v[3];
            for (int c = 0; c < 3; c++) { uint64_t j = first + (uint64_t)q * 3 + c; v[c] = e->isz == 1 ? ix[j] : e->isz == 2 ? ((const uint16_t *)ix)[j] : ((const uint32_t *)ix)[j]; if (v[c] > mx) mx = v[c]; }
            if (!v[0] && !v[1] && !v[2]) zero++; if (v[0] == 0xeeee || v[0] == 0xeeeeeeee) ee++;
            uint32_t a0 = v[0] < v[1] ? v[0] : v[1], a1 = v[0] < v[1] ? v[1] : v[0], a2 = v[2]; if (a2 < a0) { uint32_t x = a0; a0 = a2; a2 = a1; a1 = x; } else if (a2 < a1) { uint32_t x = a1; a1 = a2; a2 = x; }
            t[q] = (uint64_t)a0 << 42 | (uint64_t)a1 << 21 | a2;
            if (q < 12) k += snprintf(s + k, sizeof s - k, " %u,%u,%u", v[0], v[1], v[2]); }
        uint32_t uniq = 0, x1 = 0, x2 = 0, x3 = 0, xm = 0;
        if (t) { qsort(t, ntri, sizeof *t, ind_cmp); for (uint32_t q = 0; q < ntri;) { uint32_t r = q; while (r < ntri && t[r] == t[q]) r++; uniq++; uint32_t m = r - q; if (m == 1) x1++; else if (m == 2) x2++; else if (m == 3) x3++; else xm++; q = r; } free(t); }
        VKLOG("ind:     %u of %u indices in the window; %u triangles, %u distinct (once %u, twice %u, three times %u, more %u), all-zero %u, unwritten %u, max index %u; first:%s",
              (unsigned)n, cnt, ntri, uniq, x1, x2, x3, xm, zero, ee, mx, s);
        vkDestroyBuffer(V.dev, e->b, NULL); vkFreeMemory(V.dev, e->m, NULL);
    }
    VKLOG("ind: largest count %u, %u draws above 7520 indices", cmax, cbig);
    g_nin = g_in_copied = 0; g_in_state = 0;
}
static void pd_stats(int i, const pdump_t *d) {   // NVN2 diagnostic: per channel min / max / mean (finite values) and NaN / Inf counts of a colour dump, into the log
    const size_t np = (size_t)d->w * d->h; int nc = 4; double mn[4], mx[4], sum[4]; uint64_t nan = 0, inf = 0, cnt[4] = {0, 0, 0, 0};
    for (int c = 0; c < 4; c++) { mn[c] = 1e30; mx[c] = -1e30; sum[c] = 0; }
    if (d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32) nc = 3; else if (d->f == VK_FORMAT_R16_SFLOAT || d->f == VK_FORMAT_R8_UNORM) nc = 1;
    for (size_t k = 0; k < np; k++) { float v[4] = {0, 0, 0, 0};
        switch (d->f) {
        case VK_FORMAT_R32G32B32A32_SFLOAT: memcpy(v, (const float *)d->p + 4 * k, 16); break;
        case VK_FORMAT_R16G16B16A16_SFLOAT: { const uint16_t *p = (const uint16_t *)d->p + 4 * k; for (int c = 0; c < 4; c++) v[c] = half2f(p[c]); } break;
        case VK_FORMAT_R16_SFLOAT: v[0] = half2f(((const uint16_t *)d->p)[k]); break;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: { const uint32_t w = ((const uint32_t *)d->p)[k];   // 11-bit and 10-bit floats as halves (an all-ones exponent stays Inf / NaN)
            v[0] = half2f((uint16_t)((w & 0x7ff) << 4)); v[1] = half2f((uint16_t)((w >> 11 & 0x7ff) << 4)); v[2] = half2f((uint16_t)((w >> 22 & 0x3ff) << 5)); } break;
        case VK_FORMAT_R8_UNORM: v[0] = ((const uint8_t *)d->p)[k] / 255.f; break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: { const uint32_t w = ((const uint32_t *)d->p)[k]; for (int c = 0; c < 3; c++) v[c] = (float)(w >> (10 * c) & 0x3ff) / 1023.f; v[3] = (float)(w >> 30) / 3.f; } break;
        default: { const uint8_t *p = (const uint8_t *)d->p + 4 * k; for (int c = 0; c < 4; c++) v[c] = p[c] / 255.f; } break;   // RGBA8 / BGRA8, channels as stored
        }
        for (int c = 0; c < nc; c++) { const float x = v[c]; if (x != x) { nan++; continue; } if (isinf(x)) { inf++; continue; } if (x < mn[c]) mn[c] = x; if (x > mx[c]) mx[c] = x; sum[c] += x; cnt[c]++; } }
    char s[256]; int p = 0; s[0] = 0;
    for (int c = 0; c < nc; c++) p += snprintf(s + p, sizeof s - (size_t)p, " ch%d %.4g/%.4g/%.4g", c, cnt[c] ? mn[c] : 0, cnt[c] ? mx[c] : 0, cnt[c] ? sum[c] / (double)cnt[c] : 0);
    VKLOG("pass dump %02d stats: %s, present %llu pass %d colour %d, %ux%u vk format %d nvn %#x, shaders %016llx %016llx; min/max/mean%s; NaN %llu, Inf %llu", i, d->kind == 1 ? "NDSR input" : d->kind == 2 ? "NDSR output after the blit / GSR1" : d->kind == 3 ? "present source" : d->kind == 4 ? "pass over the NDSR output" : "pass target",
          (unsigned long long)d->present, d->pass, d->rt, d->w, d->h, d->f, (unsigned)d->nf, (unsigned long long)d->k0, (unsigned long long)d->k1, s, (unsigned long long)nan, (unsigned long long)inf);
}
void vk_pass_dump_poll(uint64_t done_fence) {   // gfx_vk_present.c, every present: start on the switch, write once the GPU finished
    expo_poll(); ind_poll();
    static long pd_gen = -1; static int pd_req;
    if (pd_gen != dm_env_gen) { pd_gen = dm_env_gen; pd_req = dm_env_int("DM_VK_PASSDUMP", 0); }
    if (g_pd_state == 0 && !pd_req) return;
    if (g_pd_state == 0 && pd_req > 1) { char n[16]; snprintf(n, sizeof n, "%d", pd_req - 1); setenv("DM_VK_PASSDUMP", n, 1); return; }   // =N: the frame after N - 1 more presents
    if (g_pd_state == 0 && pd_req) { const char *sk = getenv("DM_VK_PASSDUMP_SKIP"); g_pd_skip = sk && !strchr(sk, 'x') ? atoi(sk) : 0;
        snprintf(g_pd_from, sizeof g_pd_from, "%s", sk && strchr(sk, 'x') ? sk : "");
        const char *sz = getenv("DM_VK_PASSDUMP_SIZE"); snprintf(g_pd_size, sizeof g_pd_size, "%s", sz && strcmp(sz, "0") ? sz : "");
        { const char *td = getenv("DM_VK_TEXDUMP"); const char *pl = td ? strchr(td, '+') : NULL; g_td_pool = pl ? strtoull(td, NULL, 16) : 0; g_td_off = pl ? strtoll(pl + 1, NULL, 16) : -1; g_td_im = NULL; g_td_done = 0; }
        const char *fr = getenv("DM_VK_PASSDUMP_FRAMES"); g_pd_frames = fr && atoi(fr) > 1 ? atoi(fr) : 1;
        { const char *ev = getenv("DM_VK_PASSDUMP_EVERY"), *pf = getenv("DM_VK_PASSDUMP_PERFRAME"); g_pd_every = ev ? atoi(ev) : 0; g_pd_perframe = pf ? atoi(pf) : 0; g_pd_tick = g_pd_inframe = 0;
          g_pd_stream = !strncmp(g_pd_size, "ndsr", 4); g_pd_serial = 0; }
        g_pd_state = 1; g_npd = 0; setenv("DM_VK_PASSDUMP", "0", 1); VKLOG("pass dump: the next submission's passes from pass %d", g_pd_skip); return; }
    if (g_pd_state == 1) { g_pd_tick++; g_pd_inframe = 0; }   // NVN2 diagnostic (DM_VK_PASSDUMP_EVERY / _PERFRAME)
    if ((g_pd_state == 1 || g_pd_state == 3) && g_pd_stream) {   // NVN2 diagnostic (DM_VK_PASSDUMP_SIZE=ndsr*): each dump's statistics as soon as its GPU work is done, its buffer freed: no ppm,
        // no 96-dump window (Donkey Kong Bananza 11-16: the window ended before the black and the end-of-window writing stalled a frame 1.8 s); FRAMES presents or until the close
        int k = 0; const uint64_t lf = mtl_last_fence() + 1;
        for (int i = 0; i < g_npd; i++) { pdump_t *d = &g_pd[i];
            if (d->fence && done_fence >= d->fence) { pd_stats(g_pd_serial++, d); vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); continue; }
            if (!d->fence) d->fence = lf;
            if (k != i) g_pd[k] = *d;
            k++; }
        g_npd = k;
        if (g_pd_state == 1 && --g_pd_frames <= 0) { g_pd_state = 3; VKLOG("pass dump: the window ends (%d dumps so far)", g_pd_serial); }
        if (g_pd_state == 3 && !g_npd) { g_pd_state = 0; VKLOG("pass dump: done, %d dumps", g_pd_serial); }
        return;
    }
    if (g_pd_state == 1 && g_npd && --g_pd_frames > 0 && g_npd < PD_MAX - 8) return;   // DM_VK_PASSDUMP_FRAMES=N: N presents in a row (with DM_VK_PASSDUMP_SIZE)
    if (g_pd_state == 1 && g_npd) { g_pd_state = 2; for (int i = 0; i < g_npd; i++) g_pd[i].fence = mtl_last_fence() + 1; return; }
    if (g_pd_state != 2 || !g_npd || done_fence < g_pd[g_npd - 1].fence) return;
    const char *root = getenv("DM_ROOT");
    for (int i = 0; i < g_npd; i++) {
        pdump_t *d = &g_pd[i]; char path[1024]; snprintf(path, sizeof path, "%s/pass_%02d.ppm", root ? root : ".", i);
        VKLOG("pass dump %02d is the submission's pass %d colour target %d (present %llu)", i, d->pass, d->rt, (unsigned long long)d->present);
        FILE *f = fopen(path, "wb"); if (!f) continue; fprintf(f, "P6\n%u %u\n255\n", d->w, d->h);
        uint8_t *row = malloc((size_t)d->w * 3); uint64_t bad = 0; float mx = 0, mn = 0;
        if (d->f == VK_FORMAT_D24_UNORM_S8_UINT || d->f == VK_FORMAT_D32_SFLOAT || d->f == VK_FORMAT_D32_SFLOAT_S8_UINT || d->f == VK_FORMAT_D16_UNORM || d->f == VK_FORMAT_X8_D24_UNORM_PACK32) {
            size_t np = (size_t)d->w * d->h; float lo = 1e30f, hi = -1e30f; float *v = malloc(np * sizeof *v);
            for (size_t k = 0; k < np; k++) { float x;
                if (d->f == VK_FORMAT_D16_UNORM) x = ((const uint16_t *)d->p)[k] / 65535.f;
                else if (d->f == VK_FORMAT_D32_SFLOAT || d->f == VK_FORMAT_D32_SFLOAT_S8_UINT) memcpy(&x, (const uint8_t *)d->p + 4 * k, 4);
                else x = (((const uint32_t *)d->p)[k] & 0xffffff) / 16777215.f;
                v[k] = x; if (x < lo) lo = x; if (x > hi) hi = x; }
            for (uint32_t y = 0; y < d->h; y++) { for (uint32_t x = 0; x < d->w; x++) { float t = hi > lo ? (v[(size_t)y * d->w + x] - lo) / (hi - lo) : 0; row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = (uint8_t)(t * 255); } fwrite(row, 1, (size_t)d->w * 3, f); }
            { char rp[1100]; snprintf(rp, sizeof rp, "%s.f32", path); FILE *rf = fopen(rp, "wb"); if (rf) { fwrite(v, sizeof *v, np, rf); fclose(rf); } }   // the values themselves
            free(v); free(row); fclose(f); VKLOG("pass dump %02d: depth %ux%u format %d, values %.6f .. %.9g → %s", i, d->w, d->h, d->f, lo, hi, path);
            vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); continue;
        }
        pd_stats(i, d);   // NVN2 diagnostic
        for (uint32_t y = 0; y < d->h; y++) { for (uint32_t x = 0; x < d->w; x++) {
            if (d->f == VK_FORMAT_R32G32B32A32_SFLOAT) { const float *p = (const float *)d->p + ((size_t)y * d->w + x) * 4;   // pkm1
                for (int c = 0; c < 3; c++) { float v = p[c]; if (v != v || v > 3e38f || v < -3e38f) { bad++; v = 1; } if (v > mx) mx = v; if (v < mn) mn = v; row[3 * x + c] = (uint8_t)(v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + .5f); } }
            else if (d->f == VK_FORMAT_R16G16B16A16_SFLOAT || d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || d->f == VK_FORMAT_R16_SFLOAT) { float v3[3];
                if (d->f == VK_FORMAT_R16G16B16A16_SFLOAT) { const uint16_t *p = (const uint16_t *)d->p + ((size_t)y * d->w + x) * 4; for (int c = 0; c < 3; c++) v3[c] = half2f(p[c]); }
                else if (d->f == VK_FORMAT_R16_SFLOAT) v3[0] = v3[1] = v3[2] = half2f(((const uint16_t *)d->p)[(size_t)y * d->w + x]);
                else { uint32_t w = ((const uint32_t *)d->p)[(size_t)y * d->w + x];   // 11-bit and 10-bit floats: a half's exponent and top mantissa bits
                    v3[0] = half2f((uint16_t)((w & 0x7ff) << 4)); v3[1] = half2f((uint16_t)((w >> 11 & 0x7ff) << 4)); v3[2] = half2f((uint16_t)((w >> 22 & 0x3ff) << 5)); }
                for (int c = 0; c < 3; c++) { float v = v3[c]; if (v != v || v > 65000.f || v < -65000.f) { bad++; v = 1; } if (v > mx) mx = v; if (v < mn) mn = v; row[3 * x + c] = (uint8_t)(v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + .5f); } }
            else if (d->f == VK_FORMAT_R8_UNORM) row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = ((const uint8_t *)d->p)[(size_t)y * d->w + x];
            else if (d->f == VK_FORMAT_A2B10G10R10_UNORM_PACK32) { uint32_t w = ((const uint32_t *)d->p)[(size_t)y * d->w + x]; for (int c = 0; c < 3; c++) row[3 * x + c] = (uint8_t)((w >> (10 * c) & 0x3ff) >> 2); }
            else { const uint8_t *p = (const uint8_t *)d->p + ((size_t)y * d->w + x) * 4; int bgr = d->f == VK_FORMAT_B8G8R8A8_UNORM; row[3 * x] = p[bgr ? 2 : 0]; row[3 * x + 1] = p[1]; row[3 * x + 2] = p[bgr ? 0 : 2]; } }
            fwrite(row, 1, (size_t)d->w * 3, f); }
        free(row); fclose(f);
        { const char *rw = getenv("DM_VK_PASSDUMP_RAW"); if (rw && atoi(rw)) {   // r45 DM_VK_PASSDUMP_RAW=1: the texels as copied (.raw next to the .ppm), for values the 8-bit image clamps
            size_t bpp = d->f == VK_FORMAT_R32G32B32A32_SFLOAT ? 16 : d->f == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : d->f == VK_FORMAT_R16_SFLOAT ? 2 : d->f == VK_FORMAT_R8_UNORM ? 1 : 4;
            char rp[1100]; snprintf(rp, sizeof rp, "%s.raw", path); FILE *rf = fopen(rp, "wb"); if (rf) { fwrite(d->p, 1, (size_t)d->w * d->h * bpp, rf); fclose(rf); } } }
        VKLOG("pass dump %02d: %ux%u format %d → %s%s", i, d->w, d->h, d->f, path, d->f == VK_FORMAT_R16G16B16A16_SFLOAT ? "" : "");
        if (d->f == VK_FORMAT_R32G32B32A32_SFLOAT && (size_t)d->w * d->h <= 16) for (uint32_t k = 0; k < d->w * d->h; k++) { const float *p = (const float *)d->p + 4 * (size_t)k;   // pkm1
            VKLOG("pkm1: pixel %u of pass dump %02d (pass %d): %.9g %.9g %.9g %.9g", k, i, d->pass, p[0], p[1], p[2], p[3]); }
        if (d->f == VK_FORMAT_R32G32B32A32_SFLOAT || d->f == VK_FORMAT_R16G16B16A16_SFLOAT || d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || d->f == VK_FORMAT_R16_SFLOAT) VKLOG("   NaN/inf channels %llu, finite values %.3f .. %.3f", (unsigned long long)bad, mn, mx);
        vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL);
    }
    g_npd = 0; g_pd_state = 0;
}
// DM_VK_CRUMBS=1 (start-up), for a device lost (a GPU hang): every pass end and dispatch writes {submission, pass} into host-visible memory after a full barrier, and the host
// keeps the shaders each pass drew with; when the device is lost (vk_crumbs_report), the last work the GPU finished and the passes after it are logged
static int g_crumbs = -1; static VkBuffer g_crumb_buf; static volatile uint32_t *g_crumb;
typedef struct {
    uint32_t sub, w, h, cfmt, dfmt, draws;
    int pass, n, mesh, ncol;
    uint64_t k[8][3], ind[8], mcnt[8];
    int32_t cnt[8], fst[8];
} crumb_t;
static crumb_t g_cring[512]; static unsigned g_cn;
static int crumbs_on(void) {
    if (g_crumbs < 0) { const char *e = getenv("DM_VK_CRUMBS"); g_crumbs = e ? atoi(e) : 0;
        if (g_crumbs) { VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &g_crumb_buf)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_crumb_buf, &rq);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
            VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, g_crumb_buf, m, 0)); void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); g_crumb = p; g_crumb[0] = 0; g_crumb[1] = 0; } }
    return g_crumbs;
}
static crumb_t *crumb_cur(void) { crumb_t *c = &g_cring[(g_cn ? g_cn - 1 : 0) % 512]; uint32_t sub = (uint32_t)mtl_last_fence() + 1;
    if (!g_cn || c->sub != sub || c->pass < 0 || c->pass != g_sub_pass - 1) { c = &g_cring[g_cn++ % 512]; memset(c, 0, sizeof *c); c->sub = sub; c->pass = g_sub_pass - 1; }
    c->w = S.pass_w; c->h = S.pass_h; c->ncol = S.ncol; c->cfmt = (uint32_t)S.cfmt[0]; c->dfmt = (uint32_t)S.dfmt; c->mesh = g_pass_mesh; c->draws++;
    return c; }
static void crumb_draw_ex(uint64_t a, uint64_t b, uint64_t c3, int32_t cnt, int32_t fst, uint64_t ind, uint64_t mcnt) {
    if (!crumbs_on()) return;
    crumb_t *c = crumb_cur();
    for (int i = 0; i < c->n; i++) if (c->k[i][0] == a && c->k[i][1] == b && c->k[i][2] == c3) return;
    if (c->n < 8) {
        c->k[c->n][0] = a; c->k[c->n][1] = b; c->k[c->n][2] = c3;
        c->cnt[c->n] = cnt; c->fst[c->n] = fst; c->ind[c->n] = ind; c->mcnt[c->n] = mcnt;
        c->n++;
    }
}
static void crumb_draw(uint64_t a, uint64_t b, uint64_t c3) { crumb_draw_ex(a, b, c3, 0, 0, 0, 0); }
static void crumb_mark(int dispatch) { if (!crumbs_on()) return; VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    vkCmdFillBuffer(cb, g_crumb_buf, 0, 4, ((uint32_t)(mtl_last_fence() + 1) & 0xffff) << 16 | (dispatch ? 0x8000u : 0) | ((uint32_t)(g_sub_pass - 1) & 0x7fff));
    vkCmdFillBuffer(cb, g_crumb_buf, 4, 4, g_cn); }
static struct { uint64_t lo, hi, key; } g_cwr[256]; static unsigned g_cwr_n;
static void crumb_writer(uint64_t a, uint64_t n, uint64_t key) {
    if (!crumbs_on()) return;
    g_cwr[g_cwr_n++ & 255u] = (typeof(g_cwr[0])){a, a + n, key};
}
void vk_crumbs_report(void) {
    if (g_crumbs <= 0 || !g_crumb) return;
    uint32_t v = g_crumb[0], done_cn = g_crumb[1], sub = v >> 16, pass = v & 0x7fff;
    VKLOG("[crumbs] the GPU last finished ring_idx=%u (recorded=%u) submission %u (low 16 bits) %s %u", done_cn, g_cn, sub, v & 0x8000 ? "a dispatch after pass" : "pass", pass);
    unsigned start = done_cn && g_cn >= done_cn && g_cn - done_cn < 510 ? (done_cn > 2 ? done_cn - 2 : 0) : (g_cn > 16 ? g_cn - 16 : 0);
    int shown = 0;
    for (unsigned i = start; i < g_cn && shown < 16; i++) {
        crumb_t *c = &g_cring[i % 512];
        shown++;
        const char *tag = (i + 1 == done_cn) ? " [LAST DONE]" : (i == done_cn) ? " [HUNG HERE]" : "";
        if (c->pass < 0) {
            VKLOG("[crumbs] idx=%u sub=%u dispatch cs=%016llx grid=%llux%llux%llu ind=%d%s", i + 1, c->sub,
                  (unsigned long long)c->k[0][2], (unsigned long long)c->k[0][0],
                  (unsigned long long)(c->k[0][1] >> 32), (unsigned long long)(c->k[0][1] & 0xffffffffu),
                  c->pass == -2 ? 1 : 0, tag);
        } else {
            VKLOG("[crumbs] idx=%u sub=%u pass=%d (%ux%u ncol=%d cfmt=%u dfmt=%u mesh=%d draws=%u sets=%d)%s:",
                  i + 1, c->sub, c->pass, c->w, c->h, c->ncol, c->cfmt, c->dfmt, c->mesh, c->draws, c->n, tag);
            for (int k = 0; k < c->n; k++) {
                uint32_t iw[5] = {0}, mc = 0;
                int has_iw = c->ind[k] && vk_pool_of(c->ind[k], 20) != NULL;
                int has_mc = c->mcnt[k] && vk_pool_of(c->mcnt[k], 4) != NULL;
                if (has_iw) memcpy(iw, (const void *)(uintptr_t)c->ind[k], 20);
                if (has_mc) memcpy(&mc, (const void *)(uintptr_t)c->mcnt[k], 4);
                VKLOG("[crumbs]   shaders %016llx %016llx %016llx cnt=%d fst=%d ind=%#llx[%u,%u,%u,%u,%u] mcnt=%#llx[%u]",
                      (unsigned long long)c->k[k][0], (unsigned long long)c->k[k][1], (unsigned long long)c->k[k][2],
                      c->cnt[k], c->fst[k], (unsigned long long)c->ind[k], iw[0], iw[1], iw[2], iw[3], iw[4],
                      (unsigned long long)c->mcnt[k], mc);
            }
        }
    }
    for (unsigned i = g_cwr_n > 16 ? g_cwr_n - 16 : 0; i < g_cwr_n; i++) {
        const typeof(g_cwr[0]) *w = &g_cwr[i & 255u];
        VKLOG("[crumbs] recent SSBO writer %016llx -> %#llx..%#llx", (unsigned long long)w->key, (unsigned long long)w->lo, (unsigned long long)w->hi);
    }
}
typedef struct { uint64_t sub, frame, k0, k1; uint32_t pass, w, h; uint16_t kind; } ck_ent;
static ck_ent g_ckr[1 << 16]; static _Atomic uint32_t g_ckn; static int g_ck = -1;
static PFN_vkCmdSetCheckpointNV g_ck_set; static PFN_vkGetQueueCheckpointDataNV g_ck_get;
static void ck_mark(VkCommandBuffer cb, int kind, uint64_t k0, uint64_t k1, uint32_t w, uint32_t h) {
    if (g_ck < 0) { const char *e = getenv("DM_VK_CHECKPOINTS"); g_ck = 0;
        if (!(e && *e == '0')) { g_ck_set = (PFN_vkCmdSetCheckpointNV)vkGetDeviceProcAddr(V.dev, "vkCmdSetCheckpointNV"); g_ck_get = (PFN_vkGetQueueCheckpointDataNV)vkGetDeviceProcAddr(V.dev, "vkGetQueueCheckpointDataNV"); g_ck = g_ck_set && g_ck_get; }
        if (g_ck || (e && *e)) VKLOG("gpuck: checkpoints %s (DM_VK_CHECKPOINTS %s)", g_ck ? "marked at each pass and dispatch" : "off", e && *e ? e : "unset"); }
    if (!g_ck) return;
    const uint32_t i = atomic_fetch_add_explicit(&g_ckn, 1, memory_order_relaxed);
    ck_ent *x = &g_ckr[i & 0xffff]; x->sub = mtl_last_fence() + 1; x->frame = g_tex_frame; x->k0 = k0; x->k1 = k1; x->pass = (uint32_t)g_sub_pass; x->w = w; x->h = h; x->kind = (uint16_t)kind;
    g_ck_set(cb, (const void *)(uintptr_t)(i + 1));
}
void vk_ck_report(void) {
    vk_crumbs_report();
    static int done; if (done++ || g_ck <= 0) return;
    uint32_t n = 0; g_ck_get(V.q, &n, NULL); if (n > 64) n = 64;
    VkCheckpointDataNV d[64]; for (uint32_t i = 0; i < n; i++) d[i] = (VkCheckpointDataNV){VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, NULL, 0, NULL};
    if (n) g_ck_get(V.q, &n, d);
    const uint32_t last = atomic_load(&g_ckn);
    VKLOG("gpuck: device lost: %u checkpoints read back from the queue (%u marked so far, present %llu)", n, last, (unsigned long long)g_tex_frame);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t m = (uint32_t)(uintptr_t)d[i].pCheckpointMarker;
        if (!m || last - (m - 1) > 0xffff) { VKLOG("gpuck:   stage %#x marker %u (outside the ring)", (unsigned)d[i].stage, m); continue; }
        const ck_ent *x = &g_ckr[(m - 1) & 0xffff];
        VKLOG("gpuck:   stage %#x marker %u (%u before the last): %s, submission %llu, present %llu, pass %u, %ux%u, keys %016llx %016llx", (unsigned)d[i].stage, m, last - m,
              x->kind == 1 ? "pass" : x->kind == 2 ? "dispatch" : "?", (unsigned long long)x->sub, (unsigned long long)x->frame, x->pass, x->w, x->h, (unsigned long long)x->k0, (unsigned long long)x->k1);
    }
}
int vk_rec_pass_state(void) { return S.pass_open; }
void vk_oq_draw(VkCommandBuffer cb); void vk_oq_pass_end(void); void vk_oq_reset(uint32_t type);   // gfx_vk_core.c (r50 occlusion queries)
// s56 (gfx_vk_core.c vk_s56_mirror, profile key 3 = DM_VK_S56): the pass has ended (vkCmdEnd*): each colour attachment it had, at the level and layers it drew
// (the attachment view's base level and first layer; a layered pass's layerCount layers), is offered to the write-back, which checks the texture and copies it out
void vk_s56_mirror(const tex_t *t, vkimg_t *im, unsigned level, unsigned layer0, unsigned n);
static void s56_pass_end(void) {
    for (int i = 0; i < S.ncol && i < 8; i++) {
        if (!P_ca[i].imageView || !P_att[i].im || !S.rt_has_col[i]) continue;
        const view_t *cv = S.rt_has_cview[i] ? &S.rt_cview[i] : NULL;
        unsigned lv = cv && cv->set_levels ? cv->base_level : 0, ly = cv && cv->set_layers ? cv->min_layer : 0, n = P_ri.layerCount > 1 ? P_ri.layerCount : 1;
        vk_s56_mirror(&S.rt_col[i], P_att[i].im, lv, ly, n);
    }
    void vk_z3_depth(const tex_t *t);   // z3: diagnostic list of depth targets in CPU-accessible pools
    if (S.rt_has_dep) vk_z3_depth(&S.rt_dep);
}
static void xprobe_pass_end(void);
void vk_end_pass(void) {
    const int s64p = g_s64_pend && S.pass_open == 1; g_s64_pend = 0;   // s64: the pending barrier goes right after this pass end
    if (g_x_listpasses && S.pass_open == 1) { Dl_info di; void *ra = __builtin_return_address(0); uintptr_t base = dladdr((void *)vk_end_pass, &di) ? (uintptr_t)di.dli_fbase : 0; VKLOG("    ended from %#llx (%llu draws)", (unsigned long long)((uintptr_t)ra - base), (unsigned long long)g_pass_draws); }   // (DM_VK_TRACE_PASS=-2: who ends each pass)
    if (S.pass_open == 2 && P_cleared) (void)pass_commit();   // only clears: the pass still runs, for its load ops
    const int o2end = S.pass_open == 1 && g_occ2 >= 2;
#if defined(DM_SNAPRYU)
    if (S.pass_open) {
        oot_pass_finish(S.pass_open == 1 && g_pass_draws && g_pass_mesh == 0 &&
                        !g_tf_in_pass && !g_s64_pwrite && !g_s64_fb && !s64p);
    }
#endif
    if (S.pass_open == 1) { g_vk_pends++; rcg_end(); vk_oq_pass_end(); if (S.rp_pass) vkCmdEndRenderPass(vk_cmd()); else vkCmdEndRendering(vk_cmd()); void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(1, S.pass_w, S.pass_h, (uint32_t)S.cfmt[0], (uint32_t)g_pass_draws | (g_pass_draws ? (uint32_t)((g_pass_bb[2] - g_pass_bb[0]) & 0xffff) << 16 : 0));  pass_dump(); expo_grab(); ind_grab(); xprobe_pass_end(); if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) { setenv("DM_VK_TRACE_PASS", "-1", 1); g_x_tracepass = -1; } }
    if (S.pass_open == 1) {   // s64a: a pass ends: by which op, how many draws, and the pass after a barrier-ended one
        uint64_t d = g_pass_draws; g_s64_passes++; g_s64_end[g_xo_op < 64 ? g_xo_op : 63]++;
        g_s64_dpp[d == 0 ? 0 : d == 1 ? 1 : d < 4 ? 2 : d < 8 ? 3 : d < 16 ? 4 : d < 64 ? 5 : 6]++;
        if (g_s64_afterbar) { g_s64_ab_n++; g_s64_ab_fb += g_s64_fb != 0; }
        g_s64_afterbar = g_xo_op == OP_BARRIER; g_s64_fb = 0; g_s65_rdp += g_s65_rdpass; if (g_s65_rdpass) g_s65_rddraws += g_pass_draws; g_s65_rdpass = 0; }
    if (S.pass_open == 1) crumb_mark(0);
    int vk_z4_on(void);
    if (S.pass_open == 1 && (dm_profile_key(3) || vk_z4_on())) s56_pass_end();   // s56 (off: nothing); z4: linear targets for every title
    S.pass_open = 0; S.bound_pipe = VK_NULL_HANDLE; g_tf_in_pass = 0; g_pass_mesh = -1;
    g_s64_pwrite = 0; if (s64p) vk_img_barrier_all(vk_cmd());   // s64
    if (o2end) vk_occ2_pass_end();
}
// a pass end before something that reads or writes pool memory other than through a uniform binding (copies, fills, dispatches, buffer ↔ texture
// copies, the submission's end): the deferred uniform updates land first (draws read them through their shadows, so ordinary pass ends keep them)
void vk_end_pass_land(void) { vk_end_pass(); if (vk_sub_open()) vk_ubd_land(vk_cmd()); }
static int pass_whole(VkRect2D r) { return !r.offset.x && !r.offset.y && !r.offset.x && r.extent.width >= S.pass_w && r.extent.height >= S.pass_h; }
// r76: layered rendering (nvn_mtl.m rp_begin_ex)
static int g_layered_on = -1, g_pass_layered; static uint64_t g_layered_n;
static int draw_layered_for(int mesh) {
    if (g_layered_on < 0) { const char *e = getenv("DM_VK_LAYERED"); g_layered_on = !e || atoi(e) != 0; }
    if (!g_layered_on) return 0;
    if (mesh) return S.sh[4] && S.sh[4]->stage == 7 && S.sh[4]->layer_out;
    return (S.sh[0] && S.sh[0]->layer_out) || (S.sh[2] && S.sh[2]->layer_out) ||
           (S.sh[4] && S.sh[4]->stage == 4 && S.sh[4]->layer_out);
}
static int draw_layered(void) { return draw_layered_for(0); }
static void pass_set_layered(int lay) {
    uint32_t nl = UINT32_MAX;
    if (lay) { for (int i = 0; i < S.ncol; i++) if (P_ca[i].imageView && P_att[i].layers < nl) nl = P_att[i].layers;
               if (P_da.imageView && P_att[8].layers < nl) nl = P_att[8].layers; }
    g_pass_layered = lay; P_ri.layerCount = nl != UINT32_MAX && nl > 1 ? nl : 1;
    if (P_ri.layerCount > 1) { uint64_t c = ++g_layered_n; if (c <= 2 || !(c & (c - 1))) VKLOG("r76: layered pass %ux%u: %u layers for a shader that writes gl_Layer (%llu so far; DM_VK_LAYERED=0 off)", S.pass_w, S.pass_h, P_ri.layerCount, (unsigned long long)c); }
}
static int begin_pass(int direct_draw) {
    if (S.pass_open) return 1;
    int psplit = g_psplit_now; g_psplit_now = 0;   // a pass split (prepare_draw): taken before any early return, so the flag never forces a later pass's cut
    VkCommandBuffer cb = vk_cmd();
    VkRenderingAttachmentInfo *ca = P_ca; memset(ca, 0, sizeof P_ca);
    for (int i = 0; i < 9; i++) P_att[i].im = NULL;
    VkRenderingAttachmentInfo da = {0}, sa = {0};
    uint32_t w = UINT32_MAX, h = UINT32_MAX, layers = 1, samples = 1; int ncol = 0, have = 0;
    for (int i = 0; i < S.rt_n; i++) {
        S.cfmt[i] = VK_FORMAT_UNDEFINED;
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL; ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (!S.rt_has_col[i]) continue;
        vkimg_t *im; VkImageView v = vk_tex_view(&S.rt_col[i], S.rt_has_cview[i] ? &S.rt_cview[i] : NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &im);
        if (!v) continue;
        vk_tex_prepare(cb, im);
        uint32_t lv = S.rt_has_cview[i] && S.rt_cview[i].set_levels ? S.rt_cview[i].base_level : 0;
        uint32_t iw = dm_mip_dim(im->w, lv), ih = dm_mip_dim(im->h, lv);
        if (S.rt_col[i].d.format == 0x49 && vk_view_fmt == VK_FORMAT_R32G32_UINT) { iw = (iw + 3u) / 4u; ih = (ih + 3u) / 4u; }   // raw BC4 block view
        if (iw < w) w = iw; if (ih < h) h = ih; samples = im->samples; have = 1;
        { static int dup_on = -1; if (dup_on < 0) { const char *e = getenv("DM_VK_DUP_ATT"); dup_on = !e || atoi(e) != 0; } int dup = -1;   // r76: the same level and layers in a second slot
          for (int j = 0; dup_on && j < i; j++) if (ca[j].imageView == v) { dup = j; break; }
          if (dup >= 0) { static int n; if (n < 4) { n++; VKLOG("r76: colour slot %d is the same target view as slot %d: attached once (nvn_mtl.m: Breath of the Wild's G-buffer was black; DM_VK_DUP_ATT=0 off)", i, dup); } continue; } }
        ca[i].imageView = v; S.cfmt[i] = vk_view_fmt; ncol = i + 1; P_att[i].im = im;
        P_att[i].fmt = vk_view_fmt; P_att[i].layers = vk_view_layers ? vk_view_layers : 1; P_att[i].w = iw; P_att[i].h = ih;
    }
    S.dfmt = VK_FORMAT_UNDEFINED; S.daspect = 0;
    if (S.rt_has_dep) {
        vkimg_t *im; VkImageView v = vk_tex_view(&S.rt_dep, S.rt_has_dview ? &S.rt_dview : NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &im);
        if (v) {
            vk_tex_prepare(cb, im);
            uint32_t lv = S.rt_has_dview && S.rt_dview.set_levels ? S.rt_dview.base_level : 0;
            uint32_t iw = dm_mip_dim(im->w, lv), ih = dm_mip_dim(im->h, lv);
            if (iw < w) w = iw; if (ih < h) h = ih; samples = im->samples; have = 1;
            da = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, v, VK_IMAGE_LAYOUT_GENERAL, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE};
            S.dfmt = im->fmt; S.daspect = im->aspect; P_att[8].im = im; P_att[8].fmt = vk_view_fmt; P_att[8].layers = vk_view_layers ? vk_view_layers : 1; P_att[8].w = iw; P_att[8].h = ih;
            if (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) sa = da;
        }
    }
    if (!have) { static int bare_on = -1; if (bare_on < 0) { const char *e = getenv("DM_VK_BARE"); bare_on = !(e && *e == '0'); }
        int bare = bare_on && !S.rt_has_dep; for (int i = 0; i < S.rt_n && bare; i++) if (S.rt_has_col[i]) bare = 0;
        if (bare) { double x1 = S.vp[0][2] ? fmax(S.vp[0][0], S.vp[0][0] + S.vp[0][2]) : S.sc_set ? (double)S.sc.x + S.sc.w : 1, y1 = S.vp[0][3] ? fmax(S.vp[0][1], S.vp[0][1] + S.vp[0][3]) : S.sc_set ? (double)S.sc.y + S.sc.h : 1;
            w = (uint32_t)fmin(fmax(ceil(x1), 1.0), 16384.0); h = (uint32_t)fmin(fmax(ceil(y1), 1.0), 16384.0); samples = 1; have = 1;
            static int n; if (n < 4) { n++; VKLOG("attachment-less pass: the game draws with no render target set, pass opened at the viewport size %ux%u", w, h); } } }
    if (!have) { VKRED_ONCE(30, "draw with no usable render target: skipped"); return 0; }
    static uint64_t g_cuts; int cut_touch = 0;
    vkimg_t *dim = NULL; if (da.imageView) vk_tex_view(&S.rt_dep, S.rt_has_dview ? &S.rt_dview : NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &dim);
    int allow_depth_boundary = g_x_cutany;
#if defined(DM_SNAPRYU)
    // R21: keep feeding the queue while the tail of a large draw submission
    // is recorded. The last cut keeps the original, wider R19 threshold.
    // No open pass, reordering, extra frame in flight or shorter Sharp fence.
    if (g_oot_chunk_budget && !psplit &&
        g_cb_draws >= (g_oot_chunk_budget > 1 ? 224 : 384) && g_ord_parts >= 1 &&
        g_ord_parts < g_s61_maxcut - 2 && dim && dim->depth_sub == g_set_epoch &&
        !g_tf_on && !g_rcg_cb && !S.pass_open && !S.rast_discard && dim->samples <= 1) {
        extern _Thread_local void (*vk_oot_stage_flush)(VkCommandBuffer);
        int vk_cmd_parts_left(void);
        if (!vk_oot_stage_flush && vk_cmd_parts_left() > 3 && vk_oot_sharp_playing()) {
            static int reported;
            if (!reported) {
                reported = 1;
                VKLOG("OoT R19: early geometry after %d draws at pass boundary", g_cb_draws);
            }
            allow_depth_boundary = 1;
            if (g_oot_chunk_budget == 4) {
                static int window_reported;
                if (!window_reported) { window_reported = 1; VKLOG("OoT R21: Sharp pass boundary window active"); }
            }
            --g_oot_chunk_budget;
        }
    }
#endif
    if (!psplit && g_x_cbdraws > 0 && g_cb_draws >= g_x_cbdraws && dim && dim->depth_sub == g_set_epoch && !allow_depth_boundary) g_s61_refused++;   // s61: a cut was due, the depth rule refused it
    if (psplit || (g_x_cbdraws > 0 && g_cb_draws >= g_x_cbdraws && (!dim || dim->depth_sub != g_set_epoch || allow_depth_boundary))) {   // (a pass split: prepare_draw checked the depth rule and the part budget)
        void vk_cmd_split(void); if (g_x_landcut) vk_ubd_land(vk_cmd());
        if (psplit) vk_cmd_split(); else if (g_ord_parts < g_s61_maxcut) { vk_cmd_split(); g_ord_parts++; g_s61_cuts++; g_s61_cutdraws += g_cb_draws; } else g_s61_cap++;
        g_cb_draws = 0; cb = vk_cmd(); g_cuts++;
    }
    if (dim) { cut_touch = g_lrz_touch && dim->depth_sub == g_set_epoch && dim->depth_cut != g_cuts; dim->depth_sub = g_set_epoch; dim->depth_cut = g_cuts; }
    { static int n; uint32_t cs[9] = {0}; int any = 0, mis = 0; uint32_t s0 = 0;
      for (int i = 0; i < ncol; i++) if (ca[i].imageView) { vkimg_t *im2; vk_tex_view(&S.rt_col[i], S.rt_has_cview[i] ? &S.rt_cview[i] : NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &im2); cs[i] = im2 ? im2->samples : 0; if (cs[i] > 1) any = 1; if (!s0) s0 = cs[i]; else if (cs[i] != s0) mis = 1; }
      if (da.imageView) { vkimg_t *im2; vk_tex_view(&S.rt_dep, S.rt_has_dview ? &S.rt_dview : NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &im2); cs[8] = im2 ? im2->samples : 0; if (cs[8] > 1) any = 1; if (s0 && cs[8] != s0) mis = 1; }
      if ((any || mis) && n < 10) { n++; VKLOG("pass %ux%u samples: colour %u %u %u %u, depth %u%s", w, h, cs[0], cs[1], cs[2], cs[3], cs[8], mis ? " MISMATCH" : ""); } }
    if (!g_x_nobar) {
#if defined(DM_SNAPRYU)
        // A depth pass can run an LRZ transfer before its first draw. Whole
        // attachment clears can likewise turn into transfer commands.
        const int track_source = ncol && !g_tf_on && !S.rast_discard;
        oot_pass_start(cb, direct_draw && track_source && !da.imageView &&
                           !psplit && !cut_touch, track_source);
#else
        (void)direct_draw;
        vk_img_barrier_all(cb);
#endif
    }
    if (cut_touch) lrz_touch(dim, 1);   // (after the barrier: the earlier command buffer's depth writes come first)
    if (g_x_depth) { da.loadOp = sa.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; da.storeOp = sa.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE; }
    if (g_x_color) for (int i = 0; i < ncol; i++) ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    P_da = da; P_sa = sa; P_cleared = 0;
    P_ri = (VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, {w, h}}, layers, 0, (uint32_t)ncol, P_ca,
                             (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? &P_da : NULL, (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? &P_sa : NULL};
    S.pass_open = 2; S.pass_w = w; S.pass_h = h; S.samples = samples; S.ncol = ncol; S.bound_pipe = VK_NULL_HANDLE;
    pass_set_layered(draw_layered());   // r76
    return 1;
}
static VkRect2D scissor_rect_i(int idx) {
    int32_t x = 0, y = 0; int64_t x1 = S.pass_w, y1 = S.pass_h;
    const p_scissor *sc = NULL;
    if (idx > 0 && idx < 16) {
        if ((S.sc_m_set >> idx) & 1) sc = &S.sc_m[idx];
    } else if (S.sc_set) {
        sc = &S.sc;
    } else if (S.sc_m_set & 1) {
        sc = &S.sc_m[0];
    }
    if (sc) {
        int64_t sx = sc->x, sy = sc->y, sx1 = (int64_t)sc->x + sc->w, sy1 = (int64_t)sc->y + sc->h;
        if (g_lower_left && !g_flipy) { int64_t t = (int64_t)S.pass_h - sy1; sy1 = (int64_t)S.pass_h - sy; sy = t; }
        if (sx > x) x = (int32_t)sx; if (sy > y) y = (int32_t)sy; if (sx1 < x1) x1 = sx1; if (sy1 < y1) y1 = sy1;
    }
    if (x1 < x) x1 = x; if (y1 < y) y1 = y;
    return (VkRect2D){{x, y}, {(uint32_t)(x1 - x), (uint32_t)(y1 - y)}};
}
static VkRect2D scissor_rect(void) { return scissor_rect_i(0); }
// r76: a clear folded into the load ops covers the pass's area and layers, the fewest of its attachments', while NVN clears the whole target view (nvn_mtl.m rp_begin_ex).
// Bayonetta 2 clears its 1280x720 depth beside a 32x32 colour target and only that corner was cleared (the scene failed the depth test elsewhere and only the narration
// showed); Little Nightmares clears its point lights' 6-face shadow cube and only face 0 was cleared. An attachment larger than the pass, or with more layers, whose clear
// covers it (no scissor inside it), is cleared whole with a transfer clear before the pass begins. DM_VK_CLEAR_WHOLE=0 turns it off
static uint64_t g_clrw_n;
static int clear_whole(int i, VkClearValue v, VkImageAspectFlags as) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_CLEAR_WHOLE"); on = !e || atoi(e) != 0; }
    vkimg_t *im = P_att[i].im; if (!on || !im || S.pass_open != 2) return 0;
    uint32_t aw = P_att[i].w, ah = P_att[i].h, al = P_att[i].layers ? P_att[i].layers : 1, pl = P_ri.layerCount ? P_ri.layerCount : 1;
    if (aw <= S.pass_w && ah <= S.pass_h && al <= pl) return 0;
    if (S.sc_set && (S.sc.x > 0 || S.sc.y > 0 || (int64_t)S.sc.x + S.sc.w < (int64_t)aw || (int64_t)S.sc.y + S.sc.h < (int64_t)ah)) return 0;   // a scissor inside the target: the pass's area, as before
    const view_t *vw = i < 8 ? (S.rt_has_cview[i] ? &S.rt_cview[i] : NULL) : (S.rt_has_dview ? &S.rt_dview : NULL);
    uint32_t lv = vw && vw->set_levels ? vw->base_level : 0, ly0 = vw && vw->set_layers ? vw->min_layer : 0;
    if (im->vtype == VK_IMAGE_VIEW_TYPE_3D) { ly0 = 0; al = 1; }   // (a 3D level is one layer: all its depth planes)
    VkImageSubresourceRange rg = {as, lv, 1, ly0, al};
    VkCommandBuffer cb = vk_cmd();
    vk_tex_content_changed(im);
    if (as & VK_IMAGE_ASPECT_COLOR_BIT) vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v.color, 1, &rg);
    else vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v.depthStencil, 1, &rg);
    vk_img_barrier_all(cb);   // before the pass, which begins after this (pass_open 2)
    uint64_t c = ++g_clrw_n; if (c <= 4 || !(c & (c - 1))) VKLOG("r76: clear of a %ux%u target with %u layers in a %ux%u pass of %u layers: the whole target cleared (%s, %llu so far; DM_VK_CLEAR_WHOLE=0 off)",
        aw, ah, al, S.pass_w, S.pass_h, pl, i < 8 ? "colour" : "depth / stencil", (unsigned long long)c);
    return 1;
}
// r76: clears with a partial channel mask or a partial stencil mask: vkCmdClearAttachments writes every channel and every stencil bit, NVN only the masked ones
// (nvn_mtl.m 11998, 12242: Donkey Kong Bananza clears its stencil with mask 1, PR #108; Tears of the Kingdom clears single channels). Drawn instead: a triangle over the
// scissor with the channel mask as the colour write mask (the other targets masked off) or the stencil mask as the stencil write mask (REPLACE, test ALWAYS; depth written
// with it when cleared too). A query that counts samples is ended first (the next draw begins another, its count added). DM_VK_CLEAR_DRAW=0: cleared in full, as before
#include "clear_vert.spv.h"
#include "clear_f_frag.spv.h"
#include "clear_u_frag.spv.h"
#include "clear_i_frag.spv.h"
static struct { int state, n; VkPipelineLayout pl; VkShaderModule vs, fs[3]; struct { uint32_t k[16]; VkPipeline p; } c[64]; uint64_t draws; } g_cd;
static int clear_draw(int idx, uint32_t cmask, const uint32_t *bits, int ft, int dwrite, float z, uint32_t smask, uint32_t sref) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_CLEAR_DRAW"); on = !e || atoi(e) != 0; }
    if (!on || g_cd.state < 0 || ft < 0 || ft > 2) return 0;
    if (!g_cd.state) {
        g_cd.state = -1;
        VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20};
        VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, 1, &pr};
        if (vkCreatePipelineLayout(V.dev, &li, NULL, &g_cd.pl)) { VKRED_ONCE(170, "r76: clear pipeline layout failed: masked clears cleared in full"); return 0; }
        const uint32_t *code[4] = {clear_vert_spv, clear_f_frag_spv, clear_u_frag_spv, clear_i_frag_spv}; size_t sz[4] = {sizeof clear_vert_spv, sizeof clear_f_frag_spv, sizeof clear_u_frag_spv, sizeof clear_i_frag_spv};
        for (int i = 0; i < 4; i++) { VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sz[i], code[i]};
            if (vkCreateShaderModule(V.dev, &mi, NULL, i ? &g_cd.fs[i - 1] : &g_cd.vs)) { VKRED_ONCE(170, "r76: clear shader module failed: masked clears cleared in full"); return 0; } }
        g_cd.state = 1;
    }
    uint32_t key[16] = {0}; key[0] = (uint32_t)S.ncol; for (int i = 0; i < S.ncol && i < 8; i++) key[1 + i] = (uint32_t)S.cfmt[i];
    key[9] = (uint32_t)S.dfmt; key[10] = S.samples ? S.samples : 1; key[11] = (uint32_t)(idx + 1); key[12] = cmask; key[13] = (uint32_t)ft; key[14] = (uint32_t)dwrite; key[15] = smask;
    VkPipeline p = VK_NULL_HANDLE;
    for (int i = 0; i < g_cd.n; i++) if (!memcmp(g_cd.c[i].k, key, sizeof key)) { p = g_cd.c[i].p; break; }
    if (!p) {
        VkPipelineShaderStageCreateInfo ss[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, g_cd.vs, "main", NULL},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, g_cd.fs[ft], "main", NULL}};
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
        VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, (VkSampleCountFlagBits)key[10], 0, 0, NULL, 0, 0};
        VkStencilOpState so = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xff, smask, 0};
        VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, NULL, 0, (VkBool32)dwrite, (VkBool32)dwrite, VK_COMPARE_OP_ALWAYS, 0, smask != 0, so, so, 0, 1};
        VkPipelineColorBlendAttachmentState cba[8]; memset(cba, 0, sizeof cba); if (idx >= 0 && idx < 8) cba[idx].colorWriteMask = cmask;
        VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, VK_LOGIC_OP_COPY, (uint32_t)S.ncol, cba, {0, 0, 0, 0}};
        VkDynamicState dyn[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
        VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 3, dyn};
        VkFormat cf[8]; for (int i = 0; i < S.ncol && i < 8; i++) cf[i] = S.cfmt[i];
        VkFormat df = S.dfmt; int has_stencil = df == VK_FORMAT_D24_UNORM_S8_UINT || df == VK_FORMAT_D32_SFLOAT_S8_UINT || df == VK_FORMAT_S8_UINT;   // (as the draws' pipelines)
        VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, (uint32_t)S.ncol, cf, df == VK_FORMAT_S8_UINT ? VK_FORMAT_UNDEFINED : df, has_stencil ? df : VK_FORMAT_UNDEFINED};
        VkRenderPass prp = rp_on() ? rp_compat(key[0], key + 1, key[9], key[10]) : VK_NULL_HANDLE;
        if (!prp && !V.has_dynrender) return 0;
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, prp ? NULL : &rci, 0, 2, ss, &vi, &ia, NULL, &vs, &rs, &ms, &ds, &cbs, &dy, g_cd.pl, prp, 0, VK_NULL_HANDLE, -1};
        VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &p);
        if (r) { VKRED_ONCE(171, "r76: clear pipeline failed (%d): masked clears cleared in full", r); p = (VkPipeline)1; }
        if (g_cd.n < 64) { memcpy(g_cd.c[g_cd.n].k, key, sizeof key); g_cd.c[g_cd.n++].p = p; }
    }
    if (p == (VkPipeline)1 || !pass_commit()) return 0;
    vk_oq_pass_end();   // (r50: the clear's samples stay out of the game's occlusion query)
    VkCommandBuffer cb = vk_cmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    VkViewport vp = {0, 0, (float)S.pass_w, (float)S.pass_h, 0.0f, 1.0f}; vkCmdSetViewport(cb, 0, 1, &vp);
    VkRect2D sc = scissor_rect(); vkCmdSetScissor(cb, 0, 1, &sc);
    if (smask) vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, sref & 0xff);
    struct { uint32_t c[4]; float z; } pc = {{0, 0, 0, 0}, z < 0 ? 0 : z > 1 ? 1 : z}; if (bits) memcpy(pc.c, bits, 16);
    vkCmdPushConstants(cb, g_cd.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20, &pc);
    if (sc.extent.width && sc.extent.height) { rcg_begin(cb, 1); vkCmdDraw(cb, 3, 1, 0, 0); }
    { extern uint64_t g_cmd_gen; g_cmd_gen++; } S.bound_pipe = VK_NULL_HANDLE;   // the draws bind their pipeline, state and sets again
    uint64_t c = ++g_cd.draws; if (c <= 4 || !(c & (c - 1)))
        VKLOG("r76: masked clear drawn: %s mask %#x (%llu so far; DM_VK_CLEAR_DRAW=0 off)", idx >= 0 ? "colour target channel" : "stencil", idx >= 0 ? cmask : smask, (unsigned long long)c);
    return 1;
}
static void clear_color(const p_clear_color *c) {
    const int rd = g_rdiag > 0; if (rd) rd_start();
    if (!begin_pass(0)) return;
    if (rd) rd_mark(50);
    if (c->index < 0 || c->index >= S.ncol || S.cfmt[c->index] == VK_FORMAT_UNDEFINED) return;
    if (!c->mask) return;
    VkClearAttachment a = {VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)c->index, {{{c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]}}}};
    const vkfmt_t *f = vk_fmt(S.rt_col[c->index].d.format);
    if (f && f->is_int) for (int i = 0; i < 4; i++) { if (f->is_sint) a.clearValue.color.int32[i] = (int32_t)c->rgba[i]; else a.clearValue.color.uint32[i] = c->rgba[i] > 0 ? (uint32_t)c->rgba[i] : 0; }
    VkClearRect r = {scissor_rect(), 0, P_ri.layerCount ? P_ri.layerCount : 1};   // r76: every layer of a layered pass
    if ((c->mask & 0xf) != 0xf) {   // r76: a partial channel mask, drawn
        if (clear_draw(c->index, c->mask & 0xf, a.clearValue.color.uint32, f && f->is_int ? (f->is_sint ? 2 : 1) : 0, 0, 0.0f, 0, 0)) { vk_clrdiag_done(P_att[c->index].im); if (rd) rd_mark(51); return; }
        VKRED_ONCE(31, "partial channel clear mask %#x cleared in full", c->mask); }
    const int gated = g_rcg_on;
    if (!gated && S.pass_open == 2 && (c->mask & 0xf) == 0xf && pass_whole(r.rect)) {   // the whole attachment before any draw: its load op
        if (clear_whole(c->index, (VkClearValue){.color = a.clearValue.color}, VK_IMAGE_ASPECT_COLOR_BIT)) { vk_clrdiag_done(P_att[c->index].im); if (rd) rd_mark(52); return; }
        P_ca[c->index].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_ca[c->index].clearValue.color = a.clearValue.color; P_cleared = 1; g_vkst.folded++; vk_clrdiag_fold(P_att[c->index].im); if (rd) rd_mark(53); return;
    }
    if (!pass_commit()) return;
    vk_clrdiag_done(P_att[c->index].im);
    if (r.rect.extent.width && r.rect.extent.height) { if (gated) rcg_begin(vk_cmd(), 1); vkCmdClearAttachments(vk_cmd(), 1, &a, 1, &r); }
    if (rd) rd_mark(54);
}
static void clear_ds(const p_clear_ds *c) {
    const int rd = g_rdiag > 0; if (rd) rd_start();
    if (!begin_pass(0) || !S.daspect) return;
    if (rd) rd_mark(55);
    VkImageAspectFlags as = (c->depth_mask ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (c->stencil_mask && (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    as &= S.daspect; if (!as) return;
    VkClearAttachment a = {as, 0, {.depthStencil = {c->depth, (uint32_t)c->stencil}}};
    VkClearRect r = {scissor_rect(), 0, P_ri.layerCount ? P_ri.layerCount : 1};   // r76: every layer of a layered pass
    if ((as & VK_IMAGE_ASPECT_STENCIL_BIT) && (c->stencil_mask & 0xff) != 0xff) {   // r76: a partial stencil mask, drawn (with the depth when it is cleared too)
        if (clear_draw(-1, 0, NULL, 0, (as & VK_IMAGE_ASPECT_DEPTH_BIT) != 0, c->depth, c->stencil_mask & 0xff, (uint32_t)c->stencil)) { vk_clrdiag_done(P_att[8].im); if (rd) rd_mark(56); return; }
        VKRED_ONCE(169, "r76: stencil clear with mask %#x cleared in full", c->stencil_mask); }
    const int gated = g_rcg_on;
    if (!gated && S.pass_open == 2 && pass_whole(r.rect) && (!(as & VK_IMAGE_ASPECT_STENCIL_BIT) || (c->stencil_mask & 0xff) == 0xff)) {   // into the load ops
        if (clear_whole(8, (VkClearValue){.depthStencil = a.clearValue.depthStencil}, as)) { vk_clrdiag_done(P_att[8].im); if (rd) rd_mark(57); return; }
        if (as & VK_IMAGE_ASPECT_DEPTH_BIT) { P_da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_da.clearValue.depthStencil = a.clearValue.depthStencil; }
        if (as & VK_IMAGE_ASPECT_STENCIL_BIT) { P_sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_sa.clearValue.depthStencil = a.clearValue.depthStencil; }
        P_cleared = 1; g_vkst.folded++; vk_clrdiag_fold(P_att[8].im); if (rd) rd_mark(58); return;
    }
    if (!pass_commit()) return;
    vk_clrdiag_done(P_att[8].im);
    if (r.rect.extent.width && r.rect.extent.height) { if (gated) rcg_begin(vk_cmd(), 1); vkCmdClearAttachments(vk_cmd(), 1, &a, 1, &r); }
    if (rd) rd_mark(59);
}

// ---------------- formats and enums ----------------
static VkFormat vertex_format(int f, int want_int, int want_sint) {
    static const uint16_t rgb[] = {VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R16G16B16_UNORM,
        VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT};
    static const uint16_t rgb_scaled[] = {VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT};
    VkFormat v;
    if (f >= 0x19 && f <= 0x24) v = (VkFormat)rgb[f - 0x19];
    else if (f >= 0x5D && f <= 0x62) v = (VkFormat)rgb_scaled[f - 0x5D];
    else { const vkfmt_t *e = vk_fmt(f); v = e ? e->vk : VK_FORMAT_UNDEFINED; }
    // r75: an integer input fed a float-type format (normalized, half, packed, scaled) takes the float32 bits of the converted value, as Maxwell's fetch gives them and the
    // shaders take back as floats (nvn_mtl.m vconv_*). Reading the raw bytes as integers (UNORM -> UINT here) gave denormals: Koei Tecmo's skinning and UV inputs
    // (Age of Calamity's and Three Houses' soldiers flat, their UVs on one texel on the Mac). Adreno's fetch converts by the attribute format alone and the shader reads the
    // 32-bit register, so the float format is kept (Vulkan calls the type mismatch undefined; 32-bit floats give the same bits either way). DM_VK_VFMT_BITS=0: as before
    static int fbits = -1; if (fbits < 0) { const char *e = getenv("DM_VK_VFMT_BITS"); fbits = !e || atoi(e) != 0; }
    if (want_int && fbits && (v == VK_FORMAT_R8G8B8A8_UNORM || v == VK_FORMAT_R8G8B8A8_USCALED || v == VK_FORMAT_R16G16_UNORM || v == VK_FORMAT_R16G16_USCALED || v == VK_FORMAT_R16G16B16A16_UNORM || v == VK_FORMAT_R16G16B16A16_USCALED)) {
        static int n; if (n < 4) { n++; VKLOG("r75: vertex format %#x (VkFormat %d) into an integer input: fetched as its float type, the shader gets the float bits", f, v); }
        return v; }
    if (want_int) {   // the shader declared an integer input: the attribute must be an integer format of the same layout
        switch (v) {
        case VK_FORMAT_R32_SFLOAT: return want_sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
        case VK_FORMAT_R32G32_SFLOAT: return want_sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT;
        case VK_FORMAT_R32G32B32_SFLOAT: return want_sint ? VK_FORMAT_R32G32B32_SINT : VK_FORMAT_R32G32B32_UINT;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return want_sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_USCALED: return want_sint ? VK_FORMAT_R8G8B8A8_SINT : VK_FORMAT_R8G8B8A8_UINT;
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_USCALED: return want_sint ? VK_FORMAT_R16G16_SINT : VK_FORMAT_R16G16_UINT;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_USCALED: return want_sint ? VK_FORMAT_R16G16B16A16_SINT : VK_FORMAT_R16G16B16A16_UINT;
        default: return v;
        }
    }
    return v;
}
static const VkBlendFactor BF[0x65] = {
    [1] = VK_BLEND_FACTOR_ZERO, [2] = VK_BLEND_FACTOR_ONE, [3] = VK_BLEND_FACTOR_SRC_COLOR, [4] = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, [5] = VK_BLEND_FACTOR_SRC_ALPHA,
    [6] = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, [7] = VK_BLEND_FACTOR_DST_ALPHA, [8] = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, [9] = VK_BLEND_FACTOR_DST_COLOR,
    [10] = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, [11] = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, [0x10] = VK_BLEND_FACTOR_SRC1_COLOR, [0x11] = VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR,
    [0x12] = VK_BLEND_FACTOR_SRC1_ALPHA, [0x13] = VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA, [0x61] = VK_BLEND_FACTOR_CONSTANT_COLOR, [0x62] = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
    [0x63] = VK_BLEND_FACTOR_CONSTANT_ALPHA, [0x64] = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA};
static VkBlendFactor bfac(unsigned f) { return f < 0x65 && (f == 1 || BF[f]) ? BF[f] : VK_BLEND_FACTOR_ONE; }
static VkBlendOp bop(unsigned e) { return e >= 1 && e <= 5 ? (VkBlendOp)(e - 1) : VK_BLEND_OP_ADD; }
static VkStencilOp sop(unsigned o) { return o >= 1 && o <= 8 ? (VkStencilOp)(o - 1) : VK_STENCIL_OP_KEEP; }
static VkPrimitiveTopology topo(int p) {
    switch (p) { case 0: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST; case 1: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST; case 2: case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
                 case 5: case 8: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; case 6: case 9: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
                 case 0xA: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY; case 0xB: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
                 case 0xC: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY; case 0xD: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY; case 0xE: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
                 default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; }
}

// ---------------- programs and pipelines ----------------
static uint64_t key64(const uint8_t k[8]) { uint64_t v = 0; for (int i = 0; i < 8; i++) v = v << 8 | k[i]; return v; }
// DM_NVN_SHDUMP (debugging; hle_nvn.c then keeps each program's control sections): a shader missing from the bundle is written to <files>/shader_<key>.bin as its 0x880-byte
// control section followed by its code area (control +0x704 bytes), so it can be looked for in the game files (Xenoblade Chronicles 3's title had one such program)
static void shader_dump(const prog_t *p, unsigned i, uint64_t kk) {
    static int on = -1; if (on < 0) on = dm_env_bool("DM_NVN_SHDUMP", 0);
    if (!on || i >= p->nstage || !p->sd[i].control || !p->sd[i].data) return;
    uint32_t ncode; memcpy(&ncode, (const uint8_t *)p->sd[i].control + 0x704, 4);
    const char *dir = getenv("DM_ROOT"); char path[1024]; snprintf(path, sizeof path, "%s/shader_%016llx.bin", dir ? dir : ".", (unsigned long long)kk);
    FILE *f = fopen(path, "wb"); if (!f) return;
    fwrite(p->sd[i].control, 1, 0x880, f); if (ncode < (1u << 24)) fwrite((const void *)(uintptr_t)p->sd[i].data, 1, ncode, f); fclose(f);
    VKLOG("shader %016llx written to %s", (unsigned long long)kk, path);
}
static void bind_program(const p_bind_program *bp) {
    // NVN binds by stage mask (vertex 1, fragment 2, geometry 4, tessellation 8 / 0x10, compute 0x20, task 0x40, mesh 0x80).
    // Task (stage 6) and Mesh (stage 7) share slots 3 and 4 with tessellation (mutually exclusive in Vulkan).
    int vk_shader_stage(uint64_t key);
    uint32_t mask = bp->stages ? (uint32_t)bp->stages & 0xffu : 0xffu;
    for (int st = 0; st < 6; st++) if (mask >> st & 1) S.sh[st] = NULL;
    if (mask & 0x40u) S.sh[3] = NULL;
    if (mask & 0x80u) S.sh[4] = NULL;
    S.prog = bp->prog;
    if (S.prog) for (unsigned i = 0; i < 6; i++) {
        uint8_t k[8]; if (!prog_key(S.prog, i, k)) break;
        uint64_t kk = key64(k); int st = kk ? vk_shader_stage(kk) : -1;
        if (kk && st < 0) {
            static uint64_t seen[256]; static int nseen; int known = 0; for (int j = 0; j < nseen; j++) if (seen[j] == kk) { known = 1; break; }
            if (!known && nseen < 256) { seen[nseen++] = kk; void vk_shader_missing(uint64_t key); vk_shader_missing(kk); shader_dump(S.prog, i, kk); } }
        if (st < 0 || st > 7 || !(mask >> st & 1)) continue;
        S.sh[st >= 6 ? st - 3 : st] = vk_shader(kk, st);
    }
    S.prog_ok = S.sh[0] || S.sh[5] || (S.sh[4] && S.sh[4]->stage == 7);   // vertex, compute, or mesh program
}
typedef struct {
    uint64_t key[5]; uint32_t topo, restart, raster_discard, cull, front, mode, depth_clamp, bias_en;
    uint32_t dt, dw, df, st, sf[2], sfail[2], szfail[2], szpass[2];
    uint32_t nattr; struct { uint32_t loc, binding, fmt, off; } attr[16];
    uint32_t nbind; struct { uint32_t binding, stride, rate, divisor; } bind[17];
    uint32_t ncol, cfmt[8], dfmt, samples, a2c, blend_en, logic_en, logic_op, wmask[8];
    struct { uint32_t src, dst, srca, dsta, eq, eqa; } bl[8];
    uint32_t clip_neg1, alt, fdz, atest;   // fdz: the fragment shader's variant that writes gl_FragDepth = gl_FragCoord.z (fdz below); atest (r56, was padding): its alpha test variant
    uint64_t um[5], im[5];   // each stage's sampled bindings given integer views (vk_shader_module)
    uint32_t patch, dbt;   // r69: control points per patch (tessellation stages 3 / 4 in key), depth bounds test
} pkey;
static nvn_hmap g_pipes = {.klen = sizeof(pkey)}; static pthread_mutex_t g_pipe_mu = PTHREAD_MUTEX_INITIALIZER;   // the replay thread and the prewarm threads
static VkPipeline build_pipeline(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[5]);
static void pipe_record(const pkey *k);
// The last key and its pipeline (the replay thread's only; pipelines are never dropped): runs of draws with one pipeline skip the 992-byte hash and the lock
static pkey g_last_k; static VkPipeline g_last_p;
static VkPipeline graphics_pipeline(const pkey *k, VkPipelineLayout layout) {
    if (g_last_p && !memcmp(k, &g_last_k, sizeof *k)) return g_last_p == (void *)1 ? VK_NULL_HANDLE : g_last_p;
    pthread_mutex_lock(&g_pipe_mu); VkPipeline p = nvn_hm_get(&g_pipes, k); pthread_mutex_unlock(&g_pipe_mu);
    if (p) { g_last_k = *k; g_last_p = p; return p == (void *)1 ? VK_NULL_HANDLE : p; }
    vkshader_t *stg[5] = {S.sh[0], S.sh[1], S.sh[2], S.sh[3], S.sh[4]};
    { uint64_t t80 = now_ns(); p = build_pipeline(k, layout, stg); r80_made(t80, (const struct pkey *)k, NULL); }   // r80
    pthread_mutex_lock(&g_pipe_mu);
    VkPipeline had = nvn_hm_get(&g_pipes, k);
    if (had) { if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); p = had; }   // a prewarm thread made it meanwhile
    else { nvn_hm_put(&g_pipes, k, p); if (p != (void *)1) pipe_record(k); }
    pthread_mutex_unlock(&g_pipe_mu);
    return p == (void *)1 ? VK_NULL_HANDLE : p;
}
// ---- pipeline prewarm: every pipeline the game needed is recorded (DM_ROOT/vk_pipelines.bin) and made again at the next boot on background
// threads, before the game reaches it, so a scene seen once never stalls a frame on a pipeline compile again (the driver's compile, not the
// pipeline cache's lookup, is the cost: tens of milliseconds per pipeline on Adreno). DM_VK_NOPREWARM=1 turns it off.
#define PIPE_MAGIC 0x31455050u   // "PPE1"; the header also holds sizeof(pkey), so a changed key layout starts a new file
static FILE *g_prec;
static void pipe_record(const pkey *k) {   // under g_pipe_mu
    if (!g_prec || k->alt) return;   // DM_VK_SPV_ALT's pipelines are a debugging run's own
    fwrite(k, sizeof *k, 1, g_prec); fflush(g_prec);
}
static pkey *g_pw; static size_t g_pw_n; static volatile size_t g_pw_next, g_pw_done;
static void *prewarm_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk prewarm");
    setpriority(PRIO_PROCESS, 0, 10);   // below the game's threads: prewarm uses idle cores
    for (;;) {
        size_t i = __atomic_fetch_add(&g_pw_next, 1, __ATOMIC_RELAXED); if (i >= g_pw_n) break;
        const pkey *k = &g_pw[i];
        pthread_mutex_lock(&g_pipe_mu); int have = nvn_hm_get(&g_pipes, k) != NULL; pthread_mutex_unlock(&g_pipe_mu);
        if (have) { __atomic_add_fetch(&g_r80_pw_have, 1, __ATOMIC_RELAXED); continue; }   // r80: counted
        vkshader_t *stg[5] = {0}; int ok = 1;
        for (int s = 0; s < 5; s++) if (k->key[s] && !(s == 1 && k->raster_discard)) { stg[s] = vk_shader(k->key[s], s); if (!stg[s]) ok = 0; }
        if (!ok || !stg[0]) { __atomic_add_fetch(&g_r80_pw_fail, 1, __ATOMIC_RELAXED); continue; }   // r80: counted
        VkDescriptorSetLayout dsl[5] = {0}; int nsets = 0;
        for (int s = 0; s < 5; s++) if (stg[s]) { dsl[stg[s]->set] = stg[s]->dsl; if (stg[s]->set + 1 > nsets) nsets = stg[s]->set + 1; }
        VkPipeline p = build_pipeline(k, vk_pipeline_layout(dsl, nsets), stg);
        pthread_mutex_lock(&g_pipe_mu);
        if (!nvn_hm_get(&g_pipes, k)) nvn_hm_put(&g_pipes, k, p); else if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL);
        pthread_mutex_unlock(&g_pipe_mu);
        size_t d = __atomic_add_fetch(&g_pw_done, 1, __ATOMIC_RELAXED);
        if (d == g_pw_n || d % 500 == 0) VKLOG("prewarm: %zu of %zu pipelines", d, g_pw_n);
    }
    if (__atomic_sub_fetch(&g_r80_pw_live, 1, __ATOMIC_ACQ_REL) == 0)   // r80: the last prewarm thread
        VKLOG("r80: prewarm finished in %.1f s: %zu of %zu pipelines made, %llu made already by the game, %llu with a shader missing", (now_ns() - g_r80_pw_t0) / 1e9, (size_t)__atomic_load_n(&g_pw_done, __ATOMIC_RELAXED), g_pw_n,
              (unsigned long long)__atomic_load_n(&g_r80_pw_have, __ATOMIC_RELAXED), (unsigned long long)__atomic_load_n(&g_r80_pw_fail, __ATOMIC_RELAXED));
    return NULL;
}
static void r80_made(uint64_t t0, const struct pkey *kk, const struct vkshader *cs) {   // r80 (diagnostic): a pipeline made on the replay thread
    const pkey *k = (const pkey *)kk; uint64_t ns = now_ns() - t0;
    __atomic_add_fetch(&g_r80_pso, 1, __ATOMIC_RELAXED); __atomic_add_fetch(&g_r80_pso_ns, ns, __ATOMIC_RELAXED);
    if (ns < 100000000ull) return; static int n; if (n++ >= 64) return;
    size_t nx = __atomic_load_n(&g_pw_next, __ATOMIC_RELAXED); if (nx > g_pw_n) nx = g_pw_n;
    if (k) { int in = 0; for (size_t i = 0; i < g_pw_n; i++) if (!memcmp(&g_pw[i], k, sizeof *k)) { in = 1; break; }
        VKLOG("r80: graphics pipeline made in %.0f ms on the replay thread (shaders %016llx %016llx %016llx); in the prewarm list: %s; prewarm taken %zu of %zu", ns / 1e6,
              (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2], in ? "yes" : "no", nx, g_pw_n); }
    else VKLOG("r80: compute pipeline made in %.0f ms on the replay thread (shader %016llx)", ns / 1e6, (unsigned long long)((const vkshader_t *)cs)->key);
}
static void prewarm_start(void) {
    // SnapRYU lane B: in Eden mode the prewarm is Eden's own (PipelineCache::LoadDiskResources builds vulkan.bin at boot, NPARK 2026-11-12); the host's
    // vk_pipelines.bin keys name bundle shaders, so it is neither read nor rewritten (the file stays for DM_VK_EDEN=0)
    if (vk_eden_mode()) { VKLOG("prewarm: Eden mode, pipelines come from Eden's vulkan.bin (vk_pipelines.bin not used)"); return; }
    const char *root = getenv("DM_ROOT"); if (!root) return;
    char path[1024]; snprintf(path, sizeof path, "%s/vk_pipelines.bin", root);
    uint32_t hdr[2] = {PIPE_MAGIC, (uint32_t)sizeof(pkey)}, fh[2] = {0};
    FILE *f = fopen(path, "rb");
    if (f && fread(fh, sizeof fh, 1, f) == 1 && fh[0] == hdr[0] && fh[1] == hdr[1]) {
        fseek(f, 0, SEEK_END); long n = (ftell(f) - (long)sizeof fh) / (long)sizeof(pkey); fseek(f, sizeof fh, SEEK_SET);
        if (n > 0) { g_pw = malloc((size_t)n * sizeof(pkey)); g_pw_n = fread(g_pw, sizeof(pkey), (size_t)n, f); }
    }
    if (f) fclose(f);
    // rewrite the file with the records read (dropping a torn last record), then append to it
    g_prec = fopen(path, "wb"); if (g_prec) { fwrite(hdr, sizeof hdr, 1, g_prec); if (g_pw_n) fwrite(g_pw, sizeof(pkey), g_pw_n, g_prec); fflush(g_prec); }
    if (!g_pw_n || dm_env_bool("DM_VK_NOPREWARM", 0)) { VKLOG("prewarm: %zu pipelines recorded%s", g_pw_n, g_pw_n ? ", off (DM_VK_NOPREWARM)" : ""); return; }
    long nc = sysconf(_SC_NPROCESSORS_ONLN); int nt = nc >= 8 ? 3 : nc >= 4 ? 2 : 1;
    VKLOG("prewarm: %zu recorded pipelines on %d threads", g_pw_n, nt); g_r80_pw_t0 = now_ns(); g_r80_pw_live = nt;   /* r80 */
    for (int i = 0; i < nt; i++) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, prewarm_thread, NULL); pthread_attr_destroy(&a); }
}
static int gs_pass_mode(void) {   // DM_VK_GS_PASS (build_pipeline)
    static int m = -1; if (m < 0) { const char *e = getenv("DM_VK_GS_PASS"); m = e ? atoi(e) : 1;   /* r53: 1 is the default (r21: the picture is right with it) */ if (m) VKLOG("DM_VK_GS_PASS=%d: passthrough geometry shaders pass on the vertex shader's outputs the fragment shader reads%s", m, m == 2 ? " (through locations below 16)" : m == 3 ? " (diagnostic: zeros, no inputs read)" : m == 4 ? " (diagnostic: far constant, no inputs read)" : ""); }
    return m;
}
static VkPipeline build_pipeline(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[5]) {
    VkPipeline p;
    VkPipelineShaderStageCreateInfo ss[5]; uint32_t ns = 0;
    VkShaderStageFlagBits fl[5] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT};
    // the outputs each stage must declare for the next (vk_shader_module): vertex → geometry or fragment, geometry → fragment
    const vkshader_t *fs = stg[1] && !k->raster_discard ? stg[1] : NULL; uint32_t xo[5] = {0};
    // r69 tessellation (Bayonetta 3: 11 hull / domain shaders, clouds of erasure and Homunculi; Witch-Time STATUS "Tessellation"): vertex -> control -> evaluation -> (geometry) -> fragment.
    // The control stage's outputs are arrays per vertex, which spv_add_outputs does not declare: none added there
    const int tess = stg[3] && stg[4];
    if (stg[0]) xo[0] = (tess ? stg[3]->in_locs : stg[2] ? stg[2]->in_locs : fs ? fs->in_locs : 0) & ~stg[0]->out_locs;
    if (tess) xo[4] = (stg[2] ? stg[2]->in_locs : fs ? fs->in_locs : 0) & ~stg[4]->out_locs;
    if (stg[2]) xo[2] = (fs ? fs->in_locs : 0) & ~stg[2]->out_locs;
    // of those, the ones a passthrough geometry shader passes on from the vertex shader (gfx_vk_shader.c spv_gs_pass), by DM_VK_GS_PASS: 0 (default) not (left undefined),
    // 1 read at their own locations, 2 copied by the vertex shader to free locations below 16 (xr) and read there (spv_vs_dup), 3 / 4 (diagnostics) zeros / far constants written, nothing read. Donkey Kong Bananza 11-04: 1 turned the whole
    // scene to garbage triangles (its passthrough geometry shader builds the index list of the visible triangles from location 0, read wrong once location 19 was an input)
    uint32_t xp = 0, xr = 0; int gpm = gs_pass_mode();
    if (gpm && stg[2] && stg[0] && !tess) {
        xp = xo[2] & stg[0]->out_locs;
        if (xp && gpm == 3) xr = ~0u;   // diagnostic: the geometry shader writes zeros to those outputs and reads no more inputs
        if (xp && gpm == 4) xr = ~1u;   // diagnostic: (1e6, 1e6, 1e6, 1) (Donkey Kong Bananza 7f77 reads location 19 as a distance: far, no fade discard)
        if (xp && gpm == 2) { uint32_t fr = 0xffffu & ~stg[0]->out_locs & ~stg[2]->in_locs;
            for (int l = 0; l < 16 && __builtin_popcount(xr) < __builtin_popcount(xp); l++) if (fr >> l & 1) xr |= 1u << l;
            if (__builtin_popcount(xr) < __builtin_popcount(xp)) { VKRED_ONCE(97, "DM_VK_GS_PASS=2: no free location below 16 for outputs %#x: not passed on", xp); xp = xr = 0; } }
    }
    for (int i = 0; i < 5; i++) if (stg[i] && !(i == 1 && k->raster_discard) && (i < 3 || tess)) ss[ns++] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, fl[i], vk_shader_module(stg[i], k->um[i], k->im[i], k->alt && !xo[i] && ((!k->um[i] && !k->im[i]) || vk_spv_alt_has(stg[i])) ? 1u << 31 : xo[i], i == 1 ? (k->fdz ? 1 : 0) | ((k->atest & 3) == 2 ? 4 : (k->atest & 3) ? 2 : 0) | (k->atest & 8 ? 8 | (int)(k->atest >> 8 & 0xff00) | (int)(k->atest >> 20 & 16) : 0) : i == 0 && (k->atest & 4) ? 8 | (int)(k->atest & 0xff00) | (int)(k->atest >> 20 & 16) : 0, i == 2 || (i == 0 && xr) ? xp : 0, i == 1 || i > 2 ? 0 : xr), "main", NULL};
    VkVertexInputAttributeDescription ad[16]; VkVertexInputBindingDescription bd[17]; VkVertexInputBindingDivisorDescriptionEXT dd[17]; uint32_t ndd = 0;
    for (uint32_t i = 0; i < k->nattr; i++) ad[i] = (VkVertexInputAttributeDescription){k->attr[i].loc, k->attr[i].binding, (VkFormat)k->attr[i].fmt, k->attr[i].off};
    for (uint32_t i = 0; i < k->nbind; i++) { bd[i] = (VkVertexInputBindingDescription){k->bind[i].binding, k->bind[i].stride, (VkVertexInputRate)k->bind[i].rate};
        if (k->bind[i].rate && k->bind[i].divisor > 1) dd[ndd++] = (VkVertexInputBindingDivisorDescriptionEXT){k->bind[i].binding, k->bind[i].divisor}; }
    VkPipelineVertexInputDivisorStateCreateInfoEXT dvs = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT, NULL, ndd, dd};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, ndd ? &dvs : NULL, 0, k->nbind, bd, k->nattr, ad};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, (VkPrimitiveTopology)k->topo, k->restart};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT, NULL, k->clip_neg1};
    VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, k->clip_neg1 && V.has_depth_clip_ctl ? &dcc : NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dce = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT, NULL, 0, VK_TRUE};   // r99c DM_VK_DEPTH_CLIP=1 (gfx_vk_core.c)
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, V.has_depth_clip_en && k->depth_clamp ? &dce : NULL, 0, k->depth_clamp, k->raster_discard,
        k->mode == 0 ? VK_POLYGON_MODE_POINT : k->mode == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL, k->cull, k->front ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE,
        k->bias_en, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, (VkSampleCountFlagBits)k->samples, 0, 0, NULL, k->a2c, 0};
    VkStencilOpState sf = {sop(k->sfail[0]), sop(k->szpass[0]), sop(k->szfail[0]), vk_cmp_op((int)k->sf[0]), 0xff, 0xff, 0}, sb = {sop(k->sfail[1]), sop(k->szpass[1]), sop(k->szfail[1]), vk_cmp_op((int)k->sf[1]), 0xff, 0xff, 0};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, NULL, 0, k->dt, k->dt && k->dw, vk_cmp_op((int)k->df), k->dbt, k->st, sf, sb, 0, 1};   // r69: depth bounds (dynamic values)
    // r69: NVN's tessellator is OpenGL's: the domain's origin lower left (as Ryujinx and Witch-Time set it). DM_VK_TESS_ORIGIN=0 (at start, A/B): upper left
    // r82: upper left by default. Our translator's evaluation stages already say VertexOrderCw for the game's GL_CCW (Bayonetta 3 TES 152e86c9 / de621a43), so lower left
    // turned every patch around and back-face culling left fragments of the clouds (glowing-flower fog, city smoke). DM_VK_TESS_ORIGIN=1: lower left (r69)
    static int tess_ul = -1; if (tess_ul < 0) { const char *e = getenv("DM_VK_TESS_ORIGIN"); tess_ul = !(e && *e == '1'); }
    VkPipelineTessellationDomainOriginStateCreateInfo tdo = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO, NULL, tess_ul ? VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT : VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT};
    VkPipelineTessellationStateCreateInfo tsi = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, &tdo, 0, k->patch ? k->patch : 3};
    VkPipelineColorBlendAttachmentState cba[8];
    for (uint32_t i = 0; i < k->ncol; i++) cba[i] = (VkPipelineColorBlendAttachmentState){(k->blend_en >> i) & 1, bfac(k->bl[i].src), bfac(k->bl[i].dst), bop(k->bl[i].eq),
        bfac(k->bl[i].srca), bfac(k->bl[i].dsta), bop(k->bl[i].eqa), k->wmask[i]};
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, k->logic_en, (VkLogicOp)k->logic_op, k->ncol, cba, {0, 0, 0, 0}};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_DEPTH_BOUNDS};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, sizeof dyn / sizeof *dyn, dyn};
    VkFormat cf[8]; for (uint32_t i = 0; i < k->ncol; i++) cf[i] = (VkFormat)k->cfmt[i];
    VkFormat df = (VkFormat)k->dfmt;
    int has_stencil = df == VK_FORMAT_D24_UNORM_S8_UINT || df == VK_FORMAT_D32_SFLOAT_S8_UINT || df == VK_FORMAT_S8_UINT;
    VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, k->ncol, cf, df == VK_FORMAT_S8_UINT ? VK_FORMAT_UNDEFINED : df, has_stencil ? df : VK_FORMAT_UNDEFINED};
    VkRenderPass prp = rp_on() ? rp_compat(k->ncol, k->cfmt, k->dfmt, k->samples) : VK_NULL_HANDLE;   // with render passes, pipelines are made against a compatible one
    if (!prp && !V.has_dynrender) return (VkPipeline)1;   // no compatible render pass and no dynamic rendering: no valid pipeline (pass_commit skips such passes)
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, prp ? NULL : &rci, 0, ns, ss, &vi, &ia, tess ? &tsi : NULL, &vs, &rs, &ms, &ds, &cb, &dy, layout, prp, 0, VK_NULL_HANDLE, -1};
    VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &p);
    static uint64_t n; uint64_t c = __atomic_add_fetch(&n, 1, __ATOMIC_RELAXED);
    if (r) { LOG("[RED] [vk] graphics pipeline failed (%d): shaders %016llx %016llx %016llx", r, (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2]); if (tess) LOG("[RED] [vk]   tessellation %016llx %016llx, patch %u", (unsigned long long)k->key[3], (unsigned long long)k->key[4], k->patch); p = (VkPipeline)1; }
    else if (c % 200 == 0) VKLOG("%llu graphics pipelines", (unsigned long long)c);
    __atomic_add_fetch(&g_vkst.pipes_built, 1, __ATOMIC_RELAXED);
    return p;   // (VkPipeline)1 = failed
}

// ---------------- descriptors ----------------
static uint64_t c2_handle(int st, int off) {   // the driver's handle table c2, as dmsh_build.py lays it out
    if (off >= 0x20 && off < 0x120) return S.tex[st][(off - 0x20) / 8];
    if (off >= 0x120 && off < 0x160) return S.img[st][(off - 0x120) / 8];
    if (off >= 0x168 && off < 0x568) return S.tex[st][128 + (off - 0x168) / 8];
    if (off >= 0x568 && off < 0x968) return S.samp[st][(off - 0x568) / 8];
    return 0;
}
const uint8_t *nvn_ubosnap_get2(uint64_t ref, uint64_t a, uint64_t n, uint32_t **state);
extern uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail);
static uint64_t g_ubrb[2];
static inline void ubo_read_resident(int st, int reg, uint64_t ua, uint64_t off, uint64_t n, uint8_t *dst) {
    const uint8_t *sn = S.ubo_snap[st][reg] ? nvn_ubosnap_get2(S.ubo_snap[st][reg], ua, off + n, NULL) : NULL;
    if (sn) {
        vk_ubd_read_from(ua + off, n, dst, sn + off);
        if (!__atomic_fetch_add(&g_ubrb[0], 1, __ATOMIC_RELAXED))
            VKLOG("ubosnap: host reads of bound uniform buffers now read submit-time snapshot bytes (DM_VK_UBO_SNAP=0 off)");
    } else {
        __atomic_fetch_add(&g_ubrb[1], 1, __ATOMIC_RELAXED);
        vk_ubd_read(ua + off, n, dst);
    }
}
static void ubo_read_bound(int st, int reg, uint64_t off, uint64_t n, uint8_t *dst) {
    const p_bind_buf *u = st >= 0 && st < 6 && reg >= 0 && reg < 16 ? &S.ubo[st][reg] : NULL;
    if (!u || !u->addr) { memset(dst, 0, n); return; }
    uint64_t ua = u->addr;
    if (!vk_pool_of(ua + off, n) && dm_sdk_ounce()) {
        uint64_t av = 0, pa = nvn_vpool_phys(ua + off, &av);
        if (pa && av >= n && vk_pool_of(pa, n)) { vk_ubd_read(pa, n, dst); return; }
    }
    ubo_read_resident(st, reg, ua, off, n, dst);
}
#if defined(DM_SNAPRYU)
// Computed texture handles repeatedly read adjacent 32-bit words. Remember
// only addressability in direct imports already used by this submission.
// No pointers or guest data are cached. Shadows and virtual mappings retain
// their per-access synchronization and address translation.
static int oot_word_resident(uint64_t a) {
    static struct { uint64_t epoch, lo, hi; uint32_t gen; } pages[256];
    const unsigned k = (unsigned)(((a >> 12) * UINT64_C(0x9e3779b97f4a7c15)) >> 56);
    const uint32_t gen = vk_pool_gen();
    if (pages[k].epoch == g_set_epoch && pages[k].gen == gen &&
        a >= pages[k].lo && a <= pages[k].hi) return 1;
    const vkpool_t *pool = vk_pool_of(a, 4);
    if (pool && pool->zero_copy && !pool->shadow && !pool->bridge && pool->hi >= 4) {
        pages[k].lo = pool->lo;
        pages[k].hi = pool->hi - 4;
        pages[k].gen = gen;
        pages[k].epoch = g_set_epoch;
    }
    return pool != NULL;
}
#endif
static uint32_t ubo_word(int st, int reg, int off) {
    const p_bind_buf *u = reg >= 0 && reg < 16 ? &S.ubo[st][reg] : NULL; uint32_t v = 0;
    if (!u || !u->addr || off < 0 || (uint64_t)off + 4 > (u->size ? u->size : 4)) return 0;
#if defined(DM_SNAPRYU)
    if (st < 5 && nvnh_oot_gpu_active()) {
        if (oot_word_resident(u->addr + (uint64_t)off)) {
            ubo_read_resident(st, reg, u->addr, (uint64_t)off, 4, (uint8_t *)&v);
            return v;
        }
    } else
#endif
    if (vk_pool_of(u->addr + (uint64_t)off, 4)) {
        ubo_read_bound(st, reg, (uint64_t)off, 4, (uint8_t *)&v);
        return v;
    }
    if (dm_sdk_ounce()) {
        uint64_t av = 0, pa = nvn_vpool_phys(u->addr + (uint64_t)off, &av);
        if (pa && av >= 4 && vk_pool_of(pa, 4)) vk_ubd_read(pa, 4, (uint8_t *)&v);
    }
    return v;
}
// r90: a handle read from a uniform buffer names IDs of the pools bound when the draw runs (nvn_mtl.m ubo_tex_id / ubo_samp_id, state_op OP_SET_TEX_POOL).
static int ubo_pool_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_UBO_POOL"); v = !e || atoi(e) != 0; } return v; }
static uint64_t ubo_handle(int st, int reg, int off) {
    uint32_t h = ubo_word(st, reg, off); if (!ubo_pool_on()) return h;
    uint64_t t = h & 0xfffff, s = h >> 20;
    if (t) t += (uint64_t)S.tex_base; if (s) s += (uint64_t)S.samp_base;
    return s << 20 | t;
}
static uint32_t g_dispatch[3], g_draw_binst;
#define SB_ALIGN 256   // storage buffers are bound from this boundary below their address (dm/android/tools/shader_vk.py SB_ALIGN, which the shaders were translated for)
static int storage_table_offset(int st) {
    if (st >= 0 && st < 6 && S.sh[st]) {
        const int stage = S.sh[st]->stage;
        if (stage == 6) return 0x670;
        if (stage == 7) return 0x770;
    }
    return st == 0 ? 0x110 : st == 5 ? 0x310 : st == 1 ? 0x510 : st == 2 ? 0x410 :
           vk_eden_mode() ? (st == 3 ? 0x210 : st == 4 ? 0x310 : -1) : -1;
}
static int is_push_bank(int bank) {
    return bank == DMSH_PUSH_BANK || (bank == 17 && dm_sdk_ounce());
}
static VkDeviceSize drv_segment_size(int st, int bank) {
    if (is_push_bank(bank)) return 0x1000;
    if (bank == 0) {
        const int base = storage_table_offset(st);
        if (base >= 0x670) return (VkDeviceSize)(base + 0x100);
        return sw2_perf_on() ? 0x680 : 0x1000;
    }
    if (bank == 2) return sw2_perf_on() ? 0xa00 : 0x1000;
    return 0x1000;
}
static void nvn2_cs_c0(uint8_t *d);
static void drv_segment(int st, int bank, uint8_t *d) {
    const VkDeviceSize sz = drv_segment_size(st, bank);
    memset(d, 0, sz);
    if (is_push_bank(bank)) {
        if (st == 5) {
            memcpy(d, S.push_cs[0], DMSH_PUSH_SIZE);
            memcpy(d + DMSH_PUSH_SIZE, S.push_cs[1], DMSH_PUSH_SIZE);
        } else {
            for (int k = 0; k < 6; k++) memcpy(d + (size_t)k * DMSH_PUSH_SIZE, S.push_gfx[k], DMSH_PUSH_SIZE);
        }
        return;
    }
    if (bank == 0) {
        int base = storage_table_offset(st);
        if (base >= 0) for (int r = 0; r < 16; r++) { uint64_t a = S.ssbo[st][r].addr; uint32_t n = (uint32_t)S.ssbo[st][r].size; memcpy(d + base + 16 * r, &a, 8); memcpy(d + base + 16 * r + 8, &n, 4); }
        if (st != 5) { const float mp = 2047.0f; memcpy(d + 0x610, &mp, 4); memcpy(d + 0x644, &g_draw_binst, 4); }
        else { memcpy(d + 0x200, g_dispatch, 12); if (dm_sdk_ounce()) memcpy(d + DMSH_C0_DISPATCH_NVN2, g_dispatch, 12); for (int r = 0; r < 16; r++) { uint64_t a = S.ubo[5][r].addr; uint32_t n = (uint32_t)S.ubo[5][r].size; memcpy(d + 0x210 + 16 * r, &a, 8); memcpy(d + 0x210 + 16 * r + 8, &n, 4); } }
        if (st == 5 && vk_eden_mode() && dm_sdk_ounce()) nvn2_cs_c0(d);   // NVN2 compute: its own c[0] layout
    } else for (int off = 0x20; off < 0x968; off += 8) { uint64_t h = c2_handle(st, off); memcpy(d + off, &h, 8); }
}
// NVN2 compute (Eden mode, Switch 2 boots): per-shader c[0] layout (AMapC0).
static void nvn2_cs_c0(uint8_t *d) {
    const vkshader_t *s = S.sh[5]; uint32_t L[8];
    if (!s || !s->eden || !nvn_eden_shader_nvn2_c0(s->eden, L)) return;
    uint32_t push_len = L[0];
    uint32_t push = (push_len + 0xfu) & ~0xfu;
    uint32_t ub = 0x10 + push, sb = ub + 0x10 * L[1], hb = sb + 0x10 * L[2], stx = hb + 8 * L[3], ssm = stx + 8 * L[4], ib = ssm + 8 * L[5], end = ib + 8 * L[6];
    if (L[7] >= 0x10 && end > L[7] && !(L[1] | L[2] | L[3] | L[4] | L[5] | L[6])) {
        push_len = L[7] - 0x10;
        if (push_len > DMSH_PUSH_SIZE) push_len = DMSH_PUSH_SIZE;
        push = (push_len + 0xfu) & ~0xfu;
        ub = sb = hb = stx = ssm = ib = end = 0x10 + push;
    }
    if (push_len > DMSH_PUSH_SIZE || L[1] > 16 || L[2] > 16 || end > 0x648 || 0x20 + 8 * L[3] > 0x168 || 0x168 + 8 * L[4] > 0x568 || 0x568 + 8 * L[5] > 0x968 || 0x120 + 8 * L[6] > 0x168) {
        VKRED_ONCE(172, "NVN2 compute c0 layout of a form not handled (push %u B, %u uniform, %u storage, %u textures, %u separate textures, %u separate samplers, %u images, end %#x): fixed tables kept",
            push_len, L[1], L[2], L[3], L[4], L[5], L[6], end);
        return; }
    memset(d + 0x10, 0, end - 0x10);
    const uint8_t *psrc = S.push_cs[S.push_cs_set[1] ? 1 : 0];
    memcpy(d + 0x10, psrc, push_len);
    for (uint32_t r = 0; r < L[1]; r++) { uint64_t a = S.ubo[5][r].addr; uint32_t n = (uint32_t)S.ubo[5][r].size; memcpy(d + ub + 16 * r, &a, 8); memcpy(d + ub + 16 * r + 8, &n, 4); }
    for (uint32_t r = 0; r < L[2]; r++) { uint64_t a = S.ssbo[5][r].addr; uint32_t n = (uint32_t)S.ssbo[5][r].size; memcpy(d + sb + 16 * r, &a, 8); memcpy(d + sb + 16 * r + 8, &n, 4); }
    for (uint32_t r = 0; r < L[3]; r++) { uint64_t h = c2_handle(5, (int)(0x20 + 8 * r)); memcpy(d + hb + 8 * r, &h, 8); }
    for (uint32_t r = 0; r < L[4]; r++) { uint64_t h = c2_handle(5, (int)(0x168 + 8 * r)); memcpy(d + stx + 8 * r, &h, 8); }
    for (uint32_t r = 0; r < L[5]; r++) { uint64_t h = c2_handle(5, (int)(0x568 + 8 * r)); memcpy(d + ssm + 8 * r, &h, 8); }
    for (uint32_t r = 0; r < L[6]; r++) { uint64_t h = c2_handle(5, (int)(0x120 + 8 * r)); memcpy(d + ib + 8 * r, &h, 8); }
    static int said; if (!said++) VKLOG("NVN2 compute c0: per-shader layout built for Eden (first: push %u B, %u uniform, %u storage, %u textures, %u separate textures, %u separate samplers, %u images; %#x bytes, control size %#x)",
        push_len, L[1], L[2], L[3], L[4], L[5], L[6], end, L[7]);
}
// vk_samp_by_id without the registry lock while no sampler ID was registered with other parameters (g_samp_gen): a 32-slot texture array took the lock
// per slot, a lock the game thread takes for every texture it registers (DM_NVN_ASYNC). VkSamplers are never destroyed, so a kept handle stays valid
extern uint64_t g_samp_gen;
static VkSampler samp_cached(int sid, int *cmp) {   // r46: and the sampler's compare mode
    enum { SC = 1024 }; static struct { uint64_t gen; int sid, cmp; VkSampler s; } c[SC]; unsigned k = (unsigned)sid % SC;
    uint64_t g = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);   // read before the lookup: a registration racing it leaves the entry outdated, never wrong and current
    if (c[k].gen == g && c[k].sid == sid) { *cmp = c[k].cmp; return c[k].s; }
    VkSampler s = vk_samp_by_id(sid); c[k].gen = g; c[k].sid = sid; c[k].s = s; c[k].cmp = *cmp = vk_samp_cmp(sid); return s;
}
// r46: a sampled binding whose sampler's compare differs from the shader's Dref (vkshader_t.dref): logged once per shader, binding and direction;
// DM_VK_CMP_FIX=1 (live) gives it a sampler with the compare the shader reads with (Eglantine HWAoI sampler comparison fix)
static VkSampler cmp_check(int st, const dmsv_bind *b, int sid, int cmp, VkSampler s) {
    vkshader_t *sh = S.sh[st]; if (!sh || b->desc != RD_SAMPLED || b->binding >= 128) return s;
    int want = (int)(sh->dref[b->binding >> 6] >> (b->binding & 63) & 1); if (want == (cmp == 1)) return s;
    g_cmp_n++;
    { enum { SEEN = 512 }; static uint64_t seen[SEEN]; static int nseen; uint64_t k = sh->key ^ ((uint64_t)b->binding << 1 | (uint64_t)want) * 0x9e3779b97f4a7c15ull; int f = 0;
      for (int i = 0; i < nseen; i++) if (seen[i] == k) { f = 1; break; }
      if (!f && nseen < SEEN) { seen[nseen++] = k; VKLOG("cmp mismatch %d: shader %016llx stage %d binding %d: sampler %d compare %d, shader %s (fix %s, %llu so far)", nseen, (unsigned long long)sh->key, st, b->binding, sid, cmp,
                                                       want ? "reads with Dref" : "reads without Dref", g_cmp_fix ? "on" : "off", (unsigned long long)g_cmp_n); } }
    if (!g_cmp_fix) return s;
    enum { VC = 256 }; static struct { uint64_t gen; int sid, want; VkSampler s; } vc[VC]; unsigned k = ((unsigned)sid * 2u + (unsigned)want) % VC;
    uint64_t g = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);
    if (!(vc[k].gen == g && vc[k].sid == sid && vc[k].want == want)) { vc[k].gen = g; vc[k].sid = sid; vc[k].want = want; vc[k].s = vk_samp_cmp_variant(sid, want); }
    return vc[k].s ? vc[k].s : s;
}
static VkSampler samp_for(int st, const dmsv_bind *b, uint64_t texh) {
    int sid = 0;
    switch (b->samp) {
    case RS_TEX: sid = (int)(texh >> 20); break;
    case RS_SLOT: sid = b->samp_arg >= 0 && b->samp_arg < 128 ? (int)(S.samp[st][b->samp_arg] >> 20) : 0; break;
    case RS_ID: sid = b->samp_arg; break;
    case RS_UBO: sid = (int)(ubo_handle(st, b->samp_arg & 0xff, b->samp_arg >> 8) >> 20); break;   // r90
    default: break;
    }
    int cmp = 0; VkSampler s = sid ? samp_cached(sid, &cmp) : VK_NULL_HANDLE;
    if (s) s = cmp_check(st, b, sid, cmp, s);
    if (g_tracing) { char d[256]; void vk_samp_describe(int sid, char *out, size_t n); vk_samp_describe(sid, d, sizeof d); VKLOG("  binding %d: %s", b->binding, d); }
    return s ? s : vk_dummy_sampler();
}
// texture views by ID within a submission: a draw's texture arrays (32 slots) looked every slot up again, each through the registry's and the view table's
// locks (NEO: about 2 ms a frame). An entry holds while no texture ID is registered again and no view is dropped (g_tex_gen)
enum { TVC = 4096 };
static struct { uint64_t epoch, gen; int tid, dim, arr, num; VkImageView v; vkimg_t *im; } g_tvc[TVC];
// what a view's texels are, as gfx_vk_shader.c's integer-texel variants need it: 0 float, 1 uint (unsigned integer formats, a stencil), 2 int
static int view_num(const tex_t *t, const view_t *v) {
    const vkfmt_t *f = vk_fmt(v && v->set_format ? v->format : t->d.format); if (!f) return 0;
    if (f->depth || f->stencil) return f->stencil && (!f->depth || t->stencil || (v && v->set_dsmode && v->dsmode == 1));   // vk_tex_view's aspect
    return f->is_int ? (f->is_sint ? 2 : 1) : 0;
}
static uint64_t g_num_um, g_num_im;   // stage_set: the sampled bindings of the stage being built that got uint / int views (bit = binding index)
extern uint64_t g_tex_gen;
static inline void s64_fb_note(const vkimg_t *im) {   // s64a: a descriptor of a draw in the open pass names one of the pass's attachments
    if (!im || S.pass_open != 1) return;
    for (int i = 0; i < 9; i++) if (P_att[i].im == im) { g_s64_fb = 1; return; }
}
// bak94 (BananaNative PR #276 parity): an Eden storage image the shader only reads (its descriptor's is_written 0, gfx_vk_eden.inc eden_image) does not mark its
// texture GPU-written (gpu_w); MKW's sparse terrain arrays were taken as GPU-written. NVN2 only; DM_VK_STORAGE_RO=0: every storage binding marks it, as before
_Thread_local int g_storage_ro; static uint64_t g_storage_ro_n;
static int tex_desc_for(int st, const dmsv_bind *b, uint64_t h, VkDescriptorImageInfo *ii, int storage, vkimg_t **chosen_out) {   // the view's view_num
    if (chosen_out) *chosen_out = NULL;
    int tid = (int)(h & 0xfffff); if (g_x_texfs && st == 1 && S.sh[1] && S.sh[1]->key == g_x_texfs && (g_x_texfs_mask >> (b->binding & 63) & 1)) tid = 0; const view_t *v = NULL; const tex_t *t = NULL;
    ii->imageLayout = VK_IMAGE_LAYOUT_GENERAL; ii->sampler = storage ? VK_NULL_HANDLE : samp_for(st, b, h); ii->imageView = VK_NULL_HANDLE;
    if (storage && !g_storage_ro && tid) {
        const tex_t *wt = NULL; const view_t *wv = NULL;
        if (vk_tex_by_id(tid, &wv, &wt) && wt) vk_tex_own(vk_tex(wt));
    }
    unsigned ck = ((unsigned)tid * 2654435761u ^ (unsigned)b->dim * 97u ^ (unsigned)(b->flags & 1) ^ (storage ? 0x5a5au : 0u)) % TVC;
    if (tid && !(storage && g_vk_storage_want) && g_var_now != 3 && !g_tracing && g_tvc[ck].epoch == g_set_epoch && g_tvc[ck].gen == g_tex_gen && g_tvc[ck].tid == tid && g_tvc[ck].dim == b->dim && g_tvc[ck].arr == ((b->flags & 1) | (storage ? 2 : 0)) &&
        (!storage || g_storage_ro || (g_tvc[ck].im && g_tvc[ck].im->gpu_w))) {
        if (storage && !g_storage_ro) vk_tex_content_changed(g_tvc[ck].im);
        if (g_rdiag > 0) g_rd_n[36]++;
        ii->imageView = g_tvc[ck].v;
        if (chosen_out) *chosen_out = g_tvc[ck].im;
        if (g_tvc[ck].im) g_tvc[ck].im->last_use = mtl_last_fence() + 1;
        vk_texdump_note(g_tvc[ck].im); s64_fb_note(g_tvc[ck].im); return g_tvc[ck].num;
    }
    int num = 0;
    if (tid && g_var_now != 3 && vk_tex_by_id(tid, &v, &t) && t) {
        if (g_rdiag > 0) g_rd_n[37]++;
        if (t->d.target == NVN_TEXTURE_TARGET_BUFFER && !storage && b->dim == 1 && !(b->flags & 1)) {
            ii->imageView = vk_tbuf_rows_view(t); if (ii->imageView) num = view_num(t, NULL);
            if (g_tracing) VKLOG("  texture handle %#llx id %d: texture buffer of %u elements, nvn format %#x, pool %p+%#llx, read as 2D rows → view %p", (unsigned long long)h, tid, t->d.width, t->d.format,
                                 (const void *)t->pool, (unsigned long long)t->off, (void *)ii->imageView);
        } else {
        if (g_dither64 && st == 1 && !storage && V.has_robust2 && t->d.width == 64 && t->d.height == 64) {
            enum { DS = 32 }; static int seen[DS], ns; int f = 0; for (int i = 0; i < ns; i++) if (seen[i] == tid) { f = 1; break; }
            if (!f && ns < DS) { seen[ns++] = tid; VKLOG("dither64 %d: texture %d (64x64, nvn format %#x, target %d, levels %u) read as zeros by shader %016llx binding %d", ns, tid, t->d.format, t->d.target, t->d.levels,
                                                        S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, b->binding); }
            ii->imageView = VK_NULL_HANDLE; return 0; }
        vkimg_t *im = NULL; ii->imageView = vk_tex_view(t, v, b->dim, b->flags & 1, storage ? VK_VIEW_STORAGE : VK_VIEW_SAMPLED, &im);
        if (chosen_out) *chosen_out = im;
        if (storage && im && g_storage_ro) { uint64_t c = ++g_storage_ro_n; if (c <= 16 || !(c & (c - 1))) VKLOG("bak94: storage image read only by its shader, not marked GPU-written: %ux%ux%u nvn format %#x (%llu so far)", im->w, im->h, im->layers, im->nvn_format, (unsigned long long)c); }
        else if (storage && im) { vk_tex_content_changed(im); im->gpu_w = 1; vk_tex_gpu_mark(t); }   // r72 mark: mtl_tex_gpu_owned
        if (g_tracing) VKLOG("  texture handle %#llx id %d: %ux%u nvn format %#x target %d serial %llu pool %p+%#llx size %#llx → image %p (%ux%u fmt %d layers %u levels %u) view %p", (unsigned long long)h, tid, t->d.width, t->d.height, t->d.format, t->d.target,
                             (unsigned long long)t->serial, (const void *)t->pool, (unsigned long long)t->off, (unsigned long long)t->L.size, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->fmt : 0, im ? im->layers : 0, im ? im->levels : 0, (void *)ii->imageView);
        if (im) im->last_use = mtl_last_fence() + 1;
        s64_fb_note(im);   // s64a
        if (ii->imageView) num = view_num(t, v);
        if (ii->imageView && !(storage && g_vk_storage_want)) { g_tvc[ck].epoch = g_set_epoch; g_tvc[ck].gen = g_tex_gen; g_tvc[ck].tid = tid; g_tvc[ck].dim = b->dim; g_tvc[ck].arr = (b->flags & 1) | (storage ? 2 : 0); g_tvc[ck].v = ii->imageView; g_tvc[ck].im = im; g_tvc[ck].num = num; }
        }   // r74
    }
    if (!ii->imageView) {
        if (g_rdiag > 0) g_rd_n[38]++;
        const vkfmt_t *f = t ? vk_fmt(t->d.format) : NULL;
        ii->imageView = vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, storage, f && f->is_int); num = f && f->is_int ? (f->is_sint ? 2 : 1) : 0;
    }
    return num;
}
// Reuse within a submission (the cache is emptied when it begins, vk_exec_reset): descriptor sets by their whole content (layout, and every buffer range,
// view, sampler and texel buffer view written), and driver segments by their bytes.
enum { SETC = 8192, DRVC = 1024 };
static struct { uint64_t h, epoch; VkDescriptorSetLayout l; VkDescriptorSet set; } g_setc[SETC];
static struct { uint64_t h, epoch; VkBuffer b; VkDeviceSize o; } g_drvc[DRVC];
uint64_t g_set_hits, g_set_new, g_ns_set_build, g_ns_set_hash, g_ns_set_new;
static inline uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p; size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, b + i, 8); h = (h ^ w) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static int g_drv_fresh, g_ind_c0 = -1; static VkBuffer g_drv_lb; static VkDeviceSize g_drv_lo; static uint64_t g_ind_c0_n;
static void drv_shared(int st, int bank, VkBuffer *buf, VkDeviceSize *off) {   // the driver segment: built, then one copy per distinct content in the submission
    uint8_t d[0x1000]; drv_segment(st, bank, d);
    const VkDeviceSize sz = drv_segment_size(st, bank);
    if (g_drv_fresh && st == 5 && bank == 0) { uint8_t *p = vk_scratch(sz, V.props.limits.minUniformBufferOffsetAlignment, buf, off); memcpy(p, d, (size_t)sz); g_drv_lb = *buf; g_drv_lo = *off; return; }
    const size_t hash_len = is_push_bank(bank) ? (size_t)(st == 5 ? 2 : 6) * DMSH_PUSH_SIZE : bank == 2 ? 0x968 : (size_t)sz;
    const uint64_t sb_seed = bank == 0 ? (uint64_t)(uint32_t)storage_table_offset(st) << 40 : 0;
    uint64_t h = fnv(0xcbf29ce484222325ull ^ ((uint64_t)(unsigned)bank << 32) ^ sb_seed ^ ((uint64_t)sz << 48), d, hash_len); unsigned k = (unsigned)(h % DRVC);
    if (g_drvc[k].epoch == g_set_epoch && g_drvc[k].h == h && !g_x_nodrvc) { *buf = g_drvc[k].b; *off = g_drvc[k].o; return; }
    uint8_t *p = vk_scratch(sz, V.props.limits.minUniformBufferOffsetAlignment, buf, off); memcpy(p, d, (size_t)sz);
    g_drvc[k].h = h; g_drvc[k].epoch = g_set_epoch; g_drvc[k].b = *buf; g_drvc[k].o = *off;
}
static void cbuf_watch(int st, const vkshader_t *s, int reg, uint64_t a, uint64_t n, const VkDescriptorBufferInfo *bi, int shadow) {
    extern uint64_t g_ubd_watch, g_ubd_gen; extern int g_ubd_wn; void vk_watch_poll(const char *where);
    if (!g_ubd_watch || g_ubd_wn <= 0 || g_ubd_watch < a || g_ubd_watch + 4 > a + n) return;
    vk_watch_poll("draw"); uint8_t w[4]; float v; vk_ubd_read(g_ubd_watch, 4, w); memcpy(&v, w, 4); g_ubd_wn--;
    VKLOG("ubd watch: draw %llu present %llu pass %d stage %d shader %016llx c%d guest %#llx +%#llx (size %#llx) reads %g; host buffer %#llx offset %#llx range %#llx%s (dynamic offset added at bind), update gen %llu",
          (unsigned long long)g_vkst.draws, (unsigned long long)g_tex_frame, g_sub_pass - 1, st, (unsigned long long)s->key, reg, (unsigned long long)a, (unsigned long long)(g_ubd_watch - a),
          (unsigned long long)n, v, (unsigned long long)(uintptr_t)bi->buffer, (unsigned long long)bi->offset, (unsigned long long)bi->range, shadow ? " shadow" : "", (unsigned long long)g_ubd_gen);
}
static uint64_t g_usnp_n[4];
static const uint8_t *ubosnap_bytes(int st, int reg, uint64_t a, uint64_t n) {
    if (st < 0 || st >= 6 || reg < 0 || reg >= 16 || !n) return NULL;
    const uint64_t ref = S.ubo_snap[st][reg]; if (!ref) return NULL;
    uint32_t *state = NULL; const uint8_t *sn = nvn_ubosnap_get2(ref, a, n, &state);
    if (!sn) { __atomic_fetch_add(&g_usnp_n[3], 1, __ATOMIC_RELAXED); return NULL; }
#if defined(DM_SNAPRYU)
    // In OoT these two c3 ranges are rewritten between enqueue and GPU
    // consumption. Equality at the CPU bind is not a lifetime guarantee.
    // Use the validated submit copy through cbuf_desc's per-fence scratch
    // path, including the same deferred-update overlay as the CPU reader.
    if (reg == 0 && ((st == 5 && n == 0x3500) || (st == 0 && n == 0x10000)) &&
        nvnh_oot_gpu_active() && vk_eden_mode()) {
        static unsigned seen;
        if (!(seen & (1u << st))) {
            seen |= 1u << st;
            VKLOG("OoT R12: bound submit snapshot for stage %d c3 (%llu bytes)", st, (unsigned long long)n);
        }
        return sn;
    }
#endif
    uint32_t s = __atomic_load_n(state, __ATOMIC_ACQUIRE);
    if (!s) {
        s = memcmp(sn, (const void *)(uintptr_t)a, (size_t)n) ? 2 : 1; __atomic_store_n(state, s, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_usnp_n[0], 1, __ATOMIC_RELAXED);
        if (s == 1) __atomic_fetch_add(&g_usnp_n[1], 1, __ATOMIC_RELAXED);
        else { const uint64_t u = __atomic_add_fetch(&g_usnp_n[2], 1, __ATOMIC_RELAXED);
            if (u <= 32 || !(u & (u - 1))) { uint64_t d = 0; while (d < n && sn[d] == ((const uint8_t *)(uintptr_t)a)[d]) d++;
                VKLOG("ubosnap: stage %d uniform buffer %d at %#llx +%#llx was written after its submit (first byte that differs +%#llx): the draws read the submit's bytes (present %llu; %llu such buffers so far, %llu the same, %llu gone; DM_VK_UBO_SNAP=0 off)",
                      st, reg, (unsigned long long)a, (unsigned long long)n, (unsigned long long)d, (unsigned long long)g_tex_frame, (unsigned long long)u, (unsigned long long)g_usnp_n[1], (unsigned long long)g_usnp_n[3]); } }
    }
    return s == 2 ? sn : NULL;
}
extern uint64_t g_ubd_gen;
static struct { uint64_t epoch, addr, size, snap, ubd; uint32_t pgen; VkDescriptorBufferInfo bi; } g_ubo_memo[6][16];
#if defined(DM_SNAPRYU)
// OoT's fullscreen lighting and final composite use c3 for per-draw
// constants. Nested lists can have no submit marker for this small block.
static inline int oot_light_c3(const vkshader_t *s) {
    if (!s) return 0;
    switch (s->key) {
    case UINT64_C(0x5e44f9078a8a29dc): // tree shadow
    case UINT64_C(0x741cf40fbb5702f5): // local shadow
    case UINT64_C(0x888c1068ac8f7043): // fog composite
    case UINT64_C(0x99d1ecbf2947464b): // final colour, exposure at +0x38
        return nvnh_oot_gpu_active() && vk_eden_mode();
    default: return 0;
    }
}
#endif
static void cbuf_desc(int st, const vkshader_t *s, const dmsv_bind *b, VkDescriptorBufferInfo *bi) {
    const int reg = b->reg;
    const p_bind_buf *u = reg >= 0 && reg < 16 ? &S.ubo[st][reg] : NULL;
    int latch = 0;
#if defined(DM_SNAPRYU)
    latch = st == 1 && reg == 0 && u && u->size && u->size <= 4096 && oot_light_c3(s);
#endif
    const int umemo = !latch && !g_var_now && !g_ubolog_key && !g_ubd_watch && st >= 0 && st < 6 && u && u->addr;
    const uint32_t pgen = umemo ? vk_pool_gen() : 0;
    if (umemo) {
        typeof(g_ubo_memo[0][0]) *const m = &g_ubo_memo[st][reg];
        if (m->epoch == g_set_epoch && m->addr == u->addr && m->size == u->size &&
            m->snap == S.ubo_snap[st][reg] && m->ubd == g_ubd_gen && m->pgen == pgen && m->bi.buffer) {
            *bi = m->bi; return;
        }
    }
    uint64_t n = u && u->size ? (u->size > 65536 ? 65536 : u->size) : 65536; VkBuffer buf; VkDeviceSize off;
    uint64_t ua = u ? u->addr : 0;
    vkpool_t *p = g_var_now != 9 && ua ? (vk_pool_of(ua, n) ?: vk_pool_of(ua, 1)) : NULL;   // r78: as far as it reads
    if (!p && g_var_now != 9 && ua && dm_sdk_ounce()) {
        uint64_t pavail = 0, pa = nvn_vpool_phys(ua, &pavail);
        if (pa && pavail) {
            uint64_t want = n < pavail ? n : pavail;
            p = vk_pool_of(pa, want) ?: vk_pool_of(pa, 1);
            if (p) {
                static int vp_ubo_said;
                if (vp_ubo_said++ < 8) VKLOG("NVN2: resolved virtual-pool UBO %#llx -> physical %#llx (mapped %#llx B, stage %d c%d)", (unsigned long long)ua, (unsigned long long)pa, (unsigned long long)pavail, st, reg + 3);
                ua = pa;
                if (n > pavail) n = pavail;
            }
        }
    }
    if (!p) { *bi = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; return; }
    buf = p->buf; off = ua - p->lo; if (off + n > p->hi - p->lo) n = p->hi - p->lo - off;
    ubo_log(s, st, reg, ua, n);
#if defined(DM_SNAPRYU)
    // Match CPU descriptor resolution, including pending UpdateUniformBuffer
    // writes. Never freeze an arbitrary storage buffer or virtual mapping.
    if (latch && ua == u->addr && n == u->size && p->zero_copy && !p->shadow &&
        !p->bridge && !(p->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL)) &&
        !(off % V.props.limits.minUniformBufferOffsetAlignment)) {
        const uint8_t *base = nvn_ubosnap_get2(S.ubo_snap[st][reg], ua, n, NULL);
        uint8_t *dst = vk_scratch(n, V.props.limits.minUniformBufferOffsetAlignment, &buf, &off);
        vk_ubd_read_from(ua, n, dst, base);
        *bi = (VkDescriptorBufferInfo){buf, off, n};
        cbuf_watch(st, s, reg, ua, n, bi, 1);
        static unsigned logged;
        if (!logged++) VKLOG("OoT R12: lighting c3 latched for GPU replay (first shader %016llx, %llu bytes)",
                             (unsigned long long)s->key, (unsigned long long)n);
        return;
    }
#endif
    { const uint8_t *sn = ubosnap_bytes(st, reg, ua, n);
      if (sn) { enum { NC = 64 }; static _Thread_local struct { uint64_t ref, a, n, gen, sub; VkBuffer b; VkDeviceSize o; } c[NC];
        const uint64_t ref = S.ubo_snap[st][reg], sub = mtl_last_fence(); const unsigned k = (unsigned)((ref ^ n * 0x9E3779B97F4A7C15ull) >> 7) % NC;
        if (c[k].ref == ref && c[k].a == u->addr && c[k].n == n && c[k].gen == g_ubd_gen && c[k].sub == sub) { buf = c[k].b; off = c[k].o; }
        else { uint8_t *d = vk_scratch(n, V.props.limits.minUniformBufferOffsetAlignment, &buf, &off); vk_ubd_read_from(u->addr, n, d, sn);
            c[k].ref = ref; c[k].a = u->addr; c[k].n = n; c[k].gen = g_ubd_gen; c[k].sub = sub; c[k].b = buf; c[k].o = off; }
        *bi = (VkDescriptorBufferInfo){buf, off, n}; cbuf_watch(st, s, reg, u->addr, n, bi, 1);
        if (umemo) g_ubo_memo[st][reg] = (typeof(g_ubo_memo[0][0])){g_set_epoch, u->addr, u->size, S.ubo_snap[st][reg], g_ubd_gen, vk_pool_gen(), *bi};
        return; } }
    if (vk_ubd_shadow(u->addr, n, &buf, &off)) { *bi = (VkDescriptorBufferInfo){buf, off, n}; cbuf_watch(st, s, reg, u->addr, n, bi, 1);
        if (umemo) g_ubo_memo[st][reg] = (typeof(g_ubo_memo[0][0])){g_set_epoch, u->addr, u->size, S.ubo_snap[st][reg], g_ubd_gen, vk_pool_gen(), *bi};
        return; }   // deferred updates in it: their shadow
    VkDeviceSize al = V.props.limits.minUniformBufferOffsetAlignment; if (off % al) VKRED_ONCE(40, "uniform buffer at an offset not aligned to %llu", (unsigned long long)al);
    *bi = (VkDescriptorBufferInfo){buf, off - off % al, n + off % al};
    cbuf_watch(st, s, reg, u->addr, n, bi, 0);
    if (umemo) g_ubo_memo[st][reg] = (typeof(g_ubo_memo[0][0])){g_set_epoch, u->addr, u->size, S.ubo_snap[st][reg], g_ubd_gen, vk_pool_gen(), *bi};
}
// The set a stage's last draw got, and what it was built from. Between two draws most stages change no texture, sampler, image or storage buffer, only
// the offsets of their constant buffers, which go to the bind (dynamic uniform buffers). Then nothing is collected or hashed: the constant buffers alone are
// looked at again, and their buffer and range must be the same (the offset too for one that is not dynamic). It holds within one submission (the sets and
// the driver segments' copies are its own) while the stage's shader and bindings (g_bind_gen, g_ubo_gen; only real changes count), the texture IDs (g_tex_gen),
// sampler IDs (g_samp_gen), memory pools (vk_pool_gen) and the base instance (the driver segment's c0 + 0x644) are unchanged. Images keep the last_use the
// first build gave them: the fence it names is the same for the whole submission. Not for compute (its driver segment holds the dispatch size and its storage
// buffers are marked written), nor for a shader that reads handles or addresses from uniform buffer memory (that memory changes under the same bindings).
// DM_VK_X_NOSETMEMO=1 (live): always collected. DM_VK_X_SETVERIFY=1 (live): one hit in 64 is collected anyway and compared, [RED] on a difference
enum { MEMO_CB = 16 };
typedef struct { vkshader_t *s; uint64_t epoch, bind, ubo, ubd, tex, samp, h, um, im; uint32_t pool, binst, dofs[96]; int ncb; uint8_t ci[MEMO_CB], cpos[MEMO_CB]; VkDescriptorBufferInfo cd[MEMO_CB]; VkDescriptorSet set; int pofs; pofs_slot_t ps[8]; } set_memo_t;   // r152b ps: the r133 slots its build found
static set_memo_t g_smemo[5];   // r69: was [3] (tessellation stages 3, 4)
 static uint64_t g_bind_gen[6], g_ubo_gen[6];   // a stage's handles or storage buffers changed (bind_handles_rec, OP_BIND_SSBO), its uniform buffers (OP_BIND_UBO)
uint64_t g_set_memo, g_set_memo_bad;   // memo hits, and differences the verify mode found
extern uint64_t g_ubd_gen; uint32_t vk_pool_gen(void);
static int set_memo_ok(vkshader_t *s) {
    if (!s->setmemo) { int ok = 1, ncb = 0;
        for (int i = 0; i < s->nbind; i++) { const dmsv_bind *b = &s->b[i]; ncb += b->kind == RK_CBUF;
            ok &= b->kind != RK_SBUF_UBO && b->kind != RK_UBO_PTR && b->kind != RK_TEX_UBO && b->kind != RK_IMG_UBO && b->kind != RK_TBUF_UBO && b->samp != RS_UBO && i < 256; }
        s->setmemo = ok && ncb <= MEMO_CB ? 1 : 2; }
    return s->setmemo == 1;
}
static int set_memo_get(int st, vkshader_t *s, uint32_t *dofs) {
    set_memo_t *m = &g_smemo[st];
    if (m->s != s || (st < 2 && m->pofs != POFS_TAG(st)) || m->epoch != g_set_epoch || m->bind != g_bind_gen[st] || m->tex != g_tex_gen || m->samp != __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE) || m->pool != vk_pool_gen() || m->binst != g_draw_binst) return 0;
    if (m->ubo != g_ubo_gen[st] || m->ubd != g_ubd_gen) {   // the constant buffers again: most draws move only their offsets
        for (int c = 0; c < m->ncb; c++) { VkDescriptorBufferInfo d; cbuf_desc(st, s, &s->b[m->ci[c]], &d);
            if (d.buffer != m->cd[c].buffer || d.range != m->cd[c].range || (m->cpos[c] == 0xff && d.offset != m->cd[c].offset)) return 0;
            if (m->cpos[c] != 0xff) m->dofs[m->cpos[c]] = (uint32_t)d.offset; }
        m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; }
    memcpy(dofs, m->dofs, sizeof *dofs * (size_t)s->ndyn); g_num_um = m->um; g_num_im = m->im;
    if (st < 2 && g_pofs_st[st]) memcpy(g_pofs_slot[st], m->ps, sizeof m->ps);   // r152b: not the slots of whatever shader was built last (one without a memo)
    return 1;
}
// dofs (at least s->ndyn entries): the dynamic offsets of the set's dynamic uniform buffers, in binding order as vkCmdBindDescriptorSets takes them
static void zero_preflight_stage(int st,vkshader_t *shader) {
    if (!shader) return;
    for (int i=0;i<shader->nbind;i++) {
        const dmsv_bind *b=&shader->b[i];
        if (b->kind!=RK_IMG && b->kind!=RK_IMG_UBO) continue;
        uint64_t h=b->kind==RK_IMG ? (b->reg>=0 && b->reg<32 ? S.img[st][b->reg] : 0) : ubo_handle(st,b->reg,b->off);
        const tex_t *t=NULL;const view_t *v=NULL;int tid=(int)(h&0xfffff);
        if (tid && vk_tex_by_id(tid,&v,&t) && t) vk_tex_own(vk_tex(t));
    }
}
static VkDescriptorSet stage_set(int st, vkshader_t *s, uint32_t *dofs) {
    int memo = st < 5 && !g_x_nosetmemo && !g_tracing && !g_var_now && !g_x_texfs && !g_x_nosetc && !g_x_nodrvc && !g_ubolog_key && !g_ubd_watch && g_td_off < 0 && set_memo_ok(s), verify = 0;
    uint32_t vd[96]; uint64_t vum = 0, vim = 0;   // verify: what the memo gave
    if (memo && set_memo_get(st, s, dofs)) { static unsigned nv; if (!g_x_setverify || ++nv % 64) { g_set_memo++; return g_smemo[st].set; }
        verify = 1; memcpy(vd, dofs, sizeof *dofs * (size_t)s->ndyn); vum = g_num_um; vim = g_num_im; }
    uint64_t gtex = g_tex_gen, gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE); uint32_t gpool = vk_pool_gen();   // before collecting: a change racing it (game thread) leaves the memo outdated
    const int prof = dm_perf_log_on();
    VkDescriptorSet set = VK_NULL_HANDLE; struct { uint32_t b, o; int i; } dp[96]; int nd = 0; uint64_t tb0 = prof ? tick() : 0;
    int pw_[96]; uint8_t pc_[96]; memset(pc_, 0, sizeof pc_);   // r133: a converted constant buffer's write
    VkWriteDescriptorSet w[96]; VkDescriptorBufferInfo bi[96]; VkDescriptorImageInfo ii[96 * 4]; VkBufferView bv[96]; uint32_t nw = 0, nii = 0;
    int ncb = 0; uint8_t mci[MEMO_CB]; VkDescriptorBufferInfo mcd[MEMO_CB];   // the constant buffers, for the memo
    g_num_um = g_num_im = 0;
    for (int i = 0; i < s->nbind && nw < 96; i++) {
        const dmsv_bind *b = &s->b[i];
        VkWriteDescriptorSet *wr = &w[nw]; memset(wr, 0, sizeof *wr);
        wr->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr->dstSet = set; wr->dstBinding = b->binding; wr->descriptorCount = 1;
        VkBuffer buf; VkDeviceSize off, len;
        switch (b->kind) {
        case RK_SUPPORT: bi[nw] = (VkDescriptorBufferInfo){vk_support_buffer(), 0, 65536}; break;
        // raw global memory (dmsh_abi.h DMSH_GMEM_*): the pool table (gfx_vk_core.c vk_gmem_map, the pools' device addresses); the shader's write log gets a cleared buffer
        // of its own, never the shared zero buffer, which the shader writes (read after the submission: gfx_vk_core.c gml_copy_back)
        case RK_GMEM_MAP: { VkDeviceSize n; if (vk_gmem_map(&buf, &n)) bi[nw] = (VkDescriptorBufferInfo){buf, 0, n};
            else { VKRED_ONCE(93, "a shader reads global memory through the pool table, and the device has no buffer device address: those reads give 0 and stores are dropped"); bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; }
            break; }
        case RK_GMEM_LOG: { const VkDeviceSize n = ((VkDeviceSize)1 << DMSH_GMEM_LOG_LOG2) * 4 + 4; uint8_t *z = vk_scratch(n, V.props.limits.minStorageBufferOffsetAlignment, &buf, &off); memset(z, 0, n); vk_gml_note((const uint32_t *)z); bi[nw] = (VkDescriptorBufferInfo){buf, off, n}; break; }
        case RK_C1: vk_shader_c1(s, &buf, &off, &len); bi[nw] = (VkDescriptorBufferInfo){buf, off, len}; break;
        case RK_CBUF: cbuf_desc(st, s, b, &bi[nw]); if (ncb < MEMO_CB) { mci[ncb] = (uint8_t)i; mcd[ncb++] = bi[nw]; } break;
        case RK_DRV: { VkBuffer sb; VkDeviceSize so; drv_shared(st, b->reg, &sb, &so); bi[nw] = (VkDescriptorBufferInfo){sb, so, 0x1000}; break; }
        case RK_SBUF: case RK_UBO_PTR: case RK_SBUF_UBO: {
            uint64_t a = 0, n = 0;
            if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16) { a = S.ssbo[st][b->reg].addr; n = S.ssbo[st][b->reg].size; }
            else if (b->kind == RK_UBO_PTR && b->reg >= 0 && b->reg < 16) { a = S.ubo[st][b->reg].addr; n = S.ubo[st][b->reg].size; }
            else if (b->kind == RK_SBUF_UBO) { a = (uint64_t)ubo_word(st, b->reg, b->off) | (uint64_t)ubo_word(st, b->reg, b->off + 4) << 32; }
            vkpool_t *p = a ? ((n ? vk_pool_of(a, n) : NULL) ?: vk_pool_of(a, 1)) : NULL;   // r78: as far as it reads
            if (p) { buf = p->buf; off = a - p->lo; if (!n || off + n > p->hi - p->lo) n = p->hi - p->lo - off;
                { const VkDeviceSize mx = V.props.limits.maxStorageBufferRange; if (mx > SB_ALIGN && n + SB_ALIGN > mx) n = mx - SB_ALIGN; }   // s12: the rest of a chunk one mapped view long can pass the device's range
                // bound from the 256-byte boundary below it, the boundary the translator offsets every access from (shader_vk.py SB_ALIGN; a multiple of any device's minimum alignment)
                const VkDeviceSize al = SB_ALIGN; if (V.props.limits.minStorageBufferOffsetAlignment > al) VKRED_ONCE(41, "storage buffer alignment %llu above %llu", (unsigned long long)V.props.limits.minStorageBufferOffsetAlignment, (unsigned long long)al);
                bi[nw] = (VkDescriptorBufferInfo){buf, off - off % al, n + off % al};
                if (st == 5 && b->kind != RK_UBO_PTR) { void vk_gpu_wrote(uint64_t a, uint64_t n); vk_gpu_wrote(a, n); }   // a dispatch's storage buffers: taken as written
                else if (b->kind == RK_SBUF && (b->flags & 4)) { void vk_sub_wrote(uint64_t a, uint64_t n); vk_sub_wrote(a, n); }   // a draw's, when its shader writes it: copied back (copied pools)
                else if (b->kind == RK_SBUF_UBO && (b->flags & 4)) { extern uint64_t g_sbufu_w; g_sbufu_w++; }   // one named in uniform memory: not copied back (no size), counted (gfx_vk_core.c's copied pools line)
            } else bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536};
            break; }
        case RK_TEX: case RK_TEX_UBO: case RK_TEX_C2A: {
            int cnt = b->count ? b->count : 32; if (nii + (uint32_t)cnt > sizeof ii / sizeof *ii) cnt = 1;
            for (int k = 0; k < cnt; k++) {
                uint64_t h = b->kind == RK_TEX ? (b->reg >= 0 && b->reg < 256 ? S.tex[st][b->reg] : 0) :
                             b->kind == RK_TEX_UBO ? ubo_handle(st, b->reg, b->off + 8 * k) : (b->off >= 0 ? c2_handle(st, b->off + 8 * k) : 0);
                int num = tex_desc_for(st, b, h, &ii[nii + k], 0, NULL);
                if (num && i < 64) { if (num == 1) g_num_um |= 1ull << i; else g_num_im |= 1ull << i; }
            }
            wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt; wr->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; nw++;
            continue; }
        case RK_IMG: case RK_IMG_UBO: {
            uint64_t h = b->kind == RK_IMG ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : ubo_handle(st, b->reg, b->off);
            tex_desc_for(st, b, h, &ii[nii], 1, NULL); wr->pImageInfo = &ii[nii++]; wr->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++;
            continue; }
        case RK_TBUF: case RK_TBUF_UBO: case RK_IMG_TBUF: {
            uint64_t h = b->kind == RK_TBUF ? (b->reg >= 0 && b->reg < 256 ? S.tex[st][b->reg] : 0) : b->kind == RK_IMG_TBUF ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : ubo_handle(st, b->reg, b->off);
            const view_t *v; const tex_t *t = NULL; int tid = (int)(h & 0xfffff);
            bv[nw] = tid && vk_tex_by_id(tid, &v, &t) && t && t->d.target == NVN_TEXTURE_TARGET_BUFFER ? vk_tbuf_view(t) : VK_NULL_HANDLE;
            if (!bv[nw] && t && b->kind != RK_IMG_TBUF && t->d.target == NVN_TEXTURE_TARGET_BUFFER) bv[nw] = vk_tbuf_copy_view(t);   // r75: below the texel-buffer alignment
            if (!bv[nw]) bv[nw] = vk_dummy_tbuf(b->kind == RK_IMG_TBUF);
            else if (b->kind != RK_IMG_TBUF && i < 64) { int num = view_num(t, NULL); if (num == 1) g_num_um |= 1ull << i; else if (num == 2) g_num_im |= 1ull << i; }   // texel buffers read their words alike
            else if (b->kind == RK_IMG_TBUF) { void vk_sub_wrote(uint64_t a, uint64_t n); vk_sub_wrote((uint64_t)(uintptr_t)t->mem, t->L.size); }   // a storage texel buffer: copied back (copied pools)
            wr->pTexelBufferView = &bv[nw]; wr->descriptorType = b->kind == RK_IMG_TBUF ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; nw++;
            continue; }
        default: {   // unknown: the descriptor type it was declared with, filled with what reads zero
            if (b->desc == RD_UBO || b->desc == RD_SSBO) bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536};
            else if (b->desc == RD_SAMPLED || b->desc == RD_STORAGE) {
                ii[nii] = (VkDescriptorImageInfo){b->desc == RD_SAMPLED ? vk_dummy_sampler() : VK_NULL_HANDLE, vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, b->desc == RD_STORAGE, 0), VK_IMAGE_LAYOUT_GENERAL};
                int cnt = b->count ? b->count : 32; for (int k = 1; k < cnt && nii + k < sizeof ii / sizeof *ii; k++) ii[nii + k] = ii[nii];
                wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
                wr->descriptorType = b->desc == RD_SAMPLED ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++; continue;
            } else if (b->desc == RD_TBUF || b->desc == RD_STORAGE_TBUF) { bv[nw] = vk_dummy_tbuf(b->desc == RD_STORAGE_TBUF); wr->pTexelBufferView = &bv[nw];
                wr->descriptorType = b->desc == RD_TBUF ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER; nw++; continue; }
            else continue;
        }
        }
        wr->pBufferInfo = &bi[nw]; wr->descriptorType = b->desc == RD_SSBO ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (s->dyn[i]) {   // the offset goes to the bind, so the set's content (and its reuse) does not depend on it
            if (bi[nw].offset > UINT32_MAX) VKRED_ONCE(42, "dynamic uniform buffer offset past 4 GB");
            int j = nd++; while (j > 0 && dp[j - 1].b > b->binding) { dp[j] = dp[j - 1]; j--; }
            dp[j].b = b->binding; dp[j].o = (uint32_t)bi[nw].offset; dp[j].i = i; bi[nw].offset = 0; wr->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            if (st < 2 && g_pofs_st[st] && b->kind == RK_CBUF && i < 96) { pc_[i] = 1; pw_[i] = (int)nw; }   // r133
        }
        nw++;
    }
    for (int j = 0; j < nd; j++) dofs[j] = dp[j].o;
    if (st < 2 && g_pofs_st[st]) for (int j = 0; j < 8; j++) {   // r133: the converted buffers get a 64 KB range (as far as their buffer goes)
        pofs_slot_t *q = &g_pofs_slot[st][j]; memset(q, 0, sizeof *q);
        if (j >= nd || dp[j].i >= 96 || !pc_[dp[j].i] || (g_pofs_m[st] && !(g_pofs_m[st] >> j & 1))) continue;   // r134: slot mask
        VkDescriptorBufferInfo *x = &bi[pw_[dp[j].i]]; VkDeviceSize sz = vk_buf_size(x->buffer), R = sz < 65536 ? sz : 65536;
        if (!sz || x->range > R || dp[j].o + x->range > sz) continue;
        q->buf = x->buffer; q->N = x->range; q->R = R; q->S = sz; q->conv = 1; x->range = R; }
    if (g_tracing) for (int j = 0; j < nd; j++) VKLOG("  stage %d binding %u: dynamic offset %u", st, dp[j].b, dp[j].o);
    if (g_tracing) for (uint32_t i = 0; i < nw; i++) {   // the refused draw (bisection): every descriptor it is given
        const VkWriteDescriptorSet *x = &w[i];
        if (x->pBufferInfo) VKLOG("  stage %d binding %u type %d: buffer %p +%llu size %llu", st, x->dstBinding, x->descriptorType, (void *)x->pBufferInfo->buffer, (unsigned long long)x->pBufferInfo->offset, (unsigned long long)x->pBufferInfo->range);
        else if (x->pImageInfo) for (uint32_t k = 0; k < x->descriptorCount && k < 4; k++) VKLOG("  stage %d binding %u[%u] type %d: view %p sampler %p", st, x->dstBinding, k, x->descriptorType, (void *)x->pImageInfo[k].imageView, (void *)x->pImageInfo[k].sampler);
        else if (x->pTexelBufferView) VKLOG("  stage %d binding %u type %d: texel buffer view %p", st, x->dstBinding, x->descriptorType, (void *)x->pTexelBufferView[0]);
    }
    // the set's content, then an earlier identical set of this submission or a new one
    uint64_t tb1 = prof ? tick() : 0; if (prof) g_ns_set_build += tb1 - tb0;
    uint64_t h = fnv(0xcbf29ce484222325ull, &s->dsl, sizeof s->dsl);
    for (uint32_t i = 0; i < nw; i++) {
        const VkWriteDescriptorSet *x = &w[i]; h = fnv(h, &x->dstBinding, 4); h = fnv(h, &x->descriptorType, 4); h = fnv(h, &x->descriptorCount, 4);
        if (x->pBufferInfo) h = fnv(h, x->pBufferInfo, sizeof *x->pBufferInfo);
        else if (x->pImageInfo) h = fnv(h, x->pImageInfo, sizeof *x->pImageInfo * x->descriptorCount);
        else if (x->pTexelBufferView) h = fnv(h, x->pTexelBufferView, sizeof *x->pTexelBufferView);
    }
    unsigned k = (unsigned)(h % SETC); uint64_t tb2 = prof ? tick() : 0; if (prof) g_ns_set_hash += tb2 - tb1;
    if (g_setc[k].epoch == g_set_epoch && g_setc[k].h == h && g_setc[k].l == s->dsl && !g_tracing && !g_x_nosetc) { g_set_hits++; set = g_setc[k].set; }
    else { set = vk_alloc_set(s->dsl); g_set_new++;
        for (uint32_t i = 0; i < nw; i++) w[i].dstSet = set;
        vkUpdateDescriptorSets(V.dev, nw, w, 0, NULL);
        g_setc[k].h = h; g_setc[k].epoch = g_set_epoch; g_setc[k].l = s->dsl; g_setc[k].set = set; if (prof) g_ns_set_new += tick() - tb2; }
    // verify: the same content (hash), integer-texel bindings and dynamic offsets as the memo gave. A lone difference in dofs alone can be a driver segment
    // copied again after its g_drvc entry was taken by another (the memo's copy is as good); anything repeated is a dependency the memo misses
    if (verify && (h != g_smemo[st].h || g_num_um != vum || g_num_im != vim || memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn))) { g_set_memo_bad++; static int n;
        if (n++ < 20) VKLOG("[RED] descriptor set memo: stage %d shader %016llx: a fresh set differs from the memo's (hash %016llx / %016llx, um %#llx / %#llx, im %#llx / %#llx, dynamic offsets %s)", st, (unsigned long long)s->key,
                            (unsigned long long)h, (unsigned long long)g_smemo[st].h, (unsigned long long)g_num_um, (unsigned long long)vum, (unsigned long long)g_num_im, (unsigned long long)vim, memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn) ? "differ" : "same"); }
    if (memo) { set_memo_t *m = &g_smemo[st];   // (set_memo_ok: at most MEMO_CB constant buffers)
        m->s = s; m->epoch = g_set_epoch; m->bind = g_bind_gen[st]; m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; m->tex = gtex; m->samp = gsamp; m->pool = gpool; m->binst = g_draw_binst;
        m->h = h; m->um = g_num_um; m->im = g_num_im; m->set = set; m->pofs = st < 2 ? POFS_TAG(st) : 0; if (st < 2) memcpy(m->ps, g_pofs_slot[st], sizeof m->ps); memcpy(m->dofs, dofs, sizeof *dofs * (size_t)s->ndyn); m->ncb = ncb; memcpy(m->ci, mci, (size_t)ncb); memcpy(m->cd, mcd, sizeof *mcd * (size_t)ncb);
        for (int c = 0; c < ncb; c++) { m->cpos[c] = 0xff; for (int j = 0; j < nd; j++) if (dp[j].i == mci[c]) m->cpos[c] = (uint8_t)j; } }
    return set;
}

// ---------------- draws ----------------
// What the draws of the command buffer being recorded set last: a draw that would set the same again records nothing. Vulkan keeps dynamic state and
// bindings for the whole command buffer, across render passes and across pipelines that declare the same dynamic state (every one of ours, build_pipeline);
// a new command buffer (g_cmd_gen, gfx_vk_core.c) starts empty. Xenoblade Chronicles 3 docked: ~1,900 draws a frame, each with 10 dynamic-state calls and
// its binds, most the same as the draw before; the driver's time grows with what is recorded (vkEndCommandBuffer too). DM_VK_X_NOBC=1: everything every draw
extern uint64_t g_cmd_gen;
static struct { uint64_t gen; VkViewport vp; VkRect2D sc; float bc[4]; int sm[2], sw[2], sr[2], line; p_poly_offset po; VkPipelineLayout lay; uint32_t nsets, ndofs;
                VkDescriptorSet sets[5]; uint32_t dofs[3 * 96]; VkBuffer vb[17]; VkDeviceSize vo[17]; VkBuffer ib; VkDeviceSize io; VkIndexType it; } g_bc;

static int bc_fresh(void) { if (g_bc.gen != g_cmd_gen || g_x_nobc) { memset(&g_bc, 0, sizeof g_bc); g_bc.gen = g_cmd_gen; g_bc.it = (VkIndexType)-1; return 1; } return 0; }
#define BC_SAME(field, val) (!fresh && !memcmp(&g_bc.field, &(val), sizeof g_bc.field))
static void bc_index(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkIndexType t) {
    int fresh = bc_fresh(); if (!fresh && g_bc.ib == b && g_bc.io == o && g_bc.it == t) return;
    vkCmdBindIndexBuffer(cb, b, o, t); g_bc.ib = b; g_bc.io = o; g_bc.it = t; g_r131.ibind++;
}
static void r135_force(VkCommandBuffer cb, int indexed) {   // r135 DM_VK_X_VB / DM_VK_X_IB: the binds made again as they are (g_bc holds them)
    if (g_x_vb) for (uint32_t b = 0; b < 17; b++) if (g_bc.vb[b]) { vkCmdBindVertexBuffers(cb, b, 1, &g_bc.vb[b], &g_bc.vo[b]); g_r135.vb++; break; }
    if (g_x_ib && indexed && g_bc.ib) { vkCmdBindIndexBuffer(cb, g_bc.ib, g_bc.io, g_bc.it); g_r135.ib++; }
}
static VkViewport make_vk_viewport(int idx) {
    const int k = idx >= 0 && idx < 16 ? idx : 0;
    float x = S.vp[k][0], y = S.vp[k][1], w = S.vp[k][2], h = S.vp[k][3];
    if (w == 0 && h == 0) { w = (float)S.pass_w; h = (float)S.pass_h; }
    if (k == 0) r80_vp((int)S.pass_w, (int)S.pass_h, w, h);   // r80 (diagnostic)
    float dn = (S.dr_m_set >> k & 1) ? S.dnear_m[k] : S.dnear;
    float df = (S.dr_m_set >> k & 1) ? S.dfar_m[k] : S.dfar;
    VkViewport vp = {x, y, w, h, dn, df};
    if (g_lower_left && !g_flipy) { vp.y = (float)S.pass_h - y; vp.height = -h; }
    else if (!g_lower_left && g_flipy) { vp.y = y + h; vp.height = -h; }
    { uint32_t sw; memcpy(&sw, S.vp_sw[k], 4);
      if (sw == 0x100) { vp.y += vp.height; vp.height = -vp.height; }
      else if (sw) VKRED_ONCE(81, "viewport swizzle %d,%d,%d,%d not implemented (drawn unswizzled)", S.vp_sw[k][0], S.vp_sw[k][1] ^ 2, S.vp_sw[k][2] ^ 4, S.vp_sw[k][3] ^ 6); }
    if (vp.minDepth < 0) vp.minDepth = 0; if (vp.maxDepth > 1) vp.maxDepth = 1;
    return vp;
}
static void set_dynamic(VkCommandBuffer cb) {
    int fresh = bc_fresh();
    VkViewport vp = make_vk_viewport(0);
    if (!BC_SAME(vp, vp)) { vkCmdSetViewport(cb, 0, 1, &vp); g_bc.vp = vp; g_r131.vp++; }
    VkRect2D sc = scissor_rect(), ss = sc;   // r131: set below
    { int32_t vx0 = (int32_t)fmaxf(vp.x, 0), vy0 = (int32_t)fmaxf(fminf(vp.y, vp.y + vp.height), 0), vx1 = (int32_t)(vp.x + vp.width), vy1 = (int32_t)fmaxf(vp.y, vp.y + vp.height);   // what this draw can touch
      int32_t x0 = sc.offset.x > vx0 ? sc.offset.x : vx0, y0 = sc.offset.y > vy0 ? sc.offset.y : vy0, x1 = sc.offset.x + (int32_t)sc.extent.width < vx1 ? sc.offset.x + (int32_t)sc.extent.width : vx1, y1 = sc.offset.y + (int32_t)sc.extent.height < vy1 ? sc.offset.y + (int32_t)sc.extent.height : vy1;
      if (x0 < g_pass_bb[0]) g_pass_bb[0] = x0; if (y0 < g_pass_bb[1]) g_pass_bb[1] = y0; if (x1 > g_pass_bb[2]) g_pass_bb[2] = x1; if (y1 > g_pass_bb[3]) g_pass_bb[3] = y1;
      if (g_x_sc1 && x1 > x0 && y1 > y0) ss = (VkRect2D){{x0, y0}, {1, 1}}; }   // r131 DM_VK_X_SC1=1 (live, diagnostic): the first pixel of what the draw can touch (inside the pass's render area); the bounding box keeps the real scissor
    if (!BC_SAME(sc, ss)) { vkCmdSetScissor(cb, 0, 1, &ss); g_bc.sc = ss; g_r131.sc++; }
    if (!BC_SAME(bc, S.blendc)) { vkCmdSetBlendConstants(cb, S.blendc); memcpy(g_bc.bc, S.blendc, sizeof g_bc.bc); }
    if (!BC_SAME(sm, S.smask)) { vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.smask[0]); vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.smask[1]); memcpy(g_bc.sm, S.smask, sizeof g_bc.sm); }
    if (!BC_SAME(sw, S.swmask)) { vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.swmask[0]); vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.swmask[1]); memcpy(g_bc.sw, S.swmask, sizeof g_bc.sw); }
    if (!BC_SAME(sr, S.sref)) { vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.sref[0]); vkCmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.sref[1]); memcpy(g_bc.sr, S.sref, sizeof g_bc.sr); }
    if (!BC_SAME(po, S.pofs)) { vkCmdSetDepthBias(cb, S.pofs.units, S.pofs.clamp, S.pofs.factor); g_bc.po = S.pofs; }
    if (fresh || !g_bc.line) { vkCmdSetLineWidth(cb, 1.0f); g_bc.line = 1; }
}
static int g_no_cull = -1;
static int skip_fs(void) {   // r60 DM_VK_SKIP_FS: a draw left out when any of its stages' shaders has a listed key (in the submission's pass n with @n)
    for (int i = 0; i < g_nskip; i++) { if (g_skip[i].pass >= 0 && g_skip[i].pass != g_sub_pass - 1) continue;
        for (int st = 0; st < 6; st++) if (S.sh[st] && S.sh[st]->key == g_skip[i].key) { if (!g_skip[i].hits++) VKLOG("DM_VK_SKIP_FS: first draw left out with shader %016llx (pass %d)", (unsigned long long)g_skip[i].key, g_sub_pass - 1); return 1; } }
    return 0;
}
// When the driver refuses a submission (vkEndCommandBuffer), the next ones find the draw it refuses: only draws below a limit are recorded, the limit
// bisected between a submission that passed and one that failed; the draw found is logged with its whole state (vk_bisect_result, gfx_vk_core.c)
int g_bis_on, g_bis_lo, g_bis_hi, g_bis_trace = -1, g_bis_var; static int g_draw_i;   // g_bis_var: the change tried on the found draw (1 depth bias values 0, 2 no depth bias, 3 dummy textures, 4 vertex offset 0, 5 zero vertex buffer, 6 a new pass)
static int draw_allowed(void) { int i = g_draw_i++; if (i == g_bis_trace) return g_bis_var == 7 ? 0 : 2;
    return !g_bis_on || i < (g_bis_lo + g_bis_hi) / 2; }
void vk_bisect_reset_count(void) { g_draw_i = 0; }
static int g_r142_ok;   // r149: the draw may be merged (r142), storage bindings allowed
static struct { VkCommandBuffer cb; uint64_t gen; int pass, di; uint32_t n; VkPipeline pipe; VkDescriptorSet sets[5]; VkBuffer vb[17]; VkDeviceSize vo[17]; VkBuffer ib; VkDeviceSize io; VkIndexType it;
                int32_t count, bv; uint32_t bi; VkDrawIndexedIndirectCommand *a; } g_mg;   // r142: the run being merged
static int r142_merge(VkCommandBuffer cb, int32_t count, uint32_t inst, int32_t bv, uint32_t bi, int xf) {   // 1: drawn here (or merged)
    if (!g_x_merge || !S.sh[0] || S.sh[0]->key != g_x_merge) return 0;
    if (!g_r142_ok || xf || inst != 1) { g_r142.notok++; if (g_mg.a && g_mg.n == 1) g_r142.single++; g_mg.a = NULL; return 0; }
    int di = g_draw_i;   // (draw_allowed counted this draw)
    if (g_mg.a) {
        int seq = g_mg.cb == cb && g_mg.gen == g_cmd_gen && g_mg.pass == g_sub_pass && g_mg.di + 1 == di;
        int st = seq && g_mg.pipe == S.bound_pipe && !memcmp(g_mg.sets, g_bc.sets, sizeof g_mg.sets) && !memcmp(g_mg.vb, g_bc.vb, sizeof g_mg.vb) && !memcmp(g_mg.vo, g_bc.vo, sizeof g_mg.vo);
        int me = st && g_mg.ib == g_bc.ib && g_mg.io == g_bc.io && g_mg.it == g_bc.it && g_mg.count == count && g_mg.bv == bv && g_mg.bi == bi;
        if (me) { g_mg.a->instanceCount++; g_mg.n++; g_mg.di = di; g_r142.merged++; return 1; }
        if (!seq) g_r142.brk_seq++; else if (!st) g_r142.brk_state++; else g_r142.brk_mesh++;
        if (g_mg.n == 1) g_r142.single++;
    }
    VkBuffer b; VkDeviceSize o; VkDrawIndexedIndirectCommand *a = vk_scratch(sizeof *a, 4, &b, &o);
    a->indexCount = (uint32_t)count; a->instanceCount = 1; a->firstIndex = 0; a->vertexOffset = bv; a->firstInstance = bi;
    vkCmdDrawIndexedIndirect(cb, b, o, 1, sizeof *a);
    g_mg.cb = cb; g_mg.gen = g_cmd_gen; g_mg.pass = g_sub_pass; g_mg.di = di; g_mg.n = 1; g_mg.pipe = S.bound_pipe;
    memcpy(g_mg.sets, g_bc.sets, sizeof g_mg.sets); memcpy(g_mg.vb, g_bc.vb, sizeof g_mg.vb); memcpy(g_mg.vo, g_bc.vo, sizeof g_mg.vo);
    g_mg.ib = g_bc.ib; g_mg.io = g_bc.io; g_mg.it = g_bc.it; g_mg.count = count; g_mg.bv = bv; g_mg.bi = bi; g_mg.a = a; g_r142.runs++;
    return 1;
}
static int bc_same_but_dofs(const uint8_t *b) {   // r152: g_bc as saved in b, the dynamic offsets left out
    const size_t o = offsetof(typeof(g_bc), dofs), n = sizeof g_bc.dofs; return !memcmp(b, &g_bc, o) && !memcmp(b + o + n, (const uint8_t *)&g_bc + o + n, sizeof g_bc - o - n); }
static struct { VkCommandBuffer cb; uint64_t gen, key; int pass, di; VkPipeline pipe; int32_t count, bv; uint8_t bc[sizeof g_bc]; } g_an;   // r152: the previous draw auto looked at
static void r152_note(VkCommandBuffer cb, int32_t count, uint32_t inst, int32_t bv, uint32_t bi, int xf) {   // r152 auto: would this draw have continued a run
    const size_t o = offsetof(typeof(g_bc), dofs), n = sizeof g_bc.dofs; int di = g_draw_i; uint64_t key = S.sh[0]->key;
    if (g_an.cb == cb && g_an.gen == g_cmd_gen && g_an.pass == g_sub_pass && g_an.di + 1 == di && g_an.key == key && g_an.pipe == S.bound_pipe && g_an.count == count && g_an.bv == bv && inst == 1 && !bi && !xf && bc_same_but_dofs(g_an.bc)) {
        r152_e *e = r152_get(key, 1);
        if (e && !e->qual) { if (e->frame != g_tex_frame) { e->frame = g_tex_frame; e->cnt = 0; }
            if (++e->cnt >= (uint32_t)g_irun_min) { e->qual = 1; VKLOG("r152: auto: vertex shader %016llx taken (%u of its draws in one frame would have continued a run)", (unsigned long long)key, e->cnt); } } }
    g_an.cb = cb; g_an.gen = g_cmd_gen; g_an.pass = g_sub_pass; g_an.di = di; g_an.key = key; g_an.pipe = S.bound_pipe; g_an.count = count; g_an.bv = bv;
    memcpy(g_an.bc, &g_bc, o); memcpy(g_an.bc + o + n, (const uint8_t *)&g_bc + o + n, sizeof g_bc - o - n);
}
static struct { VkCommandBuffer cb; uint64_t gen; int pass, di; uint32_t n; VkPipeline pipe; int32_t count, bv; uint8_t *st; VkDrawIndexedIndirectCommand *a; uint64_t key; uint8_t bc[sizeof g_bc]; } g_ir;   // r151: the run being drawn
static int r151_draw(VkCommandBuffer cb, int32_t count, uint32_t inst, int32_t bv, uint32_t bi, int xf) {   // 1: drawn here (the pipeline reads the offsets per instance)
    if (!g_irun_on) { if (g_r152_cand) r152_note(cb, count, inst, bv, bi, xf); return 0; }
    int di = g_draw_i;   // (draw_allowed counted this draw)
    r152_e *ke = r152_get(S.sh[0]->key, 1);   // r152
    if (g_ir.a) {
        int seq = g_ir.cb == cb && g_ir.gen == g_cmd_gen && g_ir.pass == g_sub_pass && g_ir.di + 1 == di;
        int st = seq && g_ir.pipe == S.bound_pipe && !memcmp(g_ir.bc, &g_bc, sizeof g_bc);
        int me = st && g_ir.count == count && g_ir.bv == bv && inst == 1 && !bi && !xf;
        if (me && g_ir.n < IRUN_CAP) { memcpy(g_ir.st + 64 * g_ir.n, &g_pofs_words[4], 64); g_ir.a->instanceCount = ++g_ir.n; g_ir.di = di; g_r151.draws++; if (ke) ke->draws++; return 1; }
        if (!seq) g_r151.brk_seq++; else if (!st) { g_r151.brk_state++; r152_e *ko = r152_get(g_ir.key, 1); if (ko) { if (g_ir.pipe == S.bound_pipe && bc_same_but_dofs(g_ir.bc)) ko->brk_win++; else ko->brk_state++; } } else if (!me) g_r151.brk_mesh++; else g_r151.brk_full++;
        g_ir.a = NULL;
    }
    if (inst > IRUN_CAP) inst = IRUN_CAP;
    VkBuffer sb, ab; VkDeviceSize so, ao; uint8_t *p = vk_scratch(64 * IRUN_CAP, 64, &sb, &so);
    for (uint32_t i = 0; i < inst; i++) memcpy(p + 64 * i, &g_pofs_words[4], 64);
    vkCmdBindVertexBuffers(cb, 17, 1, &sb, &so);
    VkDrawIndexedIndirectCommand *a = vk_scratch(sizeof *a, 4, &ab, &ao);
    a->indexCount = (uint32_t)count; a->instanceCount = inst; a->firstIndex = 0; a->vertexOffset = bv; a->firstInstance = bi;
    vkCmdDrawIndexedIndirect(cb, ab, ao, 1, sizeof *a);
    g_r151.runs++; g_r151.draws++; g_r151.inst += inst > 1; if (ke) { ke->runs++; ke->draws++; }
    if (inst == 1 && !bi && !xf) { g_ir.cb = cb; g_ir.gen = g_cmd_gen; g_ir.pass = g_sub_pass; g_ir.di = di; g_ir.n = 1; g_ir.pipe = S.bound_pipe; g_ir.count = count; g_ir.bv = bv; g_ir.st = p; g_ir.a = a; g_ir.key = S.sh[0]->key; memcpy(g_ir.bc, &g_bc, sizeof g_bc); }
    return 1;
}
static int dbg_draw(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_DBG_DRAW"); v = e ? atoi(e) : 0; } return v; }   // debugging: 1 no draw calls, 2 no vertex buffers, 4 no descriptor sets
// a transfer read of 4 bytes of each buffer the addresses are in (outside a render pass, between barriers): see prepare_draw's runs of rasterizer discard
static void rd_read(const uint64_t *a, int n) {
    VkCommandBuffer cb = vk_cmd(); VkBuffer seen[16]; int ns = 0;
    for (int i = 0; i < n; i++) { VkBuffer b, db; VkDeviceSize o, dof; if (!vk_buf_at(a[i], 4, &b, &o)) continue;
        int dup = 0; for (int j = 0; j < ns; j++) dup |= seen[j] == b; if (dup) continue; seen[ns++] = b;
        vk_scratch(4, 4, &db, &dof); VkBufferCopy r = {o, dof, 4}; vk_img_barrier_all(cb); vkCmdCopyBuffer(cb, b, db, 1, &r); vk_img_barrier_all(cb); }
}
static int eden_draw(VkCommandBuffer cb, int prim, int indexed, int var, uint64_t t0, const p_draw *arrays, const p_draw_idx *elements);   // SnapRYU lane B: gfx_vk_eden.inc
// everything a draw needs bound; 0 when the draw cannot be done (logged once per reason)
static int prepare_draw(int prim, int indexed, const p_draw *arrays, const p_draw_idx *elements) {
    g_cb_draws++;
    g_tracing = g_draw_i == g_bis_trace && g_bis_trace >= 0;
    int var = g_bis_trace >= 0 && g_draw_i >= g_bis_trace ? g_bis_var : 0; if (g_bis_var) g_tracing = 0;
    g_var_now = 0;
    if (var == 6) vk_end_pass();
    const int mesh = prim == DM_PRIM_MESH_TASKS;
    if (mesh ? (!vk_eden_mode() || !S.sh[4] || S.sh[4]->stage != 7) : !S.sh[0]) { g_vkst.skip_prog++; VKRED_ONCE(50, "draw with a program whose shaders are not in the bundle: skipped"); return 0; }
    if (!mesh) {
        int tes = (S.sh[3] && S.sh[3]->stage == 3) || (S.sh[4] && S.sh[4]->stage == 4), patch = topo(prim) == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        if (tes || patch) {
            if (!S.sh[3] || S.sh[3]->stage != 3 || !S.sh[4] || S.sh[4]->stage != 4 || !patch || !V.has_tess) { g_vkst.skip_prog++; static int n; if (n < 8) { n++; VKLOG("[RED] tessellation draw skipped %d: control %016llx evaluation %016llx, primitive %d%s", n,
                  S.sh[3] ? (unsigned long long)S.sh[3]->key : 0ull, S.sh[4] ? (unsigned long long)S.sh[4]->key : 0ull, prim, V.has_tess ? "" : ", the device has no tessellation"); } return 0; }
            static int n; if (n < 4) { n++; VKLOG("tessellated draw %d: vertex %016llx control %016llx evaluation %016llx fragment %016llx, patch size %d", n, (unsigned long long)S.sh[0]->key,
                  (unsigned long long)S.sh[3]->key, (unsigned long long)S.sh[4]->key, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, S.patch_n); } }
    }
    if (g_x_nogs && S.sh[2]) return 0;
    for (int i = 0; !mesh && i < g_x_nskipvs; i++) if (S.sh[0]->key == g_x_skipvs[i]) return 0;
    { static int prev; static uint64_t wa[16]; static int nwa; int rd = S.rast_discard; if (!g_x_rdkeep && rd != prev && S.pass_open) { if (S.pass_open == 1) g_s65_rdsplit++; vk_end_pass(); }   /* s65: counted */
      if (rd) { if (!prev) nwa = 0; for (int r = 0; r < 16 && nwa < 16; r++) { uint64_t x = S.ssbo[0][r].addr; int have = 0; for (int i = 0; i < nwa; i++) have |= wa[i] == x; if (x && !have) wa[nwa++] = x; } }
      else if (prev && g_rd_touch && !S.pass_open) rd_read(wa, nwa);
      prev = rd; }
    if (g_psplit > 0 && g_x_cbdraws > 0 && S.pass_open == 1 && g_pass_draws >= (uint64_t)g_psplit && !S.rast_discard && (!S.daspect || g_psplit_depth)) {
        int vk_cmd_parts_left(void); if (vk_cmd_parts_left() > 0) { { static int n; if (n++ < 3) VKLOG("pass split: pass %d (%ux%u) after %llu draws, depth %d", g_sub_pass - 1, S.pass_w, S.pass_h, (unsigned long long)g_pass_draws, S.dfmt); }
            vk_end_pass(); g_psplit_now = 1; } }
    else if (g_psplit > 0 && S.pass_open == 1 && g_pass_draws == (uint64_t)g_psplit && S.daspect && !g_psplit_depth) { static int n; if (n++ < 3) VKLOG("pass split: pass %d (%ux%u) has depth (format %d): not split", g_sub_pass - 1, S.pass_w, S.pass_h, S.dfmt); }
    if (S.pass_open == 1 && g_pass_mesh >= 0 && g_pass_mesh != mesh) vk_end_pass();
    { int lay = draw_layered_for(mesh); if (S.pass_open == 2 && g_pass_layered != lay) pass_set_layered(lay); else if (S.pass_open == 1 && g_pass_layered != lay) vk_end_pass(); }   // r76: layered or not as the draw
    if (g_s64_pend && S.pass_open == 1) {   // s64: 1 = any attachment overlap, 2 = sampled-only feedback
        const int fb = s64_draw_feedback(prim, g_s64_pend == 2);
        if (fb) { g_s64_fbend++; vk_end_pass(); }
        else { if (g_s64_pend == 1 || sw2_perf_on()) g_s64_pend = 0; g_s64_kept++; }
    }
    // Like Longshot, rely on the game's explicit barriers for geometry reads
    // of prior attachments. Never narrow an indirect or mesh pass start.
    const int direct_draw = !mesh && (arrays ? !arrays->ind && !arrays->mdi_cnt :
                                     elements && !elements->ind && !elements->mdi_cnt);
    if (!begin_pass(direct_draw)) {
        g_vkst.skip_rt++;
        return 0;
    }
#if defined(DM_SNAPRYU)
    if (!direct_draw && oot_pass.enabled) oot_pass_invalidate();
#endif
    { int lay = draw_layered_for(mesh); if (S.pass_open == 2 && g_pass_layered != lay) pass_set_layered(lay); }
    if (!pass_commit()) { g_vkst.skip_rt++; return 0; }
    g_pass_mesh = mesh;
    if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) g_tracing = 1;
    const int prof = draw_timers_on();
    uint64_t t0 = prof ? tick() : 0;
    VkCommandBuffer cb = vk_cmd();
    if (g_no_cull < 0) g_no_cull = dm_env_bool("DM_VK_NOCULL", 0);
    if (vk_eden_mode()) {
        g_var_now = var;
        const uint64_t rt = g_rdiag > 0 ? tick() : 0;
        const int ok = eden_draw(cb, prim, indexed, var, t0, arrays, elements);
        if (rt) { g_rd_ns[29] += tick() - rt; g_rd_n[29]++; }
        return ok;
    }
    pkey k; memset(&k, 0, sizeof k);
    for (int i = 0; i < 5; i++) k.key[i] = S.sh[i] ? S.sh[i]->key : 0;
    if (S.sh[3]) k.patch = S.patch_n > 0 ? (uint32_t)S.patch_n : 3;   // r69
    k.topo = topo(prim); k.restart = S.prim_restart && (k.topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || k.topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || k.topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) && indexed;
    k.raster_discard = S.rast_discard; k.alt = (uint32_t)g_spv_alt; k.cull = g_no_cull ? 0 : S.poly.cull;
    // counter-clockwise front faces in Vulkan's framebuffer: Vulkan's clip space has y down, Metal's up (nvn_mtl.m: CCW when (front == CCW) != lower left), and the
    // lower-left origin mode flips the viewport again, so CCW when (front == CCW) == lower left. Taken as given, upper-left games (NEO) culled their ground and walls
    k.front = ((S.poly.front == NVN_FRONT_FACE_CCW) != (g_flipy == 0)) ^ g_queue_ll;   // pkm8: the device origin does not reverse it again (apply_pkm8.py)
    k.mode = S.poly.mode; k.depth_clamp = S.depth_clamp;
    k.bias_en = (S.poly.offset_en & (S.poly.mode == 0 ? 1 : S.poly.mode == 1 ? 2 : 4)) != 0;
    if (var == 2) k.bias_en = 0;
    if (var == 8) k.raster_discard = 1;   // no fragment shader in the pipeline
    int has_depth = (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0, has_stencil = (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    k.dt = has_depth && S.ds.dt; k.dw = S.ds.dw; k.df = S.ds.df; k.st = has_stencil && S.ds.st;
    k.dbt = has_depth && S.db_on && V.has_dbounds && !g_x_nodb;   // r69
    // A depth buffer that a fragment shader wrote through gl_FragDepth: Adreno's early culling (LRZ) then rejects whole triangles of later draws that test it, in some frames
    // and not others, with the same draws, state and depth contents. Hades II downsamples its scene depth into a 640x360 D24S8 with such a shader (Blit2DDepth), then
    // draws its lights into it with the depth test on and no depth write: the lights went out in turn every 24-48 frames (whole halves of light quads missing in pass dumps),
    // and Xenoblade Chronicles 3's cloud dome (its depth downsampled the same way) lost whole triangles. The light shader rewritten to write gl_FragDepth = gl_FragCoord.z
    // (the same depth, tested after the shader) brought the pulses to 0 in 5 recordings, against 8-21; neither writing the depth image back by transfer (one texel or the
    // whole image) nor waiting for the GPU after each submission changed them. So draws that test such a buffer (written in the last two presents) use that variant.
    // Not with a depth bias (gl_FragCoord.z need not carry it). DM_VK_FDZ=0 (live): never
    { vkimg_t *dim = has_depth ? P_att[8].im : NULL; vkshader_t *fsh = k.raster_discard ? NULL : S.sh[1];
      if (dim && fsh && fsh->depth_repl && k.dt && k.dw) dim->fdz_frame = g_tex_frame + 1;
      k.fdz = g_fdz && dim && fsh && !fsh->depth_repl && k.dt && !k.bias_en && dim->fdz_frame && g_tex_frame + 1 - dim->fdz_frame <= 2;
      // r56: the alpha test (gfx_vk_shader.c spv_alpha_test): functions NEVER (1) to GEQUAL (7) on a shader with a colour 0; 0 and ALWAYS (8) test nothing
      k.atest = g_atest && fsh && (fsh->out_locs & 1) && S.color.alpha_func >= 1 && S.color.alpha_func <= 7;
      if (!k.atest && g_x_push && g_atest && fsh && (fsh->out_locs & 1)) k.atest = 2;   // r132 DM_VK_X_PUSH: the variant that reads the push constant
      if (S.color.alpha_func >= 1 && S.color.alpha_func <= 7) { static int n; if (n < 8) { n++; VKLOG("alpha test used %d: shader %016llx function %u reference %g%s", n, fsh ? (unsigned long long)fsh->key : 0ull,
          (unsigned)S.color.alpha_func, (double)S.alpha_ref, k.atest ? "" : g_atest ? " (no colour 0: not tested)" : " (DM_VK_ALPHA=0: not tested)"); } } }
    // r57: Bayonetta 3 draws its characters' colour after a depth pass with the depth test EQUAL and no depth write (Witch-Time issue 92). On Turnip the two vertex
    // stages' depths differ in the last bits even with invariant positions (r55), so a part of the colour pass fails the test: purple dots on faces in cutscenes, as
    // in the emulators (SnapRYU 10-30: Turnip only, Qualcomm's driver clean). Such a draw tests LEQUAL (GEQUAL in a reversed-depth game, by the direction of the
    // last depth-writing test) with g_deq units of bias towards the camera. Not with the game's own bias or a fragment-depth variant (its depth does not carry a bias)
    int deq = 0;
    if (k.dt && k.dw) { if (k.df == 2 || k.df == 4) g_deq_dir = 1; else if (k.df == 5 || k.df == 7) g_deq_dir = 2; }
    if (g_deq > 0 && g_deq_dir && k.dt && !k.dw && k.df == 3 && !k.bias_en && !k.fdz) {
        deq = g_deq_dir; k.df = deq == 1 ? 4 : 7; k.bias_en = 1;
        static int n; if (n < 4) { n++; VKLOG("depth EQUAL relaxed %d: %s with %d units of bias towards the camera (DM_VK_DEPTH_EQ=0: off)", n, deq == 1 ? "LEQUAL" : "GEQUAL", g_deq); } }
    k.sf[0] = S.ds.sf_f; k.sf[1] = S.ds.sf_b; k.sfail[0] = S.ds.fail_f; k.szfail[0] = S.ds.zfail_f; k.szpass[0] = S.ds.zpass_f; k.sfail[1] = S.ds.fail_b; k.szfail[1] = S.ds.zfail_b; k.szpass[1] = S.ds.zpass_b;
    // vertex input: every location the vertex shader reads
    vkshader_t *vsh = S.sh[0]; uint32_t in_mask = vsh ? vsh->local[0] : 0, int_mask = vsh ? vsh->local[1] | vsh->local[2] : 0, sint_mask = vsh ? vsh->local[1] : 0;
    uint32_t used_streams = 0; int need_zero = 0;
    for (int loc = 0; loc < 16; loc++) {
        if (!(in_mask >> loc & 1)) continue;
        va_st a; memcpy(&a, &S.vattr[loc], 4);
        VkFormat f = a.fmt ? vertex_format(a.fmt, int_mask >> loc & 1, sint_mask >> loc & 1) : VK_FORMAT_UNDEFINED;
        if (f == VK_FORMAT_UNDEFINED || !S.vbuf[a.stream].address) { k.attr[k.nattr++] = (typeof(k.attr[0])){(uint32_t)loc, 16, int_mask >> loc & 1 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT, 0}; need_zero = 1; continue; }
        k.attr[k.nattr++] = (typeof(k.attr[0])){(uint32_t)loc, a.stream, f, a.offset};
        used_streams |= 1u << a.stream;
    }
    for (int s = 0; s < 16; s++) if (used_streams >> s & 1) k.bind[k.nbind++] = (typeof(k.bind[0])){(uint32_t)s, S.vstream[s].stride, S.vstream[s].divisor ? 1u : 0u, S.vstream[s].divisor};
    if (need_zero) k.bind[k.nbind++] = (typeof(k.bind[0])){16, 0, 0, 0};
    // attachments and blending
    k.ncol = (uint32_t)S.ncol; k.dfmt = S.dfmt; k.samples = S.samples ? S.samples : 1; k.a2c = S.ms.a2c;
    k.logic_en = S.color.logic_op != 3 && S.color.logic_op != 0 && 0;   // logic ops: not on mobile render targets in version 1
    k.logic_op = S.color.logic_op;
    for (int i = 0; i < S.ncol; i++) {
        k.cfmt[i] = S.cfmt[i];
        k.wmask[i] = S.cfmt[i] && S.sh[1] && (g_x_allmask || (S.sh[1]->out_locs >> i & 1)) ? (S.chmask.mask >> (4 * i)) & 0xf : 0;   // no fragment shader: no colour written
        // nor to a target the fragment shader has no output for: Vulkan leaves such a target undefined, and Adreno wrote garbage there (Donkey Kong Bananza: black ceilings
        // with white halos, 5b6f44a4 writes only location 0 of three targets; bright flickering points, c8637178 writes 0 and 1 of three). DM_VK_X_ALLMASK=1 (live, A/B): as before
        const vkfmt_t *f = S.rt_has_col[i] ? vk_fmt(S.rt_col[i].d.format) : NULL;
        if (((S.color.blend_en >> i) & 1) && f && !f->is_int) {
            k.blend_en |= 1u << i;
            k.bl[i].src = S.blend[i].src_rgb; k.bl[i].dst = S.blend[i].dst_rgb; k.bl[i].srca = S.blend[i].src_a; k.bl[i].dsta = S.blend[i].dst_a; k.bl[i].eq = S.blend[i].eq_rgb; k.bl[i].eqa = S.blend[i].eq_a;
        }
    }
    k.clip_neg1 = !g_depth_zero;
    // layout and pipeline
    VkDescriptorSetLayout dsl[5] = {0}; int nsets = 0;
    for (int st = 0; st < 5; st++) if (S.sh[st] && !(st == 1 && k.raster_discard)) { dsl[S.sh[st]->set] = S.sh[st]->dsl; if (S.sh[st]->set + 1 > nsets) nsets = S.sh[st]->set + 1; }
    // the last draw's set layouts and what vk_pipeline_layout made of them (it fills absent stages with the empty layout): its lock and hash took ~10% of the
    // replay thread on Unicorn Overlord's battle map. Pipeline layouts are never destroyed
    static VkDescriptorSetLayout l_in[5], l_out[5]; static int l_n = -1; static VkPipelineLayout l_lay; VkPipelineLayout layout;
    if (nsets == l_n && !memcmp(dsl, l_in, sizeof l_in)) { memcpy(dsl, l_out, sizeof l_out); layout = l_lay; }
    else { memcpy(l_in, dsl, sizeof l_in); l_n = nsets; layout = l_lay = vk_pipeline_layout(dsl, nsets); memcpy(l_out, dsl, sizeof l_out); }
    g_pofs_st[0] = g_pofs_st[1] = 0; g_irun_on = 0;   // r133 DM_VK_X_POFS
    int irun = g_x_irun && indexed == 2 && S.sh[0] && !S.sh[2] && !S.sh[3] && !S.sh[4] && !k.raster_discard && !k.dbt && !(k.atest & 3) && k.nattr + 4 <= 16 && k.nbind < 17 &&
               !r132_vs_inst(S.sh[0]) && !(S.sh[0]->in_locs >> 28) && !(S.sh[0]->out_locs >> 28 & 3) && !(S.sh[1] && S.sh[1]->in_locs >> 28 & 3);   // r151 DM_VK_X_IRUN
    for (uint32_t i = 0; irun && i < k.nbind; i++) if (k.bind[i].rate) irun = 0;
    int want = g_x_irun && S.sh[0] && irun_want(S.sh[0]->key);   // r152: listed, or taken by auto
    g_r152_cand = irun && g_irun_auto && !want; if (!want) irun = 0;   // r152: a draw auto may take later (r152_note)
    if (want && !irun) g_r151.notok++;
    if (irun || (g_x_pofs && S.sh[0] && S.sh[0]->key == g_x_pofs && !S.sh[2] && !S.sh[3] && !S.sh[4])) {
        vkshader_t *f = k.raster_discard ? NULL : S.sh[1];
        if ((k.atest & 3) == 2) k.atest &= ~3u;
        g_pofs_st[0] = r133_ok(S.sh[0], g_pofs_m[0], irun); g_pofs_st[1] = f && !(k.atest & 3) && (!irun || g_pofs_st[0]) && r133_ok(f, g_pofs_m[1], irun);
        if (irun && !g_pofs_st[0]) { g_pofs_st[1] = 0; g_r151.novar++; g_r151.notok++; }
        else if (irun) { k.atest |= 1u << 24 | 4u | g_pofs_m[0] << 8 | (g_pofs_st[1] ? 8u | g_pofs_m[1] << 16 : 0); g_irun_on = 1;   // r151: the offsets per instance (r151_draw), no push constants
            for (uint32_t q = 0; q < 4; q++) k.attr[k.nattr++] = (typeof(k.attr[0])){28 + q, 17, VK_FORMAT_R32G32B32A32_UINT, 16 * q};
            k.bind[k.nbind++] = (typeof(k.bind[0])){17, 64, 1, 0}; }
        else if (g_pofs_st[0] || g_pofs_st[1]) { k.atest |= (g_pofs_st[0] ? 4u | g_pofs_m[0] << 8 : 0) | (g_pofs_st[1] ? 8u | g_pofs_m[1] << 16 : 0); layout = vk_pipeline_layout_pofs(dsl, nsets); } }   // r134: masks in the key
    // descriptor sets first: the views they are given decide which shader variants the pipeline takes (integer texels, vk_shader_module)
    g_var_now = var;
    VkDescriptorSet sets[5] = {0};
    uint32_t dofs[5][96], ndofs = 0, dall[5 * 96];
    uint64_t t1d = prof ? tick() : 0;
    for (int st=0;st<5;st++) if (!(st==1 && k.raster_discard)) zero_preflight_stage(st,S.sh[st]);
    for (int st = 0; st < 5; st++) if (S.sh[st] && !(st == 1 && k.raster_discard)) { sets[S.sh[st]->set] = stage_set(st, S.sh[st], dofs[S.sh[st]->set]); k.um[st] = g_num_um; k.im[st] = g_num_im; }
    uint64_t tdesc = prof ? tick() - t1d : 0; if (prof) g_vkst.ns_desc += tdesc;
    if (g_pofs_st[0] || g_pofs_st[1]) { g_r133.draws++; g_r133.vs += (uint64_t)g_pofs_st[0]; g_r133.fs += (uint64_t)g_pofs_st[1];   // r133: window bases to the bind, offsets in them to the push
        const uint64_t al = V.props.limits.minUniformBufferOffsetAlignment ? V.props.limits.minUniformBufferOffsetAlignment : 16;
        for (int st = 0; st < 2; st++) if (g_pofs_st[st] && S.sh[st]) { int set = S.sh[st]->set;
            for (int j = 0; j < 8; j++) { pofs_slot_t *q = &g_pofs_slot[st][j]; uint32_t *wd = &g_pofs_words[(st ? 12 : 4) + j]; *wd = 0;
                if (j >= S.sh[st]->ndyn || !q->conv) continue;
                uint64_t o = dofs[set][j]; typeof(g_pofs_win[0][0]) *p = &g_pofs_win[st][j];
                if (p->buf != q->buf || p->epoch != g_set_epoch || (g_pofs_mode != 1 && (o < p->base || o - p->base + q->N > q->R))) {   // r134 mode 1: kept
                    uint64_t lo = o + q->N > q->R ? o + q->N - q->R : 0, hi = o < q->S - q->R ? o : q->S - q->R, b = o & ~32767ull;
                    hi -= hi % al; if (b < lo) b = lo; if (b > hi) b = hi; b -= b % al; if (b < lo) b = hi;
                    p->buf = q->buf; p->base = b; p->epoch = g_set_epoch; p->o0 = o; g_r133.moves++; }
                dofs[set][j] = (uint32_t)p->base; *wd = (uint32_t)(((g_pofs_mode == 1 ? p->o0 : o) - p->base) >> 4); g_r133.conv++; } } }
    if (g_r153_cap && (g_pofs_st[0] || g_pofs_st[1]) && g_r153_n < g_r153_cap) {   // r153: where draws with converted buffers render (DM_VK_LOG_UPLOADS)
        const void *c = S.rt_n > 0 && S.rt_has_col[0] ? S.rt_col[0].mem : NULL, *z = S.rt_has_dep ? S.rt_dep.mem : NULL; uint64_t vk = S.sh[0] ? S.sh[0]->key : 0, fk = S.sh[1] ? S.sh[1]->key : 0; int i = 0;
        for (; i < 512 && (g_r153_seen[i].c || g_r153_seen[i].z || g_r153_seen[i].vs); i++) if (g_r153_seen[i].c == c && g_r153_seen[i].z == z && g_r153_seen[i].vs == vk && g_r153_seen[i].fs == fk) break;
        if (i < 512 && g_r153_seen[i].c == c && g_r153_seen[i].z == z && g_r153_seen[i].vs == vk && g_r153_seen[i].fs == fk && (c || z || vk)) {}
        else { if (i < 512) { g_r153_seen[i].c = c; g_r153_seen[i].z = z; g_r153_seen[i].vs = vk; g_r153_seen[i].fs = fk; } g_r153_n++;
            VKLOG("r153: present %llu converted draw: vertex shader %016llx fragment %016llx (stages %d%d) into colour 0 %p %ux%u nvn format %#x (%d colour targets), depth %p %ux%u",
                  (unsigned long long)g_tex_frame, (unsigned long long)vk, (unsigned long long)fk, g_pofs_st[0], g_pofs_st[1], c, c ? S.rt_col[0].d.width : 0, c ? S.rt_col[0].d.height : 0, c ? S.rt_col[0].d.format : 0, S.rt_n,
                  z, z ? S.rt_dep.d.width : 0, z ? S.rt_dep.d.height : 0); } }
    if (g_tracing) {
        VKLOG("  pipeline: topology %u restart %u discard %u cull %u front %u mode %u clamp %u bias %u; depth test %u write %u func %u stencil %u; attributes %u bindings %u; colour %u (format %u) samples %u a2c %u; blend enable %#x logic %u/%u; fragment depth variant %u (depth written by a shader at present %llu, now %llu); alpha test %u (function %u reference %g)",
              k.topo, k.restart, k.raster_discard, k.cull, k.front, k.mode, k.depth_clamp, k.bias_en, k.dt, k.dw, k.df, k.st, k.nattr, k.nbind, k.ncol, k.cfmt[0], k.samples, k.a2c, k.blend_en, k.logic_en, k.logic_op,
              k.fdz, has_depth && P_att[8].im ? (unsigned long long)P_att[8].im->fdz_frame : 0ull, (unsigned long long)g_tex_frame + 1, k.atest, (unsigned)S.color.alpha_func, (double)S.alpha_ref);
        if (k.st) VKLOG("  stencil: func %u/%u fail %u/%u zfail %u/%u pass %u/%u; compare mask %#x/%#x write mask %#x/%#x reference %#x/%#x", k.sf[0], k.sf[1], k.sfail[0], k.sfail[1], k.szfail[0], k.szfail[1], k.szpass[0], k.szpass[1],
                        (unsigned)S.smask[0], (unsigned)S.smask[1], (unsigned)S.swmask[0], (unsigned)S.swmask[1], (unsigned)S.sref[0], (unsigned)S.sref[1]);
        for (uint32_t i = 0; i < k.ncol; i++) VKLOG("  blend %u: src %#x dst %#x eq %u, alpha src %#x dst %#x eq %u, write mask %#x", i, k.bl[i].src, k.bl[i].dst, k.bl[i].eq, k.bl[i].srca, k.bl[i].dsta, k.bl[i].eqa, k.wmask[i]);
        for (uint32_t i = 0; i < k.nattr; i++) VKLOG("  attribute location %u binding %u format %u offset %u", k.attr[i].loc, k.attr[i].binding, k.attr[i].fmt, k.attr[i].off);
        for (uint32_t i = 0; i < k.nbind; i++) VKLOG("  binding %u stride %u rate %u divisor %u", k.bind[i].binding, k.bind[i].stride, k.bind[i].rate, k.bind[i].divisor);
    }
    crumb_draw(k.key[0], k.key[1], k.key[2]);
    VkPipeline p = graphics_pipeline(&k, layout);
    if (prof) { uint64_t t1 = tick(); g_vkst.ns_pipe += t1 - t0 - tdesc; }
    if (!p) { g_vkst.skip_pipe++; return 0; }
    if (g_ubolog_key && g_ubolog_n > 0 && S.sh[0] && S.sh[0]->key == g_ubolog_key) {   // DM_VK_UBO_LOG: the pipeline the draw got, and its key's hash
        uint64_t kh = fnv(0xcbf29ce484222325ull, &k, sizeof k); VKLOG("ubo: present %llu pipeline %p key %016llx um %llx/%llx im %llx/%llx", (unsigned long long)g_tex_frame, (void *)p, (unsigned long long)kh,
              (unsigned long long)k.um[0], (unsigned long long)k.um[1], (unsigned long long)k.im[0], (unsigned long long)k.im[1]); }
    g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
    if (p != S.bound_pipe) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); S.bound_pipe = p; g_r131.pipe++; }
    if ((k.atest & 3) == 1) { uint32_t pc[2] = {S.color.alpha_func - 1u, 0}; memcpy(&pc[1], &S.alpha_ref, 4); vkCmdPushConstants(cb, layout, (k.atest & 12) ? VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc); }   // r56: pass mask, reference
    else if ((k.atest & 3) == 2 && nsets >= 2) { static const uint32_t z[2]; vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof z, z); g_r132.push++; }   // r132 DM_VK_X_PUSH
    else if (g_x_push) g_r132.pushx++;
    if ((k.atest & 12) && !(k.atest >> 24 & 1)) vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 16, 64, &g_pofs_words[4]);   // r133 (r151: not with the instance stream)
    set_dynamic(cb);
    if (k.dbt) { float lo = S.db_lo < 0 ? 0 : S.db_lo > 1 ? 1 : S.db_lo, hi = S.db_hi < 0 ? 0 : S.db_hi > 1 ? 1 : S.db_hi; vkCmdSetDepthBounds(cb, lo, hi);   // r69 (no VK_EXT_depth_range_unrestricted: 0..1)
        static int n; if (n < 2) { n++; VKLOG("depth bounds test %d: %g .. %g (DM_VK_NODB=1, live: off)", n, (double)S.db_lo, (double)S.db_hi); } }
    if (var == 1) { vkCmdSetDepthBias(cb, 0, 0, 0); memset(&g_bc.po, 0xff, sizeof g_bc.po); }
    if (deq) { vkCmdSetDepthBias(cb, deq == 1 ? (float)-g_deq : (float)g_deq, 0, 0); memset(&g_bc.po, 0xff, sizeof g_bc.po); }   // r57: the next draw sets its own again
    uint32_t at[6] = {0};   // where each set's dynamic offsets start in dall
    for (int i = 0; i < nsets; i++) { at[i] = ndofs; for (int st = 0; st < 5; st++)   // the dynamic offsets: by set, then binding
        if (S.sh[st] && !(st == 1 && k.raster_discard) && S.sh[st]->set == i) { memcpy(dall + ndofs, dofs[i], sizeof(uint32_t) * (size_t)S.sh[st]->ndyn); ndofs += (uint32_t)S.sh[st]->ndyn; } }
    at[nsets] = ndofs;
    for (int i = 0; i < nsets; i++) if (!sets[i]) sets[i] = vk_alloc_set(dsl[i]);   // an absent stage's set: from the empty layout vk_pipeline_layout filled in
    // DM_VK_SETSPLIT=1 (live): under the same layout, only the run of sets whose handle or dynamic offsets changed is bound again. Adreno's vkCmdBindDescriptorSets
    // took ~22% of the replay thread on Unicorn Overlord's battle map (one load in it), and a draw that moves only its vertex stage's offsets sent the fragment set too
    if (!(dbg_draw() & 4) && g_setsplit && !bc_fresh() && g_bc.lay == layout && g_bc.nsets == (uint32_t)nsets && g_bc.ndofs == ndofs) {
        int lo = -1, hi = -1;
        for (int i = 0; i < nsets; i++) if (g_bc.sets[i] != sets[i] || memcmp(g_bc.dofs + at[i], dall + at[i], sizeof *dall * (at[i + 1] - at[i]))) { if (lo < 0) lo = i; hi = i; }
        if (lo >= 0) { g_r131.dset++; g_r131.dsets += (uint64_t)(hi - lo + 1); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, (uint32_t)lo, (uint32_t)(hi - lo + 1), sets + lo, at[hi + 1] - at[lo], dall + at[lo]);
            memcpy(g_bc.sets + lo, sets + lo, sizeof *sets * (size_t)(hi - lo + 1)); memcpy(g_bc.dofs + at[lo], dall + at[lo], sizeof *dall * (at[hi + 1] - at[lo])); } }
    else if (!(dbg_draw() & 4)) { int fresh = bc_fresh();
        if (fresh || g_bc.lay != layout || g_bc.nsets != (uint32_t)nsets || g_bc.ndofs != ndofs || memcmp(g_bc.sets, sets, sizeof *sets * (size_t)nsets) || memcmp(g_bc.dofs, dall, sizeof *dall * ndofs)) {
            g_r131.dset++; g_r131.dsets += (uint64_t)nsets; g_r131.dset_ofs += !fresh && g_bc.lay == layout && g_bc.nsets == (uint32_t)nsets && !memcmp(g_bc.sets, sets, sizeof *sets * (size_t)nsets);   // r131
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, (uint32_t)nsets, sets, ndofs, dall);
            g_bc.lay = layout; g_bc.nsets = (uint32_t)nsets; g_bc.ndofs = ndofs; memcpy(g_bc.sets, sets, sizeof *sets * (size_t)nsets); memcpy(g_bc.dofs, dall, sizeof *dall * ndofs); } }
    // vertex buffers
    for (uint32_t i = 0; i < k.nbind; i++) {
        uint32_t b = k.bind[i].binding; VkBuffer buf; VkDeviceSize off; if (b == 17) continue;   // r151: the instance stream (r151_draw)
        if (b == 16) { buf = vk_zero_buffer(); off = 0; }
        else if (!((S.vbuf[b].size && vk_buf_at(S.vbuf[b].address, S.vbuf[b].size, &buf, &off)) || vk_buf_at(S.vbuf[b].address, 1, &buf, &off))) {   /* r78: as far as it reads */ buf = vk_zero_buffer(); off = 0; VKRED_ONCE(51, "vertex buffer outside the memory pools"); }
        if (g_var_now == 5) { buf = vk_zero_buffer(); off = 0; }
        if (!(dbg_draw() & 2) && b < 17) { int fresh = bc_fresh(); if (fresh || g_bc.vb[b] != buf || g_bc.vo[b] != off) { vkCmdBindVertexBuffers(cb, b, 1, &buf, &off); g_bc.vb[b] = buf; g_bc.vo[b] = off; g_r131.vb++; } }
    }
    (void)indexed;
    g_r131.gs += !!S.sh[2]; g_r131.tes += !!S.sh[3]; g_r131.rd += !!k.raster_discard; g_r131_dupok = 0; g_r142_ok = 0;   // r131
    if (g_x_dup || g_x_census || g_x_vb || g_x_ib || g_x_merge || g_x_vstab) { int st = 0;   // r135: the same class
        for (int s = 0; s < 2 && !st; s++) for (int i = 0; S.sh[s] && i < S.sh[s]->nbind; i++) { int dk = S.sh[s]->b[i].desc; if (dk == RD_SSBO || dk == RD_STORAGE || dk == RD_STORAGE_TBUF) { st = 1; break; } }
        g_r131.stor += (uint64_t)st; if (g_x_vstab) r143_note(st); g_r131_dupok = !st && !S.sh[2] && !S.sh[3] && !S.sh[4] && !k.raster_discard; g_r142_ok = !S.sh[2] && !S.sh[3] && !S.sh[4] && !k.raster_discard; }   /* r149: merging takes draws with storage bindings too */
    g_r132_instok = 0; if (g_x_inst) { int ok = S.sh[0] && !r132_vs_inst(S.sh[0]); for (uint32_t i = 0; ok && i < k.nbind; i++) if (k.bind[i].rate) ok = 0; g_r132_instok = ok; }   // r132
    return 1;
}
// quads without an index buffer: one buffer of 0 1 2 0 2 3, 4 5 6 4 6 7, ... for up to QUAD_MAX quads (more are drawn as the first QUAD_MAX)
#define QUAD_MAX 65536u
static VkBuffer quad_index_buffer(uint32_t *nq) {
    static VkBuffer b; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (*nq > QUAD_MAX) { VKRED_ONCE(58, "quad draw of %u quads: the first %u drawn", *nq, QUAD_MAX); *nq = QUAD_MAX; }
    pthread_mutex_lock(&mu);
    if (!b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, QUAD_MAX * 6 * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0));
        uint32_t *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&p));
        static const uint32_t pat[6] = {0, 1, 2, 0, 2, 3};
        for (uint32_t q = 0; q < QUAD_MAX; q++) for (int k = 0; k < 6; k++) p[q * 6 + k] = q * 4 + pat[k];
    }
    pthread_mutex_unlock(&mu);
    return b;
}
// r62: indirect quads (DrawArraysIndirect, primitive 7). The record {count, instances, first, base instance} is usually written by the GPU earlier in the frame
// (Hyrule Warriors: Age of Imprisonment's effects), so the CPU cannot expand it. A one-thread compute pass turns it into a VkDrawIndexedIndirectCommand
// {count / 4 * 6, instances, 0, first, base instance} over the shared quad index buffer: the upstream Metal backend's ixc_run / ixc_arrays (nvn_mtl.m, dm/gfx/msl/ixc.metal).
// A compute pass cannot run inside a render pass: an open one is ended here (it begins again at the draw). Before r62 the record was drawn as a triangle list of
// its vertices (wrong triangles; HWAoI lost the device right after the first ones, 11-07). DM_VK_IXC=0: the old way.
#include "ixc_quads_comp.spv.h"
static struct { int state; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; uint64_t runs; } g_ixq;
static int ixq_ready(void) {
    if (g_ixq.state) return g_ixq.state > 0;
    g_ixq.state = -1;
    { const char *e = getenv("DM_VK_IXC"); if (e && !atoi(e)) { VKLOG("indirect quads drawn as triangle lists (DM_VK_IXC=0)"); return 0; } }
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_ixq.dsl)) { VKRED_ONCE(102, "indirect quads: descriptor set layout failed (drawn as triangle lists)"); return 0; }
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n); vk_dsl_register(g_ixq.dsl, b, 2);
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_ixq.dsl, 0, NULL};   // no push constants: they would touch the draws' (r56 alpha test)
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_ixq.pl)) { VKRED_ONCE(102, "indirect quads: pipeline layout failed (drawn as triangle lists)"); return 0; }
    VkShaderModule m; VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof ixc_quads_comp_spv, ixc_quads_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) { VKRED_ONCE(102, "indirect quads: shader module failed (drawn as triangle lists)"); return 0; }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_ixq.pl, VK_NULL_HANDLE, -1};
    VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_ixq.pipe); vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { VKRED_ONCE(102, "indirect quads: compute pipeline failed (%d, drawn as triangle lists)", r); return 0; }
    g_ixq.state = 1; return 1;
}
// the converted arguments of the indirect quad draw whose record is at ind (20 bytes at *ab + *ao); 0: not converted (drawn the old way)
static int ixq_args(uint64_t ind, VkBuffer *ab, VkDeviceSize *ao) {
    if (!ixq_ready()) return 0;
    VkBuffer rb; VkDeviceSize ro;
    if (!vk_buf_at(ind, 16, &rb, &ro)) return 0;
    if (ro & 3) { VKRED_ONCE(103, "indirect quads: a record not 4-byte aligned (drawn as a triangle list)"); return 0; }
    VkDeviceSize al = V.props.limits.minStorageBufferOffsetAlignment ? V.props.limits.minStorageBufferOffsetAlignment : 16, r0 = ro / al * al;
    VkBuffer ob; VkDeviceSize oo; uint32_t *z = vk_scratch(32, al, &ob, &oo);
    memset(z, 0, 32); z[5] = (uint32_t)((ro - r0) / 4); z[6] = QUAD_MAX * 6;   // zeros: no draw if the pass never ran
    vk_end_pass_land();   // (as dispatch: the deferred uniform updates land first)
    VkCommandBuffer cb = vk_cmd();
    VkMemoryBarrier m1 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};   // the record's writers before the read
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m1, 0, NULL, 0, NULL);
    VkDescriptorSet set = vk_alloc_set(g_ixq.dsl);
    VkDescriptorBufferInfo bi[2] = {{rb, r0, ro - r0 + 16}, {ob, oo, 32}};
    VkWriteDescriptorSet wr[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL},
                                  {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL}};
    vkUpdateDescriptorSets(V.dev, 2, wr, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_ixq.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_ixq.pl, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, 1, 1, 1);
    VkMemoryBarrier m2 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &m2, 0, NULL, 0, NULL);
    if (!g_ixq.runs++) VKLOG("indirect quads: converted on the GPU into indexed indirect draws over the quad index buffer (first one: record %#llx; DM_VK_IXC=0 = the old triangle lists)", (unsigned long long)ind);
    else if (!(g_ixq.runs & (g_ixq.runs - 1)) && g_ixq.runs >= 1024) VKLOG("indirect quads: %llu converted so far (each ends the open render pass)", (unsigned long long)g_ixq.runs);
    *ab = ob; *ao = oo; return 1;
}
// quads: a triangle list of indices made on the CPU (from the game's index buffer for indexed draws)
static int quad_indices(uint32_t count, const uint8_t *src, int itype, int32_t first, VkBuffer *buf, VkDeviceSize *off) {
    uint32_t nq = count / 4; if (!nq) return 0;
    uint32_t *d = vk_scratch((VkDeviceSize)nq * 6 * 4, 4, buf, off);
    for (uint32_t q = 0; q < nq; q++) for (int k = 0; k < 6; k++) {
        static const int pat[6] = {0, 1, 2, 0, 2, 3}; uint32_t i = q * 4 + (uint32_t)pat[k];
        d[q * 6 + k] = !src ? (uint32_t)first + i : itype == 0 ? src[i] : itype == 1 ? ((const uint16_t *)src)[i] : ((const uint32_t *)src)[i];
    }
    return (int)(nq * 6);
}
// ---------------- transform feedback ----------------
// NVN's capture state (OP_TF_BIND / OP_TF_STATE). Each capturing draw (feedback on, a vertex shader translated with Xfb: shader_vk.py xfb_layout) is a Vulkan capture of its own:
// the buffers bound at the bytes written so far, Begin, the draw, End. So no pipeline is bound and no pass ends while a capture is active, and no counter buffer is read back:
// the host counts the bytes, as nvn_mtl.m tf_draw does (vertices the primitives emit × the buffer's stride). Xenoblade Chronicles 3 steps its GPU particles this way (8 shaders,
// up to 9 outputs interleaved in one buffer); before, those draws wrote nothing and the particles kept stale or zero state
static uint32_t xfb_verts(int prim, uint32_t n) {   // vertices a capture writes for n vertices of this primitive (strips and fans are written as lists)
    switch (topo(prim)) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return n & ~1u;
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return n >= 2 ? (n - 1) * 2 : 0;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return n / 3 * 3;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return n >= 3 ? (n - 2) * 3 : 0;
    default: return n;
    }
}
static int xfb_begin(VkCommandBuffer cb) {   // inside the pass, after the pipeline is bound; 1 when a capture began
    vkshader_t *vs = S.sh[0];
    if (!g_tf_on || !V.has_xfb || !vs || !vs->xfb || !g_xfb_on) return 0;
    VkBuffer b[4]; VkDeviceSize o[4], n[4];
    for (int k = 0; k < 4; k++) {
        vkpool_t *p = g_tf[k].addr ? vk_pool_of(g_tf[k].addr + g_tf_off[k], 4) : NULL;
        if (vs->xfb_stride[k] && p && g_tf_off[k] < g_tf[k].size && vk_buf_at(g_tf[k].addr + g_tf_off[k], 4, &b[k], &o[k])) {
            n[k] = g_tf[k].size - g_tf_off[k]; if (o[k] + n[k] > p->hi - p->lo) n[k] = p->hi - p->lo - o[k];
        } else { vk_scratch(64, 64, &b[k], &o[k]); n[k] = 64; if (vs->xfb_stride[k]) VKRED_ONCE(83, "transform feedback buffer %d unbound, full or outside the memory pools: its capture is dropped", k); }
    }
    vkCmdBindTransformFeedbackBuffersEXT(cb, 0, 4, b, o, n);
    vkCmdBeginTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
    return 1;
}
static void xfb_end(VkCommandBuffer cb, int prim, uint32_t count, uint32_t inst) {   // after the draw: the capture ends and the bytes it wrote are counted
    vkCmdEndTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
    uint32_t v = xfb_verts(prim, count) * (inst ? inst : 1); g_tf_in_pass = 1; g_tf_verts += v;
    for (int k = 0; k < 4; k++) {
        uint64_t m = (uint64_t)v * S.sh[0]->xfb_stride[k]; if (!m || !g_tf[k].addr) continue;
        if (g_tf_off[k] + m > g_tf[k].size) m = g_tf[k].size > g_tf_off[k] ? g_tf[k].size - g_tf_off[k] : 0;
        void vk_gpu_wrote(uint64_t a, uint64_t n); if (m) vk_gpu_wrote(g_tf[k].addr + g_tf_off[k], m);
        g_tf_off[k] += m;
    }
}
// DrawTransformFeedback draws the vertices the captures ended into one control buffer wrote: counted since Begin (g_tf_verts) and kept by control buffer address at End / Pause
// (a table by address: Xenoblade Chronicles 3 gives every particle emitter a control buffer of its own, hundreds of them, 32 bytes apart)
enum { TFC = 4096 }; static struct { uint64_t ctl; uint32_t verts; } g_tf_ctl[TFC];
static int tf_ctl_slot(uint64_t ctl, int add) {   // the entry of a control buffer; with add, a new one (the oldest in its probe range is replaced when they are all taken)
    unsigned h = (unsigned)((ctl >> 5) * 2654435761u) % TFC;
    for (int k = 0; k < 16; k++) { unsigned i = (h + (unsigned)k) % TFC; if (g_tf_ctl[i].ctl == ctl) return (int)i; if (!g_tf_ctl[i].ctl) return add ? (int)i : -1; }
    return add ? (int)h : -1;
}
static void tf_state(const p_tf_state *t) {
    switch (t->what & 3) {
    case 0: memset(g_tf_off, 0, sizeof g_tf_off); g_tf_verts = 0; g_tf_on = 1; break;   // Begin: written from the start of each buffer
    case 3: g_tf_on = 1; break;                                          // Resume: on from the bytes written
    default: g_tf_on = 0;                                                // End / Pause: what was captured is read by later draws (as vertices), after the barrier the next pass begins with
        if (g_tf_in_pass) { vk_end_pass(); g_tf_in_pass = 0; }
        int i = tf_ctl_slot(t->ctl, 1); g_tf_ctl[i].ctl = t->ctl; g_tf_ctl[i].verts = g_tf_verts;
    }
}
static void draw(const p_draw *d);
static void r136_draw(const char *kind, int prim, uint32_t count, uint32_t inst, uint64_t ind, int ok) {   // r136: the -2 listing's line per draw
    VKLOG("    %s%s prim %d count %u instances %u%s%#llx; shaders %016llx %016llx %016llx %016llx %016llx; targets %d (formats %d %d) depth format %d; viewport %.0f %.0f %.0f %.0f", kind, ok ? "" : " (not drawn)", prim, count, inst,
          ind ? " indirect " : " direct ", (unsigned long long)ind, (unsigned long long)(S.sh[0] ? S.sh[0]->key : 0), (unsigned long long)(S.sh[1] ? S.sh[1]->key : 0), (unsigned long long)(S.sh[2] ? S.sh[2]->key : 0),
          (unsigned long long)(S.sh[3] ? S.sh[3]->key : 0), (unsigned long long)(S.sh[4] ? S.sh[4]->key : 0), S.ncol, S.cfmt[0], S.cfmt[1], S.dfmt, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
}
static void trace_draw(const char *kind, int prim, uint32_t count, uint32_t inst, int itype) {
    VKLOG("draw: %s prim %d count %u instances %u itype %d; shaders %016llx %016llx %016llx; targets %d (formats %d %d %d %d) depth format %d samples %u, pass %ux%u; viewport %.0f %.0f %.0f %.0f; streams:",
          kind, prim, count, inst, itype, (unsigned long long)(S.sh[0] ? S.sh[0]->key : 0), (unsigned long long)(S.sh[1] ? S.sh[1]->key : 0), (unsigned long long)(S.sh[2] ? S.sh[2]->key : 0),
          S.ncol, S.cfmt[0], S.cfmt[1], S.cfmt[2], S.cfmt[3], S.dfmt, S.samples, S.pass_w, S.pass_h, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
    for (int i = 0; i < S.rt_n; i++) if (S.rt_bad[i]) VKLOG("  colour target %d: not a texture object (first word %#x): left out", i, S.rt_bad[i]);
    for (int i = 0; i < S.rt_n; i++) if (S.rt_has_col[i]) { vkimg_t *im = vk_tex(&S.rt_col[i]); const tex_t *t = &S.rt_col[i];
        VKLOG("  colour target %d: serial %llu → image %p: %ux%ux%u layers %u levels %u samples %u fmt %d vtype %d; nvn target %d format %#x flags %#x stride %u size %llu pool %p+%#llx",
              i, (unsigned long long)t->serial, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->d : 0, im ? im->layers : 0, im ? im->levels : 0, im ? im->samples : 0, im ? im->fmt : 0, im ? im->vtype : 0,
              t->d.target, t->d.format, t->d.flags, t->d.stride, (unsigned long long)t->L.size, (const void *)t->pool, (unsigned long long)t->off);
        if (S.rt_has_cview[i]) { const view_t *v = &S.rt_cview[i]; VKLOG("  its view: levels %d (%u+%u) layers %d (%u+%u) target %d (%u) format %d (%#x)",
              v->set_levels, v->base_level, v->nlevels, v->set_layers, v->min_layer, v->nlayers, v->set_target, v->target, v->set_format, v->format); } }
    if (S.rt_has_dep) { vkimg_t *im = vk_tex(&S.rt_dep); const tex_t *t = &S.rt_dep;
        VKLOG("  depth target: serial %llu → image %p: %ux%u fmt %d; nvn format %#x flags %#x size %llu pool %p+%#llx", (unsigned long long)t->serial, (void *)im, im ? im->w : 0, im ? im->h : 0,
              im ? im->fmt : 0, t->d.format, t->d.flags, (unsigned long long)t->L.size, (const void *)t->pool, (unsigned long long)t->off); }
    VKLOG("  scissor set %d: %d %d %d %d; depth range %.3f %.3f; viewport count first %.1f %.1f %.1f %.1f", S.sc_set, S.sc.x, S.sc.y, S.sc.w, S.sc.h, S.dnear, S.dfar, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
    vkshader_t *vsh = S.sh[0]; uint32_t in_mask = vsh ? vsh->local[0] : 0;
    for (int l = 0; l < 16; l++) if (in_mask >> l & 1) { uint32_t a = S.vattr[l]; VKLOG("  location %d: attrib state %#x (stream %u) stride %d divisor %d buffer %#llx +%llu", l, a, (a >> 16) & 0x1f,
        S.vstream[(a >> 16) & 0xf].stride, S.vstream[(a >> 16) & 0xf].divisor, (unsigned long long)S.vbuf[(a >> 16) & 0xf].address, (unsigned long long)S.vbuf[(a >> 16) & 0xf].size); }
}
// Indirect-count multi-draws (hle_nvn.c: a call of up to MDI_INLINE draws is recorded as max indirect draws carrying the count's address and their index). Each used to be drawn,
// past the count too, from stale records. Now the first of a run draws the whole run with vkCmdDraw(Indexed)IndirectCount, the GPU reading the count, and the rest are skipped.
// exec_ops scans the run at its first record (mdi_scan); DM_VK_MDI_COUNT=0 = the old way
static uint64_t g_mdi_cnt; static int g_mdi_n; static uint64_t g_mdi_stride;
static int mdi_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MDI_COUNT"); on = !(e && *e == '0') && vkCmdDrawIndirectCount && vkCmdDrawIndexedIndirectCount;
    VKLOG("indirect-count multi-draws: %s", on ? "vkCmdDraw(Indexed)IndirectCount" : "each record drawn (DM_VK_MDI_COUNT=0 or no device function)"); } return on; }
static void mdi_scan(const uint8_t *q, uint32_t op, uint64_t ind0, uint64_t cnt) {   // q: the record after a run's first
    int n = 1; uint64_t stride = 0;
    for (int guard = 0; guard < 1 << 16; guard++) {
        op_hdr h; memcpy(&h, q, sizeof h);
        if (h.op == OP_JUMP) { memcpy(&q, q + 8, 8); continue; }
        if (h.op != op || h.size < 8) break;
        uint64_t ind, c; int32_t i;
        if (op == OP_DRAW) { p_draw t; const p_draw *d = draw_rec(q + 8, h.size, &t); ind = d->ind; c = d->mdi_cnt; i = d->mdi_i; }
        else { p_draw_idx t; const p_draw_idx *d = draw_idx_rec(q + 8, h.size, &t); ind = d->ind; c = d->mdi_cnt; i = d->mdi_i; }
        if (c != cnt || i != n || ind <= ind0) break;
        if (n == 1) stride = ind - ind0; else if (ind - ind0 != stride * (uint64_t)n) break;
        n++; q += h.size;
    }
    g_mdi_cnt = cnt; g_mdi_n = n; g_mdi_stride = stride;
}
static int mdi_follower(uint64_t cnt, int i) { return cnt && i > 0 && cnt == g_mdi_cnt && i < g_mdi_n && mdi_on(); }   // drawn by its run's first record
// the run's first record: draw them all with the count read by the GPU; 0 when that cannot be done (the caller draws the record as before)
static int mdi_draw(VkCommandBuffer cb, uint64_t ind, uint64_t cnt, int i, uint32_t rec, int indexed, int ok) {
    if (!cnt || i || cnt != g_mdi_cnt || !mdi_on()) return 0;
    uint64_t st = g_mdi_n > 1 ? g_mdi_stride : rec; VkBuffer b, cbf; VkDeviceSize o, co;
    if (st < rec || st % 4 || st > 0xffffffffu || !vk_buf_at(ind, st * (uint64_t)(g_mdi_n - 1) + rec, &b, &o) || o % 4 || !vk_buf_at(cnt, 4, &cbf, &co) || co % 4) { VKRED_ONCE(101, "an indirect-count multi-draw not drawable with the GPU's count (stride %llu): its records drawn each", (unsigned long long)st); return 0; }
    { static int n; if (n < 8) { n++; VKLOG("indirect-count multi-draw: %d records, stride %llu, count at %#llx", g_mdi_n, (unsigned long long)st, (unsigned long long)cnt); } }
    if (ok) { if (indexed) vkCmdDrawIndexedIndirectCount(cb, b, o, cbf, co, (uint32_t)g_mdi_n, (uint32_t)st); else vkCmdDrawIndirectCount(cb, b, o, cbf, co, (uint32_t)g_mdi_n, (uint32_t)st); }
    return 1;
}
// s18 (with the s15 probe, DM_VK_SLOWSUB): a non-indexed draw's time by part, reported with each slow submission (run 19: 35 DRAWs
// took 45-80 ms of wall time a frame with little CPU). 0 quad conversion, 1 prepare_draw, 2 command buffer and queries, 3 indirect, 4 quads, 5 plain
extern int g_ss_on; uint64_t g_ss_dr[8], g_ss_drn[8]; static uint64_t g_dr_t; static int g_dr_k = -1;
static inline void dr_mark(int k) { uint64_t t = now_ns(); if (g_dr_k >= 0) g_ss_dr[g_dr_k] += t - g_dr_t; g_dr_t = t; g_dr_k = k; if (k >= 0) g_ss_drn[k]++; }
#define DR(k) do { if (g_ss_on > 0) dr_mark(k); } while (0)
static _Thread_local VkDescriptorBufferInfo mesh_draw_args;
static const uint8_t *g_rec_prev;
#if defined(DM_SNAPRYU)
#include "oot_mesh_batch.h"
#endif
static void draw_mesh_tasks(const p_draw *d) {
    static PFN_vkCmdDrawMeshTasksEXT draw_direct;
    static PFN_vkCmdDrawMeshTasksIndirectEXT draw_indirect;
    static PFN_vkCmdDrawMeshTasksIndirectCountEXT draw_indirect_count;
    if (!draw_direct)
        draw_direct = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(V.dev, "vkCmdDrawMeshTasksEXT");
    if (!draw_indirect)
        draw_indirect = (PFN_vkCmdDrawMeshTasksIndirectEXT)vkGetDeviceProcAddr(V.dev, "vkCmdDrawMeshTasksIndirectEXT");
    if (!draw_direct || !draw_indirect) { VKRED_ONCE(198, "NVN mesh draw requires VK_EXT_mesh_shader"); return; }
    if (!d->ind && d->count <= 0) return;
    const int multi = d->ind && (d->mdi_cnt || d->count > 1);
    const uint32_t ndraw = multi ? (d->count > 4096 ? 4096u : d->count > 0 ? (uint32_t)d->count : 1u) : 1u;
    const uint64_t st = multi && g_mdi_stride >= 8 ? g_mdi_stride : 8ull;
    VkBuffer src = VK_NULL_HANDLE, cnt_buf = VK_NULL_HANDLE;
    VkDeviceSize src_offset = 0, cnt_offset = 0;
    if (d->ind && !vk_buf_at(d->ind, st * (uint64_t)(ndraw - 1) + 8ull, &src, &src_offset)) {
        VKRED_ONCE(199, "NVN mesh indirect arguments outside memory pools");
        return;
    }
    if (d->mdi_cnt) {
        if (!draw_indirect_count)
            draw_indirect_count = (PFN_vkCmdDrawMeshTasksIndirectCountEXT)vkGetDeviceProcAddr(V.dev, "vkCmdDrawMeshTasksIndirectCountEXT");
        if (!draw_indirect_count || !vk_buf_at(d->mdi_cnt, 4, &cnt_buf, &cnt_offset) || (cnt_offset & 3)) {
            static int red_mcnt; if (!red_mcnt++) VKLOG("[RED] NVN mesh multi-draw count buffer unavailable or unaligned (%#llx)", (unsigned long long)d->mdi_cnt);
            return;
        }
    }
#if defined(DM_SNAPRYU)
    if (src && oot_mesh_take(g_rec_prev, d->ind, st, ndraw, src, src_offset, &mesh_draw_args))
        goto mesh_args_ready;
#endif
    VkDeviceSize alignment = V.props.limits.minStorageBufferOffsetAlignment;
    const VkDeviceSize scratch_bytes = 16ull * (VkDeviceSize)ndraw;
    uint32_t *args = vk_scratch((size_t)scratch_bytes, alignment < 4 ? 4 : alignment, &mesh_draw_args.buffer, &mesh_draw_args.offset);
    mesh_draw_args.range = scratch_bytes;
    if (!multi) {
        args[0] = (uint32_t)d->count; args[1] = args[2] = 1; args[3] = (uint32_t)d->first;
    } else {
        for (uint32_t k = 0; k < ndraw; k++) { args[4 * k + 0] = 0; args[4 * k + 1] = 1; args[4 * k + 2] = 1; args[4 * k + 3] = 0; }
    }
    if (src) {
        vk_end_pass();
        VkCommandBuffer cb = vk_cmd();
        VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
        VkDeviceSize dst = mesh_draw_args.offset;
        if (!multi) {
            VkBufferCopy copies[2] = {{src_offset, dst, 4}, {src_offset + 4, dst + 12, 4}};
            vkCmdCopyBuffer(cb, src, mesh_draw_args.buffer, 2, copies);
        } else {
            VkBufferCopy copies[128];
            for (uint32_t base = 0; base < ndraw; base += 64) {
                const uint32_t chunk = ndraw - base > 64 ? 64 : ndraw - base;
                for (uint32_t i = 0; i < chunk; i++) {
                    const uint32_t k = base + i;
                    copies[2 * i + 0] = (VkBufferCopy){src_offset + (VkDeviceSize)k * st, dst + (VkDeviceSize)k * 16, 4};
                    copies[2 * i + 1] = (VkBufferCopy){src_offset + (VkDeviceSize)k * st + 4, dst + (VkDeviceSize)k * 16 + 12, 4};
                }
                vkCmdCopyBuffer(cb, src, mesh_draw_args.buffer, chunk * 2, copies);
            }
        }
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, 0, 1, &barrier, 0, NULL, 0, NULL);
    }
#if defined(DM_SNAPRYU)
mesh_args_ready:
#endif
    if (!prepare_draw(DM_PRIM_MESH_TASKS, 0, d, NULL) || !draw_allowed() || (dbg_draw() & 1)) return;
    VkCommandBuffer cb = vk_cmd();
    vk_oq_draw(cb); if (g_occ2) vk_occ2_begin(cb, vk_occ2_serial() - 1); if (g_rcg_on) rcg_begin(cb, 0);
    vk_bar_flush(cb);
    if (!src) draw_direct(cb, (uint32_t)d->count, 1, 1);
    else if (cnt_buf) draw_indirect_count(cb, mesh_draw_args.buffer, mesh_draw_args.offset, cnt_buf, cnt_offset, ndraw, 16);
    else draw_indirect(cb, mesh_draw_args.buffer, mesh_draw_args.offset, ndraw, multi ? 16 : (uint32_t)sizeof(VkDrawMeshTasksIndirectCommandEXT));
    if (g_occ2) vk_occ2_end();
    static int logged;
    if (logged < 8) { logged++; VKLOG("NVN mesh draw submitted (EXT, GPU firstTask, indirect=%d, multi=%d, count=%d, groups=%d, first=%d)", !!src, multi, !!cnt_buf, d->count, d->first); }
}
// Cross-chunk index buffer staging (DM_VK_IDX_SPAN=1, default on): lazy 64 MiB ring allocated only if an index span crosses ZC_CHUNK boundaries.
enum { IMIR_BYTES = 64u << 20 };
static VkBuffer g_imir_b; static VkDeviceMemory g_imir_m; static uint8_t *g_imir_p; static uint64_t g_imir_w; static int g_imir_init;
static int imir_put(const void *src, uint64_t len, VkBuffer *ob, VkDeviceSize *oo) {
    if (!len || len > (IMIR_BYTES >> 2)) return 0;
    if (!g_imir_init) {
        g_imir_init = -1;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, IMIR_BYTES, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void *p = NULL;
        if (!vkCreateBuffer(V.dev, &bi, NULL, &b)) {
            VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, b, &rq);
            uint32_t mt = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, mt};
            if (mt != UINT32_MAX && !vkAllocateMemory(V.dev, &ai, NULL, &m) && !vkBindBufferMemory(V.dev, b, m, 0) && !vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)) {
                g_imir_b = b; g_imir_m = m; g_imir_p = (uint8_t *)p; g_imir_init = 1;
            } else { if (b) vkDestroyBuffer(V.dev, b, NULL); if (m) vkFreeMemory(V.dev, m, NULL); }
        }
    }
    if (g_imir_init <= 0) return 0;
    uint64_t a = (g_imir_w + 3ull) & ~3ull;
    uint64_t o = a % IMIR_BYTES;
    if (o + len > IMIR_BYTES) { a += IMIR_BYTES - o; o = 0; }
    g_imir_w = a + len;
    memcpy(g_imir_p + o, src, (size_t)len);
    *ob = g_imir_b; *oo = (VkDeviceSize)o;
    return 1;
}
static int idx_span_fix(const p_draw_idx *d, uint64_t ilen, VkBuffer *ib, VkDeviceSize *io) {
    static int on = -1; if (on < 0) on = dm_env_bool("DM_VK_IDX_SPAN", 1);
    if (!on || d->ind || ilen <= 1 || ilen > (16ull << 20)) return 0;
    vkpool_t *p0 = vk_pool_of(d->ibuf, 1), *p1 = vk_pool_of(d->ibuf + ilen - 1, 1);
    if (!p0 || !p1 || p0 == p1) return 0;
    if (vk_sub_gw_overlaps(d->ibuf, ilen)) return 0;
    if (!imir_put((const void *)(uintptr_t)d->ibuf, ilen, ib, io)) return 0;
    static uint64_t n; if (++n <= 8 || !(n & (n - 1)))
        VKLOG("idxspan: index buffer %#llx +%llu crosses pool chunks (%#llx..%#llx -> %#llx..%#llx): staged contiguous copy (%llu so far; DM_VK_IDX_SPAN=0 off)",
              (unsigned long long)d->ibuf, (unsigned long long)ilen, (unsigned long long)p0->lo, (unsigned long long)p0->hi,
              (unsigned long long)p1->lo, (unsigned long long)p1->hi, (unsigned long long)n);
    return 1;
}
static void draw_body(const p_draw *d);
static void draw(const p_draw *d) { if (mdi_follower(d->mdi_cnt, d->mdi_i)) return; DR(0); draw_body(d); if (g_occ2) vk_occ2_end(); DR(-1); }
static void draw_body(const p_draw *d) {
    if (d->prim == DM_PRIM_MESH_TASKS) { g_draw_binst = 0; draw_mesh_tasks(d); return; }
    if (d->mdi_cnt && !mdi_on()) VKRED_ONCE(52, "multi-draw indirect with a count: drawn once");
    int prim = d->prim;
    g_draw_binst = d->ind ? 0 : (uint32_t)d->base_instance;
    VkBuffer ixb = VK_NULL_HANDLE; VkDeviceSize ixo = 0;
    if (d->ind && prim == 7 && !d->mdi_cnt && !ixq_args(d->ind, &ixb, &ixo)) ixb = VK_NULL_HANDLE;
    DR(1);   // s18
    if (!prepare_draw(prim == 7 ? 4 : prim, prim == 7, d, NULL)) return;
    DR(2);   // s18
    VkCommandBuffer cb = vk_cmd(); vk_oq_draw(cb); if (g_occ2) vk_occ2_begin(cb, vk_occ2_serial() - 1); if (g_rcg_on) rcg_begin(cb, 0);
    int g_ok = draw_allowed(); if (g_x_listpasses) r136_draw("draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, d->ind, g_ok); if (g_ok == 2 || (g_tracing && g_x_tracepass >= 0)) trace_draw("draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, -1);
    if (g_nskip && skip_fs()) g_ok = 0;
    if (g_var_now == 10 && prim == 7) g_ok = 0; if (g_var_now == 11 && prim != 7) g_ok = 0;
    { static int nq, nn; if (g_var_now) { if (prim == 7) nq++; else nn++; if ((nq + nn) % 50 == 1) VKLOG("draws from the found one on: %d quads, %d others", nq, nn); } }
    uint32_t inst = d->instances ? (uint32_t)d->instances : 1;
    { static int n; if (n < 12 && (d->ind || (uint32_t)d->count > (1u << 20) || inst > (1u << 16))) { n++;
        VKLOG("unusual draw: count %u instances %u indirect %#llx prim %d first %d", (unsigned)d->count, inst, (unsigned long long)d->ind, d->prim, d->first); } }
    if (d->ind) { g_r131.ind++; DR(3);   // s18
        VkBuffer b; VkDeviceSize o;
        uint64_t ind_a = d->ind;
        if (!vk_pool_of(ind_a, 16) && dm_sdk_ounce()) {
            uint64_t av = 0, pa = nvn_vpool_phys(ind_a, &av);
            if (pa && av >= 16) ind_a = pa;
        }
        if (g_tf_on && S.sh[0] && S.sh[0]->xfb) VKRED_ONCE(84, "indirect draw under transform feedback: not captured");
        if (ixb) { r144_note(ind_a, ixb, ixo, g_ok); uint32_t nq = QUAD_MAX; VkBuffer qb = quad_index_buffer(&nq); bc_index(cb, qb, 0, VK_INDEX_TYPE_UINT32); if (!(dbg_draw() & 1) && g_ok) vkCmdDrawIndexedIndirect(cb, ixb, ixo, 1, 20); return; }
        if (prim == 7) VKRED_ONCE(104, "indirect quads with a draw count or not converted: drawn as triangle lists");
        if (mdi_draw(cb, ind_a, d->mdi_cnt, d->mdi_i, 16, 0, !(dbg_draw() & 1) && g_ok)) return;
        if (vk_buf_at(ind_a, 16, &b, &o)) {
            if (!(dbg_draw() & 1) && g_ok) vkCmdDrawIndirect(cb, b, o, 1, 16);
        } else {
            VKRED_ONCE(53, "indirect draw arguments outside the memory pools");
        }
        return;
    }
    if (prim == 7) { g_r131.quad++; DR(4);
        uint32_t nq = (uint32_t)d->count / 4; if (!nq) return;
        if (g_tf_on && S.sh[0] && S.sh[0]->xfb) VKRED_ONCE(85, "quads under transform feedback: not captured");
        VkBuffer qb = quad_index_buffer(&nq);
        bc_index(cb, qb, 0, VK_INDEX_TYPE_UINT32); if (!(dbg_draw() & 1) && g_ok) vkCmdDrawIndexed(cb, nq * 6, inst, 0, g_var_now == 4 ? 0 : d->first, (uint32_t)d->base_instance); return; }
    if (prim == 2) VKRED_ONCE(54, "line loops drawn as line strips");
    DR(5);   // s18
    if (!(dbg_draw() & 1) && g_ok) { int xf = xfb_begin(cb); uint32_t bi = r132_binst((uint32_t)d->base_instance, inst); if ((g_x_vb || g_x_ib) && g_r131_dupok && !xf) r135_force(cb, 0); vkCmdDraw(cb, (uint32_t)d->count, inst, (uint32_t)d->first, bi);
        for (int r = r131_draw(0, (uint32_t)d->count, inst, xf); r > 0; r--) vkCmdDraw(cb, (uint32_t)d->count, inst, (uint32_t)d->first, bi);
        if (xf) xfb_end(cb, prim, (uint32_t)d->count, inst); }
}
static void draw_idx_body(const p_draw_idx *d);
static void draw_idx(const p_draw_idx *d) { draw_idx_body(d); if (g_occ2) vk_occ2_end(); }
static void draw_idx_body(const p_draw_idx *d) {
    if (mdi_follower(d->mdi_cnt, d->mdi_i)) return;
    if (d->mdi_cnt && !mdi_on()) VKRED_ONCE(55, "multi-draw indirect (indexed) with a count: drawn once");
    int prim = d->prim;
    g_draw_binst = d->ind ? 0 : (uint32_t)d->base_instance;
    if (!prepare_draw(prim == 7 ? 4 : prim, 1 + (g_x_irun && !d->ind && prim != 7 && !d->base_instance && !g_x_inst && (d->instances ? (uint32_t)d->instances : 1) <= IRUN_CAP), NULL, d)) return;
    VkCommandBuffer cb = vk_cmd(); vk_oq_draw(cb); if (g_occ2) vk_occ2_begin(cb, vk_occ2_serial() - 1); if (g_rcg_on) rcg_begin(cb, 0);
    int g_ok = draw_allowed(); if (g_x_listpasses) r136_draw("indexed draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, d->ind, g_ok); if (g_ok == 2 || (g_tracing && g_x_tracepass >= 0)) trace_draw("indexed draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, d->itype);
    if (g_nskip && skip_fs()) g_ok = 0;
    if (g_var_now == 11) g_ok = 0;
    VkIndexType it = d->itype == 0 ? VK_INDEX_TYPE_UINT8_EXT : d->itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    uint32_t isz = d->itype == 0 ? 1 : d->itype == 1 ? 2 : 4;
    VkBuffer ib; VkDeviceSize io;
    uint64_t ilen = d->ind || !d->count ? 1 : (uint64_t)(uint32_t)d->count * isz;
    uint64_t ibuf_a = d->ibuf;
    if (!vk_pool_of(ibuf_a, 1) && dm_sdk_ounce()) {
        uint64_t av = 0, pa = nvn_vpool_phys(ibuf_a, &av);
        if (pa && av >= isz) { ibuf_a = pa; if (ilen > av) ilen = av; }
    }
    const int ifull = vk_buf_at(ibuf_a, ilen, &ib, &io);
    if (!ifull) {
        p_draw_idx tmp_d = *d; tmp_d.ibuf = ibuf_a;
        if (!idx_span_fix(&tmp_d, ilen, &ib, &io) && !(ilen > 1 && vk_buf_at(ibuf_a, 1, &ib, &io))) {
            VKRED_ONCE(56, "index buffer outside the memory pools");
            return;
        }
    }
    if (g_ubolog_key && S.sh[0] && S.sh[0]->key == g_ubolog_key && g_ubolog_n > 0) {
        const uint8_t *ix = (const uint8_t *)(uintptr_t)ibuf_a; uint64_t h = 0xcbf29ce484222325ull; uint32_t mn = ~0u, mx = 0;
        for (uint32_t i = 0; i < (uint32_t)d->count; i++) { uint32_t v = isz == 1 ? ix[i] : isz == 2 ? ((const uint16_t *)ix)[i] : ((const uint32_t *)ix)[i]; h = (h ^ v) * 1099511628211ull; if (v < mn) mn = v; if (v > mx) mx = v; }
        VKLOG("ubo: present %llu index buffer %#llx count %d base vertex %d indirect %#llx hash %016llx range %u..%u", (unsigned long long)g_tex_frame, (unsigned long long)ibuf_a, d->count, d->base_vertex,
              (unsigned long long)d->ind, (unsigned long long)h, mn, mx); }
    uint32_t inst = d->instances ? (uint32_t)d->instances : 1;
    { static int n; if (n < 12 && (d->itype == 0 || d->ind || (uint32_t)d->count > (1u << 20) || inst > (1u << 16))) { n++;
        VKLOG("unusual indexed draw: itype %d count %u instances %u indirect %#llx prim %d base vertex %d", d->itype, (unsigned)d->count, inst, (unsigned long long)d->ind, d->prim, d->base_vertex); } }
    if (d->ind && prim == 7) VKRED_ONCE(105, "indexed indirect quads: drawn as triangle lists (not converted yet)");
    if (d->ind) {
        g_r131.ind++; VkBuffer b; VkDeviceSize o;
        uint64_t ind_a = d->ind;
        if (!vk_pool_of(ind_a, 20) && dm_sdk_ounce()) {
            uint64_t av = 0, pa = nvn_vpool_phys(ind_a, &av);
            if (pa && av >= 20) ind_a = pa;
        }
        ind_note(d, isz); bc_index(cb, ib, io, it);
        if (mdi_draw(cb, ind_a, d->mdi_cnt, d->mdi_i, 20, 1, !(dbg_draw() & 1) && g_ok)) return;
        if (vk_buf_at(ind_a, 20, &b, &o)) if (!(dbg_draw() & 1) && g_ok) vkCmdDrawIndexedIndirect(cb, b, o, 1, 20);
        return;
    }
    if (prim == 7) { g_r131.quad++; VkBuffer b; VkDeviceSize o; int n = quad_indices((uint32_t)d->count, (const uint8_t *)(uintptr_t)ibuf_a, d->itype, 0, &b, &o); if (!n) return;
        bc_index(cb, b, o, VK_INDEX_TYPE_UINT32); if (!(dbg_draw() & 1) && g_ok) vkCmdDrawIndexed(cb, (uint32_t)n, inst, 0, d->base_vertex, (uint32_t)d->base_instance); return; }
    if (io % isz) { VKRED_ONCE(57, "index buffer offset not aligned to its index size"); return; }
    bc_index(cb, ib, io, it);
    if (!(dbg_draw() & 1) && g_ok) { int xf = xfb_begin(cb); uint32_t bi = r132_binst((uint32_t)d->base_instance, inst); if ((g_x_vb || g_x_ib) && g_r131_dupok && !xf) r135_force(cb, 1); if (!r151_draw(cb, d->count, inst, d->base_vertex, bi, xf) && !r142_merge(cb, d->count, inst, d->base_vertex, bi, xf)) vkCmdDrawIndexed(cb, (uint32_t)d->count, inst, 0, d->base_vertex, bi);
        for (int r = r131_draw(1, (uint32_t)d->count, inst, xf); r > 0; r--) vkCmdDrawIndexed(cb, (uint32_t)d->count, inst, 0, d->base_vertex, bi);
        if (xf) xfb_end(cb, prim, (uint32_t)d->count, inst); }
}
static nvn_hmap g_cpipes = {.klen = 24};   // {shader, its integer-texel bindings}
// Donkey Kong Bananza's NDSR upscaler (agl_ndsr.pck, 24 compute variants, 11-04 r23): a neural network on the Switch 2's tensor cores, translated with HMMA emulated
// in shared memory (dmsh_hmma16816_f16), up to 37 ms a dispatch on Turnip. Replaced by a bilinear blit of its sampled input onto its storage image output, as Eglantine
// performance-4 does in kepler_compute.cpp UpscaleInsteadOfNativeProgram. DM_VK_NDSR=1 runs the network. Cost when off: a 24-key scan per dispatch (~70 dispatches a frame)
static const uint64_t k_ndsr[] = {
    0x131d7dcc054f92b9ull, 0xc56db3d5a0f1b5afull, 0x7629d857a0a93833ull, 0xeb0af4c68c522092ull,
    0x75e2ecd80c1e9fb8ull, 0x5e0110401b4a3d8full, 0x0e351bd8ef324466ull, 0x7a8dcb28fa38987dull,
    0x3b716012fcd10575ull, 0x446761e211ec30d8ull, 0x5c5876712b1ebd78ull, 0x9e5597e2fcfc3c2full,
    0x8df4d4ba8fa94292ull, 0x06946f57dd8833c3ull, 0xa9fed0568668bf97ull, 0x1c144a902af468deull,
    0x7ae23d53ffb1c2ffull, 0x14a8aaf3e0a9edbdull, 0xc8910045dc5b59afull, 0x1a4c427f99c58569ull,
    0xf8a6a2e42fe156a6ull, 0xd19ea940b265456full, 0xf585ba048398f697ull, 0xf13b72178b0d5e9full};
static void copy_t2t(const p_copy_t2t *c);
static void clear_tex(const p_clear_tex *c);
// r29 (11-04): Snapdragon GSR 1 in place of the NDSR network (shaders/gsr1.comp, BSD-3-Clause): one compute pass, input rectangle -> output rectangle
#include "gsr1_comp.spv.h"
static struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkSampler samp; int state;   // state 0 not made, 1 ready, -1 failed
                VkImage timg; VkDeviceMemory tmem; VkImageView tview; uint32_t tw, th; int tnew; } g_gsr;   // r29b: GSR1 writes this RGBA16F image, copied to the output (r29: Turnip gave the R11G11B10F output no storage usage)
static int gsr_tmp(uint32_t w, uint32_t h) {   // the RGBA16F image at the output's size (made again when that changes)
    if (g_gsr.timg && g_gsr.tw == w && g_gsr.th == h) return 1;
    if (g_gsr.timg) { vkDeviceWaitIdle(V.dev); vkDestroyImageView(V.dev, g_gsr.tview, NULL); vkDestroyImage(V.dev, g_gsr.timg, NULL); vkFreeMemory(V.dev, g_gsr.tmem, NULL); g_gsr.timg = VK_NULL_HANDLE; }
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(V.dev, &ic, NULL, &g_gsr.timg)) { g_gsr.timg = VK_NULL_HANDLE; VKRED_ONCE(98, "GSR1: its %ux%u image failed: blit instead", w, h); return 0; }
    VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, g_gsr.timg, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_gsr.timg, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkAllocateMemory(V.dev, &ai, NULL, &g_gsr.tmem) || vkBindImageMemory(V.dev, g_gsr.timg, g_gsr.tmem, 0) || (vi.image = g_gsr.timg, vkCreateImageView(V.dev, &vi, NULL, &g_gsr.tview))) {
        vkDestroyImage(V.dev, g_gsr.timg, NULL); g_gsr.timg = VK_NULL_HANDLE; VKRED_ONCE(98, "GSR1: its %ux%u image failed: blit instead", w, h); return 0; }
    g_gsr.tw = w; g_gsr.th = h; g_gsr.tnew = 1; VKLOG("GSR1: %ux%u RGBA16F image made", w, h); return 1;
}
typedef struct { float vp[4], src[4]; int32_t dst[4]; float tune[4], tune2[4]; } gsr_pc;   // tune: edge threshold, edge sharpness (r31)
static int gsr_ready(void) {
    if (g_gsr.state) return g_gsr.state > 0;
    g_gsr.state = -1;
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_gsr.dsl)) { VKRED_ONCE(96, "GSR1: descriptor set layout failed: blit instead"); return 0; }
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n); vk_dsl_register(g_gsr.dsl, b, 2);
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gsr_pc)};
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_gsr.dsl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_gsr.pl)) { VKRED_ONCE(96, "GSR1: pipeline layout failed: blit instead"); return 0; }
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (vkCreateSampler(V.dev, &si, NULL, &g_gsr.samp)) { VKRED_ONCE(96, "GSR1: sampler failed: blit instead"); return 0; }
    VkShaderModule m; VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof gsr1_comp_spv, gsr1_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) { VKRED_ONCE(96, "GSR1: shader module failed: blit instead"); return 0; }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_gsr.pl, VK_NULL_HANDLE, -1};
    VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_gsr.pipe); vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { VKRED_ONCE(96, "GSR1: compute pipeline failed (%d): blit instead", r); return 0; }
    g_gsr.state = 1; VKLOG("GSR1 ready (Snapdragon Game Super Resolution 1 replaces agl's NDSR network; DM_VK_NDSR=1 network, =3 bilinear blit)"); return 1;
}
// Bananza on Turnip can leave the previous contents of the RGBA16F storage
// image intact after the GSR1 dispatch, especially under concurrent LSFG load.
// Draw the same filter straight into the game's HDR colour attachment. The
// normal compute path is still used for other titles, devices and formats.
#include "fsr1_vert.spv.h"
#include "gsr1_frag.spv.h"

static struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    int state;
} g_gsr_direct;

static int gsr_direct_target(const vkimg_t *dst) {
#if defined(DM_SNAPRYU) && defined(_WIN32)
    const uint64_t tid = nvnh_title_id();
    return g_vk_turnip && (tid == 0x040074A01BF12000ULL || tid == 0x0400486024DEC000ULL) && V.has_dynrender &&
           dst->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && (dst->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
#else
    (void)dst;
    return 0;
#endif
}

static int gsr_direct_ready(void) {
    if (g_gsr_direct.state) return g_gsr_direct.state > 0;
    g_gsr_direct.state = -1;
    VkDescriptorSetLayoutBinding tex = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &tex};
    VkPushConstantRange pc = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(gsr_pc)};
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_gsr_direct.dsl, 1, &pc};
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fsr1_vert_spv, fsr1_vert_spv};
    VkShaderModuleCreateInfo fc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof gsr1_frag_spv, gsr1_frag_spv};
    VkResult result = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_gsr_direct.dsl);
    if (result != VK_SUCCESS) goto failed;
    result = vkCreatePipelineLayout(V.dev, &pi, NULL, &g_gsr_direct.pl);
    if (result != VK_SUCCESS) goto failed;
    result = vkCreateShaderModule(V.dev, &vc, NULL, &vs);
    if (result != VK_SUCCESS) goto failed;
    result = vkCreateShaderModule(V.dev, &fc, NULL, &fs);
    if (result != VK_SUCCESS) goto failed;

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState colour = {.colorWriteMask = 0xf};
    VkPipelineColorBlendStateCreateInfo blend = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, 0, 1, &colour};
    VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dynamic};
    VkFormat fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &fmt};
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, 0, 2, stages,
        &vi, &ia, NULL, &vp, &rs, &ms, NULL, &blend, &dy, g_gsr_direct.pl, VK_NULL_HANDLE};
    result = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &g_gsr_direct.pipe);
    if (result != VK_SUCCESS) goto failed;
    vkDestroyShaderModule(V.dev, vs, NULL);
    vkDestroyShaderModule(V.dev, fs, NULL);
    void vk_dsl_register(VkDescriptorSetLayout, const VkDescriptorSetLayoutBinding *, uint32_t);
    vk_dsl_register(g_gsr_direct.dsl, &tex, 1);
    g_gsr_direct.state = 1;
    VKLOG("Bananza Turnip GSR1: direct HDR colour attachment");
    return 1;

failed:
    if (fs) vkDestroyShaderModule(V.dev, fs, NULL);
    if (vs) vkDestroyShaderModule(V.dev, vs, NULL);
    if (g_gsr_direct.pl) vkDestroyPipelineLayout(V.dev, g_gsr_direct.pl, NULL);
    if (g_gsr_direct.dsl) vkDestroyDescriptorSetLayout(V.dev, g_gsr_direct.dsl, NULL);
    VKLOG("Bananza Turnip GSR1: direct pipeline unavailable (%d), using bilinear blit", result);
    return 0;
}

static void gsr_direct_draw(VkCommandBuffer cb, VkImageView src, VkImageView dst, const gsr_pc *pc) {
    VkDescriptorSet set = vk_alloc_set(g_gsr_direct.dsl);
    VkDescriptorImageInfo image = {g_gsr.samp, src, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, NULL, NULL};
    vkUpdateDescriptorSets(V.dev, 1, &write, 0, NULL);
    VkRect2D rect = {{pc->dst[0], pc->dst[1]}, {(uint32_t)pc->dst[2], (uint32_t)pc->dst[3]}};
    VkViewport viewport = {(float)rect.offset.x, (float)rect.offset.y, (float)rect.extent.width, (float)rect.extent.height, 0, 1};
    VkRenderingAttachmentInfo colour = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = dst,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo render = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, rect, 1, 0, 1, &colour};
    vkCmdBeginRendering(cb, &render);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_gsr_direct.pipe);
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &rect);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_gsr_direct.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_gsr_direct.pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof *pc, pc);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    // The following guest draw must rebind its pipeline, descriptors and dynamic state.
    g_cmd_gen++;
    S.bound_pipe = VK_NULL_HANDLE;
}

#if defined(DM_SNAPRYU)
#include "oot_movie_comp.spv.h"

// Only the final full-frame AV1 upscaler. The earlier 1:1 conversion and
// the HDR scene passes use different shaders, formats and extents.
static int oot_movie_pass(uint64_t key, const tex_t *in, const tex_t *out, const uint32_t *r) {
    return key == UINT64_C(0x4f41ccf24f163e0d) && nvnh_oot_gpu_active() && vk_eden_mode() &&
           in->d.format == 0x3d && in->d.width == 1920 && in->d.height == 1080 && in->d.levels == 1 &&
           out->d.format == 0x38 && out->d.width == 2560 && out->d.height == 1440 && out->d.levels == 1 &&
           !r[0] && !r[1] && r[2] == 1919 && r[3] == 1079 &&
           !r[4] && !r[5] && r[6] == 2559 && r[7] == 1439;
}

// Reuse GSR's descriptor layout and clamp-to-edge linear sampler. The
// shader writes the display codes directly, without a float -> sRGB blit.
static VkPipeline oot_movie_pipeline(void) {
    static VkPipeline pipe;
    static int attempted;
    if (attempted) return pipe;
    attempted = 1;
    VkShaderModule m;
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                   sizeof oot_movie_spv, oot_movie_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL},
        g_gsr.pl, VK_NULL_HANDLE, -1};
    VkResult result = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &pipe);
    vkDestroyShaderModule(V.dev, m, NULL);
    if (result != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    return pipe;
}
#endif

static int gsr_run(const tex_t *in, const tex_t *out, const uint32_t *pw, int movie) {   // 0: not possible here, the caller blits
    if (!gsr_ready()) return 0;
    vk_end_pass();   // (as copy_t2t: before the lookups, which may record uploads)
    tex_t storage;
    if (movie) {
        storage = *out;
        storage.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;
        out = &storage;
    }
    vkimg_t *si = NULL, *di = vk_tex(out); if (di) vk_tex_gpu_mark(out);   // r72
    VkImageView sv = vk_tex_view(in, NULL, 1, 0, 0, &si), dv;
    VkFormatProperties dp = {0}; if (di) vkGetPhysicalDeviceFormatProperties(V.pd, di->fmt, &dp);
    const vkfmt_t *sf = in ? vk_fmt(in->d.format) : NULL, *df = out ? vk_fmt(out->d.format) : NULL;
    if (!sv || !si || !di || si->aspect != VK_IMAGE_ASPECT_COLOR_BIT || di->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        (sf && sf->is_int) || (df && df->is_int) || !(di->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || di->samples > 1) {
        VKRED_ONCE(97, "GSR1: the output cannot take a copy (format %d, usage %#x): blit instead", di ? di->fmt : 0, di ? di->usage : 0); return 0; }
    VkPipeline movie_pipe = VK_NULL_HANDLE;
#if defined(DM_SNAPRYU)
    if (movie && si != di && si->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
        (di->fmt == VK_FORMAT_R8G8B8A8_UNORM ||
         (di->fmt == VK_FORMAT_R8G8B8A8_SRGB && (di->cflags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))) &&
        (di->usage & VK_IMAGE_USAGE_STORAGE_BIT) && si->samples == 1 &&
        si->w == 1920 && si->h == 1080 && di->w == 2560 && di->h == 1440) {
        vkimg_t *target = NULL;
        const view_t unorm = {.set_format = 1, .format = 0x25};
        dv = vk_tex_view(out, &unorm, 1, 0, VK_VIEW_STORAGE, &target);
        if (dv && target == di && vk_view_fmt == VK_FORMAT_R8G8B8A8_UNORM)
            movie_pipe = oot_movie_pipeline();
    }
    if (movie) {
        vk_oot_opening();
        static int last;
        const int path = movie_pipe ? 1 : 2;
        if (last != path) {
            VKLOG("OoT R14 movie: 1920x1080 -> 2560x1440, %s (VkFormat %d -> %d)",
                  movie_pipe ? "linear filter to RGBA8 UNORM" : "GSR1 with display code preservation",
                  (int)si->fmt, (int)di->fmt);
            last = path;
        }
    }
#endif
    const int direct = gsr_direct_target(di);
    if (direct) {
        if (si == di || !gsr_direct_ready()) return 0;
        vkimg_t *attachment = NULL;
        dv = vk_tex_view(out, NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &attachment);
        if (!dv || attachment != di) {
            VKRED_ONCE(293, "Bananza Turnip GSR1: HDR attachment unavailable, using bilinear blit");
            return 0;
        }
    } else if (!movie_pipe) {
        if (!gsr_tmp(di->w, di->h)) return 0;
        dv = g_gsr.tview;
    }
    vk_tex_own(di);
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, si); vk_tex_prepare(cb, di); vk_tex_content_changed(di); di->gpu_w = 1;
    if (!movie_pipe && g_gsr.tnew) { g_gsr.tnew = 0;
        VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_gsr.timg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &ib); }
    vk_img_barrier_all(cb);
    gsr_pc pc = {{1.0f / (float)in->d.width, 1.0f / (float)in->d.height, (float)in->d.width, (float)in->d.height}, {(float)pw[0], (float)pw[1], (float)(pw[2] - pw[0] + 1), (float)(pw[3] - pw[1] + 1)},
                 {(int32_t)pw[4], (int32_t)pw[5], (int32_t)(pw[6] - pw[4] + 1), (int32_t)(pw[7] - pw[5] + 1)}, {0}};
    static float thr = -1, shp = -1, bri = 1, sat = 1, con = 1, srgb = -1;   // r31: DM_GSR_THRESHOLD (0-255, default 8: lower treats more of the picture as edges) and DM_GSR_SHARPNESS (default 2.0: higher, harder edges)
    static long gen = -1;   // r54: read again after an environment change (live through ctl.txt "env" lines); DM_GSR_BRIGHTNESS (default 1.0, lower = darker middle tones), DM_GSR_SATURATION (default 1.0, lower = paler), DM_GSR_CONTRAST (default 1.0, lower = flatter)
    // 11-16: DM_GSR_SRGB_OUT=1 brings back r51's sRGB-to-linear step on the output (tune2.y; default 0: the value as read, as DM_VK_NDSR=3's copy, which NPARK saw as right)
    if (gen != dm_env_gen) { gen = dm_env_gen; const char *e = getenv("DM_GSR_THRESHOLD"), *f = getenv("DM_GSR_SHARPNESS"), *b = getenv("DM_GSR_BRIGHTNESS"), *c = getenv("DM_GSR_SATURATION"), *k = getenv("DM_GSR_CONTRAST"), *g = getenv("DM_GSR_SRGB_OUT");
        float t = e && atof(e) >= 0 ? (float)atof(e) : 8.0f, h = f && atof(f) > 0 ? (float)atof(f) : 2.0f, br = b && atof(b) > 0 ? (float)atof(b) : 1.0f, sa = c && atof(c) >= 0 ? (float)atof(c) : 1.0f, co = k && atof(k) > 0 ? (float)atof(k) : 1.0f, sr = g && atoi(g) ? 1.0f : 0.0f;
        if (t != thr || h != shp || br != bri || sa != sat || co != con || sr != srgb) VKLOG("GSR1 edge threshold %.1f / 255, edge sharpness %.2f, brightness %.2f, saturation %.2f, contrast %.2f, sRGB-to-linear output %s (DM_GSR_SRGB_OUT=1 turns it on)", t, h, br, sa, co, sr > 0.5f ? "on" : "off");
        thr = t; shp = h; bri = br; sat = sa; con = co; srgb = sr; }
    pc.tune[0] = thr / 255.0f; pc.tune[1] = shp; pc.tune[2] = 1.0f / bri; pc.tune[3] = sat; pc.tune2[0] = con; pc.tune2[1] = srgb;
#if defined(DM_SNAPRYU)
    // Devices without a writable UNORM twin still encode on the sRGB
    // transfer. Undo that transfer function once in the GSR fallback.
    if (movie) pc.tune2[1] = di->fmt == VK_FORMAT_R8G8B8A8_SRGB ? 1.0f : 0.0f;
    pc.tune2[2] = (nvnh_opt(NVNH_OPT_OOT_UPSCALE_STANDIN) && sf && sf->vk == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                   df && df->vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32) ? 1.0f : 0.0f;
#endif
    if (direct) {
        gsr_direct_draw(cb, sv, dv, &pc);
        vk_img_barrier_all(cb);
        return 1;
    }
    VkDescriptorSet set = vk_alloc_set(g_gsr.dsl);
    VkDescriptorImageInfo ii[2] = {{g_gsr.samp, sv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, dv, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[0], NULL, NULL},
                                  {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], NULL, NULL}};
    vkUpdateDescriptorSets(V.dev, 2, wr, 0, NULL);
    uint32_t gx = ((uint32_t)pc.dst[2] + 7) / 8, gy = ((uint32_t)pc.dst[3] + 7) / 8;
    void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws);
    vk_pass_ts(0, 0, 0, 0, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, movie_pipe ? movie_pipe : g_gsr.pipe);   // (dispatch binds its own pipeline and set every time)
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_gsr.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_gsr.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, gx, gy, 1);
    vk_img_barrier_all(cb);
    if (movie_pipe) {
        vk_pass_ts(1, gx, gy, 0xC0FFEEu, 0x65520002u);
        return 1;
    }
    VkImageBlit r = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{pc.dst[0], pc.dst[1], 0}, {pc.dst[0] + pc.dst[2], pc.dst[1] + pc.dst[3], 1}},
                     {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{pc.dst[0], pc.dst[1], 0}, {pc.dst[0] + pc.dst[2], pc.dst[1] + pc.dst[3], 1}}};
    vkCmdBlitImage(cb, g_gsr.timg, VK_IMAGE_LAYOUT_GENERAL, di->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST);   // same size: a format conversion
    vk_pass_ts(1, gx, gy, 0xC0FFEEu, 0x65520001u);   // the pass report shows it (pass and copy) as dispatch ..65520001
    vk_img_barrier_all(cb);
    return 1;
}
enum { NDSR_LOG_SLOTS = 64 };
static int ndsr_key_slot(uint64_t key) {
    static uint64_t keys[NDSR_LOG_SLOTS];
    static int n;
    for (int i = 0; i < n; i++) if (keys[i] == key) return i;
    if (n < NDSR_LOG_SLOTS) { keys[n] = key; return n++; }
    return NDSR_LOG_SLOTS - 1;
}
static int quicksr_ndsr_run(const tex_t *in, const tex_t *out, const uint32_t rect[8], int square_out) {
    if (!nvn_eden_quicksr_ndsr(NULL, 0)) return 0;
    int vk_cmd_parts_left(void);
    int vk_cmd_split_wait(int sharp);
    if (vk_cmd_parts_left() <= 1) return 0;

    vk_end_pass();
    vkimg_t *si = NULL, *di = vk_tex(out);
    VkImageView sv = vk_tex_view(in, NULL, 1, 0, 0, &si);
    VkFormatProperties dp = {0};
    if (di) vkGetPhysicalDeviceFormatProperties(V.pd, di->fmt, &dp);
    const vkfmt_t *sf = in ? vk_fmt(in->d.format) : NULL, *df = out ? vk_fmt(out->d.format) : NULL;
    if (!sv || !si || !di || si == di || si->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        di->aspect != VK_IMAGE_ASPECT_COLOR_BIT || (sf && sf->is_int) || (df && df->is_int) ||
        !(di->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || di->samples > 1) {
        return 0;
    }

    VkImageView dv = VK_NULL_HANDLE;
    if (V.has_dynrender && (di->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        vkimg_t *att = NULL;
        VkImageView av = vk_tex_view(out, NULL, 0xff, 0, VK_VIEW_ATTACHMENT, &att);
        if (av && att == di) dv = av;
    }

    vk_tex_own(di);
    VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, si);
    vk_tex_prepare(cb, di);
    vk_img_barrier_all(cb);

    nvn_eden_dlss_params p;
    memset(&p, 0, sizeof p);
    p.cmdbuf = cb;
    p.color_image = si->img;
    p.color_view = sv;
    p.color_w = si->w;
    p.color_h = si->h;
    p.out_image = di->img;
    p.out_view = dv;
    p.out_vk_format = (int32_t)di->fmt;
    p.out_w = di->w;
    p.out_h = di->h;
    p.mv_base[0] = (int32_t)si->fmt;
    memcpy(p.rect, rect, sizeof p.rect);
    p.reset = square_out ? 2u : 0u;

    const int packed = nvn_eden_quicksr_ndsr(&p, 1);
    if (!packed) {
        return 0;
    }
    if (!vk_cmd_split_wait(packed == 2)) {
        return 0;
    }
    cb = vk_cmd();
    p.cmdbuf = cb;
    if (!nvn_eden_quicksr_ndsr(&p, 2)) {
        return 0;
    }
#if defined(DM_SNAPRYU)
    if (packed == 2) {
        void vk_oot_stream_begin(void);
        vk_oot_stream_begin();
    }
#endif
    vk_tex_gpu_mark(out);
    vk_tex_content_changed(di);
    di->gpu_w = 1;
    g_cmd_gen++;
    S.bound_pipe = VK_NULL_HANDLE;
    vk_img_barrier_all(cb);

    static int qlog = 0;
    if (qlog < 4) {
        qlog++;
        VKLOG("QuickSR NPU replaced NDSR/DLSS pass: %ux%u (fmt %d) -> %ux%u (fmt %d, %s)",
              rect[2] - rect[0] + 1, rect[3] - rect[1] + 1, (int)si->fmt,
              rect[6] - rect[4] + 1, rect[7] - rect[5] + 1, (int)di->fmt,
              dv ? "direct HDR/SDR attachment" : "offscreen+blit");
    }
    return 1;
}

static int ndsr_blit(const vkshader_t *cs) {
    static int mode = -1, sw_hmma = -1;
    if (mode < 0) { const char *e = getenv("DM_VK_NDSR"); mode = e ? atoi(e) : 0; }
    if (sw_hmma < 0) { const char *e = getenv("SNAPRYU_HMMA_SOFTWARE"); sw_hmma = e && *e == '1'; }
    if (mode == 1 || sw_hmma) return 0;
    int named = 0; for (size_t i = 0; i < sizeof k_ndsr / sizeof *k_ndsr && !named; i++) named = k_ndsr[i] == cs->key;
    uint32_t hmma = 0;
    if (!named && cs->eden && dm_sdk_ounce() && !nvn_eden_has_coopmat()) {
        hmma = nvn_eden_shader_hmma_count(cs->eden);
    }
    if (!named && hmma < 16) return 0;
#if defined(DM_SNAPRYU)
    extern _Thread_local void (*vk_oot_stage_flush)(VkCommandBuffer);
    if (vk_oot_stage_flush) vk_oot_stage_flush(vk_cmd_peek());
#endif
    // NVN2 diagnostic: DM_VK_PASSDUMP_AT_NDSR=N starts the pass dump (DM_VK_PASSDUMP=N: after N - 1 presents) at the first NDSR dispatch
    { static int at = -1; if (at < 0) { const char *e = getenv("DM_VK_PASSDUMP_AT_NDSR"); at = e ? atoi(e) : 0; }
      if (at > 0) { char n[16]; snprintf(n, sizeof n, "%d", at); setenv("DM_VK_PASSDUMP", n, 1); VKLOG("NDSR %016llx: first dispatch, the pass dump starts (DM_VK_PASSDUMP=%d)", (unsigned long long)cs->key, at); at = 0; } }
    const tex_t *in = NULL, *out = NULL; const view_t *v; uint64_t hin = 0, hout = 0;
    tex_t tin, tout;   // r28: vk_tex_by_id returns its thread's one copy, which the next lookup overwrites
    uint32_t rect[8] = {0};
    int have_rect = 0;
    for (int i = 0; i < cs->nbind; i++) { const dmsv_bind *b = &cs->b[i]; const tex_t *t = NULL; uint64_t h = 0;
        if (!in && (b->kind == RK_TEX || b->kind == RK_TEX_UBO || b->kind == RK_TEX_C2A)) {
            h = b->kind == RK_TEX ? (b->reg >= 0 && b->reg < 256 ? S.tex[5][b->reg] : 0) : b->kind == RK_TEX_UBO ? ubo_handle(5, b->reg, b->off) : (b->off >= 0 ? c2_handle(5, b->off) : 0);
            if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t) { tin = *t; in = &tin; hin = h; } }
        else if (!out && (b->kind == RK_IMG || b->kind == RK_IMG_UBO)) {
            h = b->kind == RK_IMG ? (b->reg >= 0 && b->reg < 32 ? S.img[5][b->reg] : 0) : ubo_handle(5, b->reg, b->off);
            if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t) { tout = *t; out = &tout; hout = h; } } }
    // NVN2 (Switch 2) in Eden mode: inspect c0 layout counts and bound handles directly without building HMMA pipelines.
    if (!in && !out && cs->eden && dm_sdk_ounce()) {
        uint32_t L[8]; const uint32_t *pr = (const uint32_t *)(const void *)S.push[1];
        if (nvn_eden_shader_nvn2_c0(cs->eden, L)) {
            const int has_pr8 = L[0] >= 32 && pr[2] > pr[0] && pr[3] > pr[1] && pr[6] > pr[4] && pr[7] > pr[5] &&
                                (pr[2] - pr[0]) >= 31 && (pr[3] - pr[1]) >= 31 &&
                                (pr[6] - pr[4]) >= (pr[2] - pr[0]) && (pr[7] - pr[5]) >= (pr[3] - pr[1]);
            const int has_pr4 = !has_pr8 && L[0] >= 16 && pr[2] > pr[0] && pr[3] > pr[1] &&
                                (pr[2] - pr[0]) >= 31 && (pr[3] - pr[1]) >= 31;
            if (has_pr8 || has_pr4) {
                for (uint32_t r = 0; r < L[3] && r < 32 && !in; r++) {
                    const tex_t *t = NULL; uint64_t h = c2_handle(5, (int)(0x20 + 8 * r));
                    if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t &&
                        pr[2] < t->d.width && pr[3] < t->d.height) { tin = *t; in = &tin; hin = h; }
                }
            }
            if (has_pr8 && in) {
                for (uint32_t r = 0; r < L[6] && r < 8 && !out; r++) {
                    const tex_t *t = NULL; uint64_t h = c2_handle(5, (int)(0x120 + 8 * r));
                    if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t &&
                        t->mem != in->mem && pr[6] < t->d.width && pr[7] < t->d.height) {
                        tout = *t; out = &tout; hout = h; memcpy(rect, pr, sizeof rect); have_rect = 1;
                    }
                }
            }
            if (!out && (has_pr8 || has_pr4) && in) {
                const uint32_t req_w = pr[2] - pr[0] + 1, req_h = pr[3] - pr[1] + 1;
                for (uint32_t r = 0; r < L[6] && r < 8 && !out; r++) {
                    const tex_t *t = NULL; uint64_t h = c2_handle(5, (int)(0x120 + 8 * r));
                    if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t &&
                        t->mem != in->mem && t->d.width >= req_w && t->d.height >= req_h) {
                        tout = *t; out = &tout; hout = h;
                        rect[0] = pr[0]; rect[1] = pr[1]; rect[2] = pr[2]; rect[3] = pr[3];
                        rect[4] = 0; rect[5] = 0; rect[6] = out->d.width - 1; rect[7] = out->d.height - 1;
                        have_rect = 1;
                    }
                }
            }
            if (!out) {
                for (uint32_t ri = 0; ri < L[6] && ri < 8 && !out; ri++) {
                    const tex_t *ti = NULL; uint64_t ho = c2_handle(5, (int)(0x120 + 8 * ri));
                    if (!(ho & 0xfffff) || !vk_tex_by_id((int)(ho & 0xfffff), &v, &ti) || !ti ||
                        ti->d.width < 320 || ti->d.height < 180) continue;
                    const tex_t cand_out = *ti;
                    for (uint32_t rt = 0; rt < L[3] && rt < 32 && !out; rt++) {
                        const tex_t *tt = NULL; uint64_t hi_h = c2_handle(5, (int)(0x20 + 8 * rt));
                        if (!(hi_h & 0xfffff) || !vk_tex_by_id((int)(hi_h & 0xfffff), &v, &tt) || !tt ||
                            tt->mem == cand_out.mem || tt->d.width < 160 || tt->d.height < 90 ||
                            tt->d.width > cand_out.d.width || tt->d.height > cand_out.d.height) continue;
                        if ((double)cand_out.d.width * tt->d.height > 1.05 * (double)cand_out.d.height * tt->d.width ||
                            (double)cand_out.d.height * tt->d.width > 1.05 * (double)cand_out.d.width * tt->d.height) continue;
                        tin = *tt; in = &tin; hin = hi_h;
                        tout = cand_out; out = &tout; hout = ho;
                        rect[0] = 0; rect[1] = 0; rect[2] = in->d.width - 1; rect[3] = in->d.height - 1;
                        rect[4] = 0; rect[5] = 0; rect[6] = out->d.width - 1; rect[7] = out->d.height - 1;
                        have_rect = 1;
                    }
                }
            }
            static unsigned char sl[NDSR_LOG_SLOTS]; const int kj = ndsr_key_slot(cs->key);
            if (sl[kj] < 3) { sl[kj]++; extern uint64_t g_tex_frame;
                for (int im = 0; im < 2; im++) for (uint32_t r = 0; r < (im ? L[6] : L[3]) && r < (im ? 8u : 32u); r++) {
                    const tex_t *t = NULL; const uint64_t h = c2_handle(5, (int)((im ? 0x120 : 0x20) + 8 * r));
                    if (!(h & 0xfffff) || !vk_tex_by_id((int)(h & 0xfffff), &v, &t) || !t) continue;
                    const tex_t tc = *t; const vkimg_t *hi = vk_tex_peek(&tc);
                    VKLOG("NDSR %016llx (hmma=%u) dispatch %u (present %llu): %s slot %u handle %#llx %ux%u levels %u fmt %#x pool %p%+lld; host image %s, gpu_w %d, rendered at present %lld%s",
                          (unsigned long long)cs->key, hmma, (unsigned)sl[kj], (unsigned long long)g_tex_frame, im ? "image" : "texture", r, (unsigned long long)h, tc.d.width, tc.d.height,
                          (unsigned)tc.d.levels, (unsigned)tc.d.format, (const void *)tc.pool, (long long)tc.off, hi ? "yes" : "none", hi ? hi->gpu_w : 0, hi ? (long long)hi->wpres - 1 : -1LL,
                          !im && in && h == hin ? " <- picked as input" : im && out && h == hout ? " <- picked as output" : "");
                }
            }
        }
    }
    if (!have_rect) {
        memcpy(rect, S.push[1], sizeof rect);
    }
    const int ok = in && out && in->mem != out->mem &&
                   rect[2] >= rect[0] && rect[3] >= rect[1] && rect[6] >= rect[4] && rect[7] >= rect[5] &&
                   rect[2] < in->d.width && rect[3] < in->d.height && rect[6] < out->d.width && rect[7] < out->d.height &&
                   rect[6] - rect[4] >= rect[2] - rect[0] && rect[7] - rect[5] >= rect[3] - rect[1];
    const uint32_t src_w = ok ? rect[2] - rect[0] + 1 : 0, src_h = ok ? rect[3] - rect[1] + 1 : 0;
    const uint32_t dst_w = ok ? rect[6] - rect[4] + 1 : 0, dst_h = ok ? rect[7] - rect[5] + 1 : 0;
    const int upscaling = ok && (dst_w > src_w || dst_h > src_h);
    int movie = 0;
#if defined(DM_SNAPRYU)
    movie = mode == 0 && upscaling && oot_movie_pass(cs->key, in, out, rect);
#endif
    static unsigned char logged[NDSR_LOG_SLOTS]; const int ki = ndsr_key_slot(cs->key);
    if (logged[ki] < 2 || (!ok && logged[ki] < 4)) { logged[ki]++;
        VKLOG("NDSR %016llx (hmma=%u): %s; input %#llx %ux%u format %#x rect %u,%u-%u,%u, output %#llx %ux%u format %#x rect %u,%u-%u,%u; dispatch %ux%ux%u", (unsigned long long)cs->key, hmma,
              ok ? (mode == 3 ? "bilinear blit instead of the network" : movie ? "OoT movie upscale" : (upscaling || mode == 4 ? "GSR1 instead of the network" : "1:1 copy instead of the network"))
                 : (!nvn_eden_has_coopmat() ? "no usable upscale pair on non-coopmat GPU, HMMA network skipped" : "rectangles not usable, the network runs"),
              (unsigned long long)hin, in ? in->d.width : 0, in ? in->d.height : 0, in ? (unsigned)in->d.format : 0, rect[0], rect[1], rect[2], rect[3],
              (unsigned long long)hout, out ? out->d.width : 0, out ? out->d.height : 0, out ? (unsigned)out->d.format : 0, rect[4], rect[5], rect[6], rect[7], g_dispatch[0], g_dispatch[1], g_dispatch[2]); }
    if (!ok) return !nvn_eden_has_coopmat() ? 1 : 0;
    g_pd_ndsr_w = in->d.width; g_pd_ndsr_h = in->d.height; if (g_pd_stream) g_pd_ndsr_out = vk_tex(out);
    { static uint64_t lk; static int nk; extern uint64_t g_tex_frame;
      if (cs->key != lk && nk < 64) { nk++; VKLOG("NDSR key %016llx -> %016llx at present %llu (input %ux%u, output %ux%u)", (unsigned long long)lk, (unsigned long long)cs->key,
                                                 (unsigned long long)g_tex_frame, in->d.width, in->d.height, out->d.width, out->d.height); }
      lk = cs->key; }
    const int pd_take = g_pd_state == 1 && g_pd_stream && !(g_pd_every > 1 && g_pd_tick % g_pd_every) && g_pd_ndsr_tick != g_pd_tick;
    if (pd_take) { g_pd_ndsr_tick = g_pd_tick; pd_capture_img(vk_tex(in), 1); }
    if (mode == 2) { p_clear_tex k; memset(&k, 0, sizeof k); k.tex = out; k.c.f[1] = 1; k.c.f[3] = 1; k.r = (NVNcopyRegion){0, 0, 0, (int)out->d.width, (int)out->d.height, 1}; k.mask = 0xf; clear_tex(&k); return 1; }
    if (mode != 3 && (upscaling || mode == 4)) {
        int oot_sq = 0;
#if defined(DM_SNAPRYU)
        {
            const vkfmt_t *sf = in ? vk_fmt(in->d.format) : NULL, *df = out ? vk_fmt(out->d.format) : NULL;
            oot_sq = (nvnh_opt(NVNH_OPT_OOT_UPSCALE_STANDIN) && sf && sf->vk == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                      df && df->vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32) ? 1 : 0;
        }
#endif
        if (!movie && quicksr_ndsr_run(in, out, rect, oot_sq)) { if (pd_take) pd_capture_img(vk_tex(out), 2); return 1; }
        if (gsr_run(in, out, rect, movie)) { if (pd_take) pd_capture_img(vk_tex(out), 2); return 1; }
    }
    p_copy_t2t c; memset(&c, 0, sizeof c); c.src = in; c.dst = out; c.flags = 1;
    c.sr = (NVNcopyRegion){(int)rect[0], (int)rect[1], 0, (int)src_w, (int)src_h, 1};
    c.dr = (NVNcopyRegion){(int)rect[4], (int)rect[5], 0, (int)dst_w, (int)dst_h, 1};
    copy_t2t(&c); if (pd_take) pd_capture_img(vk_tex(out), 2); return 1;
}
static int fsr4_dlss_run(const p_dlss *record, const tex_t *in, const tex_t *out, const uint32_t rect[8], int force_enable) {
    vk_end_pass();
    vkimg_t *si = NULL, *di = vk_tex(out), *mi = NULL;
    VkImageView sv = vk_tex_view(in, NULL, 1, 0, 0, &si);
    VkFormatProperties dp = {0};
    if (di) vkGetPhysicalDeviceFormatProperties(V.pd, di->fmt, &dp);
    const vkfmt_t *sf = in ? vk_fmt(in->d.format) : NULL, *df = out ? vk_fmt(out->d.format) : NULL;
    if (!sv || !si || !di || si->aspect != VK_IMAGE_ASPECT_COLOR_BIT || di->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        (sf && sf->is_int) || (df && df->is_int) || !(di->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || di->samples > 1) {
        return 0;
    }
    VkImageView mv = VK_NULL_HANDLE;
    const tex_t *mvt = record->tex[DLSS_MOTION];
    if (mvt && mvt->magic == MAGIC('T', 'E', 'X', 0)) {
        mv = vk_tex_view(mvt, NULL, 1, 0, 0, &mi);
        if (!mi || mi->aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
            mv = VK_NULL_HANDLE;
            mi = NULL;
        }
    }
    vk_tex_own(di);
    VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, si);
    vk_tex_prepare(cb, di);
    if (mi) vk_tex_prepare(cb, mi);
    vk_img_barrier_all(cb);

    nvn_eden_dlss_params p;
    memset(&p, 0, sizeof p);
    p.cmdbuf = cb;
    p.color_image = si->img;
    p.color_view = sv;
    p.color_w = si->w;
    p.color_h = si->h;
    p.out_image = di->img;
    p.out_view = VK_NULL_HANDLE;
    p.out_vk_format = (int32_t)di->fmt;
    p.out_w = di->w;
    p.out_h = di->h;
    p.mv_view = mv;
    p.mv_w = mi ? mi->w : 0;
    p.mv_h = mi ? mi->h : 0;
    p.mv_base[0] = record->base[DLSS_MOTION][0] > 0 ? record->base[DLSS_MOTION][0] : 0;
    p.mv_base[1] = record->base[DLSS_MOTION][1] > 0 ? record->base[DLSS_MOTION][1] : 0;
    memcpy(p.rect, rect, sizeof p.rect);
    p.mv_scale[0] = record->mv[0];
    p.mv_scale[1] = record->mv[1];
    p.jitter[0] = record->jitter[0];
    p.jitter[1] = record->jitter[1];
    p.pre_exposure = record->pre_exposure;
    p.reset = record->reset;
    p.force_enable = force_enable;

    if (!nvn_eden_fsr4_dlss(&p)) {
        return 0;
    }
    vk_tex_gpu_mark(out);
    vk_tex_content_changed(di);
    di->gpu_w = 1;
    vk_img_barrier_all(cb);
    return 1;
}
static void replay_dlss(const p_dlss *record) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("DM_VK_DLSS");
        mode = e && *e ? atoi(e) : 1;
        VKLOG("OP_DLSS policy: %s (DM_VK_DLSS=%s)",
              mode == 0 ? "off" : mode == 2 ? "FSR4 Hexagon NPU (forced) + GSR1 fallback" : mode == 3 ? "bilinear blit" : "FSR4 Hexagon NPU (when selected) / Snapdragon GSR1 + copy fallback",
              e && *e ? e : "1 (default)");
    }
    if (mode == 0 || !record) return;
    const tex_t *in = record->tex[DLSS_COLOR], *out = record->tex[DLSS_OUTPUT];
    if (!in || !out || in->magic != MAGIC('T', 'E', 'X', 0) || out->magic != MAGIC('T', 'E', 'X', 0)) {
        VKRED_ONCE(92, "OP_DLSS missing valid input or output texture");
        return;
    }
    int32_t sx = record->base[DLSS_COLOR][0] > 0 ? record->base[DLSS_COLOR][0] : 0;
    int32_t sy = record->base[DLSS_COLOR][1] > 0 ? record->base[DLSS_COLOR][1] : 0;
    int32_t dx = record->base[DLSS_OUTPUT][0] > 0 ? record->base[DLSS_OUTPUT][0] : 0;
    int32_t dy = record->base[DLSS_OUTPUT][1] > 0 ? record->base[DLSS_OUTPUT][1] : 0;
    int32_t iw = record->iw > 0 ? record->iw : (int32_t)in->d.width - sx;
    int32_t ih = record->ih > 0 ? record->ih : (int32_t)in->d.height - sy;
    int32_t ow = record->ow > 0 ? record->ow : (int32_t)out->d.width - dx;
    int32_t oh = record->oh > 0 ? record->oh : (int32_t)out->d.height - dy;
    if (sx >= (int32_t)in->d.width || sy >= (int32_t)in->d.height ||
        dx >= (int32_t)out->d.width || dy >= (int32_t)out->d.height) return;
    if (sx + iw > (int32_t)in->d.width) iw = (int32_t)in->d.width - sx;
    if (sy + ih > (int32_t)in->d.height) ih = (int32_t)in->d.height - sy;
    if (dx + ow > (int32_t)out->d.width) ow = (int32_t)out->d.width - dx;
    if (dy + oh > (int32_t)out->d.height) oh = (int32_t)out->d.height - dy;
    if (iw <= 0 || ih <= 0 || ow <= 0 || oh <= 0) return;
    vk_end_pass_land();
    if (in->mem == out->mem && sx == dx && sy == dy && iw == ow && ih == oh) return;
    const uint32_t rect[8] = {
        (uint32_t)sx, (uint32_t)sy, (uint32_t)(sx + iw - 1), (uint32_t)(sy + ih - 1),
        (uint32_t)dx, (uint32_t)dy, (uint32_t)(dx + ow - 1), (uint32_t)(dy + oh - 1)
    };
    const int upscaling = ow > iw || oh > ih;
    int used_quicksr = 0, used_fsr4 = 0, used_gsr = 0;
    if ((mode == 1 || mode == 2) && upscaling && in->mem != out->mem &&
        quicksr_ndsr_run(in, out, rect, 0)) {
        used_quicksr = 1;
    } else if ((mode == 1 || mode == 2) && upscaling && in->mem != out->mem &&
        fsr4_dlss_run(record, in, out, rect, mode == 2 ? 1 : 0)) {
        used_fsr4 = 1;
    } else if (mode != 3 && (upscaling || mode == 4) && in->mem != out->mem && gsr_run(in, out, rect, 0)) {
        used_gsr = 1;
    } else {
        p_copy_t2t c; memset(&c, 0, sizeof c);
        c.src = in; c.dst = out; c.flags = 1;
        c.sr = (NVNcopyRegion){sx, sy, 0, iw, ih, 1};
        c.dr = (NVNcopyRegion){dx, dy, 0, ow, oh, 1};
        copy_t2t(&c);
    }
    static uint64_t calls;
    const uint64_t n = ++calls;
    if (n <= 4 || (dm_perf_log_on() && n % 600 == 0)) {
        VKLOG("OP_DLSS #%llu: %dx%d -> %dx%d via %s (present %llu)",
              (unsigned long long)n, iw, ih, ow, oh,
              used_quicksr ? "QuickSR-Hexagon-NPU" : used_fsr4 ? "FSR4-Hexagon-NPU" : used_gsr ? "GSR1" : (ow == iw && oh == ih ? "copy" : "bilinear-blit"),
              (unsigned long long)g_tex_frame);
    }
}
void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws);
static uint64_t g_disp_seq = ~0ull, g_disp_cbar; static VkCommandBuffer g_disp_cb;   // r89: g_bar_seq after the last dispatch's barrier, in command buffer g_disp_cb
extern _Thread_local uint64_t g_bar_seq; int vk_bar_mode(void); VkAccessFlags vk_dev_access(void);
static int cbar_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_CBAR");
        v = dm_env_bool("DM_VK_CBAR", 1);
        VKLOG("cbar1: a guest barrier between two dispatches %s (DM_VK_CBAR=%s)",
              v ? "is left to r89's barriers after and before them" : "is a full barrier (as before)",
              e && *e ? e : "1 (default)");
    }
    return v;
}
int vk_cbar_next_dispatch(const uint8_t *q) {
    int dm_nvn_jump_ok(const void *target);
    for (int i = 0; q && i < 4096; i++) {
        op_hdr h; memcpy(&h, q, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) return 0;
        switch (h.op) {
        case OP_JUMP: { const uint8_t *t; memcpy(&t, q + 8, 8); if (!dm_nvn_jump_ok(t)) return 0; q = t; continue; }
        case OP_DISPATCH: return 1;
        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF: case OP_BIND_VBUF1: case OP_BIND_UBO: case OP_BIND_UBO_SMALL:
        case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_TEX1: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: case OP_PUSH_CONST:
        case OP_SIGNAL_EVENT:
            break;
        default: return 0;
        }
        q += h.size;
    }
    return 0;
}
// r140 (diagnostic): DM_VK_TRACE_CS=<hex key>[,...] (live; a key matches by its full value or its low 32 bits): each such dispatch logs its group counts, the compute
// push constant block (c24, words 0-15; NVN 2 root table 0: Hyrule Warriors: Age of Imprisonment's upscaler takes its input and output rectangles there, which change
// with the dynamic resolution), its first constant buffer and the graphics viewport at the time. The first 24 of each key, then every 120th
__declspec(dllimport) int IsBadReadPtr(const void *p, unsigned long long n);   // r140 needs it (no windows.h here; latest declares it for r123): added with r141, build failed without it (-Werror=implicit-function-declaration)
static void r140_cs(const vkshader_t *cs, const p_dispatch *d) {
    static long gen = -1; static uint64_t k[8]; static int nk; static unsigned n[8];
    if (gen != dm_env_gen) { gen = dm_env_gen; nk = 0; const char *e = getenv("DM_VK_TRACE_CS");
        for (const char *q = e; q && *q && nk < 8;) { char *x; uint64_t v = strtoull(q, &x, 16); if (x == q) break; if (v) { k[nk] = v; n[nk++] = 0; } q = *x ? x + 1 : x; } }
    for (int i = 0; i < nk; i++) if (cs->key == k[i] || (k[i] >> 32 == 0 && (uint32_t)cs->key == (uint32_t)k[i])) {
        unsigned c = n[i]++; if (c >= 24 && c % 120) return;
        const uint32_t *p = (const uint32_t *)(const void *)S.push[1];
        VKLOG("r140: dispatch %016llx #%u %ux%ux%u%s; push c24: %d %d %d %d | %d %d %d %d | %#x %#x %#x %#x %#x %#x %#x %#x; c0 %#llx size %u; viewport %.0f %.0f %.0f %.0f",
              (unsigned long long)cs->key, c, (unsigned)d->x, (unsigned)d->y, (unsigned)d->z, d->ind ? " (indirect)" : "", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
              p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15], (unsigned long long)S.ubo[5][0].addr, (unsigned)S.ubo[5][0].size, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
        { const uint64_t a = S.ubo[5][0].addr; uint32_t sz = (uint32_t)S.ubo[5][0].size; if (a && sz >= 64 && !IsBadReadPtr((const void *)(uintptr_t)a, 64)) { const uint32_t *u = (const uint32_t *)(uintptr_t)a;
            VKLOG("r140:   its c0 words 0-15 now: %#x %#x %#x %#x | %#x %#x %#x %#x | %#x %#x %#x %#x | %#x %#x %#x %#x", u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]); } }
        return; }
}
static int g_dispatch_ind;
static uint64_t g_dispatch_indaddr;
#include "gfx_vk_eden.inc"   // SnapRYU lane B
static void ootcs_slots(const vkshader_t *cs, const p_dispatch *d) {
    static long gen = -1; static int on; if (gen != dm_env_gen) { gen = dm_env_gen; const char *e = getenv("DM_VK_TRACE_CSIMG"); on = e && *e ? atoi(e) : 0; }
    if (!on || !cs->eden || !dm_sdk_ounce()) return;
    enum { NK = 256 }; static uint64_t key[NK]; static unsigned char n[NK]; static int nk; int k = 0;
    while (k < nk && key[k] != cs->key) k++;
    if (k == nk) { if (nk == NK) return; key[nk++] = cs->key; n[k] = 0; }
    if (n[k] >= 3) return;
    uint32_t L[8]; if (!nvn_eden_shader_nvn2_c0(cs->eden, L)) return;
    const view_t *v; int wide = on >= 2;
    for (uint32_t r = 0; r < L[6] && r < 8 && !wide; r++) { const tex_t *t = NULL; const uint64_t h = c2_handle(5, (int)(0x120 + 8 * r));
        if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t && t->d.width >= 1280) wide = 1; }
    if (!wide) return;
    n[k]++; extern uint64_t g_tex_frame;
    VKLOG("ootcs: dispatch %016llx #%u %ux%ux%u%s at present %llu after pass %d: %u textures, %u separate textures, %u images, push %u B", (unsigned long long)cs->key, (unsigned)n[k],
          (unsigned)d->x, (unsigned)d->y, (unsigned)d->z, d->ind ? " (indirect)" : "", (unsigned long long)g_tex_frame, g_sub_pass - 1, L[3], L[4], L[6], L[0]);
    for (int im = 0; im < 2; im++) for (uint32_t r = 0; r < (im ? L[6] : L[3]) && r < (im ? 8u : 32u); r++) {
        const tex_t *t = NULL; const uint64_t h = c2_handle(5, (int)((im ? 0x120 : 0x20) + 8 * r));
        if (!(h & 0xfffff) || !vk_tex_by_id((int)(h & 0xfffff), &v, &t) || !t) { VKLOG("ootcs:   %s slot %u handle %#llx: no texture", im ? "image" : "texture", r, (unsigned long long)h); continue; }
        const tex_t tc = *t; const vkimg_t *hi = vk_tex_peek(&tc);
        VKLOG("ootcs:   %s slot %u handle %#llx: %ux%u levels %u nvn format %#x pool %p%+lld -> host image %p (%ux%u vk fmt %d), gpu_w %d, rendered at present %lld",
              im ? "image" : "texture", r, (unsigned long long)h, tc.d.width, tc.d.height, (unsigned)tc.d.levels, (unsigned)tc.d.format, (const void *)tc.pool, (long long)tc.off,
              (const void *)hi, hi ? hi->w : 0, hi ? hi->h : 0, hi ? (int)hi->fmt : 0, hi ? hi->gpu_w : 0, hi ? (long long)hi->wpres - 1 : -1LL); }
}
static void ootcs_dropped(const vkshader_t *cs, const char *why) {
    enum { NK = 64 }; static uint64_t key[NK]; static int nk; static uint64_t total; total++; int k = 0;
    while (k < nk && key[k] != cs->key) k++;
    const int fresh = k == nk; if (fresh && nk < NK) key[nk++] = cs->key;
    if (fresh || !(total & 4095)) VKLOG("[RED] dispatch %016llx dropped: %s (%llu dispatches dropped so far)", (unsigned long long)cs->key, why, (unsigned long long)total);
}
// dispcond (Longshot vk_replay.cpp: a dispatch runs only while render_enabled): a false render condition or SetRenderEnable(false) drops dispatches as it drops draws.
static _Atomic uint64_t g_dc_st[4];   // 0 dropped, 1 gated, 2 meter ungated, 3 all dispatches
static int dcond_on(void) {
    static int v = -1;
    if (v < 0) {
        v = dm_env_bool("DM_VK_DISPATCH_COND", 1);
        VKLOG("dispcond: dispatches %s (DM_VK_DISPATCH_COND)", v ? "follow the render condition as draws do" : "ignore the render condition, as before");
    }
    return v;
}
static void dcond_note(int what) {   // what: 0 run, 1 dropped, 2 gated, 3 run ungated under a GPU condition
    static uint64_t logged;
    g_dc_st[3]++;
    if (what) g_dc_st[what - 1]++;
    if (g_tex_frame >= logged + 600) {
        logged = g_tex_frame;
        if (dm_perf_log_on() || g_dc_st[0] || g_dc_st[2])
            VKLOG("dispcond: present %llu: %llu dispatches, %llu dropped by a false render condition, %llu gated on the GPU, %llu meter dispatches run ungated under a GPU condition",
                  (unsigned long long)g_tex_frame, (unsigned long long)g_dc_st[3], (unsigned long long)g_dc_st[0], (unsigned long long)g_dc_st[1], (unsigned long long)g_dc_st[2]);
    }
}
static int dcond_begin(VkCommandBuffer cb, uint64_t key) {
    if (!dcond_on() || !g_rcg_on) { dcond_note(0); return 0; }
#if defined(DM_SNAPRYU)
    if (nvn_meter_shader(key)) { dcond_note(3); return 0; }
#else
    (void)key;
#endif
    vk_occ3_begin(cb, g_rcg_off, g_rcg_inv);
    dcond_note(2);
    return 1;
}
static void dcond_end(VkCommandBuffer cb, int begun) { if (begun) vk_occ3_end(cb); }
static int dcond_drop(void) {
    if (!dcond_on() || !g_rc_skip) return 0;
    dcond_note(1);
    return 1;
}
static void dispatch_(const p_dispatch *d);
static void dispatch(const p_dispatch *d) {
    static char last[48]; static uint64_t key; static int left; static long gen = -1;
    if (gen != dm_env_gen) {
        gen = dm_env_gen; const char *e = getenv("DM_VK_TRACE_DISPATCH");
        if (e && *e && strcmp(e, last)) { snprintf(last, sizeof last, "%s", e); key = strtoull(e, NULL, 16); const char *h = strchr(e, '#'); left = h ? atoi(h + 1) : 1; }
    }
    const int tr = left > 0 && S.sh[5] && S.sh[5]->key == key;
    if (tr) { left--; g_tracing = 1; VKLOG("=== traced dispatch %016llx %dx%dx%d after pass %d (present %llu)", (unsigned long long)key, d->x, d->y, d->z, g_sub_pass - 1, (unsigned long long)g_tex_frame); }
    dispatch_(d);
    if (tr) g_tracing = 0;
}
static void dispatch_(const p_dispatch *d) {
    vkshader_t *cs = S.sh[5];
    if (!cs) { VKRED_ONCE(60, "dispatch with no compute shader in the bundle: skipped"); return; }
#if defined(DM_SNAPRYU)
    // Longshot's first-part threshold, before a known next dispatch. Never
    // break a render pass, conditional region or staged atomic sequence.
    // vk_cmd_split preserves the upload order and increments g_cmd_gen.
    if (g_oot_first_compute && g_vkst.dispatches - g_oot_dispatch_base >= 32 &&
        !g_ord_parts && !g_sub_pass && !g_cb_draws && !S.pass_open && !g_tf_on &&
        !g_rcg_cb && !vk_oot_stage_flush && nvnh_oot_gpu_active()) {
        int vk_cmd_parts_left(void);
        void vk_cmd_split(void);
        g_oot_first_compute = 0;
        if (vk_cmd_parts_left() > 1) {
            static int logged;
            if (g_x_landcut) vk_ubd_land(vk_cmd());
            vk_cmd_split();
            ++g_ord_parts;
            g_oot_compute_frame = g_tex_frame;
            g_oot_compute_fence = mtl_last_fence() + 1;
            if (!logged) {
                logged = 1;
                VKLOG("OoT R9: leading compute part sent after %llu dispatches",
                      (unsigned long long)(g_vkst.dispatches - g_oot_dispatch_base));
            }
        }
    }
    const unsigned meter_mode = nvn_meter_shader(cs->key) ? (unsigned)vk_exposure_mode() : 0;
#else
    const unsigned meter_mode = 0;
#endif
    g_vkst.dispatches++;
    g_dispatch[0] = (uint32_t)d->x; g_dispatch[1] = (uint32_t)d->y; g_dispatch[2] = (uint32_t)d->z;
    g_dispatch_ind = d->ind != 0; g_dispatch_indaddr = d->ind;
    r140_cs(cs, d);   // r140
    ootcs_slots(cs, d);   // ootcs
#if defined(DM_SNAPRYU)
    if (vk_oot_stage_flush && (!vk_eden_mode() || nvn_meter_shader(cs->key)))
        vk_oot_stage_flush(vk_cmd_peek());
#endif
    if (ndsr_blit(cs)) {
#if defined(DM_SNAPRYU)
        if (meter_mode & NVN_METER_FLASH_TRACE)
            vk_exposure_trace_skipped(cs->key, meter_mode, 0, NVN_METER_UNSUPPORTED_DISPATCH);
#endif
        return;
    }
    const int rd = g_rdiag > 0; if (rd) rd_start();   // replaydiag: 20 pass end, 21 prepare, 22 barrier before, 23 bind, 24 dispatch, 25 after
    vk_end_pass_land();
    if (rd) rd_mark(20);
    VkCommandBuffer cb = vk_cmd();
    if (g_ind_c0 < 0) { const char *e = getenv("DM_VK_IND_C0"); g_ind_c0 = !e || atoi(e) != 0; }
    // SnapRYU lane B: Eden's compute pipeline and set 0 (gfx_vk_eden.inc), prepared before the barrier as stage_set is
    int eden = vk_eden_mode(); eden_cs_t ec; VkPipelineLayout layout = VK_NULL_HANDLE; VkDescriptorSet set = VK_NULL_HANDLE; VkPipeline p = VK_NULL_HANDLE; uint32_t dofs[96];
    if (eden) {
        g_drv_fresh = d->ind && g_ind_c0; g_drv_lb = VK_NULL_HANDLE;
        int ok = eden_dispatch_prep(cs, &ec, meter_mode);
        g_drv_fresh = 0;
        if (!ok) {
#if defined(DM_SNAPRYU)
            if (meter_mode & NVN_METER_FLASH_TRACE)
                vk_exposure_trace_skipped(cs->key, meter_mode, 0, NVN_METER_PREP_FAILED);
#endif
#if defined(DM_SNAPRYU)
            oot_at.collecting = 0;
            oot_atomic_close(cb);
#endif
            ootcs_dropped(cs, "Eden pipeline or descriptors unavailable");
            return;
        }
        ck_mark(cb, 2, cs->key, 0, g_dispatch[0], g_dispatch[1]);   // gpuck
#if defined(DM_SNAPRYU)
        oot_atomic_prepare(cb, cs->key);
#endif
        eden_first_stores(cb, &ec.ep->pi, cs->key);   // bak86: before the barrier below, which orders them before the dispatch
    } else {
#if defined(DM_SNAPRYU)
        if (meter_mode & NVN_METER_FLASH_TRACE)
            vk_exposure_trace_skipped(cs->key, meter_mode, 0, NVN_METER_UNSUPPORTED_DISPATCH);
#endif
        zero_preflight_stage(5, cs);
        VkDescriptorSetLayout dsl[5] = {cs->dsl}; layout = vk_pipeline_layout(dsl, 1);
        g_drv_fresh = d->ind && g_ind_c0; g_drv_lb = VK_NULL_HANDLE; set = stage_set(5, cs, dofs); g_drv_fresh = 0;   // r75
        uint64_t ck[3] = {cs->key, g_num_um, g_num_im};
        p = nvn_hm_get(&g_cpipes, ck);
        if (!p) { uint64_t t80 = now_ns();   // r80
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, vk_shader_module(cs, ck[1], ck[2], 0, 0, 0, 0), "main", NULL}, layout, VK_NULL_HANDLE, -1};
            if (vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &p)) { LOG("[RED] [vk] compute pipeline failed: %016llx", (unsigned long long)cs->key); p = (VkPipeline)1; }
            nvn_hm_put(&g_cpipes, ck, p); r80_made(t80, NULL, (const struct vkshader *)cs);   // r80
        }
        if (p == (void *)1) return;
    }
    if (rd) rd_mark(21);
    // r89 (DM_VK_BAR bit 2): a dispatch right after the previous one (no full barrier recorded since its own, so no pass and no copy between) is ordered after it and after
    // transfers (uploads stage_set may have recorded) by a compute-only barrier; the previous dispatch's barrier already made its writes visible to everything.
    if ((vk_bar_mode() & 2) && g_disp_seq == g_bar_seq && g_disp_cb == cb) {
        VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | (d->ind ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0)};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | (d->ind ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0), 0, 1, &m, 0, NULL, 0, NULL);
        uint64_t n = ++g_disp_cbar; if (n <= 2 || !(n & (n - 1))) VKLOG("r89: dispatch %016llx right after a dispatch: compute-only barrier before it (%llu so far; DM_VK_BAR=1 full)", (unsigned long long)cs->key, (unsigned long long)n);
    } else vk_img_barrier_all(cb);
    if (rd) rd_mark(22);
    vk_pass_ts(0, 0, 0, 0, 0);   // DM_VK_PASS_TIMES: dispatches are timed as passes (fmt 0xC0FFEE, gfx_vk_core.c vk_pass_report)
    if (eden) {
#if defined(DM_SNAPRYU)
        if (cs->key == OOT_SKY_ANALYZE && nvnh_oot_gpu_active() && (!g_rcg_on || !dcond_on()))
            oot_sky_prepare(cb, &ec.cube, d);
#endif
        if (!eden_dispatch_bind(cb, &ec)) {
#if defined(DM_SNAPRYU)
            if (meter_mode & NVN_METER_FLASH_TRACE)
                vk_exposure_trace_skipped(cs->key, meter_mode, ec.meter.bindings, NVN_METER_BIND_FAILED);
#endif
            ootcs_dropped(cs, "descriptor bind failed");
            vk_pass_ts(1, (uint32_t)d->x, (uint32_t)d->y, 0xC0FFEEu, (uint32_t)cs->key);
#if defined(DM_SNAPRYU)
            oot_atomic_post(cb);
#endif
            return;
        }
    } else {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, (uint32_t)cs->ndyn, dofs);
    }
    if (rd) rd_mark(23);
    int meter_publish = 0;
    if (d->ind) {
        vk_pool_id_args(d->ind, 12, 1);
#if defined(DM_SNAPRYU)
        if (eden && (meter_mode & NVN_METER_FLASH_TRACE))
            vk_exposure_trace_skipped(cs->key, meter_mode, ec.meter.bindings, NVN_METER_UNSUPPORTED_DISPATCH);
#endif
        uint64_t ind_a = d->ind;
        if (!vk_pool_of(ind_a, 12) && dm_sdk_ounce()) {
            uint64_t av = 0, pa = nvn_vpool_phys(ind_a, &av);
            if (pa && av >= 12) ind_a = pa;
        }
        VkBuffer b; VkDeviceSize o;
        if (vk_buf_at(ind_a, 12, &b, &o)) {
            if (g_drv_lb) {   // r75: the GPU-written counts into the segment's c0 + 0x200 (and the NVN2 place)
                VkBufferCopy c[2] = {{o, g_drv_lo + 0x200, 12}, {o, g_drv_lo + DMSH_C0_DISPATCH_NVN2, 12}};
                vk_img_barrier_all(cb); vkCmdCopyBuffer(cb, b, g_drv_lb, dm_sdk_ounce() ? 2u : 1u, c); vk_img_barrier_all(cb);
                uint64_t n = ++g_ind_c0_n; if (n <= 2 || !(n & (n - 1))) VKLOG("r75: indirect dispatch %016llx: its group counts copied into c0 + 0x200 on the GPU (%llu so far; DM_VK_IND_C0=0 off)", (unsigned long long)cs->key, (unsigned long long)n);
            }
            const int gate = dcond_begin(cb, cs->key);
            vkCmdDispatchIndirect(cb, b, o);
            dcond_end(cb, gate);
        } else {
            ootcs_dropped(cs, "indirect arguments not found");
        }
    } else {
#if defined(DM_SNAPRYU)
        const eden_meter_binding *meter = eden && ec.meter.mode ? &ec.meter : NULL;
        if (eden && cs->key == OOT_CUBE_ANALYZE && nvnh_oot_gpu_active())
            oot_cube_reset(cb, &ec.cube, d);
        VkBuffer meter_buffer = VK_NULL_HANDLE;
        VkDeviceSize meter_offset = 0;
        const uint32_t *limit = V.props.limits.maxComputeWorkGroupCount;
        if (meter && meter->bindings == 1 && d->x > 0 && d->y > 0 && d->z > 0 &&
            g_dispatch[0] <= limit[0] && g_dispatch[1] <= limit[1] && g_dispatch[2] <= limit[2]) {
            meter_buffer = meter->buffer;
            meter_offset = meter->offset;
            if ((meter->mode & NVN_METER_FIX) && vk_meter_zero_on()) eden_meter_clear(cb, meter_buffer, meter_offset);
            else if (meter->mode & NVN_METER_FIX) {
                const unsigned sum = nvn_meter_shader(cs->key);
                if (sum && !meter->copied && d->x == 1 && d->y == 1 && d->z == 1 &&
                    nvnh_oot_gpu_active() && expage_n() > 0)
                    oot_sum_reset(cb, sum, meter_buffer, meter_offset, 0);
                vk_meter_pre(cb, meter_buffer, meter_offset, meter->address, meter->copied);
            }
        } else if (meter) {
            if (meter_mode & NVN_METER_FLASH_TRACE)
                vk_exposure_trace_skipped(cs->key, meter_mode, meter->bindings,
                    !meter->bindings ? NVN_METER_NO_BINDING :
                    meter->bindings > 1 ? NVN_METER_AMBIGUOUS_BINDING : NVN_METER_UNSUPPORTED_DISPATCH);
            static unsigned reasons;
            const unsigned bit = nvn_meter_shader(cs->key);
            if (bit && !(reasons & bit)) {
                reasons |= bit;
                VKLOG("exposure meter: shader=%016llx skipped bindings=%u groups=%dx%dx%d",
                      (unsigned long long)cs->key, meter->bindings, d->x, d->y, d->z);
            }
        }
#endif
        const int gate = dcond_begin(cb, cs->key);
        vkCmdDispatch(cb, (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
        dcond_end(cb, gate);
#if defined(DM_SNAPRYU)
        if (eden && cs->key == OOT_SKY_ANALYZE && !gate && nvnh_oot_gpu_active()) {
            oot_sky_written(&ec.cube, d);
            oot_sky_publish(cb);
        }
        if (meter_buffer)
            meter_publish = eden_meter_finish(cb, meter, cs->key, meter_buffer, meter_offset);
#endif
    }
    if (rd) rd_mark(24);
    { static int tsfix = -1; if (tsfix < 0) { tsfix = dm_env_bool("DM_VK_TS_FIX", 0);
        if (tsfix) VKLOG("tsdiag: an execution barrier (compute -> all) before each dispatch's end timestamp (DM_VK_TS_FIX=1)"); }
      if (tsfix && vk_pass_times_active()) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 0, NULL); }
    vk_pass_ts(1, (uint32_t)d->x, (uint32_t)d->y, 0xC0FFEEu, (uint32_t)cs->key);
    if (vk_bar_mode() & 2) {   // r89: its shader writes made visible to everything after it (earlier work was ordered by the barrier before it)
        VkAccessFlags da = vk_dev_access(); VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, da};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0, NULL, 0, NULL);
        g_disp_seq = g_bar_seq; g_disp_cb = cb;
    } else vk_img_barrier_all(cb);
#if defined(DM_SNAPRYU)
    if (eden) oot_atomic_post(cb);
    // expage4 + meterfix: a meter block the game reads that no named meter shader fills
    if (!meter_publish && !nvn_meter_shader(cs->key) && vk_expage_has_wanted()) {
        for (int i = 0; i < 16; i++) {
            const p_bind_buf *u = &S.ssbo[5][i]; if (!u->addr || !u->size) continue;
            const uint64_t a = vk_expage_wanted(u->addr, u->addr + u->size); if (!a) continue;
            if (vk_eden_mode() && vk_expage_writer_strict() && !cs_writes(cs->key, a, NVN_METER_BYTES)) {
                static uint64_t told[4]; int t = 0; while (t < 4 && told[t] && told[t] != a) t++;
                if (t < 4 && !told[t]) { told[t] = a; VKLOG("meterfix: dispatch %016llx binds the meter block %#llx (storage buffer %d) but its shader does not write it: not taken as its writer (DM_VK_EXPAGE_WRITER=any: as before)", (unsigned long long)cs->key, (unsigned long long)a, i); }
                continue;
            }
            const unsigned em = (unsigned)vk_exposure_mode() & ~(unsigned)NVN_METER_FIX; vkpool_t *ep = vk_pool_of(a, NVN_METER_BYTES); VkBuffer eb; VkDeviceSize eo;
            if (!(em || expage_n() > 0) || !ep || !vk_buf_at(a, NVN_METER_BYTES, &eb, &eo)) continue;
            const VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            vk_exposure_sample(cb, eb, eo, a, ep->base, ep->serial, cs->key, em, 0, 0);
            static uint64_t seen[4]; int k = 0; while (k < 4 && seen[k] && seen[k] != a) k++;
            if (k < 4 && !seen[k]) { seen[k] = a; VKLOG("expage: meter block %#llx is written by dispatch %016llx (storage buffer %d at %#llx +%#llx, %dx%dx%d): its results now get the fixed age",
                (unsigned long long)a, (unsigned long long)cs->key, i, (unsigned long long)u->addr, (unsigned long long)u->size, d->x, d->y, d->z); }
        }
    }
#endif
    if (rd) rd_mark(25);
    if (crumbs_on()) {
        crumb_t *c = &g_cring[g_cn++ % 512]; memset(c, 0, sizeof *c);
        c->sub = (uint32_t)mtl_last_fence() + 1; c->pass = d->ind ? -2 : -1;
        c->k[0][0] = (uint64_t)(uint32_t)d->x; c->k[0][1] = ((uint64_t)(uint32_t)d->y << 32) | (uint32_t)d->z; c->k[0][2] = cs->key; c->n = 1;
        crumb_mark(1);
    }
    if (g_x_tracepass == -2) VKLOG("--- dispatch %016llx %dx%dx%d%s after pass %d (Eden hash %016llx)", (unsigned long long)cs->key, d->x, d->y, d->z, d->ind ? " (indirect)" : "", g_sub_pass - 1,
                                   (unsigned long long)(cs->eden ? nvn_eden_shader_hash(cs->eden) : 0));
}

// ---------------- copies and clears ----------------
static VkImageSubresourceLayers sub_of(vkimg_t *im, const view_t *v, int has_v, int z) {
    uint32_t lv = has_v && v->set_levels ? v->base_level : 0, ly = has_v && v->set_layers ? v->min_layer : 0;
    int layered = im->layers > 1;
    return (VkImageSubresourceLayers){im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT), lv, ly + (layered ? (uint32_t)z : 0), 1};
}
static void copy_b2t(const p_copy_b2t *c, int to_texture) {
    vk_end_pass_land();
    vkimg_t *im = vk_tex(c->tex); const vkfmt_t *f = vk_fmt(c->tex->d.format);
    if (!im || !f) return;
    VkBuffer b; VkDeviceSize o;
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1;
    int layered = im->layers > 1, depth = c->r.depth ? c->r.depth : 1;
    VkImageSubresourceLayers sub = sub_of(im, &c->view, c->has_view, c->r.zoffset);
    if (sub.mipLevel >= im->levels || sub.mipLevel >= 32 || im->samples != 1 ||
        c->r.width <= 0 || c->r.height < 0 || depth < 1 ||
        c->r.xoffset < 0 || c->r.yoffset < 0 || c->r.zoffset < 0) return;
    uint32_t w = (uint32_t)c->r.width, h = (uint32_t)(c->r.height ? c->r.height : 1);
    uint32_t iw = im->w >> sub.mipLevel ? im->w >> sub.mipLevel : 1;
    uint32_t ih = im->h >> sub.mipLevel ? im->h >> sub.mipLevel : 1;
    uint32_t id = im->d >> sub.mipLevel ? im->d >> sub.mipLevel : 1;
    if ((uint64_t)c->r.xoffset + w > iw || (uint64_t)c->r.yoffset + h > ih ||
        (uint64_t)sub.baseArrayLayer + (layered ? (uint32_t)depth : 1u) > im->layers ||
        (!layered && (uint64_t)c->r.zoffset + (uint32_t)depth > id) || c->r.xoffset % bw || c->r.yoffset % bh ||
        (w % bw && c->r.xoffset + w != iw) || (h % bh && c->r.yoffset + h != ih)) return;
    unsigned bytes = sub.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ? 1 :
        sub.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT ? (im->fmt == VK_FORMAT_D16_UNORM ? 2 : 4) : f->bpb;
    if (!bytes) return;
    uint64_t blocks = ((uint64_t)w + bw - 1) / bw, rows = ((uint64_t)h + bh - 1) / bh;
    uint64_t pitch = S.row_stride > 0 ? (uint64_t)S.row_stride : blocks * bytes;
    if (pitch < blocks * bytes || pitch % bytes || pitch > INT32_MAX ||
        pitch / bytes > UINT32_MAX / bw || rows > UINT64_MAX / pitch) return;
    uint64_t slice = S.image_stride > 0 ? (uint64_t)S.image_stride : rows * pitch;
    if (depth > 1 && (slice % pitch || slice / pitch < rows || slice / pitch > UINT32_MAX / bh)) return;
    uint64_t span = (rows - 1) * pitch + blocks * bytes;
    if (depth > 1 && slice > (UINT64_MAX - span) / (uint64_t)(depth - 1)) return;
    span += (uint64_t)(depth - 1) * slice;
    uint64_t src_a = c->src;
    if (!vk_pool_of(src_a, span) && dm_sdk_ounce()) {
        uint64_t av = 0, pa = nvn_vpool_phys(src_a, &av);
        if (pa && av >= span) src_a = pa;
    }
    if (span > UINT64_MAX - src_a || !vk_buf_at(src_a, span, &b, &o) ||
        o % (sub.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT ? bytes : 4)) {
        VKRED_ONCE(70, "buffer/texture copy exceeds its buffer or has a misaligned offset");
        return;
    }
    if (to_texture) vk_tex_own(im);
    uint32_t rowlen = S.row_stride > 0 ? (uint32_t)(pitch / bytes * bw) : 0;
    uint32_t imgh = S.image_stride > 0 && depth > 1 ? (uint32_t)(slice / pitch * bh) : 0;
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
    VkBufferImageCopy r = {o, rowlen, imgh, sub, {c->r.xoffset, c->r.yoffset, layered ? 0 : c->r.zoffset},
                           {w, h, layered ? 1 : (uint32_t)depth}};
    if (layered) r.imageSubresource.layerCount = (uint32_t)depth;
    if (g_watch_off >= 0 || g_ndsr_im) { char wbuf[96]; snprintf(wbuf, sizeof wbuf, "buffer copy %s (buffer %#llx, %dx%d)", to_texture ? "destination" : "source", (unsigned long long)c->src, c->r.width, c->r.height); vk_watch(im, wbuf); }
    if (to_texture) {
        vk_tex_content_changed(im);
        vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        im->gpu_w = 1; vk_tex_gpu_mark(c->tex);
    } else {
        vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &r);
        void vk_gpu_wrote(uint64_t a, uint64_t n);
        vk_gpu_wrote(src_a, span);
    }
    vk_img_barrier_all(cb);
}
// Snapshot the source mip before an overlapping copy. Keeping the full mip
// extent also preserves the block-compressed edge and blit sampling coordinates.
static VkImage snapshot_copy_source(VkCommandBuffer cb, vkimg_t *im, VkImageSubresourceLayers sub,
                                    VkExtent3D extent) {
    VkImageType type = im->target == 2 ? VK_IMAGE_TYPE_3D :
                       im->target == 0 || im->target == 3 ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, type, im->fmt, extent,
        1, 1, (VkSampleCountFlagBits)im->samples, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VkImage tmp;
    if (vkCreateImage(V.dev, &ci, NULL, &tmp) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(V.dev, tmp, &req);
    VkMemoryDedicatedAllocateInfo dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = tmp};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedicated, req.size,
        vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = vk_mem_type(req.memoryTypeBits, 0, 0);
    if (ai.memoryTypeIndex == UINT32_MAX) { vkDestroyImage(V.dev, tmp, NULL); return VK_NULL_HANDLE; }
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(V.dev, &ai, NULL, &mem) != VK_SUCCESS ||
        vkBindImageMemory(V.dev, tmp, mem, 0) != VK_SUCCESS) {
        vkDestroyImage(V.dev, tmp, NULL);
        if (mem) vkFreeMemory(V.dev, mem, NULL);
        return VK_NULL_HANDLE;
    }
    VkImageMemoryBarrier init = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tmp, {im->aspect, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &init);
    VkImageCopy copy = {.srcSubresource = sub, .dstSubresource = {sub.aspectMask, 0, 0, 1}, .extent = extent};
    vkCmdCopyImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, tmp, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    vk_img_barrier_all(cb);
    vk_defer_free_image(tmp, mem);
    return tmp;
}
static void copy_t2t(const p_copy_t2t *c) {
    vk_end_pass();
    vkimg_t *s = vk_tex(c->src), *d = vk_tex(c->dst); if (d) vk_tex_gpu_mark(c->dst);   // r72
    if (!s || !d) return;
    vk_tex_own(d);
    vk_watch(s, "copy source"); vk_watch(d, "copy destination");
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, s); vk_tex_prepare(cb, d); vk_img_barrier_all(cb);
    VkImageSubresourceLayers ss = sub_of(s, &c->sv, c->has_sv, c->sr.zoffset), ds = sub_of(d, &c->dv, c->has_dv, c->dr.zoffset);
    if (c->sr.zoffset < 0 || c->dr.zoffset < 0 || c->sr.depth < 0 || c->dr.depth < 0 ||
        ss.mipLevel >= s->levels || ds.mipLevel >= d->levels || ss.mipLevel >= 32 || ds.mipLevel >= 32 ||
        ss.baseArrayLayer >= s->layers || ds.baseArrayLayer >= d->layers) return;
    // Vulkan refuses (vkEndCommandBuffer fails for the whole submission) a region outside either image or a blit the format cannot do: regions are clipped
    // to both images' levels, a copy with nothing left is skipped
    int32_t sw = (int32_t)dm_mip_dim(s->w, ss.mipLevel), sh = (int32_t)dm_mip_dim(s->h, ss.mipLevel);
    int32_t dw = (int32_t)dm_mip_dim(d->w, ds.mipLevel), dh = (int32_t)dm_mip_dim(d->h, ds.mipLevel);
    p_copy_t2t k = *c; c = &k;
    if ((k.flags & DM_COPY_RESOLVE) && s->samples == d->samples && s->fmt == d->fmt &&
        k.sr.width == k.dr.width && k.sr.height == k.dr.height) k.flags &= ~DM_COPY_RESOLVE;
    if ((k.flags & DM_COPY_RESOLVE) && (s->samples == 1 || d->samples != 1 || s->fmt != d->fmt ||
        ss.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || ds.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)) {
        VKRED_ONCE(75, "unsupported NVN resolve format or sample counts");
        return;
    }
    if (k.sr.height <= 0) k.sr.height = 1; if (k.dr.height <= 0) k.dr.height = 1;
    if (ss.mipLevel >= s->levels || ds.mipLevel >= d->levels || k.sr.xoffset < 0 || k.sr.yoffset < 0 || k.dr.xoffset < 0 || k.dr.yoffset < 0 || k.sr.xoffset >= sw || k.sr.yoffset >= sh || k.dr.xoffset >= dw || k.dr.yoffset >= dh) {
        VKRED_ONCE(72, "texture copy outside its images (src %dx%d @%d,%d of %dx%d level %u, dst %dx%d @%d,%d of %dx%d level %u): skipped", c->sr.width, c->sr.height, c->sr.xoffset, c->sr.yoffset, sw, sh, ss.mipLevel,
                   c->dr.width, c->dr.height, c->dr.xoffset, c->dr.yoffset, dw, dh, ds.mipLevel); vk_img_barrier_all(cb); return; }
    int same = k.sr.width == k.dr.width && k.sr.height == k.dr.height;
    if (k.sr.width > sw - k.sr.xoffset) { VKRED_ONCE(73, "texture copy source region clipped to its image"); k.sr.width = sw - k.sr.xoffset; if (same) k.dr.width = k.sr.width; }
    if (k.sr.height > sh - k.sr.yoffset) { VKRED_ONCE(73, "texture copy source region clipped to its image"); k.sr.height = sh - k.sr.yoffset; if (same) k.dr.height = k.sr.height; }
    if (k.dr.width > dw - k.dr.xoffset) { VKRED_ONCE(74, "texture copy destination region clipped to its image"); k.dr.width = dw - k.dr.xoffset; if (same) k.sr.width = k.sr.width; }
    if (k.dr.height > dh - k.dr.yoffset) { VKRED_ONCE(74, "texture copy destination region clipped to its image"); k.dr.height = dh - k.dr.yoffset; if (same) k.sr.height = k.dr.height; }
    if (k.sr.width <= 0 || k.sr.height <= 0 || k.dr.width <= 0 || k.dr.height <= 0) { vk_img_barrier_all(cb); return; }
    static int mirror_on = -1;
    if (mirror_on < 0) {
        const char *ev = getenv("SNAPRYU_COPY_MIRROR");
        if (!ev || !*ev) ev = getenv("DM_VK_COPY_MIRROR");
        mirror_on = !(ev && *ev == '0');
    }
    const uint32_t mirror = mirror_on && !(k.flags & DM_COPY_RESOLVE) ? (uint32_t)k.flags & (NVN_COPY_FLAGS_MIRROR_X_BIT | NVN_COPY_FLAGS_MIRROR_Y_BIT) : 0;
    int blit = k.sr.width != k.dr.width || k.sr.height != k.dr.height || s->fmt != d->fmt || mirror;
    if (!(c->flags & DM_COPY_RESOLVE) && blit) {   // a blit: both formats must allow it (and linear filtering)
        VkFormatProperties sp, dp; vkGetPhysicalDeviceFormatProperties(V.pd, s->fmt, &sp); vkGetPhysicalDeviceFormatProperties(V.pd, d->fmt, &dp);
        const vkfmt_t *sf = vk_fmt(s->nvn_format), *df = vk_fmt(d->nvn_format);
        if (!(sp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) ||
            s->samples != 1 || d->samples != 1 || s->aspect != d->aspect ||
            (s->aspect != VK_IMAGE_ASPECT_COLOR_BIT && s->fmt != d->fmt) ||
            !sf || !df || sf->is_int != df->is_int || sf->is_sint != df->is_sint) {
            VKRED_ONCE(75, "texture blit between formats %d → %d that cannot be blitted: skipped", s->fmt, d->fmt); vk_img_barrier_all(cb); return; }
        if (!(sp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) || (s->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT)) k.flags &= ~1u;   // nearest where linear is not allowed
    }
    if (!mirror && s == d && !memcmp(&ss, &ds, sizeof ss) && k.sr.xoffset == k.dr.xoffset && k.sr.yoffset == k.dr.yoffset && k.sr.width == k.dr.width && k.sr.height == k.dr.height && k.sr.zoffset == k.dr.zoffset) {
        vk_img_barrier_all(cb); return; }   // a copy of a region onto itself (two textures over the same storage): nothing to do, and Vulkan forbids overlapping copies
    if (mirror) {
        static uint64_t n;
        if (++n <= 4 || !(n & (n - 1)))
            VKLOG("copymirror: texture copy %ux%u -> %ux%u mirrored%s%s (%llu so far; SNAPRYU_COPY_MIRROR=0 off)",
                  k.sr.width, k.sr.height, k.dr.width, k.dr.height,
                  (mirror & NVN_COPY_FLAGS_MIRROR_X_BIT) ? " X" : "", (mirror & NVN_COPY_FLAGS_MIRROR_Y_BIT) ? " Y" : "", (unsigned long long)n);
    }
    uint32_t sd = dm_mip_dim(s->d, ss.mipLevel), dd = dm_mip_dim(d->d, ds.mipLevel);
    uint32_t nz = s->layers > 1 || !k.sr.depth ? 1 : (uint32_t)k.sr.depth;
    if (!blit && !(k.flags & DM_COPY_RESOLVE) &&
        ((uint64_t)(s->layers > 1 ? 0 : k.sr.zoffset) + nz > sd ||
         (uint64_t)(d->layers > 1 ? 0 : k.dr.zoffset) + nz > dd)) return;
    if (!(k.flags & DM_COPY_RESOLVE) && !blit && s->samples != d->samples) return;
    if ((k.flags & DM_COPY_RESOLVE) && (k.sr.width > dw - k.dr.xoffset || k.sr.height > dh - k.dr.yoffset)) return;
    VkImage source = s->img;
    if (source == d->img && ss.mipLevel == ds.mipLevel && ss.baseArrayLayer == ds.baseArrayLayer &&
        (blit || ((int64_t)k.sr.xoffset + k.sr.width > k.dr.xoffset &&
                  (int64_t)k.dr.xoffset + k.dr.width > k.sr.xoffset &&
                  (int64_t)k.sr.yoffset + k.sr.height > k.dr.yoffset &&
                  (int64_t)k.dr.yoffset + k.dr.height > k.sr.yoffset))) {
        source = snapshot_copy_source(cb, s, ss, (VkExtent3D){(uint32_t)sw, (uint32_t)sh, sd});
        if (!source) { VKRED_ONCE(75, "could not stage an overlapping image copy"); return; }
        ss.mipLevel = ss.baseArrayLayer = 0;
    }
    vk_tex_content_changed(d); d->gpu_w = 1;
    if (c->flags & DM_COPY_RESOLVE) {
        VkImageResolve r = {ss, {c->sr.xoffset, c->sr.yoffset, 0}, ds, {c->dr.xoffset, c->dr.yoffset, 0}, {(uint32_t)c->sr.width, (uint32_t)c->sr.height, 1}};
        vkCmdResolveImage(cb, s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else if (!mirror && c->sr.width == c->dr.width && c->sr.height == c->dr.height && s->fmt == d->fmt) {
        VkImageCopy r = {ss, {c->sr.xoffset, c->sr.yoffset, s->layers > 1 ? 0 : c->sr.zoffset}, ds, {c->dr.xoffset, c->dr.yoffset, d->layers > 1 ? 0 : c->dr.zoffset},
                         {(uint32_t)c->sr.width, (uint32_t)(c->sr.height ? c->sr.height : 1), s->layers > 1 ? 1 : (uint32_t)(c->sr.depth ? c->sr.depth : 1)}};
        vkCmdCopyImage(cb, source, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else {
        VkImageBlit r = {ss, {{c->sr.xoffset, c->sr.yoffset, 0}, {c->sr.xoffset + c->sr.width, c->sr.yoffset + (c->sr.height ? c->sr.height : 1), 1}},
                         ds, {{c->dr.xoffset, c->dr.yoffset, 0}, {c->dr.xoffset + c->dr.width, c->dr.yoffset + (c->dr.height ? c->dr.height : 1), 1}}};
        if (mirror & NVN_COPY_FLAGS_MIRROR_X_BIT) { const int32_t t = r.srcOffsets[0].x; r.srcOffsets[0].x = r.srcOffsets[1].x; r.srcOffsets[1].x = t; }
        if (mirror & NVN_COPY_FLAGS_MIRROR_Y_BIT) { const int32_t t = r.srcOffsets[0].y; r.srcOffsets[0].y = r.srcOffsets[1].y; r.srcOffsets[1].y = t; }
        vkCmdBlitImage(cb, source, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r, (c->flags & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    vk_img_barrier_all(cb);
}
static void clear_tex(const p_clear_tex *c) {
    vk_end_pass();
    vkimg_t *im = vk_tex(c->tex); if (!im) return; vk_tex_gpu_mark(c->tex);   // r72
    vk_watch(im, "clear");   // r27
    vk_tex_own(im);
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb); vk_tex_content_changed(im); im->gpu_w = 1;
    VkImageSubresourceLayers l = sub_of(im, &c->view, c->has_view, c->r.zoffset);
    VkImageSubresourceRange rg = {l.aspectMask, l.mipLevel, 1, l.baseArrayLayer, im->layers > 1 ? (uint32_t)(c->r.depth ? c->r.depth : 1) : 1};
    if (c->r.xoffset || c->r.yoffset || (uint32_t)c->r.width < dm_mip_dim(im->w, l.mipLevel) || (uint32_t)c->r.height < dm_mip_dim(im->h, l.mipLevel)) VKRED_ONCE(71, "partial texture clear: the whole level is cleared");
    if (im->aspect & VK_IMAGE_ASPECT_COLOR_BIT) { VkClearColorValue v; memcpy(&v, c->c.u, 16); vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &rg); }
    else { VkClearDepthStencilValue v = {c->c.f[0], c->c.u[1]}; rg.aspectMask = im->aspect; vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &rg); }
    vk_img_barrier_all(cb);
}

// ---------------- the record walker ----------------
static int rt_same(const p_set_rt *r) {   // the targets the open pass draws into already
    int n = r->n > 8 ? 8 : r->n; if (n != S.rt_n) return 0;
    for (int i = 0; i < n; i++) {
        int has = r->color[i] != NULL && r->color[i]->magic == MAGIC('T', 'E', 'X', 0);
        if (has != S.rt_has_col[i] || (has && memcmp(r->color[i], &S.rt_col[i], sizeof S.rt_col[i]))) return 0;
        if (r->has_cview[i] != S.rt_has_cview[i] || (r->has_cview[i] && memcmp(&r->cview[i], &S.rt_cview[i], sizeof S.rt_cview[i]))) return 0;
    }
    int hd = r->depth != NULL && r->depth->magic == MAGIC('T', 'E', 'X', 0);
    if (hd != S.rt_has_dep || (hd && memcmp(r->depth, &S.rt_dep, sizeof S.rt_dep))) return 0;
    if (r->has_dview != S.rt_has_dview || (r->has_dview && memcmp(&r->dview, &S.rt_dview, sizeof S.rt_dview))) return 0;
    return 1;
}
static void oplog_flush(void) {   // r81 DM_VK_OPLOG: the ops counted since the matching SET_RT
    if (!g_oplog_seg) return;
    g_oplog_seg = 0; char t[1600]; int k = 0;
    for (int i = 0; i < OP_COUNT_ && k < (int)sizeof t - 48; i++) if (g_oplog_cnt[i])
        k += snprintf(t + k, sizeof t - (size_t)k, " %s x%u", g_op_names[i] ? g_op_names[i] : "?", g_oplog_cnt[i]);
    VKLOG("oplog: ops until the next SET_RT:%s; draws dropped by a false render condition %u", k ? t : " none", g_oplog_rcskip);
}
// OoT Switch 2 upscale stand-in (nvnh_oot_upscale_standin, DM_VK_OOT_BILERP=1 default on): when E5B9G9R9 storage fallback is active and the game renders
// into its 2560x1440 upscale target from the 1800x1012 scene colour, blit the scene colour when the upscale pass drops or skips its network output.
extern int g_e5_storage_used;
int nvnh_oot_upscale_standin(void);
static void oot_bilerp_rt(void) {
    static int on = -1; if (on < 0) on = dm_env_bool("DM_VK_OOT_BILERP", 1);
    if (!on || !nvnh_oot_upscale_standin() || !g_e5_storage_used) return;
    if (S.rt_n != 1 || !S.rt_has_col[0] || S.rt_has_dep) return;
    const tex_t *dst = &S.rt_col[0];
    if (dst->d.width != 2560 || dst->d.height != 1440) return;
    const view_t *v = NULL; const tex_t *src = NULL;
    uint64_t h = S.tex[1][0];
    if (!(h & 0xfffff) || !vk_tex_by_id((int)(h & 0xfffff), &v, &src) || !src) return;
    if (src->d.width != 1800 || src->d.height != 1012 || src->mem == dst->mem) return;
    static uint64_t n;
    if (++n <= 4 || !(n & (n - 1)))
        VKLOG("oot_bilerp: upscale stand-in active for %ux%u -> %ux%u (%llu so far; DM_VK_OOT_BILERP=0 off)", src->d.width, src->d.height, dst->d.width, dst->d.height, (unsigned long long)n);
}
static void set_rt(const p_set_rt *r) {
    if (g_oplog_n || g_oplog_seg) { oplog_flush();   // r81 DM_VK_OPLOG
        const tex_t *t0 = r->n > 0 && r->color[0] ? r->color[0] : r->depth; char wh[32] = "";
        if (t0 && t0->magic == MAGIC('T', 'E', 'X', 0)) snprintf(wh, sizeof wh, "%ux%u", t0->d.width, t0->d.height);
        if (g_oplog_n && wh[0] && !strcmp(wh, g_oplog_sz)) { g_oplog_n--; g_oplog_seg = 1; g_oplog_rcskip = 0; memset(g_oplog_cnt, 0, sizeof g_oplog_cnt);
            VKLOG("oplog: SET_RT %s (%d colour targets, colour 0 format %#x, depth %s) at present %llu, submission pass %d", wh, r->n,
                  r->n > 0 && r->color[0] && r->color[0]->magic == MAGIC('T', 'E', 'X', 0) ? (unsigned)r->color[0]->d.format : 0u, r->depth ? "yes" : "no", (unsigned long long)g_tex_frame, g_sub_pass); } }
    if (S.pass_open && !g_x_nokeep && rt_same(r)) { g_vkst.rt_kept++; return; }   // the same targets again (Unity sets them before many draws): the pass goes on
    vk_end_pass();
    S.rt_n = r->n > 8 ? 8 : r->n;
    for (int i = 0; i < S.rt_n; i++) {
        S.rt_has_col[i] = r->color[i] != NULL && r->color[i]->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_col[i]) S.rt_col[i] = *r->color[i];
        S.rt_bad[i] = r->color[i] && !S.rt_has_col[i] ? r->color[i]->magic | 1u : 0;
        S.rt_has_cview[i] = r->has_cview[i]; if (r->has_cview[i]) S.rt_cview[i] = r->cview[i];
    }
    S.rt_has_dep = r->depth != NULL && r->depth->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_dep) S.rt_dep = *r->depth;
    S.rt_has_dview = r->has_dview; if (r->has_dview) S.rt_dview = r->dview;
    oot_bilerp_rt();
}
static void bind_handles_rec(uint32_t op, const void *a) {
    p_bind_handles tmp; const p_bind_handles *b = bind_rec(op, a, &tmp);
    uint64_t fresh[32]; const uint64_t *hs = b->h;
    if (b->defer && b->src && b->n > 0 && b->n <= 32) {
        uint64_t src_a = b->src;
        if (!vk_pool_of(src_a, 8u * (uint64_t)b->n) && dm_sdk_ounce()) {
            uint64_t av = 0, pa = nvn_vpool_phys(src_a, &av);
            if (pa && av >= 8u * (uint64_t)b->n) src_a = pa;
        }
        memcpy(fresh, (const void *)(uintptr_t)src_a, 8 * (size_t)b->n);
        if (b->defer == 2) {   // Channel 2 *Deferred: rebase raw guest handles to bound descriptor pools at replay time
            for (int i = 0; i < b->n; i++) {
                uint64_t h = fresh[i], tid = h & 0xfffff, sid = (h >> 20) & 0xfff;
                if (op == OP_BIND_SAMP) { if (sid) sid += (uint64_t)S.samp_base; else if (tid) sid = tid + (uint64_t)S.samp_base; fresh[i] = sid << 20; }
                else if (op == OP_BIND_IMG) { if (tid) tid += (uint64_t)S.tex_base; fresh[i] = tid; }
                else { if (tid) tid += (uint64_t)S.tex_base; if (sid) sid += (uint64_t)S.samp_base; fresh[i] = (sid << 20) | tid; }
            }
        }
        hs = fresh;
    }
    int st = b->stage;
    if (st >= 6 && st <= 7) st -= 3;
    if (st < 0 || st > 5) return;
    for (int i = 0; i < b->n && i < 32; i++) {
        int slot = b->first + i;
        uint64_t *d = NULL;
        if (op == OP_BIND_TEX || op == OP_BIND_TEX1) { if (slot >= 0 && slot < 256) d = &S.tex[st][slot]; }
        else if (op == OP_BIND_SAMP) { if (slot >= 0 && slot < 128) d = &S.samp[st][slot]; }
        else if (op == OP_BIND_IMG) { if (slot >= 0 && slot < 32) d = &S.img[st][slot]; }
        if (d && *d != hs[i]) { *d = hs[i]; g_bind_gen[st]++; }
    }
}
extern uint64_t g_occ_key, g_occ_key2;
static uint32_t g_occ_draws;
static uint64_t g_oser;
uint64_t vk_occ2_serial(void) { return g_oser; }
static void occ_key_make(uint64_t addr) {
    uint64_t h = 0xcbf29ce484222325ull;
    const uint64_t vk = S.sh[0] ? S.sh[0]->key : 0, fk = S.sh[1] ? S.sh[1]->key : 0;
    const uint64_t v0 = S.vbuf[0].address;
    const uint32_t pw = S.pass_w, ph = S.pass_h, dr = g_occ_draws;
    h = fnv(h, &vk, sizeof vk); h = fnv(h, &fk, sizeof fk); h = fnv(h, &v0, sizeof v0);
    h = fnv(h, &pw, sizeof pw); h = fnv(h, &ph, sizeof ph); h = fnv(h, &dr, sizeof dr);
    g_occ_key = h ? h : 1ull;
    uint64_t h2 = fnv(0x9e3779b97f4a7c15ull, &addr, sizeof addr);
    h2 = fnv(h2, &dr, sizeof dr);
    g_occ_key2 = h2 ? h2 : 1ull;
}
uint32_t g_sub_ops[64];   // record ops replayed in the open submission, by op (logged when the driver refuses it)
static void exec_ops(const uint8_t *p);
#ifndef DM_WINDOWS   // Windows: no SIGPROF or per-thread CPU-time timers; the sampler is left out
#include <signal.h>
#include <sys/syscall.h>
static _Atomic uint64_t g_prof_pc[16384], g_prof_leaf[16384], g_prof_lr[16384], g_prof_st[16384][6]; static _Atomic uint32_t g_prof_n; static uintptr_t g_prof_lo, g_prof_hi;
static void prof_sig(int sig, siginfo_t *si, void *ucv) { (void)sig; (void)si; ucontext_t *u = ucv; uint64_t pc = u->uc_mcontext.pc;
    if (pc < g_prof_lo || pc >= g_prof_hi) {
        uint64_t lr = u->uc_mcontext.regs[30] & 0x7fffffffffull, fp = u->uc_mcontext.regs[29], sp = u->uc_mcontext.sp, c = 0;
        if (lr >= g_prof_lo && lr < g_prof_hi) c = lr;
        for (int k = 0; k < 12 && !c && fp && !(fp & 7) && fp >= sp && fp - sp < 0x400000; k++) { uint64_t r = ((const uint64_t *)(uintptr_t)fp)[1] & 0x7fffffffffull; if (r >= g_prof_lo && r < g_prof_hi) c = r; fp = ((const uint64_t *)(uintptr_t)fp)[0]; }
        if (c) pc = c | (1ull << 63); }
    uint32_t i = atomic_fetch_add(&g_prof_n, 1); if (i < 16384) { atomic_store(&g_prof_pc[i], pc); atomic_store(&g_prof_leaf[i], u->uc_mcontext.pc); atomic_store(&g_prof_lr[i], u->uc_mcontext.regs[30]);
        uint64_t fp = u->uc_mcontext.regs[29], sp = u->uc_mcontext.sp;
        for (int k = 0; k < 6; k++) { uint64_t r = 0; if (fp && !(fp & 7) && fp >= sp && fp - sp < 0x400000) { r = ((const uint64_t *)(uintptr_t)fp)[1] & 0x7fffffffffull; fp = ((const uint64_t *)(uintptr_t)fp)[0]; } else fp = 0; atomic_store(&g_prof_st[i][k], r); } } }
static void prof_tick(void) {
    static int on; static unsigned chk; static uint64_t last; if (!on && !(chk++ & 63)) { const char *e = getenv("DM_VK_PROF"); on = e && atoi(e);
        if (on) { Dl_info d0; if (dladdr((void *)prof_tick, &d0)) { g_prof_lo = (uintptr_t)d0.dli_fbase; g_prof_hi = g_prof_lo + 0x4000000; }
            struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = prof_sig; sa.sa_flags = SA_SIGINFO | SA_RESTART; sigaction(SIGPROF, &sa, NULL);
            const char *tt = getenv("DM_VK_PROF_TID"); pid_t tid = tt && atoi(tt) > 0 ? (pid_t)atoi(tt) : (pid_t)syscall(SYS_gettid);
            clockid_t clk = tt && atoi(tt) > 0 ? (clockid_t)((~(unsigned)tid << 3) | 6) : CLOCK_THREAD_CPUTIME_ID;
            struct sigevent ev; memset(&ev, 0, sizeof ev); ev.sigev_notify = SIGEV_THREAD_ID; ev.sigev_signo = SIGPROF; ev._sigev_un._tid = tid;
            timer_t tm; if (!timer_create(clk, &ev, &tm)) { struct itimerspec it = {{0, 1000000}, {0, 1000000}}; timer_settime(tm, 0, &it, NULL); VKLOG("[prof] sampling thread %d every 1 ms of its CPU time", (int)tid); } else VKLOG("[RED] [prof] timer_create for thread %d failed", (int)tid); } }
    if (!on) return; uint64_t now = now_ns(); if (!last) last = now; if (now - last < 20000000000ull) return; last = now;
    uint32_t n = atomic_exchange(&g_prof_n, 0); if (n > 16384) n = 16384;
    { const char *po = getenv("DM_VK_PROF_OUT"); FILE *pf = po ? fopen(po, "ab") : NULL;
      if (pf) { for (uint32_t i = 0; i < n; i++) { uint64_t v[8] = {atomic_load(&g_prof_leaf[i]), atomic_load(&g_prof_lr[i])}; for (int k = 0; k < 6; k++) v[2 + k] = atomic_load(&g_prof_st[i][k]); fwrite(v, sizeof v, 1, pf); } fclose(pf); } }
    Dl_info di; uintptr_t base = dladdr((void *)prof_tick, &di) ? (uintptr_t)di.dli_fbase : 0;
    static uint64_t pcs[16384]; static uint32_t cnt[16384]; int np = 0;
    static int leaves = -1; if (leaves < 0) { const char *e = getenv("DM_VK_PROF"); leaves = e && atoi(e) == 2; }
    for (uint32_t i = 0; i < n; i++) { uint64_t pc = atomic_load(leaves ? &g_prof_leaf[i] : &g_prof_pc[i]); int k = 0; for (; k < np; k++) if (pcs[k] == pc) break; if (k == np) { pcs[np] = pc; cnt[np++] = 0; } cnt[k]++; }
    char line[4000]; int o = snprintf(line, sizeof line, "[prof] %u samples, top pcs (library offset:count):", n);
    for (int t = 0; t < 40 && o < (int)sizeof line - 40; t++) { int b = -1; for (int k = 0; k < np; k++) if (cnt[k] && (b < 0 || cnt[k] > cnt[b])) b = k; if (b < 0) break;
        uint64_t pc = pcs[b]; Dl_info d2;
        if (pc >> 63) o += snprintf(line + o, sizeof line - o, " via:%llx:%u", (unsigned long long)((pc & ~(1ull << 63)) - base), cnt[b]);
        else if (pc - base < 0x10000000) o += snprintf(line + o, sizeof line - o, " %llx:%u", (unsigned long long)(pc - base), cnt[b]);
        else if (dladdr((void *)(uintptr_t)pc, &d2) && d2.dli_fname) o += snprintf(line + o, sizeof line - o, " %s(%s)+%llx:%u", strrchr(d2.dli_fname, '/') ? strrchr(d2.dli_fname, '/') + 1 : d2.dli_fname, d2.dli_sname ? d2.dli_sname : "?", (unsigned long long)(pc - (uintptr_t)(d2.dli_saddr ? d2.dli_saddr : d2.dli_fbase)), cnt[b]);
        else o += snprintf(line + o, sizeof line - o, " ?%llx:%u", (unsigned long long)pc, cnt[b]);
        cnt[b] = 0; }
    VKLOG("%s", line);
}
#else
static void prof_tick(void) {}
#endif
int dm_nvn_call_check(const void *h);   // hle_nvn.c
void dm_nvn_bad_record_where(const void *at, const void *jump_from, const void *jump_to);   // hle_nvn.c
static uint64_t g_prescan_n;
extern uint64_t g_nvn_fs_ticket; extern int g_nvn_fs_skip;   // s46 (hle_nvn.c)
static uint64_t g_ia_t, g_ia_n[4], g_ia_seen, g_ia_unread, g_ia_mdi; static int g_ia_on, g_ia_ex[2];
static void ind_args_sample(uint64_t ind, int indexed) {
    if (!g_ia_on || !ind) return;
    g_ia_seen++;
    if (!vk_pool_of(ind, indexed ? 20 : 16)) { g_ia_unread++; return; }
    uint32_t w[5] = {0}; memcpy(w, (const void *)(uintptr_t)ind, indexed ? 20 : 16);
    const uint32_t count = w[0], inst = w[1];
    const int kind = inst == 0 ? 0 : count == 0 ? 1 : count > 10000000u ? 2 : 3;
    g_ia_n[kind]++;
    if (kind < 2 && g_ia_ex[kind] < 4) { g_ia_ex[kind]++; uint64_t k0 = 0, k1 = 0; uint8_t k[8];
        if (S.prog && prog_key(S.prog, 0, k)) k0 = key64(k); if (S.prog && prog_key(S.prog, 1, k)) k1 = key64(k);
        VKLOG("NVN2 indirect args: %s draw at %#llx: %u %u %u %u%s%u (program %016llx %016llx)", kind ? "count 0" : "instance count 0", (unsigned long long)ind, w[0], w[1], w[2], w[3],
              indexed ? " " : "", indexed ? w[4] : 0u, (unsigned long long)k0, (unsigned long long)k1); }
}
static uint64_t g_ia_frame, g_ia_lists;
static void ind_args_window(void) {
    if (!dm_mem_diag_on() || !dm_sdk_ounce()) return;
    extern uint64_t g_tex_frame;
    const uint64_t now = now_ns();
    if (g_ia_on && g_tex_frame != g_ia_frame) {
        g_ia_on = 0;
        VKLOG("NVN2 indirect args (one frame sampled, %llu lists): %llu indirect draws (%llu outside the pools, %llu multi-draw records); instance count 0: %llu, count 0: %llu, count over 1e7: %llu, other: %llu",
              (unsigned long long)g_ia_lists, (unsigned long long)g_ia_seen, (unsigned long long)g_ia_unread, (unsigned long long)g_ia_mdi, (unsigned long long)g_ia_n[0],
              (unsigned long long)g_ia_n[1], (unsigned long long)g_ia_n[2], (unsigned long long)g_ia_n[3]);
        memset(g_ia_n, 0, sizeof g_ia_n); g_ia_seen = g_ia_unread = g_ia_mdi = 0;
    }
    if (g_ia_on) { g_ia_lists++; return; }
    if (now - g_ia_t >= 10000000000ull) { g_ia_t = now; g_ia_on = 1; g_ia_frame = g_tex_frame; g_ia_lists = 1; }
}
static inline void o3p_visit(const uint8_t *a, op_hdr h);
static void ind_prescan(const uint8_t *p, int depth, int plan) {
    for (int guard = 0; guard < 1 << 22; guard++) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) return;
#if defined(DM_SNAPRYU)
        if (oot_mesh.enabled) oot_mesh_plan(p, h);
        if (plan) o3p_visit(p + 8, h);
#endif
        const uint8_t *a = p + 8;
        switch (h.op) {
        case OP_END: return;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!dm_nvn_jump_ok(t)) return; p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (depth < 8 && dm_nvn_call_check((const void *)(uintptr_t)t)) ind_prescan((const uint8_t *)(uintptr_t)t, depth + 1, plan); break; }
        case OP_DRAW: { p_draw t; const p_draw *d = draw_rec(a, h.size, &t); if (d->ind) { (void)vk_pool_of(d->ind, d->prim == DM_PRIM_MESH_TASKS ? 8 : 16); g_prescan_n++; } break; }
        case OP_DRAW_IDX: { p_draw_idx t; const p_draw_idx *d = draw_idx_rec(a, h.size, &t); if (d->ind) { (void)vk_pool_of(d->ind, 20); g_prescan_n++; } break; }
        case OP_MULTI_DRAW: {
            p_multi_draw m; memset(&m, 0, sizeof m); memcpy(&m, a, h.size - 8 < sizeof m ? h.size - 8 : sizeof m);
            if (m.ind && m.max > 0) {
                uint64_t rec = m.prim == DM_PRIM_MESH_TASKS ? 8 : (m.itype < 0 ? 16 : 20);
                uint64_t st = m.stride > 0 ? (uint64_t)m.stride : rec;
                (void)vk_pool_of(m.ind, st * (uint64_t)(m.max - 1) + rec);
                if (m.cnt) (void)vk_pool_of(m.cnt, 4);
                g_prescan_n++;
            }
            break; }
        default: break;
        }
        p += h.size;
    }
}
int g_ss_on = -1; uint64_t g_ss_ns[64], g_ss_n[64];
static uint64_t g_ss_t; static int g_ss_op = -1;
static inline void ss_mark(int op) { uint64_t t = tick(); if (g_ss_op >= 0) g_ss_ns[g_ss_op] += t - g_ss_t; g_ss_t = t; g_ss_op = op; if (op >= 0) g_ss_n[op]++; }
_Static_assert(OP_COUNT_ == 60, "s15: the op names below follow nvn_obj.h");
const char *const g_op_names[64] = {"END", "JUMP", "BEGIN", "CALL", "SIGNAL_EVENT", "REPORT_COUNTER", "COPY_B2B", "UPDATE_UB", "SET_RT", "CLEAR_COLOR", "CLEAR_DS",
    "VIEWPORTS", "SCISSOR", "DEPTH_RANGE", "BIND_PROGRAM", "BIND_STATE", "BIND_VATTR", "BIND_VSTREAM", "BIND_VBUF", "BIND_UBO", "BIND_SSBO", "BIND_TEX", "BIND_SAMP",
    "STENCIL", "POLY_OFFSET", "DRAW", "DRAW_IDX", "DISPATCH", "BARRIER", "SET_TEX_POOL", "SET_SAMP_POOL", "COPY_B2T", "COPY_STRIDE", "BLEND_COLOR", "COPY_T2B",
    "BIND_IMG", "COPY_T2T", "RESET_COUNTER", "CLEAR_TEX", "CLEAR_BUF", "DEPTH_CLAMP", "RENDER_COND", "FENCE_SYNC", "TF_BIND", "TF_STATE", "RAST_DISCARD",
    "VP_SWIZZLE", "BIND_TEX1", "PRIM_RESTART", "BIND_UBO_SMALL", "BIND_VBUF1", "DRAW_TEX", "ALPHA_REF", "PUSH_CONST", "DLSS", "MULTI_DRAW", "PATCH_SIZE",
    "DEPTH_BOUNDS", "SCISSORS", "DEPTH_RANGES", [63] = "list-start"};
void vk_rd_log(double frames) {
    if (g_rdiag <= 0 || frames <= 0) return;
    char buf[1600]; int o = 0;
    for (int i = 0; i < 64 && o < (int)sizeof buf - 48; i++) {
        if (!g_rd_ns[i] && !g_rd_n[i]) continue;
        o += snprintf(buf + o, sizeof buf - (size_t)o, " [%d] %.3f ms/%.1f", i, (double)g_rd_ns[i] / 1e6 / frames, (double)g_rd_n[i] / frames);
    }
    if (o) VKLOG("replaydiag (per frame over %.0f frames):%s", frames, buf);
    vk_rdi_log();
    memset(g_rd_ns, 0, sizeof g_rd_ns); memset(g_rd_n, 0, sizeof g_rd_n);
}
static uint64_t skip_ops(void) {
    static uint64_t skip = ~0ull;
    if (skip == ~0ull) {
        skip = 0;
        const char *e = getenv("DM_VK_SKIP_OPS");
        for (const char *q = e; q && *q;) { char *n; long v = strtol(q, &n, 10); if (n == q) break; if (v > 0 && v < 64) skip |= 1ull << v; q = *n ? n + 1 : n; }
    }
    return skip;
}
// occ-s3fast: resolve planner for top-level command lists
#define O3P_OPP (S45_B(OP_SET_RT) | S45_B(OP_COPY_B2B) | S45_B(OP_CLEAR_BUF) | S45_B(OP_COPY_B2T) | S45_B(OP_COPY_T2B) | S45_B(OP_COPY_T2T) | S45_B(OP_CLEAR_TEX) | S45_B(OP_DISPATCH))
enum { O3P_NH = 8192 };
static uint16_t g_o3p_pgl[O3P_NH / 2];
typedef struct { uint64_t ser, need; } o3p_need;
static struct {
    o3p_need *n; uint32_t nn, capn, ni; uint64_t *o; uint32_t no, capo, oi;
    int on; uint64_t ser, rs0, rs; const uint8_t *prt; uint32_t prt_n;
    struct { uint64_t a, rs; uint32_t gen; } h[O3P_NH]; struct { uint64_t pg, rs; uint32_t gen; } pgh[O3P_NH]; uint32_t gen, nh, npg;
    uint64_t lists, off, needs, opps, mism, want, keep, nolist;
} g_o3p;
static int o3p_grow(void **p, uint32_t *cap, uint32_t n, size_t el) { if (n < *cap) return 1; const uint32_t c = *cap ? 2 * *cap : 1024; void *q = realloc(*p, (size_t)c * el); if (!q) return 0; *p = q; *cap = c; return 1; }
static void o3p_report(uint64_t a) {
    if (dm_sdk_ounce() && a && !vk_pool_of(a, 16)) { uint64_t av = 0, pa = nvn_vpool_phys(a, &av); if (pa && av >= 16) a = pa; }
    const uint64_t rs = g_o3p.rs++;
    uint32_t i = (uint32_t)((a >> 4) * 0x9E3779B97F4A7C15ull >> 51) & (O3P_NH - 1);
    for (uint32_t k = 0; k < O3P_NH; k++, i = (i + 1) & (O3P_NH - 1)) { if (g_o3p.h[i].gen != g_o3p.gen) { if (g_o3p.nh * 2 >= O3P_NH) { g_o3p.on = 0; return; } g_o3p.h[i].gen = g_o3p.gen; g_o3p.h[i].a = a; g_o3p.nh++; break; } if (g_o3p.h[i].a == a) break; }
    g_o3p.h[i].rs = rs;
    const uint64_t pg = a >> 12; uint32_t j = (uint32_t)(pg * 0x9E3779B97F4A7C15ull >> 51) & (O3P_NH - 1);
    for (uint32_t k = 0; k < O3P_NH; k++, j = (j + 1) & (O3P_NH - 1)) { if (g_o3p.pgh[j].gen != g_o3p.gen) { if (g_o3p.npg * 2 >= O3P_NH) { g_o3p.on = 0; return; } g_o3p.pgh[j].gen = g_o3p.gen; g_o3p.pgh[j].pg = pg; g_o3p_pgl[g_o3p.npg] = (uint16_t)j; g_o3p.npg++; break; } if (g_o3p.pgh[j].pg == pg) break; }
    g_o3p.pgh[j].rs = rs;
}
static int o3p_word(uint64_t a, uint64_t *rs) {
    uint32_t i = (uint32_t)((a >> 4) * 0x9E3779B97F4A7C15ull >> 51) & (O3P_NH - 1);
    for (uint32_t k = 0; k < O3P_NH; k++, i = (i + 1) & (O3P_NH - 1)) { if (g_o3p.h[i].gen != g_o3p.gen) break; if (g_o3p.h[i].a == a) { *rs = g_o3p.h[i].rs; return 1; } }
    const rc_occ_t *e = rc_occ_find(a);
    if (e && !e->timestamp && e->rs) { *rs = e->rs - 1; return 1; }
    return 0;
}
static void o3p_need_at(uint64_t need) { if (!o3p_grow((void **)&g_o3p.n, &g_o3p.capn, g_o3p.nn, sizeof *g_o3p.n)) { g_o3p.on = 0; return; } g_o3p.n[g_o3p.nn++] = (o3p_need){g_o3p.ser, need}; g_o3p.needs++; }
static void o3p_reader(uint64_t a, uint64_t n) {
    if (!n) return;
    uint64_t best = 0; int hit = 0; const uint64_t p0 = a >> 12, p1 = (a + n - 1) >> 12;
    for (uint64_t pg = p0; pg <= p1 && pg - p0 < 64; pg++) { uint32_t j = (uint32_t)(pg * 0x9E3779B97F4A7C15ull >> 51) & (O3P_NH - 1);
        for (uint32_t k = 0; k < O3P_NH; k++, j = (j + 1) & (O3P_NH - 1)) { if (g_o3p.pgh[j].gen != g_o3p.gen) break; if (g_o3p.pgh[j].pg == pg) { if (!hit || g_o3p.pgh[j].rs > best) best = g_o3p.pgh[j].rs; hit = 1; break; } } }
    if (p1 - p0 >= 64) for (uint32_t q = 0; q < g_o3p.npg; q++) { const uint32_t j = g_o3p_pgl[q]; if (g_o3p.pgh[j].gen == g_o3p.gen && g_o3p.pgh[j].pg >= p0 && g_o3p.pgh[j].pg <= p1) { if (!hit || g_o3p.pgh[j].rs > best) best = g_o3p.pgh[j].rs; hit = 1; } }
    if (!hit && g_o3p.rs0 && vk_occ2_unres_in(a, n)) { best = g_o3p.rs0 - 1; hit = 1; }
    if (hit) o3p_need_at(best);
}
// Control flow belongs to the walker. A failed plan must never cut short
// indirect argument imports, even for nested command lists.
static inline void o3p_visit(const uint8_t *a, op_hdr h) {
    if (!g_o3p.on) return;
    if (h.op < 64 && (O3P_OPP >> h.op & 1)) {
        int opp = 1;
        if (h.op == OP_SET_RT) { opp = !(g_o3p.prt && g_o3p.prt_n == h.size - 8 && !memcmp(g_o3p.prt, a, h.size - 8)); g_o3p.prt = a; g_o3p.prt_n = h.size - 8; }
        if (opp && (!g_o3p.no || g_o3p.o[g_o3p.no - 1] != g_o3p.ser)) { if (!o3p_grow((void **)&g_o3p.o, &g_o3p.capo, g_o3p.no, sizeof *g_o3p.o)) { g_o3p.on = 0; return; } g_o3p.o[g_o3p.no++] = g_o3p.ser; g_o3p.opps++; } }
    switch (h.op) {
    case OP_DRAW: case OP_DRAW_IDX: case OP_MULTI_DRAW: case OP_DRAW_TEX: g_o3p.ser++; break;
    case OP_REPORT_COUNTER: { uint64_t t, ad; memcpy(&t, a, 8); memcpy(&ad, a + 8, 8); if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) o3p_report(ad); break; }
    case OP_RENDER_COND: { const p_render_cond *rc = (const p_render_cond *)a; uint64_t rx = 0, ry = 0;
        if (g_occ2 < 3 || rc->mode >= 2) break;
        const int hx = o3p_word(rc->addr, &rx), hy = o3p_word(rc->addr + 16, &ry);
        if (hx || hy) o3p_need_at(hx && hy ? (rx > ry ? rx : ry) : hx ? rx : ry);
        break; }
    case OP_COPY_B2B: { uint64_t s_, n; memcpy(&s_, a, 8); memcpy(&n, a + 16, 8); o3p_reader(s_, n); break; }
    case OP_BIND_UBO: case OP_BIND_UBO_SMALL: case OP_BIND_SSBO: { p_bind_buf tb; const p_bind_buf *b = h.op == OP_BIND_SSBO ? (const p_bind_buf *)a : bind_buf_rec(h.op, a, &tb);
        if ((h.op == OP_BIND_UBO || h.op == OP_BIND_SSBO) && (b->stage & BIND_BUF_DEFER)) {
            uint64_t src_a = b->addr; const int cnt = (b->index >> 8) & 0xff;
            if (src_a && cnt > 0 && cnt <= 16 && !vk_pool_of(src_a, 16u * (uint64_t)cnt) && dm_sdk_ounce()) {
                uint64_t av = 0, pa = nvn_vpool_phys(src_a, &av);
                if (pa && av >= 16u * (uint64_t)cnt) src_a = pa;
            }
            const NVNbufferRange *rg = (const NVNbufferRange *)(uintptr_t)src_a;
            if (rg) for (int k = 0; k < cnt && k < 16; k++) o3p_reader(rg[k].address, rg[k].size);
        } else o3p_reader(b->addr, b->size);
        break; }
    default: break;
    }
}
static void o3p_walk(const uint8_t *p, int depth, uint64_t skip) {
    for (int guard = 0; guard < 1 << 22 && g_o3p.on; guard++) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) return;
        if (h.op < 64 && h.op > 3 && (skip >> h.op & 1)) { p += h.size; continue; }
        const uint8_t *a = p + 8;
        switch (h.op) {
        case OP_END: return;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!dm_nvn_jump_ok(t)) return; p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (depth < 8 && dm_nvn_call_check((const void *)(uintptr_t)t)) o3p_walk((const uint8_t *)(uintptr_t)t, depth + 1, skip); break; }
        default: o3p_visit(a, h); break;
        }
        p += h.size;
    }
}
static void o3p_list(const uint8_t *p, int fused) {
    g_o3p.lists++;
    if (!++g_o3p.gen) { memset(g_o3p.h, 0, sizeof g_o3p.h); memset(g_o3p.pgh, 0, sizeof g_o3p.pgh); g_o3p.gen = 1; }
    g_o3p.nh = g_o3p.npg = 0; g_o3p.nn = g_o3p.no = g_o3p.ni = g_o3p.oi = 0; g_o3p.prt = NULL; g_o3p.prt_n = 0;
    g_o3p.ser = g_oser; g_o3p.rs0 = g_o3p.rs = vk_occ2_rseq(); g_o3p.on = 1;
    if (fused) ind_prescan(p, 0, 1);
    else o3p_walk(p, 0, skip_ops());
    if (!g_o3p.on) { g_o3p.off++; return; }
    g_o3p.on = 2;
    if (!S.pass_open) vk_occ2_opp();
}
static void o3p_end(void) {
    if (g_o3p.on == 2 && (g_oser != g_o3p.ser || vk_occ2_rseq() != g_o3p.rs)) g_o3p.mism++;
    g_o3p.on = 0;
}
int vk_o3p_want(uint64_t ser, uint64_t plo, uint64_t phi) {
    if (g_o3p.on != 2) { g_o3p.nolist++; return 1; }
    while (g_o3p.ni < g_o3p.nn && g_o3p.n[g_o3p.ni].ser < ser) g_o3p.ni++;
    uint32_t j = g_o3p.ni; while (j < g_o3p.nn && !(g_o3p.n[j].need >= plo && g_o3p.n[j].need < phi)) j++;
    if (j == g_o3p.nn) { g_o3p.keep++; return 0; }
    while (g_o3p.oi < g_o3p.no && g_o3p.o[g_o3p.oi] <= ser) g_o3p.oi++;
    if (g_o3p.oi < g_o3p.no && g_o3p.o[g_o3p.oi] < g_o3p.n[j].ser) { g_o3p.keep++; return 0; }
    g_o3p.want++; return 1;
}
void vk_o3p_log(double f) {
    VKLOG("occ-s3fast plan: lists %.1f a frame (no plan %llu, walk mismatch %llu), readers %.1f a frame, opps %.1f a frame; resolve now %.1f, keep %.1f, no plan %.1f",
          g_o3p.lists / f, (unsigned long long)g_o3p.off, (unsigned long long)g_o3p.mism, g_o3p.needs / f, g_o3p.opps / f, g_o3p.want / f, g_o3p.keep / f, g_o3p.nolist / f);
    g_o3p.lists = g_o3p.off = g_o3p.mism = g_o3p.needs = g_o3p.opps = g_o3p.want = g_o3p.keep = g_o3p.nolist = 0;
}
static int prescan_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_IND_PRESCAN"); on = !(e && *e == '0'); VKLOG("r127: indirect draw arguments' pool chunks made before each list is replayed: %s", on ? "on (DM_VK_IND_PRESCAN=0 off)" : "off"); } return on; }
void mtl_exec(const uint8_t *p) {   // timed at the top level only (OP_CALL nests)
    static int depth; uint64_t t0 = depth ? 0 : now_ns(); depth++;
#if defined(DM_SNAPRYU)
    if (depth == 1) oot_mesh_begin();
#endif
    if (depth == 1) { g_s45_kgen++; g_s45_list++; prof_tick(); if (g_ss_on > 0) ss_mark(63);
        const int scan = prescan_on();
        int fused = 0;
#if defined(DM_SNAPRYU)
        // OoT traverses over 2,500 nested lists twice per final submission.
        // Fuse only when both passes would visit the same records.
        fused = scan && g_occ2 >= 2 && nvnh_oot_gpu_active() && vk_eden_mode() && !skip_ops();
#endif
        if (scan && !fused) ind_prescan(p, 0, 0);
        ind_args_window();
        if (g_occ2 >= 2) o3p_list(p, fused);
    }
    exec_ops(p);
#if defined(DM_SNAPRYU)
    if (depth == 1 && vk_oot_stage_flush) vk_oot_stage_flush(vk_cmd_peek());
    if (depth == 1 && oot_mesh.enabled) oot_mesh_drop();
#endif
    if (!--depth) { if (g_occ2 >= 2) o3p_end(); g_xo_op = 63; /* s64a: what ends a pass from here on is the submission's end */ g_vkst.ns_exec += now_ns() - t0; if (g_ss_on > 0) ss_mark(-1); }   // s15
}
static op_hdr g_rec_prev_h; static const uint8_t *g_rec_jump_from, *g_rec_jump_to;
static void bad_record(const uint8_t *p, op_hdr h) {
    static int n; if (n++ >= 8 && n % 1000) return;
    char hx[3 * 64 + 1]; const uint8_t *q = p - 32 >= g_rec_prev && g_rec_prev ? p - 32 : p; int o = 0;
    for (int i = 0; i < 64 && o < (int)sizeof hx - 3; i++) o += snprintf(hx + o, sizeof hx - (size_t)o, "%02x%s", q[i], q + i + 1 == p ? "|" : " ");
    VKLOG("[RED] bad record at %p (op %u size %u, %d so far): list abandoned; record before at %p op %u size %u; last jump %p -> %p; bytes from %p: %s",
          (const void *)p, h.op, h.size, n, (const void *)g_rec_prev, g_rec_prev_h.op, g_rec_prev_h.size, (const void *)g_rec_jump_from, (const void *)g_rec_jump_to, (const void *)q, hx);
    dm_nvn_bad_record_where(p, g_rec_jump_from, g_rec_jump_to);
}
#define S64_ALLOW (S45_B(OP_DRAW) | S45_B(OP_DRAW_IDX) | S45_B(OP_MULTI_DRAW) | S45_B(OP_SET_RT) | S45_B(OP_BARRIER) | S45_B(OP_BEGIN) | S45_B(OP_JUMP) | S45_B(OP_CALL) | S45_B(OP_UPDATE_UB) | S45_B(OP_VIEWPORTS) | S45_B(OP_SCISSOR) | S45_B(OP_SCISSORS) | S45_B(OP_DEPTH_RANGE) | S45_B(OP_DEPTH_RANGES) | S45_B(OP_BIND_PROGRAM) | S45_B(OP_BIND_STATE) | S45_B(OP_BIND_VATTR) | S45_B(OP_BIND_VSTREAM) | S45_B(OP_BIND_VBUF) | S45_B(OP_BIND_VBUF1) | S45_B(OP_BIND_UBO) | S45_B(OP_BIND_UBO_SMALL) | S45_B(OP_BIND_SSBO) | S45_B(OP_BIND_TEX) | S45_B(OP_BIND_TEX1) | S45_B(OP_BIND_SAMP) | S45_B(OP_BIND_IMG) | S45_B(OP_STENCIL) | S45_B(OP_POLY_OFFSET) | S45_B(OP_BLEND_COLOR) | S45_B(OP_ALPHA_REF) | S45_B(OP_PUSH_CONST) | S45_B(OP_DEPTH_CLAMP) | S45_B(OP_RAST_DISCARD) | S45_B(OP_PRIM_RESTART) | S45_B(OP_PATCH_SIZE) | S45_B(OP_DEPTH_BOUNDS) | S45_B(OP_VP_SWIZZLE) | S45_B(OP_COPY_STRIDE) | S45_B(OP_SET_TEX_POOL) | S45_B(OP_SET_SAMP_POOL))
#define FB_KEEP (S64_ALLOW | S45_B(OP_REPORT_COUNTER) | S45_B(OP_RESET_COUNTER) | S45_B(OP_SIGNAL_EVENT) | S45_B(OP_FENCE_SYNC) | S45_B(OP_RENDER_COND))
static void exec_ops(const uint8_t *p) {
    const uint64_t ksafe = S45_KSAFE | (sw2_perf_on() ? S45_B(OP_BIND_PROGRAM) : 0ull);
    const uint64_t cache_allow = S64_ALLOW | S45_B(OP_REPORT_COUNTER) | S45_B(OP_RESET_COUNTER) | S45_B(OP_RENDER_COND) | S45_B(OP_CLEAR_COLOR) | S45_B(OP_CLEAR_DS);
    int full_barrier_current = 0;
    for (;;) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || h.size > (1u << 20)) { bad_record(p, h); return; }
        g_rec_prev = p; g_rec_prev_h = h;
#if defined(DM_SNAPRYU)
        // Keep an atomic window only through binding/state changes and
        // dispatch barriers. No draw or unrelated GPU command inherits it.
        if (vk_oot_stage_flush) {
            switch (h.op) {
            case OP_DISPATCH: case OP_BARRIER: case OP_BIND_PROGRAM: case OP_BIND_SSBO:
            case OP_BIND_UBO: case OP_BIND_UBO_SMALL: case OP_BIND_TEX: case OP_BIND_TEX1:
            case OP_BIND_IMG: case OP_BIND_SAMP: case OP_BEGIN: case OP_JUMP:
            case OP_PUSH_CONST: case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: break;
            default: vk_oot_stage_flush(vk_cmd_peek()); break;
            }
        }
        if (oot_mesh.enabled && oot_mesh.planned) oot_mesh_replay(p, h);
#endif
        if (g_ss_on > 0) ss_mark(h.op);   // s15
        if (g_oplog_seg) { g_oplog_cnt[h.op]++; if (g_rc_skip && (h.op == OP_DRAW || h.op == OP_DRAW_IDX || h.op == OP_MULTI_DRAW)) g_oplog_rcskip++; }   // r81 DM_VK_OPLOG
        if (h.op < 64) g_sub_ops[h.op]++;
        const uint64_t skip = skip_ops();
        if (h.op < 64 && h.op > 3 && (skip >> h.op & 1)) { p += h.size; continue; }
        const uint8_t *a = p + 8;
        g_xo_next = p + h.size; g_xo_op = h.op; if (!(ksafe >> h.op & 1)) g_s45_kgen++;
        const uint64_t allow = g_s64_pend == 2 ? cache_allow : S64_ALLOW;
        if (g_s64_pend && !(allow >> h.op & 1)) { g_s64_opend++; vk_end_pass(); }
        if (g_occ2 >= 2 && h.op < 64 && (O3P_OPP >> h.op & 1) && S.pass_open == 0) vk_occ2_opp();
        if (full_barrier_current && h.op != OP_BARRIER && !(FB_KEEP >> h.op & 1)) full_barrier_current = 0;
        if (h.op == OP_DRAW || h.op == OP_DRAW_IDX || h.op == OP_MULTI_DRAW || h.op == OP_CLEAR_COLOR || h.op == OP_CLEAR_DS) full_barrier_current = 0;
        switch (h.op) {
        case OP_END: return;
        case OP_BEGIN: {
            if (h.size >= 32) {
                typedef struct { uint32_t magic, stage, index, pad; uint64_t ref; } p_usnp;
                const p_usnp *m = (const p_usnp *)a;
                if (m->magic == 0x504e5355u && m->stage < 6 && m->index < 16 && S.ubo_snap[m->stage][m->index] != m->ref) {
                    S.ubo_snap[m->stage][m->index] = m->ref;
                    g_ubo_gen[m->stage]++;
                }
            }
            break; }
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); g_rec_jump_from = p; g_rec_jump_to = t; if (!dm_nvn_jump_ok(t)) return; p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (dm_nvn_call_check((const void *)(uintptr_t)t)) exec_ops((const uint8_t *)(uintptr_t)t);
            break; }
        case OP_SIGNAL_EVENT: { volatile uint32_t *val; uint32_t m, v; memcpy(&val, a, 8); memcpy(&m, a + 8, 4); memcpy(&v, a + 12, 4); mtl_sub_event(val, m, v); break; }
        case OP_REPORT_COUNTER: { uint64_t t, ad; memcpy(&t, a, 8); memcpy(&ad, a + 8, 8);
            if (dm_sdk_ounce() && ad && !vk_pool_of(ad, 16)) { uint64_t av = 0, pa = nvn_vpool_phys(ad, &av); if (pa && av >= 16) ad = pa; }
#if defined(DM_SNAPRYU)
            if (oot_mesh.next < oot_mesh.count) oot_mesh_report(ad);
#endif
            cnt_note(1, t, ad);
            if (DM_GAME_RENDER_COND) rc_note(ad, t == 0 || t == 0x10 ? 1 : t == NVN_COUNTER_TYPE_SAMPLES_PASSED ? 2 : 3, g_occ2 >= 3 && t == NVN_COUNTER_TYPE_SAMPLES_PASSED ? 1 + vk_occ2_rseq() : 0);
            if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED && g_occ2 < 2) occ_key_make(ad);
            mtl_sub_counter(ad, (uint32_t)t);
            g_occ_key = g_occ_key2 = 0;
            break; }
        case OP_RESET_COUNTER: { uint64_t t; memcpy(&t, a, 8); cnt_note(0, t, 0); if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) g_occ_draws = 0; vk_oq_reset((uint32_t)t); break; }
        case OP_FENCE_SYNC: { sync_t *s; memcpy(&s, a, 8); if (!g_nvn_fs_skip) { s->fence = g_nvn_fs_ticket; s->fenced = 1; } break; }
        case OP_COPY_B2B: { uint64_t s_, d, n; memcpy(&s_, a, 8); memcpy(&d, a + 8, 8); memcpy(&n, a + 16, 8); mtl_sub_copy(s_, d, n); break; }
        case OP_CLEAR_BUF: { const p_clear_buf *c = (const p_clear_buf *)a; mtl_sub_fill(c->addr, c->size, c->value); break; }
        case OP_UPDATE_UB: { uint64_t d, n; memcpy(&d, a, 8); memcpy(&n, a + 8, 8); vk_sub_update(d, a + 16, n); break; }
        case OP_SET_RT: set_rt((const p_set_rt *)a); break;
        case OP_CLEAR_COLOR: if (!g_rc_skip) clear_color((const p_clear_color *)a); else { g_rc_n[6]++; g_rcd_drop_clear++; } break;
        case OP_CLEAR_DS: if (!g_rc_skip) clear_ds((const p_clear_ds *)a); else { g_rc_n[6]++; g_rcd_drop_clear++; } break;
        case OP_VIEWPORTS: { const p_viewports *v = (const p_viewports *)a;
            for (int i = 0; i < v->n && v->first + i < 16; i++) {
                const int k = v->first + i; if (k < 0) continue;
                memcpy(S.vp[k], v->v[i], 16); S.vp_set |= (uint16_t)(1u << k);
            }
            S.vpm_gen++; break; }
        case OP_SCISSOR: S.sc = *(const p_scissor *)a; S.sc_set = 1; S.sc_m[0] = S.sc; S.sc_m_set |= 1u; S.vpm_gen++; break;
        case OP_SCISSORS: { const p_scissors *sc = (const p_scissors *)a;
            for (int i = 0; i < sc->n && sc->first + i < 16; i++) {
                const int k = sc->first + i; if (k < 0) continue;
                S.sc_m[k] = sc->r[i]; S.sc_m_set |= (uint16_t)(1u << k);
                if (k == 0) { S.sc = sc->r[i]; S.sc_set = 1; }
            }
            S.vpm_gen++; break; }
        case OP_DEPTH_RANGE: { const p_depth_range *d = (const p_depth_range *)a; S.dnear = d->n; S.dfar = d->f; S.dnear_m[0] = d->n; S.dfar_m[0] = d->f; S.dr_m_set |= 1u; S.vpm_gen++; break; }
        case OP_DEPTH_RANGES: { const p_depth_ranges *dr = (const p_depth_ranges *)a;
            for (int i = 0; i < dr->n && dr->first + i < 16; i++) {
                const int k = dr->first + i; if (k < 0) continue;
                S.dnear_m[k] = dr->r[i].n; S.dfar_m[k] = dr->r[i].f; S.dr_m_set |= (uint16_t)(1u << k);
                if (k == 0) { S.dnear = dr->r[i].n; S.dfar = dr->r[i].f; }
            }
            S.vpm_gen++; break; }
        case OP_BIND_PROGRAM: bind_program((const p_bind_program *)a); break;
        case OP_BIND_STATE: { const p_bind_state *s = (const p_bind_state *)a;
            switch (s->kind) {
            case 0: { blend_st b; memcpy(&b, s->bytes, sizeof b); if (b.target < 8) S.blend[b.target] = b; break; }
            case 1: memcpy(&S.color, s->bytes, sizeof S.color); break;
            case 2: memcpy(&S.chmask, s->bytes, sizeof S.chmask); break;
            case 3: memcpy(&S.ms, s->bytes, sizeof S.ms); break;
            case 4: memcpy(&S.poly, s->bytes, sizeof S.poly); break;
            case 5: memcpy(&S.ds, s->bytes, sizeof S.ds); break;
            }
            break; }
        case OP_BIND_VATTR: { const p_bind_vattr *v = (const p_bind_vattr *)a; memset(S.vattr, 0, sizeof S.vattr); for (int i = 0; i < v->n && v->first + i < 16; i++) if (v->first + i >= 0) S.vattr[v->first + i] = v->st[i]; break; }
        case OP_BIND_VSTREAM: { const p_bind_vstream *v = (const p_bind_vstream *)a; for (int i = 0; i < v->n && v->first + i < 16; i++) if (v->first + i >= 0) S.vstream[v->first + i] = v->st[i]; break; }
        case OP_BIND_VBUF: case OP_BIND_VBUF1: { p_bind_vbuf tv; const p_bind_vbuf *v = vbuf_rec(h.op, a, &tv); for (int i = 0; i < v->n && v->first + i < 16; i++) if (v->first + i >= 0) S.vbuf[v->first + i] = v->r[i]; break; }
        case OP_BIND_UBO: case OP_BIND_UBO_SMALL: {
            p_bind_buf tb; const p_bind_buf *b = bind_buf_rec(h.op, a, &tb);
            int st = b->stage & ~BIND_BUF_DEFER; if (st >= 6 && st <= 7) st -= 3;
            if (st < 0 || st >= 6) break;
            if (b->stage & BIND_BUF_DEFER) {
                int first = b->index & 0xff, cnt = (b->index >> 8) & 0xff;
                uint64_t src_a = b->addr;
                if (src_a && cnt > 0 && cnt <= 16) {
                    if (!vk_pool_of(src_a, 16u * (uint64_t)cnt) && dm_sdk_ounce()) {
                        uint64_t av = 0, pa = nvn_vpool_phys(src_a, &av);
                        if (pa && av >= 16u * (uint64_t)cnt) src_a = pa;
                    }
                    NVNbufferRange rg[16]; memcpy(rg, (const void *)(uintptr_t)src_a, sizeof(NVNbufferRange) * (size_t)cnt);
                    for (int i = 0; i < cnt && first + i < 16; i++) {
                        const int slot = first + i;
                        p_bind_buf nb = {st, slot, rg[i].address, rg[i].size};
                        if (g_occ2 >= 2) vk_occ2_bind_read(nb.addr, nb.size);
                        if (g_occdiag || g_occ2 >= 2) vk_occd_read(nb.addr, nb.size, 2);
                        if (S.ubo_snap[st][slot] || memcmp(&S.ubo[st][slot], &nb, sizeof nb)) {
                            S.ubo[st][slot] = nb; S.ubo_snap[st][slot] = 0; g_ubo_gen[st]++;
                        }
                    }
                }
                break;
            }
            if (g_occ2 >= 2) vk_occ2_bind_read(b->addr, b->size);
            if (g_occdiag || g_occ2 >= 2) vk_occd_read(b->addr, b->size, 2);
            if (b->index >= 0 && b->index < 16) {
                p_bind_buf nb = {st, b->index, b->addr, b->size};
                if (S.ubo_snap[st][b->index] || memcmp(&S.ubo[st][b->index], &nb, sizeof nb)) {
                    S.ubo[st][b->index] = nb; S.ubo_snap[st][b->index] = 0; g_ubo_gen[st]++;
                }
            }
            break; }
        case OP_BIND_SSBO: {
            const p_bind_buf *b = (const p_bind_buf *)a;
            int st = b->stage & ~BIND_BUF_DEFER; if (st >= 6 && st <= 7) st -= 3;
            if (st < 0 || st >= 6) break;
            if (b->stage & BIND_BUF_DEFER) {
                int first = b->index & 0xff, cnt = (b->index >> 8) & 0xff;
                uint64_t src_a = b->addr;
                if (src_a && cnt > 0 && cnt <= 16) {
                    if (!vk_pool_of(src_a, 16u * (uint64_t)cnt) && dm_sdk_ounce()) {
                        uint64_t av = 0, pa = nvn_vpool_phys(src_a, &av);
                        if (pa && av >= 16u * (uint64_t)cnt) src_a = pa;
                    }
                    NVNbufferRange rg[16]; memcpy(rg, (const void *)(uintptr_t)src_a, sizeof(NVNbufferRange) * (size_t)cnt);
                    for (int i = 0; i < cnt && first + i < 16; i++) {
                        const int slot = first + i;
                        p_bind_buf nb = {st, slot, rg[i].address, rg[i].size};
                        if (g_occ2 >= 2) vk_occ2_bind_read(nb.addr, nb.size);
                        if (g_occdiag || g_occ2 >= 2) vk_occd_read(nb.addr, nb.size, 3);
                        if (memcmp(&S.ssbo[st][slot], &nb, sizeof nb)) { S.ssbo[st][slot] = nb; g_bind_gen[st]++; }
                    }
                }
                break;
            }
            if (g_occ2 >= 2) vk_occ2_bind_read(b->addr, b->size);
            if (g_occdiag || g_occ2 >= 2) vk_occd_read(b->addr, b->size, 3);
            if (b->index >= 0 && b->index < 16) {
                p_bind_buf nb = {st, b->index, b->addr, b->size};
                if (memcmp(&S.ssbo[st][b->index], &nb, sizeof nb)) { S.ssbo[st][b->index] = nb; g_bind_gen[st]++; }
            }
            break; }
        case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_BIND_TEX1: bind_handles_rec(h.op, a); break;
        case OP_STENCIL: { const p_stencil *s = (const p_stencil *)a;
            for (int f = 0; f < 2; f++) if (s->face & (1 << f)) { if (s->which == 0) S.smask[f] = s->value_mask; else if (s->which == 1) S.swmask[f] = s->mask; else S.sref[f] = s->ref; }
            break; }
        case OP_POLY_OFFSET: S.pofs = *(const p_poly_offset *)a; break;
        case OP_BLEND_COLOR: memcpy(S.blendc, ((const p_blend_color *)a)->rgba, 16); break;
        case OP_ALPHA_REF: S.alpha_ref = ((const p_alpha_ref *)a)->ref; break;   // r56
        case OP_PUSH_CONST: {
            const p_push_const *b = (const p_push_const *)a;
            if ((uint32_t)b->offset + b->size > DMSH_PUSH_SIZE) {
                VKRED_ONCE(90, "push constants past the block: offset %u size %u", b->offset, b->size);
                break;
            }
            if (b->compute) {
                const unsigned cblk = b->block < 2 ? b->block : 0;
                if (!S.push_cs_set[cblk] || memcmp(S.push_cs[cblk] + b->offset, b->data, b->size)) {
                    memcpy(S.push_cs[cblk] + b->offset, b->data, b->size);
                    S.push_cs_set[cblk] = 1;
                    if (cblk == 0) memcpy(S.push[1] + b->offset, b->data, b->size);
                    g_bind_gen[5]++;
                }
            } else {
                const unsigned pblk = b->block < 6 ? b->block : 0;
                if (memcmp(S.push_gfx[pblk] + b->offset, b->data, b->size)) {
                    memcpy(S.push_gfx[pblk] + b->offset, b->data, b->size);
                    if (pblk == 0) memcpy(S.push[0] + b->offset, b->data, b->size);
                    for (int st = 0; st < 5; st++) g_bind_gen[st]++;
                }
            }
            break; }
        case OP_DRAW_TEX: g_oser++; VKRED_ONCE(91, "DrawTexture not replayed yet"); break;
        case OP_DLSS:
            if (h.size >= sizeof(op_hdr) + sizeof(p_dlss)) replay_dlss((const p_dlss *)a);
            else VKRED_ONCE(92, "OP_DLSS truncated parameters");
            break;
        case OP_DEPTH_CLAMP: S.depth_clamp = ((const p_depth_clamp *)a)->on; break;
        case OP_RAST_DISCARD: S.rast_discard = ((const p_rast_discard *)a)->on; break;
        case OP_PRIM_RESTART: S.prim_restart = ((const p_prim_restart *)a)->on; break;
        case OP_PATCH_SIZE: S.patch_n = ((const p_patch_size *)a)->n; break;
        case OP_DEPTH_BOUNDS: { const p_depth_bounds *b = (const p_depth_bounds *)a; S.db_on = b->on; S.db_lo = b->lo; S.db_hi = b->hi; break; }
        case OP_DRAW: {
            g_oser++; g_occ_draws++;
            if (g_rc_skip) { g_rc_n[6]++; g_rcd_drop_draw++; break; }
            p_draw t; const p_draw *d = draw_rec(a, h.size, &t);
            if (d->ind) {
                vk_pool_id_args(d->ind, d->prim == DM_PRIM_MESH_TASKS ? 8 : 16, 0);
                if (rcd_on()) { void vk_pool_kind_note(uint64_t, int); vk_pool_kind_note(d->ind, 0); }
                if (g_ia_on) ind_args_sample(d->ind, 0);
            }
            if (d->mdi_cnt && !d->mdi_i) mdi_scan(p + h.size, OP_DRAW, d->ind, d->mdi_cnt);
            draw(d);
            break; }
        case OP_DRAW_IDX: {
            g_oser++; g_occ_draws++;
            if (g_rc_skip) { g_rc_n[6]++; g_rcd_drop_draw++; break; }
            p_draw_idx t; const p_draw_idx *d = draw_idx_rec(a, h.size, &t);
            if (d->ind) {
                vk_pool_id_args(d->ind, 20, 0);
                if (rcd_on()) { void vk_pool_kind_note(uint64_t, int); vk_pool_kind_note(d->ind, 0); }
                if (g_ia_on) ind_args_sample(d->ind, 1);
            }
            if (d->mdi_cnt && !d->mdi_i) mdi_scan(p + h.size, OP_DRAW_IDX, d->ind, d->mdi_cnt);
            draw_idx(d);
            break; }
        case OP_MULTI_DRAW: {
            g_oser++; g_occ_draws++;
            if (g_rc_skip) { g_rc_n[6]++; g_rcd_drop_draw++; break; }
            p_multi_draw m; memset(&m, 0, sizeof m); memcpy(&m, a, h.size - 8 < sizeof m ? h.size - 8 : sizeof m);
            if (m.max <= 0 || !m.ind) break;
            if (m.prim == DM_PRIM_MESH_TASKS) {
                g_mdi_cnt = m.cnt; g_mdi_n = m.max; g_mdi_stride = m.stride > 0 ? (uint64_t)m.stride : 8;
                p_draw d = {.prim = DM_PRIM_MESH_TASKS, .count = m.max, .instances = 1, .ind = m.ind, .mdi_cnt = m.cnt};
                draw(&d);
                break;
            }
            if (!m.cnt) break;
            if (g_ia_on) {
                uint32_t c = 0; if (vk_pool_of(m.cnt, 4)) { memcpy(&c, (const void *)(uintptr_t)m.cnt, 4); if (c > (uint32_t)m.max) c = (uint32_t)m.max; }
                const uint64_t st = m.stride > 0 ? (uint64_t)m.stride : m.itype < 0 ? 16 : 20; g_ia_mdi++;
                for (uint32_t i = 0; i < c && i < 64; i++) ind_args_sample(m.ind + st * i, m.itype >= 0);
            }
            { static int n; if (n < 4) { n++; VKLOG("r72: multi-draw record: up to %d draws, stride %lld, %s", m.max, (long long)m.stride, m.itype < 0 ? "arrays" : "indexed"); } }
            g_mdi_cnt = m.cnt; g_mdi_n = m.max; g_mdi_stride = m.stride > 0 ? (uint64_t)m.stride : m.itype < 0 ? 16 : 20;
            if (m.itype < 0) { p_draw d = {m.prim, 0, 0, 1, 0, m.ind, m.cnt, 0, 0}; draw(&d); }
            else { p_draw_idx d = {m.prim, m.itype, 0, 0, 0, 1, m.ibuf, m.ind, m.cnt, 0, 0}; draw_idx(&d); }
            break; }
        case OP_DISPATCH: if (!dcond_drop()) dispatch((const p_dispatch *)a); break;
        case OP_BARRIER: {
#if defined(DM_SNAPRYU)
            oot_mesh_drop();
            oot_pass_invalidate();
#endif
            int32_t fl; memcpy(&fl, a, 4);
            if (g_x_listpasses) VKLOG("    barrier %#x", fl);
            g_s64_bar++; g_s64_bar_open += S.pass_open == 1;
            for (int i = 0; i < 32; i++) if ((uint32_t)fl >> i & 1) g_s64_bit[i]++;
            if (g_s64_on && vk_eden_mode() && S.pass_open == 1 && !g_s64_pwrite && !g_tf_in_pass) {
                const int gem_tex_only = g_s64_on == 2 && (sw2_perf_on() ? ((fl & ~0x8024) == 0) : ((fl & ~0x8004) == 0));
                g_s64_pend = gem_tex_only ? 2 : 1;
                g_s64_npend++;
                break;
            }
            if (!S.pass_open && cbar_on() && (vk_bar_mode() & 2) && g_disp_seq == g_bar_seq && g_disp_cb == vk_cmd_peek() && vk_cbar_next_dispatch(p + h.size)) break;
            vk_end_pass();
            if (!full_barrier_current || !sw2_perf_on()) {
                vk_img_barrier_all(vk_cmd());
                full_barrier_current = 1;
            }
            break; }
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: {
            int nvn_dpool_base(const void *pool, int tex); int tex = h.op == OP_SET_TEX_POOL, b = nvn_dpool_base(((const p_set_pool *)a)->pool, tex);
            if (b != (tex ? S.tex_base : S.samp_base)) { static int n; if (n < 6) { n++; VKLOG("r90: %s pool bound with IDs from %d: handles read from uniform buffers take that base (DM_VK_UBO_POOL=0 off)", tex ? "texture" : "sampler", b); } }
            if (tex) S.tex_base = b; else S.samp_base = b;
            break; }
        case OP_COPY_STRIDE: { const p_copy_stride *c = (const p_copy_stride *)a; if (c->image) S.image_stride = c->stride; else S.row_stride = c->stride; break; }
        case OP_COPY_B2T: copy_b2t((const p_copy_b2t *)a, 1); break;
        case OP_COPY_T2B: copy_b2t((const p_copy_b2t *)a, 0); break;
        case OP_COPY_T2T: copy_t2t((const p_copy_t2t *)a); break;
        case OP_CLEAR_TEX: clear_tex((const p_clear_tex *)a); break;
        case OP_RENDER_COND: render_cond((const p_render_cond *)a); if (g_rcg_cb) rcg_settle(); break;
        case OP_TF_BIND: { const p_tf_bind *b = (const p_tf_bind *)a; if (b->index >= 0 && b->index < 4) g_tf[b->index] = *b; break; }
        case OP_TF_STATE: if (!V.has_xfb) VKRED_ONCE(80, "transform feedback: the device has none, its draws write nothing"); tf_state((const p_tf_state *)a); break;
        case OP_VP_SWIZZLE: { const p_vp_swizzle *b = (const p_vp_swizzle *)a; if (b->first >= 0 && b->n > 0 && b->first + b->n <= 16) { memcpy(S.vp_sw[b->first], b->sw, 4 * (size_t)b->n); S.vpm_gen++; } break; }
        default: VKRED_ONCE(82, "unknown record op %u", h.op); break;
        }
        p += h.size;
    }
}
