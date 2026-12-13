// bak116 (12-07, NPARK: TotK FSR4 with history, motion vectors and jitter; replaces bak115's per-frame FSR4 after the
// scaling). With a render-scale mod that draws TotK's scene smaller than its output ("Performance 540p FSR4 (1.4.3)":
// a 960x540 scene under a 1920x1080 output), the game scales the scene itself: its light target (R11G11B10F or
// RGBA16F, drawn with the D32F scene depth) is read by a full-screen draw into an output-sized target with no depth,
// and the HUD is then drawn over that target. Here, as TotK Recomp does with DLSS (runtime/vk_dlaa.c "where DLAA runs",
// evaluate, next_jitter, vk_dlaa_viewport, note_camera, mv_pass, inv4, and vk_exec_draw.c tex_info's
// vk_dlaa_swap_img; MIT License, Copyright (c) 2026 Valiantsin Dzerakh; inv4 below is adapted from it):
//  - the scene: a pass with exactly one colour target (R11G11B10F / RGBA16F) and the D32F depth of its size marks
//    this frame's light target and scene depth (the last one before the scaling wins);
//  - the camera: the 0x940-byte vertex uniform block c4 of the scene draws (rows 3-6 the view-projection, row-major);
//    the reprojection M = prevVP * inverse(VP) is made on the CPU in double precision and handed to FSR4's
//    motion-vector pass (Fsr4Npu::RecordExternalImages, vulkan_fsr4_img_mv.frag: a fragment pass into RG16F);
//  - the jitter: draws with last FSR4 frame's scene depth attached, until the scaling, have their viewport moved by a
//    Halton(2,3) step of 8 (out/in)^2 phases (16..72), which moves on after FSR4 ran; a frame jittered but not
//    resolved stops it for 60 frames. Viewport jitter only: on 1.4.3 recomp moved the jitter into the camera block
//    because TotK's half-size lighting rebuilds view rays from the unjittered camera (screen-space reflections on
//    water flip with the phase); that is not done here (SNAPRYU_FSR4_TOTKUP_JITTER=0 turns the jitter off);
//  - at the first scaling draw (before its pass opens) FSR4 runs on the light target and the depth, history kept,
//    reset on a camera cut, a size change or a missed frame. bak118: in the same frame by default (tu_sync_on: the
//    submission is split after the input passes, waited for, then the NPU and post + RCAS); with SNAPRYU_FSR4_TOTKUP_SYNC=0
//    one frame behind as in bak116 (nvn_shader_bridge.h nvn_eden_fsr4_ext):
//    the picture it returns is the previous frame's, and the previous frame's NPU input is read after this thread
//    waited for that frame's submission (mtl_wait), so the NPU runs synchronously on finished data;
//  - from then to the frame's end, fragment textures that name the light target in passes wider than it sample FSR4's
//    1920x1080 picture instead (tex_desc_for, g_tu_swap_*): the game's own scaling/tonemap draw reads FSR4's picture
//    and the HUD is drawn over it afterwards. Nothing is written over the game's targets.
// Any step that fails keeps the game's own picture for that frame. FSR4 runs only with "AMD FSR 4" as the window
// adapting filter (RunFsr4Totk); a frame FSR4 produced tells the present pass not to upscale again.
// Policy fsr4_totkup (nvnh_policy.c: TotK on), SNAPRYU_FSR4_TOTKUP=0 off. Uses gfx_vk_xtup.inc's helpers (xt_tex,
// xt_is_depth), included before this file; g_tu_swap_* are declared before tex_desc_for.
static struct {
    uint64_t frame;                  // g_tex_frame this state belongs to
    vkimg_t *scene, *depth;          // this frame's light target and scene depth
    xt_tex scene_t, depth_t;
    uint32_t scene_w, scene_h;
    int ended, ran, got;             // this frame: FSR4's point passed (no jitter after), FSR4 recorded, a picture swapped in
    // jitter (tu_viewport)
    const vkimg_t *jdepth;           // the scene depth of the last FSR4 frame: draws with it attached are jittered
    float jx, jy, ux, uy;            // the offset this frame's scene draws take / took, scene pixels (x right, y down)
    int jit_ok, jit_used, hold;
    uint32_t jframe, phases;
    int vp_flip;                     // +1: the scene draws' viewports have negative height (ndc y = +1 at row 0)
    // camera
    uint64_t cam_addr; int cam_seen, depth_m1;
    float cam_vp[16], cam_view[12];  // rows 3-6 (view-projection) and rows 0-2 (view, 3x4) of the scene camera block
    double prev_vp[16]; int prev_ok;
    double prev_pos[3], prev_fwd[3]; // bak117: last frame's camera position and forward axis (recomp vk_fg_camera's cut rule)
    // bak117: the G-buffer (3+ colour targets, D32F depth) seen this frame: its widest width; the light target must be as wide
    uint32_t gbuf_w; const vkimg_t *gbuf_depth;
    int reset_streak; char reset_last[96];
    // bak118: same-frame FSR4 (tu_run): the fence of the part holding this frame's FSR4 input, the last frame finished
    VkFence fence; uint64_t last_fin, same_frame, sync_fail;
    // bak120: the worker mode, every 10 s: frames finished with the worker's NPU output / without it (late or not sent), parts
    // sent with their fence / not sent, this thread's waits for a late worker
    uint64_t ov_npu, ov_late, ov_sent, ov_unsent; double ov_block_ms, ov_block_max;
    // history
    uint64_t last_run, prev_fence;
    uint32_t last_sw, last_sh, last_ow, last_oh;
    // every 10 s
    uint64_t found, runs, pics, kept, cams, nocam, r_cut, r_size, r_cam, r_gap, npu_used, holds, nowait, swaps;
    double wait_ms, npu_ms; uint64_t log_ns;
    char why[160];
} g_tu = {.vp_flip = 1};
static int tu_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("SNAPRYU_FSR4_TOTKUP"); v = !(e && *e == '0') && nvnh_opt(NVNH_OPT_FSR4_TOTKUP) != 0;
        VKLOG("bak116: TotK in-frame FSR4 %s (scene smaller than the output: FSR4 with history, camera motion vectors and jitter at the "
              "game's scaling draw, one frame behind; SNAPRYU_FSR4_TOTKUP=0 off; runs when AMD FSR 4 is the chosen filter)", v ? "on" : "off"); }
    return v;
}
static int tu_jitter_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("SNAPRYU_FSR4_TOTKUP_JITTER"); v = !(e && *e == '0');
        VKLOG("bak116: TotK FSR4 viewport jitter %s (SNAPRYU_FSR4_TOTKUP_JITTER=0 off)", v ? "on" : "off"); }
    return v;
}
// bak120: SNAPRYU_FSR4_TOTKUP_ASYNC (default 1): one frame behind, the NPU on a worker thread (Fsr4Npu stage 3/4). The input
// passes are recorded and their part is sent with a fence (vk_cmd_split_fenced, nothing waited for here); the worker waits for
// it and runs the NPU; the next frame's call finishes that frame with the worker's output (post, RCAS) and records its own
// input. Neither the GPU (it has the rest of the frame and the next) nor this thread waits for the NPU; FSR4's picture is the
// previous frame's (NPARK 12-07: one frame behind measured faster with bak119's 720p mod, 217-280 frames per 10 s against
// 207-218, and looked good). 0: bak118/119's same frame (tu_sync_on): the input's part waited for, the NPU and post in the frame.
static int tu_async_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("SNAPRYU_FSR4_TOTKUP_ASYNC"); v = !(e && *e == '0');
        const char *o = getenv("SNAPRYU_FSR4_TOTKUP_SYNC");
        VKLOG("bak120: TotK FSR4 %s (SNAPRYU_FSR4_TOTKUP_ASYNC=0: the same frame, bak119)%s", v ? "one frame behind with the NPU on a worker thread" : "in the same frame: the submission is split after its input passes and waited for",
              o && *o ? " (SNAPRYU_FSR4_TOTKUP_SYNC is no longer read)" : ""); }
    return v;
}
static int tu_sync_on(void) { return !tu_async_on(); }
static void tu_why(const char *w) { if (strcmp(w, g_tu.why)) { snprintf(g_tu.why, sizeof g_tu.why, "%s", w); VKLOG("bak116: %s", w); } }
static void tu_report(void) {
    const uint64_t ns = now_ns();
    if (ns - g_tu.log_ns < 10000000000ull) return;
    g_tu.log_ns = ns;
    VKLOG("bak117: TotK FSR4 last 10 s: scaling draws found %llu, FSR4 runs %llu (pictures %llu, NPU used %llu, input not waitable %llu), "
          "game's own kept %llu, textures swapped (total) %llu; camera found %llu / not %llu; jitter %s phase %u/%u (%+.3f %+.3f), holds %llu; "
          "history resets: cut %llu, size %llu, no camera %llu, missed frame %llu; wait avg %.2f ms, NPU avg %.2f ms; same frame %llu, "
          "fell back %llu; worker: NPU %llu, late %llu, parts sent %llu / not %llu, blocked avg %.2f ms max %.2f ms; scene %ux%u (%s)",
          (unsigned long long)g_tu.found, (unsigned long long)g_tu.runs, (unsigned long long)g_tu.pics, (unsigned long long)g_tu.npu_used,
          (unsigned long long)g_tu.nowait, (unsigned long long)g_tu.kept, (unsigned long long)g_tu.swaps, (unsigned long long)g_tu.cams,
          (unsigned long long)g_tu.nocam, g_tu.jit_ok ? "on" : "off", g_tu.phases ? g_tu.jframe % g_tu.phases : 0, g_tu.phases, g_tu.jx, g_tu.jy,
          (unsigned long long)g_tu.holds, (unsigned long long)g_tu.r_cut, (unsigned long long)g_tu.r_size, (unsigned long long)g_tu.r_cam,
          (unsigned long long)g_tu.r_gap, g_tu.runs ? g_tu.wait_ms / (double)g_tu.runs : 0.0, g_tu.npu_used ? g_tu.npu_ms / (double)g_tu.npu_used : 0.0,
          (unsigned long long)g_tu.same_frame, (unsigned long long)g_tu.sync_fail, (unsigned long long)g_tu.ov_npu, (unsigned long long)g_tu.ov_late,
          (unsigned long long)g_tu.ov_sent, (unsigned long long)g_tu.ov_unsent, g_tu.runs ? g_tu.ov_block_ms / (double)g_tu.runs : 0.0, g_tu.ov_block_max,
          g_tu.scene_w, g_tu.scene_h, g_tu.why[0] ? g_tu.why : "-");
    g_tu.found = g_tu.runs = g_tu.pics = g_tu.kept = g_tu.cams = g_tu.nocam = g_tu.r_cut = g_tu.r_size = g_tu.r_cam = g_tu.r_gap = 0;
    g_tu.npu_used = g_tu.holds = g_tu.nowait = g_tu.swaps = 0; g_tu.wait_ms = g_tu.npu_ms = 0; g_tu.same_frame = g_tu.sync_fail = 0;
    g_tu.ov_npu = g_tu.ov_late = g_tu.ov_sent = g_tu.ov_unsent = 0; g_tu.ov_block_ms = g_tu.ov_block_max = 0;
}
static float tu_halton(uint32_t i, uint32_t b) { float f = 1, r = 0; for (; i; i /= b) f /= (float)b, r += f * (float)(i % b); return r; }
// the next frame's offset, right after FSR4 ran (recomp next_jitter)
static void tu_next_jitter(uint32_t w, uint32_t ow) {
    const double r = w ? (double)ow / w : 1.0;
    uint32_t n = (uint32_t)ceil(8.0 * r * r - 1e-6); if (n < 16) n = 16; if (n > 72) n = 72;
    if (n != g_tu.phases) { g_tu.phases = n; VKLOG("bak116: jitter sequence %u phases (scene %u wide, output %u)", n, w, ow); }
    const uint32_t i = g_tu.jframe++ % n + 1;
    g_tu.jx = tu_halton(i, 2) - 0.5f; g_tu.jy = tu_halton(i, 3) - 0.5f;
    const int ok = !g_tu.hold && tu_jitter_on();
    if (ok != g_tu.jit_ok) VKLOG("bak116: jitter %s", ok ? "on" : g_tu.hold ? "held (a jittered frame was not resolved)" : "off");
    g_tu.jit_ok = ok;
}
// set_dynamic, viewport 0 of a draw in the open pass: the scene draws' offset (recomp vk_dlaa_viewport)
static void tu_viewport(VkViewport *vp) {
    if (!tu_on() || g_tu.frame != g_tex_frame || g_tu.ended || !S.rt_has_dep) return;
    vkimg_t *dp = vk_tex_peek(&S.rt_dep);
    if (!dp || (dp != g_tu.jdepth && dp != g_tu.depth)) return;
    g_tu.vp_flip = vp->height < 0 ? 1 : -1;
    if (!g_tu.jit_ok || dp != g_tu.jdepth) return;
    vp->x += g_tu.jx; vp->y += g_tu.jy;
    g_tu.ux = g_tu.jx; g_tu.uy = g_tu.jy; g_tu.jit_used = 1;
}
// a frame's end (the first draw of the next): the jitter stops for 60 frames after one jittered but not resolved
static void tu_frame_end(void) {
    if (g_tu.jit_used && !g_tu.ran) { g_tu.hold = 60; g_tu.holds++; tu_why("a jittered frame was not resolved by FSR4: jitter held for 60 frames"); }
    else if (g_tu.hold) g_tu.hold--;
    if (!g_tu.ran) g_tu.jit_ok = 0;
    g_tu.scene = g_tu.depth = NULL; g_tu.ended = g_tu.ran = g_tu.got = g_tu.jit_used = g_tu.cam_seen = 0; g_tu.ux = g_tu.uy = 0;
    g_tu.gbuf_w = 0; g_tu.gbuf_depth = NULL;
    if (g_tu_swap_im) __atomic_fetch_add(&g_tex_gen, 1, __ATOMIC_RELEASE);   // descriptor memos (also the Eden lane's) built with the swap go
    g_tu_swap_im = NULL; g_tu_swap_view = VK_NULL_HANDLE;
}
// 4x4 inverse in double precision, Gauss-Jordan with partial pivoting (TotK Recomp runtime/vk_dlaa.c inv4, MIT)
static int tu_inv4(const double m[16], double o[16]) {
    double a[4][8];
    for (int r = 0; r < 4; r++) for (int k = 0; k < 8; k++) a[r][k] = k < 4 ? m[r * 4 + k] : (k - 4 == r);
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++) if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-300) return 0;
        for (int k = 0; k < 8; k++) { double t = a[col][k]; a[col][k] = a[piv][k]; a[piv][k] = t; }
        const double d = a[col][col];
        for (int k = 0; k < 8; k++) a[col][k] /= d;
        for (int r = 0; r < 4; r++) if (r != col) { const double f = a[r][col]; for (int k = 0; k < 8; k++) a[r][k] -= f * a[col][k]; }
    }
    for (int r = 0; r < 4; r++) for (int k = 0; k < 4; k++) o[r * 4 + k] = a[r][k + 4];
    return 1;
}
// bak117: every history reset is logged with its reason and values; a run of the same reason on consecutive frames (a menu
// without a camera, say) is logged at its first frame, then every 60th with the count
static void tu_reset_log(const char *reason, const char *values) {
    if (!strcmp(reason, g_tu.reset_last)) g_tu.reset_streak++;
    else { g_tu.reset_streak = 1; snprintf(g_tu.reset_last, sizeof g_tu.reset_last, "%s", reason); }
    if (g_tu.reset_streak == 1 || g_tu.reset_streak % 60 == 0)
        VKLOG("bak117: history reset: %s (%s)%s", reason, values, g_tu.reset_streak > 1 ? " [repeated]" : "");
    if (g_tu.reset_streak > 1 && g_tu.reset_streak % 60 == 0) VKLOG("bak117:   ... %d frames in a row", g_tu.reset_streak);
}
static void tu_reset_none(void) { g_tu.reset_streak = 0; g_tu.reset_last[0] = 0; }
// M = prevVP * inverse(VP); 0: no camera motion this frame (first frame, no camera, a cut). bak117: the cut is recomp's
// (runtime/vk_fg.cpp vk_fg_camera): the camera position (from the view rows 0-2) jumped over 10 m, or its forward axis
// turned over ~35 degrees (dot < 0.82), in a frame. bak116's rule (five screen points moving over half the screen through
// M) fired 30+ times in two minutes (00:58 log), with the camera read from the half-size effects passes.
static int tu_camera(float out[16]) {
    char v[128];
    if (!g_tu.cam_seen) { g_tu.nocam++; g_tu.prev_ok = 0; g_tu.r_cam++; tu_reset_log("no scene camera block (c4, 0x940 bytes) this frame", "-"); return 0; }
    g_tu.cams++;
    double cur[16], ci[16], m[16], pos[3], fwd[3];
    for (int i = 0; i < 16; i++) cur[i] = g_tu.cam_vp[i];
    const float *r0 = g_tu.cam_view, *r1 = g_tu.cam_view + 4, *r2 = g_tu.cam_view + 8;
    for (int k = 0; k < 3; k++) { fwd[k] = -r2[k]; pos[k] = -(r0[k] * r0[3] + r1[k] * r1[3] + r2[k] * r2[3]); }
    int ok = 0;
    if (!g_tu.prev_ok) { g_tu.r_cam++; tu_reset_log("no previous camera", "first frame or the last had none"); }
    else if (!tu_inv4(cur, ci)) { g_tu.r_cam++; tu_reset_log("view-projection not invertible", "-"); }
    else {
        double dp = 0, dot = 0;
        for (int k = 0; k < 3; k++) dp += (pos[k] - g_tu.prev_pos[k]) * (pos[k] - g_tu.prev_pos[k]), dot += fwd[k] * g_tu.prev_fwd[k];
        if (dp > 100.0 || dot < 0.82) {
            g_tu.r_cut++;
            snprintf(v, sizeof v, "moved %.2f m, forward dot %.3f; camera at %.1f %.1f %.1f", sqrt(dp), dot, pos[0], pos[1], pos[2]);
            tu_reset_log("camera cut (over 10 m or ~35 degrees in a frame)", v);
        } else {
            for (int r = 0; r < 4; r++) for (int k = 0; k < 4; k++) { double x = 0; for (int j = 0; j < 4; j++) x += g_tu.prev_vp[r * 4 + j] * ci[j * 4 + k]; m[r * 4 + k] = x; }
            ok = 1;
            for (int i = 0; i < 16; i++) if (!isfinite(m[i])) ok = 0;
            if (!ok) { g_tu.r_cam++; tu_reset_log("reprojection not finite", "-"); }
        }
    }
    memcpy(g_tu.prev_vp, cur, sizeof cur); memcpy(g_tu.prev_pos, pos, sizeof pos); memcpy(g_tu.prev_fwd, fwd, sizeof fwd); g_tu.prev_ok = 1;
    if (!ok) return 0;
    for (int i = 0; i < 16; i++) out[i] = (float)m[i];
    return 1;
}
static int tu_samples_scene(void) {
    for (int s = 0; s < 32; s++) {
        const uint64_t h = c2_handle(1, 0x20 + 8 * s); if (!h) continue;
        const tex_t *t = NULL; const view_t *v = NULL;
        if (vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t && vk_tex_peek(t) == g_tu.scene) return 1;
    }
    return 0;
}
// FSR4 at the first scaling draw (the replay thread, before its pass opens)
static void tu_run(uint32_t ow, uint32_t oh) {
    g_tu.ended = 1;
    if (S.pass_open) vk_end_pass_land();
    vkimg_t *cim = NULL, *dim = NULL;
    const VkImageView cview = vk_tex_view(&g_tu.scene_t.t, g_tu.scene_t.has_v ? &g_tu.scene_t.v : NULL, 1, 0, VK_VIEW_SAMPLED, &cim);
    const VkImageView dview = vk_tex_view(&g_tu.depth_t.t, g_tu.depth_t.has_v ? &g_tu.depth_t.v : NULL, 1, 0, VK_VIEW_SAMPLED, &dim);
    if (!cview || !dview || cim != g_tu.scene || dim != g_tu.depth || !(dim->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        g_tu.kept++; tu_why("no view of the light target or the scene depth: the game's picture kept"); return; }
    const uint64_t frame = g_tex_frame;
    nvn_eden_fsr4_ext p; memset(&p, 0, sizeof p);
    // the history: the previous frame ran at the same sizes
    const int same = g_tu.last_sw == cim->w && g_tu.last_sh == cim->h && g_tu.last_ow == ow && g_tu.last_oh == oh;
    const int gap = g_tu.last_run + 1 != frame;
    const int sync = tu_sync_on();
    p.prev_valid = same && !gap && (!sync || g_tu.last_fin + 1 == frame);   // bak118: same frame: last frame's history was finished
    char rv[128];
    if (!same && g_tu.last_run) {
        g_tu.r_size++; snprintf(rv, sizeof rv, "scene %ux%u -> %ux%u, output %ux%u -> %ux%u", g_tu.last_sw, g_tu.last_sh, cim->w, cim->h, g_tu.last_ow, g_tu.last_oh, ow, oh);
        tu_reset_log("size changed", rv);
    } else if (gap && g_tu.last_run) {
        g_tu.r_gap++; snprintf(rv, sizeof rv, "last FSR4 frame %llu, this %llu", (unsigned long long)g_tu.last_run, (unsigned long long)frame);
        tu_reset_log("frame(s) without FSR4 since the last", rv);
    }
    p.mv_ok = tu_camera(p.mv_m);
    p.reset = !p.prev_valid || !p.mv_ok;
    if (!p.reset) tu_reset_none();
    // bak120: one frame behind, the previous frame's NPU output comes from the worker (Fsr4Npu stage 3): nothing waited for here
    VkCommandBuffer cb = vk_cmd();
    const uint64_t lu = mtl_last_fence() + 1;
    cim->last_use = dim->last_use = lu;
    vk_img_barrier_all(cb);
    p.cmdbuf = (void *)cb;
    p.color_view = (void *)cview; p.color_w = cim->w; p.color_h = cim->h;
    p.depth_view = (void *)dview;
    p.out_w = ow; p.out_h = oh;
    p.flip_y = (float)g_tu.vp_flip;
    p.depth_m1 = (float)g_tu.depth_m1;
    p.jitter[0] = g_tu.jit_used ? g_tu.ux : 0.0f; p.jitter[1] = g_tu.jit_used ? g_tu.uy : 0.0f;
    p.stage = sync ? 1 : 3;
    int r = nvn_eden_fsr4_totk(&p);
    { extern uint64_t g_cmd_gen; g_cmd_gen++; } S.bound_pipe = VK_NULL_HANDLE;   // FSR4 bound pipelines, sets and state of its own
    vk_img_barrier_all(cb);
    if (r <= 0) { g_tu.kept++; tu_why("FSR4 did not run (not the chosen filter, or its NPU not ready): the game's picture kept"); return; }
    if (!sync) {   // bak120: the input's part sent with its fence for the worker (not waited for), then the worker told
        int vk_cmd_parts_left(void); int vk_cmd_split_fenced(VkFence f);
        int sent = 0;
        if (p.ret_fence && vk_cmd_parts_left() >= 2) { sent = vk_cmd_split_fenced((VkFence)p.ret_fence); g_cb_draws = 0; }
        if (p.ret_fence) { if (sent) g_tu.ov_sent++; else { g_tu.ov_unsent++; tu_why("FSR4 worker: the input's part could not be sent alone (part cap): the next frame without the NPU"); } }
        nvn_eden_fsr4_ext q = p;
        q.cmdbuf = (void *)vk_cmd(); q.stage = 4; q.fence_sent = sent;
        (void)nvn_eden_fsr4_totk(&q);
        if (p.prev_valid && r == 2) { if (p.ret_npu) g_tu.ov_npu++; else g_tu.ov_late++; }
        g_tu.ov_block_ms += p.ret_block_ms; if (p.ret_block_ms > g_tu.ov_block_max) g_tu.ov_block_max = p.ret_block_ms;
        g_tu.wait_ms += p.ret_block_ms;
    }
    if (sync) {   // bak118: the input's part to the GPU and waited for; then the NPU and post + RCAS in the same frame
        int vk_cmd_parts_left(void); int vk_cmd_split_fenced(VkFence f);
        if (!g_tu.fence) { const VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0}; if (vkCreateFence(V.dev, &fi, NULL, &g_tu.fence)) g_tu.fence = VK_NULL_HANDLE; }
        const uint64_t t0 = now_ns();
        int sent = 0, done = 0;
        if (g_tu.fence && vk_cmd_parts_left() >= 2 && !vkResetFences(V.dev, 1, &g_tu.fence)) {
            sent = vk_cmd_split_fenced(g_tu.fence);
            g_cb_draws = 0;
            if (sent) {
                done = vkWaitForFences(V.dev, 1, &g_tu.fence, VK_TRUE, 100000000ull) == VK_SUCCESS;
                if (!done) {   // the fence is left signalled before its next reset
                    const VkResult w = vkWaitForFences(V.dev, 1, &g_tu.fence, VK_TRUE, 5000000000ull);
                    VKRED_ONCE(232, "bak118: the FSR4 input part took over 100 ms on the GPU (then %d): that frame's picture without the NPU", (int)w);
                }
            }
        }
        g_tu.wait_ms += (double)(now_ns() - t0) / 1e6;
        if (!done) { g_tu.sync_fail++; tu_why(sent ? "same-frame FSR4: the input part was late: post without the NPU this frame"
                                               : "same-frame FSR4: the submission could not be split here (part cap): post without the NPU this frame"); }
        else g_tu.same_frame++;
        cb = vk_cmd();
        vk_img_barrier_all(cb);
        nvn_eden_fsr4_ext q = p;
        q.cmdbuf = (void *)cb; q.stage = 2; q.prev_valid = 1; q.prev_done = done;
        r = nvn_eden_fsr4_totk(&q);
        { extern uint64_t g_cmd_gen; g_cmd_gen++; } S.bound_pipe = VK_NULL_HANDLE;
        vk_img_barrier_all(cb);
        p.ret_view = q.ret_view; p.ret_image = q.ret_image; p.ret_w = q.ret_w; p.ret_h = q.ret_h; p.ret_npu = q.ret_npu; p.ret_npu_ms = q.ret_npu_ms;
        if (r == 2) g_tu.last_fin = frame;
        else r = 1;   // the input is recorded; no picture
    }
    g_tu.runs++; g_tu.ran = 1;
    g_tu.prev_fence = lu; g_tu.last_run = frame;
    g_tu.last_sw = cim->w; g_tu.last_sh = cim->h; g_tu.last_ow = ow; g_tu.last_oh = oh;
    if (p.ret_npu) { g_tu.npu_used++; g_tu.npu_ms += p.ret_npu_ms; }
    g_tu.jdepth = g_tu.depth;
    tu_next_jitter(cim->w, ow);
    if (r == 2 && p.ret_view) {
        g_tu_swap_im = g_tu.scene; g_tu_swap_view = (VkImageView)p.ret_view; g_tu_swap_w = cim->w;
        __atomic_fetch_add(&g_tex_gen, 1, __ATOMIC_RELEASE);   // descriptor memos and view caches built before the swap go
        g_tu.swaps = g_tu_swap_n;
        g_tu.pics++; g_tu.got = 1;
        static int nl; if (nl++ < 4) VKLOG("bak118: FSR4 picture %ux%u (%s) sampled by TotK's scaling draw in place of its %ux%u light target "
                                          "(fmt %d), NPU %s, jitter %+.3f %+.3f, motion %s", p.ret_w, p.ret_h, sync ? "this frame" : "previous frame", cim->w, cim->h, (int)cim->fmt,
                                          p.ret_npu ? "used" : "not used", p.jitter[0], p.jitter[1], p.mv_ok ? "yes" : "no (history reset)");
        tu_why("FSR4 (history, motion vectors, jitter) feeds TotK's scaling draw");
    } else tu_why("FSR4 recorded its first frame: the game's picture this frame");
}
// prepare_draw, the replay thread, before the draw's pass opens
static void tu_draw(void) {
    if (!tu_on()) return;
    tu_report();
    if (g_tu.frame != g_tex_frame) { tu_frame_end(); g_tu.frame = g_tex_frame; }
    if (g_tu.ended) return;
    vkimg_t *rt = (S.rt_n > 0 && S.rt_has_col[0]) ? vk_tex_peek(&S.rt_col[0]) : NULL;
    vkimg_t *dp = S.rt_has_dep ? vk_tex_peek(&S.rt_dep) : NULL;
    if (!rt || rt->samples > 1) return;
    if (dp && dp->fmt == VK_FORMAT_D32_SFLOAT && dp->w >= 320) {
        // bak117: the G-buffer (recomp vk_dlaa_plan): 3+ colour targets with a D32F depth; the widest one this frame sets the
        // scene's width. TotK also draws half-size targets with half-size D32F depths (its effects / particles, a half-size
        // G-buffer): bak116 armed on the half-size RGBA16F effects target (00:58 log: 480x268 under the perf mod's 960x536
        // scene; 01:04 log: 960x540 under Fixed 1080p's 1920x1080 scene) and took the effects composite for the scaling draw
        if (S.rt_n >= 3 && dp->w >= g_tu.gbuf_w) { if (dp->w > g_tu.gbuf_w || !g_tu.gbuf_depth) g_tu.gbuf_depth = dp; g_tu.gbuf_w = dp->w; }
        // the scene camera: c4 of the vertex stage, 0x940 bytes, rows 0-6 (view, view-projection), read when its address
        // changes; only from draws with a depth as wide as the G-buffer (not the half-size passes)
        const p_bind_buf *u = &S.ubo[0][1];
        if (u->addr && u->size == 0x940 && g_tu.gbuf_w && dp->w >= g_tu.gbuf_w && (!g_tu.jdepth || dp == g_tu.jdepth || dp == g_tu.depth || dp == g_tu.gbuf_depth)) {
            if (!g_tu.cam_seen || u->addr != g_tu.cam_addr) {
                float rows[28]; ubo_read_bound(0, 1, 0, sizeof rows, (uint8_t *)rows);
                memcpy(g_tu.cam_view, rows, sizeof g_tu.cam_view); memcpy(g_tu.cam_vp, rows + 12, sizeof g_tu.cam_vp);
                g_tu.cam_addr = u->addr; g_tu.depth_m1 = !g_depth_zero;
            }
            g_tu.cam_seen = 1;
        }
        if (S.rt_n >= 3) return;   // a G-buffer pass: not the light target
        // the light target: the only colour target, of the depth's size, after the G-buffer and at least as wide as its widest
        // (recomp: a smaller pair never takes over an armed one)
        if (S.rt_n == 1 && (rt->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || rt->fmt == VK_FORMAT_R16G16B16A16_SFLOAT) &&
            dp->w == rt->w && dp->h == rt->h && g_tu.gbuf_w && rt->w >= g_tu.gbuf_w &&
            (!g_tu.scene || (rt->w >= g_tu.scene_w && rt->h >= g_tu.scene_h))) {
            if (g_tu.scene != rt) {
                static int nl; if (nl++ < 4) VKLOG("bak117: light target armed: %ux%u fmt %d with its %ux%u D32F depth (widest G-buffer this frame %u wide)",
                                                  rt->w, rt->h, (int)rt->fmt, dp->w, dp->h, g_tu.gbuf_w);
                g_tu.scene = rt; g_tu.depth = dp; g_tu.scene_w = rt->w; g_tu.scene_h = rt->h;
                g_tu.scene_t.t = S.rt_col[0]; g_tu.scene_t.has_v = S.rt_has_cview[0]; if (g_tu.scene_t.has_v) g_tu.scene_t.v = S.rt_cview[0];
                g_tu.depth_t.t = S.rt_dep; g_tu.depth_t.has_v = S.rt_has_dview; if (g_tu.depth_t.has_v) g_tu.depth_t.v = S.rt_dview;
            }
            return;
        }
    }
    // the scaling draw: an output-sized target (at least 1.5 times the scene each way) with no depth, filled from the scene
    if (g_tu.scene && !dp && 2 * rt->w >= 3 * g_tu.scene_w && 2 * rt->h >= 3 * g_tu.scene_h && tu_samples_scene()) {
        g_tu.found++;
        tu_run(rt->w, rt->h);
    }
}
