// bak99 (12-06, NPARK: FSR4 with the game's own motion vectors for Xenoblade Chronicles 3, as NXN1X does for its frame generation).
// Xenoblade 3 draws its scene at half the output size, tonemaps it and brings it to the output size with a temporal reconstruction of its own: five
// full-screen draws that read the tonemapped colour, the motion vectors (an RGB10A2 G-buffer target: R and G sqrt(|v|) per axis, two sign bits),
// this frame's and the previous frame's depth and the previous output, and write the output; a copy then brings the output into the frame the
// interface is drawn over (xc3-recomp runtime/vk_tup.c, MIT). The jitter: a quarter pixel each frame, its phase in the first draw's block c4 [2].z.
// Here (after NXN1X modules/nvn_sw1/dm/windows/gfx_vk_fg_recon.inc, which hands the same inputs to DLSS-G):
//  - the first reconstruction draw of a frame is found by its textures (two depths and an RGB10A2 image of one size among fragment texture slots
//    0-11; our slot order is not xc3-recomp's), and its colour input (a colour texture of that size, slot 0 first), motion and depth are noted;
//  - the draws that follow and sample that colour are the rest of the reconstruction: their colour target, the last one's, is the output;
//  - at the first draw after them (the game's copy), before its pass opens, a compute pass (fgr_prep.comp, NXN1X) decodes the motion to UV
//    offsets to the previous frame (RG16F) and copies the depth, and FSR4 (nvn_eden_fsr4_dlss -> RunFsr4Dlss, the temporal path that takes
//    motion vectors) upscales the colour into that output over what the game's reconstruction wrote. The game's own draws are left as they are,
//    so a frame FSR4 does not produce (NPU not ready, FSR4 not the chosen filter, anything unexpected) keeps the game's picture.
// FSR4 runs only with "AMD FSR 4" as the window adapting filter (RunFsr4Dlss); a frame FSR4 produced tells the present pass not to upscale again.
// Policy fsr4_xc3 (nvnh_policy.c: Xenoblade 3 on), SNAPRYU_FSR4_XC3=0 off. Knobs read at start: SNAPRYU_FSR4_XC3_SIGNSRC (fgr_prep's sign source,
// default 1), SNAPRYU_FSR4_XC3_JITTER (0 none, 1 the game's phase (default), -1 the other sign)
#include "fgr_prep_comp.spv.h"
enum { XT_DEPTH, XT_MOTION, XT_NIMG, XT_NO = 4096, XT_SLOTS = 12 };
static const VkFormat k_xt_fmt[XT_NIMG] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
typedef struct { tex_t t; view_t v; int has_v; } xt_tex;
static struct {
    int state;   // 0 not made, 1 ready, -1 failed
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkSampler nearest;
    VkImage img[XT_NIMG]; VkDeviceMemory mem[XT_NIMG]; VkImageView view[XT_NIMG]; uint32_t w, h; int fresh;
    // this frame
    int armed; uint64_t frame; const vkimg_t *col_im; xt_tex col, mv, dep, out; int have_out; float jitter; uint32_t rw, rh; int ndraws;
    // found shaders: the first reconstruction draw's fragment shader and its slots
    uint64_t fs_yes[8]; int cs[8], ms[8], ds[8], nyes;
    uint64_t fs_no[XT_NO];
    uint64_t found, upscaled, fell_back, last_up, log_ns, jitter_said;
    char why[160];
} g_xt;
static int xt_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("SNAPRYU_FSR4_XC3"); v = !(e && *e == '0') && nvnh_opt(NVNH_OPT_FSR4_XC3) != 0;
        if (v) VKLOG("bak99: Xenoblade 3 FSR4 with the game's motion vectors on (SNAPRYU_FSR4_XC3=0 off; FSR4 runs when it is the chosen filter)"); }
    return v;
}
static int xt_signsrc(void) { static int v = -2; if (v == -2) { const char *e = getenv("SNAPRYU_FSR4_XC3_SIGNSRC"); v = e && *e ? atoi(e) & 3 : 1; } return v; }
static int xt_jitter_mode(void) { static int v = -2; if (v == -2) { const char *e = getenv("SNAPRYU_FSR4_XC3_JITTER"); v = e && *e ? atoi(e) : 1; } return v; }
static void xt_why(const char *w) { if (strcmp(w, g_xt.why)) { snprintf(g_xt.why, sizeof g_xt.why, "%s", w); VKLOG("bak99: %s", w); } }
static uint32_t xt_no_slot(uint64_t k) { return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 52) & (XT_NO - 1); }
static int xt_is_no(uint64_t k) { for (uint32_t i = xt_no_slot(k), n = 0; n < 16; i = (i + 1) & (XT_NO - 1), n++) { if (g_xt.fs_no[i] == k) return 1; if (!g_xt.fs_no[i]) return 0; } return 0; }
static void xt_add_no(uint64_t k) { for (uint32_t i = xt_no_slot(k), n = 0; n < 16; i = (i + 1) & (XT_NO - 1), n++) if (!g_xt.fs_no[i]) { g_xt.fs_no[i] = k; return; } }
static int xt_is_depth(VkFormat f) { return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT; }
static int xt_is_packed(VkFormat f) { return f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f == VK_FORMAT_A2R10G10B10_UNORM_PACK32; }
// fragment texture slot s (the handle table c2 at 0x20 + 8 s), copied (vk_tex_by_id's pointers are into one thread-local copy), and its image if one exists
static vkimg_t *xt_slot(int s, xt_tex *out) {
    const uint64_t h = c2_handle(1, 0x20 + 8 * s);
    if (!h) return NULL;
    const tex_t *t = NULL; const view_t *v = NULL;
    if (!vk_tex_by_id((int)(h & 0xfffff), &v, &t) || !t) return NULL;
    out->t = *t; out->has_v = v != NULL; if (v) out->v = *v;
    return vk_tex_peek(&out->t);
}
static int xt_ready(void) {
    if (g_xt.state) return g_xt.state > 0;
    g_xt.state = -1;
    VkDescriptorSetLayoutBinding b[4];
    for (uint32_t i = 0; i < 4; i++) b[i] = (VkDescriptorSetLayoutBinding){i, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 4, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_xt.dsl)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n); vk_dsl_register(g_xt.dsl, b, 4);
    const VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
    const VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_xt.dsl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_xt.pl)) return 0;
    VkShaderModule m;
    const VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fgr_prep_comp_spv, fgr_prep_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) return 0;
    const VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_xt.pl, VK_NULL_HANDLE, -1};
    const VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_xt.pipe);
    vkDestroyShaderModule(V.dev, m, NULL);
    if (r) return 0;
    const VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (vkCreateSampler(V.dev, &si, NULL, &g_xt.nearest)) return 0;
    g_xt.state = 1;
    VKLOG("bak99: motion and depth pass made");
    return 1;
}
static int xt_images(uint32_t w, uint32_t h) {   // ours at the render size; made again when it changes (the device idle first)
    if (g_xt.img[0] && g_xt.w == w && g_xt.h == h) return 1;
    if (g_xt.img[0]) {
        vkDeviceWaitIdle(V.dev);
        for (int i = 0; i < XT_NIMG; i++) { vkDestroyImageView(V.dev, g_xt.view[i], NULL); vkDestroyImage(V.dev, g_xt.img[i], NULL); vkFreeMemory(V.dev, g_xt.mem[i], NULL); g_xt.img[i] = VK_NULL_HANDLE; }
    }
    for (int i = 0; i < XT_NIMG; i++) {
        VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, k_xt_fmt[i], {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
        if (vkCreateImage(V.dev, &ic, NULL, &g_xt.img[i])) { g_xt.img[i] = VK_NULL_HANDLE; return 0; }
        VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, g_xt.img[i], &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_xt.img[i], VK_IMAGE_VIEW_TYPE_2D, k_xt_fmt[i], {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkAllocateMemory(V.dev, &ai, NULL, &g_xt.mem[i]) || vkBindImageMemory(V.dev, g_xt.img[i], g_xt.mem[i], 0) || vkCreateImageView(V.dev, &vi, NULL, &g_xt.view[i])) {
            vkDestroyImage(V.dev, g_xt.img[i], NULL); g_xt.img[i] = VK_NULL_HANDLE; return 0; }
    }
    g_xt.w = w; g_xt.h = h; g_xt.fresh = 1;
    VKLOG("bak99: motion and depth images %ux%u made", w, h);
    return 1;
}
static void xt_report(void) {
    const uint64_t ns = now_ns();
    if (ns - g_xt.log_ns < 10000000000ull) return;
    g_xt.log_ns = ns;
    VKLOG("bak99: Xenoblade 3 FSR4 last 10 s: reconstruction frames found %llu, FSR4 upscaled %llu, kept the game's own %llu (%s)",
          (unsigned long long)g_xt.found, (unsigned long long)g_xt.upscaled, (unsigned long long)g_xt.fell_back, g_xt.why[0] ? g_xt.why : "-");
    g_xt.found = g_xt.upscaled = g_xt.fell_back = 0;
}
// FSR4 over the reconstruction's output (the replay thread, outside a pass)
static void xt_flush(void) {
    g_xt.armed = 0;
    if (!g_xt.have_out) { g_xt.fell_back++; xt_why("the reconstruction's output target was not seen: the game's picture kept"); return; }
    if (S.pass_open) vk_end_pass_land();
    vkimg_t *cim = NULL, *mim = NULL, *dim = NULL, *oim = NULL;
    const VkImageView cview = vk_tex_view(&g_xt.col.t, g_xt.col.has_v ? &g_xt.col.v : NULL, 1, 0, VK_VIEW_SAMPLED, &cim);
    const VkImageView mview = vk_tex_view(&g_xt.mv.t, g_xt.mv.has_v ? &g_xt.mv.v : NULL, 1, 0, VK_VIEW_SAMPLED, &mim);
    const VkImageView dview = vk_tex_view(&g_xt.dep.t, g_xt.dep.has_v ? &g_xt.dep.v : NULL, 1, 0, VK_VIEW_SAMPLED, &dim);
    (void)vk_tex_view(&g_xt.out.t, g_xt.out.has_v ? &g_xt.out.v : NULL, 1, 0, VK_VIEW_SAMPLED, &oim);
    if (!cview || !mview || !dview || !cim || !mim || !dim || !oim || !(dim->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) { g_xt.fell_back++; xt_why("no view of the colour, motion, depth or output: the game's picture kept"); return; }
    if (mim->w != dim->w || mim->h != dim->h || oim->w <= cim->w) { g_xt.fell_back++; xt_why("the inputs' sizes are not as expected: the game's picture kept"); return; }
    if (!xt_ready()) { g_xt.fell_back++; VKRED_ONCE(210, "bak99: its motion pass could not be made: the game's reconstruction kept"); return; }
    const uint32_t w = mim->w, h = mim->h;
    if (!xt_images(w, h)) { g_xt.fell_back++; VKRED_ONCE(211, "bak99: its %ux%u images could not be made", w, h); return; }
    VkCommandBuffer cb = vk_cmd();
    const uint64_t lu = mtl_last_fence() + 1;
    cim->last_use = mim->last_use = dim->last_use = oim->last_use = lu;
    if (g_xt.fresh) {
        g_xt.fresh = 0;
        VkImageMemoryBarrier ib[XT_NIMG];
        for (int i = 0; i < XT_NIMG; i++) ib[i] = (VkImageMemoryBarrier){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_xt.img[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, XT_NIMG, ib);
    }
    vk_img_barrier_all(cb);
    {
        const VkDescriptorSet set = vk_alloc_set(g_xt.dsl);
        const VkDescriptorImageInfo ii[4] = {{g_xt.nearest, dview, VK_IMAGE_LAYOUT_GENERAL}, {g_xt.nearest, mview, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, g_xt.view[XT_DEPTH], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, g_xt.view[XT_MOTION], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[4];
        for (uint32_t i = 0; i < 4; i++) wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i, 0, 1,
            i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[i], NULL, NULL};
        vkUpdateDescriptorSets(V.dev, 4, wr, 0, NULL);
        const int32_t pc[3] = {(int32_t)w, (int32_t)h, xt_signsrc()};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_xt.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_xt.pl, 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, g_xt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    }
    vk_img_barrier_all(cb);
    // the scene's size this frame (c4 [0].xy, smaller under the game's dynamic resolution) inside the colour target; the output target's whole size
    const uint32_t rw = g_xt.rw ? g_xt.rw : cim->w, rh = g_xt.rh ? g_xt.rh : cim->h;
    nvn_eden_dlss_params p; memset(&p, 0, sizeof p);
    p.cmdbuf = (void *)cb;
    p.color_image = (void *)cim->img; p.color_view = (void *)cview; p.color_w = cim->w; p.color_h = cim->h;
    p.out_image = (void *)oim->img; p.out_view = NULL; p.out_vk_format = (int32_t)oim->fmt; p.out_w = oim->w; p.out_h = oim->h;
    p.mv_view = (void *)g_xt.view[XT_MOTION]; p.mv_w = w; p.mv_h = h;
    p.rect[0] = 0; p.rect[1] = 0; p.rect[2] = rw - 1; p.rect[3] = rh - 1;
    p.rect[4] = 0; p.rect[5] = 0; p.rect[6] = oim->w - 1; p.rect[7] = oim->h - 1;
    p.mv_scale[0] = (float)rw; p.mv_scale[1] = (float)rh;   // RecordExternalDlss divides by the source size: the motion stays in UV offsets
    p.jitter[0] = p.jitter[1] = g_xt.jitter;
    p.pre_exposure = 1.0f;
    p.reset = g_xt.last_up + 1 != g_tex_frame;
    p.force_enable = 0;
    if (nvn_eden_fsr4_dlss(&p)) {
        g_xt.upscaled++; g_xt.last_up = g_tex_frame;
        static int nl; if (nl++ < 4) VKLOG("bak99: FSR4 upscaled the reconstruction: colour %ux%u (scene %ux%u) -> output %ux%u fmt %d, jitter %+.2f", cim->w, cim->h, rw, rh, oim->w, oim->h, (int)oim->fmt, g_xt.jitter);
        xt_why("FSR4 upscales the game's reconstruction frames");
    } else { g_xt.fell_back++; xt_why("FSR4 did not run (not the chosen filter, or its NPU not ready): the game's picture kept"); }
    vk_img_barrier_all(cb);
}
// prepare_draw, the replay thread, before the draw's pass opens
static void xt_draw(void) {
    if (!xt_on() || !S.sh[1]) return;
    xt_report();
    const uint64_t fs = S.sh[1]->key;
    if (g_xt.armed) {
        if (g_xt.frame != g_tex_frame) { g_xt.armed = 0; g_xt.fell_back++; }   // the frame ended inside the reconstruction: nothing done
        else {
            // a draw that samples the reconstruction's colour input is one of its draws: its colour target is (so far) the output
            int samples = 0;
            for (int s = 0; s < XT_SLOTS && !samples; s++) { xt_tex t; vkimg_t *im = xt_slot(s, &t); samples = im && im == g_xt.col_im; }
            if (samples) {
                if (S.rt_n > 0 && S.rt_has_col[0]) { g_xt.out.t = S.rt_col[0]; g_xt.out.has_v = S.rt_has_cview[0]; if (g_xt.out.has_v) g_xt.out.v = S.rt_cview[0]; g_xt.have_out = 1; }
                g_xt.ndraws++;
                return;
            }
            xt_flush();   // the first draw after them (the game's copy)
            return;
        }
    }
    if (g_xt.frame == g_tex_frame || !fs || xt_is_no(fs)) return;   // one reconstruction a frame
    int yes = -1;
    for (int i = 0; i < g_xt.nyes; i++) if (g_xt.fs_yes[i] == fs) yes = i;
    xt_tex all[XT_SLOTS]; vkimg_t *im[XT_SLOTS];
    for (int s = 0; s < XT_SLOTS; s++) im[s] = xt_slot(s, &all[s]);
    int ds = -1, ms = -1, cs = -1;
    if (yes >= 0) { ds = g_xt.ds[yes]; ms = g_xt.ms[yes]; cs = g_xt.cs[yes]; }
    else {
        for (int s = 0; s < XT_SLOTS && ds < 0; s++) if (im[s] && im[s]->samples <= 1 && xt_is_depth(im[s]->fmt)) ds = s;
        int same_depths = 0;
        for (int s = 0; s < XT_SLOTS && ds >= 0; s++) {
            if (!im[s] || im[s]->w != im[ds]->w || im[s]->h != im[ds]->h || im[s]->samples > 1) continue;
            if (xt_is_depth(im[s]->fmt)) same_depths++;
            else if (xt_is_packed(im[s]->fmt) && ms < 0) ms = s;
            else if (!xt_is_packed(im[s]->fmt) && cs < 0) cs = s;   // the colour input: a colour texture of the scene's size, slot 0 first
        }
        // a deferred lighting pass also samples a depth and RGB10A2 G-buffer targets of the scene's size, but one depth only
        if (ds < 0 || ms < 0 || cs < 0 || same_depths < 2) { xt_add_no(fs); return; }
        if (g_xt.nyes >= 8) return;
        yes = g_xt.nyes++;
        g_xt.fs_yes[yes] = fs; g_xt.ds[yes] = ds; g_xt.ms[yes] = ms; g_xt.cs[yes] = cs;
        VKLOG("bak99: reconstruction draw found: fragment shader %016llx, colour slot %d (%ux%u fmt %d), motion slot %d (fmt %d), depth slot %d (fmt %d)",
              (unsigned long long)fs, cs, im[cs]->w, im[cs]->h, (int)im[cs]->fmt, ms, (int)im[ms]->fmt, ds, (int)im[ds]->fmt);
    }
    if (!im[ds] || !im[ms] || !im[cs] || !xt_is_depth(im[ds]->fmt) || !xt_is_packed(im[ms]->fmt) || im[ms]->w != im[ds]->w || im[ms]->h != im[ds]->h) {
        xt_why("a reconstruction draw's textures are not as expected this frame: the game's picture kept"); return; }
    g_xt.frame = g_tex_frame; g_xt.found++;
    g_xt.armed = 1; g_xt.have_out = 0; g_xt.ndraws = 1;
    g_xt.col = all[cs]; g_xt.mv = all[ms]; g_xt.dep = all[ds]; g_xt.col_im = im[cs];
    if (S.rt_n > 0 && S.rt_has_col[0]) { g_xt.out.t = S.rt_col[0]; g_xt.out.has_v = S.rt_has_cview[0]; if (g_xt.out.has_v) g_xt.out.v = S.rt_cview[0]; g_xt.have_out = 1; }
    // block c4 of the reconstruction (user bank 1 of the fragment stage): [0].xy the scene's size, [1].xy the output's, [2].z the jitter's phase
    float c4[12]; ubo_read_bound(1, 1, 0, sizeof c4, (uint8_t *)c4);
    g_xt.rw = (c4[0] >= 64 && c4[1] >= 64 && c4[0] <= (float)im[cs]->w && c4[1] <= (float)im[cs]->h) ? (uint32_t)c4[0] : 0;
    g_xt.rh = g_xt.rw ? (uint32_t)c4[1] : 0;
    const int jm = xt_jitter_mode();
    g_xt.jitter = jm == 0 ? 0.0f : 0.25f * (c4[10] != 0.0f ? -1.0f : 1.0f) * (jm < 0 ? -1.0f : 1.0f);   // xc3-recomp vk_exec_draw.c tup_draw
    if (g_xt.jitter_said < 4) { g_xt.jitter_said++; VKLOG("bak99: c4 %g %g %g %g | %g %g %g %g | %g %g %g %g: scene %ux%u, jitter %+.2f",
        c4[0], c4[1], c4[2], c4[3], c4[4], c4[5], c4[6], c4[7], c4[8], c4[9], c4[10], c4[11], g_xt.rw, g_xt.rh, g_xt.jitter); }
}
