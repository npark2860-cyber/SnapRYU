// SnapRYU lane B (SnapRYU_UT docs/lane_b/SHADER_EDEN_B.md B4b): draws and dispatches with Eden's pipelines.
// Included by gfx_vk_exec.c before dispatch(): it reads the NVN state shadow S and the replay's helpers (c2_handle, ubo_word, drv_segment,
// drv_shared, cbuf_desc, tex_desc_for, set_dynamic, the bind cache g_bc). In Eden mode (vk_eden_mode, the default) a draw gets the Eden
// GraphicsPipeline the Maxwell path would make for the same shaders and state (nvn_eden_graphics_pipeline): its VkPipeline, its set 0 filled in
// Eden's order (per stage: uniform buffers, storage buffers, texel buffers, storage texel buffers, textures, images; pipeline_helper.h
// DescriptorLayoutBuilder) through its update template, its push constants and its dynamic state. The replay's own conventions stay where the
// picture depends on them: the viewport flips (set_dynamic), the winding that follows from them, Bayonetta 3's depth EQUAL relaxation (r57).

void vk_gpu_wrote(uint64_t a, uint64_t n); void vk_sub_wrote(uint64_t a, uint64_t n);
void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
int mtl_wait(uint64_t fence, uint64_t timeout_ns);
extern uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail);

enum { EDEN_MAXE = 4096, EDEN_PSC_MAXE = 128 };   // payload entries of one pipeline's set 0 (texture arrays counted element by element)
typedef union { VkDescriptorImageInfo image; VkDescriptorBufferInfo buffer; VkBufferView texel; struct { VkDeviceAddress address; VkDeviceSize range; VkFormat format; } addr; } eden_entry;
_Static_assert(sizeof(eden_entry) == 24, "Vulkan::DescriptorUpdateEntry is 24 bytes");

// ---- what a translation asks (nvn_eden_query) and where binds read their handles and addresses ----
static struct { const vkshader_t *sh; uint32_t d[3]; uint8_t push_set[2], push[2][DMSH_PUSH_SIZE]; uint64_t bgen, ugen, tex, samp; int ok; uint8_t bytes[0x1000]; } g_eden_cs_c0;
static uint32_t eden_c0_word(int st, uint32_t off) {
    int base = storage_table_offset(st);
    if (st == 5 && dm_sdk_ounce()) base = -1;   // NVN2 compute: c[0] is laid out per shader (drv_segment nvn2_cs_c0), not NVN's table at 0x310
    if (base >= 0 && off >= (uint32_t)base && off < (uint32_t)base + 256) {   // the table, without building the segment
        uint32_t r = (off - (uint32_t)base) / 16, w = (off - (uint32_t)base) % 16; uint64_t a = S.ssbo[st][r].addr;
        return w == 0 ? (uint32_t)a : w == 4 ? (uint32_t)(a >> 32) : w == 8 ? (uint32_t)S.ssbo[st][r].size : 0; }
    if (off + 4 > 0x1000) return 0;
    if (st == 5 && dm_sdk_ounce()) {
        const uint64_t sgen = __atomic_load_n(&g_samp_gen, __ATOMIC_RELAXED);
        if (!(g_eden_cs_c0.ok && g_eden_cs_c0.sh == S.sh[5] && g_eden_cs_c0.bgen == g_bind_gen[5] && g_eden_cs_c0.ugen == g_ubo_gen[5] &&
              g_eden_cs_c0.tex == g_tex_gen && g_eden_cs_c0.samp == sgen &&
              !memcmp(g_eden_cs_c0.push_set, S.push_cs_set, sizeof S.push_cs_set) &&
              !memcmp(g_eden_cs_c0.d, g_dispatch, sizeof g_dispatch) &&
              !memcmp(g_eden_cs_c0.push, S.push_cs, sizeof S.push_cs))) {
            drv_segment(5, 0, g_eden_cs_c0.bytes);
            g_eden_cs_c0.sh = S.sh[5]; memcpy(g_eden_cs_c0.d, g_dispatch, sizeof g_dispatch);
            memcpy(g_eden_cs_c0.push_set, S.push_cs_set, sizeof S.push_cs_set);
            memcpy(g_eden_cs_c0.push, S.push_cs, sizeof S.push_cs);
            g_eden_cs_c0.bgen = g_bind_gen[5]; g_eden_cs_c0.ugen = g_ubo_gen[5];
            g_eden_cs_c0.tex = g_tex_gen; g_eden_cs_c0.samp = sgen; g_eden_cs_c0.ok = 1;
        }
        uint32_t v; memcpy(&v, g_eden_cs_c0.bytes + off, 4); return v;
    }
    uint8_t d[0x1000]; drv_segment(st, 0, d); uint32_t v; memcpy(&v, d + off, 4); return v;
}
static uint32_t eden_cbuf_word(int st, uint32_t bank, uint32_t off) {
    off &= ~3u;
    if (bank == 0) return eden_c0_word(st, off);
    if (bank == 1) { const vkshader_t *s = S.sh[st]; uint32_t v = 0; if (s && s->c1 && off + 4 <= s->c1_len) memcpy(&v, s->c1 + off, 4); return v; }
    if (bank == 2) { uint64_t h = c2_handle(st, (int)(off & ~7u)); return (uint32_t)(off & 4 ? h >> 32 : h); }
    if (is_push_bank((int)bank)) {
        uint32_t v = 0, blk = off / DMSH_PUSH_SIZE, boff = off % DMSH_PUSH_SIZE;
        if (boff + 4 <= DMSH_PUSH_SIZE) {
            if (st == 5 && blk < 2) memcpy(&v, S.push_cs[blk] + boff, 4);
            else if (st != 5 && blk < 6) memcpy(&v, S.push_gfx[blk] + boff, 4);
        }
        return v;
    }
    return ubo_word(st, (int)bank - 3, (int)off);   // uniform buffer slot bank - 3
}
static uint32_t eden_q_cbuf(void *u, int st, uint32_t bank, uint32_t off) { (void)u; return st >= 0 && st < 6 ? eden_cbuf_word(st, bank, off) : 0; }
static int eden_q_texture(void *u, uint32_t h, int *target, int *vkf) {
    (void)u; const view_t *v = NULL; const tex_t *t = NULL; int tid = (int)(h & 0xfffff);
    if (!tid || !vk_tex_by_id(tid, &v, &t) || !t) return 0;
    const vkfmt_t *f = vk_fmt(v && v->set_format ? v->format : t->d.format);
    *target = (int)t->d.target; *vkf = f ? (int)f->vk : 0; return 1;
}
static int eden_q_is_gpu_ptr(void *u, uint64_t addr) {
    (void)u;
    if (!addr) return 0;
    if (vk_pool_has(addr, 8)) return 1;
    if (dm_sdk_ounce()) {
        uint64_t avail = 0, pa = nvn_vpool_phys(addr, &avail);
        if (pa && avail >= 8 && vk_pool_has(pa, 8)) return 1;
    }
    return 0;
}
static uint64_t eden_q_read_u64(void *u, uint64_t addr) {
    (void)u;
    if (!addr) return 0;
    if (vk_pool_of(addr, 8)) { uint64_t v = 0; vk_ubd_read(addr, 8, (uint8_t *)&v); return v; }
    if (dm_sdk_ounce()) {
        uint64_t avail = 0, pa = nvn_vpool_phys(addr, &avail);
        if (pa && avail >= 8 && vk_pool_of(pa, 8)) { uint64_t v = 0; vk_ubd_read(pa, 8, (uint8_t *)&v); return v; }
    }
    return 0;
}
static uint32_t eden_pool_word(uint64_t addr) {
    uint32_t v = 0;
    if (!addr) return 0;
    if (vk_pool_of(addr, 4)) { vk_ubd_read(addr, 4, (uint8_t *)&v); return v; }
    if (dm_sdk_ounce()) {
        uint64_t avail = 0, pa = nvn_vpool_phys(addr, &avail);
        if (pa && avail >= 4 && vk_pool_of(pa, 4)) vk_ubd_read(pa, 4, (uint8_t *)&v);
    }
    return v;
}
#if defined(DM_SNAPRYU)
static uint32_t oot_handle_word(uint64_t addr) {
    if (addr && oot_word_resident(addr)) {
        uint32_t v;
        vk_ubd_read(addr, 4, (uint8_t *)&v);
        return v;
    }
    return eden_pool_word(addr);
}
#endif
static const nvn_eden_query g_eden_q = {NULL, eden_q_cbuf, eden_q_texture, eden_q_is_gpu_ptr, eden_q_read_u64};

// A texture handle as Eden's read_handle takes it (vk_graphics_pipeline.cpp): the word at c[cbuf][offset + (index << size_shift)], shifted and
// ORed with the secondary's. c2 holds the host-numbered handles (64-bit, bind_handles); a uniform buffer the game's, moved into the host
// numbering as ubo_handle does (r90). Pointer-chased / computed handles go through nvn_eden_eval_handle.
static uint64_t eden_handle_part(int st, uint32_t bank, uint32_t off, int *raw) {
    if (bank == 2) return c2_handle(st, (int)(off & ~7u)) >> (off & 4 ? 32 : 0);
    if (bank >= 3) *raw = 1;
    return eden_cbuf_word(st, bank, off);
}
static uint64_t eden_handle(int st, const nvn_eden_bind *b, uint32_t k) {
    if (b->handle_is_pointer) return 0;
    int raw = 0; uint64_t h = 0;
    if (b->handle_info) {
        const VkDeviceSize al = V.props.limits.minStorageBufferOffsetAlignment ? V.props.limits.minStorageBufferOffsetAlignment : 16;
#if defined(DM_SNAPRYU)
        if (st < 5 && nvnh_oot_gpu_active())
            h = nvn_eden_eval_handle(b, k, &g_eden_q, al, oot_handle_word);
        else
#endif
            h = nvn_eden_eval_handle(b, k, &g_eden_q, al, eden_pool_word);
        raw = 1;
    } else {
        uint32_t io = k << b->size_shift;
        h = eden_handle_part(st, b->cbuf, b->offset + io, &raw);
        if (b->has_secondary) h = h << b->shift_left | eden_handle_part(st, b->secondary_cbuf, b->secondary_offset + io, &raw) << b->secondary_shift_left;
    }
    if (raw && ubo_pool_on()) { uint64_t t = h & 0xfffff, s = h >> 20 & 0xfff; if (t) t += (uint64_t)S.tex_base; if (s) s += (uint64_t)S.samp_base; h = s << 20 | t; }
    return h;
}

// ---- the draw state in NVN values (nvn_eden_draw_state) ----
static void eden_fill_state(nvn_eden_draw_state *d, int prim) {
    memset(d, 0, sizeof *d);
    d->primitive = (uint32_t)prim; d->patch_size = S.patch_n > 0 ? (uint32_t)S.patch_n : 0;   // 0: never set (the bridge gives the Maxwell path's 32)
    d->polygon_mode = S.poly.mode; d->cull_face = S.poly.cull; d->front_face = S.poly.front == NVN_FRONT_FACE_CCW; d->depth_clamp = (uint32_t)S.depth_clamp;
    d->polygon_offset = S.poly.offset_en; d->rasterizer_discard = (uint32_t)S.rast_discard; d->primitive_restart = (uint32_t)S.prim_restart;
    d->depth_test = S.ds.dt; d->depth_write = S.ds.dw; d->depth_func = S.ds.df;
    d->depth_bounds_test = (uint32_t)S.db_on; d->depth_bounds[0] = S.db_lo; d->depth_bounds[1] = S.db_hi;
    d->stencil_test = S.ds.st;
    d->stencil_func[0] = S.ds.sf_f; d->stencil_fail[0] = S.ds.fail_f; d->stencil_zfail[0] = S.ds.zfail_f; d->stencil_zpass[0] = S.ds.zpass_f;
    d->stencil_func[1] = S.ds.sf_b; d->stencil_fail[1] = S.ds.fail_b; d->stencil_zfail[1] = S.ds.zfail_b; d->stencil_zpass[1] = S.ds.zpass_b;
    d->alpha_func = S.color.alpha_func; d->alpha_ref = S.alpha_ref;
    d->samples = S.samples ? S.samples : 1; d->alpha_to_coverage = S.ms.a2c;
    // B7: COPY is logic op off; the Maxwell register then keeps the last op the game turned on (CLEAR at first), which FixedPipelineState reads
    static uint32_t lop_kept; if (S.color.logic_op != 3) lop_kept = (uint32_t)S.color.logic_op;
    d->logic_op_enable = S.color.logic_op != 3; d->logic_op = lop_kept;
    d->blend_enable = S.color.blend_en;
    for (int i = 0; i < 8; i++) {
        d->blend[i].func_src = (uint32_t)S.blend[i].src_rgb; d->blend[i].func_dst = (uint32_t)S.blend[i].dst_rgb; d->blend[i].func_src_a = (uint32_t)S.blend[i].src_a;
        d->blend[i].func_dst_a = (uint32_t)S.blend[i].dst_a; d->blend[i].eq = (uint32_t)S.blend[i].eq_rgb; d->blend[i].eq_a = (uint32_t)S.blend[i].eq_a;
        d->channel_mask[i] = S.chmask.mask >> (4 * i) & 0xf;
    }
    d->num_colors = (uint32_t)S.ncol; for (int i = 0; i < S.ncol && i < 8; i++) d->color_format[i] = (int32_t)S.cfmt[i];
    d->depth_format = (int32_t)S.dfmt;
    static int32_t df_kept; if (S.dfmt) df_kept = (int32_t)S.dfmt; d->depth_format_kept = df_kept;   // B7: the zeta register keeps the last depth target's format
    d->provoking_last = 1;   // B7: the Maxwell path has the last vertex for every NVN pipeline (NVN's convention)
    d->lower_left_origin = (uint32_t)g_lower_left; d->depth_mode_minus_one_to_one = !g_depth_zero; d->point_size = 1.0f;
    for (int v = 0; v < 16; v++) { uint32_t r = 0; for (int c = 0; c < 4; c++) r |= (uint32_t)((S.vp_sw[v][c] ^ (2 * c)) & 7) << (4 * c); d->viewport_swizzle[v] = r; }
    if (prim != DM_PRIM_MESH_TASKS) {
        for (int loc = 0; loc < 16; loc++) {   // every attribute the game set: the pipeline takes those its vertex shader loads
            va_st a; memcpy(&a, &S.vattr[loc], 4); if (!a.fmt) continue;
            VkFormat f = vertex_format(a.fmt, 0, 0);
            if (f == VK_FORMAT_UNDEFINED) {
                static uint64_t bad_vfmt[4];
                if ((unsigned)a.fmt < 256 && !(bad_vfmt[a.fmt >> 6] >> (a.fmt & 63) & 1)) {
                    bad_vfmt[a.fmt >> 6] |= 1ull << (a.fmt & 63);
                    VKLOG("[RED] vertex attribute format %#x at location %d has no VkFormat mapping: dropped", a.fmt, loc);
                }
                continue;
            }
            d->attrib[d->num_attribs].location = (uint32_t)loc; d->attrib[d->num_attribs].stream = a.stream; d->attrib[d->num_attribs].offset = a.offset; d->attrib[d->num_attribs].vk_format = (int32_t)f; d->num_attribs++;
        }
        d->num_streams = 16; for (int s = 0; s < 16; s++) { d->stream[s].stride = S.vstream[s].stride; d->stream[s].divisor = S.vstream[s].divisor; }
        // s30b: transform feedback while the game's capture is on (OP_TF_STATE Begin/Resume .. End/Pause) and the vertex shader declares one
        d->xfb = g_tf_on && g_xfb_on && V.has_xfb && S.sh[0] && S.sh[0]->xfb_layout ? S.sh[0]->xfb_layout : NULL;
        if (d->xfb) { static uint64_t n; n++; if (n <= 2 || !(n & (n - 1))) VKLOG("s30b: draws capturing transform feedback through Eden's pipelines: %llu (vertex shader %016llx, buffer 0 stride %u)",
                                                                         (unsigned long long)n, (unsigned long long)S.sh[0]->key, d->xfb->stride[0]); }
    }
}

// ---- pipelines: the replay's cache in front of the bridge (whose lookup builds environments and hashes code) ----
typedef struct { nvn_eden_shader *sh[5]; nvn_eden_draw_state d; } eden_gkey;
typedef struct { nvn_eden_pipeline *p; nvn_eden_pipeline_info pi; void *full; int ready; eden_gkey k0; int s64w; unsigned oot_flags; } eden_pipe;   // s64w: 0 not looked at, 1 no storage writes, 2 writes storage
static nvn_hmap g_eden_gp = {.klen = sizeof(eden_gkey)}, g_eden_cp = {.klen = sizeof(void *)}; static pthread_mutex_t g_eden_mu = PTHREAD_MUTEX_INITIALIZER;
static eden_gkey g_eden_lk; static eden_pipe *g_eden_lp;   // the last draw's (replay thread)
static struct { eden_gkey k; eden_pipe *p; } g_ep_cache[64];
#if defined(DM_SNAPRYU)
// OoT switches shaders hundreds of times per frame. Use a small selector
// before hashing the entire normalized state. This is only a hint. Always
// verify all bytes against the immutable pipeline key, including XFB.
static eden_pipe *g_oot_recent[1024];
static unsigned oot_pipe_slot(const eden_gkey *k) {
    const nvn_eden_draw_state *d = &k->d;
    uint64_t v = (uintptr_t)k->sh[0] + 17ull*(uintptr_t)k->sh[1] +
                 37ull*(uintptr_t)k->sh[4] + 67ull*(uintptr_t)k->sh[2];
    v ^= (uint64_t)(uint32_t)d->color_format[0] << 32;
    v ^= (uint64_t)d->num_colors << 48 | (uint64_t)d->blend_enable << 40;
    v ^= (uint64_t)d->num_attribs << 20 | (uint64_t)d->stream[0].stride << 24;
    v ^= d->primitive + 64u*d->cull_face + 256u*d->depth_func + 4096u*d->depth_write;
    return (unsigned)((v * UINT64_C(0x9e3779b97f4a7c15)) >> 54);
}
#endif
static struct { const void *sh; eden_pipe *p; } g_ec_cache[16];
static uint64_t g_eden_skip_build, g_eden_wait_ns;
static int g_eden_kdyn = -1;
static int32_t g_eden_kn_dyn = -1;   // full dynamic bitmask once first graphics pipeline is built
static nvn_hmap g_eden_pe = {.klen = sizeof(void *)};   // Eden pipeline -> its one eden_pipe, whichever replay keys reach it
static uint64_t g_eden_kmiss, g_eden_kdup;

static int eden_keynorm(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_EDEN_KEYNORM", 1); return v; }
static int eden_dual_src(uint32_t f) { return f >= 0x10 && f <= 0x13; }
static int eden_dual_src0(const nvn_eden_draw_state *d) {
    if (!(d->blend_enable & 1)) return 0;
    return eden_dual_src(d->blend[0].func_src) || eden_dual_src(d->blend[0].func_dst) ||
           eden_dual_src(d->blend[0].func_src_a) || eden_dual_src(d->blend[0].func_dst_a);
}
static void eden_key_norm(nvn_eden_draw_state *d) {
    if (!eden_keynorm()) return;
    if (g_eden_kdyn > 0) for (int s = 0; s < 16; s++) d->stream[s].stride = 0;
    for (int i = 0; i < 2; i++) {   // as static_cast<u32>(float) on ARM64 (fcvtzu)
        float f = d->depth_bounds[i]; uint32_t u = f > 0.0f ? (f >= 4294967296.0f ? 0xffffffffu : (uint32_t)f) : 0u; memcpy(&d->depth_bounds[i], &u, 4);
    }
    if (g_eden_kn_dyn >= 0) {
        const uint32_t dyn = (uint32_t)g_eden_kn_dyn;
        if (dyn & NVN_ED_EDS1) {
            if (d->primitive != 0xE && d->primitive != DM_PRIM_MESH_TASKS) d->primitive = 4;   // triangle class normalized where topology is dynamic
            d->cull_face = 0; d->front_face = 0;
            d->depth_test = 0; d->depth_write = 0; d->depth_func = 0; d->depth_bounds_test = 0;
            d->stencil_test = 0;
            memset(d->stencil_func, 0, sizeof d->stencil_func); memset(d->stencil_fail, 0, sizeof d->stencil_fail);
            memset(d->stencil_zfail, 0, sizeof d->stencil_zfail); memset(d->stencil_zpass, 0, sizeof d->stencil_zpass);
        }
        if (dyn & NVN_ED_EDS2) { d->polygon_offset = 0; d->primitive_restart = 0; d->rasterizer_discard = 0; }
        if (dyn & NVN_ED_EDS2_LOGIC_OP) d->logic_op = 0;
        if ((dyn & NVN_ED_EDS3_BLEND) && !eden_dual_src0(d)) {
            d->blend_enable = 0;
            memset(d->blend, 0, sizeof d->blend);
            memset(d->channel_mask, 0, sizeof d->channel_mask);
        } else if (dyn & NVN_ED_COLOR_WRITE_ENABLE) {
            for (int i = 0; i < 8; i++) if (d->channel_mask[i]) d->channel_mask[i] |= 0xfu;
        }
        if (dyn & NVN_ED_EDS3_ENABLES) { d->depth_clamp = 0; d->logic_op_enable = 0; d->alpha_to_coverage = 0; d->alpha_to_one = 0; }
        if (dyn & NVN_ED_VERTEX_INPUT) {
            d->num_attribs = 0; memset(d->attrib, 0, sizeof d->attrib);
            d->num_streams = 0; memset(d->stream, 0, sizeof d->stream);
        }
    }
}
static void eden_key_diff(const eden_gkey *a, const eden_gkey *b) {
#define EKF(x) {#x, (uint32_t)__builtin_offsetof(nvn_eden_draw_state, x), (uint32_t)sizeof(((nvn_eden_draw_state *)0)->x)}
    static const struct { const char *n; uint32_t o, len; } f[] = {
        EKF(primitive), EKF(patch_size), EKF(polygon_mode), EKF(cull_face), EKF(front_face), EKF(depth_clamp), EKF(polygon_offset),
        EKF(rasterizer_discard), EKF(primitive_restart), EKF(depth_test), EKF(depth_write), EKF(depth_func), EKF(depth_bounds_test),
        EKF(depth_bounds), EKF(stencil_test), EKF(stencil_func), EKF(stencil_fail), EKF(stencil_zfail), EKF(stencil_zpass), EKF(alpha_func),
        EKF(alpha_ref), EKF(samples), EKF(alpha_to_coverage), EKF(alpha_to_one), EKF(logic_op_enable), EKF(logic_op), EKF(blend_enable),
        EKF(blend), EKF(channel_mask), EKF(num_colors), EKF(color_format), EKF(depth_format), EKF(lower_left_origin),
        EKF(depth_mode_minus_one_to_one), EKF(provoking_last), EKF(conservative_raster), EKF(line_smooth), EKF(line_stipple),
        EKF(line_stipple_factor), EKF(line_stipple_pattern), EKF(point_size), EKF(early_fragment), EKF(viewport_swizzle), EKF(num_attribs),
        EKF(attrib), EKF(num_streams), EKF(depth_format_kept), EKF(xfb)};
#undef EKF
    char s[480]; size_t n = 0; s[0] = 0;
    if (memcmp(a->sh, b->sh, sizeof a->sh)) n += (size_t)snprintf(s + n, sizeof s - n, " shaders");
    for (size_t i = 0; i < sizeof f / sizeof f[0] && n + 48 < sizeof s; i++)
        if (memcmp((const char *)&a->d + f[i].o, (const char *)&b->d + f[i].o, f[i].len)) n += (size_t)snprintf(s + n, sizeof s - n, " %s", f[i].n);
    for (int k = 0; k < 16 && n + 48 < sizeof s; k++) {
        if (a->d.stream[k].stride != b->d.stream[k].stride) n += (size_t)snprintf(s + n, sizeof s - n, " stream[%d].stride %u/%u", k, a->d.stream[k].stride, b->d.stream[k].stride);
        if (a->d.stream[k].divisor != b->d.stream[k].divisor) n += (size_t)snprintf(s + n, sizeof s - n, " stream[%d].divisor %u/%u", k, a->d.stream[k].divisor, b->d.stream[k].divisor);
    }
    VKLOG("s21: replay key %llu reached an Eden pipeline an earlier key made; the keys differ in:%s", (unsigned long long)g_eden_kmiss, s[0] ? s : " (nothing)");
}
static int eden_async(void) {   // s69: Eden's use_asynchronous_shaders (nvnh_set_eden_async); DM_VK_EDEN_ASYNC (0/1) overrides
    static int v = -1;
    if (v < 0) { extern int nvnh_eden_async_setting(void); const char *e = getenv("DM_VK_EDEN_ASYNC"); const int s = nvnh_eden_async_setting();
        v = e && *e ? atoi(e) != 0 : s > 0;
        char ov[32]; snprintf(ov, sizeof ov, "%s", e && *e ? e : "none");
        VKLOG("s69: Eden pipeline skip-until-built %s (setting use_asynchronous_shaders=%s, env override %s)", v ? "on" : "off", s < 0 ? "unknown" : s ? "1" : "0", ov); }
    return v;
}
static int quickpipe_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_QUICK_PIPE", 1); return v; }
static int pipeskip_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_PIPE_SKIP", 1); return v; }
static int eden_targets_persistent(void) {
    for (int i = 0; i < S.ncol && i < 8; i++) if (P_ca[i].imageView && P_att[i].im && P_att[i].im->first_rf == g_tex_frame + 1) return 1;
    if (P_ri.pDepthAttachment && P_att[8].im && P_att[8].im->first_rf == g_tex_frame + 1) return 1;
    return 0;
}
static int eden_draw_must_wait(eden_pipe *e, const nvn_eden_draw_state *d) {
    if (!pipeskip_on()) return 1;
    if (d->xfb || S.rast_discard || eden_targets_persistent()) return 1;
    if (nvn_eden_pipeline_writes(e->p)) return 1;
    if (d->depth_test && d->depth_write) return 1;
    return 0;
}
static VkPipeline eden_live_pipe(eden_pipe *ep) {
    if (ep->pi.quick && !ep->full) {
        void *f = nvn_eden_pipeline_full(ep->p);
        if (f) ep->full = f;
    }
    return (VkPipeline)(ep->full ? ep->full : ep->pi.pipeline);
}
static int eden_ready_w(eden_pipe *e, const nvn_eden_draw_state *d) {
    if (e->ready) return 1;
    uint64_t t0 = now_ns();
    const int wait_mode = !d ? 1 : (eden_async() && !eden_draw_must_wait(e, d) ? 0 : (quickpipe_on() ? 2 : 1));
    if (!nvn_eden_pipeline_get(e->p, &e->pi, wait_mode)) return 0;
    if (!e->pi.built) { g_eden_skip_build++; return 0; }
    if (wait_mode) g_eden_wait_ns += now_ns() - t0;
    if (!e->pi.pipeline) { VKRED_ONCE(161, "an Eden pipeline failed to build: its draws are skipped"); return 0; }
    if (e->pi.num_entries > EDEN_MAXE) { VKRED_ONCE(162, "an Eden pipeline has %u descriptors (more than %d): its draws are skipped", e->pi.num_entries, EDEN_MAXE); return 0; }
    if (e->pi.entry_size != sizeof(eden_entry)) { VKRED_ONCE(163, "Eden's descriptor entry is %u bytes, not %zu: its draws are skipped", e->pi.entry_size, sizeof(eden_entry)); return 0; }
    if (e->pi.set_layout && !e->pi.push_descriptor && !e->pi.descriptor_buffer) {
        static const VkDescriptorType ty[6] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
        VkDescriptorSetLayoutBinding lb[256]; uint32_t n = 0;
        for (uint32_t i = 0; i < e->pi.num_binds && n < 256; i++) { memset(&lb[n], 0, sizeof lb[n]); lb[n].binding = n; lb[n].descriptorType = ty[e->pi.binds[i].kind < 6 ? e->pi.binds[i].kind : 0]; lb[n].descriptorCount = e->pi.binds[i].count; n++; }
        vk_dsl_register((VkDescriptorSetLayout)e->pi.set_layout, lb, n);
    }
    if (g_eden_kdyn < 0 && !e->pi.compute && (!d || d->primitive != DM_PRIM_MESH_TASKS)) {
        g_eden_kdyn = (e->pi.dyn & NVN_ED_EDS1) != 0;
        g_eden_kn_dyn = (int32_t)e->pi.dyn;
        VKLOG("s21: Eden's graphics pipelines have%s extended dynamic state 1 (dyn 0x%x): the replay key %s dynamic state%s", g_eden_kdyn ? "" : " no",
              e->pi.dyn, eden_keynorm() ? "normalizes" : "keeps", eden_keynorm() ? "" : " (DM_VK_EDEN_KEYNORM=0)");
    }
    e->ready = 1; return 1;
}
static int eden_ready(eden_pipe *e) { return eden_ready_w(e, NULL); }

static inline vkshader_t *eden_stage_sh(int prim, int st) {
    vkshader_t *s = S.sh[st];
    if (!s) return NULL;
    if (prim == DM_PRIM_MESH_TASKS) {
        if (st == 1) return s->stage == 1 ? s : NULL;
        if (st == 3) return s->stage == 6 ? s : NULL;
        if (st == 4) return s->stage == 7 ? s : NULL;
        return NULL;   // mesh draws never take vertex (0) or geometry (2)
    }
    // Non-mesh draws never take task (stage 6 in slot 3) or mesh (stage 7 in slot 4)
    if (st == 3 && s->stage != 3) return NULL;
    if (st == 4 && s->stage != 4) return NULL;
    return s;
}
// s45 (DM_VK_S45 & 1): what the key reads that no record op carries; with it and g_s45_kgen unchanged the last key and draw state stand
typedef struct { const void *sh[5], *xfb; int32_t prim, ncol, cfmt[8], dfmt, samples, ll, dz, tf, xon, kdyn; } s45_ctx;
static s45_ctx g_s45_lctx; static nvn_eden_draw_state g_s45_ld; static uint64_t g_s45_kseen = ~0ull, g_s45_dver;
static struct { uint64_t kgen; s45_ctx ctx; nvn_eden_draw_state d; eden_pipe *ep; uint64_t dver; } g_s45_ring[16];
static uint32_t g_s45_rw;
static void s45_ctx_fill(s45_ctx *c, int prim) {
    memset(c, 0, sizeof *c);
    for (int st = 0; st < 5; st++) { vkshader_t *sh = eden_stage_sh(prim, st); c->sh[st] = sh ? (const void *)sh->eden : NULL; }
    c->xfb = prim != DM_PRIM_MESH_TASKS && S.sh[0] ? (const void *)S.sh[0]->xfb_layout : NULL;
    c->prim = prim; c->ncol = (int32_t)S.ncol; for (int i = 0; i < S.ncol && i < 8; i++) c->cfmt[i] = (int32_t)S.cfmt[i];
    c->dfmt = (int32_t)S.dfmt; c->samples = (int32_t)S.samples; c->ll = (int32_t)g_lower_left; c->dz = (int32_t)g_depth_zero;
    c->tf = (int32_t)g_tf_on; c->xon = (int32_t)g_xfb_on; c->kdyn = (int32_t)g_eden_kn_dyn;
}
static void s45_kbad(const eden_gkey *k, const nvn_eden_draw_state *d) {
    if (++g_s45_bad[0] > 8) return;
    const uint8_t *a = (const uint8_t *)d, *b = (const uint8_t *)&g_s45_ld; size_t i = 0; while (i < sizeof *d && a[i] == b[i]) i++;
    VKLOG("[RED] s45: pipeline key mismatch %llu: no op that changes its inputs ran, yet the key %s (draw state first differs at byte %zu of %zu); the s21 line next names the fields",
          (unsigned long long)g_s45_bad[0], memcmp(k, &g_eden_lk, sizeof *k) ? "changed" : "is the same and the draw state is not", i, sizeof *d);
    eden_key_diff(&g_eden_lk, k);
}
static eden_pipe *eden_graphics(int prim, nvn_eden_draw_state *d) {
    s45_ctx c45; s45_ctx_fill(&c45, prim); int khit = 0;
    int fast = (g_s45_on & 1) && g_eden_lp && g_s45_kseen == g_s45_kgen && !memcmp(&c45, &g_s45_lctx, sizeof c45);
    if (fast && !g_s45_verify) { *d = g_s45_ld; g_s45_nk[0]++; return g_eden_lp == (void *)1 ? NULL : g_eden_lp; }
    if ((g_s45_on & 1) && !g_s45_verify && sw2_perf_on()) {
        for (int i = 0; i < 16; i++) {
            const uint32_t j = (g_s45_rw - 1u - (uint32_t)i) & 15u;
            if (g_s45_ring[j].ep && g_s45_ring[j].kgen == g_s45_kgen && !memcmp(&c45, &g_s45_ring[j].ctx, sizeof c45)) {
                *d = g_s45_ring[j].d; g_s45_ld = *d; g_s45_dver = g_s45_ring[j].dver;
                g_s45_lctx = c45; g_s45_kseen = g_s45_kgen; g_eden_lp = g_s45_ring[j].ep;
                g_s45_nk[0]++;
                return g_eden_lp == (void *)1 ? NULL : g_eden_lp;
            }
        }
    }
    eden_gkey k; memset(&k, 0, sizeof k);
    for (int st = 0; st < 5; st++) { vkshader_t *sh = eden_stage_sh(prim, st); k.sh[st] = sh ? sh->eden : NULL; }
    eden_fill_state(&k.d, prim); *d = k.d; eden_key_norm(&k.d);
    if (fast) { g_s45_nk[0]++; if (memcmp(&k, &g_eden_lk, sizeof k) || memcmp(d, &g_s45_ld, sizeof *d)) s45_kbad(&k, d); else khit = 1; } else g_s45_nk[1]++;
    g_s45_kseen = g_s45_kgen; g_s45_lctx = c45;
    if (!khit && memcmp(d, &g_s45_ld, sizeof *d)) { g_s45_ld = *d; g_s45_dver++; }
    if (g_eden_lp && !memcmp(&k, &g_eden_lk, sizeof k)) {
        if (sw2_perf_on()) g_s45_ring[g_s45_rw++ & 15u] = (typeof(g_s45_ring[0])){g_s45_kgen, c45, *d, g_eden_lp, g_s45_dver};
        return g_eden_lp == (void *)1 ? NULL : g_eden_lp;
    }
#if defined(DM_SNAPRYU)
    eden_pipe **recent = NULL;
    if (nvnh_oot_gpu_active() && !g_s45_verify) {
        recent = &g_oot_recent[oot_pipe_slot(&k)];
        eden_pipe *candidate = *recent;
        const int same = candidate && !memcmp(&candidate->k0, &k, sizeof k);
        if (dm_perf_log_on()) {
            static unsigned checks, hits;
            hits += same;
            if (!(++checks & 65535u)) {
                VKLOG("OoT R11: verified pipeline reuse %u of 65536 lookups", hits);
                hits = 0;
            }
        }
        if (same) {
            g_eden_lk = k; g_eden_lp = candidate;
            if (sw2_perf_on()) g_s45_ring[g_s45_rw++ & 15u] = (typeof(g_s45_ring[0])){g_s45_kgen, c45, *d, candidate, g_s45_dver};
            return candidate;
        }
    }
#endif
    const unsigned ck = (unsigned)(fnv(0xcbf29ce484222325ull, &k, sizeof k) & 63u);
    if (g_ep_cache[ck].p && !memcmp(&g_ep_cache[ck].k, &k, sizeof k)) {
        g_eden_lk = k; g_eden_lp = g_ep_cache[ck].p;
#if defined(DM_SNAPRYU)
        if (recent && g_eden_lp != (void *)1) *recent = g_eden_lp;
#endif
        if (sw2_perf_on()) g_s45_ring[g_s45_rw++ & 15u] = (typeof(g_s45_ring[0])){g_s45_kgen, c45, *d, g_eden_lp, g_s45_dver};
        return g_eden_lp == (void *)1 ? NULL : g_eden_lp;
    }
    pthread_mutex_lock(&g_eden_mu); eden_pipe *e = nvn_hm_get(&g_eden_gp, &k); pthread_mutex_unlock(&g_eden_mu);
    if (!e) {
        uint64_t t80 = now_ns(); nvn_eden_pipeline *p = nvn_eden_graphics_pipeline(k.sh, d, &g_eden_q);
        __atomic_add_fetch(&g_r80_pso, 1, __ATOMIC_RELAXED); __atomic_add_fetch(&g_r80_pso_ns, now_ns() - t80, __ATOMIC_RELAXED);
        g_eden_kmiss++;
        if (p) {
            pthread_mutex_lock(&g_eden_mu); e = nvn_hm_get(&g_eden_pe, &p); pthread_mutex_unlock(&g_eden_mu);
            if (e) { if (++g_eden_kdup <= 16) eden_key_diff(&e->k0, &k); }
            else { e = calloc(1, sizeof *e); if (e) { e->p = p; e->k0 = k; pthread_mutex_lock(&g_eden_mu); nvn_hm_put(&g_eden_pe, &p, e); pthread_mutex_unlock(&g_eden_mu); } }
        }
        if ((g_eden_kmiss >= 256 && !(g_eden_kmiss & (g_eden_kmiss - 1))) || g_eden_kmiss % 4096 == 0)
            VKLOG("s21: replay pipeline keys: %llu made, %llu of them reached an Eden pipeline an earlier key made", (unsigned long long)g_eden_kmiss, (unsigned long long)g_eden_kdup);
        if (!e) { static int n; if (n++ < 16) VKLOG("[RED] Eden graphics pipeline not made: vertex %016llx fragment %016llx mesh %016llx (primitive %d)",
                  S.sh[0] ? (unsigned long long)S.sh[0]->key : 0ull, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, S.sh[4] ? (unsigned long long)S.sh[4]->key : 0ull, prim);
                  e = (void *)1; }
        pthread_mutex_lock(&g_eden_mu); nvn_hm_put(&g_eden_gp, &k, e); pthread_mutex_unlock(&g_eden_mu);
        __atomic_add_fetch(&g_vkst.pipes_built, 1, __ATOMIC_RELAXED);
    }
    g_ep_cache[ck].k = k; g_ep_cache[ck].p = e;
#if defined(DM_SNAPRYU)
    if (recent && e != (void *)1) *recent = e;
#endif
    g_eden_lk = k; g_eden_lp = e;
    if (sw2_perf_on()) g_s45_ring[g_s45_rw++ & 15u] = (typeof(g_s45_ring[0])){g_s45_kgen, c45, *d, e, g_s45_dver};
    return e == (void *)1 ? NULL : e;
}
static void ir_dump_shader(nvn_eden_shader *es, uint64_t key, const char *label) {
    if (!es) return;
    static int mode = -1; static uint64_t want;
    if (mode < 0) {
        const char *ev = getenv("DM_NVN2_IR_DUMP");
        if (!ev || !*ev || !strcmp(ev, "0") || !strcasecmp(ev, "off") || !strcasecmp(ev, "false")) mode = 0;
        else if (!strcmp(ev, "1") || !strcasecmp(ev, "all") || !strcasecmp(ev, "true") || !strcasecmp(ev, "on")) mode = 1;
        else { want = strtoull(ev, NULL, 16); mode = want ? 2 : 0; }
    }
    static int dumped;
    if ((mode == 1 && dumped < 64) || (mode == 2 && key == want)) {
        dumped++;
        const int ok = nvn_eden_dump_ir(es, &g_eden_q, key);
        LOG("[nvn] [vk] IR dump: %s shader %016llx (Eden hash %016llx): IR %s", label, (unsigned long long)key, (unsigned long long)nvn_eden_shader_hash(es),
            ok ? "written to the log folder's nvn2_ir_<key>.txt" : "NOT written");
    }
}
static eden_pipe *eden_compute(vkshader_t *cs) {
    const unsigned ck = (unsigned)(((uintptr_t)cs->eden >> 4) & 15u);
    if (g_ec_cache[ck].p && g_ec_cache[ck].sh == cs->eden) return g_ec_cache[ck].p == (void *)1 ? NULL : g_ec_cache[ck].p;
    pthread_mutex_lock(&g_eden_mu); eden_pipe *e = nvn_hm_get(&g_eden_cp, &cs->eden); pthread_mutex_unlock(&g_eden_mu);
    if (!e) {
        if (cs->eden) ir_dump_shader(cs->eden, cs->key, "compute");
        uint64_t t80 = now_ns(); nvn_eden_pipeline *p = nvn_eden_compute_pipeline(cs->eden, &g_eden_q);
        __atomic_add_fetch(&g_r80_pso, 1, __ATOMIC_RELAXED); __atomic_add_fetch(&g_r80_pso_ns, now_ns() - t80, __ATOMIC_RELAXED);
        if (p) { e = calloc(1, sizeof *e); if (e) e->p = p; }
        if (!e) { LOG("[RED] [vk] Eden compute pipeline not made: %016llx", (unsigned long long)cs->key); e = (void *)1; }
        pthread_mutex_lock(&g_eden_mu); nvn_hm_put(&g_eden_cp, &cs->eden, e); pthread_mutex_unlock(&g_eden_mu);
    }
    g_ec_cache[ck].sh = cs->eden; g_ec_cache[ck].p = e;
    return e == (void *)1 ? NULL : e;
}

// ---- host-visible rings with device addresses (descriptor buffer pipelines) ----
enum { EDEN_CHUNK = 4 << 20, EDEN_NCHUNK = 64 };
typedef struct { VkBuffer b; VkDeviceMemory m; uint8_t *p; VkDeviceAddress a; uint64_t tag; } eden_chunk;
typedef struct { VkBufferUsageFlags usage; eden_chunk c[EDEN_NCHUNK]; int n, cur; VkDeviceSize used; } eden_ring;
static eden_ring g_eden_dring = {VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
                 g_eden_uring = {VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
static VkDeviceAddress eden_bda(VkBuffer b) { VkBufferDeviceAddressInfo i = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, b}; return vkGetBufferDeviceAddress(V.dev, &i); }
static int eden_chunk_new(eden_ring *r) {
    if (r->n == EDEN_NCHUNK) return 0;
    eden_chunk *c = &r->c[r->n]; memset(c, 0, sizeof *c);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, EDEN_CHUNK, r->usage, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &c->b)) return 0;
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, c->b, &req);
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &af, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
    if (vkAllocateMemory(V.dev, &ai, NULL, &c->m)) { vkDestroyBuffer(V.dev, c->b, NULL); return 0; }
    void *p; if (vkBindBufferMemory(V.dev, c->b, c->m, 0) || vkMapMemory(V.dev, c->m, 0, VK_WHOLE_SIZE, 0, &p)) { vkDestroyBuffer(V.dev, c->b, NULL); vkFreeMemory(V.dev, c->m, NULL); return 0; }
    c->p = p; c->a = eden_bda(c->b); r->n++; return 1;
}
static uint8_t *eden_ring_alloc(eden_ring *r, VkDeviceSize n, VkDeviceSize al, VkBuffer *buf, VkDeviceSize *off, VkDeviceAddress *base) {
    if (!al) al = 16; if (n + al > EDEN_CHUNK) return NULL;
    for (int tries = 0; tries < 2; tries++) {
        if (r->n) { eden_chunk *c = &r->c[r->cur]; VkDeviceSize a0 = c->a + r->used, o = ((a0 + al - 1) & ~(al - 1)) - c->a;
            if (o + n <= EDEN_CHUNK) { r->used = o + n; c->tag = mtl_last_fence() + 1; *buf = c->b; *off = o; *base = c->a; return c->p + o; } }
        uint64_t done = vk_fence_done(); int next = -1;
        for (int i = 1; i <= r->n && next < 0; i++) { int j = (r->cur + i) % r->n; if (r->n && j != r->cur && r->c[j].tag <= done) next = j; }
        if (next < 0 && eden_chunk_new(r)) next = r->n - 1;
        if (next < 0 && !r->n) return NULL;
        if (next < 0) { int j = (r->cur + 1) % r->n; VKRED_ONCE(164, "Eden descriptor memory: all %d chunks in use, waiting for the GPU", r->n); mtl_wait(r->c[j].tag, 5000000000ull); if (r->c[j].tag > vk_fence_done()) return NULL; next = j; }
        r->cur = next; r->used = 0;
    }
    return NULL;
}

// ---- set 0: one payload entry per descriptor element ----
static int g_eden_dbuf_bad;
static void eden_addr_copy(eden_entry *e, const void *src, VkDeviceSize n, VkDeviceSize al) {
    VkBuffer b; VkDeviceSize o; VkDeviceAddress a; uint8_t *p = eden_ring_alloc(&g_eden_uring, n, al, &b, &o, &a);
    if (!p) { g_eden_dbuf_bad = 1; e->addr.address = 0; e->addr.range = VK_WHOLE_SIZE; e->addr.format = VK_FORMAT_UNDEFINED; return; }
    memcpy(p, src, n); e->addr.address = a + o; e->addr.range = n; e->addr.format = VK_FORMAT_UNDEFINED;
}
static void eden_addr_of(eden_entry *e, const VkDescriptorBufferInfo *bi, VkFormat fmt) {
    if (!bi->buffer || bi->buffer == vk_zero_buffer() || bi->buffer == vk_wsink_buffer()) { e->addr.address = 0; e->addr.range = VK_WHOLE_SIZE; e->addr.format = fmt; return; }
    VkDeviceAddress a = eden_bda(bi->buffer); e->addr.address = a ? a + bi->offset : 0; e->addr.range = a ? bi->range : VK_WHOLE_SIZE; e->addr.format = fmt;
}
// s45 (DM_VK_S45 & 8): a graphics stage's driver segment (c0, c2, push bank) as drv_shared made it last
typedef struct { int ok, hv, tb, sb, bank, sboff; VkDeviceSize dsz; uint32_t binst; uint64_t epoch, bind, ubo, ubd, tex, list, h; VkBuffer b; VkDeviceSize o; } s45_dm_t;
static s45_dm_t g_s45_dm[5][3];
static uint64_t s45_drv_hash(int st, int bank) { uint8_t d[0x1000]; drv_segment(st, bank, d); return fnv(0xcbf29ce484222325ull, d, drv_segment_size(st, bank)); }
static void s45_drv(int st, int bank, VkBuffer *buf, VkDeviceSize *off) {
    const int pbank = is_push_bank(bank);
    if (!(g_s45_on & 8) || st < 0 || st > 4 || (bank != 0 && bank != 2 && !(pbank && sw2_perf_on())) || g_x_nodrvc) { drv_shared(st, bank, buf, off); return; }
    const int slot = bank == 0 ? 0 : bank == 2 ? 1 : 2;
    const int sboff = bank == 0 ? storage_table_offset(st) : 0;
    const VkDeviceSize dsz = drv_segment_size(st, bank);
    s45_dm_t *m = &g_s45_dm[st][slot];
    int hit = m->ok && m->bank == bank && m->sboff == sboff && m->dsz == dsz && m->epoch == g_set_epoch && m->bind == g_bind_gen[st] && (pbank || m->binst == g_draw_binst) &&
              (bank == 0 || pbank || (m->ubo == g_ubo_gen[st] && m->ubd == g_ubd_gen && m->tex == g_tex_gen && m->tb == S.tex_base && m->sb == S.samp_base && m->list == g_s45_list));
    if (hit && !g_s45_verify) { *buf = m->b; *off = m->o; g_s45_nd[0]++; return; }
    drv_shared(st, bank, buf, off);
    uint64_t h = g_s45_verify ? s45_drv_hash(st, bank) : 0;
    if (hit) { g_s45_nd[0]++; if (m->hv && h != m->h && ++g_s45_bad[2] <= 8) VKLOG("[RED] s45: driver segment mismatch %llu: stage %d c%d changed with its generations the same", (unsigned long long)g_s45_bad[2], st, bank); }
    else g_s45_nd[1]++;
    m->ok = 1; m->bank = bank; m->sboff = sboff; m->dsz = dsz; m->epoch = g_set_epoch; m->bind = g_bind_gen[st]; m->binst = g_draw_binst; m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; m->tex = g_tex_gen;
    m->tb = S.tex_base; m->sb = S.samp_base; m->list = g_s45_list; m->b = *buf; m->o = *off; m->h = h; m->hv = g_s45_verify;
}
#if defined(DM_SNAPRYU)
#include "oot_atomic.h"
#endif
static void eden_ubo(int st, uint32_t bank, eden_entry *e, int dbuf) {
    const VkDeviceSize ual = V.props.limits.minUniformBufferOffsetAlignment ? V.props.limits.minUniformBufferOffsetAlignment : 256;
    if (bank == 0 || bank == 2) {   // the driver's c0 / c2 segment
        const VkDeviceSize dsz = drv_segment_size(st, (int)bank);
        if (!dbuf) { VkBuffer b; VkDeviceSize o; s45_drv(st, (int)bank, &b, &o); e->buffer = (VkDescriptorBufferInfo){b, o, dsz}; return; }
        uint8_t d[0x1000]; drv_segment(st, (int)bank, d); eden_addr_copy(e, d, dsz, ual);
        if (g_drv_fresh && st == 5 && bank == 0 && e->addr.address) {   // r75: the indirect counts go into this copy
            g_drv_lb = g_eden_uring.c[g_eden_uring.cur].b; g_drv_lo = e->addr.address - g_eden_uring.c[g_eden_uring.cur].a; }
        return;
    }
    if (is_push_bank((int)bank)) {
        const VkDeviceSize psz = drv_segment_size(st, (int)bank);
        if (!dbuf) { VkBuffer b; VkDeviceSize o; s45_drv(st, (int)bank, &b, &o); e->buffer = (VkDescriptorBufferInfo){b, o, psz}; }
        else { uint8_t d[0x1000]; drv_segment(st, (int)bank, d); eden_addr_copy(e, d, psz, ual); }
        static int said; if (!said++) VKLOG("NVN2: push constants bound as c[%u] for Eden (stage %d)", bank, st);
        return;
    }
    if (bank == 1) { VkBuffer b; VkDeviceSize o, n; vk_shader_c1(S.sh[st], &b, &o, &n);
        if (!dbuf) { e->buffer = (VkDescriptorBufferInfo){b, o, n}; return; }
        const vkshader_t *s = S.sh[st]; if (s && s->c1 && s->c1_len) { static uint8_t c[65536]; uint32_t len = s->c1_len > sizeof c ? (uint32_t)sizeof c : s->c1_len, al = (len + 255) & ~255u;
            memset(c, 0, al); memcpy(c, s->c1, len); eden_addr_copy(e, c, al, ual); }
        else { e->addr.address = 0; e->addr.range = VK_WHOLE_SIZE; e->addr.format = VK_FORMAT_UNDEFINED; }
        return; }
    dmsv_bind tb; memset(&tb, 0, sizeof tb); tb.kind = RK_CBUF; tb.desc = RD_UBO; tb.reg = (int16_t)(bank - 3);
    VkDescriptorBufferInfo bi; cbuf_desc(st, S.sh[st], &tb, &bi);
#if defined(DM_SNAPRYU)
    if (st == 5 && oot_at.collecting && bank - 3 < 16) {
        const p_bind_buf *u = &S.ubo[5][bank - 3];
        // Snapshotted or shadowed uniforms already point at private scratch.
        // Only actual bindings into guest memory can alias staged writes.
        VkBuffer ub; VkDeviceSize uo;
        if (u->addr && u->size && vk_buf_at(u->addr, 1, &ub, &uo) && ub == bi.buffer)
            oot_atomic_exclude(u->addr, u->size);
    }
#endif
    if (!dbuf) { e->buffer = bi; return; }
    const p_bind_buf *u = bank - 3 < 16 ? &S.ubo[st][bank - 3] : NULL;
    uint64_t ua = u ? u->addr : 0;
    vkpool_t *p = ua ? vk_pool_of(ua, 1) : NULL;
    if (!p && ua && dm_sdk_ounce()) {
        uint64_t av = 0, pa = nvn_vpool_phys(ua, &av);
        if (pa && av) { p = vk_pool_of(pa, 1); if (p) ua = pa; }
    }
    const uint8_t *sn = u && ua ? ubosnap_bytes(st, (int)(bank - 3), ua, bi.range) : NULL;
    if (p && !sn && bi.buffer == p->buf) { eden_addr_of(e, &bi, VK_FORMAT_UNDEFINED); return; }
    if (p && u && u->addr) {
        uint64_t n = bi.range; static uint8_t c[65536 + 256]; if (n > sizeof c) n = sizeof c;
        if (sn) vk_ubd_read_from(u->addr, n, c, sn); else vk_ubd_read(u->addr, n, c);
        eden_addr_copy(e, c, n, ual); return;
    }
    eden_addr_of(e, &bi, VK_FORMAT_UNDEFINED);
}

// Track which SSBO ranges compute shaders write (for meterfix strict writer detection)
enum { CSW_N = 256 };
static struct { uint64_t key, lo, hi; } g_csw[CSW_N];
static uint32_t g_csw_w;
static void cs_written_note(uint64_t key, uint64_t a, uint64_t n) {
    if (!key || !a || !n) return;
    const uint64_t hi = a + n;
    for (int i = 0; i < 8; i++) {
        const uint32_t j = (g_csw_w - 1u - (uint32_t)i) & (CSW_N - 1);
        if (g_csw[j].key == key && g_csw[j].lo <= a && hi <= g_csw[j].hi) return;
    }
    g_csw[g_csw_w++ & (CSW_N - 1)] = (typeof(g_csw[0])){key, a, hi};
}
static int cs_writes(uint64_t key, uint64_t a, uint64_t n) {
    const uint64_t hi = a + n;
    for (int i = 0; i < CSW_N; i++) if (g_csw[i].key == key && g_csw[i].lo < hi && a < g_csw[i].hi) return 1;
    return 0;
}

static uint64_t g_sd_zero[6], g_sd_cut[6], g_sd_logged_sum, g_sd_t;
static void eden_ssbo_diag(int st, const nvn_eden_bind *b, uint32_t k, uint32_t off, uint64_t a, uint64_t req, uint64_t bound, int zero) {
    if (!dm_mem_diag_on() || st < 0 || st > 5) return;
    if (zero) g_sd_zero[st]++; else g_sd_cut[st]++;
    static uint64_t seen[4096]; static int nseen;
    const uint64_t id = ((uint64_t)(uintptr_t)b * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)k << 1) ^ (uint64_t)zero;
    int known = 0; for (int i = 0; i < nseen && !known; i++) known = seen[i] == id;
    if (!known && nseen < 4096) { seen[nseen++] = id;
        const vkshader_t *sh = S.sh[st];
        VKLOG("NVN2 SSBO: stage %d shader %016llx slot %u (c%u+%#x, bind %p)%s: address %#llx, asked %#llx bytes, bound %#llx (%s)", st, (unsigned long long)(sh ? sh->key : 0),
              (unsigned)(b->first_entry + k), b->cbuf, off, (const void *)b, b->is_written ? " written" : "", (unsigned long long)a, (unsigned long long)req,
              (unsigned long long)bound, zero ? (a ? "outside every pool: stand-in" : "address 0: stand-in") : "cut at the pool chunk's end"); }
    const uint64_t now = now_ns(); uint64_t sum = 0; for (int i = 0; i < 6; i++) sum += g_sd_zero[i] + g_sd_cut[i];
    if (sum != g_sd_logged_sum && now - g_sd_t >= 30000000000ull) { g_sd_t = now; g_sd_logged_sum = sum;
        VKLOG("NVN2 SSBO binds so far, stand-in / cut per stage (vertex, fragment, geometry, tess control, tess eval, compute): %llu/%llu %llu/%llu %llu/%llu %llu/%llu %llu/%llu %llu/%llu",
              (unsigned long long)g_sd_zero[0], (unsigned long long)g_sd_cut[0], (unsigned long long)g_sd_zero[1], (unsigned long long)g_sd_cut[1], (unsigned long long)g_sd_zero[2],
              (unsigned long long)g_sd_cut[2], (unsigned long long)g_sd_zero[3], (unsigned long long)g_sd_cut[3], (unsigned long long)g_sd_zero[4], (unsigned long long)g_sd_cut[4],
              (unsigned long long)g_sd_zero[5], (unsigned long long)g_sd_cut[5]); }
}

typedef struct {
    unsigned mode, bindings;
    VkBuffer buffer;
    VkDeviceSize offset;
    uint64_t address, pool_base, pool_serial;
    int copied;
} eden_meter_binding;
static eden_meter_binding *g_eden_meter;
#if defined(DM_SNAPRYU)
// v131072 cube_map_probe_analyze. It only atomically adds four floats to
// bytes [128,144) of a 192-byte block. sky_analyze uses a separate region
// of this same block. All other fields, including padding, are live inputs.
#define OOT_CUBE_ANALYZE UINT64_C(0x1bba09ec4bc8ff67)
#define OOT_SKY_ANALYZE UINT64_C(0x21d9f83e6027c565)
typedef struct {
    VkBuffer buf;
    VkDeviceSize off;
    unsigned writes;
    uint64_t serial;
    uint32_t sky_base;
    eden_entry *binding;
    int dbuf;
} oot_cube_target;
static _Thread_local oot_cube_target *oot_cube_pending;
// Only the render submission owning these scratch bytes may use this view.
// The game can clear the imported pool while the GPU is still drawing.
typedef struct {
    VkDescriptorBufferInfo storage;
    VkBuffer original;
    VkDeviceSize offset;
    uint64_t serial, session, frame, fence;
    int published;
} oot_sky_view;
static _Thread_local oot_sky_view oot_lit;

static int oot_sky_reader(int stage, unsigned bank, uint32_t field) {
    return bank == 0 && ((stage == 0 && field == 0x110) ||
                        (stage == 1 && (field == 0x510 || field == 0x530)) ||
                        (stage == 4 && field == 0x770));
}

extern uint64_t nvnh_title_session(void);
static int oot_sky_match(const oot_sky_view *v, VkBuffer buf, uint64_t off, uint64_t serial) {
    return v->published && v->original == buf && v->offset == off && v->serial == serial &&
           v->frame == g_tex_frame && v->fence == mtl_last_fence() + 1 &&
           v->session == nvnh_title_session() && nvnh_oot_gpu_active();
}

static int oot_cube_extent(uint64_t key, unsigned bank, uint32_t field, uint64_t req, uint64_t n,
                           uint64_t addr, uint64_t off, uint64_t alignment) {
    const int exact = (key == OOT_CUBE_ANALYZE && field == 0x30) ||
                      (key == OOT_SKY_ANALYZE && field == 0x20);
    return !bank && exact && req == 192 && n == req && addr && !(addr & 15) &&
           !(off & 3) && alignment && !(off % alignment) && off <= UINT64_MAX - 192;
}
#endif
static uint64_t g_eden_cs_key;   // the NVN key of the dispatch whose bindings eden_payload is making (eden_dispatch_prep; 0 for draws)

static void eden_scan_large_ptr_block(const void *ptr, size_t bytes, uint64_t llo, uint64_t lhi, int chase) {
    const uint64_t *w = (const uint64_t *)ptr;
    const size_t nw = bytes >> 3;
    uint64_t last_chunk = ~0ull;
    for (size_t i = 0; i < nw; i++) {
        const uint64_t v = w[i];
        if (v < llo || v >= lhi) continue;
        const uint64_t ck = v >> 26;
        if (ck != last_chunk) {
            last_chunk = ck;
            vk_pool_note_addr((const void *)(uintptr_t)v, 1);
        }
        if (chase && !(v & 7ull) && vk_pool_has(v, 256)) {
            eden_scan_large_ptr_block((const void *)(uintptr_t)v, 256, llo, lhi, 0);
        }
    }
}

static void eden_note_large_gmem_ptrs(int st) {
    uint64_t llo = 0, lhi = 0;
    if (st < 0 || st > 5 || !vk_pool_has_large_addr(&llo, &lhi)) return;
    static uint64_t last_sig[6];
    const uint64_t sig = (g_ubo_gen[st] * 0x9E3779B97F4A7C15ull) ^ g_bind_gen[st] ^ (g_set_epoch << 32);
    if (sig && last_sig[st] == sig) return;
    last_sig[st] = sig;
    if (st == 5) eden_scan_large_ptr_block(S.push_cs, sizeof S.push_cs, llo, lhi, 1);
    else eden_scan_large_ptr_block(S.push_gfx, sizeof S.push_gfx, llo, lhi, 1);
    for (int u = 0; u < 14; u++) {
        const uint64_t ua = S.ubo[st][u].addr, usz = S.ubo[st][u].size;
        if (!ua || !usz) continue;
        const size_t n = usz > 16384 ? 16384 : (size_t)(usz & ~7ull);
        if (!n) continue;
        const uint8_t *sn = ubosnap_bytes(st, u, ua, n);
        if (sn) eden_scan_large_ptr_block(sn, n, llo, lhi, 1);
        else if (!(ua & 7ull) && vk_pool_has(ua, n)) eden_scan_large_ptr_block((const void *)(uintptr_t)ua, n, llo, lhi, 1);
    }
    for (int r = 0; r < 16; r++) {
        const uint64_t sa = S.ssbo[st][r].addr, ssz = S.ssbo[st][r].size;
        if (!sa) continue;
        if (sa >= llo && sa < lhi) vk_pool_note_addr((const void *)(uintptr_t)sa, 1);
        const size_t n = ssz > 4096 ? 4096 : (size_t)(ssz & ~7ull);
        if (n && !(sa & 7ull) && vk_pool_has(sa, n)) eden_scan_large_ptr_block((const void *)(uintptr_t)sa, n, llo, lhi, 0);
    }
}

static void eden_ssbo(int st, const nvn_eden_bind *b, uint32_t k, eden_entry *e, int dbuf) {
    if (b->cbuf == 0xFE) {   // NVN2 mesh draw args scratch buffer (draw_mesh_tasks)
        VkDescriptorBufferInfo bi = mesh_draw_args.buffer ? mesh_draw_args : (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 16};
        if (!dbuf) e->buffer = bi; else eden_addr_of(e, &bi, VK_FORMAT_UNDEFINED);
        return;
    }
#if defined(DM_SNAPRYU)
    if (st == 5 && oot_at.collecting && b->cbuf == 0xFF) {
        if (oot_at.raw) oot_at.unsafe = 1;
        oot_at.raw = e;
        if (oot_at.trace) VKLOG("OoT bind %016llx raw: writes=%d atomic=%d proven read only=%d",
            (unsigned long long)g_eden_cs_key, b->is_written, b->is_atomic, b->raw_readonly);
    }
#endif
    if (b->cbuf == 0xFF) {   // NVN2 raw global memory: reserved pool table (shader_info.h GMEM_MAP_CBUF_INDEX; gfx_vk_core.c vk_gmem_map)
        eden_note_large_gmem_ptrs(st);
        VkBuffer buf; VkDeviceSize n; VkDescriptorBufferInfo bi = {vk_zero_buffer(), 0, 65536};
        if (vk_gmem_map(&buf, &n)) bi = (VkDescriptorBufferInfo){buf, 0, n};
#if defined(DM_SNAPRYU)
        if (st == 5 && oot_at.collecting) oot_at.table = bi.buffer;
#endif
        if (!dbuf) e->buffer = bi; else eden_addr_of(e, &bi, VK_FORMAT_UNDEFINED);
        return;
    }
    uint32_t off = b->offset + 16 * k;   // [B7: arrays of storage buffers]
    uint64_t a = (uint64_t)eden_cbuf_word(st, b->cbuf, off) | (uint64_t)eden_cbuf_word(st, b->cbuf, off + 4) << 32, n = eden_cbuf_word(st, b->cbuf, off + 8);
    if (st == 5 && b->is_written && g_eden_cs_key) cs_written_note(g_eden_cs_key, a, n);
    const int is_ind = b->indirect_offset != ~0u && dm_sdk_ounce();
    if (is_ind) {
        static uint64_t ind_n, ind_null; static int ind_logged;
        const uint64_t table = a;
#if defined(DM_SNAPRYU)
        if (st == 5 && table && oot_at.collecting) oot_atomic_exclude(table + b->indirect_offset, 8);
#endif
        n = b->is_written ? 8ull << 20 : 0;
        a = table ? eden_q_read_u64(NULL, table + b->indirect_offset) : 0;
        ind_n++; if (!a) ind_null++;
        if (!ind_logged || (!a && ind_null == 1)) { ind_logged = 1;
            VKLOG("NVN2: indirect storage buffer bound (pointer read from memory): stage %d, table %#llx + %#x -> %#llx%s (%llu so far, %llu null)", st, (unsigned long long)table,
                  b->indirect_offset, (unsigned long long)a, b->is_written ? ", written" : "", (unsigned long long)ind_n, (unsigned long long)ind_null); }
    }
    vkpool_t *p = a ? ((n ? vk_pool_of(a, n) : NULL) ?: vk_pool_of(a, 1)) : NULL;
    if (!p && a && dm_sdk_ounce()) {
        uint64_t pavail = 0, pa = nvn_vpool_phys(a, &pavail);
        if (pa && pavail) {
            const uint64_t want = n && n < pavail ? n : pavail;
            p = vk_pool_of(pa, want) ?: vk_pool_of(pa, 1);
            if (p) { a = pa; if (!n || n > pavail) n = pavail; }
        }
    }
    VkDescriptorBufferInfo bi = {b->is_written ? vk_wsink_buffer() : vk_zero_buffer(), 0, 65536};
    const uint64_t req = n;
#if defined(DM_SNAPRYU)
    if (st == 5 && oot_cube_pending && (b->is_written || b->is_atomic))
        ++oot_cube_pending->writes;
#endif
    if (!p && dm_sdk_ounce()) eden_ssbo_diag(st, b, k, off, a, req, 0, 1);
    if (p) {
        VkDeviceSize o = a - p->lo, al = V.props.limits.minStorageBufferOffsetAlignment ? V.props.limits.minStorageBufferOffsetAlignment : 16;
        if (req && o + req > p->hi - p->lo && dm_sdk_ounce()) eden_ssbo_diag(st, b, k, off, a, req, p->hi - p->lo - o, 0);
        if (!n || o + n > p->hi - p->lo) n = p->hi - p->lo - o;
        const VkDeviceSize mx = V.props.limits.maxStorageBufferRange;
        if (mx > al && n + o % al > mx) n = mx - o % al;
        bi = (VkDescriptorBufferInfo){p->buf, o - o % al, n + o % al};
#if defined(DM_SNAPRYU)
        if (st == 5 && oot_cube_pending && b->is_written && b->is_atomic && !is_ind &&
            b->indirect_offset == ~0u && !k && b->count == 1 && p->zero_copy &&
            !p->shadow && !p->bridge && !(p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) &&
            oot_cube_extent(g_eden_cs_key, b->cbuf, off, req, n, a, o, al)) {
            oot_cube_pending->buf = p->buf;
            oot_cube_pending->off = o + 128;
            oot_cube_pending->serial = p->serial;
            oot_cube_pending->binding = e;
            oot_cube_pending->dbuf = dbuf;
        }
        if (oot_lit.published && p->buf == oot_lit.original) {
            if (b->is_written || b->is_atomic) {
                if (o < oot_lit.offset + 192 && n > (o < oot_lit.offset ? oot_lit.offset - o : 0))
                    oot_lit.published = 0;
            } else if (req == 192 && n == req && !k && b->count == 1 && !is_ind &&
                       b->indirect_offset == ~0u && p->zero_copy && !p->shadow && !p->bridge &&
                       !(p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) && oot_sky_reader(st, b->cbuf, off) &&
                       oot_sky_match(&oot_lit, p->buf, o, p->serial)) {
                bi = oot_lit.storage;
                static _Thread_local unsigned stages;
                if (!(stages & (1u << st))) {
                    VKLOG("OoT R13: sky view for draw stage %d, 192 bytes", st);
                    stages |= 1u << st;
                }
            }
        }
#endif
        if (st == 5 && b->is_written && g_eden_cs_key) vk_pool_id_ssbo(g_eden_cs_key, a, n);
        if ((b->is_written || b->is_atomic) && S.sh[st]) crumb_writer(a, n, S.sh[st]->key);
        uint64_t reach = 0;
        const int has_reach = st == 5 && b->is_written && !g_dispatch_ind && nvn_eden_ssbo_reach(b, g_dispatch, &reach);
        if (st == 5 && g_eden_meter && p->buf && b->is_written && b->is_atomic &&
            b->indirect_offset == ~0u && (!has_reach || reach >= NVN_METER_BYTES) &&
            nvn_meter_extent(a, req, n, o)) {
            if (++g_eden_meter->bindings == 1) {
                g_eden_meter->buffer = p->buf;
                g_eden_meter->offset = o;
                g_eden_meter->address = a;
                g_eden_meter->pool_base = p->base;
                g_eden_meter->pool_serial = p->serial;
                g_eden_meter->copied = !p->zero_copy && !p->bridge;
            }
        }
        vk_ssbo_bound(st, a, n, b->is_written || b->is_atomic, is_ind, has_reach, reach);
#if defined(DM_SNAPRYU)
        if (st == 5) {
            if (oot_at.trace) VKLOG("OoT bind %016llx: bank %u +%x B, %llu B requested, %llu B bound, write=%d atomic=%d import=%d",
                (unsigned long long)g_eden_cs_key, b->cbuf, off, (unsigned long long)req, (unsigned long long)bi.range,
                b->is_written, b->is_atomic, p->zero_copy);
            oot_atomic_add(p, bi, e, b->is_written && b->is_atomic);
        }
#endif
    }
    if (!dbuf) e->buffer = bi; else eden_addr_of(e, &bi, VK_FORMAT_UNDEFINED);
}
static void eden_tbuf(int st, const nvn_eden_bind *b, uint32_t k, eden_entry *e, int dbuf) {
    uint64_t h = eden_handle(st, b, k); const view_t *v; const tex_t *t = NULL; int tid = (int)(h & 0xfffff), img = b->kind == NVN_EB_IMG_TBUF;
    int ok = tid && vk_tex_by_id(tid, &v, &t) && t && t->d.target == NVN_TEXTURE_TARGET_BUFFER;
    if (dbuf) {
        const vkfmt_t *f = ok ? vk_fmt(t->d.format) : NULL; VkBuffer buf; VkDeviceSize o; VkDescriptorBufferInfo bi = {VK_NULL_HANDLE, 0, 0};
        if (f && vk_buf_at((uint64_t)(uintptr_t)t->mem, t->L.size, &buf, &o)) {
            if (o % (V.props.limits.minTexelBufferOffsetAlignment ? V.props.limits.minTexelBufferOffsetAlignment : 1)) VKRED_ONCE(165, "a texel buffer below the texel buffer alignment in a descriptor buffer pipeline: read as null");
            else bi = (VkDescriptorBufferInfo){buf, o, t->L.size}; }
        eden_addr_of(e, &bi, f ? f->vk : VK_FORMAT_UNDEFINED);
    } else {
        VkBufferView bv = ok ? vk_tbuf_view(t) : VK_NULL_HANDLE;
        if (!bv && ok && !img) bv = vk_tbuf_copy_view(t);   // r75
        e->texel = bv ? bv : vk_dummy_tbuf(img);
    }
#if defined(DM_SNAPRYU)
    if (st == 5 && ok && oot_at.collecting) oot_atomic_exclude((uint64_t)(uintptr_t)t->mem, t->L.size);
#endif
    if (ok && img) vk_sub_wrote((uint64_t)(uintptr_t)t->mem, t->L.size);   // a storage texel buffer: copied back (copied pools)
}
static int eden_image_read_only(const nvn_eden_bind *b) {
    static int ro_on = -1;
    if (ro_on < 0) { const char *ev = getenv("DM_VK_STORAGE_RO"); ro_on = !(ev && *ev == '0'); }
    return b->kind == NVN_EB_IMG && !b->is_written && ro_on && dm_sdk_ounce();
}

static void xprobe_pass_end(void) {}   // diagnostic hook placeholder (no-op unless expoprobe active)

static void eden_image(int st, const nvn_eden_bind *b, uint32_t k, uint32_t bi, eden_entry *e) {
    dmsv_bind tb; memset(&tb, 0, sizeof tb); int storage = b->kind == NVN_EB_IMG;
    tb.kind = storage ? RK_IMG : RK_TEX; tb.desc = 0xff;
    tb.dim = b->dim; tb.flags = (uint8_t)((b->arrayed ? 1 : 0) | (b->is_ms ? 2 : 0)); tb.binding = (uint16_t)bi; tb.samp = RS_TEX;
    uint64_t h = eden_handle(st, b, k);
    if (!storage && b->handle_info && b->count > 1 && b->is_depth && (h & 0xfffff)) {
        const view_t *dv = NULL; const tex_t *dt = NULL;
        if (vk_tex_by_id((int)(h & 0xfffff), &dv, &dt) && dt) {
            const vkfmt_t *df = vk_fmt(dv && dv->set_format ? dv->format : (int)dt->d.format);
            if (!df || !df->depth) h = 0;
        }
    }
    g_storage_ro = eden_image_read_only(b);
    g_vk_storage_want = storage ? (int)b->img_format : 0;
    vkimg_t *chosen = NULL;
    tex_desc_for(st, &tb, h, &e->image, storage, &chosen);
    g_vk_storage_want = 0;
    g_storage_ro = 0;
    const uint64_t lkey = st == 5 && g_eden_cs_key ? g_eden_cs_key : (S.sh[st] ? S.sh[st]->key : 0);
    if (b->kind == NVN_EB_TEX && (st == 1 || st == 5) && lkey) {
        const enum oot_lighting_pass lp = vk_oot_lighting_pass(st, lkey);
        if (lp != OOT_LIGHT_NONE)
            e->image.sampler = vk_oot_lighting_sampler(lp, (int)(h >> 20), b->is_depth != 0, chosen ? chosen->aspect : 0, e->image.sampler);
    }
    // DM_VK_CULL_TEX_DIAG=1 or =<hex compute shader key> (off by default): log image bindings sampled/written by compute dispatches (up to 256 lines).
    if (g_eden_cs_key && dm_sdk_ounce()) {
        static int mode = -1; static uint64_t want;
        if (mode < 0) {
            const char *ev = getenv("DM_VK_CULL_TEX_DIAG");
            if (!ev || !*ev || !dm_env_bool("DM_VK_CULL_TEX_DIAG", 0)) mode = 0;
            else if (!strcmp(ev, "1") || !strcasecmp(ev, "all") || !strcasecmp(ev, "true") || !strcasecmp(ev, "on")) mode = 1;
            else { want = strtoull(ev, NULL, 16); mode = want ? 2 : 0; }
        }
        static const void *last[32]; static uint64_t last_key; static int nl;
        if (mode && (mode == 1 || g_eden_cs_key == want) && bi < 32 && nl < 256) {
            if (last_key != g_eden_cs_key) { memset(last, 0, sizeof last); last_key = g_eden_cs_key; }
            const view_t *v = NULL; const tex_t *t = NULL; vkimg_t *im = NULL;
            if ((h & 0xfffff) && vk_tex_by_id((int)(h & 0xfffff), &v, &t) && t) im = vk_tex_peek(t);
            if ((const void *)im != last[bi]) { last[bi] = im; nl++;
                extern uint64_t g_tex_frame;
                VKLOG("cull tex diag: dispatch %016llx binding %u (%s, dim %d%s) handle %#llx: %s%ux%ux%u levels %u nvn format %#x target %d samples %u, pool %p +%#llx; image %p %ux%ux%u, GPU-written %d, rendered at present %lld, made at present %llu (now %llu)%s",
                    (unsigned long long)g_eden_cs_key, bi, storage ? "image" : "sampled", b->dim, b->arrayed ? ", arrayed" : "", (unsigned long long)h, t ? "" : "no texture ",
                    t ? t->d.width : 0, t ? t->d.height : 0, t ? t->d.depth : 0, t ? t->d.levels : 0, t ? t->d.format : 0, t ? t->d.target : -1, t ? t->d.samples : 0,
                    t ? (const void *)t->pool : NULL, t ? (unsigned long long)t->off : 0ull, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->layers : 0, im ? im->gpu_w : 0,
                    im ? (long long)im->wpres - 1 : -2LL, im ? (unsigned long long)im->made : 0ull, (unsigned long long)g_tex_frame, im && im->wpres == 0 ? " [never rendered as this image]" : "");
            }
        }
    }
}

// 0: a descriptor could not be written (descriptor buffer memory), the draw is skipped
static int eden_payload(const nvn_eden_pipeline_info *pi, eden_entry *pay) {
    // PR #138: Detach writable aliases before collecting ANY sampled descriptors.
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *b = &pi->binds[i];
        if (b->kind != NVN_EB_IMG || eden_image_read_only(b)) continue;
        for (uint32_t k = 0; k < b->count && b->first_entry + k < EDEN_MAXE; k++) {
            int tid = (int)(eden_handle(b->nvn_stage, b, k) & 0xfffff);
            const tex_t *t = NULL; const view_t *v = NULL;
            if (tid && vk_tex_by_id(tid, &v, &t) && t) vk_tex_own(vk_tex(t));
        }
    }

    const int rd = g_rdiag > 0;
    int dbuf = pi->descriptor_buffer; g_eden_dbuf_bad = 0;
    if (dbuf && !V.has_bda) { VKRED_ONCE(166, "an Eden pipeline takes a descriptor buffer and the pools have no device addresses: its draws are skipped"); return 0; }
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *b = &pi->binds[i]; int st = b->nvn_stage;
        for (uint32_t k = 0; k < b->count && b->first_entry + k < EDEN_MAXE; k++) {
            const uint64_t rt = rd ? tick() : 0;
            eden_entry *e = &pay[b->first_entry + k]; memset(e, 0, sizeof *e);
            switch (b->kind) {
            case NVN_EB_UBO: eden_ubo(st, b->cbuf + k, e, dbuf); if (rd) { g_rd_ns[30] += tick() - rt; g_rd_n[30]++; } break;
            case NVN_EB_SSBO: eden_ssbo(st, b, k, e, dbuf); if (rd) { g_rd_ns[31] += tick() - rt; g_rd_n[31]++; } break;
            case NVN_EB_TBUF: case NVN_EB_IMG_TBUF: eden_tbuf(st, b, k, e, dbuf); if (rd) { g_rd_ns[32] += tick() - rt; g_rd_n[32]++; } break;
            default: eden_image(st, b, k, i, e); if (rd) { const int slot = b->kind == NVN_EB_IMG ? 34 : 33; g_rd_ns[slot] += tick() - rt; g_rd_n[slot]++; } break;
            }
        }
    }
    return !g_eden_dbuf_bad;
}

// Per-stage UBO-only incremental payload refresh (SW2_PERF)
typedef struct {
    eden_pipe *ep;
    uint32_t binst;
    int tb, sb;
    uint64_t epoch, ubd, tex, samp, list, subw;
    uint32_t pgen;
    uint64_t bind[5], ubo[5], stage_ubo_mask[5];
    int can_psc, psc_init;
    eden_entry pay[EDEN_PSC_MAXE];
} eden_pay_memo_t;
static eden_pay_memo_t g_pay_memo;

static void eden_pay_memo_setup(eden_pipe *ep) {
    const nvn_eden_pipeline_info *pi = &ep->pi;
    size_t clear_bytes = sizeof g_pay_memo;
#if defined(DM_SNAPRYU)
    // Only entries belonging to the new layout can be consumed. The
    // unused tail is cleared if it becomes visible on a later switch.
    if (nvnh_oot_gpu_active() && pi->num_entries <= EDEN_PSC_MAXE)
        clear_bytes = offsetof(eden_pay_memo_t, pay) + pi->num_entries * sizeof(eden_entry);
#endif
    memset(&g_pay_memo, 0, clear_bytes);
    g_pay_memo.ep = ep;
#if defined(DM_SNAPRYU)
    if (oot_light_c3(S.sh[1])) return;
#endif
    if (pi->descriptor_buffer || ep->s64w != 1 || pi->num_entries > EDEN_PSC_MAXE || pi->num_binds > 64) return;
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *b = &pi->binds[i];
        if (b->nvn_stage >= 5) return;
        if (b->kind == NVN_EB_UBO) g_pay_memo.stage_ubo_mask[b->nvn_stage] |= 1ull << i;
#if defined(DM_SNAPRYU)
        // A handle program may chase storage pointers or UBO words even
        // when the nominal bank is c0. A UBO-only refresh cannot update it.
        else if (b->handle_info && nvnh_oot_gpu_active()) return;
#endif
        else if (b->cbuf >= 3 || (b->has_secondary && b->secondary_cbuf >= 3) || b->handle_is_pointer || b->indirect_offset != ~0u) return;
    }
    g_pay_memo.can_psc = 1;
}

// s35: skip identical push descriptor updates on the graphics bind point
static int s35_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_S35", 1); return v; }
static int g_s35_pok; static uint64_t g_s35_pgen; static const void *g_s35_play; static uint32_t g_s35_pn; static eden_entry g_s35_ppay[EDEN_MAXE];
static VkPipeline g_s35_lastbound; static uint64_t g_s35_skip, g_s35_push, g_s35_ns[3];

static int eden_bind_set(VkCommandBuffer cb, eden_pipe *ep, const eden_entry *pay, VkPipelineBindPoint bp) {
    const nvn_eden_pipeline_info *pi = &ep->pi;
    if (!pi->set_layout) return 1;
    if (pi->push_descriptor) {
        if (bp != VK_PIPELINE_BIND_POINT_GRAPHICS) { nvn_eden_cmd_push_descriptors(cb, ep->p, pay); return 1; }
        size_t nb = sizeof *pay * (pi->num_entries < EDEN_MAXE ? pi->num_entries : EDEN_MAXE);
        if (s35_on() && g_s35_pok && g_s35_pgen == g_cmd_gen && g_s35_play == pi->layout && g_s35_pn == pi->num_entries && !memcmp(g_s35_ppay, pay, nb)) { g_s35_skip++; return 1; }
        nvn_eden_cmd_push_descriptors(cb, ep->p, pay); g_s35_push++;
        g_s35_pok = 1; g_s35_pgen = g_cmd_gen; g_s35_play = pi->layout; g_s35_pn = pi->num_entries; memcpy(g_s35_ppay, pay, nb);
        return 1;
    }
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) g_s35_pok = 0;
    if (pi->descriptor_buffer) {
        static uint64_t gen; static VkDeviceAddress bound;
        uint64_t al = nvn_eden_dbuf_alignment(); VkBuffer b; VkDeviceSize o; VkDeviceAddress a;
        uint8_t *p = al ? eden_ring_alloc(&g_eden_dring, pi->dbuf_size, al, &b, &o, &a) : NULL;
        if (!p) { VKRED_ONCE(167, "Eden descriptor buffer memory not available: draw skipped"); return 0; }
        nvn_eden_write_dbuf(ep->p, pay, p);
        int rebind = gen != g_cmd_gen || bound != a; gen = g_cmd_gen; bound = a;
        nvn_eden_cmd_dbuf(cb, ep->p, a, o, rebind); return 1;
    }
    uint64_t h = fnv(fnv(0xcbf29ce484222325ull, &pi->set_layout, sizeof pi->set_layout), pay, sizeof *pay * pi->num_entries); unsigned k = (unsigned)(h % SETC);
    VkDescriptorSet set;
    if (g_setc[k].epoch == g_set_epoch && g_setc[k].h == h && g_setc[k].l == (VkDescriptorSetLayout)pi->set_layout && !g_x_nosetc) { g_set_hits++; set = g_setc[k].set; }
    else { set = vk_alloc_set((VkDescriptorSetLayout)pi->set_layout); g_set_new++; nvn_eden_update_set(ep->p, set, pay);
           g_setc[k].h = h; g_setc[k].epoch = g_set_epoch; g_setc[k].l = (VkDescriptorSetLayout)pi->set_layout; g_setc[k].set = set; }
    vkCmdBindDescriptorSets(cb, bp, (VkPipelineLayout)pi->layout, 0, 1, &set, 0, NULL);
    return 1;
}

// ---- a draw (prepare_draw in Eden mode, after the pass is open); 1: everything bound, the caller draws ----
static struct { uint64_t gen; uint32_t n, vpm_gen; VkViewport vp; VkRect2D sc; } g_eden_vpm;
static struct { int ok; uint64_t gen, dver; nvn_eden_pipeline *p; nvn_eden_dyn o; nvn_eden_draw_state d; } g_s45_st;
static struct { uint64_t gen; float lo, hi; } g_s45_db = {~0ull};
static void s45_dbounds(VkCommandBuffer cb, float lo, float hi, int chain) {
    if ((g_s45_on & 4) && !g_s45_verify && chain && g_s45_db.gen == g_cmd_gen && g_s45_db.lo == lo && g_s45_db.hi == hi) return;
    vkCmdSetDepthBounds(cb, lo, hi); g_s45_db.gen = g_cmd_gen; g_s45_db.lo = lo; g_s45_db.hi = hi;
}
static struct { uint64_t gen; VkBuffer b; VkDeviceSize o, sz; uint32_t stride; int dyn; } g_eden_vbm[16];
static struct { uint64_t lo, hi; uint32_t pgen; VkBuffer b; } g_eden_vlk[4];
static uint32_t g_eden_vlk_next;
static int vbsize_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("DM_VK_VB_SIZE", 1); return v; }
static VkCullModeFlags eden_cull(uint32_t nvn) { return nvn == 1 ? VK_CULL_MODE_FRONT_BIT : nvn == 2 ? VK_CULL_MODE_BACK_BIT : nvn == 3 ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE; }

static void eden_prof(uint64_t pre, uint64_t key, uint64_t state, uint64_t vb) {
    static uint64_t n, s[4];
    s[0] += pre; s[1] += key; s[2] += state; s[3] += vb;
    if (!(++n & ((1u << 17) - 1))) {
        const double k = 1e3 * (1u << 17);
        VKLOG("Eden draw timing (last %u draws, us per draw): before %.2f, key %.2f, binds and state %.2f, vertex buffers %.2f", 1u << 17, s[0] / k, s[1] / k, s[2] / k, s[3] / k);
        VKLOG("s35: of those, us per draw: set 0 bind %.2f, set_dynamic %.2f, Eden state %.2f; set 0 pushes %llu, identical ones skipped %llu%s", g_s35_ns[0] / k, g_s35_ns[1] / k, g_s35_ns[2] / k,
              (unsigned long long)g_s35_push, (unsigned long long)g_s35_skip, s35_on() ? "" : " (DM_VK_S35=0)");
        memset(g_s35_ns, 0, sizeof g_s35_ns); g_s35_push = g_s35_skip = 0;
        VKLOG("s45: of those, pipeline key kept %llu, made %llu; Eden state kept %llu, recorded %llu; driver segments kept %llu, made %llu; mismatches %llu %llu %llu (fast paths 0x%x%s)",
              (unsigned long long)g_s45_nk[0], (unsigned long long)g_s45_nk[1], (unsigned long long)g_s45_ns[0], (unsigned long long)g_s45_ns[1], (unsigned long long)g_s45_nd[0],
              (unsigned long long)g_s45_nd[1], (unsigned long long)g_s45_bad[0], (unsigned long long)g_s45_bad[1], (unsigned long long)g_s45_bad[2], g_s45_on, g_s45_verify ? ", verified" : "");
        memset(g_s45_nk, 0, sizeof g_s45_nk); memset(g_s45_ns, 0, sizeof g_s45_ns); memset(g_s45_nd, 0, sizeof g_s45_nd);
        memset(s, 0, sizeof s);
    }
}

static int eden_draw(VkCommandBuffer cb, int prim, int indexed, int var, uint64_t t0, const p_draw *arrays, const p_draw_idx *elements) {
#if defined(DM_SNAPRYU)
    // Only the first 640-wide lighting read of a frame with a submitted prefix.
    // Never wait for a recording in progress or advance the completion index.
    if (g_oot_compute_fence && g_oot_compute_frame == g_tex_frame &&
        g_oot_compute_fence <= mtl_last_fence() && S.pass_w == 640 && oot_light_c3(S.sh[1])) {
        const uint64_t producer = g_oot_compute_fence;
        g_oot_compute_fence = 0;
        if (dm_env_bool("SNAPRYU_OOT_LIGHT_WAIT", 0) && vk_fence_done() < producer) {
            extern int mtl_wait(uint64_t, uint64_t);
            static unsigned waits, missed;
            const int ok = mtl_wait(producer, 12000000);
            missed += !ok;
            if (++waits == 1 || !(waits % 600))
                VKLOG("OoT R12: lighting waits %u, timeouts %u, width %d (SNAPRYU_OOT_LIGHT_WAIT=0 off)",
                      waits, missed, (int)S.pass_w);
        }
    }
#endif
    (void)arrays; (void)elements;
    if (!S.rp_pass) { g_vkst.skip_rt++; VKRED_ONCE(168, "Eden mode: a pass begun with dynamic rendering (Eden's pipelines are made against render pass objects): its draws are skipped"); return 0; }
    const int prof = draw_timers_on();
    const int rd = g_rdiag > 0;
    uint64_t tk0 = prof ? tick() : 0;
    uint64_t rt0 = rd ? tick() : 0;
    nvn_eden_draw_state d; eden_pipe *ep = eden_graphics(prim, &d);
    if (!ep || !eden_ready_w(ep, &d)) { g_vkst.skip_pipe++; return 0; }
    if (rd) { uint64_t tn = tick(); g_rd_ns[26] += tn - rt0; g_rd_n[26]++; rt0 = tn; }
    if (!ep->s64w) { int w = 0; for (uint32_t i = 0; i < ep->pi.num_binds; i++) { const nvn_eden_bind *b = &ep->pi.binds[i];
          w |= b->kind == NVN_EB_IMG || b->kind == NVN_EB_IMG_TBUF || (b->kind == NVN_EB_SSBO && b->is_written); } ep->s64w = w ? 2 : 1; }
    if (ep->s64w == 2) g_s64_pwrite = 1;
#if defined(DM_SNAPRYU)
    if (oot_pass.enabled || oot_mesh.next < oot_mesh.count) {
        if (!ep->oot_flags) ep->oot_flags = oot_mesh_pipeline_flags(&ep->pi);
        if (ep->oot_flags & OOT_PIPE_WRITE) {
            if (oot_mesh.next < oot_mesh.count) ++oot_mesh.writes;
            oot_mesh_drop();
            oot_pass_invalidate();
        }
    }
#endif
    const nvn_eden_pipeline_info *pi = &ep->pi;
    if (pi->layer_stages) {   // pkm2: an Eden shader that writes gl_Layer
        static const int nvn_of[4] = {0, 3, 4, 2}; int fresh = 0;
        for (int i = 0; i < 4; i++) if (pi->layer_stages >> i & 1) { vkshader_t *s = S.sh[nvn_of[i]]; if (s && !s->layer_out) { s->layer_out = 1; fresh = 1; } }
        if (fresh) { static int n; if (n++ < 16) VKLOG("pkm2: shader %016llx writes gl_Layer (Eden stages %#x): its passes are layered from the next one (r76)",
            (unsigned long long)(S.sh[0] ? S.sh[0]->key : 0), pi->layer_stages); } }
    static eden_entry pay_buf[EDEN_MAXE];
    const eden_entry *pay = pay_buf;
    uint64_t t1d = prof ? tick() : 0, ns_desc0 = g_vkst.ns_desc;
    int got_pay = 0;
    if (sw2_perf_on() && !g_var_now && !g_tracing && !g_x_nosetc && !g_x_nodrvc) {
        if (g_pay_memo.ep != ep) eden_pay_memo_setup(ep);
        if (g_pay_memo.can_psc) {
            const uint64_t sgen = __atomic_load_n(&g_samp_gen, __ATOMIC_RELAXED), subw = vk_sub_wver();
            const uint32_t pgen = vk_pool_gen();
            int base_same = g_pay_memo.psc_init && g_pay_memo.epoch == g_set_epoch && g_pay_memo.binst == g_draw_binst &&
                            g_pay_memo.tb == S.tex_base && g_pay_memo.sb == S.samp_base && g_pay_memo.ubd == g_ubd_gen &&
                            g_pay_memo.tex == g_tex_gen && g_pay_memo.samp == sgen && g_pay_memo.list == g_s45_list &&
                            g_pay_memo.subw == subw && g_pay_memo.pgen == pgen;
            for (int st = 0; base_same && st < 5; st++) base_same = g_pay_memo.bind[st] == g_bind_gen[st];
            if (base_same) {
                for (int st = 0; st < 5; st++) {
                    if (g_pay_memo.ubo[st] == g_ubo_gen[st]) continue;
                    uint64_t m = g_pay_memo.stage_ubo_mask[st];
                    while (m) {
                        uint32_t bi = (uint32_t)__builtin_ctzll(m); m &= m - 1;
                        const nvn_eden_bind *b = &pi->binds[bi];
                        for (uint32_t k = 0; k < b->count && b->first_entry + k < EDEN_PSC_MAXE; k++)
                            eden_ubo(st, b->cbuf + k, &g_pay_memo.pay[b->first_entry + k], 0);
                    }
                    g_pay_memo.ubo[st] = g_ubo_gen[st];
                }
                pay = g_pay_memo.pay;
                got_pay = 1;
            } else if (eden_payload(pi, g_pay_memo.pay)) {
                g_pay_memo.epoch = g_set_epoch; g_pay_memo.binst = g_draw_binst; g_pay_memo.tb = S.tex_base; g_pay_memo.sb = S.samp_base;
                g_pay_memo.ubd = g_ubd_gen; g_pay_memo.tex = g_tex_gen; g_pay_memo.samp = sgen; g_pay_memo.list = g_s45_list;
                g_pay_memo.subw = subw; g_pay_memo.pgen = pgen;
                for (int st = 0; st < 5; st++) { g_pay_memo.bind[st] = g_bind_gen[st]; g_pay_memo.ubo[st] = g_ubo_gen[st]; }
                g_pay_memo.psc_init = 1;
                pay = g_pay_memo.pay;
                got_pay = 1;
            } else { g_vkst.skip_pipe++; return 0; }
        }
    }
    if (!got_pay && !eden_payload(pi, pay_buf)) { g_vkst.skip_pipe++; return 0; }
    if (prof) g_vkst.ns_desc += tick() - t1d;
    if (rd) { uint64_t tn = tick(); g_rd_ns[27] += tn - rt0; g_rd_n[27]++; rt0 = tn; }
    g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
    { vkshader_t *s0 = eden_stage_sh(prim, 0), *s1 = eden_stage_sh(prim, 1), *s2 = eden_stage_sh(prim, 2), *s3 = eden_stage_sh(prim, 3), *s4 = eden_stage_sh(prim, 4);
      if (s0 || s1 || s4) {
          int32_t dc = arrays ? arrays->count : (elements ? elements->count : 0);
          int32_t df = arrays ? arrays->first : (elements ? elements->base_vertex : 0);
          uint64_t di = arrays ? arrays->ind : (elements ? elements->ind : 0);
          uint64_t dm = arrays ? arrays->mdi_cnt : (elements ? elements->mdi_cnt : 0);
          crumb_draw_ex(s0 ? s0->key : (s3 ? s3->key : 0), s1 ? s1->key : 0, s2 ? s2->key : (s4 ? s4->key : 0), dc, df, di, dm);
      } }
    VkPipeline p = eden_live_pipe(ep);
    int s45_chain = S.bound_pipe == g_s35_lastbound, s45_same = s45_chain && p == S.bound_pipe;
    if (p != S.bound_pipe) { if (S.bound_pipe != g_s35_lastbound) g_s35_pok = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); S.bound_pipe = p; g_r131.pipe++; }
    g_s35_lastbound = p;
    uint64_t s35a = prof ? tick() : 0;
    if (!eden_bind_set(cb, ep, pay, VK_PIPELINE_BIND_POINT_GRAPHICS)) { g_vkst.draws--; return 0; }
    if (prof) g_s35_ns[0] += tick() - s35a;
    g_bc.lay = VK_NULL_HANDLE;
    { uint64_t s35c = prof ? tick() : 0; set_dynamic(cb); if (prof) g_s35_ns[1] += tick() - s35c; }
    if (pi->num_viewports > 1 && (g_eden_vpm.gen != g_cmd_gen || g_eden_vpm.n != pi->num_viewports || g_eden_vpm.vpm_gen != S.vpm_gen ||
        memcmp(&g_eden_vpm.vp, &g_bc.vp, sizeof g_bc.vp) || memcmp(&g_eden_vpm.sc, &g_bc.sc, sizeof g_bc.sc))) {
        VkViewport vps[16]; VkRect2D scs[16]; uint32_t n = pi->num_viewports > 16 ? 16 : pi->num_viewports;
        for (uint32_t i = 0; i < n; i++) {
            vps[i] = ((S.vp_set | S.dr_m_set) >> i & 1) ? make_vk_viewport((int)i) : g_bc.vp;
            scs[i] = (S.sc_m_set >> i & 1) ? scissor_rect_i((int)i) : g_bc.sc;
        }
        vkCmdSetViewport(cb, 1, n - 1, vps + 1); vkCmdSetScissor(cb, 1, n - 1, scs + 1);
        g_eden_vpm.gen = g_cmd_gen; g_eden_vpm.n = pi->num_viewports; g_eden_vpm.vpm_gen = S.vpm_gen; g_eden_vpm.vp = g_bc.vp; g_eden_vpm.sc = g_bc.sc; }
    { float lo = S.db_lo < 0 ? 0 : S.db_lo > 1 ? 1 : S.db_lo, hi = S.db_hi < 0 ? 0 : S.db_hi > 1 ? 1 : S.db_hi; s45_dbounds(cb, lo, hi, s45_chain); }
    int has_depth = (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0, has_stencil = (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    int dt = has_depth && S.ds.dt, dw = S.ds.dw, df = S.ds.df, bias_en = (S.poly.offset_en & (S.poly.mode == 0 ? 1 : S.poly.mode == 1 ? 2 : 4)) != 0, deq = 0;
    if (var == 2) bias_en = 0;
    if (dt && dw) { if (df == 2 || df == 4) g_deq_dir = 1; else if (df == 5 || df == 7) g_deq_dir = 2; }
    if (g_deq > 0 && g_deq_dir && dt && !dw && df == 3 && !bias_en) { deq = g_deq_dir; df = deq == 1 ? 4 : 7; bias_en = 1; }
    VkPrimitiveTopology tp = topo(prim);
    nvn_eden_dyn o; memset(&o, 0, sizeof o);
    o.cull_mode = (int32_t)(g_no_cull ? VK_CULL_MODE_NONE : eden_cull(S.poly.cull));
    o.front_face = ((S.poly.front == NVN_FRONT_FACE_CCW) != (g_flipy == 0)) ^ g_queue_ll ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    o.depth_test = dt; o.depth_write = dw; o.depth_compare = (int32_t)vk_cmp_op(df);
    o.stencil_test = has_stencil && S.ds.st; o.depth_bounds_test = has_depth && S.db_on && V.has_dbounds && !g_x_nodb;
    o.depth_bias_enable = bias_en;
    o.primitive_restart = S.prim_restart && (tp == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || tp == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || tp == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) && indexed;
    o.rasterizer_discard = (var == 8) | S.rast_discard; o.mask_unwritten = !g_x_allmask;
    o.render_area[0] = (float)S.pass_w; o.render_area[1] = (float)S.pass_h;
    if (g_tracing) {
        VKLOG("Eden draw vs %016llx fs %016llx pass %ux%u: depth test %d write %d func %d (NVN %d, r57 %d) has depth %d stencil %d; stencil test %u func %u/%u ops %u %u %u ref %#x/%#x masks %#x/%#x write %#x/%#x; cull %d front %d (NVN cull %u front %u, lower-left %d flipy %d)",
              (unsigned long long)(S.sh[0] ? S.sh[0]->key : 0), (unsigned long long)(S.sh[1] ? S.sh[1]->key : 0), S.pass_w, S.pass_h, o.depth_test, o.depth_write, o.depth_compare, S.ds.df, deq, has_depth, has_stencil,
              d.stencil_test, d.stencil_func[0], d.stencil_func[1], d.stencil_fail[0], d.stencil_zfail[0], d.stencil_zpass[0], (unsigned)S.sref[0], (unsigned)S.sref[1], (unsigned)S.smask[0], (unsigned)S.smask[1], (unsigned)S.swmask[0], (unsigned)S.swmask[1],
              o.cull_mode, o.front_face, S.poly.cull, S.poly.front, g_lower_left, g_flipy); }
    { uint64_t s35d = prof ? tick() : 0;
      int s45 = (g_s45_on & 2) && s45_same && g_s45_st.ok && g_s45_st.gen == g_cmd_gen && g_s45_st.p == ep->p && g_s45_st.dver == g_s45_dver && !memcmp(&g_s45_st.o, &o, sizeof o);
      if (s45 && !g_s45_verify) g_s45_ns[0]++;
      else {
          if (s45) { g_s45_ns[0]++; if (memcmp(&g_s45_st.d, &d, sizeof d) && ++g_s45_bad[1] <= 8) VKLOG("[RED] s45: Eden state mismatch %llu: the draw state changed under the same version", (unsigned long long)g_s45_bad[1]); }
          else g_s45_ns[1]++;
          nvn_eden_cmd_state(cb, ep->p, &d, &o);
          g_s45_st.ok = 1; g_s45_st.gen = g_cmd_gen; g_s45_st.p = ep->p; g_s45_st.dver = g_s45_dver; g_s45_st.o = o; g_s45_st.d = d;
      }
      if (prof) g_s35_ns[2] += tick() - s35d; }
    if (var == 1) { vkCmdSetDepthBias(cb, 0, 0, 0); memset(&g_bc.po, 0xff, sizeof g_bc.po); }
    if (deq) { vkCmdSetDepthBias(cb, deq == 1 ? (float)-g_deq : (float)g_deq, 0, 0); memset(&g_bc.po, 0xff, sizeof g_bc.po); }
    uint64_t tk2 = prof ? tick() : 0;
    if (prim != DM_PRIM_MESH_TASKS) {
        uint32_t streams = 0;
        for (uint32_t a = 0; a < d.num_attribs; a++) if (pi->vs_inputs >> d.attrib[a].location & 1) streams |= 1u << d.attrib[a].stream;
        if (!streams && (pi->dyn & NVN_ED_STRIDE)) streams = 1;   // VUID-vkCmdDraw-None-08608: bind stream 0 when dynamic stride is active without loaded attributes
        const int vbs = vbsize_on() && pi->vertex_buffer_sizes;
        const int dstride = (pi->dyn & (NVN_ED_STRIDE | NVN_ED_VERTEX_INPUT)) != 0;
        const uint32_t pgen = vk_pool_gen();
        for (uint32_t s = 0; s < 16; s++) if (streams >> s & 1) {
            VkBuffer buf = VK_NULL_HANDLE; VkDeviceSize off = 0, len = S.vbuf[s].size;
            uint64_t va = S.vbuf[s].address;
            int found = 0;
            if (va) {
                for (int k = 0; k < 4; k++) {
                    if (g_eden_vlk[k].pgen == pgen && va >= g_eden_vlk[k].lo && va + (len ? len : 1) <= g_eden_vlk[k].hi) {
                        buf = g_eden_vlk[k].b; off = va - g_eden_vlk[k].lo; found = 1; break;
                    }
                }
                if (!found) {
                    vkpool_t *vp = (len ? vk_pool_of(va, len) : NULL) ?: vk_pool_of(va, 1);
                    if (!vp && dm_sdk_ounce()) {
                        uint64_t av = 0, pa = nvn_vpool_phys(va, &av);
                        if (pa && av) {
                            vp = (len && len <= av ? vk_pool_of(pa, len) : NULL) ?: vk_pool_of(pa, 1);
                            if (vp) { va = pa; if (len > av) len = av; }
                        }
                    }
                    if (vp && !vp->shadow) {
                        buf = vp->buf; off = va - vp->lo; found = 1;
                        if (off + len > vp->hi - vp->lo) len = vp->hi - vp->lo - off;
                        uint32_t sl = g_eden_vlk_next++ & 3u;
                        g_eden_vlk[sl].lo = vp->lo; g_eden_vlk[sl].hi = vp->hi; g_eden_vlk[sl].pgen = pgen; g_eden_vlk[sl].b = buf;
                    } else if ((len && vk_buf_at(va, len, &buf, &off)) || vk_buf_at(va, 1, &buf, &off)) {
                        found = 1;
                        vkpool_t *cp = vk_pool_of(va, 1);
                        if (cp && off + len > cp->hi - cp->lo) len = cp->hi - cp->lo - off;
                    }
                }
            }
            if (!found) { buf = vk_zero_buffer(); off = 0; len = 0; if (va) VKRED_ONCE(51, "vertex buffer outside the memory pools"); }
            if (g_var_now == 5) { buf = vk_zero_buffer(); off = 0; len = 0; }
            if (dbg_draw() & 2) continue;
            const VkDeviceSize bsz = vbs ? len : 0;
            if (g_eden_vbm[s].gen == g_cmd_gen && g_eden_vbm[s].b == buf && g_eden_vbm[s].o == off &&
                g_eden_vbm[s].sz == bsz && g_eden_vbm[s].dyn == dstride && (!dstride || g_eden_vbm[s].stride == S.vstream[s].stride)) continue;
            void *bp = (void *)buf; uint64_t o64 = off, l64 = bsz;
            nvn_eden_cmd_vertex_buffers(cb, ep->p, &d, s, 1, &bp, &o64, &l64); g_r131.vb++;
            g_eden_vbm[s].gen = g_cmd_gen; g_eden_vbm[s].b = buf; g_eden_vbm[s].o = off; g_eden_vbm[s].sz = bsz; g_eden_vbm[s].dyn = dstride; g_eden_vbm[s].stride = S.vstream[s].stride;
            g_bc.vb[s] = buf; g_bc.vo[s] = off;
        }
    }
    if (rd) { uint64_t tn = tick(); g_rd_ns[28] += tn - rt0; g_rd_n[28]++; }
    g_r131_dupok = 0; g_r142_ok = 0; g_r132_instok = 0; g_pofs_st[0] = g_pofs_st[1] = 0; g_irun_on = 0; g_r152_cand = 0;
    if (prof) {
        uint64_t tk3 = tick(), tdesc = g_vkst.ns_desc - ns_desc0; g_vkst.ns_pipe += tk3 - t0 - tdesc;
        eden_prof(tk0 - t0, t1d - tk0, tk2 - t1d - tdesc, tk3 - tk2);
    }
    return 1;
}

// s64: 1 when the draw about to be made reads memory of the open pass's attachments
static int s64_hits_att(uint64_t a, uint64_t n) {
    if (!a) return 0; if (!n) n = 1;
    // set_rt only replaces [0, rt_n). A previous MRT can still occupy a
    // higher slot after OoT switches to a smaller attachment set.
    int slots = 8;
#if defined(DM_SNAPRYU)
    if (nvnh_oot_gpu_active() && S.rt_n >= 0 && S.rt_n < 8) slots = S.rt_n;
#endif
    for (int i = 0; i < slots; i++) if (S.rt_has_col[i]) { uint64_t m = (uint64_t)(uintptr_t)S.rt_col[i].mem, z = S.rt_col[i].L.size; if (m && a < m + (z ? z : 1) && m < a + n) return 1; }
    if (S.rt_has_dep) { uint64_t m = (uint64_t)(uintptr_t)S.rt_dep.mem, z = S.rt_dep.L.size; if (m && a < m + (z ? z : 1) && m < a + n) return 1; }
    return 0;
}
static int s64_draw_feedback(int prim, int sampled_only) {
    nvn_eden_draw_state d; eden_pipe *ep = eden_graphics(prim, &d);
    if (!ep || !eden_ready_w(ep, &d)) return 1;
    const nvn_eden_pipeline_info *pi = &ep->pi;
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *b = &pi->binds[i]; int st = b->nvn_stage; if (st < 0 || st > 5) return 1;
        if (sampled_only && b->kind != NVN_EB_TEX) continue;
        for (uint32_t k = 0; k < b->count; k++) {
            if (b->kind == NVN_EB_UBO) break;
            if (b->kind == NVN_EB_SSBO) {
                if (b->cbuf == 0xFE || b->cbuf == 0xFF) continue;
                uint32_t off = b->offset + 16 * k;
                uint64_t a = (uint64_t)eden_cbuf_word(st, b->cbuf, off) | (uint64_t)eden_cbuf_word(st, b->cbuf, off + 4) << 32, n = eden_cbuf_word(st, b->cbuf, off + 8);
                if (s64_hits_att(a, n)) return 1;
                continue; }
            uint64_t h = eden_handle(st, b, k); int tid = (int)(h & 0xfffff); if (!tid) continue;
            const view_t *v = NULL; const tex_t *t = NULL;
            if (!vk_tex_by_id(tid, &v, &t) || !t) return 1;
            if (s64_hits_att((uint64_t)(uintptr_t)t->mem, t->L.size)) return 1;
        }
    }
    return 0;
}

// bak86: a dispatch's first-invocation stores (vk_pipeline_cache.cpp FirstStorePass)
uint64_t g_fs_pre, g_fs_miss;
static void eden_first_stores(VkCommandBuffer cb, const nvn_eden_pipeline_info *pi, uint64_t key) {
    if (!pi->nfirst) return;
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &m, 0, NULL, 0, NULL);
    for (uint32_t i = 0; i < pi->nfirst && i < 4; i++) {
        const uint32_t *f = pi->first[i];
        uint64_t a = (uint64_t)eden_cbuf_word(5, f[0], f[1]) | (uint64_t)eden_cbuf_word(5, f[0], f[1] + 4) << 32;
        if (a && !vk_pool_of(a + f[2], 4) && dm_sdk_ounce()) {
            uint64_t av = 0, pa = nvn_vpool_phys(a + f[2], &av);
            if (pa && av >= 4) a = pa - f[2];
        }
        VkBuffer b; VkDeviceSize o;
        if (!a || !vk_buf_at(a + f[2], 4, &b, &o) || (o & 3)) { g_fs_miss++;
            static int n; if (n++ < 8) VKLOG("[RED] first_store: dispatch %016llx: its list at %#llx (+%u) is in no buffer of the host's: the store of %u not made", (unsigned long long)key, (unsigned long long)a, f[2], f[3]);
            continue; }
#if defined(DM_SNAPRYU)
        if (oot_at.count) oot_atomic_first(a + f[2], &b, &o);
#endif
        vkCmdUpdateBuffer(cb, b, o, 4, &f[3]); g_fs_pre++;
    }
    static uint64_t said[8]; static int ns; int known = 0; for (int i = 0; i < ns && !known; i++) known = said[i] == key;
    if (!known && ns < 8) { said[ns++] = key; VKLOG("first_store: compute shader %016llx: %u first-invocation stores made by the host before each dispatch (DM_NVN2_FIRST_STORE=0 off)", (unsigned long long)key, pi->nfirst); }
}

// ---- exposure meter helpers & dispatch preparation ----
static void eden_meter_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                               VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, src_access, dst_access};
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &m, 0, NULL, 0, NULL);
}
static void eden_meter_clear(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off) {
    vkCmdFillBuffer(cb, buf, off, NVN_METER_BYTES, 0);
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
static int eden_meter_finish(VkCommandBuffer cb, const eden_meter_binding *m, uint64_t shader,
                             VkBuffer buf, VkDeviceSize off) {
    if (!m || !buf) return 0;
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if ((m->mode & (NVN_METER_SAMPLE_TRACE | NVN_METER_WAIT | NVN_METER_HOLD | NVN_METER_FIX)) || expage_n() > 0)
        vk_exposure_sample(cb, buf, off, m->address, m->pool_base, m->pool_serial, shader, m->mode, 0, m->copied);
    return 0;
}

typedef struct {
    eden_pipe *ep; eden_entry *pay; eden_meter_binding meter;
#if defined(DM_SNAPRYU)
    oot_cube_target cube;
#endif
} eden_cs_t;
#if defined(DM_SNAPRYU)
// sky_analyze adds four RGB coefficients, each padded to a vec4. Its
// destination is parameterised. Only remember the observed +48 layout.
static _Thread_local struct {
    uint64_t session, frame, serial;
    VkBuffer buf;
    VkDeviceSize off;
} oot_sky;
static void oot_sky_written(const oot_cube_target *t, const p_dispatch *d) {
    if (t->writes != 1 || !t->buf || t->sky_base != 48 || d->ind ||
        d->x != 1 || d->y != 1 || d->z != 1 || oot_at.mode) return;
    oot_sky.session = nvnh_title_session();
    oot_sky.frame = g_tex_frame;
    oot_sky.serial = t->serial;
    oot_sky.buf = t->buf;
    oot_sky.off = t->off;
}
static void oot_sum_reset(VkCommandBuffer cb, unsigned slot, VkBuffer buf, VkDeviceSize off, uint64_t serial) {
    // Slot 0 is the cube sum, 1 and 2 are the two named fixed-age meters.
    static _Thread_local struct { uint64_t session, frame; int valid; } sums[3];
    if (slot >= 3 || !buf || !nvnh_oot_gpu_active() || oot_at.mode ||
        !dm_env_bool("SNAPRYU_OOT_SUM_RESET", 1)) return;
    const uint64_t current = nvnh_title_session();
    if (sums[slot].valid && sums[slot].session == current && sums[slot].frame == g_tex_frame) return;
    // Order the reset on the same queue as the producer. A CPU fence at
    // the later lighting draw cannot change an already accumulated sum.
    _Static_assert(NVN_METER_BYTES == 16, "cube sum width");
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (!slot && off >= 128 && oot_sky.buf == buf && oot_sky.off == off &&
        oot_sky.session == current && oot_sky.serial == serial && g_tex_frame &&
        oot_sky.frame == g_tex_frame - 1 && dm_env_bool("SNAPRYU_OOT_SKY_RESET", 1)) {
        // Match the game's inter-frame clear before light_probe_interpolator.
        // Never touch vector padding, neighbouring inputs or the later sky pass.
        for (unsigned i = 0; i < 4; ++i)
            vkCmdFillBuffer(cb, buf, off - 128 + 48 + 16 * i, 12, 0);
        static _Thread_local uint64_t noted;
        if (noted != current + 1) {
            VKLOG("OoT R13: prior sky sums cleared before cube, four RGB triplets");
            noted = current + 1;
        }
    }
    eden_meter_clear(cb, buf, off);
    if (!sums[slot].valid || sums[slot].session != current)
        VKLOG("OoT R13: GPU sum reset, slot %u, 16 bytes at +%u", slot, slot ? 0 : 128);
    sums[slot].session = current;
    sums[slot].frame = g_tex_frame;
    sums[slot].valid = 1;
}
// Only used for a direct 1x1x1 sky_analyze with one writable descriptor.
// The four 12-byte RGB triplets start at zero, as in the inter-frame reset.
// All other bytes (including four alpha/padding words) come from the GPU.
static void oot_sky_prepare(VkCommandBuffer cb, const oot_cube_target *t, const p_dispatch *d) {
    oot_lit.published = 0;
    oot_lit.original = VK_NULL_HANDLE;
    if (!t->binding || !t->buf || t->writes != 1 || t->off < 128 || t->sky_base != 48 ||
        d->ind || d->x != 1 || d->y != 1 || d->z != 1 || oot_at.mode || !nvnh_oot_gpu_active() ||
        !dm_env_bool("SNAPRYU_OOT_SKY_VIEW", 1) || !dm_env_bool("SNAPRYU_OOT_SUM_RESET", 1)) return;

    VkDescriptorBufferInfo view = {VK_NULL_HANDLE, 0, 192};
    const VkDeviceSize al = V.props.limits.minStorageBufferOffsetAlignment;
    uint8_t *mapped = vk_scratch(192, al > 16 ? al : 16, &view.buffer, &view.offset);
    if (!mapped || !view.buffer || (t->dbuf && (!V.has_bda || !eden_bda(view.buffer)))) return;
    memset(mapped, 0, 192);
    const VkDeviceSize base = t->off - 128;
    VkBufferCopy copies[5] = {{base, view.offset, 48}};
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned at = 60 + 16 * i;
        copies[i+1] = (VkBufferCopy){base + at, view.offset + at, i == 3 ? 84 : 4};
    }
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(cb, t->buf, view.buffer, 5, copies);
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (t->dbuf) eden_addr_of(t->binding, &view, VK_FORMAT_UNDEFINED);
    else t->binding->buffer = view;
    oot_lit = (oot_sky_view){view, t->buf, base, t->serial, nvnh_title_session(),
                             g_tex_frame, mtl_last_fence() + 1, 0};
}

static void oot_sky_publish(VkCommandBuffer cb) {
    if (!oot_lit.original || oot_lit.published || oot_lit.frame != g_tex_frame ||
        oot_lit.fence != mtl_last_fence() + 1 || oot_lit.session != nvnh_title_session()) return;
    // Publish the actual written components to the game's allocation as well.
    VkBufferCopy copies[4];
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned at = 48 + 16 * i;
        copies[i] = (VkBufferCopy){oot_lit.storage.offset + at, oot_lit.offset + at, 12};
    }
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    vkCmdCopyBuffer(cb, oot_lit.storage.buffer, oot_lit.original, 4, copies);
    eden_meter_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    oot_lit.published = 1;
}

static void oot_cube_reset(VkCommandBuffer cb, const oot_cube_target *t, const p_dispatch *d) {
    if (t->writes == 1 && !d->ind && d->x == 4 && d->y == 4 && d->z == 6)
        oot_sum_reset(cb, 0, t->buf, t->off, t->serial);
}
#endif
static int eden_dispatch_prep(vkshader_t *cs, eden_cs_t *c, unsigned meter_mode) {
    static eden_entry pay[EDEN_MAXE];
    memset(&c->meter, 0, sizeof c->meter);
    c->meter.mode = meter_mode;
    c->pay = pay; c->ep = cs->eden ? eden_compute(cs) : NULL;
    if (!c->ep || !eden_ready(c->ep)) return 0;
    g_eden_cs_key = cs->key;
    g_eden_meter = meter_mode ? &c->meter : NULL;
#if defined(DM_SNAPRYU)
    oot_atomic_start(cs->key, &c->ep->pi);
    if (cs->key == OOT_CUBE_ANALYZE || cs->key == OOT_SKY_ANALYZE) {
        c->cube = (oot_cube_target){0};
        if (nvnh_oot_gpu_active()) oot_cube_pending = &c->cube;
    }
#endif
    const int r = eden_payload(&c->ep->pi, pay);
#if defined(DM_SNAPRYU)
    // The sky shader uses c1[0] for the byte offset of the first RGB vector.
    if (r && oot_cube_pending && cs->key == OOT_SKY_ANALYZE)
        c->cube.sky_base = eden_cbuf_word(5, 1, 0);
    oot_cube_pending = NULL;
#endif
    g_eden_meter = NULL;
    g_eden_cs_key = 0;
    return r;
}
static int eden_dispatch_bind(VkCommandBuffer cb, eden_cs_t *c) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)c->ep->pi.pipeline);
    if (!eden_bind_set(cb, c->ep, c->pay, VK_PIPELINE_BIND_POINT_COMPUTE)) return 0;
    nvn_eden_cmd_state(cb, c->ep->p, NULL, NULL);   // its push constants
    return 1;
}
