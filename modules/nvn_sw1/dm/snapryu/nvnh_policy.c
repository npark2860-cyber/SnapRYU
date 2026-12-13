// SnapRYU 2-Channel NVN Host Policy & Per-Game Mode Switch Layer.
//
// Replaces scattered Title ID checks, magic index arrays (dm_title_default),
// and ad-hoc Switch 1/2 branches with one explicit, declarative policy table
// tailored for Snapdragon X Elite / Adreno UMA (zero-copy pools, Turnip UBWC, s46 async replay).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dm.h"
#include "nvnh_policy.h"

#define UNSET (-999999)
#define OOT_SWITCH2_TITLE_ID UINT64_C(0x0400486024DEC000)

typedef struct {
    nvnh_opt_t opt;
    int        val;
} nvnh_opt_kv_t;

typedef struct {
    uint64_t       id;
    const char    *name;
    nvnh_channel_t channel;
    nvnh_mode_t    mode;
    nvnh_opt_kv_t  overrides[16];  // terminated by {.opt = NVNH_OPT_COUNT}
} nvnh_game_profile_t;

#define OPT_END { NVNH_OPT_COUNT, 0 }

static const nvnh_game_profile_t g_game_profiles[] = {
    // ======================== Channel 1: Switch 1 (NVN1) ========================
    {
        .id        = 0x010074F013262000ull,
        .name      = "Xenoblade Chronicles 3",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_S56_RT_WB,   1 },   // save thumbnail and terrain write-back
            { NVNH_OPT_S56_IMG_WB,  1 },   // the 320x180 RGBA8 IMAGE|COMPRESSIBLE thumbnail
            { NVNH_OPT_CUT_ANY,     1 },   // s62: cut before any pass every 128 draws
            { NVNH_OPT_CB_DRAW_CUT, 128 }, // 10 parts a frame reach the GPU while the rest is recorded
            { NVNH_OPT_FSR4_XC3,    1 },   // bak99: its reconstruction upscaled by FSR4 with its motion vectors when FSR4 is the filter
            OPT_END,
        },
    },
    {
        .id        = 0x0100F2C0115B6000ull,
        .name      = "Zelda: Tears of the Kingdom",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },  // its clears are skipped by conditional rendering
            { NVNH_OPT_S56_RT_WB,    1 },  // terrain tiles written back into their storage
            { NVNH_OPT_CB_DRAW_CUT,  32 },
            { NVNH_OPT_ASYNC_REPLAY, 1 },  // replay on s46 worker thread off guest submit
            { NVNH_OPT_FSR4_TOTKUP,  1 },  // bak115: a scene smaller than the output (performance mod) upscaled by FSR4 before the HUD
            OPT_END,
        },
    },
    {
        .id        = 0x01004A4010FEA000ull,
        .name      = "Bayonetta 3",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x01007EF00011E000ull,
        .name      = "Zelda: Breath of the Wild",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_Z4_LINEAR_WB, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0100F43008C44000ull,
        .name      = "Pokemon Legends: Z-A",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND, 1 },   // calls SetRenderEnableConditional; without this every conditional draw is drawn
            { NVNH_OPT_OCC_S3,      1 },   // render conditions read samples-passed reports and need real GPU counts
            OPT_END,
        },
    },
    {
        .id        = 0x0100BC4010896000ull,
        .name      = "Catherine: Full Body (KR/Asian)",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_TEX_FLUSH_UPLOAD, 1 },   // CRI Sofdec2 USM movies decode on CPU into memory-pool textures
            { NVNH_OPT_TEX_DIRTY_UPLOAD, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0100BF00112C0000ull,
        .name      = "Catherine: Full Body",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_TEX_FLUSH_UPLOAD, 1 },   // CRI Sofdec2 USM movies decode on CPU into memory-pool textures
            { NVNH_OPT_TEX_DIRTY_UPLOAD, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x010018E00A146000ull,
        .name      = "Catherine: Full Body (JP)",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_TEX_FLUSH_UPLOAD, 1 },   // CRI Sofdec2 USM movies decode on CPU into memory-pool textures
            { NVNH_OPT_TEX_DIRTY_UPLOAD, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0100606026F12000ull,
        .name      = "FINAL FANTASY RESONANCE",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_OCC_S3, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0100B8A026F14000ull,
        .name      = "FINAL FANTASY RESONANCE (KR/Asian)",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_OCC_S3, 1 },
            OPT_END,
        },
    },

    // ======================== Channel 2: Switch 2 (NVN2) ========================
    {
        .id        = 0x040074A01BF12000ull,
        .name      = "Donkey Kong Bananza",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,    1 },
            { NVNH_OPT_RENDER_COND,     1 },   // agl wraps composite clears in SetRenderEnableConditional
            { NVNH_OPT_RD_KEEP,         1 },
            { NVNH_OPT_MAX_PRESENT_ITV, 2 },   // speed controller sets 3 (20 fps) after a slow frame and stays there
            { NVNH_OPT_BARRIER_POLICY,  2 },   // s64: texture-invalidating barrier kept pending until a draw reads an attachment
            { NVNH_OPT_BARRIER_MODE,    3 },   // s63: full barrier with no work since the last left out; write-only source access
            OPT_END,
        },
    },
    {
        .id        = OOT_SWITCH2_TITLE_ID,
        .name      = "Zelda: Ocarina of Time (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,            1 },
            { NVNH_OPT_TEX_FLUSH_UPLOAD,        1 },
            { NVNH_OPT_TEX_DIRTY_UPLOAD,        1 },
            { NVNH_OPT_RENDER_COND,             1 },  // Owl's conditional clear protects prepass depth used by EQUAL passes
            { NVNH_OPT_APP_POOL_MB,             9216 },
            { NVNH_OPT_OOT_UPSCALE_STANDIN,     1 },
            { NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 1 },
            { NVNH_OPT_OOT_LIGHTING_SAMPLERS,   1 },
            { NVNH_OPT_OOT_EAGER_POOLS,         1 },
            { NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400C3F00006E000ull,
        .name      = "Mario Kart World",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY, 1 },  // replay off the game's submit thread
            { NVNH_OPT_RENDER_COND,  1 },  // agl wraps its clears in render conditions
            { NVNH_OPT_APP_POOL_MB,  9216 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400D4201C6EA000ull,
        .name      = "Mario Tennis Fever",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND, 1 },   // calls SetRenderEnableConditional
            { NVNH_OPT_OCC_S3,      1 },   // samples-passed render conditions
            OPT_END,
        },
    },
    {
        .id        = 0x0400569027BF4000ULL,
        .name      = "Resident Evil 4 Gold Edition (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_SW2_STD,
        .overrides = {
            OPT_END,
        },
    },
    {
        .id        = 0x040015100B514001ULL,
        .name      = "Super Mario Bros. Wonder (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND, 1 },   // agl conditional clears
            { NVNH_OPT_OCC_S3,      1 },   // samples-passed render conditions
            OPT_END,
        },
    },
    {
        .id        = 0x040000B0196AA000ull,
        .name      = "Red Dead Redemption (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND, 1 },
            { NVNH_OPT_OCC_S3,      1 },   // pairwise samples-passed visibility checks
            OPT_END,
        },
    },
    {
        .id        = 0x04003F40232DE000ull,
        .name      = "Hyrule Warriors: Age of Imprisonment",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_BARRIER_POLICY, 2 },  // cache-only barrier deferral
            { NVNH_OPT_PASS_TIMES,     1 },
            { NVNH_OPT_APP_POOL_MB,    9216 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400453019AA8001ull,
        .name      = "Xenoblade Chronicles X (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,       1 },  // replay ~8,000-draw frames on s46 worker off submit thread
            { NVNH_OPT_XCX_LEGACY_SECTORS, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400FF500E34A001ull,
        .name      = "Xenoblade Chronicles: Definitive Edition (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY, 1 },
            OPT_END,
        },
    },
};

static const char *const g_opt_names[NVNH_OPT_COUNT] = {
    [NVNH_OPT_S56_RT_WB]               = "s56_rt_wb",
    [NVNH_OPT_S56_IMG_WB]              = "s56_img_wb",
    [NVNH_OPT_Z4_LINEAR_WB]            = "z4_linear_wb",
    [NVNH_OPT_ASYNC_REPLAY]            = "async_replay",
    [NVNH_OPT_BARRIER_POLICY]          = "barrier_policy",
    [NVNH_OPT_BARRIER_MODE]            = "barrier_mode",
    [NVNH_OPT_CB_DRAW_CUT]             = "cb_draw_cut",
    [NVNH_OPT_CUT_ANY]                 = "cut_any",
    [NVNH_OPT_PASS_SPLIT]              = "pass_split",
    [NVNH_OPT_RENDER_COND]             = "render_cond",
    [NVNH_OPT_TEX_FLUSH_UPLOAD]        = "tex_flush_upload",
    [NVNH_OPT_TEX_DIRTY_UPLOAD]        = "tex_dirty_upload",
    [NVNH_OPT_RD_KEEP]                 = "rd_keep",
    [NVNH_OPT_APP_POOL_MB]             = "app_pool_mb",
    [NVNH_OPT_PASS_TIMES]              = "pass_times",
    [NVNH_OPT_TBUF_FRESH]              = "tbuf_fresh",
    [NVNH_OPT_OOT_UPSCALE_STANDIN]     = "oot_standin",
    [NVNH_OPT_XCX_LEGACY_SECTORS]      = "xcx_legacy_sectors",
    [NVNH_OPT_SW2_HOST_EXT]            = "sw2_host_ext",
    [NVNH_OPT_SW2_PERF]                = "sw2_perf",
    [NVNH_OPT_MAX_PRESENT_ITV]         = "max_present_interval",
    [NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = "oot_occ_unknown_visible",
    [NVNH_OPT_OOT_LIGHTING_SAMPLERS]   = "oot_lighting_samplers",
    [NVNH_OPT_OOT_EAGER_POOLS]         = "oot_eager_pools",
    [NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = "oot_join_replay_present",
    [NVNH_OPT_OCC_S3]                  = "occ_s3",
    [NVNH_OPT_FSR4_XC3]                = "fsr4_xc3",
    [NVNH_OPT_FSR4_TOTKUP]             = "fsr4_totkup",
};

static const char *const g_opt_env[NVNH_OPT_COUNT] = {
    [NVNH_OPT_S56_RT_WB]               = "DM_VK_S56",
    [NVNH_OPT_S56_IMG_WB]              = "DM_VK_S56_IMG",
    [NVNH_OPT_Z4_LINEAR_WB]            = "DM_VK_Z4",
    [NVNH_OPT_ASYNC_REPLAY]            = "DM_VK_ASYNC",
    [NVNH_OPT_BARRIER_POLICY]          = "DM_VK_S64",
    [NVNH_OPT_BARRIER_MODE]            = "DM_VK_S63",
    [NVNH_OPT_CB_DRAW_CUT]             = "DM_VK_CB_DRAWS",
    [NVNH_OPT_CUT_ANY]                 = "DM_VK_X_CUTANY",
    [NVNH_OPT_PASS_SPLIT]              = "DM_VK_PASS_SPLIT",
    [NVNH_OPT_RENDER_COND]             = "DM_GAME_RENDER_COND",
    [NVNH_OPT_TEX_FLUSH_UPLOAD]        = "DM_GAME_TEX_FLUSH_UPLOAD",
    [NVNH_OPT_TEX_DIRTY_UPLOAD]        = "DM_GAME_TEX_DIRTY_UPLOAD",
    [NVNH_OPT_RD_KEEP]                 = "DM_VK_X_RDKEEP",
    [NVNH_OPT_APP_POOL_MB]             = "SNAPRYU_APP_POOL_MB",
    [NVNH_OPT_PASS_TIMES]              = "DM_VK_PASS_TIMES",
    [NVNH_OPT_TBUF_FRESH]              = "DM_VK_TBUF_FRESH",
    [NVNH_OPT_OOT_UPSCALE_STANDIN]     = "SNAPRYU_OOT_STANDIN",
    [NVNH_OPT_XCX_LEGACY_SECTORS]      = "SNAPRYU_XCX_LEGACY_SECTORS",
    [NVNH_OPT_SW2_HOST_EXT]            = "SNAPRYU_SW2_HOST_EXT",
    [NVNH_OPT_SW2_PERF]                = "SNAPRYU_SW2_PERF",
    [NVNH_OPT_MAX_PRESENT_ITV]         = "SNAPRYU_MAX_PRESENT_INTERVAL",
    [NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = "SNAPRYU_OOT_OCC_UNKNOWN_VISIBLE",
    [NVNH_OPT_OOT_LIGHTING_SAMPLERS]   = "SNAPRYU_OOT_LIGHTING_SAMPLERS",
    [NVNH_OPT_OOT_EAGER_POOLS]         = "SNAPRYU_OOT_EAGER_POOLS",
    [NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = "SNAPRYU_OOT_JOIN_REPLAY_PRESENT",
    [NVNH_OPT_OCC_S3]                  = "DM_VK_OCC_S3",
    [NVNH_OPT_FSR4_XC3]                = "SNAPRYU_FSR4_XC3",
    [NVNH_OPT_FSR4_TOTKUP]             = "SNAPRYU_FSR4_TOTKUP",
};

static void policy_defaults_common(int v[NVNH_OPT_COUNT]) {
    v[NVNH_OPT_S56_RT_WB]               = 0;
    v[NVNH_OPT_S56_IMG_WB]              = 0;
    v[NVNH_OPT_Z4_LINEAR_WB]            = 1;
    v[NVNH_OPT_ASYNC_REPLAY]            = 0;
    v[NVNH_OPT_BARRIER_POLICY]          = 0;
    v[NVNH_OPT_BARRIER_MODE]            = 0;
    v[NVNH_OPT_CB_DRAW_CUT]             = 128;
    v[NVNH_OPT_CUT_ANY]                 = 0;
    v[NVNH_OPT_PASS_SPLIT]              = 0;
    v[NVNH_OPT_RENDER_COND]             = DM_GAME_BUILT_RENDER_COND;
    v[NVNH_OPT_TEX_FLUSH_UPLOAD]        = DM_GAME_BUILT_TEX_FLUSH_UPLOAD;
    v[NVNH_OPT_TEX_DIRTY_UPLOAD]        = DM_GAME_BUILT_TEX_DIRTY_UPLOAD;
    v[NVNH_OPT_RD_KEEP]                 = 0;
    v[NVNH_OPT_APP_POOL_MB]             = 0;
    v[NVNH_OPT_PASS_TIMES]              = 0;
    v[NVNH_OPT_TBUF_FRESH]              = 0;
    v[NVNH_OPT_OOT_UPSCALE_STANDIN]     = 0;
    v[NVNH_OPT_XCX_LEGACY_SECTORS]      = 0;
    v[NVNH_OPT_SW2_HOST_EXT]            = 0;
    v[NVNH_OPT_SW2_PERF]                = 0;
    v[NVNH_OPT_MAX_PRESENT_ITV]         = 0;
    v[NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = 0;
    v[NVNH_OPT_OOT_LIGHTING_SAMPLERS]   = 0;
    v[NVNH_OPT_OOT_EAGER_POOLS]         = 0;
    v[NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = 0;
    v[NVNH_OPT_OCC_S3]                  = 0;
    v[NVNH_OPT_FSR4_XC3]                = 0;
    v[NVNH_OPT_FSR4_TOTKUP]             = 0;
}

static void policy_defaults_sw1(int v[NVNH_OPT_COUNT]) {
    policy_defaults_common(v);
    v[NVNH_OPT_OCC_S3] = 1;   // occs3all: GPU stream-order occlusion reports by default for all Switch 1 titles
}

static void policy_defaults_sw2(int v[NVNH_OPT_COUNT]) {
    policy_defaults_common(v);
    v[NVNH_OPT_TBUF_FRESH]   = 1;   // Switch 2 default DM_VK_TBUF_FRESH=1
    v[NVNH_OPT_SW2_HOST_EXT] = 1;   // NVN2 *Deferred binds and mesh multi-draws
}

static int parse_mode_env(const char *s, nvnh_mode_t *out) {
    if (!s || !*s) return 0;
    if (!strcmp(s, "default") || !strcmp(s, "0")) { *out = NVNH_MODE_DEFAULT; return 1; }
    if (!strcmp(s, "sw2_std") || !strcmp(s, "sw2_legacy") || !strcmp(s, "3")) { *out = NVNH_MODE_SW2_STD; return 1; }
    return 0;
}

static int parse_env_opt(nvnh_opt_t opt, const char *e, int *out) {
    if (!e || !*e) return 0;
    if (opt == NVNH_OPT_BARRIER_POLICY) {
        const int a = atoi(e);
        *out = a == 2 ? 2 : (a != 0 ? 1 : 0);
        return 1;
    }
    if (opt == NVNH_OPT_BARRIER_MODE) {
        *out = atoi(e) & 3;
        return 1;
    }
    *out = atoi(e);
    return 1;
}

static SRWLOCK              g_pol_lock = SRWLOCK_INIT;
static _Atomic uint64_t     g_pol_title;
static _Atomic int          g_pol_explicit_ch;
static _Atomic int          g_pol_channel = NVNH_CH_SWITCH1;
static _Atomic int          g_pol_mode    = NVNH_MODE_DEFAULT;
static _Atomic int          g_pol_explicit_mode = -1;
static _Atomic uint64_t     g_pol_gen = 1;
static _Atomic int          g_pol_val[NVNH_OPT_COUNT];
static _Atomic int          g_pol_env_set[NVNH_OPT_COUNT];
static int                  g_pol_manual[NVNH_OPT_COUNT];
static _Atomic(const char*) g_pol_title_name;
static _Atomic int          g_pol_inited;

static const nvnh_game_profile_t *find_profile(uint64_t id) {
    for (size_t i = 0; i < sizeof(g_game_profiles) / sizeof(g_game_profiles[0]); i++) {
        if (g_game_profiles[i].id == id) return &g_game_profiles[i];
    }
    return NULL;
}

static nvnh_channel_t infer_channel(uint64_t id, int explicit_ch, const nvnh_game_profile_t *prof) {
    if (explicit_ch == NVNH_CH_SWITCH1 || explicit_ch == NVNH_CH_SWITCH2) return (nvnh_channel_t)explicit_ch;
    if (dm_sdk_ounce()) return NVNH_CH_SWITCH2;
    if (prof && (prof->channel == NVNH_CH_SWITCH1 || prof->channel == NVNH_CH_SWITCH2)) return prof->channel;
    if (((id >> 56) & 0xffu) == 0x04u) return NVNH_CH_SWITCH2;
    return NVNH_CH_SWITCH1;
}

static void resolve_locked(void) {
    const uint64_t id = atomic_load(&g_pol_title);
    const int exp_ch  = atomic_load(&g_pol_explicit_ch);
    const nvnh_game_profile_t *prof = find_profile(id);
    const nvnh_channel_t ch = infer_channel(id, exp_ch, prof);

    int v[NVNH_OPT_COUNT];
    if (ch == NVNH_CH_SWITCH2) policy_defaults_sw2(v);
    else                       policy_defaults_sw1(v);

    nvnh_mode_t mode = prof ? prof->mode : NVNH_MODE_DEFAULT;
    const int exp_mode = atomic_load(&g_pol_explicit_mode);
    if (exp_mode >= 0) mode = (nvnh_mode_t)exp_mode;
    nvnh_mode_t env_mode = mode;
    if (parse_mode_env(getenv("SNAPRYU_GAME_MODE"), &env_mode)) mode = env_mode;

    if (prof) {
        for (size_t i = 0; i < sizeof(prof->overrides) / sizeof(prof->overrides[0]); i++) {
            const nvnh_opt_t o = prof->overrides[i].opt;
            if (o < 0 || o >= NVNH_OPT_COUNT) break;
            v[o] = prof->overrides[i].val;
        }
    }

    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        if (g_pol_manual[i] != UNSET) v[i] = g_pol_manual[i];
    }

    int env_flags[NVNH_OPT_COUNT];
    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        env_flags[i] = 0;
        const char *ename = g_opt_env[i];
        if (!ename) continue;
        int ev = 0;
        if (parse_env_opt((nvnh_opt_t)i, getenv(ename), &ev)) {
            v[i] = ev;
            env_flags[i] = 1;
        }
    }

    // OoT options can be disabled for A/B but cannot leak onto another title.
    if (id != OOT_SWITCH2_TITLE_ID || ch != NVNH_CH_SWITCH2) {
        v[NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = 0;
        v[NVNH_OPT_OOT_LIGHTING_SAMPLERS]   = 0;
        v[NVNH_OPT_OOT_EAGER_POOLS]         = 0;
        v[NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = 0;
    }

    if (v[NVNH_OPT_TEX_DIRTY_UPLOAD] && !v[NVNH_OPT_TEX_FLUSH_UPLOAD]) {
        v[NVNH_OPT_TEX_DIRTY_UPLOAD] = 0;
    }

    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        atomic_store_explicit(&g_pol_val[i], v[i], memory_order_relaxed);
        atomic_store_explicit(&g_pol_env_set[i], env_flags[i], memory_order_relaxed);
    }
    atomic_store_explicit(&g_pol_channel, (int)ch, memory_order_relaxed);
    atomic_store_explicit(&g_pol_mode, (int)mode, memory_order_relaxed);
    atomic_store_explicit(&g_pol_title_name, prof ? prof->name : "generic", memory_order_relaxed);
    atomic_store_explicit(&g_pol_inited, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_pol_gen, 1, memory_order_release);
}

static void ensure_init(void) {
    if (atomic_load_explicit(&g_pol_inited, memory_order_acquire)) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
        resolve_locked();
    }
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_policy_set_title(uint64_t title_id) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_title, title_id);
    atomic_store(&g_pol_explicit_mode, -1);
    for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("title");
}

void nvnh_policy_set_channel(nvnh_channel_t channel) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_explicit_ch, (int)channel);
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("channel");
}

void nvnh_policy_select(uint64_t title_id, nvnh_channel_t channel) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_title, title_id);
    atomic_store(&g_pol_explicit_ch, (int)channel);
    atomic_store(&g_pol_explicit_mode, -1);
    for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("select");
}

void nvnh_policy_set_mode(nvnh_mode_t mode) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_explicit_mode, (int)mode);
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("mode");
}

void nvnh_set_opt(nvnh_opt_t opt, int value) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    g_pol_manual[opt] = value;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_clear_opt(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        g_pol_manual[opt] = UNSET;
        resolve_locked();
    }
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_policy_refresh_env(void) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
}

nvnh_channel_t nvnh_channel(void)    { ensure_init(); return (nvnh_channel_t)atomic_load_explicit(&g_pol_channel, memory_order_relaxed); }
nvnh_mode_t    nvnh_mode(void)       { ensure_init(); return (nvnh_mode_t)atomic_load_explicit(&g_pol_mode, memory_order_relaxed); }
uint64_t       nvnh_title_id(void)   { return atomic_load_explicit(&g_pol_title, memory_order_relaxed); }
const char    *nvnh_title_name(void) { ensure_init(); const char *n = atomic_load_explicit(&g_pol_title_name, memory_order_relaxed); return n ? n : "generic"; }
uint64_t       nvnh_policy_gen(void) { ensure_init(); return atomic_load_explicit(&g_pol_gen, memory_order_acquire); }

int nvnh_opt(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return 0;
    ensure_init();
    return atomic_load_explicit(&g_pol_val[opt], memory_order_relaxed);
}

int nvnh_opt_is_env_set(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return 0;
    ensure_init();
    return atomic_load_explicit(&g_pol_env_set[opt], memory_order_relaxed);
}

const char *nvnh_channel_name(nvnh_channel_t ch) {
    switch (ch) {
    case NVNH_CH_SWITCH1: return "CH1_SWITCH1";
    case NVNH_CH_SWITCH2: return "CH2_SWITCH2";
    default:              return "CH_AUTO";
    }
}

const char *nvnh_mode_name(nvnh_mode_t mode) {
    switch (mode) {
    case NVNH_MODE_SW2_STD: return "sw2_std";
    case NVNH_MODE_DEFAULT:
    default:                return "default";
    }
}

const char *nvnh_opt_name(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return "unknown";
    return g_opt_names[opt] ? g_opt_names[opt] : "unknown";
}

void nvnh_policy_log(const char *reason) {
    ensure_init();
    const nvnh_channel_t ch = nvnh_channel();
    LOG("policy[%s]: ch=%s title=%016llx (%s) mode=%s | "
        "async=%d s64=%d s63=%d cbcut=%d cutany=%d psplit=%d "
        "rcond=%d s56=%d s56_img=%d z4=%d rdk=%d tbuf=%d app_mb=%d sw2_ext=%d",
        reason ? reason : "-",
        nvnh_channel_name(ch),
        (unsigned long long)nvnh_title_id(),
        nvnh_title_name(),
        nvnh_mode_name(nvnh_mode()),
        nvnh_opt(NVNH_OPT_ASYNC_REPLAY),
        nvnh_opt(NVNH_OPT_BARRIER_POLICY),
        nvnh_opt(NVNH_OPT_BARRIER_MODE),
        nvnh_opt(NVNH_OPT_CB_DRAW_CUT),
        nvnh_opt(NVNH_OPT_CUT_ANY),
        nvnh_opt(NVNH_OPT_PASS_SPLIT),
        nvnh_opt(NVNH_OPT_RENDER_COND),
        nvnh_opt(NVNH_OPT_S56_RT_WB),
        nvnh_opt(NVNH_OPT_S56_IMG_WB),
        nvnh_opt(NVNH_OPT_Z4_LINEAR_WB),
        nvnh_opt(NVNH_OPT_RD_KEEP),
        nvnh_opt(NVNH_OPT_TBUF_FRESH),
        nvnh_opt(NVNH_OPT_APP_POOL_MB),
        nvnh_opt(NVNH_OPT_SW2_HOST_EXT));
}
