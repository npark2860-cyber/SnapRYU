// SnapRYU 2-Channel NVN Host Policy & Per-Game Mode Switch Layer.
//
// Centralizes:
//   1. Host channel separation: Channel 1 (Switch 1 / NVN1) vs Channel 2 (Switch 2 / NVN2)
//   2. Per-game mode presets (nvnh_mode_t) and explicit named options (nvnh_opt_t)
//   3. Deterministic precedence: [channel defaults] -> [game mode preset] -> [game overrides]
//                                -> [runtime nvnh_set_opt()] -> [environment overrides]
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum nvnh_channel {
    NVNH_CH_AUTO    = 0,  // Inferred from title ID / SDK ounce flag
    NVNH_CH_SWITCH1 = 1,  // Channel 1: Switch 1 / NVN1 (0100... titles)
    NVNH_CH_SWITCH2 = 2,  // Channel 2: Switch 2 / NVN2 (0400... titles)
} nvnh_channel_t;

typedef enum nvnh_mode {
    NVNH_MODE_DEFAULT = 0,  // Snapdragon X Elite / Adreno UMA baseline
    NVNH_MODE_SW2_STD = 3,  // Switch 2 NVN2 native channel mode
} nvnh_mode_t;

typedef enum nvnh_opt {
    // Writeback / Memory
    NVNH_OPT_S56_RT_WB = 0,           // DM_VK_S56 (block-linear RT -> guest writeback)
    NVNH_OPT_S56_IMG_WB,              // DM_VK_S56_IMG (IMAGE|COMPRESSIBLE extension, e.g. XC3 thumbnails)
    NVNH_OPT_Z4_LINEAR_WB,            // DM_VK_Z4 (linear RT -> guest writeback, e.g. BotW)

    // Shared Execution / Batching / Barriers (channel defaults strictly separated)
    NVNH_OPT_ASYNC_REPLAY,            // DM_VK_ASYNC (0..4)
    NVNH_OPT_BARRIER_POLICY,          // DM_VK_S64 (0=off, 1=defer, 2=pass merge)
    NVNH_OPT_BARRIER_MODE,            // DM_VK_S63 (0..3)
    NVNH_OPT_CB_DRAW_CUT,             // DM_VK_CB_DRAWS (0=unlimited, -1=auto)
    NVNH_OPT_CUT_ANY,                 // DM_VK_X_CUTANY (cut before any pass every CB_DRAWS draws)
    NVNH_OPT_PASS_SPLIT,              // DM_VK_PASS_SPLIT (0=off, -1=auto)
    NVNH_OPT_RENDER_COND,             // DM_GAME_RENDER_COND
    NVNH_OPT_TEX_FLUSH_UPLOAD,        // DM_GAME_TEX_FLUSH_UPLOAD
    NVNH_OPT_TEX_DIRTY_UPLOAD,        // DM_GAME_TEX_DIRTY_UPLOAD
    NVNH_OPT_RD_KEEP,                 // DM_VK_X_RDKEEP

    // Channel 2 (Switch 2 / NVN2) & Per-Title Fixes
    NVNH_OPT_APP_POOL_MB,             // app_pool in MiB (0 = build default, 9216 = 9 GiB Switch 2)
    NVNH_OPT_PASS_TIMES,              // DM_VK_PASS_TIMES default
    NVNH_OPT_TBUF_FRESH,              // DM_VK_TBUF_FRESH (re-copy GPU-written texel buffers)
    NVNH_OPT_OOT_UPSCALE_STANDIN,     // Ocarina of Time Switch 2 stand-in hook flag
    NVNH_OPT_XCX_LEGACY_SECTORS,      // Xenoblade X Switch 2 legacy sectors flag
    NVNH_OPT_SW2_HOST_EXT,            // Switch 2 NVN2 host API extensions (*Deferred binds, multi-draw mesh)
    NVNH_OPT_SW2_PERF,                // SNAPRYU_SW2_PERF: Switch 2 Eden s45 ring & descriptor fast paths
    NVNH_OPT_MAX_PRESENT_ITV,         // SNAPRYU_MAX_PRESENT_INTERVAL: highest present interval the game may set (0 = any)
    NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, // OoT keeps an unmeasured visibility report at 4096
    NVNH_OPT_OOT_LIGHTING_SAMPLERS,   // Match depth comparison to shadow and fog shaders' texture reads
    NVNH_OPT_OOT_EAGER_POOLS,         // Make registered buffers visible to indirect shader reads immediately
    NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, // Finish recording the current present before the guest starts the next frame
    NVNH_OPT_OCC_S3,                  // DM_VK_OCC_S3: GPU stream-order occlusion reports (default on for Switch 1)
    NVNH_OPT_FSR4_XC3,                // SNAPRYU_FSR4_XC3: Xenoblade 3's reconstruction upscaled by FSR4 with its motion vectors (gfx_vk_xtup.inc)
    NVNH_OPT_FSR4_TOTKUP,             // SNAPRYU_FSR4_TOTKUP: TotK's scene-to-output scaling followed by FSR4, before the HUD (gfx_vk_totkup.inc)
    NVNH_OPT_COUNT
} nvnh_opt_t;

// Policy lifecycle: safe to call in any order during boot; each call re-resolves atomically.
void nvnh_policy_set_title(uint64_t title_id);
void nvnh_policy_set_channel(nvnh_channel_t channel);
void nvnh_policy_select(uint64_t title_id, nvnh_channel_t channel);

// Runtime mode & per-option control (bumps nvnh_policy_gen() for live consumers).
void nvnh_policy_set_mode(nvnh_mode_t mode);
void nvnh_set_opt(nvnh_opt_t opt, int value);
void nvnh_clear_opt(nvnh_opt_t opt);
void nvnh_policy_refresh_env(void);

// Fast lock-free queries.
nvnh_channel_t nvnh_channel(void);
nvnh_mode_t    nvnh_mode(void);
uint64_t       nvnh_title_id(void);
const char    *nvnh_title_name(void);
int            nvnh_opt(nvnh_opt_t opt);
int            nvnh_opt_is_env_set(nvnh_opt_t opt);
uint64_t       nvnh_policy_gen(void);

// Name helpers & single-line boot diagnostic summary.
const char *nvnh_channel_name(nvnh_channel_t ch);
const char *nvnh_mode_name(nvnh_mode_t mode);
const char *nvnh_opt_name(nvnh_opt_t opt);
void        nvnh_policy_log(const char *reason);

#ifdef __cplusplus
}
#endif
