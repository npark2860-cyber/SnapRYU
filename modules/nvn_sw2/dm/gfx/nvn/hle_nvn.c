// NVN interface layer: takes over the nvnBootstrapLoader imported by main; the NVN driver in sdk is not executed at all.
// All 523 NVN names return counting thunks (nvn_thunks.S), and the thunks forward to the implementations here:
//   - those with semantics (device / memory pools / textures and samplers / queue / window / sync / events / command buffer memory) are implemented per NVN semantics, and the objects are real;
//   - those that only change GPU state and have no CPU-visible result (state objects, bindings, draws, clears...) are recorded as commands and replayed at submit;
//   - the rest (the 307 that main only loads but never calls + those without a prototype in the header) go to nvn_unimpl_entry: reports a failure and prints the name when called.
// GPU address = CPU address (memory pools use the real memory given by the game, also built as zero-copy MTLBuffer). Commands are recorded into the command memory given by the game and replayed at submit into a
// Metal command buffer (nvn_mtl.m): buffer copies / uniform updates go through blit (GPU ordering), event value writes / counters are written after the GPU completes;
// sync object = submit fence value, and waits are released only after the GPU completes.
// Every implementation gets a compile-time signature check against the prototypes in nvn_protos.h (NVNboolean parameters are received as uint32_t, only the low 8 bits are looked at).
// Environment switches: DM_NVN_FRAMES=N prints the call table per frame for the first N frames (default 3); DM_NVN_TSV=path writes the per-frame call table and timing to a TSV (DM_NVN_TSV_CALLS=0 writes timing only); DM_SLOWFRAME=1 writes only the per-frame breakdown of dropped frames to the log; DM_NVN_LOG=1 logs object creation.
#include "../../host/hle.h"
#include "nvn_protos.h"
#include "nvn_count.h"
#include "nvn_tex.h"
#include "../tex/nvn_deswizzle.h"
#include "nvn_mtl.h"
#include "nvn_pace.h"
#include "nvn_fstep.h"
#include "nvn_timestamp.h"
#include "s46_fin.h"   // s46pc
#include "../../host/front.h"
#include "nvn_dirty.h"
#if defined(DM_SNAPRYU)
#include "../../windows/nvn_exposure_meter.h"
#include "../../snapryu/nvnh_api.h"
#include "../../snapryu/nvnh_policy.h"
#endif
#include <mach/mach_time.h>
#include <CommonCrypto/CommonDigest.h>
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#include <unistd.h>
#include <sys/mman.h>
#include <errno.h>
#if TARGET_OS_OSX
#define DM_MEM_CAP_DEFAULT_GB 24
#else
#define DM_MEM_CAP_DEFAULT_GB 0
#endif
#include <pthread/qos.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <mach/thread_policy.h>
#include <assert.h>
#include <stdatomic.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>

// ---------- Slot table, thunks, unimplemented stubs ----------
typedef struct { _Atomic uint64_t cnt; void *fn; } nvn_slot_t;
nvn_slot_t nvn_slot[NVN_NFUNC];                 // The thunk accesses it by i*16; the layout must not change
_Static_assert(sizeof(nvn_slot_t) == 16, "the trampolines are addressed in 16-byte steps");
extern void *nvn_thunk[NVN_NFUNC], *nvn_thunk_fast[NVN_NFUNC];
// Call counts (the counting trampolines, nvn_thunks.S): only when asked for (DM_NVN_COUNT=1, or a per-frame table DM_NVN_TSV with its call rows: DM_NVN_TSV_CALLS=0 writes only timing), as
// each count is an atomic add on a cache line all recording threads share. Otherwise the game gets the uncounted trampolines and the per-frame call lines are not written
// s51 (lane A, 2026-11-13): MEASUREMENT ONLY, SNAPRYU_S51=1 on (default off). Every NVN entry point's calls (the gate's counting, nvn_slot[i].cnt) and time
// (the DM_NVN_PROF timing wrapper nvn_prof_entry, nvn_prof_ticks[i], harvested each frame into s51_acc[i]) per 2 s, logged with s49's NVN line ("s51: ...").
// Max per call and per-thread counts are not available from the shared trampoline (it only sums). nvnQueuePresentTexture stays unwrapped (s49 times it).
static int s51_on(void) { static int v = -1; if (v < 0) v = dm_env_bool("SNAPRYU_S51", 0); return v; }   // s54: default off (SNAPRYU_S51=1 on)
static _Atomic uint64_t s51_acc[NVN_NFUNC];
static _Atomic uint64_t s51_sw_t0, s51_sw_expired, s51_sw_already, s51_sw_ok;   // nvnSyncWait: timeout 0 calls, results
static int nvn_counting(void) {
    static int v = -1;
    if (v < 0) v = dm_env_bool("DM_NVN_COUNT", 0) || (getenv("DM_NVN_TSV") && dm_env_bool("DM_NVN_TSV_CALLS", 1)) || s51_on();
    return v;
}
static int nvn_prof_on(void) {
    static int v = -1;
    if (v < 0) v = dm_env_bool("DM_NVN_PROF", 0);
    return v;
}
__attribute__((weak)) int vk_slowsub_enabled(void) { return 0; }
extern const char *nvn_names[NVN_NFUNC];
extern void nvn_unimpl_entry(void);
extern void nvn_prof_entry(void);
extern void nvn_big_entry(void);
void *nvn_big_real[NVN_NFUNC];            // the real implementation of functions that run on the big host stack (nvn_entry.S nvn_big_entry)
void *nvn_real[NVN_NFUNC];               // DM_NVN_PROF: the real implementation called by the timing wrapper
_Atomic uint64_t nvn_prof_ticks[NVN_NFUNC]; // DM_NVN_PROF: cumulative time of each function (cntvct counts)
static uint8_t g_unimpl_seen[NVN_NFUNC];

uint64_t nvn_unimpl_c(nvn_slot_t *slot, uint64_t x0, uint64_t x1, uint64_t x2) {
    unsigned i = (unsigned)(slot - nvn_slot);
    if (!g_unimpl_seen[i]) {   // a flag, not a count (nvn_slot counts the calls): one byte counted up wrapped at 256, and a function called every few frames printed its "once" line again and again (Super Mario RPG: 15 times in six minutes)
        g_unimpl_seen[i] = 1;
        LOG("[RED] NVN unimplemented function called: %s (x0=%#llx x1=%#llx x2=%#llx)", nvn_names[i], x0, x1, x2);
    }
    return 0;
}

typedef struct { const char *name; void *fn; } nvn_impl;
#define NVN(name, ret, ...)                                                                       \
    static ret h_##name(__VA_ARGS__);                                                             \
    static const NVNT_##name chk_##name __attribute__((unused)) = h_##name;                       \
    __attribute__((used, DM_SECTION("swnvn"))) static const nvn_impl e_##name = {#name, (void *)h_##name}; \
    static ret h_##name(__VA_ARGS__)
// Newer interfaces without prototypes: no signature check
#define NVN_NOPROTO(name, ret, ...)                                                               \
    static ret h_##name(__VA_ARGS__);                                                             \
    __attribute__((used, DM_SECTION("swnvn"))) static const nvn_impl e_##name = {#name, (void *)h_##name}; \
    static ret h_##name(__VA_ARGS__)

static int g_log;
static pthread_mutex_t g_sub_mu = PTHREAD_MUTEX_INITIALIZER;
// s46: the replay on a thread of its own (the block before nvnQueueSubmitCommands)
static void s46_drain(int why);
static int s46_fin_queue(const void *t);   // s46pc: a texture's (tex_t) finalization queued behind the replay work (1), or 0: do it here
uint64_t nvn_fence_now(void);
static int nvn_fence_wait(uint64_t api, uint64_t timeout_ns);
uint64_t g_nvn_fs_ticket; int g_nvn_fs_skip;   // OP_FENCE_SYNC's value (gfx_vk_exec.c); skipped when the submit marked the syncs
static _Atomic uint64_t g_serial;
uint64_t nvn_new_serial(void) { return ++g_serial; }
void nvn_serial_floor(uint64_t s) { uint64_t c = atomic_load(&g_serial); while (c < s && !atomic_compare_exchange_weak(&g_serial, &c, s)) {} }
static unsigned g_nsem;                          // Number of semantic implementations (filled by nvn_init_slots)
#define OLOG(...) do { if (g_log) LOG("[nvn] " __VA_ARGS__); } while (0)

static void nvn_init_slots(void) {
    static int done; if (done) return; done = 1;
    g_log = dm_env_bool("DM_NVN_LOG", 0);
    unsigned long sz;
    const nvn_impl *im = (const nvn_impl *)getsectiondata(&_mh_execute_header, "__DATA", "swnvn", &sz);
    unsigned nim = im ? (unsigned)(sz / sizeof *im) : 0, hit = 0;
    for (unsigned i = 0; i < NVN_NFUNC; i++) nvn_slot[i].fn = (void *)nvn_unimpl_entry;
    for (unsigned k = 0; k < nim; k++) {
        unsigned i = 0;
        while (i < NVN_NFUNC && strcmp(nvn_names[i], im[k].name)) i++;
        if (i == NVN_NFUNC) die("NVN implementation %s is not in main's name table", im[k].name);
        nvn_slot[i].fn = im[k].fn; hit++;
    }
    g_nsem = hit;
}

#if defined(DM_SNAPRYU)
// SnapRYU (dm/snapryu/nvnh_api.h): the game reaches each function through the emulator's gate (NVN_HOST_BRIDGE.md §4.1), which moves the call from the guest
// stack to the guest thread's host stack and calls nvn_slot[i] as the thunks do; lookups hand out the gate's entries once it has set them
static void *const *_Atomic g_nvnh_gates;
static _Atomic int g_nvnh_guest_calls;   // the command memory callback (cmd_alloc_keep): off under the gate, see nvnh_api.h
void nvnh_set_gates(void *const *gates) { atomic_store(&g_nvnh_gates, gates); }
void nvnh_set_guest_calls(int on) { atomic_store(&g_nvnh_guest_calls, on); }
int nvnh_guest_calls(void) { return atomic_load(&g_nvnh_guest_calls); }
static _Atomic(nvnh_defer_fn) g_nvnh_defer;   // s55
void nvnh_set_defer_call(nvnh_defer_fn fn) { atomic_store(&g_nvnh_defer, fn); }
static int (*_Atomic g_nvnh_defer_pending)(void);   // s55order
void nvnh_set_defer_pending(int (*fn)(void)) { atomic_store(&g_nvnh_defer_pending, fn); }
unsigned nvnh_nfunc(void) { return NVN_NFUNC; }
const char *nvnh_name(unsigned i) { return i < NVN_NFUNC ? nvn_names[i] : NULL; }
void *nvnh_slot(unsigned i) { nvn_init_slots(); return i < NVN_NFUNC ? (void *)&nvn_slot[i] : NULL; }
int nvnh_counting(void) { return nvn_counting(); }
#endif
#if defined(DM_SNAPRYU)
static int nvrm_offered(void);   // nvnTextureGetNvRmSurfaceNVX (below): SNAPRYU_MOVIE_NVRM=0 hands out NULL, as before it existed
#endif
static void *nvn_lookup(const char *name) {
#if defined(DM_SNAPRYU)
    if (name && !strcmp(name, "nvnTextureGetNvRmSurfaceNVX") && !nvrm_offered()) return NULL;
#endif
    nvn_init_slots();
    for (unsigned i = 0; i < NVN_NFUNC; i++)
#if defined(DM_SNAPRYU)
        if (!strcmp(nvn_names[i], name)) { void *const *g = atomic_load(&g_nvnh_gates); return g ? g[i] : nvn_counting() ? nvn_thunk[i] : nvn_thunk_fast[i]; }
#else
        if (!strcmp(nvn_names[i], name)) return nvn_counting() ? nvn_thunk[i] : nvn_thunk_fast[i];
#endif
    LOG("[RED] NVN address lookup of an unknown name: %s", name ? name : "(null)");
    return NULL;
}

// nvnBootstrapLoader is imported by main (defined in sdk); after it is forcibly taken over, the NVN driver in sdk is no longer referenced
HLE_FORCE("nvnBootstrapLoader", "the NVN graphics API is replaced wholesale with a host null device (Metal behind it); the SDK's NVN driver does not run",
          void *, h_nvnBootstrapLoader, const char *name) { return nvn_lookup(name); }
#if defined(DM_SNAPRYU)
void *nvnh_bootstrap_loader(const char *name) { return nvn_lookup(name); }
size_t nvnh_force_entries(const nvnh_force_t **out) { unsigned long sz; const nvnh_force_t *e = (const nvnh_force_t *)getsectiondata(&_mh_execute_header, "__DATA", "swforce", &sz); *out = e; return e ? sz / sizeof *e : 0; }
#endif

// ---------- Boolean parameters: Switch callers do not extend them, only look at the low 8 bits ----------
#define B(x) ((x) & 0xff)

#include "nvn_obj.h"
#include "nvn_capture.h"   // DM_NVN_CAPTURE hooks

// ---------- Device ----------
NVN(nvnDeviceBuilderSetDefaults, void, NVNdeviceBuilder *b) { memset(b, 0, sizeof(dev_builder_t)); }
NVN(nvnDeviceBuilderSetFlags, void, NVNdeviceBuilder *b, int f) { ((dev_builder_t *)b)->flags = f; }
NVN(nvnDeviceInitialize, NVNboolean, NVNdevice *d, const NVNdeviceBuilder *b) {
    dev_t_ *o = (dev_t_ *)d; memset(o, 0, sizeof *o);
    o->magic = MAGIC('D', 'E', 'V', 0); o->flags = ((const dev_builder_t *)b)->flags;
    const int switch2 = dm_sdk_ounce();
    nvn_gob_switch2 = nvn_device_uses_native_gobs(switch2, o->flags);
    int title_legacy = 0;
#if defined(DM_SNAPRYU)
    title_legacy = switch2 && nvnh_xcx_legacy_sectors();
    if (title_legacy) nvn_gob_switch2 = 0;
#endif
    if (switch2)
        LOG("[nvn] NVN2 block-linear texture sector order=%s device_flags=%#x xcx_override=%d",
            nvn_gob_switch2 ? "native" : "legacy", o->flags, title_legacy);
    o->origin = NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT; mtl_set_origin_lower_left(1);   // NVN's default; every game so far switched to upper-left right away, Link's Awakening keeps it
    mtl_set_depth_zero(0);   // NVN's default depth mode: near = -w (GL)
    OLOG("DeviceInitialize %p flags=%#x", (void *)d, o->flags);
    return 1;
}
NVN(nvnDeviceFinalize, void, NVNdevice *d) { ((dev_t_ *)d)->magic = 0; }
NVN(nvnDeviceGetProcAddress, PFNNVNGENERICFUNCPTRPROC, const NVNdevice *d, const char *name) {
    (void)d; return (PFNNVNGENERICFUNCPTRPROC)nvn_lookup(name);
}

// Device properties: values measured on Tegra X1 (nnheaders nvn_DeviceConstantsNX.h, obtained by calling nvnDeviceGetInteger item by item on SMO)
static const int g_devinfo[] = {
    // API version: 55.15 here, 53.313 for SDK 10 and older (nvn_api below; the profile's device_api overrides): SMBW (SDK 16) requires major == 55 and minor >= 15 (main 0x5a7b48); Super Mario 3D World + Bowser's Fury (SDK 10) requires major == 53 and minor >= 313 (main+0x711c88),
    // and on a mismatch it creates no device and leaves the device pointer null, which crashes in nnMain right after. DM_NVN_API=major.minor overrides
    [0x00] = 55, [0x01] = 15,
    [0x02] = 14, [0x03] = 65536, [0x04] = 256, [0x05] = 8, [0x06] = 16, [0x07] = 4, [0x08] = 16, [0x09] = 32,
    [0x0A] = 16, [0x0B] = 4, [0x0C] = 4, [0x0D] = 4, [0x0E] = 16, [0x0F] = 32, [0x10] = 32, [0x11] = 256, [0x12] = 256,
    [0x13] = 4, [0x14] = 8, [0x15] = 512, [0x16] = 256, [0x17] = 2, [0x18] = 256, [0x19] = 4096, [0x1A] = 131072,
    [0x1B] = 16, [0x1C] = 1536, [0x1D] = 1024, [0x1E] = 64, [0x1F] = 1536, [0x20] = 65535, [0x21] = 65535, [0x22] = 65535,
    [0x23] = 8, [0x24] = 1048576, [0x25] = 4096, [0x26] = 16, [0x27] = 4096, [0x28] = 1, [0x29] = 1, [0x2A] = 1,
    [0x2B] = 262144, [0x2C] = 15, [0x2D] = 2048, [0x2E] = 1, [0x2F] = 1, [0x30] = 14, [0x31] = 5, [0x32] = 1, [0x33] = 8,
    [0x34] = 8, [0x35] = 4, [0x36] = 32, [0x37] = 128, [0x38] = 32, [0x39] = 128, [0x3A] = 65536, [0x3B] = 1, [0x3C] = 4,
    [0x3D] = 16384, [0x3E] = 134217728, [0x3F] = 2048, [0x40] = 16384, [0x41] = 16384, [0x42] = 1, [0x43] = 1, [0x44] = 1,
    [0x45] = 1, [0x46] = 5, [0x47] = 1, [0x48] = 1, [0x49] = 1, [0x4A] = 1, [0x4B] = 1, [0x4C] = 1, [0x4D] = 16,
    [0x4E] = 1024, [0x4F] = 32, [0x50] = 4096, [0x51] = 65536, [0x52] = 65536, [0x53] = 256, [0x54] = 16384,
    [0x55] = 262144, [0x56] = 4096, [0x57] = 1, [0x58] = 4, [0x59] = 2, [0x5A] = 0, [0x5B] = 4096, [0x5C] = 16384,
    [0x5D] = 4096, [0x5E] = 128, [0x5F] = 4096,
};
// The Switch 2's values: NVN2 compiled into the game's own sdk answers from constants (Donkey Kong Bananza, sdk 20.5.19: the switch at sdk+0x5d9960 and its table lookup
// sdk+0x5c0a20, read statically; the switch's own constants, among them the versions, are read from the game's sdk at run time, dm_sdk_nvn2_item, and this table has the newest seen, SDK 21.4.4's).
// The item numbers are NVN's: API 231.39 at 0 / 1 and GPU code 201.0-201.20 at 0x2E-0x31 (0xc9 = the version of its shaders' control sections).
// Ampere differs from the X1 in: 32 vertex bindings (the host keeps 16, all its tables hold) and attributes, 1,024 compute threads, an unbounded dispatch width, 16 texture
// levels, 16 KB scratch granularity, 2 KB shader code padding, 32 separate sampler bindings, and items up to 0xA9. DEVINFO_RT: items NVN2 reads from the device's own GPU
// description at run time (scratch scale factors, L2 size, layers, texture sizes, linear stride alignment, pool page size, …), not knowable from the binary: these keep the X1 table's
// value below 0x60, and above it answer 0 with a red line as before
enum { DEVINFO_RT = -1 };
static const int g_devinfo2[] = {
    [0x00] = 231, [0x01] = 39, [0x02] = 14, [0x03] = 65536, [0x04] = 256, [0x05] = 8, [0x06] = 16 /* NVN2 32 */, [0x07] = 4, [0x08] = 16, [0x09] = 32, [0x0A] = 16, [0x0B] = 4,
    [0x0C] = 4, [0x0D] = 4, [0x0E] = 32, [0x0F] = 32, [0x10] = 32, [0x11] = 256, [0x12] = 256, [0x13] = 4, [0x14] = 8, [0x15] = 512, [0x16] = 256, [0x17] = DEVINFO_RT,
    [0x18] = DEVINFO_RT, [0x19] = 4096, [0x1A] = 16384, [0x1B] = 16, [0x1C] = 1024, [0x1D] = 1024, [0x1E] = 64, [0x1F] = 1024, [0x20] = 2147483647, [0x21] = 65535, [0x22] = 65535,
    [0x23] = 8, [0x24] = 1048576, [0x25] = 4096, [0x26] = 16, [0x27] = 4096, [0x28] = 1, [0x29] = 1, [0x2A] = 1, [0x2B] = DEVINFO_RT, [0x2C] = 16, [0x2D] = DEVINFO_RT,
    [0x2E] = 201, [0x2F] = 201, [0x30] = 20, [0x31] = 0, [0x32] = 1, [0x33] = 8, [0x34] = 8, [0x35] = 4, [0x36] = 32, [0x37] = DEVINFO_RT, [0x38] = DEVINFO_RT, [0x39] = 128,
    [0x3A] = DEVINFO_RT, [0x3B] = 1, [0x3C] = 4, [0x3D] = DEVINFO_RT, [0x3E] = DEVINFO_RT, [0x3F] = DEVINFO_RT, [0x40] = DEVINFO_RT, [0x41] = DEVINFO_RT, [0x42] = 1, [0x43] = 1,
    [0x44] = 1, [0x45] = 1, [0x46] = 5, [0x47] = 1, [0x48] = 1, [0x49] = 1, [0x4A] = 1, [0x4B] = 1, [0x4C] = 1, [0x4D] = 16, [0x4E] = 2048, [0x4F] = 32, [0x50] = 4096,
    [0x51] = 65536, [0x52] = 65536, [0x53] = 256, [0x54] = 16384, [0x55] = 262144, [0x56] = 4096, [0x57] = 1, [0x58] = 4, [0x59] = 2, [0x5A] = 0, [0x5B] = 4096, [0x5C] = 16384,
    [0x5D] = 4096, [0x5E] = 128, [0x5F] = 32, [0x60] = 65535, [0x61] = 1, [0x62] = DEVINFO_RT, [0x63] = 256, [0x64] = 16, [0x65] = 65535, [0x66] = 65535, [0x67] = 256,
    [0x68] = 1, [0x69] = 16, [0x6A] = 16, [0x6B] = 16, [0x6C] = 1, [0x6D] = 1, [0x6E] = 1, [0x6F] = 256, [0x70] = 0, [0x71] = 16, [0x72] = 8, [0x73] = 16, [0x74] = 32,
    [0x75] = 31, [0x76] = 536870912, [0x77] = 16777216, [0x78] = 16777216, [0x79] = 1073741824, [0x7A] = 32, [0x7B] = 1, [0x7C] = 64, [0x7D] = DEVINFO_RT, [0x7E] = 1,
    [0x7F] = 2147483647, [0x80] = 32, [0x81] = 32, [0x82] = 4194303, [0x83] = 512, [0x84] = 256, [0x85] = 32, [0x86] = 16383, [0x87] = DEVINFO_RT, [0x88] = 8, [0x89] = 0,
    [0x8A] = 0, [0x8B] = 4, [0x8C] = 256, [0x8D] = 16, [0x8E] = 0, [0x8F] = 1, [0x90] = 31, [0x91] = 0, [0x92] = 64, [0x93] = 1, [0x94] = 58368, [0x95] = 24576, [0x96] = 0,
    [0x97] = 256, [0x98] = 262144, [0x99] = DEVINFO_RT, [0x9A] = DEVINFO_RT, [0x9B] = 0, [0x9C] = 201, [0x9D] = 14, [0x9E] = 201, [0x9F] = 20, [0xA0] = 163840, [0xA1] = 8,
    [0xA2] = 4, [0xA3] = 256, [0xA4] = 256, [0xA5] = 4, [0xA6] = 65536, [0xA7] = 201, [0xA8] = 5, [0xA9] = 1,
};
// The NVN API version the game's own driver would report follows its SDK: games check it and create no device on a mismatch. SDK 10 and older are API 53 (Super Mario 3D World 10.4,
// Age of Calamity 9.6, Link's Awakening 8, Odyssey 7.3, Three Houses 6.5); SDK 11 and later take 55.15
#if defined(DM_SNAPRYU)
// z1: SnapRYU builds no host loader (loader.c): the gate reads the sdk module's version string at load (nvn_gate.cpp ReadSdkVersion) and hands it over
static _Atomic int g_nvnh_sdk_major;
void nvnh_set_sdk_major(int major) { atomic_store(&g_nvnh_sdk_major, major); }
int dm_sdk_major(void) { return atomic_load(&g_nvnh_sdk_major); }
// s69: Eden's use_asynchronous_shaders for the running title, handed over by the gate (nvn_gate.cpp); -1 = not handed over. Read by gfx_vk_eden.inc eden_async
static _Atomic int g_nvnh_eden_async = -1;
void nvnh_set_eden_async(int on) { atomic_store(&g_nvnh_eden_async, on ? 1 : 0); }
int nvnh_eden_async_setting(void) { return atomic_load(&g_nvnh_eden_async); }
// NVN2: the gate reads the sdk module's build spec and NVN2's nvnDeviceGetInteger constants at load for Switch 2 programs (nvn_gate.cpp ReadNvn2, scanned as
// loader.c dm_sdk_ounce / dm_sdk_nvn2_item scan them). Nothing sets them for a Switch 1 program, which then gets 0 as from the weak stubs below
static _Atomic int g_nvnh_ounce;
static _Atomic unsigned g_nvnh_nvn2_n;
static int g_nvnh_nvn2_v[256]; static unsigned char g_nvnh_nvn2_k[256];
void nvnh_set_nvn2(int ounce, const int *values, const unsigned char *known, unsigned count) {
    if (count > 256) count = 256;
    atomic_store(&g_nvnh_nvn2_n, 0u);
    for (unsigned i = 0; i < count; i++) { g_nvnh_nvn2_v[i] = values[i]; g_nvnh_nvn2_k[i] = known[i]; }
    atomic_store(&g_nvnh_nvn2_n, count);
    atomic_store(&g_nvnh_ounce, ounce ? 1 : 0);
    nvnh_policy_set_channel(ounce ? NVNH_CH_SWITCH2 : NVNH_CH_SWITCH1);
}
int dm_sdk_ounce(void) { return atomic_load(&g_nvnh_ounce); }
int dm_sdk_nvn2_item(unsigned item, int *out) {
    if (item >= atomic_load(&g_nvnh_nvn2_n) || !g_nvnh_nvn2_k[item]) return 0;
    *out = g_nvnh_nvn2_v[item]; return 1;
}
#else
__attribute__((weak)) int dm_sdk_major(void) { return 0; }   // loader.c; graphics unit tests have no loader
__attribute__((weak)) int dm_sdk_ounce(void) { return 0; }
__attribute__((weak)) int dm_sdk_nvn2_item(unsigned item, int *out) { (void)item; (void)out; return 0; }
#endif
__attribute__((weak)) int dm_glslc_gpu_code(int *major, int *minor) { *major = *minor = 0; return 0; }   // hle_glslc.c: the game's own GLSLC's GPU code version
static void nvn_api(int api[2]) {
#ifdef DM_GAME_NVN_API_MAJOR
    api[0] = DM_GAME_NVN_API_MAJOR; api[1] = DM_GAME_NVN_API_MINOR; LOG("[nvn] device API %d.%d (game profile device_api)", api[0], api[1]);
#else
    // The Switch 2's NVN2 is API 231, and its minor moves with the SDK: the game's sdk holds the answer of its own driver (dm_sdk_nvn2_item). Games require it and create their graphics system
    // only then: Donkey Kong Bananza (SDK 20.5.19) major == 231 and minor >= 30 (main+0x5c61a4), Splatoon Raiders (SDK 21.4.4) minor >= 39 (main+0x31b86b0)
    int m = dm_sdk_major();
    if (dm_sdk_ounce()) { api[0] = 231; if (!dm_sdk_nvn2_item(1, &api[1])) api[1] = g_devinfo2[1]; }
    else { api[0] = DM_SDK_OLD(m) ? 53 : g_devinfo[0]; api[1] = DM_SDK_OLD(m) ? 313 : g_devinfo[1]; }
    LOG("[nvn] device API %d.%d (SDK %d%s)", api[0], api[1], m, dm_sdk_ounce() ? ", Switch 2" : "");
#endif
}
NVN(nvnDeviceGetInteger, void, const NVNdevice *d, NVNdeviceInfo what, int *out) {
    (void)d;
    unsigned w = (unsigned)what;
    // 0x5F separate sampler binding count and 0x60/0x61 are not in the table measured on SMO: 0x5F is given 4096 per the sampler pool limit, unverified; 0x60/0x61 report a failure and return 0
    // 0x67 (SDK 19): FINAL FANTASY TACTICS - The Ivalice Chronicles reads it before every program it loads and passes it as the alignment of its copies of the shader's control section and code
    // (main+0x49800; its allocator raises anything below 8 to 8). Not measured on hardware: 256, the alignment of shader code in a memory pool; the host reads shaders by key, so any value works
    if (dm_sdk_ounce() && w < sizeof g_devinfo2 / sizeof *g_devinfo2 && (g_devinfo2[w] != DEVINFO_RT || w >= sizeof g_devinfo / sizeof *g_devinfo)) {
        if (g_devinfo2[w] == DEVINFO_RT) { LOG("[RED] nvnDeviceGetInteger item %#x: NVN2 reads it from the GPU at run time, not known here; returning 0", w); *out = 0; return; }
        *out = w <= 1 ? 0 : g_devinfo2[w];
        if (w > 1) { dm_sdk_nvn2_item(w, out); OLOG("DeviceGetInteger %#x -> %d (NVN2)", w, *out); return; }   // the sdk's own constant where its switch has one: the GPU code versions move with the SDK
    } else if (w == 0x67) { *out = 256; return; }
    if (w >= sizeof g_devinfo / sizeof *g_devinfo) { LOG("[RED] nvnDeviceGetInteger unknown item %#x, returning 0", w); *out = 0; return; }
    *out = g_devinfo[w];
    // 0x2E / 0x30 describe the GPU code the host can translate, not the linked SDK's driver. Precompiled shaders can come from a newer compiler: ASTRAL CHAIN links SDK 6.4 but its
    // hwfillcolor.vso is 1.15; main+0x9e97d0 rejects the old SDK-based answer 1.14 and initialization unwinds into a null read at main+0x9c0d1c. Our chain translates through 1.16
    // (Bayonetta 3), so advertise that range for every SDK. Retain the floor from a game's own run-time GLSLC (Catherine: Full Body), whose outputs the build also translates.
    if (w == 0x2E || w == 0x30) {
        int gv[2], cur[2] = {1, 16};
        if (dm_glslc_gpu_code(&gv[0], &gv[1]) && (gv[0] > cur[0] || (gv[0] == cur[0] && gv[1] > cur[1]))) { cur[0] = gv[0]; cur[1] = gv[1]; }
        *out = w == 0x2E ? cur[0] : cur[1];
    }
    if (w <= 1) { static int api[2] = {-1, -1}; if (api[0] < 0) { nvn_api(api); const char *e = getenv("DM_NVN_API"); if (e) sscanf(e, "%d.%d", &api[0], &api[1]); } *out = api[w]; }
    OLOG("DeviceGetInteger %#x -> %d", w, *out);
}
NVN(nvnDeviceGetImageHandle, NVNimageHandle, const NVNdevice *d, int id) { (void)d; return (NVNimageHandle)id; }
// Separate texture / sampler handles: value = descriptor index (the sampler index goes in bit 20 and above, consistent with the bit layout of combined handles)
NVN(nvnDeviceGetSeparateTextureHandle, NVNseparateTextureHandle, const NVNdevice *d, int id) { (void)d; return (NVNseparateTextureHandle){(uint64_t)id}; }
NVN(nvnDeviceGetSeparateSamplerHandle, NVNseparateSamplerHandle, const NVNdevice *d, int id) { (void)d; return (NVNseparateSamplerHandle){(uint64_t)id << 20}; }
NVN(nvnDeviceInstallDebugCallback, void, NVNdevice *d, const PFNNVNDEBUGCALLBACKPROC cb, void *data, uint32_t enable) {
    dev_t_ *o = (dev_t_ *)d; o->dbg_cb = B(enable) ? (void *)cb : NULL; o->dbg_data = data;
}
NVN(nvnDeviceSetWindowOriginMode, void, NVNdevice *d, NVNwindowOriginMode m) { ((dev_t_ *)d)->origin = m; mtl_set_origin_lower_left(m == NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT); LOG("[nvn] window origin %s", m ? "upper left (as D3D / Metal)" : "lower left (GL)"); }
NVN(nvnDeviceSetDepthMode, void, NVNdevice *d, NVNdepthMode m) { ((dev_t_ *)d)->depth_mode = m; mtl_set_depth_zero(m != 0); LOG("[nvn] depth mode %s", m ? "near=0 (as D3D / Metal)" : "near=-w (GL)"); }
// Pokémon Sword sets neither mode and reads both, keeping NVN's defaults (lower-left origin, near = -w); the two were red stubs
NVN(nvnDeviceGetWindowOriginMode, NVNwindowOriginMode, const NVNdevice *d) { return ((const dev_t_ *)d)->origin; }
NVN(nvnDeviceGetDepthMode, NVNdepthMode, const NVNdevice *d) { return ((const dev_t_ *)d)->depth_mode; }
NVN(nvnDeviceFinalizeCommandHandle, void, NVNdevice *d, NVNcommandHandle h) { (void)d; (void)h; }

// ---------- Memory pools ----------
NVN(nvnMemoryPoolBuilderSetDefaults, void, NVNmemoryPoolBuilder *b) { memset(b, 0, sizeof(pool_builder_t)); }
NVN(nvnMemoryPoolBuilderSetDevice, void, NVNmemoryPoolBuilder *b, NVNdevice *d) { ((pool_builder_t *)b)->dev = d; }
NVN(nvnMemoryPoolBuilderSetStorage, void, NVNmemoryPoolBuilder *b, void *m, size_t n) { ((pool_builder_t *)b)->mem = m; ((pool_builder_t *)b)->size = n; }
NVN(nvnMemoryPoolBuilderSetFlags, void, NVNmemoryPoolBuilder *b, int f) { ((pool_builder_t *)b)->flags = f; }
static uint8_t *vpool_reserve(pool_t *o); static void vpool_release(pool_t *o);   // sparse virtual pools, see MapVirtual
NVN(nvnMemoryPoolInitialize, NVNboolean, NVNmemoryPool *p, const NVNmemoryPoolBuilder *b) {
    const pool_builder_t *s = (const pool_builder_t *)b; pool_t *o = (pool_t *)p;
    o->magic = MAGIC('P', 'O', 'O', 'L'); o->flags = s->flags; o->mem = s->mem; o->size = s->size; o->vp = NULL; o->vmode = 0; o->gpu_written = 0;
    if (!o->mem && (o->flags & 0x200)) { uint8_t *vr = vpool_reserve(o); if (vr) o->mem = vr; }   // a virtual pool's own address range until its first mapping decides (see MapVirtual)
    else if (o->mem) { mtl_pool_add(o->mem, o->size); nvn_dirty_add_range(o->mem, o->size); }
#if defined(DM_SNAPRYU)
    nvnc_pool_add((uint64_t)(uintptr_t)o, (uint64_t)(uintptr_t)o->mem, o->size);
    if (s->mem) nvnh_watch_selftest(o->mem, o->size, !(o->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS));   // SNAPRYU_NVN_WATCH_SELFTEST=1 only (nvnh_rt.c)
#endif
    if (!o->mem && !(o->flags & 0x200)) LOG("[RED] MemoryPoolInitialize: non-virtual pool has no storage flags=%#x size=%#llx", o->flags, o->size);
    static int vlog = -1; if (vlog < 0) vlog = dm_env_bool("DM_NVN_VLOG", 0);
    if (vlog) { LOG("[nvn] MemoryPool %p mem=%p size=%#llx flags=%#x", (void *)p, (void *)o->mem, (unsigned long long)o->size, o->flags); void dm_backtrace(uint64_t fp); dm_backtrace((uint64_t)__builtin_frame_address(0)); }
    OLOG("MemoryPool %p mem=%p size=%#llx flags=%#x", (void *)p, (void *)o->mem, o->size, o->flags);
    return 1;
}
static void fl_add(const uint8_t *a, uint64_t n); static void fl_drop(const uint8_t *a, uint64_t n);   // flushed ranges, see nvn_flushed
NVN(nvnMemoryPoolFinalize, void, NVNmemoryPool *p) {
    s46_drain(2);   // s46: queued replay work may still read the pool
#if defined(DM_SNAPRYU)
    nvnc_pool_del((uint64_t)(uintptr_t)p);
#endif
    // Dead to the replay first (its IDs marked gone under g_rmu, the magic cleared), then torn down: a texture resolving on the submit thread must not find the page table or the storage already gone
    mtl_alias_drop_pool(p); ((pool_t *)p)->magic = 0;
    if (((pool_t *)p)->flags & 0x200 && ((pool_t *)p)->vp) vpool_release((pool_t *)p);
    if (((pool_t *)p)->mem && !(((pool_t *)p)->flags & 0x200)) {   // A virtual pool's storage is borrowed from a physical pool; do not unregister it
 nvn_dirty_remove_range(((pool_t *)p)->mem); mtl_pool_del(((pool_t *)p)->mem); mtl_sp_phys_gone(((pool_t *)p)->mem, ((pool_t *)p)->size); fl_drop(((pool_t *)p)->mem, ((pool_t *)p)->size); } }
static void ft_flush(const uint8_t *a, uint64_t n);
NVN(nvnMemoryPoolFlushMappedRange, void, const NVNmemoryPool *p, ptrdiff_t off, size_t n) {   // see ft_add and nvn_flushed
    const pool_t *o = (const pool_t *)p;
    if (!o->mem) return;
    if (!(o->flags & 0x200)) fl_add(o->mem + off, n);
    ft_flush(o->mem + off, n);
#if defined(DM_SNAPRYU)
    // F2 provenance is independent of the legacy optional dirty stamp below.
    if (off >= 0 && (uint64_t)off < o->size && n) {
        uint64_t len = n < o->size - (uint64_t)off ? n : o->size - (uint64_t)off;
        nvnc_cpu((uint64_t)(uintptr_t)(o->mem + off), len, NVNC_CPU_FLUSH);
    }
    // s25: what the CPU flushed is stamped written, as a host write is (dm_guest_write_prepare). SnapRYU on Windows leaves packaged textures unprotected
    // (gfx_vk_tex.c pkg_protect: VirtualProtect too slow), so a guest CPU write into one after its upload went unseen and the GPU kept the old texels.
    // Xenoblade 3 rewrites uploaded textures (s24's checks, run 30: about 430 in 4.5 min) and showed objects in another texture's content (bright yellow)
    // for seconds; it publishes its CPU writes with this call. The next use of a packaged texture in the range uploads it again (gfx_vk_tex.c, its
    // dirty-span check). DM_VK_FLUSH_STAMP=0 off
    static int stamp = -1; if (stamp < 0) { const char *e = getenv("DM_VK_FLUSH_STAMP"); stamp = !e || !*e || atoi(e) != 0;
        LOG("s25: CPU flushes of memory pool ranges %s (DM_VK_FLUSH_STAMP=%d)", stamp ? "stamp their pages written: packaged textures in them are uploaded again at their next use" : "are not stamped", stamp); }
    if (stamp && !(o->flags & 0x200) && off >= 0 && (uint64_t)off < o->size && n) {
        uint64_t len = n < o->size - (uint64_t)off ? n : o->size - (uint64_t)off;
        dm_guest_write_prepare(o->mem + off, len);
        static _Atomic uint64_t calls, bytes; uint64_t c = atomic_fetch_add(&calls, 1) + 1, b = atomic_fetch_add(&bytes, len) + len;
        if (!(c & (c - 1)) || !(c & 0x3fff)) LOG("s25: %llu CPU flushes stamped, %.1f MB in all (this one %p +%#llx)", (unsigned long long)c, b / 1048576.0, (void *)(o->mem + off), (unsigned long long)len);
    }
#endif
}
#if defined(DM_SNAPRYU)
void vk_pool_note_addr(const void *mem, uint64_t size);
void vk_pool_note_large_addr(const void *mem, uint64_t size);
void vk_pool_note_large_tex(const void *mem, uint64_t size);
static inline void nvn_note_pool_addr_range(const pool_t *pool, int64_t off, uint64_t size) {
    if (!pool || !pool->mem || off < 0) return;
    if (pool->flags & (NVN_MEMORY_POOL_FLAGS_PHYSICAL |
                       NVN_MEMORY_POOL_FLAGS_SHADER_CODE | NVN_MEMORY_POOL_FLAGS_GPU_NO_ACCESS)) return;
    if ((pool->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) && pool->vmode != 1) return;
    const uint64_t uoff = (uint64_t)off;
    if (uoff >= pool->size) return;
    const uint64_t avail = pool->size - uoff;
    const uint64_t len = size == 0 ? 1 : (size < avail ? size : avail);
    vk_pool_note_addr(pool->mem + uoff, len);
}
#endif
NVN(nvnMemoryPoolGetBufferAddress, NVNbufferAddress, const NVNmemoryPool *p) {
    const pool_t *o = (const pool_t *)p;
#if defined(DM_SNAPRYU)
    // General GPU buffer heaps in EPD titles (e.g. Ocarina's 288-305 MB pools) are pre-populated
    // whole; multi-GiB (>= 1 GiB) unified asset/probe pools (Ocarina's 2.375 GiB 0x98000000 pool)
    // register for non-texture / pointer-referenced chunk materialization in vk_gmem_map.
    if (o && o->mem && o->size) {
        if (o->size < 0x40000000ull) {
            nvn_note_pool_addr_range(o, 0, o->size);
        } else if (!(o->flags & (NVN_MEMORY_POOL_FLAGS_VIRTUAL | NVN_MEMORY_POOL_FLAGS_PHYSICAL |
                                 NVN_MEMORY_POOL_FLAGS_SHADER_CODE | NVN_MEMORY_POOL_FLAGS_GPU_NO_ACCESS))) {
            vk_pool_note_large_addr(o->mem, o->size);
        }
    }
#endif
    return (NVNbufferAddress)(o->mem);
}

// ---------- Descriptor pools ----------
// One ID space per pool. In NVN a texture or sampler ID indexes the pool the command buffer has bound (SetTexturePool / SetSamplerPool), and two pools may use the same IDs. The replay keeps
// one table for each kind, so every pool gets a base in it, in creation order: registrations go to base + ID, and binds recorded on a command buffer get the base of the pool that command
// buffer last bound (bind_handles). A game with one pool of each kind is unchanged (base 0).
// Fire Emblem: Three Houses: a 12,544-entry texture pool and a 3,856-entry sampler pool for the scene, and 4,096-entry ones its 2D UI command buffer binds. Both fill IDs from 256 up; the scene's
// default 8×8 white texture overwrote the UI's textures, and the title menu's labels, the name entry and other menus drew as plain bars or not at all. The scene also registers each draw's
// textures into fresh IDs of a ring in its large pool (8,729 and up a few seconds in); with the table's capacity taken from the last pool alone, those all read as empty slots and the screen was black
enum { NDPOOL = 16 };
// r113: a pool is also known by the descriptor memory its object names (memory pool + offset, kept in the object by Initialize, so a copy of the object carries them),
// as the GPU knows it, and as hwaoi-recomp's runtime does (nvn_dpool_snapshot). Hyrule Warriors: Age of Imprisonment registers its reward icons and dialogue portraits into
// a second texture pool (IDs from 33024), but no SetTexturePool ever named that object's address: its handles were read in the first pool's numbering and drew other
// textures. DM_NVN_POOL_ADDR=0: by the object's address only, as before
static struct dpool_base { const void *pool; int base; const pool_t *mp; int64_t off; int n; } g_tpb[NDPOOL], g_spb[NDPOOL];
static int g_ntpb, g_nspb, g_tnext, g_snext;
static pthread_mutex_t g_dpool_mu = PTHREAD_MUTEX_INITIALIZER;
static int dpool_addr_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_NVN_POOL_ADDR"); v = !e || atoi(e) != 0; } return v; }
static int dpool_find(const struct dpool_base *t, int nt, const void *pool, int *by_mem) {   // the entry of a pool object: by its address, else by its descriptor memory; -1 none
    *by_mem = 0; if (!pool) return -1;
    for (int i = 0; i < nt; i++) if (t[i].pool == pool) return i;
    if (!dpool_addr_on()) return -1;
    const dpool_t *d = (const dpool_t *)pool;
    for (int i = 0; i < nt; i++) if (t[i].mp && t[i].mp == d->pool && t[i].off == d->off) { *by_mem = 1; return i; }
    return -1;
}
static void dpool_note(const char *kind, const char *what, const void *pool, int base) {
    static int n; if (n >= 24) return; n++;
    const dpool_t *d = (const dpool_t *)pool;
    LOG("[nvn] r113: %s pool object %p (memory pool %p +%#llx, %d entries) %s %d (DM_NVN_POOL_ADDR=0 off)", kind, pool, d ? (const void *)d->pool : NULL, d ? (unsigned long long)d->off : 0ULL, d ? (int)d->n : 0, what, base);
}
static int dpool_add(struct dpool_base *t, int *nt, int *next, const void *pool, int n, const char *kind) {   // → the pool's base (assigned at its first Initialize)
    pthread_mutex_lock(&g_dpool_mu);
    const dpool_t *d = (const dpool_t *)pool; int bm, i = dpool_find(t, *nt, pool, &bm);
    if (i < 0) {
        if (*nt == NDPOOL) { pthread_mutex_unlock(&g_dpool_mu); LOG("[RED] %s pools exceed %d: later ones share the first pool's numbering", kind, NDPOOL); return 0; }
        // r114: a pool whose descriptors lie inside an earlier pool's (the same memory pool, an offset within its entries) names the same descriptors on the GPU, so it
        // shares that pool's numbering from the entry it starts at. Hyrule Warriors: Age of Imprisonment initializes a second texture pool, registers its reward icons and
        // dialogue portraits through it, and only ever binds the first (r113's log): with a numbering of its own those registrations were never read. DM_NVN_POOL_ALIAS=0 off
        static int alias_on = -1; if (alias_on < 0) { const char *e = getenv("DM_NVN_POOL_ALIAS"); alias_on = !e || atoi(e) != 0; }
        int ov = -1, base = *next;
        for (int j = 0; j < *nt; j++) {
            if (!t[j].mp || t[j].mp != d->pool) continue;
            int64_t a0 = t[j].off, a1 = t[j].off + (int64_t)t[j].n * 32, b0 = d->off, b1 = d->off + (int64_t)n * 32;
            if (b0 >= a1 || a0 >= b1) continue;
            if (b0 >= a0 && (b0 - a0) % 32 == 0 && alias_on) { ov = j; break; }
            LOG("[nvn] r114: %s pool object %p (memory pool %p +%#llx, %d entries) overlaps pool #%d (+%#llx, %d entries) other than from inside it: numbered on its own", kind, pool, (const void *)d->pool, (unsigned long long)d->off, n, j + 1, (unsigned long long)t[j].off, t[j].n);
        }
        if (ov >= 0) base = t[ov].base + (int)((d->off - t[ov].off) / 32);
        i = *nt; t[i] = (struct dpool_base){pool, base, d->pool, d->off, n}; (*nt)++;
        if (ov < 0) *next += (n + 255) & ~255; else if (base + n > *next) *next = (base + n + 255) & ~255;
        if (ov >= 0) LOG("[nvn] r114: pool #%d (%s, %d entries) lies inside pool #%d's descriptors from its entry %lld: shares its numbering, from %d (as on the GPU; DM_NVN_POOL_ALIAS=0 off)", i + 1, kind, n, ov + 1, (long long)((d->off - t[ov].off) / 32), base);
        else if (i) LOG("[nvn] pool #%d (%s, %d entries): numbered from %d in the host table, separate from the earlier pools", i + 1, kind, n, t[i].base);
        LOG("[nvn] r114: %s pool #%d object %p: memory pool %p +%#llx, %d entries, numbered from %d", kind, i + 1, pool, (const void *)d->pool, (unsigned long long)d->off, n, base);
    } else if (bm) dpool_note(kind, "initialized at a new address over an earlier pool's descriptor memory: keeps its numbering from", pool, t[i].base);
    else { t[i].mp = d->pool; t[i].off = d->off; }
    int b = t[i].base; pthread_mutex_unlock(&g_dpool_mu); return b;
}
static int dpool_base(const struct dpool_base *t, int nt, const void *pool) { int bm, i = dpool_find(t, nt, pool, &bm); return i >= 0 ? t[i].base : 0; }
// the base for a call that names a pool object (Register*, Set*Pool), with the address of the object it was initialized at in *canon (what the replay looks up)
static int dpool_base_k(const struct dpool_base *t, int nt, const void *pool, const char *kind, const void **canon) {
    int bm, i = dpool_find(t, nt, pool, &bm);
    if (canon) *canon = i >= 0 ? t[i].pool : pool;
    if (i >= 0 && bm) dpool_note(kind, "is a copy of an initialized pool (same descriptor memory): numbered from", pool, t[i].base);
    else if (i < 0 && nt > 1) dpool_note(kind, "matches no initialized pool: read in the first pool's numbering, from", pool, 0);
    return i >= 0 ? t[i].base : 0;
}
static void dpool_bind_note(const char *kind, int base) {   // each pool numbering a command buffer binds, once
    static int seen[2][NDPOOL], ns[2]; int k = kind[0] == 's';
    for (int i = 0; i < ns[k]; i++) if (seen[k][i] == base) return;
    if (ns[k] < NDPOOL) seen[k][ns[k]++] = base;
    LOG("[nvn] r113: a command buffer binds the %s pool numbered from %d (first time)", kind, base);
}
int nvn_dpool_base(const void *pool, int tex) { return tex ? dpool_base(g_tpb, g_ntpb, pool) : dpool_base(g_spb, g_nspb, pool); }   // the replay's bound pools (nvn_mtl.m state_op)
// The pools each command buffer last bound are kept in its own host state (cmd_t tex_base / samp_base). They used to be a 64-entry list of command buffers that was never cleared:
// Dark Souls Remastered binds one of 12 sampler pools in more than 64 command buffers, and every later one read its samplers through the first pool's numbering
NVN(nvnTexturePoolInitialize, NVNboolean, NVNtexturePool *tp, const NVNmemoryPool *p, ptrdiff_t off, int n) {
    *(dpool_t *)tp = (dpool_t){(const pool_t *)p, off, n}; OLOG("TexturePool n=%d", n);
    dpool_add(g_tpb, &g_ntpb, &g_tnext, tp, n, "texture"); mtl_set_tex_pool_n(g_tnext);
    return 1;
}
NVN(nvnTexturePoolFinalize, void, NVNtexturePool *tp) { (void)tp; }
NVN(nvnTexturePoolRegisterTexture, void, const NVNtexturePool *tp, int id, const NVNtexture *t, const NVNtextureView *v) {
    mtl_reg_tex(dpool_base_k(g_tpb, g_ntpb, tp, "texture", NULL) + id, (const tex_t *)t, (const view_t *)v);
}
// Image descriptors live in the same pool index space as texture descriptors, and image handles are pool indices (nvnDeviceGetImageHandle; BindImages below), so an image
// registers into the same table. Hyrule Warriors: Age of Calamity registers the images its compute shaders write in the first battle (earlier games registered only textures)
NVN(nvnTexturePoolRegisterImage, void, const NVNtexturePool *tp, int id, const NVNtexture *t, const NVNtextureView *v) {
    mtl_reg_image(dpool_base_k(g_tpb, g_ntpb, tp, "texture", NULL) + id, (const tex_t *)t, (const view_t *)v);
}
NVN(nvnSamplerPoolInitialize, NVNboolean, NVNsamplerPool *sp, const NVNmemoryPool *p, ptrdiff_t off, int n) {
    *(dpool_t *)sp = (dpool_t){(const pool_t *)p, off, n}; OLOG("SamplerPool n=%d", n); dpool_add(g_spb, &g_nspb, &g_snext, sp, n, "sampler"); return 1;
}
NVN(nvnSamplerPoolFinalize, void, NVNsamplerPool *sp) { (void)sp; }
NVN(nvnSamplerPoolRegisterSampler, void, const NVNsamplerPool *sp, int id, const NVNsampler *s) { mtl_reg_samp(dpool_base_k(g_spb, g_nspb, sp, "sampler", NULL) + id, &((const samp_t *)s)->p); }
// straight from a builder, without a sampler object (FINAL FANTASY TACTICS - The Ivalice Chronicles registers its samplers this way)
NVN(nvnSamplerPoolRegisterSamplerBuilder, void, const NVNsamplerPool *sp, int id, const NVNsamplerBuilder *b) { mtl_reg_samp(dpool_base_k(g_spb, g_nspb, sp, "sampler", NULL) + id, &((const samp_builder_t *)b)->p); }
// Unreal Engine reads a descriptor pool's size back at device setup (Octopath Traveler 0)
NVN(nvnTexturePoolGetMemoryPool, const NVNmemoryPool *, const NVNtexturePool *tp) { return (const NVNmemoryPool *)((const dpool_t *)tp)->pool; }
NVN(nvnTexturePoolGetMemoryOffset, ptrdiff_t, const NVNtexturePool *tp) { return (ptrdiff_t)((const dpool_t *)tp)->off; }
NVN(nvnTexturePoolGetSize, int, const NVNtexturePool *tp) { return ((const dpool_t *)tp)->n; }
NVN(nvnSamplerPoolGetMemoryPool, const NVNmemoryPool *, const NVNsamplerPool *sp) { return (const NVNmemoryPool *)((const dpool_t *)sp)->pool; }
NVN(nvnSamplerPoolGetMemoryOffset, ptrdiff_t, const NVNsamplerPool *sp) { return (ptrdiff_t)((const dpool_t *)sp)->off; }
NVN(nvnSamplerPoolGetSize, int, const NVNsamplerPool *sp) { return ((const dpool_t *)sp)->n; }

// ---------- Textures ----------
#define TB(b) ((tex_builder_t *)(b))
NVN(nvnTextureBuilderSetDefaults, void, NVNtextureBuilder *b) {
    NVNdevice *dev = TB(b)->dev; memset(b, 0, sizeof(tex_builder_t)); TB(b)->dev = dev;
    TB(b)->d.target = NVN_TEXTURE_TARGET_2D; TB(b)->d.width = TB(b)->d.height = TB(b)->d.depth = TB(b)->d.levels = 1;
}
NVN(nvnTextureBuilderSetDevice, void, NVNtextureBuilder *b, NVNdevice *d) { TB(b)->dev = d; }
NVN(nvnTextureBuilderSetFlags, void, NVNtextureBuilder *b, int f) { TB(b)->d.flags = f; }
NVN(nvnTextureBuilderSetTarget, void, NVNtextureBuilder *b, NVNtextureTarget t) { TB(b)->d.target = t; }
NVN(nvnTextureBuilderSetWidth, void, NVNtextureBuilder *b, int v) { TB(b)->d.width = v; }
NVN(nvnTextureBuilderSetHeight, void, NVNtextureBuilder *b, int v) { TB(b)->d.height = v; }
NVN(nvnTextureBuilderSetDepth, void, NVNtextureBuilder *b, int v) { TB(b)->d.depth = v; }
NVN(nvnTextureBuilderSetSize1D, void, NVNtextureBuilder *b, int w) { TB(b)->d.width = w; TB(b)->d.height = TB(b)->d.depth = 1; }
NVN(nvnTextureBuilderSetLevels, void, NVNtextureBuilder *b, int v) { TB(b)->d.levels = v; }
NVN(nvnTextureBuilderSetFormat, void, NVNtextureBuilder *b, NVNformat f) { TB(b)->d.format = f; }
NVN(nvnTextureBuilderSetSamples, void, NVNtextureBuilder *b, int s) { TB(b)->d.samples = s; }
NVN(nvnTextureBuilderSetStride, void, NVNtextureBuilder *b, ptrdiff_t s) { TB(b)->d.stride = (uint32_t)s; }
NVN(nvnTextureBuilderSetStorage, void, NVNtextureBuilder *b, NVNmemoryPool *p, ptrdiff_t off) { TB(b)->pool = (pool_t *)p; TB(b)->off = off; }
NVN(nvnTextureBuilderSetPackagedTextureLayout, void, NVNtextureBuilder *b, const NVNpackagedTextureLayout *l) {
    TB(b)->has_layout = l != NULL; if (l) memcpy(TB(b)->layout, l->layout, 8);
    TB(b)->d.pkg_block_h = l ? l->layout[0] + 1 : 0;
    { static int on = -1; if (on < 0) { const char *e = getenv("DM_NVN_PKG_BW"); on = !(e && *e == '0'); }   // DM_NVN_PKG_BW=0: byte 1 ignored as before
      if (l && on) TB(b)->d.pkg_block_h |= (int)l->layout[1] << 16; }
}
NVN(nvnTextureBuilderGetFlags, NVNtextureFlags, const NVNtextureBuilder *b) { return (NVNtextureFlags)((const tex_builder_t *)b)->d.flags; }
static uint64_t g_layout_logged;
static void log_layout(const tex_builder_t *b, const nvn_texlayout *L) {
    if (b->has_layout && g_layout_logged++ < 16)
        LOG("[nvn] packaged texture %ux%ux%u levels %u format %#x target %d layout bytes %02x%02x%02x%02x%02x%02x%02x%02x → block height log2=%u (from layout byte 0) size %#llx",
            b->d.width, b->d.height, b->d.depth, b->d.levels, b->d.format, b->d.target, b->layout[0], b->layout[1], b->layout[2],
            b->layout[3], b->layout[4], b->layout[5], b->layout[6], b->layout[7], L->tileH, L->size);
}
NVN(nvnTextureBuilderGetStorageSize, size_t, const NVNtextureBuilder *b) {
    nvn_texlayout L; nvn_tex_layout(&((const tex_builder_t *)b)->d, &L);
    if (!L.bpb) LOG("[RED] TextureBuilderGetStorageSize unknown format %#x", ((const tex_builder_t *)b)->d.format);
    log_layout((const tex_builder_t *)b, &L);
    return L.size;
}
NVN(nvnTextureBuilderGetStorageAlignment, size_t, const NVNtextureBuilder *b) {
    nvn_texlayout L; nvn_tex_layout(&((const tex_builder_t *)b)->d, &L); return L.align;
}
// The tiled levels of a sparse texture and its tile size (nvn_tex_sparse_tiles). OCTOPATH TRAVELER (Unreal Engine 4 on SDK 3.5.1) sizes a sparse texture's mip tail as storage(all
// levels) − storage(numTiledLevels levels) and allocates it from its heap at boot (main+0x1f1a688); unimplemented, the count was stack garbage and it asked for the whole 1.75 GB texture twice
static void sparse_layout(const nvn_texdesc *d, NVNtextureSparseTileLayout *o) {
    uint32_t tw, th, td; memset(o, 0, sizeof *o);
    o->numTiledLevels = nvn_tex_sparse_tiles(d, &tw, &th, &td); o->tileWidth = (int)tw; o->tileHeight = (int)th; o->tileDepth = (int)td;
}
NVN(nvnTextureBuilderGetSparseTileLayout, void, const NVNtextureBuilder *b, NVNtextureSparseTileLayout *o) { sparse_layout(&((const tex_builder_t *)b)->d, o); }
#define TX(t) ((tex_t *)(t))
#define CTX(t) ((const tex_t *)(t))
// Textures the CPU fills in place (profile tex_flush_upload): Tears of the Kingdom streams its textures (TexToGo, already in the GPU's block-linear layout) straight into
// CPU-cached memory pools and publishes each with nvnMemoryPoolFlushMappedRange (9,436 calls at boot), without a packaged layout or WriteTexels. They stayed GPU-only
// textures with content 0, and the G-buffer's base colour came out black. Textures that can hold such data (not render targets, not linear, no packaged layout, in a pool
// the CPU can write) are registered by address range; a flush that covers part of one marks it CPU-written (mtl_tex_cpu_written: uploaded from guest memory, re-uploaded
// when its pages change). Off by default: in another game a flushed range could cover an image a shader writes, whose GPU content the upload would replace
typedef struct { const uint8_t *mem; uint64_t size; tex_t t; uint64_t stamp; const void *span; } flush_tex;   // stamp: dirty-page generation at registration (tex_dirty_upload); span: its tracked range (nvn_dirty_span), so a check needs no search over every pool
static flush_tex *g_ft; static size_t g_nft, g_cft; static pthread_mutex_t g_ft_mu = PTHREAD_MUTEX_INITIALIZER;
static void ft_add(const tex_t *t) {
    // Buffer textures are views onto the pool buffer the GPU reads directly (tex_mtl in nvn_mtl.m); an upload would push Age of Calamity's 1,048,576-texel R32F one through tex_desc, past Metal's 2D limit
    // COMPRESSIBLE is a memory-compression hint, not a data format: a game that sets it on every texture it creates (SD GUNDAM G GENERATION CROSS RAYS,
    // SDK 9.4.1) still writes plain texels, so those textures must be registered too or the CPU writes that follow stay invisible (its tutorial overlay's
    // background never appeared). A CPU_NO_ACCESS pool keeps the exclusion: there the compression tags may really be there.
    if (!DM_GAME_TEX_FLUSH_UPLOAD || !t->mem || !t->pool || t->has_layout || t->d.target == NVN_TEXTURE_TARGET_BUFFER || (t->pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) ||
        (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) return;
    pthread_mutex_lock(&g_ft_mu);
    if (g_nft == g_cft && !(g_ft = realloc(g_ft, (g_cft = g_cft ? 2 * g_cft : 1024) * sizeof *g_ft))) die("flush_tex allocation failed");
    uint64_t st = nvn_dirty_now(); if (DM_GAME_TEX_DIRTY_UPLOAD) nvn_dirty_protect(t->mem, t->L.size);   // see nvn_ft_written
    g_ft[g_nft++] = (flush_tex){t->mem, t->L.size, *t, st, nvn_dirty_span(t->mem, t->L.size)};
    pthread_mutex_unlock(&g_ft_mu);
}
static void ft_del(uint64_t serial) {
    if (!DM_GAME_TEX_FLUSH_UPLOAD || !serial) return;
    pthread_mutex_lock(&g_ft_mu);
    for (size_t i = 0; i < g_nft; i++) if (g_ft[i].t.serial == serial) { g_ft[i] = g_ft[--g_nft]; break; }
    pthread_mutex_unlock(&g_ft_mu);
}
// Profile tex_dirty_upload: Tears of the Kingdom fills some textures from the CPU after creating them and publishes them with no NVN flush at all (os::FlushDataCache runs
// natively; its 121-layer ASTC terrain material arrays, 42 MB each). They stayed GPU-only textures with content 0, which ASTC decodes as the error colour, and the cave came out magenta.
// ft_add write-protects a registered texture's pages, and on its first resolution (tex_mtl, submit thread) a write since then makes it CPU-written like a flushed one
int nvn_ft_written(const tex_t *t) {
    if (!DM_GAME_TEX_DIRTY_UPLOAD || !t->serial) return 0;
    int r = 0; pthread_mutex_lock(&g_ft_mu);
    for (size_t i = 0; i < g_nft; i++) if (g_ft[i].t.serial == t->serial) {
        if (nvn_dirty_since_span(g_ft[i].span, g_ft[i].mem, g_ft[i].size, g_ft[i].stamp)) { r = 1; g_ft[i] = g_ft[--g_nft]; }
        break; }
    pthread_mutex_unlock(&g_ft_mu);
    if (r) mtl_tex_cpu_written(t);
    return r;
}
int nvn_ft_tracked(uint64_t serial) {   // registered and not resolved yet: its storage holds whatever the CPU has written (nvn_tex_mirror_b2t / nvn_tex_mirror_t2t)
    if (!DM_GAME_TEX_FLUSH_UPLOAD || !serial) return 0;
    int r = 0; pthread_mutex_lock(&g_ft_mu);
    for (size_t i = 0; i < g_nft; i++) if (g_ft[i].t.serial == serial) { r = 1; break; }
    pthread_mutex_unlock(&g_ft_mu);
    return r;
}
// Later writes (tex_dirty_upload): a texture first resolved before the CPU filled it stays a GPU-only texture, and the first-use check above never runs for it again.
// Once per submission, when guest memory has changed since the last look, the registered textures whose pages were written since registration become CPU-written
// (tex_mtl_ in nvn_mtl.m then drops the GPU-only texture and uploads it). Tears of the Kingdom fills its 5120x5120 BC4 roughness atlas from the CPU after first binding it,
// as tiles stream in. A texture the GPU writes (render target, shader-written image) may share pages with data the CPU writes: it leaves the list without an upload, which would
// replace the GPU's content
// Each poll looks at no more than FT_POLL_BYTES of registered textures, going on where the last one stopped; any guest write starts another pass over the whole list.
// Checking every texture at every submission cost TOTK 0.4 ms of submit CPU per frame on the Mac; this way a texture is picked up a few submissions later at most
enum { FT_POLL_BYTES = 128 << 20 };
void nvn_ft_poll(void) {
    if (!DM_GAME_TEX_DIRTY_UPLOAD) return;
    static uint64_t gen; static size_t cur, left;
    static tex_t *hit; static size_t chit; size_t nhit = 0;
    uint64_t now = nvn_dirty_now(), scanned = 0;
    pthread_mutex_lock(&g_ft_mu);
    if (now != gen) { gen = now; left = g_nft; }   // guest memory changed: every entry gets one more look
    while (left && g_nft && scanned < FT_POLL_BYTES) {
        if (cur >= g_nft) cur = 0;
        scanned += g_ft[cur].size; left--;
        if (nvn_dirty_since_span(g_ft[cur].span, g_ft[cur].mem, g_ft[cur].size, g_ft[cur].stamp)) {
            if (nhit == chit && !(hit = realloc(hit, (chit = chit ? 2 * chit : 64) * sizeof *hit))) die("nvn_ft_poll allocation failed");
            hit[nhit++] = g_ft[cur].t; g_ft[cur] = g_ft[--g_nft];
        } else cur++;
    }
    pthread_mutex_unlock(&g_ft_mu);
    // outside g_ft_mu: the ownership check takes the replay's serial table lock.
    // gpuown (11-21, NPARK; nxnative #1558, OoT's terrain holes): a texture the GPU had written once was the GPU's for good (mtl_tex_gpu_owned), and every later CPU rewrite of
    // it was dropped with it off the list. It is the GPU's only when the GPU wrote it after the CPU's last write (mtl_tex_gpu_stamp against the pages' generations); then it is
    // registered again (protected, new stamp), so the CPU's next rewrite is seen. off by default since 11-21 (DM_NVN_GPU_OWN_AFTER_CPU=1 on); off = the old rule
    static int after = -1; if (after < 0) after = dm_env_bool("DM_NVN_GPU_OWN_AFTER_CPU", 0);
    static uint64_t nn[3];   // never GPU-written, GPU wrote before the CPU (uploaded), GPU wrote after the CPU (left to the GPU, watched again)
    for (size_t i = 0; i < nhit; i++) {
        const tex_t *t = &hit[i]; int k;
        if (!after) k = mtl_tex_gpu_owned(t->serial) ? 2 : 0;
        else { uint64_t st = mtl_tex_gpu_stamp(t->serial); k = !st ? 0 : nvn_dirty_since(t->mem, t->L.size, st - 1) ? 1 : 2; }
        if (k < 2) mtl_tex_cpu_written(t); else if (after) ft_add(t);
        if (k == 1) {
            const uint64_t st = mtl_tex_gpu_stamp(t->serial) - 1, pg = 4096, a0 = (uint64_t)(uintptr_t)t->mem, a1 = a0 + t->L.size;
            uint64_t np = 0, nd = 0, ndi = 0, nz = 0; int first = 0, last = 0;
            for (uint64_t p = a0 & ~(pg - 1); p < a1; p += pg) { np++; const int d = nvn_dirty_since((const void *)(uintptr_t)p, pg, st); nd += d; if (d) { if (p <= a0) first = 1; else if (p + pg >= a1) last = 1; else ndi++; } }
            for (uint64_t j = 0; j < t->L.size; j++) nz += t->mem[j] != 0;
            LOG("gpuowndiag: serial %llu %ux%u format %#x flags %#x storage %#llx..%#llx (%llu bytes, %llu non-zero): pages %llu, written by the CPU after the GPU's write %llu (interior %llu, first %d, last %d)",
                (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, t->d.flags, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)t->L.size, (unsigned long long)nz,
                (unsigned long long)np, (unsigned long long)nd, (unsigned long long)ndi, first, last);
            void vk_tex_watch_add(uint64_t serial, uint64_t lo, uint64_t hi); vk_tex_watch_add(t->serial, a0, a1);
        }
        uint64_t c = ++nn[k];
        if (c <= 8 || !(c & (c - 1)) || (t->d.width == 260 && t->d.height == 260 && c <= 64))
            LOG("texdiag gpuown: registered texture %ux%ux%u format %#x flags %#x rewritten by the CPU: %s (%llu so far; never GPU-written %llu, GPU before CPU %llu, GPU after CPU %llu)",
                t->d.width, t->d.height, t->d.depth, t->d.format, t->d.flags,
                k == 0 ? "uploaded (the GPU never wrote it)" : k == 1 ? "uploaded (the GPU wrote it before the CPU's last write; the old rule dropped this)" : after ? "left to the GPU (it wrote after the CPU), watched again" : "left to the GPU (old rule: the GPU wrote it once)",
                (unsigned long long)c, (unsigned long long)nn[0], (unsigned long long)nn[1], (unsigned long long)nn[2]);
    }
}
static void ft_flush(const uint8_t *a, uint64_t n) {
    if (!DM_GAME_TEX_FLUSH_UPLOAD || !a || !n) return;
    pthread_mutex_lock(&g_ft_mu);
    for (size_t i = 0; i < g_nft;)
        if (g_ft[i].mem < a + n && a < g_ft[i].mem + g_ft[i].size) { mtl_tex_cpu_written(&g_ft[i].t); g_ft[i] = g_ft[--g_nft]; } else i++;
    pthread_mutex_unlock(&g_ft_mu);
}
// Flushed ranges (every game): what the CPU published with nvnMemoryPoolFlushMappedRange, as disjoint [lo, hi) spans sorted by start (touching spans merge), dropped with their pool.
// Until the GPU first uses a texture it has not written it, so storage the game flushed before that first use is the texture's content: tex_init_fill (nvn_mtl.m) fills the new GPU
// texture from it once, as it does for a pool the CPU cannot access. Breath of the Wild copies its precomputed sky scattering tables (System/KSys/sky.skybin: a 256x32x16 RGBA16F 3D
// texture and two 2D ones) into CPU_CACHED pools of their own with memcpy and flushes them (main+0x1257d50); as GPU textures of zeros the sky had no scattered light and came out
// brownish grey instead of blue (GitHub issue #52). Textures the CPU keeps writing after their first use still need the profile's tex_flush_upload / tex_dirty_upload
typedef struct { const uint8_t *lo, *hi; } fl_span;
static fl_span *g_fl; static size_t g_nfl, g_cfl; static pthread_mutex_t g_fl_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t fl_find(const uint8_t *a, int touch) {   // the first span that ends after a (touch: or at a); g_fl_mu held
    size_t l = 0, h = g_nfl;
    while (l < h) { size_t m = (l + h) / 2; if (g_fl[m].hi < a || (!touch && g_fl[m].hi == a)) l = m + 1; else h = m; }
    return l;
}
static void fl_add(const uint8_t *a, uint64_t n) {
    if (!a || !n) return;
    const uint8_t *b = a + n;
    pthread_mutex_lock(&g_fl_mu);
    size_t i = fl_find(a, 1), j = i;
    if (i < g_nfl && g_fl[i].lo <= a && b <= g_fl[i].hi) { pthread_mutex_unlock(&g_fl_mu); return; }   // already covered (a buffer flushed every frame)
    while (j < g_nfl && g_fl[j].lo <= b) { if (g_fl[j].lo < a) a = g_fl[j].lo; if (g_fl[j].hi > b) b = g_fl[j].hi; j++; }   // spans i .. j-1 overlap or touch [a, b): merged into one
    if (i == j) {
        if (g_nfl == g_cfl && !(g_fl = realloc(g_fl, (g_cfl = g_cfl ? 2 * g_cfl : 256) * sizeof *g_fl))) die("flushed range allocation failed");
        memmove(g_fl + i + 1, g_fl + i, (g_nfl - i) * sizeof *g_fl); g_nfl++;
    } else if (j > i + 1) { memmove(g_fl + i + 1, g_fl + j, (g_nfl - j) * sizeof *g_fl); g_nfl -= j - i - 1; }
    g_fl[i] = (fl_span){a, b};
    pthread_mutex_unlock(&g_fl_mu);
}
static void fl_drop(const uint8_t *a, uint64_t n) {   // a pool goes: its part of every span (spans of neighbouring pools may have merged with it)
    const uint8_t *b = a + n;
    pthread_mutex_lock(&g_fl_mu);
    for (size_t i = fl_find(a, 0); i < g_nfl && g_fl[i].lo < b;) {
        fl_span s = g_fl[i];
        if (s.lo < a && s.hi > b) {   // the pool lies inside the span: split it
            if (g_nfl == g_cfl && !(g_fl = realloc(g_fl, (g_cfl = 2 * g_cfl) * sizeof *g_fl))) die("flushed range allocation failed");
            memmove(g_fl + i + 2, g_fl + i + 1, (g_nfl - i - 1) * sizeof *g_fl); g_nfl++;
            g_fl[i].hi = a; g_fl[i + 1] = (fl_span){b, s.hi}; break;
        }
        if (s.lo < a) { g_fl[i].hi = a; i++; }
        else if (s.hi > b) { g_fl[i].lo = b; break; }
        else { memmove(g_fl + i, g_fl + i + 1, (g_nfl - i - 1) * sizeof *g_fl); g_nfl--; }
    }
    pthread_mutex_unlock(&g_fl_mu);
}
int nvn_flushed(const void *p, uint64_t n) {   // whether the CPU flushed any of [p, p + n)
    const uint8_t *a = p;
    pthread_mutex_lock(&g_fl_mu);
    size_t i = fl_find(a, 0); int r = i < g_nfl && g_fl[i].lo < a + n;
    pthread_mutex_unlock(&g_fl_mu);
    return r;
}
NVN(nvnTextureInitialize, NVNboolean, NVNtexture *t, const NVNtextureBuilder *b) {
    const tex_builder_t *s = (const tex_builder_t *)b; tex_t *o = TX(t);
    // Re-initializing a texture object that is still live (without a Finalize first): release the host texture of the old serial first. SMBW re-initializes its transient render targets on the same object every frame and never Finalizes them;
    //   previously every init created a new private MTLTexture and the old one stayed in the serial table forever, so GPU memory grew about 13 MB per frame (killed by the memory watchdog at 24 GB)
    if (o->magic == MAGIC('T', 'E', 'X', 0) && o->serial) { static uint64_t n; if (!n++) LOG("[nvn] TextureInitialize on a texture object that is still live (no Finalize): releasing the old host texture (first case ser=%llu)", (unsigned long long)o->serial); mtl_tex_release(o); }
    memset(o, 0, sizeof *o);
    o->magic = MAGIC('T', 'E', 'X', 0); o->d = s->d; o->pool = s->pool; o->off = s->off;
    o->has_layout = s->has_layout; memcpy(o->layout, s->layout, 8); o->set_swz = s->set_swz; o->stencil = s->stencil; o->swz = s->swz;
    nvn_tex_layout(&o->d, &o->L);
    o->mem = s->pool && s->pool->mem ? s->pool->mem + s->off : NULL;
    o->serial = nvn_new_serial(); mtl_tex_init(o);
#if defined(DM_SNAPRYU)
    if (o->pool && o->mem && o->pool->size >= 0x40000000ull && !(o->pool->flags & 0x200) && o->L.size >= 0x20000ull) {
        vk_pool_note_large_tex(o->mem, o->L.size);
    }
#endif
    {   // DM_NVN_TEXINFO=WxH also logs every texture of that size as it is initialized (render targets included): which ones share storage, and how their descriptions differ
        static int ti = -1; static uint32_t tw, th;
        if (ti < 0) { const char *e = getenv("DM_NVN_TEXINFO"); ti = e && sscanf(e, "%ux%u", &tw, &th) == 2; }
        if (ti && o->d.width == tw && o->d.height == th) { static uint64_t n; if (n++ < 200) LOG("[nvn] TEXINFO init ser=%llu mem=%p pool=%p(mem %p size %#llx flags %#x) off=%#llx target=%d format=%#x flags=%#x samples=%d %ux%ux%u levels=%u stride=%u size=%#llx",
            (unsigned long long)o->serial, (void *)o->mem, (void *)o->pool, o->pool ? (void *)o->pool->mem : NULL, o->pool ? (unsigned long long)o->pool->size : 0ull, o->pool ? o->pool->flags : 0,
            (unsigned long long)o->off, o->d.target, o->d.format, o->d.flags, o->d.samples, o->d.width, o->d.height, o->d.depth, o->d.levels, o->d.stride, (unsigned long long)o->L.size); }
    }
    // See SetPackagedTextureData. Linear textures are not re-uploaded as packaged: they are created on the pool buffer (tex_linear), whatever the pool's CPU access, and read what was copied in
    if (s->pkg_data && o->mem) {
        memcpy(o->mem, s->pkg_data, o->L.size);
        if (!(o->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) mtl_tex_cpu_written(o);
    }
    OLOG("Texture %p %ux%ux%u lv%u fmt=%#x tgt=%d flags=%#x size=%#llx", (void *)t, o->d.width, o->d.height, o->d.depth,
         o->d.levels, o->d.format, o->d.target, o->d.flags, o->L.size);
    ft_add(o);
    return 1;
}
NVN(nvnTextureFinalize, void, NVNtexture *t) { if (!s46_fin_queue(TX(t))) { s46_drain(3); ft_del(TX(t)->serial); mtl_tex_release(TX(t)); } TX(t)->magic = 0; }   // s46pc
NVN(nvnTextureGetFlags, NVNtextureFlags, const NVNtexture *t) { return (NVNtextureFlags)CTX(t)->d.flags; }
NVN(nvnTextureGetWidth, int, const NVNtexture *t) { return (int)CTX(t)->d.width; }
NVN(nvnTextureGetHeight, int, const NVNtexture *t) { return (int)CTX(t)->d.height; }
NVN(nvnTextureGetDepth, int, const NVNtexture *t) { return (int)CTX(t)->d.depth; }
NVN(nvnTextureGetStorageSize, int, const NVNtexture *t) { return (int)CTX(t)->L.size; }
NVN(nvnTextureGetStride, ptrdiff_t, const NVNtexture *t) { return (ptrdiff_t)CTX(t)->d.stride; }   // the row stride of a linear texture as built (0 for block-linear ones)
// The queries below are used by Engage (Unity) at startup: it calls MemoryPoolMap on "the pool the texture / buffer lives in", and with a stub returning 0 it dereferenced a null pool and crashed
NVN(nvnTextureGetLevels, int, const NVNtexture *t) { return (int)CTX(t)->d.levels; }
NVN(nvnTextureGetSparseTileLayout, void, const NVNtexture *t, NVNtextureSparseTileLayout *o) { sparse_layout(&CTX(t)->d, o); }
NVN(nvnTextureGetSamples, int, const NVNtexture *t) { return CTX(t)->d.samples; }
NVN(nvnTextureGetMemoryPool, NVNmemoryPool *, const NVNtexture *t) { return (NVNmemoryPool *)CTX(t)->pool; }
NVN(nvnTextureGetMemoryOffset, ptrdiff_t, const NVNtexture *t) { return (ptrdiff_t)CTX(t)->off; }
// The GPU address of the texture's storage (DRAGON QUEST XI S, Unreal Engine 4.18, asks for it at start): pool address + offset, the same address space as nvnMemoryPoolGetBufferAddress
NVN(nvnTextureGetTextureAddress, NVNtextureAddress, const NVNtexture *t) {
    const tex_t *o = CTX(t);
#if defined(DM_SNAPRYU)
    if (o && o->pool && o->pool->mem) nvn_note_pool_addr_range(o->pool, o->off, o->L.size);
#endif
    return o->pool ? (NVNtextureAddress)(o->pool->mem + o->off) : 0;
}
// The size of a texture's ZCull save area (SaveZCullData / RestoreZCullData). The host does no ZCull and never touches the area, but games allocate it from their own pools, and NVN
// does not report 0. Cuphead (Unity 2017.4) allocates one per depth target (main+0x1948060) from its pool allocator, which gives a zero-size request the offset of a live block; its
// map of allocations then loses that block (the zero-size one's size overwrites it, and freeing the zero-size one deletes it), and the block's own free later pushes a garbage-sized
// range onto the free list (main+0x1945b10). Buffers allocated after that overlap live ones: copies read staging bytes other copies had overwritten, and sprites broke into slivers,
// went missing, or flickered every fourth frame (the upload ring's period). The hardware's formula is not known; this one grows with the texture: 8 bytes per 32x32 tile and layer,
// at least 256
static size_t zcull_size(const nvn_texdesc *d) {
    uint64_t tiles = (uint64_t)((d->width + 31) / 32) * ((d->height + 31) / 32) * (d->depth ? d->depth : 1);
    return tiles ? (size_t)((tiles * 8 + 0xff) & ~0xffull) : 0x100;
}
NVN(nvnTextureGetZCullStorageSize, size_t, const NVNtexture *t) { return zcull_size(&CTX(t)->d); }
static unsigned tex_swz(const tex_t *t) { return t->set_swz ? t->swz : 2u | 3u << 3 | 4u << 6 | 5u << 9; }   // the channel mapping: identity R G B A when TextureBuilderSetSwizzle was not called
// The mapping counts: BotW and Odyssey rebuild layout captures on the same storage with a new mapping, and replace the registered descriptor only if the two compare different (BotW main+0xec33f0)
NVN(nvnTextureCompare, NVNboolean, const NVNtexture *a, const NVNtexture *b) {
    const tex_t *x = CTX(a), *y = CTX(b);
    return !memcmp(&x->d, &y->d, sizeof x->d) && x->mem == y->mem && tex_swz(x) == tex_swz(y);
}
// No prototype in the header; call sites such as main 0x174899c compare the return value with 1 and set some status bit 0x100 if not equal. Meaning unverified; return 1 for now
NVN_NOPROTO(nvnTextureGetRawStorageClass, int, const NVNtexture *t) { (void)t; return 1; }
// The class a texture from this builder would report, so the two agree: EA SPORTS FC 27's Frostbite renderer asks the builder (the class names the page kind a virtual pool maps,
// NVNmappingRequest.storageClass, which the host's virtual pools do not distinguish)
NVN_NOPROTO(nvnTextureBuilderGetRawStorageClass, int, const NVNtextureBuilder *b) { (void)b; return 1; }
#define VW(v) ((view_t *)(v))
NVN(nvnTextureViewSetDefaults, void, NVNtextureView *v) { memset(v, 0, sizeof(view_t)); }
NVN(nvnTextureViewSetLevels, void, NVNtextureView *v, int base, int n) { VW(v)->set_levels = 1; VW(v)->base_level = base; VW(v)->nlevels = n; }
NVN(nvnTextureViewSetLayers, void, NVNtextureView *v, int min, int n) { VW(v)->set_layers = 1; VW(v)->min_layer = min; VW(v)->nlayers = n; }
NVN(nvnTextureViewSetFormat, void, NVNtextureView *v, NVNformat f) { VW(v)->set_format = 1; VW(v)->format = f; }
NVN(nvnTextureViewSetTarget, void, NVNtextureView *v, NVNtextureTarget t) { VW(v)->set_target = 1; VW(v)->target = t; }
NVN(nvnTextureViewGetLayers, NVNboolean, const NVNtextureView *v, int *min, int *n) {
    const view_t *o = (const view_t *)v; *min = o->min_layer; *n = o->nlayers; return o->set_layers;
}
NVN(nvnTextureGetViewOffset, ptrdiff_t, const NVNtexture *t, const NVNtextureView *v) {
    const tex_t *o = CTX(t); const view_t *w = (const view_t *)v;
    if (!w) return 0;
    uint64_t off = w->set_levels ? nvn_tex_level_offset(&o->d, (unsigned)w->base_level) : 0;
    if (w->set_layers) off += (uint64_t)w->min_layer * o->L.layer_size;
    return (ptrdiff_t)off;
}
// texdiag (11-21, NPARK: OoT terrain shows the sky like water in Kokiri; NX2navi docs/maxwell.md 2.2: OoT copies BC4 material textures read back with
// ReadTexels into a 5120x5120 roughness atlas on the CPU; a roughness of 0 is a mirror). Log only: ReadTexels / WriteTexels calls (first 48, then every 256th):
// the texture's size, format, levels, layers, the region, and for reads how much of what came back is zero
static void texdiag(const char *what, const tex_t *o, const view_t *v, const NVNcopyRegion *r, const uint8_t *data, size_t bytes) {
    static _Atomic uint64_t n; const uint64_t k = atomic_fetch_add(&n, 1) + 1; if (k > 48 && k % 256) return;
    size_t nz = 0, m = bytes > (1u << 20) ? (1u << 20) : bytes; for (size_t i = 0; data && i < m; i++) nz += data[i] != 0;
    LOG("[nvn] texdiag %s #%llu: texture %ux%u x%u levels %u format %#x target %d (view level %d layer %d), region %d,%d,%d %dx%dx%d, %zu bytes, %zu of the first %zu non-zero",
        what, (unsigned long long)k, o->d.width, o->d.height, o->d.depth, o->d.levels, (unsigned)o->d.format, (int)o->d.target, v && v->set_levels ? (int)v->base_level : -1,
        v && v->set_layers ? (int)v->min_layer : -1, r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth, bytes, nz, m);
}
// CPU texture read (NVN ReadTexels): for packaged textures the pool memory is the ground truth (de-layout and read directly); GPU-written textures are read back from the MTLTexture (nvn_mtl.m)
static void read_texels(const tex_t *o, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, ptrdiff_t row, ptrdiff_t img) {
    int bw, bh, bpb = nvn_fmt_bpb(o->d.format, &bw, &bh);
    uint32_t wb = (uint32_t)((r->width + bw - 1) / bw) * bpb, hb = (uint32_t)(r->height + bh - 1) / bh;
    if (!row) row = wb;
    if (!img) img = row * hb;
    unsigned level = v && v->set_levels ? (unsigned)v->base_level : 0, layer0 = v && v->set_layers ? (unsigned)v->min_layer : 0;
    mtl_read_texels(o, level, layer0, r, dst, (size_t)row, (size_t)img);
    texdiag("ReadTexels", o, v, r, dst, (size_t)img * (size_t)(r->depth > 0 ? r->depth : 1));   // texdiag (log only)
}
NVN(nvnTextureReadTexels, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, void *dst) {
    read_texels(CTX(t), (const view_t *)v, r, dst, 0, 0);
}
NVN(nvnTextureReadTexelsStrided, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, void *dst, ptrdiff_t row, ptrdiff_t img) {
    read_texels(CTX(t), (const view_t *)v, r, dst, row, img);
}
NVN(nvnTextureInvalidateTexels, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r) { (void)t; (void)v; (void)r; }

// ---------- Samplers ----------
#define SB(b) (&((samp_builder_t *)(b))->p)
NVN(nvnSamplerBuilderSetDefaults, void, NVNsamplerBuilder *b) {
    NVNdevice *dev = ((samp_builder_t *)b)->dev; memset(b, 0, sizeof(samp_builder_t)); ((samp_builder_t *)b)->dev = dev;
    samp_par *o = SB(b);
    o->minf = NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR; o->magf = NVN_MAG_FILTER_LINEAR;   // GL defaults
    o->ws = o->wt = o->wr = NVN_WRAP_MODE_REPEAT; o->cmp_func = NVN_COMPARE_FUNC_LESS;
    o->lod_min = -1000.f; o->lod_max = 1000.f; o->aniso = 1.f;
}
NVN(nvnSamplerBuilderSetDevice, void, NVNsamplerBuilder *b, NVNdevice *d) { ((samp_builder_t *)b)->dev = d; }
NVN(nvnSamplerBuilderSetMinMagFilter, void, NVNsamplerBuilder *b, NVNminFilter mi, NVNmagFilter ma) { SB(b)->minf = mi; SB(b)->magf = ma; }
NVN(nvnSamplerBuilderSetWrapMode, void, NVNsamplerBuilder *b, NVNwrapMode s, NVNwrapMode t, NVNwrapMode r) { SB(b)->ws = s; SB(b)->wt = t; SB(b)->wr = r; }
NVN(nvnSamplerBuilderSetLodClamp, void, NVNsamplerBuilder *b, float lo, float hi) { SB(b)->lod_min = lo; SB(b)->lod_max = hi; }
NVN(nvnSamplerBuilderSetLodBias, void, NVNsamplerBuilder *b, float v) { SB(b)->lod_bias = v; }
NVN(nvnSamplerBuilderSetCompare, void, NVNsamplerBuilder *b, NVNcompareMode m, NVNcompareFunc f) { SB(b)->cmp_mode = m; SB(b)->cmp_func = f; }
NVN(nvnSamplerBuilderSetBorderColor, void, NVNsamplerBuilder *b, const float *c) { memcpy(SB(b)->border, c, 16); }
// Metal's fixed border colours are selected numerically, also for integer textures. Bit-casting integer 1 to float would select transparent black instead of opaque black/white.
NVN(nvnSamplerBuilderSetBorderColori, void, NVNsamplerBuilder *b, const int *c) { for (int i = 0; i < 4; i++) SB(b)->border[i] = (float)c[i]; }
NVN(nvnSamplerBuilderSetBorderColorui, void, NVNsamplerBuilder *b, const uint32_t *c) { for (int i = 0; i < 4; i++) SB(b)->border[i] = (float)c[i]; }
NVN(nvnSamplerBuilderSetMaxAnisotropy, void, NVNsamplerBuilder *b, float v) { SB(b)->aniso = v; }
NVN(nvnSamplerBuilderSetLodSnap, void, NVNsamplerBuilder *b, float v) { (void)b; (void)v; }   // No Metal equivalent, ignored
NVN(nvnSamplerBuilderGetMinMagFilter, void, const NVNsamplerBuilder *b, NVNminFilter *mi, NVNmagFilter *ma) {
    const samp_par *o = &((const samp_builder_t *)b)->p; *mi = (NVNminFilter)o->minf; *ma = (NVNmagFilter)o->magf;
}
NVN(nvnSamplerBuilderGetWrapMode, void, const NVNsamplerBuilder *b, NVNwrapMode *s, NVNwrapMode *t, NVNwrapMode *r) {
    const samp_par *o = &((const samp_builder_t *)b)->p; *s = (NVNwrapMode)o->ws; *t = (NVNwrapMode)o->wt; *r = (NVNwrapMode)o->wr;
}
NVN(nvnSamplerBuilderGetLodClamp, void, const NVNsamplerBuilder *b, float *lo, float *hi) {   // Bayonetta 3 reads it back while building its samplers
    const samp_par *o = &((const samp_builder_t *)b)->p; *lo = o->lod_min; *hi = o->lod_max;
}
NVN(nvnSamplerInitialize, NVNboolean, NVNsampler *s, const NVNsamplerBuilder *b) {
    samp_t *o = (samp_t *)s; o->magic = MAGIC('S', 'M', 'P', 0); o->p = ((const samp_builder_t *)b)->p; return 1;
}
NVN(nvnSamplerFinalize, void, NVNsampler *s) { ((samp_t *)s)->magic = 0; }

// ---------- Programs ----------
NVN(nvnProgramInitialize, NVNboolean, NVNprogram *p, NVNdevice *d) {
    (void)d; memset(p, 0, sizeof(prog_t)); ((prog_t *)p)->magic = MAGIC('P', 'R', 'O', 'G'); return 1;
}
static void pk_drop(const void *p);
NVN(nvnProgramFinalize, void, NVNprogram *p) {
    s46_drain(1); pthread_mutex_lock(&g_sub_mu); mtl_prog_forget((const prog_t *)p); pthread_mutex_unlock(&g_sub_mu);
    mtl_prog_release((prog_t *)p); ((prog_t *)p)->magic = 0; pk_drop(p);
}
// a program's per-stage keys (side table: guest NVNprogram address → host object; bit i of ok = stage i computed)
typedef struct { uint8_t key[6][8]; uint8_t ok; } prog_keys_t;
static pthread_mutex_t g_pk_mu = PTHREAD_MUTEX_INITIALIZER; static CFMutableDictionaryRef g_pk;   // a dedicated table (keys not shared with other side tables)
static prog_keys_t *pk_get(const void *p, int make) {
    pthread_mutex_lock(&g_pk_mu);
    if (!g_pk) g_pk = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
    prog_keys_t *k = (prog_keys_t *)CFDictionaryGetValue(g_pk, p);
    if (!k && make) { k = calloc(1, sizeof *k); CFDictionarySetValue(g_pk, p, k); }
    pthread_mutex_unlock(&g_pk_mu);
    return k;
}
static void pk_drop(const void *p) {
    pthread_mutex_lock(&g_pk_mu);
    prog_keys_t *k = g_pk ? (prog_keys_t *)CFDictionaryGetValue(g_pk, p) : NULL;
    if (k) { CFDictionaryRemoveValue(g_pk, p); free(k); }
    pthread_mutex_unlock(&g_pk_mu);
}
// mapped = 1: computed only when the code area is in a registered memory pool (at SetShaders: Mario sets some programs with an unmapped address first and fills it in before the first draw)
// The control section's bytes in the key and the code area's length. NVN: +0x704 is the code area's length; +0x20 holds the section's own length: sections of at least
// 0x880 bytes (all of Mario's, Engage's, Dread's and 13 Sentinels') use the first 0x880; SDK 10's 3D World has 0x850-byte ones followed by other data, so only their own
// length is used (shader_split.py ctl_len). NVN2 (Switch 2, version 0xc9 at +4): the code area's length at +0x44; the key takes the first 0x48 bytes (through the shader's
// own hash at +0x20 and the code lengths), +0x30 hashed as zero: Donkey Kong Bananza's BNSH files hold the section's length there (0xd8, 0xd0 in effects), agl's BAHS 0, also in memory
#define NVN2_KEY_CTL 0x48
static int nvn2_ctl(const uint8_t *c) { uint32_t magic, ver; memcpy(&magic, c, 4); memcpy(&ver, c + 4, 4); return magic == 0x98761234u && ver == 0xc9; }
void nvn_ctl_lens(const void *control, uint32_t *nctl, uint32_t *ncode) {
    const uint8_t *c = control; uint32_t own;
    if (nvn2_ctl(c)) { memcpy(ncode, c + 0x44, 4); *nctl = NVN2_KEY_CTL; return; }
    memcpy(ncode, c + 0x704, 4);
    memcpy(&own, c + 0x20, 4);
    *nctl = own >= 0x760 && own < 0x880 ? own : 0x880;
}
static int keys_hash(const NVNshaderData *sd, int mapped, uint8_t out[8]) {
    uint32_t ncode = 0, nctl; void *mb; uint64_t mo;
    if (!sd->control) return 0;
    nvn_ctl_lens(sd->control, &nctl, &ncode);
    int code = sd->data && ncode && ncode < (1u << 24);
    if (mapped && !(code && mtl_addr(sd->data, ncode, &mb, &mo))) return 0;
    uint8_t md[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_CTX hc; CC_SHA256_Init(&hc);
    // Profile key shader_key_skip: bytes of the control section hashed as zeros (shader_split.py key_ctl). Batman: Arkham Knight's engine shares one control section among shaders whose
    // sections differ only in GLSLC's compile information (+0x778..+0x791, +0x7d0..+0x7e7): it hands a program the section of an earlier shader with the same rest, so the bytes there name another shader
    if (nvn2_ctl(sd->control)) {
        uint8_t ctl[NVN2_KEY_CTL]; memcpy(ctl, sd->control, NVN2_KEY_CTL); memset(ctl + 0x30, 0, 4);
        CC_SHA256_Update(&hc, ctl, NVN2_KEY_CTL);
    } else if (DM_GAME_SHADER_KEY_SKIP_LEN && DM_GAME_SHADER_KEY_SKIP_OFF + DM_GAME_SHADER_KEY_SKIP_LEN <= nctl) {
        uint8_t ctl[0x880]; memcpy(ctl, sd->control, nctl); memset(ctl + DM_GAME_SHADER_KEY_SKIP_OFF, 0, DM_GAME_SHADER_KEY_SKIP_LEN);
        CC_SHA256_Update(&hc, ctl, nctl);
    } else CC_SHA256_Update(&hc, sd->control, nctl);
    if (code) CC_SHA256_Update(&hc, (const void *)(uintptr_t)sd->data, ncode);
    CC_SHA256_Final(md, &hc); memcpy(out, md, 8);
    return 1;
}
int prog_key(const prog_t *p, unsigned st, uint8_t key[8]) {
    if (st >= p->nstage) return 0;
    prog_keys_t *k = pk_get(p, 1);
    if (!(k->ok >> st & 1)) { keys_hash(&p->sd[st], 0, k->key[st]); k->ok |= (uint8_t)(1u << st); }
    memcpy(key, k->key[st], 8);
    return 1;
}
NVN(nvnProgramSetShaders, NVNboolean, NVNprogram *p, int n, const NVNshaderData *sd) {
    s46_drain(1);   // s46: queued lists bound this program with its old shaders
    prog_t *o = (prog_t *)p;
    if (n < 0 || n > 6) { LOG("[RED] ProgramSetShaders stage count %d", n); return 0; }
    mtl_prog_release(o); o->nstage = n; memcpy(o->sd, sd, n * sizeof *sd); o->serial = nvn_new_serial();
    // The keys are computed here (see prog_key in nvn_obj.h): the control section is only guaranteed valid during this call; the code area lives in a memory pool and stays valid while the program is in use
    static int dump = -1; if (dump < 0) dump = dm_env_bool("DM_NVN_SHDUMP", 0);
    static const char *trace; static int trace_init;
    if (!trace_init) { trace = getenv("DM_NVN_PROGTRACE"); trace_init = 1; }
    prog_keys_t *k = pk_get(p, 1);
    k->ok = 0;
    for (int i = 0; i < n; i++) {
        if (keys_hash(&sd[i], 1, k->key[i])) k->ok |= (uint8_t)(1u << i);
        // Diagnostic: trace the loader of selected shader keys (comma-separated hex).
        if (trace && (k->ok & (1u << i))) {
            char key[17]; for (int j = 0; j < 8; j++) snprintf(key + j * 2, 3, "%02x", k->key[i][j]);
            if (strstr(trace, key)) {
                LOG("[nvn] ProgramSetShaders key=%s control=%p code=%#llx", key, sd[i].control, (unsigned long long)sd[i].data);
                dm_backtrace((uint64_t)__builtin_frame_address(0));
            }
        }
        // DM_NVN_SHDUMP (debugging): keep a copy of the control section so the replay layer can save shaders missing from the map (never freed)
        if (dump && sd[i].control) { void *c = malloc(0x880); memcpy(c, sd[i].control, 0x880); o->sd[i].control = c; }
    }
    OLOG("ProgramSetShaders %p n=%d data0=%#llx", (void *)p, n, n ? (unsigned long long)sd[0].data : 0ull);
    mtl_prog_prefetch(o);   // its libraries load in the background now, not at its first draw
    return 1;
}

// ---------- Sync / events ----------
NVN(nvnSyncInitialize, NVNboolean, NVNsync *s, NVNdevice *d) {
    (void)d;
    sync_t *o = (sync_t *)s;
    o->magic = MAGIC('S', 'Y', 'N', 'C');
    atomic_store_explicit(&o->fence, 0, memory_order_relaxed);
    atomic_store_explicit(&o->fenced, 0, memory_order_release);
    return 1;
}
NVN(nvnSyncFinalize, void, NVNsync *s) { ((sync_t *)s)->magic = 0; }
NVN(nvnSyncSetDebugLabel, void, NVNsync *s, const char *l) { (void)s; (void)l; }
// r130 (Donkey Kong Bananza 11-10: about 13 ms of every heavy frame blocked in SyncWait). Two things, both read once a frame at present (r130_tick), so DM_CTL "env" lines take them live:
// DM_NVN_SYNCLOG=N logs the order of the next N frames' sync calls (which sync is waited for, for how long), then sets itself back to 0;
// DM_NVN_ACQ_SYNC=hw (default off) gives the sync of WindowAcquireTexture the device's rule when the window has 3 or 4 textures: the texture only has to leave the screen, which the
// present ntex-1 frames back does once it has completed, so the game may record one frame ahead of the GPU per extra texture. Off, and with 2 textures: everything submitted so far, as before
uint64_t dm_nvn_frame_count(void);
static _Atomic int g_slog_left, g_slog_lines, g_acq_hw;
static _Atomic uint64_t g_pf_fence[4], g_slog_t0, g_sync_acq_ns; static _Atomic uintptr_t g_pf_win;
static void slog(const char *ev, const void *p, long long a, uint64_t fence, double ms) {
    if (atomic_load_explicit(&g_slog_left, memory_order_relaxed) <= 0 || atomic_fetch_add(&g_slog_lines, 1) >= 96) return;   // (at most 96 lines a frame: a game polling a sync)
    LOG("[nvn] r130 sync: frame %llu +%.2f ms thread %llx %s %p arg %lld fence %llu (submitted %llu) %.2f ms", (unsigned long long)dm_nvn_frame_count(), (now_ns() - atomic_load(&g_slog_t0)) / 1e6,
        (unsigned long long)(uintptr_t)pthread_self(), ev, p, a, (unsigned long long)fence, (unsigned long long)mtl_last_fence(), ms);
}
void nvn_trace_gpu_completion(uint64_t fence, int reports_done) {
    slog(reports_done ? "guest reports written" : "GPU timeline reached", NULL, 0, fence, 0);
}
static void r130_tick(const win_t *o, int idx) {
    if (atomic_load(&g_pf_win) != (uintptr_t)o) { for (int i = 0; i < 4; i++) atomic_store(&g_pf_fence[i], 0); atomic_store(&g_pf_win, (uintptr_t)o); }
    if (idx >= 0 && idx < 4) atomic_store(&g_pf_fence[idx], nvn_fence_now());   // what this present needs completed
    slog("QueuePresentTexture", o, idx, mtl_last_fence(), 0);
    static long r130_gen = -1;
    int left = atomic_load(&g_slog_left);
    if (left > 0) { if (left == 1) LOG("[nvn] r130 sync: end"); atomic_store(&g_slog_left, left - 1); }
    long gen = dm_env_gen;
    if (gen != r130_gen) {
        r130_gen = gen;
        const char *e = getenv("DM_NVN_ACQ_SYNC"); int hw = e && !strcmp(e, "hw");
        if (hw != atomic_load(&g_acq_hw)) { atomic_store(&g_acq_hw, hw); LOG("[nvn] r130: acquire sync rule: %s (DM_NVN_ACQ_SYNC=hw, live; the window has %d textures)", hw ? "the device's, the present ntex-1 frames back completed" : "everything submitted so far", (int)o->ntex); }
        if (left <= 0) {
            const char *s = getenv("DM_NVN_SYNCLOG"); int n = s ? atoi(s) : 0;
            const char *start = n > 0 ? getenv("DM_NVN_SYNCLOG_START") : NULL;
            if (n > 0) {
                if (start && o->presents < strtoull(start, NULL, 0)) r130_gen = -1;   // check again until present reaches DM_NVN_SYNCLOG_START
                else { setenv("DM_NVN_SYNCLOG", "0", 1); r130_gen = dm_env_gen; atomic_store(&g_slog_left, n > 600 ? 600 : n); LOG("[nvn] r130 sync: the next %d frames from present %llu (times since the previous present)", n > 600 ? 600 : n, (unsigned long long)o->presents); }
            }
        }
    }
    atomic_store(&g_slog_lines, 0); atomic_store(&g_slog_t0, now_ns());
}
#define ACQ_ID_TAG (1ull << 62)
static void acq_ensure_present_returned(uint64_t id);
static void s46_queue_wait_acq(uint64_t id);
// Fence = "all commands previously submitted to the queue have completed": record the fence value of the most recent submit
NVN(nvnQueueFenceSync, void, NVNqueue *q, NVNsync *s, NVNsyncCondition c, int f) {
    (void)q;
    sync_t *so = (sync_t *)s;
    const uint64_t fv = nvn_fence_now();
    atomic_store_explicit(&so->fenced, 0u, memory_order_release);
    atomic_store_explicit(&so->fence, fv, memory_order_relaxed);
    atomic_store_explicit(&so->fenced, 1u, memory_order_release);
    slog(c == NVN_SYNC_CONDITION_GRAPHICS_WORLD_SPACE_COMPLETE ? "QueueFenceSync world-space" : "QueueFenceSync all", s, f, fv, 0);
}
// A sync object that was never fenced waits until timeout, as on a real device; a fenced one is released only after the GPU has actually completed up to that fence value
// For a deferred acquire sync (fenced 4 / ACQ_ID_TAG), record its acquire ID on the queue so the next QueueSubmitCommands ensures the window texture's previous present has returned before GPU replay writes to it
NVN(nvnQueueWaitSync, NVNboolean, NVNqueue *q, const NVNsync *s) {
    static int once;
    const sync_t *so = (const sync_t *)s;
    const uint32_t fn = atomic_load_explicit(&so->fenced, memory_order_acquire);
    if (!fn) {
        if (!once++) LOG("[nvn] QueueWaitSync: the sync object has no fence yet, the host does not wait");
        return 1;
    }
    const uint64_t fv = atomic_load_explicit(&so->fence, memory_order_relaxed);
    if (fn == 4u && (fv & ACQ_ID_TAG)) {
        const uint64_t prev = atomic_exchange_explicit(&((queue_t *)q)->wait_acq, fv, memory_order_acq_rel);
        if (prev && prev != fv) s46_queue_wait_acq(prev);
    }
    return 1;
}
// ZCull data: the host does no ZCull, so there is nothing to save / restore
NVN(nvnCommandBufferRestoreZCullData, void, NVNcommandBuffer *c, NVNbufferAddress a, size_t n) { (void)c; (void)a; (void)n; }
NVN(nvnCommandBufferSaveZCullData, void, NVNcommandBuffer *c, NVNbufferAddress a, size_t n) { (void)c; (void)a; (void)n; }
// The stencil test ZCull's stencil cull assumes (a stencil function, then its reference and mask): only a hint for culling ahead of the real stencil test, which the draws'
// depth-stencil state still does. The host does no ZCull, so there is nothing to set (Donkey Kong Bananza: EQUAL, 0xff)
NVN_NOPROTO(nvnCommandBufferSetStencilCullCriteria, void, NVNcommandBuffer *c, int func, int ref) { (void)c; (void)func; (void)ref; }
// s49 (lane A, 2026-11-13): MEASUREMENT ONLY, SNAPRYU_S49=0 off. Wall time the guest spends inside the NVN calls that can block it: nvnSyncWait (a GPU fence /
// the host replay's completion, s46 tickets), nvnQueueFinish (every ticket so far), nvnQueueSubmitCommands (the replay itself, synchronous on the guest thread
// unless DM_VK_ASYNC), nvnWindowAcquireTexture (the vsync / display-link pacing wait and the present queue's return of the texture), nvnQueuePresentTexture
// (enqueue only). Per function: calls, total, max, one line per 2 s ("s49: nvn ...") from whichever of these calls first sees the 2 s boundary.
enum { S49N_SYNCWAIT, S49N_FINISH, S49N_SUBMIT, S49N_ACQUIRE, S49N_PRESENT, S49N_N };
static const char *const s49n_name[S49N_N] = {"nvnSyncWait", "nvnQueueFinish", "nvnQueueSubmitCommands", "nvnWindowAcquireTexture", "nvnQueuePresentTexture"};
static _Atomic uint64_t s49n_n[S49N_N], s49n_ns[S49N_N], s49n_max[S49N_N], s49n_next, s49n_last;
static int s49n_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("SNAPRYU_S49"); on = e && e[0] == '1'; } return on; }   // s54: default off (SNAPRYU_S49=1 on)
// s50 (lane A, TEST SWITCH): DM_VK_S50_NOPACE=1 runs the guest frame loop unpaced. nvnWindowAcquireTexture skips the vsync / display-link pacing
// (link_wait, sleep_until the texture's avail time) but keeps the correctness waits (the snapshot ring, mtl_present_wait for the texture's previous
// present); SnapRYU's compositor (core/nvn/nvn_output.cpp) then keeps only the newest pending present so presents never back the guest up at 60 Hz.
// Default 0: unchanged.
static int s50_nopace(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_S50_NOPACE"); on = e && atoi(e) > 0; if (on) LOG("s50: nopace on, present mode: SnapRYU compositor keeps only the newest pending present (older ones dropped, given back at once); Eden's swapchain asks MAILBOX, else IMMEDIATE (see its s50 line)"); }
    return on;
}
// s52 (lane A): DM_VK_S52_KSLEEP (default on; 0 off, re-read every second so the DM_CTL file's "env DM_VK_S52_KSLEEP=0" flips it live): the acquire's
// pacing wait to the deadline T is first a guest-kernel sleep of T - now - 1.5 ms (SnapRYU's nvnh_set_ksleep, only allowed inside an S-gate call: the core
// is released to the game's other threads), then the original host wait for the rest. Per guest core: time inside the blocking NVN calls (s49's five) and
// the part of it a thread waited for that core (the core's scheduler wanted another thread, sampled at entry and exit)
static int (*_Atomic s52_ksleep_fn)(uint64_t);
static int (*_Atomic s52_core_fn)(int *);
#if defined(DM_SNAPRYU)
void nvnh_set_ksleep(int (*fn)(uint64_t)) { atomic_store(&s52_ksleep_fn, fn); }
void nvnh_set_core_state(int (*fn)(int *)) { atomic_store(&s52_core_fn, fn); }
#endif
static int s52_on(void) {
    static _Atomic long gen_seen = -1; static _Atomic int v = 1;
    long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_relaxed)) {
        atomic_store(&v, dm_env_bool("DM_VK_S52_KSLEEP", 1));
        atomic_store(&gen_seen, gen);
    }
    return atomic_load_explicit(&v, memory_order_relaxed);
}
enum { S52_CORES = 6, S52_OB = 100 };   // oversleep histogram: 0.1 ms buckets to 10 ms; Switch 2 has 6 cores
static _Atomic uint64_t s52_n, s52_req_ns, s52_act_ns, s52_over_max, s52_missed, s52_refused, s52_hist[S52_OB + 1];
static _Atomic uint64_t s52_c_n[S52_CORES], s52_c_ns[S52_CORES], s52_c_wns[S52_CORES], s52_c_max[S52_CORES];
static _Thread_local int s52_bcore = -1, s52_bwait;
// s52sync: DM_VK_S52_SYNC (default on; 0 off, live via DM_CTL) yields the guest virtual CPU core via S52::KSleep during blocking
// nvn_fence_wait (nvnSyncWait / nvnQueueFinish), nvnQueuePresentTexture s46 backpressure, and s46_drain/s46_push inside S-gate calls,
// preventing the render thread from holding its Horizon OS virtual core hostage while waiting for s46 replay or GPU completion.
static int s52_sync_on(void) {
    static _Atomic long gen_seen = -1; static _Atomic int v = 1;
    long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_relaxed)) {
        atomic_store(&v, dm_env_bool("DM_VK_S52_SYNC", 1));
        atomic_store(&gen_seen, gen);
    }
    return s52_on() && atomic_load_explicit(&v, memory_order_relaxed);
}
static uint64_t s52_sync_slice_ns(void) {
    static _Atomic long gen_seen = -1; static _Atomic uint64_t ns = 1000000ull;
    long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_relaxed)) {
        int64_t us = dm_env_i64("DM_VK_S52_SYNC_US", 1000);
        if (us < 250) us = 250;
        if (us > 4000) us = 4000;
        atomic_store(&ns, (uint64_t)us * 1000ull);
        atomic_store(&gen_seen, gen);
    }
    return atomic_load_explicit(&ns, memory_order_relaxed);
}
static int bak_diag_on(void) {
    static _Atomic long gen_seen = -1; static _Atomic int v = 0;
    long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_relaxed)) {
        atomic_store(&v, dm_env_bool("DM_VK_BAK_DIAG", 0));
        atomic_store(&gen_seen, gen);
    }
    return atomic_load_explicit(&v, memory_order_relaxed);
}
static _Atomic uint64_t g_s52s_fence_waits, g_s52s_waiter_hits, g_s52s_api_sleeps, g_s52s_api_ns;
static _Atomic uint64_t g_s52s_gpu_sleeps, g_s52s_gpu_ns, g_s52s_pres_waits, g_s52s_pres_ns;
static _Atomic uint64_t g_s52s_pace_n, g_s52s_pace_ns, g_s52s_s53_n, g_s52s_s53_ns, g_s52s_refused;
static void s52_sync_tick(void) {
    if (!bak_diag_on()) return;
    static uint64_t w0;
    uint64_t now = now_ns();
    if (!w0) { w0 = now; return; }
    if (now - w0 < 10000000000ull) return;
    double win_s = (double)(now - w0) / 1e9;
    w0 = now;
    uint64_t fw = atomic_exchange(&g_s52s_fence_waits, 0);
    uint64_t wh = atomic_exchange(&g_s52s_waiter_hits, 0);
    uint64_t as = atomic_exchange(&g_s52s_api_sleeps, 0), ans = atomic_exchange(&g_s52s_api_ns, 0);
    uint64_t gs = atomic_exchange(&g_s52s_gpu_sleeps, 0), gns = atomic_exchange(&g_s52s_gpu_ns, 0);
    uint64_t pw = atomic_exchange(&g_s52s_pres_waits, 0), pns = atomic_exchange(&g_s52s_pres_ns, 0);
    uint64_t pn = atomic_exchange(&g_s52s_pace_n, 0), pans = atomic_exchange(&g_s52s_pace_ns, 0);
    uint64_t sn = atomic_exchange(&g_s52s_s53_n, 0), sns = atomic_exchange(&g_s52s_s53_ns, 0);
    uint64_t rf = atomic_exchange(&g_s52s_refused, 0);
    if (fw || pw || pn || sn || rf) {
        LOG("[nvn] s52sync (%.1f s): fence waits=%llu (waiter_hits=%llu) api=%llu/%.1fms gpu=%llu/%.1fms | pres_s46=%llu/%.1fms | pace=%llu/%.1fms | s53=%llu/%.1fms | refused=%llu",
            win_s, (unsigned long long)fw, (unsigned long long)wh, (unsigned long long)as, ans / 1e6,
            (unsigned long long)gs, gns / 1e6, (unsigned long long)pw, pns / 1e6,
            (unsigned long long)pn, pans / 1e6, (unsigned long long)sn, sns / 1e6, (unsigned long long)rf);
    }
}
static void s52_pace(uint64_t at) {   // before the original pacing wait to at
    int (*f)(uint64_t) = atomic_load(&s52_ksleep_fn); uint64_t now = now_ns();
    if (!f || !at || at <= now + 1300000ull || !s52_on()) return;   // keep 1.0 ms oversleep cushion, yield whenever >= 0.3 ms remains
    uint64_t req = at - now - 1000000ull;
    if (!f(req)) { atomic_fetch_add(&s52_refused, 1); return; }
    uint64_t end = now_ns(), act = end - now, over = act > req ? act - req : 0, m = atomic_load(&s52_over_max);
    atomic_fetch_add(&s52_n, 1); atomic_fetch_add(&s52_req_ns, req); atomic_fetch_add(&s52_act_ns, act);
    atomic_fetch_add(&g_s52s_pace_n, 1); atomic_fetch_add(&g_s52s_pace_ns, act);
    while (over > m && !atomic_compare_exchange_weak(&s52_over_max, &m, over)) {}
    atomic_fetch_add(&s52_hist[over / 100000 > S52_OB ? S52_OB : over / 100000], 1);
    if (end >= at) atomic_fetch_add(&s52_missed, 1);
}
// s53 (lane A): DM_VK_S53_KWAIT (default on; 0 off, re-read every second): the acquire's wait for the texture's previous present (mtl_present_wait) is
// first polled in 1 ms guest-kernel sleeps (only inside an S-gate call), up to 1000 ms, then the original wait
int mtl_present_done(uint64_t tk);
static int s53_on(void) {
    static _Atomic long gen_seen = -1; static _Atomic int v = 1;
    long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_relaxed)) {
        atomic_store(&v, dm_env_bool("DM_VK_S53_KWAIT", 1));
        atomic_store(&gen_seen, gen);
    }
    return atomic_load_explicit(&v, memory_order_relaxed);
}
static _Atomic uint64_t s53_acq, s53_sleeps, s53_ns, s53_capped, s53_refused, s53_left;
static void s53_present_wait_cap(uint64_t tk, uint64_t max_ns) {   // before mtl_present_wait / mtl_present_wait_timeout
    int (*f)(uint64_t) = atomic_load(&s52_ksleep_fn);
    if (!f || !tk || !max_ns || !s53_on() || mtl_present_done(tk)) return;
    const uint64_t cap = max_ns > 1000000000ull ? 1000000000ull : max_ns;
    uint64_t t0 = now_ns(), n = 0;
    while (!mtl_present_done(tk)) {
        uint64_t el = now_ns() - t0;
        if (el >= cap) { if (cap == 1000000000ull) atomic_fetch_add(&s53_capped, 1); break; }
        uint64_t rem = cap - el;
        if (rem < 250000ull) break;
        uint64_t sl = rem < 1000000ull ? rem : 1000000ull;
        if (!f(sl)) { if (!n) atomic_fetch_add(&s53_refused, 1); break; }
        n++;
    }
    if (n) {
        uint64_t dt = now_ns() - t0;
        atomic_fetch_add(&s53_acq, 1); atomic_fetch_add(&s53_sleeps, n); atomic_fetch_add(&s53_ns, dt);
        atomic_fetch_add(&g_s52s_s53_n, 1); atomic_fetch_add(&g_s52s_s53_ns, dt);
    }
    if (!mtl_present_done(tk)) atomic_fetch_add(&s53_left, 1);
}
static void s53_present_wait(uint64_t tk) { s53_present_wait_cap(tk, 1000000000ull); }
static void s52_report(double win_s) {
    char b[1600]; uint64_t n = atomic_exchange(&s52_n, 0), h[S52_OB + 1], cum = 0; int p50 = -1;
    for (int i = 0; i <= S52_OB; i++) h[i] = atomic_exchange(&s52_hist[i], 0);
    for (int i = 0; i <= S52_OB && n; i++) { cum += h[i]; if (p50 < 0 && cum * 2 >= n) p50 = i; }
    int o = snprintf(b, sizeof b, "s52: ksleep last %.1f s (DM_VK_S52_KSLEEP %s): n=%llu requested=%.1fms slept=%.1fms oversleep p50=%.1fms max=%.1fms, deadline already missed after it %llu, refused (not in an S call) %llu",
                     win_s, s52_on() ? "on" : "off", (unsigned long long)n, atomic_exchange(&s52_req_ns, 0) / 1e6, atomic_exchange(&s52_act_ns, 0) / 1e6,
                     p50 < 0 ? 0.0 : p50 / 10.0 + 0.05, atomic_exchange(&s52_over_max, 0) / 1e6, (unsigned long long)atomic_exchange(&s52_missed, 0),
                     (unsigned long long)atomic_exchange(&s52_refused, 0));
    for (int c = 0; c < S52_CORES && o > 0 && o < (int)sizeof b - 120; c++) {
        uint64_t cn = atomic_exchange(&s52_c_n[c], 0), cns = atomic_exchange(&s52_c_ns[c], 0), cw = atomic_exchange(&s52_c_wns[c], 0), cm = atomic_exchange(&s52_c_max[c], 0);
        o += snprintf(b + o, sizeof b - o, " | core%d in NVN n=%llu %.1fms, a thread waited for the core %.1fms (%.0f%%), max call %.1fms", c, (unsigned long long)cn, cns / 1e6,
                      cw / 1e6, cns ? 100.0 * cw / cns : 0.0, cm / 1e6);
    }
    LOG("%s", b);
    {   // s53
        uint64_t a = atomic_exchange(&s53_acq, 0), sl = atomic_exchange(&s53_sleeps, 0);
        LOG("s53: present wait last %.1f s (DM_VK_S53_KWAIT %s): acquires that polled %llu, kernel sleeps %llu (%.1f per acquire), %.1fms in them, capped at 100 ms %llu, refused (not in an S call) %llu, still not done after the poll %llu",
            win_s, s53_on() ? "on" : "off", (unsigned long long)a, (unsigned long long)sl, a ? (double)sl / a : 0.0, atomic_exchange(&s53_ns, 0) / 1e6,
            (unsigned long long)atomic_exchange(&s53_capped, 0), (unsigned long long)atomic_exchange(&s53_refused, 0), (unsigned long long)atomic_exchange(&s53_left, 0));
    }
}
static uint64_t s49n_begin(void) {
    int (*cf)(int *) = atomic_load(&s52_core_fn);
    if (cf && s49n_on()) s52_bcore = cf(&s52_bwait);   // s52: the core and its waiter at entry
    return s49n_on() ? now_ns() : 0;
}
static void s51_report(double win_s) {   // s51: two lines, each under 4 KB
    static uint64_t prev[NVN_NFUNC]; static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    static uint64_t dc[NVN_NFUNC]; static double ms[NVN_NFUNC]; static unsigned ipres = ~0u;
    if (ipres == ~0u) for (ipres = 0; ipres < NVN_NFUNC && strcmp(nvn_names[ipres], "nvnQueuePresentTexture"); ipres++) {}
    uint64_t tot = 0; unsigned nf = 0;
    for (unsigned i = 0; i < NVN_NFUNC; i++) {
        uint64_t c = atomic_load(&nvn_slot[i].cnt); dc[i] = c - prev[i]; prev[i] = c; tot += dc[i]; if (dc[i]) nf++;
        ms[i] = (double)atomic_exchange(&s51_acc[i], 0) * tb.numer / tb.denom / 1e6;
    }
    char b[4000]; int o;
    for (int pass = 0; pass < 2; pass++) {
        static unsigned char used[NVN_NFUNC]; memset(used, 0, sizeof used);
        o = snprintf(b, sizeof b, pass ? "s51: top 15 by total ms, last %.1f s:" : "s51: nvn calls last %.1f s, %llu frames(presents), %llu calls in %u functions: top 30 by count:",
                     win_s, (unsigned long long)(ipres < NVN_NFUNC ? dc[ipres] : 0), (unsigned long long)tot, nf);
        if (pass) o = snprintf(b, sizeof b, "s51: top 15 by total ms, last %.1f s:", win_s);
        for (int k = 0; k < (pass ? 15 : 30) && o > 0 && o < (int)sizeof b - 120; k++) {
            int best = -1;
            for (unsigned i = 0; i < NVN_NFUNC; i++) if (!used[i] && (pass ? ms[i] > 0 : dc[i] > 0) && (best < 0 || (pass ? ms[i] > ms[best] : dc[i] > dc[best]))) best = (int)i;
            if (best < 0) break;
            used[best] = 1;
            o += snprintf(b + o, sizeof b - o, " | %s n=%llu tot=%.1fms", nvn_names[best] + 3, (unsigned long long)dc[best], ms[best]);
        }
        LOG("%s", b);
    }
    LOG("s51: nvnSyncWait last %.1f s: timeout 0 calls %llu; results: already signaled %llu, satisfied after a wait %llu, timeout expired / not fenced %llu", win_s,
        (unsigned long long)atomic_exchange(&s51_sw_t0, 0), (unsigned long long)atomic_exchange(&s51_sw_already, 0), (unsigned long long)atomic_exchange(&s51_sw_ok, 0),
        (unsigned long long)atomic_exchange(&s51_sw_expired, 0));
}
static void s49n_end(int k, uint64_t t0) {
    if (!t0) return;
    uint64_t now = now_ns(), d = now - t0, m = atomic_load(&s49n_max[k]);
    {   // s52: per core (the entry's core), the part of the call a thread waited for it: the mean of the entry and exit samples
        int (*cf)(int *) = atomic_load(&s52_core_fn); int c = s52_bcore, ew = 0;
        if (cf && c >= 0 && c < S52_CORES) {
            (void)cf(&ew); uint64_t cm = atomic_load(&s52_c_max[c]);
            atomic_fetch_add(&s52_c_n[c], 1); atomic_fetch_add(&s52_c_ns[c], d); atomic_fetch_add(&s52_c_wns[c], d * (uint64_t)(s52_bwait + ew) / 2);
            while (d > cm && !atomic_compare_exchange_weak(&s52_c_max[c], &cm, d)) {}
        }
        s52_bcore = -1;
    }
    atomic_fetch_add(&s49n_n[k], 1); atomic_fetch_add(&s49n_ns[k], d);
    while (d > m && !atomic_compare_exchange_weak(&s49n_max[k], &m, d)) {}
    uint64_t nx = atomic_load(&s49n_next);
    if (!nx) { uint64_t z = 0; if (atomic_compare_exchange_strong(&s49n_next, &z, now + 2000000000ull)) atomic_store(&s49n_last, now); return; }
    if (now < nx || !atomic_compare_exchange_strong(&s49n_next, &nx, now + 2000000000ull)) return;
    uint64_t l = atomic_exchange(&s49n_last, now); char b[1024]; int o = snprintf(b, sizeof b, "s49: nvn last %.1f s:", (now - l) / 1e9);
    for (int i = 0; i < S49N_N && o > 0 && o < (int)sizeof b; i++) {
        uint64_t n = atomic_exchange(&s49n_n[i], 0), ns = atomic_exchange(&s49n_ns[i], 0), mx = atomic_exchange(&s49n_max[i], 0);
        o += snprintf(b + o, sizeof b - o, " | %s n=%llu tot=%.1fms max=%.1fms", s49n_name[i], (unsigned long long)n, ns / 1e6, mx / 1e6);
    }
    LOG("%s", b);
    if (s51_on()) s51_report((now - l) / 1e9);
    s52_report((now - l) / 1e9);
}
static _Atomic uint64_t g_sync_ns;
static int acq_wait_run(uint64_t id, uint64_t timeout_ns, int *waited, uint64_t *gpu_fence_out);
static NVNsyncWaitResult s49i_nvnSyncWait(const NVNsync *s, uint64_t timeout);
NVN(nvnSyncWait, NVNsyncWaitResult, const NVNsync *s, uint64_t timeout) { uint64_t t49 = s49n_begin(); NVNsyncWaitResult r49 = s49i_nvnSyncWait(s, timeout); s49n_end(S49N_SYNCWAIT, t49);
    if (s51_on()) {
        if (!timeout) atomic_fetch_add(&s51_sw_t0, 1);
        atomic_fetch_add(r49 == NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED ? &s51_sw_already : r49 == NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED ? &s51_sw_ok : &s51_sw_expired, 1);
    }
    return r49; }   // s49
static NVNsyncWaitResult s49i_nvnSyncWait(const NVNsync *s, uint64_t timeout) {
    const sync_t *o = (const sync_t *)s;
    const uint32_t fn = atomic_load_explicit(&o->fenced, memory_order_acquire);
    if (!fn) { slog("SyncWait: no fence, timeout", s, (long long)timeout, 0, 0); return NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED; }
    const uint64_t fv = atomic_load_explicit(&o->fence, memory_order_relaxed);
    if (fn == 4u && (fv & ACQ_ID_TAG)) {
        const uint64_t t0 = now_ns();
        int waited = 0;
        uint64_t gf = 0;
        if (!acq_wait_run(fv, timeout, &waited, &gf)) {
            const uint64_t dt = now_ns() - t0;
            if (waited) { atomic_fetch_add(&g_sync_ns, dt); atomic_fetch_add(&g_sync_acq_ns, dt); }
            slog("SyncWait acquire sync: TIMEOUT", s, (long long)timeout, gf, dt / 1e6);
            return NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED;
        }
        if (nvn_fence_wait(gf, 0)) {
            const uint64_t dt = now_ns() - t0;
            if (waited) {
                atomic_fetch_add(&g_sync_ns, dt);
                atomic_fetch_add(&g_sync_acq_ns, dt);
                slog("SyncWait acquire sync: BLOCKED", s, (long long)timeout, gf, dt / 1e6);
                return NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED;
            }
            slog("SyncWait acquire sync: already done", s, (long long)timeout, gf, 0);
            return NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED;
        }
        const uint64_t el = now_ns() - t0;
        const uint64_t rem = timeout == UINT64_MAX ? UINT64_MAX : (el >= timeout ? 0 : timeout - el);
        const int ok = rem ? nvn_fence_wait(gf, rem) : 0;
        const uint64_t dt = now_ns() - t0;
        atomic_fetch_add(&g_sync_ns, dt);
        atomic_fetch_add(&g_sync_acq_ns, dt);
        slog(ok ? "SyncWait acquire sync: BLOCKED" : "SyncWait acquire sync: TIMEOUT", s, (long long)timeout, gf, dt / 1e6);
        return ok ? NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED : NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED;
    }
    int (*w)(uint64_t, uint64_t) = nvn_fence_wait;   // s46: tickets (mtl_wait_acq is the same wait on Windows)
    if (w(fv, 0)) { slog(fn == 2 ? "SyncWait acquire sync: already done" : "SyncWait queue fence: already done", s, (long long)timeout, fv, 0); return NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED; }
    uint64_t t0 = now_ns(); int ok = w(fv, timeout); uint64_t dt = now_ns() - t0; atomic_fetch_add(&g_sync_ns, dt); if (fn == 2) atomic_fetch_add(&g_sync_acq_ns, dt);   // r130: @sync_acq_ms, the acquire sync's part
    slog(fn == 2 ? "SyncWait acquire sync: BLOCKED" : "SyncWait queue fence: BLOCKED", s, (long long)timeout, fv, dt / 1e6);   // the frame's blocked SyncWait time (@sync_ms)
    return ok ? NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED : NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED;
}
NVN(nvnEventBuilderSetDefaults, void, NVNeventBuilder *b) { memset(b, 0, sizeof(ev_builder_t)); }
NVN(nvnEventBuilderSetStorage, void, NVNeventBuilder *b, const NVNmemoryPool *p, int64_t off) { *(ev_builder_t *)b = (ev_builder_t){(const pool_t *)p, off}; }
NVN(nvnEventInitialize, NVNboolean, NVNevent *e, const NVNeventBuilder *b) {
    const ev_builder_t *s = (const ev_builder_t *)b;
    if (!s->pool || !s->pool->mem) { LOG("[RED] EventInitialize has no storage"); return 0; }
    *(ev_t *)e = (ev_t){MAGIC('E', 'V', 'N', 'T'), (volatile uint32_t *)(s->pool->mem + s->off)}; return 1;
}
NVN(nvnEventFinalize, void, NVNevent *e) { ((ev_t *)e)->magic = 0; }
NVN(nvnEventGetValue, uint32_t, const NVNevent *e) { return *((const ev_t *)e)->val; }
static void ev_signal(const ev_t *e, int mode, uint32_t v) { if (mode == NVN_EVENT_SIGNAL_MODE_ADD) *e->val += v; else *e->val = v; }
NVN(nvnEventSignal, void, NVNevent *e, NVNeventSignalMode m, uint32_t v) { ev_signal((const ev_t *)e, m, v); }

// ---------- Queue ----------
#define QB(b) ((queue_builder_t *)(b))
NVN(nvnQueueBuilderSetDefaults, void, NVNqueueBuilder *b) {
    NVNdevice *dev = QB(b)->dev; memset(b, 0, sizeof(queue_builder_t)); QB(b)->dev = dev;
    QB(b)->cmd_sz = 65536; QB(b)->comp_sz = 262144; QB(b)->ctl_sz = 16384; QB(b)->flush = 4096;   // Device defaults
}
NVN(nvnQueueBuilderSetDevice, void, NVNqueueBuilder *b, NVNdevice *d) { QB(b)->dev = d; }
NVN(nvnQueueBuilderSetFlags, void, NVNqueueBuilder *b, int f) { QB(b)->flags = f; }
NVN(nvnQueueBuilderSetCommandMemorySize, void, NVNqueueBuilder *b, size_t n) { QB(b)->cmd_sz = (uint32_t)n; }
NVN(nvnQueueBuilderSetComputeMemorySize, void, NVNqueueBuilder *b, size_t n) { QB(b)->comp_sz = (uint32_t)n; }
NVN(nvnQueueBuilderSetControlMemorySize, void, NVNqueueBuilder *b, size_t n) { QB(b)->ctl_sz = (uint32_t)n; }
NVN(nvnQueueBuilderSetCommandFlushThreshold, void, NVNqueueBuilder *b, size_t n) { QB(b)->flush = (uint32_t)n; }
NVN_NOPROTO(nvnQueueBuilderSetRayTracingMemorySize, void, NVNqueueBuilder *b, size_t n) { QB(b)->rt_sz = (uint32_t)n; }
// NVN2 ray tracing, the CPU side (ABI as nxnative restored it): builds and dispatches stay unimplemented, but the queries a game sizes its memory by answer.
// Unanswered, Welcome Tour took a GPU address left on its stack as the acceleration structure size, asked its heap for about 512 GiB and aborted.
typedef struct {
    uint32_t type, pad;
    uint64_t data;
    uint32_t count0;
    uint32_t w20, w24, w28;
    uint64_t indices;
    uint32_t index_count, index_type, primitive_offset, flags;
    uint64_t transform;
} nvn_as_geometry;
typedef struct {
    uint32_t flags, operation;
    const nvn_as_geometry *geometries;
    uint32_t count, pad;
    uint64_t source, destination, destination_size, scratch, scratch_size;
} nvn_as_build;
_Static_assert(sizeof(nvn_as_geometry) == 64 && sizeof(nvn_as_build) == 64, "NVN2 acceleration structure descriptors are 64 bytes");
enum { AS_GEOM_TRIANGLES = 1, AS_GEOM_AABBS = 2, AS_GEOM_INSTANCES = 3, AS_MAX_GEOMETRIES = 4096 };
static uint64_t as_round256(uint64_t n) { return (n + 255) & ~(uint64_t)255; }
NVN_NOPROTO(nvnDeviceCalculateAccelerationStructureMemoryRequirements, void, const NVNdevice *d, const nvn_as_build *build, uint64_t *storage, uint64_t *build_scratch,
            uint64_t *update_scratch) {
    (void)d;
    uint64_t prims = 0, instances = 0;
    const uint32_t n = build && build->geometries ? (build->count < AS_MAX_GEOMETRIES ? build->count : AS_MAX_GEOMETRIES) : 0;
    for (uint32_t i = 0; i < n; i++) {
        const nvn_as_geometry *g = &build->geometries[i];
        if (g->type == AS_GEOM_TRIANGLES) prims += (g->indices || g->index_count ? g->index_count : g->count0) / 3;
        else if (g->type == AS_GEOM_AABBS) prims += g->count0;
        else if (g->type == AS_GEOM_INSTANCES) instances += g->count0;
    }
    const uint64_t st = as_round256(1024 + 64 * prims + 128 * instances);
    const uint64_t sc = as_round256(1024 + 32 * prims + 64 * instances);
    if (storage) *storage = st;
    if (build_scratch) *build_scratch = sc;
    if (update_scratch) *update_scratch = sc;
    static int said;
    if (said < 8) {
        said++;
        LOG("[nvn] rt: acceleration structure sizes for %u geometries (%llu primitives, %llu instances, flags %#x): storage %llu, build and update scratch %llu (the host builds nothing yet)",
            n, (unsigned long long)prims, (unsigned long long)instances, build ? build->flags : 0, (unsigned long long)st, (unsigned long long)sc);
    }
}
typedef struct { int32_t idx[3]; } nvn_rt_group;
NVN_NOPROTO(nvnProgramGetShaderGroupHandle, void, const NVNprogram *p, nvn_rt_group group, void *out) {
    if (!out) return;
    const uint32_t token[4] = {(uint32_t)group.idx[0], (uint32_t)group.idx[1], (uint32_t)group.idx[2], (uint32_t)((uintptr_t)p >> 4)};
    memcpy(out, token, sizeof token);
}
NVN_NOPROTO(nvnQueueBuilderGetDevice, const NVNdevice *, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->dev; }
NVN_NOPROTO(nvnQueueBuilderGetFlags, int, const NVNqueueBuilder *b) { return (int)((const queue_builder_t *)b)->flags; }
NVN_NOPROTO(nvnQueueBuilderGetQueuePriority, int, const NVNqueueBuilder *b) { return (int)((const queue_builder_t *)b)->prio; }
NVN_NOPROTO(nvnQueueBuilderGetCommandMemorySize, size_t, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->cmd_sz; }
NVN_NOPROTO(nvnQueueBuilderGetComputeMemorySize, size_t, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->comp_sz; }
NVN_NOPROTO(nvnQueueBuilderGetControlMemorySize, size_t, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->ctl_sz; }
NVN_NOPROTO(nvnQueueBuilderGetCommandFlushThreshold, size_t, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->flush; }
NVN_NOPROTO(nvnQueueBuilderGetRayTracingMemorySize, NVNboolean, const NVNqueueBuilder *b, int *size) {
    const uint32_t n = ((const queue_builder_t *)b)->rt_sz;
    if (size) *size = (int)n;
    return n != 0;
}
NVN_NOPROTO(nvnQueueBuilderGetMemorySize, size_t, const NVNqueueBuilder *b) { return (size_t)((const queue_builder_t *)b)->mem_sz; }
NVN_NOPROTO(nvnQueueBuilderGetMemory, void *, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->mem; }
NVN_NOPROTO(nvnQueueBuilderGetPrimaryQueue, const NVNqueue *, const NVNqueueBuilder *b) { return ((const queue_builder_t *)b)->primary; }
// Queue memory: the sum of the command + compute + control + ray tracing blocks rounded to 4 KiB (the host does not use it; the game only needs to allocate this size)
NVN(nvnQueueBuilderGetQueueMemorySize, size_t, const NVNqueueBuilder *b) {
    const queue_builder_t *o = (const queue_builder_t *)b;
    return ((size_t)o->cmd_sz + (size_t)o->comp_sz + (size_t)o->ctl_sz + (size_t)o->rt_sz + 4095) & ~(size_t)4095;
}
NVN(nvnQueueBuilderSetQueueMemory, void, NVNqueueBuilder *b, void *m, size_t n) { QB(b)->mem = m; QB(b)->mem_sz = n; }
NVN(nvnQueueInitialize, NVNboolean, NVNqueue *q, const NVNqueueBuilder *b) {
    NVNdevice *d = ((const queue_builder_t *)b)->dev;
    // NVN emits SET_WINDOW_ORIGIN / FLIP_Y into the queue's initial GPU state.
    // Changing the device origin later changes viewport construction, but does
    // not rewrite that queue state (Xenoblade 2 creates its queue first).
    *(queue_t *)q = (queue_t){MAGIC('Q', 'U', 'E', 'U'), d, 0,
                            !d || ((const dev_t_ *)d)->origin == NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT, nvn_new_serial()};
    OLOG("QueueInitialize %p", (void *)q); return 1;
}
NVN(nvnQueueFinalize, void, NVNqueue *q) {
    s46_drain(4); pthread_mutex_lock(&g_sub_mu); mtl_queue_forget(((queue_t *)q)->serial); ((queue_t *)q)->magic = 0; pthread_mutex_unlock(&g_sub_mu);
}
NVN(nvnQueueGetError, NVNqueueGetErrorResult, NVNqueue *q, NVNqueueErrorInfo *info) {
    (void)q; if (info) memset(info, 0, sizeof *info); return NVN_QUEUE_GET_ERROR_RESULT_GPU_NO_ERROR;
}
NVN(nvnQueueFlush, void, NVNqueue *q) { slog("QueueFlush", q, 0, mtl_last_fence(), 0); }
NVN(nvnQueueFinish, void, NVNqueue *q) { (void)q; uint64_t t49 = s49n_begin(); nvn_fence_wait(nvn_fence_now(), ~0ull); s49n_end(S49N_FINISH, t49); }   // s46: every ticket so far

// ---------- Command buffer: record into the game's command memory, perform CPU-visible side effects at submit ----------
#define CB(c) ((cmd_t *)(c))
// Room kept at the segment end after every record but the END: one JUMP. The END needs none (nothing follows it), and every other record is at least 16 bytes, so a JUMP
// only ever stands where a record was to go: linking never writes past the bytes the recording takes in one piece, which is what GetCommandMemoryUsed reports and games size
// command memory by. Tears of the Kingdom (GitHub issue #61) gives each model's prerecorded lists fixed slots of the size a recording of that list measured, slot k at
// base + size × k, and passes AddCommandMemory max(size, 512) (main+0xbb120). With 24 bytes kept for "a JUMP or an END", a 496-byte list's END did not fit in 512,
// went to a host segment, and the 16-byte JUMP at 488 reached 8 bytes into the next slot; recording that slot wrote its first record over the JUMP's target, and the
// replay jumped to 0x1000000003 (that CALL record's header) after 8 to 30 minutes of play
#define OP_RESERVE 16

NVN(nvnCommandBufferInitialize, NVNboolean, NVNcommandBuffer *c, NVNdevice *d) {
    memset(c, 0, sizeof(cmd_t)); CB(c)->magic = MAGIC('C', 'M', 'D', 'B'); CB(c)->dev = d; return 1;
}
NVN(nvnCommandBufferFinalize, void, NVNcommandBuffer *c) { CB(c)->magic = 0; }
NVN(nvnCommandBufferSetMemoryCallback, void, NVNcommandBuffer *c, PFNNVNCOMMANDBUFFERMEMORYCALLBACKPROC cb) { CB(c)->cb = cb; }
NVN(nvnCommandBufferSetMemoryCallbackData, void, NVNcommandBuffer *c, void *d) { CB(c)->cb_data = d; }
static uint8_t *align8(uint8_t *p) { return (uint8_t *)(((uintptr_t)p + 7) & ~(uintptr_t)7); }
// Diagnostic DM_NVN_CMDSTAT=1: every 300 frames log one line of command recording usage -- how many bytes / records were recorded per frame, how large a command memory segment the game gives each time, how many out-of-memory callbacks per frame, how many host-supplied segments,
// and the count and bytes of each command type (to find "how much larger our records are than real-device commands"). Counts only; does not change recording / replay
static struct { int on; uint64_t bytes, recs, grants, grant_bytes, grant_min, grant_max, cbs, hostseg, op_n[64], op_b[64], frame0, waste; } g_cs = { .on = -1 };
static pthread_mutex_t g_cs_mu = PTHREAD_MUTEX_INITIALIZER;
uint64_t dm_nvn_frame_count(void);
static int cs_on(void) { if (g_cs.on < 0) g_cs.on = dm_env_bool("DM_NVN_CMDSTAT", 0); return g_cs.on; }
static void cs_op(uint32_t op, uint32_t size) { if (!cs_on() || op >= 64) return; pthread_mutex_lock(&g_cs_mu); g_cs.op_n[op]++; g_cs.op_b[op] += size; pthread_mutex_unlock(&g_cs_mu); }
static void cs_dump(void) {   // Called once per frame (at present)
    if (!cs_on()) return; uint64_t f = dm_nvn_frame_count(); if (f - g_cs.frame0 < 300) return;
    pthread_mutex_lock(&g_cs_mu); double n = (double)(f - g_cs.frame0); char top[700]; int k = 0; uint8_t used[64] = {0};
    for (int r = 0; r < 8; r++) { int bi = -1; for (int i = 0; i < 64; i++) if (!used[i] && g_cs.op_b[i] && (bi < 0 || g_cs.op_b[i] > g_cs.op_b[bi])) bi = i; if (bi < 0) break; used[bi] = 1;
        k += snprintf(top + k, sizeof top - k, " op %d: %.0f × %.0f bytes = %.1f KB;", bi, g_cs.op_n[bi] / n, (double)g_cs.op_b[bi] / (double)g_cs.op_n[bi], g_cs.op_b[bi] / n / 1024.0); }
    LOG("[nvn] command memory up to frame %llu: recorded per frame %.1f KB / %.0f records; segments from the game per frame %.2f, mean %.1f KB each (min %.1f / max %.1f); out-of-memory callbacks per frame %.2f; host-lent segments per frame %.3f; segment tails dropped on a switch per frame %.1f KB | per frame%s",
        (unsigned long long)f, g_cs.bytes / n / 1024.0, g_cs.recs / n, g_cs.grants / n, g_cs.grants ? g_cs.grant_bytes / (double)g_cs.grants / 1024.0 : 0, g_cs.grant_min / 1024.0, g_cs.grant_max / 1024.0, g_cs.cbs / n, g_cs.hostseg / n, g_cs.waste / n / 1024.0, top);
    int on = g_cs.on; memset(&g_cs, 0, sizeof g_cs); g_cs.on = on; g_cs.frame0 = f; pthread_mutex_unlock(&g_cs_mu);
}
static void put_hdr(uint8_t *p, uint32_t op, uint32_t size) { op_hdr h = {op, size}; memcpy(p, &h, sizeof h); if (op) cs_op(op, size); }
// A record copied from s to d (s55order's waiting records): its texture snapshots are inside it (tex_snap), so their pointers move with it
static void rec_moved(uint8_t *d, const uint8_t *s, uint32_t size) {
    op_hdr h; memcpy(&h, d, sizeof h);
    if (h.op != OP_SET_RT && h.op != OP_COPY_B2T && h.op != OP_COPY_T2B && h.op != OP_CLEAR_TEX && h.op != OP_COPY_T2T && h.op != OP_DLSS) return;
    for (uint32_t o = 8; o + 8 <= size; o += 8) {
        uintptr_t v; memcpy(&v, d + o, 8);
        if (v >= (uintptr_t)s && v < (uintptr_t)s + size) { v = (uintptr_t)d + (v - (uintptr_t)s); memcpy(d + o, &v, 8); }
    }
}
// New segment: if the recording in progress has records, write a JUMP at the end of the old segment to link it. A recording with none yet starts in the new segment
// (its first record is its handle), and the bytes at the old write position are not its own: after an END that took the last bytes there is no room there at all
static void cmd_new_segment(cmd_t *o, uint8_t *mem, size_t n) {
    uint8_t *start = align8(mem), *end = mem + n;
    if (o->recording == 1 && o->cur) { if (cs_on() && o->end > o->cur) { pthread_mutex_lock(&g_cs_mu); g_cs.waste += (uint64_t)(o->end - o->cur); pthread_mutex_unlock(&g_cs_mu); } put_hdr(o->cur, OP_JUMP, 16); memcpy(o->cur + 8, &start, 8);
        o->used += 16; }   // the JUMP also occupies guest memory of this recording: count it in used, so the game packing the next recording right behind by used does not overwrite it
    o->cur = start; o->end = end;
}
// Host-supplied segment when the game's own command memory runs out: when the game's out-of-memory callback cannot allocate from its command memory pool, it calls AddCommandMemory with an empty pool (p = NULL, n = 0)
// (opening the advanced stats page on the level 88 sorceress save: many list items in one frame, and the original implementation segfaulted here reading NULL+8). Our records are larger than real-device NVN commands, so the budget the game reserved for real-device usage is not necessarily enough,
// so this is not an error state of the game but something we must catch: provide a segment of host memory to keep recording. The segment is replayed in place at submit and reclaimed after being kept for 8 frames (submit is in the same frame as recording or the next one).
// (Do not use the whole game chunk as the range: SMBW sub-allocates many recordings out of one big chunk, and a later grant inside that chunk freed segments still in use.)
// Reclaim follows the game's command memory chunks, not a frame count: the game caches recorded command handles and CALLs them every frame until it re-records them itself (SMBW's object setup handles);
// once a handle was recorded into a host segment, the old "reclaim 8 frames after lending" rewrote the segment while the game still CALLed it (with overflow forced on the Mac, the replay read garbage commands: RGBA16F used as a depth format for a pipeline).
// A segment hangs off one recording through the JUMP at the end of its guest part: that recording occupies [BEGIN, end of JUMP) in guest memory, and the game only gives those bytes out again once they are dead
// (when it re-records that material in place; packing the next recording right behind by used never touches them, since used includes the JUMP). So a segment remembers that guest range and is reclaimed when the game gives out memory
// overlapping it; segments overflowing from a host segment keep the same range.
// The segment pool grows on demand (SMBW opening course: many small command buffers each overflow once per frame, and the old fixed 64 segments × 1 MB ran out within 8 frames); abort only beyond HOSTSEG_CAP in total.
// A segment is HOSTSEG_SZ, with two exceptions (hostseg_size): an empty pool with a length of at most HOSTSEG_SMALL outside a recording gets that much rounded up to HOSTSEG_SMALL
// (Super Mario Odyssey hands out many such 512-byte grants before recording; at 256 KB each, and with no recording to reclaim them by, they reached the cap entering the Wooded
// Kingdom), and a record larger than HOSTSEG_SZ gets a segment that holds it. A free segment is taken again only for a request of its own size; the cap counts every segment's bytes.
// An empty-pool grant outside a recording means the game's own allocator for command memory came back empty. On hardware a null pool cannot be written to, so a game only gets here
// when the host's records outgrew what it measured for them (Odyssey's "DisplayList" heap: docs/reference/memory.md, "Model heaps sized by the host's command record sizes").
// Those segments have no guest range to be reclaimed by, so they are not reclaimed; the cap's abort names the state, and the fix belongs in the record sizes
#define HOSTSEG_SZ (256u << 10)
#define HOSTSEG_SMALL (4u << 10)
#define HOSTSEG_CAP (1u << 30)
uint64_t dm_nvn_frame_count(void);
typedef struct {
    uint8_t *mem;
    size_t n;
    uint64_t frame;
    int busy;
    uintptr_t org_lo, org_hi;   // the guest range of the recording it hangs off (0 = unknown, never reclaimed)
    int why;                    // HS_* (f1)
    const void *cmd;            // the command buffer it was lent to (combined1120: hostseg_tie)
    uint64_t seq;               // lend order, to find the segments a recording ran through after the one it began in
    int home_pend;              // a recording that began here ended in host memory too: its home is the next chunk the game gives
    uint64_t handle_frame;      // frame of the last recording that began here (0: none), for the reclaim log
} hostseg_t;
// f1: why a segment was lent. OWED: the game's callback runs at the gate's return (s55) and adds its own memory; REFUSED: the callback was asked and refused
// (no guest call will come, the game keeps recording into host memory); NOCB: the command buffer has no callback; EMPTY: the game granted an empty pool
enum { HS_OWED = 1, HS_REFUSED, HS_NOCB, HS_EMPTY, HS_N };
#define HOSTSEG_OWED (16u << 10)   // f1: an owed segment holds the rest of one NVN call, the game's memory follows at the gate's return
static void hostseg_report(const char *when);
static hostseg_t *g_hostseg; static int g_nhostseg, g_caphostseg; static uint64_t g_hostseg_bytes;
static uint64_t g_hostseg_seq;
static uintptr_t g_hostseg_lo = UINTPTR_MAX, g_hostseg_hi;   // address window of all segments: a handle outside it is guest memory
static pthread_mutex_t g_hostseg_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t hostseg_size(const cmd_t *o, int empty_pool, size_t want) {
    if (empty_pool) return want && want <= HOSTSEG_SMALL && !o->recording ? HOSTSEG_SMALL : HOSTSEG_SZ;
    return want + 16 > HOSTSEG_SZ ? (want + 16 + 0xfff) & ~(size_t)0xfff : HOSTSEG_SZ;   // 16: room for the next JUMP (want holds OP_RESERVE already, this is slack for the alignment)
}
// Take a segment of n bytes: origin = the current recording's guest bytes [BEGIN, end of JUMP); if the write pointer is already in a host segment (overflowing again), keep that segment's origin
static uint64_t g_hostseg_narrowed;   // segments whose guest range was cut to the chunk they overflowed from (hostseg_take)
static int hseg_chunk_on(void) {   // DM_NVN_HSEG_CHUNK=0: a segment's guest range from BEGIN, as before
    static int v = -1;
    if (v < 0) {
        v = dm_env_bool("DM_NVN_HSEG_CHUNK", 1);
        LOG("[nvn] hostseg: a host-lent segment's guest range stops at the start of the chunk it overflowed from: %s (DM_NVN_HSEG_CHUNK)", v ? "on" : "off");
    }
    return v;
}
static uint8_t *hostseg_take(const cmd_t *o, size_t n, int why) {
    static unsigned total; uint64_t f = dm_nvn_frame_count(); uint8_t *m = NULL;
    uintptr_t lo = 0, hi = 0, cur = o ? (uintptr_t)o->cur : 0;
    pthread_mutex_lock(&g_hostseg_mu);
    int in_seg = 0;   // by the segment's end too: a small segment can end where another one starts
    for (int i = 0; i < g_nhostseg && cur; i++) if (cur >= (uintptr_t)g_hostseg[i].mem && o->end == g_hostseg[i].mem + g_hostseg[i].n) { lo = g_hostseg[i].org_lo; hi = g_hostseg[i].org_hi; in_seg = 1; break; }
    const int unstarted_owed = o && o->recording == 2 && why == HS_OWED;
    if (!in_seg && o && o->recording && o->cur && !unstarted_owed) {
        const uintptr_t chunk = o->used <= cur ? cur - (uintptr_t)o->used : cur;
        lo = o->recording == 1 && o->begin && (uintptr_t)o->begin <= cur ? (uintptr_t)o->begin : cur;
        if (lo < chunk && hseg_chunk_on()) { lo = chunk; g_hostseg_narrowed++; }
        if (o->recording == 1 && cur + 16 <= (uintptr_t)o->end) hi = cur + 16;
        else if (lo < cur) hi = cur;
        else if (cur + 8 <= (uintptr_t)o->end) { lo = cur; hi = cur + 8; }
        else if ((uintptr_t)o->end >= 8) { lo = (uintptr_t)o->end - 8; hi = (uintptr_t)o->end; }
    }
    const uint64_t seq = ++g_hostseg_seq;
    for (int i = 0; i < g_nhostseg && !m; i++)
        if (!g_hostseg[i].busy && g_hostseg[i].n == n) { g_hostseg[i] = (hostseg_t){ g_hostseg[i].mem, n, f, 1, lo, hi, why, o, seq, 0, 0 }; m = g_hostseg[i].mem; }
    if (!m && g_hostseg_bytes + n <= HOSTSEG_CAP && (m = malloc(n))) {
        if (g_nhostseg == g_caphostseg) { g_caphostseg = g_caphostseg ? g_caphostseg * 2 : 64; g_hostseg = realloc(g_hostseg, sizeof *g_hostseg * (size_t)g_caphostseg); }
        g_hostseg[g_nhostseg++] = (hostseg_t){ m, n, f, 1, lo, hi, why, o, seq, 0, 0 }; g_hostseg_bytes += n;
        if ((uintptr_t)m < g_hostseg_lo) __atomic_store_n(&g_hostseg_lo, (uintptr_t)m, __ATOMIC_RELAXED);
        if ((uintptr_t)m + n > g_hostseg_hi) __atomic_store_n(&g_hostseg_hi, (uintptr_t)m + n, __ATOMIC_RELAXED);
    }
    unsigned t = ++total; int ns = g_nhostseg; uint64_t bytes = g_hostseg_bytes;
    pthread_mutex_unlock(&g_hostseg_mu);
    if (!m) { hostseg_report("at the cap");   // f1: which path filled it
        die("NVN command memory: the game's pool is empty and host-lent segments reached %u MB without being reclaimed by the game's blocks", HOSTSEG_CAP >> 20); }
    if (t % 1024 == 0) hostseg_report("every 1024 lends");   // f1
    if (t == 1 || t % 1024 == 0) LOG("[nvn] the game's command memory ran short, the host lends a segment of %zu KB (%u times so far, frame %llu, segment pool %d segments, %llu KB; guest range cut to the chunk it overflowed from %llu times)", n >> 10, t, (unsigned long long)f, ns, (unsigned long long)(bytes >> 10), (unsigned long long)g_hostseg_narrowed);
    return m;
}
static uint64_t g_hostseg_tied;
static void hostseg_tie(const void *cmd, uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_hostseg_mu);
    for (int i = 0; i < g_nhostseg; i++) { hostseg_t *s = &g_hostseg[i];
        if (s->busy && s->cmd == cmd && s->why == HS_OWED && !s->org_lo && !s->org_hi) { s->org_lo = lo; s->org_hi = hi; g_hostseg_tied++; } }
    pthread_mutex_unlock(&g_hostseg_mu);
    static uint64_t said; if (g_hostseg_tied && (said == 0 || g_hostseg_tied >= 2 * said)) { said = g_hostseg_tied; LOG("[nvn] combined1120: owed host-lent segments with no guest range tied to the chunk the game's callback answered with: %llu so far (reclaimed when it gives that chunk out again)", (unsigned long long)g_hostseg_tied); }
}
// The game gives out [lo, hi): segments whose recording's guest bytes overlap it are dead, reclaim them
static uint64_t g_hostseg_kept_open;
static void hostseg_release(const void *cmd, uintptr_t lo, uintptr_t hi) {
    static uint64_t logged;
    pthread_mutex_lock(&g_hostseg_mu);
    for (int i = 0; i < g_nhostseg; i++) {
        hostseg_t *s = &g_hostseg[i];
        if (!s->busy || s->home_pend || s->org_hi <= lo || s->org_lo >= hi) continue;
        const cmd_t *owner = s->cmd;
        if (owner && owner->end == s->mem + s->n) {
            const uint64_t k = ++g_hostseg_kept_open;
            if (k <= 8 || k % 1000 == 0)
                LOG("[nvn] hostseg: segment %p kept: cmd %p still records in it while the game gives out %p..%p (its range %p..%p) to cmd %p (%llu so far)",
                    (void *)s->mem, (const void *)owner, (void *)lo, (void *)hi, (void *)s->org_lo, (void *)s->org_hi, cmd, (unsigned long long)k);
            continue;
        }
        s->busy = 0;
        if (!s->handle_frame) continue;
        if (++logged <= 32 || logged % 1000 == 0) {
            LOG("[nvn] hseg_home: segment %p holding a handle (recorded frame %llu, cmd %p) reclaimed at frame %llu: grant %p..%p to cmd %p overlaps its range %p..%p (%llu so far)",
                (void *)s->mem, (unsigned long long)s->handle_frame, s->cmd, (unsigned long long)dm_nvn_frame_count(), (void *)lo, (void *)hi, cmd,
                (void *)s->org_lo, (void *)s->org_hi, (unsigned long long)logged);
        }
    }
    pthread_mutex_unlock(&g_hostseg_mu);
}
static int hseg_home_on(void) {
    static int v = -1;
    if (v < 0) v = dm_env_bool("DM_NVN_HSEG_HOME", 1);
    return v;
}
static uint64_t g_hseg_homed, g_hseg_pend;
static int hostseg_holding(uintptr_t a) {   // under g_hostseg_mu: the busy segment whose bytes hold a, or -1
    for (int i = 0; i < g_nhostseg; i++) {
        const hostseg_t *s = &g_hostseg[i];
        if (s->busy && a >= (uintptr_t)s->mem && a < (uintptr_t)s->mem + s->n) return i;
    }
    return -1;
}
#define HSEG_PEND_CAP (64u << 20)
static uint64_t hostseg_pend_bytes(void) {   // under g_hostseg_mu
    uint64_t b = 0;
    for (int i = 0; i < g_nhostseg; i++) {
        if (g_hostseg[i].busy && g_hostseg[i].home_pend) b += g_hostseg[i].n;
    }
    return b;
}
static void hostseg_home_end(const cmd_t *o) {
    const uintptr_t h = (uintptr_t)o->begin;
    if (!h || !hseg_home_on()) return;
    pthread_mutex_lock(&g_hostseg_mu);
    const int first = h >= g_hostseg_lo && h < g_hostseg_hi ? hostseg_holding(h) : -1;
    if (first < 0) {
        pthread_mutex_unlock(&g_hostseg_mu);
        return;
    }
    g_hostseg[first].handle_frame = dm_nvn_frame_count();
    if (g_hostseg[first].cmd != o) {
        const void *lent_to = g_hostseg[first].cmd;
        pthread_mutex_unlock(&g_hostseg_mu);
        static uint64_t other;
        if (++other <= 16 || other % 1000 == 0) {
            LOG("[RED] [nvn] hseg_home: handle %p of cmd %p began in a segment lent to cmd %p: not re-tied (%llu so far)", (void *)h, (const void *)o, lent_to, (unsigned long long)other);
        }
        return;
    }
    const uintptr_t end_rec = (uintptr_t)o->cur - 8;
    const int ended_in_host = hostseg_holding(end_rec) >= 0;
    const uint64_t seq0 = g_hostseg[first].seq;
    if (ended_in_host && hostseg_pend_bytes() > HSEG_PEND_CAP) {
        pthread_mutex_unlock(&g_hostseg_mu);
        static int said;
        if (!said++) LOG("[RED] [nvn] hseg_home: %u MB of host segments wait for a chunk the game never gives; later ones are reclaimed as before", HSEG_PEND_CAP >> 20);
        return;
    }
    for (int i = 0; i < g_nhostseg; i++) {
        hostseg_t *s = &g_hostseg[i];
        if (!s->busy || s->cmd != o || s->seq < seq0) continue;
        s->home_pend = ended_in_host;
        if (!ended_in_host) {
            s->org_lo = end_rec;
            s->org_hi = end_rec + 8;
        }
    }
    const uint64_t n = ended_in_host ? ++g_hseg_pend : ++g_hseg_homed;
    pthread_mutex_unlock(&g_hostseg_mu);
    if ((n & (n - 1)) == 0) {
        LOG("[nvn] hseg_home: a handle began in a host segment, kept until the game gives out its %s again (%llu %s so far)",
            ended_in_host ? "next chunk" : "END record's chunk", (unsigned long long)n, ended_in_host ? "waiting for a chunk" : "tied to their END");
    }
}
static const void *hostseg_describe(uintptr_t h, const void *rec_cmd, const char *what) {
    pthread_mutex_lock(&g_hostseg_mu);
    int idx = -1;
    for (int i = 0; i < g_nhostseg && idx < 0; i++) {
        if (h >= (uintptr_t)g_hostseg[i].mem && h < (uintptr_t)g_hostseg[i].mem + g_hostseg[i].n) idx = i;
    }
    const hostseg_t s = idx >= 0 ? g_hostseg[idx] : (hostseg_t){0};
    const uint64_t taken = g_hostseg_seq;
    pthread_mutex_unlock(&g_hostseg_mu);
    if (idx < 0) {
        LOG("[nvn] hostseg: %s %p (cmd %p) is in no host segment: guest memory", what, (void *)h, rec_cmd);
        return NULL;
    }
    LOG("[nvn] hostseg: %s %p (cmd %p) is at +%#llx of host segment %p (%zu bytes, why %d, busy %d, lent to cmd %p at frame %llu, lend #%llu of %llu, range %p..%p, waiting %d, handle frame %llu)",
        what, (void *)h, rec_cmd, (unsigned long long)(h - (uintptr_t)s.mem), (void *)s.mem, s.n, s.why, s.busy, s.cmd, (unsigned long long)s.frame,
        (unsigned long long)s.seq, (unsigned long long)taken, (void *)s.org_lo, (void *)s.org_hi, s.home_pend, (unsigned long long)s.handle_frame);
    return s.cmd;
}
static void hostseg_home_grant(const void *cmd, uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_hostseg_mu);
    for (int i = 0; i < g_nhostseg; i++) {
        hostseg_t *s = &g_hostseg[i];
        if (!s->busy || !s->home_pend || s->cmd != cmd) continue;
        s->home_pend = 0;
        s->org_lo = lo;
        s->org_hi = hi;
    }
    pthread_mutex_unlock(&g_hostseg_mu);
}
// Windows Vulkan replay: the handles EndRecording gave out, for checking each CALL before it is followed (gfx_vk_exec.c). DK cached handles and CALLed them every frame
// after the bytes there had changed (zeroed, or the middle of other records): the replay walked into them and crashed (11-04). A handle keeps its first record's header;
// at a CALL a different header means the bytes are no longer that recording. The last grants of command memory are kept to say whether the game had given those bytes out again
#if DM_WINDOWS
#define HREC_HEAD 32
typedef struct { uintptr_t h; op_hdr hdr; uint64_t frame; const void *cmd; uint8_t head[HREC_HEAD]; uint32_t nhead; } hrec_t;
static uint32_t hrec_head_len(uintptr_t h, const op_hdr *hdr) {   // 0 in guest memory, where the game may rewrite a payload in place
    const uintptr_t lo = __atomic_load_n(&g_hostseg_lo, __ATOMIC_RELAXED);
    const uintptr_t hi = __atomic_load_n(&g_hostseg_hi, __ATOMIC_RELAXED);
    if (h < lo || h >= hi) return 0;
    return hdr->size < HREC_HEAD ? hdr->size : HREC_HEAD;
}
// DM_NVN_CBLOG=1: each command buffer's memory events in one ring (grants, Begin / End, what GetCommandMemoryUsed / Free / Size answered, out-of-memory callbacks),
// dumped for the command buffer that recorded a handle when a CALL of it is skipped: shows why the game gave the handle's bytes out again
typedef struct { const void *cmd; char ev; uintptr_t a; uint64_t b; uint64_t frame; } cbev_t;
enum { CBEVS = 16384 };
static cbev_t g_cbev[CBEVS]; static uint64_t g_ncbev; static int g_cbev_on = -1;
static int cbev_on(void) { if (g_cbev_on < 0) g_cbev_on = dm_env_bool("DM_NVN_CBLOG", 0); return g_cbev_on; }
static void cbev(const void *cmd, char ev, uintptr_t a, uint64_t b) {
    if (!cbev_on()) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; pthread_mutex_lock(&mu);
    g_cbev[g_ncbev++ % CBEVS] = (cbev_t){cmd, ev, a, b, dm_nvn_frame_count()}; pthread_mutex_unlock(&mu);
}
static void cbev_dump(const void *cmd) {   // newest last; reads the ring without its lock (diagnostic only)
    if (!cbev_on()) { LOG("[nvn] (set DM_NVN_CBLOG=1 for the command buffer's memory events)"); return; }
    uint64_t n = g_ncbev < CBEVS ? g_ncbev : CBEVS, idx[48]; int k = 0;
    for (uint64_t i = 0; i < n && k < 48; i++) { uint64_t j = (g_ncbev - 1 - i) % CBEVS; if (g_cbev[j].cmd == cmd) idx[k++] = j; }
    LOG("[nvn] command buffer %p, its last %d memory events (G grant addr len / g host segment / B begin / E end handle cur / U used / F free / S size / C out-of-memory callback need):", cmd, k);
    for (int i = k - 1; i >= 0; i--) { const cbev_t *e = &g_cbev[idx[i]]; LOG("[nvn]   frame %llu %c %p %#llx", (unsigned long long)e->frame, e->ev, (void *)e->a, (unsigned long long)e->b); }
}
static hrec_t *g_hrec; static size_t g_hrec_cap, g_hrec_n; static int g_hrec_full;
typedef struct { uintptr_t lo, hi; uint64_t frame; } grant_t;
enum { GRANTS = 4096 };
static grant_t g_grants[GRANTS]; static uint64_t g_ngrants;
static struct { int state; pthread_mutex_t wmu; } g_hrec_rw = {0, PTHREAD_MUTEX_INITIALIZER};
static uint64_t g_hrec_ovw_gen;
enum { HREC_RW_W = 1 << 30 };
static inline void hrec_rw_pause(int *n) {
#if defined(__aarch64__)
    if (++*n < 64) { __asm__ volatile("yield"); return; }
#else
    if (++*n < 64) return;
#endif
    sched_yield();
}
static inline void hrec_rdlock(void) {
    for (int n = 0;;) {
        int s = __atomic_load_n(&g_hrec_rw.state, __ATOMIC_RELAXED);
        if (s & HREC_RW_W) { hrec_rw_pause(&n); continue; }
        if (__atomic_compare_exchange_n(&g_hrec_rw.state, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    }
}
static inline void hrec_rdunlock(void) { __atomic_fetch_sub(&g_hrec_rw.state, 1, __ATOMIC_RELEASE); }
static inline void hrec_wrlock(void) {
    pthread_mutex_lock(&g_hrec_rw.wmu);
    __atomic_fetch_or(&g_hrec_rw.state, HREC_RW_W, __ATOMIC_SEQ_CST);
    for (int n = 0; __atomic_load_n(&g_hrec_rw.state, __ATOMIC_ACQUIRE) != HREC_RW_W;) hrec_rw_pause(&n);
}
static inline void hrec_wrunlock(void) {
    __atomic_fetch_and(&g_hrec_rw.state, ~HREC_RW_W, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_hrec_rw.wmu);
}
static size_t hrec_slot(uintptr_t h) { size_t i = (size_t)((h >> 3) * 0x9E3779B97F4A7C15ull) & (g_hrec_cap - 1); while (g_hrec[i].h && g_hrec[i].h != h) i = (i + 1) & (g_hrec_cap - 1); return i; }
static void hrec_put(uintptr_t h, uint64_t frame, const void *cmd) {   // under hrec_wrlock
    if (!g_hrec_cap || (g_hrec_n + 1) * 2 > g_hrec_cap) {
        size_t nc = g_hrec_cap ? g_hrec_cap * 2 : 1u << 14;
        if (nc > (1u << 22)) { if (!g_hrec_full++) LOG("[RED] [nvn] handle table full (%zu handles): later handles are not checked at CALL", g_hrec_n); return; }
        hrec_t *old = g_hrec; size_t oc = g_hrec_cap; hrec_t *nt = calloc(nc, sizeof *nt); if (!nt) return;
        g_hrec = nt; g_hrec_cap = nc; for (size_t i = 0; i < oc; i++) if (old[i].h) g_hrec[hrec_slot(old[i].h)] = old[i];
        free(old);
    }
    size_t i = hrec_slot(h);
    op_hdr nh; memcpy(&nh, (const void *)h, sizeof nh);
    const uint32_t nhead = hrec_head_len(h, &nh);
    if (!g_hrec[i].h) {
        g_hrec_n++;
    } else if (g_hrec[i].hdr.op != nh.op || g_hrec[i].hdr.size != nh.size || g_hrec[i].nhead != nhead || memcmp(g_hrec[i].head, (const void *)h, nhead)) {
        __atomic_fetch_add(&g_hrec_ovw_gen, 1, __ATOMIC_RELEASE);
    }
    g_hrec[i].h = h;
    g_hrec[i].hdr = nh;
    g_hrec[i].frame = frame;
    g_hrec[i].cmd = cmd;
    g_hrec[i].nhead = nhead;
    memcpy(g_hrec[i].head, (const void *)h, nhead);
}
static void grant_note(uintptr_t lo, uintptr_t hi) {
    hrec_wrlock(); g_grants[g_ngrants++ % GRANTS] = (grant_t){lo, hi, dm_nvn_frame_count()}; hrec_wrunlock();
}
int dm_nvn_jump_ok(const void *t) {
    if (!t || ((uintptr_t)t & 7)) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) LOG("[RED] [nvn] jumpchk: a record list's JUMP goes to %p, which is no record list: the list ends there (#%d)", t, atomic_load(&n));
        return 0;
    }
    static _Thread_local uintptr_t jok_pg[64];
    const uintptr_t pg = (uintptr_t)t & ~(uintptr_t)4095;
    const unsigned slot = (unsigned)(((pg >> 12) * 2654435761u) >> 26) & 63u;
    if (jok_pg[slot] == pg && (((uintptr_t)t + 7) & ~(uintptr_t)4095) == pg) return 1;
    uint64_t v; vm_size_t got = 0;
    if (vm_read_overwrite(mach_task_self(), (vm_address_t)t, 8, (vm_address_t)&v, &got) == KERN_SUCCESS && got == 8) {
        if ((((uintptr_t)t + 7) & ~(uintptr_t)4095) == pg) jok_pg[slot] = pg;
        return 1;
    }
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) LOG("[RED] [nvn] jumpchk: a record list's JUMP goes to %p, which is no record list: the list ends there (#%d)", t, atomic_load(&n));
    return 0;
}
// 1: follow the CALL. 0: the handle's bytes changed since it was recorded: logged, and the CALL is skipped. A handle the table does not hold is followed (only the record checks guard it)
int dm_nvn_call_check(const void *hp) {
    uintptr_t h = (uintptr_t)hp; if (!h) return 0;
    static _Thread_local struct { uintptr_t h; op_hdr hdr; uint64_t gen; uint32_t nhead; uint8_t head[HREC_HEAD]; } tl_cc[2048];
    const uint64_t gen = __atomic_load_n(&g_hrec_ovw_gen, __ATOMIC_ACQUIRE);
    const unsigned cs = (unsigned)(((h >> 3) * 0x9E3779B97F4A7C15ull) >> 53) & 2047u;
    if (tl_cc[cs].h == h && tl_cc[cs].gen == gen) {
        op_hdr now; memcpy(&now, hp, sizeof now);
        if (now.op == tl_cc[cs].hdr.op && now.size == tl_cc[cs].hdr.size && !memcmp(hp, tl_cc[cs].head, tl_cc[cs].nhead)) return 1;
    }
    hrec_rdlock();
    hrec_t r = {0}; if (g_hrec_cap) { size_t i = hrec_slot(h); if (g_hrec[i].h == h) r = g_hrec[i]; }
    if (!r.h) { hrec_rdunlock(); static uint64_t unk; if (!unk++ || unk % 10000 == 0) LOG("[RED] [nvn] CALL of a handle EndRecording never gave out: %p (%llu so far)", hp, (unsigned long long)unk); return 1; }
    op_hdr now; memcpy(&now, hp, sizeof now);
    if (now.op == r.hdr.op && now.size == r.hdr.size && !memcmp(hp, r.head, r.nhead)) {
        const uint64_t g2 = __atomic_load_n(&g_hrec_ovw_gen, __ATOMIC_RELAXED);
        hrec_rdunlock();
        tl_cc[cs].h = h;
        tl_cc[cs].hdr = r.hdr;
        tl_cc[cs].gen = g2;
        tl_cc[cs].nhead = r.nhead;
        memcpy(tl_cc[cs].head, r.head, r.nhead);
        return 1;
    }
    // changed: the newest grant since the recording that covers the handle, if any
    uint64_t gf = 0; uintptr_t glo = 0, ghi = 0; uint64_t n = g_ngrants < GRANTS ? g_ngrants : GRANTS;
    for (uint64_t k = 0; k < n; k++) { const grant_t *g = &g_grants[(g_ngrants - 1 - k) % GRANTS]; if (g->frame < r.frame) break; if (h >= g->lo && h < g->hi) { gf = g->frame; glo = g->lo; ghi = g->hi; break; } }
    hrec_rdunlock();
    static uint64_t bad; if (++bad <= 16 || bad % 1000 == 0)
        LOG("[RED] [nvn] CALL skipped: handle %p recorded at frame %llu with op %u size %u, now op %u size %u (frame %llu); %s %p..%p at frame %llu (%llu so far)", hp, (unsigned long long)r.frame, r.hdr.op, r.hdr.size, now.op, now.size,
            (unsigned long long)dm_nvn_frame_count(), gf ? "the game gave its memory out again:" : "no grant covering it since (overwritten by something else), last grant", (void *)(gf ? glo : g_grants[(g_ngrants - 1) % GRANTS].lo), (void *)(gf ? ghi : g_grants[(g_ngrants - 1) % GRANTS].hi),
            (unsigned long long)(gf ? gf : g_grants[(g_ngrants - 1) % GRANTS].frame), (unsigned long long)bad);
    if (bad <= 4) cbev_dump(r.cmd);
    if (bad <= 16 || bad % 1000 == 0) hostseg_describe(h, r.cmd, "skipped handle");
    return 0;
}
static void grant_describe(const char *what, uintptr_t a) {
    hrec_rdlock();
    const uint64_t n = g_ngrants < GRANTS ? g_ngrants : GRANTS;
    grant_t g = {0};
    for (uint64_t k = 0; k < n && !g.hi; k++) {
        const grant_t *e = &g_grants[(g_ngrants - 1 - k) % GRANTS];
        if (a >= e->lo && a < e->hi) g = *e;
    }
    hrec_rdunlock();
    if (g.hi) LOG("[nvn] hostseg: %s %p: the game last gave out %p..%p at frame %llu (now %llu)", what, (void *)a, (void *)g.lo, (void *)g.hi, (unsigned long long)g.frame, (unsigned long long)dm_nvn_frame_count());
    else LOG("[nvn] hostseg: %s %p: in none of the last %llu grants", what, (void *)a, (unsigned long long)n);
}
void dm_nvn_bad_record_where(const void *at, const void *jump_from, const void *jump_to) {
    const void *cmd = hostseg_describe((uintptr_t)at, NULL, "bad record");
    if (!cmd) grant_describe("bad record", (uintptr_t)at);
    if (jump_to && jump_to != at && !hostseg_describe((uintptr_t)jump_to, NULL, "last jump target")) grant_describe("last jump target", (uintptr_t)jump_to);
    const void *from_cmd = jump_from ? hostseg_describe((uintptr_t)jump_from, NULL, "last jump source") : NULL;
    if (jump_from && !from_cmd) grant_describe("last jump source", (uintptr_t)jump_from);
    if (cmd) cbev_dump(cmd);
    else if (from_cmd) cbev_dump(from_cmd);
}
#endif
#if defined(DM_SNAPRYU)
// s55 (lane A): the game's command memory callback, deferred to SnapRYU's H gate (nvnh_set_defer_call).
typedef struct { const void *cmd; uint64_t used, free; } s55_pend_t;
enum { S55_PEND = 32 };
static s55_pend_t g_s55[S55_PEND]; static _Atomic int g_s55_n; static unsigned g_s55_next;
static pthread_mutex_t g_s55_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_s55_owed, g_s55_answered, g_s55_refused;
static int s55_lookup(const void *cmd, uint64_t *used, uint64_t *free_) {   // 1: a callback is owed for cmd (its numbers in *used / *free_)
    if (!atomic_load_explicit(&g_s55_n, memory_order_relaxed)) return 0;
    int hit = 0; pthread_mutex_lock(&g_s55_mu);
    for (int i = 0; i < S55_PEND; i++) if (g_s55[i].cmd == cmd) { if (used) *used = g_s55[i].used; if (free_) *free_ = g_s55[i].free; hit = 1; break; }
    pthread_mutex_unlock(&g_s55_mu); return hit;
}
static int s55_clear(const void *cmd, const void *mem, size_t n) {   // the game added command memory to cmd: what was owed is answered (1: a callback was owed)
    if (!atomic_load(&g_s55_n)) return 0;
    int hit = 0; pthread_mutex_lock(&g_s55_mu);
    for (int i = 0; i < S55_PEND; i++) if (g_s55[i].cmd == cmd) { g_s55[i].cmd = NULL; atomic_fetch_sub(&g_s55_n, 1); hit = 1; }
    pthread_mutex_unlock(&g_s55_mu);
    if (!hit) return 0;
    uint64_t k = atomic_fetch_add(&g_s55_answered, 1) + 1;
    if (k <= 8 || k % 256 == 0) LOG("[nvn] s55: the game's callback added command memory (#%llu, cmd %p, %p length %#zx)", (unsigned long long)k, cmd, mem, n);
    return 1;
}
static int s55_defer(cmd_t *o, size_t need) {   // ask the gate to run the game's callback when this call returns
    nvnh_defer_fn f = atomic_load(&g_nvnh_defer);
    if (!f || !o->cb) return 0;
    if (f((void *)o->cb, o, NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY, need, o->cb_data)) return 1;
    uint64_t k = atomic_fetch_add(&g_s55_refused, 1) + 1;
    if (k <= 4 || k % 1024 == 0) LOG("[nvn] s55: the gate refused to run the game's command memory callback (#%llu, cmd %p, need %zu): host-lent segment only", (unsigned long long)k, (void *)o, need);
    return 0;
}
static void s55_note(const cmd_t *o, size_t need, uint64_t used, uint64_t free_) {   // the callback is owed for o
    pthread_mutex_lock(&g_s55_mu);
    int slot = -1;
    for (int i = 0; i < S55_PEND && slot < 0; i++) if (g_s55[i].cmd == o) slot = i;
    for (int i = 0; i < S55_PEND && slot < 0; i++) if (!g_s55[i].cmd) { slot = i; atomic_fetch_add(&g_s55_n, 1); }
    if (slot < 0) slot = (int)(g_s55_next++ % S55_PEND);   // full: a callback that never added memory gives way
    g_s55[slot] = (s55_pend_t){ o, used, free_ };
    pthread_mutex_unlock(&g_s55_mu);
    uint64_t k = atomic_fetch_add(&g_s55_owed, 1) + 1;
    if (k <= 8 || k % 256 == 0) {
        pthread_mutex_lock(&g_hostseg_mu); int ns = g_nhostseg, busy = 0; uint64_t bytes = g_hostseg_bytes;
        for (int i = 0; i < g_nhostseg; i++) busy += g_hostseg[i].busy != 0;
        pthread_mutex_unlock(&g_hostseg_mu);
        LOG("[nvn] s55: the game's command memory callback is owed (#%llu, cmd %p, need %zu; guest used %llu, free %llu): it runs when the gate returns. Answered so far %llu, refused %llu; host-lent pool %d segments, %d in use, %llu KB",
            (unsigned long long)k, (const void *)o, need, (unsigned long long)used, (unsigned long long)free_, (unsigned long long)atomic_load(&g_s55_answered),
            (unsigned long long)atomic_load(&g_s55_refused), ns, busy, (unsigned long long)(bytes >> 10));
    }
}
#endif
// f1: host-lent segments by cause: busy count / KB, how many of them have no guest range (never reclaimed), free segments, and the s55 counters
static void hostseg_report(const char *when) {
    static const char *const nm[HS_N] = {"?", "owed", "refused", "no-callback", "empty-pool"};
    int busy[HS_N] = {0}, org0[HS_N] = {0}, nfree = 0; uint64_t kb[HS_N] = {0}, freekb = 0;
    pthread_mutex_lock(&g_hostseg_mu);
    int ns = g_nhostseg; uint64_t total = g_hostseg_bytes;
    for (int i = 0; i < g_nhostseg; i++) {
        const hostseg_t *s = &g_hostseg[i]; int w = s->why > 0 && s->why < HS_N ? s->why : 0;
        if (!s->busy) { nfree++; freekb += s->n >> 10; continue; }
        busy[w]++; kb[w] += s->n >> 10; if (!s->org_lo && !s->org_hi) org0[w]++;
    }
    pthread_mutex_unlock(&g_hostseg_mu);
    char b[512]; int k = 0;
    for (int w = 1; w < HS_N; w++) k += snprintf(b + k, sizeof b - (size_t)k, "%s%s %d busy %llu KB (%d without a guest range)", w > 1 ? ", " : "", nm[w], busy[w], (unsigned long long)kb[w], org0[w]);
#if defined(DM_SNAPRYU)
    LOG("[nvn] f1 host-lent (%s, frame %llu): %d segments, %llu KB; %s; free %d, %llu KB; s55 owed %llu, answered %llu, refused %llu", when, (unsigned long long)dm_nvn_frame_count(), ns,
        (unsigned long long)(total >> 10), b, nfree, (unsigned long long)freekb, (unsigned long long)atomic_load(&g_s55_owed), (unsigned long long)atomic_load(&g_s55_answered), (unsigned long long)atomic_load(&g_s55_refused));
#else
    LOG("[nvn] f1 host-lent (%s, frame %llu): %d segments, %llu KB; %s; free %d, %llu KB", when, (unsigned long long)dm_nvn_frame_count(), ns, (unsigned long long)(total >> 10), b, nfree, (unsigned long long)freekb);
#endif
}
#if defined(DM_SNAPRYU)
// s55order: the record waits on the host while the callback is owed and goes into the game's new chunk at its AddCommandMemory. DM_S55_ORDER=0 off
enum { S55ST_CAP = 64u << 10 };
typedef struct { const cmd_t *cmd; uint8_t *buf; uint32_t n; } s55st_t;
static s55st_t g_s55st[S55_PEND];
static _Atomic int g_s55st_n;
static _Atomic uint64_t g_s55st_placed, g_s55st_hosted, g_s55st_bytes, g_s55st_nofit;
static _Thread_local int t_s55st_host;
static uint8_t *cmd_alloc_keep(cmd_t *o, uint32_t size, uint32_t keep);
static void usnp_moved(const void *old, void *moved);
static int s55st_on(void) {
    static int on = -1;
    if (on < 0) { on = dm_env_bool("DM_S55_ORDER", 1); LOG("[nvn] s55order: a record past the game's memory waits for its callback's memory: %s (DM_S55_ORDER)", on ? "on" : "off"); }
    return on;
}
static int s55fit_on(void) {
    static int on = -1;
    if (on < 0) { on = dm_env_bool("DM_S55_FIT", 1); LOG("[nvn] s55fit: a waiting record the game's new chunk cannot hold goes to a host-lent segment: %s (DM_S55_FIT)", on ? "on" : "off"); }
    return on;
}
static int s55st_pending(void) {
    int (*f)(void) = atomic_load(&g_nvnh_defer_pending);
    return f ? f() : 0;
}
static s55st_t *s55st_find(const cmd_t *o) {
    if (!atomic_load_explicit(&g_s55st_n, memory_order_relaxed)) return NULL;
    for (int i = 0; i < S55_PEND; i++) if (g_s55st[i].cmd == o) return &g_s55st[i];
    return NULL;
}
static s55st_t *s55st_open(const cmd_t *o) {
    s55st_t *s = s55st_find(o);
    if (s) return s;
    pthread_mutex_lock(&g_s55_mu);
    for (int i = 0; i < S55_PEND && !s; i++) if (!g_s55st[i].cmd) s = &g_s55st[i];
    if (s && !s->buf) s->buf = (uint8_t *)malloc(S55ST_CAP);
    if (s && s->buf) { s->cmd = o; s->n = 0; atomic_fetch_add(&g_s55st_n, 1); }
    else s = NULL;
    pthread_mutex_unlock(&g_s55_mu);
    return s;
}
static void s55st_close(s55st_t *s) {
    pthread_mutex_lock(&g_s55_mu);
    if (s->cmd) { s->cmd = NULL; s->n = 0; atomic_fetch_sub(&g_s55st_n, 1); }
    pthread_mutex_unlock(&g_s55_mu);
}
static uint8_t *s55st_put(s55st_t *s, uint32_t size, uint32_t keep) {
    if (s->n + 8 + size > S55ST_CAP) return NULL;
    uint8_t *e = s->buf + s->n;
    memcpy(e, &size, 4);
    memcpy(e + 4, &keep, 4);
    s->n += 8 + size;
    put_hdr(e + 8, 0, size);
    return e + 8;
}
static void s55st_flush(cmd_t *o, s55st_t *s, int host) {
    const uint32_t n = s->n; const uint8_t *const buf = s->buf;
    uint8_t *tmp = n ? (uint8_t *)malloc(n) : NULL;
    if (n && !tmp) LOG("[RED] s55order: no memory to move %u waiting bytes: they are lost", n);
    if (tmp) memcpy(tmp, s->buf, n);
    s55st_close(s);
    if (!tmp) return;
    const int was = t_s55st_host;
    t_s55st_host = host;
    int nofit = 0;
    uint64_t recs = 0;
    for (uint32_t at = 0; at + 8 <= n; ) {
        uint32_t size, keep;
        memcpy(&size, tmp + at, 4);
        memcpy(&keep, tmp + at + 4, 4);
        const uint32_t need = ((size + 7) & ~7u) + keep;
        // s55fit: games such as Pokemon Legends: Z-A / Arceus answer out-of-command-memory callbacks with 1 KB chunks, while a host record
        // with texture snapshots (e.g. SetRenderTargets = 1,416 bytes) never fits in 1 KB; re-deferring on flush looped ~19,700 callbacks
        // until the game's command pool ran out. Place oversized waiting records and those behind them into a host-lent segment instead.
        if (!t_s55st_host && s55fit_on() && (!o->cur || o->cur + need > o->end)) {
            t_s55st_host = 1;
            nofit = 1;
            const uint64_t f = atomic_fetch_add(&g_s55st_nofit, 1) + 1;
            if (f <= 4 || (f & (f - 1)) == 0)
                LOG("[nvn] s55fit: a waiting record of %u bytes (+%u reserve) does not fit the game's chunk (%lld bytes left): it and the rest go to a host-lent segment (cmd %p; %llu so far)",
                    size, keep, o->cur ? (long long)(o->end - o->cur) : -1LL, (const void *)o, (unsigned long long)f);
        }
        uint8_t *p = cmd_alloc_keep(o, size, keep);
        memcpy(p, tmp + at + 8, size);
        rec_moved(p, buf + at + 8, size);
        usnp_moved(buf + at + 16, p + 8);
        at += 8 + size;
        recs++;
    }
    t_s55st_host = was;
    free(tmp);
    const int to_host = host || nofit;
    const uint64_t k = atomic_fetch_add(to_host ? &g_s55st_hosted : &g_s55st_placed, 1) + 1;
    atomic_fetch_add(&g_s55st_bytes, n);
    if (k <= 4 || (k & (k - 1)) == 0)
        LOG("[nvn] s55order: %llu waiting record(s), %u bytes, went into %s (cmd %p; into the game's memory so far %llu, host-lent %llu, %llu bytes in all)", (unsigned long long)recs, n,
            host ? "a host-lent segment: the callback added no memory" : nofit ? "a host-lent segment: larger than the game's chunk" : "the memory the game's callback added", (const void *)o, (unsigned long long)atomic_load(&g_s55st_placed),
            (unsigned long long)atomic_load(&g_s55st_hosted), (unsigned long long)atomic_load(&g_s55st_bytes));
}
static void s55st_after_add(cmd_t *o) {
    s55st_t *s = s55st_find(o);
    if (s) s55st_flush(o, s, 0);
}
static void s55st_settle(cmd_t *o) {
    s55st_t *s = s55st_find(o);
    if (s) s55st_flush(o, s, 1);
}
#endif
NVN(nvnCommandBufferAddCommandMemory, void, NVNcommandBuffer *c, const NVNmemoryPool *p, ptrdiff_t off, size_t n) {
    const pool_t *pl = (const pool_t *)p;
#if defined(DM_SNAPRYU)
    const int s55_hit = s55_clear(c, pl ? (const void *)(pl->mem + off) : NULL, n);   // s55
#endif
#if DM_WINDOWS
    if (!pl || n < 64) cbev(c, 'g', 0, n);
#endif
    if (!pl || n < 64) { if (cs_on()) { pthread_mutex_lock(&g_cs_mu); g_cs.hostseg++; pthread_mutex_unlock(&g_cs_mu); } size_t sz = hostseg_size(CB(c), !pl, n); cmd_new_segment(CB(c), hostseg_take(CB(c), sz, HS_EMPTY), sz);
#if defined(DM_SNAPRYU)
        s55st_after_add(CB(c));   // s55order
#endif
        return; }
    if (!pl->mem) { LOG("[RED] AddCommandMemory: pool has no CPU storage"); return; }
    hostseg_release(CB(c), (uintptr_t)(pl->mem + off), (uintptr_t)(pl->mem + off + n));
    hostseg_home_grant(CB(c), (uintptr_t)(pl->mem + off), (uintptr_t)(pl->mem + off + n));
#if defined(DM_SNAPRYU)
    if (s55_hit) hostseg_tie(CB(c), (uintptr_t)(pl->mem + off), (uintptr_t)(pl->mem + off + n));   // combined1120
#endif
#if DM_WINDOWS
    grant_note((uintptr_t)(pl->mem + off), (uintptr_t)(pl->mem + off + n)); cbev(c, 'G', (uintptr_t)(pl->mem + off), n);
#endif
    if (cs_on()) { pthread_mutex_lock(&g_cs_mu); g_cs.grants++; g_cs.grant_bytes += n; if (!g_cs.grant_min || n < g_cs.grant_min) g_cs.grant_min = n; if (n > g_cs.grant_max) g_cs.grant_max = n; pthread_mutex_unlock(&g_cs_mu); }
    { static int cblog = -1; if (cblog < 0) cblog = getenv("DM_NVN_CBLOG") != NULL; static uint64_t ng; if (cblog && (++ng <= 60 || ng % 500 == 0)) LOG("[nvn] AddCommandMemory #%llu cmd=%p pool %p +%#lx length %#zx (recording %d)", (unsigned long long)ng, (void *)c, (const void *)pl, (long)off, n, CB(c)->recording); }
    cmd_new_segment(CB(c), pl->mem + off, n);
    CB(c)->used = 0;   // GetCommandMemoryUsed counts from the start of the memory the game last added, across recordings (see there)
#if defined(DM_SNAPRYU)
    s55st_after_add(CB(c));   // s55order
#endif
}
NVN(nvnCommandBufferAddControlMemory, void, NVNcommandBuffer *c, void *m, size_t n) {
    (void)m;
    CB(c)->ctl_size = n;   // The host's recordings contain no control-memory entries; the entire last block remains free.
}
// Get space for one record and keep `keep` bytes after it (OP_RESERVE, 0 for the END); if not enough, call back into the game per the NVN convention to add command memory
static uint8_t *cmd_alloc_keep(cmd_t *o, uint32_t size, uint32_t keep) {
    size = (size + 7) & ~7u;
#if defined(DM_SNAPRYU)
    {
        s55st_t *s = s55st_find(o);
        if (s && !t_s55st_host && s55st_pending()) { uint8_t *w = s55st_put(s, size, keep); if (w) return w; }
        if (s) s55st_flush(o, s, 1);
    }
#endif
    for (int tries = 0; !o->cur || o->cur + size + keep > o->end; tries++) {
        // The game's callback cannot supply enough (newer-SDK games hand out small chunks sized for real-device commands, or disable the callback and manage memory themselves): continue recording in a host segment instead of aborting
#if defined(DM_SNAPRYU)
        if (!o->cb || tries == 2 || !nvnh_guest_calls()) {
#else
        if (!o->cb || tries == 2) {
#endif
            static int once; if (!once++) LOG("[nvn] command memory: the game's callback did not add enough (cb=%p, need %u bytes), using a host-lent segment", (void *)o->cb, size + keep);
#if defined(DM_SNAPRYU)
            {   // s55: the record goes into a host-lent segment and the game's callback runs when the gate returns; Used / Free answer with the guest chunk until then
                int was_owed = s55_lookup(o, NULL, NULL);   // f1: a callback already owed for this command buffer (this call overflows again)
                int owed = t_s55st_host ? 0 : s55_defer(o, size + keep), jmp = o->recording == 1 && o->cur != NULL;   // cmd_new_segment's JUMP takes 16 guest bytes
                if (owed && !was_owed && keep && s55st_on()) {   // s55order: the record waits for the callback's memory; Used / Free answer with the guest chunk as it is
                    s55st_t *s = s55st_open(o);
                    uint8_t *w = s ? s55st_put(s, size, keep) : NULL;
                    if (w) { s55_note(o, size + keep, o->used, o->cur && o->end > o->cur ? (uint64_t)(o->end - o->cur) : 0); return w; }
                    if (s && !s->n) s55st_close(s);
                }
                uint8_t *gc = o->cur ? o->cur + (jmp ? 16 : 0) : NULL; uint64_t gu = o->used + (jmp ? 16 : 0), gf = gc && o->end > gc ? (uint64_t)(o->end - gc) : 0;
                // f1: the game's memory comes at the gate's return: a segment for the rest of this call, not a full one (DM_F1_OWEDSEG=0: full, as before)
                static int small = -1; if (small < 0) { const char *e = getenv("DM_F1_OWEDSEG"); small = !(e && *e == '0'); }
                size_t want = (size_t)size + keep, sz = (owed || was_owed) && small ? (want + 16 > HOSTSEG_OWED ? (want + 16 + 0xfff) & ~(size_t)0xfff : HOSTSEG_OWED) : hostseg_size(o, 0, want);
                cmd_new_segment(o, hostseg_take(o, sz, owed || was_owed ? HS_OWED : o->cb ? HS_REFUSED : HS_NOCB), sz);
                if (owed) s55_note(o, size + keep, gu, gf);
                break;
            }
#else
            size_t sz = hostseg_size(o, 0, size + keep); cmd_new_segment(o, hostseg_take(o, sz, o->cb ? HS_REFUSED : HS_NOCB), sz); break;
#endif
        }
        if (cs_on()) { pthread_mutex_lock(&g_cs_mu); g_cs.cbs++; pthread_mutex_unlock(&g_cs_mu); }
        { static int cblog = -1; if (cblog < 0) cblog = getenv("DM_NVN_CBLOG") != NULL; static uint64_t ncb;
          if (cblog && (++ncb <= 40 || ncb % 1000 == 0)) LOG("[nvn] command memory callback #%llu cmd=%p need %u (used in this segment %ld)", (unsigned long long)ncb, (void *)o, size + keep, o->cur && o->end ? (long)(o->cur - (o->end - 1)) : -1L); }
#if DM_WINDOWS
        cbev(o, 'C', (uintptr_t)o->cur, size + keep);
#endif
        o->cb((NVNcommandBuffer *)o, NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY, size + keep, o->cb_data);
    }
    if (cs_on()) { pthread_mutex_lock(&g_cs_mu); g_cs.bytes += size; g_cs.recs++; pthread_mutex_unlock(&g_cs_mu); }
    uint8_t *p = o->cur; o->cur += size; o->used += size; put_hdr(p, 0, size);
    if (o->recording == 2) { o->begin = p; o->recording = 1; }   // The recording's first record is its handle
    return p;
}
static uint8_t *cmd_alloc(cmd_t *o, uint32_t size) { return cmd_alloc_keep(o, size, OP_RESERVE); }
// A recording starts with its first command, as in NVN: no BEGIN record, so an empty recording takes only its END. Games size command memory by GetCommandMemoryUsed
// (nvn_obj.h draw_rec): Breath of the Wild sums one scratch recording per mesh and per shape and render pass into each model's prerecorded commands, and with an
// 8-byte BEGIN on each of several hundred recordings a model came out a 4 KB page over its resource size table entry
static void ubosnap_begun(const void *c); static void ubosnap_ended(const void *c, uint64_t h);   // ubosnap (below)
NVN(nvnCommandBufferBeginRecording, void, NVNcommandBuffer *c) {
    ubosnap_begun(c);   // ubosnap
    cmd_t *o = CB(c);
    if (o->recording) LOG("[RED] BeginRecording re-entered");
    o->begin = NULL;
    o->recording = 2;   // 2: recording, no command yet (cmd_alloc sets begin)
#if DM_WINDOWS
    cbev(o, 'B', (uintptr_t)o->cur, o->used);
#endif
}
NVN(nvnCommandBufferEndRecording, NVNcommandHandle, NVNcommandBuffer *c) {
    cmd_t *o = CB(c);
#if defined(DM_SNAPRYU)
    s55st_settle(o);   // s55order: place any waiting records before OP_END closes the recording
#endif
    uint8_t *p = cmd_alloc_keep(o, 8, 0); put_hdr(p, OP_END, 8);   // nothing follows: the END may take the segment's last bytes
    o->recording = 0;
    hostseg_home_end(o);
#if DM_WINDOWS
    if (o->begin) { hrec_wrlock(); hrec_put((uintptr_t)o->begin, dm_nvn_frame_count(), o); hrec_wrunlock(); }
    ubosnap_ended(c, (uint64_t)(uintptr_t)o->begin);   // ubosnap
    cbev(o, 'E', (uintptr_t)o->begin, (uint64_t)(uintptr_t)o->cur);
#endif
    return (NVNcommandHandle)o->begin;
}
NVN(nvnCommandBufferIsRecording, NVNboolean, const NVNcommandBuffer *c) { return ((const cmd_t *)c)->recording != 0; }
NVN(nvnCommandBufferCopyCommands, void, NVNcommandBuffer *c, int n, const NVNcommandHandle *h) {
    for (int i = 0; i < n; i++) { uint8_t *p = cmd_alloc(CB(c), 16); put_hdr(p, OP_CALL, 16); memcpy(p + 8, &h[i], 8); }
}
NVN(nvnCommandBufferSignalEvent, void, NVNcommandBuffer *c, const NVNevent *e, NVNeventSignalMode m, NVNeventSignalLocation loc, int flags, uint32_t v) {
    (void)loc; (void)flags;
    uint8_t *p = cmd_alloc(CB(c), 24); put_hdr(p, OP_SIGNAL_EVENT, 24);
    const ev_t *ev = (const ev_t *)e; volatile uint32_t *val = ev->val; uint32_t mm = m;
    memcpy(p + 8, &val, 8); memcpy(p + 16, &mm, 4); memcpy(p + 20, &v, 4);
}
// A fence recorded in a command buffer: the replay fences the sync with the submission that reaches this point (OP_FENCE_SYNC). Unreal Engine's NVN RHI fences its command buffers this way (Octopath Traveler 0); Pokémon Legends: Z-A fences once a frame this way and waits on it
NVN(nvnCommandBufferFenceSync, void, NVNcommandBuffer *c, NVNsync *s, NVNsyncCondition cond, int flags) {
    (void)cond; (void)flags;
    uint8_t *p = cmd_alloc(CB(c), 16); put_hdr(p, OP_FENCE_SYNC, 16); memcpy(p + 8, &s, 8);
}
NVN(nvnCommandBufferResetCounter, void, NVNcommandBuffer *c, NVNcounterType t) {
    uint8_t *p = cmd_alloc(CB(c), 16); put_hdr(p, OP_RESET_COUNTER, 16); uint64_t tt = t; memcpy(p + 8, &tt, 8);
}
NVN(nvnCommandBufferReportCounter, void, NVNcommandBuffer *c, NVNcounterType t, NVNbufferAddress a) {
    uint8_t *p = cmd_alloc(CB(c), 24); put_hdr(p, OP_REPORT_COUNTER, 24); uint64_t tt = t; memcpy(p + 8, &tt, 8); memcpy(p + 16, &a, 8);
}
NVN(nvnCommandBufferCopyBufferToBuffer, void, NVNcommandBuffer *c, NVNbufferAddress src, NVNbufferAddress dst, size_t n, int flags) {
    (void)flags;
    uint8_t *p = cmd_alloc(CB(c), 32); put_hdr(p, OP_COPY_B2B, 32); uint64_t nn = n;
    memcpy(p + 8, &src, 8); memcpy(p + 16, &dst, 8); memcpy(p + 24, &nn, 8);
}
// bak128 (12-07, log only): does the game send new data on the frames whose picture does not change (SnapRYU bak126 freeze lines)? Every uniform update
// adds an FNV-1a hash of its destination and data to the current present's sum (order-free, so any thread may record); at each present the sum is
// compared with the previous present's. Totals for SnapRYU (nvn_display.cpp, read through snapryu_g128): [0] presents, [1] uniform updates, [2] their
// bytes, [3] presents whose uniform data was the same as the present before (same sum and count), [4] presents with no uniform update, [5] the realtime
// step written at those presents (rt_step_tick), summed in microseconds. Hashing reads the data the game passes, which the update copies anyway
static uint64_t g128[6], g128_sum, g128_cnt;
void snapryu_g128(uint64_t out[6]);
void snapryu_g128(uint64_t out[6]) { for (int i = 0; i < 6; i++) out[i] = __atomic_load_n(&g128[i], __ATOMIC_RELAXED); }
static void g128_update(uint64_t dst, size_t n, const void *data) {
    if (!bak_diag_on()) return;
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 8; i++) { h ^= (dst >> (i * 8)) & 0xff; h *= 1099511628211ull; }
    const uint8_t *d = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) { h ^= d[i]; h *= 1099511628211ull; }
    __atomic_fetch_add(&g128_sum, h, __ATOMIC_RELAXED); __atomic_fetch_add(&g128_cnt, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g128[1], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&g128[2], (uint64_t)n, __ATOMIC_RELAXED);
}
static void g128_present(void) {   // the game's present thread
    if (!bak_diag_on()) return;
    static uint64_t last_sum, last_cnt; static int once;
    if (!once++) LOG("[nvn] bak128: uniform-update hash per present on (log only; SnapRYU prints it on its bak126 freeze lines)");
    const uint64_t sum = __atomic_exchange_n(&g128_sum, 0, __ATOMIC_RELAXED), cnt = __atomic_exchange_n(&g128_cnt, 0, __ATOMIC_RELAXED);
    if (!cnt) __atomic_fetch_add(&g128[4], 1, __ATOMIC_RELAXED);
    else if (sum == last_sum && cnt == last_cnt) __atomic_fetch_add(&g128[3], 1, __ATOMIC_RELAXED);
    last_sum = sum; last_cnt = cnt;
    __atomic_fetch_add(&g128[0], 1, __ATOMIC_RELAXED);
}
// uniform update: the data is copied into command memory at record time (NVN semantics: the caller may modify the original data after recording) and written into the buffer at submit
NVN(nvnCommandBufferUpdateUniformBuffer, void, NVNcommandBuffer *c, NVNbufferAddress buf, size_t bufsz, ptrdiff_t off, size_t n, const void *data) {
    (void)bufsz;
    uint32_t sz = (uint32_t)(24 + n);
    uint8_t *p = cmd_alloc(CB(c), sz); put_hdr(p, OP_UPDATE_UB, (sz + 7) & ~7u);
    uint64_t dst = buf + off, nn = n; memcpy(p + 8, &dst, 8); memcpy(p + 16, &nn, 8); memcpy(p + 24, data, n);
    g128_update(dst, n, p + 24);   // bak128 (log only)
}

// ---------- Render commands: parameters are recorded into command memory in the payload format of nvn_obj.h; for replay see nvn_mtl.m ----------
static void *rec(NVNcommandBuffer *c, uint32_t op, size_t payload) {
    uint32_t sz = (uint32_t)((8 + payload + 7) & ~(size_t)7);
    uint8_t *p = cmd_alloc(CB(c), sz); put_hdr(p, op, sz);
    memset(p + 8, 0, sz - 8);
    return p + 8;
}
#define REC(c, OP, T) ((T *)rec((c), (OP), sizeof(T)))
// Binding records with arrays are allocated by the actual count: prefix fields + n elements (the replay side reads only the first n). Previously they were recorded at fixed length for the maximum count (bind vertex buffers 272 bytes, bind textures / samplers 280 bytes,
// while there are usually only 1–2 in practice), and the empty tail took 40–50% of the command bytes per frame; the advanced stats page of the level 88 sorceress recorded 12.5 MB per frame, using up the game's own command memory pool (about 105 segments x 128 KB per frame)
#define RECN(c, OP, T, ARR, N) ((T *)rec((c), (OP), offsetof(T, ARR) + sizeof(((T *)0)->ARR[0]) * (size_t)(N)))
// Draws carry the indirect / multi-draw fields (ind onwards) only when they use them: a plain indexed draw record is 0x28 bytes instead of 0x40 (nvn_obj.h draw_rec)
static void rec_draw(NVNcommandBuffer *c, p_draw d) { size_t n = d.ind || d.mdi_cnt ? sizeof d : offsetof(p_draw, ind); memcpy(rec(c, OP_DRAW, n), &d, n); }
static void rec_draw_idx(NVNcommandBuffer *c, p_draw_idx d) { size_t n = d.ind || d.mdi_cnt ? sizeof d : offsetof(p_draw_idx, ind); memcpy(rec(c, OP_DRAW_IDX, n), &d, n); }
static void copy_view(view_t *dst, uint8_t *has, const NVNtextureView *v) { *has = v != NULL; if (v) *dst = *(const view_t *)v; }
// Records with textures snapshot the texture objects (0x80 bytes each, after the record struct) and replay reads the snapshots: an NVN command no longer depends on the API object once recorded, and the game may finalize, free or reuse it before submitting.
// Unity (Engage) does so when it changes scenes; only the object pointer used to be recorded, and replay read other data (a texture 1869367126 high, a Metal assertion abort).
#define SNAP_OFF(T) ((sizeof(T) + 7) & ~(size_t)7)
#define REC_SNAP(c, OP, T, K) ((T *)rec((c), (OP), SNAP_OFF(T) + (size_t)(K) * sizeof(tex_t)))
static const tex_t *tex_snap(void *rec_, size_t off, int k, const NVNtexture *t, uint64_t ra) {
    if (!t) return NULL;
    tex_t *s = (tex_t *)((uint8_t *)rec_ + off) + k;
    memcpy(s, t, sizeof *s);
    // The object is invalid at record time (Unity finalizes and re-initializes the same render target object between recording and submitting): keep the object pointer as before and read it at submit, when it is usually valid again; replay still checks the magic
    if (s->magic != MAGIC('T', 'E', 'X', 0)) {
        static int red;
        if (red++ < 4) {   // the first 4 log the call site and the start of the object, to tell what the game passed
            module_t *m = module_of((void *)ra); const uint64_t *q = (const uint64_t *)t;
            LOG("[RED] texture object invalid while recording (uninitialized or already finalized): %p index %d, call site %s+%#llx, object start %llx %llx %llx %llx %llx %llx; read again at submit", (const void *)t, k,
                m ? m->name : "?", m ? (unsigned long long)(ra - (uint64_t)m->base) : (unsigned long long)ra,
                (unsigned long long)q[0], (unsigned long long)q[1], (unsigned long long)q[2], (unsigned long long)q[3], (unsigned long long)q[4], (unsigned long long)q[5]);
        }
        return (const tex_t *)t;
    }
    return s;
}
NVN(nvnCommandBufferSetRenderTargets, void, NVNcommandBuffer *c, int n, const NVNtexture *const *ct, const NVNtextureView *const *cv,
    const NVNtexture *dt, const NVNtextureView *dv) {
    if (n < 0 || n > 8) { LOG("[RED] SetRenderTargets count %d", n); n = n < 0 ? 0 : 8; }
    p_set_rt *r = REC_SNAP(c, OP_SET_RT, p_set_rt, n + 1); r->n = n;
    for (int i = 0; i < n; i++) { r->color[i] = ct ? tex_snap(r, SNAP_OFF(p_set_rt), i, ct[i], (uint64_t)__builtin_return_address(0)) : NULL; copy_view(&r->cview[i], &r->has_cview[i], cv ? cv[i] : NULL); }
    r->depth = tex_snap(r, SNAP_OFF(p_set_rt), n, dt, (uint64_t)__builtin_return_address(0)); copy_view(&r->dview, &r->has_dview, dv);
    for (int i = 0; i < n; i++) if (r->color[i]) { mtl_pool_gpu_written(r->color[i]->pool); mtl_tex_gpu_range(r->color[i]); }
    if (r->depth) { mtl_pool_gpu_written(r->depth->pool); mtl_tex_gpu_range(r->depth); }
}
NVN(nvnCommandBufferClearColor, void, NVNcommandBuffer *c, int index, const float *rgba, int mask) {
    p_clear_color *r = REC(c, OP_CLEAR_COLOR, p_clear_color); r->index = index; r->mask = mask; memcpy(r->rgba, rgba, 16);
}
// Clears of integer targets (Paper Mario: The Thousand-Year Door): recorded as floats, which both replay paths convert to the attachment's integer type (the load action's MTLClearColor,
// clear_color_tri); exact up to 2^24 in magnitude, and 0xffffffff rounds to 2^32, which converts back to it
NVN(nvnCommandBufferClearColori, void, NVNcommandBuffer *c, int index, const int *rgba, int mask) {
    p_clear_color *r = REC(c, OP_CLEAR_COLOR, p_clear_color); r->index = index; r->mask = mask; for (int i = 0; i < 4; i++) r->rgba[i] = (float)rgba[i];
}
NVN(nvnCommandBufferClearColorui, void, NVNcommandBuffer *c, int index, const uint32_t *rgba, int mask) {
    p_clear_color *r = REC(c, OP_CLEAR_COLOR, p_clear_color); r->index = index; r->mask = mask; for (int i = 0; i < 4; i++) r->rgba[i] = (float)rgba[i];
}
NVN(nvnCommandBufferClearDepthStencil, void, NVNcommandBuffer *c, float depth, uint32_t dmask, int stencil, int smask) {
    p_clear_ds *r = REC(c, OP_CLEAR_DS, p_clear_ds); *r = (p_clear_ds){depth, (int)B(dmask), stencil, smask};
}
NVN(nvnCommandBufferSetViewports, void, NVNcommandBuffer *c, int first, int n, const float *v) {
    if (n < 0 || first + n > 16) { LOG("[RED] SetViewports first=%d n=%d", first, n); return; }
    p_viewports *r = REC(c, OP_VIEWPORTS, p_viewports); r->first = first; r->n = n;
    for (int i = 0; i < n; i++) memcpy(r->v[i], v + 4 * i, 16);
}
NVN(nvnCommandBufferSetScissor, void, NVNcommandBuffer *c, int x, int y, int w, int h) { *REC(c, OP_SCISSOR, p_scissor) = (p_scissor){x, y, w, h}; }
NVN(nvnCommandBufferSetDepthRange, void, NVNcommandBuffer *c, float n, float f) { *REC(c, OP_DEPTH_RANGE, p_depth_range) = (p_depth_range){n, f}; }
NVN(nvnCommandBufferBindProgram, void, NVNcommandBuffer *c, const NVNprogram *p, int stages) {
    *REC(c, OP_BIND_PROGRAM, p_bind_program) = (p_bind_program){(const prog_t *)p, stages};
}
static void bind_state(NVNcommandBuffer *c, int kind, const void *st, size_t n) { p_bind_state *r = rec(c, OP_BIND_STATE, offsetof(p_bind_state, bytes) + n); r->kind = kind; memcpy(r->bytes, st, n); }   // only the state's own bytes (nvn_obj.h p_bind_state)
NVN(nvnCommandBufferBindBlendState, void, NVNcommandBuffer *c, const NVNblendState *st) { bind_state(c, 0, st, sizeof(blend_st)); }
NVN(nvnCommandBufferBindColorState, void, NVNcommandBuffer *c, const NVNcolorState *st) { bind_state(c, 1, st, sizeof(color_st)); }
NVN(nvnCommandBufferBindChannelMaskState, void, NVNcommandBuffer *c, const NVNchannelMaskState *st) { bind_state(c, 2, st, sizeof(chmask_st)); }
NVN(nvnCommandBufferBindMultisampleState, void, NVNcommandBuffer *c, const NVNmultisampleState *st) { bind_state(c, 3, st, sizeof(ms_st)); }
NVN(nvnCommandBufferBindPolygonState, void, NVNcommandBuffer *c, const NVNpolygonState *st) { bind_state(c, 4, st, sizeof(poly_st)); }
NVN(nvnCommandBufferBindDepthStencilState, void, NVNcommandBuffer *c, const NVNdepthStencilState *st) { bind_state(c, 5, st, sizeof(ds_st)); }
NVN(nvnCommandBufferBindVertexAttribState, void, NVNcommandBuffer *c, int n, const NVNvertexAttribState *st) {
    // 32 on NVN2 (16 on NVN): Yoshi and the Mysterious Book's Unreal Engine 5.4 binds 17, the last on its own stream, and refusing the bind left the scene's draws without vertex layouts: a black scene
    if (n < 0 || n > 32) { LOG("[RED] BindVertexAttribState n=%d", n); return; }
    p_bind_vattr *r = RECN(c, OP_BIND_VATTR, p_bind_vattr, st, n); r->first = 0; r->n = n; memcpy(r->st, st, 4 * n);
}
NVN(nvnCommandBufferBindVertexStreamState, void, NVNcommandBuffer *c, int n, const NVNvertexStreamState *st) {
    if (n < 0 || n > 16) { LOG("[RED] BindVertexStreamState n=%d", n); return; }
    p_bind_vstream *r = RECN(c, OP_BIND_VSTREAM, p_bind_vstream, st, n); r->first = 0; r->n = n; memcpy(r->st, st, 8 * n);
}
NVN(nvnCommandBufferBindVertexBuffers, void, NVNcommandBuffer *c, int first, int n, const NVNbufferRange *rg) {
    // NVN has 16 streams. Mario Tennis Fever clears 32 before each model (first = 16 to 31 with a null range, thousands of times a run): nothing can read those, so only a real range past the limit is wrong
    if (first >= 16 && n == 1 && !rg[0].address && !rg[0].size) return;
    if (n < 0 || first + n > 16) { static int red; if (red++ < 8) LOG("[RED] BindVertexBuffers first=%d n=%d", first, n); return; }
    if (n == 1 && (unsigned)first < 16 && rg[0].size <= UINT32_MAX) {
        *REC(c, OP_BIND_VBUF1, p_bind_vbuf1) = (p_bind_vbuf1){(uint32_t)first, (uint32_t)rg[0].size, rg[0].address}; return;
    }
    p_bind_vbuf *r = RECN(c, OP_BIND_VBUF, p_bind_vbuf, r, n); r->first = first; r->n = n; memcpy(r->r, rg, sizeof *rg * n);
}
// NVN2's task and mesh stages (6, 7) keep their bindings in the tessellation stages' places (3, 4): a program has mesh shaders or tessellation, never both, and the replay keeps six stages
static inline NVNshaderStage st_host(NVNshaderStage st) { return (unsigned)st == 6 ? 3 : (unsigned)st == 7 ? 4 : st; }
// ubosnap (Ocarina of Time uniform buffer submit-time snapshots, DM_VK_UBO_SNAP=0 off)
typedef struct { uint32_t magic, stage, index, pad; uint64_t ref; } p_ubo_snap;
enum { USNP_MAGIC = 0x504e5355u, USNP_CBS = 512, USNP_SEEN = 1 << 14, USNP_HS = 4096 };
static const uint64_t USNP_RING = 64ull << 20, USNP_CAP = 32ull << 20;
static uint8_t *g_usnp_ring; static uint64_t g_usnp_head, g_usnp_seq; static pthread_mutex_t g_usnp_mu = PTHREAD_MUTEX_INITIALIZER;
typedef struct { p_ubo_snap *m; uint64_t a, n; } usnp_ent;
static struct { const void *c; uint64_t h; int n, cap; usnp_ent *e; } g_usnp_cb[USNP_CBS]; static int g_usnp_ncb;
static uint64_t g_usnp_drop, g_usnp_taken, g_usnp_bytes, g_usnp_capped, g_usnp_subs, g_usnp_ns, g_usnp_marks;
typedef struct { uint64_t seq, a, n; uint32_t state, pad; } usnp_hdr;
static int ubosnap_on(void) {
    static int v = -1;
    if (v < 0) {
        int nvnh_oot_upscale_standin(void);
        v = dm_env_bool("DM_VK_UBO_SNAP", 1) && nvnh_oot_upscale_standin();
        if (nvnh_oot_upscale_standin()) LOG("[nvn] ubosnap: every uniform buffer taken at each submit for the replay %s (DM_VK_UBO_SNAP)", v ? "on" : "off");
    }
    return v;
}
static int usnp_cb_find(const void *c, int make) {   // under g_usnp_mu
    for (int k = 0; k < g_usnp_ncb; k++) if (g_usnp_cb[k].c == c) return k;
    if (!make || g_usnp_ncb == USNP_CBS) return -1;
    g_usnp_cb[g_usnp_ncb].c = c; g_usnp_cb[g_usnp_ncb].h = 0; g_usnp_cb[g_usnp_ncb].n = 0; return g_usnp_ncb++;
}
static void ubosnap_mark(NVNcommandBuffer *c, int st, int i, uint64_t a, uint64_t n) {
    p_ubo_snap *m = REC(c, OP_BEGIN, p_ubo_snap); *m = (p_ubo_snap){USNP_MAGIC, (uint32_t)st, (uint32_t)i, 0, 0};
    pthread_mutex_lock(&g_usnp_mu);
    const int k = usnp_cb_find(c, 1);
    if (k >= 0 && g_usnp_cb[k].n == g_usnp_cb[k].cap) { const int nc = g_usnp_cb[k].cap ? 2 * g_usnp_cb[k].cap : 256; void *p = realloc(g_usnp_cb[k].e, sizeof(usnp_ent) * (size_t)nc); if (p) { g_usnp_cb[k].e = p; g_usnp_cb[k].cap = nc; } }
    if (k >= 0 && g_usnp_cb[k].n < g_usnp_cb[k].cap) { g_usnp_cb[k].e[g_usnp_cb[k].n++] = (usnp_ent){m, a, n}; g_usnp_marks++; } else g_usnp_drop++;
    pthread_mutex_unlock(&g_usnp_mu);
}
static struct { uint64_t h, used; int n; usnp_ent *e; } g_usnp_h[USNP_HS]; static int g_usnp_hn;
static uint64_t g_usnp_clock, g_usnp_unknown, g_usnp_handles;
#if defined(DM_SNAPRYU)
// Called with g_usnp_mu held. Links store slot+1 (zero = empty).
// The tree has the original eviction order: least used timestamp, then
// lowest slot index. The markers and the snapshot bytes stay in g_usnp_h.
extern int nvnh_oot_gpu_active(void);
enum { OOT_US_BUCKETS = USNP_HS * 2 };
_Static_assert((USNP_HS & (USNP_HS - 1)) == 0 && USNP_HS < UINT16_MAX, "snapshot index bounds");
static struct {
    uint16_t head[OOT_US_BUCKETS], next[USNP_HS], winner[2 * USNP_HS];
    int valid;
} oot_us;

static unsigned oot_us_bucket(uint64_t h) {
    return (unsigned)(((h >> 3) * UINT64_C(0x9e3779b97f4a7c15)) >> 51) & (OOT_US_BUCKETS - 1);
}
static void oot_us_touch(int j) {
    unsigned i = USNP_HS + (unsigned)j;
    oot_us.winner[i] = (uint16_t)(j + 1);
    while ((i >>= 1) != 0) {
        const unsigned x = oot_us.winner[i * 2], y = oot_us.winner[i * 2 + 1];
        oot_us.winner[i] = (uint16_t)(!y || (x && g_usnp_h[x-1].used <= g_usnp_h[y-1].used) ? x : y);
    }
}
static void oot_us_link(int j) {
    const unsigned b = oot_us_bucket(g_usnp_h[j].h);
    oot_us.next[j] = oot_us.head[b];
    oot_us.head[b] = (uint16_t)(j + 1);
    oot_us_touch(j);
}
static void oot_us_unlink(int j) {
    uint16_t *p = &oot_us.head[oot_us_bucket(g_usnp_h[j].h)];
    while (*p && *p != j + 1) p = &oot_us.next[*p - 1];
    if (*p) *p = oot_us.next[j];
}
static int oot_us_find(uint64_t h) {
    for (int i = oot_us.head[oot_us_bucket(h)]; i; i = oot_us.next[i-1])
        if (g_usnp_h[i-1].h == h) return i-1;
    return -1;
}
static int oot_us_enable(void) {
    if (!nvnh_oot_gpu_active()) { oot_us.valid = 0; return 0; }
    if (!oot_us.valid) {
        memset(&oot_us, 0, sizeof oot_us);
        for (int i = 0; i < g_usnp_hn; ++i) oot_us_link(i);
        oot_us.valid = 1;
    }
    return 1;
}
#endif
static int usnp_h_slot(void) {   // under g_usnp_mu
    if (g_usnp_hn < USNP_HS) return g_usnp_hn++;
    int best = 0;
    for (int i = 1; i < USNP_HS; i++) if (g_usnp_h[i].used < g_usnp_h[best].used) best = i;
    return best;
}
static int usnp_h_find(uint64_t h) {   // under g_usnp_mu
    for (int k = 0; k < g_usnp_hn; k++) if (g_usnp_h[k].h == h) return k;
    return -1;
}
static void usnp_moved(const void *old, void *moved) {
    const p_ubo_snap *m = moved;
    if (((const op_hdr *)moved - 1)->op != OP_BEGIN || m->magic != USNP_MAGIC) return;
    pthread_mutex_lock(&g_usnp_mu);
    int found = 0;
    for (int k = 0; k < g_usnp_ncb && !found; k++)
        for (int i = 0; i < g_usnp_cb[k].n; i++) if (g_usnp_cb[k].e[i].m == old) { g_usnp_cb[k].e[i].m = (p_ubo_snap *)moved; found = 1; break; }
    pthread_mutex_unlock(&g_usnp_mu);
    static _Atomic uint64_t n_moved, n_lost;
    const uint64_t k = atomic_fetch_add(found ? &n_moved : &n_lost, 1) + 1;
    if (k <= 4 || (k & (k - 1)) == 0) LOG("[nvn] usnpmove: a ubosnap marker moved by s55order %s (%llu so far)", found ? "follows to its place" : "[RED] was not registered", (unsigned long long)k);
}
static void ubosnap_begun(const void *c) {
    if (!g_usnp_ncb) return;
    pthread_mutex_lock(&g_usnp_mu); const int k = usnp_cb_find(c, 0); if (k >= 0) { g_usnp_cb[k].n = 0; g_usnp_cb[k].h = 0; } pthread_mutex_unlock(&g_usnp_mu);
}
static void ubosnap_ended(const void *c, uint64_t h) {
    if (!g_usnp_ncb || !h) return;
    pthread_mutex_lock(&g_usnp_mu);
    const int k = usnp_cb_find(c, 0);
    if (k >= 0) {
        int j;
#if defined(DM_SNAPRYU)
        const int indexed = oot_us_enable();
        if (indexed) {
            j = oot_us_find(h);
            if (j >= 0) oot_us_unlink(j);
            else if (g_usnp_hn < USNP_HS) j = g_usnp_hn++;
            else { j = oot_us.winner[1] - 1; oot_us_unlink(j); }
        } else
#endif
        {
            j = usnp_h_find(h);
            if (j < 0) j = usnp_h_slot();
        }
        g_usnp_h[j].used = g_usnp_clock;
        free(g_usnp_h[j].e); g_usnp_h[j].h = h; g_usnp_h[j].n = g_usnp_cb[k].n; g_usnp_h[j].e = NULL;
        if (g_usnp_cb[k].n) { g_usnp_h[j].e = malloc(sizeof(usnp_ent) * (size_t)g_usnp_cb[k].n); if (g_usnp_h[j].e) memcpy(g_usnp_h[j].e, g_usnp_cb[k].e, sizeof(usnp_ent) * (size_t)g_usnp_cb[k].n); else g_usnp_h[j].n = 0; }
#if defined(DM_SNAPRYU)
        if (indexed) oot_us_link(j);
#endif
        g_usnp_cb[k].n = 0; g_usnp_cb[k].h = h;
    }
    pthread_mutex_unlock(&g_usnp_mu);
}
static void ubosnap_take(int nh, const NVNcommandHandle *hs) {
    if (!g_usnp_ncb || nh <= 0) return;
    const uint64_t t0 = now_ns();
    pthread_mutex_lock(&g_usnp_mu);
    if (!g_usnp_ring) g_usnp_ring = malloc(USNP_RING);
    static struct { uint64_t a, n, ref, gen; } seen[USNP_SEEN]; static uint64_t gen; gen++;
    uint64_t bytes = 0;
#if defined(DM_SNAPRYU)
    const int indexed = oot_us_enable();
#endif
    for (int j = 0; j < nh && g_usnp_ring; j++) {
#if defined(DM_SNAPRYU)
        const int k = indexed ? oot_us_find((uint64_t)hs[j]) : usnp_h_find((uint64_t)hs[j]);
#else
        const int k = usnp_h_find((uint64_t)hs[j]);
#endif
        g_usnp_handles++;
        if (k < 0) { g_usnp_unknown++; continue; }
        g_usnp_h[k].used = ++g_usnp_clock;
#if defined(DM_SNAPRYU)
        if (indexed) oot_us_touch(k);
#endif
        for (int q = 0; q < g_usnp_h[k].n; q++) {
            const uint64_t a = g_usnp_h[k].e[q].a, n = g_usnp_h[k].e[q].n; uint64_t ref = 0;
            uint32_t s = (uint32_t)((((a >> 4) ^ (n * 0x9E3779B97F4A7C15ull)) * 0x9E3779B97F4A7C15ull) >> 50) & (USNP_SEEN - 1);
            for (int probe = 0; probe < 64; probe++, s = (s + 1) & (USNP_SEEN - 1)) { if (seen[s].gen != gen) break; if (seen[s].a == a && seen[s].n == n) { ref = seen[s].ref; break; } }
            if (!ref) {
                if (bytes + n > USNP_CAP) { g_usnp_capped++; p_ubo_snap *m = g_usnp_h[k].e[q].m; if (m->magic == USNP_MAGIC) __atomic_store_n(&m->ref, 0, __ATOMIC_RELEASE); continue; }
                const uint64_t need = (sizeof(usnp_hdr) + n + 15) & ~15ull;
                if (g_usnp_head + need > USNP_RING) g_usnp_head = 0;
                usnp_hdr *h = (usnp_hdr *)(g_usnp_ring + g_usnp_head); const uint64_t seq = ++g_usnp_seq;
                __atomic_store_n(&h->seq, 0, __ATOMIC_RELEASE);
                memcpy(h + 1, (const void *)(uintptr_t)a, n); h->a = a; h->n = n; h->state = 0; __atomic_store_n(&h->seq, seq, __ATOMIC_RELEASE);
                ref = (g_usnp_head + 1) | (seq << 32); g_usnp_head += need; g_usnp_taken++; bytes += n;
                if (seen[s].gen != gen) { seen[s].gen = gen; seen[s].a = a; seen[s].n = n; seen[s].ref = ref; }
            }
            p_ubo_snap *m = g_usnp_h[k].e[q].m;
            if (m->magic == USNP_MAGIC && m->stage < 6 && m->index < 16) __atomic_store_n(&m->ref, ref, __ATOMIC_RELEASE);
        }
    }
    g_usnp_bytes += bytes; g_usnp_ns += now_ns() - t0;
    if (!(++g_usnp_subs % 600)) { LOG("[nvn] ubosnap: last 600 submits: %llu buffers taken, %.1f MB (%.2f ms in all), %llu past the 32 MB cap, %llu marks, %llu not marked (no room); %llu handles submitted, %llu without markers (unknown handle; %d handles kept)",
        (unsigned long long)g_usnp_taken, g_usnp_bytes / 1048576.0, g_usnp_ns / 1e6, (unsigned long long)g_usnp_capped, (unsigned long long)g_usnp_marks, (unsigned long long)g_usnp_drop,
        (unsigned long long)g_usnp_handles, (unsigned long long)g_usnp_unknown, g_usnp_hn);
        g_usnp_taken = g_usnp_bytes = g_usnp_ns = g_usnp_capped = g_usnp_marks = g_usnp_drop = g_usnp_handles = g_usnp_unknown = 0; }
    pthread_mutex_unlock(&g_usnp_mu);
}
const uint8_t *nvn_ubosnap_get2(uint64_t ref, uint64_t a, uint64_t n, uint32_t **state) {
    if (!ref || !g_usnp_ring) return NULL;
    const uint64_t off = (ref & 0xffffffffull) - 1, seq = ref >> 32;
    if (off + sizeof(usnp_hdr) > USNP_RING) return NULL;
    usnp_hdr *h = (usnp_hdr *)(g_usnp_ring + off);
    if ((__atomic_load_n(&h->seq, __ATOMIC_ACQUIRE) & 0xffffffffull) != (seq & 0xffffffffull) || h->a != a || h->n < n) return NULL;
    if (state) *state = &h->state;
    return (const uint8_t *)(h + 1);
}
const uint8_t *nvn_ubosnap_get(uint64_t ref, uint64_t a, uint64_t n) { return nvn_ubosnap_get2(ref, a, n, NULL); }
static void ubo_watch(int st_game, int st, int i, NVNbufferAddress a, size_t n) {
    static int ws = -2, wi;
    if (ws == -2) {
        const char *e = getenv("SNAPRYU_UBO_WATCH");
        ws = -1;
        if (e) sscanf(e, "%d:%d", &ws, &wi);
    }
    if (ws < 0 || i != wi) return;
    static int said;
    if (said < 24) {
        said++;
        LOG("[nvn] ubowatch: uniform buffer index %d bound for stage %d (game's stage %d): %#llx +%zu%s", i, st, st_game, (unsigned long long)a, n, st == ws ? " (the watched stage)" : "");
    }
}
NVN(nvnCommandBufferBindUniformBuffer, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNbufferAddress a, size_t n) {
    const int st_game = (int)st;
    st = st_host(st);
    ubo_watch(st_game, (int)st, i, a, n);
    const int snap = (unsigned)st < 6 && (unsigned)i < 16 && n && n <= 65536 && a && ubosnap_on();
    if ((unsigned)st < 6 && (unsigned)i < 16 && n <= UINT32_MAX) {
        *REC(c, OP_BIND_UBO_SMALL, p_bind_ubo_small) = (p_bind_ubo_small){(uint16_t)st, (uint16_t)i, (uint32_t)n, a}; if (snap) ubosnap_mark(c, st, i, a, n); return;
    }
    *REC(c, OP_BIND_UBO, p_bind_buf) = (p_bind_buf){st, i, a, n};
}
NVN(nvnCommandBufferBindUniformBuffers, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNbufferRange *rg) { st = st_host(st);
    for (int i = 0; i < n; i++) h_nvnCommandBufferBindUniformBuffer(c, st, first + i, rg[i].address, rg[i].size);
}
static void ssbo_slot_check(int st, int i) {   // the replay keeps 16 storage buffer slots a stage (NVN's limit); a higher one is not bound
    if (i >= 16) { static int n; if (n++ < 8) LOG("[RED] storage buffer bound at slot %d of stage %d: the host keeps 16 a stage, the bind is dropped", i, st); }
}
NVN(nvnCommandBufferBindStorageBuffer, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNbufferAddress a, size_t n) { st = st_host(st);
    ssbo_slot_check(st, i);
    *REC(c, OP_BIND_SSBO, p_bind_buf) = (p_bind_buf){st, i, a, n};
}
static inline int sw2_host_ext_on(void) {
#if defined(DM_SNAPRYU)
    return nvnh_opt(NVNH_OPT_SW2_HOST_EXT);
#else
    return dm_sdk_ounce();
#endif
}
NVN(nvnCommandBufferBindStorageBuffers, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNbufferRange *rg) { st = st_host(st);
    for (int i = 0; i < n; i++) { ssbo_slot_check(st, first + i); *REC(c, OP_BIND_SSBO, p_bind_buf) = (p_bind_buf){st, first + i, rg[i].address, rg[i].size}; }
}
NVN_NOPROTO(nvnCommandBufferBindUniformBuffersDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNbufferRange *rg) {
    if (n <= 0 || !rg) return;
    if (!sw2_host_ext_on()) { h_nvnCommandBufferBindUniformBuffers(c, st, first, n, rg); return; }
    st = st_host(st);
    if ((unsigned)st >= 6 || first < 0 || first >= 16) return;
    if (first + n > 16) n = 16 - first;
    *REC(c, OP_BIND_UBO, p_bind_buf) = (p_bind_buf){st | BIND_BUF_DEFER, first | (n << 8), (uint64_t)(uintptr_t)rg, (uint64_t)n * sizeof(NVNbufferRange)};
}
NVN_NOPROTO(nvnCommandBufferBindStorageBuffersDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNbufferRange *rg) {
    if (n <= 0 || !rg) return;
    if (!sw2_host_ext_on()) { h_nvnCommandBufferBindStorageBuffers(c, st, first, n, rg); return; }
    st = st_host(st);
    for (int i = 0; i < n; i++) ssbo_slot_check(st, first + i);
    if ((unsigned)st >= 6 || first < 0 || first >= 16) return;
    if (first + n > 16) n = 16 - first;
    *REC(c, OP_BIND_SSBO, p_bind_buf) = (p_bind_buf){st | BIND_BUF_DEFER, first | (n << 8), (uint64_t)(uintptr_t)rg, (uint64_t)n * sizeof(NVNbufferRange)};
}
static p_bind_handles *bind_handles(NVNcommandBuffer *c, int op, int st, int first, int n, const uint64_t *h) {
    if (n < 0 || n > 32) { LOG("[RED] bind handle count %d", n); return NULL; }
    p_bind_handles *r = RECN(c, op, p_bind_handles, h, n); r->stage = st; r->first = first; r->n = n; r->defer = 0; r->src = 0;
    // The driver writes each handle into the c2 table as a 32-bit word (texture ID in bits 0-19, sampler ID in bits 20-31), so the GPU never sees the upper half of the 64-bit handle.
    // EA SPORTS FC 27 binds separate textures with bit 32 set (0x1000001d1): read whole, its sampler ID was 4096, beyond any pool, where the GPU reads sampler 0
    for (int i = 0; i < n; i++) r->h[i] = h ? (uint32_t)h[i] : 0;
    {   // this command buffer may have bound a pool other than the first: move its IDs to that pool's part of the table (handle: texture ID in bits 0-19, sampler ID from bit 20)
        int tb = CB(c)->tex_base, sb = CB(c)->samp_base;
        for (int i = 0; i < n && (tb || sb); i++) {
            uint64_t v = r->h[i], tid = v & 0xfffff, sid = v >> 20;
            if (op == OP_BIND_SAMP) { if (sid) r->h[i] = (sid + (uint64_t)sb) << 20; }
            else { if (tid) tid += (uint64_t)tb; if (sid && op == OP_BIND_TEX) sid += (uint64_t)sb; r->h[i] = tid | sid << 20; }
        }
    }
    return r;
}
// Image (writable texture): handle = texture pool index (GetImageHandle returns it as-is; RegisterImage writes the same table as RegisterTexture)
NVN(nvnCommandBufferBindImages, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNimageHandle *h) { st = st_host(st);
    bind_handles(c, OP_BIND_IMG, st, first, n, (const uint64_t *)h);
}
// Separate texture binds: on hardware they fill their own handle table (c2 0x168 + 8 slot), apart from BindTexture's, so they go to slots 128 + n (NVN_SEPTEX_SLOT0)
NVN(nvnCommandBufferBindSeparateTextures, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNseparateTextureHandle *h) { st = st_host(st);
    bind_handles(c, OP_BIND_TEX, st, NVN_SEPTEX_SLOT0 + first, n, (const uint64_t *)h);
}
NVN(nvnCommandBufferBindSeparateTexture, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNseparateTextureHandle h) { st = st_host(st); uint64_t v; memcpy(&v, &h, 8); bind_handles(c, OP_BIND_TEX, st, NVN_SEPTEX_SLOT0 + i, 1, &v); }   // single (Engage): as the plural version
NVN(nvnCommandBufferBindSeparateSamplers, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNseparateSamplerHandle *h) { st = st_host(st);
    bind_handles(c, OP_BIND_SAMP, st, first, n, (const uint64_t *)h);
}
NVN(nvnCommandBufferBindSeparateSampler, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNseparateSamplerHandle h) { st = st_host(st);
    bind_handles(c, OP_BIND_SAMP, st, i, 1, &h.value);
}
NVN_NOPROTO(nvnCommandBufferBindImagesDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNimageHandle *h) {
    if (n <= 0 || !h) return;
    if (!sw2_host_ext_on()) { h_nvnCommandBufferBindImages(c, st, first, n, h); return; }
    st = st_host(st);
    p_bind_handles *r = bind_handles(c, OP_BIND_IMG, st, first, n, (const uint64_t *)h);
    if (r) { r->defer = 2; r->src = (uint64_t)(uintptr_t)h; }
}
NVN_NOPROTO(nvnCommandBufferBindSeparateTexturesDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNseparateTextureHandle *h) {
    if (n <= 0 || !h) return;
    if (!sw2_host_ext_on()) { h_nvnCommandBufferBindSeparateTextures(c, st, first, n, h); return; }
    st = st_host(st);
    p_bind_handles *r = bind_handles(c, OP_BIND_TEX, st, NVN_SEPTEX_SLOT0 + first, n, (const uint64_t *)h);
    if (r) { r->defer = 2; r->src = (uint64_t)(uintptr_t)h; }
}
NVN_NOPROTO(nvnCommandBufferBindSeparateSamplersDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNseparateSamplerHandle *h) {
    if (n <= 0 || !h) return;
    if (!sw2_host_ext_on()) { h_nvnCommandBufferBindSeparateSamplers(c, st, first, n, h); return; }
    st = st_host(st);
    p_bind_handles *r = bind_handles(c, OP_BIND_SAMP, st, first, n, (const uint64_t *)h);
    if (r) { r->defer = 2; r->src = (uint64_t)(uintptr_t)h; }
}
NVN(nvnCommandBufferSetStencilValueMask, void, NVNcommandBuffer *c, NVNface f, int m) { *REC(c, OP_STENCIL, p_stencil) = (p_stencil){f, m, 0, 0, 0}; }
NVN(nvnCommandBufferSetStencilMask, void, NVNcommandBuffer *c, NVNface f, int m) { *REC(c, OP_STENCIL, p_stencil) = (p_stencil){f, 0, m, 0, 1}; }
NVN(nvnCommandBufferSetStencilRef, void, NVNcommandBuffer *c, NVNface f, int v) { *REC(c, OP_STENCIL, p_stencil) = (p_stencil){f, 0, 0, v, 2}; }
NVN(nvnCommandBufferSetPolygonOffsetClamp, void, NVNcommandBuffer *c, float fa, float un, float cl) {
    *REC(c, OP_POLY_OFFSET, p_poly_offset) = (p_poly_offset){fa, un, cl};
}
NVN(nvnCommandBufferDrawArrays, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, int first, int n) { rec_draw(c, (p_draw){pr, first, n, 1, 0, 0}); }
// Indirect: the {count, instances, first, base instance} record at ind is usually written by the GPU earlier in the frame (Hyrule Warriors: Age of Calamity's first battle), so the replay
// issues a Metal indirect draw from the pool buffer instead of reading it at record or replay time (nvn_mtl.m draw)
// NVN2 mesh shading: count task workgroups from first, or mesh workgroups in a program with no task shader (nvn_geometry.inc mesh_tasks_draw)
NVN_NOPROTO(nvnCommandBufferDrawMeshTasks, void, NVNcommandBuffer *c, int first, int count) { rec_draw(c, (p_draw){DM_PRIM_MESH_TASKS, first, count, 1, 0, 0}); }
// Variable rate shading: the image, its palettes and their mode ask the hardware to shade some tiles at a coarser rate. Metal's render passes have no per-tile rate (a rasterization rate
// map resamples the whole target), and shading every pixel is the most a rate can ask, so these change no result but its sharpness: nothing is recorded
NVN_NOPROTO(nvnCommandBufferBindShadingRateImage, void, NVNcommandBuffer *c, const void *view, const void *tex) { (void)c; (void)view; (void)tex; }
NVN_NOPROTO(nvnCommandBufferShadingRateImagePalette, void, NVNcommandBuffer *c, int first, int n, const void *entries) { (void)c; (void)first; (void)n; (void)entries; }
NVN_NOPROTO(nvnCommandBufferSetShadingRatePaletteMode, void, NVNcommandBuffer *c, int mode) { (void)c; (void)mode; }
NVN_NOPROTO(nvnCommandBufferDrawMeshTasksIndirect, void, NVNcommandBuffer *c, NVNbufferAddress ind) {
    rec_draw(c, (p_draw){.prim = DM_PRIM_MESH_TASKS, .instances = 1, .ind = ind});
}
NVN_NOPROTO(nvnCommandBufferMultiDrawMeshTasksIndirect, void, NVNcommandBuffer *c, NVNbufferAddress ind, int drawCount, ptrdiff_t stride) {
    if (drawCount <= 0 || !ind || !sw2_host_ext_on()) return;
    ptrdiff_t st = stride > 0 ? stride : 8;
    if (drawCount == 1) { rec_draw(c, (p_draw){.prim = DM_PRIM_MESH_TASKS, .instances = 1, .ind = ind}); return; }
    *REC(c, OP_MULTI_DRAW, p_multi_draw) = (p_multi_draw){ind, 0, 0, st, drawCount, DM_PRIM_MESH_TASKS, -1};
}
NVN_NOPROTO(nvnCommandBufferMultiDrawMeshTasksIndirectCount, void, NVNcommandBuffer *c, NVNbufferAddress ind, NVNbufferAddress cnt, int max, ptrdiff_t stride) {
    if (max <= 0 || !ind || !cnt || !sw2_host_ext_on()) return;
    *REC(c, OP_MULTI_DRAW, p_multi_draw) = (p_multi_draw){ind, cnt, 0, stride > 0 ? stride : 8, max, DM_PRIM_MESH_TASKS, -1};
}
NVN(nvnCommandBufferDrawArraysIndirect, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNbufferAddress ind) { rec_draw(c, (p_draw){pr, 0, 0, 1, 0, ind}); }
NVN(nvnCommandBufferDrawElementsInstanced, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNindexType it, int n, NVNbufferAddress ib,
    int bv, int bi, int inst) {
    rec_draw_idx(c, (p_draw_idx){pr, it, n, bv, bi, inst, ib});
}
NVN(nvnCommandBufferDispatchCompute, void, NVNcommandBuffer *c, int x, int y, int z) {
    // The thunk is a tail jump (br), so the return address here is the call site in the game
    *REC(c, OP_DISPATCH, p_dispatch) = (p_dispatch){x, y, z, (uint64_t)__builtin_return_address(0)};
}
// Indirect: the three group counts at ind are read by the GPU when the dispatch runs (nvn_mtl.m dispatch)
NVN(nvnCommandBufferDispatchComputeIndirect, void, NVNcommandBuffer *c, NVNbufferAddress ind) {
    *REC(c, OP_DISPATCH, p_dispatch) = (p_dispatch){0, 0, 0, (uint64_t)__builtin_return_address(0), ind};
}
NVN(nvnCommandBufferBarrier, void, NVNcommandBuffer *c, int bits) { *(int32_t *)rec(c, OP_BARRIER, 8) = bits; }
NVN(nvnCommandBufferSetTexturePool, void, NVNcommandBuffer *c, const NVNtexturePool *p) { const void *cp; int b = dpool_base_k(g_tpb, g_ntpb, p, "texture", &cp); REC(c, OP_SET_TEX_POOL, p_set_pool)->pool = (const dpool_t *)cp; CB(c)->tex_base = b; dpool_bind_note("texture", b); }   // r113: the initialized object's address
NVN(nvnCommandBufferSetSamplerPool, void, NVNcommandBuffer *c, const NVNsamplerPool *p) { const void *cp; int b = dpool_base_k(g_spb, g_nspb, p, "sampler", &cp); REC(c, OP_SET_SAMP_POOL, p_set_pool)->pool = (const dpool_t *)cp; CB(c)->samp_base = b; dpool_bind_note("sampler", b); }

NVN(nvnCommandBufferCopyBufferToTexture, void, NVNcommandBuffer *c, NVNbufferAddress src, const NVNtexture *t, const NVNtextureView *v,
    const NVNcopyRegion *r, int flags) {
    p_copy_b2t *o = REC_SNAP(c, OP_COPY_B2T, p_copy_b2t, 1); o->src = src; o->tex = tex_snap(o, SNAP_OFF(p_copy_b2t), 0, t, (uint64_t)__builtin_return_address(0)); copy_view(&o->view, &o->has_view, v); o->r = *r; o->flags = flags;
    if (o->tex) { mtl_pool_gpu_written(o->tex->pool); mtl_tex_gpu_range(o->tex); }
}
NVN(nvnCommandBufferCopyTextureToBuffer, void, NVNcommandBuffer *c, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r,
    NVNbufferAddress dst, int flags) {
    p_copy_b2t *o = REC_SNAP(c, OP_COPY_T2B, p_copy_b2t, 1); o->src = dst; o->tex = tex_snap(o, SNAP_OFF(p_copy_b2t), 0, t, (uint64_t)__builtin_return_address(0)); copy_view(&o->view, &o->has_view, v); o->r = *r; o->flags = flags;
}
// Clear a texture region with the given value (float / unsigned integer versions; mask = channel write mask)
NVN(nvnCommandBufferClearTexture, void, NVNcommandBuffer *c, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, const float *rgba, int mask) {
    p_clear_tex *o = REC_SNAP(c, OP_CLEAR_TEX, p_clear_tex, 1); o->tex = tex_snap(o, SNAP_OFF(p_clear_tex), 0, t, (uint64_t)__builtin_return_address(0)); if (o->tex) { mtl_pool_gpu_written(o->tex->pool); mtl_tex_gpu_range(o->tex); } copy_view(&o->view, &o->has_view, v); o->r = *r; o->mask = mask; o->is_uint = 0; memcpy(o->c.f, rgba, 16);
}
NVN(nvnCommandBufferClearTextureui, void, NVNcommandBuffer *c, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, const uint32_t *rgba, int mask) {
    p_clear_tex *o = REC_SNAP(c, OP_CLEAR_TEX, p_clear_tex, 1); o->tex = tex_snap(o, SNAP_OFF(p_clear_tex), 0, t, (uint64_t)__builtin_return_address(0)); if (o->tex) { mtl_pool_gpu_written(o->tex->pool); mtl_tex_gpu_range(o->tex); } copy_view(&o->view, &o->has_view, v); o->r = *r; o->mask = mask; o->is_uint = 1; memcpy(o->c.u, rgba, 16);
}
NVN(nvnCommandBufferCopyTextureToTexture, void, NVNcommandBuffer *c, const NVNtexture *s, const NVNtextureView *sv, const NVNcopyRegion *sr,
    const NVNtexture *d, const NVNtextureView *dv, const NVNcopyRegion *dr, int flags) {
    p_copy_t2t *o = REC_SNAP(c, OP_COPY_T2T, p_copy_t2t, 2); o->src = tex_snap(o, SNAP_OFF(p_copy_t2t), 0, s, (uint64_t)__builtin_return_address(0)); o->dst = tex_snap(o, SNAP_OFF(p_copy_t2t), 1, d, (uint64_t)__builtin_return_address(0));
    copy_view(&o->sv, &o->has_sv, sv); copy_view(&o->dv, &o->has_dv, dv); o->sr = *sr; o->dr = *dr; o->flags = flags;
    if (o->dst) { mtl_pool_gpu_written(o->dst->pool); mtl_tex_gpu_range(o->dst); }
}
// A textured rectangle into the bound colour targets, replayed as draw_tex (nvn_mtl.m). The handle's IDs are moved to the pools this command buffer bound, as bind_handles does:
// Streets of Rage 4 draws its movie frames into its scene target this way, from a second texture pool. Only the handle's lower 32 bits reach the GPU (bind_handles)
NVN(nvnCommandBufferDrawTexture, void, NVNcommandBuffer *c, NVNtextureHandle h, const NVNdrawTextureRegion *d, const NVNdrawTextureRegion *s) {
    uint64_t tid = (uint32_t)h & 0xfffff, sid = (uint32_t)h >> 20;
    if (tid) tid += (uint64_t)CB(c)->tex_base;
    if (sid) sid += (uint64_t)CB(c)->samp_base;
    *REC(c, OP_DRAW_TEX, p_draw_tex) = (p_draw_tex){tid | sid << 20, *d, *s};
}
NVN(nvnCommandBufferSetCopyRowStride, void, NVNcommandBuffer *c, ptrdiff_t st) { p_copy_stride *o = REC(c, OP_COPY_STRIDE, p_copy_stride); o->stride = st; o->image = 0; }
NVN(nvnCommandBufferSetCopyImageStride, void, NVNcommandBuffer *c, ptrdiff_t st) { p_copy_stride *o = REC(c, OP_COPY_STRIDE, p_copy_stride); o->stride = st; o->image = 1; }   // Link's Awakening
NVN(nvnCommandBufferSetBlendColor, void, NVNcommandBuffer *c, const float *v) { memcpy(REC(c, OP_BLEND_COLOR, p_blend_color)->rgba, v, 16); }

// ---------- State objects: packed in place (nvn_obj.h) ----------
#define ST(T, x) ((T *)(x))
NVN(nvnBlendStateSetDefaults, void, NVNblendState *s) { *ST(blend_st, s) = (blend_st){0, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_EQUATION_ADD, NVN_BLEND_EQUATION_ADD}; }
NVN(nvnBlendStateSetBlendTarget, void, NVNblendState *s, int t) { ST(blend_st, s)->target = t; }
NVN(nvnBlendStateSetBlendFunc, void, NVNblendState *s, NVNblendFunc sr, NVNblendFunc dr, NVNblendFunc sa, NVNblendFunc da) {
    blend_st *o = ST(blend_st, s); o->src_rgb = sr; o->dst_rgb = dr; o->src_a = sa; o->dst_a = da;
}
NVN(nvnBlendStateSetBlendEquation, void, NVNblendState *s, NVNblendEquation er, NVNblendEquation ea) { ST(blend_st, s)->eq_rgb = er; ST(blend_st, s)->eq_a = ea; }
// Advanced blend modes (NV_blend_equation_advanced): kept in the state, and while one is set the hardware ignores the blend functions. The replay blends the Porter-Duff modes with
// the fixed-function factors they amount to (adv_blend in nvn_mtl.m); multiply, screen, overlay and the rest have no Metal blend state. Mode 0 (none, which Luigi's Mansion 3 sets
// on every blend state) is the default; Mario vs. Donkey Kong 1.0.1 sets SRC_OVER (8) on one state in its levels
NVN(nvnBlendStateSetAdvancedMode, void, NVNblendState *s, NVNblendAdvancedMode mode) { ST(blend_st, s)->adv = (unsigned)mode <= NVN_BLEND_ADVANCED_MODE_HSL_LUMINOSITY ? mode : 0; }
NVN(nvnBlendStateSetAdvancedPremultipliedSrc, void, NVNblendState *s, uint32_t pm) { ST(blend_st, s)->adv_npm = !B(pm); }
NVN(nvnBlendStateSetAdvancedOverlap, void, NVNblendState *s, NVNblendAdvancedOverlap o) { ST(blend_st, s)->adv_ovl = (unsigned)o & 3; }
NVN(nvnColorStateSetDefaults, void, NVNcolorState *s) { *ST(color_st, s) = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS}; }
NVN(nvnColorStateSetBlendEnable, void, NVNcolorState *s, int i, uint32_t en) {
    color_st *o = ST(color_st, s); if (i < 0 || i > 7) return;
    o->blend_en = B(en) ? (o->blend_en | 1u << i) : (o->blend_en & ~(1u << i));
}
NVN(nvnChannelMaskStateSetDefaults, void, NVNchannelMaskState *s) { ST(chmask_st, s)->mask = 0xffffffffu; }
NVN(nvnChannelMaskStateSetChannelMask, void, NVNchannelMaskState *s, int i, uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    if (i < 0 || i > 7) return;
    uint32_t m = (B(r) ? 1 : 0) | (B(g) ? 2 : 0) | (B(b) ? 4 : 0) | (B(a) ? 8 : 0);
    chmask_st *o = ST(chmask_st, s); o->mask = (o->mask & ~(0xfu << (4 * i))) | m << (4 * i);
}
NVN(nvnMultisampleStateSetDefaults, void, NVNmultisampleState *s) { memset(s, 0, sizeof(ms_st)); ST(ms_st, s)->enable = 1; }
NVN(nvnMultisampleStateSetMultisampleEnable, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->enable = B(e) != 0; }
NVN(nvnMultisampleStateSetSamples, void, NVNmultisampleState *s, int n) { ST(ms_st, s)->samples = (uint8_t)n; }
NVN(nvnMultisampleStateSetAlphaToCoverageEnable, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->a2c = B(e) != 0; }
NVN(nvnMultisampleStateSetSampleLocationsEnable, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->sl_en = B(e) != 0; }
NVN(nvnMultisampleStateSetSampleLocations, void, NVNmultisampleState *s, int start, int n, const float *v) { (void)s; (void)start; (void)n; (void)v; }
NVN(nvnMultisampleStateGetSamples, int, const NVNmultisampleState *s) { return ((const ms_st *)s)->samples; }
NVN(nvnMultisampleStateGetMultisampleEnable, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->enable; }
NVN(nvnPolygonStateSetDefaults, void, NVNpolygonState *s) { *ST(poly_st, s) = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0}; }
NVN(nvnPolygonStateSetCullFace, void, NVNpolygonState *s, NVNface f) { ST(poly_st, s)->cull = f; }
NVN(nvnPolygonStateSetFrontFace, void, NVNpolygonState *s, NVNfrontFace f) { ST(poly_st, s)->front = f; }
NVN(nvnPolygonStateSetPolygonMode, void, NVNpolygonState *s, NVNpolygonMode m) { ST(poly_st, s)->mode = m; }
NVN(nvnPolygonStateSetPolygonOffsetEnables, void, NVNpolygonState *s, int e) { ST(poly_st, s)->offset_en = e; }
NVN(nvnDepthStencilStateSetDefaults, void, NVNdepthStencilState *s) {
    *ST(ds_st, s) = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS,
                            NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP};
}
NVN(nvnDepthStencilStateSetDepthTestEnable, void, NVNdepthStencilState *s, uint32_t e) { ST(ds_st, s)->dt = B(e) != 0; }
NVN(nvnDepthStencilStateSetDepthWriteEnable, void, NVNdepthStencilState *s, uint32_t e) { ST(ds_st, s)->dw = B(e) != 0; }
NVN(nvnDepthStencilStateSetDepthFunc, void, NVNdepthStencilState *s, NVNdepthFunc f) { ST(ds_st, s)->df = f; }
NVN(nvnDepthStencilStateSetStencilTestEnable, void, NVNdepthStencilState *s, uint32_t e) { ST(ds_st, s)->st = B(e) != 0; }
NVN(nvnDepthStencilStateSetStencilFunc, void, NVNdepthStencilState *s, NVNface f, NVNstencilFunc fn) {
    ds_st *o = ST(ds_st, s); if (f & NVN_FACE_FRONT) o->sf_f = fn; if (f & NVN_FACE_BACK) o->sf_b = fn;
}
NVN(nvnDepthStencilStateSetStencilOp, void, NVNdepthStencilState *s, NVNface f, NVNstencilOp fail, NVNstencilOp zfail, NVNstencilOp zpass) {
    ds_st *o = ST(ds_st, s);
    if (f & NVN_FACE_FRONT) { o->fail_f = fail; o->zfail_f = zfail; o->zpass_f = zpass; }
    if (f & NVN_FACE_BACK) { o->fail_b = fail; o->zfail_b = zfail; o->zpass_b = zpass; }
}
NVN(nvnVertexAttribStateSetDefaults, void, NVNvertexAttribState *s) { *ST(va_st, s) = (va_st){0, 0, 0}; }
NVN(nvnVertexAttribStateSetFormat, void, NVNvertexAttribState *s, NVNformat f, ptrdiff_t off) {
    if (off < 0 || off >= (1 << 19)) LOG("[RED] vertex attribute offset %td exceeds the packed range", off);
    ST(va_st, s)->fmt = f; ST(va_st, s)->offset = (uint32_t)off;
}
NVN(nvnVertexAttribStateSetStreamIndex, void, NVNvertexAttribState *s, int i) { ST(va_st, s)->stream = i; }
NVN(nvnVertexStreamStateSetDefaults, void, NVNvertexStreamState *s) { *ST(vs_st, s) = (vs_st){0, 0}; }
NVN(nvnVertexStreamStateSetStride, void, NVNvertexStreamState *s, ptrdiff_t st) { ST(vs_st, s)->stride = (uint32_t)st; }
NVN(nvnVertexStreamStateSetDivisor, void, NVNvertexStreamState *s, int d) { ST(vs_st, s)->divisor = d; }
// Getters: Monster Hunter Rise reads its stream states back when it builds a draw (about 24,000 calls in its character creation)
NVN(nvnVertexStreamStateGetStride, ptrdiff_t, const NVNvertexStreamState *s) { return (ptrdiff_t)((const vs_st *)s)->stride; }
NVN(nvnVertexStreamStateGetDivisor, int, const NVNvertexStreamState *s) { return ((const vs_st *)s)->divisor; }
NVN(nvnVertexAttribStateGetFormat, void, const NVNvertexAttribState *s, NVNformat *f, ptrdiff_t *off) { const va_st *o = (const va_st *)s; if (f) *f = (NVNformat)o->fmt; if (off) *off = (ptrdiff_t)o->offset; }
NVN(nvnVertexAttribStateGetStreamIndex, int, const NVNvertexAttribState *s) { return ((const va_st *)s)->stream; }

static _Atomic uint64_t g_sub_wall_ns, g_sub_cpu_ns, g_sub_instr;   // Wall clock / this thread's CPU time / this thread's retired instruction count for submit (excluding present) (taken away per frame)
static _Atomic uint64_t g_cum_sub_instr, g_cum_sub_cpu_ns;   // Cumulative versions of the above (the "translation" summary row every 300 frames takes the difference; on a real device read through the log port: instructions per draw / submit CPU per frame)
extern int thread_selfcounts(int type, void *buf, size_t nbytes);   // This thread's cumulative {instructions, cycles} (libSystem private interface, present on both Mac and iOS)
// Supplementary readings for the submit path (on a real device Metal 4 instruction count is -18% while submit CPU time is +49%; need to tell apart kernel mode, execution efficiency, or frequency throttling):
// this thread's cycle count (the second item of the same interface), kernel-mode CPU time (THREAD_BASIC_INFO), wall clock
static void thr_counts(uint64_t *instr, uint64_t *cyc) { uint64_t c[2] = {0, 0}; thread_selfcounts(1, c, sizeof c); *instr = c[0]; *cyc = c[1]; }
static uint64_t thr_sys_ns(void) {
    thread_basic_info_data_t bi; mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT; mach_port_t me = mach_thread_self(); uint64_t r = 0;
    if (thread_info(me, THREAD_BASIC_INFO, (thread_info_t)&bi, &n) == KERN_SUCCESS) r = (uint64_t)bi.system_time.seconds * 1000000000ull + (uint64_t)bi.system_time.microseconds * 1000ull;
    mach_port_deallocate(mach_task_self(), me); return r;
}
static _Atomic uint64_t g_cum_sub_cyc, g_cum_sub_sys_ns, g_cum_sub_wall_ns;
static int frame_rec(void);
static _Atomic uint64_t g_nvn_ns;   // Host time spent in submit / present this frame (replay encoding + present), used by the timing instrumentation

// ---------- Lifecycle: dm_gfx_suspend (called before iOS goes to the background; equivalent to Switch suspend) ----------
// on=1: subsequent submits / presents block until on=0; before returning, wait for in-progress submit / present calls to exit and for all in-flight GPU work to complete (iOS requires no GPU work in the background).
static pthread_mutex_t g_susp_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_susp_cv = PTHREAD_COND_INITIALIZER;
static int g_susp, g_inflight_api;
__thread _Atomic int dm_host_work;   // see dm.h (defined here: the graphics unit tests compile this file but not hle_thread.c)
static void gfx_enter(void) { pthread_mutex_lock(&g_susp_mu); while (g_susp) pthread_cond_wait(&g_susp_cv, &g_susp_mu); g_inflight_api++; pthread_mutex_unlock(&g_susp_mu); dm_host_work++; }
static void gfx_leave(void) { dm_host_work--; pthread_mutex_lock(&g_susp_mu); g_inflight_api--; pthread_cond_broadcast(&g_susp_cv); pthread_mutex_unlock(&g_susp_mu); }
void dm_gfx_enter(void) { gfx_enter(); }   // the same gate for the Vulkan layer's submits and presents (dm/gfx/vk)
void dm_gfx_leave(void) { gfx_leave(); }
__attribute__((weak)) void dm_vk_drain(void) {}   // dm/gfx/vk/hle_vk.m: wait for the Vulkan layer's queue (the graphics unit tests do not link it)
__attribute__((weak)) void dm_gl_drain(void) {}   // dm/gfx/gl/hle_gl.m: the same for the GL layer
void dm_gfx_suspend(int on) {
    pthread_mutex_lock(&g_susp_mu);
    g_susp = on != 0;
    if (on) while (g_inflight_api) pthread_cond_wait(&g_susp_cv, &g_susp_mu);
    else pthread_cond_broadcast(&g_susp_cv);
    pthread_mutex_unlock(&g_susp_mu);
    if (on) { dm_vk_drain(); dm_gl_drain(); mtl_drain(); LOG("[nvn] graphics suspended: in-flight GPU work drained"); } else LOG("[nvn] graphics resumed");   // the Vulkan and GL queues first: presents on the NVN queue wait for their frames
}
// s46: the replay on a thread of its own (lane A, TotK run 62, 11-13: a frame ~21 ms = the game's work ~9.5 ms + this submit's replay ~11.2 ms on the
// game's thread, one after the other; the GPU ~17 ms). DM_VK_ASYNC=<n> (live, read at each present): 0 (default) the replay on the game's thread as before; n > 0
// submit and present only queue their work and the game goes on while at most n presents are still being replayed; the replay thread runs the same steps as
// the synchronous submit below, in order, through the same graphics gate. The fences the game sees are tickets, one per submit in both modes: each commit
// maps its ticket to the Vulkan fence it made, so the replay's other commits (ReadTexels, frame shots) do not shift them, and a wait on a ticket waits for
// its commit, then for its fence. The syncs a list fences are marked with the submit's ticket on the game's thread. The record ops point at programs,
// textures, pools and queues: changing or finalizing one waits until the queue is empty.
enum { S46_Q = 64, S46_MAP = 1024 };
typedef struct { int kind, ll, n, has_crop; uint64_t serial, api, ptk, wait_acq, *h; const tex_t *t; int crop[4]; double period; tex_t *fin; } s46_job;   // kind 0 submit, 1 present, 2 texture finalization (s46pc: fin, a copy of the object)
static void acq_ensure_present_returned(uint64_t id);
static s46_job g_s46_q[S46_Q]; static uint64_t g_s46_head, g_s46_tail, g_s46_ptk, g_s46_pdone;   // under g_s46_mu (g_s46_ptk: the last present ticket)
static pthread_mutex_t g_s46_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_s46_cv = PTHREAD_COND_INITIALIZER;
static volatile int g_s46_mode; static int g_s46_started, g_s46_bad;
static _Atomic uint64_t g_api_issued, g_s46_busy_ns, g_s46_wait_ns, g_s46_marks, g_s46_jobs, g_s46_drains[6];
static uint64_t g_api_top; static struct { uint64_t api, f; } g_api_map[S46_MAP];   // under g_api_mu: the committed tickets' Vulkan fences
static pthread_mutex_t g_api_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_api_cv = PTHREAD_COND_INITIALIZER;
uint64_t nvn_fence_now(void) { return atomic_load(&g_api_issued); }   // "everything submitted so far"
// regver: gfx_vk_tex.c keeps each ID's earlier registrations with the jobs queued when each was made and gives a replayed job the newest made before it was queued. DM_VK_TEX_VERSIONS=0: off
static _Atomic uint64_t g_replaying_job;
#if defined(DM_SNAPRYU)
// Replay keeps sole ownership of the queue. Only let the guest start preparing
// one frame while the last submit immediately ahead of this present is waiting
// on its own Sharp copy. Never advance pdone, acquire fences or presentation.
static uint64_t oot_pack_api;
void nvn_oot_pack_submitted(void) {
    if (pthread_mutex_trylock(&g_s46_mu)) return;
    oot_pack_api = atomic_load(&g_replaying_job);
    if (oot_pack_api) pthread_cond_broadcast(&g_s46_cv);
    pthread_mutex_unlock(&g_s46_mu);
}
static int oot_can_prepare(uint64_t ticket) {
    if (!oot_pack_api || g_s46_mode != 1 || g_s46_pdone + 1 != ticket ||
        g_s46_head - g_s46_tail != 2) return 0;
    const s46_job *draw = &g_s46_q[g_s46_tail % S46_Q];
    const s46_job *present = &g_s46_q[(g_s46_tail + 1) % S46_Q];
    return draw->kind == 0 && draw->api == oot_pack_api &&
           present->kind == 1 && present->ptk == ticket;
}
#endif
static int regver_on(void) {
    static int v = -1;
    if (v < 0) {
        v = dm_env_bool("DM_VK_TEX_VERSIONS", 1);
        LOG("[nvn] regver: a replayed job sees the texture registrations made before it was queued %s (DM_VK_TEX_VERSIONS)", v ? "on" : "off: the newest, as before");
    }
    return v;
}
uint64_t nvn_jobs_queued(void) { return regver_on() ? atomic_load(&g_api_issued) : 0; }
uint64_t nvn_replaying_job(void) { return regver_on() ? atomic_load(&g_replaying_job) : 0; }
static void api_committed(uint64_t api, uint64_t f) {
    pthread_mutex_lock(&g_api_mu);
    slog("ticket committed", NULL, (long long)api, f, 0);
    g_api_map[api % S46_MAP].api = api; g_api_map[api % S46_MAP].f = f; if (api > g_api_top) g_api_top = api;
    pthread_cond_broadcast(&g_api_cv); pthread_mutex_unlock(&g_api_mu);
}
static int nvn_fence_wait(uint64_t api, uint64_t timeout_ns) {   // 1 once the ticket's commit is done on the GPU (mtl_wait's contract)
    if (!api) return 1;
    uint64_t t0 = now_ns(), lim = timeout_ns > 3600ull * 1000000000ull ? 3600ull * 1000000000ull : timeout_ns, f = 0;
    int (*ks)(uint64_t) = (lim && s52_sync_on()) ? atomic_load(&s52_ksleep_fn) : NULL;
    const uint64_t kslice = ks ? s52_sync_slice_ns() : 0;
    const uint64_t kfirst = kslice > 500000ull ? 500000ull : kslice;
    int waited_any = 0, api_n = 0;
    pthread_mutex_lock(&g_api_mu);
    for (;;) {
        if (g_api_top >= S46_MAP && api <= g_api_top - S46_MAP) break;   // long committed: its entry was reused, so the GPU is past it (the submission slots wait for it)
        if (g_api_map[api % S46_MAP].api == api) { f = g_api_map[api % S46_MAP].f; break; }
        uint64_t el = now_ns() - t0; if (el >= lim) { pthread_mutex_unlock(&g_api_mu); return 0; }
        uint64_t rem = lim - el;
        if (ks && rem >= 250000ull) {
            if (!waited_any) {
                waited_any = 1;
                atomic_fetch_add(&g_s52s_fence_waits, 1);
                int (*cf)(int *) = atomic_load(&s52_core_fn); int cw = 0;
                if (cf && cf(&cw) >= 0 && cw) atomic_fetch_add(&g_s52s_waiter_hits, 1);
            }
            uint64_t sl = api_n ? kslice : kfirst;
            if (sl > rem) sl = rem;
            pthread_mutex_unlock(&g_api_mu);
            uint64_t s0 = now_ns();
            int slept = ks(sl);
            uint64_t sdt = now_ns() - s0;
            pthread_mutex_lock(&g_api_mu);
            if (slept) {
                api_n++;
                atomic_fetch_add(&g_s52s_api_sleeps, 1);
                atomic_fetch_add(&g_s52s_api_ns, sdt);
                continue;
            }
            atomic_fetch_add(&g_s52s_refused, 1);
            ks = NULL;
            continue;
        }
        struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); uint64_t ns = (uint64_t)dl.tv_nsec + rem;
        dl.tv_sec += (time_t)(ns / 1000000000ull); dl.tv_nsec = (long)(ns % 1000000000ull);
        pthread_cond_timedwait(&g_api_cv, &g_api_mu, &dl);
    }
    pthread_mutex_unlock(&g_api_mu);
    if (!f) return 1;
    if (mtl_wait(f, 0)) return 1;
    if (ks) {
        int gpu_n = 0;
        for (;;) {
            uint64_t el = now_ns() - t0;
            if (el >= lim) return mtl_wait(f, 0);
            uint64_t rem = lim - el;
            if (rem < 250000ull) break;
            if (!waited_any) {
                waited_any = 1;
                atomic_fetch_add(&g_s52s_fence_waits, 1);
                int (*cf)(int *) = atomic_load(&s52_core_fn); int cw = 0;
                if (cf && cf(&cw) >= 0 && cw) atomic_fetch_add(&g_s52s_waiter_hits, 1);
            }
            uint64_t sl = gpu_n ? kslice : kfirst;
            if (sl > rem) sl = rem;
            uint64_t s0 = now_ns();
            int slept = ks(sl);
            uint64_t sdt = now_ns() - s0;
            if (!slept) { atomic_fetch_add(&g_s52s_refused, 1); break; }
            gpu_n++;
            atomic_fetch_add(&g_s52s_gpu_sleeps, 1);
            atomic_fetch_add(&g_s52s_gpu_ns, sdt);
            if (mtl_wait(f, 0)) return 1;
        }
    }
    uint64_t el = now_ns() - t0; return mtl_wait(f, el >= lim ? 0 : lim - el);
}
static void s46_mark(const uint8_t *p, int depth, uint64_t api) {   // the syncs a list fences get the submit's ticket (as ind_prescan walks a list)
    for (int guard = 0; guard < 1 << 22; guard++) {
        op_hdr hd; memcpy(&hd, p, sizeof hd);
        if (hd.op >= OP_COUNT_ || hd.size < 8 || (hd.size & 7) || hd.size > (1u << 20)) return;   // (the replay reports it)
        const uint8_t *a = p + 8;
        switch (hd.op) {
        case OP_END: return;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!dm_nvn_jump_ok(t)) return; p = t; continue; }   // jumpchk
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (depth < 8 && dm_nvn_call_check((const void *)(uintptr_t)t)) s46_mark((const uint8_t *)(uintptr_t)t, depth + 1, api); break; }
        case OP_FENCE_SYNC: { sync_t *s; memcpy(&s, a, 8); atomic_store_explicit(&s->fenced, 0u, memory_order_release); atomic_store_explicit(&s->fence, api, memory_order_relaxed); atomic_store_explicit(&s->fenced, 1u, memory_order_release); atomic_fetch_add(&g_s46_marks, 1); break; }
        default: break;
        }
        p += hd.size;
    }
}
void (*nvnh_replay_thread_hook)(void);
int (*nvnh_cpu_class_hook)(int *cpu);
static _Atomic uint64_t g_s46_fast, g_s46_slow, g_s46_finq; static _Atomic int g_s46_cpu = -1;
static uint64_t g_s46_rd[12];
static void *s46_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "dm-nvn-replay");
    if (dm_env_bool("DM_NVN_THREAD_PRIO", 1)) setpriority(PRIO_PROCESS, 0, -10);
    if (nvnh_replay_thread_hook) nvnh_replay_thread_hook();
    static int rd = -1; if (rd < 0) rd = dm_env_bool("DM_VK_REPLAYDIAG", 0);
    for (;;) {
        uint64_t tw = rd ? now_ns() : 0;
        pthread_mutex_lock(&g_s46_mu);
        while (g_s46_head == g_s46_tail) pthread_cond_wait(&g_s46_cv, &g_s46_mu);
        s46_job j = g_s46_q[g_s46_tail % S46_Q];
        pthread_mutex_unlock(&g_s46_mu);
        uint64_t t0 = now_ns();
        if (rd) g_s46_rd[0] += t0 - tw;
#define S46RD(k) do { if (rd) { uint64_t tn = now_ns(); g_s46_rd[k] += tn - tr; tr = tn; } } while (0)
        uint64_t tr = t0;
        if (j.kind == 0) {   // the synchronous submit's steps
            if (j.wait_acq) acq_ensure_present_returned(j.wait_acq);
            pthread_mutex_lock(&g_sub_mu);
            mtl_prepare();
            S46RD(1);
            gfx_enter();
            S46RD(2);
            atomic_store(&g_replaying_job, j.api);   // regver
            mtl_queue_activate(j.serial);
            mtl_set_queue_origin_lower_left(j.ll);
            nvn_cap_submit(j.n, j.h);
            mtl_sub_begin();
            S46RD(3);
            nvn_ft_poll();
            mtl_sub_index(j.h, j.n);
            S46RD(4);
            g_nvn_fs_ticket = j.api; g_nvn_fs_skip = 1;
            for (int i = 0; i < j.n; i++) { mtl_exec_rest(j.h + i + 1, j.n - i - 1); mtl_exec((const uint8_t *)(uintptr_t)j.h[i]); }
            mtl_exec_rest(NULL, 0);
            S46RD(5);
            uint64_t f = mtl_sub_commit(); g_nvn_fs_skip = 0;
            atomic_store(&g_replaying_job, 0);   // regver
            S46RD(6);
            pthread_mutex_unlock(&g_sub_mu);
            gfx_leave();
            api_committed(j.api, f);
            free(j.h);
            S46RD(7);
        } else if (j.kind == 1) {
            gfx_enter();
            uint64_t n = mtl_present(j.t, j.period, j.has_crop ? j.crop : NULL);
            gfx_leave();
            S46RD(8);
            if (n != j.ptk && g_s46_bad++ < 4) LOG("[RED] s46: present ticket %llu came back as %llu (acquire waits for the ticket)", (unsigned long long)j.ptk, (unsigned long long)n);
        } else if (j.kind == 2) {   // s46pc: deferred texture finalization
            ft_del(j.fin->serial); mtl_tex_release(j.fin); free(j.fin);
            S46RD(9);
        } else if (j.kind == 3) {
            if (j.wait_acq) acq_ensure_present_returned(j.wait_acq);
        }
#undef S46RD
        if (nvnh_cpu_class_hook) { int cpu = -1, c = nvnh_cpu_class_hook(&cpu); if (c == 1) atomic_fetch_add(&g_s46_fast, 1); else if (c == 0) atomic_fetch_add(&g_s46_slow, 1); atomic_store(&g_s46_cpu, cpu); }
        atomic_fetch_add(&g_s46_busy_ns, now_ns() - t0); atomic_fetch_add(&g_s46_jobs, 1);
        pthread_mutex_lock(&g_s46_mu); g_s46_tail++; if (j.kind == 1) g_s46_pdone = j.ptk; pthread_cond_broadcast(&g_s46_cv); pthread_mutex_unlock(&g_s46_mu);
    }
    return NULL;
}
static void s46_start(void) {   // under g_s46_mu
    if (g_s46_started) return;
    pthread_t t; if (pthread_create(&t, NULL, s46_main, NULL)) die("s46: replay thread"); pthread_detach(t); g_s46_started = 1;
}
static void s46_push(const s46_job *j) {   // under g_s46_mu
    int (*ks)(uint64_t) = (g_s46_head - g_s46_tail >= S46_Q && s52_sync_on()) ? atomic_load(&s52_ksleep_fn) : NULL;
    const uint64_t kslice = ks ? s52_sync_slice_ns() : 0;
    while (g_s46_head - g_s46_tail >= S46_Q) {
        if (ks) {
            pthread_mutex_unlock(&g_s46_mu);
            int slept = ks(kslice);
            pthread_mutex_lock(&g_s46_mu);
            if (slept) continue;
            ks = NULL;
            continue;
        }
        dm_host_work++; pthread_cond_wait(&g_s46_cv, &g_s46_mu); dm_host_work--;
    }
    g_s46_q[g_s46_head % S46_Q] = *j; g_s46_head++; pthread_cond_broadcast(&g_s46_cv);
}
static void s46_drain(int why) {   // 0 sync submit, 1 program, 2 pool, 3 texture, 4 queue, 5 sync present
    dm_host_mutex_lock(&g_s46_mu);
    if (g_s46_head != g_s46_tail) {
        atomic_fetch_add(&g_s46_drains[why], 1); uint64_t t0 = now_ns(); dm_host_work++;
        int (*ks)(uint64_t) = s52_sync_on() ? atomic_load(&s52_ksleep_fn) : NULL;
        const uint64_t kslice = ks ? s52_sync_slice_ns() : 0;
        const uint64_t kfirst = kslice > 500000ull ? 500000ull : kslice;
        int d_n = 0;
        while (g_s46_head != g_s46_tail) {
            if (ks) {
                uint64_t sl = d_n ? kslice : kfirst;
                pthread_mutex_unlock(&g_s46_mu);
                uint64_t s0 = now_ns();
                int slept = ks(sl);
                uint64_t sdt = now_ns() - s0;
                pthread_mutex_lock(&g_s46_mu);
                if (slept) {
                    if (!d_n) atomic_fetch_add(&g_s52s_pres_waits, 1);
                    d_n++;
                    atomic_fetch_add(&g_s52s_pres_ns, sdt);
                    continue;
                }
                ks = NULL;
                continue;
            }
            pthread_cond_wait(&g_s46_cv, &g_s46_mu);
        }
        dm_host_work--; atomic_fetch_add(&g_s46_wait_ns, now_ns() - t0);
    }
    pthread_mutex_unlock(&g_s46_mu);
}
static void s46_queue_wait_acq(uint64_t id) {
    if (!(id & ACQ_ID_TAG)) return;
    if (g_s46_mode) {
        s46_job j = {0};
        j.kind = 3;
        j.wait_acq = id;
        dm_host_mutex_lock(&g_s46_mu);
        s46_start();
        s46_push(&j);
        pthread_mutex_unlock(&g_s46_mu);
        return;
    }
    s46_drain(0);
    acq_ensure_present_returned(id);
}
static int s46_fin_queue(const void *t) {
    static int on = -1; if (on < 0) on = dm_env_bool("DM_VK_FIN_DEFER", 1);
    dm_host_mutex_lock(&g_s46_mu);
    const int plan = s46_fin_plan(on, g_s46_head, g_s46_tail, g_s46_q, S46_Q, sizeof *g_s46_q, offsetof(s46_job, kind), offsetof(s46_job, t), t);
    if (plan != S46F_QUEUE) { pthread_mutex_unlock(&g_s46_mu); return 0; }
    s46_job j = {0}; j.kind = 2;
    if (!(j.fin = malloc(sizeof *j.fin))) die("s46: finalize allocation failed");
    memcpy(j.fin, t, sizeof *j.fin);
    s46_push(&j); atomic_fetch_add(&g_s46_finq, 1);
    pthread_mutex_unlock(&g_s46_mu);
    return 1;
}
static void s46_tick(void) {   // each present: the switch (live), and every 600 presents what the replay thread did
    static long s46_gen = -1;
    long gen = dm_env_gen;
    if (gen != s46_gen) {
        s46_gen = gen;
        int nvnh_default_async(void);
        int m = dm_env_int("DM_VK_ASYNC", nvnh_default_async()); if (m < 0) m = 0; if (m > 4) m = 4;
        if (m != g_s46_mode) { LOG("[nvn] s46: the replay on %s (DM_VK_ASYNC=%d, live)", m ? "a thread of its own" : "the game's thread", m); g_s46_mode = m; }
    }
    int m = g_s46_mode;
    static uint64_t k; if (++k % 600 || !(m || atomic_load(&g_s46_jobs))) return;
    LOG("[nvn] s46: per frame (last 600): replay thread busy %.2f ms, the game waited for it %.2f ms (DM_VK_ASYNC=%d); drains: program %llu, pool %llu, texture %llu, queue %llu, to sync %llu %llu; syncs marked %llu, jobs %llu",
        atomic_exchange(&g_s46_busy_ns, 0) / 6e8, atomic_exchange(&g_s46_wait_ns, 0) / 6e8, m, (unsigned long long)atomic_exchange(&g_s46_drains[1], 0), (unsigned long long)atomic_exchange(&g_s46_drains[2], 0),
        (unsigned long long)atomic_exchange(&g_s46_drains[3], 0), (unsigned long long)atomic_exchange(&g_s46_drains[4], 0), (unsigned long long)atomic_exchange(&g_s46_drains[0], 0), (unsigned long long)atomic_exchange(&g_s46_drains[5], 0),
        (unsigned long long)atomic_exchange(&g_s46_marks, 0), (unsigned long long)atomic_exchange(&g_s46_jobs, 0));
    { const uint64_t f = atomic_exchange(&g_s46_fast, 0), s = atomic_exchange(&g_s46_slow, 0);
      LOG("[nvn] s46pc: replay thread jobs on the fastest cores %llu, on others %llu (%.0f%% fast; last logical processor %d); texture finalizations queued behind it %llu%s",
          (unsigned long long)f, (unsigned long long)s, f + s ? 100.0 * f / (f + s) : -1.0, atomic_load(&g_s46_cpu), (unsigned long long)atomic_exchange(&g_s46_finq, 0),
          nvnh_replay_thread_hook ? "" : " (no thread hook)"); }
    { static uint64_t p[12]; double d[12]; int any = 0;
      for (int i = 0; i < 12; i++) { const uint64_t v = g_s46_rd[i]; d[i] = (double)(v - p[i]) / 6e8; p[i] = v; any |= d[i] > 0; }
      if (any) LOG("[nvn] replaydiag: replay thread, ms per frame (last 600): waiting for a job %.2f; submissions: lock + prepare %.2f, gfx_enter %.2f, mtl_sub_begin %.2f, "
                   "ft_poll + sub_index %.2f, lists %.2f, mtl_sub_commit %.2f, gfx_leave + ticket %.2f; presents %.2f; texture finalizations %.2f",
                   d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9]); }
}
// One submission at a time: the Metal replay keeps one command buffer and one upload batch for the submission in progress (nvn_mtl.m g_cb). Fire Emblem: Three Houses initializes two queues and
// submits on both from two threads; the second submission arrived while the first was replaying and the host stopped with "submit re-entered" at the ninth frame. NVN orders work on different queues only
// through syncs, so replaying the two queues' submissions in lock order is one valid order.
// The first submission's prepare step (mtl_prepare: the prewarm and the pipeline prebuild) loads shaders and builds pipelines and submits no GPU work, so it runs under the lock but outside the
// graphics gate: inside it, going to the background meanwhile (dm_gfx_suspend, on the main thread) waited for it, minutes on a first start. It stays host work for the guest scheduler. The lock
// comes before the gate: a second submission waiting for it must not count as in flight, or the suspend waits for it while the first waits to enter the closed gate holding the lock
static void s49i_nvnQueueSubmitCommands(NVNqueue *q, int n, const NVNcommandHandle *h);
NVN(nvnQueueSubmitCommands, void, NVNqueue *q, int n, const NVNcommandHandle *h) { uint64_t t49 = s49n_begin(); s49i_nvnQueueSubmitCommands(q, n, h); s49n_end(S49N_SUBMIT, t49); }   // s49
static void s49i_nvnQueueSubmitCommands(NVNqueue *q, int n, const NVNcommandHandle *h) {
    ubosnap_take(n, h);   // ubosnap: the marked uniform buffers as they are at this submit (before the replay can see the lists)
    const uint64_t wait_acq = atomic_exchange_explicit(&((queue_t *)q)->wait_acq, 0, memory_order_acq_rel);
    if (g_s46_mode) {   // s46: queued for the replay thread, which runs the steps below in order
        uint64_t t46 = now_ns();
        ((queue_t *)q)->submits++;
        s46_job j = {0}; j.serial = ((const queue_t *)q)->serial; j.ll = ((const queue_t *)q)->origin_ll; j.n = n > 0 ? n : 0; j.wait_acq = wait_acq;
        if (!(j.h = malloc((size_t)(j.n ? j.n : 1) * sizeof *j.h))) die("s46: submit allocation failed");
        if (j.n) memcpy(j.h, h, (size_t)j.n * sizeof *j.h);
        dm_host_mutex_lock(&g_s46_mu);
        j.api = atomic_fetch_add(&g_api_issued, 1) + 1;
        for (int i = 0; i < j.n; i++) s46_mark((const uint8_t *)(uintptr_t)j.h[i], 0, j.api);   // before the game can wait on them
        s46_start(); s46_push(&j);
        pthread_mutex_unlock(&g_s46_mu);
        atomic_fetch_add(&g_nvn_ns, now_ns() - t46);
        return;
    }
    s46_drain(0);   // s46: back from the replay thread: what it still holds goes first
    if (wait_acq) acq_ensure_present_returned(wait_acq);
    dm_host_mutex_lock(&g_sub_mu);
    dm_host_work++; mtl_prepare(); dm_host_work--;
    gfx_enter();
    const int sub_prof = nvn_prof_on() || dm_perf_log_on() || vk_slowsub_enabled() || frame_rec();
    uint64_t t0 = now_ns(), c0 = 0, i0 = 0, y0 = 0, s0 = 0;
    if (sub_prof) { c0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); s0 = thr_sys_ns(); thr_counts(&i0, &y0); }
    ((queue_t *)q)->submits++;
    mtl_queue_activate(((const queue_t *)q)->serial);
    mtl_set_queue_origin_lower_left(((const queue_t *)q)->origin_ll);
    nvn_cap_submit(n, (const uint64_t *)h);   // DM_NVN_CAPTURE (nvn_capture.inc)
    mtl_sub_begin();
    nvn_ft_poll();
    uint64_t s46_api = atomic_fetch_add(&g_api_issued, 1) + 1; g_nvn_fs_ticket = s46_api; g_nvn_fs_skip = 0;   // s46: this submit's ticket
    mtl_sub_index((const uint64_t *)h, n);
    for (int i = 0; i < n; i++) { mtl_exec_rest((const uint64_t *)h + i + 1, n - i - 1); mtl_exec((const uint8_t *)h[i]); }
    mtl_exec_rest(NULL, 0);
    { uint64_t f46 = mtl_sub_commit(); api_committed(s46_api, f46); }
    pthread_mutex_unlock(&g_sub_mu);
    uint64_t dw = now_ns() - t0;
    atomic_fetch_add(&g_nvn_ns, dw); atomic_fetch_add(&g_sub_wall_ns, dw); slog("QueueSubmitCommands", q, n, mtl_last_fence(), dw / 1e6);
    if (sub_prof) {
        uint64_t i1, y1; thr_counts(&i1, &y1); uint64_t dc = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - c0, di = i1 - i0;
        atomic_fetch_add(&g_cum_sub_cyc, y1 - y0); atomic_fetch_add(&g_cum_sub_sys_ns, thr_sys_ns() - s0); atomic_fetch_add(&g_cum_sub_wall_ns, dw);
        atomic_fetch_add(&g_sub_cpu_ns, dc); atomic_fetch_add(&g_cum_sub_cpu_ns, dc);
        atomic_fetch_add(&g_sub_instr, di); atomic_fetch_add(&g_cum_sub_instr, di);
    }
    gfx_leave();
}

// Commands that only affect GPU state / only execute on the GPU: the null device only counts them (the thunk has already counted)
static void nvn_nop(void) {}
static const char *const g_nops[] = {
    "nvnCommandBufferWaitSync",
    "nvnCommandBufferSetShaderScratchMemory",
    "nvnCommandBufferPushDebugGroupDynamic",
    "nvnCommandBufferPopDebugGroup",
    "nvnCommandBufferInsertDebugMarkerDynamic",
    "nvnCommandBufferInsertDebugMarker",   // 13 Sentinels
    "nvnCommandBufferPushDebugGroup",      // Super Mario 3D World + Bowser's Fury (NVN 53)
    "nvnCommandBufferPushDebugGroupStatic",
    "nvnCommandBufferPopDebugGroupId",
    "nvnCommandBufferInsertDebugMarkerStatic",
    "nvnCommandBufferInsertDebugMarkerCompute",
    "nvnCommandBufferInsertDebugMarkerGraphics",
    "nvnCommandBufferPushDebugGroupCompute",
    "nvnCommandBufferPushDebugGroupGraphics",
    "nvnCommandBufferPopDebugGroupCompute",
    "nvnCommandBufferPopDebugGroupGraphics",
    "nvnCommandBufferSetComputeWorkloadPriority",
    "nvnCommandBufferSetGraphicsWorkloadPriority",
    "nvnCommandBufferWaitEvent",
};
__attribute__((constructor)) static void nvn_nops_register(void) {
    // Empty implementations overwrite the unimplemented stubs after the slot table is initialized; a misspelled name (not in main's name table) reports a failure and aborts at startup
    nvn_init_slots();
    for (unsigned k = 0; k < sizeof g_nops / sizeof *g_nops; k++) {
        unsigned i = 0;
        while (i < NVN_NFUNC && strcmp(nvn_names[i], g_nops[k])) i++;
        if (i == NVN_NFUNC) die("NVN empty implementation %s is not in main's name table", g_nops[k]);
        if (nvn_slot[i].fn != (void *)nvn_unimpl_entry) die("NVN %s has an implementation and is also listed as an empty implementation", g_nops[k]);
        nvn_slot[i].fn = (void *)nvn_nop;
    }
    unsigned nnop = sizeof g_nops / sizeof *g_nops;
    // Implemented functions other than command recording (nvnCommandBuffer*, tens of thousands per frame, where the host only appends records) run on the big host stack: submit / present / object creation do Metal work, and a game thread's stack may be too small (see nvn_entry.S nvn_big_entry)
    unsigned nbig = 0;
    for (unsigned i = 0; i < NVN_NFUNC; i++)
        if (nvn_slot[i].fn != (void *)nvn_unimpl_entry && nvn_slot[i].fn != (void *)nvn_nop && strncmp(nvn_names[i], "nvnCommandBuffer", 16)) {
            nvn_big_real[i] = nvn_slot[i].fn; nvn_slot[i].fn = (void *)nvn_big_entry; nbig++;
        }
    // DM_NVN_PROF=1: implemented functions (except unimplemented stubs and present: present includes the display-link wait and is counted separately) get a timing wrapper, used to break down the time spent in the "translation layer recording phase"
    if (nvn_prof_on() || s51_on())
        for (unsigned i = 0; i < NVN_NFUNC; i++)
            if (nvn_slot[i].fn != (void *)nvn_unimpl_entry && strcmp(nvn_names[i], "nvnQueuePresentTexture")) { nvn_real[i] = nvn_slot[i].fn; nvn_slot[i].fn = (void *)nvn_prof_entry; }
    LOG("[nvn] null device: %u names, %u implemented (%u semantic + %u empty, %u of them on the large host stack), the other %u go to the red-reporting stub",
        NVN_NFUNC, g_nsem + nnop, g_nsem, nnop, nbig, NVN_NFUNC - g_nsem - nnop);
}

// ---------- Window / present ----------
#define WB(b) ((win_builder_t *)(b))
NVN(nvnWindowBuilderSetDefaults, void, NVNwindowBuilder *b) { NVNdevice *dev = WB(b)->dev; memset(b, 0, sizeof(win_builder_t)); WB(b)->dev = dev; WB(b)->interval = 1; }
NVN(nvnWindowBuilderSetDevice, void, NVNwindowBuilder *b, NVNdevice *d) { WB(b)->dev = d; }
NVN(nvnWindowBuilderSetNativeWindow, void, NVNwindowBuilder *b, NVNnativeWindow w) { WB(b)->native = w; }
NVN(nvnWindowBuilderSetTextures, void, NVNwindowBuilder *b, int n, NVNtexture *const *t) {
    if (n < 0 || n > 4) { LOG("[RED] WindowBuilderSetTextures count %d", n); n = n < 0 ? 0 : 4; }
    WB(b)->ntex = n; for (int i = 0; i < n; i++) WB(b)->tex[i] = t[i];
}
NVN(nvnWindowBuilderSetPresentInterval, void, NVNwindowBuilder *b, int v) { WB(b)->interval = v; }
NVN(nvnWindowBuilderGetPresentInterval, int, const NVNwindowBuilder *b) { return WB(b)->interval; }   // Yoshi and the Mysterious Book (Unreal Engine 5.4) reads it back
NVN(nvnWindowInitialize, NVNboolean, NVNwindow *w, const NVNwindowBuilder *b) {
    const win_builder_t *s = (const win_builder_t *)b; win_t *o = (win_t *)w;
    memset(o, 0, sizeof *o); o->magic = MAGIC('W', 'I', 'N', 'D'); o->native = s->native; o->ntex = s->ntex; o->interval = s->interval;
    o->active = (s->active > 0 && s->active <= s->ntex) ? s->active : s->ntex;
    memcpy(o->tex, s->tex, sizeof o->tex);
    if (o->ntex == 2 && o->tex[0] && o->tex[1]) {
        const tex_t *a = CTX(o->tex[0]), *b = CTX(o->tex[1]);
        uintptr_t lo = (uintptr_t)a->mem, hi = (uintptr_t)b->mem;
        if (lo && hi && a->L.size && b->L.size && a->pool && b->pool && !a->pool->vp && !b->pool->vp)
            o->independent_pair = lo <= hi ? hi - lo >= a->L.size : lo - hi >= b->L.size;
    }
    for (int i = 0; i < o->ntex; i++) if (o->tex[i]) mtl_xv_window_tex(CTX(o->tex[i])->serial);
    LOG("[nvn] WindowInitialize swap chain %d textures, interval %d, first %dx%d format %#x", o->ntex, o->interval,
        o->ntex && o->tex[0] ? (int)CTX(o->tex[0])->d.width : 0, o->ntex && o->tex[0] ? (int)CTX(o->tex[0])->d.height : 0, o->ntex && o->tex[0] ? CTX(o->tex[0])->d.format : 0);
    return 1;
}
static int window_interval(const win_t *o);
NVN(nvnWindowGetPresentInterval, int, const NVNwindow *w) { return window_interval((const win_t *)w); }   // Link's Awakening reads it back every frame
NVN(nvnWindowSetPresentInterval, void, NVNwindow *w, int v) {
#if defined(DM_SNAPRYU)
    const int max_itv = nvnh_opt(NVNH_OPT_MAX_PRESENT_ITV);
    if (max_itv > 0 && v > max_itv) {
        static _Atomic int told;
        if (!atomic_exchange(&told, 1)) LOG("[nvn] present interval %d asked for, kept at %d (SNAPRYU_MAX_PRESENT_INTERVAL; logged once)", v, max_itv);
        v = max_itv;
    }
#endif
    if (((win_t *)w)->interval != v) { module_t *m = module_of(__builtin_return_address(0));
        LOG("[nvn] the game sets present interval %d → %d (from %s+%#llx)", ((win_t *)w)->interval, v, m ? m->name : "?", m ? (unsigned long long)((uint64_t)__builtin_return_address(0) - (uint64_t)m->base) : 0ULL); }
    ((win_t *)w)->interval = v;
}
NVN(nvnWindowSetCrop, void, NVNwindow *w, int x, int y, int ww, int hh) {
    win_t *o = (win_t *)w; int v[4] = {x, y, ww, hh};
    if (memcmp(o->crop, v, sizeof v)) LOG("[nvn] WindowCrop %d,%d %dx%d", x, y, ww, hh);
    memcpy(o->crop, v, sizeof v);
}
NVN(nvnWindowGetCrop, void, const NVNwindow *w, NVNrectangle *r) {   // Bayonetta 3 reads it back every few frames; before any SetCrop it is the whole first texture, as NVN starts it
    const win_t *o = (const win_t *)w;
    if (o->crop[2] > 0 && o->crop[3] > 0) { r->x = o->crop[0]; r->y = o->crop[1]; r->width = o->crop[2]; r->height = o->crop[3]; return; }
    r->x = r->y = 0; r->width = o->ntex && o->tex[0] ? (int)CTX(o->tex[0])->d.width : 0; r->height = o->ntex && o->tex[0] ? (int)CTX(o->tex[0])->d.height : 0;
}
static void trow(uint64_t f, const char *name, double v);
static void set_time_constraint(uint64_t period_ns);
static void rt_comp_tick(uint64_t period_ns);
static double g_rt_comp_ms;   // Currently declared real-time computation amount (ms; 0 = not declared)
static double g_rt_period_ms;
static void sleep_until_ns(uint64_t dl);
static uint64_t present_period(const win_t *o);
static uint64_t rt_period_ns(const win_t *o, uint64_t period);
static int present_itv(const win_t *o);
static int win_itv_eff(int v);   // bak122: the interval presentation follows (2 at least while LSFG is on)
static int link_ready(const win_t *o);
static int link_wait(const win_t *o, uint64_t timeout_ns);
int mtl_link_ready(int ticks);
int mtl_present_wait_timeout(uint64_t tk, uint64_t timeout_ns);
__attribute__((weak)) void dm_main_yield_stats(uint64_t *n, uint64_t *ns) { *n = 0; *ns = 0; }   // The host's hle_thread.c provides the ground truth; 0 in graphics unit tests
__attribute__((weak)) uint32_t dm_guest_work_qos(unsigned *count) { if (count) *count = 0; return QOS_CLASS_UNSPECIFIED; }
int mtl_probe_ramp_on(void);   // nvn_mtl.m: DM_FSTEP_PROBE_RAMP (default on; ab with DM_AB)
__attribute__((weak)) void dm_yield_top(char *out, size_t n) { if (n) snprintf(out, n, "-"); }   // hle_thread.c: the threads that yielded most since the last call; none in graphics unit tests
void (*nvnh_thread_cpu_hook)(char *out, size_t n, double secs);   // cpudiag (SNAPRYU_THREADCPU=1): the guest threads' CPU from Eden's scheduler (core/nvn/sv1.cpp ThreadCpuLine)
__attribute__((weak)) void dm_thread_cpu(char *out, size_t n, double secs) { if (nvnh_thread_cpu_hook) { nvnh_thread_cpu_hook(out, n, secs); return; } (void)secs; if (n) snprintf(out, n, "-"); }   // hle_thread.c: guest-thread CPU by Switch priority band since the last call
void mtl_res_stats(char *out, size_t n);
void mtl_barrier_stats(uint64_t *skip, uint64_t *full);
extern uint32_t mtl_present_qos(void);
static uint64_t g_frame;
static _Atomic uint64_t g_acq_wait_ns, g_pq_wait_ns;   // Accumulated display-link wait / wait for the present queue to return, recorded per frame at present
static uint64_t g_fs_start, g_fs_wait;   // frame step (fstep_tick): when the first acquire wait after a present finished (the frame's start, 0 = none yet), and its pacing wait (under g_acq_mu)
uint64_t dm_nvn_frame_count(void) { return g_frame; }
extern uint64_t g_t0_ns;   // Host process start point (main.c; same base as the UIMSG timestamps)
static pthread_mutex_t g_fcap_mu = PTHREAD_MUTEX_INITIALIZER;
static long g_fcap_gen = -1;
static uint64_t g_fcap_step = ~0ull, g_fcap_next;
static uint64_t fps_cap_refresh_locked(void) {   // SNAPRYU_FPS_CAP=<fps>: steady original rate for frame generation
    long gen = dm_env_gen;
    if (gen != g_fcap_gen || g_fcap_step == ~0ull) {
        g_fcap_gen = gen;
        const double fps = dm_env_f64("SNAPRYU_FPS_CAP", 0.0);
        const uint64_t want = fps >= 1.0 ? (uint64_t)(1e9 / fps) : 0;
        if (want != g_fcap_step) {
            g_fcap_step = want;
            g_fcap_next = 0;
            if (g_fcap_step) LOG("[nvn] fps_cap: the game is held to %.1f fps (SNAPRYU_FPS_CAP, live)", fps);
        }
    }
    return g_fcap_step;
}
static int fps_cap_ready(void) {
    pthread_mutex_lock(&g_fcap_mu);
    const uint64_t step = fps_cap_refresh_locked(), next = g_fcap_next;
    pthread_mutex_unlock(&g_fcap_mu);
    return !step || now_ns() >= next;
}
static int fps_cap_wait_until(uint64_t deadline, int *waited) {
    pthread_mutex_lock(&g_fcap_mu);
    const uint64_t step = fps_cap_refresh_locked(), target = g_fcap_next;
    pthread_mutex_unlock(&g_fcap_mu);
    if (!step) return 1;
    const uint64_t now = now_ns();
    if (target > now) {
        if (waited) *waited = 1;
        if (deadline < target) {
            if (deadline > now) sleep_until_ns(deadline);
            return 0;
        }
        s52_pace(target);
        sleep_until_ns(target);
    }
    pthread_mutex_lock(&g_fcap_mu);
    if (g_fcap_step == step) {
        const uint64_t end = now_ns();
        const uint64_t base = target > end ? target : end;
        g_fcap_next = base + step;
    }
    pthread_mutex_unlock(&g_fcap_mu);
    return 1;
}
// Deferred WindowAcquireTexture wait: real NVN returns a texture index immediately and signals texture_available_sync once the display releases that slot.
// sead::GameFrameworkNx games (Super Mario Bros. Wonder S2 main+0x1bba10) call AcquireTexture, record draw commands, measure CPU frame time, and only then call
// nvnSyncWait(acquire_sync, -1); sleeping inside AcquireTexture inflated their CPU stopwatch to 33.3 ms and locked dynamic present interval at 2 (30 FPS).
// DM_NVN_DEFER_ACQUIRE=0 restores synchronous pacing inside AcquireTexture.
enum { ACQ_RING_N = 256, ACQ_RING_MASK = ACQ_RING_N - 1 };
#define ACQ_SEQ_MASK ((1ull << 52) - 1)
typedef struct {
    uint64_t id;
    win_t *win;
    uint64_t avail, ticket, orig_ticket, gpu_fence, render_fence;
    int win_interval;
    uint8_t indep_pair, paced, pacing, done;
} acq_slot_t;
static acq_slot_t g_acq_ring[ACQ_RING_N];
static uint64_t g_acq_seq;
static pthread_mutex_t g_acq_mu = PTHREAD_MUTEX_INITIALIZER;   // strict leaf mutex
static pthread_cond_t g_acq_cv = PTHREAD_COND_INITIALIZER;
static int g_det_pace = -1;
static uint64_t g_det_step, g_det_last;
static void det_pace_init_locked(void) {
    if (g_det_pace < 0) {
        const char *e = getenv("DM_DETCLOCK_PACE"), *d = getenv("DM_DETCLOCK");
        g_det_step = d ? strtoull(d, 0, 0) : 0;
        g_det_pace = (e && atoi(e) && g_det_step) ? 1 : 0;
    }
}
static int defer_acq_on(void) {
    const char *e = getenv("DM_NVN_DEFER_ACQUIRE");
    const uint64_t tid = nvnh_title_id();
    const int on = (e && *e) ? (e[0] != '0') : (tid == 0x040015100B514001ULL);
    static uint64_t logged_tid = ~0ull;
    static int logged_on = -1;
    if (tid != logged_tid || on != logged_on) {
        logged_tid = tid;
        logged_on = on;
        LOG("[nvn] WindowAcquireTexture wait %s for title %016llx (DM_NVN_DEFER_ACQUIRE)",
            on ? "deferred onto NVNsync" : "synchronous in AcquireTexture",
            (unsigned long long)tid);
    }
    return on;
}
static inline uint64_t acq_rem_ns(uint64_t timeout_ns, uint64_t deadline) {
    if (timeout_ns == UINT64_MAX) return UINT64_MAX;
    if (!timeout_ns) return 0;
    const uint64_t now = now_ns();
    return now >= deadline ? 0 : deadline - now;
}
static int acq_pace_ready(const win_t *o, uint64_t at) {
    if (!dm_detclock_enabled()) {
        const int snap = mtl_snap_on();
        if (s50_nopace()) {}
        else if (snap && mtl_link_active() && mtl_link_stalled()) { if (at > now_ns()) return 0; }
        else if (mtl_link_active()) { if (!link_ready(o)) return 0; }
        else { if (at > now_ns()) return 0; }
        if (!fps_cap_ready()) return 0;
    } else {
        pthread_mutex_lock(&g_acq_mu);
        det_pace_init_locked();
        const int ready = !(g_det_pace && g_det_last && now_ns() < g_det_last + g_det_step);
        pthread_mutex_unlock(&g_acq_mu);
        if (!ready) return 0;
    }
    return 1;
}
static int acq_pace_do(win_t *o, uint64_t at, uint64_t timeout_ns, uint64_t deadline, int *waited) {
    const uint64_t now = dm_detclock_enabled() ? guest_ns() : now_ns();
    const uint64_t wait = at > now ? at - now : 0;
    uint64_t pace_ns = 0;
    if (!dm_detclock_enabled()) {
        const uint64_t period = present_period(o), p0 = now_ns();
        const int snap = mtl_snap_on();
        if (s50_nopace()) {}
        else if (snap && mtl_link_active() && mtl_link_stalled()) {
            if (wait) { *waited = 1; if (deadline < at) { sleep_until_ns(deadline); return 0; } sleep_until_ns(at); }
        } else if (mtl_link_active()) {
            const uint64_t lt = period ? 2 * period : 33333333ull;
            if (!link_ready(o)) *waited = 1;
            const uint64_t pace_to = deadline < at ? deadline : at;
            if (pace_to > now_ns()) s52_pace(pace_to);
            if (timeout_ns < lt) {
                if (!link_wait(o, timeout_ns)) return 0;
            } else if (!link_wait(o, lt)) {
                const uint64_t n2 = now_ns();
                if (at > n2) { *waited = 1; if (deadline < at) { sleep_until_ns(deadline); return 0; } sleep_until_ns(at); }
            }
        } else if (wait) {
            *waited = 1;
            const uint64_t pace_to = deadline < at ? deadline : at;
            s52_pace(pace_to);
            if (deadline < at) { sleep_until_ns(deadline); return 0; }
            sleep_until_ns(at);
        }
        if (!fps_cap_wait_until(deadline, waited)) return 0;
        pace_ns = now_ns() - p0;
    } else {
        pthread_mutex_lock(&g_acq_mu);
        det_pace_init_locked();
        const int dp = g_det_pace;
        const uint64_t dstep = g_det_step, dlast = g_det_last;
        pthread_mutex_unlock(&g_acq_mu);
        if (dp) {
            const uint64_t t = now_ns();
            if (dlast && t < dlast + dstep) {
                const uint64_t target = dlast + dstep;
                *waited = 1;
                if (deadline < target) { sleep_until_ns(deadline); return 0; }
                sleep_until_ns(target);
            }
            pthread_mutex_lock(&g_acq_mu);
            g_det_last = now_ns();
            pthread_mutex_unlock(&g_acq_mu);
        }
    }
    pace_ns += mtl_snap_acquire_wait();
    atomic_fetch_add(&g_acq_wait_ns, wait);
    const uint64_t woke = wait ? now_ns() : at;
    trow(g_frame, "@late_ms", woke > at ? (woke - at) / 1e6 : 0);
    pthread_mutex_lock(&g_acq_mu);
    if (!g_fs_start) { g_fs_start = now_ns(); g_fs_wait = pace_ns; }
    pthread_mutex_unlock(&g_acq_mu);
    return 1;
}
static int acq_wait_run(uint64_t id, uint64_t timeout_ns, int *waited, uint64_t *gpu_fence_out) {
    if (!(id & ACQ_ID_TAG)) { if (gpu_fence_out) *gpu_fence_out = 0; return 1; }
    const uint64_t start = now_ns();
    const uint64_t deadline = timeout_ns == UINT64_MAX || timeout_ns > UINT64_MAX - start ? UINT64_MAX : start + timeout_ns;
    acq_slot_t *slot = &g_acq_ring[id & ACQ_RING_MASK];
    pthread_mutex_lock(&g_acq_mu);
    for (;;) {
        if (slot->id != id) {
            if (gpu_fence_out) *gpu_fence_out = 0;
            pthread_mutex_unlock(&g_acq_mu);
            return 1;
        }
        if (slot->done) {
            if (gpu_fence_out) *gpu_fence_out = slot->gpu_fence;
            pthread_mutex_unlock(&g_acq_mu);
            return 1;
        }
        if (!slot->pacing) break;
        if (!timeout_ns) { pthread_mutex_unlock(&g_acq_mu); return 0; }
        const uint64_t now = now_ns();
        if (now >= deadline) { pthread_mutex_unlock(&g_acq_mu); return 0; }
        *waited = 1;
        const uint64_t slice = deadline == UINT64_MAX ? 1000000ull : (deadline - now < 1000000ull ? deadline - now : 1000000ull);
        int (*ks)(uint64_t) = atomic_load(&s52_ksleep_fn);
        if (ks) {
            pthread_mutex_unlock(&g_acq_mu);
            const int slept = ks(slice);
            pthread_mutex_lock(&g_acq_mu);
            if (slept) continue;
        }
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        const uint64_t ns = (uint64_t)dl.tv_nsec + slice;
        dl.tv_sec += (time_t)(ns / 1000000000ull);
        dl.tv_nsec = (long)(ns % 1000000000ull);
        pthread_cond_timedwait(&g_acq_cv, &g_acq_mu, &dl);
    }
    const int has_win = slot->win != NULL;
    const int win_itv = win_itv_eff(has_win ? slot->win->interval : slot->win_interval);   // bak122
    slot->win_interval = win_itv;
    const uint64_t at = slot->avail;
    uint64_t tk = slot->ticket, gf = slot->gpu_fence;
    const int paced = slot->paced;
    if (gpu_fence_out) *gpu_fence_out = gf;
    if (!has_win) {
        slot->ticket = 0;
        slot->done = 1;
        pthread_cond_broadcast(&g_acq_cv);
        pthread_mutex_unlock(&g_acq_mu);
        return 1;
    }
    win_t pace_win = {0};
    pace_win.interval = win_itv;
    if (!paced) slot->pacing = 1;
    pthread_mutex_unlock(&g_acq_mu);

    if (!timeout_ns && ((!paced && !acq_pace_ready(&pace_win, at)) || (tk && !mtl_present_done(tk)))) {
        if (!paced) {
            pthread_mutex_lock(&g_acq_mu);
            if (slot->id == id) { slot->pacing = 0; pthread_cond_broadcast(&g_acq_cv); }
            pthread_mutex_unlock(&g_acq_mu);
        }
        return 0;
    }

    int ok = 1;
    if (!paced) {
        ok = acq_pace_do(&pace_win, at, acq_rem_ns(timeout_ns, deadline), deadline, waited);
        pthread_mutex_lock(&g_acq_mu);
        if (slot->id == id) {
            slot->pacing = 0;
            if (ok) slot->paced = 1;
            tk = slot->done ? 0 : slot->ticket;
            pthread_cond_broadcast(&g_acq_cv);
        } else {
            tk = 0;
        }
        pthread_mutex_unlock(&g_acq_mu);
    }
    if (ok && tk) {
        if (!mtl_present_done(tk)) *waited = 1;
        const uint64_t rem = acq_rem_ns(timeout_ns, deadline);
        const uint64_t w0 = now_ns();
        if (rem == UINT64_MAX) { s53_present_wait(tk); mtl_present_wait(tk); ok = 1; }
        else { s53_present_wait_cap(tk, rem); ok = mtl_present_wait_timeout(tk, acq_rem_ns(timeout_ns, deadline)); }
        if (ok) atomic_fetch_add(&g_pq_wait_ns, now_ns() - w0);
    }
    if (gpu_fence_out) *gpu_fence_out = gf;

    if (ok) {
        pthread_mutex_lock(&g_acq_mu);
        if (slot->id == id && !slot->done) {
            if (slot->win && slot->win->pending_acq == id) slot->win->pending_acq = 0;
            slot->ticket = 0;
            slot->win = NULL;
            slot->gpu_fence = gf;
            slot->done = 1;
            pthread_cond_broadcast(&g_acq_cv);
        } else if (slot->id == id && gpu_fence_out) {
            *gpu_fence_out = slot->gpu_fence;
        }
        pthread_mutex_unlock(&g_acq_mu);
    }
    return ok;
}
static void acq_ensure_present_returned(uint64_t id) {
    if (!(id & ACQ_ID_TAG)) return;
    acq_slot_t *slot = &g_acq_ring[id & ACQ_RING_MASK];
    pthread_mutex_lock(&g_acq_mu);
    const uint64_t tk = (slot->id == id && !slot->done) ? slot->ticket : 0;
    pthread_mutex_unlock(&g_acq_mu);
    if (!tk) return;

    if (!mtl_present_done(tk)) {
        const uint64_t w0 = now_ns();
        dm_host_work++;
        mtl_present_wait(tk);
        dm_host_work--;
        atomic_fetch_add(&g_pq_wait_ns, now_ns() - w0);
    }

    pthread_mutex_lock(&g_acq_mu);
    if (slot->id == id) slot->ticket = 0;
    pthread_mutex_unlock(&g_acq_mu);
}
static NVNwindowAcquireTextureResult s49i_nvnWindowAcquireTexture(NVNwindow *w, NVNsync *s, int *idx);
NVN(nvnWindowAcquireTexture, NVNwindowAcquireTextureResult, NVNwindow *w, NVNsync *s, int *idx) { uint64_t t49 = s49n_begin(); NVNwindowAcquireTextureResult r49 = s49i_nvnWindowAcquireTexture(w, s, idx); s49n_end(S49N_ACQUIRE, t49); return r49; }   // s49
static NVNwindowAcquireTextureResult s49i_nvnWindowAcquireTexture(NVNwindow *w, NVNsync *s, int *idx) {
    win_t *o = (win_t *)w;
    pthread_mutex_lock(&g_acq_mu);
    const uint64_t prev_acq = o->pending_acq;
    o->pending_acq = 0;
    pthread_mutex_unlock(&g_acq_mu);
    if (prev_acq) { int dummy = 0; acq_wait_run(prev_acq, UINT64_MAX, &dummy, NULL); }

    const int nact = (o->active > 0 && o->active <= o->ntex) ? o->active : o->ntex;
    *idx = nact ? o->next++ % nact : 0;
    if (!dm_detclock_enabled()) {
        static uint64_t rt_period;
        const uint64_t period = present_period(o), rtp = rt_period_ns(o, period);
        if (rtp && rt_period != rtp) { rt_period = rtp; set_time_constraint(rtp); }
        rt_comp_tick(rtp);
    }
    uint64_t at = 0, tk = 0, rf = 0;
    pthread_mutex_lock(&g_acq_mu);
    if (*idx >= 0 && *idx < 4) {
        at = o->avail[*idx];
        tk = o->ticket[*idx];
        o->ticket[*idx] = 0;
        rf = o->render_fence[*idx];
    }
    pthread_mutex_unlock(&g_acq_mu);

    uint64_t af = nvn_fence_now();
    if (atomic_load_explicit(&g_acq_hw, memory_order_relaxed) && nact >= 3 && nact <= 4 && atomic_load(&g_pf_win) == (uintptr_t)o) {
        const uint64_t pf = atomic_load(&g_pf_fence[(*idx + 1) % nact]);
        if (pf < af) af = pf;
    }

    if (!s || !defer_acq_on()) {
        const uint64_t p0 = now_ns();
        int dummy = 0;
        acq_pace_do(o, at, UINT64_MAX, UINT64_MAX, &dummy);
        if (tk) {
            const uint64_t w0 = now_ns();
            s53_present_wait(tk);
            mtl_present_wait(tk);
            atomic_fetch_add(&g_pq_wait_ns, now_ns() - w0);
        }
        if (s) {
            sync_t *so = (sync_t *)s;
            atomic_store_explicit(&so->fenced, 0u, memory_order_release);
            atomic_store_explicit(&so->fence, af, memory_order_relaxed);
            atomic_store_explicit(&so->fenced, 2u, memory_order_release);
            slog("WindowAcquireTexture", s, *idx, af, (now_ns() - p0) / 1e6);
        }
        return NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS;
    }

    pthread_mutex_lock(&g_acq_mu);
    const uint64_t seq = ++g_acq_seq;
    unsigned ridx = (unsigned)(seq & ACQ_RING_MASK);
    for (unsigned k = 0; k < ACQ_RING_N; k++) {
        const unsigned cand = (ridx + k) & ACQ_RING_MASK;
        if (!g_acq_ring[cand].pacing) { ridx = cand; break; }
    }
    const uint64_t acq_id = ACQ_ID_TAG | ((seq & ACQ_SEQ_MASK) << 8) | ridx;
    acq_slot_t *slot = &g_acq_ring[ridx];
    *slot = (acq_slot_t){
        .id = acq_id,
        .win = o,
        .avail = at,
        .ticket = tk,
        .orig_ticket = tk,
        .gpu_fence = af,
        .render_fence = rf,
        .win_interval = win_itv_eff(o->interval),   // bak122
        .indep_pair = (uint8_t)(o->independent_pair != 0),
        .paced = 0,
        .pacing = 0,
        .done = 0,
    };
    o->pending_acq = acq_id;
    pthread_mutex_unlock(&g_acq_mu);

    sync_t *so = (sync_t *)s;
    atomic_store_explicit(&so->fenced, 0u, memory_order_release);
    atomic_store_explicit(&so->fence, acq_id, memory_order_relaxed);
    atomic_store_explicit(&so->fenced, 4u, memory_order_release);
    slog("WindowAcquireTexture (deferred)", s, *idx, af, 0);
    return NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS;
}
NVN(nvnWindowFinalize, void, NVNwindow *w) {
    win_t *o = (win_t *)w;
    pthread_mutex_lock(&g_acq_mu);
    for (int i = 0; i < ACQ_RING_N; i++) {
        if (g_acq_ring[i].win == o) {
            g_acq_ring[i].win = NULL;
            g_acq_ring[i].ticket = 0;
            g_acq_ring[i].done = 1;
        }
    }
    o->pending_acq = 0;
    for (int i = 0; i < 4; i++) o->ticket[i] = 0;
    o->magic = 0;
    pthread_cond_broadcast(&g_acq_cv);
    pthread_mutex_unlock(&g_acq_mu);
}
// The older API (NVN 53, Super Mario 3D World + Bowser's Fury): the queue waits for the texture on the GPU and no sync object is handed out. The host replays in submission order, so later commands already come after earlier presents; the same as WindowAcquireTexture without a sync object
NVN(nvnQueueAcquireTexture, NVNqueueAcquireTextureResult, NVNqueue *q, NVNwindow *w, int *idx) {
    (void)q; return h_nvnWindowAcquireTexture(w, NULL, idx) == NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS ? (NVNqueueAcquireTextureResult)0 : (NVNqueueAcquireTextureResult)1;
}

// Frame boundary: on each present, print / write to disk the call count of each NVN function for this frame
static uint64_t g_prev[NVN_NFUNC];
static FILE *g_tsv;
static void dump_frame(void) {
    static int inited, nframes = 3, calls = 1;
    if (!inited) {
        inited = 1;
        const char *e = getenv("DM_NVN_FRAMES"); if (e) nframes = atoi(e);
        const char *c = getenv("DM_NVN_TSV_CALLS"); if (c) calls = atoi(c);   // 0 = write only the @ timing rows (pulling files from a real device has a size limit, and the call-count rows take about 2/3)
        const char *t = getenv("DM_NVN_TSV"); if (t && !(g_tsv = fopen(t, "w"))) LOG("[RED] cannot open %s", t);
        if (g_tsv) fprintf(g_tsv, "# kind: nvn-per-frame  value = call count when name is an NVN function name; names starting with @ are timing probes (ms / count)\nframe\tname\tvalue\n");
    }
    uint64_t total = 0; unsigned nfn = 0;
    char line[8192]; size_t o = 0; line[0] = 0;
    if (!nvn_counting()) { if (!g_frame) LOG("[nvn] call counts off (DM_NVN_COUNT=1 turns them on)"); g_frame++; cs_dump(); goto counts_done; }
    for (unsigned i = 0; i < NVN_NFUNC; i++) {
        uint64_t c = atomic_load(&nvn_slot[i].cnt), d = c - g_prev[i];
        g_prev[i] = c;
        if (!d) continue;
        total += d; nfn++;
        if (g_tsv && calls) fprintf(g_tsv, "%llu\t%s\t%llu\n", g_frame, nvn_names[i], d);
        if (g_frame <= (uint64_t)nframes && o < sizeof line - 96) o += snprintf(line + o, sizeof line - o, " %s=%llu", nvn_names[i] + 3, d);
    }
    if (g_tsv) fflush(g_tsv);
    if (g_frame <= (uint64_t)nframes) LOG("[nvn] %s %llu: %u functions %llu calls |%s", g_frame ? "frame" : "init", g_frame, nfn, total, line);
    else if (g_frame % 300 == 0) LOG("[nvn] frame %llu: %u functions %llu calls", g_frame, nfn, total);
    g_frame++; cs_dump();
counts_done:
    // Every 300 frames read resident memory and hand it to the graphics layer to print the memory readout line (mtl_mem_stat, low frequency, capped). Memory watchdog: when resident memory exceeds the cap, log a failure and exit on its own. On by default only on the Mac host (24 GB: runaway host memory
    // drags the whole machine into a kernel panic, which happened twice with other programs on the same machine), or set for tests with DM_MEM_CAP_GB=<integer>; the player's iOS app has no cap (exiting before the system kills it is pointless and only adds another kind of crash)
    if (g_frame % 300 == 0) {
        static long cap = -2; if (cap == -2) cap = (long)dm_env_i64("DM_MEM_CAP_GB", DM_MEM_CAP_DEFAULT_GB);
        if (dm_mem_diag_on() || cap > 0) {
            task_vm_info_data_t vi; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &cnt) == KERN_SUCCESS) {
                unsigned long long mb = (unsigned long long)(vi.phys_footprint >> 20);
                if (dm_mem_diag_on()) { void mtl_mem_stat(unsigned long long, unsigned long long); mtl_mem_stat(g_frame, mb); }
                if (cap > 0 && mb > (unsigned long long)cap * 1024) { LOG("[RED] memory watchdog: resident %llu MB over the limit of %ld GB (frame %llu), exiting", mb, cap, (unsigned long long)g_frame); _exit(86); }
            }
        }
    }
    dm_guest_frame_tick();   // Deterministic guest clock (DM_DETCLOCK, host hle_os.c): each present advances a fixed step; a no-op when not enabled
    dm_cheats_present();   // Atmosphère cheat files (hle_cheats.c): enabled cheats apply once per presented frame; the ~60 Hz idle thread only covers gaps
}
// ---------- Timing instrumentation (per-frame rows written to DM_NVN_TSV: frame / @metric / value; every 300 frames a summary of p50 / p95 / max) ----------
#define TWIN 300
static double g_tw[6][TWIN]; static unsigned g_tn[6];
static double g_pres_iv[TWIN]; static unsigned g_presn;   // Present interval (ms; -1 = dropped by the system, 0 = no reading)
static double g_pres_exp[TWIN], g_pres_exp_last;   // how long that frame should have stayed on screen (ms, pres_expect_ms); the last one for slow_emit
// The hold (60 Hz vsyncs) each present was given, by present number. On-screen intervals are read 8 presents late, so each is judged against the holds of its own presents:
// with the frame step at 2 vsyncs every frame stays 33.3 ms, which is not a dropped frame
static uint8_t g_hold_ring[16];
static int fstep_hz(void);
static double pres_expect_ms(uint64_t n) {   // the interval between presents n - 1 and n shows frame n - 1: the display link holds it for its own present's hold, the Mac pacer spaces present n by n's, so the larger of the two
    int k = g_hold_ring[n % 16] > g_hold_ring[(n - 1) % 16] ? g_hold_ring[n % 16] : g_hold_ring[(n - 1) % 16];
    double held = (k ? k : 1) * 1000.0 / fstep_hz(), tgt = 1000.0 / mtl_fps_target();   // at least one frame period of the target (33.3 ms when the game itself asks for 30)
    return held > tgt ? held : tgt;
}
__attribute__((weak)) double dm_brightness_now(void) { return -1; }
__attribute__((weak)) void dm_perf_present(double iv_ms) { (void)iv_ms; }   // Default (unit tests); strong definition in the host's diag.c: always-on performance record perf.txt
uint64_t dm_nvn_sub_cpu_ns(void) { return atomic_load(&g_cum_sub_cpu_ns); }   // Cumulative CPU nanoseconds of submit (excluding present)
__attribute__((weak)) int dm_thermal_now(void) { return -1; }   // Default (Mac); overridden by iOS front_ios.m   // default (Mac); the strong definition in the iOS front end front_ios.m overrides it
__attribute__((weak)) int dm_low_power_now(void) { return 0; }   // Low Power Mode (iOS front_ios.m); off on the Mac
// Per-frame ring for the long-frame log (GPU time only arrives 8 frames late, so store first and judge later)
#define LFN 16
typedef struct { uint64_t f; double fr, nv, t_s, make_ms, up_mb, up_ms; unsigned pso, lib, up, rup, hy; } lf_rec;   // hy: draws with a hybrid (pulling) pipeline
static lf_rec g_lf[LFN];
__attribute__((weak)) void dm_longframe_note(const char *what) { LOG("[longframe] %s", what); }   // Default (graphics unit tests); the strong definition in the host's diag.c adds scene context and writes perf.txt
extern void mtl_create_ns(uint64_t *lib_ns, uint64_t *pso_ns); extern void mtl_hybrid_stats(uint64_t *draws, uint64_t *made, uint64_t *none); extern uint64_t mtl_upload_bytes(void); extern void mtl_pkg_stats(uint64_t *uploads, uint64_t *reuploads);
static const char *const g_tname[6] = {"frame time", "frame work", "NVN submit+present", "GPU", "translation layer recording", "translation layer submit"};
static void tpush(int k, double v) { g_tw[k][g_tn[k]++ % TWIN] = v; }
// Thermal attribution (iOS DM_HEAT): per-frame GPU milliseconds are kept in a separate ring, taking the mean / p95 "since the last read" (at most the last HRN frames), without interfering with the timing summary's 300-frame window
#define HRN 1024
static double g_hr[HRN]; static uint64_t g_hn, g_hn_read;
static int dcmp(const void *a, const void *b);
void nvn_gpu_recent(double *avg, double *p95, unsigned *n) {
    uint64_t hi = g_hn, lo = g_hn_read > hi ? hi : g_hn_read; if (hi - lo > HRN) lo = hi - HRN; g_hn_read = hi;
    unsigned c = (unsigned)(hi - lo); static double v[HRN]; double s = 0;
    for (unsigned i = 0; i < c; i++) { v[i] = g_hr[(lo + i) % HRN]; s += v[i]; }
    qsort(v, c, sizeof *v, dcmp); *n = c; *avg = c ? s / c : -1; *p95 = c ? v[(c * 95) / 100 < c ? (c * 95) / 100 : c - 1] : -1;
}
static int dcmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
// Power over the window since the last summary, for the whole process: CPU energy (task_energy in nJ, Apple silicon), CPU time (100% = one core) and the share of it on performance cores,
// wakeups per second (interrupt / out of platform idle), GPU time per second (task_gpu_utilisation), thermal state, and the guest threads that yielded most (hle_thread.c);
// then render-target traffic per frame (attachment load / store bytes, passes that load and store everything, stores saved by DM_NVN_UNWRITTEN_DC) and guest-thread CPU by Switch priority
static void power_line(uint64_t frame) {
    static uint64_t pt, pe, pcpu, pp, piw, ppw, pg, pf, pld, pst, pfu, pudc; static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    task_power_info_v2_data_t pw; mach_msg_type_number_t n = TASK_POWER_INFO_V2_COUNT;
    if (task_info(mach_task_self(), TASK_POWER_INFO_V2, (task_info_t)&pw, &n) != KERN_SUCCESS) {
        // r88: no power accounting (Windows): still the guest threads' CPU and the threads that yielded or spun most, per window
        static uint64_t wt, wf; uint64_t tn = now_ns(); char tc[2400], yt[192];
        if (wt && tn > wt) {
            double s = (tn - wt) / 1e9; dm_thread_cpu(tc, sizeof tc, s); dm_yield_top(yt, sizeof yt);
            LOG("[nvn] threads up to frame %llu (%.1f fps): CPU %s; yielded most %s", (unsigned long long)frame, frame > wf ? (frame - wf) / s : 0.0, tc, yt);
        } else { dm_thread_cpu(tc, sizeof tc, 1); dm_yield_top(yt, sizeof yt); }   // the first call only takes the baselines
        wt = tn; wf = frame; return;
    }
    uint64_t t = now_ns(), cpu = (pw.cpu_energy.total_user + pw.cpu_energy.total_system) * tb.numer / tb.denom, p = pw.task_ptime * tb.numer / tb.denom;
#if defined(__arm64__)
    uint64_t e = pw.task_energy;
#else
    uint64_t e = 0;
#endif
    uint64_t iw = pw.cpu_energy.task_interrupt_wakeups, idw = pw.cpu_energy.task_platform_idle_wakeups, g = pw.gpu_energy.task_gpu_utilisation;
    if (pt && t > pt) { double s = (t - pt) / 1e9; char yt[192]; dm_yield_top(yt, sizeof yt);
        double nf = frame > pf ? (double)(frame - pf) : 1;   // per frame: the fair comparison when one build holds the frame rate better than another
        LOG("[nvn] power up to frame %llu: CPU energy %.2f W, %.1f mJ per frame (%.1f fps); CPU %.0f%% (100 = one core), %.0f%% of it on performance cores; wakeups %.0f/s (out of platform idle %.0f); GPU %.1f ms/s; thermal %d; top yielders: %s", frame,
            (e - pe) / 1e9 / s, (e - pe) / 1e6 / nf, nf / s, (cpu - pcpu) / 1e7 / s, cpu > pcpu ? 100.0 * (double)(p - pp) / (double)(cpu - pcpu) : 0, (iw - piw) / s, (idw - ppw) / s, (g - pg) / 1e6 / s, dm_thermal_now(), yt);
        char rs[400]; mtl_res_stats(rs, sizeof rs); static uint64_t pbs, pbf; uint64_t bs, bf; mtl_barrier_stats(&bs, &bf);
        uint64_t mtl_cut_count(void), mtl_copy_cut_count(void), mtl_blit_splits(void); void mtl_ubd_stats(uint64_t *, uint64_t *); static uint64_t pcut, pccut, pbsp, pud, puc; uint64_t cut = mtl_cut_count(), ccut = mtl_copy_cut_count(), bsp = mtl_blit_splits(), ud, uc; mtl_ubd_stats(&ud, &uc);
        void mtl_ubp_stats(uint64_t *, uint64_t *, uint64_t *); static uint64_t ppm, ppr, ppf; uint64_t pm, pr, pf_; mtl_ubp_stats(&pm, &pr, &pf_);
        void mtl_lc_stats(uint64_t *, uint64_t *); static uint64_t plt, pll; uint64_t lt, ll; mtl_lc_stats(&lt, &ll);
        void mtl_ubp_why(uint64_t w[5]); static uint64_t pw5[5]; uint64_t w5[5]; mtl_ubp_why(w5);
        uint64_t ld, st, fu, udc = mtl_udc_saved_bytes(); mtl_bw(&ld, &st, &fu);
        void mtl_sm_stats(uint64_t *, uint64_t *, uint64_t *); static uint64_t psmp, psmc, psmw; uint64_t smp, smc, smw; mtl_sm_stats(&smp, &smc, &smw);
        void mtl_cshoist_stats(uint64_t *, uint64_t *, uint64_t *); static uint64_t pchm, pchd, pchs[8]; uint64_t chm, chd, chs[8]; mtl_cshoist_stats(&chm, &chd, chs);
        LOG("[nvn] residency set up to frame %llu: %s; draw-pass entry barriers full %llu / saved %llu; split submits %llu (%llu after buffer → texture copies); passes broken by copies / buffer updates %llu; in-pass uniform updates deferred %llu, passes ended to land them for a read %llu, partly covered blocks read from memory %llu (cached %llu, refused %llu: other GPU writes %llu, earlier submission running %llu, copy or fill queued %llu, size %llu, unreadable %llu); waiting clears taken by a later pass %llu, landed in passes of their own %llu; slice-merged passes %llu (layer switches taken in %llu, waits for an amplified pipeline %llu); compute dispatches moved ahead of their pass %llu (sampling its depth %llu; "
            "scans stopped by a draw %llu, a dispatch %llu, a read of its writes %llu, depth written before it %llu, another op %llu); attachments per frame load %.0f MB / store %.0f MB, load-all store-all passes %.0f, saved by not storing unwritten attachments %.1f MB", frame, rs, (unsigned long long)(bf - pbf), (unsigned long long)(bs - pbs),
            (unsigned long long)(cut - pcut), (unsigned long long)(ccut - pccut), (unsigned long long)(bsp - pbsp), (unsigned long long)(ud - pud), (unsigned long long)(uc - puc), (unsigned long long)(pm - ppm), (unsigned long long)(pr - ppr), (unsigned long long)(pf_ - ppf), (unsigned long long)(w5[1] - pw5[1]), (unsigned long long)(w5[2] - pw5[2]), (unsigned long long)(w5[3] - pw5[3]), (unsigned long long)(w5[0] - pw5[0]), (unsigned long long)(w5[4] - pw5[4]), (unsigned long long)(lt - plt), (unsigned long long)(ll - pll), (unsigned long long)(smp - psmp), (unsigned long long)(smc - psmc), (unsigned long long)(smw - psmw), (unsigned long long)(chm - pchm), (unsigned long long)(chd - pchd),
            (unsigned long long)(chs[1] - pchs[1]), (unsigned long long)(chs[2] - pchs[2]), (unsigned long long)(chs[3] - pchs[3]), (unsigned long long)(chs[7] - pchs[7]), (unsigned long long)(chs[5] - pchs[5]),
            (ld - pld) / 1048576.0 / nf, (st - pst) / 1048576.0 / nf, (fu - pfu) / nf, (udc - pudc) / 1048576.0 / nf); pbs = bs; pbf = bf; pcut = cut; pccut = ccut; pbsp = bsp; pud = ud; puc = uc; ppm = pm; ppr = pr; ppf = pf_; memcpy(pw5, w5, sizeof pw5); plt = lt; pll = ll; psmp = smp; psmc = smc; psmw = smw; pchm = chm; pchd = chd; memcpy(pchs, chs, sizeof pchs);
        void mtl_geohoist_stats(uint64_t *, uint64_t *, uint64_t *); static uint64_t pgh, pgr, pgs[6]; uint64_t gh, gr, gs[6]; mtl_geohoist_stats(&gh, &gr, gs);
        if (gh != pgh || gr != pgr) LOG("[nvn] geometry hoist up to frame %llu: %llu draws prepared ahead of their pass in %llu runs; runs ended by a raster read %llu, a draw that cannot be passed %llu, the table %llu, a kernel or capture hazard %llu, a draw not lean %llu, another op %llu",
            frame, (unsigned long long)(gh - pgh), (unsigned long long)(gr - pgr), (unsigned long long)(gs[0] - pgs[0]), (unsigned long long)(gs[1] - pgs[1]), (unsigned long long)(gs[2] - pgs[2]),
            (unsigned long long)(gs[3] - pgs[3]), (unsigned long long)(gs[4] - pgs[4]), (unsigned long long)(gs[5] - pgs[5]));
        pgh = gh; pgr = gr; memcpy(pgs, gs, sizeof pgs);
        void mtl_geomesh_stats(uint64_t *, uint64_t *, uint64_t *, uint64_t *, uint64_t *); static uint64_t pmn, pmw, prd, prn, pre[4]; uint64_t mn, mw, rd, rn, re[4]; mtl_geomesh_stats(&mn, &mw, &rd, &rn, re);
        if (mn != pmn || mw != pmw) LOG("[nvn] geometry mesh draws up to frame %llu: %llu, and %llu through the compute path while their pipelines were built; %llu of them in %llu runs (one dispatch each), ended by an operation %llu, another draw %llu, the pass end %llu, a full table %llu",
            frame, (unsigned long long)(mn - pmn), (unsigned long long)(mw - pmw), (unsigned long long)(rd - prd), (unsigned long long)(rn - prn),
            (unsigned long long)(re[0] - pre[0]), (unsigned long long)(re[1] - pre[1]), (unsigned long long)(re[2] - pre[2]), (unsigned long long)(re[3] - pre[3]));
        pmn = mn; pmw = mw; prd = rd; prn = rn; memcpy(pre, re, sizeof pre);
        void mtl_fb_stats(uint64_t *, uint64_t *, uint64_t *, uint64_t *); static uint64_t pfs, pfr, pft, pfw; uint64_t fs_, fr, ft, fw; mtl_fb_stats(&fs_, &fr, &ft, &fw);   // same-pass feedback (nvn_mtl.m fb_prepare)
        if (fs_ != pfs || fr != pfr || ft != pft) LOG("[nvn] same-pass feedback up to frame %llu, per frame: %.1f snapshots taken, %.1f draws reused one, %.1f read the tile (%.1f waited for their pipeline)",
            frame, (fs_ - pfs) / nf, (fr - pfr) / nf, (ft - pft) / nf, (fw - pfw) / nf);
        pfs = fs_; pfr = fr; pft = ft; pfw = fw;
        char tc[900]; dm_thread_cpu(tc, sizeof tc, s);
        LOG("[nvn] threads up to frame %llu: CPU %s", frame, tc); }
    else { char yt[192], rs[400], tc[900]; dm_yield_top(yt, sizeof yt); mtl_res_stats(rs, sizeof rs); dm_thread_cpu(tc, sizeof tc, 1); }   // the first call only takes the baselines
    pt = t; pe = e; pcpu = cpu; pp = p; piw = iw; ppw = idw; pg = g; pf = frame; mtl_bw(&pld, &pst, &pfu); pudc = mtl_udc_saved_bytes();
}
static void tsummary(uint64_t frame) {
    char line[1024]; size_t o = 0;
    for (int k = 0; k < 6; k++) {
        unsigned n = g_tn[k] < TWIN ? g_tn[k] : TWIN; if (!n) continue;
        double v[TWIN]; memcpy(v, g_tw[k], n * sizeof *v); qsort(v, n, sizeof *v, dcmp);
        o += snprintf(line + o, sizeof line - o, " %s p50 %.2f / p95 %.2f / max %.2f ms (%u frames);", g_tname[k], v[n / 2], v[(n * 95) / 100 < n ? (n * 95) / 100 : n - 1], v[n - 1], n);
    }
    LOG("[nvn] timing up to frame %llu:%s", frame, line);
    { void mtl_pso_line(char *, size_t); char pl[1024]; mtl_pso_line(pl, sizeof pl); LOG("[nvn] pipelines up to frame %llu: %s", frame, pl); }
    double tgt = 1000.0 / mtl_fps_target();   // milliseconds one frame should take: 16.7 at 60 fps, 33.3 when the game itself asks for 30 (the over-time / dropped-frame counts below use it)
    { unsigned n = g_tn[0] < TWIN ? g_tn[0] : TWIN, over = 0; double v[TWIN];   // frame interval gets its own line (M1 baseline): number of frames longer than one frame period in this window and p99
      if (n) { memcpy(v, g_tw[0], n * sizeof *v); qsort(v, n, sizeof *v, dcmp); for (unsigned i = 0; i < n; i++) over += v[i] > tgt;
        LOG("[nvn] frame interval up to frame %llu: >%.1fms %u / %u frames, p99 %.2f ms", frame, tgt, over, n, v[(n * 99) / 100 < n ? (n * 99) / 100 : n - 1]); } }
    { unsigned n = g_presn < TWIN ? g_presn : TWIN, k = 0, drop = 0, discard = 0; double v[TWIN];   // on-screen present: dropped frame = on screen longer than its hold × 1.5 (pres_expect_ms) or discarded
      for (unsigned i = 0; i < n; i++) { double x = g_pres_iv[i]; if (x < 0) { drop++; discard++; } else if (x > 0) { v[k++] = x; drop += x > g_pres_exp[i] * 1.5; } }
      task_vm_info_data_t vi; mach_msg_type_number_t vc = TASK_VM_INFO_COUNT; double fp = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &vc) == KERN_SUCCESS ? vi.phys_footprint / 1048576.0 : -1;
      double br = dm_brightness_now();   // footprint / brightness are carried on the on-screen present row: does not depend on the tick-entry observation gate (camp runs have it too)
      if (k) { qsort(v, k, sizeof *v, dcmp); LOG("[nvn] on-screen up to frame %llu: %u frames, dropped %u (discarded %u), p99 %.2f ms; footprint %.0f MiB; brightness %.2f; thermal %d", frame, k + discard, drop, discard, v[(k * 99) / 100 < k ? (k * 99) / 100 : k - 1], fp, br, dm_thermal_now()); }
      g_presn = 0; }
    power_line(frame);
    { static uint64_t prev[6], pf; uint64_t v[6]; mtl_vbuf_stats(&v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
      if (pf && frame > pf) { double nf = (double)(frame - pf);
          LOG("[nvn] vertex bindings up to frame %llu: per frame address lookups %.0f / reused %.0f, vertex table writes %.0f / skipped %.0f, streams not 4-byte aligned copied %.1f (%.2f MB)", frame,
              (v[0] - prev[0]) / nf, (v[1] - prev[1]) / nf, (v[2] - prev[2]) / nf, (v[3] - prev[3]) / nf, (v[4] - prev[4]) / nf, (v[5] - prev[5]) / nf / 1048576.0); }
      memcpy(prev, v, sizeof prev); pf = frame; }
    { static uint64_t pi, pc, pd, pf; uint64_t ci = atomic_load(&g_cum_sub_instr), cc = atomic_load(&g_cum_sub_cpu_ns), ps_, dr_; mtl_stats(&ps_, &dr_);   // translation layer
      if (pf && frame > pf && dr_ > pd) LOG("[nvn] translation up to frame %llu: %.0f instructions per draw, submit per frame %.2f M instructions / CPU %.3f ms, %.0f draws per frame", frame,
          (double)(ci - pi) / (double)(dr_ - pd), (ci - pi) / 1e6 / (double)(frame - pf), (cc - pc) / 1e6 / (double)(frame - pf), (double)(dr_ - pd) / (double)(frame - pf));
      { static uint64_t py, pk, pw; uint64_t cy = atomic_load(&g_cum_sub_cyc), ck = atomic_load(&g_cum_sub_sys_ns), cw = atomic_load(&g_cum_sub_wall_ns);
        if (pf && frame > pf && ci > pi && cy > py) { double nf = (double)(frame - pf), cyc = (double)(cy - py), cpu = (double)(cc - pc);
          qos_class_t qc = QOS_CLASS_UNSPECIFIED; int rp = 0; pthread_get_qos_class_np(pthread_self(), &qc, &rp);
          uint64_t aw = 0, ag = 0; int an = 0; void mtl_alloc_stats(uint64_t *, uint64_t *, int *); mtl_alloc_stats(&aw, &ag, &an);
          static uint64_t pyn, pyns; uint64_t yn = 0, yns = 0; dm_main_yield_stats(&yn, &yns);
          LOG("[nvn] translation detail up to frame %llu: submit per frame %.2f M cycles (%.2f cycles per instruction), CPU %.3f ms of which kernel %.3f ms, wall clock %.3f ms; mean clock %.2f GHz (cycles / CPU time); this thread's QoS %#x; allocator pools %d, GPU waits so far %llu; real-time declared computation %.2f ms; main thread yields per frame %.0f / %.3f ms", frame,
              cyc / 1e6 / nf, cyc / (double)(ci - pi), cpu / 1e6 / nf, (double)(ck - pk) / 1e6 / nf, (double)(cw - pw) / 1e6 / nf, cpu > 0 ? cyc / cpu : 0, (unsigned)qc, an, (unsigned long long)aw, g_rt_comp_ms, (double)(yn - pyn) / nf, (double)(yns - pyns) / 1e6 / nf); pyn = yn; pyns = yns; }
        if (frame % 300 == 0) { unsigned wn = 0; uint32_t wq = dm_guest_work_qos(&wn); thread_extended_info_data_t xi; mach_msg_type_number_t xc = THREAD_EXTENDED_INFO_COUNT; int okx = thread_info(pthread_mach_thread_np(pthread_self()), THREAD_EXTENDED_INFO, (thread_info_t)&xi, &xc) == KERN_SUCCESS;
            thread_time_constraint_policy_data_t tp; mach_msg_type_number_t tc = THREAD_TIME_CONSTRAINT_POLICY_COUNT; boolean_t def = 0; int rt_live = thread_policy_get(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&tp, &tc, &def) == KERN_SUCCESS && !def;   // def = 1: the real-time policy is not in effect (never set / revoked)
            LOG("[nvn] thread policy: main thread real-time computation %.2f ms / period %.2f ms, real-time policy %s, current priority %d (base %d, policy %d); %u worker threads QoS %#x; present QoS %#x", g_rt_comp_ms, g_rt_period_ms, rt_live ? "in effect" : "not in effect", okx ? xi.pth_curpri : -1, okx ? xi.pth_priority : -1, okx ? xi.pth_policy : -1, wn, wq, mtl_present_qos()); }
        py = cy; pk = ck; pw = cw; }
      pi = ci; pc = cc; pd = dr_; pf = frame; }
    uint64_t up, re, es = mtl_pkg_edge_skips(), fa, pr; mtl_pkg_stats(&up, &re); nvn_dirty_stats(&fa, &pr);
    LOG("[nvn] packaged textures: first uploads %llu, re-uploads on pool content change %llu, writes beside a texture only (not re-uploaded) %llu; write-protection faults %llu, pages unprotected before host writes %llu; missed %llu (cumulative); CPU-written textures alive %u", up, re, es, fa, pr, mtl_pkg_miss(), mtl_cpu_tex_count());
    memset(g_tn, 0, sizeof g_tn);
}
// DM_SLOWFRAME=1 (test switch, read over the log port on a real device): per-frame timings are first stored in a ring of the last 16 frames; dropped frames are judged 8 frames late (GPU / on-screen present times are back by then),
// and only for dropped frames is one line "[slowframe]\t<frame number>\t@<name>=<value>..." written to the log, plus one denominator line every 300 frames. No per-frame file is written: the log tee fsyncs every line, and writing line by line would disturb the readings
#define SRN 16
static struct { uint64_t f; int n; const char *k[64]; double v[64]; } g_sr[SRN];
static int g_slow = -1;
static int slow_on(void) { if (g_slow < 0) g_slow = dm_env_bool("DM_SLOWFRAME", 0); return g_slow; }
static int frame_rec(void) { return g_tsv || slow_on(); }
static void trow(uint64_t f, const char *name, double v) {
    if (g_tsv) fprintf(g_tsv, "%llu\t%s\t%.3f\n", f, name, v);
    if (slow_on()) { __typeof__(g_sr[0]) *r = &g_sr[f % SRN]; if (r->f != f) { r->f = f; r->n = 0; } if (r->n < 64) { r->k[r->n] = name; r->v[r->n++] = v; } }
}
static double srow(uint64_t f, const char *name, double dflt) {
    __typeof__(g_sr[0]) *r = &g_sr[f % SRN];
    if (r->f == f) for (int i = 0; i < r->n; i++) if (!strcmp(r->k[i], name)) return r->v[i];
    return dflt;
}
// Dropped-frame definition: on-screen present interval > the frame's hold (pres_expect_ms: 16.7 ms at 60 fps, 33.3 ms at 30 or with the frame step at 2 vsyncs) ×1.5 or −1; without a window (no on-screen present time) fall back to the present call interval
static void slow_emit(uint64_t f) {
    static uint64_t judged, slow;
    double pm = srow(f, "@presented_ms", 0), fr = srow(f, "@frame_ms", 0), lim = (g_pres_exp_last > 0 ? g_pres_exp_last : 1000.0 / mtl_fps_target()) * 1.5;   // called right after that frame's interval was recorded
    int has = mtl_has_window(), bad = has ? (pm > lim || pm < 0) : fr > lim;
    if (has ? pm != 0 : fr != 0) judged++;
    if (bad) {
        slow++;
        char b[4096]; size_t o = snprintf(b, sizeof b, "[slowframe]\t%llu", f);
        __typeof__(g_sr[0]) *r = &g_sr[f % SRN];
        for (int i = 0; i < r->n && o < sizeof b - 64; i++) o += snprintf(b + o, sizeof b - o, "\t%s=%.3f", r->k[i], r->v[i]);
        double m = 0; for (uint64_t p = f >= 3 ? f - 3 : 0; p < f; p++) { double x = srow(p, "@frame_ms", 0); if (x > m) m = x; }
        snprintf(b + o, sizeof b - o, "\t@prev3_max_frame_ms=%.3f", m);
        fprintf(stderr, "%s\n", b);
    }
    if (f % 300 == 0) fprintf(stderr, "[slowframe]\t#\tup to frame %llu\tjudged=%llu\tslow=%llu\tcriterion=%s\n", f, judged, slow, has ? "on-screen interval" : "present call interval (no window)");
}
// Declaration for the time-constraint (real-time) thread: period = present period, constraint = period, computation = the CPU time this thread actually needs per frame.
// The computation used to be hard-coded at 2 ms, while the game main thread (game logic + recording + submit replay) takes about 10 ms per frame when hot - a 5× gap between declared and actual:
// a real-time thread that exceeds its declared computation gets demoted by the system, and the performance controller also sets frequency from the declaration (this declaration is how the system learns the frame deadline and the workload).
// DM_RT_COMP=<ms> fixes the declaration; default auto = every 120 frames take the larger of 1.25 × the p90 and 1.1 × the peak of this thread's per-frame CPU time and re-declare if it differs from the declared value by > 15% (capped at 0.9 × period).
// DM_RT=0 leaves the acquire thread on the standard policy (its QoS only), for power A/B: the real-time declaration is how the performance controller learns the frame deadline, and it may hold the clock up for it
static int rt_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_RT"); v = !(e && !strcmp(e, "0")); if (!v) LOG("[nvn] DM_RT=0: the present thread gets no time-constraint policy (QoS only)"); } return v; }
static void set_time_constraint_comp(uint64_t period_ns, uint64_t comp_ns) {
    if (!rt_on()) return;
    static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    if (comp_ns < 1000000ull) comp_ns = 1000000ull; if (comp_ns > period_ns * 9 / 10) comp_ns = period_ns * 9 / 10;
    thread_time_constraint_policy_data_t p = {
        .period = (uint32_t)(period_ns * tb.denom / tb.numer), .computation = (uint32_t)(comp_ns * tb.denom / tb.numer),
        .constraint = (uint32_t)(period_ns * tb.denom / tb.numer), .preemptible = 1};
    kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&p, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    if (kr == KERN_SUCCESS) { g_rt_comp_ms = comp_ns / 1e6; g_rt_period_ms = period_ns / 1e6; }
    LOG("[nvn] present thread time-constraint policy (period %.3f ms, computation %.3f ms) %s", period_ns / 1e6, comp_ns / 1e6, kr == KERN_SUCCESS ? "set" : "failed to set");
}
static int rt_comp_fixed_ms(void) { static int v = -2; if (v == -2) { const char *e = getenv("DM_RT_COMP"); v = e && *e && strcmp(e, "auto") ? atoi(e) : -1; } return v; }   // −1 = auto
// The fixed value, or in auto mode the computation declared so far (auto's starting value of 2 ms only the first time): a reset to 2 ms at each period change under-declared the thread until the next p90
static void set_time_constraint(uint64_t period_ns) { int f = rt_comp_fixed_ms(); set_time_constraint_comp(period_ns, f > 0 ? (uint64_t)f * 1000000ull : g_rt_comp_ms > 0 ? (uint64_t)(g_rt_comp_ms * 1e6) : 2000000ull); }
// Called every frame at acquire: records this thread's CPU time since the last call; in auto mode re-declares based on p90
static void rt_comp_tick(uint64_t period_ns) {
    if (rt_comp_fixed_ms() > 0 || !period_ns || !g_rt_comp_ms) return;
    static uint64_t last; static double win[120]; static int n;
    uint64_t c = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); if (!last) { last = c; return; }
    win[n++] = (double)(c - last) / 1e6; last = c;
    if (n < 120) return;
    double v[120]; memcpy(v, win, sizeof v); qsort(v, 120, sizeof *v, dcmp); n = 0;
    // Also the window's peak: every frame that ran past the declaration stalled the thread for 30–60 ms. Dark Souls Remastered's render thread needs 1.9–2.0 ms a frame with one or
    // two frames in 120 near 4.4 ms; declared at 2.5 ms (p90 × 1.25) it stalled about once a second, at 30 fps and at 60; declared above the peak it held 60 fps at the same CPU energy
    double p90 = v[107], comp = fmax(p90 * 1.25, v[119] * 1.1), cap = period_ns * 0.9 / 1e6; if (comp > cap) comp = cap; if (comp < 1) comp = 1;
    if (comp > g_rt_comp_ms * 1.15 || comp < g_rt_comp_ms * 0.85) set_time_constraint_comp(period_ns, (uint64_t)(comp * 1e6));
}
static void sleep_until_ns(uint64_t dl) {   // absolute time on the monotonic clock
    static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    uint64_t now = now_ns(); if (dl <= now) return;
    mach_wait_until(mach_absolute_time() + (dl - now) * tb.denom / tb.numer);
}
// Present is fixed at 60 Hz: the adaptive mechanism stepped down at frame 60 in 24/24 real-device logs and never came back up, so for this phase 60 fps is the hard floor.
// DM_PRESENT_HZ=0 (uncapped frame rate) serves only as an explicit performance profiling switch: some of the game's UI logic counts frames (with the same save, uncapped gives
// 4181 SaveIndicatorPanel entries and capped at 60 fps gives 0, which matches the ground truth), so uncapped is a semantically wrong way to run and must not be used as a criterion / cross-check / default. Unit tests set it directly with nvn_present_config
static _Atomic int g_hz = -1, g_display_mode;
static int g_manual_pacing; // published by the release store to g_hz
static _Atomic int g_game_itv = 1;   // when pacing by the game's interval, the interval the game currently sets (in game mode 2 = 30 fps; nvn_game_fps reports it to the graphics layer, which sets the display link from it)
void nvn_present_config(int hz, int display_mode) { atomic_store_explicit(&g_display_mode, display_mode, memory_order_relaxed); atomic_store_explicit(&g_hz, hz, memory_order_release); }
static _Atomic uint64_t g_itv2_since;   // start of the game's current run of even intervals >= 2 (now_ns; 0 = it is 1 or odd now)
// The frame rate the game itself asks for: 30 in game mode when the present interval has been 2 (or another even interval) for a full second (the display link follows at 30 Hz, mtl_fps_target), otherwise 60; back to 60 at once when the interval returns to 1 or turns odd.
// An odd interval has no whole number of 30 Hz ticks: interval 3 took (3 + 1) / 2 = 2 ticks (mtl_link_wait_tick), 66.7 ms a frame where the game asked for 50 (Donkey Kong Bananza, which steps 2 → 3 when its GPU
// time passes 33 ms, ran at 15 fps for 20). On the 60 Hz link it takes its 3 ticks.
// The one-second hold: Mario 1.2.1 picks the interval from the previous frame's time (main+0xcfd24), setting 2 for the frame after a slow one and then 1 again (123 times in two minutes on an iPhone). Following that frame by frame would flap the display-link mode;
//   a single interval-2 frame is instead kept on screen for its own period by the display-link callback, and the next acquire waits as many ticks (mtl_link_wait_tick, nvn_mtl.m), without changing the mode
// Frame step (patch_nso.py FRAME_STEP: Tears of the Kingdom 1.4.3, Breath of the Wild 1.9.0): the game no longer picks an interval. The host hands it each frame's step in whole vsyncs
// (fstep_tick, nvn_fstep.h) and presents follow the hold k it decides with it
__attribute__((weak)) uint8_t *dm_fps_state;   // loader.c; graphics unit tests have no loader
__attribute__((weak)) void dm_fps_lock_tick(void) {}   // hle_fpslock.c: engine frame limits in game memory (Monster Hunter Rise); graphics unit tests have no host
static int g_engine_stub = 1;   // the weak dm_fps_lock_engine's answer, for graphics unit tests (t_nvn sets it)
__attribute__((weak)) int dm_fps_lock_engine(void) { return g_engine_stub; }   // hle_fpslock.c: the host writes fps_target into an engine limiter of this main
__attribute__((weak)) void dm_ue_cvar_tick(void) {}   // hle_uecvar.c: Unreal's texture streaming pool (profile ue_texture_pool)
__attribute__((weak)) int dm_movie_playing(void) { return 0; }   // hle_movie.c: a movie's pictures are being handed out; graphics unit tests have no movie decoder
// Thermal cap (iOS): while the device is thermally serious or worse (NSProcessInfo thermalState >= 2) the frame step holds 30 fps, and it goes back to the cap after the device
// has been fair or better for THERMAL_CALM_NS, so it does not flap. At "serious" iOS caps the GPU clock to about a third: Breath of the Wild's vistas (about 3,000 G-buffer draws)
// then took 17-26 ms a frame and dropped a frame in most windows; a steady 30 instead also lets the device cool. DM_THERMAL_CAP=0 turns it off; the Mac reports no thermal state
#define THERMAL_CALM_NS 30000000000ull
static int thermal_capped(void) {
    // Acquire, present and the display-link configuration can ask on different
    // threads. Serialize the sample and its recovery timer as one transition;
    // take the clock inside the lock so samples cannot arrive out of order.
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static int on = -1, capped; static uint64_t last, calm_since;
    pthread_mutex_lock(&mu);
    if (on < 0) { const char *e = getenv("DM_THERMAL_CAP"); on = !(e && !strcmp(e, "0")); }
    if (on) {
        uint64_t now = now_ns();
        if (now - last >= 1000000000ull) {   // the thermal state is read once a second
            last = now;
            int th = dm_thermal_now();
            if (th >= 2) { calm_since = 0; if (!capped) { capped = 1; LOG("[nvn] thermal state %d: the frame step holds 30 fps until the device is fair again for %llu s (DM_THERMAL_CAP=0 turns this off)", th, THERMAL_CALM_NS / 1000000000ull); } }
            else if (capped) { if (!calm_since) calm_since = now; else if (now - calm_since >= THERMAL_CALM_NS) { capped = 0; LOG("[nvn] thermal state %d for %llu s: back to the frame rate cap", th, THERMAL_CALM_NS / 1000000000ull); } }
        }
    }
    int result = capped;
    pthread_mutex_unlock(&mu);
    return result;
}
// 120 fps (profile fps_max 120, DM_FPS_TARGET=120): an engine limiter the host writes (hle_fpslock.c) follows the frame step, counted here in ticks of 1/120 s: hold 1 is 120 fps, hold 2 is 60.
// A game may step by its target whatever the frames really take (Fire Emblem Fortune's Weave: 60.0 / target a frame), so a target of 120 at 70 frames a second is a game at 58% speed, and
// on a 60 Hz screen at half speed: late frames step the hold up (nvn_fstep.h), the target follows the hold, and the game's step stays what the screen shows. The cap is 60 on a screen
// below 120 Hz, while a movie plays (its pictures are paced for the Switch's 30 and 60) and under the thermal cap. No window (headless): nothing limits the rate but the pacer's clock.
// A game with a frame step state page is out: its stubs hand the game whole vsyncs of 1/60 s
static int g_fps_high = -1;
static _Atomic int g_high_cap = 60;
static int fps_high(void) {
    int v = __atomic_load_n(&g_fps_high, __ATOMIC_RELAXED);
    if (v < 0) {
        const char *e = getenv("DM_FPS_TARGET"); int t = e ? atoi(e) : DM_GAME_FPS_TARGET;
        v = t == 120 && DM_GAME_FPS_MAX >= 120 && !dm_fps_state && dm_fps_lock_engine();
        if (t == 120 && DM_GAME_FPS_MAX >= 120 && !v) LOG("[RED] [nvn] 120 fps: this main has %s, so it runs at 60", dm_fps_state ? "a frame step in whole vsyncs" : "no engine frame limit the host writes");
        __atomic_store_n(&g_fps_high, v, __ATOMIC_RELAXED);
    }
    return v;
}
static int fstep_hz(void) { return fps_high() ? 120 : 60; }   // the ticks the frame step counts in
// Once per present: what the screen and the game's state allow now, and a display link at the rate the screen can show (DM_PRESENT_LINK keeps its own choice)
static void high_cap_tick(void) {
    static int win = -1, link_env = -1;
    if (win < 0) { win = mtl_display_hz() != 0; link_env = getenv("DM_PRESENT_LINK") != NULL; }
    int ok = !win || front_screen_max_fps() >= 120, cap = ok && !dm_movie_playing() && !thermal_capped() ? 120 : 60;
    static int was; if (cap != was) { LOG("[nvn] 120 fps: cap %d → %d fps (%s)", was, cap, cap == 120 ? "the screen shows it" : !ok ? "the screen is below 120 Hz" : dm_movie_playing() ? "movie playing" : "thermal state serious"); was = cap; }
    atomic_store(&g_high_cap, cap);
    if (!link_env) mtl_link_mode_set(ok ? 2 : 1);
}
static int fps_step_cap(void) {
    if (!dm_fps_state) return fps_high() ? atomic_load(&g_high_cap) : 0;
    uint32_t b = __atomic_load_n((uint32_t *)dm_fps_state, __ATOMIC_RELAXED); float t; memcpy(&t, &b, sizeof t);
    if (t <= 0) return 0;
    // Movies and a 30 fps target still need thermal samples: heat must reset the
    // calm interval, and cooling during those caps counts towards recovery.
    int thermal = thermal_capped();
    return dm_movie_playing() || t <= 30 || thermal ? 30 : 60;   // a movie: its player takes a picture per game frame, paced for the Switch's 30 (hle_movie.c)
}
static int fstep_on(void) { return fps_step_cap() != 0; }   // the host decides the steps in whole vsyncs
// Engine-native frame limiters have no frame-step state page. Their requested
// cap still governs presentation, even when the profile uses display pacing.
// Without a limiter the host writes (dm_fps_lock_engine) nothing makes the game
// follow the cap, so the game's own present interval stays: a fixed-step game
// presented at a cap it does not step by runs fast or slow.
static int g_present_cap = -1;
static int fps_present_cap(void) {
    if (dm_fps_state || fps_high()) return fps_step_cap();
    if (g_present_cap < 0) {
        const char *e=getenv("DM_FPS_TARGET");int t=e?atoi(e):DM_GAME_FPS_TARGET;
        g_present_cap=t==30||t==60?t:t==120?60:0;   // 120 here: not this game's (fps_high), so it runs at 60
        if (g_present_cap && !dm_fps_lock_engine()) {
            LOG("[nvn] present cap %d fps (%s) not applied: this main has neither a frame step nor an engine frame limit the host writes, so the game's own present interval stays", g_present_cap, e ? "DM_FPS_TARGET" : "game profile fps_target");
            g_present_cap=0;
        }
    }
    return g_present_cap;
}
static nvn_fstep g_fs;   // present thread only
static nvn_fgpu g_fg;   // the GPU time at kmin and at the current hold (nvn_fstep_gpu_slowed)
static _Atomic int g_fs_k;   // the hold presentation follows (0 = not decided yet)
// The display link runs at 30 Hz at a 30 cap, except while the game fixes its own step at 1 (BotW's VFR override)
int nvn_fps_high_now(void) { return atomic_load(&g_fs_k) == 1 ? 120 : 60; }   // hle_fpslock.c: the target of the next game frame, from the hold in force
int nvn_game_fps(void) { int c = fps_present_cap(); if (c) return c == 30 && atomic_load(&g_fs_k) == 1 && fstep_on() ? 60 : c; uint64_t s = atomic_load(&g_itv2_since); return g_hz > 0 && !g_display_mode && s && now_ns() >= s + 1000000000ull ? 30 : 60; }
static void present_cfg(const win_t *o) {
    if (atomic_load_explicit(&g_hz, memory_order_acquire) >= 0) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (atomic_load_explicit(&g_hz, memory_order_relaxed) >= 0) {
        pthread_mutex_unlock(&mu);
        return;
    }
    int scr = mtl_display_hz();
    const char *e = getenv("DM_PRESENT_HZ");
    const int hz = e ? atoi(e) : fstep_hz();
    if (!hz) LOG("[nvn] [WARNING] DM_PRESENT_HZ=0: frame rate uncapped, frame pacing unlike the device, UI logic may drift (for profiling only, not for verdicts / cross-checks)");
    const char *m = getenv("DM_PRESENT_INTERVAL");
    const int dmode = m ? !strcmp(m, "display") : DM_GAME_PRESENT_DISPLAY;
    g_manual_pacing = e != NULL || m != NULL;
    atomic_store_explicit(&g_display_mode, dmode, memory_order_relaxed);
    atomic_store_explicit(&g_hz, hz, memory_order_release);
    pthread_mutex_unlock(&mu);
    LOG("[nvn] present tick %d Hz, interval mode %s (%s; present interval set by the game %d; %s)", hz, dmode ? "display (one frame per tick, a cut)" : "game (original semantics)",
        m ? "DM_PRESENT_INTERVAL" : "game profile present_interval", o->interval, scr > 0 ? "window" : "no window");
}
// bak122 (12-07): while LSFG frame generation is on (SnapRYU's nvn_eden_lsfg_on: the setting on and not paused by the hotkey), presentation follows
// interval 2 at least: DK asks for 1 (60 fps) and was only held near 30 by the LSFG presents, unevenly (frames of 16-100 ms; frame-to-frame swings over
// 10 ms 266-304 a minute in runs 104731 / 105232), so LSFG doubled an uneven 30. With interval 2 the host paces the game's acquire at 33.3 ms itself.
// The game still reads back its own interval (window_interval). Not on a SnapRYU without the export: as before. Logs each change.
#if defined(DM_SNAPRYU)
#include <dlfcn.h>
static int lsfg_min_itv(void) {
    static int (*fn)(void);
    static _Atomic int looked;
    if (!atomic_load_explicit(&looked, memory_order_acquire)) {
        fn = (int (*)(void))dlsym(RTLD_DEFAULT, "nvn_eden_lsfg_on");
        atomic_store_explicit(&looked, 1, memory_order_release);
        LOG("[nvn] bak122: present interval 2 while LSFG is on %s", fn ? "(nvn_eden_lsfg_on found)" : "off (SnapRYU has no nvn_eden_lsfg_on)");
    }
    return fn && fn() ? 2 : 0;
}
#else
static int lsfg_min_itv(void) { return 0; }
#endif
static int bananza_turnip(void) {
#if defined(DM_SNAPRYU) && defined(_WIN32)
    extern int g_vk_turnip;
    return g_vk_turnip && nvnh_title_id() == 0x040074A01BF12000ULL;
#else
    return 0;
#endif
}
// A faster interval requested by Bananza is still reported to the guest.
// Only the host's frame cadence is limited, and only while LSFG is active.
static int lsfg_hold_on(void) {
    static _Atomic int on = -1;
    int v = atomic_load(&on);
    if (v < 0) {
        const char *e = getenv("DM_LSFG_ITV2");
        v = e ? atoi(e) != 0 : bananza_turnip() && !g_manual_pacing && !dm_detclock_enabled();
        atomic_store(&on, v);
        LOG("[nvn] minimum interval 2 while LSFG is active: %s (%s)", v ? "on" : "off", e ? "DM_LSFG_ITV2" : "automatic");
    }
    return v;
}
static int win_itv_eff(int v) {
    const int game = v > 0 ? v : 1, min = lsfg_hold_on() ? lsfg_min_itv() : 0, eff = game < min ? min : game;
    static _Atomic int told = -1;
    const int held = eff != game;
    if (atomic_exchange(&told, held) != held) LOG("[nvn] bak122: %s", held ? "LSFG on: present interval held at 2 (the game asks for 1)" : "present interval as requested");
    return eff;
}
static int present_itv(const win_t *o) { int c = fps_present_cap(), k = atomic_load(&g_fs_k); return c ? (k && fstep_on() ? k : fstep_hz() / c) : g_display_mode ? 1 : win_itv_eff(o->interval); }   // vsyncs per frame that presentation follows (bak122: win_itv_eff)
static int window_interval(const win_t *o) { present_cfg(o); return g_display_mode ? present_itv(o) : o->interval; }
static int g_link_hz_was, g_link_rate_was, g_link_rem;   // protected by g_acq_mu
static int link_ready(const win_t *o) {
    if (fps_high()) { int t = (present_itv(o) * mtl_link_rate() + 119) / 120; return mtl_link_ready(t < 1 ? 1 : t); }
    const int hz = g_display_mode && !fps_present_cap() && g_hz > 60 ? g_hz : 0, rate = mtl_link_rate();
    if (hz) {
        pthread_mutex_lock(&g_acq_mu);
        const int rem = hz == g_link_hz_was && rate == g_link_rate_was ? g_link_rem : 0;
        pthread_mutex_unlock(&g_acq_mu);
        const int ticks = rate > hz ? (rem + rate) / hz : 1;
        return mtl_link_ready(ticks);
    }
    return mtl_link_ready(present_itv(o));
}
static int link_wait(const win_t *o, uint64_t timeout_ns) {
    if (fps_high()) { int t = (present_itv(o) * mtl_link_rate() + 119) / 120; return mtl_link_wait_ticks(t < 1 ? 1 : t, timeout_ns); }
    const int hz = g_display_mode && !fps_present_cap() && g_hz > 60 ? g_hz : 0, rate = mtl_link_rate();
    if (hz) {
        pthread_mutex_lock(&g_acq_mu);
        const int rem = hz == g_link_hz_was && rate == g_link_rate_was ? g_link_rem : 0;
        pthread_mutex_unlock(&g_acq_mu);
        int ticks = 1, nrem = rem;
        if (rate > hz) { nrem += rate; ticks = nrem / hz; nrem %= hz; }
        const int ok = mtl_link_wait_ticks(ticks, timeout_ns);
        if (ok) { pthread_mutex_lock(&g_acq_mu); g_link_hz_was = hz; g_link_rate_was = rate; g_link_rem = nrem; pthread_mutex_unlock(&g_acq_mu); }
        return ok;
    }
    pthread_mutex_lock(&g_acq_mu);
    if (g_link_hz_was || g_link_rate_was != rate) { g_link_rem = 0; g_link_hz_was = 0; g_link_rate_was = rate; }
    pthread_mutex_unlock(&g_acq_mu);
    return mtl_link_wait_tick(present_itv(o), timeout_ns);
}
// Bananza on Turnip: keep interval 2 at its native 30 Hz by default.
// Allow a lower test limit only while LSFG is active.
static int bananza_lsfg_pacing(int itv, int hz) {
#if defined(DM_SNAPRYU) && defined(_WIN32)
    if (itv != 2 || hz != 60 || !bananza_turnip() || !lsfg_hold_on()) return 0;
    if (g_manual_pacing || dm_detclock_enabled() || fps_present_cap()) return 0;
    static _Atomic long gen_seen = -1;
    static _Atomic int rate = 30;
    const long gen = dm_env_gen;
    if (gen != atomic_load_explicit(&gen_seen, memory_order_acquire)) {
        const int r = dm_env_int("DM_VK_DK_LSFG_HZ", 30);
        atomic_store(&rate, r >= 20 && r <= 30 ? r : 30);
        atomic_store_explicit(&gen_seen, gen, memory_order_release);
    }
    const int target = lsfg_min_itv() == 2 ? atomic_load(&rate) : 0;
    static _Atomic int logged = -1;
    if (atomic_exchange(&logged, target) != target)
        LOG("[nvn] Bananza Turnip interval 2: %s at %d Hz", target ? "LSFG pair pacing" : "normal pacing", target ? target : 30);
    return target;
#else
    (void)itv;
    (void)hz;
    return 0;
#endif
}
static uint64_t present_period(const win_t *o) {
    present_cfg(o);
    int was = atomic_load(&g_game_itv), want = win_itv_eff(o->interval);   // bak122
    if (want != was) {
        atomic_store(&g_game_itv, want);
        if (want < 2 || want % 2) atomic_store(&g_itv2_since, 0);   // an odd interval needs the 60 Hz link: 3 vsyncs on a 30 Hz link were 2 ticks, 15 fps for 20
        else if (was < 2 || was % 2) atomic_store(&g_itv2_since, now_ns() | 1);   // | 1: the start is never 0
    }
    int itv = present_itv(o), hz = g_hz;
    const int fg_hz = bananza_lsfg_pacing(itv, hz);
    if (fg_hz) hz = 2 * fg_hz;
    return hz > 0 ? (uint64_t)itv * 1000000000ull / (uint64_t)hz : 0;
}
// The period the acquire thread declares to the scheduler (set_time_constraint): the present period, except that a hold the frame step raised for late frames keeps the cap's deadline.
// Declaring the longer hold let the performance controller move the game to the efficiency cores at half the clock (TOTK on an iPhone: 3.4 → 1.5 GHz and 65% → 5% on performance
// cores within 10 frames of a step to 30), where 60 fps no longer fits and every trial back to it fails. A step the game fixes itself (BotW's VFR override) is declared as it is
static uint64_t rt_period_ns(const win_t *o, uint64_t period) {
    int c = fps_step_cap();
    if (!period || !c || !fstep_on() || (dm_fps_state && __atomic_load_n((uint32_t *)(dm_fps_state + 0x24), __ATOMIC_RELAXED))) return period;
    int kmin = fstep_hz() / c;
    return present_itv(o) > kmin ? (uint64_t)kmin * 1000000000ull / (uint64_t)g_hz : period;
}
// Whether the CPU runs below its speed for reasons other than heat (nvn_fstep_next's slow, which allows probes): under 30% of the process's CPU time on performance cores in
// each of the last two windows of 30 presents, on a system with two core types, at thermal state nominal or fair, Low Power Mode off. A game that waits out a long hold is parked
// on the efficiency cores (TOTK on an iPhone: 6% on performance cores at 1.6 GHz, thermal 0), where the cost the frame step measures never fits k − 1 again; one window alone
// dips that low on a Mac at 30 fps now and then (26% once in 70 s, 97% around it)
static int g_fs_pshare = -1;   // the last window's share in percent (−1 = not measured yet)
static int fstep_cpu_slowed(uint64_t presents) {
    static int levels = -1, slowed, low_was; static uint64_t pc, pp;
    if (levels < 0) { size_t n = sizeof levels; if (sysctlbyname("hw.nperflevels", &levels, &n, 0, 0)) levels = 1; }
    if (levels < 2 || presents % 30) return levels >= 2 && slowed;
    task_power_info_v2_data_t pw; mach_msg_type_number_t n = TASK_POWER_INFO_V2_COUNT;
    if (task_info(mach_task_self(), TASK_POWER_INFO_V2, (task_info_t)&pw, &n) != KERN_SUCCESS) return slowed;
    uint64_t c = pw.cpu_energy.total_user + pw.cpu_energy.total_system, p = pw.task_ptime;   // both in mach time units, as in power_line
    if (pc && c > pc) g_fs_pshare = (int)(100 * (p - pp) / (c - pc));
    pc = c; pp = p;
    int low = g_fs_pshare >= 0 && g_fs_pshare < 30;
    slowed = low && low_was && dm_thermal_now() <= 1 && !dm_low_power_now(); low_was = low;
    return slowed;
}
// Whether late frames may raise the hold above the cap's vsyncs (profile fps_hold, DM_FPS_HOLD=on / off). Off for a game whose updates do not wait for the presents and step
// by the cap whatever the hold (Age of Calamity): holding frames there only paces the screen, and an iPhone lowers the GPU clock to the longer hold, so frames got slower and
// the hold never came back (battle GPU 10 → 41 ms at the same draws, 20 fps at thermal state 0); off, each frame is shown as soon as it is ready
static int fstep_hold(void) {
    static int h = -1;
    if (h < 0) {
        const char *e = getenv("DM_FPS_HOLD"); h = e ? strcmp(e, "off") != 0 : DM_GAME_FPS_HOLD;
        if (!h) LOG("[nvn] frame step: frames are not held longer than the cap's vsyncs (%s)", e ? "DM_FPS_HOLD" : "game profile fps_hold");
    }
    return h;
}
// Once per present, before this frame's period is taken: the time since the previous frame's start (shown) and the frame's cost decide this frame's hold and the next frame's step.
// Cost = max(CPU: the time between the frames' starts without the pacing wait, GPU: the latest finished frame's GPU time), in vsyncs
static void fstep_tick(const win_t *o, int c) {
    static uint64_t prev, t0, v0, fixed_sum, held[FSTEP_MAX + 1]; static int nlog;
    const double v = 1e9 / fstep_hz();
    pthread_mutex_lock(&g_acq_mu);
    uint64_t st = g_fs_start ? g_fs_start : now_ns(), pw = g_fs_wait;
    g_fs_start = g_fs_wait = 0;
    pthread_mutex_unlock(&g_acq_mu);
    double shown = prev ? (st - prev) / v : 0, gpu = 0; prev = st;
    for (uint64_t f = g_frame; f-- > 0 && g_frame - f <= 8;) { double g = mtl_gpu_ms(f); if (g >= 0) { gpu = g * 1e6 / v; break; } }
    double cpu = shown - pw / v, cost = cpu > gpu ? cpu : gpu;
    int kmin = fstep_hz() / c, kmax = fps_high() ? 2 : !fstep_hold() ? kmin : kmin >= 2 ? 2 : FSTEP_MAX, k0 = g_fs.k,   // at 120 fps a late frame must step down whatever fps_hold says: the game steps by the target
         kmin0 = g_fs.kmin, probe0 = g_fs.probe;
    int fixed = dm_fps_state ? (int)__atomic_load_n((uint32_t *)(dm_fps_state + 0x24), __ATOMIC_RELAXED) : 0;
    uint64_t probes0 = g_fs.probes, failed0 = g_fs.failed;
    // A screen whose rate is not a multiple of 60 (144, 165 Hz) shows the link's 1/60 s ticks on their nearest refreshes (nvn_mtl.m link_range), so a frame on time can show for one
    // refresh more than its hold: a cheap 50 ms frame shows 54.5 ms at 165 Hz, which counted as late kept the hold at 20 fps for good
    int hz = front_screen_max_fps(); g_fs.shown_slack = hz > fstep_hz() && hz % fstep_hz() && mtl_link_active() ? (double)fstep_hz() / hz : 0;
    int cslow = fstep_cpu_slowed(o->presents), gslow = nvn_fstep_gpu_slowed(&g_fg, gpu, k0 ? k0 : kmin, kmin, probe0) && dm_thermal_now() <= 1 && !dm_low_power_now();   // same gates as the CPU's
    // Present snapshots (nvn_mtl.m snap_take): the game runs up to a frame ahead of the screen, so a frame whose work runs long is absorbed instead of shown late, and its cost is
    // no evidence against the hold (Breath of the Wild in Zora's Domain stepped to 30 at a GPU time of 0.75 vsyncs: the frame's CPU time held its waits on its own GPU work).
    // Lateness is then what the screen shows: the on-screen interval of the frame 8 presents back against its hold (pres_expect_ms), late by a quarter or dropped
    // A game that is slower than its hold frame after frame (not a few long frames: 12 of the last 16 started late) is late too, though the screen misses only every few frames:
    // 18.9 ms frames at hold 1 missed one refresh in 7, never three in a row, and ran at a jittering 53 fps with a payback every few frames instead of a steady 30
    if (mtl_snap_on() && mtl_link_active() && !mtl_link_stalled() && o->presents > 9) {   // (frames the stall fallback drops say nothing about the game: judged by cost then)
        uint64_t pn = o->presents - 8; double a = mtl_presented_time(pn), b = mtl_presented_time(pn - 1);
        if (a < 0) g_fs.screen = 2; else if (a > 0 && b > 0) g_fs.screen = (a - b) * 1e3 > 1.25 * pres_expect_ms(pn) ? 2 : 1;
        static uint16_t slow_bits; static int slow_k; int k = g_fs.k ? g_fs.k : kmin;
        if (k != slow_k) { slow_k = k; slow_bits = 0; }   // judged against the hold in force, not the frames before a step
        slow_bits = (uint16_t)(slow_bits << 1 | (shown > k + FSTEP_LATE));
        if (__builtin_popcount(slow_bits) >= 12) g_fs.screen = 2;
    }
    // A probe's grace lasts while its frames keep getting cheaper (nvn_fstep.h FSTEP_RAMP): macOS raises the GPU clock for the shorter deadline over seconds, not the iPhone's 30 frames
    // (Breath of the Wild on an M5 Pro: the probe's 33 frames took the clock 338 → 432 MHz and its GPU time 24.8 → 18.5 ms, then it failed at 22 ms frames; hold 1 needed about 560 MHz)
    g_fs.ramp = mtl_probe_ramp_on();
    g_fs.per_vsync = fstep_hz() / 60;
    int n = nvn_fstep_next(&g_fs, shown, cost, kmin, kmax, fixed, cslow || gslow);
    if (dm_fps_state) __atomic_store_n((uint32_t *)(dm_fps_state + 0x20), (uint32_t)n, __ATOMIC_RELAXED);
    atomic_store(&g_fs_k, g_fs.k);
    held[g_fs.k]++; if (fixed) fixed_sum += (uint64_t)n;   // the stubs count only the host's steps
    static int fixed_was, nfix;
    if (fixed != fixed_was && nfix < 40) { nfix++; if (fixed) LOG("[nvn] frame step: the game fixes its own step at %d vsyncs at present %llu", fixed, (unsigned long long)o->presents); else LOG("[nvn] frame step: the game hands the step back to the host at present %llu", (unsigned long long)o->presents); }
    fixed_was = fixed;
    if (k0 && g_fs.k != k0 && nlog < 40) {
        char why[160], held[48] = ""; int w = snprintf(why, sizeof why, "probe");
        if (cslow) w += snprintf(why + w, sizeof why - w, ", CPU %d%% on performance cores", g_fs_pshare);
        if (gslow) w += snprintf(why + w, sizeof why - w, ", GPU %.2f× its time at hold %d", g_fg.cur / g_fg.ref, kmin);
        if (nvn_fstep_same(&g_fs)) snprintf(why + w, sizeof why - w, ", cost %.2f× the cost that held hold %d", g_fs.ccur / g_fs.cref, kmin);
        if (g_fs.k > k0 && g_fs.cref > 0) snprintf(held, sizeof held, "; hold %d held at %.2f", kmin, g_fs.cref);   // what a probe compares the longer hold's cost with
        LOG("[nvn] frame step: hold %d → %d %s at present %llu (%s; cost %.2f, GPU %.2f%s)%s", k0, g_fs.k, fps_high() ? "ticks of 1/120 s" : "vsyncs", (unsigned long long)o->presents,
            fixed ? "the game's own step" : kmin0 > FSTEP_MAX ? "the game's own step ended" : kmin != kmin0 ? "the cap changed" : g_fs.k > k0 ? "3 late frames" : g_fs.probes != probes0 ? why : "trial", cost, gpu, held, ++nlog == 40 ? "; further changes only counted below" : "");
    }
    if (probe0 == 1 && g_fs.probe != 1 && !fixed && nlog < 40)   // whether the controller raised the clock for the shorter deadline
        LOG("[nvn] frame step: the probe %s at present %llu (CPU %d%% on performance cores)%s", g_fs.probe == 2 ? "held" : "failed", (unsigned long long)o->presents, g_fs_pshare, ++nlog == 40 ? "; further changes only counted below" : "");
    else if (probe0 == 2 && !g_fs.probe && g_fs.failed != failed0 && nlog < 40)
        LOG("[nvn] frame step: the run at hold %d after the probe lasted under %.0f s, counted as a failed probe (CPU %d%% on performance cores)%s", kmin, FSTEP_HOLD_MAX / 60, g_fs_pshare, ++nlog == 40 ? "; further changes only counted below" : "");
    if (!dm_fps_state) {   // 120 fps: no game clock to read; the frames at each hold say how much of the time it held 120
        if (o->presents % 1800 == 0) { LOG("[nvn] 120 fps: held 1 / 2 ticks %llu / %llu frames, %llu late, %llu up / %llu down (%llu probes, %llu failed trials)", (unsigned long long)held[1], (unsigned long long)held[2], (unsigned long long)g_fs.late, (unsigned long long)g_fs.ups, (unsigned long long)g_fs.downs, (unsigned long long)g_fs.probes, (unsigned long long)g_fs.failed); memset(held, 0, sizeof held); }
    } else if (o->presents % 1800 == 0) {   // game time against real time (1.000 = normal speed; lower when a device cannot hold 20 fps or after long stalls)
        uint64_t vs = __atomic_load_n((uint64_t *)(dm_fps_state + 0x30), __ATOMIC_RELAXED) + fixed_sum, t = now_ns();
        if (t0) LOG("[nvn] frame step: game time %.2f s in %.2f s (%.3f of real time); held 1 / 2 / 3 vsyncs %llu / %llu / %llu frames, %llu late, %llu vsyncs paid back, %.0f dropped, %llu up / %llu down (%llu probes, %llu failed trials)",
                    (vs - v0) / 60.0, (t - t0) / 1e9, (vs - v0) / 60.0 / ((t - t0) / 1e9), (unsigned long long)held[1], (unsigned long long)held[2], (unsigned long long)held[3],
                    (unsigned long long)g_fs.late, (unsigned long long)g_fs.paid, g_fs.dropped, (unsigned long long)g_fs.ups, (unsigned long long)g_fs.downs, (unsigned long long)g_fs.probes, (unsigned long long)g_fs.failed);
        t0 = t; v0 = vs; memset(held, 0, sizeof held);
    }
}
// The crop a present shows: the window's own (nvnWindowSetCrop), else the vi layer's (vi::SetLayerCrop, hle_vi.c); on the Switch both become the crop of the buffer queued to the layer.
// Link's Awakening crops only its layer: in handheld mode it draws 1280x720 into its 1920x1080 window textures and crops the layer to that. A layer crop that does not fit the
// texture is reported once and the whole texture shown, as before the layer crop was read here. lc receives the layer crop
void dm_vi_layer_crop(int c[4]);   // hle_vi.c: x, y, w, h the game last cropped its layer to (all 0 = none)
static const int *present_crop(const int win[4], int tw, int th, int lc[4]) {
    if (win[2] || win[3]) return win;   // the window's own crop (present_crop_rect checks it)
    dm_vi_layer_crop(lc);
    if (!lc[2] || !lc[3]) return win;   // no layer crop either: the whole texture
    if (lc[0] + lc[2] > tw || lc[1] + lc[3] > th) {
        static int once; if (!once++) LOG("[RED] vi layer crop %d,%d %dx%d does not fit the window texture %dx%d: the present shows the whole texture", lc[0], lc[1], lc[2], lc[3], tw, th);
        return win;
    }
    return lc;
}
// r63 (Windows port; DKB Recomp's realtime timing, ported): game time follows the measured frame time for a main whose stubs read it (Donkey Kong Bananza v458752,
// its patches.py). State +0xc0 float: the present interval x 60, the mean of the last 5 (each 1/240 to 1/15 s; 0 = the stubs run the game's 60 / fps); +0xc4 u32: the same as
// whole frames a second. Mains whose stubs do not read them are unaffected. DM_REALTIME=0 leaves both 0
static void rt_step_tick(void) {
    static int on = -1; static uint64_t last, n; static double s[5];
    if (on < 0) { const char *e = getenv("DM_REALTIME"); on = !(e && !strcmp(e, "0")); LOG("[nvn] realtime game step %s", on ? "on: state +0xc0 / +0xc4 follow the measured frame time (DM_REALTIME=0 turns it off)" : "off (DM_REALTIME=0)"); }
    if (!on) return;
    uint64_t t = now_ns();
    if (last) {
        double d = (double)(t - last) / 1e9;
        s[n++ % 5] = d < 1.0 / 240 ? 1.0 / 240 : d > 1.0 / 15 ? 1.0 / 15 : d;
    }
    last = t;
    double a = 1.0 / 60;
    if (n) { unsigned k = n < 5 ? (unsigned)n : 5; a = 0; for (unsigned i = 0; i < k; i++) a += s[i]; a /= k; }
    float r = (float)(a * 60.0); uint32_t rb; memcpy(&rb, &r, sizeof rb);
    { float sec = (float)a; uint32_t sb; memcpy(&sb, &sec, sizeof sb); __atomic_store_n((uint32_t *)(dm_fps_state + 0xc8), sb, __ATOMIC_RELAXED); }   // ootspeed (nso.cpp): the same mean frame time in seconds
    __atomic_store_n((uint32_t *)(dm_fps_state + 0xc4), (uint32_t)(1.0 / a + 0.5), __ATOMIC_RELAXED);
    __atomic_store_n((uint32_t *)(dm_fps_state + 0xc0), rb, __ATOMIC_RELEASE);
    if (n % 600 == 0 && n) LOG("[nvn] realtime game step %.2f ms (%u fps) at present %llu", a * 1e3, (unsigned)(1.0 / a + 0.5), (unsigned long long)n);
    if (bak_diag_on()) {   // bak125 (12-07, log only, DM_VK_BAK_DIAG=1): per 10 s, game presents, the step written (min / max) and the longest gap between presents
        static uint64_t w0, cnt; static double amin = 1e9, amax, gmax;
        if (!w0) w0 = t;
        cnt++; if (a < amin) amin = a; if (a > amax) amax = a;
        __atomic_fetch_add(&g128[5], (uint64_t)(a * 1e6 + 0.5), __ATOMIC_RELAXED);   // bak128: the step written at this present
        if (n) { double gap = s[(n - 1) % 5]; if (gap > gmax) gmax = gap; }
        if (t - w0 >= 10000000000ull) {
            LOG("[nvn] bak125 (%.1f s): game presents %llu, realtime step written %.2f-%.2f ms, longest present gap %.1f ms (clamped at 66.7)",
                (double)(t - w0) / 1e9, (unsigned long long)cnt, amin * 1e3, amax * 1e3, gmax * 1e3);
            w0 = t; cnt = 0; amin = 1e9; amax = 0; gmax = 0;
        }
    }
}
static void dkctl_log(int itv) {
    uint64_t guest_ns(void);
    if (!dm_fps_state) return;
    int64_t delta; memcpy(&delta, dm_fps_state + 0x220, 8); if (!delta) return;
    const uint8_t *r = dm_fps_state + delta; { uint64_t probe; vm_size_t got = 0; if (vm_read_overwrite(mach_task_self(), (vm_address_t)r, 8, (vm_address_t)&probe, &got) != KERN_SUCCESS || got != 8) return; }
    const uint64_t seq = __atomic_load_n((const uint64_t *)r, __ATOMIC_ACQUIRE);
    static uint64_t last_seq, n; if (!seq || seq == last_seq) return; last_seq = seq;
    if (!(n++ < 40 || n % 120 == 0)) return;
    uint64_t x[31], d[8], cnt, host_cnt = 0, frq = 0; memcpy(&cnt, r + 8, 8); memcpy(x, r + 16, sizeof x); memcpy(d, r + 264, sizeof d);
#if defined(__aarch64__)
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(host_cnt)); __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frq));
#endif
    char b[1400]; int o = 0;
    for (int i = 0; i < 31 && o < (int)sizeof b - 32; i++) o += snprintf(b + o, sizeof b - (size_t)o, " x%d=%llx", i, (unsigned long long)x[i]);
    for (int i = 0; i < 8 && o < (int)sizeof b - 48; i++) { double v; float f; memcpy(&v, &d[i], 8); uint32_t lo = (uint32_t)d[i]; memcpy(&f, &lo, 4);
        o += snprintf(b + o, sizeof b - (size_t)o, " d%d=%llx(%g|s %g)", i, (unsigned long long)d[i], v, (double)f); }
    LOG("[nvn] dkctl #%llu: controller pass %llu, its CNTVCT_EL0 %llu; host now_ns %llu, guest_ns %llu, host CNTVCT_EL0 %llu (frequency %llu Hz), present interval in force %d;%s",
        (unsigned long long)n, (unsigned long long)seq, (unsigned long long)cnt, (unsigned long long)now_ns(), (unsigned long long)guest_ns(), (unsigned long long)host_cnt,
        (unsigned long long)frq, itv, b);
}
static void s49i_nvnQueuePresentTexture(NVNqueue *q, NVNwindow *w, int idx);
NVN(nvnQueuePresentTexture, void, NVNqueue *q, NVNwindow *w, int idx) { uint64_t t49 = s49n_begin(); s49i_nvnQueuePresentTexture(q, w, idx); s49n_end(S49N_PRESENT, t49); }   // s49
static void s49i_nvnQueuePresentTexture(NVNqueue *q, NVNwindow *w, int idx) {
    (void)q; win_t *o = (win_t *)w; o->presents++;
    dm_ue_cvar_tick();
    if (fps_high()) high_cap_tick();
    if (dm_fps_state) __atomic_store_n((uint32_t *)(dm_fps_state + 4), (uint32_t)dm_movie_playing(), __ATOMIC_RELAXED);   // the stubs' copy of the movie state (hle.h)
    g128_present();   // bak128 (log only)
    s52_sync_tick();  // s52sync (10 s summary)
    if (dm_fps_state) rt_step_tick();   // r63: the measured frame time for stubs that step by it (state +0xc0 / +0xc4)
    if (dm_fps_state) dkctl_log(o->interval);   // dkctl (log only)
    if (dm_fps_state) {   // r87: the mode the game asks the cutscene 60 stubs for (state +0x218 = mode + 1; +0x214 frames forced to 60, +0x21c movie flag restores)
        static uint32_t was; uint32_t a = __atomic_load_n((uint32_t *)(dm_fps_state + 0x218), __ATOMIC_RELAXED);
        if (a != was) { LOG("[nvn] cutscene 60: the game asks for mode %u (%s) at present %llu, frames forced %u, movie flag restores %u", a - 1, a == 1 ? "60" : a == 2 ? "30" : a == 3 ? "15" : "?", (unsigned long long)o->presents, __atomic_load_n((uint32_t *)(dm_fps_state + 0x214), __ATOMIC_RELAXED), __atomic_load_n((uint32_t *)(dm_fps_state + 0x21c), __ATOMIC_RELAXED)); was = a; }
    }
    int c = fps_step_cap();
    if (dm_fps_state) { static int was; if (c != was) { LOG("[nvn] frame step cap %d → %d fps at present %llu%s", was, c, (unsigned long long)o->presents, c == 30 && was == 60 ? (dm_movie_playing() ? " (movie playing)" : thermal_capped() ? " (thermal state serious)" : "") : ""); was = c; } }
    if (c) fstep_tick(o, c);
    dm_fps_lock_tick();   // after the frame step: at 120 fps the target follows the hold just decided
    static uint64_t prev_in, prev_out, prev_pass, prev_draw;
    present_cfg(o);
    {
        // Test switch DM_TEST_PRESENT_LAG=every N presents,milliseconds[,presents in a row][;…]: sleep that long before the Nth, 2Nth… present (and the ones after it in the run), imitating an occasional slow frame on a phone (Mario 1.2.1 then sets present interval 2; checks that the display link holds frames by interval),
        // or with a run of 3 a hitch that steps the frame step up ("1,10;1200,30,3": 10 ms more on every frame, and 30 more on three in a row every 1,200). Not set in the product
        static int lag_k = -1, lag_n[4], lag_ms[4], lag_run[4];
        if (lag_k < 0) {
            const char *e = getenv("DM_TEST_PRESENT_LAG"); lag_k = 0;
            while (e && *e && lag_k < 4) {
                int n = 0, ms = 0, r = 1, c = sscanf(e, "%d,%d,%d", &n, &ms, &r);
                if (c < 2 || n <= 0) break;
                lag_n[lag_k] = n; lag_ms[lag_k] = ms; lag_run[lag_k] = c == 3 && r > 1 ? r : 1;
                LOG("DM_TEST_PRESENT_LAG: every %d presents, sleep an extra %d ms (%d presents in a row)", n, ms, lag_run[lag_k]); lag_k++;
                if ((e = strchr(e, ';'))) e++;
            }
        }
        int lag = 0; for (int i = 0; i < lag_k; i++) if (o->presents % (uint64_t)lag_n[i] < (uint64_t)lag_run[i]) lag += lag_ms[i];
        if (lag) usleep((useconds_t)lag * 1000);
    }
    s46_tick();
    uint64_t t0;
    if (g_s46_mode && idx >= 0 && idx < o->ntex && idx < 4) {   // s46: queued after this frame's submits; the game goes on once the replay is at most DM_VK_ASYNC presents behind
        t0 = now_ns();
        const tex_t *t = CTX(o->tex[idx]); int lc[4]; const int *crop = present_crop(o->crop, (int)t->d.width, (int)t->d.height, lc);
        nvn_cap_present(t, crop);   // DM_NVN_CAPTURE (nvn_capture.inc)
        s46_job j = {0}; j.kind = 1; j.t = t; j.has_crop = crop != NULL; if (crop) memcpy(j.crop, crop, sizeof j.crop); j.period = present_period(o) / 1e9;
        dm_host_mutex_lock(&g_s46_mu);
        j.ptk = ++g_s46_ptk;
        pthread_mutex_lock(&g_acq_mu);
        o->ticket[idx] = j.ptk; o->render_fence[idx] = 0;
        pthread_mutex_unlock(&g_acq_mu);
        s46_start(); s46_push(&j);
        uint64_t w46 = now_ns(); dm_host_work++;
        unsigned present_lead = (unsigned)g_s46_mode;
#if defined(DM_SNAPRYU)
        if (present_lead == 1 && nvnh_opt(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT)) present_lead = 0;
#endif
        int (*ks)(uint64_t) = s52_sync_on() ? atomic_load(&s52_ksleep_fn) : NULL;
        const uint64_t kslice = ks ? s52_sync_slice_ns() : 0;
        const uint64_t kfirst = kslice > 500000ull ? 500000ull : kslice;
        int p_n = 0;
        while (g_s46_pdone + present_lead < j.ptk) {
#if defined(DM_SNAPRYU)
            if (oot_can_prepare(j.ptk)) {
                static unsigned overlap;
                if (++overlap == 1 || overlap % 60 == 0)
                    LOG("[nvn] OoT R18: guest preparation during Sharp wait %u", overlap);
                break;
            }
#endif
            if (ks) {
                uint64_t sl = p_n ? kslice : kfirst;
                pthread_mutex_unlock(&g_s46_mu);
                uint64_t s0 = now_ns();
                int slept = ks(sl);
                uint64_t sdt = now_ns() - s0;
                pthread_mutex_lock(&g_s46_mu);
                if (slept) {
                    if (!p_n) atomic_fetch_add(&g_s52s_pres_waits, 1);
                    p_n++;
                    atomic_fetch_add(&g_s52s_pres_ns, sdt);
                    continue;
                }
                atomic_fetch_add(&g_s52s_refused, 1);
                ks = NULL;
                continue;
            }
            pthread_cond_wait(&g_s46_cv, &g_s46_mu);
        }
        dm_host_work--; pthread_mutex_unlock(&g_s46_mu);
        atomic_fetch_add(&g_s46_wait_ns, now_ns() - w46);
        r130_tick(o, idx);
    } else {
    s46_drain(5);   // s46: back from the replay thread: its presents go first
    gfx_enter();
    t0 = now_ns();
    if (idx >= 0 && idx < o->ntex && idx < 4) {   // enqueue only, return immediately
        const tex_t *t = CTX(o->tex[idx]); int lc[4]; const int *crop = present_crop(o->crop, (int)t->d.width, (int)t->d.height, lc);
        nvn_cap_present(t, crop);   // DM_NVN_CAPTURE (nvn_capture.inc)
        const uint64_t ptk = mtl_present(t, present_period(o) / 1e9, crop);
        g_s46_ptk = ptk; r130_tick(o, idx);
        const uint64_t rf = nvn_fence_now();
        pthread_mutex_lock(&g_acq_mu);
        o->ticket[idx] = ptk; o->render_fence[idx] = rf;
        pthread_mutex_unlock(&g_acq_mu);
    }
    gfx_leave();
    }
    atomic_fetch_add(&g_nvn_ns, now_ns() - t0);
    uint64_t f = g_frame, ps, dr; mtl_stats(&ps, &dr);
    if (nvn_real[0] || nvn_real[1]) {   // DM_NVN_PROF: record phase = time of all implemented functions except submit; submit phase = QueueSubmitCommands
        static unsigned isub = ~0u; static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
        if (isub == ~0u) for (isub = 0; isub < NVN_NFUNC && strcmp(nvn_names[isub], "nvnQueueSubmitCommands"); isub++) {}
        uint64_t rec = 0, sub = 0;
        static uint64_t acc[NVN_NFUNC];
        for (unsigned i = 0; i < NVN_NFUNC; i++) { uint64_t t = atomic_exchange(&nvn_prof_ticks[i], 0); acc[i] += t; atomic_fetch_add(&s51_acc[i], t); if (i == isub) sub = t; else rec += t; }
        if ((g_frame + 1) % TWIN == 0) {   // every 300 frames list the 5 most time-consuming functions
            char line[1024]; size_t o = 0;
            for (int k = 0; k < 5; k++) { unsigned best = 0; for (unsigned i = 1; i < NVN_NFUNC; i++) if (acc[i] > acc[best]) best = i;
                if (!acc[best]) break; o += snprintf(line + o, sizeof line - o, " %s %.2f ms;", nvn_names[best] + 3, acc[best] * tb.numer / tb.denom / 1e6); acc[best] = 0; }
            LOG("[nvn] translation layer top 5 by time (sum over the last 300 frames):%s", line); memset(acc, 0, sizeof acc);
        }
        trow(g_frame, "@rec_ms", rec * tb.numer / tb.denom / 1e6); trow(g_frame, "@submit_ms", sub * tb.numer / tb.denom / 1e6);
        tpush(4, rec * tb.numer / tb.denom / 1e6); tpush(5, sub * tb.numer / tb.denom / 1e6);
    }
    if (prev_in) {
        double fr = (t0 - prev_in) / 1e6, wk = (t0 - prev_out) / 1e6, nv = atomic_exchange(&g_nvn_ns, 0) / 1e6;
        tpush(0, fr); tpush(1, wk); tpush(2, nv);
        trow(f, "@frame_ms", fr); trow(f, "@work_ms", wk); trow(f, "@nvn_ms", nv); trow(f, "@sync_ms", atomic_exchange(&g_sync_ns, 0) / 1e6); trow(f, "@sync_acq_ms", atomic_exchange(&g_sync_acq_ns, 0) / 1e6); trow(f, "@itv", (double)present_itv(o));
        // Slow-frame attribution (taken only when DM_NVN_TSV is on): this frame's present-thread CPU time (−1 if the thread changed), CPU of all threads in the process, acquire wait accumulated per frame, present call time (same base as the GPU / on-screen present times: ms since process start)
        trow(f, "@wait_ms", atomic_exchange(&g_acq_wait_ns, 0) / 1e6); trow(f, "@pq_wait_ms", atomic_exchange(&g_pq_wait_ns, 0) / 1e6);
        if (frame_rec()) {
            static pthread_t pth; static uint64_t pcpu, pproc;
            uint64_t c = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); pthread_t th = pthread_self();
            trow(f, "@cpu_ms", pcpu && pthread_equal(th, pth) ? (c - pcpu) / 1e6 : -1); pth = th; pcpu = c;
            struct rusage ru; getrusage(RUSAGE_SELF, &ru);
            uint64_t pc = (uint64_t)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000000000ull + (uint64_t)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1000ull;
            if (pproc) trow(f, "@proc_cpu_ms", (pc - pproc) / 1e6); pproc = pc;
            trow(f, "@call_ms", (t0 - g_t0_ns) / 1e6);
        }
        trow(f, "@passes", (double)(ps - prev_pass)); trow(f, "@draws", (double)(dr - prev_draw));
        static uint64_t pl, pst, pf, pudc; uint64_t l, st, fu; mtl_bw(&l, &st, &fu);
        trow(f, "@rt_load_mb", (l - pl) / 1048576.0); trow(f, "@rt_store_mb", (st - pst) / 1048576.0); trow(f, "@pass_full_rw", (double)(fu - pf));
        uint64_t udc = mtl_udc_saved_bytes(); trow(f, "@unwritten_dc_mb", (udc - pudc) / 1048576.0);
        pl = l; pst = st; pf = fu; pudc = udc;
        static uint64_t pae, par; uint64_t ae_, ar_; mtl_args_stats(&ae_, &ar_);
        trow(f, "@args_enc", (double)(ae_ - pae)); trow(f, "@args_reuse", (double)(ar_ - par)); pae = ae_; par = ar_;
        static uint64_t puc, pus; uint64_t uc_, us_; mtl_use_stats(&uc_, &us_);
        static uint64_t pdo; uint64_t do_ = mtl_ds_omit(); trow(f, "@ds_omit", (double)(do_ - pdo)); pdo = do_;
        trow(f, "@use_call", (double)(uc_ - puc)); trow(f, "@use_skip", (double)(us_ - pus)); puc = uc_; pus = us_;
        static uint64_t pfa, pre_; uint64_t fa_, pr_, up_, re_; nvn_dirty_stats(&fa_, &pr_); mtl_pkg_stats(&up_, &re_);
        trow(f, "@faults", (double)(fa_ - pfa)); trow(f, "@reuploads", (double)(re_ - pre_)); pfa = fa_; pre_ = re_;
        static uint64_t pmc, pmp, pmn; uint64_t mc_, mpg_, mn_; nvn_dirty_mp_stats(&mc_, &mpg_, &mn_);
        trow(f, "@mprotect_calls", (double)(mc_ - pmc)); trow(f, "@mprotect_pages", (double)(mpg_ - pmp)); trow(f, "@mprotect_ms", (mn_ - pmn) / 1e6); pmc = mc_; pmp = mpg_; pmn = mn_;
        double up_ms = mtl_upload_ns_take() / 1e6; trow(f, "@upload_ms", up_ms);
        trow(f, "@upload_gpu_ms", mtl_upload_gpu_ns_take() / 1e6);
        // Accounting: number of synchronous creations on the submit thread this frame + a timestamp on the same clock as UIMSG (offline, frames are split into front end / loading / in-run by the loading screen intervals)
        static uint64_t plib, ppso; uint64_t lib_, pso_; mtl_create_stats(&lib_, &pso_);
        trow(f, "@lib_new", (double)(lib_ - plib)); trow(f, "@pso_new", (double)(pso_ - ppso));
        {   // long-frame log: this frame's items are first recorded into the ring; whether to print is decided 8 frames later, once the GPU time has arrived (see below)
            static uint64_t plns, ppns, pup, prup, pub, phy; uint64_t lns, pns, up, rup, ub, hy, hm_, hn_; mtl_create_ns(&lns, &pns); mtl_pkg_stats(&up, &rup); ub = mtl_upload_bytes(); mtl_hybrid_stats(&hy, &hm_, &hn_);
            lf_rec *r = &g_lf[f % LFN]; r->f = f; r->fr = fr; r->nv = nv; r->t_s = (now_ns() - g_t0_ns) / 1e9; r->pso = (unsigned)(pso_ - ppso); r->lib = (unsigned)(lib_ - plib);
            r->make_ms = ((lns - plns) + (pns - ppns)) / 1e6; r->up = (unsigned)(up - pup); r->rup = (unsigned)(rup - prup); r->up_mb = (ub - pub) / 1048576.0; r->up_ms = up_ms;
            r->hy = (unsigned)(hy - phy); plns = lns; ppns = pns; pup = up; prup = rup; pub = ub; phy = hy;
        }
        plib = lib_; ppso = pso_;
        trow(f, "@t_s", (now_ns() - g_t0_ns) / 1e9);
        trow(f, "@drawable_ms", mtl_drawable_ns_take() / 1e6);
        trow(f, "@sub_wall_ms", atomic_exchange(&g_sub_wall_ns, 0) / 1e6); trow(f, "@sub_cpu_ms", atomic_exchange(&g_sub_cpu_ns, 0) / 1e6); trow(f, "@sub_instr", (double)atomic_exchange(&g_sub_instr, 0));
    } else {
        atomic_store(&g_nvn_ns, 0);
        atomic_store(&g_acq_wait_ns, 0);
        atomic_store(&g_pq_wait_ns, 0);
    }
    if (f >= 8) { double g = mtl_gpu_ms(f - 8); if (g >= 0) { tpush(3, g); trow(f - 8, "@gpu_ms", g); g_hr[g_hn++ % HRN] = g; }   // GPU time is taken 8 frames late (already completed)
        { lf_rec *r = &g_lf[(f - 8) % LFN]; if (g >= 0 && r->f == f - 8) mtl_ab_gpu(f - 8, g, r->fr); }   // DM_AB phases
        { lf_rec *r = &g_lf[(f - 8) % LFN];   // long-frame log (on by default, DM_LONGFRAME=0 turns it off): a line is printed only when the whole frame > 20 ms or GPU > 16.7 ms, and it is clearly above recent conditions
          static int on = -1; if (on < 0) { const char *e = getenv("DM_LONGFRAME"); on = !(e && !strcmp(e, "0")); }
          // "Long" is relative to recent conditions: when running steadily at 30 fps (menus / windowless host) or under sustained overload, every frame is > 20 ms; those are not long frames and must not flood the log - a frame has to be 40% above the sliding mean of the last 16 frames to count
          static double ef = 16.7, eg = 8; int lf = r->fr > 20.0 && r->fr > 1.4 * ef, lg = g > 16.7 && g > 1.3 * eg;
          if (r->f == f - 8) { ef += ((r->fr < 3 * ef ? r->fr : 3 * ef) - ef) / 16; eg += ((g < 3 * eg ? g : 3 * eg) - eg) / 16; }
          if (on && r->f == f - 8 && f - 8 > 0 && (lf || lg)) { char b[512];
              snprintf(b, sizeof b, "frame %llu (%.2f s) whole frame %.1f ms, submit+present %.1f ms, GPU %.1f ms; new pipelines %u + shader libraries %u, %.1f ms in all; texture uploads %u first + %u re-uploads, %.1f MB / %.1f ms; draws with a hybrid pipeline %u",
                       (unsigned long long)r->f, r->t_s, r->fr, r->nv, g, r->pso, r->lib, r->make_ms, r->up, r->rup, r->up_mb, r->up_ms, r->hy);
              // Visibility: during the time a long frame "comes out late", what stays on screen is the previous frame; if the previous frame was a loading screen (or this frame itself is one), all the player sees is the loading screen staying a bit longer, with no motion interrupted
              dm_longframe_note(b); } }
        uint64_t g0, g1; if (frame_rec() && mtl_gpu_span(f - 8, &g0, &g1)) { trow(f - 8, "@gpu_beg_ms", (g0 - g_t0_ns) / 1e6); trow(f - 8, "@gpu_end_ms", (g1 - g_t0_ns) / 1e6); } }
    prev_in = t0; prev_pass = ps; prev_draw = dr;
    dump_frame();
    if (g_frame % TWIN == 0 && (dm_perf_log_on() || frame_rec())) tsummary(g_frame);
    mtl_set_frame(g_frame);
    // Real-device semantics: present only enqueues and returns immediately; this frame's display time is scheduled by the pacer, and the texture can be acquired again only at "display time + one period" (blocking in AcquireTexture)
    uint64_t period = present_period(o), now = dm_detclock_enabled() ? guest_ns() : now_ns();
    g_hold_ring[o->presents % 16] = (uint8_t)present_itv(o);
    nvn_pacer pc = {o->pace};
    uint64_t slot = now + nvn_pace(&pc, now, period);
    o->pace = pc.target;
    if (idx >= 0 && idx < 4) {
        pthread_mutex_lock(&g_acq_mu);
        o->avail[idx] = period ? slot + period : 0;
        pthread_mutex_unlock(&g_acq_mu);
    }
    static uint64_t prev_slot; if (prev_slot && period) trow(f, "@display_ms", (slot - prev_slot) / 1e6); prev_slot = slot;   // display interval between two adjacent frames on screen (this is the one to look at for dropped frames)
    // Actual presentation interval (windowed mode): taken 8 presents late (the presented callback has arrived by then), as the difference between the n-th and the (n−1)-th; −1 = discarded
    if (o->presents > 9) { uint64_t n = o->presents - 8; double a_ = mtl_presented_time(n), b_ = mtl_presented_time(n - 1);
        if (a_ < 0) trow(f - 8, "@presented_ms", -1); else if (a_ > 0 && b_ > 0) trow(f - 8, "@presented_ms", (a_ - b_) * 1e3);
        g_pres_exp[g_presn % TWIN] = g_pres_exp_last = pres_expect_ms(n);
        g_pres_iv[g_presn++ % TWIN] = a_ < 0 ? -1 : (a_ > 0 && b_ > 0 ? (a_ - b_) * 1e3 : 0);
        { double iv_ = a_ < 0 ? -1 : (a_ > 0 && b_ > 0 ? (a_ - b_) * 1e3 : 0); mtl_ub_present(iv_); }   // same-process alternating measurement (DM_NVN_UB) tallies on-screen present intervals per phase; when off it is just one atomic read
        dm_perf_present(a_ < 0 ? -1 : (a_ > 0 && b_ > 0 ? (a_ - b_) * 1e3 : 0));   // on-screen present intervals are also kept in a separate ring; tsummary reports dropped frames every 300 frames (M1 criterion)
        if (a_ > 0) trow(f - 8, "@pres_at_ms", a_ * 1e3 - g_t0_ns / 1e6);   // on-screen present time (ms since process start; presentedTime shares a time base with mach_absolute_time)
        // The display-link tick that took this frame: its target display time (same base as @pres_at_ms, so @pres_at_ms − @link_target_ms is how late the system showed it), the callback's lead
        // before that target, the callbacks since the previous frame's (1 = every tick took a frame) and the longest interval between them (33 ms on a 60 Hz link = a refresh the link skipped)
        double lt, ll, lg; int lk;
        if (g_tsv && mtl_link_tick(n, &lt, &ll, &lk, &lg)) { trow(f - 8, "@link_target_ms", lt * 1e3 - g_t0_ns / 1e6); trow(f - 8, "@link_lead_ms", ll); trow(f - 8, "@link_ticks", lk); trow(f - 8, "@link_gap_ms", lg); } }
    if (f >= 8 && slow_on()) slow_emit(f - 8);
    prev_out = now_ns();
}

// ---------- State-only interfaces used by newer-SDK games (SMBW): buffer objects, pool / sampler / texture queries, views, color state, device and window ----------
// They only read and write the object itself and record no commands. Where the host has no matching capability (texture channel swizzle, depth / stencil sampling mode, sampler reduction, virtual mapping) the first occurrence logs one line and the call returns normally.
#define ONCE_LOG(...) do { static int once_; if (!once_++) LOG("[nvn] " __VA_ARGS__); } while (0)

// Buffer object = pool + offset + size; the GPU address and the CPU mapping are both the pool's host pointer + offset (same convention as MemoryPoolGetBufferAddress)
typedef struct { NVNdevice *dev; const pool_t *pool; int64_t off; uint64_t size; } buf_builder_t;   FITS(buf_builder_t, NVNbufferBuilder);
// Guest ring allocators write offset/size directly at +0x18/+0x20 (issue #723).
// The intervening driver bytes have no host meaning; keep them reserved.
typedef struct { uint32_t magic; const pool_t *pool; uint8_t reserved[8]; int64_t off; uint64_t size; } buf_t; FITS(buf_t, NVNbuffer);
_Static_assert(offsetof(buf_t, off) == 0x18, "NVNbuffer guest offset");
_Static_assert(offsetof(buf_t, size) == 0x20, "NVNbuffer guest size");
#define BB(b) ((buf_builder_t *)(b))
#define BF(b) ((const buf_t *)(b))
NVN(nvnBufferBuilderSetDefaults, void, NVNbufferBuilder *b) { NVNdevice *d = BB(b)->dev; memset(b, 0, sizeof(buf_builder_t)); BB(b)->dev = d; }
NVN(nvnBufferBuilderSetDevice, void, NVNbufferBuilder *b, NVNdevice *d) { BB(b)->dev = d; }
NVN(nvnBufferBuilderSetStorage, void, NVNbufferBuilder *b, NVNmemoryPool *p, ptrdiff_t off, size_t n) { BB(b)->pool = (const pool_t *)p; BB(b)->off = off; BB(b)->size = n; }
static void buf_nopool_note(const NVNbufferBuilder *b) {
    static int n;
    if (n >= 4) return;
    n++;
    const uint64_t *w = (const uint64_t *)b;
    LOG("[RED] BufferInitialize without pool storage #%d: builder %p words %#llx %#llx %#llx %#llx %#llx %#llx %#llx %#llx", n, (const void *)b,
        (unsigned long long)w[0], (unsigned long long)w[1], (unsigned long long)w[2], (unsigned long long)w[3], (unsigned long long)w[4], (unsigned long long)w[5],
        (unsigned long long)w[6], (unsigned long long)w[7]);
    char line[600]; int o = 0;
    uint64_t fp = (uint64_t)(uintptr_t)__builtin_frame_address(0);
    for (int k = 0; k < 24 && fp && !(fp & 7) && o < (int)sizeof line - 24; k++) {
        uint64_t f[2]; vm_size_t got = 0;
        if (vm_read_overwrite(mach_task_self(), (vm_address_t)fp, sizeof f, (vm_address_t)f, &got) != KERN_SUCCESS || got != sizeof f) break;
        o += snprintf(line + o, sizeof line - (size_t)o, " %#llx", (unsigned long long)(f[1] & 0x00007fffffffffffull));
        if (f[0] == fp) break;
        fp = f[0];
    }
    LOG("[RED] BufferInitialize without pool storage #%d: return addresses%s", n, line);
}
NVN(nvnBufferInitialize, NVNboolean, NVNbuffer *buf, const NVNbufferBuilder *b) {
    const buf_builder_t *bb = (const buf_builder_t *)b;
    if (!bb->pool || !bb->pool->mem) { buf_nopool_note(b); LOG("[RED] BufferInitialize: pool has no storage (pool %p flags %#x offset %#llx size %#llx)", (const void *)bb->pool, bb->pool ? bb->pool->flags : 0, (unsigned long long)bb->off, (unsigned long long)bb->size); return 0; }
    // The NVN driver does not check a buffer's range against its pool, and the host's own GPU access never goes by the buffer: it takes an address and a length from the command (mtl_addr resolves it
    // in the pool's memory and reports a range that leaves the pool as its own red line). Breath of the Wild creates a 256 KB buffer over a 144 KB pool for a screen readback that feeds a
    // compressing encoder (when the pause menu opens, and near a save commit): the buffer's one use is a texture-to-buffer copy of the picture's own extent, which lies inside the pool. Not an error by itself: one line.
    if ((uint64_t)bb->off + bb->size > bb->pool->size) ONCE_LOG("BufferInitialize: a buffer reaches past the end of its pool (offset %#llx size %#llx pool %#llx); only an access that leaves the pool is an error, and it is reported where it happens", (unsigned long long)bb->off, (unsigned long long)bb->size, (unsigned long long)bb->pool->size);
    *(buf_t *)buf = (buf_t){.magic = MAGIC('B', 'U', 'F', 0), .pool = bb->pool, .off = bb->off, .size = bb->size};
#if defined(DM_SNAPRYU)
    nvn_note_pool_addr_range(bb->pool, bb->off, bb->size);
#endif
    OLOG("BufferInitialize %p pool=%p off=%#llx size=%#llx", (void *)buf, (const void *)bb->pool, (unsigned long long)bb->off, (unsigned long long)bb->size);
    return 1;
}
NVN(nvnBufferFinalize, void, NVNbuffer *buf) { ((buf_t *)buf)->magic = 0; }
NVN(nvnBufferSetDebugLabel, void, NVNbuffer *buf, const char *s) { (void)buf; (void)s; }
NVN(nvnBufferGetAddress, NVNbufferAddress, const NVNbuffer *buf) {
#if defined(DM_SNAPRYU)
    nvn_note_pool_addr_range(BF(buf)->pool, BF(buf)->off, BF(buf)->size);
#endif
    return (NVNbufferAddress)(BF(buf)->pool->mem + BF(buf)->off);
}
// A buffer or pool the CPU has no access to (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) maps to NULL, as in NVN, though the host's storage is CPU memory: EA SPORTS FC 27's Frostbite
// renderer takes a buffer's GPU address as GetAddress + (its data pointer − Map), with a null data pointer for such a buffer (OpcodeCopySubresource), so a real pointer made the
// copy's destination address 0 (FATAL buffer copy address is in no memory pool)
NVN(nvnBufferMap, void *, const NVNbuffer *buf) { return BF(buf)->pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS ? NULL : BF(buf)->pool->mem + BF(buf)->off; }
NVN(nvnBufferGetSize, size_t, const NVNbuffer *buf) { return (size_t)BF(buf)->size; }
NVN(nvnBufferGetMemoryPool, NVNmemoryPool *, const NVNbuffer *buf) { return (NVNmemoryPool *)BF(buf)->pool; }
NVN(nvnBufferGetMemoryOffset, ptrdiff_t, const NVNbuffer *buf) { return (ptrdiff_t)BF(buf)->off; }
NVN(nvnBufferFlushMappedRange, void, const NVNbuffer *buf, ptrdiff_t off, size_t n) { (void)buf; (void)off; (void)n; }        // unified memory: nothing to flush
#if defined(DM_SNAPRYU)
static unsigned exposure_cpu_mode(size_t n) {
    if (n != NVN_METER_BLOCK) return 0;
    int vk_exposure_mode(void);
    const unsigned mode = (unsigned)vk_exposure_mode();
    return mode & (NVN_METER_HOLD | NVN_METER_WAIT) ? mode : 0;
}

static uint64_t exposure_try_invalidate(uint64_t base, uint64_t address, unsigned mode, nvn_meter_cpu_read *read) {
    if (mode & NVN_METER_WAIT) {
        uint64_t vk_exposure_wait_budget_ns(void); const uint64_t t0 = now_ns(), budget = vk_exposure_wait_budget_ns();
        static _Atomic uint64_t gw_n, gw_waited, gw_ns, gw_out;
        int waited = 0, got = 0;
        for (;;) {
            if (!pthread_mutex_trylock(&g_s46_mu)) { if (g_s46_head == g_s46_tail && !pthread_mutex_trylock(&g_sub_mu)) { got = 1; break; } pthread_mutex_unlock(&g_s46_mu); }
            if (now_ns() - t0 >= budget) break;
            waited = 1; usleep(50);
        }
        const uint64_t n = atomic_fetch_add(&gw_n, 1) + 1, dt = now_ns() - t0;
        if (waited) { atomic_fetch_add(&gw_waited, 1); atomic_fetch_add(&gw_ns, dt); }
        if (!got) atomic_fetch_add(&gw_out, 1);
        if (n <= 2 || !(n % 2000)) LOG("[nvn] expwait: %llu meter reads, %llu waited for the replay gate (%.2f ms in all), %llu past the %.1f ms budget (read as before; DM_VK_EXPOSURE_WAIT_US=0 off)",
            (unsigned long long)n, (unsigned long long)atomic_load(&gw_waited), atomic_load(&gw_ns) / 1e6, (unsigned long long)atomic_load(&gw_out), budget / 1e6);
        if (!got) { if (read) read->result = NVN_METER_CPU_NVNGATE; return 0; }
        const uint64_t fence = vk_exposure_invalidate_read(base, address, mode, read);
        pthread_mutex_unlock(&g_sub_mu); pthread_mutex_unlock(&g_s46_mu);
        return fence;
    }
    if (pthread_mutex_trylock(&g_s46_mu)) {
        if (read) read->result = NVN_METER_CPU_NVNGATE;
        if (mode & NVN_METER_TRACE) LOG("exposure meter invalidate candidate: skipped async gate busy");
        return 0;
    }
    uint64_t fence = 0;
    if (g_s46_head == g_s46_tail && !pthread_mutex_trylock(&g_sub_mu)) {
        fence = vk_exposure_invalidate_read(base, address, mode, read);
        pthread_mutex_unlock(&g_sub_mu);
    } else {
        if (read) read->result = NVN_METER_CPU_NVNGATE;
        if (mode & NVN_METER_TRACE) LOG("exposure meter invalidate candidate: skipped queued replay");
    }
    pthread_mutex_unlock(&g_s46_mu);
    return fence;
}

static void exposure_pool_invalidate(const pool_t *pool, uint64_t off, size_t size, unsigned buffer_api,
                                     unsigned mode, int tracking) {
    nvn_meter_cpu_read call = {.size = size, .buffer_api = buffer_api};
    const int pool_valid = pool && pool->magic == MAGIC('P', 'O', 'O', 'L') && pool->mem;
    if (pool_valid) {
        call.base = (uint64_t)(uintptr_t)pool->mem;
        call.flags = pool->flags;
        if (off <= UINT64_MAX - call.base) call.address = call.base + off;
    }
    nvn_meter_cpu_read *read = tracking && vk_exposure_cpu_begin(&call) ? &call : NULL;
    if (!pool_valid || !call.address || off > pool->size || pool->size - off < size ||
        (call.flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL))) {
        call.result = NVN_METER_CPU_INVALID;
        goto finish;
    }
    if (read && call.known && (size != NVN_METER_BLOCK || call.known != call.address))
        call.result = NVN_METER_CPU_RANGE;
    if (size != NVN_METER_BLOCK) {
        goto finish;
    }
    { int vk_landwait_read(uint64_t addr);
      if (vk_landwait_read(call.address)) goto finish; }
    if (!(call.flags & NVN_MEMORY_POOL_FLAGS_CPU_CACHED)) {
        mode &= ~NVN_METER_HOLD;
        call.result = NVN_METER_CPU_UNCACHED;
        if (!(mode & NVN_METER_WAIT)) goto finish;
    }
    if (!(mode & (NVN_METER_HOLD | NVN_METER_WAIT)) && (!read || call.known != call.address)) goto finish;
    { int vk_exposure_age_read(uint64_t address, nvn_meter_cpu_read *read);
      nvn_meter_cpu_read tmp = call; if (vk_exposure_age_read(call.address, read ? read : &tmp)) goto finish; }
    const uint64_t start_ns = (mode & NVN_METER_WAIT) ? now_ns() : 0;
    const uint64_t fence = exposure_try_invalidate(call.base, call.address, mode, read);
    if (fence) {
        int vk_exposure_wait(uint64_t fence, uint64_t start_ns);
        if (vk_exposure_wait(fence, start_ns)) {
            if ((mode & NVN_METER_HOLD) || read)
                exposure_try_invalidate(call.base, call.address, mode & ~NVN_METER_WAIT, read);
        } else call.result = NVN_METER_CPU_WAIT_TIMEOUT;
    }
finish:
    if (read) vk_exposure_cpu_end(read);
}
#endif

NVN(nvnBufferInvalidateMappedRange, void, const NVNbuffer *buf, ptrdiff_t off, size_t n) {
#if defined(DM_SNAPRYU)
    const unsigned mode = exposure_cpu_mode(n);
    const int tracking = vk_exposure_cpu_tracking();
    if (!mode && !tracking) return;
    const buf_t *b = BF(buf);
    if (b && off >= 0 && b->magic == MAGIC('B', 'U', 'F', 0) && b->off >= 0 &&
        (uint64_t)off <= b->size && b->size - (uint64_t)off >= n &&
        (uint64_t)b->off <= UINT64_MAX - (uint64_t)off)
        exposure_pool_invalidate(b->pool, (uint64_t)b->off + (uint64_t)off, n, 1, mode, tracking);
    else if (tracking)
        exposure_pool_invalidate(NULL, 0, n, 1, 0, tracking);
#else
    (void)buf; (void)off; (void)n;
#endif
}

// Memory pool queries
NVN(nvnMemoryPoolGetFlags, NVNmemoryPoolFlags, const NVNmemoryPool *p) { return (NVNmemoryPoolFlags)((const pool_t *)p)->flags; }
// s72 (apply_s72.py): DM_NVN_MAPLOG=1 logs nvnMemoryPoolMap / InvalidateMappedRange (log only)
static int s72_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_NVN_MAPLOG"); v = e && *e && atoi(e) != 0; if (v) LOG("s72: nvnMemoryPoolMap / InvalidateMappedRange log on (DM_NVN_MAPLOG)"); } return v; }
typedef struct { const void *pool; uint64_t ra, n, n10, last_ns; int inv; } s72_ent;
static s72_ent g_s72[256]; static int g_s72_n; static uint64_t g_s72_t10; static pthread_mutex_t g_s72_mu = PTHREAD_MUTEX_INITIALIZER;
static void s72_note(const pool_t *pl, uint64_t ra, int inv, ptrdiff_t off, size_t len) {
    const uint64_t t = now_ns(); const uint64_t thumb = 0x2298395600ull, lo = (uint64_t)(uintptr_t)pl->mem, hi = lo + pl->size;
    pthread_mutex_lock(&g_s72_mu);
    s72_ent *e = NULL; for (int i = 0; i < g_s72_n; i++) if (g_s72[i].pool == pl && g_s72[i].ra == ra && g_s72[i].inv == inv) { e = &g_s72[i]; break; }
    if (!e && g_s72_n < 256) { e = &g_s72[g_s72_n++]; memset(e, 0, sizeof *e); e->pool = pl; e->ra = ra; e->inv = inv; }
    int show = 0; if (e) { e->n++; e->n10++; if (e->n == 1 || t - e->last_ns >= 1000000000ull) { show = 1; e->last_ns = t; } }
    if (show) LOG("s72: %s pool %p +%#llx flags %#x gpu_written %d%s ra %#llx frame %llu t %.3f s%s (call %llu of this pool/ra)", inv ? "InvalidateMappedRange" : "Map",
                  (void *)pl->mem, (unsigned long long)pl->size, pl->flags, atomic_load(&((pool_t *)pl)->gpu_written), thumb >= lo && thumb < hi ? " [holds 0x2298395600]" : "",
                  (unsigned long long)ra, (unsigned long long)g_frame, (t - g_t0_ns) / 1e9, inv ? "" : "", (unsigned long long)(e ? e->n : 0));
    if (inv && show) LOG("s72:   InvalidateMappedRange range +%#llx len %#llx", (unsigned long long)off, (unsigned long long)len);
    if (!g_s72_t10) g_s72_t10 = t;
    if (t - g_s72_t10 >= 10000000000ull) {
        char b[2000]; int o = 0; b[0] = 0;
        for (int i = 0; i < g_s72_n && o < (int)sizeof b - 96; i++) if (g_s72[i].n10) {
            const pool_t *q = g_s72[i].pool; const uint64_t ql = (uint64_t)(uintptr_t)q->mem;
            o += snprintf(b + o, sizeof b - (size_t)o, "%s%s %p+%#llx ra %#llx: %llu%s", o ? "; " : "", g_s72[i].inv ? "inv" : "map", (void *)q->mem, (unsigned long long)q->size,
                          (unsigned long long)g_s72[i].ra, (unsigned long long)g_s72[i].n10, thumb >= ql && thumb < ql + q->size ? " [thumb]" : ""); g_s72[i].n10 = 0; }
        LOG("s72: last %.1f s: %s", (t - g_s72_t10) / 1e9, o ? b : "-"); g_s72_t10 = t;
    }
    pthread_mutex_unlock(&g_s72_mu);
}
NVN(nvnMemoryPoolMap, void *, const NVNmemoryPool *p) {
    if (s72_on()) s72_note((const pool_t *)p, (uint64_t)__builtin_return_address(0), 0, 0, 0);
    return ((const pool_t *)p)->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS ? NULL : ((const pool_t *)p)->mem; }   // NULL without CPU access (nvnBufferMap)
NVN(nvnMemoryPoolGetSize, size_t, const NVNmemoryPool *p) { return (size_t)((const pool_t *)p)->size; }
NVN(nvnMemoryPoolInvalidateMappedRange, void, const NVNmemoryPool *p, ptrdiff_t off, size_t n) {   // s72: logged with DM_NVN_MAPLOG=1
    if (s72_on()) s72_note((const pool_t *)p, (uint64_t)__builtin_return_address(0), 1, off, n);
#if defined(DM_SNAPRYU)
    const pool_t *pl = (const pool_t *)p;
    const unsigned mode = exposure_cpu_mode(n);
    const int tracking = vk_exposure_cpu_tracking();
    if (mode || tracking)
        exposure_pool_invalidate(off >= 0 ? pl : NULL, (uint64_t)off, n, 0, mode, tracking);
#endif
}
NVN(nvnMemoryPoolSetDebugLabel, void, NVNmemoryPool *p, const char *s) { (void)p; (void)s; }
// Debug labels: only for NVN debugging tools, unused by the host
NVN(nvnWindowSetDebugLabel, void, NVNwindow *w, const char *s) { (void)w; (void)s; }
NVN(nvnTexturePoolSetDebugLabel, void, NVNtexturePool *p, const char *s) { (void)p; (void)s; }
NVN(nvnSamplerPoolSetDebugLabel, void, NVNsamplerPool *p, const char *s) { (void)p; (void)s; }
NVN(nvnQueueSetDebugLabel, void, NVNqueue *q, const char *s) { (void)q; (void)s; }
NVN(nvnProgramSetDebugLabel, void, NVNprogram *p, const char *s) { (void)p; (void)s; }
NVN(nvnCommandBufferSetDebugLabel, void, NVNcommandBuffer *c, const char *s) { (void)c; (void)s; }
// Virtual pool (flags 0x200): a GPU address range with no storage; MapVirtual maps pages of physical pools into it. A request is 0x28 bytes: {physical pool, physical offset, virtual offset, size, storage class}.
// Host approach: if every request can be described by one "base" (same physical pool, same physical offset - virtual offset), the virtual pool's storage points straight at that memory of the physical pool -- the same semantics as one set of physical pages on the real device,
//   and buffer addresses / Metal buffer lookups land on the block the physical pool already registered. SMBW has a single 128 MB virtual pool, mapped whole by one request onto one physical pool at offset 0.
//   Inconsistent mappings (true sparse) are not implemented: reported red, returns failure. It used to always fail: the game treated the pool as unusable, a buffer later carved from it got a null pool, and MemoryPoolGetFlags read NULL+4 and crashed
typedef struct { NVNmemoryPool *phys; int64_t poff, voff; uint64_t size; int32_t storage_class, _pad; } map_req;
_Static_assert(sizeof(map_req) == 0x28, "NVNmappingRequest");
// True sparse virtual pools (Monster Hunter Rise: RE Engine's GPU heap is one 64 GB virtual pool, built from separately allocated 4 MB physical pools mapped at offsets of their own; boot maps 45 of them
// over the first 180 MB). A virtual pool larger than the whole application pool cannot be one alias of a physical pool, so at Initialize it gets an address range of its own (reserved, inaccessible),
// and every mapping request vm_remaps the physical pool's pages over its part of that range: the virtual addresses then read and write the same memory as the physical pool, as the GPU page table does
// on hardware, and buffer / texture addresses stay CPU addresses. Each run of mapped pages is registered with the replay as a pool of its own (mtl_pool_add), rebuilt when a request joins or splits runs.
// Unmapping puts inaccessible pages back. The reservation is the pool's size, at most 64 GB on the Mac and 1 GB on iOS.
// NVN maps at 4 KB, the host aliases at its 16 KB page: a request that is not 16 KB aligned (Monster Hunter Rise's ASTC 6x6 textures, whose mip tail starts 0x81000 into the texture),
// or one beyond the reservation, cannot be aliased. So every request is also kept in a page table at 4 KB (the physical memory behind each virtual page, and the mapping generation
// that set it), and the host reads textures of a sparse pool through it (nvn_sparse_copy): such a texture is uploaded from what the table points at, with unmapped pages read as 0,
// and uploaded again only when a mapping in its range changes or the CPU writes a physical page behind it (nvn_sparse_since; the physical pools are dirty-tracked). The game fills
// its sparse textures (flag 0x20, 32 GB into the pool) that way: it writes the tiles on the CPU into 4 MB physical pools, then maps them; no GPU copy writes them
// Every virtual pool gets that range at Initialize, since the game may create its textures and buffers before mapping anything; its first mapping request then decides (MapVirtual):
// one that maps the whole pool from offset 0 keeps the alias above (Mario's pool: the range is given back, and no object of the pool came before it), anything else makes the pool
// sparse. OCTOPATH TRAVELER (Unreal Engine 4) gives each streamed texture a virtual pool of its own (0x20000 to 0x560000 bytes, flags 0x2a1), creates the texture in it, maps its mip
// tail from a 4 MB physical pool and later the higher mips from other pages of it, after writing their texels there on the CPU: aliased, the texture had no storage (created before any
// mapping) and the later mappings were refused (`[RED] MapVirtual: non-contiguous mapping`). A pool larger than the application pool is sparse from the start
enum { NVRUN = 1024, VPT_LEAF = 512 };   // a page-table leaf covers 2 MB
typedef struct { const uint8_t *phys; uint64_t gen; } vpte;
struct vpool { const pool_t *pool; uint8_t *base; uint64_t len, size, top; int nrun; struct { uint64_t lo, hi; } run[NVRUN]; vpte **pt; struct vlog_ent *log; _Atomic uint64_t nlog; int noalias; };   // len: reserved; size: the pool's; top: highest mapped end so far (logged per 128 MB)
struct vlog_ent { uint64_t off, len; };   // a mapping request: the pool's change log (nvn_sparse_log_read), kept once a placement sparse texture asks for it
enum { VLOG_N = 4096 };
static struct vpool **g_vp; static int g_nvp, g_cvp;   // the pools with a range of their own, under g_vp_mu
static pthread_mutex_t g_vp_mu = PTHREAD_MUTEX_INITIALIZER;
// NVN2 s24 guard (snapryu/nvnh_rt.c nvnh_map_gen): moved before and after this file's own unmaps of a virtual pool's range, which do not go through HostMemory
static _Atomic uint64_t g_vp_unmap_gen;
uint64_t nvn_vpool_unmap_gen(void) { return atomic_load(&g_vp_unmap_gen); }
#if defined(DM_SNAPRYU)
void snapryu_map_ev_begin(const void *a, uint64_t n); void snapryu_map_ev_end(void);   // bak82 (common/host_memory.cpp): each move recorded with its range
#define VP_EV_BEGIN(a, n) snapryu_map_ev_begin((a), (n))
#define VP_EV_END() snapryu_map_ev_end()
#else
#define VP_EV_BEGIN(a, n) ((void)0)
#define VP_EV_END() ((void)0)
#endif
static _Atomic uint64_t g_vp_gen;   // bumped per mapping request
static _Atomic uint64_t g_vp_min_lo = ~0ull, g_vp_max_hi = 0;   // fast lock-free bounds of reserved virtual pools
uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail);
#if defined(DM_SNAPRYU)
static _Atomic unsigned g_content_sparse_busy;
int nvnh_content_sparse_busy(void) { return atomic_load_explicit(&g_content_sparse_busy, memory_order_acquire) != 0; }
#endif
static struct vpool *vpool_of(const pool_t *o) { return o->vp; }
static uint8_t *vpool_reserve(pool_t *o) {   // → the reserved range, or NULL
    if (!(o->flags & 0x200)) return NULL;
#if TARGET_OS_IPHONE   // 1 GB: Monster Hunter Rise's buffers stay under 0x20100000 through its opening, its textures (32 GB in) are read through the page table, and 4 GB guest + 1 GB stays near the 5 GB proven on a phone
    uint64_t len = o->size < (1ull << 30) ? o->size : 1ull << 30;
#else
    uint64_t len = o->size < (64ull << 30) ? o->size : 64ull << 30;
#endif
    len = (len + (uint64_t)getpagesize() - 1) & ~((uint64_t)getpagesize() - 1);
    void *a = mmap(NULL, len, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (a == MAP_FAILED) { LOG("[RED] virtual pool %p: cannot reserve %#llx bytes of address space (errno %d)", (const void *)o, (unsigned long long)len, errno); return NULL; }
    struct vpool *v = calloc(1, sizeof *v);
    if (!v || !(v->pt = calloc((o->size + (2u << 20) - 1) >> 21, sizeof *v->pt))) die("sparse pool allocation failed");
    v->pool = o; v->base = a; v->len = len; v->size = o->size;
    pthread_mutex_lock(&g_vp_mu);
    if (g_nvp == g_cvp && !(g_vp = realloc(g_vp, (g_cvp = g_cvp ? 2 * g_cvp : 64) * sizeof *g_vp))) die("sparse pool table allocation failed");
    g_vp[g_nvp++] = v; o->vp = v;
    {
        uint64_t vlo = (uint64_t)(uintptr_t)a, vhi = vlo + o->size;
        uint64_t cur_lo = atomic_load_explicit(&g_vp_min_lo, memory_order_relaxed);
        while (vlo < cur_lo && !atomic_compare_exchange_weak_explicit(&g_vp_min_lo, &cur_lo, vlo, memory_order_release, memory_order_relaxed)) {}
        uint64_t cur_hi = atomic_load_explicit(&g_vp_max_hi, memory_order_relaxed);
        while (vhi > cur_hi && !atomic_compare_exchange_weak_explicit(&g_vp_max_hi, &cur_hi, vhi, memory_order_release, memory_order_relaxed)) {}
    }
    o->vmode = o->size > DM_GAME_APP_POOL ? 2 : 0;
    pthread_mutex_unlock(&g_vp_mu);
    if (o->vmode == 2) LOG("[nvn] virtual pool %p (%#llx bytes, flags %#x): sparse, own address range %p+%#llx, physical pages are remapped into it", (const void *)o, (unsigned long long)o->size, o->flags, a, (unsigned long long)len);
    return a;
}
static void vpool_drop(pool_t *o) {   // caller holds g_vp_mu
    struct vpool *v = o->vp; if (!v) return;
    for (int k = 0; k < v->nrun; k++) mtl_pool_del(v->base + v->run[k].lo);
    VP_EV_BEGIN(v->base, v->len); atomic_fetch_add(&g_vp_unmap_gen, 1); munmap(v->base, v->len); atomic_fetch_add(&g_vp_unmap_gen, 1); VP_EV_END();
    for (uint64_t l = 0; l < (v->size + (2u << 20) - 1) >> 21; l++) free(v->pt[l]);
    for (int i = 0; i < g_nvp; i++) if (g_vp[i] == v) { g_vp[i] = g_vp[--g_nvp]; break; }
    free(v->pt); free(v->log); free(v); o->vp = NULL;
}
static void vpool_release(pool_t *o) { pthread_mutex_lock(&g_vp_mu); vpool_drop(o); pthread_mutex_unlock(&g_vp_mu); }
// Mapped runs of a sparse pool: [lo, hi) sorted, disjoint, adjacent runs merged. Caller holds g_vp_mu
static void vrun_set(struct vpool *v, uint64_t lo, uint64_t hi, int mapped) {
    uint64_t nl[NVRUN][2]; int nn = 0; uint64_t mlo = lo, mhi = hi;
    for (int k = 0; k < v->nrun; k++) {
        uint64_t a = v->run[k].lo, b = v->run[k].hi;
        if (b < lo || a > hi || (!mapped && (b == lo || a == hi))) { if (nn < NVRUN) { nl[nn][0] = a; nl[nn][1] = b; nn++; } continue; }   // untouched (an unmap leaves adjacent runs alone)
        mtl_pool_del(v->base + a);
        if (mapped) { if (a < mlo) mlo = a; if (b > mhi) mhi = b; continue; }   // joins the new run
        if (a < lo && nn < NVRUN) { nl[nn][0] = a; nl[nn][1] = lo; nn++; mtl_pool_add(v->base + a, lo - a); }   // what the unmap leaves on either side
        if (b > hi && nn < NVRUN) { nl[nn][0] = hi; nl[nn][1] = b; nn++; mtl_pool_add(v->base + hi, b - hi); }
    }
    if (mapped && nn < NVRUN) { nl[nn][0] = mlo; nl[nn][1] = mhi; nn++; mtl_pool_add(v->base + mlo, mhi - mlo); }
    if (nn == NVRUN) LOG("[RED] virtual pool %p: more than %d separate mapped runs", (const void *)v->pool, NVRUN);
    for (int a = 1; a < nn; a++) for (int b = a; b > 0 && nl[b][0] < nl[b - 1][0]; b--) { uint64_t t0 = nl[b][0], t1 = nl[b][1]; nl[b][0] = nl[b - 1][0]; nl[b][1] = nl[b - 1][1]; nl[b - 1][0] = t0; nl[b - 1][1] = t1; }
    v->nrun = nn; for (int k = 0; k < nn; k++) { v->run[k].lo = nl[k][0]; v->run[k].hi = nl[k][1]; }
}
// Page table of a sparse pool (see above). Caller holds g_vp_mu
static const vpte *vpt_get(const struct vpool *v, uint64_t o) { const vpte *l = v->pt[o >> 21]; return l ? &l[(o >> 12) & (VPT_LEAF - 1)] : NULL; }
static void vpt_set(struct vpool *v, uint64_t voff, uint64_t size, const uint8_t *phys) {
#if defined(DM_SNAPRYU)
    atomic_fetch_add_explicit(&g_content_sparse_busy, 1, memory_order_acq_rel);
#endif
    uint64_t gen = atomic_fetch_add(&g_vp_gen, 1) + 1;
    if (v->log) { v->log[atomic_load_explicit(&v->nlog, memory_order_relaxed) % VLOG_N] = (struct vlog_ent){voff, size}; atomic_fetch_add_explicit(&v->nlog, 1, memory_order_release); }
    for (uint64_t o = 0; o < size; o += 0x1000) {
        vpte **l = &v->pt[(voff + o) >> 21];
        if (!*l && !phys) continue;   // never mapped: stays unmapped
        if (!*l && !(*l = calloc(VPT_LEAF, sizeof **l))) die("sparse pool page table allocation failed");
        (*l)[((voff + o) >> 12) & (VPT_LEAF - 1)] = (vpte){phys ? phys + o : NULL, gen};
    }
#if defined(DM_SNAPRYU)
    atomic_fetch_sub_explicit(&g_content_sparse_busy, 1, memory_order_release);
#endif
}
static int vpool_map(struct vpool *v, const map_req *r) {   // caller holds g_vp_mu; → 0 on failure
    uint64_t pg = (uint64_t)getpagesize();
    if (r->voff < 0 || (uint64_t)r->voff + r->size > v->size) { LOG("[RED] virtual pool %p: request at %#llx+%#llx is beyond the pool's %#llx", (const void *)v->pool, (unsigned long long)r->voff, (unsigned long long)r->size, (unsigned long long)v->size); return 0; }
    if (((uint64_t)r->voff | r->size | (uint64_t)r->poff) & 0xFFF) { LOG("[RED] virtual pool %p: request %#llx+%#llx (physical offset %#llx) is not 4 KB aligned", (const void *)v->pool, (unsigned long long)r->voff, (unsigned long long)r->size, (unsigned long long)r->poff); return 0; }
    const pool_t *ph = (const pool_t *)r->phys;
    if (ph && (!ph->mem || r->poff < 0 || (uint64_t)r->poff + r->size > ph->size)) { LOG("[RED] virtual pool %p: physical pool %p (%#llx bytes, storage %p) cannot supply %#llx+%#llx", (const void *)v->pool, (const void *)ph, (unsigned long long)ph->size, (void *)ph->mem, (unsigned long long)r->poff, (unsigned long long)r->size); return 0; }
    vpt_set(v, (uint64_t)r->voff, r->size, ph ? ph->mem + r->poff : NULL);
    vm_address_t to = (vm_address_t)(v->base + r->voff);
    // Not aliased (see above): only textures read through the page table see it; the GPU cannot address it directly
    if ((uint64_t)r->voff + r->size > v->len || ((uintptr_t)to | r->size | (uint64_t)r->voff) & (pg - 1) || (ph && (((uintptr_t)ph->mem + (uintptr_t)r->poff) & (pg - 1)))) {
        static _Atomic uint64_t n; if (!atomic_fetch_add(&n, 1)) LOG("[nvn] virtual pool %p: a request %s (%s %#llx+%#llx) is kept in the page table only: textures read it, the GPU cannot address it (later cases are not logged)",
                                                                   (const void *)v->pool, (uint64_t)r->voff + r->size > v->len ? "beyond the reservation" : "not aligned to the host page", r->phys ? "map" : "unmap", (unsigned long long)r->voff, (unsigned long long)r->size);
        return 1;
    }
    if (!r->phys) {   // unmap: inaccessible pages again
        VP_EV_BEGIN((const void *)to, r->size); atomic_fetch_add(&g_vp_unmap_gen, 1);
        const int vfail = mmap((void *)to, r->size, PROT_NONE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED;
        atomic_fetch_add(&g_vp_unmap_gen, 1); VP_EV_END();
        if (vfail) { LOG("[RED] virtual pool unmap %#lx+%#llx failed (errno %d)", (unsigned long)to, (unsigned long long)r->size, errno); return 0; }
        vrun_set(v, (uint64_t)r->voff, (uint64_t)r->voff + r->size, 0); return 1;
    }
    uintptr_t from = (uintptr_t)ph->mem + (uintptr_t)r->poff;
    vm_prot_t cur, max;
    kern_return_t kr = vm_remap(mach_task_self(), &to, r->size, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), (vm_address_t)from, FALSE, &cur, &max, VM_INHERIT_NONE);
#if defined(DM_SNAPRYU)
    // NVN2 (Windows): the compat vm_remap cannot alias pages (darwin_compat.c: KERN_NOT_SUPPORTED, 46, without copy), so the pool's own range stays inaccessible and the
    // page table, set above, is what holds the mapping: textures read it (gfx_vk_tex.c pkg_upload_ / s24 through nvn_sparse_copy, s2sp). Kept in the page table only, as a
    // request beyond the reservation is, and not a failure for the game: Mario Kart World 11-16 had 8,661 "remap failed: 46" lines and MapVirtual returned false at the first
    // one of each call, which left that call's later requests out of the page table. Logged once per pool, with the running count
    if (kr == KERN_NOT_SUPPORTED) {
        static _Atomic uint64_t nna; uint64_t c = atomic_fetch_add(&nna, 1) + 1;
        if (!v->noalias) { v->noalias = 1; LOG("[nvn] NVN2 virtual pool %p: its mappings are kept in the page table only (pages cannot be aliased into its range on this host; %llu requests so far)", (const void *)v->pool, (unsigned long long)c); }
        return 1;
    }
#endif
    if (kr != KERN_SUCCESS || to != (vm_address_t)(v->base + r->voff)) { LOG("[RED] virtual pool remap %#lx → %p (%#llx bytes) failed: %d", (unsigned long)from, (void *)(v->base + r->voff), (unsigned long long)r->size, kr); return 0; }
    mprotect((void *)to, r->size, PROT_READ | PROT_WRITE);   // the source may be write-protected by the dirty tracker at this moment; the alias itself is plain memory
    vrun_set(v, (uint64_t)r->voff, (uint64_t)r->voff + r->size, 1);
    uint64_t end = (uint64_t)r->voff + r->size;
    if (end >> 27 > v->top >> 27) LOG("[nvn] virtual pool %p: mapped up to %#llx (%d runs)", (const void *)v->pool, (unsigned long long)end, v->nrun);
    if (end > v->top) v->top = end;
    return 1;
}
NVN(nvnMemoryPoolMapVirtual, NVNboolean, NVNmemoryPool *p, int n, const NVNmappingRequest *rq) {
    pool_t *o = (pool_t *)p; const map_req *r = (const map_req *)rq;
    pthread_mutex_lock(&g_vp_mu);
    if (o->vp && o->vmode == 0 && n > 0) {   // the first mapping decides (see the sparse pools above)
        if (r[0].phys && r[0].voff == 0 && r[0].size == o->size) { vpool_drop(o); o->mem = NULL; o->vmode = 1; }
        else o->vmode = 2;
    }
    struct vpool *v = o->vmode == 2 ? vpool_of(o) : NULL; int ok = 1;
    for (int i = 0; v && i < n && ok; i++) ok = vpool_map(v, &r[i]);
    pthread_mutex_unlock(&g_vp_mu);
    if (v) return (NVNboolean)ok;
    for (int i = 0; i < n; i++) {
        const pool_t *ph = (const pool_t *)r[i].phys;
        if (!ph) continue;   // Unmapping (null physical pool): the host keeps the storage as is
        if (!ph->mem) { LOG("[RED] MapVirtual: physical pool %p has no storage", (const void *)ph); return 0; }
        uint8_t *base = ph->mem + r[i].poff - r[i].voff;
        if (r[i].voff < 0 || (uint64_t)r[i].voff + r[i].size > o->size || (uint64_t)r[i].poff + r[i].size > ph->size) { LOG("[RED] MapVirtual: request out of range (virtual %#llx+%#llx / pool %#llx, physical %#llx / pool %#llx)", (unsigned long long)r[i].voff, (unsigned long long)r[i].size, (unsigned long long)o->size, (unsigned long long)r[i].poff, (unsigned long long)ph->size); return 0; }
        if (o->mem && o->mem != base) { LOG("[RED] MapVirtual: non-contiguous mapping (true sparse) not implemented: virtual pool %p already maps to %p, this request wants %p", (void *)o, (void *)o->mem, (void *)base); return 0; }
        if (!o->mem) LOG("[nvn] MapVirtual: the storage of virtual pool %p (%#llx bytes) points at physical pool %p + %#llx", (void *)o, (unsigned long long)o->size, (const void *)ph, (unsigned long long)(r[i].poff - r[i].voff));
        o->mem = base;
    }
#if defined(DM_SNAPRYU)
    if (o->vmode == 1 && o->mem && o->size && o->size < 0x40000000ull) {
        nvn_note_pool_addr_range(o, 0, o->size);
    }
#endif
    return 1;
}

// Samplers: the getters read the parameters in the object. Reduction (min / max of the texels a filtered sample covers) maps to the Metal 26 sampler reduction mode (nvn_mtl.m samp_by_id)
NVN(nvnSamplerBuilderSetReductionFilter, void, NVNsamplerBuilder *b, NVNsamplerReduction r) { SB(b)->reduction = (uint8_t)r; }
NVN(nvnSamplerSetDebugLabel, void, NVNsampler *s, const char *l) { (void)s; (void)l; }
#define SP(s) (&((const samp_t *)(s))->p)
NVN(nvnSamplerGetMinMagFilter, void, const NVNsampler *s, NVNminFilter *mi, NVNmagFilter *ma) { *mi = (NVNminFilter)SP(s)->minf; *ma = (NVNmagFilter)SP(s)->magf; }
NVN(nvnSamplerGetWrapMode, void, const NVNsampler *s, NVNwrapMode *a, NVNwrapMode *b, NVNwrapMode *c) { *a = (NVNwrapMode)SP(s)->ws; *b = (NVNwrapMode)SP(s)->wt; *c = (NVNwrapMode)SP(s)->wr; }
NVN(nvnSamplerGetLodClamp, void, const NVNsampler *s, float *lo, float *hi) { *lo = SP(s)->lod_min; *hi = SP(s)->lod_max; }
NVN(nvnSamplerGetLodBias, float, const NVNsampler *s) { return SP(s)->lod_bias; }
NVN(nvnSamplerGetCompare, void, const NVNsampler *s, NVNcompareMode *m, NVNcompareFunc *f) { *m = (NVNcompareMode)SP(s)->cmp_mode; *f = (NVNcompareFunc)SP(s)->cmp_func; }
NVN(nvnSamplerGetBorderColor, void, const NVNsampler *s, float *c) { memcpy(c, SP(s)->border, 16); }
NVN(nvnSamplerGetMaxAnisotropy, float, const NVNsampler *s) { return SP(s)->aniso; }
NVN(nvnSamplerGetReductionFilter, NVNsamplerReduction, const NVNsampler *s) { return (NVNsamplerReduction)SP(s)->reduction; }
// whether two samplers have the same state (games use it to deduplicate sampler pool entries)
NVN(nvnSamplerCompare, NVNboolean, const NVNsampler *a, const NVNsampler *b) {
    const samp_par *x = SP(a), *y = SP(b);
    return x->minf == y->minf && x->magf == y->magf && x->ws == y->ws && x->wt == y->wt && x->wr == y->wr && x->cmp_mode == y->cmp_mode && x->cmp_func == y->cmp_func && x->reduction == y->reduction &&
           x->lod_min == y->lod_min && x->lod_max == y->lod_max && x->lod_bias == y->lod_bias && x->aniso == y->aniso && !memcmp(x->border, y->border, sizeof x->border);
}

// Texture builder / texture / view
NVN(nvnTextureBuilderSetSize2D, void, NVNtextureBuilder *b, int w, int h) { TB(b)->d.width = w; TB(b)->d.height = h; TB(b)->d.depth = 1; }
NVN(nvnTextureBuilderSetSize3D, void, NVNtextureBuilder *b, int w, int h, int d) { TB(b)->d.width = w; TB(b)->d.height = h; TB(b)->d.depth = d; }
NVN(nvnTextureBuilderSetSwizzle, void, NVNtextureBuilder *b, NVNtextureSwizzle r, NVNtextureSwizzle g, NVNtextureSwizzle bl, NVNtextureSwizzle a) {
    tex_builder_t *o = (tex_builder_t *)b; o->set_swz = 1; o->swz = (uint16_t)((r & 7) | (g & 7) << 3 | (bl & 7) << 6 | (a & 7) << 9);
    if (r != NVN_TEXTURE_SWIZZLE_R || g != NVN_TEXTURE_SWIZZLE_G || bl != NVN_TEXTURE_SWIZZLE_B || a != NVN_TEXTURE_SWIZZLE_A) ONCE_LOG("TextureBuilderSetSwizzle not identity (%d %d %d %d): remapped with a Metal view when sampling", (int)r, (int)g, (int)bl, (int)a);
}
// STENCIL: the texture reads the stencil of its depth-stencil storage, as a stencil-mode view does (tex_by_id in nvn_mtl.m). Unreal Engine 4.27 makes its stencil shader resources this way: a second texture
// on the depth buffer's storage, built in stencil mode (DRAGON QUEST VII Reimagined's character occlusion mask, edbfc7a088be545e, tests stencil bits 0x1 and 0x84 of two of them; read as depth, the
// bits followed the depth values and the hero was drawn as a dithered silhouette inside a dithered square)
NVN(nvnTextureBuilderSetDepthStencilMode, void, NVNtextureBuilder *b, NVNtextureDepthStencilMode m) { TB(b)->stencil = m == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL; }
NVN(nvnTextureBuilderGetStorageClass, NVNstorageClass, const NVNtextureBuilder *b) { (void)b; return 0; }
// Used by Bowser's Fury: the texture's channel swizzle (set by TextureBuilderSetSwizzle at build time, identity R G B A when unset) and storage class (the host has none, 0 as for the builder)
NVN(nvnTextureGetSwizzle, void, const NVNtexture *t, NVNtextureSwizzle *r, NVNtextureSwizzle *g, NVNtextureSwizzle *b, NVNtextureSwizzle *a) {
    unsigned w = tex_swz(CTX(t));
    if (r) *r = (NVNtextureSwizzle)(w & 7); if (g) *g = (NVNtextureSwizzle)(w >> 3 & 7); if (b) *b = (NVNtextureSwizzle)(w >> 6 & 7); if (a) *a = (NVNtextureSwizzle)(w >> 9 & 7);
}
NVN(nvnTextureGetStorageClass, NVNstorageClass, const NVNtexture *t) { (void)t; return 0; }
// Metroid Prime 4: Beyond reads a builder's swizzle back before building (identity R G B A when TextureBuilderSetSwizzle was not called, as for the texture)
NVN(nvnTextureBuilderGetSwizzle, void, const NVNtextureBuilder *b, NVNtextureSwizzle *r, NVNtextureSwizzle *g, NVNtextureSwizzle *bl, NVNtextureSwizzle *a) {
    const tex_builder_t *o = (const tex_builder_t *)b; unsigned w = o->set_swz ? o->swz : 2u | 3u << 3 | 4u << 6 | 5u << 9;
    if (r) *r = (NVNtextureSwizzle)(w & 7); if (g) *g = (NVNtextureSwizzle)(w >> 3 & 7); if (bl) *bl = (NVNtextureSwizzle)(w >> 6 & 7); if (a) *a = (NVNtextureSwizzle)(w >> 9 & 7);
}
NVN(nvnTextureBuilderGetZCullStorageSize, size_t, const NVNtextureBuilder *b) { return zcull_size(&TB(b)->d); }   // as for the texture (zcull_size)
// Packaged texture data in CPU memory (not written into the pool by the game): NVN copies it into the texture storage at TextureInitialize (the CPU cannot write a compressible pool; the driver copies). 13 Sentinels creates all its textures this way
NVN(nvnTextureBuilderSetPackagedTextureData, void, NVNtextureBuilder *b, const void *data) { TB(b)->pkg_data = data; }
NVN(nvnTextureGetFormat, NVNformat, const NVNtexture *t) { return (NVNformat)CTX(t)->d.format; }
NVN(nvnTextureGetTarget, NVNtextureTarget, const NVNtexture *t) { return (NVNtextureTarget)CTX(t)->d.target; }
NVN(nvnTextureSetDebugLabel, void, NVNtexture *t, const char *s) { (void)t; (void)s; }
NVN(nvnTextureViewGetLevels, NVNboolean, const NVNtextureView *v, int *base, int *n) { const view_t *w = (const view_t *)v; *base = w->base_level; *n = w->nlevels; return w->set_levels; }
NVN(nvnTextureViewGetTarget, NVNboolean, const NVNtextureView *v, NVNtextureTarget *t) { const view_t *w = (const view_t *)v; *t = (NVNtextureTarget)w->target; return w->set_target; }
NVN(nvnTextureViewSetDepthStencilMode, void, NVNtextureView *v, NVNtextureDepthStencilMode m) { VW(v)->set_dsmode = 1; VW(v)->dsmode = (uint8_t)m; }   // STENCIL: the replay binds a stencil-only view (tex_by_id)
NVN(nvnTextureViewSetSwizzle, void, NVNtextureView *v, NVNtextureSwizzle r, NVNtextureSwizzle g, NVNtextureSwizzle bl, NVNtextureSwizzle a) {
    view_t *w = VW(v); w->set_swizzle = 1; w->swz[0] = (uint8_t)r; w->swz[1] = (uint8_t)g; w->swz[2] = (uint8_t)bl; w->swz[3] = (uint8_t)a;
    if (r != NVN_TEXTURE_SWIZZLE_R || g != NVN_TEXTURE_SWIZZLE_G || bl != NVN_TEXTURE_SWIZZLE_B || a != NVN_TEXTURE_SWIZZLE_A) ONCE_LOG("TextureViewSetSwizzle not identity (%d %d %d %d): remapped with a Metal view when sampling", (int)r, (int)g, (int)bl, (int)a);
}

// Color state: alpha test function, logic op (the fields already exist in color_st)
NVN(nvnColorStateSetAlphaTest, void, NVNcolorState *s, NVNalphaFunc f) { ST(color_st, s)->alpha_func = (uint32_t)f; }
NVN(nvnColorStateSetLogicOp, void, NVNcolorState *s, NVNlogicOp op) { ST(color_st, s)->logic_op = (uint32_t)op; }
// Getters and the rest of the multisample state: Pokémon Legends: Z-A (Trinity, SDK 19) reads its state objects and builders back when it builds its pipeline states; the stub returned
// whatever was left in x0 (the object's address), so a blend enable or depth test read back as true, a texture builder's width as an address
NVN(nvnColorStateGetBlendEnable, NVNboolean, const NVNcolorState *s, int i) { return i >= 0 && i < 8 && (((const color_st *)s)->blend_en >> i & 1); }
NVN(nvnColorStateGetAlphaTest, NVNalphaFunc, const NVNcolorState *s) { return (NVNalphaFunc)((const color_st *)s)->alpha_func; }
NVN(nvnColorStateGetLogicOp, NVNlogicOp, const NVNcolorState *s) { return (NVNlogicOp)((const color_st *)s)->logic_op; }
NVN(nvnChannelMaskStateGetChannelMask, void, const NVNchannelMaskState *s, int i, NVNboolean *r, NVNboolean *g, NVNboolean *b, NVNboolean *a) {
    uint32_t m = i >= 0 && i < 8 ? ((const chmask_st *)s)->mask >> (4 * i) & 0xf : 0;
    if (r) *r = (m & 1) != 0; if (g) *g = (m & 2) != 0; if (b) *b = (m & 4) != 0; if (a) *a = (m & 8) != 0;
}
NVN(nvnBlendStateGetBlendTarget, int, const NVNblendState *s) { return (int)((const blend_st *)s)->target; }
NVN(nvnBlendStateGetBlendFunc, void, const NVNblendState *s, NVNblendFunc *sr, NVNblendFunc *dr, NVNblendFunc *sa, NVNblendFunc *da) {
    const blend_st *o = (const blend_st *)s;
    if (sr) *sr = (NVNblendFunc)o->src_rgb; if (dr) *dr = (NVNblendFunc)o->dst_rgb; if (sa) *sa = (NVNblendFunc)o->src_a; if (da) *da = (NVNblendFunc)o->dst_a;
}
NVN(nvnBlendStateGetBlendEquation, void, const NVNblendState *s, NVNblendEquation *er, NVNblendEquation *ea) {
    const blend_st *o = (const blend_st *)s; if (er) *er = (NVNblendEquation)o->eq_rgb; if (ea) *ea = (NVNblendEquation)o->eq_a;
}
NVN(nvnBlendStateGetAdvancedMode, NVNblendAdvancedMode, const NVNblendState *s) { return (NVNblendAdvancedMode)((const blend_st *)s)->adv; }
NVN(nvnBlendStateGetAdvancedPremultipliedSrc, NVNboolean, const NVNblendState *s) { return !((const blend_st *)s)->adv_npm; }
NVN(nvnBlendStateGetAdvancedOverlap, NVNblendAdvancedOverlap, const NVNblendState *s) { return (NVNblendAdvancedOverlap)((const blend_st *)s)->adv_ovl; }
NVN(nvnPolygonStateGetCullFace, NVNface, const NVNpolygonState *s) { return (NVNface)((const poly_st *)s)->cull; }
NVN(nvnPolygonStateGetFrontFace, NVNfrontFace, const NVNpolygonState *s) { return (NVNfrontFace)((const poly_st *)s)->front; }
NVN(nvnPolygonStateGetPolygonMode, NVNpolygonMode, const NVNpolygonState *s) { return (NVNpolygonMode)((const poly_st *)s)->mode; }
NVN(nvnPolygonStateGetPolygonOffsetEnables, NVNpolygonOffsetEnable, const NVNpolygonState *s) { return (NVNpolygonOffsetEnable)((const poly_st *)s)->offset_en; }
NVN(nvnDepthStencilStateGetDepthTestEnable, NVNboolean, const NVNdepthStencilState *s) { return ((const ds_st *)s)->dt; }
NVN(nvnDepthStencilStateGetDepthWriteEnable, NVNboolean, const NVNdepthStencilState *s) { return ((const ds_st *)s)->dw; }
NVN(nvnDepthStencilStateGetDepthFunc, NVNdepthFunc, const NVNdepthStencilState *s) { return (NVNdepthFunc)((const ds_st *)s)->df; }
NVN(nvnDepthStencilStateGetStencilTestEnable, NVNboolean, const NVNdepthStencilState *s) { return ((const ds_st *)s)->st; }
NVN(nvnDepthStencilStateGetStencilFunc, NVNstencilFunc, const NVNdepthStencilState *s, NVNface f) { const ds_st *o = (const ds_st *)s; return (NVNstencilFunc)(f == NVN_FACE_BACK ? o->sf_b : o->sf_f); }
NVN(nvnDepthStencilStateGetStencilOp, void, const NVNdepthStencilState *s, NVNface f, NVNstencilOp *fail, NVNstencilOp *zfail, NVNstencilOp *zpass) {
    const ds_st *o = (const ds_st *)s; int b = f == NVN_FACE_BACK;
    if (fail) *fail = (NVNstencilOp)(b ? o->fail_b : o->fail_f); if (zfail) *zfail = (NVNstencilOp)(b ? o->zfail_b : o->zfail_f); if (zpass) *zpass = (NVNstencilOp)(b ? o->zpass_b : o->zpass_f);
}
// Multisample state: recorded only (the replay uses the sample count, multisample enable and alpha to coverage)
NVN(nvnMultisampleStateSetAlphaToCoverageDither, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->a2c_dither = B(e) != 0; }
NVN(nvnMultisampleStateSetRasterSamples, void, NVNmultisampleState *s, int n) { ST(ms_st, s)->raster_samples = (uint8_t)n; }
NVN(nvnMultisampleStateSetCoverageModulationMode, void, NVNmultisampleState *s, NVNcoverageModulationMode m) { ST(ms_st, s)->cov_mod = (uint8_t)m; }
NVN(nvnMultisampleStateSetCoverageToColorEnable, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->cov2color_en = B(e) != 0; }
NVN(nvnMultisampleStateSetCoverageToColorOutput, void, NVNmultisampleState *s, int i) { ST(ms_st, s)->cov2color_out = (uint8_t)i; }
NVN(nvnMultisampleStateSetSampleLocationsGridEnable, void, NVNmultisampleState *s, uint32_t e) { ST(ms_st, s)->sl_grid = B(e) != 0; }
NVN(nvnMultisampleStateGetAlphaToCoverageEnable, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->a2c; }
NVN(nvnMultisampleStateGetAlphaToCoverageDither, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->a2c_dither; }
NVN(nvnMultisampleStateGetRasterSamples, int, NVNmultisampleState *s) { return ((const ms_st *)s)->raster_samples; }
NVN(nvnMultisampleStateGetCoverageModulationMode, NVNcoverageModulationMode, const NVNmultisampleState *s) { return (NVNcoverageModulationMode)((const ms_st *)s)->cov_mod; }
NVN(nvnMultisampleStateGetCoverageToColorEnable, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->cov2color_en; }
NVN(nvnMultisampleStateGetCoverageToColorOutput, int, const NVNmultisampleState *s) { return ((const ms_st *)s)->cov2color_out; }
NVN(nvnMultisampleStateGetSampleLocationsEnable, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->sl_en; }
NVN(nvnMultisampleStateGetSampleLocationsGridEnable, NVNboolean, const NVNmultisampleState *s) { return ((const ms_st *)s)->sl_grid; }
// Builder and pool queries
NVN(nvnBufferBuilderGetSize, size_t, const NVNbufferBuilder *b) { return (size_t)((const buf_builder_t *)b)->size; }
NVN(nvnBufferBuilderGetMemoryOffset, ptrdiff_t, const NVNbufferBuilder *b) { return (ptrdiff_t)((const buf_builder_t *)b)->off; }
// The storage set with SetStorage (EA SPORTS FC 27's Frostbite renderer reads it back from its texture builders before it initializes the textures). The pool getters return the
// pool's address, as nvnTextureGetMemoryPool does; the header the prototypes come from declares the builders' by value, so they get no signature check
NVN_NOPROTO(nvnBufferBuilderGetMemoryPool, NVNmemoryPool *, const NVNbufferBuilder *b) { return (NVNmemoryPool *)((const buf_builder_t *)b)->pool; }
NVN_NOPROTO(nvnTextureBuilderGetMemoryPool, NVNmemoryPool *, const NVNtextureBuilder *b) { return (NVNmemoryPool *)((const tex_builder_t *)b)->pool; }
NVN(nvnTextureBuilderGetMemoryOffset, ptrdiff_t, const NVNtextureBuilder *b) { return (ptrdiff_t)((const tex_builder_t *)b)->off; }
NVN_NOPROTO(nvnEventBuilderGetMemoryPool, NVNmemoryPool *, const NVNeventBuilder *b) { return (NVNmemoryPool *)((const ev_builder_t *)b)->pool; }
NVN_NOPROTO(nvnEventBuilderGetMemoryOffset, int64_t, const NVNeventBuilder *b) { return ((const ev_builder_t *)b)->off; }
NVN(nvnTextureBuilderGetTarget, NVNtextureTarget, const NVNtextureBuilder *b) { return (NVNtextureTarget)((const tex_builder_t *)b)->d.target; }
NVN(nvnTextureBuilderGetWidth, int, const NVNtextureBuilder *b) { return (int)((const tex_builder_t *)b)->d.width; }
NVN(nvnTextureBuilderGetHeight, int, const NVNtextureBuilder *b) { return (int)((const tex_builder_t *)b)->d.height; }
NVN(nvnTextureBuilderGetDepth, int, const NVNtextureBuilder *b) { return (int)((const tex_builder_t *)b)->d.depth; }
NVN(nvnTextureBuilderGetLevels, int, const NVNtextureBuilder *b) { return (int)((const tex_builder_t *)b)->d.levels; }
NVN(nvnTextureBuilderGetFormat, NVNformat, const NVNtextureBuilder *b) { return (NVNformat)((const tex_builder_t *)b)->d.format; }
NVN(nvnTextureBuilderGetSamples, int, const NVNtextureBuilder *b) { return ((const tex_builder_t *)b)->d.samples; }
NVN(nvnTextureBuilderGetStride, ptrdiff_t, const NVNtextureBuilder *b) { return (ptrdiff_t)((const tex_builder_t *)b)->d.stride; }
NVN(nvnTextureViewGetFormat, NVNboolean, const NVNtextureView *v, NVNformat *f) { const view_t *w = (const view_t *)v; if (f) *f = (NVNformat)w->format; return w->set_format; }
NVN(nvnTextureViewGetDepthStencilMode, NVNboolean, const NVNtextureView *v, NVNtextureDepthStencilMode *m) { const view_t *w = (const view_t *)v; if (m) *m = (NVNtextureDepthStencilMode)w->dsmode; return w->set_dsmode; }
NVN(nvnTextureViewGetSwizzle, NVNboolean, const NVNtextureView *v, NVNtextureSwizzle *r, NVNtextureSwizzle *g, NVNtextureSwizzle *b, NVNtextureSwizzle *a) {
    const view_t *w = (const view_t *)v; NVNtextureSwizzle *o[4] = {r, g, b, a};
    for (int c = 0; c < 4; c++) if (o[c]) *o[c] = (NVNtextureSwizzle)(w->set_swizzle ? w->swz[c] : NVN_TEXTURE_SWIZZLE_R + c);
    return w->set_swizzle;
}
NVN(nvnTextureGetDepthStencilMode, NVNtextureDepthStencilMode, const NVNtexture *t) { return ((const tex_t *)t)->stencil ? NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL : NVN_TEXTURE_DEPTH_STENCIL_MODE_DEPTH; }
// Queue priority: the host has one Metal queue
NVN_NOPROTO(nvnQueueBuilderSetQueuePriority, void, NVNqueueBuilder *b, int prio) { QB(b)->prio = (uint32_t)prio; }
// The driver's external graphics debugger switch (Nsight / NVN debugger attach): Super Smash Bros. Ultimate fetches it with nvnDeviceGetProcAddress(NULL, …) before creating its device and calls
// it without a null check (main+0x37fe92c); the host has no debugger to attach
NVN_NOPROTO(nvnSetExternalDebuggerEnabledNVX, void, NVNboolean enable) { (void)enable; }
#if defined(DM_SNAPRYU)
// The NvRm surface of a texture (Super Mario Party Jamboree's movie player, subsdk0+0x30d6a4):
// SNAPRYU_MOVIE_NVRM=0: not offered (the lookup gives NULL, as before)
uint32_t snapryu_nvmap_import(uint64_t address, uint64_t size);   // source/src/core/hle/service/nvdrv/nvdrv.cpp
void nvnh_video_target(uint64_t address, uint64_t length);       // windows/gfx_vk_tex.c
enum { NVRM_SURFACE_BYTES = 0x58, NVRM_LAYOUT_PITCH = 1, NVRM_LAYOUT_BLOCK = 3, NVRM_KIND_BLOCK = 0xfe };
static const struct { int nvn; uint64_t nvrm; } k_nvrm_color[] = {
    {NVN_FORMAT_RGBA8, 0x0000000200a62120ull},
};
static uint64_t nvrm_color(int format) {
    for (size_t i = 0; i < sizeof k_nvrm_color / sizeof k_nvrm_color[0]; i++)
        if (k_nvrm_color[i].nvn == format) return k_nvrm_color[i].nvrm;
    return 0;
}
static uint32_t nvrm_pool_handle(const pool_t *p) {
    enum { POOLS = 16 };
    static struct { const uint8_t *mem; uint64_t size; uint32_t handle; } seen[POOLS];
    static int n;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    uint32_t h = 0;
    for (int i = 0; i < n && !h; i++)
        if (seen[i].mem == p->mem && seen[i].size == p->size) h = seen[i].handle;
    if (!h && n < POOLS) {
        h = snapryu_nvmap_import((uint64_t)(uintptr_t)p->mem, p->size);
        if (h) seen[n++] = (typeof(seen[0])){p->mem, p->size, h};
    }
    pthread_mutex_unlock(&mu);
    return h;
}
static int nvrm_offered(void) {
    static int on = -1;
    if (on < 0) on = dm_env_bool("SNAPRYU_MOVIE_NVRM", 1);
    return on;
}
static void nvrm_refused(const tex_t *t, const char *why) {
    static int n;
    if (n++ < 16) LOG("[RED] nvnTextureGetNvRmSurfaceNVX: texture %ux%u format %#x: %s; the movie frame is not copied into it", t->d.width, t->d.height, t->d.format, why);
}
NVN_NOPROTO(nvnTextureGetNvRmSurfaceNVX, uint64_t, const NVNtexture *texture, uint64_t unused, void *out) {
    (void)unused;
    const tex_t *t = (const tex_t *)texture;
    if (!t || !out) return 0;
    uint8_t *s = out;
    memset(s, 0, NVRM_SURFACE_BYTES);
    const uint64_t color = nvrm_color(t->d.format);
    if (!color) { nvrm_refused(t, "no NvColorFormat for its NVN format"); return 0; }
    if (!t->pool || !t->mem || t->pool->vp || t->mem < t->pool->mem || t->mem + t->L.size > t->pool->mem + t->pool->size) { nvrm_refused(t, "not in a plain memory pool"); return 0; }
    const uint32_t handle = nvrm_pool_handle(t->pool);
    if (!handle) { nvrm_refused(t, "no nvmap handle for its pool"); return 0; }
    const int linear = (t->d.flags & NVN_TEXTURE_FLAGS_LINEAR) != 0;
    const uint32_t row = t->d.width * t->L.bpb;
    const uint32_t w32[] = {t->d.width, t->d.height};
    const uint32_t lp[] = {linear ? NVRM_LAYOUT_PITCH : NVRM_LAYOUT_BLOCK, linear ? t->d.stride : (row + 63u) & ~63u};
    const uint32_t mem[] = {handle, (uint32_t)(t->mem - t->pool->mem), linear ? 0u : NVRM_KIND_BLOCK, linear ? 0u : t->L.tileH};
    memcpy(s + 0x00, w32, sizeof w32);
    memcpy(s + 0x08, &color, sizeof color);
    memcpy(s + 0x10, lp, sizeof lp);
    memcpy(s + 0x18, mem, sizeof mem);
    memcpy(s + 0x38, &t->L.size, sizeof t->L.size);
    nvnh_video_target((uint64_t)(uintptr_t)t->mem, t->L.size);
    static int said;
    if (said++ < 8) LOG("nvnTextureGetNvRmSurfaceNVX: texture %ux%u format %#x %s pitch %u, nvmap handle %u + %#x, block height log2 %u, %llu bytes",
                        t->d.width, t->d.height, t->d.format, linear ? "pitch-linear" : "block-linear", lp[1], handle, mem[1], mem[3], (unsigned long long)t->L.size);
    return t->L.size;
}
#endif
// Transform feedback (vertex outputs captured into buffers): Pokémon Legends: Z-A skins its characters this way. A vertex-only program writes skinned positions and packed normals / tangents
// under rasterizer discard, and the character draws read those buffers as vertex streams. Recorded here and run at replay by the shader's main0_tf entry point, a vertex function that stores the
// captured outputs into the bound buffers (dmsh_build.py vs_tf, the layout from the program's control section; nvn_mtl.m tf_* for the replay)
NVN(nvnCommandBufferBindTransformFeedbackBuffer, void, NVNcommandBuffer *c, int i, NVNbufferAddress a, size_t n) { *REC(c, OP_TF_BIND, p_tf_bind) = (p_tf_bind){i, 0, a, n}; }
NVN(nvnCommandBufferBindTransformFeedbackBuffers, void, NVNcommandBuffer *c, int first, int n, const NVNbufferRange *r) {
    for (int i = 0; i < n; i++) *REC(c, OP_TF_BIND, p_tf_bind) = (p_tf_bind){first + i, 0, r[i].address, r[i].size};
}
NVN(nvnCommandBufferBeginTransformFeedback, void, NVNcommandBuffer *c, NVNbufferAddress a) { *REC(c, OP_TF_STATE, p_tf_state) = (p_tf_state){0, 0, a}; }
NVN(nvnCommandBufferEndTransformFeedback, void, NVNcommandBuffer *c, NVNbufferAddress a) { *REC(c, OP_TF_STATE, p_tf_state) = (p_tf_state){1, 0, a}; }
NVN(nvnCommandBufferPauseTransformFeedback, void, NVNcommandBuffer *c, NVNbufferAddress a) { *REC(c, OP_TF_STATE, p_tf_state) = (p_tf_state){2, 0, a}; }
NVN(nvnCommandBufferResumeTransformFeedback, void, NVNcommandBuffer *c, NVNbufferAddress a) { *REC(c, OP_TF_STATE, p_tf_state) = (p_tf_state){3, 0, a}; }
NVN(nvnCommandBufferDrawTransformFeedback, void, NVNcommandBuffer *c, NVNdrawPrimitive m, NVNbufferAddress a) {
    *REC(c, OP_DRAW, p_draw) = (p_draw){.prim=m,.instances=1,.ind=a+16};
}

// Device: combined texture handle = texture id | sampler id << 20 (same encoding as the separate handles)
NVN(nvnDeviceGetTextureHandle, NVNtextureHandle, const NVNdevice *d, int tex, int samp) { (void)d; return (NVNtextureHandle)((uint64_t)(uint32_t)tex | (uint64_t)(uint32_t)samp << 20); }
// Handle for texel fetches only (Monster Hunter Rise): a fetch reads the texture descriptor and no sampler, so the handle is the texture ID with sampler ID 0
NVN(nvnDeviceGetTexelFetchHandle, NVNtextureHandle, const NVNdevice *d, int tex) { (void)d; return (NVNtextureHandle)(uint64_t)(uint32_t)tex; }
// Convert the raw 614.4 MHz report to ns on the same guest clock as GetCurrentTimestampInNanoseconds.
NVN(nvnDeviceGetTimestampInNanoseconds, uint64_t, const NVNdevice *d, const NVNcounterData *c) { (void)d; return nvn_timestamp_to_ns(c->timestamp); }
// Current GPU time (ns): the same clock as the counter timestamps -- the guest clock (guest_ns, nvn_mtl.m gpu_ticks)
NVN(nvnDeviceGetCurrentTimestampInNanoseconds, uint64_t, const NVNdevice *d) { (void)d; return guest_ns(); }
NVN(nvnDeviceRegisterFastClearColor, NVNboolean, NVNdevice *d, const float *c, NVNformat f) { (void)d; (void)c; (void)f; return 1; }
// Same as the color one: a fast clear value is only a hint to the Tegra hardware (Tears of the Kingdom registers its depth clear at startup)
NVN(nvnDeviceRegisterFastClearDepth, NVNboolean, NVNdevice *d, float v) { (void)d; (void)v; return 1; }
// The size of the driver's cache for shaders it compiles from intermediate code (The Great Ace Attorney Chronicles sets 10 at startup); the host compiles nothing at run time
NVN(nvnDeviceSetIntermediateShaderCache, void, NVNdevice *d, int n) { (void)d; (void)n; }

// Window: number of active swapchain textures
NVN_NOPROTO(nvnWindowBuilderSetNumActiveTextures, void, NVNwindowBuilder *b, int n) { WB(b)->active = n; }
NVN_NOPROTO(nvnWindowBuilderGetNumActiveTextures, int, const NVNwindowBuilder *b) { return ((const win_builder_t *)b)->active; }
NVN_NOPROTO(nvnWindowSetNumActiveTextures, void, NVNwindow *w, int n) {
    win_t *o = (win_t *)w;
    if (n <= 0 || n > o->ntex) n = o->ntex;
    if (o->active != n) ONCE_LOG("WindowSetNumActiveTextures %d (of %d)", n, o->ntex);
    o->active = n;
}
NVN_NOPROTO(nvnWindowGetNumActiveTextures, int, const NVNwindow *w) {
    const win_t *o = (const win_t *)w;
    return (o->active > 0 && o->active <= o->ntex) ? o->active : o->ntex;
}

// Command buffer memory usage: record bytes written in this recording (accumulated across segments; the host does not use control memory, always 0); the memory callback switch is ignored.
// It used to be cur - begin: once a recording overflowed into a host segment, cur is in host memory (an address below the guest begin) and it returned 0. SMBW asks for this value after recording each material setup handle,
// and on 0 (with control memory also 0) treats the recording as empty and marks the handle invalid (from main+0x4bb6c it clears bit 0 of the material entry +0x50); later draws no longer CALL it and inherit the previous object's vertex buffers / textures:
// on the iPhone a batch of draws on odd frames of the opening course fetched vertices out of bounds, giving huge triangles and NaN (black band, black-edged glow, grey stripes). Without overflow the accumulated value equals cur - begin.
// As in NVN, the count runs from the start of the command memory the game last added (AddCommandMemory), not from BeginRecording: Fire Emblem: Three Houses adds one 16 MB chunk of a ring to its main
// command buffer and records every frame into it; its memory callback (main+0x9ca960) takes chunk start + used as the position the GPU has reached and frees the ring up to there when the frame's fence
// signals. Counted per recording, the position stayed at one frame's size (about 18 KB), the ring never freed past it, and after the first 16 MB (about 15 s) the callback waited for ring space forever
NVN(nvnCommandBufferGetCommandMemoryUsed, size_t, const NVNcommandBuffer *c) { const cmd_t *m = (const cmd_t *)c;
    size_t r = m->begin ? (size_t)m->used : 0;
#if defined(DM_SNAPRYU)
    { uint64_t u; if (s55_lookup(m, &u, NULL)) r = (size_t)u; }   // s55: the callback is owed: the guest chunk's count at the overflow
#endif
#if DM_WINDOWS
    cbev(c, 'U', (uintptr_t)m->cur, r);
#endif
    return r; }
NVN(nvnCommandBufferGetControlMemoryUsed, size_t, const NVNcommandBuffer *c) { (void)c; return 0; }
NVN(nvnCommandBufferGetControlMemoryFree, size_t, const NVNcommandBuffer *c) { return ((const cmd_t *)c)->ctl_size; }
NVN(nvnCommandBufferGetControlMemorySize, size_t, const NVNcommandBuffer *c) { return ((const cmd_t *)c)->ctl_size; }
// Size and free bytes of the command memory the game last added (DRAGON QUEST XI S, Unreal Engine 4.18): as in NVN, size = used + free; free is what is left in the current segment
NVN(nvnCommandBufferGetCommandMemoryFree, size_t, const NVNcommandBuffer *c) { const cmd_t *m = (const cmd_t *)c; size_t r = m->cur && m->end > m->cur ? (size_t)(m->end - m->cur) : 0;
#if defined(DM_SNAPRYU)
    { uint64_t f; if (s55_lookup(m, NULL, &f)) r = (size_t)f; }   // s55: the callback is owed: what was left in the guest chunk
#endif
#if DM_WINDOWS
    cbev(c, 'F', (uintptr_t)m->cur, r);
#endif
    return r; }
NVN(nvnCommandBufferGetCommandMemorySize, size_t, const NVNcommandBuffer *c) { return h_nvnCommandBufferGetCommandMemoryUsed(c) + h_nvnCommandBufferGetCommandMemoryFree(c); }
NVN_NOPROTO(nvnCommandBufferSetCommandMemoryCallbackEnabled, void, NVNcommandBuffer *c, uint32_t on) { (void)c; (void)on; }

// nvnProgramSetShadersExt (NVN 55): each stage is 0x18 bytes = NVNshaderData{data, control} + one 8-byte extension field (filled from SMBW main 0x1074ff0).
// The host identifies stages by the control section and does not use the extension field: convert to plain NVNshaderData and hand it to SetShaders.
typedef struct { NVNbufferAddress data; const void *control; uint64_t ext; } shader_data_ext;
NVN_NOPROTO(nvnProgramSetShadersExt, NVNboolean, NVNprogram *p, int n, const shader_data_ext *sd) {
    if (n < 0 || n > 6) { LOG("[RED] ProgramSetShadersExt stage count %d", n); return 0; }
    NVNshaderData plain[6];
    for (int i = 0; i < n; i++) { plain[i].data = sd[i].data; plain[i].control = sd[i].control; if (sd[i].ext) ONCE_LOG("ProgramSetShadersExt extension field nonzero (%#llx): unused by the host", (unsigned long long)sd[i].ext); }
    return h_nvnProgramSetShaders(p, n, plain);
}

// NVN2 (Switch 2) creates programs from a builder: SetDefaults, SetDevice, SetShaders(count, NVNshaderData[]) and then nvnProgramInitializeFromBuilder (Donkey Kong Bananza). The stages are
// 16-byte {data, control} pairs as in NVN, so initializing from the builder is nvnProgramInitialize + nvnProgramSetShaders. The builder only keeps the caller's array, which the game keeps
// until it initializes the program (its stack frame), as other NVN builders keep their pointers
typedef struct { NVNdevice *dev; const NVNshaderData *sd; int n; } prog_builder_t;
NVN_NOPROTO(nvnProgramBuilderSetDefaults, void, void *b) { memset(b, 0, sizeof(prog_builder_t)); }
NVN_NOPROTO(nvnProgramBuilderSetDevice, void, void *b, NVNdevice *d) { ((prog_builder_t *)b)->dev = d; }
NVN_NOPROTO(nvnProgramBuilderSetShaders, void, void *b, int n, const NVNshaderData *sd) { ((prog_builder_t *)b)->n = n; ((prog_builder_t *)b)->sd = sd; }
NVN_NOPROTO(nvnProgramInitializeFromBuilder, NVNboolean, NVNprogram *p, const void *b) {
    const prog_builder_t *o = (const prog_builder_t *)b;
    return h_nvnProgramInitialize(p, o->dev) && (!o->n || h_nvnProgramSetShaders(p, o->n, o->sd));
}
// A queue NVN2 ties to a primary queue (Donkey Kong Bananza's second queue): the host executes every queue's submits in order on its one Metal queue, so the tie needs no work
NVN_NOPROTO(nvnQueueBuilderSetPrimaryQueue, void, NVNqueueBuilder *b, NVNqueue *primary) { QB(b)->primary = primary; }

// NVN2's Z-cull compression hint for 32-bit float depth: Metal's depth buffers keep their own compression, so there is nothing to set (Fire Emblem Fortune's Weave)
NVN_NOPROTO(nvnCommandBufferSetZCullZF32CompressionEnable, void, NVNcommandBuffer *c, uint32_t on) { (void)c; (void)on; }

// ---------- Native images ----------
// A decoded video picture as a texture (nn::gs::NativeImageHandle → nvnNativeImage → nvnTextureInitializeFromNativeImage; Fire Emblem Fortune's Weave's movies, main+0x1900da8, RGBA8). These are not in
// the proc table: the game imports them by name from the sdk. The handle comes from nn::codec's pool (hle_codec_video.c), which keeps the picture as RGBA in the game's pool memory: a linear texture
// over a memory pool of that memory then reads each new picture with no upload
#if defined(DM_SNAPRYU)
// SnapRYU builds no hle_codec_video.c: a Switch 2 native image is one the graphics server handed out (nx2_gsv.h Nx2NativeObjects, gsv 429/1211), looked up through the
// function the core sets (nvn_output.cpp SetNx2NativeImages), with its layout: gob_h = log2 of its block height in GOBs, -1 when pitch-linear. None set (a Switch 1
// boot, or before nx2:gsv opens): no picture, as the weak stub
static _Atomic(nvnh_native_image_fn) g_nvnh_native_image;
void nvnh_set_native_image(nvnh_native_image_fn fn) { atomic_store(&g_nvnh_native_image, fn); }
nvnh_native_image_fn nvnh_get_native_image(void) { return atomic_load(&g_nvnh_native_image); }
static int dm_native_image_bl(uint32_t handle, uint8_t **mem, uint64_t *size, uint32_t *w, uint32_t *h, uint32_t *stride, int *gob_h) {
    nvnh_native_image_fn fn = atomic_load(&g_nvnh_native_image); *gob_h = -1;
    return fn ? fn(handle, mem, size, w, h, stride, gob_h) : 0;
}
int dm_native_image(uint32_t handle, uint8_t **mem, uint64_t *size, uint32_t *w, uint32_t *h, uint32_t *stride) { int g; return dm_native_image_bl(handle, mem, size, w, h, stride, &g); }
#else
__attribute__((weak)) int dm_native_image(uint32_t handle, uint8_t **mem, uint64_t *size, uint32_t *w, uint32_t *h, uint32_t *stride) { (void)handle; (void)mem; (void)size; (void)w; (void)h; (void)stride; return 0; }   // hle_codec_video.c; graphics unit tests have no decoder
#endif
typedef struct { NVNdevice *dev; uint32_t handle; NVNformat format; } native_builder_t;   // the game gives the builder 0x100 bytes
typedef struct { NVNdevice *dev; uint32_t handle; NVNformat format; uint32_t has_pool; NVNmemoryPool pool; } native_image_t;   // and the image 0x200 (main+0x1900de0: its texture is 0x200 further on)
_Static_assert(sizeof(native_image_t) <= 0x200, "the game's NVNnativeImage");
HLE_FORCE("_Z32nvnNativeImageBuilderSetDefaultsP21NVNnativeImageBuilder", "native images are the host's", void, h_ni_defaults, native_builder_t *b) { NVNdevice *d = b->dev; memset(b, 0, sizeof *b); b->dev = d; }   // the game sets the device first
HLE_FORCE("_Z30nvnNativeImageBuilderSetDeviceP21NVNnativeImageBuilderP9NVNdevice", "native images are the host's", void, h_ni_device, native_builder_t *b, NVNdevice *d) { b->dev = d; }
HLE_FORCE("_Z41nvnNativeImageBuilderSetNativeImageHandleP21NVNnativeImageBuilderN2nn2gs17NativeImageHandleE", "native images are the host's", void, h_ni_handle, native_builder_t *b, uint32_t h) { b->handle = h; }
HLE_FORCE("_Z40nvnNativeImageBuilderSetMemoryPermissionP21NVNnativeImageBuilder30NVNnativeImageMemoryPermission", "native images are the host's: the permission has no meaning there", void, h_ni_perm, native_builder_t *b, int p) { (void)b; (void)p; }
HLE_FORCE("_Z30nvnNativeImageBuilderSetFormatP21NVNnativeImageBuilder9NVNformat", "native images are the host's", void, h_ni_format, native_builder_t *b, NVNformat f) { b->format = f; }
HLE_FORCE("_Z24nvnNativeImageInitializeP14NVNnativeImagePK21NVNnativeImageBuilder", "native images are the host's", NVNboolean, h_ni_init, native_image_t *i, const native_builder_t *b) {
    i->dev = b->dev; i->handle = b->handle; i->format = b->format; i->has_pool = 0;
    return 1;
}
HLE_FORCE("_Z22nvnNativeImageFinalizeP14NVNnativeImage", "native images are the host's", void, h_ni_fini, native_image_t *i) {
    if (i->has_pool) h_nvnMemoryPoolFinalize(&i->pool);
    i->has_pool = 0;
}
HLE_FORCE("_Z35nvnTextureInitializeFromNativeImageP10NVNtextureP14NVNnativeImage", "a linear texture over the picture's memory", NVNboolean, h_ni_texture, NVNtexture *t, native_image_t *i) {
    uint8_t *mem; uint64_t size; uint32_t w, h, stride; int gob_h = -1;
#if defined(DM_SNAPRYU)
    if (!dm_native_image_bl(i->handle, &mem, &size, &w, &h, &stride, &gob_h)) { LOG("[RED] nvnTextureInitializeFromNativeImage: handle %#x names no picture", i->handle); return 0; }
#else
    if (!dm_native_image(i->handle, &mem, &size, &w, &h, &stride)) { LOG("[RED] nvnTextureInitializeFromNativeImage: handle %#x names no picture", i->handle); return 0; }
#endif
    if (!i->has_pool) {
        NVNmemoryPoolBuilder pb; h_nvnMemoryPoolBuilderSetDefaults(&pb); h_nvnMemoryPoolBuilderSetDevice(&pb, i->dev); h_nvnMemoryPoolBuilderSetStorage(&pb, mem, size);
        h_nvnMemoryPoolBuilderSetFlags(&pb, NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED);
        if (!h_nvnMemoryPoolInitialize(&i->pool, &pb)) return 0;
        i->has_pool = 1;
    }
    NVNtextureBuilder tb; h_nvnTextureBuilderSetDefaults(&tb); h_nvnTextureBuilderSetDevice(&tb, i->dev);
    h_nvnTextureBuilderSetTarget(&tb, NVN_TEXTURE_TARGET_2D); h_nvnTextureBuilderSetFormat(&tb, i->format); h_nvnTextureBuilderSetSize2D(&tb, (int)w, (int)h); h_nvnTextureBuilderSetLevels(&tb, 1);
    // NVN2 (SnapRYU): the server's layout. Block-linear: NVN's block-linear layout with the server's block height (a packaged layout's byte 0, as nvn_tex.c reads it), its
    // row pitch then the format's width rounded to a GOB; pitch-linear (gob_h < 0, and every codec pool picture): a linear texture of that pitch, as before
    int bw, bh, bpb = nvn_fmt_bpb(i->format, &bw, &bh);
    { static int nl; if (nl++ < 8) LOG("native image %#x: NVN format %#x (%d bytes a pixel), %ux%u, pitch %u, %s", i->handle, (unsigned)i->format, bpb, w, h, stride,
          gob_h >= 0 ? "block-linear" : "pitch-linear"); }
    if (bpb && bw == 1 && (uint64_t)w * (uint64_t)bpb > stride) { static int nr; if (!nr++) LOG("[RED] native image %#x: format %#x takes %u bytes a row, past the image's pitch %u (made anyway)",
          i->handle, (unsigned)i->format, w * (uint32_t)bpb, stride); }
    if (gob_h >= 0) {
        if (bpb && bw == 1 && (((uint64_t)w * (uint64_t)bpb + 63) & ~63ull) != stride) { static int np; if (!np++) LOG("[RED] native image %#x: pitch %u is not format %#x's block-linear width (%u): its layout is approximated",
              i->handle, stride, (unsigned)i->format, (unsigned)(((uint64_t)w * (uint64_t)bpb + 63) & ~63ull)); }
        NVNpackagedTextureLayout pl; memset(&pl, 0, sizeof pl); pl.layout[0] = (unsigned char)(gob_h & 0xf);
        h_nvnTextureBuilderSetPackagedTextureLayout(&tb, &pl); h_nvnTextureBuilderSetStorage(&tb, &i->pool, 0);
    } else { h_nvnTextureBuilderSetFlags(&tb, NVN_TEXTURE_FLAGS_LINEAR); h_nvnTextureBuilderSetStride(&tb, stride); h_nvnTextureBuilderSetStorage(&tb, &i->pool, 0); }
    return h_nvnTextureInitialize(t, &tb);
}

// ---------- NVN2's DLSS ----------
// A Switch 2 game calls DLSS through NVN itself (Fire Emblem Fortune's Weave's gfxa::TaskDLSS: main+0x1913b48 makes the network, main+0xb70f00 evaluates it): a neural network on NVIDIA's GPU, with
// no counterpart here. The replay takes MetalFX's temporal scaler (nvn_mtl.m dlss_eval), which wants the same things: colour, depth, motion vectors at the input's size, the jitter and a history reset.
// The builder and the parameters are packed in place: the game's builder is 0x108 bytes of its stack frame, and the parameters hold no more than the driver's own, which keeps the same fields for
// its getters. The network's texture IDs and storage are the driver's own needs, which the scaler does not have, so they are taken and dropped
typedef struct { int32_t w, h, method, preset; uint32_t flags; } dlss_builder_t;
typedef dlss_builder_t dlss_net_t;   // the network keeps what it was built with: the game gives it 0x800 bytes
typedef struct { const NVNtexture *tex[DLSS_TEXTURES]; int32_t iw, ih, base[DLSS_TEXTURES][2]; float mv[2], jitter[2], pre_exposure; uint8_t reset, view_mask; uint16_t reserved; } dlss_params_t;
static inline int dlss_ceil_div(int v, int d) { return (v + d - 1) / d; }
// The output is this many times the input, by the builder's method (read from the game's choice at main+0x1913c24: output / input of 2 and under is 0, 3 is 1, 1 is 2)
static int dlss_factor(int method) { return method == 1 ? 3 : method == 2 ? 1 : 2; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetDefaults, void, dlss_builder_t *b) { memset(b, 0, sizeof *b); }
NVN_NOPROTO(nvnDlssNetworkBuilderSetDevice, void, dlss_builder_t *b, NVNdevice *d) { (void)b; (void)d; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetOutputResolution, void, dlss_builder_t *b, int w, int h) { b->w = w; b->h = h; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetMethod, void, dlss_builder_t *b, int m) { b->method = m; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetPreset, void, dlss_builder_t *b, int p) { b->preset = p; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetFlags, void, dlss_builder_t *b, uint32_t f) { b->flags = f; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetMaxEvaluationEntries, void, dlss_builder_t *b, int n) { (void)b; (void)n; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetTextureIDs, void, dlss_builder_t *b, const void *pool, const int *ids, int n) { (void)b; (void)pool; (void)ids; (void)n; }
NVN_NOPROTO(nvnDlssNetworkBuilderSetStorage, void, dlss_builder_t *b, void *mem, size_t n) { (void)b; (void)mem; (void)n; }
NVN_NOPROTO(nvnDlssNetworkBuilderGetStorageSize, size_t, const dlss_builder_t *b) { (void)b; return 0x1000; }   // the scaler keeps its memory on the Mac's side; a page, for a game that allocates what it is told
// dlssrange (Xenoblade Chronicles DE Switch 2 Edition 2.0.0): arguments are (optimal, smallest, largest, sharpness). DM_NVN_DLSS_RANGE=0: one size, as before
static int dlss_range_on(void) {
    static int v = -1;
    if (v < 0) v = dm_env_bool("DM_NVN_DLSS_RANGE", 1);
    return v;
}
NVN_NOPROTO(nvnDlssNetworkBuilderGetOptimalSettings, NVNboolean, const dlss_builder_t *b, int *ow, int *oh, int *minw, int *minh, int *maxw, int *maxh, float *sharp) {
    const int f = dlss_factor(b->method), w = dlss_ceil_div(b->w, f), h = dlss_ceil_div(b->h, f);
    const int range = dlss_range_on() && b->w > 0 && b->h > 0;
    int lw = range ? dlss_ceil_div(b->w, 3) : w, lh = range ? dlss_ceil_div(b->h, 3) : h;
    if (lw > w) lw = w;
    if (lh > h) lh = h;
    const int hw = range ? b->w : w, hh = range ? b->h : h;
    if (ow) *ow = w;
    if (oh) *oh = h;
    if (minw) *minw = lw;
    if (minh) *minh = lh;
    if (maxw) *maxw = hw;
    if (maxh) *maxh = hh;
    if (sharp) *sharp = 0;
    LOG("[nvn] dlssrange: DLSS settings for %dx%d method %d: optimal %dx%d, smallest %dx%d, largest %dx%d (DM_NVN_DLSS_RANGE=%d)", b->w, b->h, b->method, w, h, lw, lh, hw, hh, range);
    return 1;
}
NVN_NOPROTO(nvnDlssNetworkInitialize, NVNboolean, dlss_net_t *n, const dlss_builder_t *b) {
    *n = *b;
    LOG("[nvn] DLSS network %dx%d, method %d (input 1/%d), preset %d, flags %#x", b->w, b->h, b->method, dlss_factor(b->method), b->preset, b->flags);
    return 1;
}
NVN_NOPROTO(nvnDlssNetworkFinalize, void, dlss_net_t *n) { (void)n; }
// Star Fox calls this once at start with 768x432, the size of its 3D targets. The replay takes the input size from each evaluation's parameters (SetInputSubrectangleSize) and the output from its texture, so the network keeps nothing of it
NVN_NOPROTO(nvnDlssNetworkResize, NVNboolean, dlss_net_t *n, int w, int h) {
    (void)n; static int once; if (!once++) LOG("[nvn] DLSS network resized to %dx%d (each evaluation's own sizes are used)", w, h);
    return 1;
}
NVN_NOPROTO(nvnDlssParametersSetDefaults, void, dlss_params_t *p) { memset(p, 0, sizeof *p); p->pre_exposure = 1; p->mv[0] = p->mv[1] = 1; }
static void dlss_set_tex(dlss_params_t *p, int k, const NVNtexture *t, const NVNtextureView *v) {
    p->tex[k] = t;
    if (v) p->view_mask |= (uint8_t)(1u << k);
    else p->view_mask &= (uint8_t)~(1u << k);
    if (v) ONCE_LOG("[RED] DLSS parameter %d given a texture view: the whole texture is used", k);
}
NVN_NOPROTO(nvnDlssParametersSetInputColor, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_COLOR, t, v); }
NVN_NOPROTO(nvnDlssParametersSetDepth, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_DEPTH, t, v); }
NVN_NOPROTO(nvnDlssParametersSetMotionVectors, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_MOTION, t, v); }
NVN_NOPROTO(nvnDlssParametersSetOutputColor, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_OUTPUT, t, v); }
NVN_NOPROTO(nvnDlssParametersSetBiasCurrentColorMask, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_BIAS, t, v); }
NVN_NOPROTO(nvnDlssParametersSetExposureTexture, void, dlss_params_t *p, const NVNtexture *t, const NVNtextureView *v) { dlss_set_tex(p, DLSS_EXPOSURE, t, v); }
NVN_NOPROTO(nvnDlssParametersSetInputSubrectangleSize, void, dlss_params_t *p, int w, int h) { p->iw = w; p->ih = h; }
NVN_NOPROTO(nvnDlssParametersSetInputColorSubrectangleBase, void, dlss_params_t *p, int x, int y) { p->base[DLSS_COLOR][0] = x; p->base[DLSS_COLOR][1] = y; }
NVN_NOPROTO(nvnDlssParametersSetDepthSubrectangleBase, void, dlss_params_t *p, int x, int y) { p->base[DLSS_DEPTH][0] = x; p->base[DLSS_DEPTH][1] = y; }
NVN_NOPROTO(nvnDlssParametersSetMotionVectorSubrectangleBase, void, dlss_params_t *p, int x, int y) { p->base[DLSS_MOTION][0] = x; p->base[DLSS_MOTION][1] = y; }
NVN_NOPROTO(nvnDlssParametersSetOutputSubrectangleBase, void, dlss_params_t *p, int x, int y) { p->base[DLSS_OUTPUT][0] = x; p->base[DLSS_OUTPUT][1] = y; }
NVN_NOPROTO(nvnDlssParametersSetBiasCurrentColorSubrectangleBase, void, dlss_params_t *p, int x, int y) { p->base[DLSS_BIAS][0] = x; p->base[DLSS_BIAS][1] = y; }
NVN_NOPROTO(nvnDlssParametersSetMotionVectorScale, void, dlss_params_t *p, float x, float y) { p->mv[0] = x; p->mv[1] = y; }
NVN_NOPROTO(nvnDlssParametersSetJitterOffset, void, dlss_params_t *p, float x, float y) { p->jitter[0] = x; p->jitter[1] = y; }
NVN_NOPROTO(nvnDlssParametersSetPreExposure, void, dlss_params_t *p, float e) { p->pre_exposure = e; }
NVN_NOPROTO(nvnDlssParametersSetHistoryReset, void, dlss_params_t *p, uint32_t on) { p->reset = on & 0xff; }   // an NVNboolean: only its low 8 bits are the guest's
NVN_NOPROTO(nvnDlssParametersSetEvaluationIndex, void, dlss_params_t *p, int i) { (void)p; (void)i; }   // which of the network's frames in flight: the replay runs them in order
NVN_NOPROTO(nvnCommandBufferEvaluateDlss, void, NVNcommandBuffer *c, const dlss_net_t *n, const dlss_params_t *p) {
    p_dlss *o = REC_SNAP(c, OP_DLSS, p_dlss, DLSS_TEXTURES);
    for (int k = 0; k < DLSS_TEXTURES; k++) {
        o->tex[k] = tex_snap(o, SNAP_OFF(p_dlss), k, p->tex[k], (uint64_t)__builtin_return_address(0));
        memcpy(o->base[k], p->base[k], sizeof o->base[k]);
    }
    o->net = (uint64_t)(uintptr_t)n; o->iw = p->iw; o->ih = p->ih; o->ow = n->w; o->oh = n->h; o->flags = n->flags;
    memcpy(o->mv, p->mv, sizeof o->mv); memcpy(o->jitter, p->jitter, sizeof o->jitter); o->pre_exposure = p->pre_exposure; o->reset = p->reset != 0; o->view_info = DLSS_VIEW_INFO | p->view_mask;
}
// NVN2 push constants: (command buffer, stage/block index, byte offset, size, data). The bytes form per-stage graphics blocks (c[24..29]) or the compute block
// (c[24] / NVN2 compute c[0] + 0x10). Donkey Kong Bananza pushes w=0; Resident Evil 4 pushes w=0 (vertex, c[25]) and w=1 (fragment, c[29]).
static void push_const(NVNcommandBuffer *c, int compute, uint64_t w, uint64_t off, uint64_t n, const void *data) {
    if (w >= 6) { static int once; if (!once++) LOG("[RED] push constants with unexpected block %#llx (compute=%d off=%#llx size=%#llx)", (unsigned long long)w, compute, (unsigned long long)off, (unsigned long long)n); }
    if (off + n > DMSH_PUSH_SIZE || !data) { static int k; if (k++ < 8) LOG("[RED] push constants at %#llx + %#llx: beyond the host's %#x-byte block, dropped", (unsigned long long)off, (unsigned long long)n, DMSH_PUSH_SIZE); return; }
    {
        static uint64_t seen[12]; static int nseen;
        uint64_t sig = ((uint64_t)(compute != 0) << 48) | ((w & 0xff) << 40) | ((off & 0xffff) << 16) | (n & 0xffff);
        int f = 0; for (int i = 0; i < nseen; i++) if (seen[i] == sig) { f = 1; break; }
        if (!f && nseen < 12) {
            seen[nseen++] = sig;
            uint32_t d[4] = {0, 0, 0, 0}; memcpy(d, data, n < 16 ? (size_t)n : 16);
            LOG("[nvn] push_const #%d: %s block=%llu off=%#llx size=%#llx words=[%#x %#x %#x %#x]",
                nseen, compute ? "compute" : "graphics", (unsigned long long)w, (unsigned long long)off, (unsigned long long)n, d[0], d[1], d[2], d[3]);
        }
    }
    p_push_const *r = RECN(c, OP_PUSH_CONST, p_push_const, data, n); r->compute = (uint8_t)(compute != 0); r->block = (uint8_t)(w & 0xff); r->offset = (uint16_t)off; r->size = (uint32_t)n; memcpy(r->data, data, n);
}
NVN_NOPROTO(nvnCommandBufferPushGraphicsConstants, void, NVNcommandBuffer *c, uint64_t w, uint64_t off, uint64_t n, const void *data) { push_const(c, 0, w, off, n, data); }
NVN_NOPROTO(nvnCommandBufferPushComputeConstants, void, NVNcommandBuffer *c, uint64_t w, uint64_t off, uint64_t n, const void *data) { push_const(c, 1, w, off, n, data); }
// NVN2 command buffer modes Donkey Kong Bananza sets on every command buffer it begins: they tune how the GPU's front end runs the commands (whether compute may overlap the next
// work, how geometry is processed, how commands are recorded), not what they produce. The host records and replays every command in order on Metal, so none changes its result.
// Logged once each with the first value; open: what the values select on the console
NVN_NOPROTO(nvnCommandBufferSetRecordingMode, void, NVNcommandBuffer *c, int mode) { (void)c; ONCE_LOG("nvnCommandBufferSetRecordingMode %d: the host records every command buffer alike", mode); }
NVN_NOPROTO(nvnCommandBufferSetGeometryProcessingMode, void, NVNcommandBuffer *c, int mode) { (void)c; ONCE_LOG("nvnCommandBufferSetGeometryProcessingMode %d: no effect on Metal", mode); }
NVN_NOPROTO(nvnCommandBufferSetComputeOverlapMode, void, NVNcommandBuffer *c, int mode) { (void)c; ONCE_LOG("nvnCommandBufferSetComputeOverlapMode %d: the host runs compute in submission order", mode); }
NVN_NOPROTO(nvnCommandBufferSetFloatBlendClamp, void, NVNcommandBuffer *c, uint32_t on) { (void)c; ONCE_LOG("nvnCommandBufferSetFloatBlendClamp %u: ignored on host", B(on)); }
NVN_NOPROTO(nvnCommandBufferSetProvokingVertexMode, void, NVNcommandBuffer *c, int mode) { (void)c; if (mode) ONCE_LOG("nvnCommandBufferSetProvokingVertexMode %d: ignored on host", mode); }
NVN_NOPROTO(nvnCommandBufferSetRepresentativeFragmentTest, void, NVNcommandBuffer *c, uint32_t on) { (void)c; ONCE_LOG("nvnCommandBufferSetRepresentativeFragmentTest %u: conservative (all fragments shaded)", B(on)); }

// nvnProgramSetSampleShading (NVN 53+): whether the program's fragment shader runs once per sample of a multisampled target. Metroid Prime Remastered sets it on its programs
// (modes 0, 1 and 2, from CGraphicsDeviceContext's sample shading state). Metal has no such switch: a fragment function runs per sample when it reads the sample index ([[sample_id]],
// what PIXLD.MYINDEX translates to) or interpolates at a sample, and once per pixel otherwise, so the mode is not applied; on the single-sample targets met so far the two agree
NVN_NOPROTO(nvnProgramSetSampleShading, NVNboolean, NVNprogram *p, int mode) { (void)p; ONCE_LOG("nvnProgramSetSampleShading mode %d: Metal shades per sample only where the shader reads the sample index", mode); return 1; }

// ---------- Commands used by newer-SDK games (SMBW): most map onto existing record formats, the replay layer is unchanged ----------
// Singular / combined forms → plural / separate forms; state the replay layer does not have yet (conditional render, depth bounds, ...) is logged once and drawing continues (better to over-draw than to drop).
#include "../tex/nvn_deswizzle.h"

NVN(nvnCommandBufferCallCommands, void, NVNcommandBuffer *c, int n, const NVNcommandHandle *h) { h_nvnCommandBufferCopyCommands(c, n, h); }   // the replay layer treats CALL and COPY alike
// Combined texture handle (texture id | sampler id << 20) is recorded into the texture slot as is: the replay layer takes the texture from the low 20 bits and the sampler from the high bits (nvn_mtl.m NVN_RB_SAMPT)
// One combined handle: recorded as the hardware lays the command out, the handle 16 bytes in, where Luigi's Mansion 3 patches it after recording (nvn_obj.h p_bind_tex1)
NVN(nvnCommandBufferBindTexture, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNtextureHandle h) { st = st_host(st);
    int32_t tb = CB(c)->tex_base, sb = CB(c)->samp_base;
    if (tb || sb) { *REC(c, OP_BIND_TEX1, p_bind_tex1) = (p_bind_tex1){st, i, (uint64_t)h, tb, sb}; return; }
    p_bind_tex1 *r = rec(c, OP_BIND_TEX1, offsetof(p_bind_tex1, tbase)); r->stage = st | BIND_TEX1_NOBASE; r->slot = i; r->h = (uint64_t)h;   // no bases: the record ends after h
}
_Static_assert(offsetof(p_bind_tex1, h) == 8, "a single texture bind keeps its handle 16 bytes into the record (8 of header)");
NVN(nvnCommandBufferBindTextures, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNtextureHandle *h) { st = st_host(st); bind_handles(c, OP_BIND_TEX, st, first, n, (const uint64_t *)h); }
// "Deferred" binding: the GPU reads the handles h points to when it executes this command, not at recording. The per-texture binding of The Legend of Zelda: Breath of the Wild's engine (main+0xec2e64) always uses it,
//   passing the address of the handle field in the texture sampler object with a count of 1; command blocks are recorded once and submitted repeatedly, and the handle is written / replaced afterwards. The host used to copy the handles at recording (mostly 0),
//   so every texture of the deferred lighting composite became the dummy texture 0 and the whole 3D picture was black. The address is recorded and the replay layer reads it when it reads the record (bh_fresh)
NVN_NOPROTO(nvnCommandBufferBindTexturesDeferred, void, NVNcommandBuffer *c, NVNshaderStage st, int first, int n, const NVNtextureHandle *h) { st = st_host(st);
    p_bind_handles *r = bind_handles(c, OP_BIND_TEX, st, first, n, (const uint64_t *)h);
    if (r && h) { r->defer = 1; r->src = (uint64_t)(uintptr_t)h; }
    if (CB(c)->tex_base || CB(c)->samp_base) ONCE_LOG("[RED] deferred-bound handles are read only at replay: the numbering base of this command buffer's bound descriptor pools is not added (pools %d / %d)", CB(c)->tex_base, CB(c)->samp_base);
}
NVN(nvnCommandBufferBindImage, void, NVNcommandBuffer *c, NVNshaderStage st, int i, NVNimageHandle h) { st = st_host(st); uint64_t v = (uint64_t)h; bind_handles(c, OP_BIND_IMG, st, i, 1, &v); }
NVN(nvnCommandBufferBindVertexBuffer, void, NVNcommandBuffer *c, int i, NVNbufferAddress a, size_t n) { NVNbufferRange r = {a, n}; h_nvnCommandBufferBindVertexBuffers(c, i, 1, &r); }

// Draws
NVN(nvnCommandBufferDrawElements, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNindexType it, int n, NVNbufferAddress ib) { h_nvnCommandBufferDrawElementsInstanced(c, pr, it, n, ib, 0, 0, 1); }
NVN(nvnCommandBufferDrawElementsBaseVertex, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNindexType it, int n, NVNbufferAddress ib, int bv) { h_nvnCommandBufferDrawElementsInstanced(c, pr, it, n, ib, bv, 0, 1); }
NVN(nvnCommandBufferDrawArraysInstanced, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, int first, int n, int bi, int inst) {
    rec_draw(c, (p_draw){pr, first, n, inst, bi});
}
// Indirect, as DrawArraysIndirect: the record at ind is read by the GPU (nvn_mtl.m draw)
// Indirect-count multi-draws (Monster Hunter Rise's GPU-driven scene: compute culling writes the draw records and a u32 count, then up to max draws are made from them; 1–49 per call,
// stride 20, the records and counts in its sparse virtual pool). Metal has no draw count read by the GPU, so small multi-draws become max ordinary indirect draws that carry the count's address
// and their index. A large call records the range once. Replay masks the argument records on the GPU, zeros past the count (nvn_mtl.m mdx_run). Both used to be empty, and the whole scene stayed undrawn
enum { MDI_INLINE = 1024 };  // larger calls keep the range in a single record
NVN(nvnCommandBufferMultiDrawElementsIndirectCount, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNindexType it, NVNbufferAddress ib, NVNbufferAddress ind, NVNbufferAddress cnt, int max, ptrdiff_t stride) {
    if (max > MDI_INLINE) { *REC(c, OP_MULTI_DRAW, p_multi_draw) = (p_multi_draw){ind, cnt, ib, stride, max, pr, it}; return; }
    for (int i = 0; i < max; i++) rec_draw_idx(c, (p_draw_idx){pr, it, 0, 0, 0, 1, ib, ind + (uint64_t)i * (uint64_t)stride, cnt, i});
}
NVN(nvnCommandBufferMultiDrawArraysIndirectCount, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNbufferAddress ind, NVNbufferAddress cnt, int max, ptrdiff_t stride) {
    if (max > MDI_INLINE) { *REC(c, OP_MULTI_DRAW, p_multi_draw) = (p_multi_draw){ind, cnt, 0, stride, max, pr, -1}; return; }
    for (int i = 0; i < max; i++) rec_draw(c, (p_draw){pr, 0, 0, 1, 0, ind + (uint64_t)i * (uint64_t)stride, cnt, i});
}
// Whether the host can read n bytes at a guest address: outside a sparse virtual pool always; inside one only where pages are mapped (nvn_mtl.m reads multi-draw counts there)
int nvn_host_readable(uint64_t a, uint64_t n) {
    int ok = 1; pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp; k++) { struct vpool *v = g_vp[k]; if (a < (uint64_t)(uintptr_t)v->base || a >= (uint64_t)(uintptr_t)v->base + v->len) continue;
        uint64_t o = a - (uint64_t)(uintptr_t)v->base; ok = 0;
        for (int r = 0; r < v->nrun; r++) if (o >= v->run[r].lo && o + n <= v->run[r].hi) { ok = 1; break; }
        break; }
    pthread_mutex_unlock(&g_vp_mu); return ok;
}
// Sparse virtual addresses alias physical pools, so guest ranges alone cannot
// prove copy independence.
int nvn_sparse_alias(uint64_t lo, uint64_t hi) {
    if (hi <= lo) return 0;
    int r = 0; pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp && !r; k++) { const struct vpool *v = g_vp[k];
        uint64_t base = (uint64_t)(uintptr_t)v->base;
        r = lo < base + v->len && base < hi;
    }
    pthread_mutex_unlock(&g_vp_mu); return r;
}
// Textures of a sparse pool, read through its page table (see the sparse pools above): whether a pool is one, a copy of a texture's bytes (unmapped pages read as 0; → bytes not mapped),
// whether its content may have changed since an upload (a mapping in its range newer than gen, or a physical page behind it written after the dirty-page stamp), and the write
// protection of the physical pages behind it (taken before an upload, as for any packaged texture)
static struct vpool *vpool_at(const void *pool, uint64_t a) {   // caller holds g_vp_mu
    struct vpool *v = pool ? ((const pool_t *)pool)->vp : NULL;
    return v && a >= (uint64_t)(uintptr_t)v->base && a < (uint64_t)(uintptr_t)v->base + v->size ? v : NULL;
}
int nvn_sparse_pool(const void *pool) { return pool && ((const pool_t *)pool)->vp; }   // no lock: set at Initialize, cleared at the first mapping (an aliased pool) or Finalize; called per texture lookup
#if defined(DM_SNAPRYU)
// Resolve by live address under the registry lock, never a deferred pool pointer.
// The F2 resolver asks within one 4 KiB page; no texture data is read here.
uint64_t nvnh_content_sparse_address(uint64_t a, uint64_t n) {
    if (!n || n > 0x1000 - (a & 0xfff)) return 0;
    uint64_t result = a;
    pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp; k++) {
        const struct vpool *v = g_vp[k]; uint64_t base = (uint64_t)(uintptr_t)v->base;
        if (a < base || a - base >= v->size) continue;
        uint64_t off = a - base; result = 0;
        const vpte *e = vpt_get(v, off);
        if (e && e->phys && n <= v->size - off) result = (uint64_t)(uintptr_t)e->phys + (off & 0xfff);
        break;
    }
    pthread_mutex_unlock(&g_vp_mu);
    return result;
}
#endif
uint64_t nvn_sparse_gen(void) { return atomic_load(&g_vp_gen); }
uint64_t nvn_sparse_copy(const void *pool, void *dst, uint64_t a, uint64_t n) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); uint64_t miss = 0;
    if (!v) { pthread_mutex_unlock(&g_vp_mu); memset(dst, 0, n); return n; }
    for (uint64_t p = 0, o = a - (uint64_t)(uintptr_t)v->base; p < n;) {
        uint64_t at = o + p, k = 0x1000 - (at & 0xFFF); if (k > n - p) k = n - p;
        const vpte *e = at < v->size ? vpt_get(v, at) : NULL;
        if (e && e->phys) memcpy((uint8_t *)dst + p, e->phys + (at & 0xFFF), k); else { memset((uint8_t *)dst + p, 0, k); miss += k; }
        p += k;
    }
    pthread_mutex_unlock(&g_vp_mu); return miss;
}
// Runs of consecutive physical pages behind [a, a+n): fn on each (nonzero stops the walk and is returned), or 1 at the first page mapped after gen (gen ~0 = do not look)
static int vpt_walk(const void *pool, uint64_t a, uint64_t n, uint64_t gen, int (*fn)(const uint8_t *, uint64_t, uint64_t), uint64_t arg) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); int r = 0;
    if (!v) { pthread_mutex_unlock(&g_vp_mu); return 1; }
    const uint8_t *rs = NULL, *re = NULL; uint64_t o = a - (uint64_t)(uintptr_t)v->base;
    for (uint64_t at = o & ~0xFFFull; at < o + n && at < v->size && !r; at += 0x1000) {
        const vpte *e = vpt_get(v, at);
        if (!e) { at |= (2u << 20) - 1; at -= 0xFFF; continue; }   // a leaf never mapped: skip its 2 MB
        if (gen != ~0ull && e->gen > gen) { r = 1; break; }
        if (!e->phys) continue;
        if (rs && e->phys == re) { re += 0x1000; continue; }
        if (rs) r = fn(rs, (uint64_t)(re - rs), arg);
        rs = e->phys; re = rs + 0x1000;
    }
    if (!r && rs) r = fn(rs, (uint64_t)(re - rs), arg);
    pthread_mutex_unlock(&g_vp_mu); return r;
}
static _Thread_local const void *t_rw_span;   // the dirty tracker's range of the last run (nvn_dirty_since_cached)
static int run_written(const uint8_t *p, uint64_t n, uint64_t stamp) { return nvn_dirty_since_cached(&t_rw_span, p, n, stamp); }
static int run_protect(const uint8_t *p, uint64_t n, uint64_t unused) { (void)unused; nvn_dirty_protect(p, n); return 0; }
int nvn_sparse_since(const void *pool, uint64_t a, uint64_t n, uint64_t gen, uint64_t stamp) { return vpt_walk(pool, a, n, gen, run_written, stamp); }
static int run_any(const uint8_t *p, uint64_t n, uint64_t unused) { (void)p; (void)n; (void)unused; return 1; }
// NVN2 2D sparse tiles (gfx_vk_tex.c s2tile_*): the runs of mapped pages in [a, a+n) as (offset from a, length) pairs, at most max of them; their count, -1 when there are
// more than max (the caller looks page by page then) or a is in no sparse pool. Leaves never mapped (2 MB) are skipped whole, so the walk costs what is mapped
int nvn_sparse_runs(const void *pool, uint64_t a, uint64_t n, uint64_t *out, int max) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); int k = 0;
    if (!v) { pthread_mutex_unlock(&g_vp_mu); return -1; }
    const uint64_t o = a - (uint64_t)(uintptr_t)v->base, end = o + n < v->size ? o + n : v->size; uint64_t rs = ~0ull;
    #define RUN_END(at_) do { uint64_t lo_ = rs > o ? rs : o, hi_ = (at_) < end ? (at_) : end; if (hi_ > lo_) { if (k == max) { k = -1; goto done; } out[2 * k] = lo_ - o; out[2 * k + 1] = hi_ - lo_; k++; } rs = ~0ull; } while (0)
    for (uint64_t at = o & ~0xFFFull; at < end; at += 0x1000) {
        const vpte *e = vpt_get(v, at);
        if (!e) { if (rs != ~0ull) RUN_END(at); at |= (2u << 20) - 1; at -= 0xFFF; continue; }   // a leaf never mapped: skip its 2 MB
        if (e->phys) { if (rs == ~0ull) rs = at; } else if (rs != ~0ull) RUN_END(at);
    }
    if (rs != ~0ull) RUN_END(end);
    #undef RUN_END
done:
    pthread_mutex_unlock(&g_vp_mu); return k;
}
int nvn_sparse_any(const void *pool, uint64_t a, uint64_t n) {   // NVN2 sparse layers (gfx_vk_tex.c s2sp_*): some page of [a, a+n) has memory behind it
    pthread_mutex_lock(&g_vp_mu); int sparse = vpool_at(pool, a) != NULL; pthread_mutex_unlock(&g_vp_mu);
    return sparse && vpt_walk(pool, a, n, ~0ull, run_any, 0);
}
int nvn_sparse_mapped(const void *pool, uint64_t a, uint64_t n) {   // every page of [a, a+n) has memory behind it
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); int ok = v != NULL;
    for (uint64_t o = v ? (a - (uint64_t)(uintptr_t)v->base) & ~0xFFFull : 0, end = v ? a - (uint64_t)(uintptr_t)v->base + n : 0; ok && o < end; o += 0x1000) { const vpte *e = o < v->size ? vpt_get(v, o) : NULL; ok = e && e->phys; }
    pthread_mutex_unlock(&g_vp_mu); return ok;
}
void nvn_sparse_protect(const void *pool, uint64_t a, uint64_t n) { vpt_walk(pool, a, n, ~0ull, run_protect, 0); }
static int run_protect_tile(const uint8_t *p, uint64_t n, uint64_t unused) { (void)unused; nvn_dirty_protect_sparse(p, n); return 0; }
void nvn_sparse_protect_tile(const void *pool, uint64_t a, uint64_t n) { vpt_walk(pool, a, n, ~0ull, run_protect_tile, 0); }
// Resolve a virtual pool (sparse vmode 2) address to its contiguous backing physical pool address (and mapped length).
uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail) {
    if (avail) *avail = 0;
    if (!a) return 0;
    uint64_t min_lo = atomic_load_explicit(&g_vp_min_lo, memory_order_acquire);
    uint64_t max_hi = atomic_load_explicit(&g_vp_max_hi, memory_order_acquire);
    if (a < min_lo || a >= max_hi) return 0;
    uint64_t res = 0, run = 0;
    pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp; k++) {
        const struct vpool *v = g_vp[k];
        uint64_t base = (uint64_t)(uintptr_t)v->base;
        if (a < base || a - base >= v->size) continue;
        uint64_t off = a - base, o0 = off & ~0xFFFull;
        const vpte *e = vpt_get(v, o0);
        if (e && e->phys) {
            const uint8_t *p0 = e->phys;
            res = (uint64_t)(uintptr_t)p0 + (off - o0);
            uint64_t mapped = 0x1000 - (off - o0);
            if (avail) {
                uint64_t cap = 64ull << 20;
                if (cap > v->size - off) cap = v->size - off;
                for (uint64_t at = o0 + 0x1000; mapped < cap && at < v->size; at += 0x1000) {
                    const vpte *f = vpt_get(v, at);
                    if (!f || f->phys != p0 + (at - o0)) break;
                    mapped += 0x1000;
                }
                if (mapped > v->size - off) mapped = v->size - off;
            }
            run = mapped;
        }
        break;
    }
    pthread_mutex_unlock(&g_vp_mu);
    if (avail) *avail = run;
    return res;
}
int nvn_in_vpool(uint64_t a) {
    uint64_t min_lo = atomic_load_explicit(&g_vp_min_lo, memory_order_acquire);
    uint64_t max_hi = atomic_load_explicit(&g_vp_max_hi, memory_order_acquire);
    if (a < min_lo || a >= max_hi) return 0;
    int hit = 0;
    pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp; k++) {
        const struct vpool *v = g_vp[k];
        uint64_t base = (uint64_t)(uintptr_t)v->base;
        if (a >= base && a - base < v->size) { hit = 1; break; }
    }
    pthread_mutex_unlock(&g_vp_mu);
    return hit;
}
int nvn_vpool_gmem_runs(uint64_t (*out)[3], int max) {
    if (!out || max <= 0 || atomic_load_explicit(&g_vp_max_hi, memory_order_acquire) == 0) return 0;
    int n = 0;
    pthread_mutex_lock(&g_vp_mu);
    for (int k = 0; k < g_nvp && n < max; k++) {
        const struct vpool *v = g_vp[k];
        const uint64_t base = (uint64_t)(uintptr_t)v->base;
        const uint64_t nleaves = (v->size + (2u << 20) - 1) >> 21;
        uint64_t cur_vlo = 0, cur_vhi = 0, cur_plo = 0;
        for (uint64_t l = 0; l < nleaves; l++) {
            const vpte *leaf = v->pt[l];
            if (!leaf) {
                if (cur_vlo < cur_vhi) {
                    if (n < max) { out[n][0] = cur_vlo; out[n][1] = cur_vhi; out[n][2] = cur_plo; n++; }
                    cur_vlo = cur_vhi = 0;
                }
                continue;
            }
            const uint64_t loff = l << 21;
            for (uint64_t p = 0; p < VPT_LEAF; p++) {
                const uint64_t off = loff + (p << 12);
                if (off >= v->size) break;
                const uint8_t *ph = leaf[p].phys;
                if (!ph) {
                    if (cur_vlo < cur_vhi) {
                        if (n < max) { out[n][0] = cur_vlo; out[n][1] = cur_vhi; out[n][2] = cur_plo; n++; }
                        cur_vlo = cur_vhi = 0;
                    }
                    continue;
                }
                const uint64_t va = base + off, pa = (uint64_t)(uintptr_t)ph;
                if (cur_vlo < cur_vhi && va == cur_vhi && pa == cur_plo + (cur_vhi - cur_vlo)) {
                    cur_vhi += 0x1000;
                } else {
                    if (cur_vlo < cur_vhi && n < max) {
                        out[n][0] = cur_vlo; out[n][1] = cur_vhi; out[n][2] = cur_plo; n++;
                    }
                    cur_vlo = va; cur_vhi = va + 0x1000; cur_plo = pa;
                }
            }
        }
        if (cur_vlo < cur_vhi && n < max) {
            out[n][0] = cur_vlo; out[n][1] = cur_vhi; out[n][2] = cur_plo; n++;
        }
    }
    pthread_mutex_unlock(&g_vp_mu);
    return n;
}
// bak84: the physical memory behind [a, a + n) when every page of it is mapped and consecutive (a's own byte, a need not be page aligned), NULL otherwise (gfx_vk_tex.c shared mip tails)
const uint8_t *nvn_sparse_range_phys(const void *pool, uint64_t a, uint64_t n) {
    if (!n) return NULL;
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); const uint8_t *p = NULL;
    if (v) { const uint64_t o = a - (uint64_t)(uintptr_t)v->base, o0 = o & ~0xFFFull, end = o + n;
        if (end <= v->size) { const vpte *e = vpt_get(v, o0); p = e ? e->phys : NULL;
            for (uint64_t at = o0 + 0x1000; p && at < end; at += 0x1000) { const vpte *f = vpt_get(v, at); if (!f || f->phys != p + (at - o0)) p = NULL; }
            if (p) p += o - o0; } }
    pthread_mutex_unlock(&g_vp_mu); return p;
}
// The physical memory behind the 64 KB tile at a: its first page when all 16 are mapped and consecutive, NULL otherwise (nvn_mtl.m keys shared sparse tiles by it, sp_share)
const uint8_t *nvn_sparse_tile_phys(const void *pool, uint64_t a) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a); const uint8_t *p = NULL;
    uint64_t o = v ? a - (uint64_t)(uintptr_t)v->base : 0;
    if (v && !(o & 0xFFFF) && o + 65536 <= v->size) {
        const vpte *e = vpt_get(v, o); p = e ? e->phys : NULL;
        for (uint64_t k = 1; p && k < 16; k++) { const vpte *f = vpt_get(v, o + (k << 12)); if (!f || f->phys != p + (k << 12)) p = NULL; }
    }
    pthread_mutex_unlock(&g_vp_mu); return p;
}
// A sparse pool's mapping requests, for a placement sparse texture (nvn_mtl.m sparse_look): walking a texture's pages at each look took half of the submit thread's time in Mario Kart World, held
// g_vp_mu against the game's own mapping calls, and the dirty-page generation it was gated on moves with any guest write. The log starts at the first call. How many requests the pool has had
// (no lock, called at each look of a texture)
uint64_t nvn_sparse_log_seq(const void *pool) {
    struct vpool *v = pool ? ((const pool_t *)pool)->vp : NULL; if (!v) return 0;
    if (!v->log) { pthread_mutex_lock(&g_vp_mu); if (!v->log && !(v->log = calloc(VLOG_N, sizeof *v->log))) die("sparse pool change log allocation failed"); pthread_mutex_unlock(&g_vp_mu); }
    return atomic_load_explicit(&v->nlog, memory_order_acquire);
}
// The requests from number *seq on as guest address ranges (lo, hi pairs, at most max); *seq moves past them. -1 when the log no longer holds them or there are more than max: scan the texture
int nvn_sparse_log_read(const void *pool, uint64_t *seq, uint64_t (*out)[2], int max) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = pool ? ((const pool_t *)pool)->vp : NULL; int n = 0;
    uint64_t end = v ? atomic_load_explicit(&v->nlog, memory_order_relaxed) : 0;
    if (!v || !v->log || end - *seq > VLOG_N || end - *seq > (uint64_t)max) n = -1;
    else for (uint64_t k = *seq; k < end; k++, n++) { const struct vlog_ent *e = &v->log[k % VLOG_N]; out[n][0] = (uint64_t)(uintptr_t)v->base + e->off; out[n][1] = out[n][0] + e->len; }
    *seq = end;
    pthread_mutex_unlock(&g_vp_mu); return n;
}
// One tile of a placement sparse texture (nvn_mtl.m sparse_sync) in one walk: bit 0 every page of [a, a+n) has memory behind it, bit 1 a mapping in it is newer than gen or a physical
// page behind it was written after the dirty-page stamp. -1 outside a sparse pool
int nvn_sparse_tile_state(const void *pool, uint64_t a, uint64_t n, uint64_t gen, uint64_t stamp) {
    pthread_mutex_lock(&g_vp_mu); struct vpool *v = vpool_at(pool, a);
    if (!v) { pthread_mutex_unlock(&g_vp_mu); return -1; }
    int all = 1, chg = 0; const uint8_t *rs = NULL, *re = NULL;
    for (uint64_t o = (a - (uint64_t)(uintptr_t)v->base) & ~0xFFFull, end = a - (uint64_t)(uintptr_t)v->base + n; o < end; o += 0x1000) {
        const vpte *e = o < v->size ? vpt_get(v, o) : NULL;
        if (e && e->gen > gen) chg = 1;
        if (!e || !e->phys) { all = 0; continue; }
        if (rs && e->phys == re) { re += 0x1000; continue; }
        if (rs && !chg) chg = nvn_dirty_since(rs, (uint64_t)(re - rs), stamp);
        rs = e->phys; re = rs + 0x1000;
    }
    if (rs && !chg) chg = nvn_dirty_since(rs, (uint64_t)(re - rs), stamp);
    pthread_mutex_unlock(&g_vp_mu); return all | chg << 1;
}
NVN(nvnCommandBufferDrawElementsIndirect, void, NVNcommandBuffer *c, NVNdrawPrimitive pr, NVNindexType it, NVNbufferAddress ib, NVNbufferAddress ind) {
    rec_draw_idx(c, (p_draw_idx){pr, it, 0, 0, 0, 1, ib, ind});
}

// Viewport / scissor / depth range: single and multiple forms
NVN(nvnCommandBufferSetViewport, void, NVNcommandBuffer *c, int x, int y, int w, int h) { float v[4] = {(float)x, (float)y, (float)w, (float)h}; h_nvnCommandBufferSetViewports(c, 0, 1, v); }
NVN(nvnCommandBufferSetScissors, void, NVNcommandBuffer *c, int first, int n, const int *r) {
    if (n <= 0) return;
    if (first < 0 || first + n > 16) { LOG("[RED] SetScissors first=%d n=%d", first, n); return; }
    if (first == 0 && n == 1) { h_nvnCommandBufferSetScissor(c, r[0], r[1], r[2], r[3]); return; }
    p_scissors *p = RECN(c, OP_SCISSORS, p_scissors, r, n); p->first = first; p->n = n;
    memcpy(p->r, r, (size_t)n * sizeof(p_scissor));
}
NVN(nvnCommandBufferSetDepthRanges, void, NVNcommandBuffer *c, int first, int n, const float *r) {
    if (n <= 0) return;
    if (first < 0 || first + n > 16) { LOG("[RED] SetDepthRanges first=%d n=%d", first, n); return; }
    if (first == 0 && n == 1) { h_nvnCommandBufferSetDepthRange(c, r[0], r[1]); return; }
    p_depth_ranges *p = RECN(c, OP_DEPTH_RANGES, p_depth_ranges, r, n); p->first = first; p->n = n;
    memcpy(p->r, r, (size_t)n * sizeof(p_depth_range));
}

// GPU value write: ReportValue = write a 32-bit value to the address when this point is reached (the replay layer's event write, applied on completion)
NVN(nvnCommandBufferReportValue, void, NVNcommandBuffer *c, uint32_t v, NVNbufferAddress a) {
    uint8_t *p = cmd_alloc(CB(c), 24); put_hdr(p, OP_SIGNAL_EVENT, 24);
    volatile uint32_t *val = (volatile uint32_t *)(uintptr_t)a; uint32_t mm = NVN_EVENT_SIGNAL_MODE_WRITE;
    memcpy(p + 8, &val, 8); memcpy(p + 16, &mm, 4); memcpy(p + 20, &v, 4);
}
// Clear a buffer to a 32-bit value: one OP_CLEAR_BUF record, filled in order within the submission at replay (fillBuffer when all bytes match, otherwise copied from a pattern buffer)
NVN(nvnCommandBufferClearBuffer, void, NVNcommandBuffer *c, NVNbufferAddress a, size_t n, uint32_t v) { *REC(c, OP_CLEAR_BUF, p_clear_buf) = (p_clear_buf){a, n, v, 0}; }

// State the replay layer does not have yet: logged once (conditional rendering is treated as "always draw")
// Render enable (profile render_cond, see OP_RENDER_COND in nvn_mtl.m): recorded and evaluated at replay; without the key everything draws, as before
NVN(nvnCommandBufferSetRenderEnable, void, NVNcommandBuffer *c, uint32_t en) {
    if (DM_GAME_RENDER_COND) *REC(c, OP_RENDER_COND, p_render_cond) = (p_render_cond){(en & 0xff) ? 2 : 3, 0, 0};
    else if (!(en & 0xff)) ONCE_LOG("[RED] SetRenderEnable(false): the host draws anyway for now");
}
NVN(nvnCommandBufferSetRenderEnableConditional, void, NVNcommandBuffer *c, NVNconditionalRenderMode m, NVNbufferAddress a) {
    if (DM_GAME_RENDER_COND) *REC(c, OP_RENDER_COND, p_render_cond) = (p_render_cond){(int)m & 1, 0, a};
    else ONCE_LOG("[RED] SetRenderEnableConditional: the host draws anyway for now");
}
// Fire Emblem: Three Houses turns depth clamp on for its scenes; ignored, the ground right under its close-up battle cameras was clipped away and the lighting pass painted the sky's fog colour there
NVN(nvnCommandBufferSetPatchSize, void, NVNcommandBuffer *c, int n) { REC(c, OP_PATCH_SIZE, p_patch_size)->n = n; }   // r69
NVN(nvnCommandBufferSetDepthBounds, void, NVNcommandBuffer *c, uint32_t en, float lo, float hi) { *REC(c, OP_DEPTH_BOUNDS, p_depth_bounds) = (p_depth_bounds){(en & 0xff) != 0, lo, hi}; }   // r69
NVN(nvnCommandBufferSetDepthClamp, void, NVNcommandBuffer *c, uint32_t en) { REC(c, OP_DEPTH_CLAMP, p_depth_clamp)->on = (en & 0xff) != 0; }
// Absolum (FNA3D's NVN driver) keeps the lower-left window origin and sets viewport 0's swizzle every frame (NEGATIVE_Y: clip y negated, how a GL-heritage renderer flips its picture).
// Ignored, its whole picture came out upside down. The replay applies it to the viewport (draw in nvn_mtl.m)
NVN(nvnCommandBufferSetViewportSwizzles, void, NVNcommandBuffer *c, int first, int n, const NVNviewportSwizzle *s) {
    if (n < 0 || first < 0 || first + n > 16) { LOG("[RED] SetViewportSwizzles first=%d n=%d", first, n); return; }
    p_vp_swizzle *r = REC(c, OP_VP_SWIZZLE, p_vp_swizzle); r->first = first; r->n = n;
    for (int i = 0; i < n; i++) for (int k = 0; k < 4; k++) r->sw[i][k] = (uint8_t)((s[4 * i + k] ^ 2 * k) & 7);
}
NVN(nvnCommandBufferSetAlphaRef, void, NVNcommandBuffer *c, float r) { REC(c, OP_ALPHA_REF, p_alpha_ref)->ref = r; }
NVN(nvnCommandBufferSetLineWidth, void, NVNcommandBuffer *c, float w) { (void)c; if (w != 1.0f) ONCE_LOG("SetLineWidth %.2f: Metal has only 1-pixel lines", w); }
NVN(nvnCommandBufferSetPointSize, void, NVNcommandBuffer *c, float s) { (void)c; (void)s; ONCE_LOG("SetPointSize: the point size comes from the shader"); }
NVN(nvnCommandBufferSetPrimitiveRestart, void, NVNcommandBuffer *c, uint32_t en, int idx) { *REC(c, OP_PRIM_RESTART, p_prim_restart) = (p_prim_restart){(en & 0xff) != 0, (uint32_t)idx}; }
// Rasterizer discard: draws run their vertex stage only (with transform feedback, the capture); recorded, and at replay such a draw rasterizes nothing (nvn_mtl.m)
NVN(nvnCommandBufferSetRasterizerDiscard, void, NVNcommandBuffer *c, uint32_t en) { REC(c, OP_RAST_DISCARD, p_rast_discard)->on = (en & 0xff) != 0; }
NVN(nvnCommandBufferSetSampleMask, void, NVNcommandBuffer *c, int m) { (void)c; if ((m & 0xffff) != 0xffff) ONCE_LOG("SetSampleMask %#x: ignored by the host for now", m); }
NVN(nvnCommandBufferSetConservativeRasterEnable, void, NVNcommandBuffer *c, uint32_t en) { (void)c; if (en & 0xff) ONCE_LOG("SetConservativeRasterEnable on: ignored by the host for now"); }
NVN(nvnCommandBufferSetTiledCacheAction, void, NVNcommandBuffer *c, NVNtiledCacheAction a) { (void)c; (void)a; }        // Tegra tiled cache hint, no Metal equivalent
// A bound target's contents may be discarded: they are undefined afterwards, so keeping them is correct (The Great Ace Attorney Chronicles discards colour target 0)
#if defined(DM_SNAPRYU)
extern uint64_t g_nvn_discards[2];
#endif
NVN(nvnCommandBufferDiscardColor, void, NVNcommandBuffer *c, int i) {
    (void)c; (void)i;
#if defined(DM_SNAPRYU)
    __atomic_fetch_add(&g_nvn_discards[0], 1, __ATOMIC_RELAXED);
#endif
}
NVN(nvnCommandBufferDiscardDepthStencil, void, NVNcommandBuffer *c) {
    (void)c;
#if defined(DM_SNAPRYU)
    __atomic_fetch_add(&g_nvn_discards[1], 1, __ATOMIC_RELAXED);
#endif
}
NVN(nvnCommandBufferSetTiledCacheTileSize, void, NVNcommandBuffer *c, int w, int h) { (void)c; (void)w; (void)h; }
NVN_NOPROTO(nvnCommandBufferSetColorReductionEnable, void, NVNcommandBuffer *c, uint32_t en) { (void)c; (void)en; }   // color compression hints
NVN_NOPROTO(nvnCommandBufferSetColorReductionThresholds, void, NVNcommandBuffer *c, int cls, const int *t) { (void)c; (void)cls; (void)t; }
// Resolve a multisample texture into a single-sample one (whole texture): recorded as a texture copy with DM_COPY_RESOLVE; replay uses Metal's multisample resolve (copy_t2t in nvn_mtl.m)
static void rec_downsample(NVNcommandBuffer *c, const NVNtexture *s, const NVNtextureView *sv, const NVNtexture *d, const NVNtextureView *dv, uint64_t ra) {
    p_copy_t2t *o = REC_SNAP(c, OP_COPY_T2T, p_copy_t2t, 2);
    o->src = tex_snap(o, SNAP_OFF(p_copy_t2t), 0, s, ra); o->dst = tex_snap(o, SNAP_OFF(p_copy_t2t), 1, d, ra);
    copy_view(&o->sv, &o->has_sv, sv); copy_view(&o->dv, &o->has_dv, dv);
    if (o->dst) { mtl_pool_gpu_written(o->dst->pool); mtl_tex_gpu_range(o->dst); }
    if (o->src) o->sr = (NVNcopyRegion){0, 0, 0, (int)o->src->d.width, (int)o->src->d.height, 1};
    if (o->dst) o->dr = (NVNcopyRegion){0, 0, 0, (int)o->dst->d.width, (int)o->dst->d.height, 1};
    o->flags = DM_COPY_RESOLVE;
}
NVN(nvnCommandBufferDownsample, void, NVNcommandBuffer *c, const NVNtexture *s, const NVNtexture *d) { rec_downsample(c, s, NULL, d, NULL, (uint64_t)__builtin_return_address(0)); }
NVN(nvnCommandBufferDownsampleTextureView, void, NVNcommandBuffer *c, const NVNtexture *s, const NVNtextureView *sv, const NVNtexture *d, const NVNtextureView *dv) {
    rec_downsample(c, s, sv, d, dv, (uint64_t)__builtin_return_address(0));
}

// CPU texture write (NVN WriteTexels): texture storage lives in pool memory in Tegra block-linear layout; decode the whole level → patch the region → re-encode.
// Write protection is lifted and the range marked dirty first, so the replay layer re-uploads it the next time it is used
// Non-3D textures: only the bytes inside the region are written, by block-linear address, without decoding the whole level. Metroid Dread's minimap (main+0x160e80) calls WriteTexels once per texel (a 1×1 region);
// previously every call decoded, patched and re-encoded the whole level, and after a few minutes the main thread spent whole frames there (frames stopped from 175 s). Returns −1 when the region is out of range or the format unsupported, falling back to the whole-level path
static int write_region_bl(const tex_t *t, unsigned level, unsigned layer, const NVNcopyRegion *r, const uint8_t *src, size_t row, int bw, int bh, int bpb) {
    uint32_t row_bytes, rows, slices, gbpb; uint64_t base; unsigned th, td;
    if (nvn_deswizzle_geom(&t->d, level, layer, &row_bytes, &rows, &slices, &base, &th, &td, &gbpb) || (int)gbpb != bpb || r->xoffset < 0 || r->yoffset < 0) return -1;
    uint32_t x0 = (uint32_t)(r->xoffset / bw) * (uint32_t)bpb, y0 = (uint32_t)(r->yoffset / bh);
    size_t wb = (size_t)((r->width + bw - 1) / bw) * (size_t)bpb, hb = (size_t)((r->height + bh - 1) / bh);
    if (x0 + wb > row_bytes || y0 + hb > rows) return -1;
    if (!x0 && !y0 && wb == row_bytes && hb == rows && slices == 1 && row >= row_bytes)
        return nvn_swizzle(&t->d, level, layer, src, row, t->mem);
    uint32_t lb = nvn_tex_level_gobs(&t->d, level) * 64; if (lb < row_bytes) lb = row_bytes;   // the row as laid out (padded in a sparse texture's tiled levels)
    for (size_t y = 0; y < hb; y++)
        for (size_t x = 0; x < wb;) {   // 16-byte runs are contiguous within a GOB
            uint32_t bx = x0 + (uint32_t)x; size_t n = 16 - bx % 16; if (n > wb - x) n = wb - x;
            memcpy(t->mem + base + nvn_bl_offset(bx, y0 + (uint32_t)y, 0, lb, rows, th, td), src + y * row + x, n); x += n;
        }
    return 0;
}
static void write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, size_t row, size_t img) {
    if (!t->mem) { LOG("[RED] WriteTexels: texture has no storage"); return; }
    int bw, bh, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (!bpb) { ONCE_LOG("[RED] WriteTexels: unknown format %#x", t->d.format); return; }
    texdiag("WriteTexels", t, v, r, NULL, 0);   // texdiag (log only)
    unsigned level = v && v->set_levels ? (unsigned)v->base_level : 0, layer0 = v && v->set_layers ? (unsigned)v->min_layer : 0;
    int is3d = t->d.target == NVN_TEXTURE_TARGET_3D, nz = r->depth ? r->depth : 1;
    if (!is3d) {
        size_t wb0 = (size_t)((r->width + bw - 1) / bw) * bpb, row0 = row ? row : wb0, img0 = img ? img : row0 * (size_t)((r->height + bh - 1) / bh);
        dm_guest_write_prepare(t->mem, t->L.size);
        int ok = 1;
        for (int z = 0; z < nz && ok; z++) ok = !write_region_bl(t, level, layer0 + (unsigned)(r->zoffset + z), r, src + (size_t)z * img0, row0, bw, bh, bpb);
        if (ok) { dm_guest_write_prepare(t->mem, t->L.size); mtl_tex_cpu_written(t); return; }   // again after the write: with unprotected pages (nvn_dirty_stamp_unprotected) the stamp must follow the write
    }
    uint32_t lw = t->d.width >> level ? t->d.width >> level : 1, lh = t->d.height >> level ? t->d.height >> level : 1, lz = is3d ? (t->d.depth >> level ? t->d.depth >> level : 1) : 1;
    size_t lp = (size_t)((lw + bw - 1) / bw) * bpb, lr = (lh + bh - 1) / bh;
    size_t wb = (size_t)((r->width + bw - 1) / bw) * bpb, hb = (size_t)(r->height + bh - 1) / bh;
    if (!row) row = wb;
    if (!img) img = row * hb;
    uint8_t *lin = malloc(lp * lr * lz); if (!lin) die("WriteTexels allocation failed");
    dm_guest_write_prepare(t->mem, t->L.size);
    // when the region is exactly the whole level (2D) every texel is overwritten, so the old content need not be decoded first (movies write whole frames; saves one deswizzle per 1080p frame)
    int whole = !is3d && !r->xoffset && !r->yoffset && (uint32_t)r->width == lw && (uint32_t)r->height == lh;
    for (int z = 0; z < nz; z++) {
        unsigned layer = is3d ? 0 : layer0 + (unsigned)(r->zoffset + z);
        if (((is3d && z == 0) || !is3d) && !whole) if (nvn_deswizzle(&t->d, level, layer, t->mem, lin, lp)) { ONCE_LOG("[RED] WriteTexels deswizzle failed (format %#x target %d)", t->d.format, t->d.target); free(lin); return; }
        uint8_t *dst = lin + (is3d ? (size_t)(r->zoffset + z) * lp * lr : 0) + (size_t)(r->yoffset / bh) * lp + (size_t)(r->xoffset / bw) * bpb;
        for (size_t y = 0; y < hb; y++) memcpy(dst + y * lp, src + (size_t)z * img + y * row, wb);
        if (!is3d || z == nz - 1) nvn_swizzle(&t->d, level, layer, lin, lp, t->mem);
    }
    free(lin);
    dm_guest_write_prepare(t->mem, t->L.size);   // again after the write (as above)
    mtl_tex_cpu_written(t);
}
NVN(nvnTextureWriteTexels, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, const void *src) { write_texels(CTX(t), (const view_t *)v, r, src, 0, 0); }
// with the source's row and image strides in bytes (0 = tightly packed, as WriteTexels)
NVN(nvnTextureWriteTexelsStrided, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, const void *src, ptrdiff_t row, ptrdiff_t img) {
    write_texels(CTX(t), (const view_t *)v, r, src, (size_t)row, (size_t)img);
}
// GPU copies into a texture the host uploads from its storage (tex_mtl_'s packaged textures: a packaged layout, CPU-written, or registered by tex_flush_upload / tex_dirty_upload and not
// resolved yet): the hardware's copy writes the storage, so the host writes the copied bytes there as well (copy_b2t / copy_t2t in nvn_mtl.m), and an upload from the storage later
// carries them. Yoshi's Crafted World's texture streamer re-creates a texture with more levels, copies the resident levels from the old texture on the GPU (Unreal's
// RHIAsyncReallocateTexture2D: nvnCommandBufferCopyTextureToTexture, a level at a time) and writes the new, finer levels from the CPU; uploaded from the storage, the copied levels held
// what the pool had there before (another texture's data, zeros), and the Yoshis' felt sampled speckles from the moment a level streamed in. −1 when the copy cannot be mirrored (3D,
// a format mismatch, a region out of range): the GPU copy alone then stands until the next upload
static int mirror_prepare(const tex_t *t, unsigned level, unsigned layer) {   // unprotect (and mark written) the storage of one level of one layer
    uint64_t lo = nvn_tex_level_offset(&t->d, level), hi = level + 1 < t->d.levels ? nvn_tex_level_offset(&t->d, level + 1) : t->L.layer_size;
    if (hi <= lo || hi > t->L.layer_size || (uint64_t)layer * t->L.layer_size + hi > t->L.size) return -1;
    dm_guest_write_prepare(t->mem + (uint64_t)layer * t->L.layer_size + lo, hi - lo);
    return 0;
}
int nvn_tex_mirror_b2t(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, const uint8_t *src, size_t row, size_t img) {
    int bw, bh, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (!t->mem || !bpb || t->d.target == NVN_TEXTURE_TARGET_3D || level >= t->d.levels) return -1;
    int nz = r->depth ? r->depth : 1;
    for (int z = 0; z < nz; z++) {
        unsigned layer = layer0 + (unsigned)(r->zoffset + z);
        if (mirror_prepare(t, level, layer) || write_region_bl(t, level, layer, r, src + (size_t)z * img, row, bw, bh, bpb)) return -1;
    }
    return 0;
}
// z4: a linear target's rows (row bytes each, tight in src) written at the texture's stride into its storage, through the backing alias when no page of the range is
// protected or busy (nvn_dirty_gpu_write stamps them), else the normal way (dm_guest_write_prepare first). The row padding is never written
int nvn_tex_mirror_lin_alias(const tex_t *t, const uint8_t *src, size_t row, uint32_t h, size_t stride, int *alias, int *normal) {
    if (!t->mem || !h || !row || stride < row) return -1;
    size_t len = (size_t)(h - 1) * stride + row;
    if (len > t->L.size) return -1;
#if defined(DM_SNAPRYU)
    void *nvnh_import_alias(const void *mem, uint64_t size);
    uint8_t *al = (uint8_t *)nvnh_import_alias(t->mem, t->L.size);
#else
    uint8_t *al = NULL;
#endif
    uint8_t *dst;
    if (al && nvn_dirty_gpu_write(t->mem, len) == 0) { dst = al; (*alias)++; }
    else { dm_guest_write_prepare(t->mem, len); dst = t->mem; (*normal)++; }
    for (uint32_t y = 0; y < h; y++) memcpy(dst + (size_t)y * stride, src + (size_t)y * row, row);
    return 0;
}
// s56b: nvn_tex_mirror_b2t through SnapRYU's alias of the backing memory (the same physical pages, a view never protected): no dm_guest_write_prepare. Per layer,
// when the level's pages are tracked and none is protected or busy (nvn_dirty_gpu_write stamps them) and an alias exists; otherwise that layer goes the normal
// way. *alias / *normal count the layers written each way
int nvn_tex_mirror_b2t_alias(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, const uint8_t *src, size_t row, size_t img, int *alias, int *normal) {
    int bw, bh, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (!t->mem || !bpb || t->d.target == NVN_TEXTURE_TARGET_3D || level >= t->d.levels) return -1;
#if defined(DM_SNAPRYU)
    void *nvnh_import_alias(const void *mem, uint64_t size);
    uint8_t *al = (uint8_t *)nvnh_import_alias(t->mem, t->L.size);
#else
    uint8_t *al = NULL;
#endif
    int nz = r->depth ? r->depth : 1;
    for (int z = 0; z < nz; z++) {
        unsigned layer = layer0 + (unsigned)(r->zoffset + z);
        uint64_t lo = nvn_tex_level_offset(&t->d, level), hi = level + 1 < t->d.levels ? nvn_tex_level_offset(&t->d, level + 1) : t->L.layer_size;
        if (hi <= lo || hi > t->L.layer_size || (uint64_t)layer * t->L.layer_size + hi > t->L.size) return -1;
        if (al && nvn_dirty_gpu_write(t->mem + (uint64_t)layer * t->L.layer_size + lo, hi - lo) == 0) {
            tex_t ta = *t; ta.mem = al;
            if (write_region_bl(&ta, level, layer, r, src + (size_t)z * img, row, bw, bh, bpb)) return -1;
            (*alias)++;
        } else {
            if (mirror_prepare(t, level, layer) || write_region_bl(t, level, layer, r, src + (size_t)z * img, row, bw, bh, bpb)) return -1;
            (*normal)++;
        }
    }
    return 0;
}
int nvn_tex_mirror_t2t(const tex_t *s, unsigned sl, unsigned ss, const NVNcopyRegion *sr, const tex_t *d, unsigned dl, unsigned ds, const NVNcopyRegion *dr) {
    int bw, bh, bpb = nvn_fmt_bpb(s->d.format, &bw, &bh), dbw, dbh, dbpb = nvn_fmt_bpb(d->d.format, &dbw, &dbh);
    if (!s->mem || !d->mem || !bpb || bpb != dbpb || bw != dbw || bh != dbh || s->d.target == NVN_TEXTURE_TARGET_3D || d->d.target == NVN_TEXTURE_TARGET_3D) return -1;
    if (sl >= s->d.levels || dl >= d->d.levels || sr->width != dr->width || sr->height != dr->height || sr->xoffset < 0 || sr->yoffset < 0) return -1;
    uint32_t lw = s->d.width >> sl ? s->d.width >> sl : 1, lh = s->d.height >> sl ? s->d.height >> sl : 1;
    size_t lp = (size_t)((lw + bw - 1) / bw) * bpb, lr = (lh + bh - 1) / bh, x0 = (size_t)(sr->xoffset / bw) * bpb, y0 = (size_t)(sr->yoffset / bh);
    if (x0 + (size_t)((sr->width + bw - 1) / bw) * bpb > lp || y0 + (size_t)((sr->height + bh - 1) / bh) > lr) return -1;
    uint8_t *lin = malloc(lp * lr); if (!lin) die("texture copy mirror allocation failed");
    int nz = sr->depth ? sr->depth : 1, ok = 1;
    for (int z = 0; z < nz && ok; z++) {
        unsigned layer = ds + (unsigned)(dr->zoffset + z);
        ok = !nvn_deswizzle(&s->d, sl, ss + (unsigned)(sr->zoffset + z), s->mem, lin, lp) && !mirror_prepare(d, dl, layer) && !write_region_bl(d, dl, layer, dr, lin + y0 * lp + x0, lp, bw, bh, bpb);
    }
    free(lin);
    return ok ? 0 : -1;
}
// The movie decoder's native-texture output (DecoderMode 2, hle_movie.c): a whole frame into level 0 of the client texture, as WriteTexels does; returns the texture format, or −1 when the object is not a texture
int nvn_host_write_texture(const void *nvntex, const void *src, int w, int h, size_t row, int *tw, int *th) {
    const tex_t *t = nvntex;
    uint32_t mg = 0; vm_size_t got = 0;   // the value the client gives is not necessarily a pointer: test-read first
    if (!t || (uintptr_t)t & 7 || vm_read_overwrite(mach_task_self(), (vm_address_t)t, 4, (vm_address_t)&mg, &got) != KERN_SUCCESS || got != 4) return -1;
    if (t->magic != MAGIC('T', 'E', 'X', 0)) return -1;
    if (tw) *tw = (int)t->d.width;
    if (th) *th = (int)t->d.height;
    if (src) { NVNcopyRegion r = {0, 0, 0, w, h, 1}; write_texels(t, NULL, &r, src, row, 0); }
    return (int)t->d.format;
}
// work the host finished on the CPU: the sync object counts as signalled at once (fence 0 is always complete)
int nvn_host_signal_sync(void *nvnsync) {
    sync_t *o = nvnsync;
    uint32_t mg = 0; vm_size_t got = 0;
    if (!o || (uintptr_t)o & 7 || vm_read_overwrite(mach_task_self(), (vm_address_t)o, 4, (vm_address_t)&mg, &got) != KERN_SUCCESS || got != 4) return -1;
    if (o->magic != MAGIC('S', 'Y', 'N', 'C')) return -1;
    o->fence = 0; o->fenced = 1; return 0;
}
NVN(nvnTextureFlushTexels, void, const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r) { (void)t; (void)v; (void)r; }   // unified memory + dirty page tracking: nothing to flush
