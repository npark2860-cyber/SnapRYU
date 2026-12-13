// SPDX-License-Identifier: GPL-3.0-or-later
// NVN path, step 6 (SnapRYU_UT docs NVN_HOST_BRIDGE.md 4.5): see nvn_display.h.
// Ordering. Read after write: the host submits a frame's work on the graphics queue (under Scheduler::submit_mutex) before its present
// reaches the compositor, so the copy, recorded later and submitted later on the same queue, comes after it in submission order; the
// barrier before the copy (all commands, all memory writes) makes those writes visible to it. The host's timeline value is not
// waited on: the host submits at commit, not from a thread of its own, so nothing of the frame can still be unsubmitted.
// Write after read: the present goes back only when the copy's submission has finished on the GPU (the scheduler's timeline, watched
// by the release thread), and the game draws into the texture only after its acquire saw that.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/thread.h"
#include "core/core.h"   // bak129: g_b129_vsync
#include "core/nvn/nvn_layer.h"
#include "video_core/framebuffer_config.h"
#include "video_core/renderer_vulkan/nvn_display.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::NvnDisplay {
namespace {

struct Release {
    u64 tick;   // the scheduler tick whose submission holds the copy
    u64 ticket; // the present
};

struct State {
    const Device* device{};
    Scheduler* scheduler{};
    vk::Image image;
    vk::ImageView view;
    u32 width{};
    u32 height{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    bool fresh{}; // the image was just made: its first copy starts from UNDEFINED
    u64 copied_ticket{};
    u64 last_use_tick{};
    std::vector<Release> copied_now; // copies recorded in the composite going on (GPU thread)
    std::mutex mutex;
    std::condition_variable_any cv;
    std::deque<Release> releases; // copies waiting for the GPU
    std::jthread thread;
    u64 copies{};
    std::atomic<u64> generation{};
};

State g;

bool BakDiagEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("DM_VK_BAK_DIAG");
        return e && std::atoi(e) != 0;
    }();
    return on;
}

// bak125 (12-07, log only): per 10 s, how many composites got a new present (ticket) and how many showed the last copy again;
// tickets skipped = game presents that never reached a composite. GPU thread only.
struct Comp125 {
    std::chrono::steady_clock::time_point t0{};
    u64 composites{}, fresh{}, reused{}, run{}, max_run{}, skipped{}, last_ticket{};
};
Comp125 c125;

void Note125(bool fresh, u64 ticket) {
    if (!BakDiagEnabled()) return;
    const auto now = std::chrono::steady_clock::now();
    if (c125.t0 == std::chrono::steady_clock::time_point{}) c125.t0 = now;
    ++c125.composites;
    if (fresh) {
        ++c125.fresh;
        if (c125.last_ticket != 0 && ticket > c125.last_ticket + 1) c125.skipped += ticket - c125.last_ticket - 1;
        c125.last_ticket = ticket;
        c125.run = 0;
    } else {
        ++c125.reused;
        c125.max_run = (std::max)(c125.max_run, ++c125.run);
    }
    const double s = std::chrono::duration<double>(now - c125.t0).count();
    if (s < 10.0) return;
    LOG_INFO(Render_Vulkan, "bak125 ({:.1f} s): composites {}, new game frame {}, last frame shown again {} (longest run {}), game frames never composited {}",
             s, c125.composites, c125.fresh, c125.reused, c125.max_run, c125.skipped);
    const u64 keep = c125.last_ticket;
    c125 = Comp125{};
    c125.t0 = now;
    c125.last_ticket = keep;
}

// bak126 (12-07, log only): does each new game frame show a new picture? Each copied present also copies 16x9 patches of 8x8 pixels
// (inside the game's crop) into a small readback buffer; once the GPU is past it the patches are compared with the previous game
// frame's (mean absolute byte difference). Every game frame goes into a 20 s ring: time, ticket, gap since the previous game frame,
// difference. A run of 3+ game frames with the same picture (difference < 0.25) logs itself ("bak126 freeze"). Space or F7 (polled per
// composite with GetAsyncKeyState, any window in front) logs "bak126 MARK" and 1.5 s later dumps the frames from 4 s before the
// key to 1.5 s after it. GPU thread only.
extern "C" __declspec(dllimport) short __stdcall GetAsyncKeyState(int key);
constexpr int P126Cols = 16, P126Rows = 9, P126Patch = 8;
constexpr size_t P126Bytes = size_t(P126Cols) * P126Rows * P126Patch * P126Patch * 4;
constexpr size_t P126Ring = 1200;
constexpr float P126Same = 0.25f;
struct Rec126 {
    double t_ms{};
    u64 ticket{};
    float gap_ms{};
    float diff{-1.0f};   // -1: not read yet, -2: no probe slot free
    std::array<u64, 5> rc{};   // bak127: render_cond totals when this frame was copied (see Rc127)
    std::array<u64, 6> g{};    // bak128: game-side totals when this frame was copied (see G128)
    std::array<u64, 5> t{};    // bak130: the game's timestamp spans when this frame was copied (see T130)
    std::array<u64, 4> v{};    // bak129: nx2:vi2 vsync timer totals when this frame was copied (core.h g_b129_vsync)
};
struct Probe126 {
    vk::Buffer buffer;
    u64 tick{};
    u64 rec{};
    bool busy{};
};
struct State126 {
    bool init{};
    std::chrono::steady_clock::time_point t0{};
    std::array<Rec126, P126Ring> ring{};
    u64 next{};                 // records written
    std::array<Probe126, 24> probes{};
    std::vector<u8> prev;       // the previous game frame's patches
    u64 prev_rec{~0ULL};
    u64 same_run{}, same_from{};
    bool key_down{};
    u32 marks{};
    double mark_t{-1.0};
    u64 changes{}, sames{}, freezes{}, longest{};
    double sum_t{};
};
State126 s126;

// bak127 (12-07, log only): render_cond totals from snapryu_nvn_sw2.dll (gfx_vk_exec.c snapryu_rc127): [0] conditions evaluated from
// memory, [1] evaluated false (ops skipped), [2] unknown (drawn), [3] read while a GPU write to the condition was unfinished, [4] draws
// and clears dropped. Snapshot per game frame at copy time; the replay thread runs on its own, so a frame's delta is approximate
// (the counts between two copies, not exactly that frame's draws).
using Rc127Fn = void (*)(u64*);
Rc127Fn rc127_fn{};
std::array<u64, 5> Rc127() {
    std::array<u64, 5> v{};
    if (rc127_fn) rc127_fn(v.data());
    return v;
}
std::string Rc127Delta(const std::array<u64, 5>& a, const std::array<u64, 5>& b) {
    return fmt::format("conditions {}, false {}, unknown {}, read while GPU write pending {}, draws/clears dropped {}",
                       b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3], b[4] - a[4]);
}
// bak128 (12-07, log only): game-side totals from snapryu_nvn_sw2.dll (hle_nvn.c snapryu_g128): [0] game presents, [1] uniform updates, [2] their
// bytes, [3] presents whose uniform data hashed the same as the present before, [4] presents with no uniform update, [5] realtime step written (us, summed).
// Same uniform data on the frozen frames = the game sent the same frame data (its own state did not move); new data with the same picture = the host.
using G128Fn = void (*)(u64*);
G128Fn g128_fn{};
std::array<u64, 6> G128() {
    std::array<u64, 6> v{};
    if (g128_fn) g128_fn(v.data());
    return v;
}
std::string G128Delta(const std::array<u64, 6>& a, const std::array<u64, 6>& b) {
    const u64 n = b[0] - a[0];
    return fmt::format("game presents {}, uniform updates {} ({} KB), presents with the same uniform data as the one before {}, with no uniform update {}, "
                       "realtime step mean {:.1f} ms", n, b[1] - a[1], (b[2] - a[2]) / 1024, b[3] - a[3], b[4] - a[4],
                       n ? double(b[5] - a[5]) / double(n) / 1000.0 : 0.0);
}
// bak129 (12-07, log only): the vsyncs the game was given (the nx2:vi2 timer it starts frames on) between two copied game frames
std::array<u64, 4> V129() {
    std::array<u64, 4> v{};
    for (size_t i = 0; i < v.size(); ++i) v[i] = Core::g_b129_vsync[i].load(std::memory_order_relaxed);
    return v;
}
std::string V129Delta(const std::array<u64, 4>& a, const std::array<u64, 4>& b) {
    const u64 n = b[0] - a[0];
    return fmt::format("vsyncs fired {}, fired while the game had not taken the one before {}, fired over 4 ms late {}, mean lateness {:.2f} ms",
                       n, b[1] - a[1], b[2] - a[2], n ? double(b[3] - a[3]) / double(n) / 1000.0 : 0.0);
}
// bak130 (12-07, log only): from snapryu_nvn_sw2.dll (gfx_vk_core.c snapryu_t130): [0] frames with a timestamp span, [1] spans (us), [2] spans over
// 33.4 ms, [3] timestamp reports, [4] the game's own GPU time (us). The span is the GPU frame time the game can read; it includes other work on the
// queue (LSFG). It completes on the GPU a few frames after the copy, so a freeze's numbers are the frames completed in its window (approximate)
using T130Fn = void (*)(u64*);
T130Fn t130_fn{};
std::array<u64, 5> T130() {
    std::array<u64, 5> v{};
    if (t130_fn) t130_fn(v.data());
    return v;
}
std::string T130Delta(const std::array<u64, 5>& a, const std::array<u64, 5>& b) {
    const u64 n = b[0] - a[0];
    return fmt::format("frames {}, game-read GPU span mean {:.1f} ms, spans over 33.4 ms {}, timestamp reports {}, the game's own GPU time {:.1f} ms a frame",
                       n, n ? double(b[1] - a[1]) / double(n) / 1000.0 : 0.0, b[2] - a[2], b[3] - a[3], n ? double(b[4] - a[4]) / double(n) / 1000.0 : 0.0);
}
struct Sum130 {
    std::array<u64, 5> freeze{}, other{};
} m130;
struct Sum129 {
    std::array<u64, 4> freeze{}, other{};
    u64 freeze_frames{}, other_frames{};
} m129;
struct Sum128 {
    std::array<u64, 6> freeze{}, other{};
} m128;
struct Sum127 {
    std::array<u64, 5> freeze{}, other{};
    u64 freeze_frames{}, other_frames{};
} m127;

double Ms126() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s126.t0).count();
}

void Dump126(double from_ms, double to_ms, u32 mark) {
    std::string line;
    u32 n = 0;
    const u64 first = s126.next > P126Ring ? s126.next - P126Ring : 0;
    for (u64 i = first; i < s126.next; ++i) {
        const Rec126& r = s126.ring[i % P126Ring];
        if (r.t_ms < from_ms || r.t_ms > to_ms) continue;
        const Rec126& p = s126.ring[(i + P126Ring - 1) % P126Ring];
        line += fmt::format(" {:+.0f}:{:.0f}:{:.2f}:d{}p{}", r.t_ms - s126.mark_t, r.gap_ms, r.diff, i ? r.rc[4] - p.rc[4] : 0,
                            i ? r.rc[3] - p.rc[3] : 0);   // bak127: dropped, pending-read deltas
        if (++n % 12 == 0) {
            LOG_INFO(Render_Vulkan, "bak126 MARK #{} frames (ms from key:gap ms:difference:d dropped draws/clears p pending reads){}", mark, line);
            line.clear();
        }
    }
    if (!line.empty()) LOG_INFO(Render_Vulkan, "bak126 MARK #{} frames (ms from key:gap ms:difference:d dropped draws/clears p pending reads){}", mark, line);
    LOG_INFO(Render_Vulkan, "bak126 MARK #{} end: {} game frames between -4000 and +1500 ms (difference < {} = same picture)", mark, n, P126Same);
}

void Note126Diff(u64 rec, float diff) {
    Rec126& r = s126.ring[rec % P126Ring];
    r.diff = diff;
    if (rec) {   // bak127: render_cond counts between this copy and the previous one, split by same/new picture
        const Rec126& p = s126.ring[(rec + P126Ring - 1) % P126Ring];
        auto& acc = diff < P126Same ? m127.freeze : m127.other;
        for (int k = 0; k < 5; ++k) acc[k] += r.rc[k] - p.rc[k];
        auto& acc130 = diff < P126Same ? m130.freeze : m130.other;   // bak130
        for (int k = 0; k < 5; ++k) acc130[k] += r.t[k] - p.t[k];
        auto& acc129 = diff < P126Same ? m129.freeze : m129.other;   // bak129
        for (int k = 0; k < 4; ++k) acc129[k] += r.v[k] - p.v[k];
        ++(diff < P126Same ? m129.freeze_frames : m129.other_frames);
        auto& acc128 = diff < P126Same ? m128.freeze : m128.other;   // bak128
        for (int k = 0; k < 6; ++k) acc128[k] += r.g[k] - p.g[k];
        ++(diff < P126Same ? m127.freeze_frames : m127.other_frames);
    }
    if (diff < P126Same) {
        if (s126.same_run++ == 0) s126.same_from = rec;
        ++s126.sames;
    } else {
        if (s126.same_run >= 2) {
            const Rec126& a = s126.ring[(s126.same_from - 1) % P126Ring];
            std::string gaps;
            for (u64 i = s126.same_from; i <= rec && i < s126.same_from + 12; ++i) gaps += fmt::format(" {:.0f}", s126.ring[i % P126Ring].gap_ms);
            const double held = r.t_ms - a.t_ms;
            LOG_INFO(Render_Vulkan, "bak126 freeze: {} game frames in a row showed the same picture, {:.0f} ms held (at {:.0f} ms), gaps ms:{}",
                     s126.same_run, held, a.t_ms, gaps);
            if (rc127_fn) {
                LOG_INFO(Render_Vulkan, "bak127 freeze render_cond ({} frames): {}", s126.same_run,
                         Rc127Delta(a.rc, s126.ring[(rec + P126Ring - 1) % P126Ring].rc));
            }
            if (t130_fn) {
                LOG_INFO(Render_Vulkan, "bak130 freeze GPU time ({} frames): {}", s126.same_run, T130Delta(a.t, s126.ring[(rec + P126Ring - 1) % P126Ring].t));
            }
            LOG_INFO(Render_Vulkan, "bak129 freeze vsync ({} frames, {:.0f} ms): {}", s126.same_run, held,
                     V129Delta(a.v, s126.ring[(rec + P126Ring - 1) % P126Ring].v));
            if (g128_fn) {
                LOG_INFO(Render_Vulkan, "bak128 freeze game side ({} frames): {}", s126.same_run, G128Delta(a.g, s126.ring[(rec + P126Ring - 1) % P126Ring].g));
            }
            ++s126.freezes;
            s126.longest = (std::max)(s126.longest, u64(held));
        }
        s126.same_run = 0;
        ++s126.changes;
    }
}

void Poll126(Scheduler& scheduler, bool only_ready) {
    std::array<Probe126*, 24> ready{};
    size_t n = 0;
    for (Probe126& p : s126.probes) {
        if (p.busy && (!only_ready || scheduler.IsFree(p.tick))) ready[n++] = &p;
    }
    std::sort(ready.begin(), ready.begin() + n, [](const Probe126* a, const Probe126* b) { return a->rec < b->rec; });
    for (size_t i = 0; i < n; ++i) {
        Probe126& p = *ready[i];
        p.buffer.Invalidate();
        const auto data = p.buffer.Mapped();
        float diff = 1000.0f;
        if (!s126.prev.empty() && s126.prev_rec + 1 == p.rec) {
            u64 sum = 0;
            for (size_t k = 0; k < P126Bytes; ++k) {
                if (k % 4 == 3) continue;  // alpha
                sum += u64(data[k] > s126.prev[k] ? data[k] - s126.prev[k] : s126.prev[k] - data[k]);
            }
            diff = float(double(sum) / double(P126Bytes / 4 * 3));
        }
        s126.prev.assign(data.begin(), data.begin() + P126Bytes);
        s126.prev_rec = p.rec;
        if (diff < 999.0f) Note126Diff(p.rec, diff);
        else s126.ring[p.rec % P126Ring].diff = diff;
        p.busy = false;
    }
}

void Frame126Begin(Scheduler& scheduler) {
    if (!BakDiagEnabled()) return;
    if (!s126.init) {
        s126.init = true;
        s126.t0 = std::chrono::steady_clock::now();
        s126.sum_t = 0.0;
        LOG_INFO(Render_Vulkan, "bak126: picture-change probe on (16x9 patches per game frame); Space or F7 marks a moment and dumps -4 s..+1.5 s of game frames");
        if (HMODULE dll = GetModuleHandleA("snapryu_nvn_sw2.dll")) {
            rc127_fn = reinterpret_cast<Rc127Fn>(reinterpret_cast<void*>(GetProcAddress(dll, "snapryu_rc127")));
        }
        if (HMODULE dll = GetModuleHandleA("snapryu_nvn_sw2.dll")) {
            t130_fn = reinterpret_cast<T130Fn>(reinterpret_cast<void*>(GetProcAddress(dll, "snapryu_t130")));
        }
        LOG_INFO(Render_Vulkan, "bak130: the game's GPU timestamp span on freeze lines {}", t130_fn ? "on (snapryu_nvn_sw2.dll snapryu_t130)" : "off (snapryu_t130 not found)");
        LOG_INFO(Render_Vulkan, "bak129: nx2:vi2 vsync counts on freeze lines (fires, fires onto an untaken event, fires over 4 ms late, lateness)");
        LOG_INFO(Render_Vulkan, "bak127: render_cond counts on freeze lines {}", rc127_fn ? "on (snapryu_nvn_sw2.dll snapryu_rc127)" : "off (snapryu_rc127 not found)");
        if (HMODULE dll = GetModuleHandleA("snapryu_nvn_sw2.dll")) {
            g128_fn = reinterpret_cast<G128Fn>(reinterpret_cast<void*>(GetProcAddress(dll, "snapryu_g128")));
        }
        LOG_INFO(Render_Vulkan, "bak128: game-side uniform data and realtime step on freeze lines {}", g128_fn ? "on (snapryu_nvn_sw2.dll snapryu_g128)" : "off (snapryu_g128 not found)");
    }
    Poll126(scheduler, true);
    const double now = Ms126();
    // bak126b: Space (not bound: the controller is SDL) or F7
    const bool down = ((GetAsyncKeyState(0x20) | GetAsyncKeyState(0x76)) & 0x8000) != 0;  // VK_SPACE, VK_F7
    if (down && !s126.key_down && s126.mark_t < 0.0) {
        s126.mark_t = now;
        ++s126.marks;
        LOG_INFO(Render_Vulkan, "bak126 MARK #{} (Space/F7) at {:.0f} ms; frames from -4000 to +1500 ms follow in 1.5 s", s126.marks, now);
    }
    s126.key_down = down;
    if (s126.mark_t >= 0.0 && now - s126.mark_t >= 1600.0) {
        Dump126(s126.mark_t - 4000.0, s126.mark_t + 1500.0, s126.marks);
        s126.mark_t = -1.0;
    }
    if (now - s126.sum_t >= 10000.0) {
        LOG_INFO(Render_Vulkan, "bak126 ({:.1f} s): game frames with a new picture {}, with the same picture {}, freezes (3+ same) {}, longest {} ms",
                 (now - s126.sum_t) / 1000.0, s126.changes, s126.sames, s126.freezes, s126.longest);
        if (rc127_fn) {
            auto per = [](const std::array<u64, 5>& v, u64 n) {
                return n ? fmt::format("{:.1f} conditions, {:.1f} false, {:.1f} unknown, {:.2f} pending reads, {:.1f} dropped",
                                       double(v[0]) / n, double(v[1]) / n, double(v[2]) / n, double(v[3]) / n, double(v[4]) / n)
                         : std::string("-");
            };
            LOG_INFO(Render_Vulkan, "bak127 ({:.1f} s) per game frame: same picture ({}): {}; new picture ({}): {}", (now - s126.sum_t) / 1000.0,
                     m127.freeze_frames, per(m127.freeze, m127.freeze_frames), m127.other_frames, per(m127.other, m127.other_frames));
            m127 = Sum127{};
        }
        if (t130_fn) {
            auto per = [](const std::array<u64, 5>& v) {
                return v[0] ? fmt::format("{} frames, game-read GPU span {:.1f} ms, over 33.4 ms {:.0f}%, own GPU time {:.1f} ms", v[0], double(v[1]) / double(v[0]) / 1000.0,
                                          100.0 * double(v[2]) / double(v[0]), double(v[4]) / double(v[0]) / 1000.0)
                            : std::string("-");
            };
            LOG_INFO(Render_Vulkan, "bak130 ({:.1f} s) GPU time: same picture: {}; new picture: {}", (now - s126.sum_t) / 1000.0, per(m130.freeze), per(m130.other));
            m130 = Sum130{};
        }
        {
            auto per = [](const std::array<u64, 4>& v, u64 n) {
                return n ? fmt::format("{:.2f} vsyncs a game frame, {:.2f} onto an untaken event, {:.2f} over 4 ms late, lateness {:.2f} ms", double(v[0]) / double(n),
                                       double(v[1]) / double(n), double(v[2]) / double(n), v[0] ? double(v[3]) / double(v[0]) / 1000.0 : 0.0)
                         : std::string("-");
            };
            LOG_INFO(Render_Vulkan, "bak129 ({:.1f} s) vsync: same picture ({}): {}; new picture ({}): {}", (now - s126.sum_t) / 1000.0, m129.freeze_frames,
                     per(m129.freeze, m129.freeze_frames), m129.other_frames, per(m129.other, m129.other_frames));
            m129 = Sum129{};
        }
        if (g128_fn) {
            auto per = [](const std::array<u64, 6>& v) {
                return v[0] ? fmt::format("{} game presents, same uniform data {:.0f}%, no uniform update {:.0f}%, {:.0f} uniform updates and {:.1f} KB a present, step {:.1f} ms",
                                          v[0], 100.0 * double(v[3]) / double(v[0]), 100.0 * double(v[4]) / double(v[0]), double(v[1]) / double(v[0]),
                                          double(v[2]) / 1024.0 / double(v[0]), double(v[5]) / double(v[0]) / 1000.0)
                            : std::string("-");
            };
            LOG_INFO(Render_Vulkan, "bak128 ({:.1f} s) game side: same picture: {}; new picture: {}", (now - s126.sum_t) / 1000.0, per(m128.freeze), per(m128.other));
            m128 = Sum128{};
        }
        s126.changes = s126.sames = s126.freezes = s126.longest = 0;
        s126.sum_t = now;
    }
}

void Frame126Copied(Scheduler& scheduler, MemoryAllocator& allocator, VkImage image, u32 width, u32 height,
                    const Tegra::FramebufferConfig& config) {
    if (!BakDiagEnabled()) return;
    const double now = Ms126();
    const u64 rec = s126.next++;
    Rec126& r = s126.ring[rec % P126Ring];
    const Rec126& before = s126.ring[(rec + P126Ring - 1) % P126Ring];
    r = Rec126{now, config.nvn_ticket, rec ? float(now - before.t_ms) : 0.0f, -1.0f, Rc127(), G128(), T130(), V129()};
    Probe126* slot = nullptr;
    for (Probe126& p : s126.probes) {
        if (!p.busy) { slot = &p; break; }
    }
    if (!slot) { r.diff = -2.0f; return; }
    if (!slot->buffer) {
        slot->buffer = allocator.CreateBuffer(VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = nullptr, .flags = 0, .size = P126Bytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0, .pQueueFamilyIndices = nullptr}, MemoryUsage::Download);
    }
    const auto& c = config.crop_rect;
    s32 x0 = 0, y0 = 0, w = s32(width), h = s32(height);
    if (c.right > c.left && c.bottom > c.top) {
        x0 = (std::max)(0, c.left); y0 = (std::max)(0, c.top);
        w = (std::min)(s32(width) - x0, c.right - c.left); h = (std::min)(s32(height) - y0, c.bottom - c.top);
    }
    if (w < P126Cols * P126Patch || h < P126Rows * P126Patch) { r.diff = -2.0f; return; }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([image, buf = *slot->buffer, x0, y0, w, h](vk::CommandBuffer cmdbuf) {
        std::array<VkBufferImageCopy, P126Cols * P126Rows> regions{};
        for (int j = 0; j < P126Rows; ++j) {
            for (int i = 0; i < P126Cols; ++i) {
                const int k = j * P126Cols + i;
                regions[k] = VkBufferImageCopy{
                    .bufferOffset = VkDeviceSize(k) * P126Patch * P126Patch * 4, .bufferRowLength = 0, .bufferImageHeight = 0,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .imageOffset = {x0 + (2 * i + 1) * w / (2 * P126Cols) - P126Patch / 2, y0 + (2 * j + 1) * h / (2 * P126Rows) - P126Patch / 2, 0},
                    .imageExtent = {u32(P126Patch), u32(P126Patch), 1}};
            }
        }
        cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_GENERAL, buf, regions);
        const VkBufferMemoryBarrier host{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buf, .offset = 0, .size = VK_WHOLE_SIZE};
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, host);
    });
    slot->tick = scheduler.CurrentTick();
    slot->rec = rec;
    slot->busy = true;
}

// The window texture's bytes go to the screen as they are, whatever its sRGB-ness (NVN_VULKAN_DETAIL C18, as the Maxwell path's
// display): an sRGB texture is copied into the UNORM format of the same layout and sampled as that
VkFormat UnormOf(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_SRGB:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default:
        return format;
    }
}

void ReleaseLoop(std::stop_token stop) {
    Common::SetCurrentThreadName("NvnRelease");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
    while (!stop.stop_requested()) {
        Release next{};
        {
            std::unique_lock lock{g.mutex};
            if (!g.cv.wait(lock, stop, [] { return !g.releases.empty(); })) {
                return;
            }
            next = g.releases.front();
        }
        MasterSemaphore& semaphore = g.scheduler->GetMasterSemaphore();
        if (!semaphore.IsFree(next.tick) && !stop.stop_requested()) {
            semaphore.Wait(next.tick);
        }
        if (stop.stop_requested()) {
            return;
        }
        {
            std::scoped_lock lock{g.mutex};
            g.releases.pop_front();
        }
        Core::NvnLayer::OutputDone(next.ticket);
    }
}

void MakeImage(const Device& device, MemoryAllocator& allocator, u32 width, u32 height, VkFormat format) {
    auto image = allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    auto view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                       VK_COMPONENT_SWIZZLE_IDENTITY},
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    });
    // Publish together; destroy the old view before its image on success.
    g.view = std::move(view);
    g.image = std::move(image);
    g.width = width;
    g.height = height;
    g.format = format;
    g.fresh = true;
    g.generation.fetch_add(1, std::memory_order_relaxed);
    LOG_INFO(Render_Vulkan, "NVN output: copy image {}x{}, VkFormat {}", width, height, static_cast<u32>(format));
}

} // namespace

std::optional<FramebufferTextureInfo> Frame(const Device& device, MemoryAllocator& allocator, Scheduler& scheduler,
                                            const Tegra::FramebufferConfig& config) {
    g.device = &device;
    g.scheduler = &scheduler;
    if (!g.thread.joinable()) {
        g.thread = std::jthread([](std::stop_token stop) { ReleaseLoop(stop); });
    }
    if (config.width == 0 || config.height == 0) {
        return std::nullopt;
    }
    Note125(config.nvn_ticket != g.copied_ticket || !g.image, config.nvn_ticket);   // bak125 (log only)
    Frame126Begin(scheduler);   // bak126 (log only)
    if (config.nvn_ticket != g.copied_ticket || !g.image) {
        const VkFormat format = UnormOf(static_cast<VkFormat>(config.nvn_format));
        if (!g.image || g.width != config.width || g.height != config.height || g.format != format) {
            if (g.image) {
                scheduler.Wait(g.last_use_tick); // composites still reading the old copy
            }
            MakeImage(device, allocator, config.width, config.height, format);
        }
        scheduler.RequestOutsideRenderPassOperationContext();
        const VkImage src = reinterpret_cast<VkImage>(static_cast<uintptr_t>(config.nvn_image));
        scheduler.Record([src, dst = *g.image, width = g.width, height = g.height,
                          fresh = g.fresh](vk::CommandBuffer cmdbuf) {
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            const std::array<VkImageMemoryBarrier, 2> before{{
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = src,
                    .subresourceRange = range,
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = fresh ? VkAccessFlags{0} : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT},
                    .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .oldLayout = fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = dst,
                    .subresourceRange = range,
                },
            }};
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before);
            const VkImageCopy region{
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .srcOffset = {0, 0, 0},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstOffset = {0, 0, 0},
                .extent = {width, height, 1},
            };
            cmdbuf.CopyImage(src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, region);
            const VkImageMemoryBarrier after{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst,
                .subresourceRange = range,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, after);
        });
        Frame126Copied(scheduler, allocator, *g.image, g.width, g.height, config);   // bak126 (log only), after the copy in the same command buffer
        g.fresh = false;
        g.copied_ticket = config.nvn_ticket;
        g.copied_now.push_back({scheduler.CurrentTick(), config.nvn_ticket});
        ++g.copies;
    }
    g.last_use_tick = scheduler.CurrentTick();
    return FramebufferTextureInfo{
        .image = *g.image,
        .image_view = *g.view,
        .width = g.width,
        .height = g.height,
        .scaled_width = g.width,
        .scaled_height = g.height,
    };
}

void Finish(std::span<const Tegra::FramebufferConfig> framebuffers) {
    std::vector<u64> now;
    {
        std::scoped_lock lock{g.mutex};
        for (const Release& r : g.copied_now) {
            g.releases.push_back(r);
        }
        for (const Tegra::FramebufferConfig& fb : framebuffers) {
            if (fb.nvn_image == 0) {
                continue;
            }
            bool copied = fb.nvn_ticket == g.copied_ticket && g.image;
            for (const Release& r : g.copied_now) {
                copied = copied || r.ticket == fb.nvn_ticket;
            }
            if (!copied) {
                now.push_back(fb.nvn_ticket); // never read: back at once
            }
        }
        g.copied_now.clear();
    }
    g.cv.notify_one();
    for (const u64 ticket : now) {
        Core::NvnLayer::OutputDone(ticket);
    }
}

u64 Generation() {
    return g.generation.load(std::memory_order_relaxed);
}

void Shutdown() {
    if (g.thread.joinable()) {
        g.thread.request_stop();
        g.thread.join();
    }
    std::deque<Release> left;
    {
        std::scoped_lock lock{g.mutex};
        left.swap(g.releases);
    }
    // The renderer drains pending copies before this on a composite failure.
    // Do not allocate a second queue or return tickets before GPU completion.
    if (g.device != nullptr) {
        void(g.device->GetLogical().WaitIdle());
    }
    for (const Release& r : left) {
        Core::NvnLayer::OutputDone(r.ticket);
    }
    for (Probe126& p : s126.probes) {   // bak126: the readback buffers go before the device
        p.buffer = {};
        p.busy = false;
    }
    for (const Release& r : g.copied_now) {
        Core::NvnLayer::OutputDone(r.ticket);
    }
    g.copied_now.clear();
    g.view = {};
    g.image = {};
    g.copied_ticket = 0;
    g.scheduler = nullptr;
    g.device = nullptr;
    if (g.copies != 0) {
        LOG_INFO(Render_Vulkan, "NVN output: {} presents copied to the screen", g.copies);
    }
}

} // namespace Vulkan::NvnDisplay
