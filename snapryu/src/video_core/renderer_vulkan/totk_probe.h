// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak114 (T1a, measurement only; SNAPRYU_TOTK_PROBE=1, off by default): TotK's frame structure as the guest draws it,
// for FSR4 with camera motion vectors and jitter (the method of TotK Recomp's runtime/vk_dlaa.c, MIT, read for
// behaviour: G-buffer passes with a D32F scene depth, then the R11G11B10F light target with that depth, then bloom
// starting at a pass a quarter of the scene's width or less; the scene camera in a 0x940-byte vertex uniform block
// whose vec4 rows 3-6 are the view-projection). Nothing is changed: every draw notes its render targets (guest
// formats and sizes from the Maxwell registers), its depth, viewport 0 and the vertex stage's constant buffers; once
// a second the last frame is written to the log as passes (a change of colour/depth targets starts one), with the
// pass the scene would be armed on and the pass that would end it, and the 0x940 blocks seen (slot, rows 3-6).
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"

namespace Vulkan::TotkProbe {

inline bool Enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SNAPRYU_TOTK_PROBE");
        const bool v = e && e[0] == '1';
        if (v) {
            LOG_INFO(Render_Vulkan, "bak114 TOTK_PROBE on: frame passes and the scene camera block logged once a second");
        }
        return v;
    }();
    return on;
}

struct Pass {
    u32 ncol{};
    u32 fmt[8]{};
    u32 w{}, h{};
    u64 col0{};
    u32 zfmt{}, zw{}, zh{};
    u64 zaddr{};
    u32 draws{};
    u32 vp_w{}, vp_h{};
    bool vp_flip{};
    u32 cam_draws{};       // draws of this pass with a 0x940 vertex block
    u32 cam_slot{99};
};

struct State {
    std::vector<Pass> cur, last;
    u64 frame{};
    std::array<u64, 18> vs_size_0x940{};   // per vertex cbuf slot: draws binding a 0x940-byte block
    std::array<u32, 18> vs_last_size{};
    float cam_rows[16]{};                  // rows 3-6 (16 floats) of the last 0x940 block read
    u64 cam_addr{};
    u32 cam_slot{99};
    bool cam_ok{};
    std::chrono::steady_clock::time_point t_log{std::chrono::steady_clock::now()};
};

inline State& S() {
    static State s;
    return s;
}

inline void Draw(const Tegra::Engines::Maxwell3D& m3d, const Tegra::MemoryManager& mem) {
    if (!Enabled()) {
        return;
    }
    auto& s = S();
    const auto& regs = m3d.regs;
    Pass p{};
    p.ncol = regs.rt_control.count;
    for (u32 i = 0; i < p.ncol && i < 8; ++i) {
        const auto& rt = regs.rt[regs.rt_control.Map(i)];
        p.fmt[i] = static_cast<u32>(rt.format);
        if (i == 0) {
            p.w = rt.width;
            p.h = rt.height;
            p.col0 = rt.Address();
        }
    }
    if (regs.zeta_enable) {
        p.zfmt = static_cast<u32>(regs.zeta.format);
        p.zw = regs.zeta_size.width;
        p.zh = regs.zeta_size.height;
        p.zaddr = regs.zeta.Address();
    }
    const auto& vt = regs.viewport_transform[0];
    p.vp_w = static_cast<u32>(std::abs(vt.scale_x) * 2.0f + 0.5f);
    p.vp_h = static_cast<u32>(std::abs(vt.scale_y) * 2.0f + 0.5f);
    p.vp_flip = vt.scale_y < 0.0f;
    // the vertex stage's constant buffers (stage 0: vertex B)
    const auto& cbs = m3d.state.shader_stages[0].const_buffers;
    for (u32 slot = 0; slot < cbs.size(); ++slot) {
        if (!cbs[slot].enabled) {
            continue;
        }
        s.vs_last_size[slot] = cbs[slot].size;
        if (cbs[slot].size == 0x940) {
            ++s.vs_size_0x940[slot];
            ++p.cam_draws;
            p.cam_slot = slot;
            if (p.zfmt == static_cast<u32>(Tegra::DepthFormat::Z32_FLOAT) && p.zw >= 640) {
                float rows[16];
                mem.ReadBlockUnsafe(cbs[slot].address + 3 * 16, rows, sizeof rows);
                std::memcpy(s.cam_rows, rows, sizeof rows);
                s.cam_addr = cbs[slot].address;
                s.cam_slot = slot;
                s.cam_ok = true;
            }
        }
    }
    // a change of colour target 0, count or depth starts a pass
    if (s.cur.empty() || s.cur.back().col0 != p.col0 || s.cur.back().ncol != p.ncol ||
        s.cur.back().zaddr != p.zaddr || s.cur.back().w != p.w) {
        if (s.cur.size() < 400) {
            p.draws = 1;
            s.cur.push_back(p);
        }
    } else {
        auto& b = s.cur.back();
        ++b.draws;
        b.cam_draws += p.cam_draws;
        if (p.cam_slot != 99) {
            b.cam_slot = p.cam_slot;
        }
    }
}

inline std::string FmtName(u32 f) {
    switch (f) {
    case 0xE0: return "R11G11B10F";
    case 0xCA: return "RGBA16F";
    case 0xD5: return "RGBA8";
    case 0xC0: return "RGBA32F";
    case 0xDE: return "RG16F";
    case 0xE5: return "R32F";
    case 0xF2: return "R16F";
    default: return fmt::format("0x{:X}", f);
    }
}

inline void Frame() {
    if (!Enabled()) {
        return;
    }
    auto& s = S();
    ++s.frame;
    s.last.swap(s.cur);
    s.cur.clear();
    const auto now = std::chrono::steady_clock::now();
    if (now - s.t_log < std::chrono::seconds(1) && s.frame > 3) {
        return;
    }
    s.t_log = now;
    // TotK Recomp's rule: after a pass with 4+ colour targets and a Z32F depth (the G-buffer), the first pass at
    // that size with exactly one R11G11B10F/RGBA16F target and that depth arms the scene; the next pass at most a
    // quarter as wide ends it
    int gbuf = -1, arm = -1, end = -1;
    const u32 z32 = static_cast<u32>(Tegra::DepthFormat::Z32_FLOAT);
    for (int i = 0; i < static_cast<int>(s.last.size()); ++i) {
        const Pass& p = s.last[i];
        if (gbuf < 0 && p.ncol >= 4 && p.zfmt == z32 && p.w >= 640) {
            gbuf = i;
        } else if (gbuf >= 0 && arm < 0 && p.ncol == 1 && (p.fmt[0] == 0xE0 || p.fmt[0] == 0xCA) &&
                   p.zfmt == z32 && p.w == s.last[gbuf].w) {
            arm = i;
        } else if (arm >= 0 && end < 0 && p.w > 0 && p.w * 4 <= s.last[arm].w) {
            end = i;
        }
    }
    std::string slots;
    for (u32 i = 0; i < s.vs_size_0x940.size(); ++i) {
        if (s.vs_size_0x940[i]) {
            slots += fmt::format(" c{}:{}", i, s.vs_size_0x940[i]);
        }
    }
    LOG_INFO(Render_Vulkan,
             "TOTK_PROBE f={} passes={} gbuffer=#{} scene(arm)=#{} end=#{} | 0x940 vertex blocks by slot:{} | "
             "camera c{} @{:x} rows3-6 [{:.4f} {:.4f} {:.4f} {:.4f}] [{:.4f} {:.4f} {:.4f} {:.4f}] [{:.4f} {:.4f} {:.4f} {:.4f}] [{:.4f} {:.4f} {:.4f} {:.4f}]",
             s.frame, s.last.size(), gbuf, arm, end, slots.empty() ? " none" : slots, s.cam_slot, s.cam_addr,
             s.cam_rows[0], s.cam_rows[1], s.cam_rows[2], s.cam_rows[3], s.cam_rows[4], s.cam_rows[5], s.cam_rows[6],
             s.cam_rows[7], s.cam_rows[8], s.cam_rows[9], s.cam_rows[10], s.cam_rows[11], s.cam_rows[12],
             s.cam_rows[13], s.cam_rows[14], s.cam_rows[15]);
    // the passes themselves (first 10 log lines in full, then only around the scene)
    static int full_logs = 0;
    const bool full = full_logs < 10;
    ++full_logs;
    std::string line;
    int shown = 0;
    for (int i = 0; i < static_cast<int>(s.last.size()); ++i) {
        if (!full && (arm < 0 || i < std::max(0, gbuf - 1) || i > end + 3)) {
            continue;
        }
        const Pass& p = s.last[i];
        std::string f;
        for (u32 k = 0; k < p.ncol && k < 8; ++k) {
            f += (k ? "," : "") + FmtName(p.fmt[k]);
        }
        line += fmt::format(" #{}:{}x{} [{}] z={}{}x{} vp={}x{}{} d={}{}{}", i, p.w, p.h, f,
                            p.zfmt ? fmt::format("0x{:X}:", p.zfmt) : std::string("-"), p.zw, p.zh, p.vp_w, p.vp_h,
                            p.vp_flip ? "(flip)" : "", p.draws,
                            p.cam_draws ? fmt::format(" cam{}x{}", p.cam_slot, p.cam_draws) : std::string(),
                            i == gbuf ? " <GBUF" : i == arm ? " <ARM" : i == end ? " <END" : "");
        if (++shown % 8 == 0) {
            LOG_INFO(Render_Vulkan, "TOTK_PROBE passes{}", line);
            line.clear();
        }
    }
    if (!line.empty()) {
        LOG_INFO(Render_Vulkan, "TOTK_PROBE passes{}", line);
    }
    s.vs_size_0x940 = {};
}

} // namespace Vulkan::TotkProbe
