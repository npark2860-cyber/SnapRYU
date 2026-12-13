// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: pre.comp's per-pixel feature math, reading the mu-law LR image, the previous history and recurrent
// images with texelFetch. Bindings: 0 mulr, 1 history, 2 recurrent, 4 motion (bak116).
// bak116: with pc.has_mv (the TotK in-frame pass) the history is reprojected as pre.comp does with engine motion
// vectors: velocity from the motion image at the output pixel's LR quad, Catmull-Rom 4x4 history at the
// reprojected position, no variance clamp, no luma term in the distance; the current frame's LR position moves
// by the jitter (pre.comp upscaled_current). Without it the math is bak112's.

layout(set = 0, binding = 0) uniform sampler2D u_mulr;
layout(set = 0, binding = 1) uniform sampler2D u_hist;
layout(set = 0, binding = 2) uniform sampler2D u_rec;
layout(set = 0, binding = 4) uniform sampler2D u_mv;

vec3 loadMulr(ivec2 p) {
    p = clamp(p, ivec2(0), ivec2(int(pc.lr_w) - 1, int(pc.lr_h) - 1));
    return texelFetch(u_mulr, p, 0).rgb;
}

vec4 upscaled_current(uvec2 tid) {
    vec2 pos_f = vec2(-0.25) + vec2(tid) * 0.5 + pc.jitter;
    ivec2 pos_i = ivec2(floor(pos_f));
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    float wmax = 0.0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            ivec2 pi = pos_i + ivec2(dx, dy);
            vec2 d = (vec2(pi) - pos_f) * 2.0;
            float w = exp2((dot(d, d) * (-0.5 / (0.47 * 0.47))) * 1.4426950409);
            vec3 c = loadMulr(pi);
            acc += c * w;
            wsum += w;
            wmax = max(wmax, w);
        }
    }
    return vec4(acc / max(wsum, 1e-12), wmax);
}

vec4 recAt(ivec2 p) {
    return texelFetch(u_rec, p, 0);   // RGBA8_UNORM: the byte / 255, as pre.comp's recAt
}

vec4 recBilinear(float hx, float hy) {
    float rx = clamp(hx, 0.0, float(pc.os_w - 1u));
    float ry = clamp(hy, 0.0, float(pc.os_h - 1u));
    int x0 = int(floor(rx));
    int y0 = int(floor(ry));
    float fx = rx - float(x0);
    float fy = ry - float(y0);
    int x1 = min(x0 + 1, int(pc.os_w) - 1);
    int y1 = min(y0 + 1, int(pc.os_h) - 1);
    vec4 top = mix(recAt(ivec2(x0, y0)), recAt(ivec2(x1, y0)), fx);
    vec4 bot = mix(recAt(ivec2(x0, y1)), recAt(ivec2(x1, y1)), fx);
    return mix(top, bot, fy);
}

// bak116: this output pixel's velocity (UV offset to the previous frame) from the motion image at its LR quad;
// mv_ok false on NaN/Inf (pre.comp main)
vec2 velOf(uvec2 tid, out bool mv_ok) {
    mv_ok = true;
    if (pc.has_mv == 0u) {
        return vec2(0.0);
    }
    ivec2 lp = clamp(ivec2(tid >> 1u), ivec2(0), ivec2(int(pc.lr_w) - 1, int(pc.lr_h) - 1));
    vec2 vel = texelFetch(u_mv, lp, 0).xy * pc.mv_scale;
    mv_ok = !isnan(vel.x) && !isnan(vel.y) && !isinf(vel.x) && !isinf(vel.y) && abs(vel.x) < 1e6 && abs(vel.y) < 1e6;
    return mv_ok ? vel : vec2(0.0);
}

float catmull(float f, uint k) {
    if (k == 0u) return f * (-0.5 + f * (1.0 - 0.5 * f));
    if (k == 1u) return 1.0 + f * f * (-2.5 + 1.5 * f);
    if (k == 2u) return f * (0.5 + f * (2.0 - 1.5 * f));
    return f * f * (-0.5 + 0.5 * f);
}

// bak116: the history at output position (hx, hy) by Catmull-Rom 4x4 (pre.comp gather_prep, clamped taps)
vec3 historyCatmull(float hx, float hy) {
    float sx = hx + 0.5, sy = hy + 0.5;
    float tx0 = floor(sx - 0.5), ty0 = floor(sy - 0.5);
    float fx = sx - (tx0 + 0.5), fy = sy - (ty0 + 0.5);
    int bx = int(tx0) - 1, by = int(ty0) - 1;
    vec3 acc = vec3(0.0);
    float tw = 0.0;
    for (int r = 0; r < 4; ++r) {
        int cy = clamp(by + r, 0, int(pc.os_h) - 1);
        float wy = catmull(fy, uint(r));
        for (int c = 0; c < 4; ++c) {
            int cx = clamp(bx + c, 0, int(pc.os_w) - 1);
            float w = wy * catmull(fx, uint(c));
            acc += texelFetch(u_hist, ivec2(cx, cy), 0).rgb * w;
            tw += w;
        }
    }
    // Catmull-Rom overshoots: kept inside the values mulr can write (mu-law of 0..1, 0.1174 * ln(151)), or the HDR
    // unmapping (t / (1 - max(t))) would turn an overshoot past 1 into a firefly
    return clamp(acc / max(tw, 1e-12), vec3(0.0), vec3(0.58903));
}

// The variance box of the LR quad p (pre.comp main, has_mv == 0 and no reset)
void boxOf(ivec2 p, out vec3 box_min, out vec3 box_max) {
    box_min = vec3(0.0);
    box_max = vec3(64.0);
    if (pc.reset <= 0.5 && pc.has_mv == 0u) {
        vec3 m1 = vec3(0.0), m2 = vec3(0.0), cmin = vec3(1e9), cmax = vec3(-1e9);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 s = loadMulr(p + ivec2(dx, dy));
                m1 += s;
                m2 += s * s;
                cmin = min(cmin, s);
                cmax = max(cmax, s);
            }
        }
        m1 *= (1.0 / 9.0);
        vec3 sigma = sqrt(max(m2 * (1.0 / 9.0) - m1 * m1, vec3(0.0)));
        box_min = max(cmin, m1 - 1.25 * sigma);
        box_max = min(cmax, m1 + 1.25 * sigma);
    }
}

// bak116: onscreen false when the reprojected position falls outside the output (pre.comp onsA..D): no history
vec3 historyOf(uvec2 tid, out bool onscreen) {
    onscreen = true;
    if (pc.reset > 0.5) {
        return vec3(0.0);
    }
    if (pc.has_mv == 0u) {
        return max(texelFetch(u_hist, ivec2(tid), 0).rgb, vec3(0.0));
    }
    bool mv_ok;
    vec2 vel = velOf(tid, mv_ok);
    float hx = float(tid.x) + vel.x * float(pc.os_w);
    float hy = float(tid.y) + vel.y * float(pc.os_h);
    onscreen = mv_ok && hx >= 0.0 && hx <= float(pc.os_w - 1u) && hy >= 0.0 && hy <= float(pc.os_h - 1u);
    return onscreen ? historyCatmull(hx, hy) : vec3(0.0);
}
vec3 historyOf(uvec2 tid) {
    bool onscreen;
    return historyOf(tid, onscreen);
}

void feat_px(uvec2 tid, vec3 history, vec3 box_min, vec3 box_max, out vec2 feat[4],
             out vec3 rect_out, out vec2 dist_out) {
    vec4 upsc = upscaled_current(tid);
    vec3 cur = upsc.rgb;
    float center_w = upsc.a;
    bool mv_ok;
    vec2 vel = velOf(tid, mv_ok);
    float hx = float(tid.x) + vel.x * float(pc.os_w);
    float hy = float(tid.y) + vel.y * float(pc.os_h);
    bool onscreen = pc.has_mv == 0u ||
                    (mv_ok && hx >= 0.0 && hx <= float(pc.os_w - 1u) && hy >= 0.0 && hy <= float(pc.os_h - 1u));
    float yin = cur.r * 0.2126 + cur.g * 0.7152 + cur.b * 0.0722;
    float raw_hist_diff = 0.0;
    vec4 rec = vec4(0.0);
    if (pc.reset > 0.5) {
        history = cur;
    } else if (onscreen) {
        rec = recBilinear(hx, hy);
        if (pc.has_mv == 0u) {
            float y_raw = history.r * 0.2126 + history.g * 0.7152 + history.b * 0.0722;
            raw_hist_diff = abs(yin - y_raw);
            history = clamp(history, box_min, box_max);
            rec = mix(rec, vec4(0.5), smoothstep(0.04, 0.16, raw_hist_diff));
        }
    }
    float tsw = 0.1 * center_w;
    vec3 rect = (pc.reset > 0.5) ? cur : (mv_ok ? (tsw * cur + (1.0 - tsw) * history) : vec3(0.0));
    float yh = rect.r * 0.2126 + rect.g * 0.7152 + rect.b * 0.0722;
    float cb_in = (cur.b - yin) / 1.8556;
    float cr_in = (cur.r - yin) / 1.5748;
    float cb_h = (rect.b - yh) / 1.8556;
    float cr_h = (rect.r - yh) / 1.5748;
    float luma_term = pc.has_mv == 0u ? 0.5 * (yin - yh) * (yin - yh) : 0.0;
    float dist = sqrt((cb_in - cb_h) * (cb_in - cb_h) + (cr_in - cr_h) * (cr_in - cr_h) + luma_term + 1e-6);
    float n0 = 2.0 * yin - 1.0;
    float n1 = 2.0 * yh - 1.0;
    vec4 rn = 2.0 * rec - 1.0;
    feat[0] = unpackHalf2x16(packHalf2x16(vec2(n0, n1)));
    feat[1] = unpackHalf2x16(packHalf2x16(vec2(dist, rn.x)));
    feat[2] = unpackHalf2x16(packHalf2x16(vec2(rn.y, rn.z)));
    feat[3] = unpackHalf2x16(packHalf2x16(vec2(rn.w, 0.0)));
    rect_out = rect;
    dist_out = vec2(dist, max(abs(yin - yh), raw_hist_diff));
}
