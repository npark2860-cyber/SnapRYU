// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak119: TotK's in-frame FSR4 with the 1440 tier (a 1280x720 scene, 2560x1440 model output) under a 1920x1080 scaling
// target: the model output brought to the target's size in a fragment render pass (Fsr4Npu::RecordExternalImages).
// A single bilinear tap at 0.75x skips source texels and aliases; here a separable Lanczos-2 kernel stretched by the
// downscale ratio (a proper low-pass for minification, support 2 destination pixels each side, up to 6x6 source taps).
// The taps are filtered in linear light (filtering in the HDR-mapped space darkened fine high-contrast detail: harness
// test G, 15 % on stripes), and the result is clamped to the range of the taps within one destination pixel of the
// centre, so the kernel's negative lobes cannot ring into dark halos or overshoot around bright highlights.

#version 450

layout(set = 0, binding = 0) uniform sampler2D u_src;   // the model output (scene light, RGBA16F), texelFetch only

layout(push_constant) uniform DownPushConstants {
    vec2 src;   // +0 the source's size in pixels
    vec2 dst;   // +8 this pass's size in pixels
} pc;

layout(location = 0) out vec4 frag_color;

const float PI = 3.14159265358979;

float lanczos2(float x) {
    x = abs(x);
    if (x < 1e-5) return 1.0;
    if (x >= 2.0) return 0.0;
    float px = PI * x;
    return 2.0 * sin(px) * sin(px * 0.5) / (px * px);
}

vec3 fetch(ivec2 p) {
    return clamp(texelFetch(u_src, p, 0).rgb, vec3(0.0), vec3(65000.0));
}

void main() {
    vec2 scale = pc.src / pc.dst;                 // source pixels per destination pixel (>= 1)
    vec2 c = gl_FragCoord.xy * scale - 0.5;       // the destination pixel's centre in source pixel-index space
    vec2 r = 2.0 * scale;                         // the kernel's support in source pixels
    ivec2 lo = ivec2(floor(c - r)) + 1;
    ivec2 hi = ivec2(floor(c + r));
    ivec2 smax = ivec2(pc.src) - 1;
    vec3 acc = vec3(0.0), lo_c = vec3(65000.0), hi_c = vec3(0.0);
    float wsum = 0.0;
    for (int y = lo.y; y <= hi.y; ++y) {
        float wy = lanczos2((float(y) - c.y) / scale.y);
        if (wy == 0.0) continue;
        int yy = clamp(y, 0, smax.y);
        for (int x = lo.x; x <= hi.x; ++x) {
            float w = wy * lanczos2((float(x) - c.x) / scale.x);
            if (w == 0.0) continue;
            vec3 v = fetch(ivec2(clamp(x, 0, smax.x), yy));
            acc += v * w;
            wsum += w;
            if (abs(float(x) - c.x) <= scale.x && abs(float(y) - c.y) <= scale.y) { lo_c = min(lo_c, v); hi_c = max(hi_c, v); }
        }
    }
    vec3 res = acc / max(wsum, 1e-6);
    frag_color = vec4(clamp(res, lo_c, hi_c), 1.0);   // (scale >= 1: at least the nearest taps lie within one destination pixel)
}
