// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Branchless packed NHWC uint8 RGB8 unpack + ratio-adaptive anti-moire SSAA +
// AMD FidelityFX RCAS + single-IGN triangular dither present shader for QuickSRNet NPU.
// Derived from npu-game-upscaler (MIT) upscaler_present.hlsl and adapted to Vulkan GLSL 450.

#version 450
precision highp float;

layout(location = 0) in vec2 frag_texcoord;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D u_fallback;
layout(std430, set = 0, binding = 1) readonly buffer NpuRgb8 {
    uint data[];
} u_npu;

layout(push_constant) uniform PresentParams {
    vec2 crop_offset;
    vec2 crop_scale;
    uint hr_w;
    uint hr_h;
    uint out_w;
    uint out_h;
    float rcas_sharpness;
    float ssaa_blend;
    uint exact_1to1;
    uint bypass_npu;
    uint frame_index;
    uint flags; // bit 0: linear HDR inverse tone-map, bit 1: OoT square-out
} pc;

mediump float luma16(mediump vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

mediump vec3 unpack_rgb8(uint lo, uint hi, uint rem) {
    uint sh = rem * 8u;
    uint p = (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
    return vec3(float(p & 0xFFu), float((p >> 8u) & 0xFFu), float((p >> 16u) & 0xFFu)) *
           (1.0 / 255.0);
}

mediump vec3 load_npu_rgb8(ivec2 xy) {
    ivec2 c = clamp(xy, ivec2(0), ivec2(int(pc.hr_w) - 1, int(pc.hr_h) - 1));
    uint byte_off = (uint(c.y) * pc.hr_w + uint(c.x)) * 3u;
    uint word_idx = byte_off >> 2u;
    uint rem = byte_off & 3u;
    uint w0 = u_npu.data[word_idx];
    uint w1 = (rem > 1u) ? u_npu.data[word_idx + 1u] : 0u;
    return unpack_rgb8(w0, w1, rem);
}

// 100% branchless 2-pixel horizontal RGB8 unpack (zero 4-way wave divergence on Adreno)
void load_npu_rgb8_pair(int x0, int y, out mediump vec3 c0, out mediump vec3 c1) {
    int max_x = int(pc.hr_w) - 1;
    int max_y = int(pc.hr_h) - 1;
    int yc = clamp(y, 0, max_y);
    int xc = clamp(x0, 0, max_x);
    uint byte_off = (uint(yc) * pc.hr_w + uint(xc)) * 3u;
    uint word_idx = byte_off >> 2u;
    uint rem = byte_off & 3u;
    uint w0 = u_npu.data[word_idx];
    uint w1 = u_npu.data[word_idx + 1u];
    uint w2 = (rem >= 2u && xc < max_x) ? u_npu.data[word_idx + 2u] : 0u;
    c0 = unpack_rgb8(w0, w1, rem);
    uint n_lo = (rem == 0u) ? w0 : w1;
    uint n_hi = (rem == 0u) ? w1 : w2;
    mediump vec3 next_c = unpack_rgb8(n_lo, n_hi, (rem + 3u) & 3u);
    c1 = (xc < max_x) ? next_c : c0;
}

// 100% branchless 3-pixel horizontal RGB8 unpack for exact 1:1 RCAS
void load_npu_rgb8_triple(int x_center, int y, out mediump vec3 cL, out mediump vec3 cC,
                          out mediump vec3 cR) {
    int max_x = int(pc.hr_w) - 1;
    int max_y = int(pc.hr_h) - 1;
    int yc = clamp(y, 0, max_y);
    if (x_center > 0 && x_center < max_x) {
        uint byte_off = (uint(yc) * pc.hr_w + uint(x_center - 1)) * 3u;
        uint word_idx = byte_off >> 2u;
        uint rem = byte_off & 3u;
        uint w0 = u_npu.data[word_idx];
        uint w1 = u_npu.data[word_idx + 1u];
        uint w2 = u_npu.data[word_idx + 2u];
        uint w3 = (rem >= 2u) ? u_npu.data[word_idx + 3u] : 0u;
        cL = unpack_rgb8(w0, w1, rem);
        uint w1_lo = (rem == 0u) ? w0 : w1;
        uint w1_hi = (rem == 0u) ? w1 : w2;
        cC = unpack_rgb8(w1_lo, w1_hi, (rem + 3u) & 3u);
        uint w2_lo = (rem <= 1u) ? w1 : w2;
        uint w2_hi = (rem <= 1u) ? w2 : w3;
        cR = unpack_rgb8(w2_lo, w2_hi, (rem + 6u) & 3u);
    } else {
        cL = load_npu_rgb8(ivec2(x_center - 1, yc));
        cC = load_npu_rgb8(ivec2(x_center, yc));
        cR = load_npu_rgb8(ivec2(x_center + 1, yc));
    }
}

mediump vec3 apply_amd_rcas(mediump vec3 e, mediump vec3 b, mediump vec3 d, mediump vec3 f,
                            mediump vec3 h, mediump float sharpness) {
    mediump float bL = luma16(b);
    mediump float dL = luma16(d);
    mediump float eL = luma16(e);
    mediump float fL = luma16(f);
    mediump float hL = luma16(h);

    mediump float nz = 0.25 * (bL + dL + fL + hL) - eL;
    mediump float maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    mediump float minL = min(min(min(bL, dL), min(fL, hL)), eL);
    nz = clamp(abs(nz) / max(maxL - minL, 1e-3), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    mediump vec3 mn4 = min(min(b, d), min(f, h));
    mediump vec3 mx4 = max(max(b, d), max(f, h));

    const mediump float RCAS_LIMIT = 0.1875;
    mediump vec3 hitMin = min(mn4, e) / max(4.0 * mx4, vec3(1e-3));
    mediump vec3 hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3(-1e-3));
    mediump vec3 lobeRGB = max(-hitMin, hitMax);
    mediump float lobe =
        max(-RCAS_LIMIT, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * sharpness;
    lobe *= nz;

    mediump float rcpL = 1.0 / (4.0 * lobe + 1.0);
    return clamp((lobe * (b + d + f + h) + e) * rcpL, vec3(0.0), vec3(1.0));
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

mediump vec3 apply_triangular_dither(mediump vec3 color, vec2 pixel_pos, uint frame_idx) {
    vec2 jitter =
        vec2(float(frame_idx & 63u) * 5.588238, float((frame_idx >> 2u) & 63u) * 3.141593);
    mediump float r = ign(pixel_pos + jitter) * 2.0 - 1.0;
    mediump float tri = sign(r) * (1.0 - sqrt(max(1.0 - abs(r), 0.0)));
    return clamp(color + tri * (0.5 / 255.0), vec3(0.0), vec3(1.0));
}

void main() {
    if (pc.bypass_npu != 0u) {
        vec2 uv = pc.crop_offset + frag_texcoord * pc.crop_scale;
        out_color = vec4(textureLod(u_fallback, uv, 0.0).rgb, 1.0);
        return;
    }

    mediump float sharp = pc.rcas_sharpness;
    mediump vec3 color;

    if (pc.exact_1to1 != 0u) {
        ivec2 p = ivec2(floor(frag_texcoord * vec2(float(pc.out_w), float(pc.out_h))));
        if (sharp > 0.001) {
            mediump vec3 d, e, f;
            load_npu_rgb8_triple(p.x, p.y, d, e, f);
            mediump vec3 b = load_npu_rgb8(ivec2(p.x, p.y - 1));
            mediump vec3 h = load_npu_rgb8(ivec2(p.x, p.y + 1));
            color = apply_amd_rcas(e, b, d, f, h, sharp);
        } else {
            color = load_npu_rgb8(p);
        }
    } else {
        vec2 fpos = frag_texcoord * vec2(float(pc.hr_w), float(pc.hr_h)) - 0.5;
        ivec2 base = ivec2(floor(fpos));
        mediump vec2 fr = clamp(fpos - vec2(base), vec2(0.0), vec2(1.0));
        mediump vec2 w = mix(fr, vec2(0.5), pc.ssaa_blend);
        mediump vec3 c00, c10, c01, c11;
        load_npu_rgb8_pair(base.x, base.y, c00, c10);
        load_npu_rgb8_pair(base.x, base.y + 1, c01, c11);
        mediump vec3 e = mix(mix(c00, c10, w.x), mix(c01, c11, w.x), w.y);
        color = (sharp > 0.001) ? apply_amd_rcas(e, c00, c10, c01, c11, sharp) : e;
    }

    if ((pc.flags & 1u) != 0u) {
        vec3 y2 = min(vec3(color) * vec3(color), vec3(0.996));
        vec3 hdr = y2 / (vec3(1.0) - y2);
        if ((pc.flags & 2u) != 0u) {
            hdr = min(hdr * hdr, vec3(64512.0));
        }
        out_color = vec4(hdr, 1.0);
    } else {
        color = apply_triangular_dither(color, gl_FragCoord.xy, pc.frame_index);
        out_color = vec4(color, 1.0);
    }
}
