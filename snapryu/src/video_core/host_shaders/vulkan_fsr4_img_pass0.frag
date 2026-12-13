// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: FSR4 pass 0 (lr_w x lr_h, RGBA32_UINT): the strided 2x2 conv of the four output pixels' features
// and its int8 quantization (pre.comp main), the 16 bytes the NPU reads. The image is copied into the
// host-visible input buffer; no GPU pass reads it.

#version 450
#extension GL_GOOGLE_include_directive : enable
#include "vulkan_fsr4_img_common.glsl"
#include "vulkan_fsr4_img_feat.glsl"

layout(std430, set = 0, binding = 3) readonly buffer Weights { uint wb[]; };   // host-written once
layout(location = 0) out uvec4 o_q;

vec2 w2(uint f, uint ky, uint kx, uint c2) {
    return unpackHalf2x16(wb[f * 16u + (ky * 2u + kx) * 4u + c2]);
}

float biasAt(uint f) {
    vec2 v = unpackHalf2x16(wb[256u + (f >> 1u)]);
    return (f & 1u) == 0u ? v.x : v.y;
}

uint pack4(int b0, int b1, int b2, int b3) {
    return (uint(b0) & 0xffu) | ((uint(b1) & 0xffu) << 8u) | ((uint(b2) & 0xffu) << 16u) | ((uint(b3) & 0xffu) << 24u);
}

int quant1(float acc, float bias) {
    float v = (acc + bias) * pc.rcp_s_in;
    return int(clamp(roundEven(v), -128.0, 127.0));
}

void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    uint x0 = 2u * p.x, x1 = 2u * p.x + 1u, y0 = 2u * p.y, y1 = 2u * p.y + 1u;
    vec3 box_min, box_max;
    boxOf(ivec2(p), box_min, box_max);
    vec2 c00[4], c10[4], c01[4], c11[4];
    vec3 r;
    vec2 d;
    feat_px(uvec2(x0, y0), historyOf(uvec2(x0, y0)), box_min, box_max, c00, r, d);
    feat_px(uvec2(x1, y0), historyOf(uvec2(x1, y0)), box_min, box_max, c10, r, d);
    feat_px(uvec2(x0, y1), historyOf(uvec2(x0, y1)), box_min, box_max, c01, r, d);
    feat_px(uvec2(x1, y1), historyOf(uvec2(x1, y1)), box_min, box_max, c11, r, d);
    int q[16];
    for (uint f = 0u; f < 16u; ++f) {
        vec2 acc = vec2(0.0);
        acc += w2(f, 0u, 0u, 0u) * c00[0] + w2(f, 0u, 0u, 1u) * c00[1] + w2(f, 0u, 0u, 2u) * c00[2] + w2(f, 0u, 0u, 3u) * c00[3];
        acc += w2(f, 1u, 0u, 0u) * c10[0] + w2(f, 1u, 0u, 1u) * c10[1] + w2(f, 1u, 0u, 2u) * c10[2] + w2(f, 1u, 0u, 3u) * c10[3];
        acc += w2(f, 0u, 1u, 0u) * c01[0] + w2(f, 0u, 1u, 1u) * c01[1] + w2(f, 0u, 1u, 2u) * c01[2] + w2(f, 0u, 1u, 3u) * c01[3];
        acc += w2(f, 1u, 1u, 0u) * c11[0] + w2(f, 1u, 1u, 1u) * c11[1] + w2(f, 1u, 1u, 2u) * c11[2] + w2(f, 1u, 1u, 3u) * c11[3];
        q[f] = quant1(acc.x + acc.y, biasAt(f));
    }
    o_q = uvec4(pack4(q[0], q[1], q[2], q[3]), pack4(q[4], q[5], q[6], q[7]),
                pack4(q[8], q[9], q[10], q[11]), pack4(q[12], q[13], q[14], q[15])) ^ uvec4(pc.in_xor_mask);
}
