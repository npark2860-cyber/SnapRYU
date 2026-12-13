// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: FSR4 post pass (os_w x os_h, two colour attachments): posta.comp per fragment. Dequantizes the
// NPU output (R32G32_UINT image, uploaded by a transfer copy), the 3x3 anisotropic Gaussian upscale from
// the mu-law LR image (posta.comp's s_lr tile, here texelFetch at the same clamped LR coordinates), the
// blend with the rectified history, and writes the history (RGBA16F, alpha 1.0) and the recurrent state
// (RGBA8_UNORM: byte / 255, the bytes posta.comp packed).

#version 450
#extension GL_GOOGLE_include_directive : enable
#include "vulkan_fsr4_img_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D u_mulr;
layout(set = 0, binding = 1) uniform usampler2D u_npu;
layout(set = 0, binding = 2) uniform sampler2D u_reproj;

layout(location = 0) out vec4 o_hist;
layout(location = 1) out vec4 o_rec;

int sbx(uint w, uint sh) {
    uint b = (w >> sh) & 0xffu;
    return (b & 0x80u) != 0u ? int(b) - 256 : int(b);
}

vec3 loadMulr(int x, int y) {
    return texelFetch(u_mulr, ivec2(clamp(x, 0, int(pc.lr_w) - 1), clamp(y, 0, int(pc.lr_h) - 1)), 0).rgb;
}

void main() {
    uvec2 tid = uvec2(gl_FragCoord.xy);

    float p0 = 0.0;
    float p1 = 0.0;
    float p2 = 0.0;
    float p3 = -12.0; // sigmoid(-12) ~ 0 -> pure current frame when bypass_npu != 0

    if (pc.bypass_npu == 0u) {
        uvec2 nw = texelFetch(u_npu, ivec2(tid), 0).xy;
        uint w0 = nw.x ^ pc.out_xor_mask;
        uint w1 = nw.y ^ pc.out_xor_mask;
        p0 = float(sbx(w0, 0u))  * pc.s_out;
        p1 = float(sbx(w0, 8u))  * pc.s_out;
        p2 = float(sbx(w0, 16u)) * pc.s_out;
        p3 = float(sbx(w0, 24u)) * pc.s_out;
        vec4 rv = vec4(float(sbx(w1, 0u)), float(sbx(w1, 8u)), float(sbx(w1, 16u)), float(sbx(w1, 24u))) * pc.s_out;
        vec4 rec = vec4(1.0) / (vec4(1.0) + exp2(-rv * 1.4426950409));
        vec4 rb = clamp(floor(rec * 255.0 + vec4(0.5)), vec4(0.0), vec4(255.0));
        o_rec = rb / 255.0;
    } else {
        o_rec = vec4(128.0 / 255.0);
    }

    float ep0 = exp2(p0 * 1.4426950409);
    float em0 = exp2(-p0 * 1.4426950409);
    float correlation = (ep0 - em0) / max(ep0 + em0, 1e-12);
    float sfx = 2.0 / (1.0 + exp2(-p1 * 1.4426950409));
    float sfy = 2.0 / (1.0 + exp2(-p2 * 1.4426950409));

    vec2 lr_f = vec2(-0.25) + vec2(tid) * 0.5 + pc.jitter;   // bak116: the frame's jitter (posta.comp)
    ivec2 lr_i = ivec2(roundEven(lr_f));

    vec3 up = vec3(0.0);
    float tw = 0.0;
    for (int dy = 0; dy < 3; ++dy) {
        float yd = (float(lr_i.y + dy - 1) - lr_f.y) * 2.0;
        for (int dx = 0; dx < 3; ++dx) {
            float xd = (float(lr_i.x + dx - 1) - lr_f.x) * 2.0;
            float gw = exp2((-0.5 / (0.47 * 0.47)) * 1.4426950409 *
                            (xd * xd * sfx * sfx + 2.0 * correlation * (xd * yd) * sfx * sfy + yd * yd * sfy * sfy));
            tw += gw;
            up += loadMulr(lr_i.x + dx - 1, lr_i.y + dy - 1) * gw;
        }
    }
    up /= max(tw, 1e-12);

    vec3 model_color = up;
    if (pc.bypass_npu == 0u) {
        float blend = 1.0 / (1.0 + exp2(-p3 * 1.4426950409));
        vec3 rp = texelFetch(u_reproj, ivec2(tid), 0).rgb;
        blend = max(blend, 0.0);   // posta.comp's bfloor: 0 on the present path
        model_color = up * (1.0 - blend) + rp * blend;
    }
    o_hist = vec4(model_color, 1.0);
}
