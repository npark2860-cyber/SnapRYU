// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: FSR4 LR prep (lr_w x lr_h): the source sampled at each LR pixel (crop, 4-tap supersampling when
// downscaling) and mu-law encoded, as pre.comp's loadMulr and posta.comp's s_lr tile did.

#version 450
#extension GL_GOOGLE_include_directive : enable
#include "vulkan_fsr4_img_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D u_color;
layout(location = 0) out vec4 o_mulr;

vec3 sampleColorLinear(vec2 uv) {
    if (pc.sub_uv_off.x == 0.0 && pc.sub_uv_off.y == 0.0) {
        return max(textureLod(u_color, uv, 0.0).rgb, vec3(0.0));
    }
    vec2 o = pc.sub_uv_off;
    vec3 c0 = max(textureLod(u_color, uv + vec2(-o.x, -o.y), 0.0).rgb, vec3(0.0));
    vec3 c1 = max(textureLod(u_color, uv + vec2( o.x, -o.y), 0.0).rgb, vec3(0.0));
    vec3 c2 = max(textureLod(u_color, uv + vec2(-o.x,  o.y), 0.0).rgb, vec3(0.0));
    vec3 c3 = max(textureLod(u_color, uv + vec2( o.x,  o.y), 0.0).rgb, vec3(0.0));
    return 0.25 * (c0 + c1 + c2 + c3);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 uv = pc.crop_offset + ((vec2(p) + vec2(0.5)) / vec2(float(pc.lr_w), float(pc.lr_h))) * pc.crop_scale;
    vec3 c = sampleColorLinear(uv) * pc.exposure;
    if (pc.hdr_map != 0u) {   // bak116: HDR scene light into 0..1, reversibly (the RCAS pass applies c = t / (1 - max(t)))
        c = min(c, vec3(65000.0));
        c = c / (1.0 + max(c.r, max(c.g, c.b)));
    }
    vec3 m = max(vec3(0.1174) * log(vec3(1.0) + 150.0 * c), vec3(0.0));
    o_mulr = vec4(m, 1.0);
}
