// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: FSR4 pre pass (os_w x os_h, two colour attachments): the rectified history (reproj, RGBA16F) and
// the distance pair (RG16F) of each output pixel, pre.comp's feat_px per fragment.

#version 450
#extension GL_GOOGLE_include_directive : enable
#include "vulkan_fsr4_img_common.glsl"
#include "vulkan_fsr4_img_feat.glsl"

layout(location = 0) out vec4 o_reproj;
layout(location = 1) out vec2 o_dist;

void main() {
    uvec2 tid = uvec2(gl_FragCoord.xy);
    vec3 box_min, box_max;
    boxOf(ivec2(tid >> 1u), box_min, box_max);
    vec2 feat[4];
    vec3 rect;
    vec2 dist;
    feat_px(tid, historyOf(tid), box_min, box_max, feat, rect, dist);
    o_reproj = vec4(rect, 1.0);
    o_dist = dist;
}
