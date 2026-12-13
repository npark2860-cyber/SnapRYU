// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak116: camera motion vectors for the TotK in-frame FSR4 pass (Fsr4Npu::RecordExternalImages), a fragment
// render pass into an RG16F image at the model's input (LR) size, no storage images. Each LR pixel takes the
// scene depth under it (nearest), goes back from this frame's clip space to last frame's through one matrix the
// CPU made in double precision, M = prevVP * inverse(VP) (VP: rows 3-6 of TotK's scene camera block, row-major,
// OpenGL clip depth), and writes the offset to last frame's position as a UV offset (prev - cur), without the
// jitter. After TotK Recomp runtime/shaders/dlaa_mv.comp and runtime/vk_dlaa.c mv_pass (MIT, Copyright (c) 2026
// Valiantsin Dzerakh), written again for this pass: pixels, not a compute dispatch; the window's y direction and
// the depth range come from the scene draws (push constants) instead of being fixed.

#version 450

layout(set = 0, binding = 0) uniform sampler2D u_depth;   // the scene depth (D32F), scene size

layout(push_constant) uniform MvPushConstants {
    vec4 m[4];         // +0  M's rows (row-major): clip_prev = M * ndc_cur
    vec2 scene;        // +64 the scene's size in pixels (the depth's)
    vec2 jitter;       // +72 this frame's viewport offset, scene pixels (x right, y down)
    float flip_y;      // +80 +1: ndc y = +1 at image row 0 (negative viewport height); -1: ndc y = -1 there
    float depth_m1;    // +84 1: depth = ndc z * 0.5 + 0.5 (-1..1 clip depth); 0: depth = ndc z
    vec2 lr;           // +88 this pass's size (the LR size)
    vec2 map;          // +96 bak117: scene pixels per LR pixel (scene / lr; 1 when the scene maps onto LR pixels 1:1, padded)
} pc;

layout(location = 0) out vec2 o_mv;

void main() {
    vec2 p = gl_FragCoord.xy;   // LR pixel centre
    vec2 sp = p * pc.map;   // the same point in scene pixels
    ivec2 si = clamp(ivec2(floor(sp)), ivec2(0), ivec2(pc.scene) - 1);
    float d = texelFetch(u_depth, si, 0).r;
    vec2 win = sp - pc.jitter;   // where this surface sits without the jitter
    vec4 ndc = vec4(win.x / pc.scene.x * 2.0 - 1.0, pc.flip_y * (1.0 - 2.0 * win.y / pc.scene.y),
                    pc.depth_m1 > 0.5 ? d * 2.0 - 1.0 : d, 1.0);
    mat4 M = transpose(mat4(pc.m[0], pc.m[1], pc.m[2], pc.m[3]));
    vec2 mv = vec2(0.0);
    // no surface on the near plane (dlaa_mv.comp: the Purah Pad scope's strips are drawn at depth 0)
    if (d > 1e-5) {
        vec4 clip = M * ndc;
        if (clip.w > 1e-6) {
            vec2 pn = clip.xy / clip.w;
            vec2 pwin = vec2((pn.x * 0.5 + 0.5) * pc.scene.x, 0.5 * (1.0 - pc.flip_y * pn.y) * pc.scene.y);
            vec2 px = pwin - win;
            // a still camera: float round-off of a few 1e-5 pixels becomes exactly zero (the history is then not resampled)
            px = mix(px, vec2(0.0), lessThan(abs(px), vec2(1e-3)));
            mv = px / (pc.map * pc.lr);   // a UV offset on the LR (and output) grid
            if (any(isnan(mv)) || any(isinf(mv)) || any(greaterThan(abs(mv), vec2(4.0)))) {
                mv = vec2(0.0);
            }
        }
    }
    o_mv = mv;
}
