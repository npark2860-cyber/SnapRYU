// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ocarina Sharp only. Each group stamps its own tail word for the current slot.
// Samples cropped game framebuffer -> packs 4 NHWC uint8 RGB8 pixels into 3 uint32 words (12 bytes)
// directly into a host-visible UMA SSBO for zero-CPU-loop Hexagon NPU ingestion.

#version 450

layout(set = 0, binding = 0) uniform sampler2D u_src;
layout(std430, set = 0, binding = 1) writeonly buffer OutRgb8 {
    uint data[];
} u_out;

layout(push_constant) uniform PackParams {
    vec2 crop_offset;
    vec2 crop_scale;
    uint dst_w;
    uint dst_h;
    uint hdr_mode;
    uint generation;
} pc;

uvec3 fetch_rgb8(uint x, uint y) {
    vec2 local_uv = (vec2(float(x), float(y)) + 0.5) / vec2(float(pc.dst_w), float(pc.dst_h));
    vec2 uv = pc.crop_offset + local_uv * pc.crop_scale;
    bool identity = all(equal(textureSize(u_src, 0), ivec2(pc.dst_w, pc.dst_h))) &&
                    pc.crop_offset == vec2(0.0) && pc.crop_scale == vec2(1.0);
    vec3 raw = max(identity ? texelFetch(u_src, ivec2(x,y), 0).rgb :
                            textureLod(u_src, uv, 0.0).rgb, vec3(0.0));
    vec3 rgb = (pc.hdr_mode != 0u) ? sqrt(raw / (raw + vec3(1.0))) : clamp(raw, vec3(0.0), vec3(1.0));
    return uvec3(clamp(rgb * 255.0 + 0.5, vec3(0.0), vec3(255.0)));
}

void main() {
    uint quad_x = uint(gl_FragCoord.x);
    uint y = uint(gl_FragCoord.y);
    uint quads_per_row = pc.dst_w >> 2u;
    if (quad_x >= quads_per_row || y >= pc.dst_h) {
        return;
    }

    uint x0 = quad_x << 2u;
    uvec3 p0 = fetch_rgb8(x0 + 0u, y);
    uvec3 p1 = fetch_rgb8(x0 + 1u, y);
    uvec3 p2 = fetch_rgb8(x0 + 2u, y);
    uvec3 p3 = fetch_rgb8(x0 + 3u, y);

    uint w0 = (p0.r) | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u);
    uint w1 = (p1.g) | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u);
    uint w2 = (p2.b) | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u);

    uint base_word = (y * quads_per_row + quad_x) * 3u;
    u_out.data[base_word + 0u] = w0;
    u_out.data[base_word + 1u] = w1;
    u_out.data[base_word + 2u] = w2;
    // The submit fence orders all lanes. The host never reads input pixels.
    if (((quad_x | y) & 15u) == 0u) {
        uint group_id = (y >> 4u) * ((pc.dst_w + 63u) >> 6u) + (quad_x >> 4u);
        u_out.data[quads_per_row * pc.dst_h * 3u + group_id] = pc.generation;
    }
}
