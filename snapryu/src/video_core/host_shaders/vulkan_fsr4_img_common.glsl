// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: FSR4 present path on images + render passes (no storage buffers/images on the GPU->GPU path).
// Shared push constants and helpers of the fragment passes; the math is vulkan_fsr4_npu_pre/posta.comp's.

layout(push_constant) uniform PushConstants {
    vec2 crop_offset;   // +0
    vec2 crop_scale;    // +8
    vec2 sub_uv_off;    // +16
    float exposure;     // +24
    float reset;        // +28 (>0.5: history reset)
    float rcp_s_in;     // +32
    float s_out;        // +36
    uint lr_w;          // +40
    uint lr_h;          // +44
    uint os_w;          // +48
    uint os_h;          // +52
    uint in_xor_mask;   // +56
    uint out_xor_mask;  // +60
    uint bypass_npu;    // +64
    uint pad0;          // +68
    // bak116 (the TotK in-frame pass, Fsr4Npu::RecordExternalImages; zero on the present path)
    vec2 jitter;        // +72 the scene's sub-pixel offset this frame, LR pixels (x right, y down: image rows)
    vec2 mv_scale;      // +80 u_mv.xy * mv_scale = UV offset to the previous frame (u_mv at LR size)
    uint has_mv;        // +88 1: u_mv holds this frame's motion (history reprojected, no variance clamp)
    uint hdr_map;       // +92 1: scene light c mapped to c / (1 + max(c)) before mu-law (inverted by RCAS)
    uint pad1;          // +96
    uint pad2;          // +100
} pc;
