// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak114 (TotK T1): FSR4's temporal path for Zelda: Tears of the Kingdom with camera motion vectors and jitter, on the
// GPU-emulation (rasterizer) path. Method of TotK Recomp (runtime/vk_dlaa.c, dlaa_mv.comp; MIT, read for behaviour):
//  - the scene: after a G-buffer pass (4+ colour targets, Z32F depth), the first pass at that width with one
//    R11G11B10F/RGBA16F target and the same depth is armed (its colour and depth images noted); the first draw of a
//    later pass at most a quarter as wide (the bloom's start) ends the scene, and before it FSR4 runs in place on the
//    armed colour target (DLAA-style: bloom, tonemap, post and the HUD then work on FSR4's picture);
//  - jitter: draws with last frame's scene depth bound, until the scene ends, have their viewport moved by a
//    Halton(2,3) step (host pixels); it moves on after FSR4 ran and stops for 60 frames after a frame FSR4 missed;
//  - camera: the 0x940-byte vertex uniform block of the scene draws, vec4 rows 3-6 = the view-projection (row major);
//    the motion vectors: one compute pass from the depth and this and last frame's camera (vulkan_totk_mv.comp).
// On only for TotK with "AMD FSR 4" as the window adapting filter; SNAPRYU_FSR4_TOTK=0 off. A frame where anything is
// missing (no scene found, NPU not ready) keeps the game's picture and the present path's FSR4.
#pragma once

#include <array>

#include <vulkan/vulkan.h>

#include "video_core/engines/maxwell_3d.h"

namespace Tegra {
class MemoryManager;
}

namespace Vulkan {

class Device;
class Framebuffer;
class MemoryAllocator;
class Scheduler;

namespace TotkFsr4 {

// After scheduler shutdown and device idle, before destroying the device.
void ReleaseDevice(const Device& device);

// Before the draw's Configure (its render targets not yet bound): may end the scene and record FSR4. Returns true
// when the viewport must be emitted again (the jitter starts or stops applying at this draw).
bool BeforeConfigure(const Device& device, MemoryAllocator& allocator, Scheduler& scheduler,
                     const Tegra::Engines::Maxwell3D& m3d);
// After Configure: arms the scene on its light target and notes the scene camera.
void AfterConfigure(const Tegra::Engines::Maxwell3D& m3d, const Tegra::MemoryManager& mem,
                    const Framebuffer* framebuffer);
// UpdateViewportsState: moves the viewports by this frame's jitter when it applies to the current draw.
void ApplyJitter(std::array<VkViewport, 16>& viewports);
// TickFrame
void Frame();

} // namespace TotkFsr4
} // namespace Vulkan
