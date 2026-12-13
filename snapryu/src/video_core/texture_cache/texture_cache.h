// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <limits>
#include <optional>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <ankerl/unordered_dense.h>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/guest_memory.h"
#include "video_core/nx2.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/texture_cache_base.h"
#if SNAPRYU_DIAGNOSTICS
#include "common/nce_read_guard.h"
#include "video_core/texture_cache/alias_trace.h"
#include "video_core/texture_cache/gpu_loss_trace.h"
#include "video_core/texture_cache/remap_trace.h"
#include "video_core/texture_cache/tic_trace.h"
#include "video_core/texture_cache/tile_trace.h"
#include "video_core/texture_cache/write_trace.h"
#endif
#include "video_core/texture_cache/util.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::GetFormatType;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::SurfaceType;
using namespace Common::Literals;

template <class P>
TextureCache<P>::TextureCache(Runtime& runtime_, Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : runtime{runtime_}, device_memory{device_memory_} {
    // Configure null sampler
    TSCEntry sampler_descriptor{};
    sampler_descriptor.min_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mag_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mipmap_filter.Assign(Tegra::Texture::TextureMipmapFilter::Linear);
    sampler_descriptor.cubemap_anisotropy.Assign(1);

    // These values were chosen based on typical peak swizzle data sizes seen in some titles
    constexpr size_t SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 8_MiB;
    constexpr size_t UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 1_MiB;
    swizzle_data_buffer.resize_destructive(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);
    unswizzle_data_buffer.resize_destructive(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);

    // Make sure the first index is reserved for the null resources
    // This way the null resource becomes a compile time constant
    void(slot_images.insert(NullImageParams{}));
    void(slot_image_views.insert(runtime, NullImageViewParams{}));
    void(slot_samplers.insert(runtime, sampler_descriptor));

    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
        const s64 min_spacing_expected = device_local_memory - 1_GiB;
        const s64 min_spacing_critical = device_local_memory - 512_MiB;
        const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        expected_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                     DEFAULT_EXPECTED_MEMORY));
        critical_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                     DEFAULT_CRITICAL_MEMORY));
        minimum_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    } else {
        expected_memory = DEFAULT_EXPECTED_MEMORY + 512_MiB;
        critical_memory = DEFAULT_CRITICAL_MEMORY + 1_GiB;
        minimum_memory = 0;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled) {
        switch (Settings::values.gpu_unswizzle_texture_size.GetValue()) {
            case Settings::GpuUnswizzleSize::VerySmall:    gpu_unswizzle_maxsize = 16_MiB; break;
            case Settings::GpuUnswizzleSize::Small:        gpu_unswizzle_maxsize = 32_MiB; break;
            case Settings::GpuUnswizzleSize::Normal:       gpu_unswizzle_maxsize = 128_MiB; break;
            case Settings::GpuUnswizzleSize::Large:        gpu_unswizzle_maxsize = 256_MiB; break;
            case Settings::GpuUnswizzleSize::VeryLarge:    gpu_unswizzle_maxsize = 512_MiB; break;
            default:                                       gpu_unswizzle_maxsize = 128_MiB; break;
        }

        switch (Settings::values.gpu_unswizzle_stream_size.GetValue()) {
            case Settings::GpuUnswizzle::VeryLow: swizzle_chunk_size = 4_MiB; break;
            case Settings::GpuUnswizzle::Low:     swizzle_chunk_size = 8_MiB; break;
            case Settings::GpuUnswizzle::Normal:  swizzle_chunk_size = 16_MiB; break;
            case Settings::GpuUnswizzle::Medium:  swizzle_chunk_size = 32_MiB; break;
            case Settings::GpuUnswizzle::High:    swizzle_chunk_size = 64_MiB; break;
            default:                              swizzle_chunk_size = 16_MiB;
        }

        switch (Settings::values.gpu_unswizzle_chunk_size.GetValue()) {
            case Settings::GpuUnswizzleChunk::VeryLow: swizzle_slices_per_batch = 32; break;
            case Settings::GpuUnswizzleChunk::Low:     swizzle_slices_per_batch = 64; break;
            case Settings::GpuUnswizzleChunk::Normal:  swizzle_slices_per_batch = 128; break;
            case Settings::GpuUnswizzleChunk::Medium:  swizzle_slices_per_batch = 256; break;
            case Settings::GpuUnswizzleChunk::High:    swizzle_slices_per_batch = 512; break;
            default:                                   swizzle_slices_per_batch = 128;
        }
    } else {
        gpu_unswizzle_maxsize = 0;
        swizzle_chunk_size = 0;
        swizzle_slices_per_batch = 0;
    }
}

template <class P>
void TextureCache<P>::RunGarbageCollector(bool out_of_memory) {
    bool high_priority_mode = false;
    bool aggressive_mode = false;
    u64 ticks_to_destroy = 0;
    size_t num_iterations = 0;
    // Near the driver's memory budget (an integrated GPU's share of system RAM: 7.8 GB on a
    // 16 GB PC), images idle for 10 frames is too late: Mario Kart World's world map loads at
    // ~5 fps and filled the budget with images last used 1-9 frames earlier. Then images idle
    // for 2 frames go, the costly and GPU-written ones too (downloaded first).
    // An image that was left out for lack of memory counts as pressure whatever the usage says.
    bool pressure_mode = out_of_memory;
    u64 pressure_floor = 0;
    if constexpr (requires { runtime.GetDeviceMemoryBudget(); }) {
        if (runtime.CanReportMemoryUsage()) {
            const u64 budget = runtime.GetDeviceMemoryBudget();
            pressure_mode |= budget != 0 && total_used_memory >= budget / 100 * 85;
            pressure_floor = budget / 100 * 75;
        }
    }
    const auto Configure = [&](bool allow_aggressive) {
        high_priority_mode = pressure_mode || total_used_memory >= expected_memory;
        aggressive_mode =
            allow_aggressive && (pressure_mode || total_used_memory >= critical_memory);
        ticks_to_destroy = pressure_mode     ? 2ULL
                           : aggressive_mode ? 10ULL
                           : high_priority_mode ? 25ULL
                                                : 50ULL;
        num_iterations = pressure_mode ? 128 : aggressive_mode ? 40 : (high_priority_mode ? 20 : 10);
    };
    const auto Cleanup = [this, &num_iterations, &high_priority_mode, &aggressive_mode,
                          &pressure_mode, pressure_floor](ImageId image_id) {
        if (num_iterations == 0 || (pressure_mode && total_used_memory < pressure_floor)) {
            return true;
        }
        --num_iterations;
        auto& image = slot_images[image_id];
        if (True(image.flags & ImageFlagBits::IsDecoding)) {
            return false;
        }
        const bool must_download = IsDownloadable(image) && False(image.flags & ImageFlagBits::BadOverlap);
        if ((!aggressive_mode && True(image.flags & ImageFlagBits::CostlyLoad)) || (!high_priority_mode && must_download)) {
            return false;
        }
        if (must_download) {
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
            const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
            image.DownloadMemory(map, copies);
            runtime.Finish();
            SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span, swizzle_data_buffer);
        }
#if SNAPRYU_DIAGNOSTICS
        // TILE_TRACE (b63): a BadOverlap or unsafe-copy image is deleted without a download.
        TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::GcDelete,
                        must_download ? 1u : 0u,
                        (high_priority_mode ? 1u : 0u) | (aggressive_mode ? 2u : 0u), 0);
        if (!must_download) {
            GpuLossTrace::Dropped(image_id.index, image, GpuLossTrace::What::GcDrop, frame_tick);
        }
#endif
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        UnregisterImage(image_id);
        DeleteImage(image_id, image.scale_tick > frame_tick + 5);
        if (aggressive_mode && total_used_memory < critical_memory) {
            num_iterations >>= 2;
            aggressive_mode = false;
        } else if (high_priority_mode && total_used_memory < expected_memory) {
            num_iterations >>= 1;
            high_priority_mode = false;
        }
        return false;
    };
    Configure(false);
    lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, Cleanup);
    if (pressure_mode || total_used_memory >= critical_memory) {
        Configure(true);
        lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, Cleanup);
    }
}

template <class P>
void TextureCache<P>::ReportMemory() {
    static std::atomic<u32> reports{};
    if (reports.load(std::memory_order_relaxed) >= 4) {
        return;
    }
    std::unique_lock lock{mutex, std::try_to_lock};
    if (!lock.owns_lock()) {
        LOG_INFO(HW_GPU, "Texture cache memory report skipped: cache busy on another thread");
        return;
    }
    reports.fetch_add(1, std::memory_order_relaxed);
    struct Bucket {
        u64 count = 0;
        u64 bytes = 0;
        u64 costly = 0;
        u64 downloadable = 0;
    };
    static constexpr std::array<u64, 4> limits{1, 10, 50, ~0ULL};
    std::array<Bucket, 4> buckets{};
    struct Entry {
        u64 bytes;
        u64 age;
        ImageId id;
    };
    std::vector<Entry> largest;
    lru_cache.ForEachItemBelow(frame_tick, [&](ImageId image_id) {
        const Image& image = slot_images[image_id];
        const u64 bytes = ImageMemoryBytes(image);
        const u64 age = frame_tick - lru_cache.TickOf(image.lru_index);
        size_t index = 0;
        while (age >= limits[index]) {
            ++index;
        }
        Bucket& bucket = buckets[index];
        ++bucket.count;
        bucket.bytes += bytes;
        if (True(image.flags & ImageFlagBits::CostlyLoad)) {
            bucket.costly += bytes;
        }
        if (IsDownloadable(image) && False(image.flags & ImageFlagBits::BadOverlap)) {
            bucket.downloadable += bytes;
        }
        if (bytes >= (16ULL << 20)) {
            largest.push_back({bytes, age, image_id});
        }
    });
    LOG_INFO(HW_GPU,
             "Texture cache memory at frame {}: total_used {} MiB (expected {} MiB, critical {} "
             "MiB)",
             frame_tick, total_used_memory >> 20, expected_memory >> 20, critical_memory >> 20);
    static constexpr std::array<const char*, 4> names{"used this frame", "1-9 frames ago",
                                                      "10-49 frames ago", "50+ frames ago"};
    for (size_t i = 0; i < buckets.size(); ++i) {
        LOG_INFO(HW_GPU, "  {}: {} images, {} MiB ({} MiB costly to reload, {} MiB GPU-written)",
                 names[i], buckets[i].count, buckets[i].bytes >> 20, buckets[i].costly >> 20,
                 buckets[i].downloadable >> 20);
    }
    std::sort(largest.begin(), largest.end(),
              [](const Entry& a, const Entry& b) { return a.bytes > b.bytes; });
    for (size_t i = 0; i < (std::min)(largest.size(), size_t{24}); ++i) {
        const Image& image = slot_images[largest[i].id];
        LOG_INFO(HW_GPU,
                 "  image {:#x}: {} MiB, {}x{}x{} pixel format {}, {} levels, {} layers, last used "
                 "{} frames ago, flags {:#x}",
                 image.gpu_addr, largest[i].bytes >> 20, image.info.size.width,
                 image.info.size.height, image.info.size.depth,
                 static_cast<u32>(image.info.format), image.info.resources.levels,
                 image.info.resources.layers, largest[i].age, static_cast<u32>(image.flags));
    }
}

template <class P>
void TextureCache<P>::TickFrame() {
#if SNAPRYU_DIAGNOSTICS
    // TILE_TRACE (b63): a report is collecting (F7): read back every tile image sampled in the
    // frame just drawn and list the zero ones with their history. b64: guest memory of each is
    // unswizzled as an upload would see it and compared with the readback.
    if (AliasTrace::collecting && !TileTrace::pending.empty()) {
        for (const u32 index : TileTrace::pending) {
            ImageId image_id{};
            image_id.index = index;
            Image& image = slot_images[image_id];
            if (!TileTrace::Find(index, image, false)) {
                continue;
            }
            // b67: a tile without the GPU flag (never GPU-written since its upload, written back,
            // or CpuModified after the draw) is read back too: the image holds what the frame
            // sampled, whatever its flags say. Only multisampled images that cannot be downloaded
            // are skipped.
            const bool flagged = IsDownloadable(image);
            if (!flagged && image.info.num_samples != 1) {
                TileTrace::NotDownloadable(index, image);
                continue;
            }
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
            const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
            image.DownloadMemory(map, copies);
            runtime.Finish();
            const std::span<const u8> bytes = map.mapped_span;
            std::vector<u8> guest;
            std::vector<BufferImageCopy> guest_copies;
            if (False(image.flags & ImageFlagBits::Converted)) {
                guest.resize(image.unswizzled_size_bytes);
                Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>
                    swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes,
                                 &swizzle_data_buffer);
                const auto unswizzled = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info,
                                                       swizzle_data, guest);
                guest_copies.assign(unswizzled.begin(), unswizzled.end());
            }
            TileTrace::Checked(index, image,
                               bytes.first((std::min)(bytes.size(),
                                                      size_t{image.unswizzled_size_bytes})),
                               copies, guest, guest_copies, *gpu_memory, flagged);
        }
        TileTrace::FinishReport(frame_tick, AliasTrace::report.number);
    }
#endif
    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    // Images left out for lack of memory (Switch 2, Lichii 5358d3db): collect as under pressure,
    // then let the descriptors be read again so a left-out texture is made again once there is
    // room (once a frame while images keep failing).
    const u32 failed_images = FailedImageCount();
    const bool out_of_memory = failed_images != seen_failed_images;
    seen_failed_images = failed_images;
    if (out_of_memory || cooperative_pressure || total_used_memory > minimum_memory) {
        cooperative_pressure=false;
        RunGarbageCollector(out_of_memory); // reuse the owner's existing preservation/lifetime rules
    }
    if (out_of_memory) {
        for (size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.Invalidate();
            channel_storage[c].compute_image_table.Invalidate();
        }
    }
    sentenced_images.Tick();
    sentenced_framebuffers.Tick();
    sentenced_image_view.Tick();
    TickAsyncDecode();
    TickAsyncUnswizzle();

    runtime.TickFrame();
    ++frame_tick;
#if SNAPRYU_DIAGNOSTICS
    RemapTrace::EndFrame();
    WriteTrace::EndFrame(frame_tick);
    TileTrace::EndFrame(frame_tick);
    GpuLossTrace::EndFrame(frame_tick);
    AliasTrace::EndFrame(frame_tick);
#endif

    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        for (auto& buffer : async_buffers_death_ring) {
            runtime.FreeDeferredStagingBuffer(buffer);
        }
        async_buffers_death_ring.clear();
    }
}

template <class P>
const typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) const noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(u32 index) noexcept {
    // Not compute!
    const auto image_view_id = VisitImageView(index, false);
    return slot_image_views[image_view_id];
}

template <class P>
void TextureCache<P>::MarkModification(ImageId id) noexcept {
    MarkModification(slot_images[id]);
#if SNAPRYU_DIAGNOSTICS
    WriteTrace::Wrote(id.index, slot_images[id], frame_tick, WriteTrace::Writer::Storage);
#endif
}

template <class P>
void TextureCache<P>::FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist) {
    bool has_blacklisted = false;
    do {
        has_deleted_images = false;
        if (blacklist) {
            has_blacklisted = false;
        }
        for (ImageViewInOut& view : views) {
            view.id = VisitImageView(view.index, compute);
            if (blacklist) {
                if (view.blacklist && view.id != NULL_IMAGE_VIEW_ID) {
                    const ImageViewBase& image_view = slot_image_views[view.id];
                    auto& image = slot_images[image_view.image_id];
                    has_blacklisted |= ScaleDown(image);
                    image.scale_rating = 0;
                }
            }
        }
    } while (has_deleted_images || (blacklist && has_blacklisted));
}

template <class P>
void TextureCache<P>::CheckFeedbackLoop(std::span<const ImageViewInOut> views) {
    if (!Settings::values.barrier_feedback_loops.GetValue()) {
        return;
    }

    if (render_targets_serial == last_feedback_loop_serial &&
        texture_bindings_serial == last_feedback_texture_serial) {
        if (last_feedback_loop_result) {
            runtime.BarrierFeedbackLoop();
        }
        return;
    }

    if (rt_active_mask == 0) {
        last_feedback_loop_serial = render_targets_serial;
        last_feedback_texture_serial = texture_bindings_serial;
        last_feedback_loop_result = false;
        return;
    }
    const u32 depth_bit = 1u << NUM_RT;
    const bool depth_active = (rt_active_mask & depth_bit) != 0;

    const bool requires_barrier = [&] {
        for (const auto& view : views) {
            if (!view.id) {
                continue;
            }

            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view.id == render_targets.color_buffer_ids[i];
                if (is_continue)
                    continue;
            }

            if (depth_active && view.id == render_targets.depth_buffer_id)
                continue;

            const ImageId view_image_id = slot_image_views[view.id].image_id;
            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                if (is_continue)
                    continue;
            }
            if (depth_active && view_image_id == rt_depth_image_id) {
                return true;
            }
        }

        return false;
    }();

    last_feedback_loop_serial = render_targets_serial;
    last_feedback_texture_serial = texture_bindings_serial;
    last_feedback_loop_result = requires_barrier;
    if (requires_barrier) {
        runtime.BarrierFeedbackLoop();
    }
}

template <class P>
typename P::Sampler* TextureCache<P>::GetSampler(u32 index, bool compute) {
    return &slot_samplers[GetSamplerId(index, compute)];
}

template <class P>
SamplerId TextureCache<P>::GetSamplerId(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid sampler index={}", index);
        return NULL_SAMPLER_ID;
    }
    auto const map_index = index | (compute ? Common::SlotId::TAGGED_VALUE : 0);
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        auto const id = FindSampler(descriptor, compute);
        channel_state->sampler_ids.insert_or_assign(map_index, id);
        return id;
    }
    return channel_state->sampler_ids.find(map_index)->second;
}

template <class P>
const typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) const noexcept {
    return slot_samplers[id];
}

template <class P>
typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) noexcept {
    return slot_samplers[id];
}

template <class P>
void TextureCache<P>::SynchronizeDescriptors(bool compute) {
    if (compute) {
        const bool linked_tsc = kepler_compute->launch_description.linked_tsc;
        const u32 tic_limit = kepler_compute->regs.tic.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : kepler_compute->regs.tsc.limit;
        bool bindings_changed = false;
        if (channel_state->compute_sampler_table.Synchronize(kepler_compute->regs.tsc.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->compute_image_table.Synchronize(kepler_compute->regs.tic.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    } else {
        const bool linked_tsc = maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
        const u32 tic_limit = maxwell3d->regs.tex_header.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : maxwell3d->regs.tex_sampler.limit;
        bool bindings_changed = false;
        if (channel_state->graphics_sampler_table.Synchronize(maxwell3d->regs.tex_sampler.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->graphics_image_table.Synchronize(maxwell3d->regs.tex_header.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    }
}

template <class P>
bool TextureCache<P>::RescaleRenderTargets() {
    auto& flags = maxwell3d->dirty.flags;
    u32 scale_rating = 0;
    bool rescaled = false;
    std::array<ImageId, NUM_RT> tmp_color_images{};
    ImageId tmp_depth_image{};
    do {
        flags[Dirty::RenderTargets] = false;

        has_deleted_images = false;
        // Render target control is used on all render targets, so force look ups when this one is
        // up
        const bool force = flags[Dirty::RenderTargetControl];
        flags[Dirty::RenderTargetControl] = false;

        scale_rating = 0;
        bool any_rescaled = false;
        bool can_rescale = true;
        const auto check_rescale = [&](ImageViewId view_id, ImageId& id_save) {
            if (view_id != NULL_IMAGE_VIEW_ID && view_id != ImageViewId{}) {
                const auto& view = slot_image_views[view_id];
                const auto image_id = view.image_id;
                id_save = image_id;
                auto& image = slot_images[image_id];
                can_rescale &= ImageCanRescale(image);
                any_rescaled |= True(image.flags & ImageFlagBits::Rescaled) ||
                                GetFormatType(image.info.format) != SurfaceType::ColorTexture;
                scale_rating = std::max<u32>(scale_rating, image.scale_tick <= frame_tick
                                                               ? image.scale_rating + 1U
                                                               : image.scale_rating);
            } else {
                id_save = CORRUPT_ID;
            }
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            if (flags[Dirty::ColorBuffer0 + index] || force) {
                flags[Dirty::ColorBuffer0 + index] = false;
                BindRenderTarget(&color_buffer_id, FindColorBuffer(index));
            }
            check_rescale(color_buffer_id, tmp_color_images[index]);
        }
        if (flags[Dirty::ZetaBuffer] || force) {
            flags[Dirty::ZetaBuffer] = false;
            BindRenderTarget(&render_targets.depth_buffer_id, FindDepthBuffer());
        }
        check_rescale(render_targets.depth_buffer_id, tmp_depth_image);

        if (can_rescale) {
            rescaled = any_rescaled || scale_rating >= 2;
            const auto scale_up = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleUp(image);
                }
            };
            if (rescaled) {
                for (size_t index = 0; index < NUM_RT; ++index) {
                    scale_up(tmp_color_images[index]);
                }
                scale_up(tmp_depth_image);
                scale_rating = 2;
            }
        } else {
            rescaled = false;
            const auto scale_down = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleDown(image);
                }
            };
            for (size_t index = 0; index < NUM_RT; ++index) {
                scale_down(tmp_color_images[index]);
            }
            scale_down(tmp_depth_image);
            scale_rating = 1;
        }
    } while (has_deleted_images);
    const auto set_rating = [this, scale_rating](ImageId image_id) {
        if (image_id != CORRUPT_ID) {
            Image& image = slot_images[image_id];
            image.scale_rating = scale_rating;
            if (image.scale_tick <= frame_tick) {
                image.scale_tick = frame_tick + 1;
            }
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        set_rating(tmp_color_images[index]);
    }
    set_rating(tmp_depth_image);

    return rescaled;
}

template <class P>
void TextureCache<P>::UpdateRenderTargets(bool is_clear) {
    using namespace VideoCommon::Dirty;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::RenderTargets]) {
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            PrepareImageView(color_buffer_id, true, is_clear && IsFullClear(color_buffer_id));
        }
        const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
        PrepareImageView(depth_buffer_id, true, is_clear && IsFullClear(depth_buffer_id));
        return;
    }

    const VideoCommon::RenderTargets previous_render_targets = render_targets;
    const bool rescaled = RescaleRenderTargets();
    if (is_rescaling != rescaled) {
        flags[Dirty::RescaleViewports] = true;
        flags[Dirty::RescaleScissors] = true;
        is_rescaling = rescaled;
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
        PrepareImageView(color_buffer_id, true, is_clear && IsFullClear(color_buffer_id));
    }
    const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;

    PrepareImageView(depth_buffer_id, true, is_clear && IsFullClear(depth_buffer_id));

    rt_active_mask = 0;
    rt_image_id = {};
    for (size_t i = 0; i < rt_image_id.size(); ++i) {
        if (ImageViewId const view = render_targets.color_buffer_ids[i]; view) {
            rt_active_mask |= 1u << i;
            rt_image_id[i] = slot_image_views[view].image_id;
        }
    }
    if (depth_buffer_id) {
        rt_active_mask |= (1u << NUM_RT);
        rt_depth_image_id = slot_image_views[depth_buffer_id].image_id;
    } else {
        rt_depth_image_id = ImageId{};
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        render_targets.draw_buffers[index] = static_cast<u8>(maxwell3d->regs.rt_control.Map(index));
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    render_targets.size = Extent2D{
        (maxwell3d->regs.surface_clip.width * up_scale) >> down_shift,
        (maxwell3d->regs.surface_clip.height * up_scale) >> down_shift,
    };
    render_targets.is_rescaled = is_rescaling;

    if (render_targets != previous_render_targets) {
        ++render_targets_serial;
    }

    flags[Dirty::DepthBiasGlobal] = true;
}

template <class P>
typename P::Framebuffer* TextureCache<P>::GetFramebuffer() {
    if (last_framebuffer_id && last_framebuffer_serial == render_targets_serial) {
        return &slot_framebuffers[last_framebuffer_id];
    }
    const FramebufferId framebuffer_id = GetFramebufferId(render_targets);
    last_framebuffer_id = framebuffer_id;
    last_framebuffer_serial = render_targets_serial;
    return &slot_framebuffers[framebuffer_id];
}

template <class P>
ImageViewId TextureCache<P>::VisitImageView(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid image view index={}", index);
        return NULL_IMAGE_VIEW_ID;
    }
    auto const map_index = index | (compute ? Common::SlotId::TAGGED_VALUE : 0);
#if SNAPRYU_DIAGNOSTICS
    // TEX_REMAP / TEX_STALE: does the sampled image still match what its GPU address reads?
    const auto check_sampled = [this](ImageViewId view_id) {
        if (!view_id) {
            return;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        if (view.IsBuffer()) {
            return;
        }
        const ImageId sampled_id = view.image_id;
        const ImageBase& image = slot_images[sampled_id];
        AliasTrace::CollectSampled(*gpu_memory, sampled_id.index, image, frame_tick);
        TileTrace::Sampled(sampled_id.index, image, frame_tick);
        if (WriteTrace::Wants(sampled_id.index, image)) {
            // SQUARES_WRITE: the image over the same memory with the newest GPU content.
            WriteTrace::Overlap overlap;
            if (True(image.flags & ImageFlagBits::Registered)) {
                ForEachImageInRegion(image.cpu_addr, image.guest_size_bytes,
                                     [&](ImageId other_id, ImageBase& other) {
                                         if (other_id.index != sampled_id.index) {
                                             WriteTrace::Consider(overlap, other_id.index, other,
                                                                  image, frame_tick);
                                         }
                                     });
            }
            WriteTrace::Sample(sampled_id.index, image, overlap, frame_tick);
        }
        if (True(image.flags & ImageFlagBits::Remapped)) {
            RemapTrace::Add(RemapTrace::RemappedUses);
            const std::optional<DAddr> now_addr = gpu_memory->GpuToCpuAddress(image.gpu_addr);
            if (!now_addr || *now_addr != image.cpu_addr) {
                RemapTrace::Add(RemapTrace::StaleTracking);
                if (RemapTrace::Detail(RemapTrace::StaleTracking)) {
                    LOG_INFO(Render_Vulkan,
                             "TEX_REMAP stale_tracking gpu={:#x} cpu={:#x} now={:#x} size={:#x} "
                             "format={} {}x{}x{} flags={:#x}",
                             image.gpu_addr, image.cpu_addr, now_addr.value_or(0),
                             image.guest_size_bytes, static_cast<u32>(image.info.format),
                             image.info.size.width, image.info.size.height,
                             image.info.size.depth, static_cast<u32>(image.flags));
                }
            }
        }
        if (True(image.flags & (ImageFlagBits::CpuModified | ImageFlagBits::GpuModified))) {
            return;
        }
        RemapTrace::Snapshot* const snapshot = RemapTrace::DueSnapshot(
            sampled_id.index, image.gpu_addr, image.guest_size_bytes, frame_tick);
        if (!snapshot) {
            return;
        }
        const u64 now_hash =
            RemapTrace::HashGuest(*gpu_memory, image.gpu_addr, image.guest_size_bytes);
        if (now_hash == snapshot->hash) {
            snapshot->pending = false;
            return;
        }
        if (!snapshot->pending) {
            snapshot->pending = true;
            RemapTrace::Add(RemapTrace::StalePending);
            return;
        }
        RemapTrace::Add(RemapTrace::StaleConfirmed);
        if (RemapTrace::Detail(RemapTrace::StaleConfirmed)) {
            LOG_INFO(Render_Vulkan,
                     "TEX_STALE confirmed gpu={:#x} cpu={:#x} size={:#x} format={} {}x{}x{} "
                     "levels={} layers={} flags={:#x} age_frames={}",
                     image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                     static_cast<u32>(image.info.format), image.info.size.width,
                     image.info.size.height, image.info.size.depth, image.info.resources.levels,
                     image.info.resources.layers, static_cast<u32>(image.flags),
                     frame_tick - snapshot->upload_tick);
        }
        snapshot->hash = now_hash;
        snapshot->pending = false;
    };
    // TIC_TRACE (b70): the TIC slot each tile-format image is sampled through, and every new
    // entry read at a slot that ever gave one (tic_trace.h).
    const auto note_tic = [this, &table, index, compute](ImageViewId view_id,
                                                         const TICEntry& entry, bool is_new) {
        bool tile = false;
        u32 image_index = TicTrace::NO_IMAGE;
        GPUVAddr image_gpu = 0;
        if (view_id && view_id != NULL_IMAGE_VIEW_ID) {
            const ImageViewBase& view = slot_image_views[view_id];
            if (!view.IsBuffer()) {
                const ImageBase& image = slot_images[view.image_id];
                tile = TileTrace::Tracks(image);
                image_index = view.image_id.index;
                image_gpu = image.gpu_addr;
            }
        }
        TicTrace::Note(*gpu_memory, table.current_gpu_addr, table.current_limit, index, compute,
                       entry.raw, is_new, tile, image_index, image_gpu, frame_tick);
    };
#endif
    // Is new (on the tegra engine side)?
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        if (IsValidEntry(*gpu_memory, descriptor)) {
            // Is new (registered view) on the texture cache side?
            const auto [pair, is_new_tc] = channel_state->image_views.try_emplace(descriptor);
            if (is_new_tc) {
                const u32 failed_before = FailedImageCount();
                pair->second = CreateImageView(descriptor);
                if (pair->second == NULL_IMAGE_VIEW_ID && FailedImageCount() != failed_before) {
                    // Its image did not fit: not kept, so the descriptor's next read (after
                    // TickFrame collected and invalidated the table) makes it again.
                    channel_state->image_views.erase(pair);
                    channel_state->image_view_ids.insert_or_assign(map_index, NULL_IMAGE_VIEW_ID);
                    return NULL_IMAGE_VIEW_ID;
                }
            }
            PrepareImageView(pair->second, false, false);
#if SNAPRYU_DIAGNOSTICS
            check_sampled(pair->second);
            note_tic(pair->second, descriptor, true);
#endif
            channel_state->image_view_ids.insert_or_assign(map_index, pair->second);
            return pair->second;
        }
#if SNAPRYU_DIAGNOSTICS
        note_tic(NULL_IMAGE_VIEW_ID, descriptor, true);
#endif
        channel_state->image_view_ids.insert_or_assign(map_index, NULL_IMAGE_VIEW_ID);
        return NULL_IMAGE_VIEW_ID;
    }
    auto const it = channel_state->image_view_ids.find(map_index);
    if (it->second != NULL_IMAGE_VIEW_ID)
        PrepareImageView(it->second, false, false);
#if SNAPRYU_DIAGNOSTICS
    check_sampled(it->second);
    note_tic(it->second, descriptor, false);
#endif
    return it->second;
}

template <class P>
FramebufferId TextureCache<P>::GetFramebufferId(const RenderTargets& key) {
    const auto [pair, is_new] = framebuffers.try_emplace(key);
    FramebufferId& framebuffer_id = pair->second;
    if (!is_new) {
        return framebuffer_id;
    }
    std::array<ImageView*, NUM_RT> color_buffers;
    std::ranges::transform(key.color_buffer_ids, color_buffers.begin(), [this](ImageViewId id) {
        return id ? &slot_image_views[id] : nullptr;
    });
    ImageView* const depth_buffer = key.depth_buffer_id ? &slot_image_views[key.depth_buffer_id] : nullptr;
    runtime.FlushDeferredClear();
    framebuffer_id = slot_framebuffers.insert(runtime, color_buffers, depth_buffer, key);
    return framebuffer_id;
}

template <class P>
void TextureCache<P>::WriteMemory(DAddr cpu_addr, size_t size) {
#if SNAPRYU_DIAGNOSTICS
    // TILE_TRACE (b63): the images this write marks CpuModified. b64: with the NCE store that
    // caused it (fault address, pc, instruction) when it came from an NCE page fault.
    ForEachImageInRegion(cpu_addr, size, [this, cpu_addr, size](ImageId image_id, Image& image) {
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            TileTrace::CpuWrite(image_id.index, image, frame_tick, cpu_addr, size);
            GpuLossTrace::Marked(image_id.index, image, cpu_addr, size, frame_tick);
        }
    });
#endif
    ForEachImageInRegion(cpu_addr, size, [this, cpu_addr, size](ImageId image_id, Image& image) {
        BumpImageMemoryGen(image_id, MemoryGenCause::CpuWrite);
        if (True(image.flags & ImageFlagBits::SparseLayers) &&
            True(image.flags & ImageFlagBits::Tracked) &&
            False(image.flags & ImageFlagBits::Sparse)) {
            // Only the written layers stop being tracked: writes to the others must be seen too.
            MarkLayersWritten(image, cpu_addr, size);
            return;
        }
        if (True(image.flags & ImageFlagBits::CpuModified)) {
            return;
        }
        image.flags |= ImageFlagBits::CpuModified;
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
    });
}

template <class P>
void TextureCache<P>::MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size) {
    if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty()) {
        return; // all of it is dirty already
    }
    const u32 layers = static_cast<u32>(image.info.resources.layers);
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        image.flags |= ImageFlagBits::CpuModified;
        image.dirty_layers.assign(Common::DivCeil(layers, 64U), 0);
    }
    // Whole 4 KiB pages: a page shared by two layers is write-protected until neither tracks it.
    constexpr DAddr page = 4096;
    const DAddr page_begin = cpu_addr & ~(page - 1);
    const DAddr page_end = (cpu_addr + size + page - 1) & ~(page - 1);
    const DAddr begin = (std::max<DAddr>)(page_begin, image.cpu_addr) - image.cpu_addr;
    const DAddr end = (std::min<DAddr>)(page_end, image.cpu_addr + image.guest_size_bytes) -
                      image.cpu_addr;
    const u32 stride = image.info.layer_stride;
    if (end <= begin || stride == 0) {
        return;
    }
    const u32 last = (std::min)(static_cast<u32>((end - 1) / stride), layers - 1);
    for (u32 layer = static_cast<u32>(begin / stride); layer <= last; ++layer) {
        u64& word = image.dirty_layers[layer / 64];
        const u64 bit = u64{1} << (layer % 64);
        if ((word & bit) == 0) {
            word |= bit;
            UpdateLayerCachedCount(image, layer, -1);
        }
    }
}

template <class P>
void TextureCache<P>::UpdateLayerCachedCount(const ImageBase& image, u32 layer, int delta) {
    const u64 stride = image.info.layer_stride;
    const u64 offset = u64{layer} * stride;
    if (image.cpu_addr >= ~(1ULL << 40) || offset >= image.guest_size_bytes) {
        return;
    }
    device_memory.UpdatePagesCachedCount(image.cpu_addr + offset,
                                         (std::min)(stride, image.guest_size_bytes - offset), delta);
}

template <class P>
void TextureCache<P>::RefreshSparseLayers(Image& image) {
    if constexpr (requires { &Image::BindLayers; }) {
        // The layers written since the last upload, or, for a new image, every layer any of whose
        // blocks has been written (Lichii).
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        const u64 stride = image.info.layer_stride;
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            const bool written =
                image.dirty_layers.empty()
                    ? !Tegra::Nx2SparseUnwritten(image.gpu_addr + layer * stride, stride)
                    : ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) != 0;
            if (written) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        const std::vector<u32> bound =
            layers.empty() ? std::vector<u32>{} : BindSparseLayers(image, layers);
        if (bound.empty()) {
            runtime.TransitionImageLayout(image);
            return;
        }
        UploadLayers(image, bound);
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::RefreshSparseTiles(Image& image) {
    if constexpr (requires { &Image::BindTiles; }) {
        // The tiles the game maps there (or, before it maps any, the blocks written).
        const std::vector<std::pair<u64, u64>> ranges =
            Tegra::Nx2SparseDataRanges(image.gpu_addr, image.guest_size_bytes);
        const std::vector<LevelRect> rects =
            ranges.empty() ? std::vector<LevelRect>{}
                           : SparseTileRects(image.info, ranges, image.SparseTileWidth(),
                                             image.SparseTileHeight(), image.SparseTailLevel());
        if (rects.empty() || !BindSparseTiles(image, rects)) {
            runtime.TransitionImageLayout(image);
            return;
        }
        // In batches of up to 64 MiB of staging (at least one rectangle).
        constexpr size_t batch_bytes = 64_MiB;
        size_t first = 0;
        while (first < rects.size()) {
            size_t end = first + 1;
            size_t bytes = UnswizzledRectsBytes(image.info, std::span{rects}.subspan(first, 1));
            while (end < rects.size()) {
                const size_t next =
                    UnswizzledRectsBytes(image.info, std::span{rects}.subspan(end, 1));
                if (bytes + next > batch_bytes) {
                    break;
                }
                bytes += next;
                ++end;
            }
            const std::span<const LevelRect> batch = std::span{rects}.subspan(first, end - first);
            bytes = UnswizzledRectsBytes(image.info, batch);
            auto staging = runtime.UploadStagingBuffer(bytes);
            const std::vector<BufferImageCopy> copies = UnswizzleImageRects(
                *gpu_memory, image.gpu_addr, image.info, batch, staging.mapped_span);
            image.UploadMemory(staging, copies);
            first = end;
        }
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
bool TextureCache<P>::BindSparseTiles(Image& image, std::span<const LevelRect> rects) {
    if constexpr (requires { &Image::BindTiles; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        const bool bound = image.BindTiles(rects);
        // RegisterImage counts what an image has bound by then; later binds are added here.
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return bound;
    } else {
        return false;
    }
}

template <class P>
std::vector<u32> TextureCache<P>::BindSparseLayers(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Image::BindLayers; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        std::vector<u32> bound = image.BindLayers(layers);
        // RegisterImage counts what an image has bound by then; later binds are added here.
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return bound;
    } else {
        return {};
    }
}

template <class P>
void TextureCache<P>::UploadLayers(Image& image, std::span<const u32> layers) {
    ImageInfo layer_info = image.info;
    layer_info.resources.layers = 1;
    const size_t layer_size = CalculateUnswizzledSizeBytes(layer_info);
    // In batches of up to 64 MiB of staging (at least one layer): up to 768 MiB of layers get
    // bound at once, and host memory is short when they are.
    constexpr size_t batch_bytes = 64_MiB;
    const size_t per_batch = (std::max<size_t>)(1, batch_bytes / (std::max<size_t>)(layer_size, 1));
    for (size_t first = 0; first < layers.size(); first += per_batch) {
        const size_t count = (std::min)(per_batch, layers.size() - first);
        auto staging = runtime.UploadStagingBuffer(layer_size * count);
        std::vector<BufferImageCopy> copies;
        for (size_t i = 0; i < count; ++i) {
            const u32 layer = layers[first + i];
            const GPUVAddr layer_addr = image.gpu_addr + u64{layer} * image.info.layer_stride;
            Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>
                swizzle_data(*gpu_memory, layer_addr, image.info.layer_stride,
                             &swizzle_data_buffer);
            const auto layer_copies =
                UnswizzleImage(*gpu_memory, layer_addr, layer_info, swizzle_data,
                               staging.mapped_span.subspan(i * layer_size, layer_size));
            for (BufferImageCopy copy : layer_copies) {
                copy.buffer_offset += i * layer_size;
                copy.image_subresource.base_layer = static_cast<s32>(layer);
                copies.push_back(copy);
            }
        }
        image.UploadMemory(staging, copies);
    }
}

template <class P>
bool TextureCache<P>::UploadInChunks(Image& image) {
    // A 341 MiB texture took a 384 MiB staging buffer next to its own 341 MiB on a unified-memory
    // GPU, and that pair is what no longer fit when Mario Kart World loads its world map.
    static constexpr size_t CHUNK_BYTES = 64_MiB;
    const ImageInfo& info = image.info;
    const size_t map_size = MapSizeBytes(image);
    if (map_size <= CHUNK_BYTES || info.type != ImageType::e2D || info.num_samples != 1 ||
        info.size.depth != 1 || True(image.flags & ImageFlagBits::Converted) ||
        True(image.flags & ImageFlagBits::AcceleratedUpload) ||
        True(image.flags & ImageFlagBits::Unbacked) ||
        GetFormatType(info.format) != SurfaceType::ColorTexture) {
        return false;
    }
    std::unique_ptr<u8[]> linear{new u8[map_size]};
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    const auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, info, swizzle_data,
                                       std::span<u8>(linear.get(), map_size));
    const u32 block_bytes = VideoCore::Surface::BytesPerBlock(info.format);
    const u32 tile_width = VideoCore::Surface::DefaultBlockWidth(info.format);
    const u32 tile_height = VideoCore::Surface::DefaultBlockHeight(info.format);
    struct Piece {
        size_t source;
        size_t bytes;
        BufferImageCopy copy;
    };
    std::vector<Piece> pieces;
    for (const BufferImageCopy& level : copies) {
        // UnswizzleImage writes each level as its layers one after another, each layer rows of
        // blocks buffer_row_length texels wide.
        const size_t row_bytes = size_t{level.buffer_row_length / tile_width} * block_bytes;
        const u32 block_rows = level.buffer_image_height / tile_height;
        const size_t layer_bytes = row_bytes * block_rows;
        if (row_bytes == 0 || block_rows == 0) {
            continue;
        }
        const u32 rows_per_piece = static_cast<u32>(
            std::clamp<size_t>(CHUNK_BYTES / row_bytes, 1, block_rows));
        for (s32 layer = 0; layer < level.image_subresource.num_layers; ++layer) {
            for (u32 row = 0; row < block_rows; row += rows_per_piece) {
                const u32 rows = (std::min)(rows_per_piece, block_rows - row);
                const u32 y = row * tile_height;
                if (y >= level.image_extent.height) {
                    break;
                }
                BufferImageCopy piece = level;
                piece.buffer_size = rows * row_bytes;
                piece.buffer_image_height = rows * tile_height;
                piece.image_subresource.base_layer = level.image_subresource.base_layer + layer;
                piece.image_subresource.num_layers = 1;
                piece.image_offset.y = level.image_offset.y + static_cast<s32>(y);
                piece.image_extent.height = (std::min)(rows * tile_height,
                                                       level.image_extent.height - y);
                pieces.push_back(Piece{
                    .source = level.buffer_offset + size_t{static_cast<u32>(layer)} * layer_bytes +
                              size_t{row} * row_bytes,
                    .bytes = piece.buffer_size,
                    .copy = piece,
                });
            }
        }
    }
    std::vector<BufferImageCopy> batch;
    for (size_t first = 0; first < pieces.size();) {
        size_t bytes = 0;
        size_t end = first;
        while (end < pieces.size() && (end == first || bytes + pieces[end].bytes <= CHUNK_BYTES)) {
            bytes += pieces[end].bytes;
            ++end;
        }
        auto staging = runtime.UploadStagingBuffer(bytes);
        batch.clear();
        size_t offset = 0;
        for (size_t i = first; i < end; ++i) {
            std::memcpy(staging.mapped_span.data() + offset, linear.get() + pieces[i].source,
                        pieces[i].bytes);
            BufferImageCopy copy = pieces[i].copy;
            copy.buffer_offset = offset;
            batch.push_back(copy);
            offset += pieces[i].bytes;
        }
        image.UploadMemory(staging, batch);
        first = end;
    }
    return true;
}

template <class P>
u64 TextureCache<P>::ImageMemoryBytes(const Image& image) const {
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // No device memory but what BindLayers gave a SparseLayers image: at its full size (GBs),
        // deleting it would look to the collector like freeing that much.
        if constexpr (requires { image.SparseBoundBytes(); }) {
            return image.SparseBoundBytes();
        }
        return 0;
    }
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    return Common::AlignUp(tentative_size, 1024);
}

template <class P>
bool TextureCache<P>::IsDownloadable(const ImageBase& image) const noexcept {
    if (!image.IsSafeGpuCopy() || True(image.flags & ImageFlagBits::Unbacked)) {
        return false;
    }
    if (image.info.num_samples == 1) {
        return true;
    }
    if constexpr (P::HAS_MSAA_DOWNLOADS) {
        return runtime.CanDownloadMsaa(image.info);
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::DownloadMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> images;
    ForEachImageInRegion(cpu_addr, size, [this, &images](ImageId image_id, ImageBase& image) {
        if (!IsDownloadable(image)) {
            return;
        }
        if (s57_enabled && True(image.flags & ImageFlagBits::GpuModified)) {
            S57NoteRead(image);   // s57c: the CPU reads this GPU result
        }
        image.flags &= ~ImageFlagBits::GpuModified;
        images.push_back(image_id);
    });
    if (images.empty()) {
        return;
    }
    std::ranges::sort(images, [this](ImageId lhs, ImageId rhs) {
        return slot_images[lhs].modification_tick < slot_images[rhs].modification_tick;
    });
    for (const ImageId image_id : images) {
        Image& image = slot_images[image_id];
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
        image.DownloadMemory(map, copies);
        runtime.Finish();
        SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span,
                     swizzle_data_buffer);
        BumpImageMemoryGen(image_id, MemoryGenCause::Download);
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::Download, 0, 0, 0);
#endif
    }
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> TextureCache<P>::GetFlushArea(DAddr cpu_addr,
                                                                               u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        if (!area) {
            area.emplace();
            area->start_address = cpu_addr;
            area->end_address = cpu_addr + size;
            area->preemtive = true;
        }
        area->start_address = (std::min)(area->start_address, image.cpu_addr);
        area->end_address = (std::max)(area->end_address, image.cpu_addr_end);
        for (auto image_view_id : image.image_view_ids) {
            auto& image_view = slot_image_views[image_view_id];
            image_view.flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        area->preemtive &= image.info.forced_flushed;
        image.info.forced_flushed = true;
    });
    return area;
}

template <class P>
void TextureCache<P>::UnmapMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(id.index, image, frame_tick, TileTrace::Kind::UnmapDelete,
                        static_cast<u32>(size), 0, cpu_addr);
        GpuLossTrace::Dropped(id.index, image, GpuLossTrace::What::UnmapDrop, frame_tick);
#endif
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, id);
        }
        UnregisterImage(id);
        DeleteImage(id);
    }
}

template <class P>
void TextureCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegionGPU(as_id, gpu_addr, size,
                            [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        BumpImageMemoryGen(id, MemoryGenCause::GpuUnmap);
        Image& image = slot_images[id];
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(id.index, image, frame_tick, TileTrace::Kind::Remapped,
                        static_cast<u32>(size), 0, gpu_addr);
        RemapTrace::Add(RemapTrace::RemapImages);
        if (True(image.flags & ImageFlagBits::GpuModified)) {
            RemapTrace::Add(RemapTrace::RemapGpuImages);
            const bool preserve =
                RemapTrace::GetExperiment() == RemapTrace::Experiment::Preserve;
            if (RemapTrace::Detail(RemapTrace::RemapGpuImages)) {
                LOG_INFO(Render_Vulkan,
                         "TEX_REMAP gpu_image gpu={:#x} size={:#x} format={} {}x{}x{} "
                         "levels={} layers={} flags={:#x} range_gpu={:#x} range_size={:#x} "
                         "preserve={}",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.size.depth,
                         image.info.resources.levels, image.info.resources.layers,
                         static_cast<u32>(image.flags), gpu_addr, size, preserve);
            }
            if (preserve) {
                continue;
            }
        }
#endif
        if (False(image.flags & ImageFlagBits::CpuModified)) {
#if SNAPRYU_DIAGNOSTICS
            GpuLossTrace::Marked(id.index, image, gpu_addr, size, frame_tick,
                                 GpuLossTrace::Source::Remap);
#endif
            image.flags |= ImageFlagBits::CpuModified;
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
        }
        if (True(image.flags & ImageFlagBits::Remapped)) {
            continue;
        }
        image.flags |= ImageFlagBits::Remapped;
    }
}

template <class P>
bool TextureCache<P>::BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                                const Tegra::Engines::Fermi2D::Surface& src,
                                const Tegra::Engines::Fermi2D::Config& copy) {
    const auto result = GetBlitImages(dst, src, copy);
    if (!result) {
        return false;
    }
    const BlitImages images = *result;
    const ImageId dst_id = images.dst_id;
    const ImageId src_id = images.src_id;

    PrepareImage(src_id, false, false);
#if SNAPRYU_DIAGNOSTICS
    std::optional<WriteTrace::WriterScope> blit_writer{std::in_place, WriteTrace::Writer::Blit};
#endif
    PrepareImage(dst_id, true, false);
#if SNAPRYU_DIAGNOSTICS
    blit_writer.reset();
#endif

    Image& dst_image = slot_images[dst_id];
    Image& src_image = slot_images[src_id];
    bool is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
    bool is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);

    const bool is_resolve = src_image.info.num_samples != 1 && dst_image.info.num_samples == 1;
    if (is_src_rescaled != is_dst_rescaled) {
        if (ImageCanRescale(src_image)) {
            ScaleUp(src_image);
            is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
            if (is_resolve) {
                dst_image.info.rescaleable = true;
                for (const auto& alias : dst_image.aliased_images) {
                    Image& other_image = slot_images[alias.id];
                    other_image.info.rescaleable = true;
                }
            }
        }
        if (ImageCanRescale(dst_image)) {
            ScaleUp(dst_image);
            is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
        }
    }
    if (is_resolve && (is_src_rescaled != is_dst_rescaled)) {
        // A resolve requires both images to be the same dimensions. Resize down if needed.
        ScaleDown(src_image);
        ScaleDown(dst_image);
        is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
        is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
    }
    const auto& resolution = Settings::values.resolution_info;
    const auto scale_region = [&](Region2D& region) {
        region.start.x = resolution.ScaleUp(region.start.x);
        region.start.y = resolution.ScaleUp(region.start.y);
        region.end.x = resolution.ScaleUp(region.end.x);
        region.end.y = resolution.ScaleUp(region.end.y);
    };

    // TODO: Deduplicate
    const std::optional src_base = src_image.TryFindBase(src.Address());
    const SubresourceRange src_range{.base = src_base.value(), .extent = {1, 1}};
    const ImageViewInfo src_view_info(ImageViewType::e2D, images.src_format, src_range);
    const auto [src_framebuffer_id, src_view_id] = RenderTargetFromImage(src_id, src_view_info);
    const auto [src_samples_x, src_samples_y] = SamplesLog2(src_image.info.num_samples);
    Region2D src_region{
        Offset2D{.x = copy.src_x0 >> src_samples_x, .y = copy.src_y0 >> src_samples_y},
        Offset2D{.x = copy.src_x1 >> src_samples_x, .y = copy.src_y1 >> src_samples_y},
    };
    if (is_src_rescaled) {
        scale_region(src_region);
    }

    const std::optional dst_base = dst_image.TryFindBase(dst.Address());
    const SubresourceRange dst_range{.base = dst_base.value(), .extent = {1, 1}};
    const ImageViewInfo dst_view_info(ImageViewType::e2D, images.dst_format, dst_range);
    const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
    const auto [dst_samples_x, dst_samples_y] = SamplesLog2(dst_image.info.num_samples);
    Region2D dst_region{
        Offset2D{.x = copy.dst_x0 >> dst_samples_x, .y = copy.dst_y0 >> dst_samples_y},
        Offset2D{.x = copy.dst_x1 >> dst_samples_x, .y = copy.dst_y1 >> dst_samples_y},
    };
    if (is_dst_rescaled) {
        scale_region(dst_region);
    }

    // Always call this after src_framebuffer_id was queried, as the address might be invalidated.
    Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
    if constexpr (FRAMEBUFFER_BLITS) {
        // OpenGL blits from framebuffers, not images
        Framebuffer* const src_framebuffer = &slot_framebuffers[src_framebuffer_id];
        runtime.BlitFramebuffer(dst_framebuffer, src_framebuffer, dst_region, src_region,
                                copy.filter, copy.operation);
    } else {
        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        runtime.BlitImage(dst_framebuffer, dst_view, src_view, dst_region, src_region, copy.filter,
                          copy.operation);
    }
    return true;
}

template <class P>
std::pair<typename P::ImageView*, bool> TextureCache<P>::TryFindFramebufferImageView(
    const Tegra::FramebufferConfig& config, DAddr cpu_addr) {
    // TODO: Properly implement this
    const auto it = page_table.find(cpu_addr >> YUZU_PAGEBITS);
    if (it == page_table.end()) {
        return {};
    }
    const auto& image_map_ids = it->second;
    boost::container::small_vector<ImageId, 4> valid_image_ids;
    for (const ImageMapId map_id : image_map_ids) {
        const ImageMapView& map = slot_map_views[map_id];
        const ImageBase& image = slot_images[map.image_id];
        if (image.cpu_addr != cpu_addr) {
            continue;
        }
        if (image.image_view_ids.empty()) {
            continue;
        }
        valid_image_ids.push_back(map.image_id);
    }

    const auto view_format = [&]() {
        switch (config.pixel_format) {
        case Service::android::PixelFormat::Rgb565:
            return PixelFormat::R5G6B5_UNORM;
        case Service::android::PixelFormat::Bgra8888:
            return PixelFormat::B8G8R8A8_UNORM;
        default:
            return PixelFormat::A8B8G8R8_UNORM;
        }
    }();

    const auto GetImageViewForFramebuffer = [&](ImageId image_id) {
        ImageViewInfo info{ImageViewType::e2D, view_format};
        if (config.blending == Tegra::BlendMode::Opaque) {
            info.x_source = static_cast<u8>(SwizzleSource::R);
            info.y_source = static_cast<u8>(SwizzleSource::G);
            info.z_source = static_cast<u8>(SwizzleSource::B);
            info.w_source = static_cast<u8>(SwizzleSource::OneFloat);
        }
        return std::make_pair(&slot_image_views[FindOrEmplaceImageView(image_id, info)],
                              slot_images[image_id].IsRescaled());
    };

    if (valid_image_ids.size() == 1) [[likely]] {
        return GetImageViewForFramebuffer(valid_image_ids.front());
    }

    if (valid_image_ids.size() > 0) [[unlikely]] {
        auto most_recent = std::ranges::max_element(valid_image_ids, [&](auto a, auto b) {
            return slot_images[a].modification_tick < slot_images[b].modification_tick;
        });
        return GetImageViewForFramebuffer(*most_recent);
    }

    return {};
}

template <class P>
bool TextureCache<P>::HasUncommittedFlushes() const noexcept {
    // s57: pending eager candidates make the next fence a real one (CommitAsyncFlushes queues them)
    return !uncommitted_downloads.empty() || !s57_candidates.empty();
}

template <class P>
bool TextureCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return !committed_downloads.empty() && !committed_downloads.front().empty();
}

template <class P>
void TextureCache<P>::CommitAsyncFlushes() {
    s57_commit_eager = false;
    if (!s57_candidates.empty()) {
        if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
            S57QueueEager();   // s57: eager write-backs join this batch
        } else {
            s57_candidates.clear();
        }
    }
    // This is intentionally passing the value by copy
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        auto& download_ids = uncommitted_downloads;
        if (download_ids.empty()) {
            committed_downloads.emplace_back(std::move(uncommitted_downloads));
            uncommitted_downloads.clear();
            async_buffers.emplace_back(std::move(uncommitted_async_buffers));
            uncommitted_async_buffers.clear();
            return;
        }
        size_t total_size_bytes = 0;
        size_t last_async_buffer_id = uncommitted_async_buffers.size();
        bool any_none_dma = false;
        for (PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                // The image was deleted or its memory changed after BindRenderTarget queued this
                // download (see image_memory_gens): leave it out; PopAsyncFlushes skips it.
                // s57: eager write-backs only drop on a hard change (S57EagerStale)
                if (download_info.s57_eager
                        ? S57EagerStale(download_info)
                        : download_info.memory_gen != ImageMemoryGen(download_info.object_id)) {
                    download_info.staging_size = 0;
#if SNAPRYU_DIAGNOSTICS
                    NoteAsyncDrop("commit", download_info);
#endif
                    continue;
                }
                download_info.staging_size =
                    Common::AlignUp(slot_images[download_info.object_id].unswizzled_size_bytes, 64);
                total_size_bytes += download_info.staging_size;
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
            }
        }

        if (any_none_dma) {
            auto download_map = runtime.DownloadStagingBuffer(total_size_bytes, true);
            for (const PendingDownload& download_info : download_ids) {
                if (download_info.is_swizzle && download_info.staging_size != 0) {
                    Image& image = slot_images[download_info.object_id];
                    const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
                    image.DownloadMemory(download_map, copies);
                    download_map.offset += download_info.staging_size;
                }
            }
            uncommitted_async_buffers.emplace_back(download_map);
        }

        async_buffers.emplace_back(std::move(uncommitted_async_buffers));
        uncommitted_async_buffers.clear();
    }
    committed_downloads.emplace_back(std::move(uncommitted_downloads));
    uncommitted_downloads.clear();
}

template <class P>
void TextureCache<P>::PopAsyncFlushes() {
    if (committed_downloads.empty()) {
        return;
    }
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            async_buffers.pop_front();
            return;
        }
        auto download_map = std::move(async_buffers.front());
        for (size_t i = download_ids.size(); i > 0; i--) {
            auto& download_info = download_ids[i - 1];
            if (download_info.is_swizzle && download_info.staging_size == 0) {
                continue;
            }
            auto& download_buffer = download_map[download_info.async_buffer_id];
            if (download_info.is_swizzle) {
                download_buffer.offset -= download_info.staging_size;
                // The image's memory changed after the download was queued: the CPU wrote it
                // (WriteMemory runs on the writing thread before the store lands), a synchronous
                // download wrote newer content, its GPU mapping changed, or the slot holds another
                // image now. This older content would overwrite that memory.
                if (download_info.s57_eager
                        ? S57EagerStale(download_info)
                        : download_info.memory_gen != ImageMemoryGen(download_info.object_id)) {
#if SNAPRYU_DIAGNOSTICS
                    NoteAsyncDrop("pop", download_info);
#endif
                    continue;
                }
#if SNAPRYU_DIAGNOSTICS
                Common::NceReadGuard::pops_written.fetch_add(1, std::memory_order_relaxed);
#endif
                const ImageBase& image = slot_images[download_info.object_id];
                const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span, swizzle_data_buffer);
                if (download_info.s57_eager) {
                    ++s57_stats.landed;
                    s57_stats.landed_bytes += image.guest_size_bytes;
                }
            } else {
                const BufferDownload& buffer_info = slot_buffer_downloads[download_info.object_id];
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                gpu_memory->WriteBlockUnsafe(buffer_info.address, download_span.data(),
                                             buffer_info.size);
                slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        for (auto& download_buffer : download_map) {
            async_buffers_death_ring.emplace_back(download_buffer);
        }
        committed_downloads.pop_front();
        async_buffers.pop_front();
#if SNAPRYU_DIAGNOSTICS
        Common::NceReadGuard::MaybeLogAsync();
#endif
    } else {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            return;
        }
        size_t total_size_bytes = 0;
        for (const PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes += slot_images[download_info.object_id].unswizzled_size_bytes;
            }
        }
        auto download_map = runtime.DownloadStagingBuffer(total_size_bytes);
        const size_t original_offset = download_map.offset;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = slot_images[download_info.object_id];
            const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
            image.DownloadMemory(download_map, copies);
            download_map.offset += image.unswizzled_size_bytes;
        }
        // Wait for downloads to finish
        runtime.Finish();
        download_map.offset = original_offset;
        std::span<u8> download_span = download_map.mapped_span;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            const ImageBase& image = slot_images[download_info.object_id];
            const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
            SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span, swizzle_data_buffer);
            download_map.offset += image.unswizzled_size_bytes;
            download_span = download_span.subspan(image.unswizzled_size_bytes);
        }
        committed_downloads.pop_front();
    }
}

template <class P>
ImageId TextureCache<P>::DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload) {
    const ImageInfo dst_info(operand);
    const ImageId dst_id = FindDMAImage(dst_info, operand.address);
    if (!dst_id) {
        return NULL_IMAGE_ID;
    }
    auto& image = slot_images[dst_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        // No need to waste time on an image that's synced with guest
        return NULL_IMAGE_ID;
    }
    if (image.info.type == ImageType::e3D) {
        // Don't accelerate 3D images.
        return NULL_IMAGE_ID;
    }
    if (!is_upload && !image.info.dma_downloaded) {
        // Force a full sync.
        image.info.dma_downloaded = true;
        return NULL_IMAGE_ID;
    }
    const auto base = image.TryFindBase(operand.address);
    if (!base) {
        return NULL_IMAGE_ID;
    }
    return dst_id;
}

template <class P>
bool TextureCache<P>::IsRescaling() const noexcept {
    return is_rescaling;
}

template <class P>
bool TextureCache<P>::IsRescaling(const ImageViewBase& image_view) const noexcept {
    if (image_view.type == ImageViewType::Buffer) {
        return false;
    }
    const ImageBase& image = slot_images[image_view.image_id];
    return True(image.flags & ImageFlagBits::Rescaled);
}

template <class P>
bool TextureCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    bool is_modified = false;
    ForEachImageInRegion(addr, size, [&is_modified](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return false;
        }
        is_modified = true;
        return true;
    });
    return is_modified;
}

template <class P>
std::pair<typename TextureCache<P>::Image*, BufferImageCopy> TextureCache<P>::DmaBufferImageCopy(
    const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
    const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image) {
    const auto [level, base] = PrepareDmaImage(image_id, image_operand.address, modifies_image);
    auto* image = &slot_images[image_id];
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    const u32 bpp = VideoCore::Surface::BytesPerBlock(image->info.format);
    const auto convert = [old_bpp = image_operand.bytes_per_pixel, bpp](u32 value) {
        return (old_bpp * value) / bpp;
    };
    const u32 base_x = convert(image_operand.params.origin.x.Value());
    const u32 base_y = image_operand.params.origin.y.Value();
    const u32 length_x = convert(copy_info.length_x);
    const u32 length_y = copy_info.length_y;

    const BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = buffer_size,
        .buffer_row_length = convert(buffer_operand.pitch),
        .buffer_image_height = buffer_operand.height,
        .image_subresource =
            {
                .base_level = static_cast<s32>(level),
                .base_layer = static_cast<s32>(base),
                .num_layers = 1,
            },
        .image_offset =
            {
                .x = static_cast<s32>(base_x),
                .y = static_cast<s32>(base_y),
                .z = 0,
            },
        .image_extent =
            {
                .width = length_x,
                .height = length_y,
                .depth = 1,
            },
    };
    return {image, copy};
}

template <class P>
void TextureCache<P>::DownloadImageIntoBuffer(typename TextureCache<P>::Image* image,
                                              typename TextureCache<P>::BufferType buffer,
                                              size_t buffer_offset,
                                              std::span<const VideoCommon::BufferImageCopy> copies,
                                              GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const BufferDownload new_buffer_download{address, size};
        auto slot = slot_buffer_downloads.insert(new_buffer_download);
        const PendingDownload new_download{false, uncommitted_async_buffers.size(), slot, 0, 0};
        uncommitted_downloads.emplace_back(new_download);
        auto download_map = runtime.DownloadStagingBuffer(size, true);
        uncommitted_async_buffers.emplace_back(download_map);
        std::array buffers{
            buffer,
            download_map.buffer,
        };
        std::array<size_t, 2> buffer_offsets{
            buffer_offset,
            download_map.offset,
        };
        image->DownloadMemory(buffers, buffer_offsets, copies);
    } else {
        image->DownloadMemory(buffer, buffer_offset, copies);
    }
}

template <class P>
void TextureCache<P>::RefreshContents(Image& image, ImageId image_id) {
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        // Only upload modified images
        return;
    }
    if (True(image.flags & ImageFlagBits::SparseLayers)) {
        image.flags &= ~ImageFlagBits::CpuModified;
        if (False(image.flags & ImageFlagBits::Tracked)) {
            // New, or untracked by an unmap or a remap: all of it may have changed (TrackImage
            // clears the dirty layers).
            TrackImage(image, image_id);
        } else {
            // The layers WriteMemory stopped tracking are tracked again before they are read.
            for (u32 layer = 0; layer < image.dirty_layers.size() * 64; ++layer) {
                if ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) {
                    UpdateLayerCachedCount(image, layer, 1);
                }
            }
        }
        RefreshSparseLayers(image);
        return;
    }
    if (True(image.flags & ImageFlagBits::SparseTiles)) {
        // Written somewhere (WriteMemory untracked all of it): tracked again before the mapped
        // tiles are read.
        image.flags &= ~ImageFlagBits::CpuModified;
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, image_id);
        }
        RefreshSparseTiles(image);
        return;
    }
    // s57b/s57c: the GPU's result lands in guest memory before this CPU-triggered re-upload of guest memory (any GPU-modified
    // image, not only one with a pending eager write-back: a neighbour store on a shared page must not replace GPU texels)
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        if (s57_enabled && True(image.flags & ImageFlagBits::GpuModified) && IsDownloadable(image)) {
            if (!S57HasPendingWriteBack(image_id)) {
                ++s57_stats.landed_early_other;
            }
            S57LandEarly(image, image_id);
        }
    }

    image.flags &= ~ImageFlagBits::CpuModified;
#if SNAPRYU_DIAGNOSTICS
    // TILE_TRACE (b63): does this upload replace GPU-made content?
    const bool tile_gpu_before = True(image.flags & ImageFlagBits::GpuModified);
    // GPU_LOSS (b65): an upload over content only the GPU had, and the path that marked it.
    GpuLossTrace::Refreshed(image_id.index, image, frame_tick);
#endif

    TrackImage(image, image_id);

    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // Nothing to upload into (and staging it could take GBs).
        runtime.TransitionImageLayout(image);
        return;
    }

    if (image.info.num_samples > 1 && !runtime.CanUploadMSAA()) {
        LOG_WARNING(HW_GPU, "MSAA image uploads are not implemented");
        runtime.TransitionImageLayout(image);
        return;
    }
#if SNAPRYU_DIAGNOSTICS
    if (True(image.flags & ImageFlagBits::GpuModified)) {
        RemapTrace::Add(RemapTrace::RefreshGpu);
        if (True(image.flags & ImageFlagBits::Remapped)) {
            RemapTrace::Add(RemapTrace::RefreshRemapped);
            if (RemapTrace::Detail(RemapTrace::RefreshRemapped)) {
                LOG_INFO(Render_Vulkan,
                         "TEX_REMAP refresh_remapped gpu={:#x} cpu={:#x} size={:#x} format={} "
                         "{}x{}x{} levels={} layers={} flags={:#x}",
                         image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.size.depth,
                         image.info.resources.levels, image.info.resources.layers,
                         static_cast<u32>(image.flags));
            }
        }
    }
    AliasTrace::Clear(image_id.index);
    WriteTrace::Uploaded(image_id.index, image, frame_tick);
    RemapTrace::RecordUpload(*gpu_memory, image_id.index, image.gpu_addr, image.guest_size_bytes,
                             frame_tick);
#endif
    if (True(image.flags & ImageFlagBits::AsynchronousDecode)) {
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::UploadAsync, 0,
                        tile_gpu_before ? 1u : 0u, 0);
#endif
        QueueAsyncDecode(image, image_id);
        return;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled &&
        IsPixelFormatBCn(image.info.format) &&
        image.info.type == ImageType::e3D &&
        image.info.resources.levels == 1 &&
        image.info.resources.layers == 1 &&
        MapSizeBytes(image) >= gpu_unswizzle_maxsize &&
        False(image.flags & ImageFlagBits::GpuModified)) {

#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::UploadAsync, 1,
                        tile_gpu_before ? 1u : 0u, 0);
#endif
        QueueAsyncUnswizzle(image, image_id);
        return;
    }
    if (UploadInChunks(image)) {
        runtime.InsertUploadMemoryBarrier();
        return;
    }
    auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
    UploadImageContents(image, staging);
#if SNAPRYU_DIAGNOSTICS
    {
        const std::span<const u8> uploaded = staging.mapped_span;
        TileTrace::Uploaded(image_id.index, image, frame_tick,
                            uploaded.first((std::min)(uploaded.size(), size_t{MapSizeBytes(image)})),
                            tile_gpu_before);
    }
#endif
    runtime.InsertUploadMemoryBarrier();
}

template <class P>
template <typename StagingBuffer>
void TextureCache<P>::UploadImageContents(Image& image, StagingBuffer& staging) {
    const std::span<u8> mapped_span = staging.mapped_span;
    const GPUVAddr gpu_addr = image.gpu_addr;

    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        gpu_memory->ReadBlock(gpu_addr, mapped_span.data(), mapped_span.size_bytes(),
                              VideoCommon::CacheType::NoTextureCache);
        const auto uploads = FullUploadSwizzles(image.info);
        runtime.AccelerateImageUpload(image, staging, FixSmallVectorADL(uploads), 0, 0);
        return;
    }

    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    if (True(image.flags & ImageFlagBits::Converted)) {
        unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
        auto copies = FixSmallVectorADL(UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, unswizzle_data_buffer));
        ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
        image.UploadMemory(staging, copies);
    } else {
        const auto copies = FixSmallVectorADL(UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, mapped_span));
        image.UploadMemory(staging, copies);
    }
}

template <class P>
ImageViewId TextureCache<P>::CreateImageView(const TICEntry& raw_config) {
    // Switch 2 (native tiling) descriptors address the selected view directly; their legacy
    // layer-base field is not an array prefix (image_info.h, from Lichii). Left as is, a 3D view
    // with it set looked for a base below its own address and threw (MKW world-map load).
    const TICEntry config = TextureViewHeader(raw_config, gpu_memory->UsesNativeTiling());
    const ImageInfo info(config);
    if (info.type == ImageType::Buffer) {
        const ImageViewInfo view_info(config, 0);
        return slot_image_views.insert(runtime, info, view_info, config.Address());
    }
    const u32 layer_offset = config.BaseLayer() * info.layer_stride;
    const GPUVAddr image_gpu_addr = config.Address() - layer_offset;
    const ImageId image_id = FindOrInsertImage(info, image_gpu_addr);
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    ImageBase& image = slot_images[image_id];
    const SubresourceBase base = image.TryFindBase(config.Address()).value();
    ASSERT(base.level == 0);
    const ImageViewInfo view_info(config, base.layer);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    ImageViewBase& image_view = slot_image_views[image_view_id];
    image_view.flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    return image_view_id;
}

template <class P>
ImageId TextureCache<P>::FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                           RelaxedOptions options) {
    if (const ImageId image_id = FindImage(info, gpu_addr, options); image_id) {
        return image_id;
    }
    return InsertImage(info, gpu_addr, options);
}

template <class P>
ImageId TextureCache<P>::FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                   RelaxedOptions options) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
        if (!cpu_addr) {
            return ImageId{};
        }
    }
    const bool broken_views =
        runtime.HasBrokenTextureViewFormats() || True(options & RelaxedOptions::ForceBrokenViews);
    const bool native_bgr = runtime.HasNativeBgr();
    const bool flexible_formats = True(options & RelaxedOptions::Format);
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = False(options & RelaxedOptions::Size) &&
                                     True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, broken_views, native_bgr)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return !flexible_formats && existing.format == info.format;
            }
        } else if (IsSubresource(info, existing_image, gpu_addr, options, broken_views,
                                 native_bgr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return !flexible_formats && existing_image.info.format == info.format;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
bool TextureCache<P>::ImageCanRescale(ImageBase& image) {
    if (!image.info.rescaleable) {
        return false;
    }
    if (Settings::values.resolution_info.downscale && !image.info.downscaleable) {
        return false;
    }
    if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable))) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::IsRescalable)) {
        return true;
    }
    image.flags |= ImageFlagBits::CheckingRescalable;
    for (const auto& alias : image.aliased_images) {
        Image& other_image = slot_images[alias.id];
        if (!ImageCanRescale(other_image)) {
            image.flags &= ~ImageFlagBits::CheckingRescalable;
            return false;
        }
    }
    image.flags &= ~ImageFlagBits::CheckingRescalable;
    image.flags |= ImageFlagBits::IsRescalable;
    return true;
}

template <class P>
void TextureCache<P>::InvalidateScale(Image& image) {
    if (image.scale_tick <= frame_tick) {
        image.scale_tick = frame_tick + 1;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);
    for (const ImageViewId image_view_id : image_view_ids) {
        sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        slot_image_views.erase(image_view_id);
    }
    image.image_view_ids.clear();
    image.image_view_infos.clear();
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];

        if constexpr (ENABLE_VALIDATION)
            for (auto& e : channel_info.image_view_ids)
                e.second = CORRUPT_ID;
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
}

template <class P>
u64 TextureCache<P>::GetScaledImageSizeBytes(const ImageBase& image) {
    const u64 scale_up = static_cast<u64>(Settings::values.resolution_info.up_scale *
                                          Settings::values.resolution_info.up_scale);
    const u64 down_shift = static_cast<u64>(Settings::values.resolution_info.down_shift +
                                            Settings::values.resolution_info.down_shift);
    const u64 image_size_bytes =
        static_cast<u64>((std::max)(image.guest_size_bytes, image.unswizzled_size_bytes));
    const u64 tentative_size = (image_size_bytes * scale_up) >> down_shift;
    const u64 fitted_size = Common::AlignUp(tentative_size, 1024);
    return fitted_size;
}

template <class P>
void TextureCache<P>::QueueAsyncDecode(Image& image, ImageId image_id) {
    UNIMPLEMENTED_IF(False(image.flags & ImageFlagBits::Converted));
    LOG_INFO(HW_GPU, "Queuing async texture decode");

    image.flags |= ImageFlagBits::IsDecoding;
    auto decode = std::make_unique<AsyncDecodeContext>();
    auto* decode_ptr = decode.get();
    decode->image_id = image_id;
    async_decodes.push_back(std::move(decode));

    std::vector<u8> local_unswizzle_data_buffer(image.unswizzled_size_bytes, 0);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, local_unswizzle_data_buffer);
    const size_t out_size = MapSizeBytes(image);

    auto func = [out_size, copies, info = image.info,
                 input = std::move(local_unswizzle_data_buffer),
                 async_decode = decode_ptr]() mutable {
        async_decode->decoded_data.resize_destructive(out_size);
        std::span copies_span{copies.data(), copies.size()};
        ConvertImage(input, info, async_decode->decoded_data, copies_span);

        // TODO: Do we need this lock?
        std::unique_lock lock{async_decode->mutex};
        async_decode->copies = std::move(copies);
        async_decode->complete = true;
    };
    texture_decode_worker.QueueWork(std::move(func));
}

template <class P>
void TextureCache<P>::QueueAsyncUnswizzle(Image& image, ImageId image_id) {
    if (True(image.flags & ImageFlagBits::IsDecoding)) {
        return;
    }

    image.flags |= ImageFlagBits::IsDecoding;

    unswizzle_queue.push_back({
        .image_id = image_id,
        .info = image.info
    });
}

template <class P>
void TextureCache<P>::TickAsyncDecode() {
    bool has_uploads{};
    auto i = async_decodes.begin();
    while (i != async_decodes.end()) {
        auto* async_decode = i->get();
        std::unique_lock lock{async_decode->mutex};
        if (!async_decode->complete) {
            ++i;
            continue;
        }
        Image& image = slot_images[async_decode->image_id];
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        std::memcpy(staging.mapped_span.data(), async_decode->decoded_data.data(),
                    async_decode->decoded_data.size());
        image.UploadMemory(staging, FixSmallVectorADL(async_decode->copies));
        image.flags &= ~ImageFlagBits::IsDecoding;
        has_uploads = true;
        i = async_decodes.erase(i);
    }
    if (has_uploads) {
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::TickAsyncUnswizzle() {
    if (unswizzle_queue.empty()) {
        return;
    }

    if(current_unswizzle_frame > 0) {
        current_unswizzle_frame--;
        return;
    }

    PendingUnswizzle& task = unswizzle_queue.front();
    Image& image = slot_images[task.image_id];

    if (!task.initialized) {
        task.total_size = MapSizeBytes(image);
        task.staging_buffer = runtime.UploadStagingBuffer(task.total_size, true);

        const auto& info = image.info;
        const u32 bytes_per_block = BytesPerBlock(info.format);
        const u32 width_blocks = Common::DivCeil(info.size.width, 4u);
        const u32 height_blocks = Common::DivCeil(info.size.height, 4u);

        const u32 stride = width_blocks * bytes_per_block;
        const u32 aligned_height = height_blocks;
        task.bytes_per_slice = static_cast<size_t>(stride) * aligned_height;
        task.last_submitted_offset = 0;
        task.initialized = true;
    }

    // Read data
    if (task.current_offset < task.total_size) {
        const size_t remaining = task.total_size - task.current_offset;

        size_t copy_amount = (std::min)(swizzle_chunk_size, remaining);

        if (remaining > swizzle_chunk_size) {
            copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
            if (copy_amount == 0) copy_amount = task.bytes_per_slice;
        }

        gpu_memory->ReadBlock(image.gpu_addr + task.current_offset,
                              task.staging_buffer.mapped_span.data() + task.current_offset,
                              copy_amount);
        task.current_offset += copy_amount;
    }

    const bool is_final_batch = task.current_offset >= task.total_size;
    const size_t bytes_ready = task.current_offset - task.last_submitted_offset;
    const u32 complete_slices = static_cast<u32>(bytes_ready / task.bytes_per_slice);

    if (complete_slices >= swizzle_slices_per_batch || (is_final_batch && complete_slices > 0)) {
        const u32 z_start = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
        const u32 slices_to_process = (std::min)(complete_slices, swizzle_slices_per_batch);
        const u32 z_count = (std::min)(slices_to_process, image.info.size.depth - z_start);

        if (z_count > 0) {
            const auto uploads = FullUploadSwizzles(task.info);
            runtime.AccelerateImageUpload(image, task.staging_buffer, FixSmallVectorADL(uploads), z_start, z_count);
            task.last_submitted_offset += (static_cast<size_t>(z_count) * task.bytes_per_slice);
        }
    }

    // Check if complete
    const u32 slices_submitted = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
    const bool all_slices_submitted = slices_submitted >= image.info.size.depth;

    if (is_final_batch && all_slices_submitted) {
        runtime.FreeDeferredStagingBuffer(task.staging_buffer);
        image.flags &= ~ImageFlagBits::IsDecoding;
        unswizzle_queue.pop_front();

        // Wait 4 frames to process the next entry
        current_unswizzle_frame = 4u;
    }
}

template <class P>
bool TextureCache<P>::ScaleUp(Image& image) {
    const bool has_copy = image.HasScaled();
    const bool rescaled = image.ScaleUp();
    if (!has_copy && image.HasScaled()) {
        total_used_memory += GetScaledImageSizeBytes(image);
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
bool TextureCache<P>::ScaleDown(Image& image) {
    const bool rescaled = image.ScaleDown();
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
ImageId TextureCache<P>::InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                     RelaxedOptions options) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        const auto size = CalculateGuestSizeInBytes(info);
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, size);
        if (!cpu_addr) {
            const DAddr fake_addr = ~(1ULL << 40ULL) + virtual_invalid_space;
            virtual_invalid_space += Common::AlignUp(size, 32);
            cpu_addr = std::optional<DAddr>(fake_addr);
        }
    }
    ASSERT_MSG(cpu_addr, "Tried to insert an image to an invalid gpu_addr={:#x}", gpu_addr);
    const ImageId image_id = JoinImages(info, gpu_addr, *cpu_addr);
    if (!image_id) {
        return image_id; // no memory for it
    }
    const Image& image = slot_images[image_id];
    // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
    const auto [it, is_new] = image_allocs_table.try_emplace(image.gpu_addr);
    if (is_new) {
        it->second = slot_image_allocs.insert();
    }
    slot_image_allocs[it->second].images.push_back(image_id);
    return image_id;
}

template <class P>
ImageId TextureCache<P>::JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
    ImageInfo new_info = info;
    const size_t size_bytes = CalculateGuestSizeInBytes(new_info);
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    join_overlap_ids.clear();
    join_overlaps_found.clear();
    join_left_aliased_ids.clear();
    join_right_aliased_ids.clear();
    join_ignore_textures.clear();
    join_bad_overlap_ids.clear();
    join_copies_to_do.clear();
    join_alias_indices.clear();
    const bool this_is_linear = info.type == ImageType::Linear;
    const auto region_check = [&](ImageId overlap_id, ImageBase& overlap) {
        if (True(overlap.flags & ImageFlagBits::Remapped)) {
            join_ignore_textures.insert(overlap_id);
            return;
        }
        const bool overlap_is_linear = overlap.info.type == ImageType::Linear;
        if (this_is_linear != overlap_is_linear) {
            return;
        }
        if (this_is_linear && overlap_is_linear) {
            if (info.pitch == overlap.info.pitch && gpu_addr == overlap.gpu_addr) {
                // Alias linear images with the same pitch
                join_left_aliased_ids.push_back(overlap_id);
            }
            return;
        }
        join_overlaps_found.insert(overlap_id);
        constexpr bool strict_size = true;
        const std::optional<OverlapResult> solution = ResolveOverlap(
            new_info, gpu_addr, cpu_addr, overlap, strict_size, broken_views, native_bgr);
        if (solution) {
            gpu_addr = solution->gpu_addr;
            cpu_addr = solution->cpu_addr;
            new_info.resources = solution->resources;
            join_overlap_ids.push_back(overlap_id);
            join_copies_to_do.emplace_back(JoinCopy{false, overlap_id});
            return;
        }
        constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
        const ImageBase new_image_base(new_info, gpu_addr, cpu_addr);
        if (IsSubresource(new_info, overlap, gpu_addr, options, broken_views, native_bgr)) {
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSubresource(overlap.info, new_image_base, overlap.gpu_addr, options,
                                 broken_views, native_bgr)) {
            join_right_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else {
            join_bad_overlap_ids.push_back(overlap_id);
        }
    };
    ForEachImageInRegion(cpu_addr, size_bytes, region_check);
    const auto region_check_gpu = [&](ImageId overlap_id, ImageBase& overlap) {
        if (!join_overlaps_found.contains(overlap_id)) {
            if (True(overlap.flags & ImageFlagBits::Remapped)) {
                join_ignore_textures.insert(overlap_id);
            }
            if (overlap.gpu_addr == gpu_addr && overlap.guest_size_bytes == size_bytes) {
                join_ignore_textures.insert(overlap_id);
            }
        }
    };
    ForEachSparseImageInRegion(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                               region_check_gpu);

    bool can_rescale = info.rescaleable;
    bool any_rescaled = false;
    for (const auto& copy : join_copies_to_do) {
        if (!can_rescale) {
            break;
        }
        Image& sibling = slot_images[copy.id];
        can_rescale &= ImageCanRescale(sibling);
        any_rescaled |= True(sibling.flags & ImageFlagBits::Rescaled);
    }

    can_rescale &= any_rescaled;

    if (can_rescale) {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleUp(sibling);
        }
    } else {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleDown(sibling);
        }
    }

    ImageId new_image_id;
    try {
        new_image_id = slot_images.insert(runtime, new_info, gpu_addr, cpu_addr);
    } catch (...) {
        // The host image could not be created (e.g. out of device memory): name the guest texture.
        LOG_ERROR(HW_GPU,
                  "Guest image at {:#x} (cpu {:#x}) failed to create: type {}, format {}, "
                  "{}x{}x{}, {} levels, {} layers, {} samples, block {}x{}x{}, layer stride {}, "
                  "guest size {} bytes",
                  gpu_addr, cpu_addr, static_cast<u32>(new_info.type),
                  static_cast<u32>(new_info.format), new_info.size.width, new_info.size.height,
                  new_info.size.depth, new_info.resources.levels, new_info.resources.layers,
                  new_info.num_samples, new_info.block.width, new_info.block.height,
                  new_info.block.depth, new_info.layer_stride, CalculateGuestSizeInBytes(new_info));
        throw;
    }
    if constexpr (requires(const Image& image) { image.OutOfMemory(); }) {
        if (slot_images[new_image_id].OutOfMemory()) {
            // Left out of the cache (Lichii 5358d3db): lookups see no image (a null view) and
            // make it again once the collector has freed memory.
            slot_images.erase(new_image_id);
            static u32 logged{};
            if (logged++ < 32) {
                LOG_ERROR(HW_GPU,
                            "No memory for the {}x{}x{} image at {:#x} (format {}, {} levels, "
                            "{} layers); skipping it",
                            new_info.size.width, new_info.size.height, new_info.size.depth,
                            gpu_addr, static_cast<u32>(new_info.format),
                            new_info.resources.levels, new_info.resources.layers);
            }
            return ImageId{};
        }
    }
    Image& new_image = slot_images[new_image_id];

    new_image.allocation_tick = frame_tick;
#if SNAPRYU_DIAGNOSTICS
    WriteTrace::Created(new_image_id.index, new_image, frame_tick);
    TileTrace::Created(new_image_id.index, new_image, frame_tick, join_overlap_ids.size(),
                       join_left_aliased_ids.size() + join_right_aliased_ids.size(),
                       join_bad_overlap_ids.size(), join_ignore_textures.size());
#endif

    if (!gpu_memory->IsContinuousRange(new_image.gpu_addr, new_image.guest_size_bytes) &&
        new_info.is_sparse) {
        new_image.flags |= ImageFlagBits::Sparse;
    }

    for (const ImageId overlap_id : join_ignore_textures) {
        Image& overlap = slot_images[overlap_id];
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            UNIMPLEMENTED();
        }
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(overlap_id.index, overlap, frame_tick, TileTrace::Kind::JoinIgnoreDelete,
                        new_image_id.index, 0, new_image.gpu_addr);
        GpuLossTrace::Dropped(overlap_id.index, overlap, GpuLossTrace::What::JoinIgnoreDrop,
                              frame_tick);
#endif
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, overlap_id);
        }
        UnregisterImage(overlap_id);
        DeleteImage(overlap_id);
    }

    // TODO: Only upload what we need
    RefreshContents(new_image, new_image_id);

    if (can_rescale) {
        ScaleUp(new_image);
    } else {
        ScaleDown(new_image);
    }

    std::ranges::sort(join_copies_to_do, [this](const JoinCopy& lhs, const JoinCopy& rhs) {
        const ImageBase& lhs_image = slot_images[lhs.id];
        const ImageBase& rhs_image = slot_images[rhs.id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });

    ImageBase& new_image_base = new_image;
    for (const ImageId aliased_id : join_right_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(new_image_base, aliased, new_image_id, aliased_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_left_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(aliased, new_image_base, aliased_id, new_image_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_bad_overlap_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        aliased.overlapping_images.push_back(new_image_id);
        new_image.overlapping_images.push_back(aliased_id);
        if (aliased.info.resources.levels == 1 && aliased.info.block.depth == 0 &&
            aliased.overlapping_images.size() > 1) {
            aliased.flags |= ImageFlagBits::BadOverlap;
        }
        if (new_image.info.resources.levels == 1 && new_image.info.block.depth == 0 &&
            new_image.overlapping_images.size() > 1) {
            new_image.flags |= ImageFlagBits::BadOverlap;
        }
    }

#if SNAPRYU_DIAGNOSTICS
    // ALIAS_TRACE: a CpuModified overlap holds content older than the guest data just uploaded.
    const auto trace_join_copy = [&](AliasTrace::Kind kind, Image& source, ImageId source_id) {
        if (!AliasTrace::IsStaleSource(kind, source, true)) {
            return;
        }
        const bool refresh = AliasTrace::ShouldRefresh(true);
        AliasTrace::RecordStale(kind, new_image_id.index, new_image, source_id.index, source,
                                frame_tick, true, refresh);
        if (refresh) {
            RefreshContents(source, source_id);
            AliasTrace::Add(AliasTrace::Refreshed);
        }
    };
#endif
    for (const auto& copy_object : join_copies_to_do) {
        Image& overlap = slot_images[copy_object.id];
        if (copy_object.is_alias) {
            if (!overlap.IsSafeGpuCopy()) {
#if SNAPRYU_DIAGNOSTICS
                TileTrace::Note(new_image_id.index, new_image, frame_tick,
                                TileTrace::Kind::JoinAliasSkipped, copy_object.id.index, 1,
                                overlap.gpu_addr);
#endif
                continue;
            }
            if (overlap.info.num_samples != new_image.info.num_samples) {
#if SNAPRYU_DIAGNOSTICS
                TileTrace::Note(new_image_id.index, new_image, frame_tick,
                                TileTrace::Kind::JoinAliasSkipped, copy_object.id.index, 2,
                                overlap.gpu_addr);
#endif
                continue;
            }
            const auto alias_pointer = join_alias_indices.find(copy_object.id);
            if (alias_pointer == join_alias_indices.end()) {
#if SNAPRYU_DIAGNOSTICS
                TileTrace::Note(new_image_id.index, new_image, frame_tick,
                                TileTrace::Kind::JoinAliasSkipped, copy_object.id.index, 3,
                                overlap.gpu_addr);
#endif
                continue;
            }
            const AliasedImage& aliased = new_image.aliased_images[alias_pointer->second];
#if SNAPRYU_DIAGNOSTICS
            trace_join_copy(AliasTrace::Kind::JoinAlias, overlap, copy_object.id);
#endif
            CopyImage(new_image_id, aliased.id, aliased.copies);
#if SNAPRYU_DIAGNOSTICS
            WriteTrace::Copied(new_image_id.index, new_image, aliased.id.index,
                               slot_images[aliased.id], aliased.copies, WriteTrace::Writer::Join);
#endif
            new_image.modification_tick = overlap.modification_tick;
            continue;
        }
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
#if SNAPRYU_DIAGNOSTICS
            trace_join_copy(AliasTrace::Kind::Join, overlap, copy_object.id);
#endif
            new_image.flags |= ImageFlagBits::GpuModified;
            const auto& resolution = Settings::values.resolution_info;
            const SubresourceBase base = new_image.TryFindBase(overlap.gpu_addr).value();
            const u32 up_scale = can_rescale ? resolution.up_scale : 1;
            const u32 down_shift = can_rescale ? resolution.down_shift : 0;
            auto copies = MakeShrinkImageCopies(new_info, overlap.info, base, up_scale, down_shift);
            if (overlap.info.num_samples != new_image.info.num_samples) {
                runtime.CopyImageMSAA(new_image, overlap, FixSmallVectorADL(copies));
            } else {
                runtime.CopyImage(new_image, overlap, FixSmallVectorADL(copies));
            }
#if SNAPRYU_DIAGNOSTICS
            WriteTrace::Copied(new_image_id.index, new_image, copy_object.id.index, overlap, copies,
                               WriteTrace::Writer::Join);
#endif
            new_image.modification_tick = overlap.modification_tick;
        }
#if SNAPRYU_DIAGNOSTICS
        // TILE_TRACE (b63): the overlap is absorbed; without GpuModified nothing was copied.
        TileTrace::Note(copy_object.id.index, overlap, frame_tick, TileTrace::Kind::JoinDelete,
                        new_image_id.index,
                        True(overlap.flags & ImageFlagBits::GpuModified) ? 1u : 0u,
                        new_image.gpu_addr);
        if (False(overlap.flags & ImageFlagBits::GpuModified)) {
            TileTrace::Note(new_image_id.index, new_image, frame_tick,
                            TileTrace::Kind::JoinNoCopy, copy_object.id.index,
                            static_cast<u32>(overlap.flags), overlap.gpu_addr);
        }
#endif
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, copy_object.id);
        }
        UnregisterImage(copy_object.id);
        DeleteImage(copy_object.id);
    }

    RegisterImage(new_image_id);
    return new_image_id;
}

template <class P>
std::optional<typename TextureCache<P>::BlitImages> TextureCache<P>::GetBlitImages(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
    const Tegra::Engines::Fermi2D::Config& copy) {

    constexpr auto FIND_OPTIONS = RelaxedOptions::Samples;
    const GPUVAddr dst_addr = dst.Address();
    const GPUVAddr src_addr = src.Address();
    ImageInfo dst_info(dst);
    ImageInfo src_info(src);
    const bool can_be_depth_blit =
        dst_info.format == src_info.format && copy.filter == Tegra::Engines::Fermi2D::Filter::Point;
    ImageId dst_id;
    ImageId src_id;
    RelaxedOptions try_options = FIND_OPTIONS;
    if (can_be_depth_blit) {
        try_options |= RelaxedOptions::Format;
    }
    do {
        has_deleted_images = false;
        src_id = FindImage(src_info, src_addr, try_options);
        dst_id = FindImage(dst_info, dst_addr, try_options);
        if (!copy.must_accelerate) {
            do {
                if (!src_id && !dst_id) {
                    return std::nullopt;
                }
                if (src_id && True(slot_images[src_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                if (dst_id && True(slot_images[dst_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        const ImageBase* const src_image = src_id ? &slot_images[src_id] : nullptr;
        if (src_image && src_image->info.num_samples > 1) {
            RelaxedOptions find_options{FIND_OPTIONS | RelaxedOptions::ForceBrokenViews};
            src_id = FindOrInsertImage(src_info, src_addr, find_options);
            dst_id = FindOrInsertImage(dst_info, dst_addr, find_options);
            if (has_deleted_images) {
                continue;
            }
            break;
        }
        if (can_be_depth_blit) {
            const ImageBase* const dst_image = dst_id ? &slot_images[dst_id] : nullptr;
            DeduceBlitImages(dst_info, src_info, dst_image, src_image);
            if (GetFormatType(dst_info.format) != GetFormatType(src_info.format)) {
                continue;
            }
        }
        if (!src_id) {
            src_id = InsertImage(src_info, src_addr, RelaxedOptions{});
        }
        if (!dst_id) {
            dst_id = InsertImage(dst_info, dst_addr, RelaxedOptions{});
        }
    } while (has_deleted_images);
    if (!src_id || !dst_id) {
        return std::nullopt; // an image left out for lack of memory
    }
    const ImageBase& src_image = slot_images[src_id];
    const ImageBase& dst_image = slot_images[dst_id];
    const bool native_bgr = runtime.HasNativeBgr();
    if (GetFormatType(dst_info.format) != GetFormatType(dst_image.info.format) ||
        GetFormatType(src_info.format) != GetFormatType(src_image.info.format) ||
        !VideoCore::Surface::IsViewCompatible(dst_info.format, dst_image.info.format, false,
                                              native_bgr) ||
        !VideoCore::Surface::IsViewCompatible(src_info.format, src_image.info.format, false,
                                              native_bgr)) {
        // Make sure the images match the expected format.
        do {
            has_deleted_images = false;
            src_id = FindOrInsertImage(src_info, src_addr, RelaxedOptions{});
            dst_id = FindOrInsertImage(dst_info, dst_addr, RelaxedOptions{});
        } while (has_deleted_images);
        if (!src_id || !dst_id) {
            return std::nullopt;
        }
    }
    return {BlitImages{
        .dst_id = dst_id,
        .src_id = src_id,
        .dst_format = dst_info.format,
        .src_format = src_info.format,
    }};
}

template <class P>
ImageId TextureCache<P>::FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
        if (!cpu_addr) {
            return ImageId{};
        }
    }
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, false, true)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return true;
            }
        } else if (IsSubCopy(info, existing_image, gpu_addr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return true;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
std::pair<u32, u32> TextureCache<P>::PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                     bool mark_as_modified) {
    const auto& image = slot_images[dst_id];
    const auto base = image.TryFindBase(base_addr);
#if SNAPRYU_DIAGNOSTICS
    const WriteTrace::WriterScope dma_writer{WriteTrace::Writer::Dma};
    std::optional<WriteTrace::RangeScope> dma_range;
    if (base) {
        dma_range.emplace(SubresourceRange{.base = *base, .extent = {.levels = 1, .layers = 1}});
    }
#endif
    PrepareImage(dst_id, mark_as_modified, false);
    const auto& new_image = slot_images[dst_id];
    lru_cache.Touch(new_image.lru_index, frame_tick);
    return std::make_pair(base->level, base->layer);
}

template <class P>
SamplerId TextureCache<P>::FindSampler(const TSCEntry& config, bool compute) {
    if (std::ranges::all_of(config.raw, [](u64 value) { return value == 0; })) {
        return NULL_SAMPLER_ID;
    }
    const auto [pair, is_new] = channel_state->samplers.try_emplace(config);
    if (is_new) {
        pair->second = slot_samplers.insert(runtime, config);
    }
    return pair->second;
}

template <class P>
ImageViewId TextureCache<P>::FindColorBuffer(size_t index) {
    const auto& regs = maxwell3d->regs;
    if (index >= regs.rt_control.count) {
        return ImageViewId{};
    }
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    if (rt.format == Tegra::RenderTargetFormat::NONE) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.rt[index], regs.anti_alias_samples_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindDepthBuffer() {
    const auto& regs = maxwell3d->regs;
    if (!regs.zeta_enable) {
        return ImageViewId{};
    }
    const GPUVAddr gpu_addr = regs.zeta.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr) {
    ImageId image_id{};
    bool delete_state = has_deleted_images;
    do {
        has_deleted_images = false;
        image_id = FindOrInsertImage(info, gpu_addr);
        delete_state |= has_deleted_images;
    } while (has_deleted_images);
    has_deleted_images = delete_state;
    if (!image_id) {
        // Left out for lack of memory (Switch 2): no render target, like an invalid address.
        // NULL_IMAGE_VIEW_ID would name the null image, which UpdateRenderTargets prepares and
        // whose unset LRU index crashed Mario Kart World (PrepareImage, a46af22d run).
        return ImageViewId{};
    }
    Image& image = slot_images[image_id];
    const ImageViewType view_type = RenderTargetImageViewType(info);
    SubresourceBase base;
    if (image.info.type == ImageType::Linear) {
        base = SubresourceBase{.level = 0, .layer = 0};
    } else {
        base = image.TryFindBase(gpu_addr).value();
    }
    const s32 layers = image.info.type == ImageType::e3D ? info.size.depth : info.resources.layers;
    const SubresourceRange range{
        .base = base,
        .extent = {.levels = 1, .layers = layers},
    };
    return FindOrEmplaceImageView(image_id, ImageViewInfo(view_type, info.format, range));
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 32> images;
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &images, &maps, cpu_addr, size, func](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            if constexpr (BOOL_BREAK) {
                return false;
            } else {
                return;
            }
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked) {
                continue;
            }
            if (!map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
            Image& image = slot_images[map.image_id];
            if (True(image.flags & ImageFlagBits::Picked)) {
                continue;
            }
            image.flags |= ImageFlagBits::Picked;
            images.push_back(map.image_id);
            if constexpr (BOOL_BREAK) {
                if (func(map.image_id, image)) {
                    return true;
                }
            } else {
                func(map.image_id, image);
            }
        }
        if constexpr (BOOL_BREAK) {
            return false;
        }
    });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
    for (const ImageMapId map_id : maps) {
        slot_map_views[map_id].picked = false;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                              Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& gpu_page_table = gpu_page_table_storage[*storage_id * 2];
    ForEachGPUPage(gpu_addr, size,
                   [this, &gpu_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = gpu_page_table.find(page);
                       if (it == gpu_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                                 Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& sparse_page_table = gpu_page_table_storage[*storage_id * 2 + 1];
    ForEachGPUPage(gpu_addr, size,
                   [this, &sparse_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = sparse_page_table.find(page);
                       if (it == sparse_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseSegment(ImageBase& image, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, GPUVAddr, DAddr, size_t>::type;
    constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
    const auto segments = gpu_memory->GetSubmappedRange(image.gpu_addr, image.guest_size_bytes);
    for (const auto& [gpu_addr, size] : segments) {
        std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        ASSERT(cpu_addr);
        if constexpr (RETURNS_BOOL) {
            if (func(gpu_addr, *cpu_addr, size)) {
                break;
            }
        } else {
            func(gpu_addr, *cpu_addr, size);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info) {
    Image& image = slot_images[image_id];
    if (const ImageViewId image_view_id = image.FindView(info); image_view_id) {
        return image_view_id;
    }
    const ImageViewId image_view_id = slot_image_views.insert(runtime, info, image_id, image, slot_images);
    image.InsertView(info, image_view_id);
    return image_view_id;
}

template <class P>
void TextureCache<P>::RegisterImage(ImageId image_id) {
    ImageBase& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    total_used_memory += ImageMemoryBytes(slot_images[image_id]);
    image.lru_index = lru_cache.Insert(image_id, frame_tick);

    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->gpu_page_table)[page].push_back(image_id);
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        auto map_id =
            slot_map_views.insert(image.gpu_addr, image.cpu_addr, image.guest_size_bytes, image_id);
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes,
                       [this, map_id](u64 page) { page_table[page].push_back(map_id); });
        image.map_view_id = map_id;
        return;
    }
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            sparse_maps.push_back(map_id);
        });
    sparse_views.emplace(image_id, std::move(sparse_maps));
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->sparse_page_table)[page].push_back(image_id);
    });
}

template <class P>
void TextureCache<P>::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already registered image");
    image.flags &= ~ImageFlagBits::Registered;
    image.flags &= ~ImageFlagBits::BadOverlap;
    lru_cache.Free(image.lru_index);
    const auto& clear_page_table =
        [image_id](u64 page, ankerl::unordered_dense::map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>& selected_page_table) {
            const auto page_it = selected_page_table.find(page);
            if (page_it == selected_page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageId>& image_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_ids, image_id);
            if (vector_it == image_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_ids.erase(vector_it);
        };
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->gpu_page_table));
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        const auto map_id = image.map_view_id;
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes, [this, map_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_map_ids, map_id);
            if (vector_it == image_map_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_map_ids.erase(vector_it);
        });
        slot_map_views.erase(map_id);
        return;
    }
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->sparse_page_table));
    });
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map_range = slot_map_views[map_view_id];
        const DAddr cpu_addr = map_range.cpu_addr;
        const std::size_t size = map_range.size;
        ForEachCPUPage(cpu_addr, size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            auto vector_it = image_map_ids.begin();
            while (vector_it != image_map_ids.end()) {
                ImageMapView& map = slot_map_views[*vector_it];
                if (map.image_id != image_id) {
                    vector_it++;
                    continue;
                }
                if (!map.picked) {
                    map.picked = true;
                }
                vector_it = image_map_ids.erase(vector_it);
            }
        });
        slot_map_views.erase(map_view_id);
    }
    sparse_views.erase(it);
}

template <class P>
void TextureCache<P>::TrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(False(image.flags & ImageFlagBits::Tracked));
    image.flags |= ImageFlagBits::Tracked;
    if (True(image.flags & ImageFlagBits::SparseLayers)) {
        image.dirty_layers.clear(); // every layer is tracked from here on
    }
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, 1);
            if (True(image.flags & ImageFlagBits::GpuModified)) {
                GuardNceReads(image);
            }
        }
        return;
    }
    if (True(image.flags & ImageFlagBits::Registered)) {
        auto it = sparse_views.find(image_id);
        ASSERT(it != sparse_views.end());
        auto& sparse_maps = it->second;
        for (auto& map_view_id : sparse_maps) {
            const auto& map = slot_map_views[map_view_id];
            const DAddr cpu_addr = map.cpu_addr;
            const std::size_t size = map.size;
            device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
        }
        return;
    }
    ForEachSparseSegment(image,
                         [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
                             device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
                         });
}

template <class P>
void TextureCache<P>::UntrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(True(image.flags & ImageFlagBits::Tracked));
    image.flags &= ~ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (True(image.flags & ImageFlagBits::SparseLayers) && !image.dirty_layers.empty()) {
            // Its written layers were untracked one by one (MarkLayersWritten).
            const u32 layers = static_cast<u32>(image.info.resources.layers);
            for (u32 layer = 0; layer < layers; ++layer) {
                if (((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) == 0) {
                    UpdateLayerCachedCount(image, layer, -1);
                }
            }
            return;
        }
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, -1);
        }
        return;
    }
    ASSERT(True(image.flags & ImageFlagBits::Registered));
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map = slot_map_views[map_view_id];
        const DAddr cpu_addr = map.cpu_addr;
        const std::size_t size = map.size;
        device_memory.UpdatePagesCachedCount(cpu_addr, size, -1);
    }
}

template <class P>
void TextureCache<P>::DeleteImage(ImageId image_id, bool immediate_delete) {
    BumpImageMemoryGen(image_id, MemoryGenCause::Delete);
    ImageBase& image = slot_images[image_id];
#if SNAPRYU_DIAGNOSTICS
    WriteTrace::Forget(image_id.index);
    TileTrace::Forget(image_id.index, image, frame_tick);
    GpuLossTrace::Forget(image_id.index);
#endif
    if (image.HasScaled()) {
        total_used_memory -= GetScaledImageSizeBytes(image);
    }
    total_used_memory -= ImageMemoryBytes(slot_images[image_id]);
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto alloc_it = image_allocs_table.find(gpu_addr);
    if (alloc_it == image_allocs_table.end()) {
        ASSERT_MSG(false, "Trying to delete an image alloc that does not exist in address {:#x}",
                   gpu_addr);
        return;
    }
    const ImageAllocId alloc_id = alloc_it->second;
    std::vector<ImageId>& alloc_images = slot_image_allocs[alloc_id].images;
    const auto alloc_image_it = std::ranges::find(alloc_images, image_id);
    if (alloc_image_it == alloc_images.end()) {
        ASSERT_MSG(false, "Trying to delete an image that does not exist");
        return;
    }
    ASSERT_MSG(False(image.flags & ImageFlagBits::Tracked), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Mark render targets as dirty
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);

    for (const AliasedImage& alias : image.aliased_images) {
        ImageBase& other_image = slot_images[alias.id];
        [[maybe_unused]] const size_t num_removed_aliases =
            std::erase_if(other_image.aliased_images, [image_id](const AliasedImage& other_alias) {
                return other_alias.id == image_id;
            });
        other_image.CheckAliasState();
        ASSERT_MSG(num_removed_aliases == 1, "Invalid number of removed aliases: {}",
                   num_removed_aliases);
    }
    for (const ImageId overlap_id : image.overlapping_images) {
        ImageBase& other_image = slot_images[overlap_id];
        [[maybe_unused]] const size_t num_removed_overlaps = std::erase_if(
            other_image.overlapping_images,
            [image_id](const ImageId other_overlap_id) { return other_overlap_id == image_id; });
        other_image.CheckBadOverlapState();
        ASSERT_MSG(num_removed_overlaps == 1, "Invalid number of removed overlapps: {}",
                   num_removed_overlaps);
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        if (!immediate_delete) {
            sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        }
        slot_image_views.erase(image_view_id);
    }
    if (!immediate_delete) {
        sentenced_images.Push(std::move(slot_images[image_id]));
    }
    slot_images.erase(image_id);

    alloc_images.erase(alloc_image_it);
    if (alloc_images.empty()) {
        image_allocs_table.erase(alloc_it);
    }
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        if constexpr (ENABLE_VALIDATION)
            for (auto& e : channel_info.image_view_ids)
                e.second = CORRUPT_ID;
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
}

template <class P>
void TextureCache<P>::RemoveImageViewReferences(std::span<const ImageViewId> removed_views) {
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        auto it = channel_info.image_views.begin();
        while (it != channel_info.image_views.end()) {
            const auto found = std::ranges::find(removed_views, it->second);
            if (found != removed_views.end()) {
                it = channel_info.image_views.erase(it);
            } else {
                ++it;
            }
        }
    }
}

template <class P>
void TextureCache<P>::RemoveFramebuffers(std::span<const ImageViewId> removed_views) {
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        if (it->first.Contains(removed_views)) {
            auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::MarkModification(ImageBase& image) noexcept {
    const bool was_gpu_modified = True(image.flags & ImageFlagBits::GpuModified);
    image.flags |= ImageFlagBits::GpuModified;
    image.modification_tick = ++modification_tick;
    if (!was_gpu_modified) {
        GuardNceReads(image);
    }
}

// The image now holds content only the GPU has. Under Windows NCE guest code would read its pages
// straight from guest memory; the read guard makes those reads take the Dynarmic read path
// (GPU::OnCPURead) instead. Images that cannot be downloaded are left alone: a download would not
// help them.
template <class P>
void TextureCache<P>::GuardNceReads(const ImageBase& image) {
    if (True(image.flags & ImageFlagBits::Sparse) || image.cpu_addr == 0 ||
        image.cpu_addr >= ~(1ULL << 40) || !IsDownloadable(image)) {
        return;
    }
#if SNAPRYU_DIAGNOSTICS
    WatchImage("guard", ~0U, image);
#endif
    device_memory.GuardReads(image.cpu_addr, image.guest_size_bytes);
}

template <class P>
u64 TextureCache<P>::ImageMemoryGen(ImageId image_id) const noexcept {
    return image_id.index < image_memory_gens.size() ? image_memory_gens[image_id.index] : 0;
}

template <class P>
void TextureCache<P>::BumpImageMemoryGen(ImageId image_id, [[maybe_unused]] MemoryGenCause cause) {
    if (image_id.index >= image_memory_gens.size()) {
        image_memory_gens.resize(image_id.index + 1);
    }
    image_memory_gens[image_id.index] = ++memory_gen_counter;
    if (cause != MemoryGenCause::CpuWrite) {
        S57NoteHardGen(image_id, cause);   // s57
    }
#if SNAPRYU_DIAGNOSTICS
    if (image_id.index >= image_memory_gen_causes.size()) {
        image_memory_gen_causes.resize(image_id.index + 1);
    }
    image_memory_gen_causes[image_id.index] = static_cast<u8>(cause);
    static constexpr const char* names[] = {"none",      "delete",   "cpu_write",
                                            "gpu_unmap", "download", "early_land"};
    WatchImage(names[static_cast<u8>(cause)], image_id.index, slot_images[image_id]);
#endif
}

#if SNAPRYU_DIAGNOSTICS
// b73: an image event over the page the read guard watches (common/nce_read_guard.h).
template <class P>
void TextureCache<P>::WatchImage(const char* what, u32 index, const ImageBase& image) {
    const u64 dev = Common::NceReadGuard::watch_dev.load(std::memory_order_relaxed);
    if (dev == 0 || !image.Overlaps(dev, Core::DEVICE_PAGESIZE)) {
        return;
    }
    const u64 gen = index < image_memory_gens.size() ? image_memory_gens[index] : 0;
    Common::NceReadGuard::WatchImage(what, index, image.cpu_addr, image.guest_size_bytes,
                                     static_cast<u32>(image.info.format), image.info.size.width,
                                     image.info.size.height, image.info.resources.levels,
                                     static_cast<u32>(image.flags), frame_tick, gen);
}

// b73: a queued async download left out (commit) or not written back (pop).
template <class P>
void TextureCache<P>::NoteAsyncDrop(const char* where, const PendingDownload& download) {
    constexpr auto relaxed = std::memory_order_relaxed;
    (where[0] == 'c' ? Common::NceReadGuard::commits_dropped : Common::NceReadGuard::pops_dropped)
        .fetch_add(1, relaxed);
    const u64 n = Common::NceReadGuard::drops_logged.fetch_add(1, relaxed) + 1;
    if (n > 32 && (n & (n - 1)) != 0) {
        return;
    }
    const u32 index = download.object_id.index;
    const u8 cause = index < image_memory_gen_causes.size() ? image_memory_gen_causes[index] : 0;
    static constexpr const char* names[] = {"none",      "delete",   "cpu_write",
                                            "gpu_unmap", "download", "early_land"};
    if (cause == static_cast<u8>(MemoryGenCause::Delete)) {
        LOG_INFO(Render_Vulkan,
                 "ASYNC_DL_DROP n={} where={} image={} cause=delete queued_gen={} gen={}", n, where,
                 index, download.memory_gen, ImageMemoryGen(download.object_id));
        return;
    }
    const ImageBase& image = slot_images[download.object_id];
    LOG_INFO(Render_Vulkan,
             "ASYNC_DL_DROP n={} where={} image={} cause={} queued_gen={} gen={} cpu={:#x} "
             "size={:#x} format={} {}x{} flags={:#x} frame={}",
             n, where, index, names[cause < 6 ? cause : 0], download.memory_gen,
             ImageMemoryGen(download.object_id), image.cpu_addr, image.guest_size_bytes,
             static_cast<u32>(image.info.format), image.info.size.width, image.info.size.height,
             static_cast<u32>(image.flags), frame_tick);
}
#endif

// s57 (lane A): eager write-back. A small GPU-written colour image is downloaded with the next fence and written back into
// guest memory before that fence's func (syncpoint increment / semaphore release) runs, as on the hardware where the
// render target's memory is the image. Per title: Zelda TotK on, every other title off; SNAPRYU_EAGER_WB=0/1 overrides.
template <class P>
bool TextureCache<P>::S57Enabled() noexcept {
    const u64 title_id = Settings::GetCurrentProgramID();
    if (title_id != s57_program_id) {
        s57_program_id = title_id;
        bool on = title_id == 0x0100F2C0115B6000ULL;
        const char* const env = std::getenv("SNAPRYU_EAGER_WB");
        if (env != nullptr && (env[0] == '0' || env[0] == '1')) {
            on = env[0] == '1';
        }
        s57_enabled = on && title_id != 0;
        LOG_INFO(Render_Vulkan, "s57: eager write-back {} for {:016X} (SNAPRYU_EAGER_WB={})",
                 s57_enabled ? "on" : "off", title_id, env != nullptr ? env : "unset");
    }
    return s57_enabled;
}

template <class P>
bool TextureCache<P>::S57IsCandidate(const ImageBase& image) const noexcept {
    return image.info.num_samples == 1 && image.info.type == ImageType::e2D &&
           GetFormatType(image.info.format) == SurfaceType::ColorTexture &&
           False(image.flags & ImageFlagBits::Sparse) &&
           False(image.flags & ImageFlagBits::Rescaled) && image.cpu_addr != 0 &&
           image.cpu_addr < ~(1ULL << 40) && image.guest_size_bytes != 0 &&
           image.guest_size_bytes <= 1_MiB && IsDownloadable(image) &&
           s57_read_seen.contains(S57RangeKey(image.cpu_addr, image.guest_size_bytes));   // s57c
}

// s57c: DownloadMemory of a GPU-modified image (the synchronous flush a CPU read takes)
template <class P>
void TextureCache<P>::S57NoteRead(const ImageBase& image) {
    if (image.cpu_addr == 0 || image.cpu_addr >= (1ULL << 40) || image.guest_size_bytes == 0 ||
        image.guest_size_bytes > 1_MiB) {
        return;
    }
    if (s57_read_seen.size() >= 65536) {
        s57_read_seen.clear();
        ++s57_read_seen_resets;
    }
    if (s57_read_seen.insert(S57RangeKey(image.cpu_addr, image.guest_size_bytes)).second) {
        ++s57_stats.read_noted;
    }
}

// PrepareImage(is_modification): the image was just marked GPU-modified (MarkModification)
template <class P>
void TextureCache<P>::S57NoteModification(ImageId image_id, const ImageBase& image) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        if (!S57Enabled() || !S57IsCandidate(image)) {
            return;
        }
        s57_candidates.insert(image_id);
    }
}

// CommitAsyncFlushes: the candidates become eager swizzle downloads of this batch, newest first (PopAsyncFlushes writes
// the batch back to front, so the newest writer of aliased memory lands last). They replace preemptive downloads of
// the same images queued by BindRenderTarget in this batch.
template <class P>
void TextureCache<P>::S57QueueEager() {
    boost::container::small_vector<std::pair<u64, ImageId>, 32> eager;
    for (const ImageId candidate_id : s57_candidates) {
        Image& candidate = slot_images[candidate_id];
        const u32 index = candidate_id.index;
        if (index >= s57_eager_ticks.size()) {
            s57_eager_ticks.resize(index + 1);
        }
        // Already in guest memory (a synchronous download cleared GpuModified), no longer eligible, or not modified
        // since its last eager download
        if (False(candidate.flags & ImageFlagBits::GpuModified) || !S57IsCandidate(candidate) ||
            candidate.modification_tick <= s57_eager_ticks[index]) {
            ++s57_stats.skipped;
            continue;
        }
        s57_eager_ticks[index] = candidate.modification_tick;
        eager.emplace_back(candidate.modification_tick, candidate_id);
    }
    s57_candidates.clear();
    if (eager.empty()) {
        return;
    }
    std::sort(eager.begin(), eager.end(),
              [](const std::pair<u64, ImageId>& lhs, const std::pair<u64, ImageId>& rhs) {
                  return lhs.first > rhs.first;
              });
    std::erase_if(uncommitted_downloads, [&eager](const PendingDownload& queued) {
        return queued.is_swizzle &&
               std::any_of(eager.begin(), eager.end(), [&queued](const std::pair<u64, ImageId>& entry) {
                   return entry.second == queued.object_id;
               });
    });
    std::vector<PendingDownload> merged;
    merged.reserve(eager.size() + uncommitted_downloads.size());
    for (const std::pair<u64, ImageId>& entry : eager) {
        const ImageId eager_id = entry.second;
        PendingDownload download{true, 0, eager_id, ImageMemoryGen(eager_id), 0};
        download.s57_eager = true;
        download.s57_hard_gen =
            eager_id.index < s57_hard_gens.size() ? s57_hard_gens[eager_id.index] : 0;
        merged.push_back(download);
        ++s57_stats.queued;
        s57_stats.queued_bytes += slot_images[eager_id].guest_size_bytes;
    }
    merged.insert(merged.end(), uncommitted_downloads.begin(), uncommitted_downloads.end());
    uncommitted_downloads = std::move(merged);
    s57_commit_eager = true;
}

// Commit / pop: an eager download is not written back after a hard change of its image slot (deleted or reused, GPU
// mapping changed, a synchronous download wrote newer content). CPU stores to its pages only bump the memory
// generation (WriteMemory gets page-granular ranges from the NCE write faults: a neighbour on the page is
// indistinguishable from a texel store): counted, written anyway, as the GPU's write would land on the hardware.
template <class P>
bool TextureCache<P>::S57EagerStale(const PendingDownload& download) noexcept {
    const u32 index = download.object_id.index;
    const u64 hard_gen = index < s57_hard_gens.size() ? s57_hard_gens[index] : 0;
    if (hard_gen != download.s57_hard_gen) {
        const u8 cause = index < s57_hard_causes.size() ? s57_hard_causes[index] : 0;
        if (cause == static_cast<u8>(MemoryGenCause::Delete)) {
            ++s57_stats.dropped_delete;
        } else if (cause == static_cast<u8>(MemoryGenCause::GpuUnmap)) {
            ++s57_stats.dropped_unmap;
        } else if (cause == static_cast<u8>(MemoryGenCause::EarlyLand)) {
            ++s57_stats.dropped_early;   // s57b: superseded by the early landing
        } else {
            ++s57_stats.dropped_download;
        }
        return true;
    }
    if (download.memory_gen != ImageMemoryGen(download.object_id)) {
        ++s57_stats.kept_cpu_write;
    }
    return false;
}

// BumpImageMemoryGen, every cause but CpuWrite
template <class P>
void TextureCache<P>::S57NoteHardGen(ImageId image_id, MemoryGenCause cause) {
    if (cause == MemoryGenCause::Delete && !s57_candidates.empty()) {
        s57_candidates.erase(image_id);
    }
    if (!s57_enabled) {
        return;
    }
    const u32 index = image_id.index;
    if (index >= s57_hard_gens.size()) {
        s57_hard_gens.resize(index + 1);
        s57_hard_causes.resize(index + 1);
    }
    s57_hard_gens[index] = memory_gen_counter;
    s57_hard_causes[index] = static_cast<u8>(cause);
}

// Fence manager (SignalFenceImpl), after CommitAsyncFlushes, under the texture cache mutex
template <class P>
bool TextureCache<P>::S57TakeEagerFence(bool already_delayed, bool trailing) {
    const bool eager = s57_commit_eager;
    s57_commit_eager = false;
    if (!s57_enabled) {
        return eager;
    }
    if (eager) {
        ++s57_stats.fences;
        if (!already_delayed) {
            ++s57_stats.fences_forced;
        }
    } else if (trailing && !already_delayed) {
        ++s57_stats.fences_trailing;
    }
    S57Report();
    return eager;
}

template <class P>
void TextureCache<P>::S57Report() {
    const u64 now_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch())
                                            .count());
    constexpr u64 period_ns = 10'000'000'000ULL;
    if (s57_next_report_ns == 0) {
        s57_next_report_ns = now_ns + period_ns;
        return;
    }
    if (now_ns < s57_next_report_ns) {
        return;
    }
    s57_next_report_ns = now_ns + period_ns;
    const S57Stats st = s57_stats;
    s57_stats = {};
    if (st.queued == 0 && st.landed == 0 && st.skipped == 0 && st.dropped_delete == 0 &&
        st.dropped_unmap == 0 && st.dropped_download == 0 && st.kept_cpu_write == 0 &&
        st.fences_trailing == 0 && st.landed_early == 0 && st.dropped_early == 0 && st.read_noted == 0) {
        return;
    }
    constexpr double mib = 1024.0 * 1024.0;
    LOG_INFO(Render_Vulkan,
             "s57: last 10 s: queued {} ({:.2f} MB), landed {} ({:.2f} MB), dropped: delete {} "
             "gpu_unmap {} sync_download {} early_land {}; kept after a CPU store to its pages {}, "
             "skipped {}; fences with eager write-backs {} (forced to delay {}), later fences "
             "delayed behind them {}; landed early before CPU refresh {} ({:.2f} MB), waited "
             "{:.2f} ms, of them without a pending eager write-back {}; read-seen ranges {} (new {}, "
             "resets {})",
             st.queued, static_cast<double>(st.queued_bytes) / mib, st.landed,
             static_cast<double>(st.landed_bytes) / mib, st.dropped_delete, st.dropped_unmap,
             st.dropped_download, st.dropped_early, st.kept_cpu_write, st.skipped, st.fences,
             st.fences_forced, st.fences_trailing, st.landed_early,
             static_cast<double>(st.landed_early_bytes) / mib,
             static_cast<double>(st.early_wait_ns) / 1'000'000.0, st.landed_early_other,
             s57_read_seen.size(), st.read_noted, s57_read_seen_resets);
}

// s57b: RefreshContents of a CpuModified + GpuModified image. Pending = a PrepareImage candidate not yet committed, or an
// eager download queued / committed and not yet popped that is still valid (not left out at commit, hard gen unchanged).
// Runs under the texture cache mutex like PopAsyncFlushes (which pops committed_downloads), so the scan is consistent.
template <class P>
bool TextureCache<P>::S57HasPendingWriteBack(ImageId image_id) const noexcept {
    if (s57_candidates.contains(image_id)) {
        return true;
    }
    const u32 index = image_id.index;
    const u64 hard_gen = index < s57_hard_gens.size() ? s57_hard_gens[index] : 0;
    const auto eager_for = [image_id, hard_gen](const PendingDownload& download) {
        return download.is_swizzle && download.s57_eager && download.object_id == image_id &&
               download.s57_hard_gen == hard_gen;
    };
    for (const std::vector<PendingDownload>& batch : committed_downloads) {
        for (const PendingDownload& download : batch) {
            if (eager_for(download) && download.staging_size != 0) {
                return true;
            }
        }
    }
    return std::any_of(uncommitted_downloads.begin(), uncommitted_downloads.end(), eager_for);
}

// s57b: synchronous single-image write-back, the DownloadMemory machinery: download to a staging buffer, Finish (waits only
// for the GPU work already submitted, never for the fence release thread), swizzle into guest memory through the unsafe path
// (no WriteMemory: no CpuModified, no CpuWrite generation bump, no self re-upload). Guest memory now holds the GPU texels and
// the CPU's own bytes; GpuModified is cleared as DownloadMemory does (the refresh that follows uploads exactly that). The hard
// generation bump (EarlyLand) supersedes the pending eager entry: its later pop would write the same GPU texels over CPU
// stores made after this point. The candidate is dropped (landed already).
template <class P>
void TextureCache<P>::S57LandEarly(Image& image, ImageId image_id) {
    const auto start = std::chrono::steady_clock::now();
    image.flags &= ~ImageFlagBits::GpuModified;
    auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
    const auto copies = FixSmallVectorADL(FullDownloadCopies(image.info));
    image.DownloadMemory(map, copies);
    runtime.Finish();
    SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span,
                 swizzle_data_buffer);
    BumpImageMemoryGen(image_id, MemoryGenCause::EarlyLand);
    s57_candidates.erase(image_id);
    ++s57_stats.landed_early;
    s57_stats.landed_early_bytes += image.guest_size_bytes;
    s57_stats.early_wait_ns += static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count());
#if SNAPRYU_DIAGNOSTICS
    TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::Download, 0, 0, 0);
#endif
}

template <class P>
void TextureCache<P>::SynchronizeAliases(ImageId image_id) {
#if SNAPRYU_DIAGNOSTICS
    const bool fresh = AliasTrace::TakePrepareFresh();
#endif
    boost::container::small_vector<const AliasedImage*, 8> aliased_images;
    Image& image = slot_images[image_id];
    bool any_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    bool any_modified = True(image.flags & ImageFlagBits::GpuModified);
    u64 most_recent_tick = image.modification_tick;
    for (const AliasedImage& aliased : image.aliased_images) {
        ImageBase& aliased_image = slot_images[aliased.id];
        if (image.modification_tick < aliased_image.modification_tick) {
            most_recent_tick = (std::max)(most_recent_tick, aliased_image.modification_tick);
            aliased_images.push_back(&aliased);
            any_rescaled |= True(aliased_image.flags & ImageFlagBits::Rescaled);
            any_modified |= True(aliased_image.flags & ImageFlagBits::GpuModified);
        }
    }
    if (aliased_images.empty()) {
        return;
    }
    const bool can_rescale = ImageCanRescale(image);
    if (any_rescaled) {
        if (can_rescale) {
            ScaleUp(image);
        } else {
            ScaleDown(image);
        }
    }
    image.modification_tick = most_recent_tick;
    if (any_modified && False(image.flags & ImageFlagBits::GpuModified)) {
        image.flags |= ImageFlagBits::GpuModified;
        GuardNceReads(image);
    }
    std::ranges::sort(aliased_images, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
        const ImageBase& lhs_image = slot_images[lhs->id];
        const ImageBase& rhs_image = slot_images[rhs->id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });
    const auto& resolution = Settings::values.resolution_info;
    for (const AliasedImage* const aliased : aliased_images) {
#if SNAPRYU_DIAGNOSTICS
        // ALIAS_TRACE: a CpuModified alias holds content older than the guest data just uploaded.
        if (Image& source = slot_images[aliased->id];
            AliasTrace::IsStaleSource(AliasTrace::Kind::Alias, source, fresh)) {
            const bool refresh = AliasTrace::ShouldRefresh(fresh);
            AliasTrace::RecordStale(AliasTrace::Kind::Alias, image_id.index, image,
                                    aliased->id.index, source, frame_tick, fresh, refresh);
            if (refresh) {
                RefreshContents(source, aliased->id);
                AliasTrace::Add(AliasTrace::Refreshed);
            }
        }
#endif
#if SNAPRYU_DIAGNOSTICS
        WriteTrace::Copied(image_id.index, image, aliased->id.index, slot_images[aliased->id],
                           aliased->copies, WriteTrace::Writer::Alias);
#endif
        if (!resolution.active || !any_rescaled) {
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        Image& aliased_image = slot_images[aliased->id];
        if (!can_rescale) {
            ScaleDown(aliased_image);
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        ScaleUp(aliased_image);
        CopyImage(image_id, aliased->id, aliased->copies);
    }
}

template <class P>
void TextureCache<P>::PrepareImage(ImageId image_id, bool is_modification, bool invalidate) {
    if (image_id == NULL_IMAGE_ID) [[unlikely]] {
        return; // the null image is never in the LRU (a left-out image's null view)
    }
    Image& image = slot_images[image_id];
    if (invalidate) {
#if SNAPRYU_DIAGNOSTICS
        TileTrace::Note(image_id.index, image, frame_tick, TileTrace::Kind::Invalidate, 0, 0, 0);
        WatchImage("invalidate", image_id.index, image);
#endif
        image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::GpuModified);
#if SNAPRYU_DIAGNOSTICS
        RemapTrace::Forget(image_id.index);
#endif
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, image_id);
        }
    } else {
#if SNAPRYU_DIAGNOSTICS
        const bool fresh = True(image.flags & ImageFlagBits::CpuModified);
#endif
        RefreshContents(image, image_id);
        if (!image.aliased_images.empty()) {
#if SNAPRYU_DIAGNOSTICS
            AliasTrace::prepare_fresh = fresh;
#endif
            SynchronizeAliases(image_id);
        }
    }
    if (is_modification) {
        if constexpr (requires { &Image::BindLayers; }) {
            if (True(image.flags & ImageFlagBits::SparseLayers)) {
                // The GPU writes it: every layer needs memory (up to the image's cap).
                std::vector<u32> layers(static_cast<size_t>(image.info.resources.layers));
                std::iota(layers.begin(), layers.end(), 0U);
                BindSparseLayers(image, layers);
                Tegra::Nx2SparseMarkWritten(image.gpu_addr, image.guest_size_bytes);
            }
        }
        MarkModification(image);
        S57NoteModification(image_id, image);   // s57
#if SNAPRYU_DIAGNOSTICS
        WriteTrace::Wrote(image_id.index, image, frame_tick);
#endif
    }
    lru_cache.Touch(image.lru_index, frame_tick);
}

template <class P>
void TextureCache<P>::PrepareImageView(ImageViewId image_view_id, bool is_modification,
                                       bool invalidate) {
    if (!image_view_id) {
        return;
    }
    const ImageViewBase& image_view = slot_image_views[image_view_id];
    if (image_view.IsBuffer()) {
        return;
    }
#if SNAPRYU_DIAGNOSTICS
    const WriteTrace::RangeScope write_range{image_view.range};
#endif
    PrepareImage(image_view.image_id, is_modification, invalidate);
}

template <class P>
void TextureCache<P>::CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies) {
    Image& dst = slot_images[dst_id];
    Image& src = slot_images[src_id];
    const bool is_rescaled = True(src.flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ASSERT(True(dst.flags & ImageFlagBits::Rescaled));
        const bool both_2d{src.info.type == ImageType::e2D && dst.info.type == ImageType::e2D};
        const auto& resolution = Settings::values.resolution_info;
        for (auto& copy : copies) {
            copy.src_offset.x = resolution.ScaleUp(copy.src_offset.x);
            copy.dst_offset.x = resolution.ScaleUp(copy.dst_offset.x);
            copy.extent.width = resolution.ScaleUp(copy.extent.width);
            if (both_2d) {
                copy.src_offset.y = resolution.ScaleUp(copy.src_offset.y);
                copy.dst_offset.y = resolution.ScaleUp(copy.dst_offset.y);
                copy.extent.height = resolution.ScaleUp(copy.extent.height);
            }
        }
    }
    const auto dst_format_type = GetFormatType(dst.info.format);
    const auto src_format_type = GetFormatType(src.info.format);
    if (src_format_type == dst_format_type) {
        if constexpr (HAS_EMULATED_COPIES) {
            if (!runtime.CanImageBeCopied(dst, src)) {
                return runtime.EmulateCopyImage(dst, src, copies);
            }
        }
        return runtime.CopyImage(dst, src, copies);
    }
    UNIMPLEMENTED_IF(dst.info.type != ImageType::e2D);
    UNIMPLEMENTED_IF(src.info.type != ImageType::e2D);
    if (runtime.ShouldReinterpret(dst, src)) {
        return runtime.ReinterpretImage(dst, src, copies);
    }
    for (const ImageCopy& copy : copies) {
        UNIMPLEMENTED_IF(copy.dst_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_offset != Offset3D{});
        UNIMPLEMENTED_IF(copy.dst_offset != Offset3D{});

        const SubresourceBase dst_base{
            .level = copy.dst_subresource.base_level,
            .layer = copy.dst_subresource.base_layer,
        };
        const SubresourceBase src_base{
            .level = copy.src_subresource.base_level,
            .layer = copy.src_subresource.base_layer,
        };
        const SubresourceExtent dst_extent{.levels = 1, .layers = 1};
        const SubresourceExtent src_extent{.levels = 1, .layers = 1};
        const SubresourceRange dst_range{.base = dst_base, .extent = dst_extent};
        const SubresourceRange src_range{.base = src_base, .extent = src_extent};
        PixelFormat dst_format = dst.info.format;
        if (GetFormatType(src.info.format) == SurfaceType::DepthStencil &&
            GetFormatType(dst_format) == SurfaceType::ColorTexture &&
            BytesPerBlock(dst_format) == 4) {
            dst_format = PixelFormat::A8B8G8R8_UNORM;
        }
        const ImageViewInfo dst_view_info(ImageViewType::e2D, dst_format, dst_range);
        const ImageViewInfo src_view_info(ImageViewType::e2D, src.info.format, src_range);
        const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
        const ImageViewId src_view_id = FindOrEmplaceImageView(src_id, src_view_info);
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        [[maybe_unused]] const Extent3D expected_size{
            .width = (std::min)(dst_view.size.width, src_view.size.width),
            .height = (std::min)(dst_view.size.height, src_view.size.height),
            .depth = (std::min)(dst_view.size.depth, src_view.size.depth),
        };
        const Extent3D scaled_extent = [is_rescaled, expected_size]() {
            if (!is_rescaled) {
                return expected_size;
            }
            const auto& resolution = Settings::values.resolution_info;
            return Extent3D{
                .width = resolution.ScaleUp(expected_size.width),
                .height = resolution.ScaleUp(expected_size.height),
                .depth = expected_size.depth,
            };
        }();
        UNIMPLEMENTED_IF(copy.extent != scaled_extent);

        runtime.ConvertImage(dst_framebuffer, dst_view, src_view);
    }
}

template <class P>
void TextureCache<P>::BindRenderTarget(ImageViewId* old_id, ImageViewId new_id) {
    if (*old_id == new_id) {
        return;
    }
    if (new_id) {
        const ImageViewBase& old_view = slot_image_views[new_id];
        if (True(old_view.flags & ImageViewFlagBits::PreemtiveDownload)) {
            const PendingDownload new_download{true, 0, old_view.image_id,
                                               ImageMemoryGen(old_view.image_id), 0};
            uncommitted_downloads.emplace_back(new_download);
        }
    }
    *old_id = new_id;
}

template <class P>
std::pair<FramebufferId, ImageViewId> TextureCache<P>::RenderTargetFromImage(
    ImageId image_id, const ImageViewInfo& view_info) {
    const ImageViewId view_id = FindOrEmplaceImageView(image_id, view_info);
    const ImageBase& image = slot_images[image_id];
    const bool is_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool is_color = GetFormatType(image.info.format) == SurfaceType::ColorTexture;
    const ImageViewId color_view_id = is_color ? view_id : ImageViewId{};
    const ImageViewId depth_view_id = is_color ? ImageViewId{} : view_id;
    Extent3D extent = MipSize(image.info.size, view_info.range.base.level);
    if (is_rescaled) {
        const auto& resolution = Settings::values.resolution_info;
        extent.width = resolution.ScaleUp(extent.width);
        if (image.info.type == ImageType::e2D) {
            extent.height = resolution.ScaleUp(extent.height);
        }
    }
    const u32 num_samples = image.info.num_samples;
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    const FramebufferId framebuffer_id = GetFramebufferId(RenderTargets{
        .color_buffer_ids = {color_view_id},
        .depth_buffer_id = depth_view_id,
        .size = {extent.width >> samples_x, extent.height >> samples_y},
        .is_rescaled = is_rescaled,
    });
    return {framebuffer_id, view_id};
}

template <class P>
bool TextureCache<P>::IsFullClear(ImageViewId id) {
    if (!id) {
        return true;
    }
    const ImageViewBase& image_view = slot_image_views[id];
    const ImageBase& image = slot_images[image_view.image_id];
    const Extent3D size = image_view.size;
    const auto& regs = maxwell3d->regs;
    const auto& scissor = regs.scissor_test[0];
    if (image.info.resources.levels > 1 || image.info.resources.layers > 1) {
        // Images with multiple resources can't be cleared in a single call
        return false;
    }
    if (regs.clear_control.use_scissor == 0) {
        // If scissor testing is disabled, the clear is always full
        return true;
    }
    // Make sure the clear covers all texels in the subresource
    return scissor.min_x == 0 && scissor.min_y == 0 && scissor.max_x >= size.width &&
           scissor.max_y >= size.height;
}

template <class P>
void TextureCache<P>::CreateChannel(struct Tegra::Control::ChannelState& channel) {
    VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo>::CreateChannel(channel);
    const auto it = channel_map.find(channel.bind_id);
    auto* this_state = &channel_storage[it->second];
    const auto& this_as_ref = address_spaces[channel.memory_manager->GetID()];
    this_state->gpu_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2];
    this_state->sparse_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2 + 1];
}

/// Bind a channel for execution.
template <class P>
void TextureCache<P>::OnGPUASRegister([[maybe_unused]] size_t map_id) {
    gpu_page_table_storage.emplace_back();
    gpu_page_table_storage.emplace_back();
}

} // namespace VideoCommon
