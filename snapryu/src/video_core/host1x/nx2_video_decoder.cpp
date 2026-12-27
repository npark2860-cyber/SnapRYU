// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <set>

#include "common/logging.h"
#include "common/oot_longshot.h"
#include "common/settings.h"
#include "video_core/host1x/ffmpeg.h"
#include "video_core/host1x/h264_packet.h"
#include "video_core/host1x/nx2_video_decoder.h"

extern "C" {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#endif

#include <libavutil/buffer.h>
#include <libavutil/hwcontext.h>
#include <libswscale/swscale.h>
#if defined(HAS_DAV1D)
#include <dav1d/dav1d.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
}

namespace Tegra::Host1x {

namespace {

std::optional<NvdecCommon::VideoCodec> CodecFromMime(std::string_view mime) {
    if (mime.find("vp9") != std::string_view::npos) {
        return NvdecCommon::VideoCodec::VP9;
    }
    if (mime.find("vp8") != std::string_view::npos) {
        return NvdecCommon::VideoCodec::VP8;
    }
    // "video/av01" or "video/av1". FFmpeg decodes AV1 with libdav1d.
    if (mime.find("av01") != std::string_view::npos || mime.find("av1") != std::string_view::npos) {
        return NvdecCommon::VideoCodec::AV1;
    }
    if (mime.find("avc") != std::string_view::npos || mime.find("264") != std::string_view::npos) {
        return NvdecCommon::VideoCodec::H264;
    }
    return std::nullopt;
}

bool HasAnnexBStartCode(std::span<const u8> data) {
    return (data.size() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1) ||
           (data.size() >= 5 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1);
}

std::vector<u8> NormalizeH264Extradata(std::span<const u8> data) {
    if (data.empty()) {
        return {};
    }
    if (HasAnnexBStartCode(data)) {
        return {data.begin(), data.end()};
    }
    // Convert avcC configuration record to Annex-B SPS/PPS so FFmpeg stays in Annex-B packet mode,
    // matching H264PacketConverter on frame packets.
    if (data.size() >= 7 && data[0] == 1 && (data[4] & 0xFC) == 0xFC && (data[5] & 0xE0) == 0xE0) {
        std::vector<u8> out;
        constexpr std::array<u8, 4> start_code{0, 0, 0, 1};
        size_t pos = 5;
        const u8 num_sps = data[pos++] & 0x1F;
        for (u8 i = 0; i < num_sps && pos + 2 <= data.size(); ++i) {
            const u16 len = static_cast<u16>((data[pos] << 8) | data[pos + 1]);
            pos += 2;
            if (pos + len > data.size()) {
                return {data.begin(), data.end()};
            }
            out.insert(out.end(), start_code.begin(), start_code.end());
            out.insert(out.end(), data.begin() + pos, data.begin() + pos + len);
            pos += len;
        }
        if (pos < data.size()) {
            const u8 num_pps = data[pos++];
            for (u8 i = 0; i < num_pps && pos + 2 <= data.size(); ++i) {
                const u16 len = static_cast<u16>((data[pos] << 8) | data[pos + 1]);
                pos += 2;
                if (pos + len > data.size()) {
                    break;
                }
                out.insert(out.end(), start_code.begin(), start_code.end());
                out.insert(out.end(), data.begin() + pos, data.begin() + pos + len);
                pos += len;
            }
        }
        if (!out.empty()) {
            return out;
        }
    }
    std::vector<u8> out(data.begin(), data.end());
    H264PacketConverter converter;
    converter.Convert(out);
    return out;
}

} // namespace

bool IsH264Stream(std::span<const u8> data) {
    if (data.size() >= 4) {
        // Annex-B 3-byte start code: 00 00 01 <nal_header>
        if (data[0] == 0 && data[1] == 0 && data[2] == 1) {
            const u8 nal_type = data[3] & 0x1F;
            if ((data[3] & 0x80) == 0 && nal_type >= 1 && nal_type <= 23) {
                return true;
            }
        }
    }
    if (data.size() >= 5) {
        // Annex-B 4-byte start code: 00 00 00 01 <nal_header>
        if (data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1) {
            const u8 nal_type = data[4] & 0x1F;
            if ((data[4] & 0x80) == 0 && nal_type >= 1 && nal_type <= 23) {
                return true;
            }
        }
        // avcC / MP4 length-prefixed NAL unit: [u32 be length] <nal_header>
        const u32 nalu_len = (static_cast<u32>(data[0]) << 24) |
                             (static_cast<u32>(data[1]) << 16) |
                             (static_cast<u32>(data[2]) << 8) |
                             static_cast<u32>(data[3]);
        if (nalu_len > 0 && nalu_len <= data.size() - 4) {
            const u8 nal_type = data[4] & 0x1F;
            if ((data[4] & 0x80) == 0 && nal_type >= 1 && nal_type <= 23) {
                return true;
            }
        }
    }
    if (data.size() >= 7) {
        // avcC configuration record: version=1, profile, compat, level, lengthSizeMinusOne | 0xFC, numSPS | 0xE0
        if (data[0] == 1 && (data[4] & 0xFC) == 0xFC && (data[5] & 0xE0) == 0xE0 && (data[5] & 0x1F) > 0) {
            return true;
        }
    }
    return false;
}

struct Nx2VideoDecoder::Impl {
    std::string name;
    std::vector<u8> raw_extradata;
    std::vector<u8> extradata;
    bool is_h264{};
    bool prepend_extradata{};
    std::optional<FFmpeg::Decoder> decoder;
    std::optional<FFmpeg::HardwareContext> hardware;
    std::optional<FFmpeg::DecoderContext> context;
#if defined(HAS_DAV1D)
    Dav1dContext* dav1d{};
    bool use_dav1d{};
#endif
    SwsContext* scaler{};
    bool open{};
    H264PacketConverter h264_packets;
    /// Timestamps of submitted frames not yet output. Frames copied back from a host GPU decoder
    /// lose theirs and take the earliest one instead.
    std::multiset<u64> pending_pts;
    std::vector<u8> packet; ///< FFmpeg reads up to AV_INPUT_BUFFER_PADDING_SIZE past the data
    std::vector<u8> scratch;

    ~Impl() {
        sws_freeContext(scaler);
#if defined(HAS_DAV1D)
        if (dav1d != nullptr) {
            dav1d_close(&dav1d);
        }
#endif
        context.reset();
        hardware.reset();
    }

#if defined(HAS_DAV1D)
    void PushDav1dPicture(Dav1dPicture& pic, std::vector<Nx2Picture>* pictures) {
        if (pictures == nullptr) {
            dav1d_picture_unref(&pic);
            return;
        }
        AVPixelFormat pix_fmt = AV_PIX_FMT_NONE;
        switch (pic.p.layout) {
        case DAV1D_PIXEL_LAYOUT_I400:
            pix_fmt = pic.p.bpc == 8    ? AV_PIX_FMT_GRAY8
                      : pic.p.bpc == 10 ? AV_PIX_FMT_GRAY10LE
                      : pic.p.bpc == 12 ? AV_PIX_FMT_GRAY12LE
                                        : AV_PIX_FMT_NONE;
            break;
        case DAV1D_PIXEL_LAYOUT_I420:
            pix_fmt = pic.p.bpc == 8    ? AV_PIX_FMT_YUV420P
                      : pic.p.bpc == 10 ? AV_PIX_FMT_YUV420P10LE
                      : pic.p.bpc == 12 ? AV_PIX_FMT_YUV420P12LE
                                        : AV_PIX_FMT_NONE;
            break;
        case DAV1D_PIXEL_LAYOUT_I422:
            pix_fmt = pic.p.bpc == 8    ? AV_PIX_FMT_YUV422P
                      : pic.p.bpc == 10 ? AV_PIX_FMT_YUV422P10LE
                      : pic.p.bpc == 12 ? AV_PIX_FMT_YUV422P12LE
                                        : AV_PIX_FMT_NONE;
            break;
        case DAV1D_PIXEL_LAYOUT_I444:
            pix_fmt = pic.p.bpc == 8    ? AV_PIX_FMT_YUV444P
                      : pic.p.bpc == 10 ? AV_PIX_FMT_YUV444P10LE
                      : pic.p.bpc == 12 ? AV_PIX_FMT_YUV444P12LE
                                        : AV_PIX_FMT_NONE;
            break;
        }
        if (pix_fmt == AV_PIX_FMT_NONE || pic.p.w <= 0 || pic.p.h <= 0) {
            dav1d_picture_unref(&pic);
            return;
        }
        auto* held_pic = new Dav1dPicture(pic);
        std::memset(&pic, 0, sizeof(pic));

        auto frame = std::make_shared<FFmpeg::Frame>();
        AVFrame* const f = frame->GetFrame();
        f->buf[0] = av_buffer_create(
            static_cast<u8*>(held_pic->data[0]), 0,
            [](void* opaque, u8*) {
                auto* p = static_cast<Dav1dPicture*>(opaque);
                dav1d_picture_unref(p);
                delete p;
            },
            held_pic, AV_BUFFER_FLAG_READONLY);
        if (f->buf[0] == nullptr) {
            dav1d_picture_unref(held_pic);
            delete held_pic;
            return;
        }
        f->data[0] = static_cast<u8*>(held_pic->data[0]);
        f->data[1] = static_cast<u8*>(held_pic->data[1]);
        f->data[2] = static_cast<u8*>(held_pic->data[2]);
        f->linesize[0] = static_cast<int>(held_pic->stride[0]);
        f->linesize[1] = static_cast<int>(held_pic->stride[1]);
        f->linesize[2] = held_pic->p.layout == DAV1D_PIXEL_LAYOUT_I400
                             ? 0
                             : static_cast<int>(held_pic->stride[1]);
        f->width = held_pic->p.w;
        f->height = held_pic->p.h;
        f->format = pix_fmt;
        if (held_pic->seq_hdr != nullptr) {
            f->color_range = held_pic->seq_hdr->color_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            f->color_primaries = static_cast<AVColorPrimaries>(held_pic->seq_hdr->pri);
            f->color_trc = static_cast<AVColorTransferCharacteristic>(held_pic->seq_hdr->trc);
            f->colorspace = static_cast<AVColorSpace>(held_pic->seq_hdr->mtrx);
        }

        u64 out_pts{};
        if (held_pic->m.timestamp != (std::numeric_limits<s64>::min)()) {
            out_pts = static_cast<u64>(held_pic->m.timestamp);
            if (const auto it = pending_pts.find(out_pts); it != pending_pts.end()) {
                pending_pts.erase(it);
            }
        } else if (!pending_pts.empty()) {
            out_pts = *pending_pts.begin();
            pending_pts.erase(pending_pts.begin());
        }
        f->pts = static_cast<s64>(out_pts);
        f->best_effort_timestamp = static_cast<s64>(out_pts);
        pictures->push_back(
            {static_cast<u32>(f->width), static_cast<u32>(f->height), out_pts, std::move(frame)});
    }

    int ReceiveDav1d(std::vector<Nx2Picture>* pictures, bool single = false) {
        if (dav1d == nullptr) {
            return DAV1D_ERR(EAGAIN);
        }
        do {
            Dav1dPicture pic{};
            const int res = dav1d_get_picture(dav1d, &pic);
            if (res < 0) {
                if (res != DAV1D_ERR(EAGAIN)) {
                    LOG_WARNING(HW_GPU, "nx2 video: dav1d_get_picture error {}", res);
                }
                return res;
            }
            PushDav1dPicture(pic, pictures);
        } while (!single);
        return 0;
    }

    void TrackDav1dPts(u64 pts) {
        if (pending_pts.size() >= 64) {
            pending_pts.erase(pending_pts.begin());
        }
        pending_pts.insert(pts);
    }

    void SendDav1dPacket(std::span<const u8> data, u64 pts, std::vector<Nx2Picture>* pictures,
                         bool track_pts) {
        if (dav1d == nullptr || data.empty()) {
            return;
        }
        Dav1dData ddata{};
        u8* const buf = dav1d_data_create(&ddata, data.size());
        if (buf == nullptr) {
            LOG_ERROR(HW_GPU, "nx2 video: dav1d_data_create({}B) failed", data.size());
            return;
        }
        std::memcpy(buf, data.data(), data.size());
        if (track_pts) {
            ddata.m.timestamp = static_cast<s64>(pts);
        }
        if (Common::OotLongshot::Active()) {
            // Longshot: one picture per temporal unit. On EAGAIN we still own the same
            // input. Only a successful submission may contribute a fallback timestamp.
            int result = DAV1D_ERR(EAGAIN);
            for (int attempt = 0; attempt < 64; ++attempt) {
                result = dav1d_send_data(dav1d, &ddata);
                if (result == 0) {
                    if (track_pts) {
                        TrackDav1dPts(pts);
                    }
                    ReceiveDav1d(pictures, true);
                    return;
                }
                if (result != DAV1D_ERR(EAGAIN)) {
                    break;
                }
                // A second poll without another submission lets dav1d drain a delayed frame.
                if (ReceiveDav1d(pictures, true) == DAV1D_ERR(EAGAIN)) {
                    ReceiveDav1d(pictures, true);
                }
            }
            LOG_WARNING(HW_GPU, "nx2 video: OoT dav1d input not accepted (err {}, {}B, pts {})",
                        result, data.size(), pts);
            dav1d_data_unref(&ddata);
            return;
        }
        if (track_pts) {
            TrackDav1dPts(pts);
        }
        while (ddata.sz > 0) {
            const int send_res = dav1d_send_data(dav1d, &ddata);
            if (send_res < 0 && send_res != DAV1D_ERR(EAGAIN)) {
                LOG_WARNING(HW_GPU, "nx2 video: dav1d_send_data error {} ({}B, pts {})", send_res,
                            data.size(), pts);
                dav1d_data_unref(&ddata);
                break;
            }
            ReceiveDav1d(pictures);
            if (send_res == DAV1D_ERR(EAGAIN) && ddata.sz > 0) {
                Dav1dPicture extra{};
                if (dav1d_get_picture(dav1d, &extra) == 0) {
                    PushDav1dPicture(extra, pictures);
                } else {
                    dav1d_data_unref(&ddata);
                    break;
                }
            }
        }
        ReceiveDav1d(pictures);
    }

    void FeedDav1dExtradata() {
        if (dav1d == nullptr || raw_extradata.empty()) {
            return;
        }
        std::span<const u8> obus{raw_extradata};
        // ISO/IEC 14496-12 AV1CodecConfigurationRecord (av1C): marker=1, version=1 (0x81) + 3 bytes
        // followed by configOBUs. Raw AV1 OBUs always have obu_forbidden_bit (bit 7) == 0.
        if (obus.size() > 4 && obus[0] == 0x81) {
            obus = obus.subspan(4);
        } else if ((obus[0] & 0x80) != 0) {
            return;
        }
        SendDav1dPacket(obus, 0, nullptr, false);
    }
#endif

    void Receive(std::vector<Nx2Picture>& pictures) {
        while (auto frame = context->ReceiveFrame()) {
            const AVFrame* f = frame->GetFrame();
            const s64 stamp = f->best_effort_timestamp != AV_NOPTS_VALUE ? f->best_effort_timestamp
                                                                         : f->pts;
            u64 pts{};
            if (stamp != AV_NOPTS_VALUE) {
                pts = static_cast<u64>(stamp);
                if (const auto it = pending_pts.find(pts); it != pending_pts.end()) {
                    pending_pts.erase(it);
                }
            } else if (!pending_pts.empty()) {
                pts = *pending_pts.begin();
                pending_pts.erase(pending_pts.begin());
            }
            pictures.push_back({static_cast<u32>(f->width), static_cast<u32>(f->height), pts,
                                std::move(frame)});
        }
    }
};

Nx2VideoDecoder::Nx2VideoDecoder(std::string_view mime, std::span<const u8> extradata)
    : impl{std::make_unique<Impl>()} {
    impl->name = std::string{mime};
    impl->raw_extradata.assign(extradata.begin(), extradata.end());
    const auto start = std::chrono::steady_clock::now();
    const auto codec = CodecFromMime(mime);
    if (!codec) {
        LOG_ERROR(HW_GPU, "nx2 video: no decoder for codec \"{}\"", mime);
        return;
    }
    impl->is_h264 = (*codec == NvdecCommon::VideoCodec::H264);
    impl->extradata = impl->is_h264 ? NormalizeH264Extradata(extradata) : impl->raw_extradata;
    impl->prepend_extradata = impl->is_h264 && !impl->extradata.empty();
    impl->decoder.emplace(*codec);
    const bool has_ffmpeg_codec = impl->decoder->GetCodec() != nullptr;
    AVCodecContext* context = nullptr;
    std::string_view decoder_name;
    const bool gpu = Settings::values.nvdec_emulation.GetValue() == Settings::NvdecEmulation::Gpu;
    if (has_ffmpeg_codec) {
        impl->context.emplace(*impl->decoder);
        context = impl->context->GetCodecContext();
        decoder_name = impl->decoder->GetCodec()->name;
        if (gpu) {
            impl->hardware.emplace();
            impl->hardware->InitializeForDecoder(*impl->context, *impl->decoder);
        }
        impl->open = impl->context->OpenContext(*impl->decoder, impl->extradata);
    }
#if defined(HAS_DAV1D)
    if (!impl->open && *codec == NvdecCommon::VideoCodec::AV1) {
        impl->context.reset();
        impl->hardware.reset();
        Dav1dSettings settings{};
        dav1d_default_settings(&settings);
        settings.n_threads = 4;
        settings.max_frame_delay = 1;
        if (const int err = dav1d_open(&impl->dav1d, &settings); err == 0 && impl->dav1d != nullptr) {
            impl->use_dav1d = true;
            impl->open = true;
            impl->FeedDav1dExtradata();
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count();
            LOG_INFO(HW_GPU,
                     "nx2 video: \"{}\" decodes on the CPU with libdav1d {}, {} threads "
                     "(low-latency, extradata {}B), opened in {} ms",
                     mime, dav1d_version(), settings.n_threads, impl->raw_extradata.size(), ms);
            return;
        } else {
            LOG_ERROR(HW_GPU, "nx2 video: libdav1d failed to open for \"{}\" (err={})", mime, err);
        }
    }
#endif
    if (!has_ffmpeg_codec) {
        LOG_ERROR(HW_GPU, "nx2 video: FFmpeg has no decoder for \"{}\"", mime);
        return;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    if (!impl->open) {
        LOG_ERROR(HW_GPU, "nx2 video: {} failed to open for \"{}\"", decoder_name, mime);
    } else if (context->hw_device_ctx) {
        const auto* device =
            reinterpret_cast<const AVHWDeviceContext*>(context->hw_device_ctx->data);
        LOG_INFO(HW_GPU, "nx2 video: \"{}\" decodes on the GPU ({}) with {} (extradata {}B), opened in {} ms",
                 mime, av_hwdevice_get_type_name(device->type), decoder_name,
                 impl->extradata.size(), ms);
    } else {
        LOG_INFO(HW_GPU,
                 "nx2 video: \"{}\" decodes on the CPU with {}, {} threads ({}, extradata {}B), opened in {} ms",
                 mime, decoder_name,
                 context->thread_count ? std::to_string(context->thread_count) : "default",
                 gpu ? "no usable GPU decoder" : "NVDEC emulation is CPU",
                 impl->extradata.size(), ms);
    }
}

Nx2VideoDecoder::~Nx2VideoDecoder() = default;

bool Nx2VideoDecoder::IsOpen() const {
    return impl->open;
}

const std::string& Nx2VideoDecoder::Name() const {
    return impl->name;
}

const std::vector<u8>& Nx2VideoDecoder::Extradata() const {
    return impl->raw_extradata;
}

void Nx2VideoDecoder::Decode(std::span<const u8> data, u64 pts, std::vector<Nx2Picture>& pictures) {
    if (!impl->open || data.empty()) {
        return;
    }
#if defined(HAS_DAV1D)
    if (impl->use_dav1d) {
        impl->SendDav1dPacket(data, pts, &pictures, true);
        return;
    }
#endif
    impl->scratch.assign(data.begin(), data.end());

    // Convert MP4/avcC length-prefixed NALUs to Annex-B start codes for FFmpeg if needed.
    if (impl->is_h264) {
        impl->h264_packets.Convert(std::span<u8>{impl->scratch.data(), impl->scratch.size()});
    }

    const size_t prefix_len = impl->prepend_extradata ? impl->extradata.size() : 0;
    const size_t total_len = prefix_len + impl->scratch.size();
    impl->packet.assign(total_len + AV_INPUT_BUFFER_PADDING_SIZE, 0);
    if (prefix_len > 0) {
        std::memcpy(impl->packet.data(), impl->extradata.data(), prefix_len);
        impl->prepend_extradata = false;
    }
    std::memcpy(impl->packet.data() + prefix_len, impl->scratch.data(), impl->scratch.size());

    FFmpeg::Packet packet{std::span<const u8>{impl->packet.data(), total_len}};
    packet.GetPacket()->pts = static_cast<s64>(pts);
    // Hidden VP9 frames never come out: keep the set from growing over a long movie.
    if (impl->pending_pts.size() >= 64) {
        impl->pending_pts.erase(impl->pending_pts.begin());
    }
    impl->pending_pts.insert(pts);
    impl->context->SendPacket(packet);
    impl->Receive(pictures);
}

void Nx2VideoDecoder::Drain(std::vector<Nx2Picture>& pictures) {
    if (!impl->open) {
        return;
    }
#if defined(HAS_DAV1D)
    if (impl->use_dav1d) {
        impl->ReceiveDav1d(&pictures);
        Reset();
        return;
    }
#endif
    avcodec_send_packet(impl->context->GetCodecContext(), nullptr);
    impl->Receive(pictures);
    Reset();
}

void Nx2VideoDecoder::Reset() {
#if defined(HAS_DAV1D)
    if (impl->use_dav1d) {
        if (impl->dav1d != nullptr) {
            dav1d_flush(impl->dav1d);
            impl->FeedDav1dExtradata();
        }
        impl->pending_pts.clear();
        return;
    }
#endif
    if (impl->open) {
        avcodec_flush_buffers(impl->context->GetCodecContext());
    }
    impl->pending_pts.clear();
    impl->h264_packets.Reset();
    impl->prepend_extradata = impl->is_h264 && !impl->extradata.empty();
}

bool Nx2VideoDecoder::Render(const Nx2Picture& picture, Nx2PictureFormat format, u32 width,
                             u32 height, u64 pitch, u64 chroma_offset, std::span<u8> out) {
    const AVFrame* f = picture.frame->GetFrame();
    const bool planar = format == Nx2PictureFormat::Nv12;
    const u64 chroma_rows = (u64{height} + 1) / 2;
    const u64 min_pitch = planar ? ((u64{width} + 1) / 2) * 2 : u64{width} * 4;
    if (!width || !height || pitch < min_pitch || pitch > INT_MAX ||
        pitch > out.size() / height ||
        (planar && (chroma_offset < pitch * height || chroma_offset > out.size() ||
                    pitch > (out.size() - chroma_offset) / chroma_rows))) {
        return false;
    }
    const AVPixelFormat target = format == Nx2PictureFormat::Nv12    ? AV_PIX_FMT_NV12
                                 : format == Nx2PictureFormat::Rgba8 ? AV_PIX_FMT_RGBA
                                                                     : AV_PIX_FMT_BGRA;
    // Frames copied back from a host GPU decoder are already NV12. Copy them as they are:
    // FFmpeg 6.1's swscale leaves the chroma plane of an NV12 to NV12 copy at zero, which shows
    // the movies green.
    if (target == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_NV12 &&
        static_cast<u32>(f->width) == width && static_cast<u32>(f->height) == height) {
        for (u32 y = 0; y < height; ++y) {
            std::memcpy(out.data() + y * pitch, f->data[0] + y * f->linesize[0], width);
        }
        for (u32 y = 0; y < (height + 1) / 2; ++y) {
            std::memcpy(out.data() + chroma_offset + y * pitch, f->data[1] + y * f->linesize[1],
                        min_pitch);
        }
        return true;
    }
    if (target == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_YUV420P &&
        f->color_range != AVCOL_RANGE_JPEG && static_cast<u32>(f->width) == width &&
        static_cast<u32>(f->height) == height) {
        for (u32 y = 0; y < height; ++y) {
            std::memcpy(out.data() + y * pitch, f->data[0] + y * f->linesize[0], width);
        }
        const u32 chroma_width = static_cast<u32>(min_pitch / 2);
        for (u32 y = 0; y < (height + 1) / 2; ++y) {
            const u8* u = f->data[1] + y * f->linesize[1];
            const u8* v = f->data[2] + y * f->linesize[2];
            u8* dst = out.data() + chroma_offset + y * pitch;
            for (u32 x = 0; x < chroma_width; ++x) {
                dst[x * 2] = u[x];
                dst[x * 2 + 1] = v[x];
            }
        }
        return true;
    }
    impl->scaler = sws_getCachedContext(impl->scaler, f->width, f->height,
                                        static_cast<AVPixelFormat>(f->format),
                                        static_cast<int>(width), static_cast<int>(height), target,
                                        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (impl->scaler == nullptr) {
        LOG_ERROR(HW_GPU, "nx2 video: cannot convert {} to {}",
                  av_get_pix_fmt_name(static_cast<AVPixelFormat>(f->format)),
                  av_get_pix_fmt_name(target));
        return false;
    }
    // The stream's matrix and range; untagged HD video is BT.709.
    int space = SWS_CS_ITU601;
    if (f->colorspace == AVCOL_SPC_BT709 ||
        (f->colorspace == AVCOL_SPC_UNSPECIFIED && f->height >= 720)) {
        space = SWS_CS_ITU709;
    } else if (f->colorspace == AVCOL_SPC_BT2020_NCL || f->colorspace == AVCOL_SPC_BT2020_CL) {
        space = SWS_CS_BT2020;
    }
    const bool full_range_source = f->color_range == AVCOL_RANGE_JPEG ||
                                  f->format == AV_PIX_FMT_YUVJ420P ||
                                  f->format == AV_PIX_FMT_YUVJ422P ||
                                  f->format == AV_PIX_FMT_YUVJ444P ||
                                  f->format == AV_PIX_FMT_YUVJ440P ||
                                  f->format == AV_PIX_FMT_YUVJ411P;
    const int* coefficients = sws_getCoefficients(space);
    sws_setColorspaceDetails(impl->scaler, coefficients, full_range_source, coefficients,
                             format != Nx2PictureFormat::Nv12, 0, 1 << 16, 1 << 16);
    std::array<u8*, 4> planes{out.data(), nullptr, nullptr, nullptr};
    std::array<int, 4> strides{static_cast<int>(pitch), 0, 0, 0};
    if (format == Nx2PictureFormat::Nv12) {
        planes[1] = out.data() + chroma_offset;
        strides[1] = static_cast<int>(pitch);
    }
    return sws_scale(impl->scaler, f->data, f->linesize, 0, f->height, planes.data(), strides.data()) == static_cast<int>(height);
}

} // namespace Tegra::Host1x
