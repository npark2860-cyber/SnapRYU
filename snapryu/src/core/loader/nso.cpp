// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <string>
#include <unordered_map>
#include <openssl/evp.h>
#include <vector>

#include "common/cityhash.h"
#include "common/common_funcs.h"
#include "common/game_presets.h"
#include "common/hex_util.h"
#include "common/logging.h"
#include "common/lz4_compression.h"
#include "common/settings.h"
#include "common/swap.h"
#include "common/zbic.h"
#include "core/core.h"
#include "core/file_sys/patch_manager.h"
#include "core/hle/kernel/code_set.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/loader/fortune_weave_fps_patch.h"
#include "core/loader/nso.h"
#include "core/memory.h"

#ifdef HAS_NCE
#include "core/arm/nce/patcher.h"
#include "core/arm/nce/x18_site_patcher.h"
#include "core/arm/nce/nx2_probe.h"
#include "core/arm/nce/hwa_pool.h"
#if defined(SNAPRYU_NVN_HOST)
#include "core/arm/nce/oot_resolution.h"
#include "core/nvn/nvn_gate.h"
#include "core/nvn/sv1.h"
#include "core/nvn/nvn_layer.h"
#include "core/nvn/oot_profile.h"
#endif
#endif

namespace Loader {
namespace {
struct MODHeader {
    u32_le magic;
    u32_le dynamic_offset;
    u32_le bss_start_offset;
    u32_le bss_end_offset;
    u32_le eh_frame_hdr_start_offset;
    u32_le eh_frame_hdr_end_offset;
    u32_le module_offset; // Offset to runtime-generated module object. typically equal to .bss base
};
static_assert(sizeof(MODHeader) == 0x1c, "MODHeader has incorrect size.");

constexpr u32 PageAlignSize(u32 size) {
    return static_cast<u32>((size + Core::Memory::YUZU_PAGEMASK) & ~Core::Memory::YUZU_PAGEMASK);
}
} // Anonymous namespace

bool NSOHeader::IsSegmentCompressed(size_t segment_num) const {
    ASSERT_MSG(segment_num < 3, "Invalid segment {}", segment_num);
    return ((flags >> segment_num) & 1) != 0;
}

AppLoader_NSO::AppLoader_NSO(FileSys::VirtualFile file_) : AppLoader(std::move(file_)) {}

FileType AppLoader_NSO::IdentifyType(const FileSys::VirtualFile& in_file) {
    u32 magic = 0;
    if (in_file->ReadObject(&magic) != sizeof(magic)) {
        return FileType::Error;
    }

    if (Common::MakeMagic('N', 'S', 'O', '0') != magic) {
        return FileType::Error;
    }

    return FileType::NSO;
}

#ifdef HAS_NCE
namespace {
// titleplan: the text of each module when its NCE plan was made (planning pass), by module name
u64& PlannedTextHash(const std::string& name) {
    static std::unordered_map<std::string, u64> hashes;
    return hashes[name];
}
u64 TextHash(const std::vector<u8>& memory, const Kernel::CodeSet::Segment& code) {
    return Common::CityHash64(reinterpret_cast<const char*>(memory.data() + code.offset), code.size);
}
} // namespace
#endif

namespace {
std::optional<u64> DynamicSymbolOffset(std::span<const u8> image, std::string_view wanted) {
    const auto read32 = [&](u64 at) -> std::optional<u32> {
        if (at + 4 > image.size()) return std::nullopt;
        u32 v;
        std::memcpy(&v, image.data() + at, 4);
        return v;
    };
    const auto mod0 = read32(4);
    if (!mod0 || *mod0 + 8 > image.size() || std::memcmp(image.data() + *mod0, "MOD0", 4) != 0) return std::nullopt;
    s32 dyn_rel;
    std::memcpy(&dyn_rel, image.data() + *mod0 + 4, 4);
    const u64 dynamic = static_cast<u64>(static_cast<s64>(*mod0) + dyn_rel);
    u64 symtab = 0, strtab = 0, hash = 0;
    for (u64 at = dynamic; at + 16 <= image.size(); at += 16) {
        s64 tag;
        u64 value;
        std::memcpy(&tag, image.data() + at, 8);
        std::memcpy(&value, image.data() + at + 8, 8);
        if (tag == 0) break;
        if (tag == 6 && !symtab) symtab = value;
        if (tag == 5 && !strtab) strtab = value;
        if (tag == 4 && !hash) hash = value;
    }
    const auto count = hash ? read32(hash + 4) : std::nullopt;
    if (!symtab || !strtab || !count) return std::nullopt;
    for (u64 i = 0; i < *count; ++i) {
        const u64 sym = symtab + i * 24;
        if (sym + 24 > image.size()) return std::nullopt;
        u32 name_off;
        u16 section;
        u64 value;
        std::memcpy(&name_off, image.data() + sym, 4);
        std::memcpy(&section, image.data() + sym + 6, 2);
        std::memcpy(&value, image.data() + sym + 8, 8);
        const u64 name_at = strtab + name_off;
        if (section == 0 || !value || name_at + wanted.size() + 1 > image.size()) continue;
        if (std::memcmp(image.data() + name_at, wanted.data(), wanted.size()) == 0 && image[name_at + wanted.size()] == 0) return value;
    }
    return std::nullopt;
}
} // namespace

std::optional<VAddr> AppLoader_NSO::LoadModule(Kernel::KProcess& process, Core::System& system, const FileSys::VfsFile& nso_file, VAddr load_base, bool should_pass_arguments, bool load_into_process, std::optional<FileSys::PatchManager> pm, std::vector<Core::NCE::Patcher>* patches, s32 patch_index, u64 planning_program_id) {
    if (nso_file.GetSize() < sizeof(NSOHeader))
        return std::nullopt;
    NSOHeader nso_header{};
    if (sizeof(NSOHeader) != nso_file.ReadObject(&nso_header))
        return std::nullopt;
    if (nso_header.magic != Common::MakeMagic('N', 'S', 'O', '0'))
        return std::nullopt;
    if (nso_header.segments.empty())
        return std::nullopt;

    // Allocate some space at the beginning if we are patching in PreText mode.
    const size_t module_start = [&]() -> size_t {
#ifdef HAS_NCE
        if (patches && load_into_process) {
            auto* patch = &patches->operator[](patch_index);
            if (patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
                return patch->GetSectionSize();
            } else if (patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
                return patch->GetPreSectionSize();
            }
        }
#endif
        return 0;
    }();

    auto const last_segment_it = &nso_header.segments[nso_header.segments.size() - 1];
    // Build program image directly in codeset memory :)
    Kernel::CodeSet codeset;
    codeset.memory.resize(module_start + last_segment_it->location + last_segment_it->size);
    std::vector<u8> compressed_data;
    for (size_t i = 0; i < nso_header.segments.size(); ++i) {
        const auto& segment = nso_header.segments[i];
        const bool compressed = nso_header.IsSegmentCompressed(i);
        const bool zbic = compressed && (nso_header.flags & (1U << 7)) != 0;
        const size_t stored = compressed ? nso_header.segments_compressed_size[i] : segment.size;
        const size_t address = module_start + segment.location;
        const size_t size = segment.size;
        if (segment.offset > nso_file.GetSize() || stored > nso_file.GetSize() - segment.offset ||
            address > codeset.memory.size() || size > codeset.memory.size() - address) {
            LOG_ERROR(Loader, "NSO {} segment {} exceeds file or image bounds", nso_file.GetName(), i);
            return std::nullopt;
        }

        auto* destination = codeset.memory.data() + address;
        if (compressed) {
            compressed_data.resize(stored);
        }
        auto* input = compressed ? compressed_data.data() : destination;
        if (stored && nso_file.Read(input, stored, segment.offset) != stored) {
            LOG_ERROR(Loader, "NSO {} segment {} short read (expected {} bytes)", nso_file.GetName(), i, stored);
            return std::nullopt;
        }
        if (compressed) {
            const bool valid = zbic ? snapryu_decode_zbic(destination, size, input, stored)
                                    : stored <= std::numeric_limits<int>::max() &&
                                      size <= std::numeric_limits<int>::max() &&
                                      Common::Compression::DecompressDataLZ4(destination, size, input, stored) ==
                                          static_cast<int>(size);
            if (!valid) {
                LOG_ERROR(Loader, "NSO {} segment {} {} decode failed ({} bytes, expected {} bytes)",
                          nso_file.GetName(), i, zbic ? "ZBIC" : "LZ4", stored, size);
                return std::nullopt;
            }
        }
        if (zbic && (nso_header.flags & (1U << (3 + i))) != 0) {
            NSOHeader::SHA256Hash digest{};
            unsigned int length{};
            if (EVP_Digest(destination, size, digest.data(), &length, EVP_sha256(), nullptr) != 1 ||
                length != digest.size() || digest != nso_header.segment_hashes[i]) {
                LOG_ERROR(Loader, "NSO {} segment {} ZBIC SHA-256 mismatch", nso_file.GetName(), i);
                return std::nullopt;
            }
        }
        codeset.segments[i].addr = address;
        codeset.segments[i].offset = address;
        codeset.segments[i].size = static_cast<u32>(size);
    }

    if (should_pass_arguments && !Settings::values.program_args.GetValue().empty()) {
        const auto arg_data{Settings::values.program_args.GetValue()};

        codeset.DataSegment().size += NSO_ARGUMENT_DATA_ALLOCATION_SIZE;
        NSOArgumentHeader args_header{NSO_ARGUMENT_DATA_ALLOCATION_SIZE, static_cast<u32_le>(arg_data.size()), {}};
        const auto end_offset = codeset.memory.size();
        codeset.memory.resize(u32(codeset.memory.size()) + NSO_ARGUMENT_DATA_ALLOCATION_SIZE);
        std::memcpy(codeset.memory.data() + end_offset, &args_header, sizeof(NSOArgumentHeader));
        std::memcpy(codeset.memory.data() + end_offset + sizeof(NSOArgumentHeader), arg_data.data(), arg_data.size());
    }

    codeset.DataSegment().size += nso_header.segments[2].bss_size;
    u32 image_size = PageAlignSize(u32(codeset.memory.size()) + nso_header.segments[2].bss_size);
    codeset.memory.resize(image_size);

    for (std::size_t i = 0; i < nso_header.segments.size(); ++i) {
        codeset.segments[i].size = PageAlignSize(codeset.segments[i].size);
    }

    // titleplan: the planning pass (load_into_process false, which runs PatchText) gets the program ID from metadata (deconstructed_rom_directory.cpp),
    // and title patches + IPS/IPSwitch patches go in on both passes so PatchText plans the exact patched text.
    // SNAPRYU_TITLE_PATCH_PLAN=0: old order (title patches only when loading)
    static const bool title_patch_plan = [] {
        const char* const v = std::getenv("SNAPRYU_TITLE_PATCH_PLAN");
        return v == nullptr || v[0] != '0';
    }();
    const u64 program_id = load_into_process ? process.GetProgramId() : (title_patch_plan ? planning_program_id : 0);
#if defined(HAS_NCE) && defined(SNAPRYU_NVN_HOST)
    const bool title_patch_nvn = title_patch_plan || Core::NvnLayer::Wanted();
#endif

    // Apply patches if necessary
    const auto name = nso_file.GetName();
    if (pm && (load_into_process || title_patch_plan) &&
        (pm->HasNSOPatch(nso_header.build_id, name) || (Settings::values.dump_nso && load_into_process))) {
        std::span<u8> patchable_section(codeset.memory.data() + module_start, codeset.memory.size() - module_start);
        std::vector<u8> pi_header(sizeof(NSOHeader) + patchable_section.size());
        std::memcpy(pi_header.data(), &nso_header, sizeof(NSOHeader));
        std::memcpy(pi_header.data() + sizeof(NSOHeader), patchable_section.data(),
                    patchable_section.size());

        pi_header = pm->PatchNSO(pi_header, name);

        std::copy(pi_header.begin() + sizeof(NSOHeader), pi_header.end(), patchable_section.data());
    }

    if (name == "sdk") {
        static const bool ounce_true = [] {
            const char* const v = std::getenv("SNAPRYU_OUNCE_TRUE");
            return v != nullptr && v[0] == '1';
        }();
        if (ounce_true) {
            constexpr u32 MovW0Zero = 0x2a1f03e0U;   // mov w0, wzr
            constexpr u32 Ret = 0xd65f03c0U;         // ret
            constexpr u32 MovW0One = 0x52800020U;    // mov w0, #1
            u8* const image = codeset.memory.data() + module_start;
            const std::span<const u8> view{image, codeset.memory.size() - module_start};
            const auto& text = nso_header.segments[0];
            const auto at = DynamicSymbolOffset(view, "_ZN2nn2pl16IsRunningOnOunceEv");
            u32 w0 = 0, w1 = 0;
            const bool in_text = at && *at + 8 <= static_cast<u64>(text.location) + text.size;
            if (in_text) {
                std::memcpy(&w0, image + *at, 4);
                std::memcpy(&w1, image + *at + 4, 4);
            }
            const bool patch = in_text && w0 == MovW0Zero && w1 == Ret;
            if (patch) {
                std::memcpy(image + *at, &MovW0One, 4);
            }
            if (load_into_process) {
                const std::string what = !at ? std::string{"not in the sdk's symbols, left as it is"}
                                       : patch ? fmt::format("at sdk+{:#x} now returns 1", *at)
                                               : fmt::format("at sdk+{:#x} is not 'mov w0, wzr; ret' ({:#010x} {:#010x}), left as it is", *at, w0, w1);
                LOG_INFO(Loader, "ouncetrue: nn::pl::IsRunningOnOunce {} (SNAPRYU_OUNCE_TRUE=1)", what);
            }
        }
    }

    // Super Mario Bros. Wonder S2 Edition (Program 1, build ec47e6f8): each model's resource heap is made from the size table's
    // budget plus 8 bytes (main+0x130514, adds w0, w8, #8). Give it 64 KB instead of 8 bytes beyond the table so the material pool's
    // management block fits and "start from the beginning" does not crash on nvnMemoryPoolGetFlags(NULL).
    // SNAPRYU_WONDER_HEAP_MARGIN=0: not patched
    if (name == "main" && program_id == 0x040015100B514001ULL) {
        static constexpr std::array<u8, 4> Build{0xec, 0x47, 0xe6, 0xf8};
        constexpr u64 Site = 0x130514;
        constexpr u32 SiteInsn = 0x31002100U;     // adds w0, w8, #8
        constexpr u32 MarginInsn = 0x31404100U;   // adds w0, w8, #0x10, lsl #12 (+64 KB)
        const char* const off = std::getenv("SNAPRYU_WONDER_HEAP_MARGIN");
        const auto& text = nso_header.segments[0];
        u8* const image = codeset.memory.data() + module_start;
        u32 word = 0;
        const bool in_text = Site + 4 <= static_cast<u64>(text.location) + text.size;
        if (in_text) {
            std::memcpy(&word, image + Site, sizeof word);
        }
        const bool site_ok = std::equal(Build.begin(), Build.end(), nso_header.build_id.begin()) && in_text && word == SiteInsn;
        if (site_ok && !(off && off[0] == '0')) {
            std::memcpy(image + Site, &MarginInsn, sizeof MarginInsn);
        }
        if (load_into_process) {
            LOG_INFO(Loader, "wonderheap: main+{:#x} {} (SNAPRYU_WONDER_HEAP_MARGIN)", Site,
                     !site_ok ? "not the expected build or word, left as it is" : (off && off[0] == '0') ? "left as it is (off)" : "model heaps get 64 KB beyond the size table");
        }
    }

    // Fire Emblem: Fortune's Weave (04007EF01F8AE000): redirect 30-FPS gameplay target stores to 60 FPS.
    // SNAPRYU_FE_60FPS=0 keeps the game's 30 FPS gameplay.
    if (name == "main" && program_id == FortuneWeaveProgramId) {
        const char* const fe_env = std::getenv("SNAPRYU_FE_60FPS");
        const bool fe_on = !(fe_env && fe_env[0] == '0');
        const auto& text = nso_header.segments[0];
        const u64 stub_limit = (std::min)(static_cast<u64>(text.location) + PageAlignSize(text.size),
                                          static_cast<u64>(nso_header.segments[1].location));
        std::span<u8> img_span{codeset.memory.data() + module_start, codeset.memory.size() - module_start};
        const auto fe = ApplyFortuneWeave60FpsPatch(img_span, text.location, text.size, stub_limit,
                                                    nso_header.segments[2].location, fe_on);
        if (load_into_process) {
            switch (fe.status) {
            case FortuneWeavePatchStatus::PatchedTrampoline:
                LOG_INFO(Loader,
                         "Fire Emblem Fortune's Weave: 60 FPS gameplay enabled ([main+{:#x}]+{:#x}, {} readers, {} store(s) redirected via stub main+{:#x}; SNAPRYU_FE_60FPS=0 for 30)",
                         fe.global_offset, fe.field_offset, fe.reader_count, fe.patched_sites, fe.stub_offset);
                break;
            case FortuneWeavePatchStatus::PatchedInPlace:
                LOG_INFO(Loader,
                         "Fire Emblem Fortune's Weave: 60 FPS gameplay enabled in-place ([main+{:#x}]+{:#x}, {} readers, {} store(s); SNAPRYU_FE_60FPS=0 for 30)",
                         fe.global_offset, fe.field_offset, fe.reader_count, fe.patched_sites);
                break;
            case FortuneWeavePatchStatus::Disabled:
                LOG_INFO(Loader,
                         "Fire Emblem Fortune's Weave: 60 FPS patch off via SNAPRYU_FE_60FPS=0 ([main+{:#x}]+{:#x}, {} readers)",
                         fe.global_offset, fe.field_offset, fe.reader_count);
                break;
            case FortuneWeavePatchStatus::Ambiguous:
                LOG_WARNING(Loader, "Fire Emblem Fortune's Weave: multiple FPS target candidates matched, left untouched");
                break;
            case FortuneWeavePatchStatus::NoStubRoom:
                LOG_WARNING(Loader,
                            "Fire Emblem Fortune's Weave: FPS target at [main+{:#x}]+{:#x} found, but no stub room in .text tail",
                            fe.global_offset, fe.field_offset);
                break;
            case FortuneWeavePatchStatus::NotFound:
                LOG_WARNING(Loader, "Fire Emblem Fortune's Weave: FPS target pattern not found, left untouched");
                break;
            }
        }
    }

    // Mario Kart World selects a 1- or 2-vblank frame mode in its main loop. Force its native
    // 30 FPS mode, or let it choose dynamically. In dynamic mode the game keeps a time account
    // (frame cost - interval * 16.67 ms) and advances 1 or 2 steps per frame, so it stays in real
    // time as long as the cost it reads is the real frame time: use the whole frame time and skip
    // the game's own wait for the second vblank, or every 2-step frame reads as 33 ms and the game
    // never leaves 30 FPS (found by SerkiGohan). Presents are then paced with interval 1.
    // Match the instruction sequences instead of relying on a title-version-specific address.
    const bool mkw_dynamic = Settings::values.mkw_dynamic_fps.GetValue();
    bool mkw_dynamic_fps_patch_applied = false;
    // mkwhold: with neither setting, hold the frame mode at 1 (interval 1, 60 fps) so host replay fence latency
    // does not bounce mode 0 between 1 and 2. SNAPRYU_MKW_HOLD=0: the game's own choice.
    static const bool mkw_hold = [] {
        const char* const e = std::getenv("SNAPRYU_MKW_HOLD");
        return e == nullptr || e[0] != '0';
    }();
    const bool mkw_hold_now = mkw_hold && !mkw_dynamic && !Settings::values.mkw_30fps.GetValue();
    if ((mkw_dynamic || Settings::values.mkw_30fps.GetValue() || mkw_hold_now) && name == "main" &&
        program_id == Settings::MarioKartWorldProgramId) {
        constexpr u32 ModeLoadInsn = 0xB9421268; // ldr w8, [x19, #0x210]
        const u32 mode = mkw_dynamic ? 0U : mkw_hold_now ? 1U : 2U;
        const u32 mode_instruction = 0x52800008U | (mode << 5); // mov w8, #mode
        const auto& text = nso_header.segments[0];
        u8* const code = codeset.memory.data() + module_start + text.location;
        const size_t count = text.size / sizeof(u32);
        const auto word = [code](size_t index) {
            u32 value;
            std::memcpy(&value, code + index * sizeof(u32), sizeof(value));
            return value;
        };
        size_t mode_site = 0;
        size_t mode_matches = 0;
        for (size_t i = 2; i + 8 < count; ++i) {
            if (word(i) != ModeLoadInsn || word(i - 2) != 0x6B01013F || // cmp w9, w1
                (word(i - 1) & 0xFF00001F) != 0x54000001 ||             // b.ne
                (word(i + 1) & 0xFF00001F) != 0x35000008) {             // cbnz w8
                continue;
            }
            for (size_t j = i + 2; j < i + 8; ++j) {
                if (word(j) == 0x52A84E08) { // mov w8, #60.0f
                    mode_site = i;
                    ++mode_matches;
                    break;
                }
            }
        }

        size_t frame_time_site = 0;
        size_t frame_time_matches = 0;
        if (mode_matches == 1 && mkw_dynamic) {
            for (size_t i = mode_site + 1; i < mode_site + 32 && i < count; ++i) {
                if ((word(i) & 0xFFFFFFE0) == 0xF9409660) { // ldr xN, [x19, #0x128]
                    frame_time_site = i;
                    ++frame_time_matches;
                }
            }
        }

        // The vsync function waits until 0.99 * interval / 60 s after the frame start:
        // ldr w8, [x19, #0x88] ; cmp w8, #2 ; b.lo <done> ; ucvtf ; mov w8, #60.0f
        size_t vblank_wait_site = 0;
        size_t vblank_wait_matches = 0;
        if (mkw_dynamic) {
            for (size_t i = 0; i + 4 < count; ++i) {
                if (word(i) == 0xB9408A68 && word(i + 1) == 0x7100091F &&
                    (word(i + 2) & 0xFF00001F) == 0x54000003 && word(i + 4) == 0x52A84E08) {
                    vblank_wait_site = i + 2;
                    ++vblank_wait_matches;
                }
            }
        }

        if (mode_matches == 1 &&
            (!mkw_dynamic || (frame_time_matches == 1 && vblank_wait_matches == 1))) {
            std::memcpy(code + mode_site * sizeof(u32), &mode_instruction,
                        sizeof(mode_instruction));
            if (mkw_dynamic) {
                const u32 whole_frame_time = 0xF9407660 | (word(frame_time_site) & 0x1F);
                std::memcpy(code + frame_time_site * sizeof(u32), &whole_frame_time,
                            sizeof(whole_frame_time));
                // b.lo -> b to the same target.
                const s32 offset = static_cast<s32>(word(vblank_wait_site) << 8) >> 13;
                const u32 branch = 0x14000000U | (static_cast<u32>(offset) & 0x03FFFFFFU);
                std::memcpy(code + vblank_wait_site * sizeof(u32), &branch, sizeof(branch));
                mkw_dynamic_fps_patch_applied = true;
            }
            if (load_into_process) {
                LOG_INFO(Loader, "Mario Kart World: {} FPS mode enabled (main+{:#x}){}",
                         mkw_dynamic ? "dynamic" : mkw_hold_now ? "60 (held)" : "30",
                         text.location + mode_site * sizeof(u32), mkw_hold_now ? ", SNAPRYU_MKW_HOLD=0 for the game's own choice" : "");
            }
        } else if (load_into_process) {
            LOG_WARNING(Loader,
                        "Mario Kart World FPS patch skipped (mode matches {}, frame-time matches "
                        "{}, vblank-wait matches {})",
                        mode_matches, frame_time_matches, vblank_wait_matches);
        }
    }

    // Hyrule Warriors' frame interval (core/hle/service/nx2_frame_interval.h). Its only copy into
    // the global is
    //   adrp x9, got; ...; ldr x9, [x9, #got]; ...; adrp x8, global; add x8, x8, #global;
    //   ldr w19, [x9]; str w19, [x8]
    // Nothing is patched; the present path writes both words with hyrule_dynamic_fps or
    // hyrule_30fps.
    u64 frame_interval_offset = 0;
    u64 frame_interval_source_offset = 0;
    if (name == "main" && process.GetProgramId() == Settings::HyruleWarriorsProgramId) {
        const auto& text = nso_header.segments[0];
        const u8* const image = codeset.memory.data() + module_start;
        const u64 image_end = codeset.memory.size() - module_start;
        const auto word = [image](u64 offset) {
            u32 value;
            std::memcpy(&value, image + offset, sizeof(value));
            return value;
        };
        const auto fits = [image_end](u64 offset, u64 size) {
            return image_end >= size && offset <= image_end - size;
        };
        const auto adrp_page = [](u64 pc, u32 insn) {
            s64 pages = static_cast<s64>((((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 3));
            if (pages & (s64{1} << 20)) {
                pages -= s64{1} << 21;
            }
            return (pc & ~u64{0xFFF}) + static_cast<u64>(pages * 0x1000);
        };
        size_t matches = 0;
        for (u64 pc = text.location + 32; pc + 8 <= text.location + text.size; pc += 4) {
            if (word(pc) != 0xB9400133 || word(pc + 4) != 0xB9000113) { // ldr w19, [x9]; str w19, [x8]
                continue;
            }
            const u32 adrp_global = word(pc - 8);
            const u32 add_global = word(pc - 4);
            const u32 adrp_got = word(pc - 32);
            const u32 ldr_got = word(pc - 24);
            if ((adrp_global & 0x9F00001F) != 0x90000008 || (add_global & 0xFFC003FF) != 0x91000108 ||
                (adrp_got & 0x9F00001F) != 0x90000009 || (ldr_got & 0xFFC003FF) != 0xF9400129) {
                continue;
            }
            ++matches;
            frame_interval_offset = adrp_page(pc - 8, adrp_global) + ((add_global >> 10) & 0xFFF);
            const u64 got = adrp_page(pc - 32, adrp_got) + ((ldr_got >> 10) & 0xFFF) * 8;
            frame_interval_source_offset = 0;
            if (fits(got, sizeof(u64))) {
                // Not relocated yet: the entry still holds the module-relative address.
                std::memcpy(&frame_interval_source_offset, image + got, sizeof(u64));
            }
        }
        if (matches == 1 && fits(frame_interval_offset, sizeof(u32)) &&
            frame_interval_source_offset != 0 && fits(frame_interval_source_offset, sizeof(u32))) {
            LOG_INFO(Loader, "Hyrule Warriors frame interval at main+{:#x} (from main+{:#x})",
                     frame_interval_offset, frame_interval_source_offset);
        } else {
            LOG_WARNING(Loader, "Hyrule Warriors frame interval not found ({} matches)", matches);
            frame_interval_offset = frame_interval_source_offset = 0;
        }
    }

    // r63 realtime: Donkey Kong Bananza v458752 on the NVN host path (the old host's dm/games/040074A01BF12000/patches.py, ported there from DKB Recomp's
    // "realtime"). The game's clocks step 60 / fps a frame for the present interval its controller picked, and the host holds no frame for that interval,
    // so a slow frame stepped less than the time it took: slow motion when the game runs slow. Eight sites take the frame time the host measures instead
    // (host dm/gfx/nvn/hle_nvn.c rt_step_tick at each present: state +0xc0 float, the present interval x 60, the mean of the last 5 frames, each 1/240 to
    // 1/15 s; +0xc4 u32 the same as whole frames a second; 0 = every stub runs the game's own instruction). The stubs and the state (0x220 bytes, 16-byte
    // aligned after the stubs: the offsets hle_nvn.c writes reach +0x21c) both go into the zero padding after the text segment, so the module's image and
    // size stay as they are (11-16: a page appended after the data segment instead hung DK before its first SVC). The guest only reads the state (+0xc0,
    // +0xc4); the host writes it through the backing (NvnLayer::SetRealtimeState). Every site's instruction and the padding are checked first: any mismatch
    // patches nothing. DM_REALTIME=0 (rt_step_tick) keeps the state 0
    u64 realtime_state_offset = 0;
#if defined(HAS_NCE) && defined(SNAPRYU_NVN_HOST)
    // On by default for Donkey Kong Bananza (11-16: the state in the text padding boots and stops the slow motion, NPARK confirmed; the appended page of the
    // first version hung DK before its first SVC). DM_REALTIME_PATCH=0 leaves the game's own steps. The sites are this build's: no other title has them
    const char* const realtime_env = std::getenv("DM_REALTIME_PATCH");
    const bool realtime_patch = realtime_env == nullptr || std::atoi(realtime_env) != 0;
    if (name == "main" && process.GetProgramId() == 0x040074A01BF12000ULL && Core::NvnLayer::Wanted() && load_into_process) {
        LOG_INFO(Loader, "realtime game step: {} for title {:016X} (on by default; DM_REALTIME_PATCH {}; DM_REALTIME_PATCH=0 turns it off)",
                 realtime_patch ? "on" : "off", process.GetProgramId(), realtime_env ? realtime_env : "unset");
    }
    if (name == "main" && program_id == 0x040074A01BF12000ULL && title_patch_nvn && realtime_patch) {
        static constexpr std::array<u8, 16> Build{0xE2, 0x5C, 0x90, 0xC1, 0xC1, 0x36, 0x63, 0x88,
                                                  0x85, 0x65, 0x9F, 0xD5, 0x5B, 0xF8, 0xA0, 0x3B};
        constexpr u64 Controller = 0x204a54;   // mov x0,x19 before the controller's rate call
        constexpr std::array<u64, 7> Clocks{0x1c8c9c, 0x2f2928, 0x2f2a80, 0x372060, 0x3722e0, 0x37232c, 0x6b8260};   // fdiv sD, s(60), s(fps)
        constexpr std::array<u32, 7> ClockInsn{0x1E201820, 0x1E201820, 0x1E201820, 0x1E201820, 0x1E201828, 0x1E201860, 0x1E201820};
        constexpr u64 StubBytes = 4 * (8 + 10 * Clocks.size());
        constexpr u64 StateBytes = 0x220;
        const auto& text = nso_header.segments[0];
        u8* const image = codeset.memory.data() + module_start;   // module-relative offsets from here
        const auto rd = [image](u64 o) { u32 v; std::memcpy(&v, image + o, sizeof v); return v; };
        const auto wr = [image](u64 o, u32 v) { std::memcpy(image + o, &v, sizeof v); };
        const auto b = [](u64 from, u64 to) { return 0x14000000U | (static_cast<u32>((static_cast<s64>(to) - static_cast<s64>(from)) >> 2) & 0x03FFFFFFU); };
        const auto cbz = [](u32 rt, u64 from, u64 to) { return 0x34000000U | ((static_cast<u32>((static_cast<s64>(to) - static_cast<s64>(from)) >> 2) & 0x7FFFFU) << 5) | rt; };
        const auto ldrw = [](u32 t, u32 n, u32 off) { return 0xB9400000U | ((off / 4) << 10) | (n << 5) | t; };
        const auto adrp = [](u32 r, u64 pc, u64 target) {
            const u32 imm = static_cast<u32>(static_cast<s64>(target >> 12) - static_cast<s64>(pc >> 12)) & 0x1FFFFFU;
            return 0x90000000U | ((imm & 3) << 29) | ((imm >> 2) << 5) | r;
        };
        const u64 stub = (static_cast<u64>(text.location) + text.size + 3) & ~u64{3};
        const u64 stub_limit = (std::min)(static_cast<u64>(text.location) + PageAlignSize(text.size), static_cast<u64>(nso_header.segments[1].location));
        const u64 state = (stub + StubBytes + 15) & ~u64{15};   // in the padding, after the stubs
        int sites_ok = std::equal(Build.begin(), Build.end(), nso_header.build_id.begin()) && rd(Controller) == 0xAA1303E0U;
        for (size_t i = 0; i < Clocks.size(); ++i) {
            sites_ok += rd(Clocks[i]) == ClockInsn[i];
        }
        bool room = state + StateBytes <= stub_limit && (module_start & 0xFFF) == 0;
        for (u64 o = stub; room && o < state + StateBytes; o += 4) {
            room = rd(o) == 0;
        }
        if (sites_ok == 8 && room) {
            const u32 ps = static_cast<u32>(state & 0xFFF);   // the state's offset in the page ADRP gives (ldr reaches it and the fields after it)
            // The controller's rate: the host's whole frames a second go to its +0x50 and +0x54 before its rate call (x8 is dead there)
            u64 s = stub;
            wr(s, adrp(8, s, state)); wr(s + 4, ldrw(8, 8, ps + 0xc4)); wr(s + 8, cbz(8, s + 8, s + 0x18)); wr(s + 0xc, 0x2A0803E1U);
            wr(s + 0x10, 0xB9005281U); wr(s + 0x14, 0xB9005681U); wr(s + 0x18, 0xAA1303E0U); wr(s + 0x1c, b(s + 0x1c, Controller + 4));
            wr(Controller, b(Controller, s));
            s += 0x20;
            // The clocks: fdiv sD, s60, s(fps) becomes the host's step x 60 (state +0xc0); x9 saved on the stack, the flags left alone (cbz)
            for (const u64 off : Clocks) {
                const u32 orig = rd(off);
                wr(s, 0xF81F0FE9U); wr(s + 4, adrp(9, s + 4, state)); wr(s + 8, ldrw(9, 9, ps + 0xc0)); wr(s + 0xc, cbz(9, s + 0xc, s + 0x1c));
                wr(s + 0x10, 0x1E270000U | (9U << 5) | (orig & 0x1F)); wr(s + 0x14, 0xF84107E9U); wr(s + 0x18, b(s + 0x18, off + 4));
                wr(s + 0x1c, 0xF84107E9U); wr(s + 0x20, orig); wr(s + 0x24, b(s + 0x24, off + 4));
                wr(off, b(off, s));
                s += 0x28;
            }
            realtime_state_offset = state;
            if (load_into_process) {
                LOG_INFO(Loader, "realtime game step: 8/8 sites patched (stubs at main+{:#x}), state at main+{:#x}", stub, state);
            }
        } else if (load_into_process) {
            LOG_WARNING(Loader, "realtime game step: not installed ({}/8 sites as expected, stub room {}); Donkey Kong Bananza keeps its own steps", sites_ok, room);
        }
    }
    // dkhold (Donkey Kong Bananza v458752): hold dynamic interval candidate at minimum (1) instead of interval + 1 at main+0x204abc,
    // preventing host replay latency from pushing the frame-rate controller to 30 fps while keeping fixed-interval cutscenes untouched.
    // DM_DK_HOLD=0: the game's own controller.
    // bak124 (12-07): with LSFG frame generation on at load (Settings frame_gen) the candidate is held at 2 instead (mov w9, #2): LSFG keeps the
    // game near 30, and held at 1 the game expected 60 (12-07 stop-motion); left alone (DM_DK_HOLD=0) it switched 2 -> 1 -> 2 about once a second.
    // DM_DK_HOLD=1 / 2 force the hold at 1 / 2, 0 leaves the game's own. The hotkey pause of LSFG later in the run does not change it.
    if (name == "main" && program_id == 0x040074A01BF12000ULL && title_patch_nvn) {
        static constexpr std::array<u8, 16> Build{0xE2, 0x5C, 0x90, 0xC1, 0xC1, 0x36, 0x63, 0x88,
                                                  0x85, 0x65, 0x9F, 0xD5, 0x5B, 0xF8, 0xA0, 0x3B};
        constexpr u64 Site = 0x204abc;
        constexpr u32 SiteInsn = 0x1A89A569U;   // csinc w9, w11, w9, ge
        constexpr u32 Hold1Insn = 0x2A0803E9U;  // mov w9, w8
        constexpr u32 Hold2Insn = 0x52800049U;  // mov w9, #2 (bak124)
        const char* const he = std::getenv("DM_DK_HOLD");
        const bool lsfg_at_load = Settings::values.frame_gen.GetValue();
        const int hold_mode = (he && *he == '0') ? 0 : (he && *he == '1') ? 1 : (he && *he == '2') ? 2 : lsfg_at_load ? 2 : 1;
        const bool hold_on = hold_mode != 0;
        const u32 HoldInsn = hold_mode == 2 ? Hold2Insn : Hold1Insn;
        const auto& text = nso_header.segments[0];
        u8* const image = codeset.memory.data() + module_start;
        u32 word = 0;
        const bool in_text = Site + 4 <= text.location + text.size;
        if (in_text) {
            std::memcpy(&word, image + Site, sizeof word);
        }
        const bool site_ok = std::equal(Build.begin(), Build.end(), nso_header.build_id.begin()) && in_text && word == SiteInsn;
        if (hold_on && site_ok) {
            std::memcpy(image + Site, &HoldInsn, sizeof HoldInsn);
        }
        if (load_into_process) {
            LOG_INFO(Loader, "dkhold: frame-rate controller at main+{:#x} {} (word {:#010x}, csinc w9,w11,w9,ge is {:#010x}; DM_DK_HOLD=0 off, =1 / =2 force)", Site,
                     !hold_on ? "left as the game's (DM_DK_HOLD=0)" : !site_ok ? "not patched: another build or word"
                     : hold_mode == 2 ? (he ? "held at interval 2 (bak124, DM_DK_HOLD=2)" : "held at interval 2 (bak124: LSFG frame generation on at load)")
                     : (he ? "held at interval 1 (DM_DK_HOLD=1)" : "held at interval 1 (LSFG off at load)"), word, SiteInsn);
        }
    }
    // ootspeed (Ocarina of Time Switch 2, build e0f3ccfa): prevent slow motion below 60 fps by taking max(s1 / s0, s1 * measured_frame_time)
    // from state +0xc8 (written by hle_nvn.c rt_step_tick). DM_REALTIME_PATCH=0 leaves the game's own step.
    if (name == "main" && process.GetProgramId() == 0x0400486024DEC000ULL && Core::NvnLayer::Wanted() && load_into_process) {
        LOG_INFO(Loader, "ootspeed: realtime game step {} for Ocarina of Time (DM_REALTIME_PATCH=0 turns it off)", realtime_patch ? "on" : "off");
    }
    if (name == "main" && program_id == 0x0400486024DEC000ULL && title_patch_nvn && realtime_patch) {
        static constexpr std::array<u8, 16> Build{0xE0, 0xF3, 0xCC, 0xFA, 0xF5, 0x00, 0x65, 0xAE,
                                                  0x4E, 0xA0, 0x1E, 0xB5, 0xAE, 0xB1, 0x3B, 0x1A};
        constexpr u64 Site = 0x6e6cc4;
        constexpr u32 SiteInsn = 0x1E201828U;   // fdiv s8, s1, s0
        constexpr u64 StubBytes = 4 * 6;
        constexpr u64 StateBytes = 0x220;
        const auto& text = nso_header.segments[0];
        u8* const image = codeset.memory.data() + module_start;
        const auto rd = [image](u64 o) { u32 v; std::memcpy(&v, image + o, sizeof v); return v; };
        const auto wr = [image](u64 o, u32 v) { std::memcpy(image + o, &v, sizeof v); };
        const auto b = [](u64 from, u64 to) { return 0x14000000U | (static_cast<u32>((static_cast<s64>(to) - static_cast<s64>(from)) >> 2) & 0x03FFFFFFU); };
        const auto adrp = [](u32 r, u64 pc, u64 target) {
            const u32 imm = static_cast<u32>(static_cast<s64>(target >> 12) - static_cast<s64>(pc >> 12)) & 0x1FFFFFU;
            return 0x90000000U | ((imm & 3) << 29) | ((imm >> 2) << 5) | r;
        };
        const u64 stub = (static_cast<u64>(text.location) + text.size + 3) & ~u64{3};
        const u64 stub_limit = (std::min)(static_cast<u64>(text.location) + PageAlignSize(text.size), static_cast<u64>(nso_header.segments[1].location));
        const u64 state = (stub + StubBytes + 15) & ~u64{15};
        const bool site_ok = std::equal(Build.begin(), Build.end(), nso_header.build_id.begin()) && Site + 4 <= text.location + text.size && rd(Site) == SiteInsn;
        bool room = state + StateBytes <= stub_limit && (module_start & 0xFFF) == 0;
        for (u64 o = stub; room && o < state + StateBytes; o += 4) {
            room = rd(o) == 0;
        }
        if (site_ok && room) {
            const u32 ps = static_cast<u32>(state & 0xFFF) + 0xc8;
            u64 s = stub;
            wr(s, SiteInsn);
            wr(s + 4, adrp(16, s + 4, state));
            wr(s + 8, 0xBD400000U | ((ps / 4) << 10) | (16U << 5) | 0U);
            wr(s + 0xc, 0x1E210800U);
            wr(s + 0x10, 0x1E204908U);
            wr(s + 0x14, b(s + 0x14, Site + 4));
            wr(Site, b(Site, s));
            realtime_state_offset = state;
            if (load_into_process) {
                LOG_INFO(Loader, "ootspeed: main+{:#x} patched (stub main+{:#x}, state main+{:#x})", Site, stub, state);
            }
        } else if (load_into_process) {
            LOG_WARNING(Loader, "ootspeed: not installed (build and site {}, stub room {}); Ocarina of Time keeps its own step", site_ok ? "as expected" : "differ", room);
        }
    }
    // Apply the same word changes during planning and loading. title_patch_nvn alone
    // also admits emulation and must not enable Longshot.
    bool oot_longshot = false;
    bool oot_720 = false;
    bool oot_fixed = false;
    if (program_id == Common::OotLongshot::ProgramId && name == "main") {
        const auto mode = Common::OotLongshot::requested.load();
        const bool eligible = Common::OotLongshot::Eligible(
            name, program_id, nso_header.build_id, patches && Settings::IsNceEnabled(),
            Core::NvnLayer::Wanted() && Settings::CurrentProgramIsSwitch2(), title_patch_plan, mode);
        const auto& [text, ro, data] = nso_header.segments;
        if (eligible && (module_start & 0xfff) == 0) {
            const bool docked = Settings::IsDockedMode();
            oot_720 = Common::OotLongshot::Uses720p(mode, docked);
            oot_fixed = mode != Common::OotLongshot::Mode::Auto;
            oot_longshot = Core::NCE::OotResolution::Install(
                std::span{codeset.memory}.subspan(module_start),
                {text.location, text.size, ro.location, data.location, data.size, data.bss_size},
                mode, docked);
        }
        if (load_into_process) {
            LOG_INFO(Loader, "OoT Longshot: {} (3D mode {}, 0=dynamic, -1=off, eligible={})",
                     oot_longshot ? "verified" : "inactive", static_cast<int>(mode), eligible);
            if (eligible && !oot_longshot) {
                LOG_WARNING(Loader, "OoT Longshot: unexpected layout, instructions or padding, keeping stock behavior");
            }
        }
    }
#endif

#ifdef HAS_NCE
    // If we are computing the process code layout and using nce backend, patch.
    const auto& code = codeset.CodeSegment();
    auto* patch = patches ? &patches->operator[](patch_index) : nullptr;
    if (patch && name == "main") {
        const bool pool_retry = Core::NCE::HwaPool::Install(
            std::span{codeset.memory}.subspan(code.offset, code.size),
            nso_header.segments[0].size, nso_header.build_id);
        if (load_into_process && pool_retry) {
            LOG_INFO(Loader, "HWAoI pool-pressure retry installed=true");
        }
    }
    if (patch && !load_into_process) {
        //Set module ID using build_id from the NSO header
        patch->SetModuleID(nso_header.build_id);
#if defined(SNAPRYU_NVN_HOST)
        // NVN path (NVN_HOST_BRIDGE.md 4.1): the definitions of this module the patch takes over (empty off the NVN path)
        const auto nvn_hooks = Core::NvnLayer::PlanHooks(codeset.memory, code, name);
#else
        const std::vector<Core::NCE::EntryHook> nvn_hooks;
#endif
        PlannedTextHash(name) = TextHash(codeset.memory, code);   // titleplan: the text PatchText plans
        // Patch SVCs and MRS calls in the guest code
        while (!patch->PatchText(codeset.memory, code, nvn_hooks)) {
            patch = &patches->emplace_back();
            patch->SetModuleID(nso_header.build_id);  // In case the patcher is changed for big modules, the new patcher should also have the build_id
        }
    } else if (patch) {
#if defined(_WIN32)
        // Collect before ordinary NCE relocation rewrites operand-specific system-register sites.
        // The IMP-006 fallback owns only decoder-supported ordinary instructions touching guest x18.
        auto x18_sites = Core::NCE::X18SitePatcher::Collect(codeset.memory, code);
        Core::NCE::Nx2Probe::AddSites(name, load_base, codeset.memory, code, x18_sites);
#endif
        {   // titleplan: the text RelocateAndCopy branches into must be the text PatchText planned
            const u64 planned = PlannedTextHash(name), now = TextHash(codeset.memory, code);
            if (planned != now) {
                LOG_WARNING(Loader, "titleplan: {} text differs from the NCE plan (planned {:016x}, now {:016x}; an NSO patch or a title patch applied only when "
                            "loading): its svc/mrs/x18 changes are not NCE-patched", name, planned, now);
            } else if (name == "main") {
                LOG_INFO(Loader, "titleplan: main text as planned ({:016x}, title patches planned {})", now, title_patch_plan);
            }
        }

        // Relocate code patch and copy to the program image.
        // Save size before RelocateAndCopy (which may resize)
        const size_t size_before_relocate = codeset.memory.size();
        const bool relocated =
            patch->RelocateAndCopy(load_base, code, codeset.memory, &process.GetPostHandlers()
#if defined(_WIN32)
                                   , &process.GetWindowsPatchRecoveryForLoad()
#endif
                                   );
#if defined(SNAPRYU_NVN_HOST)
        Core::NvnLayer::KeepHookWords(name, std::span<const u8>{codeset.memory}.subspan(code.offset, code.size));
#endif
        if (relocated) {
            // Update patch section.
            auto& patch_segment = codeset.PatchSegment();
            auto& post_patch_segment = codeset.PostPatchSegment();
            const auto patch_mode = patch->GetPatchMode();
            if (patch_mode == Core::NCE::PatchMode::PreText) {
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else if (patch_mode == Core::NCE::PatchMode::Split) {
                // For Split-mode, we are using pre-patch buffer at start, post-patch buffer at end
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetPreSectionSize());
                post_patch_segment.addr = size_before_relocate;
                post_patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else {
                patch_segment.addr = image_size;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            }
        }

#if defined(_WIN32)
        // Apply after the regular NCE relocations so x18-sensitive sites are guaranteed to reach
        // the Windows fallback trap rather than a generated helper that assumes physical x18.
        Core::NCE::X18SitePatcher::Apply(Common::ProcessAddress{load_base}, code, codeset.memory,
                                         x18_sites, process.GetPostHandlers());
#endif
#if defined(SNAPRYU_NVN_HOST)
        // An x18 site patch must not replace a taken-over first instruction (the jump to the NVN gate)
        Core::NvnLayer::RestoreHookWords(name, std::span<u8>{codeset.memory}.subspan(code.offset, code.size),
                                         process.GetPostHandlers());
#endif

        // Refresh image_size to take account the patch section if it was added by RelocateAndCopy
        image_size = static_cast<u32>(codeset.memory.size());
    }
#endif

    // If we aren't actually loading (i.e. just computing the process code layout), we are done
    if (!load_into_process) {
#ifdef HAS_NCE
        // Ok, so for Split mode, we need to account for pre-patch and post-patch space
        // which will be added during RelocateAndCopy in the second pass. Where it crashed
        // in Android Studio at PreText. May be a better way. Works for now.
        if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
            return load_base + patch->GetPreSectionSize() + image_size + patch->GetSectionSize();
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
            return load_base + patch->GetSectionSize() + image_size;
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PostData) {
            return load_base + image_size + patch->GetSectionSize();
        }
#endif
        return load_base + image_size;
    }

#if defined(HAS_NCE) && defined(SNAPRYU_NVN_HOST)
    // sv1: where this module sits, for the guest thread dumps' module+offset
    Core::Sv1::NoteModule(name, load_base, image_size);
#endif

    // Apply cheats if they exist and the program has a valid title ID
    if (pm) {
        system.SetApplicationProcessBuildID(nso_header.build_id);
        const auto cheats = pm->CreateCheatList(nso_header.build_id);
        if (!cheats.empty()) {
            system.RegisterCheatList(cheats, nso_header.build_id, load_base, image_size);
        }
    }

#if SNAPRYU_DIAGNOSTICS
    // CPUW_TRACE (b71): where each module sits, so a guest pc or return address becomes a module
    // offset (segment addresses are relative to base).
    LOG_INFO(Render_Vulkan,
             "NSO_LAYOUT name={} build_id={} base={:#x} image_size={:#x} text={:#x}+{:#x} "
             "rodata={:#x}+{:#x} data={:#x}+{:#x}",
             name, Common::HexToString(nso_header.build_id), load_base, image_size,
             GetInteger(codeset.CodeSegment().addr), codeset.CodeSegment().size,
             GetInteger(codeset.RODataSegment().addr), codeset.RODataSegment().size,
             GetInteger(codeset.DataSegment().addr), codeset.DataSegment().size);
#endif
    if (const char* dump_dir = std::getenv("SNAPRYU_DUMP_MODULES"); dump_dir != nullptr && dump_dir[0] != 0) {
        const std::string path = std::string{dump_dir} + "\\" + nso_file.GetName() + ".bin";
        if (std::FILE* f = std::fopen(path.c_str(), "wb"); f != nullptr) {
            const size_t written = std::fwrite(codeset.memory.data(), 1, codeset.memory.size(), f);
            std::fclose(f);
            LOG_INFO(Loader, "Module {} image dumped to {} ({:#x} of {:#x} bytes; text {:#x}+{:#x}, rodata {:#x}+{:#x}, data {:#x}+{:#x})", nso_file.GetName(), path,
                     written, codeset.memory.size(), GetInteger(codeset.CodeSegment().addr), codeset.CodeSegment().size,
                     GetInteger(codeset.RODataSegment().addr), codeset.RODataSegment().size, GetInteger(codeset.DataSegment().addr),
                     codeset.DataSegment().size);
        } else {
            LOG_WARNING(Loader, "Module {}: could not write {}", nso_file.GetName(), path);
        }
    }
    // Load codeset for current process
    LOG_INFO(Loader, "Module {} loaded at {:#x} (size {:#x})", nso_file.GetName(), load_base, image_size);
    process.LoadModule(system.Kernel(), std::move(codeset), load_base);
#if defined(HAS_NCE) && defined(SNAPRYU_NVN_HOST)
    if (oot_longshot && Core::NvnLayer::Wanted()) {
        Core::NvnLayer::StartOotProfile(
            oot_fixed ? load_base + module_start + Core::NCE::OotResolution::Counter : 0, oot_720);
    }
#endif
    if (name == "main" && process.GetProgramId() == Settings::MarioKartWorldProgramId) {
        process.SetMkwDynamicFpsPatchApplied(mkw_dynamic_fps_patch_applied);
    }
    if (frame_interval_offset != 0) {
        process.SetFrameIntervalAddresses(load_base + module_start + frame_interval_offset,
                                          load_base + module_start + frame_interval_source_offset);
    }
#if defined(HAS_NCE) && defined(SNAPRYU_NVN_HOST)
    if (realtime_state_offset != 0 && Core::NvnLayer::Wanted()) {
        Core::NvnLayer::SetRealtimeState(load_base + module_start + realtime_state_offset);   // r63 realtime (above)
    }
#endif
    return load_base + image_size;
}

AppLoader_NSO::LoadResult AppLoader_NSO::Load(Kernel::KProcess& process, Core::System& system) {
    if (is_loaded) {
        return {ResultStatus::ErrorAlreadyLoaded, {}};
    }

    modules.clear();

    // Load module
    const VAddr base_address = GetInteger(process.GetEntryPoint());
    if (!LoadModule(process, system, *file, base_address, true, true)) {
        return {ResultStatus::ErrorLoadingNSO, {}};
    }

    modules.insert_or_assign(base_address, file->GetName());
    LOG_DEBUG(Loader, "loaded module {} @ {:#x}", file->GetName(), base_address);

    is_loaded = true;
    return {ResultStatus::Success, LoadParameters{Kernel::KThread::DefaultThreadPriority,
                                                  Core::Memory::DEFAULT_STACK_SIZE}};
}

ResultStatus AppLoader_NSO::ReadNSOModules(Modules& out_modules) {
    out_modules = this->modules;
    return ResultStatus::Success;
}

} // namespace Loader
