// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <oaknut/oaknut.hpp>
#include "common/oot_longshot.h"
#include "core/arm/nce/oot_output.h"

namespace Core::NCE::OotResolution {

using Common::OotLongshot::Mode;
using Word = std::uint32_t;
using Image = std::span<std::uint8_t>;

// OoT v131072. All addresses are module relative, independent of ASLR and NCE pre-text.
// The end of the mapped text page is well beyond ootspeed's stub and host-written state.
// Mutable counters live in the mapped data tail after the MOD0 BSS extent.
constexpr Word TextEnd = 0x3c461d0;
constexpr Word Rodata = 0x3c47000;
constexpr Word Stub = Rodata - 0x200;
constexpr Word CompactStub = Stub - 0x100;
constexpr Word CompactSite = 0x777278;
constexpr Word Data = 0x484d000;
constexpr Word Bss = 0x4d46b80;
constexpr Word BssEnd = 0x4e9a4c8;
constexpr Word Counter = 0x4e9b000;
constexpr Word LastCompact = Counter + 64;
constexpr Word ImageEnd = 0x4ea0000;
constexpr Word Mod = 0x3c4705c;
constexpr Word Warmup = 30;
constexpr Word Fixed = Warmup + 1;
constexpr Word FixedPath = 0x80640c;
constexpr Word DynamicSite = 0x805bd0;
constexpr Word ScaleSite = 0x806420;
constexpr Word RecomputeSite = 0x31d3efc;
constexpr Word FlagsSite = 0x31d3f08;
static_assert(TextEnd + 0x260 <= OotOutput::Begin && OotOutput::End == CompactStub &&
              Rodata < (1u << 27));
static_assert(BssEnd <= Counter && LastCompact + 8 <= ImageEnd && !(Counter & 4095));

struct Layout {
    Word text_offset, text_size, ro_offset, data_offset, data_size, bss_size;
};

struct Site {
    Word offset, expected;
};
constexpr std::array<Site, 4> Sites{{
    {DynamicSite, 0x360041e8},   // tbz w8, #0, FixedPath
    {ScaleSite, 0x52a7f009},     // mov w9, #0x3f800000
    {RecomputeSite, 0xb94e2e89}, // ldr w9, [x20, #0xe2c]
    {FlagsSite, 0xf9471288},     // ldr x8, [x20, #0xe20]
}};

inline bool Matches(Image image, const Layout& layout) {
    if (layout.text_offset != 0 || layout.text_size != TextEnd || layout.ro_offset != Rodata ||
        layout.data_offset != Data || layout.data_size != Bss - Data ||
        layout.bss_size != ImageEnd - Bss || image.size() != ImageEnd) {
        return false;
    }
    const auto read = [image](Word pc) {
        Word value;
        std::memcpy(&value, image.data() + pc, sizeof(value));
        return value;
    };
    if (read(4) != Mod || read(Mod) != 0x30444f4d || read(Mod + 8) != Bss - Mod ||
        read(Mod + 12) != BssEnd - Mod || read(Counter) != 0 || read(Counter + 4) != 0 ||
        read(Counter + 8) != 0 || read(Counter + 12) != 0 ||
        read(CompactSite) != 0x36080088 || read(LastCompact) || read(LastCompact + 4)) {
        return false;
    }
    return std::ranges::all_of(Sites, [&](Site site) { return read(site.offset) == site.expected; }) &&
           std::ranges::all_of(image.subspan(CompactStub, Rodata - CompactStub),
                               [](auto b) { return b == 0; });
}

inline void CounterPage(oaknut::VectorCodeGenerator& cg) {
    // ADRP x16, Counter. Both stubs occupy the same 4 KiB text page.
    constexpr Word pages = (Counter >> 12) - (Stub >> 12);
    cg.dw(0x90000010u | ((pages & 3) << 29) | ((pages >> 2) << 5));
}

// Longshot oot_tex_compact: defer a repeated request for one second, never
// interfere with the compaction operation. Let the normal NCE plan translate
// both MRS instructions using this boot's guest clock. No assumed tick rate.
inline std::vector<Word> CompactionCode() {
    using namespace oaknut::util;
    std::vector<Word> code;
    oaknut::VectorCodeGenerator cg(code);
    oaknut::Label skip, recent, claim;
    const auto resume = [&](Word offset) {
        cg.B(static_cast<std::ptrdiff_t>(CompactSite + offset) - CompactStub -
             static_cast<std::ptrdiff_t>(code.size() * sizeof(Word)));
    };
    const auto restore = [&] {
        cg.LDP(X16, X17, SP, 16);
        cg.LDP(X14, X15, SP, 0);
        cg.ADD(SP, SP, 32);
    };
    cg.TBZ(W8, 1, skip);
    cg.SUB(SP, SP, 32);
    cg.STP(X14, X15, SP, 0);
    cg.STP(X16, X17, SP, 16);
    CounterPage(cg);
    cg.ADD(X16, X16, LastCompact - Counter);
    cg.MRS(X14, oaknut::SystemReg::CNTVCT_EL0);
    cg.MRS(X15, oaknut::SystemReg::CNTFRQ_EL0);
    cg.LDAXR(X17, X16);
    cg.CBZ(X17, claim);
    cg.SUB(X17, X14, X17);
    cg.SUB(X17, X17, X15);
    cg.TBNZ(X17, 63, recent);
    cg.l(claim);
    cg.STLXR(W17, X14, X16);
    cg.CBNZ(W17, recent); // Another request won the race. Try again next frame.
    restore();
    resume(4);
    cg.l(recent);
    cg.CLREX();
    restore();
    cg.l(skip);
    resume(16);
    return code;
}

// Longshot's InstallResolutionPatches and nn_vi.c warm-up, expressed entirely as
// guest instructions. No host pointer, extra mapped page or change to the NVN ABI.
inline bool Install(Image image, const Layout& layout, Mode mode, bool docked) {
    if (mode == Mode::Off || !Matches(image, layout)) {
        return false;
    }
    const auto compact = CompactionCode();
    if (compact.size() * sizeof(Word) > Stub - CompactStub) {
        return false;
    }
    const auto install_compact = [&] {
        constexpr Word branch = 0x14000000U | ((CompactStub - CompactSite) >> 2);
        std::memcpy(image.data() + CompactStub, compact.data(), compact.size() * sizeof(Word));
        std::memcpy(image.data() + CompactSite, &branch, sizeof(branch));
    };
    if (mode == Mode::Auto) {
        install_compact();
        return true; // Leave the game's dynamic resolution intact.
    }
    if (mode != Mode::Performance && mode != Mode::Reduced && mode != Mode::Full) {
        return false;
    }

    using namespace oaknut::util;
    std::vector<Word> code;
    oaknut::VectorCodeGenerator cg(code);
    std::array<Word, Sites.size()> branches{};
    const auto pc = [&] { return Stub + static_cast<Word>(code.size() * sizeof(Word)); };
    const auto enter = [&](size_t i) {
        branches[i] = 0x14000000U | ((pc() - Sites[i].offset) >> 2);
    };
    const auto resume = [&](Word dest) { cg.B(static_cast<std::ptrdiff_t>(dest) - pc()); };
    const auto check_fixed = [&](oaknut::Label& original) {
        CounterPage(cg);
        cg.LDAR(W17, X16);
        cg.SUB(W17, W17, Fixed);
        cg.CBNZ(W17, original);
    };
    // Longshot's fixed stops only change the 3D input. Both reduced modes
    // use the same docked output and HUD throughout warmup and gameplay.
    const Word scale = std::bit_cast<Word>(static_cast<float>(mode) / 100.0f);

    // Count only dynamic fallthroughs. Latch on the next entry so the 30th
    // initialization runs with the original scale, flags and recompute behavior.
    enter(0);
    oaknut::Label retry, old_fixed, latch, go_fixed;
    cg.SUB(SP, SP, 32);
    cg.STP(X16, X17, SP, 0);
    cg.STR(X15, SP, 16);
    CounterPage(cg);
    cg.l(retry);
    cg.LDAXR(W17, X16);
    cg.SUB(W15, W17, Fixed);
    cg.CBZ(W15, old_fixed);
    cg.SUB(W15, W17, Warmup);
    cg.CBZ(W15, latch);
    cg.TBZ(W8, 0, old_fixed);
    cg.ADD(W17, W17, 1);
    cg.STLXR(W15, W17, X16);
    cg.CBNZ(W15, retry);
    const auto restore = [&] {
        cg.LDR(X15, SP, 16);
        cg.LDP(X16, X17, SP, 0);
        cg.ADD(SP, SP, 32);
    };
    restore();
    resume(DynamicSite + 4);
    cg.l(latch);
    cg.MOV(W17, Fixed);
    cg.STLXR(W15, W17, X16);
    cg.CBNZ(W15, retry);
    cg.B(go_fixed);
    cg.l(old_fixed);
    cg.CLREX();
    cg.l(go_fixed);
    restore();
    resume(FixedPath);

    enter(1);
    oaknut::Label keep_scale;
    cg.SUB(SP, SP, 16);
    cg.STP(X16, X17, SP, 0);
    cg.dw(Sites[1].expected);
    check_fixed(keep_scale);
    cg.MOV(W9, scale);
    cg.STR(W9, X16, 4); // Only recorded when the game executes the fixed path.
    cg.l(keep_scale);
    cg.LDP(X16, X17, SP, 0);
    cg.ADD(SP, SP, 16);
    resume(ScaleSite + 4);

    // Request a recompute only when |current - scale * e58 / e50| > 1e-4.
    // The zero-denominator path uses the requested scale directly.
    enter(2);
    oaknut::Label done, compare, unchanged;
    cg.SUB(SP, SP, 96);
    cg.STP(X16, X17, SP, 0);
    check_fixed(done);
    // Record the guest's actual scale, separate from the requested constant.
    cg.LDR(W17, X20, 0xe5c);
    cg.STR(W17, X16, 8);
    cg.LDR(W17, X20, 0xe58);
    cg.STR(W17, X16, 12);
    cg.MRS(X16, oaknut::SystemReg::NZCV);
    cg.MRS(X17, oaknut::SystemReg::FPSR);
    cg.STP(X16, X17, SP, 16);
    cg.STP(Q0, Q1, SP, 32);
    cg.STP(Q2, Q3, SP, 64);
    cg.LDR(S0, X20, 0xe5c);
    cg.MOV(W16, scale);
    cg.FMOV(S1, W16);
    cg.LDR(S2, X20, 0xe50);
    cg.FCMP(S2, 0.0);
    cg.B(oaknut::Cond::EQ, compare);
    cg.LDR(S3, X20, 0xe58);
    cg.FMUL(S1, S1, S3);
    cg.FDIV(S1, S1, S2);
    cg.l(compare);
    cg.FSUB(S0, S0, S1);
    cg.FABS(S0, S0);
    cg.MOV(W16, std::bit_cast<Word>(1e-4f));
    cg.FMOV(S1, W16);
    cg.FCMP(S0, S1);
    cg.B(oaknut::Cond::LE, unchanged);
    cg.ORR(X8, X8, 8);
    cg.l(unchanged);
    cg.LDP(Q2, Q3, SP, 64);
    cg.LDP(Q0, Q1, SP, 32);
    cg.LDP(X16, X17, SP, 16);
    cg.MSR(oaknut::SystemReg::FPSR, X17);
    cg.MSR(oaknut::SystemReg::NZCV, X16);
    cg.l(done);
    cg.LDP(X16, X17, SP, 0);
    cg.ADD(SP, SP, 96);
    cg.dw(Sites[2].expected);
    resume(RecomputeSite + 4);

    enter(3);
    oaknut::Label keep_flags;
    cg.SUB(SP, SP, 16);
    cg.STP(X16, X17, SP, 0);
    cg.dw(Sites[3].expected);
    check_fixed(keep_flags);
    cg.AND(X8, X8, ~0x18ULL);
    cg.l(keep_flags);
    cg.LDP(X16, X17, SP, 0);
    cg.ADD(SP, SP, 16);
    resume(FlagsSite + 4);

    // Check all sites before any write. The 720p output is for the 2560x1440
    // docked profile only. Keep the handheld game's own smaller base intact.
    if (pc() > Rodata) {
        return false;
    }
    if (Common::OotLongshot::Uses720p(mode, docked) && !OotOutput::Install720(image)) {
        return false;
    }
    install_compact();
    std::memcpy(image.data() + Stub, code.data(), code.size() * sizeof(Word));
    for (size_t i = 0; i < Sites.size(); ++i) {
        std::memcpy(image.data() + Sites[i].offset, &branches[i], sizeof(Word));
    }
    return true;
}

} // namespace Core::NCE::OotResolution
