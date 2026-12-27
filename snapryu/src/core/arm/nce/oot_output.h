// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>

namespace Core::NCE::OotOutput {

using Word = std::uint32_t;
constexpr Word Begin = 0x3c46b00;
constexpr Word End = 0x3c46d00;
constexpr Word Framework = 0x1202ee0;
constexpr Word Display = 0x1087b8c;
constexpr Word Base = 0xe82ffc;
constexpr Word Fallback = 0xe8303c;
constexpr Word BaseStub = Begin + 21 * sizeof(Word);

constexpr Word Branch(Word from, Word to) {
    return 0x14000000u | (((to - from) >> 2) & 0x03ffffffu);
}

// Longshot's InstallOutputSizePatches C and D1 in one RX padding region.
// The guest's own config pointer is already in X1. Keep all scratch registers
// and NZCV intact and leave non-docked or already scaled dimensions untouched.
constexpr std::array<Word, 25> Code{
    0xaa0103f4, // mov x20, x1 (displaced instruction)
    0xa9bf47f0, // stp x16, x17, [sp, #-16]!
    0x92400a90, // and x16, x20, #7
    0xb5000210, // cbnz x16, restore
    0xd354fe90, // lsr x16, x20, #20
    0xb40001d0, // cbz x16, restore
    0xd367fe90, // lsr x16, x20, #39
    0xb5000190, // cbnz x16, restore
    0x91003e90, // add x16, x20, #15
    0xd367fe10, // lsr x16, x16, #39
    0xb5000130, // cbnz x16, restore
    0x29414690, // ldp w16, w17, [x20, #8]
    0x51280210, // sub w16, w16, #2560
    0x350000d0, // cbnz w16, restore
    0x51168231, // sub w17, w17, #1440
    0x35000091, // cbnz w17, restore
    0x5280a010, // mov w16, #1280
    0x52805a11, // mov w17, #720
    0x29014690, // stp w16, w17, [x20, #8]
    0xa8c147f0, // restore: ldp x16, x17, [sp], #16
    Branch(Begin + 20 * sizeof(Word), Display + 4),
    0x29406418, // ldp w24, w25, [x0] (displaced instruction)
    0x53017f18, // lsr w24, w24, #1
    0x53017f39, // lsr w25, w25, #1
    Branch(BaseStub + 3 * sizeof(Word), Base + 4),
};
static_assert(Begin + sizeof(Code) <= End && End < (1u << 27));

struct Edit {
    Word address, expected, replacement;
};

// B changes the framework window, D2 the fallback BaseResolution floats.
// Width and height are both halved, leaving the guest's RT heap unchanged.
constexpr std::array<Edit, 6> Edits{{
    {Framework,     0xd2814008, 0xd280a008}, // mov x8, #1280
    {Framework + 4, 0xf2c0b408, 0xf2c05a08}, // movk x8, #720, lsl #32
    {Display,       Code[0],    Branch(Display, Begin)},
    {Base,          Code[21],   Branch(Base, BaseStub)},
    {Fallback,      0x52a89e08, 0x52a88e08}, // mov w8, #960.0f bits
    {Fallback + 8,  0x52a890e8, 0x52a880e8}, // mov w8, #540.0f bits
}};

// The caller verifies title, main build, NCE/NVN2 and layout first. Never
// change the output size if another mod changed any of the coupled sites.
inline bool Install720(std::span<std::uint8_t> image) {
    if (image.size() < End) {
        return false;
    }
    const auto read = [image](Word addr) {
        Word word;
        std::memcpy(&word, image.data() + addr, sizeof(word));
        return word;
    };
    if (read(Framework + 8) != 0xf80142a8 || read(Fallback + 4) != 0xb90e5668 ||
        read(Fallback + 12) != 0x1e270100 || read(Fallback + 16) != 0xbd0e5a60 ||
        !std::ranges::all_of(Edits, [&](Edit e) { return read(e.address) == e.expected; }) ||
        !std::ranges::all_of(image.subspan(Begin, End - Begin), [](auto b) { return b == 0; })) {
        return false;
    }
    std::memcpy(image.data() + Begin, Code.data(), sizeof(Code));
    for (const auto& edit : Edits) {
        std::memcpy(image.data() + edit.address, &edit.replacement, sizeof(Word));
    }
    return true;
}

} // namespace Core::NCE::OotOutput
