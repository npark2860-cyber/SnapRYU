// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class Size : u64 {
    B32,
    B64,
    B96,
    B128,
};

enum class InterpolationMode : u64 {
    Pass,
    Multiply,
    Constant,
    Sc,
};

enum class SampleMode : u64 {
    Default,
    Centroid,
    Offset,
};

u32 NumElements(Size size) {
    switch (size) {
    case Size::B32:
        return 1;
    case Size::B64:
        return 2;
    case Size::B96:
        return 3;
    case Size::B128:
        return 4;
    }
    throw InvalidArgument("Invalid size {}", size);
}

template <typename F>
void HandleIndexed(TranslatorVisitor& v, IR::Reg index_reg, u32 num_elements, F&& f) {
    const IR::U32 index_value{v.X(index_reg)};
    for (u32 element = 0; element < num_elements; ++element) {
        const IR::U32 final_offset{
            element == 0 ? index_value : IR::U32{v.ir.IAdd(index_value, v.ir.Imm32(element * 4U))}};
        f(element, final_offset);
    }
}

} // Anonymous namespace

void TranslatorVisitor::ALD(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 10, u64> absolute_offset;
        BitField<20, 11, s64> relative_offset;
        BitField<39, 8, IR::Reg> vertex_reg;
        BitField<32, 1, u64> o;
        BitField<31, 1, u64> patch;
        BitField<47, 2, Size> size;
    } const ald{insn};

    const u64 offset{ald.absolute_offset.Value()};
    if (offset % 4 != 0) {
        throw NotImplementedException("Unaligned absolute offset {}", offset);
    }
    const IR::U32 vertex{X(ald.vertex_reg)};
    const u32 num_elements{NumElements(ald.size)};
    if (ald.index_reg == IR::Reg::RZ) {
        for (u32 element = 0; element < num_elements; ++element) {
            if (ald.patch != 0) {
                const IR::Patch patch{offset / 4 + element};
                F(ald.dest_reg + static_cast<int>(element), ir.GetPatch(patch));
            } else {
                const IR::Attribute attr{offset / 4 + element};
                F(ald.dest_reg + static_cast<int>(element), ir.GetAttribute(attr, vertex));
            }
        }
        return;
    }
    if (ald.patch != 0) {
        throw NotImplementedException("Indirect patch read");
    }
    HandleIndexed(*this, ald.index_reg, num_elements, [&](u32 element, IR::U32 final_offset) {
        F(ald.dest_reg + static_cast<int>(element), ir.GetAttributeIndexed(final_offset, vertex));
    });
}

void TranslatorVisitor::AST(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> src_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 10, u64> absolute_offset;
        BitField<20, 11, s64> relative_offset;
        BitField<31, 1, u64> patch;
        BitField<39, 8, IR::Reg> vertex_reg;
        BitField<47, 2, Size> size;
    } const ast{insn};

    if (ast.index_reg != IR::Reg::RZ) {
        throw NotImplementedException("Indexed store");
    }
    const u64 offset{ast.absolute_offset.Value()};
    if (offset % 4 != 0) {
        throw NotImplementedException("Unaligned absolute offset {}", offset);
    }
    const IR::U32 vertex{X(ast.vertex_reg)};
    const u32 num_elements{NumElements(ast.size)};
    if (ast.index_reg == IR::Reg::RZ) {
        for (u32 element = 0; element < num_elements; ++element) {
            if (ast.patch != 0) {
                const IR::Patch patch{offset / 4 + element};
                ir.SetPatch(patch, F(ast.src_reg + static_cast<int>(element)));
            } else {
                const IR::Attribute attr{offset / 4 + element};
                ir.SetAttribute(attr, F(ast.src_reg + static_cast<int>(element)), vertex);
            }
        }
        return;
    }
    if (ast.patch != 0) {
        throw NotImplementedException("Indexed tessellation patch store");
    }
    HandleIndexed(*this, ast.index_reg, num_elements, [&](u32 element, IR::U32 final_offset) {
        ir.SetAttributeIndexed(final_offset, F(ast.src_reg + static_cast<int>(element)), vertex);
    });
}

void TranslatorVisitor::IPA(u64 insn) {
    // IPA is the instruction used to read varyings from a fragment shader.
    // gl_FragCoord is mapped to the gl_Position attribute.
    // It yields unknown results when used outside of the fragment shader stage.
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> index_reg;
        BitField<20, 8, IR::Reg> multiplier;
        BitField<30, 8, IR::Attribute> attribute;
        BitField<38, 1, u64> idx;
        BitField<51, 1, u64> sat;
        BitField<52, 2, SampleMode> sample_mode;
        BitField<54, 2, InterpolationMode> interpolation_mode;
    } const ipa{insn};

    // Indexed IPAs are used for indexed varyings.
    // For example:
    //
    // in vec4 colors[4];
    // uniform int idx;
    // void main() {
    //     gl_FragColor = colors[idx];
    // }
    const bool is_indexed{ipa.idx != 0 && ipa.index_reg != IR::Reg::RZ};
    const IR::Attribute attribute{ipa.attribute};
    const bool is_bary{attribute == IR::Attribute::BaryCoordU ||
                       attribute == IR::Attribute::BaryCoordV};
    IR::F32 value;
    if (is_bary) {
        const ProgramHeader& sph{env.SPH()};
        const PixelImap sysd_imap{sph.ps.SystemValuesDImap(static_cast<u32>(attribute) - 232U)};
        const bool nopersp{sysd_imap == PixelImap::ScreenLinear ||
                           ipa.interpolation_mode == InterpolationMode::Sc};
        const IR::Attribute bary_attr{
            nopersp ? (attribute == IR::Attribute::BaryCoordU ? IR::Attribute::BaryCoordNoPerspU
                                                              : IR::Attribute::BaryCoordNoPerspV)
                    : attribute};
        value = ir.GetAttribute(bary_attr);
        if (!nopersp && ipa.interpolation_mode != InterpolationMode::Constant) {
            const IR::F32 position_w{ir.GetAttribute(IR::Attribute::PositionW)};
            value = ir.FPMul(value, position_w);
        }
    } else {
        value = is_indexed ? ir.GetAttributeIndexed(X(ipa.index_reg))
                           : ir.GetAttribute(attribute);
    }
    const bool is_legacy{IR::IsLegacyAttribute(attribute)};
    if (IR::IsGeneric(attribute) || is_legacy) {
        bool is_perspective{is_legacy &&
                            ipa.interpolation_mode != InterpolationMode::Sc &&
                            ipa.interpolation_mode != InterpolationMode::Constant};
        if (!is_legacy && ipa.interpolation_mode != InterpolationMode::Constant &&
            ipa.interpolation_mode != InterpolationMode::Sc) {
            const ProgramHeader& sph{env.SPH()};
            const u32 attr_index{IR::GenericAttributeIndex(attribute)};
            const std::array input_map{sph.ps.GenericInputMap(attr_index)};
            Shader::PixelImap effective_imap{Shader::PixelImap::Unused};
            for (const Shader::PixelImap component : input_map) {
                if (component != Shader::PixelImap::Unused) {
                    effective_imap = component;
                    break;
                }
            }
            is_perspective = effective_imap == Shader::PixelImap::Perspective ||
                             effective_imap == Shader::PixelImap::Unused;
        }
        if (is_perspective) {
            const IR::F32 position_w{ir.GetAttribute(IR::Attribute::PositionW)};
            value = ir.FPMul(value, position_w);
        }
    }
    if (ipa.sample_mode == SampleMode::Offset && !is_indexed && ipa.index_reg != IR::Reg::RZ &&
        ipa.interpolation_mode != InterpolationMode::Constant) {
        const IR::U32 packed_offset{X(ipa.index_reg)};
        const IR::U32 off_x{ir.BitFieldExtract(packed_offset, ir.Imm32(8U), ir.Imm32(4U), true)};
        const IR::U32 off_y{ir.BitFieldExtract(packed_offset, ir.Imm32(24U), ir.Imm32(4U), true)};
        const IR::F32 dx{ir.FPMul(IR::F32{ir.ConvertSToF(32, 32, off_x)}, ir.Imm32(1.0f / 16.0f))};
        const IR::F32 dy{ir.FPMul(IR::F32{ir.ConvertSToF(32, 32, off_y)}, ir.Imm32(1.0f / 16.0f))};
        value = IR::F32{ir.FPFma(dx, ir.DPdxFine(value), value)};
        value = IR::F32{ir.FPFma(dy, ir.DPdyFine(value), value)};
    }
    if (ipa.interpolation_mode == InterpolationMode::Multiply) {
        value = ir.FPMul(value, F(ipa.multiplier));
    }

    // Saturated IPAs are generally generated out of clamped varyings.
    // For example: clamp(some_varying, 0.0, 1.0)
    const bool is_saturated{ipa.sat != 0};
    if (is_saturated) {
        if (attribute == IR::Attribute::FrontFace) {
            throw NotImplementedException("IPA.SAT on FrontFace");
        }
        value = ir.FPSaturate(value);
    }

    F(ipa.dest_reg, value);
}

void TranslatorVisitor::LDTRAM_nx2(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<20, 8, IR::Attribute> attribute;
        BitField<28, 1, u64> use_c;
    } const ldtram{insn};

    if (ldtram.dest_reg == IR::Reg::RZ) {
        return;
    }
    const IR::Attribute attr{ldtram.attribute};
    if (!IR::IsGeneric(attr)) {
        throw NotImplementedException("LDTRAM on non-generic attribute {}", attr);
    }
    if (ldtram.use_c != 0) {
        X(ldtram.dest_reg, ir.GetAttributeU32(attr, ir.Imm32(2U)));
    } else {
        X(ldtram.dest_reg, ir.GetAttributeU32(attr, ir.Imm32(0U)));
        X(ldtram.dest_reg + 1, ir.GetAttributeU32(attr, ir.Imm32(1U)));
    }
}

} // namespace Shader::Maxwell
