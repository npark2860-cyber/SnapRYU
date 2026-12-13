// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {

// Three-bit dimension field of Maxwell texture instructions.
enum class TextureDim : u64 {
    D1 = 0,
    D1Array = 1,
    D2 = 2,
    D2Array = 3,
    D3 = 4,
    D3Array = 5,
    Cube = 6,
    CubeArray = 7,
};

[[nodiscard]] inline Shader::TextureType DecodeTextureType(TextureDim type) {
    switch (type) {
    case TextureDim::D1:
        return Shader::TextureType::Color1D;
    case TextureDim::D1Array:
        return Shader::TextureType::ColorArray1D;
    case TextureDim::D2:
        return Shader::TextureType::Color2D;
    case TextureDim::D2Array:
        return Shader::TextureType::ColorArray2D;
    case TextureDim::D3:
        return Shader::TextureType::Color3D;
    case TextureDim::D3Array:
        throw NotImplementedException("3D array texture type");
    case TextureDim::Cube:
        return Shader::TextureType::ColorCube;
    case TextureDim::CubeArray:
        return Shader::TextureType::ColorArrayCube;
    }
    throw NotImplementedException("Invalid texture type {}", type);
}

[[nodiscard]] inline IR::Value MakeSampleCoordinates(TranslatorVisitor& v, IR::Reg reg,
                                                     TextureDim type) {
    const auto read_array{[&]() -> IR::F32 { return v.ir.ConvertUToF(32, 16, v.X(reg)); }};
    switch (type) {
    case TextureDim::D1:
        return v.F(reg);
    case TextureDim::D1Array:
        return v.ir.CompositeConstruct(v.F(reg + 1), read_array());
    case TextureDim::D2:
        return v.ir.CompositeConstruct(v.F(reg), v.F(reg + 1));
    case TextureDim::D2Array:
        return v.ir.CompositeConstruct(v.F(reg + 1), v.F(reg + 2), read_array());
    case TextureDim::D3:
    case TextureDim::Cube:
        return v.ir.CompositeConstruct(v.F(reg), v.F(reg + 1), v.F(reg + 2));
    case TextureDim::D3Array:
        throw NotImplementedException("3D array texture type");
    case TextureDim::CubeArray:
        return v.ir.CompositeConstruct(v.F(reg + 1), v.F(reg + 2), v.F(reg + 3), read_array());
    }
    throw NotImplementedException("Invalid texture type {}", type);
}

// TEX and TLD consume one register holding signed four-bit coordinate offsets.
[[nodiscard]] inline IR::Value ReadPackedTextureOffset(TranslatorVisitor& v, IR::Reg& reg,
                                                      TextureDim type) {
    const IR::U32 value{v.X(reg++)};
    switch (type) {
    case TextureDim::D1:
    case TextureDim::D1Array:
        return v.ir.BitFieldExtract(value, v.ir.Imm32(0), v.ir.Imm32(4), true);
    case TextureDim::D2:
    case TextureDim::D2Array:
        return v.ir.CompositeConstruct(
            v.ir.BitFieldExtract(value, v.ir.Imm32(0), v.ir.Imm32(4), true),
            v.ir.BitFieldExtract(value, v.ir.Imm32(4), v.ir.Imm32(4), true));
    case TextureDim::D3:
    case TextureDim::D3Array:
        return v.ir.CompositeConstruct(
            v.ir.BitFieldExtract(value, v.ir.Imm32(0), v.ir.Imm32(4), true),
            v.ir.BitFieldExtract(value, v.ir.Imm32(4), v.ir.Imm32(4), true),
            v.ir.BitFieldExtract(value, v.ir.Imm32(8), v.ir.Imm32(4), true));
    case TextureDim::Cube:
    case TextureDim::CubeArray:
        throw NotImplementedException("Illegal offset on CUBE sample");
    }
    throw NotImplementedException("Invalid texture type {}", type);
}

} // namespace Shader::Maxwell
