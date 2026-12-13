// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"

namespace VideoCommon::Nvn {

constexpr u64 OotProgramId = 0x0400486024DEC000ULL;

// SSBO tables from the v131072 foliage control sections. Disk recipes contain
// the translated program key but do not serialize these two control fields.
inline Shader::Maxwell::ComputeStorageBufferLayout OotFoliageStorage(u64 title, u64 shader) {
    if (title != OotProgramId) return {};
    switch (shader) {
    case 0x74ab167d83c54073ULL: // foliage_draw_list_unified
    case 0x331e607152ce78d5ULL:
    case 0x79fb57cf5768a290ULL:
    case 0x120d944e008c60d0ULL:
        return {0x50, 4};
    case 0xce9f15d1fe2e4101ULL:
    case 0x541ba22d44898196ULL:
    case 0x59c1699f529e7c08ULL:
    case 0xf12162b84e9cc190ULL:
        return {0x50, 5};
    case 0xf562283e1b17742cULL:
        return {0x50, 6};
    case 0xd368ac5c7d18fa68ULL: // foliage_mesh_turf
    case 0x6bbe60ff1c18d45aULL:
        return {0x40, 5};
    case 0x64892c577528f359ULL: // foliage_mesh_leaf
    case 0x6a13ac5c48da4b0cULL:
    case 0xbe0894ab7f77a8fdULL:
    case 0xe27eddbfb5a8cfcbULL:
        return {0x40, 8};
    default:
        return {};
    }
}

// The two v131072 turf-shadow materials share this translated fragment shader. Their
// point meshes leave generic 5 to the rasterizer. Longshot supplies (s, t, 0, 1)
// there so the alpha mask follows the position within each point.
inline bool BindOotTurfShadowCoords(u64 title_id, u64 fragment_hash, const Shader::IR::Program* mesh,
                                    Shader::IR::Program& fragment) {
    using namespace Shader;
    using Attr = IR::Attribute;
    if (title_id != OotProgramId || fragment_hash != 0x1c07657ac2ac68efULL ||
        !mesh || mesh->stage != Stage::Mesh || mesh->mesh.topology != 0 ||
        mesh->info.stores.Generic(5) || fragment.stage != Stage::Fragment ||
        !fragment.info.loads.Generic(5)) {
        return false;
    }
    for (IR::Block* block : fragment.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::GetAttribute) continue;
            const auto attr = inst.Arg(0).Attribute();
            if (attr < Attr::Generic5X || attr > Attr::Generic5W) continue;
            if (attr == Attr::Generic5X || attr == Attr::Generic5Y) {
                const auto coord = attr == Attr::Generic5X ? Attr::PointSpriteS : Attr::PointSpriteT;
                inst.SetArg(0, IR::Value{coord});
                fragment.info.loads.Set(coord);
            } else {
                inst.ReplaceUsesWith(IR::Value{attr == Attr::Generic5W ? 1.0f : 0.0f});
            }
            fragment.info.loads.Set(attr, false);
        }
    }
    return true;
}

} // namespace VideoCommon::Nvn
