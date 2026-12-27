// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace VideoCommon::Nvn {

// The low 32 bits of a*b omit the high-half product, which starts at bit 32.
// Match only the exact three-part expansion seen in OoT's record indices.
inline u32 FoldOotRecordProducts(Shader::IR::Program& program) {
    namespace IR = Shader::IR;
    using Op = IR::Opcode;
    const auto get = [](IR::Value arg, Op op) -> const IR::Inst* {
        const auto* p = arg.TryInstRecursive();
        return p && p->GetOpcode() == op && !p->HasAssociatedPseudoOperation() ? p : nullptr;
    };
    const auto half = [&](IR::Value arg, u32 offset) -> const IR::Inst* {
        const auto* p = get(arg, Op::BitFieldUExtract);
        if (!p || p->Arg(1).Resolve() != IR::Value{offset} ||
            p->Arg(2).Resolve() != IR::Value{16U}) return nullptr;
        return p;
    };
    const auto fold = [&](IR::Inst& inst) {
        if (inst.GetOpcode() != Op::IAdd32 || inst.HasAssociatedPseudoOperation()) return false;
        const auto* shift = get(inst.Arg(0), Op::ShiftLeftLogical32);
        const auto* low = get(inst.Arg(1), Op::IMul32);
        if (!shift || !low || shift->Arg(1).Resolve() != IR::Value{16U}) return false;
        const auto* sum = get(shift->Arg(0), Op::IAdd32);
        const auto* lo_a = half(low->Arg(0), 0);
        const auto* lo_b = half(low->Arg(1), 0);
        if (!sum || !lo_a || !lo_b) return false;
        const auto a = lo_a->Arg(0).Resolve();
        const auto b = lo_b->Arg(0).Resolve();
        const auto cross = [&](IR::Value term, u32 offset_a, u32 offset_b) {
            const auto* product = get(term, Op::IMul32);
            if (!product) return false;
            const auto* part_a = half(product->Arg(0), offset_a);
            const auto* part_b = half(product->Arg(1), offset_b);
            return part_a && part_b && part_a->Arg(0).Resolve() == a &&
                   part_b->Arg(0).Resolve() == b;
        };
        if (!cross(sum->Arg(0), 0, 16) || !cross(sum->Arg(1), 16, 0)) return false;

        // Only replace the final add. Shared partials and address carries stay intact.
        inst.ReplaceOpcode(Op::IMul32);
        inst.SetArg(0, a);
        inst.SetArg(1, b);
        return true;
    };
    u32 count{};
    for (auto* block : program.post_order_blocks) {
        for (auto& inst : block->Instructions()) count += fold(inst);
    }
    return count;
}
} // namespace VideoCommon::Nvn
