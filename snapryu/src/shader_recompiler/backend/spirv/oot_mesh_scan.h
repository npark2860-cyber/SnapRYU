// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Backend::SPIRV {

struct OotMeshScanInfo {
    IR::Value predicate;
    u32 stride;
};

// Preflight within a single basic block, before emitting shuffles consumes
// their GetInBoundsFromOp nodes. The caller supplies the block's active ballot.
[[nodiscard]] inline std::optional<OotMeshScanInfo> MatchOotMeshScan(IR::Inst& last,
                                                                    IR::Inst* active) {
    using Op = IR::Opcode;
    if (!active || active->GetOpcode() != Op::SubgroupBallot ||
        active->Arg(0).Resolve() != IR::Value{true} || last.GetOpcode() != Op::IAdd32) {
        return std::nullopt;
    }
    const auto match = [](IR::Value value, Op opcode) -> IR::Inst* {
        auto* inst = value.TryInstRecursive();
        return inst && inst->GetOpcode() == opcode ? inst : nullptr;
    };
    const IR::Value zero{0U};
    const auto shuffle = [&](IR::Value value, u32 clamp) -> IR::Inst* {
        auto* inst = match(value, Op::ShuffleIndex);
        return inst && inst->Arg(2).Resolve() == IR::Value{clamp} &&
                       inst->Arg(3).Resolve() == zero ? inst : nullptr;
    };

    // Walk backwards through five rounds of pointer doubling. Each cursor
    // points to the 1st/2nd/4th/8th/16th preceding active lane. A missing
    // predecessor is ~0u, which fails the index shuffle's clamp of 30.
    IR::Inst* sum = &last;
    IR::Inst* cursor{};
    for (int round = 4; round >= 0; --round) {
        if (!sum || sum->HasAssociatedPseudoOperation()) return std::nullopt;
        auto* term = match(sum->Arg(1), Op::SelectU32);
        if (!term || term->Arg(2).Resolve() != zero) return std::nullopt;
        auto* valid = match(term->Arg(0), Op::GetInBoundsFromOp);
        auto* read = shuffle(term->Arg(1), 31);
        if (!valid || !read || read->Arg(0).Resolve() != sum->Arg(0).Resolve()) {
            return std::nullopt;
        }
        auto* jump = shuffle(valid->Arg(0), 30);
        const auto index = read->Arg(1).Resolve();
        if (!jump || jump->Arg(0).Resolve() != index || jump->Arg(1).Resolve() != index) {
            return std::nullopt;
        }
        if (cursor && (cursor->Arg(0).TryInstRecursive() != valid ||
                       cursor->Arg(1).TryInstRecursive() != jump ||
                       cursor->Arg(2).Resolve() != index)) {
            return std::nullopt;
        }
        cursor = match(index, round ? Op::SelectU32 : Op::FindUMsb32);
        if (!cursor) return std::nullopt;
        sum = match(sum->Arg(0), round ? Op::IAdd32 : Op::SelectU32);
    }

    // The seed is the previous active lane's value or zero for the first
    // active lane. Both copies of the predecessor mask must agree exactly.
    if (!sum || sum->Arg(2).Resolve() != zero) return std::nullopt;
    auto* present = match(sum->Arg(0), Op::INotEqual);
    auto* previous = shuffle(sum->Arg(1), 31);
    if (!present || present->Arg(1).Resolve() != zero || !previous) return std::nullopt;
    auto* mask = match(present->Arg(0), Op::BitwiseAnd32);
    auto* first = match(previous->Arg(1), Op::FindUMsb32);
    auto* reversed = match(cursor->Arg(0), Op::BitwiseAnd32);
    if (!mask || !first || !reversed || first->Arg(0).TryInstRecursive() != mask ||
        mask->Arg(0).TryInstRecursive() != active || !match(mask->Arg(1), Op::SubgroupLtMask) ||
        reversed->Arg(0).Resolve() != mask->Arg(1).Resolve() ||
        reversed->Arg(1).TryInstRecursive() != active) {
        return std::nullopt;
    }
    auto* source = match(previous->Arg(0), Op::SelectU32);
    if (!source || source->Arg(2).Resolve() != zero) return std::nullopt;
    const auto stride = source->Arg(1).Resolve();
    if (stride != IR::Value{1U} && stride != IR::Value{3U}) return std::nullopt;
    return OotMeshScanInfo{source->Arg(0).Resolve(), stride.U32()};
}

inline void EmitOotMeshScan(EmitContext& ctx, IR::Inst& last, const OotMeshScanInfo& info) {
    // Both helpers select the current 32-lane partition on wider host waves.
    const Id ballot{EmitSubgroupBallot(ctx, ctx.Def(info.predicate))};
    const Id lower{ctx.OpBitwiseAnd(ctx.U32[1], ballot, EmitSubgroupLtMask(ctx))};
    const Id count{ctx.OpBitCount(ctx.U32[1], lower)};
    last.SetDefinition<Id>(info.stride == 1 ? count
                                           : ctx.OpIMul(ctx.U32[1], count, ctx.Const(info.stride)));
}

} // namespace Shader::Backend::SPIRV
