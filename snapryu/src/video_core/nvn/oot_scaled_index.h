// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace VideoCommon::Nvn {

// Exact high half of the unsigned product of a 32-bit element index
// and a power-of-two stride, after guest lowering into 16-bit partials.
// This leaves the low address, carry, page lookup and bounds checks intact.
inline bool FoldOotIndexHigh(Shader::IR::Inst& inst) {
    namespace IR = Shader::IR;
    using Op = IR::Opcode;
    if (inst.GetOpcode() != Op::IAdd32 || inst.HasAssociatedPseudoOperation()) return false;
    const auto get = [](IR::Value arg, Op op) -> IR::Inst* {
        auto* p = arg.TryInstRecursive();
        return p && p->GetOpcode() == op ? p : nullptr;
    };
    const auto half = [&](IR::Value arg, u32 offset) -> IR::Inst* {
        auto* p = get(arg, Op::BitFieldUExtract);
        return p && p->Arg(1).Resolve() == IR::Value{offset} &&
               p->Arg(2).Resolve() == IR::Value{16U} ? p : nullptr;
    };
    auto* shift = get(inst.Arg(0), Op::ShiftRightLogical32);
    auto* high = half(inst.Arg(1), 16);
    if (!shift || !high || shift->Arg(1).Resolve() != IR::Value{16U}) return false;
    auto* low = half(shift->Arg(0), 0);
    if (!low || low->Arg(0).Resolve() != high->Arg(0).Resolve()) return false;
    auto* middle = get(high->Arg(0), Op::IAdd32);
    if (!middle) return false;
    auto* upper = get(middle->Arg(0), Op::IMul32);
    auto* carry = half(middle->Arg(1), 16);
    if (!upper || !carry) return false;
    auto* lower = get(carry->Arg(0), Op::IMul32);
    const auto factor = upper->Arg(1).Resolve();
    if (!lower || (factor != IR::Value{16U} && factor != IR::Value{4U}) ||
        factor != lower->Arg(1).Resolve()) return false;
    auto* a = half(upper->Arg(0), 16);
    auto* b = half(lower->Arg(0), 0);
    if (!a || !b || a->Arg(0).Resolve() != b->Arg(0).Resolve()) return false;

    // low16(middle) >> 16 is zero. high16(middle) is index >> (32-log2(stride)).
    const auto index = a->Arg(0).Resolve();
    inst.ReplaceOpcode(Op::ShiftRightLogical32);
    inst.SetArg(0, index);
    inst.SetArg(1, IR::Value{factor == IR::Value{16U} ? 28U : 30U});
    return true;
}

inline u32 FoldOotScaledIndices(Shader::IR::Program& program) {
    u32 count{};
    for (auto* block : program.post_order_blocks) {
        for (auto& inst : block->Instructions()) count += FoldOotIndexHigh(inst);
    }
    return count;
}
} // namespace VideoCommon::Nvn
