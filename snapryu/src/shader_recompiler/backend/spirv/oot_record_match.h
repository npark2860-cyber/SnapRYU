// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>

#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Backend::SPIRV {

struct OotRecordField {
    IR::Value base;
    IR::Value index;
    u32 offset;
};

// Run after FoldOotScaledIndices and before EmitIAdd32 consumes GetCarryFromOp.
// The exact guest address is
//   bitcast_u64(base) + u64(u32(index + offset / 16)) * 16 + offset % 16.
// The caller must account for the 32-bit addition wrapping before sharing a
// translation, and check that the entire access fits in the mapped range.
[[nodiscard]] inline std::optional<OotRecordField> MatchOotRecordField(IR::Inst& load) {
    using Op = IR::Opcode;
    const auto match = [](IR::Value value, Op opcode) -> IR::Inst* {
        auto* inst = value.TryInstRecursive();
        return inst && inst->GetOpcode() == opcode ? inst : nullptr;
    };
    const bool scalar = load.GetOpcode() == Op::LoadGlobal32;
    if (!scalar && load.GetOpcode() != Op::LoadGlobal128) {
        return std::nullopt;
    }
    auto address = load.Arg(0);
    if (scalar) {
        auto* add = match(address, Op::IAdd64);
        if (!add || add->Arg(1).Resolve() != IR::Value{u64{12}}) {
            return std::nullopt;
        }
        address = add->Arg(0);
    }
    auto* packed = match(address, Op::PackUint2x32);
    auto* pair = packed ? match(packed->Arg(0), Op::CompositeConstructU32x2) : nullptr;
    if (!pair) {
        return std::nullopt;
    }
    auto* low = match(pair->Arg(0), Op::IAdd32);
    auto* high = match(pair->Arg(1), Op::IAdd32);
    if (!low || !high) {
        return std::nullopt;
    }

    // Both halves add the same scaled index to the same loaded pointer.
    auto* product = match(low->Arg(0), Op::IMul32);
    auto* upper = match(high->Arg(0), Op::IAdd32);
    if (!product || product->Arg(1).Resolve() != IR::Value{16U} || !upper) {
        return std::nullopt;
    }
    auto* shift = match(upper->Arg(0), Op::ShiftRightLogical32);
    auto index = product->Arg(0).Resolve();
    if (!shift || shift->Arg(1).Resolve() != IR::Value{28U} ||
        shift->Arg(0).Resolve() != index || index.Type() != IR::Type::U32) {
        return std::nullopt;
    }
    auto* lo = match(low->Arg(1), Op::CompositeExtractU32x2);
    auto* hi = match(upper->Arg(1), Op::CompositeExtractU32x2);
    if (!lo || !hi || lo->Arg(1).Resolve() != IR::Value{0U} ||
        hi->Arg(1).Resolve() != IR::Value{1U}) {
        return std::nullopt;
    }
    const auto base = lo->Arg(0).Resolve();
    if (!match(base, Op::LoadStorage64) || hi->Arg(0).Resolve() != base) {
        return std::nullopt;
    }

    auto* select = match(high->Arg(1), Op::SelectU32);
    if (!select || select->Arg(1).Resolve() != IR::Value{1U} ||
        select->Arg(2).Resolve() != IR::Value{0U}) {
        return std::nullopt;
    }
    auto* carry = match(select->Arg(0), Op::GetCarryFromOp);
    if (!carry || carry->Arg(0).TryInstRecursive() != low ||
        low->GetAssociatedPseudoOperation(Op::GetCarryFromOp) != carry) {
        return std::nullopt;
    }

    u32 offset = scalar ? 12U : 0U;
    if (auto* add = match(index, Op::IAdd32); add && add->Arg(1).IsImmediate()) {
        const auto step = add->Arg(1).Resolve();
        if (step.Type() != IR::Type::U32 || step.U32() > 7) {
            return std::nullopt;
        }
        index = add->Arg(0).Resolve();
        if (index.Type() != IR::Type::U32) {
            return std::nullopt;
        }
        offset += step.U32() * 16U;
    }
    return OotRecordField{base, index, offset};
}

} // namespace Shader::Backend::SPIRV
