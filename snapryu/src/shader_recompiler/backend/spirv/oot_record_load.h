// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include "shader_recompiler/backend/spirv/oot_record_match.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace Shader::Backend::SPIRV {

// Offsets within a record. The first run in the fluid shader reads the
// leading word in an earlier block; never speculate that word here.
struct OotRecordLayout {
    std::array<u32, 8> offsets;
    u32 count;
};
inline constexpr std::array<OotRecordLayout, 4> OotLayouts{{
    {{12, 16, 32, 48, 64, 80, 96, 112}, 8},
    {{12, 16, 44, 60, 76, 80}, 6},
    {{16, 44, 60, 76, 80}, 5},
    // Leaf mesh. Its leading scalar is consumed separately in earlier blocks.
    {{16, 32, 48, 64, 80, 96, 112}, 7},
}};

struct OotRecordPlan {
    IR::Value base, index;
    std::array<IR::Inst*, 8> fields{};
    u32 layout{};
    Id value{};
};

inline std::vector<OotRecordPlan> PlanOotRecords(IR::Program& program, u32 layout_id) {
    struct Candidate {
        IR::Value base, index;
        std::array<IR::Inst*, 8> fields{};
        bool invalid{};
    };
    std::vector<OotRecordPlan> plans;
    std::vector<Candidate> group;
    const bool vertex = program.stage == Stage::VertexB;
    const auto& layout = OotLayouts[layout_id];
    const auto finish = [&] {
        for (auto& g : group) {
            if (g.invalid)
                continue;
            const u32 start = layout_id == 1 && !g.fields[0] ? 1 : 0;
            if (std::find(g.fields.begin() + start, g.fields.begin() + layout.count, nullptr) !=
                g.fields.begin() + layout.count)
                continue;
            OotRecordPlan plan{g.base, g.index};
            plan.layout = layout_id + start;
            std::copy_n(g.fields.begin() + start, layout.count - start, plan.fields.begin());
            plans.push_back(plan);
        }
        group.clear();
    };
    // Do this before any emission consumes GetCarryFromOp nodes. Keep the
    // whole group within one basic block. Vertex output attributes do not
    // alias the input buffer. Never cross a memory write or barrier.
    for (auto* block : program.post_order_blocks) {
        for (auto& inst : block->Instructions()) {
            if (inst.MayHaveSideEffects() &&
                !(vertex && inst.GetOpcode() == IR::Opcode::SetAttribute)) {
                finish();
                continue;
            }
            const auto field = MatchOotRecordField(inst);
            if (!field)
                continue;
            auto end = layout.offsets.begin() + layout.count;
            const auto pos = std::find(layout.offsets.begin(), end, field->offset);
            if (pos == end)
                continue;
            auto found = std::ranges::find_if(group, [&](const auto& g) {
                return field->base == g.base && field->index == g.index;
            });
            auto& g = found == group.end()
                          ? group.emplace_back(Candidate{field->base, field->index})
                          : *found;
            auto& slot = g.fields[static_cast<size_t>(pos - layout.offsets.begin())];
            if (slot)
                g.invalid = true;
            slot = &inst;
        }
        finish();
    }
    return plans;
}

struct OotRecordFunction {
    Id type{}, function{};
};

// Share a single directory entry and physical page across the exact fields.
// No unguarded physical access, inferred backing allocation, or CPU snapshot.
// The slow path uses the ordinary helper separately at every original address.
inline OotRecordFunction DefineOotRecord(EmitContext& c, Id table, const OotRecordLayout& l) {
    const auto u32t = c.U32[1];
    const auto zero = c.u32_zero_value;
    const auto wide = [&](u64 n) { return c.Constant(c.U64, n); };
    std::array<Id, 8> types{}, results{};
    for (u32 i = 0; i < l.count; ++i)
        types[i] = c.U32[l.offsets[i] % 16 ? 1 : 4];
    const auto type = c.TypeStruct(std::span{types}.first(l.count));
    const auto ft = c.TypeFunction(type, c.U32[2], u32t);
    const auto fn = c.OpFunction(type, spv::FunctionControlMask::MaskNone, ft);
    const auto pair = c.OpFunctionParameter(c.U32[2]);
    const auto index = c.OpFunctionParameter(u32t);
    c.AddLabel();
    const auto base = c.OpBitcast(c.U64, pair);
    const auto addr = [&](u32 offset) {
        const auto ix = offset < 16 ? index : c.OpIAdd(u32t, index, c.Const(offset / 16));
        const auto delta = c.OpShiftLeftLogical(c.U64, c.OpUConvert(c.U64, ix), c.Const(4U));
        const auto row = c.OpIAdd(c.U64, base, delta);
        return offset % 16 ? c.OpIAdd(c.U64, row, wide(offset % 16)) : row;
    };
    const auto word = [&](Id i) {
        return c.OpLoad(u32t, c.OpAccessChain(c.storage_types.U32.element, table, zero, i));
    };
    const auto ret = [&] {
        c.OpReturnValue(c.OpCompositeConstruct(type, std::span{results}.first(l.count)));
    };
    const auto len = c.OpCompositeExtract(u32t, table, 0U);
    c.opcode_rewrites.emplace_back(len.value, spv::Op::OpArrayLength);
    const auto last = l.offsets[l.count - 1];
    const auto first = l.offsets[0];
    const auto start = addr(first);
    const auto bits = c.OpBitcast(c.U32[2], start);
    const auto lo = c.OpCompositeExtract(u32t, bits, 0U);
    const auto hi = c.OpCompositeExtract(u32t, bits, 1U);
    const auto byte = c.OpBitwiseAnd(u32t, lo, c.Const(4095U));
    // The index increments in guest u32 before multiplication. Reject wrap
    // and spans crossing a page. Both layouts end in a full 16-byte vector.
    auto ok = c.OpLogicalAnd(c.U1, c.OpUGreaterThanEqual(c.U1, len, c.Const(32768U)),
                             c.OpULessThanEqual(c.U1, index, c.Const(~0U - last / 16)));
    ok = c.OpLogicalAnd(c.U1, ok, c.OpULessThan(c.U1, hi, c.Const(128U)));
    ok = c.OpLogicalAnd(c.U1, ok,
                        c.OpULessThanEqual(c.U1, byte, c.Const(4096U - (last + 16 - first))));
    const auto lookup = c.OpLabel(), slow = c.OpLabel();
    c.OpSelectionMerge(slow, spv::SelectionControlMask::MaskNone);
    c.OpBranchConditional(ok, lookup, slow);
    c.AddLabel(lookup);
    const auto window = c.OpBitwiseOr(u32t, c.OpShiftLeftLogical(u32t, hi, c.Const(6U)),
                                      c.OpShiftRightLogical(u32t, lo, c.Const(26U)));
    const auto dir = c.OpIAdd(
        u32t, c.OpShiftLeftLogical(u32t, c.OpBitwiseAnd(u32t, window, c.Const(8190U)), c.Const(2U)),
        c.OpIAdd(u32t, c.Const(6U), c.OpBitwiseAnd(u32t, window, c.Const(1U))));
    const auto tagged = word(dir);
    const auto leaf = c.OpBitwiseAnd(u32t, tagged, c.Const(0x7fffffffU));
    const auto valid =
        c.OpLogicalAnd(c.U1, c.OpUGreaterThanEqual(c.U1, tagged, c.Const(0x80008000U)),
                       c.OpULessThanEqual(c.U1, leaf, c.OpISub(u32t, len, c.Const(32768U))));
    const auto within =
        c.OpBitwiseAnd(u32t, c.OpShiftRightLogical(u32t, lo, c.Const(11U)), c.Const(32766U));
    const auto p = c.OpSelect(u32t, valid, c.OpIAdd(u32t, leaf, within), zero);
    const auto page = c.OpBitcast(
        c.U64, c.OpCompositeConstruct(c.U32[2], word(p), word(c.OpIAdd(u32t, p, c.Const(1U)))));
    const auto hit = c.OpLogicalAnd(c.U1, valid, c.OpINotEqual(c.U1, page, wide(0)));
    const auto mapped = c.OpLabel(), miss = c.OpLabel();
    c.OpSelectionMerge(miss, spv::SelectionControlMask::MaskNone);
    c.OpBranchConditional(hit, mapped, miss);
    c.AddLabel(mapped);
    const auto host = c.OpIAdd(c.U64, page, c.OpUConvert(c.U64, byte));
    for (u32 i = 0; i < l.count; ++i) {
        const auto ptr = c.TypePointer(spv::StorageClass::PhysicalStorageBuffer, types[i]);
        const auto at = i ? c.OpIAdd(c.U64, host, wide(l.offsets[i] - first)) : host;
        results[i] =
            c.OpLoad(types[i], c.OpConvertUToPtr(ptr, at), spv::MemoryAccessMask::Aligned, 4U);
    }
    ret();
    c.AddLabel(miss);
    c.OpBranch(slow);
    c.AddLabel(slow);
    for (u32 i = 0; i < l.count; ++i) {
        const auto load = l.offsets[i] % 16 ? c.load_global_func_u32 : c.load_global_func_u32x4;
        results[i] = c.OpFunctionCall(types[i], load, addr(l.offsets[i]));
    }
    ret();
    c.OpFunctionEnd();
    return {type, fn};
}

struct OotRecordEmitter {
    std::vector<OotRecordPlan> plans;
    std::array<OotRecordFunction, OotLayouts.size()> functions{};

    void Prepare(EmitContext& ctx, IR::Program& program) {
        if (!ctx.profile.support_int64 || !ctx.load_global_func_u32.value ||
            !ctx.load_global_func_u32x4.value)
            return;
        const auto& desc = program.info.storage_buffers_descriptors;
        for (size_t i = 0; i < desc.size(); ++i) {
            if (desc[i].cbuf_index != GMEM_MAP_CBUF_INDEX)
                continue;
            const bool mesh = program.stage == Stage::Mesh;
            const bool vertex = program.stage == Stage::VertexB;
            plans = PlanOotRecords(program, mesh ? 3U : vertex ? 0U : 1U);
            // A few fragment stages consume full model rows. Never combine
            // overlapping plans, or infer a read absent in the source.
            if (plans.empty() && program.stage == Stage::Fragment)
                plans = PlanOotRecords(program, 0U);
            for (auto& plan : plans) {
                auto& fn = functions[plan.layout];
                if (!fn.function.value)
                    fn = DefineOotRecord(ctx, ctx.ssbos[i].U32, OotLayouts[plan.layout]);
            }
            break;
        }
    }

    bool Emit(EmitContext& ctx, IR::Inst& inst) {
        if (inst.GetOpcode() != IR::Opcode::LoadGlobal32 &&
            inst.GetOpcode() != IR::Opcode::LoadGlobal128)
            return false;
        for (auto& plan : plans) {
            const auto& l = OotLayouts[plan.layout];
            for (u32 i = 0; i < l.count; ++i) {
                if (plan.fields[i] != &inst)
                    continue;
                if (!plan.value.value) {
                    const auto& fn = functions[plan.layout];
                    plan.value = ctx.OpFunctionCall(fn.type, fn.function, ctx.Def(plan.base),
                                                    ctx.Def(plan.index));
                }
                const auto type = ctx.U32[l.offsets[i] % 16 ? 1 : 4];
                inst.SetDefinition<Id>(ctx.OpCompositeExtract(type, plan.value, i));
                return true;
            }
        }
        return false;
    }
};

} // namespace Shader::Backend::SPIRV
