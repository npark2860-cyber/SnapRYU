// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>

#include "common/logging.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "hid_core/hid_core.h"
#include "hid_core/resources/mouse/nmouse.h"

namespace Service::HID {

Nmouse::Nmouse(Core::HID::HIDCore& hid_core_) : ControllerBase{hid_core_} {}

Nmouse::~Nmouse() {
    hid_core.SetNmouseInUse(false);
}

void Nmouse::OnInit() {}
void Nmouse::OnRelease() {}

void Nmouse::Initialize(Common::ProcessAddress t_mem, u64 size, Kernel::KProcess* process,
                        s32 width, s32 height) {
    std::scoped_lock lock{mutex};
    if (size < MinimumSize) {
        LOG_ERROR(Service_HID, "Nmouse transfer memory too small: {:#x}", size);
        return;
    }
    transfer_memory = t_mem;
    owner = process;
    range_width = width > 0 ? width : 1920;
    range_height = height > 0 ? height : 1080;
    has_last_position = false;
    has_moved = false;
    lifos = {};
    WriteLayout();
    hid_core.SetNmouseInUse(true);
}

void Nmouse::Finalize() {
    std::scoped_lock lock{mutex};
    transfer_memory = {};
    owner = nullptr;
    hid_core.SetNmouseInUse(false);
}

void Nmouse::InitializeJcms(Common::ProcessAddress t_mem, u64 size, Kernel::KProcess* process) {
    std::scoped_lock lock{mutex};
    if (size < JcmsMinimumSize) {
        LOG_ERROR(Service_HID, "Jcms transfer memory too small: {:#x}", size);
        return;
    }
    jcms_memory = t_mem;
    jcms_owner = process;
    jcms_lifo = {};
    const JcmsLifo empty{};
    auto& memory = jcms_owner->GetMemory();
    for (std::size_t i = 0; i < JcmsRings; ++i) {
        memory.WriteBlock(jcms_memory + i * sizeof(JcmsLifo), &empty, sizeof(empty));
    }
}

void Nmouse::FinalizeJcms() {
    std::scoped_lock lock{mutex};
    jcms_memory = {};
    jcms_owner = nullptr;
}

void Nmouse::WriteJcms(s32 delta_x, s32 delta_y, bool on_table, s64 now_ns) {
    if (jcms_owner == nullptr) {
        return;
    }
    JcmsState state{};
    state.sampling_number = jcms_lifo.ReadCurrentEntry().state.sampling_number + 1;
    if (on_table) {
        state.delta_x = delta_x;
        state.delta_y = delta_y;
        state.attribute = JcmsAttributeTracking;
    }
    jcms_lifo.timestamp = now_ns;
    jcms_lifo.WriteNextEntry(state);
    jcms_owner->GetMemory().WriteBlock(jcms_memory + JcmsRightRing * sizeof(JcmsLifo), &jcms_lifo,
                                       sizeof(jcms_lifo));
}

void Nmouse::WriteLayout() {
    auto& memory = owner->GetMemory();
    for (std::size_t i = 0; i < Slots.size(); ++i) {
        const HandleEntry entry{.handle = 0x4e4d0000 + i, .is_valid = 1};
        memory.WriteBlock(transfer_memory + i * sizeof(HandleEntry), &entry, sizeof(entry));

        NmouseInfo info{};
        info.type_set = Slots[i].type_set;
        info.is_type_set_valid = 1;
        info.npad_id = 0; // Player 1
        info.is_npad_id_valid = Slots[i].has_npad ? 1 : 0;
        info.is_pointer_enabled = 1;
        memory.WriteBlock(transfer_memory + InfoOffset + i * InfoStride, &info, sizeof(info));

        memory.WriteBlock(transfer_memory + LifoOffset + i * LifoStride, &lifos[i],
                          sizeof(lifos[i]));
    }
    memory.Write8(transfer_memory + ShowCursorOffset, 1);
}

void Nmouse::OnUpdate(const Core::Timing::CoreTiming& core_timing) {
    std::scoped_lock lock{mutex};
    if (owner == nullptr) {
        return;
    }

    // The host mouse's relative motion (the frontend holds the cursor at the window's centre), in
    // the pointer range the application asked for. The pointer follows it inside that range; the
    // motion itself is not clamped, so aiming keeps turning past the edges.
    if (!has_last_position) {
        last_x = range_width / 2;
        last_y = range_height / 2;
        motion_rest_x = 0.0f;
        motion_rest_y = 0.0f;
        hid_core.TakeNmouseMotion();
        has_last_position = true;
    }
    const auto [motion_x, motion_y] = hid_core.TakeNmouseMotion();
    const f32 move_x = motion_x * static_cast<f32>(range_width) + motion_rest_x;
    const f32 move_y = motion_y * static_cast<f32>(range_height) + motion_rest_y;
    const s32 delta_x = static_cast<s32>(std::trunc(move_x));
    const s32 delta_y = static_cast<s32>(std::trunc(move_y));
    motion_rest_x = move_x - static_cast<f32>(delta_x);
    motion_rest_y = move_y - static_cast<f32>(delta_y);
    const s32 x = std::clamp(last_x + delta_x, 0, range_width - 1);
    const s32 y = std::clamp(last_y + delta_y, 0, range_height - 1);
    last_x = x;
    last_y = y;

    const s64 now_ns = core_timing.GetGlobalTimeNs().count();
    if (delta_x != 0 || delta_y != 0) {
        last_moved_ns = now_ns;
        has_moved = true;
    }
    const bool on_table = has_moved && now_ns - last_moved_ns < LiftAfterNs;

    WriteJcms(delta_x, delta_y, on_table, now_ns);

    auto& memory = owner->GetMemory();
    for (std::size_t i = 0; i < Slots.size(); ++i) {
        NmouseDevState state{};
        state.sampling_number = lifos[i].ReadCurrentEntry().state.sampling_number + 1;
        if (Slots[i].moves) {
            state.x = x;
            state.y = y;
            state.delta_x = delta_x;
            state.delta_y = delta_y;
            state.attribute = AttributeConnected | (on_table ? AttributeActive : 0);
        }
        lifos[i].timestamp = now_ns;
        lifos[i].WriteNextEntry(state);
        memory.WriteBlock(transfer_memory + LifoOffset + i * LifoStride, &lifos[i],
                          sizeof(lifos[i]));
    }
}

} // namespace Service::HID
