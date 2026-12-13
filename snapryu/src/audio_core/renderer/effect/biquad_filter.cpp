// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include "audio_core/renderer/effect/biquad_filter.h"

namespace AudioCore::Renderer {

void BiquadFilterInfo::Update(BehaviorInfo::ErrorInfo& error_info,
                              const InParameterVersion1& in_params, const PoolMapper&) {
    UpdateUnbufferedEffect<ParameterVersion1>(error_info, in_params);
}

void BiquadFilterInfo::Update(BehaviorInfo::ErrorInfo& error_info,
                              const InParameterVersion2& in_params, const PoolMapper&) {
    UpdateUnbufferedEffect<ParameterVersion2>(error_info, in_params);
}

void BiquadFilterInfo::UpdateForCommandGeneration() {
    usage_state = enabled ? UsageState::Enabled : UsageState::Disabled;

    auto* params_v1 = reinterpret_cast<ParameterVersion1*>(parameter.data());
    auto* params_v2 = reinterpret_cast<ParameterVersion2*>(parameter.data());

    const auto raw_state_v1 = static_cast<u8>(params_v1->state);
    const auto raw_state_v2 = static_cast<u8>(params_v2->state);

    if (raw_state_v1 <= static_cast<u8>(ParameterState::Updated)) {
        params_v1->state = ParameterState::Updated;
    } else if (raw_state_v2 <= static_cast<u8>(ParameterState::Updated)) {
        params_v2->state = ParameterState::Updated;
    } else {
        params_v1->state = ParameterState::Updated;
        params_v2->state = ParameterState::Updated;
    }
}

void BiquadFilterInfo::InitializeResultState(EffectResultState& result_state) {}

void BiquadFilterInfo::UpdateResultState(EffectResultState& cpu_state,
                                         EffectResultState& dsp_state) {}

} // namespace AudioCore::Renderer
