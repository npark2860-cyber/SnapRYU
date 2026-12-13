// SPDX-License-Identifier: GPL-2.0-or-later

#include "audio_core/renderer/effect/delay.h"

namespace AudioCore::Renderer {

void DelayInfo::Update(BehaviorInfo::ErrorInfo& error_info, const InParameterVersion1& in_params,
                       const PoolMapper& pool_mapper) {
    UpdateDelayOrReverb<ParameterVersion1>(error_info, in_params, pool_mapper);
}

void DelayInfo::Update(BehaviorInfo::ErrorInfo& error_info, const InParameterVersion2& in_params,
                       const PoolMapper& pool_mapper) {
    UpdateDelayOrReverb<ParameterVersion1>(error_info, in_params, pool_mapper);
}

void DelayInfo::UpdateForCommandGeneration() {
    if (enabled) {
        usage_state = UsageState::Enabled;
    } else {
        usage_state = UsageState::Disabled;
    }

    auto params{reinterpret_cast<ParameterVersion1*>(parameter.data())};
    params->state = ParameterState::Updated;
}

void DelayInfo::InitializeResultState(EffectResultState& result_state) {}

void DelayInfo::UpdateResultState(EffectResultState& cpu_state, EffectResultState& dsp_state) {}

CpuAddr DelayInfo::GetWorkbuffer(s32 index) {
    return GetSingleBuffer(index);
}

} // namespace AudioCore::Renderer
