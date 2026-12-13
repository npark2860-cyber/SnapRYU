// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdlib>
#include "common/common_types.h"
#include "common/settings.h"

namespace Shader {

// RE4 Gold (Switch 2): its menu UI vertex shader (e43ef1dafc3ce09f) reads a bindless constant buffer
// in ALU instructions (op 0xb08), and the pipeline only builds in time when the global-memory
// helpers of the graphics stages are not inlined (inlined, the driver's compile stalled). Both are
// on for that title; other titles keep the old shaders.
// SNAPRYU_BINDLESS_ALU=1 / 0: on / off for every title
[[nodiscard]] inline bool Re4UiShaderPathOn() {
    static const int forced = [] {
        const char* const e = std::getenv("SNAPRYU_BINDLESS_ALU");
        return e && *e ? (*e == '0' ? 0 : 1) : -1;
    }();
    if (forced >= 0) {
        return forced == 1;
    }
    constexpr u64 Re4GoldProgramId = 0x0400569027BF4000ULL;
    return Settings::GetCurrentProgramID() == Re4GoldProgramId;
}

} // namespace Shader
