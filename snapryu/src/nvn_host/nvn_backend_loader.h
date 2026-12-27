// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace Core::NvnBackend {

enum class BackendKind {
    None,
    Switch1,
    Switch2,
};

/// Load snapryu_nvn_sw1.dll or snapryu_nvn_sw2.dll once for the current process session.
bool SelectAndLoad(bool is_switch2);

bool IsLoaded() noexcept;
BackendKind ActiveBackend() noexcept;
std::string_view ActiveDllName() noexcept;

/// Lock-free query for crash/abort reporting: returns true and fills [base, base + size) when a backend DLL is loaded.
bool GetLoadedModuleSpan(std::uintptr_t& base, std::size_t& size) noexcept;

/// Update the loaded backend DLL's dm_fps_state pointer (r63 realtime frame step state page).
void SetFpsState(std::uint8_t* ptr) noexcept;

/// Optional R3 extension. Older backends retain the original raw-memory layout.
bool SetOotGpu(bool enable) noexcept;

} // namespace Core::NvnBackend
