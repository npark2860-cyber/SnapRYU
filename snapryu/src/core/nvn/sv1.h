// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// sv1 (lane A): log-only guest thread dumps when the NVN path stops presenting (docs/lane_a/apply_sv1.py)
#pragma once

#include <string_view>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace Core::Sv1 {

// nso.cpp: a module loaded into the process (name, load base, image size)
void NoteModule(std::string_view name, u64 base, u64 size);
// nvn_output.cpp Push: the game presented
void NotePresent();
// nvn_layer.cpp SlowGateCall: starts the watchdog once (SNAPRYU_SV1=0: off)
void StartWatchdog(Core::System& system);
// core.cpp ShutdownMainProcess: joins the watchdog before tearing down the system
void StopWatchdog();
// One dump of every guest thread of the application process, to the log
void DumpGuestThreads(Core::System& system, const char* why);

} // namespace Core::Sv1
