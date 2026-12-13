// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "common/env.h"

namespace VideoCommon::Nx2Perf {

[[nodiscard]] inline bool VerifySwitchSet() {
    return Common::EnvBool("EDEN_NX2_PERF_VERIFY", false);
}

[[nodiscard]] inline u64 SemWatchSet() {
    return Common::EnvU64("EDEN_NX2_SEM_WATCH", 0, 16);
}

[[nodiscard]] inline u64 TraceDstSet() {
    return Common::EnvU64("EDEN_NX2_TRACE_DST", 0, 16);
}

[[nodiscard]] inline bool RtTraceSet() {
    return Common::EnvBool("EDEN_NX2_RT_TRACE", false);
}

/// EDEN_NX2_PERF_VERIFY=1 and companion Switch 2 GPU trace flags. Plain flags so hot GPU paths
/// avoid function-local static guard checks, and ReadSwitch() refreshes them after nx2_switches.txt.
inline bool g_verify = VerifySwitchSet();
inline u64 g_sem_watch = SemWatchSet();
inline u64 g_trace_dst = TraceDstSet();
inline bool g_rt_trace = RtTraceSet();

/// Called by VideoCore::CreateGPU: static initialization runs before the frontend loads
/// nx2_switches.txt, so switches set only there take effect from that point on.
inline void ReadSwitch() {
    g_verify = VerifySwitchSet();
    g_sem_watch = SemWatchSet();
    g_trace_dst = TraceDstSet();
    g_rt_trace = RtTraceSet();
}

[[nodiscard]] inline bool Verify() {
    return g_verify;
}

[[nodiscard]] inline u64 SemWatch() {
    return g_sem_watch;
}

[[nodiscard]] inline u64 TraceDst() {
    return g_trace_dst;
}

[[nodiscard]] inline bool RtTrace() {
    return g_rt_trace;
}

} // namespace VideoCommon::Nx2Perf
