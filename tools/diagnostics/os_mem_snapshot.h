// SPDX-License-Identifier: GPL-3.0-or-later
// Shared allocation-free Win32 OS/process memory snapshot helper for link-time diagnostic recorders.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>

typedef struct OsMemSnapshot {
    MEMORYSTATUSEX physical;
    PERFORMANCE_INFORMATION system;
    PROCESS_MEMORY_COUNTERS_EX process;
    BOOL phys_ok;
    DWORD phys_error;
    BOOL sys_ok;
    DWORD sys_error;
    BOOL proc_ok;
    DWORD proc_error;
} OsMemSnapshot;

static inline OsMemSnapshot os_mem_snapshot_capture(void) {
    OsMemSnapshot s = {0};
    s.physical.dwLength = sizeof(s.physical);
    s.system.cb = sizeof(s.system);
    s.process.cb = sizeof(s.process);
    s.phys_ok = GlobalMemoryStatusEx(&s.physical);
    s.phys_error = s.phys_ok ? 0 : GetLastError();
    s.sys_ok = GetPerformanceInfo(&s.system, sizeof(s.system));
    s.sys_error = s.sys_ok ? 0 : GetLastError();
    s.proc_ok = GetProcessMemoryInfo(GetCurrentProcess(),
                                     (PROCESS_MEMORY_COUNTERS *)&s.process,
                                     sizeof(s.process));
    s.proc_error = s.proc_ok ? 0 : GetLastError();
    return s;
}
