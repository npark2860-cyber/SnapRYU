// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// sv1 (lane A): log-only guest thread dumps when the NVN path stops presenting (docs/lane_a/apply_sv1.py).
// The thread list is walked without the kernel's locks, as debugger/gdbstub.cpp does: the watchdog is a host thread the kernel does not
// know (KScopedSchedulerLock / the process list lock need a kernel thread), and the hang being looked at may hold them. The contexts are
// those KScheduler::Unload saved (PhysicalCore::SaveContext); a thread current on a core is marked, its saved context may be stale.

#include "core/nvn/sv1.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "core/core.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#if defined(SNAPRYU_NVN_HOST)
#include "nvn_host/nvn_backend_loader.h"
#include "nvnh_api.h"
#endif

namespace Core::Sv1 {
namespace {

struct Module {
    std::string name;
    u64 base;
    u64 size;
};

std::mutex g_mod_mu;
std::vector<Module> g_modules;
std::atomic<u64> g_presents{0};
std::atomic<bool> g_started{false};
// combined1120: the watchdog thread was detached and kept a Core::System* after the system was destroyed: at shutdown it could call IsPoweredOn on freed memory.
// Now it waits on g_stop_cv and is joined by StopWatchdog (System::Impl::ShutdownMainProcess, before the system goes away).
std::mutex g_stop_mu;
std::condition_variable g_stop_cv;
bool g_stop = false;
std::vector<std::thread> g_threads;
template <class D>
bool SleepOrStop(D d) {   // false: stop requested
    std::unique_lock lk{g_stop_mu};
    return !g_stop_cv.wait_for(lk, d, [] { return g_stop; });
}

using Clock = std::chrono::steady_clock;

std::string Where(u64 address) {
    std::scoped_lock lock{g_mod_mu};
    for (const Module& m : g_modules) {
        if (address >= m.base && address - m.base < m.size) {
            return fmt::format("{}+{:#x}", m.name, address - m.base);
        }
    }
    return fmt::format("{:#x}", address);
}

const char* StateName(u32 state) {
    switch (state & static_cast<u32>(Kernel::ThreadState::Mask)) {
    case 0:
        return "Initialized";
    case 1:
        return "Waiting";
    case 2:
        return "Runnable";
    case 3:
        return "Terminated";
    default:
        return "?";
    }
}

const char* WaitName(Kernel::ThreadWaitReasonForDebugging reason) {
    switch (reason) {
    case Kernel::ThreadWaitReasonForDebugging::None:
        return "None";
    case Kernel::ThreadWaitReasonForDebugging::Sleep:
        return "Sleep";
    case Kernel::ThreadWaitReasonForDebugging::IPC:
        return "IPC";
    case Kernel::ThreadWaitReasonForDebugging::Synchronization:
        return "Synchronization";
    case Kernel::ThreadWaitReasonForDebugging::ConditionVar:
        return "ConditionVar";
    case Kernel::ThreadWaitReasonForDebugging::Arbitration:
        return "Arbitration";
    case Kernel::ThreadWaitReasonForDebugging::Suspended:
        return "Suspended";
    default:
        return "?";
    }
}

void Watch(Core::System* system) {
    constexpr auto Quiet = std::chrono::seconds(8);
    constexpr auto Apart = std::chrono::seconds(10);
    constexpr int MaxDumps = 3;
    u64 seen = g_presents.load(std::memory_order_relaxed);
    auto last_progress = Clock::now();
    auto last_dump = Clock::time_point{};
    int dumps = 0;
    while (dumps < MaxDumps) {
        if (!SleepOrStop(std::chrono::seconds(1))) {
            return;
        }
        if (!system->IsPoweredOn() || system->ApplicationProcess() == nullptr) {
            LOG_INFO(Core, "sv1: watchdog ends (the application is gone), {} dumps", dumps);
            return;
        }
        const auto now = Clock::now();
        const u64 presents = g_presents.load(std::memory_order_relaxed);
        if (presents != seen) {
            seen = presents;
            last_progress = now;
            continue;
        }
        if (now - last_progress < Quiet || (dumps > 0 && now - last_dump < Apart)) {
            continue;
        }
        ++dumps;
        last_dump = now;
        const auto quiet_s = std::chrono::duration_cast<std::chrono::seconds>(now - last_progress).count();
        const std::string why = fmt::format("no present for {} s ({} presents so far), dump {} of {}", quiet_s, presents, dumps, MaxDumps);
        DumpGuestThreads(*system, why.c_str());
#if defined(SNAPRYU_NVN_HOST)
        if (dumps == 1 && Core::NvnBackend::IsLoaded()) {
            nvnh_hang_dump(why.c_str());   // hangstk
        }
#endif
    }
    LOG_INFO(Core, "sv1: watchdog ends after {} dumps", dumps);
}

} // Anonymous namespace

void NoteModule(std::string_view name, u64 base, u64 size) {
    std::scoped_lock lock{g_mod_mu};
    for (Module& m : g_modules) {
        if (m.name == name) {   // a new run in the same process: replaced
            m.base = base;
            m.size = size;
            return;
        }
    }
    g_modules.push_back(Module{std::string{name}, base, size});
}

void NotePresent() {
    g_presents.fetch_add(1, std::memory_order_relaxed);
}

void StartWatchdog(Core::System& system) {
    if (g_started.exchange(true)) {
        return;
    }
    {
        std::scoped_lock lk{g_stop_mu};
        g_stop = false;
    }
    if (const char* e = std::getenv("SNAPRYU_SV1"); e != nullptr && e[0] == '0') {
        LOG_INFO(Core, "sv1: off (SNAPRYU_SV1=0)");
        return;
    }
    LOG_INFO(Core, "sv1: watchdog on: guest threads are dumped after 8 s without a present (at most 3 dumps, 10 s apart; SNAPRYU_SV1=0 off)");
    {
        std::scoped_lock lk{g_stop_mu};
        g_threads.emplace_back(Watch, &system);
    }
}

void StopWatchdog() {
    std::vector<std::thread> threads;
    {
        std::scoped_lock lk{g_stop_mu};
        g_stop = true;
        threads.swap(g_threads);
    }
    g_stop_cv.notify_all();
    for (auto& t : threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    g_started.store(false);
}

// sv1 code: 32 instruction words from addr - 0x60, four to a line
static void DumpCode(Core::Memory::Memory& memory, const char* what, u64 addr) {
    const u64 from = (addr & ~u64{3}) - 0x60;
    if (!memory.IsValidVirtualAddressRange(from, 0x80)) {
        return;
    }
    for (int line = 0; line < 8; ++line) {
        const u64 a = from + static_cast<u64>(line) * 16;
        LOG_INFO(Core, "sv1:   code {} {}: {:08x} {:08x} {:08x} {:08x}", what, Where(a), memory.Read32(a), memory.Read32(a + 4), memory.Read32(a + 8),
                 memory.Read32(a + 12));
    }
}

void DumpGuestThreads(Core::System& system, const char* why) {
    Kernel::KProcess* const process = system.ApplicationProcess();
    if (process == nullptr) {
        LOG_INFO(Core, "sv1: {}: no application process", why);
        return;
    }
    auto& kernel = system.Kernel();
    std::array<const Kernel::KThread*, Core::Hardware::NUM_CPU_CORES> on_core{};
    for (size_t i = 0; i < on_core.size(); ++i) {
        on_core[i] = kernel.Scheduler(i).GetSchedulerCurrentThread();
    }
    std::vector<Kernel::KThread*> threads;
    for (auto& thread : process->GetThreadList()) {
        threads.push_back(std::addressof(thread));
        if (threads.size() >= 256) {
            break;
        }
    }
    LOG_INFO(Core, "sv1: ===== guest thread dump: {}: {} threads", why, threads.size());
    {
        std::scoped_lock lock{g_mod_mu};
        for (const Module& m : g_modules) {
            LOG_INFO(Core, "sv1: module {} {:#x} +{:#x}", m.name, m.base, m.size);
        }
    }
    auto& memory = process->GetMemory();
    for (Kernel::KThread* thread : threads) {
        const Kernel::Svc::ThreadContext ctx = thread->GetContext();
        const u32 state = static_cast<u32>(thread->GetRawState());
        int core = -1;
        for (size_t i = 0; i < on_core.size(); ++i) {
            if (on_core[i] == thread) {
                core = static_cast<int>(i);
            }
        }
        const std::string running = core >= 0 ? fmt::format(" ON CORE {} (context may be stale)", core) : std::string{};
        LOG_INFO(Core,
                 "sv1: thread {} prio {} core active {} current {} state {} ({:#x}) wait {} svc {} ({:#x}) suspend {:#x} addrkey {:#x} "
                 "arbkey {:#x} tls {:#x}{}",
                 thread->GetThreadId(), thread->GetPriority(), thread->GetActiveCore(), thread->GetCurrentCore(), StateName(state), state,
                 WaitName(thread->GetWaitReasonForDebugging()), thread->IsCallingSvc() ? "in" : "out", thread->GetSvcId(),
                 thread->GetSuspendFlags(), GetInteger(thread->GetAddressKey()), thread->GetAddressArbiterKey(),
                 GetInteger(thread->GetTlsAddress()), running);
        LOG_INFO(Core, "sv1:   pc {} lr {} sp {:#x} fp {:#x} x0 {:#x} x1 {:#x} x2 {:#x} x3 {:#x}", Where(ctx.pc), Where(ctx.lr), ctx.sp,
                 ctx.fp, ctx.r[0], ctx.r[1], ctx.r[2], ctx.r[3]);
        // The frame-pointer chain: [fp] = the caller's fp, [fp + 8] = the return address
        std::string frames;
        u64 fp = ctx.fp;
        int n = 0;
        for (; n < 24; ++n) {
            if (fp == 0 || (fp & 0xF) != 0 || !memory.IsValidVirtualAddressRange(fp, 16)) {
                break;
            }
            const u64 next = memory.Read64(fp);
            const u64 ret = memory.Read64(fp + 8);
            if (ret == 0) {
                break;
            }
            frames += fmt::format(" {}", Where(ret));
            if (next <= fp) {
                frames += " (fp chain ends)";
                ++n;
                break;
            }
            fp = next;
        }
        LOG_INFO(Core, "sv1:   frames {}:{}", n, frames.empty() ? std::string{" (none)"} : frames);
        if (core >= 0 || state == 0x2) {
            DumpCode(memory, "pc", ctx.pc);
            if (ctx.fp != 0 && (ctx.fp & 0xF) == 0 && memory.IsValidVirtualAddressRange(ctx.fp, 16)) {
                DumpCode(memory, "caller", memory.Read64(ctx.fp + 8));
            }
            LOG_INFO(Core, "sv1:   regs x4 {:#x} x5 {:#x} x6 {:#x} x7 {:#x} x8 {:#x} x19 {:#x} x20 {:#x} x21 {:#x} x22 {:#x}", ctx.r[4], ctx.r[5], ctx.r[6],
                     ctx.r[7], ctx.r[8], ctx.r[19], ctx.r[20], ctx.r[21], ctx.r[22]);
            for (int line = 0; line < 24 && memory.IsValidVirtualAddressRange(ctx.sp + static_cast<u64>(line) * 32, 32); ++line) {
                const u64 a = ctx.sp + static_cast<u64>(line) * 32;
                LOG_INFO(Core, "sv1:   stack sp+{:#05x}: {:016x} {:016x} {:016x} {:016x}", line * 32, memory.Read64(a), memory.Read64(a + 8), memory.Read64(a + 16),
                         memory.Read64(a + 24));
            }
        }
    }
    LOG_INFO(Core, "sv1: ===== end of dump");
}

} // namespace Core::Sv1
