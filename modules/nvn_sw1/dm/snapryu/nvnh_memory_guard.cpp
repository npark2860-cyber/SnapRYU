// SPDX-License-Identifier: GPL-3.0-or-later
#include "nvnh_memory_guard.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {
struct Stop {};
thread_local unsigned depth{};
std::atomic<unsigned> stopped{}, notified{};
std::atomic<bool> enabled{};
nvnh_stop_info info{};
std::atomic<void (*)(void)> notification{};
void Notify() {
    if (!enabled.load(std::memory_order_acquire)) return;
    if (stopped.load(std::memory_order_acquire) != 2) return;
    auto fn = notification.load(std::memory_order_acquire);
    if (fn && !notified.exchange(1, std::memory_order_acq_rel)) fn();
}
} // namespace

extern "C" int nvnh_guard_active(void) { return depth != 0; }
extern "C" int nvnh_guard_enabled(void) { return enabled.load(std::memory_order_relaxed); }
extern "C" void nvnh_guard_enable(int native_switch2) {
    bool on = native_switch2 != 0;
    const char* const names[] = {"DM_VK_FOUNDATION_F1", "DM_VK_FOUNDATION_F4"};
    for (const char* name : names) {
        const char* v = std::getenv(name);
        if (v && !std::strcmp(v, "0")) on = false;
    }
    enabled.store(on, std::memory_order_release);
}
extern "C" int nvnh_memory_stopped(void) { return enabled.load(std::memory_order_acquire) && stopped.load(std::memory_order_acquire) != 0; }
extern "C" int nvnh_memory_stop_info(nvnh_stop_info* out) {
    if (stopped.load(std::memory_order_acquire) != 2 || !out) return 0;
    *out = info;
    return 1;
}
extern "C" void nvnh_guard_set_notify(void (*fn)(void)) { notification.store(fn, std::memory_order_release); }
extern "C" void nvnh_guard_notify(void) { Notify(); }
extern "C" void nvnh_memory_latch(int reason, int result, const char* site, uint64_t bytes) {
    if (!nvnh_guard_enabled()) return;
    unsigned expected = 0;
    if (stopped.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        info = {reason, result, bytes, site};
        stopped.store(2, std::memory_order_release);
    }
}
extern "C" void nvnh_memory_stop(int reason, int result, const char* site, uint64_t bytes) {
    nvnh_memory_latch(reason, result, site, bytes);
    if (depth && nvnh_memory_stopped()) throw Stop{};
}
extern "C" void nvnh_guard_check(void) {
    if (depth && nvnh_memory_stopped()) throw Stop{};
}
extern "C" int nvnh_guard_run(void (*body)(void*), void* context) {
    if (!nvnh_guard_enabled()) { body(context); return 1; }
    if (depth) { nvnh_guard_check(); body(context); return 1; }
    if (nvnh_memory_stopped()) { Notify(); return 0; }
    depth = 1;
    try {
        body(context);
        nvnh_guard_check();
        depth = 0;
        return 1;
    } catch (const Stop&) {
        depth = 0;
        Notify();
        return 0;
    } catch (const std::bad_alloc&) {
        depth = 0;
        nvnh_memory_stop(NVNH_STOP_INTERNAL, 0, "host allocation failed at native boundary", 0);
        Notify();
        return 0;
    } catch (...) {
        depth = 0;
        if (nvnh_memory_stopped()) { Notify(); return 0; }
        throw;
    }
}
