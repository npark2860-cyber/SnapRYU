// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/platform_policy/platform_policy.h"

#include <cerrno>
#include <cstdlib>

#include "common/cpu_features.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/settings.h"
#include "core/hle/kernel/board/nintendo/nx/k_system_control.h"

namespace Core::PlatformPolicy {

namespace {

void ApplySwitch2BootEnvironment(u64 program_id) {
    Kernel::Board::Nintendo::Nx::KSystemControl::SetApplicationProgramId(program_id);
    Settings::SetCurrentProgramIsSwitch2(true);

    if (const auto ram = Common::GetHostRam(); Common::IsBelowSwitch2RamMinimum(ram)) {
        using namespace Common::Literals;
        LOG_WARNING(Core,
                    "Low host RAM: {:.3g} GB {}; Switch 2 titles need at least 16 GB (32 GB "
                    "recommended)",
                    static_cast<f64>(ram.bytes) / f64{1_GiB},
                    ram.installed ? "installed" : "usable");
    }

    if (Settings::values.memory_layout_mode.GetValue() != Settings::MemoryLayout::Memory_12Gb) {
        LOG_INFO(Core, "Switch 2 program: using the 12 GiB memory layout");
        Settings::values.memory_layout_mode.SetGlobal(false);
        Settings::values.memory_layout_mode.SetValue(Settings::MemoryLayout::Memory_12Gb);
    }

    static const u64 forced_cntfrq = []() -> u64 {
        const char* value = std::getenv("EDEN_NX2_CNTFRQ");
        if (value == nullptr || *value == '\0' || *value == '-') {
            return 0ULL;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        if (errno != 0 || end == value || *end != '\0' || parsed == 0ULL) {
            LOG_WARNING(Core, "Invalid EDEN_NX2_CNTFRQ='{}'; falling back to default {} Hz",
                        value, Common::WallClock::Switch2CNTFRQ);
            return 0ULL;
        }
        return static_cast<u64>(parsed);
    }();
    const u64 cntfrq = forced_cntfrq != 0 ? forced_cntfrq : Common::WallClock::Switch2CNTFRQ;
    Common::g_wall_clock.SetGuestCNTFRQ(cntfrq);
    LOG_INFO(Core, "Guest counter frequency: {} Hz", cntfrq);
}

constexpr CoreBootPolicy kSwitch2Policy{
    .name = "Switch 2 (NVN2 / Isolated)",
    .is_switch2 = true,
    .release_device_memory_on_shutdown = true,
    .apply_boot_environment = &ApplySwitch2BootEnvironment,
};

} // namespace

const CoreBootPolicy& GetSwitch2Policy() {
    return kSwitch2Policy;
}

} // namespace Core::PlatformPolicy
