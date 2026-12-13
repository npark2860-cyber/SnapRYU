// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/platform_policy/platform_policy.h"

#include "common/cpu_features.h"
#include "common/settings.h"
#include "core/hle/kernel/board/nintendo/nx/k_system_control.h"

namespace Core::PlatformPolicy {

namespace {

void ApplySwitch1BootEnvironment(u64 /*program_id*/) {
    Kernel::Board::Nintendo::Nx::KSystemControl::SetApplicationProgramId(0);
    Settings::SetCurrentProgramIsSwitch2(false);
    Common::g_wall_clock.SetGuestCNTFRQ(Common::WallClock::CNTFRQ);
}

constexpr CoreBootPolicy kSwitch1Policy{
    .name = "Switch 1 (NVN1 / Isolated)",
    .is_switch2 = false,
    .release_device_memory_on_shutdown = false,
    .apply_boot_environment = &ApplySwitch1BootEnvironment,
};

} // namespace

const CoreBootPolicy& GetSwitch1Policy() {
    return kSwitch1Policy;
}

} // namespace Core::PlatformPolicy
