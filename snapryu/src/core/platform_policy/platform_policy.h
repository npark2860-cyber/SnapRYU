// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string_view>
#include "common/common_types.h"

namespace Core::PlatformPolicy {

struct CoreBootPolicy {
    std::string_view name;
    bool is_switch2{};
    bool release_device_memory_on_shutdown{};
    void (*apply_boot_environment)(u64 program_id){};
};

const CoreBootPolicy& GetSwitch1Policy();
const CoreBootPolicy& GetSwitch2Policy();
const CoreBootPolicy& ForPlatform(bool is_switch2);

} // namespace Core::PlatformPolicy
