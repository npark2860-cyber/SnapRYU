// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/platform_policy/platform_policy.h"

namespace Core::PlatformPolicy {

const CoreBootPolicy& ForPlatform(bool is_switch2) {
    return is_switch2 ? GetSwitch2Policy() : GetSwitch1Policy();
}

} // namespace Core::PlatformPolicy
