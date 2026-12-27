// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "common/common_types.h"

namespace Core::NvnLayer {

void StartOotProfile(u64 counter, bool reduced_docked);
void ReportOotProfile(u64 ticket, u32 width, u32 height);

} // namespace Core::NvnLayer
