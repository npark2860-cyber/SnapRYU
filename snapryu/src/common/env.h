// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

#include "common/common_types.h"

namespace Common {

namespace Detail {

[[nodiscard]] inline bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const char ca = a[i] >= 'A' && a[i] <= 'Z' ? static_cast<char>(a[i] - 'A' + 'a') : a[i];
        const char cb = b[i] >= 'A' && b[i] <= 'Z' ? static_cast<char>(b[i] - 'A' + 'a') : b[i];
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

} // namespace Detail

[[nodiscard]] inline const char* EnvCStr(const char* name) noexcept {
    const char* const value = std::getenv(name);
    return (value != nullptr && value[0] != '\0') ? value : nullptr;
}

[[nodiscard]] inline std::string_view EnvStr(const char* name, std::string_view fallback = {}) noexcept {
    const char* const value = EnvCStr(name);
    return value != nullptr ? std::string_view{value} : fallback;
}

[[nodiscard]] inline bool EnvBool(const char* name, bool fallback = false) noexcept {
    const char* const raw = EnvCStr(name);
    if (raw == nullptr) {
        return fallback;
    }
    const std::string_view v{raw};
    if (Detail::EqualsIgnoreCase(v, "0") || Detail::EqualsIgnoreCase(v, "false") ||
        Detail::EqualsIgnoreCase(v, "off") || Detail::EqualsIgnoreCase(v, "no")) {
        return false;
    }
    if (Detail::EqualsIgnoreCase(v, "1") || Detail::EqualsIgnoreCase(v, "true") ||
        Detail::EqualsIgnoreCase(v, "on") || Detail::EqualsIgnoreCase(v, "yes")) {
        return true;
    }
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 0);
    return end != raw ? (parsed != 0) : fallback;
}

[[nodiscard]] inline u64 EnvU64(const char* name, u64 fallback = 0, int base = 0) noexcept {
    const char* const raw = EnvCStr(name);
    if (raw == nullptr) {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, base);
    return end != raw ? static_cast<u64>(parsed) : fallback;
}

[[nodiscard]] inline u64 EnvClampedU64(const char* name, u64 fallback, u64 low, u64 high,
                                       int base = 10) noexcept {
    const char* const raw = EnvCStr(name);
    if (raw == nullptr) {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, base);
    if (end == raw) {
        return fallback;
    }
    return std::clamp<u64>(static_cast<u64>(parsed), low, high);
}

[[nodiscard]] inline s64 EnvI64(const char* name, s64 fallback = 0, int base = 0) noexcept {
    const char* const raw = EnvCStr(name);
    if (raw == nullptr) {
        return fallback;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(raw, &end, base);
    return end != raw ? static_cast<s64>(parsed) : fallback;
}

[[nodiscard]] inline double EnvF64(const char* name, double fallback = 0.0) noexcept {
    const char* const raw = EnvCStr(name);
    if (raw == nullptr) {
        return fallback;
    }
    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    return end != raw ? parsed : fallback;
}

#ifdef _WIN32
[[nodiscard]] std::optional<std::wstring> EnvWStr(const wchar_t* name);
void SetEnvWStr(const wchar_t* name, const std::optional<std::wstring>& value) noexcept;
#endif

} // namespace Common
