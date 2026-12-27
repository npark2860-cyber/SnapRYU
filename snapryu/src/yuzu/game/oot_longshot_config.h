// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <QSettings>
#include "common/fs/path_util.h"
#include "common/oot_longshot.h"

namespace OotLongshotConfig {

using Common::OotLongshot::Mode;

inline QString Path() {
    return QString::fromStdString(Common::FS::GetEdenPathString(Common::FS::EdenPath::ConfigDir)) +
           QStringLiteral("/oot-longshot.ini");
}

inline Mode Read() {
    QSettings config(Path(), QSettings::IniFormat);
    bool ok = false;
    const int value = config.value(QStringLiteral("Ocarina/Mode"),
                                   static_cast<int>(Common::OotLongshot::Default)).toInt(&ok);
    return ok && config.status() == QSettings::NoError ? Common::OotLongshot::Decode(value)
                                                       : Mode::Off;
}

inline bool Save(Mode mode) {
    QSettings config(Path(), QSettings::IniFormat);
    config.setValue(QStringLiteral("Ocarina/Mode"), static_cast<int>(mode));
    config.sync();
    return config.status() == QSettings::NoError;
}

} // namespace OotLongshotConfig
