// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdio>
#include <QApplication>
#include <QIcon>
#include "common/logging.h"
#include "common/scm_rev.h"
#include "core/nvn/nvn_layer.h"
#include "qt_common/qt_common.h"
#include "startup_checks.h"
#if defined(_WIN32) && defined(HAS_NCE)
#include "core/arm/nce/current_nce_context.h"
#endif

#if YUZU_ROOM
#include <cstring>
#include "dedicated_room/yuzu_room.h"
#endif
#ifdef __unix__
#include "qt_common/gui_settings.h"
#endif

#ifndef _WIN32
#include <sys/resource.h>
#endif

#if defined(__APPLE__)
#include <climits>
#include <cstdlib>
#include <cstring>
#endif

#include "main_window.h"

#ifdef _WIN32
#include <QScreen>

static void OverrideWindowsFont() {
    // Qt5 chooses these fonts on Windows and they have fairly ugly alphanumeric/cyrillic characters
    // Asking to use "MS Shell Dlg 2" gives better other chars while leaving the Chinese Characters.
    const QString startup_font = QApplication::font().family();
    const QStringList ugly_fonts = {QStringLiteral("SimSun"), QStringLiteral("PMingLiU")};
    if (ugly_fonts.contains(startup_font)) {
        QApplication::setFont(QFont(QStringLiteral("MS Shell Dlg 2"), 9, QFont::Normal));
    }
}
#endif

static Qt::HighDpiScaleFactorRoundingPolicy GetHighDpiRoundingPolicy() {
#ifdef _WIN32
    // For Windows, we want to avoid scaling artifacts on fractional scaling ratios.
    // This is done by setting the optimal scaling policy for the primary screen.

    // Create a temporary QApplication.
    int temp_argc = 0;
    char** temp_argv = nullptr;
    QApplication temp{temp_argc, temp_argv};

    // Get the current screen geometry.
    const QScreen* primary_screen = QGuiApplication::primaryScreen();
    if (primary_screen == nullptr) {
        return Qt::HighDpiScaleFactorRoundingPolicy::PassThrough;
    }

    const QRect screen_rect = primary_screen->geometry();
    const qreal real_ratio = primary_screen->devicePixelRatio();
    const qreal real_width = std::trunc(screen_rect.width() * real_ratio);
    const qreal real_height = std::trunc(screen_rect.height() * real_ratio);

    // Recommended minimum width and height for proper window fit.
    // Any screen with a lower resolution than this will still have a scale of 1.
    constexpr qreal minimum_width = 1350.0;
    constexpr qreal minimum_height = 900.0;

    const qreal width_ratio = std::max(1.0, real_width / minimum_width);
    const qreal height_ratio = std::max(1.0, real_height / minimum_height);

    // Get the lower of the 2 ratios and truncate, this is the maximum integer scale.
    const qreal max_ratio = std::trunc(std::min(width_ratio, height_ratio));
    return max_ratio > real_ratio ? Qt::HighDpiScaleFactorRoundingPolicy::Round
                                  : Qt::HighDpiScaleFactorRoundingPolicy::Floor;
#else
    // Other OSes should be better than Windows at fractional scaling.
    return Qt::HighDpiScaleFactorRoundingPolicy::PassThrough;
#endif
}

// u1: SnapRYU started again by an earlier one (main_window.cpp BootGame after its NVN layer ran)
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>
#include <string_view>
#include <vector>
#include <QDir>
#include <QProcess>
#include <QStringList>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
void RefreshWindowsMuiCacheFriendlyName() {
    if (HMODULE shell32 = LoadLibraryW(L"shell32.dll")) {
        using SetAppIdFn = HRESULT(WINAPI*)(PCWSTR);
        if (auto set_app_id = reinterpret_cast<SetAppIdFn>(
                GetProcAddress(shell32, "SetCurrentProcessExplicitAppUserModelID"))) {
            set_app_id(L"SnapRYU");
        }
    }

    std::wstring module_path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(nullptr, module_path.data(),
                                             static_cast<DWORD>(module_path.size()));
        if (len == 0) {
            return;
        }
        if (len < module_path.size() - 1) {
            module_path.resize(len);
            break;
        }
        if (module_path.size() >= 32768) {
            return;
        }
        module_path.resize(module_path.size() * 2);
    }

    HKEY key = nullptr;
    if (RegOpenKeyExW(
            HKEY_CURRENT_USER,
            LR"(Software\Classes\Local Settings\Software\Microsoft\Windows\Shell\MuiCache)",
            0, KEY_QUERY_VALUE | KEY_SET_VALUE, &key) != ERROR_SUCCESS) {
        return;
    }

    constexpr wchar_t kDesiredName[] = L"SnapRYU";
    const auto write_desired = [&](const wchar_t* name) {
        RegSetValueExW(key, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(kDesiredName),
                       static_cast<DWORD>(sizeof(kDesiredName)));
    };

    const std::wstring value_name = module_path + L".FriendlyAppName";
    wchar_t existing[64]{};
    DWORD type = 0;
    DWORD bytes = sizeof(existing) - sizeof(wchar_t);
    const LSTATUS status = RegQueryValueExW(
        key, value_name.c_str(), nullptr, &type,
        reinterpret_cast<LPBYTE>(existing), &bytes);
    if (status != ERROR_SUCCESS || type != REG_SZ || bytes != sizeof(kDesiredName) ||
        std::wcscmp(existing, kDesiredName) != 0) {
        write_desired(value_name.c_str());
    }
    RegCloseKey(key);
}
} // namespace
#endif
extern QStringList g_snapryu_relaunch_args;

int main(int argc, char* argv[]) {
#if defined(_WIN32) && defined(HAS_NCE)
    // Reserve the directly addressable slots before Qt and graphics drivers allocate TLS.
    Core::NCE::CurrentNceContext::ReserveDirectSlots();
#endif
#ifdef _WIN32
    RefreshWindowsMuiCacheFriendlyName();
    // u1: wait until the SnapRYU that started this one has exited, before anything else, so two never run at once (argv is left as it is:
    // the main window skips the option, and Qt keeps reading the command line as Unicode)
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--snapryu-wait-pid") == 0) {
            const DWORD pid = static_cast<DWORD>(std::strtoul(argv[i + 1], nullptr, 10));
            if (HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid)) {
                WaitForSingleObject(h, INFINITE);
                CloseHandle(h);
            }
            break;
        }
    }
#endif
#if YUZU_ROOM
    bool launch_room = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--room") == 0) {
            launch_room = true;
        }
    }

    if (launch_room) {
        LaunchRoom(argc, argv, true);
        return 0;
    }
#endif

    bool has_broken_vulkan = false;
    bool is_child = false;
    if (CheckEnvVars(&is_child)) {
        return 0;
    }

    if (StartupChecks(argv[0], &has_broken_vulkan,
                      Settings::values.perform_vulkan_check.GetValue())) {
        return 0;
    }

#ifdef YUZU_CRASH_DUMPS
    Breakpad::InstallCrashHandler();
#endif

    // Init settings params
    QCoreApplication::setOrganizationName(QStringLiteral("SnapRYU"));
    QCoreApplication::setApplicationName(QStringLiteral("SnapRYU"));
    QCoreApplication::setApplicationVersion(QString::fromUtf8(Common::g_build_version));

    // Increases the maximum open file limit.
    // TODO: This should be common to all frontends.
#ifdef _WIN32
    // MSVCRT limits this to 2048 for some inexplicable (and likely arcane) reason,
    // so we have to account for that as well.
#ifdef __MSVCRT__
    _setmaxstdio(2048);
#else
    _setmaxstdio(8192);
#endif // __MSVCRT__
#elif defined(__unix__) || defined(__APPLE__)
    // Set the max open file limit to 8192, or the hard limit.
    // Most sane systems should not hit the hard limit here.
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rl.rlim_cur = std::min<rlim_t>(8192, rl.rlim_max);
        setrlimit(RLIMIT_NOFILE, &rl);
    }
#endif // _WIN32

#if defined(__APPLE__)
    // Convert the relative path to an absolute path before the chdir
    char resolved[PATH_MAX];
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-u") == 0 || strcmp(argv[i], "-input-profile") == 0) {
            ++i;
        } else if (argv[i][0] != '-' && argv[i][0] != '/' && realpath(argv[i], resolved)) {
            argv[i] = strdup(resolved);
        }
    }

    // If you start a bundle (binary) on OSX without the Terminal, the working directory is "/".
    // But since we require the working directory to be the executable path for the location of
    // the user folder in the Qt Frontend, we need to cd into that working directory
    const auto bin_path = Common::FS::GetBundleDirectory() / "..";
    chdir(Common::FS::PathToUTF8String(bin_path).c_str());
#endif

#ifdef __unix__
    // Set the DISPLAY variable in order to open web browsers
    // TODO (lat9nq): Find a better solution for AppImages to start external applications
    if (QString::fromLocal8Bit(qgetenv("DISPLAY")).isEmpty()) {
        qputenv("DISPLAY", ":0");
    }

    if (GraphicsBackend::GetForceX11() && qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM"))
        qputenv("QT_QPA_PLATFORM", "xcb");

    // Fix the Wayland appId. This needs to match the name of the .desktop file without the .desktop
    // suffix.
    QGuiApplication::setDesktopFileName(QStringLiteral("org.snapryu.SnapRYU"));
#endif

    auto rounding_policy = GetHighDpiRoundingPolicy();
    QApplication::setHighDpiScaleFactorRoundingPolicy(rounding_policy);

#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
    // Disables the "?" button on all dialogs. Disabled by default on Qt6.
    QCoreApplication::setAttribute(Qt::AA_DisableWindowContextHelpButton);
#endif

    // Enables the core to make the qt created contexts current on std::threads
    QCoreApplication::setAttribute(Qt::AA_DontCheckOpenGLContextThreadAffinity);

#ifdef _WIN32
    QApplication::setStyle(QStringLiteral("windowsvista"));
#endif

    QApplication app(argc, argv);
    QGuiApplication::setApplicationDisplayName(QString::fromUtf8(Common::g_build_fullname));
    QGuiApplication::setWindowIcon(QIcon(QStringLiteral(":/img/snapryu.ico")));

#ifdef _WIN32
    OverrideWindowsFont();
#endif

    // Workaround for QTBUG-85409, for Suzhou numerals the number 1 is actually \u3021
    // so we can see if we get \u3008 instead
    // TL;DR all other number formats are consecutive in unicode code points
    // This bug is fixed in Qt6, specifically 6.0.0-alpha1
#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
    const QLocale locale = QLocale::system();
    if (QStringLiteral("\u3008") == locale.toString(1)) {
        QLocale::setDefault(QLocale::system().name());
    }
#endif

    // Qt changes the locale and causes issues in float conversion using std::to_string() when
    // generating shaders
    setlocale(LC_ALL, "C");

    int rc = 0;
    {   // u1: the window is destroyed (settings saved) before SnapRYU is started again
        MainWindow main_window{has_broken_vulkan};
        // After settings have been loaded by GMainWindow, apply the filter
        main_window.show();

        app.connect(&app, &QGuiApplication::applicationStateChanged, &main_window, &MainWindow::OnAppFocusStateChanged);
        rc = app.exec();
    }
    if (!g_snapryu_relaunch_args.isEmpty()) {
        QStringList a;
        a << QStringLiteral("--snapryu-wait-pid") << QString::number(QCoreApplication::applicationPid());
        a << g_snapryu_relaunch_args;
        QProcess::startDetached(QCoreApplication::applicationFilePath(), a, QDir::currentPath());
    }

    const bool nvn_ran_in_process = Core::NvnLayer::RanInProcess();
    if (QtCommon::emu_thread) {
        QtCommon::emu_thread->disconnect();
        QtCommon::emu_thread->ForceStop();
        QtCommon::emu_thread->wait();
        QtCommon::emu_thread.reset();
    }
    if (QtCommon::system && QtCommon::system->IsPoweredOn()) {
        QtCommon::system->ShutdownMainProcess();
    }
    QtCommon::system.reset();
    QtCommon::provider.reset();
    QtCommon::vfs.reset();
    QtCommon::rootObject = nullptr;
    if (nvn_ran_in_process) {
        Core::NvnLayer::PrepareProcessExit();
    }
    Common::Log::Stop();
    std::fflush(nullptr);
#ifdef _WIN32
    if (nvn_ran_in_process) {
        // Detached worker threads inside the modular NVN backend DLLs live for the process;
        // all GPU, cache, save, config, and log state is already flushed and torn down above,
        // so exit directly without running LdrShutdownProcess/static destructors under them.
        TerminateProcess(GetCurrentProcess(), static_cast<UINT>(rc));
    }
#endif
    return rc;
}
