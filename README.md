# SnapRYU 2.1

SnapRYU is a fork of the [Eden](https://git.eden-emu.dev/eden-emu/eden) Nintendo Switch emulator, built for **Windows on ARM (ARM64) PCs** with native ARM64 execution (**NCE**), physically separated **Switch 1 (`NVN1`) / Switch 2 (`NVN2`) modular NVN host backends**, an optional bundled **Turnip** Vulkan driver for Adreno X1-85, **LSFG ARM64** frame generation, optional **PC AMD FSR 4 (Snapdragon Hexagon NPU)** upscaling, and **Go mode** streaming for Android phones and tablets.

SnapRYU targets Windows on ARM64 PCs. It has been tested only on Snapdragon X / Adreno X1-85 PCs; other GPUs and drivers have not been verified.

> SnapRYU does not include games, keys, firmware, `Lossless.dll`, AMD FSR 4 weights, or Qualcomm QNN runtime binaries.

## What's new in SnapRYU 2.1

- **Pokémon Legends: Z-A** keeps the instance counts and completion values needed to draw the metal fence at Lumiose Station. The fence was visible in all 1,036 captures from new games across both editions and both rendering modes (NVN and GPU emulation). The walls were visible at the test location.
- **Donkey Kong Bananza** on NVN2 and Turnip now draws GSR1 directly into the HDR target. This avoids reusing stale image data that caused repeated source frames with LSFG enabled. In a paired test of 1,043 changing inputs, the old path repeated 218 outputs and the new path repeated none.
- **LSFG** handles presentation waits and fences more reliably. If periodic stalls persist, try closing monitor brightness utilities temporarily. In testing, DDC/CI polling delayed graphics submissions on one system.
- **FSR 4 NPU** updates motion vector processing, shader build dependencies, and synchronization and cleanup of shared images.

The public LSFG adapter and Turnip driver are unchanged from 2.0. LSFG still requires your own `Lossless.dll`. See [Optional Add-ons](#optional-add-ons-user-supplied) for setup.

## Features introduced in SnapRYU 2.0

- **Switch 1 + Switch 2 Dual Modular NVN Host Architecture:**
  - Physically separated host backend DLLs: `snapryu_nvn_sw1.dll` (Switch 1 NVN1) and `snapryu_nvn_sw2.dll` (Switch 2 NVN2), plus `snapryu_zbic.dll`.
  - Windows ARM64 NCE H-gate / S-gate host bridge (`SNAPRYU_NVN_GATE_SLOW=1`), `nx2:vi2` display output, `F1`/`F4` NVN memory coordinator, `s46` async replay thread, `S52::KSleep` guest-core yielding across blocking NVN waits (`nvnSyncWait`, `nvnQueueFinish`, `nvnQueuePresentTexture`, `nvnWindowAcquireTexture`, and `s46` backpressure), and Switch 2 NUP/NSO + NVN2 shader recompiler bridge support.
- **LSFG ARM64 Queue-1 Async Frame Generation & In-Frame Vulkan Overlay:**
  - Runs LSFG generation on a dedicated second Vulkan graphics queue (`queue 1`, `DM_LSFG_QUEUE2=1`) when exposed by the driver, preventing LSFG compute from blocking the main queue; non-blocking present-slot selection (`DM_LSFG_WAIT=0`) and live `F10` pause/resume (`Shift+F10` toggles docked mode).
  - In-frame Vulkan performance overlay (`DM_VK_OVERLAY=1`, Pretendard font, click for FPS-only, scroll wheel for opacity, Driver/RAM/VRAM stats) avoiding Win32 layered-window DWM stalls while LSFG is active.
- **Optional PC AMD FSR 4 (Snapdragon Hexagon NPU) Integration:**
  - In-process Vulkan 1.3 FP32 + Hexagon HTP NPU upscaler (720p / 1080p / 1440p tiers) selectable under **Graphics -> Window Adapting Filter -> AMD FSR 4 (Snapdragon Hexagon NPU)**, plus Switch 2 `OP_DLSS` hook.
  - Per AMD and Qualcomm licenses, FSR 4 weights and QNN/ORT runtime DLLs are not redistributed; see `tools/fsr4_npu/README.md` (and `FSR4-NPU-GUIDE-KO.md` in the binary release).
- **UI, Compatibility, and Turnip Updates (includes unpublished 1.2 changes):**
  - Performance overlay redesign (Pretendard font, fixed-width digits), Windows GPU preemption startup notice, cleaned-up Graphics / Vulkan Driver UI layout, and Bayonetta 3 shader cache inheritance & Turnip purple-dot fix.
  - Updated bundled Turnip driver (`turnip\vulkan_freedreno.dll`, SHA-256 `4e30ae22db3f0ed46f0ac5aca8a5cb4d3c1bb2c93f968a1eeec65d2c6dabe3c6`, static CRT, zero VC++ runtime dependencies) based on `npark2860-cyber/mesa_turnip` (`2f2d81c8`) with WDDM sparse residency, `VK_EXT_external_memory_host`, `VK_KHR_shader_quad_control`, ir3/tessellation/mesh, and native tiled WSI updates (`turnip-patches/snapryu-2.0-on-2f2d81c8.patch`).
- **Release Diagnostics Cleanup:**
  - Frame/picture-change probes (`bak123`–`bak131`, `pm122`, `s52sync`, `LSFG_ASYNC`) are gated OFF by default in release builds and can be re-enabled for troubleshooting via `DM_VK_BAK_DIAG=1`. See `docs/DIAGNOSTIC_SWITCHES.md`.

## Download

From the GitHub Releases page:

| File | Description |
|---|---|
| [SnapRYU-2.1-Windows-ARM64.zip](https://github.com/npark2860-cyber/SnapRYU/releases/download/v2.1/SnapRYU-2.1-Windows-ARM64.zip) | SnapRYU 2.1 Windows ARM64 binary package (zero VC++ runtime imports) |
| [SnapRYU-2.1-source.zip](https://github.com/npark2860-cyber/SnapRYU/releases/download/v2.1/SnapRYU-2.1-source.zip) | GPL source archive (`snapryu/`, `modules/`, `go-host/`, `native-lsfg/`, `turnip-patches/`, `tools/`, `docs/`) |
| `SnapRYU-Go-1.0-b110-ARM64.apk` | Android app for Go mode (unchanged; download from the `v1.0-b110` release) |

## Install

1. Extract `SnapRYU-2.1-Windows-ARM64.zip` to any folder. Keep `SnapRYU.exe`, `snapryu_nvn_sw1.dll`, `snapryu_nvn_sw2.dll`, `snapryu_zbic.dll`, `snapryu_go_host.dll`, `lsfg_arm64.dll`, and the `turnip\` folder together.
2. Run `SnapRYU.exe`. No Visual C++ Redistributable installation is required.
3. Add your own Switch keys and firmware under `%APPDATA%\SnapRYU` (or create a `user` folder next to `SnapRYU.exe` for portable mode).

## Optional Add-ons (User-Supplied)

### LSFG 2X Frame Generation
The bundled `lsfg_arm64.dll` is the clean public build with no embedded Lossless Scaling shaders:
1. Purchase [Lossless Scaling](https://store.steampowered.com/app/993090/Lossless_Scaling/) on Steam.
2. Copy `Lossless.dll` from its installation folder next to `SnapRYU.exe`.
3. Enable **Enable LSFG 2X (GPU)** in **Graphics -> Advanced** (press `F10` in-game to pause/resume).

### PC AMD FSR 4 (Snapdragon Hexagon NPU)
1. Place Windows ARM64 `onnxruntime-win-arm64-qnn` and Qualcomm QNN HTP DLLs under `<SnapRYU folder>\npu\runtime\`.
2. Extract FSR 4 artifacts from your local AMD FidelityFX SDK 2.0.0 using `tools/fsr4_npu/build_fsr4_pc.ps1` into `<SnapRYU folder>\npu\fsr4\`.
3. Select **AMD FSR 4 (Snapdragon Hexagon NPU)** under **Graphics -> Window Adapting Filter**.

### Go Mode (Android Phone / Tablet)
Install `SnapRYU-Go-1.0-b110-ARM64.apk` (from the `v1.0-b110` release), connect PC and Android device to the same private network, and start **Tools -> Go Mode** to pair via QR code (TCP port 26762, DTLS-SRTP media).

## Repository Layout & Building from Source

- `snapryu/`: Emulator core, Qt UI, NCE, Vulkan renderer, FSR 4 NPU adapter, and `src/nvn_host/` CMake integration.
- `modules/nvn_sw1/` and `modules/nvn_sw2/`: Isolated Switch 1 (NVN1) and Switch 2 (NVN2) modular host backend sources.
- `go-host/`: Go mode host DLL (`snapryu_go_host.dll`).
- `native-lsfg/`: Public ARM64 LSFG adapter DLL (`lsfg_arm64.dll`, loads user-supplied `Lossless.dll`).
- `turnip-patches/`: Turnip patches (`0001`–`0007` on `16f87fbc`, `cemu/`, and `snapryu-2.0-on-2f2d81c8.patch` on `2f2d81c8`).
- `tools/`: Build scripts (`build_nx2.py`, `build_turnip.py`), FSR 4 NPU extraction scripts (`tools/fsr4_npu/`), and offline diagnostic analyzers (`tools/diagnostics/`).
- `docs/DIAGNOSTIC_SWITCHES.md`: Master reference of runtime and diagnostic environment switches.

Build on Windows ARM64 (MSYS2 `clangarm64` toolchain + CMake + Ninja + Qt6/CPM):
```powershell
python tools\build_nx2.py all --jobs 4 --targets yuzu snapryu_nvn_sw1 snapryu_nvn_sw2
```
(`snapryu/src/nvn_host/CMakeLists.txt` automatically picks up `../modules/nvn_sw1/dm` and `../modules/nvn_sw2/dm`.)

## Credits

- **[Eden](https://git.eden-emu.dev/eden-emu/eden)** and **yuzu**: Base Nintendo Switch emulator.
- **[strongtz](https://github.com/strongtz/mesa-turnip-windows)** & **[Mesa](https://mesa3d.org/)**: Turnip Vulkan driver and Windows WDDM backend for Adreno.
- **[lsfg-vk-aarch64](https://github.com/FrankBarretta/lsfg-vk-aarch64)** / **[lsfg-vk](https://github.com/PancakeTAS/lsfg-vk)** & **Lossless Scaling** (THS): LSFG frame generation architecture and user-supplied shaders.
- **[fsr4-hexagon](https://github.com/puzzled-pancake/fsr4-hexagon)** & **AMD FidelityFX-FSR** (MIT): Reference for FSR 4 quantization/graph structure and RCAS. See `tools/fsr4_npu/THIRD_PARTY_NOTICES.txt`.
- **Pretendard**: Overlay font (`LICENSE-Pretendard-Std.txt`).
