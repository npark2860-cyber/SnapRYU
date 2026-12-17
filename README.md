# SnapRYU 2.2

SnapRYU is a fork of the [Eden](https://git.eden-emu.dev/eden-emu/eden) Nintendo Switch emulator, built for **Windows on ARM (ARM64) PCs** with native ARM64 execution (**NCE**), physically separated **Switch 1 (`NVN1`) / Switch 2 (`NVN2`) modular NVN host backends**, an optional bundled **Turnip** Vulkan driver for Adreno X1-85, **LSFG ARM64** frame generation, optional **PC AMD FSR 4 (Snapdragon Hexagon NPU)** upscaling, and **Go mode** streaming for Android phones and tablets.

SnapRYU targets Windows on ARM64 PCs. It has been tested only on Snapdragon X / Adreno X1-85 PCs; other GPUs and drivers have not been verified.

> SnapRYU does not include games, keys, firmware, `Lossless.dll`, AMD FSR 4 weights, or Qualcomm QNN runtime binaries.

## What's new in SnapRYU 2.2

- **The Legend of Zelda: Ocarina of Time (Switch 2 Edition) AV1 video decoding:** Statically links `libdav1d` into `SnapRYU.exe` (zero extra DLL dependencies) and integrates AV1 decoding in `nx2_video_decoder` so opening and in-game AV1 cutscenes play cleanly into live 3D gameplay.
- **Adreno Wave64 / Wave128 subgroup lighting fix:** Initializes `Shader::Profile::max_subgroup_size` from the device's actual maximum subgroup size (`Device::GetMaxSubgroupSize()`, 128 on Adreno X1-85 Turnip) and fixes `BroadcastLane` in the SPIR-V warp backend to use `HostThreadId`, resolving black-crushed indoor global illumination and tone-mapping shaders in *Ocarina of Time* (36 affected shaders).
- **Switch 2 NVN2 occlusion, shading, and performance optimizations:**
  - Adds NVN2 GPU occlusion resolve (`occ2_resolve.comp`) and Switch 2 shader/pipeline fixes for *Ocarina of Time*.
  - Enables `NVNH_OPT_SW2_PERF`, `s64=2` pass-internal barrier deferral, and `s63=3` barrier deduplication + write-only source access masks for *Ocarina of Time*, eliminating ~23% of redundant full barriers (`13k–14k` per 10 s) and reducing Replay CPU time by 17–31% (`NVN2 CPU` per 30 s: 9.0–9.8 s -> 6.8–8.6 s; p95 replay spikes: 59.3 ms -> 40.8 ms).
  - Adds adaptive backoff to `nvn2_pressure()` in the 80–89% memory band to cut 4 Hz `pool_wrlock` / scratch-squeeze churn while keeping `>=90%` and emergency OOM recovery responsive on 16 GB unified-RAM PCs.

## Previous highlights in SnapRYU 2.1

- **Pokémon Legends: Z-A** keeps the instance counts and completion values needed to draw the metal fence at Lumiose Station.
- **Donkey Kong Bananza** on NVN2 and Turnip draws GSR1 directly into the HDR target to avoid repeated source frames with LSFG enabled.
- **LSFG** handles presentation waits and fences more reliably; **FSR 4 NPU** updates motion vector processing, shader build dependencies, and shared image synchronization/cleanup.

The public LSFG adapter and Turnip driver are unchanged from 2.0. LSFG still requires your own `Lossless.dll`. See [Optional Add-ons](#optional-add-ons-user-supplied) for setup.

## Features introduced in SnapRYU 2.0

- **Switch 1 + Switch 2 Dual Modular NVN Host Architecture:**
  - Physically separated host backend DLLs: `snapryu_nvn_sw1.dll` (Switch 1 NVN1) and `snapryu_nvn_sw2.dll` (Switch 2 NVN2), plus `snapryu_zbic.dll`.
  - Windows ARM64 NCE H-gate / S-gate host bridge (`SNAPRYU_NVN_GATE_SLOW=1`), `nx2:vi2` display output, `F1`/`F4` NVN memory coordinator, `s46` async replay thread, `S52::KSleep` guest-core yielding across blocking NVN waits, and Switch 2 NUP/NSO + NVN2 shader recompiler bridge support.
- **LSFG ARM64 Queue-1 Async Frame Generation & In-Frame Vulkan Overlay:**
  - Runs LSFG generation on a dedicated second Vulkan graphics queue (`queue 1`, `DM_LSFG_QUEUE2=1`) when exposed by the driver, with live `F10` pause/resume (`Shift+F10` toggles docked mode) and an in-frame Vulkan performance overlay (`DM_VK_OVERLAY=1`).
- **Optional PC AMD FSR 4 (Snapdragon Hexagon NPU) Integration:**
  - In-process Vulkan 1.3 FP32 + Hexagon HTP NPU upscaler (720p / 1080p / 1440p tiers) selectable under **Graphics -> Window Adapting Filter -> AMD FSR 4 (Snapdragon Hexagon NPU)**, plus Switch 2 `OP_DLSS` hook.
  - Per AMD and Qualcomm licenses, FSR 4 weights and QNN/ORT runtime DLLs are not redistributed; see `tools/fsr4_npu/README.md` (and `FSR4-NPU-GUIDE-KO.md` in the binary release).
- **UI, Compatibility, and Turnip Updates:**
  - Updated bundled Turnip driver (`turnip\vulkan_freedreno.dll`, SHA-256 `4e30ae22db3f0ed46f0ac5aca8a5cb4d3c1bb2c93f968a1eeec65d2c6dabe3c6`, static CRT, zero VC++ runtime dependencies) based on `npark2860-cyber/mesa_turnip` (`2f2d81c8`).

## Download

From the GitHub Releases page:

| File | Description |
|---|---|
| [SnapRYU-2.2-Windows-ARM64.zip](https://github.com/npark2860-cyber/SnapRYU/releases/download/v2.2/SnapRYU-2.2-Windows-ARM64.zip) | SnapRYU 2.2 Windows ARM64 binary package (zero VC++ runtime imports) |
| [SnapRYU-2.2-source.zip](https://github.com/npark2860-cyber/SnapRYU/releases/download/v2.2/SnapRYU-2.2-source.zip) | GPL source archive (`snapryu/`, `modules/`, `go-host/`, `native-lsfg/`, `turnip-patches/`, `tools/`, `docs/`) |
| `SnapRYU-Go-1.0-b110-ARM64.apk` | Android app for Go mode (unchanged; download from the `v1.0-b110` release) |

## Install

1. Extract `SnapRYU-2.2-Windows-ARM64.zip` to any folder. Keep `SnapRYU.exe`, `snapryu_nvn_sw1.dll`, `snapryu_nvn_sw2.dll`, `snapryu_zbic.dll`, `snapryu_go_host.dll`, `lsfg_arm64.dll`, and the `turnip\` folder together.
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
- **[dav1d](https://code.videolan.org/videolan/dav1d)** (BSD-2-Clause): AV1 software video decoder statically linked for Switch 2 AV1 playback.
- **[lsfg-vk-aarch64](https://github.com/FrankBarretta/lsfg-vk-aarch64)** / **[lsfg-vk](https://github.com/PancakeTAS/lsfg-vk)** & **Lossless Scaling** (THS): LSFG frame generation architecture and user-supplied shaders.
- **[fsr4-hexagon](https://github.com/puzzled-pancake/fsr4-hexagon)** & **AMD FidelityFX-FSR** (MIT): Reference for FSR 4 quantization/graph structure and RCAS. See `tools/fsr4_npu/THIRD_PARTY_NOTICES.txt`.
- **Pretendard**: Overlay font (`LICENSE-Pretendard-Std.txt`).