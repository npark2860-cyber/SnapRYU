# SnapRYU 2.4

SnapRYU is a fork of the [Eden](https://git.eden-emu.dev/eden-emu/eden) Nintendo Switch emulator, built for **Windows on ARM (ARM64) PCs** with native ARM64 execution (**NCE**), physically separated **Switch 1 (`NVN1`) / Switch 2 (`NVN2`) modular NVN host backends**, an optional bundled **Turnip** Vulkan driver for Adreno X1-85, **LSFG ARM64** frame generation, **zero-setup Windows ML Qualcomm Hexagon NPU** upscaling (**QuickSR Sharp / Quality** with in-frame Switch 2 **NDSR / DLSS** direct HDR hook, plus optional **AMD FSR 4 NPU**), and **Go mode** streaming for Android phones and tablets.

SnapRYU targets Windows on ARM64 PCs. It has been tested only on Snapdragon X / Adreno X1-85 PCs; other GPUs and drivers have not been verified.

> SnapRYU does not include games, keys, firmware, `Lossless.dll`, AMD FSR 4 weights, or Qualcomm QNN/ORT runtime DLLs (Windows 11 built-in Windows ML QNN EP is auto-discovered at runtime).

## What's new in SnapRYU 2.4

- **Ocarina of Time profile for NCE and NVN2.** Right-click the game before launch and choose **Longshot · 3D (NCE + NVN2)**. The default setting is **75%**. Choose **50%** for a lower internal resolution, **100%** for full resolution, **Auto** for dynamic resolution, or **Off** for the standard path. The 50% and 75% settings target 720p output in docked mode.
- **QuickSR Sharp and LSFG 2×.** The supported game profile shares input and output buffers between Vulkan and the Qualcomm NPU. Frame and slot checks guard against stale output. LSFG still requires your own `Lossless.dll`.
- **Rendering and streaming.** The profile submits geometry earlier at closed pass boundaries, reuses completed address tables, groups selected shader reads and improves large ASTC texture uploads. It also adjusts movie playback, the transition into gameplay and shutdown.
- **Scope.** The profile verifies the title and executable build before activation. It was tested on game version 131072 on a Snapdragon X Elite with Adreno X1-85. Camera motion can still stutter while new textures load. See the [2.4 release notes](https://github.com/npark2860-cyber/SnapRYU/releases/tag/v2.4) for measurements and limitations.

## Previous highlights in SnapRYU 2.3

- **Zero-setup Windows ML Qualcomm QNN EP auto-discovery:** Automatically discovers and loads Windows 11's system `Microsoft.WindowsAppRuntime.2` + `WinML.Qualcomm.QNN.EP*` packages via ONNX Runtime C API v22+ plugin EP registration (zero manual 245 MB `npu/runtime/` DLL bundle required). Includes ORT thread-pool spin suppression (`allow_spinning=0`, `force_spinning_stop=1`), `rpc_control_latency=10`, `qnn_context_priority=high`, and a 5-tier progressive HTP fallback — upgrading both **QuickSR NPU** and existing **FSR 4 NPU**.
- **Built-in Vulkan In-Process `QuickSRNet` NPU 2× Upscaler (`QuickSR Sharp` & `QuickSR Quality`):**
  - Bundled BSD-3-Clause Qualcomm AIMET INT8 models (`quicksrnet-small-rgb-x2-int8.onnx` 27 KB, `quicksrnet-medium-rgb-x2-int8.onnx` 58 KB under `npu/models/`).
  - Pure C++20 ONNX Protobuf dynamic resolution specialization (zero Python dependency), persistent SHA-256 QNN context cache (`cache/npu_qnn/`), strict 1-frame Chrome Trace proof verifying **100% `QNNExecutionProvider`** (zero CPU fallback), 3-slot pre-bound ORT `IoBinding` ring directly over Vulkan UMA buffers (zero CPU `memcpy`), 2D coalesced GPU pack compute shader, and branchless packed RGB8 + ratio-adaptive SSAA + AMD RCAS + triangular dither present shader.
  - Measured on Snapdragon X Elite (Hexagon HTP v73): **1.51 ms** (`Sharp`) / **2.17 ms** (`Quality`) at `960×540 → 1920×1080`, **2.61 ms** (`Sharp`) / **3.45 ms** (`Quality`) at `1280×720 → 2560×1440`, and **4.06 ms** (`Sharp`) / **6.08 ms** (`Quality`) at `1600×900 → 3200×1800`.
- **Switch 2 In-Frame NDSR & `OP_DLSS` Direct HDR Hook (`Donkey Kong Bananza`, `Ocarina of Time`, etc.):**
  - Hooks `QuickSR Sharp / Quality (NPU)` directly into `ndsr_blit()` and `replay_dlss()` inside `snapryu_nvn_sw2.dll` (`vk_cmd_split_wait()` same-frame sync, zero HUD-vs-world lag), replacing Adreno GPU `GSR1` before native-resolution HUD/UI compositing and automatically bypassing redundant `BlitScreen` upscaling.
  - Uses analytic reversible linear HDR tone compression (`sqrt(c/(c+1))` ↔ `y²/(1-y²)`) with direct dynamic rendering (`vkCmdBeginRendering`) into `VK_FORMAT_B10G11R11_UFLOAT_PACK32` HDR attachments on Turnip — verified on *Donkey Kong Bananza* (`1280×720` / dynamic `960×540 → 1920×1080`, 0.2% luminance parity with GSR1, 1.51 ms Sharp / 2.17 ms Quality).

## Previous highlights in SnapRYU 2.2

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
| [SnapRYU-2.4-Windows-ARM64.zip](https://github.com/npark2860-cyber/SnapRYU/releases/download/v2.4/SnapRYU-2.4-Windows-ARM64.zip) | SnapRYU 2.4 Windows ARM64 binary package (zero VC++ runtime imports, includes 85 KB BSD-3-Clause QuickSRNet INT8 models) |
| [Source code (ZIP)](https://github.com/npark2860-cyber/SnapRYU/archive/refs/tags/v2.4.zip) | GPL source archive generated by GitHub for v2.4 |
| `SnapRYU-Go-1.0-b110-ARM64.apk` | Android app for Go mode (unchanged; download from the `v1.0-b110` release) |

## Install

1. Extract `SnapRYU-2.4-Windows-ARM64.zip` to any folder. Keep `SnapRYU.exe`, `snapryu_nvn_sw1.dll`, `snapryu_nvn_sw2.dll`, `snapryu_zbic.dll`, `snapryu_go_host.dll`, `lsfg_arm64.dll`, `turnip\`, and `npu\models\` together.
2. Run `SnapRYU.exe`. No Visual C++ Redistributable or manual QNN runtime installation is required on Windows 11 Snapdragon X PCs.
3. Add your own Switch keys and firmware under `%APPDATA%\SnapRYU` (or create a `user` folder next to `SnapRYU.exe` for portable mode).
4. To enable zero-setup Hexagon NPU upscaling, select **QuickSR Sharp (NPU)** or **QuickSR Quality (NPU)** under **Graphics -> Window Adapting Filter**.

## Optional Add-ons (User-Supplied)

### LSFG 2X Frame Generation
The bundled `lsfg_arm64.dll` is the clean public build with no embedded Lossless Scaling shaders:
1. Purchase [Lossless Scaling](https://store.steampowered.com/app/993090/Lossless_Scaling/) on Steam.
2. Copy `Lossless.dll` from its installation folder next to `SnapRYU.exe`.
3. Enable **Enable LSFG 2X (GPU)** in **Graphics -> Advanced** (press `F10` in-game to pause/resume).

### PC AMD FSR 4 (Snapdragon Hexagon NPU)
1. On Windows 11 Snapdragon X PCs, SnapRYU automatically discovers system Windows ML QNN EP (no `npu\runtime\` DLLs required; manual `npu\runtime\` remains supported as fallback).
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
- **[npu-game-upscaler](https://github.com/AKMessi/npu-game-upscaler)** (MIT) & **Qualcomm AIMET Model Zoo QuickSRNet** (BSD-3-Clause): Reference for Windows ML QNN EP zero-setup discovery, HTP tuning/fallback, packed RGB8/RCAS shaders, and INT8 QuickSRNet weights.
- **Pretendard**: Overlay font (`LICENSE-Pretendard-Std.txt`).