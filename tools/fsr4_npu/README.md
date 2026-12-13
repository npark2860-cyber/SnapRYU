# SnapRYU — PC용 AMD FSR 4 (Snapdragon Hexagon V73 NPU) 설정 가이드

SnapRYU는 모바일/핸드헬드 타협점(Android 데몬, TCP 프록시, EGL pbuffer, 저전력 전압 제한, `mediump` 정밀도 축소 등)을 모두 제거하고 **Windows 11 ARM64 PC(Snapdragon X Elite / X Plus)** 환경에 최적화된 인프로세스 Vulkan 1.3 FP32 + Hexagon V73 NPU FSR 4 업스케일러를 내장하고 있습니다.

## 1. 지원 해상도 티어 (PC 멀티 티어)
- **720p 티어**: `640x360 -> 1280x720`
- **1080p FHD 티어**: `960x540 -> 1920x1080`
- **1440p QHD 티어**: `1280x720 -> 2560x1440`

출력된 `RGBA16F` 프레임은 SnapRYU의 `WindowAdaptPass`를 통해 16:9, 16:10, 21:9 울트라와이드, 4K 모니터 등 모든 PC 창 해상도로 매끄럽게 출력됩니다.

## 2. 디렉터리 구성 (`SnapRYU.exe` 기준)

1. **NPU 런타임 폴더 (`<SnapRYU 폴더>\npu\runtime\`)**
   - Microsoft `onnxruntime-win-arm64-qnn` 패키지(>= 1.24) 및 Qualcomm QNN HTP 런타임 DLL 배치:
     - `onnxruntime.dll`
     - `onnxruntime_providers_qnn.dll`
     - `onnxruntime_providers_shared.dll`
     - `QnnHtp.dll`, `QnnSystem.dll`, `QnnHtpV73Stub.dll`, `libQnnHtpV73Skel.so`
   - `libcdsprpc.dll`은 Windows 11 ARM64 `System32\DriverStore\FileRepository`에서 **자동 탐지**됩니다 (`rpc-path.txt` 수동 작성 불필요).

2. **FSR4 모델 아티팩트 생성 (`<SnapRYU 폴더>\npu\fsr4\`)**
   AMD 라이선스 정책에 따라 FSR4 가중치는 저장소에 포함되지 않으며, 로컬 FidelityFX SDK 2.0.0에서 1회 추출합니다:
   ```powershell
   pip install numpy onnx
   .\tools\fsr4_npu\build_fsr4_pc.ps1 -FidelityFxSdk "C:\path\to\FidelityFX-SDK-2.0.0"
   ```
   생성 파일:
   - `pass0_wb.raw`, `quant_meta.json`
   - `fsr4_720p_qdq.onnx`, `fsr4_1080p_qdq.onnx`, `fsr4_1440p_qdq.onnx`
   - 첫 게임 실행 시 PC의 Hexagon V73 NPU에 맞춰 `O=3`, `vtcm_mb=8`, `burst` 프로파일로 자동 컴파일되며 `*.ctx.onnx` 바이너리 캐시가 NVMe SSD에 저장됩니다.

## 3. 활성화 방법
- **전체 게임 (Switch 1 / Switch 2 공통)**: `설정 -> 그래픽 -> Window Adapting Filter`에서 **`AMD FSR 4 (Snapdragon Hexagon NPU)`** 선택 (하단 상태바 필터 클릭으로도 전환 가능).
- **Switch 2 네이티브 `OP_DLSS` 연동**: 위 필터를 선택하거나 `DM_VK_DLSS_FSR4=1` 설정 시 Switch 2 게임의 실제 엔진 모션 벡터(`mv_view`), 카메라 지터(`jitter`), 노출(`pre_exposure`)을 직접 입력받아 Hexagon NPU FSR4로 업스케일링합니다.
