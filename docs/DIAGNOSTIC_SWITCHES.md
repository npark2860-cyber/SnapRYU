# SnapRYU_2 진단 및 튜닝 스위치 마스터 레퍼런스

> **클린업 기준 원칙**: 일반 게임플레이 핫패스에서는 반복적인 `QPC`/`getenv`/디스크 덤프/무한 폴링 스레드가 **0 오버헤드(완전 비활성)** 상태로 유지되며, 아래 스위치를 켰을 때만 필요한 계측과 비섹션 로직이 동작합니다.

---

## 0. 바로 쓰는 상황별 프리셋 레시피 (PowerShell 복사·붙여넣기)

### ① 메모리 누수 · OOM · 스파스/풀 압박 정밀 추적
```powershell
$env:SNAPRYU_MEM_DIAG="1"; .\build\release\bin\SnapRYU.exe
```
- **자동 활성화 항목**: `NVN-F1`/`NVN-F4` 5초 주기 힙/어드미션 리포트, 1200프레임 주기 VMA 예산 로그, 세션당 1회 `vma_stats.json` 덤프, `DM_VK_FOUNDATION_F0`, `DM_VK_POOL_DIAG`, `DM_VK_RC_DIAG`, `DM_VK_MEM_TRACE`, `SNAPRYU_NVN_CONTENT`, 인다이렉트 드로 풀 청크 10초 리포트.

### ② 프레임 드랍 · 스터터링 · 파이프라인 컴파일 병목 추적
```powershell
$env:DM_VK_PERF_LOG="1"; $env:DM_VK_SLOWSUB="20"; .\build\release\bin\SnapRYU.exe
```
- **자동 활성화 항목**: NVN 리플레이 오퍼레이션별 `tick()` 프로파일(600프레임 주기), Eden 브리지 드로 구간 타이밍($2^{17}$ 드로 주기), 배리어 중복 통계(10초 주기), S61 드로 컷 요약(2초 주기), S67 그래픽스 파이프라인 빌드 병목(`>= 50ms`), `FRAME_STALL` 프레젠트 간격 감시, `>= 20ms` 장시간 `vkQueueSubmit` 상세 덤프.

### ③ 재시작 없는 실시간 스위치 제어 (`DM_CTL`)
게임 실행 전 `DM_CTL` 파일 경로를 지정하면 매 프레젠트마다 파일 변경을 감지해(`dm_env_gen` 세대 카운터 갱신) **게임을 끄지 않고** 스위치를 즉시 바꿀 수 있습니다.
```powershell
$env:DM_CTL="C:\temp\dm_ctl.txt"; $env:DM_ROOT="C:\temp\dm_out"; .\build\release\bin\SnapRYU.exe
```
`C:\temp\dm_ctl.txt` 작성 예시:
```text
# 다음 5프레임 연속 화면 캡처 (.ppm)
env DM_VK_SHOTS=5
# 특정 프래그먼트 셰이더 드로 건너뛰기 (A/B 비섹션)
env DM_VK_SKIP_FS=9e71b54b624b118a
# 렌더패스 배리어 유지 실험 실시간 토글
env DM_VK_S64=1
```

### ④ 렌더링 아티팩트 · 검은 화면 A/B 비섹션 (NVN Host)
```powershell
$env:DM_ROOT="C:\temp\dm_out"; $env:DM_VK_PASSDUMP="1"; $env:DM_VK_PASSDUMP_ALL="1"; .\build\release\bin\SnapRYU.exe
```

### ⑤ NCE 폴트 · 데드락 · 크래시 생존 진단
```powershell
$env:DM_CRASH_CATCH="1"; $env:EDEN_NCE_STATS="1"; $env:SNAPRYU_SV1="1"; .\build\release\bin\SnapRYU.exe
```

### ⑥ Turnip (`vulkan_freedreno.dll`) 드라이버 · WDDM 디버깅
```powershell
$env:TU_DEBUG="startup,nobin"; $env:TU_WDDM_SPARSE_LOG="1"; .\build\release\bin\SnapRYU.exe
```

---

## 1. 통합 마스터 · 런타임 제어 · 크래시 보호 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `SNAPRYU_MEM_DIAG` | `0` | 시작 시 | **메모리 진단 마스터 스위치**. F0/F1/F4 리포트, 1200프레임 VMA 예산 로그, `vma_stats.json` 덤프, `DM_VK_MEM_TRACE`, `DM_VK_POOL_DIAG`, `DM_VK_RC_DIAG`, `SNAPRYU_NVN_CONTENT` 일괄 활성화 | `dm.h`, `renderer_vulkan.cpp`, `nvn_memory_coordinator.cpp`, `vulkan_memory_allocator.cpp` |
| `DM_VK_PERF_LOG` | `0` | 시작 시 | **성능 계측 마스터 스위치**. 리플레이 op별 QPC 타이밍, 600프레임 요약, 배리어 중복 카운터, S61 2초 로그, Eden 브리지 타이밍, `FRAME_STALL`, `DM_VK_S67_MS=50` 일괄 활성화 | `dm.h`, `gfx_vk_exec.c`, `gfx_vk_core.c`, `gfx_vk_present.c`, `renderer_vulkan.cpp`, `s67_timing.h` |
| `DM_VK_BAK_DIAG` | `0` | 시작 시 (`DM_CTL` 일부 실시간) | **프레임 페이싱·LSFG·화면 갱신 진단 스위치**. `bak123`/`bak125`~`bak131`, `pm122`, `s52sync`, `LSFG_ASYNC` 10초 주기 요약과 16×9 픽셀 리드백(`Space`/`F7` 마크) 일괄 활성화 | `nvn_display.cpp`, `vk_present_manager.cpp`, `vk_lsfg_arm64.cpp`, `hle_nvn.c`, `gfx_vk_core.c` |
| `DM_CTL` | 미설정 | 실시간 | 매 프레젠트마다 감시할 라이브 제어 파일 경로 (`env KEY=VAL` 줄로 `dm_env_gen` 증가 및 실시간 반영) | `gfx_vk_exec.c`, `nvnh_posix.c` |
| `DM_CTL_FROM_END` | `0` | 시작 시 | `1`이면 시작 시 기존 `DM_CTL` 파일 내용을 건너뛰고 이후 추가된 줄만 실행 | `gfx_vk_exec.c` |
| `DM_ROOT` | `.` | 시작 시 | 파이프라인 캐시(`vk_pipeline_cache.bin`), 패스/텍스처/셰이더 덤프, 스크린샷 저장 루트 디렉터리 | `gfx_vk_core.c`, `gfx_vk_exec.c`, `gfx_vk_shader.c`, `gfx_vk_present.c` |
| `SNAPRYU_SV1` | `0` | 시작 시 | 1초 주기 시스템 생존/상태 요약 원라이너(`SV1`) 출력 | `sv1.cpp` |
| `SNAPRYU_HANGSTK` | `1` | 시작 시 | 1.5초 이상 정체된 스레드의 호스트·게스트 콜스택(`HANG_STACK`) 자동 덤프 워치독 (`0`으로 비활성) | `sv1.cpp` |
| `SNAPRYU_CHANNEL` | `auto` | 시작 시 | 호스트 NVN 채널 강제 지정 (`auto`, `1`/`switch1`, `2`/`switch2`) | `nvnh_policy.c` |
| `SNAPRYU_GAME_MODE` | `perf` | 시작 시 | 타이틀 실행 프로파일 선택 (`perf`/`1`: 성능 최적화 기본값, `compat`/`0`: 보수적 호환성 우선) | `nvnh_policy.c` |
| `SNAPRYU_SW2_HOST_EXT` | `1` | 시작 시 | Switch 2 (Channel 2) NVN2 호스트 확장 경로 활성화 | `nvnh_policy.c` |
| `SNAPRYU_SW2_PERF` | `1` | 시작 시 | Switch 2 전용 파이프라인·페이로드·배리어 고속 경로 일괄 활성화 | `nvnh_policy.c`, `gfx_vk_exec.c`, `gfx_vk_eden.inc` |
| `SNAPRYU_MAX_PRESENT_INTERVAL` | 타이틀별/`0` | 시작 시 | 타이틀의 최대 `PresentInterval`(스왑 인터벌) 상한 강제 지정 | `nvnh_policy.c`, `hle_nvn.c` |
| `SNAPRYU_OOT_OCC_UNKNOWN_VISIBLE` | 타이틀별 자동 | 시작 시 | OoT Switch 2 미확정 오클루전 조건을 가시 상태로 판정해 오브젝트 팝인 방지 | `nvnh_policy.c`, `gfx_vk_exec.c` |
| `SNAPRYU_OOT_LIGHTING_SAMPLERS` | 타이틀별 자동 | 시작 시 | OoT Switch 2 나무 그림자·국소 그림자·볼륨 안개 패스에 선형/비교 샘플러 승격 적용 | `nvnh_policy.c`, `gfx_vk_tex.c`, `gfx_vk_eden.inc` |
| `SNAPRYU_OOT_EAGER_POOLS` / `SNAPRYU_OOT_JOIN_REPLAY_PRESENT` | 타이틀별 자동 | 시작 시 | OoT Switch 2 메모리 풀 선행 생성 및 리플레이↔프레젠트 스레드 조인 제어 | `nvnh_policy.c`, `hle_nvn.c` |
| `DM_CRASH_CATCH` | `0` | 시작 시 | NVN 호스트 진입부 SEH 크래시 포착 및 콜스택/레지스터 기록 | `nvnh_rt.c` |
| `DM_CRASH_RETRY` | `0` | 시작 시 | `DM_CRASH_CATCH=1`일 때 일시적 폴트에서 복구 재시도 허용 여부 | `nvnh_rt.c` |
| `SNAPRYU_CXX_THROW_TRACE` | `0` | 시작 시 | NVN 브리지 경계에서 발생한 C++ 예외 타입/호출자 추적 로그 | `nvn_layer.cpp` |
| `SNAPRYU_NVN_VK_SELFTEST` | `0` | 시작 시 | 부팅 시 NVN↔Vulkan 브리지 디바이스 셀프테스트 수행 | `nvn_bridge_device.cpp` |
| `SNAPRYU_NVN_WATCH_SELFTEST` | `0` | 시작 시 | 게스트 메모리 write-watch 페이지 보호 셀프테스트 수행 | `nvnh_rt.c` |

---

## 2. NVN / NVN2 호스트 메모리 · 풀 · 텍스처 · 스파스 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `DM_VK_FOUNDATION_F0` | `SNAPRYU_MEM_DIAG` | 시작 시 | F0 디바이스 메모리 예산/할당 초기 스냅샷 로깅 | `gfx_vk_core.c` |
| `DM_VK_FOUNDATION_F1` | `1` | 시작 시 | `NvnMemoryCoordinator` VMA/Native 통합 원장(Ledger) 및 250ms 예산 샘플러 활성화 (`0`으로 비활성) | `nvn_memory_coordinator.cpp`, `nvnh_memory_guard.cpp` |
| `DM_VK_FOUNDATION_F4` | `1` | 시작 시 | F4 협력적 메모리 어드미션 및 압박 회수(`NVNH_POLICY_*`) 활성화 | `nvn_memory_coordinator.cpp`, `gfx_vk_tex.c` |
| `DM_VK_FOUNDATION_F4C` | 미설정 | 시작 시 | F4 텍스처 회수 세부 단계 오버라이드 | `gfx_vk_tex.c` |
| `DM_VK_MEM_TRACE` | `SNAPRYU_MEM_DIAG` | 시작 시 | NVN 호스트 `vkAllocateMemory`/`vkFreeMemory` 클래스별 추적 | `nvn_memory_trace.inc` |
| `SNAPRYU_NVN_CONTENT` | `SNAPRYU_MEM_DIAG` | 시작 시 | 게스트 메모리 풀 콘텐츠 해시/변경 에폭 진단 | `nvn_memory_content.c` |
| `DM_MEM_CAP_GB` | 플랫폼 기본 | 시작 시 | NVN 호스트 총 메모리 상한(GiB) 오버라이드 | `hle_nvn.c` |
| `DM_VK_POOL_BUDGET_MB` | `2048` | 시작 시 | NVN 메모리 풀 호스트 버퍼 총 예산(MiB) | `gfx_vk_core.c` |
| `DM_VK_S2_CHUNK_MB` | `64` | 시작 시 | Switch 2 대형 메모리 풀 청크 분할 크기(MiB) | `gfx_vk_core.c` |
| `DM_VK_NO_ZEROCOPY` | `0` | 시작 시 | `1`이면 `VK_EXT_external_memory_host` 제로카피 임포트 비활성화 (섀도 버퍼 강제) | `gfx_vk_core.c` |
| `DM_VK_ZEROCOPY_MAX_MB` | `0` (무제한) | 시작 시 | 지정 MiB 초과 풀에 대해 제로카피 임포트 생략 | `gfx_vk_core.c` |
| `DM_VK_POOL_UNPROTECT` | `1` | 시작 시 | Turnip WDDM 호스트 포인터 임포트 전 읽기 전용 페이지 보호 해제(`r139`) | `gfx_vk_core.c` |
| `DM_VK_POOL_LAZY` | `1` | 시작 시 | 메모리 풀의 Vulkan 버퍼 지연 생성 | `gfx_vk_core.c` |
| `DM_VK_POOL_DEMAND` | 자동 | 시작 시 | 실제 참조되는 구간만 온디맨드 풀 매핑 | `gfx_vk_core.c` |
| `DM_VK_POOL_SYNC_MODE` | 기본 비트마스크 | 시작 시 | 풀 CPU↔GPU 동기화 및 카피백 모드 제어 | `gfx_vk_core.c` |
| `DM_VK_COPYBACK_FULL` | `0` | 시작 시 | `1`이면 변경 범위 대신 전체 풀 카피백 강제 (동기화 버그 비섹션용) | `gfx_vk_core.c` |
| `DM_VK_SHADOW_UNCACHED` | `0` | 시작 시 | `1`이면 호스트 섀도 버퍼에 `HOST_CACHED` 제외 | `gfx_vk_core.c` |
| `DM_VK_SCRATCH_MB` | 기본 블록 | 시작 시 | 프레임 스크래치 버퍼 블록 크기(MiB) | `gfx_vk_core.c` |
| `DM_VK_S23_ALIAS` | `1` | 시작 시 | S23 메모리 풀 에일리어싱 활성화 | `gfx_vk_core.c` |
| `DM_VK_S25_BRIDGE` | `1` | 시작 시 | S25 브리지 제로카피 경로 활성화 | `gfx_vk_core.c` |
| `DM_VK_S28_UNTRACKED_MB` | `4` | 시작 시 | S28 비추적 소형 풀 허용 한도(MiB) | `gfx_vk_core.c` |
| `DM_VK_S29_SPARSE` | 자동 | 시작 시 | S29 스파스 버퍼 풀 활성화 | `gfx_vk_core.c` |
| `DM_VK_S48_SPARSE` / `DM_VK_S48_MB` | `1` / `32` | 시작 시 | S48 2의 거듭제곱 블록 기반 스파스 풀 바인딩 및 블록 크기(MiB) | `gfx_vk_core.c` |
| `DM_VK_S2_PRESSURE` / `_HI` / `_LO` | `1` / 기본% | 시작 시 | Switch 2 메모리 압박 감시 및 상·하한 워터마크(%) | `gfx_vk_core.c` |
| `DM_VK_S2_SPARSE` / `_MB` / `_UP_MB` | `1` / 자동 / `128` | 시작 시 | Switch 2 스파스 텍스처 레지던시, 총 예산(MiB), 프레임당 업로드 한도(MiB) | `gfx_vk_tex.c` |
| `DM_VK_S2_PHYS_SHARE` | Ounce 시 `1` | 시작 시 | 동일 물리 오프셋을 가리키는 스파스 텍스처 간 물리 타일 공유 | `gfx_vk_tex.c` |
| `DM_VK_S2_TAIL_SHARE` | `1` | 시작 시 | 스파스 mip tail 물리 메모리 공유 | `gfx_vk_tex.c` |
| `DM_VK_S2_TILES` / `_LAYER_TILES` | `1` / `1` | 시작 시 | 타일 단위 및 배열 레이어 단위 스파스 바인딩 | `gfx_vk_tex.c` |
| `DM_VK_S2_TILES_COMPRESSIBLE` | `1` | 시작 시 | `0`이면 압축 가능 포맷의 타일 스파스 제외 | `gfx_vk_tex.c` |
| `DM_VK_ZSHARE` / `DM_VK_ZSHARE_MAX_MB` | 자동 | 시작 시 | PR138 제로 초기화 미기록 타일 공유 및 최대 크기(MiB) | `gfx_vk_tex.c` |
| `DM_VK_UBWC` | `3` | 시작 시 | Turnip UBWC 사용 모드 비트마스크 (`0`으로 비활성) | `gfx_vk_tex.c` |
| `DM_VK_PKG_PROTECT` / `DM_VK_PKG_VERIFY` | `0` / 기본 | 시작 시 | 패키지 텍스처 페이지 write-watch 보호 및 해시 검증 수준 | `gfx_vk_tex.c` |
| `DM_VK_S24_RANGE_INV` / `_HM_READABLE` / `_TRACE` | Ounce 시 `1` / `1` / `0` | 시작 시 | S24 범위 기반 텍스처 무효화, 호스트 메모리 읽기 최적화, 무효화 추적 | `gfx_vk_tex.c` |
| `DM_VK_S56_IMG` / `_MAX` / `_STEADY` / `_IDLE` | 타이틀별 | 시작 시 | S56/S70 렌더타깃→호스트 이미지 카피백 스로틀링 및 유휴 프레임 기준 | `gfx_vk_core.c` |
| `DM_VK_SRGB_TWIN` | `1` | 시작 시 | UNORM/sRGB 뷰 혼용 시 트윈 이미지 생성 | `gfx_vk_tex.c` |
| `DM_VK_TBUF2D` / `_COPY` / `_FRESH` | `1` / `1` / `0` | 시작 시 (`_FRESH`는 실시간) | 텍스처 버퍼 2D 폴백, 복사 경로, 매 사용 시 강제 갱신(`_FRESH=1`) | `gfx_vk_tex.c` |
| `DM_VK_UBO_SNAP` | `1` | 시작 시 | 커맨드 제출 시점 UBO 변경 바이트 스냅샷(`OP_BEGIN` 마커) 보존으로 CPU 선행 덮어쓰기 플리커 차단 | `hle_nvn.c`, `gfx_vk_exec.c`, `gfx_vk_eden.inc` |
| `SNAPRYU_SSBO_WRITES` / `DM_VK_SSBO_WRITES` | `reach` | 시작 시 | 셰이더 SSBO 쓰기 더티 추적 범위 (`reach`: 워크그룹 도달 범위 계산, `bound`: 바운드 크기, `full`: 청크 전체) | `gfx_vk_core.c`, `gfx_vk_eden.inc` |
| `DM_VK_TEX_VERSIONS` | `1` | 시작 시 | 동일 게스트 메모리에 재할당된 GPU 기록 텍스처를 최대 4버전까지 유지 후 안전 회수(`ovw_sweep`) | `gfx_vk_tex.c` |
| `DM_VK_STORAGE_RO` | `1` | 시작 시 | Switch 2 읽기 전용 스토리지 이미지 바인딩을 포맷 호환 샘플드 뷰로 처리 | `gfx_vk_eden.inc`, `gfx_vk_exec.c` |
| `DM_VK_EXPOSURE_METER` / `_HOLD` / `_TRACE` / `_WAIT_US` | `auto` | 시작 시 | 자동 노출(Exposure) 미터 컴퓨트 블록 감지, 이전 유효값 유지(`HOLD`), CPU 읽기 대기 예산(us), 트레이스 | `nvn_exposure_meter.h`, `gfx_vk_core.c`, `gfx_vk_exec.c` |
| `DM_VK_EXPOSURE_AGE` / `DM_VK_EXPOSURE_LAND` | `2` / `1` | 시작 시 | 노출 미터 CPU 읽기 시 최소 `N`프레임 경과 결과 반환(`expage`) 또는 직전 기록 제출 완료 대기(`landwait`) | `gfx_vk_core.c`, `hle_nvn.c` |
| `DM_VK_EXPAGE_WRITER` / `DM_VK_METER_ZERO` | `one` / `0` | 시작 시 | 실제 SSBO를 기록하는 디스패치만 미터 작성자로 인정(`meterfix`, `any`=모두 허용) 및 디스패치 전 CPU 기록 반영(`0`) vs 0 초기화(`1`) | `gfx_vk_core.c`, `gfx_vk_exec.c` |
| `DM_VK_POOL_DIAG` / `DM_VK_POOL_ID_DIAG` | `SNAPRYU_MEM_DIAG` | 시작 시 | 풀 매핑/ID 충돌 진단 로그 | `gfx_vk_core.c` |

---

## 3. NVN / NVN2 리플레이 · 셰이더 · 렌더패스 · A/B 비섹션 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `DM_VK_EDEN` | `1` | 시작 시 | Eden 셰이더 리컴파일러 브리지(`nvn_shader_bridge`) 사용 (`0`이면 레거시 경로) | `gfx_vk_shader.c` |
| `DM_VK_EDEN_ASYNC` | 설정 연동 | 시작 시 | Eden 그래픽스 파이프라인 비동기 백그라운드 컴파일 | `gfx_vk_eden.inc` |
| `DM_VK_EDEN_KEYNORM` | `1` | 시작 시 | Eden 파이프라인 캐시 키 정규화 활성화 | `gfx_vk_eden.inc` |
| `DM_VK_QUICK_PIPE` / `DM_VK_PIPE_SKIP` | `1` / `1` | 시작 시 | 백그라운드 컴파일 중인 Eden 파이프라인 논블로킹 폴링 및 첫 렌더 이후 미완성 드로만 스킵하여 컴파일 스터터 제거 | `gfx_vk_eden.inc`, `nvn_shader_bridge.cpp` |
| `DM_VK_VB_SIZE` | `1` | 시작 시 | 동적 정점 입력(`VK_EXT_vertex_input_dynamic_state`) 바인딩 시 정점 버퍼 바운드 사이즈 함께 전달 | `gfx_vk_eden.inc`, `nvn_shader_bridge.cpp` |
| `DM_VK_IDX_SPAN` | `1` | 시작 시 | 풀 청크 경계를 넘는 인덱스 버퍼를 프레임 스크래치 버퍼로 이어붙여 드로 누락 방지 | `gfx_vk_exec.c` |
| `SNAPRYU_COPY_MIRROR` / `DM_VK_COPY_MIRROR` | `1` | 시작 시 | `NVN_COPY_FLAGS_MIRROR_X/Y` 반전 텍스처 복사를 `vkCmdBlitImage` 소스 오프셋 스왑으로 정확히 처리 | `gfx_vk_exec.c` |
| `DM_VK_CBAR` / `DM_VK_CBAR2` / `DM_VK_CBGUARD` | `1` / `1` / `1` | 시작 시 | 연속 디스패치 간 게스트 배리어 생략(`cbar1`), 연속 메모리 배리어 병합(`cbar2`), 비기록 커맨드버퍼 배리어 감시(`cbguard`) | `gfx_vk_exec.c`, `gfx_vk_core.c` |
| `DM_VK_DISPATCH_COND` | `1` | 시작 시 | 거짓 `RenderCondition` 구간에서 드로와 동일하게 컴퓨트 디스패치 스킵 | `gfx_vk_exec.c` |
| `DM_VK_OCC_KEY` / `DM_VK_OCC_ADDR` / `DM_VK_OCC_LAND` / `DM_VK_OCC_FIXED` | 자동 / `1` / `0` / `-1` | 시작 시 | 드로 시퀀스/리포트 주소 키 기반 오클루전 샘플 캐시, 호스트 메모리 기록 여부, 고정 샘플 값 오버라이드 | `gfx_vk_core.c`, `gfx_vk_exec.c` |
| `SNAPRYU_DRAW_TIMERS` / `DM_VK_DRAW_TIMERS` | `DM_VK_PERF_LOG` | 시작 시 | 드로당 ARM64 카운터(`cntvct_el0`) 세분화 타이밍 계측 | `gfx_vk_exec.c`, `gfx_vk_eden.inc` |
| `DM_VK_REPLAYDIAG` | `0` | 시작 시 | 리플레이·완료 스레드 64슬롯 구간 타이밍(`replaydiag`) 및 신규 텍스처 생성 사유(`rdi`) 600프레임 주기 리포트 | `gfx_vk_exec.c`, `gfx_vk_core.c`, `gfx_vk_tex.c` |
| `DM_VK_CHECKPOINTS` | `1` | 시작 시 | 디바이스 진단 체크포인트 확장 지원 시 패스·디스패치 마커 기록 및 `DEVICE_LOST` 덤프 | `gfx_vk_exec.c` |
| `DM_VK_TRACE_DISPATCH` / `DM_VK_TRACE_CSIMG` / `DM_VK_TS_FIX` | 미설정 / `0` / `0` | `DM_CTL` 실시간 | 지정 컴퓨트 셰이더(`<hex>[#n]`) 디스패치/스토리지 이미지 슬롯 트레이스 및 디스패치 종료 타임스탬프 전 배리어 삽입 | `gfx_vk_exec.c` |
| `DM_VK_OOT_BILERP` | `1` | 시작 시 | OoT Switch 2 E5B9G9R9 스토리지 폴백 활성 시 업스케일 스탠드인 감시 | `gfx_vk_exec.c` |
| `DM_NVN_NOREPLAY` | `0` | 시작 시 | GPU 리플레이를 건너뛰고 커맨드 제출 펜스만 즉시 완료 처리 (CPU vs GPU 병목 분리용) | `hle_nvn.c` |
| `DM_VK_S35` | `1` | 시작 시 | S35 디스크립터 템플릿 고속 업데이트 경로 | `gfx_vk_eden.inc` |
| `DM_NVN2_IR_DUMP` | `0` | 시작 시 | NVN2(Ampere) 셰이더 IR 덤프 및 `nvn2_cs_control.txt` 로컬 메모리 제어 워드 기록 | `gfx_vk_eden.inc`, `nvn_shader_bridge.cpp` |
| `DM_NVN2_FIRST_STORE` / `DM_NVN2_GMEM` | 자동 | 시작 시 | NVN2 컴퓨트 첫 invocation 스토어 보정 / GMEM 힌트 제어 | `vk_pipeline_cache.cpp` |
| `SNAPRYU_NVN2_HOST` | `1` | 시작 시 | Switch 2 NVN2 호스트 파이프라인 경로 활성화 | `vk_pipeline_cache.cpp` |
| `DM_VK_S67_MS` / `DM_VK_S67_KEYS` | 비활성(`PERF_LOG` 시 `50.0`) / `0` | 시작 시 | 그래픽스 파이프라인 빌드 단계별 소요시간(`a/b/c/layout/queue/driver/total`) 임계치(ms, `0`=전체) 및 키 로그 | `s67_timing.h` |
| `DM_VK_S67_GPU_MS` | `60` | 시작 시 | GPU 제출 타임아웃/장시간 패스 경고 기준(ms) | `gfx_vk_core.c` |
| `DM_VK_SLOWSUB` | `0` (비활성) | 시작 시 | 지정 ms 이상 걸린 `vkQueueSubmit` 및 스왑체인 대기를 상세 로깅 (예: `20`) | `gfx_vk_core.c`, `vk_swapchain.cpp` |
| `DM_VK_SUBMIT_SPLIT` | `1` | `DM_CTL` 실시간 | 커맨드 버퍼 분할 제출 활성화 (`0`이면 단일 제출) | `gfx_vk_core.c` |
| `DM_VK_CB_DRAWS` | 타이틀별/`128` | `DM_CTL` 실시간 | 커맨드 버퍼 분할 기준 드로 수 | `gfx_vk_exec.c` |
| `DM_VK_S45` / `DM_VK_S45_VERIFY` | `15` / `0` | `DM_CTL` 실시간 | S45 상태 변경 스킵 최적화 비트마스크 및 검증 모드 | `gfx_vk_exec.c` |
| `DM_VK_S61_MAXCUT` | `15` | `DM_CTL` 실시간 | S61 서브미션 컷 최대 횟수 (`0..30`) | `gfx_vk_exec.c` |
| `DM_VK_S63` | `0` | `DM_CTL` 실시간 | S63 Vulkan 디스패치 래퍼 계측 모드 (`0..3`) | `gfx_vk_core.c`, `gfx_vk_exec.c` |
| `DM_VK_S64` | `0` | `DM_CTL` 실시간 | 다음 드로가 첨부물을 읽지 않을 때 NVN 배리어 너머로 렌더패스 유지 | `gfx_vk_exec.c` |
| `DM_VK_S65` | `0` | `DM_CTL` 실시간 | `rasterizerDiscardEnable` 패스의 렌더 영역을 `32x32`로 축소 | `gfx_vk_exec.c` |
| `DM_VK_BAR` | `3` | 시작 시 | 배리어 정밀도 (`bit0`: 디바이스 접근 마스크 세분화, `bit1`: 연속 디스패치 컴퓨트 전용 배리어, `0`: 전체 배리어) | `gfx_vk_core.c` |
| `DM_VK_RP` | 자동 | 시작 시 | Imageless Framebuffer 기반 `VkRenderPass` vs Dynamic Rendering 선택 | `gfx_vk_exec.c` |
| `DM_VK_NOPCACHE` / `DM_VK_NOPREWARM` | `0` / `0` | 시작 시 | 디스크 파이프라인 캐시 무시(`NOPCACHE=1`) / 프리웜 비활성화(`NOPREWARM=1`) | `gfx_vk_core.c`, `gfx_vk_exec.c` |
| `DM_VK_VALIDATE` | `0` | 시작 시 | `VK_LAYER_KHRONOS_validation` 검증 레이어 활성화 | `gfx_vk_core.c` |
| `DM_VK_CRUMBS` | `0` | 시작 시 | GPU 크래시 추적용 커맨드 버퍼 브레드크럼 삽입 | `gfx_vk_exec.c` |
| `DM_VK_PASS_TIMES` | `0` | 시작 시 | 타임스탬프 쿼리 풀 기반 렌더패스별 GPU 소요 시간 측정 | `gfx_vk_core.c` |
| `DM_VK_SKIP_FS` | 미설정 | `DM_CTL` 실시간 | 지정 프래그먼트 셰이더 해시(`<hex>[@pass][,...]`) 드로를 스킵하여 문제 드로 즉시 특정 | `gfx_vk_exec.c` |
| `DM_VK_X_SKIPVS` | 미설정 | `DM_CTL` 실시간 | 지정 버텍스 셰이더 해시 목록(최대 8개) 드로 스킵 | `gfx_vk_exec.c` |
| `DM_VK_X_TEXFS` | 미설정 | `DM_CTL` 실시간 | `<fs_hex>[:<binding_mask_hex>]` 해당 FS 드로의 텍스처를 더미 뷰로 대체 | `gfx_vk_exec.c` |
| `DM_VK_DBG_DRAW` | `0` | 시작 시 | 드로 디버그 비트 (`1`: 드로 생략, `2`: VB 생략, `4`: 디스크립터 셋 생략) | `gfx_vk_exec.c` |
| `DM_VK_SKIP_OPS` | 미설정 | 시작 시 | 쉼표 구분 NVN 기록 오퍼레이션 번호(`1..63`) 리플레이 스킵 | `gfx_vk_exec.c` |
| `DM_VK_NOCULL` | `0` | 시작 시 | 모든 드로에서 컬링(`VK_CULL_MODE_NONE`) 강제 해제 | `gfx_vk_exec.c` |
| `DM_VK_TRACE_PASS` / `_FRAME` / `_SIZE` / `_CS` | 미설정 | `DM_CTL` 실시간 | 특정 패스 번호 / 프레임 / 타깃 해상도(`WxH`) / 컴퓨트 셰이더 해시 정밀 트레이스 | `gfx_vk_exec.c` |
| `DM_VK_UBO_LOG` / `DM_VK_UBD_WATCH` / `DM_VK_HWWATCH` | 미설정 | `DM_CTL` 실시간 | 특정 셰이더의 UBO 바이트 덤프 / 디스크립터 감시 / 하드웨어 브레이크포인트 감시 | `gfx_vk_exec.c` |
| `DM_VK_X_NOBAR` / `_DEPTH` / `_COLOR` / `_NOGS` / `_NOBC` | `0` | `DM_CTL` 실시간 | 배리어/깊이/컬러/지오메트리 셰이더/베이스 카운터 실시간 A/B 토글 스위치군 | `gfx_vk_exec.c` |
| `DM_NVN_LOG` / `_VLOG` / `_COUNT` / `_CMDSTAT` / `_CBLOG` | `0` | 시작 시 | HLE NVN 엔트리 호출 로그 / 상세 로그 / 호출 횟수 집계 / 커맨드 버퍼 통계 | `hle_nvn.c` |
| `DM_NVN_SYNCLOG` | `0` | `DM_CTL` 실시간 | `N`으로 설정 시 다음 `N`프레임(최대 600) 동안 프레젠트 동기화 간격 추적 후 자동 `0` 리셋 | `hle_nvn.c` |
| `DM_NVN_SHDUMP` / `DM_VK_SPV_DIR` | `0` / 미설정 | 시작 시 | 원본 NVN 셰이더 바이너리 덤프 / 외부 SPIR-V 교체 로드 및 덤프 디렉터리 | `hle_nvn.c`, `gfx_vk_exec.c`, `gfx_vk_shader.c` |

---

## 4. 프레젠테이션 · 프레임 페이싱 · 업스케일러 · 패스/화면 덤프 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `DM_VK_PACE` | `1` | 실시간(30프레임 주기) | NVN 프레젠트 프레임 페이서 활성화 (`0`이면 즉시 프레젠트) | `gfx_vk_present.c` |
| `DM_VK_LINK` / `_PLL` / `_CATCHUP` | `1` / `1` / `1` | 시작 시 | VBlank 링크 페이싱 스레드, PLL 위상 보정, 지연 프레임 캐치업 제어 | `gfx_vk_present.c` |
| `DM_FPS_TARGET` / `DM_PRESENT_INTERVAL` | 자동 | 시작 시 | 목표 FPS 강제 지정 / 스왑 인터벌 강제 지정 | `hle_nvn.c` |
| `DM_VK_S52_KSLEEP` / `DM_VK_S53_KWAIT` | `1` / `1` | `DM_CTL` 실시간 | 커널 슬립/이벤트 대기 단축 보정 토글 | `hle_nvn.c` |
| `DM_VK_S52_SYNC` / `DM_VK_S52_SYNC_US` | `1` / `1000` | `DM_CTL` 실시간 | 블로킹 NVN 동기화(`nvnSyncWait`·`nvnQueueFinish`·`s46` 배압) 대기 중 `S52::KSleep`으로 게스트 CPU 코어 양보 및 슬라이스 주기(us) | `hle_nvn.c`, `nvn_gate.cpp` |
| `DM_LSFG_QUEUE2` / `DM_LSFG_WAIT` | `1` / `0` | 시작 시 | LSFG 전용 Vulkan 그래픽스 큐 1 비동기 실행 토글(`0`: 메인 큐 공유) / 생성 프레임의 프레젠트 슬롯 대기 허용(`1`) | `vulkan_device.cpp`, `vk_lsfg_arm64.cpp`, `vk_present_manager.cpp` |
| `DM_DK_HOLD` | 자동 | 게임 로드 시 | 동키콩 바난자 NVN에서 `0`은 게임이 직접 간격을 선택하고 `1`과 `2`는 각각 해당 후보값으로 고정한다. 자동은 로드 시 LSFG가 켜져 있으면 2, 꺼져 있으면 1을 선택한다. | `nso.cpp` |
| `DM_LSFG_ITV2` | 자동 | 첫 표시 시 | `1`은 LSFG 사용 중 호스트 표시 간격의 최솟값을 2로 둔다. 동키콩 바난자 NVN2와 Turnip의 기본 60Hz 경로에서 자동으로 적용한다. `0`은 간격 보정과 최솟값을 모두 해제한다. | `modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c` |
| `DM_VK_DK_LSFG_HZ` | `30` | `DM_CTL` 실시간 | 동키콩 바난자 NVN2와 Turnip에서 LSFG 활성 중 간격 2일 때만 쓸 원본 목표 속도(20~30). 명시한 표시 주파수, FPS 제한, 결정적 시간 모드가 우선한다. | `modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c` |
| `DM_VK_OVERLAY` | `1` | 시작 시 | Vulkan 인프레임 성능 오버레이 활성화 (`0`으로 레거시 Win32 오버레이 폴백) | `vk_present_manager.cpp` |
| `DM_VK_SYNC_PRESENT` | `0` | 시작 시 | 매 프레젠트 직후 큐 완료 대기 강제 (크래시/티어링 분리용) | `gfx_vk_present.c` |
| `DM_VK_PWAIT` | `1` | 시작 시 | 프레젠트·스왑체인·서브미션 슬롯 대기가 0.5초를 넘길 때 대기 체인을 자동 경고 로깅 (`0`으로 비활성) | `gfx_vk_core.c` |
| `DM_VK_LATQ` / `DM_VK_GPUPART` | `0` / `1` | 시작 시 | 프레임 제출~프레젠트 단계별 지연 분위수(`latq`) 로깅 및 커맨드버퍼 파트별 GPU 타임스탬프 쿼리 | `gfx_vk_core.c`, `hle_nvn.c` |
| `SNAPRYU_MOVIE_NVRM` | `0` | 시작 시 | `nvdrv`/`mmnv` 비디오 디코더 서비스 NVRM 경로 토글 | `nvdrv.cpp` |
| `SNAPRYU_NVN_OUTPUT` | `1` | 시작 시 | NVN 호스트 렌더 결과를 에뮬레이터 메인 스왑체인으로 전달 | `nvn_output.cpp` |
| `SNAPRYU_SWAPCHAIN_WAIT` | 자동 | 시작 시 | 스왑체인 이미지 획득/프레젠트 대기 정책 제어 | `vk_swapchain.cpp` |
| `DM_VK_FSR1` / `DM_FSR_SHARPNESS` / `DM_FSR_DIAG` | `0` / `90` / `0` | `DM_CTL` 실시간 | 내장 FSR 1.0 업스케일러 토글, 샤프니스(`0..100`), 검은 화면 진단 모드(`1..3`) | `gfx_vk_present.c` |
| `DM_VK_NDSR` / `DM_GSR_*` | `0` / 기본값 | 시작 시 / `DM_CTL` 실시간 | Switch 2 `HMMA` 신경망 업스케일러 대체 모드 (`0`: 업스케일 시 GSR1·1:1 시 복사, `1`: 원본 신경망 강제, `2`: 녹색 진단, `3`: 이중선형 블릿, `4`: 1:1에서도 GSR1) 및 `DM_GSR_*` 실시간 튜닝 | `gfx_vk_exec.c` |
| `DM_VK_DLSS` | `1` | 시작 시 | NVN2 `OP_DLSS` 리플레이 모드 (`1`: Snapdragon GSR1 + 복사 폴백, `3`: 이중선형 블릿, `0`: 비활성) | `gfx_vk_exec.c` |
| `SNAPRYU_HMMA_SOFTWARE` | `0` | 시작 시 | `VK_KHR_cooperative_matrix` 미지원 GPU(Adreno Turnip 등)에서 대형 `HMMA` 컴퓨트 셰이더의 소프트웨어 워프 셔플 에뮬레이션 강제 실행 (`1`) | `vk_pipeline_cache.cpp`, `gfx_vk_exec.c` |
| `SNAPRYU_LSFG_BISECT` | `0` | 시작 시 | ARM64 LSFG(프레임 생성) 단계별 바이패스/비섹션 모드 | `vk_lsfg_arm64.cpp`, `renderer_vulkan.cpp` |
| `DM_PERF_OVERLAY` / `DM_PERF_SAMPLER` | `0` / `1` | 시작 시 | 화면 내장 성능 오버레이 (`1`: 전체, `2`: FPS만) 및 카운터 샘플러 스레드 제어 | `perf_overlay_win.c` |
| `DM_VK_SHOT` / `DM_VK_SHOTS` / `DM_VK_SHOT_DIR` | 미설정 / `0` / `DM_ROOT` | `DM_CTL` 실시간 | 특정 프레임 또는 다음 `N`개 프레젠트를 연속 `.ppm` 파일로 저장 | `gfx_vk_present.c` |
| `DM_VK_PASSDUMP` / `_FRAMES` / `_SIZE` / `_ALL` / `_DEPTH` / `_RAW` | `0` | `DM_CTL` 실시간 | 렌더패스 출력 타깃을 `.ppm`(및 `_RAW=1` 시 `.raw`)으로 덤프하여 어느 패스에서 화면이 깨지는지 즉시 확인 | `gfx_vk_exec.c` |
| `DM_VK_TEXDUMP` / `_LAYER` / `_LEVEL` | 미설정 / `0` / `0` | `DM_CTL` 실시간 | `<pool_hex>+<offset_hex>` 텍스처의 지정 레이어/밉 레벨 원본 데이터 덤프 | `gfx_vk_exec.c` |

---

## 5. Windows ARM64 NCE · NVN H/S-Gate · 커널/서비스 스위치

> **주의**: `SNAPRYU_NVN_GATE_SLOW`는 진단을 넘어 **블로킹 NVN 호출 시 크로스 스레드 데드락을 막는 핵심 기능 스위치(기본값 `1`)** 이므로 특별한 비섹션 목적 외에는 `1`을 유지해야 합니다.

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `SNAPRYU_NVN_GATE_SLOW` | `1` **(필수)** | 시작 시 | 블로킹 NVN 호출을 SVC 방식 S-gate 호스트 전환으로 실행 (비활성 시 크로스 스레드 브레이크 교착 위험) | `nvn_gate.cpp` |
| `SNAPRYU_NVN_GATE_HOLD` | `0` | 시작 시 | 게이트 진입 시 일시 홀드/동기화 실험 스위치 | `nvn_gate.cpp` |
| `SNAPRYU_NVN_GATE_TRACE` | `0` | 시작 시 | H-gate / S-gate 진입·복귀 상세 트레이스 | `nvn_gate.cpp` |
| `DM_S39` | `1` | 시작 시 | S39 게스트 락 스틸(lock-steal) 어셈블리 패치 및 카운터 변화 로그 | `patcher.cpp`, `nvn_gate.cpp` |
| `DM_S55` / `DM_Z1` | 자동 | 시작 시 | NVN 게이트 스레드 전환 보조 튜닝 플래그 | `nvn_gate.cpp` |
| `DM_S55_ORDER` | `1` | 시작 시 | 커맨드 메모리 부족 콜백 대기 중 호스트 레코드를 임시 보존한 뒤 `AddCommandMemory` 청크에 순서대로 배치 (`0`으로 비활성) | `hle_nvn.c` |
| `DM_S55_FIT` | `1` | 시작 시 | `s55order` 대기 레코드가 게임이 새로 추가한 소형 청크(예: 포켓몬 레전드 Z-A/아르세우스의 `1 KiB` 청크)보다 클 때 무한 콜백 재귀 대신 호스트 대여 세그먼트로 우회 (`0`으로 비활성) | `hle_nvn.c` |
| `SNAPRYU_S49` | `0` | 시작 시 | S49 NVN↔코어 프로브 카운터 활성화 | `hle_nvn.c`, `s49_probe.h` |
| `SNAPRYU_NX2_PROBE` | `0` | 시작 시 | NX2 NCE 명령/트랩 프로브 활성화 (**비활성 시 3.67 MiB 링버퍼 지연 미할당**) | `nx2_probe.h`, `nx2_probe_trap.h` |
| `EDEN_NCE_STATS` | `0` | 시작 시 | Windows ARM64 NCE 트랩/폴트/실행 전환 통계 주기적 출력 | `windows_nce_stats.h` |
| `EDEN_NCE_BREAK_RESCUE` | 자동 | 시작 시 | 크로스 스레드 컨텍스트 브레이크 복구(rescue) 제어 | `windows_cross_thread_break.h` |
| `EDEN_NCE_INLINE_FAULT` / `_LEASE` / `_RECOVER_OFF` | 기본 활성 / `0` | 시작 시 | Windows ARM64 VEH 인라인 폴트 처리, 실행 리스, 폴트 복구 비활성 테스트 | `arm_nce_windows.cpp` |
| `EDEN_NCE_WRITE_STEP` / `EDEN_NCE_X18_HOST_FPCR` | 자동 | 시작 시 | Write-watch 싱글스텝 에뮬레이션 / 호스트 `X18`(TEB) 및 `FPCR` 보존 제어 | `nce_write_step.h`, `x18_host_fpcr.h` |
| `EDEN_NX2_MEM_TRACE` | `0` | 시작 시 | 타이틀의 `svcGetInfo` 및 물리 메모리/힙 할당 요청 트레이스 | `svc_info.cpp`, `svc_physical_memory.cpp` |
| `EDEN_NX2_IPC_TRACE` / `EDEN_NX2_IPC_SUMMARY` | `0` | 시작 시 | 모든 HLE 서비스 IPC 커맨드/결과 코드 단건 로그 또는 5초 주기 집계 | `service.cpp` |
| `EDEN_NX2_IPC_MIN_US` | 기본값 | 시작 시 | 서버 세션 IPC 응답 최소 지연(us, `0`=해제) | `k_server_session.cpp` |
| `EDEN_NX2_IDLE_STATS` / `EDEN_NX2_IDLE_SPIN_US` | `0` / `100` | 시작 시 | 코어별 10초 유휴 통계 로그 / 블로킹 전 스핀 대기 시간(us) | `physical_core.cpp` |
| `EDEN_NX2_HOSTTIMING_STATS` | `0` | 시작 시 | CoreTiming 타이머 스레드 대기 통계 1초 주기 출력 | `core_timing.cpp` |
| `EDEN_NX2_VDEC_TRACE` / `EDEN_NX2_VDEC_DUMP` | `0` / 미설정 | 시작 시 | 비디오 디코더 호출 로그 / 120프레임마다 디코딩된 루마 프레임 덤프 디렉터리 | `nx2_gsv.h` |
| `EDEN_NX2_PRESENT_FENCE_TRACE` | `0` | 시작 시 | GSV 프레젠트 펜스 진입~GPU 완료 타임라인 추적 | `nx2_gsv.h` |
| `EDEN_NX2_VSYNC_HZ` / `EDEN_NX2_SWAP_INTERVAL` | 자동 | 시작 시 | GSV 디스플레이 VSync 주사율 / 스왑 인터벌 오버라이드 | `nx2_gsv.h` |

---

## 6. NX2 GPU LLE · 푸시버퍼 · 매크로 · Vulkan 렌더러 스위치

> `nx2_switches.txt` 파일 지원 항목은 프로세스 재시작 없이 스위치 파일 갱신 시 `VideoCommon::Nx2Perf::ReadSwitch()`가 함께 다시 읽습니다. `[DIAG]` 표시는 `-DSNAPRYU_DIAGNOSTICS=ON` 빌드에서 활성화되는 심층 계측입니다.

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `EDEN_NX2_SPLIT` / `_SKIP` / `_VERIFY` / `_CHECK` | `0` / `1` / `0` / `0` | 시작 시 | GPU 프론트/백 스레드 분리(`0`: 단일, `1`: 백 매크로, `2`: 프론트 매크로) 및 레지스터 일치 검증 | `gpu_split.cpp`, `maxwell_3d.cpp` |
| `EDEN_NX2_MME_JIT` / `EDEN_NX2_MME_MEMO` | `1` / `1` | 시작 시 | 매크로 엔진 JIT 컴파일 및 메모이제이션 토글 (`_MEMO_STATS=1`, `_MME_DUMP=1` 지원) | `macro.cpp`, `kepler_compute.cpp` |
| `EDEN_NX2_SKIP_SAME` / `EDEN_NX2_PERF_VERIFY` | `1` / `0` | `nx2_switches.txt` | 동일 값 3D 레지스터 쓰기 생략 최적화 및 고속/저속 경로 레지스터 비교 검증 | `maxwell_3d.h`, `nx2_perf.h` |
| `EDEN_NX2_PB_SNAPSHOT` / `EDEN_NX2_RESNAPSHOT` | `1` / `1` | 시작 시 | 푸시버퍼 제출 시 스냅샷 복사 및 지연 기록 구간 재스냅샷 | `nvhost_gpu.cpp`, `dma_pusher.h` |
| `EDEN_NX2_PB_CHECK` / `EDEN_NX2_PB_DUMP` | `0` / 미설정 | 시작 시 | 푸시버퍼 엔트리 FNV-1a 변조 검사 / 커맨드 리스트 바이너리 파일 덤프 | `nvhost_gpu.cpp`, `dma_pusher.cpp` |
| `EDEN_NX2_SEM_WATCH` / `_EMITS` | `0` | `nx2_switches.txt` | 지정 GPU 가상주소(`<hex>`) 세마포어 16바이트에 대한 모든 release/acquire 감시 | `nx2_perf.h`, `puller.cpp`, `kepler_compute.cpp`, `dma_pusher.h` |
| `EDEN_NX2_TRACE_DST` / `EDEN_NX2_RT_TRACE` | `0` / `0` | `nx2_switches.txt` | 지정 GPU 주소(`+32 MiB`)로의 DMA/2D 복사 추적 및 렌더타깃 바인딩 추적 | `nx2_perf.h`, `fermi_2d.cpp`, `maxwell_dma.cpp` |
| `EDEN_NX2_SPARSE_REMAP` / `_LAZY` / `_UNBACKED` | `1` / `1` / `0` | 시작 시 | NX2 GPU 가상메모리 스파스 리맵, 지연 백업, 미할당 스파스 드로 허용 여부 | `nvhost_ctrl_gpu.cpp`, `nx2_gsv.h`, `vulkan_device.h` |
| `SNAPRYU_NX2_SPARSE_TILES` / `_IMAGE_RESERVE_MIB` | 자동 | 시작 시 | 에뮬레이터 텍스처 캐시 스파스 타일 경로 및 이미지 예약 예산(MiB) | `vk_texture_cache.cpp` |
| `EDEN_NX2_UBOREUSE` / `EDEN_NX2_TC_MIN_AGE` | `1` / 자동 | 시작 시 | 소형 UBO 스트림 슬롯 재사용 / 텍스처 캐시 최소 보존 프레임 연령 오버라이드 | `uniform_stream_reuse.h`, `eviction_age.h` |
| `EDEN_NX2_SHADER_DUMP` / `_REJECT` / `_REJECT_HASH` | 미설정 | 시작 시 | 네이티브 셰이더 덤프 디렉터리 / 주소 또는 해시 기준 네이티브 셰이더 강제 거부(폴백 비섹션) | `shader_environment.cpp`, `shader_cache.cpp` |
| `EDEN_NO_NATIVE_ASTC` | `0` | 시작 시 | 하드웨어 ASTC 디코딩 비활성화 및 컴퓨트/CPU 디코딩 강제 | `vulkan_device.cpp` |
| `EDEN_GPU_FULL_BARRIERS` / `EDEN_VS_STORAGE_BARRIER` | `0` | 시작 시 | 모든 패스/디스패치 사이 풀 메모리 배리어 삽입 (동기화 결함 즉시 판별용) | `vk_scheduler.cpp`, `vk_rasterizer.cpp` |
| `EDEN_HANG_VALVE_MS` / `EDEN_HANG_GPU_MARKS` / `EDEN_HANG_CPU_DIAG` | 기본 활성 / `0` / `0` | 시작 시 | GPU 타임라인 정체 시 밸브 타임아웃 및 스레드별 대기 지점(`WaitSlot`) 행 리포트 | `vk_hang_watch.h`, `guest_write_watch.h` |
| `EDEN_PASS_CAPTURE` (+ `_FRAMES`, `_FOCUS`, `_MB`) | `0` | 시작 시 `[DIAG]` | `F3` 키 입력 시 다음 1~4프레임의 모든 패스 첨부물·입력 뷰·상수 버퍼를 `log/pass_capture_*/`에 덤프 | `vk_pass_capture.h` |
| `EDEN_CGT` (+ `_WATCH_FS`, `_SNAPSHOT`) | `0` | 시작 시 `[DIAG]` | CPU↔GPU 타임라인 이벤트 링 트레이스(`cgt_decode.py`로 오프라인 디코딩) | `cgt_trace.h` |
| `EDEN_UB_KEEP` / `EDEN_SHADER_BISECT` / `EDEN_SQUARE_PROBE` | `0` | 시작 시 `[DIAG]` | UBO 덮어쓰기 방지 검증 / 셰이더 해시 구간 이진 탐색 / 특정 FS 드로 시각 프로브 | `ub_keep.h`, `shader_bisect.h`, `square_probe.h` |

---

## 7. 커스텀 Windows ARM64 Turnip 드라이버 (`vulkan_freedreno.dll`) 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` | 설정 연동 | 시작 시 | 시스템 드라이버 모드일 때 외부 ICD JSON 경로 직접 지정 (`SnapRYU.turnip.json` 존재 시 우선) | `vulkan_library.cpp` |
| `TU_DEBUG` | 미설정 | 시작 시 (일부 런타임 파일 지원) | Turnip 코어 디버그 플래그 (`startup`, `nir`, `nobin`, `sysmem`, `gmem`, `forcebin`, `syncdraw`, `flushall`, `noubwc`, `nolrz` 등 쉼표 조합) | `tu_util.cc` |
| `TU_DEBUG_FILE` | 미설정 | 런타임 | 런타임 중 변경 가능한 `TU_DEBUG` 플래그를 읽어올 파일 경로 | `tu_util.cc` |
| `IR3_SHADER_DEBUG` | 미설정 | 시작 시 | Adreno `ir3` 컴파일러 단계별 디스어셈블리/옵션 플래그 (`vs`, `fs`, `cs`, `disasm`, `optmsgs`, `nouboopt`, `spillall` 등) | `ir3_compiler.c` |
| `IR3_SHADER_BISECT_LO` / `_HI` / `_DISASM` | 미설정 | 시작 시 | 문제 셰이더 컴파일 범위 이진 탐색(`LO`..`HI`) 및 디스어셈블리 출력 | `ir3_shader_bisect.c` |
| `TU_S68_MS` / `TU_S68_FILE` | `50.0` / `%TEMP%` | 시작 시 | 장시간 `ir3` 셰이더 컴파일(`>= N ms`) 로깅 임계치 및 출력 파일 | `ir3_shader.c` |
| `TU_GS_ONCE` | 기본 | 시작 시 | 테셀레이션/지오메트리 셰이더 lowering 패스 제어 | `tu_device.cc`, `ir3_nir_lower_tess.c` |
| `TU_BREADCRUMBS` | 미설정 | 시작 시 | Adreno CS 커맨드 스트림 GPU 행 브레드크럼 활성화 | `tu_cs_breadcrumbs.cc` |
| `TU_WDDM_SPARSE` / `TU_WDDM_SPARSE_RESIDENCY` | `1` / `1` | 시작 시 | Windows WDDM 커널 백엔드 스파스 바인딩 및 스파스 레지던시 기능 토글 | `tu_knl_wddm.cc` |
| `TU_WDDM_HOST_MEMORY` | `1` | 시작 시 | WDDM `VK_EXT_external_memory_host` 호스트 포인터 임포트 활성화 | `tu_knl_wddm.cc` |
| `TU_WDDM_SPARSE_LOG` / `TU_WDDM_IMPORT_TIMING` | `0` / `0` | 시작 시 | WDDM 스파스 타일 매핑 로그 / 호스트 메모리 임포트 소요 시간 측정 | `tu_knl_wddm.cc` |
| `TU_WDDM_HIGH_VA` / `TU_WDDM_CACHED` | `0` / `0` | 시작 시 | 상위 GPU VA 대역 할당 실험 / WDDM BO 강제 캐시 매핑 | `tu_knl_wddm.cc` |
| `TU_WDDM_HBB` / `_UBWC_SWIZZLE` / `_MACROTILE` | `0` / `-1` / `-1` | 시작 시 | Qualcomm WDDM Highest Bank Bit 및 UBWC/매크로타일 레이아웃 수동 오버라이드 | `tu_knl_wddm.cc` |
| `TU_WSI_NATIVE_TILED` / `TU_WSI_LINEAR_SHARED` | 기본 / `0` | 시작 시 | Win32 DXGI 스왑체인 프리젠트 경로(네이티브 타일드 vs 선형 공유 버퍼) 선택 | `wsi_common_win32.cpp` |
| `TU_WDDM_WSI_TRACE` / `TU_WSI_COPY_TIMING` / `TU_WSI_VERIFY` | `0` | 시작 시 | Win32 WSI 프레젠트 트레이스, 복사 시간 계측, 픽셀 무결성 검증 | `wsi_common_win32.cpp` |
| `SNAPRYU_GPU_PROFILE` / `SNAPRYU_GPU_PROFILE_DIR` | `0` / 기본 | 시작 시 | 드라이버 내장 GPU 프로파일러 활성화(`1`) 및 출력 폴더 지정 | `gpu_profile.hpp` |

---

## 8. 무오버헤드 링크 타임 플라이트 레코더 & 오프라인 분석 도구 (`tools/diagnostics/`)

일반 릴리스 바이너리에는 링크되지 않으며, 크래시·`VK_ERROR_DEVICE_LOST`·네이티브 힙 고갈 원인 규명이 필요할 때만 선택적으로 사용하는 무할당(allocation-free) 진단 도구입니다.

| 도구 / 파일 | 종류 | 용도 및 사용법 |
| :--- | :---: | :--- |
| `tools/diagnostics/os_mem_snapshot.h` | 공용 헤더 | `GlobalMemoryStatusEx` + `GetPerformanceInfo` + `GetProcessMemoryInfo` 무할당 Win32 메모리 스냅샷 공용 헬퍼 |
| `tools/diagnostics/cpu_heap_trace.c` | `--wrap` 링커 진단 | CRT `malloc`/`calloc`/`realloc`/`_aligned_malloc` **실패 순간에만** PE 언와인드 콜스택과 OS 커밋/물리 메모리 스냅샷(`CPUHEAP_BEGIN`) 기록 (성공 경로 오버헤드 0) |
| `tools/diagnostics/gpu_history.c` | Vulkan 레이어/링크 진단 | 최근 512개 Vulkan 큐 제출/바인드/프레젠트 고정 크기 링버퍼(`GE` 128×`u64`) 기록 후 `VK_ERROR_DEVICE_LOST` 발생 시 OS/힙 예산 스냅샷과 함께 바이너리 덤프 |
| `tools/diagnostics/analyze_gpu_history.py` | 오프라인 분석기 | `gpu_history.c`가 남긴 바이너리 링 덤프를 읽어 마지막 성공 제출, 실패 결과 코드, 스파스/메모리 예산 상태를 사람이 읽기 쉬운 리포트로 디코딩 |
| `tools/diagnostics/analyze_hang_log.py` | 오프라인 분석기 | 행(Hang) 진단 로그에서 스레드별 대기 지점(`WaitSlot`), 타임라인 세마포어 정체 구간, 교착 원인을 자동 요약 |
| `tools/diagnostics/cgt_decode.py` | 오프라인 분석기 | `EDEN_CGT=1` 실행으로 생성된 바이너리 트레이스를 시간순 CPU↔GPU 이벤트 로그로 디코딩 |
| `tools/build_turnip.py` (`build_turnip_f1r.py`, `build_turnip_f2r.py`) | 드라이버 빌더 | `python tools/build_turnip.py <f1r\|f2r> <prepare\|control\|build>` — 도너 오브젝트 무결성 검증 후 격리된 Turnip 후보 DLL(`vulkan_freedreno.dll`) 빌드 |

---

## 9. Switch 1 / Switch 2 물리 분리 백엔드 & PC FSR4 (Snapdragon Hexagon NPU) 스위치

| 스위치 | 기본값 | 적용 시점 | 역할 및 출력 요약 | 관련 파일 |
| :--- | :---: | :---: | :--- | :--- |
| `SNAPRYU_FORCE_SW2` | `0` | 시작 시 | `1` 설정 시 추출 폴더(RomFS) 등 메타데이터가 없는 부팅에서도 Switch 2 코어 부트 정책(`Sw2CorePolicy`) 및 `snapryu_nvn_sw2.dll` 강제 선택 | `core.cpp` |
| `SNAPRYU_CACHE_FILES` | `0` | 시작 시 | `1` 설정 시 Switch 1(`*.sw1.v25.bin`) / Switch 2(`*.v24.bin`) Vulkan 파이프라인 캐시 시드·검증·저장 경로 상세 로깅 | `vk_pipeline_cache.cpp` |
| `SNAPRYU_OUNCE_TRUE` | `1` | 시작 시 | 듀얼 SKU 타이틀의 `_nn_oe_IsOunce` 심볼 후킹 제어 (`0` 설정 시 Switch 1 코드 경로 강제 테스트) | `nso.cpp` |
| `SNAPRYU_FE_60FPS` | `1` | 시작 시 | *Fire Emblem: Fortune's Weave* 60 FPS 게임플레이 패치 토글 (`0` 설정 시 원본 30 FPS 유지) | `fortune_weave_fps_patch.h`, `nso.cpp` |
| `SNAPRYU_VP2_ANY_SDK` | `0` | 시작 시 | Switch 1 `snapryu_nvn_sw1.dll`에서 구형 SDK 타이틀에도 VP2 뷰포트 경로 강제 테스트 | `modules/nvn_sw1/dm/snapryu/hle_nvn.c` |
| `DM_VK_OCC_S3` | `1` | 시작 시 | Switch 1 S3 오클루전 쿼리 고속 경로 제어 (`0` 설정 시 비활성) | `modules/nvn_sw1/dm/snapryu/gfx_vk_exec.c` |
| `DM_VK_CS_SKIP` | 타이틀별 | 시작 시 | Switch 1 특정 무거운 컴퓨트 패스 스킵 제어 | `modules/nvn_sw1/dm/snapryu/gfx_vk_exec.c` |
| `DM_NVN_DEFER_ACQUIRE` | 타이틀별 | 시작 시 | Switch 2 `WindowAcquireTexture` 지연 실행 페이싱 제어 (*Super Mario Bros. Wonder S2* 등) | `modules/nvn_sw2/dm/snapryu/hle_nvn2.c` |
| `SNAPRYU_FSR4_MODEL_DIR` | `<exe>/npu/fsr4` | 시작 시 | PC용 FSR4 NPU 모델 아티팩트(`pass0_wb.raw`, `quant_meta.json`, `fsr4_*_qdq.onnx` / `.ctx.onnx` / `.bin`) 디렉터리 오버라이드 | `fsr4_npu_runtime.h` |
| `SNAPRYU_NPU_RUNTIME_DIR` | `<exe>/npu/runtime` | 시작 시 | Windows ARM64 ONNX Runtime + QNN HTP DLL(`onnxruntime.dll`, `QnnHtp.dll`) 디렉터리 오버라이드 | `fsr4_npu_runtime.h` |
| `SNAPRYU_QNN_RPC_DLL` | DriverStore 자동 | 시작 시 | Qualcomm FastRPC 드라이버 `libcdsprpc.dll` 절대 경로 수동 지정 (미지정 시 Windows `DriverStore\FileRepository` 자동 탐지) | `fsr4_npu_runtime.h` |
| `SNAPRYU_FSR4_TIER` | `auto` | 시작 시 | PC FSR4 해상도 티어 수동 고정 (`720`, `1080`, `1440`, `auto`) | `fsr4_npu_runtime.h` |
| `SNAPRYU_FSR4_PERF` | `burst` | 시작 시 | Snapdragon PC Hexagon V73 HTP 전력/클럭 프로파일 (`burst`[기본 최대 클럭], `sustained_high_performance`, `high_performance`, `balanced`) | `fsr4_npu_runtime.h` |
| `SNAPRYU_FSR4_SYNC` | `1` | 세션 생성 시 | 일반 표시 경로에서 `1`은 현재 입력의 결과를 기다리고 `0`은 비동기로 처리한다. 외부 DLSS는 항상 비동기다. 왕눈 NVN 이미지 경로는 슬롯별 추론을 완료한 뒤 결과를 공개하며 별도 작업 스레드 설정은 독립적이다. | `fsr4_npu_runtime.h`, `fsr4_npu.cpp` |
| `DM_VK_DLSS_FSR4` | UI 설정 연동 | 시작 시 | Switch 2 `OP_DLSS` 호출 시 실제 모션 벡터·지터·노출을 사용하는 Hexagon NPU FSR4 강제 활성(`1`) 또는 강제 비활성(`0`) | `nvn_bridge_device.cpp`, `gfx_vk_nvn2.c` |
