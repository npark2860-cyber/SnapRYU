param(
    [Parameter(Mandatory = $false)]
    [string]$FidelityFxSdk = $env:FIDELITYFX_SDK_ROOT,

    [Parameter(Mandatory = $false)]
    [string]$OutDir = "",

    [Parameter(Mandatory = $false)]
    [string]$Tiers = "720p,1080p,1440p"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "build\release\bin\npu\fsr4"
}

if ([string]::IsNullOrWhiteSpace($FidelityFxSdk)) {
    Write-Error "FidelityFX SDK 2.0.0 경로를 지정하세요: .\tools\fsr4_npu\build_fsr4_pc.ps1 -FidelityFxSdk 'C:\path\to\FidelityFX-SDK'"
}

Write-Host "=== SnapRYU PC FSR4 (Snapdragon Hexagon V73 NPU) 모델 빌더 ===" -ForegroundColor Cyan
python (Join-Path $PSScriptRoot "build_fsr4_pc.py") --sdk-root "$FidelityFxSdk" --out-dir "$OutDir" --tiers "$Tiers"
