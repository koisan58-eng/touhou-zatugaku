<#
.SYNOPSIS
    Windows 11 native local bootstrap script for Commentary Video Studio.
.DESCRIPTION
    Creates/updates a local .venv, installs Python dependencies, checks ffmpeg,
    checks API key environment variables (never prints secret values), and runs offline tests.
#>
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "[setup] Repository root: $RepoRoot" -ForegroundColor Cyan

# 1. Check Python 3.10+
$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyCmd) {
    throw "Python not found. Install Python 3.12 via: winget install --id Python.Python.3.12 -e"
}
$PyVer = & python --version
Write-Host "[setup] Found $PyVer"

# 2. Check FFmpeg
$FfmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $FfmpegCmd) {
    Write-Warning "ffmpeg not found on PATH. Install via: winget install --id Gyan.FFmpeg -e (then restart PowerShell)."
} else {
    Write-Host "[setup] Found ffmpeg: $($FfmpegCmd.Source)"
}

# 3. Create/update .venv
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[setup] Creating virtual environment (.venv)..." -ForegroundColor Cyan
    & python -m venv .venv
}

Write-Host "[setup] Installing requirements.txt into .venv..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install -r requirements.txt --quiet

# 4. Check font availability on Windows
$FontHits = @(
    "C:\Windows\Fonts\NotoSansJP-Bold.ttf",
    "C:\Windows\Fonts\NotoSansCJKjp-Bold.otf",
    "C:\Windows\Fonts\BIZ-UDGothicB.ttc",
    "C:\Windows\Fonts\YuGothB.ttc",
    "C:\Windows\Fonts\meiryob.ttc"
) | Where-Object { Test-Path $_ }
if ($FontHits.Count -gt 0) {
    Write-Host "[setup] Japanese font detected: $($FontHits[0])"
} else {
    Write-Warning "No standard Japanese font found. Install Google Fonts Noto Sans JP (Regular/Bold/Black) or set STUDIO_FONT_BOLD / STUDIO_FONT_REGULAR / STUDIO_THUMB_FONT."
}

# 5. Check API keys presence (boolean only - never print secret values)
foreach ($KeyName in @("GOOGLE_API_KEY", "FAL_KEY")) {
    $Val = [Environment]::GetEnvironmentVariable($KeyName, "Process")
    if (-not $Val) { $Val = [Environment]::GetEnvironmentVariable($KeyName, "User") }
    if ($Val) {
        Write-Host "[setup] Env ${KeyName}: SET" -ForegroundColor Green
    } else {
        Write-Host "[setup] Env ${KeyName}: NOT SET (optional for offline rendering; set before TTS/Image API runs)" -ForegroundColor Yellow
    }
}

# 6. Run offline smoke + local-compat tests
Write-Host "[setup] Running pytest..." -ForegroundColor Cyan
& $VenvPython -m pytest tests/test_pipeline_smoke.py tests/test_local_compat.py

Write-Host "[setup] Done! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
