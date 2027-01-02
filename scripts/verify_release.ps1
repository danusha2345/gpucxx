#!/usr/bin/env pwsh
<#
.SYNOPSIS
  Unified pre-release verification checklist for gpucxx:
    1. Rust workspace tests & release build (RUSTFLAGS="-D warnings")
    2. Lean 4 formal verification suite (G:\gpucxx-formal\lake_verify.ps1)
    3. Local gpucxx doctor
#>
param(
    [switch]$SkipLean
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Push-Location $RepoRoot
try {
    Write-Host "==> [1/3] Rust workspace tests & release build (RUSTFLAGS=-D warnings)" -ForegroundColor Cyan
    $env:RUSTFLAGS = "-D warnings"
    cargo test --workspace
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    cargo build --release --workspace
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $SkipLean -and (Test-Path "G:\gpucxx-formal\lake_verify.ps1")) {
        Write-Host "==> [2/3] Lean 4 formal verification (ZERO sorryAx + leanchecker)" -ForegroundColor Cyan
        & powershell -ExecutionPolicy Bypass -File "G:\gpucxx-formal\lake_verify.ps1"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "==> [2/3] Lean 4 formal verification skipped" -ForegroundColor Yellow
    }

    Write-Host "==> [3/3] gpucxx doctor" -ForegroundColor Cyan
    & (Join-Path $RepoRoot "target\release\gpucxx.exe") doctor
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "ALL PRE-RELEASE CHECKS PASSED." -ForegroundColor Green
} finally {
    Pop-Location
}
