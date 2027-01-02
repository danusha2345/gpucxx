#!/usr/bin/env pwsh
<#
.SYNOPSIS
  One-line installer for gpucxx (Windows x64) with SHA-256 verification.
  Usage: irm https://raw.githubusercontent.com/danusha2345/gpucxx/main/install.ps1 | iex
#>
param(
    [string]$Version = "latest",
    [string]$InstallDir = "$env:LOCALAPPDATA\gpucxx\bin"
)

$ErrorActionPreference = "Stop"
$Repo = "danusha2345/gpucxx"

Write-Host "[gpucxx] Resolving release ($Version) from github.com/$Repo..." -ForegroundColor Cyan
if ($Version -eq "latest") {
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "gpucxx-installer" }
    $Tag = $rel.tag_name
} else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
}

$Asset = "gpucxx-$Tag-win64.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("gpucxx-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Asset
    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

    Write-Host "[gpucxx] Downloading $Asset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing

    $Expected = (Get-Content $SumsPath | Where-Object { $_ -match "\s+$([regex]::Escape($Asset))$" } | Select-Object -First 1)
    if ($Expected) {
        $ExpectedHash = ($Expected -split '\s+')[0].ToLowerInvariant()
        $ActualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ActualHash -ne $ExpectedHash) {
            throw "SHA-256 mismatch for $Asset! Expected $ExpectedHash, got $ActualHash"
        }
        Write-Host "[gpucxx] SHA-256 verified: $ActualHash" -ForegroundColor Green
    }

    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force
    $InnerDir = Join-Path $ExtractDir "gpucxx-$Tag-win64"
    if (-not (Test-Path $InnerDir)) { $InnerDir = $ExtractDir }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item (Join-Path $InnerDir "gpucxx.exe") (Join-Path $InstallDir "gpucxx.exe") -Force
    Copy-Item (Join-Path $InnerDir "gpucxx_kernels.fatbin") (Join-Path $InstallDir "gpucxx_kernels.fatbin") -Force

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $Parts = $UserPath -split ';' | Where-Object { $_ -ne "" }
    if ($Parts -notcontains $InstallDir) {
        $NewPath = ($Parts + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:PATH = "$InstallDir;$env:PATH"
        Write-Host "[gpucxx] Added $InstallDir to user PATH." -ForegroundColor Green
    }

    Write-Host "[gpucxx] Installed $Tag to $InstallDir" -ForegroundColor Green
    & (Join-Path $InstallDir "gpucxx.exe") --version
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
