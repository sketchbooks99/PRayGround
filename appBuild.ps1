<#
.SYNOPSIS
  Build (and optionally run) a standalone PRayGround app.

.DESCRIPTION
  1. Builds the framework target in the framework build directory (incremental),
     configuring it first if needed (requires -OptiXPath or $env:OptiX_PATH).
  2. Configures the app in <app>/build if it has not been configured yet.
  3. Builds the app, and runs it with -Run.

.EXAMPLE
  .\appBuild.ps1 apps\myApp
  .\appBuild.ps1 apps\myApp -Config Debug -Run
  .\appBuild.ps1 examples\pathtracing -Run
  .\appBuild.ps1 apps\myApp -Open        # open the Visual Studio solution
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$App,
    [ValidateSet("Release", "Debug", "RelWithDebInfo", "MinSizeRel")][string]$Config = "Release",
    [switch]$Run,
    [switch]$Open,
    [switch]$Clean,             # delete <app>/build before configuring
    [switch]$SkipFramework,     # don't touch the framework build
    [string]$FrameworkBuildDir = $(if ($env:PRAYGROUND_BUILD_DIR) { $env:PRAYGROUND_BUILD_DIR } else { Join-Path $PSScriptRoot "build" }),
    [string]$OptiXPath = $env:OptiX_PATH
)

# Not "Stop": Windows PowerShell 5.1 turns a native command's stderr (e.g. CMake
# warnings) into terminating errors when output is redirected. Failures are
# detected through exit codes in Invoke-Step instead.
$ErrorActionPreference = "Continue"

function Invoke-Step([string]$Message, [scriptblock]$Command) {
    Write-Host "==> $Message" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Message (exit code $LASTEXITCODE)" }
}

$Root = $PSScriptRoot
if (-not (Test-Path $App -PathType Container)) { throw "App directory '$App' not found." }
$AppDir = (Resolve-Path $App).Path
if (-not (Test-Path (Join-Path $AppDir "CMakeLists.txt"))) { throw "'$AppDir' has no CMakeLists.txt." }
$AppName = Split-Path $AppDir -Leaf
$AppBuild = Join-Path $AppDir "build"
$FrameworkBuildDir = [System.IO.Path]::GetFullPath($FrameworkBuildDir)
$ConfigFile = Join-Path $FrameworkBuildDir "PRayGroundConfig.cmake"

# --- 1. Framework -----------------------------------------------------------
if (-not $SkipFramework) {
    if (-not (Test-Path $ConfigFile)) {
        if (-not $OptiXPath) {
            throw "Framework is not configured in '$FrameworkBuildDir'. Pass -OptiXPath <OptiX SDK dir> or set `$env:OptiX_PATH."
        }
        Invoke-Step "Configuring framework in $FrameworkBuildDir" {
            cmake -S $Root -B $FrameworkBuildDir "-DOptiX_PATH=$OptiXPath" "-DCMAKE_BUILD_TYPE=$Config"
        }
    }
    Invoke-Step "Building framework ($Config)" {
        cmake --build $FrameworkBuildDir --config $Config --target prayground --parallel
    }
} elseif (-not (Test-Path $ConfigFile)) {
    throw "'$ConfigFile' not found. Build the framework first (run without -SkipFramework)."
}

# --- 2. Configure app ---------------------------------------------------------
if ($Clean -and (Test-Path $AppBuild)) {
    Write-Host "==> Removing $AppBuild" -ForegroundColor Cyan
    Remove-Item -Recurse -Force $AppBuild
}
if (-not (Test-Path (Join-Path $AppBuild "CMakeCache.txt"))) {
    Invoke-Step "Configuring $AppName" {
        cmake -S $AppDir -B $AppBuild "-DPRayGround_DIR=$FrameworkBuildDir" "-DCMAKE_BUILD_TYPE=$Config"
    }
}

if ($Open) {
    $sln = Join-Path $AppBuild "$AppName.sln"
    if (-not (Test-Path $sln)) { $sln = Get-ChildItem $AppBuild -Filter *.sln | Select-Object -First 1 -ExpandProperty FullName }
    if (-not $sln) { throw "No .sln found in $AppBuild." }
    Write-Host "==> Opening $sln" -ForegroundColor Cyan
    Start-Process $sln
    if (-not $Run) { return }
}

# --- 3. Build / run app -----------------------------------------------------
Invoke-Step "Building $AppName ($Config)" {
    cmake --build $AppBuild --config $Config --parallel
}

$exe = @(
    (Join-Path $AppBuild "bin\$Config\$AppName.exe"),
    (Join-Path $AppBuild "bin\$AppName.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { $exe = "(not found under $AppBuild\bin)" }
Write-Host "==> Built: $exe" -ForegroundColor Green

if ($Run) {
    if (-not (Test-Path $exe)) { throw "Executable not found." }
    Write-Host "==> Running $AppName" -ForegroundColor Cyan
    Push-Location (Split-Path $exe)
    try { & $exe; exit $LASTEXITCODE } finally { Pop-Location }
}
