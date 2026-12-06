<#
.SYNOPSIS
  Create a new standalone PRayGround app from apps/empty_app.

.EXAMPLE
  .\appGenerator.ps1 apps\myApp
  .\appGenerator.ps1 apps\myApp -Build          # create, then build with appBuild.ps1
  .\appGenerator.ps1 apps\myApp -Build -Run     # ...and run it
  .\appGenerator.ps1 apps\myApp -Open           # ...or open it in Visual Studio
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$App,
    [switch]$Build,
    [switch]$Run,
    [switch]$Open,
    [ValidateSet("Release", "Debug", "RelWithDebInfo", "MinSizeRel")][string]$Config = "Release"
)

cmake "-DAPP=$App" -P "$PSScriptRoot/CMake/GenerateApp.cmake"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Build -or $Run -or $Open) {
    & "$PSScriptRoot/appBuild.ps1" $App -Config $Config -Run:$Run -Open:$Open
}
