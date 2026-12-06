# Create a new standalone PRayGround app from apps/empty_app.
# Usage: .\appGenerator.ps1 apps\myApp
param([Parameter(Mandatory = $true)][string]$App)
cmake "-DAPP=$App" -P "$PSScriptRoot/CMake/GenerateApp.cmake"
