param([string]$VcVars64 = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'activate.ps1')
if (-not $VcVars64) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio 2022 C++ Build Tools first.' }
    $installation = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $installation) { throw 'No Visual Studio 2022 C++ installation found.' }
    $VcVars64 = Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
}
if (-not (Test-Path -LiteralPath $VcVars64)) { throw "Missing compiler entry: $VcVars64" }
$buildEnvironment = & cmd /d /s /c "`"$VcVars64`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'Failed to initialize MSVC.' }
foreach ($entry in $buildEnvironment) {
    if ($entry -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
$env:DISTUTILS_USE_SDK = '1'
$env:PYTHONPATH = Join-Path $projectRoot 'external/Relightable3DGaussian'
