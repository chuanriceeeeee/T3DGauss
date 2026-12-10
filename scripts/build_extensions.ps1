param([string]$VcVars64 = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'enter_build.ps1') -VcVars64 $VcVars64
$uv = Join-Path $projectRoot '.tools/uv/uv.exe'
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
Push-Location $projectRoot
try {
    foreach ($package in @('submodules/simple-knn', 'bvh', 'r3dg-rasterization')) {
        & $uv pip install --python $python --no-build-isolation --no-deps (Join-Path 'external/Relightable3DGaussian' $package)
        if ($LASTEXITCODE -ne 0) { throw "Extension build failed: $package" }
    }
    & $uv pip install --python $python --no-build-isolation --no-deps external/nvdiffrast
    if ($LASTEXITCODE -ne 0) { throw 'nvdiffrast install failed' }
} finally { Pop-Location }
