param([string]$VcVars64 = '')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'enter_build.ps1') -VcVars64 $VcVars64

$uv = Join-Path $projectRoot '.tools/uv/uv.exe'
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'

Push-Location $projectRoot
try {
    $submodules = @('submodules/simple-knn', 'bvh', 'r3dg-rasterization')
    foreach ($pkg in $submodules) {
        $pkgPath = Join-Path 'external/Relightable3DGaussian' $pkg
        & $uv pip install --python $python --no-build-isolation --no-deps $pkgPath
        if ($LASTEXITCODE -ne 0) {
            throw "CUDA 扩展编译失败: $pkg"
        }
    }

    & $uv pip install --python $python --no-build-isolation --no-deps external/nvdiffrast
    if ($LASTEXITCODE -ne 0) {
        throw 'nvdiffrast 编译安装失败'
    }
} finally {
    Pop-Location
}
