$projectRoot = Split-Path $PSScriptRoot -Parent
$activateScript = Join-Path $projectRoot '.venv/Scripts/Activate.ps1'
if (-not (Test-Path -LiteralPath $activateScript -PathType Leaf)) {
    throw "找不到项目虚拟环境的激活脚本: $activateScript"
}

$env:UV_CACHE_DIR = Join-Path $projectRoot '.tools/uv-cache'
$env:CUDA_HOME = Join-Path $projectRoot '.tools/cuda-12.8'
$env:CUDA_PATH = $env:CUDA_HOME
$env:TORCH_EXTENSIONS_DIR = Join-Path $projectRoot '.tools/torch-extensions'

if (-not $env:TORCH_CUDA_ARCH_LIST) {
    $env:TORCH_CUDA_ARCH_LIST = '12.0'
}
$env:MAX_JOBS = '2'
$env:PATH = (Join-Path $env:CUDA_HOME 'bin') + ';' + $env:PATH

. $activateScript
Write-Host 'T3DGauss 开发环境已激活。'
