param(
    [string]$Blender = 'D:\Blender\blender.exe',
    [string]$Config = 'configs/pipeline_smoke.json',
    [string]$Dataset = 'data/sphere_smoke_v1',
    [string]$Run = 'outputs/pipeline_smoke',
    [int]$GeometrySteps = 600,
    [int]$MaterialSteps = 600,
    [int]$Points = 1024
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Push-Location $projectRoot
try {
    . (Join-Path $PSScriptRoot 'activate.ps1')
    $python = Join-Path $projectRoot '.venv/Scripts/python.exe'
    $manifest = Join-Path $Dataset 'manifest.json'
    $rawManifest = Join-Path $Dataset 'raw_manifest.json'

    # Reuse prepared data instead of asking Blender to render it again.
    if (-not (Test-Path -LiteralPath $manifest) -and -not (Test-Path -LiteralPath $rawManifest)) {
        if (-not (Test-Path -LiteralPath $Blender)) { throw 'Blender executable not found; use -Blender' }
        & $Blender --background --python-exit-code 1 --python scripts/blender_export.py -- --config $Config --output $Dataset
        if ($LASTEXITCODE -ne 0) { throw 'Blender export failed' }
    }
    $sourceManifest = if (Test-Path -LiteralPath $manifest) { $manifest } else { $rawManifest }
    $existing = Get-Content -LiteralPath $sourceManifest -Raw -Encoding utf8 | ConvertFrom-Json
    $requested = Get-Content $Config -Raw -Encoding utf8 | ConvertFrom-Json
    if (($existing.generator.config | ConvertTo-Json -Depth 30 -Compress) -ne ($requested | ConvertTo-Json -Depth 30 -Compress)) {
        throw 'Config differs from existing immutable dataset; choose a new -Dataset directory'
    }
    & $python scripts/prepare_dataset.py --dataset $Dataset
    if ($LASTEXITCODE -ne 0) { throw 'Dataset conversion/validation failed' }

    $resume = @()
    if (Test-Path (Join-Path $Run 'geometry/checkpoint.pt')) {
        $resume = @('--resume')
    }
    & $python scripts/pipeline.py geometry --dataset $Dataset --run $Run --steps $GeometrySteps --points $Points @resume
    if ($LASTEXITCODE -ne 0) { throw 'Geometry stage failed' }

    $resume = @()
    if (Test-Path (Join-Path $Run 'materials/checkpoint.pt')) {
        $resume = @('--resume')
    }
    & $python scripts/pipeline.py materials --dataset $Dataset --run $Run --steps $MaterialSteps @resume
    if ($LASTEXITCODE -ne 0) { throw 'Material stage failed' }

    & $python scripts/pipeline.py evaluate --dataset $Dataset --run $Run
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
    & $python scripts/view_asset.py --dataset $Dataset --asset (Join-Path $Run 'asset') --output (Join-Path $Run 'viewer/default.png')
    if ($LASTEXITCODE -ne 0) { throw 'Asset reload/render failed' }
    Write-Host 'PIPELINE_PASS'
}
finally {
    Pop-Location
}
