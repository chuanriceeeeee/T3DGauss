[CmdletBinding()]
param(
    [string]$RunRoot = 'outputs/reproduce_256',
    [ValidateRange(1, 2147483647)]
    [int]$MaterialSteps = 3200,
    [switch]$RebuildGeometry
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Pipeline {
    param([string[]]$Arguments)

    & python scripts/pipeline.py @Arguments --dataset $dataset
    if ($LASTEXITCODE -ne 0) { throw "Pipeline step failed: $($Arguments -join ' ')" }
}

Push-Location $projectRoot
try {
    if (Test-Path -LiteralPath $RunRoot) {
        throw "Run directory already exists. Choose a new -RunRoot: $RunRoot"
    }

    $dataset = 'data/still_life_256_v1'
    $baseline = Join-Path $RunRoot 'still_life_256_main_v3'
    if ($RebuildGeometry) {
        Invoke-Pipeline -Arguments @('geometry', '--run', $baseline, '--points', '6144', '--steps', '2000')
        $geometry = Join-Path $baseline 'geometry'
    }
    else {
        $geometry = 'records/final/2026-12-06/geometry'
    }

    $cases = @(
        @{ Name = 'still_life_256_main_v3'; Options = @() }
        @{ Name = 'still_life_256_single_light'; Options = @('--single-light') }
        @{ Name = 'still_life_256_fix_r05'; Options = @('--fix-roughness', '0.5') }
    )
    foreach ($case in $cases) {
        $run = Join-Path $RunRoot $case.Name
        if (-not ($RebuildGeometry -and $run -eq $baseline)) {
            New-Item -ItemType Directory -Path $run | Out-Null
            Copy-Item -LiteralPath $geometry -Destination (Join-Path $run 'geometry') -Recurse
        }
        $materialArgs = @('materials', '--run', $run, '--steps', "$MaterialSteps", '--smooth', '0') + $case.Options
        Invoke-Pipeline -Arguments $materialArgs
        Invoke-Pipeline -Arguments @('evaluate', '--run', $run)
    }

    if ($MaterialSteps -eq 3200) {
        & python scripts/audit_ablation_runs.py --runs-dir $RunRoot --output (Join-Path $RunRoot 'audit')
        if ($LASTEXITCODE -ne 0) { throw 'Ablation audit failed.' }
    }
    Write-Host "ABLATION_REPRO_PASS: $RunRoot"
}
finally {
    Pop-Location
}
