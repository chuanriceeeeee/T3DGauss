# Usage: powershell -ExecutionPolicy Bypass -File scripts/package_submission.ps1
[CmdletBinding()]
param(
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$rootDir = (Get-Item -LiteralPath (Split-Path -Parent $PSScriptRoot)).FullName
if (-not $OutputPath) {
    $OutputPath = Join-Path $rootDir 'T3DGauss_submission.zip'
}
$zipPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
if ([IO.Path]::GetExtension($zipPath) -ine '.zip') {
    throw 'OutputPath must end in .zip'
}

function Copy-SubmissionTree {
    param(
        [string]$RelativePath,
        [string[]]$ExcludeDirectories = @(),
        [string[]]$ExcludeFiles = @()
    )

    $source = Join-Path $rootDir $RelativePath
    $destination = Join-Path $stageProject $RelativePath
    if (-not (Test-Path -LiteralPath $source -PathType Container)) {
        throw "Missing required directory: $source"
    }

    $copyArgs = @($source, $destination, '/E', '/XJ', '/R:1', '/W:1', '/NFL', '/NDL', '/NJH', '/NJS', '/NP')
    $copyArgs += @('/XD', '__pycache__', '.pytest_cache') + $ExcludeDirectories
    $copyArgs += @('/XF', '*.pyc', '*.pyo') + $ExcludeFiles
    # Robocopy uses exit codes 0-7 for successful copies.
    $PSNativeCommandUseErrorActionPreference = $false
    $copyOutput = & robocopy.exe @copyArgs
    if ($LASTEXITCODE -ge 8) {
        throw "Robocopy failed ($LASTEXITCODE) for ${RelativePath}: $($copyOutput -join [Environment]::NewLine)"
    }
}

$stageRoot = Join-Path $rootDir ('.submission_stage_' + [guid]::NewGuid().ToString('N'))
$stageProject = Join-Path $stageRoot 'T3DGauss'
$zipDirectory = Split-Path -Parent $zipPath
New-Item -ItemType Directory -Path $zipDirectory -Force | Out-Null
$tempZip = Join-Path $zipDirectory ('.submission_' + [guid]::NewGuid().ToString('N') + '.zip')

try {
    New-Item -ItemType Directory -Path $stageProject | Out-Null
    foreach ($directory in @('t3dgs', 'scripts', 'configs', 'contracts', 'patches', 'tests', 'docs', 'fixtures', 'records')) {
        Copy-SubmissionTree -RelativePath $directory
    }
    foreach ($name in @('README.md', 'AGENTS.md', 'logs.md', 'requirements-base.txt', 'requirements-windows-repro.txt', 'requirements-windows.lock.txt')) {
        Copy-Item -LiteralPath (Join-Path $rootDir $name) -Destination $stageProject
    }

    # Canonical frame NPZs remain usable without the source Blender EXRs.
    Copy-SubmissionTree -RelativePath 'data' -ExcludeDirectories @('raw')

    $mainRun = 'outputs/still_life_256_main_v3'
    Copy-SubmissionTree -RelativePath $mainRun -ExcludeDirectories @('geometry', 'asset') -ExcludeFiles @('*.pt', '*.npz')
    Copy-SubmissionTree -RelativePath "$mainRun/asset"
    Copy-SubmissionTree -RelativePath 'outputs/viewer' -ExcludeFiles @('*.pt', '*.npz')

    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    # Write portable entry names explicitly for Windows PowerShell 5.1.
    $archive = [IO.Compression.ZipFile]::Open($tempZip, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in (Get-ChildItem -LiteralPath $stageProject -Recurse -File -Force)) {
            $relativePath = $file.FullName.Substring($stageProject.Length + 1).Replace('\', '/')
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, $file.FullName, "T3DGauss/$relativePath", [IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    }
    finally {
        $archive.Dispose()
    }

    $requiredEntries = @(
        'README.md',
        'logs.md',
        'scripts/package_submission.ps1',
        'fixtures/sphere_smoke_v1/dataset/manifest.json',
        'data/still_life_256_v1/manifest.json',
        'records/final/2026-12-06/ablation-summary.json',
        "$mainRun/evaluation/metrics.json",
        "$mainRun/asset/asset.json",
        "$mainRun/asset/gaussians.npz",
        "$mainRun/asset/gaussians.ply"
    )
    $archive = [IO.Compression.ZipFile]::OpenRead($tempZip)
    try {
        foreach ($entry in $requiredEntries) {
            $file = $archive.GetEntry("T3DGauss/$entry")
            if (-not $file -or $file.Length -eq 0) {
                throw "Missing or empty archive entry: $entry"
            }
        }
    }
    finally {
        $archive.Dispose()
    }

    if (Test-Path -LiteralPath $zipPath) {
        [IO.File]::Replace($tempZip, $zipPath, [NullString]::Value)
    }
    else {
        [IO.File]::Move($tempZip, $zipPath)
    }
}
finally {
    if (Test-Path -LiteralPath $tempZip -PathType Leaf) {
        Remove-Item -LiteralPath $tempZip -Force
    }
    if (Test-Path -LiteralPath $stageRoot -PathType Container) {
        $stage = Get-Item -LiteralPath $stageRoot -Force
        if ($stage.FullName -ne $stageRoot -or $stage.Parent.FullName -ne $rootDir -or
            ($stage.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Unsafe submission stage path: $($stage.FullName)"
        }
        Remove-Item -LiteralPath $stage.FullName -Recurse -Force
    }
}

$sizeMiB = [math]::Round((Get-Item -LiteralPath $zipPath).Length / 1MB, 2)
Write-Host "PACKAGE_PASS: $zipPath ($sizeMiB MiB)"
