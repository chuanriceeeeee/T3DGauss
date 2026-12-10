param([string]$Proxy = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$downloadRoot = Join-Path $projectRoot '.tools/cuda-downloads'
$cudaRoot = Join-Path $projectRoot '.tools/cuda-12.8'
New-Item -ItemType Directory -Force $downloadRoot,$cudaRoot | Out-Null
$network = @{}
if ($Proxy) { $network.Proxy = $Proxy }
$manifestUrl = 'https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json'
$manifest = Invoke-RestMethod -Uri $manifestUrl @network
$manifest | ConvertTo-Json -Depth 20 | Set-Content (Join-Path $downloadRoot 'manifest.json') -Encoding utf8
foreach ($component in @('cuda_nvcc','cuda_cudart','cuda_cccl')) {
    $entry = $manifest.$component.'windows-x86_64'
    $archive = Join-Path $downloadRoot ($component + '.zip')
    Invoke-WebRequest -Uri ('https://developer.download.nvidia.com/compute/cuda/redist/' + $entry.relative_path) -OutFile $archive @network
    if ((Get-FileHash $archive -Algorithm SHA256).Hash.ToLower() -ne $entry.sha256) { throw "Checksum mismatch: $component" }
    Expand-Archive -LiteralPath $archive -DestinationPath $downloadRoot -Force
    $folder = Join-Path $downloadRoot ([IO.Path]::GetFileNameWithoutExtension($entry.relative_path))
    Copy-Item (Join-Path $folder '*') -Destination $cudaRoot -Recurse -Force
}
$versions = @{'libcusparse-dev'='12.5.8.93'; 'libcublas-dev'='12.8.4.1'; 'libcusolver-dev'='11.7.3.90'; 'libcurand-dev'='10.3.9.90'}
foreach ($component in $versions.Keys) {
    $metadata = Invoke-RestMethod -Uri ('https://api.anaconda.org/package/nvidia/' + $component) @network
    $basename = 'win-64/' + $component + '-' + $versions[$component] + '-0.conda'
    $entry = $metadata.files | Where-Object { $_.basename -eq $basename } | Select-Object -First 1
    if (-not $entry) { throw "Package unavailable: $basename" }
    $archive = Join-Path $downloadRoot ([IO.Path]::GetFileName($basename))
    Invoke-WebRequest -Uri ('https://conda.anaconda.org/nvidia/' + $basename) -OutFile $archive @network
    if ($entry.sha256) {
        if ((Get-FileHash $archive -Algorithm SHA256).Hash.ToLower() -ne $entry.sha256) { throw "Checksum mismatch: $component" }
    } elseif ($entry.md5) {
        if ((Get-FileHash $archive -Algorithm MD5).Hash.ToLower() -ne $entry.md5) { throw "Checksum mismatch: $component" }
    } else { throw "Missing published checksum: $component" }
    & (Join-Path $projectRoot '.venv/Scripts/python.exe') (Join-Path $PSScriptRoot 'extract_cuda_dev.py') $archive $cudaRoot
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $component" }
}
& (Join-Path $cudaRoot 'bin/nvcc.exe') --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc validation failed' }
