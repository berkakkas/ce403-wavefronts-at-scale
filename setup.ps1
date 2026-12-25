# Download into this project only. No registry or system PATH changes.
param([switch]$WithProfiler)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force .tools, .tools\mpi, .tools\cuda, .tools\python | Out-Null
function Get-ArchiveFile($url,$file,$hash) {
    if (!(Test-Path -LiteralPath $file) -or ($hash -and (Get-FileHash $file).Hash -ne $hash)) {
        curl.exe -fsSL --retry 3 -o $file $url
        if ($LASTEXITCODE) {throw "Download failed for $url"}
    }
    if ($hash -and (Get-FileHash $file).Hash -ne $hash) {throw "Checksum failed for $file"}
}
function Expand-ToolArchive($file, $dir, $skip) {
    tar.exe -xf $file -C $dir --strip-components $skip
    if ($LASTEXITCODE) {throw "Extraction failed for $file"}
}
Get-ArchiveFile https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip .tools\python.zip ''
Expand-ToolArchive .tools\python.zip .tools\python 0
foreach ($name in 'impi-rt','impi-devel') {
    $index = Invoke-RestMethod "https://pypi.org/pypi/$name/2021.20.0/json"
    $wheel = $index.urls | Where-Object {$_.filename -match 'win_amd64.whl$'} | Select-Object -First 1
    Get-ArchiveFile $wheel.url ".tools\$name.whl" $wheel.digests.sha256
    Expand-ToolArchive ".tools\$name.whl" .tools\mpi 2
}
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$index = Invoke-RestMethod "$base/redistrib_12.9.1.json"
$names = @('cuda_cccl','cuda_cudart','cuda_nvcc')
if ($WithProfiler) {$names += 'nsight_systems'}
foreach ($name in $names) {
    $pkg = $index.$name.'windows-x86_64'
    Get-ArchiveFile "$base/$($pkg.relative_path)" ".tools\$name.zip" $pkg.sha256
    Expand-ToolArchive ".tools\$name.zip" .tools\cuda 1
    Write-Output "Ready $name"
}
