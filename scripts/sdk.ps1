# Portable SDK fallback for Visual Studio installations missing Windows Kits.
$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force .tools\sdk | Out-Null
$v='10.0.26100.3916'
foreach ($pkg in "microsoft.windows.sdk.cpp","microsoft.windows.sdk.cpp.x64") {
    $url="https://api.nuget.org/v3-flatcontainer/$pkg/$v/$pkg.$v.nupkg"
    $file=".tools\$pkg.nupkg"
    curl.exe --fail --silent --show-error --location --retry 3 -o $file $url
    if ($LASTEXITCODE) {throw "Download failed for $pkg"}
    tar.exe -xf $file -C .tools\sdk
    if ($LASTEXITCODE) {throw "Extraction failed for $pkg"}
}
