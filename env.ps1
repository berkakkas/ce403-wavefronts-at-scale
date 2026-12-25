$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
# Intel Hydra on Windows may fail to spawn helpers under a Unicode user path.
$base=(New-Object -ComObject Scripting.FileSystemObject).GetFolder($PWD.Path).ShortPath
Set-Location -LiteralPath $base
$env:I_MPI_ROOT="$base\.tools\mpi\Library"
$env:I_MPI_FABRICS="shm"
$env:I_MPI_PIN="0"
$env:OMP_NUM_THREADS="4"
$env:OMP_DYNAMIC="FALSE"
$env:Path="$env:I_MPI_ROOT\bin;$base\.tools\cuda\bin;$base\.tools\python;$base\.tools\cuda\nsight-systems\2025.1.3\target-windows-x64;$env:Path"
$env:PYTHONUTF8='1'
$env:OMP_WAIT_POLICY='ACTIVE'
$env:GOMP_SPINCOUNT='200000'
$env:SW_ROOT=$base
