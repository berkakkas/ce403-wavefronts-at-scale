param([ValidateSet('all','build','check','bench','trace','extra','report')][string]$Step='all')
$ErrorActionPreference='Stop'
. "$PSScriptRoot\env.ps1"
New-Item -ItemType Directory -Force bin,logs,report | Out-Null
function Assert-StageExit([string]$stage) {
    if ($LASTEXITCODE -ne 0) {throw "$stage failed (exit $LASTEXITCODE)"}
}
if ($Step -in 'build','all') {
    g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpu.cpp -o bin/cpu.exe -lpsapi
    Assert-StageExit 'CPU build'
    g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -I.tools/mpi/Library/include src/dist.cpp .tools/mpi/Library/lib/impi.lib -o bin/dist.exe -lpsapi
    Assert-StageExit 'MPI build'
    & .\scripts\build_gpu.cmd
    Assert-StageExit 'CUDA build'
}
if ($Step -in 'check','all') {
    & .\.tools\python\python.exe scripts/check.py
    Assert-StageExit 'Correctness'
}
if ($Step -in 'bench','all') {
    . .\scripts\hardware.ps1
    & .\.tools\python\python.exe scripts/bench.py
    Assert-StageExit 'Measurements'
}
if ($Step -in 'trace','all') {
    & .\.tools\python\python.exe scripts/trace.py
    Assert-StageExit 'Profiling'
}
if ($Step -in 'extra','all') {
    & .\.tools\python\python.exe scripts/extra.py
    Assert-StageExit 'Follow-up measurements'
    & .\.tools\python\python.exe scripts/large.py
    Assert-StageExit 'Large case'
    & .\.tools\python\python.exe scripts/trace.py --large
    Assert-StageExit 'Large profiling'
}
if ($Step -in 'report','all') {
    & .\.tools\python\python.exe scripts/report.py
    Assert-StageExit 'Report'
}
