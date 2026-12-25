$ErrorActionPreference='Stop'
$cpu=Get-CimInstance Win32_Processor
$env:SW_CORES=($cpu | Measure-Object -Sum NumberOfCores).Sum
@(
  "CPU=" + (($cpu | ForEach-Object {$_.Name.Trim()}) -join ',')
  "Cores=$env:SW_CORES"
  "Sockets=$(@($cpu).Count)"
  "Threads=$(($cpu | Measure-Object -Sum NumberOfLogicalProcessors).Sum)"
  "RAM=$((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory)"
  "OS=$((Get-CimInstance Win32_OperatingSystem).Caption)"
  "GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
  "GCC=$((g++ --version | Select-Object -First 1))"
  "MPI=$((mpiexec -version | Select-Object -First 1))"
  "CUDA=$((nvcc --version | Select-String 'release'))"
  "CPUFlags=-std=c++17 -O3 -march=native -fopenmp -Wall -Wextra"
  "GPUFlags=-std=c++17 -O3 -arch=sm_89 -lineinfo"
  "HostCompiler=Visual Studio 2022 x64"
  "Runtime=I_MPI_PIN=$env:I_MPI_PIN I_MPI_FABRICS=$env:I_MPI_FABRICS OMP_DYNAMIC=$env:OMP_DYNAMIC OMP_WAIT_POLICY=$env:OMP_WAIT_POLICY GOMP_SPINCOUNT=$env:GOMP_SPINCOUNT"
  "Date=$(Get-Date -Format o)"
) | Set-Content -Encoding UTF8 logs/hardware.txt
