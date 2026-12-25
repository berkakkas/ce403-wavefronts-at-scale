#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin logs report
export SW_CORES="${SW_CORES:-$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)}"
export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=200000
if [[ "${1:-}" != "--built" ]]; then make check; fi
{
  echo "CPU=$(LC_ALL=C lscpu | sed -n 's/^Model name: *//p' | head -1)"
  echo "Cores=$SW_CORES"
  echo "Threads=$(nproc)"
  echo "Sockets=$(LC_ALL=C lscpu | awk '/^Socket\(s\):/{print $2}')"
  echo "RAM=$(awk '/MemTotal:/ {print $2*1024}' /proc/meminfo)"
  echo "GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  echo "OS=$(uname -sr)"
  echo "GCC=$(g++ --version | head -1)"
  echo "MPI=$(mpiexec --version | head -1)"
  echo "CUDA=$(nvcc --version | grep release)"
  echo "CPUFlags=${CXXFLAGS:--std=c++17 -O3 -march=native -fopenmp -Wall -Wextra}"
  echo "GPUFlags=${CUDAFLAGS:--std=c++17 -O3 -arch=${ARCH:-sm_89} -lineinfo}"
  echo "Date=$(date -Iseconds)"
} > logs/hardware.txt
python3 scripts/bench.py
python3 scripts/trace.py
python3 scripts/extra.py
python3 scripts/large.py
python3 scripts/trace.py --large
python3 scripts/report.py
