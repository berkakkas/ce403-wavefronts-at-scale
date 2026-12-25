# CE-403 · Wavefronts at Scale

Project ID **5** uses seed 5017 and scores (+3, −3, −6). The extension is **D2, MPI + OpenMP**. The checked-in results were collected on a single Windows laptop. All alignment programs use C++17 or CUDA C++. Python drives tests, measurements, trace extraction and report generation.

- [Report with the AI-use appendix](report/CE403-ID5.pdf)
- [Defense guide and short demo](DEFENSE.md)
- [Per-configuration medians](logs/medians.csv) and [machine information](logs/hardware.txt)

## Using the existing Windows workspace

The portable tools are in `.tools`. They and the compiled binaries are excluded from Git and the source archive. Start PowerShell in the project directory. The following examples run the same rectangular public case in all eight modes.

```powershell
. .\env.ps1
$env:OMP_NUM_THREADS = '4'
.\bin\cpu.exe seq 2000 3000 0
.\bin\cpu.exe diag 2000 3000 0
.\bin\cpu.exe tiled 2000 3000 0 64
mpiexec -n 3 bin\dist.exe mpi 2000 3000 0 64 256
mpiexec -n 3 bin\dist.exe hybrid 2000 3000 0 64 256
.\bin\gpu.exe naive 2000 3000 0
.\bin\gpu.exe tiled 2000 3000 0 128
.\bin\gpu.exe optimized 2000 3000 0 256
mpiexec -n 2 bin\dist.exe pingpong
```

All eight alignment calls should give `best=24 i=1994 j=2135 checksum=6187447` followed by `time=<seconds>`. Only rank zero prints for MPI. Ping-pong is a separate microbenchmark with CSV output.

Arguments are `MODE N M [ID [T [B]]]`. Defaults are ID 5, tile side T = 64 and block height B = 256. CUDA tiles support T from 1 to 256, with a whole number of warps per block. The pure MPI mode ignores T. OpenMP uses `OMP_NUM_THREADS`. Set `SW_METRICS=1` to send peak process KiB and the size of live GPU allocations to stderr. The CPU timer can round very small test cases down to zero. Only nonzero timings enter the benchmark tables.

## Rebuilding on Windows

Use 64-bit Windows, MSYS2 UCRT64 g++ on PATH, Visual Studio 2022 C++ tools, an NVIDIA driver and Chrome or Edge. The default host compiler path is for the Community edition. Set `VCVARS` to another vcvars64.bat path if needed. The GPU target is sm_89 for the RTX 4060 Laptop GPU. The setup script downloads Python, Intel MPI, CUDA 12.9 and optional Nsight Systems inside the project. The SDK helper supplies headers and libraries when Visual Studio lacks a Windows SDK.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithProfiler
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\sdk.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all.ps1 -Step build
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all.ps1 -Step check
```

For a complete repeat run, use the command below in a fresh clone or copy. It replaces local logs and regenerates the PDF. It includes five runs of every large case and ten CUDA profile captures. Allow several minutes.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all.ps1
```

Individual stages are `build`, `check`, `bench`, `trace`, `extra` and `report`, in that order. The last stage can run from the committed logs alone. The text interprets the original hardware and results. Review the discussion and machine-specific labels if rerunning on another machine. Intel MPI Hydra and Nsight need an ASCII path on this installation. The scripts use the Windows short path. If short paths are unavailable, use an ASCII directory such as C:\work\ce403.

## Linux lab build

The Makefile expects GNU C++, OpenMP, a matching MPI compiler and launcher, CUDA NVCC, Python 3.10+, Nsight Systems and Chromium for the PDF. These commands are provided for the lab. The recorded run used Windows.

```sh
make -j3 ARCH=sm_89
export OMP_NUM_THREADS=4
bin/cpu tiled 8192 8192 5 256
mpiexec -n 4 bin/dist mpi 8192 8192 5 64 16
mpiexec -n 1 bin/dist hybrid 8192 8192 5 256 8192
bin/gpu optimized 8192 8192 5 256
make check
make bench
```

Set ARCH to match the target GPU. Use a fresh build when changing architectures. `bash run_all.sh` also executes the whole suite. Set `SW_CORES` to the available physical core budget if scheduled on a subset. Give a hybrid MPI rank enough cores for its team through the launcher's binding options. The Windows measurements allowed OS scheduling and used the shared-memory MPI transport. Multi-node MPI requires an appropriate network transport and placement.

## Reproducing the numbers

| Files under logs/ | Meaning |
|---|---|
| test_cpu.csv, test_dist.csv, test_gpu.csv | Reference checks, including all four published ID 0 cases |
| cpu.csv | Five sequential trials, OpenMP tile and thread sweeps, checksum wraparound stress case |
| ping.csv | Warmed two-rank round trips and one-way times from 1 byte to 16 MiB |
| dist.csv | Coarse block sweep, strong and weak scaling and hybrid measurements |
| gpu.csv | Naive, tiled and optimized CUDA at the smaller size |
| extra.csv, large.csv | Finer block sweep, tuned hybrid, all large runs and matched GPU tile controls |
| nsys*.csv | Per-kernel records and summaries for five Nsight runs at each size |
| medians.csv, model.csv, model.json | Derived from the raw observations by scripts/report.py |

Windows reports maximum working set per process, with a maximum reduction across MPI ranks. GPU bytes are the sum of concurrently allocated program buffers. Runtime context memory is excluded from that count. `bin/` holds local Nsight binary traces and SQLite exports. The repository retains the extracted kernel timestamps, widths, resource usage and calculated spans. The PDF is also available as self-contained HTML with inline SVG graphs.

The code, scripts, report and logs are local. Repository sharing, course checkpoints and the live defense are separate actions. The local Git commits reflect the actual work session.
