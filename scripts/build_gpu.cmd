@echo off
setlocal
if not defined VCVARS set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul
if errorlevel 1 exit /b 1
set "CUDA_PATH=%CD%\.tools\cuda"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not exist ".tools\sdk\c\Include\10.0.26100.0\ucrt\corecrt.h" goto compile
set "KIT=%CD%\.tools\sdk\c"
set "KITINC=%KIT%\Include\10.0.26100.0"
set "INCLUDE=%INCLUDE%;%KITINC%\ucrt;%KITINC%\shared;%KITINC%\um;%KITINC%\winrt"
set "LIB=%LIB%;%KIT%\ucrt\x64;%KIT%\um\x64"
:compile
nvcc --use-local-env -std=c++17 -O3 -arch=sm_89 -lineinfo src/gpu.cu -o bin/gpu.exe -lpsapi
exit /b %errorlevel%
