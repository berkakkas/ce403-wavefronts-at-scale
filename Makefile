CXX ?= g++
MPICXX ?= mpicxx
NVCC ?= nvcc
ARCH ?= sm_89
PYTHON ?= python3
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra
CUDAFLAGS ?= -std=c++17 -O3 -arch=$(ARCH) -lineinfo
.PHONY: all check bench report
all: bin/cpu bin/dist bin/gpu

bin:
	mkdir -p bin logs report
bin/cpu: src/cpu.cpp src/cpu.hpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/dist: src/dist.cpp src/cpu.hpp src/common.hpp | bin
	$(MPICXX) $(CXXFLAGS) $< -o $@
bin/gpu: src/gpu.cu src/common.hpp | bin
	$(NVCC) $(CUDAFLAGS) $< -o $@
check: all
	$(PYTHON) scripts/check.py
bench: check
	bash run_all.sh --built
report:
	$(PYTHON) scripts/report.py
