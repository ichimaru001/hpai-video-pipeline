# =============================================================================
# Makefile - HPAI Smart City Traffic Video Analytics Benchmark
# PAEI262302 High Performance Architecture & Infrastructure (UGM)
# =============================================================================

CXX      ?= g++
MPICXX   ?= mpicxx
NVCC     ?= nvcc

CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp -Iinclude
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_70 -Iinclude --compiler-options '-fPIC -fopenmp'

# Detect compiler toolchains & libraries
HAS_NVCC   := $(shell which $(NVCC) 2>/dev/null)
HAS_MPICXX := $(shell which $(MPICXX) 2>/dev/null)
HAS_OPENCV := $(shell pkg-config --exists opencv4 2>/dev/null && echo 1)

ifeq ($(HAS_OPENCV),1)
CV_CFLAGS := -DUSE_OPENCV $(shell pkg-config --cflags opencv4)
CV_LIBS   := $(shell pkg-config --libs opencv4)
CXXFLAGS  += $(CV_CFLAGS)
else
CV_LIBS   :=
endif

BIN_DIR := bin
OBJ_DIR := obj

# Core Source Files
SRCS_CPP := src/frame_generator.cpp src/cpu_baseline.cpp src/openmp_preprocessor.cpp src/mpi_pipeline.cpp src/main.cpp
SRCS_CU  := src/cuda_inference.cu

OBJS_CPP := $(patsubst src/%.cpp, $(OBJ_DIR)/%.o, $(SRCS_CPP))
OBJS_CU  := $(patsubst src/%.cu, $(OBJ_DIR)/%.cu.o, $(SRCS_CU))

TARGET := $(BIN_DIR)/traffic_pipeline

.PHONY: all baseline pipeline clean test help

all:
ifneq ($(strip $(HAS_NVCC)),)
ifneq ($(strip $(HAS_MPICXX)),)
	@echo ">>> Detected NVCC and MPICXX. Building Full HPC Pipeline (OpenMP + CUDA + MPI)..."
	@$(MAKE) pipeline
else
	@echo ">>> Detected NVCC, but MPICXX not found. Building with NVCC + G++ (Single-node)..."
	@$(MAKE) pipeline MPICXX=$(CXX)
endif
else
	@echo ">>> NVCC not found. Building Baseline & CPU Emulation mode..."
	@$(MAKE) baseline
endif

# Target: Standalone Sequential CPU Baseline (Zero external dependencies)
baseline: $(BIN_DIR) $(OBJ_DIR)
	@echo ">>> Compiling Baseline Runner with $(CXX)..."
	$(CXX) $(CXXFLAGS) -o $(BIN_DIR)/traffic_pipeline \
		src/frame_generator.cpp \
		src/cpu_baseline.cpp \
		src/openmp_preprocessor.cpp \
		src/mpi_pipeline.cpp \
		-x c++ src/cuda_inference.cu -x none \
		src/main.cpp $(CV_LIBS)

# Target: Full Accelerated Supercomputing Pipeline
pipeline: $(BIN_DIR) $(OBJ_DIR) $(OBJS_CPP) $(OBJS_CU)
	@echo ">>> Linking Full Supercomputing Executable with $(MPICXX)..."
	$(MPICXX) -fopenmp -o $(TARGET) $(OBJS_CPP) $(OBJS_CU) $(CV_LIBS) -lcudart -L/usr/local/cuda/lib64

$(OBJ_DIR)/%.o: src/%.cpp | $(OBJ_DIR)
	@echo "  [CXX] $<"
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI -c $< -o $@

$(OBJ_DIR)/%.cu.o: src/%.cu | $(OBJ_DIR)
	@echo "  [NVCC] $<"
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

clean:
	@echo ">>> Cleaning build artifacts and logs..."
	@rm -rf $(OBJ_DIR) $(BIN_DIR) benchmark_summary.csv telemetry_log.csv *.png logs/*.out logs/*.err

test: all
	@echo ">>> Running Stage 4 Correctness Verification Test..."
	$(TARGET) --mode compare --frames 16 --batch 4

help:
	@echo "HPAI Project Build Options:"
	@echo "  make all       - Automatically builds the best supported target"
	@echo "  make baseline  - Builds sequential CPU & OpenMP runner using plain g++ (no GPU required)"
	@echo "  make pipeline  - Builds full OpenMP + CUDA + Open MPI pipeline"
	@echo "  make test      - Executes mathematical verification (delta <= 1e-4)"
	@echo "  make clean     - Removes compiled binaries, object files, and logs"
