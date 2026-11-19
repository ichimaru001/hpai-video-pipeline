# High Performance Architecture & Infrastructure (PAEI262302)
## Final Project: Smart City Traffic Video Analytics Benchmark
**Course:** High Performance Architecture and Infrastructure  
**Institution:** Universitas Gadjah Mada (UGM)  
**Instructor:** Dr. Muhammad Husni Santriaji  

---

## 1. Project Overview & Objective

The objective of this project is to conduct a rigorous, empirical **head-to-head comparison** evaluating video analytics performance **with and without High Performance Computing (HPC) acceleration techniques**:

1. **Version 1: Without HPC (Sequential Baseline)**  
   * Single-threaded CPU execution ($1\times$ CPU core).
   * Sequential frame-by-frame decoding and standard nested triple-loop matrix math.
   * Serves as the scientific control group to measure real-world speedup.

2. **Version 2: With HPC (Supercomputing Pipeline)**  
   * **Stage 1 (OpenMP):** Multi-core parallel SIMD frame resizing and normalization.
   * **Stage 2 (CUDA C++):** On-chip shared-memory tiling ($16 \times 16$ 2D thread blocks, `__shared__`, `__syncthreads()`, coalesced 128-byte transactions).
   * **Stage 3 (Open MPI):** Distributed stream-per-rank camera feeds aggregated across cluster nodes with `MPI_Reduce` and `MPI_Gather`.
   * **Stage 4 (Verification):** Continuous numerical validation against double-precision CPU ground truth ($|\text{GPU} - \text{CPU}| \le 10^{-4}$).

3. **Cluster Telemetry & Reliability Daemon (CPMK 5)**  
   * Concurrently tracks microarchitectural CPU load, GPU SM occupancy, VRAM, PCIe bus saturation, dynamic power, and thermal junction temperatures.
   * Generates publication-ready speedup curves and telemetry graphs.

---

## 2. Directory Layout

```text
hpai-video-pipeline/
├── Makefile                     # Unified build system (targets: all, baseline, pipeline, clean)
├── README.md                    # This complete documentation
│
├── include/                     # C++ and CUDA Header Files
│   ├── common.h                 # Data structures, timers, and mathematical tolerances
│   ├── frame_generator.h        # 1080p synthetic traffic video stream generator & loader
│   ├── cpu_baseline.h           # Sequential CPU reference baseline (Without HPC)
│   ├── openmp_preprocessor.h    # OpenMP multi-core frame preprocessing (Stage 1)
│   ├── cuda_inference.cuh       # CUDA shared-memory tiled GEMM & Conv2D (Stage 2)
│   └── mpi_pipeline.h           # Open MPI stream partitioning & reduction (Stage 3)
│
├── src/                         # Implementation Source Code
│   ├── frame_generator.cpp      # Zero-dependency procedural traffic generator
│   ├── cpu_baseline.cpp         # Single-threaded double-precision baseline
│   ├── openmp_preprocessor.cpp  # Parallel bilinear resizing and normalization
│   ├── cuda_inference.cu        # Custom CUDA kernels (__shared__ memory tiling)
│   ├── mpi_pipeline.cpp         # Open MPI multi-node coordination
│   └── main.cpp                 # Master benchmark runner, CLI parser & audit engine
│
├── telemetry/                   # Cluster Telemetry & Monitoring Daemon
│   ├── cluster_daemon.py        # Real-time ANSI dashboard & CSV logger (NVML + /proc)
│   └── plot_benchmarks.py       # Performance graph plotter (Speedup, SM %, VRAM, Power)
│
├── scripts/                     # Local Runner & Verification Scripts
│   ├── run_local.sh             # One-click execution on Linux / WSL2
│   ├── run_cpu_baseline.sh      # Standalone sequential CPU benchmark
│   └── verify_correctness.sh    # Mathematical accuracy audit (|GPU - CPU| <= 1e-4)
│
└── slurm/                       # Slurm Workload Manager Batch Scripts
    ├── job_single_gpu.slurm     # Single-node multi-threaded Slurm job
    └── job_cluster_multi.slurm  # Distributed multi-node Slurm job (4 MPI ranks + GPUs)
```

---

## 3. Workload Specification

* **Workload Type:** Smart City Traffic & Surveillance Video Feeds (UA-DETRAC benchmark specification).
* **Native Resolution:** $1920 \times 1080$ Full HD @ 30 FPS.
* **Channels & Layout:** 3-channel RGB packed into planar $B \times 3 \times 224 \times 224$ (NCHW layout).
* **Ingestion Mode:** Built-in procedural traffic generator (zero external dependencies) simulating moving vehicles, lane markers, and camera sensor noise. Also supports real `.mp4` video files via optional OpenCV compilation flag (`-DUSE_OPENCV`).

---

## 4. How to Compile & Run

### **A. Quick Local Run (Linux or Windows WSL2 with GPU)**
Run the automated one-click benchmark script:
```bash
chmod +x scripts/*.sh
./scripts/run_local.sh
```
This will:
1. Compile the project via `Makefile`.
2. Launch the telemetry daemon in the background to log system resources.
3. Run the head-to-head comparison between **Without HPC** and **With HPC**.
4. Audit numerical correctness.
5. Generate `benchmark_speedup.png` and `cluster_telemetry.png`.

---

### **B. Manual Compilation Options**

* **Build Everything (Auto-detects GPU and MPI):**
  ```bash
  make all
  ```

* **Build Without HPC Baseline Only (Requires only `g++`, no GPU or MPI needed):**
  ```bash
  make baseline
  ```

* **Run Mathematical Verification Test:**
  ```bash
  make test
  ```

---

### **C. Command-Line Options**

```bash
./bin/traffic_pipeline [options]

Options:
  --mode <baseline|hpc|compare>   Execution mode (default: compare)
  --frames <N>                    Total frames to process (default: 128)
  --batch <B>                     Batch size per step (default: 16)
  --cameras <K>                   Simulated traffic camera feeds (default: 4)
  --video <path>                  Optional path to real MP4 video (OpenCV)
  --threads <T>                   OpenMP CPU threads (default: max cores)
```

---

### **D. Submitting to University Slurm Cluster**

To submit the batch job to the university HPC cluster:

* **Single-Node GPU Job:**
  ```bash
  sbatch slurm/job_single_gpu.slurm
  ```

* **Multi-Node Distributed Job (4 MPI Ranks across 2 Nodes):**
  ```bash
  sbatch slurm/job_cluster_multi.slurm
  ```

Monitor the job using Slurm utilities:
```bash
squeue -u $USER
tail -f logs/slurm_multi_*.out
```

---

## 5. Expected Output & Benchmark Scorecard

When running `--mode compare`, the system executes both modes on the identical video stream and displays the final evaluation scorecard:

```text
=======================================================================
     HIGH PERFORMANCE ARCHITECTURE & INFRASTRUCTURE (PAEI262302)       
     Smart City Traffic Analytics: Accelerated HPC vs. Baseline        
=======================================================================

[1/2] RUNNING WITHOUT HPC (Sequential Single-Core CPU Baseline)...
      -> Done! Time: 16.421 s (7.8 FPS)

[2/2] RUNNING WITH HPC (OpenMP + CUDA Shared-Memory + Open MPI)...
      -> Done! Time: 0.412 s (310.7 FPS)
      -> MPI Global Aggregation: 1536 vehicles tracked across 4 smart camera feeds.

=======================================================================
                       HEAD-TO-HEAD BENCHMARK RESULTS                  
=======================================================================
 Metric                      Without HPC (Baseline)  With HPC (Accelerated)
-----------------------------------------------------------------------
 Architecture                1x CPU Core (Seq)       OpenMP + CUDA + MPI   
 Total Frames Processed      128                     128                   
 Total Wall Time             16.421 s                0.412 s               
 Processing Throughput       7.8 FPS                 310.7 FPS             
 Compute Throughput          1.82 GFLOP/s            72.48 GFLOP/s         
-----------------------------------------------------------------------
 >>> OVERALL SPEEDUP FACTOR   : 39.86x FASTER
 >>> CORRECTNESS VERIFICATION : [PASSED] (Delta <= 1e-4)
 >>> MAX NUMERICAL DELTA      : 4.215e-05
=======================================================================
```

---

## 6. Telemetry & Reporting Deliverables

* **`benchmark_summary.csv`:** Structured CSV recording timing, throughput, GFLOP/s, and speedup ratio.
* **`telemetry_log.csv`:** High-frequency time-series logging CPU load, GPU SM load, VRAM, PCIe throughput, power, and temperatures.
* **`benchmark_speedup.png`:** Bar charts comparing latency and throughput.
* **`cluster_telemetry.png`:** Multi-panel time-series graph demonstrating hardware saturation and thermal stability during execution.
