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
│   ├── plot_benchmarks.py       # Performance graph plotter (Speedup, SM %, VRAM, Power)
│   └── plot_trend.py            # Multi-duration scaling trend plotter (2-5 min chunks)
│
├── scripts/                     # Local Runner & Verification Scripts
│   ├── run_local.sh             # One-click execution on Linux / WSL2
│   ├── run_cpu_baseline.sh      # Standalone sequential CPU benchmark
│   ├── run_chunk_trend.sh       # Automated 2, 3, 4, and 5-minute scaling benchmark
│   └── verify_correctness.sh    # Mathematical accuracy audit (|GPU - CPU| <= 1e-4)
│
├── results/                     # Archived Empirical Benchmarks & Trend Logs
│   ├── archive_62500_frames_22min/ # 62,500-frame baseline vs OpenMP archive
│   └── chunk_trend/             # 2-5 min native RTX 5080 CUDA scaling logs & chart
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
  --frames <N|all>                Total frames to process (default: 128, 'all' for full clip)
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

## 5. Empirical Benchmark Results

### **A. Latest Native RTX 5080 CUDA Scaling Trend (2–5 Minute Video Chunks)**

Compiled with `nvcc 11.5` (`-std=c++14 -arch=sm_70` PTX JIT onto **NVIDIA GeForce RTX 5080 Laptop GPU**, 24 active OpenMP threads), the pipeline was benchmarked across stream-copied `1920x1080 @ 59.94 FPS` clips (`cam1_2min.mp4` through `cam1_5min.mp4`) using `--batch 32` (`./scripts/run_chunk_trend.sh`):

| Video Chunk | Frames | 1-Core CPU Time | RTX 5080 CUDA Time | CPU FPS | GPU FPS | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **2 min** | 7,193 | `145.77 s` | **`47.50 s`** | 49.35 FPS | **151.42 FPS** | **3.07x** |
| **3 min** | 10,790 | `227.15 s` | **`78.53 s`** | 47.50 FPS | **137.39 FPS** | **2.89x** |
| **4 min** | 14,386 | `302.10 s` | **`107.53 s`** | 47.62 FPS | **133.79 FPS** | **2.81x** |
| **5 min** | 17,983 | `376.96 s` | **`132.48 s`** | 47.71 FPS | **135.74 FPS** | **2.85x** |

* **Live Real-Time Barrier (`60 FPS`):** Single-core CPU (`47.5–49.3 FPS`) falls behind `60 FPS` highway camera feeds, whereas native RTX 5080 CUDA + OpenMP sustains **133.8–151.4 FPS** (`2.2–2.5x` faster than real time).
* **Live Presentation Readiness:** The 2-minute clip completes GPU execution in **47.50 s** (`0.00e+00` delta).
* **Verified Hardware Bursts (`cluster_telemetry.png`):** Telemetry captures **4 distinct RTX 5080 GPU bursts** hitting **30–35% SM load**, **`57 °C`** thermal peaks, **`~66–78 W`** dynamic board power (vs. `~11 W` idle), and clean VRAM plateaus (`~2.25–2.38 GB`).

![Duration Scaling Trend](results/chunk_trend/duration_trend.png)
![Latest Cluster Telemetry](cluster_telemetry.png)
![Latest 5-Min Speedup](benchmark_speedup.png)

---

### **B. Archived Sustained Benchmark (62,500 Real-Video Frames, Pre-`nvcc` OpenMP Study)**

Prior to installing `nvcc` in WSL2, a sustained **62,500-frame** evaluation (`17m 23s` of `cam1.mp4`; `777.60 GB` decoded RGB; `10.84 TFLOPs` compare total) was executed in `Host CPU (Emulated CUDA)` mode (`results/archive_62500_frames_22min/`):

* **Without HPC (1x CPU Core):** `1,352.14 s` (`22 min 32 s`) | `46.22 FPS` | `4.01 GFLOP/s`
* **With HPC (24-Thread OpenMP + Emulated CUDA):** `316.16 s` (`5 min 16 s`) | `197.69 FPS` | `17.14 GFLOP/s` (**4.28x speedup**, `0.00e+00` delta)
* **Telemetry Finding:** Host CPU utilization tripled from `~5%` to `~15%` while GPU SM load remained `0%`, diagnosing the missing `nvcc` compiler and motivating the native RTX 5080 CUDA benchmark suite above.

---

## 6. Telemetry & Reporting Deliverables

* **`benchmark_summary.csv` & `results/chunk_trend/trend_summary.csv`:** Structured CSV scorecards recording wall time, FPS, GFLOP/s, speedup ratio, and validation status.
* **`telemetry_log.csv`:** High-frequency time-series telemetry (0.5 s intervals) logging CPU %, GPU SM %, VRAM allocation, temperature (°C), and power draw (Watts).
* **`results/chunk_trend/duration_trend.png`:** Execution duration scaling & FPS stability across `2–5 min` video lengths.
* **`benchmark_speedup.png`:** Bar charts comparing end-to-end latency and throughput.
* **`cluster_telemetry.png`:** Multi-panel microarchitectural telemetry graph demonstrating real RTX 5080 GPU bursts, thermal profile, power envelope, and VRAM stability.
