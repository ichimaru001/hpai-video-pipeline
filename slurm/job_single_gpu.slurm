#!/usr/bin/env bash
#SBATCH --job-name=hpai-single-gpu
#SBATCH --output=logs/slurm_single_%j.out
#SBATCH --error=logs/slurm_single_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --mem=16G

# =============================================================================
# Slurm Job Script: Single-Node Accelerated Benchmark
# PAEI262302 High Performance Architecture & Infrastructure (UGM)
# =============================================================================

echo "======================================================================="
echo " Starting Slurm Job: $SLURM_JOB_NAME (ID: $SLURM_JOB_ID)"
echo " Running on Host   : $(hostname)"
echo " Allocated Nodes   : $SLURM_JOB_NODELIST"
echo " Start Time        : $(date)"
echo "======================================================================="

# 1. Environment & Module Setup (Standard Cluster Modules)
module purge 2>/dev/null || true
module load gcc/11.2.0 cuda/11.8 openmpi/4.1.4 2>/dev/null || true

# Set OpenMP thread affinity
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs

# 2. Launch Cluster Telemetry Daemon in Background
echo "[Slurm Step 1] Spawning cluster telemetry daemon..."
python3 telemetry/cluster_daemon.py logs/telemetry_${SLURM_JOB_ID}.csv &
DAEMON_PID=$!

# Ensure daemon is killed when job exits
trap "kill -9 $DAEMON_PID 2>/dev/null || true" EXIT

sleep 2

# 3. Compile Pipeline
make clean
make all -j$SLURM_CPUS_PER_TASK

# 4. Execute Benchmark
echo "[Slurm Step 2] Executing Head-to-Head Comparison..."
./bin/traffic_pipeline --mode compare --frames 256 --batch 32 --cameras 4

# Stop telemetry daemon
kill -SIGTERM $DAEMON_PID 2>/dev/null || true
wait $DAEMON_PID 2>/dev/null || true

# 5. Generate Report Plots
python3 telemetry/plot_benchmarks.py || true

echo "======================================================================="
echo " Job $SLURM_JOB_ID Finished Successfully at $(date)"
echo "======================================================================="
