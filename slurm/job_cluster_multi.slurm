#!/usr/bin/env bash
#SBATCH --job-name=hpai-traffic-multi
#SBATCH --output=logs/slurm_multi_%j.out
#SBATCH --error=logs/slurm_multi_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00
#SBATCH --mem=32G

# =============================================================================
# Slurm Job Script: Multi-Node Distributed Benchmark (Open MPI + CUDA + OpenMP)
# PAEI262302 High Performance Architecture & Infrastructure (UGM)
# =============================================================================

echo "======================================================================="
echo " Starting Distributed Cluster Benchmark: $SLURM_JOB_NAME"
echo " Slurm Job ID     : $SLURM_JOB_ID"
echo " Allocated Nodes  : $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo " Total MPI Tasks  : $SLURM_NTASKS"
echo " CPUs per Task    : $SLURM_CPUS_PER_TASK"
echo " Start Timestamp  : $(date)"
echo "======================================================================="

# 1. Module Management
module purge 2>/dev/null || true
module load gcc/11.2.0 cuda/11.8 openmpi/4.1.4 2>/dev/null || true

# 2. OpenMP Thread Affinity
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

mkdir -p logs

# 3. Launch Cluster Telemetry Daemon on Head Node
echo "[Slurm Step 1] Spawning cluster telemetry daemon..."
python3 telemetry/cluster_daemon.py logs/telemetry_multi_${SLURM_JOB_ID}.csv &
DAEMON_PID=$!
trap "kill -9 $DAEMON_PID 2>/dev/null || true" EXIT

sleep 2

# 4. Compile Pipeline
make clean
make all -j$SLURM_CPUS_PER_TASK

# 5. Distributed Execution via srun / mpirun
echo "[Slurm Step 2] Launching Distributed Multi-Camera Pipeline via srun..."
srun --mpi=pmix ./bin/traffic_pipeline \
    --mode compare \
    --frames 512 \
    --batch 32 \
    --cameras 4

# Stop telemetry daemon
kill -SIGTERM $DAEMON_PID 2>/dev/null || true
wait $DAEMON_PID 2>/dev/null || true

# 6. Auto-generate visual graphs
python3 telemetry/plot_benchmarks.py || true

echo "======================================================================="
echo " Distributed Cluster Benchmark Completed Successfully at $(date)"
echo " Check logs/slurm_multi_${SLURM_JOB_ID}.out for full execution details."
echo "======================================================================="
