#!/usr/bin/env bash
# =============================================================================
# run_local.sh - Local One-Click Execution & Benchmarking Script
# Runs on Linux or WSL2 (Ubuntu) with NVIDIA GPU
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$ROOT_DIR"

echo "======================================================================="
echo "   HPAI Smart City Traffic Pipeline: Local Execution & Benchmark"
echo "======================================================================="

# 1. Compile the project
echo "[1/4] Compiling project via Makefile..."
make clean
make all -j$(nproc 2>/dev/null || echo 4)

# 2. Launch background telemetry daemon
echo "[2/4] Launching background cluster telemetry daemon..."
python3 telemetry/cluster_daemon.py telemetry_log.csv &
DAEMON_PID=$!
trap "kill -9 $DAEMON_PID 2>/dev/null || true" EXIT

sleep 1

# 3. Execute Head-to-Head Comparison Benchmark
echo "[3/4] Executing Head-to-Head Benchmark (Without HPC vs. With HPC)..."
./bin/traffic_pipeline --mode compare --frames 128 --batch 16 --cameras 4

# Stop telemetry daemon cleanly
kill -SIGTERM $DAEMON_PID 2>/dev/null || true
wait $DAEMON_PID 2>/dev/null || true

# 4. Generate Performance Plots
echo "[4/4] Auto-generating benchmark & telemetry plots..."
python3 telemetry/plot_benchmarks.py || true

echo "======================================================================="
echo " Benchmark Run Complete!"
echo " • Summary CSV : benchmark_summary.csv"
echo " • Telemetry   : telemetry_log.csv"
echo " • Figures     : benchmark_speedup.png, cluster_telemetry.png"
echo "======================================================================="
