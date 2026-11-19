#!/usr/bin/env bash
# =============================================================================
# run_cpu_baseline.sh - Standalone Sequential CPU Execution (Without HPC)
# Evaluates single-core baseline latency and throughput.
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$ROOT_DIR"

echo "======================================================================="
echo "   Running Standalone Sequential CPU Baseline (Without HPC)"
echo "======================================================================="

make baseline -j$(nproc 2>/dev/null || echo 4)
./bin/traffic_pipeline --mode baseline --frames 64 --batch 16
