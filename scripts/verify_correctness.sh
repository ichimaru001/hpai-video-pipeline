#!/usr/bin/env bash
# =============================================================================
# verify_correctness.sh - Stage 4 Mathematical Verification Audit
# Compares GPU activations against double-precision CPU reference (|GPU - CPU| <= 1e-4)
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$ROOT_DIR"

echo "======================================================================="
echo "   Stage 4: Numerical Verification & Correctness Audit"
echo "======================================================================="

make all -j$(nproc 2>/dev/null || echo 4)
./bin/traffic_pipeline --mode compare --frames 16 --batch 4
