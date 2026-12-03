#!/usr/bin/env bash
set -e

mkdir -p results/chunk_trend
TREND_CSV="results/chunk_trend/trend_summary.csv"
echo "ChunkMinutes,Frames,CPU_TimeSec,HPC_TimeSec,CPU_FPS,HPC_FPS,Speedup" > "$TREND_CSV"

for m in 2 3 4 5; do
    VIDEO="chunks/cam1_${m}min.mp4"
    echo "================================================================"
    echo "  RUNNING BENCHMARK FOR ${m}-MINUTE VIDEO CHUNK: $VIDEO"
    echo "================================================================"

    ./bin/traffic_pipeline --mode compare --video "$VIDEO" --frames all --batch 32

    mkdir -p "results/chunk_trend/${m}min"
    cp benchmark_summary.csv "results/chunk_trend/${m}min/benchmark_summary.csv"

    # Extract metrics from benchmark_summary.csv into trend_summary.csv
    python3 - <<PYEOF
import csv
with open("benchmark_summary.csv") as f:
    rows = {r["Mode"]: r for r in csv.DictReader(f)}
c = rows["Without_HPC"]
h = rows["With_HPC"]
with open("$TREND_CSV", "a") as out:
    out.write(f"${m},{c['Frames']},{c['TotalTimeSec']},{h['TotalTimeSec']},{c['FPS']},{h['FPS']},{h['Speedup']}\n")
PYEOF
done

python3 telemetry/plot_trend.py "$TREND_CSV" "results/chunk_trend/duration_trend.png"
echo ">>> All 2, 3, 4, and 5-minute benchmarks complete! See results/chunk_trend/duration_trend.png"
