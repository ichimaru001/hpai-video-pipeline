#!/usr/bin/env python3
"""
plot_trend.py - Plots CPU vs GPU/HPC Execution Time & Speedup Trend
across 2, 3, 4, and 5 minute video chunks.
"""
import os
import sys
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "results/chunk_trend/trend_summary.csv"
OUT_PNG = sys.argv[2] if len(sys.argv) > 2 else "results/chunk_trend/duration_trend.png"

if not os.path.exists(CSV_PATH):
    print(f"[Error] Trend CSV not found: {CSV_PATH}")
    sys.exit(1)

chunks, frames_list, cpu_sec, hpc_sec, cpu_fps, hpc_fps, speedups = [], [], [], [], [], [], []
with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        chunks.append(int(row["ChunkMinutes"]))
        frames_list.append(int(row["Frames"]))
        cpu_sec.append(float(row["CPU_TimeSec"]))
        hpc_sec.append(float(row["HPC_TimeSec"]))
        cpu_fps.append(float(row["CPU_FPS"]))
        hpc_fps.append(float(row["HPC_FPS"]))
        speedups.append(float(row["Speedup"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
fig.suptitle("HPAI Smart City Video Analytics: 2–5 Minute Chunk Scaling Trend (CPU vs. RTX 5080 CUDA)",
             fontsize=12.5, fontweight="bold", y=0.98)

# Left Panel: Execution Time Trend
ax1.plot(chunks, cpu_sec, marker="o", linewidth=2.2, markersize=7, color="#6B7280", label="Without HPC (1-Core CPU)")
ax1.plot(chunks, hpc_sec, marker="s", linewidth=2.2, markersize=7, color="#1D4ED8", label="With HPC (OpenMP + RTX 5080 CUDA)")
for x, y_c, y_h in zip(chunks, cpu_sec, hpc_sec):
    ax1.annotate(f"{y_c:.1f}s", (x, y_c), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#374151")
    ax1.annotate(f"{y_h:.1f}s", (x, y_h), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")

ax1.set_xticks(chunks)
ax1.set_xticklabels([f"{c} min\n({fr:,} fr)" for c, fr in zip(chunks, frames_list)], fontsize=8.5)
ax1.set_ylabel("Execution Time (Seconds) — Lower is better", fontsize=9.5, fontweight="bold")
ax1.set_title("Execution Duration Trend (2–5 Min Video Chunks)", fontsize=10.5, fontweight="bold", pad=12)
ax1.set_ylim(0, max(cpu_sec) * 1.22)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper left", fontsize=8.5)

# Right Panel: Throughput & Speedup Trend
x_pos = range(len(chunks))
w = 0.36
b1 = ax2.bar([p - w/2 for p in x_pos], cpu_fps, width=w, color="#6B7280", edgecolor="black", label="CPU FPS")
b2 = ax2.bar([p + w/2 for p in x_pos], hpc_fps, width=w, color="#1D4ED8", edgecolor="black", label="HPC CUDA FPS")
ax2.axhline(60.0, color="#D97706", linestyle="--", linewidth=1.4, label="Live 60 FPS Barrier")

for bar in b1:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#374151")
for bar, sp in zip(b2, speedups):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, f"{bar.get_height():.1f}\n({sp:.2f}x)", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E3A8A")

ax2.set_xticks(list(x_pos))
ax2.set_xticklabels([f"{c} min" for c in chunks], fontsize=9)
ax2.set_ylabel("Throughput (FPS) — Higher is better", fontsize=9.5, fontweight="bold")
ax2.set_title("Throughput & Speedup Stability Across Video Lengths", fontsize=10.5, fontweight="bold", pad=12)
ax2.set_ylim(0, max(hpc_fps) * 1.28)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.legend(loc="upper right", fontsize=8.2)

plt.tight_layout(rect=[0, 0, 1, 0.94])
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
plt.savefig(OUT_PNG, dpi=300)
print(f"[Plotter] Saved duration trend figure -> {OUT_PNG}")
