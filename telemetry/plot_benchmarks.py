#!/usr/bin/env python3
"""
plot_benchmarks.py - Academic Benchmark & Telemetry Visualization
Generates high-resolution performance plots for the HPAI project report.
"""

import os
import sys
import csv

def generate_plots():
    try:
        import matplotlib
        matplotlib.use("Agg") # Non-interactive headless backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plotter] matplotlib not found. Please install: pip install matplotlib")
        return

    # 1. Plot Benchmark Speedup & Throughput (from benchmark_summary.csv)
    summary_file = "benchmark_summary.csv"
    if os.path.exists(summary_file):
        modes, times, fps_list, gflops_list = [], [], [], []
        speedup = 1.0

        with open(summary_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mode_clean = "Without HPC\n(1x CPU Core)" if "Without" in row["Mode"] else "With HPC\n(OpenMP+CUDA+MPI)"
                modes.append(mode_clean)
                times.append(float(row["TotalTimeSec"]))
                fps_list.append(float(row["FPS"]))
                gflops_list.append(float(row["GFLOPS"]))
                if "With" in row["Mode"]:
                    speedup = float(row["Speedup"])

        # Create 2-panel comparison figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
        
        # Color palette (Clean Black/White/Grey theme matching report guidelines)
        colors = ["#7f7f7f", "#1f77b4"]

        # Execution Time (Lower is better)
        bars1 = ax1.bar(modes, times, color=colors, width=0.5, edgecolor="black", linewidth=1.2)
        ax1.set_ylabel("Execution Time (Seconds) - Lower is better", fontsize=11, fontweight="bold")
        ax1.set_title(f"End-to-End Latency (Speedup: {speedup:.1f}x)", fontsize=12, fontweight="bold", pad=15)
        ax1.set_ylim(0, max(times) * 1.25)
        ax1.grid(axis="y", linestyle="--", alpha=0.6)
        for bar in bars1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., h + 0.02 * max(times), f"{h:.2f} s",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

        # Throughput FPS (Higher is better)
        bars2 = ax2.bar(modes, fps_list, color=colors, width=0.5, edgecolor="black", linewidth=1.2)
        ax2.set_ylabel("Throughput (Frames Per Second) - Higher is better", fontsize=11, fontweight="bold")
        ax2.set_title(f"Processing Throughput ({fps_list[-1]:.1f} vs {fps_list[0]:.1f} FPS)", fontsize=12, fontweight="bold", pad=15)
        ax2.set_ylim(0, max(fps_list) * 1.25)
        ax2.grid(axis="y", linestyle="--", alpha=0.6)
        for bar in bars2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., h + 0.02 * max(fps_list), f"{h:.1f} FPS",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

        plt.tight_layout()
        plt.savefig("benchmark_speedup.png")
        plt.close()
        print("[Plotter] Saved speedup comparison figure -> benchmark_speedup.png")

    # 2. Plot Real-Time Telemetry Time-Series (from telemetry_log.csv)
    telemetry_file = "telemetry_log.csv"
    if os.path.exists(telemetry_file):
        timestamps, cpu_pcts, gpu_sms, vram_mbs, temps, powers = [], [], [], [], [], []

        with open(telemetry_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    timestamps.append(float(row["TimeSec"]))
                    cpu_pcts.append(float(row["CPU_Util_Pct"]))
                    gpu_sms.append(float(row["GPU_SM_Util_Pct"]))
                    vram_mbs.append(float(row["VRAM_Used_MB"]))
                    temps.append(float(row["Temp_C"]))
                    powers.append(float(row["Power_Watts"]))
                except (ValueError, KeyError):
                    continue

        if len(timestamps) > 1:
            fig, axs = plt.subplots(2, 2, figsize=(12, 7), dpi=300)
            fig.suptitle("HPAI Cluster Telemetry & Resource Profiling", fontsize=14, fontweight="bold")

            # SM Occupancy & CPU %
            axs[0, 0].plot(timestamps, gpu_sms, label="GPU SM Load (%)", color="#1f77b4", linewidth=1.8)
            axs[0, 0].plot(timestamps, cpu_pcts, label="CPU Util (%)", color="#ff7f0e", linestyle="--", linewidth=1.5)
            axs[0, 0].set_ylabel("Utilization (%)")
            axs[0, 0].set_title("Compute Architecture Occupancy")
            axs[0, 0].legend()
            axs[0, 0].grid(True, linestyle="--", alpha=0.5)

            # VRAM Footprint
            axs[0, 1].plot(timestamps, vram_mbs, label="VRAM Allocated (MB)", color="#2ca02c", linewidth=1.8)
            axs[0, 1].set_ylabel("Memory (MB)")
            axs[0, 1].set_title("VRAM Allocation & Buffer Stability")
            axs[0, 1].legend()
            axs[0, 1].grid(True, linestyle="--", alpha=0.5)

            # Thermal Junction
            axs[1, 0].plot(timestamps, temps, label="GPU Temp (°C)", color="#d62728", linewidth=1.8)
            axs[1, 0].set_xlabel("Elapsed Time (s)")
            axs[1, 0].set_ylabel("Temperature (°C)")
            axs[1, 0].set_title("Accelerator Thermal Profile")
            axs[1, 0].legend()
            axs[1, 0].grid(True, linestyle="--", alpha=0.5)

            # Power Envelope
            axs[1, 1].plot(timestamps, powers, label="Dynamic Power (Watts)", color="#9467bd", linewidth=1.8)
            axs[1, 1].set_xlabel("Elapsed Time (s)")
            axs[1, 1].set_ylabel("Power (W)")
            axs[1, 1].set_title("Dynamic Energy & Power Envelope")
            axs[1, 1].legend()
            axs[1, 1].grid(True, linestyle="--", alpha=0.5)

            plt.tight_layout()
            plt.savefig("cluster_telemetry.png")
            plt.close()
            print("[Plotter] Saved cluster telemetry figure -> cluster_telemetry.png")

if __name__ == "__main__":
    generate_plots()
