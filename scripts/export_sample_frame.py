#!/usr/bin/env python3
"""
export_sample_frame.py - Visualizes a Sample 1080p Smart City Traffic Frame
Generates a representative Full HD (1920x1080) surveillance video frame with
highway road lanes, procedural vehicles, and AI object detection bounding boxes.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

WIDTH = 1920
HEIGHT = 1080

def generate_sample_traffic_image(output_path="sample_traffic_frame.png"):
    # 1. Base Asphalt Road with subtle vertical lighting gradient
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for y in range(HEIGHT):
        val = int(38 + (y * 18) / HEIGHT)
        img[y, :, 0] = val
        img[y, :, 1] = val
        img[y, :, 2] = val + 5

    # 2. Road Markings (Solid border lines + Yellow dashed lane dividers)
    # Side guardrails / road edges
    img[120:130, :, :] = 220
    img[HEIGHT-130:HEIGHT-120, :, :] = 220

    # Yellow dashed center lines
    lane_ys = [350, 540, 730]
    for ly in lane_ys:
        for x in range(0, WIDTH, 80):
            if (x // 80) % 2 == 0:
                img[ly-4:ly+4, x:x+45, 0] = 230  # Red
                img[ly-4:ly+4, x:x+45, 1] = 200  # Green
                img[ly-4:ly+4, x:x+45, 2] = 40   # Blue (Yellow tint)

    # 3. Simulated Vehicles (Matching the C++ SyntheticTrafficGenerator)
    vehicles = [
        {"x": 220,  "y": 200, "w": 130, "h": 75, "color": (190, 40, 40),  "label": "Car",   "conf": 0.96},
        {"x": 640,  "y": 380, "w": 260, "h": 95, "color": (40, 90, 180),  "label": "Bus",   "conf": 0.94},
        {"x": 1100, "y": 210, "w": 125, "h": 70, "color": (210, 210, 215),"label": "Car",   "conf": 0.97},
        {"x": 420,  "y": 570, "w": 220, "h": 90, "color": (160, 120, 50), "label": "Truck", "conf": 0.92},
        {"x": 980,  "y": 580, "w": 135, "h": 72, "color": (30, 150, 60),  "label": "Car",   "conf": 0.95},
        {"x": 1450, "y": 390, "w": 140, "h": 76, "color": (200, 70, 30),  "label": "Car",   "conf": 0.93},
        {"x": 1600, "y": 760, "w": 70,  "h": 45, "color": (230, 190, 20), "label": "Motorcycle", "conf": 0.89},
        {"x": 300,  "y": 770, "w": 120, "h": 68, "color": (80, 80, 85),   "label": "Car",   "conf": 0.94},
        {"x": 1320, "y": 760, "w": 240, "h": 92, "color": (45, 120, 150), "label": "Truck", "conf": 0.91},
    ]

    # Draw vehicles onto pixel buffer
    for v in vehicles:
        x, y, w, h = v["x"], v["y"], v["w"], v["h"]
        r, g, b = v["color"]
        img[y:y+h, x:x+w, 0] = r
        img[y:y+h, x:x+w, 1] = g
        img[y:y+h, x:x+w, 2] = b

        # Windshield
        wx0 = x + int(w * 0.25)
        wx1 = x + int(w * 0.75)
        wy0 = y + int(h * 0.25)
        wy1 = y + int(h * 0.70)
        img[wy0:wy1, wx0:wx1, 0] = 30
        img[wy0:wy1, wx0:wx1, 1] = 55
        img[wy0:wy1, wx0:wx1, 2] = 85

    # 4. Render with Matplotlib for Crisp HUD & Bounding Boxes
    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    ax.imshow(img)
    ax.axis("off")

    # Overlay Bounding Boxes & AI Detection Badges
    for v in vehicles:
        x, y, w, h = v["x"], v["y"], v["w"], v["h"]
        # Green bounding box
        rect = patches.Rectangle(
            (x - 4, y - 4), w + 8, h + 8,
            linewidth=2, edgecolor="#00ff66", facecolor="none", linestyle="-"
        )
        ax.add_patch(rect)

        # Label pill above vehicle
        label_text = f"{v['label']} {int(v['conf']*100)}%"
        ax.text(
            x - 4, y - 10, label_text,
            fontsize=9, fontweight="bold", color="white",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="#00aa44", edgecolor="none", alpha=0.9)
        )

    # 5. Smart City Traffic CCTV Telemetry HUD Banner (Top Left)
    hud_title = "CAM_01: SMART CITY NORTH INTERSECTION [LIVE STREAM]"
    hud_sub   = "RESOLUTION: 1920x1080 @ 30 FPS | STREAM: SYNTHETIC BENCHMARK RING-BUFFER | VEHICLES DETECTED: 9"
    ax.text(
        40, 60, hud_title,
        fontsize=13, fontweight="bold", color="#00ff66",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#111111", edgecolor="#00ff66", alpha=0.85)
    )
    ax.text(
        40, 95, hud_sub,
        fontsize=9, fontweight="bold", color="#dddddd",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", edgecolor="#444444", alpha=0.85)
    )

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"[Sample Generator] Frame successfully rendered to: {output_path}")

if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "sample_traffic_frame.png"
    generate_sample_traffic_image(out_file)
