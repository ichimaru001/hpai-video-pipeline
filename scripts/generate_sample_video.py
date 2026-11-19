#!/usr/bin/env python3
"""
generate_sample_video.py - Generates a Playable 1080p Smart City Traffic Video (.mp4)
Simulates continuous real-time traffic surveillance with moving vehicles,
dynamic lane tracking, and AI detection bounding boxes at 30 FPS.
"""

import sys
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION_SEC = 6
TOTAL_FRAMES = FPS * DURATION_SEC  # 180 frames = 6 seconds

def create_traffic_video(output_mp4="sample_traffic_video.mp4"):
    print(f"[Video Generator] Rendering {TOTAL_FRAMES} frames ({DURATION_SEC}s @ {FPS} FPS)...")

    # Launch ffmpeg process with stdin pipe for raw RGB frames
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "22",
        output_mp4
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Base Asphalt Road surface
    base_road = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for y in range(HEIGHT):
        val = int(38 + (y * 18) / HEIGHT)
        base_road[y, :, 0] = val
        base_road[y, :, 1] = val
        base_road[y, :, 2] = val + 5

    # Side guardrails
    base_road[120:130, :, :] = 220
    base_road[HEIGHT-130:HEIGHT-120, :, :] = 220

    # Yellow dashed center lines
    lane_ys = [350, 540, 730]
    for ly in lane_ys:
        for x in range(0, WIDTH, 80):
            if (x // 80) % 2 == 0:
                base_road[ly-4:ly+4, x:x+45, 0] = 230
                base_road[ly-4:ly+4, x:x+45, 1] = 200
                base_road[ly-4:ly+4, x:x+45, 2] = 40

    # Simulated vehicle convoy with independent speeds
    vehicles = [
        {"base_x": 100,  "y": 200, "w": 130, "h": 75, "speed": 7.5, "color": (190, 40, 40),  "label": "Car",        "conf": 0.96},
        {"base_x": 600,  "y": 380, "w": 260, "h": 95, "speed": 4.2, "color": (40, 90, 180),  "label": "Bus",        "conf": 0.94},
        {"base_x": 1200, "y": 210, "w": 125, "h": 70, "speed": 8.1, "color": (210, 210, 215),"label": "Car",        "conf": 0.97},
        {"base_x": 350,  "y": 570, "w": 220, "h": 90, "speed": 5.0, "color": (160, 120, 50), "label": "Truck",      "conf": 0.92},
        {"base_x": 900,  "y": 580, "w": 135, "h": 72, "speed": 7.0, "color": (30, 150, 60),  "label": "Car",        "conf": 0.95},
        {"base_x": 1400, "y": 390, "w": 140, "h": 76, "speed": 6.8, "color": (200, 70, 30),  "label": "Car",        "conf": 0.93},
        {"base_x": 200,  "y": 760, "w": 70,  "h": 45, "speed": 9.5, "color": (230, 190, 20), "label": "Motorcycle", "conf": 0.89},
        {"base_x": 50,   "y": 770, "w": 120, "h": 68, "speed": 6.5, "color": (80, 80, 85),   "label": "Car",        "conf": 0.94},
        {"base_x": 1100, "y": 760, "w": 240, "h": 92, "speed": 4.8, "color": (45, 120, 150), "label": "Truck",      "conf": 0.91},
    ]

    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)

    for fid in range(TOTAL_FRAMES):
        frame = base_road.copy()
        current_active_boxes = []

        # Render moving vehicles into frame buffer
        for v in vehicles:
            curr_x = int((v["base_x"] + v["speed"] * fid) % (WIDTH + 300) - 200)
            y, w, h = v["y"], v["w"], v["h"]
            r, g, b = v["color"]

            # Draw vehicle if within canvas
            x0 = max(0, curr_x)
            x1 = min(WIDTH, curr_x + w)
            if x1 > x0:
                frame[y:y+h, x0:x1, 0] = r
                frame[y:y+h, x0:x1, 1] = g
                frame[y:y+h, x0:x1, 2] = b

                # Windshield
                wx0 = max(0, curr_x + int(w * 0.25))
                wx1 = min(WIDTH, curr_x + int(w * 0.75))
                wy0 = y + int(h * 0.25)
                wy1 = y + int(h * 0.70)
                if wx1 > wx0:
                    frame[wy0:wy1, wx0:wx1, 0] = 30
                    frame[wy0:wy1, wx0:wx1, 1] = 55
                    frame[wy0:wy1, wx0:wx1, 2] = 85

                current_active_boxes.append((curr_x, y, w, h, v["label"], v["conf"]))

        # Clear and draw matplotlib overlay for clean HUD & anti-aliased bounding boxes
        ax.clear()
        ax.imshow(frame)
        ax.axis("off")

        # Draw AI Detection Bounding Boxes
        for bx, by, bw, bh, blabel, bconf in current_active_boxes:
            if bx + bw > 0 and bx < WIDTH:
                rect = patches.Rectangle(
                    (bx - 3, by - 3), bw + 6, bh + 6,
                    linewidth=2.5, edgecolor="#00ff66", facecolor="none"
                )
                ax.add_patch(rect)
                ax.text(
                    max(10, bx - 3), by - 10, f"{blabel} {int(bconf*100)}%",
                    fontsize=9, fontweight="bold", color="white",
                    bbox=dict(boxstyle="square,pad=0.2", facecolor="#009933", edgecolor="none", alpha=0.9)
                )

        # Dynamic Top Telemetry HUD
        hud_title = f"CAM_01: SMART CITY INTERSECTION | FRAME: {fid+1:04d}/{TOTAL_FRAMES} | TIME: {(fid/FPS):.2f}s"
        hud_sub   = f"1080p @ 30 FPS | STREAM: MEMORY-MAPPED RING BUFFER | ACTIVE VEHICLES: {len(current_active_boxes)}"
        ax.text(
            40, 60, hud_title,
            fontsize=12, fontweight="bold", color="#00ff66",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#111111", edgecolor="#00ff66", alpha=0.85)
        )
        ax.text(
            40, 95, hud_sub,
            fontsize=9, fontweight="bold", color="#cccccc",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", edgecolor="#444444", alpha=0.85)
        )

        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.canvas.draw()

        # Extract RGB buffer from canvas
        rgba_buffer = fig.canvas.buffer_rgba()
        rgb_data = np.asarray(rgba_buffer)[:, :, :3].tobytes()
        proc.stdin.write(rgb_data)

        if (fid + 1) % 30 == 0:
            print(f"  -> Encoded {fid+1}/{TOTAL_FRAMES} frames ({int((fid+1)/TOTAL_FRAMES*100)}%)...")

    plt.close(fig)
    proc.stdin.close()
    proc.wait()
    print(f"[Video Generator] Video successfully created: {output_mp4}")

if __name__ == "__main__":
    out_video = sys.argv[1] if len(sys.argv) > 1 else "sample_traffic_video.mp4"
    create_traffic_video(out_video)
