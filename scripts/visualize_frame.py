"""Stage-1 validation: load one synchronized frame and draw the lidar
projection on the camera image, colored by depth.

If the colored points sit ON the cars/buildings (not floating beside them),
your calibration chain is correct and the whole fusion story downstream
will work.

Run from the project root:
    python scripts/visualize_frame.py --index 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from ingestion import NuScenesSource


def depth_to_color(depths: np.ndarray, d_min=1.0, d_max=60.0) -> np.ndarray:
    """Map depth to a BGR jet colormap: near = red/warm, far = blue/cool."""
    norm = np.clip((depths - d_min) / (d_max - d_min), 0, 1)
    gray = ((1.0 - norm) * 255).astype(np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default="frame_check.png")
    args = ap.parse_args()

    src = NuScenesSource(args.dataroot)
    print(f"Loaded {len(src)} samples from v1.0-mini")

    b = src.get_frame(args.index)
    print(f"Frame     : {b.frame_id}")
    print(f"Scene     : {b.scene_name} - {b.scene_description}")
    print(f"Image     : {b.image.shape}")
    print(f"Lidar     : {b.lidar_points.shape[0]} points, "
          f"{b.lidar_in_image.shape[0]} project into image")
    print(f"Radar     : {b.radar_points.shape[0]} returns")

    canvas = cv2.cvtColor(b.image, cv2.COLOR_RGB2BGR)
    colors = depth_to_color(b.lidar_in_image[:, 2])
    for (u, v, _), c in zip(b.lidar_in_image, colors):
        cv2.circle(canvas, (int(u), int(v)), 2, c.tolist(), -1)

    cv2.imwrite(args.out, canvas)
    print(f"Wrote {args.out} - check that points lie ON objects, "
          f"warm=near, cool=far.")


if __name__ == "__main__":
    main()
