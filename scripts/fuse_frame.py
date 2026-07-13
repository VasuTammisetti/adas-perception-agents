"""Stage-3 validation: the first full-pipeline frame.

Camera detections + lidar projection + fused metric depth per object.

    python scripts/fuse_frame.py --index 0
    python scripts/fuse_frame.py --index 0 --backend int8 --show-lidar
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from ingestion import NuScenesSource
from perception.fast_path.detector import (OnnxDetector, PtDetector,
                                           draw_detections)
from perception.fusion.depth_fusion import attach_depth, closest_hazard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--backend", choices=["pt", "fp32", "int8"], default="pt")
    ap.add_argument("--show-lidar", action="store_true",
                    help="also draw the raw lidar projection")
    ap.add_argument("--out", default="fusion_check.png")
    args = ap.parse_args()

    src = NuScenesSource(args.dataroot)
    b = src.get_frame(args.index)

    if args.backend == "pt":
        det = PtDetector("yolov8n.pt", device="cuda")
    elif args.backend == "fp32":
        det = OnnxDetector("models/yolov8n_fp32.onnx")
    else:
        det = OnnxDetector("models/yolov8n_int8.onnx")

    detections = attach_depth(det.detect(b.image), b.lidar_in_image)

    print(f"Scene: {b.scene_name} - {b.scene_description}")
    for d in detections:
        depth = f"{d.depth_m:5.1f} m" if d.depth_m is not None else "  n/a  "
        print(f"  {d.label:<14} score={d.score:.2f}  depth={depth}")
    hazard = closest_hazard(detections)
    if hazard:
        print(f"Closest object: {hazard.label} at {hazard.depth_m:.1f} m")

    canvas = draw_detections(b.image, detections)
    if args.show_lidar:
        for u, v, z in b.lidar_in_image:
            c = (0, 120, 255) if z < 20 else (255, 160, 0)
            cv2.circle(canvas, (int(u), int(v)), 1, c, -1)

    cv2.imwrite(args.out, canvas)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
