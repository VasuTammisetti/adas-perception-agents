"""Stage-2 validation: run the fast path on one frame, draw boxes.

    python scripts/detect_frame.py --index 0                 # PyTorch GPU
    python scripts/detect_frame.py --index 0 --backend int8  # quantized
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from ingestion import NuScenesSource
from perception.fast_path.detector import (OnnxDetector, PtDetector,
                                           draw_detections)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--backend", choices=["pt", "fp32", "int8"], default="pt")
    ap.add_argument("--out", default="detect_check.png")
    args = ap.parse_args()

    src = NuScenesSource(args.dataroot)
    bundle = src.get_frame(args.index)

    if args.backend == "pt":
        det = PtDetector("yolov8n.pt", device="cuda")
    elif args.backend == "fp32":
        det = OnnxDetector("models/yolov8n_fp32.onnx")
    else:
        det = OnnxDetector("models/yolov8n_int8.onnx")

    detections = det.detect(bundle.image)
    print(f"Scene: {bundle.scene_name} - {bundle.scene_description}")
    print(f"Backend '{args.backend}': {len(detections)} ADAS-relevant "
          f"detections")
    for d in detections:
        print(f"  {d.label:<14} score={d.score:.2f}")

    cv2.imwrite(args.out, draw_detections(bundle.image, detections))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
