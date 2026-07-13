"""Benchmark the fast path across backends on real nuScenes frames.

Produces the edge-optimization table for the README:
  variant | device | mean ms | p50 ms | fps | detections/frame

Run from project root (after export.py):
    python benchmarks/benchmark_detector.py
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion import NuScenesSource
from perception.fast_path.detector import OnnxDetector, PtDetector


def bench(name: str, detector, frames, warmup: int = 5) -> dict:
    for f in frames[:warmup]:
        detector.detect(f)
    times, counts = [], []
    for f in frames:
        t0 = time.perf_counter()
        dets = detector.detect(f)
        times.append((time.perf_counter() - t0) * 1000)
        counts.append(len(dets))
    mean = statistics.mean(times)
    return {
        "variant": name,
        "mean_ms": mean,
        "p50_ms": statistics.median(times),
        "fps": 1000.0 / mean,
        "avg_dets": statistics.mean(counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--n-frames", type=int, default=50)
    ap.add_argument("--models", default="models")
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()

    print(f"Loading {args.n_frames} frames...")
    src = NuScenesSource(args.dataroot)
    step = max(1, len(src) // args.n_frames)
    frames = [src.get_frame(i).image
              for i in range(0, args.n_frames * step, step)][:args.n_frames]

    models = Path(args.models)
    fp32 = str(models / "yolov8n_fp32.onnx")
    int8 = str(models / "yolov8n_int8.onnx")

    runs = []
    if not args.skip_gpu:
        runs.append(("pytorch-fp32 @ cuda",
                     PtDetector("yolov8n.pt", device="cuda")))
        runs.append(("onnx-fp32 @ cuda",
                     OnnxDetector(fp32, providers=["CUDAExecutionProvider",
                                                   "CPUExecutionProvider"])))
    runs.append(("onnx-fp32 @ cpu", OnnxDetector(fp32)))
    runs.append(("onnx-int8 @ cpu", OnnxDetector(int8)))

    results = []
    for name, det in runs:
        print(f"Benchmarking {name}...")
        results.append(bench(name, det, frames))

    header = (f"| {'variant':<22} | {'mean ms':>8} | {'p50 ms':>7} "
              f"| {'fps':>6} | {'dets/frame':>10} |")
    sep = "|" + "-" * 24 + "|" + "-" * 10 + "|" + "-" * 9 + \
          "|" + "-" * 8 + "|" + "-" * 12 + "|"
    lines = [header, sep]
    for r in results:
        lines.append(f"| {r['variant']:<22} | {r['mean_ms']:>8.1f} "
                     f"| {r['p50_ms']:>7.1f} | {r['fps']:>6.1f} "
                     f"| {r['avg_dets']:>10.1f} |")
    table = "\n".join(lines)
    print("\n" + table)

    out = Path("benchmarks/results.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Fast path latency (RTX 2070 laptop, 900x1600 "
                   "nuScenes frames, imgsz=640)\n\n" + table + "\n",
                   encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
