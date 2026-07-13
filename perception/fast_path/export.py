"""Export YOLOv8n to ONNX and quantize to INT8.

Uses STATIC quantization calibrated on real nuScenes frames - the honest
way to do it (dynamic quantization barely helps CNNs). Produces:

    models/yolov8n_fp32.onnx
    models/yolov8n_int8.onnx

Run from project root:
    python -m perception.fast_path.export --dataroot data/nuscenes
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from ingestion import NuScenesSource
from perception.fast_path.detector import preprocess


class NuScenesCalibrationReader(CalibrationDataReader):
    """Feeds real driving frames to the quantizer so INT8 activation
    ranges are calibrated on the actual deployment distribution."""

    def __init__(self, dataroot: str, input_name: str, n_frames: int = 64,
                 size: int = 640):
        src = NuScenesSource(dataroot)
        step = max(1, len(src) // n_frames)
        self._blobs = iter([
            {input_name: preprocess(src.get_frame(i).image, size)[0]}
            for i in range(0, min(len(src), n_frames * step), step)
        ])

    def get_next(self):
        return next(self._blobs, None)


def export_fp32(weights: str, out_path: Path, size: int = 640) -> Path:
    from ultralytics import YOLO
    model = YOLO(weights)
    exported = model.export(format="onnx", imgsz=size, opset=13,
                            simplify=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(exported, out_path)
    print(f"[export] FP32 ONNX -> {out_path}")
    return out_path


def quantize_int8(fp32_path: Path, int8_path: Path, dataroot: str,
                  n_calib: int = 64, size: int = 640) -> Path:
    import onnxruntime as ort
    input_name = ort.InferenceSession(
        str(fp32_path),
        providers=["CPUExecutionProvider"]).get_inputs()[0].name

    prep_path = fp32_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path))

    # The YOLOv8 detection head (model.22) does DFL box decoding that is
    # extremely precision-sensitive - quantizing it produces zero
    # detections. Keep the head FP32, quantize only the conv backbone
    # where ~90% of the compute lives.
    import onnx
    graph = onnx.load(str(prep_path)).graph
    head_nodes = [n.name for n in graph.node if "/model.22/" in n.name]
    print(f"[quant] keeping {len(head_nodes)} detection-head nodes in FP32")

    print(f"[quant] calibrating on {n_calib} nuScenes frames...")
    reader = NuScenesCalibrationReader(dataroot, input_name, n_calib, size)
    quantize_static(
        str(prep_path), str(int8_path), reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=head_nodes,
    )
    prep_path.unlink(missing_ok=True)
    print(f"[quant] INT8 ONNX -> {int8_path}")

    mb = lambda p: p.stat().st_size / 1e6
    print(f"[quant] size: {mb(fp32_path):.1f} MB -> {mb(int8_path):.1f} MB "
          f"({mb(fp32_path) / mb(int8_path):.1f}x smaller)")
    return int8_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--outdir", default="models")
    ap.add_argument("--calib-frames", type=int, default=64)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    fp32 = export_fp32(args.weights, outdir / "yolov8n_fp32.onnx")
    quantize_int8(fp32, outdir / "yolov8n_int8.onnx", args.dataroot,
                  args.calib_frames)