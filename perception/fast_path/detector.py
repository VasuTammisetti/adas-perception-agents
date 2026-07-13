"""Fast path: real-time object detection.

Two interchangeable backends behind one interface:
  - PtDetector    : ultralytics YOLOv8 (.pt), for GPU baseline
  - OnnxDetector  : raw ONNX Runtime with manual letterbox/decode/NMS,
                    for FP32 and INT8 edge variants

Both consume an RGB image and return list[Detection], so downstream
modules (fusion, drift agents, app) never care which backend ran.
"""
from dataclasses import dataclass

import cv2
import numpy as np

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# Classes that matter for a driving scene
ADAS_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck",
                "traffic light", "stop sign"}


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    score: float
    class_id: int
    label: str
    depth_m: float | None = None  # filled by fusion (stage 3)


def letterbox(img: np.ndarray, size: int = 640):
    """Resize with aspect ratio preserved, pad with gray to size x size."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def preprocess(img_rgb: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    """RGB uint8 image -> (1,3,size,size) float32 blob in [0,1]."""
    canvas, r, left, top = letterbox(img_rgb, size)
    blob = canvas.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]  # HWC -> 1CHW
    return np.ascontiguousarray(blob), r, left, top


class PtDetector:
    """GPU baseline via ultralytics."""

    def __init__(self, weights: str = "yolov8n.pt", device: str = "cuda",
                 conf: float = 0.35, adas_only: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.adas_only = adas_only

    def detect(self, image_rgb: np.ndarray) -> list[Detection]:
        res = self.model.predict(image_rgb, device=self.device,
                                 conf=self.conf, verbose=False)[0]
        out = []
        for b in res.boxes:
            cid = int(b.cls)
            label = COCO_NAMES[cid]
            if self.adas_only and label not in ADAS_CLASSES:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Detection((x1, y1, x2, y2), float(b.conf), cid, label))
        return out


class OnnxDetector:
    """Edge variant: raw ONNX Runtime with manual decode + NMS.

    Works identically for FP32 and INT8 models since quantization does not
    change the model's input/output signature.
    """

    def __init__(self, onnx_path: str, providers: list[str] | None = None,
                 conf: float = 0.35, iou: float = 0.5, size: int = 640,
                 adas_only: bool = True):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # borrow CUDA/cuDNN DLLs from the torch install
        self.session = ort.InferenceSession(
            onnx_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf = conf
        self.iou = iou
        self.size = size
        self.adas_only = adas_only

    def detect(self, image_rgb: np.ndarray) -> list[Detection]:
        blob, r, left, top = preprocess(image_rgb, self.size)
        pred = self.session.run(None, {self.input_name: blob})[0]
        return self._decode(pred, r, left, top, image_rgb.shape)

    def _decode(self, pred: np.ndarray, r: float, left: int, top: int,
                img_shape) -> list[Detection]:
        # YOLOv8 head output: (1, 84, 8400) = 4 box coords + 80 class scores
        p = pred[0].T                                   # (8400, 84)
        scores = p[:, 4:].max(axis=1)
        keep = scores > self.conf
        p, scores = p[keep], scores[keep]
        if len(p) == 0:
            return []
        class_ids = p[:, 4:].argmax(axis=1)

        # xywh (letterbox coords) -> xyxy (original image coords)
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x1 = (cx - w / 2 - left) / r
        y1 = (cy - h / 2 - top) / r
        x2 = (cx + w / 2 - left) / r
        y2 = (cy + h / 2 - top) / r
        H, W = img_shape[:2]
        x1, x2 = x1.clip(0, W - 1), x2.clip(0, W - 1)
        y1, y2 = y1.clip(0, H - 1), y2.clip(0, H - 1)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(),
                               self.conf, self.iou)
        out = []
        for i in np.array(idx).flatten():
            label = COCO_NAMES[int(class_ids[i])]
            if self.adas_only and label not in ADAS_CLASSES:
                continue
            out.append(Detection(
                (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                float(scores[i]), int(class_ids[i]), label))
        return out


def draw_detections(image_rgb: np.ndarray,
                    detections: list[Detection]) -> np.ndarray:
    """Return a BGR canvas with boxes and labels drawn (for demos)."""
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for d in detections:
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 80), 2)
        text = f"{d.label} {d.score:.2f}"
        if d.depth_m is not None:
            text += f" {d.depth_m:.1f}m"
        cv2.putText(canvas, text, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 80), 2)
    return canvas
