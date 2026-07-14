"""Pack a self-contained demo_assets/ folder for the Streamlit app.

HF Spaces cannot host the 4GB nuScenes split, so the app runs from a
small exported subset: a day scene + the night scenes, each frame as
JPEG plus its precomputed lidar-to-image projection, alongside the INT8
model and the drift/incident logs.

    python scripts/export_demo_assets.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from ingestion import NuScenesSource


def main():
    src = NuScenesSource("data/nuscenes")
    out = Path("demo_assets")
    (out / "frames").mkdir(parents=True, exist_ok=True)

    day, night = [], []
    for i, scene in enumerate(src.nusc.scene):
        (night if "night" in scene["description"].lower() else day).append(i)
    # one unseen day scene (control) + all night scenes
    selected = day[-1:] + night

    meta = {"scenes": []}
    for s in selected:
        scene = src.nusc.scene[s]
        frames = []
        for k, b in enumerate(src.iter_scene(s)):
            stem = f"{scene['name']}_{k:03d}"
            img_bgr = cv2.cvtColor(b.image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / "frames" / f"{stem}.jpg"), img_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            np.save(out / "frames" / f"{stem}_lidar.npy", b.lidar_in_image)
            frames.append(stem)
        meta["scenes"].append({
            "name": scene["name"],
            "description": scene["description"],
            "frames": frames,
        })
        print(f"Exported {scene['name']}: {len(frames)} frames")

    (out / "metadata.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")

    for f in ["drift_demo.csv", "incidents.json", "drift_thresholds.json",
              "benchmarks/results.md", "models/yolov8n_int8.onnx"]:
        p = Path(f)
        if p.exists():
            shutil.copy(p, out / p.name)
            print(f"Copied {f}")
        else:
            print(f"WARNING: {f} missing - app will degrade gracefully")

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"\ndemo_assets/ total: {size:.1f} MB")


if __name__ == "__main__":
    main()
