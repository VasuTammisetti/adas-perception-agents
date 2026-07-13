"""Stage-4 demo: the drift agent detecting day -> night distribution shift.

Fits the reference on daytime scenes, then streams frames in two phases:
first more day frames (control - agent should stay OK), then night
scenes (agent should escalate WARN -> DRIFT).

    python scripts/drift_demo.py

Writes drift_demo.csv for the app's monitoring dashboard later.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from agents.drift_monitor import DriftAgent
from agents.features import FrameEmbedder
from ingestion import NuScenesSource
from perception.fast_path.detector import PtDetector


def split_scenes(src: NuScenesSource):
    day, night = [], []
    for i, scene in enumerate(src.nusc.scene):
        desc = scene["description"].lower()
        (night if "night" in desc else day).append(i)
    return day, night


def main():
    src = NuScenesSource("data/nuscenes")
    det = PtDetector("yolov8n.pt", device="cuda")
    embedder = FrameEmbedder()
    agent = DriftAgent("fast_path")

    day_scenes, night_scenes = split_scenes(src)
    print(f"Day scenes: {len(day_scenes)}, night scenes: {len(night_scenes)}")
    assert night_scenes, "no night scenes found in this split"
    assert len(day_scenes) >= 5, "need >=5 day scenes for ref/calib/control"

    # Three-way day split: fit / calibrate / control (never seen by agent)
    ref_scenes = day_scenes[:3]
    calib_scenes = day_scenes[3:5]
    control_scenes = day_scenes[5:]

    # ---- fit reference ---------------------------------------------------
    print(f"Fitting reference on day scenes {ref_scenes}...")
    embs, confs = [], []
    for s in ref_scenes:
        for b in src.iter_scene(s):
            embs.append(embedder.embed(b.image))
            confs.extend(d.score for d in det.detect(b.image))
    agent.fit_reference(np.stack(embs), np.array(confs))
    print(f"Reference: {len(embs)} frames, {len(confs)} detections")

    # ---- calibrate thresholds on held-out day scenes ---------------------
    print(f"Calibrating thresholds on day scenes {calib_scenes}...")
    calib = np.stack([embedder.embed(b.image)
                      for s in calib_scenes for b in src.iter_scene(s)])
    warn, drift = agent.calibrate(calib)
    print(f"Calibrated: WARN >= {warn:.2f}, DRIFT >= {drift:.2f}\n")
    Path("drift_thresholds.json").write_text(
        json.dumps({"warn": warn, "drift": drift}), encoding="utf-8")

    # ---- stream: control day (should stay OK), then night (shift) --------
    stream = [("day", s) for s in control_scenes] + \
             [("night", s) for s in night_scenes]

    rows = []
    for phase, s in stream:
        for b in src.iter_scene(s):
            r = agent.observe(b.frame_id, embedder.embed(b.image),
                              det.detect(b.image))
            rows.append([phase, b.scene_name, r.embedding_psi,
                         r.confidence_psi, r.dets_per_frame,
                         r.state.value, r.action])
        last = agent.history[-1]
        print(f"[{phase:>5}] {b.scene_name}  "
              f"emb_psi={last.embedding_psi:.3f}  "
              f"conf_psi={last.confidence_psi:.3f}  "
              f"state={last.state.value:<5}  action={last.action}")

    out = Path("drift_demo.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "scene", "embedding_psi", "confidence_psi",
                    "dets_per_frame", "state", "action"])
        w.writerows(rows)
    print(f"\nSaved per-frame log -> {out}")

    day_ok = all(r[5] == "OK" for r in rows if r[0] == "day")
    night_fired = any(r[5] in ("WARN", "DRIFT") for r in rows
                      if r[0] == "night")
    print(f"Control (day) stayed OK: {day_ok}")
    print(f"Shift (night) detected:  {night_fired}")


if __name__ == "__main__":
    main()