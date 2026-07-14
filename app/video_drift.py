"""Within-video drift analysis for user-uploaded footage.

Same DriftAgent as the nuScenes pipeline, self-calibrated on the video
itself: the first ~40% of frames define 'normal', the next ~20%
calibrate the thresholds, and the remainder is monitored. Detects
condition changes WITHIN the footage (tunnel entry, dusk, rain onset).
"""
import cv2
import numpy as np

from agents.drift_monitor import AgentConfig, DriftAgent


class VideoTooShort(ValueError):
    pass


def analyze_video_drift(video_path: str, embedder, max_frames: int = 180,
                        window: int = 20, progress=None) -> dict:
    """Returns per-frame drift rows plus calibrated thresholds.

    Args:
        video_path: path to a readable video file
        embedder: FrameEmbedder instance
        max_frames: frames sampled evenly across the video
        window: rolling window (smaller than nuScenes default - user
            clips are short)
        progress: optional callback(fraction) for UI progress bars
    """
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.unique(np.linspace(0, max(n - 1, 0),
                                 min(n, max_frames)).astype(int))
    if len(idxs) < 5 * window:
        cap.release()
        raise VideoTooShort(
            f"Need at least {5 * window} sampled frames "
            f"(roughly {5 * window} video frames); got {len(idxs)}.")

    embs, kept = [], []
    for j, i in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        embs.append(embedder.embed(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        kept.append(int(i))
        if progress:
            progress((j + 1) / len(idxs))
    cap.release()

    embs = np.stack(embs)
    k = len(embs)
    n_ref = max(2 * window, int(k * 0.4))
    n_cal = max(window + 5, int(k * 0.2))
    if k - n_ref - n_cal < window:
        raise VideoTooShort("Not enough frames after reference + "
                            "calibration split.")

    agent = DriftAgent("user_video", AgentConfig(window=window))
    agent.fit_reference(embs[:n_ref], np.array([]))
    warn, drift = agent.calibrate(embs[n_ref:n_ref + n_cal])

    rows = []
    for emb, fi in zip(embs[n_ref + n_cal:], kept[n_ref + n_cal:]):
        r = agent.observe(str(fi), emb, [])
        rows.append({
            "frame": fi,
            "embedding_psi": r.embedding_psi,
            "confidence_psi": r.confidence_psi,
            "dets_per_frame": r.dets_per_frame,
            "state": r.state.value,
            "action": r.action,
        })
    return {"rows": rows, "warn": warn, "drift": drift,
            "monitor_start": kept[n_ref + n_cal]}
