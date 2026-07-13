"""Drift monitoring agent.

One agent instance watches one model. Loop per frame:

    observe   - collect input embedding + prediction stats
    score     - PSI of current rolling window vs fitted reference
    decide    - compare against graded thresholds
    act       - OK: nothing | WARN: tighten conf | DRIFT: swap + flag

PSI (Population Stability Index) is chosen over KS because it is
symmetric-ish in practice, robust on binned data, and has widely used
industry thresholds: <0.10 stable, 0.10-0.25 moderate shift, >0.25
significant shift.
"""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from perception.fast_path.detector import Detection


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 8) -> float:
    """PSI between two 1-d samples, binned by reference quantiles."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / max(len(reference), 1)
    c = np.histogram(current, edges)[0] / max(len(current), 1)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


class DriftState(Enum):
    OK = "OK"
    WARN = "WARN"
    DRIFT = "DRIFT"


@dataclass
class DriftReport:
    frame_id: str
    embedding_psi: float
    confidence_psi: float
    dets_per_frame: float
    state: DriftState
    action: str
    conf_threshold: float


@dataclass
class AgentConfig:
    window: int = 30            # rolling window size (frames)
    warn_psi: float = 0.10      # industry-standard PSI thresholds
    drift_psi: float = 0.25
    base_conf: float = 0.35
    warn_conf: float = 0.45     # conservative threshold under WARN/DRIFT
    top_dims: int = 64          # highest-variance embedding dims to score


class DriftAgent:
    """Observes one model's inputs and outputs; recommends corrections."""

    def __init__(self, name: str, config: AgentConfig | None = None):
        self.name = name
        self.cfg = config or AgentConfig()
        self._ref_emb: np.ndarray | None = None      # (N, top_dims)
        self._ref_conf: np.ndarray | None = None     # (M,)
        self._dims: np.ndarray | None = None
        self._win_emb: deque = deque(maxlen=self.cfg.window)
        self._win_conf: deque = deque(maxlen=self.cfg.window * 8)
        self._win_counts: deque = deque(maxlen=self.cfg.window)
        self.history: list[DriftReport] = field(default_factory=list)
        self.history = []

    # ------------------------------------------------------------ fitting

    def fit_reference(self, embeddings: np.ndarray,
                      confidences: np.ndarray) -> None:
        """Fit the 'normal conditions' reference.

        Args:
            embeddings: (N, 512) from reference frames
            confidences: flat array of detection scores on those frames
        """
        variances = embeddings.var(axis=0)
        self._dims = np.argsort(variances)[-self.cfg.top_dims:]
        self._ref_emb = embeddings[:, self._dims]
        self._ref_conf = confidences

    def calibrate(self, calib_embeddings: np.ndarray,
                  quantile: float = 1.0, margin: float = 1.25
                  ) -> tuple[float, float]:
        """Set WARN/DRIFT thresholds empirically from held-out NORMAL data.

        Replays EXACTLY the scoring used in observe() (full windows only)
        over calibration frames, then sets WARN at the highest score
        normal data produced (quantile=1.0 -> max) and DRIFT at
        WARN * margin. Consistency between calibration and production
        scoring is the point - a threshold calibrated on a different
        procedure is meaningless.
        """
        assert self._ref_emb is not None, "call fit_reference() first"
        win: deque = deque(maxlen=self.cfg.window)
        scores = []
        for emb in calib_embeddings:
            win.append(emb[self._dims])
            if len(win) == self.cfg.window:
                cur = np.stack(win)
                scores.append(float(np.mean(
                    [psi(self._ref_emb[:, i], cur[:, i])
                     for i in range(cur.shape[1])])))
        base = float(np.quantile(scores, quantile))
        self.cfg.warn_psi = base
        self.cfg.drift_psi = base * margin
        return self.cfg.warn_psi, self.cfg.drift_psi

    # ---------------------------------------------------------- main loop

    def observe(self, frame_id: str, embedding: np.ndarray,
                detections: list[Detection]) -> DriftReport:
        assert self._ref_emb is not None, "call fit_reference() first"

        self._win_emb.append(embedding[self._dims])
        self._win_conf.extend(d.score for d in detections)
        self._win_counts.append(len(detections))

        emb_psi = self._embedding_psi()
        conf_psi = self._confidence_psi()
        state = self._decide(emb_psi)
        action, conf = self._act(state)

        report = DriftReport(
            frame_id=frame_id,
            embedding_psi=emb_psi,
            confidence_psi=conf_psi,
            dets_per_frame=float(np.mean(self._win_counts)),
            state=state,
            action=action,
            conf_threshold=conf,
        )
        self.history.append(report)
        return report

    # ----------------------------------------------------------- internals

    def _embedding_psi(self) -> float:
        if len(self._win_emb) < self.cfg.window:
            return 0.0  # score full windows only - consistent w/ calibrate
        cur = np.stack(self._win_emb)
        scores = [psi(self._ref_emb[:, i], cur[:, i])
                  for i in range(cur.shape[1])]
        return float(np.mean(scores))

    def _confidence_psi(self) -> float:
        if len(self._win_conf) < 20 or len(self._ref_conf) < 20:
            return 0.0
        return psi(self._ref_conf, np.array(self._win_conf))

    def _decide(self, emb_psi: float) -> DriftState:
        if emb_psi >= self.cfg.drift_psi:
            return DriftState.DRIFT
        if emb_psi >= self.cfg.warn_psi:
            return DriftState.WARN
        return DriftState.OK

    def _act(self, state: DriftState) -> tuple[str, float]:
        """Graded escalation. Returns (action description, conf threshold
        the pipeline should now use)."""
        if state is DriftState.OK:
            return "none", self.cfg.base_conf
        if state is DriftState.WARN:
            return (f"tighten conf {self.cfg.base_conf} -> "
                    f"{self.cfg.warn_conf}", self.cfg.warn_conf)
        return ("switch to robust model variant; flag window for "
                "retraining queue", self.cfg.warn_conf)