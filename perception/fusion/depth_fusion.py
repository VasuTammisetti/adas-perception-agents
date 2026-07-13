"""Late fusion: attach lidar depth to camera detections.

Strategy: for each detection box, collect the projected lidar points
(u, v, depth) that fall inside a shrunken inner box, and take a low
percentile of their depths.

Two deliberate choices worth defending:
  - Inner box (central 60%): bounding boxes include background pixels at
    the edges; shrinking avoids picking up the building behind a car.
  - 30th-percentile depth instead of median: points inside the box are a
    mix of object surface (near) and background bleed-through (far);
    biasing low selects the object surface. Pure min would be noise-
    sensitive; a low percentile is robust.
"""
import numpy as np

from perception.fast_path.detector import Detection


def attach_depth(detections: list[Detection], lidar_in_image: np.ndarray,
                 shrink: float = 0.6, percentile: float = 30.0,
                 min_points: int = 3) -> list[Detection]:
    """Fill Detection.depth_m in place from projected lidar points.

    Args:
        detections: fast-path output for this frame
        lidar_in_image: (M, 3) array of (u, v, depth) from FrameBundle
        shrink: fraction of box width/height to keep, centered
        percentile: depth percentile to report (low = object surface)
        min_points: minimum lidar hits required to trust a depth
    """
    if len(lidar_in_image) == 0:
        return detections
    u, v, z = lidar_in_image[:, 0], lidar_in_image[:, 1], lidar_in_image[:, 2]

    for det in detections:
        x1, y1, x2, y2 = det.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
        mask = ((u >= cx - hw) & (u <= cx + hw)
                & (v >= cy - hh) & (v <= cy + hh))
        if mask.sum() >= min_points:
            det.depth_m = float(np.percentile(z[mask], percentile))
    return detections


def closest_hazard(detections: list[Detection]) -> Detection | None:
    """The nearest depth-resolved object - useful for the demo's
    'following distance' readout."""
    with_depth = [d for d in detections if d.depth_m is not None]
    return min(with_depth, key=lambda d: d.depth_m) if with_depth else None
