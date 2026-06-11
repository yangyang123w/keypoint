from typing import Tuple
import numpy as np


def gaussian_heatmap(h: int, w: int, cx: float, cy: float, sigma: float = 2.0) -> np.ndarray:
    """Create a 2D Gaussian heatmap centered at (cx, cy). Coordinates are in heatmap space."""
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)[:, None]
    hm = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    return hm.astype(np.float32)


def heatmap_argmax(heatmaps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return coordinates and confidence for heatmaps with shape [C,H,W]."""
    c, h, w = heatmaps.shape
    flat = heatmaps.reshape(c, -1)
    idx = flat.argmax(axis=1)
    conf = flat.max(axis=1)
    ys = idx // w
    xs = idx % w
    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    return coords, conf.astype(np.float32)
