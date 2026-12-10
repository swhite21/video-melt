"""Colour conversion helpers for the yuv mode. Pure numpy.

Full-range BT.601 (JPEG) YCbCr with all components in [0, 1]; neutral chroma is 0.5.
"""

from __future__ import annotations

import numpy as np


def rgb_to_yuv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(..., 3) RGB in [0, 1] -> (Y, U, V), each (...) in [0, 1]."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
    v = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.clip(y, 0.0, 1.0), np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)


def yuv_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Y, U, V arrays of the same shape -> (..., 3) RGB clipped to [0, 1]."""
    du = np.asarray(u, dtype=np.float64) - 0.5
    dv = np.asarray(v, dtype=np.float64) - 0.5
    y = np.asarray(y, dtype=np.float64)
    r = y + 1.402 * dv
    g = y - 0.344136 * du - 0.714136 * dv
    b = y + 1.772 * du
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def box_downsample(row: np.ndarray, n: int) -> np.ndarray:
    """Area-average a row of len(row) pixels into n equal cells (any ratio)."""
    row = np.asarray(row, dtype=np.float64)
    w = len(row)
    cs = np.concatenate(([0.0], np.cumsum(row)))
    edges = np.arange(n + 1) * (w / n)
    integral = np.interp(edges, np.arange(w + 1, dtype=np.float64), cs)
    return np.diff(integral) / (w / n)


def chroma_upsample(cells: np.ndarray, width: int) -> np.ndarray:
    """n chroma cells -> width pixels, linear between cell centres (clamped at the edges)."""
    cells = np.asarray(cells, dtype=np.float64)
    n = len(cells)
    centres = (np.arange(n) + 0.5) * (width / n) - 0.5
    return np.interp(np.arange(width, dtype=np.float64), centres, cells)
