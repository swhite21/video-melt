"""Synthetic test footage (pure numpy): moving gradient, bouncing disc, bars."""

from __future__ import annotations

import numpy as np


def synthetic_frame(t: float, width: int, height: int) -> np.ndarray:
    """One (height, width) luminance frame in [0, 1] at time t seconds."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    u, v = x / max(width - 1, 1), y / max(height - 1, 1)
    img = 0.15 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * (u + 0.15 * t)))  # drifting gradient
    cx = 0.5 + 0.3 * np.sin(2 * np.pi * 0.21 * t)
    cy = 0.5 + 0.3 * np.cos(2 * np.pi * 0.17 * t)
    r = 0.18
    disc = ((u - cx) * width / height) ** 2 + (v - cy) ** 2 < r * r
    img[disc] = 0.95
    bar = (v > 0.8) & (((u * 8 + t) % 2) < 1)  # scrolling checker bar at the bottom
    img[bar] = 0.05
    return np.clip(img, 0, 1)


def synthetic_clip(n_frames: int, width: int, height: int, fps: float = 2.0) -> list[np.ndarray]:
    return [synthetic_frame(i / fps, width, height) for i in range(n_frames)]
