"""Frame -> audio FM raster encoder. Pure numpy, no I/O."""

from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np

from .config import SignalConfig


def frame_frequencies(frame: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    """Instantaneous-frequency track (Hz, one value per sample) for one frame.

    `frame` is a (height, width) array of luminance in [0, 1].
    Segment boundaries are placed on a continuous time axis and rounded, so
    fractional durations do not accumulate drift within a frame.
    """
    frame = np.asarray(frame, dtype=np.float64)
    if frame.shape != (cfg.height, cfg.width):
        raise ValueError(f"frame shape {frame.shape} != {(cfg.height, cfg.width)}")
    frame = np.clip(frame, 0.0, 1.0)
    sr = cfg.sample_rate
    n_total = int(round(cfg.t_frame * sr))
    out = np.empty(n_total, dtype=np.float64)

    def idx(t: float) -> int:
        return min(n_total, int(round(t * sr)))

    span = cfg.f_white - cfg.f_black
    t = 0.0
    a, b = idx(t), idx(t + cfg.t_vsync)
    out[a:b] = cfg.f_vsync
    t += cfg.t_vsync
    xp = np.arange(cfg.width)
    for row in frame:
        a, b = idx(t), idx(t + cfg.t_hsync)
        out[a:b] = cfg.f_hsync
        t += cfg.t_hsync
        a, b = idx(t), idx(t + cfg.t_porch)
        out[a:b] = cfg.f_black
        t += cfg.t_porch
        a, b = idx(t), idx(t + cfg.t_pixels)
        n = b - a
        if n > 0:
            # sample the line at the centre of each audio sample, linear interp between pixels
            u = (np.arange(n) + 0.5) / n * cfg.width - 0.5
            out[a:b] = cfg.f_black + span * np.interp(u, xp, row)
        t += cfg.t_pixels
    return out


def fm_synth(freqs: np.ndarray, cfg: SignalConfig, phase: float = 0.0) -> tuple[np.ndarray, float]:
    """Phase-continuous sine synthesis. Returns (samples, end_phase)."""
    dphi = 2.0 * np.pi * freqs / cfg.sample_rate
    ph = phase + np.cumsum(dphi)
    start = np.concatenate(([phase], ph[:-1]))
    end_phase = float(ph[-1] % (2 * np.pi)) if len(ph) else phase
    return (cfg.amplitude * np.sin(start)).astype(np.float32), end_phase


class StreamEncoder:
    """Stateful encoder: feed frames one at a time, get audio chunks back.

    Keeps the oscillator phase continuous between frames (used by live mode and
    mirrors how an AudioWorklet port would work).
    """

    def __init__(self, cfg: SignalConfig):
        cfg.validate()
        self.cfg = cfg
        self.phase = 0.0

    def tone(self, freq: float, seconds: float) -> np.ndarray:
        n = int(round(seconds * self.cfg.sample_rate))
        samples, self.phase = fm_synth(np.full(n, freq), self.cfg, self.phase)
        return samples

    def leader(self) -> np.ndarray:
        return self.tone(self.cfg.f_black, self.cfg.leader)

    def encode_frame(self, frame: np.ndarray) -> np.ndarray:
        samples, self.phase = fm_synth(frame_frequencies(frame, self.cfg), self.cfg, self.phase)
        return samples


def iter_encode(frames: Iterable[np.ndarray], cfg: SignalConfig) -> Iterator[np.ndarray]:
    enc = StreamEncoder(cfg)
    yield enc.leader()
    for f in frames:
        yield enc.encode_frame(f)
    yield enc.leader()


def encode_frames(frames: Iterable[np.ndarray], cfg: SignalConfig) -> np.ndarray:
    """Encode an iterable of (H, W) luminance frames into one mono float32 signal."""
    return np.concatenate(list(iter_encode(frames, cfg)))
