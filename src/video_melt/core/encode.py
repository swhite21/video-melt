"""Frame -> audio FM raster encoder. Pure numpy, no I/O."""

from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np

from .color import box_downsample, rgb_to_yuv
from .config import SignalConfig


def _slot_lanes(luma, cu, cv, cfg: SignalConfig) -> list[list]:
    """Payload of every slot: for each slot, one entry per audio channel (lane),
    each a list of (duration, row) pixel segments, or None for an empty (black) lane."""
    color = cu is not None

    def payload(y: int):
        if y >= cfg.height:
            return None
        if color:
            return [(cfg.t_pixels, luma[y]), (cfg.t_chroma, cu[y]), (cfg.t_chroma, cv[y])]
        return [(cfg.t_pixels, luma[y])]

    if cfg.stereo == "lines":
        return [[payload(2 * s), payload(2 * s + 1)] for s in range(cfg.slots)]
    if cfg.stereo == "chroma":
        return [[[(cfg.t_pixels, luma[y])], [(cfg.t_chroma, cu[y]), (cfg.t_chroma, cv[y])]]
                for y in range(cfg.height)]
    return [[payload(y)] for y in range(cfg.height)]


def frame_frequencies(frame: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    """Instantaneous-frequency track (Hz, one value per sample) for one frame.

    `frame` is a (height, width) array of luminance in [0, 1], or for
    ``cfg.color == "yuv"`` a (height, width, 3) RGB array in [0, 1].
    Returns shape (n,) for a mono config and (n, 2) (left, right) for stereo.
    Segment boundaries are placed on a continuous time axis and rounded, so
    fractional durations do not accumulate drift within a frame.
    """
    frame = np.asarray(frame, dtype=np.float64)
    color = cfg.color == "yuv"
    want = (cfg.height, cfg.width, 3) if color else (cfg.height, cfg.width)
    if frame.shape != want:
        raise ValueError(f"frame shape {frame.shape} != {want}")
    frame = np.clip(frame, 0.0, 1.0)
    if color:
        luma, cu, cv = rgb_to_yuv(frame)
        wc = cfg.chroma_width
        cu = np.stack([box_downsample(r, wc) for r in cu])
        cv = np.stack([box_downsample(r, wc) for r in cv])
    else:
        luma, cu, cv = frame, None, None
    sr = cfg.sample_rate
    n_total = int(round(cfg.t_frame * sr))
    n_lanes = cfg.audio_channels
    out = np.full((n_lanes, n_total), cfg.f_black, dtype=np.float64)

    def idx(t: float) -> int:
        return min(n_total, int(round(t * sr)))

    span = cfg.f_white - cfg.f_black

    def segment(lane: int, t: float, dur: float, row: np.ndarray) -> float:
        """Write one pixel segment starting at time t; returns the end time."""
        a, b = idx(t), idx(t + dur)
        n = b - a
        if n > 0:
            # sample the line at the centre of each audio sample, linear interp between pixels
            w = len(row)
            u = (np.arange(n) + 0.5) / n * w - 0.5
            out[lane, a:b] = cfg.f_black + span * np.interp(u, np.arange(w), row)
        return t + dur

    t = 0.0
    a, b = idx(t), idx(t + cfg.t_vsync)
    out[:, a:b] = cfg.f_vsync
    t += cfg.t_vsync
    for lanes in _slot_lanes(luma, cu, cv, cfg):
        a, b = idx(t), idx(t + cfg.t_hsync)
        out[:, a:b] = cfg.f_hsync
        t += cfg.t_hsync
        a, b = idx(t), idx(t + cfg.t_porch)
        out[:, a:b] = cfg.f_black
        t += cfg.t_porch
        ends = []
        for lane, segs in enumerate(lanes):
            tl = t
            for dur, row in segs or ():
                tl = segment(lane, tl, dur, row)
            ends.append(tl)
        t_end = max(ends)
        for lane, tl in enumerate(ends):  # pad shorter lanes with black
            out[lane, idx(tl):idx(t_end)] = cfg.f_black
        t = t_end
    return out[0] if n_lanes == 1 else out.T


def fm_synth(freqs: np.ndarray, cfg: SignalConfig, phase: float = 0.0) -> tuple[np.ndarray, float]:
    """Phase-continuous sine synthesis of one channel. Returns (samples, end_phase)."""
    dphi = 2.0 * np.pi * freqs / cfg.sample_rate
    ph = phase + np.cumsum(dphi)
    start = np.concatenate(([phase], ph[:-1]))
    end_phase = float(ph[-1] % (2 * np.pi)) if len(ph) else phase
    return (cfg.amplitude * np.sin(start)).astype(np.float32), end_phase


class StreamEncoder:
    """Stateful encoder: feed frames one at a time, get audio chunks back.

    Keeps the oscillator phase of every channel continuous between frames (used
    by live mode and mirrors how an AudioWorklet port would work). Chunks are
    (n,) float32 for a mono config and (n, 2) for stereo.
    """

    def __init__(self, cfg: SignalConfig):
        cfg.validate()
        self.cfg = cfg
        self.phases = [0.0] * cfg.audio_channels

    @property
    def phase(self) -> float:
        return self.phases[0]

    def _synth(self, freqs: np.ndarray) -> np.ndarray:
        """freqs (n,) or (n, channels) -> samples of the same shape."""
        if freqs.ndim == 1:
            freqs = np.repeat(freqs[:, None], len(self.phases), axis=1)
        cols = []
        for c in range(len(self.phases)):
            samples, self.phases[c] = fm_synth(freqs[:, c], self.cfg, self.phases[c])
            cols.append(samples)
        return cols[0] if len(cols) == 1 else np.stack(cols, axis=1)

    def tone(self, freq: float, seconds: float) -> np.ndarray:
        n = int(round(seconds * self.cfg.sample_rate))
        return self._synth(np.full(n, freq))

    def leader(self) -> np.ndarray:
        return self.tone(self.cfg.f_black, self.cfg.leader)

    def encode_frame(self, frame: np.ndarray) -> np.ndarray:
        return self._synth(frame_frequencies(frame, self.cfg))


def iter_encode(frames: Iterable[np.ndarray], cfg: SignalConfig) -> Iterator[np.ndarray]:
    enc = StreamEncoder(cfg)
    yield enc.leader()
    for f in frames:
        yield enc.encode_frame(f)
    yield enc.leader()


def encode_frames(frames: Iterable[np.ndarray], cfg: SignalConfig) -> np.ndarray:
    """Encode an iterable of (H, W) luminance frames (or (H, W, 3) RGB frames in
    yuv mode) into one float32 signal: (n,) mono, or (n, 2) for a stereo config."""
    return np.concatenate(list(iter_encode(frames, cfg)))
