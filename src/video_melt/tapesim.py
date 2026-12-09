"""Cheap cassette-tape degradation simulator (numpy + scipy).

Used by examples/tape_sim.py and the test suite so glitches can be explored
without a tape deck. Not part of the pure-numpy signal core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps


@dataclass
class TapeParams:
    speed: float = 1.0  # constant speed error, e.g. 1.015 = 1.5 % fast
    wow_depth: float = 0.004  # fractional speed variation of the slow wobble
    wow_rate: float = 0.6  # Hz
    flutter_depth: float = 0.0015
    flutter_rate: float = 9.0  # Hz
    drift_depth: float = 0.002  # random slow speed wander
    hiss_db: float = -32.0  # noise level relative to full scale (RMS, dBFS)
    dropouts_per_min: float = 6.0
    dropout_ms: tuple[float, float] = (20.0, 250.0)
    dropout_depth: float = 0.05  # gain inside a dropout
    lowpass_hz: float | None = 9000.0
    highpass_hz: float | None = 60.0
    saturation: float = 1.5  # tanh drive; 0 disables
    seed: int | None = 0


def speed_warp(x: np.ndarray, sr: int, p: TapeParams, rng: np.random.Generator) -> np.ndarray:
    """Variable-speed playback: read the input at a time-varying rate."""
    n_out = int(len(x) / p.speed)
    t = np.arange(n_out) / sr
    rate = p.speed * (
        1
        + p.wow_depth * np.sin(2 * np.pi * p.wow_rate * t + rng.uniform(0, 2 * np.pi))
        + p.flutter_depth * np.sin(2 * np.pi * p.flutter_rate * t + rng.uniform(0, 2 * np.pi))
    )
    if p.drift_depth > 0:
        k = max(4, int(len(t) / sr * 2))
        knots = rng.normal(0, p.drift_depth, k)
        rate *= 1 + np.interp(t, np.linspace(0, t[-1] if len(t) else 1, k), knots)
    pos = np.concatenate(([0.0], np.cumsum(rate[:-1])))
    pos = pos[pos < len(x) - 1]
    return np.interp(pos, np.arange(len(x)), x)


def add_dropouts(x: np.ndarray, sr: int, p: TapeParams, rng: np.random.Generator) -> np.ndarray:
    y = x.copy()
    minutes = len(x) / sr / 60
    count = rng.poisson(p.dropouts_per_min * minutes)
    for _ in range(count):
        dur = int(rng.uniform(*p.dropout_ms) / 1000 * sr)
        start = int(rng.uniform(0, max(1, len(x) - dur)))
        y[start:start + dur] *= dropout_envelope(dur, sr, p.dropout_depth)
    return y


def dropout_envelope(n: int, sr: int, depth: float) -> np.ndarray:
    ramp = min(n // 3, int(0.005 * sr))
    env = np.full(n, depth)
    if ramp > 0:
        r = np.linspace(1, depth, ramp)
        env[:ramp] = r
        env[-ramp:] = r[::-1]
    return env


def degrade(x: np.ndarray, sr: int, p: TapeParams | None = None) -> np.ndarray:
    """Apply the full tape chain to a mono float signal; returns float32."""
    p = p or TapeParams()
    rng = np.random.default_rng(p.seed)
    y = np.asarray(x, dtype=np.float64)
    y = speed_warp(y, sr, p, rng)
    if p.saturation > 0:
        y = np.tanh(p.saturation * y) / np.tanh(p.saturation)
    if p.highpass_hz:
        y = sps.sosfilt(sps.butter(2, p.highpass_hz, "highpass", fs=sr, output="sos"), y)
    if p.lowpass_hz and p.lowpass_hz < sr / 2:
        y = sps.sosfilt(sps.butter(4, p.lowpass_hz, "lowpass", fs=sr, output="sos"), y)
    if p.dropouts_per_min > 0:
        y = add_dropouts(y, sr, p, rng)
    if p.hiss_db is not None and p.hiss_db > -120:
        y = y + rng.normal(0, 10 ** (p.hiss_db / 20), len(y))
    return np.clip(y, -1, 1).astype(np.float32)
