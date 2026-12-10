"""Audio -> frames FM raster decoder. Pure numpy, no I/O.

Pipeline:
  1. Band-limited analytic signal (FFT Hilbert transform, processed in
     overlapping blocks so long recordings don't blow up memory).
  2. Instantaneous frequency = d(phase)/dt, smoothed with a moving average of
     roughly one pixel; envelope = |analytic|.
  3. Sync detection: runs where the frequency is below the black level (and the
     envelope says there is signal) are sync pulses. Long runs that dip below the
     vsync/hsync midpoint are frame syncs (VSYNC + line 0's HSYNC).
  4. Optional speed / pitch compensation from the measured sync frequency and
     the median line period.
  5. A flywheel state machine assigns each sync to a line number using the gap
     since the previous sync and an adaptive line-period estimate, so timing
     errors become skew and warp instead of total loss of lock. Lines whose
     sync was lost are read at the predicted position; frames whose VSYNC was
     lost are emitted when the line counter wraps.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .color import chroma_upsample, yuv_to_rgb
from .config import SignalConfig


# --------------------------------------------------------------------------- DSP helpers

def _band_mask(n: int, sr: float, lo: float, hi: float) -> np.ndarray:
    """One-sided (analytic) band-pass mask with raised-cosine edges."""
    f = np.fft.fftfreq(n, 1.0 / sr)
    mask = np.zeros(n)
    pos = f > 0
    mask[pos] = 2.0
    mask[0] = 1.0
    taper = max(50.0, 0.1 * (hi - lo))
    # low edge
    m = pos & (f < lo)
    mask[m] = 2.0 * 0.5 * (1 + np.cos(np.pi * np.clip((lo - f[m]) / taper, 0, 1)))
    # high edge
    m = pos & (f > hi)
    mask[m] = 2.0 * 0.5 * (1 + np.cos(np.pi * np.clip((f[m] - hi) / taper, 0, 1)))
    mask[0] = 0.0
    return mask


def analytic_signal(x: np.ndarray, sr: float, lo: float, hi: float,
                    block: int = 1 << 17, overlap: int = 4096) -> np.ndarray:
    """Band-limited analytic signal, computed in overlapping FFT blocks."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.complex128)
    if n <= block:
        return np.fft.ifft(np.fft.fft(x) * _band_mask(n, sr, lo, hi))
    out = np.empty(n, dtype=np.complex128)
    hop = block - 2 * overlap
    mask = _band_mask(block, sr, lo, hi)
    win_start = -overlap
    while True:
        a = max(0, win_start)
        b = min(n, win_start + block)
        seg = np.zeros(block)
        seg[a - win_start:b - win_start] = x[a:b]
        z = np.fft.ifft(np.fft.fft(seg) * mask)
        keep_a = win_start + overlap
        keep_b = min(n, keep_a + hop)
        out[max(0, keep_a):keep_b] = z[max(0, keep_a) - win_start:keep_b - win_start]
        if keep_b >= n:
            break
        win_start += hop
    return out


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average (same length as input)."""
    w = int(max(1, w))
    if w == 1 or len(x) == 0:
        return np.asarray(x, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    n = len(x)
    i = np.arange(n)
    a = np.clip(i - w // 2, 0, n)
    b = np.clip(i - w // 2 + w, 0, n)
    return (cs[b] - cs[a]) / np.maximum(b - a, 1)


def demodulate(x: np.ndarray, cfg: SignalConfig, smooth: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (instantaneous frequency in Hz, amplitude envelope), one value per sample.

    `smooth` scales the moving-average window (1.0 ~= one pixel).
    """
    sr = cfg.sample_rate
    lo = 0.5 * cfg.f_vsync
    hi = min(cfg.f_white * 1.25 + cfg.pixel_rate * 0.5, 0.97 * sr / 2)
    z = analytic_signal(x, sr, lo, hi)
    if len(z) < 2:
        return np.zeros(len(z)), np.abs(z)
    dphi = np.angle(z[1:] * np.conj(z[:-1]))
    freq = np.concatenate(([dphi[0]], dphi)) * sr / (2 * np.pi)
    w = max(2, int(round(smooth * sr / cfg.pixel_rate)))
    freq = moving_average(freq, w)
    env = moving_average(np.abs(z), max(w, int(sr / cfg.f_vsync)))
    return freq, env


# --------------------------------------------------------------------------- sync detection

@dataclass
class SyncEvent:
    start: int  # sample index where the sync run starts
    end: int  # sample index where it ends (start of porch)
    kind: str  # "v" (frame) or "h" (line)
    freq: float  # median frequency inside the run


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def detect_syncs(freq: np.ndarray, env: np.ndarray, cfg: SignalConfig) -> list[SyncEvent]:
    sr = cfg.sample_rate
    sync_thr = 0.5 * (cfg.f_hsync + cfg.f_black)
    v_thr = 0.5 * (cfg.f_vsync + cfg.f_hsync)
    live = env[env > 1e-6]
    amp_thr = 0.2 * float(np.median(live)) if len(live) else np.inf
    mask = (freq < sync_thr) & (freq > 0.3 * cfg.f_vsync) & (env > amp_thr)
    starts, ends = _runs(mask)
    if len(starts) == 0:
        return []
    # close tiny gaps caused by noise spikes inside a sync pulse
    gap_tol = 0.25 * cfg.t_hsync * sr
    ms, me = [starts[0]], [ends[0]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - me[-1] <= gap_tol:
            me[-1] = e
        else:
            ms.append(s)
            me.append(e)
    events: list[SyncEvent] = []
    min_h = 0.5 * cfg.t_hsync * sr
    min_v = 0.5 * cfg.t_vsync * sr
    for s, e in zip(ms, me):
        length = e - s
        if length < min_h:
            continue
        seg = freq[s:e]
        vcount = int(np.count_nonzero(seg < v_thr))
        kind = "v" if vcount >= min_v else "h"
        core = seg[len(seg) // 4: max(len(seg) // 4 + 1, 3 * len(seg) // 4)]
        events.append(SyncEvent(int(s), int(e), kind, float(np.median(core))))
    return events


def estimate_pitch(events: list[SyncEvent], cfg: SignalConfig) -> float:
    """Ratio of measured to nominal sync frequency (1.0 == no pitch change)."""
    h = [ev.freq for ev in events if ev.kind == "h" and ev.end - ev.start < 3 * cfg.t_hsync * cfg.sample_rate]
    if len(h) < 4:
        return 1.0
    return float(np.median(h) / cfg.f_hsync)


def estimate_line_period(events: list[SyncEvent], cfg: SignalConfig) -> float:
    """Median spacing (samples) between consecutive syncs that look one line apart."""
    nominal = cfg.t_line * cfg.sample_rate
    ends = np.array([ev.end for ev in events])
    if len(ends) < 3:
        return nominal
    d = np.diff(ends)
    d = d[(d > 0.7 * nominal) & (d < 1.4 * nominal)]
    if len(d) < 3:
        return nominal
    return float(np.median(d))


# --------------------------------------------------------------------------- frame assembly

@dataclass
class DecodeResult:
    frames: list[np.ndarray]  # each (height, width) float32 in [0, 1]; (height, width, 3) RGB in yuv mode
    frame_starts: list[int]  # sample index where each frame began
    sample_rate: int
    stats: dict = field(default_factory=dict)

    @property
    def frame_times(self) -> list[float]:
        return [s / self.sample_rate for s in self.frame_starts]


def decode(
    x: np.ndarray,
    cfg: SignalConfig,
    *,
    hold: bool = True,
    speed_comp: bool = True,
    smooth: float = 1.0,
) -> DecodeResult:
    """Decode a mono signal into frames.

    hold:       lines that never arrive keep the previous frame's content
                (datamosh-style smearing) instead of going black.
    speed_comp: estimate pitch shift from the sync tones and correct
                brightness; line timing is always tracked adaptively.
    smooth:     frequency smoothing window in pixels; >1 = softer/less noisy.
    """
    cfg.validate()
    sr = cfg.sample_rate
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    freq, env = demodulate(x, cfg, smooth)
    fcfg = cfg
    events = detect_syncs(freq, env, fcfg)
    pitch = 1.0
    if speed_comp:
        p = estimate_pitch(events, cfg)
        if 0.75 < p < 1.33 and abs(p - 1) > 0.002:
            pitch = p
            fcfg = replace(cfg, f_vsync=cfg.f_vsync * p, f_hsync=cfg.f_hsync * p,
                           f_black=cfg.f_black * p, f_white=cfg.f_white * p)
            events = detect_syncs(freq, env, fcfg)

    W, H = cfg.width, cfg.height
    N = len(freq)
    T_nom = cfg.t_line * sr
    T_global = estimate_line_period(events, cfg)
    lo_T, hi_T = 0.8 * T_global, 1.25 * T_global
    cs = np.concatenate(([0.0], np.cumsum(freq)))
    grid = np.arange(N + 1, dtype=np.float64)
    fb, fspan = fcfg.f_black, fcfg.f_white - fcfg.f_black
    color = cfg.color == "yuv"
    C = cfg.channels
    Wc = cfg.chroma_width
    t_y = cfg.t_porch  # luma starts after the porch
    t_u = t_y + cfg.t_pixels
    t_v = t_u + cfg.t_chroma

    def read_segment(sync_end: float, T_est: float, offset: float, dur: float, n_cells: int) -> np.ndarray:
        """Mean value of each of n_cells cells of the segment starting `offset` s after the sync."""
        # sample the central part of each pixel cell: less smear from neighbours and
        # from the next segment's (or line's sync pulse) bleeding into the last pixel
        centre = (np.arange(n_cells) + 0.5) / n_cells
        half = 0.3 / n_cells
        sc = T_est / T_nom
        start = sync_end + offset * sr * sc
        span = dur * sr * sc
        a = np.clip(start + span * (centre - half), 0, N)
        b = np.clip(start + span * (centre + half), 0, N)
        widths = b - a
        diff = np.interp(b, grid, cs) - np.interp(a, grid, cs)
        means = np.where(widths > 1e-9, diff / np.maximum(widths, 1e-9), fb)
        return np.clip((means - fb) / fspan, 0.0, 1.0)

    def read_line(sync_end: float, T_est: float) -> np.ndarray:
        luma = read_segment(sync_end, T_est, t_y, cfg.t_pixels, W)
        if not color:
            return luma.astype(np.float32)
        cu = chroma_upsample(read_segment(sync_end, T_est, t_u, cfg.t_chroma, Wc), W)
        cv = chroma_upsample(read_segment(sync_end, T_est, t_v, cfg.t_chroma, Wc), W)
        return yuv_to_rgb(luma, cu, cv).astype(np.float32)

    frames: list[np.ndarray] = []
    starts: list[int] = []
    shape = (H, W, C) if color else (H, W)
    prev = np.zeros(shape, dtype=np.float32)
    st = dict(cur=None, written=None, line=0, from_vsync=False, start=0)
    n_flywheel_lines = 0
    n_flywheel_frames = 0
    n_sync_lines = 0

    def emit():
        nonlocal prev
        cur = st["cur"]
        if cur is not None and st["written"].any():
            if not hold:
                cur[~st["written"]] = 0.0
            frames.append(cur.copy())
            starts.append(int(st["start"]))
            prev = cur.copy()
        st["cur"] = None

    def new_frame(start: int, from_vsync: bool):
        st["cur"] = prev.copy() if hold else np.zeros(shape, dtype=np.float32)
        st["written"] = np.zeros(H, dtype=bool)
        st["line"] = 0
        st["from_vsync"] = from_vsync
        st["start"] = start

    def put_line(values: np.ndarray, at: float):
        nonlocal n_flywheel_frames
        if st["line"] >= H:
            emit()
            n_flywheel_frames += 1
            carry = st["line"] - H
            new_frame(int(at - carry * T_est), from_vsync=False)
            st["line"] = carry
        st["cur"][st["line"]] = values
        st["written"][st["line"]] = True

    locked = False
    last_end = 0.0
    T_est = T_global
    for ev in events:
        if ev.kind == "v":
            if locked and st["cur"] is not None:
                if st["from_vsync"] or st["written"].sum() >= H // 2:
                    emit()
            new_frame(ev.start, from_vsync=True)
            locked = True
            last_end = float(ev.end)
            put_line(read_line(last_end, T_est), last_end)
            n_sync_lines += 1
            continue
        if not locked:
            continue
        gap = ev.end - last_end
        n = int(round(gap / T_est))
        if n < 1:
            continue  # spurious sync inside a line
        if n > H + 2:
            emit()
            locked = False
            continue
        step = gap / n
        if lo_T <= step <= hi_T and abs(step - T_est) < 0.15 * T_est:
            T_est = 0.8 * T_est + 0.2 * step
        for k in range(1, n):
            st["line"] += 1
            at = last_end + k * step
            put_line(read_line(at, T_est), at)
            n_flywheel_lines += 1
        st["line"] += 1
        put_line(read_line(float(ev.end), T_est), float(ev.end))
        n_sync_lines += 1
        last_end = float(ev.end)
    if locked:
        emit()

    stats = dict(
        frames=len(frames),
        vsyncs=sum(1 for e in events if e.kind == "v"),
        hsyncs=sum(1 for e in events if e.kind == "h"),
        sync_lines=n_sync_lines,
        flywheel_lines=n_flywheel_lines,
        flywheel_frames=n_flywheel_frames,
        pitch=pitch,
        line_period_ratio=T_global / T_nom,
        channels=C,
    )
    return DecodeResult(frames, starts, sr, stats)
