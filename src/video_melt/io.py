"""File / camera I/O around the pure signal core (OpenCV + soundfile)."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .core.config import SignalConfig


def to_frame(frame_bgr: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    """Camera/video frame -> what the encoder takes: (H, W) luma, or (H, W, 3) RGB in yuv mode."""
    import cv2

    if cfg.color == "yuv":
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
        return small.astype(np.float32) / 255.0
    return to_luma(frame_bgr, cfg)


def to_luma(frame_bgr: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    import cv2

    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr
    small = cv2.resize(gray, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def is_webcam(source: str) -> bool:
    return str(source).isdigit()


def read_frames(
    source: str,
    cfg: SignalConfig,
    *,
    mode: str = "realtime",
    every: int = 1,
    start: float = 0.0,
    max_frames: int | None = None,
    duration: float | None = None,
) -> Iterator[np.ndarray]:
    """Yield frames from a video file or webcam index: (H, W) luminance, or
    (H, W, 3) RGB when cfg.color == "yuv".

    mode="realtime": pick the source frame that matches the audio clock, so the
        decoded video stays in sync with real time (motion is temporally
        sub-sampled to ~cfg.realtime_fps).
    mode="every": encode every `every`-th source frame back to back (audio
        becomes much longer than the source: slow-motion, nothing skipped).
    duration: stop after this many seconds of *audio*.
    """
    import cv2

    cap = cv2.VideoCapture(int(source) if is_webcam(source) else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source {source!r}")
    limit = max_frames
    if duration is not None:
        n = int(duration / cfg.t_frame)
        limit = n if limit is None else min(limit, n)
    try:
        if is_webcam(source):
            yield from _read_webcam(cap, cfg, limit)
            return
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        produced = 0
        src_idx = 0
        next_t = 0.0  # realtime mode: source time of the next frame to take
        while limit is None or produced < limit:
            ok, frame = cap.read()
            if not ok:
                break
            take = False
            if mode == "realtime":
                if src_idx / src_fps + 1e-9 >= next_t:
                    take = True
                    next_t += cfg.t_frame
            else:
                take = src_idx % max(1, every) == 0
            src_idx += 1
            if take:
                produced += 1
                yield to_frame(frame, cfg)
    finally:
        cap.release()


def _read_webcam(cap, cfg: SignalConfig, limit: int | None) -> Iterator[np.ndarray]:
    produced = 0
    t0 = time.monotonic()
    while limit is None or produced < limit:
        # wait until this frame's slot on the audio clock, draining stale frames
        target = t0 + produced * cfg.t_frame
        while time.monotonic() < target:
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        produced += 1
        yield to_frame(frame, cfg)


def write_wav(path: str | Path, samples: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    sf.write(str(path), samples, sr, subtype=subtype)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read audio as float32 (n, channels)."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, sr


def pick_channel(data: np.ndarray, channel: str = "mix") -> np.ndarray:
    """(n, channels) -> mono. channel: 'mix', 'left', 'right' or an index."""
    if data.shape[1] == 1 or channel == "mix":
        return data.mean(axis=1)
    if channel == "left":
        return data[:, 0]
    if channel == "right":
        return data[:, 1]
    return data[:, int(channel)]


def read_wav(path: str | Path, channel: str = "mix") -> tuple[np.ndarray, int]:
    """Read audio as mono float. channel: 'mix', 'left', 'right' or an index."""
    data, sr = read_audio(path)
    return pick_channel(data, channel), sr


def upscale(frame: np.ndarray, scale: int, smooth: bool = False) -> np.ndarray:
    """Frame in [0, 1] -> uint8 image for OpenCV: grey stays grey, RGB becomes BGR."""
    import cv2

    img = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    if img.ndim == 3:
        img = np.ascontiguousarray(img[..., ::-1])  # RGB -> BGR
    if scale > 1:
        h, w = img.shape[:2]
        interp = cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST
        img = cv2.resize(img, (w * scale, h * scale), interpolation=interp)
    return img


def write_video(
    path: str | Path,
    frames: list[np.ndarray],
    frame_times: list[float],
    *,
    out_fps: float = 12.0,
    scale: int = 8,
    smooth: bool = False,
    total_duration: float | None = None,
    audio_path: str | Path | None = None,
) -> int:
    """Write decoded frames to an mp4, holding each frame until the next one
    arrives so playback runs on the audio clock. Returns frames written.

    If audio_path is given and ffmpeg is installed, the (degraded) audio is
    muxed into the video.
    """
    import cv2

    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    h, w = frames[0].shape[:2]
    size = (w * scale, h * scale)
    t0 = frame_times[0]
    end = total_duration if total_duration is not None else frame_times[-1] + (
        (frame_times[-1] - frame_times[0]) / max(1, len(frames) - 1) if len(frames) > 1 else 1.0
    )
    n_out = max(1, int(round((end - t0) * out_fps)))
    tmp = path.with_suffix(".noaudio.mp4") if audio_path else path
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, size, isColor=frames[0].ndim == 3)
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {tmp}")
    times = np.asarray(frame_times)
    cache: dict[int, np.ndarray] = {}
    for j in range(n_out):
        t = t0 + j / out_fps
        k = int(np.searchsorted(times, t, side="right") - 1)
        k = max(0, min(k, len(frames) - 1))
        if k not in cache:
            cache.clear()
            cache[k] = upscale(frames[k], scale, smooth)
        writer.write(cache[k])
    writer.release()
    if audio_path:
        if shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ss", f"{t0:.3f}", "-i", str(audio_path),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                check=True,
            )
            tmp.unlink(missing_ok=True)
        else:
            tmp.rename(path)
    return n_out
