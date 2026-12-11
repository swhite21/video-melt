"""File / camera I/O around the pure signal core (OpenCV + soundfile)."""

from __future__ import annotations

import math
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


class VideoRecorder:
    """Streams frames to an mp4 at a fixed output rate. Each frame added is held
    until the next one, so the video runs on whatever clock the times come from
    (the audio clock for `decode`, the wall clock for `live rx`).

    If audio_path is given and ffmpeg is installed, close() muxes that audio in,
    starting at audio_offset seconds into it.
    """

    def __init__(self, path: str | Path, *, fps: float = 12.0, scale: int = 8, smooth: bool = False,
                 audio_path: str | Path | None = None, audio_offset: float = 0.0):
        self.path = Path(path)
        self.fps = fps
        self.scale = scale
        self.smooth = smooth
        self.audio_path = audio_path
        self.audio_offset = audio_offset
        self.tmp = self.path.with_suffix(".noaudio.mp4") if audio_path else self.path
        self.written = 0
        self._writer = None
        self._img: np.ndarray | None = None
        self._src: np.ndarray | None = None

    @property
    def started(self) -> bool:
        """True once a frame was added and the file is open."""
        return self._writer is not None

    def _fill(self, n: int) -> None:
        while self.written < n:
            self._writer.write(self._img)
            self.written += 1

    def add(self, frame: np.ndarray, t: float) -> None:
        """Show `frame` from t seconds after the start (t never goes back)."""
        import cv2

        if self._writer is not None:
            self._fill(math.ceil(t * self.fps - 1e-9))  # output frames before t keep the old frame
        if frame is not self._src:
            self._src = frame
            self._img = upscale(frame, self.scale, self.smooth)
        if self._writer is None:
            h, w = self._img.shape[:2]
            self._writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h),
                                           isColor=self._img.ndim == 3)
            if not self._writer.isOpened():
                raise RuntimeError(f"could not open video writer for {self.tmp}")

    def close(self, t_end: float) -> int:
        """Hold the last frame until t_end, finish the file and mux the audio. Returns frames written."""
        if self._writer is None:
            raise ValueError("no frames to write")
        self._fill(max(1, int(round(t_end * self.fps))))
        self._writer.release()
        self._writer = None
        if self.audio_path:
            if shutil.which("ffmpeg"):
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.tmp), "-ss", f"{self.audio_offset:.3f}",
                     "-i", str(self.audio_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                     "-shortest", str(self.path)],
                    check=True,
                )
                self.tmp.unlink(missing_ok=True)
            else:
                self.tmp.rename(self.path)
        return self.written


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
    if not frames:
        raise ValueError("no frames to write")
    t0 = frame_times[0]
    end = total_duration if total_duration is not None else frame_times[-1] + (
        (frame_times[-1] - frame_times[0]) / max(1, len(frames) - 1) if len(frames) > 1 else 1.0
    )
    rec = VideoRecorder(path, fps=out_fps, scale=scale, smooth=smooth, audio_path=audio_path, audio_offset=t0)
    for frame, t in zip(frames, frame_times):
        rec.add(frame, t - t0)
    return rec.close(end - t0)
