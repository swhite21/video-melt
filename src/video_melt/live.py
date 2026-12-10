"""EXPERIMENTAL live modes (needs the optional `sounddevice` extra and a display).

    video-melt live tx --source 0      # webcam -> audio output (line out)
    video-melt live rx                  # audio input -> decoded preview window

Run tx and rx in two terminals to loop through a pedal chain, mixer or a
tape deck in monitor mode. These have not been tested in CI.
"""

from __future__ import annotations

import collections
import threading
import time

import numpy as np

from .core import SignalConfig, StreamEncoder, decode
from .io import read_frames, upscale


def _sd():
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - depends on host
        raise SystemExit("live mode needs sounddevice: pip install 'video-melt[live]'") from exc
    return sd


def list_devices() -> None:
    print(_sd().query_devices())


def transmit(cfg: SignalConfig, source: str = "0", device=None, preview: bool = True, scale: int = 6) -> None:
    import cv2

    sd = _sd()
    enc = StreamEncoder(cfg)
    print(f"[live tx] {cfg.describe()}  (Ctrl+C / q to stop)")
    with sd.OutputStream(samplerate=cfg.sample_rate, channels=cfg.audio_channels, dtype="float32",
                         device=device) as out:
        nch = cfg.audio_channels
        out.write(enc.leader().reshape(-1, nch))
        for frame in read_frames(source, cfg, mode="realtime"):
            if preview:
                cv2.imshow("video-melt tx", upscale(frame, scale))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            out.write(enc.encode_frame(frame).reshape(-1, nch))  # blocks: paces the loop
    cv2.destroyAllWindows()


def receive(cfg: SignalConfig, device=None, scale: int = 8, smooth: float = 1.0, channel: int = 0) -> None:
    import cv2

    sd = _sd()
    sr = cfg.sample_rate
    window = int(2.5 * cfg.t_frame * sr)
    stereo = cfg.audio_channels == 2
    buf: collections.deque = collections.deque()
    buf_len = [0]
    lock = threading.Lock()

    def callback(indata, frames, t, status):  # audio thread
        with lock:
            buf.append(indata[:, :2].copy() if stereo else indata[:, channel].copy())
            buf_len[0] += frames
            while buf_len[0] - len(buf[0]) > window:
                buf_len[0] -= len(buf.popleft())

    print(f"[live rx] {cfg.describe()}  (q to stop)")
    shape = (cfg.height, cfg.width, 3) if cfg.color == "yuv" else (cfg.height, cfg.width)
    shown = np.zeros(shape, dtype=np.float32)
    with sd.InputStream(samplerate=sr, channels=2 if stereo else max(1, channel + 1), dtype="float32",
                        device=device, callback=callback):
        while True:
            time.sleep(cfg.t_frame / 3)
            with lock:
                x = np.concatenate(list(buf)) if buf else np.zeros((0, 2) if stereo else 0, dtype=np.float32)
            if len(x) > cfg.t_frame * sr:
                res = decode(x, cfg, smooth=smooth)
                complete = [f for f, s in zip(res.frames, res.frame_starts) if s + cfg.t_frame * sr <= len(x)]
                if complete:
                    shown = complete[-1]
            cv2.imshow("video-melt rx", upscale(shown, scale))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
