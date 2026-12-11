"""EXPERIMENTAL live modes (needs the optional `sounddevice` extra and a display).

    video-melt live tx --source 0      # webcam -> audio output (line out)
    video-melt live rx                  # audio input -> decoded preview window
    video-melt live rx --record out.mp4 # ...and record what it shows

Run tx and rx in two terminals to loop through a pedal chain, mixer or a
tape deck in monitor mode. These have not been tested in CI.
"""

from __future__ import annotations

import collections
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .core import SignalConfig, StreamEncoder, decode
from .io import VideoRecorder, read_frames, upscale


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


def receive(cfg: SignalConfig, device=None, scale: int = 8, smooth: float = 1.0, channel: int = 0,
            record: str | None = None, record_fps: float = 12.0, with_audio: bool = False) -> None:
    """Decode the input live into a preview window. `record`: also save the picture as it is
    shown to this mp4 (wall-clock timing); `with_audio` adds the received audio (needs ffmpeg,
    otherwise it is kept as a WAV next to the video)."""
    import cv2

    sd = _sd()
    sr = cfg.sample_rate
    window = int(2.5 * cfg.t_frame * sr)
    stereo = cfg.audio_channels == 2
    buf: collections.deque = collections.deque()
    buf_len = [0]
    lock = threading.Lock()
    taped: queue.SimpleQueue | None = queue.SimpleQueue() if record and with_audio else None

    def callback(indata, frames, t, status):  # audio thread
        chunk = indata[:, :2].copy() if stereo else indata[:, channel].copy()
        if taped is not None:
            taped.put(chunk)
        with lock:
            buf.append(chunk)
            buf_len[0] += frames
            while buf_len[0] - len(buf[0]) > window:
                buf_len[0] -= len(buf.popleft())

    print(f"[live rx] {cfg.describe()}  (q to stop)")
    shape = (cfg.height, cfg.width, 3) if cfg.color == "yuv" else (cfg.height, cfg.width)
    shown = np.zeros(shape, dtype=np.float32)
    rec = wav = None
    audio_path = None
    if record:
        if with_audio:
            import soundfile as sf

            audio_path = Path(record).with_suffix(".wav")
            wav = sf.SoundFile(audio_path, "w", samplerate=sr, channels=2 if stereo else 1, subtype="PCM_16")
        rec = VideoRecorder(record, fps=record_fps, scale=scale, audio_path=audio_path)
        print(f"[live rx] recording -> {record}")
    t0 = time.monotonic()
    try:
        with sd.InputStream(samplerate=sr, channels=2 if stereo else max(1, channel + 1), dtype="float32",
                            device=device, callback=callback):
            t0 = time.monotonic()
            while True:
                time.sleep(cfg.t_frame / 3)
                with lock:
                    x = np.concatenate(list(buf)) if buf else np.zeros((0, 2) if stereo else 0, dtype=np.float32)
                if len(x) > cfg.t_frame * sr:
                    res = decode(x, cfg, smooth=smooth)
                    complete = [f for f, s in zip(res.frames, res.frame_starts) if s + cfg.t_frame * sr <= len(x)]
                    if complete:
                        shown = complete[-1]
                if rec is not None:
                    rec.add(shown, time.monotonic() - t0)
                    while wav is not None and not taped.empty():
                        wav.write(taped.get())
                cv2.imshow("video-melt rx", upscale(shown, scale))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if wav is not None:
            while not taped.empty():
                wav.write(taped.get())
            wav.close()
        if rec is not None:
            secs = time.monotonic() - t0
            if rec.started:
                rec.close(secs)
                print(f"[live rx] saved {secs:.1f} s -> {record}")
                if audio_path and audio_path.exists() and not shutil.which("ffmpeg"):
                    print(f"[live rx] ffmpeg not found: the audio is in {audio_path}")
                elif audio_path:
                    audio_path.unlink(missing_ok=True)
