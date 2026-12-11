import cv2
import numpy as np
import pytest

from video_melt import live
from video_melt.core import get_preset, iter_encode
from video_melt.io import VideoRecorder
from video_melt.synthetic import synthetic_frame


def _read_all(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(img)


def test_recorder_holds_frames_on_the_clock(tmp_path):
    black = np.zeros((6, 8), np.float32)
    white = np.ones((6, 8), np.float32)
    rec = VideoRecorder(tmp_path / "r.mp4", fps=10, scale=4)
    assert not rec.started
    rec.add(black, 0.0)
    rec.add(white, 0.5)  # black for output frames 0-4
    rec.add(white, 0.7)  # same frame again: nothing changes
    assert rec.close(1.0) == 10
    imgs = _read_all(tmp_path / "r.mp4")
    assert len(imgs) == 10 and imgs[0].shape[:2] == (24, 32)
    means = [img.mean() for img in imgs]
    assert max(means[:5]) < 30 and min(means[5:]) > 220


def test_recorder_needs_a_frame(tmp_path):
    with pytest.raises(ValueError):
        VideoRecorder(tmp_path / "r.mp4").close(1.0)


def test_live_rx_records(tmp_path, monkeypatch):
    """Drive `live.receive` with a fake input device that delivers a short encode at once."""
    cfg = get_preset("clean-fast")
    frames = (synthetic_frame(i * cfg.t_frame, cfg.width, cfg.height) for i in range(6))
    audio = np.concatenate(list(iter_encode(frames, cfg))).astype(np.float32)

    class FakeStream:
        def __init__(self, samplerate, channels, dtype, device, callback):
            self.cb, self.channels = callback, channels

        def __enter__(self):
            for i in range(0, len(audio), 1024):
                chunk = audio[i:i + 1024, None].repeat(self.channels, axis=1)
                self.cb(chunk, len(chunk), None, None)
            return self

        def __exit__(self, *exc):
            return False

    class FakeSd:
        InputStream = FakeStream

    keys = iter([-1] * 7 + [ord("q")])
    monkeypatch.setattr(live, "_sd", lambda: FakeSd)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: next(keys))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(live.shutil, "which", lambda _: None)  # no ffmpeg: audio stays a WAV

    out = tmp_path / "live.mp4"
    live.receive(cfg, record=str(out), with_audio=True)
    imgs = _read_all(out)
    assert len(imgs) >= 3
    assert imgs[-1].shape[:2] == (cfg.height * 8, cfg.width * 8)
    assert imgs[-1].std() > 10  # a decoded picture, not the black start frame
    import soundfile as sf

    x, sr = sf.read(tmp_path / "live.wav")
    assert sr == cfg.sample_rate and len(x) == len(audio)
