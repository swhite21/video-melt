import cv2
import numpy as np
import soundfile as sf

from video_melt.cli import main
from video_melt.synthetic import synthetic_frame


def _write_video(path, n=40, fps=10, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        g = (synthetic_frame(i / fps, size[0], size[1]) * 255).astype(np.uint8)
        w.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    w.release()


def test_cli_encode_decode(tmp_path):
    vid = tmp_path / "in.mp4"
    _write_video(vid)
    wav = tmp_path / "out.wav"
    assert main(["encode", str(vid), "-o", str(wav), "--preset", "cassette-lofi"]) == 0
    x, sr = sf.read(wav)
    assert sr == 44100 and len(x) > sr * 3
    out = tmp_path / "out.mp4"
    frames = tmp_path / "frames"
    assert main(["decode", str(wav), "-o", str(out), "--preset", "cassette-lofi", "--frames-dir", str(frames)]) == 0
    assert out.exists() and out.stat().st_size > 0
    pngs = sorted(frames.glob("*.png"))
    # 4 s of source at ~2.25 fps -> ~9 frames
    assert 7 <= len(pngs) <= 11
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and cap.read()[0]


def test_cli_synthetic_source(tmp_path):
    wav = tmp_path / "s.wav"
    assert main(["encode", "synthetic", "-o", str(wav), "--preset", "clean-fast", "--max-frames", "5"]) == 0
    assert main(["decode", str(wav), "--preset", "clean-fast", "--frames-dir", str(tmp_path / "f")]) == 0
    assert len(list((tmp_path / "f").glob("*.png"))) == 5


def test_cli_color(tmp_path):
    wav = tmp_path / "c.wav"
    assert main(["encode", "synthetic", "-o", str(wav), "--preset", "cassette-color", "--max-frames", "3"]) == 0
    out = tmp_path / "c.mp4"
    assert main(["decode", str(wav), "--preset", "cassette-color", "-o", str(out),
                 "--frames-dir", str(tmp_path / "f")]) == 0
    pngs = sorted((tmp_path / "f").glob("*.png"))
    assert len(pngs) == 3
    img = cv2.imread(str(pngs[0]), cv2.IMREAD_UNCHANGED)
    assert img.ndim == 3 and img.shape[2] == 3
    assert np.abs(img[..., 0].astype(int) - img[..., 2].astype(int)).mean() > 10  # actually coloured
    assert out.exists() and out.stat().st_size > 0
    # --color on top of a mono preset works too
    assert main(["encode", "synthetic", "-o", str(wav), "--preset", "cassette-lofi", "--color", "yuv",
                 "--max-frames", "2"]) == 0
    assert main(["decode", str(wav), "--preset", "cassette-lofi", "--color", "yuv",
                 "--frames-dir", str(tmp_path / "g")]) == 0
    assert len(list((tmp_path / "g").glob("*.png"))) == 2


def test_cli_stereo(tmp_path):
    wav = tmp_path / "s.wav"
    assert main(["encode", "synthetic", "-o", str(wav), "--preset", "cassette-stereo", "--max-frames", "4"]) == 0
    x, sr = sf.read(wav, always_2d=True)
    assert x.shape[1] == 2
    assert main(["decode", str(wav), "--preset", "cassette-stereo", "--frames-dir", str(tmp_path / "f")]) == 0
    assert len(list((tmp_path / "f").glob("*.png"))) == 4
    # a mono file can't be decoded with a stereo format
    mono = tmp_path / "m.wav"
    sf.write(mono, x.mean(axis=1), sr)
    assert main(["decode", str(mono), "--preset", "cassette-stereo"]) == 1
    # luma/chroma on top of a mono colour preset
    assert main(["encode", "synthetic", "-o", str(wav), "--preset", "cassette-color", "--stereo", "chroma",
                 "--max-frames", "2"]) == 0
    assert main(["decode", str(wav), "--preset", "cassette-color", "--stereo", "chroma",
                 "--frames-dir", str(tmp_path / "g")]) == 0
    assert len(list((tmp_path / "g").glob("*.png"))) == 2
