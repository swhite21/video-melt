import numpy as np
import pytest

from video_melt.core import PRESETS, SignalConfig, decode, encode_frames, frame_frequencies, get_preset
from video_melt.core.color import rgb_to_yuv, yuv_to_rgb
from video_melt.synthetic import synthetic_clip
from video_melt.tapesim import TapeParams, degrade, dropout_envelope


def _clip(cfg, n=6):
    return synthetic_clip(n, cfg.width, cfg.height, fps=cfg.realtime_fps, color=cfg.color == "yuv")


def _psnr(a, b):
    mse = float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))
    return 10 * np.log10(1.0 / max(mse, 1e-12))


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_clean_roundtrip(preset):
    cfg = get_preset(preset)
    frames = _clip(cfg)
    audio = encode_frames(frames, cfg)
    assert audio.dtype == np.float32
    assert np.max(np.abs(audio)) <= 1.0
    res = decode(audio, cfg)
    assert len(res.frames) == len(frames)
    for src, out in zip(frames, res.frames):
        assert out.shape == src.shape
        assert _psnr(src, out) > 22, preset
        assert np.corrcoef(src.ravel(), out.ravel())[0, 1] > 0.95


def test_frame_duration_matches_config():
    cfg = get_preset("cassette")
    f = frame_frequencies(np.zeros((cfg.height, cfg.width)), cfg)
    assert abs(len(f) / cfg.sample_rate - cfg.t_frame) < 1e-3
    assert f.min() == cfg.f_vsync
    assert np.isclose(f.max(), cfg.f_black)  # all-black frame never exceeds black level


def test_custom_config_roundtrip():
    cfg = get_preset("cassette", width=32, height=24, sample_rate=22050, pixel_rate=3000.0)
    frames = _clip(cfg, 4)
    res = decode(encode_frames(frames, cfg), cfg)
    assert len(res.frames) == 4
    assert np.mean([_psnr(a, b) for a, b in zip(frames, res.frames)]) > 20


def test_degraded_noise_speed_dropout():
    """Noise + 1.5 % speed change + a hard dropout: still decodes about the
    right number of frames, and the picture is still recognisable."""
    cfg = get_preset("cassette")
    n = 8
    frames = _clip(cfg, n)
    audio = encode_frames(frames, cfg).astype(np.float64)
    sr = cfg.sample_rate
    # 1.5 % fast playback by resampling
    speed = 1.015
    pos = np.arange(0, len(audio) - 1, speed)
    y = np.interp(pos, np.arange(len(audio)), audio)
    # 120 ms dropout in the middle of frame 3
    start = int((cfg.leader + 3.4 * cfg.t_frame) / speed * sr)
    dur = int(0.12 * sr)
    y[start:start + dur] *= dropout_envelope(dur, sr, 0.02)
    # hiss
    y += np.random.default_rng(1).normal(0, 0.03, len(y))
    res = decode(y, cfg)
    assert abs(len(res.frames) - n) <= 1, res.stats
    assert 1.005 < res.stats["pitch"] < 1.03
    good = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for i, (a, b) in enumerate(zip(frames, res.frames)) if i != 3]
    assert np.median(good) > 0.8


def test_tape_sim_chain_does_not_break_decoder():
    cfg = get_preset("cassette-lofi")
    frames = _clip(cfg, 10)
    audio = encode_frames(frames, cfg)
    for params in [TapeParams(), TapeParams(speed=0.98, wow_depth=0.012, hiss_db=-20, dropouts_per_min=40)]:
        y = degrade(audio, cfg.sample_rate, params)
        res = decode(y, cfg)
        assert 8 <= len(res.frames) <= 12, res.stats
        for f in res.frames:
            assert f.shape == (cfg.height, cfg.width)
            assert np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1


def test_garbage_input_does_not_crash():
    cfg = get_preset("cassette")
    rng = np.random.default_rng(0)
    for x in [np.zeros(44100), rng.normal(0, 0.3, 44100 * 3), np.zeros(0), np.ones(1000) * 0.5]:
        res = decode(x, cfg)
        assert isinstance(res.frames, list)


def test_long_signal_blockwise_demod():
    """Signals longer than one FFT block are processed in overlapping blocks."""
    cfg = get_preset("clean-fast")
    frames = _clip(cfg, 20)  # ~4.5 s @ 48 kHz > 131072 samples
    res = decode(encode_frames(frames, cfg), cfg)
    assert len(res.frames) == 20
    assert np.mean([_psnr(a, b) for a, b in zip(frames, res.frames)]) > 22


def test_no_hold_blanks_missing_lines():
    cfg = get_preset("cassette-lofi")
    frames = [np.full((cfg.height, cfg.width), 0.8)] * 3
    audio = encode_frames(frames, cfg)
    # wipe the second half of the last frame (silence -> no syncs, no data)
    cut = int((cfg.leader + 2.5 * cfg.t_frame) * cfg.sample_rate)
    audio[cut:] = 0
    held = decode(audio, cfg, hold=True).frames[-1]
    blank = decode(audio, cfg, hold=False).frames[-1]
    assert held[-3:].mean() > 0.6
    assert blank[-3:].mean() < 0.1


# --------------------------------------------------------------------------- colour (yuv)

def test_color_config():
    assert SignalConfig().color == "mono"
    cfg = get_preset("cassette-color")
    assert cfg.channels == 3 and cfg.chroma_width == cfg.width // 2
    mono = get_preset("cassette-color", color="mono")
    assert np.isclose(cfg.t_line - mono.t_line, 2 * cfg.chroma_width / cfg.pixel_rate)
    with pytest.raises(ValueError):
        get_preset("cassette", color="rgb")


def test_yuv_conversion_roundtrip():
    rgb = np.random.default_rng(0).random((50, 3))
    assert np.allclose(yuv_to_rgb(*rgb_to_yuv(rgb)), rgb, atol=1e-4)
    y, u, v = rgb_to_yuv(np.array([0.5, 0.5, 0.5]))
    assert np.isclose(u, 0.5) and np.isclose(v, 0.5)


def test_color_frame_layout():
    cfg = get_preset("cassette-color")
    f = frame_frequencies(np.zeros((cfg.height, cfg.width, 3)), cfg)
    assert abs(len(f) / cfg.sample_rate - cfg.t_frame) < 1e-3
    assert f.min() == cfg.f_vsync
    # black has neutral chroma: mid-band, never below black (no false syncs)
    assert f.max() <= cfg.f_black + 0.5 * (cfg.f_white - cfg.f_black) + 1e-6
    with pytest.raises(ValueError):
        frame_frequencies(np.zeros((cfg.height, cfg.width)), cfg)


@pytest.mark.parametrize("preset", ["cassette-color", "clean-color"])
def test_color_patches_keep_their_hue(preset):
    cfg = get_preset(preset)
    frames = []
    for c in range(3):
        f = np.full((cfg.height, cfg.width, 3), 0.1)
        f[..., c] = 0.9
        frames.append(f)
    res = decode(encode_frames(frames, cfg), cfg)
    assert len(res.frames) == 3
    for c, out in enumerate(res.frames):
        mean = out[2:-2, 2:-2].reshape(-1, 3).mean(axis=0)
        assert np.argmax(mean) == c, mean
        assert mean[c] - np.delete(mean, c).max() > 0.5, mean


def test_color_tape_sim_still_decodes():
    cfg = get_preset("cassette-color")
    frames = _clip(cfg, 6)
    y = degrade(encode_frames(frames, cfg), cfg.sample_rate,
                TapeParams(speed=0.99, wow_depth=0.008, hiss_db=-30, dropouts_per_min=20))
    res = decode(y, cfg)
    assert 5 <= len(res.frames) <= 7, res.stats
    for f in res.frames:
        assert f.shape == (cfg.height, cfg.width, 3)
        assert np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1


def test_color_pitch_shift_without_speed_comp_shifts_hue():
    """Speeding the tape up without speed comp raises U and V together: a hue cast, not loss of lock."""
    cfg = get_preset("cassette-color")
    frames = [np.full((cfg.height, cfg.width, 3), 0.5)] * 4
    audio = encode_frames(frames, cfg).astype(np.float64)
    speed = 1.04
    y = np.interp(np.arange(0, len(audio) - 1, speed), np.arange(len(audio)), audio)
    res = decode(y, cfg, speed_comp=False)
    assert len(res.frames) == 4, res.stats
    _, u, v = rgb_to_yuv(res.frames[-1][2:-2, 2:-2].reshape(-1, 3).mean(axis=0))
    assert u > 0.53 and v > 0.53
    fixed = decode(y, cfg, speed_comp=True).frames[-1][2:-2, 2:-2].reshape(-1, 3).mean(axis=0)
    assert np.abs(fixed - 0.5).max() < 0.05, fixed
