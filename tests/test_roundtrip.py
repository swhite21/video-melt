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


# --------------------------------------------------------------------------- stereo


def test_stereo_config():
    assert SignalConfig().stereo == "off" and SignalConfig().audio_channels == 1
    mono, st = get_preset("cassette"), get_preset("cassette-stereo")
    assert st.audio_channels == 2 and st.slots == mono.height // 2
    assert np.isclose(st.t_line, mono.t_line)
    assert st.t_frame < 0.55 * mono.t_frame  # ~2x fps
    # luma/chroma: colour at the speed of the grey picture
    cc = get_preset("cassette-color-stereo")
    assert np.isclose(cc.t_frame, get_preset("cassette").t_frame)
    with pytest.raises(ValueError):
        get_preset("cassette", stereo="chroma")  # chroma split needs colour
    with pytest.raises(ValueError):
        get_preset("cassette", stereo="both")


def test_stereo_frame_layout():
    cfg = get_preset("cassette-stereo")
    f = frame_frequencies(np.zeros((cfg.height, cfg.width)), cfg)
    assert f.shape == (int(round(cfg.t_frame * cfg.sample_rate)), 2)
    # shared timing: the sync tones are identical on both channels
    sync = f[:, 0] < cfg.f_black
    assert np.array_equal(sync, f[:, 1] < cfg.f_black)
    assert np.isclose(f.max(), cfg.f_black)


def test_stereo_needs_two_channels():
    cfg = get_preset("cassette-stereo")
    audio = encode_frames(_clip(cfg, 2), cfg)
    assert audio.shape[1] == 2 and audio.dtype == np.float32
    with pytest.raises(ValueError):
        decode(audio[:, 0], cfg)


@pytest.mark.parametrize("color,min_psnr", [("mono", 22), ("yuv", 20)])
def test_stereo_lines_odd_height(color, min_psnr):
    cfg = get_preset("cassette-stereo", width=32, height=25, color=color)
    assert cfg.slots == 13
    frames = _clip(cfg, 4)
    res = decode(encode_frames(frames, cfg), cfg)
    assert len(res.frames) == 4
    assert np.mean([_psnr(a, b) for a, b in zip(frames, res.frames)]) > min_psnr


def _kill_right(audio, cfg, frame_index):
    """Replace the right channel by hiss for one frame, like a dead track (sync stays on the left)."""
    y = audio.copy()
    a = int((cfg.leader + frame_index * cfg.t_frame) * cfg.sample_rate)
    b = int((cfg.leader + (frame_index + 1) * cfg.t_frame) * cfg.sample_rate)
    y[a:b, 1] = np.random.default_rng(0).normal(0, 0.05, b - a)
    return y


def test_stereo_lines_right_dropout_hits_odd_lines():
    cfg = get_preset("cassette-stereo")
    frames = [np.full((cfg.height, cfg.width), 0.2), np.full((cfg.height, cfg.width), 0.8)]
    res = decode(_kill_right(encode_frames(frames, cfg), cfg, 1), cfg)
    assert len(res.frames) == 2, res.stats
    last = res.frames[-1]
    even, odd = last[::2, 2:-2], last[1::2, 2:-2]
    assert abs(even.mean() - 0.8) < 0.08 and even.std() < 0.05  # left channel: even lines are fine
    assert odd.std() > 0.2  # right channel lost: odd lines are snow


def test_stereo_chroma_right_dropout_keeps_luma():
    """Losing the right channel in luma/chroma mode wrecks the colour but keeps the picture."""
    cfg = get_preset("cassette-color-stereo")
    f = np.zeros((cfg.height, cfg.width, 3))
    f[..., 0], f[..., 1], f[..., 2] = 0.7, 0.4, 0.4
    f *= np.linspace(0.3, 1.0, cfg.width)[None, :, None]  # horizontal brightness ramp
    res = decode(_kill_right(encode_frames([f, f], cfg), cfg, 1), cfg)
    assert len(res.frames) == 2, res.stats
    src_y = rgb_to_yuv(f)[0]
    ok_y, ok_u, _ = rgb_to_yuv(res.frames[0])
    bad_y, bad_u, _ = rgb_to_yuv(res.frames[1])
    assert np.corrcoef(bad_y.ravel(), src_y.ravel())[0, 1] > 0.7  # luma (left) survives
    assert abs(bad_u.mean() - ok_u.mean()) > 0.1  # colour (right) is noise


@pytest.mark.parametrize("preset", ["cassette-stereo", "cassette-color-stereo"])
def test_stereo_tape_sim_with_azimuth_still_decodes(preset):
    cfg = get_preset(preset)
    n = int(round(6.0 / cfg.t_frame))  # ~6 s of signal, like the mono colour test
    frames = _clip(cfg, n)
    y = degrade(encode_frames(frames, cfg), cfg.sample_rate,
                TapeParams(speed=0.99, wow_depth=0.008, hiss_db=-30, dropouts_per_min=20, azimuth_ms=0.15))
    assert y.ndim == 2 and y.shape[1] == 2
    res = decode(y, cfg)
    # a dropout over a VSYNC before the first lock loses that frame, as in mono
    assert n - 2 <= len(res.frames) <= n + 1, res.stats
    for f in res.frames:
        assert f.shape == frames[0].shape
        assert np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1


def test_tape_sim_mono_unchanged_by_stereo_support():
    """The stereo tape path must not change what mono degradation produces."""
    cfg = get_preset("cassette-lofi")
    audio = encode_frames(_clip(cfg, 2), cfg)
    p = TapeParams(dropouts_per_min=30)
    mono = degrade(audio, cfg.sample_rate, p)
    both = degrade(np.stack([audio, audio], axis=1), cfg.sample_rate, p)
    assert len(both) == len(mono)  # one shared transport
    # same warp: without hiss the two channels of a duplicated signal stay identical
    quiet = degrade(np.stack([audio, audio], axis=1), cfg.sample_rate, TapeParams(hiss_db=None))
    assert np.array_equal(quiet[:, 0], quiet[:, 1])
