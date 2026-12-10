#!/usr/bin/env python3
"""Write golden fixtures from the Python reference for the Rust/wasm port.

    python scripts/make_golden.py            # -> wasm/tests/fixtures/
    cargo test --manifest-path wasm/Cargo.toml

Arrays are raw little-endian float32/float64 files; manifest.json describes the cases.
Stereo audio and frequency tracks are stored interleaved, shape (n, audio_channels).
The fixtures are generated (gitignored), never edited by hand.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_melt.core import PRESETS, decode, encode_frames, frame_frequencies  # noqa: E402
from video_melt.synthetic import synthetic_clip  # noqa: E402
from video_melt.tapesim import TapeParams, degrade, dropout_envelope  # noqa: E402

OUT = ROOT / "wasm" / "tests" / "fixtures"


def save(name: str, arr, dtype) -> str:
    np.asarray(arr, dtype=dtype).astype(dtype).tofile(OUT / name)
    return name


def decode_case(case: str, audio: np.ndarray, cfg, **opts) -> dict:
    res = decode(audio, cfg, **opts)
    frames = np.stack(res.frames) if res.frames else np.zeros((0, cfg.height, cfg.width, cfg.channels), np.float32)
    return dict(
        name=case,
        config=asdict(cfg),
        audio_channels=cfg.audio_channels,
        audio=save(f"{case}.audio.f32", audio, "<f4"),
        options=dict(hold=opts.get("hold", True), speed_comp=opts.get("speed_comp", True),
                     smooth=opts.get("smooth", 1.0)),
        decoded=save(f"{case}.decoded.f32", frames, "<f4"),
        starts=[int(s) for s in res.frame_starts],
        stats=res.stats,
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict = dict(encode=[], decode=[], butter=[])

    # --- encode parity + clean decode, every preset -----------------------------------
    for name, cfg in PRESETS.items():
        frames = synthetic_clip(4, cfg.width, cfg.height, fps=cfg.realtime_fps, color=cfg.color == "yuv")
        audio = encode_frames(frames, cfg)
        manifest["encode"].append(dict(
            name=name,
            config=asdict(cfg),
            audio_channels=cfg.audio_channels,
            n_frames=len(frames),
            frames=save(f"enc_{name}.frames.f32", np.stack(frames), "<f4"),
            audio=save(f"enc_{name}.audio.f32", audio, "<f4"),
            freqs0=save(f"enc_{name}.freqs0.f64", frame_frequencies(frames[0], cfg), "<f8"),
        ))
        manifest["decode"].append(decode_case(f"dec_{name}", audio.astype(np.float32), cfg))

    # --- degraded: 1.5 % fast, dropout, hiss (same recipe as test_roundtrip) ------------
    cfg = PRESETS["cassette"]
    frames = synthetic_clip(8, cfg.width, cfg.height, fps=cfg.realtime_fps)
    audio = encode_frames(frames, cfg).astype(np.float64)
    sr = cfg.sample_rate
    speed = 1.015
    pos = np.arange(0, len(audio) - 1, speed)
    y = np.interp(pos, np.arange(len(audio)), audio)
    start = int((cfg.leader + 3.4 * cfg.t_frame) / speed * sr)
    dur = int(0.12 * sr)
    y[start:start + dur] *= dropout_envelope(dur, sr, 0.02)
    y += np.random.default_rng(1).normal(0, 0.03, len(y))
    y = y.astype(np.float32)
    manifest["decode"].append(decode_case("dec_degraded", y, cfg))
    manifest["decode"].append(decode_case("dec_degraded_nohold", y, cfg, hold=False))
    manifest["decode"].append(decode_case("dec_degraded_nocomp_smooth", y, cfg, speed_comp=False, smooth=2.5))

    # --- the Python tape sim output, decoded by both implementations --------------------
    cfg = PRESETS["cassette-lofi"]
    frames = synthetic_clip(10, cfg.width, cfg.height, fps=cfg.realtime_fps)
    audio = encode_frames(frames, cfg)
    trashed = TapeParams(speed=0.985, wow_depth=0.012, flutter_depth=0.004, drift_depth=0.006, hiss_db=-22,
                         dropouts_per_min=25, dropout_ms=(30, 600), lowpass_hz=6000, saturation=3.0)
    manifest["decode"].append(decode_case("dec_tape_trashed", degrade(audio, cfg.sample_rate, trashed), cfg))

    # --- colour through the Python tape sim, and with speed comp off ----------------------
    cfg = PRESETS["cassette-color"]
    frames = synthetic_clip(6, cfg.width, cfg.height, fps=cfg.realtime_fps, color=True)
    worn = degrade(encode_frames(frames, cfg), cfg.sample_rate,
                   TapeParams(speed=0.99, wow_depth=0.008, hiss_db=-30, dropouts_per_min=20))
    manifest["decode"].append(decode_case("dec_color_tape", worn, cfg))
    manifest["decode"].append(decode_case("dec_color_tape_nocomp", worn, cfg, speed_comp=False))

    # --- stereo through the Python tape sim (shared transport, azimuth skew) ---------------
    cfg = PRESETS["cassette-stereo"]
    frames = synthetic_clip(10, cfg.width, cfg.height, fps=cfg.realtime_fps)
    worn = degrade(encode_frames(frames, cfg), cfg.sample_rate,
                   TapeParams(speed=0.99, wow_depth=0.008, hiss_db=-30, dropouts_per_min=20, azimuth_ms=0.15))
    manifest["decode"].append(decode_case("dec_stereo_tape", worn, cfg))

    # --- stereo luma/chroma with the right channel dead (hiss) for one frame ---------------
    cfg = PRESETS["cassette-color-stereo"]
    frames = synthetic_clip(4, cfg.width, cfg.height, fps=cfg.realtime_fps, color=True)
    audio = encode_frames(frames, cfg)
    a = int((cfg.leader + 1.5 * cfg.t_frame) * cfg.sample_rate)
    b = int((cfg.leader + 2.5 * cfg.t_frame) * cfg.sample_rate)
    audio[a:b, 1] = np.random.default_rng(3).normal(0, 0.05, b - a)
    manifest["decode"].append(decode_case("dec_stereo_chroma_dropout", audio, cfg))

    # --- long signal: blockwise analytic signal path ------------------------------------
    cfg = PRESETS["clean-fast"]
    frames = synthetic_clip(20, cfg.width, cfg.height, fps=cfg.realtime_fps)
    manifest["decode"].append(decode_case("dec_long", encode_frames(frames, cfg), cfg))

    # --- custom config at 22.05 kHz -----------------------------------------------------
    cfg = replace(PRESETS["cassette"], width=32, height=24, sample_rate=22050, pixel_rate=3000.0)
    frames = synthetic_clip(4, cfg.width, cfg.height, fps=cfg.realtime_fps)
    manifest["decode"].append(decode_case("dec_custom", encode_frames(frames, cfg), cfg))

    # --- Butterworth filters used by the tape sim ---------------------------------------
    x = np.random.default_rng(7).normal(0, 0.3, 8192)
    save("butter_input.f64", x, "<f8")
    for i, (order, fc, btype, fs) in enumerate([(2, 60.0, "highpass", 44100), (4, 9000.0, "lowpass", 44100),
                                                 (4, 6000.0, "lowpass", 44100), (4, 12000.0, "lowpass", 48000),
                                                 (2, 60.0, "highpass", 22050)]):
        sos = sps.butter(order, fc, btype, fs=fs, output="sos")
        manifest["butter"].append(dict(order=order, cutoff=fc, btype=btype, fs=fs, sos=sos.tolist(),
                                       output=save(f"butter_{i}.f64", sps.sosfilt(sos, x), "<f8")))

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest['encode'])} encode, {len(manifest['decode'])} decode, "
          f"{len(manifest['butter'])} filter fixtures -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
