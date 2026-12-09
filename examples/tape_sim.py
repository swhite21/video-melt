#!/usr/bin/env python3
"""Degrade a WAV like a worn cassette: wow/flutter, speed error, hiss,
dropouts, saturation, band-limiting. Lets you see glitch effects without
hardware.

    python examples/tape_sim.py in.wav out.wav                 # default "worn tape"
    python examples/tape_sim.py in.wav out.wav --preset trashed
    python examples/tape_sim.py in.wav out.wav --wow 0.01 --hiss -20 --dropouts 30
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import soundfile as sf

try:
    from video_melt.tapesim import TapeParams, degrade
except ImportError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from video_melt.tapesim import TapeParams, degrade

PRESETS = {
    "gentle": TapeParams(wow_depth=0.002, flutter_depth=0.0007, drift_depth=0.001, hiss_db=-42,
                         dropouts_per_min=1, lowpass_hz=12000, saturation=1.0),
    "worn": TapeParams(),
    "trashed": TapeParams(speed=0.985, wow_depth=0.012, flutter_depth=0.004, drift_depth=0.006, hiss_db=-22,
                          dropouts_per_min=25, dropout_ms=(30, 600), lowpass_hz=6000, saturation=3.0),
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--preset", choices=sorted(PRESETS), default="worn")
    p.add_argument("--speed", type=float, help="constant speed factor, e.g. 1.02")
    p.add_argument("--wow", type=float, help="wow depth (fraction, e.g. 0.005)")
    p.add_argument("--wow-rate", type=float, help="Hz")
    p.add_argument("--flutter", type=float, help="flutter depth (fraction)")
    p.add_argument("--flutter-rate", type=float, help="Hz")
    p.add_argument("--hiss", type=float, help="hiss level in dBFS RMS (e.g. -30)")
    p.add_argument("--dropouts", type=float, help="dropouts per minute")
    p.add_argument("--lowpass", type=float, help="lowpass cutoff Hz (0 disables)")
    p.add_argument("--saturation", type=float, help="tanh drive (0 disables)")
    p.add_argument("--seed", type=int, help="random seed (omit for the preset's fixed seed)")
    a = p.parse_args()

    params = PRESETS[a.preset]
    overrides = dict(speed=a.speed, wow_depth=a.wow, wow_rate=a.wow_rate, flutter_depth=a.flutter,
                     flutter_rate=a.flutter_rate, hiss_db=a.hiss, dropouts_per_min=a.dropouts,
                     lowpass_hz=a.lowpass, saturation=a.saturation, seed=a.seed)
    params = replace(params, **{k: v for k, v in overrides.items() if v is not None})
    if params.lowpass_hz == 0:
        params = replace(params, lowpass_hz=None)

    data, sr = sf.read(a.input, dtype="float32", always_2d=True)
    out = degrade(data.mean(axis=1), sr, params)
    sf.write(a.output, out, sr, subtype="PCM_16")
    print(f"{a.input} -> {a.output}  ({len(data) / sr:.1f}s -> {len(out) / sr:.1f}s, preset={a.preset})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
