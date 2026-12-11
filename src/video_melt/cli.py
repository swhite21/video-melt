"""`video-melt` command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .core import PRESETS, STEREO_MODES, SignalConfig, decode, get_preset, iter_encode


def _add_signal_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("signal format (must match between encode and decode)")
    g.add_argument("--preset", default="cassette", choices=sorted(PRESETS))
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--sample-rate", type=int, help="encode only; decode uses the file's rate")
    g.add_argument("--pixel-rate", type=float, help="pixels per second along a line")
    g.add_argument("--f-vsync", type=float)
    g.add_argument("--f-hsync", type=float)
    g.add_argument("--f-black", type=float)
    g.add_argument("--f-white", type=float)
    g.add_argument("--color", choices=["mono", "yuv"], help="yuv: colour (luma + half-width chroma per line)")
    g.add_argument("--stereo", choices=list(STEREO_MODES),
                   help="two-channel audio: lines (L/R carry alternate lines, ~2x fps) or "
                        "chroma (L = luma, R = colour; needs --color yuv)")


def _cfg(a: argparse.Namespace, sample_rate: int | None = None) -> SignalConfig:
    return get_preset(
        a.preset,
        width=a.width, height=a.height,
        sample_rate=sample_rate or a.sample_rate,
        pixel_rate=a.pixel_rate,
        f_vsync=a.f_vsync, f_hsync=a.f_hsync, f_black=a.f_black, f_white=a.f_white,
        color=a.color, stereo=a.stereo,
    )


def cmd_encode(a: argparse.Namespace) -> int:
    import soundfile as sf

    from .io import read_frames
    from .synthetic import synthetic_frame, synthetic_frame_rgb

    cfg = _cfg(a)
    print(f"[encode] {cfg.describe()}", file=sys.stderr)
    if a.source == "synthetic":
        n = a.max_frames or int((a.duration or 10.0) / cfg.t_frame)
        synth = synthetic_frame_rgb if cfg.color == "yuv" else synthetic_frame
        frames = (synth(i * cfg.t_frame, cfg.width, cfg.height) for i in range(n))
    else:
        frames = read_frames(a.source, cfg, mode=a.mode, every=a.every, start=a.start,
                             max_frames=a.max_frames, duration=a.duration)
    n_frames = -2  # leader + trailer chunks
    total = 0
    with sf.SoundFile(a.output, "w", samplerate=cfg.sample_rate, channels=cfg.audio_channels, subtype=a.subtype) as f:
        for chunk in iter_encode(frames, cfg):
            f.write(chunk)
            n_frames += 1
            total += len(chunk)
            if n_frames > 0 and n_frames % 10 == 0:
                print(f"  {n_frames} frames, {total / cfg.sample_rate:.1f} s", file=sys.stderr)
    print(f"[encode] wrote {max(n_frames, 0)} frames, {total / cfg.sample_rate:.1f} s -> {a.output}", file=sys.stderr)
    return 0


def cmd_decode(a: argparse.Namespace) -> int:
    from .io import pick_channel, read_audio, upscale, write_video

    data, sr = read_audio(a.input)
    cfg = _cfg(a, sample_rate=sr)
    print(f"[decode] {cfg.describe()}", file=sys.stderr)
    if cfg.audio_channels == 2:
        if data.shape[1] < 2:
            print("[decode] this is a stereo format, but the file has one channel", file=sys.stderr)
            return 1
        if a.channel != "mix":
            print("[decode] --channel is ignored for stereo formats", file=sys.stderr)
        x = data[:, :2]
    else:
        x = pick_channel(data, a.channel)
    res = decode(x, cfg, hold=not a.no_hold, speed_comp=not a.no_speed_comp, smooth=a.smooth)
    print(f"[decode] stats: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.stats.items()})}",
          file=sys.stderr)
    if not res.frames:
        print("[decode] no frames found (wrong preset? signal too quiet?)", file=sys.stderr)
        return 1
    if a.frames_dir:
        import cv2

        d = Path(a.frames_dir)
        d.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(res.frames):
            cv2.imwrite(str(d / f"frame_{i:05d}.png"), upscale(fr, a.scale, a.smooth_upscale))
    if a.output:
        n = write_video(a.output, res.frames, res.frame_times, out_fps=a.out_fps, scale=a.scale,
                        smooth=a.smooth_upscale, total_duration=len(x) / sr,
                        audio_path=a.input if a.with_audio else None)
        print(f"[decode] wrote {len(res.frames)} decoded frames as {n} video frames -> {a.output}", file=sys.stderr)
    return 0


def cmd_presets(a: argparse.Namespace) -> int:
    for name, cfg in PRESETS.items():
        print(f"{name:14s} {cfg.describe()}")
    return 0


def cmd_live(a: argparse.Namespace) -> int:
    from . import live

    if a.live_cmd == "devices":
        live.list_devices()
        return 0
    cfg = _cfg(a)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    if a.live_cmd == "tx":
        live.transmit(cfg, a.source, device=device, preview=not a.no_preview)
    else:
        live.receive(cfg, device=device, scale=a.scale, smooth=a.smooth, channel=a.channel,
                     record=a.record, record_fps=a.out_fps, with_audio=a.with_audio)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="video-melt", description="Video -> FM raster audio -> video, for glitch art.")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="video file / webcam -> WAV")
    e.add_argument("source", help="video file, webcam index (e.g. 0), or 'synthetic'")
    e.add_argument("-o", "--output", required=True, help="output .wav")
    e.add_argument("--mode", choices=["realtime", "every"], default="realtime",
                   help="realtime: sample the source on the audio clock; every: encode every Nth frame (slow-mo)")
    e.add_argument("--every", type=int, default=1)
    e.add_argument("--start", type=float, default=0.0, help="start offset in the source (s)")
    e.add_argument("--duration", type=float, help="stop after this many seconds of audio")
    e.add_argument("--max-frames", type=int)
    e.add_argument("--subtype", default="PCM_16", help="soundfile subtype, e.g. PCM_16, PCM_24, FLOAT")
    _add_signal_args(e)
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", help="WAV -> mp4 (and/or PNG frames)")
    d.add_argument("input", help="input audio file (wav/flac/aiff...)")
    d.add_argument("-o", "--output", help="output .mp4")
    d.add_argument("--frames-dir", help="also dump decoded frames as PNGs here")
    d.add_argument("--channel", default="mix", help="mix | left | right | <index> (mono formats only)")
    d.add_argument("--no-hold", action="store_true", help="missing lines go black instead of keeping the old frame")
    d.add_argument("--no-speed-comp", action="store_true", help="don't correct brightness for pitch/speed shift")
    d.add_argument("--smooth", type=float, default=1.0, help="frequency smoothing in pixels (higher = softer)")
    d.add_argument("--scale", type=int, default=8, help="output upscaling factor")
    d.add_argument("--smooth-upscale", action="store_true", help="bilinear instead of nearest-neighbour upscale")
    d.add_argument("--out-fps", type=float, default=12.0)
    d.add_argument("--with-audio", action="store_true", help="mux the input audio into the mp4 (needs ffmpeg)")
    _add_signal_args(d)
    d.set_defaults(func=cmd_decode)

    pr = sub.add_parser("presets", help="list signal presets")
    pr.set_defaults(func=cmd_presets)

    lv = sub.add_parser("live", help="EXPERIMENTAL: real-time webcam -> audio out, audio in -> preview")
    lsub = lv.add_subparsers(dest="live_cmd", required=True)
    tx = lsub.add_parser("tx", help="webcam/video -> audio output device")
    tx.add_argument("--source", default="0")
    tx.add_argument("--device", help="output device index or name (see `live devices`)")
    tx.add_argument("--no-preview", action="store_true")
    _add_signal_args(tx)
    rx = lsub.add_parser("rx", help="audio input device -> decoded preview window")
    rx.add_argument("--device", help="input device index or name")
    rx.add_argument("--channel", type=int, default=0, help="input channel (mono formats only)")
    rx.add_argument("--smooth", type=float, default=1.0)
    rx.add_argument("--scale", type=int, default=8, help="preview and recording upscaling factor")
    rx.add_argument("--record", metavar="OUT.mp4", help="also record the decoded picture, as shown, to this mp4")
    rx.add_argument("--out-fps", type=float, default=12.0, help="frame rate of the --record video")
    rx.add_argument("--with-audio", action="store_true",
                    help="mux the received audio into the --record video (needs ffmpeg, else it is kept as a .wav)")
    _add_signal_args(rx)
    lsub.add_parser("devices", help="list audio devices")
    lv.set_defaults(func=cmd_live)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
