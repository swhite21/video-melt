"""Pure-numpy signal core (no file, camera or audio-device I/O)."""

from .config import PRESETS, SignalConfig, get_preset
from .decode import DecodeResult, decode, demodulate
from .encode import StreamEncoder, encode_frames, frame_frequencies, iter_encode

__all__ = [
    "PRESETS", "SignalConfig", "get_preset", "DecodeResult", "decode", "demodulate",
    "StreamEncoder", "encode_frames", "frame_frequencies", "iter_encode",
]
