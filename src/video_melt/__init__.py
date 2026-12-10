"""Video Melt: video -> FM raster audio -> (degrade it) -> video."""

from .core import PRESETS, SignalConfig, decode, encode_frames, get_preset

__version__ = "0.1.0"
__all__ = ["PRESETS", "SignalConfig", "decode", "encode_frames", "get_preset", "__version__"]
