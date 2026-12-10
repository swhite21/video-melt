"""Signal format configuration and presets.

Pure Python (no numpy needed) so it can be mirrored 1:1 in a browser port.

Frame layout (mono, phase-continuous FM, all tones are sine waves)::

    | VSYNC (t_vsync @ f_vsync) | line 0 | line 1 | ... | line H-1 |

    line = | HSYNC (t_hsync @ f_hsync) | porch (t_porch @ f_black) | pixels (width / pixel_rate) |

Pixel luminance v in [0, 1] maps linearly to f_black + v * (f_white - f_black).
The VSYNC tone is immediately followed by line 0's HSYNC, so the decoder sees
one long "below black" run whose end marks the start of line 0's porch.
Ordering of frequencies: f_vsync < f_hsync < f_black < f_white.

Colour (``color="yuv"``) keeps the same mono channel and sync structure; each line
carries reduced-width chroma after the luma::

    line = | HSYNC | porch | Y (width px) | U (chroma_width px) | V (chroma_width px) |

Y, U and V are full-range BT.601 in [0, 1] (neutral chroma = 0.5) and use the same
black..white frequency mapping as luma, so chroma never reaches the sync band.

Stereo (``stereo="lines"`` or ``"chroma"``) uses two audio channels. Both carry the
same VSYNC / HSYNC / porch tones at the same moments (shared timing); only the
payload after the porch differs. The time between two HSYNCs is a *slot*::

    lines:   slot k  L = | HSYNC | porch | line 2k   payload   |
                     R = | HSYNC | porch | line 2k+1 payload   |    (ceil(H/2) slots)
    chroma:  slot y  L = | HSYNC | porch | Y (width px)        |
                     R = | HSYNC | porch | U (chroma_width) | V (chroma_width) |

A line payload is Y, or Y U V in colour. A lane shorter than the slot is padded
with the black tone (also used for the missing line 2k+1 when the height is odd).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class SignalConfig:
    width: int = 64
    height: int = 48
    sample_rate: int = 44100
    f_vsync: float = 800.0
    f_hsync: float = 1200.0
    f_black: float = 1600.0
    f_white: float = 4000.0
    pixel_rate: float = 4000.0  # pixels per second along a line
    t_hsync: float = 0.003
    t_porch: float = 0.001
    t_vsync: float = 0.030
    amplitude: float = 0.7
    leader: float = 0.15  # seconds of black-level tone before the first / after the last frame
    color: str = "mono"  # "mono" (luma only) or "yuv" (luma + half-width U, V per line)
    stereo: str = "off"  # "off" (one channel), "lines" (L/R alternate lines) or "chroma" (L = Y, R = U+V)

    # ---- derived timing -------------------------------------------------
    @property
    def t_pixels(self) -> float:
        return self.width / self.pixel_rate

    @property
    def channels(self) -> int:
        """Values per pixel in frames given to / returned by the core (1 = luma, 3 = RGB)."""
        return 3 if self.color == "yuv" else 1

    @property
    def chroma_width(self) -> int:
        """Pixels per chroma (U or V) segment in yuv mode."""
        return max(1, self.width // 2)

    @property
    def t_chroma(self) -> float:
        """Duration of one chroma segment (0 in mono mode)."""
        return self.chroma_width / self.pixel_rate if self.color == "yuv" else 0.0

    @property
    def audio_channels(self) -> int:
        """Audio channels of the signal (1 = mono, 2 = stereo)."""
        return 1 if self.stereo == "off" else 2

    @property
    def slots(self) -> int:
        """Sync slots (HSYNC periods) per frame."""
        return (self.height + 1) // 2 if self.stereo == "lines" else self.height

    @property
    def t_payload(self) -> float:
        """Duration of the longest lane's payload after the porch."""
        if self.stereo == "chroma":
            return max(self.t_pixels, 2 * self.t_chroma)
        return self.t_pixels + 2 * self.t_chroma

    @property
    def t_line(self) -> float:
        """Duration of one slot: HSYNC to HSYNC (one line in mono)."""
        if self.stereo == "chroma":
            return self.t_hsync + self.t_porch + self.t_payload
        # same summation order as before stereo existed, so mono timing is bit-identical
        return self.t_hsync + self.t_porch + self.t_pixels + 2 * self.t_chroma

    @property
    def t_frame(self) -> float:
        return self.t_vsync + self.slots * self.t_line

    @property
    def realtime_fps(self) -> float:
        """Frames per second of audio when frames are sent back to back."""
        return 1.0 / self.t_frame

    def scaled(self, speed: float) -> "SignalConfig":
        """Config as it appears after playing the audio `speed` times faster
        (tape running fast / pitch-shift up): frequencies * speed, durations / speed."""
        return replace(
            self,
            f_vsync=self.f_vsync * speed,
            f_hsync=self.f_hsync * speed,
            f_black=self.f_black * speed,
            f_white=self.f_white * speed,
            pixel_rate=self.pixel_rate * speed,
            t_hsync=self.t_hsync / speed,
            t_porch=self.t_porch / speed,
            t_vsync=self.t_vsync / speed,
            leader=self.leader / speed,
        )

    def validate(self) -> None:
        if not (0 < self.f_vsync < self.f_hsync < self.f_black < self.f_white):
            raise ValueError("need 0 < f_vsync < f_hsync < f_black < f_white")
        if self.f_white >= self.sample_rate / 2:
            raise ValueError("f_white must be below Nyquist (sample_rate / 2)")
        if self.width < 2 or self.height < 2:
            raise ValueError("width/height must be >= 2")
        if self.t_vsync < 3 * self.t_hsync:
            raise ValueError("t_vsync should be at least 3x t_hsync so it is distinguishable")
        if self.color not in COLOR_MODES:
            raise ValueError(f"color must be one of {COLOR_MODES}")
        if self.stereo not in STEREO_MODES:
            raise ValueError(f"stereo must be one of {STEREO_MODES}")
        if self.stereo == "chroma" and self.color != "yuv":
            raise ValueError("stereo 'chroma' needs color 'yuv'")

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(t_line=self.t_line, t_frame=self.t_frame, realtime_fps=self.realtime_fps)
        return d

    def describe(self) -> str:
        return (
            f"{self.width}x{self.height} @ {self.sample_rate} Hz | "
            f"vsync {self.f_vsync:.0f} Hz, hsync {self.f_hsync:.0f} Hz, "
            f"black..white {self.f_black:.0f}..{self.f_white:.0f} Hz | "
            f"{self.pixel_rate:.0f} px/s, line {self.t_line * 1000:.2f} ms, "
            f"frame {self.t_frame:.3f} s ({self.realtime_fps:.2f} fps)"
            + (" | colour (yuv)" if self.color == "yuv" else "")
            + {"off": "", "lines": " | stereo (lines)", "chroma": " | stereo (luma/chroma)"}.get(self.stereo, "")
        )


COLOR_MODES = ("mono", "yuv")
STEREO_MODES = ("off", "lines", "chroma")

_CLEAN = dict(sample_rate=48000, f_vsync=1000.0, f_hsync=1500.0, f_black=2000.0, f_white=9000.0,
              pixel_rate=24000.0, t_hsync=0.0015, t_porch=0.0005, t_vsync=0.015)

PRESETS: dict[str, SignalConfig] = {
    # Survives a cassette deck: all energy roughly between 0.5 and 7 kHz.
    "cassette": SignalConfig(),
    # Smaller, faster frames for cassette: ~2.3 fps.
    "cassette-lofi": SignalConfig(width=40, height=30, t_vsync=0.025),
    # Clean digital path (DAW / lossless file), 48 kHz: ~2.2 fps.
    "clean": SignalConfig(
        width=96,
        height=72,
        sample_rate=48000,
        f_vsync=1000.0,
        f_hsync=1500.0,
        f_black=2000.0,
        f_white=9000.0,
        pixel_rate=24000.0,
        t_hsync=0.0015,
        t_porch=0.0005,
        t_vsync=0.015,
    ),
    # Small, fast clean-path picture: ~4.6 fps.
    "clean-fast": SignalConfig(
        width=64,
        height=48,
        sample_rate=48000,
        f_vsync=1000.0,
        f_hsync=1500.0,
        f_black=2000.0,
        f_white=9000.0,
        pixel_rate=24000.0,
        t_hsync=0.0012,
        t_porch=0.0004,
        t_vsync=0.012,
    ),
    # Bigger clean-path picture; slower (~1.0 s per frame).
    "clean-hires": SignalConfig(
        width=160,
        height=120,
        sample_rate=48000,
        f_vsync=1000.0,
        f_hsync=1500.0,
        f_black=2000.0,
        f_white=9000.0,
        pixel_rate=24000.0,
        t_hsync=0.0012,
        t_porch=0.0004,
        t_vsync=0.012,
    ),
    # Colour for cassette: luma + half-width chroma per line, ~1.0 s per frame.
    "cassette-color": SignalConfig(width=48, height=36, color="yuv"),
    # Colour for a clean digital path: ~1.4 fps.
    "clean-color": SignalConfig(
        width=96,
        height=72,
        sample_rate=48000,
        f_vsync=1000.0,
        f_hsync=1500.0,
        f_black=2000.0,
        f_white=9000.0,
        pixel_rate=24000.0,
        t_hsync=0.0015,
        t_porch=0.0005,
        t_vsync=0.015,
        color="yuv",
    ),
    # Stereo, L/R carry alternate lines: cassette picture at ~2 fps.
    "cassette-stereo": SignalConfig(stereo="lines"),
    # Stereo, L = luma, R = chroma: full cassette-size colour at mono speed (~1.0 s per frame).
    "cassette-color-stereo": SignalConfig(color="yuv", stereo="chroma"),
    # Stereo lines on a clean path: ~4.3 fps.
    "clean-stereo": SignalConfig(width=96, height=72, stereo="lines", **_CLEAN),
    # Stereo luma/chroma on a clean path: ~2.2 fps colour.
    "clean-color-stereo": SignalConfig(width=96, height=72, color="yuv", stereo="chroma", **_CLEAN),
}


def get_preset(name: str, **overrides) -> SignalConfig:
    try:
        cfg = PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
    overrides = {k: v for k, v in overrides.items() if v is not None}
    cfg = replace(cfg, **overrides)
    cfg.validate()
    return cfg
