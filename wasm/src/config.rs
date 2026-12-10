//! Signal format configuration and presets. Mirrors `src/video_melt/core/config.py`.
//!
//! Frame layout (mono, phase-continuous FM, all tones are sine waves):
//!
//! ```text
//! | VSYNC (t_vsync @ f_vsync) | line 0 | line 1 | ... | line H-1 |
//! line = | HSYNC (t_hsync @ f_hsync) | porch (t_porch @ f_black) | pixels (width / pixel_rate) |
//! ```
//!
//! In colour (`color: "yuv"`) each line also carries half-width chroma after the luma:
//! `| HSYNC | porch | Y (width px) | U (chroma_width px) | V (chroma_width px) |`.

use serde::{Deserialize, Serialize};

/// Picture mode. Serialised as `"mono"` / `"yuv"`, like Python's `color` string.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorMode {
    /// luma only
    #[default]
    Mono,
    /// luma + half-width U and V per line
    Yuv,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SignalConfig {
    pub width: usize,
    pub height: usize,
    pub sample_rate: u32,
    pub f_vsync: f64,
    pub f_hsync: f64,
    pub f_black: f64,
    pub f_white: f64,
    /// pixels per second along a line
    pub pixel_rate: f64,
    pub t_hsync: f64,
    pub t_porch: f64,
    pub t_vsync: f64,
    pub amplitude: f64,
    /// seconds of black-level tone before the first / after the last frame
    pub leader: f64,
    pub color: ColorMode,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            width: 64,
            height: 48,
            sample_rate: 44100,
            f_vsync: 800.0,
            f_hsync: 1200.0,
            f_black: 1600.0,
            f_white: 4000.0,
            pixel_rate: 4000.0,
            t_hsync: 0.003,
            t_porch: 0.001,
            t_vsync: 0.030,
            amplitude: 0.7,
            leader: 0.15,
            color: ColorMode::Mono,
        }
    }
}

impl SignalConfig {
    pub fn t_pixels(&self) -> f64 {
        self.width as f64 / self.pixel_rate
    }

    /// Values per pixel in frames given to / returned by the core (1 = luma, 3 = RGB).
    pub fn channels(&self) -> usize {
        if self.color == ColorMode::Yuv { 3 } else { 1 }
    }

    /// Pixels per chroma (U or V) segment in yuv mode.
    pub fn chroma_width(&self) -> usize {
        (self.width / 2).max(1)
    }

    /// Duration of one chroma segment (0 in mono mode).
    pub fn t_chroma(&self) -> f64 {
        if self.color == ColorMode::Yuv { self.chroma_width() as f64 / self.pixel_rate } else { 0.0 }
    }

    pub fn t_line(&self) -> f64 {
        self.t_hsync + self.t_porch + self.t_pixels() + 2.0 * self.t_chroma()
    }

    pub fn t_frame(&self) -> f64 {
        self.t_vsync + self.height as f64 * self.t_line()
    }

    /// Frames per second of audio when frames are sent back to back.
    pub fn realtime_fps(&self) -> f64 {
        1.0 / self.t_frame()
    }

    /// Config as it appears after playing the audio `speed` times faster.
    pub fn scaled(&self, speed: f64) -> Self {
        Self {
            f_vsync: self.f_vsync * speed,
            f_hsync: self.f_hsync * speed,
            f_black: self.f_black * speed,
            f_white: self.f_white * speed,
            pixel_rate: self.pixel_rate * speed,
            t_hsync: self.t_hsync / speed,
            t_porch: self.t_porch / speed,
            t_vsync: self.t_vsync / speed,
            leader: self.leader / speed,
            ..self.clone()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let finite = [
            self.f_vsync, self.f_hsync, self.f_black, self.f_white, self.pixel_rate,
            self.t_hsync, self.t_porch, self.t_vsync, self.amplitude, self.leader,
        ];
        if finite.iter().any(|v| !v.is_finite()) {
            return Err("all signal parameters must be finite numbers".into());
        }
        if !(0.0 < self.f_vsync && self.f_vsync < self.f_hsync && self.f_hsync < self.f_black && self.f_black < self.f_white) {
            return Err("need 0 < f_vsync < f_hsync < f_black < f_white".into());
        }
        if self.f_white >= self.sample_rate as f64 / 2.0 {
            return Err("f_white must be below Nyquist (sample_rate / 2)".into());
        }
        if self.width < 2 || self.height < 2 {
            return Err("width/height must be >= 2".into());
        }
        if self.t_vsync < 3.0 * self.t_hsync {
            return Err("t_vsync should be at least 3x t_hsync so it is distinguishable".into());
        }
        // Extra guards for the browser (the Python CLI would just run out of memory).
        if self.width > 2048 || self.height > 2048 {
            return Err("width/height must be <= 2048".into());
        }
        if self.pixel_rate <= 0.0 || self.t_hsync <= 0.0 || self.t_porch < 0.0 || self.leader < 0.0 {
            return Err("pixel_rate and t_hsync must be > 0, t_porch and leader >= 0".into());
        }
        if self.sample_rate < 1000 {
            return Err("sample_rate must be >= 1000".into());
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        let colour = if self.color == ColorMode::Yuv { " | colour (yuv)" } else { "" };
        format!(
            "{}x{} @ {} Hz | vsync {:.0} Hz, hsync {:.0} Hz, black..white {:.0}..{:.0} Hz | \
             {:.0} px/s, line {:.2} ms, frame {:.3} s ({:.2} fps){}",
            self.width,
            self.height,
            self.sample_rate,
            self.f_vsync,
            self.f_hsync,
            self.f_black,
            self.f_white,
            self.pixel_rate,
            self.t_line() * 1000.0,
            self.t_frame(),
            self.realtime_fps(),
            colour
        )
    }

    /// Like Python's `to_dict()`: all fields plus derived timing.
    pub fn to_json_value(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("config serialises");
        let m = v.as_object_mut().unwrap();
        m.insert("t_line".into(), self.t_line().into());
        m.insert("t_frame".into(), self.t_frame().into());
        m.insert("realtime_fps".into(), self.realtime_fps().into());
        v
    }
}

fn clean(width: usize, height: usize, t_hsync: f64, t_porch: f64, t_vsync: f64) -> SignalConfig {
    SignalConfig {
        width,
        height,
        sample_rate: 48000,
        f_vsync: 1000.0,
        f_hsync: 1500.0,
        f_black: 2000.0,
        f_white: 9000.0,
        pixel_rate: 24000.0,
        t_hsync,
        t_porch,
        t_vsync,
        ..SignalConfig::default()
    }
}

/// Presets, in the same order as Python's `PRESETS` dict.
pub fn presets() -> Vec<(&'static str, SignalConfig)> {
    vec![
        // Survives a cassette deck: all energy roughly between 0.5 and 7 kHz.
        ("cassette", SignalConfig::default()),
        // Smaller, faster frames for cassette: ~2.3 fps.
        ("cassette-lofi", SignalConfig { width: 40, height: 30, t_vsync: 0.025, ..SignalConfig::default() }),
        // Clean digital path (DAW / lossless file), 48 kHz: ~2.2 fps.
        ("clean", clean(96, 72, 0.0015, 0.0005, 0.015)),
        // Small, fast clean-path picture: ~4.6 fps.
        ("clean-fast", clean(64, 48, 0.0012, 0.0004, 0.012)),
        // Bigger clean-path picture; slower (~1.0 s per frame).
        ("clean-hires", clean(160, 120, 0.0012, 0.0004, 0.012)),
        // Colour for cassette: luma + half-width chroma per line, ~1.0 s per frame.
        ("cassette-color", SignalConfig { width: 48, height: 36, color: ColorMode::Yuv, ..SignalConfig::default() }),
        // Colour for a clean digital path: ~1.4 fps.
        ("clean-color", SignalConfig { color: ColorMode::Yuv, ..clean(96, 72, 0.0015, 0.0005, 0.015) }),
    ]
}

pub fn get_preset(name: &str) -> Option<SignalConfig> {
    presets().into_iter().find(|(n, _)| *n == name).map(|(_, c)| c)
}

/// Python's `int(round(x))`: round half to even.
#[inline]
pub(crate) fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}
