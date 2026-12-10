//! Frame -> audio FM raster encoder. Mirrors `src/video_melt/core/encode.py`.

use std::f64::consts::PI;

use crate::color::{box_downsample, rgb_to_yuv};
use crate::config::{py_round, ColorMode, SignalConfig};

/// `np.interp(u, arange(len(row)), row)` for one sample position.
#[inline]
fn interp_row(u: f64, row: &[f64]) -> f64 {
    let n = row.len();
    if u <= 0.0 {
        return row[0];
    }
    let last = (n - 1) as f64;
    if u >= last {
        return row[n - 1];
    }
    let j = u.floor() as usize;
    let frac = u - j as f64;
    row[j] + frac * (row[j + 1] - row[j])
}

/// Instantaneous-frequency track (Hz, one value per sample) for one frame.
///
/// `frame` is a row-major (height, width) array of luminance in [0, 1], or for
/// `ColorMode::Yuv` a row-major (height, width, 3) interleaved RGB array in [0, 1].
pub fn frame_frequencies(frame: &[f32], cfg: &SignalConfig) -> Result<Vec<f64>, String> {
    let (w, h, ch) = (cfg.width, cfg.height, cfg.channels());
    if frame.len() != w * h * ch {
        return Err(format!("frame has {} values, expected {}x{}x{} = {}", frame.len(), h, w, ch, w * h * ch));
    }
    let color = cfg.color == ColorMode::Yuv;
    let wc = cfg.chroma_width();
    let sr = cfg.sample_rate as f64;
    let n_total = py_round(cfg.t_frame() * sr).max(0) as usize;
    let mut out = vec![cfg.f_black; n_total];
    let idx = |t: f64| -> usize { (py_round(t * sr).max(0) as usize).min(n_total) };

    let span = cfg.f_white - cfg.f_black;
    // write one pixel segment starting at time t; returns the end time
    let segment = |out: &mut [f64], t: f64, dur: f64, row: &[f64]| -> f64 {
        let (a, b) = (idx(t), idx(t + dur));
        let n = b.saturating_sub(a);
        let rw = row.len() as f64;
        // sample the line at the centre of each audio sample, linear interp between pixels
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64 * rw - 0.5;
            out[a + i] = cfg.f_black + span * interp_row(u, row);
        }
        t + dur
    };

    let mut t = 0.0;
    let (a, b) = (idx(t), idx(t + cfg.t_vsync));
    out[a..b].fill(cfg.f_vsync);
    t += cfg.t_vsync;
    let (t_pixels, t_chroma) = (cfg.t_pixels(), cfg.t_chroma());
    let mut row = vec![0.0f64; w];
    let (mut ru, mut rv) = (vec![0.0f64; w], vec![0.0f64; w]);
    for y in 0..h {
        if color {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let (l, u, v) = rgb_to_yuv(frame[p] as f64, frame[p + 1] as f64, frame[p + 2] as f64);
                row[x] = l;
                ru[x] = u;
                rv[x] = v;
            }
        } else {
            for (x, v) in row.iter_mut().enumerate() {
                *v = (frame[y * w + x] as f64).clamp(0.0, 1.0);
            }
        }
        let (a, b) = (idx(t), idx(t + cfg.t_hsync));
        out[a..b].fill(cfg.f_hsync);
        t += cfg.t_hsync;
        let (a, b) = (idx(t), idx(t + cfg.t_porch));
        out[a..b].fill(cfg.f_black);
        t += cfg.t_porch;
        t = segment(&mut out, t, t_pixels, &row);
        if color {
            t = segment(&mut out, t, t_chroma, &box_downsample(&ru, wc));
            t = segment(&mut out, t, t_chroma, &box_downsample(&rv, wc));
        }
    }
    Ok(out)
}

/// Phase-continuous sine synthesis. Returns (samples, end_phase).
pub fn fm_synth(freqs: &[f64], cfg: &SignalConfig, phase: f64) -> (Vec<f32>, f64) {
    // Same evaluation order as numpy: ph = phase + cumsum(2*pi*f/sr), sample i uses ph[i-1].
    let sr = cfg.sample_rate as f64;
    let mut out = Vec::with_capacity(freqs.len());
    let mut cum = 0.0f64;
    for (i, &f) in freqs.iter().enumerate() {
        let start = if i == 0 { phase } else { phase + cum };
        out.push((cfg.amplitude * start.sin()) as f32);
        cum += 2.0 * PI * f / sr;
    }
    let end = if freqs.is_empty() { phase } else { (phase + cum).rem_euclid(2.0 * PI) };
    (out, end)
}

/// Stateful encoder: feed frames one at a time, get audio chunks back.
/// Keeps the oscillator phase continuous between frames.
pub struct StreamEncoder {
    pub cfg: SignalConfig,
    pub phase: f64,
}

impl StreamEncoder {
    pub fn new(cfg: SignalConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, phase: 0.0 })
    }

    pub fn tone(&mut self, freq: f64, seconds: f64) -> Vec<f32> {
        let n = py_round(seconds * self.cfg.sample_rate as f64).max(0) as usize;
        let (s, p) = fm_synth(&vec![freq; n], &self.cfg, self.phase);
        self.phase = p;
        s
    }

    pub fn leader(&mut self) -> Vec<f32> {
        let (f, t) = (self.cfg.f_black, self.cfg.leader);
        self.tone(f, t)
    }

    pub fn encode_frame(&mut self, frame: &[f32]) -> Result<Vec<f32>, String> {
        let freqs = frame_frequencies(frame, &self.cfg)?;
        let (s, p) = fm_synth(&freqs, &self.cfg, self.phase);
        self.phase = p;
        Ok(s)
    }
}

/// Encode a list of row-major (H, W) luma or (H, W, 3) RGB frames into one mono signal (leader + frames + trailer).
pub fn encode_frames(frames: &[Vec<f32>], cfg: &SignalConfig) -> Result<Vec<f32>, String> {
    let mut enc = StreamEncoder::new(cfg.clone())?;
    let mut out = enc.leader();
    for f in frames {
        out.extend(enc.encode_frame(f)?);
    }
    out.extend(enc.leader());
    Ok(out)
}
