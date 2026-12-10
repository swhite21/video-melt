//! Frame -> audio FM raster encoder. Mirrors `src/video_melt/core/encode.py`.

use std::f64::consts::PI;

use crate::color::{box_downsample, rgb_to_yuv};
use crate::config::{py_round, ColorMode, SignalConfig, StereoMode};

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

/// One pixel segment of a lane: duration and pixel row.
type Seg<'a> = (f64, &'a [f64]);

/// Instantaneous-frequency tracks (Hz, one value per sample) for one frame: one track
/// per audio channel (1 for mono, 2 for stereo), all of the same length.
///
/// `frame` is a row-major (height, width) array of luminance in [0, 1], or for
/// `ColorMode::Yuv` a row-major (height, width, 3) interleaved RGB array in [0, 1].
pub fn frame_frequencies(frame: &[f32], cfg: &SignalConfig) -> Result<Vec<Vec<f64>>, String> {
    let (w, h, ch) = (cfg.width, cfg.height, cfg.channels());
    if frame.len() != w * h * ch {
        return Err(format!("frame has {} values, expected {}x{}x{} = {}", frame.len(), h, w, ch, w * h * ch));
    }
    let color = cfg.color == ColorMode::Yuv;
    let wc = cfg.chroma_width();
    let sr = cfg.sample_rate as f64;
    let n_total = py_round(cfg.t_frame() * sr).max(0) as usize;
    let n_lanes = cfg.audio_channels();
    let mut out = vec![vec![cfg.f_black; n_total]; n_lanes];
    let idx = |t: f64| -> usize { (py_round(t * sr).max(0) as usize).min(n_total) };

    // picture rows: luma, and half-width chroma in colour
    let mut luma = vec![vec![0.0f64; w]; h];
    let (mut cu, mut cv) = (Vec::new(), Vec::new());
    let (mut ru, mut rv) = (vec![0.0f64; w], vec![0.0f64; w]);
    for y in 0..h {
        if color {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let (l, u, v) = rgb_to_yuv(frame[p] as f64, frame[p + 1] as f64, frame[p + 2] as f64);
                luma[y][x] = l;
                ru[x] = u;
                rv[x] = v;
            }
            cu.push(box_downsample(&ru, wc));
            cv.push(box_downsample(&rv, wc));
        } else {
            for x in 0..w {
                luma[y][x] = (frame[y * w + x] as f64).clamp(0.0, 1.0);
            }
        }
    }
    let (t_pixels, t_chroma) = (cfg.t_pixels(), cfg.t_chroma());
    // payload of picture line y (None past the bottom: a black lane)
    let payload = |y: usize| -> Option<Vec<Seg>> {
        if y >= h {
            None
        } else if color {
            Some(vec![(t_pixels, &luma[y][..]), (t_chroma, &cu[y][..]), (t_chroma, &cv[y][..])])
        } else {
            Some(vec![(t_pixels, &luma[y][..])])
        }
    };
    // per slot, one entry per lane
    let slots: Vec<Vec<Option<Vec<Seg>>>> = match cfg.stereo {
        StereoMode::Off => (0..h).map(|y| vec![payload(y)]).collect(),
        StereoMode::Lines => (0..cfg.slots()).map(|s| vec![payload(2 * s), payload(2 * s + 1)]).collect(),
        StereoMode::Chroma => (0..h)
            .map(|y| vec![Some(vec![(t_pixels, &luma[y][..])]), Some(vec![(t_chroma, &cu[y][..]), (t_chroma, &cv[y][..])])])
            .collect(),
    };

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
    let fill = |out: &mut [Vec<f64>], a: usize, b: usize, f: f64| {
        for lane in out.iter_mut() {
            lane[a..b].fill(f);
        }
    };

    let mut t = 0.0;
    let (a, b) = (idx(t), idx(t + cfg.t_vsync));
    fill(&mut out, a, b, cfg.f_vsync);
    t += cfg.t_vsync;
    for lanes in &slots {
        let (a, b) = (idx(t), idx(t + cfg.t_hsync));
        fill(&mut out, a, b, cfg.f_hsync);
        t += cfg.t_hsync;
        let (a, b) = (idx(t), idx(t + cfg.t_porch));
        fill(&mut out, a, b, cfg.f_black);
        t += cfg.t_porch;
        let mut ends = Vec::with_capacity(lanes.len());
        for (lane, segs) in lanes.iter().enumerate() {
            let mut tl = t;
            for &(dur, row) in segs.iter().flatten() {
                tl = segment(&mut out[lane], tl, dur, row);
            }
            ends.push(tl);
        }
        let t_end = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (lane, &tl) in ends.iter().enumerate() {
            // pad shorter lanes with black
            let (a, b) = (idx(tl), idx(t_end));
            if a < b {
                out[lane][a..b].fill(cfg.f_black);
            }
        }
        t = t_end;
    }
    Ok(out)
}

/// Phase-continuous sine synthesis of one channel. Returns (samples, end_phase).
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
/// Keeps every channel's oscillator phase continuous between frames.
/// Chunks are one `Vec` per audio channel (1 for mono, 2 for stereo).
pub struct StreamEncoder {
    pub cfg: SignalConfig,
    pub phases: Vec<f64>,
}

impl StreamEncoder {
    pub fn new(cfg: SignalConfig) -> Result<Self, String> {
        cfg.validate()?;
        let n = cfg.audio_channels();
        Ok(Self { cfg, phases: vec![0.0; n] })
    }

    fn synth(&mut self, tracks: &[Vec<f64>]) -> Vec<Vec<f32>> {
        tracks
            .iter()
            .zip(self.phases.iter_mut())
            .map(|(f, ph)| {
                let (s, p) = fm_synth(f, &self.cfg, *ph);
                *ph = p;
                s
            })
            .collect()
    }

    /// The same tone on every channel.
    pub fn tone(&mut self, freq: f64, seconds: f64) -> Vec<Vec<f32>> {
        let n = py_round(seconds * self.cfg.sample_rate as f64).max(0) as usize;
        let tracks = vec![vec![freq; n]; self.phases.len()];
        self.synth(&tracks)
    }

    pub fn leader(&mut self) -> Vec<Vec<f32>> {
        let (f, t) = (self.cfg.f_black, self.cfg.leader);
        self.tone(f, t)
    }

    pub fn encode_frame(&mut self, frame: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        let tracks = frame_frequencies(frame, &self.cfg)?;
        Ok(self.synth(&tracks))
    }
}

/// Encode a list of row-major (H, W) luma or (H, W, 3) RGB frames into one signal
/// (leader + frames + trailer): one `Vec` per audio channel.
pub fn encode_frames(frames: &[Vec<f32>], cfg: &SignalConfig) -> Result<Vec<Vec<f32>>, String> {
    let mut enc = StreamEncoder::new(cfg.clone())?;
    let mut out = enc.leader();
    let push = |out: &mut Vec<Vec<f32>>, chunk: Vec<Vec<f32>>| {
        for (o, c) in out.iter_mut().zip(chunk) {
            o.extend(c);
        }
    };
    for f in frames {
        let chunk = enc.encode_frame(f)?;
        push(&mut out, chunk);
    }
    let trailer = enc.leader();
    push(&mut out, trailer);
    Ok(out)
}
