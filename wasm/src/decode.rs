//! Audio -> frames FM raster decoder. Mirrors `src/video_melt/core/decode.py`.
//!
//! Pipeline:
//!  1. Band-limited analytic signal (FFT Hilbert transform in overlapping blocks).
//!  2. Instantaneous frequency (phase difference), smoothed over ~one pixel; envelope.
//!  3. Sync detection: runs below black level with enough envelope; long runs that dip
//!     below the vsync/hsync midpoint are frame syncs.
//!  4. Optional speed / pitch compensation from the measured sync frequency.
//!  5. Flywheel state machine that turns syncs into line numbers, so timing errors
//!     become skew instead of loss of lock.

use std::f64::consts::PI;

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use serde::Serialize;

use crate::color::{chroma_upsample, yuv_to_rgb};
use crate::config::{py_round, ColorMode, SignalConfig};

// --------------------------------------------------------------------------- DSP helpers

/// `np.fft.fftfreq(n, 1/sr)`
fn fftfreq(n: usize, sr: f64) -> Vec<f64> {
    let val = 1.0 / (n as f64 * (1.0 / sr));
    let n_pos = (n - 1) / 2 + 1;
    (0..n)
        .map(|i| {
            let k = if i < n_pos { i as f64 } else { i as f64 - n as f64 };
            k * val
        })
        .collect()
}

/// One-sided (analytic) band-pass mask with raised-cosine edges.
pub fn band_mask(n: usize, sr: f64, lo: f64, hi: f64) -> Vec<f64> {
    let f = fftfreq(n, sr);
    let taper = f64::max(50.0, 0.1 * (hi - lo));
    let mut mask: Vec<f64> = f
        .iter()
        .map(|&fi| {
            if fi <= 0.0 {
                0.0
            } else if fi < lo {
                2.0 * 0.5 * (1.0 + (PI * ((lo - fi) / taper).clamp(0.0, 1.0)).cos())
            } else if fi > hi {
                2.0 * 0.5 * (1.0 + (PI * ((fi - hi) / taper).clamp(0.0, 1.0)).cos())
            } else {
                2.0
            }
        })
        .collect();
    if n > 0 {
        mask[0] = 0.0;
    }
    mask
}

fn masked_analytic(planner: &mut FftPlanner<f64>, seg: &[f64], mask: &[f64]) -> Vec<Complex64> {
    let n = seg.len();
    let mut buf: Vec<Complex64> = seg.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    planner.plan_fft_forward(n).process(&mut buf);
    for (b, &m) in buf.iter_mut().zip(mask) {
        *b *= m;
    }
    planner.plan_fft_inverse(n).process(&mut buf);
    let inv = 1.0 / n as f64;
    for b in buf.iter_mut() {
        *b *= inv;
    }
    buf
}

pub const BLOCK: usize = 1 << 17;
pub const OVERLAP: usize = 4096;

/// Band-limited analytic signal, computed in overlapping FFT blocks.
pub fn analytic_signal(x: &[f64], sr: f64, lo: f64, hi: f64) -> Vec<Complex64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut planner = FftPlanner::new();
    if n <= BLOCK {
        let mask = band_mask(n, sr, lo, hi);
        return masked_analytic(&mut planner, x, &mask);
    }
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    let hop = (BLOCK - 2 * OVERLAP) as i64;
    let mask = band_mask(BLOCK, sr, lo, hi);
    let n_i = n as i64;
    let block = BLOCK as i64;
    let mut win_start: i64 = -(OVERLAP as i64);
    let mut seg = vec![0.0f64; BLOCK];
    loop {
        let a = win_start.max(0);
        let b = n_i.min(win_start + block);
        seg.fill(0.0);
        seg[(a - win_start) as usize..(b - win_start) as usize].copy_from_slice(&x[a as usize..b as usize]);
        let z = masked_analytic(&mut planner, &seg, &mask);
        let keep_a = win_start + OVERLAP as i64;
        let keep_b = n_i.min(keep_a + hop);
        let ka = keep_a.max(0);
        if keep_b > ka {
            out[ka as usize..keep_b as usize]
                .copy_from_slice(&z[(ka - win_start) as usize..(keep_b - win_start) as usize]);
        }
        if keep_b >= n_i {
            break;
        }
        win_start += hop;
    }
    out
}

/// Centred moving average (same length as input).
pub fn moving_average(x: &[f64], w: i64) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len() as i64;
    if w == 1 || n == 0 {
        return x.to_vec();
    }
    let mut cs = Vec::with_capacity(x.len() + 1);
    cs.push(0.0f64);
    let mut acc = 0.0f64;
    for &v in x {
        acc += v;
        cs.push(acc);
    }
    let half = w.div_euclid(2);
    (0..n)
        .map(|i| {
            let a = (i - half).clamp(0, n);
            let b = (i - half + w).clamp(0, n);
            (cs[b as usize] - cs[a as usize]) / (b - a).max(1) as f64
        })
        .collect()
}

/// Return (instantaneous frequency in Hz, amplitude envelope), one value per sample.
/// `smooth` scales the moving-average window (1.0 ~= one pixel).
pub fn demodulate(x: &[f64], cfg: &SignalConfig, smooth: f64) -> (Vec<f64>, Vec<f64>) {
    let sr = cfg.sample_rate as f64;
    let lo = 0.5 * cfg.f_vsync;
    let hi = f64::min(cfg.f_white * 1.25 + cfg.pixel_rate * 0.5, 0.97 * sr / 2.0);
    let z = analytic_signal(x, sr, lo, hi);
    let absz: Vec<f64> = z.iter().map(|c| c.norm()).collect();
    if z.len() < 2 {
        return (vec![0.0; z.len()], absz);
    }
    // numpy: concatenate(([dphi[0]], dphi)) * sr / (2 * pi)
    let two_pi = 2.0 * PI;
    let mut freq = Vec::with_capacity(z.len());
    for i in 1..z.len() {
        let d = (z[i] * z[i - 1].conj()).arg() * sr / two_pi;
        if i == 1 {
            freq.push(d);
        }
        freq.push(d);
    }
    let w = 2.max(py_round(smooth * sr / cfg.pixel_rate));
    let freq = moving_average(&freq, w);
    let env = moving_average(&absz, w.max((sr / cfg.f_vsync) as i64));
    (freq, env)
}

/// `np.median` (mean of the two middle values for even counts). Empty -> NaN.
pub fn median(v: &[f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut c = v.to_vec();
    let mid = n / 2;
    let (_, &mut m_hi, _) = c.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        return m_hi;
    }
    let m_lo = c[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    0.5 * (m_lo + m_hi)
}

// --------------------------------------------------------------------------- sync detection

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncKind {
    V,
    H,
}

#[derive(Clone, Debug)]
pub struct SyncEvent {
    /// sample index where the sync run starts
    pub start: usize,
    /// sample index where it ends (start of porch)
    pub end: usize,
    pub kind: SyncKind,
    /// median frequency inside the run
    pub freq: f64,
}

pub fn detect_syncs(freq: &[f64], env: &[f64], cfg: &SignalConfig) -> Vec<SyncEvent> {
    let sr = cfg.sample_rate as f64;
    let sync_thr = 0.5 * (cfg.f_hsync + cfg.f_black);
    let v_thr = 0.5 * (cfg.f_vsync + cfg.f_hsync);
    let live: Vec<f64> = env.iter().copied().filter(|&e| e > 1e-6).collect();
    let amp_thr = if live.is_empty() { f64::INFINITY } else { 0.2 * median(&live) };
    let f_min = 0.3 * cfg.f_vsync;

    // runs of the sync mask
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut in_run = false;
    for i in 0..freq.len() {
        let m = freq[i] < sync_thr && freq[i] > f_min && env[i] > amp_thr;
        if m && !in_run {
            starts.push(i);
            in_run = true;
        } else if !m && in_run {
            ends.push(i);
            in_run = false;
        }
    }
    if in_run {
        ends.push(freq.len());
    }
    if starts.is_empty() {
        return Vec::new();
    }
    // close tiny gaps caused by noise spikes inside a sync pulse
    let gap_tol = 0.25 * cfg.t_hsync * sr;
    let mut ms = vec![starts[0]];
    let mut me = vec![ends[0]];
    for (&s, &e) in starts.iter().zip(&ends).skip(1) {
        if (s - *me.last().unwrap()) as f64 <= gap_tol {
            *me.last_mut().unwrap() = e;
        } else {
            ms.push(s);
            me.push(e);
        }
    }
    let min_h = 0.5 * cfg.t_hsync * sr;
    let min_v = 0.5 * cfg.t_vsync * sr;
    let mut events = Vec::new();
    for (&s, &e) in ms.iter().zip(&me) {
        let length = e - s;
        if (length as f64) < min_h {
            continue;
        }
        let seg = &freq[s..e];
        let vcount = seg.iter().filter(|&&f| f < v_thr).count();
        let kind = if vcount as f64 >= min_v { SyncKind::V } else { SyncKind::H };
        let l = seg.len();
        let core = &seg[l / 4..usize::max(l / 4 + 1, 3 * l / 4)];
        events.push(SyncEvent { start: s, end: e, kind, freq: median(core) });
    }
    events
}

/// Ratio of measured to nominal sync frequency (1.0 == no pitch change).
pub fn estimate_pitch(events: &[SyncEvent], cfg: &SignalConfig) -> f64 {
    let lim = 3.0 * cfg.t_hsync * cfg.sample_rate as f64;
    let h: Vec<f64> = events
        .iter()
        .filter(|ev| ev.kind == SyncKind::H && ((ev.end - ev.start) as f64) < lim)
        .map(|ev| ev.freq)
        .collect();
    if h.len() < 4 {
        return 1.0;
    }
    median(&h) / cfg.f_hsync
}

/// Median spacing (samples) between consecutive syncs that look one line apart.
pub fn estimate_line_period(events: &[SyncEvent], cfg: &SignalConfig) -> f64 {
    let nominal = cfg.t_line() * cfg.sample_rate as f64;
    if events.len() < 3 {
        return nominal;
    }
    let d: Vec<f64> = events
        .windows(2)
        .map(|p| p[1].end as f64 - p[0].end as f64)
        .filter(|&d| d > 0.7 * nominal && d < 1.4 * nominal)
        .collect();
    if d.len() < 3 {
        return nominal;
    }
    median(&d)
}

// --------------------------------------------------------------------------- frame assembly

#[derive(Clone, Debug, Default, Serialize)]
pub struct DecodeStats {
    pub frames: usize,
    pub vsyncs: usize,
    pub hsyncs: usize,
    pub sync_lines: usize,
    pub flywheel_lines: usize,
    pub flywheel_frames: usize,
    pub pitch: f64,
    pub line_period_ratio: f64,
    /// values per pixel in the frames: 1 (luma) or 3 (RGB)
    pub channels: usize,
}

#[derive(Clone, Debug)]
pub struct DecodeResult {
    /// each row-major (height, width) luma, or (height, width, 3) interleaved RGB in yuv mode; values in [0, 1]
    pub frames: Vec<Vec<f32>>,
    /// sample index where each frame began
    pub frame_starts: Vec<i64>,
    pub sample_rate: u32,
    pub stats: DecodeStats,
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    /// lines that never arrive keep the previous frame's content (datamosh smearing)
    pub hold: bool,
    /// estimate pitch shift from the sync tones and correct brightness
    pub speed_comp: bool,
    /// frequency smoothing window in pixels; >1 = softer/less noisy
    pub smooth: f64,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { hold: true, speed_comp: true, smooth: 1.0 }
    }
}

/// Reads pixel values out of the demodulated frequency track.
struct LineReader {
    cs: Vec<f64>,
    n: f64,
    w: usize,
    sr: f64,
    t_nom: f64,
    t_porch: f64,
    t_pixels: f64,
    /// yuv mode: chroma cells per segment and segment duration (None in mono)
    chroma: Option<(usize, f64)>,
    fb: f64,
    fspan: f64,
}

impl LineReader {
    /// `np.interp(pos, arange(N+1), cs)`
    #[inline]
    fn cs_at(&self, pos: f64) -> f64 {
        let last = self.cs.len() - 1;
        if pos <= 0.0 {
            return self.cs[0];
        }
        if pos >= last as f64 {
            return self.cs[last];
        }
        let j = pos.floor() as usize;
        let slope = self.cs[j + 1] - self.cs[j];
        slope * (pos - j as f64) + self.cs[j]
    }

    /// Mean value (in [0, 1]) of each of `cells` cells of the segment starting `offset` s after the sync.
    fn segment(&self, sync_end: f64, t_est: f64, offset: f64, dur: f64, cells: usize) -> Vec<f64> {
        let nc = cells as f64;
        let half = 0.3 / nc;
        let sc = t_est / self.t_nom;
        let start = sync_end + offset * self.sr * sc;
        let span = dur * self.sr * sc;
        (0..cells)
            .map(|i| {
                let centre = (i as f64 + 0.5) / nc;
                let a = (start + span * (centre - half)).clamp(0.0, self.n);
                let b = (start + span * (centre + half)).clamp(0.0, self.n);
                let width = b - a;
                let mean = if width > 1e-9 { (self.cs_at(b) - self.cs_at(a)) / width.max(1e-9) } else { self.fb };
                ((mean - self.fb) / self.fspan).clamp(0.0, 1.0)
            })
            .collect()
    }

    /// One line: `w` luma values, or `w * 3` interleaved RGB values in yuv mode.
    fn read(&self, sync_end: f64, t_est: f64) -> Vec<f32> {
        let luma = self.segment(sync_end, t_est, self.t_porch, self.t_pixels, self.w);
        let Some((wc, t_chroma)) = self.chroma else {
            return luma.iter().map(|&v| v as f32).collect();
        };
        let t_u = self.t_porch + self.t_pixels;
        let t_v = t_u + t_chroma;
        let cu = chroma_upsample(&self.segment(sync_end, t_est, t_u, t_chroma, wc), self.w);
        let cv = chroma_upsample(&self.segment(sync_end, t_est, t_v, t_chroma, wc), self.w);
        let mut out = Vec::with_capacity(self.w * 3);
        for x in 0..self.w {
            out.extend(yuv_to_rgb(luma[x], cu[x], cv[x]).map(|v| v as f32));
        }
        out
    }
}

struct Assembler {
    /// values per row: width * channels
    w: usize,
    h: usize,
    hold: bool,
    frames: Vec<Vec<f32>>,
    starts: Vec<i64>,
    prev: Vec<f32>,
    cur: Option<Vec<f32>>,
    written: Vec<bool>,
    line: usize,
    from_vsync: bool,
    start: i64,
    flywheel_frames: usize,
}

impl Assembler {
    fn emit(&mut self) {
        if let Some(mut cur) = self.cur.take() {
            if self.written.iter().any(|&b| b) {
                if !self.hold {
                    for (y, &wr) in self.written.iter().enumerate() {
                        if !wr {
                            cur[y * self.w..(y + 1) * self.w].fill(0.0);
                        }
                    }
                }
                self.frames.push(cur.clone());
                self.starts.push(self.start);
                self.prev = cur;
            }
        }
    }

    fn new_frame(&mut self, start: i64, from_vsync: bool) {
        self.cur = Some(if self.hold { self.prev.clone() } else { vec![0.0; self.w * self.h] });
        self.written = vec![false; self.h];
        self.line = 0;
        self.from_vsync = from_vsync;
        self.start = start;
    }

    fn put_line(&mut self, values: &[f32], at: f64, t_est: f64) {
        if self.line >= self.h {
            self.emit();
            self.flywheel_frames += 1;
            let carry = self.line - self.h;
            self.new_frame((at - carry as f64 * t_est) as i64, false);
            self.line = carry;
        }
        let (y, w) = (self.line, self.w);
        let cur = self.cur.as_mut().expect("frame in progress");
        cur[y * w..(y + 1) * w].copy_from_slice(values);
        self.written[y] = true;
    }

    fn written_count(&self) -> usize {
        self.written.iter().filter(|&&b| b).count()
    }
}

/// Decode a mono signal into frames.
pub fn decode(x: &[f64], cfg: &SignalConfig, opts: DecodeOptions) -> Result<DecodeResult, String> {
    cfg.validate()?;
    let sr = cfg.sample_rate as f64;
    let (freq, env) = demodulate(x, cfg, opts.smooth);
    let mut fcfg = cfg.clone();
    let mut events = detect_syncs(&freq, &env, &fcfg);
    let mut pitch = 1.0;
    if opts.speed_comp {
        let p = estimate_pitch(&events, cfg);
        if 0.75 < p && p < 1.33 && (p - 1.0).abs() > 0.002 {
            pitch = p;
            fcfg = SignalConfig {
                f_vsync: cfg.f_vsync * p,
                f_hsync: cfg.f_hsync * p,
                f_black: cfg.f_black * p,
                f_white: cfg.f_white * p,
                ..cfg.clone()
            };
            events = detect_syncs(&freq, &env, &fcfg);
        }
    }

    let (w, h) = (cfg.width, cfg.height);
    let n = freq.len();
    let t_nom = cfg.t_line() * sr;
    let t_global = estimate_line_period(&events, cfg);
    let (lo_t, hi_t) = (0.8 * t_global, 1.25 * t_global);
    let mut cs = Vec::with_capacity(n + 1);
    cs.push(0.0f64);
    let mut acc = 0.0;
    for &f in &freq {
        acc += f;
        cs.push(acc);
    }
    let reader = LineReader {
        cs,
        n: n as f64,
        w,
        sr,
        t_nom,
        t_porch: cfg.t_porch,
        t_pixels: cfg.t_pixels(),
        chroma: (cfg.color == ColorMode::Yuv).then(|| (cfg.chroma_width(), cfg.t_chroma())),
        fb: fcfg.f_black,
        fspan: fcfg.f_white - fcfg.f_black,
    };

    let ch = cfg.channels();
    let mut asm = Assembler {
        w: w * ch,
        h,
        hold: opts.hold,
        frames: Vec::new(),
        starts: Vec::new(),
        prev: vec![0.0; w * h * ch],
        cur: None,
        written: vec![false; h],
        line: 0,
        from_vsync: false,
        start: 0,
        flywheel_frames: 0,
    };
    let mut n_flywheel_lines = 0usize;
    let mut n_sync_lines = 0usize;

    let mut locked = false;
    let mut last_end = 0.0f64;
    let mut t_est = t_global;
    for ev in &events {
        if ev.kind == SyncKind::V {
            if locked && asm.cur.is_some() && (asm.from_vsync || asm.written_count() >= h / 2) {
                asm.emit();
            }
            asm.new_frame(ev.start as i64, true);
            locked = true;
            last_end = ev.end as f64;
            asm.put_line(&reader.read(last_end, t_est), last_end, t_est);
            n_sync_lines += 1;
            continue;
        }
        if !locked {
            continue;
        }
        let gap = ev.end as f64 - last_end;
        let k = py_round(gap / t_est);
        if k < 1 {
            continue; // spurious sync inside a line
        }
        if k > h as i64 + 2 {
            asm.emit();
            locked = false;
            continue;
        }
        let step = gap / k as f64;
        if lo_t <= step && step <= hi_t && (step - t_est).abs() < 0.15 * t_est {
            t_est = 0.8 * t_est + 0.2 * step;
        }
        for j in 1..k {
            asm.line += 1;
            let at = last_end + j as f64 * step;
            asm.put_line(&reader.read(at, t_est), at, t_est);
            n_flywheel_lines += 1;
        }
        asm.line += 1;
        let at = ev.end as f64;
        asm.put_line(&reader.read(at, t_est), at, t_est);
        n_sync_lines += 1;
        last_end = at;
    }
    if locked {
        asm.emit();
    }

    let stats = DecodeStats {
        frames: asm.frames.len(),
        vsyncs: events.iter().filter(|e| e.kind == SyncKind::V).count(),
        hsyncs: events.iter().filter(|e| e.kind == SyncKind::H).count(),
        sync_lines: n_sync_lines,
        flywheel_lines: n_flywheel_lines,
        flywheel_frames: asm.flywheel_frames,
        pitch,
        line_period_ratio: t_global / t_nom,
        channels: ch,
    };
    Ok(DecodeResult { frames: asm.frames, frame_starts: asm.starts, sample_rate: cfg.sample_rate, stats })
}

/// Convenience: decode f32 samples.
pub fn decode_f32(x: &[f32], cfg: &SignalConfig, opts: DecodeOptions) -> Result<DecodeResult, String> {
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    decode(&xd, cfg, opts)
}
