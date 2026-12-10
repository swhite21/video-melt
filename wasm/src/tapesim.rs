//! Cheap cassette-tape degradation simulator. Mirrors `src/video_melt/tapesim.py`
//! and the presets of `examples/tape_sim.py`.
//!
//! The random number generator is not numpy's, so the same seed gives a different
//! (but equally plausible) degradation than the Python version.

use std::f64::consts::PI;

use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TapeParams {
    /// constant speed error, e.g. 1.015 = 1.5 % fast
    pub speed: f64,
    /// fractional speed variation of the slow wobble
    pub wow_depth: f64,
    /// Hz
    pub wow_rate: f64,
    pub flutter_depth: f64,
    /// Hz
    pub flutter_rate: f64,
    /// random slow speed wander
    pub drift_depth: f64,
    /// noise level relative to full scale (RMS, dBFS); None disables
    pub hiss_db: Option<f64>,
    pub dropouts_per_min: f64,
    pub dropout_ms: (f64, f64),
    /// gain inside a dropout
    pub dropout_depth: f64,
    pub lowpass_hz: Option<f64>,
    pub highpass_hz: Option<f64>,
    /// tanh drive; 0 disables
    pub saturation: f64,
    pub seed: u64,
    /// stereo only: head azimuth error, delays the second channel by this many ms
    pub azimuth_ms: f64,
}

impl Default for TapeParams {
    fn default() -> Self {
        Self {
            speed: 1.0,
            wow_depth: 0.004,
            wow_rate: 0.6,
            flutter_depth: 0.0015,
            flutter_rate: 9.0,
            drift_depth: 0.002,
            hiss_db: Some(-32.0),
            dropouts_per_min: 6.0,
            dropout_ms: (20.0, 250.0),
            dropout_depth: 0.05,
            lowpass_hz: Some(9000.0),
            highpass_hz: Some(60.0),
            saturation: 1.5,
            seed: 0,
            azimuth_ms: 0.0,
        }
    }
}

/// Presets from `examples/tape_sim.py`.
pub fn tape_presets() -> Vec<(&'static str, TapeParams)> {
    vec![
        (
            "gentle",
            TapeParams {
                wow_depth: 0.002,
                flutter_depth: 0.0007,
                drift_depth: 0.001,
                hiss_db: Some(-42.0),
                dropouts_per_min: 1.0,
                lowpass_hz: Some(12000.0),
                saturation: 1.0,
                ..TapeParams::default()
            },
        ),
        ("worn", TapeParams::default()),
        (
            "trashed",
            TapeParams {
                speed: 0.985,
                wow_depth: 0.012,
                flutter_depth: 0.004,
                drift_depth: 0.006,
                hiss_db: Some(-22.0),
                dropouts_per_min: 25.0,
                dropout_ms: (30.0, 600.0),
                lowpass_hz: Some(6000.0),
                saturation: 3.0,
                ..TapeParams::default()
            },
        ),
    ]
}

// --------------------------------------------------------------------------- RNG

/// xoshiro256** seeded through splitmix64.
pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self { s: [next(), next(), next(), next()], spare: None }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.random()
    }

    pub fn standard_normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        // Box-Muller
        let u1 = 1.0 - self.random(); // (0, 1]
        let u2 = self.random();
        let r = (-2.0 * u1.ln()).sqrt();
        self.spare = Some(r * (2.0 * PI * u2).sin());
        r * (2.0 * PI * u2).cos()
    }

    pub fn normal(&mut self, mu: f64, sigma: f64) -> f64 {
        mu + sigma * self.standard_normal()
    }

    pub fn poisson(&mut self, lam: f64) -> u64 {
        if lam.is_nan() || lam <= 0.0 {
            return 0;
        }
        if lam < 30.0 {
            // Knuth
            let l = (-lam).exp();
            let mut k = 0u64;
            let mut p = 1.0;
            loop {
                p *= self.random();
                if p <= l {
                    return k;
                }
                k += 1;
            }
        }
        (lam + lam.sqrt() * self.standard_normal()).round().max(0.0) as u64
    }
}

// --------------------------------------------------------------------------- helpers

/// `np.interp(x, xp, fp)` for increasing `xp`.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// `np.linspace(a, b, num)`
pub fn linspace(a: f64, b: f64, num: usize) -> Vec<f64> {
    match num {
        0 => vec![],
        1 => vec![a],
        _ => {
            let step = (b - a) / (num - 1) as f64;
            let mut v: Vec<f64> = (0..num).map(|i| a + i as f64 * step).collect();
            v[num - 1] = b;
            v
        }
    }
}

/// Read positions (fractional input sample indices) of variable-speed playback of `n`
/// samples. `None` for fewer than 2 samples (the input is then passed through).
pub fn warp_positions(n: usize, sr: u32, p: &TapeParams, rng: &mut Rng) -> Option<Vec<f64>> {
    let srf = sr as f64;
    let n_out = (n as f64 / p.speed).max(0.0) as usize;
    let wow_ph = rng.uniform(0.0, 2.0 * PI);
    let flutter_ph = rng.uniform(0.0, 2.0 * PI);
    let t: Vec<f64> = (0..n_out).map(|i| i as f64 / srf).collect();
    let mut rate: Vec<f64> = t
        .iter()
        .map(|&ti| {
            p.speed
                * (1.0
                    + p.wow_depth * (2.0 * PI * p.wow_rate * ti + wow_ph).sin()
                    + p.flutter_depth * (2.0 * PI * p.flutter_rate * ti + flutter_ph).sin())
        })
        .collect();
    if p.drift_depth > 0.0 {
        let k = 4usize.max((t.len() as f64 / srf * 2.0) as usize);
        let knots: Vec<f64> = (0..k).map(|_| rng.normal(0.0, p.drift_depth)).collect();
        let end = t.last().copied().unwrap_or(1.0);
        let kx = linspace(0.0, end, k);
        for (r, &ti) in rate.iter_mut().zip(&t) {
            *r *= 1.0 + interp(ti, &kx, &knots);
        }
    }
    if n < 2 {
        return None;
    }
    let limit = (n - 1) as f64;
    let mut out = Vec::with_capacity(n_out);
    let mut pos = 0.0f64;
    for i in 0..n_out.max(1) {
        if i > 0 {
            pos += rate[i - 1];
        }
        if pos >= limit {
            break;
        }
        out.push(pos);
    }
    Some(out)
}

/// Linear interpolation of `x` at fractional positions `pos` (all within `0..len-1`).
fn resample(x: &[f64], pos: &[f64]) -> Vec<f64> {
    pos.iter()
        .map(|&q| {
            let j = q.floor() as usize;
            let frac = q - j as f64;
            x[j] + frac * (x[j + 1] - x[j])
        })
        .collect()
}

/// Variable-speed playback: read the input at a time-varying rate.
pub fn speed_warp(x: &[f64], sr: u32, p: &TapeParams, rng: &mut Rng) -> Vec<f64> {
    match warp_positions(x.len(), sr, p, rng) {
        Some(pos) => resample(x, &pos),
        None => x.to_vec(),
    }
}

/// Fractional delay by `samples` (linear interpolation); the start holds the first sample.
pub fn delay(x: &[f64], samples: f64) -> Vec<f64> {
    if samples == 0.0 || x.is_empty() {
        return x.to_vec();
    }
    let fp: Vec<f64> = (0..x.len()).map(|i| i as f64).collect();
    (0..x.len()).map(|i| interp(i as f64 - samples, &fp, x)).collect()
}

pub fn dropout_envelope(n: usize, sr: u32, depth: f64) -> Vec<f64> {
    let ramp = (n / 3).min((0.005 * sr as f64) as usize);
    let mut env = vec![depth; n];
    if ramp > 0 {
        let r = linspace(1.0, depth, ramp);
        env[..ramp].copy_from_slice(&r);
        for (i, v) in r.iter().rev().enumerate() {
            env[n - ramp + i] = *v;
        }
    }
    env
}

pub fn add_dropouts(x: &mut [f64], sr: u32, p: &TapeParams, rng: &mut Rng) {
    add_dropouts_channels(&mut [x], sr, p, rng);
}

/// Dropouts at the same places on every channel (all channels have the same length).
pub fn add_dropouts_channels(chans: &mut [&mut [f64]], sr: u32, p: &TapeParams, rng: &mut Rng) {
    let n = chans.first().map_or(0, |c| c.len());
    let minutes = n as f64 / sr as f64 / 60.0;
    let count = rng.poisson(p.dropouts_per_min * minutes);
    for _ in 0..count {
        let dur = (rng.uniform(p.dropout_ms.0, p.dropout_ms.1) / 1000.0 * sr as f64).max(0.0) as usize;
        let hi = (n as f64 - dur as f64).max(1.0);
        let start = rng.uniform(0.0, hi) as usize;
        let env = dropout_envelope(dur, sr, p.dropout_depth);
        for x in chans.iter_mut() {
            for (v, e) in x.iter_mut().skip(start).zip(&env) {
                *v *= e;
            }
        }
    }
}

// --------------------------------------------------------------------------- Butterworth

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BType {
    Lowpass,
    Highpass,
}

/// Second-order sections `[b0, b1, b2, 1, a1, a2]`, like `scipy.signal.butter(..., output="sos")`.
pub fn butter_sos(order: usize, cutoff_hz: f64, btype: BType, fs: f64) -> Vec<[f64; 6]> {
    // digital design via bilinear transform with pre-warping (scipy: fs=2 internally)
    let wn = 2.0 * cutoff_hz / fs;
    let fs2 = 4.0;
    let warped = 2.0 * 2.0 * (PI * wn / 2.0).tan();
    // analog prototype poles
    let proto: Vec<Complex64> = (0..order)
        .map(|i| {
            let m = -(order as f64) + 1.0 + 2.0 * i as f64;
            -(Complex64::new(0.0, PI * m / (2.0 * order as f64))).exp()
        })
        .collect();
    let (poles, zeros, mut k): (Vec<Complex64>, Vec<Complex64>, f64) = match btype {
        BType::Lowpass => {
            let p: Vec<Complex64> = proto.iter().map(|&p| p * warped).collect();
            (p, vec![], warped.powi(order as i32))
        }
        BType::Highpass => {
            let p: Vec<Complex64> = proto.iter().map(|&p| warped / p).collect();
            let prod_neg_p = proto.iter().fold(Complex64::new(1.0, 0.0), |acc, &p| acc * (-p));
            (p, vec![Complex64::new(0.0, 0.0); order], (Complex64::new(1.0, 0.0) / prod_neg_p).re)
        }
    };
    // bilinear
    let fs2c = Complex64::new(fs2, 0.0);
    let pz: Vec<Complex64> = poles.iter().map(|&p| (fs2c + p) / (fs2c - p)).collect();
    let mut zz: Vec<Complex64> = zeros.iter().map(|&z| (fs2c + z) / (fs2c - z)).collect();
    let num = zeros.iter().fold(Complex64::new(1.0, 0.0), |acc, &z| acc * (fs2c - z));
    let den = poles.iter().fold(Complex64::new(1.0, 0.0), |acc, &p| acc * (fs2c - p));
    k *= (num / den).re;
    while zz.len() < pz.len() {
        zz.push(Complex64::new(-1.0, 0.0));
    }
    // pair conjugate poles (upper half-plane ones), zeros are all real (+1 or -1)
    let mut uppers: Vec<Complex64> = pz.iter().copied().filter(|p| p.im > 1e-12).collect();
    uppers.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
    let reals: Vec<f64> = pz.iter().filter(|p| p.im.abs() <= 1e-12).map(|p| p.re).collect();
    let zr: Vec<f64> = zz.iter().map(|z| z.re).collect();
    let mut sos = Vec::new();
    let mut zi = 0;
    for p in &uppers {
        let (z1, z2) = (zr[zi], zr[zi + 1]);
        zi += 2;
        sos.push([1.0, -(z1 + z2), z1 * z2, 1.0, -2.0 * p.re, p.norm_sqr()]);
    }
    for r in reals {
        let z1 = zr[zi];
        zi += 1;
        sos.push([1.0, -z1, 0.0, 1.0, -r, 0.0]);
    }
    if let Some(first) = sos.first_mut() {
        for b in first.iter_mut().take(3) {
            *b *= k;
        }
    }
    sos
}

/// `scipy.signal.sosfilt` (direct form II transposed, zero initial state).
pub fn sosfilt(sos: &[[f64; 6]], x: &mut [f64]) {
    for s in sos {
        let (b0, b1, b2, a1, a2) = (s[0], s[1], s[2], s[4], s[5]);
        let (mut z0, mut z1) = (0.0, 0.0);
        for v in x.iter_mut() {
            let xin = *v;
            let y = b0 * xin + z0;
            z0 = b1 * xin - a1 * y + z1;
            z1 = b2 * xin - a2 * y;
            *v = y;
        }
    }
}

/// Apply the full tape chain to a mono signal.
pub fn degrade(x: &[f32], sr: u32, p: &TapeParams) -> Result<Vec<f32>, String> {
    Ok(degrade_channels(&[x], sr, p)?.remove(0))
}

/// Apply the full tape chain to a signal given as one slice per channel (equal lengths).
/// Mirrors Python's `degrade` on an (n, channels) array: one shared speed warp and
/// dropouts on every channel at once (it is one tape transport), saturation and filters
/// per channel, independent hiss per channel, and `azimuth_ms` delays the second channel.
pub fn degrade_channels(chans: &[&[f32]], sr: u32, p: &TapeParams) -> Result<Vec<Vec<f32>>, String> {
    if !(p.speed.is_finite() && p.speed > 0.05 && p.speed < 20.0) {
        return Err("speed must be between 0.05 and 20".into());
    }
    if p.dropout_ms.0 < 0.0 || p.dropout_ms.1 < p.dropout_ms.0 {
        return Err("dropout_ms must be (min, max) with 0 <= min <= max".into());
    }
    if !p.azimuth_ms.is_finite() || p.azimuth_ms.abs() > 1000.0 {
        return Err("azimuth_ms must be between -1000 and 1000".into());
    }
    if chans.is_empty() {
        return Ok(Vec::new());
    }
    let n_in = chans[0].len();
    if chans.iter().any(|c| c.len() != n_in) {
        return Err("audio channels differ in length".into());
    }
    let mut rng = Rng::new(p.seed);
    let srf = sr as f64;
    let pos = warp_positions(n_in, sr, p, &mut rng);
    let mut ys: Vec<Vec<f64>> = chans
        .iter()
        .map(|c| {
            let xd: Vec<f64> = c.iter().map(|&v| v as f64).collect();
            match &pos {
                Some(pos) => resample(&xd, pos),
                None => xd,
            }
        })
        .collect();
    if ys.len() > 1 && p.azimuth_ms != 0.0 {
        ys[1] = delay(&ys[1], p.azimuth_ms / 1000.0 * srf);
    }
    for y in ys.iter_mut() {
        if p.saturation > 0.0 {
            let norm = p.saturation.tanh();
            for v in y.iter_mut() {
                *v = (p.saturation * *v).tanh() / norm;
            }
        }
        if let Some(hp) = p.highpass_hz {
            if hp > 0.0 && hp < srf / 2.0 {
                sosfilt(&butter_sos(2, hp, BType::Highpass, srf), y);
            }
        }
        if let Some(lp) = p.lowpass_hz {
            if lp > 0.0 && lp < srf / 2.0 {
                sosfilt(&butter_sos(4, lp, BType::Lowpass, srf), y);
            }
        }
    }
    if p.dropouts_per_min > 0.0 {
        let mut refs: Vec<&mut [f64]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
        add_dropouts_channels(&mut refs, sr, p, &mut rng);
    }
    if let Some(db) = p.hiss_db {
        if db > -120.0 {
            let sigma = 10f64.powf(db / 20.0);
            // sample-major order, like numpy's normal(size=(n, channels))
            let n = ys[0].len();
            for i in 0..n {
                for y in ys.iter_mut() {
                    y[i] += rng.normal(0.0, sigma);
                }
            }
        }
    }
    Ok(ys.into_iter().map(|y| y.iter().map(|&v| v.clamp(-1.0, 1.0) as f32).collect()).collect())
}
