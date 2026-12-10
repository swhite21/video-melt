//! Rust ports of tests/test_roundtrip.py: these need no fixtures.

use video_melt_core::decode::{decode, decode_f32, DecodeOptions};
use video_melt_core::encode::{encode_frames, frame_frequencies, StreamEncoder};
use video_melt_core::tapesim::{degrade, dropout_envelope, tape_presets, Rng, TapeParams};
use video_melt_core::{get_preset, presets, synthetic_clip, SignalConfig};

fn clip(cfg: &SignalConfig, n: usize) -> Vec<Vec<f32>> {
    synthetic_clip(n, cfg.width, cfg.height, cfg.realtime_fps())
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (1.0 / mse.max(1e-12)).log10()
}

fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (dx, dy) = (x as f64 - ma, y as f64 - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    sab / (saa * sbb).sqrt()
}

#[test]
fn clean_roundtrip_all_presets() {
    for (name, cfg) in presets() {
        let frames = clip(&cfg, 6);
        let audio = encode_frames(&frames, &cfg).unwrap();
        assert!(audio.iter().all(|v| v.abs() <= 1.0));
        let res = decode_f32(&audio, &cfg, DecodeOptions::default()).unwrap();
        assert_eq!(res.frames.len(), frames.len(), "{name}");
        for (src, out) in frames.iter().zip(&res.frames) {
            assert_eq!(out.len(), cfg.width * cfg.height);
            assert!(psnr(src, out) > 22.0, "{name}");
            assert!(corr(src, out) > 0.95, "{name}");
        }
    }
}

#[test]
fn frame_duration_matches_config() {
    let cfg = get_preset("cassette").unwrap();
    let f = frame_frequencies(&vec![0.0; cfg.width * cfg.height], &cfg).unwrap();
    assert!((f.len() as f64 / cfg.sample_rate as f64 - cfg.t_frame()).abs() < 1e-3);
    assert_eq!(f.iter().copied().fold(f64::INFINITY, f64::min), cfg.f_vsync);
    assert!((f.iter().copied().fold(0.0, f64::max) - cfg.f_black).abs() < 1e-9);
}

#[test]
fn custom_config_roundtrip() {
    let cfg = SignalConfig { width: 32, height: 24, sample_rate: 22050, pixel_rate: 3000.0, ..Default::default() };
    let frames = clip(&cfg, 4);
    let res = decode_f32(&encode_frames(&frames, &cfg).unwrap(), &cfg, DecodeOptions::default()).unwrap();
    assert_eq!(res.frames.len(), 4);
    let mean: f64 = frames.iter().zip(&res.frames).map(|(a, b)| psnr(a, b)).sum::<f64>() / 4.0;
    assert!(mean > 20.0);
}

#[test]
fn degraded_noise_speed_dropout() {
    let cfg = get_preset("cassette").unwrap();
    let n = 8;
    let frames = clip(&cfg, n);
    let audio: Vec<f64> = encode_frames(&frames, &cfg).unwrap().iter().map(|&v| v as f64).collect();
    let sr = cfg.sample_rate;
    let speed = 1.015;
    let mut y: Vec<f64> = Vec::new();
    let mut pos = 0.0;
    while pos < (audio.len() - 1) as f64 {
        let j = pos as usize;
        y.push(audio[j] + (pos - j as f64) * (audio[j + 1] - audio[j]));
        pos += speed;
    }
    let start = ((cfg.leader + 3.4 * cfg.t_frame()) / speed * sr as f64) as usize;
    let dur = (0.12 * sr as f64) as usize;
    for (v, e) in y[start..start + dur].iter_mut().zip(dropout_envelope(dur, sr, 0.02)) {
        *v *= e;
    }
    let mut rng = Rng::new(1);
    for v in y.iter_mut() {
        *v += rng.normal(0.0, 0.03);
    }
    let res = decode(&y, &cfg, DecodeOptions::default()).unwrap();
    assert!((res.frames.len() as i64 - n as i64).abs() <= 1, "{:?}", res.stats);
    assert!(1.005 < res.stats.pitch && res.stats.pitch < 1.03);
    let mut good: Vec<f64> =
        frames.iter().zip(&res.frames).enumerate().filter(|(i, _)| *i != 3).map(|(_, (a, b))| corr(a, b)).collect();
    good.sort_by(f64::total_cmp);
    assert!(good[good.len() / 2] > 0.8);
}

#[test]
fn tape_sim_chain_does_not_break_decoder() {
    let cfg = get_preset("cassette-lofi").unwrap();
    let audio = encode_frames(&clip(&cfg, 10), &cfg).unwrap();
    let harsh = TapeParams { speed: 0.98, wow_depth: 0.012, hiss_db: Some(-20.0), dropouts_per_min: 40.0, ..Default::default() };
    let mut cases = vec![TapeParams::default(), harsh];
    cases.extend(tape_presets().into_iter().map(|(_, p)| p));
    for (i, params) in cases.iter().enumerate() {
        for seed in 0..3 {
            let p = TapeParams { seed, ..params.clone() };
            let y = degrade(&audio, cfg.sample_rate, &p).unwrap();
            let res = decode_f32(&y, &cfg, DecodeOptions::default()).unwrap();
            assert!((8..=12).contains(&res.frames.len()), "case {i} seed {seed}: {:?}", res.stats);
            for f in &res.frames {
                assert_eq!(f.len(), cfg.width * cfg.height);
                assert!(f.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            }
        }
    }
}

#[test]
fn tape_sim_is_deterministic_per_seed() {
    let cfg = get_preset("cassette-lofi").unwrap();
    let audio = encode_frames(&clip(&cfg, 2), &cfg).unwrap();
    let p = TapeParams::default();
    assert_eq!(degrade(&audio, cfg.sample_rate, &p).unwrap(), degrade(&audio, cfg.sample_rate, &p).unwrap());
    let q = TapeParams { seed: 1, ..p };
    assert_ne!(degrade(&audio, cfg.sample_rate, &p).unwrap(), degrade(&audio, cfg.sample_rate, &q).unwrap());
}

#[test]
fn garbage_input_does_not_crash() {
    let cfg = get_preset("cassette").unwrap();
    let mut rng = Rng::new(0);
    let noise: Vec<f64> = (0..44100 * 3).map(|_| rng.normal(0.0, 0.3)).collect();
    for x in [vec![0.0; 44100], noise, vec![], vec![0.5; 1000], vec![0.1]] {
        let res = decode(&x, &cfg, DecodeOptions::default()).unwrap();
        assert!(res.frames.iter().all(|f| f.len() == cfg.width * cfg.height));
    }
}

#[test]
fn long_signal_blockwise_demod() {
    let cfg = get_preset("clean-fast").unwrap();
    let frames = clip(&cfg, 20);
    let res = decode_f32(&encode_frames(&frames, &cfg).unwrap(), &cfg, DecodeOptions::default()).unwrap();
    assert_eq!(res.frames.len(), 20);
    let mean: f64 = frames.iter().zip(&res.frames).map(|(a, b)| psnr(a, b)).sum::<f64>() / 20.0;
    assert!(mean > 22.0);
}

#[test]
fn no_hold_blanks_missing_lines() {
    let cfg = get_preset("cassette-lofi").unwrap();
    let frames = vec![vec![0.8f32; cfg.width * cfg.height]; 3];
    let mut audio = encode_frames(&frames, &cfg).unwrap();
    let cut = ((cfg.leader + 2.5 * cfg.t_frame()) * cfg.sample_rate as f64) as usize;
    audio[cut..].fill(0.0);
    let held = decode_f32(&audio, &cfg, DecodeOptions::default()).unwrap();
    let blank = decode_f32(&audio, &cfg, DecodeOptions { hold: false, ..Default::default() }).unwrap();
    let tail = |f: &Vec<f32>| {
        let n = 3 * cfg.width;
        f[f.len() - n..].iter().sum::<f32>() / n as f32
    };
    assert!(tail(held.frames.last().unwrap()) > 0.6);
    assert!(tail(blank.frames.last().unwrap()) < 0.1);
}

#[test]
fn stream_encoder_is_phase_continuous() {
    let cfg = get_preset("cassette-lofi").unwrap();
    let frames = clip(&cfg, 3);
    let whole = encode_frames(&frames, &cfg).unwrap();
    let mut enc = StreamEncoder::new(cfg.clone()).unwrap();
    let mut parts = enc.leader();
    for f in &frames {
        parts.extend(enc.encode_frame(f).unwrap());
    }
    parts.extend(enc.leader());
    assert_eq!(whole, parts);
}

#[test]
fn invalid_configs_are_rejected() {
    let bad = [
        SignalConfig { f_white: 30000.0, ..Default::default() },
        SignalConfig { f_hsync: 500.0, ..Default::default() },
        SignalConfig { width: 1, ..Default::default() },
        SignalConfig { t_vsync: 0.001, ..Default::default() },
    ];
    for c in bad {
        assert!(c.validate().is_err(), "{c:?}");
        assert!(decode(&[0.0; 10], &c, DecodeOptions::default()).is_err());
    }
}
