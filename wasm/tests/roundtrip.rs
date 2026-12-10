//! Rust ports of tests/test_roundtrip.py: these need no fixtures.

use video_melt_core::decode::{decode, decode_channels_f32, decode_f32, DecodeOptions};
use video_melt_core::encode::{encode_frames, frame_frequencies, StreamEncoder};
use video_melt_core::tapesim::{degrade, degrade_channels, dropout_envelope, tape_presets, Rng, TapeParams};
use video_melt_core::color::rgb_to_yuv;
use video_melt_core::{get_preset, presets, synthetic_clip, synthetic_clip_rgb, ColorMode, SignalConfig, StereoMode};

fn clip(cfg: &SignalConfig, n: usize) -> Vec<Vec<f32>> {
    if cfg.color == ColorMode::Yuv {
        synthetic_clip_rgb(n, cfg.width, cfg.height, cfg.realtime_fps())
    } else {
        synthetic_clip(n, cfg.width, cfg.height, cfg.realtime_fps())
    }
}

/// Encode a mono config's frames to its one audio channel.
fn enc1(frames: &[Vec<f32>], cfg: &SignalConfig) -> Vec<f32> {
    assert_eq!(cfg.audio_channels(), 1);
    encode_frames(frames, cfg).unwrap().remove(0)
}

fn refs(chans: &[Vec<f32>]) -> Vec<&[f32]> {
    chans.iter().map(|c| c.as_slice()).collect()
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
        assert_eq!(audio.len(), cfg.audio_channels(), "{name}");
        assert!(audio.iter().flatten().all(|v| v.abs() <= 1.0));
        let res = decode_channels_f32(&refs(&audio), &cfg, DecodeOptions::default()).unwrap();
        assert_eq!(res.frames.len(), frames.len(), "{name}");
        for (src, out) in frames.iter().zip(&res.frames) {
            assert_eq!(out.len(), cfg.width * cfg.height * cfg.channels());
            assert!(psnr(src, out) > 22.0, "{name}");
            assert!(corr(src, out) > 0.95, "{name}");
        }
    }
}

#[test]
fn frame_duration_matches_config() {
    let cfg = get_preset("cassette").unwrap();
    let f = frame_frequencies(&vec![0.0; cfg.width * cfg.height], &cfg).unwrap().remove(0);
    assert!((f.len() as f64 / cfg.sample_rate as f64 - cfg.t_frame()).abs() < 1e-3);
    assert_eq!(f.iter().copied().fold(f64::INFINITY, f64::min), cfg.f_vsync);
    assert!((f.iter().copied().fold(0.0, f64::max) - cfg.f_black).abs() < 1e-9);
}

#[test]
fn custom_config_roundtrip() {
    let cfg = SignalConfig { width: 32, height: 24, sample_rate: 22050, pixel_rate: 3000.0, ..Default::default() };
    let frames = clip(&cfg, 4);
    let res = decode_f32(&enc1(&frames, &cfg), &cfg, DecodeOptions::default()).unwrap();
    assert_eq!(res.frames.len(), 4);
    let mean: f64 = frames.iter().zip(&res.frames).map(|(a, b)| psnr(a, b)).sum::<f64>() / 4.0;
    assert!(mean > 20.0);
}

#[test]
fn degraded_noise_speed_dropout() {
    let cfg = get_preset("cassette").unwrap();
    let n = 8;
    let frames = clip(&cfg, n);
    let audio: Vec<f64> = enc1(&frames, &cfg).iter().map(|&v| v as f64).collect();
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
    let audio = enc1(&clip(&cfg, 10), &cfg);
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
    let audio = enc1(&clip(&cfg, 2), &cfg);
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
    let res = decode_f32(&enc1(&frames, &cfg), &cfg, DecodeOptions::default()).unwrap();
    assert_eq!(res.frames.len(), 20);
    let mean: f64 = frames.iter().zip(&res.frames).map(|(a, b)| psnr(a, b)).sum::<f64>() / 20.0;
    assert!(mean > 22.0);
}

#[test]
fn no_hold_blanks_missing_lines() {
    let cfg = get_preset("cassette-lofi").unwrap();
    let frames = vec![vec![0.8f32; cfg.width * cfg.height]; 3];
    let mut audio = enc1(&frames, &cfg);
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
    let whole = enc1(&frames, &cfg);
    let mut enc = StreamEncoder::new(cfg.clone()).unwrap();
    let mut parts = enc.leader().remove(0);
    for f in &frames {
        parts.extend(enc.encode_frame(f).unwrap().remove(0));
    }
    parts.extend(enc.leader().remove(0));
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

// ---------------------------------------------------------------------------------- colour

/// Mean RGB over the frame, ignoring a 2-pixel border.
fn inner_mean_rgb(f: &[f32], cfg: &SignalConfig) -> [f64; 3] {
    let (w, h) = (cfg.width, cfg.height);
    let mut sum = [0.0f64; 3];
    let mut n = 0.0;
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            for c in 0..3 {
                sum[c] += f[(y * w + x) * 3 + c] as f64;
            }
            n += 1.0;
        }
    }
    sum.map(|v| v / n)
}

#[test]
fn color_config_defaults_and_json() {
    let cfg: SignalConfig = serde_json::from_str(r#"{"width": 40}"#).unwrap();
    assert_eq!(cfg.color, ColorMode::Mono);
    let cfg: SignalConfig = serde_json::from_str(r#"{"color": "yuv"}"#).unwrap();
    assert_eq!(cfg.channels(), 3);
    assert!(serde_json::from_str::<SignalConfig>(r#"{"color": "rgb"}"#).is_err());
    let c = get_preset("cassette-color").unwrap();
    let m = SignalConfig { color: ColorMode::Mono, ..c.clone() };
    assert!((c.t_line() - m.t_line() - 2.0 * c.chroma_width() as f64 / c.pixel_rate).abs() < 1e-12);
    assert!(frame_frequencies(&vec![0.0; c.width * c.height], &c).is_err());
}

#[test]
fn color_patches_keep_their_hue() {
    for name in ["cassette-color", "clean-color"] {
        let cfg = get_preset(name).unwrap();
        let frames: Vec<Vec<f32>> = (0..3)
            .map(|c| (0..cfg.width * cfg.height * 3).map(|i| if i % 3 == c { 0.9 } else { 0.1 }).collect())
            .collect();
        let res = decode_f32(&enc1(&frames, &cfg), &cfg, DecodeOptions::default()).unwrap();
        assert_eq!(res.frames.len(), 3, "{name}");
        assert_eq!(res.stats.channels, 3);
        for (c, out) in res.frames.iter().enumerate() {
            let m = inner_mean_rgb(out, &cfg);
            let others = (0..3).filter(|&k| k != c).map(|k| m[k]).fold(0.0, f64::max);
            assert!(m[c] - others > 0.5, "{name}: channel {c} mean {m:?}");
        }
    }
}

#[test]
fn color_tape_sim_still_decodes() {
    let cfg = get_preset("cassette-color").unwrap();
    let frames = clip(&cfg, 6);
    let p = TapeParams { speed: 0.99, wow_depth: 0.008, hiss_db: Some(-30.0), dropouts_per_min: 20.0, ..TapeParams::default() };
    let y = degrade(&enc1(&frames, &cfg), cfg.sample_rate, &p).unwrap();
    let res = decode_f32(&y, &cfg, DecodeOptions::default()).unwrap();
    assert!((5..=7).contains(&res.frames.len()), "{:?}", res.stats);
    for f in &res.frames {
        assert_eq!(f.len(), cfg.width * cfg.height * 3);
        assert!(f.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}

#[test]
fn color_pitch_shift_without_speed_comp_shifts_hue() {
    let cfg = get_preset("cassette-color").unwrap();
    let frames = vec![vec![0.5f32; cfg.width * cfg.height * 3]; 4];
    let audio = enc1(&frames, &cfg);
    let speed = 1.04;
    let n = ((audio.len() - 1) as f64 / speed).ceil() as usize;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let pos = i as f64 * speed;
            let j = pos.floor() as usize;
            let fr = pos - j as f64;
            audio[j] as f64 + fr * (audio[(j + 1).min(audio.len() - 1)] as f64 - audio[j] as f64)
        })
        .collect();
    let off = decode(&y, &cfg, DecodeOptions { speed_comp: false, ..Default::default() }).unwrap();
    assert_eq!(off.frames.len(), 4, "{:?}", off.stats);
    let m = inner_mean_rgb(off.frames.last().unwrap(), &cfg);
    let (_, u, v) = rgb_to_yuv(m[0], m[1], m[2]);
    assert!(u > 0.53 && v > 0.53, "u {u} v {v}");
    let on = decode(&y, &cfg, DecodeOptions::default()).unwrap();
    let m = inner_mean_rgb(on.frames.last().unwrap(), &cfg);
    assert!(m.iter().all(|c| (c - 0.5).abs() < 0.05), "{m:?}");
}

// ---------------------------------------------------------------------------------- stereo

#[test]
fn stereo_config_timing_and_validation() {
    let mono = get_preset("cassette").unwrap();
    let st = get_preset("cassette-stereo").unwrap();
    assert_eq!((st.audio_channels(), st.slots()), (2, mono.height / 2));
    assert!(st.t_frame() < 0.55 * mono.t_frame());
    let cc = get_preset("cassette-color-stereo").unwrap();
    assert!((cc.t_frame() - mono.t_frame()).abs() < 1e-12);
    assert!(SignalConfig { stereo: StereoMode::Chroma, ..Default::default() }.validate().is_err());
    let cfg: SignalConfig = serde_json::from_str(r#"{"stereo": "lines"}"#).unwrap();
    assert_eq!(cfg.stereo, StereoMode::Lines);
    assert!(serde_json::from_str::<SignalConfig>(r#"{"stereo": "both"}"#).is_err());
    let cfg: SignalConfig = serde_json::from_str(r#"{"width": 40}"#).unwrap();
    assert_eq!(cfg.stereo, StereoMode::Off);
}

#[test]
fn stereo_shares_sync_timing() {
    let cfg = get_preset("cassette-stereo").unwrap();
    let f = frame_frequencies(&vec![0.0; cfg.width * cfg.height], &cfg).unwrap();
    assert_eq!(f.len(), 2);
    assert_eq!(f[0].len(), f[1].len());
    assert!(f[0].iter().zip(&f[1]).all(|(a, b)| (*a < cfg.f_black) == (*b < cfg.f_black)));
}

#[test]
fn stereo_needs_two_channels() {
    let cfg = get_preset("cassette-stereo").unwrap();
    let audio = encode_frames(&clip(&cfg, 2), &cfg).unwrap();
    assert!(decode_f32(&audio[0], &cfg, DecodeOptions::default()).is_err());
    assert!(decode_channels_f32(&refs(&audio), &cfg, DecodeOptions::default()).is_ok());
}

#[test]
fn stereo_lines_odd_height() {
    for color in [ColorMode::Mono, ColorMode::Yuv] {
        let cfg = SignalConfig { width: 32, height: 25, color, ..get_preset("cassette-stereo").unwrap() };
        assert_eq!(cfg.slots(), 13);
        let frames = clip(&cfg, 4);
        let audio = encode_frames(&frames, &cfg).unwrap();
        let res = decode_channels_f32(&refs(&audio), &cfg, DecodeOptions::default()).unwrap();
        assert_eq!(res.frames.len(), 4);
        let mean: f64 = frames.iter().zip(&res.frames).map(|(a, b)| psnr(a, b)).sum::<f64>() / 4.0;
        assert!(mean > 20.0, "{color:?}: {mean}");
    }
}

#[test]
fn stereo_tape_sim_shares_the_transport() {
    let cfg = get_preset("cassette-stereo").unwrap();
    let frames = clip(&cfg, 12);
    let audio = encode_frames(&frames, &cfg).unwrap();
    // a duplicated signal without hiss stays identical on both channels: one warp, shared dropouts
    let quiet = TapeParams { hiss_db: None, dropouts_per_min: 30.0, ..TapeParams::default() };
    let dup = degrade_channels(&[&audio[0], &audio[0]], cfg.sample_rate, &quiet).unwrap();
    assert_eq!(dup[0], dup[1]);
    // the mono path is the one-channel case
    assert_eq!(degrade(&audio[0], cfg.sample_rate, &quiet).unwrap(), dup[0]);
    let p = TapeParams {
        speed: 0.99,
        wow_depth: 0.008,
        hiss_db: Some(-30.0),
        dropouts_per_min: 20.0,
        azimuth_ms: 0.15,
        ..TapeParams::default()
    };
    for seed in 0..3 {
        let y = degrade_channels(&refs(&audio), cfg.sample_rate, &TapeParams { seed, ..p.clone() }).unwrap();
        assert_eq!(y[0].len(), y[1].len());
        let res = decode_channels_f32(&refs(&y), &cfg, DecodeOptions::default()).unwrap();
        assert!((10..=13).contains(&res.frames.len()), "seed {seed}: {:?}", res.stats);
    }
}
