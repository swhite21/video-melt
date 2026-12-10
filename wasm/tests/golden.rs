//! Parity with the Python reference. Fixtures come from `scripts/make_golden.py`.
//! If they are missing the tests are skipped, unless VMELT_REQUIRE_GOLDEN=1 (CI).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use video_melt_core::decode::{decode_channels, DecodeOptions};
use video_melt_core::encode::{encode_frames, frame_frequencies};
use video_melt_core::tapesim::{butter_sos, sosfilt, BType};
use video_melt_core::SignalConfig;

fn fixtures() -> Option<(PathBuf, Value)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    match fs::read_to_string(dir.join("manifest.json")) {
        Ok(s) => Some((dir, serde_json::from_str(&s).unwrap())),
        Err(_) => {
            if std::env::var("VMELT_REQUIRE_GOLDEN").as_deref() == Ok("1") {
                panic!("golden fixtures missing: run `python scripts/make_golden.py`");
            }
            eprintln!("skipping golden tests: run `python scripts/make_golden.py` first");
            None
        }
    }
}

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    fs::read(dir.join(name)).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn read_f64(dir: &Path, name: &str) -> Vec<f64> {
    fs::read(dir.join(name)).unwrap().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

fn cfg_of(v: &Value) -> SignalConfig {
    serde_json::from_value(v["config"].clone()).unwrap()
}

/// Per-channel tracks -> interleaved (n, channels), the layout of the fixtures.
fn interleave<T: Copy>(chans: &[Vec<T>]) -> Vec<T> {
    let n = chans[0].len();
    (0..n).flat_map(|i| chans.iter().map(move |c| c[i])).collect()
}

/// Interleaved (n, channels) -> per-channel tracks.
fn deinterleave<T: Copy>(x: &[T], channels: usize) -> Vec<Vec<T>> {
    (0..channels).map(|c| x.iter().skip(c).step_by(channels).copied().collect()).collect()
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (1.0 / mse.max(1e-12)).log10()
}

#[test]
fn encode_matches_python() {
    let Some((dir, m)) = fixtures() else { return };
    for case in m["encode"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg = cfg_of(case);
        let n = cfg.width * cfg.height * cfg.channels();
        let flat = read_f32(&dir, case["frames"].as_str().unwrap());
        let frames: Vec<Vec<f32>> = flat.chunks_exact(n).map(|c| c.to_vec()).collect();
        assert_eq!(frames.len() as u64, case["n_frames"].as_u64().unwrap());

        assert_eq!(case["audio_channels"].as_u64().unwrap() as usize, cfg.audio_channels(), "{name}: channels");
        let freqs = interleave(&frame_frequencies(&frames[0], &cfg).unwrap());
        let want_freqs = read_f64(&dir, case["freqs0"].as_str().unwrap());
        assert_eq!(freqs.len(), want_freqs.len(), "{name}: frame length");
        let fmax = freqs.iter().zip(&want_freqs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        // fixtures store the frames as f32 while Python encoded the f64 originals: ~1e-8 relative
        assert!(fmax < 1e-3, "{name}: frequency track differs by {fmax} Hz");

        let audio = interleave(&encode_frames(&frames, &cfg).unwrap());
        let want = read_f32(&dir, case["audio"].as_str().unwrap());
        assert_eq!(audio.len(), want.len(), "{name}: audio length");
        let amax = audio.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(amax < 1e-4, "{name}: audio differs by {amax}");
        eprintln!("{name}: freq max diff {fmax:.2e} Hz, audio max diff {amax:.2e}");
    }
}

#[test]
fn decode_matches_python() {
    let Some((dir, m)) = fixtures() else { return };
    for case in m["decode"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg = cfg_of(case);
        let o = &case["options"];
        let opts = DecodeOptions {
            hold: o["hold"].as_bool().unwrap(),
            speed_comp: o["speed_comp"].as_bool().unwrap(),
            smooth: o["smooth"].as_f64().unwrap(),
        };
        let audio: Vec<f64> = read_f32(&dir, case["audio"].as_str().unwrap()).iter().map(|&v| v as f64).collect();
        let chans = deinterleave(&audio, case["audio_channels"].as_u64().unwrap() as usize);
        let refs: Vec<&[f64]> = chans.iter().map(|c| c.as_slice()).collect();
        let res = decode_channels(&refs, &cfg, opts).unwrap();
        let st = &case["stats"];
        let want_frames = st["frames"].as_u64().unwrap() as usize;
        assert_eq!(res.frames.len(), want_frames, "{name}: frame count, rust stats {:?} python {st}", res.stats);
        for key in ["vsyncs", "hsyncs", "sync_lines", "flywheel_lines", "flywheel_frames"] {
            let got = match key {
                "vsyncs" => res.stats.vsyncs,
                "hsyncs" => res.stats.hsyncs,
                "sync_lines" => res.stats.sync_lines,
                "flywheel_lines" => res.stats.flywheel_lines,
                _ => res.stats.flywheel_frames,
            } as i64;
            let want = st[key].as_i64().unwrap();
            assert!((got - want).abs() <= 1, "{name}: {key} {got} vs python {want}");
        }
        let dp = (res.stats.pitch - st["pitch"].as_f64().unwrap()).abs();
        assert!(dp < 1e-3, "{name}: pitch differs by {dp}");
        let dl = (res.stats.line_period_ratio - st["line_period_ratio"].as_f64().unwrap()).abs();
        assert!(dl < 1e-3, "{name}: line period ratio differs by {dl}");

        let starts: Vec<i64> = case["starts"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        for (a, b) in res.frame_starts.iter().zip(&starts) {
            assert!((a - b).abs() <= 2, "{name}: frame start {a} vs python {b}");
        }

        assert_eq!(res.stats.channels as u64, st["channels"].as_u64().unwrap(), "{name}: channels");
        let n = cfg.width * cfg.height * cfg.channels();
        let want = read_f32(&dir, case["decoded"].as_str().unwrap());
        let mut worst = f64::INFINITY;
        for (i, (got, exp)) in res.frames.iter().zip(want.chunks_exact(n)).enumerate() {
            let p = psnr(got, exp);
            worst = worst.min(p);
            assert!(p > 40.0, "{name}: frame {i} PSNR vs python {p:.1} dB");
        }
        eprintln!("{name}: {} frames, worst PSNR vs python {worst:.1} dB", res.frames.len());
    }
}

#[test]
fn butterworth_matches_scipy() {
    let Some((dir, m)) = fixtures() else { return };
    let x = read_f64(&dir, "butter_input.f64");
    for case in m["butter"].as_array().unwrap() {
        let btype = if case["btype"] == "lowpass" { BType::Lowpass } else { BType::Highpass };
        let sos = butter_sos(
            case["order"].as_u64().unwrap() as usize,
            case["cutoff"].as_f64().unwrap(),
            btype,
            case["fs"].as_f64().unwrap(),
        );
        let mut y = x.clone();
        sosfilt(&sos, &mut y);
        let want = read_f64(&dir, case["output"].as_str().unwrap());
        let err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-6, "{case}: sosfilt output differs by {err}");
        // overall gain matches: product of all b0 coefficients
        let want_sos = case["sos"].as_array().unwrap();
        let g: f64 = want_sos.iter().map(|s| s[0].as_f64().unwrap()).product();
        let mine: f64 = sos.iter().map(|s| s[0]).product();
        assert!((g - mine).abs() < 1e-6 * g.abs().max(1e-12) + 1e-12, "gain {mine} vs scipy {g}");
    }
}
