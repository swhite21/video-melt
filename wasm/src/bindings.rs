//! JavaScript API (wasm-bindgen). Configs and tape params cross the boundary as JSON
//! strings; sample and pixel buffers as typed arrays.

use wasm_bindgen::prelude::*;

use crate::config::{presets, SignalConfig};
use crate::decode::{decode_f32, DecodeOptions};
use crate::encode::StreamEncoder;
use crate::synthetic;
use crate::tapesim::{self, TapeParams};

fn parse_cfg(cfg_json: &str) -> Result<SignalConfig, JsError> {
    let cfg: SignalConfig = serde_json::from_str(cfg_json).map_err(|e| JsError::new(&format!("bad config: {e}")))?;
    cfg.validate().map_err(|e| JsError::new(&e))?;
    Ok(cfg)
}

/// `[{"name": "cassette", "config": {...}, "describe": "..."}, ...]`
#[wasm_bindgen]
pub fn presets_json() -> String {
    let v: Vec<_> = presets()
        .into_iter()
        .map(|(n, c)| serde_json::json!({ "name": n, "config": c.to_json_value(), "describe": c.describe() }))
        .collect();
    serde_json::to_string(&v).unwrap()
}

/// Validate a config. Returns `{"config": {... with t_line/t_frame/realtime_fps}, "describe": "..."}`.
#[wasm_bindgen]
pub fn config_info(cfg_json: &str) -> Result<String, JsError> {
    let cfg = parse_cfg(cfg_json)?;
    Ok(serde_json::json!({ "config": cfg.to_json_value(), "describe": cfg.describe() }).to_string())
}

/// Phase-continuous streaming encoder.
#[wasm_bindgen]
pub struct Encoder {
    inner: StreamEncoder,
}

#[wasm_bindgen]
impl Encoder {
    #[wasm_bindgen(constructor)]
    pub fn new(cfg_json: &str) -> Result<Encoder, JsError> {
        let cfg = parse_cfg(cfg_json)?;
        Ok(Encoder { inner: StreamEncoder::new(cfg).map_err(|e| JsError::new(&e))? })
    }

    /// Black-level leader / trailer tone.
    pub fn leader(&mut self) -> Vec<f32> {
        self.inner.leader()
    }

    pub fn tone(&mut self, freq: f64, seconds: f64) -> Vec<f32> {
        self.inner.tone(freq, seconds)
    }

    /// One row-major (height, width) luma frame in [0, 1], or (height, width, 3) interleaved
    /// RGB when the config's `color` is "yuv" -> audio samples.
    pub fn encode_frame(&mut self, frame: &[f32]) -> Result<Vec<f32>, JsError> {
        self.inner.encode_frame(frame).map_err(|e| JsError::new(&e))
    }
}

#[wasm_bindgen]
pub struct DecodeOutput {
    frames: Vec<f32>,
    starts: Vec<f64>,
    stats: String,
    channels: usize,
}

#[wasm_bindgen]
impl DecodeOutput {
    /// All frames concatenated: n * height * width * channels values in [0, 1].
    pub fn take_frames(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.frames)
    }

    /// Sample index where each frame began.
    pub fn take_starts(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.starts)
    }

    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> String {
        self.stats.clone()
    }

    /// Values per pixel: 1 (luma) or 3 (interleaved RGB).
    #[wasm_bindgen(getter)]
    pub fn channels(&self) -> usize {
        self.channels
    }
}

/// Decode mono audio. `cfg_json.sample_rate` must be the audio's sample rate.
#[wasm_bindgen]
pub fn decode(samples: &[f32], cfg_json: &str, hold: bool, speed_comp: bool, smooth: f64) -> Result<DecodeOutput, JsError> {
    let cfg = parse_cfg(cfg_json)?;
    let res = decode_f32(samples, &cfg, DecodeOptions { hold, speed_comp, smooth }).map_err(|e| JsError::new(&e))?;
    let mut frames = Vec::with_capacity(res.frames.len() * cfg.width * cfg.height * cfg.channels());
    for f in &res.frames {
        frames.extend_from_slice(f);
    }
    Ok(DecodeOutput {
        frames,
        starts: res.frame_starts.iter().map(|&s| s as f64).collect(),
        stats: serde_json::to_string(&res.stats).unwrap(),
        channels: cfg.channels(),
    })
}

/// `[{"name": "worn", "params": {...}}, ...]`
#[wasm_bindgen]
pub fn tape_presets_json() -> String {
    let v: Vec<_> = tapesim::tape_presets()
        .into_iter()
        .map(|(n, p)| serde_json::json!({ "name": n, "params": p }))
        .collect();
    serde_json::to_string(&v).unwrap()
}

/// Run the tape simulator over mono audio.
#[wasm_bindgen]
pub fn degrade(samples: &[f32], sample_rate: u32, params_json: &str) -> Result<Vec<f32>, JsError> {
    let p: TapeParams = serde_json::from_str(params_json).map_err(|e| JsError::new(&format!("bad tape params: {e}")))?;
    tapesim::degrade(samples, sample_rate, &p).map_err(|e| JsError::new(&e))
}

/// Built-in test clip frame: (height, width) luma, or (height, width, 3) RGB if `color`.
#[wasm_bindgen]
pub fn synthetic_frame(t: f64, width: usize, height: usize, color: bool) -> Vec<f32> {
    if color {
        synthetic::synthetic_frame_rgb(t, width, height)
    } else {
        synthetic::synthetic_frame(t, width, height)
    }
}
