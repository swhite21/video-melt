//! video-melt signal core: FM raster video <-> audio.
//!
//! A Rust port of the pure-numpy reference in `src/video_melt/core/` (plus the tape
//! simulator and synthetic test clip), compiled to WebAssembly for the browser app.
//! Golden tests (`tests/golden.rs`) check it against the Python implementation.

pub mod color;
pub mod config;
pub mod decode;
pub mod encode;
pub mod synthetic;
pub mod tapesim;

#[cfg(target_arch = "wasm32")]
mod bindings;

pub use config::{get_preset, presets, ColorMode, SignalConfig, StereoMode};
pub use decode::{decode, decode_channels, decode_channels_f32, decode_f32, DecodeOptions, DecodeResult, DecodeStats};
pub use encode::{encode_frames, frame_frequencies, StreamEncoder};
pub use synthetic::{synthetic_clip, synthetic_clip_rgb, synthetic_frame, synthetic_frame_rgb};
pub use tapesim::{degrade, degrade_channels, tape_presets, TapeParams};
