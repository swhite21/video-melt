//! Synthetic test footage: moving gradient, bouncing disc, bars. Mirrors `src/video_melt/synthetic.py`.

use std::f64::consts::PI;

/// One row-major (height, width) luminance frame in [0, 1] at time `t` seconds.
pub fn synthetic_frame(t: f64, width: usize, height: usize) -> Vec<f32> {
    let (wf, hf) = (width as f64, height as f64);
    let du = (width.max(2) - 1) as f64;
    let dv = (height.max(2) - 1) as f64;
    let cx = 0.5 + 0.3 * (2.0 * PI * 0.21 * t).sin();
    let cy = 0.5 + 0.3 * (2.0 * PI * 0.17 * t).cos();
    let r = 0.18;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let v = y as f64 / dv;
        for x in 0..width {
            let u = x as f64 / du;
            // drifting gradient
            let mut img = 0.15 + 0.35 * (0.5 + 0.5 * (2.0 * PI * (u + 0.15 * t)).sin());
            let dx = (u - cx) * wf / hf;
            if dx * dx + (v - cy) * (v - cy) < r * r {
                img = 0.95;
            }
            // scrolling checker bar at the bottom
            if v > 0.8 && (u * 8.0 + t).rem_euclid(2.0) < 1.0 {
                img = 0.05;
            }
            out.push(img.clamp(0.0, 1.0) as f32);
        }
    }
    out
}

/// One row-major (height, width, 3) interleaved RGB frame in [0, 1] at time `t`: the same
/// scene in colour (hue-drifting gradient, yellow disc, blue checker bar).
pub fn synthetic_frame_rgb(t: f64, width: usize, height: usize) -> Vec<f32> {
    let (wf, hf) = (width as f64, height as f64);
    let du = (width.max(2) - 1) as f64;
    let dv = (height.max(2) - 1) as f64;
    let cx = 0.5 + 0.3 * (2.0 * PI * 0.21 * t).sin();
    let cy = 0.5 + 0.3 * (2.0 * PI * 0.17 * t).cos();
    let r = 0.18;
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let v = y as f64 / dv;
        for x in 0..width {
            let u = x as f64 / du;
            // R, G, B gradients a third of a cycle apart
            let mut px = [0.0, 1.0 / 3.0, 2.0 / 3.0].map(|ph| 0.15 + 0.7 * (0.5 + 0.5 * (2.0 * PI * (u + 0.15 * t + ph)).sin()));
            let dx = (u - cx) * wf / hf;
            if dx * dx + (v - cy) * (v - cy) < r * r {
                px = [0.95, 0.85, 0.1];
            }
            if v > 0.8 && (u * 8.0 + t).rem_euclid(2.0) < 1.0 {
                px = [0.1, 0.25, 0.95];
            }
            out.extend(px.map(|c: f64| c.clamp(0.0, 1.0) as f32));
        }
    }
    out
}

pub fn synthetic_clip(n_frames: usize, width: usize, height: usize, fps: f64) -> Vec<Vec<f32>> {
    (0..n_frames).map(|i| synthetic_frame(i as f64 / fps, width, height)).collect()
}

pub fn synthetic_clip_rgb(n_frames: usize, width: usize, height: usize, fps: f64) -> Vec<Vec<f32>> {
    (0..n_frames).map(|i| synthetic_frame_rgb(i as f64 / fps, width, height)).collect()
}
