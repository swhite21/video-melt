//! Colour conversion helpers for the yuv mode. Mirrors `src/video_melt/core/color.py`.
//!
//! Full-range BT.601 (JPEG) YCbCr with all components in [0, 1]; neutral chroma is 0.5.

/// RGB in [0, 1] (clamped) -> (Y, U, V), each clamped to [0, 1].
#[inline]
pub fn rgb_to_yuv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let (r, g, b) = (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let u = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    let v = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    (y.clamp(0.0, 1.0), u.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
}

/// (Y, U, V) -> RGB clamped to [0, 1].
#[inline]
pub fn yuv_to_rgb(y: f64, u: f64, v: f64) -> [f64; 3] {
    let (du, dv) = (u - 0.5, v - 0.5);
    let r = y + 1.402 * dv;
    let g = y - 0.344136 * du - 0.714136 * dv;
    let b = y + 1.772 * du;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// `np.interp(x, xp, fp)` for increasing `xp`.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    // largest j with xp[j] <= x
    let j = xp.partition_point(|&v| v <= x) - 1;
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// Area-average a row into `n` equal cells (any ratio).
pub fn box_downsample(row: &[f64], n: usize) -> Vec<f64> {
    let w = row.len();
    let mut cs = Vec::with_capacity(w + 1);
    cs.push(0.0);
    let mut acc = 0.0;
    for &v in row {
        acc += v;
        cs.push(acc);
    }
    let grid: Vec<f64> = (0..=w).map(|i| i as f64).collect();
    let cell = w as f64 / n as f64;
    let integral: Vec<f64> = (0..=n).map(|k| interp(k as f64 * cell, &grid, &cs)).collect();
    integral.windows(2).map(|p| (p[1] - p[0]) / cell).collect()
}

/// `n` chroma cells -> `width` pixels, linear between cell centres (clamped at the edges).
pub fn chroma_upsample(cells: &[f64], width: usize) -> Vec<f64> {
    let n = cells.len();
    let cell = width as f64 / n as f64;
    let centres: Vec<f64> = (0..n).map(|k| (k as f64 + 0.5) * cell - 0.5).collect();
    (0..width).map(|x| interp(x as f64, &centres, cells)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv_roundtrip() {
        for &(r, g, b) in &[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.9, 0.1, 0.2), (0.2, 0.7, 0.4), (0.5, 0.5, 0.5)] {
            let (y, u, v) = rgb_to_yuv(r, g, b);
            let out = yuv_to_rgb(y, u, v);
            for (a, e) in out.iter().zip([r, g, b]) {
                assert!((a - e).abs() < 1e-4, "{r},{g},{b} -> {out:?}");
            }
        }
    }

    #[test]
    fn downsample_upsample() {
        assert_eq!(box_downsample(&[1.0, 3.0, 5.0, 7.0], 2), vec![2.0, 6.0]);
        assert_eq!(chroma_upsample(&[2.0, 6.0], 4), vec![2.0, 3.0, 5.0, 6.0]);
    }
}
