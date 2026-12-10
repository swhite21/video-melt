import type * as Core from "../src/wasm-pkg/video_melt_core.js";
import type { DecodeStats, SignalConfig } from "../src/types";

export function psnr(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return 10 * Math.log10(1 / Math.max(s / a.length, 1e-12));
}

export function decodeWithChannelPick(core: typeof Core, audio: Float32Array, cfg: SignalConfig) {
  const res = core.decode(audio, JSON.stringify(cfg), true, true, 1.0);
  const frames = res.take_frames();
  const starts = res.take_starts();
  const stats = JSON.parse(res.stats) as DecodeStats;
  res.free();
  return { frames, starts, stats };
}
