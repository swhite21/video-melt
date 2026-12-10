// Live receive: the same approach as src/video_melt/live.py `receive()`.
// Audio chunks arrive from the capture AudioWorklet over a MessagePort; we keep a
// rolling window of ~2.5 frames, re-decode it every t_frame / 3 and report the
// newest frame that is complete inside the window. Chunks are Float32Array[] (one per
// channel); a stereo format keeps one window per channel.
import type * as Core from "../wasm-pkg/video_melt_core.js";
import { audioChannels, type DecodeOptions, type DecodeStats, type SignalConfig } from "../types";
import { joinPlanar } from "../audio/planar";

type CoreModule = typeof Core;

export class LiveReceiver {
  private bufs: Float32Array[];
  private len = 0;
  private timer: ReturnType<typeof setInterval>;
  private readonly frameSamples: number;
  private readonly cfgJson: string;
  private readonly sampleRate: number;
  private shownStart = -1;
  private samplesSeen = 0;

  constructor(
    private core: CoreModule,
    cfg: SignalConfig,
    private opts: DecodeOptions,
    private port: MessagePort,
    private onFrame: (frame: Float32Array, stats: DecodeStats & { window_s: number; complete: number }) => void,
  ) {
    const info = JSON.parse(core.config_info(JSON.stringify(cfg)));
    const tFrame: number = info.config.t_frame;
    this.frameSamples = Math.round(tFrame * cfg.sample_rate);
    const cap = Math.ceil(2.5 * tFrame * cfg.sample_rate);
    this.bufs = Array.from({ length: audioChannels(cfg) }, () => new Float32Array(cap));
    this.cfgJson = JSON.stringify(cfg);
    this.sampleRate = cfg.sample_rate;
    port.onmessage = (ev: MessageEvent<Float32Array[]>) => this.push(ev.data);
    this.timer = setInterval(() => this.tick(), Math.max(50, (tFrame * 1000) / 3));
  }

  setOptions(opts: DecodeOptions) {
    this.opts = opts;
  }

  /** `chunks`: one array per capture channel; a missing channel repeats the last one. */
  private push(chunks: Float32Array[]) {
    const n = chunks[0].length;
    const cap = this.bufs[0].length;
    this.samplesSeen += n;
    const at = (c: number) => chunks[Math.min(c, chunks.length - 1)];
    if (n >= cap) {
      this.bufs.forEach((b, c) => b.set(at(c).subarray(n - cap)));
      this.len = cap;
      return;
    }
    const overflow = this.len + n - cap;
    if (overflow > 0) {
      for (const b of this.bufs) b.copyWithin(0, overflow, this.len);
      this.len -= overflow;
    }
    this.bufs.forEach((b, c) => b.set(at(c), this.len));
    this.len += n;
  }

  private tick() {
    if (this.len <= this.frameSamples) return;
    const x = joinPlanar(this.bufs.map((b) => b.subarray(0, this.len)));
    const res = this.core.decode(x, this.cfgJson, this.opts.hold, this.opts.speed_comp, this.opts.smooth);
    const frames = res.take_frames();
    const starts = res.take_starts();
    const stats = JSON.parse(res.stats) as DecodeStats;
    res.free();
    const n = starts.length;
    if (n === 0) return;
    const px = frames.length / n;
    let pick = -1;
    let complete = 0;
    for (let i = 0; i < n; i++) {
      if (starts[i] + this.frameSamples <= this.len) {
        pick = i;
        complete++;
      }
    }
    if (pick < 0) return;
    // absolute position of the frame, so the same frame is not re-sent each tick
    const absStart = this.samplesSeen - this.len + starts[pick];
    if (Math.abs(absStart - this.shownStart) < this.frameSamples / 4) return;
    this.shownStart = absStart;
    const frame = frames.slice(pick * px, (pick + 1) * px);
    this.onFrame(frame, { ...stats, window_s: this.len / this.sampleRate, complete });
  }

  stop() {
    clearInterval(this.timer);
    this.port.onmessage = null;
    this.port.close();
  }
}
