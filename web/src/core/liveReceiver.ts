// Live receive: the same approach as src/video_melt/live.py `receive()`.
// Audio chunks arrive from the capture AudioWorklet over a MessagePort; we keep a
// rolling window of ~2.5 frames, re-decode it every t_frame / 3 and report the
// newest frame that is complete inside the window.
import type * as Core from "../wasm-pkg/video_melt_core.js";
import type { DecodeOptions, DecodeStats, SignalConfig } from "../types";

type CoreModule = typeof Core;

export class LiveReceiver {
  private buf: Float32Array;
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
    this.buf = new Float32Array(Math.ceil(2.5 * tFrame * cfg.sample_rate));
    this.cfgJson = JSON.stringify(cfg);
    this.sampleRate = cfg.sample_rate;
    port.onmessage = (ev: MessageEvent<Float32Array>) => this.push(ev.data);
    this.timer = setInterval(() => this.tick(), Math.max(50, (tFrame * 1000) / 3));
  }

  setOptions(opts: DecodeOptions) {
    this.opts = opts;
  }

  private push(chunk: Float32Array) {
    const cap = this.buf.length;
    this.samplesSeen += chunk.length;
    if (chunk.length >= cap) {
      this.buf.set(chunk.subarray(chunk.length - cap));
      this.len = cap;
      return;
    }
    const overflow = this.len + chunk.length - cap;
    if (overflow > 0) {
      this.buf.copyWithin(0, overflow, this.len);
      this.len -= overflow;
    }
    this.buf.set(chunk, this.len);
    this.len += chunk.length;
  }

  private tick() {
    if (this.len <= this.frameSamples) return;
    const x = this.buf.subarray(0, this.len);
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
