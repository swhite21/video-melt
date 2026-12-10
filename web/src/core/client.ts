// Promise wrapper around the core Web Worker.
import type { ConfigInfo, DecodeOptions, DecodeStats, Preset, SignalConfig, TapeParams, TapePreset } from "../types";

type Pending = { resolve: (v: any) => void; reject: (e: Error) => void };

export class CoreClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private listeners = new Map<string, Set<(data: any) => void>>();

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent) => {
      const d = ev.data;
      if (d.event) {
        this.listeners.get(d.event)?.forEach((fn) => fn(d));
        return;
      }
      const p = this.pending.get(d.id);
      if (!p) return;
      this.pending.delete(d.id);
      if (d.ok) p.resolve(d.result);
      else p.reject(new Error(d.error));
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || "worker crashed");
      this.pending.forEach((p) => p.reject(err));
      this.pending.clear();
    };
  }

  private call<T>(op: string, msg: Record<string, unknown> = {}, transfer: Transferable[] = []): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, op, ...msg }, transfer);
    });
  }

  terminate() {
    this.worker.terminate();
    const err = new Error("worker terminated");
    this.pending.forEach((p) => p.reject(err));
    this.pending.clear();
  }

  on(event: string, fn: (data: any) => void): () => void {
    if (!this.listeners.has(event)) this.listeners.set(event, new Set());
    this.listeners.get(event)!.add(fn);
    return () => this.listeners.get(event)!.delete(fn);
  }

  presets() {
    return this.call<{ presets: Preset[]; tapePresets: TapePreset[] }>("presets");
  }
  configInfo(cfg: SignalConfig) {
    return this.call<ConfigInfo>("configInfo", { cfg });
  }
  encoderNew(cfg: SignalConfig) {
    return this.call<number>("encoderNew", { cfg });
  }
  /** Leader tone: one Float32Array per audio channel. */
  encoderLeader(key: number) {
    return this.call<Float32Array[]>("encoderLeader", { key });
  }
  /** One frame -> one Float32Array per audio channel. `frame` is transferred (unusable afterwards). */
  encodeFrame(key: number, frame: Float32Array) {
    return this.call<Float32Array[]>("encodeFrame", { key, frame }, [frame.buffer as ArrayBuffer]);
  }
  encoderFree(key: number) {
    return this.call<null>("encoderFree", { key });
  }
  /** `audio`: one Float32Array per channel — one for a mono format, two for stereo. */
  decode(audio: Float32Array[], cfg: SignalConfig, opts: DecodeOptions) {
    return this.call<{ frames: Float32Array; starts: Float64Array; stats: DecodeStats; channels: number; ms: number }>("decode", {
      audio,
      cfg,
      opts,
    });
  }
  /** Tape-simulate one or more channels (they share one tape transport). */
  degrade(audio: Float32Array[], sampleRate: number, params: TapeParams) {
    return this.call<Float32Array[]>("degrade", { audio, sampleRate, params });
  }
  /** Test clip frame: W x H luma, or W x H x 3 RGB if `color`. */
  synthetic(t: number, width: number, height: number, color = false) {
    return this.call<Float32Array>("synthetic", { t, width, height, color });
  }
  rxStart(cfg: SignalConfig, opts: DecodeOptions, port: MessagePort) {
    return this.call<null>("rxStart", { cfg, opts, port }, [port]);
  }
  rxOptions(opts: DecodeOptions) {
    return this.call<null>("rxOptions", { opts });
  }
  rxStop() {
    return this.call<null>("rxStop");
  }
}
