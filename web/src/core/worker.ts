/// <reference lib="webworker" />
// Web Worker that owns the WebAssembly signal core. All DSP runs here, off the UI thread.
import init, * as core from "../wasm-pkg/video_melt_core.js";
import wasmUrl from "../wasm-pkg/video_melt_core_bg.wasm?url";
import { audioChannels, type ConfigInfo, type DecodeOptions, type DecodeStats, type SignalConfig } from "../types";
import { LiveReceiver } from "./liveReceiver";
import { joinPlanar, splitPlanar } from "../audio/planar";

declare const self: DedicatedWorkerGlobalScope;

const ready = init({ module_or_path: wasmUrl });
const encoders = new Map<number, core.Encoder>();
let nextKey = 1;
let receiver: LiveReceiver | null = null;

type Handler = (msg: any) => unknown | Promise<unknown>;
type Out = { result: unknown; transfer?: Transferable[] };

function out(result: unknown, ...buffers: ArrayBufferView[]): Out {
  return { result, transfer: [...new Set(buffers.map((b) => b.buffer as ArrayBuffer))] };
}


const handlers: Record<string, Handler> = {
  presets: () =>
    out({ presets: JSON.parse(core.presets_json()), tapePresets: JSON.parse(core.tape_presets_json()) }),

  configInfo: (m: { cfg: SignalConfig }) => out(JSON.parse(core.config_info(JSON.stringify(m.cfg))) as ConfigInfo),

  encoderNew: (m: { cfg: SignalConfig }) => {
    const key = nextKey++;
    encoders.set(key, new core.Encoder(JSON.stringify(m.cfg)));
    return out(key);
  },
  encoderLeader: (m: { key: number }) => {
    const e = enc(m.key);
    const s = splitPlanar(e.leader(), e.audio_channels);
    return out(s, ...s);
  },
  encodeFrame: (m: { key: number; frame: Float32Array }) => {
    const e = enc(m.key);
    const s = splitPlanar(e.encode_frame(m.frame), e.audio_channels);
    return out(s, ...s);
  },
  encoderFree: (m: { key: number }) => {
    encoders.get(m.key)?.free();
    encoders.delete(m.key);
    return out(null);
  },

  decode: (m: { audio: Float32Array[]; cfg: SignalConfig; opts: DecodeOptions }) => {
    const t0 = performance.now();
    if (m.audio.length !== audioChannels(m.cfg)) {
      throw new Error(
        audioChannels(m.cfg) === 2 ? "This is a stereo format, but the audio has one channel." : "A mono format needs one channel.",
      );
    }
    const samples = joinPlanar(m.audio);
    const res = core.decode(samples, JSON.stringify(m.cfg), m.opts.hold, m.opts.speed_comp, m.opts.smooth);
    const frames = res.take_frames();
    const starts = res.take_starts();
    const stats = JSON.parse(res.stats) as DecodeStats;
    const channels = res.channels;
    res.free();
    return out({ frames, starts, stats, channels, ms: performance.now() - t0 }, frames, starts);
  },

  degrade: (m: { audio: Float32Array[]; sampleRate: number; params: unknown }) => {
    const n = m.audio.length;
    const y = splitPlanar(core.degrade(joinPlanar(m.audio), m.sampleRate, JSON.stringify(m.params), n), n);
    return out(y, ...y);
  },

  synthetic: (m: { t: number; width: number; height: number; color: boolean }) => {
    const f = core.synthetic_frame(m.t, m.width, m.height, m.color);
    return out(f, f);
  },

  // ---- live receive: rolling-window decode of audio arriving on a MessagePort
  rxStart: (m: { cfg: SignalConfig; opts: DecodeOptions; port: MessagePort }) => {
    receiver?.stop();
    receiver = new LiveReceiver(core, m.cfg, m.opts, m.port, (frame, stats) => {
      self.postMessage({ event: "rx", frame, stats }, [frame.buffer as ArrayBuffer]);
    });
    return out(null);
  },
  rxOptions: (m: { opts: DecodeOptions }) => {
    receiver?.setOptions(m.opts);
    return out(null);
  },
  rxStop: () => {
    receiver?.stop();
    receiver = null;
    return out(null);
  },
};

function enc(key: number): core.Encoder {
  const e = encoders.get(key);
  if (!e) throw new Error(`no encoder ${key}`);
  return e;
}

self.onmessage = async (ev: MessageEvent) => {
  const { id, op, ...msg } = ev.data;
  try {
    await ready;
    const h = handlers[op];
    if (!h) throw new Error(`unknown op ${op}`);
    const r = (await h(msg)) as Out;
    self.postMessage({ id, ok: true, result: r.result }, r.transfer ?? []);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ id, ok: false, error: message });
  }
};
