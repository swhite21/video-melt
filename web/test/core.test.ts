// The real WebAssembly core, loaded in Node: synthetic -> encode -> decode round trips.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import * as core from "../src/wasm-pkg/video_melt_core.js";
import { decodeWithChannelPick, psnr } from "./helpers";
import type { Preset, SignalConfig, TapePreset } from "../src/types";

beforeAll(() => {
  const wasm = readFileSync(fileURLToPath(new URL("../src/wasm-pkg/video_melt_core_bg.wasm", import.meta.url)));
  core.initSync({ module: wasm });
});

function encode(cfg: SignalConfig, frames: Float32Array[]): Float32Array {
  const enc = new core.Encoder(JSON.stringify(cfg));
  const parts = [enc.leader(), ...frames.map((f) => enc.encode_frame(f)), enc.leader()];
  enc.free();
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

function clip(cfg: SignalConfig, n: number, fps: number): Float32Array[] {
  return Array.from({ length: n }, (_, i) => core.synthetic_frame(i / fps, cfg.width, cfg.height, cfg.color === "yuv"));
}

describe("wasm core", () => {
  it("lists the same presets as the Python CLI", () => {
    const presets = JSON.parse(core.presets_json()) as Preset[];
    expect(presets.map((p) => p.name)).toEqual([
      "cassette",
      "cassette-lofi",
      "clean",
      "clean-fast",
      "clean-hires",
      "cassette-color",
      "clean-color",
    ]);
    const tape = JSON.parse(core.tape_presets_json()) as TapePreset[];
    expect(tape.map((p) => p.name)).toEqual(["gentle", "worn", "trashed"]);
  });

  it("round-trips every preset", () => {
    for (const p of JSON.parse(core.presets_json()) as Preset[]) {
      const info = JSON.parse(core.config_info(JSON.stringify(p.config)));
      const frames = clip(p.config, 4, info.config.realtime_fps);
      const audio = encode(p.config, frames);
      expect(audio.reduce((m, v) => Math.max(m, Math.abs(v)), 0)).toBeLessThanOrEqual(1);
      const { frames: out, stats } = decodeWithChannelPick(core, audio, p.config);
      expect(stats.frames, p.name).toBe(4);
      const n = p.config.width * p.config.height * (p.config.color === "yuv" ? 3 : 1);
      expect(frames[0].length).toBe(n);
      frames.forEach((f, i) => expect(psnr(f, out.subarray(i * n, (i + 1) * n)), p.name).toBeGreaterThan(22));
    }
  });

  it("survives the tape simulator", () => {
    const presets = JSON.parse(core.presets_json()) as Preset[];
    const cfg = presets.find((p) => p.name === "cassette-lofi")!.config;
    const info = JSON.parse(core.config_info(JSON.stringify(cfg)));
    const audio = encode(cfg, clip(cfg, 10, info.config.realtime_fps));
    for (const t of JSON.parse(core.tape_presets_json()) as TapePreset[]) {
      const y = core.degrade(audio, cfg.sample_rate, JSON.stringify(t.params));
      const { stats } = decodeWithChannelPick(core, y, cfg);
      expect(stats.frames, t.name).toBeGreaterThanOrEqual(8);
      expect(stats.frames, t.name).toBeLessThanOrEqual(12);
    }
  });

  it("decodes colour with hue intact and reports 3 channels", () => {
    const presets = JSON.parse(core.presets_json()) as Preset[];
    const cfg = presets.find((p) => p.name === "cassette-color")!.config;
    const n = cfg.width * cfg.height;
    // solid red, green, blue frames
    const frames = [0, 1, 2].map((c) => Float32Array.from({ length: n * 3 }, (_, i) => (i % 3 === c ? 0.9 : 0.1)));
    const res = core.decode(encode(cfg, frames), JSON.stringify(cfg), true, true, 1);
    expect(res.channels).toBe(3);
    const out = res.take_frames();
    res.free();
    expect(out.length).toBe(3 * n * 3);
    for (let c = 0; c < 3; c++) {
      const mean = [0, 0, 0];
      for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) mean[k] += out[(c * n + i) * 3 + k] / n;
      expect(mean.indexOf(Math.max(...mean)), `frame ${c}: ${mean}`).toBe(c);
    }
    // a config without `color` is mono
    const mono = { ...cfg } as Partial<SignalConfig>;
    delete mono.color;
    expect(JSON.parse(core.config_info(JSON.stringify(mono))).config.color).toBe("mono");
    expect(() => core.config_info(JSON.stringify({ ...cfg, color: "rgb" }))).toThrow();
  });

  it("rejects invalid formats with a readable error", () => {
    const presets = JSON.parse(core.presets_json()) as Preset[];
    const bad = { ...presets[0].config, f_white: 30000 };
    expect(() => core.config_info(JSON.stringify(bad))).toThrow(/Nyquist/);
    expect(() => core.decode(new Float32Array(10), JSON.stringify(bad), true, true, 1)).toThrow(/Nyquist/);
  });
});
