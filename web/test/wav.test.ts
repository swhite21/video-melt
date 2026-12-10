import { describe, expect, it } from "vitest";
import { encodeWav, parseWav, pickChannel } from "../src/audio/wav";
import type { SignalConfig } from "../src/types";

const cfg = { width: 32, height: 24, sample_rate: 22050 } as SignalConfig;

function sine(n: number, f: number, sr: number) {
  return Float32Array.from({ length: n }, (_, i) => 0.7 * Math.sin((2 * Math.PI * f * i) / sr));
}

describe("wav", () => {
  for (const subtype of ["PCM_16", "PCM_24", "FLOAT"] as const) {
    it(`round-trips ${subtype} stereo with the vmlt chunk`, () => {
      const l = sine(1001, 440, 22050);
      const r = sine(1001, 880, 22050);
      const buf = encodeWav([l, r], 22050, subtype, cfg);
      const w = parseWav(buf)!;
      expect(w.sampleRate).toBe(22050);
      expect(w.channels).toHaveLength(2);
      expect(w.channels[0]).toHaveLength(1001);
      const tol = subtype === "PCM_16" ? 1e-4 : subtype === "PCM_24" ? 1e-6 : 0;
      for (let i = 0; i < l.length; i++) {
        expect(Math.abs(w.channels[0][i] - l[i])).toBeLessThanOrEqual(tol);
        expect(Math.abs(w.channels[1][i] - r[i])).toBeLessThanOrEqual(tol);
      }
      expect(w.format).toEqual(cfg);
    });
  }

  it("keeps the colour mode in the vmlt chunk", () => {
    const colour = { ...cfg, color: "yuv" } as SignalConfig;
    const w = parseWav(encodeWav([sine(100, 440, 22050)], 22050, "PCM_16", colour))!;
    expect(w.format?.color).toBe("yuv");
  });

  it("keeps the stereo mode in the vmlt chunk", () => {
    const stereo = { ...cfg, color: "yuv", stereo: "chroma" } as SignalConfig;
    const w = parseWav(encodeWav([sine(100, 440, 22050), sine(100, 880, 22050)], 22050, "PCM_16", stereo))!;
    expect(w.format?.stereo).toBe("chroma");
    expect(w.channels).toHaveLength(2);
  });

  it("works without metadata and rejects non-WAV data", () => {
    const w = parseWav(encodeWav([sine(10, 100, 8000)], 8000))!;
    expect(w.format).toBeUndefined();
    expect(parseWav(new TextEncoder().encode("ID3 not a wav at all").buffer)).toBeNull();
  });

  it("mixes and picks channels like io.read_wav", () => {
    const a = Float32Array.from([1, 0, -1]);
    const b = Float32Array.from([0, 1, 1]);
    expect([...pickChannel([a, b], "mix")]).toEqual([0.5, 0.5, 0]);
    expect(pickChannel([a, b], "right")).toBe(b);
    expect(pickChannel([a], "right")).toBe(a);
  });
});
