// WAV reading/writing. We parse WAV ourselves so the file's native sample rate is kept
// (decodeAudioData would resample), and we store the signal format in a small `vmlt`
// RIFF chunk so a WAV made here can be decoded without re-entering its settings.
// DAWs usually drop unknown chunks; the format panel is the fallback.
import type { SignalConfig } from "../types";

export type WavSubtype = "PCM_16" | "PCM_24" | "FLOAT";

export interface WavData {
  channels: Float32Array[];
  sampleRate: number;
  format?: SignalConfig;
}

const META_ID = "vmlt";

function writeStr(v: DataView, off: number, s: string) {
  for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
}

function readStr(v: DataView, off: number, n: number) {
  let s = "";
  for (let i = 0; i < n; i++) s += String.fromCharCode(v.getUint8(off + i));
  return s;
}

export function encodeWav(
  channels: Float32Array[],
  sampleRate: number,
  subtype: WavSubtype = "PCM_16",
  format?: SignalConfig,
): ArrayBuffer {
  const nch = channels.length;
  const n = channels[0]?.length ?? 0;
  const bps = subtype === "PCM_16" ? 2 : subtype === "PCM_24" ? 3 : 4;
  const dataBytes = n * nch * bps;
  const meta = format ? new TextEncoder().encode(JSON.stringify({ video_melt: 1, config: format })) : null;
  const metaChunk = meta ? 8 + meta.length + (meta.length & 1) : 0;
  const size = 12 + 24 + metaChunk + 8 + dataBytes + (dataBytes & 1);
  const buf = new ArrayBuffer(size);
  const v = new DataView(buf);
  writeStr(v, 0, "RIFF");
  v.setUint32(4, size - 8, true);
  writeStr(v, 8, "WAVE");
  writeStr(v, 12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, subtype === "FLOAT" ? 3 : 1, true);
  v.setUint16(22, nch, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * nch * bps, true);
  v.setUint16(32, nch * bps, true);
  v.setUint16(34, bps * 8, true);
  let off = 36;
  if (meta) {
    writeStr(v, off, META_ID);
    v.setUint32(off + 4, meta.length, true);
    new Uint8Array(buf, off + 8, meta.length).set(meta);
    off += metaChunk;
  }
  writeStr(v, off, "data");
  v.setUint32(off + 4, dataBytes, true);
  off += 8;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nch; c++) {
      const x = Math.max(-1, Math.min(1, channels[c][i]));
      if (subtype === "FLOAT") {
        v.setFloat32(off, channels[c][i], true);
      } else if (subtype === "PCM_16") {
        // same rounding/clipping as libsndfile: scale by 32767, round
        v.setInt16(off, Math.round(x * 32767), true);
      } else {
        const s = Math.round(x * 8388607);
        v.setUint8(off, s & 0xff);
        v.setUint8(off + 1, (s >> 8) & 0xff);
        v.setUint8(off + 2, (s >> 16) & 0xff);
      }
      off += bps;
    }
  }
  return buf;
}

/** Parse a RIFF/WAVE file (PCM 8/16/24/32-bit, float 32/64, WAVE_FORMAT_EXTENSIBLE). Returns null if not a WAV. */
export function parseWav(buf: ArrayBuffer): WavData | null {
  if (buf.byteLength < 12) return null;
  const v = new DataView(buf);
  if (readStr(v, 0, 4) !== "RIFF" || readStr(v, 8, 4) !== "WAVE") return null;
  let off = 12;
  let fmt: { tag: number; nch: number; sr: number; bits: number; align: number } | null = null;
  let data: { off: number; len: number } | null = null;
  let format: SignalConfig | undefined;
  while (off + 8 <= buf.byteLength) {
    const id = readStr(v, off, 4);
    let len = v.getUint32(off + 4, true);
    const body = off + 8;
    if (id === "fmt ") {
      let tag = v.getUint16(body, true);
      if (tag === 0xfffe && len >= 26) tag = v.getUint16(body + 24, true);
      fmt = {
        tag,
        nch: v.getUint16(body + 2, true),
        sr: v.getUint32(body + 4, true),
        align: v.getUint16(body + 12, true),
        bits: v.getUint16(body + 14, true),
      };
    } else if (id === "data") {
      // streaming writers may leave the size at 0 / 0xFFFFFFFF
      if (len === 0 || body + len > buf.byteLength) len = buf.byteLength - body;
      data = { off: body, len };
    } else if (id === META_ID) {
      try {
        const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, body, len)));
        if (json?.config) format = json.config as SignalConfig;
      } catch {
        /* ignore broken metadata */
      }
    }
    off = body + len + (len & 1);
  }
  if (!fmt || !data) throw new Error("WAV file has no fmt or data chunk");
  const { tag, nch, sr, bits } = fmt;
  const bps = bits / 8;
  if (![1, 3].includes(tag)) throw new Error(`unsupported WAV encoding (format tag ${tag})`);
  if (nch < 1 || !Number.isInteger(bps) || bps < 1) throw new Error("unsupported WAV layout");
  const frameBytes = fmt.align || nch * bps;
  const n = Math.floor(data.len / frameBytes);
  const channels = Array.from({ length: nch }, () => new Float32Array(n));
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nch; c++) {
      const p = data.off + i * frameBytes + c * bps;
      let x: number;
      if (tag === 3) {
        x = bps === 8 ? v.getFloat64(p, true) : v.getFloat32(p, true);
      } else if (bps === 1) {
        x = (v.getUint8(p) - 128) / 128;
      } else if (bps === 2) {
        x = v.getInt16(p, true) / 32768;
      } else if (bps === 3) {
        const s = v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getInt8(p + 2) << 16);
        x = s / 8388608;
      } else {
        x = v.getInt32(p, true) / 2147483648;
      }
      channels[c][i] = x;
    }
  }
  return { channels, sampleRate: sr, format };
}

/** Load any audio file: WAV parsed natively, everything else through the browser's decoder. */
export async function loadAudioFile(file: Blob): Promise<WavData & { resampled: boolean }> {
  const buf = await file.arrayBuffer();
  const wav = parseWav(buf);
  if (wav) return { ...wav, resampled: false };
  // decodeAudioData resamples to the context rate; 48 kHz keeps every preset below Nyquist.
  const ctx = new OfflineAudioContext(1, 1, 48000);
  const ab = await ctx.decodeAudioData(buf);
  const channels = Array.from({ length: ab.numberOfChannels }, (_, c) => ab.getChannelData(c).slice());
  return { channels, sampleRate: ab.sampleRate, resampled: true };
}

export type ChannelChoice = "mix" | "left" | "right";

/** Mono signal from a clip, like `io.read_wav(channel=...)`. */
export function pickChannel(channels: Float32Array[], choice: ChannelChoice): Float32Array {
  if (channels.length === 1) return channels[0];
  if (choice === "left") return channels[0];
  if (choice === "right") return channels[1];
  const n = channels[0].length;
  const out = new Float32Array(n);
  for (const ch of channels) for (let i = 0; i < n; i++) out[i] += ch[i];
  for (let i = 0; i < n; i++) out[i] /= channels.length;
  return out;
}

export function concatFloat32(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}
