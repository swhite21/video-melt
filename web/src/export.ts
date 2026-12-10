// Exports for decoded video: a real-time recording of the WebGL canvas with the audio
// track (replaces `decode -o out.mp4 --with-audio`), or the frames as PNGs in a zip
// (replaces `--frames-dir`).
import { zipSync } from "fflate";
import type { Clip, Decoded } from "./types";

export function recorderMime(): { mime: string; ext: string } | null {
  if (typeof MediaRecorder === "undefined") return null;
  const candidates: [string, string][] = [
    ["video/mp4;codecs=avc1.42E01E,mp4a.40.2", "mp4"],
    ["video/mp4", "mp4"],
    ["video/webm;codecs=vp9,opus", "webm"],
    ["video/webm;codecs=vp8,opus", "webm"],
    ["video/webm", "webm"],
  ];
  for (const [mime, ext] of candidates) if (MediaRecorder.isTypeSupported(mime)) return { mime, ext };
  return null;
}

/**
 * Play the clip and record the canvas + audio. `drawAt(t)` must draw the frame for
 * audio time t. Runs in real time.
 */
export async function recordVideo(
  canvas: HTMLCanvasElement,
  clip: Clip,
  drawAt: (t: number) => void,
  onProgress: (t: number, total: number) => void,
  signal: AbortSignal,
): Promise<{ blob: Blob; ext: string }> {
  const fmt = recorderMime();
  if (!fmt) throw new Error("this browser cannot record video (MediaRecorder unsupported)");
  const ctx = new AudioContext();
  const buf = ctx.createBuffer(clip.channels.length, clip.channels[0].length, clip.sampleRate);
  clip.channels.forEach((ch, i) => buf.copyToChannel(ch as Float32Array<ArrayBuffer>, i));
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const dest = ctx.createMediaStreamDestination();
  src.connect(dest);
  const stream = new MediaStream([...canvas.captureStream(30).getVideoTracks(), ...dest.stream.getAudioTracks()]);
  const rec = new MediaRecorder(stream, { mimeType: fmt.mime, videoBitsPerSecond: 8_000_000 });
  const parts: Blob[] = [];
  rec.ondataavailable = (e) => e.data.size && parts.push(e.data);
  const stopped = new Promise<void>((r) => (rec.onstop = () => r()));
  const total = buf.duration;
  drawAt(0);
  await ctx.resume();
  rec.start(1000);
  const t0 = ctx.currentTime + 0.05;
  src.start(t0);
  await new Promise<void>((resolve) => {
    const tick = () => {
      const t = ctx.currentTime - t0;
      drawAt(Math.max(0, t));
      onProgress(Math.max(0, t), total);
      if (t >= total || signal.aborted) return resolve();
      requestAnimationFrame(tick);
    };
    src.onended = () => resolve();
    requestAnimationFrame(tick);
  });
  rec.stop();
  await stopped;
  src.disconnect();
  await ctx.close();
  stream.getTracks().forEach((t) => t.stop());
  if (signal.aborted) throw new DOMException("cancelled", "AbortError");
  return { blob: new Blob(parts, { type: fmt.mime.split(";")[0] }), ext: fmt.ext };
}

/** All frames as PNGs (frame_00000.png ...), upscaled like io.upscale(). */
export async function pngZip(d: Decoded, scale: number, smooth: boolean, onProgress: (i: number, n: number) => void): Promise<Blob> {
  const { width: w, height: h } = d;
  const ch = d.channels;
  const n = d.starts.length;
  const small = document.createElement("canvas");
  small.width = w;
  small.height = h;
  const sctx = small.getContext("2d")!;
  const big = document.createElement("canvas");
  big.width = w * scale;
  big.height = h * scale;
  const bctx = big.getContext("2d")!;
  bctx.imageSmoothingEnabled = smooth;
  const img = sctx.createImageData(w, h);
  const files: Record<string, Uint8Array> = {};
  for (let k = 0; k < n; k++) {
    const f = d.frames.subarray(k * w * h * ch, (k + 1) * w * h * ch);
    const byte = (x: number) => Math.round(Math.min(1, Math.max(0, x)) * 255);
    for (let i = 0; i < w * h; i++) {
      if (ch === 3) {
        img.data[i * 4] = byte(f[i * 3]);
        img.data[i * 4 + 1] = byte(f[i * 3 + 1]);
        img.data[i * 4 + 2] = byte(f[i * 3 + 2]);
      } else {
        img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = byte(f[i]);
      }
      img.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(img, 0, 0);
    bctx.clearRect(0, 0, big.width, big.height);
    bctx.drawImage(small, 0, 0, big.width, big.height);
    const blob = await new Promise<Blob>((r) => big.toBlob((b) => r(b!), "image/png"));
    files[`frame_${String(k).padStart(5, "0")}.png`] = new Uint8Array(await blob.arrayBuffer());
    onProgress(k + 1, n);
  }
  // PNGs are already compressed: store only
  return new Blob([zipSync(files, { level: 0 }) as Uint8Array<ArrayBuffer>], { type: "application/zip" });
}
