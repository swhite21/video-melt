// Multichannel audio crosses the wasm boundary channel-planar: [ch0..., ch1..., ...].

/** Split channel-planar audio into `n` channels, each with its own buffer (safe to transfer separately). */
export function splitPlanar(x: Float32Array, n: number): Float32Array[] {
  if (n === 1) return [x];
  const len = x.length / n;
  return Array.from({ length: n }, (_, c) => x.slice(c * len, (c + 1) * len));
}

/** Channels (equal lengths) -> one channel-planar buffer. One channel is returned as is. */
export function joinPlanar(chans: Float32Array[]): Float32Array {
  if (chans.length === 1) return chans[0];
  const len = chans[0].length;
  if (chans.some((c) => c.length !== len)) throw new Error("audio channels differ in length");
  const x = new Float32Array(len * chans.length);
  chans.forEach((c, i) => x.set(c, i * len));
  return x;
}
