// AudioWorklet processors for live mode. Plain JS (loaded with addModule as-is).
// They only move samples: all DSP happens in the WebAssembly worker.

/** Plays queued sample chunks; asks for more when the queue runs low (live TX).
 * A chunk is `{channels: Float32Array[]}` (equal lengths); output channels beyond
 * the chunk's repeat its last channel, so mono plays on both sides. */
class VmPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.queue = [];
    this.offset = 0;
    this.buffered = 0;
    this.lowWater = options.processorOptions.lowWater;
    this.requested = false;
    this.underruns = 0;
    this.started = false;
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d.channels) {
        this.queue.push(d.channels);
        this.buffered += d.channels[0].length;
        this.requested = false;
        this.started = true;
      } else if (d.reset) {
        this.queue = [];
        this.offset = 0;
        this.buffered = 0;
        this.requested = false;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const ch0 = out[0];
    let i = 0;
    while (i < ch0.length && this.queue.length) {
      const q = this.queue[0];
      const n = Math.min(ch0.length - i, q[0].length - this.offset);
      for (let c = 0; c < out.length; c++) {
        out[c].set(q[Math.min(c, q.length - 1)].subarray(this.offset, this.offset + n), i);
      }
      i += n;
      this.offset += n;
      this.buffered -= n;
      if (this.offset >= q[0].length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    if (i < ch0.length) {
      for (const ch of out) ch.fill(0, i);
      if (this.started) this.underruns++;
    }
    if (this.buffered < this.lowWater && !this.requested) {
      this.requested = true;
      this.port.postMessage({ need: true, buffered: this.buffered, underruns: this.underruns });
    }
    return true;
  }
}

/** Forwards input audio in chunks to a MessagePort (the decoder worker); reports peaks (live RX).
 * Mono: one chosen input channel, posted as [chunk]. Stereo: the first two channels as
 * [left, right] (a mono input is repeated on both). */
class VmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.channel = options.processorOptions.channel || 0;
    this.lanes = options.processorOptions.stereo ? 2 : 1;
    this.size = options.processorOptions.chunk || 2048;
    this.chunks = this.fresh();
    this.n = 0;
    this.peak = 0;
    this.sink = null;
    this.port.onmessage = (e) => {
      if (e.data.sink) this.sink = e.data.sink;
      if (e.data.channel !== undefined) this.channel = e.data.channel;
    };
  }

  fresh() {
    return Array.from({ length: this.lanes }, () => new Float32Array(this.size));
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const srcs =
      this.lanes === 2
        ? [input[0], input[Math.min(1, input.length - 1)]]
        : [input[Math.min(this.channel, input.length - 1)]];
    const len = srcs[0].length;
    for (let i = 0; i < len; i++) {
      for (let c = 0; c < this.lanes; c++) {
        const v = srcs[c][i];
        this.chunks[c][this.n] = v;
        const a = v < 0 ? -v : v;
        if (a > this.peak) this.peak = a;
      }
      this.n++;
      if (this.n === this.size) {
        if (this.sink) this.sink.postMessage(this.chunks, this.chunks.map((c) => c.buffer));
        this.chunks = this.fresh();
        this.n = 0;
        this.port.postMessage({ peak: this.peak });
        this.peak = 0;
      }
    }
    return true;
  }
}

registerProcessor("vm-player", VmPlayer);
registerProcessor("vm-capture", VmCapture);
