// AudioWorklet processors for live mode. Plain JS (loaded with addModule as-is).
// They only move samples: all DSP happens in the WebAssembly worker.

/** Plays queued sample chunks; asks for more when the queue runs low (live TX). */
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
      if (d.samples) {
        this.queue.push(d.samples);
        this.buffered += d.samples.length;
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
      const n = Math.min(ch0.length - i, q.length - this.offset);
      ch0.set(q.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      this.buffered -= n;
      if (this.offset >= q.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    if (i < ch0.length) {
      ch0.fill(0, i);
      if (this.started) this.underruns++;
    }
    for (let c = 1; c < out.length; c++) out[c].set(ch0);
    if (this.buffered < this.lowWater && !this.requested) {
      this.requested = true;
      this.port.postMessage({ need: true, buffered: this.buffered, underruns: this.underruns });
    }
    return true;
  }
}

/** Forwards one input channel in chunks to a MessagePort (the decoder worker); reports peaks (live RX). */
class VmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.channel = options.processorOptions.channel || 0;
    this.size = options.processorOptions.chunk || 2048;
    this.chunk = new Float32Array(this.size);
    this.n = 0;
    this.peak = 0;
    this.sink = null;
    this.port.onmessage = (e) => {
      if (e.data.sink) this.sink = e.data.sink;
      if (e.data.channel !== undefined) this.channel = e.data.channel;
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[Math.min(this.channel, input.length - 1)];
    for (let i = 0; i < ch.length; i++) {
      const v = ch[i];
      this.chunk[this.n++] = v;
      const a = v < 0 ? -v : v;
      if (a > this.peak) this.peak = a;
      if (this.n === this.size) {
        if (this.sink) this.sink.postMessage(this.chunk, [this.chunk.buffer]);
        this.chunk = new Float32Array(this.size);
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
