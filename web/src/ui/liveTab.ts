// Live: webcam -> audio out (TX) and audio in -> live decoded picture (RX), like
// `video-melt live tx` / `live rx`. Both share one AudioContext at the format's sample
// rate, so "internal loopback" can wire TX straight into RX with no hardware.
import workletUrl from "../audio/worklets.js?url&no-inline";
import { CoreClient } from "../core/client";
import { LiveRecording, recorderMime } from "../export";
import { FrameRenderer } from "../gl/renderer";
import { FrameGrabber, listDevices, openWebcam, stopStream } from "../media/capture";
import type { AppState } from "../state";
import { audioChannels, type DecodeOptions, type DecodeStats, type SignalConfig } from "../types";
import { button, checkbox, clear, download, errorText, field, fmtTime, h, slider, toast } from "./dom";

interface Tx {
  node: AudioWorkletNode;
  gain: GainNode;
  key: number;
  stream: MediaStream;
  frames: number;
}

interface Rx {
  node: AudioWorkletNode;
  /** everything received passes through here on its way to `node` (and to a recording) */
  tap: GainNode;
  sink: GainNode;
  source: AudioNode | null;
  stream: MediaStream | null;
  core: CoreClient;
  off: () => void;
  stereo: boolean;
  gotFrame: boolean;
}

export function liveTab(state: AppState): HTMLElement {
  let ctx: AudioContext | null = null;
  let ctxCfg: SignalConfig | null = null;
  let tx: Tx | null = null;
  let rx: Rx | null = null;
  const rxOpts: DecodeOptions = { hold: true, speed_comp: true, smooth: 1.0 };
  let channel = 0;
  let loopback = true;
  let txLevel = 0.8;

  async function ensureCtx(): Promise<AudioContext> {
    if (ctx) return ctx;
    if (state.formatError) throw new Error(`fix the signal format first: ${state.formatError}`);
    const cfg = state.config();
    const c = new AudioContext({ sampleRate: cfg.sample_rate, latencyHint: "playback" });
    await c.audioWorklet.addModule(workletUrl);
    ctx = c;
    ctxCfg = cfg;
    if (outSel.value && "setSinkId" in c) await (c as any).setSinkId(outSel.value).catch(() => {});
    return c;
  }

  async function maybeCloseCtx() {
    if (!tx && !rx && ctx) {
      const c = ctx;
      ctx = null;
      ctxCfg = null;
      await c.close();
    }
  }

  // ------------------------------------------------------------------ TX
  const camSel = h("select", { "aria-label": "Camera" });
  const outSel = h("select", { "aria-label": "Audio output" });
  const txCanvas = h("canvas", { class: "screen small", width: 320, height: 240, "aria-label": "Transmitted picture" });
  const txRenderer = new FrameRenderer(txCanvas);
  const txStatus = h("p", { class: "status" }, "Stopped.");
  const txBtn = button("Start transmitting", () => (tx ? stopTx() : startTx()), "primary");
  const level = slider("Output level", {
    min: 0,
    max: 1,
    step: 0.01,
    value: txLevel,
    format: (v) => (v > 0 ? `${(20 * Math.log10(v * 0.7)).toFixed(1)} dBFS peak` : "muted"),
    onInput: (v) => {
      txLevel = v;
      if (tx) tx.gain.gain.value = v;
    },
  });

  async function refreshDevices() {
    const [cams, outs, ins] = await Promise.all([listDevices("videoinput"), listDevices("audiooutput"), listDevices("audioinput")]);
    const fill = (sel: HTMLSelectElement, list: MediaDeviceInfo[], fallback: string) => {
      const keep = sel.value;
      sel.replaceChildren(
        ...(list.length ? list : [{ deviceId: "", label: "" } as MediaDeviceInfo]).map((d, i) =>
          h("option", { value: d.deviceId }, d.label || `${fallback} ${i + 1}`),
        ),
      );
      if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
    };
    fill(camSel, cams, "Camera");
    fill(outSel, outs, "Output");
    fill(inSel, ins, "Input");
  }

  async function startTx() {
    txBtn.disabled = true;
    try {
      const c = await ensureCtx();
      const cfg = ctxCfg!;
      const info = await state.core.configInfo(cfg);
      const frameSamples = Math.round(info.config.t_frame * cfg.sample_rate);
      const cam = await openWebcam(camSel.value || undefined);
      refreshDevices();
      const grab = new FrameGrabber(cfg.width, cfg.height, cfg.color === "yuv");
      const key = await state.core.encoderNew(cfg);
      const node = new AudioWorkletNode(c, "vm-player", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: { lowWater: Math.round(1.5 * frameSamples) },
      });
      const gain = c.createGain();
      gain.gain.value = txLevel;
      node.connect(gain).connect(c.destination);
      const t: Tx = { node, gain, key, stream: cam.stream, frames: 0 };
      tx = t;
      let busy = false;
      node.port.onmessage = async (e) => {
        if (!e.data.need || busy || tx !== t) return;
        busy = true;
        try {
          const frame = grab.grab(cam.video);
          txRenderer.draw(frame, cfg.width, cfg.height);
          const channels = await state.core.encodeFrame(key, frame);
          if (tx !== t) return;
          node.port.postMessage({ channels }, channels.map((c) => c.buffer));
          t.frames++;
          txStatus.textContent = `Sending frame ${t.frames} · ${info.config.realtime_fps.toFixed(2)} fps · ${e.data.underruns} underruns`;
        } finally {
          busy = false;
        }
      };
      const leader = await state.core.encoderLeader(key);
      node.port.postMessage({ channels: leader }, leader.map((c) => c.buffer));
      await c.resume();
      txBtn.textContent = "Stop transmitting";
      txStatus.textContent = "Transmitting…";
      if (rx && loopback) await connectRxSource();
    } catch (err) {
      toast(`Transmit failed: ${errorText(err)}`, "error");
      await stopTx();
    } finally {
      txBtn.disabled = false;
    }
  }

  async function stopTx() {
    const t = tx;
    tx = null;
    if (t) {
      t.node.port.onmessage = null;
      t.node.disconnect();
      if (rx && rx.source === t.node) {
        rx.source = null;
        rxStatus.textContent = "Loopback: transmitter stopped.";
      }
      t.gain.disconnect();
      stopStream(t.stream);
      state.core.encoderFree(t.key);
    }
    txBtn.textContent = "Start transmitting";
    txStatus.textContent = "Stopped.";
    await maybeCloseCtx();
  }

  // ------------------------------------------------------------------ RX
  const inSel = h("select", { "aria-label": "Audio input" });
  const inField = field("Input", inSel, "Echo cancellation, noise suppression and auto gain are turned off.");
  const loopBox = checkbox("Internal loopback (TX → RX, no hardware)", loopback, async (v) => {
    loopback = v;
    inField.hidden = v;
    if (rx) await connectRxSource().catch((err) => toast(errorText(err), "error"));
  });
  inField.hidden = loopback;
  const chanBox = h(
    "div",
    { class: "segmented", role: "radiogroup", "aria-label": "Input channel" },
    ...["Left / mono", "Right"].map((label, i) =>
      h(
        "button",
        {
          type: "button",
          role: "radio",
          "aria-checked": String(i === channel),
          onclick: (e: MouseEvent) => {
            channel = i;
            for (const b of chanBox.querySelectorAll("button")) b.setAttribute("aria-checked", String(b === e.currentTarget));
            rx?.node.port.postMessage({ channel });
          },
        },
        label,
      ),
    ),
  );
  const chanField = h("div", { class: "field" }, h("span", { class: "field-label" }, "Channel"), chanBox);
  // stereo formats always read left + right
  const renderChan = () => (chanField.hidden = state.stereo !== "off");
  renderChan();
  const rxCanvas = h("canvas", { class: "screen", width: 512, height: 384, "aria-label": "Received picture" });
  const rxRenderer = new FrameRenderer(rxCanvas);
  rxRenderer.setOptions({ persistence: 0 });
  const rxStatus = h("p", { class: "status" }, "Stopped.");
  const rxStats = h("dl", { class: "stats compact" });
  const meterFill = h("div", { class: "meter-fill" });
  const meterLabel = h("span", { class: "meter-label" }, "– dBFS");
  const meter = h(
    "div",
    { class: "meter", role: "meter", "aria-label": "Input peak level", "aria-valuemin": -60, "aria-valuemax": 0 },
    h("div", { class: "meter-target", title: "Aim for −12 to −6 dBFS peaks" }),
    meterFill,
    meterLabel,
  );
  const rxBtn = button("Start receiving", () => (rx ? stopRx() : startRx()), "primary");
  const smooth = slider("Smoothing", {
    min: 0.5,
    max: 5,
    step: 0.1,
    value: 1,
    format: (v) => `${v.toFixed(1)} px`,
    onChange: (v) => {
      rxOpts.smooth = v;
      rx?.core.rxOptions(rxOpts);
    },
  });
  const holdBox = checkbox("Hold missing lines", true, (v) => {
    rxOpts.hold = v;
    rx?.core.rxOptions(rxOpts);
  });

  let peakHold = 0;
  function showPeak(p: number) {
    peakHold = Math.max(p, peakHold * 0.9);
    const db = peakHold > 0 ? 20 * Math.log10(peakHold) : -Infinity;
    const pos = Math.max(0, Math.min(1, (db + 60) / 60));
    meterFill.style.width = `${pos * 100}%`;
    meterFill.className = `meter-fill ${db > -1 ? "clip" : db >= -12 && db <= -6 ? "good" : ""}`;
    meterLabel.textContent = Number.isFinite(db) ? `${db.toFixed(1)} dBFS` : "– dBFS";
    meter.setAttribute("aria-valuenow", String(Math.round(Number.isFinite(db) ? db : -60)));
  }

  async function connectRxSource() {
    if (!rx || !ctx) return;
    try {
      rx.source?.disconnect(rx.tap);
    } catch {
      /* already disconnected */
    }
    stopStream(rx.stream);
    rx.source = null;
    rx.stream = null;
    if (loopback) {
      if (!tx) {
        rxStatus.textContent = "Loopback: waiting for the transmitter. Press Start transmitting.";
        return;
      }
      tx.node.connect(rx.tap);
      rx.source = tx.node;
    } else {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("audio input needs a secure (https) page");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: inSel.value ? { exact: inSel.value } : undefined,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: { ideal: 2 },
        },
      });
      refreshDevices();
      const src = ctx.createMediaStreamSource(stream);
      src.connect(rx.tap);
      rx.source = src;
      rx.stream = stream;
      const inChannels = stream.getAudioTracks()[0]?.getSettings().channelCount;
      if (rx.stereo && inChannels !== undefined && inChannels < 2) {
        rxStatus.textContent = "This input is mono, but the format is stereo: pick a 2-channel input (or a mono format).";
        return;
      }
    }
    rxStatus.textContent = "Listening for sync…";
  }

  async function startRx() {
    rxBtn.disabled = true;
    try {
      const c = await ensureCtx();
      const cfg = { ...ctxCfg!, sample_rate: c.sampleRate };
      const stereo = audioChannels(cfg) === 2;
      const node = new AudioWorkletNode(c, "vm-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        // stereo: always two input channels (a mono source is up-mixed to both)
        ...(stereo ? { channelCount: 2, channelCountMode: "explicit" as const, channelInterpretation: "speakers" as const } : {}),
        processorOptions: { channel, chunk: 2048, stereo },
      });
      // keep the node pulled by the graph without making it audible
      const sink = c.createGain();
      sink.gain.value = 0;
      node.connect(sink).connect(c.destination);
      const tap = c.createGain();
      tap.connect(node);
      node.port.onmessage = (e) => e.data.peak !== undefined && showPeak(e.data.peak);
      const core = new CoreClient();
      const chan = new MessageChannel();
      node.port.postMessage({ sink: chan.port1 }, [chan.port1]);
      await core.rxStart(cfg, rxOpts, chan.port2);
      const off = core.on("rx", (d: { frame: Float32Array; stats: DecodeStats & { complete: number } }) => {
        rxRenderer.draw(d.frame, cfg.width, cfg.height);
        if (rx && !rx.gotFrame) {
          rx.gotFrame = true;
          renderRec();
        }
        rxStatus.textContent = "Receiving.";
        clear(rxStats);
        const s = d.stats;
        for (const [k, v] of [
          ["Pitch", `${s.pitch.toFixed(3)}×`],
          ["Line period", `${s.line_period_ratio.toFixed(3)}×`],
          ["Line syncs", String(s.hsyncs)],
          ["Flywheel lines", String(s.flywheel_lines)],
        ])
          rxStats.append(h("dt", null, k), h("dd", null, v));
      });
      rx = { node, tap, sink, source: null, stream: null, core, off, stereo, gotFrame: false };
      await connectRxSource();
      await c.resume();
      rxBtn.textContent = "Stop receiving";
    } catch (err) {
      toast(`Receive failed: ${errorText(err)}`, "error");
      await stopRx();
    } finally {
      rxBtn.disabled = false;
    }
  }

  async function stopRx() {
    await stopRecording();
    const r = rx;
    rx = null;
    renderRec();
    if (r) {
      r.off();
      try {
        r.source?.disconnect(r.tap);
      } catch {
        /* already disconnected */
      }
      r.tap.disconnect();
      stopStream(r.stream);
      r.node.port.onmessage = null;
      r.node.disconnect();
      r.sink.disconnect();
      await r.core.rxStop().catch(() => {});
      r.core.terminate();
    }
    rxBtn.textContent = "Start receiving";
    rxStatus.textContent = "Stopped.";
    showPeak(0);
    await maybeCloseCtx();
  }

  // ------------------------------------------------------------------ recording
  const mime = recorderMime();
  let recording: LiveRecording | null = null;
  let recTimer: ReturnType<typeof setInterval> | undefined;
  let recAudio = true;
  const recLabel = `Record${mime ? ` (.${mime.ext})` : ""}`;
  const recBtn = button(recLabel, () => (recording ? stopRecording() : startRecording()));
  const recStatus = h("p", { class: "status" });
  const recAudioBox = checkbox("Include the received audio", recAudio, (v) => (recAudio = v));
  if (!mime) recStatus.textContent = "This browser cannot record video (no MediaRecorder).";

  function renderRec() {
    recBtn.disabled = !mime || (!recording && !rx?.gotFrame);
    recBtn.classList.toggle("recording", !!recording);
    recAudioBox.querySelector("input")!.disabled = !!recording;
    if (recording) recBtn.textContent = `■ Stop recording · ${fmtTime(recording.seconds)}`;
    else recBtn.textContent = recLabel;
  }

  function startRecording() {
    if (!rx || !ctx || recording) return;
    try {
      recording = new LiveRecording(rxCanvas, () => rxRenderer.redraw(), recAudio ? { ctx, node: rx.tap } : null);
      recStatus.textContent = "Recording the received picture…";
      recTimer = setInterval(renderRec, 200);
    } catch (err) {
      toast(`Recording failed: ${errorText(err)}`, "error");
    }
    renderRec();
  }

  async function stopRecording() {
    const r = recording;
    if (!r) return;
    recording = null;
    clearInterval(recTimer);
    renderRec();
    try {
      const secs = r.seconds;
      const blob = await r.stop();
      const stamp = new Date().toISOString().slice(0, 19).replace("T", "_").replaceAll(":", "-");
      download(blob, `video-melt_live_${stamp}.${r.ext}`);
      recStatus.textContent = `Saved ${fmtTime(secs)} (${(blob.size / 1e6).toFixed(1)} MB).`;
    } catch (err) {
      recStatus.textContent = `Error: ${errorText(err)}`;
    }
  }
  renderRec();

  // format changes need a new AudioContext / encoder: stop everything
  state.addEventListener("format", () => {
    renderChan();
    if (tx || rx) {
      stopTx();
      stopRx();
      toast("Live mode stopped because the signal format changed.");
    }
  });
  outSel.addEventListener("change", () => {
    if (ctx && "setSinkId" in ctx) (ctx as any).setSinkId(outSel.value).catch((err: unknown) => toast(errorText(err), "error"));
  });
  const outField = field("Output device", outSel, "Line out of your audio interface.");
  outField.hidden = !("setSinkId" in AudioContext.prototype);
  refreshDevices();
  navigator.mediaDevices?.addEventListener?.("devicechange", refreshDevices);

  return h(
    "div",
    { class: "tab-body" },
    h(
      "div",
      { class: "col" },
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Transmit"),
        h("p", { class: "muted small" }, "Webcam → FM audio on your output, frame by frame, in real time."),
        field("Camera", camSel),
        outField,
        level,
        h("div", { class: "screen-wrap" }, txCanvas),
        h("div", { class: "actions" }, txBtn),
        txStatus,
      ),
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Patching tips"),
        h(
          "ul",
          { class: "muted small tips" },
          h("li", null, "Use a line-level audio interface. Laptop and USB mics pump the level and eat the sync tones."),
          h("li", null, "Loop the output through pedals, a mixer or a tape deck in monitor mode, back into the input."),
          h("li", null, "Peaks around −12 to −6 dBFS work best. Hard clipping reads as false sync and bright speckles."),
          h("li", null, "Expect about one frame of latency: the receiver re-decodes a rolling ~2.5-frame window."),
          h("li", null, "Stereo formats need a stereo path all the way: keep left and right unswapped, and don't pan, mix or widen them."),
        ),
      ),
    ),
    h(
      "div",
      { class: "col wide" },
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Receive"),
        loopBox,
        inField,
        h("div", { class: "row" }, chanField, holdBox),
        smooth,
        meter,
        h("div", { class: "screen-wrap" }, rxCanvas),
        h("div", { class: "actions" }, rxBtn, recBtn),
        rxStatus,
        recAudioBox,
        recStatus,
        rxStats,
      ),
    ),
  );
}
