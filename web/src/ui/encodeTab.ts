// 1 · Encode: video file / webcam / synthetic clip -> FM raster audio (WAV).
import { concatFloat32, type WavSubtype } from "../audio/wav";
import { FrameRenderer } from "../gl/renderer";
import { FrameGrabber, listDevices, openWebcam, stopStream } from "../media/capture";
import { detectFps, frameTimes, openVideoFile, seek } from "../media/fileFrames";
import type { AppState } from "../state";
import { clipCard } from "./clips";
import { button, checkbox, clear, dropZone, errorText, field, fmtTime, h, numberInput, readNumber, select, toast } from "./dom";

type Source = "file" | "webcam" | "synthetic";

export function encodeTab(state: AppState): HTMLElement {
  let source: Source = "synthetic";
  let file: File | null = null;
  let video: HTMLVideoElement | null = null;
  let running = false;
  let stopRequested = false;

  // ---- source
  const fileInfo = h("p", { class: "muted small" });
  const zone = dropZone("Video file", "video/*", async (f) => {
    try {
      video?.remove();
      video = await openVideoFile(f);
      file = f;
      fileInfo.textContent = `${f.name} · ${fmtTime(video.duration)} · ${video.videoWidth}×${video.videoHeight}`;
      fpsInput.placeholder = "detecting…";
      const fps = await detectFps(video);
      fpsInput.placeholder = fps ? `${fps} (detected)` : "30 (guess)";
      detectedFps = fps ?? 30;
    } catch (err) {
      file = null;
      video = null;
      fileInfo.textContent = "";
      toast(errorText(err), "error");
    }
  });
  let detectedFps = 30;
  const camSel = h("select", { "aria-label": "Camera" });
  const refreshCams = async () => {
    const cams = await listDevices("videoinput");
    camSel.replaceChildren(
      ...(cams.length ? cams : [{ deviceId: "", label: "" } as MediaDeviceInfo]).map((d, i) =>
        h("option", { value: d.deviceId }, d.label || `Camera ${i + 1}`),
      ),
    );
  };
  const fileBox = h("div", { class: "source-body" }, zone, fileInfo);
  const camBox = h("div", { class: "source-body" }, field("Camera", camSel, "The browser will ask for permission."));
  const synthBox = h(
    "div",
    { class: "source-body" },
    h("p", { class: "muted" }, "A built-in test clip: drifting gradient, bouncing disc and a scrolling bar. No footage needed."),
  );
  const sourceRadios = h("div", { class: "segmented", role: "radiogroup", "aria-label": "Source" });
  const sources: [Source, string][] = [
    ["file", "Video file"],
    ["webcam", "Webcam"],
    ["synthetic", "Test clip"],
  ];
  const sourceBodies: Record<Source, HTMLElement> = { file: fileBox, webcam: camBox, synthetic: synthBox };
  const setSource = (s: Source) => {
    source = s;
    for (const b of sourceRadios.querySelectorAll("button")) b.setAttribute("aria-checked", String(b.dataset.v === s));
    for (const [k, el] of Object.entries(sourceBodies)) el.hidden = k !== s;
    durationInput.placeholder = s === "webcam" ? "until stopped" : s === "synthetic" ? "10" : "whole file";
    modeRow.hidden = s !== "file";
    if (s === "webcam") refreshCams();
  };
  for (const [v, label] of sources) {
    sourceRadios.append(h("button", { type: "button", role: "radio", "data-v": v, onclick: () => setSource(v) }, label));
  }

  // ---- options
  const modeSel = select(
    [
      { value: "realtime", label: "Real time (motion sub-sampled)" },
      { value: "every", label: "Every Nth frame (slow motion)" },
    ],
    "realtime",
    (v) => (everyRow.hidden = v !== "every"),
  );
  const everyInput = numberInput(1, { min: 1, step: 1 });
  const fpsInput = numberInput(null, { min: 1, step: "any" });
  const everyRow = h("div", { class: "row", hidden: true }, field("Every N", everyInput), field("Source fps", fpsInput));
  const modeRow = h("div", null, field("Mode", modeSel), everyRow);
  const startInput = numberInput(0, { min: 0, step: "any" });
  const durationInput = numberInput(null, { min: 0.5, step: "any" });
  const maxFramesInput = numberInput(null, { min: 1, step: 1 });
  const subtypeSel = select<WavSubtype>(
    [
      { value: "PCM_16", label: "16-bit PCM" },
      { value: "PCM_24", label: "24-bit PCM" },
      { value: "FLOAT", label: "32-bit float" },
    ],
    "PCM_16",
  );
  let showPreview = true;

  // ---- run
  const canvas = h("canvas", { class: "screen", width: 512, height: 384, "aria-label": "Encoder preview" });
  const renderer = new FrameRenderer(canvas);
  const progress = h("progress", { max: 1, value: 0 });
  const status = h("p", { class: "status" }, "Ready.");
  const result = h("div", { class: "result-slot" });
  const encodeBtn = button("Encode", () => run(), "primary big");
  const stopBtn = button("Stop", () => (stopRequested = true));
  stopBtn.disabled = true;

  async function run() {
    if (running) return;
    if (state.formatError) return toast(`Fix the signal format first: ${state.formatError}`, "error");
    if (source === "file" && (!video || !file)) return toast("Choose a video file first.", "error");
    const cfg = state.config();
    const info = state.info!.config;
    const tFrame = info.t_frame;
    const start = readNumber(startInput) ?? 0;
    const duration = readNumber(durationInput);
    const maxFrames = readNumber(maxFramesInput);
    running = true;
    stopRequested = false;
    encodeBtn.disabled = true;
    stopBtn.disabled = false;
    clear(result);
    // one list of chunks per audio channel
    const chunks: Float32Array[][] = [];
    const add = (c: Float32Array[]) => c.forEach((x, i) => (chunks[i] ??= []).push(x));
    let key = 0;
    let stream: MediaStream | null = null;
    let n = 0;
    try {
      key = await state.core.encoderNew(cfg);
      add(await state.core.encoderLeader(key));
      const grab = new FrameGrabber(cfg.width, cfg.height, cfg.color === "yuv");
      const push = async (frame: Float32Array, label: string) => {
        if (showPreview) renderer.draw(frame, cfg.width, cfg.height);
        add(await state.core.encodeFrame(key, frame));
        n++;
        status.textContent = `${label} · ${n} frames · ${fmtTime(n * tFrame)} of audio`;
      };

      if (source === "synthetic") {
        const total = maxFrames ?? Math.floor((duration ?? 10) / tFrame);
        progress.max = total;
        for (let i = 0; i < total && !stopRequested; i++) {
          await push(await state.core.synthetic(i * tFrame, cfg.width, cfg.height, cfg.color === "yuv"), "Test clip");
          progress.value = i + 1;
        }
      } else if (source === "file") {
        const v = video!;
        const times = frameTimes(v.duration, {
          mode: modeSel.value as "realtime" | "every",
          every: readNumber(everyInput) ?? 1,
          start,
          duration,
          maxFrames,
          tFrame,
          fps: readNumber(fpsInput) ?? detectedFps,
        });
        if (!times.length) throw new Error("no frames to encode: check start / duration");
        progress.max = times.length;
        for (let i = 0; i < times.length && !stopRequested; i++) {
          await seek(v, times[i]);
          await push(grab.grab(v), `Source ${fmtTime(times[i])}`);
          progress.value = i + 1;
        }
      } else {
        const cam = await openWebcam(camSel.value || undefined);
        stream = cam.stream;
        refreshCams();
        const limit = maxFrames ?? (duration != null ? Math.floor(duration / tFrame) : Infinity);
        progress.max = Number.isFinite(limit) ? limit : 1;
        if (!Number.isFinite(limit)) progress.removeAttribute("value");
        // grab on the audio clock, like io._read_webcam
        const t0 = performance.now();
        for (let i = 0; i < limit && !stopRequested; i++) {
          const wait = t0 + i * tFrame * 1000 - performance.now();
          if (wait > 0) await new Promise((r) => setTimeout(r, wait));
          await push(grab.grab(cam.video), "Webcam");
          if (Number.isFinite(limit)) progress.value = i + 1;
        }
      }
      if (n === 0) throw new Error("no frames were encoded");
      add(await state.core.encoderLeader(key));
      const channels = chunks.map(concatFloat32);
      const samples = channels[0];
      const name =
        source === "file" ? `${file!.name.replace(/\.[^.]+$/, "")}_${state.format.preset}` : `${source}_${state.format.preset}`;
      const clip = state.addClip({ name, channels, sampleRate: cfg.sample_rate, format: cfg, origin: "encoded" });
      status.textContent = `Done: ${n} frames, ${fmtTime(samples.length / cfg.sample_rate)} of audio.`;
      result.append(clipCard(state, clip, subtypeSel.value as WavSubtype));
    } catch (err) {
      status.textContent = `Error: ${errorText(err)}`;
      toast(errorText(err), "error");
    } finally {
      if (key) state.core.encoderFree(key);
      stopStream(stream);
      running = false;
      encodeBtn.disabled = false;
      stopBtn.disabled = true;
      progress.setAttribute("value", String(progress.max));
    }
  }

  setSource("synthetic");
  return h(
    "div",
    { class: "tab-body" },
    h(
      "div",
      { class: "col" },
      h("section", { class: "panel" }, h("h2", null, "Source"), sourceRadios, fileBox, camBox, synthBox),
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Options"),
        modeRow,
        h("div", { class: "row" }, field("Start", startInput, "seconds into the source"), field("Duration", durationInput, "seconds of audio")),
        h("div", { class: "row" }, field("Max frames", maxFramesInput), field("WAV format", subtypeSel)),
        checkbox("Show preview while encoding", true, (v) => (showPreview = v)),
      ),
    ),
    h(
      "div",
      { class: "col wide" },
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Encode"),
        h("div", { class: "screen-wrap" }, canvas),
        progress,
        status,
        h("div", { class: "actions" }, encodeBtn, stopBtn),
      ),
      result,
    ),
  );
}
