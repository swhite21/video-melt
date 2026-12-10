// 3 · Decode: audio -> frames, played back in WebGL in sync with the audio, plus export.
import { pickChannel, type ChannelChoice } from "../audio/wav";
import { pngZip, recordVideo, recorderMime } from "../export";
import { DEFAULT_DISPLAY, FrameRenderer, type DisplayOptions, type Tint } from "../gl/renderer";
import type { AppState } from "../state";
import { audioChannels, type Clip, type DecodeOptions, type Decoded } from "../types";
import { clipPicker, slug } from "./clips";
import { button, checkbox, clear, download, errorText, field, fmtTime, h, select, slider, toast } from "./dom";

export function decodeTab(state: AppState): HTMLElement {
  let clip: Clip | undefined;
  let decoded: Decoded | null = null;
  let channel: ChannelChoice = "mix";
  const opts: DecodeOptions = { hold: true, speed_comp: true, smooth: 1.0 };
  const display: DisplayOptions = { ...DEFAULT_DISPLAY };

  // ---- input
  const clipInfo = h("div", { class: "clip-info" });
  const chanSel = select<ChannelChoice>(
    [
      { value: "mix", label: "Mix" },
      { value: "left", label: "Left" },
      { value: "right", label: "Right" },
    ],
    "mix",
    (v) => {
      channel = v;
      autoDecode();
    },
  );
  const chanField = field("Channel", chanSel);
  const picker = clipPicker(state, "decode", (c) => {
    stop();
    clip = c;
    decoded = null;
    shownFrame = -1;
    renderInfo();
    renderStats();
    renderer.clear();
    showAt(0);
    status.textContent = c ? "Decoding…" : "Choose or load some audio.";
    if (c?.format) {
      const choice = state.choiceFor(c.format);
      const same = JSON.stringify(choice) === JSON.stringify(state.format);
      if (!same) {
        state.setFormat(choice);
        toast(`Signal format set from the file: ${state.cliFlags()}`, "ok");
      }
    }
    if (c) run();
  });

  function renderInfo() {
    clear(clipInfo);
    // a stereo format always reads both channels; the picker is for mono formats
    chanField.hidden = !clip || clip.channels.length < 2 || state.stereo !== "off";
    if (!clip) return;
    const fmt = clip.format ? "format stored in file ✓" : "no stored format: using the panel's";
    clipInfo.append(
      h("span", null, `${clip.sampleRate} Hz (from file)`),
      h("span", null, clip.channels.length === 1 ? "mono" : `${clip.channels.length} channels`),
      h("span", null, fmtTime(clip.channels[0].length / clip.sampleRate)),
      h("span", { class: clip.format ? "ok" : "muted" }, fmt),
    );
  }

  // ---- decoder options
  const smooth = slider("Smoothing", {
    min: 0.5,
    max: 5,
    step: 0.1,
    value: opts.smooth,
    format: (v) => `${v.toFixed(1)} px`,
    onChange: (v) => {
      opts.smooth = v;
      autoDecode();
    },
  });
  const holdBox = checkbox("Hold missing lines (datamosh smear)", opts.hold, (v) => {
    opts.hold = v;
    autoDecode();
  });
  const compBox = checkbox("Speed / pitch compensation", opts.speed_comp, (v) => {
    opts.speed_comp = v;
    autoDecode();
  });
  const decodeBtn = button("Decode", () => run(), "primary big");
  const status = h("p", { class: "status" }, "Choose or load some audio.");

  let decodeSeq = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  function autoDecode() {
    if (!decoded) return;
    clearTimeout(timer);
    timer = setTimeout(run, 200);
  }
  state.addEventListener("format", () => {
    renderInfo();
    if (state.tab === "decode") autoDecode();
  });

  async function run() {
    if (!clip) return toast("Choose some audio to decode first.", "error");
    const seq = ++decodeSeq;
    const c = clip;
    const cfg = state.config(c.sampleRate);
    status.textContent = "Decoding…";
    decodeBtn.disabled = true;
    try {
      let audio: Float32Array[];
      if (audioChannels(cfg) === 2) {
        if (c.channels.length < 2) {
          throw new Error("This is a stereo format, but the audio has one channel. Pick a mono format, or load a stereo recording.");
        }
        audio = c.channels.slice(0, 2);
      } else {
        audio = [pickChannel(c.channels, channel)];
      }
      const r = await state.core.decode(audio, cfg, opts);
      if (seq !== decodeSeq) return;
      decoded = { frames: r.frames, starts: r.starts, width: cfg.width, height: cfg.height, channels: r.channels, sampleRate: c.sampleRate, stats: r.stats };
      shownFrame = -1;
      status.textContent = r.stats.frames
        ? `Decoded ${r.stats.frames} frames in ${(r.ms / 1000).toFixed(2)} s.`
        : "No frames found. Wrong preset? Signal too quiet or too distorted?";
      renderStats(r.ms);
      showAt(position());
      if (!r.stats.frames) renderer.clear();
    } catch (err) {
      if (seq !== decodeSeq) return;
      status.textContent = `Error: ${errorText(err)}`;
      toast(errorText(err), "error");
    } finally {
      if (seq === decodeSeq) decodeBtn.disabled = false;
    }
  }

  // ---- player
  const canvas = h("canvas", { class: "screen", width: 512, height: 384, "aria-label": "Decoded video" });
  const renderer = new FrameRenderer(canvas);
  let ctx: AudioContext | null = null;
  let buffer: AudioBuffer | null = null;
  let bufferClip: Clip | undefined;
  let src: AudioBufferSourceNode | null = null;
  let playing = false;
  let offset = 0;
  let startedAt = 0;
  let shownFrame = -1;
  const playBtn = button("▶ Play", () => (playing ? pause() : play()), "primary");
  const seekBar = h("input", { type: "range", min: 0, max: 1, step: 0.01, value: 0, class: "seek", "aria-label": "Position" });
  const timeLabel = h("span", { class: "time" }, "0:00.0");
  const frameLabel = h("span", { class: "muted small" });

  const duration = () => (clip ? clip.channels[0].length / clip.sampleRate : 0);
  const position = () => (playing && ctx ? ctx.currentTime - startedAt : offset);

  function frameIndexAt(t: number): number {
    if (!decoded || decoded.starts.length === 0) return -1;
    const s = t * decoded.sampleRate;
    const st = decoded.starts;
    // searchsorted(starts, t, 'right') - 1, clamped (io.write_video)
    let lo = 0;
    let hi = st.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (st[mid] <= s) lo = mid + 1;
      else hi = mid;
    }
    return Math.max(0, Math.min(st.length - 1, lo - 1));
  }

  function showAt(t: number) {
    timeLabel.textContent = `${fmtTime(t)} / ${fmtTime(duration())}`;
    seekBar.max = String(duration());
    seekBar.value = String(t);
    const k = frameIndexAt(t);
    if (k < 0 || !decoded) {
      frameLabel.textContent = "";
      return;
    }
    frameLabel.textContent = `frame ${k + 1} / ${decoded.starts.length}`;
    if (k === shownFrame) return;
    shownFrame = k;
    const n = decoded.width * decoded.height * decoded.channels;
    renderer.draw(decoded.frames.subarray(k * n, (k + 1) * n), decoded.width, decoded.height, true);
  }

  async function play() {
    if (!clip) return;
    ctx ??= new AudioContext();
    await ctx.resume();
    if (bufferClip !== clip) {
      buffer = ctx.createBuffer(clip.channels.length, clip.channels[0].length, clip.sampleRate);
      clip.channels.forEach((ch, i) => buffer!.copyToChannel(ch as Float32Array<ArrayBuffer>, i));
      bufferClip = clip;
    }
    if (offset >= duration() - 0.01) offset = 0;
    src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    src.start(0, offset);
    startedAt = ctx.currentTime - offset;
    playing = true;
    const me = src;
    src.onended = () => {
      if (src === me && playing) {
        playing = false;
        offset = duration();
        playBtn.textContent = "▶ Play";
        showAt(offset);
      }
    };
    playBtn.textContent = "❚❚ Pause";
    const tick = () => {
      if (!playing) return;
      showAt(position());
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function pause() {
    if (!playing) return;
    offset = position();
    playing = false;
    src?.stop();
    src = null;
    playBtn.textContent = "▶ Play";
  }

  function stop() {
    pause();
    offset = 0;
  }

  seekBar.addEventListener("input", () => {
    const t = Number(seekBar.value);
    const was = playing;
    pause();
    offset = t;
    showAt(t);
    if (was) play();
  });

  // ---- display controls
  const setDisplay = (o: Partial<DisplayOptions>) => {
    Object.assign(display, o);
    renderer.setOptions(display);
  };
  const scale = slider("Scale", { min: 1, max: 16, step: 1, value: display.scale, format: (v) => `${v}×`, onChange: (v) => setDisplay({ scale: v }) });
  const persist = slider("Phosphor persistence", {
    min: 0,
    max: 0.95,
    step: 0.05,
    value: 0,
    format: (v) => (v ? v.toFixed(2) : "off"),
    onInput: (v) => setDisplay({ persistence: v }),
  });
  const scan = slider("Scanlines", { min: 0, max: 1, step: 0.05, value: 0, format: (v) => (v ? v.toFixed(2) : "off"), onInput: (v) => setDisplay({ scanlines: v }) });
  const tint = select<Tint>(
    [
      { value: "mono", label: "None" },
      { value: "green", label: "Green phosphor" },
      { value: "amber", label: "Amber" },
      { value: "blue", label: "Blue" },
    ],
    "mono",
    (v) => setDisplay({ tint: v }),
  );

  // ---- stats
  const statsEl = h("dl", { class: "stats" });
  function renderStats(ms?: number) {
    clear(statsEl);
    if (!decoded) return;
    const s = decoded.stats;
    const rows: [string, string][] = [
      ["Frames", String(s.frames)],
      ["Frame syncs", String(s.vsyncs)],
      ["Line syncs", String(s.hsyncs)],
      ["Lines from syncs", String(s.sync_lines)],
      ["Lines filled by flywheel", String(s.flywheel_lines)],
      ["Frames recovered by flywheel", String(s.flywheel_frames)],
      ["Pitch", `${s.pitch.toFixed(4)}×`],
      ["Line period", `${s.line_period_ratio.toFixed(4)}× nominal`],
    ];
    if (ms !== undefined) rows.push(["Decode time", `${(ms / 1000).toFixed(2)} s`]);
    for (const [k, v] of rows) statsEl.append(h("dt", null, k), h("dd", null, v));
  }

  // ---- export
  const exportStatus = h("p", { class: "status" });
  let abort: AbortController | null = null;
  const mime = recorderMime();
  const recBtn = button(`Record video${mime ? ` (.${mime.ext})` : ""}`, async () => {
    if (!decoded || !clip || !decoded.starts.length) return toast("Decode something first.", "error");
    if (abort) {
      abort.abort();
      return;
    }
    pause();
    abort = new AbortController();
    recBtn.textContent = "Cancel recording";
    const c = clip;
    try {
      const { blob, ext } = await recordVideo(
        canvas,
        c,
        (t) => {
          showAt(t);
          renderer.redraw(); // steady frame rate in the recording
        },
        (t, total) => (exportStatus.textContent = `Recording in real time… ${fmtTime(t)} / ${fmtTime(total)}`),
        abort.signal,
      );
      download(blob, `${slug(c.name)}_decoded.${ext}`);
      exportStatus.textContent = `Saved ${(blob.size / 1e6).toFixed(1)} MB.`;
    } catch (err) {
      exportStatus.textContent = (err as Error).name === "AbortError" ? "Recording cancelled." : `Error: ${errorText(err)}`;
    } finally {
      abort = null;
      recBtn.textContent = `Record video${mime ? ` (.${mime.ext})` : ""}`;
    }
  });
  recBtn.disabled = !mime;
  const pngBtn = button("PNG frames (.zip)", async () => {
    if (!decoded || !clip || !decoded.starts.length) return toast("Decode something first.", "error");
    pngBtn.disabled = true;
    try {
      const blob = await pngZip(decoded, display.scale, display.smooth, (i, n) => (exportStatus.textContent = `PNG ${i} / ${n}`));
      download(blob, `${slug(clip.name)}_frames.zip`);
      exportStatus.textContent = `Saved ${decoded.starts.length} frames.`;
    } catch (err) {
      exportStatus.textContent = `Error: ${errorText(err)}`;
    } finally {
      pngBtn.disabled = false;
    }
  });

  renderInfo();
  return h(
    "div",
    { class: "tab-body" },
    h(
      "div",
      { class: "col" },
      h("section", { class: "panel" }, h("h2", null, "Input"), picker.el, clipInfo, chanField),
      h("section", { class: "panel" }, h("h2", null, "Decoder"), holdBox, compBox, smooth, h("div", { class: "actions" }, decodeBtn), status),
      h("section", { class: "panel" }, h("h2", null, "Sync stats"), statsEl),
    ),
    h(
      "div",
      { class: "col wide" },
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Playback"),
        h("div", { class: "screen-wrap" }, canvas),
        h("div", { class: "transport" }, playBtn, seekBar, timeLabel),
        frameLabel,
      ),
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Display & export"),
        h(
          "div",
          { class: "row" },
          scale,
          checkbox("Smooth upscale", false, (v) => setDisplay({ smooth: v })),
        ),
        h("div", { class: "row" }, persist, scan, field("Tint", tint)),
        h("p", { class: "muted small" }, "Display effects are applied to playback and video recording, not to PNG frames."),
        h("div", { class: "actions" }, recBtn, pngBtn),
        exportStatus,
      ),
    ),
  );
}
