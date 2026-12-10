// Shared clip picker: choose audio held in memory or load a file.
import { encodeWav, loadAudioFile, type WavSubtype } from "../audio/wav";
import { clipDuration, type AppState, type Tab } from "../state";
import type { Clip } from "../types";
import { button, download, dropZone, errorText, fmtTime, h, toast } from "./dom";

export interface ClipPicker {
  el: HTMLElement;
  current(): Clip | undefined;
  set(id: number): void;
}

export function clipLabel(c: Clip): string {
  const ch = c.channels.length === 1 ? "mono" : `${c.channels.length} ch`;
  return `${c.name} · ${fmtTime(clipDuration(c))} · ${(c.sampleRate / 1000).toFixed(1)} kHz ${ch}`;
}

export async function uploadClip(state: AppState, file: File): Promise<Clip | null> {
  try {
    const wav = await loadAudioFile(file);
    if (wav.resampled) toast(`${file.name}: not a WAV, decoded by the browser at ${wav.sampleRate} Hz.`);
    return state.addClip({
      name: file.name.replace(/\.[^.]+$/, ""),
      channels: wav.channels,
      sampleRate: wav.sampleRate,
      format: wav.format,
      origin: "uploaded",
    });
  } catch (err) {
    toast(`Could not read ${file.name}: ${errorText(err)}`, "error");
    return null;
  }
}

export function clipPicker(state: AppState, tab: Tab, onChange: (c: Clip | undefined) => void): ClipPicker {
  const sel = h("select", { "aria-label": "Audio clip" });
  let currentId: number | undefined;
  const render = () => {
    sel.replaceChildren(
      h("option", { value: "" }, state.clips.length ? "Choose audio…" : "No audio yet: encode or load a file"),
      ...[...state.clips].reverse().map((c) => h("option", { value: String(c.id) }, clipLabel(c))),
    );
    sel.value = currentId !== undefined && state.clip(currentId) ? String(currentId) : "";
  };
  const set = (id: number | undefined) => {
    currentId = id;
    render();
    onChange(state.clip(id));
  };
  sel.addEventListener("change", () => set(sel.value ? Number(sel.value) : undefined));
  state.addEventListener("clips", () => {
    render();
    if (currentId !== undefined && !state.clip(currentId)) set(undefined);
  });
  state.addEventListener("tab", () => {
    const want = state.wanted[tab];
    if (state.tab === tab && want !== undefined) {
      delete state.wanted[tab];
      set(want);
    }
  });
  render();
  const zone = dropZone("Load audio", "audio/*,.wav,.flac,.aif,.aiff,.mp3,.ogg,.m4a", async (f) => {
    const c = await uploadClip(state, f);
    if (c) set(c.id);
  });
  return {
    el: h("div", { class: "clip-picker" }, h("label", { class: "field" }, h("span", { class: "field-label" }, "Audio"), sel), zone),
    current: () => state.clip(currentId),
    set,
  };
}

/** <audio> preview for a clip (as a WAV blob). */
export function clipAudio(c: Clip): HTMLAudioElement {
  const blob = new Blob([encodeWav(c.channels, c.sampleRate, "FLOAT")], { type: "audio/wav" });
  const a = h("audio", { controls: true, preload: "metadata", src: URL.createObjectURL(blob) });
  return a;
}

export function downloadClip(c: Clip, subtype: WavSubtype = "PCM_16") {
  download(new Blob([encodeWav(c.channels, c.sampleRate, subtype, c.format)], { type: "audio/wav" }), `${slug(c.name)}.wav`);
}

export function slug(s: string) {
  return s.replace(/[^\w.-]+/g, "_").replace(/^_+|_+$/g, "") || "video-melt";
}

/** Result card shared by Encode and Mangle. */
export function clipCard(state: AppState, c: Clip, subtype: WavSubtype = "PCM_16"): HTMLElement {
  return h(
    "div",
    { class: "result" },
    h("div", { class: "result-head" }, h("strong", null, c.name), h("span", { class: "muted" }, clipLabel(c).split(" · ").slice(1).join(" · "))),
    clipAudio(c),
    h(
      "div",
      { class: "actions" },
      button("Download WAV", () => downloadClip(c, subtype), "primary"),
      button("Mangle with tape sim →", () => state.go("mangle", c.id)),
      button("Decode →", () => state.go("decode", c.id)),
    ),
  );
}
