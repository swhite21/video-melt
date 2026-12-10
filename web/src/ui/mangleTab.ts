// 2 · Mangle: the tape simulator (wow, flutter, drift, hiss, dropouts, saturation, band-limiting).
import { pickChannel } from "../audio/wav";
import type { AppState } from "../state";
import type { Clip, TapeParams } from "../types";
import { clipAudio, clipCard, clipPicker } from "./clips";
import { button, clear, errorText, h, numberInput, slider, toast } from "./dom";

interface SliderDef {
  key: keyof TapeParams | "dropout_min" | "dropout_max";
  label: string;
  min: number;
  max: number;
  step: number;
  fmt: (v: number) => string;
  /** value at which the stage is switched off (stored as null) */
  off?: number;
}

const STEREO_GROUP = "Stereo";
const pct = (v: number) => `${(v * 100).toFixed(2)} %`;
const SLIDERS: [string, SliderDef[]][] = [
  [
    "Speed",
    [
      { key: "speed", label: "Speed error", min: 0.9, max: 1.1, step: 0.001, fmt: (v) => `${((v - 1) * 100).toFixed(1)} %` },
      { key: "wow_depth", label: "Wow depth", min: 0, max: 0.03, step: 0.0005, fmt: pct },
      { key: "wow_rate", label: "Wow rate", min: 0.1, max: 4, step: 0.05, fmt: (v) => `${v.toFixed(2)} Hz` },
      { key: "flutter_depth", label: "Flutter depth", min: 0, max: 0.01, step: 0.0001, fmt: pct },
      { key: "flutter_rate", label: "Flutter rate", min: 2, max: 30, step: 0.5, fmt: (v) => `${v.toFixed(1)} Hz` },
      { key: "drift_depth", label: "Drift", min: 0, max: 0.02, step: 0.0005, fmt: pct },
    ],
  ],
  [
    "Noise & dropouts",
    [
      { key: "hiss_db", label: "Hiss", min: -80, max: -10, step: 1, off: -80, fmt: (v) => (v <= -80 ? "off" : `${v} dBFS`) },
      { key: "dropouts_per_min", label: "Dropouts", min: 0, max: 60, step: 1, fmt: (v) => `${v} / min` },
      { key: "dropout_min", label: "Dropout min length", min: 5, max: 1000, step: 5, fmt: (v) => `${v} ms` },
      { key: "dropout_max", label: "Dropout max length", min: 5, max: 2000, step: 5, fmt: (v) => `${v} ms` },
      { key: "dropout_depth", label: "Dropout gain", min: 0, max: 1, step: 0.01, fmt: (v) => v.toFixed(2) },
    ],
  ],
  [
    "Tone",
    [
      { key: "saturation", label: "Saturation drive", min: 0, max: 6, step: 0.1, fmt: (v) => (v === 0 ? "off" : v.toFixed(1)) },
      { key: "lowpass_hz", label: "Low-pass", min: 1000, max: 20000, step: 100, off: 20000, fmt: (v) => (v >= 20000 ? "off" : `${(v / 1000).toFixed(1)} kHz`) },
      { key: "highpass_hz", label: "High-pass", min: 0, max: 1000, step: 10, off: 0, fmt: (v) => (v <= 0 ? "off" : `${v} Hz`) },
    ],
  ],
  [
    STEREO_GROUP,
    [
      // L/R timing skew: line jitter with the "lines" split, colour fringing with "chroma"
      { key: "azimuth_ms", label: "Head azimuth (R delay)", min: 0, max: 2, step: 0.01, fmt: (v) => (v === 0 ? "off" : `${v.toFixed(2)} ms`) },
    ],
  ],
];

export function mangleTab(state: AppState): HTMLElement {
  let params: TapeParams = structuredClone(state.tapePresets.find((p) => p.name === "worn")!.params);
  let input: Clip | undefined;
  const inputPreview = h("div", { class: "audio-slot" });
  const picker = clipPicker(state, "mangle", (c) => {
    input = c;
    clear(inputPreview);
    if (c) inputPreview.append(h("span", { class: "muted small" }, "Original"), clipAudio(c));
    renderStereo();
  });

  /** Mangle in stereo: a 2-channel clip whose format (stored, else the panel's) is stereo. */
  const isStereo = () => {
    const mode = input?.format ? (input.format.stereo ?? "off") : state.stereo;
    return mode !== "off" && (!input || input.channels.length >= 2);
  };
  const renderStereo = () => {
    stereoGroup.hidden = !isStereo();
  };
  state.addEventListener("format", () => renderStereo());

  const controls: Record<string, ReturnType<typeof slider>> = {};
  const valueOf = (d: SliderDef): number => {
    if (d.key === "dropout_min") return params.dropout_ms[0];
    if (d.key === "dropout_max") return params.dropout_ms[1];
    const v = params[d.key] as number | null;
    return v === null ? d.off! : v;
  };
  const groups = SLIDERS.map(([title, defs]) =>
    h(
      "fieldset",
      { class: "group" },
      h("legend", null, title),
      ...defs.map((d) => {
        const s = slider(d.label, {
          min: d.min,
          max: d.max,
          step: d.step,
          value: valueOf(d),
          format: d.fmt,
          onInput: (v) => {
            if (d.key === "dropout_min") params.dropout_ms = [v, Math.max(v, params.dropout_ms[1])];
            else if (d.key === "dropout_max") params.dropout_ms = [Math.min(v, params.dropout_ms[0]), v];
            else (params as any)[d.key] = d.off !== undefined && v === d.off ? null : v;
            if (d.key.startsWith("dropout_m")) {
              controls.dropout_min.set(params.dropout_ms[0]);
              controls.dropout_max.set(params.dropout_ms[1]);
            }
            markPreset();
          },
        });
        controls[d.key] = s;
        return s;
      }),
    ),
  );
  const stereoGroup = groups[SLIDERS.findIndex(([title]) => title === STEREO_GROUP)];
  renderStereo();
  const seedInput = numberInput(params.seed, { min: 0, step: 1, "aria-label": "Seed" });
  seedInput.addEventListener("change", () => (params.seed = Math.max(0, Math.floor(Number(seedInput.value) || 0))));
  const dice = button("🎲 New seed", () => {
    params.seed = Math.floor(Math.random() * 1e9);
    seedInput.value = String(params.seed);
  });

  const presetBtns = h("div", { class: "segmented" });
  const markPreset = (name?: string) => {
    for (const b of presetBtns.querySelectorAll("button")) b.setAttribute("aria-checked", String(b.dataset.v === name));
  };
  for (const p of state.tapePresets) {
    presetBtns.append(
      h(
        "button",
        {
          type: "button",
          role: "radio",
          "data-v": p.name,
          onclick: () => {
            params = { ...structuredClone(p.params), seed: params.seed };
            for (const [, defs] of SLIDERS) for (const d of defs) controls[d.key].set(valueOf(d));
            markPreset(p.name);
          },
        },
        p.name,
      ),
    );
  }
  markPreset("worn");

  const status = h("p", { class: "status" });
  const result = h("div", { class: "result-slot" });
  const applyBtn = button("Run tape sim", () => apply(false), "primary big");
  const applyDecodeBtn = button("Run & decode →", () => apply(true));

  async function apply(thenDecode: boolean) {
    if (!input) return toast("Choose some audio to mangle first.", "error");
    applyBtn.disabled = applyDecodeBtn.disabled = true;
    status.textContent = "Mangling…";
    try {
      const t0 = performance.now();
      // stereo formats keep both channels on one simulated tape; otherwise mix to mono
      const audio = isStereo() ? input.channels.slice(0, 2) : [pickChannel(input.channels, "mix")];
      const y = await state.core.degrade(audio, input.sampleRate, params);
      const preset = presetBtns.querySelector<HTMLButtonElement>("[aria-checked=true]")?.dataset.v ?? "custom";
      const clip = state.addClip({
        name: `${input.name}_tape-${preset}-${params.seed}`,
        channels: y,
        sampleRate: input.sampleRate,
        format: input.format,
        origin: "mangled",
      });
      status.textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(2)} s.`;
      clear(result);
      result.append(clipCard(state, clip));
      if (thenDecode) state.go("decode", clip.id);
    } catch (err) {
      status.textContent = `Error: ${errorText(err)}`;
      toast(errorText(err), "error");
    } finally {
      applyBtn.disabled = applyDecodeBtn.disabled = false;
    }
  }

  return h(
    "div",
    { class: "tab-body" },
    h(
      "div",
      { class: "col" },
      h("section", { class: "panel" }, h("h2", null, "Input"), picker.el, inputPreview),
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Real-world mangling"),
        h(
          "p",
          { class: "muted small" },
          "The simulator is a stand-in. For the real thing, download the WAV and run it through a DAW (reverb → ghosts, chorus → wobbly verticals, varispeed → shear, bitcrush → posterised noise, gating → torn lines) or record it to cassette and back, then load the result in Decode. Record at about −12 to −6 dBFS peak and turn off AGC, noise suppression and Dolby NR.",
        ),
      ),
    ),
    h(
      "div",
      { class: "col wide" },
      h(
        "section",
        { class: "panel" },
        h("h2", null, "Tape simulator"),
        h("div", { class: "row" }, h("div", { class: "field" }, h("span", { class: "field-label" }, "Preset"), presetBtns)),
        h("div", { class: "groups" }, ...groups),
        h("div", { class: "row" }, h("label", { class: "field" }, h("span", { class: "field-label" }, "Seed"), seedInput), dice),
        h("div", { class: "actions" }, applyBtn, applyDecodeBtn),
        status,
      ),
      result,
    ),
  );
}
