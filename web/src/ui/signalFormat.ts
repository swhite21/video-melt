// Sidebar: the signal format shared by encode, decode and live (preset + overrides).
import type { AppState } from "../state";
import { FORMAT_FIELDS, type FormatField, type StereoMode } from "../types";
import { button, clear, h, numberInput, readNumber, select } from "./dom";

const LABELS: Record<FormatField, [string, string]> = {
  width: ["Width", "px"],
  height: ["Height", "lines"],
  sample_rate: ["Sample rate", "Hz (encode)"],
  pixel_rate: ["Pixel rate", "px/s"],
  f_vsync: ["Frame sync", "Hz"],
  f_hsync: ["Line sync", "Hz"],
  f_black: ["Black", "Hz"],
  f_white: ["White", "Hz"],
};

export function signalFormatPanel(state: AppState): HTMLElement {
  const presetSel = select(
    state.presets.map((p) => ({ value: p.name, label: p.name })),
    state.format.preset,
    (v) => state.setFormat({ preset: v, overrides: {} }),
  );
  const presetDesc = h("p", { class: "muted small" });
  const summary = h("div", { class: "format-summary" });
  const error = h("p", { class: "error", hidden: true });

  // Mono / Colour: a first-class switch, not an advanced override
  const colorBox = h(
    "div",
    { class: "segmented", role: "radiogroup", "aria-label": "Picture" },
    ...(
      [
        ["mono", "Mono"],
        ["yuv", "Colour"],
      ] as const
    ).map(([value, label]) =>
      h(
        "button",
        {
          type: "button",
          role: "radio",
          "data-value": value,
          onclick: () =>
            state.setFormat({
              ...state.format,
              color: value,
              // the luma/chroma split needs colour: grey falls back to the line split
              ...(value === "mono" && state.stereo === "chroma" ? { stereo: "lines" as const } : {}),
            }),
        },
        label,
      ),
    ),
  );
  // Mono / Stereo: one audio channel, or two carrying different picture data
  const stereoBox = h(
    "div",
    { class: "segmented", role: "radiogroup", "aria-label": "Audio" },
    ...(
      [
        ["off", "Mono", "One audio channel"],
        ["lines", "Stereo lines", "Left and right carry alternate lines: about twice the frame rate"],
        ["chroma", "Stereo luma+chroma", "Left carries brightness, right carries colour: colour at the speed of grey"],
      ] as const
    ).map(([value, label, title]) =>
      h(
        "button",
        {
          type: "button",
          role: "radio",
          title,
          "data-value": value,
          onclick: () => state.setFormat({ ...state.format, stereo: value }),
        },
        label,
      ),
    ),
  );
  const cli = h("code", { class: "cli" });

  const inputs = {} as Record<FormatField, HTMLInputElement>;
  const grid = h("div", { class: "format-grid" });
  for (const k of FORMAT_FIELDS) {
    const i = numberInput(null, { min: 0, step: "any", "aria-label": LABELS[k][0] });
    i.addEventListener("change", () => {
      const overrides = { ...state.format.overrides };
      const v = readNumber(i);
      if (v === null || v === state.preset().config[k]) delete overrides[k];
      else overrides[k] = v;
      state.setFormat({ ...state.format, overrides });
    });
    inputs[k] = i;
    grid.append(h("label", { class: "field compact" }, h("span", { class: "field-label" }, LABELS[k][0]), i, h("small", null, LABELS[k][1])));
  }
  const reset = button(
    "Reset to preset",
    () => state.setFormat({ preset: state.format.preset, overrides: {}, color: state.format.color, stereo: state.format.stereo }),
    "link",
  );

  const details = h("details", { class: "advanced" }, h("summary", null, "Advanced"), grid, reset);

  const render = () => {
    presetSel.value = state.format.preset;
    const p = state.preset();
    presetDesc.textContent = PRESET_NOTES[p.name] ?? "";
    for (const b of colorBox.querySelectorAll("button")) b.setAttribute("aria-checked", String(b.dataset.value === state.color));
    for (const b of stereoBox.querySelectorAll("button")) {
      b.setAttribute("aria-checked", String(b.dataset.value === state.stereo));
      if (b.dataset.value === "chroma") b.disabled = state.color !== "yuv";
    }
    for (const k of FORMAT_FIELDS) {
      const ov = state.format.overrides[k];
      inputs[k].placeholder = String(p.config[k]);
      inputs[k].value = ov === undefined ? "" : String(ov);
      inputs[k].classList.toggle("changed", ov !== undefined);
    }
    if (Object.keys(state.format.overrides).length) details.open = true;
    clear(summary);
    if (state.info && !state.formatError) {
      const c = state.info.config;
      summary.append(
        stat(`${c.width}×${c.height}`, "picture"),
        stat(`${c.t_frame.toFixed(2)} s`, "per frame"),
        stat(`${c.realtime_fps.toFixed(2)}`, "fps"),
        stat(`${(c.sample_rate / 1000).toFixed(1)} kHz`, "sample rate"),
        stat(`${(c.f_vsync / 1000).toFixed(1)}–${(c.f_white / 1000).toFixed(1)} kHz`, "band"),
        stat(c.color === "yuv" ? "colour" : "mono", "picture mode"),
        stat(AUDIO_LABELS[c.stereo ?? "off"], "audio"),
      );
    }
    error.hidden = !state.formatError;
    error.textContent = state.formatError ?? "";
    cli.textContent = state.cliFlags();
  };
  state.addEventListener("format", render);
  render();

  return h(
    "section",
    { class: "panel format", "aria-labelledby": "fmt-title" },
    h("h2", { id: "fmt-title" }, "Signal format"),
    h("label", { class: "field" }, h("span", { class: "field-label" }, "Preset"), presetSel),
    presetDesc,
    h("div", { class: "field" }, h("span", { class: "field-label" }, "Picture"), colorBox),
    h("div", { class: "field" }, h("span", { class: "field-label" }, "Audio"), stereoBox),
    summary,
    error,
    details,
    h(
      "p",
      { class: "note" },
      "Encode and decode must use the same format. WAVs saved here remember it; after a DAW or tape round trip, pick the same preset again.",
    ),
    h("div", { class: "muted small" }, "CLI equivalent: ", cli),
  );
}

function stat(value: string, label: string) {
  return h("div", { class: "stat" }, h("strong", null, value), h("span", null, label));
}

const AUDIO_LABELS: Record<StereoMode, string> = { off: "mono", lines: "stereo · lines", chroma: "stereo · luma+chroma" };

const PRESET_NOTES: Record<string, string> = {
  cassette: "Survives a cassette deck: energy between ~0.5 and 7 kHz.",
  "cassette-lofi": "Smaller, faster frames for cassette.",
  clean: "Clean digital path (DAW, lossless file). Turns to noise on tape.",
  "clean-fast": "Small, fast picture for a clean digital path.",
  "clean-hires": "Bigger picture, ~1 s per frame. Clean path only.",
  "cassette-color": "Colour for cassette: each line sends luma, then half-width chroma. ~1 s per frame.",
  "clean-color": "Colour for a clean digital path, ~1.4 fps.",
  "cassette-stereo": "Stereo for cassette: left and right carry alternate lines, ~2 fps. Needs a stereo deck.",
  "cassette-color-stereo": "Stereo colour for cassette: left = luma, right = chroma. 64×48 colour at ~1 s per frame.",
  "clean-stereo": "Stereo lines on a clean digital path, ~4.3 fps.",
  "clean-color-stereo": "Stereo luma/chroma on a clean digital path, ~2.2 fps colour.",
};
