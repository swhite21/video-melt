// App-wide state: the signal format (preset + overrides) and the audio clips in memory.
import { CoreClient } from "./core/client";
import type { Clip, ColorMode, ConfigInfo, FormatField, Preset, SignalConfig, StereoMode, TapePreset } from "./types";

export type Tab = "encode" | "mangle" | "decode" | "live";

export interface FormatChoice {
  preset: string;
  overrides: Partial<Record<FormatField, number>>;
  /** colour mode, when it differs from the preset's */
  color?: ColorMode;
  /** stereo mode, when it differs from the preset's */
  stereo?: StereoMode;
}

const STORAGE_KEY = "video-melt.format.v1";

export class AppState extends EventTarget {
  presets: Preset[] = [];
  tapePresets: TapePreset[] = [];
  format: FormatChoice = { preset: "cassette", overrides: {} };
  info: ConfigInfo | null = null;
  formatError: string | null = null;
  clips: Clip[] = [];
  tab: Tab = "encode";
  /** clip each tab should pre-select when it is opened */
  wanted: Partial<Record<Tab, number>> = {};
  private nextClipId = 1;

  constructor(readonly core: CoreClient) {
    super();
  }

  async init() {
    const p = await this.core.presets();
    this.presets = p.presets;
    this.tapePresets = p.tapePresets;
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as FormatChoice | null;
      if (saved && this.presets.some((x) => x.name === saved.preset)) this.format = saved;
    } catch {
      /* ignore */
    }
    await this.setFormat(this.format);
  }

  preset(name = this.format.preset): Preset {
    return this.presets.find((p) => p.name === name) ?? this.presets[0];
  }

  /** The effective signal format. `sampleRate` overrides (decode uses the file's rate). */
  config(sampleRate?: number): SignalConfig {
    const base = { ...this.preset().config };
    for (const k of Object.keys(base)) if (!FIELDS.has(k)) delete (base as any)[k];
    const cfg = { ...base, ...this.format.overrides } as SignalConfig;
    if (this.format.color) cfg.color = this.format.color;
    if (this.format.stereo) cfg.stereo = this.format.stereo;
    if (sampleRate) cfg.sample_rate = sampleRate;
    return cfg;
  }

  /** Effective colour mode of the current format. */
  get color(): ColorMode {
    return this.format.color ?? this.preset().config.color ?? "mono";
  }

  /** Effective stereo mode of the current format. */
  get stereo(): StereoMode {
    return this.format.stereo ?? this.preset().config.stereo ?? "off";
  }

  async setFormat(f: FormatChoice) {
    this.format = { preset: f.preset, overrides: { ...f.overrides } };
    if (f.color && f.color !== (this.preset(f.preset).config.color ?? "mono")) this.format.color = f.color;
    if (f.stereo && f.stereo !== (this.preset(f.preset).config.stereo ?? "off")) this.format.stereo = f.stereo;
    try {
      this.info = await this.core.configInfo(this.config());
      this.formatError = null;
    } catch (err) {
      this.formatError = err instanceof Error ? err.message : String(err);
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(this.format));
    this.dispatchEvent(new Event("format"));
  }

  /** Best preset+overrides description for a full config (e.g. from a WAV's vmlt chunk). */
  choiceFor(cfg: SignalConfig): FormatChoice {
    let best: FormatChoice = { preset: this.presets[0].name, overrides: {} };
    let bestN = Infinity;
    for (const p of this.presets) {
      const overrides: FormatChoice["overrides"] = {};
      for (const k of FIELD_LIST) if (cfg[k] !== undefined && cfg[k] !== p.config[k]) overrides[k] = cfg[k];
      const color = cfg.color ?? "mono";
      const colorDiffers = color !== (p.config.color ?? "mono");
      const stereo = cfg.stereo ?? "off";
      const stereoDiffers = stereo !== (p.config.stereo ?? "off");
      const n = Object.keys(overrides).length + (colorDiffers ? 1 : 0) + (stereoDiffers ? 1 : 0);
      if (n < bestN) {
        best = { preset: p.name, overrides, ...(colorDiffers ? { color } : {}), ...(stereoDiffers ? { stereo } : {}) };
        bestN = n;
      }
    }
    return best;
  }

  addClip(c: Omit<Clip, "id">): Clip {
    const clip = { ...c, id: this.nextClipId++ };
    this.clips.push(clip);
    // keep memory bounded: at most 8 clips
    while (this.clips.length > 8) this.clips.shift();
    this.dispatchEvent(new Event("clips"));
    return clip;
  }

  clip(id: number | undefined): Clip | undefined {
    return this.clips.find((c) => c.id === id);
  }

  go(tab: Tab, clipId?: number) {
    if (clipId !== undefined) this.wanted[tab] = clipId;
    this.tab = tab;
    this.dispatchEvent(new Event("tab"));
  }

  /** `--preset X --width N ...` flags for the CLI, so the same format can be used there. */
  cliFlags(): string {
    const parts = [`--preset ${this.format.preset}`];
    for (const [k, v] of Object.entries(this.format.overrides)) parts.push(`--${k.replace(/_/g, "-")} ${v}`);
    if (this.format.color) parts.push(`--color ${this.format.color}`);
    if (this.format.stereo) parts.push(`--stereo ${this.format.stereo}`);
    return parts.join(" ");
  }
}

const FIELD_LIST: FormatField[] = ["width", "height", "sample_rate", "pixel_rate", "f_vsync", "f_hsync", "f_black", "f_white"];
const FIELDS = new Set([
  ...FIELD_LIST,
  "t_hsync",
  "t_porch",
  "t_vsync",
  "amplitude",
  "leader",
  "color",
  "stereo",
]);

export function clipDuration(c: Clip): number {
  return c.channels[0].length / c.sampleRate;
}
