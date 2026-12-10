/** Signal format; mirrors SignalConfig in wasm/src/config.rs and src/video_melt/core/config.py. */
export interface SignalConfig {
  width: number;
  height: number;
  sample_rate: number;
  f_vsync: number;
  f_hsync: number;
  f_black: number;
  f_white: number;
  pixel_rate: number;
  t_hsync: number;
  t_porch: number;
  t_vsync: number;
  amplitude: number;
  leader: number;
  /** "mono" (luma) or "yuv" (colour: luma + half-width chroma per line); missing = mono */
  color?: ColorMode;
  /** "off" (one audio channel), "lines" (L/R carry alternate lines) or "chroma" (L = luma, R = colour); missing = off */
  stereo?: StereoMode;
}

export type ColorMode = "mono" | "yuv";
export type StereoMode = "off" | "lines" | "chroma";

/** Audio channels a config's signal has (1 = mono, 2 = stereo). */
export function audioChannels(cfg: SignalConfig): number {
  return (cfg.stereo ?? "off") === "off" ? 1 : 2;
}

/** Config plus derived timing, as returned by config_info(). */
export interface ConfigInfo {
  config: SignalConfig & { t_line: number; t_frame: number; realtime_fps: number };
  describe: string;
}

export interface Preset {
  name: string;
  config: SignalConfig;
  describe: string;
}

export interface TapeParams {
  speed: number;
  wow_depth: number;
  wow_rate: number;
  flutter_depth: number;
  flutter_rate: number;
  drift_depth: number;
  hiss_db: number | null;
  dropouts_per_min: number;
  dropout_ms: [number, number];
  dropout_depth: number;
  lowpass_hz: number | null;
  highpass_hz: number | null;
  saturation: number;
  seed: number;
  /** stereo only: delays the right channel by this many ms (tape head azimuth error) */
  azimuth_ms: number;
}

export interface TapePreset {
  name: string;
  params: TapeParams;
}

export interface DecodeOptions {
  hold: boolean;
  speed_comp: boolean;
  smooth: number;
}

export interface DecodeStats {
  frames: number;
  vsyncs: number;
  hsyncs: number;
  sync_lines: number;
  flywheel_lines: number;
  flywheel_frames: number;
  pitch: number;
  line_period_ratio: number;
  channels: number;
  /** audio channels of the signal format (1 mono, 2 stereo) */
  audio_channels: number;
}

export interface Decoded {
  /** n * height * width * channels values in [0, 1] (channels 3 = interleaved RGB) */
  frames: Float32Array;
  channels: number;
  /** sample index where each frame began */
  starts: Float64Array;
  width: number;
  height: number;
  sampleRate: number;
  stats: DecodeStats;
}

/** A piece of audio the app holds in memory (encoded, mangled or uploaded). */
export interface Clip {
  id: number;
  name: string;
  /** one Float32Array per channel */
  channels: Float32Array[];
  sampleRate: number;
  /** signal format stored in the WAV's vmlt chunk, if any */
  format?: SignalConfig;
  origin: "encoded" | "mangled" | "uploaded" | "recorded";
}

export const FORMAT_FIELDS = [
  "width",
  "height",
  "sample_rate",
  "pixel_rate",
  "f_vsync",
  "f_hsync",
  "f_black",
  "f_white",
] as const;
export type FormatField = (typeof FORMAT_FIELDS)[number];
