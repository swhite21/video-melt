// Frame sampling from a video file, mirroring io.read_frames():
//   realtime: take the source frame at t = start + k * t_frame (decoded video stays in real time)
//   every:    take every Nth source frame back to back (slow motion, nothing skipped)
// Browsers cannot read frames by index, so we seek <video>.currentTime to each frame time.

export interface FilePlan {
  mode: "realtime" | "every";
  every: number;
  start: number;
  /** seconds of audio to produce (limits the number of frames) */
  duration: number | null;
  maxFrames: number | null;
  tFrame: number;
  /** source frame rate (every mode) */
  fps: number;
}

export async function openVideoFile(file: File): Promise<HTMLVideoElement> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = URL.createObjectURL(file);
  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error("this browser cannot play that video file"));
  });
  return video;
}

/** Source times to sample, in seconds. */
export function frameTimes(videoDuration: number, plan: FilePlan): number[] {
  let limit = plan.maxFrames ?? Infinity;
  if (plan.duration != null) limit = Math.min(limit, Math.floor(plan.duration / plan.tFrame));
  const times: number[] = [];
  const step = plan.mode === "realtime" ? plan.tFrame : Math.max(1, plan.every) / plan.fps;
  // stop half a source frame before the end so the last seek still lands on a frame
  const end = videoDuration - 0.5 / Math.max(plan.fps, 1);
  for (let k = 0; times.length < limit; k++) {
    const t = plan.start + k * step;
    if (t > end) break;
    times.push(t);
  }
  return times;
}

export function seek(video: HTMLVideoElement, t: number): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      video.removeEventListener("seeked", done);
      // wait until the new frame is actually presented when the browser can tell us
      if ("requestVideoFrameCallback" in video) {
        let settled = false;
        const finish = () => {
          if (!settled) {
            settled = true;
            resolve();
          }
        };
        (video as any).requestVideoFrameCallback(finish);
        setTimeout(finish, 120);
      } else {
        resolve();
      }
    };
    video.addEventListener("seeked", done);
    video.currentTime = t;
  });
}

/** Estimate the source frame rate by playing a moment of the video (muted). */
export async function detectFps(video: HTMLVideoElement): Promise<number | null> {
  if (!("requestVideoFrameCallback" in video)) return null;
  const times: number[] = [];
  const at = video.currentTime;
  await new Promise<void>((resolve) => {
    const cb = (_now: number, meta: { mediaTime: number }) => {
      times.push(meta.mediaTime);
      if (times.length < 12) (video as any).requestVideoFrameCallback(cb);
      else resolve();
    };
    (video as any).requestVideoFrameCallback(cb);
    video.play().catch(() => resolve());
    setTimeout(resolve, 1500);
  });
  video.pause();
  video.currentTime = at;
  const d = times
    .slice(1)
    .map((t, i) => t - times[i])
    .filter((x) => x > 0.001)
    .sort((a, b) => a - b);
  if (d.length < 3) return null;
  const fps = 1 / d[Math.floor(d.length / 2)];
  // snap to common rates
  for (const r of [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 120]) if (Math.abs(fps - r) / r < 0.03) return r;
  return Math.round(fps * 100) / 100;
}
