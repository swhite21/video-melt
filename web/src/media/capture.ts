// Video -> encoder frames, like io.to_frame(): downscale, then either BT.601 grey
// (cv2.COLOR_BGR2GRAY weights; W x H values) or RGB (W x H x 3 interleaved values).

export class FrameGrabber {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private mid: HTMLCanvasElement;
  private midCtx: CanvasRenderingContext2D;

  constructor(
    readonly width: number,
    readonly height: number,
    readonly color = false,
  ) {
    this.canvas = document.createElement("canvas");
    this.canvas.width = width;
    this.canvas.height = height;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true })!;
    // intermediate step (4x target) so big sources are area-averaged rather than point-sampled
    this.mid = document.createElement("canvas");
    this.mid.width = width * 4;
    this.mid.height = height * 4;
    this.midCtx = this.mid.getContext("2d")!;
    for (const c of [this.ctx, this.midCtx]) {
      c.imageSmoothingEnabled = true;
      c.imageSmoothingQuality = "high";
    }
  }

  grab(source: CanvasImageSource): Float32Array {
    this.midCtx.drawImage(source, 0, 0, this.mid.width, this.mid.height);
    this.ctx.drawImage(this.mid, 0, 0, this.width, this.height);
    const px = this.ctx.getImageData(0, 0, this.width, this.height).data;
    const n = this.width * this.height;
    if (this.color) {
      const out = new Float32Array(n * 3);
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        out[i * 3] = px[j] / 255;
        out[i * 3 + 1] = px[j + 1] / 255;
        out[i * 3 + 2] = px[j + 2] / 255;
      }
      return out;
    }
    const out = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      out[i] = Math.round(0.299 * px[j] + 0.587 * px[j + 1] + 0.114 * px[j + 2]) / 255;
    }
    return out;
  }
}

export async function listDevices(kind: MediaDeviceKind): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === kind);
}

export async function openWebcam(deviceId?: string): Promise<{ video: HTMLVideoElement; stream: MediaStream }> {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("camera access needs a secure (https) page");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  return { video, stream };
}

export function stopStream(stream: MediaStream | null | undefined) {
  stream?.getTracks().forEach((t) => t.stop());
}
