// WebGL2 display for decoded luma frames.
//
// A frame (W x H floats in [0,1]) is uploaded as an R8 texture and drawn to a canvas of
// W*scale x H*scale pixels, with nearest (CLI default) or bilinear (--smooth-upscale)
// sampling. Optional display effects run in the shader: phosphor persistence (ping-pong
// framebuffers), scanlines and a monitor tint. With effects off the output matches the
// CLI's upscaled frames.

export type Tint = "mono" | "green" | "amber" | "blue";

export interface DisplayOptions {
  scale: number;
  smooth: boolean;
  persistence: number; // 0..0.97
  scanlines: number; // 0..1
  tint: Tint;
}

export const DEFAULT_DISPLAY: DisplayOptions = { scale: 8, smooth: false, persistence: 0, scanlines: 0, tint: "mono" };

const TINTS: Record<Tint, [number, number, number]> = {
  mono: [1, 1, 1],
  green: [0.45, 1.0, 0.55],
  amber: [1.0, 0.72, 0.3],
  blue: [0.55, 0.78, 1.0],
};

const VERT = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  // texture row 0 is the top image row
  vUv = vec2(p.x * 0.5, 1.0 - p.y * 0.5);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

// pass 1: new frame blended with the previous accumulated image (phosphor persistence)
const FRAG_ACCUM = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uFrame;
uniform sampler2D uPrev;
uniform float uPersist;
out vec4 o;
void main() {
  float v = texture(uFrame, vUv).r;
  float p = texture(uPrev, vec2(vUv.x, 1.0 - vUv.y)).r;
  o = vec4(vec3(max(v, mix(v, p, uPersist))), 1.0);
}`;

// pass 2: to screen with scanlines + tint
const FRAG_SCREEN = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uImg;
uniform float uFlip;
uniform float uScan;
uniform float uRows;
uniform vec3 uTint;
out vec4 o;
void main() {
  vec2 uv = uFlip > 0.5 ? vec2(vUv.x, 1.0 - vUv.y) : vUv;
  float v = texture(uImg, uv).r;
  float row = fract(vUv.y * uRows);
  float scan = 1.0 - uScan * (0.5 - 0.5 * cos(6.2831853 * row));
  o = vec4(v * scan * uTint, 1.0);
}`;

function compile(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const prog = gl.createProgram()!;
  for (const [type, src] of [
    [gl.VERTEX_SHADER, vs],
    [gl.FRAGMENT_SHADER, fs],
  ] as const) {
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? "shader error");
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "link error");
  return prog;
}

export class LumaRenderer {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private accum: WebGLProgram;
  private screen: WebGLProgram;
  private frameTex: WebGLTexture;
  private pingpong: { tex: WebGLTexture; fb: WebGLFramebuffer }[] = [];
  private ppIndex = 0;
  private w = 0;
  private h = 0;
  private bytes = new Uint8Array(0);
  private last: Float32Array | null = null;
  opts: DisplayOptions = { ...DEFAULT_DISPLAY };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true, alpha: false });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl;
    this.accum = compile(gl, VERT, FRAG_ACCUM);
    this.screen = compile(gl, VERT, FRAG_SCREEN);
    this.frameTex = gl.createTexture()!;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindVertexArray(gl.createVertexArray());
  }

  setOptions(opts: Partial<DisplayOptions>) {
    const resize = opts.scale !== undefined && opts.scale !== this.opts.scale;
    // turning persistence on: seed the accumulation buffer with the current frame
    const seed = (opts.persistence ?? 0) > 0 && this.opts.persistence === 0;
    this.opts = { ...this.opts, ...opts };
    if (resize && this.w) this.resize(this.w, this.h);
    if (this.last) this.draw(this.last, this.w, this.h, seed || resize);
  }

  get frameSize() {
    return { width: this.w, height: this.h };
  }

  private resize(w: number, h: number) {
    const gl = this.gl;
    this.w = w;
    this.h = h;
    this.canvas.width = w * this.opts.scale;
    this.canvas.height = h * this.opts.scale;
    this.bytes = new Uint8Array(w * h);
    for (const p of this.pingpong) {
      gl.deleteTexture(p.tex);
      gl.deleteFramebuffer(p.fb);
    }
    // accumulation buffers at the upscaled resolution so smooth upscaling persists too
    this.pingpong = [0, 1].map(() => {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.canvas.width, this.canvas.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const fb = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return { tex, fb };
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /** Draw one W x H frame. `fresh` = a new frame (advances phosphor persistence). */
  draw(frame: Float32Array, w: number, h: number, fresh = true) {
    const gl = this.gl;
    if (w !== this.w || h !== this.h || this.canvas.width !== w * this.opts.scale) this.resize(w, h);
    this.last = frame;
    const b = this.bytes;
    for (let i = 0; i < b.length; i++) b[i] = Math.round(Math.min(1, Math.max(0, frame[i])) * 255);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.frameTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, b);
    const filt = this.opts.smooth ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    gl.viewport(0, 0, cw, ch);

    let src: WebGLTexture = this.frameTex;
    let flip = 0;
    if (this.opts.persistence > 0) {
      // accumulation buffers are stored bottom-up (framebuffer orientation): sample flipped
      if (fresh) {
        const prev = this.pingpong[this.ppIndex];
        const next = this.pingpong[1 - this.ppIndex];
        gl.bindFramebuffer(gl.FRAMEBUFFER, next.fb);
        gl.useProgram(this.accum);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, prev.tex);
        gl.uniform1i(gl.getUniformLocation(this.accum, "uFrame"), 0);
        gl.uniform1i(gl.getUniformLocation(this.accum, "uPrev"), 1);
        gl.uniform1f(gl.getUniformLocation(this.accum, "uPersist"), this.opts.persistence);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        this.ppIndex = 1 - this.ppIndex;
      }
      src = this.pingpong[this.ppIndex].tex;
      flip = 1;
    }
    gl.useProgram(this.screen);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, src);
    gl.uniform1i(gl.getUniformLocation(this.screen, "uImg"), 0);
    gl.uniform1f(gl.getUniformLocation(this.screen, "uFlip"), flip);
    gl.uniform1f(gl.getUniformLocation(this.screen, "uScan"), this.opts.scanlines);
    gl.uniform1f(gl.getUniformLocation(this.screen, "uRows"), h);
    gl.uniform3fv(gl.getUniformLocation(this.screen, "uTint"), TINTS[this.opts.tint]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Repaint the last frame (no persistence step): keeps a canvas capture stream ticking. */
  redraw() {
    if (this.last) this.draw(this.last, this.w, this.h, false);
  }

  clear() {
    const gl = this.gl;
    this.last = null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    for (const p of this.pingpong) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, p.fb);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
}
