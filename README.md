# video-melt

Video data thrasher for visual experimenting.

Video Melt turns video (a webcam or a video file) into an **audio signal**,
so you can mangle that audio outside the computer (DAW effects, pitch shift,
reverb, guitar pedals, recording it to cassette and back) and then **decode
it back into video**. The point is not fidelity. The point is that analog
abuse of the audio turns into new kinds of video glitches: skew, warp,
smear, snow, torn lines, and ghosting.

It works like slow-scan TV (SSTV): every frame is scanned line by line, and
brightness is sent as an audio frequency (FM). Each line and frame starts with
a sync tone, so the decoder can find its place again after tape speed drift,
wow and flutter, or dropouts. Timing errors show up as warped images instead
of a total loss of picture.

> Status: grayscale or colour (YUV), on one mono audio channel or, optionally, on two stereo
> channels for faster frames or more colour. There are two front ends over one signal format:
> a **web app** (Rust compiled to WebAssembly, WebGL display) and the original
> **Python CLI**. The Python code is the reference implementation. The Rust
> port is tested against it.

## Web app (no install)

**Open <https://swhite21.github.io/video-melt/>.** Everything runs locally in
your browser. Nothing is uploaded.

1. **Encode:** pick a video file, your webcam, or the built-in test clip, then
   download the FM audio as a WAV.
2. **Mangle:** run the audio through the tape simulator (wow, flutter, hiss,
   dropouts, saturation), or take the WAV through a DAW or a cassette deck and
   load the result back in.
3. **Decode:** turn the audio back into video and play it in sync with the
   sound. Export it as a video with audio (MP4 or WebM, depending on the
   browser) or as PNG frames.
4. **Live:** webcam → audio out and audio in → live picture, in real time.
   Use it to loop the signal through pedals or a tape deck. With *Internal
   loopback* on you can try it without any hardware. **Record** saves the
   received picture as a video file (MP4 or WebM), with the received audio
   if you want it, until you press it again or stop receiving.

The **Signal format** panel on the left (preset, Mono/Colour switch, Mono/Stereo
audio switch, plus advanced overrides) is the same as the CLI's
`--preset`/`--color`/`--stereo`/`--width`/... options, and it shows the equivalent CLI flags. WAVs made in the web app also store the format, so
loading one in Decode sets the format automatically. WAVs from the CLI and
the web app work in either tool.

Needs a current Chrome, Edge, Firefox or Safari (WebAssembly, WebGL2, Web
Audio). The webcam and live audio need the page served over https, which
GitHub Pages does.

## Command line (Python)

Requires Python 3.11+.

```bash
git clone https://github.com/swhite21/video-melt && cd video-melt
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + pytest
pip install -e ".[live]"         # optional: sounddevice for the experimental live modes
pytest                           # run the tests
```

`ffmpeg` is optional. It is only needed for `--with-audio` (`decode` and
`live rx --record`), which muxes the audio into the output mp4.

## Usage

```bash
video-melt presets                                    # list signal presets

# video file -> WAV (default preset "cassette")
video-melt encode input.mp4 -o melt.wav --duration 30

# webcam 0 -> WAV, 20 seconds of audio
video-melt encode 0 -o cam.wav --duration 20

# no footage handy? built-in synthetic test clip
video-melt encode synthetic -o test.wav --duration 10

# colour: a colour preset, or --color yuv on top of any preset
video-melt encode input.mp4 -o colour.wav --preset cassette-color
video-melt decode colour.wav -o colour.mp4 --preset cassette-color

# stereo: twice the frame rate (alternate lines on L/R), or colour at grey speed (luma L, chroma R)
video-melt encode input.mp4 -o fast.wav --preset cassette-stereo
video-melt encode input.mp4 -o colour2.wav --preset cassette-color-stereo
video-melt encode input.mp4 -o x.wav --preset clean-color --stereo lines   # on top of any preset

# ...mangle melt.wav in a DAW / on tape / with the simulator...
python examples/tape_sim.py melt.wav melt_worn.wav --preset trashed

# WAV -> mp4 (+ optional PNG frames, + optional audio track)
video-melt decode melt_worn.wav -o melt_worn.mp4 --frames-dir frames/ --with-audio
```

**Encode and decode need the same signal format.** Use the same `--preset`
and the same overrides (`--color`, `--stereo`, `--width`, `--height`, `--pixel-rate`,
`--f-black`, `--f-white`, `--f-hsync`, `--f-vsync`) on both sides. Sample rate is taken from
the file on decode, so a 44.1 kHz recording of a 48 kHz encode is fine.

Useful options:

| option | what it does |
| --- | --- |
| `encode --mode realtime` (default) | Samples the source on the audio clock. Decoded video stays in real time; motion is sub-sampled to the preset's fps. |
| `encode --mode every --every N` | Encodes every Nth source frame back to back. Nothing is skipped, but the audio gets longer than the source (slow motion). |
| `decode --no-hold` | Lines that never arrive go black. The default keeps the previous frame's line, which gives datamosh-style smearing. |
| `decode --no-speed-comp` | Don't correct brightness for pitch or speed shift. Pitch-shifting then becomes a brightness and contrast effect. |
| `decode --smooth 2.5` | More frequency smoothing: softer, less snow. |
| `decode --scale 8 --smooth-upscale` | Output upscaling: nearest-neighbour by default, bilinear with this flag. |
| `decode --channel left` | Pick one channel of a stereo recording of a mono format (default: mix). Ignored for stereo formats, which always read left + right. |
| `--color yuv` | Colour on top of any preset (encode and decode). Each line gets about twice as long. |
| `--stereo lines` | Two-channel audio, left and right carry alternate lines: about twice the frame rate. Works in grey and colour. |
| `--stereo chroma` | Two-channel audio, left carries luma and right carries colour: colour at the speed of grey. Needs `--color yuv`. |

### Live (experimental, untested)

```bash
video-melt live devices                     # list audio devices
video-melt live tx --source 0 --device 3    # webcam -> audio out (line out of your interface)
video-melt live rx --device 3               # audio in -> decoded preview window (press q to quit)
video-melt live rx --device 3 --record jam.mp4 --with-audio   # ...and record the picture (+ audio) as shown
```

Stereo formats use two output and two input channels. Run `tx` and `rx` in two terminals to loop the signal through a pedal chain,
a mixer, or a tape deck in monitor mode. The receiver re-decodes a rolling
window of about 2.5 frames, so expect roughly one frame of latency. These
modes need `sounddevice` and a desktop session (OpenCV windows). CI only runs `rx --record` against a
fake audio device.

`--record` writes the picture as it is shown, in real time, at `--out-fps` (default 12) and
`--scale`. It is finished when you press q or Ctrl+C. With `--with-audio` the received audio is muxed in
with `ffmpeg`. Without ffmpeg it is kept as a WAV next to the video.

## Round-tripping through a DAW or a cassette deck

- **Use a line-level audio interface.** Avoid laptop or USB mic inputs. Their
  automatic gain control and noise suppression pump the level and eat the sync
  tones. Turn off any "voice" processing, AGC, or noise reduction.
- **Levels:** record at about -12 to -6 dBFS peak. Light saturation looks
  good. Hard clipping adds harmonics that read as false sync and bright
  speckles.
- **Cassette:** use the `cassette` or `cassette-lofi` preset. Turn Dolby NR
  off, or use the same setting for record and playback. Normal (Type I) tape
  is fine. Record a few seconds of leader before the picture starts.
- **DAW:** export WAV or FLAC. Lossy codecs (MP3/AAC) work but add their own
  smear. Fun things to try:
  - Reverb or delay: ghost images and horizontal smearing.
  - Chorus or flanger: wobbly verticals.
  - Pitch shift: brightness changes, or none with speed comp on.
  - Varispeed or tape-stop: shear and tearing.
  - Bitcrush: posterised noise.
  - Gating: torn lines.
  - In colour, timing errors also shift the chroma against the luma (colour
    fringing), and pitch shift with `--no-speed-comp` becomes a hue cast.
- **Stereo formats** need a true stereo path: don't swap, pan, mix or widen the
  channels, and avoid joint-stereo MP3 (it trades data between L and R). On
  tape, head azimuth error delays one channel against the other: with
  `lines` that jitters every other line, with `chroma` it fringes the colour.
  `python examples/tape_sim.py in.wav out.wav --azimuth 0.3` simulates it. A
  dead channel turns the odd lines (`lines`) or the colour (`chroma`) to snow
  while the rest of the picture survives.
- **Digital path:** the `clean*` presets use 2–9 kHz, so they need a clean,
  full-band path. Through a cassette they will mostly turn to noise, which can
  also be the point.

## Signal format (v0)

Mono, phase-continuous sine FM. The ordering of frequencies is
`f_vsync < f_hsync < f_black < f_white`.

```
leader: f_black for 0.15 s
frame:  | VSYNC  t_vsync @ f_vsync | line 0 | line 1 | ... | line H-1 |
line:   | HSYNC  t_hsync @ f_hsync | porch t_porch @ f_black | W pixels, W / pixel_rate seconds |
trailer: f_black for 0.15 s
pixel luminance v in [0,1]  ->  f = f_black + v * (f_white - f_black), linearly interpolated between pixels
```

VSYNC is followed immediately by line 0's HSYNC, so the decoder sees one long
"below black" run whose end marks the start of line 0.

**Decoder**
1. Band-limited analytic signal (FFT Hilbert transform, in overlapping blocks).
2. Instantaneous frequency (phase difference), smoothed over about one pixel.
3. Envelope for gating, so silence and dropouts aren't read as sync.
4. Sync runs: frequency below `(f_hsync+f_black)/2` for at least half a sync
   length. A run is a frame sync if at least half of `t_vsync` of it is below
   `(f_vsync+f_hsync)/2`.
5. Speed and pitch compensation: brightness is rescaled from the measured HSYNC
   frequency, and the line period is estimated from the median sync spacing.
6. Flywheel: each sync's line number comes from the gap since the last sync and
   an adaptive line-period estimate. Missed syncs are filled in at predicted
   positions, and a lost VSYNC is covered when the line counter wraps. Timing
   errors therefore become skew instead of loss of lock.
7. Pixels: each pixel is the mean frequency over the central 60 % of its time
   cell.

### Colour (`color: yuv`)

Same mono channel, same sync tones; each line carries luma and then
half-width chroma:

```
line:   | HSYNC | porch @ f_black | Y (W px) | U (W/2 px) | V (W/2 px) |
```

Y, U and V are full-range BT.601 (JPEG) YCbCr in [0, 1] and use the same
`f_black..f_white` mapping as grey, so neutral chroma sits mid-band and chroma
never reaches the sync band. The encoder area-averages chroma horizontally; the
decoder reads it like luma and interpolates it back to full width. A line takes
`t_hsync + t_porch + 2 * W / pixel_rate`, about twice as long as in grey, so the
colour presets use smaller pictures. Mono WAVs and configs without `color`
are unchanged.

### Stereo (`stereo: lines | chroma`)

Two audio channels with **identical sync tones at the same moments** (shared
timing); only the picture data after the porch differs. The time between two
HSYNCs is a *slot*:

```
lines:   slot k   L: | HSYNC | porch | line 2k   (Y, or Y U V in colour) |
                  R: | HSYNC | porch | line 2k+1 (Y, or Y U V in colour) |     ceil(H/2) slots per frame
chroma:  slot y   L: | HSYNC | porch | Y (W px)                           |
                  R: | HSYNC | porch | U (W/2 px) | V (W/2 px)           |     H slots per frame
```

A lane that is shorter than the slot is padded with the black tone. So is
line 2k+1 past the bottom when the height is odd. `chroma` needs `color: yuv`.
The decoder demodulates each channel and finds syncs in their envelope-weighted
mean frequency, so a dropout on one channel doesn't fake a sync. It then reads
each channel's pixels at the shared timing. A stereo format needs 2-channel
audio. The default `stereo: off` (and any config without the key) is the mono
format above, unchanged.

### Presets

| preset | size | sample rate | sync / black..white | pixel rate | line | audio per frame | fps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cassette` (default) | 64×48 | 44.1 kHz | 800 / 1200, 1600..4000 Hz | 4000 px/s | 20 ms | 0.99 s | 1.0 |
| `cassette-lofi` | 40×30 | 44.1 kHz | 800 / 1200, 1600..4000 Hz | 4000 px/s | 14 ms | 0.45 s | 2.2 |
| `clean` | 96×72 | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 6 ms | 0.45 s | 2.2 |
| `clean-fast` | 64×48 | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 4.3 ms | 0.22 s | 4.6 |
| `clean-hires` | 160×120 | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 8.3 ms | 1.0 s | 1.0 |
| `cassette-color` | 48×36 colour | 44.1 kHz | 800 / 1200, 1600..4000 Hz | 4000 px/s | 28 ms | 1.04 s | 0.96 |
| `clean-color` | 96×72 colour | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 10 ms | 0.74 s | 1.4 |
| `cassette-stereo` | 64×48, stereo lines | 44.1 kHz | 800 / 1200, 1600..4000 Hz | 4000 px/s | 20 ms | 0.51 s | 2.0 |
| `cassette-color-stereo` | 64×48 colour, stereo luma/chroma | 44.1 kHz | 800 / 1200, 1600..4000 Hz | 4000 px/s | 20 ms | 0.99 s | 1.0 |
| `clean-stereo` | 96×72, stereo lines | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 6 ms | 0.23 s | 4.3 |
| `clean-color-stereo` | 96×72 colour, stereo luma/chroma | 48 kHz | 1000 / 1500, 2000..9000 Hz | 24000 px/s | 6 ms | 0.45 s | 2.2 |

In stereo presets, "line" is one slot (two picture lines in `lines` mode).

### Bandwidth vs resolution

An audio channel is tiny compared to video. Broadcast video needs about 4 MHz;
a cassette gives you maybe 10–15 kHz, and only the 1–6 kHz part is
dependable. You get about one pixel per carrier cycle or so. Rough budget:

```
seconds per frame ≈ t_vsync + H * (t_hsync + t_porch + W / pixel_rate)
```

A stereo `lines` format halves the `H` in that formula. A stereo `chroma` format
sends colour in the time of the grey line.

- Doubling width **or** height roughly doubles the time per frame. Doubling
  both quadruples it.
- A higher `pixel_rate` makes frames faster but blurrier. FM can't resolve
  changes much faster than the carrier, and tape smears high frequencies.
  About `pixel_rate ≤ f_black + f_white` is a sane ceiling.
- A wider `f_black..f_white` gives better contrast and noise immunity, but
  needs more bandwidth. On tape, keep `f_white` under about 5 kHz.
- Lower sync frequencies survive tape well. Keep a clear gap between
  `f_hsync` and `f_black`, or noise on black areas will trigger false syncs.

## Developing the web app

The web app lives in `web/` (Vite + TypeScript). Its signal core is the Rust
crate in `wasm/`, built with [wasm-pack](https://github.com/drager/wasm-pack).
You need Rust (with `rustup target add wasm32-unknown-unknown`), wasm-pack
and Node 20+.

```bash
cd web
npm install
npm run dev        # builds the wasm core, then starts a dev server
npm test           # Vitest, running the real wasm in Node
npm run build      # static site in web/dist/
```

Parity with the Python reference:

```bash
python scripts/make_golden.py                 # fixtures from the Python implementation
cargo test --manifest-path wasm/Cargo.toml    # Rust round-trip + golden tests
```

The golden tests decode the same audio with both implementations and require
identical frame counts and sync statistics, plus frames within 40 dB PSNR. In
practice the frames come out bit-for-bit identical. The tape simulator uses a
different random number generator, so for it the tests only check behaviour.

On every push to `main`, `.github/workflows/pages.yml` deploys `web/dist` to
GitHub Pages. To turn this on once: *Settings → Pages → Source: GitHub
Actions*.

## Layout

```
src/video_melt/core/    pure-numpy signal core (config, encode, decode, color): the reference implementation
src/video_melt/io.py    OpenCV video / webcam / soundfile I/O
src/video_melt/cli.py   `video-melt` console script
src/video_melt/live.py  experimental sounddevice live modes
src/video_melt/tapesim.py  tape degradation model (used by the example and tests)
examples/tape_sim.py    degrade a WAV like a worn cassette
tests/                  round-trip, degradation, CLI, core-purity tests
scripts/make_golden.py  golden fixtures from the Python core for the Rust port
wasm/                   Rust port of the signal core + tape sim, compiled to WebAssembly
web/                    browser app: Vite + TypeScript, WebGL display, AudioWorklet live I/O
```

## Ideas / next steps

- ~~Colour~~ Done: YUV line-sequential (`--color yuv`).
- ~~Stereo~~ Done: `--stereo lines` (2× frame rate) and `--stereo chroma` (luma and chroma on separate channels).
  Still open: a pilot or sync tone on one channel instead of shared sync.
- Interlacing, or sending only changed lines (conditional replenishment), for more fps.
- A digital-modem mode carrying real compressed video, for codec-style datamosh.
- ~~A browser port: AudioWorklet encoder/decoder plus a WebGL display.~~ Done: see the web app.
- Live tape simulation in the web app's loopback path.

## License

GPL-3.0. See [LICENSE](LICENSE).
