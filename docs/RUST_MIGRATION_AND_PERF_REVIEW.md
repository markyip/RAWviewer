# RAWviewer 4.0 — performance and Rust migration review

December 2026. What was moved to Rust or otherwise sped up, in order, with measurements. Rebuild the library with
`scripts/build_rust_core.sh` (Windows: `scripts/build_rust_core.ps1`) after pulling a change to `rust/`.

## First round: grouping, decode sharing and tone

The local working tree now includes subsecond-aware duplicate grouping, NumPy population count, tiled upper-triangle embedding comparisons, in-flight RAW unpack sharing, file-identity checks and a 384 MiB mosaic stash ceiling. Interactive display replacement no longer waits for converters or the legacy processor's `wait(100)` branch. Two converter slots serve the newest pending request; stale signals are ignored. Disk cache tiers share a source stat per lookup and publish complete JPEGs atomically. OCR-only search omits embedding payloads on normal lookups and prepares terms once.

Three optional Rust kernels handle tone gain, chroma blending and weighted stack accumulation. Older libraries and unsupported buffers fall back to NumPy. The build script now stages the actual Cargo target directory. Noise stacking no longer retains the redundant half-precision reference or a second full burst of corrected frames. Multiple dark frames are reduced in bands.

| Tone pass | NumPy fallback | Rust enabled | Time saved |
|---|---:|---:|---:|
| 1280×853 drag | 39.5 ms | 34.8 ms | 12% |
| 1280×853 settle | 48.6 ms | 44.3 ms | 9% |
| 1280×853 full | 113.5 ms | 91.7 ms | 19% |
| 2048×1365 drag | 104.5 ms | 92.6 ms | 11% |
| 2048×1365 settle | 113.9 ms | 100.5 ms | 12% |
| 2048×1365 full | 310.0 ms | 240.6 ms | 22% |

Synthetic inputs, alternating Rust off/on over seven warmed trials per mode. Maximum absolute difference was zero for these inputs. A separate 256×6000 float32 RGB accumulation benchmark (11 warmed trials) fell from 7.16 to 2.79 ms. The implemented 8k hash loop measured 27.8 ms. Three simultaneous Canon CR3 requests returned the same unpacked object. These measurements do not establish end-to-end UI or export speedups.

### Stability follow-up

- **SQLite:** each JPEG publication has its own filename. Readers can use pending bytes immediately; the previous committed file survives until its replacement commits. Batches normally flush at 32 entries or 250 ms. Failed writes retry four times with exponential backoff; at 64 pending entries new keys are declined. Failed batches can be regenerated. A six-worker test publishing 320 updates to 80 sources left 80 rows and 80 files.
- **LUT chooser:** cancel old requests before the debounce and check their source and color space before painting. Cache keys include file stamps. Render only missing LUTs, selected first, then visible rows.
- **Concurrency:** banded jobs share the existing persistent executor. Rust runs single-worker chunks inline, avoiding a second pool. Overlapping jobs share one OpenCV limit and restore it after the final job, including failures. On this macOS GCD build, `setNumThreads(1)` still reported eight threads; `setNumThreads(0)` reported one.
- **Adjust:** retain up to 192 MiB of full-size stage intermediates and 96 MiB for drag, halving these budgets under warning pressure and quartering them under critical pressure. Budgets exclude source arrays, temporary allocations and UI buffers. Resume from the last usable stage, favor the active adjustment's input, and reuse the Dehaze transmission map across amount changes. The 2048×1365 synthetic multi-adjustment test retained 171 MiB instead of 256 MiB. Warm median times for seven changes were 16.6 ms for Sharpness, 47.7 ms for Vignette and 49.3 ms for Dehaze. Each final render matched a fresh-cache render.
- **Noise stack:** above `RAWVIEWER_NOISE_STACK_SPOOL_MB` (default 512, zero forces, negative disables), aligned frames use disk backing. The merge worker can also spool decoded input frames under memory pressure. Temporary storage is checked before allocation, written in bounded strips and mapped read-only. Forced disk mode passed the merge cancellation and timeout suite.

`testplan/auto/t_perf_followups.py` covers the stale-thumbnail reproductions, retry, thread limits, memory budgets, spooling failures, timestamp bridges, cross-tile matches, concurrent unpack, file replacement, stale display results and native parity. Remaining measurements: interactive p95, peak RSS on real workloads, and Windows behavior. Dense visual duplicate edge storage is still quadratic in the worst case.

### Second Rust migration: depth, regional exposure, masks, denoise and DNG

`rust/rawviewer_core/src/edit_pixels.rs` adds six optional C entry points. The bridge honors the existing thread cap, uses caller-owned outputs and falls back to NumPy/OpenCV when symbols or compatible layouts are unavailable. Rebuild with `bash scripts/build_rust_core.sh`; use `RAWVIEWER_RUST_CORE=0` to compare. `testplan/auto/t_rust_edit_pixels.py` checks both single-thread and parallel paths.

| Component | Fallback | Rust enabled | Speedup |
|---|---:|---:|---:|
| Depth blur, 4 levels | 156.5 ms | 30.4 ms | 5.1× |
| Depth blur, 6 levels | 230.4 ms | 47.4 ms | 4.9× |
| Regional exposure, fast local mask | 55.7 ms | 21.1 ms | 2.6× |
| RGB mask blend only | 23.4 ms | 3.4 ms | 7.0× |
| Chroma NR, preview | 57.3 ms | 34.1 ms | 1.7× |
| Luma NR, preview | 22.0 ms | 10.5 ms | 2.1× |
| DNG headroom and quantization, excluding I/O | 21.8 ms | 9.9 ms | 2.2× |

Local arm64 measurements: five warmed trials per path, alternating order. NumPy `default_rng(42)` generated a 1365×2048 RGB float32 image then a scalar mask, both uniform in [0,1). Blur sigma = mask × 10, adjusted RGB and DNG input = image × 1.3, shadows +55 and highlights −40. OpenCV still generates blur levels and filters the denoise channels. Rust gathers only the two adjacent levels per pixel, blends masks directly from cropped rows, and fuses the noise-reduction conversions with clipping and chroma mixing. Depth, mask, exposure and DNG pixels matched exactly in this run. Maximum denoise difference was 1.91e−6. For a 1280 px Canon CR3 sample, maximum absolute difference after chroma NR, luma NR and regional exposure was below 7e−7 for both bilateral and guided filtering. Timings are for individual operations, not entire edits or exports.

### Third Rust migration: masks, gradients, tone regions, heat map and scopes

`rust/rawviewer_core/src/mask_kernels.rs` adds 17 optional C entry points, loaded by `src/rust_mask_kernels.py` (kept apart from the bridge, which it only borrows the library handle and thread cap from). Each kernel repeats its NumPy expression operation for operation in float32 without fused multiply-add, so on this arm64 Mac the results are bit-identical to the fallback (on x86 or Windows a NumPy SIMD path, `powf` or the einsum summation order may differ in the last bit): `testplan/auto/t_rust_mask_kernels.py` compares 142 cases with `RAWVIEWER_RUST_CORE=1` and `=0` (odd sizes, uint8 and float32, strided views that must take the NumPy path, NaN and signed zero for clip), asserts that every wrapper takes the Rust path on a packed input, and allows a difference only for the brush's cosine (one float32 ulp). OpenCV keeps the box filters inside Edge Snap; Rust fuses the element-wise steps between them.

| Component | Fallback | Rust enabled | Speedup |
|---|---:|---:|---:|
| Linear gradient mask, 24 MP | 40.7 ms | 3.6 ms | 11.4× |
| Radial gradient mask, rotated, 24 MP | 69.8 ms | 6.9 ms | 10.1× |
| Luminance range mask, 6 MP | 18.0 ms | 2.3 ms | 7.8× |
| Color range mask, 6 MP float / uint8 | 79.4 / 87.3 ms | 2.7 / 3.3 ms | 29× / 27× |
| Parametric tone curve, 4 regions, 2.8 MP | 48.0 ms | 7.1 ms | 6.7× |
| Smart Refine depth + color + luma cues, 6 MP | 87.7 ms | 23.0 ms | 3.8× |
| Smart Refine, all cues + Edge Snap, 6 MP | 220.2 ms | 114.3 ms | 1.9× |
| Edge Snap alone, 6 MP | 139.5 ms | 99.0 ms | 1.4× |
| Brush stamp, radius 120, without / with edge assist | 0.48 / 2.34 ms | 0.27 / 2.11 ms | 1.8× / 1.1× |
| Brush falloff stamp, radius 200 / 40 | 1.07 / 0.07 ms | 0.49 / 0.03 ms | 2.2× / 2.3× |
| RGB + luma histogram, 384 px sample | 0.91 ms | 0.16 ms | 5.5× |
| Clipping counts, 384 px sample | 0.27 ms | 0.10 ms | 2.7× |
| Vectorscope, 384 px sample | 0.72 ms | 0.26 ms | 2.7× |
| PV2012 luminance, 2.8 MP | 4.4 ms | 1.0 ms | 4.2× |
| `np.clip` in the render path (10 call sites; 5 more in Smart Refine and Edge Snap) | 32.7 ms | 1.8 ms left in NumPy | — |

Wall clock, 2048×1365, ~30 sliders (no LUT, masks, dodge/burn or depth blur), medians of 9 alternating runs:

| Render | All Rust off | Earlier Rust only | All on | All on, NumPy clip |
|---|---:|---:|---:|---:|
| Full render + display encode | 494 ms | 307 ms | 269 ms | 273 ms |
| Preview render, cold stage cache | 706 ms | 308 ms | 255 ms | 266 ms |
| Live-drag `preview_lite` | 506 ms | 167 ms | 120 ms | 127 ms |

Local arm64 measurements, medians of warmed runs alternating Rust off and on, random float32 or uint8 images from `default_rng`. `src/focus_heatmap.py` was ported too, but nothing in the app calls it. A probe that built inputs the way the app does (render, histogram widget from a padded QImage, `to_display_rgb` range masks, Smart Refine with a depth map at another size and an RGBA guide, Edge Snap with float64 alpha) took the Rust path in every call to the other 13 wrappers, with no fallbacks.

Not ported, and why: Qt painting, SQLite, LibRaw and ONNX Runtime are native libraries already; OpenCV box, bilateral, guided, morphology and resize filters are already SIMD and threaded (they are 58 ms of the remaining 101 ms in Edge Snap); spot heal uses OpenCV inpaint; `apply_mask_layers` and the integer channel-curve path already used Rust; BLAS-backed colour matrices are already native. The brush's edge-assist gate (2.1 ms a stamp) is a flood fill split across OpenCV resize, blur and two percentile calls of 0.1–0.6 ms each, so a Rust rewrite would save under 1 ms a stamp. SCUNet denoise and face analysis are ONNX-inference work with only a pad and a weighted tile add in NumPy around it; not measured. Windows behaviour of the new kernels is written but unverified.

### Fourth Rust migration: Color Grading, Point Color, Grain and Texture

`rust/rawviewer_core/src/effect_kernels.rs` adds four optional C entry points, loaded by `src/rust_mask_kernels.py`; the NumPy versions stay as the fallback. `testplan/auto/t_rust_effect_kernels.py` compares both on odd sizes, values outside [0, 1], NaN, greys, every hue and row bands.

Preview redraw with the effect on, 2560×1708, Apple M1, one Canon CR3, medians alternating the old and new path. Each frame nudges Exposure, so the whole chain runs:

| Effect | NumPy | Rust |
|---|---:|---:|
| Point Color, 1 colour | 188 ms | 38 ms |
| Point Color, 4 colours | 273 ms | 52 ms |
| Color Grading | 92 ms | 35 ms |
| Grain | 88 ms | 37 ms |
| Texture | 66 ms | 44 ms |
| Typical edit plus all four | 408 ms | 126 ms |
| Same, 24 MP export render (no decode or file write) | 2321 ms | 1634 ms |

The largest difference in the encoded picture was 0.02 of one 8-bit level (Point Color). One fix came with it: Texture measured brightness with a kernel that stops at 1.0, unlike its fallback, which matters for pixels Color Grading has pushed above white. The shared Rust HSV helper also gained a guard for a hue that rounds up to exactly 360; the Color Mixer was not affected, since it wraps the hue twice. Not tested on Windows.

The guided-filter and edge steps followed in the sixth migration, below.

### Fifth Rust migration: one work queue, saturation, shrinking and clamping

- **Work queue.** Each thread used to get one equal share of the picture. Threads (at most 8) now take
  smaller pieces from a queue, four per thread, so slow cores no longer hold up the fast ones. The calling thread works too, and a thread that cannot be started is no longer fatal. Pixels are identical.
- **Saturation and Vibrance** without converting to hue and back, which they never needed.
- **`rust/rawviewer_core/src/image_kernels.rs`** adds shrinking (within 6e-7 of OpenCV's `INTER_AREA`) and clamping
  at zero, with OpenCV and NumPy as the fallback. `testplan/auto/t_rust_image_kernels.py` compares them.

Apple M1, 16 GB, one Canon CR3, medians, alternating the old and new version:

| Preview | Before | After |
|---|---:|---:|
| Dragging, many sliders set, 1280 px | 39.0 ms | 22.5 ms |
| Dragging, three sliders set, 1280 px | 15.9 ms | 11.0 ms |
| After release, many sliders, 2560 px | 128.7 ms | 94.2 ms |
| After release, three sliders, 2560 px | 68.0 ms | 58.7 ms |
| Full quality, 2560 px | 319.3 ms | 273.4 ms |

| Kernel | Before | After |
|---|---:|---:|
| Saturation and Vibrance | 19.2 ms | 5.5 ms |
| Shrink | 10.9 ms | 1.1 ms |
| Clamp at zero | 5.6 ms | 1.9 ms |

The work queue alone gave 5–10% on single kernels and 1–3% on whole previews. Finished pictures differ by at most
one 8-bit level, in at most about 1 of 100,000 values. Not tested on Windows. What is left after release is mostly
OpenCV's box blurs inside the guided filters, ported next.

### Sixth Rust migration: blown highlights, edge-preserving blur, colour damping

**Blown highlights (`highlight_kernels.rs`, `src/raw_highlights.py`).** Adjust, export, P-key recovery and the HDR view
decode with LibRaw's highlight rebuild. It was most of the time, up to 1.1 s of 1.35 s: one thread rescans the whole picture up to
64 times. LibRaw now stops before that step and hands over camera colours; Rust looks only at cells beside those just
filled, then applies the colour matrix. Over 186 sample RAWs (Canon, Nikon, Sony, Fujifilm X-Trans) the result is
within 2 steps of 65535 of LibRaw's. DNGs with their own colour matrix, sRAW and monochrome files still use LibRaw's
version, and `RAWVIEWER_FAST_HIGHLIGHTS=0` turns the new one off.

**Blur, edges, damping (`filter_kernels.rs`).** The guided filter of a picture by itself, the Sobel edge weight, the
colour damping after a shadow lift, and a smooth ramp. OpenCV's filters were native already but went over the picture
about ten times; Rust does it in one pass. The damping was NumPy and spent 33 ms a redraw on one subtraction.

**Turning portrait photos** uses OpenCV's `rotate` instead of packing a NumPy view: 314 → 14 ms at 33 MP.

Apple M1, medians or best of three, committed version (0080a39) against this one, many sliders set:

| Job | Before | After |
|---|---:|---:|
| Open for editing, Canon R5 portrait, blown sky | 1513 ms | 338 ms |
| Open for editing, Canon CR3 / Sony ARW portrait / Nikon NEF | 971 / 286 / 722 ms | 201 / 128 / 362 ms |
| Full-size JPEG export, same four files | 5.9 / 3.6 / 3.5 / 2.9 s | 3.7 / 2.5 / 2.7 / 2.2 s |
| Finished preview, 2560 px, many sliders | 305 ms | 178 ms |
| Finished preview, 2560 px, three sliders | 138 ms | 71 ms |

In the 8-bit preview about 1 value in 100,000 differs, by at most 3 levels. Dragging (26 ms) is unchanged. Tests:
`t_rust_filter_kernels.py`, `t_rust_highlight_rebuild.py`, `t_orientation_turns.py`. Not tested on Windows.

Found on the way: LibRaw's half-size X-Trans decode is not repeatable. Its threads race for the same pixel, so fine
detail differs slightly between two openings of one photo. One thread is stable. On Windows its full-size
picture varies too (about 10,000 of 120 million values); ours in `xtrans_kernels.rs` is used where it applies. Not changed.

**Should a whole third-party library be rewritten in Rust?** Not whole. For LibRaw, see the trial below:

- LibRaw's unpacking (90–300 ms) is what is left when opening a photo. It covers hundreds of cameras; FlashRaw, a Rust
  decoder, can be tried with `RAWVIEWER_FLASHRAW=1`.
- OpenCV's bilateral filter and resize, libjpeg-turbo and ONNX Runtime are hand-tuned for each processor already.
- What pays off is replacing single slow calls, found by timing, as above.

### Mask blur without a glow

Blurring the background spread the sharp subject's colour about 40 px into it.
Each blur level now weights every pixel by how blurred it is itself
(`rv_blur_share_f32`, then OpenCV's Gaussian on the smaller copy), so a sharp
subject contributes nothing. Even blurs are unchanged. 11 MP on an M1: preview
57 → 75 ms, export 90 → 121 ms (138 and 235 ms without the Rust step). The
Android and iPad shaders still have the glow.

### Libraries

- **White balance without a decode.** rawpy decodes the whole RAW when asked for the camera's white balance. Opening a
  photo in Adjust only needs the file header, so `rawpy_gil.read_white_balance` asks LibRaw directly: 298 → 7.6 ms on
  average over 367 sample RAWs, with the same numbers.
- **Removed:** qtawesome (the app draws its own icons), pycountry (a table of 249 countries), huggingface_hub, requests
  and tqdm (one resumable download function, `hub_download.py`), natsort (its result was never used).
- **Left out of the Mac app:** the second copy of ONNX Runtime (35 MB) and of Qt's image plugins.
- **OpenCV's video libraries and libheif's HEIC encoder (GPL)** are linked but never used. The Mac build swaps each for
  a few-KB stand-in whose functions do nothing, then drops what only they needed, and strips OpenCV's debug names
  (`build.py`, `_darwin_stub_unused_libraries`). App 259 → 211 MB, zip 105 → 88 MB, no custom build. Reading HEIC is
  unchanged. Linux does the same swap after the package is built (`build.py`): libx265, and OpenCV's `libavcodec`,
  `libavformat`, `libavutil` and `libswscale`. Windows does it after setup installs the pixi environment
  (`src/bootstrap.py`), because the setup exe does not contain pillow-heif or OpenCV. Windows OpenCV has no separate
  FFmpeg libraries; the unused video piece is `opencv_videoio_ffmpeg510_64.dll`. Both keep the file names the loader
  opens. `pi-heif`, the decode-only package, is stuck at 1.4.0 while pillow-heif is at 1.9.0, so it was not used.

### Rust in place of LibRaw (2026-12-25)

LibRaw does two slow things to a RAW: it reads the compressed sensor data, then processes it (black level, white balance,
demosaicing). Both are now Rust for the common cases, with LibRaw behind them. Adjust and export, M1:

| | LibRaw | Rust processing | Rust reading too |
|---|---|---|---|
| Open for editing, Nikon lossless (24 / 45 MP) | 354 / 594 ms | 327 / 542 ms | 43 / 80 ms |
| Full-size decode, Nikon lossless | 612 / 1133 ms | 424 / 744 ms | 147 / 285 ms |
| Open for editing, Sony (uncompressed / compressed) | 120 ms / - | 78 / 122 ms | 50 / 40 ms |
| Open for editing, Nikon lossy (45 MP) | 596 ms | - | 110 ms |
| Full-size decode, Nikon lossy | 1159 ms | - | 394 ms |
| Open for editing, phone DNG (10 / 12 MP) | 659 / 800 ms | - | 27 / 27 ms |
| Full-size decode, phone DNG | 799 / 952 ms | - | 86 / 75 ms |
| Open for editing, Canon CR3 (24 / 45 MP) | 199 / 314 ms | 163 / 277 ms | see "Canon CR3" below |
| Full-size processing, X-Trans (16 / 40 MP) | 1746 / 4846 ms | 450 / 1072 ms | stays on LibRaw |

**Processing: `demosaic_kernels.rs`, called from `src/raw_highlights.py`.**

- Used for 2x2 Bayer `.arw`, `.cr3`, `.nef` and `.dng` when LibRaw would rebuild highlights with AHD or half-size.
  `RAWVIEWER_FAST_DEMOSAIC=0` turns it off.
- Half-size equals LibRaw exactly on 162 photos (Sony A7 IV, 9 Canon and 16 Nikon bodies). Full-size AHD differs in 0.002%
  of pixels (worst photo 0.011%), where two guesses tie. The constants matter: LibRaw's current seven-digit XYZ matrix and
  white; the older dcraw ones give 0.37%.
- `raw.sizes` fields such as `iheight` are only filled in by LibRaw's own `postprocess`. Checking them after the Rust step
  silently made LibRaw do the work again; `t_rust_demosaic.py` now counts `postprocess` calls.

- **X-Trans** (`xtrans_kernels.rs`): Markesteijn's three-pass method, on every core. LibRaw's tiles read what the one
  before wrote; ours do not. All 15 samples (8 bodies) agree: 0.01-0.13% of pixels differ by more than 2 of 65535, at most
  0.0008% by more than 1%. Export and full-size edits only: half-size and the zoom view already use quicker LibRaw methods.
- **Phone DNGs** store the colour of the light, not a white balance LibRaw knows, so LibRaw balances them from the picture.
  `rv_bayer_auto_white` adds up the same blocks. That also replaces the second decode that Adjust needed to measure its
  brightness, and lets the zoom view use the fast path: 292-345 to 29-34 ms.

**Reading: `sensor_decode.rs`, `lossless_jpeg.rs`, `src/sensor_decode.py`.** Our own code, written so that we do not depend on FlashRaw.

- Covers Sony ARW (uncompressed, compressed), Nikon NEF (lossless, 14-bit lossy, 14-bit uncompressed) and DNG with
  lossless JPEG data, in Adjust, export and zooming. `RAWVIEWER_SENSOR_DECODE=0` turns it off.
- **Same samples** as LibRaw on 695 photos (122 ARW, 33 NEF, 540 DNG), and the same levels, pattern, matrix and white
  balance. The DNGs all come from one phone; ten made-up ones with other levels, crops and balances agree too.
- **Left to LibRaw because it would gain little:** it already reads Nikon HE on 7 cores and compressed Fujifilm on 5.5. Measured 2026-12-25 as processor time over elapsed time.
- **Left to LibRaw for want of samples:** Sony's newer lossless ARW, 12-bit lossy NEF, CR2, ORF, RW2 and the rest. They work
  as before.
- **Nikon on every core:** the data is one long run of codes that has to be read from the start. Each core starts at a
  guessed bit instead; the codes fall into step within a few samples, and two parts are joined only where one ends on a
  bit the other also started a sample from. If they never meet, that part is read again from the right place.
- **Damage:** a sample out of range, or bits left over or missing, sends the file to LibRaw. Of 450 deliberately damaged
  files none was decoded wrongly.
- **Levels and matrix come from LibRaw's header** (`rawpy_gil.read_header`, about 1 ms). rawpy decodes the whole photo
  before it gives out `rgb_xyz_matrix`, `raw_pattern`, `white_level`, `black_level_per_channel` or `camera_whitebalance`.
  LibRaw has no function for black and the matrix, so they are read from its memory at a place found, and checked, from
  the numbers around them; any mismatch means LibRaw does the photo.
- Reading alone: Nikon 257-488 to 23-43 ms (FlashRaw 0.7.0: 30-56), Sony compressed 89 to 15 (9), uncompressed 29 to 12 (5).
- Nikon lossy 527 to 46, phone DNG 133-165 to 10-14, Nikon uncompressed 30 to 16.
- Tests: `t_sensor_decode.py`, `t_rust_demosaic.py`, `t_xtrans.py`. Not tested on Windows.

### Windows: reusing memory (2026-12-26)

The same preview took about three times as long on an i5-13600KF as on an M1. The processor was not the reason: Windows takes
every large buffer back when it is freed and hands out the next one as untouched pages. One finished redraw at 2560 px
went through 1.9 GB of them, 456,000 page faults.

- **`buffer_pool.rs`, `src/buffer_pool.py`** (Windows only): freed picture buffers wait for the next request of about
  their size. NumPy uses the list through its own hook for allocators (NEP 49), only inside `pooled_arrays()`, and
  OpenCV's results are NumPy arrays. Rust's large `Vec`s use it as well. At most 1/24 of the memory waits (256 MB to
  1 GB), a quarter of that under memory pressure, nothing when it is critical. It is returned when Adjust closes or
  after 20 s without use. `RAWVIEWER_BUFFER_POOL=0` turns it off, `RAWVIEWER_BUFFER_POOL_MB` sets the limit.
- **`workers.rs`**: on Windows the helper threads wait for the next call instead of being started for each one.
- **`tone_kernels.rs`** and fewer passes, on every system: contrast, black and white point in one step; the tone gain
  on the picture itself; no clipping of what cannot be negative; exposure on all cores.

i5-13600KF, dual-channel DDR4-3200, one Canon CR3, many sliders, medians, alternating old and new:

| Job | Before | After |
|---|---:|---:|
| Dragging, 1280 px | 66 ms | 28 ms |
| After release, 2560 px | 281 ms | 133 ms |
| Finished, 2560 px | 357 ms | 179 ms |
| Open for editing, Canon CR3 / Nikon NEF / Sony ARW / Fujifilm RAF | 306 / 314 / 226 / 427 ms | 276 / 313 / 203 / 434 ms |
| Export after decoding, CR3 / RAF | 3.78 / 3.46 s | 3.19 / 2.87 s |

Finished pictures are the same bytes: 78 pictures from a CR3, an NEF and an RAF (five looks; dragging, after release,
finished, 8 and 16-bit export). For the CR3 also with the library off and with the older library. Peak memory of the
process is about 0.8 GB higher while previews are drawn. Test: `t_perf_buffer_pool.py`.

What is left is memory traffic: this PC can move about 50 GB/s, an M1 about 68, and a redraw is some 25 passes over the
picture. More Rust pays only where it merges passes, as in the next section.

### Canon CR3 and merged passes (2026-12-26)

- **`canon_crx.rs`** reads lossless CR3 files, connected in `src/sensor_decode.py`. One core per colour plane and tile, as
  LibRaw does; a plane cannot be split. The gain is in the loop itself: reading alone 125 to about 70 ms at 45 MP. A plane has to
  end exactly where its header says, or LibRaw does the photo. A flipped bit that still ends there cannot be noticed.
- LibRaw measures the black level of most Canon bodies from covered columns after decoding. `_covered_black` does the same
  with LibRaw's own columns, read from its memory. **Left to LibRaw:** C-RAW, and bodies whose level it reports as zero.
- Same samples as LibRaw in all 54 lossless sample files; levels, balance and matrix equal in the 48 that are used.
- **`rv_detail_step_f32`**: Sharpness, Texture and Clarity in a row leave each other's luminance and work in place,
  35 to 21 ms at 2560 px. **`rv_turn_picture`, `rv_scale_u16_f32`**: turning and scaling the edit base on every core.
- **Threads:** Windows now uses up to 16 instead of 8, 7 to 15% faster previews. AVX2 for the whole library gained 0 to 3%,
  within the noise, and would need a second build or drop old processors: not used.
- **Not kept: 8 export bands instead of 4.** 16 to 18% faster, but a few rows at the seams change by up to 0.0006 of full
  scale (6 bands: 0.012).

i5-13600KF, medians, alternating the replaced steps and the new ones:

| Job | Before | After |
|---|---:|---:|
| Open for editing, CR3 (24 / 45 MP) | 112 / 224 ms | 55 / 131 ms |
| Open for editing, NEF (24 / 45 MP) | 70 / 93 ms | 45 / 60 ms |
| Open for editing, Sony ARW | 143 ms | 83 ms |
| Full-size edit base, CR3 (24 / 45 MP) | 257 / 769 ms | 141 / 413 ms |
| Dragging / after release / finished | 27 / 136 / 174 ms | 22 / 112 / 158 ms |

Export after decoding is unchanged. Finished pictures are the same bytes: 12 each from 4 CR3, 3 NEF, 2 ARW and one RAF (the RAF
from one decode, because of LibRaw's variation). Tests: `t_sensor_decode.py`, `t_rust_merged_steps.py`. Not tested on macOS or Linux.
