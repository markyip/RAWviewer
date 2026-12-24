# RAWviewer 3.2 — performance and Rust migration review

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

A trial of the remaining guided-filter, edge and chroma steps cut a typical settled redraw from 291 to 243 ms and did nothing for dragging. Not done.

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
OpenCV's box blurs inside the guided filters, which are native already.
