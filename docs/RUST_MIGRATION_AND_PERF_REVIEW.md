# RAWviewer 3.2 — performance and Rust migration review

20 December 2026 · `main` at `a7aafb2` plus local changes. The implementation update below supersedes the original recommendations and measurements that follow.

## Implementation update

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

Same synthetic inputs as below, alternating Rust off/on over seven warmed trials per mode. Maximum absolute difference was zero for these inputs. A separate 256×6000 float32 RGB accumulation benchmark (11 warmed trials) fell from 7.16 to 2.79 ms. The implemented 8k hash loop measured 27.8 ms. Three simultaneous Canon CR3 requests returned the same unpacked object. These measurements do not establish end-to-end UI or export speedups.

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
| Focus heat map, 6 MP / 24 MP photo (no caller in the app) | 438 / 1347 ms | 151 / 231 ms | 2.9× / 5.8× |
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
| Live-drag `preview_lite` | 506 ms | 167 ms | 120 ms | 127 ms | Local arm64 measurements, medians of warmed runs alternating Rust off and on, random float32 or uint8 images from `default_rng`. The heat map's cost was mostly the full-resolution jet overlay (278 ms of 477 ms at 6 MP), not the focus measures. `src/focus_heatmap.py` has no caller anywhere in the app, so its port only matters if the module is wired up again. A probe that built inputs the way the app does (render, histogram widget from a padded QImage, `to_display_rgb` range masks, Smart Refine with a depth map at another size and an RGBA guide, Edge Snap with float64 alpha) took the Rust path in every call to the other 13 wrappers, with no fallbacks.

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

## Original review (before implementation)

**Fix duplicate grouping before making scans faster.** Then use NumPy's native population count (20× faster for the isolated 8,000-hash comparison). For RAW navigation, prioritize avoiding repeated unpack work. For Rust, prototype the full-quality chroma blend first; it will not speed up slider drag, which skips that stage.

## Findings in priority order

| Priority | Finding | First change | Evidence |
|---|---|---|---|
| High | Distinct burst frames can appear as the same picture | Preserve subsecond constraints across group merges | Reproduced |
| High | Duplicate comparison expands each hash into eight byte lookups | Use `np.bitwise_count` | A/B measured |
| High | RAW unpack costs more than the subsequent pixel work | Trace repeated unpack per file generation; share eligible results | Stage timings; reuse opportunity unquantified |
| High | Replacing a display conversion can synchronously wait up to 500 ms | Retire stale work asynchronously with bounded concurrency | Code path; not an observed stall |
| High for large bursts | Aligned frames coexist with full-resolution inputs | Drop unused reference copy, then bound retained frames | Allocation analysis |
| Medium | Full-quality tone processing repeatedly materializes RGB intermediates | Prototype fused Rust chroma blend | Profiled; no port timed |
| Medium | OCR-only queries retrieve embeddings; disk cache does per-item I/O | Narrow SQL and batch writes | Code inspection |

## Measurements

Local macOS arm64, Pixi Python 3.12.16, NumPy 2.5.5, OpenCV 5.1.0. Wall-clock medians of seven single calls after warm-up. These are component timings, not UI latency, cold disk tests, or Windows results. The local native library loaded from `src/_native`; no rebuild. The default golden CR3 was absent, so these are independent measurements, not a comparison to the stored regression baseline.

### RAW navigation and decode

| Operation | Native core enabled | `RAWVIEWER_RUST_CORE=0` |
|---|---:|---:|
| Canon `6J8A0376.CR3`, `unpack_raw` | 203.4 ms | — |
| `decode_half_from_unpacked`, 3492×2330 | 19.6 ms | 24.5 ms |
| `finish_full_decode`, 6984×4660 | 39.3 ms | 75.5 ms |
| Embedded JPEG → 1280 px, same Canon | 14.8 ms | — |
| Embedded JPEG → 1280 px, Fuji X100VI `DSCF0075.RAF` | 69.0 ms | — |

Reproduce with `PYTHONPATH=src .pixi/envs/default/bin/python`, `timeit.repeat(fn, number=1, repeat=7)` and separate processes for the Rust flag. Reuse one `UnpackedRaw` for the half and full tests. Time `enhanced_raw_processor._extract_embedded_jpeg_by_scan_impl(path, 1280)` to bypass the outer result cache; repeat calls to the public wrapper were under 0.1 ms here. Filesystem caches remained warm. The Fuji measurement is preview only, not Bayer decode.

`src/fast_raw_decode.py:761–790,1028–1072,1142–1156`: the native core already helps, particularly full decode (~1.9× for that stage). In a serial unpack + full decode, unpack accounts for ~84% of the two medians. Even eliminating the entire 39 ms stage would save only ~16% of that sum. This does not measure time to first paint.

- Count `unpack_raw` starts, lock wait, cache hits and discarded completions per path/size/mtime_ns across fit → zoom → Adjust. Preserve the existing unsupported-file cache and preview coalescing. If concurrent requests still unpack the same file, share one in-flight result and retain only a byte-budgeted set of immutable sensor buffers. Do not share mutable rawpy handles or mix preview and edit color transforms.
- Keep embedded previews ahead of speculative full decodes. For RAF, split byte extraction, JPEG decode, orientation and resize before optimizing the parser. One slower sample does not establish a format-wide bottleneck.
- `src/main.py:22659–22661,23373–23391,23668`: converter cancellation calls `wait(500)`; legacy processor cleanup can additionally call `wait(100)` at `22335`. These are conditional timeout limits. On interactive replacement, disconnect, cancel, retain until `finished`, and validate the generation **and** path before painting queued results. Coalesce pending requests so rapid keys cannot accumulate unlimited native workers. Keep shutdown joins separate. Test A → B → A, rotation during decode and close during conversion.

### Duplicate finder: correctness and scaling

`src/duplicate_finder.py:309–332,445–465`: `_different_moments` compares known subseconds, but union-find stores only whole seconds. With identical mocked pHashes, aspect ratios and luma signatures, no byte-identical groups, and times A=`00:00:00.100`, B=unknown, C=`00:00:00.200` on the same date, the direct A/C check returned true for different moments. The actual grouping returned **one visual group [A, B, C] with score 1.0**. A stripped export bridges two distinct burst exposures. This is a review/selection risk, not an observed deletion.

Store the most precise compatible timestamp per component. Missing fields must not erase known information; reject conflicting known seconds or fractional seconds on every union. Normalize equivalent fractions (`.1` and `.100`). Test all input orders, a seconds-only bridge and an unrelated image. Scope `_capture_time` caching to a scan or key it by file identity; a path-only LRU also retains stale timestamps and failed reads after a file changes.

`src/duplicate_finder.py:338–340,430–439`: replace the byte lookup and row sum with `np.bitwise_count(h[i+1:] ^ h[i])`. NumPy ≥2.5 is already required by `pixi.toml`. Output becomes uint8, sufficient for 0–64; retain conversion to Python int for stored distances.

| Hashes | Existing | NumPy bit count | Speedup |
|---:|---:|---:|---:|
| 2,000 | 40.5 ms | 4.5 ms | 9.1× |
| 4,000 | 150.2 ms | 10.3 ms | 14.6× |
| 8,000 | 556.2 ms | 27.8 ms | 20.0× |

Reproduction: one `np.random.default_rng(42)` generating successive `uint64` vectors with `integers(0, 2**64, n, dtype=np.uint64)`. Set the last two entries to the first and its complement. Compared every distance row for equality, then timed `sum(np.count_nonzero(op(v,i) <= 6) for i in range(n-1))`. All rows matched. Excludes image I/O, DCT, MAD, EXIF and grouping. Both paths remain quadratic.

`src/duplicate_finder.py:503–534`: the embedding pass computes both triangles, then ignores one and skips already grouped photos. Filter grouped paths before stacking, compute only upper block pairs, and keep maximum similarity per union root instead of every edge in `best_s`. Preserve cross-block matches and RAW/JPEG exclusions. At 100k photos the current 512×100k float32 result alone is ~195 MiB; a 512² tile is 1 MiB. Benchmark tile sizes against BLAS throughput. Dense visual matches also grow `same_edges` quadratically; preserve closest-first ordering if spilling sorted runs. Check cancellation inside dense batches.

### Adjust and export

`src/raw_pv2012.py:461–636`, isolated `apply_pv2012_tone_rgb` on scene-linear synthetic RGB:

| Dimensions | `preview_lite=True` | `settle_fast=True` | Full quality |
|---|---:|---:|---:|
| 1280×853 | 50.3 ms | 54.8 ms | 123.7 ms |
| 2048×1365 | 107.3 ms | 141.6 ms | 286.5 ms |

One seeded generator (`default_rng(42)`), smaller image first, `random((h,w,3), dtype=np.float32)**3`. Shadows2012=55, Highlights2012=−40, Contrast2012=20, Blacks2012=10. No external shadow mask or stage cache. This intentionally exercises two lift paths; neutral edits will differ.

A separate 283 ms `cProfile` sample at 2048 px attributed 136 ms inclusive (77 ms self) to two `_damp_chroma_after_lift` calls, 58 ms to regional exposure and 49 ms to nine guided filters. Times overlap; do not add them. Halving the entire damping stage would save ~68 ms in this example, **not** a prediction for a blend-only kernel. Neither lite nor fast settle runs this damping.

## Rust roadmap

The working tree already exposes Bayer scale/half decode, gamma, sensor histogram, dither and BT.709 encoding, focus peaking, sharpness, cube/RGB LUTs, vignette, HSL and saturation/vibrance in `rust/rawviewer_core/src/lib.rs` and `src/rawviewer_core_bridge.py`. Extend this ABI selectively.

1. **Full-quality chroma blend** (`raw_pv2012.py:285–310`). Keep OpenCV resize and guided filters. First time the final expression separately. Fuse damping strength, mask multiplication and `luma + chroma_lf + (chroma - chroma_lf) * damp` into one pass over contiguous buffers. Reuse dead chroma storage only when ownership is proven. Compare with NumPy `out=` scratch reuse. Do not collapse the two damping calls: they operate on different luminance states.
2. **Interactive tone ratio** (`raw_pv2012.py:582–609`). For drag latency, fuse epsilon division, lower bound, tanh knee, dark anchor and RGB multiply. Preserve the uncurved denominator, return the ratio when full quality needs it, and keep spatial filters outside. Benchmark lite separately; if regional gain dominates, profile its mask and gain application next.
3. **Noise-stack band accumulation** (`noise_stacking.py:447–480`). After memory fixes below, consider fusing half-to-float conversion, NaN validity, reference substitution and luminance; separately fuse weighted RGB accumulation after the spatial weights are known. Keep DIS, warp, box filtering and erosion in OpenCV. Validate invalid borders, motion rejection, band seams and mean frame count.
4. **Defer** Rust rewrites of Qt scheduling, SQLite, JPEG/LibRaw, ONNX inference, BLAS cosine products and pHash DCT. These are mainly orchestration or already native. Consider batched Rust XOR/popcount only if the NumPy replacement still dominates real scans; never cross the ABI once per pair.

Use optional symbols, explicit element counts, checked shapes and buffer lengths, caller-owned outputs and the existing Python fallback. Avoid hidden contiguous copies and nested thread pools inside band workers. Test Rust on/off on macOS arm64 and Windows x64, odd widths, strided crops, blacks, clipped highlights, HDR values and extreme sliders. Compare float error and rendered output against the reference; require exact discrete results. Suggested acceptance gate: ≥10% median improvement in the affected real workflow, no material p95 or peak-memory regression, and parity tests passing. No new kernel has been implemented or timed.

## Memory, gallery and search

- **Stacking** (`src/noise_stacking.py:372–425,442–480`): `aligned[0]` is a float16 reference copy never read as pixels; both loops use `aligned[1:]` and seed from float32 `ref`. Store only non-reference frames and adjust counts and rejection checks. At 45 MP this saves 270 MB decimal. Eight RGB float32 inputs plus eight aligned float16 buffers alone represent 6.48 GB before output, flow, dark correction or scratch. This is arithmetic, not measured RSS. Budget before decoding; for large bursts spool accepted frames to temporary band-readable storage with cleanup on cancel/error. Avoid full-list dark-subtracted copies where possible.
- **Gallery/cache** (`src/image_cache.py:1609–1681,2659–2712,2814–2864`): tier fallback can repeat source stats, and each `put` commits individually. Share a validated stat snapshot within one lookup, batch commits with a short flush deadline, and measure on removable storage. Direct writes to the final cache filename outside the lock can expose partial JPEGs. Publish complete temporary files atomically and serialize same-key updates; failed writes must not remove a newer valid entry. Test concurrent read/write and replacement at the same path.
- **OCR** (`src/semantic_search.py:5992–6006,6432–6540`): OCR-only lookup pulls embedding BLOBs into `found_map` and sorts identical 0.5 scores. Use a narrow projection preserving model preference, moved-file recovery and caller order. Score text once per candidate with prepared query terms; hydrate display metadata only for selected hits. Avoid changing multilingual substring behavior. Compare 10k/100k queries with and without embeddings.

## Verification and next measurements

`testplan/auto/t_duplicate_finder.py` and `testplan/auto/t_rust_edit_kernels.py` passed locally. The new subsecond bridge reproduction is outside those tests. No full-suite, Windows, live GUI, GPU, cold-storage or peak-RSS run was performed for this review.

Before landing changes, record first preview, sharp replacement, slider event → paint, settle and export separately. Use 30+ interactions per scenario, median and p95, dropped stale results, peak RSS and cache hit rate. Compare cold and warm runs on the same mixed RAW/JPEG folder and separately on a memory card. Include real 24/45 MP images, a dense burst and a stripped export. `testplan/auto/t_perf_baseline.py` uses best-of-three (two for sidecar), which can hide stalls; retain it for continuity and add distribution reporting without silently resetting baselines.
