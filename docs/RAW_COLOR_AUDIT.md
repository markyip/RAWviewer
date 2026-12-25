# RAW colour rendering audit: viewer vs Adjust (v4.0.0, Dec 2026)

Tool: `scripts/test/raw_color_render_audit.py`. Regression test:
`testplan/auto/t_raw_color_before_after.py`, which uses one file per camera
model and runs in `run_all.sh`.

For each file the audit compares three renders at about 768 px:

- **view**: the RAW-mode viewer render (the LibRaw display decode).
- **neutral**: the Adjust panel with default sliders and As Shot white balance.
- **camera**: the embedded JPEG. This is what Preview mode, the default, shows.

It also checks hue drift under Exposure +0.7. ΔE is CIE76, measured on
pixels the viewer does not clip.

## Results (LibRaw 0.23.0 snapshot b29395f4, rawpy 0.28.0)

| Body | view → Adjust ΔE med/p95 | Hue drift (+0.7 EV) | Adjust vs camera JPEG: mean L* ratio, Δa / Δb |
|---|---|---|---|
| Canon EOS R, R1, R5, R5 II, R6, R6 II, **R6 III**, R7 | 0.0 / ≤0.3 | 0.5–1.2° | 0.40–0.66, all within ±4 |
| Nikon **Z8, Z9, Z6III, Z50II (HE/HE\*)** | 0.0 / 0.0 | 0.0–1.1° | 0.39–0.59, see note |
| Nikon Z5, Z5II, Z6, Z6II, Z7, Z7II, Zf, Zfc, Z30, Z50, D780, D850 | 0.0 / ≤0.3 | 0.4–1.6° | 0.37–0.65 |
| Sony A7 IV | 0.0 / ≤0.5 | ≤1.2° | 0.43–0.64 |
| Pixel 9 Pro XL DNG | **0.0 / 0.0 (was L ×0.59)** | 1.1° | no embedded JPEG |
| Fujifilm X-Trans | **not tested: no sample files on this machine** | | |

## Fixed in this pass

1. **Nikon HE / HE\* NEF would not open.** This affected the Z8, Z6III and
   Z50II, and Z9 files shot in HE. The pinned LibRaw (`7a212a01`) had no HE
   decoder.
   - `third_party/LibRaw` and `scripts/libraw/PIN.txt` now point at master
     `b29395f4`, which adds `src/decoders/nikonhe.cpp`. This also brings the
     Z5II colour-matrix update and the 0.23 CR3 fixes.
   - Two bugs in `scripts/libraw/build_libraw_openmp.sh` meant this upgrade
     could never succeed:
     - It wrote no `libraw_r.pc`, so rawpy's source build could not find LibRaw.
     - pip's `--force-reinstall` deleted the staged OpenMP dylib, so rawpy
       could not import afterwards.
   - The fallback path then left an ABI-mismatched `_rawpy.so`. All three are
     fixed, and rawpy is now 0.28.0 built against LibRaw 0.23.
   - HE renders were checked visually against the camera JPEG and are correct.
     The Z50II's large Δb is the purple cabin light in that frame.
2. **DNGs without reported WB multipliers opened about 0.75 EV dark in Adjust.**
   This affects Pixel phone DNGs, which use AsShotWhiteXY and have no
   AsShotNeutral.
   - rawpy reports `camera_whitebalance == [0, 1, 0, 0]`, so the brightness
     restore after Reconstruct used a gain of 1.0.
   - `raw_tone_recovery.measure_reconstruct_browse_gain` now measures the gain
     from one extra clipped decode, only for such files.

## By design, not a bug

- **Blown highlights.** The viewer clips each channel; Adjust reconstructs
  them so the Highlights slider has headroom. On an over-exposed R5 frame, 8%
  of pixels differed for this reason. They are excluded from the ΔE stats.

## Open decision: the Preview → Adjust "jump"

In the default Preview mode the viewer shows the camera's JPEG. When Adjust
opens, it switches to the scene-referred LibRaw render.

- On every body tested that is **about 0.7–1.4 EV darker and flatter**: mean
  L\* ratio 0.37–0.66.
- The colour itself is close: mean Δa/Δb within ±4 on most bodies.
- The gap is the camera's tone curve and picture style, which LibRaw does not
  apply. RAW mode does not jump, because it is already the LibRaw look.

How other editors handle this:

- Lightroom and Capture One apply a base profile plus a default tone curve.
- RawTherapee offers "Auto-Matched Tone Curve", which fits a curve to the
  embedded JPEG.

Options:

1. **Camera-matched base curve (recommended).** For each file, fit a
   monotone luminance curve (and optionally an exposure offset) from the RAW
   render to the embedded JPEG, using histogram matching on a downsample of
   about 256 px.
   - Apply it as a default "Camera Match" profile at the display stage, so
     sliders still operate on scene-linear data.
   - Store the curve in the XMP as `crs:ToneCurvePV2012` so Lightroom sees
     the same starting point.
2. **Fixed default curve** in the style of Adobe Standard. This is cheaper but
   matches no particular camera.
3. **Leave as is**, and show an "Editing RAW data" hint when Adjust opens in
   Preview mode.

## X-Trans (Fujifilm RAF)

Tested on 15 RAFs from raw.pixls.us (CC0), downloaded to
`/Volumes/Development/Development/XTrans_Sample`, one folder per body:

- X-Pro1 (X-Trans I), X-T1 (II), X-T2 (III), X-T4 (IV), X-H2S (V, stacked
  26 MP) and X-T5 / X100VI (V, 40 MP).
- Uncompressed, lossless-compressed and lossy-compressed variants.

Results:

| Check | Result |
|---|---|
| LibRaw 0.23 opens all 15, 6×6 X-Trans CFA | ✅ (`fast_raw_decode` declines X-Trans by design, so LibRaw does the work) |
| Display decode, full / half | 0.26–0.41 s / 0.06–0.10 s for 16–26 MP; 1.0 s / 0.5 s for 40 MP (X-H2S compressed: 0.77 / 0.36 s) |
| Demosaic artefacts (100 % crop, solar-panel grid) | none visible: no maze patterns, no false colour |
| Entering Adjust keeps the picture (p95 ΔE) | 0.4–1.5 ✅ |
| Hue drift under +0.7 EV | 0.5–1.2° ✅ |
| Metadata (model, date, ISO, lens, orientation via pyexiv2) | ✅ all 15; X100VI portrait reports orientation 8 |
| Uncorrected render vs Fuji JPEG | L ratio 0.39–0.71, ΔE 19–35 (same "darker and flatter" gap as other brands) |
| **Camera Match on** vs Fuji JPEG | **L ratio 0.95–1.00, ΔE 3–8**, colour cast within ±3.3 |

**Bug found and fixed:** the lock-free embedded-preview reader returned
nothing for every RAF. RAF is not TIFF at offset 0, so the TIFF-IFD parse
missed it, and every RAF thumbnail fell back to LibRaw under
`_rawpy_global_lock`, which serialises gallery decodes.
- `_extract_raf_embedded_jpeg` now reads the RAF header pointer (offset 84:
  JPEG offset and length), and `.raf` joins the byte-scan-first formats.
- Output and orientation match the LibRaw path on all 15 files, including the
  portrait X100VI frames.

Regression test: `testplan/auto/t_xtrans_raf.py` (skips without the samples;
point `RAWVIEWER_XTRANS_SAMPLES` at another folder).
