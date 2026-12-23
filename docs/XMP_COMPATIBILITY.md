# XMP compatibility (Lightroom / ACR / Bridge / other editors)

Audit date: December 2026. **Scope:** schema-level. This machine has no
Lightroom, Bridge or ACR install and no Adobe-written sidecars, so everything
below was checked against the published `crs:` / `xmp:` schema and synthetic
Adobe-style sidecars (`testplan/auto/t_xmp_adobe_interop.py`), not by opening
files in Lightroom. A real Lightroom round-trip is the one check still owed.

## What is compatible

| Area | Status |
|---|---|
| Star rating `xmp:Rating` 0–5 | Read and written; shared with Lightroom, Bridge, Capture One, Photo Mechanic, digiKam, darktable. |
| Colour label `xmp:Label` | Written as Lightroom's label names (`Red`, `Yellow`, `Green`, `Blue`, `Purple`). |
| Keywords `dc:subject` | `rdf:Bag`, as Lightroom/Bridge write it. |
| Basic tone (PV2012 names) | `Exposure2012`, `Contrast2012`, `Highlights2012`, `Shadows2012`, `Whites2012`, `Blacks2012`, `Clarity2012`, `Dehaze`, `Vibrance`, `Saturation` use Adobe's names and units. |
| HSL | `Hue/Saturation/LuminanceAdjustment{Red…Magenta}`: Adobe names. |
| Color Grading | `SplitToning*` and `ColorGrade*`: Adobe names. |
| Texture, grain | `Texture`, `GrainAmount/Size/Frequency`: Adobe names. |
| Tone curves | `ToneCurvePV2012[Red/Green/Blue]` as `rdf:Seq` of `"x, y"` (0–255): Adobe format. |
| Vignette, perspective, defringe | `PostCropVignetteAmount/Midpoint`, `PerspectiveVertical/Horizontal`, `DefringePurple/GreenAmount`: Adobe names. |
| Unknown content | Writes replace only RAWviewer-owned fields; Lightroom masks, looks, grain and history are preserved. |

## Bugs fixed in this audit

1. **Lightroom crops cut every photo.** Adobe stores crop **edge coordinates**
   (`CropRight="1" CropBottom="1"` = no crop) gated by `crs:HasCrop`;
   RAWviewer works in per-edge **insets**. Lightroom writes `CropRight="1"
   CropBottom="1"` in nearly every sidecar, which was read as a 100 % inset,
   clamped to 45 %: every Lightroom-edited photo opened with its right and
   bottom 45 % cut off. Now:
   - Sidecars carrying `crs:HasCrop` (Adobe) or `rv:RVCropFormat="2"` (pre-3.2: `crs:`)
     (RAWviewer ≥ 3.2) are read as coordinates; `HasCrop="False"` means no
     crop or straighten.
   - Sidecars with neither (written by older RAWviewer) keep the inset
     meaning, so existing edits don't change.
   - RAWviewer now writes coordinates plus `RVCropFormat="2"`, and
     `HasCrop="True"` for axis-aligned crops (exact in Lightroom). With
     straighten/keystone, RAWviewer's auto-inscribed frame differs from
     Adobe's, so `HasCrop` is left off and Lightroom shows the uncropped frame
     rather than a wrong crop.
2. **White balance.** RAWviewer wrote `Temperature`/`Tint` without
   `crs:WhiteBalance`; Adobe treats a missing value as *As Shot* and ignores
   them. It now writes `WhiteBalance="Custom"`. When reading,
   `WhiteBalance="As Shot"/"Auto"` drops Adobe's computed Temperature/Tint, so
   the photo isn't shifted against RAWviewer's own as-shot reference.
3. **Name aliases.** `LuminanceNoiseReduction` ↔ Adobe `LuminanceSmoothing`
   and `LensCorrectionEnabled` ↔ `LensProfileEnable` are now read from
   Lightroom sidecars and written alongside RAWviewer's names.
4. **`HasSettings="True"`** is written (Adobe's marker for "has develop
   settings"); `ToneCurveName2012` is `Custom` when a point curve is written
   (was always `Linear`).
5. **Rejects survived badly.** A Bridge reject is `xmp:Rating="-1"`
   (Lightroom's pick/reject flags live in its catalog, not in XMP).
   RAWviewer has no reject state (reads it as 0), and resetting a photo's
   edits deleted the attribute, silently un-rejecting it. The attribute is
   now left untouched.
6. **Camera Match round-trip** (new in 3.2): the default value is now always
   written, otherwise a new edit reloaded with Camera Match off.
7. **Windows:** sidecar writes retry the transient sharing violation that
   occurs while Lightroom, the indexer, antivirus or cloud sync has the file
   open (`_replace_with_retry`).

## Compatibility break to know: older RAWviewer reading 3.2 sidecars

RAWviewer ≤ 3.1 (and the older Lite build) reads crop keys as insets. A crop
saved by 3.2 is written as Adobe coordinates (e.g. `CropRight="0.9"`), so an
older RAWviewer opening it would show a 45 % crop (its maximum) on the right
and bottom. This only affects photos that were cropped in 3.2. Alternative if
that matters: keep writing insets under RAWviewer's own key names and write
the Adobe coordinates only alongside `HasCrop`.

## Open decision: sidecar file name for RAW files

New sidecars are created as **`IMG_0001.CR3.xmp`** (darktable/digiKam style).
**Lightroom, Bridge/ACR, Capture One and Photo Mechanic only read
`IMG_0001.xmp`** (extension replaced) for RAW files, so ratings, labels and
edits made in RAWviewer are currently invisible to them, unless a stem
sidecar already existed (RAWviewer prefers it when present). RAWviewer
already reads both names, moves both on auto-sort, and the folder watcher
matches both.

Options:

- **A. Stem `.xmp` for new RAW sidecars** (recommended). Interop with Adobe,
  Capture One and Photo Mechanic out of the box. Risk: two RAWs with the same
  stem in one folder (e.g. `IMG.CR3` + `IMG.DNG`) would share a sidecar; fall
  back to `IMG.CR3.xmp` in that case. Existing `*.CR3.xmp` files are kept
  (still preferred when present). Optionally a one-off "rename sidecars for
  Lightroom" command.
- **B. Keep `IMG.CR3.xmp`**, add a setting "Lightroom-compatible sidecar
  names". No behaviour change by default.
- **C. Write both.** Maximum compatibility, but two files can diverge when
  another app edits one of them; not recommended.

Non-RAW files (JPEG/TIFF/HEIC/PNG): Adobe ignores sidecars for these and reads
XMP embedded in the file. RAWviewer embeds XMP only on export, so
non-destructive edits on JPEGs stay RAWviewer-only.

## RAWviewer-only keys: the `rv:` namespace (since 3.2)

`CameraMatch`, `DodgeBurnStrength`, `DodgeBurnMask`, `SpotHealMask`,
`RVMaskLayers`, `CreativeLUTName/Amount/WorkingSpace`, `DenoiseMethod`,
`DenoiseDetail`, `AnamorphicRatio`, `Distortion`, `RVCropFormat`,
`RVTemperatureFormat`, `PointColor1…4*`, `FilmNegative` / `FilmNegDense*` /
`FilmNegClear*`, `Versions` (named edits, as JSON), and
RAWviewer's own names `LuminanceNoiseReduction` / `LensCorrectionEnabled`
(their Adobe aliases `LuminanceSmoothing` / `LensProfileEnable` stay in
`crs:`) are written under `xmlns:rv="https://rawviewer.app/ns/1.0/"`, so they
can never clash with a current or future Adobe `crs:` name.

- **Reading:** both `rv:` and the pre-3.2 `crs:` location are read; `rv:`
  wins if both exist. The next save moves the keys to `rv:` and leaves no
  `crs:` copy (`t_xmp_adobe_interop.py`).
- **Lightroom saving metadata** rewrites its own `crs:` set. Whether it keeps
  an unknown `rv:` namespace has not been checked; if it drops it, those
  RAWviewer-only settings are lost, as they were with `crs:`. Standard `crs:`
  sliders, crop and tone curves survive either way.
- **Older RAWviewer builds (3.1 and earlier)** only read these keys from
  `crs:`. A sidecar saved by 3.2 and opened in 3.1 loses them there (Camera
  Match then reads as off). Going back is not supported.

## Semantic differences to know

- **Sharpening / NR defaults.** Lightroom writes its RAW defaults
  (`Sharpness="40"`, `ColorNoiseReduction="25"`) into every sidecar;
  RAWviewer applies those values with its own algorithms, which are similar in
  spirit but not identical.
- **Distortion.** RAWviewer's `Distortion` is not mapped to Adobe's
  `LensManualDistortionAmount` (sign convention unverified).
- **Process version.** RAWviewer writes `ProcessVersion="11.0"` (Adobe PV5);
  Lightroom opens such files in PV5 and offers an update to PV6.
- **Masks.** Lightroom's `crs:MaskGroupBasedCorrections` (AI subject/sky,
  brush, gradient masks) are preserved but not rendered by RAWviewer;
  RAWviewer's masks (`RVMaskLayers`) are not visible to Lightroom.
- **Profiles / looks.** `crs:CameraProfile` / `crs:Look` are preserved, not
  applied.
- **Straighten sign.** `CropAngle` sign convention against Lightroom is
  unverified.

## Other applications

| App | Reads RAWviewer sidecar? | Notes |
|---|---|---|
| darktable | Rating/label/keywords from `IMG.CR3.xmp` collide with darktable's *own* sidecar format at the same name; darktable rewrites it with its history (RAWviewer's `crs:` keys preserved only if darktable keeps unknown XMP). | Prefer option A (stem name) to avoid sharing darktable's file. |
| digiKam | Rating/label/keywords (both names, configurable). | |
| Capture One | Rating/label/keywords from `IMG.xmp` only. | Develop settings are proprietary (`.cos`). |
| Photo Mechanic | Rating/label/keywords from `IMG.xmp`. | Fast culling partner if A is adopted. |
| ON1 / DxO | Rating/keywords from `IMG.xmp`; edits proprietary. | |
