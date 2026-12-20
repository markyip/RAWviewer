# Feasibility Study: RAWviewer on Android and iPad

**Status:** Research / decision document
**Date:** 2026-12-20 (desktop at v3.2.0)
**Scope:** Can RAWviewer become an Android and/or iPad application, and which route gives the best result for the effort?

Effort figures are rough week-ranges for one focused developer, not commitments.
They follow the conventions of [FEATURE_FEASIBILITY.md](FEATURE_FEASIBILITY.md).

---

## 1. Summary

| Question | Answer |
|---|---|
| Can the existing PyQt6 app be packaged for Android or iPad? | **No, not in any useful form.** See §3. |
| Is a mobile RAWviewer feasible? | **Yes, as a native rewrite** that reuses the desktop's algorithms, XMP model and test fixtures, but not its code. |
| Is any of that work already done? | **Yes, for Android.** The separate repo `rawviewer-android` (Kotlin / Compose) has passed Phases 1–3. LibRaw decodes Canon CR3, Nikon NEF and Sony ARW on-device, and a live GLES edit preview matches the desktop formulas. |
| Recommended route | Keep Android native (Kotlin). Build iPad as a **native Swift / SwiftUI + Metal** app. Share a **contract** (XMP semantics, LibRaw pin, golden fixtures) rather than shared UI code. See §5. |
| MVP effort (browse + core edit + XMP + export) | Android: **~10–13 weeks** of remaining work. iPad: **~11–15 weeks** from zero. |
| Target full scope | **Capped at Tier 1 + Tier 2** (MVP + Pro Touch & OS-native Smart Culling; see §6.2). Heavy ONNX models, semantic search, and multi-frame merges stay desktop-only — keeping mobile lean, fast, and free of large model downloads. |

The deciding facts:

- The desktop UI is about **78k lines of PyQt6** written for mouse, keyboard and hover. Neither PyQt6 nor the scientific stack (rawpy, OpenCV, onnxruntime, numpy at this scale) has a supported, performant route to iPadOS.
- The **engine** (about 24k lines of `raw_*.py`, the pipeline, caches and decode) is the valuable part. It is portable as *math*, and Android has shown it ports formula-for-formula: the CPU reference matches the desktop golden fixtures within 3e-5. *(Note: `generate_lite_fixtures.py` predates the 2026-12-20 `camera_match.py`, local-shadows, and `raw_tone_recovery.py` updates and must be refreshed before Android Phase 3.3.)*
- iPadOS gives a lot for free that the desktop had to build or download: `CIRAWFilter` RAW decode, Vision face landmarks, subject masks and on-device OCR (`VNRecognizeTextRequest`), Core ML, Metal and PhotoKit. The macOS build already uses several of these Vision APIs through PyObjC (`apple_vision_masks.py`, `face_analysis.py`, `photo_ocr.py`).

---

## 2. What the desktop app is today

| Layer | Size / tech | Mobile relevance |
|---|---|---|
| UI (`main.py`, `rawviewer_ui/`, `rawviewer_app/`) | ~78k lines, PyQt6 + OpenGL view | **Rewrite.** Desktop interaction model (hover, right-click, dense panels, keyboard shortcuts). |
| Edit engine (`raw_*.py`, `raw_edit_pipeline.py`, `camera_match.py`, PV2012, tone curve, HSL, masks, dodge/burn, spot heal, effects, LUTs) | ~13k lines numpy / OpenCV | **Port as math.** Moves to GPU shaders (GLSL on Android, Metal on iPad) plus a CPU reference used for tests. |
| Decode and caches (`unified_image_processor`, `image_cache`, `fast_raw_decode`, `gpu_raw_processor`) | ~11k lines, rawpy/LibRaw, sqlite, process pool | **Redesign.** Mobile memory and process models differ (§7.2). LibRaw itself ports, and has already been ported to Android. |
| Native kernels (`rust/rawviewer_core`, 784 lines) | Rust C ABI (9 compute kernels + version): bayer half-decode, histogram, dithered encode, focus peaking, sharpness, LUT | **Reusable.** Rust cross-compiles to `aarch64-linux-android` and `aarch64-apple-ios`. Small, but these are the hot loops. |
| AI | ONNX + Core ML models (~857 MB in `models/`, ~1.1 GB including `.pth` training weights): SCUNet/NAFNet denoise, Real-ESRGAN, BiRefNet, skyseg, Depth-Anything, MobileSAM, MobileCLIP (Core ML), opt-in SigLIP 2 (~470 MB), custom ONNX classifiers. Apple Vision (masks, faces, OCR) on macOS. | **Selective.** On iPad, Vision and Core ML replace several models. On Android, ONNX Runtime Mobile / NNAPI or LiteRT can run the small ones. Large restoration and SigLIP 2 models are borderline (§6). |
| Metadata | exifread, pyexiv2 (Exiv2), XMP sidecars, `crs:` Lightroom-compatible keys | **Keep the XMP contract.** Exiv2's GPL licence is a problem for App Store distribution (§7.5). |
| Lens correction | lensfunpy + Lensfun DB | **Change approach.** Prefer embedded / DNG opcodes, or `CIRAWFilter`'s built-in correction on iPad (§7.5). |

---

## 3. Options considered

### Option A — Package the Python / PyQt6 app as is

- **iPadOS:**
  - No PyQt6 wheels exist. Riverbank's `pyqtdeploy` can in principle target iOS, but would need cross-built static copies of numpy, OpenCV, rawpy/LibRaw, onnxruntime, Pillow, pillow-heif and pyexiv2. Several of these have no maintained iOS build.
  - Python is an official (tier 3) iOS platform since 3.13 (PEP 730), but that covers CPython, not this dependency set.
  - The `ProcessPoolExecutor` decode pool cannot work: iOS forbids `fork` and spawning subprocesses.
- **Android:**
  - Qt for Python has experimental Android deployment, and Python is tier 3 on Android since 3.13 (PEP 738).
  - The same scientific-stack gaps apply.
- **Even if it ran:**
  - The UI would be a desktop window on a touch screen.
  - Memory use, built for 16 GB desktops, would get the app killed on mobile.
- **Verdict: not feasible.** High cost, and a poor product even if it worked.

### Option B — Cross-platform UI framework shared by both mobile apps (Flutter, React Native, Compose Multiplatform)

- **The problem:** a RAW editor's hard part is the GPU render path and the native decode, not the UI. All three frameworks still need per-platform native code for LibRaw, the GPU pipeline (GLES/Vulkan vs Metal) and the AI runtimes.
- **Compose Multiplatform (iOS stable since 2025)** is the most attractive. The Android repo is already Kotlin / Compose, so its UI and Kotlin CPU reference could move into `commonMain`.
- **What does not move:** the live-preview path is GLES (`LiteToneRenderer`). OpenGL ES is deprecated on iOS, so that path needs a Metal port either way. The UI would also look and feel like Android on iPad (Pencil hover, pointer, Stage Manager, Files integration all need native work).
- **Verdict: feasible, moderate saving.** Worth revisiting once the Android UI is stable, but not the first choice. The shared part is the part that is easy to write.

### Option C — Native app per platform sharing a contract *(recommended)*

- **Android:** continue `rawviewer-android` (Kotlin, Compose, NDK LibRaw, GLES shaders).
- **iPad:** a new Swift / SwiftUI app with LibRaw (same pin) or `CIRAWFilter`, Metal shaders, Vision, Core ML and PhotoKit.
- **What both share:**
  1. **XMP semantics and sidecar naming.** The same `crs:` keys, Adobe crop coordinates (`RVCropFormat="2"` / `HasCrop`), `CameraMatch`, and a single agreed sidecar filename convention (`IMG_0001.xmp` vs `IMG_0001.CR3.xmp` — see [XMP_COMPATIBILITY.md](XMP_COMPATIBILITY.md)) so edits round-trip cleanly across desktop, mobile and Lightroom.
  2. **Golden fixtures.** Desktop's `scripts/android_fixtures/generate_lite_fixtures.py` produces fixtures that both ports must match, as Android already does (regenerate after desktop tone/CameraMatch updates so fixtures stay current).
  3. **The LibRaw pin and the decode policy.**
  4. **Optionally, the Rust kernels** (`rawviewer_core`) via their existing C ABI.
- **Verdict:** best quality per platform. Highest total code, but the shared contract keeps the three apps consistent, and each platform's own APIs remove a lot of work.

### Option D — Shared C++/Rust engine with thin native UIs

- **The idea:** move the whole render pipeline into C++/Rust (LibRaw plus a CPU/SIMD pipeline), called from both apps.
- **The problem:** live editing must run on the GPU. A shared CPU engine would only serve export and tests, and the GPU shaders would still be written twice.
- **Verdict:** only the kernels are worth sharing. That is already what Option C does with `rawviewer_core`.

---

## 4. Platform capability comparison

| Need | Android | iPadOS |
|---|---|---|
| RAW decode | **None built in** (verified: `ImageDecoder` / `BitmapFactory` cannot read RAW; `DngCreator` is write-only). LibRaw via NDK: **done, verified on-device.** | **`CIRAWFilter`** (iPadOS 15+) decodes most RAW formats, with Apple's own colour science, on the GPU. LibRaw also builds for iOS. |
| GPU pipeline | GLES 3 (done for the lite tier), or Vulkan | Metal (GLES is deprecated). Core Image kernels are an option. |
| File access | Photo Picker plus SAF. **CR3 is `application/octet-stream`**, so it is invisible to Photo Picker and SAF is the primary path (verified). `ACTION_OPEN_DOCUMENT_TREE` gives folder access, so sidecars can be written. | Files app / `UIDocumentPicker` with folder access via security-scoped bookmarks, so sidecars can be written next to RAWs. PhotoKit gives RAW originals via `PHAssetResource`, but edits must go into PhotoKit adjustment data, not sidecars. |
| Faces / landmarks | ML Kit Face Detection (on-device), or MediaPipe | **Vision `VNDetectFaceLandmarksRequest`**, already used on macOS |
| Subject / person mask | ML Kit Subject Segmentation, or MediaPipe | **Vision `VNGenerateForegroundInstanceMaskRequest`** (iPadOS 17+), already used on macOS |
| Sky / depth / SAM / BiRefNet | ONNX Runtime Mobile or LiteRT, with fp16 or int8 models | Core ML conversions. Portrait depth is available from PhotoKit for supported captures. |
| Semantic search (CLIP / SigLIP 2) | ONNX Runtime Mobile, MobileCLIP-S0 / S1 (SigLIP 2 ~470 MB is too heavy for mid-range devices) | **A MobileCLIP Core ML package already exists** (`models/mobileclip2_coreml`) |
| On-device OCR text search | ML Kit Text Recognition (on-device, small) | **Vision `VNRecognizeTextRequest`** (0 MB, built into iPadOS, already used on macOS in `photo_ocr.py`) |
| Background work | WorkManager, foreground service for long jobs | `BGProcessingTask` (opportunistic). Long indexing must resume across launches. |
| Pointer / keyboard | Varies (tablets, Chromebook / "GoogleBook" laptops) | First-class on iPad with Magic Keyboard. Desktop shortcuts (1–5 stars, P/X) carry over well. |
| Stylus | Varies | Apple Pencil with pressure and hover: a natural fit for dodge/burn and brush masks |

**Takeaway:** iPad is the more capable target per unit of work, because decode, faces, subject masks and CLIP are available natively, and the macOS code already calls the same Vision APIs. Android has the head start.

---

## 5. Recommended plan

### 5.1 Android — continue `rawviewer-android`

Phases 1–3 (part 2) are complete: NDK LibRaw, Photo Picker / SAF, the Kotlin CPU reference engine matching fixtures within 3e-5, and the live GLES lite-tier preview.

| Phase | Content | Estimate |
|---|---|---|
| 3.3 | Refresh desktop golden fixtures for v3.2 tone/`CameraMatch` updates, then **numeric** GPU-vs-fixture check (the GPU path is only eyeballed so far) | 1 wk |
| 4 | Settle / full tier: guided-filter passes (Clarity, Texture, Dehaze), HSL, chroma denoise | 3–4 wk |
| 5 | XMP sidecar read/write (`crs:` keys) via SAF tree URIs; edit history | 2–3 wk |
| 6 | Export (JPEG / HEIF / 16-bit TIFF) with full-res tiled render | 2 wk |
| 7 | Browse: folder grid, star rating / pick / reject, filmstrip, RAW+JPEG pairing | 2–3 wk |
| | **Android MVP** | **~10–13 wk** |

### 5.2 iPad — new Swift app

| Phase | Content | Estimate |
|---|---|---|
| 0 | Decode spike: LibRaw (same pin) vs `CIRAWFilter` on the Canon / Nikon / Sony sample set. Compare against the desktop fixtures. **Decide** (see §5.3). | 1–2 wk |
| 1 | Files / folder access with security-scoped bookmarks; thumbnail grid from embedded JPEGs; rating keys | 2–3 wk |
| 2 | Metal port of the lite tier (port from the Android GLSL, which is already validated against the Kotlin reference) | 2–3 wk |
| 3 | Settle / full tier, HSL, tone curve | 3–4 wk |
| 4 | XMP sidecars, export, Pencil brush for dodge/burn | 3 wk |
| | **iPad MVP** | **~11–15 wk** |

### 5.3 Decode decision on iPad

- **`CIRAWFilter`:**
  - Pros: zero dependency, fast, GPU-resident, and Apple adds new cameras through OS updates.
  - Cons: colour will not match desktop RAWviewer / LibRaw fixtures; camera support follows Apple's schedule (historically 6–12 months behind brand-new bodies like R6 Mark III / A7 V / Z5 II, and missing some compressed RAW variants on older OS versions); less control over demosaic and highlight recovery.
- **LibRaw:**
  - Pros: pixel-consistent with desktop and Android; one camera-support story (including the pinned `b29395f4` LibRaw 202611 Sony ARW6 and Nikon HE/HE\* decoders).
  - Cons: CPU demosaic (slower first open), OpenMP is unavailable in stock Apple Clang on iOS (so `nikonhe.cpp` must either bundle `libomp` or run single-threaded on iOS), and a licensing choice (§7.5).
- **Suggested:** LibRaw for edit and export (parity is the product's promise across desktop, Android and iPad), with `CIRAWFilter` or the embedded JPEG for instant browse previews. Confirm this in the Phase 0 spike.

---

## 6. Envisioned mobile product & feature portability (desktop v3.2 → mobile)

### 6.1 Product vision — "Field Cull + Darkroom Companion"

A good mobile RAWviewer should **not** be a shrunken desktop window, nor a cloud-locked subscription catalog. It should be an **offline, folder-first RAW field companion** that plugs directly into a USB-C SD card reader, external SSD, or synced folder (Files / iCloud Drive / Syncthing / SMB) and round-trips seamlessly with desktop RAWviewer and Lightroom via `.xmp` sidecars.

**Three workflows mobile should nail:**

1. **Plug-in & cull on location (SD card / SSD / folder):**
   - Open a folder directly with zero import step (SAF tree on Android, security-scoped folder bookmark on iPad).
   - Instant embedded-JPEG justified grid with the Google Photos-style **Timeline Scrubber**, RAW+JPEG pairing, and **Burst grouping** with sharpness + blink ranking.
   - One-thumb or keyboard culling: `1–5` stars, 5 colour labels, swipe-down to Discard, **Focus Point (`F`)**, **Focus Peaking (`V`)**, and **2-up Compare** with synchronised pinch-zoom.
2. **Touch & Pencil darkroom (60 fps GPU develop):**
   - **iPad & landscape tablets:** docked slim Adjust rail on the right, filmstrip along the bottom, floating translucent top Search pill, and full Magic Keyboard shortcuts (`1–5`, `6–9`, `E`, `C`, `F`, `V`, `Space`).
   - **Android phones (portrait):** full-bleed photo canvas with a compact bottom-sheet Adjust drawer (Light / Colour / Detail / Masks / Crop) and thumb-zone rating bar.
   - Live GPU preview (Metal on iPad, GLES/Vulkan on Android) with **press-and-hold** before/after, **Histogram / Vectorscope**, and **Apple Pencil / stylus** pressure + hover for brush masks, dodge & burn, and spot heal — an experience that actually beats a mouse.
   - Every edit saves to the standard **`.xmp` sidecar** beside the RAW, so plugging the SSD into a Mac or PC opens the exact same edit in desktop RAWviewer or Lightroom.
3. **Instant mobile delivery:**
   - One-tap OS Share Sheet (AirDrop, WhatsApp, LINE, Signal, Instagram, Files) exporting oriented, edit-baked JPEG / WebP / HEIF (with optional GPS strip and watermark), plus tiled full-resolution 16-bit TIFF or Linear DNG export.

### 6.2 What existing desktop functions port (and when)

#### Tier 1 — Mobile MVP (1:1 core parity with desktop)

| Desktop v3.2 feature | Mobile approach |
|---|---|
| **Folder browse, justified grid, filmstrip, Timeline Scrubber** | Embedded JPEG extraction + virtualised grid; zero-import SAF / Files folder access. |
| **Ratings (`0–5`), Colour labels, Keywords, Discard, RAW+JPEG pairs** | Full XMP catalog (`xmp:Rating`, `xmp:Label`, `dc:subject`); identical keyboard shortcuts on iPad. |
| **2-up Compare with synchronised zoom** | Touch pinch-zoom + pan locked across both frames; swipe to promote/reject. |
| **Culling overlays (Histogram, Vectorscope, Clipping, Focus Point `F`, Focus Peaking `V`, Grids, ±1 EV)** | Cheap GPU/preview passes; `rust/rawviewer_core` kernels reusable via C ABI. |
| **Core GPU Develop pipeline** (`CameraMatch`, WB/Temp/Tint + dropper, Exposure, Contrast, Highlights/Shadows incl. local shadows, Whites/Blacks, RGB & channel Tone Curves, 8-band HSL, Clarity, Dehaze, Vibrance/Saturation, Sharpness, Chroma/Luma NR, Vignette, `.cube` LUTs, Crop/Straighten/Perspective/Anamorphic) | Ported as Metal (iPad) / GLES (Android) shaders verified mechanically against desktop golden fixtures. |
| **XMP sidecars, Undo/Redo, Copy/Paste edits, Presets** | Shared XMP contract (`crs:` keys, `RVCropFormat="2"`, `CameraMatch`) + lightweight non-GPL serializer. |
| **Share Sheet & full-res tiled Export** (JPEG / WebP / HEIF / 16-bit TIFF, watermark, GPS strip) | Native Android Share Intent / iOS `UIActivityViewController` + tiled full-res render to stay under RAM limits. |

#### Tier 2 — Pro Touch & Smart Culling *(target mobile ceiling)*

| Desktop v3.2 feature | Mobile approach |
|---|---|
| **Lightroom-grade Local Masks** (Brush, Linear & Radial Gradients, Luminance/Colour range, `+ Add / − Subtract / ∩ Intersect`, Invert, Amount `0–200%`, 5 Overlay modes) | Ideal for Apple Pencil / stylus; store mask alphas at preview resolution (matching desktop). |
| **Dodge & Burn + Spot Heal** | Touch/Pencil brush strokes with live overlay; OpenCV/GPU inpaint for spot heal. |
| **Face / Portrait Masks & Blink Detection** (`Face Skin`, `Eyes`, `Lips`, `Teeth`, burst blink penalty, `has:blink`) | **0 MB** Apple Vision (`VNDetectFaceLandmarksRequest`) on iPad; ML Kit / MediaPipe on Android. |
| **AI Subject Separation** | **0 MB** Apple Vision (`VNGenerateForegroundInstanceMaskRequest`) on iPadOS 17+; ML Kit Subject Segmentation on Android. |
| **Floating Search Pill, Smart Facets & On-device OCR** (EXIF, offline `cities500` Places, Colours, Ratings, Blinks, Keywords, photo text) | Instant metadata + offline geocoding; **0 MB** `VNRecognizeTextRequest` on iPad, ML Kit Text Recognition on Android. |
| **GPS Location Map & Album Map** | Native MapKit on iPad; MapLibre or pure tile renderer on Android (no Chromium). |
| **Verified Card Ingest (SHA-256 + rating/label/protect filters) & Duplicate Finder** | Straightforward port for USB-C SD-card offload; report-only duplicate finder keeps risk zero. |

#### Out of Scope for Mobile (Desktop-Only)

Stopping at Tier 2 means mobile ships **zero downloaded ONNX/Core ML model packs** — every smart feature uses free OS APIs (Vision on iPad, ML Kit on Android). The following stay desktop-only:

| Desktop v3.2 feature | Why it stays desktop-only |
|---|---|
| **Semantic Search, People Clustering & SigLIP 2** (MobileCLIP / SigLIP 2) | Heavy background indexing under mobile OS limits and large model downloads (~150–470 MB). Metadata, Places, Colours, Ratings, Keywords, and OS OCR cover field search cleanly. |
| **Downloaded AI Masks & Custom ONNX Models** (`skyseg`, `DA3-SMALL`, `MobileSAM`, `BiRefNet`, SkySpotter/custom `.onnx`) | Keeps mobile app small, avoids shipping ONNX Runtime on iOS, and avoids encoder latency/thermal throttling on mid-range devices. OS Subject + Face masks cover the common cases. |
| **AI Denoise (SCUNet / NAFNet) & AI 2× Upscale (Real-ESRGAN)** | Large, slow, and thermally throttled on tablets; better run on desktop after plugging in the SSD. |
| **Multi-frame merges** (motion-compensated HDR, Focus Stacking, Panoramas, Noise Stacking) | Multi-frame float32 buffers exceed mobile per-app memory limits and throttle tablets thermally. |
| **Lensfun LGPL library** | LGPL-3 / CC-BY-SA licensing friction on App Store (§7.5); use embedded/DNG opcodes or `CIRAWFilter` instead. |
| **Headless MCP server, Windows/macOS shell & OS integrations** | Desktop-specific architecture by nature. |

---

## 7. Risks and constraints

### 7.1 Engineering effort

- Three apps (desktop, Android, iPad) for a single developer is the biggest risk.
- **Mitigation:** the fixture contract, so ports are verified mechanically and not re-tuned by eye, and a strict MVP scope.

### 7.2 Memory

- A 50 MP RAW as float32 RGB is about 576 MB, and as uint16 about 288 MB.
- iOS terminates apps above a per-app limit (several GB on M-series iPads with the `increased-memory-limit` entitlement, far less on older iPads). Android ties limits to device RAM and kills background apps aggressively.
- **Required design:**
  - A downscaled live base (as desktop's fast-preview base already does).
  - Tiled full-res export.
  - Mask alphas stored at preview resolution.
  - No multi-image full-res caches.
- The desktop's "balanced" memory tier is the starting point, not the 16 GB defaults.

### 7.3 Performance and thermals

- Tablets throttle under sustained load.
- **Measured on desktop (2026-12-19):** one tone-slider tick on the CPU staged path costs ~48 ms at 640 px and ~197 ms at 1280 px. Mobile must render live ticks on the GPU. Android's GLES lite tier already does, and that is the right pattern.

### 7.4 File access and sidecars

- Writing `.xmp` next to RAWs needs folder-level access: a SAF tree URI on Android, a security-scoped folder bookmark on iPad.
- Lock the sidecar naming convention (`IMG_0001.xmp` vs `IMG_0001.CR3.xmp`, see [XMP_COMPATIBILITY.md](XMP_COMPATIBILITY.md)) and `RVCropFormat="2"` / `CameraMatch` semantics before Android Phase 5 / iPad Phase 4 so mobile and desktop do not write conflicting sidecar filenames.
- Photos-library images on iPad cannot carry sidecars. Use PhotoKit adjustment data and XMP export.
- Canon CR3 is not recognised as an image MIME type on Android, so the document picker must stay unfiltered (verified on stock AOSP).

### 7.5 Licensing (needs a decision before any store release)

- **LibRaw:** dual-licensed LGPL-2.1 / CDDL-1.0. Static linking in an iOS app is awkward under LGPL. **Choose CDDL for the mobile builds**, never link `LibRaw-demosaic-pack-GPL2` / `GPL3`, and include CDDL attribution plus a source offer for any modified LibRaw files.
- **Exiv2:** GPL-2.0+, used by desktop via pyexiv2.
  - Mobile should not ship it in a closed-source store build. RAWviewer itself is MIT, but GPL plus App Store terms is a known conflict.
  - Write a small XMP serializer (the `crs:` subset is simple), or use Adobe's XMP Toolkit SDK (BSD).
- **Lensfun:** the library is LGPL-3 and the database is CC-BY-SA. Avoid it on iOS, or use it only as data with care.
- **Models:**
  - Check each one: BiRefNet, Depth-Anything, MobileSAM, skyseg and MobileCLIP each carry their own licence.
  - Depth-Anything-V2-Small (Apache-2.0) is fine. Some larger variants are non-commercial.

### 7.6 App Store and Play policies

- **Zero downloaded ML models (Tier 2 ceiling):** Using only OS-native Vision (iPad) and ML Kit (Android) avoids runtime model downloads, Background Assets / Play Asset Delivery complexity, and third-party model-licence audits.
- **Store size:** base download stays very small (tens of MB rather than desktop's ~303 MB).

### 7.7 Camera support drift

- One LibRaw pin (`b29395f4`, LibRaw 202611) across desktop, Android and iPad keeps support identical.
- Both the community Sony ARW6 decoder and LibRaw 202611's `nikonhe.cpp` (Nikon HE/HE\*, OpenMP-parallel on desktop) should be verified on Android and iOS; on iOS, Apple Clang lacks OpenMP out of the box, so `nikonhe.cpp` will run single-threaded unless `libomp` is bundled.

---

## 8. Decision checklist

1. **Scope (decided):** Cap mobile at **Tier 1 (MVP) + Tier 2 (Pro Touch & OS-native Smart Culling)** — no downloaded ONNX models, semantic search, or heavy multi-frame merges on mobile.
2. **Order of work:**
   - Finish the Android MVP first (the head start, 3–4 months), or
   - Run the iPad Phase 0 decode spike in parallel (1–2 weeks, low cost, settles §5.3).
3. **Licensing:** confirm LibRaw under CDDL and a non-GPL XMP writer for mobile.
4. **Distribution:** paid / free, store accounts (Apple Developer Program, Play Console), and whether the iPad app should also run on Apple-silicon Macs (an iPad app on Mac). That would overlap with the desktop app.
5. **Revisit Compose Multiplatform** after the Android UI stabilises, if a shared Android+iPad UI becomes more valuable than native iPad feel.

---

## Appendix — evidence used

- Desktop source survey (v3.2 working tree, 2026-12-20):
  - ~141k Python lines in `src/`: ~78k UI, ~24k engine / decode / cache.
  - `rust/rawviewer_core` exports 9 compute kernels (+ `rv_core_version`, 784 lines).
  - `models/` is ~857 MB of ONNX + Core ML (~1.1 GB including `.pth` training weights); `dist/RAWviewer.app` is ~303 MB.
  - macOS uses Vision `VNDetectFaceLandmarksRequest`, `VNGenerateForegroundInstanceMaskRequest`, `VNRecognizeTextRequest`, and Core ML MobileCLIP.
- `rawviewer-android` repo:
  - 7 commits, Phases 1–3 (part 2).
  - LibRaw cross-compiles with zero patches; CR3 / NEF / ARW decode on-device.
  - The HE*-NEF unsupported-compression bug was found and fixed on-device.
  - Kotlin reference engine: 48/48 fixture cases within 3e-5.
  - GLES live preview verified visually, not yet numerically.
- Live-drag timing measured with `render_adjust_preview_uint8` on the staged path (desktop, 2026-12-19).
