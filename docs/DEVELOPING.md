# Developing RAWviewer

Build scripts, tuning flags, and architecture notes. End-user documentation lives in the [README](../README.md).

Scripts and build matrix: [`scripts/Launch/README.md`](../scripts/Launch/README.md)

## Quick start

```bash
pixi install
pixi run start          # full profile (default)
```

**Windows**

| Task | Script |
|------|--------|
| Run (full) | `scripts\Launch\windows\launch_dev_full.bat` |
| Run (lite: no AI) | `scripts\Launch\windows\launch_dev_lite.bat` |
| Run (DirectML-like) | `scripts\Launch\windows\launch_dev_directml.bat` |
| Run (CUDA-like) | `scripts\Launch\windows\launch_dev_cuda.bat` |
| Debug menu | `scripts\Launch\windows\run_debug.bat menu` |
| Build installer | `scripts\Launch\windows\build_windows.bat` → `dist/RAWviewer_Setup.exe` |

**macOS**

| Task | Script |
|------|--------|
| Run (full) | `./scripts/Launch/macos/launch_dev_full.sh` |
| Run (lite) | `./scripts/Launch/macos/launch_dev_lite.sh` |
| Build Full | `./scripts/Launch/macos/build_macos_full.sh` → `dist/RAWviewer.app` |
| Build Lite | `./scripts/Launch/macos/build_macos_lite.sh` → `dist/RAWviewer_Lite.app` |

Build outputs:

| Profile | Windows | macOS |
|---------|---------|-------|
| **full** (what is released) | `dist/RAWviewer_Setup.exe` | `dist/RAWviewer.app` + macOS zip |
| **lite** (developer build, no AI features) | — | `dist/RAWviewer_Lite.app` + macOS-Lite zip |

Dependencies are in `pixi.toml`. The packaging scripts use a local `rawviewer_env/` venv.

**LibRaw submodule (required for release packaging):** newer Sony ARWs (e.g. A7 V / ARW6) need LibRaw newer than the stock rawpy wheel. Sources live under `third_party/LibRaw` + `third_party/LibRaw-cmake`:

```bash
git submodule update --init --recursive
```

Windows installer builds call `scripts/libraw/build_libraw_windows.ps1` automatically; macOS release builds use `scripts/libraw/build_libraw_openmp.sh` (OpenMP + same pin). See [`scripts/libraw/README.md`](../scripts/libraw/README.md).

### Build from source (commands)

**Windows**
```batch
scripts\Launch\windows\build_windows.bat
```

**macOS**
```bash
./scripts/Launch/macos/build_macos_full.sh
./scripts/Launch/macos/build_macos_lite.sh
# or: pixi install && pixi run python build.py --profile full
```

Day-to-day without packaging: `pixi install && pixi run build-rust && pixi run start` (running from source works without the Rust hybrid core, only slower; `build.py` requires an up-to-date one), or `scripts\Launch\windows\run_debug.bat menu` / `./scripts/Launch/macos/launch_dev_full.sh`.

### macOS version support

| Your Mac | Official `.zip` | Build from source |
|----------|-----------------|-------------------|
| macOS 15 Sequoia or newer | ✅ | Pixi or `build_macos.sh` |
| macOS 14 Sonoma or older | ❌ (use RAWviewer 3.1) | ❌ |

RAWviewer 4.0 requires **macOS 15+** (`MACOS_MIN_VERSION` in `build.py`,
`RAWVIEWER_MACOS_MIN` in the LibRaw build, `macos = "15.0"` in `pixi.toml`).
The build checks every bundled library against that minimum and swaps or
fails on anything built for a newer macOS: Homebrew libraries are built for
the build Mac's own macOS, so one stray Homebrew dylib would stop the app
launching on older systems.

### LibRaw: one build for dev and the app

`scripts/libraw/ensure_libraw.sh` installs the pinned OpenMP LibRaw
(`scripts/libraw/PIN.txt`) into the pixi env's rawpy. It runs from
`launch_dev*.sh`, `pixi run start` and `build_macos.sh`, so dev runs and the
packaged app always decode with the same LibRaw. It is a no-op (≈0.05 s) when
rawpy's stamp matches the pin and macOS target, and re-installs after a
re-pin, a target change, or a `pixi install` that restored stock rawpy
(LibRaw 0.22). Run it by hand with `pixi run ensure-libraw`.

On Windows the same command (and `pixi run start`) runs `ensure_libraw_windows.py`. It installs the wheel that
`build_libraw_windows.ps1` left in `.cache/libraw_master/windows/wheels`; without that wheel dev runs keep stock rawpy.

`pixi.lock` holds the same library versions for every system. After `pixi update` on one of them, run
`pixi update --no-install --platform <other>` for the rest as well. The Windows installer
installs these versions too: `build.py` makes `pixi-cuda.lock` and `pixi-directml.lock` from `pixi.lock` and stops if any
version differs (only rawpy, with the pinned LibRaw, may). This needs the pixi version named in `src/bootstrap.py`.

## Automatic memory tuning

On every launch, RAWviewer reads **installed system RAM** (not free RAM at that moment) and applies conservative defaults for load concurrency, preview cache, prefetch, and indexing — **only when you have not already set the same environment variables yourself**.

| Tier | Installed RAM | Typical Mac | What changes (summary) |
|------|---------------|-------------|-------------------------|
| **low** | &lt; 10 GB | 8 GB MacBook Air | Face scan off during indexing; fewer parallel workers; smaller preview cache; less idle prefetch |
| **medium** | 10–14 GB | 12 GB unified | Moderate limits on workers and cache |
| **balanced** | 14–20 GB | 16 GB | Light tuning (default on many laptops) |
| **high** | 20–28 GB | 24 GB | Higher preview cache; 3 Adjust edit bases; 4 unpack slots; 320 MB Adjust stage cache |
| **ultra** | ≥ 28 GB | 32 GB+ studio machines | 4 Adjust edit bases; 5 unpack slots; preview cache max 40; 384 MB Adjust stage cache |

**What you might notice**

- Startup log (dev / Terminal): `[PROFILE] memory tier=balanced (16.0 GB RAM)`
- A note file: `~/.rawviewer_cache/memory_tier.json` (tier, RAM, how many defaults were applied)
- **There is one edition.** The lite profile remains for source builds
- On an 8 GB Mac, semantic AI search can still run if enabled, but face indexing is disabled automatically to reduce memory pressure
- **Relaunch (v2.4.1+):** Session restore staggers full decode and prefetch so reopening the last folder is less likely to OOM; see release notes if fit view stays soft for a few seconds

**Disable auto-tuning** (use only your own env vars or scripts):

```bash
export RAWVIEWER_MEMORY_TIER_AUTO=0
```

**Force a specific override** (wins over auto-tuning — examples for low-RAM machines):

```bash
export RAWVIEWER_ENABLE_FACE_SCAN=0
export RAWVIEWER_SEMANTIC_PREP_WORKERS=2
export RAWVIEWER_MEMORY_PREVIEW_MAX=1280
export RAWVIEWER_IDLE_DISPLAY_PREFETCH=0
```

Semantic batch/chunk size for AI indexing is **auto-tuned separately** on first index pass (Core ML on macOS, ONNX on Windows); results are cached under `~/.rawviewer_cache/semantic_batch_tuning.json`.

## Environment variables

| Variable | Effect |
|----------|--------|
| `RAWVIEWER_MEMORY_TIER_AUTO=1` | **Default.** Tune workers, cache, and prefetch from installed RAM at startup |
| `RAWVIEWER_MEMORY_TIER_AUTO=0` | Disable RAM-tier defaults; only explicit env vars apply |
| `RAWVIEWER_MEMORY_PRESSURE_BACKOFF=0` | Disable session-sticky OS-pressure backoff (installed-RAM tier still applies) |
| `RAWVIEWER_MOBILECLIP_VARIANT` | Windows ONNX model: `b` (default), `s0`, `s2`, `l14` |
| `RAWVIEWER_GPU_VIEW=1` | GPU single-image viewport (OpenGL zoom/pan; on by default in release builds) |
| `RAWVIEWER_GPU_VIEW=0` | Force legacy scroll-area single-image view |
| `RAWVIEWER_GPU_VIEW_NO_GL=1` / `0` | Raster / OpenGL viewport for the single-image view. Default: raster on macOS (an OpenGL widget slows gallery scrolling for the whole window), OpenGL elsewhere |
| `RAWVIEWER_PERF_V2=1` | Use the newer search and index defaults without clearing a cache made before v3 |
| `RAWVIEWER_FAST_RAW_DECODE=1` | **Default.** Shared unpack for half/full Fast RAW; `0` falls back toward rawpy |
| `RAWVIEWER_FAST_DEMOSAIC=1` | **Default.** Rust demosaicing for Adjust and export (`.arw`, `.cr3`, `.nef`, `.dng`, full-size X-Trans `.raf`); `0` uses LibRaw |
| `RAWVIEWER_SENSOR_DECODE=1` | **Default.** Our own reader for Sony ARW, Nikon NEF (not HE), lossless Canon CR3 and lossless-JPEG DNG sensor data; `0` uses LibRaw |
| `RAWVIEWER_FLASHRAW=1` | Off by default. Reads Sony ARW, Canon CR3 and Nikon NEF sensor data with FlashRaw 0.7.0 instead of LibRaw; same values, faster unpack. Source runs on Apple Silicon only: the packaged app leaves it out. Lossless NEFs are re-encoded and compared with the file (`nikon_check.py`); lossy NEFs and anything unusual stay on LibRaw |
| `RAWVIEWER_SIDECAR_ADJUST=0` | **Default.** Browse shows original pixels; edits render in Adjust. Set `1` to apply saved XMP in browse |
| `RAWVIEWER_LIBRAW_CONSISTENT_PREVIEW=1` | Same color pipeline for fit vs 100% zoom on RAW (default on) |
| `RAWVIEWER_EXIF_BACKEND=auto` | `auto`, `pyexiv2`, or `exifread` |
| `RAWVIEWER_SHARE_MENU=1` | macOS: Qt share menu (recommended). Lists AirDrop; messaging apps get a JPEG proxy for RAW |
| `RAWVIEWER_SHARE_TRY_NATIVE_PICKER=1` | macOS: try native share sheet first |
| `RAWVIEWER_SHARE_SHOW_AIRDROP=0` | Hide AirDrop from the Qt share menu (default is shown) |
| `RAWVIEWER_AIRDROP_PERFORM=0` | After osascript fails, skip in-process AirDrop and go straight to Finder |
| `RAWVIEWER_EDIT_BASE_MAX_EDGE` | Cap working Adjust decode long edge (RAM tier sets this on ≤16 GB; export uncapped) |
| `RAWVIEWER_EDIT_BASE_LRU_MAX` | How many working Adjust bases to keep for A↔B revisit (default 2; high 3; ultra 4; clamp 1–6) |
| `RAWVIEWER_UNPACK_STASH_SLOTS` | How many LibRaw unpack mosaics to keep (default 3; high 4; ultra 5) |
| `RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX` | Upper bound for the in-memory preview LRU (RAM tier may raise this on 24 GB+) |
| `RAWVIEWER_BANDED_WORKERS` | Max row-band threads for export/uncached edit (default min(4, OMP); RAM tier 2 on ≤12 GB) |
| `RAWVIEWER_INDEX_DEFER_FACE_SCAN=1` | Defer face scan until after semantic index (default) |
| `RAWVIEWER_SEMANTIC_PREP_WORKERS` | Parallel CPU workers before AI encode (RAM tier may set this) |
| `RAWVIEWER_SEMANTIC_BATCH_AUTO=1` | Auto-tune AI batch/chunk size on index (default) |
| `RAWVIEWER_SEMANTIC_BATCH_CANDIDATES` | Candidate batch sizes for auto-tune (default `8,16,32,64,128`) |
| `RAWVIEWER_PREVIEW_CACHE_ITEMS` | Cap in-memory preview LRU count |
| `RAWVIEWER_MEMORY_PREVIEW_MAX` | Max long edge for in-memory RAW/JPEG preview (pixels) |
| `RAWVIEWER_IDLE_DISPLAY_PREFETCH=0` | Disable idle neighbor prefetch in single view |
| `RAWVIEWER_SESSION_RESTORE_DEFER_PRELOAD=1` | **Default.** After relaunch, delay full decode and neighbor prefetch (see v2.4.1 release notes) |
| `RAWVIEWER_SESSION_RESTORE_FULL_DECODE_DELAY_MS` | Milliseconds to wait after first paint before full decode on session restore (default `2500`) |
| `RAWVIEWER_DISABLE_SESSION_RESTORE=1` | Opt out of the normal feature that reopens the last folder/file on launch (useful for cold benches / low-RAM edge cases) |

Full list and dev defaults: [`scripts/Launch/README.md`](../scripts/Launch/README.md), [`docs/macos-sharing.md`](macos-sharing.md).

## AI search models

| Platform | When downloaded | Change variant (Windows) |
|----------|-----------------|--------------------------|
| **Windows** | First search, or when building from source | Set `RAWVIEWER_MOBILECLIP_VARIANT` to `s0`, `s2`, `b`, or `l14` |
| **macOS** | First search (~150 MB) | Dev helper: `python scripts/models/download_mobileclip_coreml.py --out-dir models/mobileclip2_coreml` |

The optional multilingual model (SigLIP 2, ~470 MB) is chosen in **Settings → AI & Models**. The lite profile has no AI search.

## AI models and GPU use

All AI models run locally through ONNX Runtime (Core ML on macOS, DirectML or CPU on Windows) or Apple Vision on macOS. PyTorch is not needed.

| Module | What it does | Backend |
|---|---|---|
| **AI Masks** | Subject, Sky, Depth (Depth Anything V2 Small), Interactive Click (MobileSAM) | Apple Vision (0 MB Subject on macOS) + on-demand ONNX |
| **AI Export Enhance** | SCUNet AI noise reduction + Real-ESRGAN 2× upscale (with 0–100% strength slider) | On-demand ONNX (~100 MB+, removable) |

With an NVIDIA card, the Windows installer can add `cupy-cuda12x` and the NVIDIA files it needs (about 350 MB, no CUDA toolkit required) for GPU demosaic. This option is unticked because a modern processor is often as fast; it can help on a PC with a slower one. Without it, RAWviewer uses CPU Fast RAW. AI features use ONNX DirectML on Windows, falling back to the CPU, and Core ML search on macOS. On NVIDIA PCs, setup can also add **CUDA for AI features** (unticked, about 2.2 GB, or 0.4 GB when the CUDA 12 toolkit and cuDNN 9 already on the PC work with it): much faster AI masks and AI denoise, slower AI upscale. If CUDA cannot start, RAWviewer warns you and uses DirectML.

## UI languages

Runtime UI language is `src/i18n.py`. Switch live from **File → Language** (`English`, `繁體中文`, `日本語`, or System Default). Catalog notes: [`i18n/README.md`](../i18n/README.md).

## Upcoming / remaining work

Current shipping notes: [RELEASE_NOTES.md](../RELEASE_NOTES.md) and [`testplan/TEST_PLAN_3.2.md`](../testplan/TEST_PLAN_3.2.md).

| Rank | Item | Feasibility | Effort | Notes |
|------|------|-------------|--------|-------|
| 1 | **Generative editing via a local server** | **High** | S | **Shelved** in-app. Backend parked on `generative-editing`. Revival is a local OpenAI-compatible `/v1/images/edits` server, not an embedded 6–7 GB model |
| 2 | **DNG export of edited photos** | **Medium** | L | AI Denoise, Noise Reduction Stack, HDR and focus stacks already save a linear DNG; other edits export as JPEG, WebP or TIFF |
| 3 | **Windows HDR display path** | **Medium** | L | macOS EDR was removed for Fast RAW speed; Windows stays SDR tone-map |
| 4 | **Restore macOS EDR alongside Fast RAW** | **Low–Medium** | L | Previously fought the fast load pipeline |
| 5 | **VLM-assisted Auto** | **Low–Medium** | L | Product Auto is WB + Light + straighten only — no pixel/VLM look. A vision-model Auto is out of scope |
| 6 | **Google Drive browse / edit / XMP sync** | **Medium** | L | Local cache sync + OAuth; not started |

## Architecture (brief)

- **ImageLoadManager** — threaded load queue; folder changes cancel in-flight tasks (**v2.5.0**)
- **UnifiedImageProcessor** — RAW/JPEG/TIFF via one path; **Fast RAW decode** shared unpack half/full (**v3.0.0**)
- **Star ratings** — 1–5 + XMP; gallery min-rating filter (**v3.0.0**)
- **Adjust / Develop** — icon layout or classic list ([details](EDIT_PIPELINE.md#ui-rawviewer_uiadjust_panelpy)); tone, WB, crop, Dodge/Burn, Heal (`cv2.inpaint`), vignette/dehaze, LUT/XMP presets; edits in Adjust by default (**v3.0.0**); masks ([guide](instruction.md))
- **Cache** — memory-first; optional disk cache via env; **RAM-tier defaults** at startup (`rawviewer_profile.py`)
- **Semantic index** — SQLite + local embeddings (Core ML on macOS, ONNX on Windows; not in the lite profile); background passes abort when folder scope changes (**v2.5.0**)
- **Gallery (JustifiedGallery)** — justified grid with zoom slider; capture-time order after EXIF sort (**v2.5.0**+ gallery fill overhaul in **v3.0.0**)
- **RAW recovery preview** — **P** key: half-res Reconstruct decode + local polish; **not** the Adjust Highlights/Shadows sliders (**v2.5.0**). Edit-base (Adjust working buffer) also Reconstructs clipped CFA, then restores browse brightness — default Adjust is not the P-key preview.
- **Clipping overlay** — **J** key (`exposure_clipping.py`; **v2.5.0**)
- **Lite profile** — source builds only: no AI search, faces or AI masks
- **Headless MCP** — `src/rawviewer_mcp/`; see **[MCP.md](MCP.md)**. Live XMP reload updates Adjust and gallery tiles.

## Headless MCP

AI agents can develop one photo or a whole folder without the GUI. All paths are rooted (`--root` / `RAWVIEWER_MCP_ROOT`).
Every sidecar write goes through `EditRun.writing()` (`src/ai_edit_runs.py`), so **Undo AI edits** can restore it. See
**[MCP.md](MCP.md)**.

## Custom model preprocessing

A classifier is only accurate if photos are prepared the way its training images
were, so these settings belong to each model. On import they are read from the
`preprocessor_config.json` next to the `.onnx` file, and they can be changed in
**Settings → AI & Models**. Without that file, RAWviewer letterboxes and says so.

An ONNX export often leaves the file behind (SkySpotter's does): copy it from the
checkpoint folder.

The standard format covers input size, normalization and resizing. Model authors
can add an optional section for the rest:

```json
{
  "size": {"height": 384, "width": 384},
  "rawviewer": {
    "resize_mode": "resize",
    "crop_subject": true,
    "min_subject_fraction": 0.2
  }
}
```

- `resize_mode`: `resize` (stretch to square), `letterbox` or `center_crop`.
- `crop_subject`: cut the subject out and put it on white. Use `false` if the
  model was trained on whole photos.
- `min_subject_fraction`: give no label if the subject spans less than this share
  of the photo in both directions. Default 0 (off).
