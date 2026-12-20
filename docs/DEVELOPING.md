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
| Run (Plus / full) | `scripts\Launch\windows\launch_dev_full.bat` |
| Run (Standard / lite) | `scripts\Launch\windows\launch_dev_lite.bat` |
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
| **Unified / Plus+Standard** | `dist/RAWviewer_Setup.exe` (wizard picks edition) | `dist/RAWviewer-v3.0-macOS.zip` |
| **Standard only (macOS)** | — | `dist/RAWviewer-v3.0-macOS-Lite.zip` |

Dependencies are in `pixi.toml`. Packaging scripts use a local `rawviewer_env/` venv when building release artifacts.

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

### macOS version support

| Your Mac | Official `.zip` | Build from source |
|----------|-----------------|-------------------|
| macOS 15 Sequoia or newer | ✅ | Pixi or `build_macos.sh` |
| macOS 14 Sonoma or older | ❌ (use RAWviewer 3.1) | ❌ |

RAWviewer 3.2 requires **macOS 15+** (`MACOS_MIN_VERSION` in `build.py`,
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

## Automatic memory tuning

On every launch, RAWviewer reads **installed system RAM** (not free RAM at that moment) and applies conservative defaults for load concurrency, preview cache, prefetch, and indexing — **only when you have not already set the same environment variables yourself**.

| Tier | Installed RAM | Typical Mac | What changes (summary) |
|------|---------------|-------------|-------------------------|
| **low** | &lt; 10 GB | 8 GB MacBook Air | Face scan off during indexing; fewer parallel workers; smaller preview cache; less idle prefetch |
| **medium** | 10–14 GB | 12 GB unified | Moderate limits on workers and cache |
| **balanced** | 14–20 GB | 16 GB | Light tuning (default on many laptops) |
| **high** | 20–28 GB | 24 GB | Slightly higher cache / worker caps |
| **ultra** | ≥ 28 GB | 32 GB+ studio machines | Stock app defaults (no overrides) |

**What you might notice**

- Startup log (dev / Terminal): `[PROFILE] memory tier=balanced (16.0 GB RAM)`
- A note file: `~/.rawviewer_cache/memory_tier.json` (tier, RAM, how many defaults were applied)
- **Lite** builds still use Lite profile defaults first; RAM tier only fills in gaps
- **Full** on an 8 GB Mac: semantic AI search can still run, but face indexing is disabled automatically to reduce memory pressure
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
| `RAWVIEWER_FAST_RAW_DECODE=1` | **Default.** Shared unpack for half/full Fast RAW; `0` falls back toward rawpy |
| `RAWVIEWER_SIDECAR_ADJUST=0` | **Default.** Browse shows original pixels; edits render in Adjust. Set `1` to apply saved XMP in browse |
| `RAWVIEWER_LIBRAW_CONSISTENT_PREVIEW=1` | Same color pipeline for fit vs 100% zoom on RAW (default on) |
| `RAWVIEWER_EXIF_BACKEND=auto` | `auto`, `pyexiv2`, or `exifread` |
| `RAWVIEWER_SHARE_MENU=1` | macOS: Qt share menu (recommended). Lists AirDrop; messaging apps get a JPEG proxy for RAW |
| `RAWVIEWER_SHARE_TRY_NATIVE_PICKER=1` | macOS: try native share sheet first |
| `RAWVIEWER_SHARE_SHOW_AIRDROP=0` | Hide AirDrop from the Qt share menu (default is shown) |
| `RAWVIEWER_AIRDROP_PERFORM=0` | After osascript fails, skip in-process AirDrop and go straight to Finder |
| `RAWVIEWER_EDIT_BASE_MAX_EDGE` | Cap working Adjust decode long edge (RAM tier sets this on ≤16 GB; export uncapped) |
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

## MobileCLIP models (Full — AI search)

| Platform | When downloaded | Change variant (Windows) |
|----------|-----------------|--------------------------|
| **Windows Full** | During setup (~600 MB) | Set `RAWVIEWER_MOBILECLIP_VARIANT` to `s0`, `s2`, `b`, or `l14` |
| **macOS Full** | First gallery search (~150 MB) | Dev helper: `python scripts/models/download_mobileclip_coreml.py --out-dir models/mobileclip2_coreml` |

**Lite builds** do not use MobileCLIP models.

## UI languages

Prepared copy (not loaded at runtime yet): [`i18n/catalog.json`](../i18n/catalog.json) — English source, Traditional Chinese, Japanese. See [`i18n/README.md`](../i18n/README.md). Language will follow the OS once `QTranslator` is wired; there is no in-app language picker until then.

## Upcoming / remaining work

Not-done / later trains: README [Looking ahead](../README.md#looking-ahead) (**3.2+ on `development`**). **3.1.0 is the stability + performance patch vs 3.0.2 on `main`**, not the mask/feature release: [RELEASE_NOTES.md](../RELEASE_NOTES.md#version-310) and [`testplan/TEST_PLAN_3.1.md`](../testplan/TEST_PLAN_3.1.md).

**Shipped in 3.0:** Fast RAW vs 2.5, Adjust panel (HSL, Creative LUT, WB presets, crop, D&B + Heal, vignette/dehaze, XMP presets), OpenMP LibRaw in macOS packages, star ratings, burst / Compare (**C**), Lite without torch, gallery loading overhaul. GPU **viewport** on by default (`RAWVIEWER_GPU_VIEW=0` to disable).

## Architecture (brief)

- **ImageLoadManager** — threaded load queue; folder changes cancel in-flight tasks (**v2.5.0**)
- **UnifiedImageProcessor** — RAW/JPEG/TIFF via one path; **Fast RAW decode** shared unpack half/full (**v3.0.0**)
- **Star ratings** — 1–5 + XMP; gallery min-rating filter (**v3.0.0**)
- **Adjust / Develop** — tone, WB, crop, Dodge/Burn, Heal (`cv2.inpaint`), vignette/dehaze, LUT/XMP presets; edits in Adjust by default (**v3.0.0**)
- **Cache** — memory-first; optional disk cache via env; **RAM-tier defaults** at startup (`rawviewer_profile.py`)
- **Semantic index** — SQLite + local embeddings (Core ML on macOS, ONNX on Windows; **Full only**); background passes abort when folder scope changes (**v2.5.0**)
- **Gallery (JustifiedGallery)** — justified grid with zoom slider; capture-time order after EXIF sort (**v2.5.0**+ gallery fill overhaul in **v3.0.0**)
- **RAW recovery preview** — **P** key: half-res Reconstruct decode + local polish; **not** the Adjust Highlights/Shadows sliders (**v2.5.0**). Edit-base (Adjust working buffer) also Reconstructs clipped CFA, then restores browse brightness — default Adjust is not the P-key preview.
- **Clipping overlay** — **J** key (`exposure_clipping.py`; **v2.5.0**)
- **Lite profile** — no torch/kornia; semantic/face off; CPU Fast RAW + Adjust (**v3.0.0**)
- **Headless MCP** — later train (**3.2+**, not 3.1.0). Code may be in the working tree (`src/rawviewer_mcp/`; **[MCP.md](MCP.md)**).

## Headless MCP *(3.2+, not 3.1.0 shipping)*

AI agents can develop photos without the GUI when that train ships. All paths are rooted (`--root` / `RAWVIEWER_MCP_ROOT`). See **[MCP.md](MCP.md)**.
