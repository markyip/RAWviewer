<p align="center">
  <img src="icons/appicon-master.png" alt="RAWviewer" width="256">
</p>

<h1 align="center">RAWviewer</h1>

<p align="center"><strong>Browse, cull, and rate thousands of RAW photos — fast, private, entirely on your computer.</strong></p>

<p align="center">
  <img src="docs/images/hero-gallery.jpg" alt="RAWviewer gallery view — a folder of RAW photos in a justified grid" width="900">
</p>

<p align="center">
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; Download for Windows</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; Download for macOS</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; Download for Linux</strong></a>
</p>

<p align="center">Free · Open source (MIT) · Works offline — your photos stay on your computer unless you share them</p>

<p align="center">
  <img src="https://img.shields.io/github/v/release/markyip/RAWviewer?style=flat-square&labelColor=2b2925&color=96897a&label=version" alt="Latest version">
  <img src="https://img.shields.io/github/downloads/markyip/RAWviewer/total?style=flat-square&labelColor=2b2925&color=d9691e&label=downloads" alt="Total downloads">
  <img src="https://img.shields.io/badge/license-MIT-96897a?style=flat-square&labelColor=2b2925" alt="License: MIT">
  <a href="https://www.buymeacoffee.com/markyip">
    <img src="https://img.shields.io/badge/buy%20me%20a%20coffee-☕-d9a441?style=flat-square&labelColor=2b2925" alt="Buy Me a Coffee">
  </a>
</p>

**Language / 語言：** [English](README.md) · [繁體中文](README.zh-TW.md)

---

## What it does

- **Browse at shooting speed.** Open a folder of RAWs and flick through full-screen previews with the arrow keys — no import, no catalog, no waiting.
- **Cull with your fingers, not your mouse.** **1–5** rates a keeper, **↓** moves it to a Discard folder, **0** clears the rating, **C** compares similar frames side by side with synchronized zoom.
- **Find any photo fast.** Click the floating top **Search** pill to type places (`tokyo`), cameras (`sony`), dates (`2024`), people (`person:Alice`), blink checks (`has:blink` / `no:blink`), or plain descriptions like `sunset on beach` — or click detected **People** faces, **Places**, **Custom Model** tags, and quick filter chips in the Smart Facets drawer. Drag the gallery scrollbar to see the capture date of the photos under the thumb.
- **Develop without touching your files.** Press **E** for the Adjust panel, which floats over the photo so the picture stays large: exposure, white balance, colour grading, crop, dodge & burn, healing, film negatives, LUTs, and Lightroom-grade local masks (brush, linear/radial gradients, luminance/colour range, AI Subject/Sky/Depth/Click, and 0 MB **Face / Portrait** masks). Every edit is saved to an XMP sidecar; your RAW is never modified.

<p align="center">
  <img src="docs/images/single-view.jpg" alt="Full-screen single-image view with film strip and star rating" width="900">
  <br><em>Full-screen browsing with the film strip and star ratings</em>
</p>

<p align="center">
  <img src="docs/images/adjust.jpg" alt="Adjust panel with a before/after split view — histogram, tone sliders, and tone curve beside the photo" width="900">
  <br><em>The Adjust panel with before/after split: develop non-destructively, saved to XMP</em>
</p>

## New in 4.0

**4.0** is **one edition** in place of Standard and Plus, with a new Adjust panel, local masks, much faster RAW editing, help from AI assistants, and a **Linux** version next to Windows and macOS. Full changelog: [`RELEASE_NOTES.md`](RELEASE_NOTES.md).

Highlights:

- **Much faster RAW editing** — RAW photos open in Adjust 2 to 4 times faster, Nikon lossless files in under 0.1 s, and full-size processing of Fujifilm X-Trans photos is about 4 times faster (measured on an M1 Mac).
- **AI assistants** — **Share to AI agent** and **Tools → Edit this folder with AI…** let Claude Code, Gemini CLI or Cursor adjust your photos with RAWviewer's own tools, and **Undo AI edits** puts a folder back. See [`docs/MCP.md`](docs/MCP.md) and [Your photos stay yours](#your-photos-stay-yours).
- **Include Subfolders** — **File → Include Subfolders** shows the photos of a folder and of the folders inside it together.
- **New Adjust Panel** — Pick a tool from a column of icons and see only that tool: Light, Color / WB, Tone Curve, Color Mixer, Color Grading, Detail, Effects, Transform, Local, Masks, Looks and Favorites. The panel floats over the photo and can be dragged; click the lit icon to fold it down to the icons, and any icon to open it again. Undo and redo buttons sit at the foot of the column. Masks show as previews you click to edit. **Settings → General → Adjust panel** switches between *Icons, floating over the photo* (default), *Icons, beside the photo* and *Classic list*.
- **More Editing Tools** — Color Grading, Point Color, Texture and Grain; **Film negative** (turns a photographed negative into a positive and removes the orange cast); crop suggestions (thirds, golden ratio, centre); **Guided Upright** from lines you draw; **Find Dust**; named **Versions** of an edit; **Favorites** (your chosen sliders in one place); one-press **Distant fog**, **Light near** and **Light far**; looks from `.cube`, `.3dl` and HaldCLUT `.png` files; and copy / paste of edit settings onto a whole gallery selection.
- **Lightroom-Grade Local Masking** — Colour-tint mask overlay (`Overlay (O)`; right-click it for one of 5 tint colours), mask sliders shown once you pick a mask, **Hover-to-Peek** in the mask tree, explicit **`+ Add` / `− Subtract` / `∩ Intersect`** component workflow, interactive **Linear & Radial Gradients** (XMP-persisted) with Lightroom-style handles: drag the pin to move, the centre line (or just outside a radial) to rotate, the outer lines to feather, a radial's side handles to resize; **Shift** snaps angles to 15°, joined **Brush | Erase** pair (Erase is the brush's eraser; Subtract cuts a new shape out), dual-ring brush cursor with **`Alt`/`Option`-hold** Paint ↔ Erase flip, **Duplicate & Invert** (also on the right-click menu), **Copy / Paste Mask Settings** (a mask's sliders onto another mask, also across photos), create tools always at the top of the Masks tab (short labels once a mask exists), every shortcut under **Settings → Shortcuts**, **Undo + Redo (`Ctrl/Cmd+Z` / `Ctrl/Cmd+Shift+Z`)**, and zoomed-in `Space`+drag pan.
- **AI Masking, Face / Portrait Masks & Blink Detection** — **macOS Apple Vision** instant multi-instance subject picker (~25 ms, 0 MB download) + **Face / Portrait Masks** (`Face Skin`, `Eyes`, `Eyebrows`, `Lips`, `Teeth`, `Full Face` via 76-point landmarks, 0 MB on macOS, OpenCV fallback elsewhere), **Depth Anything V2 Small** depth masks, **MobileSAM click masks + negative clicks (`Right-click` / `Alt+click`)**, zero-MB **Guided Filter edge-snap**, plus rotation-invariant **Blink / Closed-Eyes Detection** (deprioritizes blinks in burst sharpness ranking, `Tools → Scan Folder for Blinks / Closed Eyes…`, a closed-eye badge on gallery thumbnails after the scan, `has:blink` / `no:blink`).
- **Floating Top Gallery Search, Smart Facets & Scroll Date** — Always-visible translucent top **Search** pill that smoothly expands into a dynamic **Smart Facets Drawer** (1-click **Scan Faces in Folder**, circular People avatar chips, detected Geotag Places, Custom Model labels, and Quick Filters), a capture-date bubble while you drag the gallery scrollbar, and 60 fps darkroom hover/press button micro-animations.
- **Unified Edition, In-App Settings & Custom ONNX Models (SkySpotter-Compatible)** — Consolidated Standard/Lite and Plus into **one unified `RAWviewer`** with a 5-tab **Settings** dialog (`Cmd+,` / `Ctrl+,`): General, Gallery & Workflow, Memory & Storage, **AI & Models**, and **Camera**. Per-feature built-in AI toggles (*Semantic Search*, *Face Detection & People*, *AI Masks*, *AI Export Enhance*) and one-click removal of any downloaded model (including MobileCLIP). **Settings → Camera** holds ColorChecker camera-body profiles. Import your own **Custom ONNX classification models** (`.onnx`, folder with `labels.txt`/`config.json`, or `.zip` — e.g. [SkySpotter](https://github.com/markyip/SkySpotter)) with optional Stage-1 AF-biased subject crop, per-model toggles (manual trigger by default), gallery search integration, and **Magic Wand (`✦`)** auto-sort into `<Label>/` subfolders with `.xmp` sidecar co-moving.
- **Computational Merges, Motion-Compensated HDR & Lens/Distortion** — **Focus Stacking** (pure-OpenCV Guided Filter, 16-bit dark sharpness), **HDR Merge** with **Motion-Compensated Deghosting** (DIS optical flow + temporal ghost-bleed suppression), **Panorama** (Spherical/Cylindrical/Planar), **HDR Panorama** live tuning dialog, **lensfunpy** distortion matching + manual distortion, anamorphic desqueeze, and full **Raster Develop** (JPEG/TIFF/WebP/PNG/BMP + XMP). ColorChecker calibration lives in **Settings → Camera**.
- **Adjust, gallery, and decode follow-ups** — After a jump in a 2,113-photo folder the gallery fills in about 0.35 s (was 2.2 s), and continuous scrolling stalls far less. The Adjust panel stays usable at minimum width and in light appearance. Oriented RAW edit bases are packed once so portrait settle stays responsive. Filmstrip and compare read memory cache on the UI thread. Returning to the gallery cancels leftover idle full-decode work. On 24 GB+ machines the app keeps more Adjust bases and unpack mosaics for A↔B revisit. Semantic search already uses Core ML on macOS; Apple Vision already runs subject masks on the Neural Engine. Live Adjust stays on the CPU so preview matches export.
- **Hybrid Rust Compute Core (`rust/rawviewer_core`) + LibRaw 202611** — 45 MP full-res CPU RAW decode **~5.9× faster** (`397 ms → 67.5 ms`), half-res **~4.9× faster**, 16-bit TIFF export **~1.9× faster**, dithered 8-bit encode **~4.7× faster**, **~40× lower peak intermediate RAM**, native **Nikon HE/HE\*** decoding via LibRaw 202611, and `nefx`/`crn` support.
- **Sharing, Pure-Qt Maps, MCP Live-Reload & Culling Tools** — Upgraded **macOS Share** (AirDrop JPEG + RAW, Messages, auto-detected WhatsApp/LINE/Signal/Telegram/WeChat with oriented edit-baked JPEG), pure-Qt slippy GPS maps + **Album Location Map (`Shift+M`)**, **Named People** clustering (`Shift+P` + `person:<name>`), RAW+JPEG pairing, **AI Upscale 2× Strength Slider (0–100%)**, headless **MCP server** (`src/rawviewer_mcp/`) with live debounced XMP reload, **In-App Language Switcher** (`English` / `繁體中文` / `日本語`), **True RAW Sensor Histogram**, **Focus Peaking (`V`)**, **Quick ±1 EV Check**, and **SHA-256 Verified Card Ingest (`Ctrl+Shift+I`)**.

See [Looking ahead](#looking-ahead) for remaining future roadmap items. Generative editing stays shelved.

---

## Get started

### Windows

1. Download **`RAWviewer_Setup.exe`** from [Releases](https://github.com/markyip/RAWviewer/releases/latest).
2. Complete the installer. There is **one edition**; setup detects an NVIDIA card and offers GPU RAW processing when it finds one. AI models are not part of setup: each AI feature downloads its own the first time you use it, and you can turn features off or remove models in **Settings → AI & Models** (`Ctrl+,`). See [Unified RAWviewer & Modular AI Models](#unified-rawviewer--modular-ai-models) below.
3. **Upgrading from an older version?** Optionally check **Clear existing cache** in the installer. That unlocks faster search/index defaults without deleting your photos or XMP files.
4. Launch **RAWviewer** from the Desktop shortcut.

Common photo formats get an **Open with** entry automatically. Uninstall any time from Settings → Apps. To clear cache later, run **`clear_cache.bat`** next to `RAWviewer.exe` in the install folder.

### macOS (15 Sequoia or newer)

1. Download the unified **`RAWviewer`** macOS zip from [Releases](https://github.com/markyip/RAWviewer/releases/latest) and double-click to extract it.
2. Open **Terminal** (Spotlight → type "Terminal"), type `cd ` (with a space), drag the extracted folder onto the Terminal window, and press Return.
3. Run the installer and follow the two dialogs (**Install**, then **Open**):

```bash
bash install_macos_app.sh
```

4. **Upgrading?** Clear cache once so search/index can use the newer, faster defaults (does not delete photos or XMP):
   - Double-click **Clear Cache.command** (right-click → Open → Open if macOS blocks it), or
   - In Terminal: `bash clear_macos_cache.sh`

RAWviewer is copied to your Applications folder. This one-time Terminal step is what lets macOS trust the app — after that it opens like any other app. To remove it later, use **`Uninstall RAWviewer.command`** from the same zip (dragging to Trash leaves cache files behind). See **Start Here.txt** in the zip for the full checklist.

### Linux (64-bit Intel and AMD)

1. Download **`RAWviewer-<version>-linux-x86_64.tar.gz`** from [Releases](https://github.com/markyip/RAWviewer/releases/latest) and extract it. It needs Ubuntu 22.04, Debian 12, Fedora 36 or newer.
2. In a terminal, in the extracted folder, run `bash install.sh`. It installs for you only and needs no administrator password.
3. Open **RAWviewer** from your applications menu.

To try it without installing, run `RAWviewer/RAWviewer` in the extracted folder. To remove it, run `bash ~/.local/opt/RAWviewer/uninstall.sh`.

**On-demand AI models:** AI features stay completely offline once downloaded. Built-in models download only when you use a feature (or click Download in **Settings → AI & Models**), and any model can be toggled off or deleted from disk at any time.

### Your first ten minutes

Open any folder of photos (drag it onto the window, or double-click a photo). Then:

| Key | Action |
|-----|--------|
| **← / →** | Previous / next photo |
| **Space** or double-click | Fit ↔ 100% zoom |
| **0–5** | Star rating (0 clears; bottom stars work too; persists to XMP & cache) |
| **↓** | Move to Discard folder |
| **C** | Compare selected photos side by side |
| **V** | Toggle Focus Peaking (sharp-edge highlight) |
| **[ / ] / \\** | Quick ±1 EV exposure check in single view (`\` resets; browse-only) |
| **E** | Open the Adjust (develop) panel |
| **Esc** | Cancel WB dropper / close Adjust / back to gallery |

That's the whole culling workflow. Everything else below is optional.

<details>
<summary><strong>All browsing &amp; gallery shortcuts</strong></summary>

Open a folder (menu, drag-and-drop, or double-click a photo). Scroll the **gallery**; click a thumbnail for full-screen view. On **large folders** (thousands of photos), the **Gallery** button appears once capture-time sorting finishes, so thumbnails are in shooting order; if metadata is already cached, sort is instant. In gallery view, drag the **size slider** in the bottom bar to change thumbnail size.

| Key | Action |
|-----|--------|
| **Space** / **Double-click** | Toggle fit-to-window / 100% zoom |
| **Pinch** / **Ctrl+scroll** | Zoom in or out |
| **←** / **→** | Previous / next image |
| **Scroll wheel** | Previous / next (single view, fit mode) |
| **0–5** | Star rating (**0** clears; bottom stars in single view too) |
| **↓** | Move to Discard folder (single view or gallery selection) |
| **Delete** | Delete image(s) |
| **Esc** | Gallery: clear selection → exit filters · Single view: cancel WB dropper → close Adjust → back to gallery |
| **Ctrl/Cmd+click** | Gallery: toggle selection |
| **Shift+click** | Gallery: select range (visible order) |
| **↑** | Gallery: scroll up · Compare: promote candidate |
| **C** | Toggle Compare mode on/off (requires multiple images selected; in Adjust: split compare) |
| **E** | Show / hide **Adjust** panel |
| **G** | Cycle composition guide |
| **H** | Show / hide histogram (**double-click** card to toggle **RAW 12-EV sensor histogram**) |
| **J** | Toggle highlight/shadow clipping overlay |
| **V** | Toggle **Focus Peaking** sharp-edge overlay (single view & Compare) |
| **[ / ] / \\** | Quick **±1 EV** exposure check in single view (`\` resets; browse-only) |
| **P** | Toggle RAW recovery preview — LibRaw Reconstruct + local polish (RAW/DNG, session only; fit-only). Not the Adjust Highlights/Shadows sliders. |
| **F** | Show / hide focus overlay (supported files) |
| **M** | Show / hide GPS map overlay (single view, geotagged photos) |
| **Ctrl+Shift+I** | **File → Ingest from Card…** (SHA-256 verified copy into dated folders) |

**Gallery rating filter:** use the bottom **stars** to show only photos rated N★ and above.

**Burst grouping** is optional and **off** by default (needs **3+** frames). Use **File → Rank Burst by Sharpness** to score frames by AF/center sharpness and pick the sharpest cover automatically.

**Single-view workflow toggle:** switch between **Embedded JPEG (Fast)** and **RAW (High Quality)** rendering. **Recovery preview (P)** uses Reconstruct + local polish to judge extreme contrast. It is not the Highlights/Shadows sliders (those compress/lift scene-linear luminance and cannot restore hue in fully blown whites).

**Share:** bottom **Share / Open** button (AirDrop JPEG/RAW, Messages, WhatsApp/LINE/Signal/Telegram/WeChat with edit-baked JPEG, Copy Photo, Share to AI Agent), or drag gallery / film-strip thumbnails out.

</details>

<details>
<summary><strong>Compare-mode shortcuts</strong></summary>

* **← / →** — Previous / next candidate image
* **↑** — Promote candidate (right pane) to selected (left pane)
* **↓** — Reject candidate and move it to Discard folder (Shift+↓ to reject select)
* **Delete** — Delete candidate image to Recycle Bin/Trash (Shift+Delete to delete select)
* **Space** — Toggle synchronized zoom across both panes (with **F** focus overlays on: zoom each pane to its own focus point)
* **F** — Show / hide focus overlays on both panes
* **J** — Toggle exposure clipping overlay on both panes
* **G** — Cycle composition grid guide on both panes
* **C** / **Esc** — Exit Compare mode

</details>

<details>
<summary><strong>Adjust (develop) shortcuts</strong></summary>

While the Adjust panel is open (**E**):

| Key | Action |
|-----|--------|
| **E** / **Esc** | Close Adjust (returns to browse mode) |
| **D** / **B** / **X** / **H** | Hold to paint **Dodge** / **Burn** / **Eraser** / **Heal** — sweep the pointer, no mouse button. Releasing puts the tool away |
| **P** | With **Masks** open: arm/paint into the selected mask (**X** erases; hold **Alt/Option** to temporarily flip Paint ↔ Erase). In browse (Adjust closed), **P** is still the Reconstruct *preview* — Auto does not bake that |
| **O** | Show / hide the mask overlay (right-click Overlay for its colour); **I** inverts mask |
| **Two-finger scroll** | Change **Brush Size** when a brush is armed (**Ctrl+scroll** still zooms) |
| **←** / **→** | Nudge the focused slider (or previous/next image if none focused) |
| **Ctrl/Cmd+Z** / **Ctrl/Cmd+Shift+Z** | Undo / Redo last edit or mask step (up to 50 per photo, until you quit; also **Ctrl+Y** on Windows, or the arrows at the foot of the icon column) |
| **Space** / **Double-click** | Fit / 100% zoom |
| **J** / **G** / **F** | Clipping / composition guide / focus overlay (same as browse) |

**The panel:** click an icon to show that tool. The arrows at the foot of the column, or the lit icon, fold the panel to its icons and open it again; a crop or brush in progress carries on while it is folded. Drag the floating panel anywhere by its header or icon column; its icons move to the side you drop it on. The button above the arrows puts it beside the photo, on that same side. Put the icons in your own order in **Settings → General → Adjust tools**. On a wide photo the floating panel can cover the right-hand crop corners: fold it or drag it. Prefer the old scrolling list? Choose **Classic list** in **Settings → General → Adjust panel**.

Notes: **Effect Strength** applies only to Dodge/Burn; Heal uses **Size** and **Flow** at full inpaint strength. **Brush Feather** sets edge softness for every brush — 0 is a hard circle, 100 fades from the centre. The panel's tool buttons arm persistently if you would rather not hold a key. Browse-only keys (**M**, **P**, histogram **H**) do not apply while Adjust is open — **H** arms Heal instead. By default, edits render inside the Adjust panel and browsing shows original pixels; every edit is written to an XMP sidecar next to the RAW.

</details>

<details>
<summary><strong>Search — how to find photos</strong></summary>

Open gallery search and type words separated by spaces. **No special syntax needed for most things** — a place, camera, lens, filename, or a date like `2024` / `2024-05` just works. Use `key:value` when you want to force a field or compare numbers.

| Kind | Example |
|------|---------|
| Place | `tokyo` · `Taipei` · `hong kong` · `city:tokyo` · `country:jp` |
| Camera / lens | `sony` · `canon` · `70-200` · `camera:canon` · `lens:70-200` |
| File name | `_dsc` · `IMG_1234` · `filename:_dsc` |
| Date | `2024` · `2024-05` · `date:2024-05` |
| ISO / year (comparison) | `iso<=800` · `iso under 800` · `year>=2024` |
| Format | `format:raw` · `format:jpeg` · `format:cr3` |
| GPS / faces / blinks | `has:gps` · `has:face` · `no:face` · `person:Alice` · `has:blink` · `no:blink` |
| Free text + custom labels | `jet takeoff camera:sony iso<800` *(AI semantic search + imported Custom Model labels)* |

Place names work offline: a built-in database of 100,000+ cities and landmarks resolves your photos' GPS into searchable places during background indexing.

Click the floating top **Search** pill to open the **Smart Facets Drawer** — it surfaces detected **People** faces (plus a 1-click **Scan Faces in Folder** button), **Places**, **Custom Model** labels, and quick filter chips. Semantic and face indexing run in the background when enabled in **Settings → AI & Models**; switching folders cancels indexing for the old one.

</details>

---

## Unified RAWviewer & Modular AI Models

Starting in **4.0**, the former **Standard (Lite)** and **Plus** builds are consolidated into **one unified `RAWviewer`**. You never have to reinstall to switch editions: open **Settings → AI & Models** (`Cmd+,` / `Ctrl+,`) to toggle individual AI features on or off and remove any downloaded weights to reclaim disk space.

| Module (toggleable in Settings) | What it unlocks | Storage / Backend |
|---|---|---|
| **Core Viewer, Cull & Adjust** *(always on)* | Gallery, scroll date bubble, Compare, star ratings, GPS maps, metadata search, Lightroom-grade & Face/Portrait masks (0 MB on macOS), merges, export | Included · Rust + CPU Fast RAW |
| **Semantic Search** | Natural-language photo search (`sunset on beach`) | MobileCLIP ONNX (~150 MB, removable) |
| **Face Detection & People** | Face clustering (`Shift+P`), `person:<name>`, Smart Facets face avatars, blink detection | Apple Vision (0 MB on macOS) / ONNX + YuNet |
| **AI Masks** | Subject, Sky, Depth (Depth Anything V2 Small), Interactive Click (MobileSAM) | Apple Vision (0 MB Subject on macOS) + on-demand ONNX |
| **AI Export Enhance** | SCUNet AI noise reduction + Real-ESRGAN 2× upscale (with 0–100% strength slider) | On-demand ONNX (~100 MB+, removable) |
| **Custom ONNX Models** | Import `.onnx` / model folder / `.zip` classifiers (e.g. [SkySpotter](https://github.com/markyip/SkySpotter)); manual trigger by default + **Magic Wand (`✦`)** auto-sort into `<Label>/` folders | User-managed in `~/.rawviewer/custom_models/` |

**No PyTorch required.** All built-in and custom AI models run locally through ONNX Runtime (Core ML on macOS, DirectML/CPU on Windows, CPU on Linux) or native Apple Vision on macOS. Optional NVIDIA CuPy GPU demosaic remains available for Windows CUDA builds (`~1.25–1.4×` faster single-frame HQ demosaic).


## Cameras & formats

**RAW from all major brands:** Canon (CR2/CR3/CRN), Nikon (NEF/NEFX), Sony (ARW), Fujifilm (RAF), Olympus (ORF), Panasonic (RW2), Adobe DNG, and most other cameras. **Also:** JPEG, TIFF, HEIF/HEIC/AVIF, WebP, PNG, BMP, and animated GIF / WebP.

**Nikon High Efficiency (HE/HE*) NEFs** decode natively from sensor data with **LibRaw 202611** builds, and also fall back cleanly to the embedded preview (properly inverse-BT.709 linearized for Adjust and export) if an older LibRaw is used. Standard and lossless NEFs develop from sensor data as usual.

**HDR stills** (HEIC / HEIF / AVIF / HDR TIFF) are tone-mapped to standard brightness so browsing stays fast.

<details>
<summary><strong>Which cameras show the focus point (F)</strong></summary>

| Brand | Support |
|-------|---------|
| Canon CR2/CR3, Nikon NEF, Sony ARW, Fujifilm RAF, Olympus ORF, Panasonic RW2 | Yes |
| JPEG / TIFF / HEIF | Sometimes (when the camera records a subject area) |
| Hasselblad 3FR, Pentax PEF, Samsung SRW, Sigma X3F | No |
| Typical Adobe DNG | Usually no |

</details>

## Maps & places

Press **M** on any geotagged photo to see where it was taken on an interactive map; click the coordinate badge to open Google Maps. Place names are resolved offline, so you can search `tokyo` or `city:taipei` without an internet connection.

To map an entire album at once, or add locations to photos that don't have GPS, see the companion app **[LocateIt](https://github.com/markyip/LocateIt)**.

## Your photos stay yours

RAWviewer has no account and no tracking, and it never uploads your photos on its own. Search, place names, and the built-in AI features all run on your computer. It uses the network only for:

- **Update check:** on launch it asks GitHub for the latest version number. It sends RAWviewer's own version, nothing about you or your photos. Turn it off with **Settings → General → Automatically check for new releases on launch**.
- **AI models:** each is downloaded once, when you first use its feature.
- **Map tiles:** when you open the map, the map service sees which area you look at.
- **Sharing, when you choose it:** **Share to AI agent** and **Edit this folder with AI…** hand previews of the photos (at most 2048 px, without location), your instructions, and the edit settings to the AI assistant you pick, such as Claude Code, Gemini CLI or Cursor. That assistant usually sends them to its own company's servers, under that company's terms. The original files are not handed over.

A local thumbnail cache speeds up the gallery; it stays on your machine and cleans itself up after 30 days of inactivity.

### Upgrading from an older version

Most caches keep working after an update. Stale thumbnails and EXIF rows refresh **automatically** the first time you reopen a folder (may feel slower once).

**Search / indexing speed** is different: if you already have a `~/.rawviewer_cache` from before version 3, RAWviewer keeps the older (safer) performance mode so upgrades stay predictable. To unlock the newer, faster defaults:

1. Quit RAWviewer.
2. **Windows:** check **Clear existing cache** in the Setup wizard when reinstalling/upgrading, or run **`clear_cache.bat`** next to `RAWviewer.exe`.
   **macOS:** double-click **Clear Cache.command** from the release zip (or `bash clear_macos_cache.sh`).
3. Reopen your folder — the first index pass rebuilds cache; after that you get the improved performance.

This clears local cache and session state only — **not** your photos or XMP sidecars. Alternatively set `RAWVIEWER_PERF_V2=1` without wiping cache (advanced).

---

## Troubleshooting

**Requirements:** Windows 10+ · macOS 15+ · Linux (Ubuntu 22.04, Debian 12, Fedora 36 or newer) · 8 GB RAM (16 GB+ recommended for AI search in large folders).

<details>
<summary><strong>All platforms</strong></summary>

| Problem | What to do |
|---------|------------|
| GPS map not showing | Press **M** in single-image view; the map only appears when the photo has embedded GPS coordinates |
| HDR HEIC/TIFF looks flat or too dark | HDR stills are tone-mapped to standard brightness by design |
| **P** / **J** no effect | **P**/**J** are RAW/DNG single view only; **P** is a fit-only Reconstruct preview, not the Highlights/Shadows sliders |
| Gallery slow on a huge folder (first open) | Normal — RAWviewer waits for capture-time sorting so gallery order is correct; instant when metadata is cached |
| Upgraded but search / gallery still feels slow | Run **`clear_cache`** once (see [Upgrading from an older version](#upgrading-from-an-older-version)), then reopen the folder |

To clear cache: **`scripts\Launch\windows\clear_cache.bat`** (Windows) · **`scripts/Launch/macos/clear_cache.sh`** (Mac)

</details>

<details>
<summary><strong>Windows</strong></summary>

| Problem | What to do |
|---------|------------|
| SmartScreen warning | More info → Run anyway |
| Slow AI search | On Windows, AI features run on any modern GPU through DirectML, NVIDIA cards included. The installer's **NVIDIA GPU** option can speed up RAW processing on a PC with a slower processor (a modern one is often as fast), not search; its **CUDA for AI** option also helps search a little |
| "CUDA could not start" | AI features keep working on DirectML. Update the NVIDIA driver, or run setup again with the **CUDA for AI** option ticked |
| Installer stays on "Downloading components" | This can take several minutes. Check firewall, VPN, or proxy if it fails |
| Opened Setup again instead of the app | Launch **RAWviewer** from the Desktop shortcut — not **`RAWviewer_Setup.exe`** |
| AI search missing after install | Open gallery **Search** → accept the download prompt |
| RAWviewer not in Open with | **Settings → General → Explorer → Repair "Open with"**, or re-run the installer |
| Gallery stutters while Defender scans | Add a Defender exclusion for the cache folder `%USERPROFILE%\.rawviewer_cache` (Windows Security → Virus & threat protection → Manage settings → Exclusions). It holds only thumbnails and the search index; your photos stay scanned |
| Leftover cache after uninstall | Run **`uninstall.bat`** again, or delete `%USERPROFILE%\.rawviewer_cache` manually |
| Out of memory during AI indexing | On 8 GB PCs, turn off **Semantic Search** in **Settings → AI & Models**, or see [memory tuning](docs/DEVELOPING.md#automatic-memory-tuning) |
| Low-RAM PC OOMs when relaunch restores the last folder | Restoring the last folder/file is **intentional**. On 8 GB PCs under pressure, opt out with `RAWVIEWER_DISABLE_SESSION_RESTORE=1` |
| RAW always shows demosaic, not embedded JPEG | Switch to **Embedded JPEG workflow** |
| Crash | Normal runs do **not** write session logs. Enable file logging with `RAWVIEWER_FILE_LOG=1` or **`run_with_debug_log.bat`**, then check `%LOCALAPPDATA%\RAWviewer\logs\` |
| Need a freeze / gallery log from the **installed** app | Double-click **`run_with_debug_log.bat`** next to `RAWviewer.exe` (or from the repo root). Reproduce the issue, quit, then send `%LOCALAPPDATA%\RAWviewer\logs\rawviewer_latest.log` |

</details>

<details>
<summary><strong>macOS</strong></summary>

| Problem | What to do |
|---------|------------|
| macOS blocks the app ("damaged" / won't open) | In the extracted folder, run `bash install_macos_app.sh` (see install steps above) |
| `bash: command not found` | Type `cd `, drag the extracted folder onto Terminal, press Return, then run the command again |
| Can't read Desktop/Documents | System Settings → Privacy → **Full Disk Access** → add RAWviewer |
| Search says models missing | Open gallery search and click **Download** when prompted (needs internet once) |
| No **AI denoise** in Export menu | Turn on **AI Export Enhance** in **Settings → AI & Models**. The first AI denoise or upscale export downloads its model (about 70–120 MB, needs internet once) |
| Download failed (SSL / certificate error) | On a corporate VPN or proxy, add your organization's root certificate to **Keychain Access** and set it to **Always Trust** |
| Need to uninstall completely | Use **`Uninstall RAWviewer.command`** from the release zip — not Trash alone |
| Uninstall scripts missing | Re-download the release zip from [Releases](https://github.com/markyip/RAWviewer/releases/latest); scripts are inside the extracted folder |
| "Out of memory" / heavy swap during indexing | On 8 GB Macs, turn off **Semantic Search** in **Settings → AI & Models** or wait for indexing to finish; see [memory tuning](docs/DEVELOPING.md#automatic-memory-tuning) |
| Killed on relaunch (`Killed: 9` in Terminal) | Session restore (reopen last folder) is **by design**. On 8 GB Macs under jetsam pressure, try `RAWVIEWER_DISABLE_SESSION_RESTORE=1` (opt-out), or `RAWVIEWER_ENABLE_SEMANTIC_SEARCH=0` |
| Gallery still stutters on a huge folder | Run **`clear_cache.sh`** and reopen the folder |

</details>

---

## Looking ahead

### Shipped in 4.0

| Area | Status | Notes |
|------|--------|-------|
| **Masks tab + AI Segmentation** | Shipped | Brush, luminance, colour, invert, grouping (with Add/Subtract components, component paint/erase/dup/delete, Undo + Redo); **macOS Apple Vision** instant multi-instance subject picker (0 MB), **Depth Anything V2 Small**, **MobileSAM + negative clicks (`Right-click` / `Alt+click`)**, **Guided Filter edge-snap** |
| **Adjust panel & editing tools** | Shipped | Icon layout (floating or beside the photo) or classic list; Color Grading, Point Color, Texture, Grain, film negative, crop suggestions, Guided Upright, Find Dust, Versions, Favorites, `.cube` / `.3dl` / HaldCLUT looks |
| **Merges** — HDR, panorama, panorama HDR, focus stack | Shipped | Pure-OpenCV Guided Filter focus stack, scene-luma HDR + deghosting, Spherical/Cylindrical/Planar panorama, live HDR Panorama tuning dialog |
| **Raster develop & Lens / Distortion** | Shipped | JPEG / TIFF / WebP / PNG / BMP + XMP; native LibRaw 202611 Nikon HE/HE\*; lensfunpy + manual distortion + anamorphic desqueeze. ColorChecker profiles live in **Settings → Camera** |
| **Share & Maps** | Shipped | Upgraded macOS Share (AirDrop JPEG + RAW, Messages, auto-detected WhatsApp/LINE/Signal/Telegram/WeChat); pure-Qt slippy map + Album Location Map (`Shift+M`) |
| **AI Upscale 2× + Strength Slider** | Shipped | User-facing 0–100% Real-ESRGAN blend slider in Export Options & Export Queue |
| **Organization & Export** | Shipped | Named People face clustering (`Shift+P` + `person:<name>`), Color labels / keywords, RAW+JPEG pairing, Cold-folder edited tile regen, Export template / GPS strip / watermark / queue |
| **Headless MCP + Live-Reload** | Shipped | Debounced `QFileSystemWatcher` reloads external XMP edits live into Adjust + rebakes gallery/filmstrip tiles |
| **In-app UI Language Switcher** | Shipped | Live `File → Language` switching (`English` / `繁體中文` / `日本語` / System Default) + auto-retranslated dialogs + Windows frameless titlebar `☰` menu |

### Still not done

| Rank | Item | Feasibility | Effort | Notes |
|------|------|-------------|--------|-------|
| 1 | **Generative editing via a local server** | **High** | S | **Shelved** in-app. Backend parked on `generative-editing`. Revival is a local OpenAI-compatible `/v1/images/edits` server, not an embedded 6–7 GB model |
| 2 | **DNG export / round-trip** | **Medium** | L | Writer removed 2026-07; needs a real DNG path, not a stub |
| 3 | **Windows HDR display path** | **Medium** | L | macOS EDR was removed for Fast RAW speed; Windows stays SDR tone-map |
| 4 | **Restore macOS EDR alongside Fast RAW** | **Low–Medium** | L | Previously fought the fast load pipeline |
| 5 | **VLM-assisted Auto** | **Low–Medium** | L | Product Auto is WB + Light + straighten only — no pixel/VLM look. A vision-model Auto is out of scope |
| 6 | **Google Drive browse / edit / XMP sync** | **Medium** | L | Local cache sync + OAuth; not started |

**Current limits (not a wishlist):**
- **No memory-tier picker** — RAM caps are automatic.
- **AI weights on first use** — ONNX mask/upscale weights download on demand (macOS Smart Object uses native Apple Vision at 0 MB); watermarks apply to JPEG/WebP; Apply to Burst Group copies tone / colour / noise, not crop, dodge/heal, or local masks.

---

## For developers

Build scripts, environment variables, memory tuning, and architecture notes: **[docs/DEVELOPING.md](docs/DEVELOPING.md)**. Launch helpers live under **[`scripts/Launch/`](scripts/Launch/README.md)** (`windows/` · `macos/` · `macos/release/`). Pull requests welcome.

### Build from source (summary)

| Platform | Command | Output |
|----------|---------|--------|
| **Windows** | `scripts\Launch\windows\build_windows.bat` | `dist/RAWviewer_Setup.exe` (one edition; NVIDIA GPU support detected at install) |
| **macOS Plus** | `./scripts/Launch/macos/build_macos_full.sh` | `dist/RAWviewer.app` + release zip |
| **macOS Standard** | `./scripts/Launch/macos/build_macos_lite.sh` | `dist/RAWviewer_Lite.app` + release zip |
| **Linux** | `pixi run python build.py --profile full --skip-deps` ([details](scripts/Launch/README.md)) | `dist/RAWviewer-<version>-linux-x86_64.tar.gz` |

Day-to-day without packaging: `pixi install && pixi run build-rust && pixi run start` (running from source works without the Rust hybrid core, only slower; `build.py` requires an up-to-date one), or `scripts\Launch\windows\run_debug.bat menu` / `./scripts/Launch/macos/launch_dev_full.sh`.

With an NVIDIA card, the Windows installer can add `cupy-cuda12x` and the NVIDIA files it needs (about 350 MB, no CUDA toolkit required) for GPU demosaic. This option is unticked because a modern processor is often as fast; it can help on a PC with a slower one. Without it, RAWviewer uses CPU Fast RAW. AI features use ONNX DirectML on Windows, falling back to the CPU, and Core ML search on macOS. On NVIDIA PCs, setup can also add **CUDA for AI features** (unticked, about 2.2 GB, or 0.4 GB when the CUDA 12 toolkit and cuDNN 9 already on the PC work with it): much faster AI masks and AI denoise, slower AI upscale. If CUDA cannot start, RAWviewer warns you and uses DirectML.

## Support

1. Check [Troubleshooting](#troubleshooting) above
2. Search [existing issues](https://github.com/markyip/RAWviewer/issues)
3. Open a new issue with OS version, steps, and logs if possible

## Credits

RAWviewer stands on excellent open-source work, including:

- **[LibRaw](https://www.libraw.org/)** / **[rawpy](https://github.com/letmaik/rawpy)** — RAW decoding
- **[MobileCLIP](https://github.com/apple/ml-mobileclip)** (Apple) — on-device photo-description search
- **[Qt / PyQt6](https://www.riverbankcomputing.com/software/pyqt/)** — application framework
- **[CuPy](https://cupy.dev/)** — optional NVIDIA GPU demosaic on Windows
- **[onnxruntime](https://onnxruntime.ai/)** — AI model inference

## License

MIT — see [LICENSE](LICENSE).

## ☕ Buy me a coffee

If RAWviewer helps your workflow, you can [buy me a coffee](https://www.buymeacoffee.com/markyip).

---

**Enjoy your photos.** 📸
