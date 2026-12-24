# RAWviewer 3.2.0 — manual test plan

A manual walkthrough for testers. The automated suites are in [`TEST_PLAN.md`](TEST_PLAN.md); run them first with `./testplan/run_all.sh`. Every section below lists what a script **cannot** check: how things look and feel, real cameras, other apps opening our files, and Windows.

**Baseline:** 3.1.x on the same machine.
**Record:** OS and version, CPU/GPU, RAM, build (`pixi run start` or packaged app), and where each test folder lives (internal SSD, USB, NAS).

**Locked product rules (fail if violated):**

- Nothing leaves the machine unless the user clicks Share or Download, or hands photos to an AI assistant. Search, OCR, denoise and face scanning are all on-device.
- Edits never touch the original file; settings live in the `.xmp` sidecar.
- An exported edit matches the on-screen preview and is full resolution.
- macOS 15 or later only (`LSMinimumSystemVersion` 15.0): on 14, macOS itself refuses to open it with its standard "requires a newer version of macOS" alert.

**Severity:** **S1**: data loss, crash, or a file other apps can't open. **S2**: feature wrong or missing. **S3**: cosmetic or slow.

---

## 0. Test media

| Folder | Contents |
|---|---|
| **Mixed RAW** | 500+ files: Canon CR3, Sony ARW, Nikon NEF (including HE/HE\* if available), Fuji RAF (X-Trans: X-T4/X-T5/X100VI), DNG, plus JPEG/HEIC from a phone |
| **Burst** | 20–40 frames of the same scene, some with closed eyes |
| **Text** | Photos of signs, menus, documents, at least one in Chinese or Japanese |
| **Travel** | Geotagged photos (landmarks, cities) for place search and Map |
| **Low light** | High-ISO RAW (≥6400) of one static scene, 5+ frames on a tripod (noise stack) |
| **Card** | An SD/CF card (or a disk image) with DCIM, mixed JPEG+RAW, videos, a few already-imported files |
| **Duplicates** | The same photo copied, re-saved as JPEG, resized, and a near-identical burst frame, spread across two folders |

---

## 1. Install and launch

| | |
|---|---|
| **Steps** | Install the packaged app on macOS 15 and 26. Launch from Finder, then from Terminal (`open -a RAWviewer`). On macOS 14, if available, try to launch. Open a folder; quit; relaunch (session restore). |
| **Expected** | Splash, then the last folder restored. No "damaged app" or Gatekeeper loop on a notarized build. On macOS 14, Finder shows the system's "newer version of macOS" alert (the app never starts). |
| **Fail** | Crash on launch; blank window; session not restored; Python traceback dialog. |

---

## 2. Browsing and navigation (regression)

| | |
|---|---|
| **Steps** | **Mixed RAW**: arrow through 30+ files fast; hold an arrow key; jump Home/End. Gallery: fast trackpad scroll, drag the scrollbar, drag the **timeline scrubber** on the right (dates should appear). Zoom: pinch, Z, double-click 100%, pan at 100% and 400% with trackpad and mouse. |
| **Expected** | No stuck preview; full resolution arrives after a pause; zoom stays centred under the cursor; panning speed feels proportional, with no runaway acceleration. The scrubber's date label follows the thumb and lands on that date. |
| **Fail** | A photo stays blurry; the image jumps while zooming; the scrubber lands in the wrong month; the gallery has permanent grey tiles. |

---

## 3. Colour (RAW before/after edit)

| | |
|---|---|
| **Steps** | For each camera (Canon, Sony, Nikon HE, Fuji X-Trans): open single view, note the colour; press **E** (Adjust), touch nothing, compare; nudge Exposure +0.01 and back. Try the **Camera Match** curve and profile. Compare with Lightroom / Capture One / the camera JPEG if you have them. |
| **Expected** | Opening Adjust doesn't visibly shift colour or brightness. Camera Match is close to the camera JPEG (skin, sky, foliage). X-Trans shows no maze or worm artefacts at 100%. Nikon HE files open (not a black or grey frame). **Settings → Camera** (or **Tools → Camera Color Calibration…**) opens ColorChecker. After saving a profile, a later photo from the same body picks it up. Adjust shows the profile banner and **Remove**. |
| **Fail** | A colour jump when entering Adjust; a magenta or green cast; X-Trans artefacts; an HE file fails to open. ColorChecker controls appear on the Adjust panel. |

### 3a. Adjust panel layouts

| | |
|---|---|
| **Steps** | In **Settings → General → Adjust panel**, try all three layouts. In both icon layouts, click through every icon; click the lit icon to fold and another to open; drag the floating panel; switch sides. Start a crop, fold the panel, finish the crop. Paint a mask with the panel folded. Make three edits, then use the undo and redo buttons. Repeat in Traditional Chinese and Japanese. |
| **Expected** | One tool at a time, with nothing cut off. The photo keeps its place while the panel folds. A crop or brush carries on while folded. Undo and redo grey out when there is nothing left. **Classic list** has every tool too. |
| **Fail** | A tool missing from a layout; the panel off-screen; a click on the panel reaching the photo; an edited photo flashing back to the unedited one. |

---

## 4. Focus-point overlay (F)

| | |
|---|---|
| **Steps** | Single view, press **F** on: Canon CR3, Sony ARW, Nikon NEF, Fuji RAF (single point, zone, face/eye-detect AF). Rotate a portrait shot. Zoom to 100% with the overlay on. |
| **Expected** | The box sits where the camera focused (compare with the camera's playback or the maker's software). It stays correct on portrait-orientation files and moves with zoom/pan. Files without AF data show nothing (no box at 0,0). |
| **Fail** | The box is mirrored or rotated wrong on portrait shots; a box appears on files with no AF data. |

---

## 5. Vectorscope (Shift+H)

| | |
|---|---|
| **Steps** | Open the histogram, press **Shift+H** to switch to the vectorscope. Open a portrait, a blue-sky landscape and a neutral grey card. In Adjust, drag Saturation and HSL hue. |
| **Expected** | Skin tones cluster on the skin-tone line (between R and Y). The grey card sits at the centre. Blue sky points toward B. Updates live while dragging without stutter. Shift+H toggles back. |
| **Fail** | The trace is rotated (skin not on its line); it doesn't update in Adjust; dragging lags. |

---

## 6. Ingest from card (Ctrl+Shift+I)

| | |
|---|---|
| **Steps** | **Card**: File → **Ingest from Card…**. Try each filter: **File types** (RAW / JPEG / HEIF / Other, each with its count), **In-camera rating** (★+ … ★★★★★), **Colour label**, **Protected (locked) in camera only**, **Skip rejected (−1)**. Tick "Organize into YYYY-MM-DD capture-date subfolders" and "Verify every file with SHA-256". Eject the card mid-copy once. Re-run the same import. |
| **Expected** | "N of M photos will be copied" updates with each filter and matches what lands on disk. In-camera ratings and protect flags match the camera's playback. Copies are verified, and the summary lists any mismatch. Ejecting mid-copy leaves no half-written file under its final name and reports what failed. A second run skips files already copied. |
| **Fail** | Wrong count; a corrupt file accepted as OK; duplicates on re-import; a crash on eject. |

---

## 7. Find duplicates (File → Find Duplicates…)

| | |
|---|---|
| **Steps** | **Duplicates**: File → **Find Duplicates…** on both folders, with "Same picture, different file" and "Near-duplicates (Smart Search index)" ticked (identical files are always found). Run again with near-duplicates off, and with "Include subfolders". Repeat after switching Search model (§11) and re-indexing. |
| **Expected** | Byte-identical copies → *Identical*; re-saved or resized → *Visual*; burst frames → *Similar* (only for indexed folders). A RAW+JPEG pair of the same shot is **not** a duplicate. The report-only tool deletes nothing. With SigLIP 2 active, *Similar* groups bursts about as tightly as with MobileCLIP (no sudden flood of unrelated pairs). |
| **Fail** | RAW+JPEG pairs listed; unrelated photos grouped; any file moved or deleted. |

---

## 8. Linear DNG

### 8a. Noise-reduction stack

| | |
|---|---|
| **Steps** | **Low light**: select 5+ frames → right-click → **Stitch & Merge → Noise Reduction Stack…**, leave **Save as linear DNG** on. Then open the `NoiseStack_*.dng` in RAWviewer, **Lightroom Classic / Camera Raw**, **Capture One**, **Apple Photos / Preview**, and **darktable**. |
| **Expected** | All of them open it. Brightness matches the stacked preview within about ⅓ stop. White balance can be changed in Lightroom/ACR (it is a RAW). Capture date, camera, lens and exposure are present; GPS only if the source had it. Noise is visibly lower than in one source frame. Highlights that were clipped stay recoverable (no hard grey cap). |
| **Fail** | Any app refuses the file or shows it black, purple or 4× too bright; metadata missing; highlights clipped flat. |

### 8b. AI denoise to DNG

| | |
|---|---|
| **Steps** | High-ISO RAW → Adjust → AI Denoise menu → **Linear DNG (denoised RAW, unedited)**. Try with "Strip GPS from exported metadata" on (the default) and off in Export Options. Cancel one export halfway. Open the result as in 8a. |
| **Expected** | The default file name ends in `-Denoised.dng`. Detail is kept (no waxy skin, no smeared texture at 100%). Your edits are **not** baked in (it's an unedited RAW). GPS is absent when stripped. Cancel leaves no partial file. Takes under ~1 minute for 24–45 MP on Apple Silicon. |
| **Fail** | Edits baked in; a plastic look; GPS present when stripped; a partial file after cancel. |

---

## 9. AI denoise for JPEG / HEIC

| | |
|---|---|
| **Steps** | A noisy phone JPEG and a HEIC (night shot) → Adjust → AI Denoise → export JPEG and TIFF. Include a portrait-orientation HEIC. |
| **Expected** | Less noise, no colour shift, orientation correct, size unchanged. HEIC HDR/10-bit sources don't band. |
| **Fail** | Rotated output; a colour or brightness shift; banding in skies. |

---

## 10. Smart Search: words in photos (OCR) and places

| | |
|---|---|
| **Steps** | **Text** and **Travel**: open the folder, let indexing finish (the status shows "Text" progress). Search a word on a sign ("pharmacy"), a phrase ("open 24 hours"), a Chinese/Japanese word from a sign, a landmark name ("Tower Bridge"), and a word in no photo. Rename nothing; edit one photo in another app and search again. |
| **Expected** | Photos with the word appear even when the picture alone wouldn't match. Partial words don't match ("pharm" ≠ pharmacy). Stopwords alone ("the") return nothing special. An edited photo's text is re-read. A word in no photo returns no false hits from OCR. |
| **Fail** | Sign text not found; random photos returned for a missing word; indexing much slower than 3.1 (>0.5 s per photo for the text pass). |

---

## 11. Smart Search: multilingual model (SigLIP 2)

| | |
|---|---|
| **Steps** | Settings → AI & Models → **Search model: SigLIP 2 — multilingual** → OK. Search anything: accept the ~470 MB download prompt (it should name SigLIP 2, not MobileCLIP). Check the AI models table lists *Multilingual Search (SigLIP 2)* with its size, and that Delete removes it (the next search offers the download again). Let the folder re-index. Search the same things in English, Chinese, Japanese, Spanish, French ("dog on the beach" / "海灘上的狗" / "浜辺の犬" / "perro en la playa" / "chien sur la plage"; "sunset"/"日落"; "red bus"/"紅色巴士"). Switch back to MobileCLIP, search again, then switch to SigLIP 2 again. Turn Wi-Fi off and repeat one search. |
| **Expected** | The download shows progress and can be declined (search falls back to words/EXIF; nothing is marked as failed, so accepting later indexes everything). After re-indexing, translated queries share roughly half or more of the English top results (measured 5.8 of 10 on a 148-photo sample). Switching mid-index stops the old pass cleanly. Switching models never shows nonsense results mid-way: photos not yet re-indexed just don't match until they are. Switching back to a model used before is near-instant (only photos edited in between re-index). Works offline after the download. |
| **Fail** | Search returns random photos after switching; the download prompt says MobileCLIP / 150 MB for SigLIP; a re-index never finishes; it needs the network after downloading. |

**Compare (optional):** with MobileCLIP, Chinese and Japanese queries rank by words only; with SigLIP 2 they should find photos that have no text at all.

---

## 12. Faces, blinks, people

| | |
|---|---|
| **Steps** | **Burst**: Tools → **Scan Folder for Blinks / Closed Eyes…**; check the Blinks facet in the search drawer. Adjust → Masks → **Face / Portrait** (skin, eyes, lips, hair, teeth…). People… on a family folder. |
| **Expected** | Closed-eye frames are flagged, open-eye frames are not (squints may vary). Face masks follow the face at the correct position on portrait-orientation files. People clusters group the same person. |
| **Fail** | Masks offset or flipped; every frame flagged as blink; People merges different people. |

---

## 13. Search drawer, facets, custom models

| | |
|---|---|
| **Steps** | Open the floating Search & Smart Facets drawer; combine a text query with a People, Place and Label facet and a date range from the scrubber. Settings → AI & Models → **+ Add Model…** (a SkySpotter-style ONNX classifier) → Run on Folder → filter by its class. |
| **Expected** | Facets combine (AND), counts update, clearing restores the full folder. The drawer is translucent and doesn't block scrolling. The custom model's classes appear as labels. |
| **Fail** | Facet counts wrong; results stuck after clearing; a custom model crashes the app. |

---

## 14. XMP and other apps

| | |
|---|---|
| **Steps** | Rate, colour-label and keyword 10 photos. Open the folder in Lightroom Classic (Read Metadata from File), Bridge, Capture One, darktable. Then edit ratings in Lightroom, save metadata, return to RAWviewer. |
| **Expected** | Stars, labels and keywords show up in the other apps and come back. RAWviewer's own edit settings don't break Lightroom's (it ignores or keeps them). |
| **Fail** | Ratings lost; Lightroom shows a broken develop state; keywords duplicated. |

---

## 15. Share (macOS)

| | |
|---|---|
| **Steps** | Right-click a photo → **Share…** (system share sheet): Messages, Mail, AirDrop, Notes. Edited RAW and multi-select (5 photos). |
| **Expected** | The native sheet appears next to the photo. An edited RAW is shared as a rendered JPEG with the edit, not the raw file. Multi-select shares all of them. |
| **Fail** | An empty share; the unedited RAW sent; the sheet opens on the wrong screen. |

---

## 16. Windows (written for Windows, **not yet run on Windows**; test everything here)

| | |
|---|---|
| **Install** | Run the installer; launch from the Start menu. Right-click a RAW in Explorer → **Open with** → RAWviewer is listed. Settings → General → Explorer: **Remove from "Open with"**, check it's gone; **Repair "Open with"**, check it's back. Uninstall: no RAWviewer entries left, other apps' associations intact. |
| **Share** | Right-click → Share… opens the Windows share sheet (single photo). Multi-select copies all paths to the clipboard with a message. If the share helper is missing, it falls back to copying the path (no error dialog). |
| **DPI** | Two monitors at different scaling (100% and 150%/200%). Drag the window between them in single view and gallery. Change scaling in Settings while the app is open. |
| **Expected (DPI)** | After about 0.1 s the image re-fits sharply and gallery tiles re-flow; no blurry or half-size image, no clipped toolbar. |
| **Defender** | First folder scan with Defender on: if the gallery stutters, add the exclusion from the README (`%USERPROFILE%\.rawviewer_cache`) and confirm it helps and that this is where the cache really is. |
| **OCR** | Default: off on Windows. With `RAWVIEWER_SEARCH_OCR=1`, sign text becomes searchable (Windows.Media.Ocr). |
| **AI** | AI Denoise uses SCUNet on Windows; GPU via DirectML/CUDA if present. Search model switch (§11) works the same. |
| **CI** | The GitHub Actions *Windows* workflow is green on the PR. |
| **Fail** | "Open with" missing after repair; registry keys from other apps removed; a crash on monitor change; share does nothing. |

---

## 17. Performance spot-checks

| | |
|---|---|
| **Steps** | Time with a stopwatch on **Mixed RAW** (500 files, cold cache after reboot): first gallery fill; indexing (semantic + text) for 500 photos with MobileCLIP and with SigLIP 2; AI denoise of one 45 MP RAW; noise stack of 5 frames. Then open a **portrait** RAW, press **E**, drag Exposure, and release. Switch back to gallery while a photo is still upgrading to full resolution. |
| **Reference (Apple Silicon, rough, record yours)** | Measured on an M-series Mac during development: SigLIP 2 image embedding ~0.22 s/photo vs MobileCLIP Core ML ~0.32 s; OCR ~0.2–0.25 s/photo; NAFNet denoise of a 26 MP X-T4 RAF to DNG 38 s. Packed portrait Adjust drag resize is about 12 ms on a 16 GB M1 with the 2560 edit-base cap. Gallery fill and the noise stack were not timed: record them. |
| **Fail** | Any UI freeze over 1 s while indexing; indexing more than 2× slower than 3.1 with the same model; numbers far off the reference above on similar hardware. Portrait Adjust drag feels stuck, or returning to gallery still kicks a leftover full decode of the previous photo. |

---

## 18. AI assistants

Use a **copy** of 10–20 RAW photos from two or three scenes, some already edited, cropped or rated.

| | |
|---|---|
| **Steps** | Right-click a photo → **Share to AI agent**, with each assistant you have. Then **Tools → Edit this folder with AI…**. When it's done, look at the gallery, open a few photos in Adjust, and run **Tools → Undo AI edits…**. |
| **Expected** | The assistant finds the `rawviewer` tools and edits without further setup. Photos of one scene end up alike in brightness and colour. Crops, masks and stars stay. Gallery tiles match Adjust. Undo brings back every photo except those you changed afterwards. |
| **Fail** | The assistant reports no tools; a RAW is pushed far too bright; a photo you didn't share is touched; an edit is lost after undo. |

---

## 19. Uninstall

| | |
|---|---|
| **Steps** | Put a file of your own in the install folder. Save a look and a preset. Run **Uninstall RAWviewer** (macOS) or uninstall from Windows Settings; once keep your content, once remove it. Run **Clear Cache** separately. |
| **Expected** | Only RAWviewer's own files go, downloaded AI models and caches included. It asks before deleting looks, presets and settings. Clear Cache keeps names given to people. |
| **Fail** | Your own file is gone; looks are deleted without asking; several GB of models stay behind. |

---

## 20. Sign-off

| Area | macOS 15 | macOS 26 | Windows 11 | Notes |
|---|---|---|---|---|
| 1–3 Launch, browse, colour | | | | |
| 4–5 AF overlay, vectorscope | | | | |
| 6–7 Ingest, duplicates | | | | |
| 8–9 Linear DNG, denoise | | | | |
| 10–11 OCR, multilingual | | | | |
| 12–15 Faces, drawer, XMP, share | | | | |
| 16 Windows | n/a | n/a | | |
| 17 Performance | | | | |
| 18–19 AI assistants, uninstall | | | | |
