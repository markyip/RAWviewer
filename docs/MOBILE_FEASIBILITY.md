# RAWviewer on Android and iPad

**Last updated:** 24 December 2026. This was a feasibility study; both apps now exist. It keeps the decisions, the rules
the three apps share, and the risks. What each app can do is listed in its own repository:

- `rawviewer-android`: `docs/MOBILE_EDITING_ROADMAP.md` (Kotlin, Compose, OpenGL ES)
- `rawviewer-ipad`: `README.md` (Swift, SwiftUI, Metal; iPadOS 17.5 and later)

---

## 1. Decisions

| Question | Decision | Why |
|---|---|---|
| Package the desktop app? | No | PyQt6 and the scientific Python packages have no usable route to iPadOS, iOS does not allow extra processes, and it would be a desktop window on a touch screen |
| One shared interface (Flutter, Compose Multiplatform…)? | No | The hard parts are RAW decoding and the graphics code, which stay separate on each platform anyway |
| Shared C++/Rust engine? | No | Live editing has to run on the graphics chip, so the shaders would still be written twice |
| **Two native apps that share rules and tests** | **Yes** | Best result on each platform; the shared tests keep the pictures the same |
| Features (Tier 1: browse, cull, edit, sidecars, export; Tier 2: masks, healing, faces, metadata search, map) | Both tiers, with nothing beyond them; the system's own AI (Apple Vision, ML Kit) | No large model downloads |
| Desktop only | Search by content, downloaded AI models, AI denoise and upscale, merging several photos, MCP | Memory, heat and download size |

## 2. What the apps share

1. **Sidecars.** The same `crs:` and `rv:` fields, crop semantics (`RVCropFormat="2"`), temperature direction
   (`RVTemperatureFormat="2"`), Camera Match and file names ([XMP_COMPATIBILITY.md](XMP_COMPATIBILITY.md)). Every app
   keeps fields it does not understand.
2. **Reference results.** `scripts/android_fixtures/` writes what the desktop computes, and the mobile tests must match
   it. Run it again after changing tone, colour or Camera Match maths.
3. **LibRaw**, the same pinned version (`scripts/libraw/PIN.txt`), so the same cameras open everywhere.
4. **Place names**, exported with `scripts/export_place_names.py`.

**Known difference.** Android and iPad store a quarter turn in `tiff:Orientation`, which the desktop does not read by
choice. The desktop shows the photo unturned, and a crop made after turning lands in the wrong place there.

## 3. Risks and limits

- **Three apps, one developer.** Verify against the reference results, not by eye.
- **Memory.** A 50 MP photo takes about 576 MB as float32 RGB. Edit on a smaller copy, export in strips where memory is
  short, keep masks at preview size, and never hold several full-size photos.
- **Heat.** Tablets slow down under constant load, so live previews belong on the graphics chip.
- **File access.** Sidecars need access to the whole folder: a folder grant on Android, a security-scoped bookmark on
  iPad. Photos inside Apple's photo library cannot have sidecars. Android does not see CR3 as a picture, so the file
  picker must not filter by type.
- **Licences, to settle before any store release.**
  - LibRaw: use the CDDL option, never the GPL demosaic packs, and include the attribution.
  - Exiv2 (used on the desktop) is GPL: the mobile apps write sidecars with their own code instead.
  - Lensfun: LGPL library, CC BY-SA lens data. Avoid on iOS.

## 4. Minimum iPadOS version

17.5 was chosen. Everything the editor needs exists in 17, and 17.5 adds the Pencil squeeze and roll without losing
an iPad.

| Minimum | iPads lost compared with the row above | What it adds |
|---|---|---|
| 17 | – | Subject masks, HDR display, inspector panels, Pencil hover |
| 18 | iPad 6, Pro 10.5, Pro 12.9 2nd | Zoom transitions, finer scroll control |
| 26 | iPad 7 | Liquid Glass components |
| 27 | iPad 8, mini 5, Air 3, Pro 11 1st, Pro 12.9 3rd | Version 9 of Apple's RAW decoder |

The iPadOS 27 list comes from one MacRumors article. Newer features can be switched on where the system has them.

## 5. Apple Pencil

| | 1st gen | 2nd gen | USB-C | Pro |
|---|---|---|---|---|
| Pressure | Yes | Yes | No | Yes |
| Tilt | Yes | Yes | Yes | Yes |
| Double tap | No | Yes | No | Yes |
| Hover (supported iPads) | No | Yes | Yes | Yes |
| Squeeze, roll (17.5+) | No | No | No | Yes |

**Rule:** everything must work with touch alone. Pressure, double tap, hover, squeeze and roll are shortcuts, never the
only way.
