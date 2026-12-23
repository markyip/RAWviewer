# Android / desktop alignment and iPad review

22 December 2026. Updates `MOBILE_FEASIBILITY.md`, whose Android status is out of date.

Sections 1 and 2 describe the Android app as it was at the start of that day. Camera Match, local shadows,
the color tools, presets, copy/paste and search were added to it later the same day; the current list is in
`docs/MOBILE_EDITING_ROADMAP.md` of the Android repository.

## 1. Do the same edits look the same?

Method: the same sidecar was exported by the Android app (emulator) and rendered by the desktop
code, then both were compared at 1200 px. Values are the average difference on a 0-255 scale.
Two Nikon NEF photos; masks, LUTs and healing were not compared in this run.

| Edit | Average difference | Result |
|---|---|---|
| Photo never edited (desktop default look against Android) | 50 | **Differs a lot** (Camera Match) |
| Almost no edit, Camera Match off | 1.4 | Matches |
| Exposure, Contrast, Highlights, Whites, Blacks (one at a time) | 1.2 - 1.7 | Matches |
| Shadows alone | 2.1 | Close |
| White balance, Saturation, Vibrance | 1.7 | Matches |
| Sharpness, Clarity, Dehaze | 1.7 | Matches; at full size Android's fine detail is about 10% weaker |
| Parametric curve | 1.8 | Matches |
| Noise reduction 60, Color noise 80, Exposure | 1.0 | Same colour and brightness, but at full size Android **leaves about 2.3 times as much fine texture and noise** |
| Several tone sliders together | 2.7 - 3.1, about 10 in bright areas | **Differs** |
| Camera Match on | 51 | **Differs a lot** |
| Texture, HSL, vignette (desktop only) | 27 | **Ignored on Android** |

Causes:

- **Camera Match.** On by default for new desktop edits. Android has no equivalent, so the same photo
  averaged 110 on desktop and 59 on Android. From reading the code (not tested): a first edit made on Android
  writes no Camera Match setting, so the desktop then opens that photo with it off.
- **Highlights.** Desktop picks highlights by the larger of luminance and the brightest channel
  (`raw_pv2012.py`, `hi_driver`); Android uses luminance only (`LiteShaderSource.kt`, `regionalGain`).
  Using luminance on the desktop cut the smoothed difference from 2.06 to 1.02.
- **Shadows.** Desktop chooses shadows from the surrounding area (`_local_mask_lum_from_lum`), Android per
  pixel. Removing that as well leaves 0.49.
- **90-degree rotation.** Android stores it in `tiff:Orientation`, which the desktop ignores. A crop made
  after rotating lands in the wrong place on the desktop.

Android keeps sidecar settings it does not understand; it replaces only the keys it owns
(read from the code, not round-tripped in this review).

## 2. Features missing on Android

| Area | Missing |
|---|---|
| Colour | HSL mixer, colour grading, point colour, R/G/B curves, Camera Match, film negative |
| Detail and effects | Texture, whole-photo Defringe, vignette, grain, AI denoise |
| Lens and geometry | Lens correction, distortion, guided upright, anamorphic |
| Masks | Sky, depth, click-to-select, mask groups, Feather/Grow, Fog, even colour |
| Workflow | Copy/paste settings, presets, versions, colour labels, compare, focus peaking, bursts, search, keywords |
| Output | TIFF, WebP, watermark, HDR/panorama/focus-stack merges |

Different by design: Android's Auto does not straighten, and its noise measurement and Level use their own methods.

## 3. iPad

Verified on this Mac (Xcode 27.3):

- The Android app's LibRaw setup compiles unchanged for iPadOS 17, for device and simulator.
- On an iPadOS 18 simulator it decoded Nikon Z 50, Nikon Z 7, Canon R5 Mark II and Sony A7 IV files, half-size
  output identical to the desktop decoder. Not tested: Nikon HE, a real iPad, memory use, speed on an iPad.
  The very first decode took 66 s for an unknown reason; every other one took 0.3-4 s.
- Swift code using Pencil pressure and tilt, hover, double tap, squeeze, roll, Vision subject masks and Apple's
  RAW reader type-checks with a 17.0 minimum (squeeze and roll need a 17.5 check).

Not installed: iPadOS 17 simulator, Rust iOS targets, an Apple development signing identity.

Recommended route: native Swift/SwiftUI and Metal. Reuse LibRaw, the sidecar rules, the shader maths and the test
fixtures; rewrite the interface, the file access and the OpenGL ES renderer. The earlier study put a first version at 11-15
weeks for one developer; that has not been re-estimated.

## 4. Apple Pencil

| | 1st gen | 2nd gen | USB-C | Pro |
|---|---|---|---|---|
| Pressure | Yes | Yes | No | Yes |
| Tilt | Yes | Yes | Yes | Yes |
| Double tap | No | Yes | No | Yes |
| Hover (supported iPads) | No | Yes | Yes | Yes |
| Squeeze, roll (17.5+) | No | No | No | Yes |

Design rule: everything must work with pressure, tilt and touch only. Double tap, hover, squeeze and roll are
shortcuts, never the only way to do something.

1st gen works with iPad 6-10 and A16, mini 5, Air 3, Pro 9.7, Pro 10.5, Pro 12.9 (1st-2nd).
iPadOS 17 itself already excludes Pro 9.7 and Pro 12.9 1st.
2nd gen works with mini 6, Air 4-5, Pro 11 (1st-4th), Pro 12.9 (3rd-6th). Neither works with M4 or later iPad Pro.

## 5. Minimum iPadOS version

| Minimum | iPads lost compared with the row above | What it adds for this app |
|---|---|---|
| 17 | - | Subject masks, HDR display, Observation, inspector panels, Pencil hover |
| 18 | iPad 6, Pro 10.5, Pro 12.9 2nd | Zoom transitions, finer scroll control, easier Pencil gestures in SwiftUI |
| 26 | iPad 7 | Liquid Glass components |
| 27 | iPad 8, mini 5, Air 3, Pro 11 1st, Pro 12.9 3rd | Version 9 of Apple's RAW decoder |

Everything needed for the editor exists in 17. Newer features can be switched on where available.
Pencil 1 depends on this choice: with 27 it would work only on iPad 9, iPad 10 and iPad A16.
The iPadOS 27 list comes from one MacRumors article.

Share of iPads (Apple, App Store devices): 68% on 26 in June 2026; in February 2026, 57% on 26, 26% on 18, 17% older.

Cost of 17: more testing, and memory. iPad 6 has 2 GB; one 45-megapixel working image at 8 bytes per pixel is about
360 MB, so full-size export there needs to be done in strips. Setting 17.5 loses no iPad and removes the
squeeze/roll checks.
