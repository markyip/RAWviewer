# Feature Feasibility Research

**Last updated:** 24 December 2026

What was decided about large editing features, and why. Shipped features keep only the reasoning that still
limits the design; how they work is in [instruction.md](instruction.md) (masks) and
[EDIT_PIPELINE.md](EDIT_PIPELINE.md).

| Feature | Status |
|---|---|
| [Mask editing](#mask-editing--local-adjustments) | Shipped |
| Object masks: subject, sky, depth, click to select, faces | Shipped (`raw_ai_masks.py`, `apple_vision_masks.py`, `face_analysis.py`) |
| Focus stacking | Shipped (`focus_stacking.py`); see [open point](#focus-stacking-open-point) |
| Nikon HE / HE\* | Shipped with the pinned LibRaw; colour checked in [RAW_COLOR_AUDIT.md](RAW_COLOR_AUDIT.md) |
| [AI removal and generative fill](#content-aware-ai-removal-and-generative-fill) | **To do**: "Remove" on a mask first |

---

## Mask Editing / Local Adjustments

### What limits it

- **Every mask renders its own adjustments** and is blended in over the masks below it, so cost grows with the
  number of masks. While a slider is dragged only the active mask, and those above it, are rendered again.
- **No Tone Curve or Color Mixer per mask.** A curve builds a 65,536-entry table each time it is evaluated, once
  per mask. Whites and Blacks live in the same table and have no per-region version.
- **Filters need room around the mask.** Sharpness and Clarity look at neighbouring pixels, so filtering a tight
  crop leaves a fringe at its edge. The area is padded first and cropped after, as in `raw_spot_heal.py`.
- **Own sidecar format.** Masks are stored in `rv:RVMaskLayers`. Lightroom's own masks are kept in the file but not
  drawn ([XMP_COMPATIBILITY.md](XMP_COMPATIBILITY.md)).

### Mask count / memory cap

A mask needs about 16–24 bytes per pixel of the half-size working picture: its coverage (4), a working picture
(12) and cached results.

| Sensor | Working pixels | Per mask | 10 masks |
|---|---|---|---|
| 24 MP | ~6.0 M | ~96–144 MB | ~1.0–1.4 GB |
| 61 MP | ~15 M | ~240–360 MB | ~2.4–3.6 GB |

`max_mask_layers()` in `mask_layers_xmp.py` therefore caps by available memory first
(`RAWVIEWER_MASK_LAYERS_RAM_FRAC`), then by count (`RAWVIEWER_MASK_LAYERS_MAX`, default 24), and says so when the
limit is reached.

### Focus stacking: open point

The balance between correcting parallax and keeping sharpness was tuned on synthetic stacks. It still needs real
handheld and macro sets.

---

## Content-Aware AI Removal and Generative Fill

**Status:** to do, not started (decided 24 December 2026). **Heal** uses OpenCV's `cv2.inpaint`, which suits small blemishes only. Researched again
in December 2026.

These are two different features:

- **Remove** fills a masked area from what surrounds it.
- **Generate** invents something new from a text prompt.

What separates them for RAWviewer: **can the result be made again from the sidecar?** Remove, with a fixed model and
no randomness, can: the sidecar only needs the mask. Generated pixels cannot be relied on to come out the same, so they
have to be stored, as a patch or a new file.

### To do

- [ ] Step 1: ask before downloading LaMa (208 MB), then measure its speed and quality on real photos.
- [ ] Step 1: add **Remove** to Masks, stored in the sidecar as the mask only.
- [ ] Step 2: decide whether **Replace** with a prompt is wanted at all.

### Step 1, recommended: "Remove" on a mask

Runs on the computer, is downloaded on first use, and goes where `raw_spot_heal.py` already crops the area,
converts it to 8 bit, repairs it and blends it back into the scene-linear picture.

| Model | Size | Licence | Notes |
|---|---|---|---|
| [LaMa, ONNX](https://huggingface.co/Carve/LaMa-ONNX) | 208 MB | Apache-2.0 | **Try first.** Works at 512×512, so large areas are filled at reduced detail. Its card recommends `lama_fp32.onnx` |
| [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) | [~16 MB as LiteRT](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT) | Code MIT; **the weights have a separate licence, not checked yet** | Also 512×512. Small enough for the mobile apps |

Not measured here: speed and quality. Expect it to run on the CPU on a Mac; two of the app's other models could not
use Core ML ([REVIEW_2026-12.md](REVIEW_2026-12.md#sam--ai-masks-on-gpu-macos)).

### Step 2, optional: "Replace" with a prompt

Send the area to something the user has chosen: a program on their own computer, or an online service with their own
key. Off by default, with a clear question before any picture leaves the computer.

**Do not build a large model into the app:**

- Tested here in July 2026 on a 16 GB M1 (branch `generative-editing`): InstructPix2Pix took 3.6–6.2 minutes per
  picture and Mage-Flow crashed. The conclusion was to connect to a model, not to ship one.
- [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) is newer, smaller and Apache-2.0, but
  its card asks for about 13 GB of graphics memory and does not mention filling a mask.
  [One guide](https://modelfit.io/guides/local-image-generation-mac/) covers running such models on a Mac; other
  people's timings are around a minute per picture on a 16 GB M4. Not tested here.
- The 9B version and FLUX.1 Fill do not allow commercial use.
- Apple offers no public way to remove objects, and [announced](https://developer.apple.com/news/?id=dz9wvq0r)
  the end of its `ImageCreator`.

Online services charge per picture. Third-party articles report roughly US$0.04–0.12
([example](https://www.modellix.ai/blog/ai-image-edit-api)); check the official prices before relying on this.

---

## Shared infrastructure and constraints

**What is there to build on**

- ONNX Runtime with DirectML, CUDA or Core ML; `onnx_scunet.py` is a template and `scripts/models/export_*.py`
  the export route.
- Models downloaded on first use, with progress and checksums, so size does not count towards the installer.
- Apple Vision on macOS; OpenCV contrib filters.
- `raw_spot_heal.py`: crop, process, blend back.

**What limits everything**

- **PyTorch is not included** (about 4.45 GB on Windows, see [gpu-demosaic-size-findings.md](gpu-demosaic-size-findings.md)).
- **Installer size.** OpenCV is already the largest part. Moving to its contrib build for the ColorChecker detector
  was accepted at about +10 MB compressed, +26 MB installed.
- **Accurate, scene-linear colour.** Anything that tints or invents pixels has to justify itself.
- **80 ms between live previews**: whatever runs on every slider move has to fit.
- For anyone touching the chart detector: `CCheckerDetector.process()` takes a chart *count*, not a chart type.
