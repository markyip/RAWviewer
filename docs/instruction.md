# Masked local adjustments — the full workflow

Every step, as the code actually implements it, from opening a photo to
having an edited file on disk. Checked against the code in December 2026.

A short vocabulary first, because three different things in this app are
called a "mask" in casual speech:

| Term | What it is | Where it lives |
|---|---|---|
| **Mask** | One `MaskLayer`: a coverage map plus its own adjustment set | `raw_mask_layers.py` |
| **Group** | A mask whose coverage comes from several components combined | `MaskLayer.components` |
| **Overlay** | The coloured tint drawn over the photo showing coverage | `gpu_image_view.py` |
| **Dodge/Burn mask** | A separate, older brush system on the Local page | `raw_dodge_burn.py` |

The Masks page and Dodge/Burn are independent. They share one brush pipeline
(only one tool can be armed at a time),
but they store and apply their edits separately.

---

## 1. Open the editor

1. In the gallery, click a photo to open it in single-image view.
2. Press **E** to open the Adjust panel. **E** or **Esc** closes it again.
   Esc first disarms any armed brush (`_disarm_adjust_brushes_if_any`), then
   closes Adjust.
3. Open **Masks**: click the Masks icon, or the **Masks** tab in the classic list.

This guide uses the page names of the classic list. In the icon layout (the
default; Settings → General → Adjust panel) the same pages are reached by icon,
and the keys follow the page:

| Page here | Icon layout |
|---|---|
| **Global** | Light, Color / WB, Tone Curve, Color Mixer, Color Grading, Detail, Effects, Transform, Favorites |
| **Local** (dodge, burn, heal) | Local |
| **Masks** | Masks. Each mask is a preview on its own card: click one to edit it |
| **Looks** (also Versions) | Looks |

Clicking the lit icon folds the panel to the icon column. An armed brush stays
armed, so you can paint with the panel out of the way.

Switching pages is not cosmetic — it changes what several keys mean, and it
hides the mask overlay (`adjust_panel.py:_on_panel_tab_changed`). Leaving or
entering a page also disarms mask / dodge brushes so a held tool does not
keep painting into the wrong page.

The line under "Adjust" only says how to close; hover over it for the keys of the page you are on.

On the Global and Local pages, **D / B / X / H** (dodge, burn, erase, heal) are hold-to-paint: release the key to end the
stroke and put the tool away. On Masks, **P / X** are tap-to-toggle latches
(see §3). While Adjust is open on Masks, **P** is routed to mask Add rather
than RAW-recovery preview.

---

## 2. Create a mask

The **Create new mask** section holds every way to start one. Once a mask exists, the same list opens from
**New Mask ▾**.

| Button | What happens | Needs a model |
|---|---|---|
| **Brush** | Makes an empty mask. Press **P** (or **Paint this mask**) to paint | no |
| **Linear Gradient** / **Radial Gradient** | Drag on the photo to place it | no |
| **Luminance** | Click a tone; masks a brightness band | no |
| **Color** | Click a colour; masks similar pixels | no |
| **Smart Object** | Arms click-to-select; click a thing to mask that thing | yes |
| **Subject** | One press; finds whatever stands out and masks it. When it finds several, you choose one or all | macOS: no (Apple Vision). Windows: yes (~214 MB) |
| **Sky** | One press; masks the sky | yes |
| **Depth** | One press; full-strength near, fading to nothing far | yes |
| **Face / Portrait…** | Finds faces and masks skin, eyes, lips or teeth | macOS: no (Apple Vision). Windows: a small face model |

**Blur background** is under **Effects** on the Global page. One press keeps the focused subject sharp and blurs
the rest, on a new mask.

Only **Brush** creates a layer up front. The AI tools each create their own
on completion, so arming one and changing your mind leaves nothing behind
(`adjust_panel.py:_on_mask_create`).

**Blur background** uses the camera AF / SubjectArea point when present
(a Smart Object click at that point) and otherwise Subject. It writes Invert +
Blur Amount on a new layer (`source="bokeh"`). An existing Subject or
Smart Object matte is reused so the net is not run twice.

**Brush creates and persists immediately** (`main.py:_on_mask_layer_add` →
`_on_adjust_panel_editing_finished`). Empty layers are kept in the sidecar
(`mask_layers_xmp.serialize_stack`), so the first paint's Ctrl+Z steps back
the stroke instead of restoring "no masks at all".

The AI tools are left out when AI masks are switched off (Settings → AI & Models) or in the Lite developer
build. Models are downloaded on first press.

**Smart Object stays lit while armed** — it waits for you to click on the
photo. Clicking a lit one puts it away. A line under the buttons also says
what the armed tool is waiting for, which a lit button cannot say.

**Smart Object is not a brush.** It takes a point, so the pointer is a
crosshair rather than a brush circle, and the Brush sliders are not offered
for it. A click that finds nothing (or returns an empty / speck selection)
leaves it armed, drops that prompt point, and says so — trying again is the
obvious next move. The floor is an absolute pixel count
(`_SAM_MIN_SELECTED_PX`), not a fraction of the frame: Smart Object is for
small specific things, and a coverage-% gate would refuse them.

**Subject / Sky / Depth / Blur background / Smart Object** put up a progress dialog with
Cancel and a 90-second inference timeout (`_AI_MASK_TIMEOUT_MS`). The timeout
applies to inference only — on first use the model downloads and the wait is
left open, because no sane timeout covers that.

Two refusals worth knowing:
- If Subject / Sky return near-empty coverage, **no layer is added** and
  the app says so (`_AI_MASK_MIN_COVERAGE`). Depth is exempt: it is a fade
  across the whole frame, and a mostly-distant scene with one near subject
  can legitimately have tiny high-alpha coverage; "flat" is reported by the
  depth estimator returning `None`, not by this gate.
- Pressing **Subject** / **Sky** / **Depth** / **Blur background** twice selects the existing
  mask of that kind instead of stacking a duplicate. Subject and Sky
  also nudge toward Smart Object for picking a specific object; Depth does
  not, because distance grading is not object selection.
- A used one-shot tool disables with an explanation
  (`set_ai_tool_used`). Only subject / sky / depth / bokeh are one-shot; brush and
  Smart Object are ignored harmlessly.

---

## 3. Edit the mask's coverage

The **This mask** row acts on the selected mask only:

| Control | Key | Effect |
|---|---|---|
| **Paint this mask** (called **Add** below) | **P** (again to put away) | Brush more coverage into the selected mask |
| **Erase** | **X** (again to put away) | Remove coverage from it |
| **Invert** | **I** | The mask applies everywhere *except* its coverage |
| **Effect** | — | Switches the mask's adjustment off and on; the mask stays in the list |
| **⧉** | — | Duplicate: same coverage and adjustments, as a separate mask. Right-click a mask for **Duplicate & Invert Mask** and **Copy / Paste Mask Settings** |
| **✕** | **Delete** | Delete the selected mask |

**P / X are tap-to-toggle latches on Masks**, not hold-to-paint. Press once
to arm; sweep or drag to paint while armed; press the same key again (or Esc,
or the button) to put the tool away. Key-up must not disarm — that is what
made "put the brush away" feel unreliable when the mode was hold-based.
Clicking Add / Erase arms or disarms without a key.

**P with no mask yet** creates one via `ensure_mask_layer_for_painting` (same
as Create → Brush, including the immediate persist). If masks already exist
but none is selected, P selects the last one rather than spawning another
empty mask. **X with no mask** explains instead of arming nothing.

**Brush Size / Flow / Feather / Edge Assist** appear under **Brush** while a
brush is in hand. They mirror the ones on the Local page — the same
values, kept in step both ways, so you do not have to leave the Masks page to
resize. **Two-finger scroll** also changes size (and horizontal scroll Flow)
while a brush is armed, including mid-stroke.

An **inverted** mask says so in its row (`Sky (inverted)`), because the row
thumbnail still shows the painted region — which is precisely the part an
inverted mask does *not* cover. Invert covers the **whole frame**, not only
the painted region.

Local mask coverage (and dodge / burn / heal) is sized to the **post-geometry**
frame — including anamorphic desqueeze — so preview, settle and Compare stay
aligned (`_dodge_burn_mask_shape`, `_ai_mask_source_rgb`, lite path order).

### Grouping

**Add**, **Subtract** and **Intersect** build a mask out of several parts: each opens the same list of tools and
combines the new part with the selected mask.

Drag one mask onto another to combine them into a single mask. The drop
target keeps its adjustments; the dragged mask's are discarded, because a
group holds exactly one adjustment set. Drag a component out to separate it
again. Both are undoable with **Ctrl/⌘+Z**.

---

## 4. Change visibility

Three rules, and everything defers to them:

1. **At most one mask's overlay is drawn.** Two coloured regions at once
   cannot be told apart, which is the opposite of what the overlay is for.
   Showing one mask hides the rest.
2. **Editing coverage shows it.** Arming Add or Erase, or starting a stroke,
   shows the mask you are about to change — and only that one.
3. **Editing the adjustments hides it.** Moving Exposure, Sharpness or any
   other mask slider puts the tint away, because you are judging the effect
   on the photo and the tint is the one thing in the way.

**The eye, per mask row.** Shows that mask and hides the others; clicking a
shown mask hides it, leaving nothing shown. It is view state only: not
written to the sidecar, not part of the render cache key, and toggling it
does not re-render or save. **The adjustment still applies either way** —
this controls the tint, not the edit.

Only top-level masks carry an eye. A group's parts do not: the overlay is
built from the top-level layers and `_combined_alpha_at` folds a group's
components together without consulting `overlay_hidden`, so a per-component
eye could not change anything on screen.

**M / the Mask button** switches the overlay off and on wholesale.
**Switching between Global and Masks** turns it off — the tint would
otherwise sit over the photo you switched pages to judge.

Exclusivity lives in `overlay_hidden` itself rather than in a separate
"solo" flag. That matters: an earlier attempt kept the two apart, and the
solo latched and stopped the eye from showing anything but the selected
mask.

To judge what a mask does, switch off **Effect**: that stops the adjustment and keeps the mask.

---

## 5. Apply the adjustments

With a mask selected, the **Adjust** section drives that mask only. It is
grouped the way the Global page groups the same controls:

- **Light** — Exposure, Contrast, Highlights, Shadows
- **Color** — Temp (rel), Tint, Saturation, Vibrance, Even color
- **Detail** — Sharpness, Clarity, Dehaze, Fog, Defringe
- **Blur** — Amount, Focus

**Even color** pulls the colours inside the mask towards their average (made for
Face Skin). **Fog** lays a pale veil over the mask; on an inverted Depth mask it
thickens with distance. **Distant fog**, **Light near** and **Light far**,
under Effects, each set up a Depth mask in one press.

Each group folds, using the same `CollapsibleSection` as the Global page, and
remembers its state for the rest of the run. They start open — the Masks
page has nothing else to scroll past, and adjusting the selected mask is the
reason to be on it.

Click a slider's **value readout** to reset it to 0, as on the Global page.

This is every adjustment the compositor can apply — the panel and
`SUPPORTED_ADJUSTMENT_KEYS` are held equal by a test. Notably **absent**:
Whites and Blacks live in the global PV2012 tone LUT and have no per-region
implementation; Tone Curve is excluded on cost.

Temperature and Tint here are **relative** (±100), unlike the Global page's
absolute Kelvin slider.

Masks composite back to front — "top paints last". Each mask's adjustment is
computed against the image as the masks below it left it, so overlapping
masks stack the way a real local-adjustment tool behaves.

### What renders when

| You do | What happens |
|---|---|
| Drag a mask slider | Throttled preview re-render |
| Release the slider | Full render, and the sidecar is written |
| Paint mid-stroke | **Overlay only** — the photo is not re-rendered |
| Release the brush | One full render, and the sidecar is written |
| Toggle the eye | Overlay rebuild only — no render, no save |

Mid-stroke rendering was removed because masks composite before denoise
inside one cache stage, so each stamp invalidated WB, exposure, dodge/burn,
heal and denoise together — ~1360 ms at a 2200×3300 base, requested eight
times a second.

---

## 6. Review the edit

- **Compare** (the split icon in the panel header) — split view against the
  original; drag the divider. Available on both pages. Geometry (including
  anamorphic) is part of the compare fingerprint, so changing transform while
  Compare is on refreshes rather than showing a stale frame.
- **H** histogram · **J** clipping warnings · **G** composition guide ·
  **F** focus point.
- **M** to drop the overlay and look at the photo itself.
- **Copy** / **Paste** are hidden on the Masks page: they carry the global
  edit only (they work off `get_adjustments()`, which never contains a mask),
  so on that page they would look like they copied the mask and silently
  would not.
- **?** opens the shortcut sheet for the current page.

---

## 7. Save

There are two distinct things called saving, and only one of them produces a
new image file.

### The sidecar (automatic)

Edits are written to an **XMP sidecar** beside the original whenever
`editing_finished` fires — on slider release, stroke end, brush-mask create,
and on closing the panel. The panel header shows **Saved** (or **Cleared** when the edit is back to the defaults).
The original file is never modified.

A no-change guard means simply opening and closing the editor does not
rewrite the sidecar or invalidate caches (`main.py:_adjustments_match`).

Mask coverage is stored in that sidecar as base64 PNG at half resolution
(`mask_layers_xmp.py`), including empty brush layers so undo has a real
pre-paint snapshot.

### Export (explicit)

**Export** bakes the edit into a new file. It is in the panel header on every page, and at the bottom of the Global page.

- **16-bit TIFF (baked)** — RAW only
- **JPEG (baked)**
- **WebP (baked)**
- **AI Denoise / AI Upscale 2×** — the model is downloaded the first time. For RAW files, AI Denoise can also
  write a **linear DNG** without your edits, to continue in another RAW editor

Export runs the pipeline with no preview cache, so it cannot inherit a
preview-path bug.

### Back to the gallery

Closing the editor re-bakes the browse-cache thumbnail for an edited RAW, so
the gallery tile shows the edited render rather than the embedded JPEG
(`main.py:_bake_browse_caches_for_visited_edit`).
