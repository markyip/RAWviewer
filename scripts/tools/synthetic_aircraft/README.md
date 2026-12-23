# Synthetic aircraft training images

Renders 3D aircraft models into labelled images for the SkySpotter classifier
that RAWviewer runs as a custom model.

The app isolates the aircraft and puts it on white before classifying, so these
scripts produce that cutout directly. There are no sky scenes. What varies is
viewpoint, focal length, bank, light, paint scheme, sharpness, noise, mask edge
quality, and sometimes a part of the aircraft hidden from view.

## Setup

Blender's Python package needs Python 3.13. Keep it out of the app's own
environment (the download is about 255 MB):

```bash
uv venv --python 3.13 ~/.venvs/synthetic-aircraft
```

```bash
uv pip install --python ~/.venvs/synthetic-aircraft bpy==5.3.1 opencv-python-headless
```

## Models

One folder per class. The folder name is the label, so it must match the
classifier's `labels.txt` exactly:

```
aircraft_models/
  Boeing B747/
    747-400.glb
    747-400.json     optional settings, same name as the model
    747-8.blend
```

Accepted: `.glb`, `.gltf`, `.obj`, `.fbx`, `.blend`. Several models per class
are better than one: images are shared equally between them. Check that each
model's licence allows this use.

Optional settings:

```json
{
  "rotate": [0, 0, 90],
  "livery": "airliner",
  "paint_materials": ["Fuselage", "Tail"],
  "hide_objects": ["ground", "gear"]
}
```

- `rotate`: degrees about X, Y, Z that bring the nose to +X and up to +Z.
- `livery`: `airliner`, `military` (two-tone patches) or `none`.
- `paint_materials`: materials to respray. If omitted, everything is resprayed
  except names that look like glass, tyres, engines or metal.
- `hide_objects`: name patterns to leave out. A parent's name counts too. For landing
  gear up and down, add the model twice with different patterns.

## Use

Check the orientation of every new model first. Each tile must show what its
caption says:

```bash
~/.venvs/synthetic-aircraft/bin/python scripts/tools/synthetic_aircraft/render.py --models ~/aircraft_models --out ~/aircraft_renders --preview
```

Then render:

```bash
~/.venvs/synthetic-aircraft/bin/python scripts/tools/synthetic_aircraft/render.py --models ~/aircraft_models --out ~/aircraft_renders --labels ../SkySpotter/models/gallery-classifier/skyspotter-military-aircraft-vit/labels.txt --count 500
```

`renders.jsonl` records the settings behind each image. `--placeholder` renders
a crude built-in shape to test the installation; never train on it.

## Training

Copy the class folders into SkySpotter's `training_data/processed_images/`, not
`classified_images/`: they are already cut out.

- **Mix in real photos, for every class.** Training on one class folder alone
  produces a model that knows only that class.
- **Judge accuracy on real photos only.** The training script splits its data at
  random, so renders (`syn_*.png`) also land in the validation set and make the
  reported accuracy look better than it is.

## Checking that renders help

`prepare_photos.py` cuts the aircraft out of real photos, as the app does, and
splits them into two folders: `training/`, and `verification/`, which is never
trained on. `compare_training.py` then trains once on photos only and once on
photos plus renders, and scores both on `verification/`. `--renders-only` trains on
renders alone. `--closeups <dir>` tests swapping a quarter of the renders for part
close-ups. It needs PyTorch and torchvision.

## Part close-ups

`render.py --closeups` renders the nose, cockpit, nozzles and tail instead of the whole
aircraft. List them in the model's settings as `[x, y, z, radius]`, in the renderer's
own scale: the aircraft is centred on 0, its nose points along +X, its left wing along
+Y, and its farthest corner is 10 units from the centre.

    {"parts": {"nose": [6, 0, -1, 2.2], "nozzles": [-6.6, 0, -0.8, 2.2]}}
