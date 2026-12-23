"""Render labelled aircraft cutouts from 3D models, for classifier training.

    python render.py --models <models dir> --out <dir> --count 500
    python render.py --models <models dir> --out <dir> --preview
    python render.py --placeholder --out <dir> --count 20

See README.md for the folder layout and per-model settings.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutout import make_cutout  # noqa: E402

MODEL_EXTENSIONS = {".glb", ".gltf", ".obj", ".fbx", ".blend"}
# Parts a respray must not touch, when the settings do not list paint materials.
UNPAINTED = re.compile(
    r"glass|window|windshield|canopy|cockpit|tyre|tire|wheel|gear|engine|fan|chrome|light|metal",
    re.I,
)
SENSOR_MM = 36.0
RADIUS = 10.0  # every aircraft is scaled to this bounding radius
# Where each part can be seen from: centre and half-width of the azimuth range, lowest elevation.
PART_VIEWS = {
    "nose": (0, 110, -40),
    "cockpit": (0, 120, -8),
    "nozzles": (180, 70, -40),
    "tail": (180, 130, -40),
}


# --- scene -----------------------------------------------------------------


def reset_scene(size: int, samples: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    engines = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    scene.render.engine = (
        "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    )
    scene.eevee.taa_render_samples = samples
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    scene.world = world
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    # Light bounced off the ground, so that bellies are not black.
    bounce = bpy.data.objects.new("Bounce", bpy.data.lights.new("Bounce", "SUN"))
    bounce.data.use_shadow = False
    bounce.rotation_euler = (math.pi, 0, 0)
    for ob in (sun, cam, bounce):
        scene.collection.objects.link(ob)
    cam.data.sensor_width = SENSOR_MM
    cam.data.clip_end = 5000
    scene.camera = cam
    return scene, cam, sun, bounce


def load_model(path: Path) -> None:
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        with bpy.data.libraries.load(str(path)) as (src, dst):
            dst.objects = src.objects
        for ob in dst.objects:
            if ob is not None and ob.type not in {"CAMERA", "LIGHT"}:
                bpy.context.scene.collection.objects.link(ob)


def build_placeholder() -> None:
    """Crude four-engine airliner. Tests the plumbing; useless as training data."""

    def add(op, name, **kw):
        op(**kw)
        ob = bpy.context.object
        ob.name = name
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        ob.data.materials.append(mat)
        return ob

    sphere = bpy.ops.mesh.primitive_uv_sphere_add
    cube = bpy.ops.mesh.primitive_cube_add
    add(sphere, "fuselage").scale = (35, 3.3, 3.8)
    add(sphere, "hump", location=(20, 0, 2.6)).scale = (11, 2.4, 2.6)
    for s in (-1, 1):
        for name, loc, scale, sweep in (
            ("wing", (-2, 16 * s, -1), (4, 17, 0.4), 37),
            ("stab", (-31, 6 * s, 1), (2.2, 6, 0.25), 37),
        ):
            ob = add(cube, name, location=loc)
            ob.scale = scale
            ob.rotation_euler = (math.radians(6 * s), 0, math.radians(sweep * s))
        for x, y in ((5, 12), (-5, 21)):
            ob = add(
                bpy.ops.mesh.primitive_cylinder_add,
                "engine",
                location=(x, y * s, -3),
                rotation=(0, math.pi / 2, 0),
            )
            ob.scale = (1.4, 1.4, 2.8)
    fin = add(cube, "fin", location=(-31, 0, 8))
    fin.scale = (3.5, 0.3, 6)
    fin.rotation_euler = (0, math.radians(-35), 0)


def normalise(settings: dict):
    """Centre and scale the aircraft under an empty: nose +X, left wing +Y, up +Z."""
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    hide = [re.compile(p, re.I) for p in settings.get("hide_objects", [])]

    def names(ob):  # importers often put the useful name on a parent, not on the mesh
        while ob is not None:
            yield ob.name
            ob = ob.parent

    for ob in [m for m in meshes if any(p.search(n) for p in hide for n in names(m))]:
        ob.hide_render = True
        meshes.remove(ob)
    if not meshes:
        raise RuntimeError("no visible meshes in the model")

    fix = Euler([math.radians(a) for a in settings.get("rotate", (0, 0, 0))]).to_matrix().to_4x4()
    pts = np.array([(fix @ m.matrix_world) @ Vector(c) for m in meshes for c in m.bound_box])
    centre = (pts.min(0) + pts.max(0)) / 2
    radius = float(np.linalg.norm(pts - centre, axis=1).max())
    if radius <= 0:
        raise RuntimeError("the model has no size")

    rig = bpy.data.objects.new("Rig", None)
    bpy.context.scene.collection.objects.link(rig)
    to_rig = Matrix.Scale(RADIUS / radius, 4) @ Matrix.Translation(-Vector(centre)) @ fix
    # Only roots move; children follow their parents.
    for ob in [o for o in bpy.context.scene.objects if o.parent is None and o is not rig]:
        if ob.type in {"CAMERA", "LIGHT"}:
            continue
        world = ob.matrix_world.copy()
        ob.parent = rig
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_basis = to_rig @ world
    bpy.context.view_layer.update()
    corners = np.array([m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box])
    return rig, meshes, corners.min(0), corners.max(0)


# --- livery ----------------------------------------------------------------


class Livery:
    """Repaints the aircraft, so the class is learnt from shape and not from paint."""

    def __init__(self, rig, meshes, lo, hi, settings: dict):
        self.rig, self.lo, self.hi = rig, lo, hi
        self.style = settings.get("livery", "airliner")
        wanted = set(settings.get("paint_materials", []))
        mats = {s.material for m in meshes for s in m.material_slots if s.material}
        self.painted = []
        for mat in mats:
            if (mat.name not in wanted) if wanted else UNPAINTED.search(mat.name):
                continue
            if mat.node_tree is None:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            sock = bsdf.inputs["Base Color"]
            source = sock.links[0].from_socket if sock.is_linked else None
            self.painted.append((mat, bsdf, source))
        if self.style != "none" and not self.painted:
            print("  note: no paintable materials found, so the original paint is kept")

    def apply(self, rng: np.random.Generator, keep_original: float) -> str:
        original = self.style == "none" or rng.random() < keep_original
        seed = int(rng.integers(2**31))
        for mat, bsdf, source in self.painted:
            nt = mat.node_tree
            for n in [n for n in nt.nodes if n.name.startswith("syn_")]:
                nt.nodes.remove(n)
            sock = bsdf.inputs["Base Color"]
            for link in list(sock.links):
                nt.links.remove(link)
            if original:
                if source:
                    nt.links.new(source, sock)
                continue
            # Same seed for every material, so the scheme is continuous.
            nt.links.new(self._paint(nt, np.random.default_rng(seed)), sock)
        return "original" if original else self.style

    def _paint(self, nt, rng):
        def node(kind, **props):
            n = nt.nodes.new(kind)
            n.name = "syn_" + kind
            for k, v in props.items():
                setattr(n, k, v)
            return n

        def math_node(op, a, b):
            n = node("ShaderNodeMath", operation=op)
            for sock, v in zip(n.inputs, (a, b)):
                if isinstance(v, (int, float)):
                    sock.default_value = v
                else:
                    nt.links.new(v, sock)
            return n.outputs[0]

        def mix(fac, a, b):
            n = node("ShaderNodeMixRGB")
            nt.links.new(fac, n.inputs[0])
            for sock, v in ((n.inputs[1], a), (n.inputs[2], b)):
                if isinstance(v, tuple):
                    sock.default_value = v
                else:
                    nt.links.new(v, sock)
            return n.outputs[0]

        def colour(kind):
            if kind == "light":
                v = rng.uniform(0.55, 0.9)
                return (v, v, v * rng.uniform(0.94, 1.03), 1.0)
            if kind == "grey":
                v = rng.uniform(0.08, 0.4)
                return (v, v * rng.uniform(0.97, 1.06), v * rng.uniform(0.9, 1.12), 1.0)
            return (*(float(c) for c in rng.uniform(0.01, 0.75, 3)), 1.0)

        coord = node("ShaderNodeTexCoord", object=self.rig)
        if self.style == "military":
            noise = node("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = float(rng.uniform(0.15, 0.5))
            nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
            patches = math_node("GREATER_THAN", noise.outputs[0], float(rng.uniform(0.45, 0.75)))
            return mix(patches, colour("grey"), colour("grey"))

        xyz = node("ShaderNodeSeparateXYZ")
        nt.links.new(coord.outputs["Object"], xyz.inputs[0])
        x, z = xyz.outputs[0], xyz.outputs[2]
        height, length = self.hi[2] - self.lo[2], self.hi[0] - self.lo[0]

        base = colour("light" if rng.random() < 0.7 else "any")
        if rng.random() < 0.5:  # belly
            level = float(self.lo[2] + height * rng.uniform(0.15, 0.35))
            base = mix(math_node("LESS_THAN", z, level), base, colour("grey"))
        if rng.random() < 0.5:  # cheatline
            level = float(self.lo[2] + height * rng.uniform(0.25, 0.45))
            half = float(height * rng.uniform(0.01, 0.05))
            offset = math_node("ABSOLUTE", math_node("SUBTRACT", z, level), 0.0)
            base = mix(math_node("LESS_THAN", offset, half), base, colour("any"))
        # The tail colour runs along a slanted edge, as on most real schemes.
        slant = math_node("ADD", x, math_node("MULTIPLY", z, float(rng.uniform(-0.8, 0.8))))
        tail = float(self.lo[0] + length * rng.uniform(0.10, 0.30))
        return mix(math_node("LESS_THAN", slant, tail), base, colour("any"))


# --- shots -----------------------------------------------------------------


def place_camera(cam, azimuth: float, elevation: float, focal: float, roll: float = 0.0,
                 target=(0.0, 0.0, 0.0), radius: float = RADIUS):
    """Azimuth 0 looks at the nose, 90 at the left side. Negative elevation is from below."""
    cam.data.lens = focal
    half_fov = math.atan(SENSOR_MM / 2 / focal)
    distance = radius / math.sin(half_fov) * 1.03
    az, el = math.radians(azimuth), math.radians(elevation)
    pos = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cam.location = Vector(target) + pos * distance
    look = (-pos).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    cam.rotation_euler = (look @ Matrix.Rotation(math.radians(roll), 4, "Z")).to_euler()
    cam.data.clip_start = max(0.1, distance - 3 * RADIUS)


def set_light(scene, sun, bounce, *, elevation, azimuth, strength, sky, colour, ambient):
    sun.rotation_euler = (math.radians(90 - elevation), 0, math.radians(azimuth))
    sun.data.energy, sun.data.color = strength, colour
    bounce.data.energy = ambient * 0.7
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (*sky, 1.0)
    background.inputs[1].default_value = ambient


def random_shot(scene, cam, sun, bounce, rig, rng, parts=None) -> dict:
    """Whole aircraft, or a close-up of one of ``parts`` ({name: [x, y, z, radius]})."""
    # Where spotters stand: mostly below or level with the aircraft.
    lo, hi = ((-40, -3), (-3, 10), (10, 35))[rng.choice(3, p=(0.55, 0.35, 0.10))]
    shot = {
        "azimuth": float(rng.uniform(0, 360)),
        "elevation": float(rng.uniform(lo, hi)),
        "focal": float(np.exp(rng.uniform(math.log(70), math.log(600)))),
        "camera_roll": float(rng.normal(0, 3)),
        "bank": float(np.clip(rng.normal(0, 14), -50, 50)),
        "pitch": float(rng.normal(3, 5)),
    }
    rig.rotation_euler = (math.radians(shot["bank"]), math.radians(-shot["pitch"]), 0)
    aim = {}
    if parts:
        shot["part"] = str(rng.choice(sorted(parts)))
        *point, radius = parts[shot["part"]]
        middle, spread, lowest = PART_VIEWS.get(shot["part"], (0, 180, -40))
        shot["azimuth"] = float((middle + rng.uniform(-spread, spread)) % 360)
        shot["elevation"] = float(max(shot["elevation"], rng.uniform(lowest, lowest + 15)))
        shot["focal"] = float(np.exp(rng.uniform(math.log(200), math.log(600))))
        # Off-centre and with varying margins, as if someone had cropped a photo.
        point = np.array(point) + rng.uniform(-0.25, 0.25, 3) * radius
        aim = {"target": rig.rotation_euler.to_matrix() @ Vector(point),
               "radius": float(radius * rng.uniform(1.0, 1.5))}
    place_camera(cam, shot["azimuth"], shot["elevation"], shot["focal"], shot["camera_roll"], **aim)

    weather = str(rng.choice(["clear", "overcast", "golden"], p=(0.55, 0.3, 0.15)))
    shot["weather"] = weather
    sun_az = float(rng.uniform(0, 360))
    if weather == "clear":
        light = dict(elevation=rng.uniform(20, 75), strength=rng.uniform(3, 5.5),
                     sky=(0.45, 0.62, 0.95), colour=(1, 0.97, 0.92), ambient=rng.uniform(0.4, 0.9))
    elif weather == "overcast":
        light = dict(elevation=rng.uniform(40, 85), strength=rng.uniform(0.2, 1),
                     sky=(0.8, 0.84, 0.9), colour=(1, 1, 1), ambient=rng.uniform(0.8, 1.5))
    else:
        light = dict(elevation=rng.uniform(3, 15), strength=rng.uniform(2.5, 4.5),
                     sky=(0.6, 0.6, 0.8), colour=(1, 0.68, 0.4), ambient=rng.uniform(0.3, 0.6))
    set_light(scene, sun, bounce, azimuth=sun_az, **light)
    return shot


def render_rgba(scene, tmp: Path) -> np.ndarray:
    scene.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    img = cv2.imread(str(tmp), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise RuntimeError(f"Blender did not write an RGBA image to {tmp}")
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def preview(scene, cam, sun, bounce, tmp: Path, out: Path) -> None:
    set_light(scene, sun, bounce, elevation=50, azimuth=60, strength=3,
              sky=(0.7, 0.8, 0.95), colour=(1, 1, 1), ambient=0.9)
    tiles = []
    for name, az, el in (("NOSE", 0, 0), ("LEFT SIDE", 90, 0), ("TAIL", 180, 0), ("TOP", 90, 89)):
        place_camera(cam, az, el, 200)
        rgba = render_rgba(scene, tmp).astype(np.float32)
        a = rgba[..., 3:] / 255
        tile = (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        tile = cv2.resize(tile, (512, 512), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, name, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 0, 0), 2)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(out), sheet[..., ::-1])
    print(f"  preview: {out}")


# --- main ------------------------------------------------------------------


def find_models(root: Path, labels) -> list:
    """[(class name, [model files])], one class per subfolder."""
    found = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        files = sorted(p for p in d.rglob("*") if p.suffix.lower() in MODEL_EXTENSIONS)
        if labels is not None and d.name not in labels:
            sys.exit(f"'{d.name}' is not in the labels file. Folder names must match exactly.")
        if files:
            found.append((d.name, files))
        else:
            print(f"skipping {d.name}: no model files")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--models", type=Path, help="folder with one subfolder of models per class")
    src.add_argument("--placeholder", action="store_true", help="use a crude built-in shape")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=200, help="images per class")
    ap.add_argument("--labels", type=Path, help="labels.txt that folder names must match")
    ap.add_argument("--size", type=int, default=1024, help="render size in pixels")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--keep-paint", type=float, default=0.3, help="share keeping the original paint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--closeups", action="store_true",
                    help="render close-ups of the parts listed in each model's settings")
    ap.add_argument("--preview", action="store_true", help="only write an orientation sheet")
    args = ap.parse_args()

    labels = None
    if args.labels:
        lines = args.labels.read_text(encoding="utf-8").splitlines()
        labels = {ln.strip() for ln in lines if ln.strip()}
    jobs = [("PLACEHOLDER", [None])] if args.placeholder else find_models(args.models, labels)
    if not jobs:
        sys.exit("No models found.")
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "frame.png"
        for cls, files in jobs:
            made = 0
            for i, path in enumerate(files):
                share = args.count // len(files) + (i < args.count % len(files))
                name = path.stem if path else "placeholder"
                print(f"{cls}: {name}")
                scene, cam, sun, bounce = reset_scene(args.size, args.samples)
                settings = {}
                if path:
                    load_model(path)
                    sidecar = path.with_suffix(".json")
                    if sidecar.is_file():
                        settings = json.loads(sidecar.read_text(encoding="utf-8"))
                else:
                    build_placeholder()
                rig, meshes, lo, hi = normalise(settings)
                if args.preview:
                    preview(scene, cam, sun, bounce, tmp, args.out / f"preview_{cls}_{i}_{name}.png")
                    continue

                parts = settings.get("parts") if args.closeups else None
                if args.closeups and not parts:
                    print('  skipped: its settings list no "parts"')
                    continue
                livery = Livery(rig, meshes, lo, hi, settings)
                out_dir = args.out / cls
                out_dir.mkdir(exist_ok=True)
                start = time.time()
                with open(args.out / "renders.jsonl", "a", encoding="utf-8") as log:
                    for n in range(share):
                        rng = np.random.default_rng([args.seed, zlib.crc32(cls.encode()), i, n])
                        paint = livery.apply(rng, args.keep_paint)
                        shot = random_shot(scene, cam, sun, bounce, rig, rng, parts)
                        cut = make_cutout(render_rgba(scene, tmp), rng)
                        if cut is None:
                            continue
                        file = out_dir / f"{'part' if parts else 'syn'}_{args.seed}_{i}_{n:05d}.png"
                        cv2.imwrite(str(file), cut[..., ::-1])
                        row = {"file": f"{cls}/{file.name}", "model": name, "paint": paint, **shot}
                        log.write(json.dumps(row) + "\n")
                        made += 1
                print(f"  {share} renders, {(time.time() - start) / max(1, share):.2f} s each")
            if not args.preview:
                print(f"{cls}: {made} images kept")


if __name__ == "__main__":
    main()
