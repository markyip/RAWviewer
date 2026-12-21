"""Managed XMP presets (apply-from-file), analogous to Creative LUT management.

``.xmp`` files live under the app support ``presets/`` directory. Selecting one
in the Adjust panel copies its global crs: settings onto the current image
(and writes that image's sidecar). Unlike LUTs, the preset name is not stored
on the image — apply is a one-shot load of slider values.
"""

from __future__ import annotations

import os
import shutil
from typing import Dict


def presets_dir() -> str:
    root = ""
    try:
        from PyQt6.QtCore import QStandardPaths

        root = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppDataLocation
        )
    except Exception:
        root = ""
    if not root or os.path.basename(root.rstrip(os.sep)) in {"", "-", "-c"}:
        root = os.path.join(os.path.expanduser("~"), ".rawviewer")
    path = os.path.join(root, "presets")
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        path = os.path.join(os.path.expanduser("~"), ".rawviewer", "presets")
        os.makedirs(path, exist_ok=True)
    return path


def list_managed_presets() -> list[str]:
    """Basenames of managed ``.xmp`` files (sorted)."""
    d = presets_dir()
    names = [f for f in os.listdir(d) if f.lower().endswith(".xmp")]
    return sorted(names, key=str.lower)


def managed_preset_path(name: str) -> str:
    return os.path.join(presets_dir(), os.path.basename(name or ""))


def import_xmp_preset(src_path: str) -> str:
    """Copy an ``.xmp`` into the managed folder; return basename."""
    if not src_path or not os.path.isfile(src_path):
        raise FileNotFoundError(src_path)
    if not src_path.lower().endswith(".xmp"):
        raise ValueError("Only .xmp preset files are supported")
    # Validate: must parse as adjustments (empty is ok — still a valid XMP).
    from raw_adjustments import load_adjustments_from_xmp

    load_adjustments_from_xmp(src_path)
    dest_name = os.path.basename(src_path)
    dest = os.path.join(presets_dir(), dest_name)
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copy2(src_path, dest)
    return dest_name


# rv: attribute naming the setting groups a preset saved here carries. A file
# without it (Lightroom's, or a photo's sidecar) is a whole look.
_GROUPS_ATTR = "PresetGroups"


def save_preset(name: str, adj: Dict, groups) -> str:
    """Save ``groups`` of a photo's settings as a preset; return its basename.

    The groups are stored too, so a preset of only Light changes only Light.
    A taken name is an error, never an overwrite.
    """
    import xml.etree.ElementTree as ET

    from edit_settings import ALL_GROUPS, capture_settings, modified_groups
    from raw_adjustments import (
        AS_SHOT_TEMP_KEY,
        DEFAULT_ADJUSTMENTS,
        RV_NS,
        _find_or_create_rdf_description,
        _write_xmp_tree_atomic,
        write_xmp_adjustments,
    )
    from raw_lut import _sanitize_look_name

    base = (name or "").strip()
    if base.lower().endswith(".xmp"):
        base = base[:-4]
    base = _sanitize_look_name(base)
    if not base:
        raise ValueError("A preset needs a name")
    groups = [g for g in ALL_GROUPS if g in set(groups)]
    if not set(groups) & set(modified_groups(adj)):
        raise ValueError("Nothing to save: these settings are all at their defaults")
    wanted = base + ".xmp"
    if any(n.lower() == wanted.lower() for n in list_managed_presets()):
        raise FileExistsError(wanted)
    ref = float((adj or {}).get(AS_SHOT_TEMP_KEY) or DEFAULT_ADJUSTMENTS["Temperature"])
    # Without a Temperature of its own the file gets none written, which reads
    # back as "leave the photo at its as-shot white balance".
    content = {AS_SHOT_TEMP_KEY: ref, "Temperature": ref}
    content.update(capture_settings(adj, groups))
    dest = managed_preset_path(wanted)
    try:
        write_xmp_adjustments(dest, content)
        root = ET.parse(dest).getroot()
        _find_or_create_rdf_description(root).set(
            f"{{{RV_NS}}}{_GROUPS_ATTR}", ",".join(groups)
        )
        _write_xmp_tree_atomic(root, dest)
    except BaseException:
        if os.path.isfile(dest):
            os.remove(dest)
        raise
    return wanted


def preset_groups(name: str) -> tuple:
    """Groups a preset saved by RAWviewer covers; () for any other file."""
    import xml.etree.ElementTree as ET

    from edit_settings import ALL_GROUPS
    from raw_adjustments import RV_NS

    try:
        root = ET.parse(managed_preset_path(name)).getroot()
    except (OSError, ET.ParseError):
        return ()
    for el in root.iter():
        raw = el.get(f"{{{RV_NS}}}{_GROUPS_ATTR}")
        if raw:
            return tuple(g for g in ALL_GROUPS if g in raw.split(","))
    return ()


def merge_preset(current: Dict, name: str) -> tuple:
    """(settings after applying preset ``name``, whether local masks stay).

    A preset saved here replaces only its own groups. Any other file is a
    whole look: it replaces the global edit, except that the photo keeps its
    own framing and as-shot white balance unless the file names them.
    """
    from edit_settings import capture_settings, merge_settings
    from raw_adjustments import (
        AS_SHOT_TEMP_KEY,
        DEFAULT_ADJUSTMENTS,
        EXCLUDED_BURST_GROUP_KEYS,
        parse_xmp_adjustments,
    )
    from raw_dodge_burn import MASK_KEY
    from raw_mask_layers import MASK_LAYERS_KEY
    from raw_spot_heal import MASK_KEY as HEAL_MASK_KEY

    current = dict(current or {})
    as_shot = current.get(AS_SHOT_TEMP_KEY)
    preset = load_preset_adjustments(name, as_shot=as_shot)
    path = managed_preset_path(name)
    named = set(parse_xmp_adjustments(path)) if os.path.isfile(path) else set()
    for key in (MASK_KEY, HEAL_MASK_KEY, MASK_LAYERS_KEY, AS_SHOT_TEMP_KEY):
        preset.pop(key, None)
    if as_shot is not None:
        preset[AS_SHOT_TEMP_KEY] = as_shot
        if "Temperature" not in named:
            preset["Temperature"] = as_shot

    groups = preset_groups(name)
    if groups:
        return merge_settings(current, capture_settings(preset, groups)), True

    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(preset)
    crop = {"CropLeft", "CropRight", "CropTop", "CropBottom"}
    for key in EXCLUDED_BURST_GROUP_KEYS:
        given = named & crop if key in crop else key in named
        if not given and key in current:
            merged[key] = current[key]
    return merged, False


def remove_managed_preset(name: str) -> None:
    path = managed_preset_path(name)
    if os.path.isfile(path):
        os.remove(path)


def rename_managed_preset(old_name: str, new_name: str) -> str:
    """Rename a managed XMP preset on disk; return the name actually used.

    Same contract as raw_lut.rename_managed_lut -- the row is the filename,
    so renaming it renames the file, the extension is preserved, and a
    collision is an error rather than an overwrite.
    """
    from raw_lut import _sanitize_look_name

    old_base = os.path.basename(old_name or "")
    src = managed_preset_path(old_base)
    if not old_base or not os.path.isfile(src):
        raise FileNotFoundError(old_name)

    wanted = _sanitize_look_name(os.path.basename((new_name or "").strip()))
    if not wanted:
        raise ValueError("A preset needs a name")
    if not wanted.lower().endswith(".xmp"):
        wanted += ".xmp"
    if wanted == old_base:
        return old_base

    dest = os.path.join(presets_dir(), wanted)
    if os.path.exists(dest):
        raise FileExistsError(wanted)
    os.rename(src, dest)
    return wanted


def load_preset_adjustments(name: str, as_shot: float | None = None) -> Dict[str, float]:
    """Load global edit settings from a managed preset basename.

    Pass the target photo's ``as_shot`` reference: a preset saved by an older
    RAWviewer stores Temperature in the old, reversed direction and is
    converted against it, exactly as that photo's own sidecar would be.
    """
    from raw_adjustments import (
        legacy_temperature_to_current,
        load_adjustments_from_xmp,
        parse_xmp_adjustments,
        xmp_temperature_is_legacy,
    )

    path = managed_preset_path(name)
    adj = load_adjustments_from_xmp(path)
    if (
        as_shot
        and float(as_shot) > 0
        and "Temperature" in parse_xmp_adjustments(path)
        and xmp_temperature_is_legacy(path, rv_only=True)
    ):
        adj["Temperature"] = legacy_temperature_to_current(float(adj["Temperature"]), float(as_shot))
    return adj
