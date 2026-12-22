"""Named versions of a photo's edit, kept in its own XMP sidecar.

One ``rv:Versions`` element holds JSON::

    {"blobs": {id: mask data}, "versions": [{"id", "name", "time", "adj", "masks"}]}

``adj`` has the settings that differ from the defaults and ``masks`` points
into ``blobs``, so versions sharing the same masks store them once.

Versions never enter an adjustments dict: they are not part of the edit, so
they must not reach copy/paste, bursts, undo or a render. The sidecar writer
carries the element over instead (raw_adjustments._write_xmp_adjustments_locked).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
import xml.etree.ElementTree as ET
from typing import Dict, List

VERSIONS_LOCAL = "Versions"


class VersionsUnreadable(ValueError):
    """The stored versions could not be read, so they must not be replaced."""


def _mask_keys() -> tuple:
    from raw_dodge_burn import MASK_KEY
    from raw_mask_layers import MASK_LAYERS_KEY
    from raw_spot_heal import MASK_KEY as HEAL_MASK_KEY

    return (MASK_KEY, HEAL_MASK_KEY, MASK_LAYERS_KEY)


def _string_keys() -> tuple:
    from raw_lut import LUT_NAME_KEY, LUT_SPACE_KEY
    from raw_tone_curve import CHANNEL_CURVE_KEYS, TONE_CURVE_SERIAL_KEY

    return (TONE_CURVE_SERIAL_KEY, *CHANNEL_CURVE_KEYS, LUT_NAME_KEY, LUT_SPACE_KEY)


def make_version(name: str, adj: dict) -> dict:
    """A version of ``adj`` (as load_adjustments_for_file returns it)."""
    from raw_adjustments import DEFAULT_ADJUSTMENTS, wb_reference_temperature

    kept: Dict[str, object] = {}
    for key, default in DEFAULT_ADJUSTMENTS.items():
        value = float(adj.get(key, default))
        if key == "Temperature":
            default = wb_reference_temperature(adj)
        # Camera Match is always named: its default has changed before.
        if key == "CameraMatch" or abs(value - float(default)) > 1e-6:
            kept[key] = value
    for key in _string_keys():
        if str(adj.get(key) or "").strip():
            kept[key] = str(adj[key])
    return {
        "id": uuid.uuid4().hex[:8],
        "name": name.strip(),
        "time": int(time.time()),
        "adj": kept,
        "masks": {k: str(adj[k]) for k in _mask_keys() if str(adj.get(k) or "").strip()},
    }


def version_adjustments(version: dict, current: dict) -> dict:
    """The full settings of ``version``; ``current`` gives the photo's as-shot WB."""
    from raw_adjustments import (
        AS_SHOT_TEMP_KEY,
        DEFAULT_ADJUSTMENTS,
        wb_reference_temperature,
    )

    out = dict(DEFAULT_ADJUSTMENTS)
    out["Temperature"] = wb_reference_temperature(current)
    if AS_SHOT_TEMP_KEY in current:
        out[AS_SHOT_TEMP_KEY] = current[AS_SHOT_TEMP_KEY]
    strings = _string_keys()
    for key, value in version["adj"].items():
        if key in DEFAULT_ADJUSTMENTS:
            out[key] = float(value)
        elif key in strings:
            out[key] = str(value)
    out.update(version["masks"])
    return out


def parse_versions(text: str) -> List[dict]:
    if not (text or "").strip():
        return []
    try:
        data = json.loads(text)
        blobs = data["blobs"]
        return [
            {
                "id": str(v["id"]),
                "name": str(v["name"]),
                "time": int(v["time"]),
                "adj": dict(v["adj"]),
                "masks": {str(k): str(blobs[ref]) for k, ref in v["masks"].items()},
            }
            for v in data["versions"]
        ]
    except Exception as exc:
        raise VersionsUnreadable(str(exc)) from exc


def dump_versions(versions: List[dict]) -> str:
    if not versions:
        return ""
    blobs: Dict[str, str] = {}
    out = []
    for v in versions:
        refs = {}
        for key, serial in v["masks"].items():
            ref = hashlib.sha1(serial.encode("utf-8")).hexdigest()[:16]
            blobs[ref] = serial
            refs[key] = ref
        out.append({**v, "masks": refs})
    return json.dumps(
        {"blobs": blobs, "versions": out}, ensure_ascii=False, separators=(",", ":")
    )


def versions_text(descs) -> str:
    """The stored element's text among the sidecar's Descriptions."""
    from raw_adjustments import RV_NS

    for desc in descs:
        el = desc.find(f"{{{RV_NS}}}{VERSIONS_LOCAL}")
        if el is not None and (el.text or "").strip():
            return el.text
    return ""


def load_versions(image_path: str) -> List[dict]:
    """This photo's versions, oldest first. Raises VersionsUnreadable."""
    from raw_adjustments import _cached_xmp_root, _top_descriptions, resolve_xmp_path

    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path or not os.path.isfile(xmp_path):
        return []
    root = _cached_xmp_root(xmp_path)
    return parse_versions(versions_text(_top_descriptions(root))) if root is not None else []


def save_versions(image_path: str, versions: List[dict]) -> None:
    """Replace this photo's versions, leaving the rest of the sidecar alone."""
    import raw_adjustments as ra

    xmp_path = ra.resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    text = dump_versions(versions)
    with ra._xmp_write_lock(xmp_path):
        ra._register_xmp_namespaces()
        if os.path.isfile(xmp_path):
            root = ET.parse(xmp_path).getroot()  # unreadable: raise, not replace
        elif text:
            root = ET.Element(f"{{{ra.X_NS}}}xmpmeta")
        else:
            return
        marked = not ra.xmp_temperature_is_legacy(xmp_path)
        desc = ra._find_or_create_rdf_description(root)
        for d in ra._top_descriptions(root) or [desc]:
            for el in d.findall(f"{{{ra.RV_NS}}}{VERSIONS_LOCAL}"):
                d.remove(el)
        if text:
            put_versions(desc, text)
            if marked:
                desc.set(
                    f"{{{ra.RV_NS}}}{ra.TEMPERATURE_FORMAT_KEY}",
                    ra.TEMPERATURE_FORMAT_CURRENT,
                )
        elif not any(
            ra._sidecar_has_own_content(d) or ra._sidecar_has_foreign_content(d)
            for d in ra._top_descriptions(root) or [desc]
        ):
            os.remove(xmp_path)
            return
        ra._write_xmp_tree_atomic(root, xmp_path)


def put_versions(desc: ET.Element, text: str) -> None:
    from raw_adjustments import RV_NS

    ET.SubElement(desc, f"{{{RV_NS}}}{VERSIONS_LOCAL}").text = text
