"""Creative 3D LUT (.cube) load / apply for the Adjust pipeline.

LUTs are managed as files under the app support ``luts/`` directory. The
active look is referenced from XMP via ``CreativeLUTName`` (basename),
``CreativeLUTAmount`` (0–100 strength; 0 = off), and
``CreativeLUTWorkingSpace`` (``Rec709`` | ``Linear``).

Default working space is **Rec709**: apply after the BT.709/dcraw gamma
encode so typical creative .cube files (Resolve / PS display-referred)
land in the domain they expect. **Linear** restores the older
display-linear (pre-encode) apply for scene-referred / identity cubes.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

LUT_NAME_KEY = "CreativeLUTName"
LUT_AMOUNT_KEY = "CreativeLUTAmount"
LUT_SPACE_KEY = "CreativeLUTWorkingSpace"
LUT_SPACE_REC709 = "Rec709"
LUT_SPACE_LINEAR = "Linear"
LUT_SPACE_DEFAULT = LUT_SPACE_REC709
LUT_KEYS = (LUT_NAME_KEY, LUT_AMOUNT_KEY, LUT_SPACE_KEY)


@dataclass
class CubeLUT:
    title: str
    size: int
    data: np.ndarray  # (N,N,N,3) float32 RGB, index order [b,g,r] per .cube convention
    domain_min: np.ndarray
    domain_max: np.ndarray


_LUT_CACHE: dict[str, tuple[tuple[int, int, int], CubeLUT]] = {}


def lut_file_stamp(path: str) -> tuple[int, int, int] | None:
    try:
        stat = os.stat(path)
        return stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns
    except OSError:
        return None


def luts_dir() -> str:
    root = ""
    try:
        from PyQt6.QtCore import QStandardPaths

        root = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppDataLocation
        )
    except Exception:
        root = ""
    # Offscreen / unnamed QApplication can yield a useless path like "/…/-c".
    if not root or os.path.basename(root.rstrip(os.sep)) in {"", "-", "-c"}:
        root = os.path.join(os.path.expanduser("~"), ".rawviewer")
    path = os.path.join(root, "luts")
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        path = os.path.join(os.path.expanduser("~"), ".rawviewer", "luts")
        os.makedirs(path, exist_ok=True)
    return path


def list_managed_luts() -> list[str]:
    """Basenames of managed ``.cube`` files (sorted)."""
    d = luts_dir()
    names = [f for f in os.listdir(d) if f.lower().endswith(".cube")]
    return sorted(names, key=str.lower)


def import_cube_file(src_path: str) -> str:
    """Copy a ``.cube`` into the managed folder; return basename."""
    if not src_path or not os.path.isfile(src_path):
        raise FileNotFoundError(src_path)
    if not src_path.lower().endswith(".cube"):
        raise ValueError("Only .cube LUT files are supported")
    # Validate parse before copying.
    parse_cube_file(src_path)
    dest_name = os.path.basename(src_path)
    dest = os.path.join(luts_dir(), dest_name)
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copy2(src_path, dest)
    _LUT_CACHE.pop(dest, None)
    return dest_name


def remove_managed_lut(name: str) -> None:
    path = os.path.join(luts_dir(), os.path.basename(name))
    if os.path.isfile(path):
        os.remove(path)
    _LUT_CACHE.pop(path, None)


def rename_managed_lut(old_name: str, new_name: str) -> str:
    """Rename a managed LUT on disk; return the name actually used.

    The list shows filenames because that is what a ``.cube`` *is* -- there
    is no separate title inside the format -- so renaming the row means
    renaming the file. The extension is preserved whatever the user types,
    and a name that would collide or escape the managed folder is refused
    rather than silently adjusted.
    """
    old_base = os.path.basename(old_name or "")
    src = os.path.join(luts_dir(), old_base)
    if not old_base or not os.path.isfile(src):
        raise FileNotFoundError(old_name)

    wanted = os.path.basename((new_name or "").strip())
    wanted = _sanitize_look_name(wanted)
    if not wanted:
        raise ValueError("A LUT needs a name")
    if not wanted.lower().endswith(".cube"):
        wanted += ".cube"
    if wanted == old_base:
        return old_base

    dest = os.path.join(luts_dir(), wanted)
    if os.path.exists(dest):
        raise FileExistsError(wanted)
    os.rename(src, dest)
    _LUT_CACHE.pop(src, None)
    _LUT_CACHE.pop(dest, None)
    return wanted


def _sanitize_look_name(name: str) -> str:
    """Strip anything that would make the name a path or an invalid file."""
    cleaned = "".join(c for c in (name or "") if c not in '\\/:*?"<>|').strip()
    return cleaned.strip(". ")


def managed_lut_path(name: str) -> str:
    return os.path.join(luts_dir(), os.path.basename(name or ""))


def parse_cube_file(path: str) -> CubeLUT:
    """Parse an Adobe/.cube 3D LUT file."""
    size = None
    title = os.path.splitext(os.path.basename(path))[0]
    dmin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dmax = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            up = line.upper()
            if up.startswith("TITLE"):
                m = re.search(r'TITLE\s+"([^"]*)"', line, re.I)
                if m:
                    title = m.group(1)
                continue
            if up.startswith("LUT_3D_SIZE"):
                size = int(line.split()[-1])
                continue
            if up.startswith("DOMAIN_MIN"):
                parts = line.split()
                dmin = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
                continue
            if up.startswith("DOMAIN_MAX"):
                parts = line.split()
                dmax = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
                continue
            if up.startswith("LUT_1D_SIZE"):
                raise ValueError("1D .cube LUTs are not supported (need LUT_3D_SIZE)")
            parts = line.split()
            if len(parts) >= 3:
                try:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue
    if not size or size < 2:
        raise ValueError(f"Invalid or missing LUT_3D_SIZE in {path}")
    expected = size * size * size
    if len(rows) < expected:
        raise ValueError(f"Expected {expected} LUT rows, got {len(rows)}")
    data = np.asarray(rows[:expected], dtype=np.float32).reshape(size, size, size, 3)
    return CubeLUT(title=title, size=size, data=data, domain_min=dmin, domain_max=dmax)


def load_managed_lut(name: str) -> Optional[CubeLUT]:
    path = managed_lut_path(name)
    stamp = lut_file_stamp(path)
    if not name or stamp is None:
        return None
    cached = _LUT_CACHE.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    lut = parse_cube_file(path)
    _LUT_CACHE[path] = (stamp, lut)
    return lut


def lut_working_space(adj: dict | None) -> str:
    """Return ``Rec709`` (default) or ``Linear`` from adjustments."""
    if not adj:
        return LUT_SPACE_DEFAULT
    raw = str(adj.get(LUT_SPACE_KEY, "") or "").strip()
    if not raw:
        return LUT_SPACE_DEFAULT
    key = raw.lower().replace(".", "").replace("_", "").replace("-", "")
    if key in ("linear", "lin", "scene", "scenelinear"):
        return LUT_SPACE_LINEAR
    if key in ("rec709", "709", "bt709", "gamma", "display", "srgb"):
        return LUT_SPACE_REC709
    return LUT_SPACE_DEFAULT


def apply_cube_lut(img: np.ndarray, lut: CubeLUT, amount: float = 100.0) -> np.ndarray:
    """Apply a 3D LUT to RGB float [0,1] (any transfer the caller chose)."""
    if img is None or lut is None:
        return img
    a = float(amount) / 100.0
    if a <= 1e-4:
        return img
    a = min(1.0, max(0.0, a))
    try:
        from rawviewer_core_bridge import rust_apply_cube_lut_f32

        rust_out = rust_apply_cube_lut_f32(img, lut.data, lut.domain_min, lut.domain_max, a)
        if rust_out is not None:
            return rust_out
    except Exception:
        pass
    rgb = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    # Map into LUT domain.
    span = np.maximum(lut.domain_max - lut.domain_min, 1e-6)
    x = (rgb - lut.domain_min) / span
    x = np.clip(x, 0.0, 1.0)
    n = lut.size
    # .cube data order: R changes fastest, then G, then B → reshape (B,G,R,3)
    # After reshape(size,size,size,3) with rows in that order, index [b,g,r].
    grid = lut.data
    coords = x * (n - 1)
    r0 = np.floor(coords[..., 0]).astype(np.int32)
    g0 = np.floor(coords[..., 1]).astype(np.int32)
    b0 = np.floor(coords[..., 2]).astype(np.int32)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)
    fr = coords[..., 0] - r0.astype(np.float32)
    fg = coords[..., 1] - g0.astype(np.float32)
    fb = coords[..., 2] - b0.astype(np.float32)

    def sample(bi, gi, ri):
        return grid[bi, gi, ri]

    c000 = sample(b0, g0, r0)
    c100 = sample(b0, g0, r1)
    c010 = sample(b0, g1, r0)
    c110 = sample(b0, g1, r1)
    c001 = sample(b1, g0, r0)
    c101 = sample(b1, g0, r1)
    c011 = sample(b1, g1, r0)
    c111 = sample(b1, g1, r1)
    fr = fr[..., None]
    fg = fg[..., None]
    fb = fb[..., None]
    c00 = c000 * (1 - fr) + c100 * fr
    c10 = c010 * (1 - fr) + c110 * fr
    c01 = c001 * (1 - fr) + c101 * fr
    c11 = c011 * (1 - fr) + c111 * fr
    c0 = c00 * (1 - fg) + c10 * fg
    c1 = c01 * (1 - fg) + c11 * fg
    mapped = c0 * (1 - fb) + c1 * fb
    if a >= 1.0 - 1e-4:
        return np.clip(mapped, 0.0, 1.0)
    return np.clip(rgb * (1.0 - a) + mapped * a, 0.0, 1.0)


def apply_creative_lut(img: np.ndarray, adj: dict | None) -> np.ndarray:
    """Apply managed LUT to float RGB [0,1] (caller chooses Linear vs encoded domain)."""
    if img is None or not adj:
        return img
    name = str(adj.get(LUT_NAME_KEY, "") or "").strip()
    amount = float(adj.get(LUT_AMOUNT_KEY, 0.0) or 0.0)
    if not name or abs(amount) < 1e-3:
        return img
    lut = load_managed_lut(name)
    if lut is None:
        return img
    return apply_cube_lut(img, lut, amount)


def apply_creative_lut_encoded(
    encoded: np.ndarray, adj: dict | None, peak: float
) -> np.ndarray:
    """Apply LUT on display-encoded pixels (uint8/uint16), return same dtype."""
    if encoded is None or not adj:
        return encoded
    name = str(adj.get(LUT_NAME_KEY, "") or "").strip()
    amount = float(adj.get(LUT_AMOUNT_KEY, 0.0) or 0.0)
    if not name or abs(amount) < 1e-3:
        return encoded
    peak_f = float(peak) if peak else 255.0
    f = encoded.astype(np.float32) / peak_f
    out = apply_creative_lut(f, adj)
    if encoded.dtype == np.uint8 or peak_f <= 255.5:
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    max_v = float(np.iinfo(encoded.dtype).max) if np.issubdtype(encoded.dtype, np.integer) else peak_f
    return np.clip(out * peak_f + 0.5, 0, max_v).astype(encoded.dtype)


def apply_pipeline_lut_linear(display_linear: np.ndarray, adj: dict | None) -> np.ndarray:
    """Pre-encode apply when working space is Linear."""
    if lut_working_space(adj) != LUT_SPACE_LINEAR:
        return display_linear
    return apply_creative_lut(display_linear, adj)


def apply_pipeline_lut_encoded(
    encoded: np.ndarray, adj: dict | None, peak: float
) -> np.ndarray:
    """Post-gamma apply when working space is Rec709 (default)."""
    if lut_working_space(adj) == LUT_SPACE_LINEAR:
        return encoded
    return apply_creative_lut_encoded(encoded, adj, peak)


# Chooser thumbs: tiny as-shot display, then LUT only (no Exposure/WB/tone/masks).
LUT_PREVIEW_LONG_EDGE = 384  # Looks grid tiles are 190 px wide (380 on Retina)
LUT_PREVIEW_AMOUNT = 100.0


def lut_chooser_identity_adj(adj: dict | None = None) -> dict:
    """Adj used to render the LUT-chooser base (as-shot / defaults).

    Callers may pass the live Adjust dict; Exposure, WB, tone, HSL, masks,
    vignette, and LUT amount/name are ignored so thumbs never bake user
    grading. Only ``AsShotTemperature`` is kept so Temperature stays at
    as-shot (identity WB).
    """
    from raw_adjustments import AS_SHOT_TEMP_KEY

    out: dict = {}
    shot = (adj or {}).get(AS_SHOT_TEMP_KEY)
    if shot is None:
        return out
    try:
        val = float(shot)
    except (TypeError, ValueError):
        return out
    out[AS_SHOT_TEMP_KEY] = val
    out["Temperature"] = val
    return out


def lut_chooser_as_shot_display_u8(
    base: np.ndarray,
    adj: dict | None = None,
) -> np.ndarray:
    """Tiny as-shot display RGB for LUT thumbs.

    Downscales once, then encodes with identity adj. ``adj`` is accepted so
    a helper call can pass the live Adjust dict; Exposure and other user
    sliders are ignored (see ``lut_chooser_identity_adj``). uint8 buffers
    are treated as already display-referred (embedded JPEG / browse).
    """
    identity = lut_chooser_identity_adj(adj)
    tiny = downscale_rgb_for_lut_preview(base)
    if tiny is None or getattr(tiny, "ndim", 0) < 2:
        return tiny
    if getattr(tiny, "dtype", None) == np.uint8:
        return np.ascontiguousarray(tiny)
    from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer

    lin = process_linear_edit_buffer(tiny, identity, preview=True)
    return np.ascontiguousarray(linear_to_display_uint8(lin, identity))


def lut_preview_cache_key(
    image_token: str,
    lut_id: str,
    amount: float = LUT_PREVIEW_AMOUNT,
    space: str = LUT_SPACE_DEFAULT,
) -> tuple:
    """Cache key: ``(image_path_or_generation, lut_id, amount, space)`` → pixmap."""
    return (
        str(image_token or ""),
        str(lut_id or ""),
        int(round(float(amount))),
        str(space or LUT_SPACE_DEFAULT),
    )


def downscale_rgb_for_lut_preview(
    rgb: np.ndarray, long_edge: int = LUT_PREVIEW_LONG_EDGE
) -> np.ndarray:
    """Resize RGB to ``long_edge`` (Looks grid tile source). Preserves dtype (uint8 display or linear)."""
    if rgb is None or getattr(rgb, "ndim", 0) < 2:
        return rgb
    h = int(rgb.shape[0])
    w = int(rgb.shape[1])
    m = max(h, w)
    edge = max(16, int(long_edge))
    if m <= edge:
        return np.ascontiguousarray(rgb)
    import cv2

    scale = edge / float(m)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _u8_to_linear_approx(encoded: np.ndarray) -> np.ndarray:
    """Approximate BT.709 EOTF inverse for Linear-space LUT thumbs."""
    x = encoded.astype(np.float32) / 255.0
    return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45)).astype(
        np.float32
    )


def _linear_to_u8_bt709(linear: np.ndarray) -> np.ndarray:
    from fast_raw_decode import _gamma_lut8

    idx = np.clip(linear.astype(np.float32) * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return np.ascontiguousarray(_gamma_lut8()[idx])


def apply_lut_to_preview_uint8(
    rgb_u8: np.ndarray,
    lut_name: str,
    amount: float = LUT_PREVIEW_AMOUNT,
    space: str = LUT_SPACE_DEFAULT,
) -> np.ndarray:
    """Apply one managed LUT to a tiny uint8 RGB preview (display-stage, not full pipeline)."""
    if rgb_u8 is None or not lut_name:
        return rgb_u8
    adj = {
        LUT_NAME_KEY: str(lut_name),
        LUT_AMOUNT_KEY: float(amount),
        LUT_SPACE_KEY: space or LUT_SPACE_DEFAULT,
    }
    if lut_working_space(adj) == LUT_SPACE_LINEAR:
        lin = _u8_to_linear_approx(rgb_u8)
        mapped = apply_creative_lut(lin, adj)
        return _linear_to_u8_bt709(mapped)
    return apply_creative_lut_encoded(rgb_u8, adj, 255.0)


def render_lut_chooser_previews(
    base_u8: np.ndarray,
    lut_names: list[str],
    *,
    amount: float = LUT_PREVIEW_AMOUNT,
    space: str = LUT_SPACE_DEFAULT,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> dict[str, np.ndarray]:
    """Map ``lut_id`` → uint8 RGB. Empty ``lut_id`` is identity (no LUT)."""
    if base_u8 is None:
        return {}
    tiny = downscale_rgb_for_lut_preview(base_u8)
    if tiny.dtype != np.uint8:
        tiny = np.clip(np.asarray(tiny, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(
            np.uint8
        )
    tiny = np.ascontiguousarray(tiny)
    out: dict[str, np.ndarray] = {"": tiny}
    for name in lut_names:
        if is_cancelled is not None and is_cancelled():
            return {}
        if not name:
            continue
        out[str(name)] = apply_lut_to_preview_uint8(tiny, name, amount, space)
    return out
