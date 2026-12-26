"""Headless tool implementations (no Qt event loop)."""

from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction
from typing import Any, Callable

from raw_adjustments import (
    DEFAULT_ADJUSTMENTS,
    load_adjustments_for_file,
    load_catalog_for_file,
    write_keywords_for_file,
    write_label_for_file,
    write_rating_for_file,
    write_xmp_adjustments_for_file,
)
from ai_edit_runs import EditRun
from xmp_catalog import COLOR_LABELS, normalize_color_label

from .adjustments import clamp_adjustment_value, clamp_patch, public_adjustments
from .paths import (
    ENV_SHARE_DIR,
    SHARED_PHOTOS_FILENAME,
    PathSandboxError,
    ensure_parent_under_root,
    list_photo_files,
    resolve_under_root,
)
from .preview import LinearBaseCache, render_preview_jpeg


class McpToolError(ValueError):
    pass


_EXPORT_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".webp"})


def _assert_safe_image_dest(dest_path: str, *, source_photo: str = "") -> None:
    """Refuse RAW/source overwrite and existing photos (export / derivative)."""
    ext = os.path.splitext(dest_path)[1].lower()
    if ext not in _EXPORT_IMAGE_EXTS:
        raise McpToolError("dest must be a .jpg/.jpeg/.webp path")
    dest_abs = os.path.abspath(dest_path)
    if source_photo:
        try:
            if os.path.normcase(os.path.realpath(dest_abs)) == os.path.normcase(
                os.path.realpath(source_photo)
            ):
                raise McpToolError("must not overwrite the source photo")
        except OSError:
            pass
    if os.path.lexists(dest_path):
        from raw_file_extensions import get_supported_extensions

        photo_exts = {e.lower() for e in get_supported_extensions()}
        if ext in photo_exts:
            raise McpToolError("refusing to overwrite an existing photo")
        raise McpToolError("refusing to overwrite an existing file")


def _exif_summary(path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from metadata_backend import process_file_from_path

        tags = process_file_from_path(path, details=False) or {}
    except Exception:
        tags = {}

    def _get(*names: str) -> str:
        for name in names:
            tag = tags.get(name)
            if tag is None:
                continue
            text = getattr(tag, "printable", None)
            if text is None:
                text = str(tag)
            text = str(text).strip()
            if text:
                return text
        return ""

    out["make"] = _get("Image Make", "EXIF Make")
    out["model"] = _get("Image Model", "EXIF Model")
    out["lens"] = _get("EXIF LensModel", "Image LensModel", "EXIF LensModel")
    out["iso"] = _get("EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity")
    out["aperture"] = _get("EXIF FNumber")
    out["shutter"] = _get("EXIF ExposureTime")
    out["focal_length"] = _get("EXIF FocalLength")
    out["datetime"] = _get("EXIF DateTimeOriginal", "Image DateTime")
    out["orientation"] = _get("Image Orientation", "EXIF Orientation")
    # Drop empty
    return {k: v for k, v in out.items() if v}


def _number(text: str) -> float:
    """An EXIF value such as "14/5", "2.8" or "[100]"; 0 when it is not a number."""
    try:
        return float(Fraction(text.strip("[] ").split(",")[0]))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _camera_exposure(path: str) -> float | None:
    """How much light the camera's settings let in, in stops. None if not recorded."""
    exif = _exif_summary(path)
    shutter, aperture, iso = (_number(exif.get(k, "")) for k in ("shutter", "aperture", "iso"))
    if min(shutter, aperture, iso) <= 0:
        return None
    return math.log2(shutter * iso / aperture**2)


def _require_file(root: str, path: str) -> str:
    resolved = resolve_under_root(root, path, must_exist=True)
    if not os.path.isfile(resolved):
        raise PathSandboxError(f"Not a file: {path}")
    return resolved


class RawviewerMcpService:
    def __init__(
        self,
        root: str,
        *,
        decode_fn: Callable[..., Any] | None = None,
    ) -> None:
        os.environ.setdefault("RAWVIEWER_ENABLE_EDITING", "1")
        self.root = root
        self.decode_fn = decode_fn
        self.cache = LinearBaseCache()
        share_dir = os.environ.get(ENV_SHARE_DIR, "")
        self.shared = self._read_shared(share_dir)
        name = os.path.basename(share_dir.rstrip("/\\")) or time.strftime(f"server_%Y%m%d_%H%M%S_{os.getpid()}")
        self.run = EditRun.open(name)
        self._numbers: list[str] | None = None

    def _read_shared(self, share_dir: str) -> list[str] | None:
        """Full paths of the photos of this share, or None when the whole root is open."""
        path = os.path.join(share_dir, SHARED_PHOTOS_FILENAME) if share_dir else ""
        if not path or not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as fh:
            names = json.load(fh)
        # Photos removed since then, and anything outside the root, are left out.
        found = []
        for name in names:
            try:
                resolved = resolve_under_root(self.root, name, must_exist=True)
            except PathSandboxError:
                continue
            found.append(resolved)
        return found

    def _photo(self, path: str) -> str:
        photo = _require_file(self.root, path)
        if self.shared is not None and photo not in self.shared:
            raise PathSandboxError(f"Not one of the photos shared: {path}")
        return photo

    def _rel(self, photo: str) -> str:
        return os.path.relpath(photo, self.root)

    def _numbered(self) -> list[str]:
        """Photos in sheet order. Fixed for the session, so numbers keep their meaning."""
        if self._numbers is None:
            from common_image_loader import is_raw_file
            from edit_settings import drop_companion_duplicates
            from raw_adjustments import resolve_xmp_path

            photos = self.shared if self.shared is not None else list_photo_files(self.root)
            self._numbers = drop_companion_duplicates(photos, is_raw_file, resolve_xmp_path)
        return self._numbers

    def _by_reference(self, ref: Any) -> str:
        """A photo by its sheet number or path."""
        text = str(ref).strip()
        if text.isdigit():
            photos = self._numbered()
            if not 1 <= int(text) <= len(photos):
                raise McpToolError(f"There is no photo {text}; the last one is {len(photos)}")
            return self._photo(photos[int(text) - 1])
        return self._photo(text)

    def contact_sheet(
        self, page: int | None = None, photos: list[Any] | None = None
    ) -> dict[str, Any]:
        """Numbered thumbnails, in pages, or of the photos asked for."""
        from . import batch

        everything = self._numbered()
        if photos:
            chosen = list(dict.fromkeys(self._by_reference(p) for p in photos))
            if len(chosen) > batch.PHOTOS_PER_SHEET:
                raise McpToolError(f"At most {batch.PHOTOS_PER_SHEET} photos per sheet")
            page = pages = 1
        else:
            pages = max(1, -(-len(everything) // batch.PHOTOS_PER_SHEET))
            page = int(page or 1)
            if not 1 <= page <= pages:
                raise McpToolError(f"page must be 1 to {pages}")
            start = (page - 1) * batch.PHOTOS_PER_SHEET
            chosen = everything[start : start + batch.PHOTOS_PER_SHEET]
        order = {p: i for i, p in enumerate(everything, start=1)}
        numbered = [(order[p], p) for p in chosen if p in order]
        from share_payload import has_active_xmp_edits

        edited = {p for p in chosen if has_active_xmp_edits(p)}
        jpeg = batch.contact_sheet(
            numbered, edited, lambda p: self._render(p, long_edge=2 * batch._TILE_W)[0]
        )
        lines = []
        for n, photo in numbered:
            exif = _exif_summary(photo)
            facts = [str(n), self._rel(photo), exif.get("datetime", "")]
            if exif.get("shutter"):
                facts.append(
                    f"{exif['shutter']}s f/{_number(exif.get('aperture', '')):g} ISO {exif.get('iso', '?')}"
                )
            if photo in edited:
                facts.append("edited")
            lines.append(" | ".join(f for f in facts if f))
        return {
            "total_photos": len(everything),
            "page": page,
            "pages": pages,
            "photos": lines,
            "jpeg_bytes": jpeg,
        }

    def copy_adjustments(
        self, source: Any, targets: list[Any], *, match_exposure: bool = True
    ) -> dict[str, Any]:
        """The look of one photo on others. Crop, masks and retouching stay as they are."""
        from edit_settings import capture_settings, merge_settings
        from raw_adjustments import RECOVERY_BASELINE_KEY

        from . import batch

        src = self._by_reference(source)
        photos = [p for p in dict.fromkeys(self._by_reference(t) for t in targets or []) if p != src]
        if not photos:
            raise McpToolError("targets must name at least one other photo")
        if len(photos) > batch.MAX_COPIES:
            raise McpToolError(f"At most {batch.MAX_COPIES} targets per call; send the rest in another")
        clip = capture_settings(self._adj(src))
        source_exposure = _camera_exposure(src) if match_exposure else None

        def exposure_difference(photo: str) -> float:
            # The camera's settings are exact. Measured brightness also changes with
            # the framing, so it is only for photos without them.
            own = _camera_exposure(photo)
            if source_exposure is not None and own is not None:
                return source_exposure - own
            return batch.scene_brightness(self._base(src)) - batch.scene_brightness(self._base(photo))

        changed: dict[str, str] = {}
        failed: dict[str, str] = {}
        for photo in photos:
            name = self._rel(photo)
            try:
                after = merge_settings(self._adj(photo), clip)
                after.pop(RECOVERY_BASELINE_KEY, None)
                note = "copied"
                if match_exposure:
                    limit = batch.MAX_EXPOSURE_MATCH
                    wanted = exposure_difference(photo)
                    shift = max(-limit, min(limit, wanted))
                    after["Exposure2012"] = clamp_adjustment_value(
                        "Exposure2012", round(float(after.get("Exposure2012", 0.0)) + shift, 2)
                    )
                    note = f"exposure {after['Exposure2012']:+.2f}"
                    if abs(wanted) > limit:
                        note += f" (taken {wanted:+.1f} stops apart: check it)"
                with self.run.writing(photo):
                    write_xmp_adjustments_for_file(photo, after)
                changed[name] = note
            except Exception as exc:
                failed[name] = str(exc)
        return {"source": self._rel(src), "changed": changed, "failed": failed}

    def undo_changes(self, photos: list[Any] | None = None) -> dict[str, Any]:
        """Return photos to how they were before this run."""
        chosen = [self._by_reference(p) for p in photos] if photos else None
        result = self.run.undo(chosen)
        return {k: [self._rel(p) for p in v] for k, v in result.items()}

    def _adj(self, path: str) -> dict:
        return load_adjustments_for_file(path)

    def _catalog_dict(self, path: str) -> dict[str, Any]:
        """Rating, label, and keywords from a single XMP sidecar parse."""
        rating, label, keywords = load_catalog_for_file(path)
        return {
            "rating": int(rating or 0),
            "label": label or "",
            "keywords": list(keywords or []),
        }

    def _lens_flag(self, adj: dict) -> bool:
        try:
            return float(adj.get("LensCorrectionEnabled", 0.0) or 0.0) > 0.5
        except (TypeError, ValueError):
            return False

    def _base(self, path: str, *, full: bool = False, adj: dict | None = None):
        if adj is None:
            adj = self._adj(path)
        return self.cache.get(
            path,
            use_full_resolution=full,
            apply_lens_correction=self._lens_flag(adj),
            decode_fn=self.decode_fn,
        )

    def list_photos(
        self,
        glob: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        files = list_photo_files(self.root, pattern=glob, limit=None if self.shared is not None else limit)
        if self.shared is not None:
            shared = set(self.shared)
            files = [f for f in files if f in shared][: limit or None]
        rel = [os.path.relpath(p, self.root) for p in files]
        return {"root": self.root, "count": len(rel), "photos": rel}

    def get_photo(self, path: str) -> dict[str, Any]:
        photo = self._photo(path)
        adj = self._adj(photo)
        out: dict[str, Any] = {
            "path": os.path.relpath(photo, self.root),
            "abs_path": photo,
            "exif": _exif_summary(photo),
            "adjustments": public_adjustments(adj),
        }
        out.update(self._catalog_dict(photo))
        return out

    def _render(self, photo: str, *, long_edge: int) -> tuple[bytes, int, int]:
        adj = self._adj(photo)
        base = self._base(photo, full=False, adj=adj)
        # The decode fitted the curve; without it a RAW is much darker than in the app.
        from camera_match import with_camera_match

        return render_preview_jpeg(base, with_camera_match(adj, photo), long_edge=long_edge)

    def get_preview(
        self,
        path: str,
        *,
        long_edge: int = 1000,
    ) -> dict[str, Any]:
        photo = self._photo(path)
        jpeg, w, h = self._render(photo, long_edge=int(long_edge or 1000))
        return {
            "path": os.path.relpath(photo, self.root),
            "width": w,
            "height": h,
            "mime_type": "image/jpeg",
            "jpeg_bytes": jpeg,
        }

    def set_adjustments(self, path: str, adjustments: dict[str, Any]) -> dict[str, Any]:
        photo = self._photo(path)
        patch = clamp_patch(adjustments or {})
        merged = dict(self._adj(photo))
        merged.update(patch)
        with self.run.writing(photo):
            write_xmp_adjustments_for_file(photo, merged)
        # Only what is set: the full list is long, and get_photo has it.
        saved = public_adjustments(self._adj(photo))
        return {
            "path": os.path.relpath(photo, self.root),
            "adjustments": {
                k: v for k, v in saved.items() if k in patch or v != DEFAULT_ADJUSTMENTS.get(k)
            },
        }

    def auto_adjust(self, path: str) -> dict[str, Any]:
        """WB + Light + straighten; does not bake P-key Reconstruct."""
        from raw_adjustments import solve_white_balance_from_sample, wb_reference_temperature
        from raw_auto_adjust import (
            estimate_auto_tone,
            estimate_neutral_rgb,
            estimate_straighten_angle,
        )
        from raw_edit_pipeline import _linear_float_from_buffer, linear_to_display_uint8

        photo = self._photo(path)
        adj = dict(self._adj(photo))
        base = self._base(photo, full=False, adj=adj)
        lin = _linear_float_from_buffer(base)
        updates: dict[str, float] = {}
        skipped: list[str] = []
        parts: list[str] = []

        est = estimate_neutral_rgb(lin)
        if est is None:
            skipped.append("WB")
        else:
            r, g, b = est
            ref_temp = wb_reference_temperature(adj)
            temperature, tint = solve_white_balance_from_sample(r, g, b, ref_temp)
            updates["Temperature"] = clamp_patch({"Temperature": temperature})["Temperature"]
            updates["Tint"] = clamp_patch({"Tint": tint})["Tint"]
            parts.append(f"WB {int(round(temperature))}K")

        tone = estimate_auto_tone(lin)
        if tone is None:
            skipped.append("tone")
        else:
            updates.update(clamp_patch({k: float(v) for k, v in tone.items()}))
            parts.append(f"tone {float(tone.get('Exposure2012', 0.0)):+.2f} EV")

        rgb = None
        try:
            adj0 = dict(adj)
            adj0.update(updates)
            adj0["CropAngle"] = 0.0
            adj0["PerspectiveVertical"] = 0.0
            adj0["PerspectiveHorizontal"] = 0.0
            rgb = linear_to_display_uint8(base, adj0)
        except Exception:
            rgb = None
        if rgb is None:
            skipped.append("straighten")
        else:
            angle = estimate_straighten_angle(rgb)
            if angle is None:
                skipped.append("straighten")
            else:
                import numpy as np

                new_angle = float(np.clip(angle, -45.0, 45.0))
                updates["CropAngle"] = clamp_patch({"CropAngle": new_angle})["CropAngle"]
                parts.append(f"straighten {new_angle:+.1f}°")

        if updates:
            adj.update(updates)
            with self.run.writing(photo):
                write_xmp_adjustments_for_file(photo, adj)
        return {
            "path": os.path.relpath(photo, self.root),
            "applied": parts,
            "skipped": skipped,
            "adjustments": public_adjustments(self._adj(photo)),
        }

    def reset_adjustments(self, path: str) -> dict[str, Any]:
        photo = self._photo(path)
        current = self._adj(photo)
        from raw_adjustments import AS_SHOT_TEMP_KEY

        reset = dict(DEFAULT_ADJUSTMENTS)
        if AS_SHOT_TEMP_KEY in current:
            reset[AS_SHOT_TEMP_KEY] = current[AS_SHOT_TEMP_KEY]
        with self.run.writing(photo):
            write_xmp_adjustments_for_file(photo, reset)
        out: dict[str, Any] = {
            "path": os.path.relpath(photo, self.root),
            "adjustments": public_adjustments(self._adj(photo)),
        }
        out.update(self._catalog_dict(photo))
        return out

    def apply_preset(self, path: str, name: str) -> dict[str, Any]:
        from raw_xmp_presets import merge_preset

        photo = self._photo(path)
        if not name or not str(name).strip():
            raise McpToolError("Preset name is required")
        current = self._adj(photo)
        try:
            merged, _keeps_masks = merge_preset(current, str(name).strip())
        except FileNotFoundError as exc:
            raise McpToolError(f"Preset not found: {name}") from exc
        for key in list(DEFAULT_ADJUSTMENTS):
            if key not in merged:
                continue
            try:
                merged[key] = clamp_adjustment_value(key, merged[key])
            except ValueError:
                merged[key] = DEFAULT_ADJUSTMENTS[key]
        with self.run.writing(photo):
            write_xmp_adjustments_for_file(photo, merged)
        return {
            "path": os.path.relpath(photo, self.root),
            "preset": os.path.basename(str(name)),
            "adjustments": public_adjustments(self._adj(photo)),
        }

    def set_catalog(
        self,
        path: str,
        *,
        rating: int | None = None,
        label: str | None = None,
        keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        photo = self._photo(path)
        if rating is not None:
            r = int(rating)
            if r < 0 or r > 5:
                raise McpToolError("rating must be 0–5")
            with self.run.writing(photo):
                write_rating_for_file(photo, r)
        if label is not None:
            text = str(label).strip()
            if text:
                norm = normalize_color_label(text)
                if norm not in COLOR_LABELS:
                    raise McpToolError(
                        "label must be one of: " + ", ".join(COLOR_LABELS) + " (or empty)"
                    )
                with self.run.writing(photo):
                    write_label_for_file(photo, norm)
            else:
                with self.run.writing(photo):
                    write_label_for_file(photo, "")
        if keywords is not None:
            if isinstance(keywords, str):
                words = [w.strip() for w in keywords.split(",") if w.strip()]
            else:
                words = [str(w).strip() for w in keywords if str(w).strip()]
            with self.run.writing(photo):
                write_keywords_for_file(photo, words)
        out: dict[str, Any] = {"path": os.path.relpath(photo, self.root)}
        out.update(self._catalog_dict(photo))
        return out

    def export_jpeg(
        self,
        path: str,
        dest: str,
        *,
        strip_gps: bool = True,
        long_edge: Any = None,
        quality: Any = None,
    ) -> dict[str, Any]:
        from raw_edit_pipeline import export_adjusted_image
        from share_payload import saved_view_rotation

        try:
            edge = 0 if long_edge in (None, "") else int(long_edge)
            q = 92 if quality in (None, "") else int(quality)
        except (TypeError, ValueError, OverflowError):
            raise McpToolError("long_edge and quality must be whole numbers") from None
        if (edge and edge < 16) or not 1 <= q <= 100:
            raise McpToolError("long_edge must be at least 16 and quality from 1 to 100")
        photo = self._photo(path)
        dest_path = ensure_parent_under_root(self.root, dest)
        _assert_safe_image_dest(dest_path, source_photo=photo)
        parent = os.path.dirname(dest_path)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
            if not os.path.isdir(parent) or not (
                os.path.normcase(os.path.realpath(parent)).startswith(
                    os.path.normcase(os.path.realpath(self.root)) + os.sep
                )
            ):
                raise PathSandboxError("Could not create export directory under root")
        adj = self._adj(photo)
        base = self._base(photo, full=True, adj=adj)
        extra: dict[str, Any] = {
            "output_path": dest_path,
            "rgb_linear": base,
            "adj": adj,
            "strip_gps": bool(strip_gps),
            "watermark_text": "",
            "source_path": photo,
            "copy_metadata": True,
            "rotate_degrees": saved_view_rotation(photo),
            "quality": q,
            "resize": ("long", edge) if edge else None,
        }
        export_adjusted_image("jpeg", **extra)
        return {
            "path": os.path.relpath(photo, self.root),
            "dest": os.path.relpath(dest_path, self.root),
            "strip_gps": bool(strip_gps),
        }

    def _share_folder_image(self, image_file: str, ext: str) -> bytes:
        """A picture the agent saved in the share folder, as JPEG or WebP bytes."""
        share_dir = os.environ.get(ENV_SHARE_DIR, "")
        if not share_dir or not os.path.isdir(share_dir):
            raise McpToolError("image_file works only for a share from RAWviewer; use image_base64")
        path = resolve_under_root(share_dir, image_file, must_exist=True)
        import io

        from PIL import Image

        wanted = "WEBP" if ext == ".webp" else "JPEG"
        try:
            with Image.open(path) as im:
                if im.format == wanted:
                    with open(path, "rb") as fh:
                        return fh.read()
                out = io.BytesIO()
                im.convert("RGB").save(out, format=wanted, quality=95)
                return out.getvalue()
        except OSError as exc:
            raise McpToolError(f"image_file is not a readable picture: {exc}") from exc

    def save_derivative(
        self,
        dest: str,
        image_base64: str,
        *,
        source: str = "",
        image_file: str = "",
    ) -> dict[str, Any]:
        """Write a new JPEG/WebP under the root. Never overwrites the source/RAW."""
        import base64

        dest_text = str(dest or "").strip()
        source_photo = ""
        if source:
            source_photo = self._photo(source)
        if not dest_text:
            if not source_photo:
                raise McpToolError(
                    "dest is required (or pass source to use {name}_gen.jpg)"
                )
            dest_text = os.path.splitext(source_photo)[0] + "_gen.jpg"
        dest_path = ensure_parent_under_root(self.root, dest_text)
        _assert_safe_image_dest(dest_path, source_photo=source_photo)
        ext = os.path.splitext(dest_path)[1].lower()
        if image_file:
            data = self._share_folder_image(image_file, ext)
        else:
            raw = str(image_base64 or "").strip()
            if raw.startswith("data:") and "," in raw:
                raw = raw.split(",", 1)[1]
            try:
                data = base64.b64decode(raw)
            except Exception as exc:
                raise McpToolError(f"image_base64 is not valid base64: {exc}") from exc
        if not data:
            raise McpToolError("image data is empty")
        max_bytes = 25 * 1024 * 1024
        if len(data) > max_bytes:
            raise McpToolError("image exceeds size cap (25 MB)")
        if ext in {".jpg", ".jpeg"} and data[:2] != b"\xff\xd8":
            raise McpToolError("payload is not a JPEG")
        if ext == ".webp" and not (data[:4] == b"RIFF" and b"WEBP" in data[:16]):
            raise McpToolError("payload is not a WebP")
        parent = os.path.dirname(dest_path)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
            from .paths import is_within_root

            if not is_within_root(self.root, parent):
                raise PathSandboxError("Could not create derivative directory under root")
        with open(dest_path, "wb") as fh:
            fh.write(data)
        return {
            "dest": os.path.relpath(dest_path, self.root),
            "bytes": len(data),
        }
