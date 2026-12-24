"""User-managed custom ONNX classification models (SkySpotter-compatible + general).

Allows users to add, configure, toggle, run, and remove custom image classifiers
(e.g. military/civilian aircraft, birds, wildlife, trains, cars) directly from
Settings -> AI & Models without requiring PyTorch or separate app editions.

Storage layout:
    ~/.rawviewer/custom_models/<model_id>/
        manifest.json
        <model>.onnx  (+ optional <model>.onnx.data)
        labels.txt    (optional human-readable copy)
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

NORM_PRESETS: Dict[str, Tuple[List[float], List[float]]] = {
    "vit": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "zero_one": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
}

NORM_CHOICES = (
    ("auto", "Auto (from preprocessor_config.json / ViT default)"),
    ("vit", "ViT / SkySpotter ([-1, 1])"),
    ("imagenet", "ImageNet (mean 0.485/0.456/0.406)"),
    ("zero_one", "Unit range ([0, 1])"),
)

RESIZE_CHOICES = (
    ("letterbox", "Letterbox (keep proportions, black bars)"),
    ("resize", "Stretch to square (fills the input)"),
    ("center_crop", "Center crop (cuts off the long sides)"),
)

SKIP_LABELS = frozenset({"", "unknown", "unidentified", "n/a", "none", "other", "background"})


class CustomModelImportError(ValueError):
    """Raised when a user-supplied custom model file/folder/zip cannot be imported."""


@dataclass
class CustomModelSpec:
    id: str
    name: str
    onnx_file: str = "model.onnx"
    labels: List[str] = field(default_factory=list)
    input_size: int = 384
    norm_mode: str = "auto"  # "auto" | "vit" | "imagenet" | "zero_one"
    norm_mean: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    norm_std: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    resize_mode: str = "letterbox"  # "letterbox" | "resize" | "center_crop"
    crop_subject: bool = True
    # No label when the isolated subject spans less than this share of the photo
    # in both directions. 0 = off: a small bird is still a normal subject.
    min_subject_fraction: float = 0.0
    confidence_threshold: float = 0.40
    enabled: bool = True
    auto_run_on_index: bool = False  # Manual trigger by default; per-model toggle
    write_xmp_keywords: bool = False
    created_at: float = 0.0
    source_hint: str = ""

    def effective_norm(self) -> Tuple[List[float], List[float]]:
        mode = (self.norm_mode or "auto").strip().lower()
        if mode in NORM_PRESETS:
            return NORM_PRESETS[mode]
        mean = list(self.norm_mean) if len(self.norm_mean) == 3 else [0.5, 0.5, 0.5]
        std = list(self.norm_std) if len(self.norm_std) == 3 else [0.5, 0.5, 0.5]
        std = [s if abs(float(s)) > 1e-6 else 1.0 for s in std]
        return [float(m) for m in mean], [float(s) for s in std]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CustomModelSpec":
        d = dict(data or {})
        return cls(
            id=str(d.get("id") or "").strip(),
            name=str(d.get("name") or d.get("id") or "Custom Model").strip(),
            onnx_file=str(d.get("onnx_file") or "model.onnx").strip(),
            labels=[str(x).strip() for x in (d.get("labels") or []) if str(x).strip()],
            input_size=max(32, min(2048, int(d.get("input_size") or 384))),
            norm_mode=str(d.get("norm_mode") or "auto").strip().lower(),
            norm_mean=[float(x) for x in (d.get("norm_mean") or [0.5, 0.5, 0.5])[:3]],
            norm_std=[float(x) for x in (d.get("norm_std") or [0.5, 0.5, 0.5])[:3]],
            resize_mode=str(d.get("resize_mode") or "letterbox").strip().lower(),
            crop_subject=bool(d.get("crop_subject", True)),
            min_subject_fraction=max(0.0, min(0.9, float(d.get("min_subject_fraction") or 0.0))),
            confidence_threshold=max(0.05, min(0.99, float(d.get("confidence_threshold", 0.40)))),
            enabled=bool(d.get("enabled", True)),
            auto_run_on_index=bool(d.get("auto_run_on_index", False)),
            write_xmp_keywords=bool(d.get("write_xmp_keywords", False)),
            created_at=float(d.get("created_at") or 0.0),
            source_hint=str(d.get("source_hint") or ""),
        )


# Settings that can change which label a photo gets.
_LABEL_FIELDS = (
    "input_size",
    "norm_mode",
    "resize_mode",
    "crop_subject",
    "min_subject_fraction",
    "confidence_threshold",
)


def labels_may_differ(old: CustomModelSpec, new: CustomModelSpec) -> bool:
    """True when labels stored under ``old`` may no longer match ``new``."""
    return any(getattr(old, f) != getattr(new, f) for f in _LABEL_FIELDS)


def custom_models_root() -> Path:
    """Return directory storing installed custom models."""
    override = os.environ.get("RAWVIEWER_CUSTOM_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".rawviewer" / "custom_models"


def model_dir_for(model_id: str) -> Path:
    return custom_models_root() / _slugify(model_id)


def model_onnx_path(spec: CustomModelSpec) -> Path:
    return model_dir_for(spec.id) / (spec.onnx_file or "model.onnx")


def model_disk_size_bytes(model_id: str) -> int:
    root = model_dir_for(model_id)
    if not root.exists():
        return 0
    total = 0
    for r, _dirs, files in os.walk(root):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(r, fn))
            except OSError:
                pass
    return total


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", (text or "").strip().lower()).strip("-_")
    return s[:64] or "custom-model"


# ---------------------------------------------------------------------------
# Registry CRUD
# ---------------------------------------------------------------------------


def list_custom_models() -> List[CustomModelSpec]:
    """Return all installed custom models sorted by creation time / name."""
    root = custom_models_root()
    if not root.is_dir():
        return []
    specs: List[CustomModelSpec] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        mf = child / "manifest.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            spec = CustomModelSpec.from_dict(data)
            if not spec.id:
                spec.id = child.name
            if not spec.labels:
                lbl_file = child / "labels.txt"
                if lbl_file.is_file():
                    spec.labels = _parse_labels_txt(lbl_file)
            specs.append(spec)
        except Exception as exc:
            logger.warning("Skipping corrupt custom model manifest %s: %s", mf, exc)
    specs.sort(key=lambda s: (s.created_at or 0.0, s.name.lower()))
    return specs


def get_custom_model(model_id: str) -> Optional[CustomModelSpec]:
    for spec in list_custom_models():
        if spec.id == model_id:
            return spec
    return None


def save_custom_model_spec(spec: CustomModelSpec) -> CustomModelSpec:
    d = model_dir_for(spec.id)
    d.mkdir(parents=True, exist_ok=True)
    mf = d / "manifest.json"
    mf.write_text(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    if spec.labels:
        (d / "labels.txt").write_text("\n".join(spec.labels) + "\n", encoding="utf-8")
    return spec


def update_custom_model(model_id: str, **updates: Any) -> Optional[CustomModelSpec]:
    spec = get_custom_model(model_id)
    if spec is None:
        return None
    data = spec.to_dict()
    data.update(updates)
    data["id"] = spec.id
    updated = CustomModelSpec.from_dict(data)
    save_custom_model_spec(updated)
    release_custom_model_sessions(model_id)
    return updated


def remove_custom_model(model_id: str, *, delete_files: bool = True) -> bool:
    """Remove a custom model from the registry and optionally delete its weights."""
    release_custom_model_sessions(model_id)
    d = model_dir_for(model_id)
    if not d.exists():
        return False
    try:
        if delete_files:
            shutil.rmtree(d)
        else:
            mf = d / "manifest.json"
            if mf.is_file():
                mf.unlink()
        return True
    except OSError as exc:
        logger.warning("Failed to remove custom model %s: %s", model_id, exc)
        return False


def enabled_custom_models(*, auto_only: bool = False) -> List[CustomModelSpec]:
    out = []
    for spec in list_custom_models():
        if not spec.enabled:
            continue
        if auto_only and not spec.auto_run_on_index:
            continue
        if model_onnx_path(spec).is_file():
            out.append(spec)
    return out


# ---------------------------------------------------------------------------
# Discovery, Parsing & Import (ONNX file / Folder / Zip / SkySpotter)
# ---------------------------------------------------------------------------


def _parse_labels_txt(path: Path) -> List[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # Support optional "0: F-16" or "0\tF-16" formats as well as plain lines
        m = re.match(r"^\d+\s*[:\t]\s*(.+)$", s)
        out.append(m.group(1).strip() if m else s)
    return out


def _parse_labels_from_config_json(path: Path) -> List[str]:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    id2label = cfg.get("id2label")
    if isinstance(id2label, dict) and id2label:
        items: List[Tuple[int, str]] = []
        for k, v in id2label.items():
            try:
                items.append((int(k), str(v).strip()))
            except (TypeError, ValueError):
                pass
        if items:
            items.sort(key=lambda kv: kv[0])
            return [v for _, v in items]
    return []


def _resize_mode_from_config(cfg: Dict[str, Any]) -> Optional[str]:
    """How a Hugging Face preprocessor config fits photos to the input.

    None when the config does not say. A wrong guess costs accuracy silently, so
    the caller falls back to the default and tells the user instead.
    """
    if cfg.get("do_resize") is False:
        return None
    if cfg.get("do_center_crop"):
        return "center_crop"
    if cfg.get("do_pad"):
        return "letterbox"
    size = cfg.get("size")
    if isinstance(size, dict) and size.get("height") and size.get("width"):
        return "resize"
    # Older configs store one number, which means a square stretch, except for
    # processors with crop_pct (ConvNeXt), where it depends on the size.
    if isinstance(size, int) and not isinstance(size, bool) and "crop_pct" not in cfg:
        return "resize"
    return None


def _parse_rawviewer_section(section: Any) -> Dict[str, Any]:
    """Optional ``"rawviewer"`` block, for what the standard config cannot express."""
    out: Dict[str, Any] = {}
    if not isinstance(section, dict):
        return out
    mode = section.get("resize_mode")
    if mode in {code for code, _ in RESIZE_CHOICES}:
        out["resize_mode"] = mode
    if isinstance(section.get("crop_subject"), bool):
        out["crop_subject"] = section["crop_subject"]
    fraction = section.get("min_subject_fraction")
    if (
        isinstance(fraction, (int, float))
        and not isinstance(fraction, bool)
        and 0 <= fraction <= 0.9
    ):
        out["min_subject_fraction"] = float(fraction)
    return out


def _parse_preprocessor_config(path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return out
    if not isinstance(cfg, dict):
        return out
    mode = _resize_mode_from_config(cfg)
    if mode:
        out["resize_mode"] = mode
    out.update(_parse_rawviewer_section(cfg.get("rawviewer")))
    # With a center crop the model sees crop_size; size is the step before it.
    size = (cfg.get("crop_size") if cfg.get("do_center_crop") else None) or cfg.get("size")
    if isinstance(size, int) and size > 0:
        out["input_size"] = int(size)
    elif isinstance(size, dict):
        h = size.get("height") or size.get("shortest_edge") or size.get("longest_edge")
        if isinstance(h, int) and h > 0:
            out["input_size"] = int(h)
    mean = cfg.get("image_mean")
    std = cfg.get("image_std")
    if (
        isinstance(mean, list)
        and len(mean) == 3
        and isinstance(std, list)
        and len(std) == 3
    ):
        out["norm_mean"] = [float(x) for x in mean]
        out["norm_std"] = [float(x) for x in std]
    return out


def _pick_onnx_in_dir(folder: Path) -> Optional[Path]:
    preferred = (
        "super_specialist_quantized.onnx",
        "super_specialist.onnx",
        "model_quantized.onnx",
        "model.onnx",
    )
    for name in preferred:
        p = folder / name
        if p.is_file():
            return p
    found = sorted(folder.glob("*.onnx"))
    if found:
        return found[0]
    # Check 1 level deeper (common when extracting a release zip)
    for sub in sorted(folder.iterdir()):
        if sub.is_dir():
            for name in preferred:
                p = sub / name
                if p.is_file():
                    return p
            deep = sorted(sub.glob("*.onnx"))
            if deep:
                return deep[0]
    return None


def _inspect_onnx_shapes(onnx_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Return (input_size, num_classes) by inspecting ONNX session metadata."""
    try:
        from ai_runtime import import_onnxruntime

        ort = import_onnxruntime()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        in_shape = list(inp.shape or [])
        out_shape = list(out.shape or [])

        input_size = None
        if len(in_shape) == 4:
            # NCHW: [B, 3, H, W] vs NHWC: [B, H, W, 3]
            if in_shape[1] == 3 and isinstance(in_shape[2], int) and in_shape[2] > 0:
                input_size = int(in_shape[2])
            elif in_shape[3] == 3 and isinstance(in_shape[1], int) and in_shape[1] > 0:
                input_size = int(in_shape[1])
            elif isinstance(in_shape[2], int) and in_shape[2] > 0:
                input_size = int(in_shape[2])

        num_classes = None
        if len(out_shape) >= 2 and isinstance(out_shape[-1], int) and out_shape[-1] > 1:
            num_classes = int(out_shape[-1])
        return input_size, num_classes
    except Exception as exc:
        logger.debug("ONNX shape inspection skipped for %s: %s", onnx_path, exc)
        return None, None


def _try_export_hf_checkpoint_to_onnx(checkpoint_dir: Path, dst_onnx: Path) -> bool:
    """Optional dev-env fallback: export a HuggingFace image classifier checkpoint."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except Exception:
        return False
    try:
        model = AutoModelForImageClassification.from_pretrained(str(checkpoint_dir))
        model.eval()
        proc = AutoImageProcessor.from_pretrained(str(checkpoint_dir))
        sz = getattr(proc, "size", None)
        h = 384
        if isinstance(sz, dict):
            h = int(sz.get("height") or sz.get("shortest_edge") or 384)
        elif isinstance(sz, int):
            h = int(sz)
        dummy = torch.randn(1, 3, h, h)
        torch.onnx.export(
            model,
            dummy,
            str(dst_onnx),
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=14,
        )
        return dst_onnx.is_file()
    except Exception as exc:
        logger.warning("Auto-export of HuggingFace checkpoint failed: %s", exc)
        return False


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_real = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_real)):
                raise CustomModelImportError("Unsafe archive path detected in zip file.")
        zf.extractall(dest_dir)


def inspect_model_source(source_path: str | Path) -> Dict[str, Any]:
    """Inspect a candidate .onnx file, folder, or .zip without installing it yet."""
    src = Path(source_path)
    if not src.exists():
        raise CustomModelImportError(f"Path does not exist: {src}")

    tmp_dir: Optional[Path] = None
    try:
        if src.is_file() and src.suffix.lower() == ".zip":
            tmp_dir = Path(tempfile.mkdtemp(prefix="rv_model_inspect_"))
            _safe_extract_zip(src, tmp_dir)
            work_dir = tmp_dir
            onnx_file = _pick_onnx_in_dir(work_dir)
            default_name = src.stem
        elif src.is_file() and src.suffix.lower() == ".onnx":
            onnx_file = src
            work_dir = src.parent
            default_name = src.stem
        elif src.is_dir():
            work_dir = src
            onnx_file = _pick_onnx_in_dir(work_dir)
            default_name = src.name
        else:
            raise CustomModelImportError(
                "Select an .onnx model file, a model folder, or a .zip bundle."
            )

        search_dir = onnx_file.parent if onnx_file is not None else work_dir
        has_safetensors = (search_dir / "model.safetensors").is_file()
        if onnx_file is None and not has_safetensors:
            raise CustomModelImportError(
                "No .onnx model file found in the selected folder or archive."
            )

        labels: List[str] = []
        for cand in (search_dir / "labels.txt", work_dir / "labels.txt"):
            if cand.is_file():
                labels = _parse_labels_txt(cand)
                if labels:
                    break
        if not labels:
            for cand in (search_dir / "config.json", work_dir / "config.json"):
                if cand.is_file():
                    labels = _parse_labels_from_config_json(cand)
                    if labels:
                        break

        pre_cfg: Dict[str, Any] = {}
        for cand in (
            search_dir / "preprocessor_config.json",
            work_dir / "preprocessor_config.json",
        ):
            if cand.is_file():
                pre_cfg = _parse_preprocessor_config(cand)
                if pre_cfg:
                    break

        in_size = pre_cfg.get("input_size")
        num_classes = None
        if onnx_file is not None:
            o_size, num_classes = _inspect_onnx_shapes(onnx_file)
            if o_size:
                in_size = o_size

        return {
            "suggested_name": default_name.replace("_", " ").replace("-", " ").strip().title()
            or "Custom Classifier",
            "onnx_found": onnx_file is not None,
            "has_safetensors": has_safetensors,
            "labels": labels,
            "num_classes": num_classes or len(labels),
            "input_size": int(in_size or 384),
            "norm_mean": pre_cfg.get("norm_mean", [0.5, 0.5, 0.5]),
            "norm_std": pre_cfg.get("norm_std", [0.5, 0.5, 0.5]),
            # None = the model's config does not say
            "resize_mode": pre_cfg.get("resize_mode"),
            "crop_subject": pre_cfg.get("crop_subject"),
            "min_subject_fraction": pre_cfg.get("min_subject_fraction"),
        }
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def import_custom_model(
    source_path: str | Path,
    *,
    name: str,
    labels_override: Optional[List[str]] = None,
    labels_file: Optional[str | Path] = None,
    input_size: Optional[int] = None,
    norm_mode: str = "auto",
    resize_mode: Optional[str] = None,
    crop_subject: Optional[bool] = None,
    min_subject_fraction: Optional[float] = None,
    confidence_threshold: float = 0.40,
    enabled: bool = True,
    auto_run_on_index: bool = False,
    write_xmp_keywords: bool = False,
) -> CustomModelSpec:
    """Import an .onnx file, folder, or .zip into ~/.rawviewer/custom_models/<id>/.

    Preprocessing arguments left as None come from the model's own config, so
    that photos are prepared the way the model was trained.
    """
    src = Path(source_path)
    if not src.exists():
        raise CustomModelImportError(f"Source path not found: {src}")

    clean_name = (name or "").strip() or src.stem
    base_id = _slugify(clean_name)
    model_id = base_id
    existing_ids = {m.id for m in list_custom_models()}
    n = 2
    while model_id in existing_ids:
        model_id = f"{base_id}-{n}"
        n += 1

    tmp_dir: Optional[Path] = None
    dst_dir = model_dir_for(model_id)
    try:
        if src.is_file() and src.suffix.lower() == ".zip":
            tmp_dir = Path(tempfile.mkdtemp(prefix="rv_model_import_"))
            _safe_extract_zip(src, tmp_dir)
            work_dir = tmp_dir
            onnx_src = _pick_onnx_in_dir(work_dir)
        elif src.is_file() and src.suffix.lower() == ".onnx":
            onnx_src = src
            work_dir = src.parent
        elif src.is_dir():
            work_dir = src
            onnx_src = _pick_onnx_in_dir(work_dir)
        else:
            raise CustomModelImportError(
                "Please select an .onnx file, a model folder, or a .zip archive."
            )

        search_dir = onnx_src.parent if onnx_src is not None else work_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_onnx = dst_dir / (onnx_src.name if onnx_src is not None else "model.onnx")

        if onnx_src is not None:
            shutil.copy2(onnx_src, dst_onnx)
            # Copy external ONNX tensor data file if present (e.g. model.onnx.data)
            ext_data = Path(str(onnx_src) + ".data")
            if ext_data.is_file():
                shutil.copy2(ext_data, Path(str(dst_onnx) + ".data"))
        elif (search_dir / "model.safetensors").is_file():
            if not _try_export_hf_checkpoint_to_onnx(search_dir, dst_onnx):
                raise CustomModelImportError(
                    "This folder contains a PyTorch checkpoint (model.safetensors) without an .onnx file.\n\n"
                    "RAWviewer runs ONNX models directly so the app stays lightweight (no PyTorch bundled). "
                    "Export it once to .onnx (e.g. in SkySpotter run: pixi run python scripts/export_classifier_onnx.py) "
                    "and then import the resulting .onnx file or folder."
                )
        else:
            raise CustomModelImportError("No .onnx model file found.")

        # Resolve labels
        labels: List[str] = []
        if labels_override:
            labels = [str(x).strip() for x in labels_override if str(x).strip()]
        if not labels and labels_file:
            lp = Path(labels_file)
            if lp.is_file():
                labels = (
                    _parse_labels_from_config_json(lp)
                    if lp.suffix.lower() == ".json"
                    else _parse_labels_txt(lp)
                )
        if not labels:
            for cand in (search_dir / "labels.txt", work_dir / "labels.txt"):
                if cand.is_file():
                    labels = _parse_labels_txt(cand)
                    if labels:
                        break
        if not labels:
            for cand in (search_dir / "config.json", work_dir / "config.json"):
                if cand.is_file():
                    labels = _parse_labels_from_config_json(cand)
                    if labels:
                        break

        pre_cfg: Dict[str, Any] = {}
        for cand in (
            search_dir / "preprocessor_config.json",
            work_dir / "preprocessor_config.json",
        ):
            if cand.is_file():
                pre_cfg = _parse_preprocessor_config(cand)
                if pre_cfg:
                    break

        o_size, num_classes = _inspect_onnx_shapes(dst_onnx)
        resolved_size = int(input_size or o_size or pre_cfg.get("input_size") or 384)
        if not labels and num_classes:
            labels = [f"Class {i}" for i in range(num_classes)]
        if not labels:
            raise CustomModelImportError(
                "No labels found. Include a labels.txt or config.json (with id2label), "
                "or specify a labels file in the Add Model dialog."
            )

        if resize_mode is None:
            resize_mode = pre_cfg.get("resize_mode")
        if crop_subject is None:
            crop_subject = pre_cfg.get("crop_subject", True)
        if min_subject_fraction is None:
            min_subject_fraction = pre_cfg.get("min_subject_fraction", 0.0)

        spec = CustomModelSpec(
            id=model_id,
            name=clean_name,
            onnx_file=dst_onnx.name,
            labels=labels,
            input_size=resolved_size,
            norm_mode=norm_mode or "auto",
            norm_mean=pre_cfg.get("norm_mean", [0.5, 0.5, 0.5]),
            norm_std=pre_cfg.get("norm_std", [0.5, 0.5, 0.5]),
            resize_mode=resize_mode or "letterbox",
            crop_subject=bool(crop_subject),
            min_subject_fraction=float(min_subject_fraction),
            confidence_threshold=float(confidence_threshold),
            enabled=bool(enabled),
            auto_run_on_index=bool(auto_run_on_index),
            write_xmp_keywords=bool(write_xmp_keywords),
            created_at=time.time(),
            source_hint=str(src.name),
        )
        save_custom_model_spec(spec)
        return spec
    except Exception:
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)
        raise
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage-1 Subject Crop + Stage-2 ONNX Classifier Runner
# ---------------------------------------------------------------------------

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: Dict[str, Tuple[Any, str, bool]] = {}  # id -> (ort_session, input_name, is_nhwc)


def release_custom_model_sessions(model_id: Optional[str] = None) -> None:
    with _SESSION_LOCK:
        if model_id is None:
            _SESSION_CACHE.clear()
        else:
            _SESSION_CACHE.pop(model_id, None)


def _get_onnx_session(spec: CustomModelSpec):
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(spec.id)
        if cached is not None:
            return cached

    onnx_p = model_onnx_path(spec)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"Custom model ONNX missing: {onnx_p}")

    from ai_runtime import create_session, import_onnxruntime

    ort = import_onnxruntime()
    avail = set(ort.get_available_providers())
    providers: List[str] = []
    for p in ("CoreMLExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"):
        if p in avail:
            providers.append(p)
    if not providers:
        providers = ["CPUExecutionProvider"]

    try:
        sess = create_session(str(onnx_p), providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    in_name = inp.name
    shape = list(inp.shape or [])
    is_nhwc = len(shape) == 4 and shape[3] == 3 and shape[1] != 3

    entry = (sess, in_name, is_nhwc)
    with _SESSION_LOCK:
        _SESSION_CACHE[spec.id] = entry
    return entry


def _subject_alpha(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Foreground matte in [0, 1] at the size of ``rgb``, or None if none was found."""
    hw = rgb.shape[:2]
    # 1. macOS Apple Vision (instant, 0 MB)
    try:
        import apple_vision_masks as avm

        if avm.is_available():
            alpha = avm.segment_subject_vision(rgb, hw)
            if alpha is not None:
                return np.asarray(alpha, dtype=np.float32)
    except Exception:
        logger.warning("[CUSTOM_MODEL] Apple Vision subject crop failed", exc_info=True)

    # 2. BiRefNet ONNX, only if already installed. op_is_ready() is not enough:
    # it is also True for Vision alone, and running the model would download it.
    try:
        import raw_ai_masks as ram

        if ram.ai_masks_enabled() and os.path.exists(ram.model_path("subject")):
            alpha = ram.segment_subject(rgb.astype(np.float32) / 255.0, hw, edge_snap=False)
            if alpha is not None:
                return np.asarray(alpha, dtype=np.float32)
    except Exception:
        logger.warning("[CUSTOM_MODEL] BiRefNet subject crop failed", exc_info=True)
    return None


def _extract_subject_crop(
    im: Image.Image,
    file_path: Optional[str] = None,
    *,
    min_subject_fraction: float = 0.0,
) -> Optional[Image.Image]:
    """SkySpotter-style subject isolation + AF focus-point blob crop (0-rembg).

    Uses Apple Vision on macOS (~25ms, 0 MB) or BiRefNet ONNX when available.
    Falls back cleanly to the full image if no foreground is isolated. Returns
    None when the subject is smaller than ``min_subject_fraction`` allows.
    """
    try:
        import cv2
    except Exception:
        return im

    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return im

    alpha = _subject_alpha(rgb)
    if alpha is None or alpha.shape[:2] != (h, w):
        return im

    binary = (alpha > 0.20).astype(np.uint8)
    num_labels, labels_map, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return im

    # Optional AF focus-point bias (matches SkySpotter's focused_blob selection)
    focus_xy: Optional[Tuple[float, float]] = None
    if file_path:
        try:
            from exif_subject_area import extract_subject_area

            sa = extract_subject_area(file_path)
            if sa is not None and getattr(sa, "cx", None) is not None:
                focus_xy = (float(sa.cx) * w, float(sa.cy) * h)
        except Exception:
            focus_xy = None

    chosen = -1
    if focus_xy is not None:
        fx, fy = focus_xy
        for cid in range(1, num_labels):
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            if x0 <= fx <= x0 + cw and y0 <= fy <= y0 + ch:
                chosen = cid
                break
    if chosen < 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        chosen = int(np.argmax(areas)) + 1

    x0 = int(stats[chosen, cv2.CC_STAT_LEFT])
    y0 = int(stats[chosen, cv2.CC_STAT_TOP])
    cw = int(stats[chosen, cv2.CC_STAT_WIDTH])
    ch = int(stats[chosen, cv2.CC_STAT_HEIGHT])

    if min_subject_fraction > 0:
        # The model asked for no label rather than a guess from the background.
        if max(cw, ch) < 24 or (
            cw < min_subject_fraction * w and ch < min_subject_fraction * h
        ):
            return None
    # Ignore tiny noise crops (< 2% area or < 24 px)
    elif cw < 24 or ch < 24 or (cw * ch) < 0.02 * (w * h):
        return im

    crop_rgb = rgb[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
    crop_mask = (
        np.where(labels_map[y0 : y0 + ch, x0 : x0 + cw] == chosen, alpha[y0 : y0 + ch, x0 : x0 + cw], 0.0)
    )[..., None]
    # Composite onto clean white background (matches SkySpotter training preprocessing)
    comp = np.clip(crop_rgb * crop_mask + 255.0 * (1.0 - crop_mask), 0, 255).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB")


def _preprocess_image(im: Image.Image, spec: CustomModelSpec, *, is_nhwc: bool) -> np.ndarray:
    target = int(spec.input_size or 384)
    rgb_im = im.convert("RGB")
    w, h = rgb_im.size
    rmode = (spec.resize_mode or "letterbox").strip().lower()

    if rmode == "resize":
        canvas = rgb_im.resize((target, target), Image.Resampling.BILINEAR)
    elif rmode == "center_crop":
        scale = target / max(1, min(w, h))
        nw, nh = max(target, int(round(w * scale))), max(target, int(round(h * scale)))
        resized = rgb_im.resize((nw, nh), Image.Resampling.BILINEAR)
        left = (nw - target) // 2
        top = (nh - target) // 2
        canvas = resized.crop((left, top, left + target, top + target))
    else:
        # Letterbox
        scale = target / float(max(1, max(w, h)))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = rgb_im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (target, target), (0, 0, 0))
        canvas.paste(resized, ((target - nw) // 2, (target - nh) // 2))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    mean, std = spec.effective_norm()
    arr[..., 0] = (arr[..., 0] - mean[0]) / std[0]
    arr[..., 1] = (arr[..., 1] - mean[1]) / std[1]
    arr[..., 2] = (arr[..., 2] - mean[2]) / std[2]

    if is_nhwc:
        return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[np.newaxis, ...], dtype=np.float32)


def classify_pil_image(
    im: Image.Image,
    spec: CustomModelSpec,
    *,
    file_path: Optional[str] = None,
) -> Tuple[str, float]:
    """Run a custom classifier on a PIL image and return (label, confidence).

    Returns ("", conf) when confidence is below ``spec.confidence_threshold``
    or the top class is in ``SKIP_LABELS``.
    """
    if im is None:
        return "", 0.0
    work: Optional[Image.Image] = im
    if spec.crop_subject:
        work = _extract_subject_crop(
            im, file_path=file_path, min_subject_fraction=spec.min_subject_fraction
        )
        if work is None:
            return "", 0.0
    sess, in_name, is_nhwc = _get_onnx_session(spec)
    tensor = _preprocess_image(work, spec, is_nhwc=is_nhwc)
    raw_out = sess.run(None, {in_name: tensor})[0]
    logits = np.asarray(raw_out, dtype=np.float32).reshape(-1)
    if logits.size == 0:
        return "", 0.0
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    probs = exps / max(1e-12, float(np.sum(exps)))
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = spec.labels[idx] if idx < len(spec.labels) else f"Class {idx}"
    if conf < float(spec.confidence_threshold) or label.strip().lower() in SKIP_LABELS:
        return "", conf
    return label.strip(), conf


def classify_file_path(file_path: str, spec: CustomModelSpec) -> Tuple[str, float]:
    """Load an image/RAW thumbnail via RAWviewer's fast loader and classify it."""
    im: Optional[Image.Image] = None
    try:
        from semantic_search import _load_index_source_image

        im = _load_index_source_image(file_path, max_size=max(512, int(spec.input_size) * 2))
    except Exception:
        im = None
    if im is None:
        try:
            with Image.open(file_path) as opened:
                im = opened.convert("RGB")
        except Exception:
            return "", 0.0
    return classify_pil_image(im, spec, file_path=file_path)


# ---------------------------------------------------------------------------
# Auto-Sort into Subfolders (Magic Wand) — with XMP sidecar preservation
# ---------------------------------------------------------------------------


_WINDOWS_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

# Photo formats that can share a stem with a RAW in the same folder (the
# RAW+JPEG pairs the gallery groups). Sidecars are handled separately.
_PAIR_RASTER_EXTENSIONS = frozenset(
    {"jpg", "jpeg", "jpe", "heic", "heif", "hif", "png", "tif", "tiff", "avif", "webp", "jxl"}
)


def sanitize_folder_label(label: str) -> str:
    """Make a macOS/Windows-safe subfolder name from a predicted label."""
    name = (label or "").strip()
    if not name:
        return ""
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")
    name = "".join(ch if ord(ch) >= 32 else "_" for ch in name)
    name = name.strip(" .")
    if len(name) > 120:
        name = name[:120].rstrip(" .")
    if name.split(".")[0].lower() in _WINDOWS_RESERVED_NAMES:
        name = name + "_"
    return name


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    n = 1
    while True:
        alt = dest_dir / f"{stem}_{n}{suffix}"
        if not alt.exists():
            return alt
        n += 1


def _companion_sidecars(src_file: Path) -> List[Path]:
    """Find sidecar files (.xmp, .ARW.xmp, .dop, .thm) traveling with a photo."""
    found: List[Path] = []
    seen_ids: set = set()
    try:
        st = src_file.stat()
        seen_ids.add((st.st_dev, st.st_ino))
    except OSError:
        pass
    for cand in (
        src_file.with_suffix(".xmp"),
        src_file.with_suffix(".XMP"),
        Path(str(src_file) + ".xmp"),
        Path(str(src_file) + ".XMP"),
        Path(str(src_file) + ".dop"),
        src_file.with_suffix(".thm"),
        src_file.with_suffix(".THM"),
    ):
        # Identity, not spelling: on a case-insensitive volume (APFS, NTFS)
        # IMG.xmp and IMG.XMP are one file and must be moved once.
        try:
            st = cand.stat()
        except OSError:
            continue
        ident = (st.st_dev, st.st_ino)
        if ident in seen_ids or not cand.is_file():
            continue
        seen_ids.add(ident)
        found.append(cand)
    return found


def _is_raw_path(path: Path) -> bool:
    try:
        from raw_file_extensions import RAW_FILE_EXTENSIONS

        return path.suffix.lower().lstrip(".") in RAW_FILE_EXTENSIONS
    except Exception:
        return False


def _is_pair_photo(path: Path) -> bool:
    ext = path.suffix.lower().lstrip(".")
    return _is_raw_path(path) or ext in _PAIR_RASTER_EXTENSIONS


def _inside(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except (OSError, ValueError):
        return False


def _pick_group_label(labels: List[Tuple[Path, str]]) -> str:
    """One label for a RAW+JPEG group: the RAW's if it has one, else the majority."""
    for path, lbl in labels:
        if _is_raw_path(path):
            return lbl
    counts: Dict[str, int] = {}
    for _p, lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    best = max(counts.values())
    return sorted(lbl for lbl, c in counts.items() if c == best)[0]


def _plan_sort_groups(
    base_folder: str | Path,
    labels_by_path: Dict[str, str],
) -> List[Tuple[List[Path], Path, str]]:
    """Group photos that must travel together and pick each group's folder.

    A group is every photo in one directory sharing a stem (IMG_1.CR3 +
    IMG_1.JPG), including a pair member the model never labelled, so a pair is
    never split across label folders and a shared stem XMP stays with both.
    Paths outside ``base_folder`` are ignored.
    """
    root = Path(base_folder)
    by_key: Dict[Tuple[str, str], List[Tuple[Path, str]]] = {}
    for fp_str, raw_label in (labels_by_path or {}).items():
        clean = sanitize_folder_label(raw_label)
        if not clean or clean.lower() in SKIP_LABELS:
            continue
        src = Path(fp_str)
        if not src.is_file() or not _inside(root, src):
            continue
        key = (os.path.normcase(str(src.parent)), src.stem.lower())
        by_key.setdefault(key, []).append((src, clean))

    dir_listing: Dict[str, List[Path]] = {}
    groups: List[Tuple[List[Path], Path, str]] = []
    for (_parent_key, stem_l), labelled in sorted(by_key.items()):
        parent = labelled[0][0].parent
        pkey = str(parent)
        if pkey not in dir_listing:
            try:
                dir_listing[pkey] = [Path(e.path) for e in os.scandir(parent) if e.is_file()]
            except OSError:
                dir_listing[pkey] = []
        members = {p for p, _l in labelled}
        for sib in dir_listing[pkey]:
            if sib.stem.lower() == stem_l and _is_pair_photo(sib):
                members.add(sib)
        label = _pick_group_label(labelled)
        dst_dir = root / label
        try:
            if parent.resolve() == dst_dir.resolve():
                continue  # already sorted
        except OSError:
            pass
        groups.append((sorted(members), dst_dir, label))
    return groups


def plan_auto_sort_by_labels(
    base_folder: str | Path,
    labels_by_path: Dict[str, str],
) -> Tuple[List[Tuple[Path, Path, str]], Dict[str, int]]:
    """Compute (src_path, dest_dir, clean_label) moves without touching disk.

    RAW+JPEG pairs share one destination (see _plan_sort_groups).
    """
    moves: List[Tuple[Path, Path, str]] = []
    counts: Dict[str, int] = {}
    for members, dst_dir, label in _plan_sort_groups(base_folder, labels_by_path):
        for src in members:
            moves.append((src, dst_dir, label))
            counts[label] = counts.get(label, 0) + 1
    return moves, counts


def _sidecar_dest_name(sidecar: Path, member_names: Dict[str, str], old_stem: str, new_stem: str) -> str:
    """Destination file name for a sidecar when its group's stem becomes ``new_stem``."""
    low = sidecar.name.lower()
    for old_name, new_name in member_names.items():
        if low.startswith(old_name.lower() + "."):
            return new_name + sidecar.name[len(old_name):]  # IMG_1.CR3.xmp style
    return new_stem + sidecar.name[len(old_stem):]  # IMG_1.xmp style


def execute_auto_sort_by_labels(
    base_folder: str | Path,
    labels_by_path: Dict[str, str],
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Move labeled photos (and their sidecars) into `<base_folder>/<Label>/`.

    Each RAW+JPEG group moves as a unit under one stem: if any member or
    sidecar name is taken in the destination, the whole group gets the same
    ``_N`` suffix, so the pair and its edits stay matched. A sidecar that still
    cannot move is reported in ``sidecars_left`` rather than dropped silently.
    """
    groups = _plan_sort_groups(base_folder, labels_by_path)
    total = sum(len(m) for m, _d, _l in groups)
    planned_counts: Dict[str, int] = {}
    for members, _d, label in groups:
        planned_counts[label] = planned_counts.get(label, 0) + len(members)
    moved_map: Dict[str, str] = {}
    failed: List[str] = []
    sidecars_left: List[str] = []
    done = 0
    cancelled = False

    for members, dst_dir, _label in groups:
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        old_stem = members[0].stem
        sidecars: List[Path] = []
        sidecar_ids: set = set()
        for m in members:
            try:
                mst = m.stat()
                sidecar_ids.add((mst.st_dev, mst.st_ino))
            except OSError:
                pass
        for m in members:
            for sc in _companion_sidecars(m):
                try:
                    sst = sc.stat()
                except OSError:
                    continue
                if (sst.st_dev, sst.st_ino) not in sidecar_ids:
                    sidecar_ids.add((sst.st_dev, sst.st_ino))
                    sidecars.append(sc)
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Auto-sort cannot create %s: %s", dst_dir, exc)
            failed.extend(str(m) for m in members)
            done += len(members)
            if progress_callback is not None:
                progress_callback(done, total)
            continue

        n = 0
        while True:
            new_stem = old_stem if n == 0 else f"{old_stem}_{n}"
            names = {m.name: new_stem + m.name[len(old_stem):] for m in members}
            targets = list(names.values()) + [
                _sidecar_dest_name(sc, names, old_stem, new_stem) for sc in sidecars
            ]
            if not any((dst_dir / t).exists() for t in targets):
                break
            n += 1

        for m in members:
            dst_file = dst_dir / names[m.name]
            try:
                shutil.move(str(m), str(dst_file))
                moved_map[str(m)] = str(dst_file)
            except Exception as exc:
                logger.warning("Auto-sort failed moving %s: %s", m, exc)
                failed.append(str(m))
            done += 1
            if progress_callback is not None:
                progress_callback(done, total)
        if not any(str(m) in moved_map for m in members):
            continue  # nothing moved: the sidecars stay with their photos
        for sc in sidecars:
            sc_dst = dst_dir / _sidecar_dest_name(sc, names, old_stem, new_stem)
            try:
                if sc_dst.exists():
                    raise FileExistsError(str(sc_dst))
                shutil.move(str(sc), str(sc_dst))
            except Exception as exc:
                logger.warning("Auto-sort left sidecar %s behind: %s", sc, exc)
                sidecars_left.append(str(sc))

    return {
        "moved": len(moved_map),
        "failed": len(failed),
        "total": total,
        "label_counts": planned_counts,
        "moved_map": moved_map,
        "sidecars_left": sidecars_left,
        "cancelled": cancelled,
    }
