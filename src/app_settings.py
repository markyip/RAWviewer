"""Application-wide non-editing settings, runtime application, and cache/memory management.

Centralizes persistent preferences (QSettings), high-level memory mode presets
(Automatic / Conservative / Performance), live RAM/disk telemetry, one-click
cache & RAM cleanup helpers, and AI model storage inspection.

Per-photo editing settings (sliders, masks, LUTs, export watermarks) stay in
the Adjust panel and Export Options — never here.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# How the Adjust panel is laid out (rawviewer_ui.adjust_rail). The key sits next
# to "adjust/dock", the side of the photo, which every layout shares.
ADJUST_LAYOUT_SETTINGS_KEY = "adjust/layout"
ADJUST_LAYOUT_CLASSIC = "classic"
ADJUST_LAYOUT_RAIL = "rail"
ADJUST_LAYOUT_FLOATING = "floating"
ADJUST_LAYOUT_DEFAULT = ADJUST_LAYOUT_FLOATING
ADJUST_LAYOUTS = (
    (ADJUST_LAYOUT_FLOATING, "Icons, floating over the photo"),
    (ADJUST_LAYOUT_RAIL, "Icons, beside the photo"),
    (ADJUST_LAYOUT_CLASSIC, "Classic list"),
)


def normalize_adjust_layout(value: Any) -> str:
    mode = str(value or "").strip().lower()
    return mode if mode in {k for k, _ in ADJUST_LAYOUTS} else ADJUST_LAYOUT_DEFAULT


# The order of the icons in the Adjust panel, saved as one comma-separated text.
ADJUST_TOOL_ORDER_SETTINGS_KEY = "adjust/tool_order"
ADJUST_TOOL_ORDER = (
    "light", "color", "curve", "mixer", "grade", "detail", "effects", "crop",
    "local", "masks", "looks", "favorites",
)


def normalize_adjust_tool_order(value: Any) -> tuple:
    """Every tool exactly once; one the saved order does not know follows its usual neighbour."""
    keys = value.split(",") if isinstance(value, str) else (value or ())
    order = []
    for key in keys:
        key = str(key).strip()
        if key in ADJUST_TOOL_ORDER and key not in order:
            order.append(key)
    if not order:
        return ADJUST_TOOL_ORDER
    for i, key in enumerate(ADJUST_TOOL_ORDER):
        if key not in order:
            order.insert(order.index(ADJUST_TOOL_ORDER[i - 1]) + 1 if i else 0, key)
    return tuple(order)


# Default preference values (single source of truth).
DEFAULT_APP_SETTINGS: Dict[str, Any] = {
    # General
    "ui_language": "auto",
    "restore_session": True,
    "use_embedded_jpeg_workflow": True,
    "adjust_maximize_brightness": True,
    "adjust_layout": ADJUST_LAYOUT_DEFAULT,
    "adjust_tool_order": ADJUST_TOOL_ORDER,
    "composition_grid_mode": "off",
    "auto_check_updates": True,
    # Gallery & Workflow
    "burst_gap_seconds": 1.0,
    "slideshow_interval_sec": 5.0,
    "cold_edited_tiles": True,
    "mcp_live_reload": True,
    # Down in single view moves the photo to Discard; off, it takes a star away.
    "down_key_discards": True,
    "default_map_style": "osm",
    # Memory & Storage
    "memory_mode": "auto",  # "auto" | "conservative" | "performance"
    "disk_cache_max_mb": 2048,
    "use_rust_core": True,
    "gpu_decode_mode": "auto",  # "auto" | "cpu"
    # AI & Models (unified edition — every AI capability can be toggled off)
    "ai_semantic_search_enabled": True,
    "ai_face_scan_enabled": True,
    "ai_masks_enabled": True,
    "ai_export_enabled": True,
    "ai_mask_edge_snap": True,
    "prefer_apple_vision": True,
    # Smart Search embedding model: "mobileclip" (built in, English) or
    # "siglip2" (multilingual, ~470 MB download; switching re-indexes).
    "search_model": "mobileclip",
}

SEARCH_MODELS = (
    ("mobileclip", "MobileCLIP 2 — English (built in)"),
    ("siglip2", "SigLIP 2 — multilingual (≈470 MB download)"),
)

MEMORY_MODES = (
    ("auto", "Automatic (Recommended)"),
    ("conservative", "Conservative (Low RAM)"),
    ("performance", "Performance (More Cache & Preload)"),
)

# Single source of truth for composition grid modes: the overlay
# (rawviewer_ui.composition_grid.GRID_MODES / grid_mode_label) derives from
# this, so Settings can only offer modes the overlay actually draws. Kept
# Qt-free here so settings load without importing the UI. (The old list
# offered a "center" crosshair that nothing drew, and was missing
# thirds_diagonal and fine.)
COMPOSITION_GRIDS = (
    ("off", "Off"),
    ("thirds", "3×3 grid"),
    ("diagonal", "Diagonal"),
    ("thirds_diagonal", "3×3 + diagonal"),
    ("golden", "Phi grid (golden ratio)"),
    ("golden_spiral", "Golden spiral (Shift+G turns it)"),
    ("fine", "Fine alignment grid"),
)

MAP_STYLES = (
    ("osm", "Standard (OpenStreetMap)"),
    ("topo", "Topographic (OpenTopoMap)"),
    ("satellite", "Satellite Imagery"),
)

GPU_DECODE_MODES = (
    ("auto", "Automatic (GPU when available)"),
    ("cpu", "CPU Only"),
)


def _to_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _to_float(val: Any, default: float, *, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int, *, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return default


def load_app_settings(settings) -> Dict[str, Any]:
    """Read all non-editing app preferences from QSettings with safe defaults."""
    out = dict(DEFAULT_APP_SETTINGS)
    if settings is None:
        return out

    def _get(key: str, default: Any = None) -> Any:
        try:
            return settings.value(key, default)
        except Exception:
            return default

    # Language (shared with i18n.py)
    try:
        from i18n import load_language_pref

        out["ui_language"] = load_language_pref(settings)
    except Exception:
        out["ui_language"] = str(_get("ui_language", "auto") or "auto")

    # General (reuse existing legacy QSettings keys where they already exist)
    out["restore_session"] = _to_bool(_get("prefs/restore_session", True), True)
    out["use_embedded_jpeg_workflow"] = _to_bool(
        _get("use_embedded_jpeg_workflow", True), True
    )
    out["adjust_maximize_brightness"] = _to_bool(
        _get("adjust_maximize_brightness", True), True
    )
    out["adjust_layout"] = normalize_adjust_layout(_get(ADJUST_LAYOUT_SETTINGS_KEY, ""))
    out["adjust_tool_order"] = normalize_adjust_tool_order(_get(ADJUST_TOOL_ORDER_SETTINGS_KEY, ""))
    grid = str(_get("composition_grid_mode", "off") or "off").strip().lower()
    if grid == "golden_spiral":
        grid = "golden"
    valid_grids = {k for k, _ in COMPOSITION_GRIDS}
    out["composition_grid_mode"] = grid if grid in valid_grids else "off"
    out["auto_check_updates"] = _to_bool(_get("prefs/auto_check_updates", True), True)

    # Gallery & Workflow
    out["burst_gap_seconds"] = _to_float(
        _get("gallery/burst_gap_seconds", 1.0), 1.0, lo=0.1, hi=15.0
    )
    out["slideshow_interval_sec"] = _to_float(
        _get("prefs/slideshow_interval_sec", 5.0), 5.0, lo=0.5, hi=30.0
    )
    out["cold_edited_tiles"] = _to_bool(_get("prefs/cold_edited_tiles", True), True)
    out["mcp_live_reload"] = _to_bool(_get("prefs/mcp_live_reload", True), True)
    out["down_key_discards"] = _to_bool(_get("prefs/down_key_discards", True), True)
    mstyle = str(_get("prefs/default_map_style", "osm") or "osm").strip().lower()
    valid_maps = {k for k, _ in MAP_STYLES}
    out["default_map_style"] = mstyle if mstyle in valid_maps else "osm"

    # Memory & Storage
    mmode = str(_get("prefs/memory_mode", "auto") or "auto").strip().lower()
    valid_mem = {k for k, _ in MEMORY_MODES}
    out["memory_mode"] = mmode if mmode in valid_mem else "auto"
    out["disk_cache_max_mb"] = _to_int(
        _get("prefs/disk_cache_max_mb", 2048), 2048, lo=500, hi=10240
    )
    out["use_rust_core"] = _to_bool(_get("prefs/use_rust_core", True), True)
    gmode = str(_get("prefs/gpu_decode_mode", "auto") or "auto").strip().lower()
    out["gpu_decode_mode"] = gmode if gmode in ("auto", "cpu") else "auto"

    # AI & Models
    out["ai_semantic_search_enabled"] = _to_bool(
        _get("prefs/ai_semantic_search_enabled", True), True
    )
    out["ai_face_scan_enabled"] = _to_bool(
        _get("prefs/ai_face_scan_enabled", True), True
    )
    out["ai_masks_enabled"] = _to_bool(_get("prefs/ai_masks_enabled", True), True)
    out["ai_export_enabled"] = _to_bool(_get("prefs/ai_export_enabled", True), True)
    out["ai_mask_edge_snap"] = _to_bool(_get("prefs/ai_mask_edge_snap", True), True)
    out["prefer_apple_vision"] = _to_bool(_get("prefs/prefer_apple_vision", True), True)
    sm = str(_get("prefs/search_model", "mobileclip") or "mobileclip").strip().lower()
    out["search_model"] = sm if sm in {k for k, _ in SEARCH_MODELS} else "mobileclip"

    return out


def save_app_settings(settings, prefs: Dict[str, Any]) -> Dict[str, Any]:
    """Persist normalized preferences to QSettings and return the saved dict."""
    merged = dict(DEFAULT_APP_SETTINGS)
    merged.update(prefs or {})

    # Normalize
    merged["restore_session"] = _to_bool(merged["restore_session"], True)
    merged["use_embedded_jpeg_workflow"] = _to_bool(
        merged["use_embedded_jpeg_workflow"], True
    )
    merged["adjust_maximize_brightness"] = _to_bool(
        merged["adjust_maximize_brightness"], True
    )
    merged["adjust_layout"] = normalize_adjust_layout(merged["adjust_layout"])
    merged["adjust_tool_order"] = normalize_adjust_tool_order(merged["adjust_tool_order"])
    merged["auto_check_updates"] = _to_bool(merged["auto_check_updates"], True)
    merged["burst_gap_seconds"] = _to_float(
        merged["burst_gap_seconds"], 1.0, lo=0.1, hi=15.0
    )
    merged["slideshow_interval_sec"] = _to_float(
        merged["slideshow_interval_sec"], 5.0, lo=0.5, hi=30.0
    )
    merged["cold_edited_tiles"] = _to_bool(merged["cold_edited_tiles"], True)
    merged["mcp_live_reload"] = _to_bool(merged["mcp_live_reload"], True)
    merged["down_key_discards"] = _to_bool(merged["down_key_discards"], True)
    merged["disk_cache_max_mb"] = _to_int(
        merged["disk_cache_max_mb"], 2048, lo=500, hi=10240
    )
    merged["use_rust_core"] = _to_bool(merged["use_rust_core"], True)
    merged["ai_semantic_search_enabled"] = _to_bool(
        merged["ai_semantic_search_enabled"], True
    )
    merged["ai_face_scan_enabled"] = _to_bool(merged["ai_face_scan_enabled"], True)
    merged["ai_masks_enabled"] = _to_bool(merged["ai_masks_enabled"], True)
    merged["ai_export_enabled"] = _to_bool(merged["ai_export_enabled"], True)
    merged["ai_mask_edge_snap"] = _to_bool(merged["ai_mask_edge_snap"], True)
    merged["prefer_apple_vision"] = _to_bool(merged["prefer_apple_vision"], True)
    if str(merged.get("search_model") or "") not in {k for k, _ in SEARCH_MODELS}:
        merged["search_model"] = "mobileclip"
    if merged["memory_mode"] not in {k for k, _ in MEMORY_MODES}:
        merged["memory_mode"] = "auto"
    if merged["composition_grid_mode"] not in {k for k, _ in COMPOSITION_GRIDS}:
        merged["composition_grid_mode"] = "off"
    if merged["default_map_style"] not in {k for k, _ in MAP_STYLES}:
        merged["default_map_style"] = "osm"
    if merged["gpu_decode_mode"] not in ("auto", "cpu"):
        merged["gpu_decode_mode"] = "auto"

    if settings is not None:
        try:
            from i18n import save_language_pref

            save_language_pref(settings, str(merged["ui_language"]))
        except Exception:
            settings.setValue("ui_language", str(merged["ui_language"]))

        settings.setValue("prefs/restore_session", merged["restore_session"])
        settings.setValue(
            "use_embedded_jpeg_workflow", merged["use_embedded_jpeg_workflow"]
        )
        settings.setValue(
            "adjust_maximize_brightness", merged["adjust_maximize_brightness"]
        )
        settings.setValue(ADJUST_LAYOUT_SETTINGS_KEY, merged["adjust_layout"])
        settings.setValue(ADJUST_TOOL_ORDER_SETTINGS_KEY, ",".join(merged["adjust_tool_order"]))
        settings.setValue("composition_grid_mode", merged["composition_grid_mode"])
        settings.setValue("prefs/auto_check_updates", merged["auto_check_updates"])
        if merged["auto_check_updates"]:
            settings.remove("update_check/snooze_until_epoch")

        settings.setValue("gallery/burst_gap_seconds", merged["burst_gap_seconds"])
        settings.setValue("prefs/slideshow_interval_sec", merged["slideshow_interval_sec"])
        settings.setValue("prefs/cold_edited_tiles", merged["cold_edited_tiles"])
        settings.setValue("prefs/mcp_live_reload", merged["mcp_live_reload"])
        settings.setValue("prefs/down_key_discards", merged["down_key_discards"])
        settings.setValue("prefs/default_map_style", merged["default_map_style"])

        settings.setValue("prefs/memory_mode", merged["memory_mode"])
        settings.setValue("prefs/disk_cache_max_mb", merged["disk_cache_max_mb"])
        settings.setValue("prefs/use_rust_core", merged["use_rust_core"])
        settings.setValue("prefs/gpu_decode_mode", merged["gpu_decode_mode"])

        settings.setValue(
            "prefs/ai_semantic_search_enabled", merged["ai_semantic_search_enabled"]
        )
        settings.setValue("prefs/ai_face_scan_enabled", merged["ai_face_scan_enabled"])
        settings.setValue("prefs/ai_masks_enabled", merged["ai_masks_enabled"])
        settings.setValue("prefs/ai_export_enabled", merged["ai_export_enabled"])
        settings.setValue("prefs/ai_mask_edge_snap", merged["ai_mask_edge_snap"])
        settings.setValue("prefs/prefer_apple_vision", merged["prefer_apple_vision"])
        settings.setValue("prefs/search_model", merged["search_model"])
        try:
            settings.sync()
        except Exception:
            pass

    return merged


def apply_app_settings_to_runtime(
    prefs: Dict[str, Any], *, respect_user_env: bool = False
) -> None:
    """Apply saved preferences to live runtime environment variables and caches.

    When ``respect_user_env=True`` (startup), explicitly exported ``RAWVIEWER_*``
    variables keep precedence. When ``respect_user_env=False`` (user clicked
    Apply / OK in Settings), the user's explicit UI choice takes effect immediately.
    """
    user_env: frozenset[str] = frozenset()
    if respect_user_env:
        try:
            from rawviewer_profile import snapshot_user_rawviewer_env

            user_env = snapshot_user_rawviewer_env()
        except Exception:
            user_env = frozenset()

    def _set_env(key: str, value: str) -> None:
        if respect_user_env and key in user_env:
            return
        os.environ[key] = value

    def _unset_env(key: str) -> None:
        if respect_user_env and key in user_env:
            return
        os.environ.pop(key, None)

    _set_env("RAWVIEWER_DISABLE_SESSION_RESTORE", "0" if prefs.get("restore_session", True) else "1")
    _set_env("RAWVIEWER_SKIP_UPDATE_CHECK", "0" if prefs.get("auto_check_updates", True) else "1")
    _set_env(
        "RAWVIEWER_SLIDESHOW_INTERVAL_MS",
        str(int(round(float(prefs.get("slideshow_interval_sec", 5.0)) * 1000.0))),
    )
    _set_env("RAWVIEWER_COLD_EDITED_TILES", "1" if prefs.get("cold_edited_tiles", True) else "0")
    _set_env("RAWVIEWER_DISK_CACHE_MAX_MB", str(int(prefs.get("disk_cache_max_mb", 2048))))
    _set_env("RAWVIEWER_RUST_CORE", "1" if prefs.get("use_rust_core", True) else "0")
    if prefs.get("gpu_decode_mode", "auto") == "cpu":
        _set_env("RAWVIEWER_PREFER_GPU_DECODE", "0")
    else:
        _unset_env("RAWVIEWER_PREFER_GPU_DECODE")
    _set_env(
        "RAWVIEWER_ENABLE_SEMANTIC_SEARCH",
        "1" if prefs.get("ai_semantic_search_enabled", True) else "0",
    )
    _set_env(
        "RAWVIEWER_ENABLE_FACE_SCAN",
        "1" if prefs.get("ai_face_scan_enabled", True) else "0",
    )
    _set_env(
        "RAWVIEWER_ENABLE_AI_MASKS",
        "1" if prefs.get("ai_masks_enabled", True) else "0",
    )
    _set_env(
        "RAWVIEWER_ENABLE_AI_EXPORT",
        "1" if prefs.get("ai_export_enabled", True) else "0",
    )
    _set_env("RAWVIEWER_AI_MASK_EDGE_SNAP", "1" if prefs.get("ai_mask_edge_snap", True) else "0")
    _set_env(
        "RAWVIEWER_DISABLE_APPLE_VISION",
        "0" if prefs.get("prefer_apple_vision", True) else "1",
    )
    _set_env("RAWVIEWER_SEARCH_MODEL", str(prefs.get("search_model", "mobileclip") or "mobileclip"))

    # Apply Memory Mode preset onto existing RAM-tier defaults (safe curated caps).
    mmode = str(prefs.get("memory_mode", "auto") or "auto")
    try:
        from rawviewer_profile import (
            classify_memory_tier,
            memory_tier_defaults,
            system_total_ram_gb,
        )

        if mmode == "conservative":
            target_tier = "low"
        elif mmode == "performance":
            target_tier = "high"
        else:
            target_tier = classify_memory_tier(system_total_ram_gb())
        for k, v in memory_tier_defaults(target_tier).items():
            _set_env(k, v)
    except Exception:
        pass

    # Live cache trim if switching into conservative mode or lowering disk budget.
    if not respect_user_env:
        try:
            from image_cache import get_image_cache

            cache = get_image_cache()
            if cache is not None:
                if mmode == "conservative":
                    cache.clear_heavy_memory_tiers()
                cache.enforce_disk_cache_budget(int(prefs.get("disk_cache_max_mb", 2048)))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Live Telemetry, Cache Cleanup & AI Model Inspection
# ---------------------------------------------------------------------------


def _dir_size_bytes(path: Optional[str | Path]) -> int:
    if not path:
        return 0
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        try:
            return int(p.stat().st_size)
        except OSError:
            return 0
    total = 0
    try:
        for root, _dirs, files in os.walk(p):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    except OSError:
        pass
    return total


def format_bytes(num_bytes: int) -> str:
    n = max(0, int(num_bytes))
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _thumb_cache_dir() -> Optional[str]:
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        if cache is not None:
            for attr in ("cache_dir", "_cache_dir"):
                d = getattr(cache, attr, None)
                if d:
                    return str(d)
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), ".rawviewer_cache")


def collect_memory_and_storage_stats() -> Dict[str, Any]:
    """Collect live RAM tier, OS pressure, cache footprint, and disk usage."""
    total_gb: Optional[float] = None
    avail_gb: Optional[float] = None
    tier = "unknown"
    pressure = "normal"

    try:
        from rawviewer_profile import classify_memory_tier, system_total_ram_gb

        total_gb = system_total_ram_gb()
        tier = classify_memory_tier(total_gb)
    except Exception:
        pass

    try:
        import memory_pressure

        sample = memory_pressure.sample_memory()
        if sample is not None:
            if sample.total_bytes > 0:
                total_gb = sample.total_bytes / (1024.0**3)
            if sample.available_bytes > 0:
                avail_gb = sample.available_bytes / (1024.0**3)
        pressure = str(memory_pressure.pressure_level() or "normal")
    except Exception:
        pass

    rust_active = False
    try:
        from rawviewer_core_bridge import rust_core_available

        rust_active = bool(rust_core_available())
    except Exception:
        rust_active = False

    cache_stats: Dict[str, Any] = {}
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        if cache is not None and hasattr(cache, "get_cache_stats"):
            cache_stats = dict(cache.get_cache_stats() or {})
    except Exception:
        pass

    thumb_dir = _thumb_cache_dir()
    map_dir = None
    try:
        from location_map_engine import default_map_cache_dir

        map_dir = str(default_map_cache_dir())
    except Exception:
        pass

    people_db = None
    try:
        from people_clustering import default_people_db_path

        people_db = default_people_db_path()
    except Exception:
        pass

    models_dir = None
    try:
        from raw_ai_masks import _models_dir

        models_dir = _models_dir()
    except Exception:
        pass

    return {
        "total_ram_gb": total_gb,
        "available_ram_gb": avail_gb,
        "memory_tier": tier,
        "pressure_level": pressure,
        "rust_core_active": rust_active,
        "cache_stats": cache_stats,
        "thumb_cache_dir": thumb_dir,
        "thumb_cache_bytes": _dir_size_bytes(thumb_dir),
        "map_cache_dir": map_dir,
        "map_cache_bytes": _dir_size_bytes(map_dir),
        "people_db_path": people_db,
        "people_db_bytes": _dir_size_bytes(people_db),
        "models_dir": models_dir,
        "models_total_bytes": _dir_size_bytes(models_dir),
    }


def free_ram_now(viewer: Any = None) -> str:
    """Release heavy decoded image tiers, AI ONNX sessions, and run GC."""
    keep_path = getattr(viewer, "current_file_path", None) if viewer is not None else None
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        if cache is not None:
            cache.clear_heavy_memory_tiers(keep_path=keep_path)
    except Exception:
        pass
    try:
        from raw_ai_masks import release_bokeh_sam_predictor, release_sessions

        release_bokeh_sam_predictor()
        release_sessions()
    except Exception:
        pass
    try:
        from onnx_scunet import release_scunet_sessions

        release_scunet_sessions()
    except Exception:
        pass
    try:
        from onnx_realesrgan import release_realesrgan_sessions

        release_realesrgan_sessions()
    except Exception:
        pass
    try:
        from custom_models import release_custom_model_sessions

        release_custom_model_sessions()
    except Exception:
        pass
    gc.collect()
    return "Released decoded RAM caches and idle AI sessions"


def clear_thumbnail_disk_cache() -> int:
    """Clear thumbnail & preview disk caches safely (never touches photos or XMP)."""
    thumb_dir = _thumb_cache_dir()
    before = _dir_size_bytes(thumb_dir)
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        if cache is not None:
            cache.clear_all()
    except Exception:
        pass
    after = _dir_size_bytes(thumb_dir)
    return max(0, before - after)


def clear_map_tile_cache() -> int:
    """Delete cached map tiles from disk."""
    try:
        from location_map_engine import default_map_cache_dir

        d = default_map_cache_dir()
    except Exception:
        return 0
    before = _dir_size_bytes(d)
    if d.exists():
        for child in list(d.iterdir()):
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                pass
    after = _dir_size_bytes(d)
    return max(0, before - after)


def reset_people_database() -> bool:
    """Remove the People familiar-face SQLite database so folders can be re-scanned cleanly."""
    try:
        from people_clustering import default_people_db_path

        db = Path(default_people_db_path())
        removed = False
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(db) + suffix)
            if p.exists():
                p.unlink(missing_ok=True)
                removed = True
        return removed
    except Exception:
        return False


@dataclass
class AIModelInfo:
    key: str
    label: str
    filename: str
    path: str
    status: str  # "native" | "installed" | "lfs_pointer" | "missing"
    size_bytes: int
    can_delete: bool
    can_download: bool


def _is_lfs_pointer(path: str) -> bool:
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as fh:
            return fh.read(64).startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def inspect_ai_models() -> List[AIModelInfo]:
    """Return status and disk size for all AI segmentation, denoise, upscale, and face models."""
    rows: List[AIModelInfo] = []

    # 1. AI Mask models from raw_ai_masks._MODELS
    apple_vision_on = False
    try:
        from apple_vision_masks import is_available as _apple_vision_available

        apple_vision_on = sys.platform == "darwin" and bool(_apple_vision_available())
    except Exception:
        apple_vision_on = False

    mask_labels = {
        "subject": "Smart Object (BiRefNet)",
        "sky": "Sky Segmentation (U²-Net)",
        "depth": "Depth Map (DA3-SMALL)",
        "depth_v2": "Depth Map Fallback (DA2-Small)",
        "sam_encoder": "AI Selection Encoder (SAM 2.1)",
        "sam_decoder": "AI Selection Decoder (SAM 2.1)",
        "mobilesam_encoder": "AI Selection Fallback Encoder",
        "mobilesam_decoder": "AI Selection Fallback Decoder",
    }
    try:
        import raw_ai_masks as ram

        for key, spec in ram._MODELS.items():
            p = ram.model_path(key)
            fn = spec.get("filename", os.path.basename(p))
            label = mask_labels.get(key, key)
            if key == "subject" and apple_vision_on and not os.path.isfile(p):
                rows.append(
                    AIModelInfo(
                        key=key,
                        label="Smart Object (Apple Vision)",
                        filename="macOS Vision Framework",
                        path="",
                        status="native",
                        size_bytes=0,
                        can_delete=False,
                        can_download=False,
                    )
                )
                continue
            if os.path.isfile(p):
                if _is_lfs_pointer(p):
                    rows.append(
                        AIModelInfo(key, label, fn, p, "lfs_pointer", os.path.getsize(p), False, True)
                    )
                else:
                    rows.append(
                        AIModelInfo(key, label, fn, p, "installed", os.path.getsize(p), True, False)
                    )
            else:
                rows.append(AIModelInfo(key, label, fn, p, "missing", 0, False, True))
    except Exception:
        pass

    # 2. Export AI Denoise (SCUNet / NAFNet)
    try:
        from onnx_scunet import scunet_model_path

        p = scunet_model_path()
        fn = os.path.basename(p)
        if os.path.isfile(p):
            status = "lfs_pointer" if _is_lfs_pointer(p) else "installed"
            rows.append(
                AIModelInfo(
                    "ai_denoise",
                    "AI Denoise (SCUNet / NAFNet)",
                    fn,
                    p,
                    status,
                    os.path.getsize(p),
                    status == "installed",
                    False,
                )
            )
        else:
            rows.append(AIModelInfo("ai_denoise", "AI Denoise (SCUNet / NAFNet)", fn, p, "missing", 0, False, False))
    except Exception:
        pass

    # 3. Export AI Upscale 2x (Real-ESRGAN)
    try:
        from onnx_realesrgan import realesrgan_model_path

        p = realesrgan_model_path()
        fn = os.path.basename(p)
        if os.path.isfile(p):
            status = "lfs_pointer" if _is_lfs_pointer(p) else "installed"
            rows.append(
                AIModelInfo(
                    "ai_upscale",
                    "AI Upscale 2× (Real-ESRGAN)",
                    fn,
                    p,
                    status,
                    os.path.getsize(p),
                    status == "installed",
                    False,
                )
            )
        else:
            rows.append(AIModelInfo("ai_upscale", "AI Upscale 2× (Real-ESRGAN)", fn, p, "missing", 0, False, False))
    except Exception:
        pass

    # 4. People face recognition (SFace)
    try:
        from people_clustering import _sface_model_path

        p = _sface_model_path()
        fn = os.path.basename(p)
        if os.path.isfile(p):
            status = "lfs_pointer" if _is_lfs_pointer(p) else "installed"
            rows.append(
                AIModelInfo(
                    "sface",
                    "People Face Recognition (SFace)",
                    fn,
                    p,
                    status,
                    os.path.getsize(p),
                    status == "installed",
                    False,
                )
            )
        else:
            rows.append(AIModelInfo("sface", "People Face Recognition (SFace)", fn, p, "missing", 0, False, False))
    except Exception:
        pass

    # 5. Semantic Search (MobileCLIP CoreML / ONNX)
    try:
        from semantic_search import MobileCLIPCoreMLBackend, MobileCLIPONNXBackend

        clip_path = ""
        clip_label = "Semantic Search (MobileCLIP)"
        for cls, lbl in (
            (MobileCLIPCoreMLBackend, "Semantic Search (MobileCLIP Core ML)"),
            (MobileCLIPONNXBackend, "Semantic Search (MobileCLIP ONNX)"),
        ):
            try:
                cand = cls._default_model_dir()
                if cand and os.path.isdir(cand) and _dir_size_bytes(cand) > 1024 * 1024:
                    clip_path = cand
                    clip_label = lbl
                    break
            except Exception:
                pass
        if clip_path:
            rows.append(
                AIModelInfo(
                    "mobileclip",
                    clip_label,
                    os.path.basename(clip_path),
                    clip_path,
                    "installed",
                    _dir_size_bytes(clip_path),
                    True,
                    False,
                )
            )
        else:
            rows.append(
                AIModelInfo(
                    "mobileclip",
                    "Semantic Search (MobileCLIP)",
                    "mobileclip",
                    "",
                    "missing",
                    0,
                    False,
                    False,
                )
            )
    except Exception:
        pass

    # 6. Multilingual Smart Search (SigLIP 2, optional download)
    try:
        from siglip2_search import SigLIP2ONNXBackend

        sg = SigLIP2ONNXBackend()
        sg_dir = sg.model_dir
        if os.path.isdir(sg_dir) and _dir_size_bytes(sg_dir) > 1024 * 1024:
            rows.append(
                AIModelInfo(
                    "siglip2",
                    "Multilingual Search (SigLIP 2)",
                    os.path.basename(sg_dir),
                    sg_dir,
                    "installed" if sg.available() else "missing",
                    _dir_size_bytes(sg_dir),
                    True,
                    False,
                )
            )
        else:
            rows.append(
                AIModelInfo(
                    "siglip2",
                    "Multilingual Search (SigLIP 2) — choose it under Search model",
                    "siglip2_onnx",
                    "",
                    "missing",
                    0,
                    False,
                    False,
                )
            )
    except Exception:
        pass

    return rows


def delete_ai_model(path: str) -> bool:
    """Safely delete an installed ONNX model file or model directory from disk."""
    if not path or not os.path.exists(path):
        return False
    if os.path.isfile(path) and _is_lfs_pointer(path):
        return False
    try:
        # Release sessions first so Windows file locks don't block deletion.
        from raw_ai_masks import release_bokeh_sam_predictor, release_sessions

        release_bokeh_sam_predictor()
        release_sessions()
    except Exception:
        pass
    try:
        from onnx_scunet import release_scunet_sessions

        release_scunet_sessions()
    except Exception:
        pass
    try:
        from onnx_realesrgan import release_realesrgan_sessions

        release_realesrgan_sessions()
    except Exception:
        pass
    try:
        from custom_models import release_custom_model_sessions

        release_custom_model_sessions()
    except Exception:
        pass
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
        return True
    except OSError:
        return False
