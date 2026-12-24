"""Build profile (full vs lite) and shared scroll / RAM-tier defaults."""

from __future__ import annotations

import json
import os
import sys
import time

# Gallery / navigation prefetch shared by Standard and Plus on machines that
# can take it (16 GB+ after RAM-tier overlay). Previously Lite-only — that made
# Plus packaged builds feel slower when scrolling.
#
# RAM-tier overlay (apply_memory_tier_defaults) replaces these on ≤16 GB so an
# 8 GB Air does not inherit idle-preload 120 / 12 preload threads. User-exported
# RAWVIEWER_* values are snapshotted before any setdefault and always win.
#
# Do NOT set RAWVIEWER_GALLERY_IDLE_PRELOAD_PRIORITY here. Leaving it unset lets
# gallery_idle_load_priority() use PRELOAD_NEXT for snappy gallery fill, and only
# demote to BACKGROUND while the ILM indexing throttle is actually engaged
# (heavy semantic/face work). Feature flags alone must not keep idle preload
# stuck on BACKGROUND — that made Plus gallery feel permanently slow.
SHARED_SCROLL_PREFETCH_DEFAULTS: dict[str, str] = {
    "RAWVIEWER_NAV_PRELOAD_ADAPTIVE": "1",
    "RAWVIEWER_NAV_PRELOAD_NEAR": "4",
    "RAWVIEWER_NAV_PRELOAD_DISPLAY": "1",
    "RAWVIEWER_IDLE_DISPLAY_PREFETCH": "1",
    "RAWVIEWER_IDLE_DISPLAY_PREFETCH_BATCH": "4",
    "RAWVIEWER_IDLE_DISPLAY_PREFETCH_QUEUE_CAP": "16",
    "RAWVIEWER_IDLE_DISPLAY_PREFETCH_DELAY_MS": "400",
    "RAWVIEWER_IDLE_DISPLAY_PREFETCH_INTERVAL_MS": "300",
    "RAWVIEWER_FILMSTRIP_PREFETCH_RADIUS": "36",
    "RAWVIEWER_PRELOAD_THREADS": "12",
    "RAWVIEWER_ADJACENT_PRELOAD_NEXT": "8",
    "RAWVIEWER_ADJACENT_PRELOAD_PREV": "6",
    "RAWVIEWER_GALLERY_IDLE_PRELOAD_BATCH": "120",
    "RAWVIEWER_GALLERY_IDLE_PRELOAD_MS": "180",
    "RAWVIEWER_PREVIEW_CACHE_ADAPTIVE": "1",
}

# Standard (lite) edition feature gates + CPU Fast RAW defaults.
LITE_FEATURE_DEFAULTS: dict[str, str] = {
    "RAWVIEWER_ENABLE_SEMANTIC_SEARCH": "0",
    "RAWVIEWER_ENABLE_FACE_SCAN": "0",
    "RAWVIEWER_AUTO_METADATA_INDEX": "1",
    # Lite omits torch/kornia; keep CPU Fast RAW (cv2 EA). Full may setdefault
    # PREFER_GPU_DECODE=1 via pyi_rth_release_defaults after this hook (Windows).
    "RAWVIEWER_PREFER_GPU_DECODE": "0",
    # CPU Fast RAW: allow overlapping LibRaw unpacks (see enhanced_raw_processor).
    "RAWVIEWER_UNPACK_CONCURRENCY": "2",
    "RAWVIEWER_MEMORY_PREVIEW_MAX": "2304",
}

# Backward-compatible alias (tests / callers may still import this name).
LITE_PREFETCH_DEFAULTS: dict[str, str] = {
    **SHARED_SCROLL_PREFETCH_DEFAULTS,
    **LITE_FEATURE_DEFAULTS,
}


# RAM-tier defaults. Overlay profile/shared prefetch after startup so low-RAM
# machines do not keep the 24 GB idle-preload numbers. Opt out:
# RAWVIEWER_MEMORY_TIER_AUTO=0. User-exported RAWVIEWER_* always win.
MEMORY_TIER_DEFAULTS: dict[str, dict[str, str]] = {
    # ≤8 GB MacBook Air class — avoid OOM during semantic index + large folders
    "low": {
        "RAWVIEWER_ENABLE_FACE_SCAN": "0",
        "RAWVIEWER_SEMANTIC_PREP_WORKERS": "2",
        "RAWVIEWER_SEMANTIC_BATCH_CANDIDATES": "4,8,16",
        "RAWVIEWER_SEMANTIC_BATCH_MAX": "16",
        "RAWVIEWER_SEMANTIC_BATCH_TUNE_SAMPLES": "16",
        "RAWVIEWER_INDEX_METADATA_WORKERS": "2",
        "RAWVIEWER_MEMORY_PREVIEW_MAX": "1280",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS": "8",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX": "12",
        "RAWVIEWER_LOAD_MAX_WORKERS": "8",
        "RAWVIEWER_RAW_LOAD_LIMIT": "2",
        "RAWVIEWER_UNPACK_CONCURRENCY": "1",
        "RAWVIEWER_NAV_PRELOAD_RADIUS_MAX": "6",
        "RAWVIEWER_NAV_PRELOAD_NEAR": "2",
        "RAWVIEWER_GALLERY_PREFETCH_SCREENS": "3",
        "RAWVIEWER_GALLERY_ENTRY_PREFETCH_RADIUS": "16",
        "RAWVIEWER_GALLERY_WARMUP_MAX_WORKERS": "6",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_BATCH": "16",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_MS": "600",
        "RAWVIEWER_PRELOAD_THREADS": "4",
        "RAWVIEWER_ADJACENT_PRELOAD_NEXT": "3",
        "RAWVIEWER_ADJACENT_PRELOAD_PREV": "2",
        "RAWVIEWER_FILMSTRIP_PREFETCH_RADIUS": "8",
        "RAWVIEWER_IDLE_DISPLAY_PREFETCH_BATCH": "2",
        "RAWVIEWER_IDLE_DISPLAY_PREFETCH_QUEUE_CAP": "6",
        "RAWVIEWER_GALLERY_ACTIVE_CAP": "24",
        "RAWVIEWER_GALLERY_ACTIVE_CAP_FAST": "16",
        "RAWVIEWER_GALLERY_MAX_TASKS": "24",
        "RAWVIEWER_GALLERY_MAX_WIDGETS": "28",
        # Hover full-res decode steals both RAW slots from tile fill.
        "RAWVIEWER_GALLERY_HOVER_PREFETCH": "0",
        # Working Adjust base (not export): half-sensor 24MP is still ~70 MB+
        # plus stage-cache copies. Cap the long edge so settle/masks stay light.
        "RAWVIEWER_EDIT_BASE_MAX_EDGE": "1600",
        "RAWVIEWER_EDIT_BASE_LRU_MAX": "1",
        "RAWVIEWER_ADJUST_FAST_PREVIEW_MAX_EDGE": "800",
        "RAWVIEWER_MASK_LAYERS_RAM_FRAC": "0.08",
        "RAWVIEWER_BG_POOL_THREADS": "2",
        "RAWVIEWER_BANDED_WORKERS": "2",
    },
    # 10–12 GB unified memory
    "medium": {
        "RAWVIEWER_SEMANTIC_PREP_WORKERS": "4",
        "RAWVIEWER_SEMANTIC_BATCH_MAX": "32",
        "RAWVIEWER_INDEX_METADATA_WORKERS": "3",
        "RAWVIEWER_MEMORY_PREVIEW_MAX": "1536",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS": "10",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX": "16",
        "RAWVIEWER_IDLE_DISPLAY_PREFETCH_QUEUE_CAP": "8",
        "RAWVIEWER_IDLE_DISPLAY_PREFETCH_BATCH": "2",
        "RAWVIEWER_LOAD_MAX_WORKERS": "12",
        "RAWVIEWER_RAW_LOAD_LIMIT": "3",
        "RAWVIEWER_NAV_PRELOAD_RADIUS_MAX": "8",
        "RAWVIEWER_NAV_PRELOAD_NEAR": "2",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_BATCH": "32",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_MS": "400",
        "RAWVIEWER_PRELOAD_THREADS": "6",
        "RAWVIEWER_ADJACENT_PRELOAD_NEXT": "4",
        "RAWVIEWER_ADJACENT_PRELOAD_PREV": "3",
        "RAWVIEWER_FILMSTRIP_PREFETCH_RADIUS": "12",
        "RAWVIEWER_GALLERY_WARMUP_MAX_WORKERS": "8",
        "RAWVIEWER_GALLERY_ACTIVE_CAP": "32",
        "RAWVIEWER_GALLERY_MAX_TASKS": "32",
        "RAWVIEWER_GALLERY_HOVER_PREFETCH": "0",
        "RAWVIEWER_EDIT_BASE_MAX_EDGE": "2048",
        "RAWVIEWER_EDIT_BASE_LRU_MAX": "1",
        "RAWVIEWER_ADJUST_FAST_PREVIEW_MAX_EDGE": "1024",
        "RAWVIEWER_MASK_LAYERS_RAM_FRAC": "0.10",
        "RAWVIEWER_BG_POOL_THREADS": "2",
        "RAWVIEWER_BANDED_WORKERS": "2",
    },
    # 16 GB — conservative index workers to avoid jetsam during semantic + face
    "balanced": {
        "RAWVIEWER_SEMANTIC_PREP_WORKERS": "3",
        "RAWVIEWER_SEMANTIC_BATCH_MAX": "32",
        "RAWVIEWER_SEMANTIC_BATCH_CANDIDATES": "8,16,32",
        "RAWVIEWER_SEMANTIC_COREML_CHUNK_CANDIDATES": "4,8,16",
        "RAWVIEWER_INDEX_METADATA_WORKERS": "3",
        "RAWVIEWER_FACE_SCAN_WORKERS": "2",
        "RAWVIEWER_INDEXING_MAX_WORKERS": "6",
        "RAWVIEWER_MEMORY_PREVIEW_MAX": "1536",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS": "8",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX": "12",
        "RAWVIEWER_LOAD_MAX_WORKERS": "8",
        "RAWVIEWER_RAW_LOAD_LIMIT": "2",
        "RAWVIEWER_GALLERY_WARMUP_MAX_WORKERS": "6",
        "RAWVIEWER_NAV_PRELOAD_RADIUS_MAX": "6",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_BATCH": "48",
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_MS": "300",
        "RAWVIEWER_PRELOAD_THREADS": "6",
        "RAWVIEWER_ADJACENT_PRELOAD_NEXT": "4",
        "RAWVIEWER_ADJACENT_PRELOAD_PREV": "3",
        "RAWVIEWER_FILMSTRIP_PREFETCH_RADIUS": "16",
        "RAWVIEWER_GALLERY_ACTIVE_CAP": "40",
        "RAWVIEWER_GALLERY_HOVER_PREFETCH": "0",
        "RAWVIEWER_EDIT_BASE_MAX_EDGE": "2560",
        "RAWVIEWER_ADJUST_FAST_PREVIEW_MAX_EDGE": "1280",
        "RAWVIEWER_BG_POOL_THREADS": "3",
        "RAWVIEWER_BANDED_WORKERS": "3",
    },
    # 24 GB — near stock full defaults
    "high": {
        "RAWVIEWER_SEMANTIC_PREP_WORKERS": "8",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX": "32",
        "RAWVIEWER_EDIT_BASE_LRU_MAX": "3",
        "RAWVIEWER_UNPACK_STASH_SLOTS": "4",
    },
    # 32 GB+ — keep more Adjust bases and unpack mosaics for A↔B revisit
    "ultra": {
        "RAWVIEWER_EDIT_BASE_LRU_MAX": "4",
        "RAWVIEWER_UNPACK_STASH_SLOTS": "5",
        "RAWVIEWER_PREVIEW_CACHE_ITEMS_MAX": "40",
    },
}


def resolved_profile() -> str:
    """Return canonical internal profile: ``lite`` (Standard) or ``full`` (Plus).

    Accepts aliases: ``standard`` → lite, ``plus`` → full.
    """
    env = os.environ.get("RAWVIEWER_BUILD_PROFILE", "").strip().lower()
    env = _canonicalize_profile(env)
    if env in ("lite", "full"):
        return env
    try:
        from build_profile import PROFILE as baked

        profile = _canonicalize_profile(str(baked).strip().lower())
        if profile in ("lite", "full"):
            return profile
    except Exception:
        pass
    return "full"


def _canonicalize_profile(value: str) -> str:
    v = (value or "").strip().lower()
    if v in ("standard", "std"):
        return "lite"
    if v in ("plus",):
        return "full"
    return v


def is_lite_build() -> bool:
    """True for the Standard edition (legacy internal id: lite)."""
    return resolved_profile() == "lite"


def is_standard_build() -> bool:
    return is_lite_build()


def is_plus_build() -> bool:
    return resolved_profile() == "full"


def edition_display_name() -> str:
    """User-facing edition label.

    RAWviewer is consolidated into one unified edition where every AI feature
    and model can be toggled on/off or removed in Settings -> AI & Models.
    Returns "" for the unified build (or "Standard" only if an explicit legacy
    RAWVIEWER_BUILD_PROFILE=lite override is set).
    """
    return "Standard" if is_lite_build() else ""


def ai_export_enabled() -> bool:
    """True unless disabled in Settings (AI & Models) or legacy lite profile."""
    if os.environ.get("RAWVIEWER_FORCE_AI_EXPORT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    if os.environ.get("RAWVIEWER_ENABLE_AI_EXPORT", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        return not is_lite_build()
    except Exception:
        return True


def ai_export_available() -> bool:
    """True when AI denoise / upscale can be offered.

    Does not depend on the models being on disk: the export downloads the one
    it needs on first use.
    """
    if not ai_export_enabled():
        return False
    try:
        from importlib.util import find_spec

        return find_spec("onnxruntime") is not None
    except Exception:
        return False


_USER_RAWVIEWER_ENV: frozenset[str] | None = None


def snapshot_user_rawviewer_env() -> frozenset[str]:
    """Keys the user (or launch script) already exported, captured once.

    Profile/shared defaults setdefault into os.environ, so a later RAM-tier
    pass cannot tell them apart from a real export unless we snapshot first.
    """
    global _USER_RAWVIEWER_ENV
    if _USER_RAWVIEWER_ENV is None:
        _USER_RAWVIEWER_ENV = frozenset(
            k
            for k, v in os.environ.items()
            if k.startswith("RAWVIEWER_") and str(v).strip()
        )
    return _USER_RAWVIEWER_ENV


def apply_shared_scroll_prefetch_defaults() -> None:
    """Gallery/nav prefetch for both Standard and Plus (setdefault; env wins)."""
    snapshot_user_rawviewer_env()
    for key, value in SHARED_SCROLL_PREFETCH_DEFAULTS.items():
        os.environ.setdefault(key, value)


def apply_profile_runtime_defaults() -> None:
    snapshot_user_rawviewer_env()
    apply_shared_scroll_prefetch_defaults()
    if not is_lite_build():
        return
    for key, value in LITE_FEATURE_DEFAULTS.items():
        os.environ.setdefault(key, value)


def memory_tier_auto_enabled() -> bool:
    raw = os.environ.get("RAWVIEWER_MEMORY_TIER_AUTO", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def system_total_ram_gb() -> float | None:
    """Installed RAM (stable at startup; prefer over 'available' for tiering)."""
    try:
        from image_cache import system_memory_total_bytes

        total_bytes = system_memory_total_bytes()
        if total_bytes:
            return float(total_bytes) / (1024**3)
    except Exception:
        pass
    return None


def classify_memory_tier(total_ram_gb: float | None) -> str:
    if total_ram_gb is None:
        return "balanced"
    if total_ram_gb < 10.0:
        return "low"
    if total_ram_gb < 14.0:
        return "medium"
    if total_ram_gb < 20.0:
        return "balanced"
    if total_ram_gb < 28.0:
        return "high"
    return "ultra"


def memory_tier_defaults(tier: str | None = None) -> dict[str, str]:
    if tier is None:
        tier = classify_memory_tier(system_total_ram_gb())
    defaults = dict(MEMORY_TIER_DEFAULTS.get(tier, {}))
    if sys.platform == "darwin":
        # Apple Vision face detection is lightweight; keep enabled on low-RAM Macs.
        defaults.pop("RAWVIEWER_ENABLE_FACE_SCAN", None)
    return defaults


def _memory_tier_note_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".rawviewer_cache", "memory_tier.json")


def _write_memory_tier_note(tier: str, total_gb: float | None, applied: int) -> None:
    try:
        path = _memory_tier_note_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "tier": tier,
            "total_ram_gb": round(float(total_gb), 2) if total_gb is not None else None,
            "applied_defaults": applied,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
    except Exception:
        pass


def apply_memory_tier_defaults() -> str:
    """Apply RAM-tier env defaults (overlay shared prefetch; user exports win)."""
    if not memory_tier_auto_enabled():
        return "disabled"
    preserve = snapshot_user_rawviewer_env()
    total_gb = system_total_ram_gb()
    tier = classify_memory_tier(total_gb)
    defaults = memory_tier_defaults(tier)
    applied = 0
    for key, value in defaults.items():
        if key in preserve:
            continue
        if os.environ.get(key) == value:
            continue
        os.environ[key] = value
        applied += 1
    _write_memory_tier_note(tier, total_gb, applied)
    return tier


def memory_tier_startup_summary() -> str:
    total_gb = system_total_ram_gb()
    tier = classify_memory_tier(total_gb)
    if total_gb is None:
        return f"memory tier={tier} (RAM unknown)"
    return f"memory tier={tier} ({total_gb:.1f} GB RAM)"


def apply_runtime_defaults() -> str:
    """Shared scroll prefetch + edition gates + RAM-tier defaults."""
    apply_profile_runtime_defaults()
    return apply_memory_tier_defaults()


def _read_int(name: str, default: int, *, minimum: int = 1, maximum: int = 64) -> int:
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            return max(minimum, min(int(raw), maximum))
        except ValueError:
            pass
    return max(minimum, min(default, maximum))


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _available_ram_gb() -> float | None:
    try:
        from image_cache import _safe_virtual_memory

        return float(_safe_virtual_memory().available) / (1024**3)
    except Exception:
        return None


def adaptive_nav_preload_radius(*, default_full: int = 6, default_lite: int = 10) -> int:
    """Navigation prefetch radius; scales with free RAM unless explicitly overridden."""
    explicit = os.environ.get("RAWVIEWER_NAV_PRELOAD_RADIUS", "").strip()
    if explicit:
        return _read_int("RAWVIEWER_NAV_PRELOAD_RADIUS", default_full, minimum=1, maximum=32)

    if not _env_flag("RAWVIEWER_NAV_PRELOAD_ADAPTIVE", default=True):
        base = default_lite if is_lite_build() else default_full
        return base

    avail_gb = _available_ram_gb()
    if avail_gb is None:
        return default_lite if is_lite_build() else default_full

    lite = is_lite_build()
    if avail_gb >= 24:
        radius = 16 if lite else 10
    elif avail_gb >= 16:
        radius = 14 if lite else 8
    elif avail_gb >= 10:
        radius = 12 if lite else 7
    elif avail_gb >= 6:
        radius = 10 if lite else 6
    elif avail_gb >= 3:
        radius = 7 if lite else 5
    else:
        radius = 5 if lite else 4

    min_cap = _read_int("RAWVIEWER_NAV_PRELOAD_RADIUS_MIN", 4, minimum=2, maximum=32)
    max_cap = _read_int(
        "RAWVIEWER_NAV_PRELOAD_RADIUS_MAX",
        20 if lite else 12,
        minimum=4,
        maximum=32,
    )
    return max(min_cap, min(radius, max_cap))


def adaptive_idle_display_prefetch_radius(*, default_full: int = 6) -> int:
    explicit = os.environ.get("RAWVIEWER_IDLE_DISPLAY_PREFETCH_RADIUS", "").strip()
    if explicit:
        return _read_int(
            "RAWVIEWER_IDLE_DISPLAY_PREFETCH_RADIUS",
            default_full,
            minimum=2,
            maximum=32,
        )
    nav = adaptive_nav_preload_radius()
    if is_lite_build():
        return max(6, nav)
    return max(default_full, min(nav, 12))


def preload_thread_count(*, default_full: int = 8) -> int:
    default = 12 if is_lite_build() else default_full
    return _read_int("RAWVIEWER_PRELOAD_THREADS", default, minimum=1, maximum=32)


def adjacent_preload_next(*, default_full: int = 6) -> int:
    default = 8 if is_lite_build() else default_full
    return _read_int("RAWVIEWER_ADJACENT_PRELOAD_NEXT", default, minimum=1, maximum=32)


def adjacent_preload_prev(*, default_full: int = 4) -> int:
    default = 6 if is_lite_build() else default_full
    return _read_int("RAWVIEWER_ADJACENT_PRELOAD_PREV", default, minimum=1, maximum=32)


def gallery_idle_preload_batch(*, default_full: int = 72) -> int:
    default = 120 if is_lite_build() else default_full
    return _read_int(
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_BATCH",
        default,
        minimum=4,
        maximum=256,
    )


def gallery_idle_preload_ms(*, default_full: int = 250) -> int:
    default = 180 if is_lite_build() else default_full
    return _read_int(
        "RAWVIEWER_GALLERY_IDLE_PRELOAD_MS",
        default,
        minimum=50,
        maximum=2000,
    )


def indexing_loads_compete() -> bool:
    """True only while heavy semantic/face work is actively throttling the load pool.

    Important: do not key off RAWVIEWER_ENABLE_SEMANTIC_SEARCH / FACE_SCAN alone.
    Those stay on for Plus even when indexing is idle; that previously forced
    gallery idle preload to BACKGROUND permanently and made scrolling feel slow.

    Must not *create* the ImageLoadManager: ``ImageCache`` sizing calls this
    during construction, and the manager's own ``__init__`` calls
    ``get_image_cache`` — a create-here path deadlocks the singleton lock and
    leaves the splash stuck after a cold start / clear-cache.
    """
    try:
        from image_load_manager import peek_image_load_manager

        mgr = peek_image_load_manager()
        if mgr is None:
            return False
        active = getattr(mgr, "indexing_throttle_active", None)
        if callable(active):
            return bool(active())
    except Exception:
        pass
    return False


def gallery_idle_load_priority():
    """Queue priority for off-screen gallery thumbnail idle preload."""
    from image_load_manager import Priority

    raw = os.environ.get("RAWVIEWER_GALLERY_IDLE_PRELOAD_PRIORITY", "").strip().lower()
    if raw in ("background", "low"):
        return Priority.BACKGROUND
    if raw in ("preload_prev", "prev"):
        return Priority.PRELOAD_PREV
    if raw in ("preload_next", "preload", "high", "next"):
        return Priority.PRELOAD_NEXT
    if indexing_loads_compete():
        return Priority.BACKGROUND
    return Priority.PRELOAD_NEXT
