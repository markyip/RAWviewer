"""
AI mask generation for raw_mask_layers.MaskLayer.

Every entry point here returns exactly one thing: a float32 (H, W) alpha
buffer in [0, 1] at the caller's requested resolution -- i.e. a drop-in
``MaskLayer.alpha``. Nothing in this module knows about adjustments,
compositing or XMP; the mask stack already handles all of that, so an AI
mask is indistinguishable from a hand-painted one once created (it can be
brushed, erased, inverted, and round-trips through mask_layers_xmp for
free).

Four models, all ONNX, all commercially licensed:

    subject  BiRefNet (MIT)        1024x1024  one-click foreground matte
    sky      U^2-Net skyseg (MIT)   320x320   one-click sky matte
    click    MobileSAM (Apache 2)  1024x1024  point-prompted segmentation
    depth    Depth Anything V2     518 long   near-to-far depth gradient
             Small (Apache 2)      side

Weights live in ``<repo>/models`` and are fetched on first use with
SHA-256 verification, like the denoise models. Unlike them, they are
fetched from their upstream publishers rather than mirrored in this
repo's Git LFS -- see the note above ``_MODELS``. On Windows the pixi
installer payload already ships that directory, so the download path is
macOS/Linux-only in practice.

MobileSAM is split encoder/decoder on purpose. The encoder is the
expensive half (~0.3-1.5s on CPU) but depends only on the image, so
``SamPredictor.set_image`` runs it once and caches the 256x64x64
embedding; each subsequent click runs only the decoder (~5-15ms), which
is what makes click-to-mask feel interactive rather than modal. The
embedding cache is keyed on the base image identity the same way
raw_mask_layers' composite cache is keyed on ``id(img)``.

Inference deliberately runs at each model's native input resolution
(1024, 518 or 320) rather than the edit base's working resolution: these
are nets trained at a fixed scale, and the resulting alpha is then
bilinearly resized up to the mask resolution.
Masks tolerate that upsample in a way pixel output never could -- which
is the whole reason segmentation fits this app and generative editing
does not.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Optional, Sequence

import numpy as np

try:  # threaded Rust np.clip for packed float32; np.clip otherwise
    from rust_mask_kernels import clip as _fast_clip
except Exception:  # pragma: no cover - import guard
    _fast_clip = np.clip

logger = logging.getLogger(__name__)

# Weights come straight from their upstream publishers rather than being
# re-hosted in this repo's Git LFS. 445 MB of mirrored model is real LFS
# quota and bandwidth for files we do not produce and never modify; the
# SHA-256 below is what makes a third-party host safe to depend on, since a
# substituted file fails verification and is discarded rather than loaded.
#
# The tradeoff is that upstream can move a file. That is a 404 on first use
# with a clear log line, not a corrupt install -- and every URL here is
# re-checkable with scripts/fetch_ai_mask_models.py.
#
# "archive_member" means the publisher ships the model inside a zip rather
# than as a loose file; the download path extracts that one member and
# verifies its hash, not the archive's.

# Both MobileSAM halves live in one archive from the same publisher, so a
# single download serves both.
_MOBILESAM_ZIP = (
    "https://huggingface.co/vietanhdev/segment-anything-onnx-models"
    "/resolve/main/mobile_sam_20230629.zip"
)

# SHA-256 of each published .onnx. Empty string = "not yet published";
# _download_verified() then warns and accepts the download unverified so
# development builds work before the weights are committed. Fill these in
# (scripts/fetch_ai_mask_models.py prints them) before shipping.
_MODELS = {
    "subject": {
        "filename": "birefnet.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite/resolve/main/onnx/model.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "input_size": 1024,
        # ImageNet mean/std, the normalization BiRefNet was trained with.
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "label": "Subject",
        # Approximate on-disk size for the first-use download dialog. Measured
        # from the published file; the dialog only needs a round number.
        "download_mb": 214,
    },
    "sky": {
        "filename": "skyseg.onnx",
        # fp16 export of the same U^2-Net: 84 MB against the fp32's 168, for
        # output that is pixel-identical (measured IoU 1.0000, mean absolute
        # difference 0.00000) and 6% slower -- 30ms on a 320px input.
        #
        # The equivalent trade is NOT available for the subject model above.
        # Both ways of shrinking it were measured and both cost more time than
        # they save space, on the same principle: reduced precision only pays
        # where the runtime has native kernels for it, and Apple Silicon's CPU
        # has neither fp16 nor int8 kernels that beat its fp32 ones.
        #
        #   BiRefNet_lite fp16    214 -> 109 MB, IoU 0.9997, 32% SLOWER
        #                         (10.1s vs 7.6s per press)
        #   BiRefNet_lite int8    214 -> 147 MB, mean IoU 0.9917 over four real
        #                         photographs, 42% SLOWER (10.5s vs 7.4s)
        #
        # Quality was never the objection -- neither is visible in a mask. The
        # objection is that Smart Object is already the slowest thing in the
        # app, so seconds cost more than megabytes here.
        #
        # If this is revisited: a naive int8 quantise only reaches 193 MB,
        # because 61% of this export's weights sit behind Identity
        # pass-through nodes (alongside 7296 Constant nodes) that the
        # quantiser cannot see through. Folding the graph first
        # (ORT_ENABLE_ALL) and quantising that reaches 147 MB. Worth doing
        # only on a platform whose runtime is fast at int8 -- x86 with VNNI,
        # or DirectML -- which would mean a per-platform model choice here.
        "url": "https://huggingface.co/voyagerfromeast/skyseg/resolve/main/skyseg_fp16.onnx",
        "sha256": "74d87f4a69378a610a6be662f859c38cfbdfdd75ff74bbfc54842965ed6fc9f7",
        "input_size": 320,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "label": "Sky",
        "download_mb": 84,
    },
    "depth": {
        "filename": "depth_anything_3_small.onnx",
        # Depth Anything 3 Small (DA3-SMALL, Apache-2.0, ~105 MB): cleaner edges
        # and stronger foreground/background separation than V2 Small. Falls back
        # seamlessly to an already-downloaded depth_anything_v2_vits.onnx if DA3
        # is not yet on disk.
        "fallback_filename": "depth_anything_v2_vits.onnx",
        "url": (
            "https://huggingface.co/onnx-community/depth-anything-v3-small-ONNX"
            "/resolve/main/onnx/model.onnx"
        ),
        "fallback_url": (
            "https://huggingface.co/onnx-community/depth-anything-v2-small"
            "/resolve/main/onnx/model.onnx"
        ),
        "sha256": "",
        "fallback_sha256": "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        # Longest side, multiple of 14 (ViT patch size) -- see _depth_feed_size.
        "input_size": 518,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "label": "Depth",
        "download_mb": 105,
        # DA3 outputs relative/metric depth (larger = farther), whereas V2
        # outputs disparity (larger = nearer). Invert primary DA3 output so
        # estimate_depth always obeys 1.0 = nearest, 0.0 = farthest.
        "invert_primary_depth": True,
    },
    "sam_encoder": {
        "filename": "sam2.1_hiera_tiny_encoder.onnx",
        # SAM 2.1 Hiera-Tiny (Apache-2.0): major jump in click-selection edge
        # accuracy over MobileSAM, with seamless fallback to already-downloaded
        # mobilesam_encoder.onnx when present on disk.
        "fallback_filename": "mobilesam_encoder.onnx",
        "url": (
            "https://huggingface.co/vietanhdev/segment-anything-2-onnx-models"
            "/resolve/main/sam2.1_hiera_tiny.encoder.onnx"
        ),
        "fallback_url": _MOBILESAM_ZIP,
        "fallback_archive_member": "mobile_sam.encoder.onnx",
        "sha256": "",
        "fallback_sha256": "20deef402855b31222b528f52b04807e41ebe47216ac0e39a0729f43491a0209",
        "input_size": 1024,
        # SAM / SAM 2.1 normalize with ImageNet / 0-255 constants.
        "mean": (123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0),
        "std": (58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0),
        "label": "Click",
        "download_mb": 108,
    },
    "sam_decoder": {
        "filename": "sam2.1_hiera_tiny_decoder.onnx",
        "fallback_filename": "mobilesam_decoder.onnx",
        "url": (
            "https://huggingface.co/vietanhdev/segment-anything-2-onnx-models"
            "/resolve/main/sam2.1_hiera_tiny.decoder.onnx"
        ),
        "fallback_url": _MOBILESAM_ZIP,
        "fallback_archive_member": "sam_vit_h_4b8939.decoder.onnx",
        "sha256": "",
        "fallback_sha256": "22cf85e35d14182f4b4712364264c06b22edbef63f065189586f080ef4e2f325",
        "input_size": 0,  # decoder takes embeddings, not an image
        "label": "Click",
        "download_mb": 17,
    },
}

# Which model files each user-facing operation needs present.
_OP_REQUIREMENTS = {
    "subject": ("subject",),
    "sky": ("sky",),
    "depth": ("depth",),
    "click": ("sam_encoder", "sam_decoder"),
}


def _models_dir() -> str:
    """Same directory the denoise models use -- see onnx_scunet._models_dir."""
    try:
        from onnx_scunet import _models_dir as _scunet_models_dir

        return _scunet_models_dir()
    except Exception:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def model_path(kind: str) -> str:
    """Absolute path to the primary model file (or existing fallback on disk)."""
    spec = _MODELS[kind]
    primary = os.path.join(_models_dir(), spec["filename"])
    if os.path.exists(primary):
        return primary
    fb_name = spec.get("fallback_filename")
    if fb_name:
        fallback = os.path.join(_models_dir(), fb_name)
        if os.path.exists(fallback):
            return fallback
    return primary


def _is_primary_model_active(kind: str) -> bool:
    """True when the primary (upgraded) model file is on disk rather than legacy fallback."""
    spec = _MODELS[kind]
    primary = os.path.join(_models_dir(), spec["filename"])
    return os.path.exists(primary)


def _sha256_of_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, dest: str, sha256: str, archive_member: str = "") -> bool:
    """Download to a temp file, verify, then move into place.

    Verifying before the rename means a failed or tampered download never
    leaves a loadable-but-corrupt model behind -- same contract as
    onnx_scunet.ensure_scunet_model_downloaded.

    archive_member: when the publisher ships the model inside a zip, name the
    member to extract. The hash is checked against that member's bytes, not
    the archive's, so re-compression upstream does not spuriously fail while
    a substituted model still does.
    """
    import urllib.request

    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)

        if archive_member:
            import zipfile

            try:
                with zipfile.ZipFile(tmp) as archive:
                    payload = archive.read(archive_member)
            except (zipfile.BadZipFile, KeyError):
                logger.warning(
                    "[AIMASK] %s does not contain member %s", url, archive_member, exc_info=True
                )
                os.remove(tmp)
                return False
            with open(tmp, "wb") as fh:
                fh.write(payload)

        if sha256:
            actual = _sha256_of_file(tmp)
            if actual.lower() != sha256.lower():
                logger.warning(
                    "[AIMASK] Download from %s failed SHA-256 verification", url
                )
                os.remove(tmp)
                return False
        else:
            logger.warning(
                "[AIMASK] No SHA-256 recorded for %s -- accepting unverified download",
                os.path.basename(dest),
            )
        os.replace(tmp, dest)
        return True
    except Exception:
        logger.warning("[AIMASK] Failed to download %s", url, exc_info=True)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False


def ensure_model_downloaded(kind: str) -> bool:
    path = model_path(kind)
    if os.path.exists(path):
        return True
    spec = _MODELS[kind]
    primary = os.path.join(_models_dir(), spec["filename"])
    if _download_verified(
        spec["url"], primary, spec["sha256"], spec.get("archive_member", "")
    ):
        return True
    fb_url = spec.get("fallback_url")
    fb_name = spec.get("fallback_filename")
    if fb_url and fb_name:
        fallback = os.path.join(_models_dir(), fb_name)
        return _download_verified(
            fb_url,
            fallback,
            spec.get("fallback_sha256", ""),
            spec.get("fallback_archive_member", ""),
        )
    return False


def ai_masks_enabled() -> bool:
    """False in the Standard edition, where AI masks are not offered.

    No model is bundled in either edition -- they all download on first use
    -- so this saves no installer size. What it guarantees is that a Standard
    user never triggers a 214 MB download by clicking a mask button. The
    edition line is drawn at "does pressing this fetch a large model", not at
    install footprint.

    Unaffected, because they need no model at all: brush, linear and radial
    gradients, and dodge/burn Edge Assist (a guided filter, not a
    segmentation net).
    """
    if os.environ.get("RAWVIEWER_FORCE_AI_MASKS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    if os.environ.get("RAWVIEWER_ENABLE_AI_MASKS", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        from rawviewer_profile import is_lite_build

        return not is_lite_build()
    except Exception:
        # Unknown profile (dev checkout, tests): behave enabled rather than
        # silently removing working features.
        return True


def ensure_op_available(op: str) -> bool:
    """Download every model the given operation needs. True if all present."""
    if not ai_masks_enabled():
        return False
    return all(ensure_model_downloaded(k) for k in _OP_REQUIREMENTS.get(op, ()))


def _apple_vision_subject_available() -> bool:
    try:
        import apple_vision_masks

        return bool(apple_vision_masks.is_available())
    except Exception:
        return False


def op_is_ready(op: str) -> bool:
    """True if the operation's models are already ready (no download needed)."""
    if not ai_masks_enabled():
        return False
    if op == "subject" and _apple_vision_subject_available():
        return True
    return all(os.path.exists(model_path(k)) for k in _OP_REQUIREMENTS.get(op, ()))


def available_ops() -> dict:
    if not ai_masks_enabled():
        return {op: False for op in _OP_REQUIREMENTS}
    return {op: op_is_ready(op) for op in _OP_REQUIREMENTS}


def op_download_mb(op: str) -> int:
    """Approximate megabytes a first-use download of ``op`` will pull.

    Sums the models that operation needs. On macOS 14+ Subject uses built-in
    Apple Vision (0 MB download).
    """
    if op == "subject" and _apple_vision_subject_available():
        return 0
    return sum(
        int(_MODELS[k].get("download_mb", 0)) for k in _OP_REQUIREMENTS.get(op, ())
    )


# ----------------------------------------------------------------------
# ONNX session handling
# ----------------------------------------------------------------------

_SESSIONS: dict = {}
_SESSION_LOCK = threading.Lock()
_bokeh_sam_lock = threading.Lock()
_bokeh_sam_predictor: Optional["SamPredictor"] = None


def _make_session(path: str):
    """Build an InferenceSession, mirroring SCUNetONNX._init_session.

    Providers are intersected with what this onnxruntime build actually
    reports, so a CPU-only wheel doesn't raise on a missing CUDA/DirectML
    EP -- the same guard onnx_scunet uses.
    """
    from ai_runtime import create_session, import_onnxruntime

    ort = import_onnxruntime()

    requested = []
    if sys.platform.startswith("win"):
        requested = ["DmlExecutionProvider", "CUDAExecutionProvider"]
    requested.append("CPUExecutionProvider")

    available = set(ort.get_available_providers())
    providers = [p for p in requested if p in available] or ["CPUExecutionProvider"]

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3  # silence provider chatter (see commit 64c3090)
    return create_session(path, options, providers)


def _get_session(kind: str):
    """Lazily create and cache one session per model kind."""
    from ai_runtime import make_room_for

    make_room_for("raw_ai_masks")
    with _SESSION_LOCK:
        session = _SESSIONS.get(kind)
        if session is not None:
            return session
    if not ensure_model_downloaded(kind):
        return None
    try:
        session = _make_session(model_path(kind))
    except Exception:
        logger.warning("[AIMASK] Failed to load %s", kind, exc_info=True)
        return None
    with _SESSION_LOCK:
        _SESSIONS[kind] = session
    return session


def release_sessions() -> None:
    """Drop cached sessions (frees model memory when leaving the Masks tool)."""
    with _SESSION_LOCK:
        sessions = list(_SESSIONS.values())
        _SESSIONS.clear()
    for session in sessions:
        closer = getattr(session, "close", None)
        if not callable(closer):
            continue
        try:
            closer()
        except Exception:
            pass


def release_bokeh_sam_predictor() -> None:
    """Drop the process-wide background-blur SAM embedding (not the ONNX session).

    Best-effort and non-blocking: this is called synchronously from the UI
    thread (leaving the Masks page), while a background one-press-blur
    worker can hold _bokeh_sam_lock for the whole SAM encoder run (hundreds
    of ms to seconds -- see prepare_background_blur_matte). Blocking here
    would freeze the UI for that long, so if the lock is busy this just
    skips the release; the predictor gets dropped on the next call instead.
    """
    global _bokeh_sam_predictor
    if not _bokeh_sam_lock.acquire(blocking=False):
        return
    try:
        pred = _bokeh_sam_predictor
        _bokeh_sam_predictor = None
    finally:
        _bokeh_sam_lock.release()
    if pred is not None:
        try:
            pred.reset()
        except Exception:
            pass


def release_mask_runtime(*, sessions: bool = True) -> None:
    """Free Masks-tool RAM. ``sessions=False`` keeps ONNX graphs for the next photo."""
    release_bokeh_sam_predictor()
    if sessions:
        release_sessions()


def _graph_input_layout(session, fallback: int) -> tuple:
    """(layout, size) for a model's image input, read off the ONNX graph.

    Exports differ in both respects, so this is detected rather than
    configured -- swapping in a different export should not need a code
    change:

    * ``"nchw"`` -- ``[1, 3, H, W]``. We resize and normalize (BiRefNet,
      U^2-Net skyseg). A static H is preferred over our configured default.
    * ``"hwc"``  -- ``[h, w, 3]``, dynamic, no batch axis. The graph does
      its own resize/normalize/pad, so it wants a plain 0-255 image
      (the AnyLabeling-style MobileSAM encoder export).

    Reading shape[2] unconditionally would read the HWC channel count (3)
    as the spatial size.
    """
    try:
        shape = session.get_inputs()[0].shape
        if len(shape) == 4:
            if isinstance(shape[2], int) and shape[2] > 0:
                return "nchw", int(shape[2])
            return "nchw", fallback
        if len(shape) == 3:
            return "hwc", fallback
    except Exception:
        pass
    return "nchw", fallback


def _graph_input_size(session, fallback: int) -> int:
    return _graph_input_layout(session, fallback)[1]


# ----------------------------------------------------------------------
# Pre / post processing
# ----------------------------------------------------------------------


def _to_float_rgb(rgb: np.ndarray) -> np.ndarray:
    """Accept uint8 or float RGB; return float32 (H, W, 3) in [0, 1]."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32, copy=False)
        # Edit-base buffers are scene-linear-ish and can exceed 1.0 at
        # highlights; segmentation nets expect display-referred input, so
        # clamp rather than let specular pixels dominate the normalization.
        out = _fast_clip(out, 0.0, 1.0)
    return np.ascontiguousarray(out)


def _preprocess(rgb: np.ndarray, size: int, mean, std) -> np.ndarray:
    """Resize to (size, size), normalize, return NCHW float32."""
    import cv2

    img = _to_float_rgb(rgb)
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    normalized = (resized - np.asarray(mean, dtype=np.float32)) / np.asarray(
        std, dtype=np.float32
    )
    return np.ascontiguousarray(
        normalized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _to_alpha(raw: np.ndarray, target_hw: tuple) -> np.ndarray:
    """Squeeze a model output to (H, W) float32 [0, 1] at the target size.

    Some exports emit probabilities, others logits, and multi-stage nets
    like U^2-Net emit a list whose first entry is the fused output. Detect
    rather than assume: anything already inside [0, 1] is taken as-is, and
    anything outside gets a sigmoid.
    """
    import cv2

    arr = np.asarray(raw, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0] if arr.shape[0] == 1 else arr[0:1][0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected mask output shape {np.asarray(raw).shape}")

    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        arr = _sigmoid(arr)
    elif hi > 0.0 and hi <= 1.0 and lo >= 0.0:
        # Already probabilities. Some U^2-Net exports emit a min-max
        # normalized map; leave it alone either way.
        pass

    th, tw = int(target_hw[0]), int(target_hw[1])
    if arr.shape != (th, tw):
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------
# One-click matte models (BiRefNet / sky)
# ----------------------------------------------------------------------


def _run_matte_model(kind: str, rgb: np.ndarray, target_hw: tuple) -> Optional[np.ndarray]:
    session = _get_session(kind)
    if session is None:
        return None
    spec = _MODELS[kind]
    size = _graph_input_size(session, int(spec["input_size"]))
    try:
        tensor = _preprocess(rgb, size, spec["mean"], spec["std"])
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: tensor})
    except Exception:
        logger.warning("[AIMASK] %s inference failed", kind, exc_info=True)
        return None
    if not outputs:
        return None
    # Multi-stage nets (U^2-Net) list the fused/highest-quality map first.
    return _to_alpha(outputs[0], target_hw)


def segment_subject(
    rgb: np.ndarray,
    target_hw: tuple,
    focus_xy: Optional[tuple[float, float]] = None,
    *,
    instance_index: Optional[int] = None,
    edge_snap: bool = True,
) -> Optional[np.ndarray]:
    """One-click foreground matte (Apple Vision on macOS 14+, BiRefNet ONNX fallback).

    ``focus_xy`` is an optional (x, y) prior in ``target_hw`` pixel space —
    typically the camera AF / SubjectArea centre. On macOS 14+ Apple Vision
    natively picks the exact foreground instance at ``focus_xy`` (~25-80 ms,
    0 MB download); on Windows/Linux (or when Vision finds no subject) BiRefNet
    ONNX runs with connected-component focus biasing.
    """
    alpha: Optional[np.ndarray] = None
    # If a caller/test explicitly injected an ONNX session into _SESSIONS["subject"],
    # respect that override; otherwise prefer Apple Vision on macOS 14+.
    if "subject" not in _SESSIONS and _apple_vision_subject_available():
        try:
            import apple_vision_masks

            alpha = apple_vision_masks.segment_subject_vision(
                rgb, target_hw, focus_xy=focus_xy, instance_index=instance_index
            )
        except Exception:
            logger.debug("[AIMASK] Apple Vision subject fallback to ONNX", exc_info=True)
            alpha = None

    if alpha is None and instance_index is None:
        alpha = _run_matte_model("subject", rgb, target_hw)
        if alpha is not None and focus_xy is not None:
            alpha = _bias_matte_to_focus(alpha, focus_xy)

    if alpha is None:
        return None
    if edge_snap:
        alpha = edge_snap_alpha(alpha, rgb, is_depth=False)
    return alpha


def fuse_subject_mattes(
    candidates: list,
    prompts: Optional[list] = None,
    *,
    core: float = 0.6,
    grow: float = 0.35,
) -> tuple[Optional[np.ndarray], dict]:
    """Blend subject mattes from several models into one.

    ``candidates`` is ``[(name, alpha, weight), ...]`` (alpha float in 0..1,
    all the same HxW). ``prompts`` are (x, y) points in that space that are
    known to be ON the subject -- the camera AF point and face centres.

    1. Each candidate keeps only the connected parts that touch a prompt
       (one model's stray background blob cannot leak in). A candidate that
       touches no prompt is kept at half weight: it may still be right.
    2. Weighted per-pixel vote of the soft mattes.
    3. Hysteresis: confident core (>= ``core``) plus anything >= ``grow``
       connected to the core or a prompt; soft edges come from the vote.

    Returns ``(alpha, info)``; info has the sources used and their mean
    pairwise IoU ("agreement") so callers can log or surface low confidence.
    """
    import cv2

    cands = [
        (str(n), np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0), float(w))
        for n, a, w in candidates
        if a is not None and np.asarray(a).ndim == 2 and float(w) > 0
    ]
    info: dict = {"sources": [n for n, _a, _w in cands], "agreement": None}
    if not cands:
        return None, info
    shape = cands[0][1].shape
    cands = [(n, a, w) for n, a, w in cands if a.shape == shape]
    h, w_img = shape
    pts = []
    for x, y in prompts or []:
        xi, yi = int(round(float(x))), int(round(float(y)))
        if 0 <= xi < w_img and 0 <= yi < h:
            pts.append((xi, yi))

    def _keep_prompted(a: np.ndarray) -> tuple[np.ndarray, bool]:
        if not pts:
            return a, True
        n_lab, lab = cv2.connectedComponents((a > grow).astype(np.uint8), connectivity=8)
        hit = {int(lab[y, x]) for x, y in pts if lab[y, x] > 0}
        if not hit:
            return a, False
        return np.where(np.isin(lab, list(hit)), a, 0.0).astype(np.float32), True

    acc = np.zeros(shape, np.float32)
    wsum = 0.0
    bins = []
    for _n, a, wt in cands:
        a2, touched = _keep_prompted(a)
        wt = wt if touched else wt * 0.5
        acc += a2 * wt
        wsum += wt
        bins.append(a2 > 0.5)
    fused = acc / max(wsum, 1e-6)
    if len(bins) >= 2:
        ious = []
        for i in range(len(bins)):
            for j in range(i + 1, len(bins)):
                u = np.logical_or(bins[i], bins[j]).sum()
                ious.append(float(np.logical_and(bins[i], bins[j]).sum() / u) if u else 1.0)
        info["agreement"] = float(np.mean(ious))

    n_lab, lab = cv2.connectedComponents((fused >= grow).astype(np.uint8), connectivity=8)
    keep = set(np.unique(lab[fused >= core]).tolist()) | {int(lab[y, x]) for x, y in pts}
    keep.discard(0)
    if not keep:
        return None, info
    out = np.where(np.isin(lab, list(keep)), fused, 0.0).astype(np.float32)
    # Re-normalise so a pixel every source agrees on reads as solid subject.
    out = np.clip(out / max(float(out.max()), 1e-6), 0.0, 1.0) if out.max() < 0.999 else out
    return out, info


def segment_subject_smart(
    rgb: np.ndarray,
    target_hw: tuple,
    focus_xy: Optional[tuple[float, float]] = None,
    *,
    image_key=None,
    edge_snap: bool = True,
    face_points: Optional[list] = None,
) -> tuple[Optional[np.ndarray], dict]:
    """Smart Subject: one selection blended from every subject model at hand.

    Sources (each only if available, none downloaded implicitly):
      * Apple Vision foreground instances (macOS 14+), else BiRefNet --
        whichever ``segment_subject`` would already use, so cost is unchanged;
      * SAM 2.1 point prompts at the camera AF point and at face centres,
        when the Click model is on disk (one encoder pass, cached per image);
      * face centres (``face_points`` in ``target_hw`` space; detected here
        with face_analysis when None) as prompts for the vote.
    Falls back to plain ``segment_subject`` when only one source exists.
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    prompts: list = []
    if focus_xy is not None:
        prompts.append((float(focus_xy[0]), float(focus_xy[1])))
    if face_points is None:
        face_points = []
        try:
            from face_analysis import analyze_faces_and_blinks

            summ = analyze_faces_and_blinks(rgb)
            for f in summ.faces[:6]:
                x, y, w, h = f.bbox
                face_points.append(((x + w / 2.0) * tw, (y + h / 2.0) * th))
        except Exception:
            logger.debug("[AIMASK] smart subject: face prompts unavailable", exc_info=True)
    prompts.extend(face_points or [])

    candidates: list = []
    base = segment_subject(rgb, target_hw, focus_xy=focus_xy, edge_snap=False)
    if base is not None:
        candidates.append(("vision" if _apple_vision_subject_available() else "birefnet", base, 1.0))
    if prompts and op_is_ready("click"):
        try:
            global _bokeh_sam_predictor
            with _bokeh_sam_lock:
                if _bokeh_sam_predictor is None:
                    _bokeh_sam_predictor = SamPredictor()
                pred = _bokeh_sam_predictor
                if pred.set_image(rgb, image_key=image_key):
                    pts_img = [_focus_xy_in_image(p, rgb, target_hw) for p in prompts]
                    sam = pred.predict(pts_img, [1] * len(pts_img), target_hw)
                    if sam is not None and float(sam.mean()) > 0.002:
                        # A point prompt is precise where it lands: slightly
                        # outvote the salience model when they disagree.
                        candidates.append(("sam_prompted", sam, 1.2))
        except Exception:
            logger.debug("[AIMASK] smart subject: SAM prompt failed", exc_info=True)

    if len(candidates) < 2:
        alpha = candidates[0][1] if candidates else None
        info = {"sources": [c[0] for c in candidates], "agreement": None}
    else:
        alpha, info = fuse_subject_mattes(candidates, prompts)
    info["prompts"] = len(prompts)
    if alpha is None:
        return None, info
    if edge_snap:
        alpha = edge_snap_alpha(alpha, rgb, is_depth=False)
    logger.info(
        "[AIMASK] smart subject: sources=%s prompts=%d agreement=%s",
        info.get("sources"), len(prompts), info.get("agreement"),
    )
    return alpha, info


def segment_subject_instances(
    rgb: np.ndarray,
    target_hw: tuple,
    *,
    edge_snap: bool = True,
) -> list[tuple[int, np.ndarray]]:
    """Return ``[(instance_id, alpha), ...]`` for multi-instance subject picking.

    Uses Apple Vision ``VNGenerateForegroundInstanceMaskRequest`` on macOS 14+,
    falling back to connected components of the BiRefNet foreground matte.
    """
    if "subject" not in _SESSIONS and _apple_vision_subject_available():
        try:
            import apple_vision_masks

            instances = apple_vision_masks.list_subject_instances_vision(rgb, target_hw)
            if instances:
                if edge_snap:
                    return [
                        (iid, edge_snap_alpha(a, rgb, is_depth=False))
                        for iid, a in instances
                    ]
                return instances
        except Exception:
            logger.debug("[AIMASK] Apple Vision multi-instance failed", exc_info=True)

    # Cross-platform fallback: split BiRefNet matte into connected foreground components.
    alpha = segment_subject(rgb, target_hw, edge_snap=edge_snap)
    if alpha is None:
        return []
    import cv2

    bin_m = (alpha > 0.35).astype(np.uint8)
    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    min_area = max(64, int(alpha.size * 0.002))
    out: list[tuple[int, np.ndarray]] = []
    for i in range(1, n_labels):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        comp = np.where(labels == i, alpha, 0.0).astype(np.float32)
        out.append((i, comp))
    return out or [(1, alpha)]


def _focus_xy_in_image(
    focus_xy: tuple[float, float], rgb: np.ndarray, target_hw: tuple
) -> tuple[float, float]:
    """Map a mask-buffer AF point into ``rgb`` (set_image) coordinates."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    sh, sw = int(np.asarray(rgb).shape[0]), int(np.asarray(rgb).shape[1])
    if th < 1 or tw < 1:
        return (float(focus_xy[0]), float(focus_xy[1]))
    return (float(focus_xy[0]) * sw / float(tw), float(focus_xy[1]) * sh / float(th))


def _matte_covers_focus(
    alpha: np.ndarray, focus_xy: tuple[float, float], *, lo: float = 0.20
) -> bool:
    """True if the AF point (mask space) sits on this matte."""
    if alpha is None or alpha.ndim != 2:
        return False
    h, w = alpha.shape[:2]
    if h < 1 or w < 1:
        return False
    fx = int(np.clip(round(float(focus_xy[0])), 0, max(0, w - 1)))
    fy = int(np.clip(round(float(focus_xy[1])), 0, max(0, h - 1)))
    y0, y1 = max(0, fy - 1), min(h, fy + 2)
    x0, x1 = max(0, fx - 1), min(w, fx + 2)
    return float(alpha[y0:y1, x0:x1].mean()) >= lo


def grow_subject_lock(
    alpha: np.ndarray, *, dilate_px: float = 3.0, feather: float = 2.5
) -> np.ndarray:
    """Slightly expand a subject matte so background blur does not eat hair.

    Dilate the hard interior, union with the original soft edge, then feather.
    """
    import cv2

    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    px = max(0, int(round(float(dilate_px))))
    if px <= 0:
        return feather_alpha(a, feather)
    ksize = px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    grown = cv2.dilate((a > 0.35).astype(np.uint8), kernel).astype(np.float32)
    return feather_alpha(np.maximum(a, grown), feather)


def prepare_background_blur_matte(
    rgb: np.ndarray,
    target_hw: tuple,
    focus_xy: Optional[tuple[float, float]] = None,
    *,
    image_key=None,
) -> Optional[np.ndarray]:
    """Foreground matte for one-press background blur (invert + Blur).

    When the camera recorded an AF / SubjectArea point, prefer a SAM click
    there — that is the thing the photographer focused, not the most
    salient blob. If SAM is missing, misses the point, or there is no AF
    hint, fall back to BiRefNet with the same focus bias Smart Object uses.

    ``image_key`` (typically the file path) lets repeated one-press calls
    on the same photo -- e.g. nudging the focus point -- reuse the SAM
    embedding instead of re-running the encoder every time. This keeps its
    own predictor instance rather than sharing MainWindow's Click-tool
    predictor, since this runs on a QThreadPool worker thread and the
    Click-tool instance is read/written from the UI thread.
    """
    global _bokeh_sam_predictor
    alpha = None
    if focus_xy is not None and op_is_ready("click"):
        # set_image (encoder) and predict (decoder) both run under the lock:
        # predict() reads embedding state set_image() just wrote, so a
        # second bokeh call for a different photo must not be able to
        # interleave a set_image() between them on the shared instance. The
        # encoder itself can take hundreds of ms to seconds, so this lock is
        # held for a while -- release_bokeh_sam_predictor() (called from the
        # UI thread) never blocks on it for that reason.
        with _bokeh_sam_lock:
            if _bokeh_sam_predictor is None:
                _bokeh_sam_predictor = SamPredictor()
            pred = _bokeh_sam_predictor
            if pred.set_image(rgb, image_key=image_key):
                src_xy = _focus_xy_in_image(focus_xy, rgb, target_hw)
                cand = pred.predict([src_xy], [1], target_hw)
                if cand is not None and (
                    _matte_covers_focus(cand, focus_xy) or float(cand.mean()) > 0.002
                ):
                    alpha = cand
    if alpha is None and (focus_xy is None or op_is_ready("subject")):
        alpha = segment_subject(rgb, target_hw, focus_xy=focus_xy)
    if alpha is None:
        return None
    return grow_subject_lock(alpha)


def bokeh_model_kind(has_focus: bool) -> str:
    """Which ONNX op Blur background will actually run (for download / ready).

    AF present: SAM click at the focus point when that model is on disk, else
    Smart Object if already downloaded, else download the smaller click model.
    No AF: Smart Object, same as the one-press subject tool.
    """
    if has_focus:
        if op_is_ready("click"):
            return "click"
        if op_is_ready("subject"):
            return "subject"
        return "click"
    return "subject"


def _bias_matte_to_focus(
    alpha: np.ndarray, focus_xy: tuple[float, float]
) -> np.ndarray:
    """Prefer the connected component nearest the AF point."""
    import cv2

    h, w = alpha.shape[:2]
    fx = int(np.clip(round(float(focus_xy[0])), 0, max(0, w - 1)))
    fy = int(np.clip(round(float(focus_xy[1])), 0, max(0, h - 1)))
    bin_m = (alpha > 0.35).astype(np.uint8)
    n_labels, labels, _stats, centroids = cv2.connectedComponentsWithStats(
        bin_m, connectivity=8
    )
    if n_labels <= 2:
        # Background only, or a single blob — nothing to choose between.
        return alpha

    focus_label = int(labels[fy, fx])
    if focus_label == 0:
        best_i, best_d = 1, float("inf")
        for i in range(1, n_labels):
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            d = (cx - fx) * (cx - fx) + (cy - fy) * (cy - fy)
            if d < best_d:
                best_i, best_d = i, d
        focus_label = best_i

    keep = (labels == focus_label).astype(np.float32)
    # Soft suppress other blobs so Add/brush can still recover them; the
    # selected component keeps full strength.
    out = alpha * (0.12 + 0.88 * keep)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def segment_sky(
    rgb: np.ndarray, target_hw: tuple, *, edge_snap: bool = True
) -> Optional[np.ndarray]:
    """One-click sky matte with Guided Filter horizon edge-snap. None if unavailable."""
    alpha = _run_matte_model("sky", rgb, target_hw)
    if alpha is None:
        return None
    if edge_snap:
        alpha = edge_snap_alpha(alpha, rgb, is_depth=False)
    return alpha


# ----------------------------------------------------------------------
# Depth (Depth Anything V2 Small)
# ----------------------------------------------------------------------

# ViT patch size. Both fed dimensions must be a multiple of this or the
# graph silently floors them (its output shape is literally
# "14*floor(height/14)"), which would misalign the depth map against the
# frame it gets resized onto.
_DEPTH_PATCH = 14


def _depth_feed_size(h: int, w: int, longest: int) -> tuple:
    """(feed_h, feed_w): longest side to ``longest``, both multiples of 14."""
    scale = float(longest) / float(max(1, max(h, w)))
    fh = int(round(h * scale / _DEPTH_PATCH)) * _DEPTH_PATCH
    fw = int(round(w * scale / _DEPTH_PATCH)) * _DEPTH_PATCH
    return max(_DEPTH_PATCH, fh), max(_DEPTH_PATCH, fw)


def estimate_depth(
    rgb: np.ndarray, target_hw: tuple, *, edge_snap: bool = True
) -> Optional[np.ndarray]:
    """Near-to-far depth as a mask alpha: 1.0 nearest, 0.0 farthest.

    Supports Depth Anything 3 Small (DA3-SMALL, Apache-2.0, primary) as well as
    Depth Anything V2 Small fallback. Handles both 4D ``[1, 3, H, W]`` and DA3
    5D ``[1, 1, 3, H, W]`` inputs, normalizes linearly to ``[0, 1]`` (inverting
    DA3's distance output so 1.0 is always nearest), and applies a fast
    Guided Filter edge-snap pass for clean Blur Background boundaries.
    """
    session = _get_session("depth")
    if session is None:
        return None
    spec = _MODELS["depth"]
    import cv2

    img = _to_float_rgb(rgb)
    h, w = img.shape[:2]
    fh, fw = _depth_feed_size(h, w, int(spec["input_size"]))
    try:
        resized = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
        normalized = (resized - np.asarray(spec["mean"], dtype=np.float32)) / np.asarray(
            spec["std"], dtype=np.float32
        )
        tensor = np.ascontiguousarray(
            normalized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        )
        inp = session.get_inputs()[0]
        inp_shape = getattr(inp, "shape", ()) or ()
        # DA3 multi-view ONNX exports declare 5D [B, S, 3, H, W] (S=1 single view).
        if len(inp_shape) == 5:
            tensor = tensor[:, np.newaxis, ...]
        outputs = session.run(None, {inp.name: tensor})
    except Exception:
        logger.warning("[AIMASK] depth inference failed", exc_info=True)
        return None
    if not outputs:
        return None

    depth = np.asarray(outputs[0], dtype=np.float32)
    while depth.ndim > 2:
        depth = depth[0]
    if depth.ndim != 2:
        logger.warning("[AIMASK] unexpected depth output shape %s", np.shape(outputs[0]))
        return None

    lo, hi = float(depth.min()), float(depth.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
        return None
    depth = (depth - lo) / (hi - lo)

    # DA3 outputs relative/metric depth (larger = farther); invert to match our
    # 1.0 = nearest, 0.0 = farthest convention when DA3 weights are active.
    if spec.get("invert_primary_depth") and _is_primary_model_active("depth"):
        depth = 1.0 - depth

    th, tw = int(target_hw[0]), int(target_hw[1])
    if depth.shape != (th, tw):
        depth = cv2.resize(depth, (tw, th), interpolation=cv2.INTER_LINEAR)
    depth = np.clip(depth, 0.0, 1.0).astype(np.float32)
    if edge_snap:
        snapped = edge_snap_alpha(depth, rgb, is_depth=True)
        slo, shi = float(snapped.min()), float(snapped.max())
        if np.isfinite(slo) and np.isfinite(shi) and shi - slo > 1e-6:
            depth = np.clip((snapped - slo) / (shi - slo), 0.0, 1.0).astype(np.float32)
    return depth


# ----------------------------------------------------------------------
# MobileSAM click-to-mask
# ----------------------------------------------------------------------


def _sam_resize_longest(rgb: np.ndarray, size: int) -> tuple:
    """SAM's preprocessing: scale longest side to ``size``, pad to square.

    Returns (padded_float_rgb, scale, (new_h, new_w)). The scale and
    unpadded extent are needed later to map click coordinates into the
    model's frame and to crop the decoder's square output back.
    """
    import cv2

    img = _to_float_rgb(rgb)
    h, w = img.shape[:2]
    scale = float(size) / float(max(h, w))
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((size, size, 3), dtype=np.float32)
    padded[:new_h, :new_w] = resized
    return padded, scale, (new_h, new_w)


class SamPredictor:
    """Point-prompted segmentation with a cached per-image embedding.

    ``set_image`` runs the expensive encoder once; ``predict`` runs only
    the small decoder, so each click costs milliseconds. Reusing an
    instance across clicks on the same photo is the entire point -- create
    one when the Click tool is armed and drop it when the image changes.
    """

    def __init__(self) -> None:
        self._embedding: Optional[np.ndarray] = None
        self._high_res_feats_0: Optional[np.ndarray] = None
        self._high_res_feats_1: Optional[np.ndarray] = None
        self._guide_rgb: Optional[np.ndarray] = None
        self._image_key = None
        self._scale = 1.0
        self._unpadded_hw = (0, 0)
        self._source_hw = (0, 0)
        self._encoder_size = 1024

    def set_image(self, rgb: np.ndarray, *, image_key=None) -> bool:
        """Encode ``rgb``. No-op (True) if ``image_key`` matches the cache."""
        key = image_key if image_key is not None else id(rgb)
        if self._embedding is not None and key == self._image_key:
            return True

        session = _get_session("sam_encoder")
        if session is None:
            return False
        spec = _MODELS["sam_encoder"]
        layout, size = _graph_input_layout(session, int(spec["input_size"]))
        try:
            if layout == "hwc":
                import cv2

                src = _to_float_rgb(rgb) * 255.0
                h, w = src.shape[:2]
                scale = float(size) / float(max(h, w))
                nh, nw = int(round(h * scale)), int(round(w * scale))
                resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
                unpadded = (nh, nw)
                feed = np.ascontiguousarray(resized.astype(np.float32))
            else:
                padded, scale, unpadded = _sam_resize_longest(rgb, size)
                normalized = (
                    padded - np.asarray(spec["mean"], dtype=np.float32)
                ) / np.asarray(spec["std"], dtype=np.float32)
                feed = np.ascontiguousarray(
                    normalized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
                )
            outputs = session.run(None, {session.get_inputs()[0].name: feed})
        except Exception:
            logger.warning("[AIMASK] SAM encoder failed", exc_info=True)
            return False
        if not outputs:
            return False

        # SAM 2.1 Hiera-Tiny encoder emits 3 tensors:
        #   [high_res_feats_0 (1,32,256,256), high_res_feats_1 (1,64,128,128), image_embed (1,256,64,64)]
        # (order varies by exporter, so detect by output name or spatial shape).
        # MobileSAM emits a single tensor: [image_embeddings (1,256,64,64)].
        self._high_res_feats_0 = None
        self._high_res_feats_1 = None
        if len(outputs) >= 3:
            out_meta = []
            try:
                out_meta = [o.name for o in session.get_outputs()]
            except Exception:
                out_meta = []
            emb = None
            hr0 = None
            hr1 = None
            for idx_o, arr_o in enumerate(outputs):
                a = np.asarray(arr_o, dtype=np.float32)
                nm = out_meta[idx_o].lower() if idx_o < len(out_meta) else ""
                if "embed" in nm or (a.ndim == 4 and a.shape[2] == 64):
                    emb = a
                elif "0" in nm or (a.ndim == 4 and a.shape[2] == 256):
                    hr0 = a
                elif "1" in nm or (a.ndim == 4 and a.shape[2] == 128):
                    hr1 = a
            self._embedding = emb if emb is not None else np.asarray(outputs[-1], dtype=np.float32)
            self._high_res_feats_0 = hr0
            self._high_res_feats_1 = hr1
        else:
            self._embedding = np.asarray(outputs[0], dtype=np.float32)

        self._guide_rgb = _to_float_rgb(rgb)
        self._image_key = key
        self._scale = scale
        self._unpadded_hw = unpadded
        self._encoder_size = size
        self._source_hw = (int(np.asarray(rgb).shape[0]), int(np.asarray(rgb).shape[1]))
        return True

    def is_ready(self) -> bool:
        return self._embedding is not None

    def reset(self) -> None:
        self._embedding = None
        self._high_res_feats_0 = None
        self._high_res_feats_1 = None
        self._guide_rgb = None
        self._image_key = None

    def predict(
        self,
        points: Sequence[Sequence[float]],
        labels: Sequence[int],
        target_hw: tuple,
        *,
        edge_snap: bool = True,
    ) -> Optional[np.ndarray]:
        """Decode a mask from positive (label=1) and negative (label=0) clicks.

        ``points`` are (x, y) in the *source* image coordinate space passed to
        ``set_image``; ``labels`` are 1 for include, 0 for exclude. Supports
        both SAM 2.1 Hiera-Tiny and MobileSAM ONNX decoders seamlessly.
        """
        if self._embedding is None or not len(points):
            return None
        session = _get_session("sam_decoder")
        if session is None:
            return None

        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2) * self._scale
        lbls = np.asarray(labels, dtype=np.float32).reshape(-1)
        declared = {i.name for i in session.get_inputs()}
        is_sam2 = "high_res_feats_0" in declared or "image_embed" in declared

        if not is_sam2:
            # MobileSAM / SAM 1 exported decoder expects a trailing padding point
            # when no box prompt is supplied (coord 0,0 with label -1).
            pts = np.concatenate([pts, np.zeros((1, 2), np.float32)], axis=0)
            lbls = np.concatenate([lbls, np.array([-1.0], np.float32)], axis=0)

        src_h, src_w = self._source_hw
        feeds = {
            "image_embeddings": self._embedding,
            "image_embed": self._embedding,
            "point_coords": pts[np.newaxis, ...].astype(np.float32),
            "point_labels": lbls[np.newaxis, ...].astype(np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros(1, dtype=np.float32),
            "orig_im_size": np.array([src_h, src_w], dtype=np.float32),
        }
        if self._high_res_feats_0 is not None:
            feeds["high_res_feats_0"] = self._high_res_feats_0
        if self._high_res_feats_1 is not None:
            feeds["high_res_feats_1"] = self._high_res_feats_1

        feeds = {k: v for k, v in feeds.items() if k in declared}
        missing = declared - set(feeds)
        if missing:
            logger.warning("[AIMASK] SAM decoder wants unknown inputs: %s", sorted(missing))
            return None

        try:
            outputs = session.run(None, feeds)
        except Exception:
            logger.warning("[AIMASK] SAM decoder failed", exc_info=True)
            return None
        if not outputs:
            return None

        masks = np.asarray(outputs[0], dtype=np.float32)
        best = 0
        if masks.ndim == 4 and masks.shape[1] > 1:
            iou = None
            for extra in outputs[1:]:
                cand = np.asarray(extra, dtype=np.float32).reshape(-1)
                if cand.size == masks.shape[1]:
                    iou = cand
                    break
            best = int(np.argmax(iou)) if iou is not None else 0
            masks = masks[:, best : best + 1]

        # The bundled MobileSAM decoder's ``masks`` output is upsampled with a
        # portrait bug: padding on the short side is left in, so the matte is
        # shifted and squashed. ``low_res_masks`` is the decoder field before
        # that resize, and cropping it ourselves lands on the click.
        low_res = self._low_res_mask_from_outputs(session, outputs, best)
        if low_res is not None:
            alpha = self._alpha_from_sam_low_res(low_res, target_hw)
        else:
            masks = (masks > 0.0).astype(np.float32)
            alpha = _to_alpha(masks, target_hw)
            if "orig_im_size" not in feeds:
                alpha = self._crop_padding(alpha, target_hw)
        if edge_snap and self._guide_rgb is not None:
            alpha = edge_snap_alpha(alpha, self._guide_rgb, is_depth=False)
        return alpha

    def _low_res_mask_from_outputs(self, session, outputs, best_index: int):
        """Return the decoder's 256x256 logit mask, or None if it was not emitted."""
        names = []
        try:
            names = [str(o.name) for o in session.get_outputs()]
        except Exception:
            names = []
        chosen = None
        for idx, arr in enumerate(outputs):
            name = names[idx].lower() if idx < len(names) else ""
            cand = np.asarray(arr, dtype=np.float32)
            if cand.ndim < 2 or cand.shape[-2:] != (256, 256):
                continue
            if "low_res" in name or (idx > 0 and "iou" not in name):
                chosen = cand
                break
        if chosen is None:
            return None
        while chosen.ndim > 3:
            chosen = chosen[0]
        if chosen.ndim == 3 and chosen.shape[0] > 1:
            slot = int(best_index) if 0 <= int(best_index) < chosen.shape[0] else 0
            chosen = chosen[slot]
        elif chosen.ndim == 3:
            chosen = chosen[0]
        return chosen

    def _alpha_from_sam_low_res(self, low_res: np.ndarray, target_hw: tuple) -> np.ndarray:
        """Upsample SAM logits in the padded encoder square, then crop to the photo."""
        import cv2

        size = int(self._encoder_size) or 1024
        up = cv2.resize(
            np.asarray(low_res, dtype=np.float32),
            (size, size),
            interpolation=cv2.INTER_LINEAR,
        )
        new_h, new_w = self._unpadded_hw
        if new_h and new_w:
            up = up[: max(1, min(size, int(new_h))), : max(1, min(size, int(new_w)))]
        th, tw = int(target_hw[0]), int(target_hw[1])
        if up.shape != (th, tw):
            up = cv2.resize(up, (tw, th), interpolation=cv2.INTER_LINEAR)
        return (up > 0.0).astype(np.float32)

    def _crop_padding(self, alpha: np.ndarray, target_hw: tuple) -> np.ndarray:
        import cv2

        size = float(self._encoder_size)
        new_h, new_w = self._unpadded_hw
        if not new_h or not new_w:
            return alpha
        h, w = alpha.shape[:2]
        cy = max(1, int(round(h * (new_h / size))))
        cx = max(1, int(round(w * (new_w / size))))
        cropped = alpha[:cy, :cx]
        th, tw = int(target_hw[0]), int(target_hw[1])
        return np.clip(
            cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_LINEAR), 0.0, 1.0
        ).astype(np.float32)


# ----------------------------------------------------------------------
# Mask post-processing shared by all three
# ----------------------------------------------------------------------


def prepare_stored_depth(depth: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Fit a depth map the camera stored to the photo's edges.

    Same finish as ``estimate_depth``, so either can feed the depth tools.
    """
    snapped = edge_snap_alpha(depth, rgb, is_depth=True)
    lo, hi = float(snapped.min()), float(snapped.max())
    if not (np.isfinite(lo) and np.isfinite(hi) and hi - lo > 1e-6):
        return depth
    return np.clip((snapped - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def edge_snap_alpha(
    alpha: np.ndarray,
    rgb: Optional[np.ndarray],
    *,
    is_depth: bool = False,
    radius: Optional[int] = None,
    eps: Optional[float] = None,
) -> np.ndarray:
    """Zero-MB Guided Filter edge-snap post-pass (~5 ms, pure OpenCV).

    Snaps upsampled low-resolution ONNX masks (320 / 518 / 1024 px) onto the
    full-resolution RAW luminance edges — dramatically improving hair, horizon,
    and foliage transitions across Subject, Sky, SAM, and Depth masks.

    Automatically returns ``alpha`` unchanged when disabled via
    ``RAWVIEWER_AI_MASK_EDGE_SNAP=0`` or when the guide image is flat/synthetic.
    """
    if alpha is None or rgb is None:
        return alpha
    if os.environ.get("RAWVIEWER_AI_MASK_EDGE_SNAP", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return alpha

    import cv2

    p = _fast_clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    h, w = p.shape[:2]
    if h < 48 or w < 48:
        return p

    img = _to_float_rgb(rgb)
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    prep = None
    try:
        from rust_mask_kernels import guided_prep

        prep = guided_prep(np.ascontiguousarray(img, dtype=np.float32), p)
    except Exception:
        prep = None
    if prep is not None:
        guide = prep[0]
    else:
        guide = (
            np.float32(0.299) * img[:, :, 0]
            + np.float32(0.587) * img[:, :, 1]
            + np.float32(0.114) * img[:, :, 2]
        ).astype(np.float32)

    # Skip uniform / synthetic flat guides where no luminance edge exists.
    if float(guide.std()) < 1e-3:
        return p

    if radius is None:
        frac = 0.008 if is_depth else 0.005
        r = max(3, min(14 if is_depth else 10, int(round(min(h, w) * frac))))
    else:
        r = max(1, int(radius))
    if eps is None:
        e = 1e-3 if is_depth else 2e-4
    else:
        e = float(eps)

    ksize = (2 * r + 1, 2 * r + 1)
    q = None
    if prep is not None:
        # Same maths with the element-wise steps fused in Rust; OpenCV keeps
        # the box filters.
        try:
            from rust_mask_kernels import guided_coef, guided_final

            _g, ip, ii, pp = prep
            means = [cv2.boxFilter(x, cv2.CV_32F, ksize) for x in (guide, p, ip, ii, pp)]
            coef = guided_coef(*means, e)
            if coef is not None:
                a, b, blend = coef
                mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
                mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
                q = guided_final(mean_a, mean_b, guide, blend, p)
        except Exception:
            q = None
    if q is None:
        mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
        mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
        mean_Ip = cv2.boxFilter(guide * p, cv2.CV_32F, ksize)
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
        var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
        mean_pp = cv2.boxFilter(p * p, cv2.CV_32F, ksize)
        var_p = np.maximum(mean_pp - mean_p * mean_p, 0.0)

        a = cov_Ip / (var_I + np.float32(e))
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
        q_raw = np.clip(mean_a * guide + mean_b, 0.0, 1.0).astype(np.float32)

        # R^2 correlation gate: only snap where the mask transition correlates with
        # a real luminance edge in the guide photo (avoids turning uncorrelated
        # regions or noise into box-filter mush).
        r2 = np.clip((a * a * var_I) / (var_p + np.float32(1e-5)), 0.0, 1.0)
        blend = np.clip(r2 * np.float32(1.5), 0.0, 1.0)
        q = (blend * q_raw + (np.float32(1.0) - blend) * p).astype(np.float32)

    if not is_depth:
        # Preserve pure interior (1.0) and pure exterior (0.0) away from the
        # transition band so guided refinement never fogs solid fills.
        near_edge = cv2.dilate(
            ((p > 0.02) & (p < 0.98)).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
        ) > 0
        if not np.any(near_edge):
            hard = (p > 0.5).astype(np.uint8)
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            near_edge = (cv2.dilate(hard, k3) != cv2.erode(hard, k3))
        q = np.where(near_edge, q, p).astype(np.float32)
    return q


def feather_alpha(alpha: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian-soften a mask edge. radius <= 0 returns the input."""
    if radius <= 0:
        return alpha
    import cv2

    k = int(radius) * 2 + 1
    return np.clip(
        cv2.GaussianBlur(alpha, (k, k), radius), 0.0, 1.0
    ).astype(np.float32)


def binarize_alpha(alpha: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Hard-threshold a matte.

    This used to say "useful for SAM output" and no caller ever acted on
    it, which is precisely how SAM's masks shipped as sigmoid mush. SAM
    now thresholds its own logits inside SamPredictor.predict, where the
    scale the threshold applies to is actually known -- see the note
    there. This stays as a general utility for hardening a soft matte.
    """
    return (alpha >= threshold).astype(np.float32)
