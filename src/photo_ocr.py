"""Text in photos (signs, menus, documents, jerseys) for Smart Search.

On-device only:
* macOS: Apple Vision ``VNRecognizeTextRequest`` (accurate level, language
  correction on, automatic language detection: Latin scripts plus Chinese,
  Japanese, Korean, ...).
* Windows: ``Windows.Media.Ocr`` through pywinrt (user-profile languages).
  Written to the documented API; not run on Windows yet.
* Elsewhere: unavailable (returns None).

The text is stored per file in the Smart Search index and matched by
``SemanticImageIndex.search_text`` together with the image embedding, so a
query like "pharmacy", "exit" or "營業時間" finds photos that show those
words even when the picture itself looks like something else.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import unicodedata
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_OCR_MAX_EDGE = 2048  # long edge fed to the recogniser; small text needs pixels
_MIN_CONFIDENCE = 0.35
_lock = threading.Lock()
_mac_state: dict = {}


def ocr_enabled() -> bool:
    """On by default on macOS. Windows OCR is written but not yet verified on
    Windows, so it runs only with RAWVIEWER_SEARCH_OCR=1 for now."""
    v = os.environ.get("RAWVIEWER_SEARCH_OCR", "").strip().lower()
    if v in ("0", "false", "off", "no"):
        return False
    if sys.platform == "win32" and v not in ("1", "true", "on", "yes"):
        return False
    return is_available()


def is_available() -> bool:
    if sys.platform == "darwin":
        return _mac_load()
    if sys.platform == "win32":
        return _win_available()
    return False


# ---------------------------------------------------------------------------
# macOS: Vision
# ---------------------------------------------------------------------------

def _mac_load() -> bool:
    if "ok" in _mac_state:
        return _mac_state["ok"]
    with _lock:
        if "ok" in _mac_state:
            return _mac_state["ok"]
        ok = False
        try:
            import objc
            from Foundation import NSBundle, NSData

            b = NSBundle.bundleWithPath_("/System/Library/Frameworks/Vision.framework")
            if b is not None and b.load():
                _mac_state["req"] = objc.lookUpClass("VNRecognizeTextRequest")
                _mac_state["handler"] = objc.lookUpClass("VNImageRequestHandler")
                _mac_state["NSData"] = NSData
                ok = True
        except Exception as exc:
            logger.debug("[OCR] Vision text recognition unavailable: %s", exc)
        _mac_state["ok"] = ok
        return ok


def _prep_rgb(rgb: np.ndarray) -> Optional[np.ndarray]:
    import cv2

    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3:
        return None
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = (np.clip(a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 1.0), 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w = a.shape[:2]
    m = max(h, w)
    if m > _OCR_MAX_EDGE:
        s = _OCR_MAX_EDGE / float(m)
        a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(a)


def _mac_recognize(rgb: np.ndarray) -> Optional[str]:
    if not _mac_load():
        return None
    import objc

    # Called thousands of times from an indexing thread: drain the Vision /
    # Foundation objects each call instead of letting them pile up.
    with objc.autorelease_pool():
        return _mac_recognize_inner(rgb)


def _mac_recognize_inner(rgb: np.ndarray) -> Optional[str]:
    import io

    from PIL import Image

    from apple_vision_masks import _objc_ret

    a = _prep_rgb(rgb)
    if a is None:
        return None
    buf = io.BytesIO()
    Image.fromarray(a, mode="RGB").save(buf, format="JPEG", quality=92)
    jpg = buf.getvalue()
    data = _mac_state["NSData"].dataWithBytes_length_(jpg, len(jpg))
    handler = _mac_state["handler"].alloc().initWithData_options_(data, None)
    req = _mac_state["req"].alloc().init()
    try:
        req.setRecognitionLevel_(0)  # VNRequestTextRecognitionLevelAccurate
        req.setUsesLanguageCorrection_(True)
        if hasattr(req, "setAutomaticallyDetectsLanguage_"):
            req.setAutomaticallyDetectsLanguage_(True)
        req.setMinimumTextHeight_(0.012)
    except Exception:
        pass
    ok = _objc_ret(handler.performRequests_error_([req], None))
    if not ok:
        return None
    lines: List[str] = []
    for obs in req.results() or []:
        try:
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            c = cands[0]
            if float(c.confidence()) < _MIN_CONFIDENCE:
                continue
            s = str(c.string()).strip()
            if s:
                lines.append(s)
        except Exception:
            continue
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Windows: Windows.Media.Ocr (pywinrt)
# ---------------------------------------------------------------------------

def _win_available() -> bool:
    try:
        import winrt.windows.media.ocr  # noqa: F401

        return True
    except Exception:
        return False


def _win_recognize(rgb: np.ndarray) -> Optional[str]:  # pragma: no cover - Windows only
    import asyncio

    a = _prep_rgb(rgb)
    if a is None:
        return None
    try:
        from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.security.cryptography import CryptographicBuffer
    except Exception:
        return None
    h, w = a.shape[:2]
    bgra = np.dstack([a[..., 2], a[..., 1], a[..., 0], np.full((h, w), 255, np.uint8)])
    buf = CryptographicBuffer.create_from_byte_array(bgra.tobytes())
    bmp = SoftwareBitmap.create_copy_from_buffer(buf, BitmapPixelFormat.BGRA8, w, h, BitmapAlphaMode.PREMULTIPLIED)
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        return None

    async def _run():
        return await engine.recognize_async(bmp)

    try:
        result = asyncio.run(_run())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(_run())
        finally:
            loop.close()
    return "\n".join(str(line.text) for line in result.lines) if result is not None else None


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------

def recognize_text(rgb: np.ndarray) -> Optional[str]:
    """Text found in an RGB image ('' when none, None when OCR is unavailable)."""
    try:
        if sys.platform == "darwin":
            return _mac_recognize(rgb)
        if sys.platform == "win32":
            return _win_recognize(rgb)
    except Exception:
        logger.debug("[OCR] recognition failed", exc_info=True)
    return None


def load_image_for_ocr(path: str) -> Optional[np.ndarray]:
    """A ~2k px upright picture of ``path``: the RAW's embedded preview, or
    the decoded raster."""
    try:
        from common_image_loader import is_raw_file, load_raw_preview_array

        if is_raw_file(path):
            return load_raw_preview_array(path, max_size=_OCR_MAX_EDGE)
    except Exception:
        pass
    try:
        from PIL import Image, ImageOps

        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except Exception:
            pass
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((_OCR_MAX_EDGE, _OCR_MAX_EDGE))
            return np.asarray(im.convert("RGB"))
    except Exception:
        return None


def recognize_text_in_file(path: str) -> Optional[str]:
    img = load_image_for_ocr(path)
    if img is None:
        return None
    return recognize_text(img)


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

# Words that say nothing about what is written in a photo. Without this,
# "dog on the beach" would match any sign containing "on" and "the".
_STOPWORDS = frozenset(
    """a an and are as at be by for from in into is it of on or the to with
    near next photo photos picture pictures image images shot shots show showing
    der die das und mit le la les des du de et un une el los las y con il lo
    gli e di da""".split()
)


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    return re.sub(r"\s+", " ", s).strip()


def query_terms(query: str) -> List[str]:
    """Content words of a query: stopwords and 1-letter words dropped; a CJK
    run (no spaces between words) is kept whole and matched as a substring."""
    q = normalize_text(query)
    out: List[str] = []
    for tok in re.findall(r"\w+", q):
        if _CJK.search(tok):
            out.append(tok)
        elif len(tok) >= 2 and tok not in _STOPWORDS:
            out.append(tok)
    return out


def _term_in(term: str, text: str) -> bool:
    if _CJK.search(term):
        return term in text
    # Whole word, allowing a plural on either side ("sign" ~ "signs").
    stem = term[:-1] if len(term) > 3 and term.endswith("s") else term
    return re.search(r"(?<!\w)" + re.escape(stem) + r"(?:s|es)?(?!\w)", text) is not None


def text_match_score(query: str, text: str) -> float:
    """0..1: the share of the query's content words found in ``text``.
    1.0 means every one is there (or the whole phrase is)."""
    return terms_match_score(query_terms(query), text)


def terms_match_score(terms: List[str], text: str) -> float:
    """Score a row with query terms prepared once for the whole search."""
    if not terms or not text:
        return 0.0
    t = normalize_text(text)
    hit = sum(1 for term in terms if _term_in(term, t))
    return hit / float(len(terms))


def is_non_latin_query(query: str) -> bool:
    """True when most letters are outside the Latin script (Chinese, Japanese,
    Korean, Cyrillic, Arabic, Thai, ...). MobileCLIP's text encoder cannot
    read those, so such queries are answered from words alone. Latin-script
    queries keep the image embedding even when they look foreign ("la
    sagrada familia", "pizza margherita"): guessing the language of a short
    query is unreliable, and the embedding still copes with many loanwords.
    """
    letters = [ch for ch in (query or "") if ch.isalpha()]
    if not letters:
        return False
    non_latin = sum(1 for ch in letters if ord(ch) > 0x24F)
    return non_latin / len(letters) > 0.3
