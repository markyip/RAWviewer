"""SigLIP 2 (multilingual) image/text embeddings for Smart Search.

An alternative to MobileCLIP for libraries searched in more than one
language: SigLIP 2's text encoder (Gemma tokenizer, 256k vocabulary) was
trained on multilingual captions, so "海灘上的狗", "perro en la playa" and
"dog on the beach" land near the same photos. Chosen in Settings -> AI &
Models -> Search model; switching re-embeds the library in the background
(the index keys rows on MODEL_ID).

Model: google/siglip2-base-patch16-224 (Apache-2.0), ONNX export from
onnx-community/siglip2-base-patch16-224-ONNX: vision fp16 (186 MB) + text
int8 (283 MB). Files live in ~/.rawviewer_cache/siglip2_onnx.

The tokenizer is implemented here (BPE with byte fallback over
tokenizer.json, as HF ``tokenizers`` does for this file) so no extra package
is needed; testplan/auto/t_siglip2_search.py checks it against reference ids.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

HUB_REPO_ID = "onnx-community/siglip2-base-patch16-224-ONNX"
# Pinned Hub revision + SHA-256 of each file (downloads are verified).
HUB_REVISION = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
FILES = {
    "vision_model_fp16.onnx": "onnx/vision_model_fp16.onnx",
    "text_model_int8.onnx": "onnx/text_model_int8.onnx",
    "tokenizer.json": "tokenizer.json",
}
EXPECTED_BYTES = {
    "vision_model_fp16.onnx": 186039516,
    "text_model_int8.onnx": 283438275,
    "tokenizer.json": 34363039,
}
SHA256 = {
    "vision_model_fp16.onnx": "a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95",
    "text_model_int8.onnx": "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
    "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
}


def _file_complete(path: str) -> bool:
    """On disk at the pinned size (the fp16 text model has no pin: >4 KB)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    want = EXPECTED_BYTES.get(os.path.basename(path))
    return size == want if want else size > 4096


def _sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
IMAGE_SIZE = 224
TEXT_LEN = 64
PAD_ID, EOS_ID = 0, 1


def default_model_dir() -> str:
    env = os.environ.get("RAWVIEWER_SIGLIP2_MODEL_DIR", "").strip()
    if env:
        return env
    return os.path.expanduser("~/.rawviewer_cache/siglip2_onnx")


# ---------------------------------------------------------------------------
# Tokenizer (Gemma BPE, byte fallback, lowercased as SigLIP 2 was trained)
# ---------------------------------------------------------------------------

class GemmaBPETokenizer:
    def __init__(self, tokenizer_json: str):
        with open(tokenizer_json, encoding="utf-8") as fh:
            spec = json.load(fh)
        model = spec["model"]
        self.vocab: Dict[str, int] = model["vocab"]
        ranks: Dict[tuple, int] = {}
        for i, m in enumerate(model.get("merges") or []):
            a, b = (m.split(" ", 1) if isinstance(m, str) else m)
            ranks[(a, b)] = i
        self.ranks = ranks
        self.unk_id = self.vocab.get(model.get("unk_token") or "<unk>", 3)
        self._cache: Dict[str, List[int]] = {}

    def _bpe(self, text: str) -> List[int]:
        symbols: List[str] = []
        for ch in text:
            if ch in self.vocab:
                symbols.append(ch)
            else:
                symbols.extend(f"<0x{b:02X}>" for b in ch.encode("utf-8"))
        # Byte-fallback tokens never merge (their merges are not in the list).
        while len(symbols) > 1:
            best, best_i = None, -1
            for i in range(len(symbols) - 1):
                r = self.ranks.get((symbols[i], symbols[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            symbols[best_i : best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
        return [self.vocab.get(s, self.unk_id) for s in symbols]

    def encode(self, text: str) -> List[int]:
        """Token ids (no padding), EOS appended; text lowercased, spaces -> '▁'."""
        key = text
        hit = self._cache.get(key)
        if hit is not None:
            return list(hit)
        t = (text or "").lower().replace(" ", "\u2581")
        ids = self._bpe(t) + [EOS_ID]
        if len(self._cache) < 4096:
            self._cache[key] = ids
        return list(ids)

    def encode_padded(self, text: str, length: int = TEXT_LEN) -> np.ndarray:
        ids = self.encode(text)[:length]
        if ids[-1] != EOS_ID:
            ids[-1] = EOS_ID
        return np.asarray(ids + [PAD_ID] * (length - len(ids)), dtype=np.int64)


# ---------------------------------------------------------------------------
# Backend (same interface as MobileCLIPONNXBackend)
# ---------------------------------------------------------------------------

class SigLIP2ONNXBackend:
    MODEL_ID = "siglip2-onnx-base-p16-224"
    MULTILINGUAL = True
    # Cosine threshold for "this photo matches": SigLIP's cosines are lower
    # than CLIP's (sigmoid loss). Measured on a 148-photo sample with 14 query
    # sets in English/Chinese/Spanish/Japanese: at 0.07 no en/zh/ja query
    # comes back empty (es: 1 of 14) and hit counts are similar per language;
    # 0.085 (MobileCLIP-equivalent for English) emptied 2-5 non-English ones.
    MIN_SCORE = 0.07
    # OCR / place-name boost per matched word fraction, in this model's units
    # (MobileCLIP uses 0.1 on scores around 0.20-0.35).
    WORD_BOOST = 0.04
    SUPPORTS_HUB_DOWNLOAD = True
    DOWNLOAD_MB = 470

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or default_model_dir()
        self.image_model_path = os.path.join(self.model_dir, "vision_model_fp16.onnx")
        # The fp16 text encoder (+280 MB, measured barely better) is a manual
        # opt-in: used only when RAWVIEWER_SIGLIP2_TEXT_FP16=1 AND the file is
        # already there; the app only downloads the int8 one.
        self.text_model_path = os.path.join(self.model_dir, "text_model_int8.onnx")
        fp16 = os.path.join(self.model_dir, "text_model_fp16.onnx")
        if os.environ.get("RAWVIEWER_SIGLIP2_TEXT_FP16") == "1" and os.path.isfile(fp16):
            self.text_model_path = fp16
        self.tokenizer_path = os.path.join(self.model_dir, "tokenizer.json")
        self._image_session = None
        self._text_session = None
        self._tokenizer: Optional[GemmaBPETokenizer] = None
        self._lock = threading.Lock()

    # -- availability / download -----------------------------------------
    def availability_error(self) -> str:
        import ai_runtime

        # Called from the UI: do not wait for the CUDA check.
        if not ai_runtime.check_running():
            try:
                ai_runtime.import_onnxruntime()
            except Exception as exc:
                return f"onnxruntime unavailable: {exc}"
        for p in (self.image_model_path, self.text_model_path, self.tokenizer_path):
            if not _file_complete(p):
                return f"Missing SigLIP 2 file: {os.path.basename(p)} (Settings → AI & Models → Search model)"
        return ""

    def available(self) -> bool:
        return self.availability_error() == ""

    def download_assets(self, progress_callback: Optional[Callable[..., None]] = None) -> str:
        """Fetch the three files from the Hugging Face Hub (pinned, SHA-256 checked).

        Progress is reported in bytes across all files (0-100).
        """
        import ssl
        import urllib.request

        from ssl_certs import configure_ssl_certificates

        configure_ssl_certificates()
        ctx = ssl.create_default_context()
        try:
            import certifi

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            pass

        def report(pct: int) -> None:
            if progress_callback:
                try:
                    progress_callback(max(0, min(100, int(pct))))
                except Exception:
                    pass

        os.makedirs(self.model_dir, exist_ok=True)
        # A file of the pinned size is trusted (hashing 470 MB on every
        # start is too slow); anything else -- truncated, replaced -- is
        # fetched again and SHA-256 checked.
        todo = [n for n in FILES if not _file_complete(os.path.join(self.model_dir, n))]
        total = sum(EXPECTED_BYTES[n] for n in todo) or 1
        done = 0
        report(0)
        for name in todo:
            dst = os.path.join(self.model_dir, name)
            tmp = dst + ".part"
            url = f"https://huggingface.co/{HUB_REPO_ID}/resolve/{HUB_REVISION}/{FILES[name]}"
            req = urllib.request.Request(url, headers={"User-Agent": "RAWviewer"})
            last = -1
            try:
                with urllib.request.urlopen(req, timeout=120, context=ctx) as resp, open(tmp, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        pct = int(100 * done / total)
                        if pct != last:
                            last = pct
                            report(min(pct, 99))
            except BaseException:
                # Network error / cancel: no partial file left behind.
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            got = _sha256(tmp)
            if got != SHA256[name]:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise RuntimeError(f"SigLIP 2 download corrupted: {name} sha256 {got[:12]}… != pinned")
            os.replace(tmp, dst)
        report(100)
        return self.model_dir

    # -- sessions -----------------------------------------------------------
    def _ensure_sessions(self):
        if self._image_session is not None and self._text_session is not None:
            return
        with self._lock:
            if self._image_session is not None and self._text_session is not None:
                return
            err = self.availability_error()
            if err:
                raise RuntimeError(err)
            from ai_runtime import create_session, import_onnxruntime

            ort = import_onnxruntime()

            from semantic_search import _ort_get_available_providers, resolve_onnx_execution_providers

            providers = resolve_onnx_execution_providers(_ort_get_available_providers(ort))
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self._image_session = create_session(self.image_model_path, opts, providers)
            self._text_session = create_session(self.text_model_path, opts, providers)
            logger.info("[SemanticSearch] SigLIP 2 ONNX loaded (providers=%s)", providers)

    def _require_sessions(self):
        self._ensure_sessions()
        return self._image_session, self._text_session

    def release_gpu_sessions(self) -> None:
        with self._lock:
            self._image_session = None
            self._text_session = None

    def _tok(self) -> GemmaBPETokenizer:
        if self._tokenizer is None:
            with self._lock:  # 34 MB JSON: load it once, not per thread
                if self._tokenizer is None:
                    self._tokenizer = GemmaBPETokenizer(self.tokenizer_path)
        return self._tokenizer

    # -- encoders -------------------------------------------------------------
    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    @staticmethod
    def _pick_embedding(session, outputs) -> np.ndarray:
        """The pooled embedding: the 2-D output (batch, dim)."""
        for meta, out in zip(session.get_outputs(), outputs):
            arr = np.asarray(out)
            if arr.ndim == 2 and "pool" in meta.name.lower():
                return arr
        for out in outputs:
            arr = np.asarray(out)
            if arr.ndim == 2:
                return arr
        return np.asarray(outputs[-1])

    def encode_text(self, text: str) -> np.ndarray:
        _, sess = self._require_sessions()
        ids = self._tok().encode_padded(text)[np.newaxis, :]
        feeds = {}
        for inp in sess.get_inputs():
            if "mask" in inp.name:
                feeds[inp.name] = np.ones_like(ids)
            else:
                feeds[inp.name] = ids
        out = sess.run(None, feeds)
        return self._normalize(self._pick_embedding(sess, out)[0])

    def _prep(self, file_path: str) -> np.ndarray:
        from PIL import Image

        from semantic_search import _load_index_source_image, _maybe_persist_index_thumbnail

        im = _load_index_source_image(file_path, max_size=1024, qt_decode=False)
        _maybe_persist_index_thumbnail(file_path, im)
        im = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return np.transpose(x, (2, 0, 1))

    def _run_images(self, chw: List[np.ndarray]) -> List[np.ndarray]:
        sess, _ = self._require_sessions()
        inp = sess.get_inputs()[0]
        dtype = np.float16 if "float16" in (inp.type or "") else np.float32
        batch = np.stack(chw, axis=0).astype(dtype)
        out = sess.run(None, {inp.name: batch})
        emb = self._pick_embedding(sess, out).astype(np.float32)
        return [self._normalize(emb[i]) for i in range(emb.shape[0])]

    def encode_image(self, file_path: str) -> np.ndarray:
        return self._run_images([self._prep(file_path)])[0]

    def encode_images(self, file_paths: Sequence[str]) -> List[np.ndarray]:
        paths = [p for p in (file_paths or []) if p]
        if not paths:
            return []
        try:
            from semantic_search import _get_shared_index_executor, semantic_encode_prep_workers

            workers = semantic_encode_prep_workers(paths[0])
            if len(paths) > 1 and workers > 1:
                chw = list(_get_shared_index_executor().map(self._prep, paths))
            else:
                chw = [self._prep(p) for p in paths]
        except Exception:
            chw = [self._prep(p) for p in paths]
        return self._run_images(chw)


def search_model_choice() -> str:
    """'siglip2' or 'mobileclip' (default), from Settings via the environment."""
    v = os.environ.get("RAWVIEWER_SEARCH_MODEL", "").strip().lower()
    return "siglip2" if v in ("siglip2", "siglip", "multilingual") else "mobileclip"
