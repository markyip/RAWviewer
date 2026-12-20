"""Duplicate detection across folders: identical files, visually identical
images, and near-duplicates.

Three tiers, each reported as its own kind of group:

``identical``  same bytes (file size, then SHA-256). The usual cause: the same
               card ingested twice, or a folder copied to a second drive.
``visual``     same picture, different file: a re-saved or resized JPEG, an
               export, a RAW and a JPEG of the same frame in different folders.
               64-bit DCT perceptual hash of a small thumbnail, Hamming
               distance <= ``max_hamming``.
``similar``    near-duplicates (bursts, re-takes): cosine similarity of the
               MobileCLIP image embeddings the Smart Search index already
               stores. Only for files that are indexed; costs nothing extra.

The finder only reports. It never deletes, moves or renames anything.

A RAW and its same-name JPEG in the same folder are a RAW+JPEG pair by
design and are not reported (``exclude_raw_jpeg_pairs``).
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

KIND_IDENTICAL = "identical"
KIND_VISUAL = "visual"
KIND_SIMILAR = "similar"
KIND_LABELS = {
    KIND_IDENTICAL: "Identical files",
    KIND_VISUAL: "Same picture, different file",
    KIND_SIMILAR: "Near-duplicates (similar shots)",
}

DEFAULT_MAX_HAMMING = 6  # of 64 bits; re-saved/resized JPEGs measure 0-4
DEFAULT_SIMILAR_COSINE = 0.95


def similar_cosine_for_model(model_name: str) -> float:
    """The near-duplicate cut for the index's embedding model.

    SigLIP 2's image-image cosines run higher than MobileCLIP's (median
    unrelated pair 0.61 vs 0.26 on a 148-photo sample); 0.97 sits at the same
    percentile of all pairs as MobileCLIP's 0.95.
    """
    return 0.97 if (model_name or "").startswith("siglip2-") else DEFAULT_SIMILAR_COSINE
# Mean |difference| of 64x64 normalised luma: re-saves/resizes/exports of one
# frame measure <= 0.012, burst neighbours ~0.09. Hash matches above this are
# near-duplicates, not the same picture.
SAME_PICTURE_MAX_MAD = 0.04

ProgressCb = Optional[Callable[[str, int, int], None]]
CancelCb = Optional[Callable[[], bool]]


@dataclass
class DuplicateGroup:
    kind: str
    paths: List[str]
    # identical: 1.0; visual: 1 - hamming/64 (closest pair); similar: cosine
    score: float = 1.0
    bytes_reclaimable: int = 0  # sum of sizes minus the largest file
    extra: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# File listing
# ---------------------------------------------------------------------------

def list_image_files(folders: Iterable[str], recursive: bool = True) -> List[str]:
    """Supported photo files under ``folders`` (RAW + standard images)."""
    from raw_file_extensions import RAW_FILE_EXTENSIONS, STANDARD_IMAGE_EXTENSIONS

    exts = {f".{e}" for e in (RAW_FILE_EXTENSIONS | STANDARD_IMAGE_EXTENSIONS)}
    seen: set = set()
    out: List[str] = []
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        walker = os.walk(folder) if recursive else [(folder, [], os.listdir(folder))]
        for root, dirs, files in walker:
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if name.startswith("."):
                    continue
                if os.path.splitext(name)[1].lower() not in exts:
                    continue
                p = os.path.join(root, name)
                key = os.path.realpath(p)
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
    return out


# ---------------------------------------------------------------------------
# Tier 1: identical bytes
# ---------------------------------------------------------------------------

def _sha256(path: str, cancel_check: CancelCb = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if cancel_check is not None and cancel_check():
                raise InterruptedError
            b = fh.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _quick_digest(path: str, size: int) -> str:
    """Size + first/last 256 KB: cheap pre-filter before the full hash."""
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(256 << 10))
        if size > (512 << 10):
            fh.seek(-(256 << 10), os.SEEK_END)
            h.update(fh.read())
    return h.hexdigest()


def find_identical(
    paths: Sequence[str], progress_cb: ProgressCb = None, cancel_check: CancelCb = None
) -> List[List[str]]:
    by_size: Dict[int, List[str]] = {}
    for p in paths:
        try:
            by_size.setdefault(os.path.getsize(p), []).append(p)
        except OSError:
            continue
    candidates = [(s, ps) for s, ps in by_size.items() if len(ps) > 1 and s > 0]
    groups: List[List[str]] = []
    total = sum(len(ps) for _s, ps in candidates)
    done = 0
    for size, ps in candidates:
        quick: Dict[str, List[str]] = {}
        for p in ps:
            if cancel_check is not None and cancel_check():
                raise InterruptedError
            try:
                quick.setdefault(_quick_digest(p, size), []).append(p)
            except OSError:
                pass
            done += 1
            if progress_cb is not None:
                progress_cb("Comparing file contents", done, total)
        for qps in quick.values():
            if len(qps) < 2:
                continue
            full: Dict[str, List[str]] = {}
            for p in qps:
                try:
                    full.setdefault(_sha256(p, cancel_check), []).append(p)
                except OSError:
                    pass
            groups.extend(sorted(g) for g in full.values() if len(g) > 1)
    return groups


# ---------------------------------------------------------------------------
# Tier 2: perceptual hash
# ---------------------------------------------------------------------------

def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0] /= np.sqrt(2.0)
    return m.astype(np.float32)


_DCT32 = _dct_matrix(32)


def phash64(rgb_or_gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash (pHash): 32x32 luma -> low 8x8 DCT block
    (DC excluded from the median) -> 1 bit per coefficient above median."""
    import cv2

    a = rgb_or_gray
    if a.ndim == 3:
        a = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2GRAY)
    if a.dtype != np.float32:
        a = a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    small = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA)
    d = _DCT32 @ small @ _DCT32.T
    block = d[:8, :8].ravel()
    med = float(np.median(block[1:]))
    bits = block > med
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


def _thumbnail_for_hash(path: str) -> Optional[np.ndarray]:
    """Smallest readily available picture: cached grid/thumbnail, then the
    RAW's embedded preview, then a reduced raster decode. Orientation is
    applied so a rotated copy still matches."""
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        for getter in ("get_grid", "get_thumbnail"):
            fn = getattr(cache, getter, None)
            if fn is None:
                continue
            try:
                arr = fn(path)
            except Exception:
                arr = None
            if arr is not None and getattr(arr, "ndim", 0) >= 2:
                return np.asarray(arr)
    except Exception:
        pass
    try:
        from common_image_loader import is_raw_file, load_raw_preview_array

        if is_raw_file(path):
            return load_raw_preview_array(path, max_size=256)
    except Exception:
        pass
    try:
        import cv2

        # imdecode from bytes: cv2.imread cannot open non-ASCII paths on
        # Windows. Both apply EXIF orientation.
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        except (OSError, ValueError):
            img = None
        if img is None:
            from PIL import Image

            try:
                import pillow_heif  # noqa: F401

                pillow_heif.register_heif_opener()
            except Exception:
                pass
            from PIL import ImageOps

            with Image.open(path) as im:
                # Upright like the OpenCV path, so a rotated HEIC/WebP copy
                # matches its JPEG.
                im = ImageOps.exif_transpose(im)
                im.thumbnail((256, 256))
                return np.asarray(im.convert("RGB"))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def _luma_signature(a: np.ndarray) -> np.ndarray:
    import cv2

    g = a
    if g.ndim == 3:
        g = cv2.cvtColor(np.ascontiguousarray(g[..., :3]), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    return (g - g.mean()) / (g.std() + 1e-6)


def compute_phashes(
    paths: Sequence[str],
    progress_cb: ProgressCb = None,
    cancel_check: CancelCb = None,
    workers: int = 4,
) -> Dict[str, Tuple[int, float, np.ndarray]]:
    """path -> (hash, aspect w/h, 64x64 luma signature). Unreadable files are left out."""
    out: Dict[str, Tuple[int, float, np.ndarray]] = {}

    def one(p):
        if cancel_check is not None and cancel_check():
            return p, None
        a = _thumbnail_for_hash(p)
        if a is None or a.size == 0:
            return p, None
        h, w = a.shape[:2]
        return p, (phash64(a), float(w) / float(max(1, h)), _luma_signature(a))

    n = len(paths)
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="dup-hash") as ex:
        for i, (p, r) in enumerate(ex.map(one, paths)):
            if r is not None:
                out[p] = r
            if progress_cb is not None and (i % 10 == 0 or i == n - 1):
                progress_cb("Hashing pictures", i + 1, n)
            if cancel_check is not None and cancel_check():
                raise InterruptedError
    return out


def _capture_time(path: str) -> str:
    """DateTimeOriginal(+subsec) or ''. Copies and exports keep the original's
    value; separate frames (bursts, tripod repeats) differ by >= 1 s."""
    try:
        from metadata_backend import read_exif_raw_string_dict

        d = read_exif_raw_string_dict(path) or {}
    except Exception:
        return ""
    t = str(d.get("Exif.Photo.DateTimeOriginal") or "").strip()
    if not t:
        return ""
    sub = str(d.get("Exif.Photo.SubSecTimeOriginal") or "").strip()
    return t + "." + (sub.rstrip("0") or "0") if sub.isdigit() else t


def _moments_conflict(ta: str, tb: str) -> bool:
    if not ta or not tb:
        return False  # unknown (e.g. metadata stripped): trust the pixels
    # Compare to the second: some exports drop SubSecTimeOriginal.
    sa, _, fa = ta.partition(".")
    sb, _, fb = tb.partition(".")
    return sa != sb or bool(fa and fb and fa != fb)


def _hamming_rows(h: np.ndarray, i: int) -> np.ndarray:
    x = np.bitwise_xor(h[i + 1 :], h[i])
    return np.bitwise_count(x)


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

class _UF:
    def __init__(self):
        self.p: Dict[str, str] = {}

    def find(self, a: str) -> str:
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def groups(self) -> List[List[str]]:
        g: Dict[str, List[str]] = {}
        for k in list(self.p):
            g.setdefault(self.find(k), []).append(k)
        return [sorted(v) for v in g.values() if len(v) > 1]


def _is_raw_jpeg_pair(a: str, b: str) -> bool:
    if os.path.dirname(os.path.abspath(a)) != os.path.dirname(os.path.abspath(b)):
        return False
    sa, sb = os.path.splitext(os.path.basename(a)), os.path.splitext(os.path.basename(b))
    if sa[0].casefold() != sb[0].casefold() or sa[1].casefold() == sb[1].casefold():
        return False
    from common_image_loader import is_raw_file

    return is_raw_file(a) != is_raw_file(b)


def _reclaimable(paths: Sequence[str]) -> int:
    sizes = []
    for p in paths:
        try:
            sizes.append(os.path.getsize(p))
        except OSError:
            pass
    return int(sum(sizes) - max(sizes)) if sizes else 0


def find_duplicates(
    paths: Sequence[str],
    *,
    visual: bool = True,
    max_hamming: int = DEFAULT_MAX_HAMMING,
    embeddings: Optional[Dict[str, np.ndarray]] = None,
    similar_cosine: float = DEFAULT_SIMILAR_COSINE,
    exclude_raw_jpeg_pairs: bool = True,
    progress_cb: ProgressCb = None,
    cancel_check: CancelCb = None,
    workers: int = 4,
) -> List[DuplicateGroup]:
    """All three tiers; a file appears in at most one group (the strictest)."""
    paths = list(dict.fromkeys(paths))
    result: List[DuplicateGroup] = []
    grouped: Dict[str, int] = {}  # path -> index of its group in result

    for g in find_identical(paths, progress_cb, cancel_check):
        for p in g:
            grouped[p] = len(result)
        result.append(DuplicateGroup(KIND_IDENTICAL, g, 1.0, _reclaimable(g)))

    def _skip(a: str, b: str) -> bool:
        if a in grouped and b in grouped and grouped[a] == grouped[b]:
            return True
        return exclude_raw_jpeg_pairs and _is_raw_jpeg_pair(a, b)

    if visual:
        # One representative per identical group is enough to hash.
        reps = [p for p in paths if p not in grouped or result[grouped[p]].paths[0] == p]
        hashes = compute_phashes(reps, progress_cb, cancel_check, workers=workers)
        keys = list(hashes)
        if len(keys) > 1:
            harr = np.array([hashes[k][0] for k in keys], dtype=np.uint64)
            asp = np.array([hashes[k][1] for k in keys], dtype=np.float64)
            uf = _UF()
            uf_near = _UF()
            same_edges: List[Tuple[float, str, str, int]] = []
            capture = functools.cache(_capture_time)  # per scan, including failed reads
            best: Dict[Tuple[str, str], int] = {}
            n = len(keys)
            for i in range(n - 1):
                if cancel_check is not None and i % 256 == 0 and cancel_check():
                    raise InterruptedError
                d = _hamming_rows(harr, i)
                js = np.nonzero(d <= max_hamming)[0]
                for j in js:
                    jj = i + 1 + int(j)
                    a, b = keys[i], keys[jj]
                    # pHash ignores shape: require the same aspect (rotated
                    # copies are oriented before hashing, crops differ).
                    if abs(np.log(asp[i] / asp[jj])) > 0.03:
                        continue
                    if _skip(a, b):
                        continue
                    mad = float(np.abs(hashes[a][2] - hashes[b][2]).mean())
                    if mad <= SAME_PICTURE_MAX_MAD and not _moments_conflict(capture(a), capture(b)):
                        same_edges.append((mad, a, b, int(d[j])))
                    else:
                        uf_near.union(a, b)
                if progress_cb is not None and (i % 200 == 0):
                    progress_cb("Comparing pictures", i + 1, n)
            # Closest pairs first; never let a chain through a file without a
            # capture time (stripped export) join two different moments.
            moments: Dict[str, str] = {}
            for mad, a, b, dist in sorted(same_edges):
                ra, rb = uf.find(a), uf.find(b)
                if ra == rb:
                    continue
                ta = moments.get(ra) or capture(a)
                tb = moments.get(rb) or capture(b)
                if _moments_conflict(ta, tb):
                    uf_near.union(a, b)
                    continue
                uf.union(a, b)
                moments[uf.find(a)] = max(ta, tb, key=len)
                best[(a, b)] = dist
            # Closest pair per group in one pass over the edges (was a scan of
            # every edge for every group).
            best_by_root: Dict[str, int] = {}
            for (a, _b), v in best.items():
                r = uf.find(a)
                best_by_root[r] = min(v, best_by_root.get(r, v))
            for g in uf.groups():
                # Fold identical-group members back in, so a visual group
                # lists every copy rather than one representative.
                members: List[str] = []
                for p in g:
                    if p in grouped:
                        members.extend(result[grouped[p]].paths)
                    else:
                        members.append(p)
                members = sorted(dict.fromkeys(members))
                dmin = best_by_root.get(uf.find(g[0]), 0)
                idx = len(result)
                for p in members:
                    old = grouped.get(p)
                    if old is not None:
                        result[old].extra["merged_into"] = idx
                    grouped[p] = idx
                result.append(
                    DuplicateGroup(KIND_VISUAL, members, 1.0 - dmin / 64.0, _reclaimable(members), {"hamming": dmin})
                )
            # Hash-close but visibly different (bursts): near-duplicates,
            # unless already part of a stricter group.
            for g in uf_near.groups():
                g = [p for p in g if p not in grouped]
                if len(g) > 1:
                    idx = len(result)
                    for p in g:
                        grouped[p] = idx
                    result.append(DuplicateGroup(KIND_SIMILAR, g, 0.0, 0, {"source": "phash"}))

    if embeddings:
        keys = [p for p in paths if p in embeddings and p not in grouped]
        if len(keys) > 1:
            m = np.stack([np.asarray(embeddings[k], np.float32).ravel() for k in keys])
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)
            uf = _UF()
            smax_by_root: Dict[str, float] = {}
            n = len(keys)
            block = 512
            for i0 in range(0, n, block):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError
                for j0 in range(i0, n, block):
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError
                    sims = m[i0:i0 + block] @ m[j0:j0 + block].T
                    matches = sims >= similar_cosine
                    if i0 == j0:
                        matches = np.triu(matches, k=1)
                    for k, (bi, bj) in enumerate(zip(*np.nonzero(matches))):
                        if k % 4096 == 0 and cancel_check is not None and cancel_check():
                            raise InterruptedError
                        a, b = keys[i0 + bi], keys[j0 + bj]
                        if exclude_raw_jpeg_pairs and _is_raw_jpeg_pair(a, b):
                            continue
                        score = float(sims[bi, bj])
                        score = max(score, smax_by_root.pop(uf.find(a), score),
                                    smax_by_root.pop(uf.find(b), score))
                        uf.union(a, b)
                        smax_by_root[uf.find(a)] = score
                if progress_cb is not None:
                    progress_cb("Comparing content", min(n, i0 + block), n)
            for g in uf.groups():
                smax = smax_by_root.get(uf.find(g[0]), similar_cosine)
                result.append(DuplicateGroup(KIND_SIMILAR, g, smax, 0))

    live = [g for g in result if "merged_into" not in g.extra]
    order = {KIND_IDENTICAL: 0, KIND_VISUAL: 1, KIND_SIMILAR: 2}
    live.sort(key=lambda g: (order.get(g.kind, 9), -g.bytes_reclaimable, g.paths[0]))
    return live


def embeddings_from_semantic_index(index, paths: Sequence[str]) -> Dict[str, np.ndarray]:
    """Stored image embeddings (MobileCLIP or SigLIP 2) for ``paths`` (indexed files only).

    Uses its own read-only SQLite connection: the index's shared connection
    belongs to the indexer threads and has no lock. Only rows from the
    index's current model are used, so vectors are comparable.
    """
    import sqlite3

    out: Dict[str, np.ndarray] = {}
    db_path = getattr(index, "db_path", None) if index is not None else None
    if not db_path or not os.path.isfile(db_path):
        return out
    try:
        model = str(index.model_name or "")
    except Exception:
        model = ""
    canon: Dict[str, str] = {}
    for p in paths:
        try:
            canon[index._canonical_path(p)] = p
        except Exception:
            canon[p] = p
    keys = list(canon)
    try:
        # Path.as_uri() percent-encodes '?' / '#' / spaces in the path.
        from pathlib import Path

        conn = sqlite3.connect(Path(os.path.abspath(db_path)).as_uri() + "?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return out
    try:
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            q = (
                "SELECT file_path, dim, embedding FROM semantic_index "
                f"WHERE file_path IN ({','.join('?' * len(chunk))}) "
                "AND semantic_ready = 1 AND model_name = ?"
            )
            for fp, dim, blob in conn.execute(q, [*chunk, model]):
                if not blob or not dim:
                    continue
                vec = np.frombuffer(bytes(blob), dtype=np.float32)
                if vec.size != int(dim):
                    try:
                        vec = index._from_blob(bytes(blob), int(dim))
                    except Exception:
                        continue
                if vec is not None and vec.size:
                    out[canon.get(fp, fp)] = vec
    except sqlite3.Error:
        logger.debug("[DUPES] embedding read failed", exc_info=True)
    finally:
        conn.close()
    return out
