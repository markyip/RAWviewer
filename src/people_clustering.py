"""Named People & familiar-face clustering for RAWviewer.

Local-only, offline-capable face detection, embedding extraction, and
familiar-face clustering with persistent SQLite storage:

1. Detection:
   - OpenCV YuNet (``cv2.FaceDetectorYN``) when model is present
   - macOS Apple Vision ``VNDetectFaceRectanglesRequest`` (0 MB, Neural Engine)
   - OpenCV bundled Haar frontal-face cascade fallback (0 MB, universal)

2. Embeddings:
   - OpenCV SFace (``cv2.FaceRecognizerSF``, Apache-2.0, 128-D) when present
   - Compact illumination-normalized 128-D facial structure + LAB descriptor
     fallback (0 MB, deterministic, works 100% offline everywhere)

3. Clustering & Persistence:
   - Cosine-similarity agglomerative clustering that preserves existing named
     people (auto-assigns new photos to familiar named centroids first)
   - SQLite store (``people_clusters.sqlite3``) supporting rename, merge, and
     instant ``person:<name>`` gallery filtering.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SFACE_MODEL_NAME = "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

_DETECTOR_LOCK = threading.Lock()
_HAAR_CASCADE = None
_SFACE_REC = None
_SFACE_CHECKED = False


@dataclass
class FaceRecord:
    """Single detected face in a photo (normalized [0, 1] bounding box)."""

    face_id: str
    photo_path: str
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) normalized [0, 1]
    embedding: np.ndarray  # L2-normalized float32 (D,)
    confidence: float = 1.0
    person_id: Optional[str] = None


@dataclass
class PersonCluster:
    """A named or unnamed person cluster across one or more photos."""

    person_id: str
    name: str
    face_count: int
    photo_paths: List[str]
    representative_photo: str
    representative_bbox: Tuple[float, float, float, float]


def default_people_db_path() -> str:
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        cdir = getattr(cache, "cache_dir", None)
        if cdir:
            return os.path.join(str(cdir), "people_clusters.sqlite3")
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), ".rawviewer_cache", "people_clusters.sqlite3")


def _sface_model_path() -> str:
    try:
        from onnx_scunet import _models_dir

        return os.path.join(_models_dir(), SFACE_MODEL_NAME)
    except Exception:
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "models", SFACE_MODEL_NAME
        )


def _get_sface_recognizer():
    global _SFACE_REC, _SFACE_CHECKED
    if _SFACE_CHECKED:
        return _SFACE_REC
    with _DETECTOR_LOCK:
        if _SFACE_CHECKED:
            return _SFACE_REC
        _SFACE_CHECKED = True
        try:
            path = _sface_model_path()
            if (
                hasattr(cv2, "FaceRecognizerSF")
                and os.path.isfile(path)
                and os.path.getsize(path) > 1024 * 100
            ):
                from common_image_loader import cv2_onnx_model

                _SFACE_REC = cv2_onnx_model(cv2.FaceRecognizerSF, path)
        except Exception as exc:
            logger.debug("[PEOPLE] SFace init skipped: %s", exc)
            _SFACE_REC = None
        return _SFACE_REC


def _get_haar_cascade():
    global _HAAR_CASCADE
    if _HAAR_CASCADE is not None:
        return _HAAR_CASCADE
    with _DETECTOR_LOCK:
        if _HAAR_CASCADE is not None:
            return _HAAR_CASCADE
        try:
            xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.isfile(xml):
                from common_image_loader import cv2_cascade

                c = cv2_cascade(xml)
                if not c.empty():
                    _HAAR_CASCADE = c
        except Exception:
            pass
        return _HAAR_CASCADE


def _detect_faces_vision_macos(rgb: np.ndarray) -> Optional[List[Tuple[float, float, float, float, float]]]:
    """Use macOS Vision VNDetectFaceRectanglesRequest (0 MB, fast on Apple Silicon)."""
    import io
    import sys

    if sys.platform != "darwin":
        return None
    if os.environ.get("RAWVIEWER_DISABLE_APPLE_VISION", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return None
    try:
        import objc
        from Foundation import NSBundle, NSData
        from PIL import Image

        bundle = NSBundle.bundleWithPath_("/System/Library/Frameworks/Vision.framework")
        if bundle is None or not bundle.load():
            return None
        req_cls = objc.lookUpClass("VNDetectFaceRectanglesRequest")
        handler_cls = objc.lookUpClass("VNImageRequestHandler")
        if req_cls is None or handler_cls is None:
            return None

        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(buf, format="JPEG", quality=88)
        ns_data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
        handler = handler_cls.alloc().initWithData_options_(ns_data, None)
        req = req_cls.alloc().init()
        ok = handler.performRequests_error_([req], None)
        if isinstance(ok, tuple):  # (ok, error) once Vision metadata is loaded
            ok = ok[0] if ok else False
        if not ok:
            return None
        results = req.results() or []
        boxes: List[Tuple[float, float, float, float, float]] = []
        for obs in results:
            bb = obs.boundingBox()
            # Vision coordinates have origin at bottom-left -> flip Y to top-left.
            x = float(bb.origin.x)
            w = float(bb.size.width)
            h = float(bb.size.height)
            y = float(1.0 - bb.origin.y - h)
            conf = float(getattr(obs, "confidence", lambda: 0.9)() or 0.9)
            if w > 0.015 and h > 0.015:
                boxes.append((max(0.0, x), max(0.0, y), min(1.0 - x, w), min(1.0 - y, h), conf))
        return boxes
    except Exception:
        return None


def detect_faces_in_rgb(
    rgb: np.ndarray,
    *,
    min_face_frac: float = 0.03,
) -> List[Tuple[float, float, float, float, float]]:
    """Detect faces in an RGB uint8 image.

    Returns a list of normalized ``(x, y, w, h, confidence)`` tuples in ``[0, 1]``.
    """
    if rgb is None or getattr(rgb, "ndim", 0) != 3:
        return []
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return []

    arr = rgb
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)

    # Cap detection resolution to 1024 px for speed.
    max_edge = 1024
    if max(h, w) > max_edge:
        sc = float(max_edge) / float(max(h, w))
        arr = cv2.resize(
            arr, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA
        )
    dh, dw = arr.shape[:2]

    # Tier 1: Apple Vision on macOS (fast, accurate on angled/profile faces).
    vision_boxes = _detect_faces_vision_macos(arr)
    if vision_boxes is not None:
        return [b for b in vision_boxes if max(b[2], b[3]) >= min_face_frac]

    # Tier 2: OpenCV YuNet if cached by semantic_search.
    try:
        from semantic_search import _yunet_model_path

        model_path = _yunet_model_path()
        if model_path and os.path.isfile(model_path) and hasattr(cv2, "FaceDetectorYN"):
            from common_image_loader import cv2_onnx_model

            det = cv2_onnx_model(cv2.FaceDetectorYN, model_path, (dw, dh), 0.6, 0.3, 50)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            _ok, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                out: List[Tuple[float, float, float, float, float]] = []
                for row in faces:
                    fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    score = float(row[14]) if len(row) > 14 else 0.9
                    nx, ny = max(0.0, fx / dw), max(0.0, fy / dh)
                    nw, nh = min(1.0 - nx, fw / dw), min(1.0 - ny, fh / dh)
                    if max(nw, nh) >= min_face_frac and score >= 0.55:
                        out.append((nx, ny, nw, nh, score))
                if out:
                    return out
    except Exception:
        pass

    # Tier 3: Universal bundled OpenCV Haar frontal face cascade (0 MB).
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return [
        (bx, by, bw, bh, conf)
        for (bx, by, bw, bh), conf in _detect_faces_haar(bgr, min_face_frac=min_face_frac)
    ]


def _detect_faces_haar(
    bgr: np.ndarray,
    *,
    min_face_frac: float = 0.03,
) -> List[Tuple[Tuple[float, float, float, float], float]]:
    """Universal 0-MB OpenCV Haar cascade face detector returning ((x,y,w,h), conf)."""
    cascade = _get_haar_cascade()
    if cascade is None or bgr is None or getattr(bgr, "ndim", 0) < 2:
        return []
    dh, dw = bgr.shape[:2]
    if dh < 24 or dw < 24:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gray = cv2.equalizeHist(gray)
    min_px = max(24, int(round(min(dh, dw) * min_face_frac)))
    rects = cascade.detectMultiScale(
        gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_px, min_px)
    )
    out: List[Tuple[Tuple[float, float, float, float], float]] = []
    for (fx, fy, fw, fh) in (rects if rects is not None else ()):
        out.append(((fx / dw, fy / dh, fw / dw, fh / dh), 0.85))
    return out


def crop_face_rgb(
    rgb: np.ndarray,
    bbox: Tuple[float, float, float, float],
    *,
    pad: float = 0.15,
    size: int = 112,
) -> np.ndarray:
    """Crop a padded square face patch resized to ``(size, size, 3)`` uint8."""
    h, w = rgb.shape[:2]
    x, y, bw, bh = bbox
    cx = (x + 0.5 * bw) * w
    cy = (y + 0.5 * bh) * h
    side = max(bw * w, bh * h) * (1.0 + 2.0 * pad)
    x0 = max(0, int(round(cx - 0.5 * side)))
    y0 = max(0, int(round(cy - 0.5 * side)))
    x1 = min(w, int(round(cx + 0.5 * side)))
    y1 = min(h, int(round(cy + 0.5 * side)))
    if x1 <= x0 or y1 <= y0:
        crop = rgb
    else:
        crop = rgb[y0:y1, x0:x1]
    if crop.dtype != np.uint8:
        crop = np.clip(crop.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def extract_face_embedding(
    rgb: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> np.ndarray:
    """Extract an L2-normalized float32 face embedding (128-D).

    Uses OpenCV SFace (128-D neural face recognition) when weights are on disk;
    falls back to a fast, deterministic 128-D illumination-normalized spatial
    gradient + LAB facial descriptor (0 MB) so offline clustering always works.
    """
    patch = crop_face_rgb(rgb, bbox, pad=0.10, size=112)

    rec = _get_sface_recognizer()
    if rec is not None:
        try:
            bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
            feat = rec.feature(bgr)
            vec = np.asarray(feat, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                return (vec / norm).astype(np.float32)
        except Exception as exc:
            logger.debug("[PEOPLE] SFace feature failed, using fallback descriptor: %s", exc)

    # Compact 128-D illumination-normalized facial descriptor:
    # - 4x4 grid of 4-orientation gradient histograms on CLAHE luma (64 dims)
    # - 4x4 grid of mean LAB (a, b) + mean/std normalized luma (64 dims)
    small = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    L_eq = clahe.apply(L.astype(np.uint8)).astype(np.float32) / 255.0

    gx = cv2.Sobel(L_eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L_eq, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (4.0 / (2.0 * np.pi))
    bins = np.clip(ang.astype(np.int32), 0, 3)

    feats: List[float] = []
    cell = 16  # 4x4 cells over 64x64
    for gy_i in range(4):
        for gx_i in range(4):
            ys = slice(gy_i * cell, (gy_i + 1) * cell)
            xs = slice(gx_i * cell, (gx_i + 1) * cell)
            m_cell = mag[ys, xs]
            b_cell = bins[ys, xs]
            for b in range(4):
                feats.append(float(m_cell[b_cell == b].mean()) if np.any(b_cell == b) else 0.0)
            l_cell = L_eq[ys, xs]
            a_cell = (lab[ys, xs, 1] - 128.0) / 128.0
            b_lab = (lab[ys, xs, 2] - 128.0) / 128.0
            feats.append(float(l_cell.mean()))
            feats.append(float(l_cell.std()))
            feats.append(float(a_cell.mean()))
            feats.append(float(b_lab.mean()))

    vec = np.asarray(feats, dtype=np.float32)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def cluster_face_embeddings(
    embeddings: Sequence[np.ndarray],
    *,
    existing_labels: Optional[Sequence[Optional[str]]] = None,
    similarity_threshold: float = 0.72,
) -> List[str]:
    """Cluster L2-normalized face embeddings via average-linkage cosine similarity.

    - Faces with an existing non-empty label in ``existing_labels`` keep their
      person_id and form fixed named centroids.
    - Unlabeled faces whose cosine similarity to a named centroid exceeds
      ``similarity_threshold`` are automatically assigned to that familiar person.
    - Remaining unlabeled faces are agglomeratively clustered whenever their
      average cosine similarity >= ``similarity_threshold``.

    Returns one ``person_id`` string per input embedding.
    """
    n = len(embeddings)
    if n == 0:
        return []

    mat = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings], axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-8)

    labels: List[Optional[str]] = (
        [str(x) if x else None for x in existing_labels]
        if existing_labels is not None and len(existing_labels) == n
        else [None] * n
    )

    # 1. Build centroids for already-assigned people and auto-assign matching faces.
    by_pid: Dict[str, List[int]] = {}
    for idx, pid in enumerate(labels):
        if pid:
            by_pid.setdefault(pid, []).append(idx)

    if by_pid:
        pid_list = list(by_pid.keys())
        centroids = []
        for pid in pid_list:
            c = mat[by_pid[pid]].mean(axis=0)
            c /= max(float(np.linalg.norm(c)), 1e-8)
            centroids.append(c)
        cmat = np.stack(centroids, axis=0)  # (K, D)
        for idx in range(n):
            if labels[idx] is not None:
                continue
            sims = cmat @ mat[idx]
            best_k = int(np.argmax(sims))
            if float(sims[best_k]) >= similarity_threshold:
                labels[idx] = pid_list[best_k]

    # 2. Agglomerative average-linkage clustering for remaining unlabeled faces.
    unassigned = [i for i in range(n) if labels[i] is None]
    if unassigned:
        clusters: List[List[int]] = [[i] for i in unassigned]
        sim_full = mat @ mat.T  # (N, N)

        while len(clusters) > 1:
            best_sim = -1.0
            best_pair = (-1, -1)
            m = len(clusters)
            for a in range(m):
                ca = clusters[a]
                for b in range(a + 1, m):
                    cb = clusters[b]
                    sub = sim_full[np.ix_(ca, cb)]
                    avg = float(sub.mean())
                    if avg > best_sim:
                        best_sim = avg
                        best_pair = (a, b)
            if best_sim < similarity_threshold or best_pair[0] < 0:
                break
            a, b = best_pair
            clusters[a].extend(clusters[b])
            clusters.pop(b)

        for cl in clusters:
            pid = f"person_{uuid.uuid4().hex[:10]}"
            for idx in cl:
                labels[idx] = pid

    return [str(x) for x in labels]


class PeopleStore:
    """SQLite persistence for detected faces, embeddings, and named people."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or default_people_db_path()
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One transaction on its own connection, closed afterwards."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS people (
                    person_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS faces (
                    face_id TEXT PRIMARY KEY,
                    photo_path TEXT NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    w REAL NOT NULL,
                    h REAL NOT NULL,
                    confidence REAL NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    person_id TEXT,
                    file_mtime REAL NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_path)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id)")

    def upsert_photo_faces(
        self,
        photo_path: str,
        detections: Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, float]],
        *,
        file_mtime: float = 0.0,
    ) -> List[str]:
        """Store detected faces for ``photo_path`` (replacing previous detections for that photo)."""
        abs_p = os.path.abspath(photo_path)
        now = time.time()
        ids: List[str] = []
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM faces WHERE photo_path = ?", (abs_p,))
            for bbox, emb, conf in detections:
                fid = f"face_{uuid.uuid4().hex[:12]}"
                vec = np.ascontiguousarray(np.asarray(emb, dtype=np.float32).reshape(-1))
                conn.execute(
                    """
                    INSERT INTO faces (face_id, photo_path, x, y, w, h, confidence, embedding, dim, person_id, file_mtime)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        fid,
                        abs_p,
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                        float(conf),
                        vec.tobytes(),
                        int(vec.size),
                        float(file_mtime),
                    ),
                )
                ids.append(fid)
            conn.commit()
        return ids

    def has_scanned_photo(self, photo_path: str, file_mtime: float) -> bool:
        abs_p = os.path.abspath(photo_path)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(file_mtime) FROM faces WHERE photo_path = ?", (abs_p,)
            ).fetchone()
        return bool(row and row[0] is not None and abs(float(row[0]) - float(file_mtime)) < 1e-3)

    def recluster(self, *, similarity_threshold: float = 0.72) -> List[PersonCluster]:
        """Cluster all stored faces while preserving named people."""
        now = time.time()
        with self._lock, self._connect() as conn:
            named_pids = {
                r[0]
                for r in conn.execute("SELECT person_id FROM people WHERE TRIM(name) != ''").fetchall()
            }
            rows = conn.execute(
                "SELECT face_id, photo_path, x, y, w, h, confidence, embedding, dim, person_id FROM faces"
            ).fetchall()
            if not rows:
                return []

            face_ids: List[str] = []
            embeddings: List[np.ndarray] = []
            existing: List[Optional[str]] = []
            for r in rows:
                face_ids.append(str(r[0]))
                emb = np.frombuffer(r[7], dtype=np.float32).copy()
                embeddings.append(emb)
                pid = str(r[9]) if r[9] else None
                # Only lock faces belonging to explicitly NAMED people; unnamed
                # faces are free to re-cluster cleanly as more photos arrive.
                existing.append(pid if (pid in named_pids) else None)

            assigned = cluster_face_embeddings(
                embeddings,
                existing_labels=existing,
                similarity_threshold=similarity_threshold,
            )

            for fid, pid in zip(face_ids, assigned):
                conn.execute("UPDATE faces SET person_id = ? WHERE face_id = ?", (pid, fid))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO people (person_id, name, created_at, updated_at)
                    VALUES (?, '', ?, ?)
                    """,
                    (pid, now, now),
                )
            # Prune empty unnamed people rows
            conn.execute(
                """
                DELETE FROM people
                WHERE TRIM(name) = ''
                  AND person_id NOT IN (SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)
                """
            )
            conn.commit()
        return self.list_people()

    def list_people(self, *, folder_paths: Optional[Sequence[str]] = None) -> List[PersonCluster]:
        """Return all people clusters sorted by named-first then photo count descending."""
        allowed = {os.path.abspath(p) for p in folder_paths} if folder_paths is not None else None
        with self._lock, self._connect() as conn:
            names = {
                str(r[0]): str(r[1] or "")
                for r in conn.execute("SELECT person_id, name FROM people").fetchall()
            }
            rows = conn.execute(
                """
                SELECT person_id, photo_path, x, y, w, h, confidence
                FROM faces
                WHERE person_id IS NOT NULL
                ORDER BY confidence DESC
                """
            ).fetchall()

        grouped: Dict[str, List[tuple]] = {}
        for r in rows:
            pid = str(r[0])
            photo = str(r[1])
            if allowed is not None and photo not in allowed:
                continue
            grouped.setdefault(pid, []).append(r)

        clusters: List[PersonCluster] = []
        unnamed_counter = 1
        for pid, items in grouped.items():
            seen_photos: List[str] = []
            seen_set: set[str] = set()
            for it in items:
                p = str(it[1])
                if p not in seen_set:
                    seen_set.add(p)
                    seen_photos.append(p)
            rep = items[0]
            name = names.get(pid, "").strip()
            clusters.append(
                PersonCluster(
                    person_id=pid,
                    name=name,
                    face_count=len(items),
                    photo_paths=seen_photos,
                    representative_photo=str(rep[1]),
                    representative_bbox=(float(rep[2]), float(rep[3]), float(rep[4]), float(rep[5])),
                )
            )

        clusters.sort(key=lambda c: (0 if c.name else 1, -len(c.photo_paths), c.name.lower()))
        # Fill display-friendly fallback names for unnamed clusters without mutating DB
        final: List[PersonCluster] = []
        for c in clusters:
            if not c.name:
                final.append(
                    PersonCluster(
                        person_id=c.person_id,
                        name=f"Person {unnamed_counter}",
                        face_count=c.face_count,
                        photo_paths=c.photo_paths,
                        representative_photo=c.representative_photo,
                        representative_bbox=c.representative_bbox,
                    )
                )
                unnamed_counter += 1
            else:
                final.append(c)
        return final

    def rename_person(self, person_id: str, new_name: str) -> None:
        clean = str(new_name or "").strip()
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO people (person_id, name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET name = excluded.name, updated_at = excluded.updated_at
                """,
                (str(person_id), clean, now, now),
            )
            conn.commit()

    def merge_people(self, source_person_id: str, target_person_id: str) -> bool:
        src = str(source_person_id or "").strip()
        dst = str(target_person_id or "").strip()
        if not src or not dst or src == dst:
            return False
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE faces SET person_id = ? WHERE person_id = ?", (dst, src))
            conn.execute("DELETE FROM people WHERE person_id = ?", (src,))
            conn.execute("UPDATE people SET updated_at = ? WHERE person_id = ?", (now, dst))
            conn.commit()
        return True

    def photos_for_person(
        self,
        query: str,
        *,
        folder_paths: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Return photo paths matching a person name (case-insensitive substring) or person_id."""
        q = str(query or "").strip().lower()
        if not q:
            return []
        clusters = self.list_people(folder_paths=folder_paths)
        matched: List[str] = []
        seen: set[str] = set()
        for c in clusters:
            if q == c.person_id.lower() or q in c.name.lower():
                for p in c.photo_paths:
                    if p not in seen:
                        seen.add(p)
                        matched.append(p)
        return matched


def _load_rgb_for_face_scan(photo_path: str) -> Optional[np.ndarray]:
    """Fast RGB decode for face scanning (embedded JPEG first for RAWs, Pillow for rasters)."""
    from PIL import Image, ImageOps

    try:
        from share_payload import extract_embedded_jpeg_bytes, needs_jpeg_proxy

        if needs_jpeg_proxy(photo_path):
            import io

            jpg = extract_embedded_jpeg_bytes(photo_path, bake_orientation=True, max_long_edge=1024)
            if jpg:
                with Image.open(io.BytesIO(jpg)) as im:
                    return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    try:
        with Image.open(photo_path) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((1024, 1024))
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def scan_folder_for_people(
    paths: Sequence[str],
    *,
    store: Optional[PeopleStore] = None,
    similarity_threshold: float = 0.72,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[PersonCluster]:
    """Scan ``paths`` for faces, extract embeddings, persist, and cluster into people."""
    st = store if store is not None else PeopleStore()
    valid = [os.path.abspath(p) for p in (paths or ()) if p and os.path.isfile(p)]
    total = len(valid)
    for idx, photo in enumerate(valid):
        if cancel_check is not None and cancel_check():
            break
        if progress_cb is not None:
            try:
                progress_cb(idx, total, os.path.basename(photo))
            except Exception:
                pass
        try:
            mtime = float(os.path.getmtime(photo))
        except OSError:
            mtime = 0.0
        if st.has_scanned_photo(photo, mtime):
            continue
        rgb = _load_rgb_for_face_scan(photo)
        if rgb is None:
            continue
        boxes = detect_faces_in_rgb(rgb)
        dets = []
        for x, y, bw, bh, conf in boxes:
            emb = extract_face_embedding(rgb, (x, y, bw, bh))
            dets.append(((x, y, bw, bh), emb, conf))
        st.upsert_photo_faces(photo, dets, file_mtime=mtime)

    if progress_cb is not None:
        try:
            progress_cb(total, total, "Clustering faces…")
        except Exception:
            pass
    st.recluster(similarity_threshold=similarity_threshold)
    return st.list_people(folder_paths=valid)
