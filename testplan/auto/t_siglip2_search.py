"""Multilingual Smart Search (SigLIP 2) end to end.

* tokenizer: the built-in Gemma BPE reader gives the same ids as Hugging
  Face ``tokenizers`` (baseline ids in testplan/baselines, produced with
  tokenizers 0.22.2 with truncation at 64) for English, CJK, Cyrillic,
  Thai, Devanagari, Arabic, emoji, doubled spaces and over-long input;
* backend selection: RAWVIEWER_SEARCH_MODEL=siglip2 resolves SigLIP 2,
  anything else MobileCLIP; Settings round-trips the key and maps it to
  the environment;
* real index (when the model is on disk): build_index embeds a small
  synthetic folder with SigLIP 2, and English, Chinese, Japanese and
  Spanish queries for "red" find the red photo first; a non-Latin query
  uses the embedding (not words only) because the model is multilingual;
* switching model: rows embedded by the other family are ignored (not
  compared in the wrong vector space), and get re-embedded by build_index;
* duplicate finder uses the SigLIP cut (0.97) for SigLIP indexes.

The real-model part is skipped when ~/.rawviewer_cache/siglip2_onnx (or
RAWVIEWER_SIGLIP2_MODEL_DIR) is missing.
"""

import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _model_dir():
    d = os.environ.get("RAWVIEWER_SIGLIP2_MODEL_DIR") or os.path.expanduser("~/.rawviewer_cache/siglip2_onnx")
    need = ("vision_model_fp16.onnx", "text_model_int8.onnx", "tokenizer.json")
    return d if all(os.path.isfile(os.path.join(d, f)) for f in need) else None


def _solid(path, rgb, seed):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    a = np.clip(np.array(rgb, "float32") + rng.normal(0, 6, (600, 900, 3)), 0, 255).astype("uint8")
    Image.fromarray(a).save(path, quality=92)


def main() -> int:
    model_dir = _model_dir()
    os.environ["HOME"] = tempfile.mkdtemp(prefix="rv_sg_home_")
    if model_dir:
        os.environ["RAWVIEWER_SIGLIP2_MODEL_DIR"] = model_dir

    import numpy as np

    import siglip2_search as SG

    # ---- tokenizer vs reference ids -----------------------------------
    if model_dir:
        ref = json.load(open(os.path.join(ROOT, "testplan", "baselines", "siglip2_token_ids.json"), encoding="utf-8"))
        tok = SG.GemmaBPETokenizer(os.path.join(model_dir, "tokenizer.json"))
        bad = [q[:16] for q, ids in ref.items() if list(tok.encode_padded(q)) != ids]
        check(f"tokenizer matches HF tokenizers on {len(ref)} strings", not bad, f"mismatch: {bad}")
        check("padded to 64 with <eos> kept on truncation", list(tok.encode_padded("x " * 200))[-1] == SG.EOS_ID)
    else:
        print("SKIP  tokenizer check (SigLIP 2 not downloaded)")

    # ---- backend selection + settings ---------------------------------
    from semantic_search import _embedding_family, resolve_mobileclip_backend

    os.environ["RAWVIEWER_SEARCH_MODEL"] = "siglip2"
    b = resolve_mobileclip_backend()
    check("RAWVIEWER_SEARCH_MODEL=siglip2 picks SigLIP 2", isinstance(b, SG.SigLIP2ONNXBackend))
    os.environ["RAWVIEWER_SEARCH_MODEL"] = "mobileclip"
    b2 = resolve_mobileclip_backend()
    check("default stays MobileCLIP", not isinstance(b2, SG.SigLIP2ONNXBackend), type(b2).__name__)
    check(
        "embedding families",
        _embedding_family("siglip2-onnx-base-p16-224") == "siglip2"
        and _embedding_family("mobileclip-onnx-2-l14") == "mobileclip"
        and _embedding_family("") == "mobileclip",
    )
    if not model_dir:
        missing = SG.SigLIP2ONNXBackend(model_dir=tempfile.mkdtemp())
        from semantic_search import SemanticImageIndex

        check(
            "missing files are reported as downloadable",
            SemanticImageIndex.semantic_models_missing(missing.availability_error()),
            missing.availability_error(),
        )

    from PyQt6.QtCore import QSettings

    from app_settings import apply_app_settings_to_runtime, load_app_settings, save_app_settings

    qs = QSettings(os.path.join(os.environ["HOME"], "t.ini"), QSettings.Format.IniFormat)
    check("search_model defaults to mobileclip", load_app_settings(qs)["search_model"] == "mobileclip")
    saved = save_app_settings(qs, {**load_app_settings(qs), "search_model": "siglip2"})
    check("search_model round-trips", load_app_settings(qs)["search_model"] == "siglip2")
    apply_app_settings_to_runtime(saved, respect_user_env=False)
    check("Settings maps to RAWVIEWER_SEARCH_MODEL", os.environ.get("RAWVIEWER_SEARCH_MODEL") == "siglip2")
    save_app_settings(qs, {**load_app_settings(qs), "search_model": "bogus"})
    check("unknown value falls back to mobileclip", load_app_settings(qs)["search_model"] == "mobileclip")

    from duplicate_finder import similar_cosine_for_model

    check(
        "duplicate cut per model",
        similar_cosine_for_model("siglip2-onnx-base-p16-224") == 0.97
        and similar_cosine_for_model("mobileclip-coreml-2-s0") == 0.95,
    )

    if not model_dir:
        print("SKIP  real-model indexing (SigLIP 2 not downloaded)")
        return 1 if FAILURES else 0

    # ---- real index -----------------------------------------------------
    from semantic_search import SemanticImageIndex

    os.environ["RAWVIEWER_SEARCH_MODEL"] = "siglip2"
    os.environ["RAWVIEWER_SEARCH_OCR"] = "0"
    tmp = tempfile.mkdtemp(prefix="rv_sg_")
    red = os.path.join(tmp, "IMG_0201.jpg")
    blue = os.path.join(tmp, "IMG_0202.jpg")
    green = os.path.join(tmp, "IMG_0203.jpg")
    _solid(red, (215, 25, 30), 1)
    _solid(blue, (25, 50, 210), 2)
    _solid(green, (30, 170, 40), 3)
    files = [red, blue, green]

    idx = SemanticImageIndex()
    check("index model is SigLIP 2", idx.model_name == SG.SigLIP2ONNXBackend.MODEL_ID, idx.model_name)
    check("index reports multilingual", idx.search_is_multilingual())
    check("per-model threshold", abs(idx.semantic_min_score() - SG.SigLIP2ONNXBackend.MIN_SCORE) < 1e-9)
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    import sqlite3

    con = sqlite3.connect(idx.db_path)
    rows = con.execute("SELECT model_name, dim, semantic_ready FROM semantic_index").fetchall()
    check(
        "build_index embedded all 3 with SigLIP 2 (768-d)",
        len(rows) == 3 and all(r[0] == idx.model_name and r[1] == 768 and r[2] == 1 for r in rows),
        str(rows),
    )

    def top(q):
        hits = idx.search_text(q, files, min_score=-1.0)
        return os.path.basename(hits[0].file_path) if hits else None

    for q in ("a red photo", "紅色", "赤い色", "rojo"):
        check(f"{q!r} ranks the red photo first", top(q) == "IMG_0201.jpg", str(top(q)))
    check("'blue' ranks the blue photo first", top("blue") == "IMG_0202.jpg", str(top("blue")))
    check("'綠色' ranks the green photo first", top("綠色") == "IMG_0203.jpg", str(top("綠色")))

    # The app's real cut (not -1): non-Latin queries go through the
    # embedding with the multilingual model, and still find the photo.
    cut = idx.semantic_min_score(0.20)
    for q in ("紅色的照片", "赤い写真"):
        hits = idx.search_text(q, files, min_score=cut)
        names = [os.path.basename(h.file_path) for h in hits]
        check(f"{q!r} finds the red photo at the app cut {cut}", names[:1] == ["IMG_0201.jpg"], str(names))

    # ---- model switch: foreign-family rows are ignored, then re-embedded -
    con.execute("UPDATE semantic_index SET model_name = 'mobileclip-onnx-2-l14'")
    con.commit()
    idx.reset_embedding_backend()
    hits = idx.search_text("a red photo", files, min_score=-1.0)
    check("rows from the other model family are not scored", len(hits) == 0, f"{len(hits)} hits")
    check(
        "the app sees them as pending (prep + coverage)",
        sorted(idx.get_pending_embedding_paths(files)) == sorted(files)
        and sorted(idx.get_pending_paths(files)) == sorted(files)
        and idx.get_semantic_embedding_coverage(files).get("embeddable", -1) == 0,
        f"{idx.get_semantic_embedding_coverage(files)}",
    )

    # Model files missing (switched, download declined): nothing is marked
    # unindexable and the other model's vectors are not wiped.
    os.environ["RAWVIEWER_SIGLIP2_MODEL_DIR"] = tempfile.mkdtemp(prefix="rv_sg_empty_")
    idx.reset_embedding_backend()
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    rows = con.execute("SELECT semantic_ready, dim, model_name FROM semantic_index").fetchall()
    check(
        "missing model: rows untouched (no -1, vectors kept)",
        all(r[0] == 1 and r[1] == 768 and r[2] == "mobileclip-onnx-2-l14" for r in rows),
        str(rows),
    )
    os.environ["RAWVIEWER_SIGLIP2_MODEL_DIR"] = model_dir
    idx.reset_embedding_backend()

    # Model switched while a batch is encoding: the batch is dropped, not
    # stamped with the new model's name.
    real_encode = idx._encode_images_best_effort

    def encode_then_switch(paths):
        out = real_encode(paths)
        idx._model_name = "mobileclip-coreml-2-s0"
        return out

    idx._encode_images_best_effort = encode_then_switch
    try:
        idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    except Exception:
        pass
    idx._encode_images_best_effort = real_encode
    rows = con.execute("SELECT DISTINCT model_name, semantic_ready FROM semantic_index").fetchall()
    check("mid-batch switch: nothing written or marked -1", rows == [("mobileclip-onnx-2-l14", 1)], str(rows))
    idx.reset_embedding_backend()
    idx.pause_indexing(False)

    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    rows = con.execute("SELECT DISTINCT model_name FROM semantic_index").fetchall()
    check("build_index re-embeds them with the active model", rows == [(idx.model_name,)], str(rows))
    check("search works again after re-embed", top("a red photo") == "IMG_0201.jpg", str(top("a red photo")))

    # ---- switch to MobileCLIP and back: stored vectors, no re-encode -----
    import numpy as np

    con.execute("DELETE FROM semantic_embedding_store")
    con.commit()
    sg_vecs = dict(con.execute("SELECT file_path, embedding FROM semantic_index").fetchall())

    class _StubCLIP:
        MODEL_ID = "mobileclip-onnx-2-l14"
        MIN_SCORE = 0.20

        def availability_error(self):
            return ""

    encoded: list = []

    def fake_encode(paths):
        encoded.extend(paths)
        return [np.full(512, 1.0 / np.sqrt(512), np.float32) for _ in paths]

    def use_model(backend, encoder):
        idx.reset_embedding_backend()
        idx._mobileclip_backend = backend
        idx._encode_images_best_effort = encoder

    def counting(paths):
        encoded.extend(paths)
        return real_encode(paths)

    use_model(_StubCLIP(), fake_encode)
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    rows = con.execute("SELECT DISTINCT model_name, dim FROM semantic_index").fetchall()
    check("switch to MobileCLIP: re-embedded (512-d)", rows == [("mobileclip-onnx-2-l14", 512)] and len(encoded) == 3, f"{rows} encoded={len(encoded)}")
    kept = con.execute("SELECT family, model_name, dim FROM semantic_embedding_store").fetchall()
    check("SigLIP 2 vectors kept aside", sorted(kept) == [("siglip2", SG.SigLIP2ONNXBackend.MODEL_ID, 768)] * 3, str(kept))

    # Edit one file before switching back: only it is re-encoded.
    import time as _t

    _t.sleep(0.02)
    _solid(green, (30, 170, 40), 9)
    encoded.clear()
    use_model(None, counting)
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=True)
    rows = dict(con.execute("SELECT file_path, embedding FROM semantic_index").fetchall())
    cp = {f: idx._canonical_path(f) for f in files}
    check(
        "switch back: unchanged photos restored without encoding",
        [os.path.basename(p) for p in encoded] == ["IMG_0203.jpg"]
        and rows[cp[red]] == sg_vecs[cp[red]] and rows[cp[blue]] == sg_vecs[cp[blue]],
        f"encoded={[os.path.basename(p) for p in encoded]}",
    )
    models = con.execute("SELECT DISTINCT model_name, dim FROM semantic_index").fetchall()
    check("all rows on SigLIP 2 again", models == [(SG.SigLIP2ONNXBackend.MODEL_ID, 768)], str(models))
    check("search after switching back", top("a red photo") == "IMG_0201.jpg", str(top("a red photo")))
    clip_kept = con.execute("SELECT COUNT(*) FROM semantic_embedding_store WHERE family = 'mobileclip'").fetchone()[0]
    # The edited photo's MobileCLIP vector is stale, so it is not kept.
    check("MobileCLIP vectors kept for the next switch (unchanged photos)", clip_kept == 2, str(clip_kept))
    sg_left = con.execute("SELECT COUNT(*) FROM semantic_embedding_store WHERE family = 'siglip2'").fetchone()[0]
    check("restored vectors are not stored twice", sg_left == 0, str(sg_left))
    idx._encode_images_best_effort = real_encode

    # Moving a file carries its stored vector along.
    moved = os.path.join(tmp, "moved_IMG_0201.jpg")
    idx._repoint_row(cp[red], idx._canonical_path(moved))
    idx._conn.commit()
    n_old = con.execute("SELECT COUNT(*) FROM semantic_embedding_store WHERE file_path = ?", (cp[red],)).fetchone()[0]
    n_new = con.execute("SELECT COUNT(*) FROM semantic_embedding_store WHERE file_path = ?", (idx._canonical_path(moved),)).fetchone()[0]
    check("re-keyed move keeps the stored vector", (n_old, n_new) == (0, 1), str((n_old, n_new)))
    con.close()

    return 1 if FAILURES else 0


if __name__ == "__main__":
    rc = main()
    print("ALL PASS" if rc == 0 else f"FAILURES: {FAILURES}")
    sys.exit(rc)
