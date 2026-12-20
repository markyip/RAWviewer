"""Smart Search: text in photos (OCR) and hybrid ranking.

Synthetic folder: a shop sign ("PHARMACY ... OPEN 24 HOURS"), a Chinese
sign (營業時間), a document page, and two photos with no text.

* indexing reads the text once per file version (OCR pass, Apple Vision);
  an edited file is read again, an unchanged one is not;
* search_ocr_text finds "pharmacy", the Chinese phrase, and nothing for
  a word that is in no photo;
* hybrid search_text with a stand-in image embedding: a word match keeps
  a photo the embedding scores below the threshold, boosts one above it,
  and a non-English query ranks by words alone (the embedding is
  English-only); place names (landmark) count as words too.

macOS only (Apple Vision); skipped elsewhere.
"""

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _sign(path, lines, font_path=None, bg=(40, 90, 60), fg=(250, 250, 240)):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng(abs(hash(path)) % 2**32)
    base = (rng.random((900, 1400, 3)) * 30).astype("uint8") + np.array(bg, "uint8")
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(font_path or "/System/Library/Fonts/Helvetica.ttc", 110)
    y = 180
    for ln in lines:
        d.text((120, y), ln, font=font, fill=fg)
        y += 170
    im.save(path, quality=92)


def _plain(path, seed):
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    small = (rng.random((9, 14, 3)) * 255).astype("uint8")
    cv2.imwrite(path, cv2.resize(small, (1400, 900), interpolation=cv2.INTER_CUBIC))


def main() -> int:
    if sys.platform != "darwin":
        print("SKIP  OCR test needs Apple Vision (macOS)")
        return 0
    os.environ["HOME"] = tempfile.mkdtemp()
    import numpy as np

    import photo_ocr
    from semantic_search import SemanticImageIndex

    if not photo_ocr.is_available():
        print("SKIP  Vision text recognition unavailable")
        return 0

    tmp = tempfile.mkdtemp(prefix="rv_ocr_")
    p_pharm = os.path.join(tmp, "IMG_0101.jpg")
    p_cjk = os.path.join(tmp, "IMG_0102.jpg")
    p_doc = os.path.join(tmp, "IMG_0103.jpg")
    p_a = os.path.join(tmp, "IMG_0104.jpg")
    p_b = os.path.join(tmp, "IMG_0105.jpg")
    _sign(p_pharm, ["PHARMACY", "OPEN 24 HOURS"])
    cjk_font = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    _sign(p_cjk, ["營業時間", "上午十時"], font_path=cjk_font if os.path.exists(cjk_font) else None, bg=(150, 30, 30))
    _sign(p_doc, ["INVOICE 2041", "Total 38.50"], bg=(235, 235, 230), fg=(20, 20, 20))
    _plain(p_a, 1)
    _plain(p_b, 2)
    files = [p_pharm, p_cjk, p_doc, p_a, p_b]

    idx = SemanticImageIndex(db_path=os.path.join(tmp, "sem.db"))
    t0 = time.time()
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=False)
    dt = time.time() - t0
    conn = idx._conn
    rows = {os.path.basename(r[0]): (r[1] or "", r[2]) for r in conn.execute("SELECT file_path, ocr_text, ocr_sig FROM semantic_index")}
    check("OCR pass read every file", all(rows.get(os.path.basename(f), ("", None))[1] for f in files), f"{len(rows)} rows, {dt:.1f}s")
    pharm_txt = rows.get("IMG_0101.jpg", ("",))[0]
    check("sign text recognised", "PHARMACY" in pharm_txt.upper(), repr(pharm_txt))
    cjk_txt = rows.get("IMG_0102.jpg", ("",))[0]
    check("Chinese sign recognised", "營業" in cjk_txt or "营业" in cjk_txt, repr(cjk_txt))
    check("plain photos have no text", not rows.get("IMG_0104.jpg", ("x",))[0].strip())

    # Re-index: unchanged files are not read again; an edited one is.
    calls = []
    real = photo_ocr.load_image_for_ocr
    photo_ocr.load_image_for_ocr = lambda p: (calls.append(p), real(p))[1]
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=False)
    check("unchanged files not re-read", not calls, str([os.path.basename(c) for c in calls]))
    _sign(p_a, ["EXIT"], bg=(20, 120, 20))
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=False)
    check("edited file read again", [os.path.basename(c) for c in calls] == ["IMG_0104.jpg"], str([os.path.basename(c) for c in calls]))
    photo_ocr.load_image_for_ocr = real

    # A recogniser failure stores nothing (read again next time); five in a
    # row stop the pass. An unreadable file is remembered for this version.
    real_rec = photo_ocr.recognize_text
    photo_ocr.recognize_text = lambda img: None
    _sign(p_b, ["BAKERY"], bg=(90, 60, 30))
    conn.execute("UPDATE semantic_index SET ocr_sig = NULL")
    conn.commit()
    idx.build_index(files, run_face_scan=False, run_semantic_embeddings=False)
    sigs = [r[0] for r in conn.execute("SELECT ocr_sig FROM semantic_index")]
    check("recogniser failure stores no result", all(s_ is None for s_ in sigs), str(sigs))
    photo_ocr.recognize_text = real_rec
    _plain(p_b, 2)

    # Catch-up for a library indexed before OCR: index_photo_text reads them.
    # With the slow-photo threshold at 0, every photo is logged with its
    # load / recognise split (the diagnostic for slow passes).
    import logging

    import semantic_search as _ss

    class _Grab(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    grab = _Grab()
    logging.getLogger("semantic_search").addHandler(grab)
    old_slow = _ss.OCR_SLOW_PHOTO_S
    _ss.OCR_SLOW_PHOTO_S = 0.0
    n = idx.index_photo_text(files)
    _ss.OCR_SLOW_PHOTO_S = old_slow
    logging.getLogger("semantic_search").removeHandler(grab)
    slow = [ln for ln in grab.lines if "[OCR] slow photo" in ln]
    check(
        "slow photos are logged with the load/recognise split",
        len(slow) == len(files) and all("load " in ln and "recognise " in ln for ln in slow),
        slow[0] if slow else f"{len(grab.lines)} log lines",
    )
    check("catch-up reads photos not yet read", n == len(files), f"{n}/{len(files)}")
    check("catch-up then has nothing left", idx.index_photo_text(files) == 0)

    names = lambda hits: [os.path.basename(h.file_path) for h in hits]  # noqa: E731
    check("'pharmacy' finds the sign", names(idx.search_ocr_text("pharmacy", files)) == ["IMG_0101.jpg"], str(names(idx.search_ocr_text("pharmacy", files))))
    check("'invoice' finds the document", names(idx.search_ocr_text("invoice", files)) == ["IMG_0103.jpg"])
    zh = idx.search_ocr_text("營業時間", files)
    check("Chinese query finds the Chinese sign", names(zh) == ["IMG_0102.jpg"], str(names(zh)))
    check("word in no photo finds nothing", idx.search_ocr_text("bakery", files) == [])
    check("returned paths are the caller's paths", all(h.file_path in files for h in zh))

    # Hybrid ranking with a stand-in embedding (no model download needed).
    import semantic_search as SS

    dim = 8
    vecs = {p_pharm: 0, p_cjk: 1, p_doc: 2, p_a: 3, p_b: 4}
    for p, k in vecs.items():
        v = np.zeros(dim, np.float32)
        v[k] = 1.0
        conn.execute(
            "UPDATE semantic_index SET dim = ?, embedding = ?, semantic_ready = 1, model_name = ? WHERE file_path = ?",
            (dim, idx._to_blob(v), idx.model_name, idx._canonical_path(p)),
        )
    conn.execute("UPDATE semantic_index SET landmark = 'Tower Bridge' WHERE file_path = ?", (idx._canonical_path(p_b),))
    conn.commit()
    # Query vector "looks like" landscape_a (score 0.9) and a bit like the pharmacy (0.1).
    q = np.zeros(dim, np.float32)
    q[3], q[0] = 0.9, 0.1
    idx._encode_semantic_query = lambda text: [q]
    SS.semantic_embeddings_enabled = lambda: True
    hits = idx.search_text("pharmacy", files, min_score=0.20)
    check("word match rescues a photo below the threshold", "IMG_0101.jpg" in names(hits), str([(n, round(h.score, 3)) for n, h in zip(names(hits), hits)]))
    check("embedding match still listed", "IMG_0104.jpg" in names(hits))
    hits = idx.search_text("exit", files, min_score=0.20)
    top = names(hits)[:1]
    s_a = next((h.score for h in hits if h.file_path == p_a), 0)
    check("word + look: boosted above the look alone", top == ["IMG_0104.jpg"] and s_a > 0.9, f"{top} {s_a:.3f}")
    hits = idx.search_text("tower bridge", files, min_score=0.20)
    check("place name counts as words", "IMG_0105.jpg" in names(hits), str(names(hits)))
    enc_calls = []
    idx._encode_semantic_query = lambda text: (enc_calls.append(text), [q])[1]
    hits = idx.search_text("營業時間", files, min_score=0.20)
    check("non-Latin query: words only, embedding not used", names(hits) == ["IMG_0102.jpg"] and not enc_calls, f"{names(hits)} enc={enc_calls}")
    enc_calls.clear()
    hits = idx.search_text("voiture rouge dans la rue", files, min_score=0.20)
    check("Latin-script foreign query keeps the embedding", enc_calls and names(hits) == ["IMG_0104.jpg"], f"{names(hits)} enc={len(enc_calls)}")

    # Stopwords and partial matches do not rescue.
    hits = idx.search_text("the pharmacy", files, min_score=0.20)
    check("stopwords ignored ('the pharmacy' = 'pharmacy')", "IMG_0101.jpg" in names(hits))
    hits = idx.search_text("pharmacy closed", files, min_score=0.20)
    check("partial word match does not rescue", "IMG_0101.jpg" not in names(hits), str(names(hits)))
    hits = idx.search_text("dog on the beach", files, min_score=0.20)
    check("stopwords alone never rescue", names(hits) == ["IMG_0104.jpg"], str(names(hits)))
    check("whole words only ('pharm' finds nothing by text)", photo_ocr.text_match_score("pharm", "PHARMACY") == 0.0)
    check("plural matches ('hour' in '24 HOURS')", photo_ocr.text_match_score("hour", "OPEN 24 HOURS") == 1.0)
    for qq in ("taj mahal", "pizza margherita", "la sagrada familia", "coche rojo"):
        check(f"'{qq}' keeps the embedding", not photo_ocr.is_non_latin_query(qq))
    for qq in ("東京タワー", "營業時間", "Красная площадь", "สวัสดี"):
        check(f"'{qq}' answered by words", photo_ocr.is_non_latin_query(qq))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
