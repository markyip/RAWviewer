#!/usr/bin/env python3
"""Phase A: TIFF watermark failure, one Smart Refine worker, dead gallery path gone."""
from __future__ import annotations

import inspect
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import raw_edit_pipeline as pipeline
    from raw_adjustments import DEFAULT_ADJUSTMENTS

    base = np.full((32, 48, 3), 0.2, np.float32)
    real = pipeline._watermark_uint8

    def boom(*_a, **_k):
        raise RuntimeError("watermark failed")

    pipeline._watermark_uint8 = boom
    try:
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "marked.tif")
            try:
                pipeline.export_adjusted_tiff16(
                    base,
                    dict(DEFAULT_ADJUSTMENTS),
                    out,
                    watermark_text="MARK",
                    source_path="",
                    copy_metadata=False,
                )
                check("TIFF watermark failure fails the export", False)
            except RuntimeError:
                check("TIFF watermark failure fails the export", not os.path.exists(out))
    finally:
        pipeline._watermark_uint8 = real

    cache = pipeline.PreviewStageCache()
    adj = dict(DEFAULT_ADJUSTMENTS)
    first = pipeline.render_adjust_preview_uint8(base, adj, cache)
    check("preview encode cache starts with a generation", hasattr(cache, "display_generation"))
    again = pipeline.render_adjust_preview_uint8(base, adj, cache)
    check("an unchanged preview reuses the encode", again is first)
    changed = pipeline.render_adjust_preview_uint8(base, dict(adj, Exposure2012=0.8), cache)
    check(
        "a display rewrite is not answered from the old encode",
        changed is not first and not np.array_equal(changed, first),
    )
    src = open(pipeline.__file__, encoding="utf-8").read()
    check("encode cache no longer samples three pixels", "display[0, 0, 0]" not in src)
    check("encode cache keys on display generation", "display_generation" in src)

    import main as mainmod

    src = inspect.getsource(mainmod.RAWImageViewer._start_smart_refine_worker)
    done = inspect.getsource(mainmod.RAWImageViewer._on_smart_refine_finished)
    check("Smart Refine starts only one worker", "_smart_refine_running" in src)
    check("a waiting Smart Refine request runs after the worker", "_smart_refine_restart" in done)

    gallery = inspect.getsource(mainmod.RAWImageViewer)
    check("old gallery row builder is gone", "def _add_gallery_row(" not in gallery)
    check("old gallery pixmap loader is gone", "def _get_gallery_pixmap(" not in gallery)
    check(
        "old simple gallery thumbnail loader is gone",
        "def _load_gallery_thumbnail_simple(" not in gallery,
    )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
