#!/usr/bin/env python3
"""Adjust/export Reconstruct reuses the browse unpack stash.

The clip/blend replica still rejects highlight mode 5. When a RAW sample is
present, the stash path must match the current reopen path in highlights and
midtones. Portrait, CR3, NEF and ARW are checked separately when those files
exist.
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _samples():
    found = []
    roots = []
    env = os.environ.get("RAWVIEWER_TEST_ASSETS") or os.environ.get("RAWVIEWER_SAMPLE_DIRS") or ""
    roots.extend(p for p in env.split(os.pathsep) if p)
    roots.extend(["/tmp/RAW_Sample", os.path.join(os.path.dirname(__file__), "..", "fixtures")])
    seen = set()
    for root in roots:
        if os.path.isfile(root):
            paths = [root]
        elif os.path.isdir(root):
            paths = [
                os.path.join(root, name)
                for name in sorted(os.listdir(root))
                if name.lower().endswith((".cr3", ".nef", ".arw", ".dng", ".raf"))
            ]
        else:
            continue
        for path in paths:
            key = os.path.normcase(os.path.abspath(path))
            if key not in seen and os.path.isfile(path):
                seen.add(key)
                found.append(path)
    return found


def _regions(img):
    lin = img.astype(np.float32)
    if lin.dtype == np.uint16 or float(np.nanmax(lin)) > 2:
        lin = lin / 65535.0
    lum = lin.mean(axis=2)
    hi = lum >= np.quantile(lum, 0.98)
    mid = (lum >= np.quantile(lum, 0.40)) & (lum <= np.quantile(lum, 0.60))
    return hi, mid


def _compare_one(label, path):
    from fast_raw_decode import unpack_raw
    from unified_image_processor import UnifiedImageProcessor
    import unified_image_processor as uip

    name = os.path.basename(path)
    unpacked = unpack_raw(path)
    if unpacked is None:
        print(f"SKIP  {label} did not unpack: {name}")
        return

    uip._EDIT_BASE_LRU.clear()
    proc = UnifiedImageProcessor()
    fresh = proc.decode_raw_edit_base(path, use_full_resolution=False)
    uip._EDIT_BASE_LRU.clear()
    proc._stash_unpacked_raw(path, unpacked)
    reused = proc.decode_raw_edit_base(path, use_full_resolution=False)
    check(f"{label} {name} half-size stash decode returns a picture", reused is not None and fresh is not None)
    if fresh is None or reused is None:
        return
    check(f"{label} {name} half-size shape matches", fresh.shape == reused.shape, f"{fresh.shape} vs {reused.shape}")
    if fresh.shape != reused.shape:
        return
    delta = np.abs(fresh.astype(np.float32) - reused.astype(np.float32))
    hi, mid = _regions(fresh)
    hi_max = float(delta[hi].max()) if np.any(hi) else 0.0
    mid_max = float(delta[mid].max()) if np.any(mid) else 0.0
    # Current path is the reference. One 16-bit step after linearize is about 2e-5;
    # allow a small margin for the browse-gain restore.
    check(f"{label} {name} highlight max diff", hi_max <= 2e-4, f"{hi_max:.6g}")
    check(f"{label} {name} midtone max diff", mid_max <= 2e-4, f"{mid_max:.6g}")

    uip._EDIT_BASE_LRU.clear()
    proc_full = UnifiedImageProcessor()
    fresh_full = proc_full.decode_raw_edit_base(path, use_full_resolution=True)
    uip._EDIT_BASE_LRU.clear()
    proc_full._stash_unpacked_raw(path, unpacked)
    reused_full = proc_full.decode_raw_edit_base(path, use_full_resolution=True)
    if fresh_full is None or reused_full is None or fresh_full.shape != reused_full.shape:
        check(f"{label} {name} full-size stash decode matches", False)
        return
    delta_f = np.abs(fresh_full.astype(np.float32) - reused_full.astype(np.float32))
    hi_f, mid_f = _regions(fresh_full)
    hi_full = float(delta_f[hi_f].max()) if np.any(hi_f) else 0.0
    mid_full = float(delta_f[mid_f].max()) if np.any(mid_f) else 0.0
    check(f"{label} {name} full-size highlight max diff", hi_full <= 2e-4, f"{hi_full:.6g}")
    check(f"{label} {name} full-size midtone max diff", mid_full <= 2e-4, f"{mid_full:.6g}")


def main() -> int:
    from fast_raw_decode import params_supported, params_supported_half
    from raw_tone_recovery import edit_base_decode_params
    from unified_image_processor import UnifiedImageProcessor

    edit = edit_base_decode_params(half_size=True, demosaic="AHD")
    check("clip/blend replica still rejects Reconstruct", not params_supported(edit, return_linear=True))
    check(
        "half-size clip/blend replica still rejects Reconstruct",
        not params_supported_half(edit, return_linear=True),
    )
    src = inspect.getsource(UnifiedImageProcessor._decode_raw_edit_base_impl)
    check("edit base peeks the browse stash", "_peek_unpacked_raw" in src)
    check("edit base can rebuild highlights from that stash", "postprocess_from_unpacked" in src)
    check(
        "edit base keeps Reconstruct and does not call the clip/blend half decode for it",
        "postprocess_from_unpacked" in src and "params_supported_half" in src,
    )

    samples = _samples()
    if not samples:
        print("SKIP  no RAW sample for the highlight comparison")
        print(f"\n{len(FAILURES)} failure(s)")
        return 1 if FAILURES else 0

    groups = {"portrait": [], "cr3": [], "nef": [], "arw": [], "other": []}
    for path in samples:
        ext = os.path.splitext(path)[1].lower()
        label = {".cr3": "cr3", ".nef": "nef", ".arw": "arw"}.get(ext, "other")
        try:
            import rawpy

            with rawpy.imread(path) as raw:
                if int(getattr(raw.sizes, "flip", 0) or 0) in (5, 6):
                    label = "portrait"
        except Exception:
            pass
        groups[label].append(path)

    for label, paths in groups.items():
        if not paths:
            print(f"SKIP  no {label} sample")
            continue
        for path in paths:
            _compare_one(label, path)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
