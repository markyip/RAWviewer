"""LibRaw-unsupported RAWs keep their embedded preview instead of showing a grey tile.

An undersized preview is normally discarded so a bigger one can be built by
demosaicing. When a file has failed LibRaw demosaic and been registered in
``processor.is_libraw_unsupported()``, the embedded JPEG is the best available
and must be kept. Nikon HE/HE* NEFs now go directly to LibRaw (no proactive
NEF-specific bypass).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


class _FakeProcessor:
    """Stands in for UnifiedImageProcessor's registry lookup."""

    def __init__(self, registered=()):
        self._registered = {os.path.normcase(os.path.abspath(p)) for p in registered}

    def is_libraw_unsupported(self, file_path):
        return os.path.normcase(os.path.abspath(file_path)) in self._registered


def main() -> int:
    import image_load_manager as ilm

    known = "/tmp/already-failed.CR3"
    check(
        "a path already registered unsupported is spared",
        ilm._preview_is_best_possible(_FakeProcessor([known]), known),
    )
    check(
        "an ordinary RAW is not spared (a better preview may exist)",
        not ilm._preview_is_best_possible(_FakeProcessor(), "/tmp/ordinary.CR3"),
    )
    check(
        "NEF files go through LibRaw like ordinary RAWs (no proactive bypass)",
        not ilm._preview_is_best_possible(_FakeProcessor(), "/tmp/shot-he.NEF"),
    )
    check(
        "NEF-specific _HE_PREVIEW_ONLY_CACHE removed",
        not hasattr(ilm, "_HE_PREVIEW_ONLY_CACHE"),
    )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
