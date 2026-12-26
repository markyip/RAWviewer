#!/usr/bin/env python3
"""safe_print must survive a console that cannot encode the message."""
from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


class _Cp1252Stream(io.TextIOBase):
    encoding = "cp1252"

    def __init__(self):
        self.chunks = []

    def write(self, s):
        s.encode(self.encoding)
        self.chunks.append(s)
        return len(s)

    def flush(self):
        return None


def _exercise(mod_name):
    import importlib

    mod = importlib.import_module(mod_name)
    stream = _Cp1252Stream()
    old = sys.stdout
    sys.stdout = stream
    try:
        mod.safe_print("照片", force=True)
        check(f"{mod_name}.safe_print survives cp1252", True)
        check(
            f"{mod_name}.safe_print writes a replacement",
            any(stream.chunks),
            repr(stream.chunks),
        )
    except Exception as exc:
        check(f"{mod_name}.safe_print survives cp1252", False, repr(exc))
    finally:
        sys.stdout = old

    err = _Cp1252Stream()
    old_err = sys.stderr
    sys.stderr = err
    try:
        mod.safe_print_err("照片")
        check(f"{mod_name}.safe_print_err survives cp1252", True)
    except Exception as exc:
        check(f"{mod_name}.safe_print_err survives cp1252", False, repr(exc))
    finally:
        sys.stderr = old_err


def main() -> int:
    _exercise("rawviewer_app.env")
    # main.py is heavy; the helper lives there too and must stay in sync.
    src = open(os.path.join(os.path.dirname(__file__), "..", "..", "src", "main.py"), encoding="utf-8").read()
    check("main.safe_print catches UnicodeEncodeError", "except UnicodeEncodeError:" in src)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
