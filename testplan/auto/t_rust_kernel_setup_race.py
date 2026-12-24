#!/usr/bin/env python3
"""Two threads using a Rust kernel for the first time must both get a working one.

ctypes makes a new function object for every first lookup and keeps the last.
When a slow thread's object replaced the one a faster thread had set up, every
later call failed ("Don't know how to convert parameter 4") until a restart,
and saved edits were silently not applied.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

import rust_mask_kernels as kernels

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


NAME = "rv_clip_f32"


class Function:
    argtypes = None


class Library:
    """Looks functions up as ctypes does; the first thread to ask is the slowest."""

    def __init__(self):
        self.lookups = 0

    def __getattr__(self, name):
        if name != NAME:
            raise AttributeError(name)
        self.lookups += 1
        fn = Function()
        time.sleep(0.3 if self.lookups == 1 else 0.05)
        setattr(self, name, fn)
        return fn


library = Library()
real_library = kernels.get_rust_core
kernels.get_rust_core = lambda: library
got = []
threads = [threading.Thread(target=lambda: got.append(kernels._fn(NAME))) for _ in range(4)]
for t in threads:
    t.start()
    time.sleep(0.01)
for t in threads:
    t.join(10)
check("every thread got a function", len(got) == 4 and None not in got)
check("each one is ready to use", all(f is not None and f.argtypes for f in got))
check("and so is the one for later calls", bool(kernels._fn(NAME).argtypes))
check("a function the library lacks is reported missing", kernels._fn("rv_luma3_f32") is None)

# The same start with the real library, in a fresh state.
kernels.get_rust_core = real_library
for state in ("_ready", "_configured"):
    getattr(kernels, state, set()).clear()
if real_library() is None:
    print("SKIP  real library not built")
else:
    photo = np.linspace(-1, 2, 60000, dtype=np.float32)
    expected, wrong = np.clip(photo, 0.0, 1.0), []
    start = threading.Barrier(8)

    def use():
        try:
            start.wait(10)
            for _ in range(20):
                if not np.array_equal(kernels.clip(photo, 0.0, 1.0), expected):
                    wrong.append("different result")
        except Exception as exc:
            wrong.append(repr(exc))

    threads = [threading.Thread(target=use) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    check("eight threads at once get the right result", not wrong, wrong[:1])

print(f"\n{len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)
