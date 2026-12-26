"""Reuse picture-sized NumPy and OpenCV buffers while a picture is computed (Windows).

Windows takes every large block back when it is freed and hands out the next
one as untouched pages, each of which costs a page fault on first use. One
Adjust redraw at 2560 px went through 1.5 to 1.9 GB of them. Inside
``with pooled_arrays():`` new arrays come from the Rust library's block list
instead (rust/rawviewer_core/src/buffer_pool.rs), through NumPy's own hook for
that (NEP 49). OpenCV's results are NumPy arrays, so they are covered as well.

The setting belongs to the current thread: a worker thread needs its own
``with``. Arrays may outlive the block and be freed on any thread. Without the
library, with an older one, or on macOS and Linux it does nothing.
``RAWVIEWER_BUFFER_POOL=0`` turns it off.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import threading

logger = logging.getLogger(__name__)

_NAME = b"mem_handler"  # what NumPy looks for in the capsule
_KEEP_SECONDS = 20

_lock = threading.Lock()
_state = None  # None: not looked at yet; False: not available; else (lib, capsule, set_handler)


def _limit_bytes(level: str | None = None) -> int:
    """Most idle bytes to keep: 1/24 of the memory, 256 MB to 1 GB."""
    from memory_pressure import pressure_level, sample_memory

    explicit = os.environ.get("RAWVIEWER_BUFFER_POOL_MB", "").strip()
    if explicit.isdigit():
        limit = int(explicit) << 20
    else:
        total = sample_memory().total_bytes or (8 << 30)
        limit = max(256 << 20, min(total // 24, 1 << 30))
    return {"warn": limit // 4, "critical": 0}.get(level or pressure_level(), limit)


def _load():
    global _state
    with _lock:
        if _state is not None:
            return _state
        found = False
        if os.environ.get("RAWVIEWER_BUFFER_POOL", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                found = _connect() or False
            except Exception:
                logger.debug("[POOL] not available", exc_info=True)
        _state = found
        return found


def _connect():
    from rawviewer_core_bridge import get_rust_core

    lib = get_rust_core()
    if lib is None or not hasattr(lib, "rv_pool_numpy_handler"):
        return None
    lib.rv_pool_numpy_handler.argtypes = []
    lib.rv_pool_numpy_handler.restype = ctypes.c_void_p
    lib.rv_pool_configure.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.rv_pool_configure.restype = None
    lib.rv_pool_trim.argtypes = [ctypes.c_uint64]
    lib.rv_pool_trim.restype = None
    lib.rv_pool_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.rv_pool_stats.restype = None
    handler = lib.rv_pool_numpy_handler()
    if not handler:
        return None
    from numpy._core import _multiarray_umath as core

    api = ctypes.pythonapi
    new_capsule = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)(
        ("PyCapsule_New", api))
    pointer_of = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
        ("PyCapsule_GetPointer", api))
    table = ctypes.cast(pointer_of(core._ARRAY_API, None), ctypes.POINTER(ctypes.c_void_p))
    # NumPy's C table: 304 is PyDataMem_SetHandler since 1.22 (NEP 49).
    set_handler = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object)(table[304])
    capsule = new_capsule(handler, _NAME, None)
    previous = set_handler(capsule)
    try:
        if core.get_handler_name() != "rawviewer_pool":
            raise RuntimeError("NumPy did not take the allocator")
    finally:
        set_handler(previous)
    lib.rv_pool_configure(_limit_bytes(), _KEEP_SECONDS * 1000)
    return lib, capsule, set_handler


class pooled_arrays:
    """New arrays of this thread reuse the memory of freed ones."""

    __slots__ = ("_previous",)

    def __enter__(self):
        state = _state if _state is not None else _load()
        self._previous = (state[2], state[2](state[1])) if state else None
        return self

    def __exit__(self, *_exc):
        if self._previous is not None:
            set_handler, previous = self._previous
            self._previous = None
            set_handler(previous)
        return False


def pooled(fn):
    """``fn`` with its arrays made inside ``pooled_arrays``."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with pooled_arrays():
            return fn(*args, **kwargs)

    return run


def release_idle(*, wait: bool = True) -> None:
    """Give the waiting blocks back to the system. ``wait=False`` for the UI
    thread: returning a few hundred MB takes tens of milliseconds."""
    if not _state:
        return
    trim = functools.partial(_state[0].rv_pool_trim, 0)
    if wait:
        trim()
    else:
        threading.Thread(target=trim, name="buffer-pool-release", daemon=True).start()


def apply_pressure(level: str | None = None) -> None:
    """Follow the memory pressure level: a quarter when warned, then nothing."""
    if _state:
        _state[0].rv_pool_configure(_limit_bytes(level), _KEEP_SECONDS * 1000)


def stats() -> dict:
    names = ("idle_bytes", "idle_blocks", "used_bytes", "reused", "fresh")
    if not _state:
        return dict.fromkeys(names, 0)
    out = (ctypes.c_uint64 * len(names))()
    _state[0].rv_pool_stats(out)
    return dict(zip(names, (int(v) for v in out)))
