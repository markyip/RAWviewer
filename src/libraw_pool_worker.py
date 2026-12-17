"""LibRaw process-pool worker entry (plain Python, not the GUI .app).

macOS ``ProcessPoolExecutor`` with the default spawn target re-executes the
frozen RAWviewer.app (splash / Qt / heavy imports). Point the pool at this
module via ``RAWVIEWER_PROCESS_POOL_PYTHON`` (a real ``python3`` / pixi
interpreter) so workers stay lightweight:

    RAWVIEWER_USE_PROCESS_POOL=1 \\
    RAWVIEWER_PROCESS_POOL_PYTHON="$(pwd)/.pixi/envs/default/bin/python" \\
      ./scripts/Launch/macos/launch_dev_full.sh

Dev (non-frozen) launches already use the interpreter as ``sys.executable``;
this module is the documented spawn target for frozen macOS packages and for
explicit helper wiring in ``image_load_manager``.
"""

from __future__ import annotations

import os
import sys


def _ensure_src_on_path() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)


def recommended_pool_worker_omp_threads(
    worker_count: int,
    *,
    cpu_count: int | None = None,
) -> int:
    """Compute per-worker ``OMP_NUM_THREADS`` for the LibRaw ProcessPool.

    Prevents ``N_workers * OMP_NUM_THREADS`` OpenMP oversubscription (e.g.
    15 workers * 8 threads = 120 threads on a 16-core Windows machine) while
    still giving small pools intra-decode parallelism.
    """
    cores = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 4)))
    workers = max(1, int(worker_count))
    return max(1, min(4, cores // workers))


def init_pool_worker_omp(worker_count: int) -> int:
    """ProcessPoolExecutor initializer: cap ``OMP_NUM_THREADS`` before rawpy loads.

    Respects explicit user-supplied ``OMP_NUM_THREADS`` (flagged via
    ``RAWVIEWER_OMP_USER_SET=1``) and ``RAWVIEWER_POOL_OMP_THREADS``.
    """
    override = os.environ.get("RAWVIEWER_POOL_OMP_THREADS", "").strip()
    if override:
        try:
            threads = max(1, min(16, int(override)))
            os.environ["OMP_NUM_THREADS"] = str(threads)
            return threads
        except ValueError:
            pass
    if os.environ.get("RAWVIEWER_OMP_USER_SET", "").strip() == "1":
        try:
            return int(os.environ.get("OMP_NUM_THREADS", "1"))
        except ValueError:
            return 1
    threads = recommended_pool_worker_omp_threads(worker_count)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    return threads


def main() -> int:
    _ensure_src_on_path()
    # Import only what decode workers need — never Qt / main window.
    from unified_image_processor import decode_raw_file  # noqa: F401

    print("libraw_pool_worker ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
