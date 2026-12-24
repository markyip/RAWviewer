#!/usr/bin/env python3
"""A full decode that ends at once must not block every later one.

The load queue recorded a RAW decode as "in flight" after starting it. A task
that was cancelled (opening the editor cancels the current load) or already
cached could finish first, so its record was added too late to be removed. With
one decode allowed at a time nothing could start again: closing the editor left
"Switching to Preview..." on screen for good.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication

app = QCoreApplication.instance() or QCoreApplication(sys.argv)

import image_load_manager as ilm

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


started = []


class InstantWorker:
    """Stands in for a decode that has nothing left to do."""

    def __init__(self, task, manager):
        self.task, self.manager = task, manager

    def run(self):
        started.append(self.task.file_path)
        self.manager._task_finished(self.task)


class Pool:
    """Runs each worker to its end on another thread before tryStart returns."""

    accept = True

    def maxThreadCount(self):
        return 2

    def activeThreadCount(self):
        return 0

    def tryStart(self, worker):
        if not self.accept:
            return False
        thread = threading.Thread(target=worker.run)
        thread.start()
        thread.join(10)
        return True


manager = ilm.ImageLoadManager(max_workers=2)
real_pools = (manager._thread_pool, manager._current_thread_pool)
real_worker = ilm.ImageLoadWorker
try:
    ilm.ImageLoadWorker = InstantWorker
    pool = Pool()
    manager._thread_pool = manager._current_thread_pool = pool
    manager._raw_load_limit = 1

    def request(name):
        manager.load_image(
            name, priority=ilm.Priority.CURRENT, stages={"full"}, bypass_cache=True
        )

    request("first.ARW")
    check("a decode that ends at once leaves no record", not manager._demosaic_in_flight)
    request("second.ARW")
    check("the next full decode still starts", started == ["first.ARW", "second.ARW"])

    pool.accept = False
    request("third.ARW")
    check("a decode the pool refused leaves no record", not manager._demosaic_in_flight)
    check("and holds no slot", not manager._raw_slot_holders)
    pool.accept = True
    manager._schedule_next_task()
    check("it starts once the pool has room", started[-1] == "third.ARW")
finally:
    ilm.ImageLoadWorker = real_worker
    manager._thread_pool, manager._current_thread_pool = real_pools

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.stdout.flush()
os._exit(1 if failures else 0)
