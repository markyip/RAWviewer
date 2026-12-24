"""Keep stdout for protocol messages only.

A stray ``print`` in a decoder, or output from native code, would corrupt the
stream and disconnect the assistant, so both are sent to stderr instead.
Imports nothing heavy: call it before the rest of the server is imported.
"""

from __future__ import annotations

import os
import sys

_stream = None


def claim_stdout():
    """Return the real stdout (binary) and point everything else at stderr."""
    global _stream
    if _stream is None:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        _stream = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    return _stream
