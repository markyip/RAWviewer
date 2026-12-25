"""Download model files from the Hugging Face Hub with the standard library."""

from __future__ import annotations

import hashlib
import http.client
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

ATTEMPTS = 5
RETRY_SECONDS = 2.0


def hub_url(repo: str, revision: str, name: str) -> str:
    base = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/") or "https://huggingface.co"
    return f"{base}/{repo}/resolve/{revision}/{urllib.parse.quote(name)}"


def download_from_hub(
    repo: str,
    revision: str,
    name: str,
    dest: str,
    *,
    sha256: Optional[str] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> None:
    """Save ``name`` as ``dest``. ``progress`` gets 0.0-1.0.

    A dropped connection goes on from where it stopped. ``dest`` only appears once
    the file is complete, and matches ``sha256`` if that is given.
    """
    from ssl_certs import configure_ssl_certificates

    configure_ssl_certificates()
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    done = total = 0
    digest = hashlib.sha256()
    try:
        with open(part, "wb") as out:
            for attempt in range(1, ATTEMPTS + 1):
                request = urllib.request.Request(
                    hub_url(repo, revision, name), headers={"User-Agent": "RAWviewer"}
                )
                token = os.environ.get("HF_TOKEN", "").strip()
                if token:
                    # Only for the Hub itself, not for the server it redirects to.
                    request.add_unredirected_header("Authorization", f"Bearer {token}")
                if done:
                    request.add_header("Range", f"bytes={done}-")
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if done and response.status != 206:  # starts over
                            out.seek(0)
                            out.truncate()
                            done, digest = 0, hashlib.sha256()
                        length = response.headers.get("Content-Length")
                        total = done + int(length) if length else 0
                        while chunk := response.read(1 << 18):
                            out.write(chunk)
                            digest.update(chunk)
                            done += len(chunk)
                            if progress and total:
                                progress(min(1.0, done / total))
                    if total and done != total:
                        raise ConnectionError(f"got {done} of {total} bytes")
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code < 500 and exc.code != 429 or attempt == ATTEMPTS:
                        raise
                except (OSError, http.client.HTTPException) as exc:
                    if getattr(exc, "errno", None) == 28 or attempt == ATTEMPTS:  # 28: disk full
                        raise
                time.sleep(RETRY_SECONDS)
        if sha256 and digest.hexdigest() != sha256.lower():
            raise RuntimeError(f"{os.path.basename(dest)} failed SHA-256 verification")
        os.replace(part, dest)
    finally:
        try:
            os.remove(part)
        except OSError:
            pass
