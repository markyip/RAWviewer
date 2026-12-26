"""HTTPS certificate setup for bundled Python (PyInstaller) and urllib downloads."""

from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import urllib.request

_CONFIGURED = False


def configure_ssl_certificates() -> bool:
    """Point stdlib SSL and common HTTP clients at certifi's CA bundle."""
    global _CONFIGURED
    if _CONFIGURED:
        return True
    try:
        import certifi
    except ImportError:
        return False

    cafile = certifi.where()
    if not cafile or not os.path.isfile(cafile):
        return False

    os.environ.setdefault("SSL_CERT_FILE", cafile)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", cafile)
    os.environ.setdefault("CURL_CA_BUNDLE", cafile)
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=cafile)
    _CONFIGURED = True
    return True


def urlretrieve(
    url: str,
    dest_path: str,
    *,
    timeout: int = 120,
    user_agent: str = "RAWviewer",
    progress=None,
    sha256: str = "",
) -> None:
    """Download *url* to *dest_path* using certifi when available.

    ``progress(done_bytes, total_bytes)`` is called as data arrives (total is 0
    when unknown); raising from it stops the download. With ``sha256`` the file
    only appears under its name once it is complete and matches.
    """
    if sha256:
        part = dest_path + ".part"
        try:
            urlretrieve(url, part, timeout=timeout, user_agent=user_agent, progress=progress)
            with open(part, "rb") as fh:
                got = hashlib.file_digest(fh, "sha256").hexdigest()
            if got != sha256.lower():
                raise ValueError(f"{url} does not match its expected SHA-256")
            os.replace(part, dest_path)
        finally:
            if os.path.exists(part):
                os.remove(part)
        return
    configure_ssl_certificates()
    parent = os.path.dirname(dest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        with open(dest_path, "wb") as out:
            if progress is None:
                shutil.copyfileobj(resp, out)
                return
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(256 * 1024):
                out.write(chunk)
                done += len(chunk)
                progress(done, total)
