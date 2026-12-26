"""Regression tests for the upgraded macOS Share & oriented JPEG payload pipeline."""

from __future__ import annotations

import io
import os
import posixpath
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image


def _make_jpeg_bytes(w: int, h: int, orientation: int | None = None) -> bytes:
    """Create a distinct asymmetric RGB JPEG so rotation is verifiable by pixel color."""
    im = Image.new("RGB", (w, h), (30, 30, 30))
    # Paint top-left corner bright red, bottom-right bright blue.
    for y in range(min(20, h)):
        for x in range(min(20, w)):
            im.putpixel((x, y), (240, 10, 10))
    for y in range(max(0, h - 20), h):
        for x in range(max(0, w - 20), w):
            im.putpixel((x, y), (10, 10, 240))
    buf = io.BytesIO()
    kwargs = {"format": "JPEG", "quality": 95}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = int(orientation)
        kwargs["exif"] = exif.tobytes()
    im.save(buf, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. share_payload tests
# ---------------------------------------------------------------------------

def test_needs_jpeg_proxy_extensions() -> None:
    from share_payload import needs_jpeg_proxy

    for raw_ext in (".NEF", ".arw", ".CR3", ".dng", ".RAF", ".ORF", ".rw2", ".tif", ".tiff"):
        assert needs_jpeg_proxy(f"/photos/IMG_0001{raw_ext}") is True
    for direct_ext in (".jpg", ".JPEG", ".png", ".heic", ".webp", ".gif"):
        assert needs_jpeg_proxy(f"/photos/IMG_0001{direct_ext}") is False
    assert needs_jpeg_proxy("/photos/noext") is True


def test_bake_exif_orientation_and_libraw_fallback() -> None:
    from share_payload import bake_exif_orientation, libraw_flip_to_exif_orientation

    assert libraw_flip_to_exif_orientation(0) == 1
    assert libraw_flip_to_exif_orientation(3) == 3
    assert libraw_flip_to_exif_orientation(5) == 8
    assert libraw_flip_to_exif_orientation(6) == 6

    # Normal orientation=1 returns original bytes untouched (no re-compression).
    raw_normal = _make_jpeg_bytes(120, 80, orientation=1)
    out_normal = bake_exif_orientation(raw_normal)
    assert out_normal == raw_normal, "Orientation=1 JPEG should not be re-compressed"

    # Orientation=6 (90° CW): 120x80 must become upright 80x120 with Orientation=1.
    raw_rot6 = _make_jpeg_bytes(120, 80, orientation=6)
    out_rot6 = bake_exif_orientation(raw_rot6)
    with Image.open(io.BytesIO(out_rot6)) as im:
        assert im.size == (80, 120), f"Expected (80, 120), got {im.size}"
        exif = im.getexif()
        assert int(exif.get(274, 1) or 1) == 1, f"Orientation tag not reset: {exif.get(274)}"
        # Original top-left red corner rotates 90° CW -> top-right!
        r, g, b = im.getpixel((70, 8))
        assert r > 180 and b < 80, f"Unexpected top-right pixel after 90° CW: {(r, g, b)}"

    # Missing EXIF tag + LibRaw fallback_orientation=8 (90° CCW): 120x80 -> 80x120.
    raw_no_exif = _make_jpeg_bytes(120, 80, orientation=None)
    out_fb8 = bake_exif_orientation(raw_no_exif, fallback_orientation=8)
    with Image.open(io.BytesIO(out_fb8)) as im:
        assert im.size == (80, 120), f"Expected (80, 120) from fallback=8, got {im.size}"
        # Original top-left red corner rotates 90° CCW -> bottom-left!
        r, g, b = im.getpixel((8, 110))
        assert r > 180 and b < 80, f"Unexpected bottom-left pixel after 90° CCW: {(r, g, b)}"

    # max_long_edge downscale works cleanly.
    out_small = bake_exif_orientation(raw_normal, max_long_edge=60)
    with Image.open(io.BytesIO(out_small)) as im:
        assert max(im.size) == 60


def test_prepare_jpeg_proxies_friendly_names_and_cleanup() -> None:
    from macos_share import cleanup_share_temps
    from share_payload import prepare_jpeg_proxies

    with tempfile.TemporaryDirectory() as td:
        d1 = os.path.join(td, "roll1")
        d2 = os.path.join(td, "roll2")
        os.makedirs(d1)
        os.makedirs(d2)
        p1 = os.path.join(d1, "DSC_1234.jpg")
        p2 = os.path.join(d2, "DSC_1234.jpg")
        with open(p1, "wb") as fh:
            fh.write(_make_jpeg_bytes(100, 60, orientation=6))
        with open(p2, "wb") as fh:
            fh.write(_make_jpeg_bytes(100, 60, orientation=1))

        jpegs, temp_dirs = prepare_jpeg_proxies([p1, p2], apply_edits=False)
        assert len(jpegs) == 2 and len(temp_dirs) == 1
        assert os.path.basename(jpegs[0]) == "DSC_1234.jpg"
        assert os.path.basename(jpegs[1]) == "DSC_1234_2.jpg"
        # First photo had EXIF orientation=6 -> baked upright to (60, 100)
        with Image.open(jpegs[0]) as im:
            assert im.size == (60, 100)

        cleanup_share_temps(temp_dirs)
        assert not os.path.exists(temp_dirs[0]), "Temp share directory was not cleaned up"


# ---------------------------------------------------------------------------
# 2. macos_share tests
# ---------------------------------------------------------------------------

def test_detect_installed_messaging_apps() -> None:
    from macos_share import detect_installed_messaging_apps

    with tempfile.TemporaryDirectory() as td:
        sys_apps = os.path.join(td, "Applications")
        usr_apps = os.path.join(td, "UserApps")
        os.makedirs(os.path.join(sys_apps, "Signal.app"))
        os.makedirs(os.path.join(sys_apps, "WhatsApp.app"))
        os.makedirs(os.path.join(usr_apps, "LINE.app"))
        os.makedirs(os.path.join(usr_apps, "Telegram Desktop.app"))
        os.makedirs(os.path.join(usr_apps, "WhatsApp.app"))  # duplicate in ~/Applications

        found = detect_installed_messaging_apps([sys_apps, usr_apps])
        names = [a.name for a in found]
        assert names == ["WhatsApp", "LINE", "Signal", "Telegram"], f"Unexpected order/set: {names}"
        # First match (/Applications) wins for WhatsApp
        assert found[0].app_path == os.path.join(sys_apps, "WhatsApp.app")


def test_service_jpeg_policy_and_airdrop_jxa_script() -> None:
    from macos_share import build_airdrop_jxa_script, service_prefers_jpeg

    for title in ("Messages", "WhatsApp", "LINE", "Signal", "Telegram", "WeChat", "Notes", "Slack"):
        assert service_prefers_jpeg(title) is True, f"Expected JPEG preference for {title}"
    for title in ("Mail", "Add to Photos", "AirDrop"):
        assert service_prefers_jpeg(title) is False, f"Expected original allowed for {title}"

    native_abspath, os.path.abspath = os.path.abspath, posixpath.abspath  # Mac paths, on any system
    try:
        script = build_airdrop_jxa_script(["/tmp/a photo's \"name\".jpg"], timeout_sec=60.0)
    finally:
        os.path.abspath = native_abspath
    assert "NSApplicationActivationPolicyAccessory" in script
    assert "RAWViewerAirDropDelegate" in script
    assert "sharingService:didShareItems:" in script
    assert "sharingService:didFailToShareItems:error:" in script
    assert '/tmp/a photo\'s \\"name\\".jpg' in script


def test_darwin_native_services_and_pasteboard() -> None:
    if sys.platform != "darwin":
        return

    from AppKit import NSArray, NSPasteboard, NSSharingService
    from macos_share import (
        MessagingAppTarget,
        copy_jpegs_to_macos_pasteboard,
        discover_native_share_services,
        get_jpeg_probe_url,
        is_airdrop_service,
        is_messages_service,
        safe_service_title,
        share_to_messaging_app,
    )

    # 1. Probe services with 1x1 JPEG probe URL
    probe_url = get_jpeg_probe_url()
    assert probe_url is not None
    items = NSArray.arrayWithArray_([probe_url])
    services = discover_native_share_services(items)
    titles = [safe_service_title(s) for s in services]
    assert len(titles) == len({t.lower() for t in titles}), f"Duplicate services: {titles}"
    assert not any(is_airdrop_service(s) for s in services), "AirDrop should be separated from native list"
    assert any(is_messages_service(s) for s in services), f"Messages missing from services: {titles}"

    # 2. AirDrop detection works safely without NSUnknownKeyException
    ad = NSSharingService.sharingServiceNamed_("com.apple.share.AirDrop.send")
    assert ad is not None and is_airdrop_service(ad) is True

    # 3. Isolated NSPasteboard test (never touches generalPasteboard)
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "one.jpg")
        p2 = os.path.join(td, "two.jpg")
        with open(p1, "wb") as fh:
            fh.write(_make_jpeg_bytes(64, 48, orientation=1))
        with open(p2, "wb") as fh:
            fh.write(_make_jpeg_bytes(64, 48, orientation=1))

        pb = NSPasteboard.pasteboardWithUniqueName()
        try:
            assert copy_jpegs_to_macos_pasteboard([p1], pasteboard=pb) is True
            pb_types = set(pb.types() or [])
            assert "public.file-url" in pb_types, f"Missing file-url in {pb_types}"
            assert "public.jpeg" in pb_types, f"Missing jpeg in {pb_types}"
            assert "public.tiff" in pb_types, f"Missing tiff promise in {pb_types}"

            target = MessagingAppTarget("Signal", "/Applications/Signal.app")
            ok, msg = share_to_messaging_app(target, [p1, p2], pasteboard=pb, launch=False)
            assert ok is True
            assert "2 JPEGs copied & Signal opened" in msg
        finally:
            pb.releaseGlobally()


def main() -> int:
    tests = [
        test_needs_jpeg_proxy_extensions,
        test_bake_exif_orientation_and_libraw_fallback,
        test_prepare_jpeg_proxies_friendly_names_and_cleanup,
        test_detect_installed_messaging_apps,
        test_service_jpeg_policy_and_airdrop_jxa_script,
        test_darwin_native_services_and_pasteboard,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print("\nPASS t_macos_share")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
