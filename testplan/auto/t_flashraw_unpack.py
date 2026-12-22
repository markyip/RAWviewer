"""FlashRaw (RAWVIEWER_FLASHRAW) gives the same unpacked photo as LibRaw.

Off by default and never loaded then. When on, everything `unpack_raw`
returns (sensor values, black, white, colour scaling, matrix) and the finished
picture must be identical to LibRaw's, and damaged files and formats that cannot be
checked must go to LibRaw. Uses one photo per camera from ../Canon_Sample or the folder in
RAWVIEWER_TEST_RAWS; the parts that need photos are skipped without them.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def samples(flashraw) -> list[tuple[str, str, Path]]:
    folder = Path(os.environ.get("RAWVIEWER_TEST_RAWS") or ROOT.parent / "Canon_Sample")
    found = {}
    for p in sorted(folder.glob("*")) if folder.is_dir() else ():
        if p.suffix.lower() not in (".arw", ".cr3", ".nef"):
            continue
        try:
            with flashraw.open(p) as raw:
                key = (raw.metadata.camera.model, raw.frame_info.compression)
        except Exception:
            continue
        found.setdefault(key, p)
    return [(*k, p) for k, p in found.items()]


def lossless(path: Path):
    """The checker for a lossless NEF, or None."""
    import rawpy

    from nikon_check import LosslessNef

    with rawpy.imread(str(path)) as raw:
        return LosslessNef.read(str(path), raw.sizes.raw_height, raw.sizes.raw_width)


def damaged(unpack, path: Path) -> None:
    """Damage FlashRaw itself does not report must not reach the picture."""
    data, coded = path.read_bytes(), lossless(path)._coded
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / path.name
        for name, size in (("20 wrong bytes", 20), ("4 KB of zeros", 4096)):
            at = coded.offset + coded.size // 3
            bad = bytearray(data)
            bad[at : at + size] = bytes(size) if size > 20 else rng.bytes(size)
            copy.write_bytes(bad)
            out, fast = unpack(copy, "1")
            check(f"lossless NEF with {name} is refused", out is None and not fast)
        same = 0
        for _ in range(6):
            bad = bytearray(data)
            bad[coded.offset + int(rng.integers(coded.size))] ^= 1 << int(rng.integers(8))
            copy.write_bytes(bad)
            a, _ = unpack(copy, "0")
            b, _ = unpack(copy, "1")
            same += (a is None and b is None) or (
                a is not None and b is not None and np.array_equal(a.mosaic, b.mosaic)
            )
        check("lossless NEF with one flipped bit: same outcome as LibRaw", same == 6)


def main() -> int:
    env = {k: v for k, v in os.environ.items() if k != "RAWVIEWER_FLASHRAW"}
    code = (
        "import sys; sys.path.insert(0, 'src'); import flashraw_unpack as f;"
        "assert f.read_sensor('x.ARW', None) is None; assert 'flashraw' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    check("off by default, package not loaded", done.returncode == 0, done.stderr[-300:])

    try:
        import flashraw
    except ImportError:
        print("SKIP: flashraw is not installed on this platform")
        return 1 if FAILURES else 0
    import fast_raw_decode as frd
    import flashraw_unpack as fu

    check("installed version is the checked one", flashraw.__version__ == fu.VERSION, flashraw.__version__)

    used = []
    real = fu.read_sensor

    def spy(path, opened):
        out = real(path, opened)
        used.append(out is not None)
        return out

    def unpack(path, mode):
        os.environ["RAWVIEWER_FLASHRAW"] = mode
        used.clear()
        # Both runs start without the white balance verdicts of the other.
        frd._WB_CORRECTION_CACHE.clear()
        frd._WB_MODEL_VERDICT.clear()
        frd._UNPACK_UNSUPPORTED.clear()
        try:
            return frd.unpack_raw(str(path)), any(used)
        finally:
            os.environ.pop("RAWVIEWER_FLASHRAW", None)

    photos = samples(flashraw)
    if not photos:
        print("SKIP: no sample photos (set RAWVIEWER_TEST_RAWS)")
    fu.read_sensor = spy
    try:
        by_format, seen = {}, set()
        for camera, compression, path in photos:
            by_format.setdefault(compression, path)
            a, _ = unpack(path, "0")
            b, fast = unpack(path, "1")
            name = f"{camera} {compression}"
            if a is None:
                check(f"{name}: LibRaw's refusal stands", b is None)
                continue
            if compression == "nikon-huffman" and not fast:
                # Lossy compression, which nikon_check cannot check.
                print(f"  --   {name}: left to LibRaw")
                continue
            seen.add(compression)
            check(f"{name}: read by FlashRaw", fast and b is not None)
            if b is None:
                continue
            bad = [
                f for f in ("mosaic", "pattern", "black", "white", "pat_str")
                if not np.array_equal(getattr(a, f), getattr(b, f))
            ]
            bad += [f for f in ("scale_mul", "rgb_cam")
                    if not np.allclose(getattr(a, f), getattr(b, f), rtol=1e-6, atol=1e-6)]
            check(f"{name}: same sensor data and colour", not bad, ", ".join(bad))
            check(f"{name}: same picture",
                  np.array_equal(frd.decode_half_from_unpacked(a), frd.decode_half_from_unpacked(b)))

        with tempfile.TemporaryDirectory() as tmp:
            for compression, path in by_format.items():
                data = path.read_bytes()
                cut = Path(tmp) / f"cut{path.suffix}"
                cut.write_bytes(data[: int(len(data) * 0.7)])
                _, fast = unpack(cut, "1")
                check(f"{compression}: a file cut short goes to LibRaw", not fast)
        if "nikon-huffman" in seen:
            damaged(unpack, next(p for _, c, p in photos if c == "nikon-huffman" and lossless(p)))
        if "nikon-huffman" in by_format:
            check("some lossless NEFs are read by FlashRaw", "nikon-huffman" in seen)

        if photos:
            path = next(iter(by_format.values()))
            saved = fu.VERSION
            fu.VERSION, fu._module, fu._module_tried = "0.0.0", None, False
            try:
                out, fast = unpack(path, "1")
                check("another version is ignored, LibRaw used", out is not None and not fast)
            finally:
                fu.VERSION, fu._module, fu._module_tried = saved, None, False
    finally:
        fu.read_sensor = real

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
