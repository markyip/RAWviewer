#!/usr/bin/env python3
"""Creative .cube LUT parse / apply smoke tests."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _write_identity_cube(path: str, size: int = 3) -> None:
    lines = [f"TITLE \"Identity\"", f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(
                    f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}"
                )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_scale_cube(path: str, scale, size: int = 5) -> None:
    sr, sg, sb = scale
    lines = [f'TITLE "Scale"', f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(
                    f"{min(1.0, sr * r / (size - 1)):.6f} "
                    f"{min(1.0, sg * g / (size - 1)):.6f} "
                    f"{min(1.0, sb * b / (size - 1)):.6f}"
                )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _look(c):
    return np.clip(np.stack([c[..., 0] ** 1.2 * 0.9 + 0.04, c[..., 1] * 0.8 + c[..., 2] * 0.15 + 0.02,
                             c[..., 2] ** 0.8 * 0.85 + c[..., 0] * 0.1], -1), 0, 1)


def _check_conversions(td: str) -> None:
    """HaldCLUT and .3dl files become .cube files that do the same."""
    import cv2
    import raw_lut
    from raw_lut import apply_cube_lut, import_lut_file, load_managed_lut, managed_lut_path

    lib = os.path.join(td, "library")
    os.makedirs(lib)
    raw_lut.luts_dir = lambda: lib
    rgb = np.random.default_rng(5).random((60, 60, 3)).astype(np.float32)
    want = _look(rgb)

    def write_hald(name, level, bits):
        n = level * level
        a = np.linspace(0, 1, n)
        b, g, r = np.meshgrid(a, a, a, indexing="ij")
        pic = _look(np.stack([r, g, b], -1)).reshape(level**3, level**3, 3)
        path = os.path.join(td, name)
        peak = 2**bits - 1
        cv2.imwrite(path, np.round(pic[..., ::-1] * peak).astype(np.uint16 if bits == 16 else np.uint8))
        return path

    def write_3dl(name, head="", tail="", n=17):
        a = np.linspace(0, 1, n)
        r, g, b = np.meshgrid(a, a, a, indexing="ij")  # blue fastest
        rows = _look(np.stack([r, g, b], -1)).reshape(-1, 3)
        path = os.path.join(td, name)
        with open(path, "w") as f:
            f.write(head + " ".join(str(round(i * 1023 / (n - 1))) for i in range(n)) + "\n")
            f.write("\n".join("%d %d %d" % tuple(np.round(v * 4095)) for v in rows) + "\n" + tail)
        return path

    for src in (
        write_hald("eight bit.png", 8, 8), write_hald("sixteen.PNG", 8, 16), write_hald("big.png", 12, 8),
        write_3dl("plain.3dl"), write_3dl("flame.3dl", "3DMESH\nMesh 4 12\n", "LUT8\ngamma 1.0\n"),
    ):
        name = import_lut_file(src)
        lut = load_managed_lut(name)
        err = np.abs(apply_cube_lut(rgb, lut) - want)
        base = os.path.basename(src)
        check(f"{base}: same look as .cube", err.mean() < 0.0015 and err.max() < 0.012, f"{name} size {lut.size} mean {err.mean():.5f} max {err.max():.4f}")
        check(f"{base}: at most 65 a side", lut.size <= 65)

    check("importing it again adds nothing", import_lut_file(os.path.join(td, "plain.3dl")) == "plain.cube" and len(os.listdir(lib)) == 5)
    with open(managed_lut_path("plain.cube"), "w") as f:
        f.write("someone else's look")
    check("another look of that name is kept", import_lut_file(os.path.join(td, "plain.3dl")) == "plain (2).cube")

    # Unusual looks that are still looks.
    a = np.linspace(0, 1, 64, dtype=np.float32)
    b, g, r = np.meshgrid(a, a, a, indexing="ij")
    grey = lambda v: np.stack([v] * 3, -1)
    for label, look in (
        ("red-filter black and white", grey(0.9 * r + 0.1 * g)), ("even black and white", grey((r + g + b) / 3)),
        ("swapped channels", np.stack([b, r, g], -1)), ("negative", 1 - np.stack([r, g, b], -1)),
        ("black and white without green", grey(0.8 * r + 0.2 * b)),
    ):
        check(f"accepted: {label}", raw_lut._follows_hald_grid(look, 8))
    y, x = np.mgrid[:512, :512]
    tiles = np.dstack([(x % 64) / 63, (y % 64) / 63, (y // 64 * 8 + x // 64) / 63]).reshape(64, 64, 64, 3).astype(np.float32)
    check("not accepted: LUT drawn as 8 x 8 tiles", not raw_lut._follows_hald_grid(tiles, 8))
    for label, v in (("top to bottom", y), ("left to right", x), ("diagonal", x + y)):
        fade = grey((v / v.max()).astype(np.float32)).reshape(64, 64, 64, 3)
        check(f"not accepted: fade {label}", not raw_lut._follows_hald_grid(fade, 8))

    def refused(label, path):
        before = sorted(os.listdir(lib))
        try:
            import_lut_file(path)
            ok = False
        except ValueError:
            ok = sorted(os.listdir(lib)) == before
        check(f"refused: {label}", ok)

    photo = os.path.join(td, "photo.png")
    cv2.imwrite(photo, cv2.resize((np.random.default_rng(1).random((6, 6, 3)) * 255).astype(np.uint8), (512, 512)))
    refused("a 512 x 512 photo", photo)
    cv2.imwrite(photo, np.zeros((300, 400, 3), np.uint8))
    refused("any other picture", photo)
    with open(os.path.join(td, "plain.3dl")) as f:
        text = f.read()
    for label, t in (("a cut-off .3dl", text[: len(text) // 2]), ("uneven spacing", text.replace("64 ", "20 ", 1))):
        path = os.path.join(td, "bad.3dl")
        with open(path, "w") as f:
            f.write(t)
        refused(label, path)


def main() -> int:
    from raw_lut import apply_cube_lut, apply_creative_lut, parse_cube_file

    with tempfile.TemporaryDirectory() as td:
        _check_conversions(td)
        cube = os.path.join(td, "id.cube")
        _write_identity_cube(cube, 5)
        lut = parse_cube_file(cube)
        check("parse size", lut.size == 5)
        check("parse data shape", lut.data.shape == (5, 5, 5, 3))

        img = np.zeros((8, 8, 3), np.float32)
        img[..., 0] = 0.4
        img[..., 1] = 0.2
        img[..., 2] = 0.1
        out = apply_cube_lut(img, lut, amount=100.0)
        check(
            "identity LUT ≈ input",
            float(np.max(np.abs(out - img))) < 0.02,
            f"max_delta={float(np.max(np.abs(out - img))):.4f}",
        )
        half = apply_cube_lut(img, lut, amount=0.0)
        check("amount 0 is no-op", np.allclose(half, img))

        # Managed apply path with missing name is no-op.
        check(
            "missing LUT name no-op",
            np.allclose(apply_creative_lut(img, {"CreativeLUTAmount": 100.0}), img),
        )

        from raw_lut import (
            LUT_SPACE_LINEAR,
            LUT_SPACE_REC709,
            apply_lut_to_preview_uint8,
            apply_pipeline_lut_encoded,
            apply_pipeline_lut_linear,
            downscale_rgb_for_lut_preview,
            lut_preview_cache_key,
            lut_working_space,
            render_lut_chooser_previews,
        )

        check("default space Rec709", lut_working_space({}) == LUT_SPACE_REC709)
        check(
            "linear space parse",
            lut_working_space({"CreativeLUTWorkingSpace": "Linear"}) == LUT_SPACE_LINEAR,
        )
        # Without a managed name, pipeline helpers are no-ops in both spaces.
        enc = (img * 255).astype(np.uint8)
        check(
            "pipeline encoded no-op without name",
            np.array_equal(
                apply_pipeline_lut_encoded(enc, {"CreativeLUTAmount": 100}, 255.0),
                enc,
            ),
        )
        check(
            "pipeline linear no-op without name",
            np.allclose(
                apply_pipeline_lut_linear(img, {"CreativeLUTWorkingSpace": "Linear"}),
                img,
            ),
        )

        big = np.zeros((200, 120, 3), np.uint8)
        big[..., 0] = 180
        big[..., 1] = 90
        big[..., 2] = 40
        tiny = downscale_rgb_for_lut_preview(big, long_edge=80)
        check(
            "preview long edge ≤ 80",
            max(int(tiny.shape[0]), int(tiny.shape[1])) <= 80,
            f"shape={tiny.shape}",
        )
        key_a = lut_preview_cache_key("/tmp/a.nef#3", "warm.cube", 100)
        key_b = lut_preview_cache_key("/tmp/a.nef#3", "cool.cube", 100)
        check("cache key includes lut_id", key_a != key_b)
        check("cache key includes amount", key_a[2] == 100)

        red_cube = os.path.join(td, "red.cube")
        blue_cube = os.path.join(td, "blue.cube")
        _write_scale_cube(red_cube, (1.6, 0.4, 0.4))
        _write_scale_cube(blue_cube, (0.4, 0.4, 1.6))
        import raw_lut as _rl

        prev_dir = _rl.luts_dir
        _rl.luts_dir = lambda: td
        try:
            previews = render_lut_chooser_previews(
                tiny, ["red.cube", "blue.cube"], amount=100.0, space=LUT_SPACE_REC709
            )
            r = previews["red.cube"]
            b = previews["blue.cube"]
            ident = previews[""]
            check("identity thumb present", ident.shape == tiny.shape)
            check(
                "two LUT thumbs differ",
                float(np.mean(np.abs(r.astype(np.float32) - b.astype(np.float32)))) > 5.0,
                f"mae={float(np.mean(np.abs(r.astype(np.float32) - b.astype(np.float32)))):.2f}",
            )
            direct_r = apply_lut_to_preview_uint8(tiny, "red.cube", 100.0, LUT_SPACE_REC709)
            check("named preview matches helper", np.array_equal(r, direct_r))
            check("thumbs render at 100%", _rl.LUT_PREVIEW_AMOUNT == 100.0)
        finally:
            _rl.luts_dir = prev_dir

        from raw_adjustments import AS_SHOT_TEMP_KEY, is_default_adjustments
        from raw_lut import lut_chooser_as_shot_display_u8, lut_chooser_identity_adj

        graded = {
            "Exposure2012": 1.75,
            "Contrast2012": 40.0,
            "Temperature": 8000.0,
            AS_SHOT_TEMP_KEY: 5200.0,
            "CreativeLUTName": "red.cube",
            "CreativeLUTAmount": 40.0,
        }
        ident = lut_chooser_identity_adj(graded)
        check(
            "identity adj ignores Exposure",
            abs(float(ident.get("Exposure2012", 0.0))) < 1e-9,
            f"got {ident}",
        )
        check(
            "identity adj ignores live LUT amount",
            abs(float(ident.get("CreativeLUTAmount", 0.0))) < 1e-9,
        )
        check(
            "identity adj is as-shot default",
            is_default_adjustments(ident),
        )

        lin = np.full((48, 48, 3), 0.22, dtype=np.float32)
        lin[..., 1] = 0.18
        lin[..., 2] = 0.12
        u8_graded = lut_chooser_as_shot_display_u8(lin, graded)
        u8_plain = lut_chooser_as_shot_display_u8(lin, {})
        check(
            "as-shot thumb helper ignores Exposure in adj",
            u8_graded.shape == u8_plain.shape
            and float(np.max(np.abs(u8_graded.astype(np.int16) - u8_plain.astype(np.int16))))
            == 0.0,
        )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
