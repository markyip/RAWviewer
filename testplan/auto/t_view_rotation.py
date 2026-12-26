"""A photo the user turned stays turned in Adjust, in exports and when shared.

Rotation was for viewing only: exports came out unturned, a turned RAW turned
back when Adjust opened, and on a turned JPEG the crop box and masks lay the
old way round. Adjust now turns the canvas (GpuImageView.view_rotation), so
the photo and every tool on it turn together.
"""

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_PERSISTENT_CACHE", "0")

import numpy as np
from PIL import Image
from PyQt6 import QtCore
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import QImage, QPainter, QPixmap, QTransform
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail != '' else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


W, H = 1800, 1200
INK = {"R": (200, 60, 60), "G": (60, 170, 80), "B": (60, 80, 200), "Y": (210, 200, 80)}
TURNED = {0: "RGBY", 90: "BRYG", 180: "YBGR", 270: "GYRB"}  # corners, row by row


def quarters(w=W, h=H):
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2, : w // 2], a[: h // 2, w // 2:] = INK["R"], INK["G"]
    a[h // 2:, : w // 2], a[h // 2:, w // 2:] = INK["B"], INK["Y"]
    return a


def letter(rgb):
    return min(INK, key=lambda k: sum(abs(int(p) - q) for p, q in zip(rgb, INK[k])))


def corners(a):
    h, w = a.shape[:2]
    return "".join(letter(a[int(h * y), int(w * x)]) for y in (0.25, 0.75) for x in (0.25, 0.75))


def pixmap(a):
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    return QPixmap.fromImage(QImage(a.data, w, h, w * 3, QImage.Format.Format_RGB888).copy())


def seen(gv):
    """Corner colours of the photo as the view paints it."""
    q = QImage(gv.viewport().size(), QImage.Format.Format_RGB32)
    q.fill(0)
    p = QPainter(q)
    gv.render(p, QRectF(q.rect()), gv.viewport().rect())
    p.end()
    r = gv.mapFromScene(QRectF(0, 0, *gv.image_size())).boundingRect()
    out = ""
    for y in (0.25, 0.75):
        for x in (0.25, 0.75):
            c = q.pixelColor(int(r.left() + r.width() * x), int(r.top() + r.height() * y))
            out += letter((c.red(), c.green(), c.blue()))
    return out


def middle(gv):
    c = gv.mapToScene(gv.viewport().rect().center())
    return c.x(), c.y()


def make_view():
    from rawviewer_ui.gpu_image_view import GpuImageView

    gv = GpuImageView()
    gv.resize(900, 500)
    gv.show()
    app.processEvents()
    return gv


def test_canvas():
    gv = make_view()
    photo = pixmap(quarters())
    fits = {}
    for deg in (0, 90, 180, 270):
        gv.set_pixmap(photo, rotation=deg)
        gv.fit_to_window()
        app.processEvents()
        check(f"canvas at {deg}: the photo is turned", seen(gv) == TURNED[deg], seen(gv))
        r = gv.mapFromScene(QRectF(0, 0, W, H)).boundingRect()
        vp = gv.viewport().rect()
        check(f"canvas at {deg}: fits the window",
              vp.adjusted(-3, -3, 3, 3).contains(r) and max(r.width() / vp.width(), r.height() / vp.height()) > 0.97,
              (r.width(), r.height()))
        check(f"canvas at {deg}: known to be fitted", gv.is_fit_mode() and gv.is_at_fit_scale())
        fits[deg] = gv.fit_scale()
    check("on its side it fits by the other edge", abs(fits[90] - fits[270]) < 1e-9 and fits[90] < fits[0], fits)

    wide = np.repeat(quarters(), 1, axis=0).astype(np.uint16) * 257
    gv.set_rgb_numpy(wide, rotation=90)
    gv.fit_to_window()
    check("16-bit previews turn too", seen(gv) == TURNED[90], seen(gv))
    gv.set_pixmap(photo)
    check("a picture without a rotation is painted as it is", gv.view_rotation() == 0 and seen(gv) == TURNED[0])
    gv.set_pixmap(photo, rotation=90)
    gv.set_pixmap_zoomed_at(photo, 500, 400, scale=1.0)
    check("nor does a zoomed one keep it", gv.view_rotation() == 0 and abs(gv.current_scale() - 1) < 1e-6)


def test_framing_kept():
    """Zoomed in, opening and closing Adjust or turning keeps the same spot."""
    gv = make_view()
    photo = pixmap(quarters())
    gv.set_pixmap(photo)
    gv.zoom_to_actual_at(700, 500)
    app.processEvents()
    at = middle(gv)
    gv.set_view_rotation(90)
    app.processEvents()
    got = middle(gv)
    check("turning keeps the middle", max(abs(a - b) for a, b in zip(at, got)) <= 2, (at, got))
    check("turning keeps the zoom", abs(gv.current_scale() - 1.0) < 1e-6 and not gv.is_fit_mode())

    for deg in (90, 180, 270):
        turned = photo.transformed(QTransform().rotate(deg))
        gv.set_pixmap(turned)
        gv.fit_to_window()
        gv.zoom_to_actual_at(turned.width() * 0.45, turned.height() * 0.55)
        app.processEvents()
        before = middle(gv)
        half = pixmap(quarters(W // 2, H // 2))  # the editor starts with a smaller one
        gv.set_pixmap(half, preserve_view=True, exact_framing=True, rotation=deg)
        app.processEvents()
        inside = gv.mapToScene(gv.viewport().rect().center())
        size = gv.mapFromScene(QRectF(0, 0, *gv.image_size())).boundingRect()
        gv.set_pixmap(turned, preserve_view=True, exact_framing=True)
        app.processEvents()
        after = middle(gv)
        check(f"in and out of Adjust at {deg}: same spot", max(abs(a - b) for a, b in zip(before, after)) <= 4,
              (before, (inside.x(), inside.y()), after))
        check(f"in and out of Adjust at {deg}: same size on screen",
              abs(size.width() - turned.width()) <= 3 and abs(gv.current_scale() - 1.0) < 1e-3, size.width())
    old = middle(gv)
    gv.set_view_rotation(90)
    gv.zoom_by(1.5, anchor=QPointF(300, 200))
    check("zooming works on a turned canvas", abs(gv.current_scale() - 1.5) < 1e-6, (old, gv.current_scale()))


def test_tools_on_turned_canvas():
    gv = make_view()
    gv.set_pixmap(pixmap(quarters()), rotation=90)
    gv.fit_to_window()
    gv.set_crop_mode(True, insets=(0.0, 0.0, 0.0, 0.0), interactive=True)
    item = gv._crop_item
    flat = item._handle_scene_size()
    check("crop handles keep their size on screen",
          abs(flat * gv.current_scale() - gv._crop_item._handle_scene_size() * gv.current_scale()) < 1e-6
          and 4 < flat * gv.current_scale() < 40, flat * gv.current_scale())
    if sys.platform != "darwin":
        from PyQt6.QtCore import Qt

        item._apply_hover_cursor("")
        item._apply_hover_cursor("t")
        check("the arrow at the photo's top edge points sideways",
              gv.viewport().cursor().shape() == Qt.CursorShape.SizeHorCursor, gv.viewport().cursor().shape())
    gv.set_crop_mode(False)

    grey = pixmap(np.full((H, W, 3), 128, np.uint8))
    gv.set_compare_original_pixmap(grey)
    gv.set_compare_mode(True)
    line = gv.mapFromScene(QPointF(W / 2, H / 2))
    along = line + QtCore.QPoint(120, 0)
    away = line + QtCore.QPoint(0, 60)
    check("the before/after line is taken anywhere along it",
          gv._compare_divider_hit(along) and not gv._compare_divider_hit(away))
    gv._set_compare_split_from_view_pos(away)
    want = gv.mapToScene(away).x() / W
    check("and follows the pointer", abs(gv._compare_split_frac - want) < 1e-6 and abs(want - 0.5) > 0.05, want)


def test_exports(d):
    from raw_adjustments import DEFAULT_ADJUSTMENTS
    from raw_edit_pipeline import export_adjusted_image, turn_clockwise

    base = quarters(600, 400)
    for deg in (0, 90, 180, 270):
        for fmt, ext in (("jpeg", ".jpg"), ("webp", ".webp"), ("tiff16", ".tif")):
            out = f"{d}/o{deg}{ext}"
            export_adjusted_image(fmt, output_path=out, rgb_linear=base, adj=dict(DEFAULT_ADJUSTMENTS),
                                  rotate_degrees=deg)
            with Image.open(out) as im:
                a = np.asarray(im.convert("RGB"))
                up = im.getexif().get(274, 1)
            size = (400, 600) if deg in (0, 180) else (600, 400)
            ok = a.shape[:2] == size and corners(a) == TURNED[deg] and up == 1
            if not ok or fmt == "jpeg":
                check(f"{fmt} export at {deg}", ok, (a.shape, corners(a), up))
    dng = turn_clockwise((base / 255.0).astype(np.float32), 90)
    check("linear DNG pixels turn as well", dng.dtype == np.float32 and corners((dng * 255).astype(int)) == TURNED[90])

    out = d + "/mark.jpg"
    export_adjusted_image("jpeg", output_path=out, rgb_linear=np.full((400, 600, 3), 90, np.uint8),
                          adj=dict(DEFAULT_ADJUSTMENTS), rotate_degrees=90, watermark_text="MARK",
                          watermark_corner="bottom_right")
    with Image.open(out) as im:
        a = np.abs(np.asarray(im.convert("L")).astype(int) - 90) > 25
    ys, xs = np.nonzero(a)
    check("the watermark is upright, in its corner of the turned photo",
          len(xs) > 20 and np.ptp(xs) > np.ptp(ys) and ys.mean() > 450, (len(xs), ys.mean() if len(ys) else 0))


def test_share_and_worker(d):
    """Shared copies and the export button take the rotation the app saved."""
    import main as M
    from rawviewer_app.env import _norm_path

    src = d + "/shared.jpg"
    Image.fromarray(quarters(600, 400)).save(src, quality=95, subsampling=0)
    real = QtCore.QSettings
    ini = d + "/settings.ini"

    class Settings(real):
        def __init__(self, *_a):
            super().__init__(ini, real.Format.IniFormat)

    QtCore.QSettings = Settings
    try:
        import share_payload as sp

        s = Settings()
        s.setValue("visual_rotations", json.dumps({_norm_path(src): 90}))
        s.sync()
        check("the saved rotation is found", sp.saved_view_rotation(src) == 90)
        check("another photo has none", sp.saved_view_rotation(d + "/x.jpg") == 0)
        out = d + "/proxy.jpg"
        ok = sp.write_jpeg_proxy(src, out)
        with Image.open(out) as im:
            check("a shared copy is turned", ok and corners(np.asarray(im)) == TURNED[90], im.size)
        ok = sp.write_jpeg_proxy(src, out, apply_edits=False)
        with Image.open(out) as im:
            check("the assistant's contact sheet is not", ok and corners(np.asarray(im)) == TURNED[0], im.size)
    finally:
        QtCore.QSettings = real

    from raw_adjustments import DEFAULT_ADJUSTMENTS

    out = d + "/worker.jpg"
    signals = M._AdjustExportSignals()
    said = []
    signals.finished.connect(lambda *a: said.append(a[3]))
    M._AdjustExportWorker(src, out, dict(DEFAULT_ADJUSTMENTS), "jpeg", signals, rotate_degrees=270).run()
    app.processEvents()
    with Image.open(out) as im:
        check("the export button's job turns the photo", corners(np.asarray(im)) == TURNED[270] and said == [None],
              (im.size, said))

    import inspect

    text = inspect.getsource(M)
    made = text.count("worker = _AdjustExportWorker(")
    given = text.count("rotate_degrees=self._get_visual_rotation_degrees(path)")
    check("every export is given the rotation", made == given == 2, (made, given))


def test_viewer_methods():
    """Entering, turning inside and leaving Adjust; clicks on the photo."""
    import main as M

    class Host:
        """The viewer's own methods over a real canvas."""

        def __init__(self, gv):
            self.gpu_view, self.turn, self.current_file_path = gv, 90, "/a.jpg"
            self._adjust_overlay_visible, self.redrawn = True, []
            self.current_pixmap = None

        def __getattr__(self, name):
            if name.startswith("__") or name not in M.RAWImageViewer.__dict__:
                raise AttributeError(name)
            return M.RAWImageViewer.__dict__[name].__get__(self)

        def _get_visual_rotation_degrees(self, file_path=None):
            return self.turn

        def _should_defer_adjust_preview_paint(self, w, h):
            return False

        def _uses_gpu_single_view(self):
            return True

        def _single_view_is_fit_mode(self):
            return self.gpu_view.is_fit_mode()

        def _sync_single_image_histogram(self):
            pass

        def _sync_clipping_overlay(self):
            self.redrawn.append("clipping")

        def _sync_focus_subject_outline_after_display(self):
            self.redrawn.append("focus")

        def _apply_visual_rotation_for_current(self, pm):
            return pm.transformed(QTransform().rotate(self.turn))

    gv = make_view()
    h = Host(gv)
    photo = pixmap(quarters())
    gv.set_pixmap(photo.transformed(QTransform().rotate(90)))
    gv.fit_to_window()
    check("(browsing shows it turned)", seen(gv) == TURNED[90])
    h._display_adjust_preview_pixmap(photo)
    check("Adjust shows it turned", seen(gv) == TURNED[90] and gv.view_rotation() == 90, seen(gv))
    check("in the photo's own pixels", gv.image_size() == (W, H) and h.current_pixmap.width() == W)
    check("a click needs no turning back", h._display_point_to_unrotated(100.0, 40.0) == (100.0, 40.0)
          and h._unrotated_display_size() == (W, H))
    check("sharing takes it as seen", h._pixmap_as_seen().width() == H)
    check("16-bit previews as well", h._try_display_adjust_highbit(quarters().astype(np.uint16) * 257)
          and seen(gv) == TURNED[90] and gv.view_rotation() == 90)
    h._display_adjust_preview_pixmap(photo)
    check("outlines are redrawn once for the turned canvas", h.redrawn == ["focus", "clipping"], h.redrawn)
    check("a remembered place is the one the user sees", h._as_seen_fraction(0.0, 0.0) == (1.0, 0.0))
    h._return_to_turned_pixels()
    check("and again on leaving", h.redrawn == ["focus", "clipping"] * 2, h.redrawn)
    h._adjust_overlay_visible = False
    h._display_adjust_preview_pixmap(photo)
    check("a late preview after closing stays a browsing picture", gv.view_rotation() == 0
          and seen(gv) == TURNED[90] and h.current_pixmap.width() == H, (gv.view_rotation(), seen(gv)))
    check("a late 16-bit one takes the same way", not h._try_display_adjust_highbit(quarters().astype(np.uint16) * 257))
    check("leaving Adjust: turned pixels again", gv.view_rotation() == 0 and gv.image_size() == (H, W)
          and seen(gv) == TURNED[90] and h.current_pixmap.width() == H, (gv.view_rotation(), gv.image_size()))
    check("clicks are turned back there", h._display_point_to_unrotated(0.0, 0.0) == (0.0, H - 1.0)
          and h._unrotated_display_size() == (W, H), h._display_point_to_unrotated(0.0, 0.0))


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = os.path.realpath(d)
        for t in (test_canvas, test_framing_kept, test_tools_on_turned_canvas, test_viewer_methods,
                  lambda: test_exports(d), lambda: test_share_and_worker(d)):
            try:
                t()
            except Exception as exc:
                import traceback

                traceback.print_exc()
                check(getattr(t, "__name__", "?"), False, repr(exc))
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
