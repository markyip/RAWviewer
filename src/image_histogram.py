"""RGB and luminance histogram, and a Cb/Cr vectorscope, for single-image view."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from exposure_clipping import clipping_counts
from PyQt6.QtCore import Qt, QRect, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QMenu, QSizePolicy, QWidget
from i18n import translate_message as _msg

VIEW_HISTOGRAM = "histogram"
VIEW_VECTORSCOPE = "vectorscope"
VIEW_MODES = (VIEW_HISTOGRAM, VIEW_VECTORSCOPE)

# Vectorscope: BT.709 Cb/Cr of the gamma-encoded (display) values, as broadcast
# scopes do. Cb runs left->right, Cr bottom->top, so red sits upper left
# (about 110 deg), blue at the right, green lower left.
_VS_BINS = 128
_KB, _KR = 0.0722, 0.2126
_KG = 1.0 - _KB - _KR
# Skin-tone ("I") line: 123 deg counter-clockwise from +Cb, the standard
# vectorscope graticule. Skin of every complexion falls near it.
SKIN_LINE_DEG = 123.0


def rgb_to_cbcr(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """uint8/float RGB (display-encoded) -> BT.709 Cb, Cr in [-0.5, 0.5]."""
    f = rgb.reshape(-1, 3).astype(np.float32)
    if rgb.dtype == np.uint8:
        f *= 1.0 / 255.0
    r, g, b = f[:, 0], f[:, 1], f[:, 2]
    y = _KR * r + _KG * g + _KB * b
    cb = (b - y) / (2.0 * (1.0 - _KB))
    cr = (r - y) / (2.0 * (1.0 - _KR))
    return cb, cr


def vectorscope_density(rgb: np.ndarray, zoom: float = 1.0, bins: int = _VS_BINS) -> np.ndarray:
    """(bins, bins) count grid; row 0 = top (+Cr), column 0 = left (-Cb).

    ``zoom`` > 1 magnifies low-saturation images (2x: the grid spans +/-0.25).
    """
    span = 0.5 / max(1.0, float(zoom))
    try:
        from rust_mask_kernels import vectorscope

        f32 = np.float32
        fast = vectorscope(
            rgb,
            # The float32 constants each NumPy step below ends up using.
            (f32(_KR), f32(_KG), f32(_KB), f32(2.0 * (1.0 - _KB)), f32(2.0 * (1.0 - _KR)),
             f32(span), f32(2.0 * span)),
            int(bins),
        )
        if fast is not None:
            return fast
    except Exception:
        pass
    cb, cr = rgb_to_cbcr(rgb)
    ix = np.clip(((cb + span) / (2.0 * span) * bins).astype(np.int32), 0, bins - 1)
    iy = np.clip(((span - cr) / (2.0 * span) * bins).astype(np.int32), 0, bins - 1)
    return np.bincount(iy * bins + ix, minlength=bins * bins).reshape(bins, bins).astype(np.float32)


def _vectorscope_hue_grid(zoom: float, bins: int = _VS_BINS) -> np.ndarray:
    """RGB colour each bin stands for (bright, so the trace reads as its hue)."""
    span = 0.5 / max(1.0, float(zoom))
    c = (np.arange(bins, dtype=np.float32) + 0.5) / bins * 2.0 * span - span
    cb = c[None, :].repeat(bins, 0)
    cr = -c[:, None].repeat(bins, 1)
    y = 0.62
    r = y + 2.0 * (1.0 - _KR) * cr
    b = y + 2.0 * (1.0 - _KB) * cb
    g = (y - _KR * r - _KB * b) / _KG
    rgb = np.stack([r, g, b], axis=-1)
    # Normalise chroma so faint, low-saturation bins still show their hue.
    rgb = rgb - rgb.min(axis=-1, keepdims=True) * 0.6
    rgb /= np.maximum(rgb.max(axis=-1, keepdims=True), 1e-6)
    return np.clip(rgb * 255.0, 0.0, 255.0)


def vectorscope_qimage(density: np.ndarray, zoom: float = 1.0) -> QImage:
    """Density grid -> ARGB image: log-scaled intensity, coloured by hue."""
    bins = density.shape[0]
    peak = float(density.max())
    if peak <= 0.0:
        a = np.zeros((bins, bins), np.float32)
    else:
        a = np.log1p(density) / np.log1p(peak)
        a = np.where(density > 0, 0.25 + 0.75 * a, 0.0)
    hue = _vectorscope_hue_grid(zoom, bins)
    out = np.empty((bins, bins, 4), np.uint8)
    out[..., 0] = (hue[..., 2] * a).astype(np.uint8)  # B
    out[..., 1] = (hue[..., 1] * a).astype(np.uint8)  # G
    out[..., 2] = (hue[..., 0] * a).astype(np.uint8)  # R
    out[..., 3] = (a * 255.0).astype(np.uint8)
    img = QImage(out.data, bins, bins, bins * 4, QImage.Format.Format_ARGB32)
    return img.copy()


def _qimage_to_rgb_array(image: QImage) -> Optional[np.ndarray]:
    img = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    if w < 1 or h < 1:
        return None
    bpl = img.bytesPerLine()
    nbytes = h * bpl
    bits = img.constBits()
    if bits is None:
        return None
    try:
        if hasattr(bits, "asstring"):
            raw = bits.asstring(nbytes)
        else:
            raw = bytes(memoryview(bits)[:nbytes])
    except (BufferError, TypeError, AttributeError):
        # Vectorised fallback. This used to be a per-pixel Python loop --
        # h*w iterations with three shifts each, on the GUI thread. It is only
        # reached when the buffer protocol fails, so it may never run, but if
        # it ever did on a full-size image the window would stop responding
        # for minutes. constBits() with a byte count is a second way to reach
        # the same pixels; scanLine per row is the last resort.
        try:
            out = np.empty((h, w, 4), dtype=np.uint8)
            for y in range(h):
                line = img.scanLine(y)
                line.setsize(bpl)
                row = np.frombuffer(line, dtype=np.uint8, count=w * 4)
                out[y] = row.reshape(w, 4)
            # ARGB32 is stored BGRA on little-endian.
            return np.ascontiguousarray(out[:, :, 2::-1])
        except Exception:
            return np.zeros((h, w, 3), dtype=np.uint8)
    arr = np.frombuffer(bytearray(raw), dtype=np.uint8).reshape(h, bpl)
    return np.ascontiguousarray(arr[:, : w * 3].reshape(h, w, 3))


def _histograms_from_rgb(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from rust_mask_kernels import rgb_histograms

        fast = rgb_histograms(rgb)
        if fast is not None:
            return fast
    except Exception:
        pass
    r = rgb[:, :, 0].ravel()
    g = rgb[:, :, 1].ravel()
    b = rgb[:, :, 2].ravel()
    hr = np.bincount(r, minlength=256).astype(np.float64)
    hg = np.bincount(g, minlength=256).astype(np.float64)
    hb = np.bincount(b, minlength=256).astype(np.float64)
    lum = (
        0.2126 * r.astype(np.float64)
        + 0.7152 * g.astype(np.float64)
        + 0.0722 * b.astype(np.float64)
    ).astype(np.int32)
    lum = np.clip(lum, 0, 255).astype(np.uint8)
    hl = np.bincount(lum, minlength=256).astype(np.float64)
    return hr, hg, hb, hl


class ImageHistogramWidget(QWidget):
    """Small 16:9 card: RGB + luminance histogram, or a Cb/Cr vectorscope.

    Call set_pixmap / clear from the main viewer. Right-click (or the
    viewer's Shift+H) switches between Histogram and Vectorscope.
    """

    view_mode_changed = pyqtSignal(str, float)  # mode, vectorscope zoom
    # Dragging a tone range of the docked card (see set_tone_drag_enabled).
    tone_drag_started = pyqtSignal(str)  # adjustment key
    tone_dragged = pyqtSignal(str, float)  # key, travel in card widths from the press
    tone_drag_finished = pyqtSignal(str)

    # (key, label, right edge as a fraction of the chart), dark to bright.
    TONE_ZONES = (
        ("Blacks2012", "Blacks", 0.10),
        ("Shadows2012", "Shadows", 0.30),
        ("Exposure2012", "Exposure", 0.70),
        ("Highlights2012", "Highlights", 0.90),
        ("Whites2012", "Whites", 1.01),
    )
    _TONE_DRAG_MIN_PX = 3

    _MAX_SAMPLE_SIDE = 384
    # 16:9 card (width × height), exact ratio 352:198 = 16:9
    _CARD_W = 352
    _CARD_H = 198
    _BG = QColor(30, 30, 30, 200)
    _BORDER = QColor(255, 255, 255, 45)
    _RADIUS = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hr: Optional[np.ndarray] = None
        self._hg: Optional[np.ndarray] = None
        self._hb: Optional[np.ndarray] = None
        self._hl: Optional[np.ndarray] = None
        self._hi_clip = 0
        self._lo_clip = 0
        self._clip_total = 0
        self._raw_sensor_hist = None
        self._raw_mode = False
        self._polys: Optional[list] = None  # cached QPolygonF per channel
        self._peaks: Optional[list] = None  # cached peak value per channel
        self._view_mode = VIEW_HISTOGRAM
        self._vs_zoom = 1.0
        self._sample_rgb: Optional[np.ndarray] = None
        self._vs_image: Optional[QImage] = None
        self.setFixedSize(self._CARD_W, self._CARD_H)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        self._drag_press_global = None
        self._drag_pos_at_press = None
        self._tone_enabled = False
        self._tone_hover = ""
        self._tone_press_x = None
        self._tone_active = ""  # key being dragged, once past the threshold
        self.tone_value_text = None  # callable(key) -> str, set by the panel

    # -- drag a tone range (docked card only) -----------------------------
    def set_tone_drag_enabled(self, on: bool) -> None:
        """Docked in the panel, a drag adjusts tone instead of moving the card."""
        self._tone_enabled = bool(on)
        self.setMouseTracking(self._tone_enabled)

    def _tone_ready(self) -> bool:
        # The RAW-sensor view is in stops and the vectorscope is colour:
        # neither axis is display tone, so the ranges would be a lie there.
        return (
            self._tone_enabled
            and self.isEnabled()
            and self._view_mode == VIEW_HISTOGRAM
            and not (self._raw_mode and self._raw_sensor_hist is not None)
            and self._hr is not None
        )

    def _chart_rect(self) -> QRect:
        return self.rect().adjusted(7, 6, -7, -7)

    def tone_key_at(self, x: float) -> str:
        chart = self._chart_rect()
        frac = (float(x) - chart.left()) / max(1, chart.width())
        for key, _label, edge in self.TONE_ZONES:
            if frac < edge:
                return key
        return self.TONE_ZONES[-1][0]

    def _set_tone_hover(self, key: str) -> None:
        if key != self._tone_hover:
            self._tone_hover = key
            self.update()

    def _end_tone_drag(self) -> None:
        key, self._tone_active, self._tone_press_x = self._tone_active, "", None
        if key:
            self.tone_drag_finished.emit(key)

    def hideEvent(self, event):
        self._end_tone_drag()  # never leave a slider held down
        self._tone_hover = ""
        super().hideEvent(event)

    def _paint_tone_zone(self, painter: QPainter, chart: QRect) -> None:
        if not self._tone_hover or not self._tone_ready():
            return
        left = 0.0
        for key, label, edge in self.TONE_ZONES:
            if key == self._tone_hover:
                break
            left = edge
        edge = min(1.0, edge)
        band = QRectF(
            chart.left() + left * chart.width(), chart.top(),
            (edge - left) * chart.width(), chart.height(),
        )
        painter.fillRect(band, QColor(255, 255, 255, 40 if self._tone_active else 24))
        text = label
        try:
            from i18n import translate_text

            text = translate_text(label)
        except Exception:
            pass
        if callable(self.tone_value_text):
            text = f"{text}  {self.tone_value_text(key)}"
        font = painter.font()
        font.setPointSize(10)
        painter.setFont(font)
        painter.setPen(QColor(235, 235, 235, 235))
        painter.drawText(
            chart.adjusted(4, 1, -4, 0),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            text,
        )

    def resizeEvent(self, event):
        # Cached polygons are in pixel coordinates of the old size.
        self._polys = self._peaks = None
        super().resizeEvent(event)

    def enterEvent(self, event):
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._tone_active:
            self._set_tone_hover("")
        self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._tone_enabled:
            if self._tone_ready():
                self._tone_press_x = event.position().x()
                self._set_tone_hover(self.tone_key_at(self._tone_press_x))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_press_global = event.globalPosition().toPoint()
            self._drag_pos_at_press = self.pos()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._tone_enabled:
            x = event.position().x()
            if self._tone_press_x is None or not (
                event.buttons() & Qt.MouseButton.LeftButton
            ):
                self._set_tone_hover(self.tone_key_at(x) if self._tone_ready() else "")
            else:
                dx = x - self._tone_press_x
                if not self._tone_active and abs(dx) >= self._TONE_DRAG_MIN_PX:
                    self._tone_active = self._tone_hover
                    self.tone_drag_started.emit(self._tone_active)
                if self._tone_active:
                    self.tone_dragged.emit(
                        self._tone_active, dx / max(1, self._chart_rect().width())
                    )
                    self.update()
            event.accept()
            return
        if (
            self._drag_press_global is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            parent = self.parentWidget()
            if parent:
                d = event.globalPosition().toPoint() - self._drag_press_global
                nx = self._drag_pos_at_press.x() + d.x()
                ny = self._drag_pos_at_press.y() + d.y()
                nx = max(0, min(nx, parent.width() - self.width()))
                ny = max(0, min(ny, parent.height() - self.height()))
                self.move(nx, ny)
                if hasattr(parent, "mark_histogram_user_moved"):
                    parent.mark_histogram_user_moved()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._tone_enabled:
            self._end_tone_drag()
            x = event.position().x()
            self._set_tone_hover(self.tone_key_at(x) if self._tone_ready() else "")
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_press_global = None
            self._drag_pos_at_press = None
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # -- view mode -------------------------------------------------------
    def view_mode(self) -> str:
        return self._view_mode

    def vectorscope_zoom(self) -> float:
        return self._vs_zoom

    def set_view_mode(self, mode: str, zoom: Optional[float] = None, *, emit: bool = False) -> None:
        mode = mode if mode in VIEW_MODES else VIEW_HISTOGRAM
        if zoom is not None:
            z = 2.0 if float(zoom) >= 1.5 else 1.0
            if z != self._vs_zoom:
                self._vs_zoom = z
                self._vs_image = None
        if mode != self._view_mode:
            self._view_mode = mode
            self._vs_image = None
        self.update()
        if emit:
            self.view_mode_changed.emit(self._view_mode, self._vs_zoom)

    def toggle_vectorscope(self) -> str:
        nxt = VIEW_HISTOGRAM if self._view_mode == VIEW_VECTORSCOPE else VIEW_VECTORSCOPE
        self.set_view_mode(nxt, emit=True)
        return nxt

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        a_hist = menu.addAction(_msg("Histogram"))
        a_vs = menu.addAction(_msg("Vectorscope"))
        a_vs2 = menu.addAction(_msg("Vectorscope (2× zoom)"))
        a_raw = None
        if self._raw_sensor_hist is not None:
            menu.addSeparator()
            a_raw = menu.addAction(_msg("RAW sensor histogram"))
            a_raw.setCheckable(True)
            a_raw.setChecked(self._raw_mode and self._view_mode == VIEW_HISTOGRAM)
        for a, on in (
            (a_hist, self._view_mode == VIEW_HISTOGRAM),
            (a_vs, self._view_mode == VIEW_VECTORSCOPE and self._vs_zoom < 1.5),
            (a_vs2, self._view_mode == VIEW_VECTORSCOPE and self._vs_zoom >= 1.5),
        ):
            a.setCheckable(True)
            a.setChecked(on)
        chosen = menu.exec(event.globalPos())
        if chosen is a_hist:
            self.set_view_mode(VIEW_HISTOGRAM, emit=True)
        elif chosen is a_vs:
            self.set_view_mode(VIEW_VECTORSCOPE, 1.0, emit=True)
        elif chosen is a_vs2:
            self.set_view_mode(VIEW_VECTORSCOPE, 2.0, emit=True)
        elif a_raw is not None and chosen is a_raw:
            self.set_view_mode(VIEW_HISTOGRAM, emit=True)
            self._raw_mode = a_raw.isChecked()
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._view_mode == VIEW_VECTORSCOPE:
            self.set_view_mode(VIEW_VECTORSCOPE, 1.0 if self._vs_zoom >= 1.5 else 2.0, emit=True)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._raw_sensor_hist is not None:
            self._raw_mode = not self._raw_mode
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def clear(self) -> None:
        self._hr = self._hg = self._hb = self._hl = None
        self._hi_clip = self._lo_clip = self._clip_total = 0
        self._raw_sensor_hist = None
        self._polys = self._peaks = None
        self._sample_rgb = None
        self._vs_image = None
        self.update()

    def set_raw_sensor_histogram(self, raw_hist) -> None:
        """Attach a RawSensorHistogram (true 12-EV Bayer data) for this photo."""
        self._raw_sensor_hist = raw_hist
        if raw_hist is None:
            self._raw_mode = False
        self.update()

    def toggle_raw_histogram_mode(self) -> bool:
        """Toggle between Display sRGB and RAW Sensor 12-EV histogram."""
        if self._raw_sensor_hist is None:
            self._raw_mode = False
            return False
        self._raw_mode = not self._raw_mode
        self.update()
        return self._raw_mode

    def set_pixmap(self, pixmap: QPixmap) -> None:
        if pixmap is None or pixmap.isNull():
            self.clear()
            return
        img = pixmap.toImage()
        if img.isNull():
            self.clear()
            return
        w, h = img.width(), img.height()
        m = max(w, h)
        if m > self._MAX_SAMPLE_SIDE:
            scale = self._MAX_SAMPLE_SIDE / m
            img = img.scaled(
                max(1, int(w * scale)),
                max(1, int(h * scale)),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        rgb = _qimage_to_rgb_array(img)
        if rgb is None:
            self.clear()
            return
        self._hr, self._hg, self._hb, self._hl = _histograms_from_rgb(rgb)
        self._hi_clip, self._lo_clip, self._clip_total = clipping_counts(rgb)
        self._polys = self._peaks = None  # invalidate cached geometry
        self._sample_rgb = rgb  # <= 384 px long edge; vectorscope built lazily
        self._vs_image = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect().adjusted(1, 1, -1, -1)), self._RADIUS, self._RADIUS)
        painter.fillPath(path, self._BG)
        painter.strokePath(path, QPen(self._BORDER, 1))

        inner = self.rect().adjusted(7, 6, -7, -7)
        chart = inner
        if self._view_mode == VIEW_VECTORSCOPE:
            self._paint_vectorscope(painter, inner)
            return
        if self._hr is None or chart.width() < 4 or chart.height() < 4:
            painter.setPen(QColor(160, 160, 160, 200))
            painter.drawText(chart, Qt.AlignmentFlag.AlignCenter, "—")
            return

        if self._polys is None:
            x0, y0 = chart.left(), chart.top()
            rw, rh = chart.width(), chart.height()
            polys = []
            peaks = []
            for hist in (self._hr, self._hg, self._hb, self._hl):
                peak = float(np.max(hist))
                if peak < 1.0:
                    peak = 1.0
                peaks.append(peak)
                poly = QPolygonF()
                for i in range(256):
                    vx = x0 + (i / 255.0) * rw
                    vy = y0 + rh - (hist[i] / peak) * rh
                    poly.append(QPointF(vx, vy))
                polys.append(poly)
            self._polys = polys
            self._peaks = peaks

        self._paint_tone_zone(painter, chart)

        if self._raw_mode and self._raw_sensor_hist is not None:
            rh = self._raw_sensor_hist
            def _raw_poly(bins, color, width_f):
                peak = float(np.max(bins)) if len(bins) else 0.0
                if peak <= 0.0:
                    return
                pts = []
                n = len(bins)
                for i in range(n):
                    x = chart.left() + (i / max(1, n - 1)) * chart.width()
                    y = chart.bottom() - (float(bins[i]) / peak) * chart.height()
                    pts.append(QPointF(x, y))
                painter.setPen(QPen(color, width_f))
                painter.drawPolyline(QPolygonF(pts))

            _raw_poly(rh.hist_r, QColor(235, 95, 95, 220), 1.2)
            _raw_poly(rh.hist_g, QColor(95, 215, 120, 220), 1.2)
            _raw_poly(rh.hist_b, QColor(105, 170, 255, 220), 1.2)
            font = painter.font()
            font.setPointSize(9)
            painter.setFont(font)
            painter.setPen(QColor(245, 200, 120, 235))
            label = (
                f"RAW 12-EV  hi R:{rh.r_hi_pct:.1f}% G:{rh.g_hi_pct:.1f}% B:{rh.b_hi_pct:.1f}%"
            )
            painter.drawText(chart.adjusted(2, 0, -2, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, label)
            return

        for poly, color, width_f in (
            (self._polys[0], QColor(220, 90, 90, 200), 1.0),
            (self._polys[1], QColor(90, 200, 110, 200), 1.0),
            (self._polys[2], QColor(100, 160, 255, 200), 1.0),
            (self._polys[3], QColor(230, 230, 230, 255), 1.35),
        ):
            painter.setPen(QPen(color, width_f))
            painter.drawPolyline(poly)

        if self._raw_sensor_hist is not None:
            rh = self._raw_sensor_hist
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            painter.setPen(QColor(180, 200, 220, 200))
            painter.drawText(
                chart.adjusted(2, 0, -2, 0),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                _msg(f"RAW hi {rh.max_hi_pct:.1f}% (2×click)"),
            )

        if self._clip_total > 0:
            if self._lo_clip > 0:
                painter.fillRect(
                    chart.left(),
                    chart.bottom() - 5,
                    5,
                    5,
                    QColor(90, 150, 255, 240),
                )
            if self._hi_clip > 0:
                painter.fillRect(
                    chart.right() - 4,
                    chart.bottom() - 5,
                    5,
                    5,
                    QColor(255, 70, 70, 240),
                )

    # -- vectorscope painting ---------------------------------------------
    def _paint_vectorscope(self, painter: QPainter, inner: QRect) -> None:
        import math

        side = min(inner.width(), inner.height())
        box = QRectF(
            inner.left() + (inner.width() - side) / 2.0,
            inner.top() + (inner.height() - side) / 2.0,
            side,
            side,
        )
        cx, cy = box.center().x(), box.center().y()
        rad = side / 2.0
        span = 0.5 / self._vs_zoom  # chroma at the box edge

        painter.setPen(QPen(QColor(255, 255, 255, 40), 1))
        painter.setBrush(QColor(0, 0, 0, 90))
        painter.drawEllipse(box)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(QPointF(box.left(), cy), QPointF(box.right(), cy))
        painter.drawLine(QPointF(cx, box.top()), QPointF(cx, box.bottom()))

        def to_xy(cb: float, cr: float) -> QPointF:
            return QPointF(cx + cb / span * rad, cy - cr / span * rad)

        # Skin-tone line.
        a = math.radians(SKIN_LINE_DEG)
        pen = QPen(QColor(255, 205, 160, 150), 1)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * rad, cy - math.sin(a) * rad))

        # 75 % saturation targets for the six primaries/secondaries.
        for (r, g, b), lab in (
            ((0.75, 0, 0), "R"), ((0.75, 0.75, 0), "Yl"), ((0, 0.75, 0), "G"),
            ((0, 0.75, 0.75), "Cy"), ((0, 0, 0.75), "B"), ((0.75, 0, 0.75), "Mg"),
        ):
            cb, cr = rgb_to_cbcr(np.array([[r, g, b]], np.float32))
            if abs(float(cb[0])) > span or abs(float(cr[0])) > span:
                continue
            p = to_xy(float(cb[0]), float(cr[0]))
            painter.setPen(QPen(QColor(220, 220, 220, 120), 1))
            painter.drawRect(QRectF(p.x() - 3, p.y() - 3, 6, 6))

        if self._sample_rgb is not None:
            if self._vs_image is None:
                self._vs_image = vectorscope_qimage(
                    vectorscope_density(self._sample_rgb, self._vs_zoom), self._vs_zoom
                )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(box, self._vs_image)
        else:
            painter.setPen(QColor(160, 160, 160, 200))
            painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, "—")

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QColor(200, 200, 200, 190))
        painter.drawText(
            inner.adjusted(2, 0, -2, 0),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            "Vectorscope" + ("  2×" if self._vs_zoom >= 1.5 else ""),
        )
        painter.setPen(QColor(255, 205, 160, 170))
        painter.drawText(
            inner.adjusted(2, 0, -2, 0),
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
            _msg("- - skin line"),
        )
        painter.setPen(QColor(170, 170, 170, 150))
        painter.drawText(
            inner.adjusted(2, 0, -2, 0),
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
            _msg("2×click: zoom"),
        )
