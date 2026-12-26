"""GPU-accelerated single-image view (Route B).

A self-contained ``QGraphicsView`` that renders one image and performs fit / zoom /
pan as GPU matrix transforms instead of re-scaling the pixmap on the CPU every frame.
This gives QuickLook-style smoothness for wheel/pinch zoom and drag pan.

The optional ``QOpenGLWidget`` viewport is vendor-agnostic (NVIDIA / AMD / Intel on
Windows; Qt typically uses a Metal-backed GL stack on macOS).

Enabled by default in release builds; set ``RAWVIEWER_GPU_VIEW=0`` for the legacy
``QScrollArea`` + ``QLabel`` path. The widget is intentionally
decoupled from the main window: it exposes a small API plus a few signals so the
host can keep navigation / status / histogram behaviour identical.

Environment toggles:
- ``RAWVIEWER_GPU_VIEW=0``       Disable; use legacy scroll-area single-image view.
- ``RAWVIEWER_GPU_VIEW_NO_GL=1`` Use the raster viewport. Default on macOS, see
  ``opengl_viewport_enabled``; set ``0`` there to get the OpenGL viewport back.
- ``RAWVIEWER_GPU_GL_TEX=1``     Paint RGB via ``QImage`` on the OpenGL viewport
  (skip ``QPixmap``). Opt-in Phase 2b step toward CUDA↔GL.
- ``RAWVIEWER_GPU_CUDA_GL=1``    Keep decode on CUDA and upload via
  ``cudaGraphicsGLRegisterImage`` (Phase 2c; falls back to GL_TEX / pixmap).
"""

import math
import os
import sys
from typing import Any

from PyQt6.QtCore import Qt, QRect, QRectF, QPoint, QPointF, pyqtSignal, QEvent, QMimeData, QUrl
from PyQt6.QtGui import (
    QKeyEvent,
    QPixmap,
    QPainter,
    QColor,
    QPen,
    QDrag,
    QBrush,
    QImage,
    QTransform,
    QCursor,
)
from PyQt6.QtWidgets import (
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsLineItem,
    QGraphicsEllipseItem,
    QGraphicsObject,
    QLabel,
    QApplication,
)

from rawviewer_ui.composition_grid import CompositionGridGraphicsItem
from rawviewer_ui.widgets import stamp_rawviewer_export_drag


# Mask overlay tints, taken from theme.py rather than picked: EMBER is
# reserved there for "what's currently active", which is exactly what the
# selected mask is. BURN is a cool low-chroma steel that recedes behind it.
_MASK_TINT_ACTIVE = (217, 105, 30)   # theme.EMBER
_MASK_TINT_OTHER = (91, 122, 140)    # theme.BURN

MASK_OVERLAY_MODES = (
    ("color", "Color Overlay"),
    ("color_bw", "Color Overlay on B&W"),
    ("white_on_black", "White on Black"),
    ("image_on_black", "Image on Black"),
    ("image_on_white", "Image on White"),
)
MASK_OVERLAY_COLORS = {
    "ember": _MASK_TINT_ACTIVE,
    "red": (228, 48, 48),
    "green": (46, 204, 113),
    "white": (245, 245, 245),
    "black": (20, 20, 20),
}


class CompareHandleItem(QGraphicsEllipseItem):
    """A custom comparison view split divider handle.
    It renders a prominent white circle with a dark border, and draws two vertical
    grip lines in the center to clearly convey that it can be dragged.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptHoverEvents(True)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        super().paint(painter, option, widget)
        rect = self.rect()
        cx = rect.center().x()
        cy = rect.center().y()
        h = rect.height()
        
        # Pen for white vertical grip lines
        pen = QPen(QColor(255, 255, 255, 200), 1.2)
        painter.setPen(pen)
        
        offset = 2.0
        line_h = h * 0.4
        painter.drawLine(QPointF(cx - offset, cy - line_h / 2.0), QPointF(cx - offset, cy + line_h / 2.0))
        painter.drawLine(QPointF(cx + offset, cy - line_h / 2.0), QPointF(cx + offset, cy + line_h / 2.0))


def _env_true(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def opengl_viewport_enabled() -> bool:
    """Whether the single-image view should use a ``QOpenGLWidget`` viewport.

    Off by default on macOS. One QOpenGLWidget anywhere in a window, even
    hidden, moves the whole window onto Qt's GPU-composited flush path, and
    destroying the widget does not move it back. That cost the gallery about a
    quarter of its scroll updates and doubled its stall time, while the raster
    viewport zooms and pans a 45 MP photo at least as smoothly (it uses more
    CPU while the photo is moving). ``RAWVIEWER_GPU_VIEW_NO_GL`` overrides the
    default in either direction.
    """
    raw = str(os.environ.get("RAWVIEWER_GPU_VIEW_NO_GL", "")).strip()
    if raw:
        return not _env_true("RAWVIEWER_GPU_VIEW_NO_GL")
    return sys.platform != "darwin"


def gpu_gl_tex_enabled() -> bool:
    """Opt-in QImage→OpenGL paint path (skips QPixmap); see set_rgb_numpy."""
    return _env_true("RAWVIEWER_GPU_GL_TEX")


def gpu_cuda_gl_enabled() -> bool:
    """Opt-in CUDA↔GL zero-copy display; see set_device_rgb."""
    return _env_true("RAWVIEWER_GPU_CUDA_GL")


class RgbGlImageItem(QGraphicsObject):
    """Scene item that paints RGB via OpenGL (QImage or CUDA-registered texture).

    * Host path: ``QPainter.drawImage`` (Phase 2b).
    * Device path: GUI-thread GL texture + ``cudaGraphicsGLRegisterImage``
      upload, painted with ``beginNativePainting`` (Phase 2c).
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._w = 0
        self._h = 0
        self._arr = None
        self._qimage = None  # Optional[QImage]
        self._device_rgb = None
        self._cuda_slot = None  # Optional[CudaGlTextureSlot]
        # Slots dropped while no GL context was current; released at the next
        # paint. See _defer_cuda_gl_release.
        self._pending_cuda_release: list = []
        self._rgba_device = None
        self._cuda_upload_failed = False
        self._cuda_uploaded_key = None  # (id(device_rgb), generation) after upload
        self._gl_fns = None

    def set_rgb_uint8(self, rgb) -> None:
        import numpy as np

        self._defer_cuda_gl_release()
        arr = np.ascontiguousarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"expected HxWx3+ RGB, got shape={getattr(arr, 'shape', None)}")
        if arr.dtype == np.uint16:
            rgb = np.ascontiguousarray(arr[:, :, :3])
            # One spare row: Qt's raster engine reads past the last pixel when
            # it scales a 16-bit image smoothly, which crashed the app whenever
            # the memory after the buffer was unmapped.
            packed = np.empty((rgb.shape[0] + 1, rgb.shape[1], 4), dtype=np.uint16)
            packed[:-1, :, :3] = rgb
            packed[:, :, 3] = 65535
            packed[-1] = packed[-2]
            arr = packed[:-1]
        elif np.issubdtype(arr.dtype, np.floating):
            from raw_tone_recovery import _encode_srgb8
            arr = _encode_srgb8(np.clip(arr.astype(np.float32), 0.0, None))
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.dtype == np.uint8 and arr.shape[2] > 3:
            arr = np.ascontiguousarray(arr[:, :, :3])
        h, w = int(arr.shape[0]), int(arr.shape[1])
        self.prepareGeometryChange()
        self._arr = arr
        if arr.dtype == np.uint16:
            self._qimage = QImage(
                arr.data, w, h, 8 * w, QImage.Format.Format_RGBX64
            )
        else:
            self._qimage = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        # Keep numpy alive for as long as QImage borrows its buffer.
        self._qimage._ndarray = arr  # type: ignore[attr-defined]
        self._w, self._h = w, h
        self._device_rgb = None
        self._cuda_uploaded_key = None
        self.update()

    def set_device_rgb(self, device_rgb) -> None:
        """Display a CUDA ``DeviceRgb`` via CUDA↔GL (lazily registered on paint)."""
        self.prepareGeometryChange()
        self._arr = None
        self._qimage = None
        self._device_rgb = device_rgb
        self._cuda_upload_failed = False
        self._cuda_uploaded_key = None
        self._w = int(device_rgb.width)
        self._h = int(device_rgb.height)
        # Drop previous interop slot; recreated on next paint with GL current.
        self._defer_cuda_gl_release()
        self.update()

    def clear_rgb(self) -> None:
        self.prepareGeometryChange()
        self._defer_cuda_gl_release()
        self._arr = None
        self._qimage = None
        self._device_rgb = None
        self._cuda_uploaded_key = None
        self._w = self._h = 0
        self.update()

    def image_size(self) -> tuple[int, int]:
        return self._w, self._h

    def to_qimage(self) -> QImage:
        if self._qimage is not None:
            return self._qimage
        if self._device_rgb is not None:
            try:
                arr = self._device_rgb.to_numpy()
                h, w = arr.shape[:2]
                q = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
                q._ndarray = arr  # type: ignore[attr-defined]
                return q
            except Exception:
                return QImage()
        return QImage()

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, float(self._w), float(self._h))

    def _defer_cuda_gl_release(self) -> None:
        """Queue the interop slot for release at the next paint.

        set_rgb_uint8 / set_device_rgb / clear_rgb used to call
        _release_cuda_gl(None) directly. With no widget there is no
        makeCurrent(), so glDeleteTextures ran with NO CURRENT CONTEXT --
        which does not delete the texture, it just clears our handle, leaking
        the GL object while still unregistering the CUDA resource.

        This item is a QGraphicsObject; the GL widget only reaches it as
        paint()'s ``widget`` argument. So the release is deferred to there,
        where a context is guaranteed current. Freeing a frame later is
        strictly better than not freeing at all.
        """
        slot = self._cuda_slot
        self._cuda_slot = None
        self._rgba_device = None
        self._cuda_uploaded_key = None
        if slot is not None:
            self._pending_cuda_release.append(slot)
            # paint() is the reliable place to free this, but it is not a
            # guaranteed one: the item can be destroyed, the scene cleared, or
            # the view switched away without this item ever painting again --
            # and then the texture and the CUDA registration leak. Schedule a
            # fallback for the next event-loop turn, which finds the GL widget
            # itself. If paint gets there first this is a no-op.
            self._schedule_pending_cuda_drain()

    def _gl_widget(self):
        """The QOpenGLWidget viewport backing this item's scene, if any."""
        try:
            scene = self.scene()
            if scene is None:
                return None
            for view in scene.views():
                vp = view.viewport()
                if vp is not None and hasattr(vp, "makeCurrent"):
                    return vp
        except Exception:
            pass
        return None

    def _schedule_pending_cuda_drain(self) -> None:
        from PyQt6.QtCore import QTimer

        def _drain():
            try:
                if not self._pending_cuda_release:
                    return
                widget = self._gl_widget()
                if widget is None:
                    # No context reachable. Drop the CUDA registration, which
                    # does not need GL, and let the texture go with the
                    # context when it is destroyed.
                    self._drain_pending_cuda_releases(None)
                    return
                try:
                    widget.makeCurrent()
                    self._drain_pending_cuda_releases(widget)
                finally:
                    try:
                        widget.doneCurrent()
                    except Exception:
                        pass
            except RuntimeError:
                # Underlying C++ item already deleted; nothing left to free
                # through it.
                pass
            except Exception:
                pass

        try:
            QTimer.singleShot(0, _drain)
        except Exception:
            pass

    def _drain_pending_cuda_releases(self, widget) -> None:
        """Release deferred interop slots. Call from paint(), context current."""
        if not self._pending_cuda_release:
            return
        pending, self._pending_cuda_release = self._pending_cuda_release, []
        for slot in pending:
            self._release_cuda_slot(slot, widget)

    def _release_cuda_gl(self, widget) -> None:
        slot = self._cuda_slot
        self._cuda_slot = None
        self._rgba_device = None
        self._cuda_uploaded_key = None
        if slot is None:
            return
        self._release_cuda_slot(slot, widget)

    def _release_cuda_slot(self, slot, widget) -> None:
        if slot is None:
            return
        try:
            import ctypes

            def _del_tex(tex_id: int) -> None:
                fns = self._gl_fns
                if fns is None:
                    return
                fns.glDeleteTextures(1, [tex_id])

            if widget is not None:
                try:
                    widget.makeCurrent()
                except Exception:
                    pass
            slot.release(gl_delete_fn=_del_tex)
            if widget is not None:
                try:
                    widget.doneCurrent()
                except Exception:
                    pass
        except Exception:
            try:
                slot.release()
            except Exception:
                pass

    def _device_upload_key(self):
        d = self._device_rgb
        if d is None:
            return None
        return (id(d), int(getattr(d, "generation", 0)), self._w, self._h)

    def _ensure_cuda_gl(self, widget, *, context_already_current: bool = False) -> bool:
        if self._cuda_upload_failed or self._device_rgb is None:
            return False
        if not self._device_rgb.is_cuda():
            self._cuda_upload_failed = True
            return False
        try:
            from gpu_gl_bridge import (
                CudaGlTextureSlot,
                ensure_rgba_u8,
                gl_tex_image_2d_rgba_empty,
                register_gl_texture,
                upload_device_rgba_to_gl,
            )
            from PyQt6.QtOpenGL import QOpenGLFunctions_2_0
            from PyQt6.QtOpenGLWidgets import QOpenGLWidget
        except Exception:
            self._cuda_upload_failed = True
            return False

        if not isinstance(widget, QOpenGLWidget):
            return False

        try:
            if not context_already_current:
                widget.makeCurrent()
            if self._gl_fns is None:
                fns = QOpenGLFunctions_2_0()
                if not fns.initializeOpenGLFunctions():
                    self._cuda_upload_failed = True
                    return False
                self._gl_fns = fns
            fns = self._gl_fns

            need_new = (
                self._cuda_slot is None
                or self._cuda_slot.width != self._w
                or self._cuda_slot.height != self._h
                or not self._cuda_slot.tex_id
            )
            if need_new:
                if self._cuda_slot is not None:
                    # Keep GL context current when painting; only makeCurrent when
                    # this helper is called outside beginNativePainting.
                    self._release_cuda_gl(None if context_already_current else widget)
                    if not context_already_current:
                        widget.makeCurrent()

                gen = fns.glGenTextures(1)
                tex_id = int(gen[0] if isinstance(gen, (tuple, list)) else gen)
                GL_TEXTURE_2D = 0x0DE1
                GL_LINEAR = 0x2601
                GL_CLAMP_TO_EDGE = 0x812F
                GL_TEXTURE_MIN_FILTER = 0x2801
                GL_TEXTURE_MAG_FILTER = 0x2800
                GL_TEXTURE_WRAP_S = 0x2802
                GL_TEXTURE_WRAP_T = 0x2803
                fns.glBindTexture(GL_TEXTURE_2D, tex_id)
                fns.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                fns.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                fns.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                fns.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
                gl_tex_image_2d_rgba_empty(self._w, self._h)
                resource = register_gl_texture(tex_id, target=GL_TEXTURE_2D)
                self._cuda_slot = CudaGlTextureSlot(
                    tex_id=tex_id,
                    resource=resource,
                    width=self._w,
                    height=self._h,
                    rgba=True,
                )
                self._cuda_uploaded_key = None

            upload_key = self._device_upload_key()
            if upload_key != self._cuda_uploaded_key or need_new:
                rgba = ensure_rgba_u8(self._device_rgb)
                self._rgba_device = rgba  # keep alive across map
                upload_device_rgba_to_gl(self._cuda_slot, rgba)
                self._cuda_uploaded_key = upload_key
            return True
        except Exception as e:
            import logging

            logging.getLogger(__name__).info(
                "[CUDA_GL] register/upload failed; falling back: %s", e
            )
            self._cuda_upload_failed = True
            try:
                self._release_cuda_gl(None if context_already_current else widget)
            except Exception:
                pass
            return False

    def _apply_painter_gl_matrices(self, painter: QPainter, fns) -> None:
        """Map item pixel space through QPainter's transform (Compatibility profile)."""
        from PyQt6.QtGui import QTransform

        GL_PROJECTION = 0x1701
        GL_MODELVIEW = 0x1700
        device = painter.device()
        dpr = 1.0
        try:
            dpr = float(device.devicePixelRatioF())
        except Exception:
            try:
                dpr = float(device.devicePixelRatio())
            except Exception:
                dpr = 1.0
        dw = max(1.0, float(device.width()) * dpr)
        dh = max(1.0, float(device.height()) * dpr)
        fns.glMatrixMode(GL_PROJECTION)
        fns.glLoadIdentity()
        # Top-left origin to match QPainter device coords.
        fns.glOrtho(0.0, dw, dh, 0.0, -1.0, 1.0)
        fns.glMatrixMode(GL_MODELVIEW)
        fns.glLoadIdentity()
        t = painter.transform()
        if dpr != 1.0:
            # Logical (painter) -> device pixels: apply the painter transform
            # FIRST, then the DPR scale. Qt's row-vector convention means
            # `A * B` applies A first, so the DPR factor must be on the RIGHT.
            #
            # The reverse (fromScale(dpr, dpr) * t) scales the item's geometry
            # by dpr but leaves the painter's TRANSLATION in logical pixels --
            # the quad then lands at t.dx() instead of t.dx() * dpr, i.e. too
            # far left/up by (1 - 1/dpr) of the offset, while still being the
            # correct SIZE. That was the "image sits off-center with a black
            # gap on one side" bug: invisible at 100% scaling, ~115px of left
            # shift at 125% on a 1400px view, and invisible to Qt's own
            # hit-testing (mapFromScene still reported the image centered,
            # because only the GL draw was wrong -- not the scene geometry).
            t = t * QTransform.fromScale(dpr, dpr)
        # Column-major 4×4 for column vector GL transforms.
        mat = [
            t.m11(),
            t.m12(),
            0.0,
            0.0,
            t.m21(),
            t.m22(),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            t.dx(),
            t.dy(),
            0.0,
            1.0,
        ]
        fns.glLoadMatrixf(mat)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: ARG002
        # A GL context is current here, which is the only place it reliably
        # is -- release anything dropped while it was not.
        if self._pending_cuda_release:
            try:
                self._drain_pending_cuda_releases(widget)
            except Exception:
                pass
        # Device path: CUDA→GL texture then native textured quad.
        if self._device_rgb is not None and not self._cuda_upload_failed:
            vp = widget
            if vp is None:
                # QGraphicsView usually passes the viewport as widget.
                try:
                    sc = self.scene()
                    if sc is not None:
                        for v in sc.views():
                            vp = v.viewport()
                            break
                except Exception:
                    vp = None
            if vp is not None:
                try:
                    painter.beginNativePainting()
                    # Context is current after beginNativePainting — avoid makeCurrent.
                    if not self._ensure_cuda_gl(vp, context_already_current=True):
                        painter.endNativePainting()
                        raise RuntimeError("cuda-gl ensure failed")
                    fns = self._gl_fns
                    GL_TEXTURE_2D = 0x0DE1
                    GL_BLEND = 0x0BE2
                    GL_DEPTH_TEST = 0x0B71
                    GL_TEXTURE_ENV = 0x2300
                    GL_TEXTURE_ENV_MODE = 0x2200
                    GL_REPLACE = 0x1E01
                    fns.glDisable(GL_BLEND)
                    fns.glDisable(GL_DEPTH_TEST)
                    self._apply_painter_gl_matrices(painter, fns)
                    fns.glEnable(GL_TEXTURE_2D)
                    try:
                        fns.glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE)
                    except Exception:
                        pass
                    try:
                        fns.glColor4f(1.0, 1.0, 1.0, 1.0)
                    except Exception:
                        pass
                    fns.glBindTexture(GL_TEXTURE_2D, self._cuda_slot.tex_id)
                    w, h = float(self._w), float(self._h)
                    # DeviceRgb row0 = image top. cudaMemcpy2DToArray writes that to
                    # GL texture row y=0. With Y-down glOrtho (top-left item origin),
                    # sample V=0 at the top edge — do not invert V.
                    fns.glBegin(0x0007)  # GL_QUADS
                    fns.glTexCoord2f(0.0, 0.0)
                    fns.glVertex2f(0.0, 0.0)
                    fns.glTexCoord2f(1.0, 0.0)
                    fns.glVertex2f(w, 0.0)
                    fns.glTexCoord2f(1.0, 1.0)
                    fns.glVertex2f(w, h)
                    fns.glTexCoord2f(0.0, 1.0)
                    fns.glVertex2f(0.0, h)
                    fns.glEnd()
                    fns.glBindTexture(GL_TEXTURE_2D, 0)
                    fns.glDisable(GL_TEXTURE_2D)
                    painter.endNativePainting()
                    return
                except Exception as e:
                    try:
                        painter.endNativePainting()
                    except Exception:
                        pass
                    import logging

                    logging.getLogger(__name__).info(
                        "[CUDA_GL] native paint failed; falling back: %s", e
                    )
                    self._cuda_upload_failed = True

            # Fallback: host QImage path once CUDA-GL fails.
            if self._qimage is None:
                try:
                    arr = self._device_rgb.to_numpy()
                    self.set_rgb_uint8(arr)
                except Exception:
                    return

        if self._qimage is None or self._qimage.isNull():
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(QPointF(0.0, 0.0), self._qimage)


def pinch_zoom_factor(value: float) -> float:
    """Scale factor for one macOS pinch event (``value`` = magnification delta).

    exp() tracks the fingers 1:1 like Preview / Photos and is symmetric:
    spreading then pinching by the same amount returns to the same scale.
    (The old ``1 + 0.5*value`` moved at half finger speed.)
    """
    return float(math.exp(max(-1.0, min(1.0, float(value)))))


def wheel_zoom_factor(angle_dy: int, pixel_dy: int = 0) -> float:
    """Ctrl+wheel zoom factor proportional to the delta: 1.25x per 120 notch."""
    d = float(angle_dy or 0)
    if not d:
        d = float(pixel_dy or 0) * 1.5  # pixelDelta-only devices: ~80 px per notch
    if not d:
        return 1.0
    return float(1.25 ** max(-2.0, min(2.0, d / 120.0)))


class WheelNavGate:
    """Turn fit-mode scroll into photo navigation: one photo per gesture.

    Phased devices (macOS trackpads, Magic Mouse) report ScrollBegin /
    Update / End then ScrollMomentum. Navigating per event with a time
    cooldown let a single flick's ~1 s of inertia step through several
    photos. Here a phased gesture fires once, after ``threshold`` units of
    travel, and momentum is ignored. Classic wheels (NoScrollPhase) fire per
    notch; the host's cooldown still debounces those.
    """

    def __init__(self, threshold: int = 60) -> None:
        self.threshold = int(threshold)
        self._accum = 0
        self._fired = False

    def feed(self, phase, delta: int) -> int:
        P = Qt.ScrollPhase
        if phase == P.ScrollMomentum:
            return 0
        if phase == P.ScrollBegin:
            self._accum, self._fired = 0, False
        if phase == P.ScrollEnd:
            self._accum, self._fired = 0, False
            return 0
        if phase == P.NoScrollPhase:
            return -1 if delta > 0 else (1 if delta < 0 else 0)
        if self._fired or not delta:
            return 0
        self._accum += int(delta)
        if abs(self._accum) >= self.threshold:
            self._fired = True
            return -1 if self._accum > 0 else 1
        return 0


class GpuImageView(QGraphicsView):
    """Hardware-accelerated single image viewport.

    Coordinate model: scene units == image pixels, whichever way the canvas is
    turned (``view_rotation``). ``current_scale()`` is therefore
    "view pixels per image pixel"; a scale of 1.0 means 100% (actual pixels).
    """

    # bool: True when showing fit-to-window, False when zoomed
    fitModeChanged = pyqtSignal(bool)
    # float: current scale (view px per image px); 1.0 == 100%
    zoomChanged = pyqtSignal(float)
    # int: +1 request next image, -1 request previous image (plain wheel in fit mode)
    wheelNavigate = pyqtSignal(int)
    # Image pixel coordinates (scene space) where the user double-clicked.
    doubleClickedAt = pyqtSignal(QPointF)
    # Image pixel coordinates (scene space) where the user clicked while color-pick
    # mode was armed (see set_color_pick_mode). One-shot: mode disarms after firing.
    colorPickRequested = pyqtSignal(QPointF)
    # Dodge & burn brush: (scene_x, scene_y, pressure 0..1, is_stroke_end).
    # Emitted continuously while painting (set_dodge_burn_mode(True)) so the
    # host can stamp+repaint per point; is_stroke_end=True on release, the
    # host's cue to edge-snap the touched region and trigger the exact
    # (worker-thread) re-render.
    dodgeBurnStroke = pyqtSignal(QPointF, float, bool)
    # Negative (exclude, label=0) click for SAM / AI Selection: Right-click or
    # Alt+Left-click while set_click_tool_mode(True) is active.
    aiNegativeClick = pyqtSignal(QPointF)
    # Interactive Linear / Radial gradient mask drag: (kind, normalized_params, is_end)
    gradientMaskDragged = pyqtSignal(str, dict, bool)
    # Guided Upright: a line was drawn or removed; the number there are now.
    guidesChanged = pyqtSignal(int)
    # A placed gradient's handle was dragged: (kind, new params, is_end).
    gradientHandleDragged = pyqtSignal(str, dict, bool)
    # Mouse left the photo (or the view) while a brush tool was armed — host
    # should disarm Dodge/Burn/Eraser/Heal so the tool does not stay sticky.
    brushToolLeftImage = pyqtSignal()
    # Vertical wheel/trackpad delta while D&B is armed — host nudges Brush Size
    # instead of navigating images.
    dodgeBurnBrushSizeWheel = pyqtSignal(int)
    # Two-finger HORIZONTAL scroll while a hold-to-paint stroke is live: adjust
    # Brush Flow/Strength (the orthogonal axis to vertical = size).
    dodgeBurnBrushStrengthWheel = pyqtSignal(int)
    # Fingers lifted after a mid-stroke two-finger resize: host resets its
    # per-stroke stamp anchor so the resumed stamp is not flow-scaled against
    # the pre-pause position.
    dodgeBurnResumeAfterResize = pyqtSignal()
    # Crop overlay: insets changed / drag finished (CropLeft/Right/Top/Bottom).
    cropInsetsChanged = pyqtSignal(float, float, float, float)
    cropEditingFinished = pyqtSignal()

    # Absolute floor for set_scale; wheel zoom cannot go below fit_scale() (fit-to-window).
    MIN_SCALE = 0.01
    # Pinch / wheel cap (400%). Space and double-click use zoom_to_actual() at 100%.
    MAX_SCALE = 4.0
    _FIT_SCALE_EPS = 1.002  # treat within ~0.2% of fit as fit-to-window
    _shortcut_handler: Any

    def __init__(self, parent=None, background="#14120F"):
        # Attributes read from event()/viewportEvent() must exist before super().__init__()
        # because Qt may deliver events during construction.
        self._fit_mode = True
        self._wheel_nav_gate = WheelNavGate()
        self._wheel_navigate_in_fit = True
        self._zoom_intent_100 = False
        self._zoom_locked = False
        self._has_pixmap = False
        self._img_w = 0
        self._img_h = 0
        self._overlay_item = None
        self._clipping_item = None
        self._inspection_item = None
        self._inspection_render = None
        self._photo_serial = 0  # goes up with every new image shown
        self._grid_mode = "off"
        self._shortcut_handler = None
        self._edr_initialized = False
        self.file_path = None
        self._dodge_burn_mode = False
        # True once the pointer has landed on the image at least once since
        # the tool was armed. Guards _maybe_emit_brush_tool_left_image so
        # arming (D/B/X, or clicking the tool button) while the cursor is
        # still over the Adjust panel / letterbox margin can't immediately
        # disarm itself on the very next mouse-move -- only a genuine
        # "was on the image, now isn't" transition should disarm.
        self._dodge_burn_confirmed_on_image = False
        # Hold-to-paint: True while a brush hotkey is physically held (paint
        # gate, decoupled from the persistent _dodge_burn_mode context).
        self._db_key_held = False
        # True between a two-finger-scroll ScrollBegin and ScrollEnd while a
        # hold-to-paint stroke is live: stamping is suspended so the user can
        # resize the brush mid-stroke without painting, and the stroke stays
        # open (one undo unit) until the fingers lift and painting resumes.
        self._brush_resizing = False
        # Per-gesture dominant-axis lock: None until the first significant
        # delta, then "size" (vertical) or "flow" (horizontal) for the rest of
        # the gesture, so a slightly diagonal scroll can't nudge both.
        self._resize_axis = None
        self._brush_hud = None  # lazily-created transient readout label
        self._crop_mode = False
        self._export_drag_enabled = True
        self._drag_start_pos = None
        self._drag_started = False
        self._color_pick_mode = False
        self._compare_active = False
        self._compare_dragging_divider = False
        self._view_rotation = 0

        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._item)

        # Sibling of the image (not a child of _item) so Show Mask stays
        # visible on both the QPixmap and RGB-GL display paths.
        self._mask_item = QGraphicsPixmapItem()
        self._mask_item.setOpacity(0.45)
        self._mask_item.setZValue(5)
        self._mask_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._mask_item.hide()
        self._mask_overlay_wanted = False
        self._mask_overlay_mask = None
        self._mask_overlay_mode = "color"
        self._mask_overlay_color = "ember"
        self._mask_overlay_opacity = 0.62
        self._brush_cursor_mode = "add"
        self._gradient_tool_mode = None
        self._gradient_drag_start = None
        self._gradient_guide_item = None
        # Handles for the selected, already-placed gradient (see
        # gradient_handles.py). Shown only while no tool is armed.
        self._gh_kind = None
        self._gh_params = None
        self._gh_items = []
        self._gh_drag = None
        self._gh_cursor_set = False
        self._gh_rotate_cursor = None
        self._scene.addItem(self._mask_item)

        # Dodge/burn brush preview: soft radial falloff (matches stamp kernel).
        self._brush_cursor_item = QGraphicsPixmapItem()
        self._brush_cursor_item.setZValue(25)
        self._brush_cursor_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        self._brush_cursor_item.hide()
        # Set by set_click_tool_mode: AI Selection routes strokes like a brush
        # but is aimed at a point, so it must not draw a brush circle.
        self._click_tool_mode = False
        self._dodge_burn_brush_radius = 40.0
        self._dodge_burn_brush_flow = 0.55
        self._brush_cursor_pixmap_r = -1.0
        self._brush_cursor_pixmap_flow = -1.0
        self._brush_cursor_pixmap_feather = -1.0
        self._dodge_burn_brush_feather = 0.70
        self._scene.addItem(self._brush_cursor_item)

        # Opt-in RGB→OpenGL paint path (RAWVIEWER_GPU_GL_TEX=1): skips QPixmap.
        self._rgb_item = RgbGlImageItem()
        self._rgb_item.setZValue(0)
        self._rgb_item.hide()
        self._scene.addItem(self._rgb_item)
        self._use_rgb_gl = False

        # Dashed focus / subject overlay rectangle (scene coords == image pixels). Uses a
        # cosmetic pen so the on-screen line width stays constant at any zoom level.
        self._grid_item = CompositionGridGraphicsItem()
        self._scene.addItem(self._grid_item)

        self._inspection_item = QGraphicsPixmapItem()
        self._inspection_item.setZValue(4)  # over the photo, under mask tints
        self._inspection_item.hide()
        self._scene.addItem(self._inspection_item)
        self._clipping_item = QGraphicsPixmapItem()
        self._clipping_item.setZValue(15)
        self._clipping_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self._clipping_item.hide()
        self._scene.addItem(self._clipping_item)

        # Compare-with-original split view (Adjust panel only). The original
        # (unedited) render sits in an overlay item above the always-current
        # edited pixmap in self._item, cropped to only the region left of a
        # draggable divider -- so the main item/zoom/pan/fit machinery needs
        # no changes at all; this is purely an additional overlay.
        self._compare_split_frac = 0.5
        self._compare_original_pixmap = QPixmap()
        self._compare_overlay_item = QGraphicsPixmapItem()
        self._compare_overlay_item.setZValue(12)
        self._compare_overlay_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._compare_overlay_item.hide()
        self._scene.addItem(self._compare_overlay_item)

        from rawviewer_ui.crop_overlay import CropOverlayItem

        self._crop_item = CropOverlayItem()
        self._crop_item.hide()
        self._crop_item.insetsChanged.connect(self.cropInsetsChanged.emit)
        self._crop_item.editingFinished.connect(self.cropEditingFinished.emit)
        self._scene.addItem(self._crop_item)

        self._compare_divider_line = QGraphicsLineItem()
        self._compare_divider_line.setZValue(13)
        pen = QPen(QColor(255, 255, 255, 220))
        pen.setCosmetic(True)
        pen.setWidth(2)
        self._compare_divider_line.setPen(pen)
        self._compare_divider_line.hide()
        self._scene.addItem(self._compare_divider_line)

        self._compare_divider_handle = CompareHandleItem()
        self._compare_divider_handle.setZValue(14)
        self._compare_divider_handle.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
        self._compare_divider_handle.setBrush(QColor(0, 0, 0, 140))
        self._compare_divider_handle.hide()
        self._scene.addItem(self._compare_divider_handle)

        self.setRenderHints(
            QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing
        )
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Interactive zoom anchors itself in zoom_by(). AnchorUnderMouse keeps
        # the last mouse-move scene point, which stays at the scene origin
        # until the pointer has moved over this view — pinch then grows out of
        # a corner instead of the point under the fingers.
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setBackgroundBrush(QColor(background))
        self.setStyleSheet(f"border: none; background-color: {background};")
        self.setOptimizationFlag(
            QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True
        )
        self.viewport().setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._maybe_enable_opengl()
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(500, self._enable_macos_edr)

        # Centered placeholder text shown when no image is loaded (parity with the
        # legacy QLabel instruction screen, which the GPU view would otherwise cover).
        self._placeholder = QLabel(self.viewport())
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._placeholder.setStyleSheet(
            "QLabel { color: #666; font-size: 15px; background-color: transparent; }"
        )
        self._placeholder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._placeholder.hide()

    def set_file_path(self, file_path: str) -> None:
        self.file_path = file_path

    # ------------------------------------------------------------------ setup
    def _maybe_enable_opengl(self) -> None:
        if not opengl_viewport_enabled():
            # A GL viewport always repaints in full, and the overlays (brush
            # ring, gradient handles, guides) were built against that. Partial
            # updates could leave trails behind them.
            self.setViewportUpdateMode(
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate
            )
            return
        try:
            from PyQt6.QtGui import QSurfaceFormat
            from PyQt6.QtOpenGLWidgets import QOpenGLWidget

            gl = QOpenGLWidget()
            # CUDA↔GL Phase 2c paints with fixed-function textured quads
            # (glBegin / GL_TEXTURE_2D). Qt6's default Core Profile strips
            # those; without Compatibility the item fills with a solid colour.
            fmt = QSurfaceFormat()
            fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
            fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
            # Ask for a 10-bit drawable so 16-bit preview sources are not
            # crushed to 8-bit at composite time. 16-bit GL contexts failed
            # to become valid on this stack; 10-bit succeeded.
            fmt.setRedBufferSize(10)
            fmt.setGreenBufferSize(10)
            fmt.setBlueBufferSize(10)
            fmt.setAlphaBufferSize(2)
            if gpu_cuda_gl_enabled():
                fmt.setVersion(3, 3)
                fmt.setProfile(
                    QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile
                )
                fmt.setDepthBufferSize(24)
                fmt.setStencilBufferSize(8)
            gl.setFormat(fmt)
            gl.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.setViewport(gl)
            # Re-enable tracking on the new viewport (HoverMove works before first click).
            self.viewport().setMouseTracking(True)
            self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
            self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
            self.viewport().setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        except Exception:
            # Raster fallback keeps the feature working without a GL context.
            pass


    def _enable_macos_edr(self) -> None:
        """Enable macOS EDR (Extended Dynamic Range) support on the viewport's CALayer."""
        if getattr(self, "_edr_initialized", False):
            return
        import platform
        if platform.system() == "Darwin":
            from common_image_loader import is_macos_edr_enabled
            if not is_macos_edr_enabled():
                return
            try:
                import objc
                vp = self.viewport()
                if vp is None:
                    return
                ptr = int(vp.winId())
                if not ptr:
                    return
                view = objc.objc_object(c_void_p=ptr)
                view.setWantsLayer_(True)
                layer = view.layer()
                if layer is not None:
                    layer.setWantsExtendedDynamicRangeContent_(True)
                    self._edr_initialized = True
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug(f"Failed to enable EDR on CALayer: {e}")



    # ------------------------------------------------------------------ state
    def has_pixmap(self) -> bool:
        return self._has_pixmap

    def is_fit_mode(self) -> bool:
        return self._fit_mode

    def is_at_fit_scale(self) -> bool:
        """True when the view transform matches fit-to-window (within tolerance)."""
        if not self._has_pixmap:
            return True
        return self.current_scale() <= self.fit_scale() * self._FIT_SCALE_EPS

    def _zoom_in_blocked(self) -> bool:
        if not self._has_pixmap or self._item.pixmap() is None:
            return False
        return self.current_scale() >= self.MAX_SCALE - 1e-9

    def set_dodge_burn_mask_overlay(self, mask, show: bool) -> None:
        self._mask_overlay_wanted = bool(show)
        self._mask_overlay_mask = mask if show else None
        if not show or mask is None or getattr(mask, "is_empty", True):
            self._mask_item.hide()
            self._mask_item.setPixmap(QPixmap())
            return
        self.update_dodge_burn_mask(mask)
        self._mask_item.show()

    @staticmethod
    def _dodge_burn_overlay_rgba(data, is_heal: bool):
        """uint8 RGBA overlay for a (sub-)region of mask.data (float32)."""
        import numpy as np

        h, w = data.shape
        overlay = np.zeros((h, w, 4), dtype=np.uint8)
        if is_heal:
            cov = np.clip(data, 0.0, 1.0)
            on = cov > 0.02
            overlay[on, 1] = 220  # G
            overlay[on, 3] = np.clip(cov[on] * 200.0 + 40.0, 0, 255).astype(np.uint8)
        else:
            # Red for Dodge (positive), Blue for Burn (negative)
            pos_mask = data > 0
            overlay[pos_mask, 0] = 255  # R
            overlay[pos_mask, 3] = np.clip(
                data[pos_mask] / 1.5 * 180.0 + 40.0, 0, 255
            ).astype(np.uint8)

            neg_mask = data < 0
            overlay[neg_mask, 2] = 255  # B
            overlay[neg_mask, 3] = np.clip(
                -data[neg_mask] / 1.5 * 180.0 + 40.0, 0, 255
            ).astype(np.uint8)
        return overlay

    def hide_mask_overlay(self) -> None:
        """Take the overlay down (the Mask toggle going off)."""
        self._mask_overlay_wanted = False
        self._mask_item.hide()
        self._mask_item.setPixmap(QPixmap())
        self._mask_overlay_shape = None

    def set_mask_overlay_mode(self, mode: str) -> str:
        valid = {k for k, _ in MASK_OVERLAY_MODES}
        m = str(mode or "color").strip().lower()
        self._mask_overlay_mode = m if m in valid else "color"
        return self._mask_overlay_mode

    def mask_overlay_mode(self) -> str:
        return str(getattr(self, "_mask_overlay_mode", "color") or "color")

    def cycle_mask_overlay_mode(self) -> str:
        order = [k for k, _ in MASK_OVERLAY_MODES]
        cur = self.mask_overlay_mode()
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else order[0]
        return self.set_mask_overlay_mode(nxt)

    def set_mask_overlay_color(self, color_key: str) -> str:
        k = str(color_key or "ember").strip().lower()
        self._mask_overlay_color = k if k in MASK_OVERLAY_COLORS else "ember"
        return self._mask_overlay_color

    def mask_overlay_color(self) -> str:
        return str(getattr(self, "_mask_overlay_color", "ember") or "ember")

    def set_mask_overlay_opacity(self, opacity: float) -> None:
        self._mask_overlay_opacity = max(0.15, min(1.0, float(opacity)))

    def set_brush_cursor_mode(self, mode: str) -> None:
        want = "erase" if str(mode or "").lower() == "erase" else "add"
        if getattr(self, "_brush_cursor_mode", "add") != want:
            self._brush_cursor_mode = want
            self._brush_cursor_pixmap_r = -1.0
            self._refresh_brush_cursor_placement()

    def set_gradient_tool_mode(self, mode: str | None) -> None:
        """Arm interactive Linear or Radial gradient drag on the canvas."""
        m = (mode or "").strip().lower()
        self._gradient_tool_mode = m if m in ("linear", "radial") else None
        self._gradient_drag_start = None
        self._clear_gradient_guide()
        self._apply_pointer_cursor()

    def _clear_gradient_guide(self) -> None:
        item = getattr(self, "_gradient_guide_item", None)
        if item is not None:
            try:
                self._scene.removeItem(item)
            except Exception:
                pass
            self._gradient_guide_item = None

    # ------------------------------------------------ placed-gradient handles
    def set_gradient_handles(self, kind: str | None, params: dict | None) -> None:
        """Show move / rotate / feather handles for a placed gradient mask."""
        if kind not in ("linear", "radial") or not isinstance(params, dict):
            self.clear_gradient_handles()
            return
        if self._gh_drag is not None and kind == self._gh_kind:
            return  # mid-drag: the drag owns the params
        self._gh_kind = kind
        self._gh_params = dict(params)
        self.setMouseTracking(True)
        self._gh_redraw()

    def clear_gradient_handles(self) -> None:
        for item in self._gh_items:
            try:
                self._scene.removeItem(item)
            except Exception:
                pass
        self._gh_items = []
        self._gh_kind = None
        self._gh_params = None
        self._gh_drag = None
        self._gh_set_cursor(None)
        if not self._dodge_burn_mode:
            self.setMouseTracking(False)

    def has_gradient_handles(self) -> bool:
        return self._gh_kind is not None

    def gradient_handle_params(self) -> dict | None:
        return dict(self._gh_params) if self._gh_params else None

    def _gh_scale(self) -> float:
        """Screen pixels per image pixel at the current zoom."""
        t = self.transform()
        return max(1e-6, math.hypot(t.m11(), t.m12()))

    def _gh_active(self) -> bool:
        """Handles take presses only when no tool owns the photo."""
        return bool(
            self._gh_kind
            and self._gh_params
            and self._has_pixmap
            and not self._dodge_burn_mode
            and getattr(self, "_gradient_tool_mode", None) is None
            and not self.is_crop_mode()
            and not self.is_color_pick_mode()
        )

    def _gh_redraw(self) -> None:
        if not hasattr(self, "_gh_items"):
            return
        for item in self._gh_items:
            try:
                self._scene.removeItem(item)
            except Exception:
                pass
        self._gh_items = []
        if not self._gh_kind or not self._gh_params or not self._has_pixmap:
            return
        from rawviewer_ui import gradient_handles as gh

        w, h = float(self._img_w), float(self._img_h)
        if w <= 0 or h <= 0:
            return
        shadow = QPen(QColor(0, 0, 0, 150), 3.0)
        shadow.setCosmetic(True)

        def pen(width: float, dashed: bool = False) -> QPen:
            p = QPen(QColor(255, 255, 255, 235), width)
            p.setCosmetic(True)
            if dashed:
                p.setStyle(Qt.PenStyle.DashLine)
            return p

        def add(item, z=31):
            item.setZValue(z)
            self._scene.addItem(item)
            self._gh_items.append(item)
            return item

        def add_line(a, b, fg: QPen):
            for pn, z in ((shadow, 31), (fg, 32)):
                it = QGraphicsLineItem(a[0], a[1], b[0], b[1])
                it.setPen(pn)
                add(it, z)

        def add_marker(pt, *, pin: bool):
            import theme as _theme

            r = 6.0 if pin else 4.0
            it = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r) if pin else QGraphicsRectItem(-r, -r, 2 * r, 2 * r)
            it.setFlag(it.GraphicsItemFlag.ItemIgnoresTransformations, True)
            it.setPos(pt[0], pt[1])
            border = QPen(QColor(255, 255, 255, 240), 1.5)
            border.setCosmetic(True)
            it.setPen(border)
            it.setBrush(QBrush(QColor(_theme.EMBER) if pin else QColor(30, 30, 30, 220)))
            add(it, 34)

        if self._gh_kind == "linear":
            p0, p1 = gh.linear_points(self._gh_params, w, h)
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            length = math.hypot(dx, dy) or 1.0
            nrm = (-dy / length, dx / length)
            c = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
            # Start (full effect) solid, end (no effect) dashed, centre solid.
            for pt, fg in ((p0, pen(1.3)), (c, pen(1.6)), (p1, pen(1.3, dashed=True))):
                seg = gh.clip_line_to_rect(pt, nrm, w, h)
                if seg is not None:
                    add_line(seg[0], seg[1], fg)
            add_marker(c, pin=True)
        else:
            c, rx, ry, a = gh.radial_geometry(self._gh_params, w, h)
            feather = max(0.02, min(1.0, float(self._gh_params.get("feather", 0.5))))
            for k, fg, z in (
                (1.0, shadow, 31),
                (1.0, pen(1.5), 32),
                (1.0 - feather, pen(1.0, dashed=True), 32),
            ):
                if k <= 0.01:
                    continue
                it = QGraphicsEllipseItem(-rx * k, -ry * k, 2 * rx * k, 2 * ry * k)
                it.setPen(fg)
                it.setPos(c[0], c[1])
                it.setRotation(math.degrees(a))
                add(it, z)
            for pt in gh.radial_side_points(self._gh_params, w, h).values():
                add_marker(pt, pin=False)
            add_marker(c, pin=True)

    def _gh_part_at(self, view_pos) -> str | None:
        if not self._gh_active():
            return None
        from rawviewer_ui import gradient_handles as gh

        q = self.mapToScene(view_pos)
        return gh.hit(
            self._gh_kind,
            self._gh_params,
            float(self._img_w),
            float(self._img_h),
            (q.x(), q.y()),
            self._gh_scale(),
        )

    def _gh_cursor_for(self, part: str | None, view_pos):
        if part is None:
            return None
        from rawviewer_ui import gradient_handles as gh

        if part == gh.MOVE:
            return Qt.CursorShape.SizeAllCursor
        if part == gh.ROTATE:
            return self._gh_rotate_cursor_shape()
        w, h = float(self._img_w), float(self._img_h)
        if self._gh_kind == "linear":
            p0, p1 = gh.linear_points(self._gh_params, w, h)
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        else:
            c, _rx, _ry, a = gh.radial_geometry(self._gh_params, w, h)
            if part in (gh.RADIAL_RX_POS, gh.RADIAL_RX_NEG):
                ang = a
            elif part in (gh.RADIAL_RY_POS, gh.RADIAL_RY_NEG):
                ang = a + math.pi / 2.0
            else:
                q = self.mapToScene(view_pos)
                ang = math.atan2(q.y() - c[1], q.x() - c[0])
        deg = (math.degrees(ang) + self._view_rotation) % 180.0
        if deg < 22.5 or deg >= 157.5:
            return Qt.CursorShape.SizeHorCursor
        if deg < 67.5:
            return Qt.CursorShape.SizeFDiagCursor
        if deg < 112.5:
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.SizeBDiagCursor

    def _gh_rotate_cursor_shape(self):
        """A curved double arrow: Qt has no rotate cursor of its own."""
        if self._gh_rotate_cursor is None:
            from PyQt6.QtGui import QCursor, QPainterPath

            size = 26
            pm = QPixmap(size, size)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            path = QPainterPath()
            rect = QRectF(5, 5, 16, 16)
            path.arcMoveTo(rect, 200)
            path.arcTo(rect, 200, 140)
            end = path.currentPosition()
            start = path.pointAtPercent(0.0)
            for pt, dx, dy in ((start, 1, -1), (end, -1, -1)):
                path.moveTo(pt)
                path.lineTo(pt.x() + 4 * dx, pt.y())
                path.moveTo(pt)
                path.lineTo(pt.x(), pt.y() + 4 * dy * -1)
            for color, width in ((QColor(0, 0, 0, 200), 4.0), (QColor(255, 255, 255), 1.8)):
                painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawPath(path)
            painter.end()
            self._gh_rotate_cursor = QCursor(pm, size // 2, size // 2)
        return self._gh_rotate_cursor

    def _gh_set_cursor(self, shape) -> None:
        vp = self.viewport()
        if shape is None:
            if self._gh_cursor_set:
                self._gh_cursor_set = False
                self._apply_pointer_cursor()
            return
        vp.setCursor(shape)
        self._gh_cursor_set = True

    def _gradient_creation_end(self, kind: str, p0: QPointF, view_pos, modifiers) -> QPointF:
        """End point of a gradient being drawn; Shift snaps it.

        Linear: the drag direction snaps to 15 degree steps (so horizontal
        and vertical are easy). Radial: a circle rather than an ellipse.
        """
        p1 = self._clamped_scene_point(view_pos)
        if not (modifiers & Qt.KeyboardModifier.ShiftModifier):
            return p1
        if kind == "linear":
            from rawviewer_ui import gradient_handles as gh

            x, y = gh.snap_direction((p0.x(), p0.y()), (p1.x(), p1.y()))
            return QPointF(x, y)
        dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
        r = max(abs(dx), abs(dy))
        return QPointF(p0.x() + math.copysign(r, dx or 1.0), p0.y() + math.copysign(r, dy or 1.0))

    def _draw_gradient_guide(self, kind: str, p0: QPointF, p1: QPointF) -> None:
        from PyQt6.QtGui import QPainterPath

        self._clear_gradient_guide()
        path = QPainterPath()
        if kind == "linear":
            path.moveTo(p0)
            path.lineTo(p1)
            # Perpendicular feather edge markers at start and end
            dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
            dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
            nx, ny = -dy / dist * 160.0, dx / dist * 160.0
            for pt in (p0, p1):
                path.moveTo(pt.x() - nx, pt.y() - ny)
                path.lineTo(pt.x() + nx, pt.y() + ny)
        elif kind == "radial":
            rx = max(2.0, abs(p1.x() - p0.x()))
            ry = max(2.0, abs(p1.y() - p0.y()))
            path.addEllipse(p0, rx, ry)
            path.addEllipse(p0, rx * 0.5, ry * 0.5)
        item = self._scene.addPath(path, QPen(QColor(255, 255, 255, 220), 1.5))
        item.setZValue(30)
        self._gradient_guide_item = item

    def _extract_current_bw_background(self, h: int, w: int):
        """Return uint8 (h, w) grayscale copy of currently displayed photo for Color-on-B&W overlay.

        Cached on (pixmap cacheKey, h, w): the overlay is rebuilt on every
        brush dab / gradient drag tick, but the photo underneath only changes
        when a new preview lands -- re-reading and converting a full pixmap per
        tick was the bulk of Color-on-B&W's cost.
        """
        try:
            import numpy as np

            # Not self._item: a 16-bit preview is drawn by another item.
            key = (self._photo_serial, int(self._item.pixmap().cacheKey()), int(h), int(w))
            cached = getattr(self, "_bw_background_cache", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            pm = self._item.pixmap()
            if pm is None or pm.isNull():
                pm = self.pixmap()
            if pm is None or pm.isNull():
                return None
            qimg = pm.toImage().scaled(
                w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation
            ).convertToFormat(QImage.Format.Format_RGBA8888)
            ptr = qimg.constBits()
            ptr.setsize(h * w * 4)
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))
            import cv2

            gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)  # same BT.601 weights
            gray.setflags(write=False)  # shared across ticks: callers must not mutate
            self._bw_background_cache = (key, gray)
            return gray
        except Exception:
            return None

    def update_mask_layer_overlay(self, layers, active_index, max_dim=None) -> None:
        """Lightroom-style mask overlay supporting 5 verification modes:
          - ``color``: truthful linear color tint (Ember / Red / Green / White / Black)
          - ``color_bw``: color tint over desaturated B&W photo
          - ``white_on_black``: pure B&W alpha matte (reveals any faint un-erased spots)
          - ``image_on_black``: solid black outside mask
          - ``image_on_white``: solid white outside mask
        """
        self._mask_overlay_wanted = True
        import numpy as np

        entries = []
        for i, layer in enumerate(layers or []):
            if not getattr(layer, "enabled", True):
                continue
            if getattr(layer, "overlay_hidden", False):
                continue
            entries.append((i, layer))
        if not entries:
            self._mask_item.hide()
            self._mask_item.setPixmap(QPixmap())
            self._mask_overlay_shape = None
            return

        h = w = 0
        for _i, layer in entries:
            lh, lw = layer.frame_shape() if hasattr(layer, "frame_shape") else layer.alpha.shape[:2]
            if lh * lw > h * w:
                h, w = lh, lw
        if h <= 0 or w <= 0:
            self._mask_item.hide()
            self._mask_item.setPixmap(QPixmap())
            self._mask_overlay_shape = None
            return

        if max_dim:
            longest = max(h, w)
            if longest > int(max_dim):
                scale = float(max_dim) / float(longest)
                h = max(1, int(round(h * scale)))
                w = max(1, int(round(w * scale)))

        mode = self.mask_overlay_mode()
        active_tint = MASK_OVERLAY_COLORS.get(self.mask_overlay_color(), _MASK_TINT_ACTIVE)
        opacity = float(getattr(self, "_mask_overlay_opacity", 0.62))

        order = [e for e in entries if e[0] != active_index]
        order += [e for e in entries if e[0] == active_index]

        # Build combined active/context coverage maps cleanly.
        active_cov = np.zeros((h, w), dtype=np.float32)
        other_cov = np.zeros((h, w), dtype=np.float32)
        for index, layer in order:
            try:
                alpha = layer.effective_alpha_at(h, w)
            except Exception:
                continue
            cov = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
            if index == active_index or active_index is None:
                np.maximum(active_cov, cov, out=active_cov)
            else:
                np.maximum(other_cov, cov, out=other_cov)

        union_cov = np.maximum(active_cov, other_cov)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        if mode == "white_on_black":
            # Pure B&W alpha matte: opaque black where unmasked, white proportional to coverage.
            v = np.clip(union_cov * 255.0, 0, 255).astype(np.uint8)
            rgba[..., 0] = v
            rgba[..., 1] = v
            rgba[..., 2] = v
            rgba[..., 3] = 255
        elif mode in ("image_on_black", "image_on_white"):
            fill = 0 if mode == "image_on_black" else 255
            rgba[..., 0] = fill
            rgba[..., 1] = fill
            rgba[..., 2] = fill
            rgba[..., 3] = np.clip((1.0 - union_cov) * 255.0, 0, 255).astype(np.uint8)
        elif mode == "color_bw":
            bw = self._extract_current_bw_background(h, w)
            if bw is None:
                bw = np.full((h, w), 128, dtype=np.uint8)
            bw_f = bw.astype(np.float32)
            # Blend color tint onto B&W base so erased areas show crisp grayscale photo.
            t_a = np.clip(active_cov * opacity, 0.0, 1.0)
            t_o = np.clip(other_cov * opacity * 0.75, 0.0, 1.0) * (1.0 - t_a)
            base_w = np.clip(1.0 - t_a - t_o, 0.0, 1.0)
            for c in range(3):
                val = bw_f * base_w + float(active_tint[c]) * t_a + float(_MASK_TINT_OTHER[c]) * t_o
                rgba[..., c] = np.clip(val, 0, 255).astype(np.uint8)
            rgba[..., 3] = 255
        else:
            # Standard Color Overlay: truthful linear alpha (no +45 floor, no double opacity).
            on_other = other_cov > 0.01
            if bool(on_other.any()):
                rgba[on_other, 0] = _MASK_TINT_OTHER[0]
                rgba[on_other, 1] = _MASK_TINT_OTHER[1]
                rgba[on_other, 2] = _MASK_TINT_OTHER[2]
                rgba[on_other, 3] = np.clip(
                    other_cov[on_other] * (255.0 * opacity * 0.75), 0, 255
                ).astype(np.uint8)
            on_act = active_cov > 0.01
            if bool(on_act.any()):
                rgba[on_act, 0] = active_tint[0]
                rgba[on_act, 1] = active_tint[1]
                rgba[on_act, 2] = active_tint[2]
                rgba[on_act, 3] = np.clip(
                    active_cov[on_act] * (255.0 * opacity), 0, 255
                ).astype(np.uint8)

        rgba = np.ascontiguousarray(rgba)
        qimg = QImage(
            rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()
        self._mask_item.setOpacity(1.0)
        self._mask_item.setPixmap(QPixmap.fromImage(qimg))
        self._mask_overlay_shape = (h, w)
        self._mask_overlay_is_heal = None
        self._mask_item.setOffset(0, 0)
        if self._img_w > 0 and self._img_h > 0 and (w != self._img_w or h != self._img_h):
            self._mask_item.setTransform(
                QTransform().scale(self._img_w / w, self._img_h / h)
            )
        else:
            self._mask_item.setTransform(QTransform())
        self._mask_item.show()

    def update_dodge_burn_mask(self, mask, dirty_bbox=None) -> None:
        """Refresh the red/blue mask overlay when Show Mask is on.

        Callers may invoke this during painting even if the item was just
        shown; skip only when the user has Show Mask off.

        ``dirty_bbox`` (x0, y0, x1, y1, mask-pixel coords) lets a live brush
        stroke repaint only the touched region instead of rebuilding +
        re-uploading the full mask-resolution RGBA buffer on every throttled
        tick -- that full rebuild (even after dropping the old cv2.resize-to-
        display-size step) was still O(full mask image) per tick, not O(brush
        area) like the actual stamping code, and was the remaining cause of
        brush lag with Show Mask on for large edit-base resolutions.
        """
        if not getattr(self, "_mask_overlay_wanted", False):
            return
        self._mask_item.setOpacity(0.45)
        self._mask_overlay_mask = mask
        if mask is None or getattr(mask, "is_empty", True):
            self._mask_item.hide()
            self._mask_item.setPixmap(QPixmap())
            self._mask_overlay_shape = None
            return

        h, w = mask.data.shape

        try:
            from raw_spot_heal import HealMask

            is_heal = isinstance(mask, HealMask)
        except Exception:
            is_heal = False

        cur_pixmap = self._mask_item.pixmap()
        can_incremental = (
            dirty_bbox is not None
            and getattr(self, "_mask_overlay_shape", None) == (h, w)
            and getattr(self, "_mask_overlay_is_heal", None) == is_heal
            and cur_pixmap is not None
            and not cur_pixmap.isNull()
        )

        if can_incremental:
            x0, y0, x1, y1 = dirty_bbox
            pad = 2
            x0 = max(0, int(x0) - pad)
            y0 = max(0, int(y0) - pad)
            x1 = min(w, int(x1) + pad)
            y1 = min(h, int(y1) + pad)
            if x1 <= x0 or y1 <= y0:
                return
            patch = self._dodge_burn_overlay_rgba(mask.data[y0:y1, x0:x1], is_heal)
            import numpy as np

            patch = np.ascontiguousarray(patch)
            qimg = QImage(
                patch.data,
                patch.shape[1],
                patch.shape[0],
                patch.strides[0],
                QImage.Format.Format_RGBA8888,
            ).copy()
            pm = cur_pixmap
            painter = QPainter(pm)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.drawImage(x0, y0, qimg)
            painter.end()
            self._mask_item.setPixmap(pm)
        else:
            overlay = self._dodge_burn_overlay_rgba(mask.data, is_heal)
            import numpy as np

            # Keep the overlay at the mask's own (usually much lower)
            # resolution and let the graphics item scale it up via
            # QTransform instead of cv2.resize-ing a full-display-size
            # buffer -- that resize was the original dominant cost here.
            overlay = np.ascontiguousarray(overlay)
            qimg = QImage(
                overlay.data,
                overlay.shape[1],
                overlay.shape[0],
                overlay.strides[0],
                QImage.Format.Format_RGBA8888,
            ).copy()
            self._mask_item.setPixmap(QPixmap.fromImage(qimg))
            self._mask_overlay_shape = (h, w)
            self._mask_overlay_is_heal = is_heal

        self._mask_item.setOffset(0, 0)
        if self._img_w > 0 and self._img_h > 0 and (w != self._img_w or h != self._img_h):
            self._mask_item.setTransform(
                QTransform().scale(self._img_w / w, self._img_h / h)
            )
        else:
            self._mask_item.setTransform(QTransform())
        if not self._mask_item.isVisible():
            self._mask_item.show()

    def _refresh_dodge_burn_mask_overlay_size(self) -> None:
        """Re-fit the mask overlay after the displayed pixmap size changes.

        Dodge/Burn keeps a numpy mask and rebuilds; mask-layer overlays keep
        only the pixmap + ``_mask_overlay_shape``, so anamorphic / crop size
        changes used to leave their tint stuck on the pre-stretch transform.
        """
        if not getattr(self, "_mask_overlay_wanted", False):
            return
        mask = getattr(self, "_mask_overlay_mask", None)
        if mask is not None:
            self.update_dodge_burn_mask(mask)
            return
        shape = getattr(self, "_mask_overlay_shape", None)
        if shape is None:
            return
        h, w = int(shape[0]), int(shape[1])
        if h <= 0 or w <= 0:
            return
        self._mask_item.setOffset(0, 0)
        if self._img_w > 0 and self._img_h > 0 and (w != self._img_w or h != self._img_h):
            self._mask_item.setTransform(
                QTransform().scale(self._img_w / w, self._img_h / h)
            )
        else:
            self._mask_item.setTransform(QTransform())

    def _mouse_stroke_pressure(self, event) -> float:
        """Pressure for mouse/trackpad dodge-burn stamps (0.05..1).

        Stylus pressure comes from ``tabletEvent``. Mouse/trackpad usually
        report a flat 1.0 via Qt; on macOS Force Touch trackpads we also
        read ``NSEvent.pressure()`` when the current event carries real
        force data. If neither varies, fall back to full strength.
        """
        try:
            p = float(event.pressure())
            if 0.02 < p < 0.999:
                return max(0.05, min(1.0, p))
        except Exception:
            pass
        if sys.platform == "darwin":
            try:
                from AppKit import NSApp

                nev = NSApp.currentEvent()
                if nev is not None:
                    p = float(nev.pressure())
                    # Non-force events often report 0.0; treat as "no data".
                    if p > 0.02:
                        return max(0.05, min(1.0, p))
            except Exception:
                pass
        return 1.0

    def wants_zoom_in_toggle(self) -> bool:
        """Whether Space / double-click should enter 100% zoom (not zoom out to fit)."""
        return self._fit_mode or self.is_at_fit_scale()

    def _sync_fit_mode_flag(self) -> None:
        """Align ``_fit_mode`` with the live transform (fixes stale-flag toggle bugs)."""
        if not self._has_pixmap:
            return
        # Coming back from the gallery, the view is painted before it has been
        # laid out. Nothing can be fitted into no space, so the scale stays 1.0,
        # which is not the user zooming to 100%. resizeEvent fits it next.
        viewport = self.viewport()
        if min(viewport.width(), viewport.height()) < 16:
            return
        if self.is_at_fit_scale() and not getattr(self, "_zoom_intent_100", False):
            self._fit_mode = True
        elif self.current_scale() >= 1.0 - 1e-4:
            self._fit_mode = False

    def current_scale(self) -> float:
        t = self.transform()
        return math.hypot(t.m11(), t.m12())

    def _set_zoom(self, scale: float) -> None:
        self.resetTransform()
        if self._view_rotation:
            self.rotate(self._view_rotation)
        self.scale(scale, scale)

    def view_rotation(self) -> int:
        """Clockwise quarter turns of the canvas, in degrees (0, 90, 180, 270).

        Adjust turns the canvas instead of the photo, so that crop, masks,
        guides and handles, which work in the photo's own pixels, turn with it.
        """
        return self._view_rotation

    def set_view_rotation(self, degrees: int) -> None:
        """Turn the canvas, keeping zoom and the point in the middle."""
        degrees = int(degrees) % 360
        if degrees == self._view_rotation:
            return
        middle = self.mapToScene(self.viewport().rect().center())
        scale = self.current_scale()
        fitted = self._fit_mode or self.is_at_fit_scale()
        self._view_rotation = degrees
        if not self._has_pixmap:
            return
        if fitted:
            self.fit_to_window()
        else:
            self._set_zoom(scale)
            self.centerOn(middle)
        self.viewport().update()

    def _turn_canvas(self, degrees: int) -> None:
        """Before a picture turned by the difference replaces the one on show.

        Moves the framing along: what is on screen stays where it is.
        """
        old, new = self._view_rotation, int(degrees) % 360
        w, h = self._img_w, self._img_h
        if not self._has_pixmap or w <= 0 or h <= 0:
            self._view_rotation = new
            return
        middle = self.mapToScene(self.viewport().rect().center())
        scale = self.current_scale()
        x, y = middle.x(), middle.y()
        quarter = (old - new) % 360
        if quarter == 90:
            x, y = h - y, x
        elif quarter == 180:
            x, y = w - x, h - y
        elif quarter == 270:
            x, y = y, w - x
        if quarter in (90, 270):
            w, h = h, w
        self._view_rotation = new
        self._img_w, self._img_h = w, h
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self._set_zoom(scale)
        self.centerOn(QPointF(x, y))

    def fit_scale(self) -> float:
        """View pixels per image pixel when the image is scaled to fit the viewport."""
        if not self._has_pixmap or self._img_w <= 0 or self._img_h <= 0:
            return self.MIN_SCALE
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        if self._view_rotation in (90, 270):
            vw, vh = vh, vw
        return min(vw / self._img_w, vh / self._img_h)

    def image_size(self):
        return (self._img_w, self._img_h)

    # ------------------------------------------------------------- placeholder
    def set_placeholder_text(self, text: str) -> None:
        self._placeholder.setText(text or "")
        self._update_placeholder()

    def _update_placeholder(self) -> None:
        if self._has_pixmap or not self._placeholder.text():
            self._placeholder.hide()
            return
        vp = self.viewport().rect()
        margin = 24
        self._placeholder.setGeometry(
            margin, margin, max(1, vp.width() - 2 * margin), max(1, vp.height() - 2 * margin)
        )
        self._placeholder.show()
        self._placeholder.raise_()

    # ----------------------------------------------------------------- overlay
    def set_overlay_rect(self, rect, color: QColor, line_width: int = 2) -> None:
        """Draw a dashed rectangle in image (scene) coordinates."""
        if rect is None:
            self.clear_overlay()
            return
        rectf = QRectF(rect)
        if rectf.isNull():
            self.clear_overlay()
            return
        if self._overlay_item is None:
            self._overlay_item = QGraphicsRectItem()  # no brush by default (outline only)
            self._overlay_item.setZValue(10)
            self._scene.addItem(self._overlay_item)
        pen = QPen(color)
        pen.setCosmetic(True)  # constant on-screen width regardless of zoom
        pen.setWidth(max(1, int(line_width)))
        pen.setStyle(Qt.PenStyle.DashLine)
        self._overlay_item.setPen(pen)
        self._overlay_item.setRect(rectf)
        self._overlay_item.show()

    def clear_overlay(self) -> None:
        if self._overlay_item is not None:
            self._overlay_item.hide()

    def set_clipping_overlay(self, pixmap: QPixmap | None) -> None:
        item = self._clipping_item
        if item is None:
            return
        if pixmap is None or pixmap.isNull():
            item.hide()
            return
        item.setPixmap(pixmap)
        item.setOffset(0, 0)
        item.show()

    # -- inspection view: the photo redrawn to make one thing easy to see ----
    def set_inspection(self, render) -> None:
        """Cover the photo with ``render(gray)`` (both uint8 HxW); None removes it.

        Painted only. Redrawn whenever a new render of the photo arrives, so
        it always shows the photo as it is now.
        """
        self._inspection_render = render
        self._refresh_inspection()

    # ------------------------------------------------ Guided Upright lines
    def set_guide_tool(self, on: bool) -> None:
        """Arm drawing of straight lines on the photo. Off forgets them."""
        on = bool(on) and self._has_pixmap
        if on == self.is_guide_tool():
            return
        self._guide_tool = on
        self._guides = []
        self._guide_drag = None
        if on:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self._apply_pointer_cursor()
        self._redraw_guides()

    def is_guide_tool(self) -> bool:
        return bool(getattr(self, "_guide_tool", False))

    def guides(self) -> list:
        """Drawn lines as (x0, y0, x1, y1) shares of the frame."""
        return list(getattr(self, "_guides", []))

    def clear_guides(self) -> None:
        self._guides = []
        self._redraw_guides()
        self.guidesChanged.emit(0)

    def _guide_share(self, view_pos) -> tuple:
        pt = self._clamped_scene_point(view_pos)
        return pt.x() / max(1, self._img_w), pt.y() / max(1, self._img_h)

    def _redraw_guides(self) -> None:
        item = getattr(self, "_guides_item", None)
        lines = self.guides() if self.is_guide_tool() else []
        drag = getattr(self, "_guide_drag", None)
        if drag is not None:
            lines.append(drag)
        if not lines:
            if item is not None:
                item.hide()
            return
        from PyQt6.QtGui import QPainterPath

        if item is None:
            item = self._guides_item = self._scene.addPath(QPainterPath())
            pen = QPen(QColor(*_MASK_TINT_ACTIVE), 2.0)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setZValue(30)
        path = QPainterPath()
        for x0, y0, x1, y1 in lines:
            path.moveTo(x0 * self._img_w, y0 * self._img_h)
            path.lineTo(x1 * self._img_w, y1 * self._img_h)
        item.setPath(path)
        item.show()

    def _guide_near(self, view_pos) -> int | None:
        """Index of the line within 10 screen pixels of ``view_pos``."""
        best, near = None, 10.0
        px, py = float(view_pos.x()), float(view_pos.y())
        for i, (x0, y0, x1, y1) in enumerate(self.guides()):
            a = self.mapFromScene(QPointF(x0 * self._img_w, y0 * self._img_h))
            b = self.mapFromScene(QPointF(x1 * self._img_w, y1 * self._img_h))
            dx, dy = b.x() - a.x(), b.y() - a.y()
            t = ((px - a.x()) * dx + (py - a.y()) * dy) / max(1.0, dx * dx + dy * dy)
            t = max(0.0, min(1.0, t))
            d = math.hypot(px - a.x() - t * dx, py - a.y() - t * dy)
            if d < near:
                best, near = i, d
        return best

    def _guide_press(self, event) -> None:
        from raw_upright import MAX_GUIDES

        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton:
            i = self._guide_near(pos)
            if i is not None:
                del self._guides[i]
                self._redraw_guides()
                self.guidesChanged.emit(len(self._guides))
        elif (
            event.button() == Qt.MouseButton.LeftButton
            and self._view_pos_on_image(pos)
            and len(self._guides) < MAX_GUIDES
        ):
            self._guide_drag = (*self._guide_share(pos), *self._guide_share(pos))

    def _guide_release(self) -> None:
        from raw_upright import MIN_GUIDE_SHARE

        x0, y0, x1, y1 = self._guide_drag
        self._guide_drag = None
        length = math.hypot((x1 - x0) * self._img_w, (y1 - y0) * self._img_h)
        if length >= MIN_GUIDE_SHARE * min(self._img_w, self._img_h):
            self._guides.append((x0, y0, x1, y1))
        self._redraw_guides()
        self.guidesChanged.emit(len(self._guides))

    def _refresh_inspection(self) -> None:
        self._redraw_guides()  # the frame may have a new pixel size
        render = getattr(self, "_inspection_render", None)
        if render is None or not self._has_pixmap:
            if self._inspection_item is not None:
                self._inspection_item.hide()
                self._inspection_item.setPixmap(QPixmap())
            return
        import numpy as np

        w, h = self._img_w, self._img_h
        gray = self._extract_current_bw_background(h, w)
        if gray is None:
            self._inspection_item.hide()
            return
        out = np.ascontiguousarray(render(gray), dtype=np.uint8)
        oh, ow = out.shape
        self._inspection_item.setPixmap(QPixmap.fromImage(
            QImage(out.data, ow, oh, ow, QImage.Format.Format_Grayscale8).copy()
        ))
        self._inspection_item.setTransform(QTransform().scale(w / ow, h / oh))
        self._inspection_item.show()

    def clear_clipping_overlay(self) -> None:
        if self._clipping_item is not None:
            self._clipping_item.hide()

    def pixmap(self) -> QPixmap:
        if getattr(self, "_use_rgb_gl", False):
            img = self._rgb_item.to_qimage()
            if img is not None and not img.isNull():
                if img.format() in (
                    QImage.Format.Format_RGBX64,
                    QImage.Format.Format_RGBA64,
                ):
                    img = img.convertToFormat(QImage.Format.Format_RGB888)
                return QPixmap.fromImage(img)
            return QPixmap()
        return self._item.pixmap() if getattr(self, "_has_pixmap", False) else QPixmap()

    def set_composition_grid_mode(self, mode: str) -> None:
        """Show composition guide lines in image (scene) coordinates."""
        self._grid_mode = mode if mode else "off"
        self._grid_item.set_grid(self._img_w, self._img_h, self._grid_mode)

    # ------------------------------------------------------------------ image
    def clear_pixmap_keep_placeholder_hidden(self) -> None:
        """Clear the displayed pixmap image but keep placeholder text hidden (e.g. during reload)."""
        self._item.setPixmap(QPixmap())

    def set_pixmap(
        self,
        pixmap: QPixmap,
        preserve_view=None,
        *,
        exact_framing: bool = False,
        rotation: int = 0,
    ) -> None:
        """Set the displayed image, on a canvas turned by ``rotation`` (view_rotation).

        ``preserve_view`` keeps the on-screen framing across a resolution upgrade
        (e.g. thumbnail -> full) while zoomed. Defaults to True when zoomed.

        ``exact_framing`` (implies preserving) additionally disables the
        snap-to-100% heuristics: used for same-content re-renders at varying
        resolutions (Adjust-panel live preview), where "100% of the current
        pixmap" is meaningless -- the tiers are stand-ins for the same image
        and only the on-screen magnification should ever be preserved.
        """
        if pixmap is None or pixmap.isNull():
            self._use_rgb_gl = False
            self._rgb_item.hide()
            self._rgb_item.clear_rgb()
            self._item.show()
            self._item.setPixmap(QPixmap())
            self._has_pixmap = False
            self._img_w = self._img_h = 0
            self.clear_overlay()
            self.clear_clipping_overlay()
            self.set_compare_mode(False)
            self._grid_item.set_grid(0, 0, self._grid_mode)
            self._refresh_inspection()
            self._update_placeholder()
            return

        # Pixmap path owns the scene image; hide the RGB-GL item.
        self._use_rgb_gl = False
        self._rgb_item.hide()
        self._rgb_item.clear_rgb()
        self._item.show()

        if self._view_rotation != int(rotation) % 360:
            self._turn_canvas(rotation)
        new_w, new_h = pixmap.width(), pixmap.height()
        old_w, old_h = self._img_w, self._img_h
        had_pixmap = self._has_pixmap

        if preserve_view is None:
            preserve_view = not self._fit_mode

        capture = preserve_view and had_pixmap and old_w > 0 and old_h > 0
        s_old = fx = fy = None
        was_fit_scale = False
        if capture:
            s_old = self.current_scale()
            # "Clearly above fit", not merely >= 100%: fit scale itself
            # exceeds 1.0 for content smaller than the viewport, and the
            # viewport can CHANGE between paints (gallery->single shows the
            # container mid-transition), which made a plain is_at_fit_scale()
            # comparison unreliable -- a fitted tile read as "user at 100%"
            # and snapped, poisoning the zoom-intent machinery.
            was_fit_scale = not (s_old > self.fit_scale() * 1.1)
            center_scene = self.mapToScene(self.viewport().rect().center())
            fx = center_scene.x() / old_w
            fy = center_scene.y() / old_h

        self._item.setPixmap(pixmap)
        self._item.setOffset(0, 0)
        self._scene.setSceneRect(QRectF(0, 0, new_w, new_h))
        self._gh_redraw()
        self._img_w, self._img_h = new_w, new_h
        self._has_pixmap = True
        self._grid_item.set_grid(new_w, new_h, self._grid_mode)
        if getattr(self, "_crop_mode", False) and getattr(self, "_crop_item", None) is not None:
            self._crop_item.set_image_size(new_w, new_h)
        if (new_w, new_h) != (old_w, old_h):
            self._refresh_dodge_burn_mask_overlay_size()
        self._update_placeholder()
        self._photo_serial += 1
        self._refresh_inspection()
        if self._compare_active and (new_w, new_h) != (old_w, old_h):
            # The compare-with-original crop/divider are computed from _img_w/_img_h
            # (see _update_compare_overlay); resync them whenever the displayed edited
            # pixmap's size changes while comparing, so a resolution swap (e.g. the
            # native-resolution preview being replaced by the Adjust panel's own,
            # differently-sized render) can never leave the overlay cropped against a
            # stale size until the user happens to toggle Compare off and back on.
            self._update_compare_overlay()

        if self._fit_mode or not capture:
            if self._fit_mode and not getattr(self, "_zoom_intent_100", False):
                self.fit_to_window()
            elif not capture:
                # Stale state: _fit_mode False but transform still at fit scale (e.g. zoom
                # requested before the first pixmap arrived). Refit so Space/double-click
                # toggles predictably instead of staying stuck at ~fit%.
                if self.is_at_fit_scale() and not getattr(self, "_zoom_intent_100", False):
                    self.fit_to_window()
            self._sync_fit_mode_flag()
            return

        # If user intended to zoom to 100% (actual pixels), do not scale down to
        # preserve the thumbnail's screen size. Only valid for a resolution
        # UPGRADE (new pixmap >= old): snapping a *smaller* same-content render
        # to scale 1.0 shrinks the on-screen image by old_w/new_w -- observed as
        # "editing a parameter zooms the image out" in the Adjust panel, whose
        # live preview swaps the full-res display buffer for a half-size (or
        # smaller fast-base) render. For downgrades, always preserve on-screen
        # framing, and skip the MAX_SCALE clamp for the same reason
        # set_pixmap_zoomed_at has allow_overscale: matching the previous
        # on-screen magnification on a low-res stand-in may need > MAX_SCALE,
        # and the later full-quality swap lands back inside the normal range.
        is_upgrade = new_w >= old_w - 1
        if (
            not exact_framing
            and is_upgrade
            and (
                getattr(self, "_zoom_intent_100", False)
                # s_old >= 1 means "user was at/above 100%" ONLY when the view
                # was not simply fitted: content smaller than the viewport has
                # a fit scale >= 1, and treating that as 100%-intent snapped a
                # freshly fitted gallery tile to "100%" on gallery->single
                # ("clicking a gallery image lands on a zoomed-in view").
                or (s_old is not None and s_old >= 1.0 - 1e-4 and not was_fit_scale)
            )
        ):
            s_new = 1.0
        else:
            # Preserve on-screen image scale: s_new * new_w == s_old * old_w
            s_new = max(self.MIN_SCALE, s_old * old_w / new_w)
            if is_upgrade and not exact_framing:
                s_new = min(self.MAX_SCALE, s_new)
        self._set_zoom(s_new)
        self.centerOn(QPointF(fx * new_w, fy * new_h))
        self._log_framing("preserve/pixmap")
        self._sync_fit_mode_flag()
        self.zoomChanged.emit(self.current_scale())

    def set_rgb_numpy(
        self, rgb, preserve_view=None, *, exact_framing: bool = False, rotation: int = 0
    ) -> bool:
        """Display HxWx3 uint8 or encoded uint16 RGB via ``drawImage``.

        uint16 frames stay in ``Format_RGBX64`` so the preview is not crushed
        through ``QPixmap``. Returns False if the buffer is unsuitable
        (caller should fall back to ``set_pixmap``). Framing semantics match
        ``set_pixmap``.
        """
        try:
            import numpy as np

            if rgb is None:
                return False
            arr = np.asarray(rgb)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return False
            if arr.dtype not in (np.uint8, np.uint16):
                return False
            new_h, new_w = int(arr.shape[0]), int(arr.shape[1])
            if new_w <= 0 or new_h <= 0:
                return False

            if self._view_rotation != int(rotation) % 360:
                self._turn_canvas(rotation)
            old_w, old_h = self._img_w, self._img_h
            had_pixmap = self._has_pixmap
            if preserve_view is None:
                preserve_view = not self._fit_mode
            capture = preserve_view and had_pixmap and old_w > 0 and old_h > 0
            s_old = fx = fy = None
            was_fit_scale = False
            if capture:
                s_old = self.current_scale()
                # See set_pixmap: "clearly above fit", not merely >= 100%.
                was_fit_scale = not (s_old > self.fit_scale() * 1.1)
                center_scene = self.mapToScene(self.viewport().rect().center())
                fx = center_scene.x() / old_w
                fy = center_scene.y() / old_h

            self._item.hide()
            self._item.setPixmap(QPixmap())
            self._rgb_item.set_rgb_uint8(arr)
            self._rgb_item.show()
            self._use_rgb_gl = True

            self._scene.setSceneRect(QRectF(0, 0, new_w, new_h))

            self._gh_redraw()
            self._img_w, self._img_h = new_w, new_h
            self._has_pixmap = True
            self._grid_item.set_grid(new_w, new_h, self._grid_mode)
            if self.is_crop_mode():
                self._crop_item.set_image_size(new_w, new_h)
            if (new_w, new_h) != (old_w, old_h):
                self._refresh_dodge_burn_mask_overlay_size()
            self._update_placeholder()
            self._photo_serial += 1
            self._refresh_inspection()
            if self._compare_active and (new_w, new_h) != (old_w, old_h):
                self._update_compare_overlay()

            if self._fit_mode or not capture:
                if self._fit_mode and not getattr(self, "_zoom_intent_100", False):
                    self.fit_to_window()
                elif not capture:
                    if self.is_at_fit_scale() and not getattr(self, "_zoom_intent_100", False):
                        self.fit_to_window()
                self._sync_fit_mode_flag()
                return True

            is_upgrade = new_w >= old_w - 1
            if (
                not exact_framing
                and is_upgrade
                and (
                    getattr(self, "_zoom_intent_100", False)
                    # See set_pixmap: fit scale >= 1 for content smaller
                    # than the viewport must not read as 100%-intent.
                    or (s_old is not None and s_old >= 1.0 - 1e-4 and not was_fit_scale)
                )
            ):
                s_new = 1.0
            else:
                s_new = max(self.MIN_SCALE, s_old * old_w / new_w)
                if is_upgrade and not exact_framing:
                    s_new = min(self.MAX_SCALE, s_new)
            self._set_zoom(s_new)
            self.centerOn(QPointF(fx * new_w, fy * new_h))
            self._log_framing("preserve/rgb_numpy")
            self._sync_fit_mode_flag()
            self.zoomChanged.emit(self.current_scale())
            return True
        except Exception:
            return False

    def set_device_rgb(
        self, device_rgb, preserve_view=None, *, exact_framing: bool = False, rotation: int = 0
    ) -> bool:
        """Display a CUDA ``DeviceRgb`` via CUDA↔GL (no host download for paint).

        Falls back to ``set_rgb_numpy`` if interop is unavailable. Framing
        matches ``set_pixmap`` / ``set_rgb_numpy``.
        """
        try:
            if device_rgb is None or not hasattr(device_rgb, "shape"):
                return False
            new_h = int(device_rgb.shape[0])
            new_w = int(device_rgb.shape[1])
            if new_w <= 0 or new_h <= 0:
                return False
            if not self.is_opengl_viewport():
                # No GL context → download and use host path.
                return self.set_rgb_numpy(
                    device_rgb.to_numpy(),
                    preserve_view=preserve_view,
                    exact_framing=exact_framing,
                    rotation=rotation,
                )

            if self._view_rotation != int(rotation) % 360:
                self._turn_canvas(rotation)
            old_w, old_h = self._img_w, self._img_h
            had_pixmap = self._has_pixmap
            if preserve_view is None:
                preserve_view = not self._fit_mode
            capture = preserve_view and had_pixmap and old_w > 0 and old_h > 0
            s_old = fx = fy = None
            was_fit_scale = False
            if capture:
                s_old = self.current_scale()
                # See set_pixmap: "clearly above fit", not merely >= 100%.
                was_fit_scale = not (s_old > self.fit_scale() * 1.1)
                center_scene = self.mapToScene(self.viewport().rect().center())
                fx = center_scene.x() / old_w
                fy = center_scene.y() / old_h

            self._item.hide()
            self._item.setPixmap(QPixmap())
            self._rgb_item.set_device_rgb(device_rgb)
            self._rgb_item.show()
            self._use_rgb_gl = True

            self._scene.setSceneRect(QRectF(0, 0, new_w, new_h))

            self._gh_redraw()
            self._img_w, self._img_h = new_w, new_h
            self._has_pixmap = True
            self._grid_item.set_grid(new_w, new_h, self._grid_mode)
            if self.is_crop_mode():
                self._crop_item.set_image_size(new_w, new_h)
            if (new_w, new_h) != (old_w, old_h):
                self._refresh_dodge_burn_mask_overlay_size()
            self._update_placeholder()
            self._photo_serial += 1
            self._refresh_inspection()
            if self._compare_active and (new_w, new_h) != (old_w, old_h):
                self._update_compare_overlay()

            if self._fit_mode or not capture:
                if self._fit_mode and not getattr(self, "_zoom_intent_100", False):
                    self.fit_to_window()
                elif not capture:
                    if self.is_at_fit_scale() and not getattr(self, "_zoom_intent_100", False):
                        self.fit_to_window()
                self._sync_fit_mode_flag()
                return True

            is_upgrade = new_w >= old_w - 1
            if (
                not exact_framing
                and is_upgrade
                and (
                    getattr(self, "_zoom_intent_100", False)
                    # See set_pixmap: fit scale >= 1 for content smaller
                    # than the viewport must not read as 100%-intent.
                    or (s_old is not None and s_old >= 1.0 - 1e-4 and not was_fit_scale)
                )
            ):
                s_new = 1.0
            else:
                s_new = max(self.MIN_SCALE, s_old * old_w / new_w)
                if is_upgrade and not exact_framing:
                    s_new = min(self.MAX_SCALE, s_new)
            self._set_zoom(s_new)
            self.centerOn(QPointF(fx * new_w, fy * new_h))
            self._log_framing("preserve/device_rgb")
            self._sync_fit_mode_flag()
            self.zoomChanged.emit(self.current_scale())
            return True
        except Exception:
            return False

    def clear(self) -> None:
        self.clear_image(show_placeholder=True)

    def clear_image(self, *, show_placeholder: bool = True) -> None:
        """Drop the current image; optionally show the empty-state placeholder."""
        self._use_rgb_gl = False
        try:
            self._rgb_item.hide()
            self._rgb_item.clear_rgb()
        except Exception:
            pass
        self._item.show()
        self._item.setPixmap(QPixmap())
        self._has_pixmap = False
        self._img_w = self._img_h = 0
        self.clear_overlay()
        self.clear_clipping_overlay()
        self.set_compare_mode(False)
        self._grid_item.set_grid(0, 0, self._grid_mode)
        if show_placeholder:
            self._update_placeholder()
        else:
            self._placeholder.hide()

    def has_heavy_pixmap(self) -> bool:
        return bool(getattr(self, "_has_pixmap", False)) and max(
            int(getattr(self, "_img_w", 0) or 0),
            int(getattr(self, "_img_h", 0) or 0),
        ) >= 2048

    def is_opengl_viewport(self) -> bool:
        try:
            from PyQt6.QtOpenGLWidgets import QOpenGLWidget

            return isinstance(self.viewport(), QOpenGLWidget)
        except Exception:
            return False

    def release_for_gallery_entry(self) -> None:
        """Drop single-view image resources when switching to gallery.

        On Windows with an OpenGL viewport, clearing a large GL-backed pixmap
        while the widget is still *visible* can abort the process. Once the
        single-view container is hidden, clearing is safe and needed — otherwise
        a 30+ MP texture stays on the GPU while gallery tiles decode.
        """
        self.file_path = None
        if getattr(self, "_use_rgb_gl", False):
            try:
                self._rgb_item.hide()
                self._rgb_item.clear_rgb()
                self._use_rgb_gl = False
                self._item.show()
            except Exception:
                pass
        if sys.platform == "win32" and self.is_opengl_viewport():
            if self._viewport_hidden_for_teardown():
                self._safe_clear_opengl_pixmap()
            else:
                from PyQt6.QtCore import QTimer

                QTimer.singleShot(0, self._clear_for_gallery_if_hidden)
                QTimer.singleShot(50, self._clear_for_gallery_if_hidden)
                QTimer.singleShot(150, self._clear_for_gallery_if_hidden)
            return
        self.clear()

    def _viewport_hidden_for_teardown(self) -> bool:
        """True when this view (or an ancestor) is hidden — safe for GL pixmap drop."""
        w = self
        while w is not None:
            try:
                if not w.isVisible():
                    return True
            except Exception:
                return True
            w = w.parentWidget()
        return False

    def _safe_clear_opengl_pixmap(self) -> None:
        """Release GL texture backing the pixmap item (Windows gallery entry)."""
        vp = self.viewport()
        gl_widget = None
        try:
            from PyQt6.QtOpenGLWidgets import QOpenGLWidget

            if isinstance(vp, QOpenGLWidget):
                gl_widget = vp
                gl_widget.makeCurrent()
        except Exception:
            gl_widget = None
        try:
            self.clear()
        except Exception:
            pass
        finally:
            if gl_widget is not None:
                try:
                    gl_widget.doneCurrent()
                except Exception:
                    pass

    def _clear_for_gallery_if_hidden(self) -> None:
        if not self.has_heavy_pixmap():
            return
        if not self._viewport_hidden_for_teardown():
            return
        import logging

        logging.getLogger(__name__).info(
            "[GPU_VIEW] Clearing hidden OpenGL pixmap (%dx%d) for gallery entry",
            int(getattr(self, "_img_w", 0) or 0),
            int(getattr(self, "_img_h", 0) or 0),
        )
        self._safe_clear_opengl_pixmap()

    def capture_viewport_pixmap(self) -> QPixmap | None:
        """Capture the visible view for resolution cross-fade (OpenGL-safe).

        ANY snapshot of a live QOpenGLWidget surface — grabFramebuffer(),
        QGraphicsView.render() over a GL viewport, or viewport.grab() — can abort
        the process (SIGABRT/SIGSEGV) on several GL drivers when background
        decodes are in flight. This was originally guarded on Windows only, but
        reproduced identically on macOS (a real crash: grabFramebuffer() segfaulted
        on the main thread while a background thread was mid-decode in
        extract_thumbnail_from_image, right after a gallery->single-view click) --
        so the guard is unconditional now. Return None so the caller falls back to
        the cached on-screen pixmap for the crossfade instead of touching the GL
        surface at all.
        """
        if not self._has_pixmap:
            return None
        vp = self.viewport()
        w = max(1, vp.width())
        h = max(1, vp.height())
        is_gl_viewport = False
        try:
            from PyQt6.QtOpenGLWidgets import QOpenGLWidget

            is_gl_viewport = isinstance(vp, QOpenGLWidget)
        except Exception:
            is_gl_viewport = False

        if is_gl_viewport:
            return None
        try:
            target = QRect(0, 0, w, h)
            # Physical pixels: a 1x snapshot looks soft on a Retina display.
            dpr = float(vp.devicePixelRatioF())
            pix = QPixmap(round(w * dpr), round(h * dpr))
            pix.setDevicePixelRatio(dpr)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            self.render(painter, QRectF(target), target)
            painter.end()
            if not pix.isNull():
                return pix
        except Exception:
            pass
        try:
            snap = vp.grab()
            if snap is not None and not snap.isNull():
                return snap
        except Exception:
            pass
        return None

    def set_zoom_locked(self, locked: bool) -> None:
        """When True, keep fit-to-window; block pinch/wheel/100% zoom."""
        self._zoom_locked = bool(locked)

    def zoom_locked(self) -> bool:
        return bool(getattr(self, "_zoom_locked", False))

    def _zoom_in_blocked(self) -> bool:
        return self.zoom_locked()

    # ------------------------------------------------------------------ zoom
    def fit_to_window(self) -> None:
        self._fit_mode = True
        self._zoom_intent_100 = False
        if not self._has_pixmap:
            return
        # Drop the zoom-time pan margin so Fit recenters on the image itself.
        if self._img_w > 0 and self._img_h > 0:
            self._scene.setSceneRect(QRectF(0, 0, self._img_w, self._img_h))
        self._set_zoom(1.0)
        target = self._rgb_item if getattr(self, "_use_rgb_gl", False) else self._item
        self.fitInView(target, Qt.AspectRatioMode.KeepAspectRatio)
        self._log_framing("fit")
        self.fitModeChanged.emit(True)
        self.zoomChanged.emit(self.current_scale())

    def _log_framing(self, where: str) -> None:
        """Diagnostic for the 'image sits off-center with a black gap' report.

        Off by default; set RAWVIEWER_DEBUG_FRAMING=1 to trace where the image
        lands after a fit. Logs the three rects that must agree: the item's own
        rect, the scene rect the view scrolls within, and where the item
        actually ends up in viewport pixels. A left/right gap means the mapped
        item rect is not centered in the viewport -- and the offending rect
        (item vs scene) says which side of the pipeline put it there.
        """
        if not _env_true("RAWVIEWER_DEBUG_FRAMING"):
            return
        try:
            import logging

            target = self._rgb_item if getattr(self, "_use_rgb_gl", False) else self._item
            vp = self.viewport().rect()
            mapped = self.mapFromScene(target.boundingRect()).boundingRect()
            sr = self._scene.sceneRect()
            logging.getLogger(__name__).info(
                "[FRAMING] %s path=%s img=%dx%d scene=(%.0f,%.0f %.0fx%.0f) "
                "viewport=%dx%d item_on_screen=(x=%d y=%d %dx%d) "
                "gap_left=%d gap_right=%d gap_top=%d gap_bottom=%d scale=%.4f",
                where,
                "rgb_gl" if getattr(self, "_use_rgb_gl", False) else "pixmap",
                self._img_w, self._img_h,
                sr.x(), sr.y(), sr.width(), sr.height(),
                vp.width(), vp.height(),
                mapped.x(), mapped.y(), mapped.width(), mapped.height(),
                mapped.left() - vp.left(), vp.right() - mapped.right(),
                mapped.top() - vp.top(), vp.bottom() - mapped.bottom(),
                self.current_scale(),
            )
        except Exception:
            pass

    def zoom_to_actual(self) -> None:
        """100% — one image pixel per view pixel, centered on the image middle."""
        w, h = self._img_w, self._img_h
        cx = w * 0.5 if w > 0 else 0.0
        cy = h * 0.5 if h > 0 else 0.0
        self.zoom_to_actual_at(cx, cy)

    def zoom_to_actual_at(self, scene_x: float, scene_y: float) -> None:
        """100% zoom with the given image pixel centered in the viewport."""
        if not self._has_pixmap or self._zoom_in_blocked():
            return
        self._fit_mode = False
        self._zoom_intent_100 = True
        x = max(0.0, min(float(scene_x), max(0, self._img_w - 1)))
        y = max(0.0, min(float(scene_y), max(0, self._img_h - 1)))
        self._set_zoom(1.0)

        # Force this view's own deferred geometry-update event (posted by
        # scale()/resetTransform(), otherwise processed on the next event-loop
        # iteration) so centerOn() below sees up-to-date scrollbar ranges
        # instead of the pre-zoom ones -- centerOn's setValue() calls clamp
        # against stale bounds, mis-centering until Qt catches up on its own.
        # Scoped to this widget only: a full QApplication.processEvents()
        # here pumped EVERY queued event for the whole app (timers, other
        # widgets' input/paint, queued signal/slot deliveries) while
        # mid-transform, risking reentrancy into this method or navigation
        # code from unrelated handlers. sendPostedEvents(self, 0) only
        # flushes events already queued for this view.
        QApplication.sendPostedEvents(self, 0)

        self.centerOn(QPointF(x, y))

        self.fitModeChanged.emit(False)
        self.zoomChanged.emit(1.0)

    def set_pixmap_zoomed_at(
        self,
        pixmap: QPixmap,
        scene_x: float,
        scene_y: float,
        *,
        scale: float = 1.0,
        allow_overscale: bool = False,
    ) -> None:
        """Replace the image and apply zoom in one step (avoids a wrong-frame flash).

        ``allow_overscale``: skip the MAX_SCALE clamp. Used when displaying a
        low-resolution interim tier at the on-screen magnification its full
        resolution buffer will have (e.g. a 512px nav preview standing in for
        a 7000px sensor buffer at 100% needs ~13x) -- the subsequent same-file
        upgrade preserves on-screen scale, landing exactly back inside the
        normal range. Interactive zooming still clamps as usual.
        """
        if pixmap is None or pixmap.isNull():
            self.set_pixmap(QPixmap())
            return
        self._view_rotation = 0
        new_w, new_h = pixmap.width(), pixmap.height()
        self._item.setPixmap(pixmap)
        self._item.setOffset(0, 0)
        self._scene.setSceneRect(QRectF(0, 0, new_w, new_h))
        self._gh_redraw()
        self._img_w, self._img_h = new_w, new_h
        self._has_pixmap = True
        self._fit_mode = False
        intent_100 = float(scale) >= 1.0 - 1e-4
        self._zoom_intent_100 = intent_100
        self._grid_item.set_grid(new_w, new_h, self._grid_mode)
        self._update_placeholder()
        fit = self.fit_scale()
        s = float(scale)
        if s <= fit * self._FIT_SCALE_EPS:
            self.fit_to_window()
            return
        if not allow_overscale:
            s = min(self.MAX_SCALE, s)
        s = max(fit, s)
        x = max(0.0, min(float(scene_x), max(0, new_w - 1)))
        y = max(0.0, min(float(scene_y), max(0, new_h - 1)))
        self._set_zoom(s)

        # See zoom_to_actual_at: flush only this view's own posted geometry
        # update so centerOn() below uses fresh scrollbar ranges, without
        # pumping the whole application's event queue.
        QApplication.sendPostedEvents(self, 0)

        self.centerOn(QPointF(x, y))

        self.fitModeChanged.emit(False)
        self.zoomChanged.emit(self.current_scale())

    def center_on_image_point(self, scene_x: float, scene_y: float) -> None:
        """Pan so an image pixel is centered without changing zoom scale."""
        if not self._has_pixmap:
            return
        x = max(0.0, min(float(scene_x), max(0, self._img_w - 1)))
        y = max(0.0, min(float(scene_y), max(0, self._img_h - 1)))
        self.centerOn(QPointF(x, y))

    def toggle_fit(self) -> None:
        if not self._has_pixmap:
            return
        self._sync_fit_mode_flag()
        if self.wants_zoom_in_toggle():
            if self._zoom_in_blocked():
                return
            self.zoom_to_actual()
        else:
            self.fit_to_window()

    def set_scale(self, scale: float) -> None:
        fit = self.fit_scale()
        scale = float(scale)
        if scale <= fit * self._FIT_SCALE_EPS:
            self.fit_to_window()
            return
        if self._zoom_in_blocked() and scale > fit * self._FIT_SCALE_EPS:
            return
        scale = max(fit, min(self.MAX_SCALE, scale))
        self._set_zoom(scale)
        self._fit_mode = False
        self.fitModeChanged.emit(False)
        self.zoomChanged.emit(self.current_scale())

    def viewport_pos_for_global(self, global_pos) -> QPoint:
        """Map a global pointer position into this view's viewport pixels."""
        if hasattr(global_pos, "toPoint"):
            global_pos = global_pos.toPoint()
        return self.viewport().mapFromGlobal(QPoint(global_pos))

    def _zoom_anchor_view_pos(self, anchor=None) -> QPoint:
        """Viewport pixel that should stay fixed while the scale changes."""
        rect = self.viewport().rect()
        if anchor is not None:
            pt = QPoint(int(round(float(anchor.x()))), int(round(float(anchor.y()))))
        else:
            pt = self.viewport().mapFromGlobal(QCursor.pos())
        if rect.contains(pt):
            return pt
        return rect.center()

    def _ensure_anchor_pan_room(self) -> None:
        """Pad the scene so a zoom anchor can stay put before the image fills the view.

        Just after leaving Fit, the scaled image may be only a few pixels
        larger than the viewport. Scrollbars then cannot pan far enough to
        keep an off-centre pointer fixed, and the photo slides away from the
        fingers. A margin of one viewport lets that first step hold the point.
        """
        if not self._has_pixmap or self._img_w <= 0 or self._img_h <= 0:
            return
        scale = max(float(self.current_scale()), 1e-6)
        vp = self.viewport().rect()
        mx = float(vp.width()) / scale
        my = float(vp.height()) / scale
        if self._view_rotation in (90, 270):
            mx, my = my, mx
        self._scene.setSceneRect(
            QRectF(-mx, -my, float(self._img_w) + 2.0 * mx, float(self._img_h) + 2.0 * my)
        )

    def _keep_scene_point_under_view_pos(self, scene_pt: QPointF, view_pos: QPoint) -> None:
        """Pan so ``scene_pt`` lands back under ``view_pos`` after a scale."""
        # scale() posts a geometry update. centerOn / scrollbar writes clamp
        # against the pre-zoom range unless that update has been flushed.
        self._ensure_anchor_pan_room()
        QApplication.sendPostedEvents(self, 0)
        now = self.mapFromScene(scene_pt)
        dx = int(now.x() - view_pos.x())
        dy = int(now.y() - view_pos.y())
        if dx:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() + dx)
        if dy:
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() + dy)

    def zoom_by(self, factor: float, anchor=None) -> None:
        if not self._has_pixmap or factor <= 0:
            return
        fit = self.fit_scale()
        cur = self.current_scale()
        new = cur * factor
        if factor < 1.0 and new <= fit * self._FIT_SCALE_EPS:
            self.fit_to_window()
            return
        if self._zoom_in_blocked() and new > fit * self._FIT_SCALE_EPS:
            return
        new = max(fit, min(self.MAX_SCALE, new))
        if abs(new - cur) < 1e-9:
            return
        anchor_pos = self._zoom_anchor_view_pos(anchor)
        scene_pt = self.mapToScene(anchor_pos)
        # Scale about the scene origin, then pan the chosen point back under
        # the anchor. Qt's AnchorUnderMouse uses the last mouse-move scene
        # point, which is still (0, 0) until the pointer has moved over the
        # view, so a pinch grows out of the image corner.
        self.scale(new / cur, new / cur)
        self._keep_scene_point_under_view_pos(scene_pt, anchor_pos)
        self._fit_mode = False
        self.fitModeChanged.emit(False)
        self.zoomChanged.emit(self.current_scale())

    # ------------------------------------------------------------- color pick
    def set_color_pick_mode(self, enabled: bool) -> None:
        """Arm/disarm one-shot pixel picking (e.g. white-balance dropper).

        While armed, the next left click samples an image-pixel coordinate via
        ``colorPickRequested`` instead of starting a pan drag or export drag, then
        disarms itself. Call again with ``enabled=False`` to cancel without picking.
        """
        self._color_pick_mode = bool(enabled)
        if self._color_pick_mode:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()

    def is_color_pick_mode(self) -> bool:
        return bool(getattr(self, "_color_pick_mode", False))

    def set_dodge_burn_mode(self, enabled: bool) -> None:
        """Arm/disarm brush painting: mouse/tablet drags stamp dodgeBurnStroke
        instead of panning or driving the compare divider."""
        self._dodge_burn_mode = bool(enabled)
        if self._dodge_burn_mode:
            self._dodge_burn_confirmed_on_image = False
            self.set_crop_mode(False)
            self.setAttribute(Qt.WidgetAttribute.WA_TabletTracking, True)
            self.setMouseTracking(True)
        else:
            # Exiting the context also closes any in-progress hold-stroke.
            self.end_key_paint()
            self.setMouseTracking(False)
        self._apply_pointer_cursor()

    def set_click_tool_mode(self, on: bool) -> None:
        """The armed tool selects by clicking rather than painting.

        Stroke routing stays on -- AI Selection needs the press to reach the
        host the same way a brush does -- but the pointer must not be a brush
        circle. That circle is sized by Brush Size, which the tool does not
        read and cannot act on, so it invites aiming an area at something
        that only takes a point.
        """
        self._click_tool_mode = bool(on)
        self._apply_pointer_cursor()

    def _apply_pointer_cursor(self) -> None:
        """Cursor for the armed tool: brush circle, crosshair, or normal."""
        if getattr(self, "_gradient_tool_mode", None) in ("linear", "radial"):
            self._brush_cursor_item.hide()
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            return
        if not self._dodge_burn_mode:
            self._brush_cursor_item.hide()
            self.viewport().unsetCursor()
            return
        if getattr(self, "_click_tool_mode", False):
            self._brush_cursor_item.hide()
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            return
        # The circular preview replaces the OS cursor -- but only over the
        # photo. Armed from the panel, the pointer is not on the photo yet,
        # and a ring parked in the middle of it would be aiming nothing.
        view_pos = self._pointer_view_pos()
        if view_pos is not None and self._view_pos_on_image(view_pos):
            self._set_brush_ring_on_image(True)
            self._place_brush_cursor(self._clamped_scene_point(view_pos))
        else:
            self._set_brush_ring_on_image(False)

    def _pointer_view_pos(self):
        """The pointer in viewport coordinates, or None when outside it."""
        from PyQt6.QtGui import QCursor

        try:
            pos = self.viewport().mapFromGlobal(QCursor.pos())
        except Exception:
            return None
        return pos if self.viewport().rect().contains(pos) else None

    def _set_brush_ring_on_image(self, on: bool) -> None:
        """Brush ring over the photo; the normal arrow anywhere else.

        Off the photo -- the dark surround, or out into the Adjust panel --
        the ring was left clamped to the photo's edge with the OS cursor
        still hidden, so the pointer seemed to be stuck on the image.
        """
        if on:
            self._ensure_brush_cursor_pixmap()
            self.viewport().setCursor(Qt.CursorShape.BlankCursor)
            self._brush_cursor_item.show()
        else:
            self._brush_cursor_item.hide()
            self.viewport().unsetCursor()

    def begin_key_paint(self) -> None:
        """Hold-to-paint: a brush hotkey went down.

        Opens the key-driven paint gate. Painting itself is decoupled from the
        brush *context* (``_dodge_burn_mode``, which drives the cursor preview
        and wheel-to-resize and persists across holds): this only controls
        whether pointer movement stamps. If the pointer is already over the
        image, stamp immediately so a stationary tap leaves a single dab.
        """
        if not self._dodge_burn_mode or not self._has_pixmap:
            return
        self._db_key_held = True
        # The pointer is deliberately on the image for a hold; never let the
        # leave-image auto-disarm fire mid-hold.
        self._dodge_burn_confirmed_on_image = True
        from PyQt6.QtGui import QCursor

        view_pos = self.viewport().mapFromGlobal(QCursor.pos())
        if self._view_pos_on_image(view_pos):
            pt = self._clamped_scene_point(view_pos)
            self._place_brush_cursor(pt)
            self._dodge_burn_painting = True
            # No button is down, so Force Touch pressure is unavailable here by
            # design (accepted trade-off) -- stamp at full strength.
            self.dodgeBurnStroke.emit(pt, 1.0, False)

    def _normalised_image_point(self, view_pos) -> tuple:
        pt = self._clamped_scene_point(view_pos)
        w = max(1, int(getattr(self, "_img_w", 0) or 1) - 1)
        h = max(1, int(getattr(self, "_img_h", 0) or 1) - 1)
        return (
            max(0.0, min(1.0, pt.x() / float(w))),
            max(0.0, min(1.0, pt.y() / float(h))),
        )

    def begin_latched_paint(self) -> None:
        """Tap-to-paint: a brush hotkey tap armed the tool and latched it on.

        Same gate as ``begin_key_paint`` -- pointer movement stamps with no
        mouse button held -- except it stays open after the key comes back
        up. The tool is live until something disarms it (tapping the same key
        again, Esc, choosing another tool, switching image), so there is
        nothing to hold down: tap, sweep, tap off.

        Also used when Add / Erase is armed from the panel: those paths must
        open the same gate, otherwise the blank brush cursor appears but
        only a later P press actually paints.
        """
        self._db_paint_latched = True
        self.begin_key_paint()
        # begin_key_paint no-ops when the pixmap is not ready yet; keep the
        # move-to-paint gate open anyway so panel arming matches a P tap.
        if self._dodge_burn_mode:
            self._db_key_held = True

    def is_paint_latched(self) -> bool:
        return bool(getattr(self, "_db_paint_latched", False))

    def end_key_paint(self) -> None:
        """Hotkey released (or focus lost): close any active hold-stroke.

        Idempotent -- safe to call when no hold is in progress, which is what
        the focus-loss safety net relies on.
        """
        self._db_paint_latched = False
        self._db_key_held = False
        self._brush_resizing = False
        self._resize_axis = None
        self._hide_brush_hud()
        if getattr(self, "_dodge_burn_painting", False):
            self._dodge_burn_painting = False
            from PyQt6.QtGui import QCursor

            view_pos = self.viewport().mapFromGlobal(QCursor.pos())
            pt = self._clamped_scene_point(view_pos)
            self.dodgeBurnStroke.emit(pt, 1.0, True)

    def _show_brush_hud(self, text: str) -> None:
        """Transient readout during a resize gesture.

        With two axes (size vs flow) the cursor ring alone can't say which is
        changing -- flow has no visual analog -- so a small label names the
        parameter and value while the gesture is active. Anchored to the
        viewport (fixed screen position), not the scene, so it doesn't pan/zoom.
        """
        from PyQt6.QtCore import Qt as _Qt
        from PyQt6.QtWidgets import QLabel

        hud = self._brush_hud
        if hud is None:
            hud = QLabel(self.viewport())
            hud.setAttribute(_Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            # Hardcoded to match the app palette (VOID/INK/LINE); this widget
            # deliberately carries no theme-module dependency, like the rest of
            # the view's chrome.
            hud.setStyleSheet(
                "background-color: #14120f; color: #ede7dd; "
                "border: 1px solid #3a332a; border-radius: 6px; "
                "padding: 4px 10px; font-size: 14px; font-weight: 600;"
            )
            self._brush_hud = hud
        from i18n import translate_message

        hud.setText(translate_message(text))
        hud.adjustSize()
        vp = self.viewport()
        hud.move((vp.width() - hud.width()) // 2, 18)
        hud.show()
        hud.raise_()

    def _hide_brush_hud(self) -> None:
        if self._brush_hud is not None:
            self._brush_hud.hide()

    def set_dodge_burn_brush_radius(self, radius_px: float) -> None:
        """Brush radius in *display/scene* pixels (matches the Size slider)."""
        self._dodge_burn_brush_radius = max(2.0, float(radius_px))
        self._refresh_brush_cursor_placement()

    def set_dodge_burn_brush_flow(self, flow: float) -> None:
        """Per-stroke flow 0..1 — drives preview opacity (matches Brush Flow)."""
        self._dodge_burn_brush_flow = max(0.05, min(1.0, float(flow)))
        self._refresh_brush_cursor_placement()

    def set_dodge_burn_brush_feather(self, feather: float) -> None:
        """Edge softness 0..1 — must track the slider or the on-image ring
        stops describing what a stroke will actually cover."""
        self._dodge_burn_brush_feather = max(0.0, min(1.0, float(feather)))
        self._refresh_brush_cursor_placement()

    def _refresh_brush_cursor_placement(self) -> None:
        center = None
        if not self._brush_cursor_item.pixmap().isNull():
            off = self._brush_cursor_item.offset()
            pm = self._brush_cursor_item.pixmap()
            center = QPointF(
                off.x() + pm.width() * 0.5, off.y() + pm.height() * 0.5
            )
        self._ensure_brush_cursor_pixmap()
        if center is not None and self._brush_cursor_item.isVisible():
            self._place_brush_cursor(center)
        elif self._brush_cursor_item.isVisible():
            self._sync_brush_cursor_at_view_center()

    def _ensure_brush_cursor_pixmap(self) -> None:
        """Brush cursor: soft radial fill (opacity from flow, falloff from
        feather) plus Lightroom-style outer size ring and inner core ring."""
        r = float(getattr(self, "_dodge_burn_brush_radius", 40.0))
        flow = float(getattr(self, "_dodge_burn_brush_flow", 0.55))
        feather = float(getattr(self, "_dodge_burn_brush_feather", 0.70))
        # Rebuild when radius moves by >=0.5px, or flow/feather by >=2%.
        # Feather MUST be part of this key: without it the preview keeps the
        # softness it was first built with and stops describing what paints.
        if (
            abs(r - float(getattr(self, "_brush_cursor_pixmap_r", -1.0))) < 0.5
            and abs(flow - float(getattr(self, "_brush_cursor_pixmap_flow", -1.0)))
            < 0.02
            and abs(
                feather - float(getattr(self, "_brush_cursor_pixmap_feather", -1.0))
            )
            < 0.02
        ):
            if not self._brush_cursor_item.pixmap().isNull():
                return
        try:
            import numpy as np
            from raw_dodge_burn import circular_brush_falloff

            ri = max(2, int(np.ceil(r)))
            size = 2 * ri + 1
            falloff = circular_brush_falloff(
                0, size, 0, size, float(ri), float(ri), r, feather
            )
            rgba = np.zeros((size, size, 4), dtype=np.uint8)
            # Soft white fill; peak alpha scales with Brush Flow so the preview
            # matches how strong each stamp will land.
            peak_alpha = 40.0 + flow * 160.0  # ~48 at flow 0.05 … ~200 at 1.0
            rgba[..., 0:3] = 255
            rgba[..., 3] = np.clip(falloff * peak_alpha, 0, 255).astype(np.uint8)
            rgba = np.ascontiguousarray(rgba)
            qimg = QImage(
                rgba.data,
                size,
                size,
                rgba.strides[0],
                QImage.Format.Format_RGBA8888,
            ).copy()
            # Lightroom-style dual-ring cursor: outer ring = full brush size,
            # inner ring = core unfeathered size, center + / - = Add / Erase.
            pm = QPixmap.fromImage(qimg)
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            cx = float(ri) + 0.5
            cy = float(ri) + 0.5
            outer_r = max(1.5, r - 0.75)
            # Subtle dark shadow + crisp light outer ring (dashed when feathered)
            outer_pen_bg = QPen(QColor(0, 0, 0, 140), 2.0)
            outer_pen_fg = QPen(QColor(255, 255, 255, 220), 1.1)
            if feather > 0.05:
                outer_pen_bg.setStyle(Qt.PenStyle.DashLine)
                outer_pen_fg.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(outer_pen_bg)
            painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)
            painter.setPen(outer_pen_fg)
            painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

            inner_r = outer_r * max(0.0, 1.0 - feather)
            if inner_r >= 2.0 and feather > 0.05:
                painter.setPen(QPen(QColor(0, 0, 0, 130), 2.0))
                painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)
                painter.setPen(QPen(QColor(255, 255, 255, 215), 1.0))
                painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

            # Center + (Add) or - (Erase) crosshair
            arm = min(4.5, max(2.0, outer_r * 0.22))
            is_erase = getattr(self, "_brush_cursor_mode", "add") == "erase"
            for pen in (QPen(QColor(0, 0, 0, 160), 2.2), QPen(QColor(255, 255, 255, 235), 1.1)):
                painter.setPen(pen)
                painter.drawLine(QPointF(cx - arm, cy), QPointF(cx + arm, cy))
                if not is_erase:
                    painter.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy + arm))
            painter.end()

            self._brush_cursor_item.setPixmap(pm)
            self._brush_cursor_pixmap_r = r
            self._brush_cursor_pixmap_flow = flow
            self._brush_cursor_pixmap_feather = feather
        except Exception:
            # Fallback: empty — cursor still hidden OS-side while armed.
            self._brush_cursor_item.setPixmap(QPixmap())
            self._brush_cursor_pixmap_r = -1.0
            self._brush_cursor_pixmap_flow = -1.0
            self._brush_cursor_pixmap_feather = -1.0

    def _place_brush_cursor(self, scene_pt: QPointF) -> None:
        self._ensure_brush_cursor_pixmap()
        pm = self._brush_cursor_item.pixmap()
        if pm.isNull():
            return
        self._brush_cursor_item.setOffset(
            scene_pt.x() - pm.width() * 0.5,
            scene_pt.y() - pm.height() * 0.5,
        )

    def _sync_brush_cursor_at_view_center(self) -> None:
        if not self._has_pixmap:
            return
        self._place_brush_cursor(
            self._clamped_scene_point(self.viewport().rect().center())
        )

    def is_dodge_burn_mode(self) -> bool:
        return bool(getattr(self, "_dodge_burn_mode", False))

    def set_crop_mode(
        self,
        enabled: bool,
        *,
        insets: tuple[float, float, float, float] | None = None,
        aspect: float | None = None,
        refit: bool = True,
        interactive: bool = True,
    ) -> None:
        """Show/hide the crop overlay.

        ``interactive`` is True for explicit Crop mode (edges resize the crop)
        and False for geometry-overlay preview (draw the frame only). A
        non-interactive overlay still sitting on the photo boundary used to
        steal edge drags and look like the image itself was resizing.
        """
        enabled = bool(enabled) and self._has_pixmap
        was_on = bool(getattr(self, "_crop_mode", False))
        self._crop_mode = enabled
        if enabled:
            self.set_dodge_burn_mode(False)
            self._crop_item.set_image_size(self._img_w, self._img_h)
            if insets is not None:
                self._crop_item.set_insets(*insets)
            self._crop_item.set_aspect_ratio(aspect)
            self._crop_item.set_interactive(bool(interactive))
            self._crop_item.show()
            # Skip fit when already in crop mode — Transform-slider ticks
            # re-enter overlay often; refitting every time feels laggy.
            if refit and not was_on:
                self.fit_to_window()
        else:
            self._crop_dragging = False
            self._crop_item.set_interactive(False)
            self._crop_item.hide()
            self._crop_item._apply_hover_cursor("")
            self.viewport().unsetCursor()

    def is_crop_mode(self) -> bool:
        return bool(getattr(self, "_crop_mode", False))

    def set_crop_aspect_ratio(self, aspect: float | None) -> None:
        if getattr(self, "_crop_item", None) is not None:
            self._crop_item.set_aspect_ratio(aspect)

    def crop_aspect_ratio(self) -> float | None:
        item = getattr(self, "_crop_item", None)
        return None if item is None else item._aspect

    def set_crop_guide_line(self, line: float) -> None:
        if getattr(self, "_crop_item", None) is not None:
            self._crop_item.set_guide_line(line)

    def swap_crop_orientation(self) -> None:
        if getattr(self, "_crop_item", None) is not None:
            self._crop_item.swap_orientation()

    def crop_is_portrait(self) -> bool:
        item = getattr(self, "_crop_item", None)
        return bool(item is not None and item.is_portrait())

    # -- hold Space to pan while a tool owns the mouse --------------------
    def space_pans(self) -> bool:
        """Whether a drag means something else right now (crop, brush)."""
        return bool(self._has_pixmap) and (
            bool(getattr(self, "_dodge_burn_mode", False))
            or (self.is_crop_mode() and self._crop_item.is_interactive())
        )

    def begin_space_pan(self, *, used: bool = False) -> None:
        """``used``: the press already did something, so a tap is not a tap."""
        self._space_pan_held = True
        self._space_pan_used = bool(used)
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def end_space_pan(self) -> bool:
        """Stop panning. True when Space was only tapped (nothing dragged)."""
        if not getattr(self, "_space_pan_held", False):
            return False
        self._space_pan_held = False
        self._manual_pan_start = None
        self._crop_item._apply_hover_cursor("")
        self.viewport().unsetCursor()
        return not getattr(self, "_space_pan_used", False)

    def set_crop_insets(self, left: float, right: float, top: float, bottom: float) -> None:
        if getattr(self, "_crop_item", None) is not None:
            self._crop_item.set_insets(left, right, top, bottom)

    def crop_insets(self) -> tuple[float, float, float, float]:
        item = getattr(self, "_crop_item", None)
        if item is None:
            return (0.0, 0.0, 0.0, 0.0)
        return item.insets()

    def set_export_drag_enabled(self, enabled: bool) -> None:
        """Enable/disable fit-mode file drag-out (disabled while Adjust is open)."""
        self._export_drag_enabled = bool(enabled)
        if not self._export_drag_enabled:
            self._drag_start_pos = None
            self._drag_started = False

    def is_export_drag_enabled(self) -> bool:
        return bool(getattr(self, "_export_drag_enabled", True))

    def _export_drag_allowed(self) -> bool:
        """File drag-out is blocked in Adjust, crop, dodge/burn, and color-pick."""
        if not getattr(self, "_export_drag_enabled", True):
            return False
        if getattr(self, "_crop_mode", False):
            return False
        if getattr(self, "_dodge_burn_mode", False):
            return False
        if getattr(self, "_color_pick_mode", False):
            return False
        return True

    def _clamped_scene_point(self, view_pos) -> QPointF:
        scene_pt = self.mapToScene(view_pos)
        return QPointF(
            max(0.0, min(scene_pt.x(), max(0, self._img_w - 1))),
            max(0.0, min(scene_pt.y(), max(0, self._img_h - 1))),
        )

    def _view_pos_on_image(self, view_pos) -> bool:
        """True when ``view_pos`` maps onto the pixmap (not letterbox / off-view)."""
        if not getattr(self, "_has_pixmap", False):
            return False
        if self._img_w <= 0 or self._img_h <= 0:
            return False
        scene_pt = self.mapToScene(view_pos)
        return (
            0.0 <= scene_pt.x() < float(self._img_w)
            and 0.0 <= scene_pt.y() < float(self._img_h)
        )

    def _maybe_emit_brush_tool_left_image(self, view_pos=None) -> None:
        if not getattr(self, "_dodge_burn_mode", False):
            return
        if getattr(self, "_dodge_burn_painting", False):
            return
        if view_pos is not None and self._view_pos_on_image(view_pos):
            return
        if not getattr(self, "_dodge_burn_confirmed_on_image", False):
            # Never disarm before the pointer has landed on the image at
            # least once since arming -- see the flag's definition in
            # __init__ for why (avoids a spurious disarm on the very first
            # move/press after toggling the tool on).
            return
        self.brushToolLeftImage.emit()

    # --------------------------------------------------------- compare split
    def set_compare_original_pixmap(self, pixmap: QPixmap | None) -> None:
        """Provide the unedited render to show on the left of the divider."""
        self._compare_original_pixmap = pixmap if pixmap is not None else QPixmap()
        if self._compare_active:
            self._update_compare_overlay()

    def set_compare_mode(self, enabled: bool) -> None:
        """Show/hide the before/after split view over the current edited pixmap."""
        enabled = bool(enabled) and self._has_pixmap and not self._compare_original_pixmap.isNull()
        self._compare_active = enabled
        if not enabled:
            self._compare_dragging_divider = False
            self._compare_overlay_item.hide()
            self._compare_divider_line.hide()
            self._compare_divider_handle.hide()
            self.viewport().unsetCursor()
            return
        self._update_compare_overlay()

    def is_compare_mode(self) -> bool:
        return bool(getattr(self, "_compare_active", False))

    def _compare_divider_scene_x(self) -> float:
        return max(0.0, min(1.0, self._compare_split_frac)) * self._img_w

    def _update_compare_overlay(self) -> None:
        if not self._compare_active or self._img_w <= 0 or self._img_h <= 0:
            return
        src = self._compare_original_pixmap
        if src.isNull():
            return
        if src.width() != self._img_w or src.height() != self._img_h:
            # Prefer letterboxed KeepAspectRatio over IgnoreAspectRatio so a
            # full-frame original is not stretched into a cropped edited frame.
            src = src.scaled(
                self._img_w,
                self._img_h,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            if src.width() != self._img_w or src.height() != self._img_h:
                x0 = max(0, (src.width() - self._img_w) // 2)
                y0 = max(0, (src.height() - self._img_h) // 2)
                src = src.copy(x0, y0, self._img_w, self._img_h)
        split_x = int(round(self._compare_divider_scene_x()))
        split_x = max(0, min(self._img_w, split_x))
        if split_x <= 0:
            self._compare_overlay_item.hide()
        else:
            crop_w = min(split_x, src.width())
            crop_h = min(self._img_h, src.height())
            cropped = src.copy(0, 0, crop_w, crop_h)
            self._compare_overlay_item.setPixmap(cropped)
            self._compare_overlay_item.setOffset(0, 0)
            self._compare_overlay_item.show()
        self._compare_divider_line.setLine(split_x, 0, split_x, self._img_h)
        self._compare_divider_line.show()
        handle_r = 12.0
        self._compare_divider_handle.setRect(
            split_x - handle_r, self._img_h / 2.0 - handle_r, handle_r * 2, handle_r * 2
        )
        self._compare_divider_handle.show()

    def _compare_divider_hit(self, view_pos: QPoint) -> bool:
        """Hit-test the divider with a generous on-screen tolerance (cosmetic pen width)."""
        if not self._compare_active:
            return False
        away = self.mapToScene(view_pos).x() - self._compare_divider_scene_x()
        return abs(away) * self.current_scale() <= 16

    def _set_compare_split_from_view_pos(self, view_pos: QPoint) -> None:
        scene_pt = self.mapToScene(view_pos)
        frac = 0.0 if self._img_w <= 0 else scene_pt.x() / self._img_w
        self._compare_split_frac = max(0.0, min(1.0, frac))
        self._update_compare_overlay()

    # ------------------------------------------------------------------ events
    def mousePressEvent(self, event) -> None:
        # Space+drag temporary pan while zoomed in, even when a mask/brush tool is armed.
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self._fit_mode
            and getattr(self, "_space_pan_held", False)
        ):
            self._space_pan_used = True
            self._manual_pan_start = event.position().toPoint()
            self._manual_pan_scroll_h = self.horizontalScrollBar().value()
            self._manual_pan_scroll_v = self.verticalScrollBar().value()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self.is_guide_tool() and event.button() in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        ):
            self._guide_press(event)
            event.accept()
            return
        # A placed gradient's handle: only while no tool is armed, and only
        # when the press lands on a handle -- anywhere else keeps its usual
        # meaning (pan, compare divider, drag-out).
        if event.button() == Qt.MouseButton.LeftButton and self._gh_active():
            view_pos = event.position().toPoint()
            part = self._gh_part_at(view_pos)
            if part is not None:
                q = self.mapToScene(view_pos)
                self._gh_drag = {
                    "part": part,
                    "q0": (q.x(), q.y()),
                    "start": dict(self._gh_params),
                    "moved": False,
                }
                event.accept()
                return
        # Gradient drag is checked first: it owns the whole press-drag-release
        # while armed, and must not also be interpreted as a brush stamp or a
        # pan.
        gmode = getattr(self, "_gradient_tool_mode", None)
        if gmode in ("linear", "radial") and event.button() == Qt.MouseButton.LeftButton:
            if self._has_pixmap:
                view_pos = event.position().toPoint()
                pt = self._clamped_scene_point(view_pos)
                self._gradient_drag_start = pt
                self._draw_gradient_guide(gmode, pt, pt)
            event.accept()
            return
        if getattr(self, "_click_tool_mode", False) and self._dodge_burn_mode:
            is_right = event.button() == Qt.MouseButton.RightButton
            is_alt_left = (
                event.button() == Qt.MouseButton.LeftButton
                and bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            )
            if is_right or is_alt_left:
                if self._has_pixmap:
                    view_pos = event.position().toPoint()
                    if self._view_pos_on_image(view_pos):
                        self._ai_neg_click_armed = True
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._dodge_burn_mode:
            if self._has_pixmap:
                view_pos = event.position().toPoint()
                if not self._view_pos_on_image(view_pos):
                    self._maybe_emit_brush_tool_left_image(view_pos)
                    event.accept()
                    return
                self._dodge_burn_confirmed_on_image = True
                self._dodge_burn_painting = True
                pt = self._clamped_scene_point(view_pos)
                self._place_brush_cursor(pt)
                self.dodgeBurnStroke.emit(pt, self._mouse_stroke_pressure(event), False)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._color_pick_mode:
            if self._has_pixmap:
                scene_pt = self.mapToScene(event.position().toPoint())
                pt = QPointF(
                    max(0.0, min(scene_pt.x(), max(0, self._img_w - 1))),
                    max(0.0, min(scene_pt.y(), max(0, self._img_h - 1))),
                )
                self.set_color_pick_mode(False)
                self.colorPickRequested.emit(pt)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._compare_active:
            pos = event.position().toPoint()
            if self._compare_divider_hit(pos):
                self._compare_dragging_divider = True
                self._set_compare_split_from_view_pos(pos)
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._fit_mode and self.file_path:
            if self._export_drag_allowed():
                self._drag_start_pos = event.position().toPoint()
                self._drag_started = False
            else:
                self._drag_start_pos = None
                self._drag_started = False
        elif (
            event.button() == Qt.MouseButton.LeftButton
            and self.is_crop_mode()
            and self._crop_item.is_interactive()
            and self._crop_item._hit_test(self.mapToScene(event.position().toPoint()))
        ):
            # Zoomed in, on the crop frame: the frame moves. Outside it, or
            # with Space held, the drag pans.
            self._crop_dragging = True
        elif event.button() == Qt.MouseButton.LeftButton and not self._fit_mode:
            self._manual_pan_start = event.position().toPoint()
            self._manual_pan_scroll_h = self.horizontalScrollBar().value()
            self._manual_pan_scroll_v = self.verticalScrollBar().value()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if getattr(self, "_crop_dragging", False):
            super().mouseMoveEvent(event)
            return
        if getattr(self, "_guide_drag", None) is not None:
            self._guide_drag = (
                *self._guide_drag[:2], *self._guide_share(event.position().toPoint())
            )
            self._redraw_guides()
            event.accept()
            return
        drag = getattr(self, "_gh_drag", None)
        if drag is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            from rawviewer_ui import gradient_handles as gh

            q = self.mapToScene(event.position().toPoint())
            self._gh_params = gh.drag(
                self._gh_kind,
                drag["part"],
                drag["start"],
                float(self._img_w),
                float(self._img_h),
                drag["q0"],
                (q.x(), q.y()),
                shift=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
            )
            drag["moved"] = True
            self._gh_redraw()
            self.gradientHandleDragged.emit(self._gh_kind, dict(self._gh_params), False)
            event.accept()
            return
        if (
            self._gh_kind is not None
            and not (event.buttons() & Qt.MouseButton.LeftButton)
            and self._gh_active()
        ):
            pos = event.position().toPoint()
            self._gh_set_cursor(self._gh_cursor_for(self._gh_part_at(pos), pos))
        gmode = getattr(self, "_gradient_tool_mode", None)
        if (
            gmode in ("linear", "radial")
            and getattr(self, "_gradient_drag_start", None) is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
            and self._has_pixmap
        ):
            p0 = self._gradient_drag_start
            p1 = self._gradient_creation_end(
                gmode, p0, event.position().toPoint(), event.modifiers()
            )
            self._draw_gradient_guide(gmode, p0, p1)
            self._emit_gradient_drag(gmode, p0, p1, is_end=False)
            event.accept()
            return
        if (
            (event.buttons() & Qt.MouseButton.LeftButton)
            and not self._fit_mode
            and getattr(self, "_manual_pan_start", None) is not None
            and getattr(self, "_space_pan_held", False)
        ):
            delta = event.position().toPoint() - self._manual_pan_start
            self.horizontalScrollBar().setValue(self._manual_pan_scroll_h - delta.x())
            self.verticalScrollBar().setValue(self._manual_pan_scroll_v - delta.y())
            event.accept()
            return
        if self._dodge_burn_mode and self._has_pixmap and not getattr(self, "_space_pan_held", False):
            view_pos = event.position().toPoint()
            button_painting = (event.buttons() & Qt.MouseButton.LeftButton) and getattr(
                self, "_dodge_burn_painting", False
            )
            key_held = bool(
                getattr(self, "_db_key_held", False)
                or getattr(self, "_db_paint_latched", False)
            )
            on_image = self._view_pos_on_image(view_pos)
            if on_image:
                self._dodge_burn_confirmed_on_image = True
            if not getattr(self, "_click_tool_mode", False):
                # Mid-stroke the ring follows along the edge; otherwise it is
                # only drawn over the photo.
                want_ring = bool(on_image or button_painting)
                if want_ring != self._brush_cursor_item.isVisible():
                    self._set_brush_ring_on_image(want_ring)
            # A held brush key keeps the tool live even off-image (the stroke
            # just doesn't stamp until the pointer is back over the photo), so
            # a mid-hold excursion must not trip the leave-image auto-disarm.
            if not button_painting and not key_held and not on_image:
                self._maybe_emit_brush_tool_left_image(view_pos)
                event.accept()
                return
            pt = self._clamped_scene_point(view_pos)
            self._place_brush_cursor(pt)
            # Mid-stroke resize gesture in progress: keep the cursor tracking but
            # stamp nothing, and leave the stroke open (no is_stroke_end) so the
            # whole paint+resize+paint sequence remains a single undo unit.
            if getattr(self, "_brush_resizing", False):
                event.accept()
                return
            if button_painting:
                self.dodgeBurnStroke.emit(pt, self._mouse_stroke_pressure(event), False)
                event.accept()
                return
            if key_held and on_image:
                # Starts the stroke on first on-image move when the key went
                # down off-image; the host captures the undo baseline on the
                # first non-end stamp, so this stays one undo unit per hold.
                self._dodge_burn_painting = True
                self.dodgeBurnStroke.emit(pt, 1.0, False)
                event.accept()
                return
            if key_held:
                # Held but off-image: keep the tool live, stamp nothing.
                event.accept()
                return
        host = self.parentWidget()
        if host is not None:
            if hasattr(host, "_ensure_filmstrip_enabled"):
                host._ensure_filmstrip_enabled()
            if hasattr(host, "handle_pointer_for_filmstrip"):
                host.handle_pointer_for_filmstrip(event.globalPosition())

        if self._compare_active and not self._color_pick_mode:
            pos = event.position().toPoint()
            if self._compare_dragging_divider:
                if event.buttons() & Qt.MouseButton.LeftButton:
                    self._set_compare_split_from_view_pos(pos)
                    event.accept()
                    return
                self._compare_dragging_divider = False
            if self._compare_divider_hit(pos):
                self.viewport().setCursor(
                    Qt.CursorShape.SplitVCursor
                    if self._view_rotation in (90, 270)
                    else Qt.CursorShape.SplitHCursor
                )
            elif not (event.buttons() & Qt.MouseButton.LeftButton):
                self.viewport().unsetCursor()

        if (
            (event.buttons() & Qt.MouseButton.LeftButton)
            and self._fit_mode
            and self.file_path
            and getattr(self, "_drag_start_pos", None) is not None
            and self._export_drag_allowed()
        ):
            if not self._drag_started:
                dist = (event.position().toPoint() - self._drag_start_pos).manhattanLength()
                if dist >= QApplication.startDragDistance():
                    self._drag_started = True
                    self._start_drag()
            event.accept()
            return
            
        if (event.buttons() & Qt.MouseButton.LeftButton) and not self._fit_mode and getattr(self, "_manual_pan_start", None) is not None:
            delta = event.position().toPoint() - self._manual_pan_start
            self.horizontalScrollBar().setValue(self._manual_pan_scroll_h - delta.x())
            self.verticalScrollBar().setValue(self._manual_pan_scroll_v - delta.y())
            event.accept()
            return

        super().mouseMoveEvent(event)

    def _emit_gradient_drag(self, kind: str, p0: QPointF, p1: QPointF, *, is_end: bool) -> None:
        w = max(1.0, float(self._img_w))
        h = max(1.0, float(self._img_h))
        if kind == "linear":
            params = {
                "x0": float(p0.x()) / w,
                "y0": float(p0.y()) / h,
                "x1": float(p1.x()) / w,
                "y1": float(p1.y()) / h,
            }
        else:
            params = {
                "cx": float(p0.x()) / w,
                "cy": float(p0.y()) / h,
                "rx": max(0.01, abs(float(p1.x() - p0.x())) / w),
                "ry": max(0.01, abs(float(p1.y() - p0.y())) / h),
                "feather": float(getattr(self, "_dodge_burn_brush_feather", 0.5)),
            }
        self.gradientMaskDragged.emit(kind, params, bool(is_end))

    def mouseReleaseEvent(self, event) -> None:
        if getattr(self, "_crop_dragging", False) and event.button() == Qt.MouseButton.LeftButton:
            self._crop_dragging = False
            super().mouseReleaseEvent(event)
            return
        if self.is_guide_tool() and not getattr(self, "_space_pan_held", False):
            if (
                event.button() == Qt.MouseButton.LeftButton
                and getattr(self, "_guide_drag", None) is not None
            ):
                self._guide_release()
            event.accept()
            return
        drag = getattr(self, "_gh_drag", None)
        if drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._gh_drag = None
            if drag.get("moved") and self._gh_kind:
                self.gradientHandleDragged.emit(self._gh_kind, dict(self._gh_params), True)
            event.accept()
            return
        gmode = getattr(self, "_gradient_tool_mode", None)
        if (
            gmode in ("linear", "radial")
            and getattr(self, "_gradient_drag_start", None) is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            p0 = self._gradient_drag_start
            p1 = self._gradient_creation_end(
                gmode, p0, event.position().toPoint(), event.modifiers()
            )
            self._gradient_drag_start = None
            self._clear_gradient_guide()
            self._emit_gradient_drag(gmode, p0, p1, is_end=True)
            event.accept()
            return
        if getattr(self, "_ai_neg_click_armed", False) and event.button() in (
            Qt.MouseButton.RightButton,
            Qt.MouseButton.LeftButton,
        ):
            self._ai_neg_click_armed = False
            if self._has_pixmap:
                view_pos = event.position().toPoint()
                if self._view_pos_on_image(view_pos):
                    pt = self._clamped_scene_point(view_pos)
                    self.aiNegativeClick.emit(pt)
            event.accept()
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and getattr(self, "_manual_pan_start", None) is not None
            and getattr(self, "_space_pan_held", False)
        ):
            self._manual_pan_start = None
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and getattr(
            self, "_dodge_burn_painting", False
        ):
            self._dodge_burn_painting = False
            view_pos = event.position().toPoint()
            pt = self._clamped_scene_point(view_pos)
            self.dodgeBurnStroke.emit(pt, self._mouse_stroke_pressure(event), True)
            if not self._view_pos_on_image(view_pos):
                self._maybe_emit_brush_tool_left_image(view_pos)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._compare_dragging_divider:
            self._compare_dragging_divider = False
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._fit_mode:
            self._drag_start_pos = None
            self._drag_started = False
        elif event.button() == Qt.MouseButton.LeftButton and not self._fit_mode:
            self._manual_pan_start = None
            self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        # Leaving the view (e.g. into the Adjust panel) disarms brush tools.
        self._maybe_emit_brush_tool_left_image(None)
        if (
            getattr(self, "_dodge_burn_mode", False)
            and not getattr(self, "_dodge_burn_painting", False)
        ):
            self._brush_cursor_item.hide()
        super().leaveEvent(event)

    def _start_drag(self) -> None:
        if not self._export_drag_allowed():
            return
        if not self.file_path or not os.path.exists(self.file_path):
            return
        drag = QDrag(self)
        mime_data = QMimeData()
        mime_data.setUrls([QUrl.fromLocalFile(self.file_path)])
        stamp_rawviewer_export_drag(mime_data)
        drag.setMimeData(mime_data)

        # Try to capture the current viewport pixmap to use as the drag thumbnail
        try:
            drag_px = self.capture_viewport_pixmap()
            if drag_px and not drag_px.isNull():
                drag_px = drag_px.scaled(140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                drag.setPixmap(drag_px)
                drag.setHotSpot(QPoint(drag_px.width() // 2, drag_px.height() // 2))
        except Exception:
            pass

        drag.exec(Qt.DropAction.CopyAction)

    def _handle_native_gesture(self, event) -> bool:
        """Trackpad pinch (macOS) and smart-zoom gestures."""
        if not self._has_pixmap or event.type() != QEvent.Type.NativeGesture:
            return False
        gtype = event.gestureType()
        if gtype == Qt.NativeGestureType.ZoomNativeGesture:
            if self._zoom_in_blocked():
                event.accept()
                return True
            anchor = None
            try:
                anchor = self.viewport_pos_for_global(event.globalPosition())
            except Exception:
                anchor = None
            self.zoom_by(pinch_zoom_factor(event.value()), anchor)
            event.accept()
            return True
        if gtype == Qt.NativeGestureType.SmartZoomNativeGesture:
            self.toggle_fit()
            event.accept()
            return True
        return False

    def viewportEvent(self, event) -> bool:
        # macOS delivers pinch/double-click to the OpenGL viewport, not the view's event().
        if self._handle_native_gesture(event):
            return True
        if event.type() == QEvent.Type.MouseButtonDblClick:
            self.mouseDoubleClickEvent(event)
            return True
        return super().viewportEvent(event)

    def event(self, event) -> bool:
        if self._handle_native_gesture(event):
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and self.space_pans()
            and not self._fit_mode
        ):
            self.begin_space_pan()
            event.accept()
            return
        handler = getattr(self, "_shortcut_handler", None)
        if callable(handler) and handler(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and getattr(
            self, "_space_pan_held", False
        ):
            self.end_space_pan()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def tabletEvent(self, event) -> None:
        """Real pressure from a graphics tablet/stylus (Wacom, iPad+Sidecar, ...).

        Trackpads do not deliver ``QTabletEvent`` (stylus-only). Mouse /
        trackpad strokes use ``mousePressEvent`` / ``mouseMoveEvent`` and
        ``_mouse_stroke_pressure`` (Qt pressure when available, else macOS
        Force Touch via ``NSEvent.pressure``, else full strength).
        """
        if not self._dodge_burn_mode or not self._has_pixmap:
            event.ignore()
            return
        from PyQt6.QtCore import QEvent as _QEvent

        pressure = max(0.0, min(1.0, float(event.pressure())))
        view_pos = event.position().toPoint()
        etype = event.type()
        if getattr(self, "_click_tool_mode", False):
            # AI Selection takes a single point on release (Alt+tap excludes).
            if etype == _QEvent.Type.TabletRelease and self._view_pos_on_image(view_pos):
                pt = self._clamped_scene_point(view_pos)
                if bool(event.modifiers() & Qt.KeyboardModifier.AltModifier):
                    self.aiNegativeClick.emit(pt)
                else:
                    self.dodgeBurnStroke.emit(pt, 1.0, True)
            event.accept()
            return
        painting = getattr(self, "_dodge_burn_painting", False)
        if self._view_pos_on_image(view_pos):
            self._dodge_burn_confirmed_on_image = True
            if not self._brush_cursor_item.isVisible():
                self._set_brush_ring_on_image(True)
        elif (
            etype == _QEvent.Type.TabletMove
            and not painting
        ):
            if self._brush_cursor_item.isVisible():
                self._set_brush_ring_on_image(False)
            self._maybe_emit_brush_tool_left_image(view_pos)
            event.accept()
            return
        pt = self._clamped_scene_point(view_pos)
        self._place_brush_cursor(pt)
        if etype == _QEvent.Type.TabletPress:
            if not self._view_pos_on_image(view_pos):
                event.accept()
                return
            self._dodge_burn_painting = True
            self.dodgeBurnStroke.emit(pt, pressure, False)
        elif etype == _QEvent.Type.TabletMove and painting:
            self.dodgeBurnStroke.emit(pt, pressure, False)
        elif etype == _QEvent.Type.TabletRelease:
            self._dodge_burn_painting = False
            self.dodgeBurnStroke.emit(pt, pressure, True)
            if not self._view_pos_on_image(view_pos):
                self._maybe_emit_brush_tool_left_image(view_pos)
        event.accept()

    def wheelEvent(self, event) -> None:
        # Mid-stroke resize gesture (hold-to-paint only): a macOS trackpad
        # brackets a two-finger scroll with ScrollBegin/ScrollEnd, so we can
        # suspend stamping for the duration, resize on the updates, and resume
        # the same stroke when the fingers lift. This is handled BEFORE the
        # delta==0 guard below because ScrollEnd on macOS carries zero delta --
        # dropping it there would strand the brush in resize-suspend forever
        # (fingers lifted but painting never resumes). Platforms/devices without
        # phase report NoScrollPhase and fall through to plain per-tick resize.
        if (
            getattr(self, "_dodge_burn_mode", False)
            and getattr(self, "_db_key_held", False)
            and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            phase = event.phase()
            if phase == Qt.ScrollPhase.ScrollBegin:
                self._brush_resizing = True
                self._resize_axis = None
            elif phase == Qt.ScrollPhase.ScrollEnd:
                # Fingers lifted -- resume painting and reset the stamp anchor.
                self._brush_resizing = False
                self._resize_axis = None
                self._hide_brush_hud()
                self.dodgeBurnResumeAfterResize.emit()
                event.accept()
                return
            elif phase == Qt.ScrollPhase.ScrollMomentum:
                # Inertia after the fingers lifted: ignore so the brush does not
                # keep growing once the gesture is physically over.
                event.accept()
                return

            if phase in (Qt.ScrollPhase.ScrollBegin, Qt.ScrollPhase.ScrollUpdate):
                dx = event.angleDelta().x() or event.pixelDelta().x()
                dy = event.angleDelta().y() or event.pixelDelta().y()
                # Lock the dominant axis on the first significant delta so a
                # slightly diagonal scroll can't nudge both size and flow.
                if self._resize_axis is None and max(abs(dx), abs(dy)) >= 2:
                    self._resize_axis = "flow" if abs(dx) > abs(dy) else "size"
                if self._resize_axis == "flow" and dx:
                    self.dodgeBurnBrushStrengthWheel.emit(int(dx))
                    self._show_brush_hud(
                        f"Flow  {int(round(self._dodge_burn_brush_flow * 100))}%"
                    )
                elif self._resize_axis == "size" and dy:
                    self.dodgeBurnBrushSizeWheel.emit(int(dy))
                    self._show_brush_hud(f"Size  {int(round(self._dodge_burn_brush_radius))} px")
                event.accept()
                return

        # Brush armed (D&B or mask Paint/Erase via set_dodge_burn_mode):
        # vertical scroll → Size, horizontal → Flow. Ctrl+scroll still zooms.
        # Checked before the delta==0 bail-out so a pure horizontal gesture
        # is not dropped on platforms that report dy=0 for that axis.
        if getattr(self, "_dodge_burn_mode", False) and not (
            event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            dx = event.angleDelta().x() or event.pixelDelta().x()
            dy = event.angleDelta().y() or event.pixelDelta().y()
            if abs(dx) > abs(dy) and dx:
                self.dodgeBurnBrushStrengthWheel.emit(int(dx))
                event.accept()
                return
            if dy:
                self.dodgeBurnBrushSizeWheel.emit(int(dy))
                event.accept()
                return

        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if ctrl:
            if self._zoom_in_blocked():
                event.accept()
                return
            # Control + Scroll: zoom in proportion to the delta, so one
            # mouse notch (120) is still 1.25x but a trackpad / hi-res wheel
            # sending many small deltas zooms smoothly instead of 25% a tick.
            anchor = None
            try:
                anchor = self.viewport_pos_for_global(event.globalPosition())
            except Exception:
                anchor = None
            self.zoom_by(
                wheel_zoom_factor(event.angleDelta().y(), event.pixelDelta().y()),
                anchor,
            )
            event.accept()
            return

        # Plain wheel (no Control Modifier)
        if not getattr(self, "_wheel_navigate_in_fit", True):
            # Editor / Adjust panel mode: disable plain wheel scrolling over image entirely
            event.accept()
            return

        if self._fit_mode:
            # Fit-to-window: navigate images (Qt: delta > 0 = up, delta < 0 = down)
            direction = self._wheel_nav_gate.feed(event.phase(), delta)
            if direction:
                self.wheelNavigate.emit(direction)
            event.accept()
            return

        # Zoomed in: pan vertically by delegating to QGraphicsView scroll behavior
        super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.is_guide_tool():
            self.mousePressEvent(event)  # a quick second line, not a zoom
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._has_pixmap:
                scene_pt = self.mapToScene(event.position().toPoint())
                pt = QPointF(
                    max(0.0, min(scene_pt.x(), max(0, self._img_w - 1))),
                    max(0.0, min(scene_pt.y(), max(0, self._img_h - 1))),
                )
            else:
                pt = QPointF(0.0, 0.0)
            self.doubleClickedAt.emit(pt)
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_mode and self._has_pixmap:
            self.fit_to_window()
        self._update_placeholder()

    def viewport_scroll_state(self) -> tuple[float, int, int]:
        return (
            self.current_scale(),
            self.horizontalScrollBar().value(),
            self.verticalScrollBar().value(),
        )

    def apply_viewport_scroll_state(
        self, scale: float, h_scroll: int, v_scroll: int
    ) -> None:
        if not self._has_pixmap:
            return
        fit = self.fit_scale()
        if scale > fit * self._FIT_SCALE_EPS:
            self._fit_mode = False
            self._zoom_intent_100 = scale >= 1.0 - 1e-4
            self._set_zoom(scale)
            self.horizontalScrollBar().setValue(int(h_scroll))
            self.verticalScrollBar().setValue(int(v_scroll))
            self.fitModeChanged.emit(False)
        else:
            self.fit_to_window()
