import os
from PyQt6.QtWidgets import QLabel, QApplication, QSlider, QStatusBar
from PyQt6.QtCore import pyqtSignal, Qt, QObject, QPoint, QUrl, QMimeData, QPointF, QRect, QRectF
from PyQt6.QtGui import QPixmap, QDrag, QPainter, QColor, QPolygonF, QPen

import theme
from i18n import translate_message
from rawviewer_ui.gallery_zoom import SLIDER_STEP as GALLERY_ZOOM_STEP

RAWVIEWER_INTERNAL_FILE_DRAG_MIME = "application/x-rawviewer-internal-file-drag"


def stamp_rawviewer_export_drag(mime_data: QMimeData) -> None:
    """Mark drags started inside RAWviewer so drops on the app do not reopen files."""
    mime_data.setData(RAWVIEWER_INTERNAL_FILE_DRAG_MIME, b"1")


def is_rawviewer_export_drag(mime_data) -> bool:
    try:
        return mime_data is not None and mime_data.hasFormat(
            RAWVIEWER_INTERNAL_FILE_DRAG_MIME
        )
    except Exception:
        return False


class ThumbnailLabel(QLabel):
    """
    Thumbnail widget - keeps original pixmap and rescales cleanly.
    Based on reference implementation: simple and reliable.
    """
    clicked = pyqtSignal(str, object)  # file_path, QMouseEvent

    _STYLE_DEFAULT = "ThumbnailLabel { background: transparent; }"
    _COPY_MARGIN = 6
    _COPY_SIZE = 20

    def __init__(self, parent=None, pixmap=None):
        super().__init__(parent)
        self.original_pixmap = None
        self._gallery_selected = False
        self._gallery_edited = False
        self._gallery_rating = 0
        self._gallery_color_label = ""
        self._burst_stack_count = 0
        self._raw_jpeg_paired = False
        self._tile_hovered = False
        self._copy_hover = False
        self._press_on_copy_path = False
        self._copy_icon_pixmap = None
        self._copy_icon_size = 0
        self.file_path = None
        self._drag_start_pos = None
        self._drag_started = False

        # Optimize property settings for performance
        self.setScaledContents(True)   # Enable scaling for smooth thumbnail transitions during zoom
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(self._STYLE_DEFAULT)
        self.setMouseTracking(True)

        if pixmap:
            self.set_original_pixmap(pixmap)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.file_path:
            self._drag_start_pos = event.position().toPoint()
            self._drag_started = False
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        try:
            pos = event.position().toPoint()
            self._set_copy_hover(self.hits_copy_path_button(pos) and self._tile_hovered)
        except Exception:
            pass
        if not (event.buttons() & Qt.MouseButton.LeftButton) or not self.file_path:
            super().mouseMoveEvent(event)
            return

        if self._drag_start_pos is not None and not self._drag_started:
            dist = (event.position().toPoint() - self._drag_start_pos).manhattanLength()
            if dist >= QApplication.startDragDistance():
                self._drag_started = True
                self._start_drag()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            drag_started = self._drag_started
            self._drag_start_pos = None
            self._drag_started = False
            if not drag_started and self.file_path:
                self.clicked.emit(self.file_path, event)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _start_drag(self):
        if not self.file_path or not os.path.exists(self.file_path):
            return
        
        # Check if the parent/viewer has a selection and if this thumbnail is part of it
        drag_paths = [self.file_path]
        try:
            # ThumbnailLabel -> JustifiedGallery -> RAWImageViewer
            pv = None
            p = self.parent()
            while p is not None:
                if p.__class__.__name__ == "RAWImageViewer":
                    pv = p
                    break
                p = p.parent()
            
            if pv is not None and hasattr(pv, "_is_gallery_path_selected") and hasattr(pv, "_gallery_selected_canonical_paths"):
                if pv._is_gallery_path_selected(self.file_path):
                    selected = pv._gallery_selected_canonical_paths()
                    if selected:
                        drag_paths = selected
        except Exception:
            pass

        drag = QDrag(self)
        mime_data = QMimeData()
        mime_data.setUrls([QUrl.fromLocalFile(p) for p in drag_paths])
        stamp_rawviewer_export_drag(mime_data)
        drag.setMimeData(mime_data)
        
        px = self.pixmap()
        if px and not px.isNull():
            drag_px = px.scaled(120, 120, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            drag.setPixmap(drag_px)
            drag.setHotSpot(QPoint(drag_px.width() // 2, drag_px.height() // 2))
            
        drag.exec(Qt.DropAction.CopyAction)

    def set_original_pixmap(self, pixmap):
        """Store the original pixmap for rescaling"""
        self.original_pixmap = pixmap
        if pixmap:
            self.setPixmap(pixmap)

    def get_original_pixmap(self):
        """Get the original pixmap"""
        return self.original_pixmap

    def set_gallery_selected(self, selected: bool) -> None:
        selected = bool(selected)
        # Painted overlay instead of setStyleSheet: a style re-polish per tile
        # was one of the most expensive calls on the selection path.
        if selected == self._gallery_selected:
            return
        self._gallery_selected = selected
        self.update()

    def copy_path_rect(self) -> QRect:
        """Bottom-right circle where the copy-path button is drawn / clicked."""
        s = self._COPY_SIZE
        return QRect(
            self.width() - s - self._COPY_MARGIN,
            self.height() - s - self._COPY_MARGIN,
            s,
            s,
        )

    def hits_copy_path_button(self, pos) -> bool:
        """True when *pos* (local QPoint) is over the copy-path button."""
        if not (self.file_path and self._thumb_pixels_ready() and self._tile_hovered):
            return False
        rect = self.copy_path_rect()
        cx = rect.center()
        dx = pos.x() - cx.x()
        dy = pos.y() - cx.y()
        radius = rect.width() / 2 + 4
        return dx * dx + dy * dy <= radius * radius

    def _set_tile_hovered(self, hovered: bool) -> None:
        hovered = bool(hovered)
        if hovered != self._tile_hovered:
            self._tile_hovered = hovered
            self.update()
            self._position_blink_badge()

    def _set_copy_hover(self, hovered: bool) -> None:
        hovered = bool(hovered)
        if hovered != self._copy_hover:
            self._copy_hover = hovered
            self.update()

    def _copy_icon(self, size: int) -> QPixmap:
        """Cached copy glyph drawn as two rounded rectangles."""
        size = max(1, int(size))
        if self._copy_icon_pixmap is not None and self._copy_icon_size == size:
            return self._copy_icon_pixmap
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(theme.INK), max(1.2, size * 0.09)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = size * 0.18
        radius = size * 0.14
        side = size - 2 * inset - size * 0.16
        painter.drawRoundedRect(QRectF(inset, inset, side, side), radius, radius)
        painter.drawRoundedRect(
            QRectF(inset + size * 0.16, inset + size * 0.16, side, side),
            radius,
            radius,
        )
        painter.end()
        self._copy_icon_pixmap = pm
        self._copy_icon_size = size
        return pm

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._gallery_selected:
            painter.setPen(QPen(QColor(theme.EMBER), 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        if self.file_path and self._thumb_pixels_ready() and self._tile_hovered:
            copy_rect = self.copy_path_rect()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 150 if self._copy_hover else 110))
            painter.drawEllipse(copy_rect)
            icon_size = max(10, int(self._COPY_SIZE * 0.62))
            painter.drawPixmap(
                copy_rect.center().x() - icon_size // 2,
                copy_rect.center().y() - icon_size // 2,
                icon_size,
                icon_size,
                self._copy_icon(icon_size),
            )

    def enterEvent(self, event):
        try:
            pos = event.position().toPoint()
            self._set_tile_hovered(True)
            self._set_copy_hover(self.hits_copy_path_button(pos))
        except Exception:
            self._set_tile_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._set_copy_hover(False)
        self._set_tile_hovered(False)
        super().leaveEvent(event)

    def set_gallery_edited(self, edited: bool) -> None:
        val = bool(edited)
        if getattr(self, "_gallery_edited", None) is val:
            return
        self._gallery_edited = val
        self._update_edited_badge()

    def _thumb_pixels_ready(self) -> bool:
        """Badges float on empty tiles otherwise: layout aspect comes from the
        EXIF cache, so tiles exist (and get metadata) before pixels arrive."""
        pm = self.pixmap()
        return pm is not None and not pm.isNull()

    def setPixmap(self, pixmap) -> None:
        # The gallery's load pass hands every visible tile its pixmap again;
        # taking the same one would repaint the tile and redo its badges.
        if not pixmap.isNull() and pixmap.cacheKey() == self.pixmap().cacheKey():
            return
        super().setPixmap(pixmap)
        self._update_rating_badge()
        self._update_color_label_badge()
        self._update_burst_stack_badge()
        self._update_raw_jpeg_badge()
        self._update_edited_badge()
        self._update_blink_badge()

    def set_gallery_rating(self, rating: int) -> None:
        val = max(0, min(5, int(rating or 0)))
        if getattr(self, "_gallery_rating", None) == val:
            return
        self._gallery_rating = val
        self._update_rating_badge()
        self._position_color_label_badge()  # it sits beside the stars

    def set_gallery_color_label(self, label: str) -> None:
        val = str(label or "")
        if getattr(self, "_gallery_color_label", None) == val:
            return
        self._gallery_color_label = val
        self._update_color_label_badge()

    def _update_color_label_badge(self) -> None:
        badge = getattr(self, "_color_label_badge", None)
        label = str(getattr(self, "_gallery_color_label", "") or "")
        from xmp_catalog import COLOR_LABEL_RGB

        rgb = COLOR_LABEL_RGB.get(label)
        if rgb and self._thumb_pixels_ready():
            if badge is None:
                badge = QLabel(self)
                badge.setFixedSize(10, 10)
                self._color_label_badge = badge
            if getattr(badge, "_applied_color_label", None) != label:
                r, g, b = rgb
                badge.setStyleSheet(
                    f"background: rgb({r},{g},{b});"
                    f" border: 1px solid {theme.rgba(theme.VOID_RGB, 180)};"
                    " border-radius: 5px;"
                )
                try:
                    from i18n import set_translated_tooltip

                    set_translated_tooltip(badge, label)
                except Exception:
                    badge.setToolTip(label)
                badge._applied_color_label = label
            if not badge.isVisible():
                badge.show()
            self._position_color_label_badge()
        elif badge is not None and badge.isVisible():
            badge.hide()
        self._position_blink_badge()

    def _position_color_label_badge(self) -> None:
        badge = getattr(self, "_color_label_badge", None)
        if badge is None or not badge.isVisible():
            return
        rating = getattr(self, "_rating_badge", None)
        margin = 4
        x = margin
        if rating is not None and rating.isVisible():
            x = rating.x() + rating.width() + 4
        badge.move(max(0, x), max(0, self.height() - badge.height() - margin))
        badge.raise_()

    def _update_rating_badge(self) -> None:
        badge = getattr(self, "_rating_badge", None)
        rating = int(getattr(self, "_gallery_rating", 0) or 0)
        if rating >= 1 and self._thumb_pixels_ready():
            if badge is None:
                badge = QLabel(self)
                # Rating is a mark already decided about a photo -- dodge,
                # same family as the edited badge (rule 4).
                badge.setStyleSheet(
                    f"color: {theme.DODGE}; font-size: 10px; font-weight: 700;"
                    f" background: rgba({theme.VOID_RGB[0]}, {theme.VOID_RGB[1]}, {theme.VOID_RGB[2]}, 0.72);"
                    " border-radius: 3px; padding: 1px 4px;"
                )
                badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._rating_badge = badge
            badge.setText("★" * rating)
            badge.adjustSize()
            badge.show()
            self._position_rating_badge()
            self._position_color_label_badge()
        elif badge is not None:
            badge.hide()
        self._position_blink_badge()

    def _position_rating_badge(self) -> None:
        badge = getattr(self, "_rating_badge", None)
        if badge is None or not badge.isVisible():
            return
        margin = 4
        badge.move(max(0, margin), max(0, self.height() - badge.height() - margin))
        badge.raise_()

    def set_raw_jpeg_paired(self, paired: bool) -> None:
        val = bool(paired)
        if getattr(self, "_raw_jpeg_paired", None) is val:
            return
        self._raw_jpeg_paired = val
        self._update_raw_jpeg_badge()

    def _update_raw_jpeg_badge(self) -> None:
        badge = getattr(self, "_raw_jpeg_badge", None)
        paired = bool(getattr(self, "_raw_jpeg_paired", False))
        burst = int(getattr(self, "_burst_stack_count", 0) or 0)
        if paired and burst < 2 and self._thumb_pixels_ready():
            if badge is None:
                badge = QLabel(self)
                badge.setStyleSheet(
                    f"color: {theme.INK}; font-size: 10px; font-weight: 700;"
                    f" background: rgba({theme.VOID_RGB[0]}, {theme.VOID_RGB[1]}, {theme.VOID_RGB[2]}, 0.72);"
                    f" border: 1px solid rgba({theme.INK_RGB[0]}, {theme.INK_RGB[1]}, {theme.INK_RGB[2]}, 0.25);"
                    " border-radius: 3px; padding: 0px 4px;"
                )
                badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._raw_jpeg_badge = badge
            badge.setText("R+J")
            try:
                from i18n import set_translated_tooltip

                set_translated_tooltip(badge, "RAW + JPEG pair")
            except Exception:
                badge.setToolTip("RAW + JPEG pair")
            badge.adjustSize()
            badge.show()
            self._position_raw_jpeg_badge()
        elif badge is not None:
            badge.hide()

    def _position_raw_jpeg_badge(self) -> None:
        badge = getattr(self, "_raw_jpeg_badge", None)
        if badge is None or not badge.isVisible():
            return
        margin = 4
        burst = getattr(self, "_burst_stack_badge", None)
        y = margin
        if burst is not None and burst.isVisible():
            y = burst.y() + burst.height() + 2
        badge.move(max(0, margin), max(0, y))
        badge.raise_()

    def set_burst_stack_count(self, count: int) -> None:
        val = max(0, int(count))
        if getattr(self, "_burst_stack_count", None) == val:
            return
        self._burst_stack_count = val
        self._update_burst_stack_badge()
        self._update_raw_jpeg_badge()

    def _update_burst_stack_badge(self) -> None:
        badge = getattr(self, "_burst_stack_badge", None)
        count = int(getattr(self, "_burst_stack_count", 0) or 0)
        if count >= 2 and self._thumb_pixels_ready():
            if badge is None:
                badge = QLabel(self)
                # Burst count is informational, not a status mark or an active
                # state -- kept neutral (ink), not dodge or ember.
                badge.setStyleSheet(
                    f"color: {theme.INK}; font-size: 12px; font-weight: 700;"
                    f" background: rgba({theme.VOID_RGB[0]}, {theme.VOID_RGB[1]}, {theme.VOID_RGB[2]}, 0.72);"
                    f" border: 1px solid rgba({theme.INK_RGB[0]}, {theme.INK_RGB[1]}, {theme.INK_RGB[2]}, 0.25);"
                    " border-radius: 9px; padding: 0px 5px;"
                )
                badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._burst_stack_badge = badge
            badge.setText(f"×{count}")
            badge.show()
            self._position_burst_stack_badge()
        elif badge is not None:
            badge.hide()

    def _position_burst_stack_badge(self) -> None:
        badge = getattr(self, "_burst_stack_badge", None)
        if badge is None or not badge.isVisible():
            return
        badge.adjustSize()
        margin = 4
        badge.move(max(0, margin), max(0, margin))
        badge.raise_()

    def _update_edited_badge(self) -> None:
        """Lightweight 'has saved RAW adjustments' hint (pencil dot) — does not
        change the thumbnail pixels; see docs/EDIT_PIPELINE.md for why
        (gallery thumbnails are not re-rendered through the adjust pipeline)."""
        badge = getattr(self, "_edited_badge", None)
        if self._gallery_edited and self._thumb_pixels_ready():
            if badge is None:
                badge = QLabel("✎", self)
                # Edited is a mark, not a live action -- dodge (rule 4).
                badge.setStyleSheet(
                    f"color: {theme.DODGE}; font-size: 13px; font-weight: 700;"
                    f" background: rgba({theme.VOID_RGB[0]}, {theme.VOID_RGB[1]}, {theme.VOID_RGB[2]}, 0.55);"
                    " border-radius: 8px;"
                )
                badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                try:
                    from i18n import set_translated_tooltip

                    set_translated_tooltip(
                        badge, "Has saved adjustments (Adjust panel / XMP sidecar)"
                    )
                except Exception:
                    badge.setToolTip("Has saved adjustments (Adjust panel / XMP sidecar)")
                self._edited_badge = badge
            badge.show()
            self._position_edited_badge()
        elif badge is not None:
            badge.hide()

    def _position_edited_badge(self) -> None:
        badge = getattr(self, "_edited_badge", None)
        if badge is None or not badge.isVisible():
            return
        size = 16
        margin = 2
        badge.setFixedSize(size, size)
        badge.move(max(0, self.width() - size - margin), max(0, margin))
        badge.raise_()

    def set_gallery_blinking(self, blinking: bool) -> None:
        val = bool(blinking)
        if getattr(self, "_gallery_blinking", False) is val:
            return
        self._gallery_blinking = val
        self._update_blink_badge()

    def _update_blink_badge(self) -> None:
        badge = getattr(self, "_blink_badge", None)
        if getattr(self, "_gallery_blinking", False) and self._thumb_pixels_ready():
            if badge is None:
                from rawviewer_ui.minimal_icons import _render_pixmap

                # Something found, not a mark or an active state: neutral ink.
                badge = QLabel(self)
                badge.setPixmap(_render_pixmap("eye_shut", 14, theme.INK))
                badge.setFixedSize(20, 16)
                badge.setStyleSheet(
                    f"background: rgba({theme.VOID_RGB[0]}, {theme.VOID_RGB[1]}, {theme.VOID_RGB[2]}, 0.72);"
                    " border-radius: 3px;"
                )
                badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                try:
                    from i18n import set_translated_tooltip

                    set_translated_tooltip(badge, "Eyes closed")
                except Exception:
                    badge.setToolTip("Eyes closed")
                self._blink_badge = badge
            badge.show()
            self._position_blink_badge()
        elif badge is not None:
            badge.hide()

    def _position_blink_badge(self) -> None:
        """Bottom right: the search bar covers the top edge of the first row."""
        badge = getattr(self, "_blink_badge", None)
        if badge is None or not badge.isVisible():
            return
        margin = 4
        y = max(0, self.height() - badge.height() - margin)
        if self._tile_hovered and self.file_path and self._thumb_pixels_ready():
            y = max(0, self.copy_path_rect().y() - badge.height() - 2)
        badge.move(
            max(0, self.width() - badge.width() - margin),
            y,
        )
        # On a narrow tile the stars and color label reach this corner: sit above them.
        for name in ("_rating_badge", "_color_label_badge"):
            other = getattr(self, name, None)
            if other is not None and other.isVisible() and other.geometry().intersects(badge.geometry()):
                badge.move(badge.x(), max(0, other.y() - badge.height() - 2))
        badge.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_burst_stack_badge()
        self._position_raw_jpeg_badge()
        self._position_edited_badge()
        self._position_rating_badge()
        self._position_color_label_badge()
        self._position_blink_badge()  # last: it makes room for the two above


class ImageLoaded(QObject):
    """Signal carrier for image loading - thread to UI communication"""

    # index (if needed), pixmap/image, generation
    loaded = pyqtSignal(int, object, int)


class LocalizedStatusBar(QStatusBar):
    """Status bar that shows English messages in the active language."""

    def showMessage(self, message, timeout=0):
        super().showMessage(translate_message(message), timeout)


class GalleryZoomSlider(QSlider):
    """
    Custom-styled slider with a slanted wedge-shaped track and circular thumb handle.
    Represents thumbnail sizes scaling from smaller to larger.
    """
    ZOOM_STEP = GALLERY_ZOOM_STEP
    THUMB_RADIUS = 9.0

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setStyleSheet("background: transparent; border: none;")
        if orientation == Qt.Orientation.Horizontal:
            self.setFixedHeight(28)
            self.setMinimumWidth(120)
            self.setMaximumWidth(180)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSingleStep(self.ZOOM_STEP)
        self.setPageStep(self.ZOOM_STEP)
        self._stops = None
        self._wheel = 0

    def set_stops(self, values):
        """Values the slider can rest at. The current one stays until it is moved."""
        self._stops = sorted(set(values))

    def _steps(self):
        if self._stops:
            return self._stops
        steps = list(range(self.minimum(), self.maximum() + 1, self.ZOOM_STEP))
        return steps if steps[-1] == self.maximum() else steps + [self.maximum()]

    def step_by(self, count):
        """Move ``count`` stops, as a press and release of its own."""
        steps = self._steps()
        at = min(range(len(steps)), key=lambda i: abs(steps[i] - self.value()))
        to = steps[max(0, min(len(steps) - 1, at + count))]
        if to != self.value():
            self.sliderPressed.emit()
            self.setValue(to)
            self.sliderReleased.emit()

    def wheelEvent(self, event):
        delta = event.angleDelta()
        self._wheel += delta.y() or delta.x()
        notches = int(self._wheel / 120)
        self._wheel -= notches * 120
        if notches:
            self.step_by(notches)
        event.accept()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_PageUp):
            self.step_by(1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Down, Qt.Key.Key_PageDown):
            self.step_by(-1)
        else:
            super().keyPressEvent(event)

    def _track_bounds(self):
        """Horizontal track inset so the thumb circle is never clipped at the edges."""
        margin = self.THUMB_RADIUS
        x_start = margin
        x_end = max(x_start + 1.0, float(self.width()) - margin)
        y_center = self.height() / 2.0
        return x_start, x_end, y_center

    def _value_to_x(self, value):
        x_start, x_end, _ = self._track_bounds()
        span = self.maximum() - self.minimum()
        if span <= 0:
            return x_start
        fraction = (value - self.minimum()) / span
        return x_start + fraction * (x_end - x_start)

    def _x_to_value(self, x):
        x_start, x_end, _ = self._track_bounds()
        span = x_end - x_start
        if span <= 0:
            return self.minimum()
        fraction = (x - x_start) / span
        fraction = max(0.0, min(1.0, fraction))
        return int(self.minimum() + fraction * (self.maximum() - self.minimum()))

    def setValue(self, val):
        # Find closest step. QSlider.setValue already emits valueChanged.
        snapped = min(self._steps(), key=lambda x: abs(x - val))
        super().setValue(snapped)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.sliderPressed.emit()
            val = self._value_for_pos(event.pos())
            self.setValue(val)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            val = self._value_for_pos(event.pos())
            self.setValue(val)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)
            self.sliderReleased.emit()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _value_for_pos(self, pos):
        return self._x_to_value(float(pos.x()))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        x_start, x_end, y_center = self._track_bounds()
        current_x = self._value_to_x(self.value())

        # Wedge thickness configurations
        min_thick = 3.0
        max_thick = 12.0

        # Calculate current thickness at current_x
        fraction = 0.0
        if x_end > x_start:
            fraction = (current_x - x_start) / (x_end - x_start)
        current_thick = min_thick + (max_thick - min_thick) * fraction

        # Draw inactive part (from current_x to x_end)
        inactive_poly = QPolygonF([
            QPointF(current_x, y_center - current_thick / 2.0),
            QPointF(x_end, y_center - max_thick / 2.0),
            QPointF(x_end, y_center + max_thick / 2.0),
            QPointF(current_x, y_center + current_thick / 2.0)
        ])
        
        # Inactive color: subtle dark-mode transparent gray
        inactive_color = QColor(*theme.INK_RGB, 30)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(inactive_color)
        painter.drawPolygon(inactive_poly)

        # Draw active part (from x_start to current_x)
        active_poly = QPolygonF([
            QPointF(x_start, y_center - min_thick / 2.0),
            QPointF(current_x, y_center - current_thick / 2.0),
            QPointF(current_x, y_center + current_thick / 2.0),
            QPointF(x_start, y_center + min_thick / 2.0)
        ])
        
        # Active color: neutral ink-muted, not ember -- resizing thumbnails
        # isn't a selection or an armed tool (rule 2 stays reserved for those).
        active_color = QColor(theme.INK_MUTED)
        painter.setBrush(active_color)
        painter.drawPolygon(active_poly)

        # Draw active start dot
        painter.setBrush(QColor(theme.INK_MUTED))
        painter.drawEllipse(QPointF(x_start, y_center), min_thick / 2.0, min_thick / 2.0)

        # Draw thumb handle
        painter.setBrush(QColor(theme.INK))
        thumb_radius = self.THUMB_RADIUS
        painter.drawEllipse(QPointF(current_x, y_center), thumb_radius, thumb_radius)

