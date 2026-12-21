"""Always-visible translucent top Gallery Search pill + expanding Smart Facets Drawer.

Floats over the top-center of the gallery in warm-neutral frosted glass:
- Collapsed (default): slim translucent pill that dims gently when idle and
  brightens smoothly on hover/focus, showing active filter chips.
- Expanded (click / focus / Cmd+F / chevron): smoothly animates open (200ms OutCubic)
  revealing context-aware filter sections driven by the folder's scan results:
  1. People / Faces — circular 44px face avatars + 1-click "Scan Faces in Folder"
  2. Places — clickable geotag location pills (shown only when GPS places exist)
  3. Custom Model Labels — clickable SkySpotter/ONNX pills (shown when labels exist)
  4. Quick Filters — Rated, Edited, RAW, GPS, Blinks
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QFrame,
    QGraphicsBlurEffect,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from rawviewer_ui.animated_controls import (
    AnimatedFilterChip,
    FaceAvatarChip,
    FlowLayout,
    install_smooth_hover,
)
import theme

try:
    import qtawesome as qta
except Exception:
    qta = None


def _blur_pixmap(src: QPixmap, radius: float) -> QPixmap:
    """Return a blurred copy of ``src`` for the frosted-glass backdrop."""
    if src.isNull():
        return QPixmap()
    scene = QGraphicsScene()
    item = QGraphicsPixmapItem(src)
    blur = QGraphicsBlurEffect()
    blur.setBlurRadius(float(radius))
    blur.setBlurHints(QGraphicsBlurEffect.BlurHint.QualityHint)
    item.setGraphicsEffect(blur)
    scene.addItem(item)
    out = QPixmap(src.size())
    out.setDevicePixelRatio(src.devicePixelRatio())
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    scene.render(painter, QRectF(out.rect()), QRectF(src.rect()))
    painter.end()
    return out


class GallerySearchOverlay(QWidget):
    """Floating translucent top search pill + expandable Smart Facets Drawer."""

    search_submitted = pyqtSignal(str)
    search_text_changed = pyqtSignal(str)
    scan_faces_requested = pyqtSignal()
    person_selected = pyqtSignal(str, str, list)  # (person_id, name, photo_paths)
    place_toggled = pyqtSignal(str, bool)  # (place_name, active)
    color_label_toggled = pyqtSignal(str, bool)  # ("Red"|"Yellow"|"Green"|"Blue"|"Purple", active)
    custom_label_toggled = pyqtSignal(str, bool)  # (label, active)
    quick_filter_toggled = pyqtSignal(str, bool)  # ("rated"|"edited"|"raw"|"gps"|"blink", active)
    clear_all_requested = pyqtSignal()

    _PILL_H = 38
    _TOP_MARGIN = 12
    _MIN_W = 340
    _MAX_W = 640

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        # gallery_container styles every child QWidget with an opaque VOID fill.
        # That stylesheet paints over the frosted pill unless this overlay opts out.
        self.setStyleSheet("background: transparent; border: none;")
        self.setMouseTracking(True)

        self._expanded = False
        self._hover_t = 0.0
        self._drawer_h = 0
        self._active_person_id: Optional[str] = None
        self._active_place: Optional[str] = None
        self._active_color_label: Optional[str] = None
        self._active_custom_label: Optional[str] = None
        self._active_quick_filters: set[str] = set()
        self._face_chips: Dict[str, FaceAvatarChip] = {}
        self._place_chips: Dict[str, AnimatedFilterChip] = {}
        self._color_chips: Dict[str, AnimatedFilterChip] = {}
        self._label_chips: Dict[str, AnimatedFilterChip] = {}
        self._quick_chips: Dict[str, AnimatedFilterChip] = {}
        self._backdrop = QPixmap()
        self._backdrop_pending = False
        self._backdrop_refreshing = False
        self._backdrop_warmup_armed = False
        self._watched_scroll: Optional[QAbstractScrollArea] = None
        # Grab+blur on every scrollbar tick hitches gallery scrolling. Keep the
        # last frost until the gesture settles, then capture once.
        self._backdrop_scroll_timer = QTimer(self)
        self._backdrop_scroll_timer.setSingleShot(True)
        self._backdrop_scroll_timer.timeout.connect(self._schedule_backdrop_refresh)

        # Hover glow animation for the outer frosted-glass surface
        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_val)

        # Smooth drawer height expansion animation
        self._drawer_anim = QVariantAnimation(self)
        self._drawer_anim.setDuration(200)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drawer_anim.valueChanged.connect(self._on_drawer_anim_val)
        self._drawer_anim.finished.connect(self._on_drawer_anim_finished)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Top Slim Pill Bar ----
        pill_bar = QWidget(self)
        pill_bar.setFixedHeight(self._PILL_H)
        pill_lay = QHBoxLayout(pill_bar)
        pill_lay.setContentsMargins(12, 0, 8, 0)
        pill_lay.setSpacing(6)

        self._icon_lbl = QLabel(pill_bar)
        self._icon_lbl.setFixedSize(16, 16)
        self._icon_lbl.setStyleSheet("background: transparent; border: none;")
        if qta is not None:
            try:
                self._icon_lbl.setPixmap(
                    qta.icon("fa5s.search", color=theme.GLASS_INK_MUTED).pixmap(14, 14)
                )
            except Exception:
                self._icon_lbl.setText("🔍")
        else:
            self._icon_lbl.setText("🔍")
        pill_lay.addWidget(self._icon_lbl)

        self.search_input = QLineEdit(pill_bar)
        self.search_input.setPlaceholderText("Search photos, people, places, camera…")
        self.search_input.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.search_input.setStyleSheet(
            f"""
            QLineEdit {{
                background: transparent;
                border: none;
                color: {theme.GLASS_INK};
                font-size: 13px;
                padding: 2px 4px;
                selection-background-color: {theme.EMBER_DIM};
            }}
            QLineEdit::placeholder {{
                color: {theme.GLASS_INK_MUTED};
            }}
            """
        )
        self.search_input.installEventFilter(self)
        self.search_input.returnPressed.connect(self._on_return_pressed)
        self.search_input.textChanged.connect(self._on_text_changed)
        pill_lay.addWidget(self.search_input, 1)
        self._pill_bar = pill_bar
        pill_bar.installEventFilter(self)
        self._icon_lbl.installEventFilter(self)

        # Active facet badge right inside the collapsed pill (click to clear)
        self._active_chip_btn = AnimatedFilterChip("", pill_bar, checkable=False)
        self._active_chip_btn.setChecked(False)
        self._active_chip_btn.hide()
        self._active_chip_btn.clicked.connect(self._on_clear_all)
        pill_lay.addWidget(self._active_chip_btn)

        # Clear button
        self._clear_btn = QPushButton(pill_bar)
        self._clear_btn.setFlat(True)
        self._clear_btn.setFixedSize(24, 24)
        self._clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        try:
            from i18n import set_translated_tooltip

            set_translated_tooltip(self._clear_btn, "Clear search & filters (Esc)")
        except Exception:
            self._clear_btn.setToolTip("Clear search & filters (Esc)")
        self._clear_btn.setStyleSheet("QPushButton { background: transparent; border: none; }")
        if qta is not None:
            try:
                self._clear_btn.setIcon(qta.icon("fa5s.times", color=theme.GLASS_INK_MUTED))
                self._clear_btn.setIconSize(QSize(11, 11))
            except Exception:
                self._clear_btn.setText("×")
        else:
            self._clear_btn.setText("×")
        install_smooth_hover(self._clear_btn, radius=12)
        self._clear_btn.clicked.connect(self._on_clear_all)
        self._clear_btn.hide()
        pill_lay.addWidget(self._clear_btn)

        # Expand / Collapse facets toggle button
        self._toggle_btn = QPushButton(pill_bar)
        self._toggle_btn.setFlat(True)
        self._toggle_btn.setFixedSize(26, 26)
        self._toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._toggle_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        try:
            from i18n import set_translated_tooltip

            set_translated_tooltip(
                self._toggle_btn, "Show smart filters (People, Places, Labels)"
            )
        except Exception:
            self._toggle_btn.setToolTip("Show smart filters (People, Places, Labels)")
        self._toggle_btn.setStyleSheet("QPushButton { background: transparent; border: none; }")
        self._sync_toggle_icon()
        install_smooth_hover(self._toggle_btn, radius=13)
        self._toggle_btn.clicked.connect(lambda: self.set_expanded(not self._expanded, animate=True))
        self._toggle_btn.hide()

        outer.addWidget(pill_bar)
        parent = self.parentWidget()
        if parent is not None:
            parent.installEventFilter(self)

        # ---- Expandable Smart Facets Drawer ----
        self._drawer_wrap = QWidget(self)
        self._drawer_wrap.setFixedHeight(0)
        self._drawer_wrap.hide()
        d_lay = QVBoxLayout(self._drawer_wrap)
        d_lay.setContentsMargins(14, 4, 14, 12)
        d_lay.setSpacing(10)

        sep = QFrame(self._drawer_wrap)
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background-color: {theme.GLASS_RIM}; border: none;")
        d_lay.addWidget(sep)

        # 1) People / Faces Section
        self._people_section = QWidget(self._drawer_wrap)
        p_col = QVBoxLayout(self._people_section)
        p_col.setContentsMargins(0, 0, 0, 0)
        p_col.setSpacing(6)

        p_hdr = QHBoxLayout()
        p_hdr.setSpacing(8)
        self._people_title = QLabel("PEOPLE", self._people_section)
        self._people_title.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
        )
        p_hdr.addWidget(self._people_title)

        self.scan_faces_btn = AnimatedFilterChip(
            "Scan Faces in Folder", self._people_section, checkable=False
        )
        try:
            from i18n import set_translated_tooltip

            set_translated_tooltip(
                self.scan_faces_btn,
                "Detect & group faces in this folder so you can filter by any person",
            )
        except Exception:
            self.scan_faces_btn.setToolTip(
                "Detect & group faces in this folder so you can filter by any person"
            )
        self.scan_faces_btn.clicked.connect(self.scan_faces_requested.emit)
        p_hdr.addWidget(self.scan_faces_btn)
        p_hdr.addStretch(1)

        self._people_status_lbl = QLabel("", self._people_section)
        self._people_status_lbl.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 11px; background: transparent;"
        )
        p_hdr.addWidget(self._people_status_lbl)
        p_col.addLayout(p_hdr)

        self._faces_scroll = QScrollArea(self._people_section)
        self._faces_scroll.setWidgetResizable(True)
        self._faces_scroll.setFixedHeight(78)
        self._faces_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._faces_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._faces_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._faces_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self._faces_inner = QWidget()
        self._faces_inner.setStyleSheet("background: transparent;")
        self._faces_row = QHBoxLayout(self._faces_inner)
        self._faces_row.setContentsMargins(0, 0, 0, 0)
        self._faces_row.setSpacing(6)
        self._faces_row.addStretch(1)
        self._faces_scroll.setWidget(self._faces_inner)
        self._faces_scroll.hide()
        p_col.addWidget(self._faces_scroll)
        d_lay.addWidget(self._people_section)

        # 2) Places Section (auto-shown only when geotagged places exist)
        self._places_section = QWidget(self._drawer_wrap)
        pl_col = QVBoxLayout(self._places_section)
        pl_col.setContentsMargins(0, 0, 0, 0)
        pl_col.setSpacing(5)
        pl_lbl = QLabel("PLACES", self._places_section)
        pl_lbl.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
        )
        pl_col.addWidget(pl_lbl)
        self._places_flow_host = QWidget(self._places_section)
        self._places_flow_host.setStyleSheet("background: transparent;")
        self._places_flow = FlowLayout(self._places_flow_host, h_spacing=6, v_spacing=5)
        pl_col.addWidget(self._places_flow_host)
        self._places_section.hide()
        d_lay.addWidget(self._places_section)

        # 2b) Color Labels Section (auto-shown when any photo in folder has a color tag)
        self._colors_section = QWidget(self._drawer_wrap)
        cl_col = QVBoxLayout(self._colors_section)
        cl_col.setContentsMargins(0, 0, 0, 0)
        cl_col.setSpacing(5)
        cl_lbl = QLabel("COLOR LABELS", self._colors_section)
        cl_lbl.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
        )
        cl_col.addWidget(cl_lbl)
        self._colors_flow_host = QWidget(self._colors_section)
        self._colors_flow_host.setStyleSheet("background: transparent;")
        self._colors_flow = FlowLayout(self._colors_flow_host, h_spacing=6, v_spacing=5)
        cl_col.addWidget(self._colors_flow_host)
        self._colors_section.hide()
        d_lay.addWidget(self._colors_section)

        # 3) Custom Model Labels Section (auto-shown when SkySpotter/ONNX labels exist)
        self._labels_section = QWidget(self._drawer_wrap)
        lb_col = QVBoxLayout(self._labels_section)
        lb_col.setContentsMargins(0, 0, 0, 0)
        lb_col.setSpacing(5)
        lb_lbl = QLabel("CUSTOM MODEL LABELS", self._labels_section)
        lb_lbl.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
        )
        lb_col.addWidget(lb_lbl)
        self._labels_flow_host = QWidget(self._labels_section)
        self._labels_flow_host.setStyleSheet("background: transparent;")
        self._labels_flow = FlowLayout(self._labels_flow_host, h_spacing=6, v_spacing=5)
        lb_col.addWidget(self._labels_flow_host)
        self._labels_section.hide()
        d_lay.addWidget(self._labels_section)

        # 4) Quick Filters Section
        self._quick_section = QWidget(self._drawer_wrap)
        q_col = QVBoxLayout(self._quick_section)
        q_col.setContentsMargins(0, 0, 0, 0)
        q_col.setSpacing(5)
        q_lbl = QLabel("QUICK FILTERS", self._quick_section)
        q_lbl.setStyleSheet(
            f"color: {theme.GLASS_INK_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; background: transparent;"
        )
        q_col.addWidget(q_lbl)
        q_row = QHBoxLayout()
        q_row.setContentsMargins(0, 0, 0, 0)
        q_row.setSpacing(6)
        for key, lbl in (
            ("rated", "★ Rated"),
            ("edited", "Edited"),
            ("raw", "RAW"),
            ("gps", "With GPS"),
            ("blink", "Blinks"),
        ):
            chip = AnimatedFilterChip(lbl, self._quick_section, checkable=True)
            chip.toggled.connect(lambda on, k=key: self._on_quick_toggled(k, on))
            if key == "blink":
                chip.hide()
            self._quick_chips[key] = chip
            q_row.addWidget(chip)
        q_row.addStretch(1)
        q_col.addLayout(q_row)
        d_lay.addWidget(self._quick_section)

        outer.addWidget(self._drawer_wrap)
        self.setFixedHeight(self._PILL_H)

    # ------------------------------------------------------------ painting

    def _on_hover_val(self, val) -> None:
        self._hover_t = float(val)
        self.update()

    def enterEvent(self, event) -> None:
        self._hover_anim.stop()
        self._hover_anim.setDuration(140)
        self._hover_anim.setStartValue(self._hover_t)
        self._hover_anim.setEndValue(1.0)
        self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._expanded and not self.search_input.hasFocus():
            self._hover_anim.stop()
            self._hover_anim.setDuration(200)
            self._hover_anim.setStartValue(self._hover_t)
            self._hover_anim.setEndValue(0.0)
            self._hover_anim.start()
        super().leaveEvent(event)

    def _toggle_panel_from_search_bar(self) -> None:
        if self._expanded:
            self.set_expanded(False, animate=True)
            self.search_input.clearFocus()
            return
        self.set_expanded(True, animate=True)
        self.search_input.setFocus()

    def eventFilter(self, obj, event) -> bool:
        if (
            obj in (self.search_input, self._pill_bar, self._icon_lbl)
            and event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._toggle_panel_from_search_bar()
            return True
        if obj is self.search_input:
            if event.type() == QEvent.Type.FocusIn:
                self._hover_t = 1.0
                self.update()
            elif event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                if self._expanded:
                    self.set_expanded(False, animate=True)
                    self.search_input.clearFocus()
                    return True
        if not self._backdrop_refreshing and obj is not self:
            et = event.type()
            if et in (QEvent.Type.Resize, QEvent.Type.Show):
                self._schedule_backdrop_refresh()
            elif et == QEvent.Type.Wheel:
                self._defer_backdrop_refresh_until_scroll_settles()
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Backdrop capture moves this widget briefly. That must not
        # schedule another capture, or the pill flickers itself out of view.
        if self._backdrop_refreshing:
            return
        self._install_backdrop_watchers()
        self._schedule_backdrop_refresh()
        if not self._backdrop_warmup_armed:
            self._backdrop_warmup_armed = True
            for delay in (80, 250, 700):
                QTimer.singleShot(delay, self._schedule_backdrop_refresh)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._backdrop_refreshing:
            self._schedule_backdrop_refresh()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        if not self._backdrop_refreshing:
            self._schedule_backdrop_refresh()

    def _install_backdrop_watchers(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        parent.installEventFilter(self)
        scroll = parent.findChild(QAbstractScrollArea)
        if scroll is None or scroll is self._watched_scroll:
            return
        self._watched_scroll = scroll
        scroll.installEventFilter(self)
        viewport = scroll.viewport()
        if viewport is not None:
            viewport.installEventFilter(self)
        bar = scroll.verticalScrollBar()
        if bar is not None:
            bar.valueChanged.connect(self._defer_backdrop_refresh_until_scroll_settles)

    def _defer_backdrop_refresh_until_scroll_settles(self, *_args) -> None:
        """Keep the current frost while the gallery is moving; recapture after idle."""
        if self._backdrop_refreshing:
            return
        # Drop a capture that was already queued for the next frame so a
        # scroll tick cannot grab+blur on the UI thread mid-gesture.
        self._backdrop_pending = False
        self._backdrop_scroll_timer.start(160)

    def _schedule_backdrop_refresh(self, *_args) -> None:
        if self._backdrop_refreshing or self._backdrop_pending:
            return
        if self._backdrop_scroll_timer.isActive():
            return
        self._backdrop_pending = True
        QTimer.singleShot(16, self._refresh_backdrop)

    def _refresh_backdrop(self) -> None:
        self._backdrop_pending = False
        if self._backdrop_refreshing or not self.isVisible():
            return
        if self._backdrop_scroll_timer.isActive():
            return
        parent = self.parentWidget()
        if parent is None or self.width() < 2 or self.height() < 2:
            return
        self._backdrop_refreshing = True
        had_focus = self.search_input.hasFocus()
        old_pos = self.pos()
        try:
            # Move the pill aside instead of hide/show. Hiding drops the
            # native first responder, so typing into the search field stops.
            self.move(-max(self.width(), 1) - 8, old_pos.y())
            grabbed = parent.grab(QRect(old_pos, self.size()))
            self.move(old_pos)
            self.raise_()
            self._backdrop = _blur_pixmap(grabbed, theme.GLASS_BLUR_RADIUS)
        finally:
            if self.pos() != old_pos:
                self.move(old_pos)
            self.raise_()
            if had_focus:
                self.search_input.setFocus()
            self._backdrop_refreshing = False
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        active = self._expanded or self.search_input.hasFocus() or self._has_any_filter()
        t = 1.0 if active else self._hover_t
        radius = 16.0 if self._drawer_h > 4 else (self._PILL_H * 0.5)

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        p.setClipPath(path)

        if not self._backdrop.isNull():
            p.drawPixmap(self.rect(), self._backdrop)
        frost_a = int(
            theme.GLASS_FROST_ALPHA
            + (theme.GLASS_FROST_ALPHA_ACTIVE - theme.GLASS_FROST_ALPHA) * t
        )
        p.fillPath(path, QColor(*theme.GLASS_FROST_RGB, frost_a))
        p.setClipping(False)

        if self.search_input.hasFocus():
            border = QColor(*theme.EMBER_RGB, 150)
        else:
            border = QColor(255, 255, 255, int(70 + 40 * t))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(border, 1.0))
        p.drawRoundedRect(rect, radius, radius)

        # Soft specular rim along the top edge, like system glass.
        rim = QRectF(rect.left() + radius, rect.top() + 0.8, max(0.0, rect.width() - 2 * radius), 1.0)
        p.fillRect(rim, QColor(255, 255, 255, int(50 + 30 * t)))
        p.end()
        if self._backdrop.isNull():
            self._schedule_backdrop_refresh()

    # ---------------------------------------------------- expand / collapse

    def is_expanded(self) -> bool:
        return self._expanded

    def _compute_drawer_target_height(self) -> int:
        # Calculate natural height for only visible facet sections
        self._drawer_wrap.setFixedHeight(16777215)
        self._drawer_wrap.adjustSize()
        h = int(self._drawer_wrap.sizeHint().height())
        # Cap cleanly so gallery stays visible underneath
        parent_h = self.parentWidget().height() if self.parentWidget() is not None else 700
        return max(88, min(h + 8, max(180, int(parent_h * 0.52))))

    def set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        want = bool(expanded)
        if want == self._expanded and not self._drawer_anim.state():
            return
        self._expanded = want
        self._sync_toggle_icon()
        target = self._compute_drawer_target_height() if want else 0

        if want:
            self._drawer_wrap.show()
        self._drawer_anim.stop()
        if not animate:
            self._drawer_h = target
            self._drawer_wrap.setFixedHeight(target)
            if not want:
                self._drawer_wrap.hide()
            self.setFixedHeight(self._PILL_H + target)
            self.reposition_in_parent()
            self.update()
            return

        self._drawer_anim.setStartValue(self._drawer_h)
        self._drawer_anim.setEndValue(target)
        self._drawer_anim.start()

    def _on_drawer_anim_val(self, val) -> None:
        self._drawer_h = max(0, int(val))
        self._drawer_wrap.setFixedHeight(self._drawer_h)
        self.setFixedHeight(self._PILL_H + self._drawer_h)
        self.update()

    def _on_drawer_anim_finished(self) -> None:
        if not self._expanded:
            self._drawer_wrap.hide()
            self._drawer_h = 0
            self.setFixedHeight(self._PILL_H)
            if not self.underMouse() and not self.search_input.hasFocus():
                self._hover_t = 0.0
        self.update()

    def _sync_toggle_icon(self) -> None:
        if qta is not None:
            try:
                name = "fa5s.chevron-up" if self._expanded else "fa5s.sliders-h"
                col = theme.EMBER if (self._expanded or self._has_any_filter()) else theme.GLASS_INK_MUTED
                self._toggle_btn.setIcon(qta.icon(name, color=col))
                self._toggle_btn.setIconSize(QSize(12, 12))
                return
            except Exception:
                pass
        self._toggle_btn.setText("▴" if self._expanded else "▾")

    def _top_inset(self) -> int:
        """Keep the pill below macOS menu/title chrome when the gallery draws under it."""
        parent = self.parentWidget()
        win = self.window()
        if parent is None or win is None:
            return 0
        chrome = 0
        handle = win.windowHandle()
        if handle is not None:
            chrome = max(chrome, int(handle.safeAreaMargins().top()))
        chrome = max(chrome, int(win.geometry().top() - win.frameGeometry().top()))
        if sys.platform == "darwin":
            chrome = max(chrome, self._macos_chrome_overlap(win))
        parent_y = parent.mapTo(win, QPoint(0, 0)).y()
        return max(0, chrome - parent_y)

    def _macos_chrome_overlap(self, win) -> int:
        """Return how far the native title bar and menu bar cover the Qt client area."""
        try:
            from ctypes import c_void_p

            import objc
            from AppKit import NSStatusBar, NSWindowCloseButton
        except Exception:
            return 0
        try:
            view = objc.objc_object(c_void_p=c_void_p(int(win.winId())))
            nswin = view.window()
            if nswin is None:
                return 0
            overlap = 0
            btn = nswin.standardWindowButton_(NSWindowCloseButton)
            if btn is not None and btn.superview() is not None:
                # The title-bar view height is the covered strip, independent of
                # whether AppKit reports bottom-left or flipped coordinates.
                title_h = float(btn.superview().frame().size.height)
                if title_h < 8:
                    title_h = float(btn.frame().origin.y + btn.frame().size.height + 6)
                overlap = max(overlap, int(round(title_h)))
            frame = nswin.frame()
            screen = nswin.screen()
            if screen is not None:
                screen_frame = screen.frame()
                win_top = float(frame.origin.y + frame.size.height)
                screen_top = float(screen_frame.origin.y + screen_frame.size.height)
                if win_top >= screen_top - 1.0:
                    overlap += int(round(float(NSStatusBar.systemStatusBar().thickness())))
            return max(0, overlap)
        except Exception:
            return 0

    def reposition_in_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pw = max(1, parent.width())
        target_w = max(self._MIN_W, min(self._MAX_W, int(pw * 0.62)))
        target_w = min(target_w, max(260, pw - 48))
        x = max(12, (pw - target_w) // 2)
        self.setFixedWidth(target_w)
        self.move(x, self._TOP_MARGIN + self._top_inset())
        self.raise_()
        self._schedule_backdrop_refresh()

    # ---------------------------------------------------- facet population

    def set_people_clusters(
        self,
        clusters: Sequence[Any],
        avatar_fn: Optional[Callable[[Any], Optional[QPixmap]]] = None,
    ) -> None:
        # Clear existing face chips
        self._face_chips.clear()
        while self._faces_row.count() > 1:
            it = self._faces_row.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        if not clusters:
            self._faces_scroll.hide()
            self.scan_faces_btn.setText("Scan Faces in Folder")
            self._people_status_lbl.setText("")
        else:
            for cl in clusters[:30]:
                pm = avatar_fn(cl) if callable(avatar_fn) else None
                chip = FaceAvatarChip(
                    person_id=str(cl.person_id),
                    label=str(cl.name or "Person"),
                    count=len(cl.photo_paths),
                    avatar_pixmap=pm,
                    parent=self._faces_inner,
                )
                if cl.person_id == self._active_person_id:
                    chip.setChecked(True)
                chip.clicked.connect(
                    lambda _c=False, c=cl: self._on_person_chip_clicked(c)
                )
                self._faces_row.insertWidget(self._faces_row.count() - 1, chip)
                self._face_chips[str(cl.person_id)] = chip
            self._faces_scroll.show()
            self.scan_faces_btn.setText("Rescan Faces")
            self._people_status_lbl.setText(f"{len(clusters)} detected")

        if self._expanded:
            self.set_expanded(True, animate=False)

    def set_scanning_faces(self, scanning: bool, status_text: str = "") -> None:
        self.scan_faces_btn.setEnabled(not scanning)
        if scanning:
            self.scan_faces_btn.setText("Scanning…")
        elif not self._face_chips:
            self.scan_faces_btn.setText("Scan Faces in Folder")
        else:
            self.scan_faces_btn.setText("Rescan Faces")
        self._people_status_lbl.setText(status_text)

    def set_places(self, place_counts: Sequence[Tuple[str, int]]) -> None:
        self._places_flow.clear()
        self._place_chips.clear()
        items = [(p, int(c)) for p, c in (place_counts or []) if p and int(c) > 0][:14]
        if not items:
            self._places_section.hide()
        else:
            for place, cnt in items:
                chip = AnimatedFilterChip(
                    f"📍 {place} · {cnt}", self._places_flow_host, checkable=True
                )
                if place == self._active_place:
                    chip.setChecked(True)
                chip.toggled.connect(lambda on, pl=place: self._on_place_chip_toggled(pl, on))
                self._places_flow.addWidget(chip)
                self._place_chips[place] = chip
            self._places_section.show()
        if self._expanded:
            self.set_expanded(True, animate=False)

    def set_color_labels(self, color_counts: Sequence[Tuple[str, int]]) -> None:
        from xmp_catalog import COLOR_LABEL_RGB

        self._colors_flow.clear()
        self._color_chips.clear()
        items = [(c, int(n)) for c, n in (color_counts or []) if c and int(n) > 0]
        if not items:
            self._colors_section.hide()
            if self._active_color_label is not None:
                self._active_color_label = None
                self._sync_active_summary()
        else:
            for name, cnt in items:
                rgb = COLOR_LABEL_RGB.get(name) or theme.EMBER_RGB
                chip = AnimatedFilterChip(
                    f"{name} · {cnt}",
                    self._colors_flow_host,
                    checkable=True,
                    accent_color=rgb,
                    dot_color=rgb,
                )
                if name == self._active_color_label:
                    chip.setChecked(True)
                chip.toggled.connect(lambda on, col=name: self._on_color_chip_toggled(col, on))
                self._colors_flow.addWidget(chip)
                self._color_chips[name] = chip
            self._colors_section.show()
        if self._expanded:
            self.set_expanded(True, animate=False)

    def set_custom_labels(self, label_counts: Sequence[Tuple[str, int]]) -> None:
        self._labels_flow.clear()
        self._label_chips.clear()
        items = [(lbl, int(c)) for lbl, c in (label_counts or []) if lbl and int(c) > 0][:14]
        if not items:
            self._labels_section.hide()
        else:
            for lbl, cnt in items:
                chip = AnimatedFilterChip(
                    f"✦ {lbl} · {cnt}", self._labels_flow_host, checkable=True
                )
                if lbl == self._active_custom_label:
                    chip.setChecked(True)
                chip.toggled.connect(lambda on, l=lbl: self._on_label_chip_toggled(l, on))
                self._labels_flow.addWidget(chip)
                self._label_chips[lbl] = chip
            self._labels_section.show()
        if self._expanded:
            self.set_expanded(True, animate=False)

    def set_blink_count(self, blink_photos: int) -> None:
        chip = self._quick_chips.get("blink")
        if chip is None:
            return
        if int(blink_photos) > 0:
            chip.setText(f"Blinks · {int(blink_photos)}")
            chip.show()
        else:
            chip.setChecked(False)
            chip.hide()

    def clear_facet_selections(self, *, emit: bool = False) -> None:
        self._active_person_id = None
        self._active_place = None
        self._active_color_label = None
        self._active_custom_label = None
        self._active_quick_filters.clear()
        for d in (
            self._face_chips,
            self._place_chips,
            self._color_chips,
            self._label_chips,
            self._quick_chips,
        ):
            for ch in d.values():
                old = ch.blockSignals(True)
                ch.setChecked(False)
                ch.blockSignals(old)
        self._sync_active_summary()
        if emit:
            self.clear_all_requested.emit()

    # ------------------------------------------------------------ internals

    def _has_any_filter(self) -> bool:
        return bool(
            (self.search_input.text() or "").strip()
            or self._active_person_id
            or self._active_place
            or self._active_color_label
            or self._active_custom_label
            or self._active_quick_filters
        )

    def _sync_active_summary(self) -> None:
        parts: List[str] = []
        if self._active_person_id and self._active_person_id in self._face_chips:
            parts.append(f"👤 {self._face_chips[self._active_person_id].display_label}")
        if self._active_place:
            parts.append(f"📍 {self._active_place}")
        if self._active_color_label:
            parts.append(f"● {self._active_color_label}")
        if self._active_custom_label:
            parts.append(f"✦ {self._active_custom_label}")
        if self._active_quick_filters:
            parts.append(", ".join(sorted(self._active_quick_filters)))
        if parts:
            self._active_chip_btn.setText(" · ".join(parts[:2]) + " ×")
            self._active_chip_btn.show()
        else:
            self._active_chip_btn.hide()
        self._clear_btn.setVisible(self._has_any_filter())
        self._sync_toggle_icon()
        self.update()

    def _on_return_pressed(self) -> None:
        self.search_submitted.emit(self.search_input.text())
        self.set_expanded(False, animate=True)

    def _on_text_changed(self, text: str) -> None:
        self._sync_active_summary()
        self.search_text_changed.emit(text)

    def _on_clear_all(self) -> None:
        old = self.search_input.blockSignals(True)
        self.search_input.clear()
        self.search_input.blockSignals(old)
        self.clear_facet_selections(emit=False)
        self.clear_all_requested.emit()

    def _on_person_chip_clicked(self, cluster) -> None:
        pid = str(cluster.person_id)
        if self._active_person_id == pid:
            self._active_person_id = None
            for ch in self._face_chips.values():
                ch.setChecked(False)
            self._sync_active_summary()
            self.person_selected.emit("", "", [])
            return
        self._active_person_id = pid
        for k, ch in self._face_chips.items():
            ch.setChecked(k == pid)
        self._sync_active_summary()
        self.person_selected.emit(pid, str(cluster.name or "Person"), list(cluster.photo_paths))

    def _on_place_chip_toggled(self, place: str, checked: bool) -> None:
        if checked:
            self._active_place = place
            for k, ch in self._place_chips.items():
                if k != place and ch.isChecked():
                    old = ch.blockSignals(True)
                    ch.setChecked(False)
                    ch.blockSignals(old)
        elif self._active_place == place:
            self._active_place = None
        self._sync_active_summary()
        self.place_toggled.emit(place, bool(checked))

    def _on_color_chip_toggled(self, color_name: str, checked: bool) -> None:
        if checked:
            self._active_color_label = color_name
            for k, ch in self._color_chips.items():
                if k != color_name and ch.isChecked():
                    old = ch.blockSignals(True)
                    ch.setChecked(False)
                    ch.blockSignals(old)
        elif self._active_color_label == color_name:
            self._active_color_label = None
        self._sync_active_summary()
        self.color_label_toggled.emit(color_name, bool(checked))

    def _on_label_chip_toggled(self, label: str, checked: bool) -> None:
        if checked:
            self._active_custom_label = label
            for k, ch in self._label_chips.items():
                if k != label and ch.isChecked():
                    old = ch.blockSignals(True)
                    ch.setChecked(False)
                    ch.blockSignals(old)
        elif self._active_custom_label == label:
            self._active_custom_label = None
        self._sync_active_summary()
        self.custom_label_toggled.emit(label, bool(checked))

    def _on_quick_toggled(self, key: str, checked: bool) -> None:
        if checked:
            self._active_quick_filters.add(key)
        else:
            self._active_quick_filters.discard(key)
        self._sync_active_summary()
        self.quick_filter_toggled.emit(key, bool(checked))
