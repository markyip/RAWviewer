"""Reusable animated darkroom UI controls (60fps QVariantAnimation micro-interactions).

Provides tactile, zero-idle-CPU hover/press animations that match theme.py's
warm-neutral darkroom palette:
- ``SmoothHoverFilter``: attaches smooth hover/press background fade to any QPushButton
- ``AnimatedFilterChip``: pill tag button with smooth hover tint + EMBER active ring
- ``FaceAvatarChip``: circular 44px portrait avatar button with smooth EMBER halo
- ``FlowLayout``: standard responsive wrapping layout for place/label/filter pills
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
)
from PyQt6.QtGui import QBrush, QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QLayout, QPushButton, QSizePolicy, QWidget

import theme


class SmoothHoverFilter(QObject):
    """Event filter adding smooth QVariantAnimation hover/press feedback to any QPushButton."""

    def __init__(self, button: QPushButton, *, radius: int = 8) -> None:
        super().__init__(button)
        self._btn = button
        self._radius = int(radius)
        self._hover_t = 0.0
        self._press_t = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(120)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)
        button.installEventFilter(self)

    def _animate_to(self, target: float, duration_ms: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration_ms)
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(target)
        self._anim.start()

    def _on_anim_val(self, val) -> None:
        try:
            self._hover_t = float(val)
        except Exception:
            self._hover_t = 0.0
        self._btn.update()

    def clear_press(self) -> None:
        """Drop the pressed highlight when a popup swallows mouse-up."""
        if self._press_t:
            self._press_t = 0.0
            self._btn.update()

    def eventFilter(self, obj, event) -> bool:
        if obj is not self._btn:
            return False
        et = event.type()
        if et == QEvent.Type.Enter:
            self._animate_to(1.0, 110)
        elif et == QEvent.Type.Leave:
            self._press_t = 0.0
            self._animate_to(0.0, 150)
        elif et == QEvent.Type.MouseButtonPress:
            self._press_t = 1.0
            self._btn.update()
        elif et in (
            QEvent.Type.MouseButtonRelease,
            QEvent.Type.UngrabMouse,
            QEvent.Type.Hide,
        ):
            self.clear_press()
        elif et == QEvent.Type.Paint:
            # Paint subtle warm hover/checked aura behind button icon/text
            if self._hover_t > 0.01 or self._press_t > 0.01 or self._btn.isChecked():
                p = QPainter(self._btn)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                rect = QRectF(self._btn.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
                if self._btn.isChecked():
                    bg = QColor(*theme.EMBER_RGB, int(52 + 24 * self._hover_t))
                    pen = QPen(QColor(*theme.EMBER_RGB, int(145 + 60 * self._hover_t)), 1.0)
                else:
                    alpha = int(26 * self._hover_t + 24 * self._press_t)
                    bg = QColor(*theme.INK_RGB, min(68, alpha))
                    pen = QPen(QColor(*theme.INK_RGB, int(24 * self._hover_t)), 1.0)
                p.setBrush(QBrush(bg))
                p.setPen(pen)
                p.drawRoundedRect(rect, self._radius, self._radius)
                p.end()
        return False


def install_smooth_hover(button: QPushButton, *, radius: int = 8) -> SmoothHoverFilter:
    """Attach smooth hover/press animation to ``button`` (idempotent)."""
    existing = getattr(button, "_smooth_hover_filter", None)
    if existing is not None:
        return existing
    flt = SmoothHoverFilter(button, radius=radius)
    button._smooth_hover_filter = flt
    return flt


class AnimatedFilterChip(QPushButton):
    """Translucent darkroom filter pill with smooth hover/active animation."""

    def __init__(
        self,
        text: str,
        parent: Optional[QWidget] = None,
        *,
        checkable: bool = True,
        accent_color: Optional[tuple[int, int, int]] = None,
        dot_color: Optional[tuple[int, int, int]] = None,
    ) -> None:
        super().__init__(text, parent)
        self._accent_rgb = accent_color or theme.EMBER_RGB
        self._dot_rgb = dot_color
        self._hover_t = 0.0
        self._press_t = 0.0

        self.setCheckable(checkable)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFixedHeight(26)
        self.setFont(theme.ui_font(12))
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px 11px; }")

        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_hover_anim)
        self.toggled.connect(lambda _on: self.update())

    def _on_hover_anim(self, v) -> None:
        self._hover_t = float(v)
        self.update()

    def enterEvent(self, event) -> None:
        self._anim.stop()
        self._anim.setDuration(110)
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._press_t = 0.0
        self._anim.stop()
        self._anim.setDuration(150)
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._press_t = 1.0
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._press_t = 0.0
        self.update()
        super().mouseReleaseEvent(event)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        extra = 14 if self._dot_rgb is not None else 0
        w = fm.horizontalAdvance(self.text()) + 24 + extra
        return QSize(max(44, w), 26)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        if self._press_t > 0.5:
            rect.adjust(0.6, 0.6, -0.6, -0.6)
        radius = rect.height() * 0.5

        checked = self.isChecked()
        if checked:
            bg = QColor(*self._accent_rgb, int(58 + 26 * self._hover_t))
            border = QColor(*self._accent_rgb, int(190 + 50 * self._hover_t))
            fg = QColor(*theme.INK_RGB)
        else:
            bg_a = int(175 + 55 * self._hover_t)
            bg = QColor(*theme.RAISED_RGB, bg_a)
            border = QColor(*theme.INK_RGB, int(26 + 44 * self._hover_t))
            fg = QColor(
                int(theme.INK_MUTED_RGB[0] + (theme.INK_RGB[0] - theme.INK_MUTED_RGB[0]) * self._hover_t),
                int(theme.INK_MUTED_RGB[1] + (theme.INK_RGB[1] - theme.INK_MUTED_RGB[1]) * self._hover_t),
                int(theme.INK_MUTED_RGB[2] + (theme.INK_RGB[2] - theme.INK_MUTED_RGB[2]) * self._hover_t),
            )

        p.setBrush(QBrush(bg))
        p.setPen(QPen(border, 1.0))
        p.drawRoundedRect(rect, radius, radius)

        text_rect = rect
        if self._dot_rgb is not None:
            dot_d = 8.0
            dot_x = rect.left() + 9.0
            dot_y = rect.center().y() - dot_d * 0.5
            p.setBrush(QBrush(QColor(*self._dot_rgb)))
            p.setPen(QPen(QColor(*theme.VOID_RGB, 190), 1.0))
            p.drawEllipse(QRectF(dot_x, dot_y, dot_d, dot_d))
            text_rect = rect.adjusted(13.0, 0.0, -2.0, 0.0)

        p.setPen(fg)
        p.setFont(self.font())
        p.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.text())
        p.end()


class FaceAvatarChip(QPushButton):
    """Circular 44px portrait face avatar with animated EMBER halo + caption."""

    _AVATAR_D = 44

    def __init__(
        self,
        person_id: str,
        label: str,
        count: int,
        avatar_pixmap: Optional[QPixmap] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.person_id = person_id
        self.display_label = label
        self.photo_count = int(count)
        self._avatar = avatar_pixmap
        self._hover_t = 0.0
        self._press_t = 0.0

        self.setCheckable(True)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFixedSize(64, 72)
        self.setToolTip(f"{label} — {count} photo{'s' if count != 1 else ''}")

        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.toggled.connect(lambda _on: self.update())

    def _on_anim(self, v) -> None:
        self._hover_t = float(v)
        self.update()

    def enterEvent(self, event) -> None:
        self._anim.stop()
        self._anim.setDuration(110)
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._press_t = 0.0
        self._anim.stop()
        self._anim.setDuration(150)
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._press_t = 1.0
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._press_t = 0.0
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        d = float(self._AVATAR_D) - (1.5 if self._press_t > 0.5 else 0.0)
        cx = self.width() * 0.5
        cy = 26.0
        av_rect = QRectF(cx - d * 0.5, cy - d * 0.5, d, d)

        # Soft hover / active backdrop halo
        if self.isChecked() or self._hover_t > 0.02:
            halo_r = av_rect.adjusted(-3.0, -3.0, 3.0, 3.0)
            if self.isChecked():
                p.setBrush(QBrush(QColor(*theme.EMBER_RGB, int(44 + 28 * self._hover_t))))
                p.setPen(QPen(QColor(*theme.EMBER_RGB, 235), 2.0))
            else:
                p.setBrush(QBrush(QColor(*theme.INK_RGB, int(18 * self._hover_t))))
                p.setPen(QPen(QColor(*theme.INK_RGB, int(90 * self._hover_t)), 1.5))
            p.drawEllipse(halo_r)

        # Clipped circular portrait avatar
        clip = QPainterPath()
        clip.addEllipse(av_rect)
        p.save()
        p.setClipPath(clip)
        if self._avatar is not None and not self._avatar.isNull():
            scaled = self._avatar.scaled(
                int(d),
                int(d),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = max(0, (scaled.width() - int(d)) // 2)
            sy = max(0, (scaled.height() - int(d)) // 2)
            p.drawPixmap(av_rect.toRect(), scaled, QRect(sx, sy, int(d), int(d)))
        else:
            p.fillRect(av_rect, QColor(*theme.RAISED_HI_RGB))
            p.setPen(QColor(*theme.INK_MUTED_RGB))
            p.setFont(theme.ui_font(14))
            initials = (self.display_label[:1] or "?").upper()
            p.drawText(av_rect, Qt.AlignmentFlag.AlignCenter, initials)
        p.restore()

        # Subtle rim around avatar
        if not self.isChecked():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(*theme.INK_RGB, 42), 1.0))
            p.drawEllipse(av_rect)

        # Compact count badge at bottom-right of avatar
        badge_txt = str(self.photo_count)
        badge_rect = QRectF(cx + 6.0, cy + 8.0, 20.0, 14.0)
        p.setBrush(
            QBrush(QColor(*theme.EMBER_RGB, 230) if self.isChecked() else QColor(*theme.VOID_RGB, 220))
        )
        p.setPen(QPen(QColor(*theme.LINE_RGB), 0.8))
        p.drawRoundedRect(badge_rect, 7.0, 7.0)
        p.setPen(QColor(*theme.INK_RGB))
        p.setFont(theme.ui_font(9))
        p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)

        # Caption below avatar
        cap_rect = QRectF(2.0, 52.0, self.width() - 4.0, 18.0)
        p.setPen(QColor(*theme.INK_RGB) if (self.isChecked() or self._hover_t > 0.4) else QColor(*theme.INK_MUTED_RGB))
        p.setFont(theme.ui_font(10))
        elided = p.fontMetrics().elidedText(
            self.display_label, Qt.TextElideMode.ElideRight, int(cap_rect.width())
        )
        p.drawText(cap_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, elided)
        p.end()


class FlowLayout(QLayout):
    """Responsive wrapping flow layout for filter pills and place tags."""

    def __init__(self, parent: Optional[QWidget] = None, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items = []
        self._h_space = int(h_spacing)
        self._v_space = int(v_spacing)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def clear(self) -> None:
        while self._items:
            it = self._items.pop()
            w = it.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0
        for item in self._items:
            w = item.widget()
            if w is not None and not w.isVisible():
                continue
            sz = item.sizeHint()
            next_x = x + sz.width() + self._h_space
            if next_x - self._h_space > eff.right() and line_h > 0:
                x = eff.x()
                y = y + line_h + self._v_space
                next_x = x + sz.width() + self._h_space
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_h = max(line_h, sz.height())
        return y + line_h - rect.y() + m.bottom()
