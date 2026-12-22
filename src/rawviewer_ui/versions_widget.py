"""List of a photo's named versions: save, hover to preview, click to apply."""

from __future__ import annotations

import time

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import theme
from i18n import translate_text


class _VersionRow(QWidget):
    hovered = pyqtSignal(str, bool)
    clicked = pyqtSignal(str)
    menu_requested = pyqtSignal(str)

    def __init__(self, version: dict, parent=None):
        super().__init__(parent)
        self.version_id = version["id"]
        self.setObjectName("version_row")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"""
            QWidget#version_row {{ background: transparent; border-radius: 4px; }}
            QWidget#version_row:hover {{ background: {theme.RAISED_HI}; }}
            QWidget#version_row QLabel {{ background: transparent; border: none; }}
            """
        )
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip(
            translate_text("Point to preview, click to apply. Right-click for more.")
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(8)
        self.name_lbl = QLabel(version["name"])
        self.name_lbl.setTextFormat(Qt.TextFormat.PlainText)
        self.name_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        self.name_lbl.setMinimumWidth(40)
        row.addWidget(self.name_lbl, 1)
        when = QLabel(time.strftime("%Y-%m-%d %H:%M", time.localtime(version["time"])))
        when.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        row.addWidget(when)

    def enterEvent(self, event):
        self.hovered.emit(self.version_id, True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hovered.emit(self.version_id, False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit(self.version_id)
        event.accept()

    def contextMenuEvent(self, event):
        self.menu_requested.emit(self.version_id)
        event.accept()


class VersionsWidget(QWidget):
    save_requested = pyqtSignal(str)
    apply_requested = pyqtSignal(str)
    update_requested = pyqtSignal(str)
    rename_requested = pyqtSignal(str)
    delete_requested = pyqtSignal(str)
    hovered = pyqtSignal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._versions: list = []
        self._rows: list = []
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        self._list = QVBoxLayout()
        self._list.setSpacing(1)
        col.addLayout(self._list)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Version name")
        self.name_edit.setMaxLength(80)
        self.name_edit.setStyleSheet(
            f"background: {theme.VOID}; color: {theme.INK}; border: 1px solid {theme.LINE};"
            " border-radius: 4px; padding: 4px 6px; font-size: 12px;"
        )
        # Click only: opening the panel must not put the caret here, where it
        # would swallow the app's single-key shortcuts.
        self.name_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.name_edit.returnPressed.connect(self._save)
        self.name_edit.installEventFilter(self)
        row.addWidget(self.name_edit, 1)
        self.save_btn = QPushButton("Save Version")
        self.save_btn.setObjectName("adjust_nr_btn")
        self.save_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.save_btn.setToolTip(
            "Keep the whole edit, masks included, under a name in this photo's sidecar"
        )
        self.save_btn.clicked.connect(self._save)
        row.addWidget(self.save_btn)
        col.addLayout(row)

    def eventFilter(self, obj, event) -> bool:
        if (
            obj is self.name_edit
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Escape
        ):
            self.name_edit.clear()
            self.name_edit.clearFocus()
            return True
        return super().eventFilter(obj, event)

    def _save(self) -> None:
        name = self.name_edit.text().strip() or self.next_name()
        self.save_requested.emit(name)

    def next_name(self) -> str:
        taken = {v["name"] for v in self._versions}
        n = 1
        while f"Version {n}" in taken:
            n += 1
        return f"Version {n}"

    def versions(self) -> list:
        return self._versions

    def version(self, version_id: str) -> dict | None:
        return next((v for v in self._versions if v["id"] == version_id), None)

    def set_versions(self, versions: list) -> None:
        self._versions = list(versions)
        for row in self._rows:
            self._list.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows = []
        for v in self._versions:
            row = _VersionRow(v)
            row.hovered.connect(self.hovered)
            row.clicked.connect(self.apply_requested)
            row.menu_requested.connect(self._show_menu)
            self._list.addWidget(row)
            self._rows.append(row)
        self.name_edit.clear()
        self.name_edit.clearFocus()

    def rows(self) -> list:
        return list(self._rows)

    def _show_menu(self, version_id: str) -> None:
        menu = QMenu(self)
        for text, signal in (
            ("Rename…", self.rename_requested),
            ("Replace With Current Edit", self.update_requested),
            ("Delete", self.delete_requested),
        ):
            menu.addAction(translate_text(text)).triggered.connect(
                lambda _c=False, s=signal: s.emit(version_id)
            )
        menu.exec(QCursor.pos())
