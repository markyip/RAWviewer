"""Interactive Named People & Familiar-Face Clustering dialog for RAWviewer."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from PyQt6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QCursor, QFont, QIcon, QImage, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from i18n import translate_message as _msg

try:
    import rawviewer_ui.theme as theme
except ModuleNotFoundError:
    import theme as theme

from people_clustering import (
    PeopleStore,
    PersonCluster,
    _load_rgb_for_face_scan,
    crop_face_rgb,
    scan_folder_for_people,
)


class _PeopleScanSignals(QObject):
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(object)  # List[PersonCluster]
    failed = pyqtSignal(str)


class _PeopleScanWorker(QRunnable):
    def __init__(
        self,
        paths: List[str],
        store: PeopleStore,
        signals: _PeopleScanSignals,
        cancel_fn,
    ) -> None:
        super().__init__()
        self._paths = paths
        self._store = store
        self._signals = signals
        self._cancel_fn = cancel_fn

    def run(self) -> None:
        try:
            clusters = scan_folder_for_people(
                self._paths,
                store=self._store,
                progress_cb=lambda i, n, name: self._safe_emit("progress", i, n, name),
                cancel_check=self._cancel_fn,
            )
            self._safe_emit("finished", clusters)
        except Exception as exc:
            self._safe_emit("failed", str(exc))

    def _safe_emit(self, name: str, *args) -> None:
        try:
            getattr(self._signals, name).emit(*args)
        except RuntimeError:
            pass


def _circular_face_icon(photo_path: str, bbox, size: int = 84) -> QIcon:
    """Build a crisp circular avatar QIcon cropped around the detected face."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    rgb = _load_rgb_for_face_scan(photo_path)
    if rgb is None:
        return QIcon(pm)
    patch = crop_face_rgb(rgb, bbox, pad=0.22, size=size)
    qimg = QImage(
        patch.data, size, size, int(patch.strides[0]), QImage.Format.Format_RGB888
    ).copy()
    src = QPixmap.fromImage(qimg)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    clip = QPainterPath()
    clip.addEllipse(2, 2, size - 4, size - 4)
    painter.setClipPath(clip)
    painter.drawPixmap(0, 0, src)
    painter.end()
    return QIcon(pm)


class PeopleDialog(QDialog):
    """Browse, name, merge, and filter familiar-face clusters in the current folder."""

    # Emitted when the user clicks "Show Photos" for a selected person.
    filter_person_requested = pyqtSignal(str, list)  # (person_name, photo_paths)

    def __init__(
        self,
        image_paths: Sequence[str],
        *,
        store: Optional[PeopleStore] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._image_paths = [os.path.abspath(p) for p in (image_paths or ()) if p]
        self._store = store if store is not None else PeopleStore()
        self._clusters: List[PersonCluster] = []
        self._cancelled = False
        self._scanning = False
        self._signals = _PeopleScanSignals(self)
        self._signals.progress.connect(self._on_scan_progress)
        self._signals.finished.connect(self._on_scan_finished)
        self._signals.failed.connect(self._on_scan_failed)

        self.setWindowTitle(_msg("People — Familiar Face Clustering"))
        self.setMinimumSize(680, 500)
        self.setStyleSheet(
            f"""
            QDialog {{ background-color: {theme.VOID}; color: {theme.INK}; }}
            QLabel {{ color: {theme.INK}; font-size: 13px; }}
            QListWidget {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.LINE};
                border-radius: 6px;
                color: {theme.INK};
                padding: 8px;
            }}
            QListWidget::item {{
                padding: 8px;
                border-radius: 6px;
            }}
            QListWidget::item:selected {{
                background-color: {theme.EMBER_DIM};
                color: #FFFFFF;
            }}
            """
        )
        self._init_ui()
        self._reload_from_store()
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
        except Exception:
            pass

    def _init_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel(_msg("Named People"), self)
        title.setFont(theme.ui_font(18, QFont.Weight.Bold))
        top.addWidget(title)
        top.addStretch()

        self.scan_btn = QPushButton(_msg("Scan Folder for Faces"), self)
        self.scan_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.scan_btn.setStyleSheet(
            f"QPushButton {{ background-color: {theme.EMBER}; color: #FFFFFF; "
            f"border: none; border-radius: 6px; padding: 6px 14px; font-weight: 600; }}"
        )
        self.scan_btn.clicked.connect(self.start_scan)
        top.addWidget(self.scan_btn)
        lay.addLayout(top)

        self.status_lbl = QLabel(
            _msg(f"{len(self._image_paths)} photos in folder. Double-click a person to rename, "
            "or select two people to merge."),
            self,
        )
        self.status_lbl.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 12px;")
        lay.addWidget(self.status_lbl)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        lay.addWidget(self.progress_bar)

        self.list_widget = QListWidget(self)
        self.list_widget.setViewMode(QListWidget.ViewMode.IconMode)
        self.list_widget.setIconSize(QSize(84, 84))
        self.list_widget.setGridSize(QSize(136, 128))
        self.list_widget.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list_widget.setMovement(QListWidget.Movement.Static)
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._rename_selected())
        self.list_widget.itemSelectionChanged.connect(self._sync_buttons)
        lay.addWidget(self.list_widget, 1)

        btns = QHBoxLayout()
        self.rename_btn = QPushButton(_msg("Rename…"), self)
        self.rename_btn.clicked.connect(self._rename_selected)
        self.merge_btn = QPushButton(_msg("Merge Selected"), self)
        self.merge_btn.clicked.connect(self._merge_selected)
        self.filter_btn = QPushButton(_msg("Show Photos in Gallery"), self)
        self.filter_btn.clicked.connect(self._filter_selected)
        close_btn = QPushButton(_msg("Close"), self)
        close_btn.clicked.connect(self.accept)

        for b in (self.rename_btn, self.merge_btn, self.filter_btn, close_btn):
            b.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            b.setStyleSheet(
                f"QPushButton {{ background-color: {theme.SURFACE}; color: {theme.INK}; "
                f"border: 1px solid {theme.LINE}; border-radius: 6px; padding: 6px 12px; }}"
            )
        btns.addWidget(self.rename_btn)
        btns.addWidget(self.merge_btn)
        btns.addWidget(self.filter_btn)
        btns.addStretch()
        btns.addWidget(close_btn)
        lay.addLayout(btns)
        self._sync_buttons()

    def _reload_from_store(self) -> None:
        self._clusters = self._store.list_people(folder_paths=self._image_paths)
        self._populate_list()

    def _populate_list(self) -> None:
        self.list_widget.clear()
        for c in self._clusters:
            label = f"{c.name}\n({len(c.photo_paths)} photo{'s' if len(c.photo_paths) != 1 else ''})"
            item = QListWidgetItem(_msg(label))
            item.setData(Qt.ItemDataRole.UserRole, c.person_id)
            item.setIcon(_circular_face_icon(c.representative_photo, c.representative_bbox))
            self.list_widget.addItem(item)
        if self._clusters:
            self.status_lbl.setText(
                _msg(f"Found {len(self._clusters)} person cluster(s). "
                "Double-click to rename, or select two clusters to merge.")
            )
        self._sync_buttons()

    def _selected_clusters(self) -> List[PersonCluster]:
        by_id = {c.person_id: c for c in self._clusters}
        out = []
        for item in self.list_widget.selectedItems():
            pid = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if pid in by_id:
                out.append(by_id[pid])
        return out

    def _sync_buttons(self) -> None:
        sel = self._selected_clusters()
        self.rename_btn.setEnabled(len(sel) == 1)
        self.merge_btn.setEnabled(len(sel) >= 2)
        self.filter_btn.setEnabled(len(sel) == 1)

    def start_scan(self) -> None:
        if self._scanning or not self._image_paths:
            return
        self._scanning = True
        self._cancelled = False
        self.scan_btn.setEnabled(False)
        self.progress_bar.setRange(0, max(1, len(self._image_paths)))
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_lbl.setText(_msg("Scanning folder for faces…"))
        worker = _PeopleScanWorker(
            list(self._image_paths),
            self._store,
            self._signals,
            lambda: self._cancelled,
        )
        QThreadPool.globalInstance().start(worker)

    def _on_scan_progress(self, cur: int, total: int, label: str) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(min(cur, total))
        self.status_lbl.setText(_msg(f"Scanning {cur}/{total}: {label}"))

    def _on_scan_finished(self, clusters) -> None:
        self._scanning = False
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self._clusters = list(clusters or [])
        self._populate_list()
        if not self._clusters:
            self.status_lbl.setText(_msg("No faces detected in the current folder."))

    def _on_scan_failed(self, msg: str) -> None:
        self._scanning = False
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText(_msg(f"Face scan failed: {msg}"))

    def _rename_selected(self) -> None:
        sel = self._selected_clusters()
        if len(sel) != 1:
            return
        c = sel[0]
        new_name, ok = QInputDialog.getText(
            self, _msg("Rename Person"), _msg("Person name:"), text=c.name
        )
        if ok and new_name.strip():
            self._store.rename_person(c.person_id, new_name.strip())
            self._reload_from_store()

    def _merge_selected(self) -> None:
        sel = self._selected_clusters()
        if len(sel) < 2:
            return
        target = sel[0]
        for other in sel[1:]:
            self._store.merge_people(other.person_id, target.person_id)
        self._reload_from_store()

    def _filter_selected(self) -> None:
        sel = self._selected_clusters()
        if len(sel) != 1:
            return
        c = sel[0]
        self.filter_person_requested.emit(c.name, list(c.photo_paths))
        self.accept()

    def closeEvent(self, event):  # noqa: N802
        self._cancelled = True
        super().closeEvent(event)
