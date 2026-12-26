"""File -> Find Duplicates…: scan one or more folders and list duplicate groups.

Report-only by design: the dialog opens or reveals files, it never deletes,
moves or renames anything.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from typing import Callable, List, Optional

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)
from i18n import translate_message as _msg


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def reveal_in_file_manager(path: str) -> None:
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["/usr/bin/open", "-R", path])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        else:
            from linux_desktop import open_default

            open_default(os.path.dirname(path))
    except Exception:
        pass


class _Signals(QObject):
    progress = pyqtSignal(str, int, int)
    done = pyqtSignal(object, object)  # groups | None, error | None


class DuplicateFinderDialog(QDialog):
    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(
        self,
        parent=None,
        *,
        folders: Optional[List[str]] = None,
        semantic_index_getter: Optional[Callable[[], object]] = None,
        open_callback: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(_msg("Find Duplicates"))
        self.setMinimumSize(720, 520)
        import theme

        # Same chrome as the other option dialogs (Export, Settings): it used
        # to fall back to the platform's light-grey buttons.
        self.setStyleSheet(
            theme.form_dialog_stylesheet()
            + f"""
            QListWidget, QTreeWidget {{
                background-color: {theme.SURFACE};
                color: {theme.INK};
                border: 1px solid {theme.LINE};
                border-radius: 6px;
            }}
            QHeaderView::section {{
                background-color: {theme.RAISED};
                color: {theme.INK_MUTED};
                border: none;
                border-right: 1px solid {theme.LINE};
                padding: 4px 6px;
            }}
            QProgressBar {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.LINE};
                border-radius: 3px;
                max-height: 6px;
                text-align: center;
                color: transparent;
            }}
            QProgressBar::chunk {{ background-color: {theme.EMBER}; border-radius: 3px; }}
            """
        )
        self._index_getter = semantic_index_getter
        self._open_cb = open_callback
        self._cancel = threading.Event()
        self._running = False
        self.groups: list = []

        v = QVBoxLayout(self)
        v.addWidget(QLabel(_msg("Folders to compare (duplicates are found within and across them):")))
        self.folder_list = QListWidget()
        self.folder_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.folder_list.setMaximumHeight(110)
        for f in folders or []:
            if f and os.path.isdir(f):
                self.folder_list.addItem(f)
        v.addWidget(self.folder_list)
        row = QHBoxLayout()
        self.add_btn = QPushButton(_msg("Add Folder…"))
        self.remove_btn = QPushButton(_msg("Remove"))
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        v.addLayout(row)

        opts = QHBoxLayout()
        self.recursive_cb = QCheckBox(_msg("Include subfolders"))
        self.recursive_cb.setChecked(True)
        self.visual_cb = QCheckBox(_msg("Same picture, different file"))
        self.visual_cb.setChecked(True)
        self.visual_cb.setToolTip(_msg("Re-saved, resized or exported copies (perceptual hash + pixel check)."))
        self.similar_cb = QCheckBox(_msg("Near-duplicates (Smart Search index)"))
        self.similar_cb.setChecked(True)
        self.similar_cb.setToolTip(
            _msg("Bursts and re-takes, from the image embeddings Smart Search already stored. "
            "Only covers folders that have been indexed.")
        )
        opts.setSpacing(18)
        for w in (self.recursive_cb, self.visual_cb, self.similar_cb):
            opts.addWidget(w)
        opts.addStretch(1)
        v.addLayout(opts)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([_msg("File"), _msg("Size"), _msg("Folder")])
        self.tree.setColumnWidth(0, 300)
        self.tree.setColumnWidth(1, 80)
        self.tree.itemDoubleClicked.connect(self._on_item_activated)
        v.addWidget(self.tree, 1)

        self.status = QLabel(_msg("Choose folders, then Find."))
        self.prog = QProgressBar()
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        v.addWidget(self.status)
        v.addWidget(self.prog)

        btns = QHBoxLayout()
        self.open_btn = QPushButton(_msg("Open"))
        self.reveal_btn = QPushButton(_msg("Reveal in Finder" if sys.platform == "darwin" else "Show in folder"))
        self.copy_btn = QPushButton(_msg("Copy List"))
        self.find_btn = QPushButton(_msg("Find"))
        self.find_btn.setDefault(True)
        self.close_btn = QPushButton(_msg("Close"))
        for b in (self.open_btn, self.reveal_btn, self.copy_btn):
            b.setEnabled(False)
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.close_btn)
        btns.addWidget(self.find_btn)
        v.addLayout(btns)
        # In-dialog actions 32 px, footer 36 px, primary in EMBER on the
        # right -- as in Export options / Settings.
        for b in (self.add_btn, self.remove_btn):
            b.setMinimumHeight(32)
            b.setStyleSheet(theme.form_secondary_button_stylesheet())
        for b in (self.open_btn, self.reveal_btn, self.copy_btn, self.close_btn):
            b.setMinimumHeight(36)
            b.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.find_btn.setMinimumHeight(36)
        self.find_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        hint = QLabel(_msg("Nothing is deleted or moved: review a group, then act on files yourself."))
        hint.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 12px;")
        v.addWidget(hint)

        self._sig = _Signals(self)
        self._sig.progress.connect(self._on_progress)
        self._sig.done.connect(self._on_done)
        self.add_btn.clicked.connect(self._add_folder)
        self.remove_btn.clicked.connect(self._remove_folders)
        self.find_btn.clicked.connect(self._start)
        self.close_btn.clicked.connect(self.close)
        self.open_btn.clicked.connect(lambda: self._on_item_activated(self.tree.currentItem(), 0))
        self.reveal_btn.clicked.connect(self._reveal_selected)
        self.copy_btn.clicked.connect(self._copy_list)
        self.tree.currentItemChanged.connect(self._sync_buttons)

    # -- folder list ------------------------------------------------------
    def folders(self) -> List[str]:
        return [self.folder_list.item(i).text() for i in range(self.folder_list.count())]

    def _add_folder(self) -> None:
        start = self.folders()[-1] if self.folders() else ""
        d = QFileDialog.getExistingDirectory(self, "Add Folder", start)
        if d and d not in self.folders():
            self.folder_list.addItem(d)

    def _remove_folders(self) -> None:
        for it in self.folder_list.selectedItems():
            self.folder_list.takeItem(self.folder_list.row(it))

    # -- run --------------------------------------------------------------
    def _start(self) -> None:
        if self._running:
            self._cancel.set()
            self.status.setText(_msg("Stopping…"))
            return
        folders = self.folders()
        if not folders:
            self.status.setText(_msg("Add at least one folder."))
            return
        self._cancel.clear()
        self._running = True
        self.find_btn.setText(_msg("Stop"))
        self.tree.clear()
        self.status.setText(_msg("Listing files…"))
        recursive = self.recursive_cb.isChecked()
        visual = self.visual_cb.isChecked()
        similar = self.similar_cb.isChecked()
        index = None
        if similar and self._index_getter is not None:
            try:
                index = self._index_getter()
            except Exception:
                index = None

        def work():
            from duplicate_finder import (
                DEFAULT_SIMILAR_COSINE,
                embeddings_from_semantic_index,
                find_duplicates,
                list_image_files,
                similar_cosine_for_model,
            )

            sig = self._sig

            def emit(signal, *args):
                # The dialog (and its signal object) may be gone by the time
                # a long scan reports back.
                try:
                    getattr(sig, signal).emit(*args)
                except RuntimeError:
                    pass

            try:
                files = list_image_files(folders, recursive=recursive)
                emit("progress", f"{len(files)} photos", 0, max(1, len(files)))
                emb = embeddings_from_semantic_index(index, files) if index is not None else None
                try:
                    cut = similar_cosine_for_model(str(index.model_name or "")) if index is not None else DEFAULT_SIMILAR_COSINE
                except Exception:
                    cut = DEFAULT_SIMILAR_COSINE
                groups = find_duplicates(
                    files,
                    visual=visual,
                    embeddings=emb,
                    similar_cosine=cut,
                    progress_cb=lambda stage, i, n: emit("progress", stage, i, n),
                    cancel_check=self._cancel.is_set,
                )
                emit("done", (groups, len(files), len(emb or {})), None)
            except InterruptedError:
                emit("done", None, _msg("Stopped."))
            except Exception as exc:  # pragma: no cover - surfaced in the UI
                emit("done", None, _msg(f"Failed: {exc}"))

        threading.Thread(target=work, daemon=True, name="FindDuplicates").start()

    def _on_progress(self, stage: str, i: int, n: int) -> None:
        self.prog.setRange(0, max(1, n))
        self.prog.setValue(min(i, n))
        self.status.setText(f"{stage}… {i}/{n}" if n > 1 else stage)

    def _on_done(self, payload, error) -> None:
        self._running = False
        self.find_btn.setText(_msg("Find"))
        self.prog.setRange(0, 1)
        self.prog.setValue(1)
        if error:
            self.status.setText(error)
            return
        groups, n_files, n_emb = payload
        self.groups = groups
        from duplicate_finder import KIND_IDENTICAL, KIND_LABELS

        reclaim = sum(g.bytes_reclaimable for g in groups if g.kind == KIND_IDENTICAL)
        for gi, g in enumerate(groups):
            sizes = []
            top = QTreeWidgetItem(
                [_msg(f"{KIND_LABELS.get(g.kind, g.kind)} — {len(g.paths)} files"), "", ""]
            )
            top.setData(0, Qt.ItemDataRole.UserRole, None)
            for p in g.paths:
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    sz = 0
                sizes.append(sz)
                child = QTreeWidgetItem([os.path.basename(p), _fmt_bytes(sz), os.path.dirname(p)])
                child.setData(0, Qt.ItemDataRole.UserRole, p)
                child.setToolTip(0, p)
                top.addChild(child)
            self.tree.addTopLevelItem(top)
            top.setExpanded(gi < 50)
        msg = f"{len(groups)} group(s) in {n_files} photos"
        if reclaim:
            msg += f" · identical copies take {_fmt_bytes(reclaim)} beyond one of each"
        if self.similar_cb.isChecked() and n_emb == 0:
            msg += " · Near-duplicates need a Smart Search index of these folders"
        self.status.setText(_msg(msg))
        self.copy_btn.setEnabled(bool(groups))

    # -- actions ----------------------------------------------------------
    def _current_path(self) -> Optional[str]:
        it = self.tree.currentItem()
        return it.data(0, Qt.ItemDataRole.UserRole) if it is not None else None

    def _sync_buttons(self, *_a) -> None:
        p = self._current_path()
        self.open_btn.setEnabled(bool(p))
        self.reveal_btn.setEnabled(bool(p))

    def _on_item_activated(self, item, _col=0) -> None:
        if item is None:
            return
        p = item.data(0, Qt.ItemDataRole.UserRole)
        if p and self._open_cb is not None:
            self._open_cb(p)

    def _reveal_selected(self) -> None:
        p = self._current_path()
        if p:
            reveal_in_file_manager(p)

    def _copy_list(self) -> None:
        from duplicate_finder import KIND_LABELS

        lines = []
        for g in self.groups:
            lines.append(f"# {KIND_LABELS.get(g.kind, g.kind)}")
            lines.extend(g.paths)
            lines.append("")
        QApplication.clipboard().setText("\n".join(lines))
        self.status.setText(_msg("Group list copied to the clipboard."))

    def closeEvent(self, event) -> None:
        self._cancel.set()
        super().closeEvent(event)
