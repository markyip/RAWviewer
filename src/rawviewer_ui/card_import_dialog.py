"""Import from a memory card: folders, second copy, names, filters, progress.

``run_card_import`` is the whole File > Ingest from Card command. The copying
itself is in ``card_ingest``.
"""

from __future__ import annotations

import os
import threading

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import theme
from card_ingest import (
    DEFAULT_IMPORT_TEMPLATE,
    KIND_HEIF,
    KIND_JPEG,
    KIND_OTHER,
    KIND_RAW,
    IngestCancelled,
    IngestDestinationError,
    IngestFilter,
    IngestSummary,
    ShotMeta,
    check_free_space,
    check_second_destination,
    discover_ingest_files,
    file_kind,
    filter_ingest_files,
    import_stem,
    ingest_card_folder,
    read_shot_meta,
    unknown_placeholders,
)
from i18n import translate_message as _msg

SETTINGS_PREFIX = "card_import/"
_NAMES_SHOWN = 8  # files named in the result itself; the rest is in its details

_PLACEHOLDERS = (
    ("Date", "{yyyy}-{mm}-{dd}"),
    ("Time", "{hh}{min}{ss}"),
    ("Original name", "{name}"),
    ("Camera", "{camera}"),
    ("Counter", "{seq}"),
)


def _get(settings, key: str, default):
    """A remembered choice; INI files give booleans and numbers back as text."""
    if settings is None:
        return default
    try:
        raw = settings.value(SETTINGS_PREFIX + key, default)
        if raw is None:
            return default
        if isinstance(default, bool):
            if isinstance(raw, str):
                return raw.strip().lower() in ("1", "true", "yes", "on")
            return bool(raw)
        return type(default)(raw)
    except Exception:
        return default


def _put(settings, key: str, value) -> None:
    if settings is None:
        return
    try:
        settings.setValue(SETTINGS_PREFIX + key, value)
    except Exception:
        pass


def _gb(size: int) -> str:
    return f"{size / 1024 ** 3:.1f}"


class _ScanSignals(QObject):
    done = pyqtSignal(int, object)
    progress = pyqtSignal(int, int, int)
    sample = pyqtSignal(str, object)


class _ImportThread(QThread):
    progressed = pyqtSignal(int, int, str)
    completed = pyqtSignal(object)
    short_of_space = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, parent, options: dict, cancel: threading.Event):
        super().__init__(parent)
        self._options = options
        self._cancel = cancel

    def run(self) -> None:
        o = self._options
        cancelled = self._cancel.is_set
        subfolder = "{date}" if o["dated"] else ""
        try:
            try:
                short = check_free_space(
                    o["files"],
                    o["destination"],
                    o["second_folder"],
                    subfolder_template=subfolder,
                    name_template=o["name_template"],
                    cancel_check=cancelled,
                )
            except IngestCancelled:
                self.completed.emit(IngestSummary(total_found=len(o["files"]), cancelled=True))
                return
            if short:
                self.short_of_space.emit(short)
                return
            self.completed.emit(
                ingest_card_folder(
                    o["source"],
                    o["destination"],
                    subfolder_template=subfolder,
                    verify_sha256=o["verify"],
                    skip_existing=True,
                    cancel_check=cancelled,
                    progress_cb=self.progressed.emit,
                    files=o["files"],
                    second_dst_root=o["second_folder"],
                    name_template=o["name_template"],
                    counter_start=o["first_number"],
                    match_content=True,
                    check_space=False,
                )
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class CardImportDialog(QDialog):
    """Options and progress of one import. ``summary`` holds the result."""

    def __init__(self, parent, source: str, destination: str, files, *, settings=None):
        super().__init__(parent)
        self._settings = settings
        self._source = source
        self._files = list(files)
        self._selected = list(files)
        self.summary: IngestSummary | None = None

        self._infos: dict = {}
        self._metas: dict = {}
        self._filter_gen = 0
        # One scan at a time: a superseded scan stops at its next cancel_check,
        # and pyexiv2 / _infos are not safe to share between threads.
        self._scan_lock = threading.Lock()
        self._signals = _ScanSignals(self)
        self._signals.progress.connect(self._on_filter_progress)
        self._signals.done.connect(self._on_filter_done)
        self._signals.sample.connect(self._on_sample)
        self._filtering = False
        self._cancel = threading.Event()
        self._worker: _ImportThread | None = None

        self.setWindowTitle(_msg("Ingest from Card (SHA-256 Verified)"))
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setStyleSheet(theme.form_dialog_stylesheet() + _extra_stylesheet())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)
        self._options_box = QWidget(self)
        options = QVBoxLayout(self._options_box)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(8)
        layout.addWidget(self._options_box)
        self._build_folders(options, destination)
        self._build_names(options)
        self._build_filters(options)
        self._build_progress(layout)

        self._load_settings()
        self._sync()
        self._load_sample()

    # -- building -----------------------------------------------------------

    def _button(self, text: str, name: str, slot, *, primary: bool = False) -> QPushButton:
        button = QPushButton(_msg(text), self)
        button.setAccessibleName(_msg(name))
        button.setMinimumHeight(36 if primary else 32)
        button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        button.setAutoDefault(primary)
        button.setStyleSheet(
            theme.form_primary_button_stylesheet() + f"QPushButton:focus {{ border: 1px solid {theme.INK}; }}"
            if primary
            else theme.form_secondary_button_stylesheet()
            + f"QPushButton:focus {{ border: 1px solid {theme.EMBER}; }}"
        )
        button.clicked.connect(slot)
        return button

    @staticmethod
    def _row(*widgets) -> QWidget:
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        for i, w in enumerate(widgets):
            row.addWidget(w, 1 if i == 0 else 0)
        return wrap

    def _build_folders(self, layout, destination: str) -> None:
        form = QFormLayout()
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        source = QLineEdit(self._source)
        source.setReadOnly(True)
        source.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        source.setAccessibleName(_msg("Source"))
        form.addRow(_msg("Source"), source)

        self.destination_edit = QLineEdit(destination)
        self.destination_edit.setAccessibleName(_msg("Destination"))
        self.destination_edit.editingFinished.connect(self._sync)
        self.destination_btn = self._button(
            "Browse…",
            "Choose the destination folder",
            lambda: self._browse(self.destination_edit, "Choose the destination folder"),
        )
        form.addRow(_msg("Destination"), self._row(self.destination_edit, self.destination_btn))
        layout.addLayout(form)

        self.second_cb = QCheckBox(_msg("Make a second copy in another folder"))
        self.second_cb.setToolTip(
            _msg("Both copies are written in one pass and checked separately.")
        )
        layout.addWidget(self.second_cb)
        self.second_edit = QLineEdit()
        self.second_edit.setPlaceholderText(_msg("Folder on a backup drive"))
        self.second_edit.setAccessibleName(_msg("Folder for the second copy"))
        self.second_edit.editingFinished.connect(self._sync)
        self.second_btn = self._button(
            "Browse…",
            "Folder for the second copy",
            lambda: self._browse(self.second_edit, "Folder for the second copy"),
        )
        self._second_row = self._row(self.second_edit, self.second_btn)
        layout.addWidget(self._second_row)
        self.second_cb.toggled.connect(self._on_second_toggled)

        self.dated_cb = QCheckBox(_msg("Organize into YYYY-MM-DD capture-date subfolders"))
        self.dated_cb.setChecked(True)
        layout.addWidget(self.dated_cb)
        self.verify_cb = QCheckBox(_msg("Verify every file with SHA-256 after copy"))
        self.verify_cb.setChecked(True)
        self._verify_wish = True
        layout.addWidget(self.verify_cb)

    def _build_names(self, layout) -> None:
        self.rename_cb = QCheckBox(_msg("Rename photos"))
        self.rename_cb.setToolTip(_msg("RAW, JPEG and XMP files of one photo keep the same name."))
        layout.addWidget(self.rename_cb)
        self.template_edit = QLineEdit(DEFAULT_IMPORT_TEMPLATE)
        self.template_edit.setMaxLength(100)
        self.template_edit.setAccessibleName(_msg("Name for the photos"))
        self.template_edit.setToolTip(
            "{name} {seq} {camera} {yyyy} {mm} {dd} {hh} {min} {ss} {rating} {label}"
        )
        self.insert_btn = self._button("Insert", "Insert", self._show_insert_menu)
        self.number_spin = QSpinBox()
        self.number_spin.setRange(1, 999999)
        self.number_spin.setAccessibleName(_msg("Counter starts at"))
        self.number_label = QLabel(_msg("Counter starts at"))
        self.number_label.setBuddy(self.number_spin)
        self.example_label = QLabel("")
        self.example_label.setTextFormat(Qt.TextFormat.PlainText)
        self.example_label.setWordWrap(True)
        self.example_label.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        self._names_box = QWidget()
        box = QVBoxLayout(self._names_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        box.addWidget(self._row(self.template_edit, self.insert_btn))
        box.addWidget(self._row(self.example_label, self.number_label, self.number_spin))
        layout.addWidget(self._names_box)
        self.rename_cb.toggled.connect(self._sync)
        self.template_edit.textChanged.connect(self._sync)
        self.number_spin.valueChanged.connect(self._sync)

        self.insert_menu = QMenu(self)
        for label, token in _PLACEHOLDERS:
            action = self.insert_menu.addAction(_msg(label))
            action.triggered.connect(lambda _c=False, t=token: self._insert(t))

    def _build_filters(self, layout) -> None:
        self._filter_box = QGroupBox(_msg("Only copy"))
        form = QFormLayout(self._filter_box)
        present: dict = {}
        for p in self._files:
            kind = file_kind(p)
            present[kind] = present.get(kind, 0) + 1
        kinds = QHBoxLayout()
        self.kind_cbs: dict = {}
        for kind, label in (
            (KIND_RAW, "RAW"),
            (KIND_JPEG, "JPEG"),
            (KIND_HEIF, "HEIF"),
            (KIND_OTHER, _msg("Other")),
        ):
            cb = QCheckBox(f"{label} ({present.get(kind, 0)})")
            cb.setChecked(True)
            cb.setEnabled(present.get(kind, 0) > 0)
            cb.toggled.connect(self._refilter)
            self.kind_cbs[kind] = cb
            kinds.addWidget(cb)
        kinds.addStretch(1)
        form.addRow(_msg("File types"), kinds)

        self.rating_combo = QComboBox()
        self.rating_combo.setAccessibleName(_msg("In-camera rating"))
        self.rating_combo.addItem(_msg("Any"), 0)
        for n in range(1, 6):
            self.rating_combo.addItem("★" * n + ("+" if n < 5 else ""), n)
        form.addRow(_msg("In-camera rating"), self.rating_combo)

        self.label_combo = QComboBox()
        self.label_combo.setAccessibleName(_msg("Color label"))
        self.label_combo.addItem(_msg("Any"), "")
        for label in ("Red", "Yellow", "Green", "Blue", "Purple"):
            self.label_combo.addItem(_msg(label), label)
        form.addRow(_msg("Color label"), self.label_combo)

        self.protected_cb = QCheckBox(_msg("Protected (locked) in camera only"))
        self.rejected_cb = QCheckBox(_msg("Skip rejected (−1)"))
        form.addRow(self.protected_cb)
        form.addRow(self.rejected_cb)
        self.match_label = QLabel()
        form.addRow(self.match_label)
        self._show_count()
        layout.addWidget(self._filter_box)
        self.protected_cb.toggled.connect(self._refilter)
        self.rejected_cb.toggled.connect(self._refilter)
        self.rating_combo.currentIndexChanged.connect(self._refilter)
        self.label_combo.currentIndexChanged.connect(self._refilter)

    def _build_progress(self, layout) -> None:
        self.progress = QProgressBar()
        self.progress.setAccessibleName(_msg("Import progress"))
        self.progress.setTextVisible(False)
        self.progress.setRange(0, max(1, len(self._files)))
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status_label = QLabel(_msg("Ready to ingest."))
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        self.cancel_btn = self._button("Cancel", "Cancel", self.reject)
        self.cancel_btn.setMinimumHeight(36)
        self.start_btn = self._button("Start Ingest", "Start Ingest", self._start, primary=True)
        self.start_btn.setDefault(True)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.start_btn)
        layout.addLayout(row)

    # -- remembered choices -------------------------------------------------

    def _load_settings(self) -> None:
        # Filters are not remembered: one left on would quietly skip photos.
        s = self._settings
        self.dated_cb.setChecked(_get(s, "dated", True))
        self._verify_wish = _get(s, "verify", True)
        self.verify_cb.setChecked(self._verify_wish)
        self.second_edit.setText(_get(s, "second_folder", ""))
        self.second_cb.setChecked(_get(s, "second", False))
        self.template_edit.setText(_get(s, "template", "") or DEFAULT_IMPORT_TEMPLATE)
        self.number_spin.setValue(_get(s, "first_number", 1))
        self.rename_cb.setChecked(_get(s, "rename", False))

    def _save_settings(self) -> None:
        s = self._settings
        _put(s, "source", self._source)
        _put(s, "destination", self.destination_edit.text().strip())
        _put(s, "dated", self.dated_cb.isChecked())
        _put(s, "verify", self._verify_wish if self.second_cb.isChecked() else self.verify_cb.isChecked())
        _put(s, "second", self.second_cb.isChecked())
        _put(s, "second_folder", self.second_edit.text().strip())
        _put(s, "rename", self.rename_cb.isChecked())
        _put(s, "template", self.template_edit.text().strip())
        _put(s, "first_number", self.number_spin.value())

    def values(self) -> dict:
        """The options as they will be used."""
        return {
            "source": self._source,
            "destination": self.destination_edit.text().strip(),
            "second_folder": self.second_edit.text().strip() if self.second_cb.isChecked() else "",
            "dated": self.dated_cb.isChecked(),
            "verify": self.verify_cb.isChecked(),
            "name_template": self.template_edit.text().strip() if self.rename_cb.isChecked() else "",
            "first_number": self.number_spin.value(),
            "filter": self._current_filter(),
            "files": list(self._selected),
        }

    # -- keeping the form up to date ----------------------------------------

    def _browse(self, edit: QLineEdit, title: str) -> None:
        chosen = QFileDialog.getExistingDirectory(self, _msg(title), edit.text().strip())
        if chosen:
            edit.setText(chosen)
            self._sync()

    def _show_insert_menu(self) -> None:
        self.insert_menu.popup(self.insert_btn.mapToGlobal(self.insert_btn.rect().bottomLeft()))

    def _insert(self, token: str) -> None:
        self.template_edit.insert(token)
        self.template_edit.setFocus()

    def _on_second_toggled(self, on: bool) -> None:
        # Two copies are only worth having if both are checked.
        if on:
            self._verify_wish = self.verify_cb.isChecked()
        self.verify_cb.setChecked(True if on else self._verify_wish)
        self.verify_cb.setEnabled(not on)
        self._sync()

    def _problem(self) -> str:
        """What keeps the import from starting, in English, or ''."""
        o = self.values()
        if not os.path.isabs(o["destination"]):
            return "Choose a destination folder."
        if self.second_cb.isChecked():
            if not o["second_folder"]:
                return "Choose a folder for the second copy."
            if not os.path.isabs(o["second_folder"]) or not os.path.isdir(o["second_folder"]):
                return "The second folder was not found. Connect the drive or choose another folder."
            try:
                check_second_destination(o["source"], o["destination"], o["second_folder"])
            except IngestDestinationError as exc:
                return str(exc)
        if self.rename_cb.isChecked():
            if not o["name_template"]:
                return "Enter a name for the photos."
            unknown = unknown_placeholders(o["name_template"])
            if unknown:
                return f"Unknown placeholder: {unknown[0]}"
        return ""

    def _sync(self, *_a) -> None:
        if self._worker is not None:
            return
        self._second_row.setEnabled(self.second_cb.isChecked())
        rename = self.rename_cb.isChecked()
        self._names_box.setEnabled(rename)
        self.number_spin.setEnabled(rename and "{seq}" in self.template_edit.text())
        self.number_label.setEnabled(self.number_spin.isEnabled())
        self.example_label.setText(_msg(f"Example: {self.example()}") if rename else "")
        self.status_label.setText(_msg(self._problem() or "Ready to ingest."))
        self._sync_start()

    def _sync_start(self) -> None:
        # Problems are looked at again on Start, as a drive may be plugged in
        # meanwhile; so they do not disable the button.
        self.start_btn.setEnabled(bool(self._selected) and not self._filtering and self._worker is None)

    def example(self) -> str:
        path = (self._selected or self._files)[0]
        stem = import_stem(
            self.template_edit.text(),
            path,
            seq=self.number_spin.value(),
            meta=self._metas.get(path, ShotMeta()),
        )
        return stem + os.path.splitext(path)[1]

    def _load_sample(self) -> None:
        path = (self._selected or self._files)[0]
        if path in self._metas:
            return

        def work():
            with self._scan_lock:
                meta = read_shot_meta(path)
            try:
                self._signals.sample.emit(path, meta)
            except RuntimeError:  # dialog closed meanwhile
                pass

        threading.Thread(target=work, daemon=True, name="IngestSample").start()

    def _on_sample(self, path: str, meta) -> None:
        self._metas[path] = meta
        if self.rename_cb.isChecked():
            self._sync()

    # -- filters ------------------------------------------------------------

    def _current_filter(self) -> IngestFilter:
        kinds = frozenset(k for k, cb in self.kind_cbs.items() if cb.isChecked() and cb.isEnabled())
        if len(kinds) == sum(1 for cb in self.kind_cbs.values() if cb.isEnabled()):
            kinds = frozenset()  # every type ticked: no type filter
        elif not kinds:
            # Every type unticked means copy nothing. An empty set means
            # "any type" to IngestFilter, so match a kind no file has.
            kinds = frozenset({"__none__"})
        label = str(self.label_combo.currentData() or "")
        return IngestFilter(
            min_rating=int(self.rating_combo.currentData() or 0),
            protected_only=self.protected_cb.isChecked(),
            labels=frozenset({label}) if label else frozenset(),
            kinds=kinds,
            skip_rejected=self.rejected_cb.isChecked(),
        )

    def _show_count(self) -> None:
        self.match_label.setText(
            _msg(f"{len(self._selected)} of {len(self._files)} photos will be copied")
        )

    def _refilter(self, *_a) -> None:
        self._filter_gen += 1
        gen = self._filter_gen
        flt = self._current_filter()
        self._filtering = True
        self._sync_start()
        if flt.needs_metadata():
            self.match_label.setText(_msg("Reading in-camera ratings / labels…"))

        def progress(i, n):
            try:
                self._signals.progress.emit(gen, i, n)
            except RuntimeError:  # dialog closed mid-scan
                pass

        def work():
            with self._scan_lock:
                if self._filter_gen != gen:
                    return
                found = filter_ingest_files(
                    self._files,
                    flt,
                    infos=self._infos,
                    cancel_check=lambda: self._filter_gen != gen,
                    progress_cb=progress,
                )
            if self._filter_gen != gen:
                return
            try:
                self._signals.done.emit(gen, found)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True, name="IngestFilter").start()

    def _on_filter_progress(self, gen: int, i: int, n: int) -> None:
        if gen == self._filter_gen and i < n:
            self.match_label.setText(_msg(f"Reading in-camera ratings / labels… {i}/{n}"))

    def _on_filter_done(self, gen: int, found) -> None:
        if gen != self._filter_gen:
            return
        self._filtering = False
        self._selected = list(found)
        self.progress.setRange(0, max(1, len(found)))
        self._show_count()
        self._sync()
        self._load_sample()

    # -- running ------------------------------------------------------------

    def _start(self) -> None:
        if self._worker is not None or self._filtering or not self._selected:
            return
        problem = self._problem()
        if problem:
            self.status_label.setText(_msg(problem))
            return
        self._save_settings()
        self._filter_gen += 1  # stop any metadata read still running
        self._options_box.setEnabled(False)
        self._cancel.clear()
        self._worker = _ImportThread(self, self.values(), self._cancel)
        self._worker.progressed.connect(self._on_progress)
        self._worker.completed.connect(self._on_completed)
        self._worker.short_of_space.connect(self._on_short)
        self._worker.failed.connect(self._on_failed)
        self._sync_start()
        self.status_label.setText(_msg("Checking free space…"))
        self.cancel_btn.setFocus()
        self._worker.start()

    def _on_progress(self, i: int, n: int, name: str) -> None:
        self.progress.setMaximum(max(1, n))
        self.progress.setValue(i)
        if not self._cancel.is_set():
            self.status_label.setText(f"[{i}/{n}] {name}")

    def _on_completed(self, summary) -> None:
        self._end_worker()
        self.summary = summary
        self.accept()

    def _on_short(self, shortages) -> None:
        self._back_to_options(
            "\n".join(
                _msg(f"Not enough free space in {s.folder}: {_gb(s.needed)} GB needed, {_gb(s.free)} GB free.")
                for s in shortages
            )
        )

    def _on_failed(self, reason: str) -> None:
        self._back_to_options(_msg(f"The import stopped: {reason}"))

    def _back_to_options(self, message: str) -> None:
        self._end_worker()
        if self._cancel.is_set():
            super().reject()
            return
        self._options_box.setEnabled(True)
        self._sync()
        self.progress.setValue(0)
        self.status_label.setText(message)

    def _end_worker(self) -> None:
        if self._worker is not None:
            self._worker.wait()
            self._worker = None

    def reject(self) -> None:  # Cancel, Esc and the window's own close button
        self._cancel.set()
        if self._worker is not None:  # it closes the dialog when it has stopped
            self.status_label.setText(_msg("Cancelling…"))
            return
        super().reject()

    def done(self, result: int) -> None:
        self._filter_gen += 1
        super().done(result)

    def folder_to_open(self) -> str:
        """Where the imported photos are, or '' if there are none."""
        s = self.summary
        if s is None or not (s.copied or s.skipped_existing):
            return ""
        folder = s.dest_folders[0] if len(s.dest_folders) == 1 else self.values()["destination"]
        return folder if os.path.isdir(folder) else ""


def _extra_stylesheet() -> str:
    return f"""
        QGroupBox {{
            color: {theme.INK};
            font-size: 13px;
            font-weight: 600;
            border: 1px solid {theme.LINE};
            border-radius: 6px;
            margin-top: 8px;
            padding-top: 12px;
        }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
        QLineEdit:disabled, QLabel:disabled, QSpinBox:disabled, QComboBox:disabled {{
            color: {theme.INK_FAINT};
        }}
        QCheckBox::indicator:focus {{ border: 1px solid {theme.INK}; }}
        QSpinBox {{
            background-color: {theme.RAISED};
            color: {theme.INK};
            border: 1px solid {theme.LINE};
            border-radius: 6px;
            padding: 4px 8px;
            min-width: 70px;
        }}
        QSpinBox:focus {{ border: 1px solid {theme.EMBER}; }}
        QMenu {{
            background-color: {theme.SURFACE};
            color: {theme.INK};
            border: 1px solid {theme.LINE};
            padding: 4px;
        }}
        QMenu::item {{ padding: 5px 16px; }}
        QMenu::item:selected {{ background-color: {theme.EMBER_DIM}; }}
        QProgressBar {{
            background-color: {theme.SURFACE};
            border: 1px solid {theme.LINE};
            border-radius: 3px;
            max-height: 6px;
        }}
        QProgressBar::chunk {{ background-color: {theme.EMBER}; border-radius: 3px; }}
    """


def summary_text(summary: IngestSummary, verified: bool = True) -> tuple:
    """(text, details, all good) for the message after an import."""
    parts = [_msg("Ingest cancelled")] if summary.cancelled else []
    details = []

    def count(result: IngestSummary) -> str:
        mb = result.verified_bytes / (1024.0 * 1024.0)
        how = f"({mb:.1f} MB verified)" if verified else f"({mb:.1f} MB, not verified)"
        return _msg(
            f"Copied: {result.copied} {how}\n"
            f"Skipped existing: {result.skipped_existing}\n"
            f"Failed: {result.failed}"
        )

    def missing(result: IngestSummary, title: str) -> None:
        if not result.missing:
            return
        lines = []
        for path, error in zip(result.missing, result.errors):
            name = os.path.basename(path)
            lines.append(f"{name}: {_msg(error[len(name) + 2:])}")
        shown = lines[:_NAMES_SHOWN]
        if len(lines) > len(shown):
            shown.append(_msg(f"…and {len(lines) - len(shown)} more"))
            details.append("\n".join([_msg(title), *lines]))
        parts.append("\n".join([_msg(title), *shown]))

    second = summary.second
    if second is None:
        parts.append(count(summary))
    else:
        parts.append(_msg("Destination") + "\n" + count(summary))
        parts.append(_msg("Second copy") + "\n" + count(second))
        parts.append(_msg(f"Two verified copies: {summary.verified_twice} of {summary.total_found} photos"))
    renamed = max(summary.renamed, second.renamed if second else 0)
    if renamed:
        parts.append(
            _msg(f"Renamed: {renamed} (a different photo with the same name was already there)")
        )
    missing(summary, "Not in the destination:")
    if second is not None:
        missing(second, "No second copy:")
    left = summary.total_found - summary.processed
    if summary.cancelled and left > 0:
        parts.append(_msg(f"Photos not copied because of the cancel: {left}"))
    good = not (summary.missing or (second is not None and second.missing))
    return "\n\n".join(parts), "\n\n".join(details), good


def show_summary(parent, summary: IngestSummary, verified: bool = True) -> None:
    text, details, good = summary_text(summary, verified)
    title = _msg("Card Ingest Complete")
    if good:
        QMessageBox.information(parent, title, text)
        return
    box = QMessageBox(QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.Ok, parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    if details:
        box.setDetailedText(details)
    box.exec()


def run_card_import(parent, settings=None) -> str:
    """Ask for the folders, import, show the result. Returns the folder to open or ''."""
    source = QFileDialog.getExistingDirectory(
        parent, _msg("Select Memory Card / Source Folder"), _get(settings, "source", "")
    )
    if not source:
        return ""
    QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
    try:
        files = discover_ingest_files(source)
    finally:
        QApplication.restoreOverrideCursor()
    if not files:
        QMessageBox.information(
            parent,
            _msg("Ingest from Card"),
            _msg("No supported photo files found in the selected folder."),
        )
        return ""
    destination = QFileDialog.getExistingDirectory(
        parent,
        _msg(f"Select Destination Folder ({len(files)} photos found)"),
        _get(settings, "destination", ""),
    )
    if not destination:
        return ""
    dialog = CardImportDialog(parent, source, destination, files, settings=settings)
    dialog.exec()
    folder = ""
    if dialog.summary is not None:
        show_summary(parent, dialog.summary, dialog.values()["verify"])
        folder = dialog.folder_to_open()
    dialog.deleteLater()
    return folder
