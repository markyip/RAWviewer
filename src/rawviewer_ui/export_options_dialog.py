"""Shared export options: filename template, watermark, GPS, queue destination."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from export_options import (
    DEFAULT_FILENAME_TEMPLATE,
    DEFAULT_QUALITY,
    DEFAULT_SIGNATURE_FONT,
    DEFAULT_WATERMARK_CORNER,
    MAX_EXPORT_EDGE,
    MAX_SIGNATURE_NAME,
    MAX_WATERMARK_REMARK,
    export_size,
    format_export_filename,
    list_signature_fonts,
    list_watermark_corners,
    normalize_signature_font_id,
    normalize_watermark_corner,
    queue_ai_export_availability,
    resize_from_prefs,
    template_context_for_path,
)
import theme
from i18n import translate_message as _msg


def _form_row_buttons(parent: QDialog, *, ok_text: str, cancel_text: str = "Cancel") -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(0, 8, 0, 0)
    row.setSpacing(8)
    row.addStretch(1)

    cancel_btn = QPushButton(cancel_text, parent)
    cancel_btn.setMinimumHeight(36)
    cancel_btn.setMinimumWidth(96)
    cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    cancel_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
    cancel_btn.clicked.connect(parent.reject)
    row.addWidget(cancel_btn)

    ok_btn = QPushButton(ok_text, parent)
    ok_btn.setMinimumHeight(36)
    ok_btn.setMinimumWidth(108)
    ok_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    ok_btn.setDefault(True)
    ok_btn.setStyleSheet(theme.form_primary_button_stylesheet())
    ok_btn.clicked.connect(parent.accept)
    row.addWidget(ok_btn)
    return row


class ExportOptionsForm(QWidget):
    def __init__(
        self,
        parent=None,
        *,
        show_format: bool = False,
        show_directory: bool = False,
        show_ai_upscale_strength: bool | None = None,
        export_format: str = "",
        photo_size: tuple | None = None,
    ):
        super().__init__(parent)
        self._format = export_format or "jpeg"
        self._photo_size = photo_size
        self._show_format = show_format
        self._show_directory = show_directory
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.template_edit = QLineEdit()
        self.template_edit.setPlaceholderText(DEFAULT_FILENAME_TEMPLATE)
        self.template_edit.setToolTip(
            _msg("{name} {ext} {seq} {yyyy} {mm} {dd} {hh} {min} {ss} {rating} {label}")
        )
        self.preview_label = QLabel("")
        self.preview_label.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        self.template_edit.textChanged.connect(self._refresh_preview)

        self.strip_gps = QCheckBox(_msg("Strip GPS from exported metadata"))
        self.strip_gps.setChecked(True)
        self.copy_metadata = QCheckBox(_msg("Copy camera metadata (EXIF)"))
        self.copy_metadata.setChecked(True)

        self.signature_name = QLineEdit()
        self.signature_name.setPlaceholderText(_msg("Your name"))
        self.signature_name.setMaxLength(MAX_SIGNATURE_NAME)
        self.signature_name.setToolTip(_msg("Leave empty for no signature. Can be used with a remark."))
        self.signature_font = QComboBox()
        for font_id, label in list_signature_fonts():
            self.signature_font.addItem(label, font_id)

        self.watermark_text = QLineEdit()
        self.watermark_text.setPlaceholderText(_msg("© your name  ·  proof"))
        self.watermark_text.setMaxLength(MAX_WATERMARK_REMARK)
        self.watermark_text.setToolTip(_msg("Optional one-line caption. Can be used with a signature."))

        self.watermark_corner = QComboBox()
        for corner_id, label in list_watermark_corners():
            self.watermark_corner.addItem(label, corner_id)
        br = self.watermark_corner.findData(DEFAULT_WATERMARK_CORNER)
        if br >= 0:
            self.watermark_corner.setCurrentIndex(br)
        self.watermark_corner.setToolTip(_msg("Signature and remark share this corner as one block."))

        layout.addRow("Filename", self.template_edit)
        layout.addRow("", self.preview_label)
        layout.addRow(self.copy_metadata)
        layout.addRow(self.strip_gps)
        layout.addRow("Signature", self.signature_name)
        layout.addRow("Font", self.signature_font)
        layout.addRow("Remark", self.watermark_text)
        layout.addRow("Position", self.watermark_corner)

        denoise_ready = False
        upscale_ready = False
        if show_format:
            self.format_combo = QComboBox()
            self.format_combo.addItem(_msg("JPEG"), "jpeg")
            self.format_combo.addItem(_msg("WebP"), "webp")
            self.format_combo.addItem(_msg("16-bit TIFF"), "tiff16")
            self.format_combo.currentIndexChanged.connect(self._refresh_preview)
            layout.addRow("Format", self.format_combo)
            denoise_ready, upscale_ready = queue_ai_export_availability()
            self.ai_denoise = QCheckBox(_msg("AI denoise (SCUNet) — this queue only"))
            self.ai_denoise.setToolTip(
                _msg("Uses SCUNet AI denoise instead of the sidecar Chroma NR method (configure in Settings → AI & Models).")
            )
            self.ai_upscale = QCheckBox(_msg("AI upscale 2× (Real-ESRGAN) — this queue only"))
            self.ai_upscale.setToolTip(_msg("Exports at double width and height."))
            self.ai_denoise.setEnabled(denoise_ready)
            self.ai_upscale.setEnabled(upscale_ready)
            if not denoise_ready:
                self.ai_denoise.setToolTip(_msg("AI denoise is unavailable (turned off in Settings)."))
            if not upscale_ready:
                self.ai_upscale.setToolTip(_msg("AI upscale is unavailable (turned off in Settings)."))
            if denoise_ready or upscale_ready:
                layout.addRow(self.ai_denoise)
                layout.addRow(self.ai_upscale)
        else:
            self.format_combo = None
            self.ai_denoise = None
            self.ai_upscale = None

        den_row = QHBoxLayout()
        den_row.setContentsMargins(0, 0, 0, 0)
        den_row.setSpacing(8)
        self.ai_denoise_amount = QSlider(Qt.Orientation.Horizontal)
        self.ai_denoise_amount.setRange(0, 100)
        self.ai_denoise_amount.setValue(100)
        self.ai_denoise_amount.setToolTip(
            _msg("Blend of the AI denoise result with the original (0 = original, 100 = full denoise).")
        )
        self.ai_denoise_amount_label = QLabel("100%")
        self.ai_denoise_amount_label.setFixedWidth(40)
        self.ai_denoise_amount_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.ai_denoise_amount.valueChanged.connect(
            lambda v: self.ai_denoise_amount_label.setText(f"{int(v)}%")
        )
        den_row.addWidget(self.ai_denoise_amount, 1)
        den_row.addWidget(self.ai_denoise_amount_label)
        self._denoise_amount_wrap = QWidget()
        self._denoise_amount_wrap.setLayout(den_row)
        _denoise_avail, _upscale_avail = queue_ai_export_availability()
        if self.ai_denoise is not None:
            self.ai_denoise.toggled.connect(
                lambda checked: self._denoise_amount_wrap.setEnabled(bool(checked))
            )
            self._denoise_amount_wrap.setEnabled(self.ai_denoise.isChecked())
            if denoise_ready:
                layout.addRow("AI denoise amount", self._denoise_amount_wrap)

        self._add_size_rows(layout)

        # User-facing AI Upscale strength slider (0% = plain Lanczos, 100% = full Real-ESRGAN).
        # Applies to both single-image Export and Export Queue whenever AI Upscale 2x is used.
        str_row = QHBoxLayout()
        str_row.setContentsMargins(0, 0, 0, 0)
        str_row.setSpacing(8)
        self.ai_upscale_strength = QSlider(Qt.Orientation.Horizontal)
        self.ai_upscale_strength.setRange(0, 100)
        self.ai_upscale_strength.setValue(100)
        self.ai_upscale_strength.setToolTip(
            _msg("Blend between natural Lanczos 2× (0%) and full Real-ESRGAN detail synthesis (100%). "
            "Try 50–75% on clean RAWs to avoid over-sharpening.")
        )
        self.ai_upscale_strength_label = QLabel("100%")
        self.ai_upscale_strength_label.setFixedWidth(40)
        self.ai_upscale_strength_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.ai_upscale_strength.valueChanged.connect(
            lambda v: self.ai_upscale_strength_label.setText(f"{int(v)}%")
        )
        str_row.addWidget(self.ai_upscale_strength, 1)
        str_row.addWidget(self.ai_upscale_strength_label)
        self._upscale_strength_wrap = QWidget()
        self._upscale_strength_wrap.setLayout(str_row)
        if self.ai_upscale is not None:
            self.ai_upscale.toggled.connect(
                lambda checked: self._upscale_strength_wrap.setEnabled(bool(checked))
            )
            self._upscale_strength_wrap.setEnabled(self.ai_upscale.isChecked())
        else:
            self._upscale_strength_wrap.setEnabled(
                bool(show_ai_upscale_strength) if show_ai_upscale_strength is not None else _upscale_avail
            )
        _show_strength_row = (
            bool(show_ai_upscale_strength)
            if show_ai_upscale_strength is not None
            else (_upscale_avail or (self.ai_upscale is not None and _denoise_avail))
        )
        if _show_strength_row:
            layout.addRow("AI upscale strength", self._upscale_strength_wrap)

        if show_directory:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            self.dir_edit = QLineEdit()
            browse = QPushButton(_msg("Browse…"))
            browse.setMinimumHeight(32)
            browse.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            browse.setStyleSheet(theme.form_secondary_button_stylesheet())
            browse.clicked.connect(self._browse_dir)
            row.addWidget(self.dir_edit, 1)
            row.addWidget(browse)
            wrap = QWidget()
            wrap.setLayout(row)
            layout.addRow("Folder", wrap)
        else:
            self.dir_edit = None

        self._sample_path = "DSC_0001.CR3"
        if self.format_combo is not None:
            self.format_combo.currentIndexChanged.connect(self._refresh_size_rows)
        self._refresh_preview()
        self._refresh_size_rows()

    def _add_size_rows(self, layout: QFormLayout) -> None:
        """Size, sharpening, quality, file size and pixel density."""

        def combo(name: str, items) -> QComboBox:
            box = QComboBox()
            for key, label in items:
                box.addItem(_msg(label), key)
            box.setAccessibleName(_msg(name))
            return box

        def spin(name: str, low, high, value, suffix: str = "", decimals: int = 0):
            box = QDoubleSpinBox() if decimals else QSpinBox()
            if decimals:
                box.setDecimals(decimals)
            box.setRange(low, high)
            box.setValue(value)
            box.setSuffix(suffix)
            box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            box.setAccessibleName(_msg(name))
            return box

        def side_by_side(*widgets) -> QWidget:
            wrap = QWidget()
            row = QHBoxLayout(wrap)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            for w in widgets:
                row.addWidget(w)
            row.addStretch(1)
            return wrap

        self.resize_mode = combo("Size", (
            ("", "Original size"), ("long", "Long edge"), ("short", "Short edge"),
            ("box", "Width and height"), ("percent", "Percent"), ("megapixels", "Megapixels"),
        ))
        self.resize_mode.setToolTip(_msg("Photos are only made smaller, never larger."))
        self.resize_edge = spin("Size in pixels", 16, MAX_EXPORT_EDGE, 2048, " px")
        self.resize_width = spin("Largest width", 16, MAX_EXPORT_EDGE, 1920, " px")
        self.resize_height = spin("Largest height", 16, MAX_EXPORT_EDGE, 1080, " px")
        self.resize_percent = spin("Percent", 1, 100, 50, " %")
        self.resize_megapixels = spin("Megapixels", 0.1, 500.0, 12.0, " MP", decimals=1)
        self._times = QLabel("×")
        self._size_row = side_by_side(
            self.resize_mode, self.resize_edge, self.resize_width, self._times,
            self.resize_height, self.resize_percent, self.resize_megapixels,
        )
        self.size_label = QLabel("")
        self.size_label.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")

        self.output_sharpen = combo("Sharpening", (
            ("auto", "Automatic"), ("off", "Off"), ("standard", "Standard"), ("strong", "Strong"),
        ))
        self.output_sharpen.setToolTip(_msg("Automatic sharpens a little when the photo is made smaller."))

        self._quality = dict(DEFAULT_QUALITY)
        self.quality = spin("Quality", 1, 100, self._quality["jpeg"])
        self.quality.setToolTip(_msg("Higher looks better and makes a larger file."))
        self.limit_file_size = QCheckBox(_msg("Keep the file under"))
        self.limit_file_size.setToolTip(_msg("Lowers the quality as far as needed."))
        self.file_limit = spin("Largest file size", 0.1, 9999.0, 5.0, decimals=1)
        self.file_limit_unit = combo("Unit", (("mb", "MB"), ("kb", "KB")))
        self.ppi = spin("Pixels per inch", 0, 9999, 0)
        self.ppi.setSpecialValueText(_msg("Not changed"))
        self.ppi.setToolTip(_msg("Print size written into the file. The pixels stay the same."))

        layout.addRow("Size", self._size_row)
        layout.addRow("", self.size_label)
        layout.addRow("Sharpening", side_by_side(self.output_sharpen))
        layout.addRow("Quality", side_by_side(self.quality))
        layout.addRow(self.limit_file_size, side_by_side(self.file_limit, self.file_limit_unit))
        layout.addRow("Pixels per inch", side_by_side(self.ppi))

        self.setStyleSheet(f"""
            QSpinBox, QDoubleSpinBox {{
                background-color: {theme.RAISED}; color: {theme.INK}; font-size: 13px;
                border: 1px solid {theme.LINE}; border-radius: 6px;
                padding: 4px 8px; min-width: 64px; min-height: 22px;
            }}
            QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {theme.EMBER}; }}
            QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLabel:disabled,
            QLineEdit:disabled {{ color: {theme.INK_FAINT}; }}
        """)
        self.resize_mode.currentIndexChanged.connect(self._refresh_size_rows)
        for box in (self.resize_edge, self.resize_width, self.resize_height,
                    self.resize_percent, self.resize_megapixels):
            box.valueChanged.connect(self._refresh_size_rows)
        self.quality.valueChanged.connect(self._remember_quality)
        self.limit_file_size.toggled.connect(self._refresh_size_rows)
        for box in self._size_row.findChildren(QWidget) + [
            self.output_sharpen, self.quality, self.file_limit, self.file_limit_unit, self.ppi
        ]:
            if isinstance(box, (QComboBox, QSpinBox, QDoubleSpinBox)):
                box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                box.installEventFilter(self)

    def full_width(self) -> int:
        """Width with the widest kind of size chosen."""
        shown = [self.resize_mode, self.resize_width, self._times, self.resize_height]
        for w in shown:
            w.ensurePolished()
        row = sum(w.sizeHint().width() for w in shown) + 8 * len(shown)
        now = max(self._size_row.sizeHint().width(), 0)
        return self.sizeHint().width() + max(0, row - now)

    def eventFilter(self, obj, event) -> bool:
        # Scrolling the dialog must not change the value under the pointer.
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def _export_format(self) -> str:
        if self.format_combo is not None:
            return str(self.format_combo.currentData() or "jpeg")
        return self._format

    def _remember_quality(self, value: int) -> None:
        fmt = self._export_format()
        if fmt in self._quality:
            self._quality[fmt] = int(value)

    def _size_values(self) -> dict:
        return {
            "resize_mode": str(self.resize_mode.currentData() or ""),
            "resize_edge": self.resize_edge.value(),
            "resize_width": self.resize_width.value(),
            "resize_height": self.resize_height.value(),
            "resize_percent": self.resize_percent.value(),
            "resize_megapixels": round(self.resize_megapixels.value(), 1),
        }

    def _refresh_size_rows(self, *_args) -> None:
        """Show what the chosen kind of size needs; switch off what the format lacks."""
        mode = str(self.resize_mode.currentData() or "")
        self.resize_edge.setVisible(mode in ("long", "short"))
        for w in (self.resize_width, self._times, self.resize_height):
            w.setVisible(mode == "box")
        self.resize_percent.setVisible(mode == "percent")
        self.resize_megapixels.setVisible(mode == "megapixels")

        fmt = self._export_format()
        baked = not fmt.startswith("dng")  # a linear DNG keeps its pixels
        lossy = fmt in self._quality
        for w in (self._size_row, self.output_sharpen, self.ppi, self.signature_name,
                  self.signature_font, self.watermark_text, self.watermark_corner):
            w.setEnabled(baked)
        for w in (self.quality, self.limit_file_size):
            w.setEnabled(lossy)
        for w in (self.file_limit, self.file_limit_unit):
            w.setEnabled(lossy and self.limit_file_size.isChecked())
        if lossy and self.quality.value() != self._quality[fmt]:
            self.quality.setValue(self._quality[fmt])

        text = ""
        if self._photo_size and baked:
            w, h = export_size(*self._photo_size, resize_from_prefs(self._size_values()))
            text = _msg(f"Result: {w} × {h} px")
        self.size_label.setText(text)
        self.size_label.setVisible(bool(text))

    def _browse_dir(self) -> None:
        if self.dir_edit is None:
            return
        start = self.dir_edit.text().strip() or ""
        chosen = QFileDialog.getExistingDirectory(self, "Export folder", start)
        if chosen:
            self.dir_edit.setText(chosen)

    def _refresh_preview(self) -> None:
        fmt = "jpeg"
        if self.format_combo is not None:
            fmt = str(self.format_combo.currentData() or "jpeg")
        ctx = template_context_for_path(self._sample_path, export_format=fmt, seq=1)
        name = format_export_filename(self.template_edit.text(), ctx)
        self.preview_label.setText(_msg(f"Example: {name}"))

    def set_values(self, prefs: dict) -> None:
        self.template_edit.setText(str(prefs.get("filename_template") or DEFAULT_FILENAME_TEMPLATE))
        self.strip_gps.setChecked(bool(prefs.get("strip_gps", True)))
        self.copy_metadata.setChecked(bool(prefs.get("copy_metadata", True)))
        self.watermark_text.setText(
            str(prefs.get("watermark_remark") or prefs.get("watermark_text") or "")
        )
        self.signature_name.setText(
            str(prefs.get("watermark_signature") or prefs.get("watermark_name") or "")
        )
        font_id = normalize_signature_font_id(
            str(prefs.get("watermark_font") or DEFAULT_SIGNATURE_FONT)
        )
        fidx = self.signature_font.findData(font_id)
        self.signature_font.setCurrentIndex(fidx if fidx >= 0 else 0)
        corner = normalize_watermark_corner(str(prefs.get("watermark_corner") or ""))
        cidx = self.watermark_corner.findData(corner)
        self.watermark_corner.setCurrentIndex(cidx if cidx >= 0 else 0)
        if self.format_combo is not None:
            fmt = str(prefs.get("queue_format") or "jpeg")
            idx = self.format_combo.findData(fmt)
            if idx >= 0:
                self.format_combo.setCurrentIndex(idx)
        if getattr(self, "ai_denoise", None) is not None:
            self.ai_denoise.setChecked(
                bool(prefs.get("queue_ai_denoise")) and self.ai_denoise.isEnabled()
            )
            self._denoise_amount_wrap.setEnabled(self.ai_denoise.isChecked())
        if getattr(self, "ai_denoise_amount", None) is not None:
            try:
                den_pct = max(0, min(100, int(round(float(prefs.get("ai_denoise_amount", 100))))))
            except Exception:
                den_pct = 100
            self.ai_denoise_amount.setValue(den_pct)
            self.ai_denoise_amount_label.setText(f"{den_pct}%")
        if getattr(self, "ai_upscale", None) is not None:
            self.ai_upscale.setChecked(
                bool(prefs.get("queue_ai_upscale")) and self.ai_upscale.isEnabled()
            )
            self._upscale_strength_wrap.setEnabled(self.ai_upscale.isChecked())
        if getattr(self, "ai_upscale_strength", None) is not None:
            try:
                pct = max(0, min(100, int(round(float(prefs.get("ai_upscale_strength", 100))))))
            except Exception:
                pct = 100
            self.ai_upscale_strength.setValue(pct)
            self.ai_upscale_strength_label.setText(f"{pct}%")
        if self.dir_edit is not None:
            self.dir_edit.setText(str(prefs.get("last_directory") or ""))
        self._quality = {
            fmt: int(prefs.get(f"{fmt}_quality") or q) for fmt, q in DEFAULT_QUALITY.items()
        }
        for key in ("resize_mode", "output_sharpen", "file_limit_unit"):
            box = getattr(self, key)
            box.setCurrentIndex(max(0, box.findData(str(prefs.get(key) or ""))))
        for key in ("resize_edge", "resize_width", "resize_height", "resize_percent",
                    "resize_megapixels", "file_limit", "ppi"):
            if prefs.get(key) is not None:
                getattr(self, key).setValue(prefs[key])
        self.limit_file_size.setChecked(bool(prefs.get("limit_file_size", False)))
        self._refresh_size_rows()

    def values(self) -> dict:
        fmt = "jpeg"
        if self.format_combo is not None:
            fmt = str(self.format_combo.currentData() or "jpeg")
        directory = ""
        if self.dir_edit is not None:
            directory = self.dir_edit.text().strip()
        remark = self.watermark_text.text().strip()[:MAX_WATERMARK_REMARK]
        name = self.signature_name.text().strip()[:MAX_SIGNATURE_NAME]
        font_id = normalize_signature_font_id(str(self.signature_font.currentData() or ""))
        corner = normalize_watermark_corner(str(self.watermark_corner.currentData() or ""))
        enabled = bool(remark or name)
        return {
            "filename_template": self.template_edit.text().strip() or DEFAULT_FILENAME_TEMPLATE,
            "strip_gps": self.strip_gps.isChecked(),
            "copy_metadata": self.copy_metadata.isChecked(),
            "watermark_kind": "on" if enabled else "off",
            "watermark_enabled": enabled,
            "watermark_text": remark,
            "watermark_signature": name,
            "watermark_name": name,
            "watermark_font": font_id,
            "watermark_corner": corner,
            "watermark_image": "",
            "queue_format": fmt,
            "queue_ai_denoise": bool(
                getattr(self, "ai_denoise", None) is not None
                and self.ai_denoise.isEnabled()
                and self.ai_denoise.isChecked()
            ),
            "queue_ai_upscale": bool(
                getattr(self, "ai_upscale", None) is not None
                and self.ai_upscale.isEnabled()
                and self.ai_upscale.isChecked()
            ),
            "ai_denoise_amount": int(
                self.ai_denoise_amount.value()
                if getattr(self, "ai_denoise_amount", None) is not None
                else 100
            ),
            "ai_upscale_strength": int(
                self.ai_upscale_strength.value()
                if getattr(self, "ai_upscale_strength", None) is not None
                else 100
            ),
            "last_directory": directory,
            **self._size_values(),
            "output_sharpen": str(self.output_sharpen.currentData() or "auto"),
            **{f"{fmt}_quality": q for fmt, q in self._quality.items()},
            "limit_file_size": self.limit_file_size.isChecked(),
            "file_limit": round(self.file_limit.value(), 1),
            "file_limit_unit": str(self.file_limit_unit.currentData() or "mb"),
            "ppi": self.ppi.value(),
        }


class ExportOptionsDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        prefs: dict | None = None,
        queue_mode: bool = False,
        count: int = 1,
        use_ai_upscale: bool = False,
        export_format: str = "",
        photo_size: tuple | None = None,
    ):
        """``export_format`` ("jpeg", "webp", "tiff16", "dng_linear") and the
        photo's ``photo_size`` after its edits are for a single export."""
        super().__init__(parent)
        if photo_size and use_ai_upscale:
            photo_size = tuple(2 * n for n in photo_size)
        self.setWindowTitle(_msg("Export queue" if queue_mode else "Export options"))
        self.setModal(True)
        self.setMinimumWidth(480)
        self.queue_mode = queue_mode
        self.setStyleSheet(theme.form_dialog_stylesheet())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)
        hint = QLabel(
            _msg(f"Export {count} photo{'s' if count != 1 else ''} with the same naming and metadata rules."
            if queue_mode
            else "These options apply to this export. GPS is stripped by default.")
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)
        self.form = ExportOptionsForm(
            self,
            show_format=queue_mode,
            show_directory=queue_mode,
            show_ai_upscale_strength=(None if queue_mode else bool(use_ai_upscale)),
            export_format=export_format,
            photo_size=photo_size,
        )
        if prefs:
            self.form.set_values(prefs)
        # Scrolls on a small screen; otherwise it is all in view.
        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setStyleSheet(f"""
            QScrollArea {{ background: transparent; }}
            QScrollBar:vertical {{ background: transparent; width: 10px; }}
            QScrollBar::handle:vertical {{
                background: {theme.LINE}; border-radius: 4px; min-height: 32px; margin: 1px;
            }}
            QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
        """)
        area.viewport().setAutoFillBackground(False)
        area.setWidget(self.form)
        self.form.setAutoFillBackground(False)
        layout.addWidget(area)
        self._area = area
        ok_text = "Start export" if queue_mode else "Export"
        layout.addLayout(_form_row_buttons(self, ok_text=ok_text))
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
        except Exception:
            pass

    def showEvent(self, event) -> None:
        # Measured here: fonts and styles are settled only now.
        for w in self.form.findChildren(QWidget):
            w.ensurePolished()
        self.form.layout().invalidate()
        screen = self.screen()
        room = (screen.availableGeometry().height() if screen is not None else 800) - 220
        wanted = self.form.sizeHint()
        self._area.setMinimumHeight(min(wanted.height() + 4, max(240, room)))
        self._area.setMinimumWidth(max(self.form.full_width(), self.form.minimumSizeHint().width()) + 14)
        self.layout().activate()
        self.resize(self.sizeHint())  # adjustSize() stops at two thirds of the screen
        super().showEvent(event)

    def values(self) -> dict:
        return self.form.values()
