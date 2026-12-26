"""Lightroom-style 'Select People / Face' portrait mask picker dialog.

Shows cropped thumbnails for every detected face (with Eyes Open / Blink status),
lets the user choose All People or specific face(s), check one or more facial
regions (Face Skin, Eyes, Eyebrows, Lips, Teeth, Full Face), and optionally apply
subtle portrait starter adjustments.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from face_analysis import FACE_MASK_PARTS, FaceAnalysis
import theme
from i18n import translate_message as _msg


def _face_crop_pixmap(rgb_u8: np.ndarray, bbox: Tuple[float, float, float, float], size: int = 72) -> QPixmap:
    h, w = rgb_u8.shape[:2]
    bx, by, bw, bh = bbox
    pad = 0.25
    x0 = max(0, int(round((bx - bw * pad) * w)))
    x1 = min(w, int(round((bx + bw * (1.0 + pad)) * w)))
    y0 = max(0, int(round((by - bh * pad) * h)))
    y1 = min(h, int(round((by + bh * (1.0 + pad)) * h)))
    if x1 <= x0 or y1 <= y0:
        return QPixmap()
    crop = np.ascontiguousarray(rgb_u8[y0:y1, x0:x1])
    qimg = QImage(
        crop.data, crop.shape[1], crop.shape[0], crop.strides[0], QImage.Format.Format_RGB888
    ).copy()
    return QPixmap.fromImage(qimg).scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )


class FaceMaskPickerDialog(QDialog):
    """Choose person(s) and anatomical portrait regions to create editable masks."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(
        self,
        rgb: np.ndarray,
        faces: Sequence[FaceAnalysis],
        parent: Optional[QWidget] = None,
        *,
        single_part_only: bool = False,
        extra_parts: Sequence[Tuple[str, str, str]] = (),
    ) -> None:
        super().__init__(parent)
        self._faces = list(faces)
        self._single_part_only = bool(single_part_only)
        self._selected_indices: Optional[List[int]] = None
        self._selected_parts: List[str] = []
        self._apply_starter: bool = False

        arr = np.asarray(rgb)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 1.0
            arr = np.clip(arr * (255.0 if mx <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        rgb_u8 = np.ascontiguousarray(arr[:, :, :3])

        self.setWindowTitle(_msg("Face / Portrait Masks"))
        self.setModal(True)
        self.setMinimumSize(460, 420)
        self.setStyleSheet(theme.form_dialog_stylesheet())

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # ---- Header ----
        n_faces = len(self._faces)
        n_blinks = sum(1 for f in self._faces if f.is_blinking)
        hdr_txt = f"Detected {n_faces} face{'s' if n_faces != 1 else ''}"
        if n_blinks:
            hdr_txt += f" ({n_blinks} blink{'s' if n_blinks != 1 else ''} detected)"
        hdr = QLabel(_msg(hdr_txt), self)
        hdr.setStyleSheet(f"font-weight: 600; font-size: 13px; color: {theme.INK};")
        root.addWidget(hdr)

        # ---- Face cards strip ----
        strip_scroll = QScrollArea(self)
        strip_scroll.setWidgetResizable(True)
        strip_scroll.setFixedHeight(132)
        strip_scroll.setFrameShape(QFrame.Shape.NoFrame)
        strip_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        strip_inner = QWidget(strip_scroll)
        strip_inner.setObjectName("faceStrip")
        strip_inner.setStyleSheet("#faceStrip { background: transparent; }")
        strip_row = QHBoxLayout(strip_inner)
        strip_row.setContentsMargins(2, 2, 2, 2)
        strip_row.setSpacing(8)

        self._face_checks: Dict[int, QCheckBox] = {}
        for face in self._faces:
            card = QFrame(strip_inner)
            card.setStyleSheet(
                f"QFrame {{ background-color: {theme.RAISED}; border: 1px solid {theme.LINE}; border-radius: 6px; }}"
            )
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(6, 6, 6, 6)
            c_lay.setSpacing(4)
            c_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

            thumb = QLabel(card)
            thumb.setFixedSize(64, 64)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("border: none;")
            pm = _face_crop_pixmap(rgb_u8, face.bbox, size=64)
            if not pm.isNull():
                thumb.setPixmap(pm)
            c_lay.addWidget(thumb)

            cb = QCheckBox(_msg(f"Face {face.index}"), card)
            cb.setChecked(True)
            cb.setStyleSheet("border: none;")
            c_lay.addWidget(cb)
            self._face_checks[face.index] = cb

            status_lbl = QLabel(
                _msg("Blink" if face.is_blinking else "Eyes open"), card
            )
            status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            st_col = theme.EMBER if face.is_blinking else theme.INK_MUTED
            status_lbl.setStyleSheet(f"font-size: 10px; color: {st_col}; border: none;")
            c_lay.addWidget(status_lbl)

            strip_row.addWidget(card)
        strip_row.addStretch(1)
        strip_scroll.setWidget(strip_inner)
        root.addWidget(strip_scroll)

        # ---- Portrait regions ----
        parts_hdr = QLabel(
            _msg("Select facial region to mask:" if self._single_part_only else "Select facial regions to create masks for:"),
            self,
        )
        parts_hdr.setStyleSheet(f"font-weight: 600; color: {theme.INK};")
        root.addWidget(parts_hdr)

        parts_card = QFrame(self)
        parts_card.setStyleSheet(
            f"QFrame {{ background-color: {theme.RAISED}; border: 1px solid {theme.LINE}; border-radius: 6px; }}"
        )
        p_lay = QVBoxLayout(parts_card)
        p_lay.setContentsMargins(10, 8, 10, 8)
        p_lay.setSpacing(2)

        self._part_checks: Dict[str, QCheckBox] = {}
        for key, label, desc in (*FACE_MASK_PARTS, *extra_parts):
            # "&&": a single one marks a shortcut key and is not drawn.
            text = f"{_msg(label)} — {_msg(desc)}".replace("&", "&&")
            cb = QCheckBox(text, parts_card)
            cb.setMinimumHeight(24)
            cb.setChecked(key == "face_skin")
            cb.setStyleSheet("border: none;")
            if self._single_part_only:
                cb.toggled.connect(lambda on, k=key: self._enforce_single_part(k, on))
            p_lay.addWidget(cb)
            self._part_checks[key] = cb
        root.addWidget(parts_card)

        self.starter_cb = QCheckBox(
            _msg("Apply subtle portrait starter adjustments (skin smoothing / eye pop / teeth whiten)"),
            self,
        )
        self.starter_cb.setChecked(False)
        if not self._single_part_only:
            root.addWidget(self.starter_cb)
        else:
            self.starter_cb.hide()

        root.addStretch(1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(_msg("Cancel"), self)
        cancel_btn.setFixedHeight(30)
        cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)

        ok_btn = QPushButton(_msg("Create Mask(s)"), self)
        ok_btn.setFixedHeight(30)
        ok_btn.setDefault(True)
        ok_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        ok_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        ok_btn.clicked.connect(self._on_accept)
        btns.addWidget(ok_btn)
        root.addLayout(btns)

    def _enforce_single_part(self, key: str, checked: bool) -> None:
        if not checked:
            return
        for k, cb in self._part_checks.items():
            if k != key and cb.isChecked():
                old = cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(old)

    def _on_accept(self) -> None:
        chosen_faces = [idx for idx, cb in self._face_checks.items() if cb.isChecked()]
        if not chosen_faces:
            QMessageBox.warning(self, _msg("No Face Selected"), _msg("Select at least one face."))
            return
        chosen_parts = [k for k, cb in self._part_checks.items() if cb.isChecked()]
        if not chosen_parts:
            QMessageBox.warning(self, _msg("No Region Selected"), _msg("Select at least one facial region."))
            return
        self._selected_indices = chosen_faces
        self._selected_parts = chosen_parts
        self._apply_starter = bool(self.starter_cb.isChecked())
        self.accept()

    def selection(self) -> Tuple[List[int], List[str], bool]:
        return list(self._selected_indices or []), list(self._selected_parts), self._apply_starter
