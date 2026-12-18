"""Interactive pure-Qt GPS slippy-map overlay & expandable Album Map dialog.

Zero Chromium / QtWebEngine required:
- 60 fps smooth drag-pan and cursor-anchored wheel zoom with async tile pyramid
- Multi-style basemap switcher (Map / Dark / Satellite / Terrain)
- Dynamic LocateIt-style GPS cluster pins with count badges
- Hover thumbnail strip (reads RAWviewer's cached thumbnails directly)
- Expandable full-window Album Map dialog sharing the same tile cache
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

from PyQt6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QDesktopServices,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt6.sip import isdeleted as _sip_isdeleted
except Exception:  # pragma: no cover - sip always ships with PyQt6
    def _sip_isdeleted(_obj) -> bool:
        return False

import metadata_backend
from location_map_engine import (
    AsyncTileStore,
    DEFAULT_TILE_STYLE,
    DEFAULT_ZOOM,
    GpsPhotoPoint,
    MAX_ZOOM,
    MIN_ZOOM,
    MapCluster,
    SlippyMapViewport,
    TILE_STYLES,
    TILE_STYLE_ORDER,
    WIDGET_H,
    WIDGET_W,
    cluster_points_for_viewport,
    default_map_cache_dir,
    draw_cluster_pin,
    hit_test_cluster,
    paint_slippy_tiles,
    probe_map_tiles_online,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EXIF GPS extraction helpers
# ---------------------------------------------------------------------------


def _tag_text(tags: dict, *keys: str) -> str:
    for key in keys:
        tag = tags.get(key)
        if tag is None:
            continue
        val = getattr(tag, "values", tag)
        if isinstance(val, (list, tuple)) and val:
            val = val[0]
        s = str(val).strip()
        if s:
            return s
    return ""


def _ratio_to_float(v: any) -> Optional[float]:
    try:
        if hasattr(v, "num") and hasattr(v, "den"):
            den = float(v.den) if float(v.den) != 0 else 1.0
            return float(v.num) / den
        if isinstance(v, str) and "/" in v:
            num, den = v.split("/", 1)
            d = float(den) if float(den) != 0 else 1.0
            return float(num) / d
        return float(v)
    except Exception:
        return None


def gps_to_decimal(gps_vals: any, ref: str) -> Optional[float]:
    try:
        vals = getattr(gps_vals, "values", gps_vals)
        if isinstance(vals, str):
            import re

            parts = re.split(r"[\s,]+", vals.strip())
            if len(parts) >= 3:
                parsed = []
                for p in parts:
                    if "/" in p:
                        num, den = p.split("/", 1)
                        parsed.append(float(num) / (float(den) if float(den) != 0 else 1.0))
                    else:
                        parsed.append(float(p))
                vals = parsed
        if not vals or not isinstance(vals, (list, tuple)) or len(vals) < 3:
            return None
        d = _ratio_to_float(vals[0])
        m = _ratio_to_float(vals[1])
        s = _ratio_to_float(vals[2])
        if d is None or m is None or s is None:
            return None
        dec = float(d) + float(m) / 60.0 + float(s) / 3600.0
        ref_str = str(ref or "").strip().upper()
        if ref_str in ("S", "W"):
            dec = -dec
        return dec
    except Exception:
        return None


def extract_gps_coordinates(file_path: str) -> Optional[tuple[float, float]]:
    try:
        tags = metadata_backend.process_file_from_path(
            file_path,
            details=False,
            stop_tag="GPS GPSLongitudeRef",
        )
    except Exception:
        return None
    lat = tags.get("GPS GPSLatitude") or tags.get("EXIF GPSLatitude") or tags.get("GPSLatitude")
    lon = tags.get("GPS GPSLongitude") or tags.get("EXIF GPSLongitude") or tags.get("GPSLongitude")
    if not lat or not lon:
        return None
    lat_ref = _tag_text(tags, "GPS GPSLatitudeRef", "EXIF GPSLatitudeRef", "GPSLatitudeRef")
    lon_ref = _tag_text(tags, "GPS GPSLongitudeRef", "EXIF GPSLongitudeRef", "GPSLongitudeRef")
    lat_dec = gps_to_decimal(lat, lat_ref)
    lon_dec = gps_to_decimal(lon, lon_ref)
    if lat_dec is None or lon_dec is None:
        return None
    if abs(lat_dec) <= 0.001 and abs(lon_dec) <= 0.001:
        return None
    return lat_dec, lon_dec


def _format_coords_short(lat: float, lon: float) -> str:
    lat_dir = "N" if lat >= 0 else "S"
    lon_dir = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f}° {lat_dir}, {abs(lon):.4f}° {lon_dir}"


# ---------------------------------------------------------------------------
# Background workers (GPS extraction + online tile probe)
# ---------------------------------------------------------------------------


class _GpsLoadSignals(QObject):
    finished = pyqtSignal(object, object, str)  # (lat, lon)|None, list[GpsPhotoPoint], error


class _GpsLoadWorker(QRunnable):
    """Background worker extracting current photo GPS + optional album GPS points."""

    def __init__(
        self,
        current_path: str,
        album_gps_provider: Optional[Callable[[], list[GpsPhotoPoint]]],
        signals: _GpsLoadSignals,
    ) -> None:
        super().__init__()
        self._current_path = current_path
        self._album_gps_provider = album_gps_provider
        self.signals = signals
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._cancelled:
                return
            coords = extract_gps_coordinates(self._current_path)
            if coords is None:
                if not self._cancelled:
                    self.signals.finished.emit(None, [], "no_gps")
                return
            if self._cancelled:
                return

            lat, lon = coords
            points: list[GpsPhotoPoint] = []
            cur_norm = os.path.normcase(os.path.abspath(self._current_path))
            if self._album_gps_provider is not None:
                try:
                    raw_pts = self._album_gps_provider() or []
                    for pt in raw_pts:
                        if self._cancelled:
                            return
                        p_norm = os.path.normcase(os.path.abspath(pt.path))
                        if p_norm == cur_norm:
                            continue
                        points.append(
                            GpsPhotoPoint(
                                path=pt.path,
                                lat=float(pt.lat),
                                lon=float(pt.lon),
                                name=pt.name or os.path.basename(pt.path),
                                is_current=False,
                            )
                        )
                except Exception as exc:
                    logger.debug("Album GPS provider failed: %s", exc)

            points.insert(
                0,
                GpsPhotoPoint(
                    path=self._current_path,
                    lat=lat,
                    lon=lon,
                    name=os.path.basename(self._current_path),
                    is_current=True,
                ),
            )
            if not self._cancelled:
                self.signals.finished.emit((lat, lon), points, "")
        except Exception as exc:
            if not self._cancelled:
                logger.warning("GPS map load worker failed: %s", exc, exc_info=True)
                self.signals.finished.emit(None, [], str(exc))


class ProbeSignals(QObject):
    result = pyqtSignal(bool)


class _Probe(QRunnable):
    """Background probe to check if map tiles are reachable online."""

    def __init__(self, signals: ProbeSignals):
        super().__init__()
        self.signals = signals
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        if self._cancelled:
            return
        res = probe_map_tiles_online()
        if not self._cancelled:
            self.signals.result.emit(res)


# ---------------------------------------------------------------------------
# Hover thumbnail popup (LocateIt-style cluster preview strip)
# ---------------------------------------------------------------------------


class ClusterHoverPopup(QFrame):
    """Floating LocateIt-style thumbnail strip shown when hovering a cluster pin."""

    photo_clicked = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet(
            """
            ClusterHoverPopup {
                background-color: rgba(18, 20, 24, 240);
                border: 1px solid rgba(255, 255, 255, 42);
                border-radius: 6px;
            }
            QLabel#hover_title {
                color: #ECECEC;
                font-size: 11px;
                font-weight: 600;
                background: transparent;
                border: none;
            }
            QLabel#hover_more {
                color: #B4B8C0;
                font-size: 10px;
                background: transparent;
                border: none;
            }
            QPushButton.thumb_btn {
                background-color: rgba(34, 38, 46, 220);
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 4px;
                padding: 2px;
                color: #D8DCE2;
                font-size: 9px;
            }
            QPushButton.thumb_btn:hover {
                border: 1px solid #d9691e;
                background-color: rgba(52, 42, 34, 235);
            }
            """
        )
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(8, 6, 8, 8)
        self._layout.setSpacing(6)

        self._title = QLabel(self)
        self._title.setObjectName("hover_title")
        self._layout.addWidget(self._title)

        self._grid_host = QWidget(self)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(5)
        self._layout.addWidget(self._grid_host)

        self._more_lbl = QLabel(self)
        self._more_lbl.setObjectName("hover_more")
        self._more_lbl.hide()
        self._layout.addWidget(self._more_lbl)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(260)
        self._hide_timer.timeout.connect(self.hide)
        self._cluster_id: Optional[int] = None

    def schedule_hide(self) -> None:
        self._hide_timer.start()

    def cancel_hide(self) -> None:
        self._hide_timer.stop()

    def enterEvent(self, event) -> None:
        self.cancel_hide()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.schedule_hide()
        super().leaveEvent(event)

    def show_for_cluster(
        self,
        cluster: MapCluster,
        global_pos: QPoint,
        thumbnail_provider: Optional[Callable[[str, int], Optional[QPixmap]]] = None,
        *,
        max_thumbs: int = 6,
    ) -> None:
        self.cancel_hide()
        if self._cluster_id != cluster.cluster_id or not self.isVisible():
            self._cluster_id = cluster.cluster_id
            # Clear previous grid buttons
            while self._grid.count():
                item = self._grid.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

            noun = "photo" if cluster.count == 1 else "photos"
            self._title.setText(
                f"{cluster.count} {noun} · {_format_coords_short(cluster.lat, cluster.lon)}"
            )

            members = cluster.members[:max_thumbs]
            cols = min(3, max(1, len(members)))
            for idx, m in enumerate(members):
                btn = QPushButton(self._grid_host)
                btn.setProperty("class", "thumb_btn")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(m.name)
                pm: Optional[QPixmap] = None
                if thumbnail_provider is not None:
                    try:
                        pm = thumbnail_provider(m.path, 64)
                    except Exception:
                        pm = None
                if pm is not None and not pm.isNull():
                    scaled = pm.scaled(
                        60,
                        46,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    btn.setIconSize(QSize(60, 46))
                    from PyQt6.QtGui import QIcon

                    btn.setIcon(QIcon(scaled))
                    btn.setFixedSize(66, 52)
                else:
                    short = m.name if len(m.name) <= 13 else (m.name[:11] + "…")
                    btn.setText(short)
                    btn.setFixedSize(86, 28)
                path = m.path
                btn.clicked.connect(lambda _chk=False, p=path: self._on_thumb_click(p))
                self._grid.addWidget(btn, idx // cols, idx % cols)

            extra = cluster.count - len(members)
            if extra > 0:
                self._more_lbl.setText(f"+{extra} more — click pin to zoom in")
                self._more_lbl.show()
            else:
                self._more_lbl.hide()

            self.adjustSize()

        # Keep popup on-screen
        x = global_pos.x() + 14
        y = global_pos.y() + 14
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            if x + self.width() > avail.right() - 8:
                x = global_pos.x() - self.width() - 14
            if y + self.height() > avail.bottom() - 8:
                y = global_pos.y() - self.height() - 14
            x = max(avail.left() + 8, x)
            y = max(avail.top() + 8, y)
        self.move(x, y)
        self.show()
        self.raise_()

    def _on_thumb_click(self, path: str) -> None:
        self.hide()
        self.photo_clicked.emit(path)


# ---------------------------------------------------------------------------
# Interactive Pure-Qt Slippy Map Canvas (shared by mini-card and full dialog)
# ---------------------------------------------------------------------------


class _SlippyMapCanvas(QWidget):
    """Interactive 60 fps pure-Qt slippy-tile canvas with pan, zoom, and clusters."""

    photo_selected = pyqtSignal(str)
    cluster_clicked = pyqtSignal(object)  # MapCluster
    viewport_changed = pyqtSignal(float, float, float)  # center_lat, center_lon, zoom

    def __init__(
        self,
        tile_store: AsyncTileStore,
        parent: Optional[QWidget] = None,
        *,
        rounded_radius: float = 4.0,
        cluster_radius_px: float = 34.0,
        show_zoom_buttons: bool = True,
    ) -> None:
        super().__init__(parent)
        self._store = tile_store
        self._viewport = SlippyMapViewport(0.0, 0.0, float(DEFAULT_ZOOM))
        self._style_key: str = DEFAULT_TILE_STYLE
        self._points: list[GpsPhotoPoint] = []
        self._clusters: list[MapCluster] = []
        self._hovered_cluster_id: Optional[int] = None
        self._selected_cluster_id: Optional[int] = None
        self._rounded_radius = float(rounded_radius)
        self._cluster_radius_px = float(cluster_radius_px)
        self._loading: bool = False
        self._has_location: bool = False
        self._panning: bool = False
        self._pan_moved: bool = False
        self._pan_last_pos: Optional[QPointF] = None
        self._thumbnail_provider: Optional[Callable[[str, int], Optional[QPixmap]]] = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))

        self._hover_popup = ClusterHoverPopup(self)
        self._hover_popup.photo_clicked.connect(self.photo_selected.emit)

        self._store.tile_ready.connect(self._on_tile_ready)

        # Optional floating + / - zoom buttons (bottom-right)
        self._zoom_in_btn: Optional[QPushButton] = None
        self._zoom_out_btn: Optional[QPushButton] = None
        if show_zoom_buttons:
            btn_style = """
                QPushButton {
                    background-color: rgba(18, 20, 24, 210);
                    color: #ECECEC;
                    border: 1px solid rgba(255, 255, 255, 42);
                    border-radius: 4px;
                    font-size: 13px;
                    font-weight: 700;
                    padding: 0px;
                }
                QPushButton:hover {
                    background-color: rgba(42, 46, 56, 235);
                    border-color: rgba(217, 105, 30, 190);
                }
            """
            self._zoom_in_btn = QPushButton("+", self)
            self._zoom_in_btn.setFixedSize(22, 22)
            self._zoom_in_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._zoom_in_btn.setToolTip("Zoom in")
            self._zoom_in_btn.setStyleSheet(btn_style)
            self._zoom_in_btn.clicked.connect(lambda: self.zoom_by(+1.0))

            self._zoom_out_btn = QPushButton("−", self)
            self._zoom_out_btn.setFixedSize(22, 22)
            self._zoom_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._zoom_out_btn.setToolTip("Zoom out")
            self._zoom_out_btn.setStyleSheet(btn_style)
            self._zoom_out_btn.clicked.connect(lambda: self.zoom_by(-1.0))

    @property
    def viewport(self) -> SlippyMapViewport:
        return self._viewport

    @property
    def style_key(self) -> str:
        return self._style_key

    @property
    def clusters(self) -> list[MapCluster]:
        return list(self._clusters)

    def set_thumbnail_provider(
        self, provider: Optional[Callable[[str, int], Optional[QPixmap]]]
    ) -> None:
        self._thumbnail_provider = provider

    def set_loading(self, loading: bool) -> None:
        self._loading = loading
        self.update()

    def set_style(self, style_key: str) -> None:
        if style_key not in TILE_STYLES:
            return
        self._style_key = style_key
        self._viewport.set_max_zoom(float(TILE_STYLES[style_key].max_zoom))
        self.update()

    def cycle_style(self) -> str:
        idx = TILE_STYLE_ORDER.index(self._style_key) if self._style_key in TILE_STYLE_ORDER else 0
        nxt = TILE_STYLE_ORDER[(idx + 1) % len(TILE_STYLE_ORDER)]
        self.set_style(nxt)
        return nxt

    def set_points(
        self,
        points: Sequence[GpsPhotoPoint],
        *,
        center_on: Optional[tuple[float, float]] = None,
        zoom: Optional[float] = None,
        fit_all: bool = False,
    ) -> None:
        self._points = list(points)
        self._has_location = bool(self._points or center_on is not None)
        self._hovered_cluster_id = None
        self._selected_cluster_id = None
        self._hover_popup.hide()

        if fit_all and self._points:
            self._viewport.fit_bounds(
                [(p.lat, p.lon) for p in self._points],
                max(100.0, float(self.width())),
                max(100.0, float(self.height())),
                padding_px=44.0,
                max_zoom=min(16.0, self._viewport.max_zoom),
            )
        elif center_on is not None:
            self._viewport.set_center(center_on[0], center_on[1], zoom)
        elif self._points:
            self._viewport.set_center(self._points[0].lat, self._points[0].lon, zoom)

        self._rebuild_clusters()
        self.update()
        self.viewport_changed.emit(
            self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
        )

    def clear_map(self) -> None:
        self._points = []
        self._clusters = []
        self._has_location = False
        self._loading = False
        self._hovered_cluster_id = None
        self._selected_cluster_id = None
        self._hover_popup.hide()
        self.update()

    def fit_all_points(self) -> None:
        if not self._points:
            return
        self._viewport.fit_bounds(
            [(p.lat, p.lon) for p in self._points],
            max(100.0, float(self.width())),
            max(100.0, float(self.height())),
            padding_px=40.0,
            max_zoom=min(16.0, self._viewport.max_zoom),
        )
        self._rebuild_clusters()
        self.update()
        self.viewport_changed.emit(
            self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
        )

    def center_on_current(self, zoom: Optional[float] = float(DEFAULT_ZOOM)) -> None:
        cur = next((p for p in self._points if p.is_current), None)
        if cur is None and self._points:
            cur = self._points[0]
        if cur is None:
            return
        self._viewport.set_center(cur.lat, cur.lon, zoom)
        self._rebuild_clusters()
        self.update()
        self.viewport_changed.emit(
            self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
        )

    def zoom_by(self, delta: float, anchor: Optional[QPointF] = None) -> None:
        if not self._has_location:
            return
        ax = anchor.x() if anchor is not None else self.width() * 0.5
        ay = anchor.y() if anchor is not None else self.height() * 0.5
        if self._viewport.zoom_at_screen_point(delta, ax, ay, self.width(), self.height()):
            self._hover_popup.hide()
            self._rebuild_clusters()
            self.update()
            self.viewport_changed.emit(
                self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
            )

    def _rebuild_clusters(self) -> None:
        self._clusters = cluster_points_for_viewport(
            self._points,
            self._viewport,
            float(self.width()),
            float(self.height()),
            radius_px=self._cluster_radius_px,
        )

    def _on_tile_ready(self, style: str, _z: int, _x: int, _y: int) -> None:
        if style == self._style_key and self.isVisible():
            self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_zoom_buttons()
        if self._has_location:
            self._rebuild_clusters()

    def _position_zoom_buttons(self) -> None:
        if self._zoom_in_btn is None or self._zoom_out_btn is None:
            return
        margin = 8
        bx = max(margin, self.width() - self._zoom_in_btn.width() - margin)
        by_out = max(margin, self.height() - self._zoom_out_btn.height() - margin)
        by_in = max(margin, by_out - self._zoom_in_btn.height() - 4)
        self._zoom_in_btn.move(bx, by_in)
        self._zoom_out_btn.move(bx, by_out)
        self._zoom_in_btn.raise_()
        self._zoom_out_btn.raise_()

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._rounded_radius > 0:
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), self._rounded_radius, self._rounded_radius)
            p.setClipPath(path)

        w = float(self.width())
        h = float(self.height())

        if not self._has_location:
            p.fillRect(self.rect(), QColor(20, 22, 26))
            if self._loading:
                p.setPen(QPen(QColor(190, 194, 202, 210)))
                font = QFont(p.font())
                font.setPointSize(11)
                p.setFont(font)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading map…")
            p.end()
            return

        # 1. Paint smooth slippy tiles (cached + ancestor fallback + async fetch)
        paint_slippy_tiles(p, self._viewport, self._store, self._style_key, w, h)

        # 2. Paint dynamic cluster pins
        for cluster in self._clusters:
            draw_cluster_pin(
                p,
                cluster,
                hovered=(cluster.cluster_id == self._hovered_cluster_id),
                selected=(cluster.cluster_id == self._selected_cluster_id),
            )

        # 3. Metric scale bar + compact attribution pill (bottom-left)
        cfg = TILE_STYLES.get(self._style_key, TILE_STYLES[DEFAULT_TILE_STYLE])
        bar_px, bar_label = self._viewport.scale_bar_metric(max_bar_px=76)
        if bar_px >= 16 and bar_label:
            bx = 8.0
            by = h - 24.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 17, 22, 165))
            p.drawRoundedRect(QRectF(bx - 3, by - 13, bar_px + 10, 17), 3.0, 3.0)
            p.setPen(QPen(QColor(238, 240, 244, 220), 1.6))
            p.drawLine(QPointF(bx, by), QPointF(bx + bar_px, by))
            p.drawLine(QPointF(bx, by - 3.5), QPointF(bx, by))
            p.drawLine(QPointF(bx + bar_px, by - 3.5), QPointF(bx + bar_px, by))
            font = QFont(p.font())
            font.setPointSize(8)
            p.setFont(font)
            p.drawText(QPointF(bx + 2, by - 3.0), bar_label)

        # Attribution pill
        attr_font = QFont(p.font())
        attr_font.setPointSize(8)
        p.setFont(attr_font)
        fm = p.fontMetrics()
        attr_w = fm.horizontalAdvance(cfg.attribution) + 10
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 17, 22, 160))
        p.drawRoundedRect(QRectF(5.0, h - 18.0, attr_w, 14.0), 3.0, 3.0)
        p.setPen(QPen(QColor(228, 232, 238, 215)))
        p.drawText(QPointF(10.0, h - 7.5), cfg.attribution)

        p.end()

    # --- Mouse & wheel interaction ---

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_location:
            event.ignore()
            return
        dy = event.angleDelta().y()
        if dy == 0:
            dy = event.pixelDelta().y()
        if dy == 0:
            event.accept()
            return
        # Smooth continuous zoom (~0.75 zoom level per standard 120-unit wheel step)
        step = max(-1.5, min(1.5, (dy / 120.0) * 0.75))
        self.zoom_by(step, event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._has_location:
            self._panning = True
            self._pan_moved = False
            self._pan_last_pos = event.position()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            self._hover_popup.hide()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._has_location:
            super().mouseMoveEvent(event)
            return

        pos = event.position()
        if self._panning and self._pan_last_pos is not None:
            delta = pos - self._pan_last_pos
            if abs(delta.x()) > 1.5 or abs(delta.y()) > 1.5:
                self._pan_moved = True
            self._pan_last_pos = pos
            self._viewport.pan_by_pixels(delta.x(), delta.y())
            self._rebuild_clusters()
            self.update()
            self.viewport_changed.emit(
                self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
            )
            event.accept()
            return

        # Hover hit-test over cluster pins
        hit = hit_test_cluster(self._clusters, pos.x(), pos.y())
        new_id = hit.cluster_id if hit is not None else None
        if new_id != self._hovered_cluster_id:
            self._hovered_cluster_id = new_id
            self.update()
        if hit is not None:
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self._hover_popup.show_for_cluster(
                hit,
                event.globalPosition().toPoint(),
                self._thumbnail_provider,
            )
        else:
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            self._hover_popup.schedule_hide()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._panning:
            was_drag = self._pan_moved
            self._panning = False
            self._pan_moved = False
            self._pan_last_pos = None
            pos = event.position()
            hit = hit_test_cluster(self._clusters, pos.x(), pos.y())
            self.setCursor(
                QCursor(
                    Qt.CursorShape.PointingHandCursor
                    if hit is not None
                    else Qt.CursorShape.OpenHandCursor
                )
            )
            if not was_drag and hit is not None:
                self._handle_cluster_click(hit)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._has_location:
            delta = -1.5 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else +1.5
            self.zoom_by(delta, event.position())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hovered_cluster_id is not None:
            self._hovered_cluster_id = None
            self.update()
        self._hover_popup.schedule_hide()
        super().leaveEvent(event)

    def _handle_cluster_click(self, cluster: MapCluster) -> None:
        self._selected_cluster_id = cluster.cluster_id
        self._hover_popup.hide()
        self.cluster_clicked.emit(cluster)

        if cluster.count == 1:
            self.photo_selected.emit(cluster.members[0].path)
            return

        # Multi-photo cluster: if members span > ~2m and we can zoom in further,
        # zoom smoothly into the cluster to split it (just like Leaflet).
        lats = [m.lat for m in cluster.members]
        lons = [m.lon for m in cluster.members]
        spread = max(max(lats) - min(lats), max(lons) - min(lons))
        if spread > 1e-4 and self._viewport.zoom < self._viewport.max_zoom - 0.5:
            self._viewport.fit_bounds(
                [(m.lat, m.lon) for m in cluster.members],
                max(100.0, float(self.width())),
                max(100.0, float(self.height())),
                padding_px=44.0,
                max_zoom=self._viewport.max_zoom,
            )
            self._rebuild_clusters()
            self.update()
            self.viewport_changed.emit(
                self._viewport.center_lat, self._viewport.center_lon, self._viewport.zoom
            )
        else:
            # Tightly co-located burst: jump to first non-current (or first) member
            target = next((m for m in cluster.members if not m.is_current), cluster.members[0])
            self.photo_selected.emit(target.path)


# ---------------------------------------------------------------------------
# Clickable coordinate pill (opens Google Maps)
# ---------------------------------------------------------------------------


class MapCoordinateBadge(QWidget):
    """Clickable GPS coordinate badge that opens the location in Google Maps."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.lat = 0.0
        self.lon = 0.0

        self.setStyleSheet(
            """
            MapCoordinateBadge {
                background-color: transparent;
                border: none;
                border-radius: 3px;
            }
            MapCoordinateBadge:hover {
                background-color: rgba(255, 255, 255, 22);
            }
            QLabel {
                color: #ECECEC;
                font-size: 11px;
                font-weight: 500;
                background-color: transparent;
                border: none;
            }
            """
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Open coordinates in Google Maps")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(3)

        self.label = QLabel("📍 0.0000° N, 0.0000° E", self)
        layout.addWidget(self.label)
        self.adjustSize()

    def set_coordinates(self, lat: float, lon: float) -> None:
        self.lat = lat
        self.lon = lon
        self.label.setText(f"📍 {_format_coords_short(lat, lon)}")
        self.adjustSize()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            url_str = f"https://www.google.com/maps/search/?api=1&query={self.lat},{self.lon}"
            QDesktopServices.openUrl(QUrl(url_str))
            event.accept()
            return
        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------
# Expandable Full-Window LocateIt-Style Album Map Dialog
# ---------------------------------------------------------------------------


class AlbumMapDialog(QDialog):
    """Full-window interactive album GPS map (pure Qt, shares AsyncTileStore)."""

    photo_selected = pyqtSignal(str)

    def __init__(
        self,
        tile_store: AsyncTileStore,
        points: Sequence[GpsPhotoPoint],
        *,
        initial_style: str = DEFAULT_TILE_STYLE,
        thumbnail_provider: Optional[Callable[[str, int], Optional[QPixmap]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Album Location Map — RAWviewer")
        self.resize(980, 650)
        self.setMinimumSize(640, 440)
        self._thumbnail_provider = thumbnail_provider
        self._style_buttons: dict[str, QPushButton] = {}

        self.setStyleSheet(
            """
            AlbumMapDialog {
                background-color: #14161a;
                color: #ececec;
            }
            QFrame#toolbar {
                background-color: #1b1e24;
                border-bottom: 1px solid rgba(255, 255, 255, 24);
            }
            QLabel#stats_lbl {
                color: #cfd4dc;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton.map_tool_btn {
                background-color: #252932;
                color: #dfe3ea;
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 4px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton.map_tool_btn:hover {
                background-color: #303642;
                border-color: rgba(217, 105, 30, 170);
            }
            QPushButton.map_tool_btn[active="true"] {
                background-color: #d9691e;
                color: #ffffff;
                border-color: #d9691e;
            }
            QFrame#cluster_sidebar {
                background-color: #181b20;
                border-left: 1px solid rgba(255, 255, 255, 24);
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("toolbar")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 8, 12, 8)
        tb_layout.setSpacing(6)

        self._stats_lbl = QLabel(toolbar)
        self._stats_lbl.setObjectName("stats_lbl")
        tb_layout.addWidget(self._stats_lbl)
        tb_layout.addStretch(1)

        # Basemap segmented switcher
        for key in TILE_STYLE_ORDER:
            cfg = TILE_STYLES[key]
            btn = QPushButton(cfg.label, toolbar)
            btn.setProperty("class", "map_tool_btn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self._set_style(k))
            self._style_buttons[key] = btn
            tb_layout.addWidget(btn)

        fit_btn = QPushButton("Fit All", toolbar)
        fit_btn.setProperty("class", "map_tool_btn")
        fit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        fit_btn.clicked.connect(self._fit_all)
        tb_layout.addWidget(fit_btn)

        cur_btn = QPushButton("Current Photo", toolbar)
        cur_btn.setProperty("class", "map_tool_btn")
        cur_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cur_btn.clicked.connect(self._center_current)
        tb_layout.addWidget(cur_btn)

        root.addWidget(toolbar)

        # Main split: map canvas + collapsible cluster photo drawer
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._canvas = _SlippyMapCanvas(
            tile_store,
            self,
            rounded_radius=0.0,
            cluster_radius_px=38.0,
            show_zoom_buttons=True,
        )
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._canvas.set_thumbnail_provider(thumbnail_provider)
        self._canvas.photo_selected.connect(self._on_photo_selected)
        self._canvas.cluster_clicked.connect(self._populate_sidebar)
        body.addWidget(self._canvas, 1)

        # Right-hand cluster inspection sidebar (LocateIt-style)
        self._sidebar = QFrame(self)
        self._sidebar.setObjectName("cluster_sidebar")
        self._sidebar.setFixedWidth(236)
        sb_layout = QVBoxLayout(self._sidebar)
        sb_layout.setContentsMargins(10, 10, 10, 10)
        sb_layout.setSpacing(8)

        self._sb_title = QLabel("Click any pin to inspect photos", self._sidebar)
        self._sb_title.setWordWrap(True)
        self._sb_title.setStyleSheet("color: #cfd4dc; font-size: 11px; font-weight: 600;")
        sb_layout.addWidget(self._sb_title)

        self._sb_scroll = QScrollArea(self._sidebar)
        self._sb_scroll.setWidgetResizable(True)
        self._sb_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._sb_scroll.setStyleSheet("background: transparent;")
        self._sb_content = QWidget()
        self._sb_content.setStyleSheet("background: transparent;")
        self._sb_list = QVBoxLayout(self._sb_content)
        self._sb_list.setContentsMargins(0, 0, 0, 0)
        self._sb_list.setSpacing(6)
        self._sb_list.addStretch(1)
        self._sb_scroll.setWidget(self._sb_content)
        sb_layout.addWidget(self._sb_scroll, 1)

        body.addWidget(self._sidebar, 0)
        root.addLayout(body, 1)

        self._set_style(initial_style)
        self.set_points(points)
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
        except Exception:
            pass

    def set_points(self, points: Sequence[GpsPhotoPoint]) -> None:
        pts = list(points)
        noun = "photo" if len(pts) == 1 else "photos"
        self._stats_lbl.setText(f"{len(pts)} geotagged {noun} in album")
        self._canvas.set_points(pts, fit_all=(len(pts) > 1))
        if self._canvas.clusters:
            cur_cluster = next((c for c in self._canvas.clusters if c.is_current), self._canvas.clusters[0])
            self._populate_sidebar(cur_cluster)

    def _set_style(self, key: str) -> None:
        self._canvas.set_style(key)
        for k, btn in self._style_buttons.items():
            btn.setProperty("active", "true" if k == key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _fit_all(self) -> None:
        self._canvas.fit_all_points()

    def _center_current(self) -> None:
        self._canvas.center_on_current(float(DEFAULT_ZOOM))

    def _populate_sidebar(self, cluster: MapCluster) -> None:
        while self._sb_list.count():
            item = self._sb_list.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        noun = "photo" if cluster.count == 1 else "photos"
        self._sb_title.setText(
            f"{cluster.count} {noun}\n{_format_coords_short(cluster.lat, cluster.lon)}"
        )

        for m in cluster.members[:60]:
            card = QPushButton(self._sb_content)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setStyleSheet(
                """
                QPushButton {
                    text-align: left;
                    background-color: rgba(34, 38, 46, 200);
                    color: #e6e9ef;
                    border: 1px solid rgba(255, 255, 255, 24);
                    border-radius: 5px;
                    padding: 5px 6px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    border-color: #d9691e;
                    background-color: rgba(54, 42, 32, 220);
                }
                """
            )
            pm: Optional[QPixmap] = None
            if self._thumbnail_provider is not None:
                try:
                    pm = self._thumbnail_provider(m.path, 56)
                except Exception:
                    pm = None
            if pm is not None and not pm.isNull():
                from PyQt6.QtGui import QIcon

                scaled = pm.scaled(
                    48,
                    36,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                card.setIcon(QIcon(scaled))
                card.setIconSize(QSize(48, 36))
            prefix = "● " if m.is_current else ""
            card.setText(f"{prefix}{m.name}")
            card.setToolTip(m.path)
            path = m.path
            card.clicked.connect(lambda _chk=False, p=path: self._on_photo_selected(p))
            self._sb_list.addWidget(card)

        self._sb_list.addStretch(1)

    def _on_photo_selected(self, path: str) -> None:
        self.photo_selected.emit(path)


# ---------------------------------------------------------------------------
# Floating Single-View Map Overlay Card (toggled with M)
# ---------------------------------------------------------------------------


class _MapHeaderBar(QWidget):
    """Top drag handle + coordinates + style/recenter/expand/close controls."""

    drag_started = pyqtSignal(QPoint)
    drag_moved = pyqtSignal(QPoint)
    drag_ended = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(28)
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        self._dragging = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            self.drag_started.emit(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            self.drag_moved.emit(event.globalPosition().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            self.drag_ended.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ImageLocationMapWidget(QWidget):
    """Draggable interactive GPS map card overlay (pan, zoom, styles, clusters, expand)."""

    photo_selected = pyqtSignal(str)
    close_requested = pyqtSignal()

    _HEADER_H = 28
    _CARD_W = WIDGET_W + 8
    _CARD_H = WIDGET_H + _HEADER_H + 8

    def __init__(self, parent: Optional[QWidget] = None, *, cache_dir: Optional[Path] = None):
        super().__init__(parent)
        self._cache_dir = cache_dir or default_map_cache_dir()
        self._tile_store = AsyncTileStore(self._cache_dir)
        self._worker: Optional[_GpsLoadWorker] = None
        self._load_generation = 0
        self._probe: Optional[_Probe] = None
        self._drag_press_global: Optional[QPoint] = None
        self._drag_pos_at_press: Optional[QPoint] = None
        self._online: Optional[bool] = None
        self._active_signals: set = set()
        self._album_gps_provider: Optional[Callable[[], list[GpsPhotoPoint]]] = None
        self._thumbnail_provider: Optional[Callable[[str, int], Optional[QPixmap]]] = None
        self._current_points: list[GpsPhotoPoint] = []
        self._album_dialog: Optional[AlbumMapDialog] = None

        self.setFixedSize(self._CARD_W, self._CARD_H)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        # Top header bar (drag handle + controls)
        self._header = _MapHeaderBar(self)
        self._header.drag_started.connect(self._on_header_drag_start)
        self._header.drag_moved.connect(self._on_header_drag_move)
        self._header.drag_ended.connect(self._on_header_drag_end)

        hdr = QHBoxLayout(self._header)
        hdr.setContentsMargins(4, 2, 4, 2)
        hdr.setSpacing(4)

        grip = QLabel("⋮⋮", self._header)
        grip.setStyleSheet("color: rgba(255,255,255,110); font-size: 11px; background: transparent;")
        grip.setToolTip("Drag to move map card")
        hdr.addWidget(grip)

        self._coordinate_badge = MapCoordinateBadge(self._header)
        self._coordinate_badge.hide()
        hdr.addWidget(self._coordinate_badge)

        hdr.addStretch(1)

        btn_qss = """
            QPushButton {
                background-color: rgba(36, 40, 48, 210);
                color: #e2e6ec;
                border: 1px solid rgba(255, 255, 255, 30);
                border-radius: 3px;
                font-size: 10px;
                font-weight: 600;
                padding: 1px 5px;
            }
            QPushButton:hover {
                background-color: rgba(54, 60, 72, 235);
                border-color: rgba(217, 105, 30, 185);
            }
        """

        self._style_btn = QPushButton("Map", self._header)
        self._style_btn.setFixedHeight(20)
        self._style_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._style_btn.setToolTip("Switch map style (Map / Dark / Satellite / Terrain)")
        self._style_btn.setStyleSheet(btn_qss)
        self._style_btn.clicked.connect(self._on_cycle_style)
        hdr.addWidget(self._style_btn)

        self._recenter_btn = QPushButton("⌖", self._header)
        self._recenter_btn.setFixedSize(20, 20)
        self._recenter_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._recenter_btn.setToolTip("Recenter on photo (Shift+click: fit all album pins)")
        self._recenter_btn.setStyleSheet(btn_qss)
        self._recenter_btn.clicked.connect(self._on_recenter_clicked)
        hdr.addWidget(self._recenter_btn)

        self._expand_btn = QPushButton("⤢", self._header)
        self._expand_btn.setFixedSize(20, 20)
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.setToolTip("Open full-window Album Location Map")
        self._expand_btn.setStyleSheet(btn_qss)
        self._expand_btn.clicked.connect(self.open_album_map_dialog)
        hdr.addWidget(self._expand_btn)

        self._close_btn = QPushButton("×", self._header)
        self._close_btn.setFixedSize(20, 20)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setToolTip("Hide map (M)")
        self._close_btn.setStyleSheet(btn_qss)
        self._close_btn.clicked.connect(self._on_close_clicked)
        hdr.addWidget(self._close_btn)

        layout.addWidget(self._header)

        # Interactive slippy-tile canvas
        self._canvas = _SlippyMapCanvas(
            self._tile_store,
            self,
            rounded_radius=4.0,
            cluster_radius_px=30.0,
            show_zoom_buttons=True,
        )
        self._canvas.setFixedSize(WIDGET_W, WIDGET_H)
        self._canvas.photo_selected.connect(self.photo_selected.emit)
        layout.addWidget(self._canvas)

    def set_album_gps_provider(
        self, provider: Optional[Callable[[], list[GpsPhotoPoint]]]
    ) -> None:
        """Supply a callable returning all cached geotagged photos in the open folder."""
        self._album_gps_provider = provider

    def set_thumbnail_provider(
        self, provider: Optional[Callable[[str, int], Optional[QPixmap]]]
    ) -> None:
        """Supply a callable(path, max_dim) -> QPixmap|None for cluster hover previews."""
        self._thumbnail_provider = provider
        self._canvas.set_thumbnail_provider(provider)

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(22, 24, 29, 232))
        painter.setPen(QPen(QColor(255, 255, 255, 48), 1.2))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6), 6.0, 6.0)
        painter.end()

    def clear(self) -> None:
        self._cancel_worker()
        self._current_points = []
        self._canvas.clear_map()
        self._coordinate_badge.hide()
        self.hide()

    def load_for_file(
        self,
        current_path: Optional[str],
        *,
        cache_dir: Optional[Path] = None,
    ) -> None:
        del cache_dir  # tile store already initialized with persistent map cache dir
        self._cancel_worker()
        self._current_points = []
        self._canvas.clear_map()
        self._coordinate_badge.hide()
        self.hide()

        if not current_path or not os.path.isfile(current_path):
            return

        if self._online is False:
            return

        self._load_generation += 1
        load_generation = self._load_generation

        signals = _GpsLoadSignals()
        self._active_signals.add(signals)

        worker = _GpsLoadWorker(
            current_path,
            self._album_gps_provider,
            signals,
        )
        self._worker = worker

        def _done(coords: object, points: object, err: str) -> None:
            if _sip_isdeleted(self):
                # Queued emission delivered after the overlay was destroyed.
                return
            self._active_signals.discard(signals)
            if load_generation != self._load_generation or self._worker is not worker:
                return
            self._worker = None

            if coords is None:
                if err == "no_gps":
                    logger.debug(
                        "Location map hidden: no GPS metadata for %s",
                        os.path.basename(current_path),
                    )
                else:
                    logger.warning("Location map load failed: %s", err or "unknown")
                self._coordinate_badge.hide()
                self.hide()
                return

            lat, lon = coords
            pts = list(points) if isinstance(points, list) else []
            self._current_points = pts
            self._coordinate_badge.set_coordinates(lat, lon)
            self._coordinate_badge.show()
            self._canvas.set_points(pts, center_on=(lat, lon), zoom=float(DEFAULT_ZOOM))
            self.show()
            self._relayout_parent()

        signals.finished.connect(_done)
        QThreadPool.globalInstance().start(worker)

    def open_album_map_dialog(self, points: Optional[Sequence[GpsPhotoPoint]] = None) -> None:
        """Open the full-window LocateIt-style Album Location Map dialog."""
        pts = list(points) if points is not None else list(self._current_points)
        if not pts and self._album_gps_provider is not None:
            try:
                pts = list(self._album_gps_provider() or [])
            except Exception:
                pts = []
        if self._album_dialog is not None:
            try:
                self._album_dialog.set_points(pts)
                self._album_dialog.show()
                self._album_dialog.raise_()
                self._album_dialog.activateWindow()
                return
            except RuntimeError:
                self._album_dialog = None

        dlg = AlbumMapDialog(
            self._tile_store,
            pts,
            initial_style=self._canvas.style_key,
            thumbnail_provider=self._thumbnail_provider,
            parent=self.window(),
        )
        dlg.photo_selected.connect(self.photo_selected.emit)
        self._album_dialog = dlg
        dlg.show()

    def _on_cycle_style(self) -> None:
        key = self._canvas.cycle_style()
        self._style_btn.setText(TILE_STYLES[key].label)

    def _on_recenter_clicked(self) -> None:
        from PyQt6.QtWidgets import QApplication

        mods = QApplication.keyboardModifiers()
        if (mods & Qt.KeyboardModifier.ShiftModifier) and len(self._current_points) > 1:
            self._canvas.fit_all_points()
        else:
            self._canvas.center_on_current(float(DEFAULT_ZOOM))

    def _on_close_clicked(self) -> None:
        self.hide()
        self.close_requested.emit()

    def _relayout_parent(self) -> None:
        parent = self.parentWidget()
        if parent is not None and hasattr(parent, "relayout_map"):
            parent.relayout_map()

    def ensure_online(self, callback: Callable[[bool], None]) -> None:
        if self._online is not None:
            callback(self._online)
            return

        self._cancel_probe()

        signals = ProbeSignals()
        self._active_signals.add(signals)

        probe = _Probe(signals)
        self._probe = probe

        def _on_result(ok: bool) -> None:
            if _sip_isdeleted(self):
                # Queued emission delivered after the overlay was destroyed.
                return
            self._active_signals.discard(signals)
            if self._probe is not probe:
                return
            self._probe = None
            self._online = ok
            callback(ok)

        signals.result.connect(_on_result)
        QThreadPool.globalInstance().start(probe)

    def _cancel_worker(self) -> None:
        worker = self._worker
        if worker is not None:
            self._worker = None
            self._load_generation += 1
            try:
                worker.cancel()
                self._active_signals.discard(worker.signals)
            except RuntimeError:
                pass

    def _cancel_probe(self) -> None:
        probe = self._probe
        if probe is not None:
            self._probe = None
            try:
                probe.cancel()
                self._active_signals.discard(probe.signals)
            except RuntimeError:
                pass

    def closeEvent(self, event) -> None:
        self._cancel_probe()
        self._cancel_worker()
        self._tile_store.close()
        super().closeEvent(event)

    # --- Header drag-to-reposition ---

    def _on_header_drag_start(self, global_pos: QPoint) -> None:
        self._drag_press_global = global_pos
        self._drag_pos_at_press = self.pos()

    def _on_header_drag_move(self, global_pos: QPoint) -> None:
        if self._drag_press_global is None or self._drag_pos_at_press is None:
            return
        parent = self.parentWidget()
        if parent is None:
            return
        d = global_pos - self._drag_press_global
        nx = max(0, min(self._drag_pos_at_press.x() + d.x(), parent.width() - self.width()))
        ny = max(0, min(self._drag_pos_at_press.y() + d.y(), parent.height() - self.height()))
        self.move(nx, ny)
        if hasattr(parent, "mark_map_user_moved"):
            parent.mark_map_user_moved()

    def _on_header_drag_end(self) -> None:
        self._drag_press_global = None
        self._drag_pos_at_press = None
