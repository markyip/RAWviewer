"""Pure-Qt interactive slippy-tile map & GPS clustering engine (zero Chromium).

Provides:
- Web Mercator viewport math with continuous zoom, cursor-anchored wheel zoom,
  smooth panning, fit-bounds, and metric scale bar calculation.
- Multi-style basemap support (OSM Standard, CartoDB Dark Matter @2x,
  Esri World Imagery Satellite, OpenTopoMap Terrain).
- Two-level tile caching (per-style disk cache + GUI-thread QPixmap LRU) with
  asynchronous QThreadPool fetching and instant parent/child tile substitution
  for 60 fps pan/zoom without blank flashes.
- Dynamic screen-space GPS clustering with LocateIt-style count pins and
  Ember highlight for the active photo.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import math
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Optional, Sequence

logger = logging.getLogger(__name__)

OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
CARTO_DARK_URL = "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png"
ESRI_SATELLITE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
OPENTOPOMAP_URL = "https://tile.opentopomap.org/{z}/{x}/{y}.png"

OSM_USER_AGENT = "RAWviewer/3.1 (https://github.com/markyip/RAWviewer)"
TILE_SIZE = 256
WIDGET_W = 360
WIDGET_H = 264
DEFAULT_ZOOM = 15
MIN_ZOOM = 2.0
MAX_ZOOM = 19.0
MAX_MERCATOR_LAT = 85.05112878
BLANK_TILE_MAX_BYTES = 1200  # small guard; OpenTopoMap transparent tiles checked per-style

# LocateIt-inspired high-contrast pin palette for album clusters
CLUSTER_PIN_COLORS: tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#9333ea",
    "#0891b2",
    "#dc2626",
    "#ca8a04",
)
EMBER_HEX = "#d9691e"


@dataclass(frozen=True)
class TileStyleConfig:
    key: str
    label: str
    url: str
    attribution: str
    max_zoom: int
    min_tile_bytes: int = 100
    bg_rgb: tuple[int, int, int] = (20, 22, 26)
    dark_attribution: bool = False


TILE_STYLES: dict[str, TileStyleConfig] = {
    "map": TileStyleConfig(
        key="map",
        label="Map",
        url=OSM_TILE_URL,
        attribution="© OpenStreetMap",
        max_zoom=19,
        min_tile_bytes=120,
        bg_rgb=(218, 224, 230),
        dark_attribution=True,
    ),
    "dark": TileStyleConfig(
        key="dark",
        label="Dark",
        url=CARTO_DARK_URL,
        attribution="© OpenStreetMap · © CARTO",
        max_zoom=19,
        min_tile_bytes=120,
        bg_rgb=(18, 20, 24),
        dark_attribution=False,
    ),
    "satellite": TileStyleConfig(
        key="satellite",
        label="Satellite",
        url=ESRI_SATELLITE_URL,
        attribution="© Esri · Maxar · Earthstar",
        max_zoom=18,
        min_tile_bytes=200,
        bg_rgb=(16, 20, 24),
        dark_attribution=False,
    ),
    "terrain": TileStyleConfig(
        key="terrain",
        label="Terrain",
        url=OPENTOPOMAP_URL,
        attribution="© OpenTopoMap · © OSM",
        max_zoom=17,
        min_tile_bytes=4500,  # OpenTopoMap returns ~4343 B transparent PNGs past coverage
        bg_rgb=(220, 224, 214),
        dark_attribution=True,
    ),
}
# Dark/CARTO is omitted: those tiles now watermark "API KEY REQUIRED".
TILE_STYLE_ORDER: tuple[str, ...] = ("map", "satellite", "terrain")
DEFAULT_TILE_STYLE = "map"


def clamp_lat(lat: float) -> float:
    return max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, float(lat)))


def wrap_lon(lon: float) -> float:
    val = (float(lon) + 180.0) % 360.0 - 180.0
    return 180.0 if val == -180.0 and lon > 0 else val


def lat_lon_to_tile_xy(lat: float, lon: float, zoom: float) -> tuple[float, float]:
    """Convert geographic coordinates to fractional tile index (Web Mercator)."""
    lat_c = clamp_lat(lat)
    n = 2.0 ** float(zoom)
    x = (float(lon) + 180.0) / 360.0 * n
    lat_rad = math.radians(lat_c)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_xy_to_lat_lon(tx: float, ty: float, zoom: float) -> tuple[float, float]:
    """Inverse Web Mercator: fractional tile index -> (lat, lon)."""
    n = 2.0 ** float(zoom)
    lon = wrap_lon(tx / n * 360.0 - 180.0)
    merc_y = math.pi * (1.0 - 2.0 * (ty / n))
    lat = math.degrees(math.atan(math.sinh(merc_y)))
    return clamp_lat(lat), lon


def lat_lon_to_world_pixel(lat: float, lon: float, zoom: float) -> tuple[float, float]:
    tx, ty = lat_lon_to_tile_xy(lat, lon, zoom)
    return tx * TILE_SIZE, ty * TILE_SIZE


def world_pixel_to_lat_lon(px: float, py: float, zoom: float) -> tuple[float, float]:
    return tile_xy_to_lat_lon(px / TILE_SIZE, py / TILE_SIZE, zoom)


@dataclass
class GpsPhotoPoint:
    """One geotagged photo in the current album/folder."""

    path: str
    lat: float
    lon: float
    name: str = ""
    is_current: bool = False

    def __post_init__(self) -> None:
        if not self.name and self.path:
            self.name = os.path.basename(self.path)


@dataclass
class MapCluster:
    """Screen-space cluster of one or more nearby geotagged photos."""

    cluster_id: int
    lat: float
    lon: float
    screen_x: float
    screen_y: float
    members: list[GpsPhotoPoint] = field(default_factory=list)
    is_current: bool = False
    color_hex: str = CLUSTER_PIN_COLORS[0]

    @property
    def count(self) -> int:
        return len(self.members)


class SlippyMapViewport:
    """Continuous-zoom Web Mercator viewport supporting smooth pan & cursor zoom."""

    def __init__(
        self,
        center_lat: float = 0.0,
        center_lon: float = 0.0,
        zoom: float = float(DEFAULT_ZOOM),
        *,
        min_zoom: float = MIN_ZOOM,
        max_zoom: float = MAX_ZOOM,
    ) -> None:
        self.min_zoom = float(min_zoom)
        self.max_zoom = float(max_zoom)
        self.center_lat = clamp_lat(center_lat)
        self.center_lon = wrap_lon(center_lon)
        self.zoom = self._clamp_zoom(zoom)

    def _clamp_zoom(self, z: float) -> float:
        return max(self.min_zoom, min(self.max_zoom, float(z)))

    def set_max_zoom(self, max_zoom: float) -> None:
        self.max_zoom = max(self.min_zoom, float(max_zoom))
        self.zoom = self._clamp_zoom(self.zoom)

    def set_center(self, lat: float, lon: float, zoom: Optional[float] = None) -> None:
        self.center_lat = clamp_lat(lat)
        self.center_lon = wrap_lon(lon)
        if zoom is not None:
            self.zoom = self._clamp_zoom(zoom)

    def center_world_pixel(self) -> tuple[float, float]:
        return lat_lon_to_world_pixel(self.center_lat, self.center_lon, self.zoom)

    def lat_lon_to_screen(
        self, lat: float, lon: float, view_w: float, view_h: float
    ) -> tuple[float, float]:
        cx, cy = self.center_world_pixel()
        px, py = lat_lon_to_world_pixel(lat, lon, self.zoom)
        world_w = TILE_SIZE * (2.0 ** self.zoom)
        # Shortest horizontal wrap around the world so pins near ±180° stay visible
        dx = px - cx
        if dx > world_w * 0.5:
            dx -= world_w
        elif dx < -world_w * 0.5:
            dx += world_w
        return view_w * 0.5 + dx, view_h * 0.5 + (py - cy)

    def screen_to_lat_lon(
        self, sx: float, sy: float, view_w: float, view_h: float
    ) -> tuple[float, float]:
        cx, cy = self.center_world_pixel()
        px = cx + (sx - view_w * 0.5)
        py = cy + (sy - view_h * 0.5)
        world_w = TILE_SIZE * (2.0 ** self.zoom)
        py = max(0.0, min(world_w, py))
        return world_pixel_to_lat_lon(px, py, self.zoom)

    def pan_by_pixels(self, dx: float, dy: float) -> None:
        """Pan the map by screen-pixel drag delta (drag right moves center west)."""
        cx, cy = self.center_world_pixel()
        world_w = TILE_SIZE * (2.0 ** self.zoom)
        nx = cx - float(dx)
        ny = max(0.0, min(world_w, cy - float(dy)))
        self.center_lat, self.center_lon = world_pixel_to_lat_lon(nx, ny, self.zoom)

    def zoom_at_screen_point(
        self,
        delta_zoom: float,
        sx: float,
        sy: float,
        view_w: float,
        view_h: float,
    ) -> bool:
        """Zoom around (sx, sy) so the geographic point under cursor stays fixed."""
        new_zoom = self._clamp_zoom(self.zoom + float(delta_zoom))
        if abs(new_zoom - self.zoom) < 1e-4:
            return False
        anchor_lat, anchor_lon = self.screen_to_lat_lon(sx, sy, view_w, view_h)
        self.zoom = new_zoom
        ax, ay = lat_lon_to_world_pixel(anchor_lat, anchor_lon, self.zoom)
        new_cx = ax - (sx - view_w * 0.5)
        new_cy = ay - (sy - view_h * 0.5)
        world_w = TILE_SIZE * (2.0 ** self.zoom)
        new_cy = max(0.0, min(world_w, new_cy))
        self.center_lat, self.center_lon = world_pixel_to_lat_lon(new_cx, new_cy, self.zoom)
        return True

    def fit_bounds(
        self,
        points: Sequence[tuple[float, float]],
        view_w: float,
        view_h: float,
        *,
        padding_px: float = 36.0,
        max_zoom: float = 16.0,
    ) -> None:
        """Center and zoom the viewport so all (lat, lon) points fit with padding."""
        if not points:
            return
        if len(points) == 1:
            self.set_center(points[0][0], points[0][1], min(max_zoom, float(DEFAULT_ZOOM)))
            return
        lats = [clamp_lat(p[0]) for p in points]
        lons = [wrap_lon(p[1]) for p in points]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)

        # Compute extent in zoom-0 world pixels
        x0, y1 = lat_lon_to_world_pixel(min_lat, min_lon, 0.0)
        x1, y0 = lat_lon_to_world_pixel(max_lat, max_lon, 0.0)
        span_x = max(1e-9, abs(x1 - x0))
        span_y = max(1e-9, abs(y1 - y0))

        avail_w = max(32.0, float(view_w) - 2.0 * padding_px)
        avail_h = max(32.0, float(view_h) - 2.0 * padding_px)
        if span_x < 1e-6 and span_y < 1e-6:
            z = min(max_zoom, float(DEFAULT_ZOOM))
        else:
            zx = math.log2(avail_w / span_x) if span_x > 1e-9 else max_zoom
            zy = math.log2(avail_h / span_y) if span_y > 1e-9 else max_zoom
            z = min(zx, zy, max_zoom)

        center_px_x = (x0 + x1) * 0.5
        center_px_y = (y0 + y1) * 0.5
        clat, clon = world_pixel_to_lat_lon(center_px_x, center_px_y, 0.0)
        self.set_center(clat, clon, z)

    def target_tile_zoom(self, style_max_zoom: int) -> int:
        z_int = int(math.floor(self.zoom + 0.35))
        return max(int(self.min_zoom), min(int(style_max_zoom), z_int))

    def scale_bar_metric(self, max_bar_px: int = 84) -> tuple[float, str]:
        """Return (bar_px, label) for a clean rounded metric scale bar."""
        meters_per_px = (
            156543.03392 * math.cos(math.radians(self.center_lat)) / (2.0 ** self.zoom)
        )
        if meters_per_px <= 0:
            return 0.0, ""
        max_meters = meters_per_px * max_bar_px
        # Choose nice 1 / 2 / 5 × 10^k distance
        exp = math.floor(math.log10(max(1e-3, max_meters)))
        base = 10.0 ** exp
        chosen = base
        for mult in (5.0, 2.0, 1.0):
            cand = mult * base
            if cand <= max_meters:
                chosen = cand
                break
        px = chosen / meters_per_px
        if chosen >= 1000.0:
            km = chosen / 1000.0
            label = f"{km:g} km"
        else:
            label = f"{int(round(chosen))} m"
        return px, label


def cluster_points_for_viewport(
    points: Sequence[GpsPhotoPoint],
    viewport: SlippyMapViewport,
    view_w: float,
    view_h: float,
    *,
    radius_px: float = 34.0,
    margin_px: float = 48.0,
) -> list[MapCluster]:
    """Greedy screen-space clustering of geotagged album photos.

    Keeps the active photo (``is_current=True``) anchored as a dedicated cluster
    seed so the current pin is never visually absorbed into an off-center
    neighbor pin, while still grouping co-located shots together.
    """
    if not points or view_w <= 0 or view_h <= 0:
        return []

    # Project visible points (plus a small off-screen margin so edge pins stay smooth)
    projected: list[tuple[GpsPhotoPoint, float, float]] = []
    for pt in points:
        sx, sy = viewport.lat_lon_to_screen(pt.lat, pt.lon, view_w, view_h)
        if -margin_px <= sx <= view_w + margin_px and -margin_px <= sy <= view_h + margin_px:
            projected.append((pt, sx, sy))

    if not projected:
        return []

    # Seed current photo first so it owns its cluster center
    projected.sort(key=lambda item: (0 if item[0].is_current else 1, item[0].path))

    r2 = float(radius_px) ** 2
    raw_clusters: list[list[tuple[GpsPhotoPoint, float, float]]] = []
    anchors: list[tuple[float, float]] = []

    for item in projected:
        pt, sx, sy = item
        placed = False
        for idx, (ax, ay) in enumerate(anchors):
            dx = sx - ax
            dy = sy - ay
            if dx * dx + dy * dy <= r2:
                raw_clusters[idx].append(item)
                placed = True
                break
        if not placed:
            raw_clusters.append([item])
            anchors.append((sx, sy))

    clusters: list[MapCluster] = []
    color_idx = 0
    for cid, grp in enumerate(raw_clusters):
        members = [g[0] for g in grp]
        has_cur = any(m.is_current for m in members)
        if has_cur:
            # Anchor cluster pin directly on the active photo's exact GPS
            cur = next(m for m in members if m.is_current)
            clat, clon = cur.lat, cur.lon
            sx, sy = viewport.lat_lon_to_screen(clat, clon, view_w, view_h)
            color = EMBER_HEX
        else:
            clat = sum(m.lat for m in members) / len(members)
            clon = sum(m.lon for m in members) / len(members)
            sx, sy = viewport.lat_lon_to_screen(clat, clon, view_w, view_h)
            color = CLUSTER_PIN_COLORS[color_idx % len(CLUSTER_PIN_COLORS)]
            color_idx += 1
        clusters.append(
            MapCluster(
                cluster_id=cid,
                lat=clat,
                lon=clon,
                screen_x=sx,
                screen_y=sy,
                members=members,
                is_current=has_cur,
                color_hex=color,
            )
        )
    # Paint non-current clusters first, current pin last (on top)
    clusters.sort(key=lambda c: (1 if c.is_current else 0, c.cluster_id))
    return clusters


class TileCache:
    """Caching of map tiles locally on disk (partitioned by basemap style)."""

    def __init__(self, cache_dir: Path, style: str = DEFAULT_TILE_STYLE):
        self.cache_dir = Path(cache_dir)
        self.style = style
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, z: int, x: int, y: int, *, style: Optional[str] = None) -> Path:
        st = style or self.style
        if st == DEFAULT_TILE_STYLE:
            # Backwards-compatible layout for existing OSM cache
            return self.cache_dir / str(z) / str(x) / f"{y}.png"
        return self.cache_dir / st / str(z) / str(x) / f"{y}.png"

    def get(
        self,
        z: int,
        x: int,
        y: int,
        *,
        style: Optional[str] = None,
        min_bytes: Optional[int] = None,
    ) -> Optional[Path]:
        st = style or self.style
        floor = (
            min_bytes
            if min_bytes is not None
            else TILE_STYLES.get(st, TILE_STYLES[DEFAULT_TILE_STYLE]).min_tile_bytes
        )
        p = self.path_for(z, x, y, style=st)
        try:
            if p.is_file():
                sz = p.stat().st_size
                if sz > floor:
                    return p
                p.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    def put(
        self, z: int, x: int, y: int, data: bytes, *, style: Optional[str] = None
    ) -> Path:
        p = self.path_for(z, x, y, style=style)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(p)
        except OSError:
            p.write_bytes(data)
        return p


def fetch_tile_bytes(
    style_key: str,
    z: int,
    x: int,
    y: int,
    cache: TileCache,
    *,
    timeout: float = 10.0,
) -> Optional[bytes]:
    """Fetch one tile (disk cache first, then HTTPS) — safe on background threads."""
    cfg = TILE_STYLES.get(style_key, TILE_STYLES[DEFAULT_TILE_STYLE])
    cached = cache.get(z, x, y, style=cfg.key, min_bytes=cfg.min_tile_bytes)
    if cached is not None:
        try:
            return cached.read_bytes()
        except OSError:
            pass

    url = cfg.url.format(z=z, x=x, y=y)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": OSM_USER_AGENT,
            "Accept": "image/png,image/jpeg,image/webp,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.debug("[tile] fetch failed %s z=%d (%d,%d): %s", cfg.key, z, x, y, exc)
        return None
    if not data or len(data) <= cfg.min_tile_bytes:
        return None
    try:
        cache.put(z, x, y, data, style=cfg.key)
    except OSError:
        pass
    return data


def decode_tile_image(data: Optional[bytes]) -> Optional["QImage"]:
    """Decode map-tile bytes into a GUI-safe QImage.

    Qt is tried first. Palette PNGs from OpenStreetMap then fall back to Pillow
    so a packaged build still paints tiles when QImage.loadFromData fails.
    """
    if not data:
        return None
    from PyQt6.QtGui import QImage

    cand = QImage()
    if cand.loadFromData(data) and not cand.isNull():
        converted = cand.convertToFormat(QImage.Format.Format_ARGB32)
        return converted if not converted.isNull() else cand

    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            rgba = im.convert("RGBA")
            width, height = rgba.size
            raw = rgba.tobytes("raw", "RGBA")
        qimg = QImage(raw, width, height, width * 4, QImage.Format.Format_RGBA8888)
        if qimg.isNull():
            return None
        return qimg.copy()
    except Exception as exc:
        logger.debug("[tile] decode failed: %s", exc)
        return None


class AsyncTileStore:
    """Thread-safe async tile fetcher + GUI-thread QPixmap LRU cache.

    Background workers only fetch bytes. Decode and QPixmap conversion stay on
    the GUI thread: packaged macOS builds were downloading OSM PNGs and then
    dropping worker-thread QImages, which left the map as a blank basemap.
    """

    def __init__(self, cache_dir: Path, *, max_memory_tiles: int = 256) -> None:
        from PyQt6.QtCore import QObject, pyqtSignal

        class _Signals(QObject):
            tile_fetched = pyqtSignal(str, int, int, int, object)  # style, z, x, y, bytes|None
            tile_ready = pyqtSignal(str, int, int, int)

        self._signals = _Signals()
        self.tile_ready = self._signals.tile_ready
        self._cache = TileCache(cache_dir / "map")
        self._max_tiles = max(32, int(max_memory_tiles))
        self._pixmaps: OrderedDict[tuple[str, int, int, int], "QPixmap"] = OrderedDict()
        self._inflight: set[tuple[str, int, int, int]] = set()
        self._failed_until: dict[tuple[str, int, int, int], float] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._signals.tile_fetched.connect(self._on_tile_fetched)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._inflight.clear()

    def get_pixmap(self, style: str, z: int, x: int, y: int) -> Optional["QPixmap"]:
        """Return cached QPixmap immediately if in memory LRU (GUI thread only)."""
        key = (style, z, x, y)
        pm = self._pixmaps.get(key)
        if pm is not None:
            self._pixmaps.move_to_end(key)
            return pm
        return None

    def request_tile(self, style: str, z: int, x: int, y: int) -> None:
        """Schedule async load (disk or network) if not cached or already in flight."""
        if self._closed:
            return
        key = (style, z, x, y)
        if key in self._pixmaps:
            return
        import time as _time

        now = _time.monotonic()
        with self._lock:
            if key in self._inflight:
                return
            retry_at = self._failed_until.get(key, 0.0)
            if now < retry_at:
                return
            self._inflight.add(key)

        cfg = TILE_STYLES.get(style, TILE_STYLES[DEFAULT_TILE_STYLE])
        cached = self._cache.get(z, x, y, style=cfg.key, min_bytes=cfg.min_tile_bytes)
        if cached is not None:
            try:
                data = cached.read_bytes()
            except OSError:
                data = None
            if data:
                self._on_tile_fetched(style, z, x, y, data)
                return

        from PyQt6.QtCore import QRunnable, QThreadPool

        store = self

        class _FetchTask(QRunnable):
            def run(self_task) -> None:
                data = None
                try:
                    if not store._closed:
                        data = fetch_tile_bytes(style, z, x, y, store._cache)
                except Exception:
                    data = None
                if not store._closed:
                    try:
                        store._signals.tile_fetched.emit(style, z, x, y, data)
                    except RuntimeError:
                        pass

        QThreadPool.globalInstance().start(_FetchTask())

    def _on_tile_fetched(self, style: str, z: int, x: int, y: int, data: object) -> None:
        key = (style, z, x, y)
        raw = data if isinstance(data, (bytes, bytearray)) else None
        img = decode_tile_image(bytes(raw) if raw is not None else None)
        with self._lock:
            self._inflight.discard(key)
            if img is None:
                import time as _time

                self._failed_until[key] = _time.monotonic() + 12.0
                logger.warning("[tile] decode failed %s z=%d (%d,%d)", style, z, x, y)
                return
            self._failed_until.pop(key, None)

        if self._closed:
            return
        from PyQt6.QtGui import QPixmap

        pm = QPixmap.fromImage(img)
        if pm.isNull():
            with self._lock:
                import time as _time

                self._failed_until[key] = _time.monotonic() + 12.0
            logger.warning("[tile] pixmap failed %s z=%d (%d,%d)", style, z, x, y)
            return
        self._pixmaps[key] = pm
        self._pixmaps.move_to_end(key)
        while len(self._pixmaps) > self._max_tiles:
            self._pixmaps.popitem(last=False)
        self._signals.tile_ready.emit(style, z, x, y)

    def find_fallback_tile(
        self, style: str, z: int, x: int, y: int
    ) -> Optional[tuple["QPixmap", float, float, float, float]]:
        """Look up a cached ancestor tile (zoomed in) for instant smooth scaling.

        Returns ``(pixmap, src_u0, src_v0, src_uw, src_vh)`` in normalized [0..1]
        pixmap coordinates, or None if no cached ancestor exists.
        """
        for dz in range(1, 5):
            pz = z - dz
            if pz < int(MIN_ZOOM):
                break
            scale = 1 << dz
            px = x // scale
            py = y // scale
            pm = self._pixmaps.get((style, pz, px, py))
            if pm is not None and not pm.isNull():
                sub_x = (x % scale) / float(scale)
                sub_y = (y % scale) / float(scale)
                sub_s = 1.0 / float(scale)
                return pm, sub_x, sub_y, sub_s, sub_s
        return None


def paint_slippy_tiles(
    painter: "QPainter",
    viewport: SlippyMapViewport,
    store: AsyncTileStore,
    style_key: str,
    view_w: float,
    view_h: float,
    *,
    request_missing: bool = True,
) -> int:
    """Paint visible slippy tiles onto ``painter`` with smooth ancestor scaling.

    Returns the number of missing target-zoom tiles (useful for subtle loading
    state detection).
    """
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QColor

    cfg = TILE_STYLES.get(style_key, TILE_STYLES[DEFAULT_TILE_STYLE])
    painter.fillRect(QRectF(0.0, 0.0, view_w, view_h), QColor(*cfg.bg_rgb))

    tile_z = viewport.target_tile_zoom(cfg.max_zoom)
    n = 1 << tile_z
    # Scale factor from tile_z pixels to current continuous viewport.zoom pixels
    zoom_scale = 2.0 ** (viewport.zoom - tile_z)
    tile_draw_px = TILE_SIZE * zoom_scale

    cx_tz, cy_tz = lat_lon_to_world_pixel(viewport.center_lat, viewport.center_lon, tile_z)
    half_w_tz = (view_w * 0.5) / zoom_scale
    half_h_tz = (view_h * 0.5) / zoom_scale

    left_tz = cx_tz - half_w_tz
    top_tz = cy_tz - half_h_tz
    right_tz = cx_tz + half_w_tz
    bottom_tz = cy_tz + half_h_tz

    x0 = int(math.floor(left_tz / TILE_SIZE))
    x1 = int(math.floor((right_tz - 1e-6) / TILE_SIZE))
    y0 = max(0, int(math.floor(top_tz / TILE_SIZE)))
    y1 = min(n - 1, int(math.floor((bottom_tz - 1e-6) / TILE_SIZE)))

    painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform, True)

    missing = 0
    for tx in range(x0, x1 + 1):
        wrapped_x = tx % n
        dst_x = (tx * TILE_SIZE - left_tz) * zoom_scale
        for ty in range(y0, y1 + 1):
            dst_y = (ty * TILE_SIZE - top_tz) * zoom_scale
            # Tiny 0.5px overlap prevents hairline seams at fractional zoom
            dst_rect = QRectF(dst_x, dst_y, tile_draw_px + 0.5, tile_draw_px + 0.5)

            pm = store.get_pixmap(cfg.key, tile_z, wrapped_x, ty)
            if pm is not None and not pm.isNull():
                painter.drawPixmap(dst_rect, pm, QRectF(0, 0, pm.width(), pm.height()))
                continue

            missing += 1
            fb = store.find_fallback_tile(cfg.key, tile_z, wrapped_x, ty)
            if fb is not None:
                fb_pm, u0, v0, uw, vh = fb
                src_rect = QRectF(
                    u0 * fb_pm.width(),
                    v0 * fb_pm.height(),
                    uw * fb_pm.width(),
                    vh * fb_pm.height(),
                )
                painter.drawPixmap(dst_rect, fb_pm, src_rect)
            else:
                # Subtle grid cell placeholder while cold-fetching
                painter.setPen(QColor(255, 255, 255, 16))
                painter.drawRect(dst_rect)

            if request_missing:
                store.request_tile(cfg.key, tile_z, wrapped_x, ty)

    return missing


def _draw_pin(
    painter: "QPainter",
    x: float,
    y: float,
    *,
    is_current: bool,
    badge_text: str = "",
) -> None:
    """Draw a reverse-teardrop Ember pin for the active photo (with optional count)."""
    from PyQt6.QtCore import Qt, QPointF, QRectF
    from PyQt6.QtGui import QBrush, QColor, QFont, QPainterPath, QPen, QRadialGradient

    if is_current:
        head_r = 9.0
        tip_h = 15.0
        fill = QColor(217, 105, 30)  # theme.EMBER
        glow_alpha = 135
        glow_r = 26.0
    else:
        head_r = 5.5
        tip_h = 9.0
        fill = QColor(217, 105, 30, 175)
        glow_alpha = 0
        glow_r = 0.0

    head_cx = float(x)
    head_cy = float(y) - tip_h
    tip = QPointF(float(x), float(y))

    path = QPainterPath()
    path.moveTo(tip)
    path.lineTo(QPointF(head_cx - head_r * 0.72, head_cy + head_r * 0.55))
    path.arcTo(
        QRectF(head_cx - head_r, head_cy - head_r, head_r * 2.0, head_r * 2.0),
        200.0,
        -220.0,
    )
    path.lineTo(tip)
    path.closeSubpath()

    painter.setRenderHint(painter.RenderHint.Antialiasing, True)

    if glow_alpha > 0:
        glow = QRadialGradient(QPointF(head_cx, head_cy + head_r * 0.15), glow_r)
        glow.setColorAt(0.0, QColor(217, 105, 30, glow_alpha))
        glow.setColorAt(0.4, QColor(217, 105, 30, int(glow_alpha * 0.5)))
        glow.setColorAt(1.0, QColor(217, 105, 30, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(QPointF(head_cx, head_cy + head_r * 0.15), glow_r, glow_r)

    painter.setBrush(QBrush(fill))
    painter.setPen(QPen(QColor(255, 255, 255, 230), 1.6))
    painter.drawPath(path)

    if badge_text:
        painter.setPen(QPen(QColor(255, 255, 255)))
        font = QFont(painter.font())
        font.setPointSize(7 if len(badge_text) > 2 else 8)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(head_cx - head_r, head_cy - head_r, head_r * 2.0, head_r * 2.0),
            Qt.AlignmentFlag.AlignCenter,
            badge_text,
        )
    elif is_current:
        # Crisp white inner dot on single-photo current pin
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
        painter.drawEllipse(QPointF(head_cx, head_cy), 3.0, 3.0)


def draw_cluster_pin(
    painter: "QPainter",
    cluster: MapCluster,
    *,
    hovered: bool = False,
    selected: bool = False,
) -> None:
    """Paint a LocateIt-style cluster pin (Ember teardrop for active, circle badge for peers)."""
    from PyQt6.QtCore import Qt, QPointF, QRectF
    from PyQt6.QtGui import QBrush, QColor, QFont, QPen

    if cluster.is_current:
        badge = "99+" if cluster.count > 99 else (str(cluster.count) if cluster.count > 1 else "")
        _draw_pin(painter, cluster.screen_x, cluster.screen_y, is_current=True, badge_text=badge)
        return

    cx = float(cluster.screen_x)
    cy = float(cluster.screen_y)
    base_r = 11.5 if cluster.count > 1 else 8.5
    if hovered or selected:
        base_r += 2.0

    painter.setRenderHint(painter.RenderHint.Antialiasing, True)

    # Subtle drop shadow
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(0, 0, 0, 110)))
    painter.drawEllipse(QPointF(cx, cy + 1.8), base_r + 1.0, base_r + 1.0)

    # Outer highlight ring when hovered/selected
    if hovered or selected:
        ring = QColor(255, 255, 255, 200) if hovered else QColor(217, 105, 30, 220)
        painter.setPen(QPen(ring, 2.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), base_r + 3.0, base_r + 3.0)

    # Main colored circle with crisp white border (LocateIt cluster-pin look)
    painter.setBrush(QBrush(QColor(cluster.color_hex)))
    painter.setPen(QPen(QColor(255, 255, 255, 240), 1.8))
    painter.drawEllipse(QPointF(cx, cy), base_r, base_r)

    label = "99+" if cluster.count > 99 else str(cluster.count)
    painter.setPen(QPen(QColor(255, 255, 255)))
    font = QFont(painter.font())
    font.setBold(True)
    font.setPointSize(7 if len(label) >= 3 else (8 if cluster.count > 1 else 7))
    painter.setFont(font)
    painter.drawText(
        QRectF(cx - base_r, cy - base_r, base_r * 2.0, base_r * 2.0),
        Qt.AlignmentFlag.AlignCenter,
        label,
    )


def hit_test_cluster(
    clusters: Sequence[MapCluster],
    sx: float,
    sy: float,
    *,
    hit_radius: float = 16.0,
) -> Optional[MapCluster]:
    """Return the topmost cluster under screen coordinate (sx, sy), or None."""
    r2 = float(hit_radius) ** 2
    for cluster in reversed(clusters):
        # Current pin's visual head is slightly above its tip
        cy = cluster.screen_y - 10.0 if cluster.is_current else cluster.screen_y
        dx = sx - cluster.screen_x
        dy = sy - cy
        if dx * dx + dy * dy <= r2:
            return cluster
    return None


# ---------------------------------------------------------------------------
# Backwards-compatible synchronous helpers (kept for legacy callers & tests)
# ---------------------------------------------------------------------------


def fetch_tiles_sync(
    zoom: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    cache: TileCache,
    tile_url: str = OSM_TILE_URL,
) -> dict[tuple[int, int], Path]:
    """Fetch tiles in range x0..x1 and y0..y1, returning paths to cached files."""
    results: dict[tuple[int, int], Path] = {}
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            cached = cache.get(zoom, x, y)
            if cached:
                results[(x, y)] = cached
                continue
            url = tile_url.format(z=zoom, x=x, y=y)
            req = urllib.request.Request(url, headers={"User-Agent": OSM_USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                logger.warning("[tile] error fetching tile (%d,%d) at z=%d: %s", x, y, zoom, exc)
                continue
            if len(data) <= BLANK_TILE_MAX_BYTES:
                continue
            if data:
                results[(x, y)] = cache.put(zoom, x, y, data)
    return results


def stitch_tiles(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    tiles: dict[tuple[int, int], Path],
) -> "QPixmap":
    """Stitch a grid of tiles into a single QPixmap."""
    from PyQt6.QtGui import QPainter, QPixmap

    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    w, h = cols * TILE_SIZE, rows * TILE_SIZE
    canvas = QPixmap(w, h)
    canvas.fill()
    painter = QPainter(canvas)
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            src = tiles.get((tx, ty))
            if not src:
                continue
            tile = QPixmap(str(src))
            dx = (tx - x0) * TILE_SIZE
            dy = (ty - y0) * TILE_SIZE
            painter.drawPixmap(dx, dy, tile)
    painter.end()
    return canvas


def render_world_viewport(
    stitched: "QPixmap",
    world_left: float,
    world_top: float,
    view_w: float,
    view_h: float,
    x0: int,
    y0: int,
    out_w: int,
    out_h: int,
) -> "QPixmap":
    """Crop the stitched tiles QPixmap to match the viewport bounding box."""
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QPainter, QPixmap

    crop_x = world_left - x0 * TILE_SIZE
    crop_y = world_top - y0 * TILE_SIZE
    out = QPixmap(out_w, out_h)
    out.fill()
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.drawPixmap(
        QRectF(0, 0, out_w, out_h),
        stitched,
        QRectF(crop_x, crop_y, view_w, view_h),
    )
    painter.end()
    return out


class LocationMapModel:
    """Legacy single-image static tile model (preserved for backwards compatibility)."""

    def __init__(
        self,
        lat: float,
        lon: float,
        cache_dir: Path,
        other_points: Optional[list[tuple[float, float]]] = None,
    ):
        self.lat = lat
        self.lon = lon
        self.zoom = DEFAULT_ZOOM
        self.cache_dir = cache_dir
        self.cache = TileCache(cache_dir / "map")

        cx, cy = lat_lon_to_tile_xy(self.lat, self.lon, self.zoom)
        center_px = cx * TILE_SIZE
        center_py = cy * TILE_SIZE

        self.world_left = center_px - (WIDGET_W / 2)
        self.world_top = center_py - (WIDGET_H / 2)
        self.view_w = WIDGET_W
        self.view_h = WIDGET_H

        x0 = int(math.floor(self.world_left / TILE_SIZE))
        y0 = int(math.floor(self.world_top / TILE_SIZE))
        x1 = int(math.floor((self.world_left + self.view_w - 1) / TILE_SIZE))
        y1 = int(math.floor((self.world_top + self.view_h - 1) / TILE_SIZE))

        tile_paths = fetch_tiles_sync(self.zoom, x0, y0, x1, y1, self.cache)
        stitched = stitch_tiles(x0, y0, x1, y1, tile_paths)
        self.cropped = render_world_viewport(
            stitched,
            self.world_left,
            self.world_top,
            self.view_w,
            self.view_h,
            x0,
            y0,
            WIDGET_W,
            WIDGET_H,
        )

        self.pins: list[tuple[float, float, bool]] = [(WIDGET_W / 2, WIDGET_H / 2, True)]

    def paint_pins(self, painter: "QPainter") -> None:
        for x, y, is_current in self.pins:
            _draw_pin(painter, x, y, is_current=is_current)


def probe_map_tiles_online(timeout: float = 4.0) -> bool:
    """Quick check for map tile network availability."""
    url = OSM_TILE_URL.format(z=0, x=0, y=0)
    req = urllib.request.Request(url, headers={"User-Agent": OSM_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 400
    except Exception:
        return False


def default_map_cache_dir() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "RAWviewer" / "map_tiles"
    elif os.name == "nt":
        app_data = os.environ.get("LOCALAPPDATA") or str(Path.home())
        base = Path(app_data) / "RAWviewer" / "map_tiles"
    else:
        base = Path.home() / ".cache" / "rawviewer" / "map_tiles"
    base.mkdir(parents=True, exist_ok=True)
    return base
