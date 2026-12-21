"""Tests for pure-Qt interactive slippy-tile map engine, clustering, and Album Map UI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import QApplication

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

_APP = QApplication.instance() or QApplication(sys.argv)


class TestSlippyMapEngine(unittest.TestCase):
    def test_mercator_round_trip(self):
        from location_map_engine import lat_lon_to_tile_xy, tile_xy_to_lat_lon

        for lat, lon, z in [
            (0.0, 0.0, 5.0),
            (35.6762, 139.6503, 15.0),
            (-33.8688, 151.2093, 12.5),
            (51.5074, -0.1278, 18.25),
            (64.1466, -21.9426, 8.0),
        ]:
            tx, ty = lat_lon_to_tile_xy(lat, lon, z)
            rlat, rlon = tile_xy_to_lat_lon(tx, ty, z)
            self.assertAlmostEqual(rlat, lat, places=5)
            self.assertAlmostEqual(rlon, lon, places=5)

    def test_cursor_anchored_zoom_preserves_anchor_point(self):
        from location_map_engine import SlippyMapViewport

        vp = SlippyMapViewport(35.6762, 139.6503, 13.0)
        w, h = 400.0, 300.0
        sx, sy = 290.0, 90.0
        before_lat, before_lon = vp.screen_to_lat_lon(sx, sy, w, h)

        changed = vp.zoom_at_screen_point(+1.75, sx, sy, w, h)
        self.assertTrue(changed)
        self.assertAlmostEqual(vp.zoom, 14.75, places=4)

        after_lat, after_lon = vp.screen_to_lat_lon(sx, sy, w, h)
        self.assertAlmostEqual(after_lat, before_lat, places=5)
        self.assertAlmostEqual(after_lon, before_lon, places=5)

    def test_pan_and_fit_bounds(self):
        from location_map_engine import SlippyMapViewport

        vp = SlippyMapViewport(51.5074, -0.1278, 14.0)
        start_lon = vp.center_lon
        # Drag right moves map right -> viewport center moves west (smaller lon)
        vp.pan_by_pixels(64.0, 0.0)
        self.assertLess(vp.center_lon, start_lon)

        pts = [(51.50, -0.15), (51.52, -0.10), (51.51, -0.12)]
        vp.fit_bounds(pts, 400.0, 300.0, padding_px=32.0, max_zoom=16.0)
        for lat, lon in pts:
            sx, sy = vp.lat_lon_to_screen(lat, lon, 400.0, 300.0)
            self.assertGreaterEqual(sx, 20.0)
            self.assertLessEqual(sx, 380.0)
            self.assertGreaterEqual(sy, 20.0)
            self.assertLessEqual(sy, 280.0)

    def test_metric_scale_bar(self):
        from location_map_engine import SlippyMapViewport

        vp_hi = SlippyMapViewport(35.68, 139.65, 16.0)
        px_hi, lbl_hi = vp_hi.scale_bar_metric(max_bar_px=80)
        self.assertGreater(px_hi, 10.0)
        self.assertLessEqual(px_hi, 80.5)
        self.assertTrue(lbl_hi.endswith(" m"), f"Unexpected high-zoom label: {lbl_hi}")

        vp_lo = SlippyMapViewport(35.68, 139.65, 6.0)
        px_lo, lbl_lo = vp_lo.scale_bar_metric(max_bar_px=80)
        self.assertGreater(px_lo, 10.0)
        self.assertTrue(lbl_lo.endswith(" km"), f"Unexpected low-zoom label: {lbl_lo}")

    def test_dynamic_clustering_merges_and_splits_by_zoom(self):
        from location_map_engine import (
            GpsPhotoPoint,
            SlippyMapViewport,
            cluster_points_for_viewport,
            hit_test_cluster,
        )

        pts = [
            GpsPhotoPoint("/a/cur.nef", 35.6812, 139.7671, is_current=True),
            GpsPhotoPoint("/a/near.nef", 35.6813, 139.7672),
            GpsPhotoPoint("/a/far.nef", 35.7100, 139.8107),
        ]

        # Zoomed way out -> all three collapse into 1 cluster anchored on current photo
        vp_out = SlippyMapViewport(35.69, 139.78, 8.0)
        c_out = cluster_points_for_viewport(pts, vp_out, 360.0, 264.0, radius_px=34.0)
        self.assertEqual(len(c_out), 1)
        self.assertEqual(c_out[0].count, 3)
        self.assertTrue(c_out[0].is_current)

        # Zoomed in -> Tokyo Station pair splits from Skytree (~5 km away)
        vp_in = SlippyMapViewport(35.695, 139.788, 13.0)
        c_in = cluster_points_for_viewport(pts, vp_in, 360.0, 264.0, radius_px=30.0)
        self.assertEqual(len(c_in), 2)
        # Current cluster must be painted last (top-most)
        self.assertTrue(c_in[-1].is_current)
        self.assertEqual(c_in[-1].count, 2)

        hit = hit_test_cluster(c_in, c_in[0].screen_x, c_in[0].screen_y)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.cluster_id, c_in[0].cluster_id)

    def test_decode_tile_image_reads_palette_png(self):
        from location_map_engine import decode_tile_image

        src = QImage(32, 24, QImage.Format.Format_ARGB32)
        src.fill(QColor(40, 120, 200))
        from PyQt6.QtCore import QByteArray, QBuffer, QIODevice

        blob = QByteArray()
        buf = QBuffer(blob)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        self.assertTrue(src.save(buf, "PNG"))
        decoded = decode_tile_image(bytes(blob))
        self.assertIsNotNone(decoded)
        self.assertFalse(decoded.isNull())
        self.assertEqual((decoded.width(), decoded.height()), (32, 24))
        pix = decoded.pixelColor(4, 4)
        self.assertGreater(pix.blue(), 150)

        self.assertIsNone(decode_tile_image(b"not-a-tile"))
        self.assertIsNone(decode_tile_image(None))

    def test_tile_cache_style_partitioning_and_ancestor_fallback(self):
        from location_map_engine import AsyncTileStore, TileCache

        with tempfile.TemporaryDirectory() as tmpd:
            cache = TileCache(Path(tmpd))
            p_osm = cache.path_for(12, 100, 200, style="map")
            p_dark = cache.path_for(12, 100, 200, style="dark")
            p_sat = cache.path_for(12, 100, 200, style="satellite")
            self.assertNotEqual(p_osm, p_dark)
            self.assertNotEqual(p_dark, p_sat)

            store = AsyncTileStore(Path(tmpd))
            try:
                # Seed a parent tile at z=10, (x=50, y=60)
                pm = QPixmap(256, 256)
                pm.fill(QColor(40, 60, 80))
                store._pixmaps[("dark", 10, 50, 60)] = pm

                # Child at z=12, (x=201, y=243) -> offset (1/4, 3/4), size (1/4, 1/4)
                fb = store.find_fallback_tile("dark", 12, 201, 243)
                self.assertIsNotNone(fb)
                fb_pm, u0, v0, uw, vh = fb
                self.assertIs(fb_pm, pm)
                self.assertAlmostEqual(u0, 0.25, places=5)
                self.assertAlmostEqual(v0, 0.75, places=5)
                self.assertAlmostEqual(uw, 0.25, places=5)
                self.assertAlmostEqual(vh, 0.25, places=5)
            finally:
                store.close()

    def test_widget_and_album_dialog_offline_render_and_interactions(self):
        from location_map_engine import GpsPhotoPoint, TILE_STYLE_ORDER
        from rawviewer_ui.location_map_overlay import AlbumMapDialog, ImageLocationMapWidget

        with tempfile.TemporaryDirectory() as tmpd:
            w = ImageLocationMapWidget(cache_dir=Path(tmpd))
            # Prevent any network requests by marking offline & seeding synthetic tile
            w._online = True
            pm = QPixmap(256, 256)
            pm.fill(QColor(30, 34, 42))
            w._tile_store._pixmaps[("map", 15, 29106, 12903)] = pm
            w._tile_store.request_tile = lambda *_a, **_kw: None  # offline-safe

            thumb_pm = QPixmap(64, 48)
            thumb_pm.fill(QColor(217, 105, 30))
            w.set_thumbnail_provider(lambda _p, _sz: thumb_pm)

            pts = [
                GpsPhotoPoint("/tmp/a.arw", 35.6812, 139.7671, is_current=True),
                GpsPhotoPoint("/tmp/b.arw", 35.6820, 139.7685),
                GpsPhotoPoint("/tmp/c.arw", 35.6900, 139.7750),
            ]
            w._current_points = pts
            w._canvas.set_points(pts, center_on=(35.6812, 139.7671), zoom=15.0)
            w._coordinate_badge.set_coordinates(35.6812, 139.7671)
            w._coordinate_badge.show()

            # Render mini-card to pixmap (verifies QPainter path without crash)
            shot = w.grab()
            self.assertFalse(shot.isNull())
            self.assertGreater(shot.width(), 300)

            # Cycle through all basemap styles
            seen_styles = [w._canvas.style_key]
            for _ in range(len(TILE_STYLE_ORDER)):
                w._on_cycle_style()
                seen_styles.append(w._canvas.style_key)
            self.assertEqual(set(seen_styles), set(TILE_STYLE_ORDER))

            # Zoom in / out via canvas API
            z0 = w._canvas.viewport.zoom
            w._canvas.zoom_by(+1.0, QPointF(180.0, 132.0))
            self.assertGreater(w._canvas.viewport.zoom, z0)

            # Clicking a pin asks the gallery to show that cluster's photos
            selected: list[list[str]] = []
            w.photos_selected.connect(selected.append)
            single_cluster = next(
                (c for c in w._canvas.clusters if c.count == 1), None
            )
            self.assertIsNotNone(single_cluster)
            w._canvas._handle_cluster_click(single_cluster)
            self.assertEqual(selected, [[single_cluster.members[0].path]])
            self.assertNotIn("dark", TILE_STYLE_ORDER)

            # Pin click from single view must flip view_mode before gallery layout.
            main_src = (_REPO_ROOT / "src" / "main.py").read_text(encoding="utf-8")
            start = main_src.find("def _on_location_map_photos_selected")
            self.assertNotEqual(start, -1)
            handler_src = main_src[start : start + 1800]
            mode_idx = handler_src.find('self.view_mode = "gallery"')
            show_idx = handler_src.find("self._show_gallery_view()")
            self.assertNotEqual(mode_idx, -1)
            self.assertNotEqual(show_idx, -1)
            self.assertLess(mode_idx, show_idx)
            esc_src = main_src[
                main_src.find("def _shortcut_activate_escape") : main_src.find(
                    "def _shortcut_activate_escape"
                )
                + 2200
            ]
            self.assertIn("self._gallery_has_active_top_filters()", esc_src)
            self.assertIn("self._on_top_search_clear_all()", esc_src)

            # AlbumMapDialog renders cleanly and populates sidebar
            dlg = AlbumMapDialog(
                w._tile_store,
                pts,
                initial_style="map",
                thumbnail_provider=lambda _p, _sz: thumb_pm,
            )
            dlg_shot = dlg.grab()
            self.assertFalse(dlg_shot.isNull())
            self.assertIn("3 geotagged photos", dlg._stats_lbl.text())
            dlg.close()
            w.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
