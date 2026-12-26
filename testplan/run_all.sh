#!/bin/bash
# Run the RAWviewer automated test plan. See testplan/TEST_PLAN.md.
#   ./testplan/run_all.sh          full run (invariants + golden parity + perf)
#   ./testplan/run_all.sh --fast   invariant suites only (< 30s, no golden files)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FAST=0
[ "${1:-}" = "--fast" ] && FAST=1

PY="pixi run python3"
FAILED=()

run() {
  local name="$1"; shift
  echo ""
  echo "=== $name ==="
  # A suite may list several test files. `python a.py b.py` only runs a.py
  # (the rest become its argv), which silently skipped 23 files; run each.
  local all_py=1 f ok=1
  for f in "$@"; do [[ "$f" == *.py ]] || all_py=0; done
  if [[ $all_py -eq 1 && $# -gt 1 ]]; then
    for f in "$@"; do
      PYTHONPATH=src $PY "$f" || { echo "    ^ FAILED: $f"; ok=0; }
    done
  else
    PYTHONPATH=src $PY "$@" || ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    echo "--- $name: OK"
  else
    echo "--- $name: FAILED"
    FAILED+=("$name")
  fi
}

run "compile check" -m py_compile \
  src/main.py src/fast_raw_decode.py src/unified_image_processor.py \
  src/raw_pv2012.py src/raw_adjustments.py src/raw_edit_pipeline.py \
  src/image_cache.py src/image_load_manager.py src/gpu_raw_processor.py \
  src/perf_metrics.py src/enhanced_raw_processor.py src/common_image_loader.py src/torch_bootstrap.py \
  src/raw_detail_enhance.py src/raw_tone_recovery.py src/edit_gpu_policy.py \
  src/raw_auto_adjust.py src/raw_lut.py src/display_brightness.py src/memory_pressure.py \
  src/xmp_catalog.py src/raw_jpeg_pairing.py src/export_options.py \
  src/rawviewer_ui/export_options_dialog.py src/rawviewer_ui/adjust_panel.py \
  src/startup_splash.py src/color_calibration.py src/dpreview_samples.py \
  src/rawviewer_ui/color_calibration_dialog.py src/rawviewer_ui/color_checker_overlay.py \
  src/rawviewer_core_bridge.py src/rawviewer_meta_bridge.py src/metadata_backend.py src/raw_sensor_histogram.py src/focus_peaking.py \
  src/quick_ev_preview.py src/burst_sharpness.py src/card_ingest.py \
  src/raw_lens_correction.py src/raw_transform.py src/focus_stacking.py \
  src/raw_stitching.py src/rawviewer_ui/hdr_panorama_dialog.py \
  src/rawviewer_ui/merge_tuning.py src/share_payload.py src/macos_share.py \
  src/rawviewer_mcp/server.py src/rawviewer_mcp/service.py \
  src/rawviewer_mcp/paths.py src/rawviewer_mcp/adjustments.py src/rawviewer_mcp/preview.py \
  src/rawviewer_share_agent.py src/rawviewer_ui/share_agent_dialog.py \
  src/apple_vision_masks.py src/raw_ai_masks.py src/onnx_realesrgan.py \
  src/cold_edited_tile_regen.py src/i18n.py src/people_clustering.py \
  src/rawviewer_ui/people_dialog.py src/rawviewer_ui/export_options_dialog.py

run "tone engine invariants" testplan/auto/t_tone_engine.py
run "auto tone estimator" testplan/auto/t_auto_tone.py
run "edit-base decode params" testplan/auto/t_edit_base_decode_params.py
run "xmp round-trip" testplan/auto/t_xmp_roundtrip.py
run "xmp catalog" testplan/auto/t_xmp_catalog.py
run "mcp tools (headless)" testplan/auto/t_mcp_tools.py
run "raw jpeg pairing" testplan/auto/t_raw_jpeg_pairing.py
run "export options" testplan/auto/t_export_options.py
run "exported photos keep the camera information" testplan/auto/t_export_metadata.py
run "native metadata library" testplan/auto/t_rust_metadata.py
run "done without a library" testplan/auto/t_fewer_libraries.py testplan/auto/t_macos_unused_libraries.py testplan/auto/t_unused_library_stubs.py
run "saved edits survive what goes on around them" testplan/auto/t_edit_storage.py
run "next RAW decoded while editing" testplan/auto/t_edit_next_photo_ready.py
run "Chinese and Japanese label font" testplan/auto/t_cjk_ui_font.py
run "slider specs" testplan/auto/t_slider_specs.py
run "cache semantics" testplan/auto/t_cache_semantics.py
run "dodge & burn" testplan/auto/t_dodge_burn.py
run "brush feather" testplan/auto/t_brush_feather.py
run "gallery closes editor" testplan/auto/t_gallery_closes_editor.py
run "gallery hover prefetch" testplan/auto/t_gallery_hover_prefetch.py
run "editor skip unsupported" testplan/auto/t_editor_skip_unsupported.py
run "adjust loading overlay" testplan/auto/t_adjust_loading_overlay.py
run "gallery return keeps fit" testplan/auto/t_gallery_return_keeps_fit.py
run "full decode slot leak" testplan/auto/t_full_decode_slot_leak.py
run "AI models on demand" testplan/auto/t_ai_models_on_demand.py
run "Windows installer" testplan/auto/t_windows_installer.py
run "AI CUDA runtime" testplan/auto/t_ai_cuda_runtime.py
run "AI features free card memory for each other" testplan/auto/t_ai_make_room.py
run "GPU RAW without toolkit" testplan/auto/t_gpu_raw_no_toolkit.py
run "adjust copy paste shortcuts" testplan/auto/t_adjust_copy_paste_shortcuts.py
run "paste edits to several photos" testplan/auto/t_batch_paste_settings.py
run "crop swap, ratios, Space pan" testplan/auto/t_crop_controls.py
run "film negative, crop suggestions, fog, even color" testplan/auto/t_film_crop_depth_looks.py
run "16-bit pictures open at their own brightness" testplan/auto/t_high_bit_raster_brightness.py
run "histogram drag, double-click reset" testplan/auto/t_direct_adjust.py
run "look hover preview, own presets" testplan/auto/t_looks_preview_and_presets.py
run "micro-interactions" testplan/auto/t_micro_interactions.py
run "adjust workflow restore" testplan/auto/t_adjust_workflow_restore.py
run "dodge & burn reset" testplan/auto/t_dodge_burn_reset.py
run "dodge & burn undo" testplan/auto/t_dodge_burn_undo.py
run "spot heal" testplan/auto/t_spot_heal.py
run "dodge & burn brush wheel" testplan/auto/t_dodge_burn_brush_wheel.py
run "filmstrip hidden in editor" testplan/auto/t_filmstrip_editor_hidden.py
run "filmstrip tile of the open photo" testplan/auto/t_filmstrip_own_tile.py
run "search bar animation" testplan/auto/t_search_bar_animation.py
run "gpu return_linear" testplan/auto/t_gpu_return_linear.py
run "edit GPU policy" testplan/auto/t_edit_gpu_policy.py
run "edit-base stash highlight comparison" testplan/auto/t_edit_base_stash_highlights.py
run "phase A export and refine" testplan/auto/t_phase_a_export_refine.py
run "startup splash copy" testplan/auto/t_splash_copy.py
run "release update what's new" testplan/auto/t_release_update_notes.py
run "banded worker cap" testplan/auto/t_banded_workers.py
run "share payload" testplan/auto/t_share_payload.py
run "share to AI agent" testplan/auto/t_share_agent.py
run "share to AI agent: server and launching" testplan/auto/t_ai_share_connection.py
run "AI edit of a whole folder" testplan/auto/t_ai_folder_edit.py
run "uninstall and clear cache" testplan/auto/t_uninstallers.py
run "photos in folders named in other alphabets" testplan/auto/t_folder_names.py
run "memory tier overlay" testplan/auto/t_memory_tier_overlay.py
run "half decode return_linear" testplan/auto/t_half_decode_return_linear.py
run "shadow edge-aware damp" testplan/auto/t_shadow_edge_aware_damp.py
run "shadow smoothed ratio" testplan/auto/t_shadow_smoothed_ratio.py
run "channel tone curve (RGB Standard mode)" testplan/auto/t_channel_tone_curve.py
run "gallery thumbnail cold-decode perf" testplan/auto/t_gallery_thumb_perf.py
run "detail enhance (sharpness/clarity/defringe) perf" testplan/auto/t_detail_enhance_perf.py
run "CR3 preview extraction perf" testplan/auto/t_cr3_preview_perf.py
run "EXIF cache read concurrency" testplan/auto/t_exif_cache_concurrency.py
run "Unsupported RAW editing & export fallback" testplan/auto/t_nef_he_editing_export.py
run "Unsupported RAW thumbnail preservation" testplan/auto/t_he_nef_thumbnail.py
run "full-res decode dedup" testplan/auto/t_full_decode_dedup.py
run "JPEG launch load (no interim suppress)" testplan/auto/t_jpeg_launch_load.py
run "redundant full re-display" testplan/auto/t_redundant_full_redisplay.py
run "capture-time-only sort" testplan/auto/t_capture_time_only_sort.py
run "resolution crossfade decision" testplan/auto/t_resolution_crossfade_decision.py
run "RAW pipeline optimizations & fixes" testplan/auto/t_raw_pipeline_optimizations.py
run "Browse RAW highlight neutralization" testplan/auto/t_browse_highlight_neutralize.py
run "16-bit display preview" testplan/auto/t_display_highbit_preview.py
run "3.1 audit bug fixes" testplan/auto/t_audit_bugfixes.py
run "Rust core & new culling/ingest features" testplan/auto/t_rust_core_and_features.py
run "LibRaw latest runtime optimizations" testplan/auto/t_libraw_optimizations.py
run "Interactive pure-Qt slippy map & clusters" testplan/auto/t_slippy_location_map.py
run "Focus stacking" testplan/auto/t_focus_stacking.py
run "HDR per-image weights" testplan/auto/t_hdr_per_image_weights.py
run "Merge dialog live tuning" testplan/auto/t_merge_tuning.py
run "Panorama & HDR stitch fixes" testplan/auto/t_stitch_fixes.py
run "Merge & distortion correction fixes" testplan/auto/t_merge_and_distortion_fixes.py
run "macOS share & oriented JPEG payload" testplan/auto/t_macos_share.py
run "Real-ESRGAN x2 upscale" testplan/auto/t_realesrgan_upscale.py
run "adjust panel tabs" testplan/auto/t_adjust_panel_tabs.py
run "adjust panel dock left/right" testplan/auto/t_adjust_panel_dock.py
run "adjust section defaults" testplan/auto/t_adjust_section_defaults.py
run "slider wheel axis" testplan/auto/t_slider_wheel_axis.py
run "transform distortion + anamorphic" testplan/auto/t_transform_distortion.py testplan/auto/t_anamorphic_masks.py
run "mask brush arm/disarm" testplan/auto/t_mask_brush_arm.py
run "undo / redo steps" testplan/auto/t_undo_steps.py
run "brush ring off image" testplan/auto/t_brush_ring_off_image.py
run "armed tool blocks window resize" testplan/auto/t_tool_blocks_window_resize.py
run "gradient handles" testplan/auto/t_gradient_handles.py
run "mask create row and settings" testplan/auto/t_mask_create_row_and_settings.py
run "adjust panel rows never squeeze" testplan/auto/t_adjust_panel_no_squeeze.py
run "tap-to-paint + eraser reach" testplan/auto/t_tap_to_paint.py
run "mask layers (Phase 0 perf spike)" testplan/auto/t_mask_layers.py
run "masks tab cleanup + invert scope" testplan/auto/t_masks_ui_cleanup.py testplan/auto/t_mask_edition_gating.py
run "HE/HE* NEF editing" testplan/auto/t_he_nef_editing.py
run "mask layers drag-time throttling" testplan/auto/t_mask_layers_drag_throttle.py
run "mask layers XMP persistence" testplan/auto/t_mask_layers_xmp.py testplan/auto/t_mask_groups.py testplan/auto/t_mask_delete_key.py testplan/auto/t_mask_group_ui.py testplan/auto/t_mask_invert_and_reset.py testplan/auto/t_mask_visibility_and_groups.py testplan/auto/t_mask_brush_mirror.py testplan/auto/t_ai_mask_busy_dialog.py testplan/auto/t_mask_stroke_cost.py testplan/auto/t_mask_group_undo.py testplan/auto/t_mask_undo.py testplan/auto/t_mask_banded_position.py testplan/auto/t_down_key_discard.py testplan/auto/t_gallery_new_file.py testplan/auto/t_gallery_thumb_recovery.py testplan/auto/t_high_bit_raster_edit.py testplan/auto/t_visited_edit_bake.py testplan/auto/t_full_image_cache_budget.py testplan/auto/t_worker_no_qpixmap.py testplan/auto/t_raw_slot_accounting.py
run "masks panel (headless UI)" testplan/auto/t_masks_panel.py
run "camera profile apply" testplan/auto/t_camera_profile_apply.py
run "WB Temperature direction (Lightroom)" testplan/auto/t_wb_temperature_direction.py
run "camera profile decode signature" testplan/auto/t_profile_decode_signature.py
run "colorchecker auto-detect (cv2.mcc)" testplan/auto/t_colorchecker_autodetect.py
run "AI masks (raw_ai_masks)" testplan/auto/t_ai_masks.py testplan/auto/t_ai_af_prior.py testplan/auto/t_depth_blur.py
run "v3.2 AI / Upscale / Cold Tiles / i18n / People upgrades" testplan/auto/t_v32_upgrades.py
# Suites that existed but were never listed here (found 2026-12-19).
run "shortcut tooltips / cheat sheet" testplan/auto/t_shortcut_tooltips.py
run "lite packaging (no torch, opencv-contrib)" testplan/auto/t_lite_packaging_no_torch.py
run "RAW colour: viewer vs Adjust (per camera)" testplan/auto/t_raw_color_before_after.py
run "local shadows (texture kept)" testplan/auto/t_local_shadows.py
run "noise reduction stack (multi-frame)" testplan/auto/t_noise_stacking.py
run "merge failure / cancel / timeout" testplan/auto/t_merge_failure_timeout.py
run "XMP interop with Lightroom/ACR sidecars" testplan/auto/t_xmp_adobe_interop.py
run "camera match (Adjust starts from camera tone)" testplan/auto/t_camera_match.py
run "photos and edits survive (import, export, sidecars, delete)" testplan/auto/t_data_safety.py
run "Card ingest filters (rating, protect, label, type)" testplan/auto/t_card_ingest_filters.py
run "Duplicate finder (identical, same picture, near)" testplan/auto/t_duplicate_finder.py
run "Performance followups and native parity" testplan/auto/t_perf_followups.py
run "Rust edit kernels parity & stage cache" testplan/auto/t_rust_edit_kernels.py
run "Gallery navigation & queue scheduling" testplan/auto/t_gallery_navigation_improvements.py
run "Gallery zoom steps" testplan/auto/t_gallery_zoom_steps.py testplan/auto/t_gallery_zoom.py
run "Rust depth, gain, masks, denoise and DNG parity" testplan/auto/t_rust_edit_pixels.py
run "Rust kernel setup race" testplan/auto/t_rust_kernel_setup_race.py
run "Rust mask, gradient, tone, heat map and clip parity" testplan/auto/t_rust_mask_kernels.py
run "accessible names" testplan/auto/t_accessible_names.py
run "batch rename" testplan/auto/t_batch_rename.py
run "card import dialog" testplan/auto/t_card_import_dialog.py
run "card ingest copies" testplan/auto/t_card_ingest_copies.py
run "color edge cases" testplan/auto/t_color_edge_cases.py
run "color profiles" testplan/auto/t_color_profiles.py
run "connected features" testplan/auto/t_connected_features.py
run "discard undo" testplan/auto/t_discard_undo.py
run "export size" testplan/auto/t_export_size.py
run "hdr photos" testplan/auto/t_hdr_photos.py
run "perf buffer pool" testplan/auto/t_perf_buffer_pool.py
run "photo health" testplan/auto/t_photo_health.py
run "photo info" testplan/auto/t_photo_info.py
run "rust merged steps" testplan/auto/t_rust_merged_steps.py
run "subfolders" testplan/auto/t_subfolders.py
run "safe print unicode" testplan/auto/t_safe_print.py
run "gallery tile overlay" testplan/auto/t_gallery_tile_overlay.py
run "view rotation" testplan/auto/t_view_rotation.py
run "webp and error notice" testplan/auto/t_webp_and_error_notice.py
run "Rust color grading, point color, grain and texture parity" testplan/auto/t_rust_effect_kernels.py testplan/auto/t_rust_image_kernels.py
run "rust filter kernels" testplan/auto/t_rust_filter_kernels.py
run "rust highlight rebuild" testplan/auto/t_rust_highlight_rebuild.py testplan/auto/t_rust_demosaic.py
run "turning pictures upright" testplan/auto/t_orientation_turns.py
run "build refuses a missing or outdated Rust core" testplan/auto/t_build_rust_core.py
run "damaged lossless NEFs are noticed" testplan/auto/t_nikon_check.py
run "own ARW, NEF and DNG reader" testplan/auto/t_sensor_decode.py
run "X-Trans and automatic white balance" testplan/auto/t_xtrans.py
run "photo shapes and JPEG tiles" testplan/auto/t_photo_shapes.py
run "gallery scrolling stays cheap" testplan/auto/t_gallery_scroll_cost.py
run "FlashRaw gives LibRaw's pictures" testplan/auto/t_flashraw_unpack.py
run "showing a RAW picture does not loop through fit" testplan/auto/t_rgb_buffer_fit_loop.py
run "Gallery and single-image browsing" testplan/auto/t_browse_nav_gallery_perf.py
run "Smart Object refine" testplan/auto/t_smart_object_refine.py
run "Linear DNG (noise stack + AI denoise export)" testplan/auto/t_linear_dng.py
run "AI denoise for JPEG/HEIC + HEIF edit base" testplan/auto/t_raster_ai_denoise.py
run "Smart Search OCR + hybrid ranking" testplan/auto/t_search_ocr_hybrid.py
run "Multilingual search (SigLIP 2)" testplan/auto/t_siglip2_search.py
run "Windows integration (Open with, Share, DPI, CI)" testplan/auto/t_windows_integration.py testplan/auto/t_windows_snap.py
run "Vectorscope + Fujifilm AF point" testplan/auto/t_vectorscope.py
run "golden spiral guide" testplan/auto/t_golden_spiral_grid.py
run "X-Trans RAF compatibility" testplan/auto/t_xtrans_raf.py
run "dev/app LibRaw + macOS minimum alignment" testplan/auto/t_build_alignment.py
run "Vision subject masks after face analysis" testplan/auto/t_vision_after_faces.py
run "smart subject fusion" testplan/auto/t_smart_subject_fusion.py
run "zoom / pan gestures" testplan/auto/t_zoom_pan_gestures.py testplan/auto/t_viewport_backend.py
run "macOS system share picker" testplan/auto/t_macos_system_share_picker.py
run "async auto-sort + face detection" testplan/auto/t_async_autosort_face.py
run "grade, grain, dust, mask edges, versions, favorites, upright" testplan/auto/t_grade_grain_texture.py testplan/auto/t_mask_edges.py testplan/auto/t_dust_spots.py testplan/auto/t_versions.py testplan/auto/t_favorites.py testplan/auto/t_guided_upright.py
run "previously unregistered suites" testplan/auto/t_adjust_adaptive_edge.py testplan/auto/t_adjust_section_order.py testplan/auto/t_ai_denoise_gating.py testplan/auto/t_app_settings.py testplan/auto/t_auto_straighten.py testplan/auto/t_brush_resize_gesture.py testplan/auto/t_chrome_icons.py testplan/auto/t_camera_calibration_settings.py testplan/auto/t_color_calibration.py testplan/auto/t_color_labels_complete.py testplan/auto/t_color_mixer_shadows.py testplan/auto/t_coreml_multiarray_bridge.py testplan/auto/t_crop_overlay.py testplan/auto/t_custom_models_and_unified_ai.py testplan/auto/t_display_brightness.py testplan/auto/t_dpreview_samples.py testplan/auto/t_edit_base_max_edge.py testplan/auto/t_effects_vignette_dehaze.py testplan/auto/t_face_masks_and_blink.py testplan/auto/t_gallery_context_menu.py testplan/auto/t_gallery_hover_expand.py testplan/auto/t_gallery_scroll_date_bubble.py testplan/auto/t_gallery_search_overlay_and_timeline.py testplan/auto/t_gaps_and_mask_fixes.py testplan/auto/t_hdr_motion_deghost.py testplan/auto/t_hold_to_paint.py testplan/auto/t_hsl_correctness.py testplan/auto/t_libraw_cache_stamp.py testplan/auto/t_lightroom_masking.py testplan/auto/t_lut_cube.py testplan/auto/t_macos_open_dialog.py testplan/auto/t_mask_alpha_store_res.py testplan/auto/t_memory_pressure_backoff.py testplan/auto/t_module_import_smoke.py testplan/auto/t_move_resilience.py testplan/auto/t_params_supported_user_wb.py testplan/auto/t_qt_translator_fallback.py testplan/auto/t_pv2012_preview_lite.py testplan/auto/t_queue_reprioritise.py testplan/auto/t_range_masks.py testplan/auto/t_review_fixes.py testplan/auto/t_sidecar_progressive.py testplan/auto/t_unpack_stash_lru.py testplan/auto/t_wb_picker_coords.py testplan/auto/t_xmp_root_cache.py testplan/auto/t_xmp_adobe_namespace.py

if [ "$FAST" = "0" ]; then
  # Perf first: it must measure on a quiet machine, not one still hot from
  # the parity gate's 24-file decode workload (measured +15-30% noise when
  # run immediately after).
  run "perf baseline" testplan/auto/t_perf_baseline.py
  run "wb sanity (golden)" testplan/auto/t_wb_sanity.py
  run "color parity gate (golden)" scripts/test/fast_raw_decode_parity_gate.py
fi

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "ALL SUITES PASSED"
  exit 0
fi
echo "FAILED SUITES: ${FAILED[*]}"
exit 1
