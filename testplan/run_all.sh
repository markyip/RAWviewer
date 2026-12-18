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
  if PYTHONPATH=src $PY "$@"; then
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
  src/rawviewer_core_bridge.py src/raw_sensor_histogram.py src/focus_peaking.py \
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
run "slider specs" testplan/auto/t_slider_specs.py
run "cache semantics" testplan/auto/t_cache_semantics.py
run "dodge & burn" testplan/auto/t_dodge_burn.py
run "brush feather" testplan/auto/t_brush_feather.py
run "gallery closes editor" testplan/auto/t_gallery_closes_editor.py
run "gallery hover prefetch" testplan/auto/t_gallery_hover_prefetch.py
run "editor skip unsupported" testplan/auto/t_editor_skip_unsupported.py
run "adjust loading overlay" testplan/auto/t_adjust_loading_overlay.py
run "adjust copy paste shortcuts" testplan/auto/t_adjust_copy_paste_shortcuts.py
run "adjust workflow restore" testplan/auto/t_adjust_workflow_restore.py
run "dodge & burn reset" testplan/auto/t_dodge_burn_reset.py
run "dodge & burn undo" testplan/auto/t_dodge_burn_undo.py
run "spot heal" testplan/auto/t_spot_heal.py
run "dodge & burn brush wheel" testplan/auto/t_dodge_burn_brush_wheel.py
run "filmstrip hidden in editor" testplan/auto/t_filmstrip_editor_hidden.py
run "search bar animation" testplan/auto/t_search_bar_animation.py
run "gpu return_linear" testplan/auto/t_gpu_return_linear.py
run "edit GPU policy" testplan/auto/t_edit_gpu_policy.py
run "startup splash copy" testplan/auto/t_splash_copy.py
run "release update what's new" testplan/auto/t_release_update_notes.py
run "banded worker cap" testplan/auto/t_banded_workers.py
run "share payload" testplan/auto/t_share_payload.py
run "share to AI agent" testplan/auto/t_share_agent.py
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
run "tap-to-paint + eraser reach" testplan/auto/t_tap_to_paint.py
run "mask layers (Phase 0 perf spike)" testplan/auto/t_mask_layers.py
run "masks tab cleanup + invert scope" testplan/auto/t_masks_ui_cleanup.py testplan/auto/t_mask_edition_gating.py
run "HE/HE* NEF editing" testplan/auto/t_he_nef_editing.py
run "mask layers drag-time throttling" testplan/auto/t_mask_layers_drag_throttle.py
run "mask layers XMP persistence" testplan/auto/t_mask_layers_xmp.py testplan/auto/t_mask_groups.py testplan/auto/t_mask_delete_key.py testplan/auto/t_mask_group_ui.py testplan/auto/t_mask_invert_and_reset.py testplan/auto/t_mask_visibility_and_groups.py testplan/auto/t_mask_brush_mirror.py testplan/auto/t_ai_mask_busy_dialog.py testplan/auto/t_mask_stroke_cost.py testplan/auto/t_mask_group_undo.py testplan/auto/t_mask_undo.py testplan/auto/t_mask_banded_position.py testplan/auto/t_down_key_discard.py testplan/auto/t_gallery_new_file.py testplan/auto/t_gallery_thumb_recovery.py testplan/auto/t_high_bit_raster_edit.py testplan/auto/t_visited_edit_bake.py testplan/auto/t_full_image_cache_budget.py testplan/auto/t_worker_no_qpixmap.py testplan/auto/t_raw_slot_accounting.py
run "masks panel (headless UI)" testplan/auto/t_masks_panel.py
run "camera profile apply" testplan/auto/t_camera_profile_apply.py
run "camera profile decode signature" testplan/auto/t_profile_decode_signature.py
run "colorchecker auto-detect (cv2.mcc)" testplan/auto/t_colorchecker_autodetect.py
run "AI masks (raw_ai_masks)" testplan/auto/t_ai_masks.py testplan/auto/t_ai_af_prior.py testplan/auto/t_depth_blur.py
run "v3.2 AI / Upscale / Cold Tiles / i18n / People upgrades" testplan/auto/t_v32_upgrades.py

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
