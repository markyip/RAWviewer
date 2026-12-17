//! Hybrid Rust compute core for RAWviewer.
//!
//! Zero external crate dependencies: builds completely offline on macOS, Windows,
//! Linux, and Android NDK, exporting a stable C ABI consumed via Python `ctypes`
//! (automatically releasing the GIL) and reusable from Android via JNI/UniFFI.

use std::slice;
use std::thread;

const CORE_ABI_VERSION: u32 = 1;

#[inline]
fn resolve_threads(requested: u32, rows: usize) -> usize {
    let hw = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let max_t = if requested == 0 {
        hw.min(8)
    } else {
        (requested as usize).min(16)
    };
    max_t.max(1).min(rows.max(1))
}

#[no_mangle]
pub extern "C" fn rv_core_version() -> u32 {
    CORE_ABI_VERSION
}

/// Apply 4 per-channel 65536-entry uint16 LUTs to a 2x2 Bayer mosaic.
/// `pattern` is [p00, p01, p10, p11] (each 0..3).
/// Output is bit-identical to `fast_raw_decode._scale_luts` per-phase gather.
#[no_mangle]
pub unsafe extern "C" fn rv_scale_bayer_u16(
    src_ptr: *const u16,
    dst_ptr: *mut u16,
    h: usize,
    w: usize,
    pattern_ptr: *const i32,
    lut0_ptr: *const u16,
    lut1_ptr: *const u16,
    lut2_ptr: *const u16,
    lut3_ptr: *const u16,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || pattern_ptr.is_null()
        || lut0_ptr.is_null()
        || lut1_ptr.is_null()
        || lut2_ptr.is_null()
        || lut3_ptr.is_null()
        || h == 0
        || w == 0
    {
        return -1;
    }

    let pat = slice::from_raw_parts(pattern_ptr, 4);
    let luts: [&[u16]; 4] = [
        slice::from_raw_parts(lut0_ptr, 65536),
        slice::from_raw_parts(lut1_ptr, 65536),
        slice::from_raw_parts(lut2_ptr, 65536),
        slice::from_raw_parts(lut3_ptr, 65536),
    ];
    let p00 = (pat[0] as usize).min(3);
    let p01 = (pat[1] as usize).min(3);
    let p10 = (pat[2] as usize).min(3);
    let p11 = (pat[3] as usize).min(3);
    let l00 = luts[p00];
    let l01 = luts[p01];
    let l10 = luts[p10];
    let l11 = luts[p11];

    let src = slice::from_raw_parts(src_ptr, h * w);
    let dst = slice::from_raw_parts_mut(dst_ptr, h * w);
    let threads = resolve_threads(n_threads, h);
    // Keep chunk height even so row 0 of every chunk preserves CFA parity.
    let mut rows_per_chunk = (h + threads - 1) / threads;
    if rows_per_chunk % 2 != 0 {
        rows_per_chunk += 1;
    }
    let chunk_elems = rows_per_chunk * w;

    thread::scope(|s| {
        for (idx, dst_chunk) in dst.chunks_mut(chunk_elems).enumerate() {
            let start = idx * chunk_elems;
            let src_chunk = &src[start..start + dst_chunk.len()];
            let chunk_rows = dst_chunk.len() / w;
            s.spawn(move || {
                for y in 0..chunk_rows {
                    let row_off = y * w;
                    let srow = &src_chunk[row_off..row_off + w];
                    let drow = &mut dst_chunk[row_off..row_off + w];
                    let (le, lo) = if (y & 1) == 0 { (l00, l01) } else { (l10, l11) };
                    let mut x = 0usize;
                    let w2 = w & !1;
                    while x < w2 {
                        // SAFETY: u16 index is always in 0..65536, x+1 < w.
                        unsafe {
                            *drow.get_unchecked_mut(x) =
                                *le.get_unchecked(*srow.get_unchecked(x) as usize);
                            *drow.get_unchecked_mut(x + 1) =
                                *lo.get_unchecked(*srow.get_unchecked(x + 1) as usize);
                        }
                        x += 2;
                    }
                    if x < w {
                        unsafe {
                            *drow.get_unchecked_mut(x) =
                                *le.get_unchecked(*srow.get_unchecked(x) as usize);
                        }
                    }
                }
            });
        }
    });
    0
}

/// Multi-threaded 16-bit -> 8-bit LUT lookup (e.g. dcraw BT.709 `_gamma_lut8`).
#[no_mangle]
pub unsafe extern "C" fn rv_gamma_u16_to_u8(
    src_ptr: *const u16,
    dst_ptr: *mut u8,
    count: usize,
    lut_ptr: *const u8,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || lut_ptr.is_null() || count == 0 {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, count);
    let dst = slice::from_raw_parts_mut(dst_ptr, count);
    let lut = slice::from_raw_parts(lut_ptr, 65536);
    let threads = resolve_threads(n_threads, (count / 65536).max(1));
    let chunk = (count + threads - 1) / threads;

    thread::scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &src[start..start + dchunk.len()];
            s.spawn(move || {
                for (d, &v) in dchunk.iter_mut().zip(schunk.iter()) {
                    *d = unsafe { *lut.get_unchecked(v as usize) };
                }
            });
        }
    });
    0
}

/// Fused multi-threaded half-size Bayer decode:
/// black-subtract + WB scale + G average + 3x3 camera->sRGB matrix + optional BT.709 u8 LUT.
/// When `return_linear != 0`, writes uint16 RGB to `dst_u16_ptr`; otherwise writes uint8 RGB to `dst_u8_ptr`.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_half_decode(
    mosaic_ptr: *const u16,
    h: usize,
    w: usize,
    pattern_ptr: *const i32,
    black_ptr: *const f64,
    scale_mul_ptr: *const f64,
    rgb_cam_ptr: *const f32,
    glut_ptr: *const u8,
    dst_u8_ptr: *mut u8,
    dst_u16_ptr: *mut u16,
    return_linear: i32,
    n_threads: u32,
) -> i32 {
    if mosaic_ptr.is_null()
        || pattern_ptr.is_null()
        || black_ptr.is_null()
        || scale_mul_ptr.is_null()
        || rgb_cam_ptr.is_null()
        || h == 0
        || w == 0
    {
        return -1;
    }
    if return_linear == 0 && (glut_ptr.is_null() || dst_u8_ptr.is_null()) {
        return -1;
    }
    if return_linear != 0 && dst_u16_ptr.is_null() {
        return -1;
    }

    let mosaic = slice::from_raw_parts(mosaic_ptr, h * w);
    let pat = slice::from_raw_parts(pattern_ptr, 4);
    let black = slice::from_raw_parts(black_ptr, 4);
    let scale = slice::from_raw_parts(scale_mul_ptr, 4);
    let m = slice::from_raw_parts(rgb_cam_ptr, 9);

    let h2 = (h + 1) / 2;
    let w2 = (w + 1) / 2;

    // Locate R, B, and G position offsets inside the 2x2 block.
    let mut r_pos: Option<(usize, usize, usize)> = None;
    let mut b_pos: Option<(usize, usize, usize)> = None;
    let mut g_pos: [(usize, usize, usize); 2] = [(0, 0, 1); 2];
    let mut g_cnt = 0usize;
    for dy in 0..2 {
        for dx in 0..2 {
            let ci = pat[dy * 2 + dx] as usize;
            if ci == 0 {
                r_pos = Some((dy, dx, ci));
            } else if ci == 2 {
                b_pos = Some((dy, dx, ci));
            } else if g_cnt < 2 {
                g_pos[g_cnt] = (dy, dx, ci.min(3));
                g_cnt += 1;
            }
        }
    }
    let (r_dy, r_dx, r_ci) = match r_pos {
        Some(v) => v,
        None => return -2,
    };
    let (b_dy, b_dx, b_ci) = match b_pos {
        Some(v) => v,
        None => return -2,
    };
    if g_cnt == 0 {
        return -2;
    }

    let r_sc = scale[r_ci];
    let r_beta = -black[r_ci] * scale[r_ci];
    let b_sc = scale[b_ci];
    let b_beta = -black[b_ci] * scale[b_ci];
    let (g0_dy, g0_dx, g0_ci) = g_pos[0];
    let g0_sc = scale[g0_ci];
    let g0_beta = -black[g0_ci] * scale[g0_ci];
    let (g1_dy, g1_dx, g1_ci) = g_pos[1];
    let g1_sc = scale[g1_ci];
    let g1_beta = -black[g1_ci] * scale[g1_ci];

    let m00 = m[0];
    let m01 = m[1];
    let m02 = m[2];
    let m10 = m[3];
    let m11 = m[4];
    let m12 = m[5];
    let m20 = m[6];
    let m21 = m[7];
    let m22 = m[8];

    #[inline(always)]
    fn sample_sat(mosaic: &[u16], h: usize, w: usize, y: usize, x: usize, sc: f64, beta: f64) -> f32 {
        let raw = if y < h && x < w {
            unsafe { *mosaic.get_unchecked(y * w + x) as f64 }
        } else {
            0.0f64
        };
        let v = raw * sc + beta;
        v.clamp(0.0, 65535.0).round_ties_even() as f32
    }

    let threads = resolve_threads(n_threads, h2);
    let rows_per_chunk = (h2 + threads - 1) / threads;

    if return_linear != 0 {
        let dst = slice::from_raw_parts_mut(dst_u16_ptr, h2 * w2 * 3);
        let chunk_elems = rows_per_chunk * w2 * 3;
        thread::scope(|s| {
            for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
                let y_start = ci * rows_per_chunk;
                let y_len = dchunk.len() / (w2 * 3);
                s.spawn(move || {
                    for ly in 0..y_len {
                        let y2 = y_start + ly;
                        let my = y2 * 2;
                        let row_out = &mut dchunk[ly * w2 * 3..(ly + 1) * w2 * 3];
                        for x2 in 0..w2 {
                            let mx = x2 * 2;
                            let rv = sample_sat(mosaic, h, w, my + r_dy, mx + r_dx, r_sc, r_beta);
                            let bv = sample_sat(mosaic, h, w, my + b_dy, mx + b_dx, b_sc, b_beta);
                            let gv = if g_cnt == 1 {
                                sample_sat(mosaic, h, w, my + g0_dy, mx + g0_dx, g0_sc, g0_beta)
                            } else {
                                let g0 = sample_sat(mosaic, h, w, my + g0_dy, mx + g0_dx, g0_sc, g0_beta);
                                let g1 = sample_sat(mosaic, h, w, my + g1_dy, mx + g1_dx, g1_sc, g1_beta);
                                ((g0 + g1) * 0.5).round_ties_even()
                            };
                            let o0 = (m00 * rv + m01 * gv + m02 * bv).clamp(0.0, 65535.0).round_ties_even() as u16;
                            let o1 = (m10 * rv + m11 * gv + m12 * bv).clamp(0.0, 65535.0).round_ties_even() as u16;
                            let o2 = (m20 * rv + m21 * gv + m22 * bv).clamp(0.0, 65535.0).round_ties_even() as u16;
                            let off = x2 * 3;
                            unsafe {
                                *row_out.get_unchecked_mut(off) = o0;
                                *row_out.get_unchecked_mut(off + 1) = o1;
                                *row_out.get_unchecked_mut(off + 2) = o2;
                            }
                        }
                    }
                });
            }
        });
    } else {
        let glut = slice::from_raw_parts(glut_ptr, 65536);
        let dst = slice::from_raw_parts_mut(dst_u8_ptr, h2 * w2 * 3);
        let chunk_elems = rows_per_chunk * w2 * 3;
        thread::scope(|s| {
            for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
                let y_start = ci * rows_per_chunk;
                let y_len = dchunk.len() / (w2 * 3);
                s.spawn(move || {
                    for ly in 0..y_len {
                        let y2 = y_start + ly;
                        let my = y2 * 2;
                        let row_out = &mut dchunk[ly * w2 * 3..(ly + 1) * w2 * 3];
                        for x2 in 0..w2 {
                            let mx = x2 * 2;
                            let rv = sample_sat(mosaic, h, w, my + r_dy, mx + r_dx, r_sc, r_beta);
                            let bv = sample_sat(mosaic, h, w, my + b_dy, mx + b_dx, b_sc, b_beta);
                            let gv = if g_cnt == 1 {
                                sample_sat(mosaic, h, w, my + g0_dy, mx + g0_dx, g0_sc, g0_beta)
                            } else {
                                let g0 = sample_sat(mosaic, h, w, my + g0_dy, mx + g0_dx, g0_sc, g0_beta);
                                let g1 = sample_sat(mosaic, h, w, my + g1_dy, mx + g1_dx, g1_sc, g1_beta);
                                ((g0 + g1) * 0.5).round_ties_even()
                            };
                            let o0 = (m00 * rv + m01 * gv + m02 * bv).clamp(0.0, 65535.0).round_ties_even() as usize;
                            let o1 = (m10 * rv + m11 * gv + m12 * bv).clamp(0.0, 65535.0).round_ties_even() as usize;
                            let o2 = (m20 * rv + m21 * gv + m22 * bv).clamp(0.0, 65535.0).round_ties_even() as usize;
                            let off = x2 * 3;
                            unsafe {
                                *row_out.get_unchecked_mut(off) = *glut.get_unchecked(o0);
                                *row_out.get_unchecked_mut(off + 1) = *glut.get_unchecked(o1);
                                *row_out.get_unchecked_mut(off + 2) = *glut.get_unchecked(o2);
                            }
                        }
                    }
                });
            }
        });
    }
    0
}

/// True RAW sensor 256-bin log2 histogram + per-channel sensor clipping stats.
///
/// Maps each raw CFA pixel `(val - black[c]) / (white - black[c])` onto a 12-EV
/// log2 horizontal axis (`[-11 EV .. 0 EV]`), matching how photographers read
/// RAW highlight/shadow headroom (FastRawViewer style).
///
/// `stats_out` receives 9 u64 values:
/// `[r_hi, g_hi, b_hi, r_lo, g_lo, b_lo, r_tot, g_tot, b_tot]`.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_sensor_histogram(
    mosaic_ptr: *const u16,
    h: usize,
    w: usize,
    pattern_ptr: *const i32,
    black_ptr: *const f64,
    white: f64,
    hist_r_out: *mut u64,
    hist_g_out: *mut u64,
    hist_b_out: *mut u64,
    stats_out: *mut u64,
    step: usize,
    n_threads: u32,
) -> i32 {
    if mosaic_ptr.is_null()
        || pattern_ptr.is_null()
        || black_ptr.is_null()
        || hist_r_out.is_null()
        || hist_g_out.is_null()
        || hist_b_out.is_null()
        || stats_out.is_null()
        || h < 2
        || w < 2
    {
        return -1;
    }

    let mosaic = slice::from_raw_parts(mosaic_ptr, h * w);
    let pat = slice::from_raw_parts(pattern_ptr, 4);
    let black = slice::from_raw_parts(black_ptr, 4);
    let stride = step.max(1) * 2; // even step preserves 2x2 Bayer blocks

    // Precompute a 65536-entry bin LUT per CFA channel (0..255) + clip flags.
    // Log2 scale over 12 stops: norm in (0, 1] -> bin = ((log2(norm) + 12) / 12 * 255).
    let mut bin_luts = vec![[0u8; 65536]; 4];
    let mut hi_thresh = [65535u16; 4];
    let mut lo_thresh = [0u16; 4];
    for c in 0..4 {
        let bk = black[c].max(0.0);
        let span = (white - bk).max(1.0);
        hi_thresh[c] = (bk + span * 0.992).clamp(0.0, 65535.0) as u16;
        lo_thresh[c] = (bk + span * 0.0005).clamp(0.0, 65535.0) as u16;
        let lut = &mut bin_luts[c];
        for v in 0..65536usize {
            let fv = v as f64;
            if fv <= bk {
                lut[v] = 0;
            } else {
                let norm = ((fv - bk) / span).clamp(1e-6, 1.0);
                let ev = norm.log2(); // <= 0
                let pos = ((ev + 12.0) / 12.0 * 255.0).clamp(0.0, 255.0);
                lut[v] = pos as u8;
            }
        }
    }

    // Channel role per 2x2 slot: 0=R, 1=G, 2=B
    let roles: [(usize, usize); 4] = [
        (pat[0] as usize, role_of(pat[0])),
        (pat[1] as usize, role_of(pat[1])),
        (pat[2] as usize, role_of(pat[2])),
        (pat[3] as usize, role_of(pat[3])),
    ];

    let row_pairs = h / stride;
    let threads = resolve_threads(n_threads, row_pairs.max(1));
    let pairs_per_thread = (row_pairs + threads - 1) / threads;

    let mut partials: Vec<([u64; 256], [u64; 256], [u64; 256], [u64; 9])> =
        vec![([0u64; 256], [0u64; 256], [0u64; 256], [0u64; 9]); threads];

    let bin_luts_ref = &bin_luts;
    thread::scope(|s| {
        for (ti, slot) in partials.iter_mut().enumerate() {
            let p_start = ti * pairs_per_thread;
            let p_end = ((ti + 1) * pairs_per_thread).min(row_pairs);
            s.spawn(move || {
                let (hr, hg, hb, st) = slot;
                for p in p_start..p_end {
                    let y0 = p * stride;
                    let y1 = y0 + 1;
                    if y1 >= h {
                        break;
                    }
                    let row0 = &mosaic[y0 * w..y0 * w + w];
                    let row1 = &mosaic[y1 * w..y1 * w + w];
                    let mut x = 0usize;
                    while x + 1 < w {
                        let vals = [
                            unsafe { *row0.get_unchecked(x) },
                            unsafe { *row0.get_unchecked(x + 1) },
                            unsafe { *row1.get_unchecked(x) },
                            unsafe { *row1.get_unchecked(x + 1) },
                        ];
                        for k in 0..4 {
                            let (ci, role) = roles[k];
                            let v = vals[k];
                            let bin = unsafe { *bin_luts_ref[ci].get_unchecked(v as usize) } as usize;
                            match role {
                                0 => hr[bin] += 1,
                                2 => hb[bin] += 1,
                                _ => hg[bin] += 1,
                            }
                            if v >= hi_thresh[ci] {
                                st[role] += 1;
                            } else if v <= lo_thresh[ci] {
                                st[3 + role] += 1;
                            }
                            st[6 + role] += 1;
                        }
                        x += stride;
                    }
                }
            });
        }
    });

    let out_r = slice::from_raw_parts_mut(hist_r_out, 256);
    let out_g = slice::from_raw_parts_mut(hist_g_out, 256);
    let out_b = slice::from_raw_parts_mut(hist_b_out, 256);
    let out_s = slice::from_raw_parts_mut(stats_out, 9);
    out_r.fill(0);
    out_g.fill(0);
    out_b.fill(0);
    out_s.fill(0);
    for (hr, hg, hb, st) in partials {
        for i in 0..256 {
            out_r[i] += hr[i];
            out_g[i] += hg[i];
            out_b[i] += hb[i];
        }
        for i in 0..9 {
            out_s[i] += st[i];
        }
    }
    0
}

#[inline(always)]
fn role_of(ci: i32) -> usize {
    match ci {
        0 => 0,
        2 => 2,
        _ => 1,
    }
}

/// Fused multi-threaded display-linear f32 -> TPDF-dithered BT.709 uint8 encode.
/// Bit-identical to `raw_edit_pipeline._encode_dithered_uint8`.
#[no_mangle]
pub unsafe extern "C" fn rv_encode_dithered_u8(
    display_ptr: *const f32,
    h: usize,
    w: usize,
    curve16_ptr: *const u16,
    tile256_ptr: *const f32,
    th: usize,
    tw: usize,
    dst_ptr: *mut u8,
    n_threads: u32,
) -> i32 {
    if display_ptr.is_null()
        || curve16_ptr.is_null()
        || tile256_ptr.is_null()
        || dst_ptr.is_null()
        || h == 0
        || w == 0
        || th == 0
        || tw == 0
    {
        return -1;
    }

    let display = slice::from_raw_parts(display_ptr, h * w * 3);
    let curve16 = slice::from_raw_parts(curve16_ptr, 65536);
    let tile = slice::from_raw_parts(tile256_ptr, th * tw);
    let dst = slice::from_raw_parts_mut(dst_ptr, h * w * 3);

    let threads = resolve_threads(n_threads, h);
    let rows_per_chunk = (h + threads - 1) / threads;
    let chunk_elems = rows_per_chunk * w * 3;

    thread::scope(|s| {
        for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = dchunk.len() / (w * 3);
            let schunk = &display[y_start * w * 3..(y_start + y_len) * w * 3];
            s.spawn(move || {
                for ly in 0..y_len {
                    let trow = &tile[((y_start + ly) % th) * tw..((y_start + ly) % th + 1) * tw];
                    let srow = &schunk[ly * w * 3..(ly + 1) * w * 3];
                    let drow = &mut dchunk[ly * w * 3..(ly + 1) * w * 3];
                    for x in 0..w {
                        let dither = unsafe { *trow.get_unchecked(x % tw) };
                        let off = x * 3;
                        for c in 0..3 {
                            let v = unsafe { *srow.get_unchecked(off + c) };
                            let idx = (v * 65535.0 + 0.5).clamp(0.0, 65535.0) as usize;
                            let enc = unsafe { *curve16.get_unchecked(idx) } as f32 + dither;
                            let q16 = enc.clamp(0.0, 65535.0) as u16;
                            unsafe {
                                *drow.get_unchecked_mut(off + c) = (q16 >> 8) as u8;
                            }
                        }
                    }
                }
            });
        }
    });
    0
}

/// Fused multi-threaded display-linear f32 -> BT.709 uint16 encode (16-bit TIFF export).
#[no_mangle]
pub unsafe extern "C" fn rv_encode_bt709_u16(
    display_ptr: *const f32,
    count: usize,
    curve16_ptr: *const u16,
    dst_ptr: *mut u16,
    n_threads: u32,
) -> i32 {
    if display_ptr.is_null() || curve16_ptr.is_null() || dst_ptr.is_null() || count == 0 {
        return -1;
    }
    let display = slice::from_raw_parts(display_ptr, count);
    let curve16 = slice::from_raw_parts(curve16_ptr, 65536);
    let dst = slice::from_raw_parts_mut(dst_ptr, count);
    let threads = resolve_threads(n_threads, (count / 65536).max(1));
    let chunk = (count + threads - 1) / threads;

    thread::scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &display[start..start + dchunk.len()];
            s.spawn(move || {
                for (d, &v) in dchunk.iter_mut().zip(schunk.iter()) {
                    let idx = (v * 65535.0 + 0.5).clamp(0.0, 65535.0) as usize;
                    *d = unsafe { *curve16.get_unchecked(idx) };
                }
            });
        }
    });
    0
}

/// Multi-threaded Sobel focus-peaking RGBA overlay from an RGB uint8 image.
/// Highlights sharp in-focus edges whose gradient magnitude exceeds `threshold`
/// (typically 40..120 on 0..255 luma) with `(r, g, b)` color and proportional alpha.
#[no_mangle]
pub unsafe extern "C" fn rv_focus_peaking_rgba(
    rgb_ptr: *const u8,
    h: usize,
    w: usize,
    threshold: f32,
    color_r: u8,
    color_g: u8,
    color_b: u8,
    max_alpha: u8,
    dst_rgba_ptr: *mut u8,
    n_threads: u32,
) -> i32 {
    if rgb_ptr.is_null() || dst_rgba_ptr.is_null() || h < 3 || w < 3 {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb_ptr, h * w * 3);
    let dst = slice::from_raw_parts_mut(dst_rgba_ptr, h * w * 4);

    // Precompute luma plane (integer BT.709 approximation: (54*R + 183*G + 19*B) >> 8).
    let mut luma = vec![0u8; h * w];
    let threads = resolve_threads(n_threads, h);
    let rows_per_chunk = (h + threads - 1) / threads;

    thread::scope(|s| {
        for (ci, lchunk) in luma.chunks_mut(rows_per_chunk * w).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = lchunk.len() / w;
            let schunk = &rgb[y_start * w * 3..(y_start + y_len) * w * 3];
            s.spawn(move || {
                for i in 0..lchunk.len() {
                    let off = i * 3;
                    let r = unsafe { *schunk.get_unchecked(off) as u32 };
                    let g = unsafe { *schunk.get_unchecked(off + 1) as u32 };
                    let b = unsafe { *schunk.get_unchecked(off + 2) as u32 };
                    lchunk[i] = ((54 * r + 183 * g + 19 * b) >> 8) as u8;
                }
            });
        }
    });

    let luma_ref = &luma;
    let thr = threshold.max(1.0);
    let span = (thr * 2.0).max(1.0);
    let alpha_max_f = max_alpha as f32;

    thread::scope(|s| {
        for (ci, dchunk) in dst.chunks_mut(rows_per_chunk * w * 4).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = dchunk.len() / (w * 4);
            s.spawn(move || {
                for ly in 0..y_len {
                    let y = y_start + ly;
                    let out_row = &mut dchunk[ly * w * 4..(ly + 1) * w * 4];
                    if y == 0 || y + 1 >= h {
                        out_row.fill(0);
                        continue;
                    }
                    let r_up = &luma_ref[(y - 1) * w..y * w];
                    let r_md = &luma_ref[y * w..(y + 1) * w];
                    let r_dn = &luma_ref[(y + 1) * w..(y + 2) * w];
                    out_row[0..4].fill(0);
                    out_row[(w - 1) * 4..w * 4].fill(0);
                    for x in 1..(w - 1) {
                        unsafe {
                            let tl = *r_up.get_unchecked(x - 1) as i32;
                            let tc = *r_up.get_unchecked(x) as i32;
                            let tr = *r_up.get_unchecked(x + 1) as i32;
                            let ml = *r_md.get_unchecked(x - 1) as i32;
                            let mr = *r_md.get_unchecked(x + 1) as i32;
                            let bl = *r_dn.get_unchecked(x - 1) as i32;
                            let bc = *r_dn.get_unchecked(x) as i32;
                            let br = *r_dn.get_unchecked(x + 1) as i32;
                            let gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
                            let gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
                            let mag = ((gx * gx + gy * gy) as f32).sqrt() * 0.25;
                            let off = x * 4;
                            if mag >= thr {
                                let t = ((mag - thr) / span).clamp(0.25, 1.0);
                                let a = (t * alpha_max_f) as u8;
                                *out_row.get_unchecked_mut(off) = color_r;
                                *out_row.get_unchecked_mut(off + 1) = color_g;
                                *out_row.get_unchecked_mut(off + 2) = color_b;
                                *out_row.get_unchecked_mut(off + 3) = a;
                            } else {
                                *out_row.get_unchecked_mut(off) = 0;
                                *out_row.get_unchecked_mut(off + 1) = 0;
                                *out_row.get_unchecked_mut(off + 2) = 0;
                                *out_row.get_unchecked_mut(off + 3) = 0;
                            }
                        }
                    }
                }
            });
        }
    });
    0
}

/// Fast Tenengrad (mean squared Sobel gradient) sharpness score on an RGB uint8 ROI.
/// Higher = sharper. Used to rank burst frames and identify tack-sharp keepers.
#[no_mangle]
pub unsafe extern "C" fn rv_sharpness_score_u8(
    rgb_ptr: *const u8,
    h: usize,
    w: usize,
    roi_y0: usize,
    roi_x0: usize,
    roi_y1: usize,
    roi_x1: usize,
) -> f64 {
    if rgb_ptr.is_null() || h < 3 || w < 3 {
        return 0.0;
    }
    let y0 = roi_y0.clamp(1, h - 2);
    let y1 = roi_y1.clamp(y0 + 1, h - 1);
    let x0 = roi_x0.clamp(1, w - 2);
    let x1 = roi_x1.clamp(x0 + 1, w - 1);
    let rgb = slice::from_raw_parts(rgb_ptr, h * w * 3);

    #[inline(always)]
    fn luma_at(rgb: &[u8], w: usize, y: usize, x: usize) -> i32 {
        let off = (y * w + x) * 3;
        unsafe {
            let r = *rgb.get_unchecked(off) as i32;
            let g = *rgb.get_unchecked(off + 1) as i32;
            let b = *rgb.get_unchecked(off + 2) as i32;
            (54 * r + 183 * g + 19 * b) >> 8
        }
    }

    let mut acc: f64 = 0.0;
    let mut count: u64 = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            let tl = luma_at(rgb, w, y - 1, x - 1);
            let tc = luma_at(rgb, w, y - 1, x);
            let tr = luma_at(rgb, w, y - 1, x + 1);
            let ml = luma_at(rgb, w, y, x - 1);
            let mr = luma_at(rgb, w, y, x + 1);
            let bl = luma_at(rgb, w, y + 1, x - 1);
            let bc = luma_at(rgb, w, y + 1, x);
            let br = luma_at(rgb, w, y + 1, x + 1);
            let gx = ((tr + 2 * mr + br) - (tl + 2 * ml + bl)) as f64;
            let gy = ((bl + 2 * bc + br) - (tl + 2 * tc + tr)) as f64;
            acc += (gx * gx + gy * gy) * 0.0625;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        acc / (count as f64)
    }
}

/// Apply a 256-entry uint8 LUT across an RGB buffer in parallel (e.g. instant ±EV browse check).
#[no_mangle]
pub unsafe extern "C" fn rv_apply_u8_lut(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    lut_ptr: *const u8,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || lut_ptr.is_null() || count == 0 {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, count);
    let dst = slice::from_raw_parts_mut(dst_ptr, count);
    let lut = slice::from_raw_parts(lut_ptr, 256);
    let threads = resolve_threads(n_threads, (count / 65536).max(1));
    let chunk = (count + threads - 1) / threads;

    thread::scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &src[start..start + dchunk.len()];
            s.spawn(move || {
                for (d, &v) in dchunk.iter_mut().zip(schunk.iter()) {
                    *d = unsafe { *lut.get_unchecked(v as usize) };
                }
            });
        }
    });
    0
}
