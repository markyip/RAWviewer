//! Hybrid Rust compute core for RAWviewer.
//!
//! Zero external crate dependencies: builds completely offline on macOS, Windows,
//! Linux, and Android NDK, exporting a stable C ABI consumed via Python `ctypes`
//! (automatically releasing the GIL) and reusable from Android via JNI/UniFFI.

use std::cell::RefCell;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use mask_kernels::plane_len;

mod demosaic_kernels;
mod edit_pixels;
mod effect_kernels;
mod filter_kernels;
mod highlight_kernels;
mod image_kernels;
mod lossless_jpeg;
mod mask_kernels;
mod nikon_check;
mod xtrans_kernels;
mod sensor_decode;
mod canon_crx;
mod buffer_pool;
mod workers;
mod tone_kernels;

const CORE_ABI_VERSION: u32 = 1;

/// Pieces handed out per worker when the caller leaves the split to us.
const PIECES_PER_WORKER: usize = 4;

fn hardware_workers() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        // 16 instead of 8 drew previews 7 to 15% faster on an i5-13600KF
        // (6 fast and 8 slow cores). Not measured on other systems.
        .min(if cfg!(windows) { 16 } else { 8 })
}

/// How many pieces to cut the work into; `rows` is the most that is worthwhile.
///
/// More pieces than workers on purpose: Apple and recent Intel chips mix fast
/// and slow cores, and with one equal piece each the fast ones finish early
/// and wait. `scope` lets whoever is free take the next piece.
#[inline]
fn resolve_threads(requested: u32, rows: usize) -> usize {
    if requested == 1 || rows <= 1 {
        return 1;
    }
    let pieces = if requested == 0 {
        match hardware_workers() {
            1 => 1,
            hw => hw * PIECES_PER_WORKER,
        }
    } else {
        (requested as usize).min(16)
    };
    pieces.min(rows)
}

type Job<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Work queued by `dispatch` for the enclosing `scope`.
struct Jobs<'a>(RefCell<Vec<Job<'a>>>);

/// Collect the pieces `fill` dispatches, then run them all before returning.
///
/// The calling thread works too, so a helper thread the system refuses to
/// start (memory or thread limit) costs time, not the whole application.
fn scope<'a>(fill: impl FnOnce(&Jobs<'a>)) {
    let jobs = Jobs(RefCell::new(Vec::new()));
    fill(&jobs);
    let jobs: Vec<Mutex<Option<Job<'a>>>> =
        jobs.0.into_inner().into_iter().map(|job| Mutex::new(Some(job))).collect();
    let next = AtomicUsize::new(0);
    let drain = || {
        while let Some(slot) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let job = slot.lock().ok().and_then(|mut slot| slot.take());
            if let Some(job) = job {
                job();
            }
        }
    };
    let helpers = jobs.len().min(hardware_workers()).saturating_sub(1);
    workers::run_with(helpers, &drain);
}

// A band is already running on the application's persistent worker pool.
// Don't queue a single chunk, run it here.
#[inline]
fn dispatch<'a>(jobs: &Jobs<'a>, pieces: usize, work: impl FnOnce() + Send + 'a) {
    if pieces == 1 {
        work();
    } else {
        jobs.0.borrow_mut().push(Box::new(work));
    }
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

    scope(|s| {
        for (idx, dst_chunk) in dst.chunks_mut(chunk_elems).enumerate() {
            let start = idx * chunk_elems;
            let src_chunk = &src[start..start + dst_chunk.len()];
            let chunk_rows = dst_chunk.len() / w;
            dispatch(s, threads, move || {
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

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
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
        scope(|s| {
            for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
                let y_start = ci * rows_per_chunk;
                let y_len = dchunk.len() / (w2 * 3);
                dispatch(s, threads, move || {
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
        scope(|s| {
            for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
                let y_start = ci * rows_per_chunk;
                let y_len = dchunk.len() / (w2 * 3);
                dispatch(s, threads, move || {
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
    let mut bin_luts = vec![0u8; 4 * 65536];
    let mut hi_thresh = [65535u16; 4];
    let mut lo_thresh = [0u16; 4];
    for c in 0..4 {
        let bk = black[c].max(0.0);
        let span = (white - bk).max(1.0);
        hi_thresh[c] = (bk + span * 0.992).clamp(0.0, 65535.0) as u16;
        lo_thresh[c] = (bk + span * 0.0005).clamp(0.0, 65535.0) as u16;
        let lut = &mut bin_luts[c * 65536..(c + 1) * 65536];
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

    // Channel role per 2x2 slot: 0=R, 1=G, 2=B (clamped to 0..3 for FFI safety)
    let roles: [(usize, usize); 4] = [
        ((pat[0].max(0) as usize).min(3), role_of(pat[0])),
        ((pat[1].max(0) as usize).min(3), role_of(pat[1])),
        ((pat[2].max(0) as usize).min(3), role_of(pat[2])),
        ((pat[3].max(0) as usize).min(3), role_of(pat[3])),
    ];

    let row_pairs = h / stride;
    let threads = resolve_threads(n_threads, row_pairs.max(1));
    let pairs_per_thread = (row_pairs + threads - 1) / threads;

    let mut partials: Vec<([u64; 256], [u64; 256], [u64; 256], [u64; 9])> =
        vec![([0u64; 256], [0u64; 256], [0u64; 256], [0u64; 9]); threads];

    let bin_luts_ref = &bin_luts;
    scope(|s| {
        for (ti, slot) in partials.iter_mut().enumerate() {
            let p_start = ti * pairs_per_thread;
            let p_end = ((ti + 1) * pairs_per_thread).min(row_pairs);
            dispatch(s, threads, move || {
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
                            let bin = unsafe { *bin_luts_ref.get_unchecked(ci * 65536 + v as usize) } as usize;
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

    scope(|s| {
        for (ci, dchunk) in dst.chunks_mut(chunk_elems).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = dchunk.len() / (w * 3);
            let schunk = &display[y_start * w * 3..(y_start + y_len) * w * 3];
            dispatch(s, threads, move || {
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
    if count % 3 != 0 || plane_len(count, 1).is_none() {
        return -1;
    }
    let display = slice::from_raw_parts(display_ptr, count);
    let curve16 = slice::from_raw_parts(curve16_ptr, 65536);
    let dst = slice::from_raw_parts_mut(dst_ptr, count);
    let threads = resolve_threads(n_threads, (count / 65536).max(1));
    let chunk = (count + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &display[start..start + dchunk.len()];
            dispatch(s, threads, move || {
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

    scope(|s| {
        for (ci, lchunk) in luma.chunks_mut(rows_per_chunk * w).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = lchunk.len() / w;
            let schunk = &rgb[y_start * w * 3..(y_start + y_len) * w * 3];
            dispatch(s, threads, move || {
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

    scope(|s| {
        for (ci, dchunk) in dst.chunks_mut(rows_per_chunk * w * 4).enumerate() {
            let y_start = ci * rows_per_chunk;
            let y_len = dchunk.len() / (w * 4);
            dispatch(s, threads, move || {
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

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                for (d, &v) in dchunk.iter_mut().zip(schunk.iter()) {
                    *d = unsafe { *lut.get_unchecked(v as usize) };
                }
            });
        }
    });
    0
}

#[inline(always)]
fn rgb_to_hsv_f32(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let v = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let diff = v - mn;
    let s = if v > 0.0 { diff / v } else { 0.0 };
    let mut h = if diff == 0.0 {
        0.0
    } else if v == r {
        60.0 * (g - b) / diff
    } else if v == g {
        120.0 + 60.0 * (b - r) / diff
    } else {
        240.0 + 60.0 * (r - g) / diff
    };
    if h < 0.0 {
        h += 360.0;
    }
    (h, s, v)
}

#[inline(always)]
fn hsv_to_rgb_f32(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if s <= 0.0 {
        return (v, v, v);
    }
    let hh = (h.rem_euclid(360.0)) / 60.0;
    let sector = hh.floor() as i32;
    let f = hh - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        // A hue a hair below 0 wraps to exactly 360 (sector 6): still red.
        0 | 6 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Apply a 3D .cube LUT (layout `[B, G, R, 3]`, float32) with trilinear interpolation.
#[no_mangle]
pub unsafe extern "C" fn rv_apply_cube_lut_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    lut_ptr: *const f32,
    lut_size: usize,
    dmin_ptr: *const f32,
    dmax_ptr: *const f32,
    amount: f32,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || lut_ptr.is_null()
        || dmin_ptr.is_null()
        || dmax_ptr.is_null()
        || n_pixels == 0
        || lut_size < 2
    {
        return -1;
    }
    let Some(src_len) = plane_len(n_pixels, 3) else {
        return -1;
    };
    let Some(lut_len) = plane_len(lut_size, lut_size)
        .and_then(|n| plane_len(n, lut_size))
        .and_then(|n| plane_len(n, 3))
    else {
        return -1;
    };
    let src = slice::from_raw_parts(src_ptr, src_len);
    let dst = slice::from_raw_parts_mut(dst_ptr, src_len);
    let lut = slice::from_raw_parts(lut_ptr, lut_len);
    let dmin = slice::from_raw_parts(dmin_ptr, 3);
    let dmax = slice::from_raw_parts(dmax_ptr, 3);

    let dmin0 = dmin[0];
    let dmin1 = dmin[1];
    let dmin2 = dmin[2];
    let inv0 = 1.0 / (dmax[0] - dmin0).max(1e-6);
    let inv1 = 1.0 / (dmax[1] - dmin1).max(1e-6);
    let inv2 = 1.0 / (dmax[2] - dmin2).max(1e-6);
    let n = lut_size;
    let n_m1 = (n - 1) as f32;
    let full_strength = amount >= 1.0 - 1e-4;
    let inv_amount = 1.0 - amount;

    let threads = resolve_threads(n_threads, (n_pixels / 16384).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let start = i * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                let count = dchunk.len() / 3;
                for p in 0..count {
                    let base = p * 3;
                    let r = unsafe { *schunk.get_unchecked(base) }.clamp(0.0, 1.0);
                    let g = unsafe { *schunk.get_unchecked(base + 1) }.clamp(0.0, 1.0);
                    let b = unsafe { *schunk.get_unchecked(base + 2) }.clamp(0.0, 1.0);

                    let xr = ((r - dmin0) * inv0).clamp(0.0, 1.0) * n_m1;
                    let xg = ((g - dmin1) * inv1).clamp(0.0, 1.0) * n_m1;
                    let xb = ((b - dmin2) * inv2).clamp(0.0, 1.0) * n_m1;

                    let r0 = xr.floor() as usize;
                    let g0 = xg.floor() as usize;
                    let b0 = xb.floor() as usize;
                    let r1 = (r0 + 1).min(n - 1);
                    let g1 = (g0 + 1).min(n - 1);
                    let b1 = (b0 + 1).min(n - 1);
                    let fr = xr - r0 as f32;
                    let fg = xg - g0 as f32;
                    let fb = xb - b0 as f32;
                    let ifr = 1.0 - fr;
                    let ifg = 1.0 - fg;
                    let ifb = 1.0 - fb;

                    let i000 = ((b0 * n + g0) * n + r0) * 3;
                    let i100 = ((b0 * n + g0) * n + r1) * 3;
                    let i010 = ((b0 * n + g1) * n + r0) * 3;
                    let i110 = ((b0 * n + g1) * n + r1) * 3;
                    let i001 = ((b1 * n + g0) * n + r0) * 3;
                    let i101 = ((b1 * n + g0) * n + r1) * 3;
                    let i011 = ((b1 * n + g1) * n + r0) * 3;
                    let i111 = ((b1 * n + g1) * n + r1) * 3;

                    for c in 0..3 {
                        let c000 = unsafe { *lut.get_unchecked(i000 + c) };
                        let c100 = unsafe { *lut.get_unchecked(i100 + c) };
                        let c010 = unsafe { *lut.get_unchecked(i010 + c) };
                        let c110 = unsafe { *lut.get_unchecked(i110 + c) };
                        let c001 = unsafe { *lut.get_unchecked(i001 + c) };
                        let c101 = unsafe { *lut.get_unchecked(i101 + c) };
                        let c011 = unsafe { *lut.get_unchecked(i011 + c) };
                        let c111 = unsafe { *lut.get_unchecked(i111 + c) };

                        let c00 = c000 * ifr + c100 * fr;
                        let c10 = c010 * ifr + c110 * fr;
                        let c01 = c001 * ifr + c101 * fr;
                        let c11 = c011 * ifr + c111 * fr;
                        let c0 = c00 * ifg + c10 * fg;
                        let c1 = c01 * ifg + c11 * fg;
                        let mapped = c0 * ifb + c1 * fb;

                        let out_v = if full_strength {
                            mapped.clamp(0.0, 1.0)
                        } else {
                            let orig = if c == 0 { r } else if c == 1 { g } else { b };
                            (orig * inv_amount + mapped * amount).clamp(0.0, 1.0)
                        };
                        unsafe { *dchunk.get_unchecked_mut(base + c) = out_v };
                    }
                }
            });
        }
    });
    0
}

/// Apply 3 independent 256-entry uint8 LUTs (R, G, B) to an interleaved RGB u8 buffer.
#[no_mangle]
pub unsafe extern "C" fn rv_apply_rgb_lut_u8(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    n_pixels: usize,
    lut_r_ptr: *const u8,
    lut_g_ptr: *const u8,
    lut_b_ptr: *const u8,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || lut_r_ptr.is_null()
        || lut_g_ptr.is_null()
        || lut_b_ptr.is_null()
        || n_pixels == 0
    {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);
    let lr = slice::from_raw_parts(lut_r_ptr, 256);
    let lg = slice::from_raw_parts(lut_g_ptr, 256);
    let lb = slice::from_raw_parts(lut_b_ptr, 256);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let start = i * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                let count = dchunk.len() / 3;
                for p in 0..count {
                    let b = p * 3;
                    unsafe {
                        *dchunk.get_unchecked_mut(b) = *lr.get_unchecked(*schunk.get_unchecked(b) as usize);
                        *dchunk.get_unchecked_mut(b + 1) = *lg.get_unchecked(*schunk.get_unchecked(b + 1) as usize);
                        *dchunk.get_unchecked_mut(b + 2) = *lb.get_unchecked(*schunk.get_unchecked(b + 2) as usize);
                    }
                }
            });
        }
    });
    0
}

/// Apply 3 independent 65536-entry uint16 LUTs (R, G, B) to an interleaved RGB u16 buffer.
#[no_mangle]
pub unsafe extern "C" fn rv_apply_rgb_lut_u16(
    src_ptr: *const u16,
    dst_ptr: *mut u16,
    n_pixels: usize,
    lut_r_ptr: *const u16,
    lut_g_ptr: *const u16,
    lut_b_ptr: *const u16,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || lut_r_ptr.is_null()
        || lut_g_ptr.is_null()
        || lut_b_ptr.is_null()
        || n_pixels == 0
    {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);
    let lr = slice::from_raw_parts(lut_r_ptr, 65536);
    let lg = slice::from_raw_parts(lut_g_ptr, 65536);
    let lb = slice::from_raw_parts(lut_b_ptr, 65536);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let start = i * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                let count = dchunk.len() / 3;
                for p in 0..count {
                    let b = p * 3;
                    unsafe {
                        *dchunk.get_unchecked_mut(b) = *lr.get_unchecked(*schunk.get_unchecked(b) as usize);
                        *dchunk.get_unchecked_mut(b + 1) = *lg.get_unchecked(*schunk.get_unchecked(b + 1) as usize);
                        *dchunk.get_unchecked_mut(b + 2) = *lb.get_unchecked(*schunk.get_unchecked(b + 2) as usize);
                    }
                }
            });
        }
    });
    0
}

/// Fused display-linear f32 -> 8-bit BT.709 encode via 65536-entry u8 LUT.
#[no_mangle]
pub unsafe extern "C" fn rv_encode_bt709_u8(
    linear_ptr: *const f32,
    n_vals: usize,
    gamma_lut_u8_ptr: *const u8,
    out_ptr: *mut u8,
    n_threads: u32,
) -> i32 {
    if linear_ptr.is_null() || gamma_lut_u8_ptr.is_null() || out_ptr.is_null() || n_vals == 0 {
        return -1;
    }
    if n_vals % 3 != 0 || plane_len(n_vals, 1).is_none() {
        return -1;
    }
    let src = slice::from_raw_parts(linear_ptr, n_vals);
    let lut = slice::from_raw_parts(gamma_lut_u8_ptr, 65536);
    let dst = slice::from_raw_parts_mut(out_ptr, n_vals);

    let threads = resolve_threads(n_threads, (n_vals / 65536).max(1));
    let chunk = (n_vals + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let start = i * chunk;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                for (d, &v) in dchunk.iter_mut().zip(schunk.iter()) {
                    let idx = (v * 65535.0 + 0.5).clamp(0.0, 65535.0) as usize;
                    *d = unsafe { *lut.get_unchecked(idx) };
                }
            });
        }
    });
    0
}

/// Post-crop radial vignette in display-linear RGB f32 (matches raw_effects.apply_vignette).
#[no_mangle]
pub unsafe extern "C" fn rv_vignette_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    h: usize,
    w: usize,
    y_start: usize,
    full_h: usize,
    amount: f32,
    midpoint: f32,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || h == 0 || w < 2 {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, h * w * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, h * w * 3);

    let fh = full_h.max(h);
    let cy = (fh as f64 - 1.0) * 0.5;
    let cx = (w as f64 - 1.0) * 0.5;
    let inv_corner = 1.0 / (cx * cx + cy * cy).sqrt().max(1.0);

    let u = midpoint.clamp(0.0, 100.0) / 100.0;
    let inner = (0.35 * u + 0.65 * u * u) * 0.93;
    let inv_span = 1.0 / (1.0 - inner).max(0.05);
    let strength = amount.abs() / 100.0;
    let darken = amount < 0.0;

    let threads = resolve_threads(n_threads, (h / 16).max(1));
    let rows_per_thread = (h + threads - 1) / threads;
    let row_stride = w * 3;

    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(rows_per_thread * row_stride).enumerate() {
            let r0 = ti * rows_per_thread;
            let schunk = &src[r0 * row_stride..r0 * row_stride + dchunk.len()];
            let n_rows = dchunk.len() / row_stride;
            dispatch(s, threads, move || {
                for ry in 0..n_rows {
                    let dy = (y_start + r0 + ry) as f64 - cy;
                    let dy2 = dy * dy;
                    let row_off = ry * row_stride;
                    for x in 0..w {
                        let dx = x as f64 - cx;
                        let r = ((dx * dx + dy2).sqrt() * inv_corner) as f32;
                        let t = ((r - inner) * inv_span).clamp(0.0, 1.0);
                        let wgt = strength * (t * t * (3.0 - 2.0 * t));
                        let base = row_off + x * 3;
                        if darken {
                            let keep = 1.0 - wgt;
                            for c in 0..3 {
                                let v = unsafe { *schunk.get_unchecked(base + c) }.max(0.0);
                                unsafe { *dchunk.get_unchecked_mut(base + c) = (v * keep).max(0.0) };
                            }
                        } else {
                            for c in 0..3 {
                                let v = unsafe { *schunk.get_unchecked(base + c) }.max(0.0);
                                let out_v = v + (1.0 - v.min(1.0)) * wgt;
                                unsafe { *dchunk.get_unchecked_mut(base + c) = out_v.max(0.0) };
                            }
                        }
                    }
                }
            });
        }
    });
    0
}

/// Color Mixer: RGB -> HSV -> weighted band shifts -> RGB in a single pass (raw_hsl.py).
/// `bands_ptr` is `n_bands * 6` floats per active band: center in degrees, 1/reach below,
/// 1/reach above, hue shift in degrees, saturation fraction, luminance stops.
#[no_mangle]
pub unsafe extern "C" fn rv_color_mixer_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    bands_ptr: *const f32,
    n_bands: usize,
    grey_sat: f32,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || bands_ptr.is_null() || n_pixels == 0 || n_bands == 0 {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);
    let bands_flat = slice::from_raw_parts(bands_ptr, n_bands * 6);
    let inv_grey = 1.0 / grey_sat.max(1e-6);

    let threads = resolve_threads(n_threads, (n_pixels / 16384).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let start = i * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                let count = dchunk.len() / 3;
                for p in 0..count {
                    let b = p * 3;
                    let r = unsafe { *schunk.get_unchecked(b) }.clamp(0.0, 1.0);
                    let g = unsafe { *schunk.get_unchecked(b + 1) }.clamp(0.0, 1.0);
                    let bl = unsafe { *schunk.get_unchecked(b + 2) }.clamp(0.0, 1.0);

                    let (h, sv, v) = rgb_to_hsv_f32(r, g, bl);
                    let mut dh = 0.0f32;
                    let mut ds = 0.0f32;
                    let mut dl = 0.0f32;
                    for band in bands_flat.chunks_exact(6) {
                        let d = (h - band[0] + 180.0).rem_euclid(360.0) - 180.0;
                        let inv = if d < 0.0 { band[1] } else { band[2] };
                        let t = 1.0 - d.abs() * inv;
                        if t > 0.0 {
                            let w = t * t * (3.0 - 2.0 * t);
                            dh += w * band[3];
                            ds += w * band[4];
                            dl += w * band[5];
                        }
                    }

                    let t = (sv * inv_grey).clamp(0.0, 1.0);
                    let colourful = t * t * (3.0 - 2.0 * t);
                    let h2 = (h + dh * colourful).rem_euclid(360.0);
                    let s2 = (sv * (1.0 + ds * colourful)).clamp(0.0, 1.0);
                    let gain = if dl == 0.0 { 1.0 } else { (dl * colourful).exp2() };
                    let v2 = v * gain / (1.0 + v * (gain - 1.0).max(0.0));
                    let (ro, go, bo) = hsv_to_rgb_f32(h2, s2, v2);
                    unsafe {
                        *dchunk.get_unchecked_mut(b) = ro.clamp(0.0, 1.0);
                        *dchunk.get_unchecked_mut(b + 1) = go.clamp(0.0, 1.0);
                        *dchunk.get_unchecked_mut(b + 2) = bo.clamp(0.0, 1.0);
                    }
                }
            });
        }
    });
    0
}

/// Fused linear -> sRGB LUT -> HSV S-scale (Saturation/Vibrance) -> sRGB decode LUT -> linear.
#[no_mangle]
pub unsafe extern "C" fn rv_sat_vibrance_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    sat_val: f32,
    vib_val: f32,
    enc_lut_ptr: *const f32,
    dec_lut_ptr: *const f32,
    lut_len: usize,
    n_threads: u32,
) -> i32 {
    if src_ptr.is_null()
        || dst_ptr.is_null()
        || enc_lut_ptr.is_null()
        || dec_lut_ptr.is_null()
        || n_pixels == 0
        || lut_len < 2
    {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);
    let enc_lut = slice::from_raw_parts(enc_lut_ptr, lut_len);
    let dec_lut = slice::from_raw_parts(dec_lut_ptr, lut_len);
    let lut_max = (lut_len - 1) as f32;
    let sat_k = if sat_val.abs() > 1e-4 { sat_val / 100.0 } else { 0.0 };
    let vib_k = if vib_val.abs() > 1e-4 { vib_val / 100.0 } else { 0.0 };

    let threads = resolve_threads(n_threads, (n_pixels / 16384).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (i, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let start = i * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len()];
            dispatch(s, threads, move || {
                // Scaling HSV saturation keeps hue and the largest channel, so
                // every channel just moves towards that maximum by the same
                // factor: no hue needed. Planar blocks let it vectorise.
                const N: usize = 256;
                let mut enc = [[0.0f32; N]; 3];
                let mut idx = [[0u32; N]; 3];
                for (d, sp) in dchunk.chunks_mut(N * 3).zip(schunk.chunks(N * 3)) {
                    let count = sp.len() / 3;
                    for (p, px) in sp.chunks_exact(3).enumerate() {
                        for c in 0..3 {
                            let i = (px[c].clamp(0.0, 1.0) * lut_max + 0.5) as usize;
                            enc[c][p] = enc_lut[i.min(lut_len - 1)];
                        }
                    }
                    let [er, eg, eb] = &enc;
                    let [ir, ig, ib] = &mut idx;
                    for p in 0..N {
                        let (r, g, b) = (er[p], eg[p], eb[p]);
                        let v = r.max(g).max(b);
                        let diff = v - r.min(g).min(b);
                        // Placeholder divisors where v or diff is 0: nothing moves there.
                        let sv = diff / if v > 0.0 { v } else { 1.0 };
                        let most = v / if diff > 0.0 { diff } else { 1.0 };
                        let scale = 1.0 + sat_k + vib_k * (1.0 - sv);
                        let k = scale.max(0.0).min(most);
                        let to = |c: f32| ((v - (v - c) * k).max(0.0).min(1.0) * lut_max + 0.5) as u32;
                        ir[p] = to(r);
                        ig[p] = to(g);
                        ib[p] = to(b);
                    }
                    for (p, px) in d.chunks_exact_mut(3).enumerate().take(count) {
                        for c in 0..3 {
                            px[c] = dec_lut[(idx[c][p] as usize).min(lut_len - 1)];
                        }
                    }
                }
            });
        }
    });
    0
}

// The caller parallelizes row bands. Do not start a second pool here.
// Each plane has n elements, each RGB image has 3*n, outputs are exclusive.
fn valid_rgb_len(n: usize) -> bool {
    n > 0 && n <= isize::MAX as usize / (3 * std::mem::size_of::<f32>())
}

/// # Safety
/// Inputs must be readable aligned f32 planes or RGB images as described above.
/// dst must be a disjoint writable RGB image.
#[no_mangle]
pub unsafe extern "C" fn rv_chroma_blend_f32(
    chroma: *const f32, low: *const f32, luma: *const f32, edge: *const f32,
    region: *const f32, lift: *const f32, dst: *mut f32, n: usize,
) -> i32 {
    if !valid_rgb_len(n) || dst.is_null()
        || [chroma, low, luma, edge, region, lift].iter().any(|p| p.is_null()) {
        return -1;
    }
    let ch_s = slice::from_raw_parts(chroma, 3 * n);
    let low_s = slice::from_raw_parts(low, 3 * n);
    let lum_s = slice::from_raw_parts(luma, n);
    let edge_s = slice::from_raw_parts(edge, n);
    let reg_s = slice::from_raw_parts(region, n);
    let lift_s = slice::from_raw_parts(lift, n);
    let dst_s = slice::from_raw_parts_mut(dst, 3 * n);

    if n >= 256 * 1024 {
        let threads = resolve_threads(0, (n / 131072).min(8));
        let chunk = n.div_ceil(threads);
        scope(|scope| {
            for (k, band) in dst_s.chunks_mut(3 * chunk).enumerate() {
                let p0 = k * chunk;
                let count = band.len() / 3;
                let ch_c = &ch_s[p0 * 3..(p0 + count) * 3];
                let low_c = &low_s[p0 * 3..(p0 + count) * 3];
                let lum_c = &lum_s[p0..p0 + count];
                let edge_c = &edge_s[p0..p0 + count];
                let reg_c = &reg_s[p0..p0 + count];
                let lift_c = &lift_s[p0..p0 + count];
                dispatch(scope, threads, move || {
                    for i in 0..count {
                        let damp = 1.0 - reg_c[i] * (0.6 * (1.0 - edge_c[i])) * lift_c[i];
                        let y = lum_c[i];
                        let b = i * 3;
                        for c in 0..3 {
                            let lf = low_c[b + c];
                            band[b + c] = y + lf + (ch_c[b + c] - lf) * damp;
                        }
                    }
                });
            }
        });
    } else {
        for (i, px) in dst_s.chunks_exact_mut(3).enumerate() {
            let damp = 1.0 - reg_s[i] * (0.6 * (1.0 - edge_s[i])) * lift_s[i];
            let y = lum_s[i];
            let b = i * 3;
            for c in 0..3 {
                let lf = low_s[b + c];
                px[c] = y + lf + (ch_s[b + c] - lf) * damp;
            }
        }
    }
    0
}

#[inline(always)]
fn tone_gain(y: f32, y1: f32, eps: f32, floor: f32, ceiling: f32) -> f32 {
    let eps_safe = eps.max(0.0);
    let span = ceiling - 4.0;
    let mut r = (y1 + eps_safe) / (y + eps_safe);
    if r < floor { r = floor; }
    if r > 4.0 {
        if span > 1e-6 {
            r = 4.0 + span * ((r - 4.0) / span).tanh();
        } else {
            r = r.min(ceiling.max(floor));
        }
    }
    let t = ((y - 0.001) * (1.0 / 0.011)).clamp(0.0, 1.0);
    let lifted = 1.0 + (r - 1.0) * (t * t * (3.0 - 2.0 * t));
    if r > 1.0 { lifted } else { r }
}

/// `rv_tone_ratio_f32` without the ratio plane, on `rgb` itself, followed by
/// `np.maximum(rgb, 0)`: one pass instead of two and no second picture.
///
/// # Safety
/// `rgb` has `n * 3` f32 that nothing else is using, `y0` and `y1` have `n`.
#[no_mangle]
pub unsafe extern "C" fn rv_tone_scale_f32(
    rgb: *mut f32, y0: *const f32, y1: *const f32,
    n: usize, eps: f32, floor: f32, ceiling: f32, threads: u32,
) -> i32 {
    if !valid_rgb_len(n) || rgb.is_null() || y0.is_null() || y1.is_null() {
        return -1;
    }
    let y0 = slice::from_raw_parts(y0, n);
    let y1 = slice::from_raw_parts(y1, n);
    mask_kernels::rows(slice::from_raw_parts_mut(rgb, n * 3), 3, threads, |first, part| {
        let ys = y0[first..].iter().zip(&y1[first..]);
        for (px, (&y0, &y1)) in part.chunks_exact_mut(3).zip(ys) {
            let r = tone_gain(y0, y1, eps, floor, ceiling);
            for x in px {
                let v = *x * r;
                *x = if v <= 0.0 { 0.0 } else { v };
            }
        }
    });
    0
}

/// # Safety
/// src/dst are RGB, y0/y1 and optional ratio are planes. Outputs must not overlap
/// each other or inputs. All pointers except ratio must be valid and aligned.
#[no_mangle]
pub unsafe extern "C" fn rv_tone_ratio_f32(
    src: *const f32, y0: *const f32, y1: *const f32, dst: *mut f32,
    ratio: *mut f32, n: usize, eps: f32, floor: f32, ceiling: f32,
) -> i32 {
    if !valid_rgb_len(n) || src.is_null() || y0.is_null() || y1.is_null() || dst.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src, n * 3);
    let dst = slice::from_raw_parts_mut(dst, n * 3);
    let y0 = slice::from_raw_parts(y0, n);
    let y1 = slice::from_raw_parts(y1, n);
    let gain = |i: usize| tone_gain(y0[i], y1[i], eps, floor, ceiling);
    if n >= 256 * 1024 {
        let threads = resolve_threads(0, (n / 131072).min(8));
        let chunk = n.div_ceil(threads);
        if ratio.is_null() {
            scope(|scope| {
                for (k, band) in dst.chunks_mut(3 * chunk).enumerate() {
                    let p0 = k * chunk;
                    dispatch(scope, threads, move || {
                        for (j, px) in band.chunks_exact_mut(3).enumerate() {
                            let i = p0 + j;
                            let r = gain(i);
                            for c in 0..3 { px[c] = src[3 * i + c] * r; }
                        }
                    });
                }
            });
        } else {
            let ratio_s = slice::from_raw_parts_mut(ratio, n);
            scope(|scope| {
                for (k, (band, rband)) in dst.chunks_mut(3 * chunk).zip(ratio_s.chunks_mut(chunk)).enumerate() {
                    let p0 = k * chunk;
                    dispatch(scope, threads, move || {
                        for (j, px) in band.chunks_exact_mut(3).enumerate() {
                            let i = p0 + j;
                            let r = gain(i);
                            rband[j] = r;
                            for c in 0..3 { px[c] = src[3 * i + c] * r; }
                        }
                    });
                }
            });
        }
    } else {
        for i in 0..n {
            let r = gain(i);
            if !ratio.is_null() { *ratio.add(i) = r; }
            for c in 0..3 { dst[3 * i + c] = src[3 * i + c] * r; }
        }
    }
    0
}

/// # Safety
/// acc and sum are disjoint, writable RGB and scalar buffers, respectively.
/// frame and weight are separate readable RGB and scalar buffers.
#[no_mangle]
pub unsafe extern "C" fn rv_stack_accumulate_f32(
    acc: *mut f32, sum: *mut f32, frame: *const f32, weight: *const f32, n: usize,
) -> i32 {
    if !valid_rgb_len(n) || acc.is_null() || sum.is_null() || frame.is_null() || weight.is_null() {
        return -1;
    }
    let acc = slice::from_raw_parts_mut(acc, 3*n);
    let sum = slice::from_raw_parts_mut(sum, n);
    for i in 0..n {
        let w = *weight.add(i);
        sum[i] += w;
        for c in 0..3 { acc[3*i+c] += *frame.add(3*i+c) * w; }
    }
    0
}

/// Parallel BT.709 luminance plane from clipped RGB f32 `[0, 1]`.
#[no_mangle]
pub unsafe extern "C" fn rv_rgb_luma_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels) || src_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels);
    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread).enumerate() {
            let start = ti * px_per_thread * 3;
            let schunk = &src[start..start + dchunk.len() * 3];
            dispatch(s, threads, move || {
                for (i, d) in dchunk.iter_mut().enumerate() {
                    let b = i * 3;
                    let r = unsafe { *schunk.get_unchecked(b) }.clamp(0.0, 1.0);
                    let g = unsafe { *schunk.get_unchecked(b + 1) }.clamp(0.0, 1.0);
                    let bl = unsafe { *schunk.get_unchecked(b + 2) }.clamp(0.0, 1.0);
                    *d = 0.2126 * r + 0.7152 * g + 0.0722 * bl;
                }
            });
        }
    });
    0
}

/// Fused full-res Dehaze / Haze transmission blend + positive midtone contrast restore.
#[no_mangle]
pub unsafe extern "C" fn rv_dehaze_blend_f32(
    src_ptr: *const f32,
    t_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    a0: f32,
    a1: f32,
    a2: f32,
    amount: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels) || src_ptr.is_null() || t_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let t_plane = slice::from_raw_parts(t_ptr, n_pixels);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);

    let strength = amount.abs() / 100.0;
    let inv_strength = 1.0 - strength;
    let positive = amount > 0.0;

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / 3;
            let schunk = &src[p0 * 3..(p0 + count) * 3];
            let tchunk = &t_plane[p0..p0 + count];
            dispatch(s, threads, move || {
                if positive {
                    let boost_k = 0.12 * strength;
                    for p in 0..count {
                        let b = p * 3;
                        let s0 = unsafe { *schunk.get_unchecked(b) }.max(0.0);
                        let s1 = unsafe { *schunk.get_unchecked(b + 1) }.max(0.0);
                        let s2 = unsafe { *schunk.get_unchecked(b + 2) }.max(0.0);
                        let inv_t = 1.0 / unsafe { *tchunk.get_unchecked(p) }.max(0.12);

                        let o0 = s0 * inv_strength + ((s0 - a0) * inv_t + a0) * strength;
                        let o1 = s1 * inv_strength + ((s1 - a1) * inv_t + a1) * strength;
                        let o2 = s2 * inv_strength + ((s2 - a2) * inv_t + a2) * strength;

                        let luma = 0.2126 * o0 + 0.7152 * o1 + 0.0722 * o2;
                        let mid = ((luma - 0.15) * (1.0 / 0.70)).clamp(0.0, 1.0);
                        let boost = 1.0 + boost_k * mid;
                        unsafe {
                            *dchunk.get_unchecked_mut(b) = (o0 * boost).max(0.0);
                            *dchunk.get_unchecked_mut(b + 1) = (o1 * boost).max(0.0);
                            *dchunk.get_unchecked_mut(b + 2) = (o2 * boost).max(0.0);
                        }
                    }
                } else {
                    let haze_k = strength * 0.85;
                    for p in 0..count {
                        let b = p * 3;
                        let s0 = unsafe { *schunk.get_unchecked(b) }.max(0.0);
                        let s1 = unsafe { *schunk.get_unchecked(b + 1) }.max(0.0);
                        let s2 = unsafe { *schunk.get_unchecked(b + 2) }.max(0.0);
                        let hm = haze_k * (1.0 - unsafe { *tchunk.get_unchecked(p) });
                        let keep = 1.0 - hm;
                        unsafe {
                            *dchunk.get_unchecked_mut(b) = (s0 * keep + a0 * hm).max(0.0);
                            *dchunk.get_unchecked_mut(b + 1) = (s1 * keep + a1 * hm).max(0.0);
                            *dchunk.get_unchecked_mut(b + 2) = (s2 * keep + a2 * hm).max(0.0);
                        }
                    }
                }
            });
        }
    });
    0
}

/// Fused luminance unsharp mask combine for Sharpness and Clarity2012.
#[no_mangle]
pub unsafe extern "C" fn rv_unsharp_luma_f32(
    src_ptr: *const f32,
    y_ptr: *const f32,
    blurred_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    amount: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels)
        || src_ptr.is_null()
        || y_ptr.is_null()
        || blurred_ptr.is_null()
        || dst_ptr.is_null()
    {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let y_plane = slice::from_raw_parts(y_ptr, n_pixels);
    let b_plane = slice::from_raw_parts(blurred_ptr, n_pixels);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / 3;
            let schunk = &src[p0 * 3..(p0 + count) * 3];
            let ychunk = &y_plane[p0..p0 + count];
            let bchunk = &b_plane[p0..p0 + count];
            dispatch(s, threads, move || {
                for p in 0..count {
                    let y = unsafe { *ychunk.get_unchecked(p) };
                    let bl = unsafe { *bchunk.get_unchecked(p) };
                    let y2 = (y + (y - bl) * amount).clamp(0.0, 1.0);
                    let scale = y2 / y.max(1e-4);
                    let b = p * 3;
                    unsafe {
                        let r = (*schunk.get_unchecked(b)).clamp(0.0, 1.0);
                        let g = (*schunk.get_unchecked(b + 1)).clamp(0.0, 1.0);
                        let bv = (*schunk.get_unchecked(b + 2)).clamp(0.0, 1.0);
                        *dchunk.get_unchecked_mut(b) = (r * scale).clamp(0.0, 1.0);
                        *dchunk.get_unchecked_mut(b + 1) = (g * scale).clamp(0.0, 1.0);
                        *dchunk.get_unchecked_mut(b + 2) = (bv * scale).clamp(0.0, 1.0);
                    }
                }
            });
        }
    });
    0
}

/// Fused purple/green chromatic defringe pass with luminance-edge gating.
#[no_mangle]
pub unsafe extern "C" fn rv_defringe_f32(
    src_ptr: *const f32,
    lum_ptr: *const f32,
    blurred_lum_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    strength: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels)
        || src_ptr.is_null()
        || lum_ptr.is_null()
        || blurred_lum_ptr.is_null()
        || dst_ptr.is_null()
    {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let lum_plane = slice::from_raw_parts(lum_ptr, n_pixels);
    let blum_plane = slice::from_raw_parts(blurred_lum_ptr, n_pixels);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = (n_pixels + threads - 1) / threads;

    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / 3;
            let schunk = &src[p0 * 3..(p0 + count) * 3];
            let lchunk = &lum_plane[p0..p0 + count];
            let bchunk = &blum_plane[p0..p0 + count];
            dispatch(s, threads, move || {
                for p in 0..count {
                    let b = p * 3;
                    let r = unsafe { *schunk.get_unchecked(b) }.clamp(0.0, 1.0);
                    let g = unsafe { *schunk.get_unchecked(b + 1) }.clamp(0.0, 1.0);
                    let bl = unsafe { *schunk.get_unchecked(b + 2) }.clamp(0.0, 1.0);
                    let lum = unsafe { *lchunk.get_unchecked(p) };
                    let blum = unsafe { *bchunk.get_unchecked(p) };

                    let fringe = (r + bl - 2.0 * g).abs();
                    let span = r.max(g).max(bl) - r.min(g).min(bl);
                    let color_mask = (fringe / (span + 1e-4)).clamp(0.0, 1.0);
                    let edge = (lum - blum).abs();
                    let edge_weight = edge / (edge + 0.04);
                    let factor = 1.0 - (color_mask * edge_weight * strength) * 0.9;

                    unsafe {
                        *dchunk.get_unchecked_mut(b) = (lum + (r - lum) * factor).max(0.0);
                        *dchunk.get_unchecked_mut(b + 1) = (lum + (g - lum) * factor).max(0.0);
                        *dchunk.get_unchecked_mut(b + 2) = (lum + (bl - lum) * factor).max(0.0);
                    }
                }
            });
        }
    });
    0
}

/// Parallel scene-linear luminance -> PV2012 perceptual working space via base LUT.
#[no_mangle]
pub unsafe extern "C" fn rv_scene_to_perceptual_f32(
    lum_ptr: *const f32,
    lut_ptr: *const f32,
    lut_len: usize,
    dst_ptr: *mut f32,
    n: usize,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n) || lum_ptr.is_null() || lut_ptr.is_null() || dst_ptr.is_null() || lut_len < 2 {
        return -1;
    }
    let lum = slice::from_raw_parts(lum_ptr, n);
    let lut = slice::from_raw_parts(lut_ptr, lut_len);
    let dst = slice::from_raw_parts_mut(dst_ptr, n);
    let max_idx = lut_len - 1;
    let scale = max_idx as f32;

    let threads = resolve_threads(n_threads, (n / 32768).max(1));
    let chunk = n.div_ceil(threads);
    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let p0 = ti * chunk;
            let lchunk = &lum[p0..p0 + dchunk.len()];
            dispatch(s, threads, move || {
                for (d, &lv) in dchunk.iter_mut().zip(lchunk.iter()) {
                    let t0 = lv.max(0.0);
                    let t = (t0 / (t0 + 0.25)).clamp(0.0, 1.0);
                    let yi = t * scale;
                    let lo = yi.floor() as usize;
                    let hi = (lo + 1).min(max_idx);
                    let frac = yi - lo as f32;
                    let v0 = unsafe { *lut.get_unchecked(lo) };
                    let v1 = unsafe { *lut.get_unchecked(hi) };
                    *d = v0 * (1.0 - frac) + v1 * frac;
                }
            });
        }
    });
    0
}

/// Parallel linearly-interpolated 1D float32 LUT lookup on `[0, 1]` plane.
#[no_mangle]
pub unsafe extern "C" fn rv_apply_f32_lut(
    src_ptr: *const f32,
    lut_ptr: *const f32,
    lut_len: usize,
    dst_ptr: *mut f32,
    n: usize,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n) || src_ptr.is_null() || lut_ptr.is_null() || dst_ptr.is_null() || lut_len < 2 {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n);
    let lut = slice::from_raw_parts(lut_ptr, lut_len);
    let dst = slice::from_raw_parts_mut(dst_ptr, n);
    let max_idx = lut_len - 1;
    let scale = max_idx as f32;

    let threads = resolve_threads(n_threads, (n / 32768).max(1));
    let chunk = n.div_ceil(threads);
    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(chunk).enumerate() {
            let p0 = ti * chunk;
            let schunk = &src[p0..p0 + dchunk.len()];
            dispatch(s, threads, move || {
                for (d, &sv) in dchunk.iter_mut().zip(schunk.iter()) {
                    let yi = sv.clamp(0.0, 1.0) * scale;
                    let lo = yi.floor() as usize;
                    let hi = (lo + 1).min(max_idx);
                    let frac = yi - lo as f32;
                    let v0 = unsafe { *lut.get_unchecked(lo) };
                    let v1 = unsafe { *lut.get_unchecked(hi) };
                    *d = v0 * (1.0 - frac) + v1 * frac;
                }
            });
        }
    });
    0
}

/// Fused WB/Tint + Exposure + optional Dodge/Burn (`exp2(mask * stops)`) in one pass.
#[no_mangle]
pub unsafe extern "C" fn rv_wb_exposure_db_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    n_pixels: usize,
    r_mul: f32,
    g_mul: f32,
    b_mul: f32,
    db_mask_ptr: *const f32,
    db_stops: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels) || src_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 3);
    let db_mask = if db_mask_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(db_mask_ptr, n_pixels))
    };

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = n_pixels.div_ceil(threads);
    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * 3).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / 3;
            let schunk = &src[p0 * 3..(p0 + count) * 3];
            let mchunk = db_mask.map(|m| &m[p0..p0 + count]);
            dispatch(s, threads, move || {
                if let Some(mc) = mchunk {
                    for p in 0..count {
                        let gain = (mc[p] * db_stops).exp2();
                        let b = p * 3;
                        unsafe {
                            *dchunk.get_unchecked_mut(b) = *schunk.get_unchecked(b) * (r_mul * gain);
                            *dchunk.get_unchecked_mut(b + 1) = *schunk.get_unchecked(b + 1) * (g_mul * gain);
                            *dchunk.get_unchecked_mut(b + 2) = *schunk.get_unchecked(b + 2) * (b_mul * gain);
                        }
                    }
                } else {
                    for p in 0..count {
                        let b = p * 3;
                        unsafe {
                            *dchunk.get_unchecked_mut(b) = *schunk.get_unchecked(b) * r_mul;
                            *dchunk.get_unchecked_mut(b + 1) = *schunk.get_unchecked(b + 1) * g_mul;
                            *dchunk.get_unchecked_mut(b + 2) = *schunk.get_unchecked(b + 2) * b_mul;
                        }
                    }
                }
            });
        }
    });
    0
}

/// Fused Mertens HDR exposure-fusion weight map (well-exposedness, highlight/shadow
/// conditioning, closed-form 3-channel saturation std, optional Laplacian contrast).
#[no_mangle]
pub unsafe extern "C" fn rv_hdr_mertens_weight_f32(
    rgb_ptr: *const f32,
    gray_ptr: *const f32,
    ref_gray_ptr: *const f32,
    scene_hl_ptr: *const f32,
    scene_sh_ptr: *const f32,
    lap_ptr: *const f32,
    out_w_ptr: *mut f32,
    n_pixels: usize,
    midtone_w: f32,
    hl_exp: f32,
    sh_exp: f32,
    per_image_hl: i32,
    per_image_sh: i32,
    contrast_w: f32,
    sat_w: f32,
    user_w: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels)
        || rgb_ptr.is_null()
        || gray_ptr.is_null()
        || ref_gray_ptr.is_null()
        || scene_hl_ptr.is_null()
        || scene_sh_ptr.is_null()
        || out_w_ptr.is_null()
    {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb_ptr, n_pixels * 3);
    let gray = slice::from_raw_parts(gray_ptr, n_pixels);
    let ref_gray = slice::from_raw_parts(ref_gray_ptr, n_pixels);
    let scene_hl = slice::from_raw_parts(scene_hl_ptr, n_pixels);
    let scene_sh = slice::from_raw_parts(scene_sh_ptr, n_pixels);
    let lap = if lap_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(lap_ptr, n_pixels))
    };
    let out_w = slice::from_raw_parts_mut(out_w_ptr, n_pixels);

    let do_mid = (midtone_w - 1.0).abs() > 1e-6;
    let do_hl = (hl_exp - 1.0).abs() > 1e-6;
    let do_sh = (sh_exp - 1.0).abs() > 1e-6;
    let do_con = contrast_w > 0.0 && lap.is_some();
    let do_sat = sat_w > 0.0;
    let pi_hl = per_image_hl != 0;
    let pi_sh = per_image_sh != 0;
    let inv_2sig2 = -0.5f32 / (0.2f32 * 0.2f32);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let chunk = n_pixels.div_ceil(threads);
    scope(|s| {
        for (ti, ochunk) in out_w.chunks_mut(chunk).enumerate() {
            let p0 = ti * chunk;
            let count = ochunk.len();
            let rchunk = &rgb[p0 * 3..(p0 + count) * 3];
            let gchunk = &gray[p0..p0 + count];
            let rgchunk = &ref_gray[p0..p0 + count];
            let hlchunk = &scene_hl[p0..p0 + count];
            let shchunk = &scene_sh[p0..p0 + count];
            let lchunk = lap.map(|l| &l[p0..p0 + count]);
            dispatch(s, threads, move || {
                for i in 0..count {
                    let b = i * 3;
                    let r = unsafe { *rchunk.get_unchecked(b) };
                    let g = unsafe { *rchunk.get_unchecked(b + 1) };
                    let bl = unsafe { *rchunk.get_unchecked(b + 2) };
                    let dr = r - 0.5;
                    let dg = g - 0.5;
                    let db = bl - 0.5;
                    let mut we = ((dr * dr + dg * dg + db * db) * inv_2sig2).exp();
                    if do_mid {
                        we = we.powf(midtone_w);
                    }
                    if do_hl {
                        let hl_mod = if pi_hl {
                            hlchunk[i]
                        } else {
                            hlchunk[i] * ((rgchunk[i] - gchunk[i]) * 4.0).clamp(0.0, 1.0)
                        };
                        we *= (1.0 + (hl_exp - 1.0) * hl_mod).max(0.0);
                    }
                    if do_sh {
                        let sh_mod = if pi_sh {
                            shchunk[i]
                        } else {
                            shchunk[i] * ((gchunk[i] - rgchunk[i]) * 4.0).clamp(0.0, 1.0)
                        };
                        we *= (1.0 + (sh_exp - 1.0) * sh_mod).max(0.0);
                    }
                    if do_con {
                        let lv = unsafe { *lchunk.unwrap_unchecked().get_unchecked(i) };
                        we *= (lv + 1e-4).powf(contrast_w);
                    }
                    if do_sat {
                        let mean = (r + g + bl) * (1.0 / 3.0);
                        let sr = r - mean;
                        let sg = g - mean;
                        let sb = bl - mean;
                        let std = ((sr * sr + sg * sg + sb * sb) * (1.0 / 3.0)).sqrt();
                        we *= (std + 1e-4).powf(sat_w);
                    }
                    ochunk[i] = we * user_w + 1e-12;
                }
            });
        }
    });
    0
}

/// Parallel in-place weighted Laplacian pyramid band accumulate: `dst[i] += band[i] * w[i]`.
#[no_mangle]
pub unsafe extern "C" fn rv_pyr_accum_f32(
    dst_ptr: *mut f32,
    band_ptr: *const f32,
    w_ptr: *const f32,
    n_pixels: usize,
    channels: usize,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels) || dst_ptr.is_null() || band_ptr.is_null() || w_ptr.is_null() || (channels != 1 && channels != 3) {
        return -1;
    }
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * channels);
    let band = slice::from_raw_parts(band_ptr, n_pixels * channels);
    let w = slice::from_raw_parts(w_ptr, n_pixels);

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = n_pixels.div_ceil(threads);
    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * channels).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / channels;
            let bchunk = &band[p0 * channels..(p0 + count) * channels];
            let wchunk = &w[p0..p0 + count];
            dispatch(s, threads, move || {
                if channels == 3 {
                    for p in 0..count {
                        let wv = wchunk[p];
                        let o = p * 3;
                        unsafe {
                            *dchunk.get_unchecked_mut(o) += *bchunk.get_unchecked(o) * wv;
                            *dchunk.get_unchecked_mut(o + 1) += *bchunk.get_unchecked(o + 1) * wv;
                            *dchunk.get_unchecked_mut(o + 2) += *bchunk.get_unchecked(o + 2) * wv;
                        }
                    }
                } else {
                    for p in 0..count {
                        dchunk[p] += bchunk[p] * wchunk[p];
                    }
                }
            });
        }
    });
    0
}

/// Fused extended-dynamic-range sRGB OETF + uint16 RGBX64 pack (alpha=65535).
#[no_mangle]
pub unsafe extern "C" fn rv_encode_edr_rgbx64(
    rgb_ptr: *const f32,
    dst_ptr: *mut u16,
    n_pixels: usize,
    peak_display: f32,
    scale: f32,
    n_threads: u32,
) -> i32 {
    if !valid_rgb_len(n_pixels) || rgb_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb_ptr, n_pixels * 3);
    let dst = slice::from_raw_parts_mut(dst_ptr, n_pixels * 4);
    let inv_gamma = 1.0f32 / 2.4f32;

    let threads = resolve_threads(n_threads, (n_pixels / 32768).max(1));
    let px_per_thread = n_pixels.div_ceil(threads);
    scope(|s| {
        for (ti, dchunk) in dst.chunks_mut(px_per_thread * 4).enumerate() {
            let p0 = ti * px_per_thread;
            let count = dchunk.len() / 4;
            let schunk = &rgb[p0 * 3..(p0 + count) * 3];
            dispatch(s, threads, move || {
                for p in 0..count {
                    let sb = p * 3;
                    let db = p * 4;
                    for c in 0..3 {
                        let x = unsafe { *schunk.get_unchecked(sb + c) }.clamp(0.0, peak_display);
                        let enc = if x <= 0.0031308 {
                            x * 12.92
                        } else {
                            1.055 * x.powf(inv_gamma) - 0.055
                        };
                        let u = (enc * scale + 0.5).clamp(0.0, 65535.0) as u16;
                        unsafe { *dchunk.get_unchecked_mut(db + c) = u };
                    }
                    unsafe { *dchunk.get_unchecked_mut(db + 3) = 65535u16 };
                }
            });
        }
    });
    0
}
