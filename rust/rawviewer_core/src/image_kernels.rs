//! Whole-image helpers for the preview path (fifth Rust migration).
//!
//! Same contract as `mask_kernels`: packed C-order f32 buffers owned by
//! Python, 0 on success, -1 on a rejected argument.
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, resolve_threads, scope};
use std::slice;

/// One output sample: first source index and its weights in `taps`.
struct Cell {
    first: usize,
    from: usize,
    to: usize,
}

/// OpenCV's `computeResizeAreaTab`: how much of each source sample falls
/// inside each output cell, for a shrink from `src` to `dst` samples.
fn area_table(src: usize, dst: usize) -> (Vec<Cell>, Vec<f32>) {
    let scale = src as f64 / dst as f64;
    let mut cells = Vec::with_capacity(dst);
    let mut taps = Vec::with_capacity(src + 2 * dst);
    for d in 0..dst {
        let a = d as f64 * scale;
        let b = a + scale;
        let width = scale.min(src as f64 - a);
        let last = (b.floor() as usize).min(src - 1);
        let begin = (a.ceil() as usize).min(last);
        let from = taps.len();
        let mut first = begin;
        if begin as f64 - a > 1e-3 {
            first = begin - 1;
            taps.push(((begin as f64 - a) / width) as f32);
        }
        for _ in begin..last {
            taps.push((1.0 / width) as f32);
        }
        if b - last as f64 > 1e-3 {
            taps.push(((b - last as f64).min(1.0).min(width) / width) as f32);
        }
        if taps.len() == from {
            taps.push(1.0);
        }
        cells.push(Cell { first, from, to: taps.len() });
    }
    (cells, taps)
}

/// Sum one row's cells horizontally, `C` channels at a time.
fn reduce_row<const C: usize>(row: &[f32], cells: &[Cell], taps: &[f32], out: &mut [f32]) {
    for (cell, px) in cells.iter().zip(out.chunks_exact_mut(C)) {
        let weights = &taps[cell.from..cell.to];
        let src = &row[cell.first * C..(cell.first + weights.len()) * C];
        let mut acc = [0.0f32; C];
        for (s, &w) in src.chunks_exact(C).zip(weights) {
            for c in 0..C {
                acc[c] += s[c] * w;
            }
        }
        px.copy_from_slice(&acc);
    }
}

/// `cv2.resize(src, (dw, dh), interpolation=INTER_AREA)` for shrinking f32
/// images of 1 or 3 channels. Agrees with OpenCV to float rounding.
///
/// # Safety
/// `src` has `sh * sw * channels` f32, `dst` `dh * dw * channels`; disjoint.
#[no_mangle]
pub unsafe extern "C" fn rv_shrink_area_f32(
    src: *const f32,
    sh: usize,
    sw: usize,
    channels: usize,
    dst: *mut f32,
    dh: usize,
    dw: usize,
    threads: u32,
) -> i32 {
    if src.is_null() || dst.is_null() || (channels != 1 && channels != 3) || dh > sh || dw > sw {
        return -1;
    }
    let sizes = (plane_len(sh, sw), plane_len(dh, dw));
    let (Some(sn), Some(dn)) = sizes else {
        return -1;
    };
    let (Some(sn), Some(dn)) = (plane_len(sn, channels), plane_len(dn, channels)) else {
        return -1;
    };
    let src = slice::from_raw_parts(src, sn);
    let dst = slice::from_raw_parts_mut(dst, dn);
    let (ycells, ytaps) = area_table(sh, dh);
    let (xcells, xtaps) = area_table(sw, dw);
    let (ycells, ytaps, xcells, xtaps) = (&ycells, &ytaps, &xcells, &xtaps);
    let (in_row, out_row) = (sw * channels, dw * channels);
    let pieces = resolve_threads(threads, (sn / 65536).clamp(1, dh));
    let per = dh.div_ceil(pieces);
    scope(|jobs| {
        for (k, part) in dst.chunks_mut(per * out_row).enumerate() {
            dispatch(jobs, pieces, move || {
                let mut acc = vec![0.0f32; in_row];
                for (i, out) in part.chunks_exact_mut(out_row).enumerate() {
                    let cell = &ycells[k * per + i];
                    acc.fill(0.0);
                    for (j, &w) in ytaps[cell.from..cell.to].iter().enumerate() {
                        let at = (cell.first + j) * in_row;
                        for (a, &s) in acc.iter_mut().zip(&src[at..at + in_row]) {
                            *a += s * w;
                        }
                    }
                    if channels == 1 {
                        reduce_row::<1>(&acc, xcells, xtaps, out);
                    } else {
                        reduce_row::<3>(&acc, xcells, xtaps, out);
                    }
                }
            });
        }
    });
    0
}

/// `np.maximum(a, 0, out=a)`: negatives become 0 in place, NaN stays.
///
/// # Safety
/// `a` has n writable f32 that nothing else is using.
#[no_mangle]
pub unsafe extern "C" fn rv_floor_zero_f32(a: *mut f32, n: usize, threads: u32) -> i32 {
    if a.is_null() || plane_len(n, 1).is_none() {
        return -1;
    }
    rows(slice::from_raw_parts_mut(a, n), 1, threads, |_, part| {
        for x in part {
            *x = if *x <= 0.0 { 0.0 } else { *x };
        }
    });
    0
}

/// `src * gain` as f32, exactly as `np.multiply(src, np.float32(gain), dtype=np.float32)`.
///
/// # Safety
/// `src` has `n` u16 and `dst` `n` f32 that nothing else is using.
#[no_mangle]
pub unsafe extern "C" fn rv_scale_u16_f32(src: *const u16, dst: *mut f32, n: usize, gain: f32, threads: u32) -> i32 {
    if src.is_null() || dst.is_null() || n == 0 || n > isize::MAX as usize / 4 {
        return -1;
    }
    let src = std::slice::from_raw_parts(src, n);
    crate::mask_kernels::rows(std::slice::from_raw_parts_mut(dst, n), 1, threads, |first, part| {
        for (to, &v) in part.iter_mut().zip(&src[first..]) {
            *to = v as f32 * gain;
        }
    });
    0
}

/// Pixels of `N` bytes; output pixel (x, y) is input pixel `origin + x * across + y * down`.
unsafe fn turn<const N: usize>(
    src: *const u8, dst: *mut u8, width: usize, height: usize, origin: i64, across: i64, down: i64, threads: u32,
) {
    // Small squares: a turned row takes each pixel from another input row.
    const SIDE: usize = 32;
    let src = std::slice::from_raw_parts(src as *const [u8; N], width * height);
    let dst = std::slice::from_raw_parts_mut(dst as *mut [u8; N], width * height);
    crate::mask_kernels::rows(dst, width, threads, |first, part| {
        for (block, rows) in part.chunks_mut(SIDE * width).enumerate() {
            let top = first + block * SIDE;
            for left in (0..width).step_by(SIDE) {
                let right = (left + SIDE).min(width);
                for (y, row) in rows.chunks_exact_mut(width).enumerate() {
                    let mut at = origin + left as i64 * across + (top + y) as i64 * down;
                    for to in &mut row[left..right] {
                        *to = src[at as usize];
                        at += across;
                    }
                }
            }
        }
    });
}

/// Turns or mirrors a packed picture of `pixel` bytes per pixel (3, 6 or 12).
/// `width` and `height` are the output's.
///
/// # Safety
/// `src` and `dst` have `width * height * pixel` bytes and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_turn_picture(
    src: *const u8, dst: *mut u8, width: usize, height: usize, pixel: usize,
    origin: i64, across: i64, down: i64, threads: u32,
) -> i32 {
    let Some(count) = width.checked_mul(height).filter(|&n| n > 0 && n <= 1 << 31) else {
        return -1;
    };
    if src.is_null() || dst.is_null() {
        return -1;
    }
    // The steps are straight lines, so the corners bound every position.
    let (w, h) = (width as i128 - 1, height as i128 - 1);
    for (x, y) in [(0, 0), (w, 0), (0, h), (w, h)] {
        let at = origin as i128 + x * across as i128 + y * down as i128;
        if at < 0 || at >= count as i128 {
            return -1;
        }
    }
    match pixel {
        3 => turn::<3>(src, dst, width, height, origin, across, down, threads),
        6 => turn::<6>(src, dst, width, height, origin, across, down, threads),
        12 => turn::<12>(src, dst, width, height, origin, across, down, threads),
        _ => return -1,
    }
    0
}
