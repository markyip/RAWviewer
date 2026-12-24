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
