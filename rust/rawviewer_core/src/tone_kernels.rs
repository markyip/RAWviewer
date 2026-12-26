//! Small per-pixel steps between the tone stage's bigger kernels.
//!
//! Same contract as `mask_kernels`: packed C-order f32 buffers owned by
//! Python, 0 on success, -1 on a rejected argument. Every formula is the
//! NumPy one, operation for operation, so the results are the same bits.
use super::mask_kernels::{plane_len, rows};
use std::slice;

/// One result per element of `a`, by `op`:
/// 0: `a * b`; 1: `a / b` where `b > s`, else `a`; 2: `maximum(a, 0) + s` (no `b`).
///
/// # Safety
/// `a`, `b` (null for op 2) and `out` have `n` f32; `out` overlaps neither.
#[no_mangle]
pub unsafe extern "C" fn rv_plane_op_f32(
    op: u32,
    a: *const f32,
    b: *const f32,
    s: f32,
    out: *mut f32,
    n: usize,
    threads: u32,
) -> i32 {
    if a.is_null() || out.is_null() || op > 2 || (op < 2 && b.is_null()) || plane_len(n, 1).is_none() {
        return -1;
    }
    let a = slice::from_raw_parts(a, n);
    let b = if op < 2 { slice::from_raw_parts(b, n) } else { &[] };
    rows(slice::from_raw_parts_mut(out, n), 1, threads, |first, part| {
        let span = first..first + part.len();
        let a = &a[span.clone()];
        if op == 2 {
            for (o, &x) in part.iter_mut().zip(a) {
                *o = (if x < 0.0 { 0.0 } else { x }) + s;
            }
            return;
        }
        let pairs = part.iter_mut().zip(a.iter().zip(&b[span]));
        if op == 0 {
            pairs.for_each(|(o, (&x, &y))| *o = x * y);
        } else {
            pairs.for_each(|(o, (&x, &y))| *o = if y > s { x / y } else { x });
        }
    });
    0
}

/// `x = a * x + b`, in place.
///
/// # Safety
/// `a`, `b` and `x` have `n` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_mul_add_f32(a: *const f32, b: *const f32, x: *mut f32, n: usize, threads: u32) -> i32 {
    if a.is_null() || b.is_null() || x.is_null() || plane_len(n, 1).is_none() {
        return -1;
    }
    let (a, b) = (slice::from_raw_parts(a, n), slice::from_raw_parts(b, n));
    rows(slice::from_raw_parts_mut(x, n), 1, threads, |first, part| {
        let end = first + part.len();
        for (x, (&a, &b)) in part.iter_mut().zip(a[first..end].iter().zip(&b[first..end])) {
            *x = a * *x + b;
        }
    });
    0
}

/// Contrast `(y - 0.5) * factor + 0.5`, then the black and white points
/// `(y - black) / span`, then a clip to 0..1. A `factor` of 1 or a `span` of
/// 0 leaves that step out.
///
/// # Safety
/// `y` and `out` have `n` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_tone_points_f32(
    y: *const f32,
    factor: f32,
    black: f32,
    span: f32,
    out: *mut f32,
    n: usize,
    threads: u32,
) -> i32 {
    if y.is_null() || out.is_null() || plane_len(n, 1).is_none() {
        return -1;
    }
    let y = slice::from_raw_parts(y, n);
    rows(slice::from_raw_parts_mut(out, n), 1, threads, |first, part| {
        let y = &y[first..first + part.len()];
        let contrast = |v: f32| (v - 0.5) * factor + 0.5;
        let points = |v: f32| (v - black) / span;
        // Two tests, so that NaN passes through as in np.clip.
        let clip = |v: f32| if v < 0.0 { 0.0 } else if v > 1.0 { 1.0 } else { v };
        let pairs = part.iter_mut().zip(y);
        match (factor != 1.0, span != 0.0) {
            (true, true) => pairs.for_each(|(o, &v)| *o = clip(points(contrast(v)))),
            (true, false) => pairs.for_each(|(o, &v)| *o = clip(contrast(v))),
            (false, true) => pairs.for_each(|(o, &v)| *o = clip(points(v))),
            (false, false) => pairs.for_each(|(o, &v)| *o = clip(v)),
        }
    });
    0
}
