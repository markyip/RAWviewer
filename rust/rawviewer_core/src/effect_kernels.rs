//! Colour Grading, Point Color, Grain and Texture (fourth Rust migration).
//!
//! Same contract as `mask_kernels`: packed C-order f32 buffers owned by
//! Python, 0 on success, -1 on a rejected argument. Each kernel repeats its
//! NumPy expression step by step. Point Color follows OpenCV's float HSV
//! formulas, which OpenCV evaluates in its own SIMD order, so it agrees to
//! float rounding rather than bit for bit.
use super::hsv_to_rgb_f32;
use super::mask_kernels::{clip01, plane_len, rows};
use std::slice;

/// Values per Point Color slot, see `rust_mask_kernels.point_colors`.
const SLOT: usize = 10;

/// `np.clip(x, 0, None)`: NaN passes through.
#[inline(always)]
fn floor0(x: f32) -> f32 {
    if x < 0.0 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// `n` RGB pixels whose float count also fits a slice.
fn rgb_len(n: usize) -> Option<usize> {
    plane_len(n, 3)
}

/// Gain and RGB offset looked up by sqrt(luminance).
///
/// # Safety
/// `src`/`dst` have `n * 3` f32 and do not overlap; `gain` has `m`,
/// `offset` `m * 3`.
#[no_mangle]
pub unsafe extern "C" fn rv_color_grade_f32(
    src: *const f32,
    dst: *mut f32,
    n: usize,
    gain: *const f32,
    offset: *const f32,
    m: usize,
    threads: u32,
) -> i32 {
    let Some(len) = rgb_len(n) else {
        return -1;
    };
    if src.is_null() || dst.is_null() || gain.is_null() || offset.is_null() || m < 2 || m > 1 << 20 {
        return -1;
    }
    let src = slice::from_raw_parts(src, len);
    let dst = slice::from_raw_parts_mut(dst, len);
    let gain = slice::from_raw_parts(gain, m);
    let offset = slice::from_raw_parts(offset, m * 3);
    let table: Vec<[f32; 4]> = gain
        .iter()
        .zip(offset.chunks_exact(3))
        .map(|(g, o)| [*g, o[0], o[1], o[2]])
        .collect();
    let top = (m - 1) as f32;
    rows(dst, 3, threads, |p0, out| {
        let src = &src[p0 * 3..p0 * 3 + out.len()];
        for (o, p) in out.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
            let (r, g, b) = (floor0(p[0]), floor0(p[1]), floor0(p[2]));
            let i = (clip01(luma(r, g, b)).sqrt() * top + 0.5) as usize;
            let t = &table[i.min(m - 1)];
            o[0] = floor0(r * t[0] + t[1]);
            o[1] = floor0(g * t[0] + t[2]);
            o[2] = floor0(b * t[0] + t[3]);
        }
    });
    0
}

/// Shift the pixels near each sampled colour; the rest are copied unchanged.
///
/// # Safety
/// `src`/`dst` have `n * 3` f32 and do not overlap; `slots` has `k * SLOT`.
#[no_mangle]
pub unsafe extern "C" fn rv_point_colors_f32(
    src: *const f32,
    dst: *mut f32,
    n: usize,
    slots: *const f32,
    k: usize,
    threads: u32,
) -> i32 {
    let Some(len) = rgb_len(n) else {
        return -1;
    };
    if src.is_null() || dst.is_null() || slots.is_null() || k == 0 || k > 64 {
        return -1;
    }
    let src = slice::from_raw_parts(src, len);
    let dst = slice::from_raw_parts_mut(dst, len);
    let slots = slice::from_raw_parts(slots, k * SLOT);
    rows(dst, 3, threads, |p0, out| {
        let src = &src[p0 * 3..p0 * 3 + out.len()];
        for (o, p) in out.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
            // OpenCV's float BGR2HSV, epsilons included.
            let (r, g, b) = (clip01(p[0]), clip01(p[1]), clip01(p[2]));
            let v = r.max(g).max(b);
            let diff = v - r.min(g).min(b);
            let s = diff / (v + f32::EPSILON);
            let scale = 60.0 / (diff + f32::EPSILON);
            let mut h = if v == r {
                (g - b) * scale
            } else if v == g {
                (b - r) * scale + 120.0
            } else {
                (r - g) * scale + 240.0
            };
            if h < 0.0 {
                h += 360.0;
            }
            let (mut dh, mut ds, mut dv, mut touched) = (0.0f32, 0.0f32, 0.0f32, false);
            for z in slots.chunks_exact(SLOT) {
                // hue, sat, val, hue importance, 3 reaches, 3 shifts
                let d = (h - z[0]).abs();
                let x = d.min(360.0 - d) / z[4] * z[3];
                let y = (s - z[1]) / z[5];
                let w = (v - z[2]) / z[6];
                let d2 = x * x + y * y + w * w;
                if d2 < 1.0 {
                    let t = 1.0 - d2.sqrt();
                    let w = t * t * (3.0 - 2.0 * t);
                    if w > 0.0 {
                        touched = true;
                        dh += w * z[7];
                        ds += w * z[8];
                        dv += w * z[9];
                    }
                }
            }
            if !touched {
                o.copy_from_slice(p);
                continue;
            }
            let (r, g, b) = hsv_to_rgb_f32(h + dh, clip01(s * (1.0 + ds)), v);
            let gain = (dv * 1.5).exp2();
            o[0] = clip01(r) * gain;
            o[1] = clip01(g) * gain;
            o[2] = clip01(b) * gain;
        }
    });
    0
}

/// Add a repeating noise tile to brightness, strongest in the midtones.
///
/// # Safety
/// `src`/`dst` have `h * w * 3` f32 and do not overlap; `tile` is
/// `tile_n * tile_n`.
#[no_mangle]
pub unsafe extern "C" fn rv_grain_f32(
    src: *const f32,
    dst: *mut f32,
    h: usize,
    w: usize,
    tile: *const f32,
    tile_n: usize,
    row0: usize,
    strength: f32,
    threads: u32,
) -> i32 {
    let Some(len) = plane_len(h, w).and_then(rgb_len) else {
        return -1;
    };
    let Some(tile_len) = plane_len(tile_n, tile_n) else {
        return -1;
    };
    if src.is_null() || dst.is_null() || tile.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src, len);
    let dst = slice::from_raw_parts_mut(dst, len);
    let tile = slice::from_raw_parts(tile, tile_len);
    let step = w * 3;
    rows(dst, step, threads, |y0, out| {
        for (k, line) in out.chunks_exact_mut(step).enumerate() {
            let y = y0 + k;
            let from = &src[y * step..(y + 1) * step];
            let noise = &tile[(row0 % tile_n + y) % tile_n * tile_n..][..tile_n];
            for (out, from) in line.chunks_mut(tile_n * 3).zip(from.chunks(tile_n * 3)) {
                for ((o, p), z) in out.chunks_exact_mut(3).zip(from.chunks_exact(3)).zip(noise) {
                    let (r, g, b) = (floor0(p[0]), floor0(p[1]), floor0(p[2]));
                    let l = clip01(luma(r, g, b));
                    let d = z * strength * l.powf(0.545) * (1.0 - 0.75 * l);
                    o[0] = floor0(r + d);
                    o[1] = floor0(g + d);
                    o[2] = floor0(b + d);
                }
            }
        }
    });
    0
}

/// Scale each pixel by its softened contrast against the blurred luminance.
///
/// # Safety
/// `rgb` has `n * 3` f32 (read and written), `y` and `base` have `n`.
#[no_mangle]
pub unsafe extern "C" fn rv_texture_f32(
    rgb: *mut f32,
    y: *const f32,
    base: *const f32,
    n: usize,
    amount: f32,
    boost: f32,
    threads: u32,
) -> i32 {
    let Some(len) = rgb_len(n) else {
        return -1;
    };
    if rgb.is_null() || y.is_null() || base.is_null() {
        return -1;
    }
    let rgb = slice::from_raw_parts_mut(rgb, len);
    let y = slice::from_raw_parts(y, n);
    let base = slice::from_raw_parts(base, n);
    rows(rgb, 3, threads, |p0, out| {
        let count = out.len() / 3;
        let (y, base) = (&y[p0..p0 + count], &base[p0..p0 + count]);
        for ((p, &y), &b) in out.chunks_exact_mut(3).zip(y).zip(base) {
            let mut d = (y / b.max(1e-4) - 1.0).clamp(-0.9, 4.0);
            d /= 1.0 + d.abs() * 5.0;
            d *= y / (y + 0.004);
            let f = (1.0 + d * amount * boost).clamp(0.2, 3.0);
            p[0] *= f;
            p[1] *= f;
            p[2] *= f;
        }
    });
    0
}

/// `*mut f32` for bands that never overlap.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn at(self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// One detail step, and the luminance the next one starts from, in one pass.
/// `kind` 0 is `rv_unsharp_luma_f32`, 1 is `rv_texture_f32`; `y` then becomes
/// what `rv_rgb_luma_f32` gives for the result, which lies in `dst`.
///
/// # Safety
/// `src` and `dst` have `n * 3` f32 and are the same buffer or do not overlap;
/// `y` (written) and `base` have `n`. Nothing else uses `dst` or `y`.
#[no_mangle]
pub unsafe extern "C" fn rv_detail_step_f32(
    src: *const f32,
    dst: *mut f32,
    y: *mut f32,
    base: *const f32,
    n: usize,
    kind: u32,
    amount: f32,
    boost: f32,
    threads: u32,
) -> i32 {
    if rgb_len(n).is_none() || src.is_null() || dst.is_null() || y.is_null() || base.is_null() || kind > 1 {
        return -1;
    }
    let (from, to) = (Shared(src as *mut f32), Shared(dst));
    let base = slice::from_raw_parts(base, n);
    rows(slice::from_raw_parts_mut(y, n), 1, threads, |first, ys| {
        let base = &base[first..first + ys.len()];
        let run = |i: usize, y: &mut f32, f: f32, limit: bool| unsafe {
            let (from, to) = (from.at((first + i) * 3), to.at((first + i) * 3));
            let mut p = [*from, *from.add(1), *from.add(2)];
            for v in &mut p {
                *v = if limit { (v.clamp(0.0, 1.0) * f).clamp(0.0, 1.0) } else { *v * f };
            }
            *to = p[0];
            *to.add(1) = p[1];
            *to.add(2) = p[2];
            let p = p.map(|v| v.clamp(0.0, 1.0));
            *y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        };
        if kind == 0 {
            for (i, (y, &b)) in ys.iter_mut().zip(base).enumerate() {
                let sharp = (*y + (*y - b) * amount).clamp(0.0, 1.0);
                let f = sharp / y.max(1e-4);
                run(i, y, f, true);
            }
        } else {
            for (i, (y, &b)) in ys.iter_mut().zip(base).enumerate() {
                let mut d = (*y / b.max(1e-4) - 1.0).clamp(-0.9, 4.0);
                d /= 1.0 + d.abs() * 5.0;
                d *= *y / (*y + 0.004);
                let f = (1.0 + d * amount * boost).clamp(0.2, 3.0);
                run(i, y, f, false);
            }
        }
    });
    0
}
