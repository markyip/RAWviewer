//! Mask, gradient, tone-region and small UI kernels (third Rust migration).
//!
//! Each kernel mirrors one NumPy expression in `src/` operation for
//! operation, in f32, with no fused multiply-add, so results match the
//! NumPy fallback bit for bit (the brush's cosine is the one exception: libm
//! and NumPy's SIMD `cos` may differ in the last place). Python owns every
//! allocation; buffers are packed C order. Every entry returns 0 on success
//! and -1 on a rejected argument, and Python then falls back to NumPy.
use super::{dispatch, resolve_threads};
use std::{slice, thread};

/// Split `out` (rows of `w` elements) into row chunks across threads.
pub(super) fn rows<T: Send>(out: &mut [T], w: usize, threads: u32, run: impl Fn(usize, &mut [T]) + Sync) {
    let h = if w == 0 { 0 } else { out.len() / w };
    // Under ~64k elements a thread costs more than it saves.
    let count = resolve_threads(threads, (out.len() / 65536).max(1)).min(h.max(1));
    if count <= 1 {
        run(0, out);
        return;
    }
    let rows_per = h.div_ceil(count);
    thread::scope(|scope| {
        for (k, dst) in out.chunks_mut(rows_per * w).enumerate() {
            let run = &run;
            dispatch(scope, count, move || run(k * rows_per, dst));
        }
    });
}

/// Flat split for per-element kernels: `run(first_index, chunk)`.
fn flat<T: Send>(out: &mut [T], threads: u32, run: impl Fn(usize, &mut [T]) + Sync) {
    rows(out, 1, threads, run)
}

/// `h * w` only when the product fits in a slice length Python could allocate.
pub(super) fn plane_len(h: usize, w: usize) -> Option<usize> {
    let n = h.checked_mul(w)?;
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<f32>() {
        None
    } else {
        Some(n)
    }
}

#[inline]
pub(super) fn clip01(x: f32) -> f32 {
    // np.clip == minimum(maximum(x, lo), hi); NaN propagates the same way.
    if x.is_nan() {
        return x;
    }
    x.max(0.0).min(1.0)
}

#[inline]
fn smooth(t: f32) -> f32 {
    // 1 - smoothstep, written as NumPy evaluates `1.0 - (t*t*(3.0-2.0*t))`.
    let tt = t * t;
    1.0 - tt * (3.0 - 2.0 * t)
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    // raw_tone_curve._smooth_weight: t = clip(t); t*t*(3-2t)
    let t = clip01(t);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Gradients (raw_range_masks.linear_gradient_alpha / radial_gradient_alpha)
// ---------------------------------------------------------------------------

/// # Safety
/// `out` has `h * w` writable f32.
#[no_mangle]
pub unsafe extern "C" fn rv_linear_gradient_f32(
    out: *mut f32,
    h: usize,
    w: usize,
    px0: f32,
    py0: f32,
    dx: f32,
    dy: f32,
    len_sq: f32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    if out.is_null() || !(len_sq > 0.0) {
        return -1;
    }
    let out = slice::from_raw_parts_mut(out, n);
    rows(out, w, threads, |row0, dst| {
        for (r, line) in dst.chunks_mut(w).enumerate() {
            let ys = (row0 + r) as f32 - py0;
            let yterm = ys * dy;
            for (x, px) in line.iter_mut().enumerate() {
                let xs = x as f32 - px0;
                let t = clip01((xs * dx + yterm) / len_sq);
                *px = smooth(t);
            }
        }
    });
    0
}

/// # Safety
/// `out` has `h * w` writable f32.
#[no_mangle]
pub unsafe extern "C" fn rv_radial_gradient_f32(
    out: *mut f32,
    h: usize,
    w: usize,
    pcx: f32,
    pcy: f32,
    arx: f32,
    ary: f32,
    ca: f32,
    sa: f32,
    rotate: i32,
    inner: f32,
    feather: f32,
    invert: i32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    if out.is_null() || !(arx > 0.0) || !(ary > 0.0) || !(feather > 0.0) {
        return -1;
    }
    let out = slice::from_raw_parts_mut(out, n);
    rows(out, w, threads, |row0, dst| {
        for (r, line) in dst.chunks_mut(w).enumerate() {
            let ys = (row0 + r) as f32 - pcy;
            for (x, px) in line.iter_mut().enumerate() {
                let xs = x as f32 - pcx;
                let (rx, ry) = if rotate != 0 {
                    (xs * ca + ys * sa, (-xs) * sa + ys * ca)
                } else {
                    (xs, ys)
                };
                let u = rx / arx;
                let v = ry / ary;
                let dist = (u * u + v * v).sqrt();
                let t = clip01((dist - inner) / feather);
                let a = smooth(t);
                *px = if invert != 0 { 1.0 - a } else { a };
            }
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Range masks (raw_range_masks.luminance_range_alpha / color_range_alpha)
// ---------------------------------------------------------------------------

/// `mode` 0 = luminance band (`s0` = centre), 1 = RGB distance to (s0,s1,s2).
/// `is_u8` != 0 reads `src` as interleaved u8 scaled by 1/255, else f32.
///
/// # Safety
/// `src` has `n * 3` elements of the given type; `out` has `n` f32.
#[no_mangle]
pub unsafe extern "C" fn rv_range_band_f32(
    src: *const u8,
    is_u8: i32,
    out: *mut f32,
    n: usize,
    mode: i32,
    s0: f32,
    s1: f32,
    s2: f32,
    half: f32,
    soft: f32,
    threads: u32,
) -> i32 {
    if src.is_null() || out.is_null() || n == 0 || !(soft > 0.0) || !(0..=1).contains(&mode) {
        return -1;
    }
    let out = slice::from_raw_parts_mut(out, n);
    let inv255 = (1.0f64 / 255.0f64) as f32;
    let u8s = if is_u8 != 0 { Some(slice::from_raw_parts(src, n * 3)) } else { None };
    let f32s = if is_u8 == 0 { Some(slice::from_raw_parts(src.cast::<f32>(), n * 3)) } else { None };
    flat(out, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let i = (start + j) * 3;
            let (r, g, b) = match (u8s, f32s) {
                (Some(a), _) => (a[i] as f32 * inv255, a[i + 1] as f32 * inv255, a[i + 2] as f32 * inv255),
                (_, Some(a)) => (a[i], a[i + 1], a[i + 2]),
                _ => unreachable!(),
            };
            let dist = if mode == 0 {
                let y = 0.2126f32 * r + 0.7152f32 * g + 0.0722f32 * b;
                (y - s0).abs()
            } else {
                let d0 = r - s0;
                let d1 = g - s1;
                let d2 = b - s2;
                (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
            };
            *px = clip01(1.0 - (dist - half) / soft);
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Parametric tone regions (raw_tone_curve.apply_parametric_tone_curve)
// ---------------------------------------------------------------------------

/// `amts` = [shadows, darks, lights, highlights] as f32(val / 100);
/// `active` bit k set when region k is applied (|val| >= 1e-4).
///
/// # Safety
/// `y` and `out` have `n` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_parametric_tone_f32(
    y: *const f32,
    out: *mut f32,
    n: usize,
    amts: *const f32,
    active: u32,
    threads: u32,
) -> i32 {
    if y.is_null() || out.is_null() || amts.is_null() || n == 0 {
        return -1;
    }
    let (ya, oa) = (y as usize, out as usize);
    if ya < oa + n * 4 && oa < ya + n * 4 {
        return -1;
    }
    let amt = *(amts as *const [f32; 4]);
    let src = slice::from_raw_parts(y, n);
    let dst_all = slice::from_raw_parts_mut(out, n);
    // Region edges 0.25 / 0.50 / 0.75, every span 0.25 (exact in f32).
    flat(dst_all, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let v = src[start + j];
            let weights = [
                smoothstep(clip01((0.25 - v) / 0.25)),
                smoothstep(clip01((v - 0.25) / 0.25)) * smoothstep(clip01((0.5 - v) / 0.25)),
                smoothstep(clip01((v - 0.5) / 0.25)) * smoothstep(clip01((0.75 - v) / 0.25)),
                smoothstep(clip01((v - 0.75) / 0.25)),
            ];
            let mut o = v;
            for k in 0..4 {
                if active & (1 << k) == 0 {
                    continue;
                }
                let wa = weights[k] * amt[k];
                o = if amt[k] > 0.0 {
                    o + wa * (1.0 - o) * 0.15
                } else {
                    o + wa * o * 0.15
                };
            }
            *px = clip01(o);
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Smart Refine cue bands (raw_smart_object.compose_smart_object_alpha)
// ---------------------------------------------------------------------------

/// `m *= clip(1 - max(dist - core, 0) / ramp, 0, 1)` where dist is:
/// mode 0: |x - s0| (x = `src`, n f32, depth);
/// mode 1: sqrt(0.30*dl*dl + da*da + db*db) (src = Lab, n*3 f32);
/// mode 2: |luma601(rgb) - s0| (src = RGB, n*3 f32).
///
/// # Safety
/// `m` has `n` f32 and is disjoint from `src`.
#[no_mangle]
pub unsafe extern "C" fn rv_soft_band_mul_f32(
    m: *mut f32,
    src: *const f32,
    n: usize,
    mode: i32,
    s0: f32,
    s1: f32,
    s2: f32,
    core: f32,
    ramp: f32,
    threads: u32,
) -> i32 {
    if m.is_null() || src.is_null() || n == 0 || !(ramp > 0.0) || !(0..=2).contains(&mode) {
        return -1;
    }
    let ch = if mode == 0 { 1 } else { 3 };
    let s = slice::from_raw_parts(src, n * ch);
    let m = slice::from_raw_parts_mut(m, n);
    flat(m, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let i = start + j;
            let dist = match mode {
                0 => (s[i] - s0).abs(),
                1 => {
                    let dl = s[i * 3] - s0;
                    let da = s[i * 3 + 1] - s1;
                    let db = s[i * 3 + 2] - s2;
                    (0.30f32 * dl * dl + da * da + db * db).sqrt()
                }
                _ => {
                    let l = 0.299f32 * s[i * 3] + 0.587f32 * s[i * 3 + 1] + 0.114f32 * s[i * 3 + 2];
                    (l - s0).abs()
                }
            };
            let wgt = clip01(1.0 - (dist - core).max(0.0) / ramp);
            *px *= wgt;
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Edge Snap guided filter arithmetic (raw_ai_masks.edge_snap_alpha)
// OpenCV keeps the box filters; these fuse the element-wise work between.
// ---------------------------------------------------------------------------

/// guide = luma601(rgb); ip = guide*p; ii = guide*guide; pp = p*p.
///
/// # Safety
/// `rgb` has n*3 f32, `p` n f32; the four outputs have n f32 each.
#[no_mangle]
pub unsafe extern "C" fn rv_guided_prep_f32(
    rgb: *const f32,
    p: *const f32,
    n: usize,
    guide: *mut f32,
    ip: *mut f32,
    ii: *mut f32,
    pp: *mut f32,
    threads: u32,
) -> i32 {
    if [rgb, p].iter().any(|x| x.is_null()) || [guide, ip, ii, pp].iter().any(|x| x.is_null()) || n == 0 {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb, n * 3);
    let p = slice::from_raw_parts(p, n);
    let guide = slice::from_raw_parts_mut(guide, n);
    let (ip, ii, pp) = (
        slice::from_raw_parts_mut(ip, n),
        slice::from_raw_parts_mut(ii, n),
        slice::from_raw_parts_mut(pp, n),
    );
    // First pass writes the guide; the products are cheap enough to do inline.
    let ip_p = ip.as_mut_ptr() as usize;
    let ii_p = ii.as_mut_ptr() as usize;
    let pp_p = pp.as_mut_ptr() as usize;
    flat(guide, threads, |start, dst| {
        let ipo = (ip_p as *mut f32).add(start);
        let iio = (ii_p as *mut f32).add(start);
        let ppo = (pp_p as *mut f32).add(start);
        for (j, g) in dst.iter_mut().enumerate() {
            let i = start + j;
            let v = 0.299f32 * rgb[i * 3] + 0.587f32 * rgb[i * 3 + 1] + 0.114f32 * rgb[i * 3 + 2];
            *g = v;
            let pv = p[i];
            *ipo.add(j) = v * pv;
            *iio.add(j) = v * v;
            *ppo.add(j) = pv * pv;
        }
    });
    0
}

/// From the five box means: a, b and the R^2 blend weight.
///
/// # Safety
/// Five inputs and three outputs of n f32 each, outputs disjoint.
#[no_mangle]
pub unsafe extern "C" fn rv_guided_coef_f32(
    mean_i: *const f32,
    mean_p: *const f32,
    mean_ip: *const f32,
    mean_ii: *const f32,
    mean_pp: *const f32,
    n: usize,
    eps: f32,
    a_out: *mut f32,
    b_out: *mut f32,
    blend_out: *mut f32,
    threads: u32,
) -> i32 {
    if [mean_i, mean_p, mean_ip, mean_ii, mean_pp].iter().any(|x| x.is_null())
        || [a_out, b_out, blend_out].iter().any(|x| x.is_null())
        || n == 0
    {
        return -1;
    }
    let (mi, mp, mip, mii, mpp) = (
        slice::from_raw_parts(mean_i, n),
        slice::from_raw_parts(mean_p, n),
        slice::from_raw_parts(mean_ip, n),
        slice::from_raw_parts(mean_ii, n),
        slice::from_raw_parts(mean_pp, n),
    );
    let a = slice::from_raw_parts_mut(a_out, n);
    let b_p = b_out as usize;
    let bl_p = blend_out as usize;
    flat(a, threads, |start, dst| {
        let bo = (b_p as *mut f32).add(start);
        let blo = (bl_p as *mut f32).add(start);
        for (j, av) in dst.iter_mut().enumerate() {
            let i = start + j;
            let cov = mip[i] - mi[i] * mp[i];
            let var_i = (mii[i] - mi[i] * mi[i]).max(0.0);
            let var_p = (mpp[i] - mp[i] * mp[i]).max(0.0);
            let a = cov / (var_i + eps);
            *av = a;
            *bo.add(j) = mp[i] - a * mi[i];
            let r2 = clip01((a * a * var_i) / (var_p + 1e-5f32));
            *blo.add(j) = clip01(r2 * 1.5);
        }
    });
    0
}

/// q = blend * clip(mean_a*guide + mean_b, 0, 1) + (1 - blend) * p.
///
/// # Safety
/// Five inputs and the output of n f32 each.
#[no_mangle]
pub unsafe extern "C" fn rv_guided_final_f32(
    mean_a: *const f32,
    mean_b: *const f32,
    guide: *const f32,
    blend: *const f32,
    p: *const f32,
    n: usize,
    out: *mut f32,
    threads: u32,
) -> i32 {
    if [mean_a, mean_b, guide, blend, p].iter().any(|x| x.is_null()) || out.is_null() || n == 0 {
        return -1;
    }
    let (ma, mb, g, bl, p) = (
        slice::from_raw_parts(mean_a, n),
        slice::from_raw_parts(mean_b, n),
        slice::from_raw_parts(guide, n),
        slice::from_raw_parts(blend, n),
        slice::from_raw_parts(p, n),
    );
    let out = slice::from_raw_parts_mut(out, n);
    flat(out, threads, |start, dst| {
        for (j, q) in dst.iter_mut().enumerate() {
            let i = start + j;
            let q_raw = clip01(ma[i] * g[i] + mb[i]);
            *q = bl[i] * q_raw + (1.0 - bl[i]) * p[i];
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Brush falloff (raw_dodge_burn.circular_brush_falloff)
// ---------------------------------------------------------------------------

/// Soft circular stamp over rows y0.., cols x0.. (`hh` x `ww`).
/// `hard` != 0: 1 where dist <= r. Else Hann over (dist - inner) / denom.
///
/// # Safety
/// `out` has `hh * ww` f32.
#[no_mangle]
pub unsafe extern "C" fn rv_brush_falloff_f32(
    out: *mut f32,
    y0: i64,
    x0: i64,
    hh: usize,
    ww: usize,
    cx: f32,
    cy: f32,
    r: f32,
    inner: f32,
    denom: f32,
    hard: i32,
) -> i32 {
    let Some(n) = plane_len(hh, ww) else {
        return -1;
    };
    if out.is_null() || !(denom > 0.0) {
        return -1;
    }
    let out = slice::from_raw_parts_mut(out, n);
    let pi = std::f32::consts::PI;
    for (row, line) in out.chunks_mut(ww).enumerate() {
        let dy = (y0 + row as i64) as f32 - cy;
        let dy2 = dy * dy;
        for (col, px) in line.iter_mut().enumerate() {
            let dx = (x0 + col as i64) as f32 - cx;
            let dist = (dx * dx + dy2).sqrt();
            *px = if hard != 0 {
                if dist <= r { 1.0 } else { 0.0 }
            } else if dist > r {
                0.0
            } else {
                let t = clip01((dist - inner) / denom);
                0.5 * (1.0 + (pi * t).cos())
            };
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Histogram (image_histogram._histograms_from_rgb)
// ---------------------------------------------------------------------------

/// R, G, B and Rec.709 luma counts (luma = trunc(f64 weighted sum), 0..255).
///
/// # Safety
/// `rgb` has n*3 u8; `hist` has 4*256 u64 (R, G, B, L).
#[no_mangle]
pub unsafe extern "C" fn rv_rgb_histogram_u8(rgb: *const u8, n: usize, hist: *mut u64) -> i32 {
    if rgb.is_null() || hist.is_null() {
        return -1;
    }
    let px = slice::from_raw_parts(rgb, n * 3);
    let h = slice::from_raw_parts_mut(hist, 1024);
    h.fill(0);
    for c in px.chunks_exact(3) {
        let (r, g, b) = (c[0], c[1], c[2]);
        h[r as usize] += 1;
        h[256 + g as usize] += 1;
        h[512 + b as usize] += 1;
        let l = 0.2126f64 * r as f64 + 0.7152f64 * g as f64 + 0.0722f64 * b as f64;
        let li = (l as i32).clamp(0, 255);
        h[768 + li as usize] += 1;
    }
    0
}

// ---------------------------------------------------------------------------
// Focus heat map (focus_heatmap.py)
// ---------------------------------------------------------------------------

/// gray = 0.299*R + 0.587*G + 0.114*B from interleaved u8 (f32 maths).
///
/// # Safety
/// `rgb` has n*`stride` u8 (stride 3 or 4, RGB first); `out` has n f32.
#[no_mangle]
pub unsafe extern "C" fn rv_gray601_u8(rgb: *const u8, stride: usize, n: usize, out: *mut f32, threads: u32) -> i32 {
    if rgb.is_null() || out.is_null() || n == 0 || !(3..=4).contains(&stride) {
        return -1;
    }
    let src = slice::from_raw_parts(rgb, n * stride);
    let out = slice::from_raw_parts_mut(out, n);
    flat(out, threads, |start, dst| {
        for (j, g) in dst.iter_mut().enumerate() {
            let i = (start + j) * stride;
            *g = 0.299f32 * src[i] as f32 + 0.587f32 * src[i + 1] as f32 + 0.114f32 * src[i + 2] as f32;
        }
    });
    0
}

#[inline]
fn reflect(i: isize, n: isize) -> usize {
    // numpy.pad(mode="reflect"): -1 -> 1, n -> n-2 (edge not repeated).
    let mut i = i;
    if n == 1 {
        return 0;
    }
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * (n - 1) - i;
        } else {
            return i as usize;
        }
    }
}

/// Same-size correlation with reflect padding (focus_heatmap._conv2d_reflect_same).
/// Zero taps are skipped. Kernel is kh x kw, row-major, odd sizes.
///
/// # Safety
/// `img` and `out` have h*w f32 (disjoint); `k` has kh*kw f32.
#[no_mangle]
pub unsafe extern "C" fn rv_conv2d_reflect_f32(
    img: *const f32,
    h: usize,
    w: usize,
    k: *const f32,
    kh: usize,
    kw: usize,
    out: *mut f32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    let Some(kn) = kh.checked_mul(kw) else {
        return -1;
    };
    if img.is_null() || k.is_null() || out.is_null() || kn == 0 || kh % 2 == 0 || kw % 2 == 0 || kh > 15 || kw > 15 {
        return -1;
    }
    let src = slice::from_raw_parts(img, n);
    let ker = slice::from_raw_parts(k, kn);
    let taps: Vec<(isize, isize, f32)> = (0..kh)
        .flat_map(|ky| (0..kw).map(move |kx| (ky, kx)))
        .filter_map(|(ky, kx)| {
            let v = ker[ky * kw + kx];
            (v != 0.0).then(|| (ky as isize - (kh / 2) as isize, kx as isize - (kw / 2) as isize, v))
        })
        .collect();
    let out = slice::from_raw_parts_mut(out, n);
    let (hi, wi) = (h as isize, w as isize);
    rows(out, w, threads, |row0, dst| {
        for (r, line) in dst.chunks_mut(w).enumerate() {
            let y = (row0 + r) as isize;
            for (x, px) in line.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for &(dy, dx, v) in &taps {
                    let yy = reflect(y + dy, hi);
                    let xx = reflect(x as isize + dx, wi);
                    acc += src[yy * w + xx] * v;
                }
                *px = acc;
            }
        }
    });
    0
}

/// Jet overlay (focus_heatmap._jet_rgba_from_heat) from heat in any range.
///
/// # Safety
/// `heat` has n f32, `lut` 768*3 f32, `out` n*4 u8.
#[no_mangle]
pub unsafe extern "C" fn rv_jet_rgba_f32(
    heat: *const f32,
    n: usize,
    lut: *const f32,
    alpha_max: f32,
    out: *mut u8,
    threads: u32,
) -> i32 {
    if heat.is_null() || lut.is_null() || out.is_null() || n == 0 {
        return -1;
    }
    let heat = slice::from_raw_parts(heat, n);
    let lut = slice::from_raw_parts(lut, 768 * 3);
    let out = slice::from_raw_parts_mut(out.cast::<[u8; 4]>(), n);
    flat(out, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let hv = heat[start + j];
            // t = clip(heat, 0, 1).astype(float64)
            let t32 = clip01(hv);
            let t = t32 as f64;
            let idx = (t * 767.0).max(0.0).min(767.0);
            let i0 = idx.floor() as usize;
            let i1 = (i0 + 1).min(767);
            let wgt = (idx - i0 as f64) as f32;
            for c in 0..3 {
                let v0 = lut[i0 * 3 + c];
                let v1 = lut[i1 * 3 + c];
                let v = clip01(v0 * (1.0 - wgt) + v1 * wgt);
                px[c] = (v * 255.0 + 0.5) as u8;
            }
            let gamma = t32.powf(0.92f32);
            px[3] = (gamma * alpha_max * 255.0f32) as u8;
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Vectorscope (image_histogram.vectorscope_density)
// ---------------------------------------------------------------------------

/// BT.709 Cb/Cr bin counts. `k` = [kr, kg, kb, cb_div, cr_div, span, two_span]
/// as the float32 values NumPy uses. Output: bins*bins f32, row 0 = +Cr.
///
/// # Safety
/// `src` has n*3 u8 (`is_u8` != 0) or f32; `k` 7 f32; `out` bins*bins f32.
#[no_mangle]
pub unsafe extern "C" fn rv_vectorscope_f32(
    src: *const u8,
    is_u8: i32,
    n: usize,
    k: *const f32,
    bins: u32,
    out: *mut f32,
) -> i32 {
    if src.is_null() || k.is_null() || out.is_null() || bins == 0 || bins > 4096 {
        return -1;
    }
    let k = *(k as *const [f32; 7]);
    let [kr, kg, kb, cb_div, cr_div, span, two_span] = k;
    let nb = bins as usize;
    let fb = bins as f32;
    let inv255 = (1.0f64 / 255.0f64) as f32;
    let mut counts = vec![0u64; nb * nb];
    let bin = |v: f32| -> usize { ((v as i32).max(0) as usize).min(nb - 1) };
    let mut add = |r: f32, g: f32, b: f32| {
        let y = kr * r + kg * g + kb * b;
        let cb = (b - y) / cb_div;
        let cr = (r - y) / cr_div;
        let ix = bin((cb + span) / two_span * fb);
        let iy = bin((span - cr) / two_span * fb);
        counts[iy * nb + ix] += 1;
    };
    if is_u8 != 0 {
        for c in slice::from_raw_parts(src, n * 3).chunks_exact(3) {
            add(c[0] as f32 * inv255, c[1] as f32 * inv255, c[2] as f32 * inv255);
        }
    } else {
        for c in slice::from_raw_parts(src.cast::<f32>(), n * 3).chunks_exact(3) {
            add(c[0], c[1], c[2]);
        }
    }
    let out = slice::from_raw_parts_mut(out, nb * nb);
    for (o, c) in out.iter_mut().zip(counts) {
        *o = c as f32;
    }
    0
}

// ---------------------------------------------------------------------------
// Weighted luminance (raw_pv2012._luminance)
// ---------------------------------------------------------------------------

/// out = w0*R + w1*G + w2*B, evaluated left to right in f32.
///
/// # Safety
/// `rgb` has n*3 f32, `out` n f32.
#[no_mangle]
pub unsafe extern "C" fn rv_luma3_f32(
    rgb: *const f32,
    n: usize,
    w0: f32,
    w1: f32,
    w2: f32,
    out: *mut f32,
    threads: u32,
) -> i32 {
    if rgb.is_null() || out.is_null() || n == 0 {
        return -1;
    }
    let src = slice::from_raw_parts(rgb, n * 3);
    let out = slice::from_raw_parts_mut(out, n);
    flat(out, threads, |start, dst| {
        let px = &src[start * 3..(start + dst.len()) * 3];
        for (o, c) in dst.iter_mut().zip(px.chunks_exact(3)) {
            *o = w0 * c[0] + w1 * c[1] + w2 * c[2];
        }
    });
    0
}

// ---------------------------------------------------------------------------
// np.clip for float32 (threaded; NumPy's NaN and -0.0 behaviour)
// ---------------------------------------------------------------------------

/// dst = clip(src, lo, hi). `flags` bit 0: lower bound used, bit 1: upper.
/// NaN stays NaN. Signed zeros follow NumPy, which takes two routes: with
/// both bounds its clip loop keeps a value equal to a bound as it is (-0.0
/// stays -0.0 against 0.0); with one bound it calls maximum / minimum, which
/// order -0.0 below +0.0.
///
/// # Safety
/// `src` and `dst` have n f32 and do not overlap (no in-place call).
#[no_mangle]
pub unsafe extern "C" fn rv_clip_f32(
    src: *const f32,
    dst: *mut f32,
    n: usize,
    lo: f32,
    hi: f32,
    flags: u32,
    threads: u32,
) -> i32 {
    if src.is_null() || dst.is_null() || n == 0 || flags & 3 == 0 {
        return -1;
    }
    let (sa, da) = (src as usize, dst as usize);
    if sa < da + n * 4 && da < sa + n * 4 {
        return -1;
    }
    let mode = flags & 3;
    let src = slice::from_raw_parts(src, n);
    let out = slice::from_raw_parts_mut(dst, n);
    let zeros = |x: f32, b: f32| x == 0.0 && b == 0.0;
    flat(out, threads, |start, d| {
        let len = d.len();
        let s = &src[start..start + len];
        match mode {
            1 => {
                for (o, &x) in d.iter_mut().zip(s) {
                    let take = x < lo || (zeros(x, lo) && x.is_sign_negative());
                    *o = if take { lo } else { x };
                }
            }
            2 => {
                for (o, &x) in d.iter_mut().zip(s) {
                    let take = x > hi || (zeros(x, hi) && x.is_sign_positive());
                    *o = if take { hi } else { x };
                }
            }
            _ => {
                for (o, &x) in d.iter_mut().zip(s) {
                    *o = if x < lo { lo } else if x > hi { hi } else { x };
                }
            }
        }
    });
    0
}

// ---------------------------------------------------------------------------
// Clipping counts (exposure_clipping.clipping_counts)
// ---------------------------------------------------------------------------

/// counts[0] = pixels with any channel >= hi; counts[1] = all channels <= lo.
///
/// # Safety
/// `rgb` has n*3 u8; `counts` has 2 u64.
#[no_mangle]
pub unsafe extern "C" fn rv_clip_counts_u8(rgb: *const u8, n: usize, hi: u8, lo: u8, counts: *mut u64) -> i32 {
    if rgb.is_null() || counts.is_null() {
        return -1;
    }
    let (mut h, mut s) = (0u64, 0u64);
    for c in slice::from_raw_parts(rgb, n * 3).chunks_exact(3) {
        h += (c[0] >= hi || c[1] >= hi || c[2] >= hi) as u64;
        s += (c[0] <= lo && c[1] <= lo && c[2] <= lo) as u64;
    }
    *counts = h;
    *counts.add(1) = s;
    0
}
