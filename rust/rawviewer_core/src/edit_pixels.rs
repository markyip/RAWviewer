//! Optional scene-linear edit kernels. Python owns every allocation. RGB is
//! interleaved, scalar planes are packed unless row strides are supplied.
use super::{dispatch, resolve_threads, valid_rgb_len};
use std::{slice, thread};

type Rgb = [f32; 3];

fn chunks<T: Send>(out: &mut [T], threads: u32, run: impl Fn(usize, &mut [T]) + Sync) {
    let count = resolve_threads(threads, out.len() / 65536);
    if count == 1 {
        run(0, out);
        return;
    }
    let size = out.len().div_ceil(count);
    thread::scope(|scope| {
        for (k, dst) in out.chunks_mut(size).enumerate() {
            let run = &run;
            dispatch(scope, count, move || run(k * size, dst));
        }
    });
}

/// # Safety
/// `planes` points to `bands` valid RGB buffers of n pixels. `sigma` has n
/// elements; `out` is a separate writable RGB buffer of n pixels.
#[no_mangle]
pub unsafe extern "C" fn rv_depth_gather_f32(
    planes: *const *const f32,
    bands: usize,
    sigma: *const f32,
    out: *mut f32,
    n: usize,
    peak: f32,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(n)
        || !(2..=32).contains(&bands)
        || planes.is_null()
        || sigma.is_null()
        || out.is_null()
        || !peak.is_finite()
        || peak <= 0.0
    {
        return -1;
    }
    let mut levels = Vec::with_capacity(bands);
    for &ptr in slice::from_raw_parts(planes, bands) {
        if ptr.is_null() {
            return -1;
        }
        levels.push(slice::from_raw_parts(ptr.cast::<Rgb>(), n));
    }
    let sigma = slice::from_raw_parts(sigma, n);
    let out = slice::from_raw_parts_mut(out.cast::<Rgb>(), n);
    let last = bands - 1;
    chunks(out, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let i = start + j;
            let t = (sigma[i] / peak * last as f32).clamp(0.0, last as f32);
            let lo = t as usize;
            let f = t - lo as f32;
            let a = levels[lo][i];
            let b = levels[(lo + 1).min(last)][i];
            for c in 0..3 {
                px[c] = a[c] * (1.0 - f) + b[c] * f;
            }
        }
    });
    0
}

#[inline]
fn smoothstep(x: f32, low: f32, span: f32) -> f32 {
    let t = ((x - low) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// # Safety
/// Both RGB buffers and all three planes have n pixels. The two output
/// buffers must be disjoint from each other and the inputs.
#[no_mangle]
pub unsafe extern "C" fn rv_regional_gain_f32(
    rgb: *const f32,
    lum: *const f32,
    mask: *const f32,
    out: *mut f32,
    gain: *mut f32,
    n: usize,
    shadows: f32,
    highlights: f32,
    sh_low: f32,
    sh_span: f32,
    hi_low: f32,
    hi_span: f32,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(n)
        || rgb.is_null()
        || lum.is_null()
        || mask.is_null()
        || out.is_null()
        || gain.is_null()
        || sh_span <= 0.0
        || hi_span <= 0.0
    {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb.cast::<Rgb>(), n);
    let lum = slice::from_raw_parts(lum, n);
    let mask = slice::from_raw_parts(mask, n);
    let gain = slice::from_raw_parts_mut(gain, n);
    let out = slice::from_raw_parts_mut(out.cast::<Rgb>(), n);
    let count = resolve_threads(threads, n / 65536);
    let size = n.div_ceil(count);
    thread::scope(|scope| {
        for (k, (dst, gains)) in out.chunks_mut(size).zip(gain.chunks_mut(size)).enumerate() {
            dispatch(scope, count, move || {
                for (j, (px, g)) in dst.iter_mut().zip(gains).enumerate() {
                    let i = k * size + j;
                    let [r, green, b] = rgb[i];
                    let mut stops = 0.0;
                    if shadows != 0.0 {
                        stops = shadows * (1.0 - smoothstep(mask[i], sh_low, sh_span));
                    }
                    if highlights != 0.0 {
                        let driver = lum[i].max(r).max(green).max(b);
                        stops += highlights * smoothstep(driver, hi_low, hi_span);
                    }
                    *g = stops.exp2();
                    *px = [r * *g, green * *g, b * *g];
                }
            });
        }
    });
    0
}

/// # Safety
/// Each read-only input spans h rows with the given stride in floats. `out`
/// is a separate packed h by w RGB allocation. Source images may alias.
#[no_mangle]
pub unsafe extern "C" fn rv_mask_blend_f32(
    base: *const f32,
    adjusted: *const f32,
    alpha: *const f32,
    out: *mut f32,
    h: usize,
    w: usize,
    bs: usize,
    rs: usize,
    ms: usize,
    clip: u32,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(h.saturating_mul(w))
        || base.is_null()
        || adjusted.is_null()
        || alpha.is_null()
        || out.is_null()
        || bs < 3 * w
        || rs < 3 * w
        || ms < w
    {
        return -1;
    }
    let span = |stride: usize, width: usize| (h - 1).saturating_mul(stride).saturating_add(width);
    let max_len = isize::MAX as usize / std::mem::size_of::<f32>();
    if span(bs, 3 * w).max(span(rs, 3 * w)).max(span(ms, w)) > max_len {
        return -1;
    }
    let base = slice::from_raw_parts(base, span(bs, 3 * w));
    let adjusted = slice::from_raw_parts(adjusted, span(rs, 3 * w));
    let alpha = slice::from_raw_parts(alpha, span(ms, w));
    let out = slice::from_raw_parts_mut(out.cast::<Rgb>(), h * w);
    let count = resolve_threads(threads, h * w / 65536);
    let rows = h.div_ceil(count);
    thread::scope(|scope| {
        for (k, band) in out.chunks_mut(rows * w).enumerate() {
            dispatch(scope, count, move || {
                for (j, row) in band.chunks_exact_mut(w).enumerate() {
                    let y = k * rows + j;
                    let a = &base[y * bs..y * bs + 3 * w];
                    let b = &adjusted[y * rs..y * rs + 3 * w];
                    for (x, px) in row.iter_mut().enumerate() {
                        let t = alpha[y * ms + x];
                        let t = if clip != 0 { t.clamp(0.0, 1.0) } else { t };
                        for c in 0..3 {
                            px[c] = a[3 * x + c] * (1.0 - t) + b[3 * x + c] * t;
                        }
                    }
                }
            });
        }
    });
    0
}

/// # Safety
/// `rgb` contains n RGB pixels. The three output planes each hold n floats
/// and must not overlap each other or the source.
#[no_mangle]
pub unsafe extern "C" fn rv_nr_split_f32(
    rgb: *const f32,
    y: *mut f32,
    cb: *mut f32,
    cr: *mut f32,
    n: usize,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(n) || rgb.is_null() || y.is_null() || cb.is_null() || cr.is_null() {
        return -1;
    }
    let rgb = slice::from_raw_parts(rgb.cast::<Rgb>(), n);
    let y = slice::from_raw_parts_mut(y, n);
    let cb = slice::from_raw_parts_mut(cb, n);
    let cr = slice::from_raw_parts_mut(cr, n);
    let count = resolve_threads(threads, n / 65536);
    let size = n.div_ceil(count);
    thread::scope(|scope| {
        for (k, ((ys, us), vs)) in y
            .chunks_mut(size)
            .zip(cb.chunks_mut(size))
            .zip(cr.chunks_mut(size))
            .enumerate()
        {
            let src = &rgb[k * size..k * size + ys.len()];
            dispatch(scope, count, move || {
                for (i, &[r, g, b]) in src.iter().enumerate() {
                    let (r, g, b) = (r.max(0.0), g.max(0.0), b.max(0.0));
                    ys[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    us[i] = (-0.1146 * r - 0.3854 * g + 0.5 * b) + 0.5;
                    vs[i] = (0.5 * r - 0.4542 * g - 0.0458 * b) + 0.5;
                }
            });
        }
    });
    0
}

/// # Safety
/// All non-null planes have n floats. For luma-only filtering pass null for
/// all three coarse/edge inputs. `out` is a separate writable RGB buffer.
#[no_mangle]
pub unsafe extern "C" fn rv_nr_merge_f32(
    y: *const f32,
    cb: *const f32,
    cr: *const f32,
    coarse_cb: *const f32,
    coarse_cr: *const f32,
    edge: *const f32,
    out: *mut f32,
    n: usize,
    strength: f32,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(n)
        || y.is_null()
        || cb.is_null()
        || cr.is_null()
        || out.is_null()
        || coarse_cb.is_null() != edge.is_null()
        || coarse_cr.is_null() != edge.is_null()
    {
        return -1;
    }
    let y = slice::from_raw_parts(y, n);
    let cb = slice::from_raw_parts(cb, n);
    let cr = slice::from_raw_parts(cr, n);
    let coarse = if edge.is_null() {
        None
    } else {
        Some((
            slice::from_raw_parts(coarse_cb, n),
            slice::from_raw_parts(coarse_cr, n),
            slice::from_raw_parts(edge, n),
        ))
    };
    let out = slice::from_raw_parts_mut(out.cast::<Rgb>(), n);
    chunks(out, threads, |start, dst| {
        for (j, px) in dst.iter_mut().enumerate() {
            let i = start + j;
            let l = y[i];
            let (mut u, mut v) = (cb[i], cr[i]);
            if let Some((cu, cv, edges)) = coarse {
                let shadow = 0.12 / (0.12 + l);
                let mix =
                    (0.16 + strength * 0.32 + shadow * (0.20 + strength * 0.28)).clamp(0.0, 0.85);
                let t = mix * (1.0 - edges[i]);
                u = u * (1.0 - t) + cu[i] * t;
                v = v * (1.0 - t) + cv[i] * t;
            }
            u -= 0.5;
            v -= 0.5;
            *px = [
                (l + 1.5748 * v).max(0.0),
                (l - 0.1873 * u - 0.4681 * v).max(0.0),
                (l + 1.8556 * u).max(0.0),
            ];
        }
    });
    0
}

/// # Safety
/// `src` and `out` are disjoint packed RGB buffers of n pixels. Returns
/// headroom in whole stops, or a negative status on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn rv_linear_dng_u16(
    src: *const f32,
    out: *mut u16,
    n: usize,
    max_stops: u32,
    threads: u32,
) -> i32 {
    if !valid_rgb_len(n) || src.is_null() || out.is_null() || max_stops > 16 {
        return -1;
    }
    let src = slice::from_raw_parts(src, 3 * n);
    let out = slice::from_raw_parts_mut(out, 3 * n);
    // Positive finite IEEE floats sort by their unsigned bits. Integer max
    // vectorizes without fast-math and ignores negatives, infinities and NaNs.
    let peak = src
        .iter()
        .map(|x| x.to_bits())
        .filter(|&x| x < f32::INFINITY.to_bits())
        .max()
        .unwrap_or(0);
    let mut stops = 0;
    while stops < max_stops && f32::from_bits(peak) > (1u32 << stops) as f32 {
        stops += 1;
    }
    let scale = 65535.0 / (1u32 << stops) as f32;
    chunks(out, threads, |start, dst| {
        for (i, v) in dst.iter_mut().enumerate() {
            let x = src[start + i];
            *v = if x.is_finite() {
                (x * scale + 0.5) as u16
            } else {
                0
            };
        }
    });
    stops as i32
}
