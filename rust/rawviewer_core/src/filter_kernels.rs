//! Edge-preserving blur and edge strength (sixth Rust migration).
//!
//! Same contract as `mask_kernels`: packed C-order f32 buffers owned by
//! Python, 0 on success, -1 on a rejected argument. Sums are kept in f64, as
//! OpenCV's box filter does, so results agree with it to float rounding.
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, resolve_threads, scope};
use std::slice;

/// OpenCV's BORDER_REFLECT_101: `gfedcb|abcdefgh|gfedcba`, for any distance.
fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let m = i.rem_euclid(period);
    m.min(period - m) as usize
}

/// Sums over the last 2r+1 rows of one plane, per column.
struct Columns {
    /// `w` sums with `r` mirrored ones on each side.
    sums: Vec<f64>,
    w: usize,
    r: usize,
}

impl Columns {
    fn new(w: usize, r: usize) -> Self {
        Self { sums: vec![0.0; w + 2 * r], w, r }
    }

    fn inner(&mut self) -> &mut [f64] {
        &mut self.sums[self.r..self.r + self.w]
    }

    fn mirror_ends(&mut self) {
        let (w, r) = (self.w, self.r);
        for k in 1..=r {
            self.sums[r - k] = self.sums[r + mirror(-(k as isize), w)];
            self.sums[r + w - 1 + k] = self.sums[r + mirror((w - 1 + k) as isize, w)];
        }
    }
}

/// Mean of the (2r+1)² window around each pixel of the row, for two planes.
fn means(p: &mut Columns, q: &mut Columns, p_out: &mut [f32], q_out: &mut [f32]) {
    p.mirror_ends();
    q.mirror_ends();
    let (w, r) = (p.w, p.r);
    let size = (2 * r + 1) as f64;
    let scale = 1.0 / (size * size);
    let mut ps: f64 = p.sums[..2 * r + 1].iter().sum();
    let mut qs: f64 = q.sums[..2 * r + 1].iter().sum();
    p_out[0] = (ps * scale) as f32;
    q_out[0] = (qs * scale) as f32;
    let (p_in, p_gone) = (&p.sums[2 * r + 1..], &p.sums[..w - 1]);
    let (q_in, q_gone) = (&q.sums[2 * r + 1..], &q.sums[..w - 1]);
    let ends = p_in.iter().zip(p_gone).zip(q_in.iter().zip(q_gone));
    for (((pi, pg), (qi, qg)), (po, qo)) in ends.zip(p_out[1..].iter_mut().zip(&mut q_out[1..])) {
        ps += pi - pg;
        qs += qi - qg;
        *po = (ps * scale) as f32;
        *qo = (qs * scale) as f32;
    }
}

/// Guided filter of `src` by itself, for the output rows starting at `first`.
fn guided_rows(src: &[f32], h: usize, w: usize, r: usize, eps: f32, first: usize, out: &mut [f32]) {
    let size = 2 * r + 1;
    let row = |i: isize| {
        let at = mirror(i, h) * w;
        &src[at..at + w]
    };
    let (mut sum, mut sum_sq) = (Columns::new(w, r), Columns::new(w, r)); // of g and g*g
    let (mut sum_a, mut sum_b) = (Columns::new(w, r), Columns::new(w, r));
    // The last 2r+1 rows of a and b, to take them out of the sums again.
    let (mut kept_a, mut kept_b) = (vec![0.0f32; w * size], vec![0.0f32; w * size]);
    let (mut mean, mut square) = (vec![0.0f32; w], vec![0.0f32; w]);

    let top = first as isize - 2 * r as isize;
    for i in 0..2 * r as isize {
        for ((s, q), &g) in sum.inner().iter_mut().zip(sum_sq.inner()).zip(row(top + i)) {
            *s += g as f64;
            *q += (g * g) as f64;
        }
    }
    let count = out.len() / w;
    for k in 0..count + 2 * r {
        // a and b for row first - r + k.
        let below = top + (2 * r + k) as isize;
        let sums = sum.inner().iter_mut().zip(sum_sq.inner());
        if k == 0 {
            for ((s, q), &g) in sums.zip(row(below)) {
                *s += g as f64;
                *q += (g * g) as f64;
            }
        } else {
            for ((s, q), (&g, &o)) in sums.zip(row(below).iter().zip(row(below - size as isize))) {
                *s += g as f64 - o as f64;
                *q += (g * g) as f64 - (o * o) as f64;
            }
        }
        means(&mut sum, &mut sum_sq, &mut mean, &mut square);
        let at = (k % size) * w;
        let (slot_a, slot_b) = (&mut kept_a[at..at + w], &mut kept_b[at..at + w]);
        let sums = sum_a.inner().iter_mut().zip(sum_b.inner());
        let slots = slot_a.iter_mut().zip(slot_b);
        for (((sa, sb), (ka, kb)), (&m, &q)) in sums.zip(slots).zip(mean.iter().zip(&square)) {
            let var = q - m * m;
            let a = var / (var + eps);
            let b = m - a * m;
            *sa += a as f64 - *ka as f64;
            *sb += b as f64 - *kb as f64;
            *ka = a;
            *kb = b;
        }
        if k >= 2 * r {
            let y = k - 2 * r;
            means(&mut sum_a, &mut sum_b, &mut mean, &mut square);
            let guide = row((first + y) as isize);
            let dst = &mut out[y * w..(y + 1) * w];
            for ((d, &g), (&a, &b)) in dst.iter_mut().zip(guide).zip(mean.iter().zip(&square)) {
                *d = a * g + b;
            }
        }
    }
}

/// `raw_chroma_denoise.apply_guided_filter(src, src, r, eps)`.
///
/// # Safety
/// `src` and `out` have `h * w` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_guided_self_f32(
    src: *const f32,
    h: usize,
    w: usize,
    r: usize,
    eps: f32,
    out: *mut f32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    if src.is_null() || out.is_null() || r == 0 || r > 4096 {
        return -1;
    }
    let src = slice::from_raw_parts(src, n);
    let out = slice::from_raw_parts_mut(out, n);
    // Each piece first sums up 4r rows it does not write, so keep pieces tall.
    let pieces = resolve_threads(threads, (n / 65536).min(h / (16 * r)).max(1));
    let per = h.div_ceil(pieces);
    scope(|jobs| {
        for (k, part) in out.chunks_mut(per * w).enumerate() {
            dispatch(jobs, pieces, move || guided_rows(src, h, w, r, eps, k * per, part));
        }
    });
    0
}

/// `raw_chroma_denoise._luma_edge_weight`: 3x3 Sobel gradient `g`, as g / (g + soft).
///
/// # Safety
/// `src` and `out` have `h * w` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_edge_weight_f32(
    src: *const f32,
    h: usize,
    w: usize,
    soft: f32,
    out: *mut f32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    if src.is_null() || out.is_null() {
        return -1;
    }
    let src = slice::from_raw_parts(src, n);
    rows(slice::from_raw_parts_mut(out, n), w, threads, |first, part| {
        // Three rows with one mirrored pixel on each side.
        let mut near = vec![0.0f32; 3 * (w + 2)];
        for (k, dst) in part.chunks_exact_mut(w).enumerate() {
            let y = (first + k) as isize;
            for (j, pad) in near.chunks_exact_mut(w + 2).enumerate() {
                let at = mirror(y + j as isize - 1, h) * w;
                let row = &src[at..at + w];
                pad[1..=w].copy_from_slice(row);
                pad[0] = row[mirror(-1, w)];
                pad[w + 1] = row[mirror(w as isize, w)];
            }
            let (up, rest) = near.split_at(w + 2);
            let (mid, down) = rest.split_at(w + 2);
            let (up, mid, down) = (&up[..w + 2], &mid[..w + 2], &down[..w + 2]);
            for (x, d) in dst.iter_mut().enumerate() {
                let gx = (up[x + 2] - up[x]) + (down[x + 2] - down[x]) + 2.0 * (mid[x + 2] - mid[x]);
                let gy = (down[x] + down[x + 2] + 2.0 * down[x + 1]) - (up[x] + up[x + 2] + 2.0 * up[x + 1]);
                let g = (gx * gx + gy * gy).sqrt();
                *d = g / (g + soft);
            }
        }
    });
    0
}

/// OpenCV's INTER_LINEAR positions when enlarging `src` samples to `dst`:
/// the two samples to read and the weight of the second.
fn linear_table(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let at = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let first = at.floor();
            if first < 0.0 {
                (0, 0, 0.0)
            } else if first as usize >= src - 1 {
                (src - 1, src - 1, 0.0)
            } else {
                (first as usize, first as usize + 1, at - first)
            }
        })
        .collect()
}

/// Calm fine colour noise where shadows were lifted, in one pass:
/// `chroma = rgb - luma`, `low` enlarged to full size, then
/// `luma + low + (chroma - low) * (1 - region * 0.6 * (1 - edge) * lift)`.
///
/// # Safety
/// `rgb` and `dst` have `h * w * 3` f32, `low` `lh * lw * 3`, the planes
/// `h * w`; `dst` does not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn rv_chroma_damp_f32(
    rgb: *const f32,
    luma: *const f32,
    edge: *const f32,
    region: *const f32,
    lift: *const f32,
    h: usize,
    w: usize,
    low: *const f32,
    lh: usize,
    lw: usize,
    dst: *mut f32,
    threads: u32,
) -> i32 {
    let (Some(n), Some(m)) = (plane_len(h, w), plane_len(lh, lw)) else {
        return -1;
    };
    let (Some(n3), Some(m3)) = (plane_len(n, 3), plane_len(m, 3)) else {
        return -1;
    };
    if [rgb, luma, edge, region, lift, low].iter().any(|p| p.is_null()) || dst.is_null() {
        return -1;
    }
    let (rgb, low) = (slice::from_raw_parts(rgb, n3), slice::from_raw_parts(low, m3));
    let [luma, edge, region, lift] = [luma, edge, region, lift].map(|p| slice::from_raw_parts(p, n));
    let (xs, ys) = (linear_table(lw, w), linear_table(lh, h));
    rows(slice::from_raw_parts_mut(dst, n3), w * 3, threads, |first, part| {
        // Two rows of `low`, already as wide as the picture, and which they are.
        let mut wide = [vec![0.0f32; w * 3], vec![0.0f32; w * 3]];
        let mut held = [usize::MAX; 2];
        for (k, out) in part.chunks_exact_mut(w * 3).enumerate() {
            let y = first + k;
            let (upper, lower, t) = ys[y];
            if held[0] != upper && held[1] == upper {
                wide.swap(0, 1);
                held.swap(0, 1);
            }
            for (slot, want) in [(0, upper), (1, lower)] {
                if held[slot] == want {
                    continue;
                }
                held[slot] = want;
                let row = &low[want * lw * 3..(want + 1) * lw * 3];
                for (px, &(a, b, f)) in wide[slot].chunks_exact_mut(3).zip(&xs) {
                    let (a, b) = (&row[a * 3..a * 3 + 3], &row[b * 3..b * 3 + 3]);
                    for c in 0..3 {
                        px[c] = a[c] * (1.0 - f) + b[c] * f;
                    }
                }
            }
            let at = y * w;
            let planes = luma[at..at + w].iter().zip(&edge[at..at + w]);
            let planes = planes.zip(region[at..at + w].iter().zip(&lift[at..at + w]));
            let src = rgb[at * 3..(at + w) * 3].chunks_exact(3);
            let lows = wide[0].chunks_exact(3).zip(wide[1].chunks_exact(3));
            for (((px, s), (a, b)), ((&l, &e), (&r, &g))) in out.chunks_exact_mut(3).zip(src).zip(lows).zip(planes) {
                let damp = 1.0 - r * (0.6 * (1.0 - e)) * g;
                for c in 0..3 {
                    let calm = a[c] * (1.0 - t) + b[c] * t;
                    px[c] = l + calm + (s[c] - l - calm) * damp;
                }
            }
        }
    });
    0
}

/// `t = np.clip((x - start) / span, 0, 1)`, then by `shape`: 0 `t` itself,
/// 1 smoothstep `t*t*(3-2t)`, 2 one minus that. Bit for bit as NumPy.
///
/// # Safety
/// `src` and `out` have `n` f32 and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn rv_ramp_f32(
    src: *const f32,
    n: usize,
    start: f32,
    span: f32,
    shape: u32,
    out: *mut f32,
    threads: u32,
) -> i32 {
    if src.is_null() || out.is_null() || shape > 2 || span == 0.0 || plane_len(n, 1).is_none() {
        return -1;
    }
    let src = slice::from_raw_parts(src, n);
    rows(slice::from_raw_parts_mut(out, n), 1, threads, |first, part| {
        let src = &src[first..first + part.len()];
        let ramp = |x: f32| {
            let t = (x - start) / span;
            // Written as two tests so that NaN passes through, as in np.clip.
            let t = if t < 0.0 { 0.0 } else { t };
            if t > 1.0 { 1.0 } else { t }
        };
        let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
        match shape {
            0 => part.iter_mut().zip(src).for_each(|(d, &x)| *d = ramp(x)),
            1 => part.iter_mut().zip(src).for_each(|(d, &x)| *d = smooth(ramp(x))),
            _ => part.iter_mut().zip(src).for_each(|(d, &x)| *d = 1.0 - smooth(ramp(x))),
        }
    });
    0
}

/// The input of one mask-blur level: every pixel weighted by how blurred it is
/// itself, `min(1, sigma / full)^2 + tiny`, averaged over `scale` x `scale`
/// blocks. `out` holds `ceil(h / scale) * ceil(w / scale)` pixels of weighted
/// RGB plus the weight; blocks cut by the right or bottom edge average what
/// they have.
/// # Safety
/// `rgb` holds `w * h * 3`, `sigma` `w * h` and `out` four values per block.
#[no_mangle]
pub unsafe extern "C" fn rv_blur_share_f32(
    rgb: *const f32,
    sigma: *const f32,
    w: usize,
    h: usize,
    full: f32,
    tiny: f32,
    scale: usize,
    out: *mut f32,
    threads: u32,
) -> i32 {
    if rgb.is_null() || sigma.is_null() || out.is_null() || !(full > 0.0) || !(1..=16).contains(&scale) {
        return -1;
    }
    let Some(n) = plane_len(w, h) else { return -1 };
    let (ow, oh) = (w.div_ceil(scale), h.div_ceil(scale));
    let rgb = slice::from_raw_parts(rgb.cast::<[f32; 3]>(), n);
    let sigma = slice::from_raw_parts(sigma, n);
    let gain = 1.0 / full;
    rows(slice::from_raw_parts_mut(out, ow * oh * 4), ow * 4, threads, |first, part| {
        for (k, line) in part.chunks_exact_mut(ow * 4).enumerate() {
            line.fill(0.0);
            let y0 = (first + k) * scale;
            let y1 = (y0 + scale).min(h);
            for y in y0..y1 {
                let (src, amount) = (&rgb[y * w..(y + 1) * w], &sigma[y * w..(y + 1) * w]);
                for ((d, px), s) in line.chunks_exact_mut(4).zip(src.chunks(scale)).zip(amount.chunks(scale)) {
                    for (p, &s) in px.iter().zip(s) {
                        let t = (s * gain).min(1.0);
                        let t = t * t + tiny;
                        d[0] += p[0] * t;
                        d[1] += p[1] * t;
                        d[2] += p[2] * t;
                        d[3] += t;
                    }
                }
            }
            for (x, d) in line.chunks_exact_mut(4).enumerate() {
                let part = 1.0 / (((x * scale + scale).min(w) - x * scale) * (y1 - y0)) as f32;
                d.iter_mut().for_each(|v| *v *= part);
            }
        }
    });
    0
}
