//! From the sensor's Bayer mosaic to a picture in camera colours: black level,
//! white balance, then half-size averaging or AHD demosaicing.
//!
//! Follows LibRaw step by step (integer arithmetic, the same truncation, the
//! same constants), so the half-size picture is identical and the full-size one
//! differs in about one pixel in 50,000, where two guesses tie. It is faster
//! because it reads the mosaic directly instead of a four-channel copy and
//! works on whole rows of equal-length slices, which compile to SIMD.
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, resolve_threads, scope};
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Tile side for AHD. Results do not depend on it.
const TILE: usize = 192;
/// Pixels at each side of a tile that lack the neighbours AHD looks at.
const RIM: usize = 5;

struct Mosaic<'a> {
    src: &'a [u16],
    stride: usize,
    w: usize,
    h: usize,
    /// LibRaw channel (0 red, 1 and 3 green, 2 blue) of each 2x2 position.
    pattern: [usize; 4],
    black: [i32; 4],
    scale: [f32; 4],
}

#[inline(always)]
pub(super) fn clip(v: i32) -> i32 {
    v.clamp(0, 65535)
}

impl<'a> Mosaic<'a> {
    /// # Safety
    /// `src` holds `h` rows of `w` samples, `stride` samples apart; the other
    /// pointers hold four values each.
    unsafe fn new(
        src: *const u16, stride: usize, w: usize, h: usize, pattern: *const u32, black: *const i32, scale: *const f32,
    ) -> Option<Self> {
        if src.is_null() || pattern.is_null() || black.is_null() || scale.is_null() || w < 16 || h < 16 || stride < w {
            return None;
        }
        plane_len(h, stride)?;
        let p = *(pattern as *const [u32; 4]);
        let green = |i: usize| p[i] == 1 || p[i] == 3;
        let (g, c) = if green(0) { ([0, 3], [1, 2]) } else { ([1, 2], [0, 3]) };
        if !(green(g[0]) && green(g[1])) || !matches!((p[c[0]], p[c[1]]), (0, 2) | (2, 0)) {
            return None;
        }
        let scale = *(scale as *const [f32; 4]);
        let black = *(black as *const [i32; 4]);
        if scale.iter().any(|v| !(v.is_finite() && *v > 0.0)) || black.iter().any(|v| !(0..=65535).contains(v)) {
            return None;
        }
        Some(Self {
            src: slice::from_raw_parts(src, stride * (h - 1) + w),
            stride, w, h, pattern: p.map(|v| v as usize), black, scale,
        })
    }

    #[inline(always)]
    fn channel(&self, y: usize, x: usize) -> usize {
        self.pattern[(y & 1) * 2 + (x & 1)]
    }

    /// The colour of a sample: 0, 1 or 2.
    #[inline(always)]
    fn colour(&self, y: usize, x: usize) -> usize {
        match self.channel(y, x) {
            3 => 1,
            c => c,
        }
    }

    #[inline(always)]
    fn scaled(&self, v: u16, c: usize) -> i32 {
        (((v as i32 - self.black[c]).max(0) as f32 * self.scale[c]) as i32).min(65535)
    }

    /// Scaled samples of row `y` from column `x0` on.
    fn row(&self, y: usize, x0: usize, out: &mut [i32]) {
        let src = &self.src[y * self.stride + x0..][..out.len()];
        let (a, b) = (self.channel(y, x0), self.channel(y, x0 + 1));
        let mut pairs = out.chunks_exact_mut(2);
        let samples = src.chunks_exact(2);
        for (o, s) in pairs.by_ref().zip(samples) {
            o[0] = self.scaled(s[0], a);
            o[1] = self.scaled(s[1], b);
        }
        if let ([o], [.., v]) = (pairs.into_remainder(), src) {
            *o = self.scaled(*v, a);
        }
    }
}

/// Largest sample of each 2x2 position, in the order of the pattern.
/// # Safety
/// `src` holds `h` rows of `w` samples, `stride` apart; `out` four values.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_max_u16(
    src: *const u16, stride: usize, w: usize, h: usize, out: *mut u32, threads: u32,
) -> i32 {
    if src.is_null() || out.is_null() || stride < w || w < 2 || h < 2 || plane_len(h, stride).is_none() {
        return -1;
    }
    let src = slice::from_raw_parts(src, stride * (h - 1) + w);
    let mut tops = vec![[0u16; 2]; h];
    let pieces = resolve_threads(threads, h / 64);
    scope(|jobs| {
        let per = h.div_ceil(pieces);
        for (k, part) in tops.chunks_mut(per).enumerate() {
            dispatch(jobs, pieces, move || {
                for (i, top) in part.iter_mut().enumerate() {
                    let line = &src[(k * per + i) * stride..][..w];
                    let mut m = [0u16; 16];
                    let mut blocks = line.chunks_exact(16);
                    for b in blocks.by_ref() {
                        for (m, &v) in m.iter_mut().zip(b) {
                            *m = (*m).max(v);
                        }
                    }
                    for (m, &v) in m.iter_mut().zip(blocks.remainder()) {
                        *m = (*m).max(v);
                    }
                    for (x, &v) in m.iter().enumerate() {
                        top[x & 1] = top[x & 1].max(v);
                    }
                }
            });
        }
    });
    let out = slice::from_raw_parts_mut(out, 4);
    out.fill(0);
    for (y, top) in tops.iter().enumerate() {
        for x in 0..2 {
            let o = &mut out[(y & 1) * 2 + x];
            *o = (*o).max(top[x] as u32);
        }
    }
    0
}

/// One pixel per 2x2 block; an odd last row or column counts as zero.
/// # Safety
/// As [`Mosaic::new`]; `out` holds `ceil(h/2) * ceil(w/2) * 3`.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_half_u16(
    src: *const u16, stride: usize, w: usize, h: usize, pattern: *const u32, black: *const i32, scale: *const f32,
    out: *mut u16, threads: u32,
) -> i32 {
    let Some(m) = Mosaic::new(src, stride, w, h, pattern, black, scale) else { return -1 };
    if out.is_null() {
        return -1;
    }
    let (ow, oh) = (w.div_ceil(2), h.div_ceil(2));
    rows(slice::from_raw_parts_mut(out, ow * oh * 3), ow * 3, threads, |first, part| {
        let (mut upper, mut lower) = (vec![0i32; ow * 2], vec![0i32; ow * 2]);
        // Where red, the two greens and blue sit in a block.
        let (g0, g1) = if m.colour(0, 0) == 1 { (0, 3) } else { (1, 2) };
        let r = m.pattern.iter().position(|&c| c == 0).unwrap_or(0);
        let b = 3 - r;
        for (k, line) in part.chunks_exact_mut(ow * 3).enumerate() {
            let y = (first + k) * 2;
            m.row(y, 0, &mut upper[..w]);
            if y + 1 < h {
                m.row(y + 1, 0, &mut lower[..w]);
            } else {
                lower.fill(0);
            }
            for ((d, u), l) in line.chunks_exact_mut(3).zip(upper.chunks_exact(2)).zip(lower.chunks_exact(2)) {
                let v = [u[0], u[1], l[0], l[1]];
                d[0] = v[r] as u16;
                d[1] = ((v[g0] + v[g1]) >> 1) as u16;
                d[2] = v[b] as u16;
            }
        }
    });
    0
}

type Plane = Vec<i32>;

/// Working space for one tile: index 0 guesses across, 1 guesses down.
struct Work {
    raw: Plane,
    rgb: [[Plane; 3]; 2],
    lab: [[Plane; 3]; 2],
    /// How many of the four neighbours look alike.
    even: [Vec<u8>; 2],
}

impl Work {
    fn new() -> Self {
        let plane = || vec![0i32; TILE * TILE];
        let three = || [plane(), plane(), plane()];
        Self {
            raw: plane(),
            rgb: [three(), three()],
            lab: [three(), three()],
            even: [vec![0; TILE * TILE], vec![0; TILE * TILE]],
        }
    }
}

/// CIE L*a*b*'s cube root for each 16-bit value.
pub(super) fn cube_roots() -> &'static [f32; 65536] {
    static TABLE: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let table: Vec<f32> = (0..65536)
            .map(|i| {
                let r = i as f32 / 65535.0;
                if r > 0.008856 { r.powf(1.0 / 3.0) } else { 7.787 * r + 16.0 / 116.0 }
            })
            .collect();
        table.into_boxed_slice().try_into().expect("65536 values")
    })
}

/// `a * b + c`, rounded once where LibRaw's compiler does so too (ARM).
#[inline(always)]
pub(super) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c }
}

#[derive(Clone, Copy)]
pub(super) struct Out(pub(super) *mut u16);
// Tiles and the border write separate pixels.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// # Safety
    /// The caller is the only one writing these pixels.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn pixels(&self, first: usize, n: usize) -> &mut [u16] {
        slice::from_raw_parts_mut(self.0.add(first * 3), n * 3)
    }
}

/// Adaptive homogeneity-directed demosaicing (Hirakawa and Parks).
/// `lab` is the 3x3 matrix from camera colours to XYZ relative to white.
/// # Safety
/// As [`Mosaic::new`]; `lab` holds nine values and `out` `w * h * 3`.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_ahd_u16(
    src: *const u16, stride: usize, w: usize, h: usize, pattern: *const u32, black: *const i32, scale: *const f32,
    lab: *const f32, out: *mut u16, threads: u32,
) -> i32 {
    let Some(m) = Mosaic::new(src, stride, w, h, pattern, black, scale) else { return -1 };
    if lab.is_null() || out.is_null() {
        return -1;
    }
    let lab = *(lab as *const [f32; 9]);
    let out = Out(out);
    border(&m, out);
    let step = TILE - 2 * RIM;
    let (down, across) = ((h - 2 * RIM).div_ceil(step), (w - 2 * RIM).div_ceil(step));
    let pieces = resolve_threads(threads, down * across);
    let next = AtomicUsize::new(0);
    scope(|jobs| {
        for _ in 0..pieces {
            let (m, lab, next) = (&m, &lab, &next);
            dispatch(jobs, pieces, move || {
                let mut work = None;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= down * across {
                        return;
                    }
                    tile(m, lab, work.get_or_insert_with(Work::new), i / across * step, i % across * step, out);
                }
            });
        }
    });
    0
}

/// The outermost pixels: the average of the neighbours of each colour.
fn border(m: &Mosaic, out: Out) {
    for y in 0..m.h {
        let whole = y < RIM || y >= m.h - RIM;
        let mut x = 0;
        while x < m.w {
            if x == RIM && !whole {
                x = m.w - RIM;
            }
            let (mut sum, mut n) = ([0i32; 3], [0i32; 3]);
            for yy in y.saturating_sub(1)..(y + 2).min(m.h) {
                for xx in x.saturating_sub(1)..(x + 2).min(m.w) {
                    let c = m.colour(yy, xx);
                    sum[c] += m.scaled(m.src[yy * m.stride + xx], m.channel(yy, xx));
                    n[c] += 1;
                }
            }
            let own = m.colour(y, x);
            // SAFETY: only this loop writes the border.
            let px = unsafe { out.pixels(y * m.w + x, 1) };
            for c in 0..3 {
                px[c] = if c == own {
                    m.scaled(m.src[y * m.stride + x], m.channel(y, x))
                } else {
                    sum[c] / n[c].max(1)
                } as u16;
            }
            x += 1;
        }
    }
}

/// `a` where the mask is all ones, `b` where it is zero.
#[inline(always)]
fn pick(mask: i32, a: i32, b: i32) -> i32 {
    (a & mask) | (b & !mask)
}

/// `n` values from `at` on. Equal lengths let the compiler drop bounds checks.
macro_rules! run {
    ($v:expr, $at:expr, $n:expr) => {{
        let at = $at;
        &$v[at..at + $n]
    }};
}

fn tile(m: &Mosaic, to_lab: &[f32; 9], work: &mut Work, ty: usize, tx: usize, out: Out) {
    const T: usize = TILE;
    let (th, tw) = (T.min(m.h - ty), T.min(m.w - tx));
    let Work { raw, rgb, lab, even } = work;
    for y in 0..th {
        m.row(ty + y, tx, &mut raw[y * T..y * T + tw]);
    }
    let raw = &raw[..];
    // Both cases of the checkerboard are computed for every pixel and one is
    // picked: `every_other[p]` is all ones at columns p, p + 2, ...
    let mut every_other = [[0i32; T]; 2];
    for x in 0..T {
        every_other[x & 1][x] = -1;
    }

    // Green everywhere, once from the sides and once from above and below.
    for y in 2..th - 2 {
        let (at, n) = (y * T + 2, tw - 4);
        let green = run!(every_other[(m.colour(ty + y, tx + 2) != 1) as usize], 0, n);
        for (d, step) in [1, T].into_iter().enumerate() {
            let o = &mut rgb[d][1][at..at + n];
            let own = run!(raw, at, n);
            let (a, b) = (run!(raw, at - step, n), run!(raw, at + step, n));
            let (a2, b2) = (run!(raw, at - 2 * step, n), run!(raw, at + 2 * step, n));
            for i in 0..n {
                let v = ((a[i] + own[i] + b[i]) * 2 - a2[i] - b2[i]) >> 2;
                o[i] = pick(green[i], own[i], v.max(a[i].min(b[i])).min(a[i].max(b[i])));
            }
        }
    }

    // Red and blue from their differences to green, then L*a*b*.
    let roots = cube_roots();
    let mut index = [[0i32; T]; 3];
    let mut root = [[0f32; T]; 3];
    for d in 0..2 {
        let [red, green_plane, blue] = &mut rgb[d];
        let g = &green_plane[..];
        for y in 3..th - 3 {
            let (at, n) = (y * T + 3, tw - 6);
            let starts_green = m.colour(ty + y, tx + 3) == 1;
            let green = run!(every_other[!starts_green as usize], 0, n);
            let red_row = m.colour(ty + y, tx + 3 + starts_green as usize) == 0;
            {
                let (r, b) = (&mut red[at..at + n], &mut blue[at..at + n]);
                let (own, other) = if red_row { (r, b) } else { (b, r) };
                let (q, gq) = (run!(raw, at, n), run!(g, at, n));
                let (l, r) = (run!(raw, at - 1, n), run!(raw, at + 1, n));
                let (gl, gr) = (run!(g, at - 1, n), run!(g, at + 1, n));
                for i in 0..n {
                    own[i] = pick(green[i], clip(q[i] + ((l[i] + r[i] - gl[i] - gr[i]) >> 1)), q[i]);
                }
                let (u, v) = (run!(raw, at - T, n), run!(raw, at + T, n));
                let (gu, gv) = (run!(g, at - T, n), run!(g, at + T, n));
                let (ul, ur) = (run!(raw, at - T - 1, n), run!(raw, at - T + 1, n));
                let (vl, vr) = (run!(raw, at + T - 1, n), run!(raw, at + T + 1, n));
                let (gul, gur) = (run!(g, at - T - 1, n), run!(g, at - T + 1, n));
                let (gvl, gvr) = (run!(g, at + T - 1, n), run!(g, at + T + 1, n));
                for i in 0..n {
                    let straight = clip(q[i] + ((u[i] + v[i] - gu[i] - gv[i]) >> 1));
                    let diagonal = ul[i] + ur[i] + vl[i] + vr[i] - gul[i] - gur[i] - gvl[i] - gvr[i];
                    other[i] = pick(green[i], straight, clip(gq[i] + ((diagonal + 1) >> 2)));
                }
            }
            let (r, gq, b) = (run!(red, at, n), run!(g, at, n), run!(blue, at, n));
            for j in 0..3 {
                let (kr, kg, kb) = (to_lab[3 * j], to_lab[3 * j + 1], to_lab[3 * j + 2]);
                let e = &mut index[j][..n];
                for i in 0..n {
                    let v = mul_add(kg, gq[i] as f32, mul_add(kr, r[i] as f32, 0.5));
                    e[i] = mul_add(kb, b[i] as f32, v).clamp(0.0, 65535.0) as i32;
                }
                for (f, &e) in root[j][..n].iter_mut().zip(e.iter()) {
                    *f = roots[(e & 65535) as usize];
                }
            }
            let (x, y, z) = (&root[0][..n], &root[1][..n], &root[2][..n]);
            let [l, a, b] = &mut lab[d];
            let (l, a, b) = (&mut l[at..at + n], &mut a[at..at + n], &mut b[at..at + n]);
            for i in 0..n {
                l[i] = (64.0 * mul_add(116.0, y[i], -16.0)) as i32;
                a[i] = (64.0 * 500.0 * (x[i] - y[i])) as i32;
                b[i] = (64.0 * 200.0 * (y[i] - z[i])) as i32;
            }
        }
    }

    // Count neighbours (left, right, above, below) close in light and colour.
    let mut light = [[[0i32; T]; 4]; 2];
    let mut colour = [[[0u32; T]; 4]; 2];
    for y in 4..th - 4 {
        let (at, n) = (y * T + 4, tw - 8);
        for d in 0..2 {
            let [l, a, b] = &lab[d];
            let (l0, a0, b0) = (run!(l, at, n), run!(a, at, n), run!(b, at, n));
            for (j, to) in [at - 1, at + 1, at - T, at + T].into_iter().enumerate() {
                let (l1, a1, b1) = (run!(l, to, n), run!(a, to, n), run!(b, to, n));
                let (dl, dc) = (&mut light[d][j][..n], &mut colour[d][j][..n]);
                for i in 0..n {
                    dl[i] = (l0[i] - l1[i]).abs();
                    let (u, v) = (a0[i] - a1[i], b0[i] - b1[i]);
                    dc[i] = (u.wrapping_mul(u) as u32).wrapping_add(v.wrapping_mul(v) as u32);
                }
            }
        }
        // The limit: the worse side of each guess's own direction, the lower of the two.
        let (mut most_light, mut most_colour) = ([0i32; T], [0u32; T]);
        limits(&light, &mut most_light, n);
        limits(&colour, &mut most_colour, n);
        let (ml, mc) = (&most_light[..n], &most_colour[..n]);
        for d in 0..2 {
            let [l0, l1, l2, l3] = &light[d];
            let [c0, c1, c2, c3] = &colour[d];
            let (l0, l1, l2, l3) = (&l0[..n], &l1[..n], &l2[..n], &l3[..n]);
            let (c0, c1, c2, c3) = (&c0[..n], &c1[..n], &c2[..n], &c3[..n]);
            let o = &mut even[d][at..at + n];
            for i in 0..n {
                let near = |l: i32, c: u32| ((l <= ml[i]) & (c <= mc[i])) as i32;
                o[i] = (near(l0[i], c0[i]) + near(l1[i], c1[i]) + near(l2[i], c2[i]) + near(l3[i], c3[i])) as u8;
            }
        }
    }

    // The guess with more even surroundings wins; equal ones are averaged.
    let mut lead = [0i32; T];
    for y in RIM..th - RIM {
        let (at, n) = (y * T + RIM - 1, tw - 2 * RIM + 2);
        {
            let [p, q] = &*even;
            let (p0, p1, p2) = (run!(p, at - T, n), run!(p, at, n), run!(p, at + T, n));
            let (q0, q1, q2) = (run!(q, at - T, n), run!(q, at, n), run!(q, at + T, n));
            let lead = &mut lead[..n];
            for i in 0..n {
                lead[i] = (q0[i] + q1[i] + q2[i]) as i32 - (p0[i] + p1[i] + p2[i]) as i32;
            }
        }
        let (at, n) = (at + 1, n - 2);
        let (a, b, c) = (run!(lead, 0, n), run!(lead, 1, n), run!(lead, 2, n));
        let [p, q] = &*rgb;
        let (p0, p1, p2) = (run!(p[0], at, n), run!(p[1], at, n), run!(p[2], at, n));
        let (q0, q1, q2) = (run!(q[0], at, n), run!(q[1], at, n), run!(q[2], at, n));
        // SAFETY: the inner parts of tiles do not overlap, nor touch the border.
        let line = unsafe { out.pixels((ty + y) * m.w + tx + RIM, n) };
        for (i, px) in line.chunks_exact_mut(3).enumerate() {
            let lead = a[i] + b[i] + c[i];
            let best = |p: i32, q: i32| {
                (if lead > 0 {
                    q
                } else if lead < 0 {
                    p
                } else {
                    (p + q) >> 1
                }) as u16
            };
            px[0] = best(p0[i], q0[i]);
            px[1] = best(p1[i], q1[i]);
            px[2] = best(p2[i], q2[i]);
        }
    }
}

fn limits<V: Ord + Copy>(diff: &[[[V; TILE]; 4]; 2], out: &mut [V; TILE], n: usize) {
    let (left, right) = (&diff[0][0][..n], &diff[0][1][..n]);
    let (above, below) = (&diff[1][2][..n], &diff[1][3][..n]);
    let out = &mut out[..n];
    for i in 0..n {
        out[i] = left[i].max(right[i]).min(above[i].max(below[i]));
    }
}

/// What LibRaw's automatic white balance adds up: per channel, the samples
/// above black and how many there are, over the 8x8 blocks where none is above
/// `limit`. `sums` receives four totals, then four counts.
/// # Safety
/// `src` holds `h` rows of `w` samples, `stride` apart; `pattern` and `black`
/// four values each and `sums` eight.
#[no_mangle]
pub unsafe extern "C" fn rv_bayer_auto_white(
    src: *const u16, stride: usize, w: usize, h: usize, pattern: *const u32, black: *const i32, limit: u32,
    sums: *mut u64, threads: u32,
) -> i32 {
    let ones = [1f32; 4];
    let Some(m) = Mosaic::new(src, stride, w, h, pattern, black, ones.as_ptr()) else { return -1 };
    if sums.is_null() {
        return -1;
    }
    let mut parts = vec![[0u64; 8]; h.div_ceil(8)];
    let pieces = resolve_threads(threads, parts.len() / 8);
    let per = parts.len().div_ceil(pieces);
    scope(|jobs| {
        for (k, part) in parts.chunks_mut(per).enumerate() {
            let m = &m;
            dispatch(jobs, pieces, move || {
                for (i, total) in part.iter_mut().enumerate() {
                    let y0 = (k * per + i) * 8;
                    for x0 in (0..m.w).step_by(8) {
                        let n = 8.min(m.w - x0);
                        let mut block = [0u64; 8];
                        let mut top = 0;
                        for y in y0..(y0 + 8).min(m.h) {
                            for (x, &v) in m.src[y * m.stride + x0..][..n].iter().enumerate() {
                                let c = m.channel(y, x0 + x);
                                top = top.max(v);
                                block[c] += (v as i32 - m.black[c]).max(0) as u64;
                                block[c + 4] += 1;
                            }
                        }
                        if top as u32 <= limit {
                            for (t, b) in total.iter_mut().zip(block) {
                                *t += b;
                            }
                        }
                    }
                }
            });
        }
    });
    let sums = slice::from_raw_parts_mut(sums, 8);
    for (c, s) in sums.iter_mut().enumerate() {
        *s = parts.iter().map(|p| p[c]).sum();
    }
    0
}
