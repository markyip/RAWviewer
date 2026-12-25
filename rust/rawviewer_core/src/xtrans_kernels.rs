//! From a Fujifilm X-Trans mosaic to a full-size picture in camera colours.
//!
//! Frank Markesteijn's method with three passes, as LibRaw runs it: the same
//! integer arithmetic on the same 512 pixel tiles. LibRaw's tiles read what the
//! one before wrote, so its picture depends on their order; these do not, which
//! makes the only differences (near the seams) and lets every core take one.
use super::demosaic_kernels::{clip, cube_roots, mul_add, Out};
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, resolve_threads, scope};
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};

const T: usize = 512;
const STEP: usize = T - 16;
const TT: usize = T * T;
const RIM: usize = 8;
const DOWN: isize = T as isize;

/// The 6x6 colour filter, and where the neighbours of each position are.
struct Filter {
    colour: [[u8; 6]; 6],
    /// Row and column of the green pixel that has no green beside it, of 3.
    lone: (usize, usize),
    /// Eight neighbours as (down, right): for red and blue, the greens around;
    /// for green, the reds and blues around.
    around: [[[(isize, isize); 8]; 3]; 3],
}

impl Filter {
    fn new(colour: [[u8; 6]; 6]) -> Option<Self> {
        const TURN: [isize; 12] = [1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1];
        const NEAR: [[isize; 16]; 2] =
            [[0, 1, 0, -1, 2, 0, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0], [0, 1, 0, -2, 1, 0, -2, 0, 1, 1, -2, -2, 1, -1, -1, 1]];
        // Two greens in every row of three, or this is some other filter.
        if colour.iter().flatten().any(|c| *c > 2) || colour.iter().flatten().filter(|c| **c == 1).count() != 20 {
            return None;
        }
        let at = |y: isize, x: isize| colour[(y + 6) as usize % 6][(x + 6) as usize % 6];
        let (mut lone, mut around) = (None, [[[(0, 0); 8]; 3]; 3]);
        for y in 0..3 {
            for x in 0..3 {
                let (yy, xx) = (y as isize, x as isize);
                let green = (at(yy, xx) == 1) as usize;
                let (mut run, mut found) = (0, false);
                for d in (0..10).step_by(2) {
                    run = if at(yy + TURN[d], xx + TURN[d + 2]) == 1 { 0 } else { run + 1 };
                    if run == 4 {
                        lone = Some((y, x));
                    }
                    if run == green + 1 {
                        found = true;
                        for c in 0..8 {
                            let (p, q) = (NEAR[green][c * 2], NEAR[green][c * 2 + 1]);
                            around[y][x][c ^ (green * 2 & d)] =
                                (TURN[d] * p + TURN[d + 1] * q, TURN[d + 2] * p + TURN[d + 3] * q);
                        }
                    }
                }
                if !found {
                    return None;
                }
            }
        }
        Some(Self { colour, lone: lone?, around })
    }

    /// The red and blue columns of row `y` from `from` to `to`, as (first
    /// column, colour) of up to six runs that each go on in steps of six.
    #[inline(always)]
    fn others(&self, y: usize, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (from..to.min(from + 6)).map(move |x| (x, self.at(y, x))).filter(|(_, c)| *c != 1)
    }

    #[inline(always)]
    fn at(&self, y: usize, x: usize) -> usize {
        self.colour[y % 6][x % 6] as usize
    }
}

type Pixel = [u16; 3];

struct Work {
    /// Eight guesses: four directions, and the same after two more passes.
    rgb: Vec<Pixel>,
    /// Lowest and highest green around each red or blue pixel.
    limits: Vec<[u16; 2]>,
    lab: [Vec<i32>; 3],
    /// How unsteady each guess is.
    bend: Vec<f32>,
    steady: Vec<u8>,
    votes: Vec<u16>,
}

impl Work {
    fn new() -> Self {
        Self {
            rgb: vec![[0; 3]; 8 * TT],
            limits: vec![[0; 2]; TT],
            lab: [vec![0; TT], vec![0; TT], vec![0; TT]],
            bend: vec![0.0; 8 * TT],
            steady: vec![0; 8 * TT],
            votes: vec![0; 8 * TT],
        }
    }
}

/// `src` holds levels with black taken off. They are multiplied by `scale`, one
/// value per colour. `lab` is the 3x3 matrix from camera colours to XYZ relative
/// to white, `filter` the colours (0, 1, 2) of the first 6x6 pixels.
/// # Safety
/// `src` holds `h` rows of `w` samples, `stride` apart; `filter` 36 values,
/// `scale` three, `lab` nine and `out` `w * h * 3`.
#[no_mangle]
pub unsafe extern "C" fn rv_xtrans_full_u16(
    src: *const u16, stride: usize, w: usize, h: usize, filter: *const u8, black: i32, scale: *const f32,
    lab: *const f32, out: *mut u16, threads: u32,
) -> i32 {
    if src.is_null() || filter.is_null() || scale.is_null() || lab.is_null() || out.is_null() || stride < w {
        return -1;
    }
    let (Some(n), Some(_)) = (plane_len(h, w), plane_len(h, stride)) else { return -1 };
    if w < 64 || h < 64 || !(0..=65535).contains(&black) {
        return -1;
    }
    let Some(filter) = Filter::new(*(filter as *const [[u8; 6]; 6])) else { return -1 };
    let (scale, lab) = (*(scale as *const [f32; 3]), *(lab as *const [f32; 9]));
    if scale.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return -1;
    }
    let src = slice::from_raw_parts(src, stride * (h - 1) + w);
    let mut mosaic = vec![0u16; n];
    rows(&mut mosaic, w, threads, |first, part| {
        for (k, line) in part.chunks_exact_mut(w).enumerate() {
            let y = first + k;
            let scale: [f32; 6] = std::array::from_fn(|x| scale[filter.at(y, x)]);
            for (o, s) in line.chunks_mut(6).zip(src[y * stride..][..w].chunks(6)) {
                for ((o, s), scale) in o.iter_mut().zip(s).zip(scale) {
                    *o = (((*s as i32 - black).max(0) as f32 * scale) as i32).min(65535) as u16;
                }
            }
        }
    });
    let out = Out(out);
    border(&mosaic, w, h, &filter, out);
    let (down, across) = ((h - 22).div_ceil(STEP), (w - 22).div_ceil(STEP));
    let pieces = resolve_threads(threads, down * across);
    let next = AtomicUsize::new(0);
    scope(|jobs| {
        for _ in 0..pieces {
            let (mosaic, filter, lab, next) = (&mosaic, &filter, &lab, &next);
            dispatch(jobs, pieces, move || {
                let mut work = None;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= down * across {
                        return;
                    }
                    let (top, left) = (3 + i / across * STEP, 3 + i % across * STEP);
                    tile(mosaic, w, h, filter, lab, work.get_or_insert_with(Work::new), top, left, out);
                }
            });
        }
    });
    0
}

/// The outermost pixels: the average of the neighbours of each colour.
fn border(mosaic: &[u16], w: usize, h: usize, filter: &Filter, out: Out) {
    for y in 0..h {
        let whole = y < RIM || y >= h - RIM;
        let mut x = 0;
        while x < w {
            if x == RIM && !whole {
                x = w - RIM;
            }
            let (mut sum, mut n) = ([0u32; 3], [0u32; 3]);
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    let c = filter.at(yy, xx);
                    sum[c] += mosaic[yy * w + xx] as u32;
                    n[c] += 1;
                }
            }
            let own = filter.at(y, x);
            // SAFETY: tiles leave these pixels alone.
            let px = unsafe { out.pixels(y * w + x, 1) };
            for c in 0..3 {
                px[c] = if c == own { mosaic[y * w + x] } else { (sum[c] / n[c].max(1)) as u16 };
            }
            x += 1;
        }
    }
}

#[inline(always)]
fn square(v: i32) -> i32 {
    v.wrapping_mul(v)
}

#[allow(clippy::too_many_arguments)]
fn tile(
    mosaic: &[u16], w: usize, h: usize, filter: &Filter, to_lab: &[f32; 9], work: &mut Work, top: usize, left: usize,
    out: Out,
) {
    let (th, tw) = (T.min(h - 3 - top), T.min(w - 3 - left));
    let Work { rgb, limits, lab, bend, steady, votes } = work;
    let lone = filter.lone;
    let paired = |y: usize| (y + 3 - lone.0) % 3 != 0;
    // Neighbours inside the tile, as steps.
    let near: [[[isize; 8]; 3]; 3] = filter.around.map(|r| r.map(|c| c.map(|(y, x)| y * DOWN + x)));

    // What the sensor saw, and green from each direction.
    rgb[..4 * TT].fill([0; 3]);
    for y in 0..th {
        let (gy, flip) = (y + top, !paired(y + top) as usize);
        for f0 in 0..6.min(tw) {
            let f = filter.at(gy, f0 + left);
            for d in 0..4 {
                let line = &mut rgb[d * TT + y * T..][..tw];
                for (o, v) in line[f0..].iter_mut().step_by(6).zip(mosaic[gy * w + left + f0..].iter().step_by(6)) {
                    o[f] = *v;
                }
            }
        }
        for (gx, _) in filter.others(gy, left, left + tw) {
            let hex = filter.around[gy % 3][gx % 3].map(|(y, x)| y * w as isize + x);
            for gx in (gx..left + tw).step_by(6) {
                let p = gy * w + gx;
                let i = y * T + gx - left;
                let v = |to: isize| mosaic[(p as isize + to) as usize] as i32;
                let near: [i32; 6] = std::array::from_fn(|c| v(hex[c]));
                let (lo, hi) = near.iter().fold((65535, 0), |(lo, hi), g| (g.min(&lo).to_owned(), g.max(&hi).to_owned()));
                limits[i] = [lo as u16, hi as u16];
                let own = v(0);
                let side = |c: usize| {
                    164 * near[c] + 92 * v(-2 * hex[c]) + 33 * (2 * own - v(3 * hex[c]) - v(-3 * hex[c]))
                };
                let green = [
                    174 * (near[1] + near[0]) - 46 * (v(2 * hex[1]) + v(2 * hex[0])),
                    223 * near[3] + 33 * near[2] + 92 * (own - v(-hex[2])),
                    side(4),
                    side(5),
                ];
                for (c, g) in green.into_iter().enumerate() {
                    rgb[(c ^ flip) * TT + i][1] = (g >> 8).min(hi).max(lo) as u16;
                }
            }
        }
    }

    for pass in 0..3 {
        if pass == 1 {
            rgb.copy_within(..4 * TT, 4 * TT);
        }
        let guesses = &mut rgb[if pass == 0 { 0 } else { 4 * TT }..][..4 * TT];
        if pass > 0 {
            refine_green(guesses, limits, filter, &near, top, left, th, tw);
        }
        for (d, plane) in guesses.chunks_exact_mut(TT).enumerate() {
            lone_green(plane, d, filter, top, left, th, tw);
            other_colour(plane, d, filter, top, left, th, tw);
            green_blocks(plane, d, filter, &near, top, left, th, tw);
        }
    }

    let roots = cube_roots();
    let mut index = [[0i32; T]; 3];
    let mut root = [[0f32; T]; 3];
    for d in 0..8 {
        let (rgb, bend) = (&rgb[d * TT..][..TT], &mut bend[d * TT..][..TT]);
        for y in 2..th - 2 {
            let (at, n) = (y * T + 2, tw - 4);
            let px = &rgb[at..at + n];
            for j in 0..3 {
                let (kr, kg, kb) = (to_lab[3 * j], to_lab[3 * j + 1], to_lab[3 * j + 2]);
                for (e, p) in index[j][..n].iter_mut().zip(px) {
                    let v = mul_add(kg, p[1] as f32, mul_add(kr, p[0] as f32, 0.5));
                    *e = mul_add(kb, p[2] as f32, v).clamp(0.0, 65535.0) as i32;
                }
                for (f, &e) in root[j][..n].iter_mut().zip(&index[j][..n]) {
                    *f = roots[(e & 65535) as usize];
                }
            }
            let (x, y, z) = (&root[0][..n], &root[1][..n], &root[2][..n]);
            let [l, a, b] = &mut *lab;
            let (l, a, b) = (&mut l[at..at + n], &mut a[at..at + n], &mut b[at..at + n]);
            for i in 0..n {
                l[i] = (64.0 * mul_add(116.0, y[i], -16.0)) as i32;
                a[i] = (64.0 * 500.0 * (x[i] - y[i])) as i32;
                b[i] = (64.0 * 200.0 * (y[i] - z[i])) as i32;
            }
        }
        let f = [1, T, T + 1, T - 1][d & 3];
        for y in 3..th - 3 {
            let (at, n) = (y * T + 3, tw - 6);
            let [l, a, b] = &*lab;
            let (l0, l1, l2) = (&l[at..at + n], &l[at - f..at - f + n], &l[at + f..at + f + n]);
            let (a0, a1, a2) = (&a[at..at + n], &a[at - f..at - f + n], &a[at + f..at + f + n]);
            let (b0, b1, b2) = (&b[at..at + n], &b[at - f..at - f + n], &b[at + f..at + f + n]);
            let o = &mut bend[at..at + n];
            for i in 0..n {
                let g = 2 * l0[i] - l1[i] - l2[i];
                let da = 2 * a0[i] - a1[i] - a2[i] + g * 500 / 232;
                let db = 2 * b0[i] - b1[i] - b2[i] - g * 500 / 580;
                o[i] = square(g).wrapping_add(square(da)).wrapping_add(square(db)) as f32;
            }
        }
    }

    // Vote for the guesses that are steady around each pixel.
    steady.fill(0);
    let mut most = [0f32; T];
    for y in 4..th - 4 {
        let (at, n) = (y * T + 4, tw - 8);
        let most = &mut most[..n];
        most.fill(f32::MAX);
        for d in 0..8 {
            for (m, v) in most.iter_mut().zip(&bend[d * TT + at..][..n]) {
                *m = if *v < *m { *v } else { *m };
            }
        }
        most.iter_mut().for_each(|m| *m *= 8.0);
        for d in 0..8 {
            let o = &mut steady[d * TT + at..][..n];
            for yy in [at - T, at, at + T] {
                for xx in [yy - 1, yy, yy + 1] {
                    for ((o, v), m) in o.iter_mut().zip(&bend[d * TT + xx..][..n]).zip(most.iter()) {
                        *o += (v <= m) as u8;
                    }
                }
            }
        }
    }

    let rows_end = if h - top < T + 4 { h - top + 2 } else { th } - 8;
    let cols_end = if w - left < T + 4 { w - left + 2 } else { tw } - 8;
    let (y0, x0) = (RIM.max(top.min(8) + top) - top, RIM.max(left.min(8) + left) - left);
    let (y1, x1) = (rows_end.min(h - RIM - top), cols_end.min(w - RIM - left));
    if x0 >= x1 {
        return;
    }
    let n = x1 - x0;
    for d in 0..8 {
        let steady = &steady[d * TT..][..TT];
        let mut down = [0u16; T];
        for y in y0..y1 {
            let down = &mut down[..n + 4];
            down.fill(0);
            for yy in y - 2..=y + 2 {
                for (s, v) in down.iter_mut().zip(&steady[yy * T + x0 - 2..][..n + 4]) {
                    *s += *v as u16;
                }
            }
            let o = &mut votes[d * TT + y * T + x0..][..n];
            for (i, o) in o.iter_mut().enumerate() {
                *o = down[i] + down[i + 1] + down[i + 2] + down[i + 3] + down[i + 4];
            }
        }
    }
    let mut least = [0u16; T];
    let mut sum = [[0u32; 4]; T];
    for y in y0..y1 {
        let at = y * T + x0;
        // Of the first and the refined guess only the steadier has a say.
        let (early, late) = votes.split_at_mut(4 * TT);
        let least = &mut least[..n];
        least.fill(0);
        for d in 0..4 {
            let (a, b) = (&mut early[d * TT + at..][..n], &mut late[d * TT + at..][..n]);
            for ((a, b), least) in a.iter_mut().zip(b).zip(least.iter_mut()) {
                let (va, vb) = (*a, *b);
                *a = if va < vb { 0 } else { va };
                *b = if va > vb { 0 } else { vb };
                *least = (*least).max(va).max(vb);
            }
        }
        for v in least.iter_mut() {
            *v -= *v >> 3;
        }
        let sum = &mut sum[..n];
        sum.fill([0; 4]);
        for d in 0..8 {
            let (votes, rgb) = (&votes[d * TT + at..][..n], &rgb[d * TT + at..][..n]);
            for (((s, v), m), px) in sum.iter_mut().zip(votes).zip(least.iter()).zip(rgb) {
                let k = (v >= m) as u32;
                *s = [s[0] + k * px[0] as u32, s[1] + k * px[1] as u32, s[2] + k * px[2] as u32, s[3] + k];
            }
        }
        // SAFETY: no other tile writes these pixels.
        let line = unsafe { out.pixels((y + top) * w + x0 + left, n) };
        for (px, s) in line.chunks_exact_mut(3).zip(sum.iter()) {
            // Exact: at most 20 bits.
            let k = s[3] as f32;
            for c in 0..3 {
                px[c] = (s[c] as f32 / k) as u16;
            }
        }
    }
}

/// Green again, from the colours of closer pixels.
#[allow(clippy::too_many_arguments)]
fn refine_green(
    rgb: &mut [Pixel], limits: &[[u16; 2]], filter: &Filter, near: &[[[isize; 8]; 3]; 3], top: usize, left: usize,
    th: usize, tw: usize,
) {
    for y in 2..th - 2 {
        let gy = y + top;
        let flip = ((gy + 3 - filter.lone.0) % 3 == 0) as usize;
        for (gx, f) in filter.others(gy, left + 2, left + tw - 2) {
            let hex = &near[gy % 3][gx % 3];
            for d in 3..6 {
                let plane = &mut rgb[((d - 2) ^ flip) * TT..][..TT];
                for x in (gx - left..tw - 2).step_by(6) {
                    let i = y * T + x;
                    let [lo, hi] = limits[i];
                    let (a, b) = (plane[(i as isize - 2 * hex[d]) as usize], plane[(i as isize + hex[d]) as usize]);
                    let own = &mut plane[i];
                    let v = a[1] as i32 + 2 * b[1] as i32 - a[f] as i32 - 2 * b[f] as i32 + 3 * own[f] as i32;
                    own[1] = (v / 3).min(hi as i32).max(lo as i32) as u16;
                }
            }
        }
    }
}

/// Red and blue at the green pixels that have no green beside them.
fn lone_green(rgb: &mut [Pixel], guess: usize, filter: &Filter, top: usize, left: usize, th: usize, tw: usize) {
    let first = |at: usize, lone: usize| (at + 4 - lone) / 3 * 3 + lone - at;
    for y in (first(top, filter.lone.0)..th - 2).step_by(3) {
        let x0 = first(left, filter.lone.1);
        for x0 in [x0, x0 + 3] {
            let side = filter.at(y + top, x0 + left + 1);
            for x in (x0..tw - 2).step_by(6) {
                let at = y * T + x;
                // Across or down: what each says of red and blue, and how rough it is.
                let look = |down: usize| {
                    let step = [1, T][down];
                    let own = 2 * rgb[at][1] as i32;
                    let h = side ^ (down * 2);
                    let (mut colour, mut rough) = ([0i32; 2], 0f32);
                    for (step, h) in [(step, h), (2 * step, h ^ 2)] {
                        let (p, q) = (rgb[at + step], rgb[at - step]);
                        let g = own - p[1] as i32 - q[1] as i32;
                        colour[h >> 1] = g + p[h] as i32 + q[h] as i32;
                        let slope = p[1] as i32 - q[1] as i32 - p[h] as i32 + q[h] as i32;
                        rough += square(slope).wrapping_add(square(g)) as f32;
                    }
                    (colour, rough)
                };
                // The first two guesses are one of them, the others the smoother.
                let colour = if guess < 2 {
                    look(guess).0
                } else {
                    let (a, b) = (look(0), look(1));
                    if a.1 < b.1 { a.0 } else { b.0 }
                };
                rgb[at][0] = clip(colour[0] / 2) as u16;
                rgb[at][2] = clip(colour[1] / 2) as u16;
            }
        }
    }
}

/// Red at blue pixels and blue at red ones.
fn other_colour(rgb: &mut [Pixel], guess: usize, filter: &Filter, top: usize, left: usize, th: usize, tw: usize) {
    for y in 3..th - 3 {
        let down = (y + top + 3 - filter.lone.0) % 3 != 0;
        let (near, far) = if down { (T, 3) } else { (1, 3 * T) };
        let sure = guess > 1 || (guess ^ near) & 1 != 0;
        for (gx, own) in filter.others(y + top, left + 3, left + tw - 3) {
            let f = 2 - own;
            for x in (gx - left..tw - 3).step_by(6) {
                let at = y * T + x;
                let g = rgb[at][1] as i32;
                let (mut p, mut q) = (rgb[at + near], rgb[at - near]);
                if !sure {
                    let (r, s) = (rgb[at + far], rgb[at - far]);
                    let apart = |a: Pixel, b: Pixel| (g - a[1] as i32).abs() + (g - b[1] as i32).abs();
                    if apart(p, q) >= 2 * apart(r, s) {
                        (p, q) = (r, s);
                    }
                }
                rgb[at][f] = clip((p[f] as i32 + q[f] as i32 + 2 * g - p[1] as i32 - q[1] as i32) / 2) as u16;
            }
        }
    }
}

/// Red and blue in the 2x2 blocks of green.
#[allow(clippy::too_many_arguments)]
fn green_blocks(
    rgb: &mut [Pixel], guess: usize, filter: &Filter, near: &[[[isize; 8]; 3]; 3], top: usize, left: usize, th: usize,
    tw: usize,
) {
    for y in 2..th - 2 {
        if (y + top + 3 - filter.lone.0) % 3 == 0 {
            continue;
        }
        for x0 in 2..5 {
            if (x0 + left + 3 - filter.lone.1) % 3 == 0 {
                continue;
            }
            let hex = &near[(y + top) % 3][(x0 + left) % 3][2 * guess..][..2];
            // The nearer one counts twice when they are not opposite.
            if hex[0] + hex[1] != 0 {
                blocks_in_row::<2, 3>(rgb, y, x0, tw, hex);
            } else {
                blocks_in_row::<1, 2>(rgb, y, x0, tw, hex);
            }
        }
    }
}

#[inline(always)]
fn blocks_in_row<const NEAR: i32, const ALL: i32>(rgb: &mut [Pixel], y: usize, x0: usize, tw: usize, hex: &[isize]) {
    for x in (x0..tw - 2).step_by(3) {
        let at = y * T + x;
        let (p, q) = (rgb[(at as isize + hex[0]) as usize], rgb[(at as isize + hex[1]) as usize]);
        let own = &mut rgb[at];
        let g = ALL * own[1] as i32 - NEAR * p[1] as i32 - q[1] as i32;
        own[0] = clip((g + NEAR * p[0] as i32 + q[0] as i32) / ALL) as u16;
        own[2] = clip((g + NEAR * p[2] as i32 + q[2] as i32) / ALL) as u16;
    }
}
