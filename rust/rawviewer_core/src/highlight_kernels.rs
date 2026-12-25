//! Rebuild blown highlights and convert camera colours to sRGB primaries.
//!
//! Gives the result of LibRaw's "reconstruct" highlight mode, written for
//! speed: LibRaw rescans the whole picture up to 64 times on one thread, here
//! each round looks only at cells beside the ones filled in the round before.
//!
//! The method: where a channel clips but the strongest one does not, their
//! ratio is known. Ratios are kept on a coarse grid, spread outwards from the
//! edge of each blown area, and used to raise the clipped channel.
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, scope};
use std::slice;

/// Neighbours as (row, column, weight); diagonals count half as much. The
/// order matters: f32 sums must round as LibRaw's do.
const AROUND: [(isize, isize, i32); 8] =
    [(-1, -1, 1), (-1, 0, 2), (-1, 1, 1), (0, 1, 2), (1, 1, 1), (1, 0, 2), (1, -1, 1), (0, -1, 2)];

/// The strongest camera level at which a ratio is trusted.
const SURE: u16 = 24000;

struct Picture<'a> {
    px: &'a [u16],
    w: usize,
    /// Pixels per grid cell, each way.
    cell: usize,
    /// Size of the grid, without a border.
    gh: usize,
    gw: usize,
    /// The channel that clips last.
    key: usize,
}

/// Grid of ratios for channel `c`, with one empty cell all round.
fn ratios(pic: &Picture, c: usize, clip: u32, grow: f32, rounds: usize) -> Vec<f32> {
    let line = pic.gw + 2;
    let mut map = vec![0.0f32; line * (pic.gh + 2)];
    let at = |y: usize, x: usize| (y + 1) * line + x + 1;
    rows(&mut map[line..line * (pic.gh + 1)], line, 0, |first, part| {
        for (k, out) in part.chunks_exact_mut(line).enumerate() {
            'cell: for (x, m) in out[1..=pic.gw].iter_mut().enumerate() {
                let (mut sum, mut key_sum) = (0.0f32, 0.0f32);
                for y in 0..pic.cell {
                    let from = (((first + k) * pic.cell + y) * pic.w + x * pic.cell) * 3;
                    for p in pic.px[from..from + pic.cell * 3].chunks_exact(3) {
                        let v = p[c] as u32;
                        if v < clip || v >= 2 * clip || p[pic.key] <= SURE {
                            continue 'cell;
                        }
                        sum += p[c] as f32;
                        key_sum += p[pic.key] as f32;
                    }
                }
                *m = sum / key_sum;
            }
        }
    });

    // Empty cells that have at least one filled neighbour.
    let mut queued = vec![false; map.len()];
    let steps = AROUND.map(|(y, x, _)| y * line as isize + x);
    // Border cells are never queued: they must stay empty.
    let mut inside = vec![false; map.len()];
    for y in 0..pic.gh {
        inside[at(y, 0)..at(y, pic.gw)].fill(true);
    }
    let mut todo: Vec<usize> = Vec::new();
    let add_empty_around = |i: usize, map: &[f32], queued: &mut [bool], todo: &mut Vec<usize>| {
        for s in steps {
            let j = (i as isize + s) as usize;
            if inside[j] && map[j] == 0.0 && !queued[j] {
                queued[j] = true;
                todo.push(j);
            }
        }
    };
    for y in 0..pic.gh {
        for i in at(y, 0)..at(y, pic.gw) {
            if map[i] > 0.0 {
                add_empty_around(i, &map, &mut queued, &mut todo);
            }
        }
    }
    let mut filled: Vec<(usize, f32)> = Vec::new();
    for _ in 0..rounds {
        for &i in &todo {
            queued[i] = false;
            let (mut sum, mut count) = (0.0f32, 0i32);
            for (s, (_, _, weight)) in steps.iter().zip(AROUND) {
                let m = map[(i as isize + s) as usize];
                if m > 0.0 {
                    sum += weight as f32 * m;
                    count += weight;
                }
            }
            if count > 3 {
                filled.push((i, (sum + grow) / (count as f32 + grow)));
            }
        }
        if filled.is_empty() {
            break;
        }
        // A cell left empty needs another look only once a neighbour fills.
        todo.clear();
        for &(i, m) in &filled {
            map[i] = m;
        }
        for &(i, _) in &filled {
            add_empty_around(i, &map, &mut queued, &mut todo);
        }
        filled.clear();
    }
    map
}

/// LibRaw's highlight rebuild on a 16-bit camera-colour picture, then
/// `matrix` (3x3, row by row) into `out`.
///
/// `clip` is the level each channel counts as blown from, `key` the channel
/// with the largest white balance multiplier, `cell` the grid size in pixels,
/// `mode` LibRaw's `highlight_mode`, 3 to 9.
///
/// # Safety
/// `px` and `out` have `h * w * 3` u16 and do not overlap; `clip` 3 u32,
/// `matrix` 9 f32.
#[no_mangle]
pub unsafe extern "C" fn rv_rebuild_highlights_u16(
    px: *const u16,
    h: usize,
    w: usize,
    clip: *const u32,
    key: u32,
    cell: usize,
    mode: u32,
    matrix: *const f32,
    out: *mut u16,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w).and_then(|n| plane_len(n, 3)) else {
        return -1;
    };
    if px.is_null() || clip.is_null() || matrix.is_null() || out.is_null() {
        return -1;
    }
    if key > 2 || !(1..=4).contains(&cell) || !(3..=9).contains(&mode) {
        return -1;
    }
    let clip: [u32; 3] = std::array::from_fn(|c| *clip.add(c));
    if clip.iter().any(|&c| c == 0 || c > 65535) {
        return -1;
    }
    let m: [f32; 9] = std::array::from_fn(|i| *matrix.add(i));
    let px = slice::from_raw_parts(px, n);
    let out = slice::from_raw_parts_mut(out, n);
    let key = key as usize;
    let pic = Picture { px, w, cell, gh: h / cell, gw: w / cell, key };
    let grow = 2.0f32.powi(4 - mode as i32);
    let rounds = (32.0 / grow) as usize;

    let mut maps: [Vec<f32>; 3] = Default::default();
    if pic.gh > 0 && pic.gw > 0 {
        let pic = &pic;
        scope(|jobs| {
            for (c, map) in maps.iter_mut().enumerate().filter(|(c, _)| *c != key) {
                let pieces = if threads == 1 { 1 } else { 2 };
                dispatch(jobs, pieces, move || *map = ratios(pic, c, clip[c], grow, rounds));
            }
        });
    }
    let (maps, line) = (&maps, pic.gw + 2);
    let (grid_h, grid_w) = (pic.gh * cell, pic.gw * cell);
    rows(out, w * 3, threads, |first, part| {
        for (k, dst) in part.chunks_exact_mut(w * 3).enumerate() {
            let y = first + k;
            let src = &px[y * w * 3..(y + 1) * w * 3];
            for (x, (d, s)) in dst.chunks_exact_mut(3).zip(src.chunks_exact(3)).enumerate() {
                let mut p = [s[0], s[1], s[2]];
                for c in 0..3 {
                    if c != key && p[c] as u32 >= 2 * clip[c] && y < grid_h && x < grid_w {
                        let ratio = maps[c][(y / cell + 1) * line + x / cell + 1];
                        let ratio = if ratio == 0.0 { 1.0 } else { ratio };
                        // Saturates at 65535, as LibRaw clips.
                        p[c] = p[c].max((p[key] as f32 * ratio) as u16);
                    }
                }
                let [r, g, b] = p.map(|v| v as f32);
                d[0] = (m[0] * r + m[1] * g + m[2] * b) as u16;
                d[1] = (m[3] * r + m[4] * g + m[5] * b) as u16;
                d[2] = (m[6] * r + m[7] * g + m[8] * b) as u16;
            }
        }
    });
    0
}
