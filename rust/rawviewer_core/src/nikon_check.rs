//! Does a lossless Nikon photo code back to the bytes it was decoded from?
//! (see `src/nikon_check.py`). Once each row's coded length is known the rows
//! can be compared independently, so unlike decoding this uses every core.
use super::mask_kernels::plane_len;
use super::{dispatch, resolve_threads};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{slice, thread};

struct Photo<'a> {
    px: &'a [u16],
    w: usize,
    start: &'a [u16],
    /// By significant bits of the difference: code and its length (0: none).
    codes: &'a [u32],
    lengths: &'a [u32],
}

impl Photo<'_> {
    /// Calls `f(difference, its significant bits)` along row `y`.
    #[inline(always)]
    fn row(&self, y: usize, mut f: impl FnMut(i32, usize)) {
        let w = self.w;
        let row = &self.px[y * w..(y + 1) * w];
        // The first two columns continue from the row two above.
        let above = if y < 2 {
            &self.start[y * 2..y * 2 + 2]
        } else {
            &self.px[(y - 2) * w..(y - 2) * w + 2]
        };
        for (a, b) in row.iter().zip(above.iter().chain(&row[..w - 2])) {
            let d = *a as i32 - *b as i32;
            f(d, 32 - d.unsigned_abs().leading_zeros() as usize);
        }
    }

    /// Coded bits of row `y`, or None when a difference has no code.
    fn row_bits(&self, y: usize) -> Option<u64> {
        let (mut bits, mut known) = (0u64, true);
        self.row(y, |_, n| {
            let len = self.lengths[n & 31];
            known &= len != 0;
            bits += (len as usize + n) as u64;
        });
        known.then_some(bits)
    }

    fn row_matches(&self, y: usize, mut at: u64, data: &[u8]) -> bool {
        // Bits of the first byte that belong to the row before are taken from
        // the file, so whole bytes can be compared from there on.
        let mut have = (at % 8) as u32;
        at /= 8;
        let first = data.get(at as usize).copied().unwrap_or(0) as u64;
        let mut acc = if have == 0 { 0 } else { first >> (8 - have) };
        let mut pos = at as usize;
        let mut same = true;
        self.row(y, |d, n| {
            // Negative differences are stored one lower, as Nikon does.
            let low = (d + (d >> 31)) as u64 & ((1u64 << n) - 1);
            acc = (acc << self.lengths[n]) | self.codes[n] as u64;
            acc = (acc << n) | low;
            have += self.lengths[n] + n as u32;
            if have >= 32 {
                have -= 32;
                let word = (acc >> have) as u32;
                same &= data.get(pos..pos + 4) == Some(&word.to_be_bytes()[..]);
                pos += 4;
            }
        });
        while have >= 8 {
            have -= 8;
            same &= data.get(pos) == Some(&((acc >> have) as u8));
            pos += 1;
        }
        if have > 0 {
            let tail = (acc as u32 & ((1 << have) - 1)) as u8;
            same &= data.get(pos).is_some_and(|b| b >> (8 - have) == tail);
        }
        same
    }
}

/// `result` becomes 1 when the pixels code back to exactly `data`, else 0.
///
/// # Safety
/// `px` has `h * w` u16, `start` 4 (rows 0 and 1, columns 0 and 1), `codes`
/// and `lengths` 32, `data` `size` bytes, `result` 1.
#[no_mangle]
pub unsafe extern "C" fn rv_nikon_codes_back(
    px: *const u16,
    h: usize,
    w: usize,
    start: *const u16,
    codes: *const u32,
    lengths: *const u32,
    data: *const u8,
    size: usize,
    result: *mut u32,
    threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else {
        return -1;
    };
    if px.is_null() || start.is_null() || codes.is_null() || lengths.is_null() {
        return -1;
    }
    if data.is_null() || result.is_null() || h == 0 || w < 2 {
        return -1;
    }
    let photo = Photo {
        px: slice::from_raw_parts(px, n),
        w,
        start: slice::from_raw_parts(start, 4),
        codes: slice::from_raw_parts(codes, 32),
        lengths: slice::from_raw_parts(lengths, 32),
    };
    // A code and its value must fit the 64-bit buffer beside 31 waiting bits.
    if photo.lengths.iter().any(|l| *l > 16) || photo.lengths[17..].iter().any(|l| *l != 0) {
        return -1;
    }
    let data = slice::from_raw_parts(data, size);
    let photo = &photo;
    let count = resolve_threads(threads, (n / 65536).max(1)).min(h);
    let per = h.div_ceil(count);
    let good = AtomicBool::new(true);
    let good = &good;

    let mut rows = vec![0u64; h];
    thread::scope(|scope| {
        for (k, part) in rows.chunks_mut(per).enumerate() {
            dispatch(scope, count, move || {
                for (i, bits) in part.iter_mut().enumerate() {
                    match photo.row_bits(k * per + i) {
                        Some(b) => *bits = b,
                        None => return good.store(false, Ordering::Relaxed),
                    }
                }
            });
        }
    });
    let mut total = 0u64;
    for r in rows.iter_mut() {
        total += std::mem::replace(r, total);
    }
    if total.div_ceil(8) != size as u64 {
        good.store(false, Ordering::Relaxed);
    }
    if good.load(Ordering::Relaxed) {
        thread::scope(|scope| {
            for (k, part) in rows.chunks(per).enumerate() {
                dispatch(scope, count, move || {
                    for (i, at) in part.iter().enumerate() {
                        if !good.load(Ordering::Relaxed) {
                            return;
                        }
                        if !photo.row_matches(k * per + i, *at, data) {
                            good.store(false, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
    }
    *result = good.load(Ordering::Relaxed) as u32;
    0
}
