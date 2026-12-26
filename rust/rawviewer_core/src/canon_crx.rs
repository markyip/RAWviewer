//! Canon CR3 sensor data, lossless kind (see `src/sensor_decode.py`).
//!
//! The picture is split into one or two tiles, side by side or stacked, and
//! each tile into four planes, one per colour of the 2x2 filter. A plane is
//! one long run of codes: every sample depends on the ones before, so a plane
//! cannot be shared between cores, but planes and tiles can.
//!
//! Samples are predicted from the left and the row above (median predictor)
//! and stored as Golomb codes whose size follows the picture, with JPEG-LS
//! style run lengths where both neighbours agree. A plane has to end where its
//! header says; anything else is refused, not guessed at.
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{dispatch, scope};

/// Bits, highest first, from whole 64-bit words. Past the end it reads zeros
/// and `used` says so.
#[derive(Clone, Copy)]
struct Bits<'a> {
    data: &'a [u8],
    /// Next byte to load.
    at: usize,
    /// Unread bits at the top; the rest is zero.
    word: u64,
    have: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut bits = Bits { data, at: 0, word: 0, have: 0 };
        bits.fill();
        bits
    }

    /// At least 56 bits, or all that are left.
    #[inline(always)]
    fn fill(&mut self) {
        if let Some(next) = self.data.get(self.at..self.at + 8) {
            let next = u64::from_be_bytes(next.try_into().unwrap());
            self.word |= next >> self.have;
            let bytes = (63 - self.have) >> 3;
            self.at += bytes as usize;
            self.have += bytes * 8;
            // Only the bits counted may stay: the next fill ORs into the rest.
            self.word &= !0 << (64 - self.have);
        } else {
            self.fill_slowly();
        }
    }

    #[cold]
    fn fill_slowly(&mut self) {
        while self.have <= 56 {
            let byte = self.data.get(self.at).copied().unwrap_or(0);
            self.word |= (byte as u64) << (56 - self.have);
            self.at += 1;
            self.have += 8;
        }
    }

    /// `count` is 1 to 32; needs that many bits filled.
    #[inline(always)]
    fn take(&mut self, count: u32) -> u32 {
        let value = (self.word >> (64 - count)) as u32;
        self.word <<= count;
        self.have -= count;
        value
    }

    /// Whole bytes used so far.
    fn used(&self) -> usize {
        self.at - (self.have / 8) as usize
    }

    /// One Golomb code with `k` low bits.
    #[inline(always)]
    fn code(&mut self, k: u32) -> u32 {
        self.fill();
        let zeros = self.word.leading_zeros();
        if zeros >= ESCAPE {
            return self.long_code();
        }
        self.word = self.word << zeros << 1;
        self.have -= zeros + 1;
        if k == 0 {
            return zeros;
        }
        zeros << k | self.take(k)
    }

    /// 41 zeros and a one: the value itself follows, in 21 bits.
    #[cold]
    fn long_code(&mut self) -> u32 {
        let zeros = self.word.leading_zeros().min(self.have);
        if zeros != ESCAPE {
            // No encoder writes this; leave the reader past the end.
            self.at = self.data.len() + 64;
            return 0;
        }
        self.word = self.word << zeros << 1;
        self.have -= zeros + 1;
        self.fill();
        self.take(21)
    }
}

const ESCAPE: u32 = 41;
/// Low bits of a run length at each step of its growth (JPEG-LS).
const RUN_BITS: [u32; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Size of the next code's low part, from the value just read.
#[inline(always)]
fn next_k(k: u32, value: u32) -> u32 {
    let high = value >> k;
    let k = k + (high > 2) as u32 + (high > 5) as u32 - (value < (1 << k >> 1)) as u32;
    k.min(15)
}

#[inline(always)]
fn signed(code: u32) -> i32 {
    (code >> 1) as i32 ^ -((code & 1) as i32)
}

struct Plane<'a> {
    bits: Bits<'a>,
    k: u32,
    run: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    new_bit_instructions: bool,
}

impl Plane<'_> {
    /// Length of a run of equal samples, at most `room`; None if it is longer.
    fn run_length(&mut self, room: usize) -> Option<usize> {
        self.bits.fill();
        if self.bits.take(1) == 0 {
            return Some(0);
        }
        let mut count = 1usize;
        while count < room {
            self.bits.fill();
            if self.bits.take(1) == 0 {
                let low = RUN_BITS[self.run];
                if low > 0 {
                    count += self.bits.take(low) as usize;
                }
                self.run = self.run.saturating_sub(1);
                return (count <= room).then_some(count);
            }
            count += 1 << RUN_BITS[self.run];
            if count > room {
                return Some(room);
            }
            self.run = (self.run + 1).min(31);
        }
        Some(count)
    }

    /// `row` is one sample longer than the picture on both sides.
    fn first_row(&mut self, row: &mut [i32]) -> Option<()> {
        let width = row.len() - 2;
        row[0] = 0;
        let mut x = 1;
        while x <= width {
            if row[x - 1] == 0 && x < width {
                let count = self.run_length(width + 1 - x)?;
                row[x..x + count].fill(0);
                x += count;
                if x > width {
                    break;
                }
                let code = self.bits.code(self.k);
                row[x] = signed(code);
                self.k = next_k(self.k, code);
            } else {
                let code = self.bits.code(self.k);
                row[x] = row[x - 1].wrapping_add(signed(code));
                self.k = next_k(self.k, code);
            }
            x += 1;
        }
        row[width + 1] = row[width].wrapping_add(1);
        Some(())
    }

    /// `up` is the finished row above, both laid out as in `first_row`.
    #[inline(always)]
    fn row(&mut self, up: &[i32], row: &mut [i32]) -> Option<()> {
        let width = row.len() - 2;
        let up = &up[..width + 2];
        // Local copies stay in registers; `self` is only brought up to date
        // for a run and at the end.
        let (mut bits, mut k) = (self.bits, self.k);
        let (mut above_left, mut above) = (up[0], up[1]);
        let mut left = above;
        row[0] = left;
        let mut x = 1;
        while x < width {
            let ahead = up[x + 1];
            if left == above && left == ahead {
                self.bits = bits;
                let count = self.run_length(width + 1 - x)?;
                bits = self.bits;
                if count > 0 {
                    row[x..x + count].fill(left);
                    x += count;
                    if x > width {
                        break;
                    }
                    above = up[x];
                }
                let code = bits.code(k);
                left = above.wrapping_add(signed(code));
                row[x] = left;
                if x == width {
                    k = next_k(k, code);
                    x += 1;
                    break;
                }
                let ahead = up[x + 1];
                k = next_k(k, (code + (ahead.wrapping_sub(above).unsigned_abs() << 1)) >> 1);
                (above_left, above) = (above, ahead);
                x += 1;
                continue;
            }
            let (low, high) = (left.min(above), left.max(above));
            let predicted = left.wrapping_add(above).wrapping_sub(above_left).max(low).min(high);
            let code = bits.code(k);
            left = predicted.wrapping_add(signed(code));
            row[x] = left;
            k = next_k(k, (code + (ahead.wrapping_sub(above).unsigned_abs() << 1)) >> 1);
            (above_left, above) = (above, ahead);
            x += 1;
        }
        if x == width {
            let (low, high) = (left.min(above), left.max(above));
            let predicted = left.wrapping_add(above).wrapping_sub(above_left).max(low).min(high);
            let code = bits.code(k);
            left = predicted.wrapping_add(signed(code));
            row[x] = left;
            k = next_k(k, code);
        }
        (self.bits, self.k) = (bits, k);
        row[width + 1] = left.wrapping_add(1);
        Some(())
    }

    #[inline(always)]
    fn rows(&mut self, up: &[i32], row: &mut [i32]) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        if self.new_bit_instructions {
            return unsafe { self.row_bmi(up, row) };
        }
        self.row(up, row)
    }

    /// The same with the shifts and zero counts of processors since 2013.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    unsafe fn row_bmi(&mut self, up: &[i32], row: &mut [i32]) -> Option<()> {
        self.row(up, row)
    }
}

fn new_bit_instructions() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("lzcnt");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Where one plane's codes are, and where its samples go.
#[repr(C)]
pub struct Part {
    /// First byte and number of bytes in the data.
    start: u64,
    size: u64,
    /// First sample in the picture; the next ones are two apart, both ways.
    first: u64,
    width: u64,
    height: u64,
}

struct Out(*mut u16);
// Each part writes its own samples (see the safety note of `rv_canon_crx_decode`).
unsafe impl Sync for Out {}

unsafe fn decode_part(data: &[u8], part: &Part, out: &Out, stride: usize, bits: u32) -> Option<()> {
    let (width, height) = (part.width as usize, part.height as usize);
    let mut plane = Plane {
        bits: Bits::new(data), k: 0, run: 0, new_bit_instructions: new_bit_instructions(),
    };
    let (mut up, mut row) = (vec![0i32; width + 2], vec![0i32; width + 2]);
    let (middle, top) = (1 << (bits - 1), (1i32 << bits) - 1);
    let mut wrong = 0i32;
    for y in 0..height {
        if y == 0 {
            plane.first_row(&mut row)?;
        } else {
            plane.rows(&up, &mut row)?;
        }
        if plane.bits.used() > data.len() {
            return None;
        }
        let mut to = out.0.add(part.first as usize + y * 2 * stride);
        for &v in &row[1..=width] {
            let v = v.wrapping_add(middle);
            wrong |= v & !top;
            *to = v as u16;
            to = to.wrapping_add(2);
        }
        std::mem::swap(&mut up, &mut row);
    }
    (wrong == 0 && plane.bits.used() == data.len()).then_some(())
}

/// Decodes `parts` into `out`, `rows` rows of `stride` samples.
/// `whole` is 1 if every part fitted its data exactly.
///
/// # Safety
/// `data` has `size` bytes, `parts` `count` entries, `out` `stride * rows` u16
/// and `whole` one u32. No two parts share a sample; nothing else uses `out`.
#[no_mangle]
pub unsafe extern "C" fn rv_canon_crx_decode(
    data: *const u8, size: usize, parts: *const Part, count: usize,
    out: *mut u16, stride: usize, rows: usize, bits: u32, whole: *mut u32, threads: u32,
) -> i32 {
    if data.is_null() || parts.is_null() || out.is_null() || whole.is_null() || !(8..=16).contains(&bits) {
        return -1;
    }
    let Some(samples) = stride.checked_mul(rows).filter(|&n| n > 0 && n <= 1 << 30) else {
        return -1;
    };
    let data = slice::from_raw_parts(data, size);
    let parts = slice::from_raw_parts(parts, count);
    let mut total = 0usize;
    for part in parts {
        let end = part.start.checked_add(part.size);
        let (w, h, first) = (part.width as usize, part.height as usize, part.first as usize);
        if end.is_none_or(|end| end > size as u64)
            || w == 0 || h == 0 || w > stride || h > rows || first >= samples
            || first % stride + 2 * (w - 1) >= stride
            || first / stride + 2 * (h - 1) >= rows
        {
            return -1;
        }
        total += w * h;
    }
    // Every sample of `out` gets a value: the parts do not overlap.
    if total != samples {
        return -1;
    }
    let good = AtomicBool::new(true);
    let to = Out(out);
    let one = |part: &Part| {
        let from = part.start as usize;
        if decode_part(&data[from..from + part.size as usize], part, &to, stride, bits).is_none() {
            good.store(false, Ordering::Relaxed);
        }
    };
    let pieces = if threads == 1 { 1 } else { count };
    scope(|jobs| {
        for part in parts {
            let one = &one;
            dispatch(jobs, pieces, move || one(part));
        }
    });
    *whole = good.load(Ordering::Relaxed) as u32;
    0
}
