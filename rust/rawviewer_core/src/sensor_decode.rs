//! Reading compressed sensor data: Sony's 8-bit ARW and Nikon's lossless NEF
//! (see `src/sensor_decode.py`). Output is every sample of the sensor, as
//! LibRaw's `raw_image`. Damaged Nikon data is refused, not guessed at.
use super::mask_kernels::{plane_len, rows};
use super::{dispatch, resolve_threads, scope};
use std::slice;

/// Sony packs 16 samples of one colour in 16 bytes: the largest, the smallest,
/// where those two are, and 7 bits for each other sample. Two blocks, for the
/// even and the odd columns, cover 32 columns.
///
/// `curve` turns the 11-bit values into the camera's 14-bit ones.
/// # Safety
/// `data` holds `w * h` bytes, `curve` 2048 values and `out` `w * h`.
#[no_mangle]
pub unsafe extern "C" fn rv_sony_packed_decode(
    data: *const u8, w: usize, h: usize, curve: *const u16, out: *mut u16, threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else { return -1 };
    if data.is_null() || curve.is_null() || out.is_null() || w % 32 != 0 {
        return -1;
    }
    let data = slice::from_raw_parts(data, n);
    let curve = &*(curve as *const [u16; 2048]);
    rows(slice::from_raw_parts_mut(out, n), w, threads, |first, part| {
        for (k, line) in part.chunks_exact_mut(w).enumerate() {
            let src = &data[(first + k) * w..][..w];
            for (x, px) in line.chunks_exact_mut(32).enumerate() {
                for odd in 0..2 {
                    let at = x * 32 + odd * 16;
                    // The rest of the row: a block without a separate largest
                    // and smallest needs 7 bits more than it has.
                    sony_block(&src[at..], curve, px, odd);
                }
            }
        }
    });
    0
}

#[inline(always)]
fn sony_block(src: &[u8], curve: &[u16; 2048], px: &mut [u16], odd: usize) {
    let mut block = [0u8; 16];
    block.copy_from_slice(&src[..16]);
    let mut bits = u128::from_le_bytes(block);
    let head = bits as u32;
    let (max, min) = ((head & 0x7ff) as i32, (head >> 11 & 0x7ff) as i32);
    let (at_max, at_min) = ((head >> 22 & 15) as usize, (head >> 26 & 15) as usize);
    let shift = (0..4).find(|s| (0x80 << s) > max - min).unwrap_or(4);
    bits >>= 30;
    if at_max == at_min {
        bits |= (src.get(16).copied().unwrap_or(0) as u128) << 98;
    }
    for i in 0..16 {
        let v = if i == at_max {
            max
        } else if i == at_min {
            min
        } else {
            let v = (((bits as i32) & 0x7f) << shift) + min;
            bits >>= 7;
            v.min(0x7ff)
        };
        px[i * 2 + odd] = curve[(v & 0x7ff) as usize];
    }
}

/// Bits looked up at once; a longer code and value takes the slow way.
const PEEK: u32 = 14;
/// The longest code. With 14 bits of difference two still fit in one window.
const LONGEST: u32 = 10;
/// Samples of each piece whose place is kept, to find where pieces meet.
const MARKS: usize = 4096;

/// Nikon's code: how many bits the difference has, then those bits.
struct Codes {
    /// Per 14 bits: difference << 8 | bits used, or 0 when they do not fit.
    whole: Vec<i32>,
    /// Per 10 bits: bits of the difference << 8 | length of the code.
    start: [u32; 1 << LONGEST],
}

impl Codes {
    /// `codes` and `lengths` by bits of the difference. None unless every
    /// run of bits is a code, which the decoder relies on.
    fn new(codes: &[u32; 32], lengths: &[u32; 32], sample_bits: u32) -> Option<Self> {
        let mut start = [0u32; 1 << LONGEST];
        for (n, (&code, &len)) in codes.iter().zip(lengths).enumerate() {
            if len == 0 {
                continue;
            }
            if len > LONGEST || n as u32 > sample_bits || code >> len != 0 {
                return None;
            }
            for i in 0..1usize << (LONGEST - len) {
                let slot = &mut start[(code as usize) << (LONGEST - len) | i];
                if *slot != 0 {
                    return None;
                }
                *slot = (n as u32) << 8 | len;
            }
        }
        if start.contains(&0) {
            return None;
        }
        let whole = (0..1u64 << PEEK)
            .map(|i| {
                let (d, used) = Self::slow(&start, i << (64 - PEEK));
                if used <= PEEK { d << 8 | used as i32 } else { 0 }
            })
            .collect();
        Some(Self { whole, start })
    }

    #[inline(always)]
    fn slow(start: &[u32; 1 << LONGEST], window: u64) -> (i32, u32) {
        let e = start[(window >> (64 - LONGEST)) as usize];
        let (n, len) = (e >> 8, e & 255);
        if n == 0 {
            return (0, len);
        }
        let v = ((window << len) >> (64 - n)) as i32;
        // A leading 0 marks a negative difference, stored one lower.
        (if v >> (n - 1) == 0 { v - (1 << n) + 1 } else { v }, len + n)
    }

    /// The difference at the top of `window`, and the bits it took (at most 24).
    #[inline(always)]
    fn read(&self, window: u64) -> (i32, u32) {
        let e = self.whole[(window >> (64 - PEEK)) as usize];
        if e != 0 { (e >> 8, (e & 255) as u32) } else { Self::slow(&self.start, window) }
    }
}

/// At least 57 bits from bit `at` on; zeros after the end.
#[inline(always)]
fn window(data: &[u8], at: usize) -> u64 {
    let byte = at / 8;
    let word = match data.get(byte..byte + 8) {
        Some(b) => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        None => {
            let mut b = [0u8; 8];
            for (o, v) in b.iter_mut().zip(data.get(byte..).unwrap_or(&[])) {
                *o = *v;
            }
            u64::from_be_bytes(b)
        }
    };
    word << (at % 8)
}

/// Differences read from one part of the data.
#[derive(Default)]
struct Piece {
    diffs: Vec<i16>,
    /// The bit each of the first differences starts at.
    marks: Vec<usize>,
    /// The bit after the last one.
    end: usize,
}

impl Piece {
    /// Reads from bit `at` until bit `stop` is reached, but not past `most` differences.
    fn read(data: &[u8], codes: &Codes, mut at: usize, stop: usize, most: usize) -> Self {
        let mut p = Piece { diffs: Vec::with_capacity(((stop.saturating_sub(at)) / 5).min(most)), ..Self::default() };
        while at < stop && p.diffs.len() < most.min(MARKS) {
            p.marks.push(at);
            let (d, used) = codes.read(window(data, at));
            p.diffs.push(d as i16);
            at += used as usize;
        }
        // Two at a time from each 57 bits.
        while at + 24 < stop && p.diffs.len() + 2 <= most {
            let bits = window(data, at);
            let (a, m) = codes.read(bits);
            let (b, n) = codes.read(bits << m);
            p.diffs.extend_from_slice(&[a as i16, b as i16]);
            at += (m + n) as usize;
        }
        while at < stop && p.diffs.len() < most {
            let (d, used) = codes.read(window(data, at));
            p.diffs.push(d as i16);
            at += used as usize;
        }
        p.end = at;
        p
    }
}

/// `result` becomes 1 when the data is whole, 0 when it is damaged: a sample
/// not below `limit`, or more or fewer bits than the picture needs. Lossy
/// photos have a `curve` of `limit` values that turns samples into real ones.
///
/// Nikon has one way only to write a picture, so data that passes would also
/// be written again from the samples bit for bit.
///
/// # Safety
/// `data` holds `size` bytes, `start` 4 samples (rows 0 and 1, columns 0 and
/// 1), `codes` and `lengths` 32 values each, `curve` nothing or `limit`
/// values, `out` `w * h`, `result` 1.
#[no_mangle]
pub unsafe extern "C" fn rv_nikon_lossless_decode(
    data: *const u8, size: usize, w: usize, h: usize, start: *const u16, codes: *const u32, lengths: *const u32,
    sample_bits: u32, curve: *const u16, limit: u32, out: *mut u16, result: *mut u32, threads: u32,
) -> i32 {
    let Some(n) = plane_len(h, w) else { return -1 };
    if data.is_null() || start.is_null() || codes.is_null() || lengths.is_null() || out.is_null() || result.is_null() {
        return -1;
    }
    if limit == 0 || limit > 1 << sample_bits.min(14) {
        return -1;
    }
    if w < 2 || size == 0 || size > isize::MAX as usize / 8 || !(8..=14).contains(&sample_bits) {
        return -1;
    }
    let Some(codes) = Codes::new(&*(codes as *const [u32; 32]), &*(lengths as *const [u32; 32]), sample_bits) else {
        return -1;
    };
    let data = slice::from_raw_parts(data, size);
    let start = &*(start as *const [u16; 4]);
    let out = slice::from_raw_parts_mut(out, n);
    let curve = (!curve.is_null()).then(|| slice::from_raw_parts(curve, limit as usize));
    *result = nikon(data, w, h, start, &codes, curve, limit, out, threads) as u32;
    0
}

#[allow(clippy::too_many_arguments)]
fn nikon(
    data: &[u8], w: usize, h: usize, start: &[u16; 4], codes: &Codes, curve: Option<&[u16]>, limit: u32, out: &mut [u16],
    threads: u32,
) -> bool {
    let (total, bits) = (w * h, data.len() * 8);
    // Each piece starts at a guessed bit. The code falls into step with the
    // real one after a few samples, from wherever it starts.
    let count = resolve_threads(threads, data.len() / 65536);
    let edge = |k: usize| data.len() * k / count * 8;
    let mut pieces: Vec<Piece> = Vec::new();
    pieces.resize_with(count, Piece::default);
    scope(|jobs| {
        for (k, piece) in pieces.iter_mut().enumerate() {
            dispatch(jobs, count, move || *piece = Piece::read(data, codes, edge(k), edge(k + 1), total));
        }
    });

    // Join them: the end of one is where the next really starts.
    let mut parts: Vec<(Vec<i16>, usize)> = Vec::with_capacity(count * 2);
    let (mut have, mut at) = (0usize, 0usize);
    for (k, piece) in pieces.into_iter().enumerate() {
        let stop = edge(k + 1);
        let mut lead = Vec::new();
        let mut meet = None;
        while at < stop && lead.len() < MARKS {
            meet = piece.marks.binary_search(&at).ok();
            if meet.is_some() {
                break;
            }
            let (d, used) = codes.read(window(data, at));
            lead.push(d as i16);
            at += used as usize;
        }
        have += lead.len();
        parts.push((lead, 0));
        if let Some(i) = meet {
            have += piece.diffs.len() - i;
            at = piece.end;
            parts.push((piece.diffs, i));
        } else if at < stop {
            let rest = Piece::read(data, codes, at, stop, total);
            have += rest.diffs.len();
            at = rest.end;
            parts.push((rest.diffs, 0));
        }
        if have > total + 8 {
            return false;
        }
    }
    if have < total {
        return false;
    }
    // Spare bits at the end can look like a few more samples.
    for _ in total..have {
        while parts.last().is_some_and(|(d, from)| d.len() <= *from) {
            parts.pop();
        }
        let Some(d) = parts.last_mut().and_then(|(d, _)| d.pop()) else { return false };
        let n = 32 - (d as i32).unsigned_abs().leading_zeros();
        let Some(e) = codes.start.iter().find(|e| *e >> 8 == n) else { return false };
        at -= (n + (e & 255)) as usize;
    }
    if at > bits || at.div_ceil(8) != data.len() {
        return false;
    }

    // (first sample, differences) of each part, and a way to walk from any sample.
    let mut spans: Vec<(usize, &[i16])> = Vec::with_capacity(parts.len());
    let mut first = 0;
    for (d, from) in &parts {
        let d = &d[*from..];
        if !d.is_empty() {
            spans.push((first, d));
            first += d.len();
        }
    }
    let spans = &spans[..];
    let from = |i: usize| {
        let s = spans.partition_point(|(first, _)| *first <= i) - 1;
        (s, i - spans[s].0)
    };

    // The first two samples of a row continue from the row two above.
    let mut heads = vec![[0i32; 2]; h];
    for y in 0..h {
        let (mut s, mut i) = from(y * w);
        for c in 0..2 {
            if i == spans[s].1.len() {
                (s, i) = (s + 1, 0);
            }
            let above = if y < 2 { start[y * 2 + c] as i32 } else { heads[y - 2][c] };
            heads[y][c] = above + spans[s].1[i] as i32;
            // Damage can add up without end; one wrong sample is enough.
            if heads[y][c] as u32 >= limit {
                return false;
            }
            i += 1;
        }
    }
    let count = resolve_threads(threads, total / 65536).min(h);
    let per = h.div_ceil(count);
    let mut stray = vec![0u32; h.div_ceil(per)];
    let heads = &heads[..];
    scope(|jobs| {
        for ((k, part), stray) in out.chunks_mut(per * w).enumerate().zip(stray.iter_mut()) {
            let from = &from;
            dispatch(jobs, count, move || {
                for (r, line) in part.chunks_exact_mut(w).enumerate() {
                    let y = k * per + r;
                    let (mut s, mut i) = from(y * w);
                    // Cancels out against the first two differences added below.
                    let mut last = [0i32; 2];
                    let mut x = 0;
                    while x < w {
                        let d = &spans[s].1[i..];
                        let n = d.len().min(w - x);
                        let (d, line) = (&d[..n], &mut line[x..x + n]);
                        let mut seen = 0u32;
                        if x == 0 && n >= 2 {
                            last = [heads[y][0] - d[0] as i32, heads[y][1] - d[1] as i32];
                        } else if x < 2 {
                            // A part so short that the row starts in two of them.
                            for (j, o) in line.iter_mut().enumerate() {
                                let c = (x + j) & 1;
                                last[c] = if x + j < 2 { heads[y][c] } else { last[c] + d[j] as i32 };
                                seen = seen.max(last[c] as u32);
                                *o = last[c] as u16;
                            }
                            *stray = seen.max(*stray);
                            (s, i, x) = (s + 1, 0, x + n);
                            continue;
                        }
                        let (mut a, mut b) = (last[x & 1], last[(x & 1) ^ 1]);
                        for (o, d) in line.chunks_exact_mut(2).zip(d.chunks_exact(2)) {
                            a += d[0] as i32;
                            b += d[1] as i32;
                            seen = seen.max((a as u32).max(b as u32));
                            o[0] = a as u16;
                            o[1] = b as u16;
                        }
                        if n % 2 == 1 {
                            a += d[n - 1] as i32;
                            seen = seen.max(a as u32);
                            line[n - 1] = a as u16;
                        }
                        last[x & 1] = a;
                        last[(x & 1) ^ 1] = b;
                        *stray = seen.max(*stray);
                        (s, i, x) = (s + 1, 0, x + n);
                    }
                    if let Some(curve) = curve {
                        for o in line.iter_mut() {
                            *o = curve.get(*o as usize).copied().unwrap_or(0);
                        }
                    }
                }
            });
        }
    });
    stray.iter().all(|v| *v < limit)
}

/// Nikon's uncompressed 14-bit samples: four in every seven bytes, lowest bits
/// first, in rows of `row_bytes`.
/// # Safety
/// `data` holds `h * row_bytes` bytes and `out` `w * h`.
#[no_mangle]
pub unsafe extern "C" fn rv_unpack_14_bit(
    data: *const u8, row_bytes: usize, w: usize, h: usize, out: *mut u16, threads: u32,
) -> i32 {
    let (Some(n), Some(size)) = (plane_len(h, w), plane_len(h, row_bytes)) else { return -1 };
    if data.is_null() || out.is_null() || w % 4 != 0 || row_bytes < w / 4 * 7 {
        return -1;
    }
    let data = slice::from_raw_parts(data, size);
    rows(slice::from_raw_parts_mut(out, n), w, threads, |first, part| {
        for (k, line) in part.chunks_exact_mut(w).enumerate() {
            let src = &data[(first + k) * row_bytes..][..w / 4 * 7];
            for (o, b) in line.chunks_exact_mut(4).zip(src.chunks_exact(7)) {
                let v = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], 0]);
                for (i, o) in o.iter_mut().enumerate() {
                    *o = (v >> (14 * i)) as u16 & 0x3fff;
                }
            }
        }
    });
    0
}
