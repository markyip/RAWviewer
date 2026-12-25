//! Lossless JPEG (ITU T.81, process 14), as DNG files use it for sensor data:
//! one JPEG per tile, so tiles are read side by side.
use super::mask_kernels::plane_len;
use super::{dispatch, resolve_threads, scope};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Bits looked up at once; longer codes take the slow way.
const PEEK: u32 = 11;

struct Huffman {
    /// Per 11 bits: difference << 8 | bits used, or 0 when they do not fit.
    whole: Vec<i32>,
    /// First code past those of each length, and what to add for the place in `sizes`.
    past: [u32; 17],
    shift: [i32; 17],
    sizes: Vec<u8>,
}

impl Huffman {
    fn new(counts: &[u8], sizes: &[u8]) -> Option<Self> {
        let mut h = Self { whole: vec![0; 1 << PEEK], past: [0; 17], shift: [0; 17], sizes: sizes.to_vec() };
        let (mut code, mut k) = (0u32, 0i32);
        for len in 1..=16 {
            code <<= 1;
            h.shift[len] = k - code as i32;
            code += counts[len - 1] as u32;
            k += counts[len - 1] as i32;
            h.past[len] = code;
            if code > 1 << len {
                return None;
            }
        }
        if sizes.iter().any(|s| *s > 16) {
            return None;
        }
        for i in 0..1u64 << PEEK {
            if let Some((d, used)) = h.slow(i << (64 - PEEK)) {
                if used <= PEEK {
                    h.whole[i as usize] = d << 8 | used as i32;
                }
            }
        }
        Some(h)
    }

    /// None when the bits are not a code.
    fn slow(&self, window: u64) -> Option<(i32, u32)> {
        let len = (1..=16).find(|l| ((window >> (64 - l)) as u32) < self.past[*l])?;
        let n = *self.sizes.get(((window >> (64 - len)) as i32 + self.shift[len]) as usize)? as u32;
        let len = len as u32;
        match n {
            0 => Some((0, len)),
            16 => Some((32768, len)),
            _ => {
                let v = ((window << len) >> (64 - n)) as i32;
                Some((if v >> (n - 1) == 0 { v - (1 << n) + 1 } else { v }, len + n))
            }
        }
    }
}

/// The coded bits, without the zero byte that follows each 0xff.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    acc: u64,
    have: u32,
    /// Bits made up after the end.
    beyond: u32,
}

impl Bits<'_> {
    /// Leaves at least 32 bits, at the top of `acc`.
    #[inline(always)]
    fn fill(&mut self) {
        if self.have >= 32 {
            return;
        }
        if let Some(b) = self.data.get(self.at..self.at + 4) {
            let word = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            // No byte is 0xff.
            if (!word).wrapping_sub(0x0101_0101) & word & 0x8080_8080 == 0 {
                self.acc |= (word as u64) << (32 - self.have);
                self.have += 32;
                self.at += 4;
                return;
            }
        }
        while self.have <= 56 {
            let b = match self.data.get(self.at) {
                Some(0xff) if self.data.get(self.at + 1) == Some(&0) => {
                    self.at += 2;
                    0xff
                }
                Some(b) if *b != 0xff => {
                    self.at += 1;
                    *b
                }
                _ => {
                    self.beyond += 8;
                    0
                }
            };
            self.acc |= (b as u64) << (56 - self.have);
            self.have += 8;
        }
    }

    #[inline(always)]
    fn difference(&mut self, h: &Huffman) -> Option<i32> {
        self.fill();
        let e = h.whole[(self.acc >> (64 - PEEK)) as usize];
        let (d, used) = if e != 0 { (e >> 8, (e & 255) as u32) } else { h.slow(self.acc)? };
        self.acc <<= used;
        self.have -= used;
        Some(d)
    }
}

fn be16(d: &[u8], at: usize) -> Option<usize> {
    Some((*d.get(at)? as usize) << 8 | *d.get(at + 1)? as usize)
}

/// Reads one JPEG of `w` by `h` samples, components counted as columns, into
/// `out`. None when it is damaged or of a kind DNG files do not use.
fn read(data: &[u8], w: usize, h: usize, out: &mut [u16]) -> Option<()> {
    if be16(data, 0)? != 0xffd8 {
        return None;
    }
    let mut tables: [Option<Huffman>; 4] = [None, None, None, None];
    let (mut at, mut parts, mut bits) = (2, 0, 0u32);
    let (ids, predictor) = loop {
        let (marker, size) = (be16(data, at)?, be16(data, at + 2)?);
        let body = data.get(at + 4..at + 2 + size)?;
        at += 2 + size;
        match marker {
            0xffc3 => {
                bits = *body.first()? as u32;
                parts = *body.get(5)? as usize;
                if !(1..=4).contains(&parts) || !(2..=16).contains(&bits) {
                    return None;
                }
                if be16(body, 1)? != h || be16(body, 3)? * parts != w {
                    return None;
                }
                // Every component at full size.
                if (0..parts).any(|c| body.get(7 + 3 * c) != Some(&0x11)) {
                    return None;
                }
            }
            0xffc4 => {
                let mut b = body;
                while !b.is_empty() {
                    let counts = b.get(1..17)?;
                    let n: usize = counts.iter().map(|c| *c as usize).sum();
                    let slot = tables.get_mut(b[0] as usize)?;
                    *slot = Some(Huffman::new(counts, b.get(17..17 + n)?)?);
                    b = &b[17 + n..];
                }
            }
            0xffda => {
                if parts == 0 || *body.first()? as usize != parts || body.len() != 4 + 2 * parts {
                    return None;
                }
                let ids: Vec<usize> = (0..parts).map(|c| (body[2 + 2 * c] >> 4) as usize).collect();
                // No point transform.
                if body[3 + 2 * parts] != 0 {
                    return None;
                }
                break (ids, body[1 + 2 * parts]);
            }
            0xffdd if be16(body, 0)? != 0 => return None, // restarts
            0xffc0..=0xffcf => return None,
            0xff01..=0xfffe => {}
            _ => return None,
        }
    };
    let tables: Vec<&Huffman> = ids.iter().map(|i| tables.get(*i)?.as_ref()).collect::<Option<_>>()?;
    let mut coded = Bits { data, at, acc: 0, have: 0, beyond: 0 };
    let mut seen = 0u16;
    for y in 0..h {
        let (above, line) = out.split_at_mut(y * w);
        let line = &mut line[..w];
        let above = if y > 0 { &above[(y - 1) * w..] } else { above };
        for c in 0..parts {
            let first = if y > 0 { above[c] } else { 1 << (bits - 1) };
            line[c] = first.wrapping_add(coded.difference(tables[c])? as u16);
        }
        if y == 0 || predictor == 1 {
            // By far the usual case.
            if let [t, u] = tables[..] {
                let (mut a, mut b) = (line[0], line[1]);
                for px in line[2..].chunks_exact_mut(2) {
                    a = a.wrapping_add(coded.difference(t)? as u16);
                    b = b.wrapping_add(coded.difference(u)? as u16);
                    px[0] = a;
                    px[1] = b;
                }
            } else {
                for x in parts..w {
                    line[x] = line[x - parts].wrapping_add(coded.difference(tables[x % parts])? as u16);
                }
            }
        } else {
            for x in parts..w {
                let (a, b, c) = (line[x - parts] as i32, above[x] as i32, above[x - parts] as i32);
                let guess = match predictor {
                    2 => b,
                    3 => c,
                    4 => a + b - c,
                    5 => a + ((b - c) >> 1),
                    6 => b + ((a - c) >> 1),
                    7 => (a + b) >> 1,
                    _ => return None,
                };
                line[x] = (guess + coded.difference(tables[x % parts])?) as u16;
            }
        }
        seen |= line.iter().fold(0, |s, v| s | v);
    }
    // Whole when no bit was made up, at most a byte is left over, and the
    // picture's end follows.
    let spare = coded.have.checked_sub(coded.beyond)?;
    (spare < 8 && seen as u32 >> bits == 0 && be16(data, coded.at)? == 0xffd9).then_some(())
}

#[derive(Clone, Copy)]
struct Out(*mut u16);
// Tiles do not overlap.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// Tiles of `tw` by `th` in reading order; those at the right and the bottom
/// reach past the picture. Strips are tiles as wide as the picture.
/// `result` becomes 1 when every tile is whole, else 0.
/// # Safety
/// `data` holds `size` bytes, `starts` and `sizes` one value per tile, `out`
/// `w * h`, `result` 1.
#[no_mangle]
pub unsafe extern "C" fn rv_lossless_jpeg_tiles(
    data: *const u8, size: usize, starts: *const u64, sizes: *const u64, tiles: usize, tw: usize, th: usize, w: usize,
    h: usize, out: *mut u16, result: *mut u32, threads: u32,
) -> i32 {
    if data.is_null() || starts.is_null() || sizes.is_null() || out.is_null() || result.is_null() {
        return -1;
    }
    let (Some(_), Some(room)) = (plane_len(h, w), plane_len(th, tw)) else { return -1 };
    if tw < 4 || w.div_ceil(tw).checked_mul(h.div_ceil(th)) != Some(tiles) {
        return -1;
    }
    let data = slice::from_raw_parts(data, size);
    let (starts, sizes) = (slice::from_raw_parts(starts, tiles), slice::from_raw_parts(sizes, tiles));
    let out = Out(out);
    let across = w.div_ceil(tw);
    let pieces = resolve_threads(threads, tiles);
    let (next, good) = (AtomicUsize::new(0), AtomicBool::new(true));
    scope(|jobs| {
        for _ in 0..pieces {
            let (next, good) = (&next, &good);
            dispatch(jobs, pieces, move || {
                let out = out;
                let mut tile = vec![0u16; room];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= tiles || !good.load(Ordering::Relaxed) {
                        return;
                    }
                    let end = starts[i].checked_add(sizes[i]);
                    let coded = end.and_then(|end| data.get(starts[i] as usize..end as usize));
                    if coded.and_then(|coded| read(coded, tw, th, &mut tile)).is_none() {
                        return good.store(false, Ordering::Relaxed);
                    }
                    let (y0, x0) = (i / across * th, i % across * tw);
                    let n = tw.min(w - x0);
                    for y in 0..th.min(h - y0) {
                        // SAFETY: inside the picture, and in no other tile.
                        let line = slice::from_raw_parts_mut(out.0.add((y0 + y) * w + x0), n);
                        line.copy_from_slice(&tile[y * tw..][..n]);
                    }
                }
            });
        }
    });
    *result = good.load(Ordering::Relaxed) as u32;
    0
}
