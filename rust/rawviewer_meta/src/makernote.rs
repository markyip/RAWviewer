//! Focus MakerNote fields, using public tag layouts.
//! Offsets are interpreted from the maker header, not from Exiv2 source.

use crate::bytes::Endian;
use crate::tiff::{ascii_text, entry_u32, format_entry, read_ifd, Entry};
use std::collections::{BTreeMap, HashMap};

pub fn decode_makernote(
    make: &str,
    parent: &[u8],
    parent_endian: Endian,
    note_off: usize,
    note: &[u8],
) -> HashMap<String, String> {
    let make_u = make.to_ascii_uppercase();
    if make_u.contains("CANON") {
        decode_canon(parent, parent_endian, note_off, note)
    } else if make_u.contains("NIKON") {
        decode_nikon(note)
    } else if make_u.contains("SONY") {
        decode_sony(parent, parent_endian, note_off, note)
    } else if make_u.contains("FUJI") {
        decode_fuji(note)
    } else if make_u.contains("PANASONIC") {
        decode_panasonic(parent, note_off, note)
    } else if make_u.contains("OLYMPUS") || make_u.contains("OM DIGITAL") || make_u.contains("OM SYSTEM")
    {
        decode_olympus(note)
    } else {
        HashMap::new()
    }
}

fn decode_canon(parent: &[u8], endian: Endian, note_off: usize, note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let standalone = note.starts_with(b"II") || note.starts_with(b"MM");
    let src = if standalone { note } else { parent };
    let base_endian = if src.starts_with(b"MM") {
        Endian::Big
    } else if src.starts_with(b"II") {
        Endian::Little
    } else {
        endian
    };
    let ifd = if standalone {
        if src.len() < 8 {
            return out;
        }
        base_endian.u32(&src[4..8]) as usize
    } else {
        note_off
    };
    let Ok((entries, _)) = read_ifd(src, ifd, base_endian, 0) else {
        return out;
    };
    if let Some(af) = entries.get(&0x0012) {
        emit_canon_afinfo(&mut out, af, base_endian, false);
    }
    if let Some(af) = entries.get(&0x0026).or_else(|| entries.get(&0x003c)) {
        emit_canon_afinfo(&mut out, af, base_endian, true);
    }
    out
}

fn emit_canon_afinfo(out: &mut HashMap<String, String>, entry: &Entry, endian: Endian, v2: bool) {
    let shorts = shorts_of(entry, endian);
    if shorts.len() < 8 {
        return;
    }
    let (num_at, width_at, height_at, img_w, img_h, area_w, area_h) = if v2 {
        (2usize, 8usize, 9usize, 6usize, 7usize, 8usize, 9usize)
    } else {
        (0usize, 6usize, 7usize, 4usize, 5usize, 6usize, 7usize)
    };
    let _ = (width_at, height_at);
    let n = shorts.get(num_at).copied().unwrap_or(0).max(0) as usize;
    if n == 0 || n > 256 {
        return;
    }
    let put = |out: &mut HashMap<String, String>, key: &str, v: i16| {
        out.insert(format!("Exif.Canon.{key}"), v.to_string());
    };
    put(out, "AFImageWidth", shorts[img_w]);
    put(out, "AFImageHeight", shorts[img_h]);
    let widths_at = if v2 { 8 } else { 6 };
    let heights_at = widths_at + n;
    let xs_at = heights_at + n;
    let ys_at = xs_at + n;
    if ys_at + n > shorts.len() {
        // Fall back to the older fixed layout used when arrays are length 1.
        if shorts.len() > area_h {
            put(out, if v2 { "AFAreaWidths" } else { "AFAreaWidth" }, shorts[area_w]);
            put(out, if v2 { "AFAreaHeights" } else { "AFAreaHeight" }, shorts[area_h]);
        }
        return;
    }
    let join = |from: usize| {
        shorts[from..from + n]
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    if v2 {
        out.insert("Exif.Canon.AFAreaWidths".into(), join(widths_at));
        out.insert("Exif.Canon.AFAreaHeights".into(), join(heights_at));
    } else {
        out.insert("Exif.Canon.AFAreaWidth".into(), join(widths_at));
        out.insert("Exif.Canon.AFAreaHeight".into(), join(heights_at));
    }
    out.insert("Exif.Canon.AFAreaXPositions".into(), join(xs_at));
    out.insert("Exif.Canon.AFAreaYPositions".into(), join(ys_at));
}

fn decode_nikon(note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let (ifd, endian, base) = if note.starts_with(b"Nikon\0") && note.len() > 18 {
        let endian = if &note[10..12] == b"MM" {
            Endian::Big
        } else {
            Endian::Little
        };
        let ifd = 10 + endian.u32(&note[14..18]) as usize;
        (ifd, endian, 10usize)
    } else {
        (0usize, Endian::Little, 0usize)
    };
    let Ok((entries, _)) = read_ifd(note, ifd, endian, base) else {
        return out;
    };
    if let Some(af) = entries.get(&0x00b7) {
        let dec = af
            .data
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        out.insert("Exif.Nikon3.AFInfo2".into(), dec);
        emit_nikon_cdaf(&mut out, &af.data, endian);
    }
    if let Some(af) = entries.get(&0x0088) {
        out.insert(
            "Exif.Nikon3.AFInfo".into(),
            af.data.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(" "),
        );
    }
    out
}

fn emit_nikon_cdaf(out: &mut HashMap<String, String>, blob: &[u8], endian: Endian) {
    if blob.len() < 8 {
        return;
    }
    let ver = std::str::from_utf8(&blob[..4]).unwrap_or("");
    let at = match ver {
        "0100" => 16,
        "0101" => 70,
        "0300" => 42,
        "0400" => 62,
        _ => return,
    };
    if at + 12 > blob.len() {
        return;
    }
    let rd = |o: usize| endian.u16(&blob[o..o + 2]);
    // Nikon AFInfo2 stores these fields little-endian even when the note is otherwise tagged.
    let le = Endian::Little;
    let rd = |o: usize| le.u16(&blob[o..o + 2]);
    let _ = rd;
    let w = le.u16(&blob[at..at + 2]);
    let h = le.u16(&blob[at + 2..at + 4]);
    let x = le.u16(&blob[at + 4..at + 6]);
    let y = le.u16(&blob[at + 6..at + 8]);
    let aw = le.u16(&blob[at + 8..at + 10]);
    let ah = le.u16(&blob[at + 10..at + 12]);
    if w >= 160 && h >= 120 && aw >= 2 && ah >= 2 {
        out.insert("Exif.Nikon3.AFImageWidth".into(), w.to_string());
        out.insert("Exif.Nikon3.AFImageHeight".into(), h.to_string());
        out.insert("Exif.Nikon3.AFAreaXPosition".into(), x.to_string());
        out.insert("Exif.Nikon3.AFAreaYPosition".into(), y.to_string());
        out.insert("Exif.Nikon3.AFAreaWidth".into(), aw.to_string());
        out.insert("Exif.Nikon3.AFAreaHeight".into(), ah.to_string());
    }
    let _ = endian;
}

fn decode_sony(parent: &[u8], endian: Endian, note_off: usize, note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let ifd = if note.starts_with(b"SONY") { 12 } else { 0 };
    // Sony value offsets are usually absolute in the parent TIFF.
    let parsed = read_ifd(parent, note_off + ifd, endian, 0)
        .or_else(|_| read_ifd(note, ifd, endian, 0));
    let Ok((entries, _)) = parsed else {
        return out;
    };
    let take = |tag: u16, name: &str, out: &mut HashMap<String, String>| {
        if let Some(e) = entries.get(&tag) {
            let text = format_entry(e, endian);
            if !text.is_empty() {
                out.insert(format!("Exif.Sony2.{name}"), text.clone());
                out.insert(format!("Exif.Sony1.{name}"), text);
            }
        }
    };
    take(0x2002, "Rating", &mut out);
    take(0x201d, "FlexibleSpotPosition", &mut out);
    take(0x2027, "FocusLocation", &mut out);
    take(0x2037, "FocusFrameSize", &mut out);
    take(0x204a, "FocusLocation2", &mut out);
    out
}

fn decode_fuji(note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if note.len() < 12 || !note.starts_with(b"FUJIFILM") {
        return out;
    }
    let endian = Endian::Little;
    let ifd = endian.u32(&note[8..12]) as usize;
    let Ok((entries, _)) = read_ifd(note, ifd, endian, 0) else {
        return out;
    };
    if let Some(fp) = entries.get(&0x1023) {
        let text = format_entry(fp, endian);
        if !text.is_empty() {
            out.insert("Exif.Fujifilm.FocusPoint".into(), text.clone());
            out.insert("Exif.Fujifilm.FocusPixel".into(), text);
        }
    }
    out
}

fn decode_panasonic(parent: &[u8], note_off: usize, note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let ifd = if note.starts_with(b"Panasonic") { 12 } else { 0 };
    let endian = Endian::Little;
    // Real Panasonic files store value offsets against the parent TIFF.
    // Synthetic notes keep those offsets inside the MakerNote itself.
    let parent_af = note_off
        .checked_add(ifd)
        .and_then(|at| read_ifd(parent, at, endian, 0).ok())
        .and_then(|(entries, _)| panasonic_af_text(entries.get(&0x004d), endian));
    let note_af = read_ifd(note, ifd, endian, 0)
        .ok()
        .and_then(|(entries, _)| panasonic_af_text(entries.get(&0x004d), endian));
    let text = match (&parent_af, &note_af) {
        (Some(parent), _) if panasonic_af_usable(parent) => parent_af,
        (_, Some(note)) if panasonic_af_usable(note) => note_af,
        (Some(_), _) => parent_af,
        _ => note_af,
    };
    if let Some(text) = text {
        if !text.is_empty() {
            out.insert("Exif.Panasonic.AFPointPosition".into(), text);
        }
    }
    out
}

fn panasonic_af_text(entry: Option<&Entry>, endian: Endian) -> Option<String> {
    let text = format_entry(entry?, endian);
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn panasonic_af_usable(text: &str) -> bool {
    let mut parts = text.split_whitespace();
    let Some(x) = parts.next() else {
        return false;
    };
    let Some(y) = parts.next() else {
        return false;
    };
    rational_nonzero(x) && rational_nonzero(y)
}

fn rational_nonzero(part: &str) -> bool {
    let Some((num, den)) = part.split_once('/') else {
        return part.parse::<f64>().map(|v| v > 0.0 && v <= 1.0).unwrap_or(false);
    };
    let Ok(n) = num.parse::<i64>() else {
        return false;
    };
    let Ok(d) = den.parse::<i64>() else {
        return false;
    };
    // Camera AF points are normalized rationals such as 184/256 or 512/1024.
    d > 0 && d <= 65535 && n > 0 && n <= d
}

fn decode_olympus(note: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let (ifd, endian, base) = if note.starts_with(b"OM SYSTEM\0\0\0") && note.len() > 16 {
        let endian = if &note[12..14] == b"MM" {
            Endian::Big
        } else {
            Endian::Little
        };
        (16usize, endian, 0usize)
    } else if note.starts_with(b"OLYMPUS\0") && note.len() > 12 {
        let endian = if &note[8..10] == b"MM" {
            Endian::Big
        } else {
            Endian::Little
        };
        (12usize, endian, 0usize)
    } else if note.starts_with(b"OLYMP\0") {
        (8usize, Endian::Little, 0usize)
    } else {
        return out;
    };
    let Ok((main, _)) = read_ifd(note, ifd, endian, base) else {
        return out;
    };
    let mut blocks = vec![main.clone()];
    for tag in [0x2010u16, 0x2020, 0x2040, 0x2050] {
        if let Some(ptr) = main.get(&tag).and_then(|e| entry_u32(e, endian).or_else(|| {
            if e.data.len() >= 4 {
                Some(endian.u32(&e.data[..4]))
            } else {
                None
            }
        })) {
            if let Ok((sub, _)) = read_ifd(note, ptr as usize, endian, base) {
                blocks.push(sub);
            }
        }
    }
    for block in blocks {
        emit_olympus_focus(&mut out, &block, endian);
    }
    out
}

fn emit_olympus_focus(out: &mut HashMap<String, String>, block: &BTreeMap<u16, Entry>, endian: Endian) {
    if let Some(af) = block.get(&0x0305) {
        let text = if af.typ == 5 {
            signed_rationals(af, endian)
        } else {
            format_entry(af, endian)
        };
        if !text.is_empty() && !text.starts_with("0/0") {
            out.insert("Exif.Olympus.AFPointSelected".into(), text);
        }
    }
    if let Some(info) = block.get(&0x030a) {
        let shorts = shorts_u16(info, endian);
        if shorts.len() >= 6 {
            out.entry("Exif.Olympus.AFFrameSize".into())
                .or_insert_with(|| format!("{} {}", shorts[0], shorts[1]));
            if shorts.len() >= 6 && shorts[2..6].iter().any(|v| *v != 0) {
                out.insert(
                    "Exif.Olympus.AFFocusArea".into(),
                    shorts[2..6]
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
            if shorts.len() >= 10 {
                out.insert(
                    "Exif.Olympus.AFSelectedArea".into(),
                    shorts[6..10]
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
        }
    }
    let _ = ascii_text;
}

fn signed_rationals(entry: &Entry, endian: Endian) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 8 <= entry.data.len() {
        let n = endian.i32(&entry.data[i..i + 4]);
        let d = endian.i32(&entry.data[i + 4..i + 8]);
        out.push(format!("{n}/{d}"));
        i += 8;
    }
    out.join(" ")
}

fn shorts_of(entry: &Entry, endian: Endian) -> Vec<i16> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 2 <= entry.data.len() {
        out.push(endian.i16(&entry.data[i..i + 2]));
        i += 2;
    }
    out
}

fn shorts_u16(entry: &Entry, endian: Endian) -> Vec<u16> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 2 <= entry.data.len() {
        out.push(endian.u16(&entry.data[i..i + 2]));
        i += 2;
    }
    out
}
