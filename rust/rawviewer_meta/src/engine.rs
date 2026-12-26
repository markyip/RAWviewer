use crate::bytes::{type_size, Endian};
use crate::error::{err, MetaError, Result};
use crate::iptc::{jpeg_iptc_segment, read_iptc_from_app13, replace_jpeg_app13, write_app13};
use crate::makernote::decode_makernote;
use crate::tiff::{
    ascii_text, entry_u32, exif_name, format_entry, gps_name, ifd0_name, known_type, looks_like_tiff,
    make_entry, parse_tiff, read_ifd, write_tiff_blob, Entry, TiffFile,
};
use crate::xmp::{apply_xmp, find_xmp_packet, read_xmp_map};
use img_parts::jpeg::Jpeg;
use img_parts::webp::WebP;
use img_parts::{Bytes, ImageEXIF};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

pub fn read_exif(path: &Path) -> Result<HashMap<String, String>> {
    let data = read_exif_container(path)?;
    match read_exif_bytes(&data) {
        Ok(map) if !map.is_empty() => Ok(map),
        other => {
            let full = fs::read(path)?;
            if full.len() == data.len() {
                other
            } else {
                read_exif_bytes(&full)
            }
        }
    }
}

/// TIFF-based RAW files keep metadata near the IFDs. Skip the image strips.
fn read_exif_container(path: &Path) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 16];
    let n = file.read(&mut header)?;
    if n >= 8 && looks_like_tiff(&header[..n]) {
        if let Ok(buf) = read_tiff_metadata_bytes(&mut file) {
            if !buf.is_empty() {
                return Ok(buf);
            }
        }
    }
    Ok(fs::read(path)?)
}

fn read_tiff_metadata_bytes(file: &mut File) -> Result<Vec<u8>> {
    let file_len = file.seek(SeekFrom::End(0))?;
    if file_len < 8 {
        return err("TIFF is truncated");
    }
    file.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; 8];
    file.read_exact(&mut header)?;
    let endian = if &header[0..2] == b"II" {
        Endian::Little
    } else if &header[0..2] == b"MM" {
        Endian::Big
    } else {
        return err("not a TIFF container");
    };
    let mut ranges = vec![(0usize, 8usize.min(file_len as usize))];
    let mut queue = vec![endian.u32(&header[4..8]) as usize];
    let mut seen = Vec::new();
    while let Some(ifd) = queue.pop() {
        if ifd == 0 || seen.contains(&ifd) || seen.len() >= 16 {
            continue;
        }
        seen.push(ifd);
        collect_ifd_ranges(file, file_len, endian, ifd, &mut ranges, &mut queue)?;
    }
    materialize_ranges(file, file_len, &ranges)
}

fn collect_ifd_ranges(
    file: &mut File,
    file_len: u64,
    endian: Endian,
    ifd: usize,
    ranges: &mut Vec<(usize, usize)>,
    queue: &mut Vec<usize>,
) -> Result<()> {
    if (ifd as u64) + 2 > file_len {
        return err("IFD offset out of range");
    }
    let count_bytes = read_file_range(file, ifd as u64, 2)?;
    let count = endian.u16(&count_bytes) as usize;
    if count > 4096 {
        return err("IFD is truncated or too large");
    }
    let dir_len = 2 + count * 12 + 4;
    if (ifd as u64) + dir_len as u64 > file_len {
        return err("IFD is truncated or too large");
    }
    let dir = read_file_range(file, ifd as u64, dir_len)?;
    ranges.push((ifd, ifd + dir_len));
    for i in 0..count {
        let e = 2 + i * 12;
        let tag = endian.u16(&dir[e..e + 2]);
        let typ = endian.u16(&dir[e + 2..e + 4]);
        let n = endian.u32(&dir[e + 4..e + 8]);
        let Some(unit) = type_size(typ) else {
            continue;
        };
        let nbytes = (n as usize).saturating_mul(unit);
        if nbytes > 16 * 1024 * 1024 {
            continue;
        }
        if nbytes > 4 {
            let at = endian.u32(&dir[e + 8..e + 12]) as usize;
            if (at as u64).saturating_add(nbytes as u64) <= file_len {
                ranges.push((at, at + nbytes));
            }
        }
        if matches!(tag, 0x8769 | 0x8825 | 0xa005) {
            let ptr = if nbytes <= 4 {
                endian.u32(&dir[e + 8..e + 12]) as usize
            } else {
                0
            };
            if ptr != 0 {
                queue.push(ptr);
            }
        }
    }
    let next = endian.u32(&dir[2 + count * 12..2 + count * 12 + 4]) as usize;
    if next != 0 {
        queue.push(next);
    }
    Ok(())
}

fn materialize_ranges(file: &mut File, file_len: u64, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
    let mut merged = ranges.to_vec();
    merged.sort_unstable();
    let mut compact: Vec<(usize, usize)> = Vec::new();
    for (start, end) in merged {
        if start >= end {
            continue;
        }
        if let Some(last) = compact.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        compact.push((start, end));
    }
    let max_end = compact.iter().map(|r| r.1).max().unwrap_or(0);
    if max_end == 0 || max_end as u64 > file_len {
        return err("metadata ranges are out of range");
    }
    let mut buf = vec![0u8; max_end];
    for (start, end) in compact {
        file.seek(SeekFrom::Start(start as u64))?;
        file.read_exact(&mut buf[start..end])?;
    }
    Ok(buf)
}

fn read_file_range(file: &mut File, off: u64, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

pub fn read_exif_bytes(data: &[u8]) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    if let Some(tiff) = locate_exif_tiff(data) {
        collect_tiff_tags(&tiff.bytes, 0, &mut out)?;
    } else if data.starts_with(&[0, 0, 0]) || data.get(4..8) == Some(b"ftyp") {
        // HEIF / AVIF: standard tags via kamadak-exif.
        merge_kamadak(data, &mut out);
    }
    // RW2 MakerNote lives in the preview JPEG, but the sensor canvas is in the
    // RW2 IFD. Focus boxes need that canvas, not the 1920x1440 preview size.
    if data.starts_with(b"IIU\0") {
        merge_rw2_sensor_tags(data, &mut out);
    }
    if out.is_empty() {
        merge_kamadak(data, &mut out);
    } else {
        // Fill any standard tag our walker skipped, without replacing MakerNote leaves.
        let mut extra = HashMap::new();
        merge_kamadak(data, &mut extra);
        for (k, v) in extra {
            out.entry(k).or_insert(v);
        }
    }
    Ok(out)
}

struct Located {
    bytes: Vec<u8>,
}

fn locate_exif_tiff(data: &[u8]) -> Option<Located> {
    if looks_like_tiff(data) {
        // RW2 stores the MakerNote in the embedded JPEG, not in the raw IFD.
        if data.starts_with(b"IIU\0") {
            if let Some(jpeg) = rw2_preview(data) {
                if let Some(tiff) = jpeg_exif_tiff(jpeg) {
                    return Some(Located { bytes: tiff });
                }
            }
        }
        return Some(Located {
            bytes: data.to_vec(),
        });
    }
    if data.starts_with(&[0xff, 0xd8]) {
        return jpeg_exif_tiff(data).map(|bytes| Located { bytes });
    }
    if data.starts_with(b"FUJIFILMCCD-RAW ") {
        return raf_jpeg(data).and_then(jpeg_exif_tiff).map(|bytes| Located { bytes });
    }
    if data.get(4..8) == Some(b"ftyp") && data.get(8..12) == Some(b"crx ") {
        return cr3_combined_tiff(data).map(|bytes| Located { bytes });
    }
    if data.starts_with(b"RIFF") {
        return webp_exif_tiff(data).map(|bytes| Located { bytes });
    }
    None
}

fn collect_tiff_tags(tiff: &[u8], _base: usize, out: &mut HashMap<String, String>) -> Result<()> {
    let parsed = parse_tiff(tiff)?;
    let ifd0 = &parsed.ifds[0];
    emit_group(out, "Image", ifd0, parsed.endian, ifd0_name);
    let make = ifd0
        .get(&0x010f)
        .map(|e| ascii_text(&e.data))
        .unwrap_or_default();
    if let Some(exif_ptr) = ifd0.get(&0x8769).and_then(|e| entry_u32(e, parsed.endian)) {
        if let Ok((exif, _)) = read_ifd(tiff, exif_ptr as usize, parsed.endian, 0) {
            emit_group(out, "Photo", &exif, parsed.endian, exif_name);
            if let Some(note) = exif.get(&0x927c) {
                let off = maker_offset(tiff, exif_ptr as usize, parsed.endian).unwrap_or(0);
                for (k, v) in decode_makernote(&make, tiff, parsed.endian, off, &note.data) {
                    out.insert(k, v);
                }
            }
            if let Some(ptr) = exif.get(&0xa005).and_then(|e| entry_u32(e, parsed.endian)) {
                if let Ok((iop, _)) = read_ifd(tiff, ptr as usize, parsed.endian, 0) {
                    emit_group(out, "Iop", &iop, parsed.endian, |_| None);
                }
            }
        }
    }
    // CR3 maker note lives in its own TIFF, already merged by cr3_combined_tiff
    // only when we also decode CMT3 separately.
    if let Some(gps_ptr) = ifd0.get(&0x8825).and_then(|e| entry_u32(e, parsed.endian)) {
        if let Ok((gps, _)) = read_ifd(tiff, gps_ptr as usize, parsed.endian, 0) {
            emit_group(out, "GPSInfo", &gps, parsed.endian, gps_name);
        }
    }
    if parsed.ifds.len() > 1 {
        emit_group(out, "Thumbnail", &parsed.ifds[1], parsed.endian, ifd0_name);
    }
    Ok(())
}

fn maker_offset(tiff: &[u8], exif_ifd: usize, endian: Endian) -> Option<usize> {
    if exif_ifd + 2 > tiff.len() {
        return None;
    }
    let count = endian.u16(&tiff[exif_ifd..exif_ifd + 2]) as usize;
    for i in 0..count {
        let e = exif_ifd + 2 + i * 12;
        if e + 12 > tiff.len() {
            return None;
        }
        if endian.u16(&tiff[e..e + 2]) == 0x927c {
            let n = endian.u32(&tiff[e + 4..e + 8]) as usize;
            if n <= 4 {
                return Some(e + 8);
            }
            return Some(endian.u32(&tiff[e + 8..e + 12]) as usize);
        }
    }
    None
}

fn emit_group(
    out: &mut HashMap<String, String>,
    group: &str,
    ifd: &BTreeMap<u16, Entry>,
    endian: Endian,
    name_of: fn(u16) -> Option<&'static str>,
) {
    for (tag, entry) in ifd {
        if matches!(*tag, 0x8769 | 0x8825 | 0xa005 | 0x927c | 0x014a) {
            continue;
        }
        let name = name_of(*tag)
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Tag{tag:#06x}"));
        let text = format_entry(entry, endian);
        if text.is_empty() {
            continue;
        }
        // Huge undefined blobs other than the ones we decode are not useful as strings.
        if entry.typ == 7 && entry.data.len() > 512 && *tag != 0x02bc {
            continue;
        }
        out.insert(format!("Exif.{group}.{name}"), text);
    }
}

fn merge_kamadak(data: &[u8], out: &mut HashMap<String, String>) {
    let mut cur = Cursor::new(data);
    let mut reader = exif::Reader::new();
    reader.continue_on_error(true);
    let parsed = reader.read_from_container(&mut cur).or_else(|e| {
        e.distill_partial_result(|_| {})
    });
    let Ok(exif) = parsed else {
        return;
    };
    for field in exif.fields() {
        let group = match field.tag.context() {
            exif::Context::Gps => "GPSInfo",
            exif::Context::Exif | exif::Context::Interop => "Photo",
            _ => {
                if field.ifd_num == exif::In::THUMBNAIL {
                    "Thumbnail"
                } else {
                    "Image"
                }
            }
        };
        let name = field.tag.to_string();
        let name = name.rsplit('.').next().unwrap_or(&name);
        if name == "MakerNote" {
            continue;
        }
        let key = format!("Exif.{group}.{name}");
        out.entry(key).or_insert_with(|| field.display_value().to_string());
    }
}

pub fn read_xmp(path: &Path) -> Result<Map<String, Value>> {
    let data = fs::read(path)?;
    Ok(read_xmp_bytes(&data))
}

pub fn read_raw_xmp(path: &Path) -> Result<String> {
    let data = fs::read(path)?;
    Ok(raw_xmp_bytes(&data).unwrap_or_default())
}

fn raw_xmp_bytes(data: &[u8]) -> Option<String> {
    if let Some(packet) = jpeg_xmp(data) {
        return Some(packet);
    }
    if looks_like_tiff(data) {
        if let Ok(parsed) = parse_tiff(data) {
            if let Some(xmp) = parsed.ifds[0].get(&0x02bc) {
                if let Ok(text) = String::from_utf8(xmp.data.clone()) {
                    return Some(text);
                }
            }
        }
    }
    if data.starts_with(b"FUJIFILMCCD-RAW ") {
        if let Some(jpeg) = raf_jpeg(data) {
            return jpeg_xmp(jpeg);
        }
    }
    if data.get(8..12) == Some(b"crx ") {
        return cr3_xmp(data);
    }
    find_xmp_packet(data)
}

fn read_xmp_bytes(data: &[u8]) -> Map<String, Value> {
    raw_xmp_bytes(data)
        .map(|p| read_xmp_map(&p))
        .unwrap_or_default()
}

pub fn read_iptc(path: &Path) -> Result<Map<String, Value>> {
    let data = fs::read(path)?;
    if let Some(seg) = jpeg_iptc_segment(&data) {
        return Ok(read_iptc_from_app13(&seg));
    }
    Ok(Map::new())
}

pub fn modify_exif(path: &Path, changes: &Map<String, Value>) -> Result<()> {
    let data = fs::read(path)?;
    let updated = modify_exif_bytes(&data, changes)?;
    atomic_write(path, &updated)
}

pub fn modify_xmp(path: &Path, changes: &Map<String, Value>) -> Result<()> {
    let data = fs::read(path)?;
    let updated = modify_xmp_bytes(&data, changes)?;
    atomic_write(path, &updated)
}

pub fn modify_iptc(path: &Path, changes: &Map<String, Value>) -> Result<()> {
    let data = fs::read(path)?;
    if !data.starts_with(&[0xff, 0xd8]) {
        return err("IPTC is written only into JPEG");
    }
    let existing = jpeg_iptc_segment(&data);
    let app13 = write_app13(existing.as_deref(), changes)?;
    let updated = replace_jpeg_app13(&data, &app13)?;
    atomic_write(path, &updated)
}

fn modify_exif_bytes(data: &[u8], changes: &Map<String, Value>) -> Result<Vec<u8>> {
    if data.starts_with(&[0xff, 0xd8]) {
        let tiff = jpeg_exif_tiff(data).unwrap_or_else(empty_tiff);
        let new_tiff = apply_exif_to_tiff(&tiff, changes, false)?;
        return set_jpeg_exif(data, &new_tiff);
    }
    if data.starts_with(b"RIFF") {
        let tiff = webp_exif_tiff(data).unwrap_or_else(empty_tiff);
        let new_tiff = apply_exif_to_tiff(&tiff, changes, false)?;
        return set_webp_exif(data, &new_tiff);
    }
    if looks_like_tiff(data) {
        return apply_exif_to_tiff_file(data, changes);
    }
    err("this format cannot take EXIF writes")
}

fn modify_xmp_bytes(data: &[u8], changes: &Map<String, Value>) -> Result<Vec<u8>> {
    let current = raw_xmp_bytes(data);
    let packet = apply_xmp(current.as_deref(), changes)?;
    if data.starts_with(&[0xff, 0xd8]) {
        return set_jpeg_xmp(data, &packet);
    }
    if looks_like_tiff(data) {
        return set_tiff_xmp(data, &packet);
    }
    if data.starts_with(b"RIFF") {
        return set_webp_xmp(data, &packet);
    }
    err("this format cannot take XMP writes")
}

fn apply_exif_to_tiff(tiff: &[u8], changes: &Map<String, Value>, keep_image: bool) -> Result<Vec<u8>> {
    let mut parsed = if looks_like_tiff(tiff) {
        prepare_tiff_for_write(tiff)?
    } else {
        prepare_tiff_for_write(&empty_tiff())?
    };
    apply_changes(&mut parsed, changes)?;
    let _ = keep_image;
    // Rebuild IFD0 plus Exif/GPS sub-IFDs. Thumbnail IFD is dropped; export does not keep it.
    rebuild_exif_blob(&parsed)
}

fn apply_exif_to_tiff_file(data: &[u8], changes: &Map<String, Value>) -> Result<Vec<u8>> {
    let mut parsed = prepare_tiff_for_write(data)?;
    apply_changes(&mut parsed, changes)?;
    append_rewritten_ifds(data, &parsed)
}

fn apply_changes(parsed: &mut TiffFile, changes: &Map<String, Value>) -> Result<()> {
    let endian = parsed.endian;
    let mut exif = load_sub(parsed, 0x8769)?;
    let mut gps = load_sub(parsed, 0x8825)?;
    for (key, value) in changes {
        let Some((group, name)) = split_key(key) else {
            continue;
        };
        let target = match group {
            "Image" => &mut parsed.ifds[0],
            "Photo" => &mut exif,
            "GPSInfo" => &mut gps,
            _ => continue,
        };
        let Some(tag) = tag_for(group, name) else {
            // A name this writer does not store must not abort the rest of the copy.
            continue;
        };
        if is_structural_tag(group, tag) {
            continue;
        }
        if value.is_null() {
            target.remove(&tag);
            continue;
        }
        let text = value_as_text(value);
        let typ = target
            .get(&tag)
            .map(|e| e.typ)
            .unwrap_or_else(|| known_type(group, name));
        target.insert(tag, make_entry(tag, typ, &text, endian)?);
    }
    store_sub(parsed, 0x8769, exif)?;
    store_sub(parsed, 0x8825, gps)?;
    Ok(())
}

fn load_sub(parsed: &TiffFile, pointer: u16) -> Result<BTreeMap<u16, Entry>> {
    Ok(parsed
        .ifds
        .get(sub_index(pointer))
        .cloned()
        .unwrap_or_default())
}

fn sub_index(pointer: u16) -> usize {
    if pointer == 0x8769 {
        2
    } else {
        3
    }
}

fn store_sub(parsed: &mut TiffFile, pointer: u16, map: BTreeMap<u16, Entry>) -> Result<()> {
    let idx = sub_index(pointer);
    while parsed.ifds.len() <= idx {
        parsed.ifds.push(BTreeMap::new());
    }
    parsed.ifds[idx] = map;
    if !parsed.ifds[idx].is_empty() {
        let endian = parsed.endian;
        parsed.ifds[0].insert(
            pointer,
            Entry {
                tag: pointer,
                typ: 4,
                count: 1,
                data: match endian {
                    Endian::Little => 0u32.to_le_bytes().to_vec(),
                    Endian::Big => 0u32.to_be_bytes().to_vec(),
                },
            },
        );
    }
    Ok(())
}

fn rebuild_exif_blob(parsed: &TiffFile) -> Result<Vec<u8>> {
    let endian = parsed.endian;
    let mut ifd0 = parsed.ifds[0].clone();
    let exif = parsed.ifds.get(2).cloned().unwrap_or_default();
    let gps = parsed.ifds.get(3).cloned().unwrap_or_default();
    // Layout: header, IFD0, Exif IFD, GPS IFD, payloads.
    let mut pieces: Vec<BTreeMap<u16, Entry>> = vec![BTreeMap::new()];
    let mut blob = write_tiff_blob(endian, 42, &[ifd0.clone()])?;
    // Simpler path: serialize manually.
    let _ = blob;
    let exif_bytes = serialize_one_ifd(endian, &exif)?;
    let gps_bytes = serialize_one_ifd(endian, &gps)?;
    if !exif.is_empty() {
        let at = 8 + 2 + (ifd0.len() + 0) * 12 + 4; // placeholder, fixed below
        let _ = at;
    }
    // Build with known offsets.
    let ifd0_count_extra = usize::from(!exif.is_empty()) + usize::from(!gps.is_empty());
    // Ensure pointer tags exist.
    if !exif.is_empty() {
        ifd0.entry(0x8769).or_insert(Entry {
            tag: 0x8769,
            typ: 4,
            count: 1,
            data: vec![0, 0, 0, 0],
        });
    } else {
        ifd0.remove(&0x8769);
    }
    if !gps.is_empty() {
        ifd0.entry(0x8825).or_insert(Entry {
            tag: 0x8825,
            typ: 4,
            count: 1,
            data: vec![0, 0, 0, 0],
        });
    } else {
        ifd0.remove(&0x8825);
    }
    let _ = ifd0_count_extra;
    let ifd0_size = 2 + ifd0.len() * 12 + 4;
    let exif_off = 8 + ifd0_size;
    let gps_off = exif_off + if exif.is_empty() { 0 } else { exif_bytes.len() };
    if !exif.is_empty() {
        ifd0.insert(
            0x8769,
            Entry {
                tag: 0x8769,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, exif_off as u32),
            },
        );
    }
    if !gps.is_empty() {
        ifd0.insert(
            0x8825,
            Entry {
                tag: 0x8825,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, gps_off as u32),
            },
        );
    }
    let mut out = Vec::new();
    match endian {
        Endian::Little => out.extend_from_slice(b"II"),
        Endian::Big => out.extend_from_slice(b"MM"),
    }
    endian.put_u16(&mut out, 42);
    endian.put_u32(&mut out, 8);
    // Write IFD0 with payloads after all IFDs.
    let ifd0_bytes = serialize_ifd_with_payload_base(endian, &ifd0, 0)?;
    // serialize_ifd_with_payload_base writes payloads immediately after the IFD,
    // which would overlap the sub-IFDs. Use a two-stage writer instead.
    let _ = ifd0_bytes;
    pieces[0] = ifd0;
    write_exif_structure(endian, &pieces[0], &exif, &gps)
}

fn write_exif_structure(
    endian: Endian,
    ifd0: &BTreeMap<u16, Entry>,
    exif: &BTreeMap<u16, Entry>,
    gps: &BTreeMap<u16, Entry>,
) -> Result<Vec<u8>> {
    let mut ifd0 = ifd0.clone();
    let ifd0_len = 2 + ifd0.len() * 12 + 4;
    let exif_len = if exif.is_empty() {
        0
    } else {
        2 + exif.len() * 12 + 4
    };
    let gps_len = if gps.is_empty() {
        0
    } else {
        2 + gps.len() * 12 + 4
    };
    let exif_off = 8 + ifd0_len;
    let gps_off = exif_off + exif_len;
    let payload_base = gps_off + gps_len;
    if !exif.is_empty() {
        ifd0.insert(
            0x8769,
            Entry {
                tag: 0x8769,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, exif_off as u32),
            },
        );
    }
    if !gps.is_empty() {
        ifd0.insert(
            0x8825,
            Entry {
                tag: 0x8825,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, gps_off as u32),
            },
        );
    }
    let mut out = vec![0u8; payload_base];
    match endian {
        Endian::Little => out[0..2].copy_from_slice(b"II"),
        Endian::Big => out[0..2].copy_from_slice(b"MM"),
    }
    write_u16(endian, &mut out, 2, 42);
    write_u32(endian, &mut out, 4, 8);
    write_ifd_entries(endian, &mut out, 8, &ifd0, &mut payload_base_mut(payload_base))?;
    if !exif.is_empty() {
        let mut base = out.len();
        write_ifd_entries(endian, &mut out, exif_off, exif, &mut base)?;
    }
    if !gps.is_empty() {
        let mut base = out.len();
        write_ifd_entries(endian, &mut out, gps_off, gps, &mut base)?;
    }
    Ok(out)
}

fn payload_base_mut(v: usize) -> usize {
    v
}

fn write_ifd_entries(
    endian: Endian,
    out: &mut Vec<u8>,
    start: usize,
    ifd: &BTreeMap<u16, Entry>,
    payload_cursor: &mut usize,
) -> Result<()> {
    if out.len() < start + 2 + ifd.len() * 12 + 4 {
        out.resize(start + 2 + ifd.len() * 12 + 4, 0);
    }
    write_u16(endian, out, start, ifd.len() as u16);
    let mut e = start + 2;
    for (tag, entry) in ifd {
        write_u16(endian, out, e, *tag);
        write_u16(endian, out, e + 2, entry.typ);
        write_u32(endian, out, e + 4, entry.count);
        if entry.data.len() <= 4 {
            out[e + 8..e + 12].fill(0);
            out[e + 8..e + 8 + entry.data.len()].copy_from_slice(&entry.data);
        } else {
            if *payload_cursor % 2 == 1 {
                *payload_cursor += 1;
            }
            if out.len() < *payload_cursor {
                out.resize(*payload_cursor, 0);
            }
            write_u32(endian, out, e + 8, *payload_cursor as u32);
            out.extend_from_slice(&entry.data);
            *payload_cursor = out.len();
        }
        e += 12;
    }
    write_u32(endian, out, e, 0);
    Ok(())
}

fn append_rewritten_ifds(original: &[u8], parsed: &TiffFile) -> Result<Vec<u8>> {
    let endian = parsed.endian;
    let mut out = original.to_vec();
    if out.len() % 2 == 1 {
        out.push(0);
    }
    let mut ifd0 = parsed.ifds[0].clone();
    let exif = parsed.ifds.get(2).cloned().unwrap_or_default();
    let gps = parsed.ifds.get(3).cloned().unwrap_or_default();
    // Reload existing sub-IFDs if apply did not populate them.
    let exif = if exif.is_empty() {
        load_existing_sub(original, parsed, 0x8769)?
    } else {
        exif
    };
    let gps = if gps.is_empty() {
        load_existing_sub(original, parsed, 0x8825)?
    } else {
        gps
    };
    let ifd0_at = out.len();
    let ifd0_len = 2 + (ifd0.len() + usize::from(!exif.is_empty() && !ifd0.contains_key(&0x8769))
        + usize::from(!gps.is_empty() && !ifd0.contains_key(&0x8825)))
        * 12
        + 4;
    let _ = ifd0_len;
    if !exif.is_empty() {
        ifd0.entry(0x8769).or_insert(Entry {
            tag: 0x8769,
            typ: 4,
            count: 1,
            data: vec![0; 4],
        });
    }
    if !gps.is_empty() {
        ifd0.entry(0x8825).or_insert(Entry {
            tag: 0x8825,
            typ: 4,
            count: 1,
            data: vec![0; 4],
        });
    }
    let ifd0_size = 2 + ifd0.len() * 12 + 4;
    let exif_at = ifd0_at + ifd0_size;
    let exif_size = if exif.is_empty() {
        0
    } else {
        2 + exif.len() * 12 + 4
    };
    let gps_at = exif_at + exif_size;
    if !exif.is_empty() {
        ifd0.insert(
            0x8769,
            Entry {
                tag: 0x8769,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, exif_at as u32),
            },
        );
    }
    if !gps.is_empty() {
        ifd0.insert(
            0x8825,
            Entry {
                tag: 0x8825,
                typ: 4,
                count: 1,
                data: u32_bytes(endian, gps_at as u32),
            },
        );
    }
    // Reserve IFD space, then append payloads. Pixel offsets inside entries stay as they were.
    let gps_size = if gps.is_empty() {
        0
    } else {
        2 + gps.len() * 12 + 4
    };
    out.resize(gps_at + gps_size, 0);
    let mut cursor = out.len();
    write_ifd_entries(endian, &mut out, ifd0_at, &ifd0, &mut cursor)?;
    if !exif.is_empty() {
        write_ifd_entries(endian, &mut out, exif_at, &exif, &mut cursor)?;
    }
    if !gps.is_empty() {
        write_ifd_entries(endian, &mut out, gps_at, &gps, &mut cursor)?;
    }
    write_u32(endian, &mut out, 4, ifd0_at as u32);
    Ok(out)
}

fn load_existing_sub(original: &[u8], parsed: &TiffFile, pointer: u16) -> Result<BTreeMap<u16, Entry>> {
    let Some(off) = parsed.ifds[0]
        .get(&pointer)
        .and_then(|e| entry_u32(e, parsed.endian))
    else {
        return Ok(BTreeMap::new());
    };
    let (map, _) = read_ifd(original, off as usize, parsed.endian, 0)?;
    Ok(map)
}

fn serialize_one_ifd(endian: Endian, ifd: &BTreeMap<u16, Entry>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut cursor = 2 + ifd.len() * 12 + 4;
    out.resize(cursor, 0);
    write_ifd_entries(endian, &mut out, 0, ifd, &mut cursor)?;
    Ok(out)
}

fn serialize_ifd_with_payload_base(
    endian: Endian,
    ifd: &BTreeMap<u16, Entry>,
    _base: usize,
) -> Result<Vec<u8>> {
    serialize_one_ifd(endian, ifd)
}

fn split_key(key: &str) -> Option<(&str, &str)> {
    let rest = key.strip_prefix("Exif.")?;
    rest.split_once('.')
}

fn tag_for(group: &str, name: &str) -> Option<u16> {
    if let Some(hex) = name.strip_prefix("Tag0x").or_else(|| name.strip_prefix("Tag0X")) {
        return u16::from_str_radix(hex, 16).ok();
    }
    let namer: fn(u16) -> Option<&'static str> = match group {
        "Image" => crate::tiff::ifd0_name,
        "Photo" => crate::tiff::exif_name,
        "GPSInfo" => crate::tiff::gps_name,
        _ => return None,
    };
    (0u16..=u16::MAX).find(|tag| namer(*tag) == Some(name))
}

fn is_structural_tag(group: &str, tag: u16) -> bool {
    match group {
        "Image" => matches!(
            tag,
            0x0111 | 0x0117 | 0x0144 | 0x0145 | 0x014a | 0x0201 | 0x0202 | 0x02bc | 0x83bb | 0x8769 | 0x8825
        ),
        "Photo" => matches!(tag, 0x927c | 0xa005),
        _ => false,
    }
}

fn value_as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => items
            .iter()
            .map(value_as_text)
            .collect::<Vec<_>>()
            .join(" "),
        _ => value.to_string(),
    }
}

fn empty_tiff() -> Vec<u8> {
    let mut out = b"II*\0".to_vec();
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

fn u32_bytes(endian: Endian, v: u32) -> Vec<u8> {
    match endian {
        Endian::Little => v.to_le_bytes().to_vec(),
        Endian::Big => v.to_be_bytes().to_vec(),
    }
}

fn write_u16(endian: Endian, out: &mut [u8], at: usize, v: u16) {
    let b = match endian {
        Endian::Little => v.to_le_bytes(),
        Endian::Big => v.to_be_bytes(),
    };
    out[at..at + 2].copy_from_slice(&b);
}

fn write_u32(endian: Endian, out: &mut [u8], at: usize, v: u32) {
    let b = match endian {
        Endian::Little => v.to_le_bytes(),
        Endian::Big => v.to_be_bytes(),
    };
    out[at..at + 4].copy_from_slice(&b);
}

fn jpeg_exif_tiff(data: &[u8]) -> Option<Vec<u8>> {
    let mut i = 2usize;
    while i + 4 <= data.len() {
        if data[i] != 0xff {
            return None;
        }
        let marker = data[i + 1];
        if marker == 0xda || marker == 0xd9 {
            break;
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        if len < 2 || i + 2 + len > data.len() {
            return None;
        }
        if marker == 0xe1 && data[i + 4..].starts_with(b"Exif\0\0") {
            return Some(data[i + 10..i + 2 + len].to_vec());
        }
        i += 2 + len;
    }
    None
}

fn jpeg_xmp(data: &[u8]) -> Option<String> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut i = 2usize;
    while i + 4 <= data.len() {
        if data[i] != 0xff {
            return None;
        }
        let marker = data[i + 1];
        if marker == 0xda || marker == 0xd9 {
            break;
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        if len < 2 || i + 2 + len > data.len() {
            return None;
        }
        let payload = &data[i + 4..i + 2 + len];
        if marker == 0xe1 && payload.starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
            let xml = &payload[b"http://ns.adobe.com/xap/1.0/\0".len()..];
            return String::from_utf8(xml.to_vec()).ok();
        }
        i += 2 + len;
    }
    None
}

fn set_jpeg_exif(data: &[u8], tiff: &[u8]) -> Result<Vec<u8>> {
    let mut jpeg = Jpeg::from_bytes(Bytes::from(data.to_vec()))
        .map_err(|e| MetaError(format!("JPEG: {e}")))?;
    // img-parts adds the Exif APP1 header itself.
    jpeg.set_exif(Some(Bytes::from(tiff.to_vec())));
    let mut out = Vec::new();
    jpeg.encoder()
        .write_to(&mut out)
        .map_err(|e| MetaError(e.to_string()))?;
    Ok(out)
}

fn set_jpeg_xmp(data: &[u8], packet: &str) -> Result<Vec<u8>> {
    let mut payload = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    payload.extend_from_slice(packet.as_bytes());
    replace_jpeg_app1_xmp(data, &payload)
}

fn replace_jpeg_app1_xmp(data: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return err("not a JPEG");
    }
    let mut out = vec![0xff, 0xd8];
    let mut i = 2usize;
    let mut inserted = false;
    while i + 4 <= data.len() {
        if data[i] != 0xff {
            break;
        }
        let marker = data[i + 1];
        if marker == 0xda {
            if !inserted {
                write_jpeg_seg(&mut out, 0xe1, payload)?;
            }
            out.extend_from_slice(&data[i..]);
            return Ok(out);
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        if len < 2 || i + 2 + len > data.len() {
            return err("truncated JPEG");
        }
        let body = &data[i + 4..i + 2 + len];
        if marker == 0xe1 && body.starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
            if !inserted {
                write_jpeg_seg(&mut out, 0xe1, payload)?;
                inserted = true;
            }
        } else {
            out.extend_from_slice(&data[i..i + 2 + len]);
        }
        i += 2 + len;
    }
    err("JPEG has no scan")
}

fn write_jpeg_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) -> Result<()> {
    if payload.len() + 2 > 65535 {
        return err("XMP packet is too large for JPEG");
    }
    out.push(0xff);
    out.push(marker);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
    Ok(())
}

fn webp_exif_tiff(data: &[u8]) -> Option<Vec<u8>> {
    // Pillow stores a bare TIFF in the EXIF chunk. img-parts only returns the
    // chunk when it starts with the JPEG Exif prefix, so scan the RIFF chunks.
    let raw = webp_chunk(data, b"EXIF").or_else(|| {
        let webp = WebP::from_bytes(Bytes::from(data.to_vec())).ok()?;
        webp.exif().map(|exif| exif.to_vec())
    })?;
    if raw.starts_with(b"Exif\0\0") {
        Some(raw[6..].to_vec())
    } else if looks_like_tiff(&raw) {
        Some(raw)
    } else {
        None
    }
}

fn webp_chunk(data: &[u8], id: &[u8; 4]) -> Option<Vec<u8>> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return None;
    }
    let mut i = 12usize;
    while i + 8 <= data.len() {
        let size = u32::from_le_bytes(data[i + 4..i + 8].try_into().ok()?) as usize;
        let start = i + 8;
        let end = start.checked_add(size)?;
        if end > data.len() {
            return None;
        }
        if &data[i..i + 4] == id {
            return Some(data[start..end].to_vec());
        }
        i = end + (size % 2);
    }
    None
}

fn set_webp_exif(data: &[u8], tiff: &[u8]) -> Result<Vec<u8>> {
    let mut webp = WebP::from_bytes(Bytes::from(data.to_vec()))
        .map_err(|e| MetaError(format!("WebP: {e}")))?;
    webp.set_exif(Some(Bytes::from(tiff.to_vec())));
    let mut out = Vec::new();
    webp.encoder()
        .write_to(&mut out)
        .map_err(|e| MetaError(e.to_string()))?;
    Ok(out)
}

fn set_webp_xmp(data: &[u8], packet: &str) -> Result<Vec<u8>> {
    let mut webp = WebP::from_bytes(Bytes::from(data.to_vec()))
        .map_err(|e| MetaError(format!("WebP: {e}")))?;
    webp.remove_chunks_by_id(*b"XMP ");
    let chunk = img_parts::riff::RiffChunk::new(
        *b"XMP ",
        img_parts::riff::RiffContent::Data(Bytes::from(packet.as_bytes().to_vec())),
    );
    webp.chunks_mut().push(chunk);
    let mut out = Vec::new();
    webp.encoder()
        .write_to(&mut out)
        .map_err(|e| MetaError(e.to_string()))?;
    Ok(out)
}

fn set_tiff_xmp(data: &[u8], packet: &str) -> Result<Vec<u8>> {
    let mut changes = Map::new();
    changes.insert(
        "Exif.Image.XMLPacket".into(),
        Value::String(packet.to_string()),
    );
    // XMLPacket is binary. Store through a dedicated path.
    let mut parsed = parse_tiff(data)?;
    parsed.ifds[0].insert(
        0x02bc,
        Entry {
            tag: 0x02bc,
            typ: 1,
            count: packet.len() as u32,
            data: packet.as_bytes().to_vec(),
        },
    );
    let _ = changes;
    append_rewritten_ifds(data, &parsed)
}

fn raf_jpeg(data: &[u8]) -> Option<&[u8]> {
    if data.len() < 92 {
        return None;
    }
    let off = u32::from_be_bytes(data[84..88].try_into().ok()?) as usize;
    let len = u32::from_be_bytes(data[88..92].try_into().ok()?) as usize;
    data.get(off..off + len)
}

fn merge_rw2_sensor_tags(data: &[u8], out: &mut HashMap<String, String>) {
    let Ok(parsed) = parse_tiff(data) else {
        return;
    };
    let ifd0 = &parsed.ifds[0];
    if let Some(width) = ifd0.get(&0x0002).and_then(|e| entry_u32(e, parsed.endian)) {
        if width > 0 {
            out.insert("Exif.PanasonicRaw.SensorWidth".into(), width.to_string());
        }
    }
    if let Some(height) = ifd0.get(&0x0003).and_then(|e| entry_u32(e, parsed.endian)) {
        if height > 0 {
            out.insert("Exif.PanasonicRaw.SensorHeight".into(), height.to_string());
        }
    }
}

fn rw2_preview(data: &[u8]) -> Option<&[u8]> {
    let parsed = parse_tiff(data).ok()?;
    let entry = parsed.ifds[0].get(&0x002e)?;
    // The preview is stored as the tag payload; recover its file offset from the IFD.
    let endian = parsed.endian;
    let ifd = endian.u32(&data[4..8]) as usize;
    let count = endian.u16(&data[ifd..ifd + 2]) as usize;
    for i in 0..count {
        let e = ifd + 2 + i * 12;
        if endian.u16(&data[e..e + 2]) == 0x002e {
            let off = endian.u32(&data[e + 8..e + 12]) as usize;
            let len = entry.count as usize;
            return data.get(off..off + len);
        }
    }
    None
}

fn cr3_combined_tiff(data: &[u8]) -> Option<Vec<u8>> {
    let cmt1 = cr3_box(data, b"CMT1")?;
    let cmt2 = cr3_box(data, b"CMT2");
    let cmt3 = cr3_box(data, b"CMT3");
    let cmt4 = cr3_box(data, b"CMT4");
    let mut parsed = parse_tiff(cmt1).ok()?;
    if let Some(cmt2) = cmt2 {
        if let Ok(exif) = parse_tiff(cmt2) {
            parsed.ifds[0].insert(
                0x8769,
                Entry {
                    tag: 0x8769,
                    typ: 4,
                    count: 1,
                    data: 0u32.to_le_bytes().to_vec(),
                },
            );
            // Stash Exif tags by rewriting a combined blob.
            let mut exif_map = exif.ifds[0].clone();
            if let Some(cmt3) = cmt3 {
                exif_map.insert(
                    0x927c,
                    Entry {
                        tag: 0x927c,
                        typ: 7,
                        count: cmt3.len() as u32,
                        data: cmt3.to_vec(),
                    },
                );
            }
            parsed.ifds.resize(4, BTreeMap::new());
            parsed.ifds[2] = exif_map;
            if let Some(cmt4) = cmt4 {
                if let Ok(gps) = parse_tiff(cmt4) {
                    parsed.ifds[3] = gps.ifds[0].clone();
                    parsed.ifds[0].insert(
                        0x8825,
                        Entry {
                            tag: 0x8825,
                            typ: 4,
                            count: 1,
                            data: 0u32.to_le_bytes().to_vec(),
                        },
                    );
                }
            }
            return rebuild_exif_blob(&parsed).ok();
        }
    }
    Some(cmt1.to_vec())
}

fn cr3_xmp(data: &[u8]) -> Option<String> {
    find_xmp_packet(data)
}

fn cr3_box<'a>(data: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    find_box(data, 0, data.len(), name)
}

fn find_box<'a>(data: &'a [u8], start: usize, end: usize, name: &[u8; 4]) -> Option<&'a [u8]> {
    let mut o = start;
    while o + 8 <= end && o + 8 <= data.len() {
        let mut size = u32::from_be_bytes(data[o..o + 4].try_into().ok()?) as usize;
        let typ = &data[o + 4..o + 8];
        let mut hdr = 8usize;
        if size == 1 {
            if o + 16 > data.len() {
                return None;
            }
            size = u64::from_be_bytes(data[o + 8..o + 16].try_into().ok()?) as usize;
            hdr = 16;
        }
        if size < hdr || o + size > data.len() {
            return None;
        }
        if typ == name {
            return Some(&data[o + hdr..o + size]);
        }
        if typ == b"moov" || typ == b"uuid" || typ == b"trak" {
            let body = if typ == b"uuid" { o + hdr + 16 } else { o + hdr };
            if body < o + size {
                if let Some(found) = find_box(data, body, o + size, name) {
                    return Some(found);
                }
            }
        }
        o += size;
    }
    None
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let meta = fs::metadata(path)?;
    if meta.permissions().readonly() {
        return err(format!("{} is read-only", path.display()));
    }
    let tmp = path.with_extension(format!(
        "{}.rvmeta.tmp",
        path.extension().and_then(|s| s.to_str()).unwrap_or("bin")
    ));
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path).or_else(|_| {
        let _ = fs::remove_file(path);
        fs::rename(&tmp, path)
    })?;
    Ok(())
}

/// Parse existing sub-IFDs into the working file before changes are applied.
pub fn prepare_tiff_for_write(data: &[u8]) -> Result<TiffFile> {
    let mut parsed = parse_tiff(data)?;
    let exif = load_existing_sub(data, &parsed, 0x8769)?;
    let gps = load_existing_sub(data, &parsed, 0x8825)?;
    parsed.ifds.resize(4, BTreeMap::new());
    parsed.ifds[2] = exif;
    parsed.ifds[3] = gps;
    Ok(parsed)
}
