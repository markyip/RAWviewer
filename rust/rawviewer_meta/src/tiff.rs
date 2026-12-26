use crate::bytes::{type_size, Endian};
use crate::error::{err, Result};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Entry {
    pub tag: u16,
    pub typ: u16,
    pub count: u32,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct TiffFile {
    pub endian: Endian,
    pub magic: u16,
    pub ifds: Vec<BTreeMap<u16, Entry>>,
}

pub fn looks_like_tiff(data: &[u8]) -> bool {
    if data.len() < 8 {
        return false;
    }
    let le = &data[0..2] == b"II";
    let be = &data[0..2] == b"MM";
    if !le && !be {
        return false;
    }
    let endian = if le { Endian::Little } else { Endian::Big };
    let magic = endian.u16(&data[2..4]);
    matches!(magic, 42 | 0x4f52 | 0x5352 | 0x0055 | 0x4f53)
}

pub fn parse_tiff(data: &[u8]) -> Result<TiffFile> {
    if !looks_like_tiff(data) {
        return err("not a TIFF container");
    }
    let endian = if &data[0..2] == b"II" {
        Endian::Little
    } else {
        Endian::Big
    };
    let magic = endian.u16(&data[2..4]);
    let mut next = endian.u32(&data[4..8]) as usize;
    let mut ifds = Vec::new();
    let mut seen = Vec::new();
    while next != 0 && ifds.len() < 8 {
        if seen.contains(&next) {
            break;
        }
        seen.push(next);
        let (ifd, following) = read_ifd(data, next, endian, 0)?;
        ifds.push(ifd);
        next = following;
    }
    if ifds.is_empty() {
        return err("TIFF has no IFD");
    }
    Ok(TiffFile {
        endian,
        magic,
        ifds,
    })
}

pub fn read_ifd(
    data: &[u8],
    offset: usize,
    endian: Endian,
    value_base: usize,
) -> Result<(BTreeMap<u16, Entry>, usize)> {
    if offset + 2 > data.len() {
        return err("IFD offset out of range");
    }
    let count = endian.u16(&data[offset..offset + 2]) as usize;
    if count > 4096 || offset + 2 + count * 12 + 4 > data.len() {
        return err("IFD is truncated or too large");
    }
    let mut map = BTreeMap::new();
    for i in 0..count {
        let e = offset + 2 + i * 12;
        let tag = endian.u16(&data[e..e + 2]);
        let typ = endian.u16(&data[e + 2..e + 4]);
        let n = endian.u32(&data[e + 4..e + 8]);
        let Some(unit) = type_size(typ) else {
            continue;
        };
        let nbytes = (n as usize).saturating_mul(unit);
        if nbytes > 16 * 1024 * 1024 {
            continue;
        }
        let payload = if nbytes <= 4 {
            data[e + 8..e + 8 + nbytes].to_vec()
        } else {
            let at = value_base + endian.u32(&data[e + 8..e + 12]) as usize;
            if at + nbytes > data.len() {
                continue;
            }
            data[at..at + nbytes].to_vec()
        };
        map.insert(
            tag,
            Entry {
                tag,
                typ,
                count: n,
                data: payload,
            },
        );
    }
    let next_at = offset + 2 + count * 12;
    let next = endian.u32(&data[next_at..next_at + 4]) as usize;
    Ok((map, next))
}

pub fn entry_u32(entry: &Entry, endian: Endian) -> Option<u32> {
    match entry.typ {
        3 if entry.data.len() >= 2 => Some(endian.u16(&entry.data) as u32),
        4 | 13 if entry.data.len() >= 4 => Some(endian.u32(&entry.data)),
        1 | 7 if !entry.data.is_empty() => Some(entry.data[0] as u32),
        _ => None,
    }
}

pub fn format_entry(entry: &Entry, endian: Endian) -> String {
    match entry.typ {
        2 => ascii_text(&entry.data),
        1 | 6 | 7 => entry
            .data
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(" "),
        3 => numbers(entry, endian, 2, |e, b| e.u16(b) as i64),
        8 => numbers(entry, endian, 2, |e, b| e.i16(b) as i64),
        4 | 13 => numbers(entry, endian, 4, |e, b| e.u32(b) as i64),
        9 => numbers(entry, endian, 4, |e, b| e.i32(b) as i64),
        5 => rationals(entry, endian, false),
        10 => rationals(entry, endian, true),
        11 => floats(entry, endian, 4),
        12 => floats(entry, endian, 8),
        _ => String::new(),
    }
}

fn numbers(entry: &Entry, endian: Endian, width: usize, read: impl Fn(Endian, &[u8]) -> i64) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i + width <= entry.data.len() {
        out.push(read(endian, &entry.data[i..i + width]).to_string());
        i += width;
    }
    out.join(" ")
}

fn rationals(entry: &Entry, endian: Endian, signed: bool) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 8 <= entry.data.len() {
        let (n, d) = if signed {
            (
                endian.i32(&entry.data[i..i + 4]) as i64,
                endian.i32(&entry.data[i + 4..i + 8]) as i64,
            )
        } else {
            (
                endian.u32(&entry.data[i..i + 4]) as i64,
                endian.u32(&entry.data[i + 4..i + 8]) as i64,
            )
        };
        out.push(format!("{n}/{d}"));
        i += 8;
    }
    out.join(" ")
}

fn floats(entry: &Entry, endian: Endian, width: usize) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i + width <= entry.data.len() {
        if width == 4 {
            let bits = endian.u32(&entry.data[i..i + 4]);
            out.push(f32::from_bits(bits).to_string());
        } else {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&entry.data[i..i + 8]);
            let bits = match endian {
                Endian::Little => u64::from_le_bytes(raw),
                Endian::Big => u64::from_be_bytes(raw),
            };
            out.push(f64::from_bits(bits).to_string());
        }
        i += width;
    }
    out.join(" ")
}

pub fn ascii_text(data: &[u8]) -> String {
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    String::from_utf8_lossy(&data[..end]).trim().to_string()
}

pub fn ifd0_name(tag: u16) -> Option<&'static str> {
    Some(match tag {
        0x0100 => "ImageWidth",
        0x0101 => "ImageLength",
        0x0102 => "BitsPerSample",
        0x0103 => "Compression",
        0x0106 => "PhotometricInterpretation",
        0x010e => "ImageDescription",
        0x010f => "Make",
        0x0110 => "Model",
        0x0111 => "StripOffsets",
        0x0112 => "Orientation",
        0x0115 => "SamplesPerPixel",
        0x0116 => "RowsPerStrip",
        0x0117 => "StripByteCounts",
        0x011a => "XResolution",
        0x011b => "YResolution",
        0x011c => "PlanarConfiguration",
        0x0128 => "ResolutionUnit",
        0x0131 => "Software",
        0x0132 => "DateTime",
        0x013b => "Artist",
        0x013e => "WhitePoint",
        0x013f => "PrimaryChromaticities",
        0x0201 => "JPEGInterchangeFormat",
        0x0202 => "JPEGInterchangeFormatLength",
        0x0211 => "YCbCrCoefficients",
        0x0213 => "YCbCrPositioning",
        0x8298 => "Copyright",
        0x8769 => "ExifTag",
        0x8825 => "GPSTag",
        0x4746 => "Rating",
        0x02bc => "XMLPacket",
        0x83bb => "IPTCNAA",
        0x014a => "SubIFD",
        0xc612 => "DNGVersion",
        0xc614 => "UniqueCameraModel",
        0xc621 => "ColorMatrix1",
        0xc628 => "AsShotNeutral",
        0xc62a => "BaselineExposure",
        0xc65a => "CalibrationIlluminant1",
        _ => return None,
    })
}

pub fn exif_name(tag: u16) -> Option<&'static str> {
    Some(match tag {
        0x829a => "ExposureTime",
        0x829d => "FNumber",
        0x8822 => "ExposureProgram",
        0x8827 => "ISOSpeedRatings",
        0x8830 => "SensitivityType",
        0x9000 => "ExifVersion",
        0x9003 => "DateTimeOriginal",
        0x9004 => "DateTimeDigitized",
        0x9010 => "OffsetTime",
        0x9011 => "OffsetTimeOriginal",
        0x9012 => "OffsetTimeDigitized",
        0x9101 => "ComponentsConfiguration",
        0x9102 => "CompressedBitsPerPixel",
        0x9201 => "ShutterSpeedValue",
        0x9202 => "ApertureValue",
        0x9203 => "BrightnessValue",
        0x9204 => "ExposureBiasValue",
        0x9205 => "MaxApertureValue",
        0x9206 => "SubjectDistance",
        0x9207 => "MeteringMode",
        0x9208 => "LightSource",
        0x9209 => "Flash",
        0x920a => "FocalLength",
        0x9214 => "SubjectArea",
        0x927c => "MakerNote",
        0x9286 => "UserComment",
        0x9290 => "SubSecTime",
        0x9291 => "SubSecTimeOriginal",
        0x9292 => "SubSecTimeDigitized",
        0xa000 => "FlashpixVersion",
        0xa001 => "ColorSpace",
        0xa002 => "PixelXDimension",
        0xa003 => "PixelYDimension",
        0xa005 => "InteroperabilityTag",
        0xa20e => "FocalPlaneXResolution",
        0xa20f => "FocalPlaneYResolution",
        0xa210 => "FocalPlaneResolutionUnit",
        0xa217 => "SensingMethod",
        0xa300 => "FileSource",
        0xa301 => "SceneType",
        0xa401 => "CustomRendered",
        0xa402 => "ExposureMode",
        0xa403 => "WhiteBalance",
        0xa404 => "DigitalZoomRatio",
        0xa405 => "FocalLengthIn35mmFilm",
        0xa406 => "SceneCaptureType",
        0xa408 => "Contrast",
        0xa409 => "Saturation",
        0xa40a => "Sharpness",
        0xa420 => "ImageUniqueID",
        0xa430 => "CameraOwnerName",
        0xa431 => "BodySerialNumber",
        0xa432 => "LensSpecification",
        0xa433 => "LensMake",
        0xa434 => "LensModel",
        0xa435 => "LensSerialNumber",
        0xa460 => "CompositeImage",
        _ => return None,
    })
}

pub fn gps_name(tag: u16) -> Option<&'static str> {
    Some(match tag {
        0x0000 => "GPSVersionID",
        0x0001 => "GPSLatitudeRef",
        0x0002 => "GPSLatitude",
        0x0003 => "GPSLongitudeRef",
        0x0004 => "GPSLongitude",
        0x0005 => "GPSAltitudeRef",
        0x0006 => "GPSAltitude",
        0x0007 => "GPSTimeStamp",
        0x0008 => "GPSSatellites",
        0x0009 => "GPSStatus",
        0x000a => "GPSMeasureMode",
        0x000b => "GPSDOP",
        0x000c => "GPSSpeedRef",
        0x000d => "GPSSpeed",
        0x000e => "GPSTrackRef",
        0x000f => "GPSTrack",
        0x0010 => "GPSImgDirectionRef",
        0x0011 => "GPSImgDirection",
        0x0012 => "GPSMapDatum",
        0x001d => "GPSDateStamp",
        0x001f => "GPSHPositioningError",
        _ => return None,
    })
}

pub fn known_type(group: &str, name: &str) -> u16 {
    match (group, name) {
        (_, "Orientation" | "Rating" | "ColorSpace" | "ISOSpeedRatings" | "MeteringMode" | "Flash"
        | "ExposureProgram" | "ResolutionUnit" | "Compression" | "PhotometricInterpretation"
        | "SamplesPerPixel" | "ExposureMode" | "WhiteBalance" | "FocalLengthIn35mmFilm"
        | "PixelXDimension" | "PixelYDimension" | "ImageWidth" | "ImageLength"
        | "BitsPerSample" | "PlanarConfiguration" | "RowsPerStrip" | "YCbCrPositioning"
        | "LightSource" | "SensingMethod" | "CustomRendered" | "SceneCaptureType"
        | "Contrast" | "Saturation" | "Sharpness" | "FocalPlaneResolutionUnit"
        | "SensitivityType" | "CompositeImage" | "SubjectArea") => 3,
        (_, "ExposureTime" | "FNumber" | "FocalLength" | "XResolution" | "YResolution"
        | "GPSLatitude" | "GPSLongitude" | "GPSAltitude" | "GPSTimeStamp" | "LensSpecification"
        | "MaxApertureValue" | "DigitalZoomRatio" | "WhitePoint" | "PrimaryChromaticities"
        | "YCbCrCoefficients" | "CompressedBitsPerPixel" | "SubjectDistance"
        | "FocalPlaneXResolution" | "FocalPlaneYResolution" | "GPSDOP" | "GPSSpeed"
        | "GPSTrack" | "GPSImgDirection" | "GPSHPositioningError") => 5,
        (_, "ExposureBiasValue" | "ShutterSpeedValue" | "BrightnessValue" | "ApertureValue") => 10,
        ("GPSInfo", "GPSAltitudeRef") => 1,
        (_, "GPSVersionID") => 1,
        _ => 2,
    }
}

pub fn encode_value(typ: u16, text: &str, endian: Endian) -> Result<(u32, Vec<u8>)> {
    match typ {
        2 => {
            let mut data = text.as_bytes().to_vec();
            data.push(0);
            Ok((data.len() as u32, data))
        }
        1 | 7 => {
            let data: Result<Vec<u8>> = text
                .split_whitespace()
                .map(|p| p.parse::<u8>().map_err(|_| crate::error::MetaError(format!("bad byte {p}"))))
                .collect();
            let data = data?;
            Ok((data.len() as u32, data))
        }
        3 => encode_ints(text, endian, 2, false),
        8 => encode_ints(text, endian, 2, true),
        4 | 13 => encode_ints(text, endian, 4, false),
        9 => encode_ints(text, endian, 4, true),
        5 | 10 => {
            let mut data = Vec::new();
            let mut count = 0u32;
            for part in text.split_whitespace() {
                let (n, d) = if let Some((a, b)) = part.split_once('/') {
                    (a.parse::<i64>().unwrap_or(0), b.parse::<i64>().unwrap_or(1))
                } else {
                    (part.parse::<i64>().unwrap_or(0), 1)
                };
                if typ == 5 {
                    endian.put_u32(&mut data, n as u32);
                    endian.put_u32(&mut data, d as u32);
                } else {
                    data.extend_from_slice(&(n as i32).to_le_bytes());
                    // rewritten below for endian
                    let _ = d;
                }
                count += 1;
            }
            if typ == 10 {
                data.clear();
                for part in text.split_whitespace() {
                    let (n, d) = if let Some((a, b)) = part.split_once('/') {
                        (a.parse::<i32>().unwrap_or(0), b.parse::<i32>().unwrap_or(1))
                    } else {
                        (part.parse::<i32>().unwrap_or(0), 1)
                    };
                    match endian {
                        Endian::Little => {
                            data.extend_from_slice(&n.to_le_bytes());
                            data.extend_from_slice(&d.to_le_bytes());
                        }
                        Endian::Big => {
                            data.extend_from_slice(&n.to_be_bytes());
                            data.extend_from_slice(&d.to_be_bytes());
                        }
                    }
                }
            }
            Ok((count, data))
        }
        _ => err(format!("unsupported EXIF type {typ}")),
    }
}

fn encode_ints(text: &str, endian: Endian, width: usize, signed: bool) -> Result<(u32, Vec<u8>)> {
    let mut data = Vec::new();
    let mut count = 0u32;
    for part in text.split_whitespace() {
        let v: i64 = part
            .parse()
            .map_err(|_| crate::error::MetaError(format!("bad integer {part}")))?;
        if width == 2 {
            if signed {
                match endian {
                    Endian::Little => data.extend_from_slice(&(v as i16).to_le_bytes()),
                    Endian::Big => data.extend_from_slice(&(v as i16).to_be_bytes()),
                }
            } else {
                endian.put_u16(&mut data, v as u16);
            }
        } else if signed {
            match endian {
                Endian::Little => data.extend_from_slice(&(v as i32).to_le_bytes()),
                Endian::Big => data.extend_from_slice(&(v as i32).to_be_bytes()),
            }
        } else {
            endian.put_u32(&mut data, v as u32);
        }
        count += 1;
    }
    Ok((count, data))
}

/// Rebuild a TIFF/EXIF blob from IFD maps. Pixel offsets already stored in the
/// entries are written back unchanged, so image strips stay where they are.
pub fn write_tiff_blob(endian: Endian, magic: u16, ifds: &[BTreeMap<u16, Entry>]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match endian {
        Endian::Little => out.extend_from_slice(b"II"),
        Endian::Big => out.extend_from_slice(b"MM"),
    }
    endian.put_u16(&mut out, magic);
    endian.put_u32(&mut out, 8);
    let mut cursor_ifds = ifds.to_vec();
    // First pass: lay out IFDs with placeholder offsets, then fill payloads.
    let mut offset = 8usize;
    let mut layouts = Vec::new();
    for ifd in &cursor_ifds {
        let start = offset;
        offset += 2 + ifd.len() * 12 + 4;
        layouts.push(start);
    }
    // payloads
    let mut payload_at: Vec<BTreeMap<u16, usize>> = Vec::new();
    for ifd in &cursor_ifds {
        let mut map = BTreeMap::new();
        for (tag, entry) in ifd {
            if entry.data.len() > 4 {
                if offset % 2 == 1 {
                    offset += 1;
                }
                map.insert(*tag, offset);
                offset += entry.data.len();
            }
        }
        payload_at.push(map);
    }
    out.resize(offset, 0);
    for (i, ifd) in cursor_ifds.iter_mut().enumerate() {
        let start = layouts[i];
        endian_write_u16(endian, &mut out, start, ifd.len() as u16);
        let mut e = start + 2;
        for (tag, entry) in ifd.iter() {
            endian_write_u16(endian, &mut out, e, *tag);
            endian_write_u16(endian, &mut out, e + 2, entry.typ);
            endian_write_u32(endian, &mut out, e + 4, entry.count);
            if entry.data.len() <= 4 {
                out[e + 8..e + 8 + entry.data.len()].copy_from_slice(&entry.data);
            } else {
                let at = payload_at[i][tag];
                endian_write_u32(endian, &mut out, e + 8, at as u32);
                out[at..at + entry.data.len()].copy_from_slice(&entry.data);
            }
            e += 12;
        }
        let next = if i + 1 < layouts.len() {
            layouts[i + 1] as u32
        } else {
            0
        };
        endian_write_u32(endian, &mut out, e, next);
    }
    Ok(out)
}

fn endian_write_u16(endian: Endian, out: &mut [u8], at: usize, v: u16) {
    let b = match endian {
        Endian::Little => v.to_le_bytes(),
        Endian::Big => v.to_be_bytes(),
    };
    out[at..at + 2].copy_from_slice(&b);
}

fn endian_write_u32(endian: Endian, out: &mut [u8], at: usize, v: u32) {
    let b = match endian {
        Endian::Little => v.to_le_bytes(),
        Endian::Big => v.to_be_bytes(),
    };
    out[at..at + 4].copy_from_slice(&b);
}

pub fn make_entry(tag: u16, typ: u16, text: &str, endian: Endian) -> Result<Entry> {
    let (count, data) = encode_value(typ, text, endian)?;
    Ok(Entry {
        tag,
        typ,
        count,
        data,
    })
}
