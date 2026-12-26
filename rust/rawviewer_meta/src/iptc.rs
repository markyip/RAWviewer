use crate::error::{err, Result};
use serde_json::{Map, Value};

const APP13: &[u8] = b"Photoshop 3.0\0";

pub fn read_iptc_from_app13(payload: &[u8]) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(iim) = iptc_iim(payload) else {
        return out;
    };
    let mut i = 0;
    let mut bag: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    while i + 5 <= iim.len() {
        if iim[i] != 0x1c {
            break;
        }
        let record = iim[i + 1];
        let dataset = iim[i + 2];
        let len = u16::from_be_bytes([iim[i + 3], iim[i + 4]]) as usize;
        i += 5;
        if i + len > iim.len() {
            break;
        }
        let raw = &iim[i..i + len];
        i += len;
        let text = decode_iptc_text(raw);
        if record == 1 && dataset == 90 {
            out.insert(
                "Iptc.Envelope.CharacterSet".into(),
                Value::String(String::from_utf8_lossy(raw).into_owned()),
            );
            continue;
        }
        if record != 2 {
            continue;
        }
        let Some(name) = dataset_name(dataset) else {
            continue;
        };
        bag.entry(format!("Iptc.Application2.{name}"))
            .or_default()
            .push(text);
    }
    for (k, vals) in bag {
        if vals.len() == 1 && !k.ends_with("Byline") && !k.ends_with("Keywords") {
            out.insert(k, Value::String(vals[0].clone()));
        } else {
            out.insert(k, Value::Array(vals.into_iter().map(Value::String).collect()));
        }
    }
    out
}

pub fn write_app13(existing: Option<&[u8]>, changes: &Map<String, Value>) -> Result<Vec<u8>> {
    let mut current = existing
        .map(read_iptc_from_app13)
        .unwrap_or_default();
    for (k, v) in changes {
        if v.is_null() {
            current.remove(k);
        } else {
            current.insert(k.clone(), v.clone());
        }
    }
    let mut iim = Vec::new();
    // UTF-8
    push_iim(&mut iim, 1, 90, b"\x1b%G");
    for (key, value) in &current {
        let Some(name) = key.strip_prefix("Iptc.Application2.") else {
            continue;
        };
        let Some(dataset) = dataset_id(name) else {
            continue;
        };
        match value {
            Value::Array(items) => {
                for item in items {
                    if let Some(text) = item.as_str() {
                        push_iim(&mut iim, 2, dataset, text.as_bytes());
                    }
                }
            }
            Value::String(text) => push_iim(&mut iim, 2, dataset, text.as_bytes()),
            _ => {}
        }
    }
    let mut payload = Vec::new();
    payload.extend_from_slice(APP13);
    // IRB: 8BIM, resource 0x0404, empty pascal name, size, data
    payload.extend_from_slice(b"8BIM");
    payload.extend_from_slice(&0x0404u16.to_be_bytes());
    payload.extend_from_slice(&[0, 0]);
    payload.extend_from_slice(&(iim.len() as u32).to_be_bytes());
    payload.extend_from_slice(&iim);
    if payload.len() % 2 == 1 {
        payload.push(0);
    }
    Ok(payload)
}

fn push_iim(out: &mut Vec<u8>, record: u8, dataset: u8, data: &[u8]) {
    out.push(0x1c);
    out.push(record);
    out.push(dataset);
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    out.extend_from_slice(data);
}

fn iptc_iim(payload: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    if payload.starts_with(APP13) {
        i = APP13.len();
    }
    while i + 8 <= payload.len() {
        if &payload[i..i + 4] != b"8BIM" {
            break;
        }
        let resource = u16::from_be_bytes([payload[i + 4], payload[i + 5]]);
        let name_len = payload[i + 6] as usize;
        let mut p = i + 7 + name_len;
        if (name_len + 1) % 2 == 1 {
            p += 1;
        }
        if p + 4 > payload.len() {
            return None;
        }
        let size = u32::from_be_bytes(payload[p..p + 4].try_into().ok()?) as usize;
        p += 4;
        if p + size > payload.len() {
            return None;
        }
        if resource == 0x0404 {
            return Some(&payload[p..p + size]);
        }
        p += size;
        if size % 2 == 1 {
            p += 1;
        }
        i = p;
    }
    None
}

fn decode_iptc_text(raw: &[u8]) -> String {
    String::from_utf8(raw.to_vec()).unwrap_or_else(|_| raw.iter().map(|b| *b as char).collect())
}

fn dataset_name(dataset: u8) -> Option<&'static str> {
    Some(match dataset {
        5 => "ObjectName",
        25 => "Keywords",
        55 => "DateCreated",
        60 => "TimeCreated",
        80 => "Byline",
        120 => "Caption",
        116 => "Copyright",
        _ => return None,
    })
}

fn dataset_id(name: &str) -> Option<u8> {
    Some(match name {
        "ObjectName" => 5,
        "Keywords" => 25,
        "DateCreated" => 55,
        "TimeCreated" => 60,
        "Byline" => 80,
        "Caption" => 120,
        "Copyright" => 116,
        _ => return None,
    })
}

pub fn jpeg_iptc_segment(data: &[u8]) -> Option<Vec<u8>> {
    let mut i = 2usize;
    if data.len() < 4 || data[0] != 0xff || data[1] != 0xd8 {
        return None;
    }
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
        if marker == 0xed {
            return Some(data[i + 4..i + 2 + len].to_vec());
        }
        i += 2 + len;
    }
    None
}

pub fn replace_jpeg_app13(data: &[u8], app13: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 4 || data[0] != 0xff || data[1] != 0xd8 {
        return err("not a JPEG");
    }
    let mut out = Vec::from(&data[..2]);
    let mut i = 2usize;
    let mut inserted = false;
    while i + 4 <= data.len() {
        if data[i] != 0xff {
            out.extend_from_slice(&data[i..]);
            break;
        }
        let marker = data[i + 1];
        if marker == 0xda {
            if !inserted {
                write_segment(&mut out, 0xed, app13)?;
                inserted = true;
            }
            out.extend_from_slice(&data[i..]);
            return Ok(out);
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        if len < 2 || i + 2 + len > data.len() {
            return err("truncated JPEG segment");
        }
        if marker == 0xed {
            if !inserted {
                write_segment(&mut out, 0xed, app13)?;
                inserted = true;
            }
        } else {
            out.extend_from_slice(&data[i..i + 2 + len]);
        }
        i += 2 + len;
    }
    if !inserted {
        return err("JPEG has no scan");
    }
    Ok(out)
}

fn write_segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) -> Result<()> {
    if payload.len() + 2 > 65535 {
        return err("JPEG segment too large");
    }
    out.push(0xff);
    out.push(marker);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
    Ok(())
}
