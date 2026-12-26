use crate::error::{err, Result};
use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::{Reader, Writer};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::Cursor;

const NS: &[(&str, &str)] = &[
    ("dc", "http://purl.org/dc/elements/1.1/"),
    ("xmp", "http://ns.adobe.com/xap/1.0/"),
    ("exif", "http://ns.adobe.com/exif/1.0/"),
    ("photoshop", "http://ns.adobe.com/photoshop/1.0/"),
    ("tiff", "http://ns.adobe.com/tiff/1.0/"),
];

pub fn read_xmp_map(packet: &str) -> Map<String, Value> {
    let mut reader = Reader::from_str(packet);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut out = Map::new();
    let mut stack: Vec<String> = Vec::new();
    let mut current_key: Option<String> = None;
    let mut lang: Option<String> = None;
    let mut list: Vec<String> = Vec::new();
    let mut in_list = false;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let name = local_name(e.name().as_ref());
                stack.push(name.clone());
                if let Some(key) = xmp_key(&stack) {
                    current_key = Some(key);
                    lang = attr_lang(&e);
                    in_list = false;
                    list.clear();
                }
                if name == "li" {
                    in_list = true;
                    lang = attr_lang(&e).or(lang.clone());
                }
            }
            Ok(Event::Empty(e)) => {
                let name = local_name(e.name().as_ref());
                // Attribute form: dc:title is usually an element, but Rating can be an attribute.
                for attr in e.attributes().flatten() {
                    let an = local_name(attr.key.as_ref());
                    if let Some(prefix) = attr_prefix(attr.key.as_ref()) {
                        let key = format!("Xmp.{prefix}.{an}");
                        let val = attr
                            .decode_and_unescape_value(reader.decoder())
                            .map(|v| v.into_owned())
                            .unwrap_or_default();
                        out.insert(key, Value::String(val));
                    }
                }
                let _ = name;
            }
            Ok(Event::Text(t)) => {
                let text = t.unescape().map(|v| v.into_owned()).unwrap_or_default();
                if text.is_empty() {
                    buf.clear();
                    continue;
                }
                if in_list {
                    list.push(text);
                } else if let Some(key) = current_key.clone() {
                    if let Some(lang) = lang.clone() {
                        out.insert(key, json!({ format!("lang=\"{lang}\"") : text }));
                    } else {
                        out.insert(key, Value::String(text));
                    }
                }
            }
            Ok(Event::End(e)) => {
                let name = local_name(e.name().as_ref());
                if matches!(name.as_str(), "Alt" | "Seq" | "Bag") {
                    if let Some(key) = current_key.clone() {
                        if !list.is_empty() {
                            if key.ends_with(".title")
                                || key.ends_with(".description")
                                || key.ends_with(".rights")
                            {
                                let text = list.first().cloned().unwrap_or_default();
                                let lang = lang.clone().unwrap_or_else(|| "x-default".into());
                                out.insert(key, json!({ format!("lang=\"{lang}\"") : text }));
                            } else {
                                out.insert(
                                    key,
                                    Value::Array(list.iter().cloned().map(Value::String).collect()),
                                );
                            }
                        }
                    }
                    in_list = false;
                    list.clear();
                }
                if name != "li" {
                    current_key = None;
                    lang = None;
                }
                stack.pop();
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    // Attribute properties on rdf:Description, captured while scanning starts.
    let mut reader = Reader::from_str(packet);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                for attr in e.attributes().flatten() {
                    if let Some(prefix) = attr_prefix(attr.key.as_ref()) {
                        let an = local_name(attr.key.as_ref());
                        if an == "about" {
                            continue;
                        }
                        let key = format!("Xmp.{prefix}.{an}");
                        if out.contains_key(&key) {
                            continue;
                        }
                        let val = attr
                            .decode_and_unescape_value(reader.decoder())
                            .map(|v| v.into_owned())
                            .unwrap_or_default();
                        out.insert(key, Value::String(val));
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    out
}

fn local_name(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    s.rsplit(':').next().unwrap_or(&s).to_string()
}

fn attr_prefix(raw: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(raw);
    let (prefix, _) = s.split_once(':')?;
    if prefix == "xml" || prefix == "xmlns" || prefix == "rdf" || prefix == "x" {
        return None;
    }
    Some(prefix.to_string())
}

fn attr_lang(e: &BytesStart<'_>) -> Option<String> {
    for attr in e.attributes().flatten() {
        let key = String::from_utf8_lossy(attr.key.as_ref());
        if key == "xml:lang" || key.ends_with(":lang") {
            return Some(String::from_utf8_lossy(&attr.value).into_owned());
        }
    }
    None
}

fn xmp_key(stack: &[String]) -> Option<String> {
    // stack holds local names only; recover prefix from the last names we stored.
    // We store "prefix:local" in a parallel way by re-reading is hard, so keys are
    // filled from element names in the start handler via a thread-local? Simpler:
    // the start handler pushes local name only. Rebuild from known leaf names.
    let leaf = stack.last()?;
    let parent = stack.iter().rev().nth(1).map(|s| s.as_str()).unwrap_or("");
    let _ = parent;
    match leaf.as_str() {
        "title" | "description" | "rights" | "creator" | "subject" => {
            Some(format!("Xmp.dc.{leaf}"))
        }
        "Rating" | "Label" | "CreateDate" | "ModifyDate" | "CreatorTool" => {
            Some(format!("Xmp.xmp.{leaf}"))
        }
        "DateTimeOriginal" | "DateTimeDigitized" => Some(format!("Xmp.exif.{leaf}")),
        "DateCreated" => Some("Xmp.photoshop.DateCreated".into()),
        _ => None,
    }
}

pub fn apply_xmp(packet: Option<&str>, changes: &Map<String, Value>) -> Result<String> {
    let mut props = if let Some(packet) = packet {
        read_xmp_map(packet)
    } else {
        Map::new()
    };
    for (k, v) in changes {
        if v.is_null() {
            props.remove(k);
        } else {
            props.insert(k.clone(), v.clone());
        }
    }
    write_packet(&props)
}

fn write_packet(props: &Map<String, Value>) -> Result<String> {
    let mut writer = Writer::new(Cursor::new(Vec::new()));
    // Processing instructions are not text nodes: the writer would escape them.
    writer
        .get_mut()
        .get_mut()
        .extend_from_slice("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>".as_bytes());
    let mut meta = BytesStart::new("x:xmpmeta");
    meta.push_attribute(("xmlns:x", "adobe:ns:meta/"));
    writer
        .write_event(Event::Start(meta))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    let mut rdf = BytesStart::new("rdf:RDF");
    rdf.push_attribute(("xmlns:rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"));
    writer
        .write_event(Event::Start(rdf))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    let mut desc = BytesStart::new("rdf:Description");
    desc.push_attribute(("rdf:about", ""));
    for (prefix, uri) in NS {
        desc.push_attribute((format!("xmlns:{prefix}").as_str(), *uri));
    }
    // Attributes for simple xmp/exif/photoshop values.
    let mut elements = Vec::new();
    for (key, value) in props {
        let Some(rest) = key.strip_prefix("Xmp.") else {
            continue;
        };
        let Some((prefix, name)) = rest.split_once('.') else {
            continue;
        };
        if value.is_object() || value.is_array() || matches!(name, "title" | "description" | "rights" | "creator")
        {
            elements.push((prefix.to_string(), name.to_string(), value.clone()));
        } else if let Some(text) = value_text(value) {
            desc.push_attribute((format!("{prefix}:{name}").as_str(), text.as_str()));
        }
    }
    writer
        .write_event(Event::Start(desc))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    for (prefix, name, value) in elements {
        write_element(&mut writer, &prefix, &name, &value)?;
    }
    writer
        .write_event(Event::End(BytesEnd::new("rdf:Description")))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    writer
        .write_event(Event::End(BytesEnd::new("rdf:RDF")))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    writer
        .write_event(Event::End(BytesEnd::new("x:xmpmeta")))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    writer
        .get_mut()
        .get_mut()
        .extend_from_slice(b"<?xpacket end=\"w\"?>");
    let bytes = writer.into_inner().into_inner();
    String::from_utf8(bytes).map_err(|e| crate::error::MetaError(e.to_string()))
}

fn write_element(
    writer: &mut Writer<Cursor<Vec<u8>>>,
    prefix: &str,
    name: &str,
    value: &Value,
) -> Result<()> {
    let tag = format!("{prefix}:{name}");
    writer
        .write_event(Event::Start(BytesStart::new(&tag)))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    if let Some(obj) = value.as_object() {
        writer
            .write_event(Event::Start(BytesStart::new("rdf:Alt")))
            .map_err(|e| crate::error::MetaError(e.to_string()))?;
        for (lang, text) in obj {
            let lang = lang
                .strip_prefix("lang=\"")
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or("x-default");
            let mut li = BytesStart::new("rdf:li");
            li.push_attribute(("xml:lang", lang));
            writer
                .write_event(Event::Start(li))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
            writer
                .write_event(Event::Text(BytesText::new(&value_text(text).unwrap_or_default())))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
            writer
                .write_event(Event::End(BytesEnd::new("rdf:li")))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("rdf:Alt")))
            .map_err(|e| crate::error::MetaError(e.to_string()))?;
    } else if let Some(arr) = value.as_array() {
        let kind = if name == "creator" { "rdf:Seq" } else { "rdf:Bag" };
        writer
            .write_event(Event::Start(BytesStart::new(kind)))
            .map_err(|e| crate::error::MetaError(e.to_string()))?;
        for item in arr {
            writer
                .write_event(Event::Start(BytesStart::new("rdf:li")))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
            writer
                .write_event(Event::Text(BytesText::new(&value_text(item).unwrap_or_default())))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
            writer
                .write_event(Event::End(BytesEnd::new("rdf:li")))
                .map_err(|e| crate::error::MetaError(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new(kind)))
            .map_err(|e| crate::error::MetaError(e.to_string()))?;
    } else if let Some(text) = value_text(value) {
        writer
            .write_event(Event::Text(BytesText::new(&text)))
            .map_err(|e| crate::error::MetaError(e.to_string()))?;
    }
    writer
        .write_event(Event::End(BytesEnd::new(&tag)))
        .map_err(|e| crate::error::MetaError(e.to_string()))?;
    Ok(())
}

fn value_text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

pub fn find_xmp_packet(data: &[u8]) -> Option<String> {
    let start = find_bytes(data, b"<x:xmpmeta")?;
    let end_rel = find_bytes(&data[start..], b"</x:xmpmeta>")?;
    let end = start + end_rel + b"</x:xmpmeta>".len();
    String::from_utf8(data[start..end].to_vec()).ok()
}

fn find_bytes(data: &[u8], needle: &[u8]) -> Option<usize> {
    data.windows(needle.len()).position(|w| w == needle)
}

#[allow(dead_code)]
fn unused() {
    let _ = BTreeMap::<String, String>::new();
    let _ = err::<()>("");
}
