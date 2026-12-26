//! RAWviewer metadata library.
//!
//! Standard EXIF containers are read with kamadak-exif. JPEG and WebP EXIF
//! bytes are rewritten with img-parts. MakerNote focus fields, CR3, RAF,
//! IPTC and XMP are implemented here from public format layouts.

mod bytes;
mod engine;
mod error;
mod iptc;
mod makernote;
mod tiff;
mod xmp;

use serde_json::{Map, Value};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Mutex;

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_error(msg: impl Into<String>) {
    if let Ok(mut slot) = LAST_ERROR.lock() {
        *slot = msg.into();
    }
}

fn c_path<'a>(path: *const c_char) -> Result<&'a Path, String> {
    if path.is_null() {
        return Err("path is null".into());
    }
    let raw = unsafe { CStr::from_ptr(path) };
    let text = raw.to_str().map_err(|_| "path is not UTF-8".to_string())?;
    Ok(Path::new(text))
}

fn c_json<'a>(text: *const c_char) -> Result<Map<String, Value>, String> {
    if text.is_null() {
        return Err("json is null".into());
    }
    let raw = unsafe { CStr::from_ptr(text) };
    let text = raw.to_str().map_err(|_| "json is not UTF-8".to_string())?;
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    value
        .as_object()
        .cloned()
        .ok_or_else(|| "json must be an object".to_string())
}

fn leak_string(text: String) -> *mut c_char {
    CString::new(text.replace('\0', ""))
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn rv_meta_abi() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn rv_meta_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn rv_meta_last_error() -> *mut c_char {
    let msg = LAST_ERROR.lock().map(|s| s.clone()).unwrap_or_default();
    leak_string(msg)
}

#[no_mangle]
pub extern "C" fn rv_meta_read_exif(path: *const c_char) -> *mut c_char {
    match c_path(path).and_then(|p| engine::read_exif(p).map_err(|e| e.to_string())) {
        Ok(map) => leak_string(serde_json::to_string(&map).unwrap_or_else(|_| "{}".into())),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rv_meta_read_xmp(path: *const c_char) -> *mut c_char {
    match c_path(path).and_then(|p| engine::read_xmp(p).map_err(|e| e.to_string())) {
        Ok(map) => leak_string(serde_json::to_string(&map).unwrap_or_else(|_| "{}".into())),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rv_meta_read_raw_xmp(path: *const c_char) -> *mut c_char {
    match c_path(path).and_then(|p| engine::read_raw_xmp(p).map_err(|e| e.to_string())) {
        Ok(text) => leak_string(text),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rv_meta_read_iptc(path: *const c_char) -> *mut c_char {
    match c_path(path).and_then(|p| engine::read_iptc(p).map_err(|e| e.to_string())) {
        Ok(map) => leak_string(serde_json::to_string(&map).unwrap_or_else(|_| "{}".into())),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

fn write_call(
    path: *const c_char,
    json: *const c_char,
    op: fn(&Path, &Map<String, Value>) -> error::Result<()>,
) -> i32 {
    match c_path(path).and_then(|p| c_json(json).map(|m| (p, m))) {
        Ok((p, map)) => match op(p, &map) {
            Ok(()) => 0,
            Err(e) => {
                set_error(e.to_string());
                1
            }
        },
        Err(e) => {
            set_error(e);
            1
        }
    }
}

#[no_mangle]
pub extern "C" fn rv_meta_modify_exif(path: *const c_char, json: *const c_char) -> i32 {
    write_call(path, json, engine::modify_exif)
}

#[no_mangle]
pub extern "C" fn rv_meta_modify_xmp(path: *const c_char, json: *const c_char) -> i32 {
    write_call(path, json, engine::modify_xmp)
}

#[no_mangle]
pub extern "C" fn rv_meta_modify_iptc(path: *const c_char, json: *const c_char) -> i32 {
    write_call(path, json, engine::modify_iptc)
}
