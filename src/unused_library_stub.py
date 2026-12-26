"""Replace unused libraries with same-name stubs whose functions do nothing.

macOS already does this for OpenCV's video libraries and libheif's HEIC encoder.
Linux and Windows ship the same unused pieces under different file names. The
loader still needs each file and the symbols its users import, so the file stays
and those functions return 0. A file an import still needs is never deleted.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# Prefixes match the macOS list in build.py, plus the hashed Linux/Windows names.
_X265_PREFIX = "libx265"
_OPENCV_FFMPEG_PREFIXES = (
    "libavcodec",
    "libavdevice",
    "libavformat",
    "libavutil",
    "libswscale",
)
_WINDOWS_OPENCV_VIDEO_PREFIX = "opencv_videoio_ffmpeg"


def stub_unused_libraries(root: str | os.PathLike, log=print) -> list[str]:
    """Swap unused libraries under ``root`` for stubs with the same file names.

    Returns the replaced paths. Raises if libx265 is present and cannot be
    replaced: deleting it would stop HEIC decoding.
    """
    root_path = Path(root)
    replaced = []
    folders = set()
    formerly_needed = set()
    kept = set()
    for lib, plugin in _unused_libraries(root_path):
        before = lib.stat().st_size
        if sys.platform.startswith("linux") or ".so" in lib.name:
            try:
                formerly_needed |= _elf_needed(lib)
            except (OSError, ValueError, struct.error):
                pass
        if sys.platform == "win32" or lib.suffix.lower() == ".dll":
            _stub_windows_dll(lib, root_path, plugin=plugin)
        elif sys.platform.startswith("linux") or ".so" in lib.name:
            _stub_linux_so(lib, root_path)
        else:
            raise RuntimeError(f"No stub for {lib}")
        after = lib.stat().st_size
        if after >= before:
            raise RuntimeError(f"{lib.name} was not replaced ({before} -> {after} bytes)")
        log(f"Replaced unused {lib.name} ({before / 1e6:.1f} MB) with a {after}-byte stand-in")
        replaced.append(str(lib))
        folders.add(lib.parent)
        kept.add(lib.resolve())
        try:
            soname = _elf_soname(lib)
        except (OSError, ValueError, struct.error):
            soname = None
        kept.add(lib.name)
        if soname:
            kept.add(soname)
    _drop_linux_orphans(root_path, folders, formerly_needed, kept, log)
    return replaced


def _unused_libraries(root: Path) -> list[tuple[Path, bool]]:
    found = []
    for lib in _libraries_named(root, (_X265_PREFIX,)):
        found.append((lib, False))
    for lib in _opencv_ffmpeg_libraries(root):
        found.append((lib, False))
    for lib in _windows_opencv_video_plugins(root):
        found.append((lib, True))
    return found


def _libraries_named(root: Path, prefixes: tuple[str, ...]) -> list[Path]:
    if not root.is_dir():
        return []
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.startswith(prefixes):
                continue
            if not (name.endswith(".dll") or ".so" in name or name.endswith(".dylib")):
                continue
            path = Path(dirpath) / name
            if path.is_file() and not path.is_symlink():
                found.append(path)
    return sorted(found)


def _opencv_ffmpeg_libraries(root: Path) -> list[Path]:
    found = []
    for lib in _libraries_named(root, _OPENCV_FFMPEG_PREFIXES):
        parts = {part.lower() for part in lib.parts}
        if "cv2" in parts or any(part.startswith("opencv") for part in parts):
            found.append(lib)
    return found


def _windows_opencv_video_plugins(root: Path) -> list[Path]:
    found = []
    for lib in _libraries_named(root, (_WINDOWS_OPENCV_VIDEO_PREFIX,)):
        if lib.suffix.lower() == ".dll":
            found.append(lib)
    return found


def _stub_linux_so(lib: Path, root: Path) -> None:
    consumers = _linux_consumers(lib, root)
    defined = _elf_defined_funcs(lib)
    defined_objects = {name for name, kind in _elf_symbols(lib, defined=True).items() if kind != 2}
    lib_versions = set(_elf_verdefs(lib).values())
    wanted = {}
    for user in consumers:
        for name, version in _elf_undefined_versions(user).items():
            if name not in defined and name not in defined_objects:
                continue
            if lib_versions and version and version not in lib_versions:
                continue
            if name in defined_objects:
                raise RuntimeError(f"{lib.name}: {user.name} needs the variable {name}")
            wanted[name] = version if version in lib_versions else None
    if not wanted:
        raise RuntimeError(f"{lib.name}: no imported functions to stand in for")
    missing = set(wanted) - defined
    if missing:
        raise RuntimeError(f"{lib.name}: cannot stand in for {', '.join(sorted(missing))}")
    soname = _elf_soname(lib) or lib.name
    source = "".join(f"void *{name}(void) {{ return 0; }}\n" for name in sorted(wanted))
    versions = {}
    for name, version in wanted.items():
        if version:
            versions.setdefault(version, []).append(name)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "stub.c"
        out = Path(tmp) / "stub.so"
        src.write_text(source, encoding="utf-8")
        cmd = ["gcc", "-shared", "-fPIC", "-Os", "-Wl,-soname," + soname, "-o", str(out), str(src)]
        if versions:
            script = Path(tmp) / "stub.map"
            blocks = []
            for version, names in versions.items():
                body = "\n    ".join(f"{name};" for name in sorted(names))
                blocks.append(f"{version} {{\n    global:\n    {body}\n}};")
            script.write_text("\n".join(blocks) + "\n", encoding="utf-8")
            cmd[1:1] = ["-Wl,--version-script," + str(script)]
        subprocess.run(cmd, check=True)
        shutil.copy2(out, lib)


def _linux_consumers(lib: Path, root: Path) -> list[Path]:
    names = {lib.name}
    soname = _elf_soname(lib)
    if soname:
        names.add(soname)
    consumers = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if ".so" not in name:
                continue
            path = Path(dirpath) / name
            if path == lib or not path.is_file() or path.is_symlink():
                continue
            try:
                needed = _elf_needed(path)
            except (OSError, ValueError, struct.error):
                continue
            if names & needed:
                consumers.append(path)
    if not consumers:
        raise RuntimeError(f"{lib.name}: nothing in the package links it")
    return consumers


def _drop_linux_orphans(
    root: Path, folders: set[Path], formerly_needed: set[str], kept: set, log
) -> None:
    """Drop Linux libraries that only a stubbed library still needed.

    A file stays when any remaining binary still names it, including the stubs
    the loader opens by file name. Python modules stay: the interpreter loads them.
    """
    if not sys.platform.startswith("linux") or not folders or not formerly_needed:
        return
    while True:
        linked = set()
        binaries = []
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if ".so" not in name:
                    continue
                path = Path(dirpath) / name
                if not path.is_file() or path.is_symlink():
                    continue
                binaries.append(path)
                try:
                    linked |= _elf_needed(path)
                except (OSError, ValueError, struct.error):
                    continue
        orphans = []
        for path in binaries:
            if path.parent not in folders or path.resolve() in kept or path.name in kept:
                continue
            if path.suffix == ".so" and ".so." not in path.name:
                continue
            names = {path.name}
            try:
                soname = _elf_soname(path)
            except (OSError, ValueError, struct.error):
                continue
            if soname:
                names.add(soname)
                if soname in kept:
                    continue
            if not (names & formerly_needed):
                continue
            if names & linked:
                continue
            orphans.append(path)
        if not orphans:
            break
        for path in orphans:
            size = path.stat().st_size
            path.unlink()
            log(f"Removed {path.name} ({size / 1e6:.1f} MB); nothing links it any more")
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink() and not path.exists():
                path.unlink()
                log(f"Removed dangling link {path.name}")


def _stub_windows_dll(lib: Path, root: Path, plugin: bool) -> None:
    consumers = _windows_consumers(lib, root, required=not plugin)
    wanted = set()
    exports = _pe_exports(lib)
    for user in consumers:
        wanted |= _pe_imports_from(user, lib.name) & exports
    if plugin and not wanted:
        wanted = exports
    if not wanted:
        raise RuntimeError(f"{lib.name}: no imported functions to stand in for")
    lib.write_bytes(_windows_stub_dll(lib.name, sorted(wanted)))


def _windows_consumers(lib: Path, root: Path, required: bool) -> list[Path]:
    consumers = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.lower().endswith((".dll", ".pyd")):
                continue
            path = Path(dirpath) / name
            if path == lib or not path.is_file():
                continue
            try:
                imports = _pe_import_dlls(path)
            except (OSError, ValueError, struct.error):
                continue
            if lib.name.lower() in {item.lower() for item in imports}:
                consumers.append(path)
    if required and not consumers:
        raise RuntimeError(f"{lib.name}: nothing in the package links it")
    return consumers


# --- ELF64 -----------------------------------------------------------------

def _elf_sections(data: bytes):
    if data[:4] != b"\x7fELF" or data[4] != 2:
        raise ValueError("not ELF64")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, _flags, _addr, offset, size, link, _info, _align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, off
        )
        sections.append(
            {
                "name_off": name,
                "type": typ,
                "offset": offset,
                "size": size,
                "link": link,
                "entsize": entsize,
            }
        )
    shstr = sections[e_shstrndx]
    shstrtab = data[shstr["offset"] : shstr["offset"] + shstr["size"]]
    for section in sections:
        end = shstrtab.find(b"\0", section["name_off"])
        section["name"] = shstrtab[section["name_off"] : end].decode()
    return sections


def _elf_dynamic(data: bytes):
    sections = _elf_sections(data)
    dynamic = next(s for s in sections if s["name"] == ".dynamic")
    dynstr = sections[dynamic["link"]]
    strings = data[dynstr["offset"] : dynstr["offset"] + dynstr["size"]]
    entries = []
    for off in range(dynamic["offset"], dynamic["offset"] + dynamic["size"], 16):
        tag, val = struct.unpack_from("<QQ", data, off)
        if tag == 0:
            break
        entries.append((tag, val))
    return entries, strings


def _dyn_string(strings: bytes, offset: int) -> str:
    end = strings.find(b"\0", offset)
    return strings[offset:end].decode()


def _elf_needed(path: Path) -> set[str]:
    data = path.read_bytes()
    entries, strings = _elf_dynamic(data)
    return {_dyn_string(strings, val) for tag, val in entries if tag == 1}


def _elf_soname(path: Path) -> str | None:
    data = path.read_bytes()
    entries, strings = _elf_dynamic(data)
    for tag, val in entries:
        if tag == 14:
            return _dyn_string(strings, val)
    return None


def _elf_dynsym(path: Path):
    data = path.read_bytes()
    sections = _elf_sections(data)
    dynsym = next(s for s in sections if s["name"] == ".dynsym")
    dynstr = sections[dynsym["link"]]
    strings = data[dynstr["offset"] : dynstr["offset"] + dynstr["size"]]
    versions = _elf_gnu_versions(data, sections)
    entsize = dynsym["entsize"] or 24
    entries = []
    index = 0
    for off in range(dynsym["offset"], dynsym["offset"] + dynsym["size"], entsize):
        st_name, st_info, _other, st_shndx, _value, _size = struct.unpack_from("<IBBHQQ", data, off)
        name = _dyn_string(strings, st_name) if st_name else ""
        entries.append(
            {
                "name": name,
                "kind": st_info & 0xF,
                "defined": st_shndx != 0,
                "version": versions[index] if index < len(versions) else None,
            }
        )
        index += 1
    return entries


def _elf_gnu_versions(data: bytes, sections) -> list[int | None]:
    versym = next((s for s in sections if s["name"] == ".gnu.version"), None)
    if versym is None:
        return []
    count = versym["size"] // 2
    raw = struct.unpack_from("<" + "H" * count, data, versym["offset"])
    defs = _parse_verdefs(data, sections)
    needs = _parse_verneeds(data, sections)
    out = []
    for value in raw:
        index = value & 0x7FFF
        if index <= 1:
            out.append(None)
        elif index in defs:
            out.append(defs[index])
        else:
            out.append(needs.get(index))
    return out


def _parse_verdefs(data: bytes, sections) -> dict[int, str]:
    section = next((s for s in sections if s["name"] == ".gnu.version_d"), None)
    if section is None:
        return {}
    strings = data[sections[section["link"]]["offset"] :][: sections[section["link"]]["size"]]
    found = {}
    off = section["offset"]
    end = section["offset"] + section["size"]
    while off + 20 <= end:
        _version, flags, ndx, count, _hash, aux, nxt = struct.unpack_from("<HHHHIII", data, off)
        name = None
        aoff = off + aux
        for _ in range(count):
            vda_name, vda_next = struct.unpack_from("<II", data, aoff)
            if name is None:
                name = _dyn_string(strings, vda_name)
            if vda_next == 0:
                break
            aoff += vda_next
        if name and not (flags & 1):
            found[ndx] = name
        if nxt == 0:
            break
        off += nxt
    return found


def _parse_verneeds(data: bytes, sections) -> dict[int, str]:
    section = next((s for s in sections if s["name"] == ".gnu.version_r"), None)
    if section is None:
        return {}
    strings = data[sections[section["link"]]["offset"] :][: sections[section["link"]]["size"]]
    found = {}
    off = section["offset"]
    end = section["offset"] + section["size"]
    while off + 16 <= end:
        _version, count, _file, aux, nxt = struct.unpack_from("<HHIII", data, off)
        aoff = off + aux
        for _ in range(count):
            _hash, _flags, other, name_off, vna_next = struct.unpack_from("<IHHII", data, aoff)
            found[other & 0x7FFF] = _dyn_string(strings, name_off)
            if vna_next == 0:
                break
            aoff += vna_next
        if nxt == 0:
            break
        off += nxt
    return found


def _elf_verdefs(path: Path) -> dict[int, str]:
    data = path.read_bytes()
    return _parse_verdefs(data, _elf_sections(data))


def _elf_symbols(path: Path, defined: bool) -> dict[str, int]:
    out = {}
    for entry in _elf_dynsym(path):
        if not entry["name"] or entry["defined"] != defined:
            continue
        out[entry["name"]] = entry["kind"]
    return out


def _elf_undefined_versions(path: Path) -> dict[str, str | None]:
    out = {}
    for entry in _elf_dynsym(path):
        if entry["name"] and not entry["defined"]:
            out[entry["name"]] = entry["version"]
    return out


def _elf_undefined(path: Path) -> set[str]:
    return set(_elf_symbols(path, defined=False))


def _elf_defined_funcs(path: Path) -> set[str]:
    return {name for name, kind in _elf_symbols(path, defined=True).items() if kind == 2}


# --- PE32+ -----------------------------------------------------------------

def _pe_rva_map(data: bytes):
    if data[:2] != b"MZ":
        raise ValueError("not PE")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew : e_lfanew + 4] != b"PE\0\0":
        raise ValueError("not PE")
    machine, num_sections, _timedate, _sym, _nsyms, size_opt, _chars = struct.unpack_from(
        "<HHIIIHH", data, e_lfanew + 4
    )
    if machine != 0x8664:
        raise ValueError("not PE32+")
    magic = struct.unpack_from("<H", data, e_lfanew + 24)[0]
    if magic != 0x20B:
        raise ValueError("not PE32+")
    dd_off = e_lfanew + 24 + 112
    sect_off = e_lfanew + 24 + size_opt
    sections = []
    for i in range(num_sections):
        off = sect_off + i * 40
        vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((va, rawptr, rawsize, vsize))

    def rva_to_off(rva: int) -> int:
        for va, rawptr, rawsize, vsize in sections:
            if va <= rva < va + max(rawsize, vsize):
                return rawptr + (rva - va)
        raise ValueError(hex(rva))

    return dd_off, rva_to_off


def _pe_import_dlls(path: Path) -> set[str]:
    data = path.read_bytes()
    dd_off, rva_to_off = _pe_rva_map(data)
    import_rva, _size = struct.unpack_from("<II", data, dd_off + 8)
    if not import_rva:
        return set()
    names = set()
    off = rva_to_off(import_rva)
    while True:
        ilt, _td, _fwd, name_rva, iat = struct.unpack_from("<IIIII", data, off)
        if ilt == name_rva == iat == 0:
            break
        names.add(data[rva_to_off(name_rva) :].split(b"\0", 1)[0].decode())
        off += 20
    return names


def _pe_imports_from(path: Path, dll_name: str) -> set[str]:
    data = path.read_bytes()
    dd_off, rva_to_off = _pe_rva_map(data)
    import_rva, _size = struct.unpack_from("<II", data, dd_off + 8)
    if not import_rva:
        return set()
    off = rva_to_off(import_rva)
    wanted = set()
    while True:
        ilt, _td, _fwd, name_rva, iat = struct.unpack_from("<IIIII", data, off)
        if ilt == name_rva == iat == 0:
            break
        dll = data[rva_to_off(name_rva) :].split(b"\0", 1)[0].decode()
        if dll.lower() == dll_name.lower():
            thunk_rva = ilt or iat
            toff = rva_to_off(thunk_rva)
            while True:
                thunk = struct.unpack_from("<Q", data, toff)[0]
                if thunk == 0:
                    break
                if thunk & (1 << 63):
                    raise RuntimeError(f"{path.name} imports {dll_name} by ordinal")
                wanted.add(data[rva_to_off(thunk) + 2 :].split(b"\0", 1)[0].decode())
                toff += 8
        off += 20
    return wanted


def _pe_exports(path: Path) -> set[str]:
    data = path.read_bytes()
    dd_off, rva_to_off = _pe_rva_map(data)
    export_rva, export_size = struct.unpack_from("<II", data, dd_off)
    if not export_rva or not export_size:
        return set()
    off = rva_to_off(export_rva)
    (
        _flags,
        _timedate,
        _major,
        _minor,
        _name,
        _base,
        _nfuncs,
        nnames,
        _funcs,
        names_rva,
        _ords,
    ) = struct.unpack_from("<IIHHIIIIIII", data, off)
    names = set()
    name_table = rva_to_off(names_rva)
    for i in range(nnames):
        name_rva = struct.unpack_from("<I", data, name_table + i * 4)[0]
        names.add(data[rva_to_off(name_rva) :].split(b"\0", 1)[0].decode())
    return names


def _windows_stub_dll(dll_name: str, exports: list[str]) -> bytes:
    """A PE32+ DLL whose named exports all return 0.

    The user's PC has no compiler, so the installer writes the DLL itself.
    """
    if not exports:
        raise ValueError("stub DLL needs at least one export")

    # x64: DllMain returns TRUE; each export returns 0.
    dllmain = bytes.fromhex("48c7c001000000c3")
    ret0 = bytes.fromhex("31c0c3")
    text = bytearray(dllmain)
    export_rvas_in_text = []
    for _name in exports:
        export_rvas_in_text.append(len(text))
        text.extend(ret0)

    section_align = 0x1000
    file_align = 0x200
    text_rva = 0x1000
    edata_rva = 0x2000

    n = len(exports)
    dir_size = 40
    addr_table_off = dir_size
    name_ptr_off = addr_table_off + 4 * n
    ord_table_off = name_ptr_off + 4 * n
    strings_off = ord_table_off + 2 * n

    dll_name_bytes = dll_name.encode("ascii") + b"\0"
    export_name_bytes = [name.encode("ascii") + b"\0" for name in exports]
    strings = bytearray(dll_name_bytes)
    name_rvas = []
    for raw in export_name_bytes:
        name_rvas.append(edata_rva + strings_off + len(strings))
        strings.extend(raw)
    dll_name_rva = edata_rva + strings_off

    edata = bytearray(strings_off + len(strings))
    struct.pack_into(
        "<IIHHIIIIIII",
        edata,
        0,
        0,
        0,
        0,
        0,
        dll_name_rva,
        1,
        n,
        n,
        edata_rva + addr_table_off,
        edata_rva + name_ptr_off,
        edata_rva + ord_table_off,
    )
    for i, text_off in enumerate(export_rvas_in_text):
        struct.pack_into("<I", edata, addr_table_off + i * 4, text_rva + text_off)
        struct.pack_into("<I", edata, name_ptr_off + i * 4, name_rvas[i])
        struct.pack_into("<H", edata, ord_table_off + i * 2, i)
    edata[strings_off:] = strings

    def pad(blob: bytes | bytearray, align: int) -> bytes:
        blob = bytes(blob)
        extra = (-len(blob)) % align
        return blob + b"\0" * extra

    text_raw = pad(text, file_align)
    edata_raw = pad(edata, file_align)

    headers_size = file_align
    text_raw_ptr = headers_size
    edata_raw_ptr = text_raw_ptr + len(text_raw)
    image_size = edata_rva + align_up(len(edata), section_align)

    dos = bytearray(0x80)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x80)

    coff = struct.pack(
        "<HHIIIHH",
        0x8664,
        2,
        0,
        0,
        0,
        0xF0,
        0x2022,
    )
    optional = bytearray(0xF0)
    struct.pack_into("<H", optional, 0, 0x20B)
    optional[2] = 14
    struct.pack_into("<I", optional, 16, text_rva)
    struct.pack_into("<I", optional, 20, text_rva)
    struct.pack_into("<Q", optional, 24, 0x180000000)
    struct.pack_into("<I", optional, 32, section_align)
    struct.pack_into("<I", optional, 36, file_align)
    struct.pack_into("<H", optional, 40, 6)
    struct.pack_into("<H", optional, 48, 6)
    struct.pack_into("<I", optional, 56, image_size)
    struct.pack_into("<I", optional, 60, headers_size)
    struct.pack_into("<H", optional, 68, 3)
    struct.pack_into("<H", optional, 70, 0x0160)
    struct.pack_into("<Q", optional, 72, 0x100000)
    struct.pack_into("<Q", optional, 80, 0x1000)
    struct.pack_into("<Q", optional, 88, 0x100000)
    struct.pack_into("<Q", optional, 96, 0x1000)
    struct.pack_into("<I", optional, 108, 16)
    struct.pack_into("<II", optional, 112, edata_rva, len(edata))

    def section(name: bytes, vsize: int, va: int, rawsize: int, rawptr: int, chars: int) -> bytes:
        return struct.pack("<8sIIIIIIHHI", name, vsize, va, rawsize, rawptr, 0, 0, 0, 0, chars)

    sections = section(b".text", len(text), text_rva, len(text_raw), text_raw_ptr, 0x60000020)
    sections += section(b".edata", len(edata), edata_rva, len(edata_raw), edata_raw_ptr, 0x40000040)

    header = bytes(dos) + b"PE\0\0" + coff + bytes(optional) + sections
    header = pad(header, file_align)
    if len(header) != headers_size:
        raise RuntimeError("PE header grew past one file alignment unit")
    return header + text_raw + edata_raw


def align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)
