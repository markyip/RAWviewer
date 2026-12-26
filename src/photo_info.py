"""Photo information: title, caption, creator, copyright and capture time.

Edits go to the XMP sidecar (raw_adjustments does the reading and writing),
never into the photo. A field the sidecar does not mention comes from the photo
file itself, so what the camera or another program put there is shown too.

Nothing here touches the UI. Reading many RAWs takes a while, so call it from a
worker; ``progress(done, total)`` and ``cancel() -> bool`` are optional.
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from raw_adjustments import (
    load_photo_info_for_file,
    photo_info_from_xmp_root,
    write_photo_info_for_file,
)

logger = logging.getLogger(__name__)

TEXT_FIELDS = ("title", "caption", "creator", "copyright")

Progress = Optional[Callable[[int, int], None]]
Cancel = Optional[Callable[[], bool]]

# --- capture time ----------------------------------------------------------

_TIME_RE = re.compile(
    r"(\d{4})[-:](\d\d)[-:](\d\d)[T ](\d\d):(\d\d)(?::(\d\d)(?:\.(\d+))?)?\s*"
    r"(Z|[+-]\d\d:?\d\d)?"
)


@dataclass(frozen=True)
class CaptureTime:
    """A camera's clock time. Fraction and time zone are carried along as written."""

    moment: datetime  # whole seconds, no time zone
    fraction: str = ""  # "25" for .25 s
    zone: str = ""  # "+08:00", "Z" or ""

    @classmethod
    def parse(cls, text: object, fraction: object = "", zone: object = "") -> Optional["CaptureTime"]:
        """From XMP or EXIF text; EXIF keeps the fraction and zone in tags of their own."""
        match = _TIME_RE.fullmatch(str(text or "").strip().strip("\0"))
        if match is None:
            return None
        year, month, day, hour, minute, second, frac, tz = match.groups()
        try:
            moment = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second or 0))
        except ValueError:
            return None  # "0000:00:00 00:00:00": the camera's clock was never set
        frac = frac or str(fraction or "").strip().strip("\0")
        tz = tz or str(zone or "").strip().strip("\0")
        if not re.fullmatch(r"Z|[+-]\d\d:?\d\d", tz):
            tz = ""
        if len(tz) == 5:
            tz = tz[:3] + ":" + tz[3:]
        return cls(moment, frac if frac.isdigit() else "", tz)

    def moved(self, by: timedelta) -> Optional["CaptureTime"]:
        """None when the result is outside the years a date can have."""
        try:
            return replace(self, moment=self.moment + by)
        except OverflowError:
            return None

    def xmp(self) -> str:
        return (
            self.moment.isoformat(sep="T", timespec="seconds")
            + (f".{self.fraction}" if self.fraction else "")
            + self.zone
        )

    def exif(self) -> str:
        return self.moment.isoformat(sep=" ", timespec="seconds").replace("-", ":")

    def shown(self) -> str:
        return self.moment.isoformat(sep=" ", timespec="seconds")


# --- reading ---------------------------------------------------------------


@dataclass
class PhotoInfo:
    path: str
    in_file: Dict[str, str] = field(default_factory=dict)  # what the photo file says
    in_sidecar: Dict[str, str] = field(default_factory=dict)  # wins; "" = emptied on purpose
    file_time: Optional[CaptureTime] = None

    def text(self, name: str) -> str:
        return self.in_sidecar.get(name, self.in_file.get(name, ""))

    @property
    def capture_time(self) -> Optional[CaptureTime]:
        return CaptureTime.parse(self.in_sidecar.get("capture_time")) or self.file_time

    @property
    def time_corrected(self) -> bool:
        """Whether the sidecar gives another time than the photo file."""
        own = CaptureTime.parse(self.in_sidecar.get("capture_time"))
        return own is not None and (self.file_time is None or own.moment != self.file_time.moment)


def clean_text(text: object, *, lines: bool = False) -> str:
    """Without characters XML cannot hold: one of those makes a sidecar unreadable."""
    out = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not lines:
        out = out.replace("\n", " ")
    out = out.replace("\t", " ")
    return "".join(
        c for c in out
        if (c == "\n" or c >= " ") and not "\x7f" <= c <= "\x9f"
        and not "\ud800" <= c <= "\udfff" and c not in "\ufffe\uffff"
    ).strip()


def _reads(read, *args) -> dict:
    """Exiv2 text in UTF-8, else Latin-1: an old "©" is a single byte."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return read(*args, encoding=encoding) or {}
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    return {}


def _from_exif(get) -> Tuple[Dict[str, str], Optional[CaptureTime]]:
    """``get(group, tag)`` -> text."""
    texts = {
        "caption": get("Image", "ImageDescription"),
        "creator": get("Image", "Artist"),
        "copyright": get("Image", "Copyright"),
    }
    when = None
    for group, tag, suffix in (
        ("Photo", "DateTimeOriginal", "Original"),
        ("Photo", "DateTimeDigitized", "Digitized"),
        ("Image", "DateTime", ""),
    ):
        when = CaptureTime.parse(
            get(group, tag), get("Photo", "SubSecTime" + suffix), get("Photo", "OffsetTime" + suffix)
        )
        if when is not None:
            break
    return {k: clean_text(v, lines=True) for k, v in texts.items() if clean_text(v)}, when


def _read_from_tags(path: str) -> Tuple[Dict[str, str], Optional[CaptureTime]]:
    """Header tags only: Exiv2 reads all of a large RAW for the same answer."""
    try:
        from metadata_backend import process_file_from_path

        tags = process_file_from_path(path, details=False) or {}
    except Exception:
        logger.debug("No tags in %s", path, exc_info=True)
        return {}, None
    prefix = {"Image": "Image ", "Photo": "EXIF "}
    return _from_exif(lambda group, tag: str(tags.get(prefix[group] + tag) or ""))


def read_file_info(path: str) -> Tuple[Dict[str, str], Optional[CaptureTime]]:
    """What the photo file itself says; the sidecar is not looked at."""
    from common_image_loader import is_raw_file

    # A DNG can hold what Lightroom wrote into it, as a JPEG can.
    if is_raw_file(path) and not path.lower().endswith(".dng"):
        return _read_from_tags(path)
    try:
        from metadata_backend import exiv2_image

        with exiv2_image(path) as img:
            exif, iptc = _reads(img.read_exif), _reads(img.read_iptc)
            try:
                packet = img.read_raw_xmp()
            except Exception:
                packet = ""
    except Exception:
        return _read_from_tags(path)  # no Exiv2, or a format it does not know
    texts, when = _from_exif(lambda group, tag: exif.get(f"Exif.{group}.{tag}") or "")

    def words(tag: str) -> str:
        value = iptc.get("Iptc.Application2." + tag) or ""
        return clean_text("; ".join(value) if isinstance(value, list) else value, lines=True)

    for name, tag in (("title", "ObjectName"), ("caption", "Caption"), ("creator", "Byline"), ("copyright", "Copyright")):
        if words(tag):
            texts[name] = words(tag)
    if packet:
        try:
            stated = photo_info_from_xmp_root(ET.fromstring(packet.strip("\0 \r\n\ufeff")))
        except (ET.ParseError, ValueError):
            stated = {}
        when = when or CaptureTime.parse(stated.pop("capture_time", ""))
        texts.update({k: v for k, v in stated.items() if v and k != "capture_time"})
    return texts, when


def load_photo_info(path: str) -> PhotoInfo:
    texts, when = read_file_info(path)
    return PhotoInfo(path, texts, load_photo_info_for_file(path), when)


def load_photo_infos(
    paths: Sequence[str], *, progress: Progress = None, cancel: Cancel = None
) -> List[PhotoInfo]:
    """Information of every photo, in order; [] if cancelled."""
    out: List[PhotoInfo] = []
    for i, path in enumerate(paths):
        if cancel is not None and cancel():
            return []
        out.append(load_photo_info(path))
        if progress is not None:
            progress(i + 1, len(paths))
    return out


def common_text(infos: Sequence[PhotoInfo], name: str) -> Optional[str]:
    """The text all photos share, or None when they differ."""
    values = {info.text(name) for info in infos}
    return values.pop() if len(values) == 1 else (None if values else "")


# --- the corrected time, for sorting and display ---------------------------

_TIMES: Dict[str, tuple] = {}  # sidecar -> (time and size of the file, its answer)


def _times_key(xmp_path: str) -> str:
    return os.path.normcase(os.path.normpath(xmp_path))


def _stated_time(xmp_path: str, stat) -> str:
    sig = (stat.st_mtime_ns, stat.st_size)
    key = _times_key(xmp_path)
    known = _TIMES.get(key)
    if known is not None and known[0] == sig:
        return known[1]
    answer = ""
    try:
        with open(xmp_path, "rb") as fh:
            data = fh.read()
        # Most sidecars have no time in them, and masks make some of them large.
        if b"DateTimeOriginal" in data or b"DateCreated" in data:
            when = CaptureTime.parse(photo_info_from_xmp_root(ET.fromstring(data)).get("capture_time"))
            answer = when.exif() if when else ""
    except OSError:
        return ""  # being written just now: ask again next time
    except (ET.ParseError, LookupError, ValueError):
        pass
    if len(_TIMES) > 50000:
        _TIMES.clear()
    _TIMES[key] = (sig, answer)
    return answer


def capture_time_override(image_path: str) -> Optional[str]:
    """The capture time in the photo's sidecar as "YYYY:MM:DD HH:MM:SS", or None.

    It wins over the time in the photo. The form is EXIF's own, so whatever
    parses an EXIF time parses this.
    """
    from raw_adjustments import resolve_xmp_path

    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        return None
    try:
        return _stated_time(xmp_path, os.stat(xmp_path)) or None
    except OSError:
        return None


def capture_time_overrides(image_paths: Sequence[str]) -> Dict[str, str]:
    """capture_time_override for a whole folder; only photos that have one.

    Lists each folder once, so photos without a sidecar cost no disk access.
    """
    from common_image_loader import is_raw_file

    folders: Dict[str, Dict[str, os.DirEntry]] = {}
    out: Dict[str, str] = {}
    for path in image_paths:
        folder, name = os.path.split(path)
        sidecars = folders.get(folder)
        if sidecars is None:
            sidecars = folders[folder] = {}
            try:
                with os.scandir(folder or ".") as entries:
                    for e in entries:
                        if e.name.lower().endswith(".xmp"):
                            sidecars[os.path.normcase(e.name)] = e
            except OSError:
                pass
        if not sidecars:
            continue
        entry = sidecars.get(os.path.normcase(name + ".xmp"))
        if entry is None and is_raw_file(path):
            entry = sidecars.get(os.path.normcase(os.path.splitext(name)[0] + ".xmp"))
        if entry is None:
            continue
        try:
            answer = _stated_time(entry.path, entry.stat())
        except OSError:
            continue
        if answer:
            out[path] = answer
    return out


# --- changing --------------------------------------------------------------


@dataclass
class InfoChanges:
    """What the user changed. A field that is not in ``texts`` stays as it is."""

    texts: Dict[str, str] = field(default_factory=dict)
    shift: timedelta = timedelta()
    set_to: Optional[datetime] = None
    use_file_time: bool = False  # forget the corrected time

    def __bool__(self) -> bool:
        return bool(self.texts or self.shift or self.set_to or self.use_file_time)


def changed_time(info: PhotoInfo, changes: InfoChanges) -> Optional[CaptureTime]:
    """The photo's capture time once ``changes`` are applied; None if it has none."""
    now = info.capture_time
    if changes.use_file_time:
        return info.file_time or now
    if changes.set_to is not None:
        moment = changes.set_to.replace(microsecond=0, tzinfo=None)
        return replace(now, moment=moment) if now else CaptureTime(moment)
    return now.moved(changes.shift) if now else None


@dataclass
class InfoPlan:
    """Finished values per photo. Writing it twice gives the same result, so a
    shift can be tried again for the photos that failed."""

    writes: List[Tuple[str, Dict[str, Optional[str]]]] = field(default_factory=list)
    no_time: List[str] = field(default_factory=list)  # nothing to shift


def plan_changes(infos: Sequence[PhotoInfo], changes: InfoChanges) -> InfoPlan:
    """What to write for each photo. Pass a RAW and its JPEG both."""
    plan = InfoPlan()
    for info in infos:
        values: Dict[str, Optional[str]] = {}
        for name, text in changes.texts.items():
            if name not in TEXT_FIELDS:
                raise ValueError(f"Unknown photo information: {name}")
            text = clean_text(text, lines=name == "caption")
            if text == info.text(name):
                continue
            # An empty field has to be written down if the photo itself has a text.
            values[name] = text if text or info.in_file.get(name) else None
        if changes.use_file_time:
            if info.file_time and "capture_time" in info.in_sidecar:
                values["capture_time"] = None
        elif changes.set_to is not None or changes.shift:
            now, then = info.capture_time, changed_time(info, changes)
            if then is None:
                plan.no_time.append(info.path)
            elif now is None or then.moment != now.moment:
                values["capture_time"] = then.xmp()
        if values:
            plan.writes.append((info.path, values))
    return plan


@dataclass
class WriteResult:
    written: List[Tuple[str, Dict[str, Optional[str]]]] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)  # (path, reason)
    again: InfoPlan = field(default_factory=InfoPlan)  # what is not written yet
    cancelled: bool = False


def write_plan(plan: InfoPlan, *, progress: Progress = None, cancel: Cancel = None) -> WriteResult:
    """Write the sidecars. A photo that fails is reported and the rest go on."""
    from raw_adjustments import resolve_xmp_path

    result = WriteResult()
    for i, (path, values) in enumerate(plan.writes):
        if cancel is not None and cancel():
            result.cancelled = True
            result.again.writes.extend(plan.writes[i:])
            break
        try:
            write_photo_info_for_file(path, values)
            _TIMES.pop(_times_key(resolve_xmp_path(path)), None)
            result.written.append((path, values))
        except Exception as exc:
            logger.warning("Photo information of %s not saved", path, exc_info=True)
            reason = getattr(exc, "strerror", None) or str(exc) or type(exc).__name__
            result.failed.append((path, reason))
            result.again.writes.append((path, values))
        if progress is not None:
            progress(i + 1, len(plan.writes))
    return result


# --- exports ---------------------------------------------------------------


def info_for_export(source_path: str) -> Dict[str, str]:
    """The values an export of ``source_path`` should carry.

    Texts come from the sidecar, else from the photo; "" means one that was
    emptied and must not be copied. ``capture_time`` is there only when the
    sidecar gives one: otherwise the copied EXIF is right already.
    """
    info = load_photo_info(source_path)
    out = {n: info.text(n) for n in TEXT_FIELDS if info.text(n) or n in info.in_sidecar}
    when = CaptureTime.parse(info.in_sidecar.get("capture_time"))
    if when:
        out["capture_time"] = when.xmp()
    return out


def _cut(text: str, limit: int) -> str:
    """At most ``limit`` bytes of UTF-8 without half a character at the end."""
    return text.encode("utf-8")[:limit].decode("utf-8", "ignore").rstrip()


def write_info_to_export(exported_path: str, values: Dict[str, str]) -> bool:
    """Put ``info_for_export`` values into a finished JPEG, WebP or TIFF.

    Call it last, after the source's EXIF was copied. Only metadata changes;
    the compressed picture stays as it is. False if it could not be written:
    the exported picture itself is still good then.
    """
    if not values:
        return True
    exif: Dict[str, Optional[str]] = {}
    xmp: Dict[str, object] = {}
    iptc: Dict[str, object] = {}
    for name, exif_tag, dc, iptc_tag, limit in (
        ("title", None, "title", "ObjectName", 64),
        ("caption", "ImageDescription", "description", "Caption", 2000),
        ("copyright", "Copyright", "rights", "Copyright", 128),
        ("creator", "Artist", "creator", "Byline", 32),
    ):
        if name not in values:
            continue
        text = clean_text(values[name], lines=name == "caption")
        people = [p.strip() for p in text.split(";") if p.strip()]
        if exif_tag:
            exif["Exif.Image." + exif_tag] = text or None
        if name == "creator":
            xmp["Xmp.dc." + dc] = people or None
            iptc["Iptc.Application2." + iptc_tag] = [_cut(p, limit) for p in people] or None
        else:
            xmp["Xmp.dc." + dc] = {'lang="x-default"': text} if text else None
            iptc["Iptc.Application2." + iptc_tag] = _cut(text, limit) if text else None
    when = CaptureTime.parse(values.get("capture_time"))
    try:
        from metadata_backend import exiv2_image

        with exiv2_image(exported_path, write=True) as img:
            have = _reads(img.read_exif)
            if when:
                old = have.get("Exif.Photo.DateTimeOriginal")
                for suffix in ("Original", "Digitized"):
                    exif["Exif.Photo.DateTime" + suffix] = when.exif()
                    # The tenths belong to the time, so none of the old ones may stay.
                    exif["Exif.Photo.SubSecTime" + suffix] = when.fraction or None
                    if when.zone:
                        exif["Exif.Photo.OffsetTime" + suffix] = when.zone.replace("Z", "+00:00")
                if old and have.get("Exif.Image.DateTime") == old:
                    exif["Exif.Image.DateTime"] = when.exif()  # copied from the same wrong clock
                for key in ("Xmp.exif.DateTimeOriginal", "Xmp.photoshop.DateCreated", "Xmp.xmp.CreateDate"):
                    xmp[key] = when.xmp()
                iptc["Iptc.Application2.DateCreated"] = when.moment.date().isoformat()
                if when.zone:  # IPTC has no way to say that the zone is not known
                    zone = when.zone.replace("Z", "+00:00")
                    iptc["Iptc.Application2.TimeCreated"] = f"{when.moment.time().isoformat()}{zone}"
            # Exiv2 rewrites the file for each kind, so only what is really there.
            exif = {k: v for k, v in exif.items() if v is not None or k in have}
            if exif:
                img.modify_exif(exif)
            if xmp:
                img.modify_xmp(xmp)
            # WebP has no place for IPTC; a TIFF is large and has the XMP.
            if iptc and exported_path.lower().endswith((".jpg", ".jpeg")):
                img.modify_iptc({"Iptc.Envelope.CharacterSet": "\x1b%G", **iptc})
        return True
    except Exception:
        logger.warning("Photo information not written into %s", exported_path, exc_info=True)
        return False
