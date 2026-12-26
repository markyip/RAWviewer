# Third-party crates

`rawviewer_meta` links these crates. None of them is GPL.

| Crate | Version | License |
|---|---|---|
| kamadak-exif (`exif`) | 0.6.x | BSD-2-Clause |
| img-parts | 0.3.3 | MIT OR Apache-2.0 |
| quick-xml | 0.36.x | MIT |
| serde_json | 1.x | MIT OR Apache-2.0 |

Indirect crates (`bytes`, `serde`, `memchr`, and the rest of `Cargo.lock`) are
MIT, Apache-2.0, BSD, or similarly permissive. MakerNote, CR3, RAF, IPTC and
XMP container handling in this crate is original code written from public
format layouts.
