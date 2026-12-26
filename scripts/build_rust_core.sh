#!/bin/bash
# Build the hybrid Rust compute core (rust/rawviewer_core) and stage the shared library
# into src/_native/ so Python loads it automatically via ctypes (GIL-free).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/rust/rawviewer_core"
OUT_DIR="$REPO_ROOT/src/_native"

command -v cargo >/dev/null || {
  echo "[rust] cargo not found — install Rust (https://rustup.rs) to build rawviewer_core."
  exit 1
}

echo "[rust] Building rawviewer_core (--release)..."
TARGET_DIR="${CARGO_TARGET_DIR:-$CRATE_DIR/target}"
cargo build --release --target-dir "$TARGET_DIR" --manifest-path "$CRATE_DIR/Cargo.toml"

mkdir -p "$OUT_DIR"
case "$(uname -s)" in
  Darwin) LIB="librawviewer_core.dylib" ;;
  Linux)  LIB="librawviewer_core.so" ;;
  *)      LIB="rawviewer_core.dll" ;;
esac

SRC_LIB="$TARGET_DIR/release/$LIB"
[ -f "$SRC_LIB" ] || { echo "[rust] Expected build artifact not found: $SRC_LIB"; exit 1; }
cp -f "$SRC_LIB" "$OUT_DIR/$LIB"
if [ "$(uname -s)" = "Darwin" ]; then
  codesign -f -s - "$OUT_DIR/$LIB" >/dev/null 2>&1 || true
fi
echo "[rust] Installed $OUT_DIR/$LIB"
bash "$REPO_ROOT/scripts/build_rust_meta.sh"
