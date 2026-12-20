#!/bin/bash
# Make sure the pixi env's rawpy uses the pinned OpenMP LibRaw (macOS arm64).
#
# One install serves both the dev env and the .app (PyInstaller bundles the
# env's rawpy), so dev runs and release builds always decode with the same
# LibRaw. Cheap when already in place: compares rawpy/RAWVIEWER_LIBRAW_STAMP
# with scripts/libraw/PIN.txt + the deployment target, no Python import.
#
# Re-installs when the pin or the macOS target changed, or when `pixi install`
# put the stock rawpy wheel (LibRaw 0.22) back.
#
#   RAWVIEWER_LIBRAW_SKIP=1   — leave whatever is installed
#   RAWVIEWER_MACOS_MIN=15.0  — deployment target (must match build.py)
set -euo pipefail

[ "$(uname -s)" = "Darwin" ] || exit 0
[ "$(uname -m)" = "arm64" ] || { echo "[libraw] OpenMP LibRaw is arm64-only; skipping."; exit 0; }
[ "${RAWVIEWER_LIBRAW_SKIP:-0}" = "1" ] && exit 0

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV="$REPO_ROOT/.pixi/envs/default"
PIN_FILE="$REPO_ROOT/scripts/libraw/PIN.txt"
MACOS_TARGET="${RAWVIEWER_MACOS_MIN:-15.0}"

PINNED="$(sed -n 's/^LibRaw=//p' "$PIN_FILE" 2>/dev/null | head -1)"
WANT="${PINNED:-unpinned}@macos${MACOS_TARGET}"
RAWPY_DIR="$(find "$ENV/lib" -maxdepth 4 -path '*/site-packages/rawpy' -type d 2>/dev/null | sort -r | head -1)"
_fp() { stat -f '%z-%m' "$1" 2>/dev/null || echo missing; }
HAVE=""
NOW=""
if [ -n "$RAWPY_DIR" ] && [ -f "$RAWPY_DIR/RAWVIEWER_LIBRAW_STAMP" ]; then
  HAVE="$(tr -d '[:space:]' < "$RAWPY_DIR/RAWVIEWER_LIBRAW_STAMP")"
  # Stamp = key|libraw fingerprint|_rawpy fingerprint; a reinstalled stock
  # wheel changes the fingerprints even though the stamp file survives.
  NOW="${WANT}|$(_fp "$RAWPY_DIR/libraw_r.25.dylib")|$(_fp "$(ls "$RAWPY_DIR"/_rawpy*.so 2>/dev/null | head -1)")"
fi

# Dev interpreter: conda-forge's python is linked against the macOS 11 SDK,
# and macOS picks malloc defaults from the main executable's SDK; the old
# policy has no large-allocation cache, so NumPy/OpenCV image buffers cost
# ~5x more to create (edit renders ~30 % slower than in the app). Re-tag it
# like build.py does for the app launcher. vtool writes a new file, so pixi's
# hard-linked package cache is untouched; `pixi install` restores the
# original and this re-applies it.
PY_BIN="$(readlink -f "$ENV/bin/python" 2>/dev/null || true)"
if [ -n "$PY_BIN" ] && [ -f "$PY_BIN" ]; then
  _py_sdk="$(otool -l "$PY_BIN" | awk '/LC_BUILD_VERSION/{b=1} b&&/ sdk /{print $2; exit}')"
  _py_min="$(otool -l "$PY_BIN" | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}')"
  if [ -n "$_py_sdk" ] && [ "$(printf '%s\n%s\n' "$_py_sdk" "$MACOS_TARGET" | sort -V | head -1)" != "$MACOS_TARGET" ]; then
    if vtool -set-build-version macos "${_py_min:-11.0}" "$MACOS_TARGET" -replace -output "$PY_BIN.sdk" "$PY_BIN" 2>/dev/null; then
      chmod +x "$PY_BIN.sdk" && mv -f "$PY_BIN.sdk" "$PY_BIN" && codesign -f -s - "$PY_BIN" >/dev/null 2>&1 \
        && echo "[libraw] dev python tagged for macOS $MACOS_TARGET SDK (modern malloc policy)"
    else
      rm -f "$PY_BIN.sdk"
    fi
  fi
fi

if [ -n "$RAWPY_DIR" ] && [ -n "$HAVE" ] && [ "$HAVE" = "$NOW" ] \
   && [ -f "$RAWPY_DIR/libomp.dylib" ] \
   && otool -L "$RAWPY_DIR/libraw_r.25.dylib" 2>/dev/null | grep -q '@loader_path/libomp\.dylib'; then
  exit 0
fi

echo "[libraw] rawpy has '${HAVE%%|*}' (or files changed since), want '$WANT' — installing pinned OpenMP LibRaw..."
RAWVIEWER_LIBRAW_OPENMP_STANDALONE=1 RAWVIEWER_MACOS_MIN="$MACOS_TARGET" \
  bash "$REPO_ROOT/scripts/libraw/build_libraw_openmp.sh"
