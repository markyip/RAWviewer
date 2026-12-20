#!/bin/bash
# Build LibRaw with OpenMP and swap it into the pixi env's rawpy (macOS arm64).
#
# Why (two jobs, one dylib):
# 1) OpenMP — the PyPI rawpy wheel bundles a single-threaded LibRaw. CR3/CRX,
#    Fuji RAF, Panasonic pana8, AHD/DHT/X-Trans, and postprocess aux stages
#    all parallelise with LIBRAW_USE_OPENMP. Measured on M1 (warm cache, min
#    of 3): half ARW 301->196ms, half CR3 426->195ms; full AHD ARW 1121->697ms.
# 2) New Sony bodies — stock LibRaw 0.22.1 cannot open some ARWs (e.g. A7 V /
#    ILCE-7M5 ARW6). Sources come from third_party/LibRaw (git submodule,
#    master pin with sony_arw6). See scripts/libraw/PIN.txt + README.md.
#
# The dylib keeps the stock rawpy soname libraw_r.25.dylib even when upstream
# SHLIB_CURRENT is 26, so we can swap without rebuilding the Cython extension.
# It is self-contained (@loader_path libomp + libjpeg) for PyInstaller.
#
# Official macOS .app builds EXCLUDE torch (--exclude-module torch in build.py).
# For those packages you MUST use standalone libomp:
#   RAWVIEWER_LIBRAW_OPENMP_STANDALONE=1 bash scripts/libraw/build_libraw_openmp.sh
# (build_macos.sh sets this automatically before packaging.)
#
# Local Full pixi envs that keep torch loaded may unify onto torch's libomp
# (default when STANDALONE is unset) so only one OpenMP runtime loads.
#
# Requires: pixi env with llvm-openmp + libjpeg-turbo, Xcode CLT, autoconf
# (brew install autoconf automake libtool). Re-run after any `pixi install`
# that recreates the env.
#
# Env knobs:
#   RAWVIEWER_LIBRAW_OPENMP_STANDALONE=1  — always ship libomp beside rawpy
#   RAWVIEWER_LIBRAW_OPENMP_SKIP_COMPILE=1 — relink/install only (reuse cache)
#   RAWVIEWER_LIBRAW_FORCE=1              — rebuild even if cache matches pin
#   RAWVIEWER_LIBRAW_SKIP=1               — leave stock LibRaw untouched
#   RAWVIEWER_MACOS_MIN=15.0              — macOS deployment target (app minimum)
#
# The dev env and the .app share this one install: scripts/libraw/ensure_libraw.sh
# runs it from the dev launchers, `pixi run start` and build_macos.sh, and
# skips only when RAWVIEWER_LIBRAW_STAMP in rawpy/ matches the pinned commit
# and deployment target (so a re-pin, a new target, or a `pixi install` that
# restored stock rawpy all trigger a re-install).
#
# Note: built with --disable-lcms (LibRaw's LCMS use is output-profile
# application in postprocess, which this app never enables).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LIBRAW_SRC="$REPO_ROOT/third_party/LibRaw"
PIN_FILE="$REPO_ROOT/scripts/libraw/PIN.txt"
ENV="$REPO_ROOT/.pixi/envs/default"
CACHE_DIR="$REPO_ROOT/.cache/libraw_openmp"
RAWPY_DIR=$("$ENV/bin/python3" -c "import os, importlib.util; s = importlib.util.find_spec('rawpy'); print(os.path.dirname(s.origin) if s and s.origin else '')" 2>/dev/null || true)
[ -n "$RAWPY_DIR" ] || RAWPY_DIR=$(find "$ENV/lib" -path "*/site-packages/rawpy" -maxdepth 5 | sort -r | head -1)
STANDALONE="${RAWVIEWER_LIBRAW_OPENMP_STANDALONE:-0}"
SKIP_COMPILE="${RAWVIEWER_LIBRAW_OPENMP_SKIP_COMPILE:-0}"
HOST_ARCH="${RAWVIEWER_LIBRAW_ARCH:-$(uname -m)}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
# Build for the app's minimum macOS, not the build machine's (clang defaults
# to the host SDK, which made libraw_r require the build Mac's macOS).
MACOS_TARGET="${RAWVIEWER_MACOS_MIN:-15.0}"
export MACOSX_DEPLOYMENT_TARGET="$MACOS_TARGET"
STAMP_NAME="RAWVIEWER_LIBRAW_STAMP"

if [ "${RAWVIEWER_LIBRAW_SKIP:-0}" = "1" ]; then
  echo "[libraw] RAWVIEWER_LIBRAW_SKIP=1 — leaving stock LibRaw in place."
  exit 0
fi

[ -f "$ENV/lib/libomp.dylib" ] || { echo "missing libomp: pixi add llvm-openmp"; exit 1; }
[ -f "$ENV/lib/libjpeg.8.dylib" ] || { echo "missing libjpeg: pixi add libjpeg-turbo"; exit 1; }
[ -n "$RAWPY_DIR" ] || { echo "rawpy not found in env"; exit 1; }

_pinned_libraw() {
  if [ -f "$PIN_FILE" ]; then
    sed -n 's/^LibRaw=//p' "$PIN_FILE" | head -1
  fi
}

_ensure_libraw_submodule() {
  if [ ! -f "$LIBRAW_SRC/src/decoders/sony_arw6.cpp" ]; then
    echo "[libraw] Initializing third_party/LibRaw submodule..."
    git -C "$REPO_ROOT" submodule update --init --recursive third_party/LibRaw third_party/LibRaw-cmake
  fi
  if [ ! -f "$LIBRAW_SRC/src/decoders/sony_arw6.cpp" ]; then
    echo "[ERROR] third_party/LibRaw missing sony_arw6.cpp"
    echo "  Run: git submodule update --init --recursive"
    exit 1
  fi
}

# macOS kills (exit 137 / Killed: 9) processes that load dylibs whose ad-hoc
# signature was invalidated by install_name_tool. Always re-sign rawpy's
# native libs before any `import rawpy`, and restore the stock LibRaw if a
# previous OpenMP swap left the env unusable.
_resign_rawpy_dylibs() {
  local f
  shopt -s nullglob
  for f in "$RAWPY_DIR"/*.dylib; do
    if ! codesign -f -s - "$f" >/dev/null 2>&1; then
      echo "[WARNING] codesign failed for $f"
    fi
  done
  shopt -u nullglob
}

_rawpy_import_ok() {
  # Swallow stdout; surface kill/crash via exit status only.
  "$ENV/bin/python3" -c "import rawpy" >/dev/null 2>&1
}

_ensure_rawpy_importable() {
  _resign_rawpy_dylibs
  if _rawpy_import_ok; then
    return 0
  fi
  if [ -f "$RAWPY_DIR/libraw_r.25.dylib.orig" ]; then
    echo "[WARNING] rawpy cannot load (often Killed: 9 after unsigned dylib edits)."
    echo "          Restoring stock LibRaw from libraw_r.25.dylib.orig ..."
    cp -f "$RAWPY_DIR/libraw_r.25.dylib.orig" "$RAWPY_DIR/libraw_r.25.dylib"
    _resign_rawpy_dylibs
  fi
  if ! _rawpy_import_ok; then
    echo "[ERROR] rawpy still cannot import after re-sign/restore."
    echo "  macOS 'Killed: 9' here usually means an invalid code signature on a"
    echo "  dylib under: $RAWPY_DIR"
    echo "  Try: codesign -f -s - $RAWPY_DIR/*.dylib"
    echo "  Or:  pixi install   # recreate env, then re-run this script"
    exit 1
  fi
  echo "[OK] rawpy import restored."
}

_ensure_rawpy_importable

_ensure_libraw_submodule

mkdir -p "$CACHE_DIR"
# Detect rawpy's active libraw_r.*.dylib soname (supports rawpy 0.27/0.28 + LibRaw 0.22/202611).
RAWPY_LIBRAW_NAME=$(basename "$(ls "$RAWPY_DIR"/libraw_r.[0-9]*.dylib 2>/dev/null | grep -v '\.[0-9]\+\.[0-9]\+\.dylib$' | head -1)" 2>/dev/null || echo "libraw_r.25.dylib")
[ -n "$RAWPY_LIBRAW_NAME" ] || RAWPY_LIBRAW_NAME="libraw_r.25.dylib"
RAWPY_SONAME_VER=$(echo "$RAWPY_LIBRAW_NAME" | sed -E 's/^libraw_r\.([0-9]+)\.dylib$/\1/')
[ -n "$RAWPY_SONAME_VER" ] || RAWPY_SONAME_VER="25"

CACHED_DYLIB="$CACHE_DIR/$RAWPY_LIBRAW_NAME"
CACHED_COMMIT_FILE="$CACHE_DIR/SOURCE_COMMIT.txt"
PINNED="$(_pinned_libraw)"
# Cache key = pinned commit + deployment target: changing either rebuilds.
CACHE_KEY="${PINNED:-unpinned}@macos${MACOS_TARGET}"
CACHED_COMMIT=""
[ -f "$CACHED_COMMIT_FILE" ] && CACHED_COMMIT="$(tr -d '[:space:]' < "$CACHED_COMMIT_FILE")"
INSTALLED_STAMP=""
[ -f "$RAWPY_DIR/$STAMP_NAME" ] && INSTALLED_STAMP="$(tr -d '[:space:]' < "$RAWPY_DIR/$STAMP_NAME" | cut -d'|' -f1)"

# Fast path for repeat packaging: standalone OpenMP LibRaw already installed
# AND cache matches the pinned submodule commit.
if [ "$STANDALONE" = "1" ] && [ -f "$CACHED_DYLIB" ] && [ -f "$RAWPY_DIR/libomp.dylib" ] \
   && [ "${RAWVIEWER_LIBRAW_FORCE:-0}" != "1" ] \
   && [ "$CACHE_KEY" = "$CACHED_COMMIT" ] && [ "$CACHE_KEY" = "$INSTALLED_STAMP" ]; then
  if otool -L "$RAWPY_DIR/$RAWPY_LIBRAW_NAME" 2>/dev/null | grep -q '@loader_path/libomp.dylib'; then
    if _rawpy_import_ok; then
      echo "[OK] OpenMP LibRaw already installed (standalone); skipping rebuild."
      exit 0
    fi
  fi
fi

"$ENV/bin/python3" - << EOF
import rawpy
v = rawpy.libraw_version
assert v[:2] in ((0, 22), (0, 23)) or v[0] >= 2026, (
    f"rawpy links LibRaw {v}; update soname / pin in scripts/libraw/"
)
EOF

# LibRaw 202611 snapshot detection: checks for native Nikon HE/HE* decoder and
# LIBRAW_ABI_VERSION constructor enforcement.
HAS_LIBRAW_202611_ABI=0
if grep -q "LIBRAW_ABI_VERSION" "$LIBRAW_SRC/libraw/libraw_version.h" 2>/dev/null; then
  HAS_LIBRAW_202611_ABI=1
  echo "[libraw] Detected LibRaw 202611+ (LIBRAW_ABI_VERSION present)."
fi
HAS_NIKON_HE=0
if find "$LIBRAW_SRC/src" -name '*nikon*he*' 2>/dev/null | grep -q .; then
  HAS_NIKON_HE=1
  echo "[libraw] Detected native Nikon HE/HE* decoder in third_party/LibRaw."
fi

build_libraw() {
  # Git checkout has configure.ac but not a generated ./configure.
  command -v autoreconf >/dev/null || {
    echo "[ERROR] autoreconf not found. Install: brew install autoconf automake libtool"
    exit 1
  }

  SRC_COPY="$WORK/LibRaw-src"
  # Copy so autoreconf/configure do not dirty the submodule working tree.
  rsync -a --delete --exclude .git "$LIBRAW_SRC/" "$SRC_COPY/"
  cd "$SRC_COPY"

  echo "[libraw] autoreconf (submodule → $(git -C "$LIBRAW_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown))..."
  autoreconf -fi > "$WORK/autoreconf.log" 2>&1 || {
    echo "autoreconf failed:"; tail -40 "$WORK/autoreconf.log"; exit 1
  }

  export CXX=clang++ CC=clang
  # Match stock rawpy + Windows CMake capabilities: OpenMP + ZLIB + JPEG + X3FTOOLS + 6BY9RPI.
  export CPPFLAGS="-DUSE_X3FTOOLS -DUSE_6BY9RPI -I$ENV/include"
  export CXXFLAGS="-O3 -arch $HOST_ARCH -mmacosx-version-min=$MACOS_TARGET -Xpreprocessor -fopenmp -DLIBRAW_USE_OPENMP -DUSE_X3FTOOLS -DUSE_6BY9RPI -I$ENV/include"
  export CFLAGS="-O3 -arch $HOST_ARCH -mmacosx-version-min=$MACOS_TARGET -DUSE_X3FTOOLS -DUSE_6BY9RPI -I$ENV/include"
  export LDFLAGS="-L$ENV/lib -lomp -Wl,-rpath,$ENV/lib"
  ./configure --disable-examples --disable-static --disable-lcms --enable-jpeg --enable-zlib > configure.log

  # libtool strips -Xpreprocessor and Apple clang rejects bare -fopenmp at link,
  # so `make` fails at the final link step -- compile objects, then link by hand.
  make -j"$(sysctl -n hw.ncpu)" > build.log 2>&1 || true
  find src -path '*/.libs/*.o' > objs.txt
  # Master has more decoder objects than 0.22.1; require a sane floor.
  [ "$(wc -l < objs.txt)" -ge 70 ] || { echo "compile incomplete:"; tail -40 build.log; exit 1; }
  # Must include the ARW6 decoder object (and Nikon HE when building LibRaw 202611+).
  grep -q 'sony_arw6' objs.txt || {
    echo "[ERROR] sony_arw6.o missing from build — submodule pin may be wrong."
    cat objs.txt
    exit 1
  }
  if [ "$HAS_NIKON_HE" = "1" ]; then
    grep -qi 'nikon.*he' objs.txt || {
      echo "[ERROR] Nikon HE decoder object missing from LibRaw 202611 build."
      cat objs.txt
      exit 1
    }
  fi

  # Match rawpy's expected soname (libraw_r.25.dylib or libraw_r.26.dylib).
  # shellcheck disable=SC2046
  clang++ -dynamiclib -o "$RAWPY_LIBRAW_NAME" $(tr '\n' ' ' < objs.txt) \
    -L"$ENV/lib" -lomp -ljpeg -lz -lm -O3 -arch "$HOST_ARCH" -mmacosx-version-min="$MACOS_TARGET" \
    -install_name "@loader_path/$RAWPY_LIBRAW_NAME" \
    -compatibility_version "$RAWPY_SONAME_VER" -current_version "${RAWPY_SONAME_VER}.0"

  cp -f "$RAWPY_LIBRAW_NAME" "$CACHED_DYLIB"
  # Also stage headers + unversioned lib for rawpy source rebuilds (LibRaw 202611 ABI).
  mkdir -p "$CACHE_DIR/prefix/include" "$CACHE_DIR/prefix/lib"
  rsync -a "$SRC_COPY/libraw/" "$CACHE_DIR/prefix/include/libraw/"
  cp -f "$RAWPY_LIBRAW_NAME" "$CACHE_DIR/prefix/lib/$RAWPY_LIBRAW_NAME"
  ln -sf "$RAWPY_LIBRAW_NAME" "$CACHE_DIR/prefix/lib/libraw_r.dylib"
  printf '%s\n' "$CACHE_KEY" > "$CACHED_COMMIT_FILE"
  local _he_tag=""
  [ "$HAS_NIKON_HE" = "1" ] && _he_tag=", Nikon HE"
  echo "Cached OpenMP LibRaw (ARW6${_he_tag}) → $CACHED_DYLIB"
}

NEED_COMPILE=1
if [ "${RAWVIEWER_LIBRAW_FORCE:-0}" = "1" ]; then
  NEED_COMPILE=1
elif [ "$SKIP_COMPILE" = "1" ] && [ -f "$CACHED_DYLIB" ] && [ "$CACHE_KEY" = "$CACHED_COMMIT" ]; then
  echo "Reusing cached OpenMP LibRaw: $CACHED_DYLIB"
  NEED_COMPILE=0
elif [ "$SKIP_COMPILE" = "1" ] && [ -f "$RAWPY_DIR/${RAWPY_LIBRAW_NAME}.omp" ] && [ "$CACHE_KEY" = "$INSTALLED_STAMP" ]; then
  echo "Reusing previous OpenMP build: $RAWPY_DIR/${RAWPY_LIBRAW_NAME}.omp"
  cp -f "$RAWPY_DIR/${RAWPY_LIBRAW_NAME}.omp" "$CACHED_DYLIB"
  NEED_COMPILE=0
elif [ -f "$CACHED_DYLIB" ] && [ "$CACHE_KEY" = "$CACHED_COMMIT" ]; then
  echo "Using cached OpenMP LibRaw: $CACHED_DYLIB (pin=$CACHED_COMMIT)"
  NEED_COMPILE=0
fi

if [ "$NEED_COMPILE" = "1" ]; then
  build_libraw
fi

STAGE="$WORK/stage"
mkdir -p "$STAGE"
cp -f "$CACHED_DYLIB" "$STAGE/$RAWPY_LIBRAW_NAME"

# Self-contain: runtime deps live beside the dylib via @loader_path.
cp -f "$ENV/lib/libjpeg.8.dylib" "$RAWPY_DIR/libjpeg.8.dylib"
install_name_tool -id @loader_path/libjpeg.8.dylib "$RAWPY_DIR/libjpeg.8.dylib"
JPEG_DEP=$(otool -L "$STAGE/$RAWPY_LIBRAW_NAME" | awk '/libjpeg/ {print $1; exit}')
if [ -n "$JPEG_DEP" ]; then
  install_name_tool -change "$JPEG_DEP" @loader_path/libjpeg.8.dylib "$STAGE/$RAWPY_LIBRAW_NAME"
fi

# OpenMP runtime: exactly ONE libomp may load per process. Official macOS
# packages exclude torch, so packaging MUST use standalone @loader_path.
# Local Full envs may unify onto torch's copy when STANDALONE is off.
TORCH_OMP=$("$ENV/bin/python3" -c "import os,importlib.util as u; s=u.find_spec('torch'); print(os.path.join(os.path.dirname(s.origin),'lib','libomp.dylib') if s else '')" 2>/dev/null || true)
USE_TORCH_OMP=0
if [ "$STANDALONE" != "1" ] && [ -n "$TORCH_OMP" ] && [ -f "$TORCH_OMP" ]; then
  USE_TORCH_OMP=1
fi

# Clear any previous OpenMP install-name before rewriting.
for dep in $(otool -L "$STAGE/$RAWPY_LIBRAW_NAME" | awk '/libomp/ {print $1}'); do
  install_name_tool -change "$dep" @rpath/libomp.dylib "$STAGE/$RAWPY_LIBRAW_NAME" 2>/dev/null || true
done

if [ "$USE_TORCH_OMP" = "1" ]; then
  echo "Unifying OpenMP runtime with torch: $TORCH_OMP"
  install_name_tool -change @rpath/libomp.dylib @loader_path/../torch/lib/libomp.dylib "$STAGE/$RAWPY_LIBRAW_NAME"
  rm -f "$RAWPY_DIR/libomp.dylib"
else
  echo "Bundling standalone OpenMP runtime beside rawpy (release-safe)"
  cp -f "$ENV/lib/libomp.dylib" "$RAWPY_DIR/libomp.dylib"
  install_name_tool -id @loader_path/libomp.dylib "$RAWPY_DIR/libomp.dylib"
  install_name_tool -change @rpath/libomp.dylib @loader_path/libomp.dylib "$STAGE/$RAWPY_LIBRAW_NAME"
fi

if [ ! -f "$RAWPY_DIR/${RAWPY_LIBRAW_NAME}.orig" ]; then
  cp -f "$RAWPY_DIR/$RAWPY_LIBRAW_NAME" "$RAWPY_DIR/${RAWPY_LIBRAW_NAME}.orig"
fi
# Keep a copy of the OpenMP-built dylib (pre-install-name finalization) for
# SKIP_COMPILE / packaging retargets.
cp -f "$CACHED_DYLIB" "$RAWPY_DIR/${RAWPY_LIBRAW_NAME}.omp"
cp -f "$STAGE/$RAWPY_LIBRAW_NAME" "$RAWPY_DIR/$RAWPY_LIBRAW_NAME"

codesign -f -s - "$RAWPY_DIR/$RAWPY_LIBRAW_NAME" "$RAWPY_DIR/libjpeg.8.dylib" >/dev/null 2>&1 || true
[ -f "$RAWPY_DIR/libomp.dylib" ] && codesign -f -s - "$RAWPY_DIR/libomp.dylib" >/dev/null 2>&1 || true
# Cover sibling sonames macOS may load (unsigned → Killed: 9 on next import).
_resign_rawpy_dylibs

if [ "$HAS_LIBRAW_202611_ABI" = "1" ] || [ "${RAWVIEWER_LIBRAW_REBUILD_RAWPY:-0}" = "1" ]; then
  echo "[libraw] LibRaw 202611 ABI detected — rebuilding rawpy Cython extension against $CACHE_DIR/prefix ..."
  # rawpy's setup.py finds a "system" LibRaw ONLY through pkg-config
  # (`pkg-config --atleast-version=0.21 libraw_r`); without a .pc file it
  # aborts with "System LibRaw is too old or not found" and the dylib-swap
  # fallback then leaves an ABI-mismatched _rawpy.so that cannot import.
  _lr_hdr="$CACHE_DIR/prefix/include/libraw/libraw_version.h"
  _lr_ver="$(awk '/define LIBRAW_MAJOR_VERSION/{a=$3} /define LIBRAW_MINOR_VERSION/{b=$3} /define LIBRAW_PATCH_VERSION/{c=$3} END{print a"."b"."c}' "$_lr_hdr")"
  mkdir -p "$CACHE_DIR/prefix/lib/pkgconfig"
  cat > "$CACHE_DIR/prefix/lib/pkgconfig/libraw_r.pc" << PCEOF
prefix=$CACHE_DIR/prefix
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: libraw_r
Description: Raw image decoder library (thread-safe, RAWviewer OpenMP build)
Version: $_lr_ver
Libs: -L\${libdir} -lraw_r
Cflags: -I\${includedir}/libraw -I\${includedir}
PCEOF
  export PKG_CONFIG_PATH="$CACHE_DIR/prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  CFLAGS="-I$CACHE_DIR/prefix/include -I$ENV/include" \
  CXXFLAGS="-I$CACHE_DIR/prefix/include -I$ENV/include" \
  LDFLAGS="-L$CACHE_DIR/prefix/lib -L$ENV/lib" \
  RAWPY_USE_SYSTEM_LIBRAW=1 \
    "$ENV/bin/python3" -m pip install --no-binary rawpy --no-deps --force-reinstall "rawpy>=0.28.0" || {
      echo "[WARNING] Source rebuild of rawpy against LibRaw 202611 failed (offline or missing Cython); falling back to dylib swap."
    }
  # --force-reinstall uninstalls the old rawpy first, which deletes the
  # OpenMP dylib (and libomp / libjpeg) staged above: put them back.
  cp -f "$STAGE/$RAWPY_LIBRAW_NAME" "$RAWPY_DIR/$RAWPY_LIBRAW_NAME"
  for _dep in libomp.dylib libjpeg.8.dylib; do
    if [ ! -f "$RAWPY_DIR/$_dep" ] && [ -f "$STAGE/$_dep" ]; then
      cp -f "$STAGE/$_dep" "$RAWPY_DIR/$_dep"
    fi
  done
  _resign_rawpy_dylibs
fi

if ! "$ENV/bin/python3" - << EOF
import ctypes, os, rawpy
p = os.path.join(os.path.dirname(rawpy.__file__), "$RAWPY_LIBRAW_NAME")
lib = ctypes.CDLL(p)
lib.libraw_version.restype = ctypes.c_char_p
lib.libraw_capabilities.restype = ctypes.c_uint
ver = lib.libraw_version().decode("utf-8", errors="replace")
caps = int(lib.libraw_capabilities())
print(f"rawpy loads OK, runtime libraw={ver}, caps=0x{caps:x} (X3F={bool(caps & 0x10)}, RPI={bool(caps & 0x20)}, ZLIB={bool(caps & 0x40)}, JPEG={bool(caps & 0x80)})")
assert (caps & 0xf0) == 0xf0, f"Expected X3F|RPI|ZLIB|JPEG (0xf0), got 0x{caps:x}"
EOF
then
  echo "[ERROR] rawpy failed to import or missed capabilities after OpenMP LibRaw install (exit $?)."
  echo "  Re-sign: codesign -f -s - $RAWPY_DIR/*.dylib"
  exit 1
fi

# Record exactly what is installed so ensure_libraw.sh can skip cheaply.
# Fingerprint the files the stamp vouches for: `pixi install` can put the stock
# wheel back while leaving this (unlisted) stamp file behind.
_fp() { stat -f '%z-%m' "$1" 2>/dev/null || echo missing; }
_RAWPY_EXT="$(ls "$RAWPY_DIR"/_rawpy*.so 2>/dev/null | head -1)"
printf '%s\n' "${CACHE_KEY}|$(_fp "$RAWPY_DIR/$RAWPY_LIBRAW_NAME")|$(_fp "$_RAWPY_EXT")" > "$RAWPY_DIR/$STAMP_NAME"
_lr_min="$(otool -l "$RAWPY_DIR/$RAWPY_LIBRAW_NAME" | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}')"
echo "[libraw] installed $CACHE_KEY (libraw_r minos=$_lr_min)"
echo "LibRaw OpenMP install names:"
otool -L "$RAWPY_DIR/$RAWPY_LIBRAW_NAME" | sed 's/^/  /'
echo "Done. Restore stock wheel: cp $RAWPY_DIR/${RAWPY_LIBRAW_NAME}.orig $RAWPY_DIR/$RAWPY_LIBRAW_NAME"
