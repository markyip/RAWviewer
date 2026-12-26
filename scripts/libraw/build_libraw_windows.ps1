# Build LibRaw from third_party/ and a rawpy wheel compiled against it.
#
# Why: stock rawpy wheels lag LibRaw master / 202611 snapshots (Sony ARW6 /
# ILCE-7M5 and LibRaw 202611 native Nikon HE/HE* decoding). LibRaw 202611 also
# changed its ABI (LIBRAW_ABI_VERSION), so dropping the new raw_r.dll into a
# stock rawpy no longer imports: the extension must be rebuilt with it.
#
# Output: .cache/libraw_master/windows/wheels/rawpy-<ver>+rawviewer.<pin>-cp312-*.whl
# build.py bundles that wheel into the installer, and Setup's pixi manifest
# points at it. It targets the installed app's Python (3.12), not the Python
# that runs build.py.
#
# Requires: Visual Studio 2017+ with the C++ toolset (MSVC + nmake), cmake, pixi,
# zlib + libjpeg (vcpkg x64-windows-static is bootstrapped under
# .cache/libraw_vcpkg when CMAKE_PREFIX_PATH is unset).
# VS is discovered via vswhere (any edition/version); set RAWVIEWER_VSDEVCMD
# to override a non-standard install.
#
# Usage (from repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\libraw\build_libraw_windows.ps1
#   powershell ... -PythonExe .pixi\envs\default\python.exe   # also install it there
#
# Env:
#   RAWVIEWER_LIBRAW_SKIP=1   - no-op
#   RAWVIEWER_LIBRAW_FORCE=1  - rebuild even if cache matches
#   RAWVIEWER_VSDEVCMD        - override path to VsDevCmd.bat
#   CMAKE_PREFIX_PATH         - override vcpkg prefix

[CmdletBinding()]
param(
    [string]$PythonExe = "",
    [switch]$SkipVcpkgBootstrap
)

$ErrorActionPreference = "Stop"

if ($env:RAWVIEWER_LIBRAW_SKIP -eq "1") {
    Write-Host "[libraw] RAWVIEWER_LIBRAW_SKIP=1 — leaving stock LibRaw in place."
    exit 0
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$LibRaw = Join-Path $RepoRoot "third_party\LibRaw"
$LibRawCmake = Join-Path $RepoRoot "third_party\LibRaw-cmake"
$CacheDir = Join-Path $RepoRoot ".cache\libraw_master\windows"
$CachedDll = Join-Path $CacheDir "raw_r.dll"
$VcpkgDir = Join-Path $RepoRoot ".cache\libraw_vcpkg"
$PinFile = Join-Path $PSScriptRoot "PIN.txt"
$WheelDir = Join-Path $CacheDir "wheels"
$InstallPrefix = Join-Path $CacheDir "cmake-build\install"

# rawpy sdist to compile. Bump version, URL and hash together (PyPI "Download files").
$RawpyVersion = "0.28.0"
$RawpySdistUrl = "https://files.pythonhosted.org/packages/84/17/d9b34cdf64b1377e4f9d070375674276a5f68954741849592eda81c67557/rawpy-0.28.0.tar.gz"
$RawpySdistSha256 = "3176c865b786dfec4e54251759f98e5a00733035f1f256e8c09909c59b5353d2"
# Must match WINDOWS_APP_PYTHON in build.py.
$AppPython = "3.12"

function Get-PinnedLibRaw {
    if (-not (Test-Path $PinFile)) { return "" }
    $line = Get-Content $PinFile | Where-Object { $_ -match '^LibRaw=' } | Select-Object -First 1
    if ($line -match '^LibRaw=([0-9a-fA-F]+)') { return $Matches[1] }
    return ""
}

function Initialize-VS {
    $vsDevCmd = $null
    $vsInstall = $null

    if ($env:RAWVIEWER_VSDEVCMD) {
        if (-not (Test-Path $env:RAWVIEWER_VSDEVCMD)) {
            throw "RAWVIEWER_VSDEVCMD does not exist: $($env:RAWVIEWER_VSDEVCMD)"
        }
        $vsDevCmd = (Resolve-Path $env:RAWVIEWER_VSDEVCMD).Path
    }

    if (-not $vsDevCmd) {
        $installs = @()
        $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if (-not (Test-Path $vswhere)) {
            $vswhereCmd = Get-Command vswhere -ErrorAction SilentlyContinue
            if ($vswhereCmd) { $vswhere = $vswhereCmd.Source }
        }
        if ($vswhere -and (Test-Path $vswhere)) {
            $installs = @(
                & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null |
                    Where-Object { $_ }
            )
            if ($installs.Count -eq 0) {
                $installs = @(
                    & $vswhere -products * -property installationPath 2>$null |
                        Where-Object { $_ }
                )
            }
        }

        foreach ($install in $installs) {
            foreach ($bat in @("VsDevCmd.bat", "LaunchDevCmd.bat")) {
                $candidate = Join-Path $install "Common7\Tools\$bat"
                if (Test-Path $candidate) {
                    $vsInstall = $install
                    $vsDevCmd = $candidate
                    break
                }
            }
            if ($vsDevCmd) { break }
        }
    }

    if (-not $vsDevCmd) {
        $roots = @(
            (Join-Path ${env:ProgramFiles} "Microsoft Visual Studio\2022"),
            (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\2022"),
            (Join-Path ${env:ProgramFiles} "Microsoft Visual Studio\18"),
            (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\18")
        )
        foreach ($root in $roots) {
            foreach ($edition in @("Community", "Professional", "Enterprise", "BuildTools")) {
                $candidate = Join-Path $root "$edition\Common7\Tools\VsDevCmd.bat"
                if (Test-Path $candidate) {
                    $vsDevCmd = $candidate
                    $vsInstall = Join-Path $root $edition
                    break
                }
            }
            if ($vsDevCmd) { break }
        }
    }

    if (-not $vsDevCmd) {
        throw ("Visual Studio with C++ tools not found (need MSVC + nmake).`n" +
            "  Install the 'Desktop development with C++' workload in Visual Studio 2017+,`n" +
            "  or set RAWVIEWER_VSDEVCMD to VsDevCmd.bat.")
    }

    Write-Host "[libraw] VS env: $vsDevCmd"
    & "${env:COMSPEC}" /s /c "`"$vsDevCmd`" -arch=x64 -no_logo && set" | ForEach-Object {
        $name, $value = $_ -split "=", 2
        if ($name) {
            try { Set-Item -Path "env:$name" -Value $value } catch {}
        }
    }
    if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
        $where = if ($vsInstall) { " ($vsInstall)" } else { "" }
        throw "cl.exe not on PATH after VsDevCmd$where — install MSVC C++ tools."
    }
    if (-not (Get-Command nmake -ErrorAction SilentlyContinue)) {
        throw "nmake.exe not on PATH after VsDevCmd."
    }
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        $cmakeDirs = @()
        if ($vsInstall) {
            $cmakeDirs += Join-Path $vsInstall "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
        }
        $cmakeDirs += @(
            (Join-Path ${env:ProgramFiles} "CMake\bin"),
            (Join-Path ${env:ProgramFiles(x86)} "CMake\bin"),
            (Join-Path $env:LOCALAPPDATA "Programs\CMake\bin")
        )
        foreach ($dir in $cmakeDirs) {
            $exe = Join-Path $dir "cmake.exe"
            if (Test-Path $exe) {
                $env:PATH = "$dir;$env:PATH"
                Write-Host "[libraw] cmake: $exe"
                break
            }
        }
    }
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        throw "cmake.exe not on PATH."
    }
}

function Ensure-Submodules {
    if (-not (Test-Path (Join-Path $LibRaw "src\decoders\sony_arw6.cpp"))) {
        Write-Host "[libraw] Initializing third_party submodules..."
        Push-Location $RepoRoot
        try {
            git submodule update --init --recursive third_party/LibRaw third_party/LibRaw-cmake
        } finally {
            Pop-Location
        }
    }
    if (-not (Test-Path (Join-Path $LibRaw "src\decoders\sony_arw6.cpp"))) {
        throw "third_party/LibRaw missing sony_arw6.cpp — run: git submodule update --init --recursive"
    }
    if (-not (Test-Path (Join-Path $LibRawCmake "CMakeLists.txt"))) {
        throw "third_party/LibRaw-cmake missing CMakeLists.txt"
    }
}

function Ensure-VcpkgPrefix {
    if ($env:CMAKE_PREFIX_PATH -and (Test-Path $env:CMAKE_PREFIX_PATH)) {
        Write-Host "[libraw] CMAKE_PREFIX_PATH=$($env:CMAKE_PREFIX_PATH)"
        return
    }
    $prefix = Join-Path $VcpkgDir "installed\x64-windows-static"
    if (-not (Test-Path (Join-Path $prefix "lib"))) {
        if ($SkipVcpkgBootstrap) {
            throw "CMAKE_PREFIX_PATH unset and $prefix missing (SkipVcpkgBootstrap)."
        }
        Write-Host "[libraw] Bootstrapping vcpkg zlib + libjpeg-turbo (x64-windows-static)..."
        if (-not (Test-Path (Join-Path $VcpkgDir "vcpkg.exe"))) {
            if (Test-Path $VcpkgDir) {
                Remove-Item -Recurse -Force $VcpkgDir
            }
            git clone https://github.com/microsoft/vcpkg --depth 1 $VcpkgDir
            & (Join-Path $VcpkgDir "bootstrap-vcpkg.bat") -disableMetrics
            if ($LASTEXITCODE -ne 0) { throw "vcpkg bootstrap failed" }
        }
        & (Join-Path $VcpkgDir "vcpkg.exe") install zlib "libjpeg-turbo[jpeg8]" --triplet=x64-windows-static --recurse
        if ($LASTEXITCODE -ne 0) { throw "vcpkg install failed" }
    }
    $env:CMAKE_PREFIX_PATH = $prefix
    Write-Host "[libraw] CMAKE_PREFIX_PATH=$($env:CMAKE_PREFIX_PATH)"
}

function Build-LibRawDll {
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    # Keep the cmake tree under .cache so the LibRaw-cmake submodule stays clean.
    $buildDir = Join-Path $CacheDir "cmake-build"
    if (Test-Path $buildDir) {
        Remove-Item -Recurse -Force $buildDir
    }
    New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

    $librawPosix = ($LibRaw -replace "\\", "/")
    $cmakeSrc = ($LibRawCmake -replace "\\", "/")
    # vcpkg names its static zlib libzs.lib, which CMake's FindZLIB does not try;
    # LibRaw would then silently build without deflate-compressed DNG support.
    $prefix = $env:CMAKE_PREFIX_PATH -replace "\\", "/"
    $zlib = @("zlib.lib", "z.lib", "zs.lib", "libzs.lib", "zlibstatic.lib") |
        ForEach-Object { "$prefix/lib/$_" } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $zlib) { throw "no static zlib found under $prefix/lib" }
    # Ninja (ships with VS) compiles in parallel; NMake is one file at a time.
    $generator = if (Get-Command ninja -ErrorAction SilentlyContinue) { "Ninja" } else { "NMake Makefiles" }
    $jobs = [Math]::Max(1, [int][Math]::Floor([Environment]::ProcessorCount / 2))
    $cfg = @(
        "cmake", $cmakeSrc
        "-G", $generator
        "-DCMAKE_C_COMPILER=cl"
        "-DCMAKE_CXX_COMPILER=cl"
        "-DZLIB_LIBRARY=$zlib"
        "-DZLIB_INCLUDE_DIR=$prefix/include"
        "-DCMAKE_BUILD_TYPE=Release"
        "-DCMAKE_PREFIX_PATH=$($env:CMAKE_PREFIX_PATH)"
        "-DLIBRAW_PATH=$librawPosix"
        "-DENABLE_X3FTOOLS=ON"
        "-DENABLE_6BY9RPI=ON"
        "-DENABLE_EXAMPLES=OFF"
        "-DENABLE_OPENMP=ON"
        "-DENABLE_RAWSPEED=OFF"
        "-DENABLE_LCMS=OFF"
        "-DENABLE_JASPER=OFF"
        "-DCMAKE_INSTALL_PREFIX=install"
    )
    Push-Location $buildDir
    try {
        Write-Host "[libraw] cmake configure..."
        & $cfg[0] $cfg[1..($cfg.Length - 1)]
        if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
        Write-Host "[libraw] cmake --build --target install..."
        if ($generator -eq "Ninja") {
            cmake --build . --target install --parallel $jobs
        } else {
            cmake --build . --target install
        }
        if ($LASTEXITCODE -ne 0) { throw "cmake build/install failed" }
    } finally {
        Pop-Location
    }

    $built = Join-Path $buildDir "install\bin\raw_r.dll"
    if (-not (Test-Path $built)) {
        throw "raw_r.dll not produced at $built"
    }
    $config = Get-Content (Join-Path $buildDir "install\include\libraw\libraw_config.h") -Raw
    foreach ($codec in "LIBRAW_USE_DNGDEFLATECODEC", "LIBRAW_USE_DNGLOSSYCODEC", "LIBRAW_USE_OPENMP") {
        if ($config -notmatch "(?m)^\s*#define\s+$codec\s+1") { throw "LibRaw was configured without $codec" }
    }
    Copy-Item -Force $built $CachedDll
    $pin = Get-PinnedLibRaw
    if ($pin) {
        Set-Content -Path (Join-Path $CacheDir "SOURCE_COMMIT.txt") -Value $pin
    }
    Write-Host "[libraw] Cached $CachedDll"
}

function Get-WheelPath {
    $tag = "cp" + ($AppPython -replace "\.", "")
    return Join-Path $WheelDir "rawpy-$RawpyVersion+rawviewer.$pin-$tag-$tag-win_amd64.whl"
}

function Invoke-AppPython {
    # A throwaway conda-forge Python of the version the installed app uses.
    # The user's own site-packages must not leak in.
    $env:PYTHONNOUSERSITE = "1"
    & pixi exec --spec "python=$AppPython" --spec pip python @args
}

function Build-RawpyWheel([string]$Wheel) {
    if (-not (Get-Command pixi -ErrorAction SilentlyContinue)) {
        throw "pixi not on PATH (needed for a Python $AppPython to build rawpy): https://pixi.sh"
    }
    $work = Join-Path $CacheDir "rawpy-build"
    if (Test-Path $work) { Remove-Item -Recurse -Force $work }
    New-Item -ItemType Directory -Force -Path $work | Out-Null

    Write-Host "[libraw] Downloading rawpy $RawpyVersion source..."
    $sdist = Join-Path $work "rawpy.tar.gz"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $RawpySdistUrl -OutFile $sdist
    if ((Get-FileHash -Algorithm SHA256 $sdist).Hash -ne $RawpySdistSha256) {
        throw "rawpy source failed SHA-256 verification"
    }
    & "$env:SystemRoot\System32\tar.exe" -xzf $sdist -C $work
    if ($LASTEXITCODE -ne 0) { throw "could not unpack rawpy source" }
    $src = Join-Path $work "rawpy-$RawpyVersion"

    # The local version tells our build from the stock wheel and per LibRaw pin.
    $verFile = Join-Path $src "rawpy\_version.py"
    $ver = [IO.File]::ReadAllText($verFile)
    $newVer = $ver.Replace($RawpyVersion, "$RawpyVersion+rawviewer.$pin")
    if ($newVer -eq $ver) { throw "rawpy/_version.py does not contain $RawpyVersion" }
    [IO.File]::WriteAllText($verFile, $newVer)

    # Shipped inside the wheel through setup.py's *.dll package data.
    Copy-Item -Force $CachedDll (Join-Path $src "rawpy\raw_r.dll")
    $vcomp = Get-ChildItem -Path (Join-Path $env:VCToolsRedistDir "x64") -Recurse -Filter "vcomp140.dll" |
        Select-Object -First 1
    if (-not $vcomp) { throw "vcomp140.dll (OpenMP runtime) not found under $env:VCToolsRedistDir" }
    Copy-Item -Force $vcomp.FullName (Join-Path $src "rawpy\vcomp140.dll")

    # rawpy's setup.py finds an existing LibRaw only through pkg-config, which
    # Windows lacks. Answer its fixed set of queries instead of requiring it.
    $prefix = $InstallPrefix -replace "\\", "/"
    $shim = Join-Path $work "pkg-config.cmd"
    @(
        "@echo off"
        "if ""%~1""==""--cflags-only-I"" echo -I$prefix/include -I$prefix/include/libraw"
        "if ""%~1""==""--cflags-only-other"" echo /DWIN32"
        "if ""%~1""==""--libs-only-L"" echo -L$prefix/lib"
        "if ""%~1""==""--libs-only-l"" echo -lraw_r"
        "exit /b 0"
    ) | Set-Content -Encoding Ascii $shim

    Write-Host "[libraw] Building rawpy $RawpyVersion for Python $AppPython against $prefix ..."
    New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null
    $env:PKG_CONFIG = $shim
    $env:RAWPY_USE_SYSTEM_LIBRAW = "1"
    try {
        Invoke-AppPython -m pip wheel --no-deps --no-cache-dir --wheel-dir $WheelDir $src
        if ($LASTEXITCODE -ne 0) { throw "rawpy wheel build failed" }
    } finally {
        Remove-Item Env:\PKG_CONFIG, Env:\RAWPY_USE_SYSTEM_LIBRAW
    }
    if (-not (Test-Path $Wheel)) { throw "expected wheel not produced: $Wheel" }

    try {
        Test-RawpyWheel $Wheel (Join-Path $work "test")
    } catch {
        Remove-Item -Force $Wheel   # never leave a bad wheel for the next run to reuse
        throw
    }
}

function Test-RawpyWheel([string]$Wheel, [string]$Target) {
    Invoke-AppPython -m pip install --quiet --target $Target $Wheel
    if ($LASTEXITCODE -ne 0) { throw "could not install the rawpy wheel for testing" }
    $check = Join-Path (Split-Path $Target) "check.py"
    @'
import ctypes, os, re, sys
sys.path.insert(0, sys.argv[1])
import rawpy
here = os.path.dirname(rawpy.__file__)
assert os.path.normcase(here).startswith(os.path.normcase(sys.argv[1])), here
hdr = open(sys.argv[2], encoding="utf-8", errors="replace").read()
want = tuple(int(re.search(r"#define LIBRAW_%s_VERSION\s+(\d+)" % n, hdr).group(1)) for n in ("MAJOR", "MINOR", "PATCH"))
lib = ctypes.CDLL(os.path.join(here, "raw_r.dll"))
lib.libraw_version.restype = ctypes.c_char_p
caps = lib.libraw_capabilities()
print("rawpy", rawpy.__version__, "libraw", lib.libraw_version().decode(), "caps", hex(caps))
assert tuple(rawpy.libraw_version) == want, (rawpy.libraw_version, want)
assert lib.libraw_versionNumber() == (want[0] << 16 | want[1] << 8 | want[2])
assert caps & 0xF0 == 0xF0, "X3F / RPI / ZLIB / JPEG support missing"
assert rawpy.flags["OPENMP"], "OpenMP missing"
rawpy.RawPy().close()
'@ | Set-Content -Encoding Ascii $check
    Invoke-AppPython $check $Target (Join-Path $InstallPrefix "include\libraw\libraw_version.h")
    if ($LASTEXITCODE -ne 0) { throw "rawpy wheel failed its import / LibRaw version check" }
}

# --- main ---
Ensure-Submodules
$pin = Get-PinnedLibRaw
if (-not $pin) { throw "No LibRaw=<commit> in $PinFile" }
$head = (git -C $LibRaw rev-parse HEAD)
if ($LASTEXITCODE -ne 0 -or -not $head.StartsWith($pin)) {
    throw "third_party/LibRaw is at '$head' but PIN.txt says $pin - run: git submodule update --init --recursive"
}

$cacheCommit = ""
if (Test-Path (Join-Path $CacheDir "SOURCE_COMMIT.txt")) {
    $cacheCommit = (Get-Content (Join-Path $CacheDir "SOURCE_COMMIT.txt") -Raw).Trim()
}
$force = $env:RAWVIEWER_LIBRAW_FORCE -eq "1"
$needBuild = $force -or
    (-not (Test-Path $CachedDll)) -or
    (-not (Test-Path (Join-Path $InstallPrefix "lib\raw_r.lib"))) -or
    ($pin -ne $cacheCommit)
$wheel = Get-WheelPath
$needWheel = $needBuild -or (-not (Test-Path $wheel))

if ($needWheel) { Initialize-VS }
if ($needBuild) {
    Ensure-VcpkgPrefix
    Build-LibRawDll
} else {
    Write-Host "[libraw] Reusing cached DLL: $CachedDll"
}
if ($needWheel) {
    Build-RawpyWheel $wheel
} else {
    Write-Host "[libraw] Reusing cached wheel: $wheel"
}

if ($PythonExe) {
    # -s: never touch the user's own packages.
    & $PythonExe -s -m pip install --no-deps --force-reinstall $wheel
    if ($LASTEXITCODE -ne 0) { throw "could not install $wheel into $PythonExe (needs Python $AppPython)" }
}
Write-Host "[libraw] OK - $wheel"
