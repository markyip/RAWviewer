# Build the hybrid Rust compute core (rust/rawviewer_core) on Windows and copy into src/_native/.
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$CrateDir = Join-Path $RepoRoot "rust\rawviewer_core"
$OutDir = Join-Path $RepoRoot "src\_native"

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo not found — install Rust (https://rustup.rs) to build rawviewer_core."
}

Write-Host "[rust] Building rawviewer_core (--release)..."
cargo build --release --manifest-path (Join-Path $CrateDir "Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$SrcDll = Join-Path $CrateDir "target\release\rawviewer_core.dll"
if (-not (Test-Path $SrcDll)) { throw "Expected artifact not found: $SrcDll" }
Copy-Item -Force $SrcDll (Join-Path $OutDir "rawviewer_core.dll")
Write-Host "[rust] Installed $(Join-Path $OutDir 'rawviewer_core.dll')"

$MetaDir = Join-Path $RepoRoot "rust\rawviewer_meta"
Write-Host "[rust] Building rawviewer_meta (--release)..."
cargo build --release --manifest-path (Join-Path $MetaDir "Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
$MetaDll = Join-Path $MetaDir "target\release\rawviewer_meta.dll"
if (-not (Test-Path $MetaDll)) { throw "Expected artifact not found: $MetaDll" }
Copy-Item -Force $MetaDll (Join-Path $OutDir "rawviewer_meta.dll")
Write-Host "[rust] Installed $(Join-Path $OutDir 'rawviewer_meta.dll')"
