# Launch scripts

Local development, packaging, and (macOS) release-zip helpers.  
Working directory for every script is the **repository root** (each script `cd`s there).

**Layout**

```
scripts/Launch/
  README.md
  windows/          Windows .bat (dev + build + cache)
  macos/            macOS .sh (dev + build)
  macos/release/    Assets copied into the macOS release zip
```

---

## Windows (`windows/`)

| Script | Purpose |
|--------|---------|
| [`windows/launch_dev.bat`](windows/launch_dev.bat) | Shared launcher: `lite` \| `full` \| `directml` \| `cuda` |
| [`windows/launch_dev_lite.bat`](windows/launch_dev_lite.bat) | No AI search or faces; CPU demosaic |
| [`windows/launch_dev_full.bat`](windows/launch_dev_full.bat) | Everything on; GPU demosaic when possible |
| [`windows/launch_dev_directml.bat`](windows/launch_dev_directml.bat) | As on a PC without NVIDIA: AI through DirectML, CPU demosaic |
| [`windows/launch_dev_cuda.bat`](windows/launch_dev_cuda.bat) | As on a PC with NVIDIA: CuPy GPU demosaic |
| [`windows/run_debug.bat`](windows/run_debug.bat) | Same as launch_dev; supports `menu` / mode args |
| [`windows/clear_cache.bat`](windows/clear_cache.bat) | Dev: wipe caches, logs, QSettings |
| [`windows/clear_cache_user.bat`](windows/clear_cache_user.bat) | Copied next to `RAWviewer.exe` by the installer; keeps looks, presets and people names |
| [`windows/build_windows.bat`](windows/build_windows.bat) | Build `dist/RAWviewer_Setup.exe` |
| [`windows/test_builds.bat`](windows/test_builds.bat) | Smoke-test profile resolution |

```batch
scripts\Launch\windows\run_debug.bat menu
scripts\Launch\windows\launch_dev_lite.bat
scripts\Launch\windows\launch_dev_directml.bat
scripts\Launch\windows\launch_dev_cuda.bat
scripts\Launch\windows\clear_cache.bat
scripts\Launch\windows\build_windows.bat
```

### One installer

`dist/RAWviewer_Setup.exe` has no editions to choose from. It looks for an NVIDIA card and a CUDA 12 driver and, when it
finds them, adds CuPy so RAW files are demosaiced on the GPU. AI features use DirectML; the CUDA version is an optional
download inside the app. AI models are downloaded the first time a feature needs them.

---

## macOS (`macos/`)

| Script | Purpose |
|--------|---------|
| [`macos/launch_dev.sh`](macos/launch_dev.sh) | Dev launch (full) |
| [`macos/launch_dev_full.sh`](macos/launch_dev_full.sh) | Full profile |
| [`macos/launch_dev_lite.sh`](macos/launch_dev_lite.sh) | Lite profile (no AI) |
| [`macos/clear_cache.sh`](macos/clear_cache.sh) | Dev: wipe caches / prefs |
| [`macos/build_macos.sh`](macos/build_macos.sh) | Build `full` or `lite` |
| [`macos/build_macos_full.sh`](macos/build_macos_full.sh) | → `dist/RAWviewer.app` + zip |
| [`macos/build_macos_lite.sh`](macos/build_macos_lite.sh) | → `dist/RAWviewer_Lite.app` + zip |
| [`macos/build_macos_all.sh`](macos/build_macos_all.sh) | Build both profiles |
| [`macos/test_builds.sh`](macos/test_builds.sh) | Smoke-test profiles |

```bash
chmod +x scripts/Launch/macos/*.sh scripts/Launch/macos/release/*
./scripts/Launch/macos/launch_dev_full.sh
./scripts/Launch/macos/launch_dev_lite.sh
./scripts/Launch/macos/clear_cache.sh
./scripts/Launch/macos/build_macos_full.sh
```

### Release zip assets (`macos/release/`)

Copied into `dist/RAWviewer-v*-macOS*.zip` by `build_macos.sh`:

| File | Role |
|------|------|
| `install_macos_app.sh` / `Install RAWviewer.command` | Install to Applications + clear quarantine |
| `uninstall_macos_app.sh` / `Uninstall RAWviewer.command` | Remove app + caches; asks before deleting looks, presets and settings |
| `clear_macos_cache.sh` / `Clear Cache.command` | Remove cache and preferences; keeps the app, looks, presets and people names |
| `remove_macos_quarantine.sh` / `Remove Quarantine.command` | Quarantine-only helper |
| `macos_release_readme.txt` | Becomes `Start Here.txt` in the zip |

---

## Linux (x86-64)

```bash
pixi run build-rust
pixi run python -m pip install pyinstaller
pixi run python build.py --profile full --skip-deps
```

This makes `dist/RAWviewer-<version>-linux-x86_64.tar.gz`: the app, and from
[`scripts/packaging/linux/`](../packaging/linux/) the install and uninstall scripts, menu entry and readme.

- **Build on the oldest system the package should support** (Ubuntu 22.04): a program built on a newer one does not
  start on it. [`.github/workflows/linux.yml`](../../.github/workflows/linux.yml) builds in that container, installs the
  package, opens a photo in it and keeps the package as a download of the run.
- **RAW files** use the LibRaw in the rawpy wheel plus the app's own Rust readers. The newest LibRaw that the Mac and
  Windows apps carry is not built for Linux yet, so Nikon HE/HE* and a few new cameras do not open.
- **AI features** run on the processor. Search by text inside photos is not available.
- **Programs the app starts** must go through `src/linux_desktop.py`: otherwise they load the app's own libraries.
- A new file that `install.sh` installs must be added to `uninstall.sh`; `t_linux_integration.py` checks both.

---

## Notes

- Env-var reference for memory / GPU / session: [`docs/DEVELOPING.md`](../../docs/DEVELOPING.md).
- Day-to-day: `pixi run start`, or `launch_dev_full` on your platform.
- **clear_cache** does not uninstall the app; use `uninstall.bat` (Windows install folder) or `uninstall_macos_app.sh` (release zip).
- **Uninstalling** removes only what RAWviewer installed and asks before deleting the user's own content. A new file that setup installs must be added to both `_INSTALLED_ITEMS` (`src/bootstrap.py`) and `uninstall.bat`; `t_uninstallers.py` checks this. `uninstall.bat /quiet` asks nothing and keeps the user's content.
- **LibRaw (new Sony / ARW6):** packaging builds LibRaw from `third_party/LibRaw` (git submodule) and swaps it into rawpy — Windows via `scripts/libraw/build_libraw_windows.ps1` (hooked from `build.py`), macOS via `scripts/libraw/build_libraw_openmp.sh` (OpenMP + ARW6). After clone: `git submodule update --init --recursive`. Details: [`scripts/libraw/README.md`](../libraw/README.md).
