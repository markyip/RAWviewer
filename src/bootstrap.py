import errno
import glob
import hashlib
import os
import re
import sys
import shutil
import subprocess
import zipfile
import urllib.request
import urllib.error
import ssl
import time
import winreg

from app_version import APP_VERSION

# Pin the Windows installer pixi binary so a future upstream release cannot
# break installs mid-flight (do not use .../releases/latest/...).
PIXI_VERSION = "0.73.0"
PIXI_DOWNLOAD_URL = (
    f"https://github.com/prefix-dev/pixi/releases/download/v{PIXI_VERSION}/"
    "pixi-x86_64-pc-windows-msvc.zip"
)
# Pinned integrity hash for the asset above (pixi-x86_64-pc-windows-msvc.zip).
# MUST be updated whenever PIXI_VERSION is bumped; compute with `shasum -a 256`.
PIXI_DOWNLOAD_SHA256 = "d9044186bfea9771b8e35b0ed032352b557a82528cd5165db6b8ad137c7a873c"
DOWNLOAD_RETRIES = 3
RETRY_DELAY_SEC = 3
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # ~2 GiB for the pixi env and its download cache

# Oldest NVIDIA driver interface the bundled CUDA 12 runtime works with.
MIN_CUDA_DRIVER_VERSION = 12000


def _nvidia_gpu_available() -> bool:
    """True when an NVIDIA GPU and a CUDA 12 capable driver are present."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        cuda = ctypes.WinDLL("nvcuda.dll")  # Installed with the NVIDIA driver.
        version = ctypes.c_int(0)
        count = ctypes.c_int(0)
        return (
            cuda.cuInit(0) == 0
            and cuda.cuDriverGetVersion(ctypes.byref(version)) == 0
            and version.value >= MIN_CUDA_DRIVER_VERSION
            and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
        )
    except Exception:
        return False


def _human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _directory_size_bytes(root: str) -> int:
    """Sum on-disk file sizes under ``root`` (skips unreadable entries)."""
    total = 0
    if not root or not os.path.isdir(root):
        return 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                continue
    return total


def _estimated_size_kb(root: str) -> int:
    """Windows Apps list ``EstimatedSize`` is a DWORD of kilobytes."""
    return max(1, int(_directory_size_bytes(root) // 1024))


# Qt modules the app imports, or that those need. The rest (3D, QML, video,
# Designer...) is removed after installing.
QT_MODULES_KEPT = (
    "Core", "Gui", "Widgets", "OpenGL", "OpenGLWidgets", "Svg", "SvgWidgets", "Network", "PrintSupport", "DBus",
)
_QT_PLUGINS_KEPT = (
    "generic", "iconengines", "imageformats", "networkinformation", "platforms", "platforminputcontexts",
    "platformthemes", "printsupport", "styles", "tls",
)


def _remove_unused_files(target_dir: str, log) -> None:
    """Delete installed files the app never uses (about 260 MB). Runs last: it removes pip."""
    env = os.path.join(target_dir, ".pixi", "envs", "default")
    site = os.path.join(env, "Lib", "site-packages")
    qt = os.path.join(site, "PyQt6", "Qt6")

    def find(folder: str, *pattern: str) -> list[str]:
        return glob.glob(os.path.join(glob.escape(folder), *pattern), recursive=True)

    unused = [
        *find(env, "**", "*.pdb"),
        *find(env, "**", "*.lib"),
        os.path.join(env, "include"),
        os.path.join(env, "Library", "include"),
        # Python tools and Tk
        *(os.path.join(env, "Lib", name) for name in ("ensurepip", "idlelib", "test", "tkinter")),
        os.path.join(env, "DLLs", "_tkinter.pyd"),
        *find(env, "Library", "lib", "tcl8*"),
        *find(env, "Library", "lib", "tk8*"),
        *find(env, "Library", "bin", "t[ck]*86t.dll"),
        *(os.path.join(site, name) for name in ("pip", "setuptools", "pythonwin", "PyWin32.chm")),
        # ONNX Runtime lists SymPy as a dependency, but only its model tools use it.
        os.path.join(site, "sympy"),
        os.path.join(site, "mpmath"),
        # A second copy of NVIDIA's compiler, for a feature CuPy does not use.
        *find(site, "nvidia", "cuda_nvrtc", "bin", "*.alt.dll"),
        # Qt
        *(
            path
            for path in find(qt, "bin", "Qt6*.dll")
            if os.path.basename(path)[3:-4] not in QT_MODULES_KEPT
        ),
        *find(qt, "bin", "av*.dll"),
        *find(qt, "bin", "sw*.dll"),
        os.path.join(qt, "qml"),
        os.path.join(qt, "qsci"),
        *(p for p in find(qt, "plugins", "*") if os.path.basename(p) not in _QT_PLUGINS_KEPT),
        *(
            path
            for path in find(site, "PyQt6", "Qt*.pyd") + find(site, "PyQt6", "Qt*.pyi")
            if os.path.basename(path).split(".")[0][2:] not in QT_MODULES_KEPT
        ),
        os.path.join(site, "PyQt6", "bindings"),
    ]
    freed = 0
    for path in unused:
        try:
            if os.path.isdir(path):
                size = sum(os.path.getsize(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names)
                shutil.rmtree(path)
            elif os.path.isfile(path):
                size = os.path.getsize(path)
                os.remove(path)
            else:
                continue
            freed += size
        except OSError as exc:
            log(f"Could not remove {os.path.basename(path)}: {exc}")  # Harmless: only takes space.
    log(f"Removed files RAWviewer does not use ({_human_bytes(freed)}).")


def _prune_torch_link_libs(target_dir: str, log) -> None:
    """Remove PyTorch ``*.lib`` files that are only needed for compiling extensions.

    The cu124 wheel ships ~0.7–0.8 GB of static import libraries under
    ``torch/lib`` (e.g. ``dnnl.lib``). RAWviewer never links against them at
    runtime; deleting them shrinks CUDA Full installs without changing demosaic.
    """
    site = os.path.join(
        target_dir, ".pixi", "envs", "default", "Lib", "site-packages", "torch", "lib"
    )
    if not os.path.isdir(site):
        return
    removed = 0
    freed = 0
    try:
        for name in os.listdir(site):
            if not name.lower().endswith(".lib"):
                continue
            path = os.path.join(site, name)
            try:
                freed += os.path.getsize(path)
                os.remove(path)
                removed += 1
            except OSError as exc:
                log(f"Could not remove {name}: {exc}")
    except OSError as exc:
        log(f"Torch lib prune skipped: {exc}")
        return
    if removed:
        log(
            f"Pruned {removed} torch link libraries ({_human_bytes(freed)}) "
            "— not required at runtime."
        )


def _patch_python_exe_branding(target_dir: str, log) -> None:
    """Rebrand the pixi-installed python.exe/pythonw.exe so Task Manager shows
    "RAWviewer" instead of "Python".

    RAWviewer.exe (the launcher stub) spawns ``pixi run pythonw src/main.py``
    and exits immediately -- the long-running process Windows actually tracks
    is that unmodified interpreter binary. Task Manager's "Name" column reads
    the exe's embedded FileDescription resource, not the filename or the
    script it's running, so renaming/copying the file changes nothing; only
    patching that resource does. Uses rcedit (bundled under
    scripts/tools/rcedit-x64.exe, MIT-licensed, https://github.com/electron/rcedit)
    on the two interpreter binaries pixi just installed. Best-effort: a
    missing rcedit or a patch failure only affects this cosmetic label, never
    blocks the install.
    """
    rcedit = os.path.join(BUNDLE_DIR, "scripts", "tools", "rcedit-x64.exe")
    if not os.path.isfile(rcedit):
        return
    icon_path = os.path.join(BUNDLE_DIR, "icons", "appicon.ico")
    env_dir = os.path.join(target_dir, ".pixi", "envs", "default")
    patched = 0
    for exe_name in ("python.exe", "pythonw.exe"):
        exe_path = os.path.join(env_dir, exe_name)
        if not os.path.isfile(exe_path):
            continue
        cmd = [
            rcedit, exe_path,
            "--set-version-string", "FileDescription", "RAWviewer",
            "--set-version-string", "ProductName", "RAWviewer",
            "--set-version-string", "InternalName", "RAWviewer",
            "--set-version-string", "OriginalFilename", exe_name,
        ]
        if os.path.isfile(icon_path):
            cmd.extend(["--set-icon", icon_path])
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                patched += 1
            else:
                log(
                    f"Could not rebrand {exe_name} for Task Manager: "
                    f"{result.stderr.decode(errors='replace').strip() or result.returncode}"
                )
        except Exception as exc:
            log(f"Could not rebrand {exe_name} for Task Manager: {exc}")
    if patched:
        log(f"Rebranded {patched} interpreter executable(s) for Task Manager display.")


# CUDA build of the AI engine, installed beside the normal one (src/ai_runtime.py).
# Exact versions: these were tested together, without the files removed below.
AI_CUDA_ENGINE = ("onnxruntime-gpu==1.24.4",)
AI_CUDA_LIBS = (
    "nvidia-cuda-runtime-cu12==12.9.79",
    "nvidia-cublas-cu12==12.9.2.10",
    "nvidia-cufft-cu12==11.4.1.4",  # The engine does not load without it.
    "nvidia-cudnn-cu12==9.29.0.40",
)
# Not used by any of the app's AI models; saves about 0.2 GB.
_AI_CUDA_UNUSED = ("*.lib", "cudnn_adv64_9.dll", "cufftw64_11.dll", "nvblas64_12.dll")
AI_CUDA_PACKAGES = AI_CUDA_ENGINE + AI_CUDA_LIBS
AI_CUDA_FREE_BYTES = 6 * 1024 * 1024 * 1024  # Downloads, unpacking and the result


def _nvidia_library_sets() -> list[list[str]]:
    """[cuDNN 9 folder, CUDA 12 folder] pairs installed on this PC, newest first.

    Only NVIDIA's own installers' folders: copies inside Conda or other programs
    can change or disappear at any time.
    """

    def newest_first(paths):
        return sorted(set(paths), key=lambda p: [int(n) for n in re.findall(r"\d+", p)], reverse=True)

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    toolkits = glob.glob(os.path.join(program_files, "NVIDIA GPU Computing Toolkit", "CUDA", "v12.*", "bin"))
    toolkits += [
        os.path.join(value, "bin")
        for name, value in os.environ.items()
        if name.upper().startswith("CUDA_PATH_V12_")
    ]
    toolkits = newest_first(
        os.path.normpath(p) for p in toolkits if os.path.isfile(os.path.join(p, "cublas64_12.dll"))
    )
    cudnn = glob.glob(os.path.join(program_files, "NVIDIA", "CUDNN", "v9.*", "bin", "12.*"))
    cudnn = newest_first(p for p in cudnn if os.path.isfile(os.path.join(p, "cudnn64_9.dll")))
    return [[d, t] for d in cudnn for t in toolkits][:3]  # Each one takes seconds to test.


def _ai_cuda_installed(target_dir: str) -> bool:
    """True when target_dir already has exactly this CUDA build."""
    try:
        with open(os.path.join(target_dir, "ai_cuda", "packages.txt"), encoding="utf-8") as f:
            if f.read().split() != list(AI_CUDA_PACKAGES):
                return False
    except OSError:
        return False
    # Libraries from elsewhere on the PC may be gone by now: look again.
    return not os.path.exists(os.path.join(target_dir, "ai_cuda", "system_libs.txt"))


def _use_nvidia_libraries_on_pc(target_dir: str, files: str, log, cancelled) -> bool:
    """Point the engine at NVIDIA libraries already on the PC, if they really work."""
    python = os.path.join(target_dir, ".pixi", "envs", "default", "python.exe")
    marker = os.path.join(files, "system_libs.txt")
    for dirs in _nvidia_library_sets():
        if cancelled():
            return False
        with open(marker, "w", encoding="utf-8") as f:
            f.write("\n".join(dirs))
        log("Testing the NVIDIA libraries already on this PC...")
        try:
            result = subprocess.run(
                [python, "-s", os.path.join(target_dir, "src", "ai_runtime.py"), files],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=90,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode == 0 and result.stdout.strip().endswith(b"CUDA OK"):
                log("They work, so they do not need to be downloaded: " + "; ".join(dirs))
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
        log("They do not work with RAWviewer: " + "; ".join(dirs))
    if os.path.exists(marker):
        os.remove(marker)
    return False


def _install_ai_cuda(target_dir: str, log, cancelled) -> bool | None:
    """Install the CUDA build. None if cancelled, False if it failed."""
    final = os.path.join(target_dir, "ai_cuda")
    part = os.path.join(target_dir, "ai_cuda.part")
    if _ai_cuda_installed(target_dir):
        log("CUDA for AI features is already installed.")
        return True
    for path in (final, part):
        if os.path.isdir(path):
            shutil.rmtree(path)
    files, temp = os.path.join(part, "files"), os.path.join(part, "tmp")
    os.makedirs(temp)

    def quiet_log(msg: str) -> None:
        if not msg.startswith("Progress "):
            log(msg)

    def pip_install(packages) -> int | None:
        # "raw" progress prints often, which keeps Cancel responsive.
        return _run_subprocess_with_retry(
            [
                os.path.join(target_dir, ".pixi", "envs", "default", "python.exe"),
                "-s", "-m", "pip", "install", "--target", files, "--upgrade", "--no-deps",
                "--only-binary", ":all:", "--no-cache-dir", "--no-input",
                "--disable-pip-version-check", "--progress-bar", "raw", *packages,
            ],
            target_dir,
            quiet_log,
            "CUDA for AI features",
            cancelled,
            {"TEMP": temp, "TMP": temp},
        )

    code = pip_install(AI_CUDA_ENGINE)
    if code == 0 and not _use_nvidia_libraries_on_pc(target_dir, files, log, cancelled):
        code = pip_install(AI_CUDA_LIBS)
    if code == 0:
        for pattern in _AI_CUDA_UNUSED:
            for path in glob.glob(os.path.join(glob.escape(files), "**", pattern), recursive=True):
                os.remove(path)
        with open(os.path.join(files, "packages.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(AI_CUDA_PACKAGES))
        os.replace(files, final)
    shutil.rmtree(part, ignore_errors=True)
    return None if code is None else code == 0


def _check_disk_space(path: str, min_bytes: int = MIN_FREE_BYTES) -> str | None:
    """Return a user-facing error when the target drive is too full."""
    try:
        abs_path = os.path.abspath(path)
        drive, _ = os.path.splitdrive(abs_path)
        check_path = f"{drive}\\" if drive else abs_path
        free = shutil.disk_usage(check_path).free
        if free < min_bytes:
            return (
                f"Not enough free disk space on {check_path}: "
                f"{_human_bytes(free)} available, about {_human_bytes(min_bytes)} recommended."
            )
    except OSError as exc:
        return f"Could not check disk space: {exc}"
    return None


def _describe_download_error(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} from server"
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLError):
            return "SSL/TLS error — check HTTPS proxy or antivirus scanning"
        text = str(reason).lower()
        if "timed out" in text or "timeout" in text:
            return "Connection timed out — check network or VPN"
        if "proxy" in text:
            return "Proxy error — verify HTTP/HTTPS proxy settings"
        if "getaddrinfo" in text or "name or service not known" in text:
            return "DNS lookup failed — check internet connection"
        return f"Network error: {reason}"
    if isinstance(exc, OSError):
        if exc.errno in (errno.ENOSPC, 28):  # type: ignore[name-defined]
            return "Disk full while writing the download"
        if exc.errno in (errno.EACCES, errno.EPERM, 13, 5):
            return "Permission denied while writing files"
    return str(exc)


def _sha256_of_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file_with_retry(url: str, dest_path: str, log) -> bool:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RAWviewer-Setup/1.0"})
    tmp_path = dest_path + ".part"
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        disk_err = _check_disk_space(dest_path)
        if disk_err:
            log(disk_err)
            return False
        try:
            log(f"Downloading (attempt {attempt}/{DOWNLOAD_RETRIES})...")
            with urllib.request.urlopen(req, timeout=120) as resp:
                with open(tmp_path, "wb") as out:
                    shutil.copyfileobj(resp, out)
            os.replace(tmp_path, dest_path)
            return True
        except Exception as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            log(f"Download failed: {_describe_download_error(exc)}")
            if attempt < DOWNLOAD_RETRIES:
                log(f"Retrying in {RETRY_DELAY_SEC}s...")
                time.sleep(RETRY_DELAY_SEC)
            else:
                log(
                    "Tip: check firewall, VPN, or corporate proxy settings "
                    "and ensure GitHub is reachable."
                )
    return False


def _run_logged_subprocess(cmd, cwd, log, cancelled, extra_env=None) -> int | None:
    """Run a subprocess, streaming stdout. Returns None if cancelled."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra_env or {})
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW,
        env=env,
    )
    try:
        for line in process.stdout:
            if cancelled():
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                return None
            msg = line.strip()
            if not msg:
                continue
            # Skip progress-bar lines.
            if re.search(r"\d+%\|", msg) or re.search(r"\|\s*\d+%", msg):
                continue
            log(msg)
        process.wait()
        return process.returncode
    finally:
        if process.stdout:
            process.stdout.close()


def _copy_library_list(mode: str, target_dir: str) -> bool:
    """Put ``mode``'s pixi.toml and pixi.lock in place; True if there is a lock.

    With it setup installs exactly the versions the build was tested with. Without
    one an old install's lock must go: it would hold back or contradict the new list.
    """
    source = os.path.join(BUNDLE_DIR, f"pixi-{mode}.toml")
    if not os.path.isfile(source):
        source = os.path.join(BUNDLE_DIR, "pixi.toml")
    shutil.copy2(source, os.path.join(target_dir, "pixi.toml"))
    lock, target_lock = source[: -len("toml")] + "lock", os.path.join(target_dir, "pixi.lock")
    if os.path.isfile(lock):
        shutil.copy2(lock, target_lock)
        return True
    if os.path.isfile(target_lock):
        os.remove(target_lock)
    return False


def _run_subprocess_with_retry(cmd, cwd, log, label, cancelled, extra_env=None) -> int | None:
    last_code = 1
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        if cancelled():
            return None
        log(f"{label} (attempt {attempt}/{DOWNLOAD_RETRIES})...")
        code = _run_logged_subprocess(cmd, cwd, log, cancelled, extra_env)
        if code is None:
            return None
        if code == 0:
            return 0
        last_code = code
        log(f"{label} exited with code {code}.")
        if attempt < DOWNLOAD_RETRIES:
            log(f"Retrying in {RETRY_DELAY_SEC}s...")
            time.sleep(RETRY_DELAY_SEC)
    log(
        f"{label} failed after {DOWNLOAD_RETRIES} attempts. "
        "Check internet, proxy/VPN, and antivirus; conda-forge and PyPI must be reachable."
    )
    return last_code


FILE_ASSOC_PROGID = "RAWviewer.Image"


def _file_association_extensions() -> list[str]:
    try:
        src_dir = os.path.join(BUNDLE_DIR, "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from raw_file_extensions import get_supported_extensions

        return get_supported_extensions()
    except Exception:
        return [
            ".cr2",
            ".cr3",
            ".crn",
            ".nef",
            ".nefx",
            ".arw",
            ".dng",
            ".orf",
            ".rw2",
            ".pef",
            ".srw",
            ".x3f",
            ".raf",
            ".3fr",
            ".fff",
            ".iiq",
            ".cap",
            ".erf",
            ".mef",
            ".mos",
            ".nrw",
            ".rwl",
            ".srf",
            ".jpeg",
            ".jpg",
            ".png",
            ".gif",
            ".webp",
            ".heif",
            ".heic",
            ".hif",
            ".avif",
            ".tif",
            ".tiff",
        ]


def _register_file_associations(target_exe: str, log) -> None:
    """Register HKCU Open With entries (does not set default handler / UserChoice)."""
    if not os.path.isfile(target_exe):
        log("Skipping file associations: RAWviewer.exe not found.")
        return

    exe_path = os.path.normpath(target_exe)
    open_cmd = f'"{exe_path}" "%1"'
    extensions = _file_association_extensions()

    try:
        app_key = r"Software\Classes\Applications\RAWviewer.exe"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, f"{app_key}\\shell\\open\\command") as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, open_cmd)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, f"{app_key}\\SupportedTypes") as key:
            for ext in extensions:
                winreg.SetValueEx(key, ext.lower(), 0, winreg.REG_SZ, "")

        progid_key = f"Software\\Classes\\{FILE_ASSOC_PROGID}"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, progid_key) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "RAWviewer Image")
        with winreg.CreateKey(
            winreg.HKEY_CURRENT_USER, f"{progid_key}\\shell\\open\\command"
        ) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, open_cmd)

        for ext in extensions:
            ext_key = ext.lower()
            if not ext_key.startswith("."):
                ext_key = f".{ext_key}"
            owp_key = f"Software\\Classes\\{ext_key}\\OpenWithProgids"
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, owp_key) as key:
                winreg.SetValueEx(key, FILE_ASSOC_PROGID, 0, winreg.REG_SZ, "")

        caps_key = r"Software\RAWviewer\Capabilities"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, caps_key) as key:
            winreg.SetValueEx(key, "ApplicationName", 0, winreg.REG_SZ, "RAWviewer")
            winreg.SetValueEx(
                key, "ApplicationDescription", 0, winreg.REG_SZ, "RAW and photo viewer"
            )
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, f"{caps_key}\\FileAssociations") as key:
            for ext in extensions:
                ext_key = ext.lower()
                if not ext_key.startswith("."):
                    ext_key = f".{ext_key}"
                # The ProgID, not the display name: Default apps resolves it
                # under Software\\Classes.
                winreg.SetValueEx(key, ext_key, 0, winreg.REG_SZ, FILE_ASSOC_PROGID)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\RegisteredApplications") as key:
            winreg.SetValueEx(key, "RAWviewer", 0, winreg.REG_SZ, r"Software\RAWviewer\Capabilities")

        import ctypes

        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
        log("Registered file associations (Open With).")
    except Exception as exc:
        log(f"Failed to register file associations: {exc}")


# Everything setup writes. Downloaded AI models (models/) and anything else in
# the folder belong to the user and survive a cancelled or failed upgrade.
_INSTALLED_ITEMS = (
    ".pixi",
    ".setup_cache",
    "ai_cuda",
    "ai_cuda.part",
    "_internal",
    "_launcher",
    "i18n",
    "icons",
    "scripts",
    "src",
    "wheels",
    "RAWviewer.exe",
    "RAWviewer_Setup.exe",
    "clear_cache.bat",
    "create_shortcuts.vbs",
    "launcher.vbs",
    "pixi.lock",
    "pixi.toml",
    "run_with_debug_log.bat",
    "uninstall.bat",
)  # uninstall.bat deletes the same names: keep them in sync.


def _resolve_install_dir(chosen: str) -> str:
    """The folder setup may own, given the one the user picked.

    Setup replaces ``src``, ``scripts`` and so on inside it, so a general folder
    (D:\\Photos) gets a RAWviewer folder of its own. Existing installs stay put.
    """
    path = chosen.strip().strip('"')
    if not path:
        return ""
    if len(path) == 2 and path[1] == ":":
        path += "\\"  # "D:" alone means the current folder on that drive.
    path = os.path.normpath(path)
    if not os.path.exists(os.path.join(path, ".git")):  # Never a source checkout.
        if os.path.basename(path).lower() == "rawviewer":
            return path
        if os.path.isfile(os.path.join(path, "uninstall.bat")) and os.path.isfile(
            os.path.join(path, "pixi.toml")
        ):
            return path
    return os.path.join(path, "RAWviewer")


def _cleanup_partial_install(target_dir: str, log=None) -> None:
    if not target_dir or not os.path.isdir(target_dir):
        return
    failed = None
    for name in _INSTALLED_ITEMS:
        path = os.path.join(target_dir, name)
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.exists(path):
                os.remove(path)
        except OSError as exc:
            failed = exc
    try:
        os.rmdir(target_dir)  # Only succeeds when nothing of the user's is left.
    except OSError:
        pass
    if log:
        if failed is None:
            log("Removed incomplete installation files.")
        else:
            log(f"Could not fully remove incomplete installation: {failed}")


# IMPORTANT: Keep PyInstaller bundle dir
if getattr(sys, 'frozen', False):
    BUNDLE_DIR = sys._MEIPASS
    EXE_DIR = os.path.dirname(sys.executable)
else:
    BUNDLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    EXE_DIR = BUNDLE_DIR

def _installer_icon_path() -> str | None:
    """Resolve branded icon from PyInstaller bundle or repo icons/."""
    for rel in (
        os.path.join("icons", "appicon.ico"),
        os.path.join("icons", "appicon.png"),
    ):
        for base in (BUNDLE_DIR, EXE_DIR):
            path = os.path.join(base, rel)
            if os.path.isfile(path):
                return path
    return None


def _installed_app_icon_path(install_dir: str) -> str | None:
    ico = os.path.join(install_dir, "icons", "appicon.ico")
    if os.path.isfile(ico):
        return ico
    return _installer_icon_path()

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QProgressBar, QPlainTextEdit,
    QStackedWidget, QFileDialog, QFrame, QDialog, QCheckBox
)
from PyQt6.QtGui import QIcon, QFont, QColor, QPalette
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QThread


def _apply_installer_process_icon() -> None:
    """Taskbar / Alt+Tab icon for the setup wizard (Windows needs explicit AppUserModelID)."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "com.markyip.rawviewer.setup"
            )
        except Exception:
            pass
    path = _installer_icon_path()
    if not path:
        return
    icon = QIcon(path)
    if icon.isNull():
        return
    app = QApplication.instance()
    if app is not None:
        app.setWindowIcon(icon)

def _user_cache_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".rawviewer_cache")


# In the cache folder, but made by the user: names given to people, signature.
_USER_FILES_IN_CACHE = ("people_clusters.sqlite3", "export_signature.png")


def _clear_existing_user_cache(log) -> None:
    """Wipe photo cache + session so upgrades unlock perf-v2 defaults.

    Does not delete photos, XMP sidecars, the install directory or
    ``_USER_FILES_IN_CACHE``.
    """
    removed_any = False

    def _rm_tree(path: str, label: str) -> None:
        nonlocal removed_any
        if not os.path.exists(path):
            return
        log(f"Removing {label}: {path}")
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
            if not os.path.exists(path):
                removed_any = True
            else:
                log(f"  Warning: could not fully remove {path}")
        except OSError as exc:
            log(f"  Warning: could not remove {path}: {exc}")

    log("Clearing existing cache (upgrade / performance reset)...")
    cache_dir = _user_cache_dir()
    if os.path.isdir(cache_dir):
        for name in os.listdir(cache_dir):
            if not name.startswith(_USER_FILES_IN_CACHE):
                _rm_tree(os.path.join(cache_dir, name), "cache")
    local = os.environ.get("LOCALAPPDATA") or ""
    roaming = os.environ.get("APPDATA") or ""
    if local:
        _rm_tree(os.path.join(local, "RAWviewer", "logs"), "runtime logs")
        _rm_tree(os.path.join(local, "RAWviewer", "cache"), "install cache")
        _rm_tree(os.path.join(local, "RAWviewer", "CrashDumps"), "crash dumps")
    if roaming:
        _rm_tree(os.path.join(roaming, "RAWviewer", "logs"), "roaming logs")
    reg_path = r"Software\RAWviewer"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path):
            pass
        _delete_reg_tree(winreg.HKEY_CURRENT_USER, reg_path)
        removed_any = True
        log("Removed HKCU\\Software\\RAWviewer session settings")
    except FileNotFoundError:
        pass
    except OSError as exc:
        log(f"  Warning: could not clear registry settings: {exc}")
    if not removed_any:
        log("No existing cache found — nothing to clear.")
    else:
        log("Cache cleared. First launch after install may rebuild thumbnails/index.")


def _kill_running_app_processes(target_dir: str, log) -> None:
    """Terminate running RAWviewer processes before touching the install dir.

    A live pixi.exe / pythonw.exe from a previous launch holds open handles
    inside the install tree, which made upgrades fail partway (WinError 183
    on the _launcher copytree after rmtree silently failed, then access
    denied on .pixi DLLs during cleanup). Kill by NAME only for RAWviewer.exe
    (unambiguous); pixi/python/pythonw are killed strictly by executable
    PATH under the install dir so unrelated Python apps are never touched.
    The Setup process itself has a different image name and lives outside
    target_dir, so it is never a casualty.
    """
    log("Stopping running RAWviewer instances...")
    flags = subprocess.CREATE_NO_WINDOW
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", "RAWviewer.exe", "/T"],
            capture_output=True,
            creationflags=flags,
            timeout=15,
        )
    except Exception:
        pass
    # PowerShell path-scoped kill: single quotes in the dir are doubled for
    # PS single-quoted string escaping.
    ps_dir = os.path.normpath(target_dir).rstrip("\\").replace("'", "''")
    ps_cmd = (
        "Get-Process pixi,python,pythonw -ErrorAction SilentlyContinue | "
        f"Where-Object {{ $_.Path -like '{ps_dir}\\*' }} | "
        "Stop-Process -Force -ErrorAction SilentlyContinue"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            creationflags=flags,
            timeout=30,
        )
    except Exception as exc:
        log(f"  Warning: could not scan for running processes: {exc}")
    # Give the OS a moment to release file handles from the killed processes.
    time.sleep(1.0)


def _delete_reg_tree(root, path: str) -> None:
    """Recursively delete a registry key (winreg.DeleteKey needs empty keys)."""
    try:
        with winreg.OpenKey(root, path, 0, winreg.KEY_ALL_ACCESS) as key:
            while True:
                try:
                    sub = winreg.EnumKey(key, 0)
                except OSError:
                    break
                _delete_reg_tree(root, f"{path}\\{sub}")
        winreg.DeleteKey(root, path)
    except FileNotFoundError:
        pass


class InstallWorker(QObject):
    finished = pyqtSignal(bool, str)
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    progress_label_signal = pyqtSignal(str)

    def __init__(self, target_dir, install_mode, clear_cache: bool = False, ai_cuda: bool = False):
        super().__init__()
        self.target_dir = os.path.normpath(target_dir)
        self.install_mode = install_mode
        self.ai_cuda = ai_cuda
        self.clear_cache = bool(clear_cache)
        self.cancelled = False

    def stop(self):
        self.cancelled = True

    def _is_cancelled(self) -> bool:
        return self.cancelled

    def _abort_cancelled(self) -> None:
        self.log_signal.emit("Installation cancelled.")
        _cleanup_partial_install(self.target_dir, self.log_signal.emit)
        self.finished.emit(False, "")

    def run(self):
        target_dir = self.target_dir
        try:
            # Kill anything still running out of the install dir FIRST --
            # open handles from a live pixi/pythonw break the file copies
            # below (WinError 183 / access denied on upgrade installs).
            _kill_running_app_processes(target_dir, self.log_signal.emit)
            if self._is_cancelled():
                self._abort_cancelled()
                return

            if self.clear_cache:
                _clear_existing_user_cache(self.log_signal.emit)
                self.progress_signal.emit(1)
                if self._is_cancelled():
                    self._abort_cancelled()
                    return

            effective_mode = self.install_mode

            needs_cuda = self.ai_cuda and not _ai_cuda_installed(target_dir)
            disk_err = _check_disk_space(
                target_dir, MIN_FREE_BYTES + (AI_CUDA_FREE_BYTES if needs_cuda else 0)
            )
            if disk_err:
                self.log_signal.emit(disk_err)
                self.finished.emit(False, "")
                return

            os.makedirs(target_dir, exist_ok=True)
            self.progress_signal.emit(2)
            self.log_signal.emit(f"Installing to {target_dir}...")

            if self._is_cancelled():
                self._abort_cancelled()
                return

            self.log_signal.emit("Copying core files...")
            fixed_versions = _copy_library_list(effective_mode, target_dir)

            # rawpy built with the pinned LibRaw; pixi.toml refers to it by path.
            wheels_dir = os.path.join(target_dir, "wheels")
            if os.path.isdir(wheels_dir):
                shutil.rmtree(wheels_dir)
            if os.path.isdir(os.path.join(BUNDLE_DIR, "wheels")):
                shutil.copytree(os.path.join(BUNDLE_DIR, "wheels"), wheels_dir)

            # Always clear a previous Pixi env on reinstall: leftover torch+cu124
            # (~2.4 GB+) or a mismatched CuPy/DirectML stack must not linger.
            pixi_env_root = os.path.join(target_dir, ".pixi")
            if os.path.isdir(pixi_env_root):
                self.log_signal.emit(
                    f"{effective_mode} install: clearing previous Pixi environment..."
                )
                shutil.rmtree(pixi_env_root, ignore_errors=True)

            # Drop stale BYO config from older installers (external torch binding).
            for stale in ("torch_provider.json",):
                stale_path = os.path.join(target_dir, stale)
                if os.path.isfile(stale_path):
                    try:
                        os.remove(stale_path)
                        self.log_signal.emit(f"Removed obsolete {stale}")
                    except OSError:
                        pass

            src_dir = os.path.join(target_dir, "src")
            if os.path.exists(src_dir):
                shutil.rmtree(src_dir)
            shutil.copytree(
                os.path.join(BUNDLE_DIR, "src"),
                src_dir,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("logs", "*.log"),
            )

            # One edition: an older Standard install becomes the full app.
            build_profile_path = os.path.join(src_dir, "build_profile.py")
            try:
                with open(build_profile_path, "w", encoding="utf-8") as f:
                    f.write('PROFILE = "full"\n')
            except Exception as exc:
                self.log_signal.emit(f"Warning: could not write build_profile.py: {exc}")

            # The app reads its translations from here.
            i18n_dir = os.path.join(target_dir, "i18n")
            if os.path.isdir(os.path.join(BUNDLE_DIR, "i18n")):
                shutil.copytree(
                    os.path.join(BUNDLE_DIR, "i18n"), i18n_dir, dirs_exist_ok=True
                )

            assets_dir = os.path.join(target_dir, "icons")
            if os.path.exists(assets_dir):
                shutil.rmtree(assets_dir)
            shutil.copytree(os.path.join(BUNDLE_DIR, "icons"), assets_dir, dirs_exist_ok=True)

            scripts_dir = os.path.join(target_dir, "scripts")
            if os.path.exists(scripts_dir):
                shutil.rmtree(scripts_dir)
            if os.path.exists(os.path.join(BUNDLE_DIR, "scripts")):
                shutil.copytree(
                    os.path.join(BUNDLE_DIR, "scripts"),
                    scripts_dir,
                    dirs_exist_ok=True,
                )

            uninst_src = os.path.join(BUNDLE_DIR, "uninstall.bat")
            if os.path.exists(uninst_src):
                shutil.copy2(uninst_src, target_dir)

            # Easy-to-find cache wipe next to RAWviewer.exe / uninstall.bat
            clear_src = os.path.join(BUNDLE_DIR, "clear_cache.bat")
            if not os.path.isfile(clear_src):
                clear_src = os.path.join(
                    BUNDLE_DIR, "scripts", "Launch", "windows", "clear_cache_user.bat"
                )
            if os.path.isfile(clear_src):
                shutil.copy2(clear_src, os.path.join(target_dir, "clear_cache.bat"))

            # Debug-log launcher for freeze / gallery troubleshooting
            debug_log_src = os.path.join(BUNDLE_DIR, "run_with_debug_log.bat")
            if not os.path.isfile(debug_log_src):
                debug_log_src = os.path.join(
                    BUNDLE_DIR, "scripts", "Launch", "windows", "run_with_debug_log.bat"
                )
            if os.path.isfile(debug_log_src):
                shutil.copy2(
                    debug_log_src, os.path.join(target_dir, "run_with_debug_log.bat")
                )

            target_exe = os.path.join(target_dir, "RAWviewer.exe")
            launcher_stub_src = os.path.join(BUNDLE_DIR, "RAWviewer.exe")
            launcher_runtime_src = os.path.join(BUNDLE_DIR, "_launcher")
            if os.path.isfile(launcher_stub_src):
                shutil.copy2(launcher_stub_src, target_exe)
                # onedir stub runtime (avoids PyInstaller _MEI* cleanup MessageBox)
                if os.path.isdir(launcher_runtime_src):
                    launcher_runtime_dst = os.path.join(target_dir, "_launcher")
                    if os.path.isdir(launcher_runtime_dst):
                        shutil.rmtree(launcher_runtime_dst, ignore_errors=True)
                    # dirs_exist_ok: if the rmtree above silently failed on a
                    # still-held handle, overwrite in place instead of dying
                    # with WinError 183 ("file already exists").
                    shutil.copytree(
                        launcher_runtime_src, launcher_runtime_dst, dirs_exist_ok=True
                    )
            else:
                self.log_signal.emit(
                    "Warning: launcher stub missing from installer; creating launcher.vbs fallback."
                )

            setup_exe = os.path.join(target_dir, "RAWviewer_Setup.exe")
            if getattr(sys, "frozen", False):
                shutil.copy2(sys.executable, setup_exe)

            self.progress_signal.emit(4)

            internal_dir = os.path.join(target_dir, "_internal")
            pixi_dir = os.path.join(internal_dir, "pixi")
            os.makedirs(pixi_dir, exist_ok=True)
            pixi_exe = os.path.join(pixi_dir, "pixi.exe")

            if not os.path.exists(pixi_exe):
                self.log_signal.emit(
                    f"Downloading Pixi environment manager (v{PIXI_VERSION})..."
                )
                zip_path = os.path.join(pixi_dir, "pixi.zip")
                if not _download_file_with_retry(PIXI_DOWNLOAD_URL, zip_path, self.log_signal.emit):
                    _cleanup_partial_install(target_dir, self.log_signal.emit)
                    self.finished.emit(False, "")
                    return
                if _sha256_of_file(zip_path).lower() != PIXI_DOWNLOAD_SHA256.lower():
                    self.log_signal.emit(
                        "Pixi download failed integrity verification (SHA-256 mismatch); aborting."
                    )
                    _cleanup_partial_install(target_dir, self.log_signal.emit)
                    self.finished.emit(False, "")
                    return
                if self._is_cancelled():
                    self._abort_cancelled()
                    return
                try:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        root = os.path.realpath(pixi_dir)
                        for info in zf.infolist():
                            name = info.filename.replace("\\", "/")
                            if name.startswith("/") or ".." in name.split("/"):
                                raise zipfile.BadZipFile(
                                    f"refusing unsafe zip member: {info.filename!r}"
                                )
                            dest = os.path.realpath(os.path.join(pixi_dir, name))
                            if dest != root and not dest.startswith(root + os.sep):
                                raise zipfile.BadZipFile(
                                    f"refusing zip path escape: {info.filename!r}"
                                )
                        zf.extractall(pixi_dir)
                    os.remove(zip_path)
                except (OSError, zipfile.BadZipFile) as exc:
                    self.log_signal.emit(f"Could not unpack Pixi: {_describe_download_error(exc)}")
                    _cleanup_partial_install(target_dir, self.log_signal.emit)
                    self.finished.emit(False, "")
                    return

            self.progress_signal.emit(5)

            # pixi reports no percentage, so show activity instead of a stuck bar.
            self.progress_label_signal.emit("Downloading components...")
            self.progress_signal.emit(-1)
            if effective_mode == "cuda":
                self.log_signal.emit(
                    "Downloading components, including NVIDIA GPU support. "
                    "This may take several minutes..."
                )
            else:
                self.log_signal.emit(
                    "Downloading components. This may take several minutes..."
                )
            setup_cache = os.path.join(target_dir, ".setup_cache")
            pixi_code = _run_subprocess_with_retry(
                [pixi_exe, "install", *(["--frozen"] if fixed_versions else []), "-v"],
                target_dir,
                self.log_signal.emit,
                "Dependency install",
                self._is_cancelled,
                # Installed files are hard links into this cache, so they only free
                # space (and leave no hidden copy) once it is deleted too.
                {"PIXI_CACHE_DIR": setup_cache},
            )
            if pixi_code is None:
                self._abort_cancelled()
                return
            if pixi_code != 0:
                _cleanup_partial_install(target_dir, self.log_signal.emit)
                self.finished.emit(False, "")
                return

            # Safety: if a leftover torch wheel somehow remains, drop link-time *.lib.
            _prune_torch_link_libs(target_dir, self.log_signal.emit)

            _patch_python_exe_branding(target_dir, self.log_signal.emit)

            # AI models are not part of setup: each feature downloads its own the
            # first time it is used.
            success_note = ""
            if self.ai_cuda:
                self.progress_label_signal.emit("Downloading CUDA for AI features...")
                installed = _install_ai_cuda(
                    target_dir, self.log_signal.emit, self._is_cancelled
                )
                if installed is None:
                    self._abort_cancelled()
                    return
                if not installed:
                    # The app works without it, so setup still succeeds.
                    success_note = (
                        "CUDA for AI features could not be downloaded, so AI features will "
                        "use DirectML. Run setup again to retry."
                    )
            else:
                for name in ("ai_cuda", "ai_cuda.part"):
                    shutil.rmtree(os.path.join(target_dir, name), ignore_errors=True)
            self.progress_label_signal.emit("Finishing setup...")
            shutil.rmtree(setup_cache, ignore_errors=True)
            _remove_unused_files(target_dir, self.log_signal.emit)
            # The installed app reads HEIC and never writes it, and never opens
            # video. The libraries stay under the names the loader opens.
            site = os.path.join(target_dir, ".pixi", "envs", "default", "Lib", "site-packages")
            src_dir = os.path.join(BUNDLE_DIR, "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from unused_library_stub import stub_unused_libraries

            replaced = stub_unused_libraries(site, self.log_signal.emit)
            if not any("libx265" in os.path.basename(path) for path in replaced):
                raise RuntimeError("Installed libx265 was not found, so it could not be replaced.")
            self.progress_signal.emit(100)

            if self._is_cancelled():
                self._abort_cancelled()
                return

            launcher_vbs_path = os.path.join(target_dir, "launcher.vbs")
            if not os.path.isfile(target_exe):
                self.log_signal.emit("Creating launcher fallback...")
                launcher_script = f'''Set oWS = WScript.CreateObject("WScript.Shell")
oWS.CurrentDirectory = "{target_dir}"
oWS.Run "{pixi_exe} run start-windowless", 0, False
'''
                with open(launcher_vbs_path, "w", encoding="utf-8") as f:
                    f.write(launcher_script)
                launch_target = launcher_vbs_path
            else:
                launch_target = target_exe

            self.log_signal.emit("Creating shortcuts...")
            try:
                desktop = os.path.join(os.environ["USERPROFILE"], "Desktop")
                programs = os.path.join(
                    os.environ["APPDATA"],
                    "Microsoft",
                    "Windows",
                    "Start Menu",
                    "Programs",
                )
                installed_icon = _installed_app_icon_path(target_dir)
                icon_for_shortcuts = (
                    installed_icon
                    if installed_icon
                    else (target_exe if os.path.isfile(target_exe) else setup_exe)
                )

                vbs_script = f"""
Set oWS = WScript.CreateObject("WScript.Shell")
sLinkFile = "{os.path.join(desktop, 'RAWviewer.lnk')}"
Set oLink = oWS.CreateShortcut(sLinkFile)
oLink.TargetPath = "{launch_target}"
oLink.WorkingDirectory = "{target_dir}"
oLink.IconLocation = "{icon_for_shortcuts}"
oLink.Save

sLinkFile2 = "{os.path.join(programs, 'RAWviewer.lnk')}"
Set oLink2 = oWS.CreateShortcut(sLinkFile2)
oLink2.TargetPath = "{launch_target}"
oLink2.WorkingDirectory = "{target_dir}"
oLink2.IconLocation = "{icon_for_shortcuts}"
oLink2.Save
"""
                vbs_path = os.path.join(target_dir, "create_shortcuts.vbs")
                with open(vbs_path, "w", encoding="utf-8") as f:
                    f.write(vbs_script)

                subprocess.run(
                    ["cscript.exe", "//Nologo", vbs_path],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                os.remove(vbs_path)
            except Exception as e:
                self.log_signal.emit(f"Could not create shortcut: {e}")

            self.log_signal.emit("Registering uninstaller...")
            try:
                import ctypes

                key_path = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\RAWviewer"
                icon_path = _installed_app_icon_path(target_dir) or (
                    target_exe if os.path.isfile(target_exe) else setup_exe
                )
                install_date = time.strftime("%Y%m%d")
                uninst_path = os.path.join(target_dir, "uninstall.bat")
                uninstall_cmd = f'"{uninst_path}"'
                # Settings → Apps shows blank size without EstimatedSize (KB).
                est_kb = _estimated_size_kb(target_dir)
                with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                    winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, "RAWviewer")
                    winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, icon_path)
                    winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
                    winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, uninstall_cmd)
                    winreg.SetValueEx(
                        key, "QuietUninstallString", 0, winreg.REG_SZ, f"{uninstall_cmd} /quiet"
                    )
                    winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, target_dir)
                    winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "Mark Yip")
                    winreg.SetValueEx(key, "InstallDate", 0, winreg.REG_SZ, install_date)
                    winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, est_kb)
                    winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
                    winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
                    winreg.SetValueEx(key, "WindowsInstaller", 0, winreg.REG_DWORD, 0)
                self.log_signal.emit(
                    f"Registered uninstaller (EstimatedSize={_human_bytes(est_kb * 1024)})."
                )
                result = ctypes.wintypes.DWORD()
                ctypes.windll.user32.SendMessageTimeoutW(
                    0xFFFF, 0x001A, 0, "Environment", 0x0002, 1000, ctypes.byref(result)
                )
            except Exception as e:
                self.log_signal.emit(f"Failed to register uninstaller: {e}")

            self.log_signal.emit("Registering file associations...")
            _register_file_associations(target_exe, self.log_signal.emit)

            self.progress_signal.emit(100)
            self.finished.emit(True, success_note)

        except Exception as e:
            self.log_signal.emit(f"Error: {e}")
            _cleanup_partial_install(target_dir, self.log_signal.emit)
            self.finished.emit(False, "")

# Darkroom palette — keep in sync with src/theme.py (installer exe is built
# standalone, so the module is not imported here).
_VOID = "#14120f"
_SURFACE = "#1d1a16"
_RAISED = "#272219"
_RAISED_HI = "#302a1f"
_LINE = "#3a332a"
_LINE_SOFT = "#2a251d"
_INK = "#ede7dd"
_INK_MUTED = "#96897a"
_INK_FAINT = "#665d50"
_EMBER = "#d9691e"
_EMBER_HOVER = "#e87f39"
_HIST_R = "#e5484d"
_HIST_G = "#3dd68c"


class InstallerGUI(QMainWindow):
    _SUCCESS_DESC_BASE = (
        "Installation complete.\n\n"
        "• Click Launch, or open RAWviewer from the Desktop shortcut\n"
        "• Re-run RAWviewer_Setup.exe in the install folder to repair\n"
        "• Uninstall anytime from Windows Settings → Apps → RAWviewer"
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RAWviewer Setup")
        self.setFixedSize(650, 560)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self._install_in_progress = False
        self._awaiting_cancel = False
        self.worker = None
        self.thread = None
        self._close_after_failed_install = False

        self.init_ui()
        self.load_styles()
        _apply_installer_process_icon()
        icon_path = _installer_icon_path()
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

    def init_ui(self):
        self.main_container = QFrame()
        self.main_container.setObjectName("main_container")
        self.setCentralWidget(self.main_container)
        layout = QVBoxLayout(self.main_container)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Custom Title Bar
        title_bar = QWidget()
        title_bar.setFixedHeight(40)
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(20, 0, 10, 0)
        
        win_title = QLabel("RAWVIEWER SETUP")
        win_title.setStyleSheet(f"font-size: 11px; font-weight: 800; letter-spacing: 1px; color: {_INK_MUTED};")
        icon_path = _installer_icon_path()
        if icon_path:
            title_icon = QLabel()
            title_icon.setFixedSize(18, 18)
            title_icon.setPixmap(QIcon(icon_path).pixmap(18, 18))
            title_icon.setStyleSheet("background: transparent; border: none;")
            title_layout.addWidget(title_icon)
        title_layout.addWidget(win_title)
        title_layout.addStretch()
        
        btn_close = QPushButton("✕")
        btn_close.setFixedSize(30, 30)
        btn_close.setObjectName("btn_close")
        btn_close.clicked.connect(self.request_close)
        title_layout.addWidget(btn_close)
        layout.addWidget(title_bar)
        
        self.stack = QStackedWidget()
        
        # Page 1: Welcome
        self.page_welcome = QWidget()
        self.init_welcome_page()
        self.stack.addWidget(self.page_welcome)
        
        # Page 2: Progress
        self.page_progress = QWidget()
        self.init_progress_page()
        self.stack.addWidget(self.page_progress)
        
        # Page 3: Success
        self.page_success = QWidget()
        self.init_success_page()
        self.stack.addWidget(self.page_success)
        
        layout.addWidget(self.stack)
        
        # Bottom Bar
        self.bottom_bar = QFrame()
        self.bottom_bar.setObjectName("bottom_bar")
        self.bottom_bar.setFixedHeight(80)
        bottom_layout = QHBoxLayout(self.bottom_bar)
        bottom_layout.setContentsMargins(40, 0, 40, 0)
        
        self.btn_cancel = QPushButton("CANCEL")
        self.btn_cancel.setObjectName("btn_cancel")
        self.btn_cancel.setFixedSize(120, 40)
        self.btn_cancel.clicked.connect(self.request_close)
        
        self.btn_next = QPushButton("INSTALL")
        self.btn_next.setObjectName("btn_next")
        self.btn_next.setFixedSize(140, 40)
        self.btn_next.clicked.connect(self.start_install)
        
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.btn_cancel)
        bottom_layout.addWidget(self.btn_next)
        
        layout.addWidget(self.bottom_bar)

    def load_styles(self):
        self.setStyleSheet(f"""
            QFrame#main_container {{
                background-color: {_VOID};
                border-radius: 12px;
                border: 1px solid {_LINE};
            }}
            QLabel {{ color: {_INK}; font-family: 'Segoe UI', Arial; }}
            QLabel#title {{ font-size: 32px; font-weight: bold; }}
            QLabel#desc {{ color: {_INK_MUTED}; font-size: 14px; line-height: 1.5; }}
            QLineEdit {{
                background-color: {_SURFACE};
                border: 1px solid {_LINE};
                padding: 10px;
                border-radius: 6px;
                color: {_INK};
            }}
            QLineEdit:focus {{ border: 1px solid {_EMBER}; }}
            QPushButton {{
                border-radius: 6px;
                font-weight: bold;
            }}
            QPushButton#btn_close {{
                background: transparent;
                color: {_INK_MUTED};
                font-size: 16px;
                border: none;
            }}
            QPushButton#btn_close:hover {{ color: {_HIST_R}; }}
            QPushButton#btn_cancel {{
                background: transparent;
                border: 1px solid {_LINE};
                color: {_INK};
            }}
            QPushButton#btn_cancel:hover {{ background: {_SURFACE}; border: 1px solid {_INK_FAINT}; }}
            QPushButton#btn_next {{
                background-color: {_EMBER};
                color: {_INK};
                border: none;
            }}
            QPushButton#btn_next:hover {{ background-color: {_EMBER_HOVER}; }}
            QPushButton#btn_next:disabled {{ background-color: {_RAISED_HI}; color: {_INK_FAINT}; }}
            QFrame#bottom_bar {{
                background-color: {_SURFACE};
                border-top: 1px solid {_LINE_SOFT};
                border-bottom-left-radius: 12px;
                border-bottom-right-radius: 12px;
            }}
            QProgressBar {{
                background-color: {_RAISED};
                border-radius: 6px;
                text-align: center;
                color: transparent;
            }}
            QProgressBar::chunk {{
                background-color: {_EMBER};
                border-radius: 6px;
            }}
            QPlainTextEdit {{
                background-color: {_SURFACE};
                color: {_INK_MUTED};
                border: 1px solid {_LINE_SOFT};
                border-radius: 6px;
                font-family: Consolas, monospace;
                padding: 10px;
            }}
            QCheckBox {{
                color: {_INK};
                font-family: 'Segoe UI', Arial;
                font-size: 13px;
                min-height: 22px;
            }}
            QCheckBox::indicator {{
                width: 16px;
                height: 16px;
                border-radius: 4px;
                border: 1px solid {_LINE};
                background: {_SURFACE};
            }}
            QCheckBox::indicator:checked {{
                border: 1px solid {_EMBER};
                background: {_EMBER};
            }}
        """)

    def init_welcome_page(self):
        layout = QVBoxLayout(self.page_welcome)
        layout.setContentsMargins(40, 20, 40, 20)
        
        title = QLabel("Ready to Install")
        title.setObjectName("title")
        layout.addWidget(title)
        
        desc_text = (
            "RAWviewer helps you review and cull RAW and JPEG photos quickly.\n\n"
            "Setup needs internet access to download components. AI models are optional: "
            "each AI feature downloads its own the first time you use it."
        )
        desc = QLabel(desc_text)
        desc.setObjectName("desc")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # Only works with an NVIDIA card, so only offer it there. Opt-in: a modern
        # processor decodes RAW files as fast or faster, so it mostly costs space.
        self.gpu_cb = QCheckBox("Use NVIDIA GPU for faster RAW processing (about 350 MB more)")
        has_nvidia = _nvidia_gpu_available()
        self.gpu_cb.setToolTip(
            "This can help on a PC with a slower processor. A modern processor is often just as fast."
        )
        self.gpu_cb.setChecked(False)
        self.gpu_cb.setVisible(has_nvidia)
        layout.addSpacing(12)
        layout.addWidget(self.gpu_cb)

        # Large, and DirectML already runs every AI feature, so it is opt-in.
        reusable = has_nvidia and bool(_nvidia_library_sets())
        size = "0.4 to 2.2 GB" if reusable else "about 2.2 GB"
        self.ai_cuda_cb = QCheckBox(f"Use CUDA for faster AI masks and denoise ({size} more)")
        self.ai_cuda_cb.setToolTip(
            ("Setup uses the NVIDIA libraries already on this PC if they work.\n" if reusable else "")
            + "Without this, AI features use DirectML, which works on any modern graphics card.\n"
            "AI upscale is slower with CUDA."
        )
        self.ai_cuda_cb.setChecked(False)
        self.ai_cuda_cb.setVisible(has_nvidia)
        layout.addWidget(self.ai_cuda_cb)

        self.clear_cache_cb = QCheckBox(
            "Clear existing cache and settings (recommended when upgrading from an older version)"
        )
        self.clear_cache_cb.setToolTip(
            "Removes thumbnails, the search index and app settings so v3 can use faster "
            "search/index defaults.\n"
            "Keeps your photos, XMP sidecars, looks, presets and names given to people.\n"
            "The multilingual search model is stored there too and downloads again when needed."
        )
        self.clear_cache_cb.setChecked(False)
        layout.addWidget(self.clear_cache_cb)
        
        path_label = QLabel("Installation Directory:")
        path_label.setStyleSheet(f"color: {_INK_MUTED}; font-weight: bold; margin-top: 15px;")
        layout.addWidget(path_label)
        
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        app_data = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        default_path = os.path.join(app_data, "RAWviewer")
        self.path_edit.setText(default_path)
        
        btn_browse = QPushButton("Browse...")
        btn_browse.setFixedSize(80, 36)
        btn_browse.setStyleSheet(f"background: {_RAISED}; border: 1px solid {_LINE}; color: {_INK};")
        btn_browse.clicked.connect(self.browse_path)
        
        row.addWidget(self.path_edit)
        row.addWidget(btn_browse)
        layout.addLayout(row)
        layout.addStretch()

    def browse_path(self):
        path = QFileDialog.getExistingDirectory(self, "Select Folder", self.path_edit.text())
        if path: self.path_edit.setText(_resolve_install_dir(path))

    def init_progress_page(self):
        layout = QVBoxLayout(self.page_progress)
        layout.setContentsMargins(40, 20, 40, 20)
        
        title = QLabel("Installing...")
        title.setObjectName("title")
        layout.addWidget(title)

        self.install_step_label = QLabel("")
        self.install_step_label.setStyleSheet(f"color: {_INK_MUTED}; font-size: 13px;")
        layout.addWidget(self.install_step_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.setFormat("%p%")
        layout.addWidget(self.progress_bar)
        
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box)

    def init_success_page(self):
        layout = QVBoxLayout(self.page_success)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        title = QLabel("Success!")
        title.setObjectName("title")
        title.setStyleSheet(f"font-size: 40px; color: {_EMBER};")
        layout.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        
        desc = QLabel(self._SUCCESS_DESC_BASE)
        desc.setObjectName("desc")
        desc.setWordWrap(True)
        self.success_desc = desc
        layout.addWidget(desc, alignment=Qt.AlignmentFlag.AlignCenter)

    def start_install(self):
        target_dir = _resolve_install_dir(self.path_edit.text())
        if not target_dir:
            return
        self.path_edit.setText(target_dir)  # Launch reads it from here.

        # directml: the same app without the CUDA components.
        mode = "cuda" if self.gpu_cb.isChecked() else "directml"

        self._install_in_progress = True
        self._awaiting_cancel = False
        self.stack.setCurrentIndex(1)
        self.btn_next.setEnabled(False)
        self.btn_next.setText("INSTALLING...")
        self.btn_cancel.setText("CANCEL")
        self.log_box.clear()
        self.install_step_label.setText("")
 
        self.thread = QThread()
        self.worker = InstallWorker(
            target_dir,
            mode,
            clear_cache=self.clear_cache_cb.isChecked(),
            ai_cuda=self.ai_cuda_cb.isChecked(),
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.on_finished)
        self.worker.log_signal.connect(self.log_box.appendPlainText)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.progress_label_signal.connect(self.install_step_label.setText)
        self.thread.start()

    def _on_progress(self, value: int) -> None:
        """A negative value means "working, no percentage available"."""
        self.progress_bar.setRange(0, 0 if value < 0 else 100)
        if value >= 0:
            self.progress_bar.setValue(value)

    def request_close(self):
        if self._install_in_progress:
            if self._awaiting_cancel:
                return
            self._awaiting_cancel = True
            self._close_after_failed_install = True
            self.btn_cancel.setEnabled(False)
            self.log_box.appendPlainText("Cancelling installation...")
            if self.worker is not None:
                self.worker.stop()
            return
        self.close()

    def on_finished(self, success, note=""):
        close_after_failure = self._close_after_failed_install
        self._install_in_progress = False
        self._awaiting_cancel = False
        self._close_after_failed_install = False
        self.btn_cancel.setEnabled(True)
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None

        if success:
            text = self._SUCCESS_DESC_BASE
            if note:
                text += f"\n\nNote: {note}"
            self.success_desc.setText(text)
            self.stack.setCurrentIndex(2)
            self.btn_next.setText("LAUNCH")
            self.btn_next.setEnabled(True)
            try:
                self.btn_next.clicked.disconnect()
            except TypeError:
                pass
            self.btn_next.clicked.connect(self.launch_app)
            self.btn_cancel.hide()
        else:
            self.btn_next.setText("RETRY")
            self.btn_next.setEnabled(True)
            try:
                self.btn_next.clicked.disconnect()
            except TypeError:
                pass
            self.btn_next.clicked.connect(self.retry_install)

        if not success and close_after_failure:
            self.close()

    def retry_install(self):
        self.stack.setCurrentIndex(0)
        self.btn_next.setText("INSTALL")
        self.btn_cancel.setText("CANCEL")
        self.btn_cancel.show()
        try:
            self.btn_next.clicked.disconnect()
        except TypeError:
            pass
        self.btn_next.clicked.connect(self.start_install)
        self._on_progress(0)

    def closeEvent(self, event):
        if self._install_in_progress:
            self.request_close()
            event.ignore()
            return
        super().closeEvent(event)

    def launch_app(self):
        install_dir = self.path_edit.text()
        app_exe = os.path.join(install_dir, "RAWviewer.exe")
        try:
            if os.path.isfile(app_exe):
                # Fully detach so Setup's onefile _MEI* cleanup is not blocked
                # by inherited handles from the child process.
                os.startfile(app_exe)  # noqa: S606 — intended Windows shell launch
            else:
                launcher_vbs = os.path.join(install_dir, "launcher.vbs")
                if os.path.isfile(launcher_vbs):
                    os.startfile(launcher_vbs)  # noqa: S606
                else:
                    return
        except OSError:
            if os.path.isfile(app_exe):
                flags = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
                subprocess.Popen(
                    [app_exe],
                    cwd=install_dir,
                    creationflags=flags,
                    close_fds=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        # Let Qt unwind briefly before the onefile bootloader deletes _MEI*.
        from PyQt6.QtCore import QTimer

        QTimer.singleShot(400, self.close)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.MouseButton.LeftButton and hasattr(self, 'drag_pos'):
            self.move(event.globalPosition().toPoint() - self.drag_pos)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    _apply_installer_process_icon()
    window = InstallerGUI()
    window.show()
    sys.exit(app.exec())
