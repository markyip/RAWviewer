"""build.py stops when the Rust library is missing, outdated or broken.

Uses a throwaway copy of the crate's sources; the project's own library is
only read. The last part runs build.py's main() to see it stop before it
installs or deletes anything.
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FAILURES = []


def check(name, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import build

    real = ROOT / "src" / "_native" / build.rust_core_lib_name()
    if not real.is_file():
        print("SKIP: Rust core not built (bash scripts/build_rust_core.sh)")
        return 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        crate = root / "rust" / "rawviewer_core"
        shutil.copytree(ROOT / "rust" / "rawviewer_core" / "src", crate / "src")
        for f in crate.rglob("*.rs"):
            os.utime(f, (1000, 1000))
        lib = root / "src" / "_native" / real.name
        lib.parent.mkdir(parents=True)

        def problem():
            return build.rust_core_problem(root) or ""

        check("missing library is refused", "is missing" in problem(), problem())
        # Before the good one: the system keeps a loaded library by its path.
        lib.write_bytes(b"not a library")
        check("unloadable library is refused", "does not load" in problem(), problem())
        lib.unlink()
        shutil.copy(real, lib)
        check("current library is accepted", problem() == "", problem())
        lib_rs = crate / "src" / "lib.rs"
        later = lib.stat().st_mtime + 10
        os.utime(lib_rs, (later, later))
        check("source newer than the library is refused",
              "older than its source (lib.rs)" in problem(), problem())
        with lib_rs.open("a", encoding="utf-8") as f:
            f.write('\npub extern "C" fn rv_not_built_yet() {}\n')
        os.utime(lib_rs, (1000, 1000))
        check("library without a source function is refused",
              "lacks rv_not_built_yet" in problem(), problem())

    touched = []
    saved = {}
    stubs = {
        "ensure_project_venv_and_reexec": lambda: None,
        "rust_core_problem": lambda: "test problem",
        "sync_version_artifacts": lambda: touched.append("version"),
        "write_build_profile": lambda p: touched.append("profile"),
        "install_dependencies": lambda **k: touched.append("deps"),
    }
    argv, sys.argv = sys.argv, ["build.py"]
    out = io.StringIO()
    code = None
    try:
        for name, stub in stubs.items():
            saved[name] = getattr(build, name)
            setattr(build, name, stub)
        with contextlib.redirect_stdout(out):
            build.main()
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = argv
        for name, fn in saved.items():
            setattr(build, name, fn)
    check("build stops with an error before doing anything", code == 1 and not touched,
          f"exit {code}, ran {touched}")
    check("the error says how to fix it",
          "test problem" in out.getvalue() and "build_rust_core.sh" in out.getvalue())
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
