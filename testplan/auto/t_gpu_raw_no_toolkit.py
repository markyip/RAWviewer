#!/usr/bin/env python3
"""GPU RAW processing must work with only the NVIDIA packages setup installs (no cuBLAS)."""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import build

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


manifests = {a: build._prepare_windows_pixi_manifest(a).read_text(encoding="utf-8") for a in ("cuda", "directml")}
names = ("cupy-cuda12x", "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12")
check("the NVIDIA option installs what CuPy needs to compile", all(f"\n{n} = " in manifests["cuda"] for n in names))
check("other PCs get none of it", not any(f"\n{n} = " in manifests["directml"] for n in names))

with open(os.path.join(ROOT, "src", "gpu_raw_processor.py"), encoding="utf-8") as f:
    code = re.sub(r"#.*", "", f.read())
blas = re.findall(r"cupy\.(?:dot|matmul|einsum|tensordot|inner|vdot|linalg\.\w+)\(", code)
check(f"no step needs cuBLAS, which setup does not install {blas}", not blas)

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
