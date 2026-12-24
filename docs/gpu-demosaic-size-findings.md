# GPU demosaic: how much it gains, and why PyTorch is not included

Measured 19 July 2026 on Windows with an NVIDIA GeForce RTX 4070, RAW HQ mode, cache and settings cleared
before every run. The GPU figures were taken with PyTorch; the app has since moved to CuPy, which was not
measured again with this set. Harness: `scripts/bench/run_gpu_vs_cpu_demosaic_justification_bench.ps1`.

## Results

### Suites

| Suite | Dataset | n | CPU median | GPU median | Speedup | TIMEOUTs |
|-------|---------|---|------------|------------|---------|----------|
| **A Variation** | `I:\RAW_Sample` (multi-manufacturer) | 259 | 0.803 s | 0.641 s | **1.25×** | 0 / 0 |
| **B Stress** | `I:\Photos\Japan Trip` (Sony ARW ~26 MP) | 1000 | 0.784 s | 0.570 s | **1.38×** | 0 / 0 |

Stress wall-clock: CPU **16.6 min** → GPU **11.4 min** (~**1.46×**).  
Stress GPU path logged **1000** `pytorch_cuda` demosaics.

### Variation by format (cold paint median)

| Ext | Maker (typical) | CPU | GPU | Ratio |
|-----|-----------------|-----|-----|-------|
| CR3 | Canon | 0.577 s | 0.378 s | **1.53×** |
| RW2 | Panasonic | 0.653 s | 0.460 s | **1.42×** |
| NEF | Nikon | 0.703 s | 0.532 s | **1.32×** |
| ARW | Sony | 1.072 s | 0.827 s | **1.30×** |
| ORF | Olympus | 0.839 s | 0.792 s | 1.06× |
| RAF | Fujifilm | 1.162 s | 1.100 s | 1.06× |
| DNG | mixed | 1.832 s | 1.721 s | 1.06× |
| 3FR | Hasselblad | 2.039 s | 2.025 s | 1.01× |

## What was decided

- **1.25–1.38× is real but modest**, so GPU demosaic is a bonus on NVIDIA PCs, not a requirement.
- **CuPy instead of PyTorch.** The PyTorch package alone took about 4.45 GB on disk, and it could not be cut
  down safely: apart from about 0.77 GB of link-time `.lib` files, its libraries depend on each other.
- **No borrowing a PyTorch or CUDA the user already has.** Tried and removed the same day: versions rarely
  match, and failures are hard to diagnose.
- `gpu_raw_processor.py` can still use PyTorch when a developer's own environment has it.
- **AI features do not need PyTorch**: ONNX Runtime with DirectML, CUDA or Core ML, or Apple Vision.

## CPU decode: how many RAW files unpack at once

`RAWVIEWER_UNPACK_CONCURRENCY` (1–4) overrides the automatic choice of 1–3, which depends on cores and memory.

### A/B on this machine (RAW_Sample 259, CPU Fast RAW, cache cleared)

| Setting | Cold median | Cold mean | Wall | Notes |
|---------|-------------|-----------|------|-------|
| `UNPACK=1` (old default) | 0.840 s | 1.335 s | 6.4 min | one 60 s TIMEOUT |
| adaptive / `=3` (new default here) | **0.749 s** | **1.013 s** | **4.9 min** | 0 TIMEOUT |
| `UNPACK=3` explicit | 0.799 s | 1.049 s | 5.2 min | ≈ adaptive |
