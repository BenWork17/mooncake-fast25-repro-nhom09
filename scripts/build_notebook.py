"""Build notebooks/01_mooncake_colab_experiments.ipynb programmatically via nbformat.

Generates a portable, Colab-first (with automatic Kaggle and Local fallback)
experiment notebook for Group 09's Mooncake (USENIX FAST '25) reproduction.
All code cells are pure Python (no IPython `!`/`%` magics) so `ast.parse()`
verifies every cell cleanly.

Usage:
    python scripts/build_notebook.py
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "01_mooncake_colab_experiments.ipynb"


CELLS = [
    (
        "markdown",
        """# Mooncake (USENIX FAST '25) — Thực nghiệm GPU & Tái lập trên Trace Chính thức

**Học phần**: Các Hệ Thống Thông Minh (K22) — Khoa CNTT, Trường ĐH Bách Khoa, ĐH Đà Nẵng (DUT)  
**Nhóm 09**: Phan Gia Bảo (`102220265`) & Đoàn Công Tuấn Vũ (`102220304`)  
**Giảng viên hướng dẫn**: TS. Ninh Khánh Duy  
**Bài báo gốc**: Ruoyu Qin et al., *"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot"*, **USENIX FAST '25** (`arXiv:2407.00079v5`).

---

## Quy trình thực nghiệm 2 tầng (Colab Pro+ H100 / A100 / L4, hỗ trợ Kaggle T4 & Local GTX 1650)

1. **Cell 0 — Tự nhận diện môi trường & chuẩn bị kho mã + trace FAST '25**: Tự phát hiện `COLAB` → `KAGGLE` → `LOCAL`, hỗ trợ mount Google Drive (tùy chọn `USE_DRIVE`), kiểm tra trạng thái sạch trước khi `git fetch`/`git pull --ff-only origin main` và xác minh 3 trace chính thức (`conversation_trace.jsonl`, `toolagent_trace.jsonl`, `synthetic_trace.jsonl`).
2. **Cell 1 — Kiểm tra & cài đặt gói bổ trợ**: Giữ nguyên bản PyTorch CUDA sẵn có của Colab/Kaggle; kiểm tra native BF16 (`SM >= 8.0`, không dùng emulation trên Turing); chỉ cài bổ sung `transformers`, `accelerate`, `scipy`, `seaborn`, `matplotlib`, `pandas` khi thiếu.
3. **Cell 2 — Tầng 1 (`gpu_profiler.py`)**: Tự chọn tầng mô hình & kiểu dữ liệu theo VRAM và phép đo GEMM thực (`>= 18 GB`: `Qwen2.5-7B` + `3B` BF16; `8–17 GB`: `Qwen2.5-3B` FP16/BF16; `< 8 GB`: `Qwen2.5-0.5B` tự chọn `FP32` SIMT trên SM 7.5 không Tensor Core như GTX 1650 hoặc `FP16` trên GPU có Tensor Core), đo trực tiếp với PyTorch SDPA & `DynamicCache`:
   - **E1**: Bất đối xứng Prefill/Decode & bề mặt Prefill theo tỉ lệ khớp tiền tố (Fig. 2).
   - **E2**: Băng thông truyền KVCache GPU↔CPU Pinned/Pageable & chồng lấp theo lớp bằng CUDA Stream + event sync + chặn dưới định luật Amdahl (Fig. 7).
   - **E3**: Nhiễu TBT thực tế giữa Coupled vs. Disaggregated vs. Chunked Prefill (cơ chế Fig. 13).
   - **E3b**: Tái chạy 100 yêu cầu liên tiếp không thiên lệch đầu tiên từ `conversation_trace.jsonl` qua Pinned CPU-DRAM KVCache Pool để hiệu chỉnh & đo sai số MAPE / P95 / $R^2$.
4. **Cell 3 — Tầng 2 (`experiments.py --resume`)**: Chạy toàn bộ bộ thí nghiệm E4–E7 + khảo sát cắt bỏ (Ablations, 8 seed Poisson + kiểm định theo từng yêu cầu) trên 3 trace FAST '25 chính thức với cả hồ sơ hiệu chỉnh GPU thực và hồ sơ tham chiếu FAST '25 (hỗ trợ `--resume` khi Colab ngắt kết nối).
5. **Cell 4 — Sinh 9 biểu đồ chuẩn học thuật 300 DPI (`plot_figures.py` — 6 hình báo cáo + 3 hình slide)**.
6. **Cell 5 — Bảng đối chiếu trực tiếp với bài báo gốc & đóng gói `mooncake_nhom09_results.zip`** để tải về/đồng bộ báo cáo IMRaD.
""",
    ),
    (
        "markdown",
        "## Cell 0 — Nhận diện môi trường (Colab / Kaggle / Local), tùy chọn Drive & đồng bộ dữ liệu",
    ),
    (
        "code",
        """# ============================================================================
# Cell 0: Portable Environment Bootstrap (Colab -> Kaggle -> Local)
# ============================================================================
import glob
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git"
REPO_NAME = "Mooncake-CK-Nhom09"
TRACE_BASE_URL = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces"
TRACE_FILES = [
    "conversation_trace.jsonl",
    "toolagent_trace.jsonl",
    "synthetic_trace.jsonl",
]

# Keep False by default so unattended browser "Run all" never stalls on Drive OAuth.
# Set USE_DRIVE = True if you want checkpoints & outputs mirrored to Google Drive.
USE_DRIVE = False
DRIVE_OUT_DIR = None


def detect_runtime() -> str:
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") or (
        os.path.isdir("/content") and not os.path.isdir("/kaggle")
    ):
        return "COLAB"
    if os.path.isdir("/kaggle/input") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "KAGGLE"
    return "LOCAL"


ENV = detect_runtime()
print(f"Detected runtime: {ENV}")

# IMPORTANT: Mount Google Drive BEFORE any artifact/repo lookup when enabled on Colab.
if ENV == "COLAB" and USE_DRIVE:
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
        DRIVE_OUT_DIR = Path("/content/drive/MyDrive/Mooncake_CK_Nhom09")
        DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Mounted Google Drive -> {DRIVE_OUT_DIR}")
    except Exception as exc:
        print(f"Skipping Google Drive mount ({type(exc).__name__}: {exc})")
        DRIVE_OUT_DIR = None

# Print GPU hardware info via nvidia-smi if present
if shutil.which("nvidia-smi"):
    res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    print(res.stdout[:1800])
else:
    print("nvidia-smi not found (CPU environment)")


def prepare_repo_dir() -> Path:
    if ENV == "COLAB":
        target = Path("/content") / REPO_NAME
    elif ENV == "KAGGLE":
        target = Path("/kaggle/working") / REPO_NAME
    else:
        cwd = Path.cwd().resolve()
        if (cwd / "src" / "mooncake_repro").is_dir():
            return cwd
        if (cwd.parent / "src" / "mooncake_repro").is_dir():
            return cwd.parent
        return cwd

    if (target / ".git").is_dir():
        status = subprocess.run(
            ["git", "-C", str(target), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if status:
            print(
                f"WARNING: Existing repo at {target} has uncommitted local changes; "
                "skipping git pull to avoid clobbering local work."
            )
            print(status[:600])
        else:
            print(f"Syncing clean repo at {target} with origin/main...")
            subprocess.run(["git", "-C", str(target), "fetch", "origin", "main"], check=True)
            subprocess.run(["git", "-C", str(target), "pull", "--ff-only", "origin", "main"], check=True)
        sha = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        print(f"Repo HEAD commit: {sha}")
    elif not target.exists():
        print(f"Cloning {REPO_URL} -> {target}...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True)
        sha = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        print(f"Cloned HEAD commit: {sha}")
    return target


REPO_DIR = prepare_repo_dir()
os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# Verify official Mooncake FAST '25 traces exist (or auto-download from official GitHub)
TRACES_DIR = REPO_DIR / "data" / "traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)

for fname in TRACE_FILES:
    dst = TRACES_DIR / fname
    if not dst.exists():
        # Check Kaggle input mount first if running offline on Kaggle
        found = None
        if ENV == "KAGGLE":
            hits = glob.glob(f"/kaggle/input/**/{fname}", recursive=True)
            if hits:
                found = Path(hits[0])
        if found is not None:
            shutil.copy2(found, dst)
            print(f"Copied trace from Kaggle input: {found} -> {dst}")
        else:
            url = f"{TRACE_BASE_URL}/{fname}"
            print(f"Downloading missing trace: {url}")
            urllib.request.urlretrieve(url, dst)
    print(f"  [OK] {dst.name}: {dst.stat().st_size / (1024**2):.2f} MiB")

# Isolate Colab/Kaggle output directories from REPO_DIR so --resume never reuses
# cloned repository results (e.g. local GTX 1650 baseline) and REPO_DIR stays git-clean.
if ENV == "COLAB":
    RUN_ROOT = Path("/content/colab_run")
    RESULTS_DIR = RUN_ROOT / "results"
    FIGURES_DIR = RUN_ROOT / "figures"
    CKPT_DIR = (DRIVE_OUT_DIR / "ckpt") if DRIVE_OUT_DIR is not None else (RUN_ROOT / "ckpt")
elif ENV == "KAGGLE":
    RUN_ROOT = Path("/kaggle/working/kaggle_run")
    RESULTS_DIR = RUN_ROOT / "results"
    FIGURES_DIR = RUN_ROOT / "figures"
    CKPT_DIR = RUN_ROOT / "ckpt"
else:
    RUN_ROOT = REPO_DIR
    RESULTS_DIR = REPO_DIR / "results"
    FIGURES_DIR = REPO_DIR / "figures"
    CKPT_DIR = RESULTS_DIR / "ckpt"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

print(f"REPO_DIR    : {REPO_DIR}")
print(f"RUN_ROOT    : {RUN_ROOT}")
print(f"RESULTS_DIR : {RESULTS_DIR}")
print(f"FIGURES_DIR : {FIGURES_DIR}")
print(f"CKPT_DIR    : {CKPT_DIR}")
""",
    ),
    (
        "markdown",
        "## Cell 1 — Kiểm tra PyTorch CUDA & cài bổ sung thư viện (không ghi đè PyTorch CUDA)",
    ),
    (
        "code",
        """# ============================================================================
# Cell 1: Verify CUDA PyTorch & install lightweight dependencies if missing
# ============================================================================
import importlib.util
import subprocess
import sys

# NEVER reinstall torch on Colab/Kaggle — preserve preinstalled CUDA build.
REQUIRED_PACKAGES = [
    ("transformers", "transformers>=4.45"),
    ("accelerate", "accelerate>=0.34"),
    ("scipy", "scipy>=1.11"),
    ("pandas", "pandas>=2.1"),
    ("matplotlib", "matplotlib>=3.8"),
    ("seaborn", "seaborn>=0.13"),
]

to_install = [spec for mod, spec in REQUIRED_PACKAGES if importlib.util.find_spec(mod) is None]
if to_install:
    print(f"Installing missing packages: {to_install}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
else:
    print("All required packages are already installed.")

import torch
import transformers

HAS_CUDA = torch.cuda.is_available()
print(f"Python       : {sys.version.split()[0]}")
print(f"PyTorch      : {torch.__version__} | CUDA available: {HAS_CUDA} (CUDA {torch.version.cuda})")
print(f"Transformers : {transformers.__version__}")
if HAS_CUDA:
    props = torch.cuda.get_device_properties(0)
    try:
        native_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
    dtype_hint = (
        "bfloat16 (native SM>=8.0)"
        if native_bf16
        else "auto GEMM probe in Cell 2 (float16 on Tensor-Core T4/RTX vs float32 SIMT on non-Tensor-Core SM 7.5 GTX 1650)"
    )
    print(
        f"GPU Device   : {props.name} (SM {props.major}.{props.minor}) "
        f"| VRAM: {props.total_memory / (1024**3):.2f} GB "
        f"| Native BF16: {native_bf16} | dtype: {dtype_hint}"
    )
else:
    print("WARNING: No CUDA GPU detected. Cell 2 will fall back to --dry-run mode.")
""",
    ),
    (
        "markdown",
        "## Cell 2 — Tầng 1: Đo đạc GPU thực tế (`gpu_profiler.py` — E1, E2, E3, E3b)",
    ),
    (
        "code",
        """# ============================================================================
# Cell 2: Tier 1 Real GPU LLM Profiling (E1, E2, E3, E3b)
# ============================================================================
import json
import subprocess
import sys
import time
from pathlib import Path
import torch

t0 = time.perf_counter()
gpu_profile_path = RESULTS_DIR / "gpu_profile.json"
cmd = [
    sys.executable,
    "-u",
    "-m",
    "src.mooncake_repro.gpu_profiler",
    "--out",
    str(gpu_profile_path),
    "--ckpt-dir",
    str(CKPT_DIR),
    "--models",
    "auto",
]
if not torch.cuda.is_available():
    cmd.append("--dry-run")

print("Running:", " ".join(cmd))
proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"gpu_profiler failed with exit code {ret}")

prof = json.loads(gpu_profile_path.read_text(encoding="utf-8"))
fp = prof["fitted_params"]
arch = prof.get("model_architecture", {})
e3b = prof["e3_calibration_replay"]
print("\\n" + "=" * 72)
print(f"TIER 1 COMPLETE in {(time.perf_counter() - t0) / 60:.2f} min")
print(f"GPU           : {prof['metadata']['gpu_name']} ({prof['metadata']['gpu_vram_gb']} GB)")
print(
    f"Primary Model : {prof['primary_model']} "
    f"(dtype={arch.get('dtype', 'n/a')}, kv={arch.get('kv_bytes_per_token', 0)/1024:.1f} KiB/tok, "
    f"dry_run={prof['metadata']['dry_run']})"
)
print(
    f"Prefill Fit   : alpha={fp['prefill_alpha']:.3e}, beta={fp['prefill_beta']:.5f}, "
    f"gamma={fp['prefill_gamma']:.2f} ms (R^2={fp['prefill_r2']:.4f}, MAPE={fp['prefill_mape_pct']:.2f}%)"
)
print(
    f"Decode Fit    : d0={fp['decode_d0_ms']:.2f}, db={fp['decode_db_ms']:.4f}, "
    f"dbl={fp['decode_dbl_ms']:.3e} ms (R^2={fp['decode_r2']:.4f})"
)
print(
    f"KV Transfer   : Pinned H2D={fp['h2d_pinned_gbps']:.2f} GB/s, D2H={fp['d2h_pinned_gbps']:.2f} GB/s | "
    f"Pageable H2D={fp['h2d_pageable_gbps']:.2f} GB/s"
)
print(
    f"Layer Overlap : median overhead={fp['layer_overlap_overhead_ms']:.2f} ms | "
    f"max reduction={prof['e2_layerwise']['summary']['max_overhead_reduction_ratio']:.2f}x "
    f"(<= {fp.get('num_layers', arch.get('num_layers', '?'))} layers)"
)
print(
    f"Calibration   : 100-req unbiased replay R^2={fp['calibration_r2']:.4f}, "
    f"MAPE={fp['calibration_mape_pct']:.2f}%, P95 err={e3b.get('p95_abs_pct_err', 0.0):.2f}%, "
    f"speedup_vs_cold={e3b['avg_ttft_speedup_vs_cold']:.2f}x"
)
print("=" * 72)
""",
    ),
    (
        "markdown",
        "## Cell 3 — Tầng 2: Bộ thí nghiệm trên 3 Trace FAST '25 chính thức (`experiments.py` — E4–E7 & Ablations)",
    ),
    (
        "code",
        """# ============================================================================
# Cell 3: Tier 2 Full 8-Seed FAST '25 Trace Simulation & Comparison Suite
# ============================================================================
import subprocess
import sys
import time

t0 = time.perf_counter()
cmd = [
    sys.executable,
    "-u",
    "-m",
    "src.mooncake_repro.experiments",
    "--gpu-profile",
    str(RESULTS_DIR / "gpu_profile.json"),
    "--out-dir",
    str(RESULTS_DIR),
    "--resume",
]
print("Running:", " ".join(cmd))
proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"experiments.py failed with exit code {ret}")
print(f"\\nTIER 2 COMPLETE in {(time.perf_counter() - t0) / 60:.2f} min")
""",
    ),
    (
        "markdown",
        "## Cell 4 — Sinh 9 biểu đồ chuẩn học thuật 300 DPI (`plot_figures.py` — 6 hình báo cáo + 3 hình slide)",
    ),
    (
        "code",
        """# ============================================================================
# Cell 4: Generate & Display 9 Publication & Slide Figures (300 DPI)
# ============================================================================
import subprocess
import sys
from pathlib import Path

cmd = [
    sys.executable,
    "-u",
    "-m",
    "src.mooncake_repro.plot_figures",
    "--results-dir",
    str(RESULTS_DIR),
    "--fig-dir",
    str(FIGURES_DIR),
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)

pngs = sorted(FIGURES_DIR.glob("*.png"))
print(f"Generated {len(pngs)} figures:")
for p in pngs:
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

try:
    from IPython.display import Image, display  # type: ignore

    for p in pngs:
        print(f"\\n--- {p.name} ---")
        display(Image(filename=str(p), width=820))
except Exception:
    pass
""",
    ),
    (
        "markdown",
        "## Cell 5 — Bảng đối chiếu trực tiếp với bài báo gốc & Đóng gói `mooncake_nhom09_results.zip`",
    ),
    (
        "code",
        """# ============================================================================
# Cell 5: Comparison Summary vs. Mooncake FAST '25 & Package Downloadable Zip
# ============================================================================
import json
import shutil
import zipfile
from pathlib import Path
import pandas as pd

gpu_prof_path = RESULTS_DIR / "gpu_profile.json"
if gpu_prof_path.exists():
    gp = json.loads(gpu_prof_path.read_text(encoding="utf-8"))
    print("=== GPU PROFILE SUMMARY (gpu_profile.json) ===")
    print(f"GPU           : {gp['metadata']['gpu_name']} ({gp['metadata']['gpu_vram_gb']} GB VRAM)")
    print(f"Primary Model : {gp['primary_model']} | dry_run={gp['metadata']['dry_run']}")
    print("Fitted Params :", json.dumps(gp["fitted_params"], indent=2))

comp_csv = RESULTS_DIR / "comparison_vs_paper.csv"
comp_json = RESULTS_DIR / "comparison_vs_paper.json"
if comp_csv.exists():
    df_comp = pd.read_csv(comp_csv)
    print("\\n=== COMPARISON VS. ORIGINAL MOONCAKE (2407.00079v5 / USENIX FAST '25) ===")
    print(df_comp.to_string(index=False))
elif comp_json.exists():
    print("\\n=== COMPARISON VS. ORIGINAL MOONCAKE (JSON) ===")
    print(json.dumps(json.loads(comp_json.read_text(encoding="utf-8")), indent=2)[:4000])
else:
    print("comparison_vs_paper.{csv,json} not found yet.")

if comp_json.exists():
    cj = json.loads(comp_json.read_text(encoding="utf-8"))
    if isinstance(cj, dict):
        print(
            "\\nComparison JSON metadata:",
            {k: v for k, v in cj.items() if k not in ("rows", "table", "experiments")},
        )

summary_json = RESULTS_DIR / "summary_all.json"
if summary_json.exists():
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    print("Summary keys:", list(summary.keys()))

# Package results/ + figures/ into a clean zip archive
if ENV == "COLAB":
    zip_path = Path("/content/mooncake_nhom09_results.zip")
elif ENV == "KAGGLE":
    zip_path = Path("/kaggle/working/mooncake_nhom09_results.zip")
else:
    zip_path = RESULTS_DIR / "mooncake_nhom09_results.zip"

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for folder, prefix in [(RESULTS_DIR, "results"), (FIGURES_DIR, "figures")]:
        for fp in sorted(folder.rglob("*")):
            if not fp.is_file():
                continue
            if fp.resolve() == zip_path.resolve():
                continue
            if "ckpt" in fp.parts or fp.name == ".gitkeep":
                continue
            arcname = f"{prefix}/{fp.relative_to(folder).as_posix()}"
            zf.write(fp, arcname=arcname)

print(f"\\nPackaged archive: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")

# Mirror to Google Drive if mounted
if DRIVE_OUT_DIR is not None:
    drive_zip = DRIVE_OUT_DIR / zip_path.name
    shutil.copy2(zip_path, drive_zip)
    print(f"Copied archive to Google Drive: {drive_zip}")

# Trigger browser download automatically when running in Google Colab
if ENV == "COLAB":
    try:
        from google.colab import files  # type: ignore

        files.download(str(zip_path))
        print("Triggered Colab file download.")
    except Exception as exc:
        print(f"Auto-download skipped ({type(exc).__name__}); download manually from {zip_path}")
""",
    ),
]


def build_notebook(out_path: Path = OUT_NB) -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "provenance": [],
                "gpuType": "H100",
            },
            "accelerator": "GPU",
        }
    )

    cells = []
    for idx, (ctype, src) in enumerate(CELLS):
        src_clean = src.strip("\n")
        if ctype == "markdown":
            cells.append(nbf.v4.new_markdown_cell(src_clean))
        elif ctype == "code":
            # Static syntax verification via ast.parse before writing
            ast.parse(src_clean, filename=f"<cell_{idx}>")
            cells.append(nbf.v4.new_code_cell(src_clean))
        else:
            raise ValueError(f"Unknown cell type: {ctype}")

    nb["cells"] = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))

    # Reload JSON & re-verify structure
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert reloaded["nbformat"] == 4
    n_code = sum(1 for c in reloaded["cells"] if c["cell_type"] == "code")
    n_md = sum(1 for c in reloaded["cells"] if c["cell_type"] == "markdown")
    print(f"Built {out_path} ({len(reloaded['cells'])} cells: {n_code} code, {n_md} markdown) [ast.parse OK]")
    return out_path


if __name__ == "__main__":
    build_notebook()
