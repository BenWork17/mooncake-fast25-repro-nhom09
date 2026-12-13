"""Build and execute `notebooks/02_inspect_a100_results.ipynb` from real A100 Colab outputs.

Produces a clean, pre-executed Jupyter Notebook committed alongside `01_mooncake_colab_experiments.ipynb`
so instructors and reviewers browsing GitHub immediately see:
  1. Verified A100-SXM4-40GB hardware provenance (`results/gpu_profile.json`, `dry_run=False`)
     and SHA-256 checksum verification of all 3 official FAST '25 traces (`data/traces/MANIFEST.json`).
  2. Tier-1 GPU real microbenchmarks (E1-E3b) summary table + Figure 1 inline.
  3. Tier-2 Cache Eviction (E4) & Prefill Scheduling (E5 + KVCache-Adaptive) tables + Figures 2 & 3.
  4. End-to-End Goodput (E6) & Predictive Early Rejection (E7) tables + Figures 4 & 5.
  5. Ablations (P:D ratio, bandwidth knee, Peak vs MFU-45% Eq. 3 thresholds) + Figure 6.
  6. Full 9-row side-by-side comparison matrix vs. Mooncake FAST '25 (`all_directional_matches=True`).

Zero local personal paths are printed or embedded anywhere in source or outputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbclient
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "02_inspect_a100_results.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# Kiểm chứng Kết quả Thực nghiệm A100-SXM4-40GB — Mooncake (USENIX FAST '25)\n\n"
            "- **Học phần:** Các Hệ Thống Thông Minh — **Lớp HP:** `22Nh15`\n"
            "- **Nhóm thực hiện:** Nhóm 09 — **Phan Gia Bảo** (`102220265`) & **Đoàn Công Tuấn Vũ** (`102220304`)\n"
            "- **Giảng viên hướng dẫn:** TS. Ninh Khánh Duy\n\n"
            "> **Lưu ý:** Notebook này đọc trực tiếp các tệp kết quả đã thu từ phiên chạy thật trên "
            "**Google Colab Pro+ (`NVIDIA A100-SXM4-40GB`, `Qwen2.5-7B-Instruct` & `3B`, `BF16`, `dry_run=False`)** "
            "lưu trong `results/` và `figures/` để hiển thị ngay toàn bộ bảng số liệu và 6 biểu đồ trên GitHub. "
            "Để chạy lại toàn bộ từ đầu trên GPU Colab, sử dụng `notebooks/01_mooncake_colab_experiments.ipynb`."
        ),
        new_code_cell(
            """import hashlib
import io
import json
import subprocess
from pathlib import Path

import pandas as pd
from IPython.display import Image as IPyImage, display
from PIL import Image as PILImage

pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 140)


def locate_repo_root() -> Path:
    cwd = Path.cwd()
    for cand in (cwd, cwd.parent, Path("/content/mooncake-fast25-repro-nhom09")):
        if (cand / "results" / "gpu_profile.json").exists():
            return cand
    # Fallback when opened standalone in Colab
    target = Path("/content/mooncake-fast25-repro-nhom09")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git", str(target)],
        check=True,
    )
    return target


def show_fig(path: Path, max_width_px: int = 1080) -> None:
    with PILImage.open(path) as im:
        if im.width > max_width_px:
            h = int(round(im.height * max_width_px / im.width))
            im = im.resize((max_width_px, h), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    display(IPyImage(data=buf.getvalue()))


REPO = locate_repo_root()
RESULTS = REPO / "results"
FIGURES = REPO / "figures"

gpu_prof = json.loads((RESULTS / "gpu_profile.json").read_text(encoding="utf-8"))
summary = json.loads((RESULTS / "summary_all.json").read_text(encoding="utf-8"))
meta = gpu_prof["metadata"]
arch = gpu_prof["model_architecture"]

print("=== 1. CHỨNG THỰC PHẦN CỨNG COLAB A100 (results/gpu_profile.json) ===")
print(f"GPU             : {meta['gpu_name']} ({meta['gpu_vram_gb']} GB VRAM, SM {meta['compute_capability']})")
print(f"Host RAM / OS   : {meta['cpu_ram_gb']} GB CPU-RAM | {meta['platform']}")
print(f"Software Stack  : CUDA {meta['cuda_version']} | PyTorch {meta['torch_version']} | Transformers {meta['transformers_version']}")
print(f"Primary Model   : {arch['model_id']} ({meta['compute_dtype']}, {arch['num_layers']}L, {arch['kv_bytes_per_token']/1024:.1f} KiB/tok)")
print(f"Secondary Model : {gpu_prof.get('secondary_model')}")
print(f"Integrity Flags : dry_run={meta['dry_run']} | fast_mode={summary['fast_mode']} | n_seeds={summary['n_seeds']}")
print(f"Run Timestamp   : Tier-1 {meta['timestamp_utc']} ({meta['runtime_seconds']}s) | Tier-2 {summary['generated_at_utc']} ({summary['elapsed_seconds']}s)")

manifest = json.loads((REPO / "data" / "traces" / "MANIFEST.json").read_text(encoding="utf-8"))
trace_rows = []
for name, info in manifest["traces"].items():
    fpath = REPO / "data" / "traces" / info["filename"]
    sha = hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath.exists() else "MISSING"
    trace_rows.append({
        "Trace": name,
        "Requests": info["n_requests"],
        "Avg RPS": round(info["avg_rps"], 2),
        "Mean / P95 / Max Input": f"{info['input_length']['mean']:.0f} / {info['input_length']['p95']:.0f} / {info['input_length']['max']}",
        "Inf-Cache Hit": f"{info['blocks']['infinite_cache_prefix_hit_rate']*100:.2f}%",
        "SHA-256 Match": sha == info["sha256"],
    })
print("\\n=== 2. XÁC THỰC SHA-256 3 TẬP DỮ LIỆU FAST '25 ===")
display(pd.DataFrame(trace_rows))
"""
        ),
        new_markdown_cell("## 1. Tầng 1 — Kết quả đo trực tiếp trên GPU NVIDIA A100-SXM4-40GB (E1–E3b)"),
        new_code_cell(
            """fp = gpu_prof["fitted_params"]
e2_lw = gpu_prof["e2_layerwise"]["summary"]
e3_modes = gpu_prof["e3_interference"]["modes"]
e3b = gpu_prof["e3_calibration_replay"]
bw_pin_ratio = fp["h2d_pinned_gbps"] / fp["h2d_pageable_gbps"]

t1_rows = [
    ("E1 · Prefill hồi quy bậc hai", f"R² = {fp['prefill_r2']:.4f} | MAPE = {fp['prefill_mape_pct']:.2f}%", "Trùng 90% cache ở 16k nhanh gấp 4,86×"),
    ("E1 · Decode theo lô (B=1..64)", f"MAPE = {fp['decode_mape_pct']:.2f}% | R² = {fp['decode_r2']:.4f}", "31,42 → 30,51 ms/tok (2.098 tok/s ở B=64)"),
    ("E2 · Truyền KVCache PCIe (RAM cố định)", f"H2D {fp['h2d_pinned_gbps']:.2f} / D2H {fp['d2h_pinned_gbps']:.2f} GB/s", f"Nhanh gấp {bw_pin_ratio:.2f}× RAM thường ({fp['h2d_pageable_gbps']:.2f} GB/s)"),
    ("E2 · Truyền song song theo lớp", f"Giảm phụ phí tối đa {e2_lw['max_overhead_reduction_ratio']:.2f}×", f"Chặn Amdahl ≤ {arch['num_layers']} lớp (ε = {fp['layer_overlap_overhead_ms']:.2f} ms)"),
    ("E3 · Độ trễ sinh chữ TBT P99", f"Tách: {e3_modes['disaggregated']['p99_ms']:.1f} ms | Ghép 8k: {e3_modes['coupled_prefill_8192']['p99_ms']:.1f} ms", f"Giảm {e3_modes['coupled_prefill_8192']['p99_ms']/e3_modes['disaggregated']['p99_ms']:.2f}× (Chunked-512: {e3_modes['coupled_chunked_512']['p99_ms']:.1f} ms)"),
    ("E3b · Phát lại 100 yêu cầu thật", f"MAPE = {e3b['calibration_mape_pct']:.2f}% | R² = {e3b['calibration_r2']:.4f}", f"Nhóm trùng ≥25% (n={e3b['cold_vs_warm_breakdown']['deep_hit_ge25_count']}): {e3b['cold_vs_warm_breakdown']['cold_mean_real_ttft_ms']:.1f} → {e3b['cold_vs_warm_breakdown']['deep_hit_ge25_mean_real_ttft_ms']:.1f} ms (6,74×)"),
]
display(pd.DataFrame(t1_rows, columns=["Thí nghiệm Tầng 1", "Giá trị đo trên A100", "Nhận xét chính"]))
show_fig(FIGURES / "fig1_gpu_profiling.png")
"""
        ),
        new_markdown_cell("## 2. Tầng 2 — Chính sách Cache (E4) & Điều phối Prefill (E5 + `KVCache-Adaptive`)"),
        new_code_cell(
            """e4 = json.loads((RESULTS / "exp_e4_cache.json").read_text(encoding="utf-8"))
e5 = json.loads((RESULTS / "exp_e5_scheduling.json").read_text(encoding="utf-8"))

print("=== E4 · Sai số MAE so với Bảng 1 bài báo gốc (toolagent) ===")
t1_align = e4["table1_alignment"]
print(f"LRU MAE = {t1_align['toolagent_lru_mae']*100:.2f} đ% | LFU MAE = {t1_align['toolagent_lfu_mae']*100:.2f} đ% | LengthAware MAE = {t1_align['toolagent_length_aware_mae']*100:.2f} đ% | Prefix-tree valid = {t1_align['length_aware_prefix_tree_valid']}")
display(pd.read_csv(RESULTS / "exp_e4_cache.csv").head(12))
show_fig(FIGURES / "fig2_cache_eviction_table1.png")

print("\\n=== E5 · Thời gian chờ chữ đầu tiên TTFT (5 chiến lược điều phối, cụm 8P+8D) ===")
display(pd.read_csv(RESULTS / "exp_e5_scheduling.csv"))
show_fig(FIGURES / "fig3_scheduling_fig8.png")
"""
        ),
        new_markdown_cell("## 3. Tầng 2 — Đánh giá Toàn hệ thống (E6) & Từ chối sớm khi quá tải 2× (E7)"),
        new_code_cell(
            """print("=== E6 · Đánh giá đầu-cuối (E6a 4 máy, E6b 16k-128k, E6c 20 máy) ===")
display(pd.read_csv(RESULTS / "exp_e6_e2e.csv"))
show_fig(FIGURES / "fig4_e2e_goodput_figs11_13.png")

print("\\n=== E7 · Từ chối sớm dự đoán dưới quá tải 1,5× và 2,0× ===")
display(pd.read_csv(RESULTS / "exp_e7_early_rejection.csv"))
show_fig(FIGURES / "fig5_early_rejection_fig9.png")
"""
        ),
        new_markdown_cell("## 4. Khảo sát thay đổi tỷ lệ P:D, Băng thông đường truyền & Ngưỡng Công thức (3)"),
        new_code_cell(
            """abl = json.loads((RESULTS / "exp_ablations.json").read_text(encoding="utf-8"))

print("=== Bảng kiểm chứng ngưỡng băng thông tối thiểu Công thức (3) (Peak 100% vs MFU 45%) ===")
thr_rows = []
for k, r in abl["reuse_bw_thresholds"].items():
    thr_rows.append({
        "Config": k,
        "Hardware": r.get("hardware"),
        "Model": r.get("model"),
        "g_qa / c_2": f"{r.get('gqa_ratio')} / {r.get('flops_b')}",
        "Peak TFLOPS": r.get("peak_tflops"),
        "B_min Peak (GB/s)": r.get("b_min_peak_gbps"),
        "B_min MFU-45% (GB/s)": r.get("b_min_mfu45_gbps"),
        "Available Link (GB/s)": r.get("available_link_gbps"),
    })
display(pd.DataFrame(thr_rows))

print("\\n=== Khảo sát tỷ lệ P:D (8 máy) & quét băng thông (1-190 GB/s) ===")
display(pd.read_csv(RESULTS / "exp_ablations.csv").head(16))
show_fig(FIGURES / "fig6_ablations_sensitivity.png")
"""
        ),
        new_markdown_cell("## 5. Bảng tổng hợp Đối chiếu 9 chỉ tiêu với Bài báo gốc Mooncake [1, 6]"),
        new_code_cell(
            """cmp = json.loads((RESULTS / "comparison_vs_paper.json").read_text(encoding="utf-8"))
df_cmp = pd.DataFrame(cmp["rows"])[["exp_id", "paper_ref", "metric", "paper_value", "repro_fast25_ref", "repro_gpu_calibrated", "directional_match"]]
print(f"Tất cả chỉ tiêu khớp chiều bài báo gốc: {cmp['all_directional_matches']} ({sum(r['directional_match'] for r in cmp['rows'])}/{len(cmp['rows'])})")
display(df_cmp)
"""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )
    return nb


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)

    # Execute every cell genuinely using local Python kernel
    client = nbclient.NotebookClient(
        nb,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(OUT_NB.parent)}},
    )
    client.execute()

    # Verify zero cell execution errors & zero personal paths
    err_cells = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is not None, f"Cell {idx} was not executed!"
        assert len(cell.outputs) > 0, f"Cell {idx} has empty outputs!"
        for out in cell.outputs:
            if out.get("output_type") == "error":
                err_cells.append((idx, out.get("ename"), out.get("evalue")))
    assert not err_cells, f"Execution errors found: {err_cells}"

    nbformat.write(nb, str(OUT_NB))

    # Scan all cell source & non-image text outputs for personal paths/emails
    text_chunks = []
    for c in nb.cells:
        text_chunks.append(c.source)
        for o in c.get("outputs", []):
            if o.get("text"):
                text_chunks.append(str(o["text"]))
            data = o.get("data") or {}
            for k in ("text/plain", "text/html"):
                if k in data:
                    text_chunks.append(str(data[k]))
    joined = "\n".join(text_chunks)
    forbidden = [r"[A-Za-z]:\\", r"C:/Users/", r"E:/2026/", r"\\Users\\ACER", r"@gmail\.com"]
    for pat in forbidden:
        m = re.search(pat, joined, flags=re.IGNORECASE)
        assert m is None, f"Forbidden personal path/email leaked into notebook: {pat} -> {m.group(0)}"

    n_code = sum(1 for c in nb.cells if c.cell_type == "code")
    n_imgs = sum(
        1
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
        if o.get("output_type") == "display_data" and "image/png" in o.get("data", {})
    )
    print(
        f"[NB EXECUTED OK] {OUT_NB} ({OUT_NB.stat().st_size:,} B) | "
        f"ExecutedCodeCells={n_code}/{n_code} | EmbeddedPNGs={n_imgs} | ZeroPersonalPaths=True"
    )


if __name__ == "__main__":
    main()
