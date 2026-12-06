"""Comprehensive defense-hardened verification & regression test suite for Mooncake (USENIX FAST '25).

Covers EVERY Round 1 Defense invariant (S-C1..S-C12, A-C1..A-C7, D-C2..D-C3):
  1. Official FAST '25 trace loader (`trace_loader.py`) on real `data/traces/*.jsonl`
  2. Analytical equations: exact SwiGLU Eq. (3) Peak & MFU-45% thresholds, Amdahl Eq. (4) <= num_layers,
     congestion-aware Eq. (5) Proposal C gating (including local_prefix == 0)
  3. GPU profiler `--dry-run` schema, `model_architecture`, Amdahl bound `<= num_layers`, unbiased E3b,
     and dynamic `HardwareProfile.from_gpu_profile()` VRAM & TBT SLO scaling
  4. Simulator cache policies (Prefix-tree validity for `LengthAwareCache`: `block_hit == prefix_hit`,
     full-trace Table 1 `MAE <= 0.03`), causal ordering & directional guarantees
  5. Tier-2 experiments `--fast` strict invariants:
     - E4: `5859` (3M-tok) point present, `LengthAwareCache` prefix-tree valid
     - E5: strict TTFT ordering, Proposal C beats fixed `kvcache_centric` under `congested_pcie` (`p < 0.05`)
     - E6c: strict `tbt_slo(vllm_coupled) < tbt_slo(vllm_chunked) < tbt_slo(mooncake_10p10d)` + McNemar `p < 0.05`
     - E7: strict `rej(pred) < rej(none)`, `rej(pred) < rej(naive)`, `goodput(pred) > goodput(none)`,
           `goodput(pred) > goodput(naive)`, `wasted(pred) < wasted(none)`, `osc_std(pred) < osc_std(naive)`
     - Ablations: Amdahl `overhead_reduction_x <= num_layers`, extended `1..190 GB/s` BW knee, `theta_sensitivity_sweep`,
                  `er_guard_sensitivity_sweep`, dynamic `reuse_bw_thresholds` (`Peak` & `MFU-45%` + `live_measured_gpu`)
     - Stats: proper `test_unit` emitted (`paired_requests`, `block_bootstrap_60s`, `mcnemar_paired_requests`, `independent_seeds`),
              `p < 0.05` achieved (zero fake `p = 1.0` loops)
  6. Strict report guard: `load_real_results(..., strict=True)` MUST reject `dry_run=True` or `fast_mode=True`
  7. All 9 300-DPI figures (`fig1..fig6.png` + `slide_fig5/6/8.png`) valid PNGs with high-res dimensions
  8. Portable Colab notebook parsing, AST compilation, Drive-mount ordering, `--resume`, and zero personal paths
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mooncake_repro.paper_benchmarks import (
    MODEL_SPECS,
    ORIGINAL_BENCHMARKS,
    compute_all_reuse_thresholds,
    compute_prefix_hit_ratio,
    compute_strict_goodput,
    decode_vram_ok,
    empirical_prefill_ms,
    kv_bytes_per_block,
    kv_bytes_per_token,
    layerwise_latency_ms,
    min_reuse_bandwidth_gbps,
    predictive_er_should_reject,
    prefill_flops,
    reuse_bw_to_compute_ratio,
    should_migrate_hotspot,
    swiglu_flops_b,
    ttft_cost_estimate_s,
)
from src.mooncake_repro.plot_figures import (
    EXPECTED_FIGURES,
    EXPECTED_PAPER_FIGURES,
    EXPECTED_SLIDE_FIGURES,
)
from src.mooncake_repro.simulator import (
    HardwareProfile,
    PrefixBlockCache,
    SimulationConfig,
    evaluate_cache_policy,
    run_cluster_simulation,
)
from src.mooncake_repro.trace_loader import (
    DEFAULT_BLOCK_SIZE,
    build_arxiv_like_trace,
    build_leval_like_trace,
    build_long_context_trace,
    default_trace_dir,
    load_trace,
    trace_summary,
)

TRACES_DIR = REPO_ROOT / "data" / "traces"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "01_mooncake_colab_experiments.ipynb"
REPORT_BUILDER_PATH = REPO_ROOT / "report" / "build_imrad_report.py"


# ---------------------------------------------------------------------------
# Shared Module-Scoped End-to-End Smoke Fixture (Isolated in tmp_path)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def e2e_fast_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run Tier-1 --dry-run -> Tier-2 --fast -> plot_figures (9 PNGs) into an isolated temp dir."""
    base_dir = tmp_path_factory.mktemp("mooncake_e2e_fast")
    res_dir = base_dir / "results"
    fig_dir = base_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    gpu_prof_path = res_dir / "gpu_profile.json"

    # 1. GPU Profiler (--dry-run)
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.mooncake_repro.gpu_profiler",
            "--out",
            str(gpu_prof_path),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"gpu_profiler --dry-run failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"

    # 2. Experiments (--fast)
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.mooncake_repro.experiments",
            "--gpu-profile",
            str(gpu_prof_path),
            "--out-dir",
            str(res_dir),
            "--fast",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"experiments --fast failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"

    # 3. Publication + Slide Figures (9 PNGs)
    p3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.mooncake_repro.plot_figures",
            "--results-dir",
            str(res_dir),
            "--fig-dir",
            str(fig_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, f"plot_figures failed:\nSTDOUT:\n{p3.stdout}\nSTDERR:\n{p3.stderr}"

    return {
        "results_dir": res_dir,
        "fig_dir": fig_dir,
        "gpu_profile_path": gpu_prof_path,
        "gpu_profile": json.loads(gpu_prof_path.read_text(encoding="utf-8")),
    }


# ---------------------------------------------------------------------------
# 1. Official FAST '25 Trace Loader Tests
# ---------------------------------------------------------------------------

class TestTraceLoader:
    @pytest.mark.parametrize(
        "trace_name,expected_count",
        [
            ("conversation", 12031),
            ("toolagent", 23608),
            ("synthetic", 3993),
        ],
    )
    def test_real_traces_load_and_match_manifest(self, trace_name: str, expected_count: int) -> None:
        manifest = json.loads((TRACES_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
        expected = manifest["traces"][trace_name]

        reqs = load_trace(trace_name, data_dir=TRACES_DIR)
        assert len(reqs) == expected_count
        assert reqs[0].arrival_s == pytest.approx(0.0, abs=1e-9)
        assert reqs[0].block_size == DEFAULT_BLOCK_SIZE

        for i in range(1, len(reqs)):
            assert reqs[i].arrival_s >= reqs[i - 1].arrival_s
        for r in reqs[:200]:
            assert r.input_length > 0
            assert r.output_length >= 1
            assert len(r.hash_ids) >= 1

        summary = trace_summary(reqs)
        assert summary["n_requests"] == expected["n_requests"]
        assert summary["total_block_refs"] == expected["blocks"]["total_block_refs"]
        assert summary["unique_blocks"] == expected["blocks"]["unique_hash_ids"]
        assert summary["inf_cache_prefix_hit_rate"] == pytest.approx(
            expected["blocks"]["infinite_cache_prefix_hit_rate"], abs=0.005
        )

    def test_load_scale_slicing_and_validation(self) -> None:
        base = load_trace("conversation", data_dir=TRACES_DIR, max_requests=250)
        fast2x = load_trace("conversation", data_dir=TRACES_DIR, load_scale=2.0, max_requests=250)
        assert len(base) == 250
        assert len(fast2x) == 250
        assert fast2x[-1].arrival_s == pytest.approx(base[-1].arrival_s / 2.0, rel=1e-6)

        windowed = load_trace("toolagent", data_dir=TRACES_DIR, time_window_s=60.0)
        assert len(windowed) > 0
        assert all(r.arrival_s <= 60.0 + 1e-9 for r in windowed)

        with pytest.raises(ValueError):
            load_trace("conversation", data_dir=TRACES_DIR, load_scale=0.0)
        with pytest.raises(ValueError):
            load_trace("conversation", data_dir=TRACES_DIR, subsample_stride=0)
        with pytest.raises(FileNotFoundError):
            load_trace("nonexistent_trace_xyz", data_dir=TRACES_DIR)

    def test_default_trace_dir_and_synthetic_workloads(self) -> None:
        assert default_trace_dir().is_dir()

        arxiv = build_arxiv_like_trace(rps=1.5, duration_s=60.0, seed=42)
        assert len(arxiv) >= 12
        assert trace_summary(arxiv)["inf_cache_prefix_hit_rate"] == pytest.approx(0.0, abs=1e-6)

        leval = build_leval_like_trace(rps=1.0, duration_s=80.0, seed=42)
        leval_s = trace_summary(leval)
        assert leval_s["input_mean"] > 12000
        assert leval_s["inf_cache_prefix_hit_rate"] > 0.60

        lc32 = build_long_context_trace(prompt_len=32768, rps=0.5, duration_s=60.0, seed=42)
        assert all(r.input_length == 32768 for r in lc32)
        assert all(r.output_length == 512 for r in lc32)
        assert trace_summary(lc32)["inf_cache_prefix_hit_rate"] > 0.30


# ---------------------------------------------------------------------------
# 2. Paper Benchmarks, Exact SwiGLU Eq. (3) & Amdahl Eq. (4) Tests
# ---------------------------------------------------------------------------

class TestPaperBenchmarks:
    def test_corrected_eq3_swiglu_and_peak_vs_mfu45_thresholds(self) -> None:
        """Verify Eq. (3): FAST '25 8xA800 (5.86 GB/s) & 8xH800 (18.57 GB/s) Peak,
        exact SwiGLU flops_b for Qwen2.5/TinyLlama, and Peak vs MFU-45% consistency.
        """
        llama = MODEL_SPECS["llama3_70b"]
        assert llama.flops_b == pytest.approx(22.0)

        b_a800 = min_reuse_bandwidth_gbps(
            prefix_len=8192,
            hidden_size=llama.hidden_size,
            gqa_ratio=llama.gqa_ratio,
            compute_tflops=2496.0,
            dtype_bytes=2,
            a=llama.flops_a,
            b=llama.flops_b,
        )
        b_h800 = min_reuse_bandwidth_gbps(
            prefix_len=8192,
            hidden_size=llama.hidden_size,
            gqa_ratio=llama.gqa_ratio,
            compute_tflops=7912.0,
            dtype_bytes=2,
            a=llama.flops_a,
            b=llama.flops_b,
        )
        assert b_a800 == pytest.approx(5.86, abs=0.05)
        assert b_h800 == pytest.approx(18.57, abs=0.05)

        # Exact SwiGLU linear FLOP coefficient checks (S-C7)
        assert swiglu_flops_b(3584, 7.0, 18944) == pytest.approx(36.2857, abs=1e-3)  # Qwen2.5-7B
        assert swiglu_flops_b(2048, 8.0, 11008) == pytest.approx(36.7500, abs=1e-3)  # Qwen2.5-3B
        assert swiglu_flops_b(896, 7.0, 4864) == pytest.approx(37.1429, abs=1e-3)    # Qwen2.5-0.5B
        assert swiglu_flops_b(2048, 8.0, 5632) == pytest.approx(21.0000, abs=1e-3)   # TinyLlama-1.1B
        assert MODEL_SPECS["qwen25_7b"].flops_b == pytest.approx(36.2857, abs=1e-3)
        assert MODEL_SPECS["qwen25_0_5b"].flops_b == pytest.approx(37.1429, abs=1e-3)

        # Cross-check exact ratio against explicit S_KV(p) / F(p)
        q7 = MODEL_SPECS["qwen25_7b"]
        ratio = reuse_bw_to_compute_ratio(8192, q7.hidden_size, q7.gqa_ratio, dtype_bytes=2, a=q7.flops_a, b=q7.flops_b)
        skv_p = q7.kv_bytes_per_token * 8192
        f_p = prefill_flops(q7.num_layers, q7.hidden_size, 8192, a=q7.flops_a, b=q7.flops_b)
        assert ratio == pytest.approx(skv_p / f_p, rel=1e-9)

        # Peak vs MFU-45% dual columns in compute_all_reuse_thresholds
        all_thresh = compute_all_reuse_thresholds(prefix_len=8192)
        for key, row in all_thresh.items():
            assert "b_min_peak_gbps" in row and "b_min_mfu45_gbps" in row, f"Missing Peak/MFU columns in {key}"
            assert row["b_min_mfu45_gbps"] == pytest.approx(row["b_min_peak_gbps"] * 0.45, abs=0.005)
        assert all_thresh["llama3_70b_8xA800_peak"]["b_min_peak_gbps"] == pytest.approx(5.86, abs=0.05)
        assert all_thresh["llama3_70b_8xH800_peak"]["b_min_peak_gbps"] == pytest.approx(18.57, abs=0.05)

    def test_equations_1_to_8_amdahl_and_proposal_c_gating(self) -> None:
        # Eq. (1): KVCache sizes
        assert kv_bytes_per_token(80, 8192, 8.0, 2) == pytest.approx(320 * 1024)
        assert kv_bytes_per_token(28, 3584, 7.0, 2) == pytest.approx(56 * 1024)
        assert kv_bytes_per_token(24, 896, 7.0, 2) == pytest.approx(12 * 1024)
        assert kv_bytes_per_block(28, 3584, 7.0, block_size=512, dtype_bytes=2) == pytest.approx(28 * 1024 * 1024)

        # Eq. (2): Prefill latency monotonic in n and decreasing in prefix p
        t_cold = empirical_prefill_ms(8192, 0, alpha=1e-6, beta=0.05, gamma=5.0)
        t_half = empirical_prefill_ms(8192, 4096, alpha=1e-6, beta=0.05, gamma=5.0)
        assert t_cold > t_half > 0

        # Eq. (4) Amdahl's Law bound: layer-wise overhead reduction strictly <= num_layers (S-C6)
        for n_layers in (24, 28, 80):
            t_pf, t_xf = 2000.0, 400.0
            t_ser = layerwise_latency_ms(t_pf, t_xf, pipe_overhead_ms=0.0, layerwise=False, num_layers=n_layers)
            t_lay = layerwise_latency_ms(t_pf, t_xf, pipe_overhead_ms=0.0, layerwise=True, num_layers=n_layers)
            ser_ovh = t_ser - t_pf
            lay_ovh = t_lay - t_pf
            assert lay_ovh >= t_xf / n_layers - 1e-9
            assert (ser_ovh / lay_ovh) <= n_layers + 1e-6

        # Eq. (5): Proposal C congestion gating works for BOTH local_prefix > 0 AND local_prefix == 0 (S-C3)
        assert ttft_cost_estimate_s(1.0, 2.0, 0.5, migrate=True) == pytest.approx(3.5)
        assert should_migrate_hotspot(best_remote_prefix=12, local_prefix=4, threshold=2.0) is True
        assert should_migrate_hotspot(best_remote_prefix=12, local_prefix=4, threshold=2.0, congestion_ratio=1.0, adaptive_gain=2.0) is False
        # Cold-local gating under live sender NIC congestion: small remote prefix blocked, large allowed
        assert should_migrate_hotspot(best_remote_prefix=2, local_prefix=0, threshold=2.0, congestion_ratio=1.0, adaptive_gain=2.0, min_mig_blocks=2) is False
        assert should_migrate_hotspot(best_remote_prefix=20, local_prefix=0, threshold=2.0, congestion_ratio=1.0, adaptive_gain=2.0, min_mig_blocks=2) is True

        # Eq. (6)-(8)
        assert decode_vram_ok([10.0, 20.0], 5.0, 40.0) is True
        assert decode_vram_ok([10.0, 20.0], 15.0, 40.0) is False
        assert predictive_er_should_reject(0.12, 0.10) is True
        assert predictive_er_should_reject(0.08, 0.10) is False

        gp = compute_strict_goodput([5.0, 12.0, 40.0], [0.05, 0.15, 0.04], ttft_slo_s=30.0, tbt_slo_s=0.10, window_s=10.0)
        assert gp["n_slo_met"] == 1
        assert gp["goodput_rps"] == pytest.approx(0.1)
        assert compute_prefix_hit_ratio(500, 1000) == pytest.approx(0.5)

        assert ORIGINAL_BENCHMARKS["table3_overload_er"]["baseline_rejected"] == 4183
        assert ORIGINAL_BENCHMARKS["table3_overload_er"]["prediction_er_rejected"] == 3589


# ---------------------------------------------------------------------------
# 3. GPU Profiler (`--dry-run`) Schema, Amdahl Bound & Dynamic Architecture Tests
# ---------------------------------------------------------------------------

class TestGPUProfilerDryRun:
    def test_dry_run_schema_architecture_and_amdahl_bound(self, e2e_fast_bundle: dict[str, Any]) -> None:
        prof = e2e_fast_bundle["gpu_profile"]
        required_top = {
            "metadata",
            "primary_model",
            "models",
            "fitted_params",
            "e1_prefill",
            "e1_decode",
            "e2_transfer",
            "e2_layerwise",
            "e3_interference",
            "e3_calibration_replay",
        }
        assert required_top.issubset(prof.keys())
        assert prof["metadata"]["dry_run"] is True
        assert prof["metadata"]["gpu_vram_gb"] > 0

        # Wave 1 A-C6: model_architecture emitted explicitly
        arch = prof.get("model_architecture", {})
        assert arch and "num_layers" in arch and "hidden_size" in arch and "kv_bytes_per_token" in arch
        num_layers = int(arch["num_layers"])
        assert num_layers >= 16

        fp = prof["fitted_params"]
        for k in [
            "prefill_alpha", "prefill_beta", "prefill_gamma", "prefill_r2", "prefill_mape_pct",
            "decode_d0_ms", "decode_db_ms", "decode_dbl_ms", "decode_r2",
            "kv_bytes_per_token", "h2d_pinned_gbps", "d2h_pinned_gbps",
            "h2d_pageable_gbps", "d2h_pageable_gbps", "layer_overlap_overhead_ms",
            "calibration_mape_pct", "calibration_r2",
        ]:
            assert k in fp and math.isfinite(float(fp[k])), f"Invalid fitted_params[{k}]"

        assert fp["prefill_r2"] > 0.95
        assert fp["decode_r2"] > 0.95
        assert fp["calibration_r2"] > 0.90
        assert fp["h2d_pinned_gbps"] > fp["h2d_pageable_gbps"]
        assert fp["d2h_pinned_gbps"] > fp["d2h_pageable_gbps"]

        # Wave 1 S-C8 / S-C6: Layer-wise overlap reduction strictly <= num_layers (Amdahl's Law)
        lw_recs = [r for r in prof["e2_layerwise"]["records"] if not r.get("oom", False)]
        assert len(lw_recs) >= 3
        for r in lw_recs:
            assert float(r["overhead_reduction_ratio"]) <= num_layers + 1e-6, (
                f"Amdahl violation in gpu_profiler: ratio={r['overhead_reduction_ratio']} > L={num_layers}"
            )
        assert lw_recs[-1]["layerwise_overhead_ms"] < lw_recs[-1]["serialized_overhead_ms"]

        # Physical coupled prefill causes clear P99 TBT spike vs disaggregated
        modes = prof["e3_interference"]["modes"]
        assert modes["coupled_prefill_8192"]["p99_ms"] > modes["disaggregated"]["p99_ms"] * 5.0

        # Unbiased E3b calibration replay includes P95/max error metrics
        cal = prof["e3_calibration_replay"]
        assert len(cal["records"]) == 100
        assert "p95_abs_pct_err" in cal and "max_abs_pct_err" in cal

    def test_hardware_profile_from_gpu_profile_vram_and_tbt_slo(
        self, e2e_fast_bundle: dict[str, Any], tmp_path: Path
    ) -> None:
        hw = HardwareProfile.from_gpu_profile(e2e_fast_bundle["gpu_profile_path"])
        assert hw.transfer_bw_gbps > 15.0
        assert hw.num_layers >= 16

        # Regression: 80 GB H100 metadata["gpu_vram_gb"] respected + 5x TBT SLO floor >= 0.025s (S-C11)
        h100_prof = json.loads(e2e_fast_bundle["gpu_profile_path"].read_text(encoding="utf-8"))
        h100_prof["metadata"]["gpu_name"] = "NVIDIA H100 80GB HBM3"
        h100_prof["metadata"]["gpu_vram_gb"] = 80.0
        h100_prof["fitted_params"]["decode_d0_ms"] = 5.0
        h100_prof["fitted_params"]["decode_db_ms"] = 0.2
        h100_prof["fitted_params"]["decode_dbl_ms"] = 1e-5
        h100_path = tmp_path / "h100_profile.json"
        h100_path.write_text(json.dumps(h100_prof), encoding="utf-8")

        hw_h100 = HardwareProfile.from_gpu_profile(h100_path)
        assert hw_h100.node_vram_kv_gb > 55.0
        assert 0.025 <= hw_h100.tbt_slo_s < 0.05, f"Expected 5x H100 TBT SLO ~0.026s, got {hw_h100.tbt_slo_s}"


# ---------------------------------------------------------------------------
# 4. Simulator Unit, Prefix-Tree Validity & Directional Guarantees Tests
# ---------------------------------------------------------------------------

class TestSimulator:
    def test_length_aware_prefix_tree_validity_and_full_table1_mae(self) -> None:
        """S-C5: Verify leaf-only prefix-tree eviction guarantees block_hit == prefix_hit
        and full 23,608-req toolagent Table 1 MAE <= 0.03 across LRU, LFU, LengthAwareCache.
        """
        for pol in ("lru", "lfu", "length_aware"):
            cache = PrefixBlockCache(capacity=4, policy=pol)
            for i in range(10):
                cache.access_and_insert([i, i + 100])
                assert len(cache) <= 4
            assert cache.evictions > 0

        # Full toolagent Table 1 check (takes ~1.5s)
        ta_reqs = load_trace("toolagent", data_dir=TRACES_DIR)
        t1_caps = [None, 100000, 50000, 30000, 10000, 1000]
        paper_hits = ORIGINAL_BENCHMARKS["table1_cache_eviction"]["hit_rates"]

        for pol in ("lru", "lfu", "length_aware"):
            preds = []
            for cap in t1_caps:
                res = evaluate_cache_policy(ta_reqs, capacity_blocks=cap, policy=pol, scope="global")
                if pol == "length_aware":
                    assert res["prefix_hit_rate"] == pytest.approx(res["block_hit_rate"], abs=1e-4), (
                        f"Prefix-tree violation in LengthAwareCache at cap={cap}: "
                        f"prefix={res['prefix_hit_rate']} != block={res['block_hit_rate']}"
                    )
                preds.append(res["prefix_hit_rate"])
            mae = sum(abs(a - b) for a, b in zip(preds, paper_hits[pol])) / len(t1_caps)
            assert mae <= 0.03, f"Table 1 MAE too high for {pol}: {mae:.4f} > 0.03"

        # Global shared pool must beat 8-node local cache at exact 5,859 blocks (3M tokens)
        conv_reqs = load_trace("conversation", data_dir=TRACES_DIR, max_requests=3000)
        g_3m = evaluate_cache_policy(conv_reqs, capacity_blocks=5859, policy="lru", scope="global")
        l_3m = evaluate_cache_policy(conv_reqs, capacity_blocks=5859, policy="lru", scope="local", n_nodes=8)
        assert g_3m["prefix_hit_rate"] > l_3m["prefix_hit_rate"] + 0.05

    def test_causal_ordering_and_determinism(self) -> None:
        hw = HardwareProfile.fast25_reference("a800")
        reqs = load_trace("toolagent", data_dir=TRACES_DIR, max_requests=400)
        cfg = SimulationConfig(mode="mooncake_disagg", n_prefill=4, n_decode=4, scheduler="kvcache_centric", seed=42)

        r1 = run_cluster_simulation(reqs, hw, cfg)
        r2 = run_cluster_simulation(reqs, hw, cfg)

        assert r1 == r2
        assert r1["n_total"] == len(reqs)
        assert r1["n_completed"] + r1["n_rejected"] == r1["n_total"]
        assert r1["ttft_stats"]["p99"] >= r1["ttft_stats"]["p90"] >= r1["ttft_stats"]["p50"] > 0.0
        assert r1["tbt_stats"]["p99"] >= r1["tbt_stats"]["p90"] >= r1["tbt_stats"]["p50"] > 0.0

        for cdf_key in ("ttft_cdf", "tbt_cdf"):
            xs = r1[cdf_key]["x"]
            ps = r1[cdf_key]["cdf"]
            assert len(xs) == len(ps) > 10
            assert all(xs[i] >= xs[i - 1] for i in range(1, len(xs)))
            assert all(ps[i] >= ps[i - 1] for i in range(1, len(ps)))
            assert 0.0 < ps[0] <= ps[-1] <= 1.0

    def test_directional_behaviors_scheduling_chunked_disagg_layerwise(self) -> None:
        hw = HardwareProfile.fast25_reference("a800")

        # 1. Layer-wise prefill I/O < Serialized and bounded by Amdahl <= num_layers
        t_comp = hw.prefill_compute_s(65536, 0)
        t_lay = hw.prefill_with_kv_io_s(65536, 0, layerwise=True, store_kv=True)
        t_ser = hw.prefill_with_kv_io_s(65536, 0, layerwise=False, store_kv=True)
        assert t_lay < t_ser
        assert (t_ser - t_comp) / max(t_lay - t_comp, 1e-9) <= hw.num_layers + 1e-6

        # 2. KVCache-centric TTFT < Random TTFT under prefill stress
        reqs_sched = load_trace("toolagent", data_dir=TRACES_DIR, load_scale=1.6, max_requests=600)
        res_rand = run_cluster_simulation(
            reqs_sched, hw, SimulationConfig(mode="mooncake_disagg", n_prefill=4, n_decode=4, scheduler="random", seed=42)
        )
        res_kvc = run_cluster_simulation(
            reqs_sched, hw, SimulationConfig(mode="mooncake_disagg", n_prefill=4, n_decode=4, scheduler="kvcache_centric", seed=42)
        )
        assert res_kvc["ttft_stats"]["mean"] < res_rand["ttft_stats"]["mean"]
        assert res_kvc["prefix_hit_rate"] > res_rand["prefix_hit_rate"]

        # 3. Strict S-C2 progression: vLLM-Coupled < vLLM-Chunked < Mooncake-Disagg TBT SLO
        reqs_e2e = load_trace("toolagent", data_dir=TRACES_DIR, load_scale=1.1, max_requests=600)
        res_coupled = run_cluster_simulation(reqs_e2e, hw, SimulationConfig(mode="vllm_coupled", n_prefill=5, n_decode=5, seed=42))
        res_chunked = run_cluster_simulation(reqs_e2e, hw, SimulationConfig(mode="vllm_chunked", n_prefill=5, n_decode=5, seed=42))
        res_disagg = run_cluster_simulation(reqs_e2e, hw, SimulationConfig(mode="mooncake_disagg", n_prefill=5, n_decode=5, scheduler="kvcache_centric", seed=42))
        assert res_coupled["tbt_slo_pct"] < res_chunked["tbt_slo_pct"] < res_disagg["tbt_slo_pct"]


# ---------------------------------------------------------------------------
# 5. Strict Wave 1 Tier-2 Experiments (`--fast`) Verification Tests
# ---------------------------------------------------------------------------

class TestExperimentsFastStrictInvariants:
    def test_e4_e5_e6_e7_ablations_stats_and_comparison_invariants(self, e2e_fast_bundle: dict[str, Any]) -> None:
        res_dir: Path = e2e_fast_bundle["results_dir"]
        for fn in [
            "gpu_profile.json", "exp_e4_cache.json", "exp_e5_scheduling.json",
            "exp_e6_e2e.json", "exp_e7_early_rejection.json", "exp_ablations.json",
            "comparison_vs_paper.json", "summary_all.json",
        ]:
            p = res_dir / fn
            assert p.exists() and p.stat().st_size > 100, f"Missing/tiny output file: {fn}"

        # ---- E4: Exact 5859 (3M-token) capacity + prefix-tree validity ----
        e4 = json.loads((res_dir / "exp_e4_cache.json").read_text(encoding="utf-8"))
        assert 5859 in e4["capacities_blocks"], "Missing exact 5859-block (3M-token) capacity in E4"
        assert e4["table1_alignment"].get("length_aware_prefix_tree_valid") is True
        assert e4["traces"]["toolagent"]["global"]["lru"][0]["prefix_hit_rate"] > e4["traces"]["toolagent"]["local"]["lru_8nodes"][0]["prefix_hit_rate"]

        # ---- E5: Strict rank ordering + congested Proposal C + paired_requests Wilcoxon p < 0.05 ----
        e5 = json.loads((res_dir / "exp_e5_scheduling.json").read_text(encoding="utf-8"))
        e5_ref = e5["profiles"]["fast25_reference"]["traces"]["toolagent"]
        pols5 = e5_ref["policies"]
        assert (
            pols5["kvcache_centric"]["ttft_mean_s"]["mean"]
            < pols5["cache_aware"]["ttft_mean_s"]["mean"]
            < pols5["load_balancing"]["ttft_mean_s"]["mean"]
            < pols5["random"]["ttft_mean_s"]["mean"]
        )
        sig_kvc_rand = e5_ref["significance"]["kvcache_centric_vs_random"]
        assert sig_kvc_rand.get("test_unit") == "paired_requests"
        assert float(sig_kvc_rand["wilcoxon_p"]) < 0.05
        assert pols5["kvcache_centric"]["ttft_mean_s"].get("ci_method") == "block_bootstrap_60s"

        # Proposal C beats fixed kvcache_centric under congested_pcie regime (S-C3)
        assert "congested_pcie" in e5["profiles"], "Missing congested_pcie Proposal C regime in E5"
        e5_cong = e5["profiles"]["congested_pcie"]["traces"]["toolagent"]
        assert e5_cong["policies"]["kvcache_adaptive"]["ttft_mean_s"]["mean"] < e5_cong["policies"]["kvcache_centric"]["ttft_mean_s"]["mean"]
        assert float(e5_cong["significance"]["kvcache_adaptive_vs_kvcache_centric"]["wilcoxon_p"]) < 0.05

        # ---- E6: Strict vLLM-Coupled < vLLM-Chunked < Mooncake TBT SLO & Goodput (S-C2, S2-C1) ----
        e6 = json.loads((res_dir / "exp_e6_e2e.json").read_text(encoding="utf-8"))
        for wkey in ("arxiv", "leval"):
            wdata = e6["e6a_public"][wkey]
            assert 0.0 < wdata["mooncake_best_gain_vs_vllm_pct"] < 1500.0, f"Unrealistic E6a {wkey} gain: {wdata}"
            sys_map = wdata["systems"]
            for sname, sdata in sys_map.items():
                grid_max = max(float(pt["rps"]) for pt in sdata["points"])
                assert float(sdata["max_slo_rps"]) < grid_max - 1e-6, (
                    f"S2-C1 clipping on E6a {wkey}/{sname}: max_slo_rps={sdata['max_slo_rps']} == grid_max={grid_max}"
                )
            mc_best = max(float(sys_map["mooncake_3p1d"]["max_slo_rps"]), float(sys_map["mooncake_2p2d"]["max_slo_rps"]))
            chk_rps = float(sys_map["vllm_chunked"]["max_slo_rps"])
            assert chk_rps <= mc_best * 1.35, (
                f"S2-C1 unrealistic free-parallelism chunked prefill on E6a {wkey}: chunked={chk_rps} vs mc={mc_best}"
            )
        assert e6["e6a_public"]["arxiv"]["mooncake_3p1d_gain_vs_vllm_pct"] > 0.0

        assert 20.0 < e6["e6b_long_context"]["gain_max_pct"] < 1500.0
        for plen_lbl, lc_data in e6["e6b_long_context"]["lengths"].items():
            assert 0.0 < float(lc_data["mooncake_best_gain_vs_vllm_pct"]) < 1500.0, f"Unrealistic E6b {plen_lbl} gain"
            sys_map = lc_data["systems"]
            for sname, sdata in sys_map.items():
                grid_max = max(float(pt["rps"]) for pt in sdata["points"])
                assert float(sdata["max_slo_rps"]) < grid_max - 1e-6, (
                    f"S2-C1 clipping on E6b {plen_lbl}/{sname}: max_slo_rps={sdata['max_slo_rps']} == grid_max={grid_max}"
                )
            mc_best = max(float(sys_map["mooncake_3p1d"]["max_slo_rps"]), float(sys_map["mooncake_2p2d"]["max_slo_rps"]))
            chk_rps = float(sys_map["vllm_chunked"]["max_slo_rps"])
            assert chk_rps <= mc_best * 1.35, (
                f"S2-C1 unrealistic free-parallelism chunked prefill on E6b {plen_lbl}: chunked={chk_rps} vs mc={mc_best}"
            )

        for prof_k in ("fast25_reference", "gpu_calibrated"):
            e6c = e6["e6c_real_trace"][prof_k]["toolagent"]
            sys_c = e6c["systems"]
            tbt_cpl = sys_c["vllm_coupled_20m"]["tbt_slo_pct"]["mean"]
            tbt_chk = sys_c["vllm_chunked_20m"]["tbt_slo_pct"]["mean"]
            tbt_mc = sys_c["mooncake_10p10d"]["tbt_slo_pct"]["mean"]
            assert tbt_cpl < tbt_chk < tbt_mc, (
                f"S-C2 violated on {prof_k}: coupled={tbt_cpl}, chunked={tbt_chk}, mooncake={tbt_mc}"
            )
            assert sys_c["vllm_coupled_20m"]["goodput_rps"]["mean"] < sys_c["vllm_chunked_20m"]["goodput_rps"]["mean"] < sys_c["mooncake_10p10d"]["goodput_rps"]["mean"]
            sig6 = e6c["significance_mc_vs_vllm"]
            assert sig6.get("test_unit") in {"mcnemar_paired_requests", "paired_requests"}
            p6 = sig6.get("mcnemar_p", sig6.get("wilcoxon_p"))
            assert p6 is not None and float(p6) < 0.05

        # ---- E7: Strict Predictive ER invariants (S-C1) ----
        e7 = json.loads((res_dir / "exp_e7_early_rejection.json").read_text(encoding="utf-8"))
        ov2 = e7["profiles"]["fast25_reference"]["2.0x"]
        p7 = ov2["policies"]
        rej_none = p7["none"]["n_rejected"]["mean"]
        rej_naive = p7["naive_er"]["n_rejected"]["mean"]
        rej_pred = p7["predictive_er"]["n_rejected"]["mean"]
        assert rej_pred < rej_none and rej_pred < rej_naive, f"E7 rej invariant failed: none={rej_none}, naive={rej_naive}, pred={rej_pred}"

        gp_none = p7["none"]["goodput_rps"]["mean"]
        gp_naive = p7["naive_er"]["goodput_rps"]["mean"]
        gp_pred = p7["predictive_er"]["goodput_rps"]["mean"]
        assert gp_pred > gp_none and gp_pred > gp_naive, f"E7 goodput invariant failed: none={gp_none}, naive={gp_naive}, pred={gp_pred}"

        assert p7["predictive_er"]["wasted_prefill_gpu_s"]["mean"] < p7["none"]["wasted_prefill_gpu_s"]["mean"]
        assert p7["predictive_er"]["pd_imbalance_std"] < p7["naive_er"]["pd_imbalance_std"]
        assert "window_s" in p7["predictive_er"]["timeseries_20min"]

        # ---- Ablations: Amdahl bound, extended BW knee, theta & ER sweeps, Peak/MFU-45% thresholds ----
        abl = json.loads((res_dir / "exp_ablations.json").read_text(encoding="utf-8"))
        for row in abl["layerwise_vs_serialized"]:
            n_l = int(row.get("num_layers", 28 if row["profile"] == "gpu_calibrated" else 80))
            assert float(row["overhead_reduction_x"]) <= n_l + 1e-6, f"Amdahl violated: {row}"

        for bw_prof in ("fast25_reference", "gpu_calibrated"):
            bw_rows = abl["bandwidth_sweep"][bw_prof]
            assert bw_rows[0]["bw_gbps"] <= 1.0 and bw_rows[-1]["bw_gbps"] >= 190.0
            by_bw = {float(r["bw_gbps"]): r for r in bw_rows}
            gp_12_5 = float(by_bw[12.5]["goodput_rps"])
            gp_190 = float(by_bw[190.0]["goodput_rps"])
            assert gp_190 >= gp_12_5 * 0.95, (
                f"S2-C2 decode collapse on {bw_prof} bandwidth sweep: gp(190)={gp_190} < 0.95*gp(12.5)={gp_12_5*0.95:.4f}"
            )
        bw_ref = abl["bandwidth_sweep"]["fast25_reference"]
        assert bw_ref[-1]["goodput_rps"] > bw_ref[0]["goodput_rps"] * 2.0, "Extended BW sweep must show clear Eq. (3) goodput knee"
        assert "theta_sensitivity_sweep" in abl and len(abl["theta_sensitivity_sweep"]) >= 4
        assert "er_guard_sensitivity_sweep" in abl and len(abl["er_guard_sensitivity_sweep"]) >= 3
        assert "live_measured_gpu" in abl["reuse_bw_thresholds"]
        assert "b_min_peak_gbps" in abl["reuse_bw_thresholds"]["live_measured_gpu"]
        assert "b_min_mfu45_gbps" in abl["reuse_bw_thresholds"]["live_measured_gpu"]

        # ---- Comparison matrix: 100% directional match & zero schema leaks ----
        cmp = json.loads((res_dir / "comparison_vs_paper.json").read_text(encoding="utf-8"))
        assert cmp["all_directional_matches"] is True
        by_id = {r["exp_id"]: r for r in cmp["rows"]}
        assert "None" not in str(by_id["E2"]["repro_gpu_calibrated"])
        assert "N/A" not in str(by_id["E3"]["repro_gpu_calibrated"])


# ---------------------------------------------------------------------------
# 6. Strict Production Guard Test (`D-C3` / `A-C1`)
# ---------------------------------------------------------------------------

class TestReportStrictGuard:
    def test_strict_mode_rejects_dry_run_and_fast_mode_results(self, e2e_fast_bundle: dict[str, Any]) -> None:
        """D-C3 / A-C1: load_real_results(..., strict=True) MUST hard-fail on dry_run=True or fast_mode=True."""
        assert REPORT_BUILDER_PATH.exists(), f"Missing report builder: {REPORT_BUILDER_PATH}"
        report_dir = str(REPORT_BUILDER_PATH.parent)
        if report_dir not in sys.path:
            sys.path.insert(0, report_dir)
        spec = importlib.util.spec_from_file_location("build_imrad_report_mod", REPORT_BUILDER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # The e2e_fast_bundle has BOTH dry_run=True AND fast_mode=True -> MUST raise ValueError!
        with pytest.raises(ValueError, match=r"dry_run|fast_mode|non-production"):
            mod.load_real_results(e2e_fast_bundle["results_dir"], strict=True)


# ---------------------------------------------------------------------------
# 7. All 9 Publication & Slide 300-DPI Figures Verification
# ---------------------------------------------------------------------------

class TestPlotFigures:
    def test_all_nine_paper_and_slide_pngs_generated_and_valid(self, e2e_fast_bundle: dict[str, Any]) -> None:
        fig_dir: Path = e2e_fast_bundle["fig_dir"]
        assert len(EXPECTED_PAPER_FIGURES) == 6
        assert len(EXPECTED_SLIDE_FIGURES) == 3
        assert len(EXPECTED_FIGURES) == 9

        for fname in EXPECTED_FIGURES:
            fpath = fig_dir / fname
            assert fpath.exists(), f"Missing generated figure: {fname}"
            raw = fpath.read_bytes()
            assert len(raw) > 25_000, f"Figure {fname} unexpectedly small ({len(raw)} bytes)"
            assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {fname}"
            width, height = struct.unpack(">II", raw[16:24])
            assert width >= 2400, f"Figure {fname} width too low for 300-DPI print/slide: {width}px"
            assert height >= 1100, f"Figure {fname} height too low for 300-DPI print/slide: {height}px"


# ---------------------------------------------------------------------------
# 8. Colab Notebook Structural, AST, Resume & Hygiene Verification
# ---------------------------------------------------------------------------

class TestColabNotebook:
    def test_notebook_parses_compiles_orders_drive_resume_and_has_no_personal_paths(self) -> None:
        assert NOTEBOOK_PATH.exists(), f"Notebook missing: {NOTEBOOK_PATH}"
        nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)
        assert nb.nbformat == 4

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
        assert len(code_cells) >= 5
        assert len(md_cells) >= 5

        combined_code = []
        for idx, cell in enumerate(code_cells):
            src = cell.source
            assert src.strip(), f"Empty code cell at index {idx}"
            ast.parse(src, filename=f"notebook_code_cell_{idx}.py")
            combined_code.append(src)

        full_code = "\n\n".join(combined_code)
        full_text = "\n\n".join(c.source for c in nb.cells)

        # Drive mount MUST appear BEFORE repo/data/trace lookup
        drive_pos = full_code.find("drive.mount")
        trace_lookup_pos = full_code.find("prepare_repo_dir()")
        traces_dir_pos = full_code.find("TRACES_DIR")
        assert drive_pos != -1
        assert trace_lookup_pos != -1 and drive_pos < trace_lookup_pos
        assert traces_dir_pos != -1 and drive_pos < traces_dir_pos

        # S-C12: Cell 3 supports --resume checkpointing
        assert "--resume" in full_code, "Notebook Cell 3 must pass --resume to experiments.py"

        # Zero hardcoded personal/local paths or emails
        forbidden_patterns = [
            r"[A-Za-z]:\\",
            r"C:/Users/",
            r"E:/2026/",
            r"/Users/[A-Za-z0-9_]+/",
            r"\\Users\\ACER",
            r"OneDrive",
            r"@gmail\.com",
        ]
        for pat in forbidden_patterns:
            match = re.search(pat, full_text, flags=re.IGNORECASE)
            assert match is None, f"Forbidden personal path/info matched `{pat}`: {match.group(0)}"
