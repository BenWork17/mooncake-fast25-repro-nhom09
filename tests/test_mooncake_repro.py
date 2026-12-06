"""Comprehensive verification & regression test suite for Mooncake (USENIX FAST '25) reproduction.

Covers:
  1. Official FAST '25 trace loader (`trace_loader.py`) on real `data/traces/*.jsonl`
  2. Analytical equations & corrected Eq. (3) B/G thresholds (`paper_benchmarks.py`)
  3. GPU profiler `--dry-run` schema & physical consistency (`gpu_profiler.py`)
  4. Simulator cache policies, causal ordering & directional guarantees (`simulator.py`)
  5. Tier-2 experiments `--fast` end-to-end execution, CIs, Wilcoxon p-values & comparison (`experiments.py`)
  6. Publication figure generator producing all 6 valid 300-DPI PNGs (`plot_figures.py`)
  7. Portable Colab notebook parsing, AST compilation, Drive-mount ordering & path hygiene
"""

from __future__ import annotations

import ast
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
    ttft_cost_estimate_s,
)
from src.mooncake_repro.plot_figures import EXPECTED_FIGURES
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


# ---------------------------------------------------------------------------
# Shared Module-Scoped End-to-End Smoke Fixture (Isolated in tmp_path)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def e2e_fast_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run Tier-1 --dry-run -> Tier-2 --fast -> plot_figures into an isolated temp dir."""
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

    # 3. Publication Figures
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

        # Causal non-decreasing arrival timestamps and positive lengths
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
        arxiv_s = trace_summary(arxiv)
        assert len(arxiv) >= 12
        assert arxiv_s["inf_cache_prefix_hit_rate"] == pytest.approx(0.0, abs=1e-6)

        leval = build_leval_like_trace(rps=1.0, duration_s=80.0, seed=42)
        leval_s = trace_summary(leval)
        assert leval_s["input_mean"] > 12000
        assert leval_s["inf_cache_prefix_hit_rate"] > 0.60

        lc32 = build_long_context_trace(prompt_len=32768, rps=0.5, duration_s=60.0, seed=42)
        assert all(r.input_length == 32768 for r in lc32)
        assert all(r.output_length == 512 for r in lc32)
        assert trace_summary(lc32)["inf_cache_prefix_hit_rate"] > 0.30


# ---------------------------------------------------------------------------
# 2. Paper Benchmarks & Core Analytical Equations Tests
# ---------------------------------------------------------------------------

class TestPaperBenchmarks:
    def test_corrected_eq3_reuse_thresholds_fast25(self) -> None:
        """Verify corrected Eq. (3) reproduces exact FAST '25 B/G thresholds:
        ~5.86 GB/s on 8xA800 (2496 TFLOPS) and ~18.57 GB/s on 8xH800 (7912 TFLOPS) at p=8192.
        """
        llama = MODEL_SPECS["llama3_70b"]
        b_a800 = min_reuse_bandwidth_gbps(
            prefix_len=8192,
            hidden_size=llama.hidden_size,
            gqa_ratio=llama.gqa_ratio,
            compute_tflops=2496.0,
            dtype_bytes=2,
        )
        b_h800 = min_reuse_bandwidth_gbps(
            prefix_len=8192,
            hidden_size=llama.hidden_size,
            gqa_ratio=llama.gqa_ratio,
            compute_tflops=7912.0,
            dtype_bytes=2,
        )
        assert b_a800 == pytest.approx(5.86, abs=0.05)
        assert b_h800 == pytest.approx(18.57, abs=0.05)

        # Cross-check exact ratio against explicit S_KV(p) / F(p)
        ratio = reuse_bw_to_compute_ratio(8192, llama.hidden_size, llama.gqa_ratio, dtype_bytes=2)
        skv_p = llama.kv_bytes_per_token * 8192
        f_p = prefill_flops(llama.num_layers, llama.hidden_size, 8192)
        assert ratio == pytest.approx(skv_p / f_p, rel=1e-9)

        all_thresh = compute_all_reuse_thresholds(prefix_len=8192)
        assert all_thresh["llama3_70b_8xA800_peak"]["min_bw_gbps"] == pytest.approx(5.86, abs=0.05)
        assert all_thresh["llama3_70b_8xH800_peak"]["min_bw_gbps"] == pytest.approx(18.57, abs=0.05)
        assert all_thresh["qwen25_7b_1xH100_mfu45"]["headroom_x"] > 10.0

    def test_equations_1_to_8_and_benchmark_catalog(self) -> None:
        # Eq. (1): KVCache sizes
        assert kv_bytes_per_token(80, 8192, 8.0, 2) == pytest.approx(320 * 1024)
        assert kv_bytes_per_token(28, 3584, 7.0, 2) == pytest.approx(56 * 1024)
        assert kv_bytes_per_block(28, 3584, 7.0, block_size=512, dtype_bytes=2) == pytest.approx(28 * 1024 * 1024)

        # Eq. (2): Prefill latency monotonic in n and decreasing in prefix p
        t_cold = empirical_prefill_ms(8192, 0, alpha=1e-6, beta=0.05, gamma=5.0)
        t_half = empirical_prefill_ms(8192, 4096, alpha=1e-6, beta=0.05, gamma=5.0)
        assert t_cold > t_half > 0

        # Eq. (4): Layer-wise overlap saves latency over serialized
        t_ser = layerwise_latency_ms(500.0, 300.0, pipe_overhead_ms=10.0, layerwise=False)
        t_lay = layerwise_latency_ms(500.0, 300.0, pipe_overhead_ms=10.0, layerwise=True)
        assert t_ser == pytest.approx(800.0)
        assert t_lay == pytest.approx(510.0)
        assert t_lay < t_ser

        # Eq. (5): TTFT & migration criterion (fixed & adaptive Proposal C)
        assert ttft_cost_estimate_s(1.0, 2.0, 0.5, migrate=True) == pytest.approx(3.5)
        assert should_migrate_hotspot(best_remote_prefix=12, local_prefix=4, threshold=2.0) is True
        assert should_migrate_hotspot(best_remote_prefix=12, local_prefix=4, threshold=2.0, congestion_ratio=1.0, adaptive_gain=2.0) is False

        # Eq. (6)-(8)
        assert decode_vram_ok([10.0, 20.0], 5.0, 40.0) is True
        assert decode_vram_ok([10.0, 20.0], 15.0, 40.0) is False
        assert predictive_er_should_reject(0.12, 0.10) is True
        assert predictive_er_should_reject(0.08, 0.10) is False

        gp = compute_strict_goodput([5.0, 12.0, 40.0], [0.05, 0.15, 0.04], ttft_slo_s=30.0, tbt_slo_s=0.10, window_s=10.0)
        assert gp["n_slo_met"] == 1
        assert gp["goodput_rps"] == pytest.approx(0.1)
        assert compute_prefix_hit_ratio(500, 1000) == pytest.approx(0.5)

        # Paper reference constants integrity
        for key in [
            "fig2_pd_asymmetry",
            "table1_cache_eviction",
            "fig7_layerwise_overlap",
            "fig8_prefill_scheduling",
            "fig11_public_e2e",
            "fig12_long_context",
            "fig13_real_workload",
            "table3_overload_er",
        ]:
            assert key in ORIGINAL_BENCHMARKS
        assert ORIGINAL_BENCHMARKS["table3_overload_er"]["baseline_rejected"] == 4183
        assert ORIGINAL_BENCHMARKS["table3_overload_er"]["prediction_er_rejected"] == 3589


# ---------------------------------------------------------------------------
# 3. GPU Profiler (`--dry-run`) Schema & Calibration Integration Tests
# ---------------------------------------------------------------------------

class TestGPUProfilerDryRun:
    def test_dry_run_schema_and_physical_consistency(self, e2e_fast_bundle: dict[str, Any]) -> None:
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

        fp = prof["fitted_params"]
        required_fp = [
            "prefill_alpha",
            "prefill_beta",
            "prefill_gamma",
            "prefill_r2",
            "prefill_mape_pct",
            "decode_d0_ms",
            "decode_db_ms",
            "decode_dbl_ms",
            "decode_r2",
            "kv_bytes_per_token",
            "h2d_pinned_gbps",
            "d2h_pinned_gbps",
            "h2d_pageable_gbps",
            "d2h_pageable_gbps",
            "layer_overlap_overhead_ms",
            "calibration_mape_pct",
            "calibration_r2",
        ]
        for k in required_fp:
            assert k in fp, f"Missing fitted_params key: {k}"
            assert math.isfinite(float(fp[k])), f"Non-finite fitted_params[{k}]"

        assert fp["prefill_r2"] > 0.95
        assert fp["decode_r2"] > 0.95
        assert fp["calibration_r2"] > 0.95
        assert fp["calibration_mape_pct"] < 10.0
        assert fp["h2d_pinned_gbps"] > fp["h2d_pageable_gbps"]
        assert fp["d2h_pinned_gbps"] > fp["d2h_pageable_gbps"]
        assert fp["kv_bytes_per_token"] == 57344

        # Layer-wise overlap beats serialized storage
        lw_recs = prof["e2_layerwise"]["records"]
        assert len(lw_recs) >= 3
        assert lw_recs[-1]["layerwise_overhead_ms"] < lw_recs[-1]["serialized_overhead_ms"]

        # Physical coupled prefill causes dramatic P99 TBT spike vs disaggregated
        modes = prof["e3_interference"]["modes"]
        assert modes["coupled_prefill_8192"]["p99_ms"] > modes["disaggregated"]["p99_ms"] * 5.0

        # Calibration replay records exist
        assert len(prof["e3_calibration_replay"]["records"]) == 100

    def test_hardware_profile_from_gpu_profile_respects_gpu_vram_gb(
        self, e2e_fast_bundle: dict[str, Any], tmp_path: Path
    ) -> None:
        hw = HardwareProfile.from_gpu_profile(e2e_fast_bundle["gpu_profile_path"])
        assert hw.kv_bytes_per_token == pytest.approx(57344.0)
        assert hw.transfer_bw_gbps > 15.0

        # Regression test: 80 GB H100 metadata["gpu_vram_gb"] must NOT silently fall back to 40 GB
        h100_prof = json.loads(e2e_fast_bundle["gpu_profile_path"].read_text(encoding="utf-8"))
        h100_prof["metadata"]["gpu_name"] = "NVIDIA H100 80GB HBM3"
        h100_prof["metadata"]["gpu_vram_gb"] = 80.0
        h100_path = tmp_path / "h100_profile.json"
        h100_path.write_text(json.dumps(h100_prof), encoding="utf-8")

        hw_h100 = HardwareProfile.from_gpu_profile(h100_path)
        assert hw_h100.node_vram_kv_gb > 55.0, (
            f"Expected >55 GB usable KV VRAM on 80 GB H100, got {hw_h100.node_vram_kv_gb} GB "
            "(check metadata['gpu_vram_gb'] key handling in HardwareProfile.from_gpu_profile)"
        )


# ---------------------------------------------------------------------------
# 4. Simulator Unit, Causal & Directional Guarantees Tests
# ---------------------------------------------------------------------------

class TestSimulator:
    def test_block_cache_policies_and_global_beats_local(self) -> None:
        # Basic capacity bound across LRU, LFU, LengthAwareCache
        for pol in ["lru", "lfu", "length_aware"]:
            cache = PrefixBlockCache(capacity=4, policy=pol)
            for i in range(10):
                cache.access_and_insert([i, i + 100])
                assert len(cache) <= 4
            assert cache.evictions > 0

        # Global shared KVCache pool must strictly outperform 8-node local cache on conversation trace
        conv_reqs = load_trace("conversation", data_dir=TRACES_DIR, max_requests=2500)
        g_res = evaluate_cache_policy(conv_reqs, capacity_blocks=30000, policy="lru", scope="global")
        l_res = evaluate_cache_policy(conv_reqs, capacity_blocks=30000, policy="lru", scope="local", n_nodes=8)
        assert g_res["block_hit_rate"] > l_res["block_hit_rate"] + 0.10

    def test_causal_ordering_and_determinism(self) -> None:
        hw = HardwareProfile.fast25_reference("a800")
        reqs = load_trace("toolagent", data_dir=TRACES_DIR, max_requests=400)
        cfg = SimulationConfig(mode="mooncake_disagg", n_prefill=4, n_decode=4, scheduler="kvcache_centric", seed=42)

        r1 = run_cluster_simulation(reqs, hw, cfg)
        r2 = run_cluster_simulation(reqs, hw, cfg)

        assert r1 == r2  # Deterministic replay for fixed seed
        assert r1["n_total"] == len(reqs)
        assert r1["n_completed"] + r1["n_rejected"] == r1["n_total"]
        assert r1["ttft_stats"]["mean"] > 0.0
        assert r1["tbt_stats"]["mean"] > 0.0
        assert r1["ttft_stats"]["p99"] >= r1["ttft_stats"]["p90"] >= r1["ttft_stats"]["p50"] > 0.0

        # Valid non-decreasing CDFs
        for cdf_key in ("ttft_cdf", "tbt_cdf"):
            xs = r1[cdf_key]["x"]
            ps = r1[cdf_key]["cdf"]
            assert len(xs) == len(ps) > 10
            assert all(xs[i] >= xs[i - 1] for i in range(1, len(xs)))
            assert all(ps[i] >= ps[i - 1] for i in range(1, len(ps)))
            assert 0.0 < ps[0] <= ps[-1] <= 1.0

    def test_directional_behaviors_scheduling_disagg_layerwise(self) -> None:
        hw = HardwareProfile.fast25_reference("a800")

        # 1. Layer-wise prefill I/O <= Serialized prefill I/O
        t_lay = hw.prefill_with_kv_io_s(32768, 0, layerwise=True, store_kv=True)
        t_ser = hw.prefill_with_kv_io_s(32768, 0, layerwise=False, store_kv=True)
        assert t_lay < t_ser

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

        # 3. Disaggregated Mooncake P99 TBT < Coupled vLLM P99 TBT
        reqs_e2e = load_trace("toolagent", data_dir=TRACES_DIR, load_scale=1.2, max_requests=500)
        res_coupled = run_cluster_simulation(
            reqs_e2e, hw, SimulationConfig(mode="vllm_coupled", n_prefill=4, n_decode=4, seed=42)
        )
        res_disagg = run_cluster_simulation(
            reqs_e2e, hw, SimulationConfig(mode="mooncake_disagg", n_prefill=4, n_decode=4, scheduler="kvcache_centric", seed=42)
        )
        assert res_disagg["tbt_stats"]["p99"] < res_coupled["tbt_stats"]["p99"]
        assert res_disagg["tbt_slo_pct"] >= res_coupled["tbt_slo_pct"]


# ---------------------------------------------------------------------------
# 5. End-to-End Tier-2 Experiments (`--fast`) Verification Tests
# ---------------------------------------------------------------------------

class TestExperimentsFast:
    def test_all_expected_outputs_exist_and_are_valid(self, e2e_fast_bundle: dict[str, Any]) -> None:
        res_dir: Path = e2e_fast_bundle["results_dir"]
        expected_jsons = [
            "gpu_profile.json",
            "exp_e4_cache.json",
            "exp_e5_scheduling.json",
            "exp_e6_e2e.json",
            "exp_e7_early_rejection.json",
            "exp_ablations.json",
            "comparison_vs_paper.json",
            "summary_all.json",
        ]
        for fn in expected_jsons:
            p = res_dir / fn
            assert p.exists(), f"Missing output file: {fn}"
            assert p.stat().st_size > 100, f"Output file too small: {fn}"
            json.loads(p.read_text(encoding="utf-8"))

        # Validate E4 directional behavior (Global > Local)
        e4 = json.loads((res_dir / "exp_e4_cache.json").read_text(encoding="utf-8"))
        ta_g = e4["traces"]["toolagent"]["global"]["lru"][0]["block_hit_rate"]
        ta_l = e4["traces"]["toolagent"]["local"]["lru_8nodes"][0]["block_hit_rate"]
        assert ta_g > ta_l

        # Validate E5 directional behavior, CIs & Wilcoxon p-values
        e5 = json.loads((res_dir / "exp_e5_scheduling.json").read_text(encoding="utf-8"))
        e5_ta = e5["profiles"]["fast25_reference"]["traces"]["toolagent"]
        assert e5_ta["policies"]["kvcache_centric"]["ttft_mean_s"]["mean"] < e5_ta["policies"]["random"]["ttft_mean_s"]["mean"]
        assert e5_ta["policies"]["kvcache_centric"]["ttft_mean_s"]["ci95"] >= 0.0
        p_val = e5_ta["significance"]["kvcache_centric_vs_random"]["wilcoxon_p"]
        assert p_val is not None and 0.0 <= float(p_val) <= 1.0

        # Validate E6 directional behavior (E6a ArXiv + L-Eval, E6b long-context, E6c real trace)
        e6 = json.loads((res_dir / "exp_e6_e2e.json").read_text(encoding="utf-8"))
        assert e6["e6a_public"]["arxiv"]["mooncake_3p1d_gain_vs_vllm_pct"] > 0.0
        assert e6["e6a_public"]["leval"]["mooncake_best_gain_vs_vllm_pct"] > 0.0
        assert e6["e6b_long_context"]["gain_max_pct"] > 20.0
        e6c_ta = e6["e6c_real_trace"]["fast25_reference"]["toolagent"]
        assert e6c_ta["goodput_gain_vs_vllm_pct"] > 0.0
        assert e6c_ta["systems"]["mooncake_10p10d"]["tbt_slo_pct"]["mean"] > e6c_ta["systems"]["vllm_coupled_20m"]["tbt_slo_pct"]["mean"]

        # Validate E7 overload directional behavior (Predictive ER saves wasted prefill & dampens oscillation)
        e7 = json.loads((res_dir / "exp_e7_early_rejection.json").read_text(encoding="utf-8"))
        ov2 = e7["profiles"]["fast25_reference"]["2.0x"]
        pols = ov2["policies"]
        assert pols["predictive_er"]["wasted_prefill_gpu_s"]["mean"] < pols["none"]["wasted_prefill_gpu_s"]["mean"]
        assert pols["predictive_er"]["pd_imbalance_std"] <= pols["naive_er"]["pd_imbalance_std"]
        assert len(pols["predictive_er"]["timeseries_20min"]["time_s"]) > 5

        # Validate comparison_vs_paper.json has all directional matches and zero N/A or None schema leaks
        cmp = json.loads((res_dir / "comparison_vs_paper.json").read_text(encoding="utf-8"))
        assert cmp["all_directional_matches"] is True
        by_id = {r["exp_id"]: r for r in cmp["rows"]}
        assert "None" not in str(by_id["E2"]["repro_gpu_calibrated"]), f"Schema leak in E2 row: {by_id['E2']}"
        assert "N/A" not in str(by_id["E3"]["repro_gpu_calibrated"]), f"Schema leak in E3 row: {by_id['E3']}"


# ---------------------------------------------------------------------------
# 6. Publication Figures Tests
# ---------------------------------------------------------------------------

class TestPlotFigures:
    def test_all_six_publication_pngs_generated_and_valid(self, e2e_fast_bundle: dict[str, Any]) -> None:
        fig_dir: Path = e2e_fast_bundle["fig_dir"]
        for fname in EXPECTED_FIGURES:
            fpath = fig_dir / fname
            assert fpath.exists(), f"Missing generated figure: {fname}"
            raw = fpath.read_bytes()
            assert len(raw) > 25_000, f"Figure {fname} unexpectedly small ({len(raw)} bytes)"
            # Verify valid PNG signature and IHDR 300-DPI width/height
            assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {fname}"
            width, height = struct.unpack(">II", raw[16:24])
            assert width >= 1800, f"Figure {fname} width too low for 300-DPI publication: {width}px"
            assert height >= 900, f"Figure {fname} height too low for 300-DPI publication: {height}px"


# ---------------------------------------------------------------------------
# 7. Colab Notebook Structural, AST & Hygiene Verification
# ---------------------------------------------------------------------------

class TestColabNotebook:
    def test_notebook_parses_compiles_orders_drive_and_has_no_personal_paths(self) -> None:
        assert NOTEBOOK_PATH.exists(), f"Notebook missing: {NOTEBOOK_PATH}"
        nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)
        assert nb.nbformat == 4

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
        assert len(code_cells) >= 5
        assert len(md_cells) >= 5

        # Compile EVERY code cell cleanly with ast.parse (zero syntax errors or raw IPython magics)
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
        assert drive_pos != -1, "Notebook must contain Google Drive mount support (drive.mount)"
        assert trace_lookup_pos != -1 and drive_pos < trace_lookup_pos, (
            "drive.mount must occur BEFORE prepare_repo_dir() lookup"
        )
        assert traces_dir_pos != -1 and drive_pos < traces_dir_pos, (
            "drive.mount must occur BEFORE TRACES_DIR data lookup"
        )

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
