"""Original Mooncake paper benchmarks and core analytical equations.

Encodes exact numerical benchmarks extracted from:
- Preprint: R. Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture
  for LLM Serving", arXiv:2407.00079v5 (2024), 23 pp.
- Camera-Ready: R. Qin et al., "Mooncake: Trading More Storage for Less Computation
  — A KVCache-centric Architecture for Serving LLM Chatbot", USENIX FAST '25
  Best Paper Award (pp. 155-170); ACM TOS DOI: 10.1145/3773772.

Also implements the 8 core IMRaD Methods equations, including the corrected
bandwidth-to-compute reuse threshold (Eq. 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Exact Model & Hardware Reference Specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelArchSpec:
    """Transformer architecture specification for KVCache and FLOP calculations."""

    name: str
    num_layers: int          # L
    hidden_size: int         # d
    num_q_heads: int         # H_q
    num_kv_heads: int        # H_kv
    dtype_bytes: int = 2     # s (2 bytes for FP16/BF16)
    flops_a: float = 4.0     # Attention quadratic FLOP coefficient
    flops_b: float = 22.0    # MLP + projection linear FLOP coefficient

    @property
    def gqa_ratio(self) -> float:
        return self.num_q_heads / self.num_kv_heads

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_q_heads

    @property
    def kv_bytes_per_token(self) -> float:
        return kv_bytes_per_token(
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            gqa_ratio=self.gqa_ratio,
            dtype_bytes=self.dtype_bytes,
        )


MODEL_SPECS: dict[str, ModelArchSpec] = {
    "llama3_70b": ModelArchSpec(
        name="LLaMA3-70B (FAST '25 dummy)",
        num_layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        dtype_bytes=2,
    ),
    "llama2_70b": ModelArchSpec(
        name="LLaMA2-70B (arXiv v5 dummy)",
        num_layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        dtype_bytes=2,
    ),
    "qwen25_7b": ModelArchSpec(
        name="Qwen/Qwen2.5-7B-Instruct",
        num_layers=28,
        hidden_size=3584,
        num_q_heads=28,
        num_kv_heads=4,
        dtype_bytes=2,
    ),
    "qwen25_3b": ModelArchSpec(
        name="Qwen/Qwen2.5-3B-Instruct",
        num_layers=36,
        hidden_size=2048,
        num_q_heads=16,
        num_kv_heads=2,
        dtype_bytes=2,
    ),
}


# ---------------------------------------------------------------------------
# Original Paper Benchmarks (arXiv:2407.00079v5 + USENIX FAST '25)
# ---------------------------------------------------------------------------

ORIGINAL_BENCHMARKS: dict[str, Any] = {
    "meta": {
        "arxiv_id": "arXiv:2407.00079v5",
        "arxiv_title": "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving",
        "fast25_title": (
            "Mooncake: Trading More Storage for Less Computation — "
            "A KVCache-centric Architecture for Serving LLM Chatbot"
        ),
        "venue": "USENIX FAST '25 (Best Paper Award, pp. 155-170)",
        "journal_doi": "10.1145/3773772",
        "authors": [
            "Ruoyu Qin",
            "Zheming Li",
            "Weiran He",
            "Mingxing Zhang",
            "Yongwei Wu",
            "Weimin Zheng",
            "Xinran Xu",
        ],
        "arxiv_hardware": "8x NVIDIA A800-SXM4-80GB per node + up to 800 Gbps RDMA",
        "fast25_hardware": "8x A800 / 8x H800 nodes + 4x200G / 8x400G RDMA Transfer Engine (87-190 GB/s)",
        "arxiv_block_size_tokens": 512,
        "fast25_block_size_tokens": 256,
        "fast25_kv_per_token_kb": 320.0,
    },
    # §2, Fig 2 (arXiv:2407.00079v5, p. 4) — digitized from vector figure
    "fig2_pd_asymmetry": {
        "source": "arXiv:2407.00079v5 §2, Fig. 2 (p. 4)",
        "model": "Dummy LLaMA2-70B",
        "prefill_seq_lens": [
            8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536,
            73728, 81920, 90112, 98304, 106496, 114688, 122880, 131072,
        ],
        "prefill_norm_latency": [
            0.04, 0.07, 0.11, 0.16, 0.21, 0.27, 0.32, 0.38,
            0.44, 0.51, 0.58, 0.65, 0.73, 0.82, 0.91, 1.00,
        ],
        "prefill_norm_throughput": [
            1.00, 0.94, 0.89, 0.85, 0.81, 0.78, 0.75, 0.72,
            0.69, 0.66, 0.64, 0.62, 0.60, 0.58, 0.56, 0.54,
        ],
        "decode_batch_sizes": list(range(1, 17)),
        "decode_context_len": 8192,
        "decode_norm_latency": [
            0.80, 0.80, 0.80, 0.82, 0.83, 0.84, 0.86, 0.87,
            0.89, 0.91, 0.93, 0.94, 0.96, 1.00, 0.99, 1.00,
        ],
        "decode_norm_throughput": [
            0.08, 0.16, 0.24, 0.31, 0.38, 0.45, 0.51, 0.57,
            0.63, 0.68, 0.73, 0.79, 0.84, 0.88, 0.94, 1.00,
        ],
    },
    # §4, Table 1 (arXiv:2407.00079v5, p. 8) + FAST '25 local-vs-global trace stats
    "table1_cache_eviction": {
        "source": "arXiv:2407.00079v5 §4.2, Table 1 (p. 8)",
        "trace": "toolagent_trace.jsonl (23,608 requests, 1h, B=512)",
        "capacities_blocks": ["inf", 100000, 50000, 30000, 10000, 1000],
        "hit_rates": {
            "lru": [0.55, 0.55, 0.55, 0.54, 0.46, 0.34],
            "lfu": [0.55, 0.55, 0.55, 0.50, 0.40, 0.34],
            "length_aware": [0.55, 0.54, 0.53, 0.50, 0.40, 0.34],
        },
        "fast25_local_vs_global_3m_tokens": {
            "source": "USENIX FAST '25 §2",
            "conversation": {"local": 0.10, "global_3m": 0.32, "global_30m": 0.41},
            "toolagent": {"local": 0.57, "global_3m": 0.59},
            "synthetic": {"local": 0.26, "global_3m": 0.45},
        },
    },
    # §5.2, Fig 7 (arXiv:2407.00079v5, p. 9) — exact bar readings from PDF figure
    "fig7_layerwise_overlap": {
        "source": "arXiv:2407.00079v5 §5.2, Fig. 7 (p. 9)",
        "seq_lens": [8000, 16000, 32000, 64000, 128000],
        "serialized_store_latency_s": [0.11, 0.12, 0.23, 0.42, 0.86],
        "layerwise_store_latency_s": [0.10, 0.095, 0.12, 0.10, 0.10],
        "reduction_at_128k_x": 8.6,
    },
    # §6.2, Fig 8 (arXiv:2407.00079v5, p. 11)
    "fig8_prefill_scheduling": {
        "source": "arXiv:2407.00079v5 §6.2, Fig. 8 (p. 11)",
        "cluster": "8P + 8D",
        "workload": "23,000 real-world requests",
        "ttft_slo_s": 30.0,
        "policies": {
            "kvcache_centric": {"mean_ttft_s": 6.26, "approx_upper_whisker_s": 25.0},
            "cache_aware": {"mean_ttft_s": 14.36, "approx_upper_whisker_s": 60.0},
            "load_balancing": {"mean_ttft_s": 60.41, "approx_upper_whisker_s": 220.0},
            "random": {"mean_ttft_s": 92.07, "approx_upper_whisker_s": 285.0},
        },
        "fast25_cache_lb_ttft_reduction_pct": 14.0,
    },
    # §8.1, Table 2 & Fig 11 (arXiv:2407.00079v5, pp. 15-16)
    "table2_workloads": {
        "source": "arXiv:2407.00079v5 §8.1, Table 2 (p. 15)",
        "arxiv": {"avg_input": 8088, "avg_output": 229, "cache_ratio": 0.0, "arrival": "poisson"},
        "leval": {"avg_input": 19019, "avg_output": 72, "cache_ratio": 0.80, "arrival": "poisson"},
        "simulated": {"input_lens": [16384, 32768, 65536, 131072], "output_len": 512, "cache_ratio": 0.50, "arrival": "poisson"},
        "real": {"avg_input": 7955, "avg_output": 194, "cache_ratio": 0.50, "arrival": "timestamp"},
    },
    "fig11_public_e2e": {
        "source": "arXiv:2407.00079v5 §8.1.1, Fig. 11 (pp. 15-16)",
        "cluster": "4 nodes: Mooncake-[3P+1D], Mooncake-[2P+2D] vs vLLM-[4M]",
        "slo_rule": "TTFT_P90 <= 10x baseline, TBT_P90 <= 5x baseline",
        "arxiv_throughput_gain_pct": 20.0,
        "arxiv_vllm_max_rps": 2.5,
        "arxiv_mooncake_3p1d_max_rps": 3.0,
        "leval_throughput_gain_pct": 40.0,
        "leval_vllm_max_rps": 0.75,
        "leval_mooncake_3p1d_max_rps": 1.05,
    },
    # §8.1.2, Fig 12 (arXiv:2407.00079v5, p. 16)
    "fig12_long_context": {
        "source": "arXiv:2407.00079v5 §8.1.2, Fig. 12 (p. 16)",
        "prompt_lens": [16384, 32768, 65536, 131072],
        "output_len": 512,
        "cache_ratio": 0.50,
        "throughput_gain_min_pct": 50.0,
        "throughput_gain_max_pct": 525.0,
        "mooncake_max_norm_p90_tbt": 0.55,
    },
    # §8.1.3, Fig 13 (arXiv:2407.00079v5, p. 17) + FAST '25 production headline
    "fig13_real_workload": {
        "source": "arXiv:2407.00079v5 §8.1.3, Fig. 13 (p. 17)",
        "cluster": "Mooncake-[10P+10D] vs vLLM-[20M]",
        "ttft_slo_s": 30.0,
        "tbt_slo_s": 0.10,
        "mooncake_ttft_slo_pct": 100.0,
        "vllm_ttft_slo_pct": 100.0,
        "mooncake_tbt_slo_pct": 100.0,
        "vllm_tbt_slo_pct": 57.0,
        "goodput_gain_pct": 75.0,
        "fast25_effective_capacity_gain_min_pct": 59.0,
        "fast25_effective_capacity_gain_max_pct": 498.0,
        "fast25_production_a800_gain_pct": 115.0,
        "fast25_production_h800_gain_pct": 107.0,
    },
    # §7 & §8.2, Fig 9 & Table 3 (arXiv:2407.00079v5, pp. 13, 17)
    "table3_overload_er": {
        "source": "arXiv:2407.00079v5 §8.2, Table 3 (p. 17)",
        "cluster": "8P + 8D",
        "workload": "23,000 real requests at 2x replay speed",
        "total_requests": 23000,
        "baseline_rejected": 4183,
        "early_rejection_rejected": 3771,
        "prediction_er_rejected": 3589,
        "er_vs_baseline_reduction_pct": round((4183 - 3771) / 4183 * 100.0, 2),
        "pred_er_vs_baseline_reduction_pct": round((4183 - 3589) / 4183 * 100.0, 2),
        "pred_er_vs_er_reduction_pct": round((3771 - 3589) / 3771 * 100.0, 2),
    },
    # FAST '25 §2 theoretical bandwidth thresholds for LLaMA3-70B @ p=8192
    "fast25_reuse_thresholds": {
        "source": "USENIX FAST '25 §2 (LLaMA3-70B, p=8192)",
        "prefix_len": 8192,
        "a800_8x_tflops_bf16": 2496.0,
        "a800_8x_reported_gbps": 6.0,
        "a800_8x_exact_gbps": 5.86,
        "h800_8x_tflops_bf16": 7912.0,
        "h800_8x_reported_gbps": 19.0,
        "h800_8x_exact_gbps": 18.57,
    },
}


# ---------------------------------------------------------------------------
# Core IMRaD Methods Mathematical Equations (Equations 1 - 8)
# ---------------------------------------------------------------------------

def kv_bytes_per_token(
    num_layers: int,
    hidden_size: int,
    gqa_ratio: float,
    dtype_bytes: int = 2,
) -> float:
    """Eq. (1a): KVCache memory footprint per token (bytes).

    S_tok = 2 * L * (d / g_qa) * s
    """
    return 2.0 * num_layers * (hidden_size / gqa_ratio) * dtype_bytes


def kv_bytes_per_block(
    num_layers: int,
    hidden_size: int,
    gqa_ratio: float,
    block_size: int = 512,
    dtype_bytes: int = 2,
) -> float:
    """Eq. (1b): KVCache memory footprint per fixed-size block (bytes).

    S_blk = B * S_tok
    """
    return block_size * kv_bytes_per_token(num_layers, hidden_size, gqa_ratio, dtype_bytes)


def prefill_flops(
    num_layers: int,
    hidden_size: int,
    seq_len: int,
    a: float = 4.0,
    b: float = 22.0,
) -> float:
    """Eq. (2a): Theoretical prefill floating-point operations.

    F(n) = L * (a * n^2 * d + b * n * d^2)
    """
    n = float(seq_len)
    d = float(hidden_size)
    return float(num_layers) * (a * n * n * d + b * n * d * d)


def empirical_prefill_ms(
    n: int,
    p: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    """Eq. (2b): GPU-calibrated incremental prefill latency (ms) with prefix cache p.

    T_prefill(n, p) = alpha * (n^2 - p^2) + beta * (n - p) + gamma
    """
    p_eff = max(0, min(p, n))
    uncached = n - p_eff
    if uncached <= 0:
        return max(0.0, gamma)
    quad = alpha * (float(n) * float(n) - float(p_eff) * float(p_eff))
    lin = beta * float(uncached)
    return max(0.0, quad + lin + gamma)


def reuse_bw_to_compute_ratio(
    prefix_len: int,
    hidden_size: int,
    gqa_ratio: float,
    dtype_bytes: int = 2,
    a: float = 4.0,
    b: float = 22.0,
) -> float:
    """Eq. (3a): Corrected FAST '25 bandwidth-to-compute reuse threshold (bytes / FLOP).

    Transferring p prefix tokens beats recomputation iff:
        B / G > S_KV(p) / F(p) = (2 * s) / [g_qa * (a * p + b * d)]
    """
    denom = gqa_ratio * (a * float(prefix_len) + b * float(hidden_size))
    return (2.0 * float(dtype_bytes)) / denom


def min_reuse_bandwidth_gbps(
    prefix_len: int,
    hidden_size: int,
    gqa_ratio: float,
    compute_tflops: float,
    dtype_bytes: int = 2,
    a: float = 4.0,
    b: float = 22.0,
) -> float:
    """Eq. (3b): Minimum KVCache load bandwidth B_min (GB/s, decimal 1e9 B/s)
    needed for cache reuse to beat prefill recomputation at compute throughput G (TFLOPS).

    Note: 1 TFLOP/s = 1e12 FLOP/s; 1 GB/s = 1e9 B/s -> factor 1e3.
    """
    ratio_b_per_flop = reuse_bw_to_compute_ratio(
        prefix_len=prefix_len,
        hidden_size=hidden_size,
        gqa_ratio=gqa_ratio,
        dtype_bytes=dtype_bytes,
        a=a,
        b=b,
    )
    return ratio_b_per_flop * float(compute_tflops) * 1e3


def layerwise_latency_ms(
    t_prefill_ms: float,
    t_xfer_ms: float,
    pipe_overhead_ms: float = 0.0,
    layerwise: bool = True,
) -> float:
    """Eq. (4): Serialized vs. Layer-wise asynchronous overlapped prefill latency (ms).

    Serialized: T_serial = T_prefill + T_xfer
    Layer-wise: T_layer  = max(T_prefill, T_xfer) + eps_pipe
    """
    if layerwise:
        return max(t_prefill_ms, t_xfer_ms) + pipe_overhead_ms
    return t_prefill_ms + t_xfer_ms


def ttft_cost_estimate_s(
    t_queue_s: float,
    t_prefill_s: float,
    t_xfer_s: float = 0.0,
    migrate: bool = False,
) -> float:
    """Eq. (5a): KVCache-centric TTFT cost model (Algorithm 1, seconds).

    T_TTFT(i) = T_queue(i) + I[migrate] * T_xfer(i) + T_prefill(n, p_eff)
    """
    return t_queue_s + (t_xfer_s if migrate else 0.0) + t_prefill_s


def should_migrate_hotspot(
    best_remote_prefix: int,
    local_prefix: int,
    threshold: float = 2.0,
    congestion_ratio: float = 0.0,
    adaptive_gain: float = 0.0,
) -> bool:
    """Eq. (5b): Hot-spot prefix migration criterion (fixed theta or congestion-aware).

    Fixed (Alg. 1):      best_remote_prefix > theta * max(local_prefix, 1)
    Adaptive (Prop. C):  theta_eff = theta * (1 + adaptive_gain * congestion_ratio)
    """
    if best_remote_prefix <= local_prefix:
        return False
    theta_eff = threshold * (1.0 + adaptive_gain * max(0.0, congestion_ratio))
    if local_prefix <= 0:
        return best_remote_prefix > 0
    return (best_remote_prefix / float(local_prefix)) > theta_eff


def decode_vram_ok(
    active_kv_bytes: Sequence[float],
    new_req_kv_bytes: float,
    vram_budget_bytes: float,
) -> bool:
    """Eq. (6): Decoding VRAM capacity constraint."""
    return (sum(active_kv_bytes) + new_req_kv_bytes) <= vram_budget_bytes


def predictive_er_should_reject(
    predicted_tbt_s: float,
    tbt_slo_s: float,
    predicted_ttft_s: float = 0.0,
    ttft_slo_s: float = 30.0,
) -> bool:
    """Eq. (7): System-level predictive early rejection rule (HTTP 429).

    Reject iff projected decoding TBT at t + T_prefill exceeds l_tbt, or TTFT exceeds l_ttft.
    """
    return (predicted_tbt_s > tbt_slo_s) or (predicted_ttft_s > ttft_slo_s)


def compute_strict_goodput(
    completed_ttft_s: Sequence[float],
    completed_tbt_s: Sequence[float],
    ttft_slo_s: float,
    tbt_slo_s: float,
    window_s: float,
) -> dict[str, float]:
    """Eq. (8a): Effective capacity / strict goodput meeting BOTH TTFT and TBT SLOs."""
    n_done = len(completed_ttft_s)
    if n_done == 0 or window_s <= 0.0:
        return {
            "n_completed": 0,
            "n_slo_met": 0,
            "ttft_slo_pct": 0.0,
            "tbt_slo_pct": 0.0,
            "both_slo_pct": 0.0,
            "goodput_rps": 0.0,
        }
    ttft_ok = sum(1 for x in completed_ttft_s if x <= ttft_slo_s)
    tbt_ok = sum(1 for y in completed_tbt_s if y <= tbt_slo_s)
    both_ok = sum(
        1 for x, y in zip(completed_ttft_s, completed_tbt_s)
        if (x <= ttft_slo_s and y <= tbt_slo_s)
    )
    return {
        "n_completed": n_done,
        "n_slo_met": both_ok,
        "ttft_slo_pct": 100.0 * ttft_ok / n_done,
        "tbt_slo_pct": 100.0 * tbt_ok / n_done,
        "both_slo_pct": 100.0 * both_ok / n_done,
        "goodput_rps": both_ok / window_s,
    }


def compute_prefix_hit_ratio(hit_tokens: int, total_tokens: int) -> float:
    """Eq. (8b): Prefix cache hit ratio H(C) = sum(p_r) / sum(n_r)."""
    if total_tokens <= 0:
        return 0.0
    return float(hit_tokens) / float(total_tokens)


def compute_all_reuse_thresholds(prefix_len: int = 8192) -> dict[str, dict[str, float]]:
    """Compute exact B_min (GB/s) across FAST '25 and Colab Pro+ hardware setups."""
    configs = [
        ("llama3_70b_8xA800_peak", MODEL_SPECS["llama3_70b"], 2496.0, 87.0),
        ("llama3_70b_8xH800_peak", MODEL_SPECS["llama3_70b"], 7912.0, 190.0),
        ("qwen25_7b_1xH100_peak", MODEL_SPECS["qwen25_7b"], 989.0, 50.0),
        ("qwen25_7b_1xH100_mfu45", MODEL_SPECS["qwen25_7b"], 989.0 * 0.45, 50.0),
        ("qwen25_7b_1xA100_peak", MODEL_SPECS["qwen25_7b"], 312.0, 25.0),
        ("qwen25_7b_1xA100_mfu45", MODEL_SPECS["qwen25_7b"], 312.0 * 0.45, 25.0),
        ("qwen25_7b_1xL4_peak", MODEL_SPECS["qwen25_7b"], 121.0, 25.0),
        ("qwen25_3b_1xH100_peak", MODEL_SPECS["qwen25_3b"], 989.0, 50.0),
        ("qwen25_3b_1xA100_peak", MODEL_SPECS["qwen25_3b"], 312.0, 25.0),
        ("qwen25_3b_1xL4_peak", MODEL_SPECS["qwen25_3b"], 121.0, 25.0),
        ("qwen25_3b_1xT4_peak", MODEL_SPECS["qwen25_3b"], 65.0, 12.0),
    ]
    out: dict[str, dict[str, float]] = {}
    for key, spec, tflops, link_gbps in configs:
        b_min = min_reuse_bandwidth_gbps(
            prefix_len=prefix_len,
            hidden_size=spec.hidden_size,
            gqa_ratio=spec.gqa_ratio,
            compute_tflops=tflops,
            dtype_bytes=spec.dtype_bytes,
        )
        out[key] = {
            "model": spec.name,
            "prefix_len": float(prefix_len),
            "compute_tflops": tflops,
            "kv_kib_per_token": round(spec.kv_bytes_per_token / 1024.0, 2),
            "min_bw_gbps": round(b_min, 3),
            "available_link_gbps": link_gbps,
            "headroom_x": round(link_gbps / b_min, 2) if b_min > 0 else 0.0,
        }
    return out
