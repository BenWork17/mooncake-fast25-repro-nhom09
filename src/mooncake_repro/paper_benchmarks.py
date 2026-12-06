"""Original Mooncake paper benchmarks and core analytical equations.

Encodes exact numerical benchmarks extracted from:
- Preprint: R. Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture
  for LLM Serving", arXiv:2407.00079v5 (2024), 23 pp.
- Camera-Ready: R. Qin et al., "Mooncake: Trading More Storage for Less Computation
  — A KVCache-centric Architecture for Serving LLM Chatbot", USENIX FAST '25
  Best Paper Award (pp. 155-170); ACM TOS DOI: 10.1145/3773772.

Also implements the 8 core IMRaD Methods equations:
- Eq. (1): KVCache memory footprint per token and per block.
- Eq. (2): Prefill FLOPs and GPU-calibrated quadratic latency.
- Eq. (3): Corrected bandwidth-to-compute reuse threshold (Peak & MFU-45%, SwiGLU-aware).
- Eq. (4): Serialized vs Layer-wise async overlap bounded by Amdahl's Law (T_xfer / L).
- Eq. (5): KVCache-centric TTFT cost and congestion-aware hot-spot migration.
- Eq. (6): Decoding VRAM capacity constraint.
- Eq. (7): System-level predictive early rejection rule.
- Eq. (8): Effective capacity (strict goodput) and prefix cache hit ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Exact Model & Hardware Reference Specifications
# ---------------------------------------------------------------------------

def swiglu_flops_b(hidden_size: int, gqa_ratio: float, intermediate_size: int) -> float:
    """Exact linear prefill FLOP coefficient b for a GQA + SwiGLU Transformer layer.

    Per-token linear FLOPs per layer = [4*d^2 + 4*d^2/g_qa (QKV+O) + 6*d*d_ff (SwiGLU)]
                                     = [4 + 4/g_qa + 6*(d_ff/d)] * d^2.
    """
    return round(4.0 + (4.0 / float(gqa_ratio)) + 6.0 * (float(intermediate_size) / float(hidden_size)), 4)


@dataclass(frozen=True)
class ModelArchSpec:
    """Transformer architecture specification for KVCache and FLOP calculations."""

    name: str
    num_layers: int                   # L
    hidden_size: int                  # d
    num_q_heads: int                  # H_q
    num_kv_heads: int                 # H_kv
    intermediate_size: int            # d_ff (SwiGLU FFN width)
    dtype_bytes: int = 2              # s (2 bytes for FP16/BF16)
    flops_a: float = 4.0              # Attention quadratic FLOP coefficient
    flops_b: float = 22.0             # Linear FLOP coefficient (FAST '25 approx or exact SwiGLU)
    flops_b_note: str = "Exact SwiGLU"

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
        intermediate_size=28672,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=22.0,  # Preserves exact USENIX FAST '25 §2 Eq. (3) constant (5.86 / 18.57 GB/s)
        flops_b_note="FAST '25 paper calibration (b=22.0)",
    ),
    "llama2_70b": ModelArchSpec(
        name="LLaMA2-70B (arXiv v5 dummy)",
        num_layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        intermediate_size=28672,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=22.0,
        flops_b_note="arXiv v5 / FAST '25 paper calibration (b=22.0)",
    ),
    "qwen25_7b": ModelArchSpec(
        name="Qwen/Qwen2.5-7B-Instruct",
        num_layers=28,
        hidden_size=3584,
        num_q_heads=28,
        num_kv_heads=4,
        intermediate_size=18944,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=swiglu_flops_b(3584, 7.0, 18944),  # 36.2857
        flops_b_note="Exact SwiGLU (d_ff=18944, b=36.29)",
    ),
    "qwen25_3b": ModelArchSpec(
        name="Qwen/Qwen2.5-3B-Instruct",
        num_layers=36,
        hidden_size=2048,
        num_q_heads=16,
        num_kv_heads=2,
        intermediate_size=11008,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=swiglu_flops_b(2048, 8.0, 11008),  # 36.7500
        flops_b_note="Exact SwiGLU (d_ff=11008, b=36.75)",
    ),
    "qwen25_0_5b": ModelArchSpec(
        name="Qwen/Qwen2.5-0.5B-Instruct",
        num_layers=24,
        hidden_size=896,
        num_q_heads=14,
        num_kv_heads=2,
        intermediate_size=4864,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=swiglu_flops_b(896, 7.0, 4864),    # 37.1429
        flops_b_note="Exact SwiGLU (d_ff=4864, b=37.14)",
    ),
    "tinyllama_1_1b": ModelArchSpec(
        name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        num_layers=22,
        hidden_size=2048,
        num_q_heads=32,
        num_kv_heads=4,
        intermediate_size=5632,
        dtype_bytes=2,
        flops_a=4.0,
        flops_b=swiglu_flops_b(2048, 8.0, 5632),   # 21.0000
        flops_b_note="Exact SwiGLU (d_ff=5632, b=21.00)",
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
    # §2, Fig 2 (arXiv:2407.00079v5, p. 4)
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
    # §4, Table 1 (arXiv:2407.00079v5, p. 8) + FAST '25 local-vs-global 3M-token stats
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
            "source": "USENIX FAST '25 §2 (3M tokens = 5,859 blocks at B=512)",
            "capacity_blocks_b512": 5859,
            "conversation": {"local": 0.10, "global_3m": 0.32, "global_30m": 0.41},
            "toolagent": {"local": 0.57, "global_3m": 0.59},
            "synthetic": {"local": 0.26, "global_3m": 0.45},
        },
    },
    # §5.2, Fig 7 (arXiv:2407.00079v5, p. 9)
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
        "source": "USENIX FAST '25 §2 (LLaMA3-70B, p=8192, Peak BF16 TFLOPS)",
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

    S_blk = B_blk * S_tok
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
        B_link / G > S_KV(p) / F(p) = (2 * s) / [g_qa * (a * p + b * d)]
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
    num_layers: int = 80,
) -> float:
    """Eq. (4): Serialized vs Layer-wise async overlap bounded by Amdahl's Law.

    Serialized: T_serial = T_prefill + T_xfer
    Layer-wise: T_layer  = max(T_prefill, T_xfer) + (T_xfer / L_layer) + eps_pipe
    Because the final layer's KV store cannot overlap with subsequent compute,
    overhead reduction is strictly bounded by <= L_layer.
    """
    if not layerwise:
        return t_prefill_ms + t_xfer_ms
    if t_xfer_ms <= 0.0:
        return t_prefill_ms
    final_layer_drain = t_xfer_ms / float(max(1, num_layers))
    overlapped = max(t_prefill_ms, t_xfer_ms) + final_layer_drain + max(0.0, pipe_overhead_ms)
    # Layer-wise async overlap never exceeds serialized unless pipe overhead dominates
    return overlapped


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
    min_mig_blocks: int = 1,
) -> bool:
    """Eq. (5b): Hot-spot prefix migration criterion (fixed theta or congestion-aware).

    Fixed (Alg. 1):      best_remote_prefix > theta * max(local_prefix, 1)
    Adaptive (Prop. C):  theta_eff = theta * (1 + adaptive_gain * congestion_ratio)
                         Applies consistently to BOTH local_prefix > 0 AND local_prefix == 0
                         (requiring remote prefix >= ceil(min_mig_blocks * theta_eff) when
                         local_prefix == 0 under sender NIC congestion).
    """
    if best_remote_prefix <= local_prefix or best_remote_prefix <= 0:
        return False
    theta_eff = max(1.0, float(threshold)) * (1.0 + float(adaptive_gain) * max(0.0, float(congestion_ratio)))
    if local_prefix <= 0:
        if adaptive_gain > 0.0 and congestion_ratio > 0.0:
            # Under live sender NIC congestion, gate small cold migrations cleanly
            req_blocks = max(min_mig_blocks, int(math.ceil(min_mig_blocks * theta_eff)))
            return best_remote_prefix >= req_blocks
        return best_remote_prefix >= max(1, min_mig_blocks)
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


def infer_gpu_peak_tflops(gpu_name: str, dtype: str = "float16") -> float:
    """Reference dense peak TFLOPS for standard GPUs (respecting FP32 vs FP16/BF16)."""
    g = gpu_name.upper()
    is_fp32 = "32" in dtype.lower()
    if "H100" in g or "H800" in g:
        return 67.0 if is_fp32 else 989.0
    if "A100" in g or "A800" in g:
        return 19.5 if is_fp32 else 312.0
    if "L4" in g:
        return 30.3 if is_fp32 else 121.0
    if "T4" in g:
        return 8.1 if is_fp32 else 65.0
    if "1650" in g:
        # Turing TU117 has no Tensor Cores; FP32 peak = 2.98 TFLOPS (empirical GEMM ~1.66), FP16 = 5.97
        return 2.98 if is_fp32 else 5.97
    if "3060" in g:
        return 12.7 if is_fp32 else 51.0
    if "4090" in g:
        return 82.6 if is_fp32 else 165.0
    return 20.0 if is_fp32 else 100.0


def compute_all_reuse_thresholds(
    prefix_len: int = 8192,
    live_gpu_profile: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute exact Eq. (3) B_min (GB/s) for BOTH Peak (100%) and MFU (45%) across setups.

    Uses `spec.flops_a` and `spec.flops_b` (FAST '25 `b=22.0` for LLaMA3-70B; exact SwiGLU
    `b` for Qwen2.5-7B/3B/0.5B and TinyLlama-1.1B) and dynamically injects the live measured
    GPU + model row when `live_gpu_profile` is supplied.
    """
    configs: list[tuple[str, str, ModelArchSpec, float, float]] = [
        ("llama3_70b_8xA800_peak", "8x A800-80GB (4x200G RDMA)", MODEL_SPECS["llama3_70b"], 2496.0, 87.0),
        ("llama3_70b_8xH800_peak", "8x H800-80GB (8x400G RDMA)", MODEL_SPECS["llama3_70b"], 7912.0, 190.0),
        ("qwen25_7b_1xH100_peak", "1x H100-80GB (PCIe Gen5)", MODEL_SPECS["qwen25_7b"], 989.0, 50.0),
        ("qwen25_7b_1xA100_peak", "1x A100-40/80GB (PCIe Gen4)", MODEL_SPECS["qwen25_7b"], 312.0, 25.0),
        ("qwen25_7b_1xL4_peak", "1x L4-24GB (PCIe Gen4)", MODEL_SPECS["qwen25_7b"], 121.0, 25.0),
        ("qwen25_3b_1xA100_peak", "1x A100-40/80GB (PCIe Gen4)", MODEL_SPECS["qwen25_3b"], 312.0, 25.0),
        ("qwen25_3b_1xL4_peak", "1x L4-24GB (PCIe Gen4)", MODEL_SPECS["qwen25_3b"], 121.0, 25.0),
        ("qwen25_3b_1xT4_peak", "1x T4-16GB (PCIe Gen3)", MODEL_SPECS["qwen25_3b"], 65.0, 12.0),
        ("qwen25_0_5b_1xGTX1650_peak", "1x GTX 1650-4GB (PCIe Gen3)", MODEL_SPECS["qwen25_0_5b"], 5.97, 11.5),
    ]

    def _row(hw_label: str, spec: ModelArchSpec, peak_tflops: float, link_gbps: float) -> dict[str, Any]:
        b_peak = min_reuse_bandwidth_gbps(
            prefix_len=prefix_len,
            hidden_size=spec.hidden_size,
            gqa_ratio=spec.gqa_ratio,
            compute_tflops=peak_tflops,
            dtype_bytes=spec.dtype_bytes,
            a=spec.flops_a,
            b=spec.flops_b,
        )
        b_mfu45 = b_peak * 0.45
        return {
            "hardware": hw_label,
            "model": spec.name,
            "num_layers": spec.num_layers,
            "hidden_size": spec.hidden_size,
            "gqa_ratio": round(spec.gqa_ratio, 3),
            "flops_a": spec.flops_a,
            "flops_b": spec.flops_b,
            "flops_b_note": spec.flops_b_note,
            "prefix_len": float(prefix_len),
            "peak_tflops": round(peak_tflops, 2),
            "mfu45_tflops": round(peak_tflops * 0.45, 2),
            "compute_tflops": round(peak_tflops, 2),  # Backwards-compatible alias
            "kv_kib_per_token": round(spec.kv_bytes_per_token / 1024.0, 2),
            "b_min_peak_gbps": round(b_peak, 3),
            "b_min_mfu45_gbps": round(b_mfu45, 3),
            "min_bw_gbps": round(b_peak, 3),          # Backwards-compatible alias (= Peak)
            "available_link_gbps": round(link_gbps, 2),
            "headroom_peak_x": round(link_gbps / b_peak, 2) if b_peak > 0 else 0.0,
            "headroom_mfu45_x": round(link_gbps / b_mfu45, 2) if b_mfu45 > 0 else 0.0,
            "headroom_x": round(link_gbps / b_peak, 2) if b_peak > 0 else 0.0,
        }

    out: dict[str, dict[str, Any]] = {}
    for key, hw_label, spec, peak_tf, link_gbps in configs:
        out[key] = _row(hw_label, spec, peak_tf, link_gbps)

    # Inject live measured GPU + model architecture row when gpu_profile.json is supplied
    if live_gpu_profile:
        meta = live_gpu_profile.get("metadata", {})
        fp = live_gpu_profile.get("fitted_params", {})
        arch = live_gpu_profile.get("model_architecture", {})
        gpu_name = str(meta.get("gpu_name", "Measured GPU"))
        model_id = str(arch.get("model_id", live_gpu_profile.get("primary_model", "Qwen/Qwen2.5-7B-Instruct")))
        h2d_link = float(fp.get("h2d_pinned_gbps", 12.0))
        dtype_str = str(arch.get("dtype", "float16")).lower()
        peak_tf = infer_gpu_peak_tflops(gpu_name, dtype=dtype_str)

        if arch and "hidden_size" in arch and "num_layers" in arch:
            d = int(arch["hidden_size"])
            nq = int(arch.get("num_attention_heads", 14))
            nkv = int(arch.get("num_key_value_heads", 2))
            gqa = float(arch.get("g_qa", nq / max(1, nkv)))
            dff = int(arch.get("intermediate_size", int(d * 4)))
            fb = float(arch.get("flops_b", swiglu_flops_b(d, gqa, dff)))
            fa = float(arch.get("flops_a", 4.0))
            dtype_str = str(arch.get("dtype", "float16")).lower()
            s_bytes = 2 if ("16" in dtype_str) else 4
            live_spec = ModelArchSpec(
                name=model_id,
                num_layers=int(arch["num_layers"]),
                hidden_size=d,
                num_q_heads=nq,
                num_kv_heads=nkv,
                intermediate_size=dff,
                dtype_bytes=s_bytes,
                flops_a=fa,
                flops_b=fb,
                flops_b_note=f"Live architecture (d_ff={dff}, b={fb:.2f})",
            )
        else:
            ml = model_id.lower()
            if "0.5b" in ml:
                live_spec = MODEL_SPECS["qwen25_0_5b"]
            elif "1.1b" in ml or "tinyllama" in ml:
                live_spec = MODEL_SPECS["tinyllama_1_1b"]
            elif "3b" in ml:
                live_spec = MODEL_SPECS["qwen25_3b"]
            else:
                live_spec = MODEL_SPECS["qwen25_7b"]

        out["live_measured_gpu"] = _row(f"{gpu_name} (Measured Pinned H2D)", live_spec, peak_tf, h2d_link)

    return out
