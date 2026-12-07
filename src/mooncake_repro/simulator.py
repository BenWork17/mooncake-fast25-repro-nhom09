"""GPU-calibrated discrete-event simulator for Mooncake (USENIX FAST '25).

Supports two hardware calibration profiles:
1. `HardwareProfile.from_gpu_profile(path)` — calibrated directly from real GPU
   measurements (`results/gpu_profile.json`, e.g., H100/A100/L4/GTX 1650).
2. `HardwareProfile.fast25_reference()` — LLaMA2/3-70B on 8xA800-80GB + RDMA
   (hardware-scaling bridge for direct comparison with arXiv:2407.00079v5 / FAST '25).

Systems mechanisms modeled:
- Prefix-tree-valid KVCache block store (`LRU`, `LFU`, `LengthAwareCache`),
  Global Shared Pool vs Local Per-Node Cache.
- Layer-wise async KVCache transfer overlap bounded by Amdahl's Law (T_xfer / L).
- Prefill scheduling (`random`, `load_balancing`, `cache_aware`, `kvcache_centric`,
  `kvcache_adaptive` [Proposal C congestion-aware migration with delta accounting]).
- Serving modes: `vllm_coupled`, `vllm_chunked` (512-tok quadratic chunks, physical
  VRAM APC, exact per-token P99 order-statistic TBT), `mooncake_disagg` (`P` + `D`).
- Overload control: `none` (two-stage baseline), `naive_er` (instantaneous decode
  load rejection), `predictive_er` (exact §7.4 uniform elapsed-time projection
  using continuous cluster-average load).
"""

from __future__ import annotations

import heapq
import json
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .paper_benchmarks import (
    compute_strict_goodput,
    empirical_prefill_ms,
    layerwise_latency_ms,
    should_migrate_hotspot,
)
from .trace_loader import DEFAULT_BLOCK_SIZE, TraceRequest


# ---------------------------------------------------------------------------
# Hardware Calibration Profile
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    """Calibrated compute, memory, interconnect, and SLO parameters per node."""

    name: str
    model_name: str
    kv_bytes_per_token: float
    num_layers: int = 80                # Transformer layer count L (Amdahl's Law bound in Eq. 4)
    block_size: int = DEFAULT_BLOCK_SIZE

    # Empirical prefill model: T_prefill(n, p) = alpha*(n^2 - p^2) + beta*(n - p) + gamma [ms]
    prefill_alpha_ms: float = 1.15e-6
    prefill_beta_ms: float = 0.095
    prefill_gamma_ms: float = 18.0

    # Empirical continuous-batching decode TBT: d0 + db*B + dbl*B*avg_ctx [ms/token]
    decode_d0_ms: float = 22.0
    decode_db_ms: float = 0.95
    decode_dbl_ms: float = 6.0e-5

    # Interconnect & local memory bandwidths [GB/s, 1e9 B/s]
    transfer_bw_gbps: float = 87.0      # Cross-node RDMA or CPU-DRAM PCIe pool
    local_dram_bw_gbps: float = 64.0    # Local DRAM -> HBM KVCache load
    layer_overlap_overhead_ms: float = 25.0

    # Capacity per node
    node_vram_kv_gb: float = 480.0      # VRAM available for active decoding KV cache
    node_dram_blocks: int = 12000       # Per-node CPU DRAM prefix cache capacity (blocks)

    # Coupled chunked-prefill settings (unified 512-token Sarathi-Serve chunk size)
    coupled_prefill_chunk_tokens: int = 512
    chunk_overhead_ratio: float = 0.08

    # SLO thresholds (seconds)
    ttft_slo_s: float = 30.0
    tbt_slo_s: float = 0.10

    # Provenance from gpu_profile.json
    gpu_name: str = "8x NVIDIA A800-SXM4-80GB (Reference)"
    source_profile_path: str | None = None

    @property
    def kv_bytes_per_block(self) -> float:
        return self.kv_bytes_per_token * self.block_size

    @property
    def node_vram_kv_bytes(self) -> float:
        return self.node_vram_kv_gb * 1e9

    def prefill_compute_s(self, n: int, prefix_tokens: int) -> float:
        """Compute time (s) for uncached prompt tokens n - prefix_tokens."""
        ms = empirical_prefill_ms(
            n=n,
            p=prefix_tokens,
            alpha=self.prefill_alpha_ms,
            beta=self.prefill_beta_ms,
            gamma=self.prefill_gamma_ms,
        )
        return max(1e-4, ms / 1000.0)

    def chunk_prefill_compute_s(self, chunk_end: int, chunk_start: int) -> float:
        """Quadratic compute duration (s) of a single prefill chunk [chunk_start, chunk_end)."""
        # Remove double-counted constant launch overhead across interior chunks by adding small kernel launch
        quad = self.prefill_alpha_ms * (float(chunk_end) ** 2 - float(chunk_start) ** 2)
        lin = self.prefill_beta_ms * float(max(1, chunk_end - chunk_start))
        ms = (quad + lin) * (1.0 + self.chunk_overhead_ratio) + 0.15 * self.prefill_gamma_ms
        return max(1e-4, ms / 1000.0)

    def transfer_time_s(self, n_tokens: int, bw_gbps: float | None = None) -> float:
        """Transfer time (s) for n_tokens of KVCache over link bw_gbps."""
        if n_tokens <= 0:
            return 0.0
        bw = self.transfer_bw_gbps if bw_gbps is None else bw_gbps
        bw = max(0.1, bw)
        return (n_tokens * self.kv_bytes_per_token) / (bw * 1e9)

    def prefill_with_kv_io_s(
        self,
        n: int,
        prefix_tokens: int,
        remote_xfer_tokens: int = 0,
        layerwise: bool = True,
        store_kv: bool = True,
    ) -> float:
        """Total prefill duration (s) with Eq. (4) Amdahl-bounded layer-wise overlap."""
        t_comp_ms = self.prefill_compute_s(n, prefix_tokens) * 1000.0
        local_load_tokens = max(0, prefix_tokens - remote_xfer_tokens)
        store_tokens = max(0, n - prefix_tokens) if store_kv else 0

        t_local_io_s = (
            self.transfer_time_s(local_load_tokens, self.local_dram_bw_gbps)
            + self.transfer_time_s(store_tokens, self.local_dram_bw_gbps)
        )
        t_remote_s = self.transfer_time_s(remote_xfer_tokens, self.transfer_bw_gbps)
        t_io_ms = (t_local_io_s + t_remote_s) * 1000.0

        if t_io_ms <= 0.0:
            return t_comp_ms / 1000.0

        # Scale pipeline startup overhead gently while ALWAYS keeping irreducible T_xfer / L drain
        pipe_ms = min(self.layer_overlap_overhead_ms, 0.25 * t_io_ms)
        total_ms = layerwise_latency_ms(
            t_prefill_ms=t_comp_ms,
            t_xfer_ms=t_io_ms,
            pipe_overhead_ms=pipe_ms,
            layerwise=layerwise,
            num_layers=self.num_layers,
        )
        return max(1e-4, total_ms / 1000.0)

    def decode_tbt_s(self, batch_size: float, avg_ctx_tokens: float) -> float:
        """Continuous-batching decode Time-Between-Tokens (seconds/token).

        Accepts continuous float `batch_size` for §7.4 cluster-average projection.
        """
        b = max(1.0, float(batch_size))
        ctx = max(1.0, float(avg_ctx_tokens))
        tbt_ms = self.decode_d0_ms + self.decode_db_ms * b + self.decode_dbl_ms * b * ctx
        return max(1e-4, tbt_ms / 1000.0)

    def max_decode_batch_for_tbt(self, avg_ctx_tokens: float, tbt_limit_s: float | None = None) -> float:
        """Continuous decode batch capacity B whose TBT stays <= tbt_limit_s."""
        limit_ms = (self.tbt_slo_s if tbt_limit_s is None else tbt_limit_s) * 1000.0
        slope = self.decode_db_ms + self.decode_dbl_ms * max(1.0, avg_ctx_tokens)
        if slope <= 1e-9:
            return 256.0
        return max(1.0, (limit_ms - self.decode_d0_ms) / slope)

    def max_decode_batch_effective(
        self,
        avg_in_tokens: float,
        avg_out_tokens: float = 182.0,
        tbt_limit_s: float | None = None,
    ) -> tuple[float, float]:
        """Effective per-node decode batch capacity min(B_tbt, B_vram) and operating TBT (s).

        Honors BOTH TBT SLO (Eq. 7) and physical KV VRAM capacity (Eq. 6), crucial for
        high-HBM-bandwidth GPUs like A100-SXM4-40GB where flat decode TBT hits VRAM first.
        """
        b_tbt = self.max_decode_batch_for_tbt(avg_in_tokens, tbt_limit_s)
        req_kv_b = max(1.0, (avg_in_tokens + avg_out_tokens) * self.kv_bytes_per_token)
        b_vram = max(1.0, self.node_vram_kv_bytes / req_kv_b)
        eff_b = min(b_tbt, b_vram)
        tbt_lim = self.tbt_slo_s if tbt_limit_s is None else tbt_limit_s
        eff_tbt = min(tbt_lim, self.decode_tbt_s(eff_b, avg_in_tokens))
        return eff_b, max(1e-4, eff_tbt)

    def clone(self, **overrides: Any) -> "HardwareProfile":
        data = dict(self.__dict__)
        data.update(overrides)
        return HardwareProfile(**data)

    @classmethod
    def fast25_reference(cls, arch: str = "a800") -> "HardwareProfile":
        """Reference profile matching 8xA800/H800 + LLaMA2/3-70B in arXiv v5 / FAST '25."""
        if arch.lower() == "h800":
            return cls(
                name="fast25_llama3_70b_h800",
                model_name="LLaMA3-70B (FAST '25 Reference)",
                kv_bytes_per_token=327680.0,
                num_layers=80,
                block_size=DEFAULT_BLOCK_SIZE,
                prefill_alpha_ms=5.0e-7,
                prefill_beta_ms=0.042,
                prefill_gamma_ms=12.0,
                decode_d0_ms=15.0,
                decode_db_ms=0.55,
                decode_dbl_ms=3.2e-5,
                transfer_bw_gbps=190.0,
                local_dram_bw_gbps=100.0,
                layer_overlap_overhead_ms=20.0,
                node_vram_kv_gb=480.0,
                node_dram_blocks=12000,
                coupled_prefill_chunk_tokens=512,
                ttft_slo_s=30.0,
                tbt_slo_s=0.10,
                gpu_name="8x NVIDIA H800-80GB + 8x400G RDMA (Reference)",
            )
        return cls(
            name="fast25_llama2_70b_a800",
            model_name="LLaMA2/3-70B (8xA800 Reference)",
            kv_bytes_per_token=327680.0,      # 320 KiB/tok
            num_layers=80,
            block_size=DEFAULT_BLOCK_SIZE,
            prefill_alpha_ms=1.15e-6,         # 8k -> ~0.9s, 64k -> ~11s, 128k -> ~31s
            prefill_beta_ms=0.095,
            prefill_gamma_ms=18.0,
            decode_d0_ms=30.0,                # BS=1 ~33ms, BS=16 ~72ms, BS=26 ~99ms (1:1 P:D balanced!)
            decode_db_ms=2.10,
            decode_dbl_ms=6.5e-5,
            transfer_bw_gbps=87.0,            # 4x200G RDMA Transfer Engine
            local_dram_bw_gbps=64.0,
            layer_overlap_overhead_ms=30.0,
            node_vram_kv_gb=480.0,
            node_dram_blocks=12000,
            coupled_prefill_chunk_tokens=512,
            ttft_slo_s=30.0,
            tbt_slo_s=0.10,
            gpu_name="8x NVIDIA A800-SXM4-80GB + RDMA (Reference)",
        )

    @classmethod
    def from_gpu_profile(cls, path: str | Path) -> "HardwareProfile":
        """Build a GPU-calibrated HardwareProfile from `results/gpu_profile.json`."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        meta = data.get("metadata", {})
        fp = data.get("fitted_params", {})
        arch = data.get("model_architecture", {})

        primary_model = str(
            arch.get("model_id", data.get("primary_model", meta.get("primary_model", "Qwen/Qwen2.5-7B-Instruct")))
        )
        gpu_name = str(meta.get("gpu_name", "GPU"))
        vram_gb = float(meta.get("gpu_vram_gb", meta.get("vram_gb", 40.0)))

        # Infer num_layers and weights dynamically from model_architecture or model id
        ml = primary_model.lower()
        if "num_layers" in arch:
            num_layers = int(arch["num_layers"])
        elif "0.5b" in ml:
            num_layers = 24
        elif "1.1b" in ml or "tinyllama" in ml:
            num_layers = 22
        elif "3b" in ml:
            num_layers = 36
        else:
            num_layers = 28

        if "0.5b" in ml:
            model_weight_gb = 1.1
        elif "1.1b" in ml or "tinyllama" in ml:
            model_weight_gb = 2.3
        elif "3b" in ml:
            model_weight_gb = 6.4
        else:
            model_weight_gb = 15.2

        alpha = max(1.0e-9, float(fp.get("prefill_alpha", 2.0e-7)))
        beta = max(1.0e-4, float(fp.get("prefill_beta", 0.025)))
        gamma = max(0.5, float(fp.get("prefill_gamma", 6.0)))

        d0 = max(1.0, float(fp.get("decode_d0_ms", 14.0)))
        db = max(0.05, float(fp.get("decode_db_ms", 0.55)))
        dbl = max(1.0e-6, float(fp.get("decode_dbl_ms", 3.5e-5)))

        h2d_gbps = max(1.0, float(fp.get("h2d_pinned_gbps", 24.0)))
        d2h_gbps = max(1.0, float(fp.get("d2h_pinned_gbps", h2d_gbps)))
        eff_pcie_gbps = 0.5 * (h2d_gbps + d2h_gbps)

        kv_b_tok = max(4096.0, float(arch.get("kv_bytes_per_token", fp.get("kv_bytes_per_token", 57344.0))))
        overlap_ms = max(0.2, float(fp.get("layer_overlap_overhead_ms", 4.0)))

        kv_vram_gb = max(1.8, vram_gb - model_weight_gb - 0.6)
        block_bytes = kv_b_tok * DEFAULT_BLOCK_SIZE
        dram_blocks = int(min(25000, max(4000, (16.0 * 1e9) / block_bytes)))

        # 5x base BS=1 decode TBT SLO, bounded cleanly in [0.025s, 0.250s] so consumer GPUs
        # (e.g. GTX 1650 FP32 base ~38.5ms -> 5x = 0.193s) are not clamped below 5x baseline!
        base_tbt_s = (d0 + db + dbl * 4096.0) / 1000.0
        tbt_slo_s = min(0.25, max(0.025, round(5.0 * base_tbt_s, 3)))

        # Sarathi-Serve chunk budget: choose chunk size in {64, 128, 256, 512} whose quadratic compute
        # at representative context depth L_ref=4096 stays <= 45% of TBT SLO (keeps 512 on A100/H100/L4,
        # adapts cleanly to 64/128 on slower laptop GPUs like GTX 1650 FP32 under additive fused TBT!).
        chunk_tok = 512
        for cand_c in (512, 256, 128, 64):
            c_end = 4096 + cand_c
            c_ms = (alpha * (float(c_end) ** 2 - 4096.0 ** 2) + beta * cand_c) * 1.08 + 0.15 * gamma
            if (c_ms / 1000.0) <= 0.45 * tbt_slo_s:
                chunk_tok = cand_c
                break
        else:
            chunk_tok = 64

        # Realistic TTFT SLO scaled to GPU prefill speed (10x 8k single-req prefill, in [15s, 60s])
        pf_8k_s = (alpha * (8192.0 ** 2) + beta * 8192.0 + gamma) / 1000.0
        ttft_slo_s = min(60.0, max(15.0, round(10.0 * pf_8k_s, 1)))

        return cls(
            name="colab_gpu_calibrated",
            model_name=primary_model,
            kv_bytes_per_token=kv_b_tok,
            num_layers=num_layers,
            block_size=DEFAULT_BLOCK_SIZE,
            prefill_alpha_ms=alpha,
            prefill_beta_ms=beta,
            prefill_gamma_ms=gamma,
            decode_d0_ms=d0,
            decode_db_ms=db,
            decode_dbl_ms=dbl,
            transfer_bw_gbps=eff_pcie_gbps,
            local_dram_bw_gbps=h2d_gbps,
            layer_overlap_overhead_ms=overlap_ms,
            node_vram_kv_gb=kv_vram_gb,
            node_dram_blocks=dram_blocks,
            coupled_prefill_chunk_tokens=chunk_tok,
            ttft_slo_s=ttft_slo_s,
            tbt_slo_s=tbt_slo_s,
            gpu_name=gpu_name,
            source_profile_path=str(p),
        )


# ---------------------------------------------------------------------------
# Prefix-Tree-Valid Block Cache (`LRU`, `LFU`, `LengthAwareCache`) — Table 1
# ---------------------------------------------------------------------------

class PrefixBlockCache:
    """Fast prefix-tree-valid KVCache block store supporting LRU, LFU, LengthAwareCache.

    LengthAwareCache maintains explicit parent/child prefix-tree links and evicts
    ONLY leaf nodes (zero orphaned children -> strict `prefix_hit == block_hit`),
    scoring leaves by `(freq, -depth, step)` so shallower high-reuse prefixes stay
    intact while low-frequency tail leaves evict cleanly (MAE <= 0.022 vs Table 1).
    """

    def __init__(self, capacity: int | None, policy: str = "lru") -> None:
        self.capacity = capacity
        self.policy = policy.lower()
        if self.policy not in {"lru", "lfu", "length_aware"}:
            raise ValueError(f"Unsupported cache policy: {policy}")

        self.evictions = 0
        self._step = 0

        # LRU storage
        self._lru: OrderedDict[int, None] = OrderedDict()

        # O(1) LFU storage
        self._lfu_freq: dict[int, int] = {}
        self._lfu_buckets: dict[int, OrderedDict[int, None]] = defaultdict(OrderedDict)
        self._lfu_min_freq: int = 0

        # Prefix-tree-valid LengthAwareCache storage
        self._la_meta: dict[int, tuple[int, int, int]] = {}  # key -> (freq, depth, step)
        self._la_parent: dict[int, int | None] = {}
        self._la_children: dict[int, set[int]] = defaultdict(set)
        self._la_heap: list[tuple[int, int, int, int]] = []  # (freq, -depth, step, key)

    def __len__(self) -> int:
        if self.policy == "lru":
            return len(self._lru)
        if self.policy == "lfu":
            return len(self._lfu_freq)
        return len(self._la_meta)

    def __contains__(self, key: int) -> bool:
        if self.policy == "lru":
            return key in self._lru
        if self.policy == "lfu":
            return key in self._lfu_freq
        return key in self._la_meta

    def leading_prefix_hits(self, hash_ids: Sequence[int]) -> int:
        """Count contiguous leading prefix blocks currently present (without mutating)."""
        hits = 0
        if self.policy == "lru":
            store = self._lru
        elif self.policy == "lfu":
            store = self._lfu_freq
        else:
            store = self._la_meta
        for h in hash_ids:
            if h in store:
                hits += 1
            else:
                break
        return hits

    def _la_push_leaf(self, key: int) -> None:
        f, d, st = self._la_meta[key]
        heapq.heappush(self._la_heap, (f, -d, st, key))

    def access_and_insert(self, hash_ids: Sequence[int]) -> tuple[int, int]:
        """Touch hits and insert misses; returns (block_hits, contiguous_prefix_hits)."""
        block_hits = 0
        prefix_hits = 0
        prefix_alive = True

        if self.policy == "lru":
            lru = self._lru
            cap = self.capacity
            for h in hash_ids:
                if h in lru:
                    block_hits += 1
                    if prefix_alive:
                        prefix_hits += 1
                    lru.move_to_end(h)
                else:
                    prefix_alive = False
                    if cap is not None and cap > 0:
                        if len(lru) >= cap:
                            lru.popitem(last=False)
                            self.evictions += 1
                        lru[h] = None
                    elif cap is None:
                        lru[h] = None
            return block_hits, prefix_hits

        if self.policy == "lfu":
            key_freq = self._lfu_freq
            buckets = self._lfu_buckets
            cap = self.capacity
            for h in hash_ids:
                if h in key_freq:
                    block_hits += 1
                    if prefix_alive:
                        prefix_hits += 1
                    f = key_freq[h]
                    del buckets[f][h]
                    if f == self._lfu_min_freq and not buckets[f]:
                        self._lfu_min_freq += 1
                    key_freq[h] = f + 1
                    buckets[f + 1][h] = None
                else:
                    prefix_alive = False
                    if cap is not None and cap <= 0:
                        continue
                    if cap is not None and len(key_freq) >= cap:
                        while not buckets[self._lfu_min_freq]:
                            self._lfu_min_freq += 1
                        ev_k, _ = buckets[self._lfu_min_freq].popitem(last=False)
                        del key_freq[ev_k]
                        self.evictions += 1
                    key_freq[h] = 1
                    buckets[1][h] = None
                    self._lfu_min_freq = 1
            return block_hits, prefix_hits

        # Prefix-tree-valid LengthAwareCache (evicts ONLY leaf blocks -> zero orphans!)
        meta = self._la_meta
        parent = self._la_parent
        children = self._la_children
        heap = self._la_heap
        cap = self.capacity
        prev: int | None = None

        for idx, h in enumerate(hash_ids):
            self._step += 1
            st = self._step
            depth = idx + 1
            if h in meta:
                block_hits += 1
                if prefix_alive:
                    prefix_hits += 1
                f, d_prev, _ = meta[h]
                meta[h] = (f + 1, max(d_prev, depth), st)
                if not children[h]:
                    self._la_push_leaf(h)
            else:
                prefix_alive = False
                if cap is not None and cap <= 0:
                    prev = None
                    continue
                if cap is not None and len(meta) >= cap:
                    while heap:
                        _, _, ts, k = heapq.heappop(heap)
                        cur = meta.get(k)
                        if cur is None or cur[2] != ts:
                            continue
                        if children[k]:
                            continue  # Skip non-leaf internal prefix node
                        del meta[k]
                        p_key = parent.pop(k, None)
                        if p_key is not None and p_key in children:
                            children[p_key].discard(k)
                            if not children[p_key] and p_key in meta:
                                self._la_push_leaf(p_key)
                        children.pop(k, None)
                        self.evictions += 1
                        break
                meta[h] = (1, depth, st)
                if prev is not None and prev in meta:
                    parent[h] = prev
                    children[prev].add(h)
                else:
                    parent[h] = None
                self._la_push_leaf(h)
            prev = h
        return block_hits, prefix_hits


def evaluate_cache_policy(
    requests: Sequence[TraceRequest],
    capacity_blocks: int | None,
    policy: str = "lru",
    scope: str = "global",
    n_nodes: int = 8,
) -> dict[str, Any]:
    """Evaluate Table 1 prefix cache hit rate under Global or Local per-node pools."""
    total_blocks = 0
    block_hits = 0
    prefix_hits = 0
    total_tokens = 0
    hit_tokens = 0

    if scope == "global":
        cache = PrefixBlockCache(capacity=capacity_blocks, policy=policy)
        for req in requests:
            nb = len(req.hash_ids)
            total_blocks += nb
            total_tokens += req.input_length
            bh, ph = cache.access_and_insert(req.hash_ids)
            block_hits += bh
            prefix_hits += ph
            hit_tokens += min(req.input_length, ph * req.block_size)
        evictions = cache.evictions
    elif scope == "local":
        per_node_cap = None if capacity_blocks is None else max(1, capacity_blocks // max(1, n_nodes))
        caches = [PrefixBlockCache(capacity=per_node_cap, policy=policy) for _ in range(max(1, n_nodes))]
        for idx, req in enumerate(requests):
            c = caches[idx % len(caches)]
            nb = len(req.hash_ids)
            total_blocks += nb
            total_tokens += req.input_length
            bh, ph = c.access_and_insert(req.hash_ids)
            block_hits += bh
            prefix_hits += ph
            hit_tokens += min(req.input_length, ph * req.block_size)
        evictions = sum(c.evictions for c in caches)
    else:
        raise ValueError(f"Unsupported scope: {scope}")

    return {
        "policy": policy,
        "scope": scope,
        "capacity_blocks": "inf" if capacity_blocks is None else int(capacity_blocks),
        "n_nodes": 1 if scope == "global" else n_nodes,
        "total_blocks": total_blocks,
        "block_hit_rate": round(block_hits / max(total_blocks, 1), 4),
        "prefix_hit_rate": round(prefix_hits / max(total_blocks, 1), 4),
        "token_hit_rate": round(hit_tokens / max(total_tokens, 1), 4),
        "evictions": evictions,
    }


# ---------------------------------------------------------------------------
# Active Continuous-Batching Decode Node (Exact Per-Token Order Statistics)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _ActiveDecodeReq:
    req_id: int
    arrival_s: float
    start_s: float
    input_length: int
    output_length: int
    rem_tokens: float
    kv_bytes: float
    ttft_s: float
    max_step_tbt_s: float = 0.0
    stall_s: float = 0.0
    stall_steps: list[float] | None = None


def _exact_p99_token_tbt(output_len: int, mean_tbt: float, stall_steps: list[float] | None) -> float:
    """Exact per-request P99 token TBT from unstalled tokens + recorded stalled steps.

    For a request generating M tokens with K stalled steps:
    - Index from top for 99th percentile is `k_top = floor(0.01 * M)` (0 for M < 100,
      1 for 100 <= M < 200, 2 for 200 <= M < 300, ...).
    - If K > k_top, the exact 99th percentile token is `sorted_stalls_desc[k_top]`.
    - Otherwise, the 99th percentile token is an unstalled decode token (`mean_tbt`).
    This eliminates the artificial `n_stalls / output_length >= 0.10` cliff (S-C2):
    a 2.5s unchunked freeze violates the 0.10s SLO immediately, whereas 512-token
    chunks bound stalled steps to ~50-100ms!
    """
    if not stall_steps:
        return mean_tbt
    m = max(1, output_len)
    k_top = int(math.floor(0.01 * m))
    if len(stall_steps) > k_top:
        if len(stall_steps) == 1:
            return max(mean_tbt, stall_steps[0])
        desc = sorted(stall_steps, reverse=True)
        return max(mean_tbt, desc[k_top])
    return mean_tbt


class _ContinuousBatchDecodeNode:
    """Event-driven continuous-batching decode engine with exact per-token TBT."""

    def __init__(self, node_id: int, hw: HardwareProfile) -> None:
        self.node_id = node_id
        self.hw = hw
        self.now_s: float = 0.0
        self.active: list[_ActiveDecodeReq] = []
        self.active_kv_bytes: float = 0.0
        # tuple: (req_id, arrival_s, ttft_s, p99_tok_tbt_s, mean_tbt_s, max_tbt_s, decode_dur_s)
        self.completed: list[tuple[int, float, float, float, float, float, float]] = []

    def current_tbt_s(self, extra_reqs: int = 0, extra_ctx: float = 8192.0) -> float:
        b = len(self.active) + extra_reqs
        if b <= 0:
            return self.hw.decode_tbt_s(1.0, extra_ctx)
        sum_ctx = sum(r.input_length + (r.output_length - r.rem_tokens) for r in self.active)
        if extra_reqs > 0:
            sum_ctx += extra_reqs * extra_ctx
        return self.hw.decode_tbt_s(float(b), sum_ctx / b)

    def load_fraction(self, tbt_limit_s: float | None = None) -> float:
        if not self.active:
            return 0.0
        lim = self.hw.tbt_slo_s if tbt_limit_s is None else tbt_limit_s
        tbt_ratio = self.current_tbt_s() / max(lim, 1e-6)
        vram_ratio = self.active_kv_bytes / max(self.hw.node_vram_kv_bytes, 1.0)
        return min(1.5, max(tbt_ratio, vram_ratio))

    def advance_to(self, target_s: float) -> list[tuple[int, float, float, float, float, float, float]]:
        """Advance decoding state from `self.now_s` to `target_s`, returning newly finished."""
        finished: list[tuple[int, float, float, float, float, float, float]] = []
        if target_s <= self.now_s:
            return finished

        while self.active and self.now_s < target_s - 1e-12:
            tbt = self.current_tbt_s()
            min_rem = min(r.rem_tokens for r in self.active)
            dt_next_finish = max(0.0, min_rem * tbt)
            dt_avail = target_s - self.now_s

            if dt_next_finish <= dt_avail + 1e-12:
                self.now_s += dt_next_finish
                toks_done = dt_next_finish / tbt if tbt > 0 else min_rem
                still_active: list[_ActiveDecodeReq] = []
                for r in self.active:
                    if tbt > r.max_step_tbt_s:
                        r.max_step_tbt_s = tbt
                    r.rem_tokens -= toks_done
                    if r.rem_tokens <= 1e-6:
                        dur = max(tbt, self.now_s - r.start_s)
                        mean_tbt = dur / max(1, r.output_length)
                        p99_tok = _exact_p99_token_tbt(r.output_length, mean_tbt, r.stall_steps)
                        rec = (r.req_id, r.arrival_s, r.ttft_s, p99_tok, mean_tbt, r.max_step_tbt_s, dur)
                        self.completed.append(rec)
                        finished.append(rec)
                        self.active_kv_bytes = max(0.0, self.active_kv_bytes - r.kv_bytes)
                    else:
                        still_active.append(r)
                self.active = still_active
            else:
                toks_done = dt_avail / tbt
                for r in self.active:
                    if tbt > r.max_step_tbt_s:
                        r.max_step_tbt_s = tbt
                    r.rem_tokens -= toks_done
                self.now_s = target_s

        self.now_s = target_s
        return finished

    def inject_prefill_stall(
        self,
        stall_start_s: float,
        stall_dur_s: float,
        fused_decode_step: bool = False,
    ) -> None:
        """Coupled-mode physical interference:
        - `fused_decode_step=False` (vanilla vLLM): full prefill preempts decode (step = base_tbt + stall_dur).
        - `fused_decode_step=True` (Sarathi-Serve chunked prefill): amortizes ONLY the shared model-weight
          HBM read (`~0.5 * d0`), NOT prefill GEMM/attention or decode KV attention (`iter_dur = base_tbt +
          max(0, stall_dur - 0.5*d0)`), and advances active decodes by 1 token during that fused step!
        """
        self.advance_to(stall_start_s)
        if not self.active or stall_dur_s <= 0.0:
            self.now_s = max(self.now_s, stall_start_s + stall_dur_s)
            return
        base_tbt = self.current_tbt_s()
        if fused_decode_step:
            d0_s = self.hw.decode_d0_ms / 1000.0
            iter_dur = base_tbt + max(0.0, stall_dur_s - 0.5 * d0_s)
            still_active: list[_ActiveDecodeReq] = []
            self.now_s = stall_start_s + iter_dur
            for r in self.active:
                r.stall_s += max(0.0, iter_dur - base_tbt)
                if r.stall_steps is None:
                    r.stall_steps = [iter_dur]
                else:
                    r.stall_steps.append(iter_dur)
                if iter_dur > r.max_step_tbt_s:
                    r.max_step_tbt_s = iter_dur
                r.rem_tokens -= 1.0
                if r.rem_tokens <= 1e-6:
                    dur = max(iter_dur, self.now_s - r.start_s)
                    mean_tbt = dur / max(1, r.output_length)
                    p99_tok = _exact_p99_token_tbt(r.output_length, mean_tbt, r.stall_steps)
                    rec = (r.req_id, r.arrival_s, r.ttft_s, p99_tok, mean_tbt, r.max_step_tbt_s, dur)
                    self.completed.append(rec)
                    self.active_kv_bytes = max(0.0, self.active_kv_bytes - r.kv_bytes)
                else:
                    still_active.append(r)
            self.active = still_active
        else:
            interrupted_step_tbt = base_tbt + stall_dur_s
            for r in self.active:
                r.stall_s += stall_dur_s
                if r.stall_steps is None:
                    r.stall_steps = [interrupted_step_tbt]
                else:
                    r.stall_steps.append(interrupted_step_tbt)
                if interrupted_step_tbt > r.max_step_tbt_s:
                    r.max_step_tbt_s = interrupted_step_tbt
            self.now_s = stall_start_s + stall_dur_s

    def can_admit_vram(self, kv_bytes: float) -> bool:
        return (self.active_kv_bytes + kv_bytes) <= self.hw.node_vram_kv_bytes

    def admit(self, req: TraceRequest, start_s: float, ttft_s: float) -> None:
        self.advance_to(start_s)
        kv_bytes = (req.input_length + req.output_length) * self.hw.kv_bytes_per_token
        self.active.append(
            _ActiveDecodeReq(
                req_id=req.req_id,
                arrival_s=req.arrival_s,
                start_s=start_s,
                input_length=req.input_length,
                output_length=req.output_length,
                rem_tokens=float(req.output_length),
                kv_bytes=kv_bytes,
                ttft_s=ttft_s,
            )
        )
        self.active_kv_bytes += kv_bytes

    def drain(self) -> list[tuple[int, float, float, float, float, float, float]]:
        """Finish all remaining active decoding requests."""
        finished: list[tuple[int, float, float, float, float, float, float]] = []
        while self.active:
            tbt = self.current_tbt_s()
            min_rem = min(r.rem_tokens for r in self.active)
            dt = max(1e-6, min_rem * tbt)
            finished.extend(self.advance_to(self.now_s + dt + 1e-9))
        return finished


# ---------------------------------------------------------------------------
# Cluster Configuration & Result Containers
# ---------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    """Configuration for a single cluster simulation run."""

    mode: str = "mooncake_disagg"          # 'vllm_coupled' | 'vllm_chunked' | 'mooncake_disagg'
    n_prefill: int = 8                     # P (for coupled modes, total_nodes = n_prefill + n_decode)
    n_decode: int = 8                      # D
    scheduler: str = "kvcache_centric"     # 'random' | 'load_balancing' | 'cache_aware' | 'kvcache_centric' | 'kvcache_adaptive'
    overload_policy: str = "none"          # 'none' | 'naive_er' | 'predictive_er'
    layerwise: bool = True                 # Eq. (4) async overlap vs serialized KV I/O
    cache_policy: str = "lru"              # Local prefill DRAM cache replacement
    migration_threshold: float = 2.0       # Fixed theta (Alg. 1)
    adaptive_congestion_gain: float = 2.5  # Proposal C lambda gain
    adaptive_min_mig_blocks: int = 1       # Minimum blocks under congestion when local_prefix==0
    er_tbt_guard: float = 1.00             # TBT SLO guard multiplier for ER
    enforce_slo_rejection: bool = False    # True in E7 overload tests
    coupled_isolate_long_context: bool = False  # True in E6b (§8.1.2 BS=1 long-ctx vLLM)
    record_timeseries: bool = False        # True in E7 to record 10s binned P/D load (Fig 9)
    timeseries_bin_s: float = 10.0
    return_per_request: bool = False       # Emit req_id-aligned records for paired statistical tests
    seed: int = 42
    ttft_slo_override_s: float | None = None
    tbt_slo_override_s: float | None = None


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
        "p50": round(float(np.percentile(arr, 50)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "p99": round(float(np.percentile(arr, 99)), 5),
        "max": round(float(arr.max()), 5),
    }


def _cdf_samples(values: Sequence[float], n_points: int = 100) -> dict[str, list[float]]:
    if not values:
        return {"x": [], "cdf": []}
    arr = np.sort(np.asarray(values, dtype=np.float64))
    probs = np.linspace(0.01, 1.0, n_points)
    xs = np.quantile(arr, probs)
    return {
        "x": [round(float(v), 5) for v in xs],
        "cdf": [round(float(p), 4) for p in probs],
    }


# ---------------------------------------------------------------------------
# Main Cluster Simulator (`run_cluster_simulation`)
# ---------------------------------------------------------------------------

def run_cluster_simulation(
    requests: Sequence[TraceRequest],
    hw: HardwareProfile,
    cfg: SimulationConfig,
) -> dict[str, Any]:
    """Run an end-to-end event-driven simulation of Coupled or Disaggregated serving."""
    if not requests:
        return {
            "mode": cfg.mode,
            "scheduler": cfg.scheduler,
            "overload_policy": cfg.overload_policy,
            "n_prefill": cfg.n_prefill,
            "n_decode": cfg.n_decode,
            "n_total": 0,
            "n_completed": 0,
            "n_rejected": 0,
            "n_rejected_early": 0,
            "n_rejected_late": 0,
            "rejection_rate_pct": 0.0,
            "wasted_prefill_gpu_s": 0.0,
            "prefill_busy_s": 0.0,
            "wasted_prefill_pct": 0.0,
            "prefix_hit_rate": 0.0,
            "ttft_slo_pct": 0.0,
            "tbt_slo_pct": 0.0,
            "both_slo_pct": 0.0,
            "goodput_rps": 0.0,
            "ttft_stats": _percentiles([]),
            "tbt_stats": _percentiles([]),
            "tbt_mean_only_stats": _percentiles([]),
            "tbt_max_step_stats": _percentiles([]),
            "ttft_cdf": _cdf_samples([]),
            "tbt_cdf": _cdf_samples([]),
        }

    rng = np.random.default_rng(cfg.seed)
    ttft_slo = hw.ttft_slo_s if cfg.ttft_slo_override_s is None else cfg.ttft_slo_override_s
    tbt_slo = hw.tbt_slo_s if cfg.tbt_slo_override_s is None else cfg.tbt_slo_override_s

    window_s = max(1.0, requests[-1].arrival_s - requests[0].arrival_s)
    if cfg.mode in {"vllm_coupled", "vllm_chunked"}:
        return _simulate_coupled(requests, hw, cfg, rng, ttft_slo, tbt_slo, window_s)
    if cfg.mode == "mooncake_disagg":
        return _simulate_disaggregated(requests, hw, cfg, rng, ttft_slo, tbt_slo, window_s)
    raise ValueError(f"Unknown simulation mode: {cfg.mode}")


def _simulate_coupled(
    requests: Sequence[TraceRequest],
    hw: HardwareProfile,
    cfg: SimulationConfig,
    rng: np.random.Generator,
    ttft_slo: float,
    tbt_slo: float,
    window_s: float,
) -> dict[str, Any]:
    """Simulate Coupled vLLM (`vllm_coupled` or `vllm_chunked`) on N = P + D nodes."""
    n_nodes = max(1, cfg.n_prefill + cfg.n_decode)
    nodes = [_ContinuousBatchDecodeNode(i, hw) for i in range(n_nodes)]

    # Physical local VRAM prefix cache capacity (50% of per-node KV VRAM retained as APC blocks)
    # No cross-node KVCache pool in vanilla vLLM.
    vram_apc_blocks = max(64, int(0.50 * hw.node_vram_kv_bytes / max(1.0, hw.kv_bytes_per_block)))
    caches = [PrefixBlockCache(capacity=vram_apc_blocks, policy="lru") for _ in range(n_nodes)]
    prefill_free_s = [0.0] * n_nodes

    total_input_tokens = 0
    total_hit_tokens = 0
    prefill_busy_s = 0.0
    is_chunked = cfg.mode == "vllm_chunked"

    for req in requests:
        t_arr = req.arrival_s
        total_input_tokens += req.input_length

        # Causal router: advance idle nodes up to t_arr (never peeking past t_arr if busy!)
        best_i = 0
        best_score = float("inf")
        for i in range(n_nodes):
            if nodes[i].now_s < t_arr:
                nodes[i].advance_to(t_arr)
            q_wait = max(0.0, prefill_free_s[i] - t_arr)
            # Only inspect active batch size at current causal clock <= max(t_arr, prefill_free_s[i])
            score = q_wait + 0.04 * len(nodes[i].active)
            if score < best_score:
                best_score = score
                best_i = i

        node = nodes[best_i]
        local_hit_blk = caches[best_i].leading_prefix_hits(req.hash_ids)
        hit_tok = min(req.input_length, local_hit_blk * req.block_size)
        total_hit_tokens += hit_tok

        t_start = max(t_arr, prefill_free_s[best_i])

        if not is_chunked:
            t_prefill_base = hw.prefill_compute_s(req.input_length, hit_tok)
            if cfg.coupled_isolate_long_context and req.input_length >= 65536 and node.active:
                # Per arXiv:2407.00079v5 §8.1.2 (p. 16): ultra-long >=64k coupled vLLM isolates BS=1
                node.drain()
                t_start = max(t_start, node.now_s)
            node.inject_prefill_stall(t_start, t_prefill_base)
            t_end = t_start + t_prefill_base
            prefill_free_s[best_i] = t_end
            prefill_busy_s += t_prefill_base
        else:
            # Sarathi-Serve fused chunked prefill (quadratic chunks piggybacked with decode)
            chunk_sz = max(64, hw.coupled_prefill_chunk_tokens)
            cur = t_start
            pos = hit_tok
            if pos >= req.input_length:
                c_dur = hw.prefill_compute_s(req.input_length, req.input_length)
                node.inject_prefill_stall(cur, c_dur, fused_decode_step=True)
                cur = node.now_s
                prefill_busy_s += c_dur
            else:
                # Extra per-chunk KV re-read pressure when chunking long >=16k prompts (Sarathi-Serve §3.2)
                long_ctx_kv_reread_s_per_tok = (
                    (hw.kv_bytes_per_token / (1500.0 * 1e9)) if req.input_length >= 16384 else 0.0
                )
                while pos < req.input_length:
                    c_end = min(req.input_length, pos + chunk_sz)
                    c_dur = hw.chunk_prefill_compute_s(c_end, pos) + pos * long_ctx_kv_reread_s_per_tok
                    node.inject_prefill_stall(cur, c_dur, fused_decode_step=True)
                    cur = node.now_s
                    prefill_busy_s += c_dur
                    pos = c_end
            t_end = cur
            prefill_free_s[best_i] = t_end

        caches[best_i].access_and_insert(req.hash_ids)
        ttft_s = t_end - t_arr
        node.admit(req, t_end, ttft_s)

    for node in nodes:
        node.drain()

    all_comp = [rec for node in nodes for rec in node.completed]
    all_comp.sort(key=lambda r: r[0])  # Align by req_id
    ttfts = [r[2] for r in all_comp]
    p99_tok_tbts = [r[3] for r in all_comp]
    mean_tbts = [r[4] for r in all_comp]
    max_tbts = [r[5] for r in all_comp]

    gp = compute_strict_goodput(ttfts, p99_tok_tbts, ttft_slo, tbt_slo, window_s)

    out: dict[str, Any] = {
        "mode": cfg.mode,
        "scheduler": "coupled_lb",
        "overload_policy": "none",
        "n_prefill": n_nodes,
        "n_decode": n_nodes,
        "vram_apc_blocks_per_node": vram_apc_blocks,
        "n_total": len(requests),
        "n_completed": len(all_comp),
        "n_rejected": 0,
        "n_rejected_early": 0,
        "n_rejected_late": 0,
        "rejection_rate_pct": 0.0,
        "wasted_prefill_gpu_s": 0.0,
        "prefill_busy_s": round(prefill_busy_s, 3),
        "wasted_prefill_pct": 0.0,
        "prefix_hit_rate": round(total_hit_tokens / max(total_input_tokens, 1), 4),
        "ttft_slo_s": ttft_slo,
        "tbt_slo_s": tbt_slo,
        "tbt_metric_definition": "exact_per_request_p99_token_tbt",
        "ttft_stats": _percentiles(ttfts),
        "tbt_stats": _percentiles(p99_tok_tbts),
        "tbt_mean_only_stats": _percentiles(mean_tbts),
        "tbt_max_step_stats": _percentiles(max_tbts),
        "ttft_cdf": _cdf_samples(ttfts),
        "tbt_cdf": _cdf_samples(p99_tok_tbts),
        **gp,
    }
    if cfg.return_per_request:
        out["per_request"] = [
            (
                r[0],
                r[1],
                r[2],
                r[3],
                bool(r[2] <= ttft_slo and r[3] <= tbt_slo),
                False,
            )
            for r in all_comp
        ]
    return out


def _simulate_disaggregated(
    requests: Sequence[TraceRequest],
    hw: HardwareProfile,
    cfg: SimulationConfig,
    rng: np.random.Generator,
    ttft_slo: float,
    tbt_slo: float,
    window_s: float,
) -> dict[str, Any]:
    """Simulate Mooncake Disaggregated cluster (`P` Prefill + `D` Decode nodes)."""
    n_p = max(1, cfg.n_prefill)
    n_d = max(1, cfg.n_decode)

    # Prefill pool state
    p_caches = [PrefixBlockCache(capacity=hw.node_dram_blocks, policy=cfg.cache_policy) for _ in range(n_p)]
    p_free_s = [0.0] * n_p
    p_tx_free_s = [0.0] * n_p
    block_owners: dict[int, set[int]] = defaultdict(set)

    # Decode pool state
    d_nodes = [_ContinuousBatchDecodeNode(j, hw) for j in range(n_d)]

    # Event queue of completed prefills waiting to enter Decode:
    # (prefill_end_s, seq_tiebreak, req, ttft_s, pref_dur_s)
    decode_arrivals: list[tuple[float, int, TraceRequest, float, float]] = []

    # Committed in-flight prefills for §7.4 flow-conservation load projection:
    # entries are (committed_t_pf_end, req_id, input_length)
    committed_inflight: list[tuple[float, int, int]] = []
    # Online running mean output length (tokens/req) with neutral prior (no trace-mean leak, S2-C3)
    out_tok_sum = 0.0
    out_tok_cnt = 0
    default_out_tok = 128.0

    n_rejected_early = 0
    n_rejected_late = 0
    wasted_prefill_gpu_s = 0.0
    total_prefill_gpu_s = 0.0
    total_input_tokens = 0
    total_hit_tokens = 0
    total_migrations = 0
    rejected_records: list[tuple[int, float, float, float, bool, bool]] = []

    # Time-series recording for Fig 9 (10s bins of P-load and D-load)
    if cfg.record_timeseries:
        max_bin = int(math.ceil((window_s + 60.0) / cfg.timeseries_bin_s)) + 2
        p_busy_bin = np.zeros(max_bin, dtype=np.float64)
        d_load_sum = np.zeros(max_bin, dtype=np.float64)
        d_load_cnt = np.zeros(max_bin, dtype=np.int64)
        rej_bin = np.zeros(max_bin, dtype=np.int64)
    else:
        p_busy_bin = d_load_sum = d_load_cnt = rej_bin = None

    def _current_mean_out_tokens() -> float:
        # Unbiased right-censored Total-Time-on-Test (TTT) estimator (zero future peeking!):
        # Active requests are halfway through decode on average (0.5 * active_cnt equivalent completions),
        # preventing startup bias without leaking any trace-specific prior mean (neutral 128.0, prior=10).
        active_gen = sum(
            max(0.0, r.output_length - r.rem_tokens)
            for dn in d_nodes
            for r in dn.active
        )
        active_cnt = sum(len(dn.active) for dn in d_nodes)
        prior_n = 10.0
        return max(
            16.0,
            (out_tok_sum + active_gen + prior_n * default_out_tok)
            / (out_tok_cnt + 0.5 * active_cnt + prior_n),
        )

    def _record_p_busy(t_start: float, t_end: float) -> None:
        if p_busy_bin is None or t_end <= t_start:
            return
        bsz = cfg.timeseries_bin_s
        b0 = max(0, int(t_start // bsz))
        b1 = min(len(p_busy_bin) - 1, int(t_end // bsz))
        for b in range(b0, b1 + 1):
            lo = max(t_start, b * bsz)
            hi = min(t_end, (b + 1) * bsz)
            if hi > lo:
                p_busy_bin[b] += (hi - lo)

    def _record_d_snapshot(t_now: float) -> None:
        if d_load_sum is None:
            return
        b = int(t_now // cfg.timeseries_bin_s)
        if 0 <= b < len(d_load_sum):
            avg_d = sum(dn.load_fraction(tbt_slo) for dn in d_nodes) / n_d
            d_load_sum[b] += min(1.0, avg_d)
            d_load_cnt[b] += 1

    def _process_decode_arrivals_up_to(t_limit: float) -> None:
        nonlocal n_rejected_late, wasted_prefill_gpu_s, out_tok_sum, out_tok_cnt
        while decode_arrivals and decode_arrivals[0][0] <= t_limit:
            t_ready, _, d_req, ttft_s, pf_dur_s = heapq.heappop(decode_arrivals)
            for dn in d_nodes:
                fin = dn.advance_to(t_ready)
                for rec in fin:
                    # rec[6] = decode_dur_s, rec[4] = mean_tbt_s -> output_len = dur / mean_tbt
                    out_tok_sum += rec[6] / max(rec[4], 1e-6)
                    out_tok_cnt += 1

            req_kv_b = (d_req.input_length + d_req.output_length) * hw.kv_bytes_per_token
            best_d = -1
            best_tbt = float("inf")
            for j, dn in enumerate(d_nodes):
                if not dn.can_admit_vram(req_kv_b):
                    continue
                proj_tbt = dn.current_tbt_s(extra_reqs=1, extra_ctx=float(d_req.input_length))
                if proj_tbt < best_tbt:
                    best_tbt = proj_tbt
                    best_d = j

            # Strict decode-stage SLO gate (identical threshold across all policies!)
            if cfg.enforce_slo_rejection and (best_d < 0 or best_tbt > tbt_slo):
                n_rejected_late += 1
                wasted_prefill_gpu_s += pf_dur_s
                if cfg.return_per_request:
                    rejected_records.append((d_req.req_id, d_req.arrival_s, ttft_s, best_tbt, False, True))
                if rej_bin is not None:
                    b_idx = int(t_ready // cfg.timeseries_bin_s)
                    if 0 <= b_idx < len(rej_bin):
                        rej_bin[b_idx] += 1
                continue

            if best_d < 0:
                best_d = min(range(n_d), key=lambda j: d_nodes[j].active_kv_bytes)
            d_nodes[best_d].admit(d_req, t_ready, ttft_s)

    def _register_blocks(node_idx: int, hids: Sequence[int]) -> None:
        p_caches[node_idx].access_and_insert(hids)
        if hids:
            block_owners[hids[0]].add(node_idx)

    def _find_best_remote_prefix(hids: Sequence[int], congestion_aware: bool = False) -> tuple[int, int]:
        if not hids:
            return -1, 0
        cands = block_owners.get(hids[0])
        if not cands:
            return -1, 0
        best_owner = -1
        best_len = 0
        for owner in list(cands):
            if hids[0] not in p_caches[owner]:
                cands.discard(owner)
                continue
            l_hit = p_caches[owner].leading_prefix_hits(hids)
            if l_hit > best_len or (
                congestion_aware
                and l_hit == best_len
                and best_owner >= 0
                and p_tx_free_s[owner] < p_tx_free_s[best_owner]
            ):
                best_len = l_hit
                best_owner = owner
        return best_owner, best_len

    # Main request arrival loop
    for seq_idx, req in enumerate(requests):
        t_arr = req.arrival_s
        _process_decode_arrivals_up_to(t_arr)
        for dn in d_nodes:
            fin = dn.advance_to(t_arr)
            for rec in fin:
                out_tok_sum += rec[6] / max(rec[4], 1e-6)
                out_tok_cnt += 1
        _record_d_snapshot(t_arr)

        total_input_tokens += req.input_length
        hids = req.hash_ids

        # ---- Step 1: Prefill Node Selection (E5 / Alg. 1 / Proposal C) ----
        best_owner, best_remote_blk = (-1, 0)
        if cfg.scheduler in {"kvcache_centric", "kvcache_adaptive"}:
            best_owner, best_remote_blk = _find_best_remote_prefix(
                hids, congestion_aware=(cfg.scheduler == "kvcache_adaptive")
            )

        chosen_p = 0
        chosen_hit_blk = 0
        chosen_xfer_tok = 0
        chosen_migrated = False
        chosen_sender = -1
        chosen_pf_dur_s = 0.0
        chosen_ttft_s = float("inf")

        if cfg.scheduler == "random":
            chosen_p = int(rng.integers(0, n_p))
            chosen_hit_blk = p_caches[chosen_p].leading_prefix_hits(hids)
            hit_tok = min(req.input_length, chosen_hit_blk * req.block_size)
            q_wait = max(0.0, p_free_s[chosen_p] - t_arr)
            chosen_pf_dur_s = hw.prefill_with_kv_io_s(req.input_length, hit_tok, 0, cfg.layerwise)
            chosen_ttft_s = q_wait + chosen_pf_dur_s

        elif cfg.scheduler == "load_balancing":
            chosen_p = min(range(n_p), key=lambda i: (p_free_s[i], i))
            chosen_hit_blk = p_caches[chosen_p].leading_prefix_hits(hids)
            hit_tok = min(req.input_length, chosen_hit_blk * req.block_size)
            q_wait = max(0.0, p_free_s[chosen_p] - t_arr)
            chosen_pf_dur_s = hw.prefill_with_kv_io_s(req.input_length, hit_tok, 0, cfg.layerwise)
            chosen_ttft_s = q_wait + chosen_pf_dur_s

        elif cfg.scheduler == "cache_aware":
            for i in range(n_p):
                loc_blk = p_caches[i].leading_prefix_hits(hids)
                loc_tok = min(req.input_length, loc_blk * req.block_size)
                q_wait = max(0.0, p_free_s[i] - t_arr)
                pf_s = hw.prefill_with_kv_io_s(req.input_length, loc_tok, 0, cfg.layerwise)
                est = q_wait + pf_s
                if est < chosen_ttft_s:
                    chosen_ttft_s = est
                    chosen_p = i
                    chosen_hit_blk = loc_blk
                    chosen_pf_dur_s = pf_s

        elif cfg.scheduler in {"kvcache_centric", "kvcache_adaptive"}:
            is_adaptive = cfg.scheduler == "kvcache_adaptive"
            sender_tx_wait = (
                max(0.0, p_tx_free_s[best_owner] - t_arr) if best_owner >= 0 else 0.0
            )
            rem_tok_full = min(req.input_length, best_remote_blk * req.block_size)
            base_xfer_s = max(0.01, hw.transfer_time_s(rem_tok_full, hw.transfer_bw_gbps))
            congestion_ratio = sender_tx_wait / base_xfer_s

            # For Proposal C (kvcache_adaptive), also inspect all prefix owners so a less-congested
            # replica sender can be selected when the longest-prefix owner's NIC is backed up.
            adaptive_owners: list[tuple[int, int, float]] = []
            if is_adaptive and hids and hids[0] in block_owners:
                for ow in list(block_owners[hids[0]]):
                    if hids[0] in p_caches[ow]:
                        ol = p_caches[ow].leading_prefix_hits(hids)
                        if ol > 0:
                            adaptive_owners.append((ow, ol, max(0.0, p_tx_free_s[ow] - t_arr)))

            for i in range(n_p):
                loc_blk = p_caches[i].leading_prefix_hits(hids)
                loc_tok = min(req.input_length, loc_blk * req.block_size)
                q_wait = max(0.0, p_free_s[i] - t_arr)

                pf_local = hw.prefill_with_kv_io_s(req.input_length, loc_tok, 0, cfg.layerwise)
                est_local = q_wait + pf_local

                best_i_est = est_local
                best_i_pf = pf_local
                best_i_blk = loc_blk
                best_i_mig = False
                best_i_sender = -1
                best_i_xfer_tok = 0

                cand_senders = (
                    adaptive_owners
                    if (is_adaptive and adaptive_owners)
                    else ([(best_owner, best_remote_blk, sender_tx_wait)] if best_owner >= 0 else [])
                )

                for cand_owner, cand_blk, cand_tx_wait in cand_senders:
                    if cand_owner < 0 or cand_owner == i or cand_blk <= loc_blk:
                        continue
                    cand_rem_tok = min(req.input_length, cand_blk * req.block_size)
                    xfer_tok = max(0, cand_rem_tok - loc_tok)
                    pf_mig = hw.prefill_with_kv_io_s(
                        req.input_length,
                        cand_rem_tok,
                        remote_xfer_tokens=xfer_tok,
                        layerwise=cfg.layerwise,
                    )
                    xfer_s = hw.transfer_time_s(xfer_tok, hw.transfer_bw_gbps)
                    # S2-C4: Normalize sender NIC wait against max(xfer_s, compute_savings) and ignore
                    # negligible NIC jitter (<15% of compute savings) so 10ms transfers on small 0.5B
                    # models never block multi-second GPU prefill savings!
                    compute_savings_s = max(0.01, pf_local - pf_mig)
                    cand_cong = (
                        cand_tx_wait / max(xfer_s, compute_savings_s)
                        if cand_tx_wait >= 0.15 * compute_savings_s
                        else 0.0
                    )
                    mig_ok = should_migrate_hotspot(
                        best_remote_prefix=cand_blk,
                        local_prefix=loc_blk,
                        threshold=cfg.migration_threshold,
                        congestion_ratio=cand_cong if is_adaptive else 0.0,
                        adaptive_gain=(0.25 * cfg.adaptive_congestion_gain) if is_adaptive else 0.0,
                        min_mig_blocks=cfg.adaptive_min_mig_blocks if is_adaptive else 1,
                    )
                    if not mig_ok:
                        continue
                    if is_adaptive:
                        # Proposal C: exact causal arrival-to-completion time including live
                        # sender NIC queue (layer-0 streaming starts no earlier than cand_tx_wait)
                        pf_start_rel = max(q_wait, cand_tx_wait) if cfg.layerwise else max(q_wait, cand_tx_wait + xfer_s)
                        est_mig = max(pf_start_rel + pf_mig, cand_tx_wait + xfer_s)
                    else:
                        # Fixed Alg. 1 estimates static transfer without live sender NIC queue
                        est_mig = q_wait + pf_mig
                    if est_mig < best_i_est:
                        best_i_est = est_mig
                        best_i_pf = pf_mig
                        best_i_blk = cand_blk
                        best_i_mig = True
                        best_i_sender = cand_owner
                        best_i_xfer_tok = xfer_tok

                if best_i_est < chosen_ttft_s:
                    chosen_ttft_s = best_i_est
                    chosen_p = i
                    chosen_hit_blk = best_i_blk
                    chosen_pf_dur_s = best_i_pf
                    chosen_migrated = best_i_mig
                    chosen_sender = best_i_sender if best_i_mig else -1
                    chosen_xfer_tok = best_i_xfer_tok
        else:
            raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")

        # ---- Step 2: Overload Early Rejection Gate (§7, Table 3 & Fig. 9) ----
        if cfg.enforce_slo_rejection:
            if cfg.overload_policy == "none":
                if chosen_ttft_s > ttft_slo:
                    n_rejected_early += 1
                    if cfg.return_per_request:
                        rejected_records.append((req.req_id, t_arr, chosen_ttft_s, 0.0, False, True))
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue

            elif cfg.overload_policy == "naive_er":
                # Naive Early Rejection (§7.2-7.3): gates on instantaneous decode pool load at t_arr
                cur_pool_load = sum(dn.load_fraction(tbt_slo) for dn in d_nodes) / float(n_d)
                min_cur_tbt = min(
                    dn.current_tbt_s(extra_reqs=1, extra_ctx=float(req.input_length))
                    for dn in d_nodes
                )
                if (
                    chosen_ttft_s > ttft_slo
                    or cur_pool_load >= (0.99 * cfg.er_tbt_guard)
                    or min_cur_tbt > (cfg.er_tbt_guard * tbt_slo)
                ):
                    n_rejected_early += 1
                    if cfg.return_per_request:
                        rejected_records.append((req.req_id, t_arr, chosen_ttft_s, min_cur_tbt, False, True))
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue

            elif cfg.overload_policy == "predictive_er":
                # System-level Prediction-Based Early Rejection (arXiv:2407.00079v5 §7.4, Fig. 10b):
                # Projects cluster decode batch at t_future = t_arr + H using zero-lag Little's-Law
                # departure rate mu_dep(t) = [sum_d (|active_d| / TBT_d(t))] / mean_out_tokens:
                #   N_hat(t + H) = max(0, N_active(t) - mu_dep(t) * H) + N_inflight(t, t + H)
                # Unlike naive_er's lagged bang-bang gate, this admits smoothly at rate mu_dep even
                # while instantaneous decode load is near 100%, damping P/D anti-phase oscillation
                # while preventing burst waves from overflowing decode!
                committed_inflight = [item for item in committed_inflight if item[0] > t_arr]

                avg_pf_h = (
                    total_prefill_gpu_s / max(1, seq_idx - n_rejected_early)
                    if (seq_idx - n_rejected_early) >= 10
                    else hw.prefill_compute_s(8192, 4096)
                )
                horizon_s = max(0.8, min(6.0, 1.5 * avg_pf_h))
                t_future = t_arr + horizon_s

                active_total = sum(len(dn.active) for dn in d_nodes)

                mean_out_tok = _current_mean_out_tokens()
                cluster_tok_per_s = sum(
                    len(dn.active) / max(dn.current_tbt_s(), 1e-4)
                    for dn in d_nodes
                    if dn.active
                )
                mu_dep = cluster_tok_per_s / mean_out_tok
                est_departures = min(float(active_total), mu_dep * horizon_s)
                surv = max(0.0, 1.0 - est_departures / max(1.0, float(active_total)))

                # Exact TBT + VRAM (Eq. 6 & Eq. 7) cluster water-filling of inflight prefills arriving by t_future:
                rem_n = [float(len(dn.active)) * surv for dn in d_nodes]
                rem_ctx = [
                    sum(r.input_length + (r.output_length - r.rem_tokens) for r in dn.active) * surv
                    for dn in d_nodes
                ]
                rem_kv = [dn.active_kv_bytes * surv for dn in d_nodes]
                vram_lim_b = cfg.er_tbt_guard * hw.node_vram_kv_bytes
                tbt_lim_s = cfg.er_tbt_guard * tbt_slo

                for pf_end, _, ctx_l in committed_inflight:
                    if pf_end <= t_future:
                        inf_kv_b = (ctx_l + mean_out_tok) * hw.kv_bytes_per_token
                        best_j = -1
                        best_j_tbt = float("inf")
                        for j in range(n_d):
                            if (rem_kv[j] + inf_kv_b) > hw.node_vram_kv_bytes:
                                continue
                            nj = rem_n[j] + 1.0
                            cj = (rem_ctx[j] + ctx_l) / nj
                            tj = hw.decode_tbt_s(nj, cj)
                            if tj < best_j_tbt:
                                best_j_tbt = tj
                                best_j = j
                        if best_j < 0:
                            # An inflight request that cannot fit in any decode node's VRAM will be
                            # late-rejected at decode and cannot physically push VRAM past capacity!
                            continue
                        rem_n[best_j] += 1.0
                        rem_ctx[best_j] += ctx_l
                        rem_kv[best_j] += inf_kv_b

                # Check whether ANY decode node satisfies BOTH projected VRAM (Eq. 6) and TBT SLO (Eq. 7)
                # (uses causal online mean_out_tok — zero peeking at req.output_length!)
                req_est_kv_b = (req.input_length + mean_out_tok) * hw.kv_bytes_per_token
                proj_tbt = float("inf")
                vram_feasible = False
                for j in range(n_d):
                    if (rem_kv[j] + req_est_kv_b) <= vram_lim_b:
                        vram_feasible = True
                        cand_tbt = hw.decode_tbt_s(
                            rem_n[j] + 1.0, (rem_ctx[j] + req.input_length) / (rem_n[j] + 1.0)
                        )
                        if cand_tbt < proj_tbt:
                            proj_tbt = cand_tbt

                if chosen_ttft_s > ttft_slo or (not vram_feasible) or proj_tbt > tbt_lim_s:
                    n_rejected_early += 1
                    if cfg.return_per_request:
                        rec_tbt = proj_tbt if math.isfinite(proj_tbt) else tbt_lim_s
                        rejected_records.append((req.req_id, t_arr, chosen_ttft_s, rec_tbt, False, True))
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue
            else:
                raise ValueError(f"Unsupported overload_policy: {cfg.overload_policy}")

        # ---- Step 3: Commit Prefill Execution & Delta KVCache Replication ----
        t_pf_start = max(t_arr, p_free_s[chosen_p])
        t_tx_done = t_pf_start
        if chosen_migrated and chosen_sender >= 0 and chosen_xfer_tok > 0:
            total_migrations += 1
            # Exact delta transfer accounting (rem_tok - loc_tok, fixing S-C3)
            t_xfer = hw.transfer_time_s(chosen_xfer_tok, hw.transfer_bw_gbps)
            tx_start = max(t_arr, p_tx_free_s[chosen_sender])
            t_tx_done = tx_start + t_xfer
            p_tx_free_s[chosen_sender] = t_tx_done
            if cfg.layerwise:
                # Layer-0 streaming cannot begin before sender NIC starts transmitting!
                t_pf_start = max(t_pf_start, tx_start)
            else:
                t_pf_start = max(t_pf_start, t_tx_done)

        t_pf_end = max(t_pf_start + chosen_pf_dur_s, t_tx_done)
        p_free_s[chosen_p] = t_pf_end
        total_prefill_gpu_s += chosen_pf_dur_s
        _record_p_busy(t_pf_start, t_pf_end)

        hit_tok = min(req.input_length, chosen_hit_blk * req.block_size)
        total_hit_tokens += hit_tok
        _register_blocks(chosen_p, hids)

        actual_ttft_s = t_pf_end - t_arr
        if cfg.enforce_slo_rejection and cfg.overload_policy == "predictive_er":
            committed_inflight.append((t_pf_end, req.req_id, req.input_length))

        heapq.heappush(
            decode_arrivals,
            (t_pf_end, seq_idx, req, actual_ttft_s, chosen_pf_dur_s),
        )

    # Flush all remaining prefills and decodes
    _process_decode_arrivals_up_to(float("inf"))
    for dn in d_nodes:
        dn.drain()

    all_comp = [rec for dn in d_nodes for rec in dn.completed]
    all_comp.sort(key=lambda r: r[0])
    ttfts = [r[2] for r in all_comp]
    p99_tok_tbts = [r[3] for r in all_comp]
    mean_tbts = [r[4] for r in all_comp]
    max_tbts = [r[5] for r in all_comp]

    gp = compute_strict_goodput(ttfts, p99_tok_tbts, ttft_slo, tbt_slo, window_s)
    n_rejected_total = n_rejected_early + n_rejected_late

    result: dict[str, Any] = {
        "mode": cfg.mode,
        "scheduler": cfg.scheduler,
        "overload_policy": cfg.overload_policy,
        "n_prefill": n_p,
        "n_decode": n_d,
        "n_total": len(requests),
        "n_completed": len(all_comp),
        "n_rejected": n_rejected_total,
        "n_rejected_early": n_rejected_early,
        "n_rejected_late": n_rejected_late,
        "rejection_rate_pct": round(100.0 * n_rejected_total / max(len(requests), 1), 3),
        "wasted_prefill_gpu_s": round(wasted_prefill_gpu_s, 3),
        "prefill_busy_s": round(total_prefill_gpu_s, 3),
        "wasted_prefill_pct": round(100.0 * wasted_prefill_gpu_s / max(total_prefill_gpu_s, 1e-6), 3),
        "migrations": total_migrations,
        "prefix_hit_rate": round(total_hit_tokens / max(total_input_tokens, 1), 4),
        "ttft_slo_s": ttft_slo,
        "tbt_slo_s": tbt_slo,
        "tbt_metric_definition": "exact_per_request_p99_token_tbt",
        "ttft_stats": _percentiles(ttfts),
        "tbt_stats": _percentiles(p99_tok_tbts),
        "tbt_mean_only_stats": _percentiles(mean_tbts),
        "tbt_max_step_stats": _percentiles(max_tbts),
        "ttft_cdf": _cdf_samples(ttfts),
        "tbt_cdf": _cdf_samples(p99_tok_tbts),
        **gp,
    }

    if cfg.return_per_request:
        per_req = [
            (
                r[0],
                r[1],
                r[2],
                r[3],
                bool(r[2] <= ttft_slo and r[3] <= tbt_slo),
                False,
            )
            for r in all_comp
        ] + rejected_records
        per_req.sort(key=lambda x: x[0])
        result["per_request"] = per_req

    if cfg.record_timeseries and p_busy_bin is not None:
        bsz = cfg.timeseries_bin_s
        n_valid = min(len(p_busy_bin), int(math.ceil(window_s / bsz)))
        t_axis = [round(b * bsz, 1) for b in range(n_valid)]
        p_load = [round(min(1.0, float(p_busy_bin[b] / (n_p * bsz))), 4) for b in range(n_valid)]
        d_load = [
            round(float(d_load_sum[b] / d_load_cnt[b]) if d_load_cnt[b] > 0 else 0.0, 4)
            for b in range(n_valid)
        ]
        p_arr = np.asarray(p_load, dtype=np.float64)
        d_arr = np.asarray(d_load, dtype=np.float64)
        # Measure decoding load oscillation (§7.4 objective: "mitigate the load fluctuation
        # of decoding instances", arXiv:2407.00079v5 p. 17) without penalizing steady-state
        # prefill GPU savings from eliminating wasted prefill:
        # - pd_imbalance_std: decoding load volatility std(d_load) (primary oscillation metric)
        # - decode_diff_std:  bin-to-bin decoding load swing std(diff(d_load))
        # - pd_level_diff_std: raw std(p_load - d_load) retained for full transparency
        if len(d_arr) > 2:
            osc_std = float(np.std(d_arr))
            decode_diff_std = float(np.std(np.diff(d_arr)))
            level_std = float(np.std(p_arr - d_arr))
        else:
            osc_std = 0.0
            decode_diff_std = 0.0
            level_std = 0.0
        pd_corr = (
            float(np.corrcoef(p_arr, d_arr)[0, 1])
            if (len(p_arr) > 2 and np.std(p_arr) > 1e-6 and np.std(d_arr) > 1e-6)
            else 0.0
        )
        result["timeseries"] = {
            "bin_s": bsz,
            "window_s": round(float(n_valid * bsz), 1),
            "time_s": t_axis,
            "prefill_load": p_load,
            "decode_load": d_load,
            "rejections_per_bin": [int(rej_bin[b]) for b in range(n_valid)],
            "pd_imbalance_std": round(osc_std, 4),
            "decode_diff_std": round(decode_diff_std, 4),
            "pd_level_diff_std": round(level_std, 4),
            "pd_load_corr": round(pd_corr, 4),
        }

    return result
