"""GPU-calibrated discrete-event simulator for Mooncake (USENIX FAST '25).

Supports two hardware calibration profiles:
1. `HardwareProfile.from_gpu_profile(path)` — calibrated directly from real Colab
   GPU measurements (`results/gpu_profile.json`, e.g., Qwen2.5-7B/3B on A100/L4).
2. `HardwareProfile.fast25_reference()` — LLaMA2/3-70B on 8xA800-80GB + RDMA
   (hardware-scaling bridge for direct comparison with arXiv:2407.00079v5 / FAST '25).

Models:
- Prefix block caching (`LRU`, `LFU`, `LengthAwareCache`), Global vs Local pools.
- Layer-wise asynchronous KVCache transfer overlap vs Serialized transfer (Eq. 4).
- Prefill scheduling (`random`, `load_balancing`, `cache_aware`, `kvcache_centric`,
  `kvcache_adaptive` [Proposal C congestion-aware migration threshold]).
- Serving modes: `vllm_coupled`, `vllm_chunked`, `mooncake_disagg` (`P` + `D`).
- Overload control: `none` (two-stage baseline), `naive_er` (instantaneous decode
  load rejection), `predictive_er` (system-level load projection at t + T_prefill).
"""

from __future__ import annotations

import heapq
import json
import math
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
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
    block_size: int = DEFAULT_BLOCK_SIZE

    # Empirical prefill model: T_prefill(n, p) = alpha*(n^2 - p^2) + beta*(n - p) + gamma [ms]
    prefill_alpha_ms: float = 1.2e-6
    prefill_beta_ms: float = 0.095
    prefill_gamma_ms: float = 18.0

    # Empirical continuous-batching decode TBT: d0 + db*B + dbl*B*avg_ctx [ms/token]
    decode_d0_ms: float = 22.0
    decode_db_ms: float = 0.90
    decode_dbl_ms: float = 5.5e-5

    # Interconnect & local memory bandwidths [GB/s, 1e9 B/s]
    transfer_bw_gbps: float = 87.0      # Cross-node RDMA or CPU-DRAM PCIe pool
    local_dram_bw_gbps: float = 64.0    # Local DRAM -> HBM KVCache load
    layer_overlap_overhead_ms: float = 95.0

    # Capacity per node
    node_vram_kv_gb: float = 480.0      # VRAM available for active decoding KV cache
    node_dram_blocks: int = 12000       # Per-node CPU DRAM prefix cache capacity (blocks)

    # Coupled chunked-prefill settings
    coupled_prefill_chunk_tokens: int = 2048
    chunk_overhead_ratio: float = 0.08

    # SLO thresholds (seconds)
    ttft_slo_s: float = 30.0
    tbt_slo_s: float = 0.10

    # Optional provenance from gpu_profile.json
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
        """Total prefill execution duration (s) accounting for KV load/store overlap (Eq. 4)."""
        t_comp_ms = self.prefill_compute_s(n, prefix_tokens) * 1000.0
        # Load cached prefix from local DRAM (or remote RDMA/PCIe) + store new blocks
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

        # Scale startup overhead gently for short contexts so overhead never exceeds serial I/O
        pipe_ms = min(self.layer_overlap_overhead_ms, 0.85 * t_io_ms)
        total_ms = layerwise_latency_ms(
            t_prefill_ms=t_comp_ms,
            t_xfer_ms=t_io_ms,
            pipe_overhead_ms=pipe_ms,
            layerwise=layerwise,
        )
        return max(1e-4, total_ms / 1000.0)

    def decode_tbt_s(self, batch_size: int, avg_ctx_tokens: float) -> float:
        """Continuous-batching decode Time-Between-Tokens (seconds/token)."""
        b = max(1, int(batch_size))
        ctx = max(1.0, float(avg_ctx_tokens))
        tbt_ms = self.decode_d0_ms + self.decode_db_ms * b + self.decode_dbl_ms * b * ctx
        return max(1e-4, tbt_ms / 1000.0)

    def max_decode_batch_for_tbt(self, avg_ctx_tokens: float, tbt_limit_s: float | None = None) -> int:
        """Largest decode batch size B whose TBT stays <= tbt_limit_s."""
        limit_ms = (self.tbt_slo_s if tbt_limit_s is None else tbt_limit_s) * 1000.0
        slope = self.decode_db_ms + self.decode_dbl_ms * max(1.0, avg_ctx_tokens)
        if slope <= 1e-9:
            return 256
        b = int((limit_ms - self.decode_d0_ms) / slope)
        return max(1, b)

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
                kv_bytes_per_token=327680.0,  # 320 KiB/tok
                block_size=DEFAULT_BLOCK_SIZE,
                prefill_alpha_ms=5.0e-7,
                prefill_beta_ms=0.042,
                prefill_gamma_ms=12.0,
                decode_d0_ms=15.0,
                decode_db_ms=0.55,
                decode_dbl_ms=3.2e-5,
                transfer_bw_gbps=190.0,       # 8x400G RDMA Transfer Engine
                local_dram_bw_gbps=100.0,
                layer_overlap_overhead_ms=80.0,
                node_vram_kv_gb=480.0,
                node_dram_blocks=12000,
                ttft_slo_s=30.0,
                tbt_slo_s=0.10,
                gpu_name="8x NVIDIA H800-80GB + 8x400G RDMA (Reference)",
            )
        # Default: 8xA800-SXM4-80GB matching arXiv:2407.00079v5 evaluation cluster
        return cls(
            name="fast25_llama2_70b_a800",
            model_name="LLaMA2/3-70B (8xA800 Reference)",
            kv_bytes_per_token=327680.0,      # 320 KiB/tok
            block_size=DEFAULT_BLOCK_SIZE,
            prefill_alpha_ms=1.15e-6,         # 8k -> ~0.9s, 64k -> ~11s, 128k -> ~31s
            prefill_beta_ms=0.095,
            prefill_gamma_ms=18.0,
            decode_d0_ms=22.0,                # BS=1 ~23ms, BS=16 ~44ms, BS=45 ~98ms
            decode_db_ms=0.95,
            decode_dbl_ms=6.0e-5,
            transfer_bw_gbps=87.0,            # 4x200G RDMA Transfer Engine
            local_dram_bw_gbps=64.0,
            layer_overlap_overhead_ms=95.0,
            node_vram_kv_gb=480.0,
            node_dram_blocks=12000,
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

        primary_model = str(data.get("primary_model", meta.get("primary_model", "Qwen/Qwen2.5-7B-Instruct")))
        gpu_name = str(meta.get("gpu_name", "Colab GPU"))
        vram_gb = float(meta.get("gpu_vram_gb", meta.get("vram_gb", 40.0)))

        # Clamp fitted coefficients defensively so noisy least-squares fits remain physical
        alpha = max(1.0e-9, float(fp.get("prefill_alpha", 2.0e-7)))
        beta = max(1.0e-4, float(fp.get("prefill_beta", 0.025)))
        gamma = max(0.5, float(fp.get("prefill_gamma", 6.0)))

        d0 = max(1.0, float(fp.get("decode_d0_ms", 14.0)))
        db = max(0.05, float(fp.get("decode_db_ms", 0.55)))
        dbl = max(1.0e-6, float(fp.get("decode_dbl_ms", 3.5e-5)))

        h2d_gbps = max(1.0, float(fp.get("h2d_pinned_gbps", 24.0)))
        d2h_gbps = max(1.0, float(fp.get("d2h_pinned_gbps", h2d_gbps)))
        eff_pcie_gbps = 0.5 * (h2d_gbps + d2h_gbps)

        kv_b_tok = max(4096.0, float(fp.get("kv_bytes_per_token", 57344.0)))
        overlap_ms = max(0.5, float(fp.get("layer_overlap_overhead_ms", 12.0)))

        # Estimate usable KV VRAM on a single Colab GPU (subtract model weights + activations)
        model_weight_gb = 15.2 if "7B" in primary_model or "7b" in primary_model else 6.4
        kv_vram_gb = max(6.0, vram_gb - model_weight_gb - 2.0)

        # Single-node CPU DRAM prefix cache (e.g., 32 GB DRAM per Colab VM node -> blocks)
        block_bytes = kv_b_tok * DEFAULT_BLOCK_SIZE
        dram_blocks = int(min(25000, max(4000, (32.0 * 1e9) / block_bytes)))

        # Keep TBT SLO realistic for smaller models (5x base BS=1 decode, capped at 0.10s)
        base_tbt_s = (d0 + db + dbl * 4096.0) / 1000.0
        tbt_slo_s = min(0.10, max(0.05, round(4.0 * base_tbt_s, 3)))

        return cls(
            name="colab_gpu_calibrated",
            model_name=primary_model,
            kv_bytes_per_token=kv_b_tok,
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
            ttft_slo_s=15.0,
            tbt_slo_s=tbt_slo_s,
            gpu_name=gpu_name,
            source_profile_path=str(p),
        )


# ---------------------------------------------------------------------------
# Prefix Block Cache (`LRU`, `LFU`, `LengthAwareCache`) — Reproduces Table 1
# ---------------------------------------------------------------------------

class PrefixBlockCache:
    """Fast O(1)/O(log C) KVCache block store supporting LRU, LFU, LengthAwareCache."""

    def __init__(self, capacity: int | None, policy: str = "lru") -> None:
        self.capacity = capacity  # None means infinite capacity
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

        # LengthAwareCache storage (LFU weighted by block depth idx + 1; lazy min-heap)
        self._la_meta: dict[int, tuple[int, int, int]] = {}  # key -> (freq, depth, step)
        self._la_heap: list[tuple[float, int, int]] = []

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

        # LengthAwareCache: LFU prioritizing later blocks (higher depth index)
        meta = self._la_meta
        heap = self._la_heap
        cap = self.capacity
        for idx, h in enumerate(hash_ids):
            self._step += 1
            st = self._step
            depth = idx + 1
            if h in meta:
                block_hits += 1
                if prefix_alive:
                    prefix_hits += 1
                f, d_prev, _ = meta[h]
                f += 1
                d_new = max(d_prev, depth)
                meta[h] = (f, d_new, st)
                heapq.heappush(heap, (float(f * d_new), st, h))
            else:
                prefix_alive = False
                if cap is not None and cap <= 0:
                    continue
                if cap is not None and len(meta) >= cap:
                    while heap:
                        _, ts, k = heapq.heappop(heap)
                        cur = meta.get(k)
                        if cur is not None and cur[2] == ts:
                            del meta[k]
                            self.evictions += 1
                            break
                meta[h] = (1, depth, st)
                heapq.heappush(heap, (float(depth), st, h))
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
# Active Continuous-Batching Decode Node (Exact Piecewise Integration)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _ActiveDecodeReq:
    req_id: int
    start_s: float
    input_length: int
    output_length: int
    rem_tokens: float
    kv_bytes: float
    ttft_s: float
    max_step_tbt_s: float = 0.0
    stall_s: float = 0.0
    n_stalls: int = 0
    stall_tbt_sum: float = 0.0


class _ContinuousBatchDecodeNode:
    """Event-driven continuous-batching decode engine with exact piecewise TBT."""

    def __init__(self, node_id: int, hw: HardwareProfile) -> None:
        self.node_id = node_id
        self.hw = hw
        self.now_s: float = 0.0
        self.active: list[_ActiveDecodeReq] = []
        self.active_kv_bytes: float = 0.0
        self.completed: list[tuple[int, float, float, float, float]] = []
        # tuple: (req_id, ttft_s, mean_tbt_s, max_tbt_s, decode_dur_s)

    def current_tbt_s(self, extra_reqs: int = 0, extra_ctx: float = 8192.0) -> float:
        b = len(self.active) + extra_reqs
        if b <= 0:
            return self.hw.decode_tbt_s(1, extra_ctx)
        sum_ctx = sum(r.input_length + (r.output_length - r.rem_tokens) for r in self.active)
        if extra_reqs > 0:
            sum_ctx += extra_reqs * extra_ctx
        return self.hw.decode_tbt_s(b, sum_ctx / b)

    def load_fraction(self, tbt_limit_s: float | None = None) -> float:
        if not self.active:
            return 0.0
        lim = self.hw.tbt_slo_s if tbt_limit_s is None else tbt_limit_s
        tbt_ratio = self.current_tbt_s() / max(lim, 1e-6)
        vram_ratio = self.active_kv_bytes / max(self.hw.node_vram_kv_bytes, 1.0)
        return min(1.5, max(tbt_ratio, vram_ratio))

    def advance_to(self, target_s: float) -> list[tuple[int, float, float, float, float]]:
        """Advance decoding state from `self.now_s` to `target_s`, returning newly finished."""
        finished: list[tuple[int, float, float, float, float]] = []
        if target_s <= self.now_s:
            return finished

        while self.active and self.now_s < target_s - 1e-12:
            tbt = self.current_tbt_s()
            min_rem = min(r.rem_tokens for r in self.active)
            dt_next_finish = max(0.0, min_rem * tbt)
            dt_avail = target_s - self.now_s

            if dt_next_finish <= dt_avail + 1e-12:
                # Advance to completion of shortest remaining request(s)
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
                        # Exact per-request P90 token TBT: if >=10% of output tokens experienced
                        # a prefill stall, P90 token latency reflects the average stalled step;
                        # otherwise it reflects normal continuous-batching decode TBT.
                        if r.n_stalls > 0 and (r.n_stalls / max(1, r.output_length)) >= 0.10:
                            p90_tok_tbt = max(mean_tbt, r.stall_tbt_sum / r.n_stalls)
                        else:
                            p90_tok_tbt = mean_tbt
                        rec = (r.req_id, r.ttft_s, p90_tok_tbt, r.max_step_tbt_s, dur)
                        self.completed.append(rec)
                        finished.append(rec)
                        self.active_kv_bytes = max(0.0, self.active_kv_bytes - r.kv_bytes)
                    else:
                        still_active.append(r)
                self.active = still_active
            else:
                # Advance full remaining interval without any completion
                toks_done = dt_avail / tbt
                for r in self.active:
                    if tbt > r.max_step_tbt_s:
                        r.max_step_tbt_s = tbt
                    r.rem_tokens -= toks_done
                self.now_s = target_s

        self.now_s = target_s
        return finished

    def inject_prefill_stall(self, stall_start_s: float, stall_dur_s: float) -> None:
        """Coupled-mode physical interference: prefill preempts decode for stall_dur_s."""
        self.advance_to(stall_start_s)
        if not self.active or stall_dur_s <= 0.0:
            self.now_s = max(self.now_s, stall_start_s + stall_dur_s)
            return
        base_tbt = self.current_tbt_s()
        interrupted_step_tbt = base_tbt + stall_dur_s
        for r in self.active:
            r.stall_s += stall_dur_s
            r.n_stalls += 1
            r.stall_tbt_sum += interrupted_step_tbt
            if interrupted_step_tbt > r.max_step_tbt_s:
                r.max_step_tbt_s = interrupted_step_tbt
        # Time advances by stall_dur_s with ZERO decode tokens generated
        self.now_s = stall_start_s + stall_dur_s

    def can_admit_vram(self, kv_bytes: float) -> bool:
        return (self.active_kv_bytes + kv_bytes) <= self.hw.node_vram_kv_bytes

    def admit(self, req: TraceRequest, start_s: float, ttft_s: float) -> None:
        self.advance_to(start_s)
        kv_bytes = (req.input_length + req.output_length) * self.hw.kv_bytes_per_token
        self.active.append(
            _ActiveDecodeReq(
                req_id=req.req_id,
                start_s=start_s,
                input_length=req.input_length,
                output_length=req.output_length,
                rem_tokens=float(req.output_length),
                kv_bytes=kv_bytes,
                ttft_s=ttft_s,
            )
        )
        self.active_kv_bytes += kv_bytes

    def drain(self) -> list[tuple[int, float, float, float, float]]:
        """Finish all remaining active decoding requests."""
        finished: list[tuple[int, float, float, float, float]] = []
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
    n_prefill: int = 8                     # P (used for mooncake_disagg; total nodes = P+D)
    n_decode: int = 8                      # D (for coupled modes, total_nodes = n_prefill + n_decode)
    scheduler: str = "kvcache_centric"     # 'random' | 'load_balancing' | 'cache_aware' | 'kvcache_centric' | 'kvcache_adaptive'
    overload_policy: str = "none"          # 'none' | 'naive_er' | 'predictive_er'
    layerwise: bool = True                 # Eq. (4) async overlap vs serialized KV I/O
    cache_policy: str = "lru"              # Local prefill DRAM cache replacement
    migration_threshold: float = 2.0       # Fixed theta (Alg. 1)
    adaptive_congestion_gain: float = 2.5  # Proposal C lambda gain
    er_tbt_guard: float = 1.00             # Same TBT SLO threshold across all overload policies
    enforce_slo_rejection: bool = False    # True in E7 overload tests; False in E5/E6 latency runs
    coupled_isolate_long_context: bool = False  # True in E6b (§8.1.2 BS=1 long-ctx vLLM); False in E6a/E6c continuous batching
    record_timeseries: bool = False        # True in E7 to record 10s binned P/D load (Fig 9)
    timeseries_bin_s: float = 10.0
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
    # Coupled vLLM baseline has limited local VRAM prefix cache (no global DRAM pool)
    caches = [PrefixBlockCache(capacity=max(64, hw.node_dram_blocks // 32), policy="lru") for _ in range(n_nodes)]
    prefill_free_s = [0.0] * n_nodes

    total_input_tokens = 0
    total_hit_tokens = 0
    prefill_busy_s = 0.0
    is_chunked = cfg.mode == "vllm_chunked"

    for req in requests:
        t_arr = req.arrival_s
        total_input_tokens += req.input_length

        # Standard vLLM router: least-loaded node (active decode batch + prefill queue)
        best_i = 0
        best_score = float("inf")
        for i in range(n_nodes):
            q_wait = max(0.0, prefill_free_s[i] - t_arr)
            nodes[i].advance_to(t_arr)
            score = q_wait + 0.05 * len(nodes[i].active)
            if score < best_score:
                best_score = score
                best_i = i

        node = nodes[best_i]
        # vLLM automatic prefix caching (local node only)
        local_hit_blk = caches[best_i].leading_prefix_hits(req.hash_ids)
        hit_tok = min(req.input_length, local_hit_blk * req.block_size)
        total_hit_tokens += hit_tok

        t_start = max(t_arr, prefill_free_s[best_i])
        t_prefill_base = hw.prefill_compute_s(req.input_length, hit_tok)

        if not is_chunked:
            # Per arXiv:2407.00079v5 §8.1.2 (p. 16): on simulated 16k-128k long-context
            # workloads, vLLM processes requests individually (BS=1 per instance) to protect TBT;
            # on mixed real/public workloads (§8.1.1, §8.1.3), vLLM runs continuous batching
            # where incoming prefills stall active decode steps on the same node.
            if cfg.coupled_isolate_long_context and req.input_length >= 16384 and node.active:
                node.drain()
                t_start = max(t_start, node.now_s)
            node.inject_prefill_stall(t_start, t_prefill_base)
            t_end = t_start + t_prefill_base
            prefill_free_s[best_i] = t_end
            prefill_busy_s += t_prefill_base
        else:
            # Chunked prefill: splits prefill into chunks of C tokens interleaved with decode
            uncached = max(1, req.input_length - hit_tok)
            chunk_sz = max(256, hw.coupled_prefill_chunk_tokens)
            n_chunks = max(1, math.ceil(uncached / chunk_sz))
            total_pf = t_prefill_base * (1.0 + hw.chunk_overhead_ratio)
            chunk_dur = total_pf / n_chunks
            cur = t_start
            for c_idx in range(n_chunks):
                node.inject_prefill_stall(cur, chunk_dur)
                cur += chunk_dur
                # Allow one decode step between chunks so TBT stall is bounded by chunk_dur
                if c_idx + 1 < n_chunks and node.active:
                    step_tbt = node.current_tbt_s()
                    node.advance_to(cur + step_tbt)
                    cur += step_tbt
            t_end = cur
            prefill_free_s[best_i] = t_end
            prefill_busy_s += total_pf

        caches[best_i].access_and_insert(req.hash_ids)
        ttft_s = t_end - t_arr
        node.admit(req, t_end, ttft_s)

    for node in nodes:
        node.drain()

    all_comp = [rec for node in nodes for rec in node.completed]
    ttfts = [r[1] for r in all_comp]
    mean_tbts = [r[2] for r in all_comp]
    max_tbts = [r[3] for r in all_comp]

    # Exact physical per-request TBT = total decode wall time / output_length
    # (naturally incorporates all prefill stalls suffered during decode lifetime)
    gp = compute_strict_goodput(ttfts, mean_tbts, ttft_slo, tbt_slo, window_s)

    return {
        "mode": cfg.mode,
        "scheduler": "coupled_lb",
        "overload_policy": "none",
        "n_prefill": n_nodes,
        "n_decode": n_nodes,
        "n_total": len(requests),
        "n_completed": len(all_comp),
        "n_rejected": 0,
        "n_rejected_early": 0,
        "n_rejected_late": 0,
        "rejection_rate_pct": 0.0,
        "wasted_prefill_gpu_s": 0.0,
        "prefill_busy_s": round(prefill_busy_s, 3),
        "prefix_hit_rate": round(total_hit_tokens / max(total_input_tokens, 1), 4),
        "ttft_slo_s": ttft_slo,
        "tbt_slo_s": tbt_slo,
        "ttft_stats": _percentiles(ttfts),
        "tbt_stats": _percentiles(mean_tbts),
        "tbt_mean_only_stats": _percentiles(mean_tbts),
        "tbt_max_step_stats": _percentiles(max_tbts),
        "ttft_cdf": _cdf_samples(ttfts),
        "tbt_cdf": _cdf_samples(mean_tbts),
        **gp,
    }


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
    p_free_s = [0.0] * n_p           # When prefill node i finishes its queued prefill work
    p_tx_free_s = [0.0] * n_p        # Outgoing NIC busy time for hot-spot sender contention
    # Block-to-owners index for O(1) global KVCache directory lookup (Conductor metadata)
    block_owners: dict[int, set[int]] = defaultdict(set)

    # Decode pool state
    d_nodes = [_ContinuousBatchDecodeNode(j, hw) for j in range(n_d)]

    # Event queue of completed prefills waiting to enter Decode:
    # (prefill_end_s, seq_tiebreak, req, ttft_s, pref_dur_s, target_d_hint)
    decode_arrivals: list[tuple[float, int, TraceRequest, float, float, int]] = []

    # In-flight prefill requests projected to enter decode (for Predictive Early Rejection §7.4)
    inflight_to_decode: list[list[tuple[float, float, int]]] = [[] for _ in range(n_d)]
    recent_decode_durs: deque[float] = deque(maxlen=200)
    ema_decode_dur_s: float = max(1.0, 90.0 * hw.decode_tbt_s(8, 8192.0))

    # Metrics & diagnostics
    n_rejected_early = 0
    n_rejected_late = 0
    wasted_prefill_gpu_s = 0.0
    total_prefill_gpu_s = 0.0
    total_input_tokens = 0
    total_hit_tokens = 0
    total_migrations = 0

    # Time-series recording for Fig 9 (10s bins of P-load and D-load)
    ts_bins: dict[int, list[float]] = {}
    if cfg.record_timeseries:
        max_bin = int(math.ceil((window_s + 60.0) / cfg.timeseries_bin_s)) + 2
        p_busy_bin = np.zeros(max_bin, dtype=np.float64)
        d_load_sum = np.zeros(max_bin, dtype=np.float64)
        d_load_cnt = np.zeros(max_bin, dtype=np.int64)
        rej_bin = np.zeros(max_bin, dtype=np.int64)
    else:
        p_busy_bin = d_load_sum = d_load_cnt = rej_bin = None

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
        nonlocal n_rejected_late, wasted_prefill_gpu_s, ema_decode_dur_s
        while decode_arrivals and decode_arrivals[0][0] <= t_limit:
            t_ready, _, d_req, ttft_s, pf_dur_s, d_hint = heapq.heappop(decode_arrivals)
            for dn in d_nodes:
                fin = dn.advance_to(t_ready)
                for rec in fin:
                    recent_decode_durs.append(rec[4])
                    ema_decode_dur_s = 0.90 * ema_decode_dur_s + 0.10 * rec[4]

            # Choose decode node with lightest load that fits VRAM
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

            # Strict decode-stage SLO check (identical threshold across all policies)
            if cfg.enforce_slo_rejection and (
                best_d < 0 or best_tbt > tbt_slo
            ):
                n_rejected_late += 1
                wasted_prefill_gpu_s += pf_dur_s
                if rej_bin is not None:
                    b_idx = int(t_ready // cfg.timeseries_bin_s)
                    if 0 <= b_idx < len(rej_bin):
                        rej_bin[b_idx] += 1
                continue

            if best_d < 0:
                # Non-rejection run (E5/E6): pick least VRAM-loaded decode node
                best_d = min(range(n_d), key=lambda j: d_nodes[j].active_kv_bytes)
            d_nodes[best_d].admit(d_req, t_ready, ttft_s)

    def _register_blocks(node_idx: int, hids: Sequence[int]) -> None:
        p_caches[node_idx].access_and_insert(hids)
        # Conductor directory indexes root prefix block -> owner nodes in O(1)
        if hids:
            block_owners[hids[0]].add(node_idx)

    def _find_best_remote_prefix(hids: Sequence[int]) -> tuple[int, int]:
        """Find (best_owner_node, best_prefix_blocks) across cluster via Conductor directory."""
        if not hids:
            return -1, 0
        cands = block_owners.get(hids[0])
        if not cands:
            return -1, 0
        best_owner = -1
        best_len = 0
        # Check candidate owners holding block 0
        for owner in list(cands):
            if hids[0] not in p_caches[owner]:
                cands.discard(owner)
                continue
            l_hit = p_caches[owner].leading_prefix_hits(hids)
            if l_hit > best_len or (l_hit == best_len and best_owner >= 0 and p_tx_free_s[owner] < p_tx_free_s[best_owner]):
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
                recent_decode_durs.append(rec[4])
                ema_decode_dur_s = 0.90 * ema_decode_dur_s + 0.10 * rec[4]
        _record_d_snapshot(t_arr)

        total_input_tokens += req.input_length
        hids = req.hash_ids

        # ---- Step 1: Prefill Node Selection (E5 / Algorithm 1 / Proposal C) ----
        best_owner, best_remote_blk = (-1, 0)
        if cfg.scheduler in {"kvcache_centric", "kvcache_adaptive"}:
            best_owner, best_remote_blk = _find_best_remote_prefix(hids)

        chosen_p = 0
        chosen_hit_blk = 0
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
            # Minimize local queue + local prefill (no remote hot-spot replication!)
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
            full_pf_ref = hw.prefill_compute_s(req.input_length, 0)
            congestion_ratio = sender_tx_wait / max(full_pf_ref, 0.05)

            for i in range(n_p):
                loc_blk = p_caches[i].leading_prefix_hits(hids)
                loc_tok = min(req.input_length, loc_blk * req.block_size)
                q_wait = max(0.0, p_free_s[i] - t_arr)

                # Option A: Execute using local prefix only
                pf_local = hw.prefill_with_kv_io_s(req.input_length, loc_tok, 0, cfg.layerwise)
                est_local = q_wait + pf_local

                best_i_est = est_local
                best_i_pf = pf_local
                best_i_blk = loc_blk
                best_i_mig = False

                # Option B: Replicate remote hot-spot prefix blocks onto node i
                if best_owner >= 0 and best_owner != i and best_remote_blk > loc_blk:
                    mig_ok = should_migrate_hotspot(
                        best_remote_prefix=best_remote_blk,
                        local_prefix=loc_blk,
                        threshold=cfg.migration_threshold,
                        congestion_ratio=congestion_ratio if is_adaptive else 0.0,
                        adaptive_gain=cfg.adaptive_congestion_gain if is_adaptive else 0.0,
                    )
                    if mig_ok:
                        rem_tok = min(req.input_length, best_remote_blk * req.block_size)
                        xfer_tok = max(0, rem_tok - loc_tok)
                        pf_mig = hw.prefill_with_kv_io_s(
                            req.input_length,
                            rem_tok,
                            remote_xfer_tokens=xfer_tok,
                            layerwise=cfg.layerwise,
                        )
                        # Fixed Alg. 1 ignores live sender NIC queue in its static estimate
                        # (only adaptive Proposal C penalizes live sender congestion)
                        tx_penalty = sender_tx_wait if is_adaptive else 0.0
                        est_mig = max(q_wait, tx_penalty) + pf_mig
                        if est_mig < best_i_est:
                            best_i_est = est_mig
                            best_i_pf = pf_mig
                            best_i_blk = best_remote_blk
                            best_i_mig = True

                if best_i_est < chosen_ttft_s:
                    chosen_ttft_s = best_i_est
                    chosen_p = i
                    chosen_hit_blk = best_i_blk
                    chosen_pf_dur_s = best_i_pf
                    chosen_migrated = best_i_mig
                    chosen_sender = best_owner if best_i_mig else -1
        else:
            raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")

        # ---- Step 2: Overload Early Rejection Gate (§7, Table 3 & Fig 9) ----
        if cfg.enforce_slo_rejection:
            if cfg.overload_policy == "none":
                # Baseline rejects before prefill ONLY if prefill TTFT itself violates SLO;
                # decode overload is checked LATE (after prefill burns compute!).
                if chosen_ttft_s > ttft_slo:
                    n_rejected_early += 1
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue

            elif cfg.overload_policy == "naive_er":
                # Naive Early Rejection (§7.2-7.3): checks CURRENT decode load at arrival t_arr!
                # Time lag between t_arr and t_arr + TTFT causes anti-phase P/D oscillation.
                min_cur_tbt = min(
                    dn.current_tbt_s(extra_reqs=1, extra_ctx=float(req.input_length))
                    for dn in d_nodes
                )
                if chosen_ttft_s > ttft_slo or min_cur_tbt > (cfg.er_tbt_guard * tbt_slo):
                    n_rejected_early += 1
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue

            elif cfg.overload_policy == "predictive_er":
                # Prediction-based Early Rejection (§7.4): project total cluster decode batch at
                # t_future = t_arr + chosen_ttft_s under system-level uniform decode duration t_d.
                # Using cluster-pooled survival avoids per-node over-rejection while damping P/D waves.
                t_future = t_arr + chosen_ttft_s
                dt_lookahead = max(0.0, t_future - t_arr)
                # Blend median and EMA decode duration (captures both typical & long-tail survival)
                if len(recent_decode_durs) >= 10:
                    sorted_d = sorted(recent_decode_durs)
                    med_d = sorted_d[len(sorted_d) // 2]
                    t_d_est = max(0.5, 0.5 * med_d + 0.5 * ema_decode_dur_s)
                else:
                    t_d_est = max(0.5, ema_decode_dur_s)
                surv_prob = math.exp(-dt_lookahead / t_d_est)

                # Prune inflight requests that have ALREADY entered decode (arr_t <= t_arr)
                inflight_to_decode[0] = [
                    item for item in inflight_to_decode[0] if item[0] > t_arr
                ]
                active_total = sum(len(dn.active) for dn in d_nodes)
                active_ctx_sum = sum(r.input_length for dn in d_nodes for r in dn.active)
                est_staying_total = active_total * surv_prob

                est_arriving_total = 0.0
                inflight_ctx_sum = 0.0
                for arr_t, end_t, ctx_l in inflight_to_decode[0]:
                    if arr_t <= t_future:
                        p_run = math.exp(-max(0.0, t_future - arr_t) / t_d_est)
                        est_arriving_total += p_run
                        inflight_ctx_sum += p_run * ctx_l

                proj_total = est_staying_total + est_arriving_total + 1.0
                proj_per_node = max(1, int(math.ceil(proj_total / n_d)))
                avg_ctx = (
                    (active_ctx_sum * surv_prob + inflight_ctx_sum + req.input_length)
                    / max(1.0, proj_total)
                )
                proj_tbt = hw.decode_tbt_s(proj_per_node, avg_ctx)

                if chosen_ttft_s > ttft_slo or proj_tbt > (cfg.er_tbt_guard * tbt_slo):
                    n_rejected_early += 1
                    if rej_bin is not None:
                        b_idx = int(t_arr // cfg.timeseries_bin_s)
                        if 0 <= b_idx < len(rej_bin):
                            rej_bin[b_idx] += 1
                    continue
                else:
                    inflight_to_decode[0].append(
                        (t_future, t_future + t_d_est, req.input_length)
                    )
            else:
                raise ValueError(f"Unsupported overload_policy: {cfg.overload_policy}")

        # ---- Step 3: Commit Prefill Execution & KVCache Replication ----
        t_pf_start = max(t_arr, p_free_s[chosen_p])
        t_tx_done = t_pf_start
        if chosen_migrated and chosen_sender >= 0:
            total_migrations += 1
            xfer_tok = min(req.input_length, chosen_hit_blk * req.block_size)
            t_xfer = hw.transfer_time_s(xfer_tok, hw.transfer_bw_gbps)
            tx_start = max(t_arr, p_tx_free_s[chosen_sender])
            t_tx_done = tx_start + t_xfer
            p_tx_free_s[chosen_sender] = t_tx_done
            if not cfg.layerwise:
                t_pf_start = max(t_pf_start, t_tx_done)

        t_pf_end = max(t_pf_start + chosen_pf_dur_s, t_tx_done)
        p_free_s[chosen_p] = t_pf_end
        total_prefill_gpu_s += chosen_pf_dur_s
        _record_p_busy(t_pf_start, t_pf_end)

        hit_tok = min(req.input_length, chosen_hit_blk * req.block_size)
        total_hit_tokens += hit_tok
        _register_blocks(chosen_p, hids)

        actual_ttft_s = t_pf_end - t_arr
        heapq.heappush(
            decode_arrivals,
            (t_pf_end, seq_idx, req, actual_ttft_s, chosen_pf_dur_s, -1),
        )

    # Flush all remaining prefills and decodes
    _process_decode_arrivals_up_to(float("inf"))
    for dn in d_nodes:
        dn.drain()

    all_comp = [rec for dn in d_nodes for rec in dn.completed]
    ttfts = [r[1] for r in all_comp]
    mean_tbts = [r[2] for r in all_comp]
    max_tbts = [r[3] for r in all_comp]

    gp = compute_strict_goodput(ttfts, mean_tbts, ttft_slo, tbt_slo, window_s)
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
        "ttft_stats": _percentiles(ttfts),
        "tbt_stats": _percentiles(mean_tbts),
        "tbt_max_step_stats": _percentiles(max_tbts),
        "ttft_cdf": _cdf_samples(ttfts),
        "tbt_cdf": _cdf_samples(mean_tbts),
        **gp,
    }

    if cfg.record_timeseries and p_busy_bin is not None:
        bsz = cfg.timeseries_bin_s
        n_valid = min(len(p_busy_bin), int(math.ceil(window_s / bsz)))
        t_axis = [round(b * bsz, 1) for b in range(n_valid)]
        p_load = [round(min(1.0, float(p_busy_bin[b] / (n_p * bsz))), 4) for b in range(n_valid)]
        d_load = [
            round(float(d_load_sum[b] / d_load_cnt[b]) if d_load_cnt[b] > 0 else 0.0, 4)
            for b in range(n_valid)
        ]
        # Quantify anti-phase oscillation (Fig 9): std(P_load - D_load) and lag-0 correlation
        p_arr = np.asarray(p_load, dtype=np.float64)
        d_arr = np.asarray(d_load, dtype=np.float64)
        osc_std = float(np.std(p_arr - d_arr)) if len(p_arr) > 2 else 0.0
        pd_corr = (
            float(np.corrcoef(p_arr, d_arr)[0, 1])
            if (len(p_arr) > 2 and np.std(p_arr) > 1e-6 and np.std(d_arr) > 1e-6)
            else 0.0
        )
        result["timeseries"] = {
            "bin_s": bsz,
            "time_s": t_axis,
            "prefill_load": p_load,
            "decode_load": d_load,
            "rejections_per_bin": [int(rej_bin[b]) for b in range(n_valid)],
            "pd_imbalance_std": round(osc_std, 4),
            "pd_load_corr": round(pd_corr, 4),
        }

    return result
