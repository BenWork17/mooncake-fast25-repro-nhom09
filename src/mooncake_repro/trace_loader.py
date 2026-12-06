"""Official Mooncake FAST '25 trace loader and controlled synthetic workload builders.

Loads real JSONL traces released in kvcache-ai/Mooncake (`FAST25-release/traces/`):
- conversation_trace.jsonl (12,031 requests, 1-hour real ms timestamps, B=512)
- toolagent_trace.jsonl    (23,608 requests, 1-hour real ms timestamps, B=512)
- synthetic_trace.jsonl    (3,993 requests, Poisson ms timestamps, B=512)

Also builds controlled synthetic workloads reproducing Table 2 and Fig. 12 of
arXiv:2407.00079v5 (ArXiv Summarization, L-Eval, and 16k-128k Long-Context).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DEFAULT_BLOCK_SIZE = 512

TRACE_FILENAMES: dict[str, str] = {
    "conversation": "conversation_trace.jsonl",
    "toolagent": "toolagent_trace.jsonl",
    "synthetic": "synthetic_trace.jsonl",
}

# In-memory cache of raw parsed JSONL rows keyed by resolved path (avoids repeated disk I/O)
_RAW_TRACE_CACHE: dict[str, list[tuple[float, int, int, tuple[int, ...]]]] = {}


@dataclass(slots=True)
class TraceRequest:
    """Single LLM serving request with prefix block hashes (B=512 tokens)."""

    req_id: int
    arrival_s: float
    input_length: int
    output_length: int
    hash_ids: tuple[int, ...]
    block_size: int = DEFAULT_BLOCK_SIZE


def default_trace_dir() -> Path:
    """Resolve `data/traces/` relative to the repository root."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data" / "traces"


def resolve_trace_path(name_or_path: str | Path, data_dir: str | Path | None = None) -> Path:
    """Resolve trace shorthand ('toolagent', 'conversation', 'synthetic') or explicit path."""
    p = Path(name_or_path)
    if p.exists():
        return p
    base = Path(data_dir) if data_dir is not None else default_trace_dir()
    key = str(name_or_path).lower().replace("_trace.jsonl", "").replace(".jsonl", "")
    if key in TRACE_FILENAMES:
        candidate = base / TRACE_FILENAMES[key]
        if candidate.exists():
            return candidate
    candidate = base / str(name_or_path)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Trace '{name_or_path}' not found in '{base}'. "
        f"Available shorthands: {sorted(TRACE_FILENAMES.keys())}."
    )


def load_trace(
    name_or_path: str | Path,
    data_dir: str | Path | None = None,
    load_scale: float = 1.0,
    max_requests: int | None = None,
    time_window_s: float | None = None,
    subsample_stride: int = 1,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> list[TraceRequest]:
    """Load an official FAST '25 JSONL trace into sorted TraceRequest objects.

    Args:
        name_or_path: 'toolagent', 'conversation', 'synthetic', or path to .jsonl.
        data_dir: Optional directory containing trace files.
        load_scale: Arrival rate multiplier (>1 compresses timestamps, e.g. 2.0 = 2x overload).
        max_requests: Optional contiguous prefix cap (preserves session prefix locality).
        time_window_s: Optional cap on scaled arrival time (seconds from start).
        subsample_stride: Keep every k-th request (default 1 = all).
        block_size: Tokens per hash block (512 in official FAST '25 traces).
    """
    if load_scale <= 0.0:
        raise ValueError(f"load_scale must be positive, got {load_scale}")
    if subsample_stride < 1:
        raise ValueError(f"subsample_stride must be >= 1, got {subsample_stride}")

    path = resolve_trace_path(name_or_path, data_dir=data_dir)
    cache_key = str(path.resolve())
    raw_rows = _RAW_TRACE_CACHE.get(cache_key)
    if raw_rows is None:
        raw_rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                raw_rows.append((
                    float(obj["timestamp"]),
                    int(obj["input_length"]),
                    max(1, int(obj["output_length"])),
                    tuple(int(h) for h in obj["hash_ids"]),
                ))
        _RAW_TRACE_CACHE[cache_key] = raw_rows

    requests: list[TraceRequest] = []
    if not raw_rows:
        return requests

    t0_ms: float | None = None
    for raw_idx in range(0, len(raw_rows), subsample_stride):
        ts_ms, in_len, out_len, hids = raw_rows[raw_idx]
        if t0_ms is None:
            t0_ms = ts_ms
        arr_s = max(0.0, (ts_ms - t0_ms) / 1000.0 / load_scale)
        if time_window_s is not None and arr_s > time_window_s:
            break
        requests.append(
            TraceRequest(
                req_id=len(requests),
                arrival_s=arr_s,
                input_length=in_len,
                output_length=out_len,
                hash_ids=hids,
                block_size=block_size,
            )
        )
        if max_requests is not None and len(requests) >= max_requests:
            break

    requests.sort(key=lambda r: (r.arrival_s, r.req_id))
    return requests


def trace_summary(requests: Sequence[TraceRequest]) -> dict[str, Any]:
    """Compute descriptive statistics and infinite-cache prefix hit rate for a trace."""
    if not requests:
        return {"n_requests": 0}
    in_lens = np.array([r.input_length for r in requests], dtype=np.float64)
    out_lens = np.array([r.output_length for r in requests], dtype=np.float64)
    arr = np.array([r.arrival_s for r in requests], dtype=np.float64)
    duration_s = float(arr[-1] - arr[0]) if len(arr) > 1 else 1.0

    seen: set[int] = set()
    total_blocks = 0
    hit_blocks = 0
    for r in requests:
        total_blocks += len(r.hash_ids)
        prefix_alive = True
        for h in r.hash_ids:
            if h in seen:
                if prefix_alive:
                    hit_blocks += 1
            else:
                prefix_alive = False
                seen.add(h)

    return {
        "n_requests": len(requests),
        "duration_s": round(duration_s, 3),
        "avg_rps": round(len(requests) / max(duration_s, 1e-6), 4),
        "input_mean": round(float(in_lens.mean()), 2),
        "input_p50": round(float(np.percentile(in_lens, 50)), 1),
        "input_p95": round(float(np.percentile(in_lens, 95)), 1),
        "input_max": int(in_lens.max()),
        "output_mean": round(float(out_lens.mean()), 2),
        "output_p50": round(float(np.percentile(out_lens, 50)), 1),
        "output_p95": round(float(np.percentile(out_lens, 95)), 1),
        "output_max": int(out_lens.max()),
        "total_block_refs": total_blocks,
        "unique_blocks": len(seen),
        "inf_cache_prefix_hit_rate": round(hit_blocks / max(total_blocks, 1), 4),
    }


# ---------------------------------------------------------------------------
# Controlled Synthetic Workloads (arXiv:2407.00079v5 Table 2 & Fig. 12)
# ---------------------------------------------------------------------------

def _poisson_arrivals(
    rps: float,
    duration_s: float,
    rng: np.random.Generator,
    min_requests: int = 12,
) -> list[float]:
    """Generate Poisson arrival timestamps; extends horizon if needed to guarantee min_requests."""
    if rps <= 0.0 or duration_s <= 0.0:
        return []
    eff_dur = max(duration_s, float(min_requests) / rps)
    arrivals: list[float] = []
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / rps))
        if t > eff_dur and len(arrivals) >= min_requests:
            break
        arrivals.append(t)
        if len(arrivals) >= 50000:
            break
    return arrivals


def build_arxiv_like_trace(
    rps: float,
    duration_s: float = 300.0,
    seed: int = 42,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> list[TraceRequest]:
    """Table 2 ArXiv Summarization workload: avg in ~8,088, avg out ~229, ~0% cache."""
    rng = np.random.default_rng(seed)
    arrivals = _poisson_arrivals(rps, duration_s, rng)
    requests: list[TraceRequest] = []
    next_hash = 1_000_000

    for idx, t in enumerate(arrivals):
        # Lognormal calibrated so mean ~8088, clipped to realistic article lengths
        in_len = int(np.clip(rng.lognormal(mean=math.log(7300), sigma=0.45), 2048, 24576))
        out_len = int(np.clip(rng.lognormal(mean=math.log(210), sigma=0.40), 32, 800))
        n_blocks = max(1, math.ceil(in_len / block_size))
        hids = tuple(range(next_hash, next_hash + n_blocks))
        next_hash += n_blocks
        requests.append(
            TraceRequest(
                req_id=idx,
                arrival_s=t,
                input_length=in_len,
                output_length=out_len,
                hash_ids=hids,
                block_size=block_size,
            )
        )
    return requests


def build_leval_like_trace(
    rps: float,
    duration_s: float = 300.0,
    seed: int = 42,
    n_documents: int = 12,
    shared_prefix_ratio: float = 0.85,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> list[TraceRequest]:
    """Table 2 L-Eval workload: avg in ~19,019, avg out ~72, >80% shared document prefix."""
    rng = np.random.default_rng(seed)
    arrivals = _poisson_arrivals(rps, duration_s, rng)

    # Pre-build shared long-document prefixes (each doc ~16k-20k tokens)
    doc_prefixes: list[tuple[int, ...]] = []
    next_hash = 2_000_000
    for _ in range(n_documents):
        doc_len = int(np.clip(rng.normal(19019 * shared_prefix_ratio, 2200), 10240, 26624))
        n_doc_blk = max(2, doc_len // block_size)
        doc_prefixes.append(tuple(range(next_hash, next_hash + n_doc_blk)))
        next_hash += n_doc_blk

    # Zipf-like document popularity (realistic L-Eval multi-query-per-document access)
    weights = np.array([1.0 / ((i + 1) ** 0.5) for i in range(n_documents)], dtype=np.float64)
    weights /= weights.sum()

    requests: list[TraceRequest] = []
    for idx, t in enumerate(arrivals):
        doc_idx = int(rng.choice(n_documents, p=weights))
        shared = doc_prefixes[doc_idx]
        suffix_tokens = int(np.clip(rng.normal(19019 * (1.0 - shared_prefix_ratio), 600), 512, 5120))
        n_suf_blk = max(1, math.ceil(suffix_tokens / block_size))
        suf_hids = tuple(range(next_hash, next_hash + n_suf_blk))
        next_hash += n_suf_blk

        hids = shared + suf_hids
        in_len = len(shared) * block_size + suffix_tokens
        out_len = int(np.clip(rng.lognormal(mean=math.log(65), sigma=0.42), 12, 300))
        requests.append(
            TraceRequest(
                req_id=idx,
                arrival_s=t,
                input_length=in_len,
                output_length=out_len,
                hash_ids=hids,
                block_size=block_size,
            )
        )
    return requests


def build_long_context_trace(
    prompt_len: int,
    rps: float,
    duration_s: float = 300.0,
    seed: int = 42,
    output_len: int = 512,
    cache_ratio: float = 0.50,
    n_shared_docs: int = 8,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> list[TraceRequest]:
    """Fig. 12 simulated long-context workload (16k, 32k, 64k, 128k; 512 out; 50% cache)."""
    rng = np.random.default_rng(seed)
    arrivals = _poisson_arrivals(rps, duration_s, rng)

    total_blocks = max(2, prompt_len // block_size)
    shared_blocks = max(0, int(round(total_blocks * cache_ratio)))
    unique_blocks = max(1, total_blocks - shared_blocks)

    next_hash = 5_000_000
    shared_pool: list[tuple[int, ...]] = []
    for _ in range(max(1, n_shared_docs)):
        shared_pool.append(tuple(range(next_hash, next_hash + shared_blocks)))
        next_hash += max(1, shared_blocks)

    requests: list[TraceRequest] = []
    for idx, t in enumerate(arrivals):
        if shared_blocks > 0:
            prefix = shared_pool[idx % len(shared_pool)]
        else:
            prefix = ()
        suf = tuple(range(next_hash, next_hash + unique_blocks))
        next_hash += unique_blocks
        requests.append(
            TraceRequest(
                req_id=idx,
                arrival_s=t,
                input_length=prompt_len,
                output_length=output_len,
                hash_ids=prefix + suf,
                block_size=block_size,
            )
        )
    return requests
