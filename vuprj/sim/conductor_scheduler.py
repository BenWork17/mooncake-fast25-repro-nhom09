"""Reference implementation of Mooncake Algorithm 1 (§6) and Overload Prediction (§7.4).

Pure Python standard library implementation modeled directly on:
  - Algorithm 1: KVCache-centric Scheduling Algorithm (page 10)
  - §7.4: Early Rejection Based on Prediction (System-level uniform decoding time t_d)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, List, Optional, Sequence, Set, Tuple

from .kvcache_policies import prefix_hash


@dataclass
class Request:
    request_id: str
    prompt_tokens: Sequence[int]


@dataclass
class PrefillInstance:
    instance_id: str
    cached_blocks: Set[str] = field(default_factory=set)
    queue_time: float = 0.0

    def prefix_match_length(self, block_keys: Sequence[str], block_size: int) -> int:
        matched_blocks = 0
        for key in block_keys:
            if key in self.cached_blocks:
                matched_blocks += 1
            else:
                break
        return matched_blocks * block_size


@dataclass
class DecodingInstance:
    instance_id: str
    estimated_tbt: float = 0.02
    active_requests: int = 0


@dataclass
class ScheduleDecision:
    accepted: bool
    prefill_instance_id: Optional[str] = None
    decoding_instance_id: Optional[str] = None
    estimated_ttft: float = math.inf
    estimated_tbt: float = math.inf
    migrated_from: Optional[str] = None
    status_code: int = 200


class ConductorScheduler:
    """Implements Algorithm 1 (KVCache-centric Scheduling Algorithm)."""

    def __init__(
        self,
        prefill_pool: Sequence[PrefillInstance],
        decoding_pool: Sequence[DecodingInstance],
        block_size: int = 512,
        kvcache_balancing_threshold: float = 1.5,
        ttft_slo: float = 30.0,
        tbt_slo: float = 0.1,
        prefill_time_fn: Optional[Callable[[int, int], float]] = None,
        transfer_time_fn: Optional[Callable[[int], float]] = None,
    ) -> None:
        self.prefill_pool = list(prefill_pool)
        self.decoding_pool = list(decoding_pool)
        self.block_size = block_size
        self.kvcache_balancing_threshold = kvcache_balancing_threshold
        self.ttft_slo = ttft_slo
        self.tbt_slo = tbt_slo
        # Default linear proxy models (seconds per token) for offline-fitted estimators
        self.prefill_time_fn = prefill_time_fn or (
            lambda prompt_len, prefix_len: 0.05 + 0.0005 * max(0, prompt_len - prefix_len)
        )
        self.transfer_time_fn = transfer_time_fn or (
            lambda transfer_len: 0.0001 * max(0, transfer_len)
        )

    def find_best_prefix_match(
        self, block_keys: Sequence[str]
    ) -> Tuple[int, Optional[PrefillInstance]]:
        best_len = 0
        best_inst: Optional[PrefillInstance] = None
        for inst in self.prefill_pool:
            matched = inst.prefix_match_length(block_keys, self.block_size)
            if matched > best_len:
                best_len = matched
                best_inst = inst
        return best_len, best_inst

    def select_decoding_instance(self) -> Tuple[DecodingInstance, float]:
        best_dec = min(self.decoding_pool, key=lambda d: (d.estimated_tbt, d.active_requests))
        return best_dec, best_dec.estimated_tbt

    def _ratio_exceeds_threshold(self, best_prefix_len: int, local_prefix_len: int) -> bool:
        if best_prefix_len == 0:
            return False
        if local_prefix_len == 0:
            return True
        return (best_prefix_len / local_prefix_len) > self.kvcache_balancing_threshold

    def schedule(self, request: Request) -> ScheduleDecision:
        block_keys = prefix_hash(request.prompt_tokens, self.block_size)
        prompt_len = len(request.prompt_tokens)
        best_prefix_len, best_matched = self.find_best_prefix_match(block_keys)

        best_ttft = math.inf
        chosen_p: Optional[PrefillInstance] = None
        chosen_local_prefix = 0

        for inst in self.prefill_pool:
            prefix_len = inst.prefix_match_length(block_keys, self.block_size)
            t_queue = inst.queue_time

            if not self._ratio_exceeds_threshold(best_prefix_len, prefix_len):
                # Cache-aware prefill scheduling (Algorithm 1, lines 8-13)
                t_prefill = self.prefill_time_fn(prompt_len, prefix_len)
                cand_ttft = t_queue + t_prefill
            else:
                # Cache-aware and -balancing prefill scheduling (Algorithm 1, lines 14-21)
                transfer_len = best_prefix_len - prefix_len
                t_transfer = self.transfer_time_fn(transfer_len)
                t_prefill = self.prefill_time_fn(prompt_len, best_prefix_len)
                cand_ttft = t_transfer + t_queue + t_prefill

            if cand_ttft < best_ttft:
                best_ttft = cand_ttft
                chosen_p = inst
                chosen_local_prefix = prefix_len

        chosen_d, est_tbt = self.select_decoding_instance()

        if chosen_p is None or best_ttft > self.ttft_slo or est_tbt > self.tbt_slo:
            return ScheduleDecision(
                accepted=False,
                estimated_ttft=best_ttft,
                estimated_tbt=est_tbt,
                status_code=429,
            )

        # Hot-spot migration (Algorithm 1, lines 28-30)
        migrated_from: Optional[str] = None
        if (
            best_matched is not None
            and best_matched.instance_id != chosen_p.instance_id
            and self._ratio_exceeds_threshold(best_prefix_len, chosen_local_prefix)
        ):
            num_best_blocks = best_prefix_len // self.block_size
            chosen_p.cached_blocks.update(block_keys[:num_best_blocks])
            migrated_from = best_matched.instance_id

        # Update instance state with newly computed blocks and queue time
        chosen_p.cached_blocks.update(block_keys)
        effective_prefix = best_prefix_len if migrated_from else chosen_local_prefix
        chosen_p.queue_time += self.prefill_time_fn(prompt_len, effective_prefix)
        chosen_d.active_requests += 1

        return ScheduleDecision(
            accepted=True,
            prefill_instance_id=chosen_p.instance_id,
            decoding_instance_id=chosen_d.instance_id,
            estimated_ttft=best_ttft,
            estimated_tbt=est_tbt,
            migrated_from=migrated_from,
            status_code=200,
        )


@dataclass
class ActiveDecodingTask:
    start_time: float


@dataclass
class PendingPrefillTask:
    prefill_finish_time: float


class SystemLevelOverloadPredictor:
    """Implements §7.4 System-level Early Rejection Based on Prediction.

    Assumes each decoding request takes a uniform time `t_d`. At a target future
    moment `t` (when a new request finishes prefill), it:
      1. Adds requests that will finish prefill by `t` to the decoding pool.
      2. Removes currently active decoding requests whose execution time exceeds `t_d`.
      3. Computes the predicted average TBT ratio against `l_tbt`.
    """

    def __init__(
        self,
        num_decoding_instances: int,
        uniform_decode_time: float,
        l_tbt: float,
        tbt_per_request_fn: Optional[Callable[[float], float]] = None,
    ) -> None:
        if num_decoding_instances <= 0:
            raise ValueError("num_decoding_instances must be positive")
        self.num_decoding_instances = num_decoding_instances
        self.t_d = uniform_decode_time
        self.l_tbt = l_tbt
        # Default sublinear/linear TBT model as a function of average batch size per decoding node
        self.tbt_per_request_fn = tbt_per_request_fn or (
            lambda avg_batch: 0.02 + 0.01 * max(0.0, avg_batch)
        )

    def predict_tbt_ratio(
        self,
        target_time: float,
        active_decoding: Sequence[ActiveDecodingTask],
        pending_prefill: Sequence[PendingPrefillTask],
    ) -> float:
        remaining_decoding = sum(
            1 for task in active_decoding if (target_time - task.start_time) < self.t_d
        )
        arriving_from_prefill = sum(
            1 for task in pending_prefill if task.prefill_finish_time <= target_time
        )
        # Include the incoming request itself (+1)
        projected_total = remaining_decoding + arriving_from_prefill + 1
        avg_batch = projected_total / self.num_decoding_instances
        predicted_tbt = self.tbt_per_request_fn(avg_batch)
        return predicted_tbt / self.l_tbt

    def should_accept(
        self,
        target_time: float,
        active_decoding: Sequence[ActiveDecodingTask],
        pending_prefill: Sequence[PendingPrefillTask],
    ) -> bool:
        return self.predict_tbt_ratio(target_time, active_decoding, pending_prefill) <= 1.0
