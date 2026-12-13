"""Unit tests verifying the standalone Mooncake paper reference implementations."""

import unittest

from vuprj.sim.conductor_scheduler import (
    ActiveDecodingTask,
    ConductorScheduler,
    DecodingInstance,
    PendingPrefillTask,
    PrefillInstance,
    Request,
    SystemLevelOverloadPredictor,
)
from vuprj.sim.kvcache_policies import (
    LFUCache,
    LRUCache,
    LengthAwareCache,
    prefix_hash,
)


class TestPrefixHashAndCachePolicies(unittest.TestCase):
    def test_prefix_hash_chaining_matches_figure_3(self) -> None:
        # Two prompts sharing the first 2 blocks (4 tokens each) and diverging at block 3
        p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        p2 = [1, 2, 3, 4, 5, 6, 7, 8, 99, 10, 11, 12]
        h1 = prefix_hash(p1, block_size=4)
        h2 = prefix_hash(p2, block_size=4)

        self.assertEqual(len(h1), 3)
        self.assertEqual(h1[:2], h2[:2])
        self.assertNotEqual(h1[2], h2[2])

    def test_lru_evicts_least_recently_used(self) -> None:
        cache = LRUCache(capacity=2)
        self.assertFalse(cache.access("A"))
        self.assertFalse(cache.access("B"))
        self.assertTrue(cache.access("A"))  # Refresh A; B becomes LRU
        self.assertFalse(cache.access("C"))  # Evicts B
        self.assertIn("A", cache)
        self.assertIn("C", cache)
        self.assertNotIn("B", cache)

    def test_lfu_and_length_aware_cache_eviction(self) -> None:
        lfu = LFUCache(capacity=2)
        lfu.access("hot")
        lfu.access("hot")
        lfu.access("cold")
        lfu.access("new")
        self.assertIn("hot", lfu)
        self.assertNotIn("cold", lfu)

        la = LengthAwareCache(capacity=2)
        la.access("early", position=0)
        la.access("late", position=5)
        la.access("incoming", position=3)
        # Same frequency (1): LengthAwareCache prioritizes later blocks -> evicts "early"
        self.assertIn("late", la)
        self.assertNotIn("early", la)


class TestAlgorithm1AndOverloadPrediction(unittest.TestCase):
    def test_algorithm1_triggers_hotspot_migration_when_cached_node_is_busy(self) -> None:
        tokens = list(range(2048))  # 4 blocks of 512
        keys = prefix_hash(tokens, block_size=512)

        p0 = PrefillInstance(instance_id="P0", cached_blocks=set(keys), queue_time=10.0)
        p1 = PrefillInstance(instance_id="P1", cached_blocks=set(), queue_time=0.0)
        d0 = DecodingInstance(instance_id="D0", estimated_tbt=0.04)

        scheduler = ConductorScheduler(
            prefill_pool=[p0, p1],
            decoding_pool=[d0],
            block_size=512,
            kvcache_balancing_threshold=1.5,
            ttft_slo=30.0,
            tbt_slo=0.1,
        )

        decision = scheduler.schedule(Request(request_id="req-1", prompt_tokens=tokens))
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.prefill_instance_id, "P1")
        self.assertEqual(decision.migrated_from, "P0")
        # Hot-spot blocks must now be replicated on P1
        self.assertTrue(set(keys).issubset(p1.cached_blocks))

    def test_algorithm1_rejects_with_429_when_slo_violated(self) -> None:
        p0 = PrefillInstance(instance_id="P0", queue_time=50.0)
        d0 = DecodingInstance(instance_id="D0", estimated_tbt=0.04)
        scheduler = ConductorScheduler([p0], [d0], ttft_slo=30.0, tbt_slo=0.1)

        decision = scheduler.schedule(Request(request_id="req-2", prompt_tokens=list(range(1024))))
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.status_code, 429)

    def test_system_level_overload_prediction_mitigates_fluctuation(self) -> None:
        predictor = SystemLevelOverloadPredictor(
            num_decoding_instances=1,
            uniform_decode_time=10.0,
            l_tbt=0.10,  # Allows up to avg_batch = 8 (0.02 + 0.01*8 = 0.10)
        )
        # Currently 8 active decoding tasks started at t=0.0 (will finish by t=10.0)
        active = [ActiveDecodingTask(start_time=0.0) for _ in range(8)]
        pending = [PendingPrefillTask(prefill_finish_time=12.0)]

        # At t=5.0, all 8 are still running -> adding a new request exceeds TBT SLO -> reject
        self.assertFalse(predictor.should_accept(target_time=5.0, active_decoding=active, pending_prefill=pending))
        # At t=12.0, the 8 old tasks have finished (12 - 0 >= t_d=10), only 1 pending + 1 new -> accept
        self.assertTrue(predictor.should_accept(target_time=12.0, active_decoding=active, pending_prefill=pending))


if __name__ == "__main__":
    unittest.main()
