"""Reference implementation of Mooncake prefix hashing (Fig. 3) and cache policies (§4.2).

Pure Python standard library implementation for educational study of:
  Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (arXiv:2407.00079v5)
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Dict, Iterable, List, Sequence, Tuple


def prefix_hash(prompt_tokens: Sequence[int], block_size: int = 512) -> List[str]:
    """Compute chained prefix block hashes as shown in Figure 3 of the Mooncake paper.

    Each full block of `block_size` tokens is hashed together with the previous
    block's hash so that identical hash keys guarantee an identical token prefix.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    hashes: List[str] = []
    prev_digest = ""
    num_full_blocks = len(prompt_tokens) // block_size
    for idx in range(num_full_blocks):
        block = prompt_tokens[idx * block_size : (idx + 1) * block_size]
        payload = f"{prev_digest}|" + ",".join(str(t) for t in block)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        hashes.append(digest)
        prev_digest = digest
    return hashes


class BaseKVCache:
    """Base interface for a fixed-capacity KVCache block pool."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity

    def access_sequence(self, block_keys: Iterable[str]) -> Tuple[int, int]:
        """Access a sequence of block keys and return (hits, total_blocks)."""
        hits = 0
        total = 0
        for position, key in enumerate(block_keys):
            total += 1
            if self.access(key, position=position):
                hits += 1
        return hits, total

    def access(self, key: str, position: int = 0) -> bool:
        raise NotImplementedError


class LRUCache(BaseKVCache):
    """Least Recently Used cache policy (§4.2, Table 1)."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._store: OrderedDict[str, None] = OrderedDict()

    def access(self, key: str, position: int = 0) -> bool:
        if key in self._store:
            self._store.move_to_end(key)
            return True
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = None
        return False

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)


class LFUCache(BaseKVCache):
    """Least Frequently Used cache policy (§4.2, Table 1)."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: Dict[str, int] = {}
        self._tick = 0
        self._last_used: Dict[str, int] = {}

    def access(self, key: str, position: int = 0) -> bool:
        self._tick += 1
        if key in self._freq:
            self._freq[key] += 1
            self._last_used[key] = self._tick
            return True
        if len(self._freq) >= self.capacity:
            victim = min(self._freq, key=lambda k: (self._freq[k], self._last_used[k]))
            del self._freq[victim]
            del self._last_used[victim]
        self._freq[key] = 1
        self._last_used[key] = self._tick
        return False

    def __contains__(self, key: str) -> bool:
        return key in self._freq

    def __len__(self) -> int:
        return len(self._freq)


class LengthAwareCache(BaseKVCache):
    """LengthAwareCache (§4.2, Table 1): similar to LFU but prioritizes blocks occurring later."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: Dict[str, int] = {}
        self._position: Dict[str, int] = {}
        self._last_used: Dict[str, int] = {}
        self._tick = 0

    def access(self, key: str, position: int = 0) -> bool:
        self._tick += 1
        if key in self._freq:
            self._freq[key] += 1
            self._position[key] = max(self._position[key], position)
            self._last_used[key] = self._tick
            return True
        if len(self._freq) >= self.capacity:
            # Evict lowest frequency first; break ties by evicting earlier positions first.
            victim = min(
                self._freq,
                key=lambda k: (self._freq[k], self._position[k], self._last_used[k]),
            )
            del self._freq[victim]
            del self._position[victim]
            del self._last_used[victim]
        self._freq[key] = 1
        self._position[key] = position
        self._last_used[key] = self._tick
        return False

    def __contains__(self, key: str) -> bool:
        return key in self._freq

    def __len__(self) -> int:
        return len(self._freq)
