# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side interface of a KV store.

A store answers which keys it holds and keeps the keys it will serve from
being evicted. Which keys a request can use is decided by core's prefix-cache
rules (`find_prefix_cache_hit`), never by the store.
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vllm.v1.core.kv_cache_utils import BlockHash


@dataclass(frozen=True, slots=True)
class KVKey:
    """The KV of one block of a KV cache group, up to a prefix boundary.

    The block of group `group_id` that starts at token `start` holds this KV
    for tokens `[start, end)`: `end` is the block's end, or a hash boundary
    inside the block for a sub-block hit. `block_hash` is the request's
    chained hash of the prefix ending at `end`, so equal keys hold equal KV.
    A load may read a key that ends past the hit; the tokens after the hit
    are computed again.
    """

    group_id: int
    start: int
    end: int
    block_hash: BlockHash


class LookupResult(enum.Enum):
    HIT = enum.auto()
    MISS = enum.auto()
    PENDING = enum.auto()
    """Not known yet."""


@dataclass(frozen=True, slots=True)
class RequestInfo:
    request_id: str
    num_tokens: int
    num_prompt_tokens: int
    kv_transfer_params: dict[str, Any] | None
    block_hashes: Sequence[BlockHash]
    """The request's chained hashes, one per `hash_block_size` tokens: a store
    that keeps a key's KV in several objects names them by these."""


@dataclass(frozen=True, slots=True)
class RequestPreempted:
    """The request lost its blocks and will be looked up again."""

    request_id: str


@dataclass(frozen=True, slots=True)
class RequestFinished:
    """No more lookups or loads for the request."""

    request_id: str


KVStoreEvent = RequestPreempted | RequestFinished


class KVStoreConnector(ABC):
    """Scheduler side of a KV store.

    Core calls these methods on the engine thread; they must return promptly.
    """

    @abstractmethod
    def lookup(
        self, keys: Sequence[KVKey], request: RequestInfo
    ) -> Sequence[LookupResult]:
        """Whether the store holds each of `keys`.

        Nonblocking: a key whose answer is not known yet is PENDING, and core
        asks again with the same keys.
        """

    def prefetch(self, keys: Sequence[KVKey], request: RequestInfo) -> None:  # noqa: B027
        """Start finding `keys` for a request that has just arrived, so the
        answer can be ready when the request is first scheduled."""

    @abstractmethod
    def prepare_load(self, keys: Sequence[KVKey], request: RequestInfo) -> bytes | None:
        """Keep `keys` from being evicted until their load completes.

        Returns metadata for the load, or None while not ready: the store is
        still securing the keys, or some turned out to be gone. A store then
        answers MISS for those in `lookup`, and core plans the hit again.
        """

    def on_events(self, events: Sequence[KVStoreEvent]) -> None:  # noqa: B027
        """Request lifecycle signals."""
