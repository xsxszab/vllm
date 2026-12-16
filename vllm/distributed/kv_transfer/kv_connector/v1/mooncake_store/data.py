# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Data classes for MooncakeStoreConnector."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    StoreLoadJob,
    StoreSaveJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    StoreLayout,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import KVCacheConfig


class BlobBlockHashes(Sequence[BlockHash]):
    """Lazy view over a flat buffer of fixed-size block hashes to avoid the overhead
    of materializing all hashes upfront.
    """

    def __init__(self, blob: memoryview, hash_len: int):
        self._blob = blob
        self._hash_len = hash_len
        self._n = len(blob) // hash_len if hash_len else 0

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        if idx < 0:
            idx += self._n
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        off = idx * self._hash_len
        return BlockHash(self._blob[off : off + self._hash_len])


class ChunkedTokenDatabase:
    """Enumerates Store chunks and their prefix hashes."""

    def __init__(
        self,
        metadata: KeyMetadata,
        chunk_size: int,
        store_layout: StoreLayout,
    ):
        self.metadata = metadata
        self.chunk_size = chunk_size
        self.hash_block_size = store_layout.hash_block_size
        if self.chunk_size % self.hash_block_size != 0:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.store_layout = store_layout

    def process_tokens(
        self,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        mask_num: int = 0,
        *,
        put_step: int = 1,
        put_step_rank: int = 0,
    ) -> Iterable[tuple[int, int, BlockHash]]:
        """Process tokens and yield (start_idx, end_idx, block_hash) tuples.

        When there are fewer KV heads than TP ranks, chunks are distributed
        across TP ranks to avoid duplicate load/store. The assignment keys off
        the absolute `chunk_id` so a given chunk always lands on the same
        rank regardless of where the processed suffix begins.

        Args:
            token_len: Total number of tokens. Must be hash-block aligned and
                covered by `block_hashes` when hashes are present.
            block_hashes: Block hashes computed at `hash_block_size` granularity.
                A chunk spanning multiple hashes is keyed by its last hash.
            mask_num: Number of tokens to skip from the beginning.
            put_step: Stride for distributing chunks across ranks.
            put_step_rank: `chunk_id % put_step` value this rank stores.

        """
        assert put_step > 0
        if not block_hashes:
            return
        assert token_len % self.hash_block_size == 0
        assert token_len // self.hash_block_size <= len(block_hashes)
        start_chunk = max(0, cdiv(mask_num, self.chunk_size))
        max_chunks = cdiv(token_len, self.chunk_size)
        for chunk_id in range(start_chunk, max_chunks):
            if chunk_id % put_step != put_step_rank:
                continue
            start_idx = chunk_id * self.chunk_size
            end_idx = min(start_idx + self.chunk_size, token_len)
            yield start_idx, end_idx, block_hashes[end_idx // self.hash_block_size - 1]


def store_group_index(kv_cache_config: KVCacheConfig) -> dict[int, int]:
    """KV cache group id -> index of its store group, for the groups the store
    holds."""
    return {
        group_id: store_group_id
        for store_group_id, group_id in enumerate(
            kv_cache_config.prefix_cacheable_group_ids
        )
    }


@dataclass
class SaveJob:
    """A save job as the workers take it."""

    job: StoreSaveJob
    # For `BlockStored` events: the request's tokens from `job.tokens.start`,
    # with the lookahead tokens the last key's hash covers.
    token_ids: list[int] | None = None
    num_hash_lookahead_tokens: int = 0
    # Recorded after the forward of the step the job is sent with.
    current_event: torch.cuda.Event | None = None


@dataclass
class MooncakeStoreWorkerMetadata(KVConnectorWorkerMetadata):
    """Maps a save job's id to the number of ranks done with it."""

    completed_saves: dict[int, int] = field(default_factory=dict)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "MooncakeStoreWorkerMetadata":
        assert isinstance(other, MooncakeStoreWorkerMetadata)
        for store_job_id, count in other.completed_saves.items():
            self.completed_saves[store_job_id] = (
                self.completed_saves.get(store_job_id, 0) + count
            )
        return self


class MooncakeStoreConnectorMetadata(KVConnectorMetadata):
    """Metadata passed from scheduler to worker."""

    def __init__(self, preempted_req_ids: set[str]):
        self.saves: list[SaveJob] = []
        self.loads: list[StoreLoadJob] = []
        self.preempted_req_ids = preempted_req_ids
