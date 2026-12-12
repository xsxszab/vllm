# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side planning of loads from a KV store.

Core decides what a request can load with its own prefix-cache rules, run over
the GPU prefix cache and the store together; the store only answers which keys
it holds (`KVStoreConnector`).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    KVStoreEvent,
    LookupResult,
    RequestFinished,
    RequestInfo,
    RequestPreempted,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool, CachedBlockLookup
from vllm.v1.core.kv_cache_coordinator import find_prefix_cache_hit
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


@dataclass
class StoreLoadJob:
    """KV to copy from a store into a request's GPU blocks.

    `block_ids[i]` is the GPU block of `keys[i]` in its group. `block_hashes`
    are the request's hashes for the loaded prefix, for stores that keep a
    key's KV in several objects.
    """

    request_id: str
    keys: list[KVKey]
    block_ids: list[int]
    block_hashes: list[BlockHash]
    metadata: bytes


@dataclass
class _LoadPlan:
    num_local_tokens: int
    num_hit_tokens: int
    keys: list[KVKey]
    metadata: bytes


_NULL_BLOCK = KVCacheBlock(block_id=NULL_BLOCK_ID, is_null=True)
# Id of the blocks that stand for store keys in hit searches over `_StoreView`;
# never a GPU block.
_STORE_BLOCK_ID = -1


class _StoreView(CachedBlockLookup):
    """The cached blocks a request can use: the GPU prefix cache's for blocks
    ending at or before `num_local_tokens`, the store's after it."""

    def __init__(
        self,
        gpu_pool: BlockPool | None,
        hash_block_size: int,
        block_hashes: Sequence[BlockHash],
        num_local_tokens: int,
        available: set[tuple[int, BlockHash]],
    ):
        self.hash_block_size = hash_block_size
        self.null_block = _NULL_BLOCK
        self._gpu_pool = gpu_pool
        num_local_hashes = num_local_tokens // hash_block_size
        self._local_hashes = set(block_hashes[:num_local_hashes])
        # Hash -> the token its prefix ends at, for the hashes after the GPU's.
        self._ends = {
            block_hash: (i + 1) * hash_block_size
            for i, block_hash in enumerate(block_hashes)
            if i >= num_local_hashes
        }
        self._available = available

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        if block_hash in self._local_hashes:
            if self._gpu_pool is None:
                return None
            return self._gpu_pool.get_cached_block(block_hash, kv_cache_group_ids)
        end = self._ends.get(block_hash)
        if end is None or not all(
            (g, block_hash) in self._available for g in kv_cache_group_ids
        ):
            return None
        # Remember which key holds the block: a hit that another group cuts
        # short inside it still loads this key.
        return [
            KVCacheBlock(block_id=_STORE_BLOCK_ID, block_hash_num_tokens=end)
            for _ in kv_cache_group_ids
        ]

    def is_block_unmaterialized(self, block: KVCacheBlock) -> bool:
        return (
            block.block_id != _STORE_BLOCK_ID
            and self._gpu_pool is not None
            and self._gpu_pool.is_block_unmaterialized(block)
        )


class StoreLoadPlanner:
    """Plans a request's loads from one store with core's prefix-cache rules.

    Runs in the scheduler role of the V1 connector that hosts the store.
    """

    def __init__(
        self,
        store: KVStoreConnector,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
    ):
        self.store = store
        groups = kv_cache_config.kv_cache_groups
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self._dcp_world_sizes = tuple(
            dcp_size if group.dcp_sharded else 1 for group in groups
        )
        self._block_sizes = tuple(
            resolve_dcp_kv_block_size(group, dcp_size) for group in groups
        )
        # An external hit must cover every block its allocation restores.
        self._lookup_groups = sorted(
            (
                group._replace(
                    manager_config=group.manager_cls.external_hit_config(
                        group.manager_config
                    )
                )
                for group in prefix_lookup_groups(groups)
            ),
            key=lambda group: not issubclass(group.manager_cls, FullAttentionManager),
        )
        self._scheduler_block_size, self._hash_block_size = (
            resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        )
        alignment = kv_cache_config.cache_hit_alignment_tokens
        self._partial_hits = (
            alignment is not None and alignment < self._scheduler_block_size
        )
        self._alignment = (
            self._hash_block_size if self._partial_hits else self._scheduler_block_size
        )
        self._gpu_pool: BlockPool | None = None
        self._plans: dict[str, _LoadPlan] = {}
        self._jobs: list[StoreLoadJob] = []
        self._loading: set[str] = set()
        # Requests whose load failed recompute locally from then on: a store
        # may keep reporting the key while its read keeps failing.
        self._load_failed: set[str] = set()

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_pool = gpu_block_pool

    def on_new_request(self, request: "Request") -> None:
        if keys := self._lookup_keys(request):
            self.store.prefetch(keys, self._request_info(request))

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Tokens past `num_computed_tokens` the store can load, or None while
        the store is still answering."""
        if request.request_id in self._load_failed:
            return 0, False
        keys = self._lookup_keys(request)
        if not keys:
            return 0, False
        info = self._request_info(request)
        results = self.store.lookup(keys, info)
        available = {
            (key.group_id, key.block_hash): result
            for key, result in zip(keys, results, strict=True)
            if result is not LookupResult.MISS
        }
        num_hit_tokens, load_keys = self._plan(request, num_computed_tokens, available)
        if not load_keys:
            return 0, False
        if any(
            available[key.group_id, key.block_hash] is LookupResult.PENDING
            for key in load_keys
        ):
            return None, False
        metadata = self.store.prepare_load(load_keys, info)
        if metadata is None:
            return None, False
        self._plans[request.request_id] = _LoadPlan(
            num_computed_tokens, num_hit_tokens, load_keys, metadata
        )
        return num_hit_tokens - num_computed_tokens, True

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        plan = self._plans.pop(request.request_id, None)
        if plan is None or num_external_tokens == 0:
            return
        assert num_external_tokens == plan.num_hit_tokens - plan.num_local_tokens, (
            f"Request {request.request_id} allocated {num_external_tokens} "
            f"external tokens for a planned load of "
            f"{plan.num_hit_tokens - plan.num_local_tokens}"
        )
        block_ids = blocks.get_block_ids()
        keys: list[KVKey] = []
        key_block_ids: list[int] = []
        for key in plan.keys:
            block_id = block_ids[key.group_id][
                key.start // self._block_sizes[key.group_id]
            ]
            # A group may not keep every block of the hit, e.g. a sliding
            # window's blocks that the allocation skipped.
            if block_id != NULL_BLOCK_ID:
                keys.append(key)
                key_block_ids.append(block_id)
        self._loading.add(request.request_id)
        max_end = max((key.end for key in keys), default=0)
        self._jobs.append(
            StoreLoadJob(
                request.request_id,
                keys,
                key_block_ids,
                request.block_hashes[: max_end // self._hash_block_size],
                plan.metadata,
            )
        )

    def take_load_jobs(self) -> list[StoreLoadJob]:
        """Loads to send to the workers with this step."""
        jobs, self._jobs = self._jobs, []
        return jobs

    def retire(
        self, finished_req_ids: Iterable[str], preempted_req_ids: Iterable[str]
    ) -> None:
        """Forget finished and preempted requests and tell the store."""
        events: list[KVStoreEvent] = []
        finished = set(finished_req_ids)
        for request_id in finished:
            self._forget(request_id)
            self._load_failed.discard(request_id)
            events.append(RequestFinished(request_id))
        if finished:
            self._jobs = [job for job in self._jobs if job.request_id not in finished]
        # A request may be re-admitted in the step that reports its preemption;
        # its new load is already queued.
        queued = {job.request_id for job in self._jobs}
        for request_id in preempted_req_ids:
            if request_id not in queued:
                self._forget(request_id)
                events.append(RequestPreempted(request_id))
        if events:
            self.store.on_events(events)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        self._load_failed |= connector_output.failed_recving & self._loading
        self._loading -= connector_output.finished_recving or set()

    def _forget(self, request_id: str) -> None:
        self._plans.pop(request_id, None)
        self._loading.discard(request_id)

    def _request_info(self, request: "Request") -> RequestInfo:
        return RequestInfo(
            request.request_id,
            request.num_tokens,
            request.num_prompt_tokens,
            request.kv_transfer_params,
            request.block_hashes,
        )

    def _lookup_keys(self, request: "Request") -> list[KVKey]:
        """Every key the hit rules may ask the store about, in order."""
        if request.skip_reading_external_kv:
            return []
        block_hashes = request.block_hashes
        hash_block_size = self._hash_block_size
        max_tokens = min(
            request.get_max_cache_hit_length(), len(block_hashes) * hash_block_size
        )
        max_tokens -= max_tokens % self._alignment
        keys: list[KVKey] = []
        for group in self._lookup_groups:
            manager_cls = group.manager_cls
            for group_id in group.group_ids:
                block_size = self._block_sizes[group_id]
                unit = (
                    hash_block_size
                    if self._partial_hits
                    and manager_cls.supports_fine_grained_hash_lookup
                    else block_size
                )
                # Skip blocks the group's hits never end on (e.g. outside the
                # sliding window of any aligned prefix).
                mask = manager_cls.reachable_block_mask(
                    start_block=0,
                    end_block=max_tokens // block_size,
                    alignment_tokens=self._scheduler_block_size,
                    block_size=block_size,
                    manager_config=group.manager_config,
                )
                for end in range(unit, max_tokens + 1, unit):
                    block_idx = (end - 1) // block_size
                    if mask is not None and (
                        block_idx >= len(mask) or not mask[block_idx]
                    ):
                        continue
                    keys.append(
                        KVKey(
                            group_id,
                            block_idx * block_size,
                            end,
                            block_hashes[end // hash_block_size - 1],
                        )
                    )
        return keys

    def _plan(
        self,
        request: "Request",
        num_local_tokens: int,
        available: dict[tuple[int, BlockHash], LookupResult],
    ) -> tuple[int, list[KVKey]]:
        """The longest hit over the GPU prefix cache up to `num_local_tokens`
        and the store after it, and the store keys it loads."""
        block_hashes = request.block_hashes
        view = _StoreView(
            self._gpu_pool,
            self._hash_block_size,
            block_hashes,
            num_local_tokens,
            set(available),
        )
        hit_blocks, num_hit_tokens, _ = find_prefix_cache_hit(
            self._lookup_groups,
            view,
            block_hashes,
            request.get_max_cache_hit_length(),
            alignment_tokens=self._alignment,
            dcp_world_sizes=self._dcp_world_sizes,
            num_request_tokens=request.num_tokens,
        )
        if num_hit_tokens <= num_local_tokens:
            return num_local_tokens, []
        keys: list[KVKey] = []
        for group_id, blocks in enumerate(hit_blocks):
            block_size = self._block_sizes[group_id]
            for block_idx, block in enumerate(blocks):
                if block.block_id != _STORE_BLOCK_ID:
                    continue
                end = block.block_hash_num_tokens
                assert end is not None
                keys.append(
                    KVKey(
                        group_id,
                        block_idx * block_size,
                        end,
                        block_hashes[end // self._hash_block_size - 1],
                    )
                )
        return num_hit_tokens, keys
