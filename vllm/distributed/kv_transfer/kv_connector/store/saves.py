# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side planning of saves to a KV store.

Core decides which of a request's keys a store saves and when, with its own
prefix-cache rules, and holds the GPU blocks until the store has read them;
the store only copies (`KVStoreConnector.save`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import compress
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKeys,
    KVStoreConnector,
    StoreSaveJob,
)
from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import (
    is_mamba_group,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

# The keys of one job: KV cache group id -> (key ends, their GPU blocks).
_Keys = dict[int, tuple[list[int], list[int]]]


@dataclass
class _Saves:
    """A request's saves since it was last scheduled from waiting."""

    # Its tokens then: those it prefills.
    num_prefill_tokens: int
    max_offload_tokens: int | None
    # Tokens whose KV the steps planned for it so far compute.
    num_computed_tokens: int
    # The prefix its prefix jobs save.
    num_saved_tokens: int = 0
    partial_tail_saved: bool = False


class StoreSavePlanner:
    """Plans a request's saves to one store with core's prefix-cache rules.

    Held by the scheduler for the connector's store side
    (`KVConnectorBase_V1.store_connector`). A request saves the KV it computes
    while it prefills and, to a store that saves decode KV
    (`KVStoreConnector.saves_decode`), while it decodes; on a `kv_consumer`
    engine, only the latter.
    """

    @classmethod
    def create(
        cls,
        store: KVStoreConnector,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
        kv_cache_manager: "KVCacheManager",
    ) -> "StoreSavePlanner | None":
        """The planner, or None if the engine saves nothing to `store`."""
        assert vllm_config.kv_transfer_config is not None
        if (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
            and not store.saves_decode
        ):
            return None
        return cls(store, kv_cache_config, vllm_config, kv_cache_manager)

    def __init__(
        self,
        store: KVStoreConnector,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
        kv_cache_manager: "KVCacheManager",
    ):
        assert vllm_config.kv_transfer_config is not None
        self.store = store
        self._kv_cache_manager = kv_cache_manager
        self._is_consumer = vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        self._saves_decode = store.saves_decode
        self._block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        groups = kv_cache_config.kv_cache_groups
        group_ids = kv_cache_config.prefix_cacheable_group_ids
        self._block_sizes = {
            group_id: resolve_dcp_kv_block_size(groups[group_id], dcp_size)
            for group_id in group_ids
        }
        self._mamba_group_ids = frozenset(
            group_id for group_id in group_ids if is_mamba_group(groups[group_id])
        )
        # Groups saved by position; Mamba groups save only the states the KV
        # cache manager hands off.
        self._prefix_groups = [
            (group_id, groups[group_id])
            for group_id in group_ids
            if group_id not in self._mamba_group_ids
        ]
        alignment = kv_cache_config.cache_hit_alignment_tokens
        self._partial_hits = alignment is not None and alignment < self._block_size
        self._retention_interval = kv_cache_config.prefix_cache_retention_interval
        self._num_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        self._requests: dict[str, _Saves] = {}
        self._next_job_id = 0
        # Job id -> the GPU blocks it reads.
        self._pinned: dict[int, list[int]] = {}

    def schedule(
        self, scheduler_output: "SchedulerOutput", requests: Mapping[str, "Request"]
    ) -> None:
        """Save the KV of the step `scheduler_output` schedules: each scheduled
        request's prefix computed by the step's end, and the states the KV
        cache manager hands off in it."""
        for request_id in scheduler_output.preempted_req_ids or ():
            request = requests.get(request_id)
            # A request may be scheduled again in the step reporting its
            # preemption; its saves are then the new attempt's.
            if request is None or request.status == RequestStatus.PREEMPTED:
                self._requests.pop(request_id, None)

        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        # Request id -> its prefix job, if any: (start, end, partial tail).
        prefixes: dict[str, tuple[int, int, bool] | None] = {}
        for new_request in scheduler_output.scheduled_new_reqs:
            request_id = new_request.req_id
            request = requests[request_id]
            # Scheduled drafts are not tokens yet.
            saves = self._requests[request_id] = _Saves(
                num_prefill_tokens=len(new_request.prefill_token_ids),
                max_offload_tokens=get_max_offload_tokens(request.kv_transfer_params),
                num_computed_tokens=min(
                    request.num_computed_tokens + num_scheduled_tokens[request_id],
                    request.num_tokens,
                ),
            )
            if not self._is_consumer:
                prefixes[request_id] = self._next_prefix(
                    request, saves, self._partial_hits
                )

        cached = scheduler_output.scheduled_cached_reqs
        for request_id, num_computed_tokens in zip(
            cached.req_ids, cached.num_computed_tokens
        ):
            saves = self._requests[request_id]
            decoding = num_computed_tokens >= saves.num_prefill_tokens
            if decoding and not self._saves_decode:
                continue
            request = requests[request_id]
            saves.num_computed_tokens = min(
                saves.num_computed_tokens + num_scheduled_tokens[request_id],
                request.num_tokens,
            )
            if decoding or not self._is_consumer:
                prefixes[request_id] = self._next_prefix(
                    request, saves, self._partial_hits
                )

        block_state = scheduler_output.kv_connector_block_state
        handoffs = block_state.boundary_state_offloads if block_state else {}
        for request_id in [*prefixes, *handoffs.keys() - prefixes.keys()]:
            saves = self._requests.get(request_id)
            request = requests.get(request_id)
            if saves is None or request is None:
                # Finished or preempted in this step: its blocks go away.
                continue
            prefix = prefixes.get(request_id)
            states = [
                (group_id, boundary, block_id)
                for group_id, block_id, boundary in handoffs.get(request_id, ())
                if self._saves_state(saves, group_id, boundary, block_id)
            ]
            if not prefix and not states:
                continue
            block_ids = self._kv_cache_manager.get_block_ids(request_id)
            self._save_handoff(
                request,
                block_ids,
                states,
                saves.num_computed_tokens,
                saves.max_offload_tokens,
                partial_tail=prefix is not None and prefix[2],
            )
            if prefix is not None and prefix[1]:
                self._save_prefix(request, block_ids, saves, *prefix[:2])

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: Sequence[tuple[int, int, int]],
    ) -> None:
        """Save what becomes savable when `request` finishes, from its blocks
        `block_ids`: the states the KV cache manager hands off at the prompt's
        checkpoint (`partial_tail_offloads`) with the prompt's partial tail,
        and the prefix whose hashes the final hash update adds."""
        saves = self._requests.pop(request.request_id, None)
        if saves is None or not any(block_ids):
            return
        if not self._is_consumer and partial_tail_offloads:
            self._save_finished_partial_tail(
                request, block_ids, saves, partial_tail_offloads
            )
        if not self._num_lookahead_tokens:
            return
        num_in_flight_tokens = (
            request.num_in_flight_tokens - request.num_stale_output_tokens
        )
        saves.num_computed_tokens = min(
            request.num_computed_tokens - num_in_flight_tokens,
            request.num_tokens if self._saves_decode else saves.num_prefill_tokens,
        )
        prefix = self._next_prefix(request, saves, partial_tail=False)
        if prefix is not None and prefix[1]:
            self._save_prefix(request, block_ids, saves, *prefix[:2])

    def update(self) -> None:
        """Free the blocks of the jobs the store has finished."""
        for job_id in self.store.take_finished_saves():
            block_ids = self._pinned.pop(job_id, None)
            if block_ids is not None:
                # Tail first, so the shared prefix is evicted last.
                self._kv_cache_manager.free_block_ids(reversed(block_ids))

    def has_pending_saves(self) -> bool:
        """Whether a job still holds blocks: the engine keeps stepping to learn
        when it finishes."""
        return bool(self._pinned)

    def _next_prefix(
        self, request: "Request", saves: _Saves, partial_tail: bool
    ) -> tuple[int, int, bool] | None:
        """The request's next prefix job, if its computed tokens allow one:
        (the prefix its earlier jobs saved, the one this job saves, whether it
        also saves the prompt's partial tail). A job ends on a new scheduler
        block, or saves the partial tail once the prompt is computed."""
        num_tokens = saves.num_computed_tokens
        if saves.max_offload_tokens is not None:
            num_tokens = min(num_tokens, saves.max_offload_tokens)
        num_hashed_tokens = len(request.block_hashes) * self._hash_block_size
        end = min(num_tokens, num_hashed_tokens) // self._block_size * self._block_size
        partial_tail = (
            partial_tail
            and not saves.partial_tail_saved
            and 0 < request.num_prompt_tokens <= saves.num_computed_tokens
            and saves.max_offload_tokens != 0
        )
        if end <= saves.num_saved_tokens and not partial_tail:
            return None
        start, saves.num_saved_tokens = saves.num_saved_tokens, end
        saves.partial_tail_saved |= partial_tail
        return start, end, partial_tail

    def _saves_state(
        self, saves: _Saves, group_id: int, boundary: int, block_id: int
    ) -> bool:
        """Whether to save the state at `boundary` the KV cache manager hands
        off."""
        if saves.max_offload_tokens is not None and boundary > saves.max_offload_tokens:
            return False
        if boundary > saves.num_prefill_tokens:
            if not self._saves_decode:
                return False
        elif self._is_consumer:
            return False
        return block_id != NULL_BLOCK_ID and group_id in self._mamba_group_ids

    def _save_prefix(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        saves: _Saves,
        start: int,
        end: int,
    ) -> None:
        """Save the request's prefix of `end` tokens, `start` of which its
        earlier prefix jobs saved: every key of it a later hit can read."""
        boundary = saves.num_prefill_tokens
        if self._is_consumer and end > boundary:
            # Decode KV: keep what a hit at the end of this prefix reads.
            boundary = end + 1
        boundaries = replay_boundaries(boundary, self._num_lookahead_tokens)
        keys: _Keys = {}
        for group_id, group in self._prefix_groups:
            block_size = self._block_sizes[group_id]
            num_blocks = end // block_size
            mask = group.manager_cls.reachable_block_mask(
                start_block=0,
                end_block=num_blocks,
                alignment_tokens=self._block_size,
                block_size=block_size,
                manager_config=group.manager_cls.external_hit_config(
                    group.manager_config
                ),
                retention_interval=self._retention_interval,
                reachable_boundaries=boundaries,
            )
            indices = range(num_blocks)
            if mask is not None:
                indices = list(compress(indices, mask))
            group_block_ids = block_ids[group_id]
            num_held = len(group_block_ids)
            keys[group_id] = (
                [(i + 1) * block_size for i in indices],
                [
                    group_block_ids[i] if i < num_held else NULL_BLOCK_ID
                    for i in indices
                ],
            )
        self._send(request, keys, range(start, end))

    def _save_handoff(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        states: list[tuple[int, int, int]],
        num_computed_tokens: int,
        max_offload_tokens: int | None,
        partial_tail: bool,
    ) -> None:
        """Save the handed-off `states` (group id, boundary, block id), and the
        prompt's partial tail if `partial_tail` or a state is at the prompt's
        checkpoint: the KV of the other groups from the last scheduler block
        boundary to the checkpoint, which a request resuming there reads."""
        if max_offload_tokens is not None:
            num_computed_tokens = min(num_computed_tokens, max_offload_tokens)
        hash_block_size = self._hash_block_size
        num_hashed_tokens = len(request.block_hashes) * hash_block_size
        keys: _Keys = {}
        checkpoint = get_reusable_prefix_length(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self._num_lookahead_tokens,
            alignment_tokens=hash_block_size,
        )
        if (
            (
                partial_tail
                or any(
                    boundary == checkpoint and boundary % self._block_sizes[group_id]
                    for group_id, boundary, _ in states
                )
            )
            and 0 < checkpoint <= num_computed_tokens
            and checkpoint <= num_hashed_tokens
        ):
            start = checkpoint // self._block_size * self._block_size
            for group_id, _ in self._prefix_groups:
                block_size = self._block_sizes[group_id]
                group_block_ids = block_ids[group_id]
                ends, ids = keys.setdefault(group_id, ([], []))
                for i in range(
                    start // block_size,
                    min(cdiv(checkpoint, block_size), len(group_block_ids)),
                ):
                    if group_block_ids[i] != NULL_BLOCK_ID:
                        ends.append(min((i + 1) * block_size, checkpoint))
                        ids.append(group_block_ids[i])
        for group_id, boundary, block_id in sorted(states):
            if 0 < boundary <= num_hashed_tokens:
                ends, ids = keys.setdefault(group_id, ([], []))
                ends.append(boundary)
                ids.append(block_id)
        if any(ends for ends, _ in keys.values()):
            self._send(request, keys)

    def _save_finished_partial_tail(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        saves: _Saves,
        partial_tail_offloads: Sequence[tuple[int, int, int]],
    ) -> None:
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError(
                "Partial-tail offloads for one request must share a boundary"
            )
        boundary = boundaries.pop()
        if boundary > saves.num_prefill_tokens or (
            saves.max_offload_tokens is not None and boundary > saves.max_offload_tokens
        ):
            return
        if any(
            group_id not in self._mamba_group_ids or block_id == NULL_BLOCK_ID
            for group_id, block_id, _ in partial_tail_offloads
        ):
            return
        self._save_handoff(
            request,
            block_ids,
            [
                (group_id, boundary, block_id)
                for group_id, block_id, boundary in partial_tail_offloads
            ],
            request.num_computed_tokens,
            saves.max_offload_tokens,
            partial_tail=False,
        )

    def _send(
        self, request: "Request", keys: _Keys, tokens: range | None = None
    ) -> None:
        """Pin the blocks of `keys` and hand them to the store as one job."""
        group_ids = tuple(group_id for group_id in sorted(keys) if keys[group_id][0])
        block_ids = [
            block_id for group_id in group_ids for block_id in keys[group_id][1]
        ]
        job = StoreSaveJob(
            job_id=self._next_job_id,
            request_id=request.request_id,
            keys=KVKeys(
                group_ids,
                tuple(self._block_sizes[group_id] for group_id in group_ids),
                tuple(keys[group_id][0] for group_id in group_ids),
                request.block_hashes,
                self._hash_block_size,
            ),
            block_ids=block_ids,
            tokens=tokens,
        )
        self._next_job_id += 1
        pinned = list(dict.fromkeys(b for b in block_ids if b != NULL_BLOCK_ID))
        if pinned:
            self._pinned[job.job_id] = pinned
            self._kv_cache_manager.touch_block_ids(pinned)
        self.store.save(request, job)
