# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core planning of store loads: the hit rules run over the GPU prefix cache
and the store's answers, and the planned keys reach the load job."""

from collections.abc import Iterable, Sequence

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    KVStoreEvent,
    LookupResult,
    RequestFinished,
    RequestInfo,
    RequestPreempted,
)
from vllm.distributed.kv_transfer.kv_connector.store.loads import StoreLoadPlanner
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import KVConnectorOutput

from .utils import create_request, create_vllm_config, make_kv_cache_group

pytestmark = pytest.mark.cpu_test


class _Store(KVStoreConnector):
    """A store holding the keys of `held`, as (group id, end token)."""

    def __init__(self, held: Iterable[tuple[int, int]] = ()):
        self.held = set(held)
        self.pending = False
        # The keys of the last lookup, as (group id, start, end).
        self.asked: list[tuple[int, int, int]] = []
        # Keys that turn out evicted when a load reserves them.
        self.evicted_on_prepare: set[tuple[int, int]] = set()
        self.events: list[KVStoreEvent] = []

    def lookup(
        self, keys: Sequence[KVKey], request: RequestInfo
    ) -> Sequence[LookupResult]:
        self.asked = [(key.group_id, key.start, key.end) for key in keys]
        if self.pending:
            return [LookupResult.PENDING] * len(keys)
        return [
            LookupResult.HIT
            if (key.group_id, key.end) in self.held
            else LookupResult.MISS
            for key in keys
        ]

    def prepare_load(self, keys: Sequence[KVKey], request: RequestInfo) -> bytes | None:
        evicted = {(key.group_id, key.end) for key in keys} & self.evicted_on_prepare
        if evicted:
            self.held -= evicted
            self.evicted_on_prepare -= evicted
            return None
        return b"leased"

    def on_events(self, events: Sequence[KVStoreEvent]) -> None:
        self.events.extend(events)


def _attention(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size, num_kv_heads=4, head_size=16, dtype=torch.float16
    )


def _full_attention_config(block_size: int = 16) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(block_size))],
    )


def _planner(store: _Store, kv_cache_config: KVCacheConfig, **config_kwargs):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector", kv_role="kv_both"
    )
    for name, value in config_kwargs.items():
        setattr(vllm_config.cache_config, name, value)
    return StoreLoadPlanner(store, kv_cache_config, vllm_config)


def _blocks(*group_block_ids: list[int]) -> KVCacheBlocks:
    return KVCacheBlocks(
        tuple(
            [KVCacheBlock(block_id) for block_id in block_ids]
            for block_ids in group_block_ids
        )
    )


def _load_keys(planner: StoreLoadPlanner, request, blocks: KVCacheBlocks, num_tokens):
    planner.update_state_after_alloc(request, blocks, num_tokens)
    (job,) = planner.take_load_jobs()
    assert job.request_id == request.request_id
    return [(key.group_id, key.start, key.end) for key in job.keys], job.block_ids


def test_store_hit_loads_every_block_up_to_the_hit():
    store = _Store({(0, end) for end in (16, 32, 48, 64)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=80, block_size=16)

    # The last token is recomputed, so the hit stops at 64 of 80 tokens.
    assert planner.get_num_new_matched_tokens(request, 0) == (64, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([11, 12, 13, 14, 15]), num_tokens=64
    )
    assert keys == [(0, 0, 16), (0, 16, 32), (0, 32, 48), (0, 48, 64)]
    assert block_ids == [11, 12, 13, 14]


def test_store_hole_ends_the_hit():
    store = _Store({(0, end) for end in (16, 48, 64)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (16, True)


def test_gpu_prefix_covers_a_hole_in_the_store():
    """A block the GPU prefix cache holds need not be in the store: the hit
    continues into the store's blocks after it, which plain store lookups
    from token 0 miss."""
    store = _Store({(0, end) for end in (16, 48, 64)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=80, block_size=16)
    gpu_pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    cached = gpu_pool.get_new_blocks(2)
    gpu_pool.cache_full_blocks(request, cached, 0, 2, 16, kv_cache_group_id=0)
    planner.bind_gpu_block_pool(gpu_pool)

    assert planner.get_num_new_matched_tokens(request, 32) == (32, True)
    keys, _ = _load_keys(planner, request, _blocks([1, 2, 3, 4, 5]), num_tokens=32)
    assert keys == [(0, 32, 48), (0, 48, 64)]


@pytest.mark.parametrize("extra_retained_tokens", [0, 16])
def test_sliding_window_loads_only_the_blocks_its_hit_restores(
    extra_retained_tokens,
):
    """A sliding-window group loads its window before the hit, extended by
    the re-prefill tail an external hit allocates below it."""
    window_group = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(
            sliding_window=32, extra_retained_tokens=extra_retained_tokens
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(16)), window_group],
    )
    ends = (16, 32, 48, 64, 80)
    store = _Store({(group_id, end) for group_id in (0, 1) for end in ends})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=96, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (80, True)
    keys, _ = _load_keys(
        planner,
        request,
        _blocks([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]),
        num_tokens=80,
    )
    window_ends = [end for group_id, _, end in keys if group_id == 1]
    # 31 tokens before the hit's end span two blocks; 16 more add a third.
    assert window_ends == ([48, 64, 80] if extra_retained_tokens else [64, 80])


def test_partial_hash_hit_loads_a_sub_block_key():
    """With hits finer than a block, the hit and its last keys end inside a
    block: both groups load the KV up to that boundary."""
    mamba_group = make_kv_cache_group(
        ["mamba0"],
        MambaSpec(block_size=32, shapes=((16,),), dtypes=(torch.float16,)),
        MambaManager,
        MambaManager.config(enable_prefix_caching=True),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), mamba_group],
        cache_hit_alignment_tokens=16,
    )
    store = _Store({(0, 32), (0, 48), (1, 32), (1, 48)})
    planner = _planner(store, kv_cache_config, prefix_match_unit=16)
    request = create_request(num_tokens=64, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([1, 2], [0, 3]), num_tokens=48
    )
    assert keys == [(0, 0, 32), (0, 32, 48), (1, 32, 48)]
    assert block_ids == [1, 2, 3]


def test_pending_answer_waits_and_then_plans():
    store = _Store({(0, 16), (0, 32)})
    store.pending = True
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=48, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (None, False)
    store.pending = False
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)


def test_key_evicted_before_the_load_shortens_the_hit():
    store = _Store({(0, end) for end in (16, 32, 48, 64)})
    store.evicted_on_prepare = {(0, 64)}
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (None, False)
    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)


def test_failed_load_recomputes_until_the_request_finishes():
    store = _Store({(0, 16), (0, 32)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    _load_keys(planner, request, _blocks([1, 2, 3]), num_tokens=32)

    planner.update_connector_output(
        KVConnectorOutput(failed_recving={request.request_id})
    )
    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)
    planner.retire([request.request_id], [])
    assert store.events == [RequestFinished(request.request_id)]
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)


def test_full_local_hit_loads_nothing():
    store = _Store({(0, 16), (0, 32)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=48, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 32) == (0, False)
    planner.update_state_after_alloc(request, _blocks([1, 2, 3]), 0)
    assert planner.take_load_jobs() == []


def test_hit_cut_short_inside_a_block_loads_the_key_that_held_it():
    """Another group may end the hit inside a block that the store holds only
    as a longer key; the load reads that key, whose tokens past the hit are
    computed again."""
    mamba_group = make_kv_cache_group(
        ["mamba0"],
        MambaSpec(block_size=32, shapes=((16,),), dtypes=(torch.float16,)),
        MambaManager,
        MambaManager.config(enable_prefix_caching=True),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), mamba_group],
        cache_hit_alignment_tokens=16,
    )
    store = _Store({(0, 32), (0, 64), (1, 48)})
    planner = _planner(store, kv_cache_config, prefix_match_unit=16)
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    keys, _ = _load_keys(planner, request, _blocks([1, 2], [0, 3]), num_tokens=48)
    assert keys == [(0, 0, 32), (0, 32, 64), (1, 32, 48)]


def test_lookup_asks_only_for_blocks_a_hit_can_end_on():
    """A sliding window's blocks enter a hit only at the hit's end, which
    lands on the scheduler block size."""
    window_group = make_kv_cache_group(
        ["layer1"],
        _attention(8),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=8),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), window_group],
    )
    store = _Store({(0, 32), (1, 32)})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=96, block_size=8)

    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    assert [key for key in store.asked if key[0] == 1] == [(1, 24, 32), (1, 56, 64)]


def test_load_not_chosen_by_the_scheduler_is_dropped():
    """A request whose external tokens went to another connector (e.g. in
    MultiConnector) gets 0 here and must not load."""
    store = _Store({(0, 16), (0, 32)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)

    planner.update_state_after_alloc(request, _blocks([1, 2, 3]), 0)

    assert planner.take_load_jobs() == []


def test_preemption_tells_the_store_unless_the_request_is_loading_again():
    store = _Store({(0, 16), (0, 32)})
    planner = _planner(store, _full_attention_config())
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    _load_keys(planner, request, _blocks([1, 2, 3]), num_tokens=32)

    planner.retire([], [request.request_id])
    assert store.events == [RequestPreempted(request.request_id)]

    # Re-admitted in the step that reports the preemption: its new load is
    # queued and stays.
    store.events.clear()
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    planner.update_state_after_alloc(request, _blocks([4, 5, 6]), 32)
    planner.retire([], [request.request_id])
    assert store.events == []
    (job,) = planner.take_load_jobs()
    assert job.block_ids == [4, 5]
