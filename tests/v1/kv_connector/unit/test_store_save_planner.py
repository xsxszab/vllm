# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core planning of store saves: which keys of a scheduled request a store
saves and when, the blocks core holds for a save job, and when it frees
them."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    StoreSaveJob,
    SupportsStorePlanner,
)
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import RequestStatus

from .utils import (
    HeldKeysStore,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
    plan_store_load,
)

pytestmark = pytest.mark.cpu_test


def _attention(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size, num_kv_heads=4, head_size=16, dtype=torch.float16
    )


def _scheduler(
    kv_role: str = "kv_both",
    save_decode_cache: bool = False,
    kv_cache_config: KVCacheConfig | None = None,
    **scheduler_kwargs,
):
    vllm_config = create_vllm_config(
        kv_connector="MockStoreKVConnector",
        kv_role=kv_role,
        kv_connector_extra_config={
            "matched_tokens": 0,
            "is_async": False,
            "save_decode_cache": save_decode_cache,
        },
    )
    scheduler = create_scheduler(
        vllm_config, kv_cache_config=kv_cache_config, **scheduler_kwargs
    )
    assert isinstance(scheduler.connector, SupportsStorePlanner)
    store = scheduler.connector.store_save_backend
    assert isinstance(store, HeldKeysStore)
    return scheduler, store


def _step(scheduler, store: HeldKeysStore, finished_saves=()) -> list[StoreSaveJob]:
    """Run one step; the store reports `finished_saves` with its output.
    Returns the save jobs the step sent."""
    output = scheduler.schedule()
    store.finished_saves.extend(finished_saves)
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [scheduler.requests[req_id] for req_id in output.num_scheduled_tokens],
            finished_sending=set(),
        ),
    )
    saves, store.saves = store.saves, []
    return saves


def _keys(job: StoreSaveJob) -> list[tuple[int, int, int]]:
    return [(key.group_id, key.start, key.end) for key in job.keys]


def test_prefill_saves_the_blocks_it_computes():
    scheduler, store = _scheduler()
    request = create_request(num_tokens=40, block_size=16)
    scheduler.add_request(request)

    (job,) = _step(scheduler, store)

    # The partial third block has no hash yet.
    assert _keys(job) == [(0, 0, 16), (0, 16, 32)]
    block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)[0]
    assert job.block_ids == block_ids[:2]
    assert job.tokens == range(0, 32)


def test_each_prefix_job_holds_the_keys_of_the_earlier_ones():
    """A store retries a failed save with the request's next job, so each
    job of a chunked prefill holds the whole prefix."""
    scheduler, store = _scheduler()
    request = create_request(num_tokens=100, block_size=16)
    scheduler.add_request(request)

    (first,) = _step(scheduler, store)
    (second,) = _step(scheduler, store)

    assert first.tokens == range(0, 64)
    assert second.tokens == range(64, 96)
    assert [key.end for key in second.keys] == [16, 32, 48, 64, 80, 96]


@pytest.mark.parametrize("save_decode_cache", [False, True])
def test_decode_kv_is_saved_only_to_a_store_that_saves_it(save_decode_cache):
    scheduler, store = _scheduler(save_decode_cache=save_decode_cache)
    request = create_request(num_tokens=32, block_size=16, max_tokens=32)
    scheduler.add_request(request)

    (prefill,) = _step(scheduler, store)
    decode = [job for _ in range(17) for job in _step(scheduler, store)]

    assert prefill.tokens == range(0, 32)
    if save_decode_cache:
        (job,) = decode
        assert job.tokens == range(32, 48)
    else:
        assert decode == []


def test_consumer_saves_from_the_first_token_once_it_decodes():
    """A kv_consumer saves no prefill KV, which its producer saves; once it
    decodes, its first job holds the whole prefix."""
    scheduler, store = _scheduler(kv_role="kv_consumer", save_decode_cache=True)
    request = create_request(num_tokens=32, block_size=16, max_tokens=32)
    scheduler.add_request(request)

    assert _step(scheduler, store) == []
    (job,) = _step(scheduler, store)

    assert job.tokens == range(0, 32)
    assert [key.end for key in job.keys] == [16, 32]


def test_consumer_without_decode_saves_saves_nothing():
    scheduler, _ = _scheduler(kv_role="kv_consumer")
    assert scheduler.store_saves is None


@pytest.mark.parametrize(("max_offload_tokens", "ends"), [(20, [16]), (0, [])])
def test_offload_cap_bounds_the_saved_prefix(max_offload_tokens, ends):
    scheduler, store = _scheduler()
    request = create_request(num_tokens=40, block_size=16)
    request.kv_transfer_params = {"max_offload_tokens": max_offload_tokens}
    scheduler.add_request(request)

    jobs = _step(scheduler, store)

    assert [job.tokens.stop for job in jobs if job.tokens] == ends


def test_blocks_stay_held_until_the_store_finishes_the_job():
    scheduler, store = _scheduler()
    request = create_request(num_tokens=40, block_size=16, max_tokens=1)
    scheduler.add_request(request)
    block_pool = scheduler.kv_cache_manager.block_pool
    num_free = block_pool.get_num_free_blocks()

    (job,) = _step(scheduler, store)
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED

    # The request is gone; the job still holds its two blocks.
    assert _step(scheduler, store) == []
    assert block_pool.get_num_free_blocks() == num_free - 2
    assert scheduler.has_requests()

    _step(scheduler, store, finished_saves=[job.job_id])
    assert block_pool.get_num_free_blocks() == num_free
    assert not scheduler.has_requests()


def test_sliding_window_saves_only_the_blocks_a_hit_reads():
    """A hit ends on a scheduler block, so a window group saves only the
    window before each such end."""
    window = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=16),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), window],
    )
    scheduler, store = _scheduler(
        kv_cache_config=kv_cache_config, scheduler_block_size=32, hash_block_size=16
    )
    request = create_request(num_tokens=80, block_size=16)
    scheduler.add_request(request)

    (job,) = _step(scheduler, store)

    assert _keys(job) == [(0, 0, 32), (0, 32, 64), (1, 16, 32), (1, 48, 64)]


def test_prompt_partial_tail_is_saved_once_the_prompt_is_computed():
    """With hits finer than the scheduler block, the prompt's reusable prefix
    ends inside a block: its last block is saved up to there, once."""
    window = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=128),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), window],
        cache_hit_alignment_tokens=16,
    )
    scheduler, store = _scheduler(
        kv_cache_config=kv_cache_config, scheduler_block_size=32, hash_block_size=16
    )
    request = create_request(num_tokens=50, block_size=16, max_tokens=4)
    scheduler.add_request(request)

    tail, prefix = _step(scheduler, store)

    # The last token is recomputed, so the reusable prefix ends at 48, inside
    # the full-attention group's second block.
    block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert (tail.tokens, _keys(tail), tail.block_ids) == (
        None,
        [(0, 32, 48), (1, 32, 48)],
        [block_ids[0][1], block_ids[1][2]],
    )
    assert _keys(prefix) == [(0, 0, 32), (1, 0, 16), (1, 16, 32)]
    assert _step(scheduler, store) == []


def test_saved_blocks_serve_the_hit_a_load_plans():
    """A window group saves only the windows before scheduler block ends, and
    those are the blocks a load of the same prefix reads."""
    window = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=32),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(64)), window],
    )
    scheduler, store = _scheduler(
        kv_cache_config=kv_cache_config, scheduler_block_size=64, hash_block_size=16
    )
    scheduler.add_request(create_request(num_tokens=129, block_size=16))
    _step(scheduler, store)
    (job,) = _step(scheduler, store)
    assert [key.end for key in job.keys if key.group_id == 1] == [48, 64, 112, 128]

    request = create_request(num_tokens=129, block_size=16)
    saved = HeldKeysStore((key.group_id, key.end) for key in job.keys)
    hit, load = plan_store_load(saved, request, kv_cache_config)
    assert hit == 128
    assert load is not None
    assert [key.end for key in load.keys if key.group_id == 1] == [112, 128]


def test_a_resumed_request_saves_its_prefix_again():
    """Preemption frees a request's blocks: once it resumes, its first job
    holds its whole prefix again."""
    scheduler, store = _scheduler()
    request = create_request(num_tokens=40, block_size=16, max_tokens=8)
    scheduler.add_request(request)
    (job,) = _step(scheduler, store)
    _step(scheduler, store, finished_saves=[job.job_id])

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    (resumed,) = _step(scheduler, store)

    assert resumed.tokens == range(0, 32)


@pytest.mark.parametrize(
    ("kv_role", "save_decode_cache", "saved_boundaries"),
    [
        ("kv_both", False, [32]),
        ("kv_both", True, [32, 64]),
        ("kv_consumer", True, [64]),
    ],
)
def test_handed_off_states_are_saved_by_phase(
    kv_role, save_decode_cache, saved_boundaries
):
    """A Mamba state the KV cache manager hands off at a prompt checkpoint is
    saved like prefill KV, one at a decode checkpoint like decode KV."""
    kv_cache_config = make_kv_cache_config(
        16, mamba_enabled=True, enable_prefix_caching=True
    )
    scheduler, store = _scheduler(
        kv_role, save_decode_cache, kv_cache_config=kv_cache_config
    )
    request = create_request(num_tokens=48, block_size=16, max_tokens=32)
    scheduler.add_request(request)
    for _ in range(17):
        _step(scheduler, store)
    assert isinstance(scheduler.connector, SupportsStorePlanner)
    assert len(request.block_hashes) == 4

    # One state at the prompt's checkpoint, one past the prompt.
    block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    state_block = block_ids[1][-1]
    output = SchedulerOutput.make_empty()
    output.kv_connector_block_state = KVConnectorBlockState(
        set(),
        lambda _: (),
        {request.request_id: [(1, state_block, 32), (1, state_block, 64)]},
    )
    scheduler.store_saves.schedule(output, scheduler.requests)

    assert [
        [key.end for key in job.keys] for job in store.saves if job.tokens is None
    ] == [saved_boundaries]
