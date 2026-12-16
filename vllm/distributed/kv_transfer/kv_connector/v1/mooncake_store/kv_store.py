# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of Mooncake Store as a KV store."""

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKeys,
    KVStoreConnector,
    LookupResult,
    StoreLoadJob,
    StoreSaveJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    SaveJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    LOOKUP_MODE,
    PROBE_MODE,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


class MooncakeKVStore(KVStoreConnector):
    """Answers which keys Mooncake Store holds, through worker rank 0, which
    owns the store client, and sends loads and saves to the workers with the
    next step's connector metadata.

    A lookup leases every key it finds (`batch_is_exist`). With
    `VLLM_MOONCAKE_STORE_SELECTIVE_LEASE`, lookups probe without a lease and
    `prepare_load` leases only the keys a load reads. Without `lookup_async`
    (the default), `lookup` and the selective `prepare_load` calls after it
    wait for rank 0's answers for up to `lookup_timeout_s` together.
    """

    def __init__(self, vllm_config: VllmConfig, client: LookupKeyClient):
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._client = client
        self._loads_enabled = extra_config.get("enable_lookup", True)
        self._saves_prefill = vllm_config.kv_transfer_config.kv_role != "kv_consumer"
        self._saves_decode = extra_config.get("save_decode_cache", False)
        self._non_block = extra_config.get("lookup_async", False)
        self._lookup_mode = (
            PROBE_MODE if envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE else LOOKUP_MODE
        )
        kv_events_config = vllm_config.kv_events_config
        # Tokens past a job's prefix that its `BlockStored` events carry.
        self._num_event_lookahead_tokens = (
            vllm_config.num_hash_lookahead_tokens
            if kv_events_config and kv_events_config.enable_kv_cache_events
            else None
        )
        self._num_workers = vllm_config.parallel_config.world_size
        self._loads: list[StoreLoadJob] = []
        self._saves: list[SaveJob] = []
        # Job id -> ranks yet to finish it.
        self._unfinished_saves: dict[int, int] = {}
        self._finished_saves: list[int] = []

    @property
    def loads(self) -> bool:
        return self._loads_enabled

    @property
    def saves_prefill(self) -> bool:
        return self._saves_prefill

    @property
    def saves_decode(self) -> bool:
        return self._saves_decode

    def prefetch(self, request_id: str, keys: Callable[[], KVKeys]) -> bool:
        return self._non_block and self._client.prefetch(
            request_id, keys, self._lookup_mode
        )

    def lookup(self, request_id: str, keys: KVKeys) -> Sequence[LookupResult] | None:
        return self._client.lookup(
            request_id, keys, self._lookup_mode, non_block=self._non_block
        )

    def prepare_load(self, request_id: str, keys: KVKeys) -> Sequence[bool] | None:
        if self._lookup_mode == LOOKUP_MODE:
            # The lookup already leased the keys.
            return [True] * len(keys)
        return self._client.lease(request_id, keys, non_block=self._non_block)

    def load(self, job: StoreLoadJob) -> None:
        self._loads.append(job)

    def take_loads(self) -> list[StoreLoadJob]:
        """Loads to send to the workers with this step."""
        loads, self._loads = self._loads, []
        return loads

    def discard_lookup(self, request_id: str) -> None:
        self._client.discard(request_id)

    def save(self, request: "Request", job: StoreSaveJob) -> None:
        save = SaveJob(job)
        lookahead = self._num_event_lookahead_tokens
        if lookahead is not None and job.tokens is not None:
            save.token_ids = request.all_token_ids[
                job.tokens.start : job.tokens.stop + lookahead
            ]
        self._saves.append(save)
        self._unfinished_saves[job.job_id] = self._num_workers

    def take_saves(self) -> list[SaveJob]:
        """Saves to send to the workers with this step."""
        saves, self._saves = self._saves, []
        return saves

    def on_saves_finished(self, num_ranks_by_job: dict[int, int]) -> None:
        """Count the ranks that finished each job in `num_ranks_by_job`."""
        for job_id, num_ranks in num_ranks_by_job.items():
            remaining = self._unfinished_saves[job_id] - num_ranks
            assert remaining >= 0, f"save job {job_id} reported by too many ranks"
            if remaining:
                self._unfinished_saves[job_id] = remaining
            else:
                del self._unfinished_saves[job_id]
                self._finished_saves.append(job_id)

    def take_finished_saves(self) -> Iterable[int]:
        finished, self._finished_saves = self._finished_saves, []
        return finished
