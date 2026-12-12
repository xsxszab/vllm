# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of Mooncake Store as a KV store."""

from collections.abc import Sequence

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    KVStoreEvent,
    LookupResult,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)

# Leases of a request's planned keys before the store stops answering for it,
# when its keys keep being evicted between the probe and the lease.
_LEASE_ROUNDS = 2


class MooncakeKVStore(KVStoreConnector):
    """Answers which keys Mooncake Store holds, through worker rank 0, which
    owns the store client.

    A lookup leases every key it finds (`batch_is_exist`). With
    `VLLM_MOONCAKE_STORE_SELECTIVE_LEASE`, lookups probe without a lease and
    `prepare_load` leases only the keys a load reads.
    """

    def __init__(self, vllm_config: VllmConfig, client: LookupKeyClient):
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._client = client
        self._non_block = extra_config.get("lookup_async", False)
        # Keys a lease found evicted, answered as MISS from then on.
        self._gone: dict[str, set[KVKey]] = {}
        self._lease_rounds: dict[str, int] = {}

    def prefetch(self, keys: Sequence[KVKey], request: RequestInfo) -> None:
        if self._non_block:
            self._client.prefetch(request.request_id, keys, request.block_hashes)

    def lookup(
        self, keys: Sequence[KVKey], request: RequestInfo
    ) -> Sequence[LookupResult]:
        req_id = request.request_id
        if self._lease_rounds.get(req_id, 0) >= _LEASE_ROUNDS:
            return [LookupResult.MISS] * len(keys)
        present = self._client.lookup(
            req_id, keys, request.block_hashes, non_block=self._non_block
        )
        if present is None:
            return [LookupResult.PENDING] * len(keys)
        gone = self._gone.get(req_id, ())
        return [
            LookupResult.HIT if hit and key not in gone else LookupResult.MISS
            for key, hit in zip(keys, present, strict=True)
        ]

    def prepare_load(self, keys: Sequence[KVKey], request: RequestInfo) -> bytes | None:
        if not self._client.selective_lease:
            # The lookup already leased the keys.
            return b""
        req_id = request.request_id
        leased = self._client.lease(
            req_id, keys, request.block_hashes, non_block=self._non_block
        )
        if leased is None:
            return None
        if all(leased):
            return b""
        # Evicted since the probe: answer MISS for these so core plans the
        # hit again without them.
        self._lease_rounds[req_id] = self._lease_rounds.get(req_id, 0) + 1
        self._gone.setdefault(req_id, set()).update(
            key for key, ok in zip(keys, leased, strict=True) if not ok
        )
        return None

    def on_events(self, events: Sequence[KVStoreEvent]) -> None:
        for event in events:
            self._client.discard(event.request_id)
            self._gone.pop(event.request_id, None)
            self._lease_rounds.pop(event.request_id, None)
