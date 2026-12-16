# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Scheduler-side logic for MooncakeStoreConnector."""

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import is_mamba_group, is_mamba_prefix_caching_group
from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class MooncakeStoreScheduler:
    """Scheduler-side component for MooncakeStoreConnector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        assert vllm_config.kv_transfer_config is not None
        kv_role = vllm_config.kv_transfer_config.kv_role
        kvc_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        save_decode_cache = kvc_extra_config.get("save_decode_cache", False)
        self.client = LookupKeyClient(vllm_config)
        mamba_groups = [
            group
            for group in kv_cache_config.prefix_cacheable_groups
            if is_mamba_group(group)
        ]
        if (
            save_decode_cache
            and mamba_groups
            and kv_cache_config.prefix_cache_retention_interval == 0
        ):
            # Decode checkpoints become reusable Store boundaries.
            kv_cache_config.prefix_cache_retention_interval = None
        # Mirrors MooncakeStoreConnector._capacity_only.
        capacity_only = (
            kv_role == "kv_consumer"
            and not kvc_extra_config.get("enable_lookup", True)
            and not save_decode_cache
        )
        if not capacity_only:
            assert all(map(is_mamba_prefix_caching_group, mamba_groups)), (
                "MooncakeStoreScheduler requires prefix caching for Mamba layers"
            )

    def reset_store(self) -> bool:
        """Trigger a global `remove_all(force=True)` on the Mooncake master.

        Routes through the existing LookupKey ZMQ admin channel to worker
        rank 0, which owns the `MooncakeDistributedStore` handle.

        Ordering assumption: caller (typically
        `Scheduler.reset_connector_cache`, invoked via
        `reset_prefix_cache(reset_connector=True)`) MUST ensure no
        in-flight Mooncake lookups or transfers. For RL workflows this is
        satisfied at the step boundary after weight updates and rollout
        drain. Violating this can allow stale KV to be served on the next
        request, defeating the hard-reset guarantee.

        Returns True on ACK from worker, False on NACK or RPC error.
        """
        try:
            ok = self.client.reset()
            if ok:
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
