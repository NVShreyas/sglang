"""Shared host pool together with the sharded SDSA K/V and index stores.

Each rank writes the pages it owns (device page % world) into the one shared buffer.
These tests check on CPU that the ranks together write every page once, that the K/V
and index-key hosts agree on the owner, that the draft layers are split by host page,
and that the generic owner filter is not applied on top of the sharded one.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups import hicache_hook
from sglang.srt.arg_groups import nemotron_shortcut_hook as ns_hook

from sglang.srt.mem_cache.pool_host.sdsa_sharded_index_host import (
    ShardedKeyRowsPoolHost,
)
from sglang.srt.mem_cache.pool_host.sdsa_sharded_kv_host import (
    make_sharded_kv_host_cls,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 4
WORLD = 4


class _Base:
    page_size = PAGE


def _kv_host(rank):
    obj = make_sharded_kv_host_cls(_Base).__new__(make_sharded_kv_host_cls(_Base))
    obj.shard = (rank, WORLD)
    return obj


def _key_host(rank):
    obj = ShardedKeyRowsPoolHost.__new__(ShardedKeyRowsPoolHost)
    obj.shard = (rank, WORLD)
    obj.slot_page_size = PAGE
    return obj


def _slots(pages):
    return (torch.tensor(pages)[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)


class TestSharedShardedOwners(CustomTestCase):
    def test_ranks_write_every_host_row_once_and_hosts_agree(self):
        device = _slots([3, 8, 9, 14, 15, 20, 21])
        host = torch.arange(device.numel()) + 100  # arbitrary host rows
        written = []
        for rank in range(WORLD):
            hk, dk = _kv_host(rank)._own(host, device)
            hi, di = _key_host(rank)._own(host, device)
            self.assertTrue(torch.equal(hk, hi))
            self.assertTrue(torch.equal(dk, di))
            written.append(hk)
        merged = torch.cat(written).sort().values
        self.assertTrue(torch.equal(merged, host.sort().values))

    def test_sharded_hosts_skip_the_generic_owner_filter(self):
        self.assertTrue(make_sharded_kv_host_cls(_Base).splits_pages_by_owner)
        self.assertTrue(ShardedKeyRowsPoolHost.splits_pages_by_owner)

    def test_draft_layers_are_split_by_host_page(self):
        cls = make_sharded_kv_host_cls(_Base)
        device = _slots([0, 1, 2, 3, 4, 5, 6, 7])
        host = _slots([10, 11, 12, 13, 14, 15, 16, 17])
        draft_writes = []
        for rank in range(WORLD):
            obj = cls.__new__(cls)
            obj.shard = (rank, WORLD)
            obj.shares_host_buffer = True
            obj.layer_num, obj.target_layer_num = 3, 2
            obj.layout = "page_first"
            obj._backup_layers = lambda lo, hi, h, d, out=draft_writes: (
                out.append(h) if lo == 2 else None
            )
            obj.backup_from_device_all_layer(None, host, device, "kernel")
        merged = torch.cat(draft_writes).sort().values
        self.assertTrue(torch.equal(merged, host.sort().values))

    def test_private_host_writes_draft_layers_whole(self):
        cls = make_sharded_kv_host_cls(_Base)
        device, host = _slots([0, 1]), _slots([5, 6])
        obj = cls.__new__(cls)
        obj.shard = (1, WORLD)
        obj.shares_host_buffer = False
        obj.layer_num, obj.target_layer_num = 3, 2
        seen = []
        obj._backup_layers = lambda lo, hi, h, d: seen.append((lo, h))
        obj.backup_from_device_all_layer(None, host, device, "kernel")
        draft = [h for lo, h in seen if lo == 2]
        self.assertEqual(len(draft), 1)
        self.assertTrue(torch.equal(draft[0], host))


class TestDcpValidation(CustomTestCase):
    """--hicache-share-host-pool accepts --dcp-size > 1 only for the sharded host classes."""

    def _validate(self, shards: bool, dcp_size: int = 4):
        cfg = SimpleNamespace(
            hicache_share_host_pool=True,
            hicache_share_host_pool_multiplier=1,
            enable_hierarchical_cache=True,
            hicache_size=100,
            hicache_storage_backend=None,
            hicache_host_memory_mode="cache",
            hicache_write_policy="write_through",
            nnodes=1,
            pp_size=1,
            dcp_size=dcp_size,
            disaggregation_mode="null",
            enable_hisparse=False,
        )
        with (
            mock.patch.object(hicache_hook, "resolving_view", return_value=cfg),
            mock.patch.object(hicache_hook, "attn_dp_enabled_of", return_value=False),
            mock.patch.object(
                hicache_hook,
                "model_config_of",
                return_value=SimpleNamespace(get_total_num_kv_heads=lambda: 1),
            ),
            mock.patch.object(ns_hook, "shards_kv_over_dcp", return_value=shards),
        ):
            hicache_hook.validate_hicache_share_host_pool(object())

    def test_sharded_model_accepts_dcp(self):
        self._validate(shards=True)

    def test_other_models_still_reject_dcp(self):
        with self.assertRaisesRegex(ValueError, "decode context parallelism"):
            self._validate(shards=False)

    def test_no_dcp_is_unchanged(self):
        self._validate(shards=False, dcp_size=1)


if __name__ == "__main__":
    unittest.main()
