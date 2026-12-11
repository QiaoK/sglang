"""A broadcast of the expert map refills the receiver's metadata in place: decode
graphs captured before it replay against the dispatch tensors they captured."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch

import sglang.srt.elastic_ep.elastic_ep as elastic_ep
import sglang.srt.eplb.expert_location as expert_location
from sglang.test.test_utils import CustomTestCase

NUM_LAYERS = 2
NUM_LOGICAL = 4
LIVE_WIDTH = 16
CAPACITY = 24


def _real_metadata(fill, *, fan_out=CAPACITY):
    p2l = torch.full((NUM_LAYERS, LIVE_WIDTH), fill, dtype=torch.int64)
    l2a = torch.full((NUM_LAYERS, NUM_LOGICAL, fan_out), fill, dtype=torch.int64)
    per_logical = torch.full((NUM_LAYERS, NUM_LOGICAL), fill, dtype=torch.int64)
    return expert_location.ExpertLocationMetadata(
        physical_to_logical_map=p2l,
        physical_to_logical_map_cpu=p2l.clone(),
        logical_to_all_physical_map=l2a,
        logical_to_all_physical_map_cpu=l2a.clone(),
        logical_to_all_physical_map_num_valid=per_logical,
        ep_size=4,
        logical_to_rank_dispatch_physical_map=per_logical.clone(),
    )


class TestBroadcastKeepsCapturedTensors(CustomTestCase):
    def _receive(self, held, received):
        with (
            mock.patch.multiple(
                expert_location,
                get_global_expert_location_metadata=lambda: held,
                set_global_expert_location_metadata=mock.DEFAULT,
            ) as patched,
            mock.patch.object(
                elastic_ep, "share_expert_map_via_store", lambda *a, **k: True
            ),
            mock.patch.multiple(
                torch.distributed,
                get_rank=lambda group=None: 1,
                get_world_size=lambda group=None: 2,
            ),
            mock.patch.object(
                expert_location.ExpertLocationMetadata,
                "init_by_mapping",
                lambda *a, **k: received,
            ),
        ):
            result = expert_location.broadcast_global_expert_location_metadata(
                model_config=None, moe_ep_rank=1, src_rank=0
            )
            patched["set_global_expert_location_metadata"].assert_not_called()
        return result

    def test_a_non_source_rank_refills_the_tensors_its_graphs_replay(self):
        """Off the source rank, a new object would orphan the tensors a kept graph
        replays, and later EPLB or shrink updates would never reach it."""
        held = _real_metadata(0)
        captured = held.logical_to_rank_dispatch_physical_map
        self.assertIs(self._receive(held, _real_metadata(7)), held)
        self.assertIs(held.logical_to_rank_dispatch_physical_map, captured)
        self.assertTrue(bool((captured == 7).all()))

    def test_a_layout_that_does_not_fit_fails_rather_than_broadcasting(self):
        held = _real_metadata(0, fan_out=LIVE_WIDTH)
        with self.assertRaisesRegex(AssertionError, "logical_to_all_physical_map"):
            self._receive(held, _real_metadata(7))


if __name__ == "__main__":
    unittest.main()
