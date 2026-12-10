"""The shrink prestage: while retirees drain, survivor slots take over the experts only
retirees hold, between forward passes, so the shrink has none to reload from disk."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.elastic_ep.elastic_ep as eep
import sglang.srt.eplb.eplb_manager as eplb_manager
from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_manager import EPLBManager, ExpertLayoutDivergence
from sglang.test.test_utils import CustomTestCase

_LPLB_MODULE = "sglang.srt.model_executor.model_runner_components.moe_ep_setup"
# Three ranks of two slots shrinking to two. Layers 0 and 2 hold logicals 2 and 3
# only on the retiree; layer 1 is covered by the survivors already.
_P2L = [[0, 0, 1, 1, 2, 3], [0, 1, 2, 3, 0, 1], [1, 1, 0, 0, 3, 2]]


class TestShrinkPrestage(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.events = []
        self.vote_args = []
        self.installed = []
        self.aligned = False
        self.pending_size = 2
        self.fail_layers = set()
        self.now = 100.0
        # How many of the two peers saw a sparse forward gap, per tally key.
        self.sparse_peers = 0
        self.tallies = {}
        self.metadata = SimpleNamespace(
            num_physical_experts=6,
            num_logical_experts=4,
            physical_to_logical_map=torch.tensor(_P2L),
        )
        record = self.events.append

        def init_by_mapping(model_config, p2l, *, moe_ep_rank):
            self.installed.append(p2l.clone())
            return "prestaged_metadata"

        def tally_add(key, value):
            self.tallies[key] = self.tallies.get(key, self.sparse_peers) + value
            return self.tallies[key]

        clock = SimpleNamespace(monotonic=lambda: self.now, perf_counter=lambda: 0.0)
        for patch in (
            mock.patch.object(eep, "cohort_tally_add", tally_add),
            mock.patch.object(
                eplb_manager,
                "get_global_expert_location_metadata",
                lambda: self.metadata,
            ),
            mock.patch.object(
                eplb_manager.ElasticEPStateManager,
                "get_pending_ep_size",
                lambda: self.pending_size,
            ),
            mock.patch.object(
                eplb_manager.ElasticEPStateManager, "get_effective_ep_size", lambda: 3
            ),
            mock.patch.object(
                eplb_manager.ElasticEPStateManager, "is_scale_pending", lambda: True
            ),
            mock.patch.object(eep, "shrink_drain_aligned", lambda: self.aligned),
            mock.patch.object(eep, "live_cohort_size", lambda: 3),
            mock.patch.object(eplb_manager, "time", clock),
            mock.patch.object(
                eplb_manager,
                "get_parallel",
                lambda: SimpleNamespace(tp_rank=0, ep_join_rank_offset=0),
            ),
            mock.patch.object(
                eplb_manager.ExpertLocationMetadata, "init_by_mapping", init_by_mapping
            ),
            mock.patch.object(
                torch,
                "get_device_module",
                lambda *args: SimpleNamespace(synchronize=lambda: record("sync")),
            ),
            mock.patch.dict(
                sys.modules, {_LPLB_MODULE: SimpleNamespace(init_lplb_solvers=None)}
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.mgr = self._manager()

    def _manager(self):
        mgr = EPLBManager.__new__(EPLBManager)
        model = SimpleNamespace(routed_experts_weights_of_layer=dict.fromkeys(range(3)))
        mgr._model_config = None
        mgr._get_model = lambda: model
        mgr._rebalance_layers_per_chunk = None
        mgr._rebalance_num_iterations = 1000
        mgr._rebalance_disabled_reason = None
        mgr._rebalance_disabled_logged = False
        mgr._deferred_scale_reshuffle_armed = False
        mgr._shrink_prestage_armed = False
        mgr._shrink_prestage_latched = False
        mgr._shrink_prestage_finished_at = float("-inf")
        mgr._shrink_prestage_progress_at = float("-inf")
        mgr._main_generator = mgr._entrypoint()

        def prepare(ok, cohort_size, timeout_s, *, tag, label):
            self.events.append(f"vote:prepare:{ok}")
            self.vote_args.append((tag, cohort_size, timeout_s))
            return ok, "round"

        def vote(ok, cohort_size, tag, *, round_key=None, timeout_s=60.0, label):
            self.events.append(f"vote:{tag}:{ok}")
            self.vote_args.append((tag, round_key, timeout_s))
            return ok

        def update(metadata, layer_ids, init_lplb_solvers, *, flat):
            self.events.append(f"update:{layer_ids}")
            if self.fail_layers.intersection(layer_ids):
                raise RuntimeError("p2p failed")

        mgr._cohort_prepare = prepare
        mgr._cohort_accepts = vote
        mgr._update_chunk = update
        return mgr

    def _step(self):
        self.events.clear()
        self.mgr.on_forward_pass_end()
        return list(self.events)

    def test_waits_for_the_gather_then_installs_one_changed_layer_per_forward(self):
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.assertEqual(self._step(), [], "not every rank is in DRAIN yet")
            self.aligned = True
            self.assertEqual(
                self._step(),
                ["vote:prepare:True", "sync", "update:[0]", "vote:chunk0:True"],
            )
            self.assertEqual(
                self._step(),
                ["sync", "vote:go1:True", "update:[2]", "vote:chunk1:True"],
            )
            self.assertFalse(self.mgr._shrink_prestage_armed)
            self.assertEqual(self._step(), [], "once per DRAIN")

    def test_installs_the_shrink_repair_on_survivor_slots_only(self):
        self.aligned = True
        self._step()
        (p2l,) = self.installed
        expected = torch.tensor(_P2L)
        expected[0, :4] = torch.tensor([2, 0, 3, 1])
        expected[2, :4] = torch.tensor([2, 1, 3, 0])
        self.assertTrue(torch.equal(p2l, expected))

    def test_votes_over_the_live_cohort_under_their_own_round(self):
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.aligned = True
            self._step()
            self._step()
        short = eplb_manager._DEFERRED_VOTE_TIMEOUT_S
        self.assertEqual(
            self.vote_args,
            [
                ("shrink_prestage", 3, short),
                ("chunk0", "round", 60.0),
                ("go1", "round", short),
                ("chunk1", "round", 60.0),
            ],
        )

    def test_survives_a_rank_local_disable_and_stops_when_the_shrink_changes(self):
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.aligned = True
            self._step()
            self.mgr.disable_rebalance("elastic EP scale-up is pending")
            self.pending_size = None
            self.assertEqual(self._step(), ["sync", "vote:go1:False"])
            self.assertFalse(self.mgr._shrink_prestage_armed)
            self.assertEqual(self._step(), [])

    def test_a_failed_chunk_raises_divergence_out_of_the_forward(self):
        self.fail_layers = {0}
        self.aligned = True
        with self.assertRaises(ExpertLayoutDivergence):
            self._step()

    def test_a_covered_map_takes_no_votes(self):
        self.metadata.physical_to_logical_map = torch.tensor([[0, 1, 2, 3, 0, 1]])
        self.aligned = True
        self.assertEqual(self._step(), [])
        self.assertTrue(self.mgr.shrink_prestage_settled(self.now))

    def test_rearms_only_after_the_cohort_leaves_drain(self):
        self.aligned = True
        self._step()
        self._step()
        self.assertEqual(self._step(), [])
        self.aligned = False
        self._step()
        self.aligned = True
        self.assertIn("vote:prepare:True", self._step())

    def test_reset_generator_drops_an_armed_prestage(self):
        """The finalizer resets on every rank at once, after forwards stop."""
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.aligned = True
            self._step()
            self.mgr.reset_generator()
            self.assertFalse(self.mgr._shrink_prestage_armed)
            self.aligned = False
            self.assertEqual(self._step(), [])

    def test_disabled_never_arms_and_never_holds_drain(self):
        with envs.SGLANG_ELASTIC_SHRINK_PRESTAGE.override(False):
            self.aligned = True
            self.assertEqual(self._step(), [])
            self.assertTrue(self.mgr.shrink_prestage_settled(self.now))

    def test_drain_holds_until_this_drain_finished_the_prestage(self):
        draining_since = self.now
        self.assertFalse(self.mgr.shrink_prestage_settled(draining_since))
        self.aligned = True
        self._step()
        self.assertFalse(self.mgr.shrink_prestage_settled(draining_since))
        self.now += 0.1
        self._step()
        self.assertTrue(self.mgr.shrink_prestage_settled(draining_since))
        self.assertFalse(
            self.mgr.shrink_prestage_settled(self.now + 1.0),
            "a later DRAIN does not count an earlier prestage",
        )

    def test_an_idle_cohort_holds_drain_only_for_the_arm_budget(self):
        with envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_ARM_S.override(1.0):
            draining_since = self.now
            self.now += 0.9
            self.assertFalse(self.mgr.shrink_prestage_settled(draining_since))
            self.now += 0.2
            self.assertTrue(self.mgr.shrink_prestage_settled(draining_since))

    def test_drain_stops_holding_once_nothing_steps_for_the_stall_budget(self):
        with envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_STALL_S.override(3.0):
            draining_since = self.now
            self.now += 0.5
            self.aligned = True
            self._step()
            self.now += 2.0
            self.assertFalse(
                self.mgr.shrink_prestage_settled(draining_since),
                "an armed prestage is past the arm budget but within its stall budget",
            )
            self.now += 1.5
            self.assertTrue(self.mgr.shrink_prestage_settled(draining_since))

    def _all_layers_change(self):
        self.metadata.physical_to_logical_map = torch.tensor([[0, 0, 1, 1, 2, 3]] * 3)

    def test_sparse_forwards_on_every_rank_install_the_rest_at_once(self):
        self._all_layers_change()
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.aligned = True
            self._step()
            self.now += 1.0
            self.sparse_peers = 2
            self.assertEqual(
                self._step(),
                [
                    "sync",
                    "vote:go1:True",
                    "update:[1]",
                    "vote:chunk1:True",
                    "update:[2]",
                    "vote:chunk2:True",
                ],
            )
            self.assertEqual(self.tallies, {"round_sparse1": 3})
            self.assertFalse(self.mgr._shrink_prestage_armed)

    def test_one_dense_rank_keeps_one_chunk_per_forward(self):
        self._all_layers_change()
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self.aligned = True
            self._step()
            self.now += 1.0
            self.sparse_peers = 1
            self.assertEqual(
                self._step(),
                ["sync", "vote:go1:True", "update:[1]", "vote:chunk1:True"],
            )
            self.now += 0.1
            self.sparse_peers = 2
            self.assertEqual(
                self._step(),
                ["sync", "vote:go2:True", "update:[2]", "vote:chunk2:True"],
            )
            self.assertEqual(self.tallies, {"round_sparse1": 2, "round_sparse2": 2})

    def test_a_trickle_of_forwards_holds_drain_no_longer_than_the_budget(self):
        with envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_STALL_S.override(3.0):
            with envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_MAX_S.override(10.0):
                draining_since = self.now
                self.mgr._shrink_prestage_progress_at = self.now + 9.0
                self.now += 9.5
                self.assertFalse(self.mgr.shrink_prestage_settled(draining_since))
                self.now += 1.0
                self.assertTrue(self.mgr.shrink_prestage_settled(draining_since))


if __name__ == "__main__":
    unittest.main()
