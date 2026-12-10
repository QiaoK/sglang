"""The elastic scale reshuffle, in place and deferred to forward-pass ends: which
cohort votes it takes, when it installs, and how it stops."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.eplb.eplb_manager as eplb_manager
from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_manager import EPLBManager, ExpertLayoutDivergence
from sglang.test.test_utils import CustomTestCase

_NUM_LAYERS = 3
_LPLB_MODULE = "sglang.srt.model_executor.model_runner_components.moe_ep_setup"


class TestScaleReshuffle(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.events = []
        self.vote_args = []
        self.pending = False
        self.fail_layers = set()
        current = torch.tensor([[0, 1, 2, 3]] * _NUM_LAYERS)
        metadata = SimpleNamespace(
            num_physical_experts=4, ep_size=2, physical_to_logical_map=current
        )
        record = self.events.append
        for patch in (
            mock.patch.object(
                eplb_manager, "get_global_expert_location_metadata", lambda: metadata
            ),
            mock.patch.object(
                eplb_manager.ElasticEPStateManager,
                "is_scale_pending",
                lambda: self.pending,
            ),
            mock.patch.object(eplb_manager.dist, "get_rank", lambda: 0),
            mock.patch.object(
                eplb_manager,
                "get_parallel",
                lambda: SimpleNamespace(tp_rank=0, ep_join_rank_offset=0),
            ),
            mock.patch.object(
                eplb_manager.ExpertLocationMetadata,
                "init_by_mapping",
                lambda *args, **kwargs: "new_metadata",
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
        model = SimpleNamespace(
            routed_experts_weights_of_layer=dict.fromkeys(range(_NUM_LAYERS))
        )
        mgr._model_config = None
        mgr._get_model = lambda: model
        mgr._rebalance_layers_per_chunk = None
        mgr._rebalance_num_iterations = 1000
        mgr._rebalance_disabled_reason = None
        mgr._rebalance_disabled_logged = False
        mgr._deferred_scale_reshuffle_armed = False
        mgr._shrink_prestage_armed = False
        mgr._shrink_prestage_latched = False
        mgr._main_generator = mgr._entrypoint()

        def prepare(ok, cohort_size, timeout_s, **kwargs):
            self.events.append(f"vote:prepare:{ok}")
            self.vote_args.append(("prepare", None, timeout_s))
            return ok, "round"

        def vote(ok, cohort_size, tag, *, round_key=None, timeout_s=60.0, **kwargs):
            self.events.append(f"vote:{tag}:{ok}")
            self.vote_args.append((tag, round_key, timeout_s))
            return ok

        def update(metadata, layer_ids, init_lplb_solvers, *, flat):
            self.events.append(f"update:{layer_ids}")
            if self.fail_layers.intersection(layer_ids):
                raise RuntimeError("p2p failed")

        mgr._scaled_p2l = lambda metadata, logical_count: torch.tensor(
            [[1, 0, 3, 2]] * _NUM_LAYERS
        )
        mgr._share_p2l = lambda p2l, **kwargs: self.events.append("share")
        mgr._cohort_prepare = prepare
        mgr._cohort_accepts = vote
        mgr._update_chunk = update
        return mgr

    def _step(self):
        self.events.clear()
        self.mgr.on_forward_pass_end()
        return list(self.events)

    def _defer(self):
        self.mgr.defer_reshuffle_for_scale(2, logical_count=torch.zeros(1))

    def test_in_place_takes_one_prepare_vote_then_one_per_chunk(self):
        self.assertTrue(self.mgr.reshuffle_for_scale(2, logical_count=torch.zeros(1)))
        self.assertEqual(
            self.events,
            ["share", "vote:prepare:True", "update:[0, 1, 2]", "vote:chunk0:True"],
        )
        self.assertEqual(
            self.vote_args, [("prepare", None, 60.0), ("chunk0", "round", 60.0)]
        )

    def test_owner_layout_failure_aborts_before_any_install(self):
        def fail(metadata, logical_count):
            raise ValueError("no layout")

        self.mgr._scaled_p2l = fail
        self.assertFalse(self.mgr.reshuffle_for_scale(2, logical_count=torch.zeros(1)))
        # Peers block on the shared map, so the owner shares even with no proposal.
        self.assertEqual(self.events, ["share", "vote:prepare:False"])

    def test_deferred_installs_one_chunk_per_forward_after_the_first(self):
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self._defer()
            self.assertEqual(self._step(), [], "the first forward runs untouched")
            self.assertEqual(
                self._step(),
                [
                    "sync",
                    "share",
                    "vote:prepare:True",
                    "update:[0]",
                    "vote:chunk0:True",
                ],
            )
            for layer in (1, 2):
                self.assertEqual(
                    self._step(),
                    [
                        "sync",
                        f"vote:go{layer}:True",
                        f"update:[{layer}]",
                        f"vote:chunk{layer}:True",
                    ],
                )
            self.assertFalse(self.mgr._deferred_scale_reshuffle_armed)
            self.assertEqual(self._step(), [], "back on the periodic schedule")

    def test_deferred_votes_are_named_after_the_prepare_round_and_wait_briefly(self):
        """A rank stepping a forward its peers skip must not strand them in a round
        it gave up on, nor hold their next batch for a full vote timeout."""
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self._defer()
            for _ in range(4):
                self._step()
        short = eplb_manager._DEFERRED_VOTE_TIMEOUT_S
        self.assertLess(short, 60.0)
        self.assertEqual(
            self.vote_args,
            [
                ("prepare", None, short),
                ("chunk0", "round", 60.0),
                ("go1", "round", short),
                ("chunk1", "round", 60.0),
                ("go2", "round", short),
                ("chunk2", "round", 60.0),
            ],
        )

    def test_a_scale_request_mid_way_survives_disable_and_stops_at_the_go_vote(self):
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self._defer()
            self._step()
            self._step()
            self.pending = True
            # The scheduler's request path; peers may not have seen the request yet.
            self.mgr.disable_rebalance("elastic EP scale-up is pending")
            self.assertEqual(self._step(), ["sync", "vote:go1:False"])
            self.assertFalse(self.mgr._deferred_scale_reshuffle_armed)
            self.assertEqual(self._step(), [])

    def test_a_request_before_the_first_step_votes_no_at_prepare(self):
        self._defer()
        self.pending = True
        self.mgr.disable_rebalance("elastic EP scale-up is pending")
        self._step()
        self.assertEqual(self._step(), ["sync", "share", "vote:prepare:False"])

    def test_a_failed_chunk_raises_divergence_out_of_the_forward(self):
        self.fail_layers = {1}
        with envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.override(1):
            self._defer()
            self._step()
            self._step()
            with self.assertRaises(ExpertLayoutDivergence):
                self._step()

    def test_reset_generator_drops_an_armed_reshuffle(self):
        """The finalizer of a later scale resets on every rank at once."""
        self._defer()
        self.mgr.reset_generator()
        self.assertFalse(self.mgr._deferred_scale_reshuffle_armed)
        for _ in range(3):
            self.assertEqual(self._step(), [])


if __name__ == "__main__":
    unittest.main()
