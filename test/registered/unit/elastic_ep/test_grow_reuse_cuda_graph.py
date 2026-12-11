"""A scale-up under --elastic-ep-reuse-cuda-graph keeps the survivors' decode graphs:
only the joiners capture, before they join, and the kept graphs must stay valid at
the new width."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.elastic_ep.elastic_ep as elastic_ep
import sglang.srt.eplb.expert_distribution as expert_distribution
import sglang.srt.layers.moe.token_dispatcher.nixl as nixl
from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    ElasticCudaGraphConfig,
)
from sglang.test.test_utils import CustomTestCase

NUM_LAYERS = 2
NUM_LOCAL = 4
LAUNCH_EP = 4
MAX_EP = 6


def _metadata(ep_size):
    return SimpleNamespace(
        num_layers=NUM_LAYERS,
        num_local_physical_experts=NUM_LOCAL,
        num_physical_experts=NUM_LOCAL * ep_size,
    )


def _exec(reuse):
    return SimpleNamespace(
        moe=SimpleNamespace(
            elastic_ep_reuse_cuda_graph=reuse, elastic_ep_backend="mooncake"
        )
    )


def _start(test, *patches):
    for patch in patches:
        patch.start()
        test.addCleanup(patch.stop)


def _recorder(gatherer, metadata):
    recorder = expert_distribution._ExpertDistributionRecorderReal.__new__(
        expert_distribution._ExpertDistributionRecorderReal
    )
    recorder._expert_location_metadata = metadata
    recorder._single_pass_gatherers = {"primary": gatherer}
    return recorder


class TestGathererCapacity(CustomTestCase):
    def _patch(self, *, reuse, max_ep_size=MAX_EP):
        _start(
            self,
            mock.patch.multiple(
                expert_distribution,
                get_exec=lambda: _exec(reuse),
                get_parallel=lambda: SimpleNamespace(max_ep_size=max_ep_size),
                get_device=lambda: "cpu",
            ),
        )

    def test_reuse_sizes_for_the_max_width(self):
        self._patch(reuse=True)
        self.assertEqual(
            expert_distribution._global_physical_capacity(_metadata(LAUNCH_EP)),
            NUM_LOCAL * MAX_EP,
        )

    def test_without_reuse_or_headroom_the_live_width(self):
        for reuse, max_ep_size in ((False, MAX_EP), (True, None)):
            with self.subTest(reuse=reuse, max_ep_size=max_ep_size):
                self._patch(reuse=reuse, max_ep_size=max_ep_size)
                self.assertEqual(
                    expert_distribution._global_physical_capacity(_metadata(LAUNCH_EP)),
                    NUM_LOCAL * LAUNCH_EP,
                )

    def test_a_kept_gatherer_counts_the_experts_a_grow_adds(self):
        self._patch(reuse=True)
        metadata = _metadata(LAUNCH_EP)
        gatherer = expert_distribution._SelectExpertsSinglePassGatherer(metadata, 0)
        self.assertEqual(tuple(gatherer._data.shape), (NUM_LAYERS, NUM_LOCAL * MAX_EP))
        self.assertEqual(
            gatherer.collect()["global_physical_count"].shape[1], NUM_LOCAL * LAUNCH_EP
        )

        # adopt_scaled_in_place widens the same metadata object the gatherer holds.
        metadata.num_physical_experts = NUM_LOCAL * MAX_EP
        grown_expert = NUM_LOCAL * MAX_EP - 1
        gatherer.on_select_experts(0, torch.tensor([[grown_expert, 0]]))
        counts = gatherer.collect()["global_physical_count"]
        self.assertEqual(counts.shape[1], NUM_LOCAL * MAX_EP)
        self.assertEqual(int(counts[0, grown_expert]), 1)

    def test_gatherers_are_adopted_only_under_the_layout_they_hold(self):
        self._patch(reuse=True)
        metadata = _metadata(LAUNCH_EP)
        kept = expert_distribution._SelectExpertsSinglePassGatherer(metadata, 0)
        fresh = expert_distribution._SelectExpertsSinglePassGatherer(metadata, 0)
        recorder = _recorder(fresh, metadata)
        recorder.adopt_single_pass_gatherers(_recorder(kept, metadata))
        self.assertIs(recorder._single_pass_gatherers["primary"], kept)

        replaced = _recorder(fresh, _metadata(LAUNCH_EP))
        with self.assertRaisesRegex(AssertionError, "no longer fits"):
            replaced.adopt_single_pass_gatherers(_recorder(kept, metadata))


class TestGrowReusePredicate(CustomTestCase):
    def _reuses(
        self,
        *,
        reuse=True,
        max_ep_size=MAX_EP,
        tp_size=LAUNCH_EP,
        lm_head=True,
        dense=1,
    ):
        parallel = SimpleNamespace(
            max_ep_size=max_ep_size,
            tp_size=tp_size,
            enable_dp_lm_head=lm_head,
            moe_dense_tp_size=dense,
        )
        with mock.patch.multiple(
            elastic_ep, get_exec=lambda: _exec(reuse), get_parallel=lambda: parallel
        ):
            return elastic_ep.elastic_grow_reuses_cuda_graph()

    def test_needs_the_flag_and_headroom(self):
        self.assertTrue(self._reuses())
        self.assertFalse(self._reuses(reuse=False))
        self.assertFalse(self._reuses(max_ep_size=None))
        self.assertFalse(self._reuses(tp_size=MAX_EP))

    def test_a_decode_graph_with_dp_gathers_is_recaptured(self):
        self.assertFalse(self._reuses(lm_head=False))
        self.assertFalse(self._reuses(dense=None))

    def test_a_joiner_agrees_with_the_launch_cohort(self):
        self.assertTrue(self._reuses(tp_size=1))

    def test_a_joiner_that_disagrees_fails_the_config_sync(self):
        configs = [
            ElasticCudaGraphConfig(decode_backend=Backend.FULL, grow_reuses_graphs=v)
            for v in (True, False)
        ]
        self.assertNotEqual(configs[0].signature(), configs[1].signature())


class _FakeNixlBuffer:
    group_size = MAX_EP
    get_rdma_size_hint = staticmethod(lambda *args: 0)

    def __init__(self, **kwargs):
        self.calls = []

    def update_memory_buffers(self, **kwargs):
        pass

    def set_tcp_store_group(self, store):
        pass

    def connect_ranks(self, ranks):
        self.calls.append(("connect", list(ranks)))

    def update_mask_buffer(self, rank, mask):
        self.calls.append(("mask", rank, mask))


class TestNixlDeferredWiring(CustomTestCase):
    """A joiner at ranks 4-5 of 6 builds its buffer in its warmup, before the
    survivors at 0-3 admit it."""

    def setUp(self):
        super().setUp()
        self.state = SimpleNamespace(
            buffer=None, scale_to=None, connected_ep_size=None, deferred_wiring=False
        )
        self.barrier, self.cohort_barrier = mock.Mock(), mock.Mock()
        _start(
            self,
            mock.patch.object(
                nixl.NixlEPBuffer, "_state", classmethod(lambda cls: self.state)
            ),
            mock.patch.multiple(
                nixl,
                _load_nixl_ep=lambda: (_FakeNixlBuffer, None),
                get_global_tcp_store=lambda: object(),
                get_parallel=lambda: SimpleNamespace(
                    max_ep_size=MAX_EP, tp_group=SimpleNamespace(cpu_group=None)
                ),
                get_exec=lambda: _exec(True),
                nixl_wired_barrier_via_store=self.barrier,
                # Skips _mask_unwired's device readback.
                is_device_stream_capturing=lambda device: True,
            ),
            mock.patch.multiple(
                nixl.dist,
                get_rank=lambda group: 1,
                get_world_size=lambda group: 2,
                barrier=self.cohort_barrier,
            ),
            mock.patch.object(
                nixl.ElasticEPStateManager, "get_ep_join_rank_offset", lambda: LAUNCH_EP
            ),
        )

    def _build(self):
        mode = SimpleNamespace(
            enable_normal=lambda: False, enable_low_latency=lambda: True
        )
        return nixl.NixlEPBuffer.get_nixl_buffer(
            group=None,
            hidden_size=8,
            deepep_mode=mode,
            num_max_dispatch_tokens_per_rank=4,
            num_experts=MAX_EP * NUM_LOCAL,
            num_local_experts=NUM_LOCAL,
        )

    def test_a_deferred_build_wires_the_cohort_and_masks_the_survivors(self):
        nixl.NixlEPBuffer.defer_wiring()
        buffer = self._build()
        survivors = list(range(LAUNCH_EP))
        self.assertEqual(
            buffer.calls,
            [("connect", [LAUNCH_EP, LAUNCH_EP + 1])]
            + [("mask", r, True) for r in survivors],
        )
        self.cohort_barrier.assert_called_once()
        self.barrier.assert_not_called()

        # Only the survivors: a cohort peer listed again may have dropped its key.
        buffer.calls.clear()
        nixl.NixlEPBuffer.connect_deferred_ranks()
        self.assertEqual(buffer.calls, [("connect", survivors)])
        self.barrier.assert_called_once_with(MAX_EP)
        self.assertFalse(self.state.deferred_wiring)

    def test_without_deferral_the_build_wires_the_width(self):
        self.assertEqual(self._build().calls, [("connect", list(range(MAX_EP)))])
        self.barrier.assert_called_once_with(MAX_EP)
        self.cohort_barrier.assert_not_called()
        nixl.NixlEPBuffer.connect_deferred_ranks()
        self.barrier.assert_called_once()

    def test_wiring_cannot_be_deferred_once_built(self):
        self._build()
        with self.assertRaisesRegex(AssertionError, "already wired"):
            nixl.NixlEPBuffer.defer_wiring()

    def test_connect_scaled_ranks_wires_only_a_pending_widening(self):
        self.state.buffer = _FakeNixlBuffer()
        self.state.scale_to = self.state.connected_ep_size = LAUNCH_EP
        with mock.patch.object(nixl.NixlEPBuffer, "_update_connections") as update:
            nixl.NixlEPBuffer.connect_scaled_ranks()
            update.assert_not_called()
            self.state.scale_to = MAX_EP
            nixl.NixlEPBuffer.connect_scaled_ranks()
            update.assert_called_once_with(self.state, MAX_EP)


def _runner(**attrs):
    runner = ModelRunner.__new__(ModelRunner)
    runner.device = "cpu"
    for name, value in attrs.items():
        setattr(runner, name, value)
    return runner


class TestSurvivorGrow(CustomTestCase):
    def _finalize(self, keep):
        calls, recorded = [], []
        runner = _runner(
            eplb_manager=None,
            _expand_eplb_metadata_for_scale=lambda **kwargs: None,
            _broadcast_expert_location=lambda src: None,
            _reinit_expert_distribution_recorder=lambda **kw: recorded.append(kw),
            _apply_dp_size=lambda size, rank: None,
            _elastic_global_rank=lambda: 1,
            _elastic_cuda_graph_enabled=lambda: True,
            _keep_elastic_cuda_graphs_for_grow=lambda: calls.append("keep"),
            _recapture_elastic_cuda_graphs=lambda: calls.append("recapture"),
            _elastic_scale_ready_barrier=lambda **kwargs: calls.append("barrier"),
            _rearm_eplb_after_elastic_scale=lambda: None,
        )
        with mock.patch.multiple(
            model_runner_module,
            ElasticEPStateManager=mock.Mock(),
            attn_replica_size=lambda: 1,
            physical_ep_size_to_dp_size=lambda size, replica: size,
            elastic_grow_reuses_cuda_graph=lambda: keep,
        ):
            runner._finalize_scale_up(
                ranks_to_join=[LAUNCH_EP, LAUNCH_EP + 1],
                target_size=MAX_EP,
                effective_size=LAUNCH_EP,
            )
        return calls, recorded

    def test_keep_skips_the_recapture_and_adopts_the_gatherers(self):
        calls, recorded = self._finalize(keep=True)
        self.assertEqual(calls, ["keep", "barrier"])
        self.assertEqual(recorded, [{"keep_gatherers": True}])

    def test_without_keep_every_rank_recaptures(self):
        calls, recorded = self._finalize(keep=False)
        self.assertEqual(calls, ["recapture", "barrier"])
        self.assertEqual(recorded, [{"keep_gatherers": False}])


class TestFailedScaleKeepsTheGatherers(CustomTestCase):
    def test_reused_graphs_keep_writing_the_gatherers_they_captured(self):
        for reuse in (True, False):
            recorded = []
            runner = _runner(
                eplb_manager=object(),
                _reinit_expert_distribution_recorder=lambda **kw: recorded.append(kw),
                _rearm_eplb_after_elastic_scale=lambda: recorded.append("rearm"),
            )
            with mock.patch.object(
                model_runner_module, "get_exec", lambda: _exec(reuse)
            ):
                runner._reset_eplb_after_elastic_scale_failure()
            self.assertEqual(recorded, [{"keep_gatherers": reuse}, "rearm"])


class TestJoinAfterCapture(CustomTestCase):
    def test_capture_before_the_join_skips_the_world_config_sync(self):
        for before_join, expected in ((True, [False]), (False, ["sync", True])):
            events = []
            graphs = SimpleNamespace(capture_bs=[1])
            runner = _runner(
                decode_cuda_graph_runner=None,
                eager_runner=None,
                graph_memory_usage=None,
                graph_time_usage=None,
                _elastic_cuda_graph_enabled=lambda: True,
            )

            def capture(*, model_runner, joined):
                events.append(joined)
                return SimpleNamespace(
                    runner=graphs, memory_usage=None, time_usage=None
                )

            with mock.patch.multiple(
                model_runner_module,
                sync_elastic_cuda_graph_config=lambda **kw: events.append("sync"),
                resolve_elastic_cuda_graph_config=lambda mr: None,
                drop_elastic_cuda_graph_state=lambda **kw: None,
                recapture_elastic_cuda_graph=capture,
                replace_graph_memory_usage=lambda *a, **k: None,
                replace_graph_time_usage=lambda *a, **k: None,
            ):
                runner._recapture_elastic_cuda_graphs(before_join=before_join)
            self.assertEqual(events, expected)
            self.assertIs(runner.decode_cuda_graph_runner, graphs)
            self.assertEqual(runner.decode_cuda_graph_capture_bs, [1])

    def test_join_keeps_the_gatherers_then_syncs_and_wires(self):
        events = []
        runner = _runner(
            _join_elastic_ep_cohort=lambda **kw: events.append(("join", kw))
        )
        with (
            mock.patch.multiple(
                model_runner_module,
                sync_elastic_cuda_graph_config=lambda **kw: events.append(
                    ("sync", kw["world_group"])
                ),
                resolve_elastic_cuda_graph_config=lambda mr: None,
            ),
            mock.patch.object(
                nixl.NixlEPBuffer,
                "connect_deferred_ranks",
                classmethod(lambda cls: events.append("connect")),
            ),
        ):
            runner._join_after_capture()
        self.assertEqual(
            events,
            [
                ("join", {"keep_gatherers": True}),
                ("sync", model_runner_module.dist.group.WORLD),
                "connect",
            ],
        )

    def test_init_defers_the_join_only_when_it_follows_the_capture(self):
        """A 1-GPU cohort launches with one DP rank, which DP attention refuses to
        capture with; it captures in the width it joins at."""
        for after_capture, expected in (
            (True, [("dp", 6, 5), "defer"]),
            (False, [("join", {})]),
        ):
            events = []
            runner = _runner(
                _join_elastic_ep_cohort=lambda **kw: events.append(("join", kw)),
                _apply_dp_size=lambda size, rank: events.append(("dp", size, rank)),
                _joiner_ready_is_deferred=lambda: True,
            )
            with (
                mock.patch.multiple(
                    model_runner_module,
                    get_exec=lambda: SimpleNamespace(
                        moe=SimpleNamespace(
                            elastic_ep_backend="mooncake", is_ep_offset_joiner=True
                        )
                    ),
                    get_parallel=lambda: SimpleNamespace(
                        ep_join_rank_offset=5, tp_size=1, tp_rank=0
                    ),
                    elastic_grow_reuses_cuda_graph=lambda: after_capture,
                ),
                mock.patch.object(
                    nixl.NixlEPBuffer,
                    "defer_wiring",
                    classmethod(lambda cls: events.append("defer")),
                ),
            ):
                runner._initialize_elastic_ep_joiner()
            self.assertEqual(events, expected)


if __name__ == "__main__":
    unittest.main()
