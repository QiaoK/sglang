"""Each attention-DP leader receives a scale request on its own scheduler tick, so
survivors only enter the admission vote once the mlp_sync gather shows every live
rank holding the request: a lone voter blocks peers still posting mlp_syncs."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.elastic_ep.elastic_ep as elastic_ep
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.dp_attn import MLPSyncBatchInfo
from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.test.test_utils import CustomTestCase

LAUNCH_EP = 4
TARGET_EP = 6


def _state(phase="waiting_for_cohort", pending=TARGET_EP):
    return SimpleNamespace(
        scale_phase=phase,
        pending_ep_size=pending,
        effective_ep_size=LAUNCH_EP,
        pending_since=None,
        pending_recover_ranks=[],
        has_scaled=False,
    )


class TestGrowRequestColumn(CustomTestCase):
    def _info(self, num_dp_ranks=1):
        return MLPSyncBatchInfo(
            num_dp_ranks=num_dp_ranks,
            tp_size=1,
            cp_size=1,
            num_tokens=0,
            num_tokens_for_logprob=0,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=False,
            local_forward_mode=ForwardMode.IDLE.value,
        )

    def _with_state(self, state, cohort=True):
        patch = mock.patch.multiple(
            elastic_ep,
            get_scale_cohort=lambda offset: object() if cohort else None,
        )
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(elastic_ep.ElasticEPStateManager, "_instance", state)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(elastic_ep.grow_request_observe, False)
        self.addCleanup(elastic_ep.shrink_drain_observe, False)
        self.addCleanup(elastic_ep.shrink_drain_mark, False)
        self.addCleanup(elastic_ep.departure_reset)

    def test_only_a_rank_holding_a_grow_and_its_cohort_clears_its_element(self):
        for state, cohort, pending in (
            (None, True, True),
            (_state(), True, False),
            (_state(), False, True),
            (_state(phase="joining"), True, True),
            (_state(pending=LAUNCH_EP - 1), True, True),
            (_state(pending=None), True, True),
        ):
            with self.subTest(state=state, cohort=cohort):
                self._with_state(state, cohort)
                self.assertEqual(elastic_ep.grow_request_pending(), pending)

    def test_column_sits_before_the_negative_indexed_ones(self):
        self._with_state(None)
        elastic_ep.shrink_drain_mark(True)
        elastic_ep.departure_announce()
        info = self._info()
        local = info._get_local_tensor(device="cpu")
        fallback = info._get_fallback_tensor(device="cpu")
        self.assertEqual(local.numel(), fallback.numel())
        self.assertEqual(local[-3:].tolist(), [1, 0, 0])
        self.assertEqual(fallback[-3].item(), 0)

    def test_the_gather_aligns_once_every_rank_holds_the_request(self):
        self._with_state(_state())
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(2, dtype=torch.int64))
        )
        for peer_pending, aligned in ((1, False), (0, True)):

            def exchange(out, local, group):
                peer = local.clone()
                peer[-3] = peer_pending
                out.copy_(torch.cat([local, peer]))

            with mock.patch.multiple(
                dp_attn, exchange_sync_rows=exchange, get_parallel=lambda: parallel
            ):
                self._info(num_dp_ranks=2).all_gather(device="cpu", group=None)
            self.assertEqual(elastic_ep.grow_request_aligned(), aligned)


class TestAdmissionVoteGate(CustomTestCase):
    def _join(self, *, aligned):
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = SimpleNamespace(
            elastic_ep_scale_timeout=600, watchdog_timeout=300
        )
        manager = mock.Mock()
        manager.is_scaling.return_value = True
        manager.get_effective_ep_size.return_value = LAUNCH_EP
        manager.get_pending_ep_size.return_value = TARGET_EP
        manager.instance.return_value = _state()
        vote = mock.Mock(return_value=False)
        with mock.patch.multiple(
            model_runner_module,
            ElasticEPStateManager=manager,
            get_parallel=lambda: SimpleNamespace(attn_dp_enabled=True),
            grow_request_aligned=lambda: aligned,
            get_scale_cohort=lambda n: None,
            cohort_vote_via_store=vote,
        ):
            runner.maybe_join_ep_ranks()
        return vote

    def test_a_rank_ahead_of_its_peers_does_not_vote(self):
        self._join(aligned=False).assert_not_called()

    def test_votes_once_every_rank_holds_the_request(self):
        self._join(aligned=True).assert_called_once()


if __name__ == "__main__":
    unittest.main()
