"""Only the mlp_sync gather clears DRAIN: a timer exit would gate a survivor's batch
step while a held retiree still posts mlp_sync."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import time
import unittest
from types import SimpleNamespace
from unittest import mock

import sglang.srt.elastic_ep.elastic_ep as eep
from sglang.srt.elastic_ep.elastic_ep import (
    departure_announce,
    departure_cleared,
    departure_observe,
    departure_pending,
    departure_reset,
    shrink_drain_aligned,
    shrink_drain_mark,
    shrink_drain_observe,
    shrink_drain_pending,
)
from sglang.test.test_utils import CustomTestCase


class TestDepartureGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        departure_reset()
        self.addCleanup(departure_reset)

    def test_announce_stops_holding_the_cohort(self):
        self.assertTrue(departure_pending())
        departure_announce()
        departure_announce()
        self.assertFalse(departure_pending())

    def test_time_alone_never_clears(self):
        departure_announce()
        later = SimpleNamespace(monotonic=lambda: time.monotonic() + 3600.0)
        with mock.patch.object(eep, "time", later):
            self.assertFalse(departure_cleared())

    def test_the_gather_verdict_clears_and_reset_rearms(self):
        departure_announce()
        departure_observe(True)
        self.assertTrue(departure_cleared())
        departure_observe(False)
        self.assertFalse(departure_cleared())
        departure_reset()
        self.assertTrue(departure_pending())
        self.assertFalse(departure_cleared())


class TestShrinkDrainGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(shrink_drain_mark, False)
        self.addCleanup(shrink_drain_observe, False)

    def test_entering_drain_stops_holding_and_only_the_gather_aligns(self):
        shrink_drain_mark(False)
        shrink_drain_observe(False)
        self.assertTrue(shrink_drain_pending())
        shrink_drain_mark(True)
        self.assertFalse(shrink_drain_pending())
        self.assertFalse(shrink_drain_aligned(), "this rank alone is not the cohort")
        shrink_drain_observe(True)
        self.assertTrue(shrink_drain_aligned())
        shrink_drain_mark(False)
        self.assertTrue(shrink_drain_pending())


if __name__ == "__main__":
    unittest.main()
