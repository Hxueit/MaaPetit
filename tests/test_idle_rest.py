"""Tests for `maapetit.agent.navigation.idle_rest` and `FishingStopController.defer_no_catch`."""
from __future__ import annotations

import os
import random
import unittest
from unittest import mock

from maapetit.agent.fishing_stop import FishingStopController, FishingStopPolicy
from maapetit.agent.navigation import idle_rest as rest_mod
from maapetit.agent.navigation.idle_rest import (
    IdleCoastRestPolicy,
    REST_ENV_VAR,
    compute_lift_chunks,
    resolve_idle_coast_rest_policy,
    run_interruptible_rest,
)


class _FakeSession:
    def __init__(self, speed: str) -> None:
        self.mouse_motion_speed = speed


class TestIdleCoastRestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop(REST_ENV_VAR, None)
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_disabled_by_default_under_instant_and_enabled_when_humanize_active(self) -> None:
        self.assertFalse(resolve_idle_coast_rest_policy(None).enabled)
        self.assertFalse(resolve_idle_coast_rest_policy(_FakeSession("instant")).enabled)
        pol = resolve_idle_coast_rest_policy(_FakeSession("natural"))
        self.assertTrue(pol.enabled)
        self.assertEqual((pol.min_rest_s, pol.max_rest_s), (900.0, 1500.0))

    def test_env_var_overrides_and_custom_range(self) -> None:
        with mock.patch.dict(os.environ, {REST_ENV_VAR: "0"}):
            self.assertFalse(resolve_idle_coast_rest_policy(_FakeSession("natural")).enabled)
        with mock.patch.dict(os.environ, {REST_ENV_VAR: "12-18"}):
            pol = resolve_idle_coast_rest_policy(None)
            self.assertTrue(pol.enabled)
            self.assertEqual((pol.min_rest_s, pol.max_rest_s), (720.0, 1080.0))

    def test_should_trigger_guards_against_quick_rock_turns_and_patrol_only(self) -> None:
        pol = IdleCoastRestPolicy(enabled=True)
        self.assertIsNone(pol.should_trigger(30.0, 3))  # 3 turns but <60s walk -> rock trap guard
        self.assertIsNone(pol.should_trigger(120.0, 1))  # only 1 turn and <240s walk
        self.assertIsNone(pol.should_trigger(300.0, 4, patrol_only=True))
        self.assertIsNotNone(pol.should_trigger(65.0, 2))
        self.assertIsNotNone(pol.should_trigger(245.0, 0))

    def test_plan_rest_seconds_respects_range_and_truncates_by_remaining_duration(self) -> None:
        pol = IdleCoastRestPolicy(enabled=True, min_rest_s=900.0, max_rest_s=1500.0)
        rng = random.Random(42)
        samples = [pol.plan_rest_seconds(rng=rng) for _ in range(40)]
        self.assertTrue(all(900.0 <= s <= 1500.0 for s in samples))
        self.assertGreater(len(set(round(s) for s in samples)), 10)
        self.assertEqual(pol.plan_rest_seconds(remaining_duration_s=300.0, rng=rng), 300.0)
        self.assertEqual(pol.plan_rest_seconds(remaining_duration_s=45.0, rng=rng), 0.0)

    def test_compute_lift_chunks_stays_within_legal_dy_bound(self) -> None:
        for px_per_deg in (4.0, 8.0, 12.0, 18.0):
            chunks = compute_lift_chunks(px_per_deg)
            self.assertGreaterEqual(len(chunks), 2)
            self.assertTrue(all(0 < c <= 220 for c in chunks))
            self.assertGreaterEqual(sum(chunks), 470)
            self.assertLessEqual(sum(chunks), 850)

    def test_run_interruptible_rest_completes_or_stops_promptly(self) -> None:
        clock = [100.0]

        def fake_sleep(s: float) -> None:
            clock[0] += s

        ticks: list[tuple[float, float]] = []
        done, rested = run_interruptible_rest(
            25.0,
            is_stopped=lambda: False,
            is_window_alive=lambda: True,
            on_tick=lambda e, t: ticks.append((e, t)),
            sleep_fn=fake_sleep,
            now_fn=lambda: clock[0],
            poll_s=0.5,
            tick_interval_s=10.0,
        )
        self.assertTrue(done)
        self.assertAlmostEqual(rested, 25.0, places=3)
        self.assertGreaterEqual(len(ticks), 2)

        # Stops promptly when stopped flag flips.
        clock2 = [0.0]
        done2, rested2 = run_interruptible_rest(
            1200.0,
            is_stopped=lambda: clock2[0] >= 1.5,
            is_window_alive=lambda: True,
            sleep_fn=lambda s: clock2.__setitem__(0, clock2[0] + s),
            now_fn=lambda: clock2[0],
            poll_s=0.25,
        )
        self.assertFalse(done2)
        self.assertLessEqual(rested2, 2.0)

    def test_defer_no_catch_prevents_false_5min_timeout_after_rest(self) -> None:
        now = [100.0]
        policy = FishingStopPolicy(mode="coastal", no_catch_stop_minutes=5)
        ctrl = FishingStopController(policy, now_fn=lambda: now[0])
        ctrl.start()
        now[0] += 90.0  # 1.5 min patrol before rest
        rest_s = 1200.0  # 20 min rest
        now[0] += rest_s
        self.assertEqual(ctrl.timed_stop(), "no_catch_reached")
        ctrl.defer_no_catch(rest_s)
        # Should still have 3.5 minutes left before 5-min no-catch triggers (preserving pre-rest 1.5m).
        self.assertIsNone(ctrl.timed_stop())
        now[0] += 211.0
        self.assertEqual(ctrl.timed_stop(), "no_catch_reached")


if __name__ == "__main__":
    unittest.main()
