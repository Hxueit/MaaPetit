"""Tests for `maapetit.agent.navigation.humanize` (reticle smoothing and click-box jitter)."""
from __future__ import annotations

import os
import random
import unittest
from unittest import mock

from maapetit.agent.navigation import controller as ctrl_mod
from maapetit.agent.navigation import humanize as hum_mod
from maapetit.agent.navigation.humanize import (
    RETICLE_MOTION_PRESETS,
    STEER_MOTION_PRESETS,
    jitter_box_point,
    jitter_point,
    resolve_motion_speed,
    reticle_camera,
    reticle_motion_steps,
    steer_camera,
)


class _FakeSession:
    def __init__(
        self,
        *,
        speed: str = "natural",
        bump_generation_on_sleep: int | None = None,
        stop_on_sleep: int | None = None,
    ) -> None:
        self.mouse_motion_speed = speed
        self.generation = 0
        self._stopped = False
        self._bump_on_sleep = bump_generation_on_sleep
        self._stop_on_sleep = stop_on_sleep
        self._sleep_count = 0

    def stopped(self) -> bool:
        return self._stopped

    def on_sleep(self) -> None:
        self._sleep_count += 1
        if self._bump_on_sleep is not None and self._sleep_count >= self._bump_on_sleep:
            self.generation += 1
        if self._stop_on_sleep is not None and self._sleep_count >= self._stop_on_sleep:
            self._stopped = True


class TestReticleMotionSteps(unittest.TestCase):
    def test_steps_sum_exact_and_respect_bounds(self) -> None:
        rng = random.Random(42)
        for speed in ("brisk", "natural", "relaxed"):
            profile = RETICLE_MOTION_PRESETS[speed]
            assert profile is not None
            for dx, dy in [
                (260, -140),
                (-460, 250),
                (520, -340),
                (30, 25),
                (-18, -18),
                (0, 240),
                (-300, 0),
            ]:
                with self.subTest(speed=speed, dx=dx, dy=dy):
                    steps = list(reticle_motion_steps(dx, dy, profile, rng=rng))
                    self.assertGreaterEqual(len(steps), 2)
                    self.assertEqual(sum(s[0] for s in steps), dx)
                    self.assertEqual(sum(s[1] for s in steps), dy)
                    self.assertEqual(steps[-1][2], 0.0)
                    for step_dx, step_dy, delay_s in steps:
                        self.assertLessEqual(abs(step_dx), ctrl_mod.MAX_CAMERA_PIXELS)
                        self.assertLessEqual(abs(step_dy), 300)
                        self.assertGreaterEqual(delay_s, 0.0)

    def test_pure_axis_moves_never_introduce_perpendicular_arc(self) -> None:
        rng = random.Random(7)
        profile = RETICLE_MOTION_PRESETS["natural"]
        assert profile is not None
        for dx, dy in [(280, 0), (-320, 0), (0, 240), (0, -260)]:
            steps = list(reticle_motion_steps(dx, dy, profile, rng=rng))
            self.assertGreater(len(steps), 1)
            if dx == 0:
                self.assertTrue(all(s[0] == 0 for s in steps))
            if dy == 0:
                self.assertTrue(all(s[1] == 0 for s in steps))
            self.assertEqual((sum(s[0] for s in steps), sum(s[1] for s in steps)), (dx, dy))

    def test_short_move_below_min_dist_is_single_step(self) -> None:
        profile = RETICLE_MOTION_PRESETS["natural"]
        assert profile is not None
        self.assertEqual(list(reticle_motion_steps(5, -4, profile)), [(5, -4, 0.0)])


class TestReticleCamera(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_instant_sends_single_call_via_controller_relative_camera(self) -> None:
        calls: list[tuple[int, int, object]] = []

        def fake_rel(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy, humanize))
            return True

        with (
            mock.patch.object(ctrl_mod, "relative_camera", side_effect=fake_rel),
            mock.patch.object(hum_mod, "active_session", return_value=None),
        ):
            ok = reticle_camera(object(), 220, -110)

        self.assertTrue(ok)
        self.assertEqual(calls, [(220, -110, False)])

    def test_instant_splits_oversized_dy_legally(self) -> None:
        calls: list[tuple[int, int]] = []

        def fake_rel(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy))
            return True

        with (
            mock.patch.object(ctrl_mod, "relative_camera", side_effect=fake_rel),
            mock.patch.object(hum_mod, "active_session", return_value=None),
        ):
            ok = reticle_camera(object(), 400, -340, speed="instant")

        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)
        self.assertEqual((sum(c[0] for c in calls), sum(c[1] for c in calls)), (400, -340))
        self.assertTrue(all(abs(c[1]) <= 260 for c in calls))

    def test_natural_session_substeps_via_patched_controller_relative_camera(self) -> None:
        calls: list[tuple[int, int, object]] = []
        sleeps: list[float] = []
        session = _FakeSession(speed="natural")

        def fake_rel(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy, humanize))
            return True

        with (
            mock.patch.object(ctrl_mod, "relative_camera", side_effect=fake_rel),
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda s: sleeps.append(s)),
        ):
            ok = reticle_camera(object(), 300, -150)

        self.assertTrue(ok)
        self.assertGreater(len(calls), 2)
        self.assertTrue(all(h is False for _, _, h in calls))
        self.assertEqual((sum(c[0] for c in calls), sum(c[1] for c in calls)), (300, -150))
        self.assertEqual(len(sleeps), len(calls) - 1)

    def test_generation_bump_mid_gesture_aborts_and_returns_false(self) -> None:
        calls: list[tuple[int, int]] = []
        session = _FakeSession(speed="relaxed", bump_generation_on_sleep=2)

        def fake_rel(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy))
            return True

        with (
            mock.patch.object(ctrl_mod, "relative_camera", side_effect=fake_rel),
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda _s: session.on_sleep()),
        ):
            ok = reticle_camera(object(), 360, -180)

        self.assertFalse(ok)
        self.assertEqual(len(calls), 2)

    def test_substep_failure_aborts_and_returns_false(self) -> None:
        calls: list[tuple[int, int]] = []
        session = _FakeSession(speed="natural")

        def fake_rel(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy))
            return len(calls) < 2

        with (
            mock.patch.object(ctrl_mod, "relative_camera", side_effect=fake_rel),
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda _s: None),
        ):
            ok = reticle_camera(object(), 280, -120)

        self.assertFalse(ok)
        self.assertEqual(len(calls), 2)


class TestJitterBoxPoint(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_instant_or_disabled_or_small_box_returns_exact_center(self) -> None:
        with mock.patch.object(hum_mod, "active_session", return_value=None):
            self.assertEqual(jitter_box_point((100, 200, 80, 40)), (140, 220))
        session = _FakeSession(speed="natural")
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            self.assertEqual(jitter_box_point((100, 200, 80, 40), jitter=False), (140, 220))
            self.assertEqual(jitter_box_point((100, 200, 12, 40)), (106, 220))
            self.assertEqual(jitter_box_point((100, 200, 80, 14)), (140, 207))

    def test_natural_jitter_stays_within_inner_half_of_box(self) -> None:
        session = _FakeSession(speed="natural")
        rng = random.Random(123)
        box = (100, 200, 80, 40)
        pts = set()
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            for _ in range(100):
                px, py = jitter_box_point(box, rng=rng)
                self.assertGreaterEqual(px, 120)
                self.assertLessEqual(px, 160)
                self.assertGreaterEqual(py, 210)
                self.assertLessEqual(py, 230)
                pts.add((px, py))
        self.assertGreater(len(pts), 10)

    def test_resolve_speed_env_override(self) -> None:
        with mock.patch.dict(os.environ, {"MAAPETIT_HUMANIZE_MOUSE": "1"}):
            self.assertEqual(resolve_motion_speed(None, None), "natural")
        with mock.patch.dict(os.environ, {"MAAPETIT_HUMANIZE_MOUSE": "0"}):
            self.assertEqual(resolve_motion_speed(None, _FakeSession(speed="relaxed")), "instant")


class TestSteerCamera(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_preset_keys_match_reticle_presets(self) -> None:
        self.assertEqual(set(STEER_MOTION_PRESETS.keys()), set(RETICLE_MOTION_PRESETS.keys()))

    def test_instant_calls_dispatch_once_with_humanize_false(self) -> None:
        calls: list[tuple[int, int, object]] = []

        def fake_dispatch(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy, humanize))
            return True

        with mock.patch.object(hum_mod, "active_session", return_value=None):
            ok = steer_camera(object(), 165, 0, dispatch=fake_dispatch)

        self.assertTrue(ok)
        self.assertEqual(calls, [(165, 0, False)])

    def test_natural_substeps_sum_exact_and_pure_axis_has_zero_cross_axis(self) -> None:
        calls: list[tuple[int, int, object]] = []
        session = _FakeSession(speed="natural")

        def fake_dispatch(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy, humanize))
            return True

        with (
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda _s: None),
        ):
            ok = steer_camera(object(), -180, 0, dispatch=fake_dispatch)

        self.assertTrue(ok)
        self.assertGreaterEqual(len(calls), 3)
        self.assertTrue(all(dy == 0 and h is False for _, dy, h in calls))
        self.assertEqual(sum(dx for dx, _, _ in calls), -180)

    def test_generation_bump_flushes_remaining_delta_to_preserve_accumulated_yaw(self) -> None:
        calls: list[tuple[int, int]] = []
        session = _FakeSession(speed="relaxed", bump_generation_on_sleep=1)

        def fake_dispatch(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy))
            return True

        with (
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda _s: session.on_sleep()),
        ):
            ok = steer_camera(object(), 240, 0, dispatch=fake_dispatch)

        self.assertFalse(ok)
        self.assertEqual(len(calls), 2)
        self.assertEqual(sum(dx for dx, _ in calls), 240)
        self.assertEqual(sum(dy for _, dy in calls), 0)

    def test_stopped_session_does_not_flush_remaining_delta(self) -> None:
        calls: list[tuple[int, int]] = []
        session = _FakeSession(speed="relaxed", stop_on_sleep=1)

        def fake_dispatch(ctrl, dx, dy, *, humanize=None):
            calls.append((dx, dy))
            return True

        with (
            mock.patch.object(hum_mod, "active_session", return_value=session),
            mock.patch.object(hum_mod.task_time, "sleep", side_effect=lambda _s: session.on_sleep()),
        ):
            ok = steer_camera(object(), 240, 0, dispatch=fake_dispatch)

        self.assertFalse(ok)
        self.assertEqual(len(calls), 1)
        self.assertLess(sum(dx for dx, _ in calls), 240)


class TestJitterPoint(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_instant_or_disabled_or_zero_radius_returns_exact_point(self) -> None:
        with mock.patch.object(hum_mod, "active_session", return_value=None):
            self.assertEqual(jitter_point(590, 660, radius=(28, 10)), (590, 660))
        session = _FakeSession(speed="natural")
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            self.assertEqual(jitter_point(590, 660, radius=(28, 10), jitter=False), (590, 660))
            self.assertEqual(jitter_point(590, 660, radius=0), (590, 660))
            self.assertEqual(jitter_point(590, 660, radius=(0, 0)), (590, 660))

    def test_natural_point_stays_within_bounds_and_clamps_screen_edges(self) -> None:
        session = _FakeSession(speed="natural")
        rng = random.Random(99)
        pts = set()
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            for _ in range(150):
                px, py = jitter_point(590, 660, radius=(28, 10), rng=rng)
                self.assertGreaterEqual(px, 562)
                self.assertLessEqual(px, 618)
                self.assertGreaterEqual(py, 650)
                self.assertLessEqual(py, 670)
                pts.add((px, py))
            self.assertGreater(len(pts), 20)
            # Single-axis zero keeps that axis fixed.
            for _ in range(30):
                px, py = jitter_point(590, 660, radius=(20, 0), rng=rng)
                self.assertEqual(py, 660)
            # Edge clamping stays inside [2, 1277] x [2, 717].
            for _ in range(30):
                px, py = jitter_point(3, 716, radius=(20, 20), rng=rng)
                self.assertGreaterEqual(px, 2)
                self.assertLessEqual(py, 717)


class TestHumanPauseAndSprintCadence(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MAAPETIT_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_human_pause_instant_is_noop(self) -> None:
        slept: list[float] = []
        with mock.patch.object(hum_mod, "active_session", return_value=None):
            d = hum_mod.human_pause(slept.append, "bite_react")
        self.assertEqual(d, 0.0)
        self.assertEqual(slept, [])

    def test_human_pause_natural_bounds(self) -> None:
        session = _FakeSession(speed="natural")
        rng = random.Random(123)
        slept: list[float] = []
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            for kind, (lo, _mode, hi) in hum_mod.HUMAN_PAUSE_PRESETS["natural"].items():
                slept.clear()
                for _ in range(40):
                    d = hum_mod.human_pause(slept.append, kind, rng=rng)
                    self.assertGreaterEqual(d, lo)
                    self.assertLessEqual(d, hi)
                self.assertEqual(len(slept), 40)

    def test_patrol_sprint_cadence_instant_always_true_and_natural_alternates(self) -> None:
        cadence_inst = hum_mod.PatrolSprintCadence()
        with mock.patch.object(hum_mod, "active_session", return_value=None):
            for t in range(0, 200, 5):
                self.assertTrue(cadence_inst.allow(float(t)))

        session = _FakeSession(speed="natural")
        cadence_nat = hum_mod.PatrolSprintCadence(rng=random.Random(7))
        seen: set[bool] = set()
        with mock.patch.object(hum_mod, "active_session", return_value=session):
            for t in range(0, 120, 2):
                seen.add(cadence_nat.allow(float(t)))
        self.assertEqual(seen, {True, False})


if __name__ == "__main__":
    unittest.main()
