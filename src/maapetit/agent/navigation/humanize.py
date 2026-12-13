"""Humanized reticle aiming, closed-loop camera steering, and UI click-box jitter helpers.

Isolated in a dedicated module so fork rebases onto upstream `main` stay
minimal-conflict: upstream `controller.py` and `options/Runtime.json` remain untouched.
"""
from __future__ import annotations

import math
import os
import random
from collections.abc import Callable, Generator
from typing import TypedDict

from maapetit.agent.navigation import controller as _ctrl
from maapetit.agent.task_control import active_session, task_time


class ReticleProfile(TypedDict):
    min_dist: float
    min_steps: int
    max_steps: int
    step_span: float
    interval: float
    jitter: float
    arc_ratio: float
    max_arc: float


# Closed-loop reticle pacing keyed by the upstream `MouseMotionSpeed` setting.
# Intervals stay around 8-12ms (1 sub-step per ~60-120Hz frame) with bounded
# total duration (~35-115ms) so moving fish shadows remain trackable.
RETICLE_MOTION_PRESETS: dict[str, ReticleProfile | None] = {
    "instant": None,
    "brisk": {
        "min_dist": 14.0,
        "min_steps": 3,
        "max_steps": 5,
        "step_span": 65.0,
        "interval": 0.0085,
        "jitter": 0.002,
        "arc_ratio": 0.025,
        "max_arc": 6.0,
    },
    "natural": {
        "min_dist": 12.0,
        "min_steps": 4,
        "max_steps": 7,
        "step_span": 46.0,
        "interval": 0.0095,
        "jitter": 0.0025,
        "arc_ratio": 0.03,
        "max_arc": 8.0,
    },
    "relaxed": {
        "min_dist": 10.0,
        "min_steps": 5,
        "max_steps": 10,
        "step_span": 34.0,
        "interval": 0.011,
        "jitter": 0.003,
        "arc_ratio": 0.03,
        "max_arc": 8.0,
    },
}

# Short, zero-arc sub-stepping for closed-loop camera steering (coastal patrol,
# SmoothTurnServo, bazaar bridge, 3D beacon nav, pitch-down). Keeps latency ~15-45ms
# while smoothing visible per-tick camera snaps.
STEER_MOTION_PRESETS: dict[str, ReticleProfile | None] = {
    "instant": None,
    "brisk": {
        "min_dist": 20.0,
        "min_steps": 2,
        "max_steps": 3,
        "step_span": 95.0,
        "interval": 0.011,
        "jitter": 0.002,
        "arc_ratio": 0.0,
        "max_arc": 0.0,
    },
    "natural": {
        "min_dist": 18.0,
        "min_steps": 3,
        "max_steps": 4,
        "step_span": 70.0,
        "interval": 0.010,
        "jitter": 0.002,
        "arc_ratio": 0.0,
        "max_arc": 0.0,
    },
    "relaxed": {
        "min_dist": 16.0,
        "min_steps": 3,
        "max_steps": 5,
        "step_span": 55.0,
        "interval": 0.011,
        "jitter": 0.0025,
        "arc_ratio": 0.0,
        "max_arc": 0.0,
    },
}

_SAFE_MAX_DX_STEP = 280
_SAFE_MAX_DY_STEP = 220


def _ctrl_env_var() -> str:
    return str(getattr(_ctrl, "_HUMANIZE_ENV_VAR", "MAAPETIT_HUMANIZE_MOUSE"))


def _ctrl_env_aliases() -> dict[str, str]:
    return getattr(_ctrl, "_ENV_SPEED_ALIASES", {"0": "instant", "1": "natural"})


def _ctrl_default_speed() -> str:
    return str(getattr(_ctrl, "_DEFAULT_MOUSE_MOTION_SPEED", "instant"))


def resolve_motion_speed(
    explicit: str | None = None,
    session: object | None = None,
) -> str:
    """Resolve active speed name (`instant`/`brisk`/`natural`/`relaxed`).

    Precedence mirrors `controller._resolve_motion_profile`:
    explicit > `MAAPETIT_HUMANIZE_MOUSE` env var > session.mouse_motion_speed > default.
    """
    default_speed = _ctrl_default_speed()
    if isinstance(explicit, str):
        speed = explicit.strip().lower()
    else:
        raw = os.environ.get(_ctrl_env_var())
        aliases = _ctrl_env_aliases()
        env_speed = (
            aliases.get(raw, raw.strip().lower() if raw else None)
            if raw is not None
            else None
        )
        if env_speed is not None:
            speed = env_speed
        elif session is not None:
            speed = str(getattr(session, "mouse_motion_speed", default_speed)).strip().lower()
        else:
            speed = default_speed
    return speed if speed in RETICLE_MOTION_PRESETS else default_speed


def resolve_reticle_profile(
    explicit: str | None = None,
    session: object | None = None,
) -> ReticleProfile | None:
    """Return the reticle sub-step profile for the resolved speed, or None for instant."""
    return RETICLE_MOTION_PRESETS[resolve_motion_speed(explicit, session)]


def _smoothstep(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _split_instant_chunks(dx: int, dy: int, *, max_dy: int = 260) -> list[tuple[int, int]]:
    """Split oversized deltas into legal single-shot chunks for `controller.relative_camera`."""
    if dx == 0 and dy == 0:
        return []
    n = max(1, math.ceil(abs(dy) / max_dy), math.ceil(abs(dx) / _ctrl.MAX_CAMERA_PIXELS))
    if n == 1:
        return [(dx, dy)]
    chunks: list[tuple[int, int]] = []
    sent_x = sent_y = 0
    for i in range(1, n + 1):
        if i == n:
            cx, cy = dx - sent_x, dy - sent_y
        else:
            cx = round(dx * i / n) - sent_x
            cy = round(dy * i / n) - sent_y
        sent_x += cx
        sent_y += cy
        if cx != 0 or cy != 0:
            chunks.append((int(cx), int(cy)))
    return chunks


def reticle_motion_steps(
    dx: int,
    dy: int,
    profile: ReticleProfile,
    *,
    rng: random.Random | None = None,
) -> Generator[tuple[int, int, float], None, None]:
    """Generate smoothstep + bounded micro-arc sub-steps whose sum equals `(dx, dy)` exactly.

    Pure-axis moves (`dx == 0` or `dy == 0`) strictly keep the zero axis at 0 so clamped
    game axes (e.g. pitch limits or max cast radius) never accumulate perpendicular drift.
    """
    if dx == 0 and dy == 0:
        return
    dist = math.hypot(dx, dy)
    if dist < profile["min_dist"] and abs(dy) <= _SAFE_MAX_DY_STEP and abs(dx) <= _SAFE_MAX_DX_STEP:
        yield int(dx), int(dy), 0.0
        return

    rand = rng if rng is not None else random
    raw_steps = round(dist / profile["step_span"])
    steps = max(profile["min_steps"], min(profile["max_steps"], raw_steps))
    # Smoothstep peaks at 1.5x average slope around u=0.5 (plus up to max_arc), so scale
    # by 1.65 when deriving the minimum step count to guarantee every sub-step stays well
    # inside controller.relative_camera's +-MAX_CAMERA_PIXELS / +-300 bounds.
    min_safe_steps = max(
        1,
        math.ceil((abs(dx) * 1.65 + profile["max_arc"]) / _SAFE_MAX_DX_STEP),
        math.ceil((abs(dy) * 1.65 + profile["max_arc"]) / _SAFE_MAX_DY_STEP),
    )
    steps = max(steps, min_safe_steps)

    # Apply a subtle perpendicular arc only for genuine 2D diagonal reticle moves.
    arc_x = 0.0
    arc_y = 0.0
    if dx != 0 and dy != 0 and profile["arc_ratio"] > 0.0 and profile["max_arc"] > 0.0:
        amp = min(profile["max_arc"], dist * profile["arc_ratio"]) * rand.uniform(0.35, 1.0)
        sign = -1.0 if rand.random() < 0.5 else 1.0
        arc_x = (-dy / dist) * amp * sign
        arc_y = (dx / dist) * amp * sign

    interval = profile["interval"]
    jitter = profile["jitter"]
    sent_x = sent_y = 0
    planned: list[tuple[int, int, float]] = []
    for i in range(1, steps + 1):
        if i == steps:
            step_dx = dx - sent_x
            step_dy = dy - sent_y
        else:
            u = i / steps
            frac = _smoothstep(u)
            arc_w = 4.0 * u * (1.0 - u)
            target_x = dx * frac + arc_x * arc_w
            target_y = dy * frac + arc_y * arc_w
            step_dx = round(target_x) - sent_x
            step_dy = round(target_y) - sent_y
        sent_x += step_dx
        sent_y += step_dy
        delay = 0.0 if i == steps else max(0.0, interval + rand.uniform(-jitter, jitter))
        if step_dx != 0 or step_dy != 0:
            planned.append((int(step_dx), int(step_dy), delay))
        elif planned and delay > 0.0:
            prev_dx, prev_dy, prev_delay = planned[-1]
            planned[-1] = (prev_dx, prev_dy, prev_delay + delay)

    if planned:
        last_dx, last_dy, _ = planned[-1]
        planned[-1] = (last_dx, last_dy, 0.0)
    yield from planned


def _smooth_camera(
    controller: _ctrl.ControllerProtocol,
    dx: int,
    dy: int,
    *,
    presets: dict[str, ReticleProfile | None],
    speed: str | None = None,
    dispatch: Callable[..., bool] | None = None,
    split_instant: bool = False,
    complete_on_abort: bool = False,
) -> bool:
    """Shared smooth sub-step dispatcher for reticle and closed-loop camera steering.

    `dispatch` defaults to `None` and resolves `_ctrl.relative_camera` at call time so
    both module-level and controller-level test mocks intercept every sub-step.
    When `complete_on_abort=True`, a mid-gesture focus-lost generation bump (while the
    task is not stopped) flushes the remaining delta in one shot so callers' accumulated
    yaw counters (`sent_yaw_dx`, `turn_in_place_yaw_accum`) stay exact.
    """
    if type(dx) is not int or type(dy) is not int:
        return False
    if dx == 0 and dy == 0:
        return True

    send = dispatch if dispatch is not None else _ctrl.relative_camera
    session = active_session()
    profile = presets[resolve_motion_speed(speed, session)]
    if profile is None:
        if split_instant:
            for cdx, cdy in _split_instant_chunks(dx, dy):
                if not send(controller, cdx, cdy, humanize=False):
                    return False
            return True
        return bool(send(controller, dx, dy, humanize=False))

    generation = getattr(session, "generation", None) if session is not None else None
    sent_x = sent_y = 0

    def _flush_remaining() -> None:
        rem_dx, rem_dy = dx - sent_x, dy - sent_y
        if (rem_dx != 0 or rem_dy != 0) and not (session is not None and getattr(session, "stopped", lambda: False)()):
            send(controller, rem_dx, rem_dy, humanize=False)

    for step_dx, step_dy, delay_s in reticle_motion_steps(dx, dy, profile):
        if session is not None:
            if getattr(session, "stopped", lambda: False)():
                return False
            if getattr(session, "generation", None) != generation:
                if complete_on_abort:
                    _flush_remaining()
                return False
        if not send(controller, step_dx, step_dy, humanize=False):
            return False
        sent_x += step_dx
        sent_y += step_dy
        if session is not None and getattr(session, "generation", None) != generation:
            if complete_on_abort:
                _flush_remaining()
            return False
        if delay_s > 0.0:
            task_time.sleep(delay_s)
            if session is not None and getattr(session, "generation", None) != generation:
                if complete_on_abort:
                    _flush_remaining()
                return False
    return True


def reticle_camera(
    controller: _ctrl.ControllerProtocol,
    dx: int,
    dy: int,
    *,
    speed: str | None = None,
    dispatch: Callable[..., bool] | None = None,
) -> bool:
    """Move the fishing cast reticle smoothly according to `MouseMotionSpeed`."""
    return _smooth_camera(
        controller,
        dx,
        dy,
        presets=RETICLE_MOTION_PRESETS,
        speed=speed,
        dispatch=dispatch,
        split_instant=True,
        complete_on_abort=False,
    )


def steer_camera(
    controller: _ctrl.ControllerProtocol,
    dx: int,
    dy: int,
    *,
    speed: str | None = None,
    dispatch: Callable[..., bool] | None = None,
) -> bool:
    """Smooth closed-loop camera steering/pitch turns with short zero-arc sub-steps."""
    return _smooth_camera(
        controller,
        dx,
        dy,
        presets=STEER_MOTION_PRESETS,
        speed=speed,
        dispatch=dispatch,
        split_instant=False,
        complete_on_abort=True,
    )


def jitter_point(
    x: int,
    y: int,
    *,
    radius: int | tuple[int, int] = 4,
    jitter: bool = True,
    speed: str | None = None,
    rng: random.Random | None = None,
) -> tuple[int, int]:
    """Return a bounded Gaussian-jittered click point in 1280x720 logical coordinates.

    Returns exact `(int(x), int(y))` when `jitter=False`, `MouseMotionSpeed` is `instant`,
    or both radii are `<= 0`. Clamps each axis independently to `+-r` and within `[2, 1277] x [2, 717]`.
    """
    rx, ry = (radius, radius) if isinstance(radius, int) else radius
    if not jitter or (rx <= 0 and ry <= 0):
        return int(x), int(y)
    session = active_session()
    if resolve_motion_speed(speed, session) == "instant":
        return int(x), int(y)

    rand = rng if rng is not None else random
    ox = round(max(-rx, min(rx, rand.gauss(0.0, rx * 0.45)))) if rx > 0 else 0
    oy = round(max(-ry, min(ry, rand.gauss(0.0, ry * 0.45)))) if ry > 0 else 0
    return (
        max(2, min(1277, int(x) + ox)),
        max(2, min(717, int(y) + oy)),
    )


def jitter_box_point(
    box: tuple[int, int, int, int],
    *,
    jitter: bool = True,
    speed: str | None = None,
    rng: random.Random | None = None,
) -> tuple[int, int]:
    """Return a click point inside `box` `(x, y, w, h)` in 1280x720 logical coordinates.

    When `jitter=True` and `MouseMotionSpeed` is enabled (not `instant`) and the box is
    at least 16x16, applies bounded Gaussian offset (`sigma = min(w, h) * 0.12`, clamped
    to `+-25%` of each dimension) so UI clicks avoid hitting the exact same pixel every run.
    """
    x, y, w, h = box
    cx = x + w // 2
    cy = y + h // 2
    if not jitter or w < 16 or h < 16:
        return int(cx), int(cy)
    session = active_session()
    if resolve_motion_speed(speed, session) == "instant":
        return int(cx), int(cy)

    rand = rng if rng is not None else random
    sigma = min(w, h) * 0.12
    max_ox = w * 0.25
    max_oy = h * 0.25
    ox = max(-max_ox, min(max_ox, rand.gauss(0.0, sigma)))
    oy = max(-max_oy, min(max_oy, rand.gauss(0.0, sigma)))
    return int(round(cx + ox)), int(round(cy + oy))


# Triangular (low, mode, high) human reaction/rhythm pauses in seconds, keyed by
# `MouseMotionSpeed`. `"instant"` returns 0.0 (no sleep) so instant mode and unit tests stay unchanged.
HUMAN_PAUSE_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "brisk": {
        "bite_react": (0.10, 0.16, 0.25),
        "pre_cast": (0.12, 0.20, 0.34),
        "post_catch": (0.15, 0.25, 0.42),
    },
    "natural": {
        "bite_react": (0.15, 0.24, 0.38),
        "pre_cast": (0.22, 0.38, 0.65),
        "post_catch": (0.30, 0.50, 0.88),
    },
    "relaxed": {
        "bite_react": (0.20, 0.32, 0.48),
        "pre_cast": (0.35, 0.58, 0.95),
        "post_catch": (0.45, 0.75, 1.25),
    },
}


def human_pause(
    sleep_fn: Callable[[float], object],
    kind: str,
    *,
    speed: str | None = None,
    rng: random.Random | None = None,
) -> float:
    """Sleep a bounded triangular reaction/rhythm pause when `MouseMotionSpeed != instant`."""
    resolved = resolve_motion_speed(speed, active_session())
    spec = HUMAN_PAUSE_PRESETS.get(resolved, {}).get(kind)
    if spec is None:
        return 0.0
    lo, mode, hi = spec
    rand = rng if rng is not None else random
    delay = float(rand.triangular(lo, hi, mode))
    if delay > 0.0:
        sleep_fn(delay)
    return delay


class PatrolSprintCadence:
    """Alternate naturally between sprint bursts and relaxed walking during patrol.

    Always returns True under `MouseMotionSpeed=Instant` so instant mode and existing
    unit tests remain deterministic.
    """

    _PHASE_RANGES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
        "brisk": ((18.0, 34.0), (8.0, 15.0)),
        "natural": ((14.0, 26.0), (11.0, 22.0)),
        "relaxed": ((9.0, 18.0), (15.0, 30.0)),
    }

    def __init__(self, *, speed: str | None = None, rng: random.Random | None = None) -> None:
        self._speed = speed
        self._rng = rng
        self._sprinting = True
        self._next_switch_at: float | None = None

    def allow(self, now: float) -> bool:
        resolved = resolve_motion_speed(self._speed, active_session())
        ranges = self._PHASE_RANGES.get(resolved)
        if ranges is None:
            return True
        rand = self._rng if self._rng is not None else random
        if self._next_switch_at is None:
            self._sprinting = rand.random() < 0.6
            lo, hi = ranges[0] if self._sprinting else ranges[1]
            self._next_switch_at = now + rand.uniform(lo, hi)
            return self._sprinting
        if now >= self._next_switch_at:
            self._sprinting = not self._sprinting
            lo, hi = ranges[0] if self._sprinting else ranges[1]
            self._next_switch_at = now + rand.uniform(lo, hi)
        return self._sprinting
