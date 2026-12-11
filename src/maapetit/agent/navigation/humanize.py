"""Humanized reticle aiming motion and UI click-box jitter helpers.

Isolated in a dedicated module so fork rebases onto upstream `main` stay
minimal-conflict: upstream `controller.py`, `fishing_shared.py`, and
`options/Runtime.json` remain untouched.
"""
from __future__ import annotations

import math
import os
import random
from collections.abc import Generator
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


def reticle_camera(
    controller: _ctrl.ControllerProtocol,
    dx: int,
    dy: int,
    *,
    speed: str | None = None,
) -> bool:
    """Move the fishing cast reticle smoothly according to `MouseMotionSpeed`.

    Always dispatches sub-steps via `_ctrl.relative_camera(..., humanize=False)` so
    existing `controller.relative_camera` mocks and per-step `ClipCursor` confinement work
    unchanged. Returns False immediately if a pause/focus-lost generation bump occurs
    mid-gesture so callers can clear stale calibration history.
    """
    if type(dx) is not int or type(dy) is not int:
        return False
    if dx == 0 and dy == 0:
        return True

    session = active_session()
    profile = resolve_reticle_profile(speed, session)
    if profile is None:
        for cdx, cdy in _split_instant_chunks(dx, dy):
            if not _ctrl.relative_camera(controller, cdx, cdy, humanize=False):
                return False
        return True

    generation = getattr(session, "generation", None) if session is not None else None
    for step_dx, step_dy, delay_s in reticle_motion_steps(dx, dy, profile):
        if session is not None:
            if getattr(session, "stopped", lambda: False)():
                return False
            if getattr(session, "generation", None) != generation:
                return False
        if not _ctrl.relative_camera(controller, step_dx, step_dy, humanize=False):
            return False
        if session is not None and getattr(session, "generation", None) != generation:
            return False
        if delay_s > 0.0:
            task_time.sleep(delay_s)
            if session is not None and getattr(session, "generation", None) != generation:
                return False
    return True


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
