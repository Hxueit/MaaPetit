"""Intentional idle-coast rest policy for coastal patrol fishing.

Pauses repetitive top-down shoreline loops when both sides of the coast have been
swept without fish, lifting the camera to a natural horizon pitch and resting for a
randomized window (default 15-25 minutes) before resuming.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
import random
import time as wall_time

from maapetit.agent.navigation.humanize import resolve_motion_speed
from maapetit.agent.task_control import active_session

REST_ENV_VAR = "MAAPETIT_COASTAL_REST"
DEFAULT_MIN_REST_MIN = 15.0
DEFAULT_MAX_REST_MIN = 25.0
_MAX_LIFT_CHUNK_DY = 220


@dataclass(frozen=True)
class IdleCoastRestPolicy:
    enabled: bool = False
    min_rest_s: float = DEFAULT_MIN_REST_MIN * 60.0
    max_rest_s: float = DEFAULT_MAX_REST_MIN * 60.0
    min_turnarounds: int = 2
    min_walk_after_turns_s: float = 60.0
    max_idle_walk_s: float = 240.0
    min_effective_rest_s: float = 60.0

    def label_zh(self) -> str:
        lo = int(round(self.min_rest_s / 60.0))
        hi = int(round(self.max_rest_s / 60.0))
        return f"{lo}~{hi} 分钟" if lo != hi else f"{lo} 分钟"

    def should_trigger(
        self,
        walk_since_fish_s: float,
        turns_since_fish: int,
        *,
        patrol_only: bool = False,
    ) -> str | None:
        if not self.enabled or patrol_only:
            return None
        walk_s = max(0.0, float(walk_since_fish_s))
        turns = max(0, int(turns_since_fish))
        if turns >= self.min_turnarounds and walk_s >= self.min_walk_after_turns_s:
            return f"海岸已折返 {turns} 次且累计行走 {int(walk_s)}s 未见鱼影"
        if walk_s >= self.max_idle_walk_s:
            return f"已沿海岸连续行走 {int(walk_s)}s 未见鱼影"
        return None

    def plan_rest_seconds(
        self,
        *,
        remaining_duration_s: float | None = None,
        rng: random.Random | None = None,
    ) -> float:
        if not self.enabled:
            return 0.0
        rand = rng if rng is not None else random
        lo = max(1.0, float(self.min_rest_s))
        hi = max(lo, float(self.max_rest_s))
        rest_s = lo if lo == hi else rand.uniform(lo, hi)
        if remaining_duration_s is not None:
            rest_s = min(rest_s, max(0.0, float(remaining_duration_s)))
            if rest_s < self.min_effective_rest_s:
                return 0.0
        return float(rest_s)


def _parse_rest_env(raw: str) -> IdleCoastRestPolicy | None:
    text = raw.strip().lower()
    if not text:
        return None
    if text in ("0", "false", "off", "no"):
        return IdleCoastRestPolicy(enabled=False)
    if text in ("1", "true", "on", "yes"):
        return IdleCoastRestPolicy(enabled=True)
    parts = [p.strip() for p in text.replace("~", "-").split("-") if p.strip()]
    try:
        if len(parts) == 1:
            mins = float(parts[0])
            if mins > 0.0:
                return IdleCoastRestPolicy(enabled=True, min_rest_s=mins * 60.0, max_rest_s=mins * 60.0)
        elif len(parts) == 2:
            lo_m, hi_m = float(parts[0]), float(parts[1])
            if lo_m > 0.0 and hi_m >= lo_m:
                return IdleCoastRestPolicy(enabled=True, min_rest_s=lo_m * 60.0, max_rest_s=hi_m * 60.0)
    except ValueError:
        return None
    return None


_UNSET = object()


def resolve_idle_coast_rest_policy(session: object = _UNSET) -> IdleCoastRestPolicy:
    """Resolve coastal rest policy: `MAAPETIT_COASTAL_REST` env > `MouseMotionSpeed != instant`."""
    raw = os.environ.get(REST_ENV_VAR)
    if raw is not None:
        parsed = _parse_rest_env(raw)
        if parsed is not None:
            return parsed
    resolved_session = active_session() if session is _UNSET else session
    enabled = resolve_motion_speed(None, resolved_session) != "instant"
    return IdleCoastRestPolicy(enabled=enabled)


def compute_lift_chunks(px_per_deg: float = 8.0) -> list[int]:
    """Split a sensitivity-scaled horizon-lift pitch delta into legal `<=220` chunks."""
    scale = max(0.85, min(1.5, float(px_per_deg) / 8.0))
    total = int(round(560.0 * scale))
    n = max(1, math.ceil(total / _MAX_LIFT_CHUNK_DY))
    chunks: list[int] = []
    sent = 0
    for i in range(1, n + 1):
        val = total - sent if i == n else round(total * i / n) - sent
        sent += val
        if val > 0:
            chunks.append(int(val))
    return chunks


def run_interruptible_rest(
    duration_s: float,
    *,
    is_stopped: Callable[[], bool],
    is_window_alive: Callable[[], bool],
    on_tick: Callable[[float, float], None] | None = None,
    sleep_fn: Callable[[float], object] = wall_time.sleep,
    now_fn: Callable[[], float] = wall_time.monotonic,
    poll_s: float = 0.25,
    tick_interval_s: float = 10.0,
) -> tuple[bool, float]:
    """Sleep up to `duration_s` without stealing focus; wakes promptly on stop or window close."""
    total_s = max(0.0, float(duration_s))
    start = float(now_fn())
    deadline = start + total_s
    next_tick = start
    while True:
        now = float(now_fn())
        elapsed = max(0.0, now - start)
        if is_stopped() or not is_window_alive():
            return (False, elapsed)
        if now >= deadline:
            return (True, elapsed)
        if on_tick is not None and now >= next_tick:
            on_tick(elapsed, total_s)
            next_tick = now + max(1.0, float(tick_interval_s))
        sleep_fn(min(poll_s, max(0.01, deadline - now)))
