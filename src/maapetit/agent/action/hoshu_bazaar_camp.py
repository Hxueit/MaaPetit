"""Hoshu 自研：星空街市桥上蹲池自动钓鱼（`maapetit.hoshu_bazaar_camp`）。

玩家手动站到星空街市拱桥中央、紧靠栏杆、俯视面向水池后启动；全程不下桥、不跨桥、不转身：

1. 双通道鱼影：`segment_bazaar_canal` 水池掩码（向内腐蚀避开池壁/栏杆）内合并 ONNX 鱼影模型与
   「池底局部暗斑」检测。暗斑背景只用池底像素做归一化高斯估计（池壁亮钴蓝不参与），且要求强对比峰值，
   柔边低对比的鱼影子与池底纹路会被丢弃。连续多帧位置稳定/慢游才确认；长时间纹丝不动的暗斑视为池底标记拉黑，
   自身横移/微晃视角后清空，不残留假背景。
2. 只钓中近区可达鱼（`min_fish_y` 以下、桥栏杆之上），远端鱼不硬抛。
3. 他人浮漂/鱼线在池内时避让等待，绝不抢杆；锁定后随机 0.8–2.2 s 拟人反应延迟。
4. 正前方 `|x-640|<=180` 原地抛竿；偏左/右按 A/D 短按轻移，累计横移时长双向限幅，并在横移后
   复核正前方仍是水面，否则立刻撤回并锁死该方向。
5. 复用 `aim_and_cast_reticle`、`finish_cast_and_reel`、自动装备鱼竿/吃喝、断线重连；
   联机生机值耗尽、背包已满、最长挂机时长到达时安全停止。
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
import random
from typing import Any

import cv2
import numpy as np
from maa.custom_action import CustomAction

from maapetit.agent.bazaar_fishing_vision import (
    BAZAAR_RED_LINE_ROI,
    BazaarOtherCastHit,
    build_bazaar_hud_mask,
    detect_bazaar_other_player_cast,
    segment_bazaar_canal,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_ai import get_fish_detector
from maapetit.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    CoastalVision,
    FishShadow,
    aim_and_cast_reticle,
    detect_runtime_reticle,
)
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_shared import (
    CastCaught,
    CastDurationReached,
    CastNetworkFailed,
    CastNetworkRecovered,
    CastReelPolicy,
    CastStamina,
    CastStopped,
    FallbackEatBlocked,
    FallbackEatStopped,
    FallbackEatUnconfirmed,
    FishingModeConfig,
    StaminaExhausted,
    check_network_guard,
    ensure_stamina,
    finish_cast_and_reel,
    try_fallback_eat,
)
from maapetit.agent.fishing_stats import FishingSessionTracker
from maapetit.agent.fishing_vision import (
    CENTER_TOAST_ROI,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    FishingVision,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    format_harvest_summary,
    has_fishing_blocking_popup_cue,
)
from maapetit.agent.food_vision import FoodVision, dismiss_overeat_confirm
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation import controller as _nav_ctrl
from maapetit.agent.navigation.humanize import steer_camera
from maapetit.agent.network_recovery import NetworkFatal, NetworkReconnectGuard, NetworkRecovered, NetworkStopped
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import active_clock, task_time

MODE_LABEL = "桥上蹲池钓鱼"
BAG_FULL_KEYWORDS = ("背包已满", "背包空间不足", "背包满了")
MAX_MINUTES_CHOICES = (0, 30, 45, 60, 90)

_MODE = FishingModeConfig(mode_label=MODE_LABEL, pitch_steps=7, pitch_dy=200, pitch_settle_s=0.10)
_POLICY = CastReelPolicy(
    unconfirmed_cast_log_fmt="第 {cast_idx} 次抛竿未确认入水，继续蹲守。",
    escaped_retract_log_fmt="第 {cast_idx} 竿鱼影已游走，提前收竿。",
    incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}），继续蹲守。",
    red_line_bounds=BAZAAR_RED_LINE_ROI,
)

# ---------------------------------------------------------------- vision


@dataclass(frozen=True)
class CampConfig:
    min_fish_y: float = 215.0           # 桥上最远抛竿落点约 y≈237，留 ~20px 余量
    front_half_width: float = 210.0     # |x-640| 内视为正前方，原地抛竿
    strafe_step_s: tuple[float, float] = (0.10, 0.16)
    max_strafe_s: float = 0.45          # 单侧累计横移时长上限（秒）
    reface_gap_s: tuple[float, float] = (0.08, 0.12)
    reface_hold_s: tuple[float, float] = (0.26, 0.34)
    reaction_s: tuple[float, float] = (0.8, 2.2)
    fidget_after_s: tuple[float, float] = (150.0, 300.0)
    confirm_frames: int = 2
    confirm_max_move_px: float = 60.0
    static_mark_s: float = 25.0


# 暗斑通道阈值：用两张实拍标定。远端真鱼峰值 ~48，鱼影子 ~20，空池池底纹路 <=23。
DARK_PEAK_MIN = 28.0
DARK_MEAN_MIN = 18.0
_DARK_SIGMA = 20.0
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_K_FLOOR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
_K_WATER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass(frozen=True)
class PoolView:
    water: Frame        # 原始水池掩码
    inner: Frame        # 向内腐蚀后的检测区域
    floor: Frame        # 池底（不含亮钴蓝池壁）
    rail_y: float       # 正前方栏杆上沿（水面最下沿的中位数）


def analyze_pool(bgr: Frame, water: Frame | None = None) -> PoolView:
    water = segment_bazaar_canal(bgr) if water is None else water
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, v = hsv[:, :, 0], hsv[:, :, 2]
    # 自适应池底色域（以水池内缩核的中位 H/V 为锚点），既剔除亮钴蓝池壁又兼容黄昏/夜间光照变化。
    core = cv2.erode(water, _K_WATER)
    sample_mask = core > 0 if cv2.countNonZero(core) >= 200 else (water > 0)
    if np.any(sample_mask):
        h_med = int(round(float(np.median(h[sample_mask]))))
        v_med = float(np.median(v[sample_mask]))
        h_diff = np.abs(h.astype(np.int16) - h_med)
        v_lo = max(35.0, v_med - 45.0)
        v_hi = min(230.0, v_med + 40.0)
        floor = ((water > 0) & (h_diff <= 4) & (v >= v_lo) & (v <= v_hi)).astype(np.uint8) * 255
    else:
        floor = np.zeros_like(water)
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, _K_CLOSE)
    inner = cv2.bitwise_and(cv2.erode(floor, _K_FLOOR), cv2.erode(water, _K_WATER))
    inner[build_bazaar_hud_mask(*inner.shape[:2]) > 0] = 0
    bottoms = [int(np.nonzero(water[:, x])[0][-1]) for x in range(400, 881, 20) if water[:, x].any()]
    rail_y = float(np.median(bottoms)) if bottoms else float(bgr.shape[0])
    return PoolView(water=water, inner=inner, floor=floor, rail_y=rail_y)


def detect_dark_spot_fish(bgr: Frame, view: PoolView) -> list[FishShadow]:
    """池底局部暗斑：单帧空间检测（无时间背景，不会因移动残留），只保留强对比的紧凑暗斑。"""
    vf = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32), (5, 5), 0)
    fm = (view.floor > 0).astype(np.float32)
    bg = cv2.GaussianBlur(vf * fm, (0, 0), _DARK_SIGMA) / np.maximum(cv2.GaussianBlur(fm, (0, 0), _DARK_SIGMA), 1e-3)
    dv = bg - vf
    dv[view.inner == 0] = 0
    mask = cv2.morphologyEx(((dv >= 13.0) * 255).astype(np.uint8), cv2.MORPH_OPEN, _K_OPEN)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    px, py = PLAYER_SCREEN_CENTER
    out: list[FishShadow] = []
    for i in range(1, n):
        x, y, w, h, area = (int(a) for a in st[i])
        if not (160 <= area <= 2500 and w <= 90 and h <= 70 and max(w, h) <= 3.2 * max(1, min(w, h))):
            continue
        vals = dv[lab == i]
        peak, mean = float(vals.max()), float(vals.mean())
        if peak < DARK_PEAK_MIN or mean < DARK_MEAN_MIN:
            continue
        cx, cy = float(cen[i][0]), float(cen[i][1])
        out.append(FishShadow(cx, cy, area, round(peak, 1), (x, y, w, h), math.hypot(cx - px, cy - py), False, "dark_spot"))
    return out


def detect_camp_fish(bgr: Frame, view: PoolView | None = None, *, use_ai: bool = True) -> list[FishShadow]:
    """ONNX 鱼影 + 池底暗斑双通道，同一条鱼（45px 内）优先保留模型结果。"""
    view = analyze_pool(bgr) if view is None else view
    fishes: list[FishShadow] = []
    ai = get_fish_detector() if use_ai else None
    if ai is not None:
        for d in ai.detect(bgr, conf_fish=0.25, conf_gold=0.35, min_y=75, max_y=600,
                           hud_mask=build_bazaar_hud_mask(*bgr.shape[:2]), water_mask=view.water):
            fishes.append(FishShadow(d.cx, d.cy, d.area_px, round(d.confidence * 100.0, 1), d.box,
                                     d.dist_to_player, d.is_gold, "ai_gold" if d.is_gold else "ai_fish"))
    for f in detect_dark_spot_fish(bgr, view):
        if all(math.hypot(f.cx - g.cx, f.cy - g.cy) > 45.0 for g in fishes):
            fishes.append(f)
    return fishes


def is_reachable(fish: FishShadow, view: PoolView, cfg: CampConfig) -> bool:
    """中近区可达：不高于最远落点线，且在桥栏杆之上。"""
    return cfg.min_fish_y <= fish.cy <= view.rail_y - 12.0


def pick_target(fishes: Iterable[FishShadow], cfg: CampConfig) -> FishShadow | None:
    """金边优先 → 正前方优先 → 越近（y 越大）越优先。"""
    ranked = sorted(fishes, key=lambda f: (not f.is_gold, abs(f.cx - 640.0) > cfg.front_half_width, -f.cy))
    return ranked[0] if ranked else None


@dataclass
class _Track:
    x: float
    y: float
    hits: int
    seen_at: float
    since: float
    fish: FishShadow


@dataclass
class FishConfirmer:
    """多帧确认：同一位置附近连续出现 `frames` 帧（每帧位移 <= max_move_px）才算真鱼。"""

    frames: int = 2
    max_move_px: float = 60.0
    stale_s: float = 1.5
    _tracks: list[_Track] = field(default_factory=list)

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, fishes: Iterable[FishShadow], now: float) -> list[FishShadow]:
        self._tracks = [t for t in self._tracks if now - t.seen_at <= self.stale_s]
        used: set[int] = set()
        for f in fishes:
            best = min(
                (t for i, t in enumerate(self._tracks) if i not in used),
                key=lambda t: math.hypot(t.x - f.cx, t.y - f.cy),
                default=None,
            )
            if best is not None and math.hypot(best.x - f.cx, best.y - f.cy) <= self.max_move_px:
                used.add(self._tracks.index(best))
                best.x, best.y, best.hits, best.seen_at, best.fish = f.cx, f.cy, best.hits + 1, now, f
            else:
                self._tracks.append(_Track(f.cx, f.cy, 1, now, now, f))
                used.add(len(self._tracks) - 1)
        return [t.fish for t in self._tracks if t.seen_at == now and t.hits >= self.frames]


@dataclass
class StaticMarkFilter:
    """长时间（`hold_s`）纹丝不动（<=8px）的暗斑视为池底标记；任何自身移动后 `reset()`。"""

    hold_s: float = 25.0
    _anchors: list[list[float]] = field(default_factory=list)   # [x, y, first_seen, last_seen]

    def reset(self) -> None:
        self._anchors.clear()

    def filter(self, fishes: Iterable[FishShadow], now: float) -> list[FishShadow]:
        out: list[FishShadow] = []
        for f in fishes:
            if f.source != "dark_spot":
                out.append(f)
                continue
            a = next((a for a in self._anchors if math.hypot(a[0] - f.cx, a[1] - f.cy) <= 8.0), None)
            if a is None:
                self._anchors.append([f.cx, f.cy, now, now])
                out.append(f)
                continue
            a[3] = now
            if now - a[2] < self.hold_s:
                out.append(f)
        self._anchors = [a for a in self._anchors if now - a[3] <= 3.0 or now - a[2] >= self.hold_s]
        return out


# ---------------------------------------------------------------- motion & stop rules


@dataclass
class StrafeBudget:
    """桥面限幅横移：offset 为累计按键秒数（左负右正），任一方向不超过 `max_s`。"""

    max_s: float = 0.45
    offset: float = 0.0
    locked: set[str] = field(default_factory=set)

    def plan(self, fish_x: float, cfg: CampConfig, rng: random.Random) -> tuple[str, float] | None | str:
        """返回 None=正前方原地抛；("left"/"right", 秒)=轻移一步；"blocked"=已到横移上限。"""
        dx = fish_x - 640.0
        if abs(dx) <= cfg.front_half_width:
            return None
        key = "left" if dx < 0 else "right"
        sign = -1.0 if key == "left" else 1.0
        room = self.max_s - sign * self.offset
        step = min(rng.uniform(*cfg.strafe_step_s), room)
        if key in self.locked or step < 0.05:
            return "blocked"
        return (key, round(step, 3))

    def apply(self, key: str, seconds: float) -> None:
        self.offset += -seconds if key == "left" else seconds

    def recenter_step(self, cfg: CampConfig, rng: random.Random) -> tuple[str, float] | None:
        if abs(self.offset) < 0.05:
            return None
        key = "right" if self.offset < 0 else "left"
        return (key, round(min(abs(self.offset), rng.uniform(*cfg.strafe_step_s)), 3))


def front_is_water(view: PoolView) -> bool:
    """正前方（屏幕中下部）仍是水池：确认还站在桥栏杆前，没走偏/下桥。"""
    band = view.water[220:int(max(240, view.rail_y - 10)), 590:690]
    return band.size > 0 and float(np.count_nonzero(band)) / band.size >= 0.55


def parse_max_minutes(raw: Any) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 45
    return val if val in MAX_MINUTES_CHOICES else 45


class CampStopClock:
    """最长挂机时长（按暂停后有效运行时间计）；0 = 不限。"""

    def __init__(self, max_minutes: int, clock: Callable[[], float]) -> None:
        self.max_s = max(0, int(max_minutes)) * 60.0
        self._clock = clock
        self._start = clock()

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._start)

    def expired(self) -> bool:
        return self.max_s > 0.0 and self.elapsed() >= self.max_s


def session_stop_reason(runtime: Any, frame: Frame) -> str | None:
    """中央提示：联机生机值耗尽 / 背包已满 → 安全停止原因。"""
    if runtime.find_text(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True):
        return "联机生机值已耗尽"
    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame):
        return "背包已满"
    return None


def same_other_cast(a: BazaarOtherCastHit, b: BazaarOtherCastHit, max_dist_px: float = 120.0) -> bool:
    return a.kind == b.kind and math.hypot(b.cx - a.cx, b.cy - a.cy) <= max_dist_px


# ---------------------------------------------------------------- action


@agent_action("maapetit.hoshu_bazaar_camp")
class HoshuBazaarCampAction(CustomAction):
    """星空街市桥上蹲池自动钓鱼：原地蹲守 + 桥面限幅横移，不下桥、不转身。"""

    def _hold(self, adapter: Any, key: str, seconds: float) -> None:
        b = adapter.bindings.get(key)
        adapter.check()
        adapter._down(b)
        try:
            adapter.wait(seconds, restore=False)
        finally:
            adapter._up(b)

    def _other_cast(self, runtime: Any, vision: Any, frame: Frame) -> BazaarOtherCastHit | None:
        """两帧确认池内有他人浮漂/鱼线（`active_side=""` 即整池）。"""
        if vision.tool_tab_ready and not vision.is_tool_visible(frame):
            return None
        hit1 = detect_bazaar_other_player_cast(frame, active_side="")
        if hit1 is None:
            return None
        runtime.sleep(0.11)
        hit2 = detect_bazaar_other_player_cast(runtime.capture(), active_side="")
        return hit2 if hit2 is not None and same_other_cast(hit1, hit2) else None

    def _aim_guard(self, runtime: Any) -> Callable[[Frame, Any], str | None]:
        def _guard(frame: Frame, ret: Any) -> str | None:
            xy = (float(ret.cx), float(ret.cy)) if ret is not None else None
            kw = dict(active_side="", exclude_reticle_xy=xy, allow_line_check=ret is not None)
            hit1 = detect_bazaar_other_player_cast(frame, **kw)
            if hit1 is None:
                return None
            runtime.sleep(0.09)
            hit2 = detect_bazaar_other_player_cast(runtime.capture(), **kw)
            return "other_player_cast" if hit2 is not None and same_other_cast(hit1, hit2) else None

        return _guard

    def run(self, context, argv):
        runtime = Runtime(context)
        vision = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        coastal = CoastalVision()
        detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        food = FoodVision()
        adapter = runtime._foreground_input()
        params = parse_custom_param(argv.custom_action_param)
        cfg = CampConfig(
            min_fish_y=max(120.0, min(400.0, float(params.get("min_fish_y", 215.0)))),
            max_strafe_s=max(0.0, min(1.2, float(params.get("max_strafe_s", 0.45)))),
        )
        max_minutes = parse_max_minutes(params.get("max_minutes", 45))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        avoid = bool(params.get("avoid_competition", True))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))

        if not vision.bite_ready or not coastal.reticle_ready:
            runtime.log("缺少咬钩/抛竿落点模板，无法启动桥上蹲池钓鱼。")
            return False

        rng = random.Random()
        stop_clock = CampStopClock(max_minutes, active_clock())
        budget = StrafeBudget(max_s=cfg.max_strafe_s)
        confirmer = FishConfirmer(cfg.confirm_frames, cfg.confirm_max_move_px)
        statics = StaticMarkFilter(cfg.static_mark_s)
        network_guard = NetworkReconnectGuard.from_context(context, params=params)
        harvest: Counter[str] = Counter()
        tracker = FishingSessionTracker("bazaar_bridge", record_harvest=record_harvest,
                                        meta={"variant": "hoshu_camp"}, clock=active_clock())
        casts = catches = eats = yields = 0
        stop_reason = ""
        skip_zones: list[tuple[float, float, float]] = []

        def moved() -> None:
            confirmer.reset()
            statics.reset()

        def reface_pool() -> None:
            """A/D 横移后角色会侧身面向桥面：先短停卸掉侧移惯性，再按 W 顶栏杆 0.26–0.34s 完整转回面朝水池。"""
            runtime.sleep(round(rng.uniform(*cfg.reface_gap_s), 3))
            self._hold(adapter, "forward", round(rng.uniform(*cfg.reface_hold_s), 3))
            runtime.sleep(0.12)

        def strafe(key: str, secs: float) -> bool:
            """横移一步、轻点 W 回正朝向并复核正前方仍是水面；否则撤回并锁死该方向。"""
            self._hold(adapter, key, secs)
            budget.apply(key, secs)
            reface_pool()
            moved()
            runtime.sleep(0.25)
            if front_is_water(analyze_pool(runtime.capture())):
                return True
            back = "right" if key == "left" else "left"
            self._hold(adapter, back, secs)
            budget.apply(back, secs)
            reface_pool()
            budget.locked.add(key)
            runtime.log(f"横移后正前方不再是水面，已撤回并锁定{'左' if key == 'left' else '右'}移。")
            return False

        def fidget() -> None:
            if rng.random() < 0.7:
                dx = rng.choice((-1, 1)) * rng.randint(18, 40)
                steer_camera(runtime.controller, dx, 0, dispatch=_nav_ctrl.relative_camera)
                runtime.sleep(rng.uniform(0.4, 1.2))
                steer_camera(runtime.controller, -dx, 0, dispatch=_nav_ctrl.relative_camera)
            else:
                key = rng.choice(("left", "right"))
                sign = -1.0 if key == "left" else 1.0
                half = round(rng.uniform(0.05, 0.08), 3)
                if key not in budget.locked and sign * budget.offset + half <= budget.max_s:
                    if strafe(key, half):
                        runtime.sleep(rng.uniform(0.6, 1.5))
                        strafe("right" if key == "left" else "left", half)
            moved()

        mode_note = "不限时" if max_minutes == 0 else f"最长 {max_minutes} 分钟"
        runtime.log(f"开始{MODE_LABEL}（{mode_note}{'，自动吃喝' if auto_eat else ''}{'，他杆避让' if avoid else ''}）……")
        try:
            frame = runtime.capture()
            tracker.try_detect_account(runtime, frame=frame)
            if isinstance(check_network_guard(network_guard, runtime, frame, vision, adapter), (NetworkFatal, NetworkStopped)):
                return False
            if not ensure_fishing_rod_equipped(runtime, adapter, vision):
                return False
            last_net = last_toast = post_eat_until = 0.0
            last_activity = task_time.monotonic()
            next_fidget = last_activity + rng.uniform(*cfg.fidget_after_s)
            last_yield_log = -1e9

            while not runtime.stopped:
                if stop_clock.expired():
                    stop_reason = f"已达最长挂机时长 {max_minutes} 分钟"
                    break
                adapter.check()
                frame = runtime.capture()
                now = task_time.monotonic()
                if now - last_net >= 1.0:
                    last_net = now
                    net = check_network_guard(network_guard, runtime, frame, vision, adapter)
                    if isinstance(net, NetworkFatal):
                        stop_reason = net.message or "网络断线重连失败"
                        break
                    if isinstance(net, NetworkStopped):
                        return False
                    if isinstance(net, NetworkRecovered):
                        if not ensure_fishing_rod_equipped(runtime, adapter, vision):
                            return False
                        moved()
                        continue
                if now - last_toast >= 2.0:
                    last_toast = now
                    reason = session_stop_reason(runtime, frame)
                    if reason:
                        stop_reason = reason
                        break
                d_hit = detector.detect(frame)
                if d_hit is not None:
                    if not (d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame)):
                        runtime.press_key("skip", post_delay=0.45)
                    continue
                if (vision.tool_tab_ready and not vision.is_tool_visible(frame)) or has_fishing_blocking_popup_cue(frame):
                    if dismiss_fishing_blocking_popup(runtime, frame)[0]:
                        continue
                if now >= post_eat_until:
                    st = ensure_stamina(runtime, adapter, food, frame, auto_eat=auto_eat, mode=_MODE,
                                        fishing_vision=vision, dialogue_detector=detector)
                    if isinstance(st, StaminaExhausted):
                        stop_reason = "体力耗尽且无法进食"
                        break
                    frame = st.frame
                    if st.eats_added:
                        eats += st.eats_added
                        post_eat_until = task_time.monotonic() + 5.0

                if avoid and self._other_cast(runtime, vision, frame) is not None:
                    yields += 1
                    if now - last_yield_log >= 30.0:
                        last_yield_log = now
                        runtime.log("池内有其他玩家已下杆，礼让等待……", detail=True)
                    confirmer.reset()
                    runtime.sleep(rng.uniform(4.0, 8.0))
                    last_activity = task_time.monotonic()
                    continue

                view = analyze_pool(frame)
                skip_zones = [z for z in skip_zones if z[2] > now]
                cands = [
                    f for f in statics.filter(detect_camp_fish(frame, view), now)
                    if is_reachable(f, view, cfg)
                    and not any(math.hypot(f.cx - x, f.cy - y) <= 75.0 for x, y, _ in skip_zones)
                ]
                target = pick_target(confirmer.update(cands, now), cfg)
                if target is None:
                    if now >= next_fidget:
                        fidget()
                        next_fidget = task_time.monotonic() + rng.uniform(*cfg.fidget_after_s)
                    elif now - last_activity > 30.0 and rng.random() < 0.02:
                        step = budget.recenter_step(cfg, rng)
                        if step:
                            strafe(*step)
                    runtime.sleep(rng.uniform(0.22, 0.40))
                    continue

                runtime.sleep(rng.uniform(*cfg.reaction_s))
                if runtime.stopped:
                    break
                plan = budget.plan(target.cx, cfg, rng)
                if plan == "blocked":
                    skip_zones.append((target.cx, target.cy, now + 12.0))
                    continue
                if plan is not None:
                    strafe(*plan)
                    continue

                frame = runtime.capture()
                view = analyze_pool(frame)
                fresh = [f for f in detect_camp_fish(frame, view)
                         if is_reachable(f, view, cfg) and math.hypot(f.cx - target.cx, f.cy - target.cy) <= 90.0]
                if not fresh:
                    confirmer.reset()
                    continue
                target = min(fresh, key=lambda f: math.hypot(f.cx - target.cx, f.cy - target.cy))
                if avoid and self._other_cast(runtime, vision, frame) is not None:
                    continue

                def _detect_reachable_during_aim(img: Frame) -> list[FishShadow]:
                    aim_view = analyze_pool(img)
                    return [f for f in detect_camp_fish(img, aim_view) if is_reachable(f, aim_view, cfg)]

                runtime.log(f"锁定可达鱼影（{int(target.cx)},{int(target.cy)}，{target.source}），抛竿……", detail=True)
                aim = aim_and_cast_reticle(
                    runtime, adapter, coastal, vision,
                    mode="strict", initial_target=target,
                    fish_detector=_detect_reachable_during_aim,
                    cancel_direction="down",
                    abort_check=self._aim_guard(runtime) if avoid else None,
                )
                last_activity = task_time.monotonic()
                moved()
                if aim.status == "stopped" or runtime.stopped:
                    break
                if aim.status == "cancelled":
                    skip_zones.append((target.cx, target.cy, last_activity + 8.0))
                    reface_pool()
                    continue
                if aim.status == "stamina":
                    res = try_fallback_eat(runtime, food, aim.frame if aim.frame is not None else frame,
                                           auto_eat=auto_eat, exhausted_recoveries=0, reason="抛竿时没有力气",
                                           mode=_MODE, fishing_vision=vision, adapter=adapter,
                                           dialogue_detector=detector)
                    if isinstance(res, (FallbackEatBlocked, FallbackEatStopped, FallbackEatUnconfirmed)) or runtime.stopped:
                        stop_reason = stop_reason or "体力耗尽"
                        break
                    eats += getattr(res, "eaten", 0)
                    continue

                casts += 1
                out = finish_cast_and_reel(
                    runtime, adapter, vision, detector, food,
                    policy=_POLICY, bite_timeout=bite_timeout, reel_timeout=reel_timeout,
                    record_harvest=record_harvest, cast_idx=casts,
                    detect_reticle=lambda img: detect_runtime_reticle(coastal, runtime, img),
                    duration_expired_fn=stop_clock.expired, network_guard=network_guard,
                )
                last_activity = task_time.monotonic()
                if isinstance(out, CastStopped):
                    break
                if isinstance(out, CastNetworkFailed):
                    stop_reason = out.message or "网络断线重连失败"
                    break
                if isinstance(out, CastNetworkRecovered):
                    ensure_fishing_rod_equipped(runtime, adapter, vision)
                    continue
                if isinstance(out, CastDurationReached):
                    stop_reason = f"已达最长挂机时长 {max_minutes} 分钟"
                    break
                if isinstance(out, CastStamina):
                    continue
                if isinstance(out, CastCaught):
                    catches += 1
                    if record_harvest and out.name:
                        harvest[out.name] += 1
                    tracker.note_catch_rarity(out.name, out.rarity)
                    tracker.note_last_catch(out.name, rarity=out.rarity, is_radiant=out.is_radiant, cast_no=casts)
                    tracker.sync(casts=casts, catches=catches, eats=eats, fish=harvest)
                    tracker.flush(force=True)
                    if out.stopped:
                        break
                if rng.random() < 0.35:
                    step = budget.recenter_step(cfg, rng)
                    if step:
                        strafe(*step)
        finally:
            adapter.release()
            tracker.finish(
                status="stopped" if runtime.stopped else ("interrupted" if stop_reason else "completed"),
                stop_reason="手动停止" if runtime.stopped else stop_reason,
                casts=casts, catches=catches, eats=eats, fish=harvest,
                meta={"variant": "hoshu_camp", "yields": yields},
            )
        summary = format_harvest_summary(harvest, catches, fish_rarity=tracker.fish_rarity) if record_harvest else ""
        runtime.log(
            f"{MODE_LABEL}结束{'（' + stop_reason + '）' if stop_reason else ''}：抛竿 {casts} 次，钓获 {catches} 条"
            f"{f'，礼让他人 {yields} 次' if yields else ''}{f'，进食 {eats} 次' if eats else ''}"
            f"{'；' + summary if summary else ''}。",
            after_stop=runtime.stopped,
        )
        return not runtime.stopped

