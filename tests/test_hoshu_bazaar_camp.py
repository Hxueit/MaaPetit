"""Hoshu 桥上蹲池钓鱼：离线视觉回归 + 限幅/避让/停止规则单测。"""
from __future__ import annotations

import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from maapetit.agent.action import hoshu_bazaar_camp as camp
from maapetit.agent.bazaar_fishing_vision import BazaarOtherCastHit
from maapetit.agent.coastal_vision import FishShadow
from maapetit.agent.fishing_vision import MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS

ROOT = Path(__file__).resolve().parents[1]
_SHOTS = Path(r"C:\Users\Hxu\.gemini\antigravity\brain\28e9a6ef-b308-4be9-99b2-ad2bb6ecc103\.user_uploaded")
EMPTY_POOL = _SHOTS / "media_1797179128971_ba977105.jpg"
AIM_ONE_FISH = _SHOTS / "media_1797180056602_84bfe836.jpg"


def _fish(x: float, y: float, *, gold: bool = False, source: str = "ai_fish") -> FishShadow:
    return FishShadow(x, y, 400, 80.0, (int(x) - 20, int(y) - 10, 40, 20), 0.0, gold, source)


def _load(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)


class RealShotRegressionTests(unittest.TestCase):
    """两张 16:9 实拍：空池子 / 桥上最远抛竿（池内 1 条远鱼 + 下方 1 个鱼影子）。"""

    @unittest.skipUnless(EMPTY_POOL.is_file(), "实拍图不存在（CI 环境）")
    def test_empty_pool_has_no_reachable_fish(self) -> None:
        img = _load(EMPTY_POOL)
        view = camp.analyze_pool(img)
        self.assertTrue(camp.front_is_water(view))
        self.assertEqual(camp.detect_dark_spot_fish(img, view), [])
        reach = [f for f in camp.detect_camp_fish(img, view) if camp.is_reachable(f, view, camp.CampConfig())]
        self.assertEqual(reach, [])

    @unittest.skipUnless(AIM_ONE_FISH.is_file(), "实拍图不存在（CI 环境）")
    def test_far_fish_detected_but_filtered_and_shadow_ignored(self) -> None:
        img = _load(AIM_ONE_FISH)
        view = camp.analyze_pool(img)
        fishes = camp.detect_camp_fish(img, view)
        self.assertTrue(any(abs(f.cx - 642) <= 20 and abs(f.cy - 134) <= 20 for f in fishes), fishes)
        # 下方 (710, 355) 是鱼影子，不是鱼：两个通道都不得报出。
        self.assertFalse(any(abs(f.cx - 710) <= 40 and abs(f.cy - 355) <= 40 for f in fishes), fishes)
        self.assertEqual([f for f in fishes if camp.is_reachable(f, view, camp.CampConfig())], [])

    @unittest.skipUnless(AIM_ONE_FISH.is_file(), "实拍图不存在（CI 环境）")
    def test_darkened_dusk_pool_keeps_floor_mask_nonempty(self) -> None:
        # 模拟黄昏/夜间亮度衰减（明度乘 0.55，落到旧硬编码 v>=95 下方）
        dusk = np.clip(_load(AIM_ONE_FISH).astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
        water = camp.segment_bazaar_canal(_load(AIM_ONE_FISH))
        view = camp.analyze_pool(dusk, water=water)
        self.assertGreater(int(cv2.countNonZero(view.floor)), 50_000)
        self.assertGreater(int(cv2.countNonZero(view.inner)), 20_000)


class ReachAndTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.view = camp.PoolView(water=np.zeros((1, 1), np.uint8), inner=np.zeros((1, 1), np.uint8),
                                  floor=np.zeros((1, 1), np.uint8), rail_y=480.0)
        self.cfg = camp.CampConfig()

    def test_far_fish_filtered_and_railing_bound(self) -> None:
        self.assertFalse(camp.is_reachable(_fish(642, 134), self.view, self.cfg))
        self.assertTrue(camp.is_reachable(_fish(700, 300), self.view, self.cfg))
        self.assertFalse(camp.is_reachable(_fish(700, 475), self.view, self.cfg))

    def test_pick_target_prefers_gold_then_front_then_near(self) -> None:
        side, front_far, front_near = _fish(1000, 400), _fish(650, 230), _fish(600, 380)
        self.assertIs(camp.pick_target([side, front_far, front_near], self.cfg), front_near)
        gold = _fish(1000, 240, gold=True)
        self.assertIs(camp.pick_target([front_near, gold], self.cfg), gold)
        self.assertIsNone(camp.pick_target([], self.cfg))


class ConfirmAndStaticTests(unittest.TestCase):
    def test_requires_consecutive_stable_frames(self) -> None:
        c = camp.FishConfirmer(frames=2, max_move_px=60.0)
        self.assertEqual(c.update([_fish(700, 300)], 0.0), [])
        self.assertEqual(len(c.update([_fish(720, 310)], 0.3)), 1)
        c.reset()
        c.update([_fish(700, 300)], 1.0)
        self.assertEqual(c.update([_fish(900, 300)], 1.3), [])  # 跳变太大，不是同一条

    def test_static_dark_mark_blacklisted_until_reset(self) -> None:
        f = camp.StaticMarkFilter(hold_s=25.0)
        spot = _fish(500, 300, source="dark_spot")
        for t in range(0, 28, 2):
            kept = f.filter([spot, _fish(800, 300)], float(t))
        self.assertEqual([k.source for k in kept], ["ai_fish"])
        f.reset()
        self.assertEqual(len(f.filter([spot], 30.0)), 1)


class StrafeBudgetTests(unittest.TestCase):
    def test_front_fish_needs_no_move(self) -> None:
        b = camp.StrafeBudget(max_s=0.45)
        self.assertIsNone(b.plan(640 + 180, camp.CampConfig(), random.Random(1)))
        self.assertIsNone(b.plan(640 - 175, camp.CampConfig(), random.Random(1)))

    def test_cumulative_cap_blocks_walking_off_bridge(self) -> None:
        cfg, rng, b = camp.CampConfig(), random.Random(7), camp.StrafeBudget(max_s=0.45)
        total = 0.0
        for _ in range(20):
            plan = b.plan(200.0, cfg, rng)
            if plan == "blocked":
                break
            key, secs = plan
            self.assertEqual(key, "left")
            b.apply(key, secs)
            total += secs
        self.assertEqual(b.plan(200.0, cfg, rng), "blocked")
        self.assertLessEqual(total, 0.45 + 1e-9)
        key, secs = b.plan(1100.0, cfg, rng)  # 另一侧仍可移动
        self.assertEqual(key, "right")
        step = b.recenter_step(cfg, rng)
        self.assertEqual(step[0], "right")

    def test_locked_direction_is_blocked(self) -> None:
        b = camp.StrafeBudget(max_s=0.45, locked={"right"})
        self.assertEqual(b.plan(1100.0, camp.CampConfig(), random.Random(0)), "blocked")


class OtherCastAvoidTests(unittest.TestCase):
    def _runtime(self) -> SimpleNamespace:
        return SimpleNamespace(sleep=lambda _s: None, capture=lambda: np.zeros((720, 1280, 3), np.uint8))

    def test_two_frame_confirmed_other_cast_yields(self) -> None:
        vision = SimpleNamespace(tool_tab_ready=False)
        hit = BazaarOtherCastHit(kind="bobber", cx=700.0, cy=300.0, strength=1.0)
        with mock.patch.object(camp, "detect_bazaar_other_player_cast", return_value=hit) as det:
            self.assertIsNotNone(camp.HoshuBazaarCampAction()._other_cast(self._runtime(), vision, np.zeros((1, 1, 3))))
            self.assertEqual(det.call_args.kwargs["active_side"], "")
        with mock.patch.object(camp, "detect_bazaar_other_player_cast", side_effect=[hit, None]):
            self.assertIsNone(camp.HoshuBazaarCampAction()._other_cast(self._runtime(), vision, np.zeros((1, 1, 3))))


class StopRuleTests(unittest.TestCase):
    def test_duration_clock(self) -> None:
        now = [100.0]
        clk = camp.CampStopClock(45, lambda: now[0])
        now[0] += 45 * 60 - 1
        self.assertFalse(clk.expired())
        now[0] += 1
        self.assertTrue(clk.expired())
        unlimited = camp.CampStopClock(0, lambda: now[0])
        now[0] += 1e6
        self.assertFalse(unlimited.expired())

    def test_parse_max_minutes(self) -> None:
        self.assertEqual([camp.parse_max_minutes(v) for v in (0, "30", 60, 90, 77, None)], [0, 30, 60, 90, 45, 45])

    def test_vitality_and_bag_full_stop(self) -> None:
        def runtime_for(hit_keywords):
            return SimpleNamespace(find_text=lambda kw, **_k: object() if kw is hit_keywords else None)

        self.assertEqual(camp.session_stop_reason(runtime_for(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS), None), "联机生机值已耗尽")
        self.assertEqual(camp.session_stop_reason(runtime_for(camp.BAG_FULL_KEYWORDS), None), "背包已满")
        self.assertIsNone(camp.session_stop_reason(runtime_for(()), None))


class WiringTests(unittest.TestCase):
    def test_group_task_pipeline_and_registration(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertIn("tasks/Hoshu.json", interface["import"])
        hoshu = json.loads((ROOT / "tasks" / "Hoshu.json").read_text(encoding="utf-8"))
        self.assertEqual(hoshu["group"][0]["name"], "hoshu")
        task = hoshu["task"][0]
        self.assertEqual((task["group"], task["entry"]), (["hoshu"], "Hoshu_BazaarBridgeCamp"))
        self.assertTrue(set(task["option"]) <= set(hoshu["option"]))
        cases = hoshu["option"]["Hoshu_Camp_MaxMinutes"]
        self.assertEqual(cases["default_case"], "45")
        self.assertEqual(sorted(c["pipeline_override"]["Hoshu_BazaarBridgeCamp"]["custom_action_param"]["max_minutes"]
                                for c in cases["cases"]), [0, 30, 45, 60, 90])
        pipe = json.loads((ROOT / "resource" / "pipeline" / "hoshu_fishing.json").read_text(encoding="utf-8"))
        self.assertEqual(pipe["Hoshu_BazaarBridgeCamp"]["custom_action"], "maapetit.hoshu_bazaar_camp")
        main_src = (ROOT / "src" / "maapetit" / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("import maapetit.agent.action.hoshu_bazaar_camp", main_src)
        zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        self.assertEqual(zh["group.hoshu.label"], "Hoshu功能")
        self.assertEqual(zh["task.hoshu_bazaar_camp.label"], "星空街市桥上蹲池自动钓鱼")


if __name__ == "__main__":
    unittest.main()
