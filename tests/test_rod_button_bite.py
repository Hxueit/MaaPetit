"""Unit tests for the bottom-right golden rod-button bite fallback detector."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from maapetit.agent import fishing_vision as fv_mod


# Representative BGR color matching the measured golden bite button (HSV ~ 26, 209, 160).
_GOLD_BGR = (30, 145, 165)
_ROD_CENTER = (1221, 667)


def _paint_rod_silhouette(frame: np.ndarray, rod_tpl: np.ndarray, *, x: int = 1200, y: int = 640) -> None:
    """Stamp the white fishing-rod action silhouette into `ROD_ACTION_ACTIVE_ROI`."""
    rh, rw = rod_tpl.shape[:2]
    mask = rod_tpl >= 128
    roi = frame[y : y + rh, x : x + rw]
    roi[mask] = (248, 248, 248)


def _paint_tool_tab(frame: np.ndarray, tab_tpl: np.ndarray) -> None:
    """Stamp the idle `Tab` tool badge into `TOOL_TAB_ROI`."""
    th, tw = tab_tpl.shape[:2]
    x, y = fv_mod.TOOL_TAB_ROI[0] + 10, fv_mod.TOOL_TAB_ROI[1] + 10
    frame[y : y + th, x : x + tw] = tab_tpl


class TestRodButtonBiteFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = fv_mod.FishingVision()
        if not cls.vision.rod_action_ready:
            raise unittest.SkipTest("requires rod_action_icon.png resource")
        cls.rod_tpl = cls.vision._rod_action_templates[0]
        cls.tab_tpl = cls.vision._tool_tab

    def _base_frame(self) -> np.ndarray:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (90, 75, 45)
        return frame

    def test_detects_golden_rod_button_in_16_9(self) -> None:
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl)

        hit = self.vision.detect_bite(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.source, "rod_button")
        self.assertGreaterEqual(hit.cc_score, fv_mod.ASSIST_DIM_ROD_BITE_CC_THRESHOLD)
        self.assertGreaterEqual(hit.sq_score, fv_mod.ASSIST_DIM_ROD_BITE_SQ_THRESHOLD)

    def test_detects_golden_rod_button_in_16_10_vertical_compression(self) -> None:
        frame = self._base_frame()
        # 16:10 compressed into 1280x720 compresses button height ~0.9x (~85x76 ellipse).
        cv2.ellipse(frame, (_ROD_CENTER[0], 662), (42, 37), 0, 0, 360, _GOLD_BGR, thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl, y=636)

        hit = self.vision.detect_bite(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.source, "rod_button")

    def test_rejects_idle_non_yellow_rod_button(self) -> None:
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, (110, 110, 110), thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl)

        self.assertIsNone(self.vision.detect_bite(frame))

    def test_rejects_full_corner_golden_sand_flood(self) -> None:
        frame = self._base_frame()
        rx, ry, rw, rh = fv_mod.ROD_BITE_WINDOW
        frame[ry : ry + rh, rx : rx + rw] = _GOLD_BGR
        _paint_rod_silhouette(frame, self.rod_tpl)

        self.assertIsNone(self.vision.detect_bite(frame))

    def test_rejects_hollow_golden_sprint_halo(self) -> None:
        frame = self._base_frame()
        # Thin hollow yellow ring around the active button (low fill ratio).
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=6)
        _paint_rod_silhouette(frame, self.rod_tpl)

        self.assertIsNone(self.vision.detect_bite(frame))

    def test_rejects_when_idle_tab_badge_is_visible(self) -> None:
        if self.tab_tpl is None:
            self.skipTest("requires tool_tab.png resource")
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl)
        _paint_tool_tab(frame, self.tab_tpl)

        self.assertIsNone(self.vision.detect_bite(frame))

    def test_rejects_without_active_rod_silhouette(self) -> None:
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=-1)

        self.assertIsNone(self.vision.detect_bite(frame))

    def test_rejects_when_rod_template_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_vision = fv_mod.FishingVision(image_root=Path(tmp))
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl)

        self.assertIsNone(empty_vision.detect_bite(frame))

    def test_floating_bite_icon_takes_precedence_over_rod_button(self) -> None:
        if not self.vision.bite_ready:
            self.skipTest("requires bite_icon.png resource")
        frame = self._base_frame()
        cv2.circle(frame, _ROD_CENTER, 42, _GOLD_BGR, thickness=-1)
        _paint_rod_silhouette(frame, self.rod_tpl)

        bite_raw = cv2.imdecode(
            np.fromfile(str(fv_mod.RESOURCE / "image" / "fishing" / "bite_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        bh, bw = bite_raw.shape[:2]
        alpha = bite_raw[:, :, 3:4].astype(np.float32) / 255.0
        roi = frame[280 : 280 + bh, 640 : 640 + bw].astype(np.float32)
        frame[280 : 280 + bh, 640 : 640 + bw] = np.clip(
            bite_raw[:, :, :3] * alpha + roi * (1.0 - alpha), 0, 255
        ).astype(np.uint8)

        hit = self.vision.detect_bite(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.source, "icon")


if __name__ == "__main__":
    unittest.main()
