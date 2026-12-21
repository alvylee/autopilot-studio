"""Interactive SLG simulator covering Tutorial -> Building Upgrade -> World Search & Gather."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo, Rect


@dataclass
class _Btn:
    id_name: str
    text: str
    rect: Rect
    bg_bgr: tuple[int, int, int]
    border_bgr: tuple[int, int, int]


class MockSLGFullDriver(DeviceDriver):
    """Simulates SLG Starter Flow: Tutorial Skip/Guide -> Building Upgrade + Alliance Help -> World Search & Gather."""

    WIDTH = 960
    HEIGHT = 540

    def __init__(self, device_info: Optional[DeviceInfo] = None) -> None:
        info = device_info or DeviceInfo(
            device_id="mock:slg-full",
            name="内置 SLG 全流程模拟器 (过教程/建筑升级/野外采集)",
            driver_type="mock_slg_full",
            status="online",
        )
        super().__init__(info)
        self.reset_state()

    def reset_state(self) -> None:
        # Scenes: tutorial_story -> tutorial_guide -> city <-> upgrade_modal / world -> search_modal -> tile_modal -> troop_modal
        self.scene = "tutorial_story"
        self.tutorial_done = False
        self.city_hall_lv = 1
        self.target_hall_lv = 3
        self.help_available = False
        self.helps_clicked = 0
        self.marches_sent = 0
        self.max_marches = 2

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def _current_buttons(self) -> list[_Btn]:
        if self.scene == "tutorial_story":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_skip_story",
                    text="SKIP",
                    rect=Rect(810, 82, 118, 48),
                    bg_bgr=(65, 85, 165),
                    border_bgr=(150, 185, 255),
                ),
            ]
        if self.scene == "tutorial_guide":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_guide_claim",
                    text="CLAIM QUEST",
                    rect=Rect(340, 345, 280, 74),
                    bg_bgr=(45, 165, 95),
                    border_bgr=(125, 245, 175),
                ),
            ]
        if self.scene == "city":
            btns = [
                _Btn(
                    id_name="com.slg.full:id/btn_world_map",
                    text="WORLD MAP",
                    rect=Rect(30, 440, 195, 72),
                    bg_bgr=(45, 125, 70),
                    border_bgr=(120, 235, 150),
                ),
                _Btn(
                    id_name="com.slg.full:id/btn_reset_full",
                    text="RESET",
                    rect=Rect(815, 452, 115, 52),
                    bg_bgr=(70, 72, 85),
                    border_bgr=(140, 145, 165),
                ),
            ]
            if self.city_hall_lv < self.target_hall_lv:
                btns.append(
                    _Btn(
                        id_name="com.slg.full:id/btn_build_queue",
                        text="BUILD IDLE",
                        rect=Rect(30, 145, 190, 66),
                        bg_bgr=(45, 130, 200),
                        border_bgr=(120, 210, 255),
                    )
                )
            if self.help_available:
                btns.append(
                    _Btn(
                        id_name="com.slg.full:id/btn_alliance_help",
                        text="HELP",
                        rect=Rect(415, 205, 135, 58),
                        bg_bgr=(55, 165, 195),
                        border_bgr=(140, 235, 255),
                    )
                )
            return btns
        if self.scene == "upgrade_modal":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_upgrade_confirm",
                    text="UPGRADE",
                    rect=Rect(350, 360, 260, 74),
                    bg_bgr=(45, 155, 70),
                    border_bgr=(120, 245, 140),
                ),
                _Btn(
                    id_name="com.slg.full:id/btn_upgrade_close",
                    text="CLOSE",
                    rect=Rect(725, 96, 105, 48),
                    bg_bgr=(75, 75, 95),
                    border_bgr=(160, 160, 185),
                ),
            ]
        if self.scene == "world":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_search_icon",
                    text="SEARCH",
                    rect=Rect(32, 345, 165, 66),
                    bg_bgr=(185, 115, 35),
                    border_bgr=(255, 195, 105),
                ),
                _Btn(
                    id_name="com.slg.full:id/btn_back_city",
                    text="HOME CITY",
                    rect=Rect(32, 440, 185, 70),
                    bg_bgr=(65, 95, 175),
                    border_bgr=(140, 185, 255),
                ),
            ]
        if self.scene == "search_modal":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_search_go",
                    text="SEARCH FARM",
                    rect=Rect(340, 355, 280, 74),
                    bg_bgr=(40, 135, 210),
                    border_bgr=(115, 205, 255),
                ),
                _Btn(
                    id_name="com.slg.full:id/btn_search_close",
                    text="CLOSE",
                    rect=Rect(720, 98, 105, 48),
                    bg_bgr=(75, 75, 95),
                    border_bgr=(160, 160, 185),
                ),
            ]
        if self.scene == "tile_modal":
            return [
                _Btn(
                    id_name="com.slg.full:id/btn_gather_tile",
                    text="GATHER",
                    rect=Rect(365, 355, 230, 74),
                    bg_bgr=(50, 155, 75),
                    border_bgr=(125, 240, 145),
                ),
            ]
        # troop_modal
        return [
            _Btn(
                id_name="com.slg.full:id/btn_march_go",
                text="MARCH",
                rect=Rect(355, 360, 250, 74),
                bg_bgr=(50, 90, 225),
                border_bgr=(125, 180, 255),
            ),
        ]

    def screenshot(self) -> np.ndarray:
        canvas = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
        if self.scene in ("world", "search_modal", "tile_modal", "troop_modal"):
            top_col, bot_col = np.array([28, 52, 34]), np.array([16, 30, 20])
        else:
            top_col, bot_col = np.array([46, 38, 30]), np.array([22, 20, 28])

        ratios = np.linspace(0.0, 1.0, self.HEIGHT)[:, None, None]
        canvas[:, :] = (top_col * (1.0 - ratios) + bot_col * ratios).astype(np.uint8)

        # HUD bar
        cv2.rectangle(canvas, (0, 0), (self.WIDTH, 58), (22, 24, 32), -1)
        cv2.line(canvas, (0, 58), (self.WIDTH, 58), (75, 80, 100), 2)
        cv2.putText(
            canvas,
            f"ROK-STYLE SIM | CH LV.{self.city_hall_lv} | TUTORIAL:{'OK' if self.tutorial_done else 'RUN'} | GATHER:{self.marches_sent}/{self.max_marches}",
            (18, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (238, 242, 252),
            2,
            cv2.LINE_AA,
        )

        if self.scene == "tutorial_story":
            cv2.rectangle(canvas, (90, 320), (870, 495), (28, 32, 46), -1)
            cv2.rectangle(canvas, (90, 320), (870, 495), (120, 175, 245), 3)
            cv2.putText(canvas, "COMMANDER GUIDE:", (125, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (115, 215, 255), 2)
            cv2.putText(canvas, "Welcome Governor! Build your city and gather resources.", (125, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 250), 2)

        elif self.scene == "tutorial_guide":
            cv2.rectangle(canvas, (180, 105), (780, 460), (34, 42, 54), -1)
            cv2.rectangle(canvas, (180, 105), (780, 460), (115, 225, 165), 3)
            cv2.putText(canvas, "CHAPTER 1 TUTORIAL REWARD", (245, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 230, 140), 2)
            # Yellow tutorial pointer triangle above CLAIM QUEST
            pts = np.array([[480, 325], [455, 285], [505, 285]], np.int32)
            cv2.fillPoly(canvas, [pts], (45, 215, 255))

        elif self.scene == "city":
            cv2.rectangle(canvas, (300, 150), (680, 370), (42, 46, 62), -1)
            cv2.rectangle(canvas, (300, 150), (680, 370), (135, 155, 195), 2)
            cv2.putText(canvas, f"CITY HALL LV.{self.city_hall_lv}", (385, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (245, 235, 175), 2)
            cv2.putText(canvas, "HOME CITY", (425, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (175, 220, 240), 2)

        elif self.scene == "upgrade_modal":
            cv2.rectangle(canvas, (170, 88), (840, 465), (34, 38, 52), -1)
            cv2.rectangle(canvas, (170, 88), (840, 465), (120, 225, 145), 3)
            cv2.putText(canvas, f"UPGRADE CITY HALL -> LV.{self.city_hall_lv + 1}", (230, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (245, 235, 145), 2)
            cv2.putText(canvas, "Requirements met. Ready to upgrade!", (285, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 235, 230), 2)

        elif self.scene == "world":
            for gx in range(80, self.WIDTH, 120):
                cv2.line(canvas, (gx, 58), (gx, self.HEIGHT), (34, 62, 40), 1)
            for gy in range(120, self.HEIGHT, 100):
                cv2.line(canvas, (0, gy), (self.WIDTH, gy), (34, 62, 40), 1)
            cv2.putText(canvas, "KINGDOM WORLD MAP", (345, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (185, 245, 195), 2)

        elif self.scene == "search_modal":
            cv2.rectangle(canvas, (175, 90), (835, 460), (34, 42, 54), -1)
            cv2.rectangle(canvas, (175, 90), (835, 460), (110, 195, 255), 3)
            cv2.putText(canvas, "SEARCH RESOURCE NODE", (290, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 235, 150), 2)
            cv2.putText(canvas, "Target: Cropland LV.5", (345, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (215, 235, 245), 2)

        elif self.scene == "tile_modal":
            cv2.rectangle(canvas, (210, 110), (750, 455), (34, 46, 38), -1)
            cv2.rectangle(canvas, (210, 110), (750, 455), (120, 235, 150), 3)
            cv2.putText(canvas, "CROPLAND LV.5 FOUND", (305, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (145, 245, 175), 2)
            cv2.putText(canvas, "Available Food: 630,000", (335, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 230), 2)

        elif self.scene == "troop_modal":
            cv2.rectangle(canvas, (200, 105), (760, 460), (34, 40, 56), -1)
            cv2.rectangle(canvas, (200, 105), (760, 460), (115, 175, 255), 3)
            cv2.putText(canvas, "SELECT GATHERING TROOPS", (265, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (245, 230, 145), 2)
            cv2.putText(canvas, "Commander: Joan of Arc | Siege x80,000", (245, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 245), 2)

        for btn in self._current_buttons():
            r = btn.rect
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.bg_bgr, -1)
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.border_bgr, 3)
            tsize, _ = cv2.getTextSize(btn.text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            tx = r.x + (r.w - tsize[0]) // 2
            ty = r.y + (r.h + tsize[1]) // 2
            cv2.putText(canvas, btn.text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (250, 250, 255), 2, cv2.LINE_AA)

        return canvas

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        for btn in self._current_buttons():
            r = btn.rect
            if r.x <= tx <= r.x2 and r.y <= ty <= r.y2:
                self._handle_click(btn.id_name)
                break
        return (tx, ty)

    def _handle_click(self, btn_id: str) -> None:
        if btn_id.endswith("btn_skip_story"):
            self.scene = "tutorial_guide"
        elif btn_id.endswith("btn_guide_claim"):
            self.tutorial_done = True
            self.scene = "city"
        elif btn_id.endswith("btn_build_queue"):
            self.scene = "upgrade_modal"
        elif btn_id.endswith("btn_upgrade_confirm"):
            self.city_hall_lv += 1
            self.help_available = True
            self.scene = "city"
        elif btn_id.endswith("btn_upgrade_close"):
            self.scene = "city"
        elif btn_id.endswith("btn_alliance_help"):
            self.help_available = False
            self.helps_clicked += 1
        elif btn_id.endswith("btn_world_map"):
            self.scene = "world"
        elif btn_id.endswith("btn_search_icon"):
            self.scene = "search_modal"
        elif btn_id.endswith("btn_search_go"):
            self.scene = "tile_modal"
        elif btn_id.endswith("btn_search_close"):
            self.scene = "world"
        elif btn_id.endswith("btn_gather_tile"):
            self.scene = "troop_modal"
        elif btn_id.endswith("btn_march_go"):
            self.marches_sent += 1
            self.scene = "world"
        elif btn_id.endswith("btn_back_city"):
            self.scene = "city"
        elif btn_id.endswith("btn_reset_full"):
            self.reset_state()

    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        return self.tap(x, y, jitter=jitter)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        pass

    def input_text(self, text: str) -> None:
        pass

    def press_key(self, key: str) -> None:
        if key.upper() in ("BACK", "ESCAPE") and self.scene not in ("tutorial_story", "tutorial_guide", "city"):
            self.scene = "city"

    def dump_ui_xml(self) -> Optional[str]:
        root = ET.Element("hierarchy", {"rotation": "0"})
        frame = ET.SubElement(
            root,
            "node",
            {
                "index": "0",
                "text": "",
                "resource-id": "com.slg.full:id/root",
                "class": "android.widget.FrameLayout",
                "package": "com.slg.full",
                "content-desc": f"scene:{self.scene}",
                "clickable": "false",
                "enabled": "true",
                "checked": "false",
                "bounds": f"[0,0][{self.WIDTH},{self.HEIGHT}]",
            },
        )
        for idx, btn in enumerate(self._current_buttons()):
            r = btn.rect
            ET.SubElement(
                frame,
                "node",
                {
                    "index": str(idx),
                    "text": btn.text,
                    "resource-id": btn.id_name,
                    "class": "android.widget.Button",
                    "package": "com.slg.full",
                    "content-desc": btn.text,
                    "clickable": "true",
                    "enabled": "true",
                    "checked": "false",
                    "bounds": f"[{r.x},{r.y}][{r.x2},{r.y2}]",
                },
            )
        return '<?xml version="1.0" encoding="UTF-8"?>' + ET.tostring(root, encoding="unicode")
