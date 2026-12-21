"""Interactive SLG / Idle Game simulator (960x540) for testing Game Scene State Machines."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo, Rect


@dataclass
class _SLGButton:
    id_name: str
    text: str
    rect: Rect
    bg_bgr: tuple[int, int, int]
    border_bgr: tuple[int, int, int]
    badge_red: bool = False


class MockSLGDriver(DeviceDriver):
    """Simulates a classic SLG / idle game: random notice popup, city harvest, red-dot mail/event, and world gathering."""

    WIDTH = 960
    HEIGHT = 540

    def __init__(self, device_info: Optional[DeviceInfo] = None) -> None:
        info = device_info or DeviceInfo(
            device_id="mock:slg-sim",
            name="内置 SLG 挂机模拟器 (收菜/清红点/刷野/弹窗)",
            driver_type="mock_slg",
            status="online",
        )
        super().__init__(info)
        self.reset_state()

    def reset_state(self) -> None:
        self.scene = "popup"  # popup | city | mail | world | march_modal
        self.food = 2000
        self.gold = 500
        self.gems = 120
        self.harvest_ready = True
        self.unread_mail = True
        self.unread_event = True
        self.harvest_count = 0
        self.mail_claimed = 0
        self.event_claimed = 0
        self.marches_sent = 0
        self.popups_closed = 0

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def _current_buttons(self) -> list[_SLGButton]:
        if self.scene == "popup":
            return [
                _SLGButton(
                    id_name="com.slg.demo:id/btn_popup_close",
                    text="CLOSE NOTICE",
                    rect=Rect(360, 355, 240, 68),
                    bg_bgr=(60, 65, 195),
                    border_bgr=(140, 150, 255),
                ),
            ]
        if self.scene == "city":
            btns = [
                _SLGButton(
                    id_name="com.slg.demo:id/btn_mail",
                    text="MAIL",
                    rect=Rect(760, 110, 160, 68),
                    bg_bgr=(135, 95, 45),
                    border_bgr=(230, 185, 110),
                    badge_red=self.unread_mail,
                ),
                _SLGButton(
                    id_name="com.slg.demo:id/btn_event",
                    text="EVENT",
                    rect=Rect(760, 200, 160, 68),
                    bg_bgr=(140, 65, 130),
                    border_bgr=(235, 145, 220),
                    badge_red=self.unread_event,
                ),
                _SLGButton(
                    id_name="com.slg.demo:id/btn_world",
                    text="WORLD MAP",
                    rect=Rect(720, 430, 210, 78),
                    bg_bgr=(45, 125, 70),
                    border_bgr=(120, 235, 150),
                ),
                _SLGButton(
                    id_name="com.slg.demo:id/btn_reset",
                    text="RESET SLG",
                    rect=Rect(30, 445, 165, 58),
                    bg_bgr=(70, 72, 85),
                    border_bgr=(140, 145, 165),
                ),
            ]
            if self.harvest_ready:
                btns.append(
                    _SLGButton(
                        id_name="com.slg.demo:id/btn_harvest",
                        text="HARVEST",
                        rect=Rect(220, 225, 190, 72),
                        bg_bgr=(40, 155, 215),
                        border_bgr=(115, 235, 255),
                    )
                )
            return btns
        if self.scene == "mail":
            btns = [
                _SLGButton(
                    id_name="com.slg.demo:id/btn_mail_back",
                    text="BACK CITY",
                    rect=Rect(680, 100, 155, 54),
                    bg_bgr=(75, 75, 95),
                    border_bgr=(165, 165, 195),
                ),
            ]
            if self.unread_mail:
                btns.append(
                    _SLGButton(
                        id_name="com.slg.demo:id/btn_claim_all",
                        text="CLAIM ALL",
                        rect=Rect(340, 365, 280, 74),
                        bg_bgr=(50, 165, 65),
                        border_bgr=(120, 245, 135),
                    )
                )
            return btns
        if self.scene == "world":
            return [
                _SLGButton(
                    id_name="com.slg.demo:id/btn_gather",
                    text="GATHER LV5",
                    rect=Rect(320, 210, 220, 78),
                    bg_bgr=(185, 115, 35),
                    border_bgr=(255, 195, 100),
                ),
                _SLGButton(
                    id_name="com.slg.demo:id/btn_back_city",
                    text="BACK CITY",
                    rect=Rect(720, 430, 210, 78),
                    bg_bgr=(65, 95, 175),
                    border_bgr=(140, 185, 255),
                ),
            ]
        # march_modal
        return [
            _SLGButton(
                id_name="com.slg.demo:id/btn_march",
                text="MARCH NOW",
                rect=Rect(345, 355, 270, 76),
                bg_bgr=(45, 85, 220),
                border_bgr=(115, 175, 255),
            ),
            _SLGButton(
                id_name="com.slg.demo:id/btn_cancel_march",
                text="CANCEL",
                rect=Rect(680, 105, 120, 50),
                bg_bgr=(75, 75, 90),
                border_bgr=(160, 160, 180),
            ),
        ]

    def screenshot(self) -> np.ndarray:
        canvas = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)

        # Scene background theme
        if self.scene in ("world", "march_modal"):
            top_col, bot_col = np.array([32, 54, 34]), np.array([18, 32, 22])
        else:
            top_col, bot_col = np.array([48, 40, 30]), np.array([24, 22, 30])

        ratios = np.linspace(0.0, 1.0, self.HEIGHT)[:, None, None]
        canvas[:, :] = (top_col * (1.0 - ratios) + bot_col * ratios).astype(np.uint8)

        # Top resource bar
        cv2.rectangle(canvas, (0, 0), (self.WIDTH, 60), (22, 24, 32), -1)
        cv2.line(canvas, (0, 60), (self.WIDTH, 60), (75, 80, 100), 2)
        cv2.putText(
            canvas,
            f"SLG EMPIRE | FOOD:{self.food} | GOLD:{self.gold} | GEM:{self.gems} | MARCH:{self.marches_sent}",
            (20, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (238, 242, 252),
            2,
            cv2.LINE_AA,
        )

        # Scene decorations
        if self.scene == "city":
            # Castle & farm buildings
            cv2.rectangle(canvas, (150, 150), (500, 380), (42, 46, 60), -1)
            cv2.rectangle(canvas, (150, 150), (500, 380), (110, 125, 155), 2)
            cv2.putText(canvas, "MAIN CASTLE & FARM", (190, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 225, 240), 2)
            status = "RESOURCE READY!" if self.harvest_ready else "FARM PRODUCING..."
            cv2.putText(canvas, status, (210, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (145, 235, 165), 2)

        elif self.scene == "popup":
            cv2.rectangle(canvas, (180, 95), (780, 455), (34, 36, 52), -1)
            cv2.rectangle(canvas, (180, 95), (780, 455), (90, 160, 255), 3)
            cv2.putText(canvas, "DAILY SYSTEM NOTICE", (295, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (115, 220, 255), 2)
            cv2.putText(canvas, "Limited Event Pack & Maintenance Info", (245, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (225, 230, 245), 2)
            cv2.putText(canvas, "Click CLOSE NOTICE to enter city", (285, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (175, 185, 210), 2)

        elif self.scene == "mail":
            cv2.rectangle(canvas, (130, 88), (850, 470), (35, 38, 52), -1)
            cv2.rectangle(canvas, (130, 88), (850, 470), (225, 185, 105), 3)
            cv2.putText(canvas, "ALLIANCE & SYSTEM MAIL", (240, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 220, 130), 2)
            msg = "UNREAD REWARDS: +1000 GOLD" if self.unread_mail else "ALL MAIL CLAIMED!"
            cv2.putText(canvas, msg, (270, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (140, 240, 165), 2)

        elif self.scene == "world":
            # World map grid lines
            for gx in range(80, self.WIDTH, 120):
                cv2.line(canvas, (gx, 60), (gx, self.HEIGHT), (34, 58, 38), 1)
            for gy in range(120, self.HEIGHT, 100):
                cv2.line(canvas, (0, gy), (self.WIDTH, gy), (34, 58, 38), 1)
            cv2.putText(canvas, "WORLD MAP - RESOURCE ZONE", (280, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (185, 240, 185), 2)

        elif self.scene == "march_modal":
            cv2.rectangle(canvas, (170, 92), (815, 462), (34, 42, 54), -1)
            cv2.rectangle(canvas, (170, 92), (815, 462), (110, 185, 255), 3)
            cv2.putText(canvas, "DISPATCH MARCH TROOPS", (275, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 235, 150), 2)
            cv2.putText(canvas, "Target: LV5 Gold Mine  |  Troops: 50,000", (245, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 230, 245), 2)

        # Draw interactive buttons
        for btn in self._current_buttons():
            r = btn.rect
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.bg_bgr, -1)
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.border_bgr, 3)
            tsize, _ = cv2.getTextSize(btn.text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            tx = r.x + (r.w - tsize[0]) // 2
            ty = r.y + (r.h + tsize[1]) // 2
            cv2.putText(canvas, btn.text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (250, 250, 255), 2, cv2.LINE_AA)

            if btn.badge_red:
                cx, cy = r.x2 - 14, r.y + 14
                cv2.circle(canvas, (cx, cy), 10, (53, 57, 229), -1)  # #E53935
                cv2.circle(canvas, (cx, cy), 10, (255, 255, 255), 2)

        return canvas

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        for btn in self._current_buttons():
            r = btn.rect
            if r.x <= tx <= r.x2 and r.y <= ty <= r.y2:
                self._on_btn(btn.id_name)
                break
        return (tx, ty)

    def _on_btn(self, btn_id: str) -> None:
        if btn_id.endswith("btn_popup_close"):
            self.popups_closed += 1
            self.scene = "city"
        elif btn_id.endswith("btn_harvest"):
            if self.harvest_ready:
                self.harvest_ready = False
                self.food += 500
                self.harvest_count += 1
        elif btn_id.endswith("btn_mail"):
            self.scene = "mail"
        elif btn_id.endswith("btn_claim_all"):
            if self.unread_mail:
                self.unread_mail = False
                self.gold += 1000
                self.mail_claimed += 1
        elif btn_id.endswith("btn_mail_back") or btn_id.endswith("btn_back_city"):
            self.scene = "city"
        elif btn_id.endswith("btn_event"):
            if self.unread_event:
                self.unread_event = False
                self.gems += 300
                self.event_claimed += 1
        elif btn_id.endswith("btn_world"):
            self.scene = "world"
        elif btn_id.endswith("btn_gather"):
            self.scene = "march_modal"
        elif btn_id.endswith("btn_march"):
            self.marches_sent += 1
            self.gold += 200
            self.scene = "world"
        elif btn_id.endswith("btn_cancel_march"):
            self.scene = "world"
        elif btn_id.endswith("btn_reset"):
            self.reset_state()

    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        return self.tap(x, y, jitter=jitter)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        pass

    def input_text(self, text: str) -> None:
        pass

    def press_key(self, key: str) -> None:
        if key.upper() in ("BACK", "ESCAPE"):
            if self.scene == "march_modal":
                self.scene = "world"
            elif self.scene in ("mail", "popup", "world"):
                self.scene = "city"

    def dump_ui_xml(self) -> Optional[str]:
        root = ET.Element("hierarchy", {"rotation": "0"})
        frame = ET.SubElement(
            root,
            "node",
            {
                "index": "0",
                "text": "",
                "resource-id": "com.slg.demo:id/root",
                "class": "android.widget.FrameLayout",
                "package": "com.slg.demo",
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
                    "package": "com.slg.demo",
                    "content-desc": btn.text,
                    "clickable": "true",
                    "enabled": "true",
                    "checked": "false",
                    "bounds": f"[{r.x},{r.y}][{r.x2},{r.y2}]",
                },
            )
        return '<?xml version="1.0" encoding="UTF-8"?>' + ET.tostring(root, encoding="unicode")
