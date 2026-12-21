"""Interactive synthetic mobile game/app simulator for instant offline testing."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo, Rect


@dataclass
class _SimButton:
    id_name: str
    text: str
    rect: Rect
    bg_bgr: tuple[int, int, int]
    border_bgr: tuple[int, int, int]
    badge_red: bool = False


class MockDriver(DeviceDriver):
    """Built-in interactive mobile game simulator (960x540) supporting Vision, Color, OCR, and UI Tree."""

    WIDTH = 960
    HEIGHT = 540

    def __init__(self, device_info: Optional[DeviceInfo] = None) -> None:
        info = device_info or DeviceInfo(
            device_id="mock:game-sim",
            name="内置演示模拟器 (960x540 手游场景)",
            driver_type="mock",
            status="online",
        )
        super().__init__(info)
        self.scene = "lobby"  # lobby | signin | battle | victory
        self.signed_in = False
        self.gold = 1200
        self.stamina = 80
        self.battles_won = 0
        self.last_tap: Optional[tuple[int, int]] = None
        self.typed_text: str = ""

    def reset_state(self) -> None:
        self.scene = "lobby"
        self.signed_in = False
        self.gold = 1200
        self.stamina = 80
        self.battles_won = 0
        self.last_tap = None
        self.typed_text = ""

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def _current_buttons(self) -> list[_SimButton]:
        if self.scene == "lobby":
            return [
                _SimButton(
                    id_name="com.demo.game:id/btn_signin",
                    text="DAILY SIGN",
                    rect=Rect(60, 140, 220, 80),
                    bg_bgr=(150, 95, 35),
                    border_bgr=(240, 190, 90),
                    badge_red=not self.signed_in,
                ),
                _SimButton(
                    id_name="com.demo.game:id/btn_battle",
                    text="START BATTLE",
                    rect=Rect(640, 390, 260, 96),
                    bg_bgr=(45, 70, 210),
                    border_bgr=(90, 150, 255),
                ),
                _SimButton(
                    id_name="com.demo.game:id/btn_shop",
                    text="SHOP",
                    rect=Rect(60, 255, 220, 75),
                    bg_bgr=(70, 110, 60),
                    border_bgr=(140, 220, 130),
                ),
                _SimButton(
                    id_name="com.demo.game:id/btn_reset",
                    text="RESET DEMO",
                    rect=Rect(60, 420, 190, 56),
                    bg_bgr=(75, 75, 85),
                    border_bgr=(150, 150, 165),
                ),
            ]
        if self.scene == "signin":
            return [
                _SimButton(
                    id_name="com.demo.game:id/btn_claim",
                    text="CLAIM REWARD",
                    rect=Rect(340, 340, 280, 84),
                    bg_bgr=(55, 165, 65),
                    border_bgr=(120, 245, 140),
                ),
                _SimButton(
                    id_name="com.demo.game:id/btn_close",
                    text="CLOSE",
                    rect=Rect(720, 95, 95, 50),
                    bg_bgr=(60, 60, 175),
                    border_bgr=(140, 140, 240),
                ),
            ]
        if self.scene == "battle":
            return [
                _SimButton(
                    id_name="com.demo.game:id/btn_skill",
                    text="ULTIMATE SKILL",
                    rect=Rect(640, 395, 260, 88),
                    bg_bgr=(175, 60, 165),
                    border_bgr=(240, 140, 240),
                ),
                _SimButton(
                    id_name="com.demo.game:id/btn_retreat",
                    text="RETREAT",
                    rect=Rect(50, 425, 160, 58),
                    bg_bgr=(70, 70, 85),
                    border_bgr=(150, 150, 165),
                ),
            ]
        # victory
        return [
            _SimButton(
                id_name="com.demo.game:id/btn_continue",
                text="CONTINUE",
                rect=Rect(350, 375, 260, 84),
                bg_bgr=(185, 125, 35),
                border_bgr=(250, 210, 110),
            ),
        ]

    def screenshot(self) -> np.ndarray:
        canvas = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)

        # Gradient background depending on scene
        if self.scene == "battle":
            top_col, bot_col = np.array([48, 28, 32]), np.array([22, 16, 26])
        elif self.scene == "victory":
            top_col, bot_col = np.array([38, 52, 26]), np.array([18, 26, 18])
        else:
            top_col, bot_col = np.array([46, 34, 24]), np.array([20, 18, 28])

        ratios = np.linspace(0.0, 1.0, self.HEIGHT)[:, None, None]
        grad = (top_col * (1.0 - ratios) + bot_col * ratios).astype(np.uint8)
        canvas[:, :] = grad

        # Top HUD Bar
        cv2.rectangle(canvas, (0, 0), (self.WIDTH, 66), (26, 24, 34), -1)
        cv2.line(canvas, (0, 66), (self.WIDTH, 66), (72, 70, 92), 2)

        # Status text in top HUD
        cv2.putText(
            canvas,
            f"AUTOPILOT RPG  |  GOLD: {self.gold}  |  STAMINA: {self.stamina}/100  |  WINS: {self.battles_won}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (235, 240, 250),
            2,
            cv2.LINE_AA,
        )

        # Distinct HP/MP bars (great for single & multi-point color testing)
        cv2.rectangle(canvas, (340, 120), (620, 146), (35, 35, 45), -1)
        cv2.rectangle(canvas, (342, 122), (590, 144), (60, 210, 75), -1)  # Green HP #4BD23C
        cv2.putText(canvas, "HP 92%", (352, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 30, 15), 2)

        cv2.rectangle(canvas, (340, 158), (620, 184), (35, 35, 45), -1)
        cv2.rectangle(canvas, (342, 160), (540, 182), (225, 145, 40), -1)  # Blue MP #2891E1
        cv2.putText(canvas, "MP 74%", (352, 177), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 250, 255), 2)

        # Scene centerpiece
        if self.scene == "lobby":
            # Stylized hero emblem in center
            cv2.circle(canvas, (480, 310), 82, (58, 48, 80), -1)
            cv2.circle(canvas, (480, 310), 82, (165, 135, 230), 3)
            pts = np.array([[480, 250], [525, 345], [435, 345]], np.int32)
            cv2.fillPoly(canvas, [pts], (95, 200, 245))
            cv2.putText(
                canvas,
                "LOBBY",
                (438, 430),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (220, 220, 240),
                2,
                cv2.LINE_AA,
            )
            if self.signed_in:
                cv2.putText(
                    canvas,
                    "SIGNED IN TODAY",
                    (66, 122),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (110, 235, 140),
                    2,
                )
        elif self.scene == "signin":
            # Modal window
            cv2.rectangle(canvas, (150, 88), (825, 460), (36, 38, 52), -1)
            cv2.rectangle(canvas, (150, 88), (825, 460), (130, 185, 250), 3)
            cv2.putText(
                canvas,
                "DAILY CHECK-IN REWARDS",
                (235, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (245, 230, 140),
                2,
                cv2.LINE_AA,
            )
            for idx in range(5):
                rx = 195 + idx * 115
                col = (55, 115, 75) if (idx == 0 and self.signed_in) else (58, 62, 84)
                cv2.rectangle(canvas, (rx, 185), (rx + 95, 295), col, -1)
                cv2.rectangle(canvas, (rx, 185), (rx + 95, 295), (140, 155, 195), 2)
                cv2.putText(
                    canvas,
                    f"DAY {idx + 1}",
                    (rx + 16, 224),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (235, 235, 245),
                    2,
                )
                cv2.putText(
                    canvas,
                    f"+{(idx + 1) * 100}G",
                    (rx + 16, 268),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (110, 225, 255),
                    2,
                )
        elif self.scene == "battle":
            cv2.putText(
                canvas,
                "BOSS ARENA - WAVE 1/1",
                (310, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (120, 150, 255),
                2,
                cv2.LINE_AA,
            )
            # Boss polygon
            boss_pts = np.array([[480, 260], [565, 320], [535, 405], [425, 405], [395, 320]], np.int32)
            cv2.fillPoly(canvas, [boss_pts], (55, 50, 165))
            cv2.polylines(canvas, [boss_pts], True, (110, 130, 255), 3)
            cv2.putText(canvas, "BOSS", (446, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 240, 240), 2)
        elif self.scene == "victory":
            cv2.rectangle(canvas, (200, 115), (760, 480), (32, 46, 36), -1)
            cv2.rectangle(canvas, (200, 115), (760, 480), (110, 235, 135), 3)
            cv2.putText(
                canvas,
                "VICTORY!",
                (365, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (110, 245, 185),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "REWARD: +250 GOLD   +50 EXP",
                (295, 290),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (235, 245, 210),
                2,
                cv2.LINE_AA,
            )

        # Render interactive buttons
        for btn in self._current_buttons():
            r = btn.rect
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.bg_bgr, -1)
            cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), btn.border_bgr, 3)

            text_size, _ = cv2.getTextSize(btn.text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            tx = r.x + (r.w - text_size[0]) // 2
            ty = r.y + (r.h + text_size[1]) // 2
            cv2.putText(
                canvas,
                btn.text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (250, 250, 255),
                2,
                cv2.LINE_AA,
            )

            # Notification red dot (#E53935 in RGB -> (53, 57, 229) in BGR)
            if btn.badge_red:
                cx, cy = r.x2 - 14, r.y + 14
                cv2.circle(canvas, (cx, cy), 10, (53, 57, 229), -1)
                cv2.circle(canvas, (cx, cy), 10, (255, 255, 255), 2)

        return canvas

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        self.last_tap = (tx, ty)

        for btn in self._current_buttons():
            r = btn.rect
            if r.x <= tx <= r.x2 and r.y <= ty <= r.y2:
                self._handle_button_click(btn.id_name)
                break
        return (tx, ty)

    def _handle_button_click(self, btn_id: str) -> None:
        if btn_id.endswith("btn_signin"):
            self.scene = "signin"
        elif btn_id.endswith("btn_claim"):
            if not self.signed_in:
                self.signed_in = True
                self.gold += 100
            self.scene = "lobby"
        elif btn_id.endswith("btn_close"):
            self.scene = "lobby"
        elif btn_id.endswith("btn_battle"):
            if self.stamina >= 10:
                self.stamina -= 10
                self.scene = "battle"
        elif btn_id.endswith("btn_skill"):
            self.battles_won += 1
            self.gold += 250
            self.scene = "victory"
        elif btn_id.endswith("btn_retreat"):
            self.scene = "lobby"
        elif btn_id.endswith("btn_continue"):
            self.scene = "lobby"
        elif btn_id.endswith("btn_reset"):
            self.reset_state()

    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        return self.tap(x, y, jitter=jitter)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.last_tap = (int(x2), int(y2))

    def input_text(self, text: str) -> None:
        self.typed_text += text

    def press_key(self, key: str) -> None:
        if key.upper() in ("BACK", "ESCAPE") and self.scene != "lobby":
            self.scene = "lobby"

    def start_app(self, package_or_path: str) -> None:
        self.scene = "lobby"

    def stop_app(self, package_or_name: str) -> None:
        self.reset_state()

    def dump_ui_xml(self) -> Optional[str]:
        root = ET.Element("hierarchy", {"rotation": "0"})
        frame = ET.SubElement(
            root,
            "node",
            {
                "index": "0",
                "text": "",
                "resource-id": "com.demo.game:id/root",
                "class": "android.widget.FrameLayout",
                "package": "com.demo.game",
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
                    "package": "com.demo.game",
                    "content-desc": btn.text,
                    "clickable": "true",
                    "enabled": "true",
                    "checked": "false",
                    "bounds": f"[{r.x},{r.y}][{r.x2},{r.y2}]",
                },
            )
        return '<?xml version="1.0" encoding="UTF-8"?>' + ET.tostring(root, encoding="unicode")
