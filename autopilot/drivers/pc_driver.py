"""Windows PC window capture & desktop automation driver."""

from __future__ import annotations

import platform
import time
from typing import Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo


class PCWindowDriver(DeviceDriver):
    """Captures and automates a Windows desktop window (or full desktop) via mss + pyautogui/win32."""

    def __init__(self, device_info: DeviceInfo) -> None:
        super().__init__(device_info)
        self._hwnd: Optional[int] = device_info.extra.get("hwnd")
        self._region: Optional[tuple[int, int, int, int]] = None  # (left, top, width, height)

    @staticmethod
    def list_windows() -> list[DeviceInfo]:
        """Enumerate visible top-level windows on Windows (returns full-screen option on other OS)."""
        devices: list[DeviceInfo] = []
        if platform.system() == "Windows":
            try:
                import win32gui  # type: ignore

                def _enum_cb(hwnd: int, results: list[DeviceInfo]) -> None:
                    if not win32gui.IsWindowVisible(hwnd):
                        return
                    title = win32gui.GetWindowText(hwnd).strip()
                    if not title:
                        return
                    rect = win32gui.GetWindowRect(hwnd)
                    w, h = rect[2] - rect[0], rect[3] - rect[1]
                    if w < 100 or h < 100:
                        return
                    results.append(
                        DeviceInfo(
                            device_id=f"hwnd:{hwnd}",
                            name=title[:40],
                            driver_type="pc",
                            status="online",
                            extra={"hwnd": hwnd, "rect": rect},
                        )
                    )

                win32gui.EnumWindows(_enum_cb, devices)
            except ImportError:
                pass

        devices.insert(
            0,
            DeviceInfo(
                device_id="pc:desktop",
                name="PC 主屏幕 (全屏)",
                driver_type="pc",
                status="online",
                extra={"hwnd": None},
            ),
        )
        return devices

    def _get_target_rect(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) of the target window or primary monitor."""
        if self._hwnd and platform.system() == "Windows":
            try:
                import win32gui  # type: ignore

                left, top, right, bottom = win32gui.GetWindowRect(self._hwnd)
                return (left, top, max(1, right - left), max(1, bottom - top))
            except Exception:
                pass

        try:
            import mss  # type: ignore

            with mss.mss() as sct:
                mon = sct.monitors[1]
                return (mon["left"], mon["top"], mon["width"], mon["height"])
        except Exception:
            return (0, 0, 1920, 1080)

    def connect(self) -> None:
        self._region = self._get_target_rect()
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def screenshot(self) -> np.ndarray:
        left, top, width, height = self._get_target_rect()
        self._region = (left, top, width, height)

        try:
            import mss  # type: ignore

            with mss.mss() as sct:
                raw = sct.grab({"left": left, "top": top, "width": width, "height": height})
                img = np.array(raw)
                return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        except ImportError:
            pass

        try:
            from PIL import ImageGrab  # type: ignore

            pil_img = ImageGrab.grab(bbox=(left, top, left + width, top + height))
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise RuntimeError(
                f"PC 截屏失败，请安装 mss 或在 Windows 桌面环境中运行: {exc}"
            ) from exc

    def _to_screen_coords(self, x: int, y: int) -> tuple[int, int]:
        left, top, _, _ = self._get_target_rect()
        return (left + int(x), top + int(y))

    def _require_pyautogui(self):
        try:
            import pyautogui  # type: ignore

            pyautogui.FAILSAFE = False
            return pyautogui
        except ImportError as exc:
            raise RuntimeError("请先安装 pyautogui 以启用 PC 端鼠标键盘控制: pip install pyautogui") from exc

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        sx, sy = self._to_screen_coords(tx, ty)
        pg = self._require_pyautogui()
        pg.click(sx, sy)
        return (tx, ty)

    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        sx, sy = self._to_screen_coords(tx, ty)
        pg = self._require_pyautogui()
        pg.mouseDown(sx, sy)
        time.sleep(max(0.05, duration_ms / 1000.0))
        pg.mouseUp(sx, sy)
        return (tx, ty)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        sx1, sy1 = self._to_screen_coords(x1, y1)
        sx2, sy2 = self._to_screen_coords(x2, y2)
        pg = self._require_pyautogui()
        pg.moveTo(sx1, sy1)
        pg.dragTo(sx2, sy2, duration=max(0.05, duration_ms / 1000.0), button="left")

    def input_text(self, text: str) -> None:
        pg = self._require_pyautogui()
        pg.write(text, interval=0.02)

    def press_key(self, key: str) -> None:
        pg = self._require_pyautogui()
        key_map = {
            "BACK": "esc",
            "ESCAPE": "esc",
            "ENTER": "enter",
            "HOME": "home",
            "SPACE": "space",
            "TAB": "tab",
            "BACKSPACE": "backspace",
            "DELETE": "delete",
        }
        pg.press(key_map.get(key.upper(), key.lower()))
