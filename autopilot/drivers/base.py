"""Abstract base interface for all automation device drivers."""

from __future__ import annotations

import abc
import random
from typing import Optional

import numpy as np

from autopilot.models import DeviceInfo, UIElement


class DeviceDriver(abc.ABC):
    """Unified interface for controlling an Android emulator, PC window, or simulator."""

    def __init__(self, device_info: DeviceInfo) -> None:
        self.device_info = device_info
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @abc.abstractmethod
    def connect(self) -> None:
        """Establish connection to the target device."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close connection to the target device."""

    @abc.abstractmethod
    def screenshot(self) -> np.ndarray:
        """Capture current screen as BGR uint8 numpy array (H, W, 3)."""

    def screen_size(self) -> tuple[int, int]:
        """Return (width, height) of the target screen."""
        img = self.screenshot()
        h, w = img.shape[:2]
        return (w, h)

    @abc.abstractmethod
    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        """Tap/click at (x, y) with optional random pixel offset. Returns actual (x, y)."""

    @abc.abstractmethod
    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        """Long press at (x, y) for duration_ms milliseconds."""

    @abc.abstractmethod
    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        """Swipe/drag from (x1, y1) to (x2, y2)."""

    def zoom(self, direction: str = "out", steps: int = 1) -> bool:
        """Optional camera zoom ('in' or 'out'). Returns True if supported and executed."""
        return False

    @abc.abstractmethod
    def input_text(self, text: str) -> None:
        """Type text into the currently focused field."""

    @abc.abstractmethod
    def press_key(self, key: str) -> None:
        """Send a logical key event (e.g. BACK, HOME, ENTER, ESCAPE, RECENTS)."""

    def start_app(self, package_or_path: str) -> None:
        """Launch an app by package name (Android) or executable path (PC)."""
        raise NotImplementedError("start_app is not supported by this driver")

    def stop_app(self, package_or_name: str) -> None:
        """Force-stop an app."""
        raise NotImplementedError("stop_app is not supported by this driver")

    def dump_ui_xml(self) -> Optional[str]:
        """Return raw Android UIAutomator XML hierarchy, or None if unavailable."""
        return None

    def dump_ui_elements(self) -> list[UIElement]:
        """Parse and return normalized UI elements from the current screen."""
        xml_str = self.dump_ui_xml()
        if not xml_str:
            return []
        from autopilot.vision.ui_tree import parse_ui_hierarchy

        return parse_ui_hierarchy(xml_str)

    @staticmethod
    def apply_jitter(x: int, y: int, jitter: int) -> tuple[int, int]:
        """Apply truncated 2D Gaussian offset (human-like: clustered near center, bounded)."""
        if jitter <= 0:
            return (int(x), int(y))
        sigma = max(1.0, float(jitter) / 2.2)
        dx = int(round(max(-jitter, min(jitter, random.gauss(0.0, sigma)))))
        dy = int(round(max(-jitter, min(jitter, random.gauss(0.0, sigma)))))
        rx = max(0, int(x) + dx)
        ry = max(0, int(y) + dy)
        return (rx, ry)
