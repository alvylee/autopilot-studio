"""Shared data models for AutoPilot Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Rect:
    """Axis-aligned rectangle in screen pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def to_list(self) -> list[int]:
        return [int(self.x), int(self.y), int(self.w), int(self.h)]

    @classmethod
    def from_list(cls, values: list[int] | tuple[int, int, int, int]) -> "Rect":
        return cls(int(values[0]), int(values[1]), int(values[2]), int(values[3]))

    @classmethod
    def from_bounds(cls, x1: int, y1: int, x2: int, y2: int) -> "Rect":
        return cls(int(x1), int(y1), max(0, int(x2 - x1)), max(0, int(y2 - y1)))


@dataclass
class MatchResult:
    """Result from template matching, color search, OCR, or UI element lookup."""

    found: bool
    rect: Optional[Rect] = None
    confidence: float = 0.0
    label: str = ""
    text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> Optional[tuple[int, int]]:
        return self.rect.center if self.rect is not None else None


@dataclass
class ColorPoint:
    """Single color sample, either absolute or relative (dx, dy) to an anchor point."""

    dx: int
    dy: int
    color_hex: str  # "#RRGGBB"
    tolerance: int = 15

    def to_rgb(self) -> tuple[int, int, int]:
        h = self.color_hex.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx": int(self.dx),
            "dy": int(self.dy),
            "color_hex": self.color_hex.upper(),
            "tolerance": int(self.tolerance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorPoint":
        return cls(
            dx=int(data.get("dx", 0)),
            dy=int(data.get("dy", 0)),
            color_hex=str(data.get("color_hex", "#FFFFFF")).upper(),
            tolerance=int(data.get("tolerance", 15)),
        )


@dataclass
class UIElement:
    """Normalized UI node from Android UIAutomator hierarchy."""

    text: str = ""
    resource_id: str = ""
    content_desc: str = ""
    class_name: str = ""
    package: str = ""
    bounds: Rect = field(default_factory=lambda: Rect(0, 0, 0, 0))
    clickable: bool = False
    enabled: bool = True
    checked: bool = False
    index: int = 0

    @property
    def display_label(self) -> str:
        if self.text:
            return f'"{self.text}"'
        if self.content_desc:
            return f'desc:"{self.content_desc}"'
        if self.resource_id:
            short_id = self.resource_id.split("/")[-1]
            return f"#{short_id}"
        return self.class_name.split(".")[-1] or "Node"


@dataclass
class DeviceInfo:
    """Descriptor for an available automation target (ADB emulator, PC window, or Mock)."""

    device_id: str
    name: str
    driver_type: str  # "adb", "pc", "mock"
    status: str = "online"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        prefix = {
            "adb": "[ADB]",
            "pc": "[PC]",
            "mock": "[演示]",
            "mock_slg": "[演示]",
            "mock_slg_full": "[演示]",
        }.get(
            self.driver_type, f"[{self.driver_type}]"
        )
        return f"{prefix} {self.name} ({self.device_id})"
