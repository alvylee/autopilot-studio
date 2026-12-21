"""Fast single-point and multi-point relative color matching using NumPy."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from autopilot.models import ColorPoint, MatchResult, Rect


def bgr_to_hex(b: int, g: int, r: int) -> str:
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    h = color_hex.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"无效的十六进制颜色值: {color_hex}")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b, g, r)


def get_pixel_hex(screen: np.ndarray, x: int, y: int) -> str:
    h, w = screen.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise IndexError(f"坐标 ({x}, {y}) 超出图像范围 ({w}x{h})")
    b, g, r = screen[int(y), int(x)]
    return bgr_to_hex(int(b), int(g), int(r))


def _color_within_tolerance(pixel_bgr: np.ndarray, target_bgr: tuple[int, int, int], tolerance: int) -> bool:
    diff = np.abs(pixel_bgr.astype(np.int16) - np.array(target_bgr, dtype=np.int16))
    return bool(np.all(diff <= tolerance))


def check_color_at(
    screen: np.ndarray,
    x: int,
    y: int,
    color_hex: str,
    tolerance: int = 15,
) -> bool:
    """Check whether pixel at (x, y) matches color_hex within per-channel RGB tolerance."""
    h, w = screen.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return False
    target_bgr = hex_to_bgr(color_hex)
    return _color_within_tolerance(screen[int(y), int(x)], target_bgr, tolerance)


def find_color(
    screen: np.ndarray,
    color_hex: str,
    tolerance: int = 15,
    roi: Optional[Rect] = None,
) -> MatchResult:
    """Find the first pixel matching color_hex inside ROI (or full screen)."""
    target_bgr = np.array(hex_to_bgr(color_hex), dtype=np.int16)
    h, w = screen.shape[:2]
    if roi is not None:
        x1 = max(0, min(w - 1, roi.x))
        y1 = max(0, min(h - 1, roi.y))
        x2 = max(x1 + 1, min(w, roi.x2))
        y2 = max(y1 + 1, min(h, roi.y2))
        sub = screen[y1:y2, x1:x2]
    else:
        x1, y1 = 0, 0
        sub = screen

    diff = np.abs(sub.astype(np.int16) - target_bgr)
    mask = np.all(diff <= tolerance, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return MatchResult(found=False, confidence=0.0, label=color_hex.upper())

    fx = x1 + int(xs[0])
    fy = y1 + int(ys[0])
    return MatchResult(
        found=True,
        rect=Rect(fx - 4, fy - 4, 9, 9),
        confidence=1.0,
        label=color_hex.upper(),
        extra={"point": (fx, fy), "match_count": int(len(xs))},
    )


def find_multi_color(
    screen: np.ndarray,
    anchor_hex: str,
    offsets: Sequence[ColorPoint],
    tolerance: int = 15,
    roi: Optional[Rect] = None,
) -> MatchResult:
    """Classic game-automation multi-point relative color matching.

    Searches for an anchor pixel matching `anchor_hex`, then validates every
    offset `(dx, dy, color_hex)` relative to that anchor pixel.
    """
    if not offsets:
        return find_color(screen, anchor_hex, tolerance=tolerance, roi=roi)

    h, w = screen.shape[:2]
    if roi is not None:
        rx1 = max(0, min(w - 1, roi.x))
        ry1 = max(0, min(h - 1, roi.y))
        rx2 = max(rx1 + 1, min(w, roi.x2))
        ry2 = max(ry1 + 1, min(h, roi.y2))
    else:
        rx1, ry1, rx2, ry2 = 0, 0, w, h

    # Shrink anchor search bounds so all offsets remain inside image boundaries
    min_dx = min(0, *(p.dx for p in offsets))
    max_dx = max(0, *(p.dx for p in offsets))
    min_dy = min(0, *(p.dy for p in offsets))
    max_dy = max(0, *(p.dy for p in offsets))

    sx1 = max(rx1, -min_dx)
    sy1 = max(ry1, -min_dy)
    sx2 = min(rx2, w - max_dx)
    sy2 = min(ry2, h - max_dy)

    if sx2 <= sx1 or sy2 <= sy1:
        return MatchResult(found=False, confidence=0.0, label=f"MultiColor({anchor_hex})")

    screen_i16 = screen.astype(np.int16)
    anchor_bgr = np.array(hex_to_bgr(anchor_hex), dtype=np.int16)

    # Start with mask of pixels matching the anchor color
    sub_anchor = screen_i16[sy1:sy2, sx1:sx2]
    mask = np.all(np.abs(sub_anchor - anchor_bgr) <= tolerance, axis=2)

    if not np.any(mask):
        return MatchResult(found=False, confidence=0.0, label=f"MultiColor({anchor_hex})")

    # Intersect shifted masks for every offset color point (fully vectorized!)
    for pt in offsets:
        pt_bgr = np.array(hex_to_bgr(pt.color_hex), dtype=np.int16)
        pt_tol = pt.tolerance if pt.tolerance >= 0 else tolerance
        sub_shifted = screen_i16[sy1 + pt.dy : sy2 + pt.dy, sx1 + pt.dx : sx2 + pt.dx]
        mask &= np.all(np.abs(sub_shifted - pt_bgr) <= pt_tol, axis=2)
        if not np.any(mask):
            return MatchResult(found=False, confidence=0.0, label=f"MultiColor({anchor_hex})")

    ys, xs = np.where(mask)
    ax = sx1 + int(xs[0])
    ay = sy1 + int(ys[0])

    box_x1 = max(0, ax + min_dx - 2)
    box_y1 = max(0, ay + min_dy - 2)
    box_x2 = min(w, ax + max_dx + 3)
    box_y2 = min(h, ay + max_dy + 3)

    return MatchResult(
        found=True,
        rect=Rect.from_bounds(box_x1, box_y1, box_x2, box_y2),
        confidence=1.0,
        label=f"MultiColor({anchor_hex}, +{len(offsets)}pts)",
        extra={"anchor": (ax, ay), "match_count": int(len(xs))},
    )
