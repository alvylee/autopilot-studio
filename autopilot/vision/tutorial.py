"""Zero-template offline OpenCV detectors for game tutorials: Spotlight Mask & Animated Pointer Motion."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from autopilot.models import MatchResult, Rect


def _crop_roi(screen: np.ndarray, roi: Optional[Rect]) -> tuple[np.ndarray, int, int]:
    if roi is None:
        return screen, 0, 0
    h, w = screen.shape[:2]
    if roi.x >= w or roi.y >= h or roi.x2 <= 0 or roi.y2 <= 0:
        return screen[0:0, 0:0], 0, 0
    ox = max(0, roi.x)
    oy = max(0, roi.y)
    x2 = min(w, roi.x2)
    y2 = min(h, roi.y2)
    return screen[oy:y2, ox:x2], ox, oy


def find_tutorial_spotlight(
    screen: np.ndarray,
    dim_threshold: int = 85,
    bright_threshold: int = 135,
    min_dim_ratio: float = 0.45,
    min_area: int = 800,
    max_area_ratio: float = 0.35,
    roi: Optional[Rect] = None,
) -> MatchResult:
    """Detect a bright highlighted UI button surrounded by a dimmed tutorial overlay mask.

    Works on classic mobile game tutorials where the background is darkened by a semi-transparent
    black overlay and only the target button remains bright.
    """
    sub, ox, oy = _crop_roi(screen, roi)
    if sub.size == 0 or sub.shape[0] < 16 or sub.shape[1] < 16:
        return MatchResult(found=False, label="Spotlight")

    sh, sw = sub.shape[:2]
    total_pixels = float(sh * sw)

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    # Step 1: Verify that a large portion of the frame is actually dimmed (tutorial mask present)
    dim_ratio = float(np.count_nonzero(v_channel <= dim_threshold)) / total_pixels
    if dim_ratio < min_dim_ratio:
        return MatchResult(
            found=False,
            confidence=0.0,
            label="Spotlight",
            extra={"dim_ratio": round(dim_ratio, 3)},
        )

    # Step 2: Segment bright highlighted foreground cutout(s)
    bright_mask = (v_channel >= bright_threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = total_pixels * max_area_ratio

    best_score = -1.0
    best_rect: Optional[Rect] = None

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < min_area or area > max_area:
            continue
        aspect = max(cw / float(max(1, ch)), ch / float(max(1, cw)))
        if aspect > 8.0:
            # Skip ultra-thin HUD divider bars
            continue

        patch_v = v_channel[y : y + ch, x : x + cw]
        mean_v = float(np.mean(patch_v)) / 255.0
        fill_ratio = float(cv2.contourArea(cnt)) / float(max(1, area))
        score = mean_v * 0.65 + fill_ratio * 0.35

        if score > best_score:
            best_score = score
            best_rect = Rect(ox + int(x), oy + int(y), int(cw), int(ch))

    if best_rect is not None:
        return MatchResult(
            found=True,
            rect=best_rect,
            confidence=min(1.0, max(0.0, best_score)),
            label="Spotlight",
            extra={"dim_ratio": round(dim_ratio, 3)},
        )
    return MatchResult(found=False, confidence=0.0, label="Spotlight", extra={"dim_ratio": round(dim_ratio, 3)})


def find_motion_hotspot(
    frame1: np.ndarray,
    frame2: np.ndarray,
    diff_threshold: int = 24,
    min_area: int = 180,
    max_area_ratio: float = 0.22,
    roi: Optional[Rect] = None,
) -> MatchResult:
    """Detect a localized animated tutorial indicator (pulsing ring, bouncing arrow/hand) via frame differencing."""
    if frame1.shape != frame2.shape:
        return MatchResult(found=False, label="Motion")

    sub1, ox, oy = _crop_roi(frame1, roi)
    sub2, _, _ = _crop_roi(frame2, roi)
    if sub1.size == 0 or sub1.shape[0] < 16 or sub1.shape[1] < 16:
        return MatchResult(found=False, label="Motion")

    g1 = cv2.cvtColor(sub1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(sub2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    _, thresh = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)

    # Reject whole-screen transitions/camera pans (>30% pixels changed)
    total_pixels = float(sub1.shape[0] * sub1.shape[1])
    changed_ratio = float(np.count_nonzero(thresh)) / total_pixels
    if changed_ratio > 0.30 or changed_ratio == 0.0:
        return MatchResult(
            found=False,
            confidence=0.0,
            label="Motion",
            extra={"changed_ratio": round(changed_ratio, 4)},
        )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    merged = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    merged = cv2.dilate(merged, kernel, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = total_pixels * max_area_ratio

    best_energy = -1.0
    best_rect: Optional[Rect] = None
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < min_area or area > max_area:
            continue
        energy = float(np.sum(diff[y : y + ch, x : x + cw]))
        if energy > best_energy:
            best_energy = energy
            best_rect = Rect(ox + int(x), oy + int(y), int(cw), int(ch))

    if best_rect is not None:
        return MatchResult(
            found=True,
            rect=best_rect,
            confidence=min(1.0, max(0.5, changed_ratio * 20.0)),
            label="MotionGuide",
            extra={"changed_ratio": round(changed_ratio, 4)},
        )
    return MatchResult(found=False, confidence=0.0, label="Motion", extra={"changed_ratio": round(changed_ratio, 4)})
