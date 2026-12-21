"""Smart Visual Action Recorder — learns OCR text clicks, icon template clicks, taps, and swipes from user demonstrations."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from autopilot.models import Rect
from autopilot.vision.matcher import save_image_unicode
from autopilot.vision.ocr import get_ocr_engine
from autopilot.workflow.schema import Step, Workflow, create_default_step


_PURE_NUMERIC_RE = re.compile(r"^[\d\s,.:/%+-]+$")


@dataclass
class RecordedAction:
    """Metadata for a single learned action step during demonstration recording."""

    step: Step
    kind: str  # "ocr" | "image" | "tap" | "swipe"
    summary: str
    highlight_rect: Optional[Rect] = None
    timestamp: float = field(default_factory=time.monotonic)


class SmartActionRecorder:
    """Watches user clicks & swipes on live screenshots and converts them into resilient visual workflow steps."""

    def __init__(self, base_dir: Path, session_id: Optional[str] = None) -> None:
        self.base_dir = base_dir
        self.session_id = session_id or time.strftime("%m%d_%H%M%S")
        self.actions: list[RecordedAction] = []
        self._last_action_ts: Optional[float] = None

    def reset(self) -> None:
        self.session_id = time.strftime("%m%d_%H%M%S")
        self.actions.clear()
        self._last_action_ts = None

    def undo_last(self) -> Optional[RecordedAction]:
        if not self.actions:
            return None
        removed = self.actions.pop()
        self._last_action_ts = self.actions[-1].timestamp if self.actions else None
        return removed

    def _update_previous_delay(self, now: float) -> None:
        """Adjust previous step's post-delay based on actual user pacing (clamped cleanly)."""
        if self.actions and self._last_action_ts is not None:
            dt = now - self._last_action_ts
            # Clamp to realistic loading wait [0.6s, 3.5s] so slow human thinking doesn't stall replay
            self.actions[-1].step.delay_after_sec = round(max(0.6, min(3.5, dt)), 2)

    def _previous_was_search(self) -> bool:
        if not self.actions:
            return False
        prev = self.actions[-1]
        if prev.kind == "ocr":
            q = str(prev.step.params.get("query", "")).lower()
            return any(k in q for k in ("搜索", "search", "前往", "go"))
        return False

    def record_tap(self, frame_bgr: np.ndarray, x: int, y: int) -> RecordedAction:
        """Analyze what the user clicked at (x, y) BEFORE the click takes effect and learn a robust Step."""
        now = time.monotonic()
        self._update_previous_delay(now)

        h, w = frame_bgr.shape[:2]
        x = max(0, min(w - 1, int(x)))
        y = max(0, min(h - 1, int(y)))
        idx = len(self.actions) + 1

        # 1. Try fast local OCR around the click point (260x96 window)
        ocr_action = self._try_learn_ocr_click(frame_bgr, x, y, idx, now)
        if ocr_action is not None:
            self.actions.append(ocr_action)
            self._last_action_ts = now
            return ocr_action

        # 2. If user clicked near screen center right after Search/Go -> map node/barbarian (changes visually every time)
        near_center = abs(x - w / 2.0) <= w * 0.13 and abs(y - h / 2.0) <= h * 0.15
        if near_center and self._previous_was_search():
            step = create_default_step(
                "tap",
                name=f"第{idx}步 · 点击地图中心目标",
                x=x,
                y=y,
                jitter=6,
            )
            step.delay_after_sec = 0.8
            rec = RecordedAction(
                step=step,
                kind="tap",
                summary=f"点击地图中心 ({x}, {y})",
                highlight_rect=Rect(max(0, x - 24), max(0, y - 24), 48, 48),
                timestamp=now,
            )
            self.actions.append(rec)
            self._last_action_ts = now
            return rec

        # 3. Check visual richness around (x, y): if it's a textured icon/button, auto-crop a template!
        icon_action = self._try_learn_icon_click(frame_bgr, x, y, idx, now)
        if icon_action is not None:
            self.actions.append(icon_action)
            self._last_action_ts = now
            return icon_action

        # 4. Fallback: plain coordinate click (e.g., tapping blank space to dismiss dialogue)
        step = create_default_step(
            "tap",
            name=f"第{idx}步 · 点击坐标 ({x},{y})",
            x=x,
            y=y,
            jitter=5,
        )
        step.delay_after_sec = 0.8
        rec = RecordedAction(
            step=step,
            kind="tap",
            summary=f"点击位置 ({x}, {y})",
            highlight_rect=Rect(max(0, x - 20), max(0, y - 20), 40, 40),
            timestamp=now,
        )
        self.actions.append(rec)
        self._last_action_ts = now
        return rec

    def record_swipe(
        self,
        frame_bgr: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 350,
    ) -> RecordedAction:
        """Record a drag/swipe gesture."""
        now = time.monotonic()
        self._update_previous_delay(now)
        idx = len(self.actions) + 1
        step = create_default_step(
            "swipe",
            name=f"第{idx}步 · 滑动屏幕",
            x1=int(x1),
            y1=int(y1),
            x2=int(x2),
            y2=int(y2),
            duration_ms=int(duration_ms),
        )
        step.delay_after_sec = 0.8
        rec = RecordedAction(
            step=step,
            kind="swipe",
            summary=f"滑动 ({x1},{y1}) → ({x2},{y2})",
            highlight_rect=Rect.from_bounds(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
            timestamp=now,
        )
        self.actions.append(rec)
        self._last_action_ts = now
        return rec

    def _try_learn_ocr_click(
        self,
        frame_bgr: np.ndarray,
        x: int,
        y: int,
        idx: int,
        now: float,
    ) -> Optional[RecordedAction]:
        h, w = frame_bgr.shape[:2]
        local_roi = Rect.from_bounds(
            max(0, x - 135),
            max(0, y - 50),
            min(w, x + 135),
            min(h, y + 50),
        )
        try:
            ocr = get_ocr_engine()
            if not ocr.is_available:
                return None
            items = ocr.recognize(frame_bgr, roi=local_roi, min_confidence=0.55)
        except Exception:
            return None

        best_item = None
        best_dist = 1e9
        for item in items:
            if item.rect is None:
                continue
            txt = item.text.strip()
            if not txt or len(txt) > 12 or _PURE_NUMERIC_RE.match(txt):
                continue
            r = item.rect
            # Point must lie inside or very close (<= 22px) to the text bounding box
            pad = 22
            if (r.x - pad) <= x <= (r.x2 + pad) and (r.y - pad) <= y <= (r.y2 + pad):
                cx, cy = r.center
                dist = (cx - x) ** 2 + (cy - y) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_item = item

        if best_item is None or best_item.rect is None:
            return None

        label_txt = best_item.text.strip()
        # Generous search ROI around the learned button so small shifts still match fast
        search_roi = Rect.from_bounds(
            max(0, best_item.rect.x - 160),
            max(0, best_item.rect.y - 95),
            min(w, best_item.rect.x2 + 160),
            min(h, best_item.rect.y2 + 95),
        )
        step = create_default_step(
            "ocr_find_click",
            name=f"第{idx}步 · 找字点击【{label_txt}】",
            query=label_txt,
            match_mode="contains",
            case_sensitive=False,
            min_confidence=0.5,
            roi=search_roi.to_list(),
            timeout_sec=8.0,
            poll_interval_sec=0.4,
            jitter=4,
            on_fail="continue",
        )
        step.delay_after_sec = 0.8
        return RecordedAction(
            step=step,
            kind="ocr",
            summary=f"学到文字按钮: 【{label_txt}】",
            highlight_rect=best_item.rect,
            timestamp=now,
        )

    def _try_learn_icon_click(
        self,
        frame_bgr: np.ndarray,
        x: int,
        y: int,
        idx: int,
        now: float,
    ) -> Optional[RecordedAction]:
        h, w = frame_bgr.shape[:2]
        half = 34  # 68x68 icon patch centered on click
        x1 = max(0, x - half)
        y1 = max(0, y - half)
        x2 = min(w, x + half)
        y2 = min(h, y + half)
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return None

        patch = frame_bgr[y1:y2, x1:x2].copy()
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Skip nearly solid/flat patches (e.g., tapping empty background)
        if float(np.std(gray)) < 16.0:
            return None

        rel_path = Path("assets") / "templates" / f"rec_{self.session_id}_{idx:02d}.png"
        save_image_unicode(self.base_dir / rel_path, patch)

        search_roi = Rect.from_bounds(
            max(0, x1 - 120),
            max(0, y1 - 100),
            min(w, x2 + 120),
            min(h, y2 + 100),
        )
        step = create_default_step(
            "find_image_click",
            name=f"第{idx}步 · 找图标点击 ({x},{y})",
            template_path=rel_path.as_posix(),
            threshold=0.78,
            timeout_sec=8.0,
            poll_interval_sec=0.4,
            roi=search_roi.to_list(),
            grayscale=False,
            multi_scale=True,
            jitter=4,
            on_fail="continue",
        )
        step.delay_after_sec = 0.8
        return RecordedAction(
            step=step,
            kind="image",
            summary=f"学到图标按钮 ({x}, {y})",
            highlight_rect=Rect.from_bounds(x1, y1, x2, y2),
            timestamp=now,
        )

    def build_workflow(self, name: str, loop_count: int = 1) -> Workflow:
        """Assemble recorded actions into a runnable Workflow (optionally wrapped in a Loop)."""
        steps = [a.step for a in self.actions]
        wf = Workflow(
            name=name,
            description=f"由示范录制自动学习生成（共 {len(steps)} 步，视觉等待防卡顿）",
        )
        if loop_count != 1:
            loop_step = create_default_step(
                "loop",
                name="无限循环执行" if loop_count <= 0 else f"循环执行 {loop_count} 次",
                iterations=int(loop_count),
            )
            loop_step.children = steps
            wf.steps = [loop_step]
        else:
            wf.steps = steps
        return wf
