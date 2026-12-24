"""High-level Rise of Kingdoms (万国觉醒) hybrid Template + OCR Task Bot Engine.

Combines:
1. MIT open-source RoK GuiDetector state detection (HOME / MAP / WINDOW / VERIFICATION)
   using language-independent core UI templates in `assets/rok/` (resolution-scaled).
2. Relaxed bilingual (EN + ZH) offline RapidOCR with CJK whitespace normalization +
   multi-scale OpenCV template matching + proven 1280x720 coordinate fallbacks.
3. Strict safety guards: immediately pauses and alerts human on any verification
   dialog (never attempts to bypass CAPTCHAs) and cancels accidental exit-game prompts.
"""

from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import MatchResult, Rect
from autopilot.vision.matcher import find_template, load_image_unicode
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.tutorial import find_tutorial_spotlight
from autopilot.rok.profile import GovernorProfile, ProfileStore


# Reference 1280x720 coordinates (derived from MIT RoK layout conventions, auto-scaled at runtime)
REF_W, REF_H = 1280, 720

POS_HOME_MAP_TOGGLE = (60, 640)        # Bottom-left City <-> World Map toggle (10,602,113,709)
POS_MAGNIFIER = (60, 540)              # Bottom-left World Map Search magnifier
POS_MAP_CENTER = (640, 360)            # Exact 50%/50% screen center target node/barbarian after Search
POS_TAB_BARBARIAN = (255, 640)         # Search panel: Barbarians tab
POS_TAB_FOOD = (450, 640)              # Search panel: Cropland / Food tab
POS_TAB_WOOD = (640, 640)              # Search panel: Logging Camp / Wood tab
POS_TAB_STONE = (830, 640)             # Search panel: Stone Deposit tab
POS_TAB_GOLD = (1030, 640)             # Search panel: Gold Deposit tab
POS_QUEST_ICON = (45, 170)             # Left-side Quests / Daily Objectives entry
POS_QUEST_TAB_MAIN = (100, 180)        # Quests modal -> Quests tab
POS_QUEST_TAB_DAILY = (100, 320)       # Quests modal -> Daily Objectives tab
POS_DAILY_CHESTS = [(355, 200), (530, 200), (710, 200), (885, 200), (1050, 200)]
POS_MENU_TOGGLE = (1230, 668)          # Bottom-right expandable menu toggle (1204,646,1257,693)
POS_ALLIANCE_BTN = (970, 630)          # Alliance button inside bottom menu
POS_ALLIANCE_HELP_ENTRY = (941, 406)
POS_ALLIANCE_HELP_ALL = (650, 650)

# Modal X close fallback (center of reference WINDOW_IMG_PATH (1065, 56, 1128, 112))
POS_MODAL_CLOSE_X = (1096, 84)
POS_RATING_LATER_BTN = (639, 575)
POS_COMMANDER_UNLOCK_CONFIRM = (210, 588)  # Bottom-left cyan "确定" on New Commander bio screen
POS_CHAT_COLLAPSE_BTN = (715, 380)      # Right-center '<' pull-tab on left-half Alliance/World chat drawer
POS_RECONNECT_CONFIRM = (637, 482)      # Real 1280x720 center of cyan "确定" button in disconnect modal
ROI_RECONNECT_BTN = (420, 400, 440, 150)
# Governor profile modal (measured from real 1280x720 game viewport)
POS_GOVERNOR_AVATAR = (48, 60)          # Top-left red/gold dragon circular avatar
POS_PROFILE_CLOSE_X = (1182, 58)        # Profile modal X button (wider than POS_MODAL_CLOSE_X)
ROI_PROFILE_TITLE = (440, 40, 400, 70)
ROI_PROFILE_INFO = (420, 120, 740, 260)
# Full-screen subpage (e.g. City Theme / Appearance skin preview) top-left '<' back button
# Measured from real 1280x720 game viewport; button bbox ~59x59 centered at (42, 39)
POS_SUBPAGE_BACK_LEFT = (42, 39)
ROI_SUBPAGE_BACK_BTN = (8, 8, 72, 66)
ROI_APPEARANCE_LEFT = (120, 120, 260, 560)
ROI_APPEARANCE_RIGHT = (860, 100, 320, 220)
# Academy tech tree left-side blue ribbon tabs (measured from real 1280x720 screenshot)
POS_TECH_TAB_ECONOMY = (68, 182)        # Upper blue ribbon: Economy (coin + pie icon)
POS_TECH_TAB_MILITARY = (79, 305)       # Lower blue ribbon: Military (sword + shield icon)
ROI_TOP_BAR_STATE = (120, 0, 440, 95)   # World map "#XXXX X:.. Y:.." vs Home City "青铜时代"
# Canonical city camera viewpoints: view_name -> (x1, y1, x2, y2, duration_ms)
# NOTE: Finger drags UP (y2 < y1) move camera SOUTH (lifts bottom buildings above chat bar).
CITY_CAMERA_SWIPES: dict[str, Optional[tuple[int, int, int, int, int]]] = {
    "center": None,
    "south": (640, 480, 640, 220, 450),   # Expose lower buildings (Archery, Lumber Mill, Quarry)
    "north": (640, 220, 640, 480, 450),   # Expose upper buildings (Academy, behind City Hall)
    "west": (420, 360, 740, 360, 450),    # Expose left side
    "east": (740, 360, 420, 360, 450),    # Expose right side (Stable, Siege Workshop)
}
CITY_SCAN_VIEWS: tuple[str, ...] = ("center", "south", "north", "east")
POS_CITY_DESELECT_SPOTS: tuple[tuple[int, int], ...] = (
    (1120, 560),  # 右下城墙外草地（避开底栏和右侧队列栏）
    (210, 170),   # 左上城墙外草地（避开头像和任务栏）
)
# Proven button fallback positions (used only after confirming the expected panel is open)
POS_FALLBACK_GATHER = (950, 500)
POS_FALLBACK_NEW_TROOPS = (1010, 145)
POS_FALLBACK_MARCH = (960, 620)

# Standard reference ROIs (x, y, w, h) in 1280x720
ROI_HOME_MAP_BTN = (0, 580, 145, 140)
ROI_MODAL_CLOSE_X = (860, 10, 410, 210)
ROI_MENU_CORNER = (1130, 550, 150, 170)
ROI_SEARCH_PANEL = (110, 320, 1060, 380)
ROI_NODE_ACTION = (140, 180, 1080, 500)
ROI_MARCH_QUEUE_BAR = (1100, 80, 180, 340)
ROI_NEW_TROOPS = (700, 70, 560, 380)
ROI_MARCH_BTN = (680, 460, 580, 250)
ROI_MODAL_CENTER = (200, 70, 880, 570)

import sys as _sys

_APP_ROOT = Path(getattr(_sys, "_MEIPASS", Path(__file__).resolve().parent.parent.parent))
DEFAULT_ROK_ASSETS_DIR = _APP_ROOT / "assets" / "rok"


@dataclass
class RoKConfig:
    """User-friendly task configuration for RoKTaskBot."""

    enable_tutorial: bool = False
    enable_gather: bool = True
    gather_resource: str = "cycle"  # "cycle" | "food" | "wood" | "stone" | "gold"
    gather_rounds: int = 3
    gather_level: int = 0  # 0 = auto max (raise to max then step down if needed), 1..7 = explicit start level
    gather_max_march_minutes: float = 3.0  # 0 = unlimited; cancel & retry nearby level if travel time exceeds limit

    enable_barbarians: bool = False
    barbarian_rounds: int = 2

    enable_upgrade: bool = True
    upgrade_attempts: int = 2
    upgrade_building_pos: Optional[tuple[int, int]] = None  # 1280x720 ref coord picked by user (e.g. City Hall)
    upgrade_building_positions: list[tuple[int, int]] = field(default_factory=list)
    upgrade_auto_scan: bool = True

    enable_tech: bool = True
    tech_priority: str = "cycle"  # "economy" | "military" | "cycle"
    tech_academy_pos: Optional[tuple[int, int]] = None  # 1280x720 ref coord of Academy

    enable_train: bool = True
    train_camps: tuple[str, ...] = ("barracks", "archery", "stable", "siege")

    enable_quests: bool = True
    enable_alliance_help: bool = True
    enable_alliance_request: bool = True

    enable_profile_sync: bool = True
    auto_scan_buildings_on_new_profile: bool = True
    require_manual_calibration_on_new_profile: bool = True
    profiles_path: str = "workflows/rok_profiles.json"

    enable_city_collect: bool = True
    enable_tavern_recruit: bool = True
    city_collect_interval_minutes: float = 30.0

    gather_mode: str = "by_type"  # "by_type" (existing search) | "nearby" (zoom/pan & tap closest visible node)
    gather_nearby_max_pans: int = 4  # Max world-map pan steps when searching nearby nodes
    check_builder_hut_before_upgrade: bool = True

    enable_end_of_cycle_recheck: bool = True
    end_of_cycle_recheck_max_passes: int = 1

    max_consecutive_adb_failures: int = 5
    randomize_action_delays: bool = True  # Human-like jitter on action intervals
    randomize_task_order: bool = True  # Shuffle independent tasks within safe dependency stages each cycle

    loop_forever: bool = True
    break_minutes: float = 2.0

    def effective_upgrade_positions(self) -> list[tuple[int, int]]:
        """Return ordered, deduplicated 1280x720 upgrade target positions."""
        out: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        if self.upgrade_building_pos is not None:
            pt = (int(self.upgrade_building_pos[0]), int(self.upgrade_building_pos[1]))
            out.append(pt)
            seen.add(pt)
        for raw in self.upgrade_building_positions:
            pt = (int(raw[0]), int(raw[1]))
            if pt not in seen:
                out.append(pt)
                seen.add(pt)
        return out


@dataclass
class RoKCallbacks:
    """Callbacks for GUI/CLI live status reporting."""

    on_log: Optional[Callable[[str, str], None]] = None
    on_task_change: Optional[Callable[[str], None]] = None
    on_frame: Optional[Callable[[np.ndarray, list[MatchResult]], None]] = None
    on_state_change: Optional[Callable[[str], None]] = None
    on_alert: Optional[Callable[[str, str], None]] = None
    on_calibration_needed: Optional[Callable[[GovernorProfile], bool]] = None


class _BotAborted(Exception):
    pass


class RoKTaskBot:
    """Hybrid template + OCR, resolution-adaptive Rise of Kingdoms task orchestrator."""

    # Central clear box (1280x720 ref) where a building's ribbon AND 3-hex ring stay free of all HUD overlays
    _SAFE_TAP_RECT_1280: tuple[int, int, int, int] = (240, 180, 920, 500)  # (x0, y0, x1, y1)
    _SAFE_CENTER_TARGET_1280: tuple[int, int] = (640, 340)

    # HUD regions masked out (set to 0) when measuring real map translation via ORB
    _CAM_MASK_EXCLUDE_1280: tuple[tuple[int, int, int, int], ...] = (
        (0, 0, 1280, 110),      # top HUD (power, resources, event countdowns)
        (0, 110, 130, 175),     # left quest scroll
        (0, 490, 120, 230),     # bottom-left hammer & map toggle
        (0, 560, 360, 160),     # simple mode + translucent chat bar
        (610, 610, 670, 110),   # bottom nav bar
        (1170, 105, 110, 360),  # right march queue panel
    )

    # Floating idle pill bubbles in Home City
    _IDLE_BUBBLE_PATTERNS: dict[str, str] = {
        "build": r"^(?:建造|Build)$",
        "research": r"^(?:研究|Research)$",
    }

    def __init__(
        self,
        driver: DeviceDriver,
        config: Optional[RoKConfig] = None,
        callbacks: Optional[RoKCallbacks] = None,
        assets_dir: Optional[Path] = None,
    ) -> None:
        self.driver = driver
        self.config = config or RoKConfig()
        self.callbacks = callbacks or RoKCallbacks()
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ROK_ASSETS_DIR

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._gather_cycle_idx = 0
        self._tech_cycle_idx = 0
        self._camp_pos: dict[str, tuple[int, int]] = {}
        self._train_scan_cursor = 0
        self._city_scan_cursor = 0
        self.cycles_completed = 0
        self._ring_anchor: Optional[tuple[int, int]] = None
        self.last_upgraded_count: int = 0
        self.last_trained_count: int = 0
        self._tpl_cache: dict[str, Optional[np.ndarray]] = {}
        self.profile_store = ProfileStore(self.config.profiles_path)
        self.current_profile: Optional[GovernorProfile] = None
        self._last_city_collect_ts: float = 0.0
        self._city_resource_pos: dict[str, tuple[int, int]] = {}
        self._city_collect_scanned_once: bool = False
        self._train_scan_done_once: bool = False
        self._camp_miss_count: dict[str, int] = {}
        self._current_city_view: str = "center"
        self._current_cam_offset: tuple[float, float] = (0.0, 0.0)
        self._current_zoom_steps: int = 0
        self._center_ref_gray: Optional[np.ndarray] = None
        # Camera tracking state relative to canonical default Home City view (1280x720 ref px)
        self._camera_dirty: bool = False
        self._cam_dx: float = 0.0
        self._cam_dy: float = 0.0
        self._canonical_home_frame: Optional[np.ndarray] = None
        self._consecutive_adb_failures: int = 0

    # --- Lifecycle controls ---

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        self._pause_event.clear()
        self._emit_state("paused")
        self._log("WARN", "挂机任务已暂停")

    def resume(self) -> None:
        self._pause_event.set()
        self._emit_state("running")
        self._log("INFO", "挂机任务继续运行")

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def _log(self, level: str, msg: str) -> None:
        if self.callbacks.on_log:
            self.callbacks.on_log(level, msg)

    def _set_task(self, title: str) -> None:
        if self.callbacks.on_task_change:
            self.callbacks.on_task_change(title)

    def _emit_state(self, state: str) -> None:
        if self.callbacks.on_state_change:
            self.callbacks.on_state_change(state)

    def _emit_frame(self, frame: np.ndarray, matches: Optional[list[MatchResult]] = None) -> None:
        if self.callbacks.on_frame:
            self.callbacks.on_frame(frame, matches or [])

    def _check_control(self) -> None:
        if self._stop_event.is_set():
            raise _BotAborted()
        while not self._pause_event.is_set():
            if self._stop_event.is_set():
                raise _BotAborted()
            time.sleep(0.05)

    def _sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        wait = float(seconds)
        if getattr(self.config, "randomize_action_delays", True) and 0.25 <= wait <= 5.0:
            wait = max(0.05, wait * random.uniform(0.92, 1.38))
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            self._check_control()
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    # --- Resolution-scaled primitives ---

    @staticmethod
    def _is_adb_connection_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        if exc.__class__.__name__ == "TimeoutExpired":
            return True
        return any(
            kw in msg
            for kw in (
                "adb",
                "device offline",
                "device not found",
                "unable to connect",
                "connection refused",
                "设备未就绪",
                "截图返回空",
                "closed",
            )
        )

    def _capture(self) -> np.ndarray:
        self._check_control()
        try:
            frame = self.driver.screenshot()
            self._consecutive_adb_failures = 0
            return frame
        except _BotAborted:
            raise
        except Exception as exc:
            if self._is_adb_connection_error(exc):
                self._consecutive_adb_failures += 1
                limit = int(getattr(self.config, "max_consecutive_adb_failures", 5) or 0)
                if limit > 0 and self._consecutive_adb_failures >= limit:
                    self._log(
                        "ERROR",
                        f"连续 {self._consecutive_adb_failures} 次 ADB 连接/截屏失败（模拟器可能已关闭），已自动停止挂机任务以节约系统资源。",
                    )
                    raise _BotAborted(f"ADB consecutive failures ({self._consecutive_adb_failures})") from exc
            raise

    @staticmethod
    def _scale_pt(frame: np.ndarray, x: int, y: int) -> tuple[int, int]:
        h, w = frame.shape[:2]
        return (int(round(x * w / float(REF_W))), int(round(y * h / float(REF_H))))

    @staticmethod
    def _scale_roi(frame: np.ndarray, roi_1280: tuple[int, int, int, int]) -> Rect:
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        return Rect(
            int(round(roi_1280[0] * sx)),
            int(round(roi_1280[1] * sy)),
            max(1, int(round(roi_1280[2] * sx))),
            max(1, int(round(roi_1280[3] * sy))),
        )

    def _tap_ref(self, x: int, y: int, wait_after: float = 0.8, jitter: int = 6) -> tuple[int, int]:
        frame = self._capture()
        tx, ty = self._scale_pt(frame, x, y)
        res = self.driver.tap(tx, ty, jitter=jitter)
        if wait_after > 0:
            self._sleep(wait_after)
        return res

    # --- Template matching (with automatic 1280x720 -> current resolution scaling) ---

    def _load_tpl(self, name: str) -> Optional[np.ndarray]:
        if name in self._tpl_cache:
            return self._tpl_cache[name]
        p = self.assets_dir / name
        if not p.is_file():
            self._tpl_cache[name] = None
            return None
        try:
            img = load_image_unicode(p)
        except Exception:
            img = None
        self._tpl_cache[name] = img
        return img

    def _match_templates(
        self,
        frame: np.ndarray,
        names: Sequence[str],
        threshold: float = 0.74,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        multi_scale: bool = True,
    ) -> Optional[MatchResult]:
        """Match any of the reference 1280x720 templates against `frame`, auto-scaling for resolution."""
        h, w = frame.shape[:2]
        base_scale = min(w / float(REF_W), h / float(REF_H))
        scales = (
            (base_scale * 0.92, base_scale, base_scale * 1.08)
            if multi_scale
            else (base_scale,)
        )
        roi = self._scale_roi(frame, roi_1280) if roi_1280 is not None else None

        best: Optional[MatchResult] = None
        for name in names:
            tpl = self._load_tpl(name)
            if tpl is None:
                continue
            res = find_template(
                frame,
                tpl,
                threshold=threshold,
                roi=roi,
                multi_scale=True,
                scales=scales,
            )
            if res.found and (best is None or res.confidence > best.confidence):
                res.label = name
                best = res
        return best

    # --- Relaxed bilingual OCR helpers ---

    @staticmethod
    def _normalize_ocr_text(text: str) -> str:
        """Remove stray spaces between CJK characters and normalize ASCII whitespace."""
        cleaned = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text.strip())
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    def _ocr_items(
        self,
        frame: np.ndarray,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        min_conf: float = 0.42,
    ) -> list[MatchResult]:
        roi = self._scale_roi(frame, roi_1280) if roi_1280 is not None else None
        return get_ocr_engine().recognize(frame, roi=roi, min_confidence=min_conf)

    @classmethod
    def _find_regex_in_items(
        cls,
        items: list[MatchResult],
        pattern: str,
        exclude_pattern: Optional[str] = None,
    ) -> Optional[MatchResult]:
        best: Optional[MatchResult] = None
        for it in items:
            norm = cls._normalize_ocr_text(it.text)
            if not norm:
                continue
            if exclude_pattern and re.search(exclude_pattern, norm, flags=re.IGNORECASE):
                continue
            if re.search(pattern, norm, flags=re.IGNORECASE):
                if best is None or it.confidence > best.confidence:
                    best = it
        return best

    @classmethod
    def _filter_items_in_roi(
        cls,
        frame: np.ndarray,
        items: list[MatchResult],
        roi_1280: tuple[int, int, int, int],
    ) -> list[MatchResult]:
        roi = cls._scale_roi(frame, roi_1280)
        x1, y1, x2, y2 = roi.x, roi.y, roi.x + roi.w, roi.y + roi.h
        out: list[MatchResult] = []
        for it in items:
            if it.center is not None and x1 <= it.center[0] <= x2 and y1 <= it.center[1] <= y2:
                out.append(it)
        return out

    def _find_and_tap_button(
        self,
        ocr_pattern: Optional[str] = None,
        templates: Sequence[str] = (),
        tpl_threshold: float = 0.74,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        exclude_pattern: Optional[str] = None,
        timeout: float = 3.0,
        wait_after: float = 0.9,
        label: str = "",
        fallback_pos: Optional[tuple[int, int]] = None,
    ) -> Optional[MatchResult]:
        """Hybrid button locator: tries OpenCV template match AND relaxed OCR, with optional fallback."""
        deadline = time.monotonic() + max(0.0, timeout)
        checked_modal_safety = False
        last_ocr_texts: list[str] = []

        while True:
            frame = self._capture()

            # 1. Fast template check first (handles stylized fonts & language-independent icons)
            if templates:
                tpl_hit = self._match_templates(
                    frame, templates, threshold=tpl_threshold, roi_1280=roi_1280
                )
                if tpl_hit is not None and tpl_hit.center is not None:
                    self._emit_frame(frame, [tpl_hit])
                    tx, ty = self.driver.tap(tpl_hit.center[0], tpl_hit.center[1], jitter=4)
                    self._log(
                        "SUCCESS",
                        f"模板命中并点击【{label or tpl_hit.label}】({tx}, {ty}, 置信度={tpl_hit.confidence:.2f})",
                    )
                    self._sleep(wait_after)
                    return tpl_hit

            # 2. Relaxed bilingual OCR check
            if ocr_pattern:
                items = self._ocr_items(frame, roi_1280=roi_1280)
                last_ocr_texts = [self._normalize_ocr_text(it.text) for it in items if it.text.strip()]
                self._check_safety_guards(frame, items)
                hit = self._find_regex_in_items(items, ocr_pattern, exclude_pattern=exclude_pattern)
                if hit is not None and hit.center is not None:
                    self._emit_frame(frame, [hit])
                    tx, ty = self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                    self._log("SUCCESS", f"OCR识别并点击【{label or hit.text}】({tx}, {ty})")
                    self._sleep(wait_after)
                    return hit

            # Check modal center safety once on first miss when searching a narrow ROI
            if roi_1280 is not None and not checked_modal_safety:
                checked_modal_safety = True
                self._check_safety_guards(frame, items=None)

            if time.monotonic() >= deadline:
                if fallback_pos is not None:
                    tx, ty = self._scale_pt(frame, *fallback_pos)
                    self.driver.tap(tx, ty, jitter=4)
                    self._log(
                        "WARN",
                        f"【{label or '按钮'}】未直接识别到，已使用兜底坐标 ({tx}, {ty}) 点击"
                        + (f"（区域文字: {', '.join(last_ocr_texts[:6])}）" if last_ocr_texts else ""),
                    )
                    self._sleep(wait_after)
                    return MatchResult(
                        found=True,
                        rect=Rect(tx - 10, ty - 10, 20, 20),
                        confidence=0.5,
                        label=f"fallback:{label}",
                    )
                self._emit_frame(frame, [])
                if last_ocr_texts:
                    self._log(
                        "INFO",
                        f"未命中【{label or ocr_pattern}】，当前区域识别到文字: {', '.join(last_ocr_texts[:8])}",
                    )
                return None

            self._sleep(0.35)

    def _find_and_tap_text(
        self,
        pattern: str,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        timeout: float = 3.0,
        wait_after: float = 0.9,
        label: str = "",
    ) -> Optional[MatchResult]:
        """Backwards-compatible wrapper for OCR-only button taps."""
        return self._find_and_tap_button(
            ocr_pattern=pattern,
            roi_1280=roi_1280,
            timeout=timeout,
            wait_after=wait_after,
            label=label,
        )

    # --- GuiDetector-style Core State Recognition (HOME / MAP / WINDOW / VERIFICATION) ---

    @staticmethod
    def _is_patch_dimmed(frame: np.ndarray, rect: Rect, min_mean_v: float = 110.0) -> bool:
        """True if a matched UI patch is darkened behind a modal overlay (e.g. mean V ~25.5 vs active >130)."""
        import cv2

        if frame is None or frame.ndim != 3:
            return False
        h, w = frame.shape[:2]
        x0, y0 = max(0, rect.x), max(0, rect.y)
        x1, y1 = min(w, rect.x + rect.w), min(h, rect.y + rect.h)
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 2].mean()) < min_mean_v

    def detect_gui_state(self, frame: np.ndarray) -> tuple[str, Optional[MatchResult]]:
        """Identify RoK screen state using language-independent MIT core icon templates."""
        # 1. Verification check (strictly for pause & alert — never bypass!)
        ver_hit = self._match_templates(
            frame,
            (
                "verification_verify_title.png",
                "verification_verify_button.png",
                "verification_chest.png",
                "verification_chest_button.png",
            ),
            threshold=0.78,
            roi_1280=ROI_MODAL_CENTER,
        )
        if ver_hit is not None:
            return "VERIFICATION", ver_hit

        # 2. Bottom-left circular blue toggle:
        #    - Map/globe icon (map_button_0.png) => currently in HOME City
        #    - Castle icon (home_button_0.png)   => currently on World MAP
        home_hit = self._match_templates(
            frame, ("map_button_0.png", "map_button.png"), threshold=0.74, roi_1280=ROI_HOME_MAP_BTN
        )
        map_hit = self._match_templates(
            frame, ("home_button_0.png", "home_button.png"), threshold=0.74, roi_1280=ROI_HOME_MAP_BTN
        )

        # 3. Modal close 'X' button (ignore dimmed background 'X' behind foreground dialogs!)
        win_hit = self._match_templates(
            frame, ("window.png",), threshold=0.72, roi_1280=ROI_MODAL_CLOSE_X
        )
        if win_hit is not None and self._is_patch_dimmed(frame, win_hit.rect, min_mean_v=110.0):
            win_hit = None
        if win_hit is not None:
            return "WINDOW", win_hit

        if home_hit is not None and map_hit is not None:
            return ("HOME", home_hit) if home_hit.confidence >= map_hit.confidence else ("MAP", map_hit)
        if home_hit is not None:
            return "HOME", home_hit
        if map_hit is not None:
            return "MAP", map_hit

        # 4. Top-bar text fallback if bottom-left icon is occluded by notification badge
        top_items = self._ocr_items(frame, roi_1280=ROI_TOP_BAR_STATE, min_conf=0.35)
        if self._find_regex_in_items(top_items, r"X\s*:\s*\d+|Y\s*:\s*\d+|#\d+"):
            return "MAP", None
        if self._find_regex_in_items(top_items, r"(?:石器|青铜|铁器|黑铁|封建|城堡|工业|时代|Age)"):
            return "HOME", None

        return "UNKNOWN", None

    # --- Always-on safety guards ---

    def _trigger_verification_pause(self, frame: np.ndarray, hit: MatchResult) -> None:
        self._emit_frame(frame, [hit])
        msg = "检测到游戏人机验证弹窗，已立即暂停挂机，请手动完成验证后再点击【继续】。"
        self._log("WARN", msg)
        if self.callbacks.on_alert:
            self.callbacks.on_alert("人机验证提醒", msg)
        self.pause()
        self._check_control()

    def _check_safety_guards(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None) -> bool:
        """Pause and alert human on verification popups; cancel exit-game prompts; reconnect network.

        Returns True when a foreground safety/reconnect dialog was handled.
        """
        # 1a. Fast template check for verification dialog
        ver_tpl = self._match_templates(
            frame,
            ("verification_verify_title.png", "verification_verify_button.png", "verification_chest.png"),
            threshold=0.78,
            roi_1280=ROI_MODAL_CENTER,
        )
        if ver_tpl is not None:
            self._trigger_verification_pause(frame, ver_tpl)
            return True

        ocr_list = items if items is not None else self._ocr_items(frame, roi_1280=ROI_MODAL_CENTER)

        # 1b. OCR check for Human Verification / CAPTCHA -> PAUSE AND ALERT HUMAN (never bypass!)
        verify_hit = self._find_regex_in_items(ocr_list, r"验证|Verification|\bVerify\b")
        if verify_hit is not None:
            self._trigger_verification_pause(frame, verify_hit)
            return True

        # 2. Accidental Exit Game prompt -> click Cancel
        exit_hit = self._find_regex_in_items(ocr_list, r"退出游戏|Quit\s*Game|Exit\s*Game")
        if exit_hit is not None:
            cancel_hit = self._find_regex_in_items(ocr_list, r"取消|\bCancel\b")
            if cancel_hit is not None and cancel_hit.center is not None:
                self.driver.tap(cancel_hit.center[0], cancel_hit.center[1], jitter=3)
                self._log("WARN", "检测到退出游戏弹窗，已自动点击【取消】。")
                self._sleep(0.6)
                return True

        # 3. Network disconnect/reconnect dialog -> click the cyan "确定/OK/Reconnect" button (NOT body text!)
        disc_hit = self._find_regex_in_items(
            ocr_list,
            r"网络已断开|连接已断开|网络不稳定|重新连接|Network\s*Disconnected|Connection\s*Lost|\bReconnect\b",
        )
        if disc_hit is not None:
            btn_hit: Optional[MatchResult] = None
            # 3a) Prefer OCR button text inside the lower button zone (avoiding body sentence & "联系我们")
            lower_items = [
                it for it in ocr_list
                if it.center is not None
                and self._scale_pt(frame, 420, 400)[1] <= it.center[1] <= self._scale_pt(frame, 860, 560)[1]
            ]
            btn_hit = self._find_regex_in_items(
                lower_items,
                r"^(?:确定|确认|重试|重连|重新连接|OK|Confirm|Retry|Reconnect)$",
            )
            # 3b) Fallback: bright cyan action button in ROI_RECONNECT_BTN
            if btn_hit is None:
                btn_hit = self._find_cyan_action_button(
                    frame, roi_1280=ROI_RECONNECT_BTN, label="断线重连确定按钮"
                )
            # 3c) Final fallback: measured 1280x720 center (637, 482)
            if btn_hit is not None and btn_hit.center is not None:
                tx, ty = btn_hit.center
                self.driver.tap(tx, ty, jitter=4)
                self._log("WARN", f"检测到断线重连弹窗，已点击【确定】按钮 ({tx}, {ty})。")
            else:
                tx, ty = self._tap_ref(*POS_RECONNECT_CONFIRM, wait_after=0.0)
                self._log("WARN", f"检测到断线重连弹窗，已按兜底坐标点击【确定】({tx}, {ty})。")
            self._sleep(2.5)
            return True

        # 4. 5-star rating / review prompt ("执政官，快来把您在游戏中的精彩历程分享给大家吧！" -> tap "稍后再说")
        later_btn = self._find_regex_in_items(ocr_list, r"稍后再说|稍後再說|以后再说|Later|Not\s*Now")
        rating_hint = self._find_regex_in_items(
            ocr_list, r"精彩历程|分享给大家|好评|吐槽|Rate\s*Us|Review"
        )
        if later_btn is not None and later_btn.center is not None and rating_hint is not None:
            lx, ly = later_btn.center
            self._log("INFO", f"[弹窗处理] 检测到五星好评引导弹窗，点击【稍后再说】({lx}, {ly})。")
            self.driver.tap(lx, ly, jitter=3)
            self._sleep(1.0)
            return True
        if rating_hint is not None and self._find_regex_in_items(ocr_list, r"精彩历程|分享给大家") is not None:
            self._log("INFO", f"[弹窗处理] 检测到五星好评引导弹窗，使用兜底坐标点击【稍后再说】{POS_RATING_LATER_BTN}。")
            self._tap_ref(*POS_RATING_LATER_BTN, wait_after=1.0, jitter=3)
            return True

        # 5. Accidental left-half Alliance/World Chat drawer -> tap right-center '<' pull-tab
        if self._is_chat_drawer_open(frame, ocr_list):
            tx, ty = self._tap_ref(*POS_CHAT_COLLAPSE_BTN, wait_after=0.7, jitter=3)
            self._log(
                "INFO",
                f"[弹窗处理] 检测到聊天界面展开，已点击右侧中间 [<] 关闭 ({tx}, {ty})。",
            )
            return True

        # 6. Full-screen Commander unlock/bio screen ("其他文明" / "历史" + bottom-left cyan "确定")
        if self._dismiss_commander_unlock_popup(frame, ocr_list):
            return True

        return False

    def _dismiss_commander_unlock_popup(
        self, frame: np.ndarray, items: Optional[list[MatchResult]] = None
    ) -> bool:
        """Detect & close full-screen New Commander bio screen via its bottom-left cyan '确定' button."""
        if frame is None or frame.ndim != 3:
            return False
        h, w = frame.shape[:2]
        left_items = self._filter_items_in_roi(frame, items or [], roi_1280=(20, 60, 600, 620))
        if not left_items:
            left_items = self._ocr_items(frame, roi_1280=(20, 60, 600, 620), min_conf=0.35)
        bio_cue = self._find_regex_in_items(
            left_items, r"其他文明|浴火战矛|历史|History|Other\s+Civilization"
        )
        if bio_cue is None:
            return False
        btn_items = self._filter_items_in_roi(frame, left_items, roi_1280=(40, 480, 420, 200))
        confirm_btn = self._find_regex_in_items(btn_items, r"^(?:确定|確定|确认|確認|OK|Confirm)$")
        if confirm_btn is not None and confirm_btn.center is not None:
            cx, cy = confirm_btn.center
            self._emit_frame(frame, [confirm_btn])
            self.driver.tap(cx, cy, jitter=3)
            self._log("INFO", f"[弹窗处理] 检测到统帅解锁/介绍页面，已点击左下角【确定】({cx}, {cy})。")
            self._sleep(0.9)
            return True
        cyan_btn = self._find_cyan_action_button(
            frame, roi_1280=(60, 510, 320, 140), label="统帅页面确定按钮"
        )
        if cyan_btn is not None and cyan_btn.center is not None:
            cx, cy = cyan_btn.center
            self._emit_frame(frame, [cyan_btn])
            self.driver.tap(cx, cy, jitter=3)
            self._log("INFO", f"[弹窗处理] 检测到统帅解锁/介绍页面，已点击左下角青色【确定】按钮 ({cx}, {cy})。")
            self._sleep(0.9)
            return True
        # Require explicit bottom-left button text when color probe didn't match so we never blind-tap city
        if self._find_regex_in_items(btn_items, r"确定|確定|OK|Confirm") is not None:
            tx, ty = self._tap_ref(*POS_COMMANDER_UNLOCK_CONFIRM, wait_after=0.9, jitter=3)
            self._log("INFO", f"[弹窗处理] 检测到统帅解锁/介绍页面，已点击兜底【确定】坐标 ({tx}, {ty})。")
            return True
        return False

    def _is_chat_drawer_open(
        self, frame: np.ndarray, items: Optional[list[MatchResult]] = None
    ) -> bool:
        """Detect the left-half Alliance/World Chat drawer (beige body + right-center '<' tab)."""
        if items:
            if (
                self._find_regex_in_items(
                    items,
                    r"加入了群聊|离开了群聊|今日收购价|【联盟】|\[\s*联盟\s*\]|\[王国\]|joined\s+the\s+chat|left\s+the\s+chat",
                )
                is not None
            ):
                return True
        if frame is None or frame.ndim != 3:
            return False
        import cv2

        body_roi = self._scale_roi(frame, (140, 150, 480, 460))
        tab_roi = self._scale_roi(frame, (690, 340, 50, 80))
        body = frame[body_roi.y : body_roi.y + body_roi.h, body_roi.x : body_roi.x + body_roi.w]
        tab = frame[tab_roi.y : tab_roi.y + tab_roi.h, tab_roi.x : tab_roi.x + tab_roi.w]
        if body.size == 0 or tab.size == 0:
            return False
        body_hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        tab_hsv = cv2.cvtColor(tab, cv2.COLOR_BGR2HSV)
        body_beige = float(cv2.inRange(body_hsv, (12, 18, 165), (35, 95, 240)).mean()) / 255.0
        tab_tan = float(cv2.inRange(tab_hsv, (12, 35, 110), (35, 130, 200)).mean()) / 255.0
        return body_beige >= 0.55 and tab_tan >= 0.30

    def _has_gray_back_button_top_left(self, frame: np.ndarray) -> bool:
        """True when top-left has the gray square '<' back button (not the red/gold avatar)."""
        import cv2

        if frame is None or frame.ndim != 3:
            return False
        roi = self._scale_roi(frame, ROI_SUBPAGE_BACK_BTN)
        crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Gray button: low saturation (S <= 45) & mid-high brightness (110 <= V <= 225)
        gray_ratio = float(cv2.inRange(hsv, (0, 0, 110), (180, 45, 225)).mean()) / 255.0
        # Red avatar guard: must not contain significant high-sat red pixels
        red1 = cv2.inRange(hsv, (0, 130, 120), (12, 255, 255))
        red2 = cv2.inRange(hsv, (168, 130, 120), (180, 255, 255))
        red_ratio = float(cv2.bitwise_or(red1, red2).mean()) / 255.0
        return gray_ratio >= 0.45 and red_ratio < 0.05

    def _is_appearance_subpage_open(self, frame: np.ndarray) -> bool:
        """Detect City Theme / Appearance preview page that uses top-left '<' instead of 'X'."""
        left_items = self._ocr_items(frame, roi_1280=ROI_APPEARANCE_LEFT, min_conf=0.3)
        if self._find_regex_in_items(left_items, r"外观商城|使用中|筛选|City\s*Theme|Appearance|Skins?") is not None:
            return True
        right_items = self._ocr_items(frame, roi_1280=ROI_APPEARANCE_RIGHT, min_conf=0.3)
        if self._find_regex_in_items(right_items, r"特殊属性|默认|Special\s*Buff") is not None:
            return True
        return False

    def _dismiss_popups_safely(self, max_taps: int = 3) -> None:
        """Close open modals cleanly using detected X button (never blindly tapping top-right shop/events)."""
        for _ in range(max_taps):
            frame = self._capture()
            state, hit = self.detect_gui_state(frame)
            if state == "VERIFICATION" and hit is not None:
                self._trigger_verification_pause(frame, hit)
                continue
            if state in ("HOME", "MAP"):
                # Cleanly on main City or World Map HUD — nothing to close!
                break

            # Fast color-only check for left-half chat drawer (no OCR needed)
            if self._is_chat_drawer_open(frame):
                tx, ty = self._tap_ref(*POS_CHAT_COLLAPSE_BTN, wait_after=0.7, jitter=3)
                self._log(
                    "INFO",
                    f"[弹窗处理] 检测到聊天界面展开，已点击右侧中间 [<] 关闭 ({tx}, {ty})。",
                )
                continue

            # Always check foreground safety/reconnect dialogs BEFORE tapping any 'X'
            if state == "UNKNOWN":
                if self._dismiss_commander_unlock_popup(frame):
                    continue
                items = self._ocr_items(frame, roi_1280=ROI_MODAL_CENTER)
                if self._check_safety_guards(frame, items):
                    continue
            else:
                items = None

            if state == "WINDOW" and hit is not None and hit.center is not None:
                self._emit_frame(frame, [hit])
                self.driver.tap(hit.center[0], hit.center[1], jitter=3)
                self._log("INFO", f"检测到弹窗关闭按钮 [X]，已点击关闭 ({hit.center[0]}, {hit.center[1]})。")
                self._sleep(0.6)
                continue

            # Full-screen subpages (e.g. City Appearance / Skin preview) have a top-left '<' back button and no 'X'
            if self._is_appearance_subpage_open(frame) or self._has_gray_back_button_top_left(frame):
                self._tap_ref(*POS_SUBPAGE_BACK_LEFT, wait_after=0.7)
                self._log("INFO", f"检测到子页面左上角返回键 [<]，已点击返回 {POS_SUBPAGE_BACK_LEFT}。")
                continue

            # Unknown state: inspect modal OCR before touching anything
            if items is None:
                items = self._ocr_items(frame, roi_1280=ROI_MODAL_CENTER)
                self._check_safety_guards(frame, items)
            close_btn = self._find_regex_in_items(items, r"取消|关闭|\bCancel\b|\bClose\b")
            if close_btn is not None and close_btn.center is not None:
                self.driver.tap(close_btn.center[0], close_btn.center[1], jitter=3)
                self._sleep(0.6)
                continue

            # If a known game modal is visibly open but X icon changed in a newer patch, tap standard X pos
            if self._find_regex_in_items(
                items,
                r"升级|搜索|队列|任务|联盟|帮助|每日|Quests?|Daily|Alliance|Help|Upgrade|Search|Troops|Queue",
            ):
                self._tap_ref(*POS_MODAL_CLOSE_X, wait_after=0.6)
                continue
            break

    def _has_open_building_ring(self, frame: np.ndarray) -> bool:
        """True if a building's bottom hexagon ring (Info/Upgrade/Collect/Train) is currently visible."""
        return len(self._find_pale_blue_hexes(frame)) > 0

    def _deselect_building(self, max_attempts: int = 2) -> bool:
        """Cleanly close any open building selection ring (or popup) so next tap never hits old hex buttons.

        NOTE: _dismiss_popups_safely() treats an open ring as HOME and does nothing — this method
        explicitly taps empty grass outside the playfield until no pale-blue hexagons remain.
        Returns True when the screen is confirmed clean.
        """
        for idx in range(max(1, max_attempts)):
            frame = self._capture()
            state, _hit = self.detect_gui_state(frame)
            if state != "HOME":
                self._dismiss_popups_safely(2)
                frame = self._capture()
            if not self._has_open_building_ring(frame):
                return True
            sx, sy = POS_CITY_DESELECT_SPOTS[idx % len(POS_CITY_DESELECT_SPOTS)]
            self._tap_ref(sx, sy, wait_after=0.35, jitter=8)
            after = self._capture()
            if not self._has_open_building_ring(after):
                return True
        # Final check: clear any popup that might have opened accidentally
        self._dismiss_popups_safely(1)
        return not self._has_open_building_ring(self._capture())

    def _is_search_panel_open(self, frame: np.ndarray) -> bool:
        if self._match_templates(
            frame,
            ("resource_search_button.png", "decreasing_button.png", "increasing_button.png"),
            threshold=0.70,
            roi_1280=ROI_SEARCH_PANEL,
        ) is not None:
            return True
        items = self._ocr_items(frame, roi_1280=ROI_SEARCH_PANEL)
        self._check_safety_guards(frame, items)
        return (
            self._find_regex_in_items(
                items,
                r"(?:搜索|\bSearch\b|野蛮人|Barbarian|农田|Cropland|伐木|Logging|采石|Stone|金矿|Gold)",
                exclude_pattern=r"Player|玩家",
            )
            is not None
        )

    def _ensure_home_city(self) -> bool:
        """Reliably return to Home City using GuiDetector HOME/MAP/WINDOW detection."""
        for _ in range(4):
            frame = self._capture()
            state, hit = self.detect_gui_state(frame)
            if state == "VERIFICATION" and hit is not None:
                self._trigger_verification_pause(frame, hit)
                continue
            if state == "HOME":
                return True
            if state == "WINDOW" and hit is not None and hit.center is not None:
                self.driver.tap(hit.center[0], hit.center[1], jitter=3)
                self._sleep(0.6)
                continue
            if state == "MAP":
                self._log("INFO", "检测到当前在野外大地图，正在返回主城...")
                if hit is not None and hit.center is not None:
                    self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                    self._sleep(2.0)
                else:
                    self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
                continue

            # Fallback when icon template didn't match (e.g. heavily customized UI)
            self._dismiss_popups_safely(1)
            frame2 = self._capture()
            top_items = self._ocr_items(frame2, roi_1280=(120, 0, 440, 95))
            if self._find_regex_in_items(top_items, r"X\s*:\s*\d+|Y\s*:\s*\d+|#\d+"):
                self._log("INFO", "顶部检测到野外坐标，正在点击左下角返回主城...")
                self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
                return True
            return False
        return False

    def _ensure_world_map(self) -> bool:
        """Reliably switch to the World Map HUD without opening the Search panel yet."""
        for _ in range(4):
            frame = self._capture()
            if self._is_search_panel_open(frame):
                return True
            state, hit = self.detect_gui_state(frame)
            if state == "VERIFICATION" and hit is not None:
                self._trigger_verification_pause(frame, hit)
                continue
            if state == "WINDOW" and hit is not None and hit.center is not None:
                self.driver.tap(hit.center[0], hit.center[1], jitter=3)
                self._sleep(0.6)
                continue
            if state == "MAP":
                return True
            if state == "HOME":
                self._log("INFO", "检测到当前在主城，正在切换至野外大地图...")
                if hit is not None and hit.center is not None:
                    self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                    self._sleep(2.0)
                else:
                    self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
                continue
            self._dismiss_popups_safely(1)
            frame2 = self._capture()
            top_items = self._ocr_items(frame2, roi_1280=ROI_TOP_BAR_STATE, min_conf=0.35)
            if self._find_regex_in_items(top_items, r"X\s*:\s*\d+|Y\s*:\s*\d+|#\d+"):
                return True
            if self._find_regex_in_items(top_items, r"(?:石器|青铜|铁器|黑铁|封建|城堡|工业|时代|Age)"):
                self._log("INFO", "顶部检测到主城时代名，正在点击左下角切换至野外大地图...")
                self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
                continue
            return False
        return False

    def _ensure_world_map_search_open(self) -> bool:
        """Ensure we are on World Map and open the Search panel cleanly."""
        for _ in range(4):
            frame = self._capture()
            if self._is_search_panel_open(frame):
                return True

            state, hit = self.detect_gui_state(frame)
            if state == "VERIFICATION" and hit is not None:
                self._trigger_verification_pause(frame, hit)
                continue
            if state == "WINDOW" and hit is not None and hit.center is not None:
                self.driver.tap(hit.center[0], hit.center[1], jitter=3)
                self._sleep(0.6)
                continue
            if state == "HOME":
                self._log("INFO", "检测到当前在主城，正在切换至野外大地图...")
                if hit is not None and hit.center is not None:
                    self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                    self._sleep(2.0)
                else:
                    self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
                continue
            if state == "MAP":
                self._tap_ref(*POS_MAGNIFIER, wait_after=1.0)
                if self._is_search_panel_open(self._capture()):
                    return True
                continue

            # UNKNOWN state fallback: close stray modal, try magnifier, if not open toggle map and retry
            self._dismiss_popups_safely(1)
            self._tap_ref(*POS_MAGNIFIER, wait_after=0.9)
            if self._is_search_panel_open(self._capture()):
                return True
            self._log("INFO", "未检测到搜索面板，尝试切换主城/野外大地图后重试...")
            self._dismiss_popups_safely(1)
            self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
            self._tap_ref(*POS_MAGNIFIER, wait_after=1.0)
            return self._is_search_panel_open(self._capture())
        return False

    def _ensure_bottom_menu_open(self) -> None:
        """Open bottom-right menu ONLY if it is currently collapsed (uses menu_opened.png)."""
        frame = self._capture()
        if self._match_templates(frame, ("menu_opened.png",), threshold=0.74, roi_1280=ROI_MENU_CORNER) is not None:
            return
        # Secondary OCR check in case menu icons show labels
        bottom_items = self._ocr_items(frame, roi_1280=(700, 560, 560, 160))
        if self._find_regex_in_items(bottom_items, r"联盟|\bAlliance\b"):
            return

        menu_btn = self._match_templates(
            frame, ("menu_button.png",), threshold=0.72, roi_1280=ROI_MENU_CORNER
        )
        if menu_btn is not None and menu_btn.center is not None:
            self.driver.tap(menu_btn.center[0], menu_btn.center[1], jitter=4)
            self._sleep(0.8)
        else:
            self._tap_ref(*POS_MENU_TOGGLE, wait_after=0.8)

    def _find_search_pm_buttons_hsv(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = ROI_SEARCH_PANEL
    ) -> tuple[Optional[MatchResult], Optional[MatchResult]]:
        """Detect the cyan square '-' (left) and '+' (right) pair on the Search panel via HSV.

        Measured at 1280x720: each button is ~27x27 px, horizontally aligned ~70px above '搜索',
        with ~280px horizontal spacing between '-' and '+'.
        Returns (dec_hit, inc_hit).
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return None, None
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        roi = self._scale_roi(frame, roi_1280)
        rx, ry, rw, rh = roi.x, roi.y, roi.w, roi.h
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return None, None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (92, 155, 175), (112, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        squares: list[tuple[int, int, int, int, int, int]] = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if not (20 * sx <= bw <= 52 * sx and 20 * sy <= bh <= 52 * sy):
                continue
            aspect = bw / float(max(1, bh))
            if not (0.72 <= aspect <= 1.38):
                continue
            # Solid filled square check (reject thin line fragments)
            if cv2.contourArea(c) / float(max(1, bw * bh)) < 0.65:
                continue
            ax, ay = rx + x, ry + y
            squares.append((ax, ay, bw, bh, ax + bw // 2, ay + bh // 2))

        if len(squares) < 2:
            return None, None

        # Find best horizontally aligned pair with expected ~280px spacing
        best_pair: Optional[tuple[tuple, tuple]] = None
        best_err = 1e9
        for i in range(len(squares)):
            for j in range(i + 1, len(squares)):
                a, b = squares[i], squares[j]
                if a[4] > b[4]:
                    a, b = b, a
                dy = abs(a[5] - b[5])
                dx = b[4] - a[4]
                if dy > 16 * sy or not (190 * sx <= dx <= 360 * sx):
                    continue
                err = abs(dx - 280 * sx) + dy * 4
                if err < best_err:
                    best_err = err
                    best_pair = (a, b)

        if best_pair is None:
            return None, None

        dec_box, inc_box = best_pair
        dec_hit = MatchResult(
            found=True,
            rect=Rect(dec_box[0], dec_box[1], dec_box[2], dec_box[3]),
            confidence=0.95,
            label="hsv:dec",
        )
        inc_hit = MatchResult(
            found=True,
            rect=Rect(inc_box[0], inc_box[1], inc_box[2], inc_box[3]),
            confidence=0.95,
            label="hsv:inc",
        )
        return dec_hit, inc_hit

    def _match_search_pm_button(
        self, frame: np.ndarray, kind: str, roi_1280: tuple[int, int, int, int]
    ) -> Optional[MatchResult]:
        """Match '+' ('inc') or '-' ('dec') on the Search panel and strictly disambiguate them.

        Prefers HSV cyan-square pair detection (robust across client updates/anti-aliasing),
        falling back to template matching with opposite-template disambiguation.
        """
        dec_hsv, inc_hsv = self._find_search_pm_buttons_hsv(frame, roi_1280=roi_1280)
        hsv_hit = inc_hsv if kind == "inc" else dec_hsv
        if hsv_hit is not None:
            return hsv_hit

        tpl = "increasing_button.png" if kind == "inc" else "decreasing_button.png"
        opp = "decreasing_button.png" if kind == "inc" else "increasing_button.png"
        hit = self._match_templates(frame, (tpl,), threshold=0.78, roi_1280=roi_1280)
        if hit is None or hit.center is None:
            return None
        h, w = frame.shape[:2]
        pad = max(6, int(round(8 * w / float(REF_W))))
        x0 = max(0, hit.rect.x - pad)
        y0 = max(0, hit.rect.y - pad)
        x1 = min(w, hit.rect.x + hit.rect.w + pad)
        y1 = min(h, hit.rect.y + hit.rect.h + pad)
        local_roi_1280 = (
            int(x0 * REF_W / float(w)),
            int(y0 * REF_H / float(h)),
            max(1, int((x1 - x0) * REF_W / float(w))),
            max(1, int((y1 - y0) * REF_H / float(h))),
        )
        opp_hit = self._match_templates(frame, (opp,), threshold=0.55, roi_1280=local_roi_1280)
        if opp_hit is not None and opp_hit.confidence >= hit.confidence - 0.05:
            return None
        return hit

    def _step_down_search_level(
        self,
        frame: np.ndarray,
        last_search_hit: Optional[MatchResult],
        tab_pos: tuple[int, int],
    ) -> None:
        """Tap the level minus (-) button using HSV/template detection with measured fallback."""
        dec_hit = self._match_search_pm_button(frame, "dec", roi_1280=ROI_SEARCH_PANEL)
        if dec_hit is not None and dec_hit.center is not None:
            self._emit_frame(frame, [dec_hit])
            self.driver.tap(dec_hit.center[0], dec_hit.center[1], jitter=3)
            self._sleep(0.45)
            return
        if last_search_hit is not None and last_search_hit.center is not None:
            h, w = frame.shape[:2]
            dx = int(round(140 * w / float(REF_W)))
            dy = int(round(70 * h / float(REF_H)))
            self.driver.tap(max(10, last_search_hit.center[0] - dx), max(10, last_search_hit.center[1] - dy), jitter=2)
            self._sleep(0.45)
            return
        self._tap_ref(tab_pos[0] - 140, 417, wait_after=0.45)

    def _read_search_panel_level(
        self, frame: np.ndarray, tab_pos: tuple[int, int]
    ) -> Optional[int]:
        """Read the currently selected resource node level (1..9) on the World Map Search panel."""
        col_x = max(80, min(REF_W - 440, tab_pos[0] - 210))
        for roi in ((col_x, 300, 420, 170), (col_x, 240, 420, 340), (110, 240, 1060, 340)):
            items = self._ocr_items(frame, roi_1280=roi, min_conf=0.25)
            for it in items:
                norm = self._normalize_ocr_text(it.text)
                m = re.search(r"(?:Lv\.?|Level|等级|等級)[:：.\s-]*(\d+)", norm, flags=re.IGNORECASE)
                if not m:
                    m = re.search(r"(?<!\d)(\d+)\s*[级級]", norm)
                if m:
                    lv = int(m.group(1))
                    if 1 <= lv <= 9:
                        return lv
        return None

    def _set_gather_search_level(
        self, target_level: int, tab_pos: tuple[int, int]
    ) -> Optional[int]:
        """Adjust the World Map Search panel resource level BEFORE tapping Search.

        - `target_level <= 0`: Auto-Max mode — raises level via `+` (`increasing_button.png`) until maxed
          so inner-zone players never stay stuck searching distant Lv.1 nodes.
        - `1 <= target_level <= 8`: Sets the slider to the exact requested starting level via OCR-guided
          or template-guided `+`/`-` taps.
        Returns the last observed level if known, else None.
        """
        col_x = max(80, min(REF_W - 480, tab_pos[0] - 240))
        roi_col = (col_x, 280, 480, 330)

        def _match_btn(tpl_name: str, f: np.ndarray) -> Optional[MatchResult]:
            kind = "inc" if "increasing" in tpl_name else "dec"
            return self._match_search_pm_button(f, kind, roi_1280=roi_col) or self._match_search_pm_button(
                f, kind, roi_1280=ROI_SEARCH_PANEL
            )

        def _find_search_anchor(f: np.ndarray) -> Optional[MatchResult]:
            hit = self._match_templates(
                f, ("resource_search_button.png",), threshold=0.70, roi_1280=ROI_SEARCH_PANEL
            )
            if hit is not None:
                return hit
            items = self._ocr_items(f, roi_1280=ROI_SEARCH_PANEL, min_conf=0.38)
            return self._find_regex_in_items(
                items, r"(?:搜索|\bSearch\b)", exclude_pattern=r"Player|玩家|Alliance|联盟"
            )

        def _fallback_pt(kind: str, f: np.ndarray, opp_hit: Optional[MatchResult]) -> Optional[tuple[int, int]]:
            h, w = f.shape[:2]
            if opp_hit is not None and opp_hit.center is not None:
                dx = int(round(280 * w / float(REF_W)))
                nx = opp_hit.center[0] + dx if kind == "inc" else opp_hit.center[0] - dx
                return (max(10, min(w - 10, nx)), opp_hit.center[1])
            s_hit = _find_search_anchor(f)
            if s_hit is not None and s_hit.center is not None:
                dx = int(round(140 * w / float(REF_W)))
                dy = int(round(70 * h / float(REF_H)))
                nx = s_hit.center[0] + dx if kind == "inc" else s_hit.center[0] - dx
                ny = s_hit.center[1] - dy
                return (max(10, min(w - 10, nx)), max(10, ny))
            return None

        frame = self._capture()
        cur_lv = self._read_search_panel_level(frame, tab_pos)
        inc_hit = _match_btn("increasing_button.png", frame)
        dec_hit = _match_btn("decreasing_button.png", frame)

        # Case 1: Auto-Max (target_level <= 0) — tap '+' until maxed out
        if target_level <= 0:
            if inc_hit is None and dec_hit is not None and (cur_lv is None or cur_lv >= 5):
                self._log(
                    "INFO",
                    f"[野外采集] 搜索面板已处于最高矿级"
                    + (f"（Lv.{cur_lv}）" if cur_lv is not None else "。"),
                )
                return cur_lv
            if inc_hit is None and cur_lv is None:
                return None

            start_lv = cur_lv
            if cur_lv is not None and cur_lv >= 8:
                self._log("INFO", f"[野外采集] 搜索面板已处于最高矿级（Lv.{cur_lv}），不再点击 + 号。")
                return cur_lv
            # OCR-bounded tap cap: avoid hammering '+' when level is already 8 or OCR returns None.
            max_taps = max(1, 8 - cur_lv) if cur_lv is not None else 1
            taps = 0
            consecutive_none = 0
            used_tpl_inc = False
            for _ in range(max_taps):
                self._check_control()
                inc_hit = _match_btn("increasing_button.png", frame)
                if inc_hit is not None and inc_hit.center is not None:
                    used_tpl_inc = True
                    self._emit_frame(frame, [inc_hit])
                    self.driver.tap(inc_hit.center[0], inc_hit.center[1], jitter=2)
                else:
                    if used_tpl_inc:
                        # '+' disappeared/greyed out -> reached maximum available level!
                        break
                    pt = _fallback_pt("inc", frame, dec_hit)
                    if pt is None:
                        break
                    self.driver.tap(pt[0], pt[1], jitter=2)

                taps += 1
                self._sleep(0.28)
                frame = self._capture()
                new_lv = self._read_search_panel_level(frame, tab_pos)
                if new_lv is None:
                    consecutive_none += 1
                    if cur_lv is None and consecutive_none >= 2:
                        self._log("INFO", "[野外采集] 连续未识别到矿点等级，提前停止点 + 号。")
                        break
                else:
                    consecutive_none = 0
                    if cur_lv is not None and new_lv <= cur_lv:
                        cur_lv = new_lv
                        break
                    cur_lv = new_lv
                    if cur_lv >= 8:
                        self._log("INFO", f"[野外采集] 已达到最高矿级（Lv.{cur_lv}），停止点击 + 号。")
                        break

            if taps > 0:
                lv_desc = (
                    f"Lv.{start_lv} → Lv.{cur_lv}"
                    if (start_lv is not None and cur_lv is not None)
                    else (f"Lv.{cur_lv}" if cur_lv is not None else f"点击 + 号 {taps} 次")
                )
                self._log("INFO", f"[野外采集] 已将采集搜索等级拉至最高级（{lv_desc}）。")
            return cur_lv

        # Case 2: Explicit target level (1..8)
        desired = max(1, min(8, int(target_level)))
        if cur_lv is not None:
            start_lv = cur_lv
            if cur_lv == desired:
                self._log("INFO", f"[野外采集] 当前搜索等级已为 Lv.{cur_lv}。")
                return cur_lv
            kind = "inc" if desired > cur_lv else "dec"
            tpl_name = "increasing_button.png" if kind == "inc" else "decreasing_button.png"
            opp_name = "decreasing_button.png" if kind == "inc" else "increasing_button.png"
            steps = abs(desired - cur_lv)
            for _ in range(steps):
                self._check_control()
                btn = _match_btn(tpl_name, frame)
                if btn is not None and btn.center is not None:
                    self._emit_frame(frame, [btn])
                    self.driver.tap(btn.center[0], btn.center[1], jitter=2)
                else:
                    opp = _match_btn(opp_name, frame)
                    pt = _fallback_pt(kind, frame, opp)
                    if pt is None:
                        break
                    self.driver.tap(pt[0], pt[1], jitter=2)
                self._sleep(0.28)
                frame = self._capture()
                new_lv = self._read_search_panel_level(frame, tab_pos)
                if new_lv is not None:
                    if (kind == "inc" and new_lv <= cur_lv) or (kind == "dec" and new_lv >= cur_lv):
                        cur_lv = new_lv
                        break
                    cur_lv = new_lv
                    if cur_lv == desired:
                        break
            self._log(
                "INFO",
                f"[野外采集] 已调整采集搜索等级：Lv.{start_lv} → Lv.{cur_lv}（目标 Lv.{desired}）。",
            )
            return cur_lv

        # OCR couldn't read current level: tap '+' (for high target) or '-' (for low target) once only.
        if inc_hit is None and dec_hit is None:
            self._log("WARN", f"[野外采集] 未能识别当前矿点等级且未找到 +/- 按钮，直接搜索（目标 Lv.{desired}）。")
            return None
        kind = "inc" if desired >= 4 else "dec"
        btn = inc_hit if kind == "inc" else dec_hit
        if btn is None:
            btn = dec_hit if kind == "inc" else inc_hit
            kind = "dec" if kind == "inc" else "inc"
        if btn is not None and btn.center is not None:
            self._emit_frame(frame, [btn])
            self.driver.tap(btn.center[0], btn.center[1], jitter=2)
            self._sleep(0.28)
            symbol = "+" if kind == "inc" else "-"
            self._log(
                "INFO",
                f"[野外采集] 未能识别当前矿点等级，仅点击 1 次 {symbol} 号后搜索（目标 Lv.{desired}）。",
            )
            after_frame = self._capture()
            return self._read_search_panel_level(after_frame, tab_pos)
        return None

    def _parse_march_time_seconds(self, items: list[MatchResult]) -> Optional[int]:
        """Extract march travel duration in seconds (HH:MM:SS or MM:SS) from March button OCR items."""
        for it in items:
            norm = self._normalize_ocr_text(it.text)
            m = re.search(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?:\s*[:：]\s*(\d{2}))?(?!\d)", norm)
            if not m:
                continue
            p1, p2, p3 = int(m.group(1)), int(m.group(2)), m.group(3)
            if p3 is not None:
                h, mins, secs = p1, p2, int(p3)
                if mins < 60 and secs < 60:
                    return h * 3600 + mins * 60 + secs
            else:
                mins, secs = p1, p2
                if secs < 60:
                    return mins * 60 + secs
        return None

    @classmethod
    def _parse_march_queue_fraction(cls, text: str) -> Optional[tuple[int, int]]:
        """Parse right-side march queue count like '1/2', '2/2', '3/3', '4/4', '5/5' (tolerant of OCR quirks)."""
        norm = cls._normalize_ocr_text(text).replace("／", "/").replace("\\", "/")
        if not norm or ":" in norm or "：" in norm or "%" in norm:
            return None
        # Primary: clean slash/backslash separator with optional OCR misreads ('I'/'l'->'1', 'O'/'o'->'0')
        m = re.search(r"(?<![\dA-Za-z])([0-7IlOo])\s*/\s*([1-7Il])(?![\dA-Za-z])", norm)
        if not m:
            # Secondary: pipe separator strictly between digits (e.g. '2|2', '1|3')
            m = re.search(r"(?<!\d)([0-7])\s*\|\s*([1-7])(?!\d)", norm)
        if not m:
            return None

        def _to_digit(ch: str) -> int:
            if ch in ("I", "l"):
                return 1
            if ch in ("O", "o"):
                return 0
            return int(ch)

        curr, max_q = _to_digit(m.group(1)), _to_digit(m.group(2))
        if 1 <= max_q <= 7 and 0 <= curr <= max_q:
            return curr, max_q
        return None

    def _read_march_queue_count(self, frame: np.ndarray) -> Optional[tuple[int, int]]:
        """Read right-side march queue indicator (e.g. '1/2', '2/2', '3/3', '4/4', '5/5') via OCR + 2.5x upscale fallback."""
        items = self._ocr_items(frame, roi_1280=ROI_MARCH_QUEUE_BAR, min_conf=0.28)
        for it in items:
            parsed = self._parse_march_queue_fraction(it.text)
            if parsed is not None:
                return parsed

        # Secondary pass: upscale the small right-side queue pill 2.5x so tiny white HUD digits read accurately
        if frame is not None and frame.ndim == 3:
            import cv2

            h, w = frame.shape[:2]
            roi = self._scale_roi(frame, ROI_MARCH_QUEUE_BAR)
            rx, ry = max(0, roi.x), max(0, roi.y)
            rw, rh = min(w - rx, roi.w), min(h - ry, roi.h)
            if rw >= 20 and rh >= 20:
                sub = frame[ry : ry + rh, rx : rx + rw]
                if float(np.std(sub)) >= 8.0:
                    try:
                        up = cv2.resize(sub, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                        up_items = get_ocr_engine().recognize_all(up, min_conf=0.25)
                        for it in up_items:
                            parsed = self._parse_march_queue_fraction(it.text)
                            if parsed is not None:
                                return parsed
                    except Exception:
                        pass
        return None

    def _check_march_queue_status(
        self, frame: np.ndarray, log_prefix: str = "[野外采集]"
    ) -> tuple[bool, Optional[tuple[int, int]]]:
        """Check right-side march queue bar before searching.

        Returns `(is_full, queue_tuple)`:
        - `curr >= max_q > 0` (e.g. 2/2, 3/3, 4/4, 5/5) -> `(True, (curr, max_q))`
        - `curr < max_q` (e.g. 1/2, 2/5) -> `(False, (curr, max_q))`
        - No queue badge visible (e.g. 0 troops marching) -> `(False, None)`
        """
        if self._match_templates(
            frame,
            ("AllArmiesBusy1.png", "AllArmiesBusy2.png"),
            threshold=0.86,
            roi_1280=ROI_MARCH_QUEUE_BAR,
        ) is not None:
            self._log("INFO", f"{log_prefix} 右侧队列栏图标提示已满，无需搜索。")
            return True, None
        q = self._read_march_queue_count(frame)
        if q is not None:
            curr, max_q = q
            if curr >= max_q > 0:
                self._log(
                    "INFO",
                    f"{log_prefix} 屏幕右侧队列栏显示 {curr}/{max_q}（队列已满），无需搜索采集。",
                )
                return True, q
            self._log(
                "INFO",
                f"{log_prefix} 屏幕右侧队列栏显示 {curr}/{max_q}（剩余 {max_q - curr} 个空闲队列），可以继续搜索。",
            )
            return False, q
        return False, None

    def _is_all_armies_busy(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None) -> bool:
        if self._match_templates(
            frame,
            ("AllArmiesBusy1.png", "AllArmiesBusy2.png"),
            threshold=0.86,
            roi_1280=ROI_MARCH_QUEUE_BAR,
        ) is not None:
            return True
        q_count = self._read_march_queue_count(frame)
        if q_count is not None and q_count[0] >= q_count[1] > 0:
            self._log("INFO", f"[队列检测] 识别到右侧行军队列已满 ({q_count[0]}/{q_count[1]})。")
            return True
        ocr_list = items if items is not None else self._ocr_items(frame, roi_1280=(260, 100, 980, 560))
        self._check_safety_guards(frame, ocr_list)
        return (
            self._find_regex_in_items(
                ocr_list,
                r"队列已满|所有部队|All.*Busy|No.*Available|Max.*March|0/\d+\s*队列|No\s*Troops?\s*Available",
            )
            is not None
        )

    def _find_cyan_action_button(
        self,
        frame: np.ndarray,
        roi_1280: tuple[int, int, int, int],
        min_w_1280: int = 85,
        max_w_1280: int = 310,
        min_h_1280: int = 24,
        max_h_1280: int = 95,
        label: str = "青色按钮",
        prefer_top: bool = False,
    ) -> Optional[MatchResult]:
        """Locate RoK's bright cyan (#00CCFF) action button (Gather / New Troops / Upgrade / GO) by colour/shape."""
        import cv2

        if frame is None or frame.ndim != 3:
            return None
        h, w = frame.shape[:2]
        roi = self._scale_roi(frame, roi_1280)
        rx, ry = max(0, roi.x), max(0, roi.y)
        rw, rh = min(w - rx, roi.w), min(h - ry, roi.h)
        if rw < 10 or rh < 10:
            return None

        sub = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 130, 170), (108, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        sx, sy = w / float(REF_W), h / float(REF_H)
        min_w, max_w = min_w_1280 * sx, max_w_1280 * sx
        min_h, max_h = min_h_1280 * sy, max_h_1280 * sy

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[MatchResult] = None
        best_score = -1e9
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if not (min_w <= cw <= max_w and min_h <= ch <= max_h):
                continue
            aspect = cw / float(ch)
            if not (1.3 <= aspect <= 6.8):
                continue
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)
            fill_ratio = cv2.countNonZero(filled) / float(cw * ch)
            if fill_ratio < 0.58:
                continue
            cy = ry + y + ch // 2
            y_term = ((h - cy) / float(h)) * 1.5 if prefer_top else (cy / float(h)) * 1.5
            score = y_term + fill_ratio + min(cw / float(w), 0.25)
            if score > best_score:
                best_score = score
                best = MatchResult(
                    found=True,
                    rect=Rect(rx + x, ry + y, cw, ch),
                    confidence=float(min(0.95, 0.55 + fill_ratio * 0.35)),
                    text="",
                    label=label,
                )
        return best

    # =========================================================================
    # High-Level Tasks
    # =========================================================================

    def _find_tutorial_dialog(self, frame: np.ndarray) -> Optional[tuple[int, int]]:
        """Detect the advisor dialogue box (large cream panel along the bottom, animated ">" arrow at its
        bottom-right; tapping anywhere advances). Returns a safe tap point in frame px, or None."""
        import cv2

        if frame is None or frame.ndim != 3:
            return None
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cream = cv2.inRange(hsv, (5, 8, 205), (30, 70, 255))
        y0, y1, x0, x1 = int(0.65 * h), h, int(0.13 * w), int(0.87 * w)
        bottom = float(cream[y0:y1, x0:x1].mean()) / 255.0
        top = float(cream[: int(0.65 * h)].mean()) / 255.0
        if bottom < 0.35 or top > 0.06:
            return None
        return int(0.80 * w), int(0.84 * h)

    def task_tutorial(self, max_steps: int = 300) -> None:
        """Newbie tutorial handler (long, multi-stage): advisor dialogues, Skip/confirm buttons, spotlight cut-outs.

        Reads the dialogue text with OCR (logged for understanding the stage), taps through dialogue boxes
        (the animated arrow at the bottom-right needs a screen tap), follows "click ..." hints, and only ends
        after the screen has shown nothing tutorial-like for several consecutive checks.
        """
        self._set_task("自动过新手教程")
        self._log("INFO", ">>> 开始任务：自动过新手教程（对话框点屏继续 + OCR 理解引导）")
        idle_streak = 0
        steps_done = 0
        last_text = ""
        same_text_taps = 0
        btn_re = (
            r"(?:领取|确定|确认|继续|前往|建造|升级|免费|开始|完成|跳过|好的|知道了|"
            r"\bClaim\b|\bConfirm\b|\bContinue\b|\bGo\b|\bBuild\b|\bUpgrade\b|\bFree\b|\bStart\b|\bSkip\b|\bOK\b)"
        )
        for _ in range(max(1, max_steps)):
            self._check_control()
            frame = self._capture()
            items = self._ocr_items(frame, min_conf=0.32)
            self._check_safety_guards(frame, items)
            h, w = frame.shape[:2]

            # 1. Skip cutscene / short bilingual button words (ignore words inside long sentences)
            short_items = [it for it in items if len(self._normalize_ocr_text(it.text)) <= 8]
            hit = self._find_regex_in_items(short_items, r"跳过|跳過|\bSkip\b")
            if hit is None:
                hit = self._find_regex_in_items(short_items, btn_re)
            if hit is not None and hit.center is not None:
                self._emit_frame(frame, [hit])
                self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                self._log("SUCCESS", f"[新手教程] 点击文字按钮【{hit.text}】")
                idle_streak = 0
                steps_done += 1
                self._sleep(1.0)
                continue

            # 2. Advisor dialogue box with animated arrow -> tap the screen to continue
            dlg = self._find_tutorial_dialog(frame)
            if dlg is not None:
                dlg_text = "".join(
                    it.text for it in items if it.center is not None and it.center[1] > 0.62 * h and len(it.text) >= 2
                )
                speaker = self._find_regex_in_items(
                    [it for it in items if it.center is not None and it.center[1] > 0.55 * h and len(it.text) <= 6],
                    r"顾问|顧問|Advisor|Elder|长老|Commander",
                )
                if dlg_text and dlg_text == last_text:
                    same_text_taps += 1
                else:
                    same_text_taps = 0
                    if dlg_text:
                        self._log("INFO", f"[新手教程] 对话{('·' + speaker.text) if speaker else ''}：{dlg_text[:60]}")
                last_text = dlg_text
                if same_text_taps >= 12:
                    self._log("WARN", "[新手教程] 同一段对话连续点击多次仍未前进，结束本次教程处理，交给下一任务。")
                    break
                self._emit_frame(frame, [])
                self.driver.tap(dlg[0], dlg[1], jitter=12)
                idle_streak = 0
                steps_done += 1
                self._sleep(0.9)
                continue

            # 3. Instruction hints: "点击/请点击/Tap ..." + dark spotlight cut-out
            spot = find_tutorial_spotlight(frame, min_dim_ratio=0.48)
            if spot.found and spot.center is not None:
                hint = self._find_regex_in_items(items, r"点击|請點擊|请点击|拖动|\bTap\b|\bClick\b")
                self._emit_frame(frame, [spot])
                self.driver.tap(spot.center[0], spot.center[1], jitter=3)
                self._log(
                    "SUCCESS",
                    f"[新手教程] 聚光灯高亮区域 -> 点击 {spot.center}" + (f"（提示：{hint.text}）" if hint else ""),
                )
                idle_streak = 0
                steps_done += 1
                self._sleep(1.0)
                continue

            # 4. "点击屏幕继续 / Tap to continue" prompt without a dialogue box
            cont = self._find_regex_in_items(items, r"点击(?:屏幕)?继续|点击任意|Tap\s*to\s*continue|轻触")
            if cont is not None:
                self.driver.tap(w // 2, int(0.5 * h), jitter=20)
                self._log("INFO", f"[新手教程] 检测到提示【{cont.text}】，点击屏幕继续。")
                idle_streak = 0
                steps_done += 1
                self._sleep(0.9)
                continue

            idle_streak += 1
            if idle_streak >= 6:
                self._log("INFO", f"[新手教程] 画面已连续无教程引导，结束（共处理 {steps_done} 步）。")
                break
            self._sleep(0.8)

    def _is_resource_node_popup_open(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        if (
            self._match_templates(
                frame, ("resource_gather_button.png",), threshold=0.72, roi_1280=ROI_NODE_ACTION
            )
            is not None
        ):
            return True
        return (
            self._find_regex_in_items(
                items,
                r"(?:采集|\bGather\b|Lv\.?\s*\d+|Level\s*\d+|Remaining|Resource|"
                r"Cropland|Logging|Stone\s*Deposit|Gold\s*Deposit|Corn|Timber|"
                r"农田|伐木|采石|金矿|资源点|剩余|联盟领土)",
            )
            is not None
        )

    def _is_dispatch_screen_open(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        if (
            self._match_templates(
                frame, ("new_troops_button.png",), threshold=0.70, roi_1280=ROI_NEW_TROOPS
            )
            is not None
        ):
            return True
        if (
            self._match_templates(
                frame, ("troops_match_button.png",), threshold=0.72, roi_1280=ROI_MARCH_BTN
            )
            is not None
        ):
            return True
        return (
            self._find_regex_in_items(
                items,
                r"Dispatch|派遣|出征|选择部队|New\s*Troops?|创建部队|新建部队|\bMarch\b|行军",
            )
            is not None
        )

    def _locate_and_tap_gather(
        self,
        frame_node: np.ndarray,
        node_items: list[MatchResult],
        node_popup_open: bool,
    ) -> Optional[MatchResult]:
        """4-tier Gather button locator: template -> low-conf OCR -> cyan button -> fallback."""
        deadline = time.monotonic() + 1.8
        cur_frame = frame_node
        last_ocr_texts = [self._normalize_ocr_text(it.text) for it in node_items if it.text.strip()]
        first_iter = True
        exclude_re = r"Speed|Bonus|Boost|Rate|速度|加成|强化|Gathering|Gatherer"

        while True:
            if not first_iter:
                cur_frame = self._capture()
            first_iter = False

            # 1. Clean template match (no corrupted *_new template)
            tpl_hit = self._match_templates(
                cur_frame, ("resource_gather_button.png",), threshold=0.72, roi_1280=ROI_NODE_ACTION
            )
            if tpl_hit is not None and tpl_hit.center is not None:
                self._emit_frame(cur_frame, [tpl_hit])
                tx, ty = self.driver.tap(tpl_hit.center[0], tpl_hit.center[1], jitter=4)
                self._log(
                    "SUCCESS",
                    f"[野外采集] 模板命中并点击【采集】({tx}, {ty}, 置信度={tpl_hit.confidence:.2f})",
                )
                self._sleep(1.2)
                return tpl_hit

            # 2. Relaxed bilingual OCR with lower confidence threshold for blue-on-cyan text
            items = self._ocr_items(cur_frame, roi_1280=ROI_NODE_ACTION, min_conf=0.30)
            last_ocr_texts = [self._normalize_ocr_text(it.text) for it in items if it.text.strip()]
            self._check_safety_guards(cur_frame, items)
            ocr_matches = [
                it
                for it in items
                if it.center is not None
                and self._normalize_ocr_text(it.text)
                and not re.search(exclude_re, self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
                and re.search(r"(?:采集|\bGather\b)", self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
            ]
            if ocr_matches:
                # Pick bottom-most match in case a title/label near the top mentions Gather
                hit = max(ocr_matches, key=lambda it: it.center[1] if it.center is not None else -1)
                assert hit.center is not None
                self._emit_frame(cur_frame, [hit])
                tx, ty = self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                self._log("SUCCESS", f"[野外采集] OCR识别并点击【{hit.text}】({tx}, {ty})")
                self._sleep(1.2)
                return hit

            if time.monotonic() >= deadline:
                break
            self._sleep(0.35)

        if node_popup_open:
            # 3. Language/font/version-independent bright cyan button detector
            cyan_hit = self._find_cyan_action_button(
                cur_frame, roi_1280=(140, 320, 1080, 360), label="青色采集按钮"
            )
            if cyan_hit is not None and cyan_hit.center is not None:
                self._emit_frame(cur_frame, [cyan_hit])
                tx, ty = self.driver.tap(cyan_hit.center[0], cyan_hit.center[1], jitter=4)
                self._log(
                    "SUCCESS",
                    f"[野外采集] 通过青色按钮特征命中并点击【采集】({tx}, {ty}, 置信度={cyan_hit.confidence:.2f})",
                )
                self._sleep(1.2)
                return cyan_hit

            # 4. Last-resort fallback coordinate when popup is confirmed open
            tx, ty = self._scale_pt(cur_frame, *POS_FALLBACK_GATHER)
            self.driver.tap(tx, ty, jitter=4)
            self._log(
                "WARN",
                f"[野外采集] 【采集】未直接识别到，已使用兜底坐标 ({tx}, {ty}) 点击"
                + (f"（区域文字: {', '.join(last_ocr_texts[:6])}）" if last_ocr_texts else ""),
            )
            self._sleep(1.2)
            return MatchResult(
                found=True,
                rect=Rect(tx - 10, ty - 10, 20, 20),
                confidence=0.5,
                label="fallback:采集",
            )

        self._emit_frame(cur_frame, [])
        if last_ocr_texts:
            self._log(
                "INFO",
                f"未命中【采集】，当前区域识别到文字: {', '.join(last_ocr_texts[:8])}",
            )
        return None

    _WORLD_MAP_NEARBY_PANS: tuple[tuple[int, int, int, int, int], ...] = (
        (760, 360, 400, 360, 420),  # pan east
        (640, 480, 640, 200, 420),  # pan south
        (400, 360, 760, 360, 420),  # pan west
        (640, 200, 640, 480, 420),  # pan north
    )
    _CANNOT_GATHER_RE = re.compile(
        r"无法采集|不能采集|尚未解锁|研究.*才能|等级不足|市政厅等级|需要.*科技|"
        r"cannot\s*gather|research.*first|requires?\s*(?:academy|level)",
        re.I,
    )

    def _find_visible_map_resource_nodes(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = (120, 120, 1040, 490)
    ) -> list[tuple[int, int]]:
        """Detect visible resource nodes on the World Map via their light/white level badges.

        Barbarians use dark black level badges and are naturally ignored.
        Returns clickable node-body coordinates sorted closest-to-screen-center first.
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return []
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        roi = self._scale_roi(frame, roi_1280)
        rx, ry, rw, rh = roi.x, roi.y, roi.w, roi.h
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return []

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 155), (180, 55, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        nodes: list[tuple[int, int]] = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if not (16 * sx <= bw <= 38 * sx and 10 * sy <= bh <= 22 * sy):
                continue
            aspect = bw / float(max(1, bh))
            if not (1.25 <= aspect <= 2.7):
                continue
            if area < 95 * sx * sy:
                continue
            cx = rx + x + bw // 2
            cy = ry + y + bh // 2
            # Tap center is directly above the white level badge on the resource body
            tx = int(cx)
            ty = int(max(ry + 10, cy - 35 * sy))
            if self._blocked_overlap(frame, (tx, ty, 36, 36)) > 0.45:
                continue
            if not any(abs(nx - tx) < 48 * sx and abs(ny - ty) < 48 * sy for nx, ny in nodes):
                nodes.append((tx, ty))

        # Sort closest to screen center (player's city) first
        mid_x, mid_y = w * 0.5, h * 0.5
        nodes.sort(key=lambda pt: (pt[0] - mid_x) ** 2 + (pt[1] - mid_y) ** 2)
        return nodes

    def _is_cannot_gather_prompt(self, frame: np.ndarray) -> bool:
        items = self._ocr_items(frame, roi_1280=(200, 140, 880, 440), min_conf=0.35)
        self._check_safety_guards(frame, items)
        return self._find_regex_in_items(items, self._CANNOT_GATHER_RE.pattern) is not None

    def task_gather_nearby(self) -> int:
        """Nearby Gather mode: zoom out / pan around city on World Map, tap closest visible nodes until queues full."""
        self._set_task("就近野外采集")
        self._log("INFO", ">>> 开始任务：就近野外采集（自动缩放/拖动识别附近矿点）")
        self._dismiss_popups_safely(2)
        if not self._ensure_world_map():
            self._log("WARN", "[就近采集] 未能确认进入野外大地图（仍在主城或弹窗中），中止本轮就近采集以防误点。")
            return 0

        # Optional zoom out (mouse wheel on PC/MuMu window; gracefully skipped on pure ADB)
        if self.driver.zoom("out", steps=2):
            self._sleep(0.5)
            self._log("INFO", "[就近采集] 已拉远大地图视野以便查看更多附近矿点。")

        dispatched = 0
        max_rounds = max(1, int(self.config.gather_rounds))
        max_pans = max(0, int(self.config.gather_nearby_max_pans))

        for pan_idx in range(max_pans + 1):
            if dispatched >= max_rounds:
                break
            self._check_control()

            # Check march queue bar before searching/tapping
            frame = self._capture()
            is_full, _q_info = self._check_march_queue_status(frame, "[就近采集]")
            if is_full:
                self._log("INFO", "[就近采集] 出征队列已满，结束本轮采集。")
                break

            if pan_idx > 0:
                x1, y1, x2, y2, dur = self._WORLD_MAP_NEARBY_PANS[(pan_idx - 1) % len(self._WORLD_MAP_NEARBY_PANS)]
                p1 = self._scale_pt(frame, x1, y1)
                p2 = self._scale_pt(frame, x2, y2)
                self.driver.swipe(p1[0], p1[1], p2[0], p2[1], duration_ms=dur)
                self._sleep(0.65)
                frame = self._capture()

            nodes = self._find_visible_map_resource_nodes(frame)
            if not nodes:
                self._log("INFO", f"[就近采集] 第 {pan_idx + 1} 屏未发现明显矿点，继续拖动查看。")
                continue

            tried_pts: list[tuple[int, int]] = []
            for tx, ty in nodes:
                if dispatched >= max_rounds:
                    break
                if any(abs(px - tx) < 40 and abs(py - ty) < 40 for px, py in tried_pts):
                    continue
                tried_pts.append((tx, ty))
                self._check_control()

                is_full_now, _q_now = self._check_march_queue_status(self._capture(), "[就近采集]")
                if is_full_now:
                    self._log("INFO", "[就近采集] 出征队列已满，结束本轮采集。")
                    return dispatched

                self.driver.tap(tx, ty, jitter=5)
                self._sleep(0.75)
                pop_frame = self._capture()

                # Handle low-level restriction prompt (e.g. cannot gather Stone/Gold/Gem yet)
                if self._is_cannot_gather_prompt(pop_frame):
                    self._log("INFO", f"[就近采集] 矿点 ({tx}, {ty}) 提示无法采集（可能等级/科技不足），跳过并尝试其他矿点。")
                    self._dismiss_popups_safely(2)
                    continue

                pop_items = self._ocr_items(pop_frame, roi_1280=(120, 100, 1100, 580))
                if not self._is_resource_node_popup_open(pop_frame, pop_items):
                    self._dismiss_popups_safely(1)
                    continue

                # Tap Gather -> New Troops -> March
                gather_hit = self._locate_and_tap_gather(pop_frame, pop_items, True)
                if gather_hit is None:
                    self._dismiss_popups_safely(1)
                    continue
                self._sleep(0.8)

                troop_frame = self._capture()
                troop_items = self._ocr_items(troop_frame, roi_1280=(200, 60, 1040, 620))
                if self._is_all_armies_busy(troop_frame, troop_items):
                    self._log("INFO", "[就近采集] 出征队列已满，结束本轮采集。")
                    self._dismiss_popups_safely(2)
                    return dispatched

                new_troop = self._find_and_tap_button(
                    ocr_pattern=r"(?:创建部队|新建部队|New\s*Troops?)",
                    templates=("new_troops_button.png",),
                    tpl_threshold=0.70,
                    roi_1280=ROI_NEW_TROOPS,
                    timeout=2.5,
                    wait_after=1.0,
                    label="创建部队",
                    fallback_pos=POS_FALLBACK_NEW_TROOPS,
                )
                if new_troop is None:
                    self._dismiss_popups_safely(2)
                    continue

                march = self._find_and_tap_button(
                    ocr_pattern=r"(?:行军|出征|出发|\bMarch\b)",
                    templates=("troops_match_button.png",),
                    tpl_threshold=0.72,
                    roi_1280=ROI_MARCH_BTN,
                    timeout=2.5,
                    wait_after=1.1,
                    label="行军",
                    fallback_pos=POS_FALLBACK_MARCH,
                )
                if march is not None:
                    dispatched += 1
                    self._log("SUCCESS", f"[就近采集] 已派出第 {dispatched} 队采集附近矿点 ({tx}, {ty})。")
                else:
                    self._dismiss_popups_safely(2)

        self._log("INFO", f"[就近采集] 本轮结束，共派出 {dispatched} 队。")
        return dispatched

    def task_gather_resource(self) -> int:
        """Search and dispatch gathering troops with target-level control, Home City recentering, and march-time guard."""
        if self.config.gather_mode == "nearby":
            return self.task_gather_nearby()
        self._set_task("自动野外采集")
        lv_label = "最高级优先" if self.config.gather_level <= 0 else f"Lv.{self.config.gather_level}起"
        max_m = float(self.config.gather_max_march_minutes)
        dist_label = f"最远{max_m:g}分钟" if max_m > 0 else "距离不限"
        self._log(
            "INFO",
            f">>> 开始任务：自动野外采集（计划派出 {self.config.gather_rounds} 队 · {lv_label} · {dist_label}）",
        )

        resource_tabs = {
            "food": ("农田/粮食", POS_TAB_FOOD),
            "wood": ("伐木场/木材", POS_TAB_WOOD),
            "stone": ("采石场/石头", POS_TAB_STONE),
            "gold": ("金矿/金币", POS_TAB_GOLD),
        }
        cycle_order = ["food", "wood", "stone", "gold"]
        dispatched = 0
        camera_drifted = False
        all_queues_full = False

        for r in range(max(1, self.config.gather_rounds)):
            if all_queues_full:
                break
            self._check_control()
            res_key = (
                cycle_order[(self._gather_cycle_idx + r) % len(cycle_order)]
                if self.config.gather_resource == "cycle"
                else self.config.gather_resource
            )
            res_name, tab_pos = resource_tabs.get(res_key, ("农田/粮食", POS_TAB_FOOD))
            squad_target_level = int(self.config.gather_level)
            prev_timeout_lv: Optional[int] = None
            direct_research = False

            for dist_retry in range(3):
                self._check_control()
                if dist_retry == 0:
                    self._log("INFO", f"[野外采集 第{r + 1}/{self.config.gather_rounds}队] 正在搜索【{res_name}】...")

                # 1. Check right-side march queue bar before searching (skip when directly re-searching after march-time limit)
                checked_map_queue = direct_research
                if not direct_research:
                    pre_frame = self._capture()
                    pre_state, _ = self.detect_gui_state(pre_frame)
                    if pre_state in ("HOME", "MAP"):
                        is_full, _q_pre = self._check_march_queue_status(pre_frame, "[野外采集]")
                        if is_full:
                            all_queues_full = True
                            break
                        if pre_state == "MAP":
                            checked_map_queue = True

                # Recenter camera on Home City after previous map pans (SKIP when adjusting level for direct re-search)
                if camera_drifted and not direct_research:
                    self._log("INFO", "[野外采集] 返回主城重置搜索圆心，优先查找主城附近矿点...")
                    self._ensure_home_city()
                    camera_drifted = False
                    checked_map_queue = False
                direct_research = False

                # 2. Switch to World Map first and verify right-side queue bar BEFORE tapping Magnifier
                if not checked_map_queue and self._ensure_world_map():
                    map_frame = self._capture()
                    if not self._is_search_panel_open(map_frame):
                        is_full, _q_map = self._check_march_queue_status(map_frame, "[野外采集]")
                        if is_full:
                            all_queues_full = True
                            break

                if not self._ensure_world_map_search_open():
                    self._log("WARN", "[野外采集] 未能打开野外搜索面板，跳过本轮。")
                    all_queues_full = True
                    break

                # Select resource tab on bottom bar (450/640/830/1030, 640)
                self._tap_ref(*tab_pos, wait_after=0.6)

                # Adjust resource level BEFORE searching (prevents getting stuck searching distant Lv.1 nodes!)
                active_lv = self._set_gather_search_level(squad_target_level, tab_pos)
                if prev_timeout_lv is not None and active_lv == prev_timeout_lv:
                    self._log(
                        "WARN",
                        f"[野外采集] 矿级未发生变化（仍为 Lv.{active_lv}，可能 `-` 按钮被遮挡或当前矿级已达上限/下限）。",
                    )

                # Tap Search button (template `resource_search_button.png` OR relaxed OCR)
                searched = False
                for attempt in range(6):
                    search_hit = self._find_and_tap_button(
                        ocr_pattern=r"(?:搜索|\bSearch\b)",
                        exclude_pattern=r"Player|玩家|Alliance|联盟",
                        templates=("resource_search_button.png",),
                        tpl_threshold=0.72,
                        roi_1280=ROI_SEARCH_PANEL,
                        timeout=2.5,
                        wait_after=1.8,
                        label="搜索",
                    )
                    if search_hit is None:
                        break
                    after_frame = self._capture()
                    if not self._is_search_panel_open(after_frame):
                        searched = True
                        camera_drifted = True
                        break
                    self._log("WARN", f"[野外采集] 当前等级未搜到【{res_name}】，降级重试 ({attempt + 1}/6)...")
                    self._step_down_search_level(after_frame, search_hit, tab_pos)
                    if active_lv is not None and active_lv > 1:
                        active_lv -= 1

                if not searched:
                    self._dismiss_popups_safely(2)
                    break

                # Let the world map camera pan settle, then try clicking exact screen center (640, 360) first
                self._sleep(0.4)
                frame_node = self._capture()
                node_items: list[MatchResult] = []
                node_popup_open = False
                for pt in (POS_MAP_CENTER, (640, 320), (640, 390)):
                    self._tap_ref(*pt, wait_after=1.0)
                    frame_node = self._capture()
                    node_items = self._ocr_items(frame_node, roi_1280=(120, 100, 1100, 580))
                    if self._is_resource_node_popup_open(frame_node, node_items):
                        node_popup_open = True
                        break

                # Check if all armies are already busy before tapping Gather
                if self._is_all_armies_busy(frame_node, node_items):
                    self._log("INFO", "[野外采集] 所有出征队列已满，结束本轮采集。")
                    self._dismiss_popups_safely(2)
                    all_queues_full = True
                    break

                # Tap "Gather / 采集" (template -> low-conf OCR -> cyan button -> fallback)
                gather_hit = self._locate_and_tap_gather(frame_node, node_items, node_popup_open)
                if gather_hit is None:
                    seen_node = [self._normalize_ocr_text(it.text) for it in node_items if it.text.strip()][:8]
                    self._log(
                        "WARN",
                        "[野外采集] 未检测到【采集/Gather】按钮（可能被占领或点偏），尝试下一轮"
                        + (f"（当前画面文字: {', '.join(seen_node)}）" if seen_node else "。"),
                    )
                    break

                # Post-tap verification & single retry if still sitting on the resource node popup
                frame_troop = self._capture()
                troop_items = self._ocr_items(frame_troop, roi_1280=(200, 60, 1040, 620))
                if self._is_all_armies_busy(frame_troop, troop_items):
                    self._log("INFO", "[野外采集] 出征队列已满，结束本轮采集。")
                    self._dismiss_popups_safely(2)
                    all_queues_full = True
                    break

                if not self._is_dispatch_screen_open(frame_troop, troop_items) and self._is_resource_node_popup_open(
                    frame_troop, troop_items
                ):
                    self._log("WARN", "[野外采集] 首次点击采集未进入派兵页，尝试用青色按钮/兜底坐标重试一次...")
                    retry_cyan = self._find_cyan_action_button(
                        frame_troop, roi_1280=(140, 320, 1080, 360), label="重试青色采集按钮"
                    )
                    if retry_cyan is not None and retry_cyan.center is not None:
                        self._emit_frame(frame_troop, [retry_cyan])
                        self.driver.tap(retry_cyan.center[0], retry_cyan.center[1], jitter=4)
                    else:
                        tx, ty = self._scale_pt(frame_troop, *POS_FALLBACK_GATHER)
                        self.driver.tap(tx, ty, jitter=4)
                    self._sleep(1.2)
                    frame_troop = self._capture()
                    troop_items = self._ocr_items(frame_troop, roi_1280=(200, 60, 1040, 620))
                    if self._is_all_armies_busy(frame_troop, troop_items):
                        self._log("INFO", "[野外采集] 出征队列已满，结束本轮采集。")
                        self._dismiss_popups_safely(2)
                        all_queues_full = True
                        break

                # Only allow cyan/fallback New Troops tap if dispatch panel header is visible
                dispatch_visible = (
                    self._find_regex_in_items(troop_items, r"Dispatch|派遣|出征|选择部队|New\s*Troops?|创建部队")
                    is not None
                )
                new_troop = self._find_and_tap_button(
                    ocr_pattern=r"(?:创建部队|新建部队|New\s*Troops?)",
                    templates=("new_troops_button.png",),
                    tpl_threshold=0.70,
                    roi_1280=ROI_NEW_TROOPS,
                    timeout=3.0,
                    wait_after=1.1,
                    label="创建部队",
                    fallback_pos=None,
                )
                if new_troop is None and dispatch_visible:
                    nt_cyan = self._find_cyan_action_button(
                        frame_troop, roi_1280=ROI_NEW_TROOPS, label="青色创建部队按钮"
                    )
                    if nt_cyan is not None and nt_cyan.center is not None:
                        self._emit_frame(frame_troop, [nt_cyan])
                        tx, ty = self.driver.tap(nt_cyan.center[0], nt_cyan.center[1], jitter=4)
                        self._log("SUCCESS", f"[野外采集] 通过青色按钮命中并点击【创建部队】({tx}, {ty})")
                        self._sleep(1.1)
                        new_troop = nt_cyan
                    else:
                        tx, ty = self._scale_pt(frame_troop, *POS_FALLBACK_NEW_TROOPS)
                        self.driver.tap(tx, ty, jitter=4)
                        self._log("WARN", f"[野外采集] 【创建部队】未直接识别到，已使用兜底坐标 ({tx}, {ty}) 点击")
                        self._sleep(1.1)
                        new_troop = MatchResult(
                            found=True,
                            rect=Rect(tx - 10, ty - 10, 20, 20),
                            confidence=0.5,
                            label="fallback:创建部队",
                        )

                if new_troop is None:
                    if gather_hit.label.startswith("fallback:"):
                        self._log("WARN", "[野外采集] 兜底点击采集后未打开派兵页，尝试下一轮。")
                        self._dismiss_popups_safely(1)
                        break
                    self._log("INFO", "[野外采集] 未检测到【创建部队/New Troops】（可能队列已满），结束本轮采集。")
                    self._dismiss_popups_safely(2)
                    all_queues_full = True
                    break

                # March-time guard: inspect March button travel time before dispatching
                march_sec: Optional[int] = None
                if max_m > 0:
                    march_frame = self._capture()
                    march_items = self._ocr_items(march_frame, roi_1280=ROI_MARCH_BTN, min_conf=0.38)
                    march_sec = self._parse_march_time_seconds(march_items)
                    if march_sec is not None and march_sec > int(round(max_m * 60)):
                        mm, ss = divmod(march_sec, 60)
                        self._log(
                            "WARN",
                            f"[野外采集] 目标【{res_name}】单程行军 {mm:02d}:{ss:02d} 超过上限 {max_m:g} 分钟，留在野外直接调等级重搜 ({dist_retry + 1}/3)...",
                        )
                        self._dismiss_popups_safely(3)
                        prev_timeout_lv = active_lv
                        if active_lv is not None:
                            squad_target_level = (active_lv - 1) if active_lv > 1 else 5
                        elif squad_target_level <= 0:
                            squad_target_level = 5
                        elif squad_target_level > 1:
                            squad_target_level -= 1
                        else:
                            squad_target_level = 5
                        direct_research = True
                        camera_drifted = False
                        continue

                # Tap "March / 行军 / 出征" (template + relaxed OCR + fallback (960, 620))
                march = self._find_and_tap_button(
                    ocr_pattern=r"(?:行军|出征|出发|\bMarch\b)",
                    templates=("troops_match_button.png",),
                    tpl_threshold=0.72,
                    roi_1280=ROI_MARCH_BTN,
                    timeout=3.0,
                    wait_after=1.2,
                    label="行军",
                    fallback_pos=POS_FALLBACK_MARCH,
                )
                if march is not None:
                    dispatched += 1
                    extra_parts: list[str] = []
                    if active_lv is not None:
                        extra_parts.append(f"Lv.{active_lv}")
                    if march_sec is not None:
                        mm, ss = divmod(march_sec, 60)
                        extra_parts.append(f"行军 {mm:02d}:{ss:02d}")
                    extra = f"（{' · '.join(extra_parts)}）" if extra_parts else ""
                    self._log("SUCCESS", f"[野外采集] 成功派出第 {dispatched} 队采集【{res_name}】{extra}！")
                break

        self._gather_cycle_idx = (self._gather_cycle_idx + 1) % len(cycle_order)
        return dispatched

    def task_attack_barbarians(self) -> int:
        """Search and attack barbarians using GuiDetector + hybrid template/OCR + AP check."""
        self._set_task("自动攻打野蛮人")
        self._log("INFO", f">>> 开始任务：自动攻打野蛮人（计划 {self.config.barbarian_rounds} 轮）")
        dispatched = 0

        for r in range(max(1, self.config.barbarian_rounds)):
            self._check_control()
            self._log("INFO", f"[打野蛮人 第{r + 1}/{self.config.barbarian_rounds}轮] 搜索野蛮人...")

            pre_frame = self._capture()
            pre_state, _ = self.detect_gui_state(pre_frame)
            checked_map_queue = False
            if pre_state in ("HOME", "MAP"):
                is_full, _q_pre = self._check_march_queue_status(pre_frame, "[打野蛮人]")
                if is_full:
                    break
                if pre_state == "MAP":
                    checked_map_queue = True

            if not checked_map_queue and self._ensure_world_map():
                map_frame = self._capture()
                if not self._is_search_panel_open(map_frame):
                    is_full, _q_map = self._check_march_queue_status(map_frame, "[打野蛮人]")
                    if is_full:
                        break

            if not self._ensure_world_map_search_open():
                self._log("WARN", "[打野蛮人] 未能打开野外搜索面板，跳过本轮。")
                break

            # Tap Barbarians tab at (255, 640)
            self._tap_ref(*POS_TAB_BARBARIAN, wait_after=0.6)

            searched = False
            for attempt in range(3):
                search_hit = self._find_and_tap_button(
                    ocr_pattern=r"(?:搜索|\bSearch\b)",
                    exclude_pattern=r"Player|玩家|Alliance|联盟",
                    templates=("resource_search_button.png",),
                    tpl_threshold=0.72,
                    roi_1280=ROI_SEARCH_PANEL,
                    timeout=2.5,
                    wait_after=1.8,
                    label="搜索野蛮人",
                )
                if search_hit is None:
                    break
                after_frame = self._capture()
                if not self._is_search_panel_open(after_frame):
                    searched = True
                    break
                self._log("WARN", f"[打野蛮人] 当前等级未搜到野蛮人，降级重试 ({attempt + 1}/3)...")
                self._step_down_search_level(after_frame, search_hit, POS_TAB_BARBARIAN)

            if not searched:
                self._dismiss_popups_safely(2)
                continue

            # Let pan settle, then try exact screen center (640, 360) and fallbacks to open Attack popup
            self._sleep(0.35)
            atk: Optional[MatchResult] = None
            for pt in (POS_MAP_CENTER, (640, 320), (640, 390)):
                self._tap_ref(*pt, wait_after=1.0)
                atk = self._find_and_tap_button(
                    ocr_pattern=r"(?:攻击|\bAttack\b)",
                    templates=("attack_button.png",),
                    tpl_threshold=0.72,
                    roi_1280=ROI_NODE_ACTION,
                    timeout=1.6,
                    wait_after=1.1,
                    label="攻击",
                )
                if atk is not None:
                    break
            if atk is None:
                self._log("WARN", "[打野蛮人] 未检测到【攻击/Attack】按钮，尝试下一轮。")
                continue

            # Check insufficient AP / action points
            frame_chk = self._capture()
            chk_items = self._ocr_items(frame_chk, roi_1280=(220, 100, 860, 500))
            self._check_safety_guards(frame_chk, chk_items)
            if self._find_regex_in_items(chk_items, r"行动力不足|补充行动力|Insufficient\s*Action|Not\s*Enough\s*AP"):
                self._log("WARN", "[打野蛮人] 行动力不足，结束本轮打野。")
                self._dismiss_popups_safely(2)
                break

            if self._is_all_armies_busy(frame_chk, chk_items):
                self._log("INFO", "[打野蛮人] 出征队列已满，结束本轮打野。")
                self._dismiss_popups_safely(2)
                break

            # Tap "New Troops / 创建部队"
            new_troop = self._find_and_tap_button(
                ocr_pattern=r"(?:创建部队|新建部队|New\s*Troops?)",
                templates=("new_troops_button.png",),
                tpl_threshold=0.72,
                roi_1280=ROI_NEW_TROOPS,
                timeout=3.0,
                wait_after=1.1,
                label="创建部队",
            )
            if new_troop is None:
                self._log("INFO", "[打野蛮人] 未检测到【创建部队/New Troops】（可能队列已满），结束本轮。")
                self._dismiss_popups_safely(2)
                break

            # Tap "March / 行军 / 出征"
            march = self._find_and_tap_button(
                ocr_pattern=r"(?:行军|出征|出发|\bMarch\b)",
                templates=("troops_match_button.png",),
                tpl_threshold=0.72,
                roi_1280=ROI_MARCH_BTN,
                timeout=3.0,
                wait_after=1.2,
                label="行军",
                fallback_pos=POS_FALLBACK_MARCH,
            )
            if march is not None:
                dispatched += 1
                self._log("SUCCESS", f"[打野蛮人] 已派出第 {dispatched} 队攻打野蛮人！")

        return dispatched

    def _ring_search_roi(self) -> tuple[int, int, int, int]:
        """1280x720 ROI covering both the city playfield and the bottom building action bar (y=120..715).

        In Rise of Kingdoms, tapping ANY building (even near the top of the screen like y=260)
        pops up the action bar (Info / green-hex Upgrade / etc.) near the bottom center (y≈540..690).
        Never crop off the bottom area based on the pinned building's Y coordinate.
        """
        return (140, 120, 1000, 595)

    def _find_green_hex_upgrade(
        self,
        frame: np.ndarray,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        require_arrow: bool = True,
    ) -> Optional[MatchResult]:
        """Locate the GREEN HEXAGON button with an upward arrow (RoK building action bar 'Upgrade').

        Pure colour/shape detection so it survives client updates and language differences:
        convex green hexagon/round button with an interior bright/contrasting upward arrow,
        preferring RoK's bottom building action bar.
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return None
        h, w = frame.shape[:2]
        roi = self._scale_roi(frame, roi_1280 or self._ring_search_roi())
        rx, ry = max(0, roi.x), max(0, roi.y)
        rw, rh = min(w - rx, roi.w), min(h - ry, roi.h)
        if rw < 10 or rh < 10:
            return None
        sub = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (30, 75, 85), (92, 255, 255))
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        # Interior arrow can be crisp white, off-white, pale mint-green, or pale yellow
        white_or_pale = cv2.inRange(hsv, (0, 0, 165), (179, 135, 255))
        non_green_bright = cv2.bitwise_and(
            cv2.bitwise_not(green), cv2.inRange(hsv, (0, 0, 145), (179, 255, 255))
        )
        arrow_mask = cv2.bitwise_or(white_or_pale, non_green_bright)

        s = min(w / float(REF_W), h / float(REF_H))
        s2 = (w / float(REF_W)) * (h / float(REF_H))
        # Reject tiny floating green icons (e.g. ~36x36 Academy '灌溉' research badge, ~1300 px^2)
        # while keeping real building-ring upgrade hexagons (~64..120px, >=2400 px^2).
        min_dim, max_dim = 52 * s, 135 * s
        min_area, max_area = 2400 * s2, 16000 * s2
        erode_k = max(3, int(round(3 * s))) | 1
        erode_kernel = np.ones((erode_k, erode_k), np.uint8)
        contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[MatchResult] = None
        best_score = -1e9
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if not (min_dim <= cw <= max_dim and min_dim <= ch <= max_dim):
                continue
            box_area = float(cw * ch)
            if box_area < min_area or box_area > max_area:
                continue
            aspect = cw / float(ch)
            if not 0.68 <= aspect <= 1.45:
                continue
            # Convex hull solidity check rejects irregular city grass/trees
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or (cv2.contourArea(cnt) / hull_area) < 0.74:
                continue
            filled = np.zeros_like(green)
            cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)
            fill_ratio = cv2.countNonZero(filled) / box_area
            if fill_ratio < 0.52:
                continue

            arrow_ratio = 0.0
            upward = 0.0
            if require_arrow:
                # Erode interior so bright outer rim/glow or adjacent walls don't fake an arrow
                eroded = cv2.erode(filled, erode_kernel, iterations=1)
                eroded_count = cv2.countNonZero(eroded)
                if eroded_count <= 0:
                    continue
                inner = cv2.bitwise_and(arrow_mask, eroded)
                arrow_ratio = cv2.countNonZero(inner) / float(eroded_count)
                if arrow_ratio < 0.025 or arrow_ratio > 0.68:
                    continue
                ys, xs = np.nonzero(inner)
                if xs.size == 0:
                    continue
                if abs(float(np.mean(xs)) - (x + cw / 2.0)) > 0.34 * cw:
                    continue
                upward = float(np.mean(ys < (y + ch / 2.0))) - 0.5

            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            poly_bonus = 0.20 if 5 <= len(approx) <= 10 else 0.0
            cx, cy = rx + x + cw // 2, ry + y + ch // 2
            # Strongly prefer buttons in RoK's bottom building action bar (y >= 60% of screen height)
            bottom_bonus = 0.60 if cy >= int(0.60 * h) else 0.0
            score = fill_ratio + min(arrow_ratio, 0.25) * 2.0 + upward * 0.4 + poly_bonus + bottom_bonus
            if score > best_score:
                best_score = score
                conf = float(max(0.0, min(1.0, 0.52 + fill_ratio * 0.28 + min(arrow_ratio, 0.25))))
                best = MatchResult(
                    found=True,
                    rect=Rect(rx + x, ry + y, cw, ch),
                    confidence=conf,
                    text="",
                    label="绿色六边形升级按钮",
                )
        return best

    def _find_green_hex_beside_info(self, frame: np.ndarray) -> Optional[MatchResult]:
        """If the blue Info (i) action button is visible, look specifically to its right for the green hexagon."""
        info_hit = self._match_templates(
            frame,
            ("building_info_button.png", "building_info_button_2.png"),
            threshold=0.68,
            roi_1280=(140, 380, 1000, 330),
        )
        if info_hit is None or info_hit.center is None:
            return None
        h, w = frame.shape[:2]
        icx_ref = int(round(info_hit.center[0] * REF_W / float(w)))
        icy_ref = int(round(info_hit.center[1] * REF_H / float(h)))
        search_roi = (
            max(0, icx_ref + 20),
            max(120, icy_ref - 80),
            min(REF_W - max(0, icx_ref + 20), 260),
            min(REF_H - max(120, icy_ref - 80), 160),
        )
        if search_roi[2] < 30 or search_roi[3] < 30:
            return None
        return self._find_green_hex_upgrade(frame, roi_1280=search_roi, require_arrow=False)

    def _open_selected_building_upgrade_modal(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """When a building is selected in Home City (action bar visible), tap the GREEN HEXAGON up-arrow button."""
        # 1. Primary: green hexagon with upward arrow anywhere in city + bottom action bar
        hex_hit = self._find_green_hex_upgrade(frame)
        if hex_hit is not None and hex_hit.center is not None:
            self._emit_frame(frame, [hex_hit])
            self.driver.tap(hex_hit.center[0], hex_hit.center[1], jitter=3)
            self._log(
                "INFO",
                f"[建筑升级] 点击绿色六边形升级按钮 ({hex_hit.center[0]}, {hex_hit.center[1]})，正在打开升级面板...",
            )
            self._sleep(1.2)
            return True

        # 2. Secondary: blue Info (i) icon detected -> locate green hexagon directly to its right
        side_hit = self._find_green_hex_beside_info(frame)
        if side_hit is not None and side_hit.center is not None:
            self._emit_frame(frame, [side_hit])
            self.driver.tap(side_hit.center[0], side_hit.center[1], jitter=3)
            self._log(
                "INFO",
                f"[建筑升级] 在建筑详情图标右侧命中绿色升级按钮 ({side_hit.center[0]}, {side_hit.center[1]})，正在打开升级面板...",
            )
            self._sleep(1.2)
            return True

        # 3. Fallback: short floating 'Upgrade / 升级' label under the action bar button
        ring_items = self._filter_items_in_roi(frame, items, roi_1280=self._ring_search_roi())
        upg_ring = self._find_regex_in_items(
            [it for it in ring_items if len(self._normalize_ocr_text(it.text)) <= 8],
            r"^(?:升级|Upgrade)$",
        )
        if upg_ring is not None and upg_ring.center is not None:
            self._emit_frame(frame, [upg_ring])
            self.driver.tap(upg_ring.center[0], upg_ring.center[1], jitter=3)
            self._log("INFO", f"[建筑升级] 点击建筑操作栏文字【{upg_ring.text}】，正在打开升级面板...")
            self._sleep(1.2)
            return True

        return False

    def _is_upgrade_modal_open(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """Determine whether the full-screen Building Upgrade modal (not just the city ring) is open."""
        state, _ = self.detect_gui_state(frame)
        if state == "WINDOW":
            return True
        if self._match_templates(
            frame, ("upgrade_button.png", "go_btn.png", "speed_up_button.png"), threshold=0.74
        ) is not None:
            return True
        # Modal-specific cues (requirements header, prerequisite GO button on right, or bottom Upgrade button)
        if self._find_regex_in_items(
            items,
            r"Requirements?|Power\s*\+|前置|升级条件|建筑升级|立即完成|Instant\s*Upgrade|Upgrade\s+to\s+Lv",
        ) is not None:
            return True
        return False

    def _find_quest_building_go(self, frame: np.ndarray, items: list[MatchResult]) -> Optional[MatchResult]:
        """Inside Quests -> Main tab, prefer a GO button on a row mentioning Upgrade/Build/City Hall."""
        go_candidates = [
            it
            for it in self._filter_items_in_roi(frame, items, roi_1280=(740, 120, 440, 520))
            if self._find_regex_in_items([it], r"(?:前往|\bGo\b)") is not None
        ]
        # Also try cyan GO template if OCR missed tiny 'GO'
        if not go_candidates:
            tpl_go = self._match_templates(
                frame, ("go_btn.png",), threshold=0.74, roi_1280=(740, 120, 440, 520)
            )
            if tpl_go is not None:
                return tpl_go
            return None

        # Match GO button vertically aligned with a building/upgrade quest description
        h = frame.shape[0]
        row_tol = max(35, int(round(60 * h / float(REF_H))))
        desc_items = self._filter_items_in_roi(frame, items, roi_1280=(180, 120, 620, 520))
        for desc in desc_items:
            if desc.center is None:
                continue
            if self._find_regex_in_items(
                [desc],
                r"Upgrade|Build|City\s*Hall|Wall|Academy|Hospital|Tavern|Farm|Lumber|Quarry|Goldmine|Level|Lv\.?|升级|建造|市政厅|城墙|学院",
            ):
                for go_it in go_candidates:
                    if go_it.center is not None and abs(go_it.center[1] - desc.center[1]) <= row_tol:
                        return go_it

        # Fallback: topmost GO button (usually Main Quest at the top of Quests tab)
        go_candidates.sort(key=lambda it: it.center[1] if it.center else 9999)
        return go_candidates[0]

    def _recenter_home_city(self, reason: str = "") -> None:
        """Toggle out to World Map and back into Home City to reset camera pan to canonical center."""
        self._dismiss_popups_safely(2)
        frame = self._capture()
        state, hit = self.detect_gui_state(frame)
        if state != "HOME":
            self._ensure_home_city()
            frame = self._capture()
            state, hit = self.detect_gui_state(frame)
            if state != "HOME":
                return
        tag = f"[{reason}] " if reason else "[视角复位] "
        self._log("INFO", f"{tag}切换野外再返回主城，以恢复默认居中视角（避免点击后镜头偏移）...")
        if hit is not None and hit.center is not None:
            self.driver.tap(hit.center[0], hit.center[1], jitter=4)
            self._sleep(1.8)
        else:
            self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=1.8)
        if self._ensure_home_city():
            self._camera_dirty = False
            self._cam_dx = 0.0
            self._cam_dy = 0.0
            self._canonical_home_frame = self._capture()

    def _ensure_canonical_view(self, reason: str = "", force: bool = False) -> None:
        """Reset camera to canonical Home City center if a prior building tap may have auto-panned it."""
        if force or getattr(self, "_camera_dirty", False):
            self._recenter_home_city(reason=reason)

    def _sync_camera_offset_from_canonical(self, reason: str = "") -> bool:
        """Measure current camera offset against _canonical_home_frame via ORB without toggling MAP<->HOME.

        Returns True when (_cam_dx, _cam_dy) is refreshed with high confidence (inliers >= 15).
        """
        canon = getattr(self, "_canonical_home_frame", None)
        if canon is None:
            return False
        cur = self._capture()
        res = self._measure_camera_shift(canon, cur, min_inliers=15)
        if res is None:
            return False
        real_dx, real_dy, inliers = res
        self._cam_dx = real_dx
        self._cam_dy = real_dy
        self._camera_dirty = False
        tag = f"[{reason}] " if reason else "[视角同步] "
        self._log(
            "INFO",
            f"{tag}已通过 ORB 直接测得当前镜头偏移 ({real_dx:+.1f}, {real_dy:+.1f}) [inliers={inliers}]，跳过切图复位。",
        )
        return True

    def _build_camera_mask(
        self,
        shape_hw: tuple[int, int],
        extra_exclude_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Binary mask (255 = static city map, 0 = HUD / dynamic overlay) for ORB tracking."""
        h, w = shape_hw
        sx, sy = w / float(REF_W), h / float(REF_H)
        mask = np.full((h, w), 255, dtype=np.uint8)
        for x, y, rw, rh in self._CAM_MASK_EXCLUDE_1280:
            x0, y0 = max(0, int(x * sx)), max(0, int(y * sy))
            x1, y1 = min(w, int((x + rw) * sx)), min(h, int((y + rh) * sy))
            mask[y0:y1, x0:x1] = 0
        if extra_exclude_rect is not None:
            ex, ey, ew, eh = extra_exclude_rect
            x0, y0 = max(0, int(ex * sx)), max(0, int(ey * sy))
            x1, y1 = min(w, int((ex + ew) * sx)), min(h, int((ey + eh) * sy))
            mask[y0:y1, x0:x1] = 0
        return mask

    def _wait_camera_settled(
        self,
        max_wait: float = 1.2,
        poll_interval: float = 0.16,
        diff_threshold: float = 2.8,
    ) -> np.ndarray:
        """Poll frames until the city map stops coasting after a drag/auto-pan animation."""
        import cv2
        import time

        prev = self._capture()
        mask = self._build_camera_mask(prev.shape[:2])
        prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            self._sleep(poll_interval)
            cur = self._capture()
            cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(prev_g, cur_g)
            mean_diff = float(diff[mask > 0].mean()) if np.any(mask > 0) else float(diff.mean())
            if mean_diff < diff_threshold:
                return cur
            prev, prev_g = cur, cur_g
        return prev

    def _measure_camera_shift(
        self,
        before: np.ndarray,
        after: np.ndarray,
        extra_exclude_rect: Optional[tuple[int, int, int, int]] = None,
        min_inliers: int = 15,
    ) -> Optional[tuple[float, float, int]]:
        """Estimate true screen translation (real_dx, real_dy, inliers) in 1280x720 ref px using masked ORB.

        Returns None when confidence is too low. Positive real_dx = map moved RIGHT; positive real_dy = DOWN.
        """
        import cv2

        if before is None or after is None or before.shape != after.shape:
            return None
        h, w = before.shape[:2]
        mask = self._build_camera_mask((h, w), extra_exclude_rect=extra_exclude_rect)
        g1 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=1200, fastThreshold=12)
        kp1, des1 = orb.detectAndCompute(g1, mask)
        kp2, des2 = orb.detectAndCompute(g2, mask)
        if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
            return None

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        pairs = bf.knnMatch(des1, des2, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < min_inliers:
            return None

        dxs = np.array([kp2[m.trainIdx].pt[0] - kp1[m.queryIdx].pt[0] for m in good], dtype=np.float32)
        dys = np.array([kp2[m.trainIdx].pt[1] - kp1[m.queryIdx].pt[1] for m in good], dtype=np.float32)
        med_dx = float(np.median(dxs))
        med_dy = float(np.median(dys))

        dist = np.hypot(dxs - med_dx, dys - med_dy)
        inlier_mask = dist <= 8.0 * (w / float(REF_W))
        inliers = int(inlier_mask.sum())
        if inliers < min_inliers:
            return None

        real_dx = float(np.median(dxs[inlier_mask])) * (REF_W / float(w))
        real_dy = float(np.median(dys[inlier_mask])) * (REF_H / float(h))
        return real_dx, real_dy, inliers

    def _bring_point_to_safe_center(
        self,
        pos_1280: tuple[float, float],
        max_steps: int = 2,
        reason: str = "",
        extra_exclude_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        """Actively pan Home City so `pos_1280` lands inside _SAFE_TAP_RECT_1280, returning its measured new position."""
        tx, ty = float(pos_1280[0]), float(pos_1280[1])
        x0, y0, x1, y1 = self._SAFE_TAP_RECT_1280
        target_x, target_y = self._SAFE_CENTER_TARGET_1280
        tag = f"[{reason}] " if reason else "[主动居中] "

        for step in range(max_steps):
            if x0 <= tx <= x1 and y0 <= ty <= y1:
                return int(round(tx)), int(round(ty))

            want_dx = target_x - tx
            want_dy = target_y - ty
            swipe_dx = max(-320.0, min(320.0, want_dx))
            swipe_dy = max(-260.0, min(260.0, want_dy))
            if abs(swipe_dx) < 35 and abs(swipe_dy) < 35:
                break

            before = self._capture()
            h, w = before.shape[:2]
            sx, sy = 640.0, 380.0
            ex = max(180.0, min(1100.0, sx + swipe_dx))
            ey = max(140.0, min(560.0, sy + swipe_dy))

            self._log(
                "INFO",
                f"{tag}目标 ({int(tx)}, {int(ty)}) 靠近边缘，主动拖动镜头第 {step + 1}/{max_steps} 步 "
                f"({int(ex - sx):+d}, {int(ey - sy):+d})...",
            )
            self.driver.swipe(
                int(sx * w / REF_W),
                int(sy * h / REF_H),
                int(ex * w / REF_W),
                int(ey * h / REF_H),
                450,
            )
            self._camera_dirty = True
            after = self._wait_camera_settled(max_wait=1.2)
            res = self._measure_camera_shift(before, after, extra_exclude_rect=extra_exclude_rect)
            if res is None:
                self._log("WARN", f"{tag}ORB 特征匹配置信度不足，放弃推算并准备复位视角。")
                return None

            real_dx, real_dy, inliers = res
            tx += real_dx
            ty += real_dy
            self._cam_dx += real_dx
            self._cam_dy += real_dy
            self._log(
                "INFO",
                f"{tag}实测画面位移 ({real_dx:+.1f}, {real_dy:+.1f}) [inliers={inliers}] -> "
                f"新目标坐标 ({int(round(tx))}, {int(round(ty))})",
            )

            if abs(real_dx) < 12.0 and abs(real_dy) < 12.0:
                self._log("INFO", f"{tag}已接近主城边界（实测几乎无位移），停止继续拖动。")
                break

        return int(round(max(20.0, min(REF_W - 20.0, tx)))), int(round(max(20.0, min(REF_H - 20.0, ty))))

    def _tap_calibrated_building(
        self,
        pos: tuple[int, int],
        reason: str = "",
        wait_after: float = 1.0,
        jitter: int = 3,
        center_first: bool = True,
    ) -> tuple[int, int]:
        """Tap a calibrated building coordinate, actively dragging edge targets into the safe center first."""
        self._ensure_canonical_view(reason=reason)
        tap_x, tap_y = pos
        if center_first:
            moved = self._bring_point_to_safe_center(pos, max_steps=2, reason=reason)
            if moved is None:
                self._recenter_home_city(reason=reason)
                tap_x, tap_y = pos
            else:
                tap_x, tap_y = moved
        pt = self._tap_ref(tap_x, tap_y, wait_after=wait_after, jitter=jitter)
        self._camera_dirty = True
        return pt

    def _find_prereq_go_button(self, frame: np.ndarray, items: list[MatchResult]) -> Optional[MatchResult]:
        """Locate the prerequisite '前往 / GO' button inside the Building Upgrade modal.

        Uses 3 tiers so Chinese UI and deep prerequisite chains don't stall:
        1. `go_btn.png` template (English client)
        2. Low-confidence bilingual OCR (`前往|去升级|去建造|Go`, min_conf=0.28)
        3. Upper-right small cyan button detector when no Speed Up is present and prerequisites are unmet
        """
        roi_prereq = (640, 130, 580, 490)
        go_hit = self._match_templates(frame, ("go_btn.png",), threshold=0.72, roi_1280=roi_prereq)
        if go_hit is not None:
            return go_hit

        go_re = r"(?:前往|去升级|去建造|\bGo\b)"
        go_exclude = r"获取|购买|Get|Buy|Speed|加速"

        def _pick_topmost_go(cands: list[MatchResult]) -> Optional[MatchResult]:
            matched = [
                it
                for it in cands
                if it.center is not None
                and self._normalize_ocr_text(it.text)
                and not re.search(go_exclude, self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
                and re.search(go_re, self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
            ]
            if not matched:
                return None
            return min(matched, key=lambda it: it.center[1] if it.center is not None else 9999)

        prereq_items = self._filter_items_in_roi(frame, items, roi_1280=roi_prereq)
        hit = _pick_topmost_go(prereq_items)
        if hit is not None:
            return hit

        # Dedicated lower-confidence OCR pass for blue-on-cyan "前往" / "GO" text
        low_items = self._ocr_items(frame, roi_1280=roi_prereq, min_conf=0.28)
        hit = _pick_topmost_go(low_items)
        if hit is not None:
            return hit

        # Cyan small-button fallback in upper-right prerequisite column (exclude Speed Up rows)
        speed_in_list = self._find_regex_in_items(prereq_items + low_items, r"加速|Speed\s*Up|升级中|Upgrading")
        if speed_in_list is None:
            has_req_cue = (
                self._find_regex_in_items(items, r"前置|条件|需要|Requirements?|Lv\.?\s*\d+|等级")
                is not None
            )
            bottom_upg_cyan = self._find_cyan_action_button(
                frame, roi_1280=(600, 480, 560, 210), label="bottom_upgrade_check"
            )
            if has_req_cue or bottom_upg_cyan is None:
                cyan_go = self._find_cyan_action_button(
                    frame,
                    roi_1280=(820, 175, 380, 305),
                    min_w_1280=42,
                    max_w_1280=175,
                    min_h_1280=20,
                    max_h_1280=68,
                    label="青色前往按钮",
                    prefer_top=True,
                )
                if cyan_go is not None:
                    return cyan_go

        return None

    _BUILDER_HUT_NAMES: tuple[str, ...] = ("工人小屋", "建筑工人小屋", "Builder's Hut")

    def _get_builder_hut_anchor(self) -> Optional[dict]:
        """Locate saved Builder's Hut coordinate/anchor from the current Governor profile."""
        prof = getattr(self, "current_profile", None)
        if prof is None:
            return None
        for name in self._BUILDER_HUT_NAMES:
            if hasattr(prof, "first_anchor"):
                anc = prof.first_anchor(name)
                if anc is not None:
                    return anc
            pt = prof.first_pos(name)
            if pt is not None:
                return {"view": "center", "x": pt[0], "y": pt[1], "dx": 0.0, "dy": 0.0, "zoom": 0}
        return None

    def _is_builder_management_modal_open(self, frame: np.ndarray) -> bool:
        """True only when the real '建筑工人管理' (Builder Management) modal is open."""
        items = self._ocr_items(frame, roi_1280=(420, 40, 440, 90), min_conf=0.35)
        return self._find_regex_in_items(items, r"建筑工人管理|Builder\s*Management|Builders?") is not None

    def _parse_builder_status_from_ocr(self, items: list[MatchResult]) -> Optional[bool]:
        """Parse ONLY the inside of the '建筑工人管理' modal.

        Returns:
          - True:  at least one builder queue is confirmed IDLE
          - False: confirmed busy (no idle queue AND active building text, ignoring extra-builder lease timer)
          - None:  unrecognized / unclear
        """
        texts = [self._normalize_ocr_text(it.text) for it in items if it.text]
        if not texts:
            return None
        joined = " ".join(texts)

        # 1. Explicit idle indicators ("您的建造队列正处于空闲状态" + "建造" button)
        if re.search(r"空闲状态|正处于空闲|空闲|空閒|准备好了|准备开始新|\bIdle\b|ready\s*to\s*start", joined, re.I):
            return True
        if any(re.fullmatch(r"建造|Build", t, re.I) for t in texts):
            return True

        # 2. Strip the extra-builder rental countdown line ("额外建筑工人剩余时间：14:40:47")
        #    so it is NEVER mistaken for an active construction timer!
        filtered = [t for t in texts if not re.search(r"额外建筑工人|剩余时间|Extra\s*Builder", t, re.I)]
        filtered_joined = " ".join(filtered)

        # 3. Only declare all-busy if non-rental text explicitly shows active building/upgrading
        has_active_word = re.search(r"建造中|升级中|建设中|\bBuilding\b|\bUpgrading\b|前往|加速", filtered_joined, re.I)
        has_active_timer = re.search(r"\d{1,2}\s*[:：]\s*\d{2}\s*[:：]\s*\d{2}", filtered_joined)
        if has_active_word or has_active_timer:
            return False

        return None

    def _check_builder_hut_has_idle(self) -> bool:
        """Open Builder's Hut -> tap RIGHT pale-blue hammer/gear hex -> verify '建筑工人管理' modal.

        Conservative default: returns True (allow upgrade task to proceed) if the hut coordinate is
        missing, the hammer hex isn't found, or the modal fails to open / parse.
        """
        anchor = self._get_builder_hut_anchor()
        if anchor is None:
            self._log("INFO", "[建筑升级] 当前执政官档案未记录【工人小屋】坐标，跳过前置空闲检查并继续。")
            return True

        self._ensure_home_city()
        self._deselect_building()

        # 1) Tap Builder's Hut to open its 2-hex ring (left='i', right=hammer+gear)
        self._tap_calibrated_building(
            (int(anchor["x"]), int(anchor["y"])), reason="工人状态", wait_after=1.0
        )

        ring_frame = self._capture()
        # Only proceed if we actually have >= 2 pale-blue hexes (NEVER tap left 'i' info button!)
        hexes = sorted(self._find_pale_blue_hexes(ring_frame), key=lambda b: b[0])
        if len(hexes) < 2:
            # If tapping the floating '建造' bubble opened the management modal directly, parse it
            if self._is_builder_management_modal_open(ring_frame):
                items = self._ocr_items(ring_frame, roi_1280=(160, 120, 960, 500), min_conf=0.35)
                self._check_safety_guards(ring_frame, items)
                status = self._parse_builder_status_from_ocr(items)
                self._dismiss_popups_safely(2)
                self._deselect_building()
                if status is False:
                    self._log("INFO", "[建筑升级] 工人小屋显示所有工人均在建造中，跳过本轮建筑升级。")
                    return False
                return True
            self._log(
                "WARN",
                f"[建筑升级] 点击工人小屋后检测到 {len(hexes)} 个浅蓝六边形（需≥2个以锁定右侧锤子按钮），保守继续升级。",
            )
            self._deselect_building()
            return True

        # 2) Tap the RIGHTMOST pale-blue hexagon (hammer + gear icon)
        hx, hy, _hw, _hh = hexes[-1]
        self.driver.tap(hx, hy, jitter=5)
        self._sleep(0.8)

        # 3) Confirm the real '建筑工人管理' modal is open BEFORE reading any status text!
        modal_frame = self._capture()
        if not self._is_builder_management_modal_open(modal_frame):
            self._log("WARN", "[建筑升级] 未确认打开【建筑工人管理】弹窗，保守继续执行原升级逻辑。")
            self._dismiss_popups_safely(2)
            self._deselect_building()
            return True

        items = self._ocr_items(modal_frame, roi_1280=(160, 120, 960, 500), min_conf=0.35)
        self._check_safety_guards(modal_frame, items)
        status = self._parse_builder_status_from_ocr(items)

        # 4) Close modal cleanly (never Android BACK)
        self._dismiss_popups_safely(2)
        self._deselect_building()

        if status is False:
            self._log("INFO", "[建筑升级] 【建筑工人管理】显示所有工人均在建造中，跳过本轮建筑升级。")
            return False
        if status is True:
            self._log("INFO", "[建筑升级] 【建筑工人管理】确认存在空闲工人，继续执行建筑升级。")
            return True

        self._log("WARN", "[建筑升级] 【建筑工人管理】文案未能明确判定，保守继续执行原升级逻辑。")
        return True

    _UPGRADE_EXCLUDED_RE = re.compile(r"(?:城堡|箭塔|警戒塔|Castle|Watchtower)", re.I)

    def _is_excluded_upgrade_building(self, name: Optional[str]) -> bool:
        """True if building name is excluded from auto-upgrade (Castle / Watchtower)."""
        if not name:
            return False
        norm = self._normalize_ocr_text(name)
        if not norm or re.search(r"时代|Age", norm, re.I):
            return False
        return bool(self._UPGRADE_EXCLUDED_RE.search(norm))

    def _read_upgrade_modal_building_name(
        self, frame: np.ndarray, items: list[MatchResult]
    ) -> Optional[str]:
        """Read building name from the Upgrade modal header (excluding HUD age label)."""
        header_items = self._filter_items_in_roi(frame, items, roi_1280=(300, 60, 680, 130))
        for it in header_items:
            txt = self._normalize_ocr_text(it.text)
            if not txt or re.search(r"时代|Age", txt, re.I):
                continue
            for std_name in self._KNOWN_BUILDINGS:
                if std_name in txt:
                    return std_name
            if self._UPGRADE_EXCLUDED_RE.search(txt):
                return txt
        return None

    def task_upgrade_building(self) -> bool:
        """Multi-building prerequisite-aware upgrade (City Hall + other buildings) using green-hex detection."""
        self._set_task("自动建筑升级")
        self._log("INFO", ">>> 开始任务：自动建筑升级（主城 + 其他建筑并行升级 + 绿色六边形按钮 + 深层前置跳转）")

        if self.config.check_builder_hut_before_upgrade:
            idle_frame = self._capture()
            idle_bubbles = self._find_city_idle_bubbles(idle_frame)
            if "build" in idle_bubbles:
                ibx, iby = idle_bubbles["build"]
                self._log("INFO", f"[建筑升级] 主城检测到【建造】空闲气泡 ({ibx}, {iby})，确认有空闲建筑队列，直接进入升级流程。")
            elif not self._check_builder_hut_has_idle():
                self.last_upgraded_count = 0
                return False

        self._ring_anchor = None
        self.last_upgraded_count = 0
        targets = self._get_effective_upgrade_positions()
        max_starts = max(1, self.config.upgrade_attempts)
        upgraded_count = 0
        queue_full = False
        camera_panned = False

        def _has_ring_upgrade_cue(f: np.ndarray, items_list: list[MatchResult]) -> bool:
            if self._find_green_hex_upgrade(f) is not None:
                return True
            if self._find_green_hex_beside_info(f) is not None:
                return True
            ring_items = self._filter_items_in_roi(f, items_list, roi_1280=self._ring_search_roi())
            return (
                self._find_regex_in_items(
                    [it for it in ring_items if len(self._normalize_ocr_text(it.text)) <= 8],
                    r"^(?:升级|Upgrade|详情|信息|装扮|Info|Style)$",
                )
                is not None
            )

        def _has_ring_busy_cue(f: np.ndarray, items_list: list[MatchResult]) -> Optional[MatchResult]:
            tpl_busy = self._match_templates(
                f, ("speed_up_button.png",), threshold=0.74, roi_1280=self._ring_search_roi()
            )
            if tpl_busy is not None:
                return tpl_busy
            ring_items = self._filter_items_in_roi(f, items_list, roi_1280=self._ring_search_roi())
            return self._find_regex_in_items(ring_items, r"加速|Speed\s*Up|升级中|Upgrading")

        def _traverse_upgrade_chain(initial_label: str) -> str:
            nonlocal camera_panned
            go_hops = 0
            max_go_hops = 8
            just_jumped_go = False
            pan_waits = 0

            for _depth in range(20):
                frame2 = self._capture()
                items2 = self._ocr_items(frame2)
                self._check_safety_guards(frame2, items2)

                # If we just landed on a building action bar (modal NOT open yet), tap the green hexagon Upgrade button
                if not self._is_upgrade_modal_open(frame2, items2):
                    ring_bname = self._read_selected_building_name(frame2, items2)
                    if self._is_excluded_upgrade_building(ring_bname):
                        self._log(
                            "INFO",
                            f"[建筑升级 {initial_label}] 识别到建筑【{ring_bname}】（已排除城堡/箭塔），跳过升级。",
                        )
                        self._deselect_building()
                        return "skip_building"
                    if self._open_selected_building_upgrade_modal(frame2, items2):
                        just_jumped_go = False
                        pan_waits = 0
                        continue

                    # Handle unbuilt prerequisite ("建造 / Build") if GO jumped to an empty building slot
                    if just_jumped_go:
                        ring_items = self._filter_items_in_roi(frame2, items2, roi_1280=self._ring_search_roi())
                        build_hit = self._find_regex_in_items(
                            [it for it in ring_items if len(self._normalize_ocr_text(it.text)) <= 8],
                            r"^(?:建造|Build)$",
                        )
                        if build_hit is not None and build_hit.center is not None:
                            self._emit_frame(frame2, [build_hit])
                            self.driver.tap(build_hit.center[0], build_hit.center[1], jitter=3)
                            self._log("INFO", f"[建筑升级 {initial_label}] 前置建筑尚未建造，点击【{build_hit.text}】...")
                            just_jumped_go = False
                            pan_waits = 0
                            self._sleep(1.2)
                            continue

                    ring_busy = _has_ring_busy_cue(frame2, items2)
                    if ring_busy is not None:
                        self._log(
                            "INFO",
                            f"[建筑升级 {initial_label}] 该建筑操作栏显示【{ring_busy.text or ring_busy.label}】（升级中），尝试下一座建筑。",
                        )
                        return "skip_building"

                    # Camera pan across city after tapping GO can take >1.5s: wait briefly before giving up
                    if just_jumped_go and pan_waits < 2:
                        pan_waits += 1
                        self._sleep(0.55)
                        continue

                    # Report non-HUD OCR texts (below y=110) so top resource bar doesn't hide action bar text
                    body_items = self._filter_items_in_roi(frame2, items2, roi_1280=(0, 110, REF_W, REF_H - 110))
                    seen_body = [self._normalize_ocr_text(it.text) for it in body_items if it.text.strip()][:12]
                    seen_all = [self._normalize_ocr_text(it.text) for it in items2 if it.text.strip()][:8]
                    seen_show = seen_body or seen_all
                    self._log(
                        "WARN",
                        f"[建筑升级 {initial_label}] 未找到绿色六边形升级按钮，无法打开升级面板"
                        + (f"（主画面文字: {', '.join(seen_show)}）" if seen_show else "。"),
                    )
                    return "not_found"

                just_jumped_go = False
                pan_waits = 0

                # --- Inside Upgrade Modal ---
                modal_bname = self._read_upgrade_modal_building_name(frame2, items2)
                if self._is_excluded_upgrade_building(modal_bname):
                    self._log(
                        "INFO",
                        f"[建筑升级 {initial_label}] 升级面板识别到【{modal_bname}】（已排除城堡/箭塔），关闭弹窗并跳过升级。",
                    )
                    self._dismiss_popups_safely(2)
                    return "skip_building"
                # Priority B: Missing prerequisite ("前往 / GO") -> jump to prerequisite building!
                go_hit = self._find_prereq_go_button(frame2, items2)
                if go_hit is not None and go_hit.center is not None:
                    if go_hops >= max_go_hops:
                        self._log(
                            "WARN",
                            f"[建筑升级 {initial_label}] 连续前置跳转已达 {max_go_hops} 层上限，跳过该建筑以防死循环。",
                        )
                        self._dismiss_popups_safely(2)
                        return "skip_building"
                    go_hops += 1
                    self._emit_frame(frame2, [go_hit])
                    self.driver.tap(go_hit.center[0], go_hit.center[1], jitter=4)
                    self._ring_anchor = (640, 360)
                    camera_panned = True
                    just_jumped_go = True
                    self._log(
                        "INFO",
                        f"[建筑升级 {initial_label}] 检测到前置建筑未达标（第 {go_hops} 层前置），点击【前往/GO】({go_hit.center[0]}, {go_hit.center[1]}) 跳转...",
                    )
                    self._sleep(1.5)
                    continue

                # Priority C1: All builder queues are full -> stop immediately
                modal_items = self._filter_items_in_roi(frame2, items2, roi_1280=(420, 140, 800, 540))
                full_hit = self._find_regex_in_items(
                    modal_items,
                    r"队列已满|第二建造队列?|Queue\s*Full|2nd\s*Builder|Builder.*Busy|Recruit.*Builder",
                )
                if full_hit is not None:
                    self._log(
                        "WARN",
                        f"[建筑升级 {initial_label}] 检测到【{full_hit.text}】（建造队列已满），结束本轮升级。",
                    )
                    self._dismiss_popups_safely(2)
                    return "queue_full"

                # Priority C2: This building is already upgrading or lacks resources -> try next building!
                busy_tpl = self._match_templates(
                    frame2, ("speed_up_button.png",), threshold=0.74, roi_1280=(480, 150, 740, 520)
                )
                busy_hit = busy_tpl or self._find_regex_in_items(
                    modal_items,
                    r"升级中|建造中|加速|Speed\s*Up|Upgrading|资源不足|Insufficient\s*Resource|Not\s*Enough|Buy\s*Now",
                )
                if busy_hit is not None:
                    self._log(
                        "WARN",
                        f"[建筑升级 {initial_label}] 检测到【{busy_hit.text or busy_hit.label}】（该建筑升级中或资源不足），关闭弹窗尝试下一座建筑。",
                    )
                    self._dismiss_popups_safely(2)
                    return "skip_building"

                # Priority D: Click normal Upgrade button (NEVER Instant Upgrade / gem button!)
                upg_hit = self._match_templates(
                    frame2, ("upgrade_button.png",), threshold=0.72, roi_1280=(320, 420, 840, 260)
                )
                if upg_hit is None:
                    upg_roi_items = self._filter_items_in_roi(frame2, items2, roi_1280=(320, 420, 840, 260))
                    upg_candidates = [
                        it
                        for it in upg_roi_items
                        if it.center is not None
                        and re.search(r"(?:升级|\bUpgrade\b)", self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
                        and not re.search(
                            r"Instant|立即|宝石|\bGem", self._normalize_ocr_text(it.text), flags=re.IGNORECASE
                        )
                    ]
                    if upg_candidates:
                        # Normal Upgrade button sits to the right of Instant Upgrade
                        upg_hit = max(upg_candidates, key=lambda it: it.center[0] if it.center is not None else -1)
                if upg_hit is None:
                    upg_hit = self._find_cyan_action_button(
                        frame2, roi_1280=(600, 440, 560, 230), label="面板升级按钮"
                    )

                if upg_hit is not None and upg_hit.center is not None:
                    self._emit_frame(frame2, [upg_hit])
                    self.driver.tap(upg_hit.center[0], upg_hit.center[1], jitter=4)
                    self._log(
                        "INFO",
                        f"[建筑升级 {initial_label}] 已点击面板内【升级/Upgrade】({upg_hit.center[0]}, {upg_hit.center[1]})，正在校验结果...",
                    )
                    self._sleep(1.3)

                    after_frame = self._capture()
                    after_items = self._ocr_items(after_frame, roi_1280=(220, 100, 860, 540))
                    self._check_safety_guards(after_frame, after_items)
                    q_blocked = self._find_regex_in_items(
                        after_items,
                        r"队列已满|招募|第二建造|Queue\s*Full|2nd\s*Builder|Recruit",
                    )
                    if q_blocked is not None:
                        self._log(
                            "WARN",
                            f"[建筑升级 {initial_label}] 点击升级后弹出【{q_blocked.text}】（队列已满），结束本轮升级。",
                        )
                        self._dismiss_popups_safely(3)
                        return "queue_full"
                    r_blocked = self._find_regex_in_items(
                        after_items,
                        r"资源不足|Insufficient|Not\s*Enough|Buy\s*Now",
                    )
                    if r_blocked is not None:
                        self._log(
                            "WARN",
                            f"[建筑升级 {initial_label}] 点击升级后弹出【{r_blocked.text}】（资源不足），尝试下一座建筑。",
                        )
                        self._dismiss_popups_safely(3)
                        return "skip_building"

                    # If the Upgrade modal did NOT close and didn't transition to Speed Up / Upgrading,
                    # don't falsely claim success (e.g. disabled Upgrade button with unmet prereqs)
                    if self._is_upgrade_modal_open(after_frame, after_items):
                        started_cue = self._find_regex_in_items(after_items, r"加速|升级中|Speed\s*Up|Upgrading")
                        if started_cue is None:
                            if self._find_prereq_go_button(after_frame, after_items) is not None and go_hops < max_go_hops:
                                self._log(
                                    "INFO",
                                    f"[建筑升级 {initial_label}] 点击升级后弹窗未关闭且发现前置【前往/GO】，继续跳转前置建筑...",
                                )
                                continue
                            self._log(
                                "WARN",
                                f"[建筑升级 {initial_label}] 点击升级后弹窗仍未关闭（可能前置未满足或按钮不可点），跳过该建筑。",
                            )
                            self._dismiss_popups_safely(2)
                            return "skip_building"

                    self._log("SUCCESS", f"[建筑升级 {initial_label}] 校验通过，已成功启动建筑升级！")
                    return "upgraded"

                seen_modal = [self._normalize_ocr_text(it.text) for it in items2 if it.text.strip()][:8]
                self._log(
                    "WARN",
                    f"[建筑升级 {initial_label}] 升级面板内未找到可点击的【升级/Upgrade】按钮"
                    + (f"（识别文字: {', '.join(seen_modal)}）" if seen_modal else "。"),
                )
                return "not_found"

            self._log("WARN", f"[建筑升级 {initial_label}] 连续跳转步数达到上限，跳过该建筑。")
            return "skip_building"

        # Initial frame inspection: check if an upgrade modal or building action bar is already open
        frame = self._capture()
        items = self._ocr_items(frame)
        self._check_safety_guards(frame, items)

        already_open = self._is_upgrade_modal_open(frame, items) or _has_ring_upgrade_cue(frame, items)
        if already_open:
            outcome = _traverse_upgrade_chain("当前界面")
            if outcome == "upgraded":
                upgraded_count += 1
                if self.config.enable_alliance_request:
                    self._sleep(0.6)
                    self._tap_visible_help_bubbles(max_taps=2, log_prefix="[建筑升级·联盟求助]")
            elif outcome == "queue_full":
                queue_full = True
            if not targets:
                self.last_upgraded_count = upgraded_count
                self._dismiss_popups_safely(2)
                return upgraded_count > 0

        if not targets and not self.config.upgrade_auto_scan:
            self._log(
                "WARN",
                "[建筑升级] 尚未指定目标建筑且未开启自动巡检！请点击【+ 添加升级建筑】或勾选「空队列时自动巡检当前视野内其他建筑」。",
            )
            return False

        for idx, (bx, by) in enumerate(targets):
            if upgraded_count >= max_starts or queue_full:
                break
            self._check_control()
            if idx > 0 and camera_panned:
                self._recenter_home_city()
                camera_panned = False
            self._ensure_home_city()
            try:
                self._ring_anchor = (bx, by)
                self._log("INFO", f"[建筑升级 目标#{idx + 1}/{len(targets)}] 点击指定建筑 ({bx}, {by})...")
                self._tap_calibrated_building((bx, by), reason="建筑升级", wait_after=1.1, jitter=4)

                # If a floating bubble absorbed the 1st tap, tap once more to select the building
                chk_frame = self._capture()
                chk_items = self._ocr_items(chk_frame)
                if (
                    not self._is_upgrade_modal_open(chk_frame, chk_items)
                    and not _has_ring_upgrade_cue(chk_frame, chk_items)
                    and _has_ring_busy_cue(chk_frame, chk_items) is None
                ):
                    self._log("INFO", f"[建筑升级 目标#{idx + 1}] 首次点击未弹出环形菜单（可能先收了气泡），再点一次...")
                    self._tap_ref(bx, by, wait_after=1.1, jitter=3)

                outcome = _traverse_upgrade_chain(f"目标#{idx + 1}")
                if outcome == "upgraded":
                    upgraded_count += 1
                    if self.config.enable_alliance_request:
                        self._sleep(0.6)
                        self._tap_visible_help_bubbles(max_taps=2, log_prefix=f"[建筑升级 目标#{idx + 1}·联盟求助]")
                    if upgraded_count < max_starts:
                        self._dismiss_popups_safely(2)
                elif outcome == "queue_full":
                    queue_full = True
                    break
                else:
                    self._dismiss_popups_safely(1)
            except _BotAborted:
                raise
            except Exception as exc:
                self._log(
                    "WARN",
                    f"[建筑升级 目标#{idx + 1}] 执行异常（{exc}），已跳过该建筑并尝试下一座...",
                )
                self._recover_between_tasks(f"建筑升级目标#{idx + 1}")

        # Phase 2 (Hybrid Mode): If queues are still free (or no targets pinned), auto-scan visible Home City grid
        if self.config.upgrade_auto_scan and upgraded_count < max_starts and not queue_full:
            all_scan_pts = self._build_city_scan_points(exclude_positions=targets)
            if all_scan_pts:
                start_offset = self._city_scan_cursor % len(all_scan_pts)
                rotated_pts = all_scan_pts[start_offset:] + all_scan_pts[:start_offset]
                self._log(
                    "INFO",
                    f"[建筑升级 · 自动巡检] 还有空闲建造队列（已启动 {upgraded_count}/{max_starts}），"
                    f"按安全网格逐个尝试当前主城视野内建筑（共 {len(rotated_pts)} 个点位，不拖动镜头）...",
                )
                for step_i, (sx, sy) in enumerate(rotated_pts, start=1):
                    if upgraded_count >= max_starts or queue_full:
                        break
                    self._check_control()
                    self._city_scan_cursor = (start_offset + step_i) % len(all_scan_pts)
                    if camera_panned:
                        self._recenter_home_city()
                        camera_panned = False
                    self._ensure_home_city()
                    try:
                        self._ring_anchor = (sx, sy)
                        self._tap_ref(sx, sy, wait_after=0.65, jitter=3)
                        chk_frame = self._capture()

                        # Fast safety/modal check (avoid OCR on empty grass!)
                        state_chk, win_hit = self.detect_gui_state(chk_frame)
                        if state_chk == "VERIFICATION" and win_hit is not None:
                            self._trigger_verification_pause(chk_frame, win_hit)
                            continue

                        has_hex = (
                            self._find_green_hex_upgrade(chk_frame) is not None
                            or self._find_green_hex_beside_info(chk_frame) is not None
                        )
                        is_upg_modal = False
                        if not has_hex and state_chk == "WINDOW":
                            chk_items = self._ocr_items(chk_frame)
                            self._check_safety_guards(chk_frame, chk_items)
                            is_upg_modal = self._is_upgrade_modal_open(chk_frame, chk_items)
                            if not is_upg_modal:
                                # Non-upgrade popup (e.g. Courier Station / Monument / Expedition) -> close safely
                                self._dismiss_popups_safely(1)
                                continue

                        if not has_hex and not is_upg_modal:
                            # Empty grass, maxed building, or already upgrading (no green hex) -> skip quickly!
                            continue

                        self._log(
                            "INFO",
                            f"[建筑升级 巡检#{step_i}/{len(rotated_pts)}] 在 ({sx}, {sy}) 检测到可升级建筑，正在尝试升级...",
                        )
                        outcome = _traverse_upgrade_chain(f"巡检#{step_i}")
                        if outcome == "upgraded":
                            upgraded_count += 1
                            if self.config.enable_alliance_request:
                                self._sleep(0.6)
                                self._tap_visible_help_bubbles(
                                    max_taps=2, log_prefix=f"[建筑升级 巡检#{step_i}·联盟求助]"
                                )
                            if upgraded_count < max_starts:
                                self._dismiss_popups_safely(2)
                        elif outcome == "queue_full":
                            queue_full = True
                            break
                        else:
                            self._dismiss_popups_safely(1)
                    except _BotAborted:
                        raise
                    except Exception as exc:
                        self._log(
                            "WARN",
                            f"[建筑升级 巡检#{step_i}] 执行异常（{exc}），已跳过该点位继续巡检...",
                        )
                        self._recover_between_tasks(f"建筑升级巡检#{step_i}")

        self.last_upgraded_count = upgraded_count
        self._dismiss_popups_safely(2)
        if upgraded_count == 0:
            self._log("WARN", "[建筑升级] 本轮未成功启动任何建筑升级（请核对上方日志原因）。")
        return upgraded_count > 0

    @staticmethod
    def _build_city_scan_points(
        exclude_positions: Sequence[tuple[int, int]] = (),
    ) -> list[tuple[int, int]]:
        """Build a staggered 22-point grid across the safe Home City playfield (1280x720), avoiding all HUD edges."""
        rows: list[tuple[int, tuple[int, ...]]] = [
            (195, (270, 415, 560, 705, 850, 995)),
            (305, (340, 485, 630, 775, 920)),
            (415, (270, 415, 560, 705, 850, 995)),
            (505, (340, 485, 630, 775, 920)),
        ]
        pts: list[tuple[int, int]] = []
        for y, xs in rows:
            for x in xs:
                if any(abs(x - ex) <= 55 and abs(y - ey) <= 55 for ex, ey in exclude_positions):
                    continue
                pts.append((x, y))
        return pts

    # --- Plan A: Automatic Academy Tech Research ---

    def _is_tech_branch_chooser_open(self, items: list[MatchResult]) -> bool:
        """True when Academy's 2-card chooser (Economic Tech vs Military Tech) is visible."""
        has_eco = self._find_regex_in_items(items, r"经济科技|经济|\bEconomic\b") is not None
        has_mil = self._find_regex_in_items(items, r"军事科技|军事|\bMilitary\b") is not None
        return has_eco and has_mil

    def _is_tech_detail_modal_open(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """True when a single technology's Research detail modal is open."""
        if self._is_tech_branch_chooser_open(items):
            return False
        modal_items = self._filter_items_in_roi(frame, items, roi_1280=(220, 90, 860, 580))
        if self._find_regex_in_items(
            modal_items,
            r"立即研究|Instant\s*Research|研究条件|研究时间|Research\s*Time|前置条件|Requirements?|Power\s*\+|战力\s*\+",
        ) is not None:
            return True
        lower_items = self._filter_items_in_roi(frame, items, roi_1280=(320, 420, 840, 260))
        return self._find_regex_in_items(lower_items, r"(?:研究|\bResearch\b)") is not None

    def _is_tech_tree_open(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """True when inside either Economic or Military tech tree screen."""
        tree_items = self._filter_items_in_roi(frame, items, roi_1280=(80, 110, 1120, 570))
        for it in tree_items:
            m = re.search(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", self._normalize_ocr_text(it.text))
            if m:
                curr, max_lv = int(m.group(1)), int(m.group(2))
                if 1 <= max_lv <= 10 and 0 <= curr <= max_lv:
                    return True
        state, _ = self.detect_gui_state(frame)
        if state == "WINDOW":
            return (
                self._find_regex_in_items(items, r"经济科技|军事科技|学院|科技|Economic|Military|Academy|Technology")
                is not None
            )
        return False

    def _find_blue_hex_research(self, frame: np.ndarray) -> Optional[MatchResult]:
        """Locate the pale-blue hexagon (flask) Research button.

        The ring buttons float around the selected building (mid-screen, NOT necessarily in the
        bottom bar) as evenly spaced hexagons: [Info(i)] [green Upgrade] [blue Flask]. The flask
        is pale/low-saturation, so anchor on the reliable green Upgrade hexagon and step one
        button pitch to the right, then verify the patch looks like a light-blue hexagon.
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return None
        green = self._find_green_hex_upgrade(frame, roi_1280=(0, 100, 1280, 620))
        if green is None or green.rect is None:
            return None
        h, w = frame.shape[:2]
        g = green.rect
        sc = min(w / float(REF_W), h / float(REF_H))
        pitch = int(round(135 * sc))  # fixed button pitch (detector may only catch the inner arrow)
        cx = g.x + g.w // 2 + pitch
        cy = g.y + g.h // 2
        half = int(round(42 * sc))
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        patch = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        bluish = cv2.inRange(hsv, (90, 25, 120), (130, 255, 255))
        if cv2.countNonZero(bluish) / float(bluish.size) < 0.25:
            return None
        return MatchResult(
            found=True,
            rect=Rect(cx - half, cy - half, 2 * half, 2 * half),
            confidence=0.7,
            text="",
            label="蓝色六边形研究按钮",
        )

    def _open_academy_research_panel(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """From a selected Academy's bottom action bar, tap the blue-flask Research button."""
        if self._is_tech_branch_chooser_open(items) or self._is_tech_tree_open(frame, items):
            return True

        roi_bar = self._ring_search_roi()
        # 1. MIT blue-flask Research icon template
        tpl_hit = self._match_templates(
            frame, ("tech_research_button.png",), threshold=0.72, roi_1280=roi_bar
        )
        if tpl_hit is not None and tpl_hit.center is not None:
            self._emit_frame(frame, [tpl_hit])
            self.driver.tap(tpl_hit.center[0], tpl_hit.center[1], jitter=3)
            self._log(
                "INFO",
                f"[自动科技] 模板命中学院【研究】图标 ({tpl_hit.center[0]}, {tpl_hit.center[1]})，正在进入科技界面...",
            )
            self._sleep(1.2)
            return True

        # 2. Colour/shape fallback: blue hexagon with white flask inside.
        #    NOTE: the floating "研究/Research" bubble over the Academy is NOT clickable
        #    (it is only a status indicator), so plain OCR text is never tapped.
        blue = self._find_blue_hex_research(frame)
        if blue is not None and blue.center is not None:
            self._emit_frame(frame, [blue])
            self.driver.tap(blue.center[0], blue.center[1], jitter=3)
            self._log(
                "INFO",
                f"[自动科技] 颜色识别命中蓝色六边形烧瓶按钮 ({blue.center[0]}, {blue.center[1]})，正在进入科技界面...",
            )
            self._sleep(1.2)
            return True

        return False

    def _find_upgradeable_tech_nodes(
        self, frame: np.ndarray, items: list[MatchResult]
    ) -> list[tuple[int, int, str]]:
        """Find visible non-maxed tech nodes (curr/max with curr < max), prioritizing bright unlocked nodes left-to-right."""
        import cv2

        h, w = frame.shape[:2]
        tree_items = self._filter_items_in_roi(frame, items, roi_1280=(80, 110, 1120, 570))
        candidates: list[tuple[int, int, int, str]] = []  # (locked_rank, cx, cy, label)
        has_hsv = frame is not None and frame.ndim == 3
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if has_hsv else None

        for it in tree_items:
            if it.center is None:
                continue
            norm = self._normalize_ocr_text(it.text)
            m = re.search(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", norm)
            if not m:
                continue
            curr, max_lv = int(m.group(1)), int(m.group(2))
            if not (1 <= max_lv <= 10 and 0 <= curr < max_lv):
                continue
            cx, cy = it.center
            if any(abs(cx - px) <= 45 and abs(cy - py) <= 45 for _, px, py, _ in candidates):
                continue

            # Sample a small patch slightly above the x/y badge to prefer vibrant unlocked tech icons over grey locked ones
            locked_rank = 0
            if hsv is not None:
                py0 = max(0, cy - int(round(48 * h / float(REF_H))))
                py1 = max(py0 + 1, min(h, cy - int(round(6 * h / float(REF_H)))))
                px0 = max(0, cx - int(round(26 * w / float(REF_W))))
                px1 = max(px0 + 1, min(w, cx + int(round(26 * w / float(REF_W)))))
                patch = hsv[py0:py1, px0:px1]
                if patch.size > 0:
                    mean_sat = float(np.mean(patch[:, :, 1]))
                    mean_val = float(np.mean(patch[:, :, 2]))
                    if mean_sat < 35 and mean_val < 130:
                        locked_rank = 1

            candidates.append((locked_rank, cx, cy, f"{curr}/{max_lv}"))

        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        return [(cx, cy, lbl) for _, cx, cy, lbl in candidates[:6]]

    def _try_research_in_detail_modal(self, branch_name: str) -> str:
        """Inside a tech detail modal, follow prerequisite GO chain (up to 5 hops) and start normal Research.

        Returns one of: 'started' | 'busy' | 'skip_node' | 'exited_to_city'.
        """
        go_hops = 0
        max_go_hops = 5

        for _step in range(12):
            frame2 = self._capture()
            items2 = self._ocr_items(frame2)
            self._check_safety_guards(frame2, items2)

            state, _ = self.detect_gui_state(frame2)
            if (
                state == "HOME"
                and not self._is_tech_detail_modal_open(frame2, items2)
                and not self._is_tech_tree_open(frame2, items2)
            ):
                return "exited_to_city"

            if not self._is_tech_detail_modal_open(frame2, items2):
                return "skip_node"

            modal_items = self._filter_items_in_roi(frame2, items2, roi_1280=(320, 120, 900, 560))

            # Priority 1: Already researching / Speed Up / Queue Full
            busy_tpl = self._match_templates(
                frame2, ("speed_up_button.png",), threshold=0.74, roi_1280=(460, 140, 760, 530)
            )
            busy_hit = busy_tpl or self._find_regex_in_items(
                modal_items,
                r"研究中|正在研究|加速|Speed\s*Up|Researching|队列已满|Queue\s*Full|已有科技",
            )
            if busy_hit is not None:
                self._log(
                    "INFO",
                    f"[自动科技 · {branch_name}] 检测到【{busy_hit.text or busy_hit.label}】（当前已有研究进行中），结束本轮科技检查。",
                )
                return "busy"

            # Priority 2: Missing prerequisite ("前往 / GO") -> jump to prerequisite tech (if Academy Lv insufficient, safely abort branch)
            go_hit = self._find_prereq_go_button(frame2, items2)
            if go_hit is not None and go_hit.center is not None:
                if go_hops >= max_go_hops:
                    self._log("WARN", f"[自动科技 · {branch_name}] 前置科技跳转已达 {max_go_hops} 层上限，尝试下一个科技。")
                    return "skip_node"
                go_hops += 1
                self._emit_frame(frame2, [go_hit])
                self.driver.tap(go_hit.center[0], go_hit.center[1], jitter=4)
                self._log(
                    "INFO",
                    f"[自动科技 · {branch_name}] 检测到前置未达标（第 {go_hops} 层），点击【前往/GO】({go_hit.center[0]}, {go_hit.center[1]})...",
                )
                self._sleep(1.1)
                continue

            # Priority 3: Resource shortage or Academy level too low -> skip this tech node
            short_hit = self._find_regex_in_items(
                modal_items,
                r"资源不足|学院等级不足|未解锁|Insufficient|Not\s*Enough|Buy\s*Now|Requires\s*Academy",
            )
            if short_hit is not None:
                self._log(
                    "INFO",
                    f"[自动科技 · {branch_name}] 该科技提示【{short_hit.text}】，尝试下一个科技。",
                )
                return "skip_node"

            # Priority 4: Click normal Research button (NEVER Instant Research / gem button!)
            res_roi_items = self._filter_items_in_roi(frame2, items2, roi_1280=(320, 420, 840, 260))
            res_candidates = [
                it
                for it in res_roi_items
                if it.center is not None
                and re.search(r"(?:研究|\bResearch\b)", self._normalize_ocr_text(it.text), flags=re.IGNORECASE)
                and not re.search(
                    r"Instant|立即|宝石|\bGem", self._normalize_ocr_text(it.text), flags=re.IGNORECASE
                )
            ]
            res_hit: Optional[MatchResult] = (
                max(res_candidates, key=lambda it: it.center[0] if it.center is not None else -1)
                if res_candidates
                else None
            )
            if res_hit is None:
                res_hit = self._find_cyan_action_button(
                    frame2, roi_1280=(600, 440, 560, 230), label="面板研究按钮"
                )

            if res_hit is not None and res_hit.center is not None:
                self._emit_frame(frame2, [res_hit])
                self.driver.tap(res_hit.center[0], res_hit.center[1], jitter=4)
                self._log(
                    "INFO",
                    f"[自动科技 · {branch_name}] 已点击【研究/Research】({res_hit.center[0]}, {res_hit.center[1]})，正在校验结果...",
                )
                self._sleep(1.3)

                after_frame = self._capture()
                after_items = self._ocr_items(after_frame, roi_1280=(220, 100, 860, 540))
                self._check_safety_guards(after_frame, after_items)
                q_blocked = self._find_regex_in_items(
                    after_items, r"队列已满|已有科技|Queue\s*Full|Already\s*Researching"
                )
                if q_blocked is not None:
                    self._log("INFO", f"[自动科技 · {branch_name}] 弹出【{q_blocked.text}】，结束本轮科技检查。")
                    return "busy"
                r_blocked = self._find_regex_in_items(
                    after_items, r"资源不足|学院等级|Insufficient|Not\s*Enough|Buy\s*Now|Requires\s*Academy"
                )
                if r_blocked is not None:
                    self._log("INFO", f"[自动科技 · {branch_name}] 点击研究后弹出【{r_blocked.text}】，尝试下一个科技。")
                    return "skip_node"

                if self._is_tech_detail_modal_open(after_frame, after_items):
                    started_cue = self._find_regex_in_items(after_items, r"加速|研究中|Speed\s*Up|Researching")
                    if started_cue is None:
                        if self._find_prereq_go_button(after_frame, after_items) is not None and go_hops < max_go_hops:
                            continue
                        self._log("WARN", f"[自动科技 · {branch_name}] 点击研究后详情窗未关闭（可能条件未满足），尝试下一个科技。")
                        return "skip_node"

                self._log("SUCCESS", f"[自动科技 · {branch_name}] 校验通过，已成功启动科技研究！")
                return "started"

            return "skip_node"

        return "skip_node"

    def task_upgrade_tech(self) -> bool:
        """Plan A: Automatic Academy tech research (visible screen nodes, prerequisite GO chain, no gem spending)."""
        self._set_task("自动升级科技")
        self._log("INFO", f">>> 开始任务：自动升级科技（方案A · 策略={self.config.tech_priority}）")

        academy_pos = self._get_effective_academy_pos()
        if not academy_pos:
            self._log(
                "WARN",
                "[自动科技] 尚未指定学院位置！请先在左侧点击【指定学院】，并在右侧画面点一下你的学院（只需点一次，以后自动记住）。",
            )
            return False

        eco = ("economy", "经济科技")
        mil = ("military", "军事科技")
        if self.config.tech_priority == "military":
            branches = [mil, eco]
        elif self.config.tech_priority == "cycle":
            branches = [eco, mil] if (self._tech_cycle_idx % 2 == 0) else [mil, eco]
            self._tech_cycle_idx += 1
        else:
            branches = [eco, mil]

        ax, ay = academy_pos
        for branch_key, branch_name in branches:
            self._check_control()
            self._dismiss_popups_safely(2)
            self._ensure_home_city()
            self._ring_anchor = (ax, ay)

            idle_frame = self._capture()
            idle_bubbles = self._find_city_idle_bubbles(idle_frame)
            if "research" in idle_bubbles:
                rx, ry = idle_bubbles["research"]
                self._log(
                    "INFO",
                    f"[科研升级] 主城检测到【研究】空闲气泡 ({rx}, {ry})，确认研究队列空闲；改为点击指定学院 ({ax}, {ay}) 以防误点上方警戒塔...",
                )
            else:
                self._log("INFO", f"[自动科技 · {branch_name}] 点击指定学院 ({ax}, {ay})...")
            self._tap_calibrated_building((ax, ay), reason="科研升级", wait_after=1.1, jitter=4)

            chk_frame = self._capture()
            chk_items = self._ocr_items(chk_frame)
            self._check_safety_guards(chk_frame, chk_items)

            # Guard against mis-tapping neighboring buildings (e.g. 警戒塔 right above-left of 学院)
            selected_name = self._read_selected_building_name(chk_frame, chk_items)
            if selected_name and not re.search(r"学院|Academy", selected_name, re.I):
                self._log(
                    "WARN",
                    f"[自动科技] 误点到了【{selected_name}】（目标应为【学院】），正在复位视角并重新点击指定学院 ({ax}, {ay})...",
                )
                self._deselect_building()
                self._recenter_home_city(reason="自动科技误点校正")
                self._tap_calibrated_building((ax, ay), reason="科研升级", wait_after=1.1, jitter=4)
                chk_frame = self._capture()
                chk_items = self._ocr_items(chk_frame)
                self._check_safety_guards(chk_frame, chk_items)
                selected_name = self._read_selected_building_name(chk_frame, chk_items)
                if selected_name and not re.search(r"学院|Academy", selected_name, re.I):
                    self._log(
                        "WARN",
                        f"[自动科技] 重试后仍选中【{selected_name}】（而非【学院】），跳过本轮。请将学院标定点稍微向右下调整避开警戒塔。",
                    )
                    self._deselect_building()
                    return False

            # Check if Academy itself is busy/upgrading or if 1st tap only collected a finished research bubble
            bar_items = self._filter_items_in_roi(chk_frame, chk_items, roi_1280=(140, 470, 1000, 250))
            hexes = self._find_pale_blue_hexes(chk_frame)
            if any(self._has_gold_speedup_right_of_info(chk_frame, hx) for hx in hexes):
                self._log("INFO", "[自动科技] 检测到学院操作环出现黄色【加速 >>】按钮（正在研究科技或升级中），跳过本轮。")
                self._deselect_building()
                if self.config.enable_alliance_request:
                    self._tap_visible_help_bubbles(max_taps=2, log_prefix="[自动科技·联盟求助]")
                return False

            busy_bar = self._find_regex_in_items(bar_items, r"加速|Speed\s*Up|升级中|Upgrading|研究中|Researching")
            if busy_bar is not None:
                self._log("INFO", f"[自动科技] 学院操作栏显示【{busy_bar.text}】（正在升级或研究中），跳过本轮。")
                if self.config.enable_alliance_request:
                    self._tap_visible_help_bubbles(max_taps=2, log_prefix="[自动科技·联盟求助]")
                return False

            if not self._open_academy_research_panel(chk_frame, chk_items):
                self._log("INFO", "[自动科技] 首次点击学院未弹出研究入口（可能先领取了已完成科技），再点一次学院...")
                self._tap_calibrated_building((ax, ay), reason="科研升级", wait_after=1.1, jitter=3)
                chk_frame = self._capture()
                chk_items = self._ocr_items(chk_frame)
                self._check_safety_guards(chk_frame, chk_items)
                retry_name = self._read_selected_building_name(chk_frame, chk_items)
                if retry_name and not re.search(r"学院|Academy", retry_name, re.I):
                    self._log(
                        "WARN",
                        f"[自动科技] 重试点击仍选中【{retry_name}】（而非【学院】），跳过本轮以避免误点。",
                    )
                    self._deselect_building()
                    return False
                if not self._open_academy_research_panel(chk_frame, chk_items):
                    self._log("WARN", "[自动科技] 未能在学院操作栏找到【研究/Research】图标，跳过本轮科技升级。")
                    return False

            # Choose Economy or Military branch if on Academy's 2-branch chooser screen
            scr_frame = self._capture()
            scr_items = self._ocr_items(scr_frame)
            self._check_safety_guards(scr_frame, scr_items)
            if self._is_tech_branch_chooser_open(scr_items):
                pat = r"经济科技|经济|\bEconomic\b" if branch_key == "economy" else r"军事科技|军事|\bMilitary\b"
                b_hit = self._find_regex_in_items(scr_items, pat)
                if b_hit is not None and b_hit.center is not None:
                    self._emit_frame(scr_frame, [b_hit])
                    self.driver.tap(b_hit.center[0], b_hit.center[1], jitter=4)
                    self._log("INFO", f"[自动科技] 进入【{branch_name}】科技树...")
                    self._sleep(1.1)
                else:
                    fallback_pt = (380, 380) if branch_key == "economy" else (900, 380)
                    self._tap_ref(*fallback_pt, wait_after=1.1, jitter=4)

            # If already inside the tech tree window ("经济科技"/"军事科技"), switch via left blue ribbon tabs!
            tab_frame = self._capture()
            tab_items = self._ocr_items(tab_frame, roi_1280=(380, 40, 520, 80), min_conf=0.35)
            is_eco_open = self._find_regex_in_items(tab_items, r"经济科技|\bEconomic\b") is not None
            is_mil_open = self._find_regex_in_items(tab_items, r"军事科技|\bMilitary\b") is not None
            if (is_eco_open or is_mil_open) and (
                (branch_key == "economy" and not is_eco_open)
                or (branch_key == "military" and not is_mil_open)
            ):
                tab_pos = POS_TECH_TAB_ECONOMY if branch_key == "economy" else POS_TECH_TAB_MILITARY
                self._tap_ref(*tab_pos, wait_after=0.9, jitter=4)
                self._log("INFO", f"[自动科技] 已点击左侧蓝色飘带切换至【{branch_name}】{tab_pos}。")

            tree_frame = self._capture()
            tree_items = self._ocr_items(tree_frame)
            self._check_safety_guards(tree_frame, tree_items)

            # Stop immediately if research is already running inside the tree
            tree_busy = self._find_regex_in_items(
                self._filter_items_in_roi(tree_frame, tree_items, roi_1280=(80, 90, 1120, 580)),
                r"研究中|正在研究|剩余时间|加速|Speed\s*Up|Researching",
            )
            if tree_busy is not None:
                self._log("INFO", f"[自动科技 · {branch_name}] 检测到【{tree_busy.text}】（已有科技研究中），跳过本轮。")
                self._dismiss_popups_safely(3)
                return False

            candidates = self._find_upgradeable_tech_nodes(tree_frame, tree_items)
            if not candidates:
                self._log("INFO", f"[自动科技 · {branch_name}] 当前视野内未找到未满级科技节点，尝试另一分支。")
                self._dismiss_popups_safely(3)
                continue

            h = tree_frame.shape[0]
            y_lift = int(round(18 * h / float(REF_H)))
            for cx, cy, frac_lbl in candidates:
                self._check_control()
                tap_y = max(int(round(115 * h / float(REF_H))), cy - y_lift)
                self._log("INFO", f"[自动科技 · {branch_name}] 尝试科技节点 {frac_lbl} ({cx}, {tap_y})...")
                self.driver.tap(cx, tap_y, jitter=3)
                self._sleep(1.0)

                outcome = self._try_research_in_detail_modal(branch_name)
                if outcome == "started":
                    self._dismiss_popups_safely(3)
                    if self.config.enable_alliance_request:
                        self._sleep(0.6)
                        self._tap_visible_help_bubbles(max_taps=2, log_prefix="[自动科技·联盟求助]")
                    return True
                if outcome == "busy":
                    self._dismiss_popups_safely(3)
                    return False
                if outcome == "exited_to_city":
                    break
                # Close just the detail modal so we can try the next candidate on the same tech tree
                self._dismiss_popups_safely(1)

            self._dismiss_popups_safely(3)

        self._log("WARN", "[自动科技] 本轮未找到可直接启动研究的科技（可能均需更高等级学院或资源不足）。")
        return False

    def task_claim_quests(self) -> int:
        """Open Quest panel (45,170), claim all Quests & Daily Objectives, and open 5 daily chests."""
        self._set_task("领取任务与活跃宝箱")
        self._log("INFO", ">>> 开始任务：领取主线/日常任务与活跃宝箱")
        self._ensure_home_city()
        claimed = 0

        self._tap_ref(*POS_QUEST_ICON, wait_after=1.4)
        for tab_name, tab_pos in [("主线/支线任务", POS_QUEST_TAB_MAIN), ("每日目标", POS_QUEST_TAB_DAILY)]:
            self._tap_ref(*tab_pos, wait_after=0.7)
            for _ in range(10):
                hit = self._find_and_tap_button(
                    ocr_pattern=r"(?:领取|\bClaim\b)",
                    templates=("quests_claim_button.png",),
                    tpl_threshold=0.76,
                    roi_1280=(720, 130, 480, 540),
                    timeout=1.2,
                    wait_after=0.5,
                    label=f"{tab_name}-领取",
                )
                if hit is None:
                    break
                claimed += 1

        # Tap all 5 daily objective chests at y=200
        for cx, cy in POS_DAILY_CHESTS:
            self._tap_ref(cx, cy, wait_after=0.35, jitter=3)

        self._dismiss_popups_safely(3)
        self._log("INFO", f"[任务领取] 本轮共领取 {claimed} 项任务奖励。")
        return claimed

    def task_alliance_help(self) -> bool:
        """Open Alliance panel cleanly using menu_opened.png detection and tap Help All."""
        self._set_task("自动联盟帮助")
        self._log("INFO", ">>> 开始任务：自动联盟帮助")
        self._ensure_home_city()
        self._ensure_bottom_menu_open()

        self._tap_ref(*POS_ALLIANCE_BTN, wait_after=1.6)
        self._tap_ref(*POS_ALLIANCE_HELP_ENTRY, wait_after=1.1)

        hit = self._find_and_tap_button(
            ocr_pattern=r"(?:帮助|\bHelp\b)",
            templates=("alliance_help_button.png",),
            tpl_threshold=0.74,
            roi_1280=(400, 540, 480, 170),
            timeout=1.8,
            wait_after=0.6,
            label="一键帮助",
            fallback_pos=POS_ALLIANCE_HELP_ALL,
        )
        self._dismiss_popups_safely(3)
        return hit is not None

    # --- Troop Training (Barracks / Archery Range / Stable / Siege Workshop) ---

    _CAMP_PATTERNS: dict[str, tuple[str, str]] = {
        "barracks": (r"^(?:兵营|兵營|Barracks)$", "兵营"),
        "archery": (r"^(?:靶场|靶場|Archery\s*Range)$", "靶场"),
        "stable": (r"^(?:马厩|馬廄|马|馬|Stable)$", "马厩"),
        "siege": (r"^(?:攻城武器厂|攻城武器廠|攻城武器|武器厂|武器廠|Siege\s*Workshop)$", "攻城武器厂"),
    }
    # 1280x720 reference rectangles (x, y, w, h) that cover/darken buttons: top HUD, quest panel,
    # "简化模式" + translucent chat strip, hammer/map buttons, bottom nav bar, right march queue bar.
    _TRAIN_BLOCKED_ZONES: tuple[tuple[int, int, int, int], ...] = (
        (0, 0, 1280, 105),
        (0, 105, 140, 150),
        (0, 500, 130, 220),
        (0, 565, 310, 155),
        (630, 615, 650, 105),
        (1180, 105, 100, 340),
    )

    def _find_idle_zzz_bubbles(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = (150, 110, 1010, 500)
    ) -> list[tuple[int, int]]:
        """Detect diagonal white 'Z z' idle-camp animation pairs in Home City.

        Returns list of clickable building target points (cx, cy) shifted slightly down-left
        below each detected 'Z z' pair (in frame pixel coordinates).
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return []
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        roi = self._scale_roi(frame, roi_1280)
        rx, ry, rw, rh = roi.x, roi.y, roi.w, roi.h
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return []

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Measured on real MuMu 12 screenshot: V up to 255, S <= 60, bright soft-edged white
        mask = cv2.inRange(hsv, (0, 0, 175), (180, 60, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        glyphs: list[tuple[float, float, int, int, float]] = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if not (5 * sx <= bw <= 26 * sx and 7 * sy <= bh <= 28 * sy):
                continue
            if not (18 * sx * sy <= area <= 220 * sx * sy):
                continue
            cx = rx + x + bw * 0.5
            cy = ry + y + bh * 0.5
            glyphs.append((cx, cy, bw, bh, area))

        clusters: list[tuple[int, int]] = []
        used: set[int] = set()
        for i in range(len(glyphs)):
            if i in used:
                continue
            ax, ay = glyphs[i][0], glyphs[i][1]
            for j in range(i + 1, len(glyphs)):
                if j in used:
                    continue
                bx, by = glyphs[j][0], glyphs[j][1]
                # Ensure l = lower-left glyph, u = upper-right glyph
                lx, ly, ux, uy = (ax, ay, bx, by) if ay > by else (bx, by, ax, ay)
                dx = ux - lx
                dy = uy - ly  # negative (u is above l)
                if (6 * sx <= dx <= 34 * sx) and (-32 * sy <= dy <= -4 * sy):
                    mid_x = (lx + ux) * 0.5
                    mid_y = (ly + uy) * 0.5
                    # Tap the camp building directly below-left of its floating Zzz
                    tap_x = int(round(mid_x - 10 * sx))
                    tap_y = int(round(mid_y + 55 * sy))
                    # Deduplicate nearby hits
                    if not any(abs(tx - tap_x) < 60 * sx and abs(ty - tap_y) < 60 * sy for tx, ty in clusters):
                        clusters.append((tap_x, tap_y))
                    used.add(i)
                    used.add(j)
                    break

        return clusters

    def _detect_idle_zzz_multiframe(self, frames: int = 2, interval: float = 0.4) -> list[tuple[int, int]]:
        """Sample multiple frames so animated fading 'Zzz' glyphs are never missed."""
        all_pts: list[tuple[int, int]] = []
        for idx in range(max(1, frames)):
            frame = self._capture()
            pts = self._find_idle_zzz_bubbles(frame)
            for tx, ty in pts:
                if not any(abs(px - tx) < 60 and abs(py - ty) < 60 for px, py in all_pts):
                    all_pts.append((tx, ty))
            if idx + 1 < frames:
                self._sleep(interval)
        return all_pts

    def _find_pale_blue_hexes(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Pale-blue/white ring hexagons (Info + Train buttons), as (cx, cy, w, h) in frame pixels."""
        import cv2

        if frame is None or frame.ndim != 3:
            return []
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (80, 25, 170), (110, 150, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[tuple[int, int, int, int]] = []
        for c in cs:
            x, y, cw, ch = cv2.boundingRect(c)
            if not (70 * sx <= cw <= 132 * sx and 78 * sy <= ch <= 138 * sy):
                continue
            if cv2.contourArea(c) / float(cw * ch) < 0.55:
                continue
            out.append((x + cw // 2, y + ch // 2, cw, ch))
        return out

    def _has_gold_speedup_beside(self, frame: np.ndarray, train_hex: tuple[int, int, int, int]) -> bool:
        """True if the middle ring hexagon is the golden Speed-Up arrows (camp is training/upgrading).

        The idle middle button is green (Upgrade); the busy one is gold. Looks at the slot one
        button pitch (~133px @1280) left of the training hexagon; works even under dark chat shading.
        """
        import cv2

        h, w = frame.shape[:2]
        cx, cy, _bw, _bh = train_hex
        mx = cx - int(round(133 * w / float(REF_W)))
        r = int(round(30 * min(w / float(REF_W), h / float(REF_H))))
        x0, x1, y0, y1 = max(0, mx - r), min(w, mx + r), max(0, cy - r), min(h, cy + r)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        return float(cv2.inRange(hsv, (12, 110, 110), (30, 255, 255)).mean()) / 255.0 > 0.1

    def _has_gold_speedup_right_of_info(
        self, frame: np.ndarray, info_hex: tuple[int, int, int, int]
    ) -> bool:
        """True if a gold '>>' Speed-Up hexagon sits ~153px right of the Info 'i' hex (building upgrading)."""
        import cv2

        h, w = frame.shape[:2]
        cx, cy, _bw, _bh = info_hex
        sx, sy = w / float(REF_W), h / float(REF_H)
        # Measured on 1280x720 screenshot: Info (310, 451) -> Gold '>>' (463, 449), dx=+153
        mx = cx + int(round(153 * sx))
        rx = int(round(55 * sx))
        ry = int(round(50 * sy))
        x0, x1 = max(0, mx - rx), min(w, mx + rx)
        y0, y1 = max(0, cy - ry), min(h, cy + ry)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        gold_ratio = float(cv2.inRange(hsv, (15, 110, 180), (35, 255, 255)).mean()) / 255.0
        return gold_ratio > 0.06

    def _has_blue_ribbon(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = (80, 70, 1120, 320)
    ) -> bool:
        """True if a dark-blue selected-building name ribbon is visible (even if text is HUD-occluded)."""
        import cv2

        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        rx, ry, rw, rh = roi_1280
        x0, y0 = max(0, int(rx * sx)), max(0, int(ry * sy))
        x1, y1 = min(w, int((rx + rw) * sx)), min(h, int((ry + rh) * sy))
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (95, 140, 80), (118, 255, 255))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            _x, _y, cw, ch = cv2.boundingRect(c)
            if cw >= 120 * sx and 30 * sy <= ch <= 80 * sy and cv2.contourArea(c) >= 1800 * sx * sy:
                return True
        return False

    def _blocked_overlap(self, frame: np.ndarray, hexbox: tuple[int, int, int, int]) -> float:
        """Fraction (0..1) of a hexagon bbox covered by HUD/chat/nav blocked zones (rule to avoid mis-taps)."""
        h, w = frame.shape[:2]
        cx, cy, bw, bh = hexbox
        x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2
        area = float(max(1, (x1 - x0) * (y1 - y0)))
        covered = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), dtype=bool)
        for zx, zy, zw, zh in self._TRAIN_BLOCKED_ZONES:
            ax0, ay0 = int(zx * w / REF_W), int(zy * h / REF_H)
            ax1, ay1 = int((zx + zw) * w / REF_W), int((zy + zh) * h / REF_H)
            ix0, iy0, ix1, iy1 = max(x0, ax0), max(y0, ay0), min(x1, ax1), min(y1, ay1)
            if ix1 > ix0 and iy1 > iy0:
                covered[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = True
        for zx, zy, zw, zh in self._TRAIN_BLOCKED_ZONES:
            ax0, ay0 = int(zx * w / REF_W), int(zy * h / REF_H)
            ax1, ay1 = int((zx + zw) * w / REF_W), int((zy + zh) * h / REF_H)
            if ax0 <= cx < ax1 and ay0 <= cy < ay1:
                return 1.0  # button centre itself is covered -> never tap
        return float(covered.sum()) / area

    def _identify_camp(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None):
        """Read the blue name ribbon of the selected building -> (camp_key, title_item) or (None, None)."""
        if items is None:
            items = self._ocr_items(frame, roi_1280=(80, 100, 1100, 520), min_conf=0.3)
        levels = [it for it in items if it.center is not None and re.match(r"^(?:等级|等級|Lv\.?|Level)\s*\d+", self._normalize_ocr_text(it.text), re.I)]
        for key, (pat, _name) in self._CAMP_PATTERNS.items():
            for it in items:
                if it.center is None or len(self._normalize_ocr_text(it.text)) > 12:
                    continue
                if not re.match(pat, self._normalize_ocr_text(it.text), re.I):
                    continue
                if any(abs(lv.center[0] - it.center[0]) < 100 and 15 < lv.center[1] - it.center[1] < 80 for lv in levels):
                    return key, it
        return None, None

    def _locate_train_button(self, frame: np.ndarray, title: Optional[MatchResult] = None) -> dict:
        """Locate the troop-training hexagon below the selected building ribbon.

        Handles:
        - Idle / Training (3-button ring): 2 pale-blue hexes (Info 'i' + Train, ~265px apart @1280).
        - Upgrading (2-button ring): 1 pale-blue Info 'i' + gold '>>' Speed-Up ~153px to its right.
        """
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        all_hexes = self._find_pale_blue_hexes(frame)
        if title is not None and title.center is not None:
            tx, ty = title.center
            cands = [b for b in all_hexes if b[1] > ty + 55 * sy and abs(b[0] - tx) < 520 * sx]
        else:
            cands = all_hexes
        if not cands:
            return {"hex": None, "busy": False, "upgrading": False, "blocked": 0.0}

        # Group by the row containing the rightmost candidate
        right = max(cands, key=lambda b: b[0])
        row = sorted(
            [b for b in cands if abs(b[1] - right[1]) < 40 * sy],
            key=lambda b: b[0],
        )

        # Case A: Only 1 pale-blue hex detected
        if len(row) == 1:
            only_hex = row[0]
            # A1: Upgrading — pale-blue Info 'i' with gold '>>' Speed-Up ~153px to the right
            if self._has_gold_speedup_right_of_info(frame, only_hex):
                return {"hex": None, "busy": True, "upgrading": True, "blocked": 0.0}
            # A2: Training (busy) with left Info 'i' occluded by chat strip — gold '>>' sits to the left
            if self._has_gold_speedup_beside(frame, only_hex):
                return {
                    "hex": only_hex,
                    "busy": True,
                    "upgrading": False,
                    "blocked": self._blocked_overlap(frame, only_hex),
                }
            # Never treat a lone Info 'i' hex as the Train button
            return {"hex": None, "busy": False, "upgrading": False, "blocked": 0.0}

        # Case B: Normal 3-button ring — require horizontal separation >= 180px (real ~265px)
        left_hex, right_hex = row[0], row[-1]
        if (right_hex[0] - left_hex[0]) < 180 * sx:
            return {"hex": None, "busy": False, "upgrading": False, "blocked": 0.0}

        return {
            "hex": right_hex,
            "busy": self._has_gold_speedup_beside(frame, right_hex),
            "upgrading": False,
            "blocked": self._blocked_overlap(frame, right_hex),
        }

    def _nudge_camera_for_hex(self, frame: np.ndarray, hexbox: tuple[int, int, int, int]) -> tuple[int, int]:
        """Drag the city view so a hex hidden behind HUD/chat lands in a clear area; returns (dx, dy) shift."""
        h, w = frame.shape[:2]
        cx, cy, _bw, _bh = hexbox
        rx, ry = cx * REF_W / float(w), cy * REF_H / float(h)
        dx = dy = 0
        if ry > 520:
            dy = -190
        elif ry < 170:
            dy = 150
        if rx < 160:
            dx = 170
        elif rx > 1120:
            dx = -170
        if dx == 0 and dy == 0:
            dy = -160
        sx, sy = 640, 400
        self.driver.swipe(int(sx * w / REF_W), int(sy * h / REF_H), int((sx + dx) * w / REF_W), int((sy + dy) * h / REF_H), 450)
        self._sleep(1.0)
        return dx, dy

    def _is_ribbon_near_edge(self, title: MatchResult) -> bool:
        """True if the selected building's ribbon sits close enough to a screen edge that its hex ring may be clipped."""
        if title is None or title.center is None:
            return False
        tx, ty = title.center
        return ty > 305 or ty < 165 or tx < 250 or tx > 970

    def _nudge_camera_for_title(
        self, frame: np.ndarray, title: MatchResult
    ) -> tuple[int, int]:
        """Drag the city view so an edge-selected building moves into the safe central band.

        Returns measured (real_dx, real_dy) via ORB when available, otherwise falls back to requested swipe (dx, dy).
        """
        h, w = frame.shape[:2]
        tx, ty = title.center
        rx, ry = tx * REF_W / float(w), ty * REF_H / float(h)
        dx = dy = 0
        if ry > 305:
            dy = -max(180, min(280, int(ry - 210)))  # drag UP away from bottom nav
        elif ry < 165:
            dy = max(160, min(240, int(210 - ry)))   # drag DOWN away from top HUD
        if rx > 970:
            dx = -max(180, min(320, int(rx - 760)))  # drag LEFT away from right edge
        elif rx < 250:
            dx = max(180, min(280, int(460 - rx)))   # drag RIGHT away from left HUD
        if dx == 0 and dy == 0:
            dy = -200

        sx, sy = 640, 400
        self.driver.swipe(
            int(sx * w / REF_W),
            int(sy * h / REF_H),
            int((sx + dx) * w / REF_W),
            int((sy + dy) * h / REF_H),
            450,
        )
        self._camera_dirty = True
        after = self._wait_camera_settled(max_wait=1.2)
        measured = self._measure_camera_shift(frame, after)
        if measured is not None:
            real_dx, real_dy, _inliers = measured
            self._cam_dx += real_dx
            self._cam_dy += real_dy
            return int(round(real_dx)), int(round(real_dy))
        return dx, dy

    def _has_partial_bottom_hex(self, frame: np.ndarray) -> bool:
        """True if the top cap of a pale-blue selection hex peeks out just above the bottom nav bar (y=560..635)."""
        import cv2

        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (80, 25, 170), (110, 150, 255))
        y0, y1 = int(560 * sy), int(635 * sy)
        cs, _ = cv2.findContours(m[y0:y1, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            _x, _y, cw, ch = cv2.boundingRect(c)
            if 80 * sx <= cw <= 125 * sx and 28 * sy <= ch <= 76 * sy and cv2.contourArea(c) >= 900 * sx * sy:
                return True
        return False

    def _run_training_screen(self, name: str) -> bool:
        """Inside the training page: tap the Train button (never instant/gem options)."""
        frame = self._capture()
        items = self._ocr_items(frame, min_conf=0.3)
        self._check_safety_guards(frame, items)
        btns = [
            it
            for it in items
            if it.center is not None
            and it.center[1] > 330
            and re.match(r"^(?:训练|訓練|招募|Train)$", self._normalize_ocr_text(it.text), re.I)
        ]
        if not btns:
            self._log("WARN", f"[自动造兵 · {name}] 已进入页面但未找到【训练】按钮，已关闭。")
            return False
        btn = max(btns, key=lambda it: (it.center[0], it.center[1]))
        self._emit_frame(frame, [btn])
        self.driver.tap(btn.center[0], btn.center[1], jitter=3)
        self._sleep(1.3)
        after = self._capture()
        a_items = self._ocr_items(after, min_conf=0.3)
        self._check_safety_guards(after, a_items)
        short = self._find_regex_in_items(a_items, r"资源不足|資源不足|Insufficient|Not\s*Enough|宝石|Gems?")
        if short is not None:
            self._log("INFO", f"[自动造兵 · {name}] 资源不足或需宝石补足（{short.text}），不花宝石，已取消。")
            return False
        self._log("SUCCESS", f"[自动造兵 · {name}] 已点击【训练】，开始造兵！")
        return True

    def _train_selected_camp(
        self,
        key: str,
        frame: np.ndarray,
        title: Optional[MatchResult],
        tap_pos: tuple[int, int],
    ) -> str:
        """Selected camp with ring open -> click the rightmost blue hex. Returns started|busy|fail."""
        name = self._CAMP_PATTERNS[key][1]
        loc = self._locate_train_button(frame, title)
        if loc.get("upgrading"):
            self._log("INFO", f"[自动造兵 · {name}] 检测到「升级中」状态（仅信息 i + 金色加速 >>），跳过。")
            return "busy"

        hexb = loc["hex"]
        need_recenter_drag = (
            (hexb is None and title is not None)
            or (hexb is not None and loc["blocked"] > 0.4)
            or (title is not None and self._is_ribbon_near_edge(title) and hexb is None)
        )

        if need_recenter_drag:
            if hexb is not None:
                self._log(
                    "INFO",
                    f"[自动造兵 · {name}] 造兵按钮被底栏/HUD遮挡({loc['blocked']:.0%})，先拖动视角拉回中央...",
                )
                dx, dy = self._nudge_camera_for_hex(frame, hexb)
            else:
                self._log(
                    "INFO",
                    f"[自动造兵 · {name}] 建筑位于画面边缘（操作六边形可能被底栏/HUD截断），先拖动视角拉回中央...",
                )
                dx, dy = self._nudge_camera_for_title(frame, title)

            self._camera_dirty = True
            self._camera_panned_train = True

            # Check if dragging kept the ring open and now shows full hexes
            frame = self._capture()
            loc = self._locate_train_button(frame, None)
            if loc.get("upgrading"):
                self._log("INFO", f"[自动造兵 · {name}] 拖动后检测到「升级中」状态，跳过。")
                return "busy"
            hexb = loc["hex"]

            # If dragging dismissed the ring, re-tap using the measured (or fallback) shifted coordinate
            if hexb is None:
                bx, by = tap_pos
                nx = max(80, min(REF_W - 80, bx + dx))
                ny = max(120, min(REF_H - 120, by + dy))
                self._tap_ref(nx, ny, wait_after=1.0, jitter=3)
                frame = self._capture()
                k2, title2 = self._identify_camp(frame)
                if k2 != key and not self._has_blue_ribbon(frame):
                    self._log("WARN", f"[自动造兵 · {name}] 拖动视角后未能重新选中该建筑，跳过。")
                    return "fail"
                loc = self._locate_train_button(frame, title2 if k2 == key else None)
                if loc.get("upgrading"):
                    self._log("INFO", f"[自动造兵 · {name}] 拖动重选后检测到「升级中」状态，跳过。")
                    return "busy"
                hexb = loc["hex"]

            if hexb is None or loc["blocked"] > 0.4:
                self._log("WARN", f"[自动造兵 · {name}] 视角调整后造兵按钮仍不可安全点击，跳过。")
                return "fail"

        if hexb is None:
            self._log("WARN", f"[自动造兵 · {name}] 未识别到右侧蓝色造兵六边形按钮。")
            return "fail"
        if loc["busy"]:
            self._log("INFO", f"[自动造兵 · {name}] 操作栏有金色加速键，说明正在造兵/升级中，跳过。")
            return "busy"

        self._emit_frame(frame, [])
        self.driver.tap(hexb[0], hexb[1], jitter=3)
        self._log("INFO", f"[自动造兵 · {name}] 点击右侧蓝色造兵六边形 ({hexb[0]}, {hexb[1]})，进入造兵页面...")
        self._sleep(1.4)
        ok = self._run_training_screen(name)
        self._dismiss_popups_safely(2)
        return "started" if ok else "fail"

    def _sync_camp_pos_from_profile(self) -> None:
        """Load saved Barracks/Archery/Stable/Siege coordinates from current_profile into self._camp_pos."""
        prof = getattr(self, "current_profile", None)
        if prof is None:
            return
        loaded: list[str] = []
        for camp_key, (_pat, zh_name) in self._CAMP_PATTERNS.items():
            if camp_key in self._camp_pos:
                continue
            pt = prof.first_pos(zh_name)
            if pt is not None:
                self._camp_pos[camp_key] = pt
                loaded.append(f"{zh_name}({pt[0]},{pt[1]})")
        if loaded:
            self._log("INFO", f"[自动造兵] 已从执政官档案加载兵营坐标：{'、'.join(loaded)}")

    def _persist_camp_pos_to_profile(self, camp_key: str, pos: tuple[int, int]) -> None:
        """Save a verified camp coordinate back to self.current_profile and disk."""
        prof = getattr(self, "current_profile", None)
        if prof is None:
            return
        zh_name = self._CAMP_PATTERNS[camp_key][1]
        prof.set_building_primary(zh_name, pos)
        self.profile_store.save_profile(prof)

    def task_train_troops(self) -> int:
        """Auto-train in Barracks / Archery Range / Stable / Siege Workshop (lower priority than upgrades)."""
        self._set_task("自动造兵")
        wanted = [k for k in self.config.train_camps if k in self._CAMP_PATTERNS]
        self._log("INFO", f">>> 开始任务：自动造兵（{'、'.join(self._CAMP_PATTERNS[k][1] for k in wanted)}）")
        if not wanted:
            return 0
        self._camera_panned_train = False
        started = 0
        pending = list(wanted)
        self._sync_camp_pos_from_profile()
        self._dismiss_popups_safely(2)
        self._ensure_home_city()
        if getattr(self, "_canonical_home_frame", None) is None and not getattr(self, "_camera_dirty", False):
            self._canonical_home_frame = self._capture()

        def _try_at(
            pos: tuple[int, int],
            expect: Optional[str],
            use_direct_offset: bool = False,
            canonical_pos: Optional[tuple[int, int]] = None,
        ) -> Optional[str]:
            self._ring_anchor = pos
            if expect is not None:
                if use_direct_offset:
                    moved = self._bring_point_to_safe_center(pos, max_steps=2, reason="自动造兵")
                    tap_x, tap_y = moved if moved is not None else pos
                    actual_pt = self._tap_ref(tap_x, tap_y, wait_after=1.0, jitter=3)
                    self._camera_dirty = True
                else:
                    actual_pt = self._tap_calibrated_building(pos, reason="自动造兵", wait_after=1.0, jitter=3)
            else:
                actual_pt = self._tap_ref(pos[0], pos[1], wait_after=0.9, jitter=3)
                self._camera_dirty = True
            frame = self._capture()
            st, win = self.detect_gui_state(frame)
            if st == "VERIFICATION" and win is not None:
                self._trigger_verification_pause(frame, win)
                return None
            if not self._find_pale_blue_hexes(frame) and not self._has_partial_bottom_hex(frame):
                if expect is not None:
                    self._log(
                        "INFO",
                        f"[自动造兵 · {self._CAMP_PATTERNS[expect][1]}] 点击 {actual_pt} 后未弹出操作六边形（可能点偏或气泡吸收）。",
                    )
                if st == "WINDOW":
                    self._dismiss_popups_safely(1)
                return None
            items = self._ocr_items(frame, roi_1280=(80, 55, 1100, 565), min_conf=0.3)
            self._check_safety_guards(frame, items)
            key, title = self._identify_camp(frame, items)
            if key is None or title is None:
                # Calibrated fallback: top-right HUD icons cover the blue ribbon text of Siege/Stable.
                # Only trust expect when tapping a calibrated coordinate, a blue ribbon is visible,
                # and the ring hexagons opened (either 2 pale-blue or 1 pale-blue + gold '>>').
                if expect is not None and self._has_blue_ribbon(frame):
                    loc_probe = self._locate_train_button(frame, None)
                    if loc_probe["hex"] is not None or loc_probe.get("upgrading"):
                        self._log(
                            "INFO",
                            f"[自动造兵 · {self._CAMP_PATTERNS[expect][1]}] 名称丝带被顶部图标遮挡，"
                            f"但已检测到选中丝带与操作六边形，按档案坐标继续处理。",
                        )
                        key = expect
                        title = None
                    else:
                        return None
                else:
                    return None
            save_pos = canonical_pos if canonical_pos is not None else pos
            if not use_direct_offset or canonical_pos is not None:
                self._camp_pos[key] = save_pos
                self._persist_camp_pos_to_profile(key, save_pos)
            self._camp_miss_count[key] = 0
            if key not in pending:
                return key
            res = self._train_selected_camp(key, frame, title, pos)
            pending.remove(key)
            nonlocal started
            if res == "started":
                started += 1
            return key

        # Fast path: prioritize any camp currently showing floating 'Zzz' idle animation
        zzz_pts = self._detect_idle_zzz_multiframe(frames=2, interval=0.4)
        if zzz_pts:
            self._log("INFO", f"[自动造兵] 检测到 {len(zzz_pts)} 处空闲兵营 [Zzz] 动画，优先点击造兵...")
            for zpt in zzz_pts:
                if not pending:
                    break
                self._check_control()
                f0 = self._capture()
                fh, fw = f0.shape[:2]
                rx, ry = int(round(zpt[0] * REF_W / fw)), int(round(zpt[1] * REF_H / fh))
                if self._blocked_overlap(f0, (zpt[0], zpt[1], 40, 40)) > 0.5:
                    continue
                _try_at((rx, ry), None)
                if pending:
                    self._dismiss_popups_safely(1)

        for key in list(pending):
            pos = self._camp_pos.get(key)
            if pos is None or key not in pending:
                continue
            self._check_control()
            try:
                self._ensure_home_city()
                use_direct = False
                target_pos = pos
                if getattr(self, "_camera_dirty", False) or getattr(self, "_camera_panned_train", False):
                    if self._sync_camera_offset_from_canonical(reason="自动造兵"):
                        self._camera_panned_train = False
                        target_pos = (
                            int(round(pos[0] + self._cam_dx)),
                            int(round(pos[1] + self._cam_dy)),
                        )
                        use_direct = True
                matched = _try_at(
                    target_pos,
                    key,
                    use_direct_offset=use_direct,
                    canonical_pos=pos,
                )
                if matched != key and use_direct:
                    self._log("INFO", f"[自动造兵 · {self._CAMP_PATTERNS[key][1]}] 直达点击未命中，回退切图复位后重试...")
                    self._recenter_home_city(reason="自动造兵")
                    self._camera_panned_train = False
                    matched = _try_at(pos, key, use_direct_offset=False, canonical_pos=pos)
                if matched != key:
                    misses = self._camp_miss_count.get(key, 0) + 1
                    self._camp_miss_count[key] = misses
                    zh = self._CAMP_PATTERNS[key][1]
                    if misses >= 3:
                        self._log("WARN", f"[自动造兵] {zh} 档案坐标 {pos} 连续 {misses} 次未命中，移除待重新定位。")
                        self._camp_pos.pop(key, None)
                    else:
                        self._log("WARN", f"[自动造兵] {zh} 坐标 {pos} 本次未识别成功（第 {misses}/3 次），保留档案坐标并跳过本轮。")
                        pending.remove(key)  # 本轮不再盲扫，保留坐标供下轮重试
            except _BotAborted:
                raise
            except Exception as exc:
                self._log("WARN", f"[自动造兵] {self._CAMP_PATTERNS[key][1]} 执行异常（{exc}），已跳过并继续下一个。")
                self._recover_between_tasks("自动造兵")

        if pending and not self._train_scan_done_once:
            pts = self._build_city_scan_points(exclude_positions=list(self._camp_pos.values()))
            if pts:
                off = self._train_scan_cursor % len(pts)
                pts = pts[off:] + pts[:off]
                self._log("INFO", f"[自动造兵] 还有 {len(pending)} 种兵营未定位，自动巡检主城建筑（读取名称丝带）...")
                for i, pt in enumerate(pts, start=1):
                    if not pending:
                        break
                    self._check_control()
                    self._train_scan_cursor = (off + i) % len(pts)
                    try:
                        if getattr(self, "_camera_panned_train", False):
                            self._recenter_home_city()
                            self._camera_panned_train = False
                        self._ensure_home_city()
                        _try_at(pt, None)
                        if pending:
                            self._dismiss_popups_safely(1)
                    except _BotAborted:
                        raise
                    except Exception as exc:
                        self._log("WARN", f"[自动造兵] 巡检点 ({pt[0]}, {pt[1]}) 异常（{exc}），已跳过。")
                        self._recover_between_tasks("自动造兵")
            self._train_scan_done_once = True
        elif pending:
            missing_names = "、".join(self._CAMP_PATTERNS[k][1] for k in pending)
            self._log("INFO", f"[自动造兵] 未定位兵营（{missing_names}）已完成过首轮巡检，本轮跳过盲扫。")

        if getattr(self, "_camera_panned_train", False):
            self._recenter_home_city()
            self._camera_panned_train = False
        self._dismiss_popups_safely(2)
        self.last_trained_count = started
        if started:
            self._log("SUCCESS", f"[自动造兵] 本轮共启动 {started} 个兵营造兵。")
        else:
            self._log("INFO", "[自动造兵] 本轮没有启动造兵（可能都在忙、资源不足或未找到对应建筑）。")
        return started

    def _find_city_idle_bubbles(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = (90, 80, 1080, 500)
    ) -> dict[str, tuple[int, int]]:
        """Detect floating '建造' (idle builder queue) and '研究' (idle research queue) pills in Home City.

        Two-stage filter:
          1. Locate pale sage-cream pill candidates (H 20..85, S 10..85, V 145..240, w 42..95, h 20..52)
          2. Verify exact text via OCR (prevents matching '招募', timestamps, or quest text).
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return {}
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        rx, ry, rw, rh = roi_1280
        x0, y0 = max(0, int(rx * sx)), max(0, int(ry * sy))
        x1, y1 = min(w, int((rx + rw) * sx)), min(h, int((ry + rh) * sy))
        if x1 <= x0 or y1 <= y0:
            return {}

        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        pill = cv2.inRange(hsv, (20, 10, 145), (85, 85, 240))
        pill = cv2.morphologyEx(pill, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(pill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cands: list[tuple[int, int, int, int]] = []
        for c in cs:
            bx, by, cw, ch = cv2.boundingRect(c)
            if 42 * sx <= cw <= 95 * sx and 20 * sy <= ch <= 52 * sy and cv2.contourArea(c) >= 600 * sx * sy:
                cands.append((x0 + bx, y0 + by, cw, ch))

        found: dict[str, tuple[int, int]] = {}
        if not cands:
            return found

        items = self._ocr_items(frame, roi_1280=roi_1280, min_conf=0.35)
        for it in items:
            if it.center is None:
                continue
            txt = self._normalize_ocr_text(it.text)
            if not txt or len(txt) > 8:
                continue
            for kind, pat in self._IDLE_BUBBLE_PATTERNS.items():
                if kind in found or not re.match(pat, txt, re.I):
                    continue
                ix, iy = it.center
                if any(
                    bx - 10 * sx <= ix <= bx + cw + 10 * sx
                    and by - 10 * sy <= iy <= by + ch + 10 * sy
                    for bx, by, cw, ch in cands
                ):
                    found[kind] = (ix, iy)
        return found

    def _find_city_help_bubble(self, frame: np.ndarray) -> Optional[MatchResult]:
        """Locate a floating Alliance Help / Request Help handshake bubble in Home City."""
        roi_city = (80, 100, 1120, 560)
        tpl_hit = self._match_templates(
            frame, ("city_help_bubble2.png", "city_help_bubble.png"), threshold=0.78, roi_1280=roi_city
        )
        if tpl_hit is not None:
            return tpl_hit

        items = self._ocr_items(frame, roi_1280=roi_city, min_conf=0.35)
        self._check_safety_guards(frame, items)
        return self._find_regex_in_items(
            [it for it in items if len(self._normalize_ocr_text(it.text)) <= 12],
            r"^(?:求助|联盟求助|请求帮助|Request\s*Help)$",
        )

    def _find_city_help_bubble_fast(self, frame: np.ndarray) -> Optional[MatchResult]:
        """Template-only handshake bubble check (no OCR) for cheap per-task polling."""
        return self._match_templates(
            frame, ("city_help_bubble2.png", "city_help_bubble.png"), threshold=0.78, roi_1280=(80, 100, 1120, 560)
        )

    def _tap_visible_help_bubbles(self, max_taps: int = 5, log_prefix: str = "[联盟求助]") -> int:
        """Tap all visible floating handshake / Request Help bubbles in Home City with anti-loop guard."""
        clicked = 0
        tapped_spots: list[tuple[int, int]] = []
        for _ in range(max(1, max_taps)):
            self._check_control()
            frame = self._capture()
            hit = self._find_city_help_bubble(frame)
            if hit is None or hit.center is None:
                break
            cx, cy = hit.center
            same_spot_count = sum(1 for px, py in tapped_spots if abs(px - cx) <= 30 and abs(py - cy) <= 30)
            if same_spot_count >= 2:
                break
            self._emit_frame(frame, [hit])
            tx, ty = self.driver.tap(cx, cy, jitter=3)
            tapped_spots.append((cx, cy))
            clicked += 1
            self._log(
                "SUCCESS",
                f"{log_prefix} 点击联盟求助气泡 ({tx}, {ty}, 来源={hit.text or hit.label})",
            )
            self._sleep(0.7)
        return clicked

    def task_request_alliance_help(self) -> int:
        """Scan Home City and tap all floating Alliance Help Request handshake bubbles."""
        self._set_task("自动联盟求助")
        self._log("INFO", ">>> 开始任务：自动联盟求助（扫描主城求助握手气泡）")
        self._ensure_home_city()
        clicked = self._tap_visible_help_bubbles(max_taps=5, log_prefix="[联盟求助]")
        if clicked > 0:
            self._log("SUCCESS", f"[联盟求助] 本轮共点击 {clicked} 个联盟求助气泡。")
        else:
            self._log("INFO", "[联盟求助] 当前主城未发现待点击的联盟求助气泡。")
        return clicked

    # --- In-City Resource Collection (Farm / Lumber Mill / Quarry / Goldmine) ---

    _CITY_RES_PATTERNS: dict[str, tuple[str, str]] = {
        "food": (r"^(?:农场|農場|Farm)$", "农场"),
        "wood": (r"^(?:木材厂|木材廠|伐木场|伐木場|Lumber\s*Mill)$", "木材厂"),
        "stone": (r"^(?:采石场|採石場|Quarry)$", "采石场"),
        "gold": (r"^(?:金矿|金礦|Goldmine)$", "金矿"),
    }

    def _identify_city_resource(
        self, frame: np.ndarray, items: Optional[list[MatchResult]] = None
    ) -> tuple[Optional[str], Optional[MatchResult]]:
        """Read the blue name ribbon of a selected resource building -> (res_key, title_item)."""
        if items is None:
            items = self._ocr_items(frame, roi_1280=(80, 100, 1100, 520), min_conf=0.3)
        levels = [
            it
            for it in items
            if it.center is not None
            and re.match(r"^(?:等级|等級|Lv\.?|Level)\s*\d+", self._normalize_ocr_text(it.text), re.I)
        ]
        for key, (pat, _zh) in self._CITY_RES_PATTERNS.items():
            for it in items:
                if it.center is None:
                    continue
                txt = self._normalize_ocr_text(it.text)
                if not txt or len(txt) > 12:
                    continue
                if not re.match(pat, txt, re.I):
                    continue
                if any(
                    abs(lv.center[0] - it.center[0]) < 100 and 15 < lv.center[1] - it.center[1] < 80
                    for lv in levels
                ):
                    return key, it
        return None, None

    def _locate_city_collect_hex(
        self, frame: np.ndarray, title: MatchResult
    ) -> Optional[tuple[int, int, int, int]]:
        """Rightmost pale-blue hexagon below the resource ribbon (requires >= 2 hexes: left=Info, right=Collect)."""
        if title.center is None:
            return None
        h, w = frame.shape[:2]
        tx, ty = title.center
        cands = [
            b
            for b in self._find_pale_blue_hexes(frame)
            if b[1] > ty + 55 * h / REF_H and abs(b[0] - tx) < 520 * w / REF_W
        ]
        if len(cands) < 2:
            return None
        rightmost = max(cands, key=lambda b: b[0])
        if self._blocked_overlap(frame, rightmost) > 0.35:
            return None
        return rightmost

    def _collect_selected_resource(self, res_key: str, title: MatchResult, frame: np.ndarray) -> bool:
        hexbox = self._locate_city_collect_hex(frame, title)
        if hexbox is None:
            return False
        cx, cy, _bw, _bh = hexbox
        self.driver.tap(cx, cy, jitter=4)
        self._sleep(0.45)
        zh_name = self._CITY_RES_PATTERNS[res_key][1]
        self._log("SUCCESS", f"[城内采集] 已采集【{zh_name}】({cx}, {cy})。")
        return True

    def _is_city_collect_due(self) -> bool:
        if self._last_city_collect_ts <= 0:
            return True
        interval_sec = max(60.0, float(self.config.city_collect_interval_minutes) * 60.0)
        return (time.monotonic() - self._last_city_collect_ts) >= interval_sec

    def _load_profile_resource_positions(self) -> dict[str, tuple[int, int]]:
        """Pull known resource building coords from current_profile if available."""
        out: dict[str, tuple[int, int]] = dict(self._city_resource_pos)
        prof = getattr(self, "current_profile", None)
        if prof is not None:
            name_map = {
                "food": ("农场",),
                "wood": ("木材厂", "伐木场"),
                "stone": ("采石场",),
                "gold": ("金矿",),
            }
            for key, names in name_map.items():
                if key in out:
                    continue
                for n in names:
                    pt = prof.first_pos(n)
                    if pt is not None:
                        out[key] = pt
                        break
        return out

    def _find_city_resource_bubbles(
        self, frame: np.ndarray, roi_1280: tuple[int, int, int, int] = (140, 120, 1010, 490)
    ) -> list[dict]:
        """Detect floating white (ready) and pale-yellow (full) resource bubbles in Home City.

        Returns list of dicts sorted with full (yellow) bubbles first:
          {"type": "food"|"wood"|"stone", "center": (cx, cy), "is_full": bool, "score": float}
        """
        import cv2

        if frame is None or frame.ndim != 3:
            return []
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        roi = self._scale_roi(frame, roi_1280)
        rx, ry, rw, rh = roi.x, roi.y, roi.w, roi.h
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return []

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m_white = cv2.inRange(hsv, (0, 0, 210), (180, 32, 255))
        m_yellow = cv2.inRange(hsv, (18, 25, 190), (36, 115, 255))
        mask = cv2.bitwise_or(m_white, m_yellow)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hits: list[dict] = []
        min_w, max_w = 30 * sx, 76 * sx
        min_h, max_h = 30 * sy, 88 * sy
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            aspect = bw / float(max(1, bh))
            if not (0.65 <= aspect <= 1.25):
                continue
            if cv2.contourArea(c) / float(max(1, bw * bh)) < 0.50:
                continue

            # Inner icon patch (avoid bottom pointer tip)
            px = int(bw * 0.20)
            py_top = int(bh * 0.16)
            py_bot = int(bh * 0.28)
            inner = hsv[y + py_top : y + bh - py_bot, x + px : x + bw - px]
            if inner.size == 0:
                continue

            wood_r = float(cv2.inRange(inner, (5, 90, 90), (20, 255, 255)).mean()) / 255.0
            food_r = float(cv2.inRange(inner, (36, 80, 90), (78, 255, 255)).mean()) / 255.0
            stone_r = float(cv2.inRange(inner, (90, 15, 95), (125, 90, 210)).mean()) / 255.0
            scores = {"wood": wood_r, "food": food_r, "stone": stone_r}
            rtype, rval = max(scores.items(), key=lambda kv: kv[1])
            # Reject non-resource bubbles (alliance handshake, tavern quest, troop icons, etc.)
            if rval < 0.22:
                continue

            bg_yellow_ratio = float(m_yellow[y : y + bh, x : x + bw].mean()) / 255.0
            is_full = bg_yellow_ratio >= 0.25
            cx = rx + x + bw // 2
            cy = ry + y + bh // 2
            if self._blocked_overlap(frame, (cx, cy, bw, bh)) > 0.45:
                continue

            hits.append(
                {
                    "type": rtype,
                    "center": (int(cx), int(cy)),
                    "is_full": is_full,
                    "score": round(rval, 3),
                }
            )

        # Full (yellow) bubbles first, then higher icon confidence
        hits.sort(key=lambda d: (0 if d["is_full"] else 1, -d["score"]))
        return hits

    def task_city_collect(self) -> int:
        """Collect one building of each resource type without repeatedly tapping non-resource buildings."""
        self._set_task("城内采集")
        self._log("INFO", ">>> 开始任务：城内采集（每种资源建筑仅点击一次）")
        # 进入前先确保主城无残留弹窗、无残留选中环
        self._dismiss_popups_safely(2)
        self._ensure_home_city()
        self._recenter_home_city()
        self._deselect_building()

        collected_keys: set[str] = set()
        # 0) Bubble-only path (zero popups / zero selection rings / zero blind taps)
        frame = self._capture()
        bubbles = self._find_city_resource_bubbles(frame)
        if not bubbles:
            self._last_city_collect_ts = time.monotonic()
            self._log(
                "INFO",
                f"[城内采集] 当前主城未检测到资源气泡，直接跳过本轮城内采集"
                f"（下次在 {self.config.city_collect_interval_minutes:g} 分钟后）。",
            )
            return 0

        zh_map = {"food": "粮食", "wood": "木材", "stone": "石头"}
        for b in bubbles:
            rtype = b["type"]
            if rtype in collected_keys:
                continue
            self._check_control()
            bx, by = b["center"]
            self.driver.tap(bx, by, jitter=5)
            self._sleep(0.35)
            collected_keys.add(rtype)
            tag = "满载黄底" if b["is_full"] else "白底"
            self._log("SUCCESS", f"[城内采集] 已直接点击{tag}气泡收取【{zh_map.get(rtype, rtype)}】({bx}, {by})。")
        self._last_city_collect_ts = time.monotonic()
        self._log(
            "INFO",
            f"[城内采集] 本次通过气泡共采集 {len(collected_keys)} 类资源"
            f"（下次在 {self.config.city_collect_interval_minutes:g} 分钟后）。",
        )
        return len(collected_keys)

        known_pos = self._load_profile_resource_positions()

        # Default target types: only require gold when a Goldmine is already known/recorded
        target_keys = ("food", "wood", "stone", "gold") if "gold" in known_pos else ("food", "wood", "stone")

        # 1) Direct path: tap ONLY pinned/cached resource building coordinates
        for key, pt in list(known_pos.items()):
            if key in collected_keys:
                continue
            self._check_control()
            # 强制检查：点前必须无选中环，绝不点到上一个建筑弹出的按钮
            if not self._deselect_building():
                self._log("WARN", "[城内采集] 未能清除上一个建筑选中环，跳过本次缓存点击以防误触。")
                continue
            self._tap_calibrated_building(pt, reason="城内采集", wait_after=0.85, jitter=3)
            frame = self._capture()
            det_key, title = self._identify_city_resource(frame)
            if det_key == key and title is not None:
                if self._collect_selected_resource(key, title, frame):
                    collected_keys.add(key)
            else:
                self._log("WARN", f"[城内采集] 缓存坐标 {pt} 未识别为【{self._CITY_RES_PATTERNS[key][1]}】，保留档案坐标并跳过。")
            # 无论成功或失败，点完必须彻底清环/关弹窗！
            self._deselect_building()

        # 2) One-time discovery scan (only when NO bubbles collected AND NO cached/calibrated coords exist yet)
        missing_keys = [k for k in target_keys if k not in collected_keys]
        if missing_keys and not self._city_collect_scanned_once and not known_pos and not collected_keys:
            self._log("INFO", f"[城内采集] 首次定位缺失资源建筑：{missing_keys}（定位完成后不再盲扫）")
            for x, y in self._build_city_scan_points():
                if all(k in collected_keys for k in target_keys):
                    break
                self._check_control()
                # 点前必须确保无选中环、无弹窗
                if not self._deselect_building():
                    continue
                if self._blocked_overlap(self._capture(), (x, y, 40, 40)) > 0.5:
                    continue
                self._tap_ref(x, y, wait_after=0.6)
                frame = self._capture()
                det_key, title = self._identify_city_resource(frame)
                if det_key is not None and title is not None:
                    self._city_resource_pos.setdefault(det_key, (x, y))
                    prof = getattr(self, "current_profile", None)
                    if prof is not None:
                        prof.record_building(self._CITY_RES_PATTERNS[det_key][1], (x, y))
                    if det_key not in collected_keys:
                        if self._collect_selected_resource(det_key, title, frame):
                            collected_keys.add(det_key)
                # 扫完当前点立刻清环（即使点中了非资源建筑，也会安全收起它的按钮环，不触发连环误点！）
                self._deselect_building()
            self._city_collect_scanned_once = True
            prof = getattr(self, "current_profile", None)
            if prof is not None:
                self.profile_store.save_profile(prof)
        elif missing_keys:
            self._log(
                "INFO",
                f"[城内采集] 本轮未采集到 {missing_keys}（可能已收空、坐标偏移或未校准），跳过 22 点盲扫以免误点其他建筑。",
            )

        self._last_city_collect_ts = time.monotonic()
        self._log(
            "INFO",
            f"[城内采集] 本次共采集 {len(collected_keys)} 类资源"
            f"（下次在 {self.config.city_collect_interval_minutes:g} 分钟后）。",
        )
        return len(collected_keys)

    # --- Governor Profile & First-Time City Building Scan ---

    _PROFILE_LABEL_NOISE = re.compile(
        r"执政官资料|Governor\s*Profile|联盟|文明|战力|击杀积分|赛季功勋|历史最高|未开启|ID[:：]?",
        re.I,
    )
    _KNOWN_BUILDINGS = (
        "市政厅", "城堡", "箭塔", "学院", "兵营", "靶场", "马厩", "攻城武器厂", "警戒塔",
        "城墙", "医院", "商栈", "联盟中心", "仓库", "酒馆", "斥候营地",
        "农场", "伐木场", "采石场", "金矿", "铁匠铺", "驿站", "纪念碑",
        "工人小屋", "建筑工人小屋",
    )
    _PROFILE_NAME_TO_CAMP_KEY = {
        "兵营": "barracks",
        "靶场": "archery",
        "马厩": "stable",
        "攻城武器厂": "siege",
    }

    def _is_profile_modal_open(self, frame: np.ndarray) -> bool:
        items = self._ocr_items(frame, roi_1280=ROI_PROFILE_TITLE, min_conf=0.35)
        return self._find_regex_in_items(items, r"执政官资料|Governor\s*Profile") is not None

    def _parse_governor_profile(self, items: list[MatchResult]) -> tuple[str, str, str]:
        """Extract (governor_id, governor_name, alliance) from Governor Profile OCR items."""
        gov_id = ""
        gov_name = ""
        alliance = ""
        for it in items:
            txt = self._normalize_ocr_text(it.text)
            if not txt:
                continue
            if not gov_id:
                m_id = re.search(r"(?:ID|Id|id)\s*[:：]?\s*(\d{5,15})", txt)
                if m_id:
                    gov_id = m_id.group(1)
                    continue
            if not alliance and txt.startswith("[") and "]" in txt:
                alliance = txt
                continue

        candidates: list[MatchResult] = []
        for it in items:
            txt = self._normalize_ocr_text(it.text)
            if not txt or len(txt) > 24 or it.center is None:
                continue
            if self._PROFILE_LABEL_NOISE.search(txt):
                continue
            if re.fullmatch(r"[\d,\.万亿]+", txt):
                continue
            if txt.startswith("[") and "]" in txt:
                continue
            candidates.append(it)

        if candidates:
            best = min(candidates, key=lambda x: x.center[1])
            gov_name = self._normalize_ocr_text(best.text)
        if not gov_name and gov_id:
            gov_name = f"执政官{gov_id}"
        return gov_id, gov_name, alliance

    def _close_profile_modal(self) -> None:
        """Close Governor Profile modal via detected X or (1182, 58) — never Android BACK."""
        frame = self._capture()
        state, hit = self.detect_gui_state(frame)
        if state == "WINDOW" and hit is not None and hit.center is not None:
            self.driver.tap(hit.center[0], hit.center[1], jitter=3)
            self._sleep(0.6)
            return
        self._tap_ref(*POS_PROFILE_CLOSE_X, wait_after=0.6)

    def _read_selected_building_name(
        self, frame: np.ndarray, items: Optional[list[MatchResult]] = None
    ) -> Optional[str]:
        """Read building name from the blue ribbon directly above '等级 X' / 'Lv. X'."""
        ocr_items = (
            items
            if items is not None
            else self._ocr_items(frame, roi_1280=(80, 55, 1100, 565), min_conf=0.3)
        )
        items = ocr_items
        levels = [
            it
            for it in items
            if it.center is not None
            and re.match(r"^(?:等级|等級|Lv\.?|Level)\s*\d+", self._normalize_ocr_text(it.text), re.I)
        ]
        if not levels:
            return None
        for it in items:
            if it.center is None:
                continue
            txt = self._normalize_ocr_text(it.text)
            if not txt or len(txt) > 10:
                continue
            if re.match(r"^(?:等级|等級|Lv\.?|Level)\s*\d+", txt, re.I):
                continue
            if any(
                abs(lv.center[0] - it.center[0]) < 100 and 15 < lv.center[1] - it.center[1] < 80
                for lv in levels
            ):
                for std_name in self._KNOWN_BUILDINGS:
                    if std_name in txt or txt in std_name:
                        return std_name
                return txt
        return None

    def _apply_profile_building_hints(self, profile: GovernorProfile) -> None:
        """Pre-populate known camp positions into self._camp_pos for troop training."""
        for zh_name, camp_key in self._PROFILE_NAME_TO_CAMP_KEY.items():
            pt = profile.first_pos(zh_name)
            if pt is not None:
                self._camp_pos[camp_key] = pt

    def _reset_profile_runtime_caches(self) -> None:
        """Clear all building-coordinate runtime caches when switching Governor profiles."""
        self._camp_pos.clear()
        self._camp_miss_count.clear()
        self._train_scan_done_once = False
        self._city_resource_pos.clear()
        self._city_collect_scanned_once = False
        self._last_city_collect_ts = 0.0
        self._consecutive_adb_failures = 0
        self._ring_anchor = None
        self._current_city_view = "center"
        self._current_cam_offset = (0.0, 0.0)
        self._current_zoom_steps = 0
        self._center_ref_gray = None

    def clear_recorded_buildings(self, current_only: bool = True) -> int:
        """Clear recorded building coords from disk & reset all runtime caches so next run re-scans."""
        target_key = self.current_profile.key if (current_only and self.current_profile is not None) else None
        cleared = self.profile_store.clear_buildings(key=target_key)
        if self.current_profile is not None and (target_key is None or target_key == self.current_profile.key):
            self.current_profile.clear_buildings()
        self._reset_profile_runtime_caches()
        self._log("INFO", f"[档案清理] 已清除 {cleared} 个执政官档案的建筑坐标，下次运行将重新扫描定位。")
        return cleared

    def _estimate_frame_shift(
        self, ref_gray: np.ndarray, cur_frame: np.ndarray
    ) -> Optional[tuple[float, float]]:
        """Estimate pixel translation (dx, dy) from ref_gray -> cur_frame via cv2.phaseCorrelate.

        Crops the central playfield (280..1000, 140..540) to ignore static HUD edges & chat bar.
        """
        import cv2

        if ref_gray is None or cur_frame is None or cur_frame.ndim != 3:
            return None
        cur_gray = cv2.cvtColor(cur_frame, cv2.COLOR_BGR2GRAY)
        h, w = cur_gray.shape[:2]
        if ref_gray.shape != cur_gray.shape:
            return None
        x0, y0 = int(280 * w / REF_W), int(140 * h / REF_H)
        x1, y1 = int(1000 * w / REF_W), int(540 * h / REF_H)
        a = np.float32(ref_gray[y0:y1, x0:x1])
        b = np.float32(cur_gray[y0:y1, x0:x1])
        (dx, dy), response = cv2.phaseCorrelate(a, b)
        if response < 0.08:
            return None
        # Convert to 1280x720 reference pixels
        return (float(dx) * REF_W / w, float(dy) * REF_H / h)

    def _move_city_camera_to(self, view: str, force_recenter: bool = False) -> tuple[float, float]:
        """Move Home City camera to a canonical view with zero cumulative drift."""
        import cv2

        if view not in CITY_CAMERA_SWIPES:
            view = "center"
        if not force_recenter and self._current_city_view == view:
            return self._current_cam_offset

        # Always recenter via Home/Map toggle before panning to prevent cumulative swipe drift
        self._recenter_home_city()
        base_frame = self._capture()
        if base_frame is not None and base_frame.ndim == 3:
            self._center_ref_gray = cv2.cvtColor(base_frame, cv2.COLOR_BGR2GRAY)
        self._current_city_view = "center"
        self._current_cam_offset = (0.0, 0.0)
        self._current_zoom_steps = 0

        swipe_spec = CITY_CAMERA_SWIPES[view]
        if swipe_spec is not None:
            x1, y1, x2, y2, dur = swipe_spec
            p1 = self._scale_pt(base_frame, x1, y1)
            p2 = self._scale_pt(base_frame, x2, y2)
            self.driver.swipe(p1[0], p1[1], p2[0], p2[1], duration_ms=dur)
            self._sleep(0.7)
            after = self._capture()
            shift = self._estimate_frame_shift(self._center_ref_gray, after)
            if shift is not None:
                self._current_cam_offset = shift
            else:
                # Fallback to ideal requested swipe vector
                self._current_cam_offset = (float(x2 - x1), float(y2 - y1))
            self._current_city_view = view
            self._log(
                "INFO",
                f"[镜头移动] 已切换视角至 {view}（实测位移 dx={self._current_cam_offset[0]:.0f}, dy={self._current_cam_offset[1]:.0f}）",
            )
        return self._current_cam_offset

    def _tap_building_anchor(self, anchor: dict, wait_after: float = 0.6) -> tuple[int, int]:
        """Switch to the recorded canonical view and tap the drift-compensated building coordinate."""
        view = str(anchor.get("view") or "center")
        target_x = float(anchor["x"])
        target_y = float(anchor["y"])
        rec_dx = float(anchor.get("dx", 0.0))
        rec_dy = float(anchor.get("dy", 0.0))

        cur_dx, cur_dy = self._move_city_camera_to(view)
        # Compensate any difference between recorded camera shift and actual current shift
        adj_x = int(round(target_x + (cur_dx - rec_dx)))
        adj_y = int(round(target_y + (cur_dy - rec_dy)))
        adj_x = max(80, min(REF_W - 80, adj_x))
        adj_y = max(110, min(REF_H - 110, adj_y))
        return self._tap_ref(adj_x, adj_y, wait_after=wait_after, jitter=3)

    def _get_effective_tavern_pos(self) -> Optional[tuple[int, int]]:
        prof = self.current_profile
        if prof is None:
            return None
        pt = prof.first_pos("酒馆")
        return (int(pt[0]), int(pt[1])) if pt is not None else None

    def _find_blue_hex_recruit(self, frame: np.ndarray) -> Optional[MatchResult]:
        """Locate the Tavern blue magnifying-glass Recruit hexagon (1 pitch right of green Upgrade hex)."""
        import cv2

        if frame is None or frame.ndim != 3:
            return None
        green = self._find_green_hex_upgrade(frame, roi_1280=(0, 100, 1280, 620))
        if green is None or green.rect is None:
            return None
        h, w = frame.shape[:2]
        g = green.rect
        sc = min(w / float(REF_W), h / float(REF_H))
        pitch = int(round(135 * sc))
        cx = g.x + g.w // 2 + pitch
        cy = g.y + g.h // 2
        half = int(round(42 * sc))
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        patch = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        bluish = cv2.inRange(hsv, (90, 25, 120), (130, 255, 255))
        if cv2.countNonZero(bluish) / float(bluish.size) < 0.14:
            return None
        return MatchResult(
            found=True,
            rect=Rect(cx - half, cy - half, 2 * half, 2 * half),
            confidence=0.72,
            text="",
            label="酒馆蓝色放大镜招募按钮",
        )

    def _find_free_blue_open_buttons(
        self, frame: np.ndarray, items: list[MatchResult]
    ) -> list[MatchResult]:
        """Return OCR hits reading '开启'/'Open' ONLY when seated on a blue button (never gems/keys)."""
        import cv2

        if frame is None or frame.ndim != 3 or not items:
            return []
        h, w = frame.shape[:2]
        sx, sy = w / float(REF_W), h / float(REF_H)
        pad_x, pad_y = max(24, int(round(65 * sx))), max(12, int(round(24 * sy)))
        hits: list[MatchResult] = []
        for it in items:
            if it.center is None:
                continue
            txt = self._normalize_ocr_text(it.text)
            if not re.match(r"^(?:开启|開啟|Open)$", txt, re.I):
                continue
            cx, cy = it.center
            x0, x1 = max(0, cx - pad_x), min(w, cx + pad_x)
            y0, y1 = max(0, cy - pad_y), min(h, cy + pad_y)
            patch = frame[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            blue_mask = cv2.inRange(hsv, (88, 60, 100), (128, 255, 255))
            if cv2.countNonZero(blue_mask) / float(blue_mask.size) >= 0.25:
                hits.append(it)
        hits.sort(key=lambda r: r.center[0] if r.center else 0)
        return hits

    def task_tavern_recruit(self) -> int:
        """Open calibrated Tavern -> tap blue magnifying-glass Recruit hex -> claim free blue '开启' chests."""
        self._set_task("招募（酒馆免费开宝箱）")
        self._log("INFO", ">>> 开始任务：招募（酒馆免费开启宝箱）")
        tavern_pos = self._get_effective_tavern_pos()
        if not tavern_pos:
            self._log("INFO", "[招募] 当前档案尚未标定【酒馆】坐标，跳过本轮。")
            return 0

        self._dismiss_popups_safely(2)
        if not self._ensure_home_city():
            self._log("WARN", "[招募] 未能返回主城，跳过本轮招募。")
            return 0

        tx, ty = tavern_pos
        self._ring_anchor = (tx, ty)
        actual_pt = self._tap_calibrated_building((tx, ty), reason="招募", wait_after=1.1, jitter=4)
        chk_frame = self._capture()
        chk_items = self._ocr_items(chk_frame)
        self._check_safety_guards(chk_frame, chk_items)

        selected_name = self._read_selected_building_name(chk_frame, chk_items)
        if selected_name and not re.search(r"酒馆|Tavern", selected_name, re.I):
            self._log(
                "WARN",
                f"[招募] 误点到了【{selected_name}】（目标应为【酒馆】，实际点击 {actual_pt}），已取消选中并跳过本轮。",
            )
            self._deselect_building()
            return 0

        rec_hex = self._find_blue_hex_recruit(chk_frame)
        if rec_hex is None or rec_hex.center is None:
            pale_cnt = len(self._find_pale_blue_hexes(chk_frame))
            has_green = self._find_green_hex_upgrade(chk_frame, roi_1280=(0, 100, 1280, 620)) is not None
            sample_ocr = ", ".join(
                t for t in (self._normalize_ocr_text(it.text) for it in chk_items) if t
            )[:80]
            self._log(
                "WARN",
                f"[招募] 未在酒馆操作环检测到蓝色放大镜【招募】按钮（选中建筑: {selected_name or '未识别'}，"
                f"实际点击: {actual_pt}，原始标定: {tavern_pos}，绿六边形: {'有' if has_green else '无'}，"
                f"浅蓝六边形: {pale_cnt}个，画面文字: {sample_ocr or '无'}），跳过本轮。",
            )
            self._deselect_building()
            return 0

        self._emit_frame(chk_frame, [rec_hex])
        self.driver.tap(rec_hex.center[0], rec_hex.center[1], jitter=3)
        self._log(
            "INFO",
            f"[招募] 点击酒馆蓝色放大镜【招募】按钮 ({rec_hex.center[0]}, {rec_hex.center[1]})，正在进入招募界面...",
        )
        self._sleep(1.4)

        opened = 0
        for _ in range(3):
            self._check_control()
            rec_frame = self._capture()
            rec_items = self._ocr_items(rec_frame, roi_1280=(80, 120, 1120, 560), min_conf=0.35)
            self._check_safety_guards(rec_frame, rec_items)
            btns = self._find_free_blue_open_buttons(rec_frame, rec_items)
            if not btns:
                break
            btn = btns[0]
            if btn.center is None:
                break
            self._emit_frame(rec_frame, [btn])
            self.driver.tap(btn.center[0], btn.center[1], jitter=3)
            opened += 1
            self._log(
                "SUCCESS",
                f"[招募] 检测到蓝色【开启】按钮 ({btn.center[0]}, {btn.center[1]})，免费开启宝箱（第 {opened} 个）...",
            )
            self._sleep(1.8)
            # Dismiss reward popup/animation if shown (tap lower blank area, never BACK)
            self._tap_ref(640, 620, wait_after=0.9, jitter=8)

        self._dismiss_popups_safely(2)
        self._log("INFO", f"[招募] 本轮共免费开启 {opened} 个酒馆宝箱。")
        return opened

    def _get_effective_academy_pos(self) -> Optional[tuple[int, int]]:
        """Prefer current Governor profile's Academy coordinate; fallback to global config."""
        prof = getattr(self, "current_profile", None)
        if prof is not None:
            if prof.tech_academy_pos is not None and len(prof.tech_academy_pos) == 2:
                return (int(prof.tech_academy_pos[0]), int(prof.tech_academy_pos[1]))
            pt = prof.first_pos("学院")
            if pt is not None:
                return pt
        return self.config.tech_academy_pos

    def _get_effective_upgrade_positions(self) -> list[tuple[int, int]]:
        """Prefer current Governor profile's pinned upgrade positions; fallback to global config."""
        prof = getattr(self, "current_profile", None)
        if prof is not None and prof.upgrade_building_positions:
            return [(int(p[0]), int(p[1])) for p in prof.upgrade_building_positions if len(p) == 2]
        return self.config.effective_upgrade_positions()

    def task_identify_governor_profile(self) -> Optional[GovernorProfile]:
        self._set_task("识别执政官档案")
        self._ensure_home_city()
        self._tap_ref(*POS_GOVERNOR_AVATAR, wait_after=1.0)
        frame = self._capture()
        if not self._is_profile_modal_open(frame):
            self._log("WARN", "未检测到执政官资料弹窗，跳过档案识别。")
            return None
        items = self._ocr_items(frame, roi_1280=ROI_PROFILE_INFO, min_conf=0.3)
        gov_id, gov_name, alliance = self._parse_governor_profile(items)
        self._close_profile_modal()
        if not gov_id and not gov_name:
            self._log("WARN", "未能从执政官资料界面识别到 ID 或名字。")
            return None
        profile, is_new = self.profile_store.get_or_create(gov_id, gov_name, alliance)
        self.profile_store.save_profile(profile)
        prev_key = self.current_profile.key if self.current_profile is not None else None
        if prev_key != profile.key:
            self._reset_profile_runtime_caches()
            if prev_key is not None:
                self._log("INFO", f"[档案切换] 检测到切换执政官 ({prev_key} → {profile.key})，已清空上一角色建筑缓存。")
        self.current_profile = profile
        self._apply_profile_building_hints(profile)
        self._log(
            "INFO",
            f"{'新建' if is_new else '载入'}执政官档案: {profile.name} "
            f"(ID={profile.governor_id or '未知'})，已记录建筑 {len(profile.buildings)} 类。",
        )
        return profile

    def task_scan_city_buildings(self) -> int:
        """One-time safe multi-view scan of Home City to record building names & relative anchors."""
        if self.current_profile is None:
            return 0
        self._set_task("首次建档：扫描主城建筑")
        self._ensure_home_city()
        self._recenter_home_city()
        if self.driver.zoom("out", steps=3):
            self._current_zoom_steps = -3
            self._sleep(0.5)
            self._log("INFO", "[镜头缩放] 已拉远主城视野以便完整展示边缘建筑。")
        added = 0
        for view in CITY_SCAN_VIEWS:
            cur_dx, cur_dy = self._move_city_camera_to(view)
            for x, y in self._build_city_scan_points():
                self._check_control()
                if self._blocked_overlap(self._capture(), (x, y, 40, 40)) > 0.5:
                    continue
                self._tap_ref(x, y, wait_after=0.55)
                frame = self._capture()
                name = self._read_selected_building_name(frame)
                if name:
                    if self.current_profile.record_building_anchor(
                        name, x, y, view=view, cam_dx=cur_dx, cam_dy=cur_dy, zoom=self._current_zoom_steps
                    ):
                        added += 1
                        self._log(
                            "INFO",
                            f"已记录建筑: {name} @ view={view} ({x}, {y}) [offset=({cur_dx:.0f},{cur_dy:.0f})]",
                        )
                    # 点主城下方安全空地取消选中，避免下次点到同一座建筑的按钮环
                    self._tap_ref(640, 600, wait_after=0.25)
                else:
                    self._dismiss_popups_safely(1)
        self._move_city_camera_to("center")
        self.profile_store.save_profile(self.current_profile)
        self._apply_profile_building_hints(self.current_profile)
        self._log("SUCCESS", f"建筑扫描完成，新增记录 {added} 个位置。")
        return added

    # =========================================================================
    # Task Fault Isolation & Main Loop
    # =========================================================================

    def _recover_between_tasks(self, prev_task: str) -> None:
        """Clean up any leftover modal safely between tasks (OSROKBOT-style state recovery without BACK)."""
        self._check_control()
        try:
            self._dismiss_popups_safely(2)
        except _BotAborted:
            raise
        except Exception as exc:
            self._log("WARN", f"[{prev_task}] 清理残留弹窗时发生异常（{exc}），将继续执行下一任务。")

    def _run_task_safely(self, label: str, fn: Callable[[], object]) -> tuple[bool, object]:
        """Run one task with fault isolation: any non-abort failure skips to the next task instead of stopping."""
        self._check_control()
        if self.config.enable_alliance_request and fn != self.task_request_alliance_help:
            try:
                f0 = self._capture()
                if self.detect_gui_state(f0)[0] == "HOME" and self._find_city_help_bubble_fast(f0) is not None:
                    self._tap_visible_help_bubbles(max_taps=3, log_prefix="[联盟求助·及时]")
            except _BotAborted:
                raise
            except Exception:
                pass
        try:
            return True, fn()
        except _BotAborted:
            raise
        except Exception as exc:
            if self._is_adb_connection_error(exc):
                limit = int(getattr(self.config, "max_consecutive_adb_failures", 5) or 0)
                if limit > 0 and self._consecutive_adb_failures >= limit:
                    raise _BotAborted(f"ADB consecutive failures ({self._consecutive_adb_failures})") from exc
            self._log("WARN", f"[{label}] 执行受阻或出错（{exc}），已跳过并继续执行下一个任务...")
            self._recover_between_tasks(label)
            return False, None

    def _run_end_of_cycle_recheck(self) -> tuple[bool, list[str]]:
        """Before ending a cycle, re-verify enabled tasks so newly freed queues never sit idle.

        Returns (did_new_work, summary_parts).
        """
        recheck_parts: list[str] = []
        did_work = False

        self._check_control()
        self._dismiss_popups_safely(2)
        self._ensure_home_city()

        recheck_idle_bubbles: dict[str, tuple[int, int]] = {}
        if self.config.enable_upgrade or self.config.enable_tech:
            recheck_idle_bubbles = self._find_city_idle_bubbles(self._capture())

        # 1. Building upgrades
        if self.config.enable_upgrade:
            if "build" in recheck_idle_bubbles:
                self._log("INFO", "[终检-建筑升级] 主城仍检测到【建造】空闲气泡，立即补建/升级...")
            ok, upg_val = self._run_task_safely("终检-建筑升级", self.task_upgrade_building)
            if ok and bool(upg_val):
                did_work = True
                recheck_parts.append(f"补升建筑{self.last_upgraded_count}座")

        # 2. Tech research
        if self.config.enable_tech:
            if "research" in recheck_idle_bubbles:
                self._log("INFO", "[终检-科研升级] 主城仍检测到【研究】空闲气泡，立即补点研究...")
            ok, tech_val = self._run_task_safely("终检-科技研究", self.task_upgrade_tech)
            if ok and bool(tech_val):
                did_work = True
                recheck_parts.append("补启科技")

        # 3. Troop training (highlight if idle 'Zzz' animation is still visible on screen)
        if self.config.enable_train:
            zzz_idle = self._detect_idle_zzz_multiframe(frames=2, interval=0.4)
            if zzz_idle:
                self._log(
                    "INFO",
                    f"[终检-自动造兵] 主城仍检测到 {len(zzz_idle)} 处空闲 [Zzz] 动画，造兵尚未完成，立即补造...",
                )
            ok, tr_val = self._run_task_safely("终检-自动造兵", self.task_train_troops)
            if ok and int(tr_val or 0) > 0:
                did_work = True
                recheck_parts.append(f"补造兵{int(tr_val)}处")

        # 4. Alliance help request bubbles (often spawn right after starting upgrades/tech above)
        if self.config.enable_alliance_request:
            ok, req_val = self._run_task_safely("终检-联盟求助", self.task_request_alliance_help)
            if ok and int(req_val or 0) > 0:
                did_work = True
                recheck_parts.append(f"补点求助{int(req_val)}次")

        # 5. Gather check (only if march queue is still free)
        if self.config.enable_gather:
            try:
                frame = self._capture()
                is_full, _q_status = self._check_march_queue_status(frame, "[终检-野外采集]")
                has_free_queue = not is_full
            except Exception:
                has_free_queue = True
            if has_free_queue:
                ok, g_val = self._run_task_safely("终检-野外采集", self.task_gather_resource)
                if ok and int(g_val or 0) > 0:
                    did_work = True
                    recheck_parts.append(f"补派采集{int(g_val)}队")

        # 6. Claim any quests completed by the actions above
        if self.config.enable_quests and did_work:
            ok, q_val = self._run_task_safely("终检-任务领取", self.task_claim_quests)
            if ok and int(q_val or 0) > 0:
                recheck_parts.append(f"补领任务{int(q_val)}项")

        return did_work, recheck_parts

    def _build_cycle_task_plan(self) -> list[str]:
        """Build safe per-cycle task execution order.

        Dependency stages preserved:
        1) 新手教程 (first if enabled, so tutorial overlay doesn't block other tasks)
        2) 主城内独立任务 (shuffled each cycle when randomize_task_order=True)
        3) 联盟求助 (after home-city upgrades/tech start so newly queued tasks get helped)
        4) 野外地图任务 (shuffled each cycle when randomize_task_order=True, avoids redundant map toggles)
        """
        stage_first: list[str] = []
        if self.config.enable_tutorial:
            stage_first.append("新手教程")

        stage_city: list[str] = []
        if self.config.enable_city_collect and self._is_city_collect_due():
            stage_city.append("城内采集")
        if self.config.enable_quests:
            stage_city.append("任务领取")
        if self.config.enable_tavern_recruit:
            stage_city.append("招募")
        if self.config.enable_alliance_help:
            stage_city.append("联盟帮助")
        if self.config.enable_upgrade:
            stage_city.append("建筑升级")
        if self.config.enable_tech:
            stage_city.append("科技研究")
        if self.config.enable_train:
            stage_city.append("自动造兵")

        stage_post_city: list[str] = []
        if self.config.enable_alliance_request:
            stage_post_city.append("联盟求助")

        stage_map: list[str] = []
        if self.config.enable_gather:
            stage_map.append("野外采集")
        if self.config.enable_barbarians:
            stage_map.append("打野蛮人")

        if getattr(self.config, "randomize_task_order", True):
            random.shuffle(stage_city)
            random.shuffle(stage_map)

        return stage_first + stage_city + stage_post_city + stage_map

    def run(self, max_cycles: int = 0) -> bool:
        """Run all enabled tasks in sequence; a failing task never blocks subsequent tasks or future cycles."""
        self._stop_event.clear()
        self._pause_event.set()
        self.cycles_completed = 0
        self._last_city_collect_ts = 0.0

        if not self.driver.is_connected:
            self.driver.connect()

        self._emit_state("running")
        self._log("INFO", "启动【万国觉醒 · 一键任务中心】挂机循环...")

        try:
            if self.config.enable_profile_sync:
                _, prof = self._run_task_safely("执政官档案识别", self.task_identify_governor_profile)
                if prof is not None and not prof.has_buildings():
                    if self.config.require_manual_calibration_on_new_profile and self.callbacks.on_calibration_needed:
                        self._set_task("切换至主城准备标定建筑")
                        self._dismiss_popups_safely(2)
                        in_home = self._ensure_home_city()
                        if in_home:
                            self._recenter_home_city(reason="首次建档")
                        post_state, _ = self.detect_gui_state(self._capture())
                        if not in_home or post_state == "MAP":
                            self._log(
                                "WARN",
                                f"[首次建档] 未能确认已返回主城（当前状态: {post_state}），已跳过弹出建筑标定向导，避免在野外标定。",
                            )
                        else:
                            self._set_task("等待手动标定建筑位置")
                            self._log("INFO", f"[首次建档] 已确认处于主城界面，执政官 {prof.name} 尚无建筑记录，已弹出标定向导（请勿缩放）。")
                            saved = bool(self.callbacks.on_calibration_needed(prof))
                            if saved:
                                self.profile_store.save_profile(prof)
                                self._apply_profile_building_hints(prof)
                                self._log("SUCCESS", f"[首次建档] 已保存 {len(prof.building_anchors)} 类建筑坐标。")
                            else:
                                self._log("WARN", "[首次建档] 用户取消或未完成建筑标定。")
                    elif self.config.auto_scan_buildings_on_new_profile:
                        self._run_task_safely("首次建档建筑扫描", self.task_scan_city_buildings)

            while True:
                self._check_control()
                self.cycles_completed += 1
                self._log("INFO", f"========== 开始第 {self.cycles_completed} 轮任务循环 ==========")

                summary_parts: list[str] = []
                any_action_succeeded = False

                plan = self._build_cycle_task_plan()
                if plan:
                    self._log("INFO", f"[本轮顺序] {' → '.join(plan)}")

                def _exec_task(task_key: str) -> None:
                    nonlocal any_action_succeeded
                    if task_key == "新手教程":
                        ok, _ = self._run_task_safely("新手教程", self.task_tutorial)
                        if ok:
                            summary_parts.append("新手教程: 已巡检")
                            any_action_succeeded = True
                        else:
                            summary_parts.append("新手教程: 已跳过(异常)")
                    elif task_key == "城内采集":
                        ok, c_val = self._run_task_safely("城内采集", self.task_city_collect)
                        if ok:
                            c_cnt = int(c_val or 0)
                            summary_parts.append(f"城内采集: {c_cnt}类")
                            if c_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("城内采集: 已跳过(异常)")
                    elif task_key == "任务领取":
                        ok, claimed_val = self._run_task_safely("任务领取", self.task_claim_quests)
                        if ok:
                            claimed = int(claimed_val or 0)
                            summary_parts.append(f"任务领取: {claimed}项")
                            if claimed > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("任务领取: 已跳过(异常)")
                    elif task_key == "招募":
                        ok, rec_val = self._run_task_safely("招募", self.task_tavern_recruit)
                        if ok:
                            rec_cnt = int(rec_val or 0)
                            summary_parts.append(f"招募: {rec_cnt}次")
                            if rec_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("招募: 已跳过(异常)")
                    elif task_key == "联盟帮助":
                        ok, _ = self._run_task_safely("联盟帮助", self.task_alliance_help)
                        if ok:
                            summary_parts.append("联盟帮助: 已执行")
                            any_action_succeeded = True
                        else:
                            summary_parts.append("联盟帮助: 已跳过(异常)")
                    elif task_key == "建筑升级":
                        ok, upg_val = self._run_task_safely("建筑升级", self.task_upgrade_building)
                        if ok:
                            upgraded = bool(upg_val)
                            summary_parts.append(
                                f"建筑升级: 已启动{self.last_upgraded_count}座" if upgraded else "建筑升级: 未启动"
                            )
                            if upgraded:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("建筑升级: 已跳过(异常)")
                    elif task_key == "科技研究":
                        ok, tech_val = self._run_task_safely("科技研究", self.task_upgrade_tech)
                        if ok:
                            tech_ok = bool(tech_val)
                            summary_parts.append("科技研究: 已启动" if tech_ok else "科技研究: 未启动")
                            if tech_ok:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("科技研究: 已跳过(异常)")
                    elif task_key == "自动造兵":
                        ok, tr_val = self._run_task_safely("自动造兵", self.task_train_troops)
                        if ok:
                            tr_cnt = int(tr_val or 0)
                            summary_parts.append(f"自动造兵: {tr_cnt}处")
                            if tr_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("自动造兵: 已跳过(异常)")
                    elif task_key == "联盟求助":
                        ok, req_val = self._run_task_safely("联盟求助", self.task_request_alliance_help)
                        if ok:
                            req_cnt = int(req_val or 0)
                            summary_parts.append(f"联盟求助: {req_cnt}次")
                            if req_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("联盟求助: 已跳过(异常)")
                    elif task_key == "野外采集":
                        ok, g_val = self._run_task_safely("野外采集", self.task_gather_resource)
                        if ok:
                            g_cnt = int(g_val or 0)
                            summary_parts.append(f"野外采集: 派出{g_cnt}队")
                            if g_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("野外采集: 已跳过(异常)")
                    elif task_key == "打野蛮人":
                        ok, b_val = self._run_task_safely("打野蛮人", self.task_attack_barbarians)
                        if ok:
                            b_cnt = int(b_val or 0)
                            summary_parts.append(f"打野蛮人: 派出{b_cnt}队")
                            if b_cnt > 0:
                                any_action_succeeded = True
                        else:
                            summary_parts.append("打野蛮人: 已跳过(异常)")

                for idx, task_key in enumerate(plan):
                    if idx > 0 and getattr(self.config, "randomize_action_delays", True):
                        self._sleep(random.uniform(0.6, 2.2))
                    _exec_task(task_key)

                # Pre-end verification pass: confirm no newly freed building/tech/train/gather queues remain
                if self.config.enable_end_of_cycle_recheck and self.config.end_of_cycle_recheck_max_passes > 0:
                    for r_idx in range(1, int(self.config.end_of_cycle_recheck_max_passes) + 1):
                        self._check_control()
                        self._set_task(f"本轮结束前终检 ({r_idx}/{self.config.end_of_cycle_recheck_max_passes})")
                        self._log("INFO", f"[终检 {r_idx}] 正在确认是否有可升级建筑、可造兵或空闲队列...")
                        did_new_work, r_parts = self._run_end_of_cycle_recheck()
                        if did_new_work:
                            any_action_succeeded = True
                            summary_parts.extend(r_parts)
                            self._log("SUCCESS", f"[终检 {r_idx}] 已补齐漏项：{'、'.join(r_parts)}")
                        else:
                            self._log("INFO", f"[终检 {r_idx}] 确认全部已勾选任务均已就绪/忙碌，准备结束本轮。")
                            break

                summary_str = " | ".join(summary_parts) if summary_parts else "无勾选任务"
                if any_action_succeeded:
                    self._log("SUCCESS", f"第 {self.cycles_completed} 轮执行完成（{summary_str}）")
                else:
                    self._log(
                        "WARN",
                        f"第 {self.cycles_completed} 轮巡检结束，但未产生实际成功操作（{summary_str}），请查看上方日志定位原因。",
                    )

                if not self.config.loop_forever or (max_cycles > 0 and self.cycles_completed >= max_cycles):
                    self._set_task("已完成" if any_action_succeeded else "本轮未执行成功（见日志）")
                    self._emit_state("finished")
                    return True

                rest_sec = max(5.0, float(self.config.break_minutes) * 60.0)
                self._set_task(f"休息等待中 ({self.config.break_minutes:.1f} 分钟)")
                self._log("INFO", f"本轮结束，休息 {self.config.break_minutes:.1f} 分钟后自动开始下一轮...")
                self._sleep(rest_sec)

        except _BotAborted:
            self._set_task("已停止")
            self._emit_state("stopped")
            self._log("WARN", "挂机任务已停止。")
            return False
        except Exception as exc:
            self._set_task("运行出错")
            self._emit_state("error")
            self._log("ERROR", f"任务运行异常: {exc}")
            return False
