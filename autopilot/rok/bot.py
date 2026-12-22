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

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import MatchResult, Rect
from autopilot.vision.matcher import find_template, load_image_unicode
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.tutorial import find_tutorial_spotlight


# Reference 1280x720 coordinates (derived from MIT RoK layout conventions, auto-scaled at runtime)
REF_W, REF_H = 1280, 720

POS_HOME_MAP_TOGGLE = (60, 640)        # Bottom-left City <-> World Map toggle (10,602,113,709)
POS_MAGNIFIER = (60, 540)              # Bottom-left World Map Search magnifier
POS_MAP_CENTER = (640, 320)            # Camera-centered target node/barbarian after Search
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
# Proven button fallback positions (used only after confirming the expected panel is open)
POS_FALLBACK_GATHER = (950, 500)
POS_FALLBACK_NEW_TROOPS = (1010, 145)
POS_FALLBACK_MARCH = (960, 620)

# Standard reference ROIs (x, y, w, h) in 1280x720
ROI_HOME_MAP_BTN = (0, 580, 145, 140)
ROI_MODAL_CLOSE_X = (860, 10, 410, 210)
ROI_MENU_CORNER = (1130, 550, 150, 170)
ROI_SEARCH_PANEL = (110, 320, 1060, 380)
ROI_NODE_ACTION = (420, 220, 820, 480)
ROI_NEW_TROOPS = (700, 70, 560, 380)
ROI_MARCH_BTN = (680, 460, 580, 250)
ROI_MODAL_CENTER = (200, 70, 880, 540)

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

    enable_barbarians: bool = False
    barbarian_rounds: int = 2

    enable_upgrade: bool = True
    upgrade_attempts: int = 2

    enable_quests: bool = True
    enable_alliance_help: bool = True

    loop_forever: bool = True
    break_minutes: float = 2.0


@dataclass
class RoKCallbacks:
    """Callbacks for GUI/CLI live status reporting."""

    on_log: Optional[Callable[[str, str], None]] = None
    on_task_change: Optional[Callable[[str], None]] = None
    on_frame: Optional[Callable[[np.ndarray, list[MatchResult]], None]] = None
    on_state_change: Optional[Callable[[str], None]] = None
    on_alert: Optional[Callable[[str, str], None]] = None


class _BotAborted(Exception):
    pass


class RoKTaskBot:
    """Hybrid template + OCR, resolution-adaptive Rise of Kingdoms task orchestrator."""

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
        self.cycles_completed = 0
        self._tpl_cache: dict[str, Optional[np.ndarray]] = {}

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
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_control()
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    # --- Resolution-scaled primitives ---

    def _capture(self) -> np.ndarray:
        self._check_control()
        return self.driver.screenshot()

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

    def _tap_ref(self, x: int, y: int, wait_after: float = 0.8, jitter: int = 4) -> tuple[int, int]:
        frame = self._capture()
        tx, ty = self._scale_pt(frame, x, y)
        res = self.driver.tap(tx, ty, jitter=jitter)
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

        # 2. Bottom-left Home (globe -> currently in City) vs Map (castle -> currently on World Map)
        home_hit = self._match_templates(
            frame, ("map_button_0.png", "map_button.png"), threshold=0.74, roi_1280=ROI_HOME_MAP_BTN
        )
        map_hit = self._match_templates(
            frame, ("home_button_0.png", "home_button.png"), threshold=0.74, roi_1280=ROI_HOME_MAP_BTN
        )

        # 3. Modal close 'X' button (checked across top-right modal header region)
        win_hit = self._match_templates(
            frame, ("window.png",), threshold=0.72, roi_1280=ROI_MODAL_CLOSE_X
        )
        if win_hit is not None:
            return "WINDOW", win_hit

        if home_hit is not None and map_hit is not None:
            return ("HOME", home_hit) if home_hit.confidence >= map_hit.confidence else ("MAP", map_hit)
        if home_hit is not None:
            return "HOME", home_hit
        if map_hit is not None:
            return "MAP", map_hit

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

    def _check_safety_guards(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None) -> None:
        """Pause and alert human on verification popups; cancel exit-game prompts; reconnect network."""
        # 1a. Fast template check for verification dialog
        ver_tpl = self._match_templates(
            frame,
            ("verification_verify_title.png", "verification_verify_button.png", "verification_chest.png"),
            threshold=0.78,
            roi_1280=ROI_MODAL_CENTER,
        )
        if ver_tpl is not None:
            self._trigger_verification_pause(frame, ver_tpl)
            return

        ocr_list = items if items is not None else self._ocr_items(frame, roi_1280=ROI_MODAL_CENTER)

        # 1b. OCR check for Human Verification / CAPTCHA -> PAUSE AND ALERT HUMAN (never bypass!)
        verify_hit = self._find_regex_in_items(ocr_list, r"验证|Verification|\bVerify\b")
        if verify_hit is not None:
            self._trigger_verification_pause(frame, verify_hit)
            return

        # 2. Accidental Exit Game prompt -> click Cancel
        exit_hit = self._find_regex_in_items(ocr_list, r"退出游戏|Quit\s*Game|Exit\s*Game")
        if exit_hit is not None:
            cancel_hit = self._find_regex_in_items(ocr_list, r"取消|\bCancel\b")
            if cancel_hit is not None and cancel_hit.center is not None:
                self.driver.tap(cancel_hit.center[0], cancel_hit.center[1], jitter=3)
                self._log("WARN", "检测到退出游戏弹窗，已自动点击【取消】。")
                self._sleep(0.6)
                return

        # 3. Network reconnect dialog -> click Reconnect
        reconn_hit = self._find_regex_in_items(ocr_list, r"重新连接|\bReconnect\b")
        if reconn_hit is not None and reconn_hit.center is not None:
            self.driver.tap(reconn_hit.center[0], reconn_hit.center[1], jitter=3)
            self._log("WARN", "检测到断线重连提示，已点击【重新连接】。")
            self._sleep(2.0)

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
            if state == "WINDOW" and hit is not None and hit.center is not None:
                self._emit_frame(frame, [hit])
                self.driver.tap(hit.center[0], hit.center[1], jitter=3)
                self._log("INFO", f"检测到弹窗关闭按钮 [X]，已点击关闭 ({hit.center[0]}, {hit.center[1]})。")
                self._sleep(0.6)
                continue

            # Unknown state: inspect modal OCR before touching anything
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

    def _is_search_panel_open(self, frame: np.ndarray) -> bool:
        if self._match_templates(
            frame,
            ("resource_search_button.png", "decreasing_button.png"),
            threshold=0.72,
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

    def _step_down_search_level(
        self,
        frame: np.ndarray,
        last_search_hit: Optional[MatchResult],
        tab_pos: tuple[int, int],
    ) -> None:
        """Tap the level minus (-) button using decreasing_button.png template with smart fallback."""
        dec_hit = self._match_templates(
            frame, ("decreasing_button.png",), threshold=0.72, roi_1280=ROI_SEARCH_PANEL
        )
        if dec_hit is not None and dec_hit.center is not None:
            self._emit_frame(frame, [dec_hit])
            self.driver.tap(dec_hit.center[0], dec_hit.center[1], jitter=3)
            self._sleep(0.45)
            return
        if last_search_hit is not None and last_search_hit.center is not None:
            h, w = frame.shape[:2]
            dx = int(round(115 * w / float(REF_W)))
            dy = int(round(48 * h / float(REF_H)))
            self.driver.tap(max(10, last_search_hit.center[0] - dx), max(10, last_search_hit.center[1] - dy), jitter=3)
            self._sleep(0.45)
            return
        self._tap_ref(tab_pos[0] - 95, 535, wait_after=0.45)

    def _is_all_armies_busy(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None) -> bool:
        if self._match_templates(
            frame, ("AllArmiesBusy1.png", "AllArmiesBusy2.png"), threshold=0.72
        ) is not None:
            return True
        ocr_list = items if items is not None else self._ocr_items(frame, roi_1280=(260, 100, 980, 560))
        self._check_safety_guards(frame, ocr_list)
        return (
            self._find_regex_in_items(
                ocr_list, r"队列已满|所有部队|All.*Busy|No.*Available|Max.*March|0/\d+\s*队列"
            )
            is not None
        )

    # =========================================================================
    # High-Level Tasks
    # =========================================================================

    def task_tutorial(self, max_steps: int = 25) -> None:
        """Zero-screenshot newbie tutorial handler: bilingual relaxed OCR + Spotlight dark-mask detection."""
        self._set_task("自动过新手教程")
        self._log("INFO", ">>> 开始任务：自动过新手教程")
        idle_streak = 0
        for _ in range(max_steps):
            frame = self._capture()
            items = self._ocr_items(frame)
            self._check_safety_guards(frame, items)

            # 1. Skip cutscene
            hit = self._find_regex_in_items(items, r"跳过|\bSkip\b")
            if hit is None:
                # 2. Generic tutorial action buttons
                hit = self._find_regex_in_items(
                    items,
                    r"(?:领取|确定|确认|继续|前往|建造|升级|免费|开始|完成|"
                    r"\bClaim\b|\bConfirm\b|\bContinue\b|\bGo\b|\bBuild\b|\bUpgrade\b|\bFree\b|\bStart\b)",
                )
            if hit is not None and hit.center is not None:
                self._emit_frame(frame, [hit])
                self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                self._log("SUCCESS", f"[新手教程] 点击文字按钮【{hit.text}】")
                idle_streak = 0
                self._sleep(1.0)
                continue

            # 3. Dark spotlight tutorial cutout detection
            spot = find_tutorial_spotlight(frame, min_dim_ratio=0.48)
            if spot.found and spot.center is not None:
                self._emit_frame(frame, [spot])
                self.driver.tap(spot.center[0], spot.center[1], jitter=3)
                self._log("SUCCESS", f"[新手教程] 检测到黑底聚光灯高亮区域 -> 点击 {spot.center}")
                idle_streak = 0
                self._sleep(1.0)
                continue

            idle_streak += 1
            if idle_streak >= 3:
                self._log("INFO", "[新手教程] 画面已无待处理教程引导，进入下一任务。")
                break
            self._sleep(0.8)

    def task_gather_resource(self) -> int:
        """Search and dispatch gathering troops using GuiDetector + hybrid template/OCR + fallbacks."""
        self._set_task("自动野外采集")
        self._log("INFO", f">>> 开始任务：自动野外采集（计划派出 {self.config.gather_rounds} 队）")

        resource_tabs = {
            "food": ("农田/粮食", POS_TAB_FOOD),
            "wood": ("伐木场/木材", POS_TAB_WOOD),
            "stone": ("采石场/石头", POS_TAB_STONE),
            "gold": ("金矿/金币", POS_TAB_GOLD),
        }
        cycle_order = ["food", "wood", "stone", "gold"]
        dispatched = 0

        for r in range(max(1, self.config.gather_rounds)):
            self._check_control()
            res_key = (
                cycle_order[(self._gather_cycle_idx + r) % len(cycle_order)]
                if self.config.gather_resource == "cycle"
                else self.config.gather_resource
            )
            res_name, tab_pos = resource_tabs.get(res_key, ("农田/粮食", POS_TAB_FOOD))
            self._log("INFO", f"[野外采集 第{r + 1}/{self.config.gather_rounds}队] 正在搜索【{res_name}】...")

            if not self._ensure_world_map_search_open():
                self._log("WARN", "[野外采集] 未能打开野外搜索面板，跳过本轮。")
                break

            # Select resource tab on bottom bar (450/640/830/1030, 640)
            self._tap_ref(*tab_pos, wait_after=0.6)

            # Tap Search button (template `resource_search_button.png` OR relaxed OCR)
            searched = False
            for attempt in range(4):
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
                    break
                self._log("WARN", f"[野外采集] 当前等级未搜到【{res_name}】，降级重试 ({attempt + 1}/4)...")
                self._step_down_search_level(after_frame, search_hit, tab_pos)

            if not searched:
                self._dismiss_popups_safely(2)
                continue

            # Tap map center (640, 320) to open the found resource node popup
            self._tap_ref(*POS_MAP_CENTER, wait_after=1.0)

            # Check if all armies are already busy before tapping Gather
            frame_node = self._capture()
            node_items = self._ocr_items(frame_node, roi_1280=(260, 100, 980, 560))
            if self._is_all_armies_busy(frame_node, node_items):
                self._log("INFO", "[野外采集] 所有出征队列已满，结束本轮采集。")
                self._dismiss_popups_safely(2)
                break

            node_popup_open = (
                self._find_regex_in_items(
                    node_items,
                    r"Lv\.?\s*\d+|Level|Resource|Remaining|Cropland|Logging|Stone|Gold|农田|伐木|采石|金矿|资源|剩余|采集|Gather",
                )
                is not None
            )

            # Tap "Gather / 采集" (template + relaxed OCR + proven fallback (950, 500) when popup is open)
            gather_hit = self._find_and_tap_button(
                ocr_pattern=r"(?:采集|\bGather\b)",
                templates=("resource_gather_button.png", "resource_gather_button_new.png"),
                tpl_threshold=0.70,
                roi_1280=ROI_NODE_ACTION,
                timeout=3.0,
                wait_after=1.2,
                label="采集",
                fallback_pos=POS_FALLBACK_GATHER if node_popup_open else None,
            )
            if gather_hit is None:
                self._log("WARN", "[野外采集] 未检测到【采集/Gather】按钮（可能被占领或点偏），尝试下一轮。")
                continue

            # Check busy again after Gather click
            frame_troop = self._capture()
            troop_items = self._ocr_items(frame_troop, roi_1280=(260, 60, 980, 600))
            if self._is_all_armies_busy(frame_troop, troop_items):
                self._log("INFO", "[野外采集] 出征队列已满，结束本轮采集。")
                self._dismiss_popups_safely(2)
                break

            # Only allow fallback coordinate for New Troops if dispatch panel header is visible
            dispatch_visible = (
                self._find_regex_in_items(troop_items, r"Dispatch|派遣|出征|选择部队|New\s*Troops?|创建部队")
                is not None
            )
            new_troop = self._find_and_tap_button(
                ocr_pattern=r"(?:创建部队|新建部队|New\s*Troops?)",
                templates=("new_troops_button.png", "new_troops_button_new.png"),
                tpl_threshold=0.70,
                roi_1280=ROI_NEW_TROOPS,
                timeout=3.0,
                wait_after=1.1,
                label="创建部队",
                fallback_pos=POS_FALLBACK_NEW_TROOPS if dispatch_visible else None,
            )
            if new_troop is None:
                if gather_hit.label.startswith("fallback:"):
                    self._log("WARN", "[野外采集] 兜底点击采集后未打开派兵页，尝试下一轮。")
                    self._dismiss_popups_safely(1)
                    continue
                self._log("INFO", "[野外采集] 未检测到【创建部队/New Troops】（可能队列已满），结束本轮采集。")
                self._dismiss_popups_safely(2)
                break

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
                self._log("SUCCESS", f"[野外采集] 成功派出第 {dispatched} 队采集【{res_name}】！")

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

            # Tap map center (640, 320) to select the barbarian
            self._tap_ref(*POS_MAP_CENTER, wait_after=1.0)

            # Tap "Attack / 攻击"
            atk = self._find_and_tap_button(
                ocr_pattern=r"(?:攻击|\bAttack\b)",
                templates=("attack_button.png",),
                tpl_threshold=0.72,
                roi_1280=ROI_NODE_ACTION,
                timeout=3.0,
                wait_after=1.1,
                label="攻击",
            )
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
                templates=("new_troops_button.png", "new_troops_button_new.png"),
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

    def _open_selected_building_upgrade_modal(self, frame: np.ndarray, items: list[MatchResult]) -> bool:
        """When a building is selected in Home City (circular ring visible), tap its Upgrade icon to open the modal."""
        # 1. Floating 'Upgrade / 升级' label under the circular up-arrow button
        ring_items = self._filter_items_in_roi(frame, items, roi_1280=(180, 220, 920, 460))
        upg_ring = self._find_regex_in_items(ring_items, r"(?:升级|\bUpgrade\b)")
        if upg_ring is not None and upg_ring.center is not None:
            self._emit_frame(frame, [upg_ring])
            self.driver.tap(upg_ring.center[0], upg_ring.center[1], jitter=4)
            self._log("INFO", f"[建筑升级] 点击建筑环形菜单【{upg_ring.text}】，正在打开升级面板...")
            self._sleep(1.2)
            return True

        # 2. Pure icon fallback: locate Info (i) circle -> Upgrade arrow circle sits ~95px to its right
        info_hit = self._match_templates(
            frame,
            ("building_info_button.png", "building_info_button_2.png"),
            threshold=0.72,
            roi_1280=(180, 200, 920, 480),
        )
        if info_hit is not None and info_hit.center is not None:
            h, w = frame.shape[:2]
            dx = int(round(95 * w / float(REF_W)))
            tx = min(w - 10, info_hit.center[0] + dx)
            ty = info_hit.center[1]
            self._emit_frame(frame, [info_hit])
            self.driver.tap(tx, ty, jitter=4)
            self._log("INFO", f"[建筑升级] 检测到建筑信息图标，点击右侧环形升级图标 ({tx}, {ty}) 打开升级面板...")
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

    def task_upgrade_building(self) -> bool:
        """Smart prerequisite-aware building upgrade handling City Ring -> Upgrade Modal -> Verification."""
        self._set_task("自动建筑升级")
        self._log("INFO", ">>> 开始任务：自动建筑升级（含环形菜单打开、前置跳转与结果校验）")

        upgraded_any = False
        for attempt in range(max(1, self.config.upgrade_attempts)):
            self._check_control()
            frame = self._capture()
            items = self._ocr_items(frame)
            self._check_safety_guards(frame, items)

            # 1. Always click Free speedup first if visible
            free_hit = self._find_regex_in_items(items, r"免费|\bFree\b")
            if free_hit is not None and free_hit.center is not None:
                self.driver.tap(free_hit.center[0], free_hit.center[1], jitter=4)
                self._log("SUCCESS", "[建筑升级] 点击【免费/Free】立即完成建造！")
                self._sleep(1.0)
                continue

            # 2. If neither Upgrade modal nor building ring is open, navigate via Quests -> Main Quest -> GO
            if not self._is_upgrade_modal_open(frame, items) and not self._open_selected_building_upgrade_modal(
                frame, items
            ):
                self._ensure_home_city()
                self._log("INFO", f"[建筑升级 第{attempt + 1}次] 打开左侧任务面板寻找待升级建筑...")
                self._tap_ref(*POS_QUEST_ICON, wait_after=1.3)
                self._tap_ref(*POS_QUEST_TAB_MAIN, wait_after=0.8)

                q_frame = self._capture()
                q_items = self._ocr_items(q_frame, roi_1280=(160, 100, 1040, 560))
                self._check_safety_guards(q_frame, q_items)
                go_q = self._find_quest_building_go(q_frame, q_items)
                if go_q is None or go_q.center is None:
                    seen = [self._normalize_ocr_text(it.text) for it in q_items if it.text.strip()][:8]
                    self._log(
                        "WARN",
                        "[建筑升级] 主线任务页未找到【前往/GO】按钮，未能定位建筑"
                        + (f"（当前识别文字: {', '.join(seen)}）" if seen else "。"),
                    )
                    self._dismiss_popups_safely(2)
                    break

                self._emit_frame(q_frame, [go_q])
                self.driver.tap(go_q.center[0], go_q.center[1], jitter=4)
                self._log("INFO", f"[建筑升级] 点击任务【前往/GO】({go_q.center[0]}, {go_q.center[1]})，正在定位建筑...")
                self._sleep(1.6)

            # 3. Traverse building selection ring -> upgrade modal -> prerequisite chain (up to 6 hops)
            for _depth in range(6):
                frame2 = self._capture()
                items2 = self._ocr_items(frame2)
                self._check_safety_guards(frame2, items2)

                # Priority A: Free completion anywhere
                f_hit = self._find_regex_in_items(items2, r"免费|\bFree\b")
                if f_hit is not None and f_hit.center is not None:
                    self.driver.tap(f_hit.center[0], f_hit.center[1], jitter=4)
                    self._log("SUCCESS", "[建筑升级] 点击【免费/Free】完成建造！")
                    self._sleep(1.0)
                    continue

                # If we just landed on a building in the city (circular ring, modal NOT open yet),
                # tap the circular Upgrade button first to open the Upgrade modal!
                if not self._is_upgrade_modal_open(frame2, items2):
                    if self._open_selected_building_upgrade_modal(frame2, items2):
                        continue
                    seen2 = [self._normalize_ocr_text(it.text) for it in items2 if it.text.strip()][:8]
                    self._log(
                        "WARN",
                        "[建筑升级] 跳转建筑后未找到环形【升级/Upgrade】图标，无法打开升级面板"
                        + (f"（当前画面文字: {', '.join(seen2)}）" if seen2 else "。"),
                    )
                    break

                # --- Inside Upgrade Modal ---
                # Priority B: Missing prerequisite ("前往 / GO") -> jump to prerequisite building!
                go_hit = self._match_templates(
                    frame2, ("go_btn.png",), threshold=0.74, roi_1280=(680, 140, 520, 440)
                )
                if go_hit is None:
                    prereq_items = self._filter_items_in_roi(frame2, items2, roi_1280=(680, 140, 520, 440))
                    go_hit = self._find_regex_in_items(prereq_items, r"(?:前往|\bGo\b)")
                if go_hit is not None and go_hit.center is not None:
                    self._emit_frame(frame2, [go_hit])
                    self.driver.tap(go_hit.center[0], go_hit.center[1], jitter=4)
                    self._log("INFO", "[建筑升级] 检测到前置建筑未达标，点击【前往/GO】跳转前置建筑...")
                    self._sleep(1.6)
                    continue

                # Priority C: Truly busy / blocked (NOTE: NEVER match generic word 'Building'!)
                busy_tpl = self._match_templates(
                    frame2, ("speed_up_button.png",), threshold=0.74, roi_1280=(480, 150, 740, 520)
                )
                busy_items = self._filter_items_in_roi(frame2, items2, roi_1280=(420, 140, 800, 540))
                busy_hit = busy_tpl or self._find_regex_in_items(
                    busy_items,
                    r"升级中|建造中|队列已满|资源不足|加速|Speed\s*Up|Upgrading|Queue\s*Full|"
                    r"Insufficient\s*Resource|Not\s*Enough|Builder.*Busy|2nd\s*Builder|第二建造队列",
                )
                if busy_hit is not None:
                    self._log(
                        "WARN",
                        f"[建筑升级] 检测到【{busy_hit.text or busy_hit.label}】（建筑升级中/队列已满/资源不足），关闭弹窗跳过。",
                    )
                    self._dismiss_popups_safely(2)
                    return upgraded_any

                # Priority D: All prerequisites met -> click the Upgrade button in the lower modal area!
                upg_hit = self._match_templates(
                    frame2, ("upgrade_button.png",), threshold=0.72, roi_1280=(320, 420, 840, 260)
                )
                if upg_hit is None:
                    upg_items = self._filter_items_in_roi(frame2, items2, roi_1280=(320, 420, 840, 260))
                    upg_hit = self._find_regex_in_items(upg_items, r"(?:升级|\bUpgrade\b)")
                if upg_hit is not None and upg_hit.center is not None:
                    self._emit_frame(frame2, [upg_hit])
                    self.driver.tap(upg_hit.center[0], upg_hit.center[1], jitter=4)
                    self._log("INFO", f"[建筑升级] 已点击面板内【升级/Upgrade】({upg_hit.center[0]}, {upg_hit.center[1]})，正在校验结果...")
                    self._sleep(1.3)

                    # Verify upgrade actually started (check if queue-full/resource-shortage modal popped up)
                    after_frame = self._capture()
                    after_items = self._ocr_items(after_frame, roi_1280=(220, 100, 860, 540))
                    self._check_safety_guards(after_frame, after_items)
                    blocked = self._find_regex_in_items(
                        after_items,
                        r"队列已满|资源不足|招募|第二建造|Queue\s*Full|2nd\s*Builder|Recruit|Insufficient|Not\s*Enough|Buy\s*Now",
                    )
                    if blocked is not None:
                        self._log(
                            "WARN",
                            f"[建筑升级] 点击升级后弹出【{blocked.text}】（队列忙碌或资源不足），本次未能开始升级。",
                        )
                        self._dismiss_popups_safely(3)
                        return upgraded_any

                    upgraded_any = True
                    self._log("SUCCESS", "[建筑升级] 校验通过，已成功启动建筑升级！")
                    break

                seen_modal = [self._normalize_ocr_text(it.text) for it in items2 if it.text.strip()][:8]
                self._log(
                    "WARN",
                    "[建筑升级] 升级面板内未找到可点击的【升级/Upgrade】按钮"
                    + (f"（识别文字: {', '.join(seen_modal)}）" if seen_modal else "。"),
                )
                break

        self._dismiss_popups_safely(2)
        if not upgraded_any:
            self._log("WARN", "[建筑升级] 本轮未成功启动任何建筑升级（请核对上方日志原因）。")
        return upgraded_any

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

    def task_alliance_help(self) -> None:
        """Open Alliance panel cleanly using menu_opened.png detection and tap Help All."""
        self._set_task("自动联盟帮助")
        self._log("INFO", ">>> 开始任务：自动联盟帮助")
        self._ensure_home_city()
        self._ensure_bottom_menu_open()

        self._tap_ref(*POS_ALLIANCE_BTN, wait_after=1.6)
        self._tap_ref(*POS_ALLIANCE_HELP_ENTRY, wait_after=1.1)

        self._find_and_tap_button(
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

    # =========================================================================
    # Main Loop
    # =========================================================================

    def run(self, max_cycles: int = 0) -> bool:
        """Run all enabled tasks in sequence, resting between cycles if loop_forever is enabled."""
        self._stop_event.clear()
        self._pause_event.set()
        self.cycles_completed = 0

        if not self.driver.is_connected:
            self.driver.connect()

        self._emit_state("running")
        self._log("INFO", "启动【万国觉醒 · 一键任务中心】挂机循环...")

        try:
            while True:
                self._check_control()
                self.cycles_completed += 1
                self._log("INFO", f"========== 开始第 {self.cycles_completed} 轮任务循环 ==========")

                summary_parts: list[str] = []
                any_action_succeeded = False

                if self.config.enable_tutorial:
                    self.task_tutorial()
                    summary_parts.append("新手教程: 已巡检")
                    any_action_succeeded = True
                if self.config.enable_quests:
                    claimed = self.task_claim_quests()
                    summary_parts.append(f"任务领取: {claimed}项")
                    if claimed > 0:
                        any_action_succeeded = True
                if self.config.enable_alliance_help:
                    self.task_alliance_help()
                    summary_parts.append("联盟帮助: 已执行")
                    any_action_succeeded = True
                if self.config.enable_upgrade:
                    upgraded = self.task_upgrade_building()
                    summary_parts.append("建筑升级: 已启动" if upgraded else "建筑升级: 未启动")
                    if upgraded:
                        any_action_succeeded = True
                if self.config.enable_gather:
                    g_cnt = self.task_gather_resource()
                    summary_parts.append(f"野外采集: 派出{g_cnt}队")
                    if g_cnt > 0:
                        any_action_succeeded = True
                if self.config.enable_barbarians:
                    b_cnt = self.task_attack_barbarians()
                    summary_parts.append(f"打野蛮人: 派出{b_cnt}队")
                    if b_cnt > 0:
                        any_action_succeeded = True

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
