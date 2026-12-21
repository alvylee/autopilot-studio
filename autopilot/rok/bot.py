"""High-level Rise of Kingdoms (万国觉醒) zero-screenshot Task Bot Engine.

Combines proven 1280x720 fixed HUD coordinate layouts (auto-scaled to any resolution)
with offline Chinese/English RapidOCR and spotlight tutorial detection.
Includes strict safety guards: immediately pauses and alerts human on any verification
dialog (never attempts to bypass CAPTCHAs) and cancels accidental exit-game prompts.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import MatchResult, Rect
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.tutorial import find_tutorial_spotlight


# Reference 1280x720 coordinates (derived from open-source MIT RoK layout conventions, auto-scaled at runtime)
REF_W, REF_H = 1280, 720

POS_HOME_MAP_TOGGLE = (60, 640)     # Bottom-left City <-> World Map toggle
POS_MAGNIFIER = (60, 540)           # Bottom-left World Map Search magnifier
POS_MAP_CENTER = (640, 320)         # Camera-centered target node/barbarian after Search
POS_TAB_BARBARIAN = (255, 640)      # Search panel: Barbarians tab
POS_TAB_FOOD = (450, 640)           # Search panel: Cropland / Food tab
POS_TAB_WOOD = (640, 640)           # Search panel: Logging Camp / Wood tab
POS_TAB_STONE = (830, 640)          # Search panel: Stone Deposit tab
POS_TAB_GOLD = (1030, 640)          # Search panel: Gold Deposit tab
POS_QUEST_ICON = (45, 170)          # Left-side Quests / Daily Objectives entry
POS_QUEST_TAB_MAIN = (100, 180)     # Quests modal -> Quests tab
POS_QUEST_TAB_DAILY = (100, 320)    # Quests modal -> Daily Objectives tab
POS_DAILY_CHESTS = [(355, 200), (530, 200), (710, 200), (885, 200), (1050, 200)]
POS_MENU_TOGGLE = (1220, 650)       # Bottom-right expandable menu toggle
POS_ALLIANCE_BTN = (970, 630)       # Alliance button inside bottom menu
POS_ALLIANCE_HELP_ENTRY = (941, 406)
POS_ALLIANCE_HELP_ALL = (650, 650)
POS_SAFE_CLOSE_TOP_RIGHT = (1220, 60)  # Blank safe tap area to close popups without pressing Android BACK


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
    """Zero-screenshot, resolution-adaptive Rise of Kingdoms task orchestrator."""

    def __init__(
        self,
        driver: DeviceDriver,
        config: Optional[RoKConfig] = None,
        callbacks: Optional[RoKCallbacks] = None,
    ) -> None:
        self.driver = driver
        self.config = config or RoKConfig()
        self.callbacks = callbacks or RoKCallbacks()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._gather_cycle_idx = 0
        self.cycles_completed = 0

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
        frame = self.driver.screenshot()
        return frame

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

    def _tap_ref(self, x: int, y: int, wait_after: float = 0.8, jitter: int = 4) -> None:
        frame = self._capture()
        tx, ty = self._scale_pt(frame, x, y)
        self.driver.tap(tx, ty, jitter=jitter)
        self._sleep(wait_after)

    def _ocr_items(
        self,
        frame: np.ndarray,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        min_conf: float = 0.45,
    ) -> list[MatchResult]:
        roi = self._scale_roi(frame, roi_1280) if roi_1280 is not None else None
        return get_ocr_engine().recognize(frame, roi=roi, min_confidence=min_conf)

    @staticmethod
    def _find_regex_in_items(items: list[MatchResult], pattern: str) -> Optional[MatchResult]:
        best: Optional[MatchResult] = None
        for it in items:
            if re.search(pattern, it.text, flags=re.IGNORECASE):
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

    def _find_and_tap_text(
        self,
        pattern: str,
        roi_1280: Optional[tuple[int, int, int, int]] = None,
        timeout: float = 3.0,
        wait_after: float = 0.9,
        label: str = "",
    ) -> Optional[MatchResult]:
        """Poll screen with OCR until regex `pattern` appears, then tap it."""
        deadline = time.monotonic() + max(0.0, timeout)
        checked_modal_safety = False
        while True:
            frame = self._capture()
            items = self._ocr_items(frame, roi_1280=roi_1280)
            self._check_safety_guards(frame, items)
            hit = self._find_regex_in_items(items, pattern)
            if hit is not None and hit.center is not None:
                self._emit_frame(frame, [hit])
                tx, ty = self.driver.tap(hit.center[0], hit.center[1], jitter=4)
                self._log("SUCCESS", f"识别并点击【{label or hit.text}】({tx}, {ty})")
                self._sleep(wait_after)
                return hit
            # If searching a narrow ROI missed, check center modal area once for Verification/Exit popups
            if roi_1280 is not None and not checked_modal_safety:
                checked_modal_safety = True
                self._check_safety_guards(frame, items=None)
            if time.monotonic() >= deadline:
                self._emit_frame(frame, [])
                return None
            self._sleep(0.35)

    # --- Always-on safety guards ---

    def _check_safety_guards(self, frame: np.ndarray, items: Optional[list[MatchResult]] = None) -> None:
        """Pause and alert human on verification popups; cancel exit-game prompts; reconnect network."""
        ocr_list = items if items is not None else self._ocr_items(frame, roi_1280=(220, 80, 840, 520))

        # 1. Human Verification / CAPTCHA -> PAUSE AND ALERT HUMAN (never bypass!)
        verify_hit = self._find_regex_in_items(ocr_list, r"验证|Verification|Verify")
        if verify_hit is not None:
            self._emit_frame(frame, [verify_hit])
            msg = "检测到游戏人机验证弹窗，已立即暂停挂机，请手动完成验证后再点击【继续】。"
            self._log("WARN", msg)
            if self.callbacks.on_alert:
                self.callbacks.on_alert("人机验证提醒", msg)
            self.pause()
            self._check_control()
            return

        # 2. Accidental Exit Game prompt -> click Cancel
        exit_hit = self._find_regex_in_items(ocr_list, r"退出游戏|Quit Game|Exit Game")
        if exit_hit is not None:
            cancel_hit = self._find_regex_in_items(ocr_list, r"取消|Cancel")
            if cancel_hit is not None and cancel_hit.center is not None:
                self.driver.tap(cancel_hit.center[0], cancel_hit.center[1], jitter=3)
                self._log("WARN", "检测到退出游戏弹窗，已自动点击【取消】。")
                self._sleep(0.6)
                return

        # 3. Network reconnect dialog -> click Reconnect
        reconn_hit = self._find_regex_in_items(ocr_list, r"重新连接|Reconnect")
        if reconn_hit is not None and reconn_hit.center is not None:
            self.driver.tap(reconn_hit.center[0], reconn_hit.center[1], jitter=3)
            self._log("WARN", "检测到断线重连提示，已点击【重新连接】。")
            self._sleep(2.0)

    def _dismiss_popups_safely(self, max_taps: int = 2) -> None:
        """Close stray modal dialogs by tapping top-right blank margin (never Android BACK)."""
        for _ in range(max_taps):
            frame = self._capture()
            items = self._ocr_items(frame, roi_1280=(220, 80, 840, 520))
            self._check_safety_guards(frame, items)
            # Only tap close area if a modal title or confirm/cancel dialog looks open
            if self._find_regex_in_items(items, r"取消|关闭|返回|升级|搜索|队列|任务|联盟|Cancel|Close"):
                self._tap_ref(*POS_SAFE_CLOSE_TOP_RIGHT, wait_after=0.5)
            else:
                break

    def _ensure_world_map(self) -> bool:
        """Ensure the game is currently showing the World Map (where tapping (60,540) opens Search)."""
        # Test if tapping magnifier opens Search panel; if not, toggle Home<->Map at (60,640) and retry
        self._dismiss_popups_safely(1)
        self._tap_ref(*POS_MAGNIFIER, wait_after=0.9)
        frame = self._capture()
        items = self._ocr_items(frame, roi_1280=(140, 420, 1020, 280))
        self._check_safety_guards(frame, items)
        if self._find_regex_in_items(items, r"搜索|Search|野蛮人|Barbarian|农田|Cropland"):
            return True

        # We were likely in Home City -> close any accidentally opened city panel, tap (60,640) to go to World Map
        self._log("INFO", "当前在主城内，正在切换至野外大地图...")
        self._tap_ref(*POS_SAFE_CLOSE_TOP_RIGHT, wait_after=0.5)
        self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)
        self._tap_ref(*POS_MAGNIFIER, wait_after=1.0)
        frame2 = self._capture()
        items2 = self._ocr_items(frame2, roi_1280=(140, 420, 1020, 280))
        self._check_safety_guards(frame2, items2)
        return self._find_regex_in_items(items2, r"搜索|Search|野蛮人|Barbarian|农田|Cropland") is not None

    def _ensure_home_city(self) -> None:
        """Switch back to Home City if currently on World Map."""
        self._dismiss_popups_safely(2)
        # Check if we see World Map coordinates (X:/Y:) at top-left -> tap (60, 640) to go Home
        frame = self._capture()
        top_items = self._ocr_items(frame, roi_1280=(120, 0, 420, 90))
        if self._find_regex_in_items(top_items, r"X\s*:\s*\d+|Y\s*:\s*\d+|#\d+"):
            self._log("INFO", "当前在野外大地图，正在返回主城...")
            self._tap_ref(*POS_HOME_MAP_TOGGLE, wait_after=2.0)

    # =========================================================================
    # High-Level Tasks (Zero Screenshots Needed!)
    # =========================================================================

    def task_tutorial(self, max_steps: int = 25) -> None:
        """Zero-screenshot newbie tutorial handler: bilingual button OCR + Spotlight dark-mask detection."""
        self._set_task("自动过新手教程")
        self._log("INFO", ">>> 开始任务：自动过新手教程（零截图模式）")
        idle_streak = 0
        for _ in range(max_steps):
            frame = self._capture()
            items = self._ocr_items(frame)
            self._check_safety_guards(frame, items)

            # 1. Skip cutscene
            hit = self._find_regex_in_items(items, r"跳过|Skip")
            if hit is None:
                # 2. Generic tutorial action buttons
                hit = self._find_regex_in_items(
                    items,
                    r"^(领取|确定|确认|继续|前往|建造|升级|免费|开始|完成|Claim|Confirm|Continue|Go|Build|Upgrade|Free|Start)$",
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
        """Search and dispatch gathering troops using proven 1280x720 RoK search panel layout + OCR."""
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

            if not self._ensure_world_map():
                self._log("WARN", "[野外采集] 未能打开野外搜索面板，跳过本轮。")
                break

            # Select resource tab on bottom bar (450/640/830/1030, 640)
            self._tap_ref(*tab_pos, wait_after=0.6)

            # Tap OCR "搜索 / Search" button (if still visible after tap, resource level not found -> step down)
            searched = False
            for attempt in range(3):
                hit = self._find_and_tap_text(
                    r"^(搜索|Search)$",
                    roi_1280=(140, 420, 1000, 250),
                    timeout=2.5,
                    wait_after=1.8,
                    label="搜索",
                )
                if hit is None:
                    break
                # Check if Search panel closed (= node found!)
                after_frame = self._capture()
                still_open = self._find_regex_in_items(
                    self._ocr_items(after_frame, roi_1280=(140, 420, 1000, 250)),
                    r"^(搜索|Search)$",
                )
                if still_open is None:
                    searched = True
                    break
                # Panel stayed open -> tap level minus button (to the left of search slider)
                self._log("WARN", f"[野外采集] 当前等级未搜到【{res_name}】，尝试降级重试 ({attempt + 1}/3)...")
                self._tap_ref(tab_pos[0] - 95, 535, wait_after=0.4)

            if not searched:
                self._dismiss_popups_safely(1)
                continue

            # Tap map center (640, 320) to open the found resource node popup
            self._tap_ref(*POS_MAP_CENTER, wait_after=1.0)

            # Tap "采集 / Gather"
            gather_hit = self._find_and_tap_text(
                r"^(采集|Gather)$",
                roi_1280=(480, 280, 680, 400),
                timeout=3.0,
                wait_after=1.0,
                label="采集",
            )
            if gather_hit is None:
                self._log("WARN", "[野外采集] 未检测到【采集】按钮（可能被占领或点偏），尝试下一轮。")
                continue

            # Check if queues are full before clicking New Troops
            frame_troop = self._capture()
            troop_items = self._ocr_items(frame_troop, roi_1280=(260, 100, 980, 560))
            self._check_safety_guards(frame_troop, troop_items)
            if self._find_regex_in_items(troop_items, r"队列已满|所有部队|No Available|Max March"):
                self._log("INFO", "[野外采集] 出征队列已满，结束本轮采集。")
                self._dismiss_popups_safely(2)
                break

            # Tap "创建部队 / New Troops"
            new_troop = self._find_and_tap_text(
                r"创建部队|New Troops",
                roi_1280=(760, 110, 500, 300),
                timeout=3.0,
                wait_after=1.0,
                label="创建部队",
            )
            if new_troop is None:
                self._log("INFO", "[野外采集] 未检测到【创建部队】（可能队列已满），结束本轮采集。")
                self._dismiss_popups_safely(2)
                break

            # Tap "行军 / 出征 / March"
            march = self._find_and_tap_text(
                r"行军|出征|March",
                roi_1280=(740, 500, 520, 200),
                timeout=3.0,
                wait_after=1.2,
                label="行军",
            )
            if march is not None:
                dispatched += 1
                self._log("SUCCESS", f"[野外采集] 成功派出第 {dispatched} 队采集【{res_name}】！")

        self._gather_cycle_idx = (self._gather_cycle_idx + 1) % len(cycle_order)
        return dispatched

    def task_attack_barbarians(self) -> int:
        """Search and attack barbarians using proven 1280x720 RoK layout + OCR."""
        self._set_task("自动攻打野蛮人")
        self._log("INFO", f">>> 开始任务：自动攻打野蛮人（计划 {self.config.barbarian_rounds} 轮）")
        dispatched = 0

        for r in range(max(1, self.config.barbarian_rounds)):
            self._check_control()
            self._log("INFO", f"[打野蛮人 第{r + 1}/{self.config.barbarian_rounds}轮] 搜索野蛮人...")

            if not self._ensure_world_map():
                self._log("WARN", "[打野蛮人] 未能打开野外搜索面板，跳过本轮。")
                break

            # Tap Barbarians tab at (255, 640)
            self._tap_ref(*POS_TAB_BARBARIAN, wait_after=0.6)

            hit = self._find_and_tap_text(
                r"^(搜索|Search)$",
                roi_1280=(140, 420, 1000, 250),
                timeout=2.5,
                wait_after=1.8,
                label="搜索野蛮人",
            )
            if hit is None:
                self._dismiss_popups_safely(1)
                continue

            # Tap map center (640, 320) to select the barbarian
            self._tap_ref(*POS_MAP_CENTER, wait_after=1.0)

            # Tap "攻击 / Attack"
            atk = self._find_and_tap_text(
                r"^(攻击|Attack)$",
                roi_1280=(480, 280, 680, 400),
                timeout=3.0,
                wait_after=1.0,
                label="攻击",
            )
            if atk is None:
                self._log("WARN", "[打野蛮人] 未检测到【攻击】按钮，尝试下一轮。")
                continue

            # Check insufficient AP / action points
            frame_chk = self._capture()
            chk_items = self._ocr_items(frame_chk, roi_1280=(240, 120, 820, 480))
            self._check_safety_guards(frame_chk, chk_items)
            if self._find_regex_in_items(chk_items, r"行动力不足|补充行动力|Insufficient Action"):
                self._log("WARN", "[打野蛮人] 行动力不足，结束本轮打野。")
                self._dismiss_popups_safely(2)
                break

            # Tap "创建部队 / New Troops"
            new_troop = self._find_and_tap_text(
                r"创建部队|New Troops",
                roi_1280=(760, 110, 500, 300),
                timeout=3.0,
                wait_after=1.0,
                label="创建部队",
            )
            if new_troop is None:
                self._log("INFO", "[打野蛮人] 未检测到【创建部队】（可能队列已满），结束本轮。")
                self._dismiss_popups_safely(2)
                break

            # Tap "行军 / 出征 / March"
            march = self._find_and_tap_text(
                r"行军|出征|March",
                roi_1280=(740, 500, 520, 200),
                timeout=3.0,
                wait_after=1.2,
                label="行军",
            )
            if march is not None:
                dispatched += 1
                self._log("SUCCESS", f"[打野蛮人] 已派出第 {dispatched} 队攻打野蛮人！")

        return dispatched

    def task_upgrade_building(self) -> bool:
        """Smart prerequisite-aware building upgrade: Free -> Go(Prerequisite) -> Busy Skip -> Upgrade."""
        self._set_task("自动建筑升级")
        self._log("INFO", ">>> 开始任务：自动建筑升级（含前置条件智能跳转）")
        self._ensure_home_city()

        upgraded_any = False
        for _ in range(max(1, self.config.upgrade_attempts)):
            self._check_control()
            frame = self._capture()
            items = self._ocr_items(frame)
            self._check_safety_guards(frame, items)

            # 1. Always click Free speedup first if visible
            free_hit = self._find_regex_in_items(items, r"免费|Free")
            if free_hit is not None and free_hit.center is not None:
                self.driver.tap(free_hit.center[0], free_hit.center[1], jitter=4)
                self._log("SUCCESS", "[建筑升级] 点击【免费】立即完成建造！")
                self._sleep(1.0)
                continue

            # 2. If Upgrade panel isn't open yet, check left Quest/Task shortcut (45, 170) to jump to next building
            if self._find_regex_in_items(items, r"^(升级|Upgrade)$") is None:
                self._tap_ref(*POS_QUEST_ICON, wait_after=1.0)
                # Look for "前往 / Go" inside main quests that points to a building upgrade
                go_q = self._find_and_tap_text(
                    r"^(前往|Go)$",
                    roi_1280=(700, 140, 480, 480),
                    timeout=2.0,
                    wait_after=1.4,
                    label="任务前往",
                )
                if go_q is None:
                    self._dismiss_popups_safely(1)
                    break

            # 3. Inspect opened building / upgrade panel with prerequisite intelligence
            for _depth in range(4):
                frame2 = self._capture()
                items2 = self._ocr_items(frame2)
                self._check_safety_guards(frame2, items2)

                # Priority A: Free completion
                f_hit = self._find_regex_in_items(items2, r"免费|Free")
                if f_hit is not None and f_hit.center is not None:
                    self.driver.tap(f_hit.center[0], f_hit.center[1], jitter=4)
                    self._log("SUCCESS", "[建筑升级] 点击【免费】完成前置建造！")
                    self._sleep(1.0)
                    continue

                # Priority B: Missing prerequisite ("前往 / Go") -> jump to prerequisite building!
                prereq_items = self._filter_items_in_roi(frame2, items2, roi_1280=(720, 170, 460, 380))
                go_hit = self._find_regex_in_items(prereq_items, r"^(前往|Go)$")
                if go_hit is not None and go_hit.center is not None:
                    self._emit_frame(frame2, [go_hit])
                    self.driver.tap(go_hit.center[0], go_hit.center[1], jitter=4)
                    self._log("INFO", "[建筑升级] 检测到前置建筑未达标，点击【前往】跳转前置建筑...")
                    self._sleep(1.4)
                    continue

                # Priority C: Prerequisite currently upgrading / builder queue full / insufficient resources -> gracefully skip!
                busy_items = self._filter_items_in_roi(frame2, items2, roi_1280=(500, 160, 700, 490))
                busy_hit = self._find_regex_in_items(
                    busy_items, r"升级中|建造中|队列已满|资源不足|加速|Speedup|Upgrading|Queue Full"
                )
                if busy_hit is not None:
                    self._log(
                        "INFO",
                        f"[建筑升级] 检测到【{busy_hit.text}】（前置升级中或队列忙碌），关闭弹窗等待，不卡死。",
                    )
                    self._dismiss_popups_safely(2)
                    return upgraded_any

                # Priority D: All prerequisites met -> click Upgrade!
                upg_items = self._filter_items_in_roi(frame2, items2, roi_1280=(260, 340, 880, 360))
                upg_hit = self._find_regex_in_items(upg_items, r"^(升级|Upgrade)$")
                if upg_hit is not None and upg_hit.center is not None:
                    self._emit_frame(frame2, [upg_hit])
                    self.driver.tap(upg_hit.center[0], upg_hit.center[1], jitter=4)
                    self._log("SUCCESS", "[建筑升级] 所有前置满足，已点击【升级】！")
                    upgraded_any = True
                    self._sleep(1.2)
                    break
                break

        self._dismiss_popups_safely(1)
        return upgraded_any

    def task_claim_quests(self) -> int:
        """Open Quest panel (45,170), claim all Quests & Daily Objectives, and open 5 daily chests."""
        self._set_task("领取任务与活跃宝箱")
        self._log("INFO", ">>> 开始任务：领取主线/日常任务与活跃宝箱")
        self._ensure_home_city()
        claimed = 0

        self._tap_ref(*POS_QUEST_ICON, wait_after=1.2)
        for tab_name, tab_pos in [("主线/支线任务", POS_QUEST_TAB_MAIN), ("每日目标", POS_QUEST_TAB_DAILY)]:
            self._tap_ref(*tab_pos, wait_after=0.7)
            for _ in range(8):
                hit = self._find_and_tap_text(
                    r"^(领取|Claim)$",
                    roi_1280=(740, 140, 440, 520),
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

        self._dismiss_popups_safely(2)
        self._log("INFO", f"[任务领取] 本轮共领取 {claimed} 项任务奖励。")
        return claimed

    def task_alliance_help(self) -> None:
        """Open Alliance panel and tap Help All."""
        self._set_task("自动联盟帮助")
        self._log("INFO", ">>> 开始任务：自动联盟帮助")
        self._ensure_home_city()

        # Check if Alliance button is already visible, otherwise expand bottom-right menu
        frame = self._capture()
        if self._find_regex_in_items(self._ocr_items(frame, roi_1280=(700, 560, 560, 160)), r"联盟|Alliance") is None:
            self._tap_ref(*POS_MENU_TOGGLE, wait_after=0.8)

        self._tap_ref(*POS_ALLIANCE_BTN, wait_after=1.4)
        self._tap_ref(*POS_ALLIANCE_HELP_ENTRY, wait_after=1.0)
        # Prefer OCR "帮助 / Help" button, fallback to proven (650, 650)
        hit = self._find_and_tap_text(
            r"帮助|Help",
            roi_1280=(420, 560, 440, 140),
            timeout=1.8,
            wait_after=0.6,
            label="一键帮助",
        )
        if hit is None:
            self._tap_ref(*POS_ALLIANCE_HELP_ALL, wait_after=0.5)
        self._dismiss_popups_safely(2)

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

                if self.config.enable_tutorial:
                    self.task_tutorial()
                if self.config.enable_quests:
                    self.task_claim_quests()
                if self.config.enable_alliance_help:
                    self.task_alliance_help()
                if self.config.enable_upgrade:
                    self.task_upgrade_building()
                if self.config.enable_gather:
                    self.task_gather_resource()
                if self.config.enable_barbarians:
                    self.task_attack_barbarians()

                self._log("SUCCESS", f"第 {self.cycles_completed} 轮全部勾选任务已完成！")

                if not self.config.loop_forever or (max_cycles > 0 and self.cycles_completed >= max_cycles):
                    self._set_task("已完成")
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
