"""Unit tests for the zero-screenshot Rise of Kingdoms RoKTaskBot engine."""

from __future__ import annotations

import threading
from typing import Callable, Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo, MatchResult, Rect
from autopilot.rok.bot import (
    POS_MAGNIFIER,
    POS_MAP_CENTER,
    POS_TAB_BARBARIAN,
    POS_TAB_FOOD,
    RoKCallbacks,
    RoKConfig,
    RoKTaskBot,
)


def _make_item(text: str, cx: int, cy: int, w: int = 80, h: int = 32, conf: float = 0.96) -> MatchResult:
    return MatchResult(
        found=True,
        rect=Rect(cx - w // 2, cy - h // 2, w, h),
        confidence=conf,
        text=text,
        label=text,
    )


class _ScriptedDriver(DeviceDriver):
    """Deterministic fake driver recording taps and advancing scripted states."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        on_tap: Optional[Callable[[int, int], None]] = None,
        frame_fn: Optional[Callable[[], np.ndarray]] = None,
    ) -> None:
        super().__init__(DeviceInfo(device_id="fake:rok", name="FakeRoK", driver_type="mock"))
        self.width = width
        self.height = height
        self._on_tap = on_tap
        self._frame_fn = frame_fn
        self.taps: list[tuple[int, int]] = []
        self._connected = True

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def screenshot(self) -> np.ndarray:
        if self._frame_fn is not None:
            return self._frame_fn()
        return np.full((self.height, self.width, 3), 40, dtype=np.uint8)

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        self.taps.append((x, y))
        if self._on_tap is not None:
            self._on_tap(x, y)
        return x, y

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        pass

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        pass

    def input_text(self, text: str) -> None:
        pass

    def press_key(self, key: str) -> None:
        pass


def test_resolution_scaling() -> None:
    frame_960 = np.zeros((540, 960, 3), dtype=np.uint8)
    assert RoKTaskBot._scale_pt(frame_960, 640, 320) == (480, 240)
    assert RoKTaskBot._scale_pt(frame_960, 60, 540) == (45, 405)

    roi = RoKTaskBot._scale_roi(frame_960, (128, 72, 640, 360))
    assert (roi.x, roi.y, roi.w, roi.h) == (96, 54, 480, 270)

    frame_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert RoKTaskBot._scale_pt(frame_1080, 640, 320) == (960, 480)


def test_safety_guard_verification_pauses_and_alerts(monkeypatch) -> None:
    driver = _ScriptedDriver()
    alerts: list[tuple[str, str]] = []
    states: list[str] = []

    bot: Optional[RoKTaskBot] = None

    def on_alert(title: str, msg: str) -> None:
        alerts.append((title, msg))
        # Stop after verifying bot pauses (so test doesn't block forever)
        assert bot is not None
        threading.Timer(0.08, bot.stop).start()

    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_tutorial=True,
            enable_gather=False,
            enable_upgrade=False,
            enable_quests=False,
            enable_alliance_help=False,
            loop_forever=False,
        ),
        callbacks=RoKCallbacks(on_alert=on_alert, on_state_change=states.append),
    )

    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda frame, roi_1280=None, min_conf=0.45: [_make_item("人机验证 Verification", 640, 220)],
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)

    ok = bot.run(max_cycles=1)
    assert ok is False  # Aborted cleanly after human alert + stop
    assert len(alerts) == 1
    assert "人机验证" in alerts[0][0]
    assert "paused" in states
    # Crucially: NEVER taps the verification dialog!
    assert driver.taps == []


def test_safety_guard_exit_game_clicks_cancel(monkeypatch) -> None:
    driver = _ScriptedDriver()
    bot = RoKTaskBot(driver=driver)
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)

    items = [
        _make_item("确定要退出游戏吗？", 640, 280),
        _make_item("取消", 500, 440),
        _make_item("确定", 780, 440),
    ]
    bot._check_safety_guards(driver.screenshot(), items=items)
    assert driver.taps == [(500, 440)]


def test_upgrade_prerequisite_go_then_upgrade(monkeypatch) -> None:
    state = {"screen": "free_btn"}

    def on_tap(x: int, y: int) -> None:
        if state["screen"] == "free_btn" and abs(x - 650) < 60:
            state["screen"] = "panel_prereq_missing"
        elif state["screen"] == "panel_prereq_missing" and abs(x - 940) < 60:
            state["screen"] = "panel_prereq_ready"
        elif state["screen"] == "panel_prereq_ready" and abs(x - 860) < 60:
            state["screen"] = "city_idle"

    driver = _ScriptedDriver(on_tap=on_tap)
    bot = RoKTaskBot(driver=driver, config=RoKConfig(upgrade_attempts=2))
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_ensure_home_city", lambda: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.45):
        if state["screen"] == "free_btn":
            return [_make_item("免费", 650, 400)]
        if state["screen"] == "panel_prereq_missing":
            # Both "前往" (prereq missing) and disabled "升级" are on screen!
            return [
                _make_item("学院 Lv.10", 800, 260),
                _make_item("前往", 940, 260),
                _make_item("升级", 860, 560),
            ]
        if state["screen"] == "panel_prereq_ready":
            return [_make_item("升级", 860, 560)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    upgraded = bot.task_upgrade_building()
    assert upgraded is True
    # Must tap Free (650,400) -> Go (940,260) -> Upgrade (860,560), never clicking disabled Upgrade before Go!
    assert (650, 400) in driver.taps
    assert (940, 260) in driver.taps
    assert (860, 560) in driver.taps
    assert driver.taps.index((940, 260)) < driver.taps.index((860, 560))


def test_upgrade_skips_when_busy_or_speedup(monkeypatch) -> None:
    driver = _ScriptedDriver()
    bot = RoKTaskBot(driver=driver, config=RoKConfig(upgrade_attempts=1))
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_ensure_home_city", lambda: None)

    dismissed = {"count": 0}
    monkeypatch.setattr(
        bot,
        "_dismiss_popups_safely",
        lambda max_taps=2: dismissed.__setitem__("count", dismissed["count"] + 1),
    )
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.45: [
            _make_item("升级中 01:20:00", 820, 280),
            _make_item("加速", 960, 280),
            _make_item("升级", 860, 560),
        ],
    )

    assert bot.task_upgrade_building() is False
    assert (860, 560) not in driver.taps
    assert dismissed["count"] >= 1


def test_gather_resource_full_flow(monkeypatch) -> None:
    state = {"screen": "world_map"}

    def on_tap(x: int, y: int) -> None:
        if state["screen"] == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state["screen"] = "search_open"
        elif state["screen"] == "search_open" and abs(x - 450) < 40 and abs(y - 520) < 40:
            state["screen"] = "node_centered"
        elif state["screen"] == "node_centered" and abs(x - POS_MAP_CENTER[0]) < 30 and abs(y - POS_MAP_CENTER[1]) < 30:
            state["screen"] = "node_popup"
        elif state["screen"] == "node_popup" and abs(x - 900) < 40 and abs(y - 500) < 40:
            state["screen"] = "troop_select"
        elif state["screen"] == "troop_select" and abs(x - 1020) < 40 and abs(y - 200) < 40:
            state["screen"] = "march_confirm"
        elif state["screen"] == "march_confirm" and abs(x - 980) < 40 and abs(y - 620) < 40:
            state["screen"] = "world_map"

    driver = _ScriptedDriver(on_tap=on_tap)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(enable_gather=True, gather_resource="food", gather_rounds=1),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.45):
        s = state["screen"]
        if s == "search_open":
            return [_make_item("农田", 450, 640), _make_item("搜索", 450, 520)]
        if s == "node_popup":
            return [_make_item("采集", 900, 500)]
        if s == "troop_select":
            return [_make_item("创建部队", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("行军", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    dispatched = bot.task_gather_resource()
    assert dispatched == 1
    assert POS_MAGNIFIER in driver.taps
    assert POS_TAB_FOOD in driver.taps
    assert POS_MAP_CENTER in driver.taps


def test_attack_barbarians_flow_and_ap_stop(monkeypatch) -> None:
    state = {"screen": "world_map", "ap_empty": False}

    def on_tap(x: int, y: int) -> None:
        if state["screen"] == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30:
            state["screen"] = "search_open"
        elif state["screen"] == "search_open" and abs(x - 255) < 40 and abs(y - 520) < 40:
            state["screen"] = "barb_centered"
        elif state["screen"] == "barb_centered" and abs(x - POS_MAP_CENTER[0]) < 30:
            state["screen"] = "barb_popup"
        elif state["screen"] == "barb_popup" and abs(x - 900) < 40 and abs(y - 500) < 40:
            state["screen"] = "ap_modal" if state["ap_empty"] else "troop_select"
        elif state["screen"] == "troop_select" and abs(x - 1020) < 40:
            state["screen"] = "march_confirm"
        elif state["screen"] == "march_confirm" and abs(x - 980) < 40:
            state["screen"] = "world_map"
            state["ap_empty"] = True  # Second round hits insufficient AP!

    driver = _ScriptedDriver(on_tap=on_tap)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(enable_barbarians=True, barbarian_rounds=3),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.45):
        s = state["screen"]
        if s == "search_open":
            return [_make_item("野蛮人", 255, 640), _make_item("搜索", 255, 520)]
        if s == "barb_popup":
            return [_make_item("攻击", 900, 500)]
        if s == "ap_modal":
            return [_make_item("行动力不足", 640, 260)]
        if s == "troop_select":
            return [_make_item("创建部队", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("行军", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    dispatched = bot.task_attack_barbarians()
    assert dispatched == 1  # Round 1 succeeded, Round 2 gracefully stopped on insufficient AP
    assert POS_TAB_BARBARIAN in driver.taps


def test_tutorial_ocr_and_spotlight(monkeypatch) -> None:
    state = {"phase": "skip"}

    def make_frame() -> np.ndarray:
        if state["phase"] == "spotlight":
            img = np.full((720, 1280, 3), 18, dtype=np.uint8)
            cv2.rectangle(img, (520, 260), (680, 380), (235, 220, 180), -1)
            return img
        return np.full((720, 1280, 3), 140, dtype=np.uint8)

    def on_tap(x: int, y: int) -> None:
        if state["phase"] == "skip" and abs(x - 1180) < 40:
            state["phase"] = "spotlight"
        elif state["phase"] == "spotlight" and 520 <= x <= 680 and 260 <= y <= 380:
            state["phase"] = "done"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(driver=driver)
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.45: [_make_item("跳过", 1180, 60)] if state["phase"] == "skip" else [],
    )

    bot.task_tutorial(max_steps=10)
    assert state["phase"] == "done"
    assert len(driver.taps) == 2
