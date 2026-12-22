"""Unit tests for the hybrid Template + OCR Rise of Kingdoms RoKTaskBot engine."""

from __future__ import annotations

import threading
from typing import Callable, Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo, MatchResult, Rect
from autopilot.rok.bot import (
    DEFAULT_ROK_ASSETS_DIR,
    POS_MAGNIFIER,
    POS_MAP_CENTER,
    POS_TAB_BARBARIAN,
    POS_TAB_FOOD,
    RoKCallbacks,
    RoKConfig,
    RoKTaskBot,
)
from autopilot.vision.matcher import load_image_unicode


def _make_item(text: str, cx: int, cy: int, w: int = 80, h: int = 32, conf: float = 0.96) -> MatchResult:
    return MatchResult(
        found=True,
        rect=Rect(cx - w // 2, cy - h // 2, w, h),
        confidence=conf,
        text=text,
        label=text,
    )


def _paste_tpl(canvas: np.ndarray, tpl_name: str, x: int, y: int, scale: float = 1.0) -> tuple[int, int]:
    tpl = load_image_unicode(DEFAULT_ROK_ASSETS_DIR / tpl_name)
    if abs(scale - 1.0) > 1e-6:
        tpl = cv2.resize(tpl, (int(round(tpl.shape[1] * scale)), int(round(tpl.shape[0] * scale))))
    th, tw = tpl.shape[:2]
    canvas[y : y + th, x : x + tw] = tpl
    return x + tw // 2, y + th // 2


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


def test_detect_gui_state_and_safe_window_close(monkeypatch) -> None:
    bot = RoKTaskBot(driver=_ScriptedDriver())

    # 1. HOME (globe button in bottom-left)
    home_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(home_frame, "map_button_0.png", 20, 620)
    st, hit = bot.detect_gui_state(home_frame)
    assert st == "HOME" and hit is not None

    # 2. MAP (castle button in bottom-left) at 1920x1080 (1.5x multi-scale check!)
    map_frame_1080 = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    _paste_tpl(map_frame_1080, "home_button_0.png", 30, 930, scale=1.5)
    st2, hit2 = bot.detect_gui_state(map_frame_1080)
    assert st2 == "MAP" and hit2 is not None

    # 3. WINDOW takes priority over dimmed HOME button, and _dismiss_popups_safely taps X center!
    win_state = {"open": True}
    modal_frame = home_frame.copy()
    x_cx, x_cy = _paste_tpl(modal_frame, "window.png", 1065, 56)

    def on_tap(tx: int, ty: int) -> None:
        if abs(tx - x_cx) <= 15 and abs(ty - x_cy) <= 15:
            win_state["open"] = False

    drv = _ScriptedDriver(on_tap=on_tap, frame_fn=lambda: modal_frame if win_state["open"] else home_frame)
    bot2 = RoKTaskBot(driver=drv)
    monkeypatch.setattr(bot2, "_sleep", lambda _s: None)
    bot2._dismiss_popups_safely(max_taps=3)
    assert win_state["open"] is False
    assert len(drv.taps) == 1
    assert abs(drv.taps[0][0] - x_cx) <= 10 and abs(drv.taps[0][1] - x_cy) <= 10

    # 4. VERIFICATION template triggers VERIFICATION state
    ver_frame = home_frame.copy()
    _paste_tpl(ver_frame, "verification_verify_title.png", 500, 160)
    st_ver, hit_ver = bot.detect_gui_state(ver_frame)
    assert st_ver == "VERIFICATION" and hit_ver is not None


def test_relaxed_ocr_normalization_and_word_boundaries() -> None:
    # CJK spaces removed, English word boundaries preserved
    assert RoKTaskBot._normalize_ocr_text("搜 索") == "搜索"
    assert RoKTaskBot._normalize_ocr_text("  Attack   50 ") == "Attack 50"

    assert RoKTaskBot._find_regex_in_items([_make_item("搜 索", 500, 500)], r"(?:搜索|\bSearch\b)") is not None
    assert (
        RoKTaskBot._find_regex_in_items(
            [_make_item("Search Player", 500, 500)],
            r"(?:搜索|\bSearch\b)",
            exclude_pattern=r"Player|玩家",
        )
        is None
    )
    assert RoKTaskBot._find_regex_in_items([_make_item("Attack 50", 500, 500)], r"(?:攻击|\bAttack\b)") is not None
    assert RoKTaskBot._find_regex_in_items([_make_item("March 00:42", 500, 500)], r"(?:行军|\bMarch\b)") is not None
    # Ensure short words don't cause false positives
    assert RoKTaskBot._find_regex_in_items([_make_item("Gold Deposit", 500, 500)], r"(?:前往|\bGo\b)") is None
    assert RoKTaskBot._find_regex_in_items([_make_item("Upgrading 01:00", 500, 500)], r"(?:升级|\bUpgrade\b)") is None
    assert RoKTaskBot._find_regex_in_items([_make_item("Claimed", 500, 500)], r"(?:领取|\bClaim\b)") is None


def test_decreasing_button_and_menu_opened_templates(monkeypatch) -> None:
    # 1. decreasing_button.png exact hit
    dec_frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    dcx, dcy = _paste_tpl(dec_frame, "decreasing_button.png", 350, 520)
    drv = _ScriptedDriver(frame_fn=lambda: dec_frame)
    bot = RoKTaskBot(driver=drv)
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    bot._step_down_search_level(dec_frame, last_search_hit=None, tab_pos=POS_TAB_FOOD)
    assert len(drv.taps) == 1
    assert abs(drv.taps[0][0] - dcx) <= 5 and abs(drv.taps[0][1] - dcy) <= 5

    # 2. menu_opened.png -> MUST NOT tap toggle (prevents closing an already-open menu!)
    open_frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    _paste_tpl(open_frame, "menu_opened.png", 1210, 640)
    drv_open = _ScriptedDriver(frame_fn=lambda: open_frame)
    bot_open = RoKTaskBot(driver=drv_open)
    monkeypatch.setattr(bot_open, "_sleep", lambda _s: None)
    bot_open._ensure_bottom_menu_open()
    assert drv_open.taps == []

    # 3. menu_button.png -> taps exact toggle button to open
    closed_frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    mcx, mcy = _paste_tpl(closed_frame, "menu_button.png", 1204, 646)
    drv_closed = _ScriptedDriver(frame_fn=lambda: closed_frame)
    bot_closed = RoKTaskBot(driver=drv_closed)
    monkeypatch.setattr(bot_closed, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot_closed, "_ocr_items", lambda _f, roi_1280=None, min_conf=0.42: [])
    bot_closed._ensure_bottom_menu_open()
    assert len(drv_closed.taps) == 1
    assert abs(drv_closed.taps[0][0] - mcx) <= 5 and abs(drv_closed.taps[0][1] - mcy) <= 5


def test_safety_guard_verification_pauses_and_alerts(monkeypatch) -> None:
    driver = _ScriptedDriver()
    alerts: list[tuple[str, str]] = []
    states: list[str] = []

    bot: Optional[RoKTaskBot] = None

    def on_alert(title: str, msg: str) -> None:
        alerts.append((title, msg))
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
        lambda frame, roi_1280=None, min_conf=0.42: [_make_item("人机验证 Verification", 640, 220)],
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)

    ok = bot.run(max_cycles=1)
    assert ok is False
    assert len(alerts) == 1
    assert "人机验证" in alerts[0][0]
    assert "paused" in states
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
    """Full RoK flow: Quest building GO -> City Ring (info icon) -> Modal ('Building Requirements') -> Prereq GO -> Ring -> Modal Upgrade."""
    state = {"screen": "city_idle"}
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    ring_info_frame = city_frame.copy()
    icx, icy = _paste_tpl(ring_info_frame, "building_info_button.png", 520, 460)

    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    def make_frame() -> np.ndarray:
        if state["screen"] == "city_ring_ch":
            return ring_info_frame
        if state["screen"] in ("quests_main", "modal_ch_prereq", "modal_wall_ready"):
            return modal_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        s = state["screen"]
        if s == "city_idle" and x < 100 and y < 220:
            state["screen"] = "quests_main"
        elif s == "quests_main" and abs(x - 940) < 50 and abs(y - 340) < 40:
            # Clicked the "Upgrade City Hall" GO row (y=340), NOT the unrelated Gather row (y=220)!
            state["screen"] = "city_ring_ch"
        elif s == "city_ring_ch" and abs(x - (icx + 95)) < 40 and abs(y - icy) < 40:
            state["screen"] = "modal_ch_prereq"
        elif s == "modal_ch_prereq" and abs(x - 940) < 50 and abs(y - 260) < 40:
            state["screen"] = "city_ring_wall"
        elif s == "city_ring_wall" and abs(x - 640) < 50 and abs(y - 500) < 40:
            state["screen"] = "modal_wall_ready"
        elif s == "modal_wall_ready" and abs(x - 860) < 50 and abs(y - 560) < 40:
            state["screen"] = "city_upgrading"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(driver=driver, config=RoKConfig(upgrade_attempts=1))
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
        if s == "quests_main":
            return [
                _make_item("Gather 50,000 Food", 400, 220),
                _make_item("GO", 940, 220),
                _make_item("Upgrade City Hall to Lv.12", 400, 340),
                _make_item("GO", 940, 340),
            ]
        if s == "modal_ch_prereq":
            # Contains "Building Requirements" — MUST NOT falsely match busy!
            return [
                _make_item("Building Requirements", 640, 180),
                _make_item("Wall Lv.11", 760, 260),
                _make_item("GO", 940, 260),
                _make_item("Upgrade", 860, 560),
            ]
        if s == "city_ring_wall":
            return [_make_item("Upgrade", 640, 500)]
        if s == "modal_wall_ready":
            return [
                _make_item("Building Power +500", 640, 220),
                _make_item("Upgrade", 860, 560),
            ]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    upgraded = bot.task_upgrade_building()
    assert upgraded is True
    assert state["screen"] == "city_upgrading"
    # Verify it picked the building quest GO (y=340) instead of Gather GO (y=220)
    assert (940, 340) in driver.taps
    assert (940, 220) not in driver.taps
    assert (860, 560) in driver.taps


def test_upgrade_skips_when_busy_or_speedup(monkeypatch) -> None:
    modal_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    driver = _ScriptedDriver(frame_fn=lambda: modal_frame)
    bot = RoKTaskBot(driver=driver, config=RoKConfig(upgrade_attempts=1))
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_ensure_home_city", lambda: True)

    dismissed = {"count": 0}
    monkeypatch.setattr(
        bot,
        "_dismiss_popups_safely",
        lambda max_taps=2: dismissed.__setitem__("count", dismissed["count"] + 1),
    )
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [
            _make_item("Upgrading 01:20:00", 820, 280),
            _make_item("Speed Up", 960, 280),
            _make_item("Upgrade", 860, 560),
        ],
    )

    assert bot.task_upgrade_building() is False
    assert (860, 560) not in driver.taps
    assert dismissed["count"] >= 1


def test_run_logs_honest_warning_when_no_task_actually_succeeded(monkeypatch) -> None:
    logs: list[tuple[str, str]] = []
    driver = _ScriptedDriver()
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_tutorial=False,
            enable_quests=False,
            enable_alliance_help=False,
            enable_upgrade=True,
            upgrade_attempts=1,
            enable_gather=False,
            enable_barbarians=False,
            loop_forever=False,
        ),
        callbacks=RoKCallbacks(on_log=lambda lvl, msg: logs.append((lvl, msg))),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_ensure_home_city", lambda: True)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(bot, "_ocr_items", lambda _f, roi_1280=None, min_conf=0.42: [])

    bot.run(max_cycles=1)
    assert any(lvl == "WARN" and "未产生实际成功操作" in msg for lvl, msg in logs)
    assert not any(lvl == "SUCCESS" and "执行完成" in msg for lvl, msg in logs)


def test_gather_resource_full_flow_with_spaced_ocr(monkeypatch) -> None:
    state = {"screen": "world_map"}

    def on_tap(x: int, y: int) -> None:
        if state["screen"] == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state["screen"] = "search_open"
        elif state["screen"] == "search_open" and abs(x - 450) < 40 and abs(y - 450) < 40:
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
    monkeypatch.setattr(bot, "detect_gui_state", lambda _f: ("MAP", None) if state["screen"] == "world_map" else ("UNKNOWN", None))

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
        if s == "search_open":
            return [_make_item("Cropland", 450, 640), _make_item("搜 索", 450, 450)]
        if s == "node_popup":
            return [_make_item("Lv.5 Cropland", 860, 220), _make_item("  Gather  ", 900, 500)]
        if s == "troop_select":
            return [_make_item("New Troops", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("March 00:48", 980, 620)]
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
        elif state["screen"] == "search_open" and abs(x - 255) < 40 and abs(y - 450) < 40:
            state["screen"] = "barb_centered"
        elif state["screen"] == "barb_centered" and abs(x - POS_MAP_CENTER[0]) < 30:
            state["screen"] = "barb_popup"
        elif state["screen"] == "barb_popup" and abs(x - 900) < 40 and abs(y - 500) < 40:
            state["screen"] = "ap_modal" if state["ap_empty"] else "troop_select"
        elif state["screen"] == "troop_select" and abs(x - 1020) < 40:
            state["screen"] = "march_confirm"
        elif state["screen"] == "march_confirm" and abs(x - 980) < 40:
            state["screen"] = "world_map"
            state["ap_empty"] = True

    driver = _ScriptedDriver(on_tap=on_tap)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(enable_barbarians=True, barbarian_rounds=3),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(bot, "detect_gui_state", lambda _f: ("MAP", None) if state["screen"] == "world_map" else ("UNKNOWN", None))

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
        if s == "search_open":
            return [_make_item("Barbarians", 255, 640), _make_item("Search", 255, 450)]
        if s == "barb_popup":
            return [_make_item("Attack 50", 900, 500)]
        if s == "ap_modal":
            return [_make_item("Insufficient Action Points", 640, 260)]
        if s == "troop_select":
            return [_make_item("New Troops", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("March 01:05", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    dispatched = bot.task_attack_barbarians()
    assert dispatched == 1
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
        lambda _f, roi_1280=None, min_conf=0.42: [_make_item("Skip", 1180, 60)] if state["phase"] == "skip" else [],
    )

    bot.task_tutorial(max_steps=10)
    assert state["phase"] == "done"
    assert len(driver.taps) == 2
