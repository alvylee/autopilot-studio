"""Unit tests for the hybrid Template + OCR Rise of Kingdoms RoKTaskBot engine."""

from __future__ import annotations

import threading
from typing import Callable, Optional
from unittest.mock import MagicMock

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


def _draw_green_hex_upgrade(canvas: np.ndarray, cx: int, cy: int, r: int = 32) -> None:
    """Draw a bright green hexagon button with a centered white upward arrow (RoK ring Upgrade)."""
    pts = np.array(
        [
            [
                int(round(cx + r * np.cos(np.deg2rad(60 * k - 30)))),
                int(round(cy + r * np.sin(np.deg2rad(60 * k - 30)))),
            ]
            for k in range(6)
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], (40, 210, 40))
    # Crisp white upward arrow inside the hexagon
    head = np.array(
        [
            [cx, cy - int(r * 0.52)],
            [cx - int(r * 0.34), cy - int(r * 0.04)],
            [cx + int(r * 0.34), cy - int(r * 0.04)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [head], (255, 255, 255))
    cv2.rectangle(
        canvas,
        (cx - int(r * 0.14), cy - int(r * 0.06)),
        (cx + int(r * 0.14), cy + int(r * 0.40)),
        (255, 255, 255),
        -1,
    )


def test_upgrade_prerequisite_go_then_upgrade(monkeypatch) -> None:
    """Direct pinned building flow (never opens Quests): Pin tap -> Green hex ring -> Modal -> Prereq GO -> Ring -> normal Upgrade (never Instant Upgrade)."""
    state = {"screen": "city_idle"}
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    ring_hex_frame = city_frame.copy()
    hex_cx, hex_cy = 680, 470
    _draw_green_hex_upgrade(ring_hex_frame, hex_cx, hex_cy, r=32)

    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    def make_frame() -> np.ndarray:
        if state["screen"] == "city_ring_ch":
            return ring_hex_frame
        if state["screen"] in ("modal_ch_prereq", "modal_wall_ready"):
            return modal_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        s = state["screen"]
        if s == "city_idle" and abs(x - 640) < 30 and abs(y - 340) < 30:
            state["screen"] = "city_ring_ch"
        elif s == "city_ring_ch" and abs(x - hex_cx) < 35 and abs(y - hex_cy) < 35:
            state["screen"] = "modal_ch_prereq"
        elif s == "modal_ch_prereq" and abs(x - 940) < 50 and abs(y - 260) < 40:
            state["screen"] = "city_ring_wall"
        elif s == "city_ring_wall" and abs(x - 640) < 50 and abs(y - 500) < 40:
            state["screen"] = "modal_wall_ready"
        elif s == "modal_wall_ready" and abs(x - 860) < 50 and abs(y - 560) < 40:
            state["screen"] = "city_upgrading"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(upgrade_attempts=1, upgrade_building_pos=(640, 340)),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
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
                _make_item("Instant Upgrade", 540, 560, conf=0.99),
                _make_item("Upgrade", 860, 560, conf=0.90),
            ]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    upgraded = bot.task_upgrade_building()
    assert upgraded is True
    assert bot.last_upgraded_count == 1
    assert state["screen"] == "city_upgrading"
    # Verify it tapped pinned City Hall (640, 340), green hex (680, 470), normal Upgrade (860, 560),
    # and NEVER touched Quests icon (45, 170) or Instant Upgrade (540, 560)!
    assert (640, 340) in driver.taps
    assert (hex_cx, hex_cy) in driver.taps
    assert (860, 560) in driver.taps
    assert (540, 560) not in driver.taps
    assert all(not (tx < 100 and 120 <= ty <= 220) for tx, ty in driver.taps)


def test_upgrade_multi_building_parallel_and_busy_fallback(monkeypatch) -> None:
    """City Hall busy -> skips to Academy (#2) and Barracks (#3) to fill both builder queues; stops on Queue Full."""
    buildings = [(640, 340), (420, 460), (860, 460)]
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)
    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    def _run_scenario(queue_full_on_b2: bool):
        state = {"screen": "city", "selected": -1}
        tapped_buildings: list[int] = []

        def make_frame() -> np.ndarray:
            if state["screen"].startswith("modal_"):
                return modal_frame
            if state["screen"] == "ring":
                f = city_frame.copy()
                bx, by = buildings[state["selected"]]
                _draw_green_hex_upgrade(f, bx + 45, min(680, by + 90), r=32)
                return f
            return city_frame

        def on_tap(x: int, y: int) -> None:
            if state["screen"] == "city":
                for i, (bx, by) in enumerate(buildings):
                    if abs(x - bx) < 35 and abs(y - by) < 35:
                        state["selected"] = i
                        tapped_buildings.append(i)
                        state["screen"] = "ring"
                        return
            elif state["screen"] == "ring":
                bx, by = buildings[state["selected"]]
                if abs(x - (bx + 45)) < 40 and abs(y - min(680, by + 90)) < 40:
                    state["screen"] = f"modal_{state['selected']}"
            elif state["screen"].startswith("modal_") and abs(x - 860) < 50 and abs(y - 560) < 40:
                state["screen"] = "city"

        driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
        bot = RoKTaskBot(
            driver=driver,
            config=RoKConfig(upgrade_attempts=2, upgrade_building_positions=list(buildings)),
        )
        monkeypatch.setattr(bot, "_sleep", lambda _s: None)
        monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: state.__setitem__("screen", "city"))

        def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
            s = state["screen"]
            if s == "modal_0":
                return [
                    _make_item("Upgrading 01:20:00", 820, 280),
                    _make_item("Speed Up", 960, 280),
                ]
            if s == "modal_1":
                if queue_full_on_b2:
                    return [_make_item("Queue Full", 820, 320)]
                return [_make_item("Upgrade", 860, 560)]
            if s == "modal_2":
                return [_make_item("Upgrade", 860, 560)]
            return []

        monkeypatch.setattr(bot, "_ocr_items", fake_ocr)
        ok = bot.task_upgrade_building()
        return ok, bot.last_upgraded_count, tapped_buildings

    ok1, cnt1, seq1 = _run_scenario(queue_full_on_b2=False)
    assert ok1 is True
    assert cnt1 == 2
    assert seq1 == [0, 1, 2]

    ok2, cnt2, seq2 = _run_scenario(queue_full_on_b2=True)
    assert ok2 is False
    assert cnt2 == 0
    assert seq2 == [0, 1]


def test_upgrade_high_building_finds_bottom_action_bar_hex(monkeypatch) -> None:
    """Reproduces real RoK layout: pinned building at (447, 262) pops action bar at bottom (640, 625)."""
    state = {"screen": "city"}
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    ring_bottom_frame = city_frame.copy()
    hex_cx, hex_cy = 640, 625
    _draw_green_hex_upgrade(ring_bottom_frame, hex_cx, hex_cy, r=34)

    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    def make_frame() -> np.ndarray:
        if state["screen"] == "ring":
            return ring_bottom_frame
        if state["screen"] == "modal":
            return modal_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        if state["screen"] == "city" and abs(x - 447) < 25 and abs(y - 262) < 25:
            state["screen"] = "ring"
        elif state["screen"] == "ring" and abs(x - 447) < 25 and abs(y - 262) < 25:
            # Tapping the building a second time deselects it in RoK!
            state["screen"] = "city"
        elif state["screen"] == "ring" and abs(x - hex_cx) < 35 and abs(y - hex_cy) < 35:
            state["screen"] = "modal"
        elif state["screen"] == "modal" and abs(x - 860) < 40 and abs(y - 560) < 40:
            state["screen"] = "upgrading"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(upgrade_attempts=1, upgrade_building_positions=[(447, 262)]),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [_make_item("升级", 860, 560)] if state["screen"] == "modal" else [],
    )

    assert bot.task_upgrade_building() is True
    assert state["screen"] == "upgrading"
    # Must tap (447, 262) only ONCE (no harmful double-tap!) and tap bottom hex (640, 625)
    assert sum(1 for tx, ty in driver.taps if abs(tx - 447) < 25 and abs(ty - 262) < 25) == 1
    assert (hex_cx, hex_cy) in driver.taps


def test_gather_retries_center_and_uses_cyan_button(monkeypatch) -> None:
    """Corrupted *_new templates must be gone; Gather tries (640,360) first, retries (640,320), skips 'Gathering Speed', and clicks cyan button."""
    assert not (DEFAULT_ROK_ASSETS_DIR / "resource_gather_button_new.png").exists()
    assert not (DEFAULT_ROK_ASSETS_DIR / "new_troops_button_new.png").exists()

    state = {"screen": "world_map"}

    def make_frame() -> np.ndarray:
        img = np.full((720, 1280, 3), 40, dtype=np.uint8)
        if state["screen"] == "node_popup":
            # Bright cyan button (#00CCFF -> BGR (255, 204, 0)) at (860, 480, 180, 46)
            cv2.rectangle(img, (860, 480), (1040, 526), (255, 204, 0), -1)
        return img

    def on_tap(x: int, y: int) -> None:
        s = state["screen"]
        if s == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state["screen"] = "search_open"
        elif s == "search_open" and abs(x - 450) < 40 and abs(y - 450) < 40:
            state["screen"] = "node_centered"
        elif s == "node_centered" and abs(x - 640) < 20 and abs(y - 320) < 20:
            # First tap (640, 360) intentionally misses; retry (640, 320) opens popup!
            state["screen"] = "node_popup"
        elif s == "node_popup" and 860 <= x <= 1040 and 480 <= y <= 526:
            state["screen"] = "troop_select"
        elif s == "troop_select" and abs(x - 1020) < 40 and abs(y - 200) < 40:
            state["screen"] = "march_confirm"
        elif s == "march_confirm" and abs(x - 980) < 40 and abs(y - 620) < 40:
            state["screen"] = "world_map"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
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
            return [_make_item("Cropland", 450, 640), _make_item("Search", 450, 450)]
        if s == "node_popup":
            # Contains NO standalone Gather OCR text — only buff text that MUST be ignored!
            return [
                _make_item("Lv.5 Cropland", 860, 220),
                _make_item("Gathering Speed +25%", 860, 340),
            ]
        if s == "troop_select":
            return [_make_item("New Troops", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("March 00:48", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    dispatched = bot.task_gather_resource()
    assert dispatched == 1
    assert (640, 360) in driver.taps
    assert (640, 320) in driver.taps
    # Must NOT click "Gathering Speed +25%" at (860, 340)
    assert all(not (abs(tx - 860) < 30 and abs(ty - 340) < 25) for tx, ty in driver.taps)
    # Must click inside the cyan Gather button rectangle (860..1040, 480..526)
    assert any(860 <= tx <= 1040 and 480 <= ty <= 526 for tx, ty in driver.taps)


def test_upgrade_deep_4_level_prerequisite_chain_with_cyan_go(monkeypatch) -> None:
    """Deep 4-hop chain (CH -> Wall -> Tavern -> Quarry -> Farm) must not stall at old 6-step cap; handles cyan-only GO too."""
    # Level 0..3 need prerequisites; Level 4 (Farm) is ready to upgrade!
    state = {"phase": "city", "level": 0, "pan_ticks": 0}
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    ring_frame = city_frame.copy()
    hex_cx, hex_cy = 640, 620
    _draw_green_hex_upgrade(ring_frame, hex_cx, hex_cy, r=32)

    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    # Modal with ONLY a bright cyan small '前往' button at (950, 240, 90, 38) and NO OCR text for it
    modal_cyan_go_frame = modal_frame.copy()
    cv2.rectangle(modal_cyan_go_frame, (950, 240), (1040, 278), (255, 204, 0), -1)

    def make_frame() -> np.ndarray:
        if state["phase"] == "panning":
            state["pan_ticks"] += 1
            if state["pan_ticks"] >= 2:
                state["phase"] = "ring"
                return ring_frame
            return city_frame
        if state["phase"] == "ring":
            return ring_frame
        if state["phase"] == "modal":
            if state["level"] == 2:
                return modal_cyan_go_frame
            return modal_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        p = state["phase"]
        if p == "city" and abs(x - 500) < 30 and abs(y - 300) < 30:
            state["phase"] = "ring"
            state["level"] = 0
        elif p == "ring" and abs(x - hex_cx) < 35 and abs(y - hex_cy) < 35:
            state["phase"] = "modal"
        elif p == "modal" and state["level"] < 4:
            # Level 2 uses cyan GO at (950..1040, 240..278); others use OCR 前往 at (990, 260)
            if 930 <= x <= 1060 and 220 <= y <= 290:
                state["level"] += 1
                state["pan_ticks"] = 0
                state["phase"] = "panning" if state["level"] == 3 else "ring"
        elif p == "modal" and state["level"] == 4 and abs(x - 860) < 50 and abs(y - 560) < 40:
            state["phase"] = "upgrading"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(upgrade_attempts=1, upgrade_building_positions=[(500, 300)]),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        if state["phase"] != "modal":
            return []
        lvl = state["level"]
        if lvl in (0, 1, 3):
            return [
                _make_item(f"前置条件 Lv.{lvl + 5}", 760, 260),
                _make_item("前往", 990, 260),
                _make_item("升级", 860, 560),
            ]
        if lvl == 2:
            # Simulate OCR failing to read blue-on-cyan "前往" -> must fall back to cyan GO button!
            return [
                _make_item("前置条件 采石场 Lv.8", 760, 260),
                _make_item("升级", 860, 560),
            ]
        return [
            _make_item("免费", 1180, 90),
            _make_item("建筑战力 +120", 640, 220),
            _make_item("升级", 860, 560),
        ]

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    assert bot.task_upgrade_building() is True
    assert state["level"] == 4
    assert state["phase"] == "upgrading"
    assert (1180, 90) not in driver.taps


def test_run_skips_failing_tasks_and_continues_to_next_task(monkeypatch) -> None:
    """If one or more tasks throw unexpected errors or get stuck, run() must skip them and execute the remaining tasks."""
    logs: list[tuple[str, str]] = []
    executed: list[str] = []
    driver = _ScriptedDriver()
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_tutorial=False,
            enable_quests=True,
            enable_alliance_help=False,
            enable_alliance_request=False,
            enable_upgrade=True,
            enable_gather=True,
            enable_barbarians=True,
            enable_profile_sync=False,
            enable_city_collect=False,
            enable_end_of_cycle_recheck=False,
            loop_forever=False,
        ),
        callbacks=RoKCallbacks(on_log=lambda lvl, msg: logs.append((lvl, msg))),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def failing_quests() -> int:
        executed.append("quests")
        raise RuntimeError("transient ADB screenshot error")

    def failing_upgrade() -> bool:
        executed.append("upgrade")
        raise ValueError("unexpected modal crop")

    def ok_gather() -> int:
        executed.append("gather")
        return 2

    def ok_barbs() -> int:
        executed.append("barbarians")
        return 1

    monkeypatch.setattr(bot, "task_claim_quests", failing_quests)
    monkeypatch.setattr(bot, "task_upgrade_building", failing_upgrade)
    monkeypatch.setattr(bot, "task_gather_resource", ok_gather)
    monkeypatch.setattr(bot, "task_attack_barbarians", ok_barbs)

    ok = bot.run(max_cycles=1)
    assert ok is True
    assert executed == ["quests", "upgrade", "gather", "barbarians"]
    assert any(lvl == "WARN" and "任务领取" in msg and "继续执行下一个任务" in msg for lvl, msg in logs)
    assert any(lvl == "WARN" and "建筑升级" in msg and "继续执行下一个任务" in msg for lvl, msg in logs)
    assert any(lvl == "SUCCESS" and "野外采集: 派出2队" in msg and "打野蛮人: 派出1队" in msg for lvl, msg in logs)


def test_march_queue_ocr_skips_gather_when_full(monkeypatch) -> None:
    """Direct OCR march-queue count ('2/2' on World Map) stops gather before wasting clicks on Search."""
    driver = _ScriptedDriver()
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(enable_gather=True, gather_rounds=3),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "detect_gui_state", lambda _f: ("MAP", None))
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [_make_item("2/2", 1220, 140)]
        if roi_1280 is not None and roi_1280[0] >= 1100
        else [],
    )

    assert bot.task_gather_resource() == 0
    assert driver.taps == []


def test_request_alliance_help_taps_city_bubble_and_ocr(monkeypatch) -> None:
    """Alliance Help Request taps floating handshake template bubble and OCR '求助' label, with anti-loop guard."""
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    bubble_frame = city_frame.copy()
    bcx, bcy = _paste_tpl(bubble_frame, "city_help_bubble.png", 520, 290)

    state = {"bubble": True, "ocr_help": True}

    def make_frame() -> np.ndarray:
        return bubble_frame if state["bubble"] else city_frame

    def on_tap(x: int, y: int) -> None:
        if state["bubble"] and abs(x - bcx) <= 25 and abs(y - bcy) <= 25:
            state["bubble"] = False
        elif not state["bubble"] and state["ocr_help"] and abs(x - 720) <= 30 and abs(y - 420) <= 30:
            state["ocr_help"] = False

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(driver=driver)
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [_make_item("求助", 720, 420)]
        if (not state["bubble"] and state["ocr_help"])
        else [],
    )

    clicked = bot.task_request_alliance_help()
    assert clicked == 2
    assert any(abs(tx - bcx) <= 20 and abs(ty - bcy) <= 20 for tx, ty in driver.taps)
    assert any(abs(tx - 720) <= 20 and abs(ty - 420) <= 20 for tx, ty in driver.taps)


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
            enable_alliance_request=False,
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


def test_upgrade_tech_plan_a_prereq_go_and_no_instant_gem(monkeypatch) -> None:
    """Plan A Tech Research: opens Academy flask, picks Economy, skips maxed 5/5 node, follows prereq GO, never clicks Instant Research, and taps post-research Help bubble."""
    state = {"phase": "city"}

    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    bar_frame = city_frame.copy()
    flask_cx, flask_cy = _paste_tpl(bar_frame, "tech_research_button.png", 580, 580)

    chooser_frame = np.full((720, 1280, 3), 45, dtype=np.uint8)
    _paste_tpl(chooser_frame, "window.png", 1065, 56)

    # Tech tree frame: maxed node 5/5 at (260, 260), unlocked bright node 2/5 at (460, 260)
    tree_frame = np.full((720, 1280, 3), 45, dtype=np.uint8)
    _paste_tpl(tree_frame, "window.png", 1065, 56)
    cv2.rectangle(tree_frame, (430, 200), (490, 255), (220, 180, 40), -1)  # bright unlocked icon above 2/5

    modal_frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    help_city_frame = city_frame.copy()
    help_cx, help_cy = _paste_tpl(help_city_frame, "city_help_bubble.png", 520, 280)

    def make_frame() -> np.ndarray:
        p = state["phase"]
        if p == "bar":
            return bar_frame
        if p == "chooser":
            return chooser_frame
        if p == "tree":
            return tree_frame
        if p in ("modal_prereq", "modal_ready"):
            return modal_frame
        if p == "city_help":
            return help_city_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        p = state["phase"]
        if p == "city" and abs(x - 520) < 30 and abs(y - 310) < 30:
            state["phase"] = "bar"
        elif p == "bar" and abs(x - flask_cx) < 35 and abs(y - flask_cy) < 35:
            state["phase"] = "chooser"
        elif p == "chooser" and abs(x - 380) < 60 and abs(y - 380) < 60:
            state["phase"] = "tree"
        elif p == "tree" and abs(x - 460) < 35 and abs(y - 242) < 35:
            state["phase"] = "modal_prereq"
        elif p == "modal_prereq" and abs(x - 950) < 50 and abs(y - 310) < 40:
            state["phase"] = "modal_ready"
        elif p == "modal_ready" and abs(x - 860) < 50 and abs(y - 560) < 40:
            state["phase"] = "city_help"
        elif p == "city_help" and abs(x - help_cx) < 30 and abs(y - help_cy) < 30:
            state["phase"] = "done"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_tech=True,
            tech_priority="economy",
            tech_academy_pos=(520, 310),
            enable_alliance_request=True,
        ),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        p = state["phase"]
        if p == "chooser":
            return [
                _make_item("经济科技", 380, 380),
                _make_item("军事科技", 900, 380),
            ]
        if p == "tree":
            return [
                _make_item("经济科技", 640, 75),
                _make_item("5/5", 260, 260),
                _make_item("2/5", 460, 260),
            ]
        if p == "modal_prereq":
            return [
                _make_item("前置条件 采石 5/5", 760, 310),
                _make_item("前往", 950, 310),
                _make_item("研究", 860, 560),
            ]
        if p == "modal_ready":
            return [
                _make_item("研究时间 00:35:00", 640, 220),
                _make_item("立即研究", 540, 560, conf=0.99),
                _make_item("研究", 860, 560, conf=0.90),
            ]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    assert bot.task_upgrade_tech() is True
    assert state["phase"] == "done"
    # Never tapped maxed 5/5 node at (260, 242) and never tapped gem Instant Research at (540, 560)
    assert not any(abs(tx - 260) < 30 and abs(ty - 242) < 30 for tx, ty in driver.taps)
    assert not any(abs(tx - 540) < 35 and abs(ty - 560) < 35 for tx, ty in driver.taps)
    assert any(abs(tx - 860) < 30 and abs(ty - 560) < 30 for tx, ty in driver.taps)
    assert any(abs(tx - help_cx) < 25 and abs(ty - help_cy) < 25 for tx, ty in driver.taps)


def test_upgrade_tech_skips_when_already_researching(monkeypatch) -> None:
    """When Academy action bar or tech tree reports ongoing research ('研究中' / 'Speed Up'), skip cleanly without clicking Research."""
    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)
    state = {"tapped": False}

    def on_tap(x: int, y: int) -> None:
        if abs(x - 520) < 30 and abs(y - 310) < 30:
            state["tapped"] = True

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=lambda: city_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_tech=True,
            tech_priority="military",
            tech_academy_pos=(520, 310),
            enable_alliance_request=False,
        ),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [
            _make_item("研究中 01:15:00", 600, 610),
            _make_item("Speed Up", 680, 610),
        ]
        if state["tapped"]
        else [],
    )

    assert bot.task_upgrade_tech() is False
    assert len(driver.taps) == 1


def test_gather_raises_from_lv1_to_high_level_and_rejects_far_march(monkeypatch) -> None:
    """When Search opens at Lv.1, Auto-Max raises via '+' to Lv.6; if Lv.6 march is 08:30 (>3m), cancels, recenters Home City, steps down to Lv.5 (00:42), and dispatches."""
    state = {"screen": "world_map", "lv": 1, "recenter_calls": 0, "marched_levels": []}

    base_map = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(base_map, "home_button_0.png", 20, 620)

    inc_cx, inc_cy = 565, 405
    dec_cx, dec_cy = 335, 405

    def make_search_frame(lv: int) -> np.ndarray:
        img = np.full((720, 1280, 3), 42, dtype=np.uint8)
        if lv < 6:
            _paste_tpl(img, "increasing_button.png", inc_cx - 15, inc_cy - 15)
        if lv > 1:
            _paste_tpl(img, "decreasing_button.png", dec_cx - 15, dec_cy - 15)
        return img

    def make_frame() -> np.ndarray:
        if state["screen"] == "search_open":
            return make_search_frame(state["lv"])
        return base_map

    def on_tap(x: int, y: int) -> None:
        s = state["screen"]
        if s == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state["screen"] = "search_open"
        elif s == "search_open":
            if abs(x - inc_cx) < 25 and abs(y - inc_cy) < 25:
                state["lv"] = min(6, state["lv"] + 1)
            elif abs(x - dec_cx) < 25 and abs(y - dec_cy) < 25:
                state["lv"] = max(1, state["lv"] - 1)
            elif abs(x - 450) < 40 and abs(y - 455) < 40:
                state["screen"] = "node_centered"
        elif s == "node_centered" and abs(x - POS_MAP_CENTER[0]) < 30 and abs(y - POS_MAP_CENTER[1]) < 30:
            state["screen"] = "node_popup"
        elif s == "node_popup" and abs(x - 900) < 40 and abs(y - 500) < 40:
            state["screen"] = "troop_select"
        elif s == "troop_select" and abs(x - 1020) < 40 and abs(y - 200) < 40:
            state["screen"] = "march_confirm"
        elif s == "march_confirm" and abs(x - 980) < 40 and abs(y - 620) < 40:
            state["marched_levels"].append(state["lv"])
            state["screen"] = "world_map"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_gather=True,
            gather_resource="food",
            gather_rounds=1,
            gather_level=0,  # Auto-Max
            gather_max_march_minutes=3.0,
        ),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)

    def fake_dismiss(max_taps: int = 2) -> None:
        if state["screen"] == "march_confirm":
            state["screen"] = "world_map"

    def fake_home_city() -> bool:
        state["recenter_calls"] += 1
        state["screen"] = "world_map"
        return True

    monkeypatch.setattr(bot, "_dismiss_popups_safely", fake_dismiss)
    monkeypatch.setattr(bot, "_ensure_home_city", fake_home_city)
    monkeypatch.setattr(
        bot,
        "detect_gui_state",
        lambda _f: ("MAP", None) if state["screen"] == "world_map" else ("UNKNOWN", None),
    )

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
        if s == "search_open":
            return [
                _make_item("农田", 450, 640),
                _make_item(f"{state['lv']}级", 450, 355),
                _make_item("搜索", 450, 455),
            ]
        if s == "node_popup":
            return [_make_item(f"Lv.{state['lv']} 农田", 860, 220), _make_item("采集", 900, 500)]
        if s == "troop_select":
            return [_make_item("创建部队", 1020, 200)]
        if s == "march_confirm":
            # Lv.6 is 08:30 away (>3m -> MUST reject!); Lv.5 is 00:42 away (<=3m -> dispatch!)
            t_str = "08:30" if state["lv"] >= 6 else "00:42"
            return [_make_item(f"行军 {t_str}", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    dispatched = bot.task_gather_resource()
    assert dispatched == 1
    assert state["marched_levels"] == [5]
    # Stay directly on World Map and lower level to re-search without bouncing back to Home City
    assert state["recenter_calls"] == 0


def test_gather_explicit_target_level_sets_exact_level(monkeypatch) -> None:
    """When gather_level=4 and Search opens at Lv.1, bot clicks '+' 3 times to reach Lv.4 and dispatches."""
    state = {"screen": "world_map", "lv": 1, "searched_lv": None}
    inc_cx, inc_cy = 565, 405
    dec_cx, dec_cy = 335, 405

    def make_frame() -> np.ndarray:
        img = np.full((720, 1280, 3), 40, dtype=np.uint8)
        if state["screen"] == "search_open":
            if state["lv"] < 6:
                _paste_tpl(img, "increasing_button.png", inc_cx - 15, inc_cy - 15)
            if state["lv"] > 1:
                _paste_tpl(img, "decreasing_button.png", dec_cx - 15, dec_cy - 15)
        return img

    def on_tap(x: int, y: int) -> None:
        s = state["screen"]
        if s == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state["screen"] = "search_open"
        elif s == "search_open":
            if abs(x - inc_cx) < 25 and abs(y - inc_cy) < 25:
                state["lv"] = min(6, state["lv"] + 1)
            elif abs(x - dec_cx) < 25 and abs(y - dec_cy) < 25:
                state["lv"] = max(1, state["lv"] - 1)
            elif abs(x - 450) < 40 and abs(y - 455) < 40:
                state["searched_lv"] = state["lv"]
                state["screen"] = "node_centered"
        elif s == "node_centered" and abs(x - POS_MAP_CENTER[0]) < 30:
            state["screen"] = "node_popup"
        elif s == "node_popup" and abs(x - 900) < 40:
            state["screen"] = "troop_select"
        elif s == "troop_select" and abs(x - 1020) < 40:
            state["screen"] = "march_confirm"
        elif s == "march_confirm" and abs(x - 980) < 40:
            state["screen"] = "world_map"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            enable_gather=True,
            gather_resource="food",
            gather_rounds=1,
            gather_level=4,
            gather_max_march_minutes=3.0,
        ),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(
        bot,
        "detect_gui_state",
        lambda _f: ("MAP", None) if state["screen"] == "world_map" else ("UNKNOWN", None),
    )

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        s = state["screen"]
        if s == "search_open":
            return [_make_item(f"Lv.{state['lv']}", 450, 355), _make_item("Search", 450, 455)]
        if s == "node_popup":
            return [_make_item("Lv.4 Cropland", 860, 220), _make_item("Gather", 900, 500)]
        if s == "troop_select":
            return [_make_item("New Troops", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("March 01:10", 980, 620)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    assert bot.task_gather_resource() == 1
    assert state["searched_lv"] == 4


def test_march_queue_fraction_parser_and_upscaled_ocr() -> None:
    """Right-side queue parser handles 1/2, 2/2, 3/3, 4/4, 5/5, OCR quirks, and 2.5x upscaled tiny HUD badge."""
    assert RoKTaskBot._parse_march_queue_fraction("1/2") == (1, 2)
    assert RoKTaskBot._parse_march_queue_fraction("2/2") == (2, 2)
    assert RoKTaskBot._parse_march_queue_fraction("3/3") == (3, 3)
    assert RoKTaskBot._parse_march_queue_fraction("4/4") == (4, 4)
    assert RoKTaskBot._parse_march_queue_fraction("5/5") == (5, 5)
    assert RoKTaskBot._parse_march_queue_fraction("队列 3／3") == (3, 3)
    assert RoKTaskBot._parse_march_queue_fraction("l/2") == (1, 2)
    assert RoKTaskBot._parse_march_queue_fraction("2|2") == (2, 2)
    assert RoKTaskBot._parse_march_queue_fraction("01:25") is None
    assert RoKTaskBot._parse_march_queue_fraction("12/22") is None

    # Render a realistic small right-side HUD badge "2/2" inside ROI_MARCH_QUEUE_BAR and verify real RapidOCR reads it
    frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    cv2.rectangle(frame, (1165, 130), (1255, 168), (20, 28, 38), -1)
    cv2.putText(frame, "2/2", (1182, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    bot = RoKTaskBot(driver=_ScriptedDriver(frame_fn=lambda: frame))
    assert bot._read_march_queue_count(frame) == (2, 2)


def test_gather_checks_right_queue_bar_home_map_and_stops_when_full(monkeypatch) -> None:
    """Verify right-side queue bar check:
    1) 3/3, 4/4, 5/5 in HOME City stops immediately with 0 taps.
    2) HOME -> MAP switch with 4/4 on MAP stops BEFORE tapping Magnifier.
    3) 1/2 allows 1 gather; once sidebar updates to 2/2, round 2 stops cleanly without searching again.
    """
    # 1) Full queue visible right in HOME City (3/3, 4/4, 5/5) -> 0 taps
    for full_label in ("3/3", "4/4", "5/5"):
        drv_home = _ScriptedDriver()
        bot_home = RoKTaskBot(driver=drv_home, config=RoKConfig(enable_gather=True, gather_rounds=3))
        monkeypatch.setattr(bot_home, "_sleep", lambda _s: None)
        monkeypatch.setattr(bot_home, "detect_gui_state", lambda _f: ("HOME", None))
        monkeypatch.setattr(
            bot_home,
            "_ocr_items",
            lambda _f, roi_1280=None, min_conf=0.42, lbl=full_label: [_make_item(lbl, 1210, 150)]
            if roi_1280 is not None and roi_1280[0] >= 1100
            else [],
        )
        assert bot_home.task_gather_resource() == 0
        assert drv_home.taps == []

    # 2) Queue bar not visible in HOME, switches to MAP where 4/4 IS visible -> never taps Magnifier!
    state2 = {"view": "HOME"}

    def on_tap2(x: int, y: int) -> None:
        if state2["view"] == "HOME" and abs(x - 60) < 35 and abs(y - 640) < 35:
            state2["view"] = "MAP"

    drv_map = _ScriptedDriver(on_tap=on_tap2)
    bot_map = RoKTaskBot(driver=drv_map, config=RoKConfig(enable_gather=True, gather_rounds=3))
    monkeypatch.setattr(bot_map, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot_map, "detect_gui_state", lambda _f: (state2["view"], None))
    monkeypatch.setattr(
        bot_map,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.42: [_make_item("4/4", 1210, 150)]
        if state2["view"] == "MAP" and roi_1280 is not None and roi_1280[0] >= 1100
        else [],
    )
    assert bot_map.task_gather_resource() == 0
    assert POS_MAGNIFIER not in drv_map.taps

    # 3) Starts at 1/2 with gather_rounds=3 -> dispatches 1 squad, queue becomes 2/2 -> stops before round 2!
    state3 = {"screen": "world_map", "active": 1, "max_q": 2, "magnifier_taps": 0}

    def on_tap3(x: int, y: int) -> None:
        s = state3["screen"]
        if s == "world_map" and abs(x - POS_MAGNIFIER[0]) < 30 and abs(y - POS_MAGNIFIER[1]) < 30:
            state3["magnifier_taps"] += 1
            state3["screen"] = "search_open"
        elif s == "search_open" and abs(x - 450) < 40 and abs(y - 450) < 40:
            state3["screen"] = "node_centered"
        elif s == "node_centered" and abs(x - POS_MAP_CENTER[0]) < 30:
            state3["screen"] = "node_popup"
        elif s == "node_popup" and abs(x - 900) < 40:
            state3["screen"] = "troop_select"
        elif s == "troop_select" and abs(x - 1020) < 40:
            state3["screen"] = "march_confirm"
        elif s == "march_confirm" and abs(x - 980) < 40:
            state3["active"] += 1
            state3["screen"] = "world_map"

    drv3 = _ScriptedDriver(on_tap=on_tap3)
    bot3 = RoKTaskBot(driver=drv3, config=RoKConfig(enable_gather=True, gather_resource="food", gather_rounds=3))
    monkeypatch.setattr(bot3, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot3, "_dismiss_popups_safely", lambda max_taps=2: None)
    monkeypatch.setattr(
        bot3,
        "detect_gui_state",
        lambda _f: ("MAP", None) if state3["screen"] == "world_map" else ("UNKNOWN", None),
    )

    def fake_ocr3(_frame, roi_1280=None, min_conf=0.42):
        s = state3["screen"]
        if s == "world_map" and roi_1280 is not None and roi_1280[0] >= 1100:
            return [_make_item(f"{state3['active']}/{state3['max_q']}", 1210, 150)]
        if s == "search_open":
            return [_make_item("Cropland", 450, 640), _make_item("搜索", 450, 450)]
        if s == "node_popup":
            return [_make_item("Lv.5 Cropland", 860, 220), _make_item("采集", 900, 500)]
        if s == "troop_select":
            return [_make_item("创建部队", 1020, 200)]
        if s == "march_confirm":
            return [_make_item("行军 00:45", 980, 620)]
        return []

    monkeypatch.setattr(bot3, "_ocr_items", fake_ocr3)

    assert bot3.task_gather_resource() == 1
    assert state3["active"] == 2
    assert state3["magnifier_taps"] == 1


def test_upgrade_hybrid_auto_scan_fills_queues_and_closes_stray_popup(monkeypatch) -> None:
    """Hybrid auto-scan: pinned City Hall busy -> scans safe grid, closes stray Courier popup, upgrades 2 visible buildings, advances cursor."""
    pinned_ch = (485, 305)
    grid = RoKTaskBot._build_city_scan_points(exclude_positions=[pinned_ch])
    assert len(grid) == 21  # 22 total minus 1 excluded near pinned_ch
    assert all(240 <= x <= 1020 and 175 <= y <= 525 for x, y in grid)
    assert pinned_ch not in grid

    city_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _paste_tpl(city_frame, "map_button_0.png", 20, 620)

    ring_frame = city_frame.copy()
    hex_cx, hex_cy = 640, 620
    _draw_green_hex_upgrade(ring_frame, hex_cx, hex_cy, r=32)

    modal_frame = city_frame.copy()
    _paste_tpl(modal_frame, "window.png", 1065, 56)

    stray_pt = (415, 195)   # opens non-upgrade Courier Station popup
    b1_pt = (560, 195)      # upgradeable building 1
    b2_pt = (850, 195)      # upgradeable building 2
    state = {"phase": "city", "target": "", "upgraded": [], "stray_closed": 0}

    def make_frame() -> np.ndarray:
        if state["phase"] == "ring":
            return ring_frame
        if state["phase"] in ("modal_ch_busy", "modal_stray", "modal_upgrade"):
            return modal_frame
        return city_frame

    def on_tap(x: int, y: int) -> None:
        p = state["phase"]
        if p == "city":
            if abs(x - pinned_ch[0]) < 30 and abs(y - pinned_ch[1]) < 30:
                state["target"] = "ch"
                state["phase"] = "ring"
            elif abs(x - stray_pt[0]) < 25 and abs(y - stray_pt[1]) < 25:
                state["target"] = "stray"
                state["phase"] = "modal_stray"
            elif abs(x - b1_pt[0]) < 25 and abs(y - b1_pt[1]) < 25 and "b1" not in state["upgraded"]:
                state["target"] = "b1"
                state["phase"] = "ring"
            elif abs(x - b2_pt[0]) < 25 and abs(y - b2_pt[1]) < 25 and "b2" not in state["upgraded"]:
                state["target"] = "b2"
                state["phase"] = "ring"
        elif p == "ring" and abs(x - hex_cx) < 35 and abs(y - hex_cy) < 35:
            state["phase"] = "modal_ch_busy" if state["target"] == "ch" else "modal_upgrade"
        elif p == "modal_upgrade" and abs(x - 860) < 50 and abs(y - 560) < 40:
            state["upgraded"].append(state["target"])
            state["phase"] = "city"

    driver = _ScriptedDriver(on_tap=on_tap, frame_fn=make_frame)
    bot = RoKTaskBot(
        driver=driver,
        config=RoKConfig(
            upgrade_attempts=2,
            upgrade_building_positions=[pinned_ch],
            upgrade_auto_scan=True,
            enable_alliance_request=False,
        ),
    )
    monkeypatch.setattr(bot, "_sleep", lambda _s: None)

    def fake_dismiss(max_taps: int = 2) -> None:
        if state["phase"] == "modal_stray":
            state["stray_closed"] += 1
        state["phase"] = "city"

    monkeypatch.setattr(bot, "_dismiss_popups_safely", fake_dismiss)

    def fake_ocr(_frame, roi_1280=None, min_conf=0.42):
        p = state["phase"]
        if p == "modal_ch_busy":
            return [_make_item("升级中 03:10:00", 820, 280), _make_item("加速", 960, 280)]
        if p == "modal_stray":
            return [_make_item("神秘商人", 640, 160), _make_item("兑换", 820, 420)]
        if p == "modal_upgrade":
            return [_make_item("建筑战力 +80", 640, 220), _make_item("升级", 860, 560)]
        return []

    monkeypatch.setattr(bot, "_ocr_items", fake_ocr)

    assert bot.task_upgrade_building() is True
    assert bot.last_upgraded_count == 2
    assert state["upgraded"] == ["b1", "b2"]
    assert state["stray_closed"] >= 1
    assert bot._city_scan_cursor > 0






def test_find_blue_flask_hex_in_real_academy_ring_screenshot():
    import cv2
    from pathlib import Path

    frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "academy_ring.png"))
    bot = RoKTaskBot.__new__(RoKTaskBot)
    hit = bot._find_blue_hex_research(frame)
    assert hit is not None and hit.center is not None
    assert abs(hit.center[0] - 656) <= 20 and abs(hit.center[1] - 402) <= 20


def test_city_help_handshake_bubble_detected_in_screenshot_and_not_in_academy_ring():
    import cv2
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures"
    bot = RoKTaskBot(driver=None)
    hit = bot._find_city_help_bubble_fast(cv2.imread(str(fx / "city_help_bubble.png")))
    assert hit is not None and hit.center is not None
    assert abs(hit.center[0] - 519) <= 15 and abs(hit.center[1] - 193) <= 15
    assert bot._find_city_help_bubble_fast(cv2.imread(str(fx / "academy_ring.png"))) is None


def test_camp_ring_identifies_building_and_blue_train_hex_and_blocked_zones():
    import cv2
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures"
    bot = RoKTaskBot(driver=None)
    expect = {
        1: ("barracks", 656, False, False),
        2: ("siege", 850, True, False),
        3: ("stable", 1176, True, False),
        4: ("archery", 671, True, False),
        5: ("archery", 515, True, False),
    }
    for i, (key, tx, busy, blocked) in expect.items():
        frame = cv2.imread(str(fx / f"camp_ring_{i}.png"))
        k, title = bot._identify_camp(frame)
        assert k == key, (i, k)
        loc = bot._locate_train_button(frame, title)
        assert loc["hex"] is not None and abs(loc["hex"][0] - tx) <= 15, (i, loc)
        assert loc["busy"] is busy, (i, loc)
        assert (loc["blocked"] > 0.4) is blocked, (i, loc)


def test_blocked_rule_flags_button_under_chat_strip_and_hud():
    import numpy as np

    bot = RoKTaskBot(driver=None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert bot._blocked_overlap(frame, (200, 650, 100, 110)) == 1.0  # under 简化模式/chat strip
    assert bot._blocked_overlap(frame, (700, 660, 100, 110)) == 1.0  # bottom nav bar
    assert bot._blocked_overlap(frame, (650, 400, 100, 110)) == 0.0


def test_train_task_taps_rightmost_blue_hex_and_skips_busy_camp(monkeypatch) -> None:
    import cv2
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures"

    def run(fixture: str, camp: str):
        frame = cv2.imread(str(fx / fixture))
        drv = _ScriptedDriver(frame_fn=lambda: frame.copy())
        bot = RoKTaskBot(driver=drv, config=RoKConfig(enable_train=True, train_camps=(camp,)))
        bot._camp_pos[camp] = (520, 300)
        monkeypatch.setattr(bot, "_sleep", lambda _s: None)
        monkeypatch.setattr(bot, "detect_gui_state", lambda _f: ("HOME", None))
        monkeypatch.setattr(bot, "_ensure_home_city", lambda: True)
        monkeypatch.setattr(bot, "_dismiss_popups_safely", lambda *_a, **_k: None)
        monkeypatch.setattr(bot, "_run_training_screen", lambda _n: True)
        n = bot.task_train_troops()
        return n, drv.taps

    n, taps = run("camp_ring_1.png", "barracks")  # idle barracks, green upgrade in the middle
    assert n == 1 and (656, 573) in taps

    n, taps = run("camp_ring_2.png", "siege")  # gold speed-up in the ring -> busy, no train tap
    assert n == 0 and (850, 488) not in taps


def test_tutorial_advisor_dialog_detected_and_advances_without_clicking_long_sentence(monkeypatch) -> None:
    import cv2
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures"
    dlg_frame = cv2.imread(str(fx / "tutorial_dialog.png"))
    home_frame = cv2.imread(str(fx / "camp_ring_1.png"))

    state = {"phase": "dialog"}
    logs: list[str] = []

    def on_tap(x: int, y: int) -> None:
        if state["phase"] == "dialog":
            state["phase"] = "done"

    drv = _ScriptedDriver(
        on_tap=on_tap,
        frame_fn=lambda: dlg_frame.copy() if state["phase"] == "dialog" else home_frame.copy(),
    )
    bot = RoKTaskBot(driver=drv)
    assert bot._find_tutorial_dialog(dlg_frame) is not None
    assert bot._find_tutorial_dialog(home_frame) is None

    monkeypatch.setattr(bot, "_sleep", lambda _s: None)
    monkeypatch.setattr(bot, "_log", lambda lvl, msg: logs.append(f"[{lvl}] {msg}"))
    monkeypatch.setattr(
        bot,
        "_ocr_items",
        lambda _f, roi_1280=None, min_conf=0.32: (
            [
                _make_item("顾问", 240, 500),
                _make_item("真是令人痛心，可是我们现在兵寡势微，只能继续收留村民了。", 580, 590),
            ]
            if state["phase"] == "dialog"
            else []
        ),
    )

    bot.task_tutorial(max_steps=15)
    assert state["phase"] == "done"
    assert len(drv.taps) == 1
    assert drv.taps[0][0] > 900 and drv.taps[0][1] > 500
    assert any("顾问" in m and "对话" in m for m in logs)


def test_dismiss_appearance_subpage_taps_top_left_back_not_android_back() -> None:
    from unittest.mock import MagicMock
    from autopilot.rok.bot import POS_SUBPAGE_BACK_LEFT

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot.detect_gui_state = MagicMock(side_effect=[("UNKNOWN", None), ("HOME", None)])
    bot._is_appearance_subpage_open = MagicMock(return_value=True)
    bot._tap_ref = MagicMock()

    bot._dismiss_popups_safely(max_taps=2)

    bot._tap_ref.assert_called_once()
    assert bot._tap_ref.call_args.args[:2] == POS_SUBPAGE_BACK_LEFT
    driver.press_key.assert_not_called()
    driver.keyevent.assert_not_called()


def test_has_gray_back_button_rejects_red_avatar() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Paint top-left region bright red (BGR) like the dragon avatar
    frame[0:90, 0:90] = (0, 0, 220)
    assert bot._has_gray_back_button_top_left(frame) is False

    # Paint top-left region neutral gray like the '<' back button
    gray_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    gray_frame[8:74, 8:80] = (170, 170, 170)
    assert bot._has_gray_back_button_top_left(gray_frame) is True


def test_find_search_pm_buttons_hsv_pair() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.full((720, 1280, 3), 235, dtype=np.uint8)
    # Draw two cyan-blue squares matching real 1280x720 Search panel (BGR roughly 245, 165, 25)
    frame[404:431, 295:322] = (245, 165, 25)  # '-' at (308, 417)
    frame[404:431, 575:602] = (245, 165, 25)  # '+' at (588, 417)

    dec_hit, inc_hit = bot._find_search_pm_buttons_hsv(frame)
    assert dec_hit is not None and inc_hit is not None
    assert abs(dec_hit.center[0] - 308) <= 2 and abs(dec_hit.center[1] - 417) <= 2
    assert abs(inc_hit.center[0] - 588) <= 2 and abs(inc_hit.center[1] - 417) <= 2


def test_city_collect_due_interval() -> None:
    import time
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig(city_collect_interval_minutes=30.0))
    assert bot._is_city_collect_due() is True  # First run always due

    bot._last_city_collect_ts = time.monotonic()
    assert bot._is_city_collect_due() is False  # Just ran -> skip

    bot._last_city_collect_ts = time.monotonic() - 31 * 60
    assert bot._is_city_collect_due() is True  # >30 min -> due again


def test_locate_city_collect_hex_requires_two_hexes() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    title = MatchResult(found=True, rect=Rect(500, 260, 120, 40), confidence=0.95, text="农场")

    # Only 1 pale-blue hex ('i' info button) -> must NOT tap!
    bot._find_pale_blue_hexes = MagicMock(return_value=[(568, 497, 102, 110)])
    assert bot._locate_city_collect_hex(frame, title) is None

    # 2 pale-blue hexes (left='i', right=collect) -> must return rightmost
    bot._find_pale_blue_hexes = MagicMock(
        return_value=[(568, 497, 102, 110), (833, 498, 102, 110)]
    )
    assert bot._locate_city_collect_hex(frame, title) == (833, 498, 102, 110)


def test_train_troops_loads_profile_positions_and_skips_scan(tmp_path) -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(
        driver,
        RoKConfig(
            enable_train=True,
            train_camps=("barracks", "siege"),
            profiles_path=str(tmp_path / "profiles.json"),
        ),
    )
    prof, _ = bot.profile_store.get_or_create("240354443", "执政官240354443", "")
    prof.set_building_primary("兵营", (400, 320))
    prof.set_building_primary("攻城武器厂", (860, 260))
    bot.profile_store.save_profile(prof)
    bot.current_profile = prof

    bot._ensure_home_city = MagicMock()
    bot._dismiss_popups_safely = MagicMock()
    bot._build_city_scan_points = MagicMock(return_value=[(100, 100)])
    # Simulate OCR failure at barracks (must NOT pop saved coord or trigger 22-pt scan)
    bot._tap_ref = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(return_value=("HOME", None))
    bot._find_pale_blue_hexes = MagicMock(return_value=[])

    bot.task_train_troops()

    assert bot._camp_pos["barracks"] == (400, 320)
    assert bot._camp_pos["siege"] == (860, 260)
    assert bot._camp_miss_count["barracks"] == 1
    assert bot._build_city_scan_points.call_count == 0


def test_network_disconnect_clicks_confirm_button_not_body_text() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Body sentence mentions "重新连接" at y=380; actual button "确定" is at y=482
    items = [
        MatchResult(found=True, rect=Rect(540, 220, 200, 40), confidence=0.98, text="网络已断开"),
        MatchResult(found=True, rect=Rect(470, 355, 340, 40), confidence=0.97, text="请点击确定重新连接。"),
        MatchResult(found=True, rect=Rect(580, 462, 120, 40), confidence=0.98, text="确定"),
    ]
    bot._sleep = MagicMock()

    bot._check_safety_guards(frame, items=items)

    driver.tap.assert_called_once()
    tx, ty = driver.tap.call_args.args[:2]
    # Must click "确定" button around y=482, NOT the body text at y=375!
    assert ty >= 450 and abs(tx - 640) <= 20


def test_city_collect_does_not_rescan_after_first_pass() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._ensure_home_city = MagicMock()
    bot._recenter_home_city = MagicMock()
    bot._build_city_scan_points = MagicMock(return_value=[(400, 300), (500, 300)])
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._blocked_overlap = MagicMock(return_value=0.0)
    bot._identify_city_resource = MagicMock(return_value=(None, None))
    bot._dismiss_popups_safely = MagicMock()

    # No floating resource bubbles -> skip immediately without scanning grid points
    assert bot.task_city_collect() == 0
    assert bot._build_city_scan_points.call_count == 0

    bot.task_city_collect()
    assert bot._build_city_scan_points.call_count == 0


def test_apply_jitter_bounded_gaussian() -> None:
    from autopilot.drivers.base import DeviceDriver

    # jitter=0 -> exact coordinate
    assert DeviceDriver.apply_jitter(500, 300, jitter=0) == (500, 300)

    pts = [DeviceDriver.apply_jitter(500, 300, jitter=8) for _ in range(200)]
    assert all(492 <= x <= 508 and 292 <= y <= 308 for x, y in pts)
    assert len(set(pts)) > 10


def test_find_idle_zzz_bubbles_detects_diagonal_pair() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.full((720, 1280, 3), (40, 100, 50), dtype=np.uint8)  # dark green grass BGR
    # Draw two white diagonal 'Z' glyphs mimicking real Barracks Zzz
    frame[356:371, 512:524] = (250, 250, 250)  # lower-left z
    frame[340:355, 527:540] = (250, 250, 250)  # upper-right Z

    pts = bot._find_idle_zzz_bubbles(frame)
    assert len(pts) == 1
    tx, ty = pts[0]
    assert 490 <= tx <= 540 and 390 <= ty <= 430


def test_end_of_cycle_recheck_runs_and_stops_when_idle() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(
        driver,
        RoKConfig(
            enable_upgrade=True,
            enable_train=True,
            enable_tech=False,
            enable_gather=False,
            enable_quests=False,
            enable_alliance_help=False,
            enable_alliance_request=False,
            enable_profile_sync=False,
            enable_city_collect=False,
            enable_end_of_cycle_recheck=True,
            end_of_cycle_recheck_max_passes=2,
            loop_forever=False,
        ),
    )
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock()
    bot._detect_idle_zzz_multiframe = MagicMock(return_value=[])
    bot.last_upgraded_count = 0
    bot.task_upgrade_building = MagicMock(return_value=False)
    bot.task_train_troops = MagicMock(return_value=0)

    bot.run(max_cycles=1)

    # First pass + 1 recheck pass (stops immediately after recheck finds no new work)
    assert bot.task_upgrade_building.call_count == 2
    assert bot.task_train_troops.call_count == 2


def test_parse_builder_status_from_ocr() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())

    busy_items = [
        MatchResult(found=True, rect=Rect(400, 260, 180, 40), confidence=0.95, text="建造中"),
        MatchResult(found=True, rect=Rect(600, 260, 180, 40), confidence=0.95, text="03:09:25"),
    ]
    assert bot._parse_builder_status_from_ocr(busy_items) is False

    idle_items = [
        MatchResult(found=True, rect=Rect(400, 260, 180, 40), confidence=0.95, text="03:09:25"),
        MatchResult(found=True, rect=Rect(400, 340, 180, 40), confidence=0.95, text="空闲"),
    ]
    assert bot._parse_builder_status_from_ocr(idle_items) is True

    unknown_items = [
        MatchResult(found=True, rect=Rect(400, 260, 180, 40), confidence=0.95, text="市政厅"),
    ]
    assert bot._parse_builder_status_from_ocr(unknown_items) is None


def test_upgrade_building_skips_when_builders_all_busy() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig(check_builder_hut_before_upgrade=True))
    bot._check_builder_hut_has_idle = MagicMock(return_value=False)

    assert bot.task_upgrade_building() is False
    assert bot.last_upgraded_count == 0


def test_deselect_building_taps_empty_grass_when_ring_open_in_home() -> None:
    from unittest.mock import MagicMock
    from autopilot.rok.bot import POS_CITY_DESELECT_SPOTS

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot.detect_gui_state = MagicMock(return_value=("HOME", None))
    # First check: ring is visible; after tapping empty grass: ring is gone
    bot._has_open_building_ring = MagicMock(side_effect=[True, False])
    bot._tap_ref = MagicMock()

    assert bot._deselect_building() is True
    bot._tap_ref.assert_called_once()
    assert bot._tap_ref.call_args.args[:2] == POS_CITY_DESELECT_SPOTS[0]


def test_find_visible_map_resource_nodes_ignores_dark_barbarian_badges() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.full((720, 1280, 3), (45, 130, 80), dtype=np.uint8)  # map grass BGR
    # White resource badge (close to center)
    frame[380:394, 628:653] = (230, 230, 230)
    # White resource badge (farther from center)
    frame[220:234, 300:325] = (230, 230, 230)
    # Dark barbarian badge (must be IGNORED!)
    frame[380:394, 500:525] = (30, 30, 30)

    nodes = bot._find_visible_map_resource_nodes(frame)
    assert len(nodes) == 2
    # Closest node to center (640, 360) must be first
    assert abs(nodes[0][0] - 640) <= 20


def test_gather_nearby_skips_cannot_gather_prompt_and_continues() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    driver.is_connected = True
    driver.zoom.return_value = False
    bot = RoKTaskBot(driver, RoKConfig(gather_mode="nearby", gather_rounds=1, gather_nearby_max_pans=0))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_world_map = MagicMock()
    bot._capture = MagicMock(return_value=frame)
    bot._check_march_queue_status = MagicMock(return_value=(False, None))
    bot._find_visible_map_resource_nodes = MagicMock(return_value=[(640, 350), (435, 459)])
    # First node triggers "cannot gather", second node succeeds
    bot._is_cannot_gather_prompt = MagicMock(side_effect=[True, False])
    bot._is_resource_node_popup_open = MagicMock(return_value=True)
    bot._locate_and_tap_gather = MagicMock(return_value=MatchResult(found=True, rect=Rect(900, 480, 80, 40), confidence=0.9))
    bot._ocr_items = MagicMock(return_value=[])
    bot._is_all_armies_busy = MagicMock(return_value=False)
    bot._find_and_tap_button = MagicMock(return_value=MatchResult(found=True, rect=Rect(900, 600, 80, 40), confidence=0.9))

    assert bot.task_gather_nearby() == 1


def test_find_city_resource_bubbles_prefers_yellow_full_and_classifies_types() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.full((720, 1280, 3), (45, 130, 80), dtype=np.uint8)  # city grass BGR

    # White lumber bubble (BGR orange-brown center)
    frame[350:406, 500:552] = (245, 245, 245)
    frame[362:392, 512:540] = (40, 110, 210)

    # Pale-yellow FULL lumber bubble (cream-yellow bg BGR ~(190, 235, 245))
    frame[350:406, 650:702] = (190, 235, 245)
    frame[362:392, 662:690] = (40, 110, 210)

    # Pale-yellow FULL food bubble (bright green corn center BGR ~(40, 200, 110))
    frame[350:406, 800:852] = (190, 235, 245)
    frame[362:392, 812:840] = (40, 200, 110)

    hits = bot._find_city_resource_bubbles(frame)
    assert len(hits) >= 2
    # Yellow full bubbles must sort before white bubbles
    assert hits[0]["is_full"] is True
    assert {h["type"] for h in hits} >= {"wood", "food"}


def test_is_patch_dimmed_rejects_dark_background_x() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    # Dimmed background X (mean V ~25.5 like real disconnect overlay)
    dim_frame = np.full((720, 1280, 3), 26, dtype=np.uint8)
    assert bot._is_patch_dimmed(dim_frame, Rect(1070, 60, 50, 50), min_mean_v=110.0) is True

    # Active foreground X (bright beige header mean V ~200)
    bright_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
    assert bot._is_patch_dimmed(bright_frame, Rect(1070, 60, 50, 50), min_mean_v=110.0) is False


def test_dismiss_popups_handles_disconnect_over_dimmed_modal() -> None:
    from unittest.mock import MagicMock
    from autopilot.rok.bot import ROI_MODAL_CLOSE_X

    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.full((720, 1280, 3), 26, dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._match_templates = MagicMock(
        side_effect=lambda *a, **kw: (
            MatchResult(found=True, rect=Rect(1070, 60, 50, 50), confidence=0.88, label="window.png")
            if kw.get("roi_1280") == ROI_MODAL_CLOSE_X
            else None
        )
    )
    bot._ocr_items = MagicMock(
        return_value=[
            MatchResult(found=True, rect=Rect(540, 220, 200, 40), confidence=0.98, text="网络已断开"),
            MatchResult(found=True, rect=Rect(470, 355, 340, 40), confidence=0.97, text="请点击确定重新连接。"),
            MatchResult(found=True, rect=Rect(580, 462, 120, 40), confidence=0.98, text="确定"),
        ]
    )
    bot._sleep = MagicMock()

    bot._dismiss_popups_safely(max_taps=1)

    tx, ty = driver.tap.call_args.args[:2]
    assert abs(tx - 640) <= 25 and ty >= 450


def test_gather_nearby_aborts_when_not_on_world_map() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig(gather_mode="nearby"))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_world_map = MagicMock(return_value=False)
    bot._find_visible_map_resource_nodes = MagicMock()

    assert bot.task_gather_nearby() == 0
    bot._find_visible_map_resource_nodes.assert_not_called()


def test_tech_tab_switch_uses_left_blue_ribbons() -> None:
    from unittest.mock import MagicMock
    from autopilot.rok.bot import POS_TECH_TAB_ECONOMY, POS_TECH_TAB_MILITARY

    bot = RoKTaskBot(MagicMock(), RoKConfig(tech_priority="military"))
    assert POS_TECH_TAB_ECONOMY == (68, 182)
    assert POS_TECH_TAB_MILITARY == (79, 305)
    assert bot.config.tech_priority == "military"


def test_locate_train_button_detects_upgrading_two_hex_ring() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Paint a gold '>>' speedup hexagon at (463, 449), +153px right of Info 'i' (310, 451)
    frame[409:489, 418:508] = (20, 210, 250)  # bright gold in BGR
    bot._find_pale_blue_hexes = MagicMock(return_value=[(310, 451, 102, 108)])

    loc = bot._locate_train_button(frame, None)
    assert loc["hex"] is None
    assert loc["busy"] is True
    assert loc["upgrading"] is True


def test_locate_train_button_accepts_two_pale_blue_hexes_265px_apart() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._find_pale_blue_hexes = MagicMock(return_value=[(697, 386, 102, 109), (962, 385, 101, 108)])

    loc = bot._locate_train_button(frame, None)
    assert loc["hex"] == (962, 385, 101, 108)
    assert loc["upgrading"] is False
    assert loc["busy"] is False


def test_locate_train_button_never_taps_lone_info_hex() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._find_pale_blue_hexes = MagicMock(return_value=[(310, 451, 102, 108)])

    loc = bot._locate_train_button(frame, None)
    assert loc["hex"] is None
    assert loc["busy"] is False
    assert loc["upgrading"] is False


def test_builder_management_ignores_extra_builder_rental_timer() -> None:
    from unittest.mock import MagicMock

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    items = [
        MatchResult(found=True, rect=Rect(380, 210, 320, 30), confidence=0.98, text="您的建造队列正处于空闲状态"),
        MatchResult(found=True, rect=Rect(450, 255, 260, 25), confidence=0.95, text="工人们已经准备好开始新的工作"),
        MatchResult(found=True, rect=Rect(880, 235, 110, 40), confidence=0.98, text="建造"),
        MatchResult(found=True, rect=Rect(380, 370, 320, 30), confidence=0.98, text="您的建造队列正处于空闲状态"),
        MatchResult(found=True, rect=Rect(450, 415, 280, 25), confidence=0.95, text="额外建筑工人剩余时间：14:40:47"),
        MatchResult(found=True, rect=Rect(880, 395, 110, 40), confidence=0.98, text="建造"),
    ]
    assert bot._parse_builder_status_from_ocr(items) is True


def test_builder_hut_taps_rightmost_hammer_hex_not_left_info() -> None:
    from unittest.mock import MagicMock

    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._get_builder_hut_anchor = MagicMock(return_value={"view": "center", "x": 650, "y": 240, "dx": 0.0, "dy": 0.0, "zoom": 0})
    bot._ensure_home_city = MagicMock()
    bot._deselect_building = MagicMock()
    bot._dismiss_popups_safely = MagicMock()
    bot._tap_building_anchor = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    # Left = 'i' info (x=590), Right = hammer+gear (x=760)
    bot._find_pale_blue_hexes = MagicMock(return_value=[(590, 360, 100, 110), (760, 360, 100, 110)])
    bot._is_builder_management_modal_open = MagicMock(return_value=True)
    bot._ocr_items = MagicMock(return_value=[MatchResult(found=True, rect=Rect(380, 210, 320, 30), confidence=0.98, text="您的建造队列正处于空闲状态")])

    assert bot._check_builder_hut_has_idle() is True
    assert driver.tap.call_args.args[:2] == (760, 360)


def test_check_safety_guards_dismisses_rating_popup_with_later() -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    bot._sleep = MagicMock()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    items = [
        MatchResult(found=True, rect=Rect(410, 345, 460, 45), confidence=0.97, text="执政官，快来把您在游戏中的精彩历程分享给大家吧！"),
        MatchResult(found=True, rect=Rect(432, 457, 190, 62), confidence=0.98, text="好评"),
        MatchResult(found=True, rect=Rect(660, 454, 192, 64), confidence=0.98, text="吐槽"),
        MatchResult(found=True, rect=Rect(581, 554, 116, 43), confidence=0.97, text="稍后再说"),
    ]
    assert bot._check_safety_guards(frame, items) is True
    tx, ty = driver.tap.call_args.args[:2]
    assert abs(tx - 639) <= 10 and abs(ty - 575) <= 10


def test_find_city_idle_bubbles_matches_build_and_research_only() -> None:
    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[95:125, 401:462] = (145, 190, 175)    # 研究
    frame[284:320, 630:690] = (145, 190, 175)   # 建造
    frame[400:432, 170:231] = (145, 190, 175)   # 招募 (must be ignored)
    bot._ocr_items = MagicMock(
        return_value=[
            MatchResult(found=True, rect=Rect(408, 99, 46, 18), confidence=0.96, text="研究"),
            MatchResult(found=True, rect=Rect(638, 290, 44, 20), confidence=0.97, text="建造"),
            MatchResult(found=True, rect=Rect(178, 404, 44, 20), confidence=0.96, text="招募"),
        ]
    )
    found = bot._find_city_idle_bubbles(frame)
    assert "build" in found and "research" in found and "recruit" not in found


def test_recenter_home_city_clears_camera_dirty_and_offset() -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    bot._camera_dirty = True
    bot._cam_dx, bot._cam_dy = 120.0, -85.0
    bot._dismiss_popups_safely = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(
        return_value=("HOME", MatchResult(found=True, rect=Rect(20, 620, 60, 60), confidence=0.95))
    )
    bot._sleep = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)

    bot._recenter_home_city(reason="自动造兵")
    assert bot._camera_dirty is False
    assert bot._cam_dx == 0.0 and bot._cam_dy == 0.0


def test_tap_calibrated_building_recenters_after_prior_tap() -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig())
    bot._tap_ref = MagicMock(side_effect=lambda x, y, **kw: (x, y))
    bot._recenter_home_city = MagicMock(side_effect=lambda **kw: setattr(bot, "_camera_dirty", False))
    bot._bring_point_to_safe_center = MagicMock(side_effect=lambda pos, **kw: pos)

    bot._camera_dirty = False
    bot._tap_calibrated_building((516, 445), reason="自动造兵")
    assert bot._recenter_home_city.call_count == 0
    assert bot._camera_dirty is True

    bot._tap_calibrated_building((881, 178), reason="自动造兵")
    assert bot._recenter_home_city.call_count == 1
    assert bot._camera_dirty is True


def test_measure_camera_shift_recovers_exact_translation() -> None:
    import cv2

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    rng = np.random.default_rng(42)
    base = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(150, 1100))
        y = int(rng.integers(130, 560))
        w = int(rng.integers(18, 42))
        h = int(rng.integers(18, 42))
        base[y : y + h, x : x + w] = tuple(int(c) for c in rng.integers(60, 240, size=3))

    shifted = cv2.warpAffine(base, np.float32([[1, 0, 60], [0, 1, -45]]), (1280, 720))
    res = bot._measure_camera_shift(base, shifted)
    assert res is not None
    real_dx, real_dy, inliers = res
    assert inliers >= 15
    assert abs(real_dx - 60.0) <= 3.0 and abs(real_dy - (-45.0)) <= 3.0


def test_bring_point_to_safe_center_tracks_measured_shift_and_stops_at_wall() -> None:
    bot = RoKTaskBot(MagicMock(), RoKConfig())
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._wait_camera_settled = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    # Step 1 moves (1044, 287) -> (994, 307) (still outside x1=920); step 2 hits map wall (-3, 2) and stops.
    bot._measure_camera_shift = MagicMock(side_effect=[(-50.0, 20.0, 42), (-3.0, 2.0, 38)])

    new_pt = bot._bring_point_to_safe_center((1044, 287), max_steps=2, reason="自动造兵")
    assert new_pt is not None
    assert abs(new_pt[0] - 991) <= 2 and abs(new_pt[1] - 309) <= 2
    assert bot._camera_dirty is True


def test_nudge_camera_for_title_moves_bottom_right_stable_toward_center() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._wait_camera_settled = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._measure_camera_shift = MagicMock(return_value=None)  # fallback to requested swipe
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    title = MatchResult(found=True, rect=Rect(918, 356, 282, 52), confidence=0.95, text="马厩")

    assert bot._is_ribbon_near_edge(title) is True
    dx, dy = bot._nudge_camera_for_title(frame, title)
    assert dx < -150 and dy < -150
    assert bot._camera_dirty is True
    driver.swipe.assert_called_once()


def test_train_selected_camp_nudges_when_hexes_clipped_by_bottom_nav() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._sleep = MagicMock()
    bot._emit_frame = MagicMock()
    bot._run_training_screen = MagicMock(return_value=True)
    bot._dismiss_popups_safely = MagicMock()
    bot._wait_camera_settled = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._measure_camera_shift = MagicMock(return_value=None)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    title = MatchResult(found=True, rect=Rect(918, 356, 282, 52), confidence=0.95, text="马厩")
    bot._locate_train_button = MagicMock(
        side_effect=[
            {"hex": None, "busy": False, "upgrading": False, "blocked": 0.0},
            {"hex": (920, 420, 102, 108), "busy": False, "upgrading": False, "blocked": 0.0},
        ]
    )

    assert bot._train_selected_camp("stable", frame, title, (1044, 287)) == "started"
    driver.swipe.assert_called_once()
    driver.tap.assert_called_once_with(920, 420, jitter=3)


def test_city_collect_skips_blind_scan_when_cached_pos_or_bubble_collected() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._ensure_home_city = MagicMock()
    bot._recenter_home_city = MagicMock()
    bot._deselect_building = MagicMock(return_value=True)
    bot._dismiss_popups_safely = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._sleep = MagicMock()
    bot._build_city_scan_points = MagicMock(return_value=[(400, 300), (500, 300)])
    bot._find_city_resource_bubbles = MagicMock(
        return_value=[{"type": "food", "center": (756, 534), "is_full": False, "score": 0.9}]
    )
    bot._city_resource_pos = {"stone": (662, 650)}
    bot._load_profile_resource_positions = MagicMock(return_value={"stone": (662, 650)})
    bot._tap_calibrated_building = MagicMock(return_value=(662, 420))
    bot._identify_city_resource = MagicMock(return_value=(None, None))

    count = bot.task_city_collect()

    assert count == 1
    # Bubble-only mode: do NOT tap cached buildings or run 22-point blind scan
    bot._tap_calibrated_building.assert_not_called()
    assert bot._city_resource_pos.get("stone") == (662, 650)
    bot._build_city_scan_points.assert_not_called()


def test_sync_camera_offset_from_canonical_updates_offset_without_recenter() -> None:
    bot = RoKTaskBot(MagicMock(), RoKConfig())
    bot._canonical_home_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._measure_camera_shift = MagicMock(return_value=(-45.0, 28.0, 36))
    bot._camera_dirty = True

    assert bot._sync_camera_offset_from_canonical(reason="自动造兵") is True
    assert bot._cam_dx == -45.0 and bot._cam_dy == 28.0
    assert bot._camera_dirty is False


def test_manual_calibration_ensures_home_city_before_opening_dialog() -> None:
    from autopilot.rok.bot import RoKCallbacks
    from autopilot.rok.profile import GovernorProfile

    driver = MagicMock()
    driver.is_connected = True
    cfg = RoKConfig(
        enable_profile_sync=True,
        require_manual_calibration_on_new_profile=True,
        auto_scan_buildings_on_new_profile=False,
    )
    order: list[str] = []
    prof = GovernorProfile(key="id:123456", governor_id="123456", name="TestGov")

    def _on_cal(p: GovernorProfile) -> bool:
        order.append("calibration")
        assert p is prof
        return False

    bot = RoKTaskBot(driver, cfg, callbacks=RoKCallbacks(on_calibration_needed=_on_cal))
    bot._run_task_safely = MagicMock(return_value=(True, prof))
    bot._dismiss_popups_safely = MagicMock(side_effect=lambda *_: order.append("dismiss"))
    bot._ensure_home_city = MagicMock(side_effect=lambda: order.append("ensure_home") or True)
    bot._recenter_home_city = MagicMock(side_effect=lambda reason="": order.append("recenter"))
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(return_value=("HOME", None))
    bot._check_control = MagicMock(side_effect=InterruptedError("stop loop"))

    try:
        bot.run()
    except InterruptedError:
        pass

    assert order == ["dismiss", "ensure_home", "recenter", "calibration"]


def test_manual_calibration_skipped_when_not_in_home_city() -> None:
    from autopilot.rok.bot import RoKCallbacks
    from autopilot.rok.profile import GovernorProfile

    driver = MagicMock()
    driver.is_connected = True
    cfg = RoKConfig(
        enable_profile_sync=True,
        require_manual_calibration_on_new_profile=True,
        auto_scan_buildings_on_new_profile=False,
    )
    prof = GovernorProfile(key="id:123456", governor_id="123456", name="TestGov")
    on_cal = MagicMock(return_value=True)

    bot = RoKTaskBot(driver, cfg, callbacks=RoKCallbacks(on_calibration_needed=on_cal))
    bot._run_task_safely = MagicMock(return_value=(True, prof))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=False)
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(return_value=("MAP", None))
    bot._check_control = MagicMock(side_effect=InterruptedError("stop loop"))

    try:
        bot.run()
    except InterruptedError:
        pass

    bot._dismiss_popups_safely.assert_called_once_with(2)
    bot._ensure_home_city.assert_called_once()
    on_cal.assert_not_called()


def test_manual_calibration_skipped_when_post_state_still_map() -> None:
    from autopilot.rok.bot import RoKCallbacks
    from autopilot.rok.profile import GovernorProfile

    driver = MagicMock()
    driver.is_connected = True
    cfg = RoKConfig(
        enable_profile_sync=True,
        require_manual_calibration_on_new_profile=True,
        auto_scan_buildings_on_new_profile=False,
    )
    prof = GovernorProfile(key="id:123456", governor_id="123456", name="TestGov")
    on_cal = MagicMock(return_value=True)

    bot = RoKTaskBot(driver, cfg, callbacks=RoKCallbacks(on_calibration_needed=on_cal))
    bot._run_task_safely = MagicMock(return_value=(True, prof))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(return_value=("MAP", None))
    bot._check_control = MagicMock(side_effect=InterruptedError("stop loop"))

    try:
        bot.run()
    except InterruptedError:
        pass

    on_cal.assert_not_called()


def test_research_taps_calibrated_academy_instead_of_floating_bubble() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._get_effective_academy_pos = MagicMock(return_value=(520, 440))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._find_city_idle_bubbles = MagicMock(return_value={"research": (490, 360)})
    bot._tap_calibrated_building = MagicMock()
    bot._tap_ref = MagicMock()
    bot._ocr_items = MagicMock(return_value=[])
    bot._check_safety_guards = MagicMock()
    bot._read_selected_building_name = MagicMock(return_value="学院")
    bot._open_academy_research_panel = MagicMock(return_value=False)

    assert bot.task_upgrade_tech() is False
    bot._tap_ref.assert_not_called()
    assert bot._tap_calibrated_building.call_count >= 1
    assert bot._tap_calibrated_building.call_args_list[0].args[0] == (520, 440)


def test_research_aborts_when_watchtower_selected_twice() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._get_effective_academy_pos = MagicMock(return_value=(520, 440))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._deselect_building = MagicMock(return_value=True)
    bot._recenter_home_city = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._find_city_idle_bubbles = MagicMock(return_value={})
    bot._tap_calibrated_building = MagicMock()
    bot._ocr_items = MagicMock(return_value=[])
    bot._check_safety_guards = MagicMock()
    bot._read_selected_building_name = MagicMock(return_value="警戒塔")
    bot._open_academy_research_panel = MagicMock(return_value=True)

    assert bot.task_upgrade_tech() is False
    bot._recenter_home_city.assert_called_once()
    assert bot._deselect_building.call_count == 2
    bot._open_academy_research_panel.assert_not_called()


def test_capture_aborts_after_max_consecutive_adb_failures() -> None:
    from autopilot.rok.bot import _BotAborted

    driver = MagicMock()
    driver.screenshot = MagicMock(side_effect=RuntimeError("ADB 命令失败 (exec-out screencap -p): device offline"))
    bot = RoKTaskBot(driver, RoKConfig(max_consecutive_adb_failures=3))

    for _ in range(2):
        try:
            bot._capture()
            raise AssertionError("Expected RuntimeError before reaching retry limit")
        except RuntimeError:
            pass

    try:
        bot._capture()
        raise AssertionError("Expected _BotAborted on 3rd consecutive ADB failure")
    except _BotAborted:
        pass

    assert bot._consecutive_adb_failures == 3
    assert driver.screenshot.call_count == 3


def test_capture_resets_adb_failure_counter_on_success() -> None:
    driver = MagicMock()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    driver.screenshot = MagicMock(
        side_effect=[
            RuntimeError("ADB 命令失败: device not found"),
            frame,
        ]
    )
    bot = RoKTaskBot(driver, RoKConfig(max_consecutive_adb_failures=3))

    try:
        bot._capture()
    except RuntimeError:
        pass
    assert bot._consecutive_adb_failures == 1

    out = bot._capture()
    assert out is frame
    assert bot._consecutive_adb_failures == 0


def test_set_gather_search_level_auto_max_caps_taps_by_ocr_level() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._sleep = MagicMock()
    bot._emit_frame = MagicMock()
    bot._match_search_pm_button = MagicMock(
        side_effect=lambda _f, kind, **_kw: MatchResult(
            found=True, rect=Rect(300, 400, 32, 32), confidence=0.95
        )
        if kind == "inc"
        else None
    )
    # Current level Lv.5 -> max_taps = 8 - 5 = 3 (stops at Lv.8)
    bot._read_search_panel_level = MagicMock(side_effect=[5, 6, 7, 8])

    res = bot._set_gather_search_level(0, POS_TAB_FOOD)
    assert res == 8
    assert driver.tap.call_count == 3


def test_read_search_panel_level_parses_colon_and_skips_plus_at_8() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._ocr_items = MagicMock(
        return_value=[MatchResult(found=True, text="等级: 8", rect=Rect(720, 400, 60, 20), confidence=0.92)]
    )
    bot._match_search_pm_button = MagicMock(
        return_value=MatchResult(found=True, rect=Rect(760, 430, 32, 32), confidence=0.95)
    )

    assert bot._read_search_panel_level(frame, POS_TAB_FOOD) == 8
    assert bot._set_gather_search_level(0, POS_TAB_FOOD) == 8
    assert driver.tap.call_count == 0


def test_set_gather_search_level_skips_blind_pm_spam_when_ocr_none() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._sleep = MagicMock()
    bot._emit_frame = MagicMock()
    bot._read_search_panel_level = MagicMock(return_value=None)
    bot._match_search_pm_button = MagicMock(
        return_value=MatchResult(found=True, rect=Rect(300, 400, 32, 32), confidence=0.95)
    )

    assert bot._set_gather_search_level(4, POS_TAB_FOOD) is None
    assert driver.tap.call_count == 1


def test_chat_drawer_detection_and_dismiss_via_collapse_tab() -> None:
    import cv2

    driver = MagicMock()
    driver.tap = MagicMock(return_value=(715, 380))
    bot = RoKTaskBot(driver, RoKConfig())
    bot._sleep = MagicMock()

    # Build synthetic 1280x720 frame matching left-half beige chat drawer + tan '<' tab
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[100:680, 100:690] = cv2.cvtColor(np.uint8([[[22, 48, 205]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[330:430, 690:745] = cv2.cvtColor(np.uint8([[[22, 82, 165]]]), cv2.COLOR_HSV2BGR)[0, 0]

    assert bot._is_chat_drawer_open(frame) is True
    assert bot._is_chat_drawer_open(np.zeros((720, 1280, 3), dtype=np.uint8)) is False

    # _dismiss_popups_safely taps POS_CHAT_COLLAPSE_BTN (715, 380) when chat drawer is open
    clean = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(side_effect=[frame, frame, clean])
    bot.detect_gui_state = MagicMock(side_effect=[("UNKNOWN", None), ("HOME", None)])
    bot._dismiss_popups_safely(max_taps=2)

    assert driver.tap.call_count == 1
    tx, ty = driver.tap.call_args.args[:2]
    assert abs(tx - 715) <= 4 and abs(ty - 380) <= 4


def test_find_free_blue_open_buttons_filters_by_blue_color_and_exact_text() -> None:
    import cv2

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Blue button around (400, 520)
    frame[495:545, 330:470] = cv2.cvtColor(np.uint8([[[105, 190, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
    # Gold/yellow button around (820, 520) — must be ignored!
    frame[495:545, 750:890] = cv2.cvtColor(np.uint8([[[25, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]

    items = [
        MatchResult(found=True, rect=Rect(370, 505, 60, 30), confidence=0.95, text="开启"),
        MatchResult(found=True, rect=Rect(790, 505, 60, 30), confidence=0.95, text="开启"),
        MatchResult(found=True, rect=Rect(360, 560, 80, 30), confidence=0.95, text="立即开启"),
    ]
    hits = bot._find_free_blue_open_buttons(frame, items)
    assert len(hits) == 1
    assert hits[0].center == (400, 520)


def test_tavern_recruit_opens_free_blue_chest_and_closes() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._sleep = MagicMock()
    bot._emit_frame = MagicMock()
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._get_effective_tavern_pos = MagicMock(return_value=(420, 360))
    bot._tap_calibrated_building = MagicMock()
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._ocr_items = MagicMock(return_value=[])
    bot._check_safety_guards = MagicMock()
    bot._read_selected_building_name = MagicMock(return_value="酒馆")
    bot._find_blue_hex_recruit = MagicMock(
        return_value=MatchResult(found=True, rect=Rect(480, 480, 80, 80), confidence=0.9)
    )
    bot._find_free_blue_open_buttons = MagicMock(
        side_effect=[
            [MatchResult(found=True, rect=Rect(360, 500, 70, 30), confidence=0.95, text="开启")],
            [],
        ]
    )
    bot._tap_ref = MagicMock(return_value=(640, 620))

    assert bot.task_tavern_recruit() == 1
    bot._tap_calibrated_building.assert_called_once()
    assert driver.tap.call_count == 2  # 1 recruit hex + 1 free blue '开启'
    bot._dismiss_popups_safely.assert_called()


def test_train_direct_offset_preserves_canonical_camp_pos() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig(train_camps=("barracks",)))
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._detect_idle_zzz_multiframe = MagicMock(return_value=[])
    bot._sync_camera_offset_from_canonical = MagicMock(return_value=True)
    bot._cam_dx = 230.0
    bot._cam_dy = 195.0
    bot._camera_dirty = True
    bot._camp_pos = {"barracks": (427, 407)}
    bot._bring_point_to_safe_center = MagicMock(return_value=(640, 360))
    bot._tap_ref = MagicMock(return_value=(640, 360))
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot.detect_gui_state = MagicMock(return_value=("HOME", None))
    bot._find_pale_blue_hexes = MagicMock(return_value=[(500, 500), (640, 500)])
    bot._ocr_items = MagicMock(return_value=[])
    bot._check_safety_guards = MagicMock()
    title = MatchResult(found=True, rect=Rect(300, 120, 120, 40), confidence=0.95, text="兵营")
    bot._identify_camp = MagicMock(return_value=("barracks", title))
    bot._persist_camp_pos_to_profile = MagicMock()
    bot._train_selected_camp = MagicMock(return_value="started")
    bot._dismiss_popups_safely = MagicMock()
    bot._train_scan_done_once = True

    started = bot.task_train_troops()
    assert started == 1
    assert bot._camp_pos["barracks"] == (427, 407)
    bot._persist_camp_pos_to_profile.assert_called_once_with("barracks", (427, 407))


def test_find_green_hex_upgrade_ignores_small_tech_research_icon() -> None:
    import cv2

    bot = RoKTaskBot(MagicMock(), RoKConfig())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Small ~36x36 green square tech badge (like '灌溉' floating over Academy at (843, 192))
    green_bgr = cv2.cvtColor(np.uint8([[[60, 180, 190]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[174:210, 825:861] = green_bgr
    frame[186:198, 839:847] = (240, 240, 240)
    assert bot._find_green_hex_upgrade(frame, roi_1280=(0, 100, 1280, 620)) is None

    # Real large green upgrade hexagon (r=32 -> ~64x64) is still detected
    _draw_green_hex_upgrade(frame, 640, 560, r=32)
    hit = bot._find_green_hex_upgrade(frame, roi_1280=(0, 100, 1280, 620))
    assert hit is not None
    assert abs(hit.center[0] - 640) <= 10 and abs(hit.center[1] - 560) <= 10


def test_upgrade_tech_skips_when_gold_speedup_hex_visible() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig(enable_alliance_request=False))
    bot._get_effective_academy_pos = MagicMock(return_value=(520, 440))
    bot._dismiss_popups_safely = MagicMock()
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._deselect_building = MagicMock(return_value=True)
    bot._capture = MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    bot._find_city_idle_bubbles = MagicMock(return_value={})
    bot._tap_calibrated_building = MagicMock(return_value=(520, 440))
    bot._ocr_items = MagicMock(return_value=[])
    bot._check_safety_guards = MagicMock()
    bot._read_selected_building_name = MagicMock(return_value="学院")
    bot._find_pale_blue_hexes = MagicMock(return_value=[(460, 450, 96, 104)])
    bot._has_gold_speedup_right_of_info = MagicMock(return_value=True)
    bot._open_academy_research_panel = MagicMock(return_value=True)

    assert bot.task_upgrade_tech() is False
    bot._deselect_building.assert_called_once()
    bot._open_academy_research_panel.assert_not_called()


def test_upgrade_building_skips_castle_and_watchtower_by_name() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig(check_builder_hut_before_upgrade=False, upgrade_auto_scan=False))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._sleep = MagicMock()
    bot._get_effective_upgrade_positions = MagicMock(return_value=[(640, 360)])
    bot._tap_calibrated_building = MagicMock(return_value=(640, 360))
    bot._check_safety_guards = MagicMock()
    bot._deselect_building = MagicMock()
    bot._dismiss_popups_safely = MagicMock()

    # Action-bar check skips 城堡 and 箭塔/警戒塔 without opening modal
    for bname in ("城堡", "箭塔", "警戒塔"):
        bot._is_upgrade_modal_open = MagicMock(return_value=False)
        bot._read_selected_building_name = MagicMock(return_value=bname)
        bot._ocr_items = MagicMock(return_value=[])
        bot._open_selected_building_upgrade_modal = MagicMock(return_value=True)
        assert bot.task_upgrade_building() is False
        bot._open_selected_building_upgrade_modal.assert_not_called()

    # Modal header check skips 城堡 and 箭塔 even if action-bar check wasn't hit
    bot._is_upgrade_modal_open = MagicMock(return_value=True)
    bot._ocr_items = MagicMock(
        return_value=[MatchResult(found=True, text="城堡", rect=Rect(580, 90, 80, 30), confidence=0.95)]
    )
    bot._find_prereq_go_button = MagicMock(return_value=None)
    assert bot.task_upgrade_building() is False
    bot._find_prereq_go_button.assert_not_called()

    # Must NOT confuse HUD age text "城堡时代" or "市政厅" with excluded buildings
    assert bot._is_excluded_upgrade_building("城堡时代") is False
    assert bot._is_excluded_upgrade_building("市政厅") is False


def test_commander_unlock_popup_dismisses_via_bottom_left_confirm() -> None:
    driver = MagicMock()
    bot = RoKTaskBot(driver, RoKConfig())
    bot._sleep = MagicMock()
    bot._emit_frame = MagicMock()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._ocr_items = MagicMock(
        return_value=[
            MatchResult(found=True, text="其他文明 / 浴火战矛", rect=Rect(180, 90, 200, 30), confidence=0.95),
            MatchResult(found=True, text="历史", rect=Rect(100, 240, 50, 24), confidence=0.93),
            MatchResult(found=True, text="确定", rect=Rect(160, 568, 90, 40), confidence=0.97),
        ]
    )

    assert bot._dismiss_commander_unlock_popup(frame) is True
    assert driver.tap.call_count == 1
    tx, ty = driver.tap.call_args.args[:2]
    assert 150 <= tx <= 260 and 560 <= ty <= 620


def test_cycle_task_plan_preserves_dependencies_and_shuffles() -> None:
    cfg = RoKConfig(
        enable_tutorial=True,
        enable_city_collect=True,
        enable_quests=True,
        enable_tavern_recruit=True,
        enable_alliance_help=True,
        enable_upgrade=True,
        enable_tech=True,
        enable_train=True,
        enable_alliance_request=True,
        enable_gather=True,
        enable_barbarians=True,
        randomize_task_order=True,
    )
    bot = RoKTaskBot(MagicMock(), cfg)
    bot._is_city_collect_due = MagicMock(return_value=True)

    orders = set()
    for _ in range(12):
        plan = bot._build_cycle_task_plan()
        assert plan[0] == "新手教程"
        req_idx = plan.index("联盟求助")
        assert req_idx > plan.index("建筑升级")
        assert req_idx > plan.index("科技研究")
        assert set(plan[-2:]) == {"野外采集", "打野蛮人"}
        orders.add(tuple(plan))
    assert len(orders) >= 2
