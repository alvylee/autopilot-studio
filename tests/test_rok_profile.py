from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from autopilot.models import MatchResult, Rect
from autopilot.rok.bot import POS_PROFILE_CLOSE_X, RoKConfig, RoKTaskBot
from autopilot.rok.profile import ProfileStore


def _make_item(text: str, cx: int, cy: int, w: int = 80, h: int = 32, conf: float = 0.95) -> MatchResult:
    return MatchResult(
        found=True,
        rect=Rect(cx - w // 2, cy - h // 2, w, h),
        confidence=conf,
        text=text,
        label="ocr",
    )


def test_parse_governor_profile_real_ocr_sample(tmp_path: Path) -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig(profiles_path=str(tmp_path / "profiles.json")))

    items = [
        _make_item("执政官(ID: 240354443)", 560, 180),
        _make_item("执政官240354443", 560, 220),
        _make_item("联盟", 490, 260),
        _make_item("[Y625]NôngDânĐôngLào", 560, 290),
        _make_item("战力", 930, 260),
        _make_item("41,252", 930, 290),
    ]
    gov_id, gov_name, alliance = bot._parse_governor_profile(items)
    assert gov_id == "240354443"
    assert gov_name == "执政官240354443"
    assert alliance == "[Y625]NôngDânĐôngLào"


def test_close_profile_modal_uses_wide_x_not_back(tmp_path: Path) -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig(profiles_path=str(tmp_path / "profiles.json")))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot.detect_gui_state = MagicMock(return_value=("UNKNOWN", None))
    bot._tap_ref = MagicMock()

    bot._close_profile_modal()

    bot._tap_ref.assert_called_once()
    assert bot._tap_ref.call_args.args[:2] == POS_PROFILE_CLOSE_X
    driver.press_key.assert_not_called()
    driver.keyevent.assert_not_called()


def test_profile_store_persists_and_skips_rescan(tmp_path: Path) -> None:
    store = ProfileStore(tmp_path / "profiles.json")
    prof, is_new = store.get_or_create("240354443", "执政官240354443", "[Y625]Test")
    assert is_new is True
    assert prof.has_buildings() is False

    prof.record_building("兵营", (520, 310))
    store.save_profile(prof)

    prof2, is_new2 = store.get_or_create("240354443", "新名字", "[Y625]Test")
    assert is_new2 is False
    assert prof2.has_buildings() is True
    assert prof2.first_pos("兵营") == (520, 310)
    assert prof2.name == "新名字"


def test_identify_and_scan_buildings_populates_camp_hints(tmp_path: Path) -> None:
    driver = MagicMock()
    driver.is_connected = True
    cfg = RoKConfig(profiles_path=str(tmp_path / "profiles.json"), enable_profile_sync=True)
    bot = RoKTaskBot(driver, cfg)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bot._capture = MagicMock(return_value=frame)
    bot._ensure_home_city = MagicMock(return_value=True)
    bot._recenter_home_city = MagicMock()
    bot._dismiss_popups_safely = MagicMock()
    bot._tap_ref = MagicMock()
    bot._sleep = MagicMock()
    bot._is_profile_modal_open = MagicMock(return_value=True)
    bot._close_profile_modal = MagicMock()
    bot._ocr_items = MagicMock(
        return_value=[
            _make_item("执政官(ID: 123456789)", 560, 180),
            _make_item("测试领主", 560, 220),
            _make_item("[ABC]Alliance", 560, 290),
        ]
    )

    prof = bot.task_identify_governor_profile()
    assert prof is not None
    assert prof.key == "id:123456789"
    assert prof.has_buildings() is False

    bot._build_city_scan_points = MagicMock(return_value=[(520, 310), (700, 310)])
    bot._blocked_overlap = MagicMock(return_value=0.0)
    bot._read_selected_building_name = MagicMock(side_effect=["兵营", None])
    added = bot.task_scan_city_buildings()
    assert added == 1
    assert bot._camp_pos["barracks"] == (520, 310)
    assert bot.profile_store.get_or_create("123456789", "测试领主")[0].first_pos("兵营") == (520, 310)
