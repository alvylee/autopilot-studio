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

    driver.zoom = MagicMock(return_value=False)
    bot._move_city_camera_to = MagicMock(return_value=(0.0, 0.0))
    bot._build_city_scan_points = MagicMock(return_value=[(520, 310), (700, 310)])
    bot._blocked_overlap = MagicMock(return_value=0.0)
    bot._read_selected_building_name = MagicMock(side_effect=["兵营"] + [None] * 10)
    added = bot.task_scan_city_buildings()
    assert added == 1
    assert bot._camp_pos["barracks"] == (520, 310)
    assert bot.profile_store.get_or_create("123456789", "测试领主")[0].first_pos("兵营") == (520, 310)


def test_switching_profile_clears_runtime_caches_and_isolates_coords(tmp_path: Path) -> None:
    driver = MagicMock()
    driver.is_connected = True
    store_path = str(tmp_path / "profiles.json")
    bot = RoKTaskBot(driver, RoKConfig(profiles_path=store_path, tech_academy_pos=(999, 999)))

    # Governor A
    prof_a, _ = bot.profile_store.get_or_create("111111111", "执政官A", "")
    prof_a.set_building_primary("兵营", (300, 260))
    prof_a.tech_academy_pos = [420, 240]
    prof_a.upgrade_building_positions = [[500, 300]]
    bot.profile_store.save_profile(prof_a)

    # Governor B (completely different city layout)
    prof_b, _ = bot.profile_store.get_or_create("222222222", "执政官B", "")
    prof_b.set_building_primary("兵营", (880, 460))
    prof_b.tech_academy_pos = [760, 320]
    prof_b.upgrade_building_positions = [[680, 420]]
    bot.profile_store.save_profile(prof_b)

    # Load A -> simulate populated runtime caches
    bot.current_profile = prof_a
    bot._camp_pos["barracks"] = (300, 260)
    bot._city_resource_pos["food"] = (400, 400)
    bot._train_scan_done_once = True
    bot._city_collect_scanned_once = True
    bot._last_city_collect_ts = 12345.0

    # Switch to B -> verify caches reset and coords isolated
    bot._reset_profile_runtime_caches()
    bot.current_profile = prof_b
    bot._apply_profile_building_hints(prof_b)

    assert bot._camp_pos == {"barracks": (880, 460)}
    assert bot._city_resource_pos == {}
    assert bot._train_scan_done_once is False
    assert bot._city_collect_scanned_once is False
    assert bot._last_city_collect_ts == 0.0
    assert bot._get_effective_academy_pos() == (760, 320)
    assert bot._get_effective_upgrade_positions() == [(680, 420)]


def test_building_anchor_dedupes_across_views_and_compensates_drift(tmp_path: Path) -> None:
    driver = MagicMock()
    driver.is_connected = True
    bot = RoKTaskBot(driver, RoKConfig(profiles_path=str(tmp_path / "profiles.json")))
    prof, _ = bot.profile_store.get_or_create("240354443", "执政官240354443", "")

    # Same building (Quarry) observed in center at (640, 580) and after panning south (dy=-240) at (640, 340)
    assert prof.record_building_anchor("采石场", 640, 580, view="center", cam_dx=0.0, cam_dy=0.0) is True
    assert prof.record_building_anchor("采石场", 640, 340, view="south", cam_dx=0.0, cam_dy=-240.0) is False

    # Drift compensation: if actual south swipe shifted -260px instead of -240px, tap shifts -20px in y
    bot._move_city_camera_to = MagicMock(return_value=(0.0, -260.0))
    bot._tap_ref = MagicMock(return_value=(640, 320))
    anchor = {"view": "south", "x": 640, "y": 340, "dx": 0.0, "dy": -240.0, "zoom": 0}
    bot._tap_building_anchor(anchor)
    assert bot._tap_ref.call_args.args[:2] == (640, 320)


def test_clear_buildings_preserves_identity_and_resets_caches(tmp_path: Path) -> None:
    store = ProfileStore(tmp_path / "profiles.json")
    prof, _ = store.get_or_create("240354443", "执政官240354443", "[Y625]Test")
    prof.record_building("农场", (520, 400))
    prof.record_building("兵营", (400, 320))
    prof.tech_academy_pos = [420, 240]
    prof.upgrade_building_positions = [[500, 300]]
    store.save_profile(prof)

    cleared = store.clear_buildings(key=None)
    assert cleared == 1

    reloaded, is_new = store.get_or_create("240354443", "", "")
    assert is_new is False
    assert reloaded.governor_id == "240354443"
    assert reloaded.name == "执政官240354443"
    assert reloaded.has_buildings() is False
    assert reloaded.tech_academy_pos is None
    assert reloaded.upgrade_building_positions == []


def test_manual_calibration_replaces_unique_and_syncs_academy(tmp_path: Path) -> None:
    store = ProfileStore(tmp_path / "profiles.json")
    prof, is_new = store.get_or_create("240354443", "执政官240354443", "")
    assert is_new is True
    assert prof.has_buildings() is False

    prof.set_building_anchor_manual("市政厅", 420, 260, view="center", cam_dx=0.0, cam_dy=0.0, zoom=0)
    prof.set_building_anchor_manual("市政厅", 430, 270, view="center", cam_dx=0.0, cam_dy=0.0, zoom=0)
    prof.set_building_anchor_manual("学院", 510, 180, view="center", cam_dx=0.0, cam_dy=0.0, zoom=0)
    prof.set_building_anchor_manual("木材厂", 520, 340, view="south", cam_dx=0.0, cam_dy=-260.0, zoom=0)
    store.save_profile(prof)

    reloaded, is_new2 = store.get_or_create("240354443", "", "")
    assert is_new2 is False
    assert len(reloaded.building_anchors["市政厅"]) == 1
    assert reloaded.first_pos("市政厅") == (430, 270)
    assert reloaded.tech_academy_pos == [510, 180]
    assert reloaded.first_anchor("木材厂")["view"] == "south"
    assert reloaded.first_anchor("木材厂")["dy"] == -260.0
