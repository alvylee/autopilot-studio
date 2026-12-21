"""Tests for Game Scene State Machine schema, priority engine, anti-stuck recovery, and SLG end-to-end flow."""

from __future__ import annotations

from pathlib import Path

from autopilot.drivers.mock_slg_driver import MockSLGDriver
from autopilot.scene import FeatureCondition, SceneCallbacks, SceneEngine, SceneProfile, SceneRule


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_scene_profile_json_roundtrip(tmp_path: Path) -> None:
    profile = SceneProfile(name="SLG 测试方案", poll_interval_sec=0.3, idle_timeout_sec=10.0)
    rule = SceneRule(
        name="关闭公告",
        priority=100,
        category="异常/弹窗",
        match_logic="any",
        conditions=[
            FeatureCondition.create("ocr", query="CLOSE"),
            FeatureCondition.create("color", anchor_hex="#E53935", negate=True),
        ],
    )
    profile.rules.append(rule)

    out = tmp_path / "slg.scene.json"
    profile.save_json(out)
    loaded = SceneProfile.load_json(out)

    assert loaded.name == "SLG 测试方案"
    assert len(loaded.rules) == 1
    assert loaded.rules[0].priority == 100
    assert loaded.rules[0].conditions[1].negate is True


def test_slg_state_machine_full_end_to_end() -> None:
    profile = SceneProfile.load_json(PROJECT_ROOT / "workflows" / "demo_slg_idle.scene.json")
    driver = MockSLGDriver()
    logs: list[tuple[str, str]] = []

    engine = SceneEngine(
        driver=driver,
        base_dir=PROJECT_ROOT,
        callbacks=SceneCallbacks(on_log=lambda lvl, msg: logs.append((lvl, msg))),
    )

    ok = engine.run(profile, max_ticks=30)
    assert ok, f"SceneEngine failed! Logs: {logs}"

    # Verify every SLG daily routine happened automatically in priority order:
    assert driver.popups_closed == 1
    assert driver.harvest_count == 1
    assert driver.mail_claimed == 1
    assert driver.event_claimed == 1
    assert driver.marches_sent == 2
    assert driver.scene == "city"
    assert driver.food == 2500
    assert driver.gold == 500 + 1000 + 200 * 2
    assert driver.gems == 120 + 300


def test_scene_anti_stuck_idle_fallback() -> None:
    driver = MockSLGDriver()
    driver.connect()
    assert driver.scene == "popup"

    # Profile with no matching rules, short idle timeout -> should trigger press_back to dismiss popup -> city!
    profile = SceneProfile(
        name="防卡死测试",
        poll_interval_sec=0.05,
        idle_timeout_sec=0.12,
        idle_fallback_action="press_back",
        rules=[
            SceneRule(
                name="永远不匹配",
                priority=50,
                conditions=[FeatureCondition.create("ui", resource_id="nonexistent_id")],
            )
        ],
    )
    engine = SceneEngine(driver=driver, base_dir=PROJECT_ROOT)
    ok = engine.run(profile, max_ticks=6)
    assert ok
    assert driver.scene == "city"


def test_slg_full_tutorial_upgrade_gather_end_to_end() -> None:
    from autopilot.drivers.mock_slg_full_driver import MockSLGFullDriver

    profile = SceneProfile.load_json(PROJECT_ROOT / "workflows" / "demo_slg_full.scene.json")
    driver = MockSLGFullDriver()
    logs: list[tuple[str, str]] = []

    engine = SceneEngine(
        driver=driver,
        base_dir=PROJECT_ROOT,
        callbacks=SceneCallbacks(on_log=lambda lvl, msg: logs.append((lvl, msg))),
    )
    ok = engine.run(profile, max_ticks=40)
    assert ok, f"Full SLG flow failed! Logs: {logs}"

    assert driver.tutorial_done is True
    assert driver.city_hall_lv == 3
    assert driver.helps_clicked == 2
    assert driver.marches_sent == 2
    assert driver.scene == "city"


def test_mumu_starter_template_safe_with_uncaptured_templates() -> None:
    from autopilot.drivers.mock_slg_full_driver import MockSLGFullDriver

    profile = SceneProfile.load_json(PROJECT_ROOT / "workflows" / "slg_mumu_starter.scene.json")
    assert len(profile.rules) >= 15
    assert profile.reference_resolution == [1280, 720]

    driver = MockSLGFullDriver()
    engine = SceneEngine(driver=driver, base_dir=PROJECT_ROOT)
    screen, evals = engine.identify_current_scene(profile)
    assert screen is not None
    assert len(evals) == len([r for r in profile.rules if r.enabled])


def test_pause_and_alert_action_fires_callback_and_pauses() -> None:
    import threading
    import time

    driver = MockSLGDriver()
    alerts: list[tuple[str, str]] = []

    profile = SceneProfile(
        name="人工接管测试",
        poll_interval_sec=0.05,
        rules=[
            SceneRule(
                name="验证弹窗提醒",
                priority=200,
                action_mode="pause_and_alert",
                conditions=[FeatureCondition.create("ui", resource_id="btn_popup_close")],
            )
        ],
    )
    engine = SceneEngine(
        driver=driver,
        base_dir=PROJECT_ROOT,
        callbacks=SceneCallbacks(on_alert=lambda rule, msg: alerts.append((rule.name, msg))),
    )

    t = threading.Thread(target=lambda: engine.run(profile, max_ticks=5))
    t.start()
    time.sleep(0.25)
    assert len(alerts) == 1
    assert alerts[0][0] == "验证弹窗提醒"
    assert engine.is_paused is True

    engine.stop()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_reference_resolution_roi_scaling() -> None:
    from autopilot.drivers.mock_slg_full_driver import MockSLGFullDriver

    driver = MockSLGFullDriver()  # 960x540 (0.75x of 1280x720)
    driver.connect()
    screen = driver.screenshot()

    # SKIP button on 960x540 is at [810, 82, 118, 48] -> in 1280x720 coordinates that's [1050, 95, 220, 100]
    profile = SceneProfile(
        name="缩放测试",
        reference_resolution=[1280, 720],
        rules=[
            SceneRule(
                name="缩放OCR跳过",
                priority=100,
                conditions=[
                    FeatureCondition.create("ocr", query="SKIP", roi=[1050, 95, 220, 100]),
                ],
            )
        ],
    )
    engine = SceneEngine(driver=driver, base_dir=PROJECT_ROOT)
    _, evals = engine.identify_current_scene(profile)
    assert len(evals) == 1
    assert evals[0].matched is True


def test_upgrade_prerequisite_priority_and_busy_blocking() -> None:
    import cv2
    import numpy as np

    profile = SceneProfile.load_json(PROJECT_ROOT / "workflows" / "slg_mumu_starter.scene.json")
    upgrade_rules = [r for r in profile.sorted_rules() if r.category == "建筑升级" and r.enabled]

    driver = MockSLGDriver()
    engine = SceneEngine(driver=driver, base_dir=PROJECT_ROOT)

    def _make_upgrade_screen(prereq_text: str) -> np.ndarray:
        img = np.full((720, 1280, 3), 38, dtype=np.uint8)
        # Upgrade button at bottom right inside ROI [560, 470, 560, 210]
        cv2.rectangle(img, (760, 520), (960, 595), (60, 145, 70), -1)
        cv2.putText(img, "Upgrade", (795, 570), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        if prereq_text:
            # Prerequisite status / Go button inside ROI [720, 170, 440, 380]
            cv2.rectangle(img, (840, 250), (1080, 325), (65, 115, 190), -1)
            cv2.putText(img, prereq_text, (875, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        return img

    def _winner_id(screen: np.ndarray) -> str:
        ocr_cache = {}
        for r in upgrade_rules:
            ev = engine.evaluate_rule(r, screen, ocr_cache=ocr_cache, ref_res=[1280, 720])
            if ev.matched:
                return r.id
        return ""

    # 1. Missing prerequisite ("Go") -> must click Go, NOT Upgrade!
    assert _winner_id(_make_upgrade_screen("Go")) == "mumu_upgrade_prereq_go"

    # 2. Prerequisite currently upgrading ("Speedup") -> must close modal to wait, NOT Upgrade!
    assert _winner_id(_make_upgrade_screen("Speedup")) == "mumu_upgrade_prereq_busy_close"

    # 3. All prerequisites met (only "Upgrade" visible) -> clicks Upgrade!
    assert _winner_id(_make_upgrade_screen("")) == "mumu_upgrade_confirm"



