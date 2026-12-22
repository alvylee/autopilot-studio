"""Offscreen PySide6 GUI smoke & visual rendering test for Simple Mode (RoK Task Center) and Pro Mode."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from autopilot.ui.main_window import MainWindow
from autopilot.ui.theme import LIGHT_STYLESHEET


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_gui_launch_simple_and_pro_modes(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(LIGHT_STYLESHEET)

    win = MainWindow(base_dir=PROJECT_ROOT)
    win.show()
    app.processEvents()

    # Launches in zero-screenshot RoK Task Center Simple Mode by default
    assert win._is_simple_ui is True
    assert win._driver is not None and win._driver.is_connected
    assert win._canvas.current_frame() is not None
    assert not win._right_panel_container.isVisible()

    # Pick 2 target upgrade buildings on 960x540 -> normalized 1280x720: (640, 360) and (400, 480)
    win._start_pick_upgrade_building()
    app.processEvents()
    assert win._pending_pick_upgrade_building is True
    assert win._canvas.mode == "pick_point"
    win._on_canvas_point_picked(480, 270, "#ffffff")
    assert win._pending_pick_upgrade_building is False
    assert win._canvas.mode == "browse"

    win._start_pick_upgrade_building()
    app.processEvents()
    win._on_canvas_point_picked(300, 360, "#ffffff")
    assert win._canvas.mode == "browse"

    # Verify RoKConfig builder reflects checkboxes, spinboxes, and multi-building list accurately
    win._simple_panel._cb_barb.setChecked(True)
    win._simple_panel._barb_rounds_spin.setValue(4)
    win._simple_panel._gather_res_cb.setCurrentIndex(2)  # wood
    win._simple_panel._gather_rounds_spin.setValue(2)
    win._simple_panel._gather_level_cb.setCurrentIndex(3)  # Lv.5
    win._simple_panel._gather_max_march_spin.setValue(4)
    win._simple_panel._cb_train.setChecked(True)
    win._simple_panel._train_camp_cbs["siege"].setChecked(False)
    cfg = win._simple_panel.build_rok_config()
    assert cfg.enable_gather is True
    assert cfg.gather_resource == "wood"
    assert cfg.gather_rounds == 2
    assert cfg.gather_level == 5
    assert cfg.gather_max_march_minutes == 4.0
    assert cfg.enable_train is True
    assert cfg.train_camps == ("barracks", "archery", "stable")
    assert cfg.enable_barbarians is True
    assert cfg.barbarian_rounds == 4
    assert cfg.enable_upgrade is True
    assert cfg.upgrade_attempts == 2
    assert cfg.upgrade_auto_scan is True
    assert cfg.upgrade_building_pos == (640, 360)
    assert cfg.upgrade_building_positions == [(640, 360), (400, 480)]
    assert cfg.enable_quests is True
    assert cfg.enable_alliance_help is True
    assert cfg.enable_alliance_request is True

    # Test undo (pop) and clear helpers
    win._simple_panel.pop_upgrade_building_pos()
    assert win._simple_panel.upgrade_building_positions() == [(640, 360)]
    win._simple_panel.clear_upgrade_building_positions()
    assert win._simple_panel.upgrade_building_positions() == []

    # Test Academy coordinate picking (960x540 -> normalized 1280x720: (480, 280)) & auto-enable tech research
    win._start_pick_academy()
    app.processEvents()
    assert win._pending_pick_academy is True
    assert win._canvas.mode == "pick_point"
    win._on_canvas_point_picked(360, 210, "#ffffff")
    assert win._pending_pick_academy is False
    assert win._canvas.mode == "browse"
    cfg_tech = win._simple_panel.build_rok_config()
    assert cfg_tech.tech_academy_pos == (480, 280)
    assert cfg_tech.enable_tech is True
    assert cfg_tech.tech_priority == "economy"
    win._simple_panel.set_tech_academy_pos(None, persist=True)
    assert win._simple_panel.build_rok_config().tech_academy_pos is None

    # Clean up test-created user config file
    (PROJECT_ROOT / "workflows" / "rok_user_config.json").unlink(missing_ok=True)

    # Smoke-test demonstration recording mode start -> record tap -> undo -> cancel
    win._start_demonstration_recording()
    app.processEvents()
    assert win._is_recording is True
    assert win._canvas.mode == "record"
    win._on_canvas_record_tap(865, 106)
    assert len(win._recorder.actions) == 1
    win._undo_recorded_step()
    assert len(win._recorder.actions) == 0
    win._cancel_demonstration_recording()
    assert win._is_recording is False

    # Render Simple Mode screenshot
    simple_shot = tmp_path / "studio_simple_mode.png"
    assert win.grab().save(str(simple_shot))
    assert simple_shot.stat().st_size > 10_000

    # Switch to Pro Mode and verify scene category toggle & both tabs still work cleanly
    win._apply_ui_mode(simple=False)
    app.processEvents()
    assert win._right_panel_container.isVisible()

    win._toggle_scene_category("新手教程", False)
    assert all(not r.enabled for r in win._scene_profile.rules if r.category == "新手教程")
    win._toggle_scene_category("新手教程", True)

    win._toggle_scene_category("野外采集", False)
    win._toggle_scene_category("野外采集", True)

    statuses = [win._scene_tree.topLevelItem(i).text(3) for i in range(win._scene_tree.topLevelItemCount())]
    assert "待截图" in statuses

    win._left_tabs.setCurrentIndex(win.TAB_WORKFLOW)
    app.processEvents()
    assert len(win._workflow.steps) == 2

    win.close()
    app.processEvents()
