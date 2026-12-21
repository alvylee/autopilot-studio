"""Offscreen PySide6 GUI smoke & visual rendering test for both Scene State Machine and Workflow tabs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from autopilot.ui.main_window import MainWindow
from autopilot.ui.theme import DARK_STYLESHEET


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_gui_launch_scene_identify_and_render(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow(base_dir=PROJECT_ROOT)
    win.show()
    app.processEvents()

    # Default mode is Game Scene State Machine connected to full SLG simulator
    assert win._driver is not None and win._driver.is_connected
    assert win._is_scene_mode()
    assert len(win._scene_profile.rules) >= 10
    assert win._canvas.current_frame() is not None

    # Test one-click category toggle
    win._toggle_scene_category("新手教程", False)
    assert all(not r.enabled for r in win._scene_profile.rules if r.category == "新手教程")
    win._toggle_scene_category("新手教程", True)
    assert all(r.enabled for r in win._scene_profile.rules if r.category == "新手教程")

    # One-shot scene identification on the initial tutorial screen
    win._identify_current_scene()
    app.processEvents()

    # Load MuMu starter template and confirm uncaptured templates are tagged "待截图"
    win._load_scene_file(PROJECT_ROOT / "workflows" / "slg_mumu_starter.scene.json")
    app.processEvents()
    statuses = [win._scene_tree.topLevelItem(i).text(3) for i in range(win._scene_tree.topLevelItemCount())]
    assert "待截图" in statuses

    # Reload demo_slg_full and switch tabs to verify Sequential Workflow tab
    win._load_scene_file(PROJECT_ROOT / "workflows" / "demo_slg_full.scene.json")
    win._left_tabs.setCurrentIndex(win.TAB_WORKFLOW)
    app.processEvents()
    assert len(win._workflow.steps) == 2

    # Switch back to Scene tab and verify GUI screenshot renders
    win._left_tabs.setCurrentIndex(win.TAB_SCENE)
    app.processEvents()
    screenshot_path = tmp_path / "studio_scene_preview.png"
    assert win.grab().save(str(screenshot_path))
    assert screenshot_path.stat().st_size > 10_000

    win.close()
    app.processEvents()
