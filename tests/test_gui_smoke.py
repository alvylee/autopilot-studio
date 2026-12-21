"""Offscreen PySide6 GUI smoke & visual rendering test for Simple Mode and Pro Mode."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from autopilot.ui.main_window import MainWindow
from autopilot.ui.theme import DARK_STYLESHEET


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_gui_launch_simple_and_pro_modes(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow(base_dir=PROJECT_ROOT)
    win.show()
    app.processEvents()

    # Launches in beginner-friendly Simple Mode by default
    assert win._is_simple_ui is True
    assert win._driver is not None and win._driver.is_connected
    assert win._canvas.current_frame() is not None
    assert not win._right_panel_container.isVisible()

    # Guided crop mode activates banner cleanly and cancels cleanly
    win._start_guided_crop("search_icon", "assets/templates/mumu_search_icon.png", "框选放大镜")
    app.processEvents()
    assert win._guide_banner.isVisible()
    assert win._canvas.mode == "crop_template"
    win._cancel_guided_crop()
    assert not win._guide_banner.isVisible()

    # Toggle module from Simple Mode
    win._toggle_scene_category("新手教程", False)
    assert all(not r.enabled for r in win._scene_profile.rules if r.category == "新手教程")
    win._toggle_scene_category("新手教程", True)

    # Render Simple Mode screenshot
    simple_shot = tmp_path / "studio_simple_mode.png"
    assert win.grab().save(str(simple_shot))
    assert simple_shot.stat().st_size > 10_000

    # Switch to Pro Mode and verify both tabs + uncaptured template badges work
    win._apply_ui_mode(simple=False)
    app.processEvents()
    assert win._right_panel_container.isVisible()
    statuses = [win._scene_tree.topLevelItem(i).text(3) for i in range(win._scene_tree.topLevelItemCount())]
    assert "待截图" in statuses

    win._left_tabs.setCurrentIndex(win.TAB_WORKFLOW)
    app.processEvents()
    assert len(win._workflow.steps) == 2

    win.close()
    app.processEvents()
