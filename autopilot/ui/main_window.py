"""Main Studio Window supporting both Game Scene State Machine and Sequential Workflow modes."""

from __future__ import annotations

import copy
import datetime
import json
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autopilot import __app_name__, __version__
from autopilot.drivers import (
    ADBDriver,
    DeviceDriver,
    EmulatorScanner,
    MockDriver,
    MockSLGDriver,
    MockSLGFullDriver,
    PCWindowDriver,
)
from autopilot.models import DeviceInfo, MatchResult, Rect, UIElement
from autopilot.rok.bot import RoKConfig
from autopilot.scene import FeatureCondition, SceneEngine, SceneProfile, SceneRule
from autopilot.ui.scene_editor import SceneRuleEditorWidget
from autopilot.ui.screen_canvas import ScreenCanvas
from autopilot.ui.simple_panel import SimpleModePanel
from autopilot.ui.step_editor import StepEditorWidget
from autopilot.ui.worker import RoKTaskWorker, SceneWorker, WorkflowWorker
from autopilot.vision.matcher import save_image_unicode
from autopilot.vision.ocr import get_ocr_engine
from autopilot.workflow.recorder import SmartActionRecorder
from autopilot.workflow.runner import WorkflowRunner
from autopilot.workflow.schema import STEP_CATALOG, Step, Workflow, create_default_step


class MainWindow(QMainWindow):
    """AutoPilot Studio Desktop Application Window."""

    TAB_SCENE = 0
    TAB_WORKFLOW = 1
    _calibration_requested = Signal(object, object, object)  # (profile, done_event, result_holder)

    def __init__(self, base_dir: Path, initial_file: Optional[Path] = None) -> None:
        super().__init__()
        self.base_dir = base_dir
        self._calibration_requested.connect(self._show_building_calibration_dialog)
        self.setWindowTitle(f"{__app_name__} v{__version__} — PC / 安卓模拟器游戏界面识别与自动化工作台")
        self.resize(1480, 880)

        self._devices: list[DeviceInfo] = []
        self._driver: Optional[DeviceDriver] = None
        self._custom_adb_path: Optional[str] = None
        self._is_simple_ui: bool = True
        self._pending_guided_slot: Optional[tuple[str, str]] = None  # (slot_id, rel_path)
        self._pending_teach_button: bool = False
        self._pending_pick_upgrade_building: bool = False
        self._pending_pick_academy: bool = False
        self._recorder = SmartActionRecorder(base_dir=base_dir)
        self._is_recording: bool = False

        # Mode 1: Game Scene State Machine
        self._scene_profile = SceneProfile(name="SLG 挂机状态机")
        self._scene_path: Optional[Path] = None
        self._rule_items: dict[str, QTreeWidgetItem] = {}

        # Mode 2: Sequential Workflow
        self._workflow = Workflow(name="新建自动化流程")
        self._workflow_path: Optional[Path] = None
        self._step_items: dict[str, QTreeWidgetItem] = {}

        self._worker: Optional[WorkflowWorker | SceneWorker | RoKTaskWorker] = None

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(2500)
        self._refresh_timer.timeout.connect(self._on_auto_refresh_tick)
        self._consecutive_refresh_failures = 0
        self._max_refresh_failures = 3

        self._build_toolbar()
        self._build_central_ui()
        self._build_status_bar()

        self._refresh_device_list(scan_emulators=False)

        # Load MuMu starter template & demo workflow by default
        default_scene = self.base_dir / "workflows" / "slg_mumu_starter.scene.json"
        if not default_scene.is_file():
            default_scene = self.base_dir / "workflows" / "demo_slg_full.scene.json"
        default_wf = self.base_dir / "workflows" / "demo_daily_quest.json"

        if initial_file and initial_file.is_file():
            self._load_any_file(initial_file)
        else:
            if default_scene.is_file():
                try:
                    self._load_scene_file(default_scene)
                except Exception as exc:
                    self._append_log("WARN", f"加载默认状态机方案失败: {exc}")
            if default_wf.is_file():
                try:
                    self._load_workflow_file(default_wf)
                except Exception as exc:
                    self._append_log("WARN", f"加载默认顺序流程失败: {exc}")

        # Only auto-connect when a real ADB emulator is online; never fall back to built-in mock simulator.
        first_adb = next((i for i, d in enumerate(self._devices) if d.driver_type == "adb"), -1)
        if first_adb >= 0:
            self._device_combo.setCurrentIndex(first_adb)
            self._connect_selected_device()
        else:
            self._append_log(
                "WARN",
                "未检测到在线 ADB 模拟器，已禁用自动连接内置演示模拟器。请启动 MuMu 后点击【一键连接 MuMu】或【手动连 ADB】。",
            )

        self._apply_ui_mode(simple=True)

    def _is_scene_mode(self) -> bool:
        return self._left_tabs.currentIndex() == self.TAB_SCENE

    # =========================================================================
    # UI Construction
    # =========================================================================

    def _build_toolbar(self) -> None:
        tb = QToolBar("主工具栏")
        tb.setMovable(False)
        self.addToolBar(tb)

        self._simple_title_lbl = QLabel(f"  {__app_name__} · 万国觉醒一键任务中心（MuMu 模拟器）")
        self._simple_title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #0F172A; background: transparent;")
        self._act_simple_title = tb.addWidget(self._simple_title_lbl)

        # Pro-mode toolbar widgets (hidden in Simple Mode to keep UI clutter-free)
        self._pro_toolbar_actions = []
        self._pro_toolbar_actions.append(tb.addWidget(QLabel(" 目标设备: ")))
        self._device_combo = QComboBox()
        self._device_combo.setMinimumWidth(290)
        self._pro_toolbar_actions.append(tb.addWidget(self._device_combo))

        btn_scan = QPushButton("扫描模拟器")
        btn_scan.setToolTip("自动查找 MuMu/雷电/夜神/逍遥/蓝叠的 adb.exe 与端口并连接")
        btn_scan.clicked.connect(lambda: self._refresh_device_list(scan_emulators=True))
        self._pro_toolbar_actions.append(tb.addWidget(btn_scan))

        btn_manual_adb = QPushButton("手动连ADB")
        btn_manual_adb.setToolTip("手动输入模拟器 ADB 端口（如 16384）或指定 adb.exe 路径")
        btn_manual_adb.clicked.connect(self._manual_connect_adb_dialog)
        self._pro_toolbar_actions.append(tb.addWidget(btn_manual_adb))

        btn_refresh_dev = QPushButton("刷新列表")
        btn_refresh_dev.clicked.connect(lambda: self._refresh_device_list(scan_emulators=False))
        self._pro_toolbar_actions.append(tb.addWidget(btn_refresh_dev))

        self._btn_connect = QPushButton("连接设备")
        self._btn_connect.setObjectName("primaryBtn")
        self._btn_connect.clicked.connect(self._toggle_connect)
        self._pro_toolbar_actions.append(tb.addWidget(self._btn_connect))

        self._pro_toolbar_actions.append(tb.addSeparator())

        btn_new = QPushButton("新建")
        btn_new.clicked.connect(self._on_new_clicked)
        self._pro_toolbar_actions.append(tb.addWidget(btn_new))

        btn_open = QPushButton("打开方案")
        btn_open.clicked.connect(self._on_open_clicked)
        self._pro_toolbar_actions.append(tb.addWidget(btn_open))

        btn_save = QPushButton("保存方案")
        btn_save.clicked.connect(self._on_save_clicked)
        self._pro_toolbar_actions.append(tb.addWidget(btn_save))

        self._pro_toolbar_actions.append(tb.addSeparator())

        self._btn_run = QPushButton("▶ 启动挂机")
        self._btn_run.setObjectName("successBtn")
        self._btn_run.clicked.connect(self._start_active_mode)
        self._pro_toolbar_actions.append(tb.addWidget(self._btn_run))

        self._btn_pause = QPushButton("⏸ 暂停")
        self._btn_pause.setObjectName("warnBtn")
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(self._toggle_pause)
        self._pro_toolbar_actions.append(tb.addWidget(self._btn_pause))

        self._btn_stop = QPushButton("⏹ 停止")
        self._btn_stop.setObjectName("dangerBtn")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_execution)
        self._pro_toolbar_actions.append(tb.addWidget(self._btn_stop))

        # Right-aligned spacer + Simple/Pro mode toggle
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding, spacer.sizePolicy().verticalPolicy().Preferred)
        tb.addWidget(spacer)

        self._btn_mode_switch = QPushButton("切换到专业模式")
        self._btn_mode_switch.setToolTip("在【极简3步挂机】和【专业规则编辑器】之间切换")
        self._btn_mode_switch.clicked.connect(lambda: self._apply_ui_mode(simple=not self._is_simple_ui))
        tb.addWidget(self._btn_mode_switch)

    def _build_central_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 6)
        root_layout.setSpacing(6)

        v_split = QSplitter(Qt.Orientation.Vertical)
        root_layout.addWidget(v_split, 1)

        self._h_split = QSplitter(Qt.Orientation.Horizontal)

        # Left stack: Index 0 = SimpleModePanel, Index 1 = Pro tabs
        self._left_stack = QStackedWidget()
        self._simple_panel = SimpleModePanel(self.base_dir)
        self._simple_panel.request_quick_connect_mumu.connect(self._quick_connect_mumu)
        self._simple_panel.request_manual_adb.connect(self._manual_connect_adb_dialog)
        self._simple_panel.request_connect_demo.connect(self._quick_connect_demo)
        self._simple_panel.request_pick_upgrade_building.connect(self._start_pick_upgrade_building)
        self._simple_panel.request_pick_academy.connect(self._start_pick_academy)
        self._simple_panel.clear_recorded_buildings_requested.connect(self._on_clear_recorded_buildings)
        self._simple_panel.request_module_toggle.connect(self._toggle_scene_category)
        self._simple_panel.request_world_target_changed.connect(self._apply_world_target)
        self._simple_panel.request_guided_crop.connect(self._start_guided_crop)
        self._simple_panel.request_teach_button.connect(self._start_teach_button)
        self._simple_panel.request_toggle_record.connect(self._toggle_demonstration_recording)
        self._simple_panel.request_undo_record.connect(self._undo_recorded_step)
        self._simple_panel.request_cancel_record.connect(self._cancel_demonstration_recording)
        self._simple_panel.request_run_recorded.connect(self._run_recorded_task)
        self._simple_panel.request_delete_recorded.connect(self._delete_recorded_task)
        self._simple_panel.request_start_stop_rok.connect(self._on_simple_start_stop_rok)
        self._simple_panel.request_start_stop.connect(self._on_simple_start_stop)
        self._simple_panel.request_pause.connect(self._toggle_pause)

        self._left_stack.addWidget(self._simple_panel)
        self._left_stack.addWidget(self._build_left_tabs())

        self._right_panel_container = self._build_right_inspector_stack()
        self._h_split.addWidget(self._left_stack)
        self._h_split.addWidget(self._build_center_screen_panel())
        self._h_split.addWidget(self._right_panel_container)
        self._h_split.setSizes([410, 990, 0])

        v_split.addWidget(self._h_split)
        v_split.addWidget(self._build_bottom_log_panel())
        v_split.setSizes([690, 145])

    def _build_left_tabs(self) -> QWidget:
        self._left_tabs = QTabWidget()
        self._left_tabs.addTab(self._build_scene_tab(), "界面状态机 (手游)")
        self._left_tabs.addTab(self._build_workflow_tab(), "顺序流程")
        self._left_tabs.currentChanged.connect(self._on_mode_tab_changed)
        return self._left_tabs

    def _build_scene_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Quick add scene rule presets
        lbl = QLabel("快速添加游戏界面规则")
        lbl.setObjectName("sectionTitle")
        layout.addWidget(lbl)

        grid = QGridLayout()
        grid.setSpacing(4)
        presets = [
            ("+ 教程引导", "新手教程", 145, "image", "click_matched"),
            ("+ 建筑升级", "建筑升级", 105, "ocr", "click_matched"),
            ("+ 野外采集", "野外采集", 70, "ocr", "click_matched"),
            ("+ 弹窗拦截", "异常/弹窗", 180, "image", "click_matched"),
            ("+ 人工接管", "异常/弹窗", 200, "ocr", "pause_and_alert"),
            ("+ 结束停止", "通用导航", 10, "ui", "stop_machine"),
        ]
        for idx, (title, cat, prio, ctype, act) in enumerate(presets):
            b = QPushButton(title)
            b.clicked.connect(
                lambda _, t=title, c=cat, p=prio, ct=ctype, a=act: self._add_scene_rule(
                    t.replace("+ ", ""), c, p, ct, a
                )
            )
            grid.addWidget(b, idx // 3, idx % 3)
        layout.addLayout(grid)

        # Functional module quick-enable toggles
        mod_row = QHBoxLayout()
        mod_row.setSpacing(6)
        self._module_checks: dict[str, QCheckBox] = {}
        for mod_name in ["新手教程", "建筑升级", "野外采集", "异常/弹窗"]:
            cb = QCheckBox(mod_name)
            cb.setChecked(True)
            cb.toggled.connect(lambda checked, m=mod_name: self._toggle_scene_category(m, checked))
            self._module_checks[mod_name] = cb
            mod_row.addWidget(cb)
        layout.addLayout(mod_row)

        # Profile name & polling settings
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("方案:"))
        self._scene_name_edit = QLineEdit(self._scene_profile.name)
        self._scene_name_edit.textChanged.connect(lambda v: setattr(self._scene_profile, "name", v))
        name_row.addWidget(self._scene_name_edit, 1)
        layout.addLayout(name_row)

        cfg_row = QHBoxLayout()
        cfg_row.setSpacing(4)
        self._poll_spin = QDoubleSpinBox()
        self._poll_spin.setRange(0.1, 30.0)
        self._poll_spin.setSingleStep(0.1)
        self._poll_spin.setPrefix("巡检:")
        self._poll_spin.setSuffix("s")
        self._poll_spin.setValue(self._scene_profile.poll_interval_sec)
        self._poll_spin.valueChanged.connect(lambda v: setattr(self._scene_profile, "poll_interval_sec", float(v)))

        self._fallback_cb = QComboBox()
        self._fallback_cb.addItem("卡死兜底: 按返回", "press_back")
        self._fallback_cb.addItem("卡死兜底: 点安全区", "tap_safe_corner")
        self._fallback_cb.addItem("卡死兜底: 关闭", "none")
        self._fallback_cb.currentIndexChanged.connect(
            lambda i: setattr(self._scene_profile, "idle_fallback_action", self._fallback_cb.itemData(i))
        )

        cfg_row.addWidget(self._poll_spin)
        cfg_row.addWidget(self._fallback_cb, 1)
        layout.addLayout(cfg_row)

        # Scene rule priority table
        self._scene_tree = QTreeWidget()
        self._scene_tree.setHeaderLabels(["优先级", "游戏界面规则", "分类", "状态"])
        self._scene_tree.setColumnWidth(0, 50)
        self._scene_tree.setColumnWidth(1, 160)
        self._scene_tree.setColumnWidth(2, 68)
        self._scene_tree.setColumnWidth(3, 56)
        self._scene_tree.setAlternatingRowColors(True)
        self._scene_tree.setRootIsDecorated(False)
        self._scene_tree.currentItemChanged.connect(self._on_scene_selection_changed)
        layout.addWidget(self._scene_tree, 1)

        # Controls
        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        btn_ident = QPushButton("识别当前界面")
        btn_ident.setObjectName("primaryBtn")
        btn_ident.clicked.connect(self._identify_current_scene)

        btn_dup = QPushButton("复制")
        btn_dup.clicked.connect(self._duplicate_selected_rule)

        btn_del = QPushButton("删除")
        btn_del.clicked.connect(self._delete_selected_rule)

        ctrl.addWidget(btn_ident, 1)
        ctrl.addWidget(btn_dup)
        ctrl.addWidget(btn_del)
        layout.addLayout(ctrl)

        return tab

    def _build_workflow_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        pal_title = QLabel("添加动作步骤")
        pal_title.setObjectName("sectionTitle")
        layout.addWidget(pal_title)

        grid = QGridLayout()
        grid.setSpacing(4)
        palette_types = [
            "find_image_click",
            "wait_image",
            "find_color_click",
            "ocr_find_click",
            "ui_find_click",
            "tap",
            "swipe",
            "wait",
            "loop",
            "if_condition",
            "input_text",
            "press_key",
        ]
        for idx, stype in enumerate(palette_types):
            meta = STEP_CATALOG[stype]
            btn = QPushButton(f"+ {meta['label']}")
            btn.setToolTip(meta["summary"])
            btn.clicked.connect(lambda _, t=stype: self._add_step(t))
            grid.addWidget(btn, idx // 3, idx % 3)
        layout.addLayout(grid)

        wf_row = QHBoxLayout()
        wf_row.addWidget(QLabel("流程名:"))
        self._wf_name_edit = QLineEdit(self._workflow.name)
        self._wf_name_edit.textChanged.connect(lambda v: setattr(self._workflow, "name", v))
        wf_row.addWidget(self._wf_name_edit, 1)
        layout.addLayout(wf_row)

        self._step_tree = QTreeWidget()
        self._step_tree.setHeaderLabels(["步骤", "参数摘要", "状态"])
        self._step_tree.setColumnWidth(0, 145)
        self._step_tree.setColumnWidth(1, 130)
        self._step_tree.setColumnWidth(2, 48)
        self._step_tree.setAlternatingRowColors(True)
        self._step_tree.currentItemChanged.connect(self._on_tree_selection_changed)
        layout.addWidget(self._step_tree, 1)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        for label, cb in [
            ("↑ 上移", lambda: self._move_selected_step(-1)),
            ("↓ 下移", lambda: self._move_selected_step(1)),
            ("加子步", self._add_child_step_dialog),
            ("复制", self._duplicate_selected_step),
            ("删除", self._delete_selected_step),
        ]:
            b = QPushButton(label)
            b.clicked.connect(cb)
            ctrl.addWidget(b)
        layout.addLayout(ctrl)

        return tab

    def _build_center_screen_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        bar.setSpacing(4)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_buttons: dict[str, QPushButton] = {}

        modes = [
            ("browse", "实时点击", "直接点击预览画面操作设备"),
            ("crop_template", "框选模板", "在画面上拖拽框选区域保存为模板图"),
            ("pick_point", "取坐标", "点击画面拾取 (X, Y) 坐标"),
            ("pick_roi", "划定ROI", "在画面上拖拽框选识别区域"),
            ("pick_color", "多点取色", "依次点击基准点与偏移点生成多点找色"),
            ("inspect_ui", "ADB控件", "加载 Android 控件树并在画面上可视化拾取"),
        ]
        self._pro_screen_buttons: list[QPushButton] = []
        for mode_id, title, tip in modes:
            btn = QPushButton(title)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _, m=mode_id: self._set_canvas_mode(m))
            self._mode_group.addButton(btn)
            self._mode_buttons[mode_id] = btn
            bar.addWidget(btn)
            if mode_id != "browse":
                self._pro_screen_buttons.append(btn)
        self._mode_buttons["browse"].setChecked(True)

        bar.addStretch(1)

        btn_ocr_all = QPushButton("全屏 OCR")
        btn_ocr_all.clicked.connect(self._run_fullscreen_ocr_preview)
        bar.addWidget(btn_ocr_all)
        self._pro_screen_buttons.append(btn_ocr_all)

        btn_cap = QPushButton("刷新画面")
        btn_cap.clicked.connect(self._refresh_screen_once)
        bar.addWidget(btn_cap)

        self._auto_refresh_cb = QCheckBox("自动刷新")
        self._auto_refresh_cb.toggled.connect(self._on_auto_refresh_toggled)
        self._auto_refresh_cb.setChecked(True)
        bar.addWidget(self._auto_refresh_cb)
        layout.addLayout(bar)

        # Guided crop banner (shown prominently during 1-click guided cropping / teach-a-button)
        self._guide_banner = QFrame()
        self._guide_banner.setStyleSheet(
            "QFrame { background-color: #2563EB; border: 1px solid #1D4ED8; border-radius: 6px; }"
        )
        gb_lay = QHBoxLayout(self._guide_banner)
        gb_lay.setContentsMargins(10, 6, 10, 6)
        self._guide_banner_lbl = QLabel("")
        self._guide_banner_lbl.setWordWrap(True)
        self._guide_banner_lbl.setStyleSheet("color: #FFFFFF; font-weight: 700; font-size: 13px; border: none; background: transparent;")
        btn_cancel_guide = QPushButton("取消框选")
        btn_cancel_guide.clicked.connect(self._cancel_guided_crop)
        gb_lay.addWidget(self._guide_banner_lbl, 1)
        gb_lay.addWidget(btn_cancel_guide)
        self._guide_banner.setVisible(False)
        layout.addWidget(self._guide_banner)

        self._canvas = ScreenCanvas()
        self._canvas.live_tap_requested.connect(self._on_canvas_live_tap)
        self._canvas.record_tap_requested.connect(self._on_canvas_record_tap)
        self._canvas.record_swipe_requested.connect(self._on_canvas_record_swipe)
        self._canvas.cursor_moved.connect(self._on_canvas_cursor_moved)
        self._canvas.point_picked.connect(self._on_canvas_point_picked)
        self._canvas.roi_picked.connect(self._on_canvas_roi_picked)
        self._canvas.template_cropped.connect(self._on_canvas_template_cropped)
        self._canvas.color_picked.connect(self._on_canvas_color_picked)
        self._canvas.ui_element_picked.connect(self._on_canvas_ui_picked)
        layout.addWidget(self._canvas, 1)

        info_row = QHBoxLayout()
        self._coord_lbl = QLabel("坐标: (-, -)")
        self._color_swatch = QLabel("  ")
        self._color_swatch.setFixedSize(18, 18)
        self._color_swatch.setStyleSheet("background: #000000; border: 1px solid #64748B; border-radius: 3px;")
        self._color_lbl = QLabel("#000000")
        self._res_lbl = QLabel("分辨率: -")
        self._mode_hint_lbl = QLabel("当前模式: 实时点击（点击屏幕即可控制设备）")
        self._mode_hint_lbl.setStyleSheet("color: #1D4ED8; font-weight: 600;")

        info_row.addWidget(self._coord_lbl)
        info_row.addSpacing(10)
        info_row.addWidget(self._color_swatch)
        info_row.addWidget(self._color_lbl)
        info_row.addSpacing(12)
        info_row.addWidget(self._res_lbl)
        info_row.addStretch(1)
        info_row.addWidget(self._mode_hint_lbl)
        layout.addLayout(info_row)

        return panel

    def _build_right_inspector_stack(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)

        self._right_stack = QStackedWidget()

        self._scene_editor = SceneRuleEditorWidget(self.base_dir)
        self._scene_editor.rule_changed.connect(self._on_scene_rule_edited)
        self._scene_editor.request_canvas_mode.connect(self._set_canvas_mode)
        self._scene_editor.request_test_rule.connect(self._test_scene_rule)
        self._scene_editor.request_identify_all.connect(self._identify_current_scene)

        self._step_editor = StepEditorWidget(self.base_dir)
        self._step_editor.step_changed.connect(self._on_step_edited)
        self._step_editor.request_canvas_mode.connect(self._set_canvas_mode)
        self._step_editor.request_test_step.connect(self._test_selected_step)
        self._step_editor.request_run_single_step.connect(self._run_single_step)

        self._right_stack.addWidget(self._scene_editor)
        self._right_stack.addWidget(self._step_editor)
        layout.addWidget(self._right_stack)
        return panel

    def _build_bottom_log_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        top = QHBoxLayout()
        lbl = QLabel("运行日志")
        lbl.setObjectName("sectionTitle")
        top.addWidget(lbl)
        top.addStretch(1)

        btn_clear = QPushButton("清空日志")
        btn_clear.clicked.connect(lambda: self._log_view.clear())
        top.addWidget(btn_clear)

        btn_export = QPushButton("导出日志")
        btn_export.clicked.connect(self._export_logs)
        top.addWidget(btn_export)
        layout.addLayout(top)

        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.document().setMaximumBlockCount(1000)
        self._log_view.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 12px;")
        layout.addWidget(self._log_view, 1)
        return panel

    def _build_status_bar(self) -> None:
        self._status_lbl = QLabel("就绪")
        self.statusBar().addWidget(self._status_lbl)

    def _on_mode_tab_changed(self, index: int) -> None:
        self._right_stack.setCurrentIndex(index)
        self._btn_run.setText("▶ 启动挂机" if index == self.TAB_SCENE else "▶ 运行流程")

    # =========================================================================
    # Simple Mode (3-Step Guided Wizard) Handlers
    # =========================================================================

    def _apply_ui_mode(self, simple: bool) -> None:
        self._is_simple_ui = simple
        self._act_simple_title.setVisible(simple)
        for act in self._pro_toolbar_actions:
            act.setVisible(not simple)
        for btn in self._pro_screen_buttons:
            btn.setVisible(not simple)

        if simple:
            self._left_tabs.setCurrentIndex(self.TAB_SCENE)
            self._left_stack.setCurrentIndex(0)
            self._right_panel_container.setVisible(False)
            self._btn_mode_switch.setText("切换到专业模式")
            self._h_split.setSizes([410, 1020, 0])
            self._simple_panel.refresh_template_statuses()
        else:
            self._left_stack.setCurrentIndex(1)
            self._right_panel_container.setVisible(True)
            self._btn_mode_switch.setText("返回极简模式")
            self._h_split.setSizes([380, 700, 390])

    def _quick_connect_mumu(self) -> None:
        """One-click: scan MuMu emulator, connect via ADB, load MuMu starter profile, and show live screen."""
        self._refresh_device_list(scan_emulators=True)
        first_adb = next((i for i, d in enumerate(self._devices) if d.driver_type == "adb"), -1)
        if first_adb < 0:
            self._simple_panel.set_live_hint(
                "未自动检测到 MuMu，请确认 MuMu 已启动并开启 ADB 调试，或点上方【手动填端口 / 选 adb】。",
                color="#B45309",
            )
            return

        self._device_combo.setCurrentIndex(first_adb)
        self._connect_selected_device()
        mumu_tpl = self.base_dir / "workflows" / "slg_mumu_starter.scene.json"
        if mumu_tpl.is_file() and (self._scene_path is None or self._scene_path.name.startswith("demo_")):
            self._load_scene_file(mumu_tpl)
        self._simple_panel.refresh_template_statuses()
        self._simple_panel.set_live_hint(
            "MuMu 已连接！勾选第 2 步任务后直接点绿色按钮即可全自动循环（无需手动截图）。",
            color="#047857",
        )

    def _quick_connect_demo(self) -> None:
        """One-click: connect built-in SLG full simulator & demo profile for quick preview."""
        demo_idx = next((i for i, d in enumerate(self._devices) if d.driver_type == "mock_slg_full"), 0)
        self._device_combo.setCurrentIndex(demo_idx)
        self._connect_selected_device()
        demo_wf = self.base_dir / "workflows" / "demo_slg_full.scene.json"
        if demo_wf.is_file():
            self._load_scene_file(demo_wf)
        self._simple_panel.set_live_hint(
            "已切到内置演示模拟器！点绿色按钮可测试任务调度，或切到【专业模式】体验完整演示。",
            color="#1D4ED8",
        )

    def _start_guided_crop(self, slot_id: str, rel_path: str, prompt_text: str) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.information(self, "请先连接模拟器", "请先点击【一键连接 MuMu 模拟器】，画面出现后再框选图标。")
            return
        self._refresh_screen_once()
        self._pending_guided_slot = (slot_id, rel_path)
        self._pending_teach_button = False
        self._guide_banner_lbl.setText(f"👉 {prompt_text}")
        self._guide_banner.setVisible(True)
        self._set_canvas_mode("crop_template")

    def _start_teach_button(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.information(self, "请先连接模拟器", "请先连接模拟器，再框选你想让软件点击的按钮。")
            return
        self._refresh_screen_once()
        self._pending_guided_slot = None
        self._pending_teach_button = True
        self._guide_banner_lbl.setText(
            "👉 请在下方游戏画面上，按住鼠标左键把【想让软件点击的按钮】框出来并松手，软件会立刻学会！"
        )
        self._guide_banner.setVisible(True)
        self._set_canvas_mode("crop_template")

    def _start_pick_upgrade_building(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.information(self, "请先连接模拟器", "请先点击【一键连接 MuMu 模拟器】，主城画面出现后再点选目标建筑。")
            return
        self._refresh_screen_once()
        self._pending_guided_slot = None
        self._pending_teach_button = False
        self._pending_pick_academy = False
        self._pending_pick_upgrade_building = True
        self._guide_banner_lbl.setText(
            "🎯 请先确保主城处于默认居中视角，然后在下方画面点击一座想升级的建筑（第1座建议点市政厅，可重复添加学院/城墙/兵营等）！"
        )
        self._guide_banner.setVisible(True)
        self._set_canvas_mode("pick_point")

    def _start_pick_academy(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.information(self, "请先连接模拟器", "请先点击【一键连接 MuMu 模拟器】，主城画面出现后再点选学院。")
            return
        self._refresh_screen_once()
        self._pending_guided_slot = None
        self._pending_teach_button = False
        self._pending_pick_upgrade_building = False
        self._pending_pick_academy = True
        self._guide_banner_lbl.setText(
            "🧪 请在主城默认居中视角下，直接点击你的【学院】，软件会记住坐标并自动勾选【自动升级科技】！"
        )
        self._guide_banner.setVisible(True)
        self._set_canvas_mode("pick_point")

    def _cancel_guided_crop(self) -> None:
        self._pending_guided_slot = None
        self._pending_teach_button = False
        self._pending_pick_upgrade_building = False
        self._pending_pick_academy = False
        self._guide_banner.setVisible(False)
        self._set_canvas_mode("browse")

    def _on_simple_start_stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_execution()
        else:
            self._left_tabs.setCurrentIndex(self.TAB_SCENE)
            self._start_active_mode()

    def _on_simple_start_stop_rok(self, config: Optional[RoKConfig]) -> None:
        if config is None or (self._worker is not None and self._worker.isRunning()):
            self._stop_execution()
            return
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接模拟器", "请先点击第 1 步【一键连接 MuMu 模拟器】。")
            return
        has_task = any(
            [
                config.enable_tutorial,
                config.enable_gather,
                config.enable_barbarians,
                config.enable_upgrade,
                config.enable_quests,
                config.enable_alliance_help,
            ]
        )
        if not has_task:
            QMessageBox.information(self, "未勾选任务", "请先在第 2 步至少勾选一项要运行的自动任务。")
            return
        self._launch_rok_worker(config)

    # =========================================================================
    # Demonstration Recording ("手动做一遍，软件直接学会")
    # =========================================================================

    def _toggle_demonstration_recording(self) -> None:
        if self._is_recording:
            self._finish_demonstration_recording()
        else:
            self._start_demonstration_recording()

    def _start_demonstration_recording(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.information(self, "请先连接模拟器", "请先点击【一键连接 MuMu 模拟器】，画面出现后再开始示范录制。")
            return
        if self._worker is not None and self._worker.isRunning():
            self._stop_execution()

        self._is_recording = True
        self._pending_guided_slot = None
        self._pending_teach_button = False
        self._recorder.reset()
        self._refresh_screen_once()
        self._auto_refresh_cb.setChecked(True)

        self._guide_banner.setStyleSheet(
            "QFrame { background-color: #DC2626; border: 1px solid #B91C1C; border-radius: 6px; }"
        )
        self._guide_banner_lbl.setText(
            "🔴 示范录制进行中 — 请直接在下方游戏画面上操作（点击或滑动），做完后点左侧绿色【结束录制并保存】！"
        )
        self._guide_banner.setVisible(True)
        self._set_canvas_mode("record")
        self._simple_panel.set_recording_state(True, step_count=0)
        self._simple_panel.update_recorded_steps([])
        self._simple_panel.set_live_hint("正在示范录制：你在右边点每一步，软件会自动学习文字或图标。", color="#B91C1C")
        self._append_log("INFO", "开始示范录制：请在右侧画面上完整演示一遍操作流程。")

    def _on_canvas_record_tap(self, x: int, y: int) -> None:
        if not self._is_recording or self._driver is None or not self._driver.is_connected:
            return
        frame = self._canvas.current_frame()
        if frame is None:
            frame = self._driver.screenshot()
        # Learn from the screen BEFORE the click changes it!
        rec = self._recorder.record_tap(frame, x, y)
        try:
            self._driver.tap(x, y)
        except Exception as exc:
            self._append_log("ERROR", f"发送点击失败: {exc}")

        if rec.highlight_rect is not None:
            self._canvas.set_matches(
                [MatchResult(found=True, rect=rec.highlight_rect, confidence=1.0, label=rec.summary)]
            )
        self._simple_panel.update_recorded_steps([a.summary for a in self._recorder.actions])
        self._append_log("SUCCESS", f"[示范录制 第{len(self._recorder.actions)}步] {rec.summary}")
        QTimer.singleShot(550, self._refresh_screen_once)

    def _on_canvas_record_swipe(self, x1: int, y1: int, x2: int, y2: int) -> None:
        if not self._is_recording or self._driver is None or not self._driver.is_connected:
            return
        frame = self._canvas.current_frame()
        if frame is None:
            frame = self._driver.screenshot()
        rec = self._recorder.record_swipe(frame, x1, y1, x2, y2, duration_ms=350)
        try:
            self._driver.swipe(x1, y1, x2, y2, duration_ms=350)
        except Exception as exc:
            self._append_log("ERROR", f"发送滑动失败: {exc}")

        self._simple_panel.update_recorded_steps([a.summary for a in self._recorder.actions])
        self._append_log("SUCCESS", f"[示范录制 第{len(self._recorder.actions)}步] {rec.summary}")
        QTimer.singleShot(600, self._refresh_screen_once)

    def _undo_recorded_step(self) -> None:
        if not self._is_recording:
            return
        removed = self._recorder.undo_last()
        if removed is not None:
            self._simple_panel.update_recorded_steps([a.summary for a in self._recorder.actions])
            self._append_log("WARN", f"已撤销示范步骤: {removed.summary}")

    def _stop_recording_ui(self) -> None:
        self._is_recording = False
        self._guide_banner.setVisible(False)
        self._guide_banner.setStyleSheet(
            "QFrame { background-color: #2563EB; border: 1px solid #1D4ED8; border-radius: 6px; }"
        )
        self._set_canvas_mode("browse")
        self._simple_panel.set_recording_state(False)

    def _cancel_demonstration_recording(self) -> None:
        self._recorder.reset()
        self._stop_recording_ui()
        self._simple_panel.set_live_hint("已取消示范录制。", color="#475569")
        self._append_log("WARN", "已取消本次示范录制。")

    def _finish_demonstration_recording(self) -> None:
        if not self._recorder.actions:
            self._cancel_demonstration_recording()
            QMessageBox.information(self, "未记录任何操作", "尚未在右侧画面点击任何操作，已退出录制。")
            return

        default_name = f"示范任务_{time.strftime('%H%M')}"
        name, ok = QInputDialog.getText(
            self,
            "保存示范录制任务",
            f"本次共学到 {len(self._recorder.actions)} 个视觉步骤，请给它起个名字（例如：打野蛮人 / 采集农田）：",
            text=default_name,
        )
        self._stop_recording_ui()
        if not ok or not name.strip():
            self._append_log("WARN", "未保存示范录制任务。")
            return

        safe_name = "".join(c for c in name.strip() if c.isalnum() or c in ("_", "-", " ")) or default_name
        wf = self._recorder.build_workflow(name=name.strip(), loop_count=1)
        out_path = self.base_dir / "workflows" / "recorded" / f"{safe_name}.json"
        wf.save_json(out_path)

        # Also sync into Pro Workflow tab for optional fine-tuning
        self._workflow = wf
        self._workflow_path = out_path
        self._rebuild_step_tree()

        self._simple_panel.refresh_recorded_tasks(select_path=str(out_path))
        self._simple_panel.set_live_hint(
            f"✓ 已学会【{name.strip()}】（共 {len(self._recorder.actions)} 步）！点击左侧【▶ 回放录制】即可自动循环运行！",
            color="#047857",
        )
        self._append_log("SUCCESS", f"示范录制已保存: {out_path.name}（共 {len(self._recorder.actions)} 步）")

    def _run_recorded_task(self, file_path: str, loop_count: int) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先点击【一键连接 MuMu 模拟器】。")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        p = Path(file_path)
        if not p.is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到录制文件: {file_path}")
            return

        raw_wf = Workflow.load_json(p)
        # Apply user-selected loop count cleanly without mutating the saved file
        run_wf = Workflow(name=raw_wf.name, description=raw_wf.description)
        base_steps = raw_wf.steps
        if len(base_steps) == 1 and base_steps[0].type == "loop":
            base_steps = base_steps[0].children
        if loop_count != 1:
            loop_step = create_default_step(
                "loop",
                name="无限循环回放" if loop_count <= 0 else f"循环回放 {loop_count} 次",
                iterations=int(loop_count),
            )
            loop_step.children = base_steps
            run_wf.steps = [loop_step]
        else:
            run_wf.steps = base_steps

        self._workflow = run_wf
        self._rebuild_step_tree()
        self._simple_panel.set_live_hint(
            f"正在回放录制任务【{raw_wf.name}】（{'无限循环' if loop_count <= 0 else f'{loop_count} 次'}）...",
            color="#047857",
        )
        self._launch_workflow_worker(workflow=run_wf)

    def _delete_recorded_task(self, file_path: str) -> None:
        p = Path(file_path)
        if p.is_file():
            p.unlink(missing_ok=True)
            self._simple_panel.refresh_recorded_tasks()
            self._append_log("INFO", f"已删除录制任务: {p.name}")

    # =========================================================================
    # Device Management
    # =========================================================================

    def _refresh_device_list(self, scan_emulators: bool = False) -> None:
        self._device_combo.clear()
        devices: list[DeviceInfo] = [
            DeviceInfo(
                device_id="mock:slg-full",
                name="内置 SLG 全流程模拟器 (过教程/建筑升级/野外采集)",
                driver_type="mock_slg_full",
            ),
            DeviceInfo(
                device_id="mock:slg-sim",
                name="内置 SLG 日常模拟器 (收菜/清红点/刷野/弹窗)",
                driver_type="mock_slg",
            ),
            DeviceInfo(
                device_id="mock:game-sim",
                name="内置 RPG 演示模拟器 (签到/副本)",
                driver_type="mock",
            ),
        ]

        scanner = EmulatorScanner(adb_path=self._custom_adb_path)
        if scan_emulators:
            self._append_log("INFO", f"正在使用 ADB 路径扫描模拟器: {scanner.adb_path}")
            found_emus = scanner.scan_and_connect_emulators()
            if found_emus:
                self._append_log("SUCCESS", f"自动发现并连接模拟器: {', '.join(found_emus)}")
            elif scanner.last_error:
                self._append_log("WARN", scanner.last_error)
            else:
                self._append_log("WARN", "未检测到常见本地模拟器端口，请确认 MuMu 已启动并开启 ADB 调试，或点【手动连ADB】输入端口。")
        adb_devices = scanner.list_devices(auto_scan_emulators=False)
        if scanner.last_error and not scan_emulators:
            self._append_log("WARN", scanner.last_error)
        devices.extend(adb_devices)
        devices.extend(PCWindowDriver.list_windows())

        self._devices = devices
        first_adb_idx = -1
        for i, dev in enumerate(devices):
            self._device_combo.addItem(dev.display_name, dev)
            if dev.driver_type == "adb" and first_adb_idx == -1:
                first_adb_idx = i

        if scan_emulators and first_adb_idx >= 0:
            self._device_combo.setCurrentIndex(first_adb_idx)
        self._append_log("INFO", f"设备列表已刷新，共 {len(devices)} 个目标（ADB 在线 {len(adb_devices)} 台，ADB={scanner.adb_path}）。")

    def _manual_connect_adb_dialog(self) -> None:
        scanner = EmulatorScanner(adb_path=self._custom_adb_path)
        # If adb binary isn't found on disk or PATH, let user browse to MuMu's adb.exe first
        import os as _os
        import shutil as _shutil

        adb_exists = _os.path.isfile(scanner.adb_path) or (_shutil.which(scanner.adb_path) is not None)
        if not adb_exists:
            ans = QMessageBox.question(
                self,
                "未自动找到 adb.exe",
                "当前未在系统 PATH 或常见目录中找到 adb.exe。\n"
                "是否手动选择 MuMu 模拟器安装目录下的 shell\\adb.exe（或 nx_main\\adb.exe）？",
            )
            if ans == QMessageBox.StandardButton.Yes:
                picked, _ = QFileDialog.getOpenFileName(
                    self, "选择 adb.exe", "C:\\", "ADB Executable (adb.exe nox_adb.exe HD-Adb.exe *.exe)"
                )
                if picked:
                    self._custom_adb_path = picked
                    scanner = EmulatorScanner(adb_path=self._custom_adb_path)

        addr, ok = QInputDialog.getText(
            self,
            "手动连接 ADB 模拟器",
            f"当前 ADB: {scanner.adb_path}\n请输入模拟器 ADB 端口或地址（MuMu 12 默认 16384，可在 MuMu【问题诊断】里查看实际端口）：",
            text="127.0.0.1:16384",
        )
        if not ok or not addr.strip():
            return
        success, msg = scanner.connect_address(addr.strip())
        if success:
            self._append_log("SUCCESS", f"手动 ADB 连接成功: {msg}")
            self._refresh_device_list(scan_emulators=False)
            for i, dev in enumerate(self._devices):
                if dev.driver_type == "adb":
                    self._device_combo.setCurrentIndex(i)
                    break
        else:
            self._append_log("ERROR", f"手动 ADB 连接失败: {msg}")
            QMessageBox.warning(self, "ADB 连接失败", msg)

    def _toggle_connect(self) -> None:
        if self._driver is not None and self._driver.is_connected:
            self._disconnect_device()
        else:
            self._connect_selected_device()

    def _connect_selected_device(self) -> None:
        idx = self._device_combo.currentIndex()
        if idx < 0 or idx >= len(self._devices):
            return
        info = self._devices[idx]
        self._disconnect_device()
        try:
            if info.driver_type == "mock_slg_full":
                driver: DeviceDriver = MockSLGFullDriver(info)
            elif info.driver_type == "mock_slg":
                driver = MockSLGDriver(info)
            elif info.driver_type == "mock":
                driver = MockDriver(info)
            elif info.driver_type == "adb":
                driver = ADBDriver(info)
            elif info.driver_type == "pc":
                driver = PCWindowDriver(info)
            else:
                raise ValueError(f"不支持的驱动类型: {info.driver_type}")

            driver.connect()
            self._driver = driver
            self._btn_connect.setText("断开设备")
            self._status_lbl.setText(f"已连接: {info.display_name}")
            self._simple_panel.set_connection_state(True, info.display_name)
            self._append_log("SUCCESS", f"成功连接设备: {info.display_name}")

            # Automatically switch from mock-demo profile to real MuMu starter profile on ADB connect
            if info.driver_type == "adb" and self._scene_path and self._scene_path.name.startswith("demo_"):
                mumu_tpl = self.base_dir / "workflows" / "slg_mumu_starter.scene.json"
                if mumu_tpl.is_file():
                    self._load_scene_file(mumu_tpl)
                    self._append_log(
                        "INFO",
                        "检测到已连接真实模拟器，已自动切换为 MuMu 专用方案【slg_mumu_starter.scene.json】（已关闭按返回键兜底）。",
                    )

            self._auto_refresh_cb.setChecked(True)
            self._refresh_screen_once()
        except Exception as exc:
            self._append_log("ERROR", f"连接设备失败: {exc}")
            QMessageBox.warning(self, "连接失败", str(exc))

    def _disconnect_device(self) -> None:
        self._refresh_timer.stop()
        self._auto_refresh_cb.setChecked(False)
        self._consecutive_refresh_failures = 0
        if self._driver is not None:
            try:
                self._driver.disconnect()
            except Exception:
                pass
            self._driver = None
        self._btn_connect.setText("连接设备")
        self._status_lbl.setText("未连接设备")
        self._simple_panel.set_connection_state(False)

    def _refresh_screen_once(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            return
        try:
            frame = self._driver.screenshot()
            self._consecutive_refresh_failures = 0
            h, w = frame.shape[:2]
            self._res_lbl.setText(f"分辨率: {w}x{h}")
            self._canvas.set_frame(frame)
        except Exception as exc:
            self._consecutive_refresh_failures += 1
            max_f = self._max_refresh_failures
            self._append_log(
                "ERROR",
                f"截屏失败 ({self._consecutive_refresh_failures}/{max_f}): {exc}",
            )
            if self._consecutive_refresh_failures >= max_f:
                self._append_log(
                    "WARN",
                    f"连续 {self._consecutive_refresh_failures} 次 ADB 截屏失败（模拟器可能已关闭），已自动停止刷新并断开连接以节约系统资源。",
                )
                self._disconnect_device()

    def _on_auto_refresh_toggled(self, checked: bool) -> None:
        if checked:
            self._refresh_timer.start()
        else:
            self._refresh_timer.stop()

    def _on_auto_refresh_tick(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._refresh_screen_once()

    # =========================================================================
    # Canvas Interaction Modes (routed to active editor)
    # =========================================================================

    def _set_canvas_mode(self, mode: str) -> None:
        if mode in self._mode_buttons:
            self._mode_buttons[mode].setChecked(True)
        self._canvas.set_mode(mode)
        hints = {
            "browse": "实时点击（点击屏幕直接操作设备）",
            "crop_template": "框选模板（拖拽框选游戏按钮/图标保存为模板）",
            "pick_point": "取坐标（点击屏幕填入坐标）",
            "pick_roi": "划定 ROI（拖拽框选识别区域，提速防误判）",
            "pick_color": "多点取色（第1点为基准色，后续点击添加偏移点）",
            "inspect_ui": "ADB 控件检查（悬停查看，点击填充选择器）",
        }
        self._mode_hint_lbl.setText(f"当前模式: {hints.get(mode, mode)}")
        if mode == "inspect_ui":
            self._load_ui_tree_overlay()

    def _load_ui_tree_overlay(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            self._append_log("WARN", "请先连接设备再获取 ADB 控件树。")
            return
        try:
            elements = self._driver.dump_ui_elements()
            self._canvas.set_ui_elements(elements)
            self._refresh_screen_once()
            self._append_log("INFO", f"已加载控件树，共 {len(elements)} 个可视化节点。")
        except Exception as exc:
            self._append_log("ERROR", f"获取控件树失败: {exc}")

    def _on_canvas_cursor_moved(self, x: int, y: int, hex_col: str) -> None:
        self._coord_lbl.setText(f"坐标: ({x}, {y})")
        self._color_lbl.setText(hex_col)
        self._color_swatch.setStyleSheet(
            f"background-color: {hex_col}; border: 1px solid #94A3B8; border-radius: 3px;"
        )

    def _on_canvas_live_tap(self, x: int, y: int) -> None:
        if self._driver is None or not self._driver.is_connected:
            return
        try:
            self._driver.tap(x, y)
            self._append_log("INFO", f"手动点击画面 ({x}, {y})")
            QTimer.singleShot(120, self._refresh_screen_once)
        except Exception as exc:
            self._append_log("ERROR", f"点击失败: {exc}")

    def _on_canvas_point_picked(self, x: int, y: int, hex_col: str) -> None:
        if self._pending_pick_upgrade_building:
            self._pending_pick_upgrade_building = False
            self._guide_banner.setVisible(False)
            frame = self._canvas.current_frame()
            if frame is not None and frame.shape[1] > 0 and frame.shape[0] > 0:
                h, w = frame.shape[:2]
                ref_x = int(round(x * 1280.0 / float(w)))
                ref_y = int(round(y * 720.0 / float(h)))
            else:
                h, w = 720, 1280
                ref_x, ref_y = x, y
            slot_num, updated = self._simple_panel.add_upgrade_building_pos((ref_x, ref_y))
            all_positions = self._simple_panel.upgrade_building_positions()
            highlights: list[MatchResult] = []
            for i, (bx, by) in enumerate(all_positions):
                px = int(round(bx * w / 1280.0))
                py = int(round(by * h / 720.0))
                highlights.append(
                    MatchResult(
                        found=True,
                        rect=Rect(max(0, px - 32), max(0, py - 32), 64, 64),
                        confidence=1.0,
                        label=f"#{i + 1}{'主城' if i == 0 else ''}",
                    )
                )
            self._canvas.set_matches(highlights)
            action_word = "更新" if updated else "添加"
            total = len(all_positions)
            self._simple_panel.set_live_hint(
                f"✓ 已{action_word}升级建筑 #{slot_num} ({ref_x}, {ref_y})，当前共 {total} 座；可继续点【+ 添加升级建筑】添加学院/城墙/兵营等。",
                color="#047857",
            )
            self._append_log(
                "SUCCESS",
                f"已{action_word}目标升级建筑 #{slot_num}: ({ref_x}, {ref_y})（1280x720 基准，当前共 {total} 座）。",
            )
            self._set_canvas_mode("browse")
            return

        if self._pending_pick_academy:
            self._pending_pick_academy = False
            self._guide_banner.setVisible(False)
            frame = self._canvas.current_frame()
            if frame is not None and frame.shape[1] > 0 and frame.shape[0] > 0:
                h, w = frame.shape[:2]
                ref_x = int(round(x * 1280.0 / float(w)))
                ref_y = int(round(y * 720.0 / float(h)))
            else:
                ref_x, ref_y = x, y
            self._simple_panel.set_tech_academy_pos((ref_x, ref_y), persist=True, auto_enable=True)
            self._canvas.set_matches(
                [MatchResult(found=True, rect=Rect(max(0, x - 34), max(0, y - 34), 68, 68), confidence=1.0, label="学院 ✓")]
            )
            self._simple_panel.set_live_hint(
                f"✓ 已指定学院 ({ref_x}, {ref_y}) 并自动勾选【自动升级科技】！",
                color="#047857",
            )
            self._append_log("SUCCESS", f"已指定并保存学院坐标: ({ref_x}, {ref_y})（1280x720 基准）。")
            self._set_canvas_mode("browse")
            return

        if not self._is_scene_mode():
            self._step_editor.apply_picked_point(x, y)
        self._append_log("INFO", f"已拾取坐标 ({x}, {y}) 颜色 {hex_col}")
        self._set_canvas_mode("browse")

    def _on_canvas_roi_picked(self, rect: Rect) -> None:
        if self._is_scene_mode():
            self._scene_editor.apply_picked_roi(rect)
        else:
            self._step_editor.apply_picked_roi(rect)
        self._append_log("INFO", f"已设定 ROI 区域: {rect.to_list()}")
        self._set_canvas_mode("browse")

    def _on_canvas_template_cropped(self, crop_bgr: np.ndarray, rect: Rect) -> None:
        # 1. Guided slot crop in Simple Mode (zero dialog, auto-save, instant green verify!)
        if self._pending_guided_slot is not None:
            _slot_id, rel_path_str = self._pending_guided_slot
            self._pending_guided_slot = None
            self._guide_banner.setVisible(False)
            save_image_unicode(self.base_dir / rel_path_str, crop_bgr)
            self._simple_panel.refresh_template_statuses()
            self._rebuild_scene_tree()
            # Highlight the cropped area on screen immediately as confirmation
            self._canvas.set_matches([MatchResult(found=True, rect=rect, confidence=1.0, label="已学会!")])
            self._simple_panel.set_live_hint("✓ 图标已自动保存并识别就绪！可以直接点下方绿色按钮启动挂机。", color="#047857")
            self._append_log("SUCCESS", f"引导框选完成，已自动保存模板: {rel_path_str} ({rect.w}x{rect.h})")
            self._set_canvas_mode("browse")
            return

        # 2. Teach-a-button ("哪儿卡住框哪儿"): auto-create rule + save template + save profile!
        if self._pending_teach_button:
            self._pending_teach_button = False
            self._guide_banner.setVisible(False)
            ts = int(time.time())
            rel_path = Path("assets") / "templates" / f"custom_btn_{ts}.png"
            save_image_unicode(self.base_dir / rel_path, crop_bgr)
            custom_count = len([r for r in self._scene_profile.rules if r.id.startswith("custom_taught_")]) + 1
            new_rule = SceneRule(
                id=f"custom_taught_{ts}",
                name=f"自定义按钮 #{custom_count}",
                priority=125,
                category="通用导航",
                action_mode="click_matched",
                cooldown_sec=2.0,
                delay_after_sec=0.8,
                conditions=[
                    FeatureCondition.create(
                        "image",
                        template_path=rel_path.as_posix(),
                        threshold=0.82,
                        multi_scale=True,
                    )
                ],
            )
            self._scene_profile.rules.append(new_rule)
            if self._scene_path is not None:
                self._scene_profile.save_json(self._scene_path)
            self._rebuild_scene_tree(select_rule_id=new_rule.id)
            self._canvas.set_matches([MatchResult(found=True, rect=rect, confidence=1.0, label=new_rule.name)])
            self._simple_panel.set_live_hint(
                f"✓ 已学会【{new_rule.name}】并自动保存！以后看到这个按钮就会自动点击。",
                color="#047857",
            )
            self._append_log("SUCCESS", f"已学会新按钮并保存规则: {new_rule.name} ({rel_path.as_posix()})")
            self._set_canvas_mode("browse")
            return

        # 3. Standard Pro Mode crop
        default_name = f"tpl_{int(time.time())}"
        name, ok = QInputDialog.getText(
            self,
            "保存模板截图",
            f"已裁切区域 {rect.w}x{rect.h}，请输入模板文件名（无需后缀）：",
            text=default_name,
        )
        if not ok or not name.strip():
            self._set_canvas_mode("browse")
            return
        safe_name = "".join(c for c in name.strip() if c.isalnum() or c in ("_", "-", "."))
        if not safe_name.lower().endswith(".png"):
            safe_name += ".png"

        rel_path = Path("assets") / "templates" / safe_name
        save_image_unicode(self.base_dir / rel_path, crop_bgr)
        if self._is_scene_mode():
            self._scene_editor.apply_cropped_template(rel_path.as_posix())
        else:
            self._step_editor.apply_cropped_template(rel_path.as_posix())
        self._simple_panel.refresh_template_statuses()
        self._append_log("SUCCESS", f"模板已保存到 {rel_path.as_posix()} ({rect.w}x{rect.h})")
        self._set_canvas_mode("browse")

    def _on_canvas_color_picked(self, x: int, y: int, hex_col: str) -> None:
        if self._is_scene_mode():
            self._scene_editor.apply_picked_color(x, y, hex_col)
        else:
            self._step_editor.apply_picked_color(x, y, hex_col)
        self._append_log("INFO", f"多点取色已记录: ({x}, {y}) = {hex_col}")

    def _on_canvas_ui_picked(self, elem: UIElement) -> None:
        if self._is_scene_mode():
            self._scene_editor.apply_picked_ui_element(elem)
        else:
            self._step_editor.apply_picked_ui_element(elem)
        self._append_log("SUCCESS", f"已拾取控件: {elem.display_label} | id={elem.resource_id}")
        self._set_canvas_mode("browse")

    def _run_fullscreen_ocr_preview(self) -> None:
        frame = self._canvas.current_frame()
        if frame is None:
            self._append_log("WARN", "当前无画面可识别。")
            return
        try:
            results = get_ocr_engine().recognize(frame, min_confidence=0.4)
            self._canvas.set_matches(results)
            texts = [f'"{r.text}"({r.confidence:.2f})' for r in results]
            self._append_log("SUCCESS", f"全屏 OCR 识别到 {len(results)} 处文字: " + ", ".join(texts[:12]))
        except Exception as exc:
            self._append_log("ERROR", f"OCR 识别失败: {exc}")

    # =========================================================================
    # Scene State Machine Management
    # =========================================================================

    def _rule_has_missing_template(self, rule: SceneRule) -> bool:
        for cond in rule.conditions:
            if cond.type == "image":
                raw = str(cond.params.get("template_path", "")).strip()
                if not raw:
                    return True
                p = Path(raw)
                if not p.is_absolute():
                    p = self.base_dir / p
                if not p.is_file():
                    return True
        return False

    def _apply_world_target(self, target_id: str) -> None:
        """Configure search target tab and Attack vs Gather rules based on Simple Mode dropdown."""
        tab_queries = {
            "barbarian": ("野蛮人|Barbarian", "攻打野蛮人"),
            "food": ("农田|Cropland|Food", "采集农田（粮食）"),
            "wood": ("伐木|Logging|Wood", "采集伐木场（木材）"),
            "stone": ("采石|Stone", "采集采石场（石头）"),
            "gold": ("金矿|Gold", "采集金矿（金币）"),
            "resource_current": ("", "采集资源（按当前选中项）"),
        }
        query, label = tab_queries.get(target_id, ("", target_id))
        is_barb = target_id == "barbarian"

        for rule in self._scene_profile.rules:
            if rule.id == "mumu_search_select_target_tab":
                rule.enabled = bool(query)
                if query and rule.conditions:
                    rule.conditions[0].params["query"] = query
            elif rule.id in ("mumu_barbarian_attack_btn", "mumu_ap_empty_close"):
                rule.enabled = is_barb
            elif rule.id == "mumu_gather_tile_btn":
                rule.enabled = not is_barb

        self._rebuild_scene_tree()
        self._simple_panel.set_live_hint(f"已切换野外目标为：【{label}】。", color="#1D4ED8")
        self._append_log("INFO", f"已切换野外搜索目标为: {label}")

    def _toggle_scene_category(self, category: str, enabled: bool) -> None:
        changed = 0
        target_cats = {category}
        if category == "野外采集" and not enabled:
            target_cats.add("攻打野蛮人")
        for rule in self._scene_profile.rules:
            if rule.category in target_cats:
                rule.enabled = enabled
                changed += 1
        # Keep search target tab & attack/gather rules aligned if legacy selector exists
        world_cb = getattr(self._simple_panel, "_world_target_cb", None) if hasattr(self, "_simple_panel") else None
        if category == "野外采集" and enabled and world_cb is not None:
            cur_tgt = world_cb.currentData()
            if cur_tgt:
                self._apply_world_target(str(cur_tgt))
                return
        if changed:
            selected_rule = self._scene_editor.current_rule()
            self._rebuild_scene_tree(select_rule_id=selected_rule.id if selected_rule else None)
            self._append_log("INFO", f"已{'启用' if enabled else '禁用'}模块【{category}】（共 {changed} 条规则）。")

    def _rebuild_scene_tree(self, select_rule_id: Optional[str] = None) -> None:
        self._scene_tree.clear()
        self._rule_items.clear()

        self._scene_name_edit.blockSignals(True)
        self._scene_name_edit.setText(self._scene_profile.name)
        self._scene_name_edit.blockSignals(False)

        self._poll_spin.blockSignals(True)
        self._poll_spin.setValue(self._scene_profile.poll_interval_sec)
        self._poll_spin.blockSignals(False)

        fb_idx = self._fallback_cb.findData(self._scene_profile.idle_fallback_action)
        self._fallback_cb.blockSignals(True)
        self._fallback_cb.setCurrentIndex(max(0, fb_idx))
        self._fallback_cb.blockSignals(False)

        for rule in self._scene_profile.sorted_rules():
            missing_tpl = self._rule_has_missing_template(rule)
            if not rule.enabled:
                status_txt = "禁用"
            elif missing_tpl:
                status_txt = "待截图"
            else:
                status_txt = f"0/{rule.max_triggers}" if rule.max_triggers > 0 else "就绪"

            item = QTreeWidgetItem([f"P{rule.priority}", rule.name, rule.category, status_txt])
            item.setData(0, Qt.ItemDataRole.UserRole, rule)
            if not rule.enabled:
                for col in range(4):
                    item.setForeground(col, QColor("#64748B"))
            elif missing_tpl:
                item.setForeground(3, QColor("#F59E0B"))
            self._scene_tree.addTopLevelItem(item)
            self._rule_items[rule.id] = item

        # Sync module checkboxes with current profile rules
        cat_states: dict[str, bool] = {}
        for mod_name, cb in self._module_checks.items():
            mod_rules = [r for r in self._scene_profile.rules if r.category == mod_name]
            if mod_rules:
                is_on = any(r.enabled for r in mod_rules)
                cat_states[mod_name] = is_on
                cb.blockSignals(True)
                cb.setChecked(is_on)
                cb.blockSignals(False)
        self._simple_panel.sync_module_checkboxes(cat_states)
        self._simple_panel.set_taught_count(
            len([r for r in self._scene_profile.rules if r.id.startswith("custom_taught_")])
        )
        self._simple_panel.refresh_template_statuses()

        if select_rule_id and select_rule_id in self._rule_items:
            self._scene_tree.setCurrentItem(self._rule_items[select_rule_id])
        elif self._scene_tree.topLevelItemCount() > 0:
            self._scene_tree.setCurrentItem(self._scene_tree.topLevelItem(0))
        else:
            self._scene_editor.set_rule(None)

    def _add_scene_rule(
        self,
        name: str,
        category: str,
        priority: int,
        cond_type: str,
        action_mode: str,
    ) -> None:
        rule = SceneRule(
            name=name,
            category=category,
            priority=priority,
            action_mode=action_mode,
            conditions=[FeatureCondition.create(cond_type)],
        )
        self._scene_profile.rules.append(rule)
        self._rebuild_scene_tree(select_rule_id=rule.id)

    def _duplicate_selected_rule(self) -> None:
        item = self._scene_tree.currentItem()
        if item is None:
            return
        rule: SceneRule = item.data(0, Qt.ItemDataRole.UserRole)
        cloned = SceneRule.from_dict(copy.deepcopy(rule.to_dict()))
        cloned.id = SceneRule().id
        cloned.name = f"{rule.name} (副本)"
        self._scene_profile.rules.append(cloned)
        self._rebuild_scene_tree(select_rule_id=cloned.id)

    def _delete_selected_rule(self) -> None:
        item = self._scene_tree.currentItem()
        if item is None:
            return
        rule: SceneRule = item.data(0, Qt.ItemDataRole.UserRole)
        if rule in self._scene_profile.rules:
            self._scene_profile.rules.remove(rule)
        self._rebuild_scene_tree()

    def _on_scene_selection_changed(self, current: Optional[QTreeWidgetItem], _prev) -> None:
        if current is None:
            self._scene_editor.set_rule(None)
            return
        rule: SceneRule = current.data(0, Qt.ItemDataRole.UserRole)
        self._scene_editor.set_rule(rule)

    def _on_scene_rule_edited(self, rule: SceneRule) -> None:
        item = self._rule_items.get(rule.id)
        if item is not None:
            item.setText(0, f"P{rule.priority}")
            item.setText(1, rule.name)
            item.setText(2, rule.category)
            color = QColor("#0F172A") if rule.enabled else QColor("#64748B")
            for col in range(4):
                item.setForeground(col, color)

    def _test_scene_rule(self, rule: SceneRule) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先连接一个目标设备。")
            return
        try:
            engine = SceneEngine(self._driver, base_dir=self.base_dir)
            screen = self._driver.screenshot()
            ev = engine.evaluate_rule(rule, screen, ref_res=self._scene_profile.reference_resolution)
            self._canvas.set_frame(screen, ev.matches if ev.matched else [])
            self._append_log(
                "SUCCESS" if ev.matched else "WARN",
                f"[测试界面规则 · P{rule.priority} {rule.name}] {'命中!' if ev.matched else '未命中'} ({ev.detail})",
            )
        except Exception as exc:
            self._append_log("ERROR", f"测试界面规则异常: {exc}")

    def _identify_current_scene(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先连接一个目标设备。")
            return
        try:
            engine = SceneEngine(self._driver, base_dir=self.base_dir)
            screen, evals = engine.identify_current_scene(self._scene_profile)
            matched = [ev for ev in evals if ev.matched]
            if matched:
                winner = matched[0]
                self._canvas.set_frame(screen, winner.matches)
                if winner.rule.id in self._rule_items:
                    self._scene_tree.setCurrentItem(self._rule_items[winner.rule.id])
                names = ", ".join(f"P{m.rule.priority} {m.rule.name}" for m in matched)
                self._append_log("SUCCESS", f"[界面诊断] 命中 {len(matched)} 条规则，最高优先执行: 【{winner.rule.name}】（全部命中: {names}）")
            else:
                self._canvas.set_frame(screen, [])
                self._append_log("WARN", f"[界面诊断] 当前画面未匹配任何已启用的界面规则（共检测 {len(evals)} 条）。")
        except Exception as exc:
            self._append_log("ERROR", f"界面诊断异常: {exc}")

    # =========================================================================
    # Sequential Workflow Management
    # =========================================================================

    def _rebuild_step_tree(self, select_step_id: Optional[str] = None) -> None:
        self._step_tree.clear()
        self._step_items.clear()
        self._wf_name_edit.blockSignals(True)
        self._wf_name_edit.setText(self._workflow.name)
        self._wf_name_edit.blockSignals(False)

        for idx, step in enumerate(self._workflow.steps):
            self._add_tree_node(None, step, prefix=f"{idx + 1}. ")
        self._step_tree.expandAll()

        if select_step_id and select_step_id in self._step_items:
            self._step_tree.setCurrentItem(self._step_items[select_step_id])
        elif self._step_tree.topLevelItemCount() > 0:
            self._step_tree.setCurrentItem(self._step_tree.topLevelItem(0))
        else:
            self._step_editor.set_step(None)

    def _add_tree_node(
        self,
        parent_item: Optional[QTreeWidgetItem],
        step: Step,
        prefix: str = "",
        branch: str = "children",
    ) -> QTreeWidgetItem:
        status_txt = "启用" if step.enabled else "禁用"
        item = QTreeWidgetItem([f"{prefix}{step.name}", step.brief_description(), status_txt])
        item.setData(0, Qt.ItemDataRole.UserRole, step)
        item.setData(1, Qt.ItemDataRole.UserRole, branch)
        if not step.enabled:
            for col in range(3):
                item.setForeground(col, QColor("#64748B"))

        if parent_item is None:
            self._step_tree.addTopLevelItem(item)
        else:
            parent_item.addChild(item)
        self._step_items[step.id] = item

        for c_idx, child in enumerate(step.children):
            tag = "[Then] " if step.type == "if_condition" else f"{c_idx + 1}. "
            self._add_tree_node(item, child, prefix=tag, branch="children")
        for child in step.else_children:
            self._add_tree_node(item, child, prefix="[Else] ", branch="else_children")
        return item

    def _get_selected_step_and_container(self) -> tuple[Optional[Step], Optional[list[Step]], int]:
        item = self._step_tree.currentItem()
        if item is None:
            return None, None, -1
        step: Step = item.data(0, Qt.ItemDataRole.UserRole)
        parent_item = item.parent()
        if parent_item is None:
            container = self._workflow.steps
        else:
            parent_step: Step = parent_item.data(0, Qt.ItemDataRole.UserRole)
            branch = item.data(1, Qt.ItemDataRole.UserRole) or "children"
            container = parent_step.else_children if branch == "else_children" else parent_step.children
        try:
            idx = container.index(step)
        except ValueError:
            idx = -1
        return step, container, idx

    def _add_step(self, step_type: str) -> None:
        new_step = create_default_step(step_type)
        cur_step, container, idx = self._get_selected_step_and_container()
        if cur_step is not None and cur_step.type in ("loop", "if_condition"):
            cur_step.children.append(new_step)
        elif container is not None and idx >= 0:
            container.insert(idx + 1, new_step)
        else:
            self._workflow.steps.append(new_step)
        self._rebuild_step_tree(select_step_id=new_step.id)

    def _add_child_step_dialog(self) -> None:
        cur_step, _, _ = self._get_selected_step_and_container()
        if cur_step is None or cur_step.type not in ("loop", "if_condition"):
            QMessageBox.information(self, "提示", "请先选中一个【循环块】或【条件判断】步骤。")
            return
        labels = [f"{k} - {v['label']}" for k, v in STEP_CATALOG.items()]
        choice, ok = QInputDialog.getItem(self, "添加子步骤", "选择子步骤类型：", labels, 0, False)
        if not ok or not choice:
            return
        step_type = choice.split(" - ", 1)[0]
        new_step = create_default_step(step_type)
        if cur_step.type == "if_condition":
            branch, ok2 = QInputDialog.getItem(
                self, "选择分支", "添加到哪个分支？", ["条件成立 (Then)", "条件不成立 (Else)"], 0, False
            )
            if not ok2:
                return
            if "Else" in branch:
                cur_step.else_children.append(new_step)
            else:
                cur_step.children.append(new_step)
        else:
            cur_step.children.append(new_step)
        self._rebuild_step_tree(select_step_id=new_step.id)

    def _move_selected_step(self, delta: int) -> None:
        step, container, idx = self._get_selected_step_and_container()
        if step is None or container is None or idx < 0:
            return
        new_idx = idx + delta
        if 0 <= new_idx < len(container):
            container[idx], container[new_idx] = container[new_idx], container[idx]
            self._rebuild_step_tree(select_step_id=step.id)

    def _duplicate_selected_step(self) -> None:
        step, container, idx = self._get_selected_step_and_container()
        if step is None or container is None or idx < 0:
            return
        cloned = Step.from_dict(copy.deepcopy(step.to_dict()))
        cloned.id = create_default_step("wait").id
        cloned.name = f"{step.name} (副本)"
        container.insert(idx + 1, cloned)
        self._rebuild_step_tree(select_step_id=cloned.id)

    def _delete_selected_step(self) -> None:
        step, container, idx = self._get_selected_step_and_container()
        if step is None or container is None or idx < 0:
            return
        container.pop(idx)
        self._rebuild_step_tree()

    def _on_tree_selection_changed(self, current: Optional[QTreeWidgetItem], _prev) -> None:
        if current is None:
            self._step_editor.set_step(None)
            return
        step: Step = current.data(0, Qt.ItemDataRole.UserRole)
        self._step_editor.set_step(step)

    def _on_step_edited(self, step: Step) -> None:
        item = self._step_items.get(step.id)
        if item is not None:
            old_txt = item.text(0)
            prefix = ""
            if old_txt.startswith("[Then] "):
                prefix = "[Then] "
            elif old_txt.startswith("[Else] "):
                prefix = "[Else] "
            elif ". " in old_txt[:5]:
                prefix = old_txt.split(". ", 1)[0] + ". "
            item.setText(0, f"{prefix}{step.name}")
            item.setText(1, step.brief_description())
            item.setText(2, "启用" if step.enabled else "禁用")

    # =========================================================================
    # File Save / Load (Unified for Scene Profile & Workflow)
    # =========================================================================

    def _on_new_clicked(self) -> None:
        if self._is_scene_mode():
            self._scene_profile = SceneProfile(name="新建界面状态机")
            self._scene_path = None
            self._rebuild_scene_tree()
            self._append_log("INFO", "已新建空白界面状态机方案。")
        else:
            self._workflow = Workflow(name="新建自动化流程")
            self._workflow_path = None
            self._rebuild_step_tree()
            self._append_log("INFO", "已新建空白顺序流程。")

    def _on_open_clicked(self) -> None:
        wf_dir = self.base_dir / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self, "打开状态机方案或流程文件", str(wf_dir), "AutoPilot JSON (*.json)"
        )
        if path:
            self._load_any_file(Path(path))

    def _load_any_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("kind") == "scene_profile" or "rules" in raw:
            self._load_scene_file(path)
            self._left_tabs.setCurrentIndex(self.TAB_SCENE)
        else:
            self._load_workflow_file(path)
            self._left_tabs.setCurrentIndex(self.TAB_WORKFLOW)

    def _load_scene_file(self, path: Path) -> None:
        self._scene_profile = SceneProfile.load_json(path)
        self._scene_path = path
        self._rebuild_scene_tree()
        self._append_log("SUCCESS", f"已加载界面状态机方案: {path.name} ({len(self._scene_profile.rules)} 条规则)")

    def _load_workflow_file(self, path: Path) -> None:
        self._workflow = Workflow.load_json(path)
        self._workflow_path = path
        self._rebuild_step_tree()
        self._append_log("SUCCESS", f"已加载顺序流程: {path.name} ({len(self._workflow.steps)} 个顶层步骤)")

    def _on_save_clicked(self) -> None:
        wf_dir = self.base_dir / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        if self._is_scene_mode():
            default_path = self._scene_path or (wf_dir / f"{self._scene_profile.name}.scene.json")
            path, _ = QFileDialog.getSaveFileName(self, "保存界面状态机方案", str(default_path), "Scene JSON (*.scene.json *.json)")
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".scene.json"
            self._scene_path = self._scene_profile.save_json(path)
            self._append_log("SUCCESS", f"界面状态机方案已保存至: {self._scene_path}")
        else:
            default_path = self._workflow_path or (wf_dir / f"{self._workflow.name}.json")
            path, _ = QFileDialog.getSaveFileName(self, "保存顺序流程", str(default_path), "Workflow JSON (*.json)")
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".json"
            self._workflow_path = self._workflow.save_json(path)
            self._append_log("SUCCESS", f"顺序流程已保存至: {self._workflow_path}")

    # =========================================================================
    # Execution Control (Scene State Machine & Workflow)
    # =========================================================================

    def _test_selected_step(self, step: Step) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先连接设备。")
            return
        try:
            runner = WorkflowRunner(self._driver, base_dir=self.base_dir)
            found, res, screen, msg = runner.test_recognition_step(step)
            self._canvas.set_frame(screen, [res] if (res and res.found) else [])
            self._append_log("SUCCESS" if found else "WARN", f"[测试识别 · {step.name}] {msg}")
        except Exception as exc:
            self._append_log("ERROR", f"[测试识别异常] {exc}")

    def _run_single_step(self, step: Step) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先连接设备。")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self._launch_workflow_worker(single_step=step)

    def _start_active_mode(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            QMessageBox.warning(self, "未连接设备", "请先在顶部工具栏连接设备或模拟器。")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        if self._is_scene_mode():
            if not self._scene_profile.rules:
                QMessageBox.information(self, "规则为空", "请先添加至少一条游戏界面规则。")
                return
            self._launch_scene_worker()
        else:
            if not self._workflow.steps:
                QMessageBox.information(self, "流程为空", "请先添加至少一个步骤。")
                return
            self._launch_workflow_worker(workflow=self._workflow)

    def _launch_scene_worker(self) -> None:
        assert self._driver is not None
        # Reset trigger counts display
        for rule in self._scene_profile.rules:
            item = self._rule_items.get(rule.id)
            if item is not None:
                item.setText(3, f"0/{rule.max_triggers}" if rule.max_triggers > 0 else "0")

        worker = SceneWorker(driver=self._driver, base_dir=self.base_dir, profile=self._scene_profile)
        worker.log_emitted.connect(self._append_log)
        worker.scene_matched.connect(self._on_scene_rule_triggered)
        worker.frame_updated.connect(self._on_worker_frame)
        worker.state_changed.connect(self._on_worker_state_changed)
        worker.alert_triggered.connect(self._on_scene_alert_triggered)
        worker.run_completed.connect(self._on_worker_completed)
        self._worker = worker
        self._set_running_ui(True)
        worker.start()

    def _launch_rok_worker(self, config: RoKConfig) -> None:
        assert self._driver is not None

        def _request_calibration(profile) -> bool:
            ev = threading.Event()
            holder: dict = {"ok": False}
            self._calibration_requested.emit(profile, ev, holder)
            ev.wait()
            return bool(holder.get("ok"))

        worker = RoKTaskWorker(
            driver=self._driver,
            config=config,
            on_calibration_needed=_request_calibration,
        )
        worker.log_emitted.connect(self._append_log)
        worker.task_changed.connect(self._on_rok_task_changed)
        worker.frame_updated.connect(self._on_worker_frame)
        worker.state_changed.connect(self._on_worker_state_changed)
        worker.alert_triggered.connect(self._on_scene_alert_triggered)
        worker.run_completed.connect(self._on_worker_completed)
        self._worker = worker
        self._set_running_ui(True)
        worker.start()

    def _show_building_calibration_dialog(self, profile, done_event, result_holder) -> None:
        from autopilot.ui.building_calibration_dialog import BuildingCalibrationDialog

        bot = getattr(getattr(self, "_worker", None), "bot", None)
        if bot is None:
            result_holder["ok"] = False
            done_event.set()
            return
        try:
            dlg = BuildingCalibrationDialog(
                profile=profile,
                capture_fn=bot._capture,
                move_view_fn=bot._move_city_camera_to,
                estimate_shift_fn=bot._estimate_frame_shift,
                parent=self,
            )
            result_holder["ok"] = dlg.exec() == QDialog.DialogCode.Accepted
        finally:
            done_event.set()

    def _on_rok_task_changed(self, title: str) -> None:
        self._status_lbl.setText(f"执行中: {title}")
        self._simple_panel.set_live_hint(f"当前任务：{title}", color="#047857")

    def _on_clear_recorded_buildings(self) -> None:
        bot = getattr(getattr(self, "_worker", None), "bot", None)
        if bot is not None and hasattr(bot, "clear_recorded_buildings"):
            bot.clear_recorded_buildings(current_only=False)

    def _on_scene_alert_triggered(self, rule_name: str, message: str) -> None:
        QApplication.beep()
        self._btn_pause.setText("▶ 继续")
        self._simple_panel.set_running_state(True, paused=True)
        self._simple_panel.set_live_hint(f"⚠ {rule_name}：已暂停，人工处理完后请点击【继续】。", color="#B45309")
        self._status_lbl.setText(f"需人工处理: {rule_name}")
        QMessageBox.warning(self, f"人工接管提醒 · {rule_name}", message)

    def _launch_workflow_worker(
        self,
        workflow: Optional[Workflow] = None,
        single_step: Optional[Step] = None,
    ) -> None:
        assert self._driver is not None
        worker = WorkflowWorker(
            driver=self._driver,
            base_dir=self.base_dir,
            workflow=workflow,
            single_step=single_step,
        )
        worker.log_emitted.connect(self._append_log)
        worker.step_started.connect(self._on_worker_step_started)
        worker.step_finished.connect(self._on_worker_step_finished)
        worker.frame_updated.connect(self._on_worker_frame)
        worker.state_changed.connect(self._on_worker_state_changed)
        worker.run_completed.connect(self._on_worker_completed)
        self._worker = worker
        self._set_running_ui(True)
        worker.start()

    def _set_running_ui(self, running: bool) -> None:
        self._btn_run.setEnabled(not running)
        self._btn_pause.setEnabled(running)
        self._btn_pause.setText("⏸ 暂停")
        self._btn_stop.setEnabled(running)
        self._simple_panel.set_running_state(running, paused=False)

    def _toggle_pause(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        paused = (
            self._worker.is_paused
            if isinstance(self._worker, (SceneWorker, RoKTaskWorker))
            else self._worker.runner.is_paused
        )
        if paused:
            self._worker.resume()
            self._btn_pause.setText("⏸ 暂停")
            self._simple_panel.set_running_state(True, paused=False)
        else:
            self._worker.pause()
            self._btn_pause.setText("▶ 继续")
            self._simple_panel.set_running_state(True, paused=True)

    def _stop_execution(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop_execution()

    def _on_scene_rule_triggered(self, rule_id: str, count: int, _detail: str) -> None:
        item = self._rule_items.get(rule_id)
        if item is not None:
            rule: SceneRule = item.data(0, Qt.ItemDataRole.UserRole)
            cap = f"{count}/{rule.max_triggers}" if rule.max_triggers > 0 else str(count)
            item.setText(3, cap)
            item.setForeground(3, QColor("#047857"))
            self._scene_tree.scrollToItem(item)

    def _on_worker_step_started(self, step_id: str) -> None:
        item = self._step_items.get(step_id)
        if item is not None:
            item.setText(2, "运行中")
            item.setForeground(2, QColor("#0369A1"))
            self._step_tree.scrollToItem(item)

    def _on_worker_step_finished(self, step_id: str, success: bool, _detail: str) -> None:
        item = self._step_items.get(step_id)
        if item is not None:
            item.setText(2, "完成" if success else "跳过")
            item.setForeground(2, QColor("#047857") if success else QColor("#B45309"))

    def _on_worker_frame(self, frame: np.ndarray, matches: list[MatchResult]) -> None:
        self._canvas.set_frame(frame, matches)

    def _on_worker_state_changed(self, state: str) -> None:
        state_map = {
            "running": "运行中...",
            "paused": "已暂停",
            "stopped": "已停止",
            "finished": "执行完成",
            "error": "执行出错",
        }
        self._status_lbl.setText(f"状态: {state_map.get(state, state)}")

    def _on_worker_completed(self, _ok: bool) -> None:
        self._set_running_ui(False)
        self._refresh_screen_once()

    # =========================================================================
    # Logging
    # =========================================================================

    def _append_log(self, level: str, message: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        colors = {
            "INFO": "#1E293B",
            "SUCCESS": "#047857",
            "WARN": "#B45309",
            "ERROR": "#DC2626",
        }
        color = colors.get(level.upper(), "#1E293B")
        safe_msg = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        html = (
            f'<span style="color:#64748B;">[{ts}]</span> '
            f'<b style="color:{color};">[{level.upper()}]</b> '
            f'<span style="color:{color};">{safe_msg}</span>'
        )
        self._log_view.append(html)

    def _export_logs(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出运行日志", "autopilot_log.txt", "Text Files (*.txt)")
        if path:
            Path(path).write_text(self._log_view.toPlainText(), encoding="utf-8")
            self._append_log("INFO", f"日志已导出至 {path}")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop_execution()
            self._worker.wait(2000)
        self._disconnect_device()
        super().closeEvent(event)
