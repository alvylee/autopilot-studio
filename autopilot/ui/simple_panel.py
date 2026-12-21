"""Beginner-friendly 3-step guided automation wizard panel for AutoPilot Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


# Guided template slots mapped directly to workflows/slg_mumu_starter.scene.json
GUIDED_SLOTS: dict[str, dict[str, str]] = {
    "build_idle": {
        "rel_path": "assets/templates/mumu_build_idle.png",
        "btn_label": "框选【空闲建造/建筑】图标",
        "prompt": "请在右侧游戏画面上，按住左键框出【主城左侧空闲建造小锤子】或你想升的【建筑】，松手即自动完成！",
    },
    "upgrade_icon": {
        "rel_path": "assets/templates/mumu_upgrade_icon.png",
        "btn_label": "框选【底部升级】图标",
        "prompt": "请先在右侧点开一个建筑，然后按住左键框出底部的【升级图标】，松手即自动完成！",
    },
    "alliance_help": {
        "rel_path": "assets/templates/mumu_alliance_help.png",
        "btn_label": "框选【联盟帮助】小手(可选)",
        "prompt": "请在右侧画面上框出建筑上方出现的【联盟帮助小手】图标，松手即自动完成！",
    },
    "search_icon": {
        "rel_path": "assets/templates/mumu_search_icon.png",
        "btn_label": "框选【放大镜搜索】图标",
        "prompt": "请先切到野外大地图，按住左键框出左下角的【放大镜搜索图标】，松手即自动完成！",
    },
    "world_btn": {
        "rel_path": "assets/templates/mumu_world_btn.png",
        "btn_label": "框选【主城/野外切换】图标(可选)",
        "prompt": "请在右侧主城画面上，按住左键框出左下角【前往野外/地图】图标，松手即自动完成！",
    },
}


class SimpleModePanel(QWidget):
    """Clean beginner wizard: Connect MuMu -> Record Demo OR Pick Features -> Start."""

    request_quick_connect_mumu = Signal()
    request_manual_adb = Signal()
    request_connect_demo = Signal()
    request_module_toggle = Signal(str, bool)  # category_name, enabled
    request_world_target_changed = Signal(str)  # resource_current | barbarian | food | wood | stone | gold
    request_guided_crop = Signal(str, str, str)  # slot_id, rel_path, prompt_text
    request_teach_button = Signal()
    request_toggle_record = Signal()  # start or finish+save recording
    request_undo_record = Signal()
    request_cancel_record = Signal()
    request_run_recorded = Signal(str, int)  # file_path, loop_count (0=infinite)
    request_delete_recorded = Signal(str)  # file_path
    request_start_stop = Signal()
    request_pause = Signal()

    def __init__(self, base_dir: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.base_dir = base_dir
        self._running = False
        self._recording = False
        self._slot_buttons: dict[str, QPushButton] = {}
        self._module_checks: dict[str, QCheckBox] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll, 1)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 6, 8)
        layout.setSpacing(10)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        scroll.setWidget(body)

        layout.addWidget(self._build_step1_connect_card())
        layout.addWidget(self._build_recorder_card())
        layout.addWidget(self._build_step2_features_card())
        layout.addWidget(self._build_teach_card())

        # Pinned Step 3 action footer
        outer.addWidget(self._build_step3_footer())

        self.refresh_template_statuses()
        self.refresh_recorded_tasks()

    # =========================================================================
    # Cards
    # =========================================================================

    def _make_card(self, step_tag: str, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("panel")
        card.setStyleSheet(
            "QFrame#panel { background-color: #191E2A; border: 1px solid #2A3347; border-radius: 10px; }"
        )
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(12, 10, 12, 12)
        vbox.setSpacing(8)

        head = QHBoxLayout()
        badge = QLabel(step_tag)
        badge.setStyleSheet(
            "background-color: #1E3A8A; color: #93C5FD; border-radius: 4px; "
            "padding: 2px 7px; font-weight: 700; font-size: 11px;"
        )
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #F1F5F9;")
        head.addWidget(badge)
        head.addWidget(t_lbl, 1)
        vbox.addLayout(head)
        return card, vbox

    def _build_step1_connect_card(self) -> QWidget:
        card, vbox = self._make_card("第 1 步", "连接 MuMu 模拟器")

        self._conn_status_lbl = QLabel("● 尚未连接模拟器")
        self._conn_status_lbl.setWordWrap(True)
        self._conn_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        vbox.addWidget(self._conn_status_lbl)

        self._btn_connect_mumu = QPushButton("一键连接 MuMu 模拟器")
        self._btn_connect_mumu.setObjectName("primaryBtn")
        self._btn_connect_mumu.setMinimumHeight(38)
        self._btn_connect_mumu.setStyleSheet("font-size: 14px; font-weight: 700;")
        self._btn_connect_mumu.clicked.connect(lambda: self.request_quick_connect_mumu.emit())
        vbox.addWidget(self._btn_connect_mumu)

        sub_row = QHBoxLayout()
        sub_row.setSpacing(6)
        btn_manual = QPushButton("手动填端口 / 选 adb")
        btn_manual.clicked.connect(lambda: self.request_manual_adb.emit())
        btn_demo = QPushButton("内置演示体验")
        btn_demo.clicked.connect(lambda: self.request_connect_demo.emit())
        sub_row.addWidget(btn_manual)
        sub_row.addWidget(btn_demo)
        vbox.addLayout(sub_row)
        return card

    def _build_recorder_card(self) -> QWidget:
        card, vbox = self._make_card("最省心", "示范录制（手动做一遍，软件自动学）")

        desc = QLabel(
            "不想配任何规则？点下方按钮后直接在右边画面完整玩一遍（如打野/采集/升级），软件会自动记住你点的每个文字或图标！"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        vbox.addWidget(desc)

        self._btn_record = QPushButton("● 开始示范录制（亲自操作一遍）")
        self._btn_record.setObjectName("dangerBtn")
        self._btn_record.setMinimumHeight(36)
        self._btn_record.setStyleSheet("font-size: 13px; font-weight: 700;")
        self._btn_record.clicked.connect(lambda: self.request_toggle_record.emit())
        vbox.addWidget(self._btn_record)

        # Live recording controls (visible only while recording)
        self._rec_active_box = QWidget()
        rec_lay = QVBoxLayout(self._rec_active_box)
        rec_lay.setContentsMargins(0, 0, 0, 0)
        rec_lay.setSpacing(4)

        self._rec_list = QListWidget()
        self._rec_list.setFixedHeight(90)
        rec_lay.addWidget(self._rec_list)

        rec_ctrl = QHBoxLayout()
        btn_undo = QPushButton("撤销上一步")
        btn_undo.clicked.connect(lambda: self.request_undo_record.emit())
        btn_cancel = QPushButton("取消录制")
        btn_cancel.clicked.connect(lambda: self.request_cancel_record.emit())
        rec_ctrl.addWidget(btn_undo)
        rec_ctrl.addWidget(btn_cancel)
        rec_lay.addLayout(rec_ctrl)
        self._rec_active_box.setVisible(False)
        vbox.addWidget(self._rec_active_box)

        # Saved recorded tasks replay section
        saved_lbl = QLabel("已录制的示范任务：")
        saved_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600; border: none;")
        vbox.addWidget(saved_lbl)

        self._rec_combo = QComboBox()
        vbox.addWidget(self._rec_combo)

        play_row = QHBoxLayout()
        play_row.setSpacing(5)
        self._rec_loop_cb = QComboBox()
        self._rec_loop_cb.addItem("无限循环", 0)
        self._rec_loop_cb.addItem("只跑 1 次", 1)
        self._rec_loop_cb.addItem("循环 3 次", 3)
        self._rec_loop_cb.addItem("循环 5 次", 5)
        self._rec_loop_cb.addItem("循环 10 次", 10)
        self._rec_loop_cb.setFixedWidth(92)

        self._btn_play_rec = QPushButton("▶ 回放录制")
        self._btn_play_rec.setObjectName("successBtn")
        self._btn_play_rec.clicked.connect(self._on_play_recorded_clicked)

        self._btn_del_rec = QPushButton("删")
        self._btn_del_rec.setFixedWidth(34)
        self._btn_del_rec.clicked.connect(self._on_delete_recorded_clicked)

        play_row.addWidget(self._rec_loop_cb)
        play_row.addWidget(self._btn_play_rec, 1)
        play_row.addWidget(self._btn_del_rec)
        vbox.addLayout(play_row)

        return card

    def _build_step2_features_card(self) -> QWidget:
        card, vbox = self._make_card("第 2 步", "勾选想挂机的功能")

        # 2A: Tutorial
        tut_box, tut_lay = self._make_feature_subcard(
            category="新手教程",
            title="自动过新手教程",
            desc="零截图开箱即用：自动跳过剧情、点通用按钮、自动识别黑底高亮引导。",
        )
        tut_ready = QLabel("✓ 已就绪（无需截图，勾选即用）")
        tut_ready.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600; border: none;")
        tut_lay.addWidget(tut_ready)
        vbox.addWidget(tut_box)

        # 2B: Building Upgrade
        upg_box, upg_lay = self._make_feature_subcard(
            category="建筑升级",
            title="自动建筑升级（智能前置判断）",
            desc="优先点免费完成；前置不足自动点「前往」跳转；前置正在升级中或队列忙时自动关闭弹窗等待，不卡死。",
        )
        self._upg_status_lbl = QLabel()
        self._upg_status_lbl.setStyleSheet("font-size: 12px; border: none;")
        upg_lay.addWidget(self._upg_status_lbl)
        for slot_id in ("build_idle", "upgrade_icon", "alliance_help"):
            upg_lay.addWidget(self._create_slot_button(slot_id))
        vbox.addWidget(upg_box)

        # 2C: World Gathering & Barbarian Hunting
        gath_box, gath_lay = self._make_feature_subcard(
            category="野外采集",
            title="自动野外搜索（采集资源 / 攻打野蛮人）",
            desc="支持搜索资源点采集，也支持搜索野蛮人自动发起攻击！先选下方目标，再框选左下角放大镜：",
        )
        tgt_row = QHBoxLayout()
        tgt_lbl = QLabel("野外目标:")
        tgt_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px; border: none;")
        self._world_target_cb = QComboBox()
        self._world_target_cb.addItem("采集资源（按游戏当前选中项）", "resource_current")
        self._world_target_cb.addItem("攻打野蛮人（打野）", "barbarian")
        self._world_target_cb.addItem("采集：农田（粮食）", "food")
        self._world_target_cb.addItem("采集：伐木场（木材）", "wood")
        self._world_target_cb.addItem("采集：采石场（石头）", "stone")
        self._world_target_cb.addItem("采集：金矿（金币）", "gold")
        self._world_target_cb.currentIndexChanged.connect(
            lambda i: self.request_world_target_changed.emit(self._world_target_cb.itemData(i))
        )
        tgt_row.addWidget(tgt_lbl)
        tgt_row.addWidget(self._world_target_cb, 1)
        gath_lay.addLayout(tgt_row)

        self._gath_status_lbl = QLabel()
        self._gath_status_lbl.setStyleSheet("font-size: 12px; border: none;")
        gath_lay.addWidget(self._gath_status_lbl)
        for slot_id in ("search_icon", "world_btn"):
            gath_lay.addWidget(self._create_slot_button(slot_id))
        vbox.addWidget(gath_box)

        # 2D: Safety Guard
        guard_box, _ = self._make_feature_subcard(
            category="异常/弹窗",
            title="安全弹窗守护（推荐开启）",
            desc="拦截误退游戏弹窗、断线自动重连；遇到人机验证弹窗立即暂停并响铃提醒你手动处理。",
        )
        vbox.addWidget(guard_box)

        return card

    def _make_feature_subcard(self, category: str, title: str, desc: str) -> tuple[QFrame, QVBoxLayout]:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background-color: #131720; border: 1px solid #252E42; border-radius: 8px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 9)
        lay.setSpacing(5)

        cb = QCheckBox(title)
        cb.setChecked(True)
        cb.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC; border: none;")
        cb.toggled.connect(lambda checked, cat=category: self.request_module_toggle.emit(cat, checked))
        self._module_checks[category] = cb
        lay.addWidget(cb)

        d_lbl = QLabel(desc)
        d_lbl.setWordWrap(True)
        d_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        lay.addWidget(d_lbl)
        return box, lay

    def _create_slot_button(self, slot_id: str) -> QPushButton:
        info = GUIDED_SLOTS[slot_id]
        btn = QPushButton(info["btn_label"])
        btn.setMinimumHeight(30)
        btn.clicked.connect(
            lambda _, sid=slot_id, p=info["rel_path"], pr=info["prompt"]: self.request_guided_crop.emit(
                sid, p, pr
            )
        )
        self._slot_buttons[slot_id] = btn
        return btn

    def _build_teach_card(self) -> QWidget:
        card, vbox = self._make_card("万能工具", "哪儿卡住框哪儿")

        desc = QLabel(
            "挂机时如果停在某个按钮不动，不用改任何参数——点下面按钮，直接去右边画面框出你想点的按钮，软件当场学会！"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        vbox.addWidget(desc)

        btn_teach = QPushButton("+ 哪儿卡住框哪儿（教软件点一个新按钮）")
        btn_teach.setObjectName("warnBtn")
        btn_teach.setMinimumHeight(34)
        btn_teach.clicked.connect(lambda: self.request_teach_button.emit())
        vbox.addWidget(btn_teach)

        self._taught_lbl = QLabel("已记住 0 个自定义按钮")
        self._taught_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
        vbox.addWidget(self._taught_lbl)
        return card

    def _build_step3_footer(self) -> QWidget:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background-color: #191E2A; border: 1px solid #2A3347; border-radius: 10px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._btn_start_stop = QPushButton("▶ 第 3 步：开始自动挂机")
        self._btn_start_stop.setObjectName("successBtn")
        self._btn_start_stop.setMinimumHeight(44)
        self._btn_start_stop.setStyleSheet("font-size: 15px; font-weight: 700;")
        self._btn_start_stop.clicked.connect(lambda: self.request_start_stop.emit())

        self._btn_pause = QPushButton("暂停")
        self._btn_pause.setObjectName("warnBtn")
        self._btn_pause.setMinimumHeight(44)
        self._btn_pause.setFixedWidth(72)
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(lambda: self.request_pause.emit())

        row.addWidget(self._btn_start_stop, 1)
        row.addWidget(self._btn_pause)
        lay.addLayout(row)

        self._live_hint_lbl = QLabel("提示：连上模拟器并框完所需图标后，点击上方绿色按钮即可。")
        self._live_hint_lbl.setWordWrap(True)
        self._live_hint_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        lay.addWidget(self._live_hint_lbl)
        return box

    # =========================================================================
    # State Sync Helpers (called by MainWindow)
    # =========================================================================

    def set_connection_state(self, connected: bool, label: str = "") -> None:
        if connected:
            self._conn_status_lbl.setText(f"● 已连接：{label}")
            self._conn_status_lbl.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600;")
            self._btn_connect_mumu.setText("重新扫描连接 MuMu")
        else:
            self._conn_status_lbl.setText("● 尚未连接模拟器")
            self._conn_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            self._btn_connect_mumu.setText("一键连接 MuMu 模拟器")

    def set_running_state(self, running: bool, paused: bool = False) -> None:
        self._running = running
        if running:
            self._btn_start_stop.setText("⏹ 停止挂机")
            self._btn_start_stop.setObjectName("dangerBtn")
            self._btn_pause.setEnabled(True)
            self._btn_pause.setText("继续" if paused else "暂停")
            self._live_hint_lbl.setText("已暂停，点击【继续】恢复运行。" if paused else "正在自动识别画面并操作中...")
        else:
            self._btn_start_stop.setText("▶ 第 3 步：开始自动挂机")
            self._btn_start_stop.setObjectName("successBtn")
            self._btn_pause.setEnabled(False)
            self._btn_pause.setText("暂停")
            self._live_hint_lbl.setText("已就绪，点击绿色按钮开始自动挂机。")
        # Force QSS refresh after objectName change
        self._btn_start_stop.style().unpolish(self._btn_start_stop)
        self._btn_start_stop.style().polish(self._btn_start_stop)

    def set_live_hint(self, text: str, color: str = "#93C5FD") -> None:
        self._live_hint_lbl.setText(text)
        self._live_hint_lbl.setStyleSheet(f"color: {color}; font-size: 12px; border: none;")

    def sync_module_checkboxes(self, category_states: dict[str, bool]) -> None:
        for cat, cb in self._module_checks.items():
            if cat in category_states:
                cb.blockSignals(True)
                cb.setChecked(category_states[cat])
                cb.blockSignals(False)

    def set_taught_count(self, count: int) -> None:
        self._taught_lbl.setText(f"已记住 {count} 个自定义按钮（随方案自动保存）")

    def set_recording_state(self, recording: bool, step_count: int = 0) -> None:
        self._recording = recording
        self._rec_active_box.setVisible(recording)
        if recording:
            self._btn_record.setText(f"■ 结束录制并保存（已学 {step_count} 步）")
            self._btn_record.setObjectName("successBtn")
            self._btn_play_rec.setEnabled(False)
        else:
            self._btn_record.setText("● 开始示范录制（亲自操作一遍）")
            self._btn_record.setObjectName("dangerBtn")
            self._btn_play_rec.setEnabled(self._rec_combo.count() > 0 and bool(self._rec_combo.currentData()))
        self._btn_record.style().unpolish(self._btn_record)
        self._btn_record.style().polish(self._btn_record)

    def update_recorded_steps(self, summaries: list[str]) -> None:
        self._rec_list.clear()
        for idx, s in enumerate(summaries, start=1):
            self._rec_list.addItem(f"{idx}. {s}")
        self._rec_list.scrollToBottom()
        if self._recording:
            self._btn_record.setText(f"■ 结束录制并保存（已学 {len(summaries)} 步）")

    def refresh_recorded_tasks(self, select_path: Optional[str] = None) -> None:
        rec_dir = self.base_dir / "workflows" / "recorded"
        self._rec_combo.clear()
        files = sorted(rec_dir.glob("*.json")) if rec_dir.is_dir() else []
        if not files:
            self._rec_combo.addItem("（还没有录制任务，点上方红色按钮录一个）", "")
            self._btn_play_rec.setEnabled(False)
            self._btn_del_rec.setEnabled(False)
            return
        sel_idx = 0
        for idx, p in enumerate(files):
            self._rec_combo.addItem(p.stem, str(p))
            if select_path and str(p) == select_path:
                sel_idx = idx
        self._rec_combo.setCurrentIndex(sel_idx)
        self._btn_play_rec.setEnabled(not self._recording)
        self._btn_del_rec.setEnabled(True)

    def _on_play_recorded_clicked(self) -> None:
        path = str(self._rec_combo.currentData() or "")
        if path:
            loops = int(self._rec_loop_cb.currentData())
            self.request_run_recorded.emit(path, loops)

    def _on_delete_recorded_clicked(self) -> None:
        path = str(self._rec_combo.currentData() or "")
        if path:
            self.request_delete_recorded.emit(path)

    def refresh_template_statuses(self) -> None:
        """Check which guided template PNGs exist on disk and update button labels & badges."""
        exists: dict[str, bool] = {}
        for sid, info in GUIDED_SLOTS.items():
            p = self.base_dir / info["rel_path"]
            ok = p.is_file()
            exists[sid] = ok
            btn = self._slot_buttons[sid]
            if ok:
                btn.setText(f"✓ {info['btn_label']}（已截取 · 点此重截）")
                btn.setStyleSheet(
                    "QPushButton { background-color: #14332A; border: 1px solid #10B981; color: #6EE7B7; text-align: left; padding: 4px 10px; }"
                    "QPushButton:hover { background-color: #1A4336; }"
                )
            else:
                btn.setText(f"○ {info['btn_label']}")
                btn.setStyleSheet(
                    "QPushButton { background-color: #252D3F; border: 1px solid #475569; color: #F8FAFC; text-align: left; padding: 4px 10px; }"
                    "QPushButton:hover { background-color: #303B52; border-color: #60A5FA; }"
                )

        if exists.get("build_idle"):
            self._upg_status_lbl.setText("✓ 建筑入口已就绪（如需点底部圆形图标可顺手补截第2个）")
            self._upg_status_lbl.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600; border: none;")
        else:
            self._upg_status_lbl.setText("● 还差 1 步：请点击下方第 1 个按钮框选建造入口")
            self._upg_status_lbl.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 600; border: none;")

        if exists.get("search_icon"):
            self._gath_status_lbl.setText("✓ 野外采集已就绪！勾选后即可直接启动")
            self._gath_status_lbl.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600; border: none;")
        else:
            self._gath_status_lbl.setText("● 还差 1 步：请点击下方按钮框选左下角放大镜")
            self._gath_status_lbl.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: 600; border: none;")
