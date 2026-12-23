"""Zero-screenshot Rise of Kingdoms Task Center UI (Simple Mode)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from autopilot.rok.bot import RoKConfig


class SimpleModePanel(QWidget):
    """Ultra-simple 3-step RoK Task Center: Connect MuMu -> Check Tasks -> Start."""

    request_quick_connect_mumu = Signal()
    request_manual_adb = Signal()
    request_connect_demo = Signal()
    request_pick_upgrade_building = Signal()
    request_pick_academy = Signal()
    clear_recorded_buildings_requested = Signal()
    request_start_stop_rok = Signal(object)  # RoKConfig (or None when stopping)
    request_pause = Signal()

    # Secondary optional tools (demonstration recorder & teach-a-button)
    request_toggle_record = Signal()
    request_undo_record = Signal()
    request_cancel_record = Signal()
    request_run_recorded = Signal(str, int)
    request_delete_recorded = Signal(str)

    # Legacy compatibility signals (no-op when unused)
    request_module_toggle = Signal(str, bool)
    request_world_target_changed = Signal(str)
    request_guided_crop = Signal(str, str, str)
    request_teach_button = Signal()
    request_start_stop = Signal()

    def __init__(self, base_dir: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.base_dir = base_dir
        self._running = False
        self._recording = False
        self._upgrade_building_positions: list[tuple[int, int]] = []
        self._tech_academy_pos: Optional[tuple[int, int]] = None
        self._user_cfg_path = self.base_dir / "workflows" / "rok_user_config.json"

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
        layout.addWidget(self._build_step2_rok_tasks_card())
        layout.addWidget(self._build_optional_recorder_card())

        outer.addWidget(self._build_step3_footer())
        self._load_user_config()
        self.refresh_recorded_tasks()

    # =========================================================================
    # UI Cards
    # =========================================================================

    def _make_card(self, step_tag: str, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("panel")
        card.setStyleSheet(
            "QFrame#panel { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px; }"
        )
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(12, 10, 12, 12)
        vbox.setSpacing(8)

        head = QHBoxLayout()
        badge = QLabel(step_tag)
        badge.setStyleSheet(
            "background-color: #DBEAFE; color: #1D4ED8; border-radius: 4px; "
            "padding: 2px 7px; font-weight: 700; font-size: 11px; border: none;"
        )
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #0F172A; border: none; background: transparent;")
        head.addWidget(badge)
        head.addWidget(t_lbl, 1)
        vbox.addLayout(head)
        return card, vbox

    def _make_task_row_box(self) -> tuple[QFrame, QVBoxLayout]:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)
        return box, lay

    def _build_step1_connect_card(self) -> QWidget:
        card, vbox = self._make_card("第 1 步", "连接 MuMu 模拟器（建议 1280×720）")

        self._conn_status_lbl = QLabel("● 尚未连接模拟器")
        self._conn_status_lbl.setWordWrap(True)
        self._conn_status_lbl.setStyleSheet("color: #475569; font-size: 12px; border: none; background: transparent;")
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

    def _build_step2_rok_tasks_card(self) -> QWidget:
        card, vbox = self._make_card("第 2 步", "勾选自动任务（零截图直接运行）")

        note = QLabel("参考开源 RoK 架构 + 中英文离线 OCR，直接按勾选顺序循环执行，无需手动截图或录制！")
        note.setWordWrap(True)
        note.setStyleSheet("color: #047857; font-size: 12px; font-weight: 600; border: none; background: transparent;")
        vbox.addWidget(note)

        self._cb_profile_sync = QCheckBox("启动时识别执政官档案（首次建档自动扫描建筑）")
        self._cb_profile_sync.setChecked(True)
        self._cb_profile_sync.setStyleSheet("font-weight: 700; color: #0F172A;")
        self._cb_profile_sync.stateChanged.connect(lambda _s: self._save_user_config())
        vbox.addWidget(self._cb_profile_sync)

        prof_row = QHBoxLayout()
        prof_row.setSpacing(6)
        self._btn_clear_buildings = QPushButton("清除已记录建筑坐标")
        self._btn_clear_buildings.setToolTip("清空执政官档案中记录的全部建筑位置，下次运行将重新自动定位")
        self._btn_clear_buildings.setStyleSheet(
            "QPushButton { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; "
            "border-radius: 6px; padding: 4px 10px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #FEE2E2; }"
        )
        self._btn_clear_buildings.clicked.connect(self._on_clear_recorded_buildings_clicked)
        prof_row.addWidget(self._btn_clear_buildings)
        prof_row.addStretch(1)
        vbox.addLayout(prof_row)

        self._cb_city_collect = QCheckBox("城内采集（启动执行一次，之后每 30 分钟一次）")
        self._cb_city_collect.setChecked(True)
        self._cb_city_collect.setStyleSheet("font-weight: 700; color: #0F172A;")
        self._cb_city_collect.stateChanged.connect(lambda _s: self._save_user_config())
        vbox.addWidget(self._cb_city_collect)

        # 1. Gather Resource
        g_box, g_lay = self._make_task_row_box()
        self._cb_gather = QCheckBox("自动野外采集资源")
        self._cb_gather.setChecked(True)
        self._cb_gather.setStyleSheet("font-weight: 700; color: #0F172A;")
        g_lay.addWidget(self._cb_gather)

        self._gather_mode_cb = QComboBox()
        self._gather_mode_cb.addItem("模式：按资源种类搜索", "by_type")
        self._gather_mode_cb.addItem("模式：就近采集（自动识别附近矿点）", "nearby")
        self._gather_mode_cb.currentIndexChanged.connect(self._on_gather_mode_changed)
        g_lay.addWidget(self._gather_mode_cb)

        g_opts = QHBoxLayout()
        self._gather_res_cb = QComboBox()
        self._gather_res_cb.addItem("轮流采集 (粮/木/石/金)", "cycle")
        self._gather_res_cb.addItem("只采：农田 (粮食)", "food")
        self._gather_res_cb.addItem("只采：伐木场 (木材)", "wood")
        self._gather_res_cb.addItem("只采：采石场 (石头)", "stone")
        self._gather_res_cb.addItem("只采：金矿 (金币)", "gold")

        self._gather_rounds_spin = QSpinBox()
        self._gather_rounds_spin.setRange(1, 5)
        self._gather_rounds_spin.setValue(3)
        self._gather_rounds_spin.setSuffix(" 队")
        self._gather_rounds_spin.setFixedWidth(72)

        g_opts.addWidget(self._gather_res_cb, 1)
        g_opts.addWidget(self._gather_rounds_spin)
        g_lay.addLayout(g_opts)

        g_opts2 = QHBoxLayout()
        g_opts2.setSpacing(6)
        self._gather_level_cb = QComboBox()
        self._gather_level_cb.addItem("矿级：最高级优先(自动降)", 0)
        for lv in (7, 6, 5, 4, 3, 2, 1):
            self._gather_level_cb.addItem(f"矿级：{lv} 级起 (搜不到自动降)", lv)
        self._gather_level_cb.setToolTip(
            "搜索前自动点击「+ / -」调整矿点等级，避免卡在 1 级去跑超远矿点"
        )
        self._gather_level_cb.currentIndexChanged.connect(lambda _i: self._save_user_config())

        self._gather_max_march_spin = QSpinBox()
        self._gather_max_march_spin.setRange(0, 15)
        self._gather_max_march_spin.setValue(3)
        self._gather_max_march_spin.setSpecialValueText("不限远近")
        self._gather_max_march_spin.setPrefix("≤")
        self._gather_max_march_spin.setSuffix("分")
        self._gather_max_march_spin.setFixedWidth(72)
        self._gather_max_march_spin.setToolTip("单程行军超过该分钟数将放弃出征并换等级重搜（0 表示不限制）")
        self._gather_max_march_spin.valueChanged.connect(lambda _v: self._save_user_config())

        g_opts2.addWidget(self._gather_level_cb, 1)
        g_opts2.addWidget(self._gather_max_march_spin)
        g_lay.addLayout(g_opts2)

        g_desc = QLabel("搜索前自动调高矿级，每队先回主城居中；行军超时自动放弃重搜。")
        g_desc.setWordWrap(True)
        g_desc.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        g_lay.addWidget(g_desc)
        vbox.addWidget(g_box)

        # 2. Attack Barbarians
        b_box, b_lay = self._make_task_row_box()
        b_row = QHBoxLayout()
        self._cb_barb = QCheckBox("自动攻打野蛮人（打野）")
        self._cb_barb.setChecked(False)
        self._cb_barb.setStyleSheet("font-weight: 700; color: #0F172A;")
        self._barb_rounds_spin = QSpinBox()
        self._barb_rounds_spin.setRange(1, 10)
        self._barb_rounds_spin.setValue(2)
        self._barb_rounds_spin.setSuffix(" 轮")
        self._barb_rounds_spin.setFixedWidth(72)
        b_row.addWidget(self._cb_barb, 1)
        b_row.addWidget(self._barb_rounds_spin)
        b_lay.addLayout(b_row)
        b_desc = QLabel("自动点放大镜 → 野蛮人 → 搜索 → 攻击 → 派兵（行动力不足自动结束）。")
        b_desc.setWordWrap(True)
        b_desc.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        b_lay.addWidget(b_desc)
        vbox.addWidget(b_box)

        # 3. Building Upgrade (multi-building + 1-2 builder queues)
        u_box, u_lay = self._make_task_row_box()
        u_head = QHBoxLayout()
        self._cb_upgrade = QCheckBox("自动建筑升级（主城 + 其他建筑同步升）")
        self._cb_upgrade.setChecked(True)
        self._cb_upgrade.setStyleSheet("font-weight: 700; color: #0F172A;")
        self._upgrade_queues_spin = QSpinBox()
        self._upgrade_queues_spin.setRange(1, 2)
        self._upgrade_queues_spin.setValue(2)
        self._upgrade_queues_spin.setSuffix(" 队列")
        self._upgrade_queues_spin.setFixedWidth(72)
        self._upgrade_queues_spin.setToolTip("每轮最多同时启动几个建造队列（单队列选1，有第2队列选2）")
        self._upgrade_queues_spin.valueChanged.connect(lambda _v: self._save_user_config())
        u_head.addWidget(self._cb_upgrade, 1)
        u_head.addWidget(self._upgrade_queues_spin)
        u_lay.addLayout(u_head)

        u_pick_row = QHBoxLayout()
        u_pick_row.setSpacing(6)
        self._btn_pick_building = QPushButton("+ 添加升级建筑（点画面）")
        self._btn_pick_building.setToolTip("在右侧游戏主城默认视角下依次点选市政厅和其他想升级的建筑，软件会永久记住")
        self._btn_pick_building.clicked.connect(lambda: self.request_pick_upgrade_building.emit())
        self._btn_undo_building = QPushButton("撤销")
        self._btn_undo_building.setFixedWidth(48)
        self._btn_undo_building.setEnabled(False)
        self._btn_undo_building.clicked.connect(self.pop_upgrade_building_pos)
        self._btn_clear_buildings = QPushButton("清空")
        self._btn_clear_buildings.setFixedWidth(48)
        self._btn_clear_buildings.setEnabled(False)
        self._btn_clear_buildings.clicked.connect(self.clear_upgrade_building_positions)
        u_pick_row.addWidget(self._btn_pick_building, 1)
        u_pick_row.addWidget(self._btn_undo_building)
        u_pick_row.addWidget(self._btn_clear_buildings)
        u_lay.addLayout(u_pick_row)

        self._building_pos_lbl = QLabel("未指定（请点上方按钮选择建筑，或勾选下方自动巡检）")
        self._building_pos_lbl.setWordWrap(True)
        self._building_pos_lbl.setStyleSheet("color: #B45309; font-size: 11px; font-weight: 600; border: none; background: transparent;")
        u_lay.addWidget(self._building_pos_lbl)

        self._cb_upgrade_auto_scan = QCheckBox("空队列时自动巡检当前视野内其他建筑（不拖镜头）")
        self._cb_upgrade_auto_scan.setChecked(False)
        self._cb_upgrade_auto_scan.setStyleSheet("color: #0F172A; font-size: 11px; font-weight: 600;")
        self._cb_upgrade_auto_scan.setToolTip(
            "优先升你指定的建筑（如主城+前置链）；如果队列还空着或未指定任何建筑，自动按安全网格逐个点选城内可见建筑尝试升级"
        )
        self._cb_upgrade_auto_scan.stateChanged.connect(lambda _s: (self._refresh_building_pos_label(), self._save_user_config()))
        u_lay.addWidget(self._cb_upgrade_auto_scan)
        self._refresh_building_pos_label()

        u_desc = QLabel("混合模式：优先升指定建筑（缺前置自动点「前往」）；队列仍有空位时自动逐个巡检城内其他建筑。")
        u_desc.setWordWrap(True)
        u_desc.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        u_lay.addWidget(u_desc)
        vbox.addWidget(u_box)

        # 3b. Tech Research (Plan A: Academy visible tree + priority + prereq GO)
        t_box, t_lay = self._make_task_row_box()
        self._cb_tech = QCheckBox("自动升级科技（学院研究 · 方案A）")
        self._cb_tech.setChecked(False)
        self._cb_tech.setStyleSheet("font-weight: 700; color: #0F172A;")
        t_lay.addWidget(self._cb_tech)

        t_opts = QHBoxLayout()
        t_opts.setSpacing(6)
        self._tech_priority_cb = QComboBox()
        self._tech_priority_cb.addItem("优先经济科技", "economy")
        self._tech_priority_cb.addItem("优先军事科技", "military")
        self._tech_priority_cb.addItem("经济/军事轮流", "cycle")
        self._tech_priority_cb.currentIndexChanged.connect(lambda _i: self._save_user_config())
        self._btn_pick_academy = QPushButton("指定学院（点画面）")
        self._btn_pick_academy.setToolTip("在主城默认视角下点一下你的学院，软件会记住坐标并自动勾选科技研究")
        self._btn_pick_academy.clicked.connect(lambda: self.request_pick_academy.emit())
        self._btn_clear_academy = QPushButton("清")
        self._btn_clear_academy.setFixedWidth(34)
        self._btn_clear_academy.setEnabled(False)
        self._btn_clear_academy.clicked.connect(lambda: self.set_tech_academy_pos(None))
        t_opts.addWidget(self._tech_priority_cb, 1)
        t_opts.addWidget(self._btn_pick_academy, 1)
        t_opts.addWidget(self._btn_clear_academy)
        t_lay.addLayout(t_opts)

        self._academy_pos_lbl = QLabel("未指定学院（点上方按钮并在主城点一下学院）")
        self._academy_pos_lbl.setWordWrap(True)
        self._academy_pos_lbl.setStyleSheet("color: #B45309; font-size: 11px; font-weight: 600; border: none; background: transparent;")
        t_lay.addWidget(self._academy_pos_lbl)

        t_desc = QLabel("自动点学院 → 进目标科技树 → 选当前视野未满级科技（缺前置自动点「GO」，绝不花宝石立即研究，启动后顺手求助）。")
        t_desc.setWordWrap(True)
        t_desc.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        t_lay.addWidget(t_desc)
        vbox.addWidget(t_box)

        # 3c. Troop training (Barracks / Archery Range / Stable / Siege Workshop) - lower priority than upgrades
        tr_box, tr_lay = self._make_task_row_box()
        self._cb_train = QCheckBox("自动造兵（兵营 / 靶场 / 马厩 / 攻城武器厂）")
        self._cb_train.setChecked(False)
        self._cb_train.setStyleSheet("font-weight: 700; color: #0F172A;")
        self._cb_train.stateChanged.connect(lambda _s: self._save_user_config())
        tr_lay.addWidget(self._cb_train)
        tr_row = QHBoxLayout()
        tr_row.setSpacing(8)
        self._train_camp_cbs: dict[str, QCheckBox] = {}
        for key, label in (("barracks", "兵营"), ("archery", "靶场"), ("stable", "马厩"), ("siege", "攻城武器厂")):
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.setStyleSheet("color: #0F172A; font-size: 11px; font-weight: 600;")
            cb.stateChanged.connect(lambda _s: self._save_user_config())
            self._train_camp_cbs[key] = cb
            tr_row.addWidget(cb)
        tr_row.addStretch(1)
        tr_lay.addLayout(tr_row)
        tr_desc = QLabel("在建筑升级之后执行（升级优先）。自动识别各兵营，点击右侧蓝色六边形进入造兵页；按钮被简化模式/聊天栏/底栏遮挡时会先拖动视角避开；正在造兵则跳过，不花宝石。")
        tr_desc.setWordWrap(True)
        tr_desc.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        tr_lay.addWidget(tr_desc)
        vbox.addWidget(tr_box)

        # 4. Quests + Alliance Help + Alliance Help Request + Tutorial (compact checklist)
        d_box, d_lay = self._make_task_row_box()
        self._cb_quests = QCheckBox("自动领取任务奖励 & 每日 5 个活跃宝箱")
        self._cb_quests.setChecked(True)
        self._cb_quests.setStyleSheet("font-weight: 600; color: #1E293B;")
        d_lay.addWidget(self._cb_quests)

        self._cb_alliance = QCheckBox("自动联盟帮助（一键帮盟友加速）")
        self._cb_alliance.setChecked(True)
        self._cb_alliance.setStyleSheet("font-weight: 600; color: #1E293B;")
        d_lay.addWidget(self._cb_alliance)

        self._cb_alliance_request = QCheckBox("自动联盟求助（点主城求助握手气泡 + 升级后求助）")
        self._cb_alliance_request.setChecked(True)
        self._cb_alliance_request.setStyleSheet("font-weight: 600; color: #1E293B;")
        d_lay.addWidget(self._cb_alliance_request)

        self._cb_tavern_recruit = QCheckBox("招募（酒馆免费开宝箱：仅点击蓝色【开启】按钮）")
        self._cb_tavern_recruit.setChecked(True)
        self._cb_tavern_recruit.setStyleSheet("font-weight: 600; color: #1E293B;")
        d_lay.addWidget(self._cb_tavern_recruit)

        self._cb_tutorial = QCheckBox("自动过新手教程（跳过剧情 + 聚光灯高亮）")
        self._cb_tutorial.setChecked(False)
        self._cb_tutorial.setStyleSheet("font-weight: 600; color: #1E293B;")
        d_lay.addWidget(self._cb_tutorial)
        vbox.addWidget(d_box)

        # 5. Cycle & Break settings
        c_row = QHBoxLayout()
        self._cb_loop = QCheckBox("循环运行")
        self._cb_loop.setChecked(True)
        self._cb_loop.setStyleSheet("font-weight: 600; color: #1E293B;")
        self._break_spin = QDoubleSpinBox()
        self._break_spin.setRange(0.2, 60.0)
        self._break_spin.setSingleStep(0.5)
        self._break_spin.setValue(2.0)
        self._break_spin.setPrefix("每轮休息 ")
        self._break_spin.setSuffix(" 分钟")
        c_row.addWidget(self._cb_loop)
        c_row.addWidget(self._break_spin, 1)
        vbox.addLayout(c_row)

        guard_lbl = QLabel("安全守护已常驻开启：遇到人机验证弹窗立即暂停响铃，自动拦截退出游戏弹窗。")
        guard_lbl.setWordWrap(True)
        guard_lbl.setStyleSheet("color: #475569; font-size: 11px; border: none; background: transparent;")
        vbox.addWidget(guard_lbl)

        return card

    def _build_optional_recorder_card(self) -> QWidget:
        card, vbox = self._make_card("可选", "自定义示范录制（补充其他操作）")

        self._btn_record = QPushButton("● 开始示范录制（亲自操作一遍）")
        self._btn_record.setMinimumHeight(32)
        self._btn_record.clicked.connect(lambda: self.request_toggle_record.emit())
        vbox.addWidget(self._btn_record)

        self._rec_active_box = QWidget()
        rec_lay = QVBoxLayout(self._rec_active_box)
        rec_lay.setContentsMargins(0, 0, 0, 0)
        rec_lay.setSpacing(4)
        self._rec_list = QListWidget()
        self._rec_list.setFixedHeight(80)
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

        self._rec_combo = QComboBox()
        vbox.addWidget(self._rec_combo)

        play_row = QHBoxLayout()
        play_row.setSpacing(4)
        self._rec_loop_cb = QComboBox()
        self._rec_loop_cb.addItem("无限循环", 0)
        self._rec_loop_cb.addItem("只跑 1 次", 1)
        self._rec_loop_cb.addItem("循环 3 次", 3)
        self._rec_loop_cb.addItem("循环 5 次", 5)
        self._rec_loop_cb.setFixedWidth(88)
        self._btn_play_rec = QPushButton("▶ 回放")
        self._btn_play_rec.clicked.connect(self._on_play_recorded_clicked)
        self._btn_del_rec = QPushButton("删")
        self._btn_del_rec.setFixedWidth(32)
        self._btn_del_rec.clicked.connect(self._on_delete_recorded_clicked)
        play_row.addWidget(self._rec_loop_cb)
        play_row.addWidget(self._btn_play_rec, 1)
        play_row.addWidget(self._btn_del_rec)
        vbox.addLayout(play_row)
        return card

    def _build_step3_footer(self) -> QWidget:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._btn_start_stop = QPushButton("▶ 第 3 步：开始全自动挂机")
        self._btn_start_stop.setObjectName("successBtn")
        self._btn_start_stop.setMinimumHeight(44)
        self._btn_start_stop.setStyleSheet("font-size: 15px; font-weight: 700;")
        self._btn_start_stop.clicked.connect(self._on_start_stop_clicked)

        self._btn_pause = QPushButton("暂停")
        self._btn_pause.setObjectName("warnBtn")
        self._btn_pause.setMinimumHeight(44)
        self._btn_pause.setFixedWidth(72)
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(lambda: self.request_pause.emit())

        row.addWidget(self._btn_start_stop, 1)
        row.addWidget(self._btn_pause)
        lay.addLayout(row)

        self._live_hint_lbl = QLabel("提示：连上 MuMu 并勾选任务后，点绿色按钮即可全自动循环。")
        self._live_hint_lbl.setWordWrap(True)
        self._live_hint_lbl.setStyleSheet("color: #475569; font-size: 12px; border: none; background: transparent;")
        lay.addWidget(self._live_hint_lbl)
        return box

    # =========================================================================
    # Config & State Helpers
    # =========================================================================

    def build_rok_config(self) -> RoKConfig:
        positions = list(self._upgrade_building_positions)
        return RoKConfig(
            enable_tutorial=self._cb_tutorial.isChecked(),
            enable_gather=self._cb_gather.isChecked(),
            gather_mode=str(self._gather_mode_cb.currentData() or "by_type"),
            gather_resource=str(self._gather_res_cb.currentData() or "cycle"),
            gather_rounds=int(self._gather_rounds_spin.value()),
            gather_level=int(self._gather_level_cb.currentData() or 0),
            gather_max_march_minutes=float(self._gather_max_march_spin.value()),
            enable_barbarians=self._cb_barb.isChecked(),
            barbarian_rounds=int(self._barb_rounds_spin.value()),
            enable_upgrade=self._cb_upgrade.isChecked(),
            upgrade_attempts=int(self._upgrade_queues_spin.value()),
            upgrade_building_pos=positions[0] if positions else None,
            upgrade_building_positions=positions,
            upgrade_auto_scan=self._cb_upgrade_auto_scan.isChecked(),
            enable_tech=self._cb_tech.isChecked(),
            enable_train=self._cb_train.isChecked(),
            train_camps=tuple(k for k, cb in self._train_camp_cbs.items() if cb.isChecked()),
            tech_priority=str(self._tech_priority_cb.currentData() or "economy"),
            tech_academy_pos=self._tech_academy_pos,
            enable_quests=self._cb_quests.isChecked(),
            enable_alliance_help=self._cb_alliance.isChecked(),
            enable_alliance_request=self._cb_alliance_request.isChecked(),
            enable_tavern_recruit=self._cb_tavern_recruit.isChecked(),
            enable_profile_sync=self._cb_profile_sync.isChecked(),
            enable_city_collect=self._cb_city_collect.isChecked(),
            loop_forever=self._cb_loop.isChecked(),
            break_minutes=float(self._break_spin.value()),
        )

    def upgrade_building_positions(self) -> list[tuple[int, int]]:
        return list(self._upgrade_building_positions)

    def set_tech_academy_pos(
        self, pos: Optional[tuple[int, int]], persist: bool = True, auto_enable: bool = False
    ) -> None:
        self._tech_academy_pos = (int(pos[0]), int(pos[1])) if pos is not None else None
        if self._tech_academy_pos is not None:
            ax, ay = self._tech_academy_pos
            self._academy_pos_lbl.setText(f"✓ 已指定学院 ({ax}, {ay})")
            self._academy_pos_lbl.setStyleSheet("color: #047857; font-size: 11px; font-weight: 700; border: none; background: transparent;")
            self._btn_pick_academy.setText("重选学院")
            self._btn_clear_academy.setEnabled(True)
            if auto_enable:
                self._cb_tech.setChecked(True)
        else:
            self._academy_pos_lbl.setText("未指定学院（点上方按钮并在主城点一下学院）")
            self._academy_pos_lbl.setStyleSheet("color: #B45309; font-size: 11px; font-weight: 600; border: none; background: transparent;")
            self._btn_pick_academy.setText("指定学院（点画面）")
            self._btn_clear_academy.setEnabled(False)
        if persist:
            self._save_user_config()

    def _refresh_building_pos_label(self) -> None:
        positions = self._upgrade_building_positions
        has_items = bool(positions)
        self._btn_undo_building.setEnabled(has_items)
        self._btn_clear_buildings.setEnabled(has_items)
        if has_items:
            parts = [
                f"#{i + 1}{'主城' if i == 0 else ''}({x},{y})"
                for i, (x, y) in enumerate(positions)
            ]
            self._building_pos_lbl.setText(f"✓ 优先列表 ({len(positions)} 座)：" + " → ".join(parts))
            self._building_pos_lbl.setStyleSheet("color: #047857; font-size: 11px; font-weight: 700; border: none; background: transparent;")
        elif self._cb_upgrade_auto_scan.isChecked():
            self._building_pos_lbl.setText("未指定优先建筑（将自动按网格巡检当前主城视野内建筑）")
            self._building_pos_lbl.setStyleSheet("color: #1D4ED8; font-size: 11px; font-weight: 600; border: none; background: transparent;")
        else:
            self._building_pos_lbl.setText("未指定（请点上方按钮选择建筑，或勾选下方自动巡检）")
            self._building_pos_lbl.setStyleSheet("color: #B45309; font-size: 11px; font-weight: 600; border: none; background: transparent;")

    def set_upgrade_building_positions(self, positions: list[tuple[int, int]], persist: bool = True) -> None:
        deduped: list[tuple[int, int]] = []
        for raw in positions:
            pt = (int(raw[0]), int(raw[1]))
            if pt not in deduped:
                deduped.append(pt)
        self._upgrade_building_positions = deduped
        self._refresh_building_pos_label()
        if persist:
            self._save_user_config()

    def set_upgrade_building_pos(self, pos: Optional[tuple[int, int]], persist: bool = True) -> None:
        if pos is not None:
            self.set_upgrade_building_positions([(int(pos[0]), int(pos[1]))], persist=persist)
        else:
            self.set_upgrade_building_positions([], persist=persist)

    def add_upgrade_building_pos(self, pos: tuple[int, int], persist: bool = True) -> tuple[int, bool]:
        """Append a building coordinate, or update an existing slot if within 20px."""
        pt = (int(pos[0]), int(pos[1]))
        for idx, (ex, ey) in enumerate(self._upgrade_building_positions):
            if abs(ex - pt[0]) <= 20 and abs(ey - pt[1]) <= 20:
                self._upgrade_building_positions[idx] = pt
                self._refresh_building_pos_label()
                if persist:
                    self._save_user_config()
                return idx + 1, True
        self._upgrade_building_positions.append(pt)
        self._refresh_building_pos_label()
        if persist:
            self._save_user_config()
        return len(self._upgrade_building_positions), False

    def pop_upgrade_building_pos(self) -> None:
        if self._upgrade_building_positions:
            self._upgrade_building_positions.pop()
            self._refresh_building_pos_label()
            self._save_user_config()

    def clear_upgrade_building_positions(self) -> None:
        self._upgrade_building_positions = []
        self._refresh_building_pos_label()
        self._save_user_config()

    def _on_gather_mode_changed(self) -> None:
        is_by_type = (self._gather_mode_cb.currentData() or "by_type") == "by_type"
        self._gather_res_cb.setEnabled(is_by_type)
        self._gather_level_cb.setEnabled(is_by_type)
        self._save_user_config()

    def _on_clear_recorded_buildings_clicked(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from autopilot.rok.profile import ProfileStore

        reply = QMessageBox.question(
            self,
            "确认清除建筑坐标",
            "确定要清除所有已记录的建筑坐标吗？\n（执政官 ID/名字会保留，下次启动挂机时将重新定位。）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        store = ProfileStore("workflows/rok_profiles.json")
        store.clear_buildings(key=None)
        self.clear_upgrade_building_positions()
        self.set_tech_academy_pos(None, persist=True)
        self.clear_recorded_buildings_requested.emit()
        self.set_live_hint("已清除全部已记录建筑坐标，下次运行将重新扫描。")

    def _load_user_config(self) -> None:
        if not self._user_cfg_path.is_file():
            return
        try:
            data = json.loads(self._user_cfg_path.read_text(encoding="utf-8"))
            raw_list = data.get("upgrade_building_positions")
            if isinstance(raw_list, list):
                pts = [
                    (int(p[0]), int(p[1]))
                    for p in raw_list
                    if isinstance(p, list) and len(p) == 2
                ]
                self.set_upgrade_building_positions(pts, persist=False)
            else:
                pos = data.get("upgrade_building_pos")
                if isinstance(pos, list) and len(pos) == 2:
                    self.set_upgrade_building_pos((int(pos[0]), int(pos[1])), persist=False)
            queues = data.get("upgrade_queues")
            if isinstance(queues, int) and 1 <= queues <= 2:
                self._upgrade_queues_spin.blockSignals(True)
                self._upgrade_queues_spin.setValue(queues)
                self._upgrade_queues_spin.blockSignals(False)
            auto_scan = data.get("upgrade_auto_scan")
            if isinstance(auto_scan, bool):
                self._cb_upgrade_auto_scan.blockSignals(True)
                self._cb_upgrade_auto_scan.setChecked(auto_scan)
                self._cb_upgrade_auto_scan.blockSignals(False)
                self._refresh_building_pos_label()
            if isinstance(data.get("enable_train"), bool):
                self._cb_train.blockSignals(True)
                self._cb_train.setChecked(data["enable_train"])
                self._cb_train.blockSignals(False)
            camps = data.get("train_camps")
            if isinstance(camps, list):
                for k, cb in self._train_camp_cbs.items():
                    cb.blockSignals(True)
                    cb.setChecked(k in camps)
                    cb.blockSignals(False)
            acad = data.get("tech_academy_pos")
            if isinstance(acad, list) and len(acad) == 2:
                self.set_tech_academy_pos((int(acad[0]), int(acad[1])), persist=False)
            prio = data.get("tech_priority")
            if isinstance(prio, str):
                idx = self._tech_priority_cb.findData(prio)
                if idx >= 0:
                    self._tech_priority_cb.blockSignals(True)
                    self._tech_priority_cb.setCurrentIndex(idx)
                    self._tech_priority_cb.blockSignals(False)
            g_lv = data.get("gather_level")
            if isinstance(g_lv, int):
                idx = self._gather_level_cb.findData(g_lv)
                if idx >= 0:
                    self._gather_level_cb.blockSignals(True)
                    self._gather_level_cb.setCurrentIndex(idx)
                    self._gather_level_cb.blockSignals(False)
            g_max_m = data.get("gather_max_march_minutes")
            if isinstance(g_max_m, (int, float)) and 0 <= int(g_max_m) <= 15:
                self._gather_max_march_spin.blockSignals(True)
                self._gather_max_march_spin.setValue(int(g_max_m))
                self._gather_max_march_spin.blockSignals(False)
            if isinstance(data.get("enable_profile_sync"), bool):
                self._cb_profile_sync.blockSignals(True)
                self._cb_profile_sync.setChecked(data["enable_profile_sync"])
                self._cb_profile_sync.blockSignals(False)
            if isinstance(data.get("enable_city_collect"), bool):
                self._cb_city_collect.blockSignals(True)
                self._cb_city_collect.setChecked(data["enable_city_collect"])
                self._cb_city_collect.blockSignals(False)
            g_mode = data.get("gather_mode")
            if isinstance(g_mode, str):
                idx = self._gather_mode_cb.findData(g_mode)
                if idx >= 0:
                    self._gather_mode_cb.blockSignals(True)
                    self._gather_mode_cb.setCurrentIndex(idx)
                    self._gather_mode_cb.blockSignals(False)
                    is_by_type = g_mode == "by_type"
                    self._gather_res_cb.setEnabled(is_by_type)
                    self._gather_level_cb.setEnabled(is_by_type)
        except Exception:
            pass

    def _save_user_config(self) -> None:
        try:
            self._user_cfg_path.parent.mkdir(parents=True, exist_ok=True)
            positions = [[x, y] for x, y in self._upgrade_building_positions]
            payload = {
                "upgrade_building_positions": positions,
                "upgrade_building_pos": positions[0] if positions else None,
                "upgrade_queues": int(self._upgrade_queues_spin.value()),
                "upgrade_auto_scan": bool(self._cb_upgrade_auto_scan.isChecked()),
                "tech_academy_pos": list(self._tech_academy_pos)
                if self._tech_academy_pos is not None
                else None,
                "tech_priority": str(self._tech_priority_cb.currentData() or "economy"),
                "enable_train": bool(self._cb_train.isChecked()),
                "train_camps": [k for k, cb in self._train_camp_cbs.items() if cb.isChecked()],
                "gather_mode": str(self._gather_mode_cb.currentData() or "by_type"),
                "gather_level": int(self._gather_level_cb.currentData() or 0),
                "gather_max_march_minutes": int(self._gather_max_march_spin.value()),
                "enable_profile_sync": bool(self._cb_profile_sync.isChecked()),
                "enable_city_collect": bool(self._cb_city_collect.isChecked()),
            }
            self._user_cfg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _on_start_stop_clicked(self) -> None:
        if self._running:
            self.request_start_stop_rok.emit(None)
        else:
            self.request_start_stop_rok.emit(self.build_rok_config())

    def set_connection_state(self, connected: bool, label: str = "") -> None:
        if connected:
            self._conn_status_lbl.setText(f"● 已连接：{label}")
            self._conn_status_lbl.setStyleSheet("color: #047857; font-size: 12px; font-weight: 600; border: none; background: transparent;")
            self._btn_connect_mumu.setText("重新扫描连接 MuMu")
        else:
            self._conn_status_lbl.setText("● 尚未连接模拟器")
            self._conn_status_lbl.setStyleSheet("color: #475569; font-size: 12px; border: none; background: transparent;")
            self._btn_connect_mumu.setText("一键连接 MuMu 模拟器")

    def set_running_state(self, running: bool, paused: bool = False) -> None:
        self._running = running
        if running:
            self._btn_start_stop.setText("⏹ 停止挂机")
            self._btn_start_stop.setObjectName("dangerBtn")
            self._btn_pause.setEnabled(True)
            self._btn_pause.setText("继续" if paused else "暂停")
            self._live_hint_lbl.setText("已暂停，点击【继续】恢复运行。" if paused else "正在全自动运行任务中...")
        else:
            self._btn_start_stop.setText("▶ 第 3 步：开始全自动挂机")
            self._btn_start_stop.setObjectName("successBtn")
            self._btn_pause.setEnabled(False)
            self._btn_pause.setText("暂停")
            self._live_hint_lbl.setText("已就绪，勾选任务后点击绿色按钮即可启动。")
        self._btn_start_stop.style().unpolish(self._btn_start_stop)
        self._btn_start_stop.style().polish(self._btn_start_stop)

    def set_live_hint(self, text: str, color: str = "#1D4ED8") -> None:
        self._live_hint_lbl.setText(text)
        self._live_hint_lbl.setStyleSheet(f"color: {color}; font-size: 12px; border: none; background: transparent;")

    def set_recording_state(self, recording: bool, step_count: int = 0) -> None:
        self._recording = recording
        self._rec_active_box.setVisible(recording)
        if recording:
            self._btn_record.setText(f"■ 结束录制并保存（已学 {step_count} 步）")
            self._btn_record.setObjectName("successBtn")
            self._btn_play_rec.setEnabled(False)
        else:
            self._btn_record.setText("● 开始示范录制（亲自操作一遍）")
            self._btn_record.setObjectName("")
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
            self._rec_combo.addItem("（暂无自定义录制任务）", "")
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

    # Compatibility no-ops for Pro Mode sync calls
    def sync_module_checkboxes(self, _category_states: dict[str, bool]) -> None:
        pass

    def set_taught_count(self, _count: int) -> None:
        pass

    def refresh_template_statuses(self) -> None:
        pass
