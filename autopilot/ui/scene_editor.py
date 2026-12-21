"""Visual property inspector for Game Scene State Machine rules and multi-feature conditions."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from autopilot.models import Rect, UIElement
from autopilot.scene.schema import (
    ACTION_MODES,
    RULE_CATEGORIES,
    FeatureCondition,
    SceneRule,
)
from autopilot.workflow.schema import STEP_CATALOG, create_default_step


class SceneRuleEditorWidget(QWidget):
    """Right-hand inspector panel for editing a SceneRule's features and triggered action."""

    rule_changed = Signal(object)  # SceneRule
    request_canvas_mode = Signal(str)  # "crop_template" | "pick_roi" | "pick_color" | "inspect_ui" | "pick_point"
    request_test_rule = Signal(object)  # SceneRule
    request_identify_all = Signal()

    def __init__(self, base_dir: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.base_dir = base_dir
        self._rule: Optional[SceneRule] = None
        self._selected_cond_idx: int = -1
        self._color_anchor_xy: Optional[tuple[int, int]] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        self._header = QLabel("界面规则编辑器")
        self._header.setObjectName("sectionTitle")
        outer.addWidget(self._header)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self._scroll, 1)

        self._body = QWidget()
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(8)
        self._layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        self._scroll.setWidget(self._body)

        # Action footer
        footer = QHBoxLayout()
        self._btn_test = QPushButton("测试此规则")
        self._btn_test.setObjectName("primaryBtn")
        self._btn_test.clicked.connect(self._on_test_rule)

        self._btn_identify = QPushButton("识别当前界面")
        self._btn_identify.setObjectName("successBtn")
        self._btn_identify.clicked.connect(lambda: self.request_identify_all.emit())

        footer.addWidget(self._btn_test)
        footer.addWidget(self._btn_identify)
        outer.addLayout(footer)

        self.set_rule(None)

    def current_rule(self) -> Optional[SceneRule]:
        return self._rule

    def _clear_layout(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def set_rule(self, rule: Optional[SceneRule], selected_cond_idx: int = 0) -> None:
        self._rule = rule
        self._color_anchor_xy = None
        self._clear_layout()

        if rule is None:
            self._header.setText("界面规则编辑器")
            hint = QLabel("在左侧【界面状态机】中选择或新建一条界面规则，配置识别特征与自动操作。")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #64748B; padding: 12px;")
            self._layout.addWidget(hint)
            self._layout.addStretch(1)
            self._btn_test.setEnabled(False)
            return

        self._header.setText(f"界面规则 · P{rule.priority} {rule.name}")
        self._btn_test.setEnabled(True)

        if rule.conditions:
            self._selected_cond_idx = max(0, min(len(rule.conditions) - 1, selected_cond_idx))
        else:
            self._selected_cond_idx = -1

        self._build_basic_group(rule)
        self._build_conditions_group(rule)
        self._build_action_group(rule)
        self._layout.addStretch(1)

    # =========================================================================
    # Group 1: Basic Rule Metadata
    # =========================================================================

    def _build_basic_group(self, rule: SceneRule) -> None:
        box = QGroupBox("1. 界面基础设置")
        form = QFormLayout(box)
        form.setSpacing(6)

        name_ed = QLineEdit(rule.name)
        name_ed.textChanged.connect(lambda v: self._update_rule_attr("name", v))
        form.addRow("界面名称", name_ed)

        cat_cb = QComboBox()
        cat_cb.setEditable(True)
        for c in RULE_CATEGORIES:
            cat_cb.addItem(c)
        cat_cb.setCurrentText(rule.category)
        cat_cb.currentTextChanged.connect(lambda v: self._update_rule_attr("category", v))
        form.addRow("规则分类", cat_cb)

        prio_row = QHBoxLayout()
        prio = QSpinBox()
        prio.setRange(0, 999)
        prio.setValue(rule.priority)
        prio.setToolTip("数值越大越优先判定，例如弹窗设 100，收菜设 60，刷野设 30")
        prio.valueChanged.connect(lambda v: self._update_rule_attr("priority", int(v)))

        enabled_cb = QCheckBox("启用")
        enabled_cb.setChecked(rule.enabled)
        enabled_cb.toggled.connect(lambda v: self._update_rule_attr("enabled", v))

        prio_row.addWidget(prio, 1)
        prio_row.addWidget(enabled_cb)
        form.addRow("优先级", prio_row)

        guard_row = QHBoxLayout()
        cd = QDoubleSpinBox()
        cd.setRange(0.0, 3600.0)
        cd.setSingleStep(0.5)
        cd.setPrefix("冷却:")
        cd.setSuffix("s")
        cd.setValue(rule.cooldown_sec)
        cd.valueChanged.connect(lambda v: self._update_rule_attr("cooldown_sec", float(v)))

        max_t = QSpinBox()
        max_t.setRange(0, 10000)
        max_t.setPrefix("上限:")
        max_t.setSpecialValueText("次数不限")
        max_t.setValue(rule.max_triggers)
        max_t.valueChanged.connect(lambda v: self._update_rule_attr("max_triggers", int(v)))

        guard_row.addWidget(cd)
        guard_row.addWidget(max_t)
        form.addRow("防抖与次数", guard_row)

        self._layout.addWidget(box)

    # =========================================================================
    # Group 2: Recognition Feature Conditions
    # =========================================================================

    def _build_conditions_group(self, rule: SceneRule) -> None:
        box = QGroupBox("2. 界面识别特征")
        vbox = QVBoxLayout(box)
        vbox.setSpacing(6)
        vbox.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)

        logic_row = QHBoxLayout()
        logic_row.addWidget(QLabel("组合逻辑:"))
        logic_cb = QComboBox()
        logic_cb.addItem("全部满足 (AND · 精准防误判)", "all")
        logic_cb.addItem("任一满足 (OR · 多形态兼容)", "any")
        logic_cb.setCurrentIndex(0 if rule.match_logic == "all" else 1)
        logic_cb.currentIndexChanged.connect(lambda i: self._update_rule_attr("match_logic", logic_cb.itemData(i)))
        logic_row.addWidget(logic_cb, 1)
        vbox.addLayout(logic_row)

        # Quick add condition buttons (2 neat rows)
        add_row1 = QHBoxLayout()
        add_row1.setSpacing(4)
        for ctype, label in [("image", "+找图"), ("color", "+找色"), ("ocr", "+OCR"), ("ui", "+控件")]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, t=ctype: self._add_condition(t))
            add_row1.addWidget(b)
        vbox.addLayout(add_row1)

        add_row2 = QHBoxLayout()
        add_row2.setSpacing(4)
        for ctype, label in [("spotlight", "+聚光灯高亮"), ("motion", "+动态引导帧差")]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, t=ctype: self._add_condition(t))
            add_row2.addWidget(b)
        btn_del = QPushButton("删特征")
        btn_del.clicked.connect(self._delete_selected_condition)
        add_row2.addWidget(btn_del)
        vbox.addLayout(add_row2)

        # Condition list
        self._cond_list = QListWidget()
        self._cond_list.setFixedHeight(62)
        for idx, c in enumerate(rule.conditions):
            self._cond_list.addItem(f"#{idx + 1} {c.summary()}")
        if 0 <= self._selected_cond_idx < len(rule.conditions):
            self._cond_list.setCurrentRow(self._selected_cond_idx)
        self._cond_list.currentRowChanged.connect(self._on_cond_selected)
        vbox.addWidget(self._cond_list)

        # Selected condition detail form
        self._cond_detail_host = QWidget()
        self._cond_form = QFormLayout(self._cond_detail_host)
        self._cond_form.setContentsMargins(2, 6, 2, 4)
        self._cond_form.setSpacing(6)
        self._cond_form.setSizeConstraint(QFormLayout.SizeConstraint.SetMinAndMaxSize)
        vbox.addWidget(self._cond_detail_host)

        self._populate_condition_form()
        self._layout.addWidget(box)

    def _current_condition(self) -> Optional[FeatureCondition]:
        if self._rule is None:
            return None
        if 0 <= self._selected_cond_idx < len(self._rule.conditions):
            return self._rule.conditions[self._selected_cond_idx]
        return None

    def _on_cond_selected(self, row: int) -> None:
        self._selected_cond_idx = row
        self._color_anchor_xy = None
        self._populate_condition_form()

    def _populate_condition_form(self) -> None:
        while self._cond_form.rowCount() > 0:
            self._cond_form.removeRow(0)

        cond = self._current_condition()
        if cond is None:
            lbl = QLabel("请点击上方按钮添加至少 1 项界面特征。")
            lbl.setStyleSheet("color: #64748B;")
            self._cond_form.addRow(lbl)
            return

        neg_cb = QCheckBox("取反（此特征必须不存在）")
        neg_cb.setChecked(cond.negate)
        neg_cb.toggled.connect(lambda v: self._update_cond_negate(v))
        self._cond_form.addRow("条件取反", neg_cb)

        p = cond.params
        if cond.type == "image":
            tpl_box = QVBoxLayout()
            tpl_box.setSpacing(4)
            ed = QLineEdit(str(p.get("template_path", "")))
            ed.setPlaceholderText("assets/templates/xxx.png")
            ed.textChanged.connect(lambda v: self._update_cond_param("template_path", v))

            btns = QHBoxLayout()
            b_browse = QPushButton("浏览")
            b_browse.clicked.connect(lambda: self._browse_template(ed))
            b_crop = QPushButton("屏幕框选截图")
            b_crop.setObjectName("primaryBtn")
            b_crop.clicked.connect(lambda: self.request_canvas_mode.emit("crop_template"))
            btns.addWidget(b_browse)
            btns.addWidget(b_crop, 1)

            tpl_box.addWidget(ed)
            tpl_box.addLayout(btns)
            self._cond_form.addRow("模板图片", tpl_box)

            preview = QLabel()
            preview.setFixedHeight(52)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setStyleSheet("background: #0D1017; border: 1px solid #283044; border-radius: 4px;")
            self._load_preview(preview, str(p.get("template_path", "")))
            self._cond_form.addRow("预览", preview)

            thr = QDoubleSpinBox()
            thr.setRange(0.1, 1.0)
            thr.setSingleStep(0.02)
            thr.setValue(float(p.get("threshold", 0.82)))
            thr.valueChanged.connect(lambda v: self._update_cond_param("threshold", float(v)))
            self._cond_form.addRow("相似度", thr)

            opt_row = QHBoxLayout()
            g_cb = QCheckBox("灰度")
            g_cb.setChecked(bool(p.get("grayscale", False)))
            g_cb.toggled.connect(lambda v: self._update_cond_param("grayscale", v))
            ms_cb = QCheckBox("多尺度")
            ms_cb.setChecked(bool(p.get("multi_scale", False)))
            ms_cb.toggled.connect(lambda v: self._update_cond_param("multi_scale", v))
            opt_row.addWidget(g_cb)
            opt_row.addWidget(ms_cb)
            self._cond_form.addRow("选项", opt_row)
            self._add_cond_roi_row(cond)

        elif cond.type == "color":
            row = QHBoxLayout()
            hex_val = str(p.get("anchor_hex", "#E53935"))
            swatch = QLabel("  ")
            swatch.setFixedSize(20, 20)
            swatch.setStyleSheet(f"background:{hex_val}; border:1px solid #94A3B8; border-radius:3px;")
            ed = QLineEdit(hex_val)
            ed.textChanged.connect(lambda v: self._update_cond_param("anchor_hex", v.upper()))
            b_pick = QPushButton("屏幕取色")
            b_pick.setObjectName("primaryBtn")
            b_pick.clicked.connect(self._start_color_pick)
            row.addWidget(swatch)
            row.addWidget(ed, 1)
            row.addWidget(b_pick)
            self._cond_form.addRow("基准颜色", row)

            tol = QSpinBox()
            tol.setRange(0, 128)
            tol.setValue(int(p.get("tolerance", 15)))
            tol.valueChanged.connect(lambda v: self._update_cond_param("tolerance", int(v)))
            self._cond_form.addRow("色差容忍", tol)

            offs = p.get("offsets") or []
            off_lbl = QLabel(f"已记录 {len(offs)} 个相对偏移点")
            off_lbl.setStyleSheet("color: #94A3B8;")
            b_clr = QPushButton("清空")
            b_clr.setFixedWidth(48)
            b_clr.clicked.connect(lambda: (self._update_cond_param("offsets", []), self._populate_condition_form()))
            o_row = QHBoxLayout()
            o_row.addWidget(off_lbl, 1)
            o_row.addWidget(b_clr)
            self._cond_form.addRow("多点偏移", o_row)
            self._add_cond_roi_row(cond)

        elif cond.type == "ocr":
            ed = QLineEdit(str(p.get("query", "")))
            ed.setPlaceholderText("界面关键文字，如 HARVEST / 领取")
            ed.textChanged.connect(lambda v: self._update_cond_param("query", v))
            self._cond_form.addRow("识别文字", ed)

            m_cb = QComboBox()
            m_cb.addItem("包含 (contains)", "contains")
            m_cb.addItem("精确 (exact)", "exact")
            m_cb.addItem("正则 (regex)", "regex")
            m_cb.setCurrentIndex(max(0, m_cb.findData(p.get("match_mode", "contains"))))
            m_cb.currentIndexChanged.connect(lambda i: self._update_cond_param("match_mode", m_cb.itemData(i)))
            self._cond_form.addRow("匹配模式", m_cb)
            self._add_cond_roi_row(cond)

        elif cond.type == "ui":
            b_ui = QPushButton("从 ADB 控件树拾取")
            b_ui.setObjectName("primaryBtn")
            b_ui.clicked.connect(lambda: self.request_canvas_mode.emit("inspect_ui"))
            self._cond_form.addRow("可视化拾取", b_ui)

            for k, lbl in [("text", "精确Text"), ("text_contains", "包含Text"), ("resource_id", "Resource ID")]:
                ed = QLineEdit(str(p.get(k, "")))
                ed.textChanged.connect(lambda v, key=k: self._update_cond_param(key, v))
                self._cond_form.addRow(lbl, ed)

        elif cond.type == "spotlight":
            dim_r = QDoubleSpinBox()
            dim_r.setRange(0.20, 0.95)
            dim_r.setSingleStep(0.05)
            dim_r.setValue(float(p.get("min_dim_ratio", 0.45)))
            dim_r.setToolTip("全屏变暗像素占比达到此值时才判定为聚光灯教程界面")
            dim_r.valueChanged.connect(lambda v: self._update_cond_param("min_dim_ratio", float(v)))
            self._cond_form.addRow("暗背景占比", dim_r)

            br = QSpinBox()
            br.setRange(80, 250)
            br.setValue(int(p.get("bright_threshold", 135)))
            br.valueChanged.connect(lambda v: self._update_cond_param("bright_threshold", int(v)))
            self._cond_form.addRow("高亮亮度阈值", br)

            min_a = QSpinBox()
            min_a.setRange(100, 50000)
            min_a.setSingleStep(200)
            min_a.setSuffix(" px²")
            min_a.setValue(int(p.get("min_area", 800)))
            min_a.valueChanged.connect(lambda v: self._update_cond_param("min_area", int(v)))
            self._cond_form.addRow("最小高亮面积", min_a)
            self._add_cond_roi_row(cond)

        elif cond.type == "motion":
            iv = QDoubleSpinBox()
            iv.setRange(0.08, 2.0)
            iv.setSingleStep(0.05)
            iv.setSuffix(" s")
            iv.setValue(float(p.get("interval_sec", 0.25)))
            iv.valueChanged.connect(lambda v: self._update_cond_param("interval_sec", float(v)))
            self._cond_form.addRow("双帧间隔", iv)

            dt = QSpinBox()
            dt.setRange(5, 120)
            dt.setValue(int(p.get("diff_threshold", 24)))
            dt.valueChanged.connect(lambda v: self._update_cond_param("diff_threshold", int(v)))
            self._cond_form.addRow("像素变化阈值", dt)

            min_a = QSpinBox()
            min_a.setRange(50, 20000)
            min_a.setSingleStep(100)
            min_a.setSuffix(" px²")
            min_a.setValue(int(p.get("min_area", 180)))
            min_a.valueChanged.connect(lambda v: self._update_cond_param("min_area", int(v)))
            self._cond_form.addRow("最小变化面积", min_a)
            self._add_cond_roi_row(cond)

    def _add_cond_roi_row(self, cond: FeatureCondition) -> None:
        roi_val = cond.params.get("roi")
        txt = ",".join(str(x) for x in roi_val) if isinstance(roi_val, list) and len(roi_val) == 4 else ""
        row = QHBoxLayout()
        ed = QLineEdit(txt)
        ed.setPlaceholderText("全屏 (或 x,y,w,h)")

        def _parse(v: str) -> None:
            v = v.strip()
            if not v:
                self._update_cond_param("roi", None)
                return
            parts = [x.strip() for x in v.split(",")]
            if len(parts) == 4 and all(x.lstrip("-").isdigit() for x in parts):
                self._update_cond_param("roi", [int(x) for x in parts])

        ed.textChanged.connect(_parse)
        b_pick = QPushButton("框选")
        b_pick.clicked.connect(lambda: self.request_canvas_mode.emit("pick_roi"))
        b_clr = QPushButton("清")
        b_clr.setFixedWidth(30)
        b_clr.clicked.connect(lambda: (ed.clear(), self._update_cond_param("roi", None)))
        row.addWidget(ed, 1)
        row.addWidget(b_pick)
        row.addWidget(b_clr)
        self._cond_form.addRow("区域 ROI", row)

    # =========================================================================
    # Group 3: Action Configuration
    # =========================================================================

    def _build_action_group(self, rule: SceneRule) -> None:
        box = QGroupBox("3. 识别后执行的操作")
        form = QFormLayout(box)
        form.setSpacing(6)

        act_cb = QComboBox()
        for k, label in ACTION_MODES.items():
            act_cb.addItem(label, k)
        act_cb.setCurrentIndex(max(0, act_cb.findData(rule.action_mode)))

        def _on_mode(i: int) -> None:
            self._update_rule_attr("action_mode", act_cb.itemData(i))
            self.set_rule(rule, self._selected_cond_idx)

        act_cb.currentIndexChanged.connect(_on_mode)
        form.addRow("动作模式", act_cb)

        if rule.action_mode == "click_matched":
            off_row = QHBoxLayout()
            ox = QSpinBox()
            ox.setRange(-500, 500)
            ox.setPrefix("X:")
            ox.setValue(rule.click_offset_x)
            ox.valueChanged.connect(lambda v: self._update_rule_attr("click_offset_x", int(v)))
            oy = QSpinBox()
            oy.setRange(-500, 500)
            oy.setPrefix("Y:")
            oy.setValue(rule.click_offset_y)
            oy.valueChanged.connect(lambda v: self._update_rule_attr("click_offset_y", int(v)))
            off_row.addWidget(ox)
            off_row.addWidget(oy)
            form.addRow("点击偏移", off_row)

            jit = QSpinBox()
            jit.setRange(0, 50)
            jit.setSuffix(" px")
            jit.setValue(rule.jitter)
            jit.valueChanged.connect(lambda v: self._update_rule_attr("jitter", int(v)))
            form.addRow("随机抖动", jit)

        elif rule.action_mode == "steps":
            sub_box = QVBoxLayout()
            sub_list = QListWidget()
            sub_list.setMaximumHeight(95)
            for idx, st in enumerate(rule.steps):
                sub_list.addItem(f"{idx + 1}. {st.name} · {st.brief_description()}")
            sub_box.addWidget(sub_list)

            btn_row = QHBoxLayout()
            b_add = QPushButton("+ 添加动作")
            b_add.clicked.connect(lambda: self._add_action_step(rule))
            b_del = QPushButton("删除选中")
            b_del.clicked.connect(lambda: self._del_action_step(rule, sub_list.currentRow()))
            btn_row.addWidget(b_add)
            btn_row.addWidget(b_del)
            sub_box.addLayout(btn_row)
            form.addRow("动作序列", sub_box)

        delay = QDoubleSpinBox()
        delay.setRange(0.0, 60.0)
        delay.setSingleStep(0.1)
        delay.setSuffix(" s")
        delay.setValue(rule.delay_after_sec)
        delay.valueChanged.connect(lambda v: self._update_rule_attr("delay_after_sec", float(v)))
        form.addRow("动作后等待", delay)

        self._layout.addWidget(box)

    # =========================================================================
    # Mutators & ScreenCanvas Pick Receivers
    # =========================================================================

    def _update_rule_attr(self, attr: str, value) -> None:
        if self._rule is None:
            return
        setattr(self._rule, attr, value)
        self._header.setText(f"界面规则 · P{self._rule.priority} {self._rule.name}")
        self.rule_changed.emit(self._rule)

    def _update_cond_negate(self, value: bool) -> None:
        cond = self._current_condition()
        if cond is None or self._rule is None:
            return
        cond.negate = value
        self._refresh_cond_list_label()
        self.rule_changed.emit(self._rule)

    def _update_cond_param(self, key: str, value) -> None:
        cond = self._current_condition()
        if cond is None or self._rule is None:
            return
        cond.params[key] = value
        self._refresh_cond_list_label()
        self.rule_changed.emit(self._rule)

    def _refresh_cond_list_label(self) -> None:
        cond = self._current_condition()
        if cond is None:
            return
        item = self._cond_list.item(self._selected_cond_idx)
        if item is not None:
            item.setText(f"#{self._selected_cond_idx + 1} {cond.summary()}")

    def _add_condition(self, cond_type: str) -> None:
        if self._rule is None:
            return
        self._rule.conditions.append(FeatureCondition.create(cond_type))
        new_idx = len(self._rule.conditions) - 1
        self.set_rule(self._rule, selected_cond_idx=new_idx)
        self.rule_changed.emit(self._rule)

    def _delete_selected_condition(self) -> None:
        if self._rule is None:
            return
        if 0 <= self._selected_cond_idx < len(self._rule.conditions):
            self._rule.conditions.pop(self._selected_cond_idx)
            self.set_rule(self._rule, selected_cond_idx=max(0, self._selected_cond_idx - 1))
            self.rule_changed.emit(self._rule)

    def _add_action_step(self, rule: SceneRule) -> None:
        allowed = ["tap", "swipe", "wait", "press_key", "find_image_click", "ocr_find_click", "ui_find_click"]
        items = [f"{k} - {STEP_CATALOG[k]['label']}" for k in allowed]
        choice, ok = QInputDialog.getItem(self, "添加子动作", "选择要执行的动作：", items, 0, False)
        if not ok or not choice:
            return
        stype = choice.split(" - ", 1)[0]
        step = create_default_step(stype)
        if stype == "tap":
            coords, ok2 = QInputDialog.getText(self, "设置点击坐标", "输入坐标 x,y：", text="480,270")
            if ok2 and "," in coords:
                parts = [p.strip() for p in coords.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    step.params["x"], step.params["y"] = int(parts[0]), int(parts[1])
        elif stype == "wait":
            sec, ok2 = QInputDialog.getDouble(self, "设置等待秒数", "等待时间(秒)：", 1.0, 0.1, 120.0, 1)
            if ok2:
                step.params["seconds"] = sec
        elif stype == "press_key":
            key, ok2 = QInputDialog.getItem(self, "选择按键", "系统按键：", ["BACK", "HOME", "ENTER", "ESCAPE"], 0, False)
            if ok2:
                step.params["key"] = key
        rule.steps.append(step)
        self.set_rule(rule, self._selected_cond_idx)
        self.rule_changed.emit(rule)

    def _del_action_step(self, rule: SceneRule, row: int) -> None:
        if 0 <= row < len(rule.steps):
            rule.steps.pop(row)
            self.set_rule(rule, self._selected_cond_idx)
            self.rule_changed.emit(rule)

    def _start_color_pick(self) -> None:
        self._color_anchor_xy = None
        cond = self._current_condition()
        if cond is not None and cond.type == "color":
            cond.params["offsets"] = []
        self.request_canvas_mode.emit("pick_color")

    def apply_cropped_template(self, rel_path: str) -> None:
        cond = self._current_condition()
        if self._rule is None:
            return
        if cond is None or cond.type != "image":
            self._rule.conditions.append(FeatureCondition.create("image", template_path=rel_path))
            self.set_rule(self._rule, len(self._rule.conditions) - 1)
        else:
            cond.params["template_path"] = rel_path
            self.set_rule(self._rule, self._selected_cond_idx)
        self.rule_changed.emit(self._rule)

    def apply_picked_roi(self, rect: Rect) -> None:
        cond = self._current_condition()
        if cond is None or self._rule is None:
            return
        cond.params["roi"] = rect.to_list()
        self.set_rule(self._rule, self._selected_cond_idx)
        self.rule_changed.emit(self._rule)

    def apply_picked_color(self, x: int, y: int, hex_color: str) -> None:
        cond = self._current_condition()
        if cond is None or cond.type != "color" or self._rule is None:
            return
        if self._color_anchor_xy is None:
            self._color_anchor_xy = (x, y)
            cond.params["anchor_hex"] = hex_color.upper()
            cond.params["offsets"] = []
        else:
            ax, ay = self._color_anchor_xy
            offs = list(cond.params.get("offsets") or [])
            offs.append(
                {
                    "dx": x - ax,
                    "dy": y - ay,
                    "color_hex": hex_color.upper(),
                    "tolerance": int(cond.params.get("tolerance", 15)),
                }
            )
            cond.params["offsets"] = offs
        self.set_rule(self._rule, self._selected_cond_idx)
        self.rule_changed.emit(self._rule)

    def apply_picked_ui_element(self, elem: UIElement) -> None:
        cond = self._current_condition()
        if self._rule is None:
            return
        if cond is None or cond.type != "ui":
            self._rule.conditions.append(
                FeatureCondition.create("ui", text=elem.text, resource_id=elem.resource_id)
            )
            self.set_rule(self._rule, len(self._rule.conditions) - 1)
        else:
            cond.params["text"] = elem.text
            cond.params["resource_id"] = elem.resource_id
            self.set_rule(self._rule, self._selected_cond_idx)
        self.rule_changed.emit(self._rule)

    def _browse_template(self, line_edit: QLineEdit) -> None:
        tpl_dir = self.base_dir / "assets" / "templates"
        tpl_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模板图片", str(tpl_dir), "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            try:
                rel = str(Path(path).resolve().relative_to(self.base_dir.resolve()))
            except ValueError:
                rel = path
            line_edit.setText(rel)
            if self._rule:
                self.set_rule(self._rule, self._selected_cond_idx)

    def _load_preview(self, label: QLabel, raw_path: str) -> None:
        if not raw_path:
            label.setText("未设置模板")
            return
        p = Path(raw_path)
        if not p.is_absolute():
            p = self.base_dir / p
        if not p.is_file():
            label.setText("文件不存在")
            return
        pix = QPixmap(str(p))
        if pix.isNull():
            label.setText("无法预览")
            return
        label.setPixmap(
            pix.scaled(180, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )

    def _on_test_rule(self) -> None:
        if self._rule is not None:
            self.request_test_rule.emit(self._rule)
