"""Dynamic step property inspector panel with live screen picking hooks."""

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
    QHBoxLayout,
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
from autopilot.workflow.schema import STEP_CATALOG, Step


class StepEditorWidget(QWidget):
    """Right-hand inspector panel editing parameters of the selected Step."""

    step_changed = Signal(object)  # Step
    request_canvas_mode = Signal(str)  # "crop_template" | "pick_point" | "pick_roi" | "pick_color" | "inspect_ui"
    request_test_step = Signal(object)  # Step
    request_run_single_step = Signal(object)  # Step

    def __init__(self, base_dir: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.base_dir = base_dir
        self._step: Optional[Step] = None
        self._color_anchor_xy: Optional[tuple[int, int]] = None
        self._point_pick_target: str = "primary"  # "primary" | "swipe_start" | "swipe_end"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        self._header_lbl = QLabel("步骤属性面板")
        self._header_lbl.setObjectName("sectionTitle")
        outer.addWidget(self._header_lbl)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self._scroll, 1)

        self._body = QWidget()
        self._form = QFormLayout(self._body)
        self._form.setContentsMargins(6, 6, 6, 6)
        self._form.setSpacing(8)
        self._scroll.setWidget(self._body)

        # Action footer
        footer = QHBoxLayout()
        self._btn_test = QPushButton("测试识别")
        self._btn_test.setObjectName("primaryBtn")
        self._btn_test.clicked.connect(self._on_test_clicked)

        self._btn_run_one = QPushButton("单步执行")
        self._btn_run_one.setObjectName("successBtn")
        self._btn_run_one.clicked.connect(self._on_run_one_clicked)

        footer.addWidget(self._btn_test)
        footer.addWidget(self._btn_run_one)
        outer.addLayout(footer)

        self.set_step(None)

    def current_step(self) -> Optional[Step]:
        return self._step

    def _clear_form(self) -> None:
        while self._form.rowCount() > 0:
            self._form.removeRow(0)

    def set_step(self, step: Optional[Step]) -> None:
        self._step = step
        self._color_anchor_xy = None
        self._clear_form()

        if step is None:
            self._header_lbl.setText("步骤属性面板")
            hint = QLabel("在左侧流程树中选中一个步骤以编辑参数。")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #64748B; padding: 12px;")
            self._form.addRow(hint)
            self._btn_test.setEnabled(False)
            self._btn_run_one.setEnabled(False)
            return

        meta = STEP_CATALOG.get(step.type, {})
        self._header_lbl.setText(f"属性 · {meta.get('label', step.type)}")
        self._btn_run_one.setEnabled(True)
        self._btn_test.setEnabled(
            step.type in ("find_image_click", "wait_image", "find_color_click", "ocr_find_click", "ui_find_click", "if_condition")
        )

        # Common fields
        name_edit = QLineEdit(step.name)
        name_edit.textChanged.connect(lambda v: self._set_attr("name", v))
        self._form.addRow("步骤名称", name_edit)

        enabled_cb = QCheckBox("启用此步骤")
        enabled_cb.setChecked(step.enabled)
        enabled_cb.toggled.connect(lambda v: self._set_attr("enabled", v))
        self._form.addRow("状态", enabled_cb)

        delay_spin = QDoubleSpinBox()
        delay_spin.setRange(0.0, 300.0)
        delay_spin.setSingleStep(0.1)
        delay_spin.setSuffix(" s")
        delay_spin.setValue(step.delay_after_sec)
        delay_spin.valueChanged.connect(lambda v: self._set_attr("delay_after_sec", float(v)))
        self._form.addRow("步后延时", delay_spin)

        # Type-specific controls
        t = step.type
        if t in ("find_image_click", "wait_image"):
            self._build_image_fields(step, is_wait=(t == "wait_image"))
        elif t == "find_color_click":
            self._build_color_fields(step)
        elif t == "ocr_find_click":
            self._build_ocr_fields(step)
        elif t == "ui_find_click":
            self._build_ui_fields(step)
        elif t in ("tap", "long_press"):
            self._build_tap_fields(step, is_long=(t == "long_press"))
        elif t == "swipe":
            self._build_swipe_fields(step)
        elif t == "wait":
            self._build_wait_fields(step)
        elif t == "input_text":
            self._build_input_text_fields(step)
        elif t == "press_key":
            self._build_press_key_fields(step)
        elif t == "app_control":
            self._build_app_control_fields(step)
        elif t == "loop":
            self._build_loop_fields(step)
        elif t == "if_condition":
            self._build_if_condition_fields(step)

    # --- Helpers to update Step ---

    def _set_attr(self, attr: str, value) -> None:
        if self._step is None:
            return
        setattr(self._step, attr, value)
        self.step_changed.emit(self._step)

    def _set_param(self, key: str, value) -> None:
        if self._step is None:
            return
        self._step.params[key] = value
        self.step_changed.emit(self._step)

    def _add_roi_row(self, step: Step) -> None:
        roi_val = step.params.get("roi")
        roi_text = ",".join(str(x) for x in roi_val) if isinstance(roi_val, list) and len(roi_val) == 4 else ""
        row = QHBoxLayout()
        edit = QLineEdit(roi_text)
        edit.setPlaceholderText("全屏 (或 x,y,w,h)")

        def _parse_and_save(txt: str) -> None:
            txt = txt.strip()
            if not txt:
                self._set_param("roi", None)
                return
            parts = [p.strip() for p in txt.split(",")]
            if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
                self._set_param("roi", [int(p) for p in parts])

        edit.textChanged.connect(_parse_and_save)

        btn_pick = QPushButton("框选")
        btn_pick.clicked.connect(lambda: self.request_canvas_mode.emit("pick_roi"))
        btn_clear = QPushButton("清")
        btn_clear.setFixedWidth(34)
        btn_clear.clicked.connect(lambda: (edit.clear(), self._set_param("roi", None)))

        row.addWidget(edit, 1)
        row.addWidget(btn_pick)
        row.addWidget(btn_clear)
        self._form.addRow("识别区域 ROI", row)

    def _add_timeout_and_fail_rows(self, step: Step, include_click_opts: bool = True) -> None:
        p = step.params
        if include_click_opts:
            click_cb = QCheckBox("找到后自动点击")
            click_cb.setChecked(bool(p.get("click_on_found", True)))
            click_cb.toggled.connect(lambda v: self._set_param("click_on_found", v))
            self._form.addRow("点击动作", click_cb)

            if "offset_x" in p:
                off_row = QHBoxLayout()
                ox = QSpinBox()
                ox.setRange(-500, 500)
                ox.setPrefix("X:")
                ox.setValue(int(p.get("offset_x", 0)))
                ox.valueChanged.connect(lambda v: self._set_param("offset_x", int(v)))
                oy = QSpinBox()
                oy.setRange(-500, 500)
                oy.setPrefix("Y:")
                oy.setValue(int(p.get("offset_y", 0)))
                oy.valueChanged.connect(lambda v: self._set_param("offset_y", int(v)))
                off_row.addWidget(ox)
                off_row.addWidget(oy)
                self._form.addRow("点击偏移", off_row)

            jitter = QSpinBox()
            jitter.setRange(0, 50)
            jitter.setSuffix(" px")
            jitter.setValue(int(p.get("jitter", 3)))
            jitter.valueChanged.connect(lambda v: self._set_param("jitter", int(v)))
            self._form.addRow("随机抖动", jitter)

        timeout = QDoubleSpinBox()
        timeout.setRange(0.0, 600.0)
        timeout.setSingleStep(0.5)
        timeout.setSuffix(" s")
        timeout.setValue(float(p.get("timeout_sec", 5.0)))
        timeout.valueChanged.connect(lambda v: self._set_param("timeout_sec", float(v)))
        self._form.addRow("超时时间", timeout)

        poll = QDoubleSpinBox()
        poll.setRange(0.05, 30.0)
        poll.setSingleStep(0.1)
        poll.setSuffix(" s")
        poll.setValue(float(p.get("poll_interval_sec", 0.4)))
        poll.valueChanged.connect(lambda v: self._set_param("poll_interval_sec", float(v)))
        self._form.addRow("轮询间隔", poll)

        on_fail = QComboBox()
        on_fail.addItem("继续下一步 (continue)", "continue")
        on_fail.addItem("报错停止 (stop)", "stop")
        idx = on_fail.findData(p.get("on_fail", "continue"))
        on_fail.setCurrentIndex(max(0, idx))
        on_fail.currentIndexChanged.connect(lambda i: self._set_param("on_fail", on_fail.itemData(i)))
        self._form.addRow("超时策略", on_fail)

    # --- Per-type builders ---

    def _build_image_fields(self, step: Step, is_wait: bool = False) -> None:
        p = step.params
        tpl_box = QVBoxLayout()
        tpl_box.setSpacing(4)
        tpl_edit = QLineEdit(str(p.get("template_path", "")))
        tpl_edit.setPlaceholderText("assets/templates/xxx.png")
        tpl_edit.textChanged.connect(lambda v: self._set_param("template_path", v))

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_browse = QPushButton("浏览文件")
        btn_browse.clicked.connect(lambda: self._browse_template(tpl_edit))
        btn_crop = QPushButton("屏幕框选截图")
        btn_crop.setObjectName("primaryBtn")
        btn_crop.clicked.connect(lambda: self.request_canvas_mode.emit("crop_template"))
        btn_row.addWidget(btn_browse)
        btn_row.addWidget(btn_crop, 1)

        tpl_box.addWidget(tpl_edit)
        tpl_box.addLayout(btn_row)
        self._form.addRow("模板图片", tpl_box)

        # Thumbnail preview
        preview = QLabel()
        preview.setFixedHeight(64)
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setStyleSheet("background: #0D1017; border: 1px solid #283044; border-radius: 4px;")
        self._update_preview_label(preview, str(p.get("template_path", "")))
        self._form.addRow("模板预览", preview)

        if is_wait:
            mode_cb = QComboBox()
            mode_cb.addItem("等待出现 (appear)", "appear")
            mode_cb.addItem("等待消失 (disappear)", "disappear")
            mode_cb.setCurrentIndex(0 if p.get("mode", "appear") == "appear" else 1)
            mode_cb.currentIndexChanged.connect(lambda i: self._set_param("mode", mode_cb.itemData(i)))
            self._form.addRow("等待模式", mode_cb)

        thr = QDoubleSpinBox()
        thr.setRange(0.10, 1.00)
        thr.setSingleStep(0.02)
        thr.setDecimals(2)
        thr.setValue(float(p.get("threshold", 0.82)))
        thr.valueChanged.connect(lambda v: self._set_param("threshold", float(v)))
        self._form.addRow("相似度阈值", thr)

        opt_row = QHBoxLayout()
        gray_cb = QCheckBox("灰度匹配")
        gray_cb.setChecked(bool(p.get("grayscale", False)))
        gray_cb.toggled.connect(lambda v: self._set_param("grayscale", v))
        ms_cb = QCheckBox("多尺度适配")
        ms_cb.setChecked(bool(p.get("multi_scale", False)))
        ms_cb.toggled.connect(lambda v: self._set_param("multi_scale", v))
        opt_row.addWidget(gray_cb)
        opt_row.addWidget(ms_cb)
        self._form.addRow("匹配选项", opt_row)

        self._add_roi_row(step)
        self._add_timeout_and_fail_rows(step, include_click_opts=not is_wait)

    def _build_color_fields(self, step: Step) -> None:
        p = step.params
        anchor_row = QHBoxLayout()
        anchor_hex = str(p.get("anchor_hex", "#E53935"))
        swatch = QLabel("  ")
        swatch.setFixedSize(22, 22)
        swatch.setStyleSheet(f"background-color: {anchor_hex}; border: 1px solid #94A3B8; border-radius: 3px;")

        hex_edit = QLineEdit(anchor_hex)
        hex_edit.textChanged.connect(lambda v: self._set_param("anchor_hex", v.upper()))

        btn_pick = QPushButton("屏幕多点取色")
        btn_pick.setObjectName("primaryBtn")
        btn_pick.clicked.connect(self._start_multi_color_pick)

        anchor_row.addWidget(swatch)
        anchor_row.addWidget(hex_edit, 1)
        anchor_row.addWidget(btn_pick)
        self._form.addRow("基准颜色", anchor_row)

        tol = QSpinBox()
        tol.setRange(0, 128)
        tol.setValue(int(p.get("tolerance", 15)))
        tol.valueChanged.connect(lambda v: self._set_param("tolerance", int(v)))
        self._form.addRow("色差容忍度", tol)

        offsets = p.get("offsets") or []
        off_list = QListWidget()
        off_list.setMaximumHeight(95)
        for idx, o in enumerate(offsets):
            off_list.addItem(f"点{idx + 1}: dx={o.get('dx')}, dy={o.get('dy')}, {o.get('color_hex')} (±{o.get('tolerance', 15)})")
        self._form.addRow(f"相对偏移点 ({len(offsets)})", off_list)

        btn_clear_off = QPushButton("清空多点偏移")
        btn_clear_off.clicked.connect(lambda: (self._set_param("offsets", []), self.set_step(step)))
        self._form.addRow("", btn_clear_off)

        self._add_roi_row(step)
        self._add_timeout_and_fail_rows(step, include_click_opts=True)

    def _build_ocr_fields(self, step: Step) -> None:
        p = step.params
        q_edit = QLineEdit(str(p.get("query", "")))
        q_edit.setPlaceholderText("输入要识别的文字，例如: START BATTLE / 每日签到")
        q_edit.textChanged.connect(lambda v: self._set_param("query", v))
        self._form.addRow("目标文字", q_edit)

        mode = QComboBox()
        mode.addItem("包含匹配 (contains)", "contains")
        mode.addItem("精确匹配 (exact)", "exact")
        mode.addItem("正则匹配 (regex)", "regex")
        mode.setCurrentIndex(max(0, mode.findData(p.get("match_mode", "contains"))))
        mode.currentIndexChanged.connect(lambda i: self._set_param("match_mode", mode.itemData(i)))
        self._form.addRow("匹配模式", mode)

        cs_cb = QCheckBox("区分大小写")
        cs_cb.setChecked(bool(p.get("case_sensitive", False)))
        cs_cb.toggled.connect(lambda v: self._set_param("case_sensitive", v))
        self._form.addRow("大小写", cs_cb)

        conf = QDoubleSpinBox()
        conf.setRange(0.10, 1.00)
        conf.setSingleStep(0.05)
        conf.setValue(float(p.get("min_confidence", 0.50)))
        conf.valueChanged.connect(lambda v: self._set_param("min_confidence", float(v)))
        self._form.addRow("最低置信度", conf)

        self._add_roi_row(step)
        self._add_timeout_and_fail_rows(step, include_click_opts=True)

    def _build_ui_fields(self, step: Step) -> None:
        p = step.params
        btn_inspect = QPushButton("从 ADB 控件树拾取元素")
        btn_inspect.setObjectName("primaryBtn")
        btn_inspect.clicked.connect(lambda: self.request_canvas_mode.emit("inspect_ui"))
        self._form.addRow("可视化拾取", btn_inspect)

        for key, label, placeholder in [
            ("text", "精确 Text", "按钮完整文字"),
            ("text_contains", "包含 Text", "文字关键字"),
            ("resource_id", "Resource ID", "例如 btn_signin"),
            ("content_desc", "Content Desc", "无障碍描述"),
            ("class_name", "Class Name", "android.widget.Button"),
        ]:
            ed = QLineEdit(str(p.get(key, "")))
            ed.setPlaceholderText(placeholder)
            ed.textChanged.connect(lambda v, k=key: self._set_param(k, v))
            self._form.addRow(label, ed)

        click_only = QCheckBox("仅匹配 clickable=true 节点")
        click_only.setChecked(bool(p.get("clickable_only", False)))
        click_only.toggled.connect(lambda v: self._set_param("clickable_only", v))
        self._form.addRow("过滤", click_only)

        self._add_timeout_and_fail_rows(step, include_click_opts=True)

    def _build_tap_fields(self, step: Step, is_long: bool = False) -> None:
        p = step.params
        xy_row = QHBoxLayout()
        x_spin = QSpinBox()
        x_spin.setRange(0, 8000)
        x_spin.setPrefix("X:")
        x_spin.setValue(int(p.get("x", 0)))
        x_spin.valueChanged.connect(lambda v: self._set_param("x", int(v)))

        y_spin = QSpinBox()
        y_spin.setRange(0, 8000)
        y_spin.setPrefix("Y:")
        y_spin.setValue(int(p.get("y", 0)))
        y_spin.valueChanged.connect(lambda v: self._set_param("y", int(v)))

        btn_pick = QPushButton("取点")
        btn_pick.setObjectName("primaryBtn")
        btn_pick.clicked.connect(lambda: (setattr(self, "_point_pick_target", "primary"), self.request_canvas_mode.emit("pick_point")))

        xy_row.addWidget(x_spin)
        xy_row.addWidget(y_spin)
        xy_row.addWidget(btn_pick)
        self._form.addRow("目标坐标", xy_row)

        jitter = QSpinBox()
        jitter.setRange(0, 50)
        jitter.setSuffix(" px")
        jitter.setValue(int(p.get("jitter", 3)))
        jitter.valueChanged.connect(lambda v: self._set_param("jitter", int(v)))
        self._form.addRow("随机抖动", jitter)

        if is_long:
            dur = QSpinBox()
            dur.setRange(100, 15000)
            dur.setSingleStep(100)
            dur.setSuffix(" ms")
            dur.setValue(int(p.get("duration_ms", 800)))
            dur.valueChanged.connect(lambda v: self._set_param("duration_ms", int(v)))
            self._form.addRow("长按时长", dur)
        else:
            cnt = QSpinBox()
            cnt.setRange(1, 50)
            cnt.setValue(int(p.get("click_count", 1)))
            cnt.valueChanged.connect(lambda v: self._set_param("click_count", int(v)))
            self._form.addRow("连击次数", cnt)

    def _build_swipe_fields(self, step: Step) -> None:
        p = step.params
        for label, kx, ky, target in [
            ("起点坐标", "x1", "y1", "swipe_start"),
            ("终点坐标", "x2", "y2", "swipe_end"),
        ]:
            row = QHBoxLayout()
            xs = QSpinBox()
            xs.setRange(0, 8000)
            xs.setPrefix("X:")
            xs.setValue(int(p.get(kx, 0)))
            xs.valueChanged.connect(lambda v, k=kx: self._set_param(k, int(v)))
            ys = QSpinBox()
            ys.setRange(0, 8000)
            ys.setPrefix("Y:")
            ys.setValue(int(p.get(ky, 0)))
            ys.valueChanged.connect(lambda v, k=ky: self._set_param(k, int(v)))
            btn = QPushButton("取点")
            btn.clicked.connect(lambda _, tgt=target: (setattr(self, "_point_pick_target", tgt), self.request_canvas_mode.emit("pick_point")))
            row.addWidget(xs)
            row.addWidget(ys)
            row.addWidget(btn)
            self._form.addRow(label, row)

        dur = QSpinBox()
        dur.setRange(50, 5000)
        dur.setSingleStep(50)
        dur.setSuffix(" ms")
        dur.setValue(int(p.get("duration_ms", 350)))
        dur.valueChanged.connect(lambda v: self._set_param("duration_ms", int(v)))
        self._form.addRow("滑动时长", dur)

    def _build_wait_fields(self, step: Step) -> None:
        p = step.params
        sec = QDoubleSpinBox()
        sec.setRange(0.0, 3600.0)
        sec.setSingleStep(0.5)
        sec.setSuffix(" s")
        sec.setValue(float(p.get("seconds", 1.0)))
        sec.valueChanged.connect(lambda v: self._set_param("seconds", float(v)))
        self._form.addRow("基础等待", sec)

        extra = QDoubleSpinBox()
        extra.setRange(0.0, 600.0)
        extra.setSingleStep(0.2)
        extra.setSuffix(" s")
        extra.setValue(float(p.get("random_extra_seconds", 0.0)))
        extra.valueChanged.connect(lambda v: self._set_param("random_extra_seconds", float(v)))
        self._form.addRow("附加随机延时", extra)

    def _build_input_text_fields(self, step: Step) -> None:
        ed = QLineEdit(str(step.params.get("text", "")))
        ed.textChanged.connect(lambda v: self._set_param("text", v))
        self._form.addRow("输入文本", ed)

    def _build_press_key_fields(self, step: Step) -> None:
        cb = QComboBox()
        cb.setEditable(True)
        for k in ["BACK", "HOME", "ENTER", "ESCAPE", "RECENTS", "VOLUME_UP", "VOLUME_DOWN", "SPACE"]:
            cb.addItem(k)
        cb.setCurrentText(str(step.params.get("key", "BACK")))
        cb.currentTextChanged.connect(lambda v: self._set_param("key", v.strip()))
        self._form.addRow("系统按键", cb)

    def _build_app_control_fields(self, step: Step) -> None:
        p = step.params
        act = QComboBox()
        act.addItem("启动应用 (start)", "start")
        act.addItem("强制停止 (stop)", "stop")
        act.setCurrentIndex(0 if p.get("action", "start") == "start" else 1)
        act.currentIndexChanged.connect(lambda i: self._set_param("action", act.itemData(i)))
        self._form.addRow("操作", act)

        pkg = QLineEdit(str(p.get("package", "")))
        pkg.setPlaceholderText("例如 com.miHoYo.Yuanshen")
        pkg.textChanged.connect(lambda v: self._set_param("package", v.strip()))
        self._form.addRow("包名 Package", pkg)

    def _build_loop_fields(self, step: Step) -> None:
        iters = QSpinBox()
        iters.setRange(0, 100000)
        iters.setSpecialValueText("无限循环 (0)")
        iters.setValue(int(step.params.get("iterations", 3)))
        iters.valueChanged.connect(lambda v: self._set_param("iterations", int(v)))
        self._form.addRow("循环次数", iters)

    def _build_if_condition_fields(self, step: Step) -> None:
        p = step.params
        ctype = QComboBox()
        ctype.addItem("找图存在 (image)", "image")
        ctype.addItem("找色存在 (color)", "color")
        ctype.addItem("OCR 文字存在 (ocr)", "ocr")
        ctype.addItem("ADB 控件存在 (ui)", "ui")
        current = str(p.get("condition_type", "image"))
        ctype.setCurrentIndex(max(0, ctype.findData(current)))

        def _on_type_changed(i: int) -> None:
            self._set_param("condition_type", ctype.itemData(i))
            self.set_step(step)

        ctype.currentIndexChanged.connect(_on_type_changed)
        self._form.addRow("判断条件类型", ctype)

        if current == "image":
            tpl_row = QHBoxLayout()
            tpl_edit = QLineEdit(str(p.get("template_path", "")))
            tpl_edit.textChanged.connect(lambda v: self._set_param("template_path", v))
            btn_crop = QPushButton("框选截图")
            btn_crop.clicked.connect(lambda: self.request_canvas_mode.emit("crop_template"))
            tpl_row.addWidget(tpl_edit, 1)
            tpl_row.addWidget(btn_crop)
            self._form.addRow("模板图片", tpl_row)

            thr = QDoubleSpinBox()
            thr.setRange(0.1, 1.0)
            thr.setSingleStep(0.02)
            thr.setValue(float(p.get("threshold", 0.82)))
            thr.valueChanged.connect(lambda v: self._set_param("threshold", float(v)))
            self._form.addRow("相似度阈值", thr)
        elif current == "color":
            hex_ed = QLineEdit(str(p.get("anchor_hex", "#E53935")))
            hex_ed.textChanged.connect(lambda v: self._set_param("anchor_hex", v.upper()))
            btn_pick = QPushButton("多点取色")
            btn_pick.clicked.connect(self._start_multi_color_pick)
            row = QHBoxLayout()
            row.addWidget(hex_ed, 1)
            row.addWidget(btn_pick)
            self._form.addRow("基准颜色", row)
        elif current == "ocr":
            ed = QLineEdit(str(p.get("query", "")))
            ed.textChanged.connect(lambda v: self._set_param("query", v))
            self._form.addRow("目标文字", ed)
        elif current == "ui":
            ed = QLineEdit(str(p.get("text_contains", "")))
            ed.setPlaceholderText("控件文字关键字")
            ed.textChanged.connect(lambda v: self._set_param("text_contains", v))
            self._form.addRow("控件包含文字", ed)
            rid = QLineEdit(str(p.get("resource_id", "")))
            rid.setPlaceholderText("resource-id")
            rid.textChanged.connect(lambda v: self._set_param("resource_id", v))
            self._form.addRow("Resource ID", rid)

        self._add_roi_row(step)

    # --- Visual pick receivers from ScreenCanvas ---

    def _start_multi_color_pick(self) -> None:
        self._color_anchor_xy = None
        if self._step is not None:
            self._step.params["offsets"] = []
        self.request_canvas_mode.emit("pick_color")

    def apply_picked_point(self, x: int, y: int) -> None:
        if self._step is None:
            return
        if self._step.type in ("tap", "long_press"):
            self._step.params["x"] = x
            self._step.params["y"] = y
        elif self._step.type == "swipe":
            if self._point_pick_target == "swipe_end":
                self._step.params["x2"] = x
                self._step.params["y2"] = y
            else:
                self._step.params["x1"] = x
                self._step.params["y1"] = y
        self.set_step(self._step)
        self.step_changed.emit(self._step)

    def apply_picked_roi(self, rect: Rect) -> None:
        if self._step is None:
            return
        self._step.params["roi"] = rect.to_list()
        self.set_step(self._step)
        self.step_changed.emit(self._step)

    def apply_cropped_template(self, rel_path: str) -> None:
        if self._step is None:
            return
        if self._step.type in ("find_image_click", "wait_image", "if_condition"):
            self._step.params["template_path"] = rel_path
            self.set_step(self._step)
            self.step_changed.emit(self._step)

    def apply_picked_color(self, x: int, y: int, hex_color: str) -> None:
        if self._step is None:
            return
        if self._step.type not in ("find_color_click", "if_condition"):
            return
        if self._color_anchor_xy is None:
            self._color_anchor_xy = (x, y)
            self._step.params["anchor_hex"] = hex_color.upper()
            self._step.params["offsets"] = []
        else:
            ax, ay = self._color_anchor_xy
            offsets = list(self._step.params.get("offsets") or [])
            offsets.append(
                {
                    "dx": x - ax,
                    "dy": y - ay,
                    "color_hex": hex_color.upper(),
                    "tolerance": int(self._step.params.get("tolerance", 15)),
                }
            )
            self._step.params["offsets"] = offsets
        self.set_step(self._step)
        self.step_changed.emit(self._step)

    def apply_picked_ui_element(self, elem: UIElement) -> None:
        if self._step is None:
            return
        if self._step.type == "ui_find_click":
            self._step.params["text"] = elem.text
            self._step.params["resource_id"] = elem.resource_id
            self._step.params["content_desc"] = elem.content_desc
            self._step.params["class_name"] = elem.class_name
            self.set_step(self._step)
            self.step_changed.emit(self._step)
        elif self._step.type == "if_condition" and self._step.params.get("condition_type") == "ui":
            self._step.params["text_contains"] = elem.text
            self._step.params["resource_id"] = elem.resource_id
            self.set_step(self._step)
            self.step_changed.emit(self._step)

    def _browse_template(self, line_edit: QLineEdit) -> None:
        tpl_dir = self.base_dir / "assets" / "templates"
        tpl_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模板图片",
            str(tpl_dir),
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            try:
                rel = str(Path(path).resolve().relative_to(self.base_dir.resolve()))
            except ValueError:
                rel = path
            line_edit.setText(rel)
            if self._step:
                self.set_step(self._step)

    def _update_preview_label(self, label: QLabel, raw_path: str) -> None:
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
        label.setPixmap(pix.scaled(180, 58, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _on_test_clicked(self) -> None:
        if self._step is not None:
            self.request_test_step.emit(self._step)

    def _on_run_one_clicked(self) -> None:
        if self._step is not None:
            self.request_run_single_step.emit(self._step)
