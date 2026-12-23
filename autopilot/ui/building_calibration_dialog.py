from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autopilot.rok.profile import GovernorProfile

REF_W, REF_H = 1280, 720

# 首次建档标定清单（资源建筑每类只需点任意 1 座；可选建筑可点跳过）
CALIBRATION_STEPS: tuple[tuple[str, str], ...] = (
    ("市政厅", "请点击【市政厅】中心点"),
    ("学院", "请点击【学院】中心点（科技研究用）"),
    ("工人小屋", "请点击【工人小屋】中心点（确认空闲工人用）"),
    ("酒馆", "请点击【酒馆】中心点（免费招募开宝箱用）"),
    ("兵营", "请点击【兵营】中心点（步兵）"),
    ("靶场", "请点击【靶场】中心点（弓兵）"),
    ("马厩", "请点击【马厩】中心点（骑兵）"),
    ("攻城武器厂", "请点击【攻城武器厂】中心点（攻城车）"),
    ("农场", "请点击任意 1 座【农场】中心点"),
    ("木材厂", "请点击任意 1 座【木材厂】中心点"),
    ("采石场", "请点击任意 1 座【采石场】中心点"),
    ("金矿", "如有【金矿】请点击任意 1 座，没有请点【跳过】"),
)


class _CalibrationCanvas(QLabel):
    clicked_ref = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(800, 450)
        self.setStyleSheet("background: #0F172A; border: 1px solid #CBD5E1; border-radius: 6px;")
        self._frame_bgr: Optional[np.ndarray] = None
        self._markers: list[tuple[str, int, int]] = []
        self._draw_rect = (0, 0, 1, 1)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        self._frame_bgr = frame_bgr
        self._render()

    def set_markers(self, markers: list[tuple[str, int, int]]) -> None:
        self._markers = markers
        self._render()

    def _render(self) -> None:
        if self._frame_bgr is None or self._frame_bgr.size == 0:
            return
        rgb = cv2.cvtColor(self._frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        painter = QPainter(pix)
        pw, ph = pix.width(), pix.height()
        sx, sy = pw / float(REF_W), ph / float(REF_H)
        pen = QPen(QColor("#10B981"), 2)
        painter.setPen(pen)
        painter.setBrush(QColor(16, 185, 129, 120))
        for name, rx, ry in self._markers:
            px, py = int(rx * sx), int(ry * sy)
            painter.drawEllipse(px - 6, py - 6, 12, 12)
            painter.drawText(px + 8, py + 4, name)
        painter.end()

        ox = (self.width() - pw) // 2
        oy = (self.height() - ph) // 2
        self._draw_rect = (ox, oy, pw, ph)
        self.setPixmap(pix)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._frame_bgr is None:
            return
        ox, oy, pw, ph = self._draw_rect
        lx = event.position().x() - ox
        ly = event.position().y() - oy
        if 0 <= lx <= pw and 0 <= ly <= ph:
            rx = int(round(lx * REF_W / float(max(1, pw))))
            ry = int(round(ly * REF_H / float(max(1, ph))))
            self.clicked_ref.emit(rx, ry)


class BuildingCalibrationDialog(QDialog):
    def __init__(
        self,
        profile: GovernorProfile,
        capture_fn: Callable[[], np.ndarray],
        move_view_fn: Callable[[str], tuple[float, float]],
        estimate_shift_fn: Callable[[np.ndarray, np.ndarray], Optional[tuple[float, float]]],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile
        self._capture_fn = capture_fn
        self._move_view_fn = move_view_fn
        self._estimate_shift_fn = estimate_shift_fn

        self._step_idx = 0
        self._current_view = "center"
        self._cam_offset = (0.0, 0.0)
        self._center_ref_gray: Optional[np.ndarray] = None

        self.setWindowTitle(f"首次建档：标定建筑中心 - {profile.name} (ID: {profile.governor_id or '未知'})")
        self.resize(960, 680)

        root = QVBoxLayout(self)
        warn = QLabel(
            "⚠ 请仅【拖动平移】主城画面，【不要缩放】（保持默认缩放比例）。\n"
            "如果目标建筑被聊天框或边缘遮挡，请先点下方视角按钮（或在模拟器拖动后点「刷新画面」），再点击建筑中心。"
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(
            "background: #FFFBEB; color: #92400E; border: 1px solid #FCD34D; "
            "border-radius: 6px; padding: 8px 10px; font-weight: 600;"
        )
        root.addWidget(warn)

        self._prompt_lbl = QLabel()
        self._prompt_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #0F172A; padding: 4px 0;")
        root.addWidget(self._prompt_lbl)

        self._canvas = _CalibrationCanvas()
        self._canvas.clicked_ref.connect(self._on_canvas_clicked)
        root.addWidget(self._canvas, 1)

        view_row = QHBoxLayout()
        for label, vkey in [("默认居中", "center"), ("下移看下方(避开聊天框)", "south"), ("右移看右侧", "east")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, vk=vkey: self._switch_view(vk))
            view_row.addWidget(btn)
        btn_refresh = QPushButton("刷新画面（已手动拖动）")
        btn_refresh.clicked.connect(self._refresh_after_manual_drag)
        view_row.addWidget(btn_refresh)
        root.addLayout(view_row)

        ctrl_row = QHBoxLayout()
        self._btn_prev = QPushButton("上一步 / 重标")
        self._btn_prev.clicked.connect(self._on_prev)
        self._btn_skip = QPushButton("跳过当前建筑")
        self._btn_skip.clicked.connect(self._on_skip)
        self._btn_done = QPushButton("完成并保存")
        self._btn_done.setStyleSheet(
            "QPushButton { background: #10B981; color: white; font-weight: 700; padding: 6px 16px; border-radius: 6px; }"
        )
        self._btn_done.clicked.connect(self.accept)
        ctrl_row.addWidget(self._btn_prev)
        ctrl_row.addWidget(self._btn_skip)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self._btn_done)
        root.addLayout(ctrl_row)

        self._switch_view("center")
        self._update_step_ui()

    def _switch_view(self, view: str) -> None:
        self._cam_offset = self._move_view_fn(view)
        self._current_view = view
        frame = self._capture_fn()
        if view == "center" and frame is not None and frame.ndim == 3:
            self._center_ref_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._canvas.set_frame(frame)
        self._refresh_markers()

    def _refresh_after_manual_drag(self) -> None:
        frame = self._capture_fn()
        self._current_view = "manual"
        if self._center_ref_gray is not None and frame is not None:
            shift = self._estimate_shift_fn(self._center_ref_gray, frame)
            if shift is not None:
                self._cam_offset = shift
        self._canvas.set_frame(frame)
        self._refresh_markers()

    def _refresh_markers(self) -> None:
        markers: list[tuple[str, int, int]] = []
        cur_dx, cur_dy = self._cam_offset
        for name, arr in self.profile.building_anchors.items():
            if not arr:
                continue
            a = arr[0]
            if a.get("view") == self._current_view:
                markers.append((name, int(a["x"]), int(a["y"])))
            else:
                ax = int(round(a["x"] + (cur_dx - a.get("dx", 0.0))))
                ay = int(round(a["y"] + (cur_dy - a.get("dy", 0.0))))
                if 0 <= ax <= REF_W and 0 <= ay <= REF_H:
                    markers.append((name, ax, ay))
        self._canvas.set_markers(markers)

    def _update_step_ui(self) -> None:
        total = len(CALIBRATION_STEPS)
        if self._step_idx >= total:
            self._prompt_lbl.setText(f"✅ 全部 {total} 项已浏览完毕！请点击【完成并保存】继续挂机。")
            self._btn_skip.setEnabled(False)
            return
        _name, tip = CALIBRATION_STEPS[self._step_idx]
        self._prompt_lbl.setText(
            f"[{self._step_idx + 1}/{total}] {tip}（当前视角：{self._current_view}，偏移=({self._cam_offset[0]:.0f}, {self._cam_offset[1]:.0f})）"
        )
        self._btn_skip.setEnabled(True)
        self._btn_prev.setEnabled(self._step_idx > 0)

    def _on_canvas_clicked(self, rx: int, ry: int) -> None:
        if self._step_idx >= len(CALIBRATION_STEPS):
            return
        name, _tip = CALIBRATION_STEPS[self._step_idx]
        self.profile.set_building_anchor_manual(
            name, rx, ry, view=self._current_view, cam_dx=self._cam_offset[0], cam_dy=self._cam_offset[1], zoom=0
        )
        self._step_idx += 1
        self._refresh_markers()
        self._update_step_ui()

    def _on_prev(self) -> None:
        if self._step_idx > 0:
            self._step_idx -= 1
            name, _tip = CALIBRATION_STEPS[self._step_idx]
            self.profile.remove_last_anchor(name)
            self._refresh_markers()
            self._update_step_ui()

    def _on_skip(self) -> None:
        if self._step_idx < len(CALIBRATION_STEPS):
            self._step_idx += 1
            self._update_step_ui()
