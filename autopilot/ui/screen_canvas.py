"""Interactive live screen preview widget supporting click-through, ROI/template crop, color picking, and UI overlay."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from autopilot.models import MatchResult, Rect, UIElement
from autopilot.vision.color import bgr_to_hex


class ScreenCanvas(QWidget):
    """Displays live device frames and provides visual picking tools."""

    # Signals emitted to main window / step editor
    live_tap_requested = Signal(int, int)
    record_tap_requested = Signal(int, int)
    record_swipe_requested = Signal(int, int, int, int)
    point_picked = Signal(int, int, str)  # x, y, hex_color
    roi_picked = Signal(object)  # Rect
    template_cropped = Signal(object, object)  # np.ndarray (BGR), Rect
    color_picked = Signal(int, int, str)  # x, y, hex_color
    ui_element_picked = Signal(object)  # UIElement
    cursor_moved = Signal(int, int, str)  # x, y, hex_color

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(460, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._frame_bgr: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._draw_rect = QRect()

        # Interaction mode:
        # "browse" | "crop_template" | "pick_point" | "pick_roi" | "pick_color" | "inspect_ui"
        self._mode = "browse"
        self._dragging = False
        self._drag_start_img: Optional[tuple[int, int]] = None
        self._drag_curr_img: Optional[tuple[int, int]] = None

        self._matches: list[MatchResult] = []
        self._ui_elements: list[UIElement] = []
        self._hovered_ui: Optional[UIElement] = None
        self._picked_color_pts: list[tuple[int, int, str]] = []

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._dragging = False
        self._drag_start_img = None
        self._drag_curr_img = None
        if mode != "pick_color":
            self._picked_color_pts.clear()
        if mode in ("crop_template", "pick_roi", "pick_point", "pick_color"):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def set_frame(
        self,
        frame_bgr: np.ndarray,
        matches: Optional[list[MatchResult]] = None,
    ) -> None:
        self._frame_bgr = frame_bgr.copy()
        rgb = cv2.cvtColor(self._frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        if matches is not None:
            self._matches = list(matches)
        self.update()

    def set_matches(self, matches: list[MatchResult]) -> None:
        self._matches = list(matches)
        self.update()

    def set_ui_elements(self, elements: list[UIElement]) -> None:
        self._ui_elements = list(elements)
        self._hovered_ui = None
        self.update()

    def clear_color_markers(self) -> None:
        self._picked_color_pts.clear()
        self.update()

    def current_frame(self) -> Optional[np.ndarray]:
        return self._frame_bgr

    # --- Coordinate transforms ---

    def _compute_draw_rect(self) -> QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return QRect()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = max(1, self.width() - 16), max(1, self.height() - 16)
        scale = min(ww / pw, wh / ph)
        dw = max(1, int(round(pw * scale)))
        dh = max(1, int(round(ph * scale)))
        dx = (self.width() - dw) // 2
        dy = (self.height() - dh) // 2
        return QRect(dx, dy, dw, dh)

    def _widget_to_img(self, pos: QPoint) -> Optional[tuple[int, int]]:
        if self._frame_bgr is None or self._draw_rect.isEmpty():
            return None
        r = self._draw_rect
        if not r.contains(pos):
            return None
        ih, iw = self._frame_bgr.shape[:2]
        ix = int((pos.x() - r.x()) * iw / max(1, r.width()))
        iy = int((pos.y() - r.y()) * ih / max(1, r.height()))
        ix = max(0, min(iw - 1, ix))
        iy = max(0, min(ih - 1, iy))
        return (ix, iy)

    def _img_to_widget_rect(self, rect: Rect) -> QRect:
        if self._frame_bgr is None or self._draw_rect.isEmpty():
            return QRect()
        ih, iw = self._frame_bgr.shape[:2]
        r = self._draw_rect
        sx = r.width() / float(iw)
        sy = r.height() / float(ih)
        return QRect(
            int(round(r.x() + rect.x * sx)),
            int(round(r.y() + rect.y * sy)),
            max(1, int(round(rect.w * sx))),
            max(1, int(round(rect.h * sy))),
        )

    def _img_to_widget_pt(self, x: int, y: int) -> QPoint:
        if self._frame_bgr is None or self._draw_rect.isEmpty():
            return QPoint()
        ih, iw = self._frame_bgr.shape[:2]
        r = self._draw_rect
        wx = int(round(r.x() + x * r.width() / float(iw)))
        wy = int(round(r.y() + y * r.height() / float(ih)))
        return QPoint(wx, wy)

    def _find_smallest_ui_at(self, x: int, y: int) -> Optional[UIElement]:
        candidates = [
            e
            for e in self._ui_elements
            if e.bounds.x <= x <= e.bounds.x2 and e.bounds.y <= y <= e.bounds.y2
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda e: e.bounds.w * e.bounds.h)
        return candidates[0]

    # --- Painting ---

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#F1F5F9"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Microsoft YaHei UI", 12))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "尚未连接设备\n请在顶部选择【内置演示模拟器】或【ADB 模拟器】并点击连接",
            )
            return

        self._draw_rect = self._compute_draw_rect()
        painter.drawPixmap(self._draw_rect, self._pixmap)

        # Frame border (bright red pulsing indicator during demonstration recording)
        if self._mode == "record":
            painter.setPen(QPen(QColor("#EF4444"), 3))
        else:
            painter.setPen(QPen(QColor("#CBD5E1"), 1))
        painter.drawRect(self._draw_rect)

        # Draw Android UI hierarchy overlay when in inspect_ui mode
        if self._mode == "inspect_ui" and self._ui_elements:
            for elem in self._ui_elements:
                wr = self._img_to_widget_rect(elem.bounds)
                is_hover = elem is self._hovered_ui
                pen = QPen(QColor("#38BDF8" if is_hover else "#0EA5E9"), 2 if is_hover else 1)
                if not is_hover:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                if is_hover:
                    painter.fillRect(wr, QColor(56, 189, 248, 45))
                painter.drawRect(wr)
                if is_hover:
                    painter.setPen(QColor("#E0F2FE"))
                    painter.drawText(wr.x() + 4, max(16, wr.y() - 4), elem.display_label)

        # Draw match result bounding boxes
        for m in self._matches:
            if not m.found or m.rect is None:
                continue
            wr = self._img_to_widget_rect(m.rect)
            painter.setPen(QPen(QColor("#10B981"), 2))
            painter.fillRect(wr, QColor(16, 185, 129, 36))
            painter.drawRect(wr)

            # Center crosshair
            cx, cy = m.rect.center
            cpt = self._img_to_widget_pt(cx, cy)
            painter.setPen(QPen(QColor("#FBBF24"), 2))
            painter.drawLine(cpt.x() - 6, cpt.y(), cpt.x() + 6, cpt.y())
            painter.drawLine(cpt.x(), cpt.y() - 6, cpt.x(), cpt.y() + 6)

            tag = f"{m.label} ({m.confidence:.2f})" if m.label else f"{m.confidence:.2f}"
            badge_rect = QRect(wr.x(), max(4, wr.y() - 22), max(90, len(tag) * 7 + 14), 20)
            painter.fillRect(badge_rect, QColor(16, 185, 129, 220))
            painter.setPen(QColor("#052E16"))
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.drawText(badge_rect.adjusted(5, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, tag)

        # Draw multi-point color markers
        for idx, (px, py, hex_col) in enumerate(self._picked_color_pts):
            wpt = self._img_to_widget_pt(px, py)
            painter.setPen(QPen(QColor("#FFFFFF"), 2))
            painter.setBrush(QColor(hex_col))
            painter.drawEllipse(wpt, 6, 6)
            painter.setPen(QColor("#FDE047"))
            painter.drawText(wpt.x() + 9, wpt.y() + 4, f"P{idx}")

        # Draw active drag selection rectangle or swipe line in record mode
        if self._dragging and self._drag_start_img and self._drag_curr_img:
            if self._mode == "record":
                p1 = self._img_to_widget_pt(*self._drag_start_img)
                p2 = self._img_to_widget_pt(*self._drag_curr_img)
                painter.setPen(QPen(QColor("#EF4444"), 3))
                painter.drawLine(p1, p2)
            else:
                x1 = min(self._drag_start_img[0], self._drag_curr_img[0])
                y1 = min(self._drag_start_img[1], self._drag_curr_img[1])
                x2 = max(self._drag_start_img[0], self._drag_curr_img[0])
                y2 = max(self._drag_start_img[1], self._drag_curr_img[1])
                sel_rect = Rect.from_bounds(x1, y1, x2, y2)
                wr = self._img_to_widget_rect(sel_rect)
                color = QColor("#F59E0B") if self._mode == "crop_template" else QColor("#60A5FA")
                painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
                painter.fillRect(wr, QColor(color.red(), color.green(), color.blue(), 40))
                painter.drawRect(wr)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(wr.x() + 4, max(16, wr.y() - 5), f"{sel_rect.w}x{sel_rect.h} @ ({x1},{y1})")

    # --- Mouse events ---

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        img_pt = self._widget_to_img(event.position().toPoint())
        if img_pt is not None and self._frame_bgr is not None:
            ix, iy = img_pt
            b, g, r = self._frame_bgr[iy, ix]
            hex_col = bgr_to_hex(int(b), int(g), int(r))
            self.cursor_moved.emit(ix, iy, hex_col)

            if self._mode == "inspect_ui":
                self._hovered_ui = self._find_smallest_ui_at(ix, iy)
                self.update()
            elif self._dragging:
                self._drag_curr_img = img_pt
                self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        img_pt = self._widget_to_img(event.position().toPoint())
        if img_pt is None or self._frame_bgr is None:
            return
        ix, iy = img_pt
        b, g, r = self._frame_bgr[iy, ix]
        hex_col = bgr_to_hex(int(b), int(g), int(r))

        if self._mode == "browse":
            self.live_tap_requested.emit(ix, iy)
        elif self._mode == "pick_point":
            self.point_picked.emit(ix, iy, hex_col)
        elif self._mode == "pick_color":
            self._picked_color_pts.append((ix, iy, hex_col))
            self.color_picked.emit(ix, iy, hex_col)
            self.update()
        elif self._mode == "inspect_ui":
            elem = self._find_smallest_ui_at(ix, iy)
            if elem is not None:
                self.ui_element_picked.emit(elem)
        elif self._mode in ("crop_template", "pick_roi", "record"):
            self._dragging = True
            self._drag_start_img = img_pt
            self._drag_curr_img = img_pt
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        if self._frame_bgr is None or self._drag_start_img is None or self._drag_curr_img is None:
            self.update()
            return

        sx, sy = self._drag_start_img
        ex, ey = self._drag_curr_img
        self._drag_start_img = None
        self._drag_curr_img = None
        self.update()

        if self._mode == "record":
            dist_sq = (ex - sx) ** 2 + (ey - sy) ** 2
            if dist_sq < 225:  # < 15px drag counts as a tap
                self.record_tap_requested.emit(sx, sy)
            else:
                self.record_swipe_requested.emit(sx, sy, ex, ey)
            return

        x1, x2 = min(sx, ex), max(sx, ex)
        y1, y2 = min(sy, ey), max(sy, ey)
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            return

        rect = Rect.from_bounds(x1, y1, x2, y2)
        if self._mode == "crop_template":
            crop = self._frame_bgr[y1:y2, x1:x2].copy()
            self.template_cropped.emit(crop, rect)
        elif self._mode == "pick_roi":
            self.roi_picked.emit(rect)
