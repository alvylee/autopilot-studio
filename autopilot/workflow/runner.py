"""Workflow execution engine supporting pause, resume, stop, single-step debug, and live overlays."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import ColorPoint, MatchResult, Rect
from autopilot.vision.color import find_multi_color
from autopilot.vision.matcher import find_template
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.ui_tree import find_ui_element
from autopilot.workflow.schema import Step, Workflow


@dataclass
class RunnerCallbacks:
    """Hooks invoked by WorkflowRunner for GUI/CLI observation."""

    on_log: Optional[Callable[[str, str], None]] = None  # (level, message)
    on_step_start: Optional[Callable[[Step], None]] = None
    on_step_end: Optional[Callable[[Step, bool, str], None]] = None
    on_frame: Optional[Callable[[np.ndarray, list[MatchResult]], None]] = None
    on_state_change: Optional[Callable[[str], None]] = None  # running|paused|stopped|finished|error


class WorkflowAborted(Exception):
    """Raised internally when user requests an immediate stop."""


class WorkflowRunner:
    """Executes a Workflow against any DeviceDriver."""

    def __init__(
        self,
        driver: DeviceDriver,
        base_dir: str | Path | None = None,
        callbacks: Optional[RunnerCallbacks] = None,
    ) -> None:
        self.driver = driver
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.callbacks = callbacks or RunnerCallbacks()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, cleared = paused
        self.steps_executed = 0

    # --- Execution lifecycle controls ---

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        self._pause_event.clear()
        self._emit_state("paused")
        self._log("WARN", "流程已暂停")

    def resume(self) -> None:
        self._pause_event.set()
        self._emit_state("running")
        self._log("INFO", "流程继续执行")

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    # --- Callback helpers ---

    def _log(self, level: str, message: str) -> None:
        if self.callbacks.on_log:
            self.callbacks.on_log(level, message)

    def _emit_state(self, state: str) -> None:
        if self.callbacks.on_state_change:
            self.callbacks.on_state_change(state)

    def _emit_frame(self, frame: np.ndarray, matches: Optional[list[MatchResult]] = None) -> None:
        if self.callbacks.on_frame:
            self.callbacks.on_frame(frame, matches or [])

    def _check_control(self) -> None:
        if self._stop_event.is_set():
            raise WorkflowAborted()
        while not self._pause_event.is_set():
            if self._stop_event.is_set():
                raise WorkflowAborted()
            time.sleep(0.05)

    def _sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_control()
            remaining = deadline - time.monotonic()
            time.sleep(min(0.05, max(0.0, remaining)))

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or p.exists():
            return p
        candidate = self.base_dir / p
        return candidate

    @staticmethod
    def _parse_roi(roi_val: object) -> Optional[Rect]:
        if isinstance(roi_val, (list, tuple)) and len(roi_val) == 4:
            r = Rect.from_list(roi_val)
            if r.w > 0 and r.h > 0:
                return r
        return None

    # --- Public entrypoints ---

    def run(self, workflow: Workflow) -> bool:
        """Run the entire workflow synchronously. Returns True if completed without error."""
        self._stop_event.clear()
        self._pause_event.set()
        self.steps_executed = 0

        if not self.driver.is_connected:
            self.driver.connect()

        self._emit_state("running")
        self._log("INFO", f"开始运行流程: {workflow.name}（共 {len(workflow.steps)} 个顶层步骤）")

        try:
            self._run_step_list(workflow.steps)
            self._emit_state("finished")
            self._log("SUCCESS", f"流程执行完成，共执行 {self.steps_executed} 步。")
            return True
        except WorkflowAborted:
            self._emit_state("stopped")
            self._log("WARN", "流程已被用户停止。")
            return False
        except Exception as exc:
            self._emit_state("error")
            self._log("ERROR", f"流程执行异常: {exc}")
            return False

    def run_single_step(self, step: Step) -> bool:
        """Execute one step (used by GUI single-step debug button)."""
        self._stop_event.clear()
        self._pause_event.set()
        if not self.driver.is_connected:
            self.driver.connect()
        try:
            return self._execute_step(step)
        except WorkflowAborted:
            return False

    def test_recognition_step(self, step: Step) -> tuple[bool, Optional[MatchResult], np.ndarray, str]:
        """Run a single non-destructive recognition check for preview/testing in GUI."""
        if not self.driver.is_connected:
            self.driver.connect()
        screen = self.driver.screenshot()
        t = step.type
        p = step.params
        roi = self._parse_roi(p.get("roi"))

        if t in ("find_image_click", "wait_image") or (t == "if_condition" and p.get("condition_type") == "image"):
            tpl_str = str(p.get("template_path", "")).strip()
            if not tpl_str:
                return False, None, screen, "尚未指定模板图片路径"
            tpl_path = self.resolve_path(tpl_str)
            res = find_template(
                screen,
                tpl_path,
                threshold=float(p.get("threshold", 0.82)),
                roi=roi,
                grayscale=bool(p.get("grayscale", False)),
                multi_scale=bool(p.get("multi_scale", False)),
            )
            msg = (
                f"匹配成功! 置信度={res.confidence:.3f}, 区域={res.rect.to_list()}"
                if res.found and res.rect
                else f"未匹配 (最高置信度={res.confidence:.3f} < {float(p.get('threshold', 0.82)):.2f})"
            )
            return res.found, res, screen, msg

        if t == "find_color_click" or (t == "if_condition" and p.get("condition_type") == "color"):
            offsets = [ColorPoint.from_dict(o) for o in (p.get("offsets") or [])]
            res = find_multi_color(
                screen,
                anchor_hex=str(p.get("anchor_hex", "#FFFFFF")),
                offsets=offsets,
                tolerance=int(p.get("tolerance", 15)),
                roi=roi,
            )
            msg = (
                f"找色成功! 命中坐标={res.center}"
                if res.found
                else f"未找到颜色 {p.get('anchor_hex')}"
            )
            return res.found, res, screen, msg

        if t == "ocr_find_click" or (t == "if_condition" and p.get("condition_type") == "ocr"):
            query = str(p.get("query", "")).strip()
            if not query:
                return False, None, screen, "尚未填写目标识别文字"
            ocr = get_ocr_engine()
            res = ocr.find_text(
                screen,
                query=query,
                roi=roi,
                match_mode=str(p.get("match_mode", "contains")),
                case_sensitive=bool(p.get("case_sensitive", False)),
                min_confidence=float(p.get("min_confidence", 0.5)),
            )
            msg = (
                f'OCR 命中 "{res.text}" (置信度={res.confidence:.2f}, 中心={res.center})'
                if res.found
                else f'OCR 未识别到 "{query}"'
            )
            return res.found, res, screen, msg

        if t == "ui_find_click" or (t == "if_condition" and p.get("condition_type") == "ui"):
            elements = self.driver.dump_ui_elements()
            res = find_ui_element(
                elements,
                text=str(p.get("text", "")),
                text_contains=str(p.get("text_contains", "")),
                resource_id=str(p.get("resource_id", "")),
                content_desc=str(p.get("content_desc", "")),
                class_name=str(p.get("class_name", "")),
                clickable_only=bool(p.get("clickable_only", False)),
            )
            msg = (
                f"找到控件 {res.label} 中心={res.center}"
                if res.found
                else f"控件树中未找到目标 ({len(elements)} 个节点)"
            )
            return res.found, res, screen, msg

        return False, None, screen, f"步骤类型 {t} 不属于识别类步骤"

    # --- Internal step dispatch ---

    def _run_step_list(self, steps: list[Step]) -> None:
        for step in steps:
            self._check_control()
            if not step.enabled:
                self._log("INFO", f"跳过已禁用步骤: {step.name}")
                continue
            self._execute_step(step)

    def _execute_step(self, step: Step) -> bool:
        self._check_control()
        if self.callbacks.on_step_start:
            self.callbacks.on_step_start(step)

        self.steps_executed += 1
        t = step.type
        p = step.params
        success = True
        detail = ""

        try:
            if t == "tap":
                count = max(1, int(p.get("click_count", 1)))
                for i in range(count):
                    tx, ty = self.driver.tap(int(p.get("x", 0)), int(p.get("y", 0)), jitter=int(p.get("jitter", 0)))
                    if i + 1 < count:
                        self._sleep(0.12)
                detail = f"点击 ({tx}, {ty}) x{count}"
                self._log("INFO", f"[{step.name}] {detail}")
                self._emit_frame(self.driver.screenshot())

            elif t == "long_press":
                tx, ty = self.driver.long_press(
                    int(p.get("x", 0)),
                    int(p.get("y", 0)),
                    duration_ms=int(p.get("duration_ms", 800)),
                    jitter=int(p.get("jitter", 0)),
                )
                detail = f"长按 ({tx}, {ty}) {p.get('duration_ms', 800)}ms"
                self._log("INFO", f"[{step.name}] {detail}")
                self._emit_frame(self.driver.screenshot())

            elif t == "swipe":
                self.driver.swipe(
                    int(p.get("x1", 0)),
                    int(p.get("y1", 0)),
                    int(p.get("x2", 0)),
                    int(p.get("y2", 0)),
                    duration_ms=int(p.get("duration_ms", 350)),
                )
                detail = f"滑动 ({p.get('x1')},{p.get('y1')})→({p.get('x2')},{p.get('y2')})"
                self._log("INFO", f"[{step.name}] {detail}")
                self._emit_frame(self.driver.screenshot())

            elif t == "wait":
                base_s = float(p.get("seconds", 1.0))
                extra_s = float(p.get("random_extra_seconds", 0.0))
                total = base_s + (random.uniform(0.0, extra_s) if extra_s > 0 else 0.0)
                detail = f"等待 {total:.2f}s"
                self._log("INFO", f"[{step.name}] {detail}")
                self._sleep(total)

            elif t == "input_text":
                txt = str(p.get("text", ""))
                self.driver.input_text(txt)
                detail = f'输入文字 "{txt}"'
                self._log("INFO", f"[{step.name}] {detail}")

            elif t == "press_key":
                key = str(p.get("key", "BACK"))
                self.driver.press_key(key)
                detail = f"按键 {key}"
                self._log("INFO", f"[{step.name}] {detail}")
                self._emit_frame(self.driver.screenshot())

            elif t == "app_control":
                act = str(p.get("action", "start"))
                pkg = str(p.get("package", "")).strip()
                if not pkg:
                    raise ValueError("应用包名不能为空")
                if act == "start":
                    self.driver.start_app(pkg)
                    detail = f"启动应用 {pkg}"
                else:
                    self.driver.stop_app(pkg)
                    detail = f"停止应用 {pkg}"
                self._log("INFO", f"[{step.name}] {detail}")

            elif t == "find_image_click":
                success, detail = self._exec_polling_find_and_click(step, kind="image")

            elif t == "wait_image":
                success, detail = self._exec_wait_image(step)

            elif t == "find_color_click":
                success, detail = self._exec_polling_find_and_click(step, kind="color")

            elif t == "ocr_find_click":
                success, detail = self._exec_polling_find_and_click(step, kind="ocr")

            elif t == "ui_find_click":
                success, detail = self._exec_polling_find_and_click(step, kind="ui")

            elif t == "loop":
                iters = int(p.get("iterations", 1))
                count = 0
                while iters <= 0 or count < iters:
                    self._check_control()
                    count += 1
                    label = f"{count}/∞" if iters <= 0 else f"{count}/{iters}"
                    self._log("INFO", f"[{step.name}] 第 {label} 轮循环")
                    self._run_step_list(step.children)
                detail = f"完成 {count} 轮循环"

            elif t == "if_condition":
                matched, res, screen, msg = self.test_recognition_step(step)
                self._emit_frame(screen, [res] if (res and res.found) else [])
                if matched:
                    self._log("SUCCESS", f"[{step.name}] 条件成立 ({msg}) -> 执行子分支")
                    self._run_step_list(step.children)
                    detail = f"条件成立: {msg}"
                else:
                    self._log("INFO", f"[{step.name}] 条件不成立 ({msg}) -> 执行 Else 分支")
                    self._run_step_list(step.else_children)
                    detail = f"条件未成立: {msg}"

            else:
                raise ValueError(f"不支持的步骤类型: {t}")

        finally:
            if self.callbacks.on_step_end:
                self.callbacks.on_step_end(step, success, detail)

        if step.delay_after_sec > 0 and t not in ("loop", "if_condition", "wait"):
            self._sleep(step.delay_after_sec)
        return success

    def _exec_polling_find_and_click(self, step: Step, kind: str) -> tuple[bool, str]:
        p = step.params
        timeout = max(0.0, float(p.get("timeout_sec", 5.0)))
        poll = max(0.05, float(p.get("poll_interval_sec", 0.4)))
        deadline = time.monotonic() + timeout

        last_msg = ""
        last_screen: Optional[np.ndarray] = None
        while True:
            self._check_control()
            found, res, screen, msg = self.test_recognition_step(step)
            last_msg = msg
            last_screen = screen
            if found and res and res.center:
                self._emit_frame(screen, [res])
                cx, cy = res.center
                cx += int(p.get("offset_x", 0))
                cy += int(p.get("offset_y", 0))
                if bool(p.get("click_on_found", True)):
                    tx, ty = self.driver.tap(cx, cy, jitter=int(p.get("jitter", 0)))
                    detail = f"{msg} -> 点击 ({tx}, {ty})"
                else:
                    detail = f"{msg} (仅识别不点击)"
                self._log("SUCCESS", f"[{step.name}] {detail}")
                return True, detail

            if time.monotonic() >= deadline:
                break
            self._sleep(min(poll, max(0.0, deadline - time.monotonic())))

        if last_screen is not None:
            self._emit_frame(last_screen, [])

        on_fail = str(p.get("on_fail", "continue"))
        self._log("WARN", f"[{step.name}] 超时未命中 ({last_msg})")
        if on_fail == "stop":
            raise RuntimeError(f"步骤 [{step.name}] 超时失败: {last_msg}")
        return False, f"超时跳过: {last_msg}"

    def _exec_wait_image(self, step: Step) -> tuple[bool, str]:
        p = step.params
        mode = str(p.get("mode", "appear"))
        timeout = max(0.0, float(p.get("timeout_sec", 15.0)))
        poll = max(0.1, float(p.get("poll_interval_sec", 0.5)))
        deadline = time.monotonic() + timeout

        while True:
            self._check_control()
            found, res, screen, msg = self.test_recognition_step(step)
            self._emit_frame(screen, [res] if (res and res.found) else [])
            if (mode == "appear" and found) or (mode == "disappear" and not found):
                detail = f"条件满足 ({mode}): {msg}"
                self._log("SUCCESS", f"[{step.name}] {detail}")
                return True, detail
            if time.monotonic() >= deadline:
                break
            self._sleep(min(poll, max(0.0, deadline - time.monotonic())))

        on_fail = str(p.get("on_fail", "stop"))
        detail = f"等待图片{mode}超时 ({timeout}s)"
        self._log("WARN", f"[{step.name}] {detail}")
        if on_fail == "stop":
            raise RuntimeError(f"步骤 [{step.name}] {detail}")
        return False, detail
