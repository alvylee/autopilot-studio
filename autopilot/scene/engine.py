"""Game Scene State Machine runtime engine with priority matching, cooldowns, and anti-stuck recovery."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import ColorPoint, MatchResult, Rect, UIElement
from autopilot.scene.schema import FeatureCondition, SceneProfile, SceneRule
from autopilot.vision.color import find_multi_color
from autopilot.vision.matcher import find_template
from autopilot.vision.ocr import get_ocr_engine
from autopilot.vision.tutorial import find_motion_hotspot, find_tutorial_spotlight
from autopilot.vision.ui_tree import find_ui_element
from autopilot.workflow.runner import RunnerCallbacks, WorkflowAborted, WorkflowRunner
from autopilot.workflow.schema import Workflow


@dataclass
class SceneEvaluation:
    """Result of evaluating a single SceneRule against a screen frame."""

    rule: SceneRule
    matched: bool
    matches: list[MatchResult] = field(default_factory=list)
    detail: str = ""


@dataclass
class SceneCallbacks:
    """Hooks for GUI or CLI observation of the SceneEngine."""

    on_log: Optional[Callable[[str, str], None]] = None
    on_scene_matched: Optional[Callable[[SceneRule, int, str], None]] = None  # rule, trigger_count, detail
    on_frame: Optional[Callable[[np.ndarray, list[MatchResult]], None]] = None
    on_state_change: Optional[Callable[[str], None]] = None
    on_alert: Optional[Callable[[SceneRule, str], None]] = None  # triggered by pause_and_alert


class SceneEngine:
    """Continuously recognizes the active game screen and triggers matching SceneRules."""

    def __init__(
        self,
        driver: DeviceDriver,
        base_dir: str | Path | None = None,
        callbacks: Optional[SceneCallbacks] = None,
    ) -> None:
        self.driver = driver
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.callbacks = callbacks or SceneCallbacks()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()

        self.trigger_counts: dict[str, int] = {}
        self.last_triggered_at: dict[str, float] = {}
        self.total_triggers = 0
        self.ticks = 0

    # --- Lifecycle controls ---

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        self._pause_event.clear()
        self._emit_state("paused")
        self._log("WARN", "界面状态机已暂停")

    def resume(self) -> None:
        self._pause_event.set()
        self._emit_state("running")
        self._log("INFO", "界面状态机继续运行")

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def _log(self, level: str, msg: str) -> None:
        if self.callbacks.on_log:
            self.callbacks.on_log(level, msg)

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
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or p.exists():
            return p
        return self.base_dir / p

    @staticmethod
    def _parse_roi(
        val: object,
        screen: Optional[np.ndarray] = None,
        ref_res: Optional[list[int]] = None,
    ) -> Optional[Rect]:
        if isinstance(val, (list, tuple)) and len(val) == 4:
            r = Rect.from_list(val)
            if r.w > 0 and r.h > 0:
                if screen is not None and ref_res and len(ref_res) == 2 and ref_res[0] > 0 and ref_res[1] > 0:
                    sh, sw = screen.shape[:2]
                    if sw != ref_res[0] or sh != ref_res[1]:
                        sx = sw / float(ref_res[0])
                        sy = sh / float(ref_res[1])
                        return Rect(
                            int(round(r.x * sx)),
                            int(round(r.y * sy)),
                            max(1, int(round(r.w * sx))),
                            max(1, int(round(r.h * sy))),
                        )
                return r
        return None

    @staticmethod
    def _scale_xy(
        x: int,
        y: int,
        screen: Optional[np.ndarray],
        ref_res: Optional[list[int]],
    ) -> tuple[int, int]:
        if screen is not None and ref_res and len(ref_res) == 2 and ref_res[0] > 0 and ref_res[1] > 0:
            sh, sw = screen.shape[:2]
            if sw != ref_res[0] or sh != ref_res[1]:
                return (int(round(x * sw / float(ref_res[0]))), int(round(y * sh / float(ref_res[1]))))
        return (int(x), int(y))

    # --- Recognition primitives (reusing a single frame per tick) ---

    def evaluate_condition(
        self,
        cond: FeatureCondition,
        screen: np.ndarray,
        ui_cache: list[Optional[list[UIElement]]],
        ocr_cache: Optional[dict[tuple[int, int, int, int], list[MatchResult]]] = None,
        ref_res: Optional[list[int]] = None,
        motion_frame_cache: Optional[list[Optional[np.ndarray]]] = None,
    ) -> tuple[bool, MatchResult]:
        p = cond.params
        roi = self._parse_roi(p.get("roi"), screen=screen, ref_res=ref_res)
        t = cond.type

        if t == "image":
            tpl_str = str(p.get("template_path", "")).strip()
            tpl_path = self._resolve_path(tpl_str) if tpl_str else None
            if tpl_path is None or not tpl_path.is_file():
                raw_res = MatchResult(found=False, label=f"待截图:{tpl_str or '未配置'}")
                return False, raw_res
            else:
                raw_res = find_template(
                    screen,
                    tpl_path,
                    threshold=float(p.get("threshold", 0.82)),
                    roi=roi,
                    grayscale=bool(p.get("grayscale", False)),
                    multi_scale=bool(p.get("multi_scale", False)),
                )
        elif t == "color":
            offsets = [ColorPoint.from_dict(o) for o in (p.get("offsets") or [])]
            raw_res = find_multi_color(
                screen,
                anchor_hex=str(p.get("anchor_hex", "#FFFFFF")),
                offsets=offsets,
                tolerance=int(p.get("tolerance", 15)),
                roi=roi,
            )
        elif t == "ocr":
            query = str(p.get("query", "")).strip()
            if not query:
                raw_res = MatchResult(found=False, label="空OCR文本")
            else:
                roi_key = tuple(roi.to_list()) if roi is not None else (0, 0, -1, -1)
                min_conf = float(p.get("min_confidence", 0.45))
                if ocr_cache is not None and roi_key in ocr_cache:
                    items = [it for it in ocr_cache[roi_key] if it.confidence >= min_conf]
                else:
                    all_items = get_ocr_engine().recognize(screen, roi=roi, min_confidence=0.35)
                    if ocr_cache is not None:
                        ocr_cache[roi_key] = all_items
                    items = [it for it in all_items if it.confidence >= min_conf]
                raw_res = self._match_ocr_items(
                    items,
                    query=query,
                    match_mode=str(p.get("match_mode", "contains")),
                    case_sensitive=bool(p.get("case_sensitive", False)),
                )
        elif t == "ui":
            if ui_cache[0] is None:
                ui_cache[0] = self.driver.dump_ui_elements()
            raw_res = find_ui_element(
                ui_cache[0],
                text=str(p.get("text", "")),
                text_contains=str(p.get("text_contains", "")),
                resource_id=str(p.get("resource_id", "")),
                content_desc=str(p.get("content_desc", "")),
                class_name=str(p.get("class_name", "")),
                clickable_only=bool(p.get("clickable_only", False)),
            )
        elif t == "spotlight":
            raw_res = find_tutorial_spotlight(
                screen,
                dim_threshold=int(p.get("dim_threshold", 85)),
                bright_threshold=int(p.get("bright_threshold", 135)),
                min_dim_ratio=float(p.get("min_dim_ratio", 0.45)),
                min_area=int(p.get("min_area", 800)),
                max_area_ratio=float(p.get("max_area_ratio", 0.35)),
                roi=roi,
            )
        elif t == "motion":
            interval = max(0.05, float(p.get("interval_sec", 0.25)))
            if motion_frame_cache is not None and motion_frame_cache[0] is not None:
                frame2 = motion_frame_cache[0]
            else:
                self._sleep(interval)
                frame2 = self.driver.screenshot()
                if motion_frame_cache is not None:
                    motion_frame_cache[0] = frame2
            raw_res = find_motion_hotspot(
                screen,
                frame2,
                diff_threshold=int(p.get("diff_threshold", 24)),
                min_area=int(p.get("min_area", 180)),
                max_area_ratio=float(p.get("max_area_ratio", 0.22)),
                roi=roi,
            )
        else:
            raw_res = MatchResult(found=False, label=t)

        passed = (not raw_res.found) if cond.negate else raw_res.found
        return passed, raw_res

    @staticmethod
    def _match_ocr_items(
        items: list[MatchResult],
        query: str,
        match_mode: str = "contains",
        case_sensitive: bool = False,
    ) -> MatchResult:
        import re

        target = query if case_sensitive else query.lower()
        flags = 0 if case_sensitive else re.IGNORECASE
        best: Optional[MatchResult] = None
        for item in items:
            candidate = item.text if case_sensitive else item.text.lower()
            if match_mode == "exact":
                matched = candidate.strip() == target.strip()
            elif match_mode == "regex":
                matched = re.search(query, item.text, flags=flags) is not None
            else:
                matched = target in candidate
            if matched and (best is None or item.confidence > best.confidence):
                best = item
        return best if best is not None else MatchResult(found=False, confidence=0.0, label=query, text="")

    def evaluate_rule(
        self,
        rule: SceneRule,
        screen: np.ndarray,
        ui_cache: Optional[list[Optional[list[UIElement]]]] = None,
        ocr_cache: Optional[dict[tuple[int, int, int, int], list[MatchResult]]] = None,
        ref_res: Optional[list[int]] = None,
        motion_frame_cache: Optional[list[Optional[np.ndarray]]] = None,
    ) -> SceneEvaluation:
        if not rule.conditions:
            return SceneEvaluation(rule=rule, matched=False, detail="未配置识别特征")

        cache = ui_cache if ui_cache is not None else [None]
        m_cache = motion_frame_cache if motion_frame_cache is not None else [None]
        positive_matches: list[MatchResult] = []
        cond_results: list[bool] = []

        for cond in rule.conditions:
            passed, res = self.evaluate_condition(
                cond,
                screen,
                cache,
                ocr_cache=ocr_cache,
                ref_res=ref_res,
                motion_frame_cache=m_cache,
            )
            cond_results.append(passed)
            if res.found and not cond.negate:
                positive_matches.append(res)
            # Short-circuit optimization
            if rule.match_logic == "all" and not passed:
                return SceneEvaluation(rule=rule, matched=False, detail=f"特征未满足: {cond.summary()}")
            if rule.match_logic == "any" and passed:
                return SceneEvaluation(
                    rule=rule,
                    matched=True,
                    matches=positive_matches,
                    detail=f"命中特征: {cond.summary()}",
                )

        matched = all(cond_results) if rule.match_logic == "all" else any(cond_results)
        detail = (
            f"命中 {len(positive_matches)} 项特征"
            if matched
            else "特征组合未满足"
        )
        return SceneEvaluation(rule=rule, matched=matched, matches=positive_matches, detail=detail)

    def identify_current_scene(
        self,
        profile: SceneProfile,
    ) -> tuple[np.ndarray, list[SceneEvaluation]]:
        """One-shot diagnostic: evaluate all enabled rules against the live screen."""
        if not self.driver.is_connected:
            self.driver.connect()
        screen = self.driver.screenshot()
        ui_cache: list[Optional[list[UIElement]]] = [None]
        ocr_cache: dict[tuple[int, int, int, int], list[MatchResult]] = {}
        motion_cache: list[Optional[np.ndarray]] = [None]
        evals: list[SceneEvaluation] = []
        for rule in profile.sorted_rules():
            if not rule.enabled:
                continue
            evals.append(
                self.evaluate_rule(
                    rule,
                    screen,
                    ui_cache,
                    ocr_cache=ocr_cache,
                    ref_res=profile.reference_resolution,
                    motion_frame_cache=motion_cache,
                )
            )
        return screen, evals

    # --- Main state machine loop ---

    def run(
        self,
        profile: SceneProfile,
        max_ticks: int = 0,
    ) -> bool:
        """Run the state machine loop until stopped, stop_machine rule fires, or limits reached."""
        self._stop_event.clear()
        self._pause_event.set()
        self.trigger_counts = {}
        self.last_triggered_at = {}
        self.total_triggers = 0
        self.ticks = 0

        if not self.driver.is_connected:
            self.driver.connect()

        self._emit_state("running")
        self._log(
            "INFO",
            f"启动界面状态机: {profile.name}（共 {len([r for r in profile.rules if r.enabled])} 条启用规则）",
        )

        start_time = time.monotonic()
        last_activity_time = start_time

        try:
            while True:
                self._check_control()
                now = time.monotonic()

                if profile.max_runtime_sec > 0 and (now - start_time) >= profile.max_runtime_sec:
                    self._log("SUCCESS", f"已达到设定最大运行时长 ({profile.max_runtime_sec:.0f}s)，自动结束。")
                    self._emit_state("finished")
                    return True

                if max_ticks > 0 and self.ticks >= max_ticks:
                    self._log("SUCCESS", f"已完成 {max_ticks} 轮界面扫描，自动结束。")
                    self._emit_state("finished")
                    return True

                self.ticks += 1
                screen = self.driver.screenshot()
                ui_cache: list[Optional[list[UIElement]]] = [None]
                ocr_cache: dict[tuple[int, int, int, int], list[MatchResult]] = {}
                motion_cache: list[Optional[np.ndarray]] = [None]
                fired_rule: Optional[SceneRule] = None

                for rule in profile.sorted_rules():
                    self._check_control()
                    if not rule.enabled:
                        continue
                    count = self.trigger_counts.get(rule.id, 0)
                    if rule.max_triggers > 0 and count >= rule.max_triggers:
                        continue
                    last_ts = self.last_triggered_at.get(rule.id, -1e9)
                    if rule.cooldown_sec > 0 and (now - last_ts) < rule.cooldown_sec:
                        continue

                    ev = self.evaluate_rule(
                        rule,
                        screen,
                        ui_cache,
                        ocr_cache=ocr_cache,
                        ref_res=profile.reference_resolution,
                        motion_frame_cache=motion_cache,
                    )
                    if ev.matched:
                        fired_rule = rule
                        self._emit_frame(screen, ev.matches)
                        should_stop = self._execute_rule_action(
                            rule,
                            ev.matches,
                            screen=screen,
                            ref_res=profile.reference_resolution,
                        )
                        self.trigger_counts[rule.id] = count + 1
                        self.last_triggered_at[rule.id] = time.monotonic()
                        self.total_triggers += 1
                        last_activity_time = time.monotonic()

                        if self.callbacks.on_scene_matched:
                            self.callbacks.on_scene_matched(
                                rule, self.trigger_counts[rule.id], ev.detail
                            )

                        if should_stop:
                            self._log("SUCCESS", f"界面规则 [{rule.name}] 触发结束挂机指令。")
                            self._emit_state("finished")
                            return True

                        if rule.delay_after_sec > 0:
                            self._sleep(rule.delay_after_sec)
                        break

                if fired_rule is None:
                    self._emit_frame(screen, [])
                    # Anti-stuck fallback if idle for too long
                    idle_secs = time.monotonic() - last_activity_time
                    if (
                        profile.idle_timeout_sec > 0
                        and profile.idle_fallback_action != "none"
                        and idle_secs >= profile.idle_timeout_sec
                    ):
                        self._run_idle_fallback(profile, screen=screen)
                        last_activity_time = time.monotonic()

                self._sleep(max(0.05, profile.poll_interval_sec))

        except WorkflowAborted:
            self._emit_state("stopped")
            self._log("WARN", "界面状态机已停止。")
            return False
        except Exception as exc:
            self._emit_state("error")
            self._log("ERROR", f"界面状态机运行异常: {exc}")
            return False

    def _execute_rule_action(
        self,
        rule: SceneRule,
        matches: list[MatchResult],
        screen: Optional[np.ndarray] = None,
        ref_res: Optional[list[int]] = None,
    ) -> bool:
        """Execute matched rule's action. Returns True if machine should stop."""
        mode = rule.action_mode
        if mode == "stop_machine":
            self._log("SUCCESS", f"[P{rule.priority} · {rule.name}] 识别到结束界面 -> 停止挂机")
            return True

        if mode == "pause_and_alert":
            alert_msg = f"检测到需要人工处理的界面：【{rule.name}】，已自动暂停挂机，请手动处理后再继续。"
            self._log("WARN", f"[P{rule.priority} · {rule.name}] {alert_msg}")
            if self.callbacks.on_alert:
                self.callbacks.on_alert(rule, alert_msg)
            self.pause()
            return False

        if mode == "click_matched":
            target: Optional[MatchResult] = None
            if matches:
                idx = max(0, min(len(matches) - 1, rule.click_condition_index))
                target = matches[idx]
            if target is not None and target.center is not None:
                off_x, off_y = self._scale_xy(rule.click_offset_x, rule.click_offset_y, screen, ref_res)
                cx = target.center[0] + off_x
                cy = target.center[1] + off_y
                tx, ty = self.driver.tap(cx, cy, jitter=rule.jitter)
                self._log(
                    "SUCCESS",
                    f"[P{rule.priority} · {rule.name}] 识别成功 ({target.label}) -> 点击 ({tx}, {ty})",
                )
                if rule.steps:
                    self._run_sub_steps(rule, screen=screen, ref_res=ref_res)
            else:
                self._log(
                    "WARN",
                    f"[P{rule.priority} · {rule.name}] 界面已匹配，但无可点击坐标（请改用自定义动作或非取反特征）",
                )
            return False

        if mode == "steps":
            self._log("SUCCESS", f"[P{rule.priority} · {rule.name}] 识别成功 -> 执行 {len(rule.steps)} 个子步骤")
            self._run_sub_steps(rule, screen=screen, ref_res=ref_res)
            return False

        return False

    def _run_sub_steps(
        self,
        rule: SceneRule,
        screen: Optional[np.ndarray] = None,
        ref_res: Optional[list[int]] = None,
    ) -> None:
        import copy as _copy

        sub_runner = WorkflowRunner(
            driver=self.driver,
            base_dir=self.base_dir,
            callbacks=RunnerCallbacks(
                on_log=self.callbacks.on_log,
                on_frame=self.callbacks.on_frame,
            ),
        )
        for raw_step in rule.steps:
            self._check_control()
            if not raw_step.enabled:
                continue
            step = _copy.deepcopy(raw_step)
            if step.type in ("tap", "long_press") and ref_res:
                sx, sy = self._scale_xy(
                    int(step.params.get("x", 0)),
                    int(step.params.get("y", 0)),
                    screen,
                    ref_res,
                )
                step.params["x"], step.params["y"] = sx, sy
            sub_runner.run_single_step(step)

    def _run_idle_fallback(self, profile: SceneProfile, screen: Optional[np.ndarray] = None) -> None:
        act = profile.idle_fallback_action
        if act == "press_back":
            self._log("WARN", f"已连续 {profile.idle_timeout_sec:.0f}s 未识别到已知界面，执行防卡死兜底: 按返回键")
            self.driver.press_key("BACK")
        elif act == "tap_safe_corner":
            x, y = self._scale_xy(
                profile.safe_tap_xy[0], profile.safe_tap_xy[1], screen, profile.reference_resolution
            )
            self._log("WARN", f"已连续 {profile.idle_timeout_sec:.0f}s 未识别到已知界面，执行防卡死兜底: 点击 ({x}, {y})")
            self.driver.tap(x, y, jitter=2)
