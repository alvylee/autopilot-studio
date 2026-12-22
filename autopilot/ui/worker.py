"""Background QThread worker for running automation workflows cleanly off the GUI thread."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from autopilot.drivers.base import DeviceDriver
from autopilot.models import MatchResult
from autopilot.workflow.runner import RunnerCallbacks, WorkflowRunner
from autopilot.workflow.schema import Step, Workflow


class WorkflowWorker(QThread):
    """Executes a Workflow or single Step in a worker thread with thread-safe Qt signals."""

    log_emitted = Signal(str, str)  # level, message
    step_started = Signal(str)  # step.id
    step_finished = Signal(str, bool, str)  # step.id, success, detail
    frame_updated = Signal(object, object)  # np.ndarray, list[MatchResult]
    state_changed = Signal(str)  # running|paused|stopped|finished|error
    run_completed = Signal(bool)

    def __init__(
        self,
        driver: DeviceDriver,
        base_dir: Path,
        workflow: Optional[Workflow] = None,
        single_step: Optional[Step] = None,
    ) -> None:
        super().__init__()
        self.driver = driver
        self.base_dir = base_dir
        self.workflow = workflow
        self.single_step = single_step

        callbacks = RunnerCallbacks(
            on_log=lambda lvl, msg: self.log_emitted.emit(lvl, msg),
            on_step_start=lambda step: self.step_started.emit(step.id),
            on_step_end=lambda step, ok, det: self.step_finished.emit(step.id, ok, det),
            on_frame=self._on_frame,
            on_state_change=lambda st: self.state_changed.emit(st),
        )
        self.runner = WorkflowRunner(driver=driver, base_dir=base_dir, callbacks=callbacks)

    def _on_frame(self, frame: np.ndarray, matches: list[MatchResult]) -> None:
        self.frame_updated.emit(frame.copy(), list(matches))

    def run(self) -> None:
        if self.single_step is not None:
            ok = self.runner.run_single_step(self.single_step)
            self.run_completed.emit(ok)
        elif self.workflow is not None:
            ok = self.runner.run(self.workflow)
            self.run_completed.emit(ok)
        else:
            self.run_completed.emit(False)

    def pause(self) -> None:
        self.runner.pause()

    def resume(self) -> None:
        self.runner.resume()

    def stop_execution(self) -> None:
        self.runner.stop()


class SceneWorker(QThread):
    """Executes a SceneProfile state machine in a worker thread with thread-safe Qt signals."""

    log_emitted = Signal(str, str)
    scene_matched = Signal(str, int, str)  # rule.id, trigger_count, detail
    frame_updated = Signal(object, object)  # np.ndarray, list[MatchResult]
    state_changed = Signal(str)
    alert_triggered = Signal(str, str)  # rule.name, message
    run_completed = Signal(bool)

    def __init__(
        self,
        driver: DeviceDriver,
        base_dir: Path,
        profile,
        max_ticks: int = 0,
    ) -> None:
        super().__init__()
        from autopilot.scene.engine import SceneCallbacks, SceneEngine

        self.driver = driver
        self.profile = profile
        self.max_ticks = max_ticks
        callbacks = SceneCallbacks(
            on_log=lambda lvl, msg: self.log_emitted.emit(lvl, msg),
            on_scene_matched=lambda rule, cnt, det: self.scene_matched.emit(rule.id, cnt, det),
            on_frame=self._on_frame,
            on_state_change=lambda st: self.state_changed.emit(st),
            on_alert=lambda rule, msg: self.alert_triggered.emit(rule.name, msg),
        )
        self.engine = SceneEngine(driver=driver, base_dir=base_dir, callbacks=callbacks)

    def _on_frame(self, frame: np.ndarray, matches: list[MatchResult]) -> None:
        self.frame_updated.emit(frame.copy(), list(matches))

    def run(self) -> None:
        ok = self.engine.run(self.profile, max_ticks=self.max_ticks)
        self.run_completed.emit(ok)

    def pause(self) -> None:
        self.engine.pause()

    def resume(self) -> None:
        self.engine.resume()

    @property
    def is_paused(self) -> bool:
        return self.engine.is_paused

    def stop_execution(self) -> None:
        self.engine.stop()


class RoKTaskWorker(QThread):
    """Runs the zero-screenshot RoKTaskBot high-level scheduler in a background thread."""

    log_emitted = Signal(str, str)
    task_changed = Signal(str)
    frame_updated = Signal(object, object)  # np.ndarray, list[MatchResult]
    state_changed = Signal(str)
    alert_triggered = Signal(str, str)
    run_completed = Signal(bool)

    def __init__(
        self,
        driver: DeviceDriver,
        config,
        max_cycles: int = 0,
        on_calibration_needed: Optional[Callable[[object], bool]] = None,
    ) -> None:
        super().__init__()
        from autopilot.rok.bot import RoKCallbacks, RoKTaskBot

        self.driver = driver
        self.max_cycles = max_cycles
        callbacks = RoKCallbacks(
            on_log=lambda lvl, msg: self.log_emitted.emit(lvl, msg),
            on_task_change=lambda title: self.task_changed.emit(title),
            on_frame=self._on_frame,
            on_state_change=lambda st: self.state_changed.emit(st),
            on_alert=lambda title, msg: self.alert_triggered.emit(title, msg),
            on_calibration_needed=on_calibration_needed,
        )
        self.bot = RoKTaskBot(driver=driver, config=config, callbacks=callbacks)

    def _on_frame(self, frame: np.ndarray, matches: list[MatchResult]) -> None:
        self.frame_updated.emit(frame.copy(), list(matches))

    def run(self) -> None:
        ok = self.bot.run(max_cycles=self.max_cycles)
        self.run_completed.emit(ok)

    def pause(self) -> None:
        self.bot.pause()

    def resume(self) -> None:
        self.bot.resume()

    @property
    def is_paused(self) -> bool:
        return self.bot.is_paused

    def stop_execution(self) -> None:
        self.bot.stop()


