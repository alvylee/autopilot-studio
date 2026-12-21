"""End-to-end tests for Workflow serialization, execution, loops, conditions, and stop/pause."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from autopilot.drivers.mock_driver import MockDriver
from autopilot.workflow.runner import RunnerCallbacks, WorkflowRunner
from autopilot.workflow.schema import Workflow, create_default_step


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_workflow_json_roundtrip(tmp_path: Path) -> None:
    wf = Workflow(name="测试流程", description="往返序列化测试")
    loop_step = create_default_step("loop", name="循环测试", iterations=2)
    loop_step.children.append(create_default_step("tap", name="点击中心", x=480, y=270))
    wf.steps.append(loop_step)

    out_path = tmp_path / "test_wf.json"
    wf.save_json(out_path)
    loaded = Workflow.load_json(out_path)

    assert loaded.name == "测试流程"
    assert len(loaded.steps) == 1
    assert loaded.steps[0].type == "loop"
    assert len(loaded.steps[0].children) == 1
    assert loaded.steps[0].children[0].params["x"] == 480


def test_demo_daily_quest_end_to_end() -> None:
    wf_path = PROJECT_ROOT / "workflows" / "demo_daily_quest.json"
    wf = Workflow.load_json(wf_path)

    driver = MockDriver()
    logs: list[tuple[str, str]] = []
    runner = WorkflowRunner(
        driver=driver,
        base_dir=PROJECT_ROOT,
        callbacks=RunnerCallbacks(on_log=lambda lvl, msg: logs.append((lvl, msg))),
    )

    ok = runner.run(wf)
    assert ok, f"Workflow failed! Logs: {logs}"
    assert driver.signed_in is True
    assert driver.battles_won == 2
    assert driver.gold == 1200 + 100 + 250 * 2
    assert driver.scene == "lobby"

    # Running a second time should skip sign-in because the red dot is gone!
    ok2 = runner.run(wf)
    assert ok2
    assert driver.battles_won == 4
    assert driver.gold == 1800 + 250 * 2


def test_runner_immediate_stop() -> None:
    wf = Workflow(name="长等待测试")
    wf.steps.append(create_default_step("wait", name="长等待", seconds=10.0))

    driver = MockDriver()
    runner = WorkflowRunner(driver=driver, base_dir=PROJECT_ROOT)

    result_holder: list[bool] = []
    t = threading.Thread(target=lambda: result_holder.append(runner.run(wf)))
    t0 = time.monotonic()
    t.start()
    time.sleep(0.2)
    runner.stop()
    t.join(timeout=2.0)
    elapsed = time.monotonic() - t0

    assert not t.is_alive()
    assert elapsed < 1.5
    assert result_holder == [False]


def test_smart_action_recorder_learns_and_replays(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    from autopilot.drivers.mock_slg_full_driver import MockSLGFullDriver
    from autopilot.workflow.recorder import SmartActionRecorder

    drv = MockSLGFullDriver()
    drv.connect()
    # Jump straight to world map for demonstrating a gathering loop
    drv.scene = "world"

    recorder = SmartActionRecorder(base_dir=tmp_path, session_id="testrec")

    # User demonstrates 4 clicks on the live screen: SEARCH -> SEARCH FARM -> GATHER -> MARCH
    clicks = [(115, 378), (480, 392), (480, 392), (480, 397)]
    for cx, cy in clicks:
        frame = drv.screenshot()
        rec = recorder.record_tap(frame, cx, cy)
        assert rec.kind in ("ocr", "image", "tap")
        drv.tap(cx, cy)

    assert drv.marches_sent == 1
    assert len(recorder.actions) == 4
    assert any(a.kind == "ocr" for a in recorder.actions)

    # Also test icon-only learning (no text, rich texture -> find_image_click)
    icon_canvas = np.full((300, 400, 3), 30, dtype=np.uint8)
    cv2.circle(icon_canvas, (120, 120), 22, (50, 210, 250), -1)
    cv2.rectangle(icon_canvas, (108, 108), (132, 132), (255, 255, 255), 3)
    icon_rec = recorder.record_tap(icon_canvas, 120, 120)
    assert icon_rec.kind == "image"
    assert (tmp_path / icon_rec.step.params["template_path"]).is_file()
    recorder.undo_last()  # remove synthetic icon step before replaying the 4-step world gather loop

    # Replay the learned 4-step workflow in a 2x loop on a fresh simulator!
    wf = recorder.build_workflow(name="示范采集", loop_count=2)
    drv2 = MockSLGFullDriver()
    drv2.connect()
    drv2.scene = "world"

    runner = WorkflowRunner(driver=drv2, base_dir=tmp_path)
    ok = runner.run(wf)
    assert ok
    assert drv2.marches_sent == 2

