"""AutoPilot Studio entrypoint — launches Desktop GUI or headless CLI runner (Workflow & Scene State Machine)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def run_cli(file_path: Path, device: str, max_ticks: int = 0) -> int:
    """Run either a SceneProfile (.scene.json) or sequential Workflow (.json) headlessly."""
    from autopilot.drivers import (
        ADBDriver,
        EmulatorScanner,
        MockDriver,
        MockSLGDriver,
        MockSLGFullDriver,
        PCWindowDriver,
    )
    from autopilot.models import DeviceInfo
    from autopilot.scene import SceneCallbacks, SceneEngine, SceneProfile
    from autopilot.workflow.runner import RunnerCallbacks, WorkflowRunner
    from autopilot.workflow.schema import Workflow

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    is_scene = raw.get("kind") == "scene_profile" or "rules" in raw

    if device == "mock_slg_full":
        driver = MockSLGFullDriver()
    elif device == "mock_slg":
        driver = MockSLGDriver()
    elif device == "mock":
        driver = MockDriver()
    elif device == "pc":
        driver = PCWindowDriver(DeviceInfo(device_id="pc:desktop", name="PC Desktop", driver_type="pc"))
    elif device == "auto":
        scanner = EmulatorScanner()
        devs = scanner.list_devices(auto_scan_emulators=True)
        if not devs:
            print("[ERROR] 未发现任何在线 ADB 模拟器设备，可使用 --device mock_slg_full 测试。")
            return 1
        driver = ADBDriver(devs[0])
    else:
        driver = ADBDriver(DeviceInfo(device_id=device, name=device, driver_type="adb"))

    if is_scene:
        profile = SceneProfile.from_dict(raw)
        engine = SceneEngine(
            driver=driver,
            base_dir=BASE_DIR,
            callbacks=SceneCallbacks(
                on_log=lambda lvl, msg: print(f"[{lvl}] {msg}"),
                on_alert=lambda rule, msg: print(f"[ALERT] {rule.name}: {msg}"),
            ),
        )
        ok = engine.run(profile, max_ticks=max_ticks)
    else:
        wf = Workflow.from_dict(raw)
        runner = WorkflowRunner(
            driver=driver,
            base_dir=BASE_DIR,
            callbacks=RunnerCallbacks(on_log=lambda lvl, msg: print(f"[{lvl}] {msg}")),
        )
        ok = runner.run(wf)

    driver.disconnect()
    return 0 if ok else 1


def run_gui(initial_file: Path | None = None) -> int:
    """Launch the PySide6 AutoPilot Studio desktop application."""
    from PySide6.QtWidgets import QApplication

    from autopilot.ui.main_window import MainWindow
    from autopilot.ui.theme import LIGHT_STYLESHEET

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(LIGHT_STYLESHEET)

    window = MainWindow(base_dir=BASE_DIR, initial_file=initial_file)
    window.show()
    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoPilot Studio — PC / 安卓模拟器游戏界面识别与自动化工作台")
    parser.add_argument("--cli", action="store_true", help="以无界面命令行模式运行")
    parser.add_argument("--workflow", "-w", type=str, default="", help="指定状态机 (.scene.json) 或顺序流程 (.json) 文件")
    parser.add_argument(
        "--device",
        "-d",
        type=str,
        default="mock_slg",
        help="命令行模式目标设备: mock_slg | mock | pc | auto | <adb_serial>",
    )
    parser.add_argument("--max-ticks", type=int, default=0, help="状态机最大巡检轮数（0=不限）")
    args = parser.parse_args()

    file_path = Path(args.workflow) if args.workflow else None
    if args.cli:
        if file_path is None:
            file_path = BASE_DIR / "workflows" / "demo_slg_idle.scene.json"
        return run_cli(file_path, args.device, max_ticks=args.max_ticks)

    return run_gui(file_path)


if __name__ == "__main__":
    raise SystemExit(main())
