"""Android ADB & Emulator driver with auto-discovery and uiautomator support."""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import time
from typing import Optional

import cv2
import numpy as np

from autopilot.drivers.base import DeviceDriver
from autopilot.models import DeviceInfo

# Common localhost ADB ports used by mainstream Android emulators on Windows
KNOWN_EMULATOR_PORTS: list[tuple[str, int]] = [
    ("MuMu 12 #0", 16384),
    ("MuMu 12 #1", 16416),
    ("MuMu 12 #2", 16448),
    ("MuMu 6", 7555),
    ("雷电 LDPlayer #0", 5555),
    ("雷电 LDPlayer #1", 5557),
    ("雷电 LDPlayer #2", 5559),
    ("雷电 LDPlayer #3", 5561),
    ("夜神 Nox #0", 62001),
    ("夜神 Nox #1", 62025),
    ("夜神 Nox #2", 62026),
    ("逍遥 MEmu #0", 21503),
    ("逍遥 MEmu #1", 21513),
    ("蓝叠 BlueStacks #1", 5565),
    ("蓝叠 BlueStacks #2", 5575),
]

ANDROID_KEY_MAP: dict[str, str] = {
    "HOME": "3",
    "BACK": "4",
    "ENTER": "66",
    "DELETE": "67",
    "BACKSPACE": "67",
    "ESCAPE": "111",
    "RECENTS": "187",
    "APP_SWITCH": "187",
    "VOLUME_UP": "24",
    "VOLUME_DOWN": "25",
    "POWER": "26",
    "TAB": "61",
    "SPACE": "62",
}


def _find_adb_from_running_processes() -> Optional[str]:
    """On Windows, inspect running emulator processes (MuMu/LDPlayer/Nox/BlueStacks) to locate bundled adb.exe."""
    if platform.system() != "Windows":
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process | Where-Object { $_.Path -match 'MuMu|Netease|leidian|LDPlayer|Nox|MEmu|BlueStacks' } | Select-Object -ExpandProperty Path -Unique",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, creationflags=flags)
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            exe_path = line.strip()
            if not exe_path:
                continue
            cur_dir = os.path.dirname(exe_path)
            # Check same dir, parent dir, and common sibling subdirs (shell, nx_main, vmonitor/bin)
            search_dirs = [
                cur_dir,
                os.path.dirname(cur_dir),
                os.path.join(os.path.dirname(cur_dir), "shell"),
                os.path.join(os.path.dirname(cur_dir), "nx_main"),
                os.path.join(os.path.dirname(cur_dir), "nx_device", "12.0", "shell"),
                os.path.join(cur_dir, "shell"),
            ]
            for d in search_dirs:
                for name in ("adb.exe", "nox_adb.exe", "adb_server.exe"):
                    cand = os.path.join(d, name)
                    if os.path.isfile(cand):
                        return cand
    except Exception:
        return None
    return None


def find_adb_executable(custom_path: Optional[str] = None) -> str:
    """Locate adb binary via custom path, PATH, running emulator process, or common Windows drives."""
    if custom_path and os.path.isfile(custom_path):
        return custom_path

    found = shutil.which("adb")
    if found:
        return found

    if platform.system() == "Windows":
        # 1. Inspect running emulator processes first (works on ANY drive/folder!)
        from_proc = _find_adb_from_running_processes()
        if from_proc:
            return from_proc

        # 2. Check Android SDK & common install folders across C/D/E/F drives
        sdk_adb = os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe")
        if os.path.isfile(sdk_adb):
            return sdk_adb

        rel_paths = [
            r"Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
            r"Program Files\Netease\MuMu Player 12\shell\adb.exe",
            r"Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
            r"Program Files\Netease\MuMu\nx_main\adb.exe",
            r"Program Files\Netease\MuMu\nx_device\12.0\shell\adb.exe",
            r"Netease\MuMuPlayer-12.0\shell\adb.exe",
            r"MuMuPlayer-12.0\shell\adb.exe",
            r"MuMu\nx_main\adb.exe",
            r"leidian\LDPlayer9\adb.exe",
            r"LDPlayer\LDPlayer9\adb.exe",
            r"Program Files (x86)\Nox\bin\nox_adb.exe",
            r"Program Files\Microvirt\MEmu\adb.exe",
            r"Program Files\BlueStacks_nxt\HD-Adb.exe",
        ]
        for drive in ("C", "D", "E", "F"):
            for rel in rel_paths:
                cand = f"{drive}:\\{rel}"
                if os.path.isfile(cand):
                    return cand

    return "adb"


class EmulatorScanner:
    """Discovers connected ADB devices and probes common & MuMu dynamic emulator TCP ports."""

    def __init__(self, adb_path: Optional[str] = None) -> None:
        self.adb_path = find_adb_executable(adb_path)
        self.last_error: str = ""

    def _run_adb(self, args: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
        creationflags = 0
        if platform.system() == "Windows":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [self.adb_path, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=creationflags,
            )
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            self.last_error = f"未找到 adb 可执行文件 ({self.adb_path})，请点击【手动连ADB】指定 MuMu 目录下的 adb.exe"
            return -1, "", self.last_error
        except subprocess.TimeoutExpired:
            self.last_error = "ADB 命令执行超时"
            return -2, "", self.last_error

    @staticmethod
    def _is_port_open(host: str, port: int, timeout: float = 0.15) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def _discover_mumu_manager_ports(self) -> list[tuple[str, int]]:
        """Query MuMuManager.exe (bundled alongside MuMu 12 adb.exe) for exact live ADB ports."""
        if platform.system() != "Windows":
            return []
        adb_dir = os.path.dirname(self.adb_path)
        candidates = [
            os.path.join(adb_dir, "MuMuManager.exe"),
            os.path.join(os.path.dirname(adb_dir), "shell", "MuMuManager.exe"),
            os.path.join(os.path.dirname(adb_dir), "nx_main", "MuMuManager.exe"),
        ]
        mgr = next((p for p in candidates if os.path.isfile(p)), None)
        if not mgr:
            return []
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            import json as _json

            proc = subprocess.run(
                [mgr, "info", "-v", "all"],
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=flags,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            data = _json.loads(proc.stdout)
            items = [data] if isinstance(data, dict) and "adb_port" in data else (
                list(data.values()) if isinstance(data, dict) else []
            )
            ports: list[tuple[str, int]] = []
            for item in items:
                if isinstance(item, dict) and item.get("adb_port"):
                    port = int(item["adb_port"])
                    name = str(item.get("name") or f"MuMu #{item.get('index', 0)}")
                    ports.append((name, port))
            return ports
        except Exception:
            return []

    def connect_address(self, address: str) -> tuple[bool, str]:
        """Manually connect ADB to an address like 127.0.0.1:16384 or a bare port like 16384."""
        addr = address.strip()
        if addr.isdigit():
            addr = f"127.0.0.1:{addr}"
        rc, out, err = self._run_adb(["connect", addr], timeout=5.0)
        msg = (out or err).strip()
        if rc == 0 and ("connected" in msg.lower() or "already" in msg.lower()):
            return True, msg
        return False, msg or f"连接 {addr} 失败 (rc={rc})"

    def scan_and_connect_emulators(self) -> list[str]:
        """Probe MuMuManager dynamic ports and common localhost emulator ports and connect active ones."""
        self.last_error = ""
        connected: list[str] = []
        seen_ports: set[int] = set()

        candidates = list(self._discover_mumu_manager_ports()) + list(KNOWN_EMULATOR_PORTS)
        for label, port in candidates:
            if port in seen_ports:
                continue
            seen_ports.add(port)
            if self._is_port_open("127.0.0.1", port):
                addr = f"127.0.0.1:{port}"
                rc, out, _ = self._run_adb(["connect", addr], timeout=3.0)
                if rc == -1:
                    break
                if rc == 0 and ("connected" in out.lower() or "already" in out.lower()):
                    connected.append(f"{label} ({addr})")
        return connected

    def list_devices(self, auto_scan_emulators: bool = False) -> list[DeviceInfo]:
        """List all ADB devices currently visible to the ADB server."""
        self.last_error = ""
        if auto_scan_emulators:
            self.scan_and_connect_emulators()

        rc, out, err = self._run_adb(["devices", "-l"], timeout=5.0)
        if rc != 0:
            if not self.last_error:
                self.last_error = err.strip() or f"adb devices 返回错误码 {rc}"
            return []

        devices: list[DeviceInfo] = []
        port_labels = {port: label for label, port in KNOWN_EMULATOR_PORTS}

        for line in out.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            serial, status = parts[0], parts[1]
            if status != "device":
                continue

            model = serial
            for token in parts[2:]:
                if token.startswith("model:"):
                    model = token.split(":", 1)[1].replace("_", " ")
                    break

            if serial.startswith("127.0.0.1:") or serial.startswith("localhost:"):
                try:
                    port = int(serial.split(":")[1])
                    if port in port_labels:
                        model = f"{port_labels[port]} - {model}"
                except ValueError:
                    pass

            devices.append(
                DeviceInfo(
                    device_id=serial,
                    name=model,
                    driver_type="adb",
                    status="online",
                    extra={"adb_path": self.adb_path},
                )
            )
        return devices


class ADBDriver(DeviceDriver):
    """Controls Android devices and emulators via ADB (with optional uiautomator2 acceleration)."""

    def __init__(
        self,
        device_info: DeviceInfo,
        adb_path: Optional[str] = None,
        prefer_u2: bool = True,
    ) -> None:
        super().__init__(device_info)
        self.adb_path = find_adb_executable(
            adb_path or device_info.extra.get("adb_path")
        )
        self.serial = device_info.device_id
        self.prefer_u2 = prefer_u2
        self._u2_device = None

    def _subprocess_flags(self) -> int:
        if platform.system() == "Windows":
            return getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return 0

    def _adb_cmd(self, args: list[str], timeout: float = 10.0) -> bytes:
        cmd = [self.adb_path, "-s", self.serial, *args]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            creationflags=self._subprocess_flags(),
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ADB 命令失败 ({' '.join(args)}): {err}")
        return proc.stdout

    def connect(self) -> None:
        if ":" in self.serial:
            subprocess.run(
                [self.adb_path, "connect", self.serial],
                capture_output=True,
                timeout=5.0,
                creationflags=self._subprocess_flags(),
            )
        # Verify device responds
        out = self._adb_cmd(["get-state"], timeout=5.0).decode("utf-8", errors="ignore").strip()
        if out != "device":
            raise ConnectionError(f"ADB 设备未就绪: {self.serial} (state={out})")

        # Try optional uiautomator2 for faster screencap & UI hierarchy
        self._u2_device = None
        if self.prefer_u2:
            try:
                import uiautomator2 as u2  # type: ignore

                self._u2_device = u2.connect(self.serial)
            except Exception:
                self._u2_device = None

        self._connected = True

    def disconnect(self) -> None:
        self._u2_device = None
        self._connected = False

    def screenshot(self) -> np.ndarray:
        if self._u2_device is not None:
            try:
                img = self._u2_device.screenshot(format="opencv")
                if img is not None and img.size > 0:
                    return img
            except Exception:
                pass

        raw_png = self._adb_cmd(["exec-out", "screencap", "-p"], timeout=10.0)
        if not raw_png:
            raise RuntimeError("ADB 截图返回空数据")

        buf = np.frombuffer(raw_png, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            # Some older Windows ADB builds translate \n to \r\n
            raw_fixed = raw_png.replace(b"\r\n", b"\n")
            buf = np.frombuffer(raw_fixed, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("无法解码 ADB 截图 PNG 数据")
        return img

    def tap(self, x: int, y: int, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        self._adb_cmd(["shell", "input", "tap", str(tx), str(ty)], timeout=5.0)
        return (tx, ty)

    def long_press(self, x: int, y: int, duration_ms: int = 800, jitter: int = 0) -> tuple[int, int]:
        tx, ty = self.apply_jitter(x, y, jitter)
        self._adb_cmd(
            ["shell", "input", "swipe", str(tx), str(ty), str(tx), str(ty), str(max(50, duration_ms))],
            timeout=max(5.0, duration_ms / 1000.0 + 3.0),
        )
        return (tx, ty)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self._adb_cmd(
            [
                "shell",
                "input",
                "swipe",
                str(int(x1)),
                str(int(y1)),
                str(int(x2)),
                str(int(y2)),
                str(max(50, int(duration_ms))),
            ],
            timeout=max(5.0, duration_ms / 1000.0 + 3.0),
        )

    def input_text(self, text: str) -> None:
        if self._u2_device is not None:
            try:
                self._u2_device.send_keys(text, clear=False)
                return
            except Exception:
                pass

        # Fallback: escape spaces for `adb shell input text` (ASCII reliable)
        escaped = text.replace(" ", "%s").replace("&", r"\&").replace('"', r"\"")
        self._adb_cmd(["shell", "input", "text", escaped], timeout=8.0)

    def press_key(self, key: str) -> None:
        keycode = ANDROID_KEY_MAP.get(key.upper(), key)
        self._adb_cmd(["shell", "input", "keyevent", str(keycode)], timeout=5.0)

    def start_app(self, package_or_path: str) -> None:
        if self._u2_device is not None:
            try:
                self._u2_device.app_start(package_or_path)
                return
            except Exception:
                pass
        self._adb_cmd(
            ["shell", "monkey", "-p", package_or_path, "-c", "android.intent.category.LAUNCHER", "1"],
            timeout=10.0,
        )

    def stop_app(self, package_or_name: str) -> None:
        self._adb_cmd(["shell", "am", "force-stop", package_or_name], timeout=8.0)

    def dump_ui_xml(self) -> Optional[str]:
        if self._u2_device is not None:
            try:
                return self._u2_device.dump_hierarchy()
            except Exception:
                pass

        # Try streaming dump via /dev/tty first, fallback to /sdcard/autopilot_uidump.xml
        try:
            raw = self._adb_cmd(["exec-out", "uiautomator", "dump", "/dev/tty"], timeout=10.0)
            text = raw.decode("utf-8", errors="ignore")
            start = text.find("<?xml")
            end = text.rfind("</hierarchy>")
            if start != -1 and end != -1:
                return text[start : end + len("</hierarchy>")]
        except Exception:
            pass

        try:
            dump_path = "/sdcard/autopilot_uidump.xml"
            self._adb_cmd(["shell", "uiautomator", "dump", dump_path], timeout=10.0)
            time.sleep(0.1)
            raw = self._adb_cmd(["exec-out", "cat", dump_path], timeout=10.0)
            text = raw.decode("utf-8", errors="ignore")
            if "<hierarchy" in text:
                return text
        except Exception:
            return None
        return None
