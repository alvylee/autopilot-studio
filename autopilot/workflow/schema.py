"""Workflow and Step data models with JSON serialization and step catalog."""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


STEP_CATALOG: dict[str, dict[str, Any]] = {
    # --- 图像与颜色 ---
    "find_image_click": {
        "label": "找图点击",
        "category": "图像与颜色",
        "summary": "OpenCV 模板匹配查找目标图片并点击",
        "defaults": {
            "template_path": "",
            "threshold": 0.82,
            "timeout_sec": 5.0,
            "poll_interval_sec": 0.4,
            "roi": None,  # [x, y, w, h] or None
            "grayscale": False,
            "multi_scale": False,
            "offset_x": 0,
            "offset_y": 0,
            "jitter": 3,
            "click_on_found": True,
            "on_fail": "continue",  # "continue" | "stop"
        },
    },
    "wait_image": {
        "label": "等待图片",
        "category": "图像与颜色",
        "summary": "等待指定图片在画面中出现或消失",
        "defaults": {
            "template_path": "",
            "mode": "appear",  # "appear" | "disappear"
            "threshold": 0.82,
            "timeout_sec": 15.0,
            "poll_interval_sec": 0.5,
            "roi": None,
            "grayscale": False,
            "multi_scale": False,
            "on_fail": "stop",
        },
    },
    "find_color_click": {
        "label": "找色/多点找色",
        "category": "图像与颜色",
        "summary": "按单点或多点相对偏移找色并点击",
        "defaults": {
            "anchor_hex": "#E53935",
            "offsets": [],  # [{"dx": 5, "dy": 0, "color_hex": "#FFFFFF", "tolerance": 15}]
            "tolerance": 15,
            "roi": None,
            "timeout_sec": 3.0,
            "poll_interval_sec": 0.3,
            "offset_x": 0,
            "offset_y": 0,
            "jitter": 2,
            "click_on_found": True,
            "on_fail": "continue",
        },
    },
    # --- 文字与控件 ---
    "ocr_find_click": {
        "label": "OCR 找字点击",
        "category": "文字与控件",
        "summary": "离线识别画面文字并点击目标文本",
        "defaults": {
            "query": "",
            "match_mode": "contains",  # "contains" | "exact" | "regex"
            "case_sensitive": False,
            "min_confidence": 0.5,
            "roi": None,
            "timeout_sec": 5.0,
            "poll_interval_sec": 0.5,
            "offset_x": 0,
            "offset_y": 0,
            "jitter": 3,
            "click_on_found": True,
            "on_fail": "continue",
        },
    },
    "ui_find_click": {
        "label": "ADB 控件点击",
        "category": "文字与控件",
        "summary": "通过 Android 控件树 (text/id/desc) 精准定位点击",
        "defaults": {
            "text": "",
            "text_contains": "",
            "resource_id": "",
            "content_desc": "",
            "class_name": "",
            "clickable_only": False,
            "timeout_sec": 5.0,
            "poll_interval_sec": 0.5,
            "jitter": 2,
            "click_on_found": True,
            "on_fail": "continue",
        },
    },
    # --- 基础操作 ---
    "tap": {
        "label": "点击坐标",
        "category": "基础操作",
        "summary": "点击屏幕固定坐标（支持随机抖动）",
        "defaults": {
            "x": 480,
            "y": 270,
            "jitter": 3,
            "click_count": 1,
        },
    },
    "long_press": {
        "label": "长按坐标",
        "category": "基础操作",
        "summary": "在指定坐标长按一段时间",
        "defaults": {
            "x": 480,
            "y": 270,
            "duration_ms": 800,
            "jitter": 2,
        },
    },
    "swipe": {
        "label": "滑动屏幕",
        "category": "基础操作",
        "summary": "从起点滑动拖拽到终点",
        "defaults": {
            "x1": 600,
            "y1": 300,
            "x2": 300,
            "y2": 300,
            "duration_ms": 350,
        },
    },
    "wait": {
        "label": "延时等待",
        "category": "基础操作",
        "summary": "暂停固定或随机时间",
        "defaults": {
            "seconds": 1.0,
            "random_extra_seconds": 0.0,
        },
    },
    "input_text": {
        "label": "输入文字",
        "category": "基础操作",
        "summary": "向当前焦点输入框输入文本",
        "defaults": {
            "text": "",
        },
    },
    "press_key": {
        "label": "系统按键",
        "category": "基础操作",
        "summary": "发送返回、主页、回车等系统按键",
        "defaults": {
            "key": "BACK",
        },
    },
    "app_control": {
        "label": "应用启停",
        "category": "基础操作",
        "summary": "启动或关闭指定包名的 Android App",
        "defaults": {
            "action": "start",  # "start" | "stop"
            "package": "",
        },
    },
    # --- 流程控制 ---
    "loop": {
        "label": "循环块",
        "category": "流程控制",
        "summary": "重复执行子步骤（0 表示无限循环）",
        "defaults": {
            "iterations": 3,
        },
    },
    "if_condition": {
        "label": "条件判断",
        "category": "流程控制",
        "summary": "检测图片/颜色/OCR/控件，成立执行子步骤，否则执行 Else 分支",
        "defaults": {
            "condition_type": "image",  # "image" | "color" | "ocr" | "ui"
            "template_path": "",
            "threshold": 0.82,
            "anchor_hex": "#E53935",
            "offsets": [],
            "tolerance": 15,
            "query": "",
            "match_mode": "contains",
            "text": "",
            "text_contains": "",
            "resource_id": "",
            "roi": None,
        },
    },
}


@dataclass
class Step:
    """Single automation action or control-flow container step."""

    type: str
    name: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    delay_after_sec: float = 0.2
    children: list["Step"] = field(default_factory=list)
    else_children: list["Step"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "enabled": self.enabled,
            "delay_after_sec": self.delay_after_sec,
            "params": copy.deepcopy(self.params),
        }
        if self.children:
            data["children"] = [c.to_dict() for c in self.children]
        if self.else_children:
            data["else_children"] = [c.to_dict() for c in self.else_children]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Step":
        step_type = str(data.get("type", "wait"))
        meta = STEP_CATALOG.get(step_type, {})
        merged_params = copy.deepcopy(meta.get("defaults", {}))
        merged_params.update(data.get("params", {}))
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:8]),
            type=step_type,
            name=str(data.get("name") or meta.get("label", step_type)),
            enabled=bool(data.get("enabled", True)),
            params=merged_params,
            delay_after_sec=float(data.get("delay_after_sec", 0.2)),
            children=[cls.from_dict(c) for c in data.get("children", [])],
            else_children=[cls.from_dict(c) for c in data.get("else_children", [])],
        )

    def brief_description(self) -> str:
        """One-line human-readable summary shown in the workflow tree."""
        p = self.params
        t = self.type
        if t == "tap":
            return f"({p.get('x', 0)}, {p.get('y', 0)}) ±{p.get('jitter', 0)}px"
        if t == "long_press":
            return f"({p.get('x', 0)}, {p.get('y', 0)}) {p.get('duration_ms', 800)}ms"
        if t == "swipe":
            return f"({p.get('x1')},{p.get('y1')}) → ({p.get('x2')},{p.get('y2')})"
        if t == "wait":
            extra = p.get("random_extra_seconds", 0.0)
            return f"{p.get('seconds', 1.0)}s" + (f" (+0~{extra}s)" if extra else "")
        if t == "find_image_click":
            tpl = Path(str(p.get("template_path", ""))).name or "未选择模板"
            return f"{tpl} ≥{p.get('threshold', 0.82):.2f}"
        if t == "wait_image":
            tpl = Path(str(p.get("template_path", ""))).name or "未选择模板"
            mode = "出现" if p.get("mode") == "appear" else "消失"
            return f"等待{mode}: {tpl}"
        if t == "find_color_click":
            n_off = len(p.get("offsets") or [])
            return f"{p.get('anchor_hex', '#FFFFFF')} (+{n_off}点)"
        if t == "ocr_find_click":
            return f'OCR "{p.get("query", "")}"'
        if t == "ui_find_click":
            target = p.get("text") or p.get("text_contains") or p.get("resource_id") or p.get("content_desc") or "未设置"
            return f"控件: {target}"
        if t == "input_text":
            return f'"{p.get("text", "")}"'
        if t == "press_key":
            return f"按键: {p.get('key', 'BACK')}"
        if t == "app_control":
            act = "启动" if p.get("action") == "start" else "关闭"
            return f"{act}: {p.get('package', '')}"
        if t == "loop":
            iters = int(p.get("iterations", 1))
            return "无限循环" if iters <= 0 else f"循环 {iters} 次"
        if t == "if_condition":
            return f"如果 [{p.get('condition_type', 'image')}] 成立"
        return ""


def create_default_step(step_type: str, name: str | None = None, **overrides: Any) -> Step:
    """Create a new Step populated with default parameters from STEP_CATALOG."""
    if step_type not in STEP_CATALOG:
        raise ValueError(f"未知步骤类型: {step_type}")
    meta = STEP_CATALOG[step_type]
    params = copy.deepcopy(meta["defaults"])
    params.update(overrides)
    return Step(
        type=step_type,
        name=name or meta["label"],
        params=params,
    )


@dataclass
class Workflow:
    """Complete automation workflow document."""

    name: str = "未命名自动化流程"
    description: str = ""
    version: str = "1.0"
    steps: list[Step] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Workflow":
        return cls(
            name=str(data.get("name", "未命名自动化流程")),
            description=str(data.get("description", "")),
            version=str(data.get("version", "1.0")),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "Workflow":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)
