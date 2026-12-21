"""Data models and JSON serialization for the Game Scene State Machine."""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autopilot.workflow.schema import Step


CONDITION_TYPES: dict[str, str] = {
    "image": "找图特征 (OpenCV)",
    "color": "找色/多点找色特征",
    "ocr": "OCR 文字特征",
    "ui": "ADB 控件特征",
    "spotlight": "聚光灯高亮检测 (零截图教程)",
    "motion": "动态引导手指/光圈 (帧差检测)",
}

RULE_CATEGORIES: list[str] = [
    "异常/弹窗",
    "新手教程",
    "建筑升级",
    "野外采集",
    "攻打野蛮人",
    "收菜/红点",
    "通用导航",
]

ACTION_MODES: dict[str, str] = {
    "click_matched": "直接点击命中的特征位置",
    "steps": "执行自定义动作序列",
    "pause_and_alert": "暂停并提醒人工接管（如验证弹窗）",
    "stop_machine": "自动停止挂机（到达目标界面）",
}


@dataclass
class FeatureCondition:
    """One visual or UI feature that helps identify a game screen."""

    type: str = "image"  # "image" | "color" | "ocr" | "ui" | "spotlight" | "motion"
    negate: bool = False  # True = condition passes when feature is NOT found
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def default_params(cls, cond_type: str) -> dict[str, Any]:
        if cond_type == "image":
            return {
                "template_path": "",
                "threshold": 0.82,
                "roi": None,
                "grayscale": False,
                "multi_scale": False,
            }
        if cond_type == "color":
            return {
                "anchor_hex": "#E53935",
                "offsets": [],
                "tolerance": 15,
                "roi": None,
            }
        if cond_type == "ocr":
            return {
                "query": "",
                "match_mode": "contains",
                "case_sensitive": False,
                "min_confidence": 0.45,
                "roi": None,
            }
        if cond_type == "ui":
            return {
                "text": "",
                "text_contains": "",
                "resource_id": "",
                "content_desc": "",
                "class_name": "",
                "clickable_only": False,
            }
        if cond_type == "spotlight":
            return {
                "dim_threshold": 85,
                "bright_threshold": 135,
                "min_dim_ratio": 0.45,
                "min_area": 800,
                "max_area_ratio": 0.35,
                "roi": None,
            }
        if cond_type == "motion":
            return {
                "interval_sec": 0.25,
                "diff_threshold": 24,
                "min_area": 180,
                "max_area_ratio": 0.22,
                "roi": None,
            }
        return {}

    @classmethod
    def create(cls, cond_type: str = "image", negate: bool = False, **overrides: Any) -> "FeatureCondition":
        params = cls.default_params(cond_type)
        params.update(overrides)
        return cls(type=cond_type, negate=negate, params=params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "negate": self.negate,
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureCondition":
        ctype = str(data.get("type", "image"))
        merged = cls.default_params(ctype)
        merged.update(data.get("params", {}))
        return cls(
            type=ctype,
            negate=bool(data.get("negate", False)),
            params=merged,
        )

    def summary(self) -> str:
        prefix = "[不存在] " if self.negate else ""
        p = self.params
        if self.type == "image":
            tpl = Path(str(p.get("template_path", ""))).name or "未选模板"
            return f"{prefix}找图: {tpl} ≥{float(p.get('threshold', 0.82)):.2f}"
        if self.type == "color":
            n = len(p.get("offsets") or [])
            return f"{prefix}找色: {p.get('anchor_hex', '#FFFFFF')} (+{n}点)"
        if self.type == "ocr":
            return f'{prefix}OCR: "{p.get("query", "")}"'
        if self.type == "ui":
            tgt = p.get("text") or p.get("text_contains") or p.get("resource_id") or p.get("content_desc") or "未设置"
            return f"{prefix}控件: {tgt}"
        if self.type == "spotlight":
            return f"{prefix}聚光灯高亮 (暗区≥{int(float(p.get('min_dim_ratio', 0.45))*100)}%)"
        if self.type == "motion":
            return f"{prefix}动态引导帧差 ({float(p.get('interval_sec', 0.25)):.2f}s)"
        return f"{prefix}{self.type}"


@dataclass
class SceneRule:
    """Maps a recognized game screen (via 1+ FeatureConditions) to an automated action."""

    name: str = "新建界面规则"
    id: str = field(default_factory=lambda: f"rule_{uuid.uuid4().hex[:8]}")
    enabled: bool = True
    priority: int = 50
    category: str = "收菜/红点"
    match_logic: str = "all"  # "all" (AND) | "any" (OR)
    conditions: list[FeatureCondition] = field(default_factory=list)

    # Action configuration
    action_mode: str = "click_matched"  # "click_matched" | "steps" | "stop_machine"
    click_condition_index: int = 0  # Which matched condition's box to click when action_mode == "click_matched"
    click_offset_x: int = 0
    click_offset_y: int = 0
    jitter: int = 3
    steps: list[Step] = field(default_factory=list)

    # Execution guardrails
    cooldown_sec: float = 1.0
    max_triggers: int = 0  # 0 = unlimited
    delay_after_sec: float = 0.4

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "enabled": self.enabled,
            "priority": int(self.priority),
            "category": self.category,
            "match_logic": self.match_logic,
            "conditions": [c.to_dict() for c in self.conditions],
            "action_mode": self.action_mode,
            "click_condition_index": int(self.click_condition_index),
            "click_offset_x": int(self.click_offset_x),
            "click_offset_y": int(self.click_offset_y),
            "jitter": int(self.jitter),
            "steps": [s.to_dict() for s in self.steps],
            "cooldown_sec": float(self.cooldown_sec),
            "max_triggers": int(self.max_triggers),
            "delay_after_sec": float(self.delay_after_sec),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneRule":
        return cls(
            id=str(data.get("id") or f"rule_{uuid.uuid4().hex[:8]}"),
            name=str(data.get("name", "未命名界面规则")),
            enabled=bool(data.get("enabled", True)),
            priority=int(data.get("priority", 50)),
            category=str(data.get("category", "收菜/红点")),
            match_logic=str(data.get("match_logic", "all")),
            conditions=[FeatureCondition.from_dict(c) for c in data.get("conditions", [])],
            action_mode=str(data.get("action_mode", "click_matched")),
            click_condition_index=int(data.get("click_condition_index", 0)),
            click_offset_x=int(data.get("click_offset_x", 0)),
            click_offset_y=int(data.get("click_offset_y", 0)),
            jitter=int(data.get("jitter", 3)),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            cooldown_sec=float(data.get("cooldown_sec", 1.0)),
            max_triggers=int(data.get("max_triggers", 0)),
            delay_after_sec=float(data.get("delay_after_sec", 0.4)),
        )


@dataclass
class SceneProfile:
    """Collection of prioritized SceneRules plus polling, resolution scaling, and anti-stuck settings."""

    name: str = "新建游戏界面状态机"
    description: str = ""
    version: str = "1.0"
    reference_resolution: list[int] | None = None  # e.g. [1280, 720] for auto-scaling ROI & offsets
    poll_interval_sec: float = 0.45
    max_runtime_sec: float = 0.0  # 0 = run until stopped or stop_machine triggered
    idle_timeout_sec: float = 20.0
    idle_fallback_action: str = "press_back"  # "none" | "press_back" | "tap_safe_corner"
    safe_tap_xy: list[int] = field(default_factory=lambda: [20, 20])
    rules: list[SceneRule] = field(default_factory=list)

    def sorted_rules(self) -> list[SceneRule]:
        return sorted(self.rules, key=lambda r: r.priority, reverse=True)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": "scene_profile",
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "poll_interval_sec": float(self.poll_interval_sec),
            "max_runtime_sec": float(self.max_runtime_sec),
            "idle_timeout_sec": float(self.idle_timeout_sec),
            "idle_fallback_action": self.idle_fallback_action,
            "safe_tap_xy": [int(self.safe_tap_xy[0]), int(self.safe_tap_xy[1])],
            "rules": [r.to_dict() for r in self.rules],
        }
        if self.reference_resolution and len(self.reference_resolution) == 2:
            data["reference_resolution"] = [int(self.reference_resolution[0]), int(self.reference_resolution[1])]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneProfile":
        safe_xy = data.get("safe_tap_xy", [20, 20])
        if not isinstance(safe_xy, list) or len(safe_xy) != 2:
            safe_xy = [20, 20]
        ref_res = data.get("reference_resolution")
        if isinstance(ref_res, list) and len(ref_res) == 2 and ref_res[0] > 0 and ref_res[1] > 0:
            parsed_ref = [int(ref_res[0]), int(ref_res[1])]
        else:
            parsed_ref = None
        return cls(
            name=str(data.get("name", "未命名状态机方案")),
            description=str(data.get("description", "")),
            version=str(data.get("version", "1.0")),
            reference_resolution=parsed_ref,
            poll_interval_sec=float(data.get("poll_interval_sec", 0.45)),
            max_runtime_sec=float(data.get("max_runtime_sec", 0.0)),
            idle_timeout_sec=float(data.get("idle_timeout_sec", 20.0)),
            idle_fallback_action=str(data.get("idle_fallback_action", "press_back")),
            safe_tap_xy=[int(safe_xy[0]), int(safe_xy[1])],
            rules=[SceneRule.from_dict(r) for r in data.get("rules", [])],
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "SceneProfile":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)
