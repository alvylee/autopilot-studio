from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

UNIQUE_BUILDINGS: frozenset[str] = frozenset(
    {
        "市政厅",
        "学院",
        "工人小屋",
        "建筑工人小屋",
        "兵营",
        "靶场",
        "马厩",
        "攻城武器厂",
        "警戒塔",
        "城墙",
        "商栈",
        "联盟中心",
        "仓库",
        "酒馆",
        "斥候营地",
        "铁匠铺",
        "驿站",
        "纪念碑",
    }
)


@dataclass
class GovernorProfile:
    key: str
    governor_id: str = ""
    name: str = ""
    alliance: str = ""
    # 建筑名 -> [[x, y], ...] (1280x720 参考坐标；使用列表兼容多座同类建筑如农场/伐木场)
    buildings: dict[str, list[list[int]]] = field(default_factory=dict)
    # 建筑名 -> [{"view": "south", "x": 520, "y": 340, "dx": 0, "dy": 210, "zoom": 0}, ...]
    building_anchors: dict[str, list[dict]] = field(default_factory=dict)
    tech_academy_pos: Optional[list[int]] = None
    upgrade_building_positions: list[list[int]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def has_buildings(self) -> bool:
        return bool(self.building_anchors or self.buildings)

    def first_pos(self, building_name: str) -> Optional[tuple[int, int]]:
        arr = self.building_anchors.get(building_name)
        if arr:
            return (int(arr[0]["x"]), int(arr[0]["y"]))
        pts = self.buildings.get(building_name)
        if not pts:
            return None
        return (int(pts[0][0]), int(pts[0][1]))

    def record_building_anchor(
        self,
        name: str,
        x: int,
        y: int,
        view: str = "center",
        cam_dx: float = 0.0,
        cam_dy: float = 0.0,
        zoom: int = 0,
        dedupe_px: int = 55,
    ) -> bool:
        clean = name.strip()
        if not clean:
            return False
        entry = {
            "view": view,
            "x": int(x),
            "y": int(y),
            "dx": round(float(cam_dx), 1),
            "dy": round(float(cam_dy), 1),
            "zoom": int(zoom),
        }
        # Compare in canonical center-frame world space so same building seen from 2 views dedupes cleanly
        wx, wy = int(x) - cam_dx, int(y) - cam_dy
        arr = self.building_anchors.setdefault(clean, [])
        for old in arr:
            owx = old.get("x", 0) - old.get("dx", 0.0)
            owy = old.get("y", 0) - old.get("dy", 0.0)
            if abs(owx - wx) <= dedupe_px and abs(owy - wy) <= dedupe_px:
                return False
        arr.append(entry)
        # Keep legacy buildings synced when in center view
        if view == "center":
            self.record_building(clean, (x, y), dedupe_px=dedupe_px)
        self.updated_at = time.time()
        return True

    def first_anchor(self, building_name: str) -> Optional[dict]:
        """Return first anchor dict; transparently wraps legacy [x, y] as view='center'."""
        arr = self.building_anchors.get(building_name)
        if arr:
            return dict(arr[0])
        pt = self.first_pos(building_name)
        if pt is not None:
            return {"view": "center", "x": pt[0], "y": pt[1], "dx": 0.0, "dy": 0.0, "zoom": 0}
        return None

    def set_building_anchor_manual(
        self,
        name: str,
        x: int,
        y: int,
        view: str = "center",
        cam_dx: float = 0.0,
        cam_dy: float = 0.0,
        zoom: int = 0,
    ) -> None:
        """Manually calibrated center point: replaces existing entry for unique buildings."""
        clean = name.strip()
        if not clean:
            return
        entry = {
            "view": str(view),
            "x": int(x),
            "y": int(y),
            "dx": round(float(cam_dx), 1),
            "dy": round(float(cam_dy), 1),
            "zoom": int(zoom),
        }
        if clean in UNIQUE_BUILDINGS:
            self.building_anchors[clean] = [entry]
            self.buildings[clean] = [[int(x), int(y)]] if view == "center" else self.buildings.get(clean, [])
        else:
            arr = self.building_anchors.setdefault(clean, [])
            arr.insert(0, entry)
            if view == "center":
                self.buildings.setdefault(clean, []).insert(0, [int(x), int(y)])
        # Keep shortcut fields synced for Academy
        if clean == "学院":
            self.tech_academy_pos = [int(x), int(y)]
        self.updated_at = time.time()

    def remove_last_anchor(self, name: str) -> None:
        clean = name.strip()
        if clean in self.building_anchors:
            self.building_anchors.pop(clean, None)
        if clean in self.buildings:
            self.buildings.pop(clean, None)
        if clean == "学院":
            self.tech_academy_pos = None
        self.updated_at = time.time()

    def record_building(self, name: str, pos: tuple[int, int], dedupe_px: int = 55) -> bool:
        clean = name.strip()
        if not clean:
            return False
        x, y = int(pos[0]), int(pos[1])
        pts = self.buildings.setdefault(clean, [])
        if any(abs(px - x) <= dedupe_px and abs(py - y) <= dedupe_px for px, py in pts):
            return False
        pts.append([x, y])
        self.updated_at = time.time()
        return True

    def set_building_primary(self, name: str, pos: tuple[int, int]) -> None:
        """Manual override/pin: store pos as the first entry for a building name."""
        clean = name.strip()
        if not clean:
            return
        x, y = int(pos[0]), int(pos[1])
        pts = [p for p in self.buildings.get(clean, []) if not (abs(p[0] - x) <= 55 and abs(p[1] - y) <= 55)]
        pts.insert(0, [x, y])
        self.buildings[clean] = pts
        self.updated_at = time.time()

    def clear_buildings(self) -> None:
        """Clear all recorded building coordinates while preserving governor identity."""
        self.buildings.clear()
        if hasattr(self, "building_anchors"):
            self.building_anchors.clear()
        if hasattr(self, "tech_academy_pos"):
            self.tech_academy_pos = None
        if hasattr(self, "upgrade_building_positions"):
            self.upgrade_building_positions.clear()
        self.updated_at = time.time()

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "governor_id": self.governor_id,
            "name": self.name,
            "alliance": self.alliance,
            "buildings": self.buildings,
            "building_anchors": self.building_anchors,
            "tech_academy_pos": self.tech_academy_pos,
            "upgrade_building_positions": self.upgrade_building_positions,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GovernorProfile":
        return cls(
            key=str(data.get("key", "")),
            governor_id=str(data.get("governor_id", "")),
            name=str(data.get("name", "")),
            alliance=str(data.get("alliance", "")),
            buildings=dict(data.get("buildings") or {}),
            building_anchors=dict(data.get("building_anchors") or {}),
            tech_academy_pos=list(data["tech_academy_pos"])
            if isinstance(data.get("tech_academy_pos"), list) and len(data["tech_academy_pos"]) == 2
            else None,
            upgrade_building_positions=[
                [int(p[0]), int(p[1])]
                for p in (data.get("upgrade_building_positions") or [])
                if isinstance(p, list) and len(p) == 2
            ],
            updated_at=float(data.get("updated_at") or time.time()),
        )


class ProfileStore:
    def __init__(self, path: str | Path = "workflows/rok_profiles.json") -> None:
        self.path = Path(path)

    def load_all(self) -> dict[str, GovernorProfile]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        out: dict[str, GovernorProfile] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                v.setdefault("key", k)
                out[k] = GovernorProfile.from_dict(v)
        return out

    def save_profile(self, profile: GovernorProfile) -> None:
        all_profiles = self.load_all()
        profile.updated_at = time.time()
        all_profiles[profile.key] = profile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: p.to_dict() for k, p in all_profiles.items()}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear_buildings(self, key: Optional[str] = None) -> int:
        """Clear recorded building coordinates for one profile (key) or all profiles (key=None).

        Returns the number of profiles cleared.
        """
        all_profiles = self.load_all()
        if not all_profiles:
            return 0
        count = 0
        for pk, prof in all_profiles.items():
            if key is not None and pk != key:
                continue
            prof.clear_buildings()
            count += 1
        if count > 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {k: p.to_dict() for k, p in all_profiles.items()}
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return count

    def get_or_create(
        self, governor_id: str, name: str, alliance: str = ""
    ) -> tuple[GovernorProfile, bool]:
        key = f"id:{governor_id}" if governor_id else f"name:{name.strip()}"
        all_profiles = self.load_all()
        if key in all_profiles:
            prof = all_profiles[key]
            if name:
                prof.name = name
            if alliance:
                prof.alliance = alliance
            return prof, False
        prof = GovernorProfile(key=key, governor_id=governor_id, name=name, alliance=alliance)
        return prof, True
