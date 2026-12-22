from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class GovernorProfile:
    key: str
    governor_id: str = ""
    name: str = ""
    alliance: str = ""
    # 建筑名 -> [[x, y], ...] (1280x720 参考坐标；使用列表兼容多座同类建筑如农场/伐木场)
    buildings: dict[str, list[list[int]]] = field(default_factory=dict)
    tech_academy_pos: Optional[list[int]] = None
    upgrade_building_positions: list[list[int]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def has_buildings(self) -> bool:
        return bool(self.buildings)

    def first_pos(self, building_name: str) -> Optional[tuple[int, int]]:
        pts = self.buildings.get(building_name)
        if not pts:
            return None
        return (int(pts[0][0]), int(pts[0][1]))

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

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "governor_id": self.governor_id,
            "name": self.name,
            "alliance": self.alliance,
            "buildings": self.buildings,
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
