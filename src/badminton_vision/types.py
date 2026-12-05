"""核心数据结构。

坐标约定（场地坐标，单位：米）：
- x 轴沿球场宽度方向，0 ~ 6.10（双打边线到双打边线）
- y 轴沿球场长度方向，0 ~ 13.40；y < 6.70 为近端（near），y > 6.70 为远端（far），球网在 y = 6.70
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]


class Discipline(str, Enum):
    """五个项目。"""

    MS = "MS"  # 男单
    WS = "WS"  # 女单
    MD = "MD"  # 男双
    WD = "WD"  # 女双
    XD = "XD"  # 混双

    @property
    def is_doubles(self) -> bool:
        return self in (Discipline.MD, Discipline.WD, Discipline.XD)

    @property
    def players_per_side(self) -> int:
        return 2 if self.is_doubles else 1

    @property
    def label_zh(self) -> str:
        return {"MS": "男单", "WS": "女单", "MD": "男双", "WD": "女双", "XD": "混双"}[self.value]


class ShotType(str, Enum):
    """击球类型（标注体系应由教练最终确认，见 docs/labeling_guide.md）。"""

    SERVE_SHORT = "serve_short"  # 发短球
    SERVE_LONG = "serve_long"  # 发高远球 / 平高球
    CLEAR = "clear"  # 高远球
    DROP = "drop"  # 吊球
    SMASH = "smash"  # 杀球
    DRIVE = "drive"  # 平抽
    NET = "net"  # 放网 / 搓球
    PUSH = "push"  # 推球 / 扑球
    LIFT = "lift"  # 挑球
    UNKNOWN = "unknown"

    @property
    def label_zh(self) -> str:
        return SHOT_LABELS_ZH[self]

    @property
    def is_attacking(self) -> bool:
        return self in (ShotType.SMASH, ShotType.DROP, ShotType.DRIVE, ShotType.PUSH)

    @property
    def is_serve(self) -> bool:
        return self in (ShotType.SERVE_SHORT, ShotType.SERVE_LONG)


SHOT_LABELS_ZH = {
    ShotType.SERVE_SHORT: "发短球",
    ShotType.SERVE_LONG: "发高远球",
    ShotType.CLEAR: "高远球",
    ShotType.DROP: "吊球",
    ShotType.SMASH: "杀球",
    ShotType.DRIVE: "平抽",
    ShotType.NET: "放网",
    ShotType.PUSH: "推扑",
    ShotType.LIFT: "挑球",
    ShotType.UNKNOWN: "未知",
}


def side_of(y: float, net_y: float = 6.70) -> str:
    return "near" if y < net_y else "far"


def other_side(side: str) -> str:
    return "far" if side == "near" else "near"


@dataclass
class PlayerInfo:
    player_id: int
    name: str = ""
    gender: Optional[str] = None  # "M" / "F"，混双分析需要
    side: Optional[str] = None  # 开局所在半场 "near" / "far"


@dataclass
class MatchMeta:
    discipline: Discipline
    fps: float = 30.0
    players: Dict[int, PlayerInfo] = field(default_factory=dict)
    title: str = ""

    def to_dict(self) -> dict:
        return {
            "discipline": self.discipline.value,
            "fps": self.fps,
            "title": self.title,
            "players": {str(k): asdict(v) for k, v in self.players.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MatchMeta":
        players = {int(k): PlayerInfo(**v) for k, v in d.get("players", {}).items()}
        return cls(Discipline(d["discipline"]), float(d.get("fps", 30.0)), players, d.get("title", ""))


@dataclass
class PlayerObs:
    """某一帧中一名球员的观测。"""

    frame: int
    track_id: int
    court_xy: Point  # 脚下点映射到场地坐标
    bbox: Optional[Tuple[float, float, float, float]] = None  # 图像中的 x1, y1, x2, y2
    keypoints: Optional[List[Tuple[float, float, float]]] = None  # COCO-17 关键点 (x, y, score)

    @property
    def side(self) -> str:
        return side_of(self.court_xy[1])


@dataclass
class ShuttleObs:
    """某一帧羽毛球的观测。"""

    frame: int
    visible: bool
    image_xy: Optional[Point] = None
    court_xy: Optional[Point] = None  # 地面投影（多机位 3D 重建或模拟数据才有）
    height: Optional[float] = None  # 离地高度（米），可选


@dataclass
class Observations:
    """感知层输出：逐帧的球员与羽毛球观测。事件层和分析层只依赖这个结构，
    所以深度模型可以在别处（GPU 机器）跑完后，把结果导出成 JSON 再交给本项目分析。"""

    players: Dict[int, List[PlayerObs]] = field(default_factory=dict)  # frame -> 观测列表
    shuttle: List[ShuttleObs] = field(default_factory=list)
    num_frames: int = 0

    def player_track(self, track_id: int) -> List[PlayerObs]:
        out = []
        for f in sorted(self.players):
            out.extend(o for o in self.players[f] if o.track_id == track_id)
        return out

    def track_ids(self) -> List[int]:
        ids = set()
        for obs in self.players.values():
            ids.update(o.track_id for o in obs)
        return sorted(ids)

    def to_dict(self) -> dict:
        return {
            "num_frames": self.num_frames,
            "players": [asdict(o) for f in sorted(self.players) for o in self.players[f]],
            "shuttle": [asdict(s) for s in self.shuttle],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Observations":
        players: Dict[int, List[PlayerObs]] = {}
        for p in d.get("players", []):
            o = PlayerObs(
                frame=int(p["frame"]),
                track_id=int(p["track_id"]),
                court_xy=tuple(p["court_xy"]),
                bbox=tuple(p["bbox"]) if p.get("bbox") else None,
                keypoints=[tuple(k) for k in p["keypoints"]] if p.get("keypoints") else None,
            )
            players.setdefault(o.frame, []).append(o)
        shuttle = [
            ShuttleObs(
                frame=int(s["frame"]),
                visible=bool(s["visible"]),
                image_xy=tuple(s["image_xy"]) if s.get("image_xy") else None,
                court_xy=tuple(s["court_xy"]) if s.get("court_xy") else None,
                height=s.get("height"),
            )
            for s in d.get("shuttle", [])
        ]
        return cls(players, shuttle, int(d.get("num_frames", 0)))


@dataclass
class Hit:
    """一次击球。"""

    frame: int
    hitter_id: int
    side: str
    position: Point  # 击球者场地坐标
    shot_type: ShotType = ShotType.UNKNOWN
    target: Optional[Point] = None  # 球被对方接到（或落地）的位置
    flight_time: Optional[float] = None  # 秒
    features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["shot_type"] = self.shot_type.value
        return d


@dataclass
class Rally:
    """一个回合（一分）。"""

    index: int
    start_frame: int
    end_frame: int
    hits: List[Hit] = field(default_factory=list)
    landing: Optional[Point] = None
    winner_side: Optional[str] = None
    end_reason: str = ""  # "winner" 落地得分 / "out" 出界 / "net" 下网（未过网）/ "unknown"

    @property
    def server_side(self) -> Optional[str]:
        return self.hits[0].side if self.hits else None

    def duration(self, fps: float) -> float:
        return (self.end_frame - self.start_frame + 1) / fps

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "landing": self.landing,
            "winner_side": self.winner_side,
            "end_reason": self.end_reason,
            "hits": [h.to_dict() for h in self.hits],
        }
