"""羽毛球场地几何（BWF 标准尺寸，单位：米）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..types import Discipline, Point

COURT_LENGTH = 13.40
DOUBLES_WIDTH = 6.10
SINGLES_WIDTH = 5.18
SIDE_ALLEY = (DOUBLES_WIDTH - SINGLES_WIDTH) / 2  # 0.46
NET_Y = COURT_LENGTH / 2  # 6.70
SHORT_SERVICE_DIST = 1.98  # 前发球线距网
DOUBLES_LONG_SERVICE_INSET = 0.76  # 双打后发球线距底线
CENTER_X = DOUBLES_WIDTH / 2


@dataclass(frozen=True)
class CourtModel:
    """场地模型：提供关键点、边界判定、区域划分。"""

    length: float = COURT_LENGTH
    width: float = DOUBLES_WIDTH

    @property
    def net_y(self) -> float:
        return self.length / 2

    # ---------- 关键点（用于标定） ----------
    def keypoints(self) -> Dict[str, Point]:
        """场地上可识别的线交点，名称 → 场地坐标。"""
        L, W, a = self.length, self.width, SIDE_ALLEY
        n = self.net_y
        return {
            "near_left": (0.0, 0.0),
            "near_right": (W, 0.0),
            "far_right": (W, L),
            "far_left": (0.0, L),
            "near_singles_left": (a, 0.0),
            "near_singles_right": (W - a, 0.0),
            "far_singles_left": (a, L),
            "far_singles_right": (W - a, L),
            "near_short_service_left": (0.0, n - SHORT_SERVICE_DIST),
            "near_short_service_right": (W, n - SHORT_SERVICE_DIST),
            "far_short_service_left": (0.0, n + SHORT_SERVICE_DIST),
            "far_short_service_right": (W, n + SHORT_SERVICE_DIST),
            "near_short_service_center": (CENTER_X, n - SHORT_SERVICE_DIST),
            "far_short_service_center": (CENTER_X, n + SHORT_SERVICE_DIST),
            "near_long_service_left": (0.0, DOUBLES_LONG_SERVICE_INSET),
            "near_long_service_right": (W, DOUBLES_LONG_SERVICE_INSET),
            "far_long_service_left": (0.0, L - DOUBLES_LONG_SERVICE_INSET),
            "far_long_service_right": (W, L - DOUBLES_LONG_SERVICE_INSET),
        }

    def lines(self) -> List[Tuple[Point, Point]]:
        """所有场地线段，用于在俯视小地图或原图上绘制。"""
        L, W, a, n = self.length, self.width, SIDE_ALLEY, self.net_y
        s = SHORT_SERVICE_DIST
        li = DOUBLES_LONG_SERVICE_INSET
        return [
            ((0, 0), (W, 0)),
            ((0, L), (W, L)),
            ((0, 0), (0, L)),
            ((W, 0), (W, L)),
            ((a, 0), (a, L)),
            ((W - a, 0), (W - a, L)),
            ((0, n - s), (W, n - s)),
            ((0, n + s), (W, n + s)),
            ((0, li), (W, li)),
            ((0, L - li), (W, L - li)),
            ((CENTER_X, 0), (CENTER_X, n - s)),
            ((CENTER_X, n + s), (CENTER_X, L)),
            ((0, n), (W, n)),  # 球网
        ]

    # ---------- 边界判定 ----------
    def is_in(self, p: Point, discipline: Discipline, margin: float = 0.0) -> bool:
        """落点是否在界内（回合中，非发球）。单打用单打边线，双打用双打边线；底线相同。"""
        x, y = p
        if discipline.is_doubles:
            x0, x1 = 0.0, self.width
        else:
            x0, x1 = SIDE_ALLEY, self.width - SIDE_ALLEY
        return (x0 - margin) <= x <= (x1 + margin) and (-margin) <= y <= (self.length + margin)

    def distance_to_net(self, p: Point) -> float:
        return abs(p[1] - self.net_y)

    # ---------- 区域划分（教学中的"四方球"） ----------
    def zone(self, p: Point, front: float = 2.2, back: float = 4.5) -> Tuple[str, str]:
        """返回 (深度, 横向)：深度 front/mid/back，横向 left/center/right。

        横向以各自半场面向球网时的左右为准：近端球员面向 +y，远端球员面向 -y。
        """
        d = self.distance_to_net(p)
        depth = "front" if d < front else ("back" if d > back else "mid")
        x = p[0]
        third = self.width / 3
        if x < third:
            lat = "left"
        elif x > 2 * third:
            lat = "right"
        else:
            lat = "center"
        if p[1] > self.net_y and lat != "center":  # 远端球员视角左右相反
            lat = "right" if lat == "left" else "left"
        return depth, lat

    def base_position(self, side: str) -> Point:
        """单打的中心位置（回中目标点），大致在前发球线后约 1.5 米。"""
        d = SHORT_SERVICE_DIST + 1.5
        return (CENTER_X, self.net_y - d) if side == "near" else (CENTER_X, self.net_y + d)


DEFAULT_COURT = CourtModel()
