"""回合结果判定：落点、界内界外、谁得分。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..court.model import DEFAULT_COURT, CourtModel
from ..types import Discipline, Rally, other_side, side_of
from .trajectory import valid_indices


def landing_index(traj: np.ndarray, after: int = 0, still: float = 0.08, hold: int = 3) -> Optional[int]:
    """落地帧：after 之后第一个"之后连续 hold 个有效点都几乎不动"的位置；找不到就取最后一个有效点。"""
    idx = [i for i in valid_indices(traj) if i > after]
    for k in range(len(idx) - hold):
        p = traj[idx[k]]
        if all(np.linalg.norm(traj[idx[k + j]] - p) < still for j in range(1, hold + 1)):
            return idx[k]
    return idx[-1] if idx else None


def judge_rally(
    rally: Rally, traj: np.ndarray, discipline: Discipline, fps: float = 30.0, court: CourtModel = DEFAULT_COURT,
    in_margin: float = 0.04,
) -> Rally:
    """根据最后一拍和落点判定回合结果（就地修改并返回 rally）。

    traj 是从 rally.start_frame 开始的场地坐标轨迹；落点 = 最后一拍之后球停住的位置。
    - 落在对方半场界内：最后一拍击球方得分（winner）
    - 落在对方半场界外：对方得分（out）
    - 落在己方半场（没过网）：对方得分（net）
    in_margin：压线算界内，给一点容差。
    """
    if not rally.hits:
        rally.end_reason = "unknown"
        return rally
    last = rally.hits[-1]
    li = landing_index(traj, after=last.frame - rally.start_frame)
    if li is None:
        rally.end_reason = "unknown"
        return rally
    landing = traj[li]
    rally.landing = (float(landing[0]), float(landing[1]))
    last.target = rally.landing
    last.flight_time = (rally.start_frame + li - last.frame) / fps
    land_side = side_of(landing[1], court.net_y)
    if land_side == last.side:
        rally.winner_side = other_side(last.side)
        rally.end_reason = "net"
    elif court.is_in(rally.landing, discipline, margin=in_margin):
        rally.winner_side = last.side
        rally.end_reason = "winner"
    else:
        rally.winner_side = other_side(last.side)
        rally.end_reason = "out"
    return rally
