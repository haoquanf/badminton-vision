"""击球检测与击球者识别。

思路：羽毛球每被击打一次，沿球场长度方向的运动就会反转一次（从飞向远端变成飞向近端，或反过来）。
在场地坐标（y 轴）上找方向反转点，就是击球时刻；离球最近、且在球所在半场的球员就是击球者。

只有图像坐标时（单机位），用图像纵坐标近似：机位在场地后方时，远近方向大致对应图像上下。
但羽毛球的高度也会影响图像纵坐标，因此单机位时建议用学习型的击球检测模型替换本模块。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import HitConfig
from ..types import Hit, Observations, PlayerObs, side_of
from .trajectory import clean_trajectory, first_motion, valid_indices


def detect_hit_frames(
    traj: np.ndarray, start_frame: int, fps: float, cfg: HitConfig = HitConfig(), axis: int = 1,
    min_travel: Optional[float] = None,
) -> List[int]:
    """在一个回合的轨迹里找击球帧（绝对帧号）。第一个元素是发球帧。

    traj: (n, 2) 清洗后的轨迹（场地坐标或图像坐标），NaN 表示看不到。
    axis: 沿哪个坐标轴判断方向反转，场地坐标用 1（长度方向）。
    """
    idx = valid_indices(traj)
    if len(idx) < 3:
        return []
    min_travel = cfg.min_travel if min_travel is None else min_travel
    serve = first_motion(traj, min_speed=min_travel / max(fps, 1) * 2)
    hits = [serve if serve is not None else idx[0]]
    min_interval = int(round(cfg.min_hit_interval * fps))
    v = traj[:, axis]

    # 每个有效点的运动方向（与前一个有效点比较）
    direction: Dict[int, int] = {}
    for a, b in zip(idx[:-1], idx[1:]):
        d = v[b] - v[a]
        if abs(d) > 1e-6:
            direction[b] = 1 if d > 0 else -1

    # 找方向段，段之间的转折点就是候选击球点
    segs: List[Tuple[int, int, int]] = []  # (方向, 起点下标, 终点下标)
    for i in idx:
        if i not in direction:
            continue
        if segs and segs[-1][0] == direction[i]:
            segs[-1] = (segs[-1][0], segs[-1][1], i)
        else:
            prev_end = segs[-1][2] if segs else idx[0]
            segs.append((direction[i], prev_end, i))

    # 合并太短的抖动段：位移不足 min_travel 的段并入前一段
    merged: List[Tuple[int, int, int]] = []
    for s in segs:
        travel = abs(v[s[2]] - v[s[1]])
        if merged and (travel < min_travel or merged[-1][0] == s[0]):
            d0, a0, _ = merged[-1]
            merged[-1] = (d0, a0, s[2])
        else:
            merged.append(s)

    for s in merged[1:]:
        f = s[1]  # 新方向段的起点 = 转折点
        if f - hits[-1] >= min_interval:
            hits.append(f)
    return [start_frame + h for h in hits]


def players_at(obs: Observations, frame: int, search: int = 3) -> List[PlayerObs]:
    """某帧的球员观测；该帧缺失时就近取前后几帧。"""
    for d in range(search + 1):
        for f in (frame - d, frame + d):
            if f in obs.players and obs.players[f]:
                return obs.players[f]
    return []


def identify_hitter(
    players: Sequence[PlayerObs], shuttle_pos: Optional[np.ndarray], expected_side: Optional[str]
) -> Optional[PlayerObs]:
    """击球者：在应击球的半场里，离球最近的球员。"""
    cands = [p for p in players if expected_side is None or p.side == expected_side]
    if not cands:
        cands = list(players)
    if not cands:
        return None
    if shuttle_pos is None or np.isnan(shuttle_pos[0]):
        return cands[0]
    return min(cands, key=lambda p: float(np.hypot(p.court_xy[0] - shuttle_pos[0], p.court_xy[1] - shuttle_pos[1])))


def identify_hitter_image(
    players: Sequence[PlayerObs], shuttle_img: Optional[np.ndarray], expected_side: Optional[str]
) -> Optional[PlayerObs]:
    """只有图像坐标时：在应击球的半场里，检测框中心离球最近的球员。"""
    cands = [p for p in players if expected_side is None or p.side == expected_side] or list(players)
    if not cands:
        return None
    if shuttle_img is None or np.isnan(shuttle_img[0]):
        return cands[0]

    def d(p: PlayerObs) -> float:
        if p.bbox is None:
            return float("inf")
        x1, y1, x2, y2 = p.bbox
        cx = min(max(shuttle_img[0], x1), x2)  # 到框的距离（球在框内为 0）
        cy = min(max(shuttle_img[1], y1), y2)
        return float(np.hypot(shuttle_img[0] - cx, shuttle_img[1] - cy))

    return min(cands, key=d)


def detect_hits(
    obs: Observations, start: int, end: int, fps: float, cfg: HitConfig = HitConfig(), use_court: bool = True
) -> Tuple[List[Hit], np.ndarray]:
    """检测一个回合内的所有击球，并补全击球者、目标位置、飞行时间。返回 (击球列表, 清洗后的轨迹)。

    use_court=True：用羽毛球的场地坐标（多机位重建或模拟数据）；False：只用图像坐标（单机位）。
    """
    traj = clean_trajectory(
        obs.shuttle, start, end, use_court=use_court, window=cfg.smooth_window,
        max_step=cfg.max_step if use_court else cfg.max_step_px,
    )
    frames = detect_hit_frames(traj, start, fps, cfg, min_travel=cfg.min_travel if use_court else cfg.min_travel_px)
    hits: List[Hit] = []
    expected: Optional[str] = None
    for f in frames:
        pos = traj[f - start]
        if use_court:
            if not np.isnan(pos[0]):
                expected = side_of(pos[1])
            p = identify_hitter(players_at(obs, f), pos, expected)
        else:
            p = identify_hitter_image(players_at(obs, f), pos, expected)
        if p is None:
            continue
        hits.append(Hit(frame=f, hitter_id=p.track_id, side=p.side, position=tuple(map(float, p.court_xy))))
        expected = "far" if p.side == "near" else "near"  # 下一拍应由对方击球

    # 目标位置 = 下一拍击球者的位置；飞行时间 = 两拍间隔
    for a, b in zip(hits[:-1], hits[1:]):
        a.target = b.position
        a.flight_time = (b.frame - a.frame) / fps
    return hits, traj
