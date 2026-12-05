"""单打、双打共用的统计。"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..court.model import DEFAULT_COURT, CourtModel
from ..types import Hit, Observations, Rally, ShotType

DEPTHS = ["front", "mid", "back"]
LATERALS = ["left", "center", "right"]
DEPTH_ZH = {"front": "前场", "mid": "中场", "back": "后场"}
LATERAL_ZH = {"left": "左", "center": "中", "right": "右"}


def rally_frames(rallies: Sequence[Rally]) -> List[int]:
    frames: List[int] = []
    for r in rallies:
        frames.extend(range(r.start_frame, r.end_frame + 1))
    return frames


def player_positions(obs: Observations, track_id: int, frames: Sequence[int]) -> np.ndarray:
    """指定帧上某球员的场地坐标，(n, 2)，缺失为 NaN。"""
    out = np.full((len(frames), 2), np.nan)
    for i, f in enumerate(frames):
        for o in obs.players.get(f, []):
            if o.track_id == track_id:
                out[i] = o.court_xy
                break
    return out


def smooth_positions(arr: np.ndarray, window: int = 7) -> np.ndarray:
    out = arr.copy()
    half = window // 2
    for i in range(len(arr)):
        seg = arr[max(0, i - half): i + half + 1]
        seg = seg[~np.isnan(seg[:, 0])]
        if len(seg):
            out[i] = seg.mean(axis=0)
    return out


def distance_covered(obs: Observations, track_id: int, rallies: Sequence[Rally]) -> float:
    """回合内的跑动距离（米）。先平滑，去掉检测抖动带来的虚假距离。"""
    total = 0.0
    for r in rallies:
        pos = smooth_positions(player_positions(obs, track_id, range(r.start_frame, r.end_frame + 1)))
        pos = pos[~np.isnan(pos[:, 0])]
        if len(pos) > 1:
            total += float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    return total


def position_heatmap(
    obs: Observations, track_id: int, rallies: Sequence[Rally], bins: Tuple[int, int] = (6, 14),
    court: CourtModel = DEFAULT_COURT,
) -> List[List[int]]:
    """跑动热区：整块场地的二维直方图（行 = 长度方向，列 = 宽度方向）。"""
    pos = player_positions(obs, track_id, rally_frames(rallies))
    pos = pos[~np.isnan(pos[:, 0])]
    H, _, _ = np.histogram2d(
        pos[:, 1], pos[:, 0], bins=[bins[1], bins[0]], range=[[0, court.length], [0, court.width]]
    )
    return H.astype(int).tolist()


def shot_counts(hits: Sequence[Hit]) -> Dict[str, int]:
    return dict(Counter(h.shot_type.value for h in hits))


def landing_zones(hits: Sequence[Hit], court: CourtModel = DEFAULT_COURT) -> Dict[str, int]:
    """击球落点的九宫格分布（对方半场：前/中/后 × 左/中/右），即教学中的"四方球"。"""
    out: Dict[str, int] = {f"{d}_{l}": 0 for d in DEPTHS for l in LATERALS}
    for h in hits:
        if h.target is None or h.shot_type.is_serve:
            continue
        d, l = court.zone(h.target)
        out[f"{d}_{l}"] += 1
    return out


def straight_cross(hits: Sequence[Hit], threshold: float = 1.5) -> Dict[str, int]:
    """直线 / 对角：击球点与落点横向差超过 threshold 米记为对角。"""
    out = {"straight": 0, "cross": 0}
    for h in hits:
        if h.target is None or h.shot_type.is_serve:
            continue
        out["cross" if abs(h.target[0] - h.position[0]) > threshold else "straight"] += 1
    return out


def attack_ratio(hits: Sequence[Hit]) -> float:
    rally_hits = [h for h in hits if not h.shot_type.is_serve and h.shot_type != ShotType.UNKNOWN]
    if not rally_hits:
        return 0.0
    return sum(h.shot_type.is_attacking for h in rally_hits) / len(rally_hits)


def rally_length_stats(rallies: Sequence[Rally], fps: float) -> Dict[str, float]:
    if not rallies:
        return {}
    shots = np.array([len(r.hits) for r in rallies])
    dur = np.array([r.duration(fps) for r in rallies])
    return {
        "rallies": int(len(rallies)),
        "mean_shots": float(shots.mean()),
        "max_shots": int(shots.max()),
        "mean_seconds": float(dur.mean()),
        "long_rally_share": float(np.mean(shots >= 10)),  # 10 拍以上多拍相持的比例
    }


def point_outcomes(rallies: Sequence[Rally], track_id: int) -> Dict[str, int]:
    """某球员打出最后一拍的回合：主动得分 / 出界失误 / 下网失误。"""
    out = {"winners": 0, "out_errors": 0, "net_errors": 0}
    for r in rallies:
        if not r.hits or r.hits[-1].hitter_id != track_id:
            continue
        key = {"winner": "winners", "out": "out_errors", "net": "net_errors"}.get(r.end_reason)
        if key:
            out[key] += 1
    return out


def points_by_side(rallies: Sequence[Rally]) -> Dict[str, int]:
    out = {"near": 0, "far": 0}
    for r in rallies:
        if r.winner_side in out:
            out[r.winner_side] += 1
    return out
