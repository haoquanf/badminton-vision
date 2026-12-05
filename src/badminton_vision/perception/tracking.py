"""多目标跟踪：把逐帧检测连成每名球员的连续轨迹。

羽毛球场上人数固定（单打 2 人、双打 4 人），且两队被球网隔开，所以用一个简单可靠的方案：
在场地坐标里做匈牙利匹配 + 匀速预测；身份按半场约束，不会跨网换队。
复杂遮挡（双打两人交叉）时可替换为 ByteTrack / BoT-SORT + ReID。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..types import side_of


@dataclass
class _Track:
    track_id: int
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    side: str = "near"
    missed: int = 0

    def predict(self) -> np.ndarray:
        return self.pos + self.vel


class CourtTracker:
    """在场地坐标中跟踪球员。

    max_distance: 相邻帧同一人最大位移（米）；30fps 下 0.6 米约对应 18 m/s，留足余量。
    max_missed: 连续丢失多少帧后删除轨迹。
    lock_sides: 为 True 时匹配只在同一半场内进行。
    """

    def __init__(self, max_distance: float = 0.6, max_missed: int = 45, lock_sides: bool = True, momentum: float = 0.5):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.lock_sides = lock_sides
        self.momentum = momentum
        self.tracks: List[_Track] = []
        self._next_id = 1

    def update(self, positions: Sequence[Tuple[float, float]]) -> List[Tuple[int, int]]:
        """输入本帧所有检测的场地坐标，返回 [(检测下标, track_id), ...]。"""
        dets = [np.asarray(p, dtype=float) for p in positions]
        assignments: List[Tuple[int, int]] = []
        unmatched_dets = set(range(len(dets)))
        if self.tracks and dets:
            cost = np.full((len(self.tracks), len(dets)), 1e6)
            for i, t in enumerate(self.tracks):
                pred = t.predict()
                for j, d in enumerate(dets):
                    if self.lock_sides and side_of(d[1]) != t.side:
                        continue
                    dist = float(np.linalg.norm(pred - d))
                    gate = self.max_distance * (1 + t.missed)  # 丢失越久，允许的跳跃越大
                    if dist <= gate:
                        cost[i, j] = dist
            rows, cols = linear_sum_assignment(cost)
            matched_tracks = set()
            for r, c in zip(rows, cols):
                if cost[r, c] >= 1e6:
                    continue
                t = self.tracks[r]
                new_vel = (dets[c] - t.pos) / (1 + t.missed)
                t.vel = self.momentum * t.vel + (1 - self.momentum) * new_vel
                t.pos = dets[c]
                t.missed = 0
                matched_tracks.add(r)
                unmatched_dets.discard(c)
                assignments.append((c, t.track_id))
            for i, t in enumerate(self.tracks):
                if i not in matched_tracks:
                    t.missed += 1
        else:
            for t in self.tracks:
                t.missed += 1
        for j in sorted(unmatched_dets):
            t = _Track(self._next_id, dets[j], side=side_of(dets[j][1]))
            self._next_id += 1
            self.tracks.append(t)
            assignments.append((j, t.track_id))
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return sorted(assignments)


def merge_short_tracks(
    tracks: Dict[int, List[Tuple[int, Tuple[float, float]]]], per_side: int, max_gap_frames: int = 90, max_jump: float = 2.0
) -> Dict[int, int]:
    """离线整理：把断开的短轨迹接回主轨迹，使每个半场最终只剩 per_side 个身份。

    tracks: track_id -> [(frame, (x, y)), ...]
    返回旧 track_id -> 新 track_id 的映射。
    """
    mapping = {tid: tid for tid in tracks}
    by_side: Dict[str, List[int]] = {"near": [], "far": []}
    for tid, pts in tracks.items():
        if pts:
            ys = [p[1][1] for p in pts]
            by_side[side_of(float(np.median(ys)))].append(tid)
    for side, tids in by_side.items():
        tids.sort(key=lambda t: -len(tracks[t]))
        main = tids[:per_side]
        for tid in tids[per_side:]:
            start_f, start_p = tracks[tid][0]
            best, best_d = None, None
            for m in main:
                prev = [(f, p) for f, p in tracks[m] if f < start_f]
                if not prev:
                    continue
                f, p = prev[-1]
                d = float(np.hypot(p[0] - start_p[0], p[1] - start_p[1]))
                if start_f - f <= max_gap_frames and d <= max_jump and (best_d is None or d < best_d):
                    best, best_d = m, d
            if best is None and main:
                # 找不到合适的就并给最近的主轨迹
                best = min(main, key=lambda m: _nearest_dist(tracks[m], start_f, start_p))
            if best is not None:
                mapping[tid] = mapping[best]
    return mapping


def _nearest_dist(pts: List[Tuple[int, Tuple[float, float]]], frame: int, p: Tuple[float, float]) -> float:
    f, q = min(pts, key=lambda x: abs(x[0] - frame))
    return float(np.hypot(q[0] - p[0], q[1] - p[1]))
