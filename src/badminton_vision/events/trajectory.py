"""羽毛球轨迹清洗：去离群点、补短暂丢失、平滑。"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..types import ShuttleObs


def shuttle_array(
    shuttle: Sequence[ShuttleObs], start: int, end: int, use_court: bool = True
) -> np.ndarray:
    """取 [start, end] 帧区间的轨迹，返回 (n, 2) 数组，看不到的帧为 NaN。

    use_court=True 时用场地坐标（有 3D 重建或模拟数据时），否则用图像坐标。
    """
    n = end - start + 1
    arr = np.full((n, 2), np.nan)
    for s in shuttle:
        if start <= s.frame <= end and s.visible:
            p = s.court_xy if use_court else s.image_xy
            if p is not None:
                arr[s.frame - start] = p
    return arr


def remove_outliers(arr: np.ndarray, max_step: float) -> np.ndarray:
    """相邻有效点之间位移过大（误检跳点）的置为 NaN。"""
    out = arr.copy()
    last: Optional[np.ndarray] = None
    gap = 0
    for i in range(len(out)):
        if np.isnan(out[i, 0]):
            gap += 1
            continue
        if last is not None and np.linalg.norm(out[i] - last) > max_step * (gap + 1):
            out[i] = np.nan
            gap += 1
            continue
        last = out[i]
        gap = 0
    return out


def interpolate_gaps(arr: np.ndarray, max_gap: int = 10) -> np.ndarray:
    """线性插值补齐不超过 max_gap 帧的丢失（遮挡、运动模糊）。"""
    out = arr.copy()
    valid = ~np.isnan(out[:, 0])
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return out
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(1, b - a):
                t = k / (b - a)
                out[a + k] = (1 - t) * out[a] + t * out[b]
    return out


def smooth(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """忽略 NaN 的滑动平均。"""
    if window <= 1:
        return arr.copy()
    out = np.full_like(arr, np.nan)
    half = window // 2
    for i in range(len(arr)):
        seg = arr[max(0, i - half): i + half + 1]
        seg = seg[~np.isnan(seg[:, 0])]
        if len(seg) and not np.isnan(arr[i, 0]):
            out[i] = seg.mean(axis=0)
    return out


def clean_trajectory(
    shuttle: Sequence[ShuttleObs], start: int, end: int, use_court: bool = True, max_step: float = 2.0,
    max_gap: int = 10, window: int = 5,
) -> np.ndarray:
    arr = shuttle_array(shuttle, start, end, use_court)
    arr = remove_outliers(arr, max_step)
    arr = interpolate_gaps(arr, max_gap)
    return smooth(arr, window)


def last_valid(arr: np.ndarray) -> Tuple[Optional[int], Optional[np.ndarray]]:
    idx = np.flatnonzero(~np.isnan(arr[:, 0]))
    if not len(idx):
        return None, None
    return int(idx[-1]), arr[idx[-1]]


def first_motion(arr: np.ndarray, min_speed: float) -> Optional[int]:
    """第一次明显移动的帧（发球时刻）。"""
    valid = np.flatnonzero(~np.isnan(arr[:, 0]))
    for a, b in zip(valid[:-1], valid[1:]):
        if np.linalg.norm(arr[b] - arr[a]) / (b - a) >= min_speed:
            return int(a)
    return int(valid[0]) if len(valid) else None


def valid_indices(arr: np.ndarray) -> List[int]:
    return [int(i) for i in np.flatnonzero(~np.isnan(arr[:, 0]))]
