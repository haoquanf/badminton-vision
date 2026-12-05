"""技术细节分析：关节角度、发力链顺序、与标准动作对比（DTW）。

输入是一名球员一段动作的 COCO-17 关键点序列（如一次杀球前后约 1 秒）。
单机位 2D 关键点得到的是投影角度，与真实三维角度有差异；做教学对比时，
学员与示范动作最好在相同机位下拍摄，或使用 3D 姿态估计。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..perception.pose import KP

Keypoints = Sequence[Tuple[float, float, float]]

# 关节角：(端点 A, 顶点, 端点 B)，单位：度
JOINT_ANGLES: Dict[str, Tuple[int, int, int]] = {
    "right_elbow": (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"]),
    "left_elbow": (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"]),
    "right_shoulder": (KP["right_elbow"], KP["right_shoulder"], KP["right_hip"]),
    "right_hip": (KP["right_shoulder"], KP["right_hip"], KP["right_knee"]),
    "right_knee": (KP["right_hip"], KP["right_knee"], KP["right_ankle"]),
    "left_knee": (KP["left_hip"], KP["left_knee"], KP["left_ankle"]),
}
JOINT_ZH = {
    "right_elbow": "右肘",
    "left_elbow": "左肘",
    "right_shoulder": "右肩",
    "right_hip": "右髋",
    "right_knee": "右膝",
    "left_knee": "左膝",
    "trunk": "躯干转动",
}

# 杀球发力链：从下到上、从近端到远端
KINETIC_CHAIN = ["right_knee", "trunk", "right_shoulder", "right_elbow"]


def angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    v1 = np.asarray(a[:2], float) - np.asarray(b[:2], float)
    v2 = np.asarray(c[:2], float) - np.asarray(b[:2], float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def trunk_angle(kps: Keypoints) -> float:
    """肩线朝向（度）。2D 下躯干转动表现为肩线角度和肩宽的变化，这里用肩宽相对髋宽的比值换算成角度。"""
    ls, rs = np.asarray(kps[KP["left_shoulder"]][:2]), np.asarray(kps[KP["right_shoulder"]][:2])
    lh, rh = np.asarray(kps[KP["left_hip"]][:2]), np.asarray(kps[KP["right_hip"]][:2])
    hip_w = np.linalg.norm(rh - lh)
    sh_w = np.linalg.norm(rs - ls)
    if hip_w < 1e-6:
        return float("nan")
    ratio = np.clip(sh_w / (hip_w * 1.6), 0.0, 1.0)  # 正对镜头时肩宽约为髋宽的 1.6 倍
    return float(np.degrees(np.arccos(ratio)))


def angle_series(seq: Sequence[Keypoints], min_score: float = 0.3) -> Dict[str, np.ndarray]:
    out: Dict[str, List[float]] = {k: [] for k in list(JOINT_ANGLES) + ["trunk"]}
    for kps in seq:
        for name, (a, b, c) in JOINT_ANGLES.items():
            if min(kps[a][2], kps[b][2], kps[c][2]) < min_score:
                out[name].append(float("nan"))
            else:
                out[name].append(angle(kps[a], kps[b], kps[c]))
        out["trunk"].append(trunk_angle(kps))
    return {k: np.asarray(v) for k, v in out.items()}


def angular_speed(series: np.ndarray, fps: float) -> np.ndarray:
    s = series.copy()
    idx = np.flatnonzero(~np.isnan(s))
    if len(idx) >= 2:
        s = np.interp(np.arange(len(s)), idx, s[idx])
    return np.abs(np.gradient(s)) * fps


def kinetic_chain(seq: Sequence[Keypoints], fps: float, chain: Sequence[str] = KINETIC_CHAIN) -> Dict:
    """各环节角速度峰值出现的时间。理想的杀球应按 膝 → 躯干 → 肩 → 肘 的顺序依次达到峰值。"""
    series = angle_series(seq)
    peaks = {}
    for name in chain:
        sp = angular_speed(series[name], fps)
        peaks[name] = int(np.nanargmax(sp)) if np.any(~np.isnan(sp)) else None
    valid = [peaks[n] for n in chain if peaks[n] is not None]
    in_order = all(a <= b for a, b in zip(valid[:-1], valid[1:])) and len(valid) == len(chain)
    order = sorted((n for n in chain if peaks[n] is not None), key=lambda n: peaks[n])
    return {
        "peak_frames": peaks,
        "peak_seconds": {n: (round(p / fps, 3) if p is not None else None) for n, p in peaks.items()},
        "observed_order": order,
        "proximal_to_distal": bool(in_order),
    }


def dtw(a: np.ndarray, b: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
    """多维序列的动态时间规整。a: (n, d)，b: (m, d)。返回 (平均每步距离, 对齐路径)。"""
    a = np.atleast_2d(a.T).T if a.ndim == 1 else a
    b = np.atleast_2d(b.T).T if b.ndim == 1 else b
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = dist[i - 1, j - 1] + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    i, j = n, m
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = int(np.argmin([cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]]))
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(cost[n, m] / len(path)), path


def _fill(series: np.ndarray) -> np.ndarray:
    s = series.copy()
    idx = np.flatnonzero(~np.isnan(s))
    if len(idx) == 0:
        return np.zeros_like(s)
    return np.interp(np.arange(len(s)), idx, s[idx])


def compare_to_reference(
    student: Sequence[Keypoints], reference: Sequence[Keypoints], joints: Optional[Sequence[str]] = None,
    top_k: int = 3,
) -> Dict:
    """学员动作与示范动作对比：先 DTW 对齐节奏，再逐关节比较角度，找出偏差最大的关节和帧。"""
    joints = list(joints or [*JOINT_ANGLES, "trunk"])
    s_ser = angle_series(student)
    r_ser = angle_series(reference)
    S = np.stack([_fill(s_ser[j]) for j in joints], axis=1)
    R = np.stack([_fill(r_ser[j]) for j in joints], axis=1)
    score, path = dtw(S, R)
    per_joint = {}
    frame_dev = np.zeros(len(S))
    for k, j in enumerate(joints):
        diffs = np.array([abs(S[i, k] - R[r, k]) for i, r in path])
        per_joint[j] = round(float(diffs.mean()), 1)
        for (i, _), d in zip(path, diffs):
            frame_dev[i] = max(frame_dev[i], d)
    worst_joints = sorted(per_joint, key=lambda j: -per_joint[j])[:top_k]
    worst_frames = [int(i) for i in np.argsort(-frame_dev)[:top_k]]
    return {
        "dtw_mean_distance": round(score, 2),
        "mean_abs_deviation_deg": per_joint,
        "worst_joints": [{"joint": j, "name_zh": JOINT_ZH.get(j, j), "deviation_deg": per_joint[j]} for j in worst_joints],
        "worst_frames": sorted(worst_frames),
        "path": path,
    }


def key_frames(seq: Sequence[Keypoints], fps: float) -> Dict[str, int]:
    """教学关键帧：屈膝最深（蓄力）、引拍最充分（肘最屈）、击球瞬间（肘伸展角速度最大）。"""
    s = angle_series(seq)
    out = {}
    if np.any(~np.isnan(s["right_knee"])):
        out["deepest_knee_bend"] = int(np.nanargmin(s["right_knee"]))
    if np.any(~np.isnan(s["right_elbow"])):
        out["max_backswing"] = int(np.nanargmin(s["right_elbow"]))
        out["contact"] = int(np.nanargmax(angular_speed(s["right_elbow"], fps)))
    return out
