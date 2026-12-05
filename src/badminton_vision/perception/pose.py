"""姿态估计（骨骼关键点），技术细节分析的数据来源。"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .base import BBox, missing_dependency

# COCO-17 关键点顺序
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
KP = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
]


class RTMPoseEstimator:
    """基于 rtmlib（RTMPose 的轻量推理封装，ONNX Runtime）。

    rtmlib 的接口在不同版本间可能有变化，如报错请对照其文档调整这里的调用。
    """

    def __init__(self, mode: str = "balanced", device: str = "cpu"):
        try:
            from rtmlib import Body
        except ImportError as e:  # pragma: no cover - 依赖可选
            raise missing_dependency("rtmlib") from e
        self.model = Body(mode=mode, backend="onnxruntime", device=device)

    def estimate(self, frame: np.ndarray, boxes: Sequence[BBox]) -> List[List[Tuple[float, float, float]]]:  # pragma: no cover
        keypoints, scores = self.model(frame)
        people = [
            [(float(x), float(y), float(s)) for (x, y), s in zip(kps, sc)] for kps, sc in zip(keypoints, scores)
        ]
        return match_poses_to_boxes(people, boxes)


def match_poses_to_boxes(
    people: List[List[Tuple[float, float, float]]], boxes: Sequence[BBox]
) -> List[Optional[List[Tuple[float, float, float]]]]:
    """把整图检测出的多人姿态分配给球员检测框：关键点落在框内最多的那个。"""
    out: List[Optional[List[Tuple[float, float, float]]]] = []
    used = set()
    for (x1, y1, x2, y2) in boxes:
        best, best_n = None, 0
        for i, kps in enumerate(people):
            if i in used:
                continue
            n = sum(1 for x, y, s in kps if s > 0.3 and x1 <= x <= x2 and y1 <= y <= y2)
            if n > best_n:
                best, best_n = i, n
        if best is not None:
            used.add(best)
            out.append(people[best])
        else:
            out.append(None)
    return out
