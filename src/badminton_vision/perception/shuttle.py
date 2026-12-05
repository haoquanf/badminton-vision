"""羽毛球检测。

羽毛球是整个流程里最难的目标：体积小、速度快（杀球可超过 300 km/h）、运动模糊、常被球员遮挡。
- `MotionShuttleDetector`：背景差分 + 小目标筛选，纯 OpenCV 基线，只适合固定机位、背景干净的画面；
- `HeatmapShuttleDetector`：适配 TrackNet 一类"连续多帧输入 → 热力图输出"的深度模型（推荐）。
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Deque, Optional, Tuple

import cv2
import numpy as np


class MotionShuttleDetector:
    def __init__(
        self,
        min_area: float = 2.0,
        max_area: float = 150.0,
        max_jump: float = 200.0,
        history: int = 120,
    ):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=25, detectShadows=False)
        self.min_area = min_area
        self.max_area = max_area
        self.max_jump = max_jump
        self.last: Optional[Tuple[float, float]] = None

    def detect(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in contours:
            area = cv2.contourArea(c)
            if self.min_area <= area <= self.max_area:
                m = cv2.moments(c)
                if m["m00"] > 0:
                    cands.append((m["m10"] / m["m00"], m["m01"] / m["m00"], area))
        if not cands:
            return None
        if self.last is not None:
            # 选离上一帧位置最近的候选（羽毛球轨迹连续），避免跳到球员的手或拍子上
            cands.sort(key=lambda c: np.hypot(c[0] - self.last[0], c[1] - self.last[1]))
            best = cands[0]
            if np.hypot(best[0] - self.last[0], best[1] - self.last[1]) > self.max_jump:
                best = min(cands, key=lambda c: c[2])
        else:
            best = min(cands, key=lambda c: c[2])
        self.last = (best[0], best[1])
        return self.last


class HeatmapShuttleDetector:
    """TrackNet 类模型的适配器。

    model: 可调用对象，输入形状为 (num_frames, H, W, 3) 的 uint8 数组（最近 num_frames 帧，BGR），
           输出 (h, w) 的热力图（0~1）。模型可以是 PyTorch / ONNX，由调用方自行封装。
    """

    def __init__(self, model: Callable[[np.ndarray], np.ndarray], num_frames: int = 3, threshold: float = 0.5):
        self.model = model
        self.num_frames = num_frames
        self.threshold = threshold
        self.buffer: Deque[np.ndarray] = deque(maxlen=num_frames)

    def detect(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        self.buffer.append(frame)
        if len(self.buffer) < self.num_frames:
            return None
        heat = np.asarray(self.model(np.stack(self.buffer)), dtype=np.float32)
        if heat.max() < self.threshold:
            return None
        y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
        sy = frame.shape[0] / heat.shape[0]
        sx = frame.shape[1] / heat.shape[1]
        return ((x + 0.5) * sx, (y + 0.5) * sy)
