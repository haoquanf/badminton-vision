"""视频预处理：镜头切换检测与回合切分。"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from ..config import RallyConfig
from ..types import ShuttleObs


def frame_histogram(frame: np.ndarray, bins: Tuple[int, int] = (32, 32)) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def detect_scene_cuts(frames: Iterable[Tuple[int, np.ndarray]], threshold: float = 0.5) -> List[int]:
    """返回发生镜头切换的帧号。转播里的回放、特写、观众镜头都会造成切换。"""
    cuts = []
    prev = None
    for idx, frame in frames:
        h = frame_histogram(frame)
        if prev is not None:
            corr = cv2.compareHist(prev.astype(np.float32), h.astype(np.float32), cv2.HISTCMP_CORREL)
            if corr < threshold:
                cuts.append(idx)
        prev = h
    return cuts


def is_court_view(frame: np.ndarray, court_mask_ratio: float = 0.25) -> bool:
    """粗略判断是否为全景战术画面：场地颜色（通常是绿色或蓝色的 PU 地胶）占画面比例足够大。

    不同场馆地胶颜色不同，生产中建议换成一个小的图像分类模型（全景 / 特写 / 回放 / 其他）。
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 40, 40), (90, 255, 255))
    blue = cv2.inRange(hsv, (90, 40, 40), (130, 255, 255))
    ratio = max(np.count_nonzero(green), np.count_nonzero(blue)) / green.size
    return ratio >= court_mask_ratio


def segment_rallies(shuttle: Sequence[ShuttleObs], fps: float, cfg: RallyConfig = RallyConfig()) -> List[Tuple[int, int]]:
    """按羽毛球可见性切分回合：连续可见（中间允许短暂丢失）的一段就是一个回合。

    返回 [(start_frame, end_frame), ...]，均为闭区间。
    """
    visible = sorted(s.frame for s in shuttle if s.visible)
    if not visible:
        return []
    max_gap = int(round(cfg.max_gap_seconds * fps))
    min_len = int(round(cfg.min_rally_seconds * fps))
    segments = []
    start = prev = visible[0]
    for f in visible[1:]:
        if f - prev > max_gap:
            segments.append((start, prev))
            start = f
        prev = f
    segments.append((start, prev))
    return [(a, b) for a, b in segments if b - a + 1 >= min_len]


def split_by_cuts(segments: List[Tuple[int, int]], cuts: Sequence[int]) -> List[Tuple[int, int]]:
    """镜头切换处把回合截断（切换后的回放画面不属于实时回合）。"""
    out = []
    for a, b in segments:
        inner = [c for c in cuts if a < c <= b]
        if inner:
            out.append((a, inner[0] - 1))
        else:
            out.append((a, b))
    return out
