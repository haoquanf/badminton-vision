"""感知层接口。每类模型都是可插拔的：OpenCV 基线可以直接跑，深度模型按需替换。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    bbox: BBox
    score: float = 1.0

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def foot(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)


class PlayerDetector(Protocol):
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """返回画面中所有人的检测框（之后由场地区域过滤掉观众、裁判）。"""


class ShuttleDetector(Protocol):
    def detect(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """返回羽毛球在图像中的位置；看不到时返回 None。"""


class PoseEstimator(Protocol):
    def estimate(self, frame: np.ndarray, boxes: Sequence[BBox]) -> List[List[Tuple[float, float, float]]]:
        """对每个检测框输出 COCO-17 关键点 [(x, y, score), ...]。"""


def missing_dependency(package: str, extra: str = "deep") -> ImportError:
    return ImportError(
        f"需要安装 {package}。可以运行：pip install 'badminton-vision[{extra}]'，或单独 pip install {package}"
    )
