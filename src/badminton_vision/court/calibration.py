"""场地标定：求图像 ↔ 场地坐标的单应性矩阵（homography）。

推荐流程：
1. 在一帧全景画面上人工点出 4 个以上场地关键点（如四个角），用 `CourtCalibration.from_points`；
2. 或先用 `detect_court_lines` 检测白线，作为人工选点的参考；
3. 标定结果保存为 JSON，同一机位的整场比赛复用。

注意：单应性只对地面上的点成立（球员脚下点、羽毛球落地点），空中的羽毛球不能直接映射。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ..types import Point
from .model import DEFAULT_COURT, CourtModel


@dataclass
class CourtCalibration:
    H: np.ndarray  # 图像 → 场地 的 3x3 矩阵
    court: CourtModel = DEFAULT_COURT
    reprojection_error: float = 0.0  # 标定点的平均重投影误差（米）

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    @classmethod
    def from_points(
        cls,
        image_points: Sequence[Point],
        court_points: Union[Sequence[Point], Sequence[str]],
        court: CourtModel = DEFAULT_COURT,
    ) -> "CourtCalibration":
        """用对应点求单应性。court_points 可以是坐标，也可以是 CourtModel.keypoints() 中的名称。"""
        if len(image_points) < 4 or len(image_points) != len(court_points):
            raise ValueError("至少需要 4 对对应点，且两边数量一致")
        kp = court.keypoints()
        cps = [kp[c] if isinstance(c, str) else c for c in court_points]
        src = np.asarray(image_points, dtype=np.float64)
        dst = np.asarray(cps, dtype=np.float64)
        method = cv2.RANSAC if len(src) > 4 else 0
        H, _ = cv2.findHomography(src, dst, method)
        if H is None:
            raise ValueError("单应性求解失败：检查点是否共线或顺序是否对应")
        calib = cls(H=H, court=court)
        proj = calib.image_to_court(src)
        calib.reprojection_error = float(np.mean(np.linalg.norm(proj - dst, axis=1)))
        return calib

    @classmethod
    def from_corners(cls, corners: Sequence[Point], court: CourtModel = DEFAULT_COURT) -> "CourtCalibration":
        """四个双打外角，顺序：近左、近右、远右、远左（从近端底线看）。"""
        return cls.from_points(corners, ["near_left", "near_right", "far_right", "far_left"], court)

    # ---------- 坐标变换 ----------
    def image_to_court(self, pts: Union[Point, Iterable[Point], np.ndarray]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        single = arr.ndim == 1
        arr = arr.reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, self.H).reshape(-1, 2)
        return out[0] if single else out

    def court_to_image(self, pts: Union[Point, Iterable[Point], np.ndarray]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        single = arr.ndim == 1
        arr = arr.reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, self.H_inv).reshape(-1, 2)
        return out[0] if single else out

    def foot_point(self, bbox: Tuple[float, float, float, float]) -> np.ndarray:
        """球员检测框底边中点 → 场地坐标。"""
        x1, y1, x2, y2 = bbox
        return self.image_to_court(((x1 + x2) / 2, y2))

    # ---------- 保存 / 读取 ----------
    def to_dict(self) -> dict:
        return {"H": self.H.tolist(), "reprojection_error": self.reprojection_error}

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CourtCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(H=np.asarray(d["H"], dtype=np.float64), reprojection_error=d.get("reprojection_error", 0.0))


def parse_points(text: str) -> List[Point]:
    """解析命令行里的 "x1,y1;x2,y2;..."。"""
    pts = []
    for part in text.strip().split(";"):
        if part.strip():
            x, y = part.split(",")
            pts.append((float(x), float(y)))
    return pts


def white_line_mask(frame: np.ndarray, min_value: int = 180, max_saturation: int = 60) -> np.ndarray:
    """提取场地白线：高亮度、低饱和度的像素。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, min_value), (180, max_saturation, 255))
    # 线是细长结构，用顶帽变换去掉大块的白色区域（广告牌、灯光）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, thin = cv2.threshold(tophat, 30, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(mask, thin)


def detect_court_lines(
    frame: np.ndarray, min_length_ratio: float = 0.08, max_lines: int = 60
) -> List[Tuple[int, int, int, int]]:
    """用 Hough 变换检测场地白线，返回线段 (x1, y1, x2, y2)，按长度降序。

    这是标定的辅助工具：自动找全所有交点在转播画面里并不可靠，
    实际使用时建议把检测结果画出来，人工确认 4 个以上关键点。
    """
    mask = white_line_mask(frame)
    h, w = mask.shape[:2]
    min_len = int(min(h, w) * min_length_ratio)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=60, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return []
    # OpenCV 4 返回 (N, 1, 4)，OpenCV 5 返回 (N, 4)，统一成 (N, 4)
    segs = [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)]
    segs.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    return segs[:max_lines]


def line_intersection(l1: Sequence[float], l2: Sequence[float]) -> Optional[Point]:
    """两条直线（各由两点给出）的交点；平行时返回 None。"""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return None
    a = x1 * y2 - y1 * x2
    b = x3 * y4 - y3 * x4
    return ((a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d)


def draw_court_overlay(
    frame: np.ndarray, calib: CourtCalibration, color: Tuple[int, int, int] = (0, 255, 255), thickness: int = 2
) -> np.ndarray:
    """把标定后的场地线投影回原图，用来人工检查标定是否准确。"""
    out = frame.copy()
    for a, b in calib.court.lines():
        pa = calib.court_to_image(a)
        pb = calib.court_to_image(b)
        cv2.line(out, tuple(int(v) for v in pa), tuple(int(v) for v in pb), color, thickness)
    return out


def keypoint_names() -> Dict[str, Point]:
    return DEFAULT_COURT.keypoints()
