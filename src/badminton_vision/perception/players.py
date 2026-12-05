"""球员检测。"""

from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np

from ..court.calibration import CourtCalibration
from .base import Detection, missing_dependency


class HOGPlayerDetector:
    """OpenCV 自带的 HOG 行人检测器：不需要深度学习依赖，适合跑通流程和做演示。
    精度有限（尤其是远端球员很小时），正式使用请换 YOLOPlayerDetector。"""

    def __init__(self, scale: float = 1.05, min_score: float = 0.3, resize_width: Optional[int] = 960):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.scale = scale
        self.min_score = min_score
        self.resize_width = resize_width

    def detect(self, frame: np.ndarray) -> List[Detection]:
        ratio = 1.0
        img = frame
        if self.resize_width and frame.shape[1] > self.resize_width:
            ratio = frame.shape[1] / self.resize_width
            img = cv2.resize(frame, (self.resize_width, int(frame.shape[0] / ratio)))
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=self.scale)
        out = []
        for (x, y, w, h), s in zip(rects, np.ravel(weights) if len(weights) else []):
            if s >= self.min_score:
                out.append(Detection((x * ratio, y * ratio, (x + w) * ratio, (y + h) * ratio), float(s)))
        return out


class YOLOPlayerDetector:
    """基于 ultralytics YOLO 的人体检测（推荐）。可用通用 COCO 权重，也可用在羽毛球数据上微调过的权重。"""

    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.3, device: Optional[str] = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - 依赖可选
            raise missing_dependency("ultralytics") from e
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:  # pragma: no cover - 需要模型权重
        res = self.model(frame, classes=[0], conf=self.conf, device=self.device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        return [Detection(tuple(map(float, b)), float(s)) for b, s in zip(boxes, scores)]


def filter_on_court(
    detections: Sequence[Detection], calib: CourtCalibration, margin: float = 1.5
) -> List[Detection]:
    """只保留脚下点落在场地（含周边 margin 米）内的检测框，过滤观众、裁判、教练。"""
    court = calib.court
    out = []
    for d in detections:
        x, y = calib.image_to_court(d.foot)
        if -margin <= x <= court.width + margin and -margin <= y <= court.length + margin:
            out.append(d)
    return out


def select_players(
    detections: Sequence[Detection], calib: CourtCalibration, per_side: int
) -> List[Detection]:
    """每个半场按置信度保留 per_side 个人（单打 1 人，双打 2 人）。"""
    near, far = [], []
    for d in detections:
        _, y = calib.image_to_court(d.foot)
        (near if y < calib.court.net_y else far).append(d)
    near.sort(key=lambda d: -d.score)
    far.sort(key=lambda d: -d.score)
    return near[:per_side] + far[:per_side]
