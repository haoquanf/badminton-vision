"""视频叠加标注与战术板动画（OpenCV）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ..court.calibration import CourtCalibration
from ..court.model import DEFAULT_COURT, CourtModel
from ..perception.pose import SKELETON
from ..types import Observations, Rally
from ..video.io import VideoReader, VideoWriter

SIDE_COLORS = {"near": (60, 60, 220), "far": (220, 120, 40)}  # BGR
SHUTTLE_COLOR = (0, 220, 255)


def draw_skeleton(frame: np.ndarray, kps: Sequence[Tuple[float, float, float]], color=(0, 255, 0), min_score=0.3) -> None:
    for a, b in SKELETON:
        if kps[a][2] >= min_score and kps[b][2] >= min_score:
            cv2.line(frame, (int(kps[a][0]), int(kps[a][1])), (int(kps[b][0]), int(kps[b][1])), color, 2)
    for x, y, s in kps:
        if s >= min_score:
            cv2.circle(frame, (int(x), int(y)), 3, color, -1)


class Minimap:
    """俯视小地图（战术板）。scale：每米多少像素。"""

    def __init__(self, scale: float = 40.0, pad: int = 20, court: CourtModel = DEFAULT_COURT):
        self.scale = scale
        self.pad = pad
        self.court = court
        self.w = int(court.width * scale + 2 * pad)
        self.h = int(court.length * scale + 2 * pad)
        self.base = self._draw_base()

    def to_px(self, p: Sequence[float]) -> Tuple[int, int]:
        # 远端在上、近端在下
        return (int(self.pad + p[0] * self.scale), int(self.pad + (self.court.length - p[1]) * self.scale))

    def _draw_base(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), (70, 120, 60), np.uint8)
        for a, b in self.court.lines():
            is_net = abs(a[1] - self.court.net_y) < 1e-6 and abs(b[1] - self.court.net_y) < 1e-6
            cv2.line(img, self.to_px(a), self.to_px(b), (30, 30, 30) if is_net else (240, 240, 240), 3 if is_net else 1)
        return img

    def render(self, players: Sequence[Tuple[int, str, Sequence[float]]], shuttle_trail: Sequence[Sequence[float]] = (),
               caption: str = "") -> np.ndarray:
        img = self.base.copy()
        for i, p in enumerate(shuttle_trail):
            alpha = (i + 1) / max(len(shuttle_trail), 1)
            cv2.circle(img, self.to_px(p), max(1, int(3 * alpha)), SHUTTLE_COLOR, -1)
        for tid, side, p in players:
            c = SIDE_COLORS.get(side, (200, 200, 200))
            cv2.circle(img, self.to_px(p), 9, c, -1)
            cv2.putText(img, str(tid), (self.to_px(p)[0] - 5, self.to_px(p)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1)
        if caption:
            cv2.putText(img, caption, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return img


def render_tactics_board(
    obs: Observations, rally: Rally, path: Union[str, Path], fps: float, trail: int = 12, scale: float = 40.0,
) -> str:
    """把一个回合渲染成俯视战术板动画（mp4），双打的站位轮转在这里一目了然。"""
    mm = Minimap(scale=scale)
    shuttle_by_frame = {s.frame: s.court_xy for s in obs.shuttle if s.visible and s.court_xy}
    with VideoWriter(path, fps, (mm.w, mm.h)) as w:
        for f in range(rally.start_frame, rally.end_frame + 1):
            players = [(o.track_id, o.side, o.court_xy) for o in obs.players.get(f, [])]
            tr = [shuttle_by_frame[k] for k in range(f - trail, f + 1) if k in shuttle_by_frame]
            hit = [h for h in rally.hits if h.frame <= f]
            cap = f"rally {rally.index + 1}  shot {len(hit)}"
            if hit:
                cap += f"  {hit[-1].shot_type.value}"
            w.write(mm.render(players, tr, cap))
    return str(path)


def annotate_video(
    video_path: Union[str, Path], obs: Observations, rallies: Sequence[Rally], calib: Optional[CourtCalibration],
    out_path: Union[str, Path], start: int = 0, end: Optional[int] = None, minimap_scale: float = 22.0,
) -> str:
    """在原视频上叠加：球员框与编号、骨骼、羽毛球轨迹、当前击球类型，右上角放俯视小地图。"""
    mm = Minimap(scale=minimap_scale)
    shuttle_img = {s.frame: s.image_xy for s in obs.shuttle if s.visible and s.image_xy}
    shuttle_court = {s.frame: s.court_xy for s in obs.shuttle if s.visible and s.court_xy}
    hits = sorted((h for r in rallies for h in r.hits), key=lambda h: h.frame)
    with VideoReader(video_path) as reader:
        end = end if end is not None else reader.num_frames
        with VideoWriter(out_path, reader.fps, (reader.width, reader.height)) as writer:
            for f, frame in reader.frames(start, end):
                for o in obs.players.get(f, []):
                    c = SIDE_COLORS.get(o.side, (200, 200, 200))
                    if o.bbox:
                        x1, y1, x2, y2 = map(int, o.bbox)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
                        cv2.putText(frame, f"#{o.track_id}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
                    if o.keypoints:
                        draw_skeleton(frame, o.keypoints, c)
                pts = [shuttle_img[k] for k in range(f - 10, f + 1) if k in shuttle_img]
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(frame, tuple(map(int, a)), tuple(map(int, b)), SHUTTLE_COLOR, 2)
                recent = [h for h in hits if 0 <= f - h.frame < 20]
                if recent:
                    cv2.putText(frame, recent[-1].shot_type.value, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                                (255, 255, 255), 3)
                players = [(o.track_id, o.side, o.court_xy) for o in obs.players.get(f, [])]
                trail = [shuttle_court[k] for k in range(f - 10, f + 1) if k in shuttle_court]
                mini = mm.render(players, trail)
                h, w = mini.shape[:2]
                if h < frame.shape[0] and w < frame.shape[1]:
                    frame[10:10 + h, frame.shape[1] - w - 10:frame.shape[1] - 10] = mini
                writer.write(frame)
    return str(out_path)
