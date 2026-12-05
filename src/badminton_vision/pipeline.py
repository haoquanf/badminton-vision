"""整条流程的编排：感知 → 事件 → 分析 → 待审核的结论与片段索引。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from .analysis.doubles import analyze_doubles
from .analysis.patterns import analyze_patterns
from .analysis.singles import analyze_singles
from .analysis.technique import kinetic_chain
from .config import Config
from .court.calibration import CourtCalibration
from .court.model import DEFAULT_COURT
from .events.hits import detect_hits
from .events.rally import judge_rally
from .events.shots import assign_shot_types
from .perception.players import filter_on_court, select_players
from .perception.tracking import CourtTracker, merge_short_tracks
from .review import build_review
from .teaching.clips import Clip, build_clip_index
from .types import MatchMeta, Observations, PlayerInfo, PlayerObs, Rally, ShotType, ShuttleObs, side_of
from .video.io import VideoReader
from .video.segment import segment_rallies


@dataclass
class MatchResult:
    meta: MatchMeta
    rallies: List[Rally]
    analysis: Dict
    patterns: Dict
    technique: Dict = field(default_factory=dict)
    review: List[Dict] = field(default_factory=list)
    clips: List[Clip] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "meta": self.meta.to_dict(),
            "rallies": [r.to_dict() for r in self.rallies],
            "analysis": self.analysis,
            "patterns": self.patterns,
            "technique": self.technique,
            "review": self.review,
        }

    def save(self, out_dir: Union[str, Path]) -> Path:
        from .teaching.clips import save_index

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=_json_default),
                                         encoding="utf-8")
        (out / "review.json").write_text(json.dumps(self.review, ensure_ascii=False, indent=2), encoding="utf-8")
        save_index(self.clips, out / "clips.json")
        return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class Pipeline:
    """
    用法一（已有感知结果，如模拟数据，或在 GPU 机器上跑完模型导出的 JSON）：
        result = Pipeline(meta).analyze(observations)

    用法二（从视频开始）：
        pipe = Pipeline(meta, calibration=calib, player_detector=..., shuttle_detector=...)
        result, observations = pipe.run_video("match.mp4")
    """

    def __init__(
        self,
        meta: MatchMeta,
        config: Optional[Config] = None,
        calibration: Optional[CourtCalibration] = None,
        player_detector=None,
        shuttle_detector=None,
        pose_estimator=None,
        shot_classifier=None,
    ):
        self.meta = meta
        self.cfg = config or Config()
        self.calib = calibration
        self.court = calibration.court if calibration else DEFAULT_COURT
        self.player_detector = player_detector
        self.shuttle_detector = shuttle_detector
        self.pose_estimator = pose_estimator
        self.shot_classifier = shot_classifier

    # ------------------------------------------------------------------ 感知层
    def perceive(
        self, video_path: Union[str, Path], start: int = 0, end: Optional[int] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> Observations:
        if self.calib is None:
            raise ValueError("从视频分析需要先做场地标定（calibration）")
        if self.player_detector is None or self.shuttle_detector is None:
            raise ValueError("需要提供 player_detector 和 shuttle_detector")
        per_side = self.meta.discipline.players_per_side
        tracker = CourtTracker()
        players: Dict[int, List[PlayerObs]] = {}
        shuttle: List[ShuttleObs] = []
        with VideoReader(video_path) as reader:
            if not self.meta.fps or self.meta.fps <= 0:
                self.meta.fps = reader.fps
            total = end if end is not None else reader.num_frames
            for f, frame in reader.frames(start, end):
                dets = filter_on_court(self.player_detector.detect(frame), self.calib)
                dets = select_players(dets, self.calib, per_side)
                court_pts = [tuple(map(float, self.calib.foot_point(d.bbox))) for d in dets]
                assign = tracker.update(court_pts)
                poses = self.pose_estimator.estimate(frame, [d.bbox for d in dets]) if self.pose_estimator else None
                players[f] = [
                    PlayerObs(f, tid, court_pts[j], dets[j].bbox, poses[j] if poses else None) for j, tid in assign
                ]
                p = self.shuttle_detector.detect(frame)
                shuttle.append(ShuttleObs(f, p is not None, image_xy=p))
                if progress:
                    progress(f, total)
        obs = Observations(players, shuttle, (end or len(shuttle) + start))
        return self._consolidate_tracks(obs)

    def _consolidate_tracks(self, obs: Observations) -> Observations:
        """把断开的轨迹合并，使每个半场只剩规定人数的身份；并补全球员信息。"""
        tracks: Dict[int, List] = {}
        for f in sorted(obs.players):
            for o in obs.players[f]:
                tracks.setdefault(o.track_id, []).append((f, o.court_xy))
        mapping = merge_short_tracks(tracks, self.meta.discipline.players_per_side)
        for f, lst in obs.players.items():
            seen = {}
            for o in lst:
                o.track_id = mapping.get(o.track_id, o.track_id)
                seen.setdefault(o.track_id, o)  # 同一帧合并后重复的身份只保留一个
            obs.players[f] = list(seen.values())
        for tid in obs.track_ids():
            if tid not in self.meta.players:
                ys = [o.court_xy[1] for o in obs.player_track(tid)]
                self.meta.players[tid] = PlayerInfo(tid, name=f"球员{tid}", side=side_of(float(np.median(ys))))
        return obs

    # ------------------------------------------------------------------ 事件层 + 分析
    def detect_rallies(self, obs: Observations, use_court: Optional[bool] = None) -> List[Rally]:
        fps = self.meta.fps
        if use_court is None:
            use_court = any(s.court_xy is not None for s in obs.shuttle if s.visible)
        rallies = []
        for a, b in segment_rallies(obs.shuttle, fps, self.cfg.rally):
            hits, traj = detect_hits(obs, a, b, fps, self.cfg.hit, use_court=use_court)
            if not hits:
                continue
            rally = Rally(len(rallies), a, b, hits)
            court_traj = traj if use_court else self._project(traj)
            if court_traj is not None:
                judge_rally(rally, court_traj, self.meta.discipline, fps, self.court)
            assign_shot_types(hits, self.shot_classifier, self.court)
            rallies.append(rally)
        return rallies

    def _project(self, traj_img: np.ndarray) -> Optional[np.ndarray]:
        """单机位：把图像轨迹投影到地面。空中的点投影不准，但落地点（判界内外）是准的。"""
        if self.calib is None:
            return None
        out = np.full_like(traj_img, np.nan)
        ok = ~np.isnan(traj_img[:, 0])
        if ok.any():
            out[ok] = self.calib.image_to_court(traj_img[ok])
        return out

    def analyze(self, obs: Observations, use_court: Optional[bool] = None) -> MatchResult:
        rallies = self.detect_rallies(obs, use_court)
        if self.meta.discipline.is_doubles:
            analysis = analyze_doubles(self.meta, obs, rallies, self.cfg.doubles, self.court)
        else:
            analysis = analyze_singles(self.meta, obs, rallies, self.court)
        patterns = analyze_patterns(rallies, obs.track_ids())
        technique = self.analyze_technique(obs, rallies)
        result = MatchResult(self.meta, rallies, analysis, patterns, technique)
        result.review = build_review(result)
        result.clips = build_clip_index(rallies, self.meta.fps)
        return result

    def analyze_technique(
        self, obs: Observations, rallies: Sequence[Rally], shot_types: Sequence[ShotType] = (ShotType.SMASH, ShotType.CLEAR),
        before: float = 0.8, after: float = 0.2,
    ) -> Dict:
        """对有骨骼关键点的杀球、高远球做发力链分析。"""
        fps = self.meta.fps
        per_player: Dict[int, Dict] = {}
        for r in rallies:
            for h in r.hits:
                if h.shot_type not in shot_types:
                    continue
                seq = []
                for f in range(h.frame - int(before * fps), h.frame + int(after * fps) + 1):
                    kp = next((o.keypoints for o in obs.players.get(f, []) if o.track_id == h.hitter_id and o.keypoints), None)
                    if kp is not None:
                        seq.append(kp)
                if len(seq) < int(0.5 * fps):
                    continue
                kc = kinetic_chain(seq, fps)
                p = per_player.setdefault(h.hitter_id, {"analyzed": 0, "proximal_to_distal": 0, "examples": []})
                p["analyzed"] += 1
                p["proximal_to_distal"] += int(kc["proximal_to_distal"])
                if not kc["proximal_to_distal"] and len(p["examples"]) < 5:
                    p["examples"].append({"rally": r.index, "frame": h.frame, "shot": h.shot_type.value,
                                          "order": kc["observed_order"]})
        return {str(k): v for k, v in per_player.items()}

    def run_video(self, video_path: Union[str, Path], **kw) -> "tuple[MatchResult, Observations]":
        obs = self.perceive(video_path, **kw)
        return self.analyze(obs), obs
