"""命令行入口。

  badminton-vision demo --discipline XD --out outputs/demo_xd
  badminton-vision calibrate match.mp4 --frame 100 --corners "x,y;x,y;x,y;x,y" --out calib.json
  badminton-vision analyze match.mp4 --discipline MS --calibration calib.json --out outputs/ms
  badminton-vision analyze-observations obs.json --discipline MD --out outputs/md
  badminton-vision export-clips match.mp4 outputs/ms/clips.json --tag end:winner --out outputs/ms/clips
  badminton-vision train-shots labeled_hits.json --out shot_model.pkl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import cv2


def _meta(args, fps: float):
    from .types import Discipline, MatchMeta, PlayerInfo

    meta = MatchMeta(Discipline(args.discipline), fps=fps, title=args.title or "")
    if getattr(args, "players", None):
        for pid, info in json.loads(Path(args.players).read_text(encoding="utf-8")).items():
            meta.players[int(pid)] = PlayerInfo(int(pid), **info)
    return meta


def _finish(result, obs, out: Path, tactics_board: bool = False) -> None:
    from .teaching.overlay import render_tactics_board
    from .teaching.report import write_report

    result.save(out)
    report = write_report(result, obs, out)
    print(f"回合数：{len(result.rallies)}，击球数：{sum(len(r.hits) for r in result.rallies)}")
    print(f"教材初稿：{report}")
    print(f"待审核结论：{out / 'review.json'}（{len(result.review)} 条）")
    if tactics_board and result.rallies:
        longest = max(result.rallies, key=lambda r: len(r.hits))
        p = render_tactics_board(obs, longest, out / f"tactics_rally{longest.index + 1}.mp4", result.meta.fps)
        print(f"战术板动画：{p}")


def cmd_demo(args) -> int:
    from .pipeline import Pipeline
    from .synthetic import generate_match
    from .types import Discipline

    m = generate_match(Discipline(args.discipline), n_rallies=args.rallies, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(json.dumps(m.observations.to_dict()), encoding="utf-8")
    result = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    _finish(result, m.observations, out, tactics_board=not args.no_video)
    return 0


def cmd_calibrate(args) -> int:
    from .court.calibration import CourtCalibration, detect_court_lines, draw_court_overlay, parse_points
    from .video.io import VideoReader

    src = Path(args.source)
    if src.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        frame = cv2.imread(str(src))
    else:
        with VideoReader(src) as r:
            frame = r.read(args.frame)
    if frame is None:
        print("读取画面失败", file=sys.stderr)
        return 1
    if not args.corners:
        lines = detect_court_lines(frame)
        vis = frame.copy()
        for x1, y1, x2, y2 in lines:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        path = Path(args.out).with_suffix(".lines.jpg")
        cv2.imwrite(str(path), vis)
        print(f"检测到 {len(lines)} 条线段，已画在 {path}。请在图上读出四个双打外角的像素坐标，"
              f"按 近左;近右;远右;远左 的顺序用 --corners 传入。")
        return 0
    calib = CourtCalibration.from_corners(parse_points(args.corners))
    calib.save(args.out)
    check = Path(args.out).with_suffix(".check.jpg")
    cv2.imwrite(str(check), draw_court_overlay(frame, calib))
    print(f"标定已保存：{args.out}（重投影误差 {calib.reprojection_error:.3f} 米）。请打开 {check} 检查场地线是否对齐。")
    return 0


def _build_detectors(args):
    from .perception.players import HOGPlayerDetector, YOLOPlayerDetector
    from .perception.pose import RTMPoseEstimator
    from .perception.shuttle import MotionShuttleDetector

    player = YOLOPlayerDetector(args.weights) if args.detector == "yolo" else HOGPlayerDetector()
    shuttle = MotionShuttleDetector()
    pose = RTMPoseEstimator() if args.pose else None
    return player, shuttle, pose


def cmd_analyze(args) -> int:
    from .court.calibration import CourtCalibration, parse_points
    from .pipeline import Pipeline
    from .teaching.overlay import annotate_video
    from .video.io import VideoReader

    if args.calibration:
        calib = CourtCalibration.load(args.calibration)
    elif args.corners:
        calib = CourtCalibration.from_corners(parse_points(args.corners))
    else:
        print("需要 --calibration 或 --corners（先运行 calibrate 子命令）", file=sys.stderr)
        return 1
    with VideoReader(args.video) as r:
        fps = r.fps
    player, shuttle, pose = _build_detectors(args)
    pipe = Pipeline(_meta(args, fps), calibration=calib, player_detector=player, shuttle_detector=shuttle,
                    pose_estimator=pose, shot_classifier=_load_classifier(args))

    def progress(f, total):
        if f % 300 == 0:
            print(f"  感知中… {f}/{total}", flush=True)

    obs = pipe.perceive(args.video, start=args.start, end=args.end, progress=progress)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(json.dumps(obs.to_dict()), encoding="utf-8")
    result = pipe.analyze(obs)
    _finish(result, obs, out)
    if args.annotate:
        p = annotate_video(args.video, obs, result.rallies, calib, out / "annotated.mp4", args.start, args.end)
        print(f"标注视频：{p}")
    return 0


def cmd_analyze_observations(args) -> int:
    from .court.calibration import CourtCalibration
    from .pipeline import Pipeline
    from .types import Observations

    obs = Observations.from_dict(json.loads(Path(args.observations).read_text(encoding="utf-8")))
    calib = CourtCalibration.load(args.calibration) if args.calibration else None
    pipe = Pipeline(_meta(args, args.fps), calibration=calib, shot_classifier=_load_classifier(args))
    if not pipe.meta.players:
        pipe._consolidate_tracks(obs)
    result = pipe.analyze(obs)
    _finish(result, obs, Path(args.out), tactics_board=args.tactics_board)
    return 0


def cmd_export_clips(args) -> int:
    from .teaching.clips import Clip, export_clips

    clips = [Clip(**c) for c in json.loads(Path(args.index).read_text(encoding="utf-8"))]
    if args.tag:
        clips = [c for c in clips if c.tag.startswith(args.tag)]
    paths = export_clips(args.video, clips[: args.limit] if args.limit else clips, args.out)
    print(f"导出 {len(paths)} 个片段到 {args.out}")
    return 0


def cmd_train_shots(args) -> int:
    """训练数据格式：[{"features": {...}, "label": "smash"}, ...]，features 字段见 events/shots.py 的 FEATURE_NAMES。"""
    from .events.shots import LearnedShotClassifier, accuracy
    from .types import ShotType
    from sklearn.model_selection import train_test_split

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    X = [d["features"] for d in data]
    y = [ShotType(d["label"]) for d in data]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    clf = LearnedShotClassifier().fit(Xtr, ytr)
    pred = [clf.classify_one(f) for f in Xte]
    print(f"验证集准确率：{accuracy(pred, yte):.3f}（{len(Xte)} 条）")
    clf.save(args.out)
    print(f"模型已保存：{args.out}")
    return 0


def _load_classifier(args):
    if getattr(args, "shot_model", None):
        from .events.shots import LearnedShotClassifier

        return LearnedShotClassifier.load(args.shot_model)
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="badminton-vision", description="羽毛球比赛视频 → 战术与技术分析 → 教材初稿")
    sub = p.add_subparsers(dest="command", required=True)
    disciplines = ["MS", "WS", "MD", "WD", "XD"]

    d = sub.add_parser("demo", help="用模拟数据跑通整条流程")
    d.add_argument("--discipline", choices=disciplines, default="MS")
    d.add_argument("--rallies", type=int, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default="outputs/demo")
    d.add_argument("--no-video", action="store_true", help="不生成战术板动画")
    d.set_defaults(func=cmd_demo)

    c = sub.add_parser("calibrate", help="场地标定")
    c.add_argument("source", help="视频或图片")
    c.add_argument("--frame", type=int, default=0)
    c.add_argument("--corners", help='四个双打外角像素坐标 "x,y;x,y;x,y;x,y"，顺序：近左;近右;远右;远左')
    c.add_argument("--out", default="calibration.json")
    c.set_defaults(func=cmd_calibrate)

    a = sub.add_parser("analyze", help="从视频开始分析")
    a.add_argument("video")
    a.add_argument("--discipline", choices=disciplines, required=True)
    a.add_argument("--calibration")
    a.add_argument("--corners")
    a.add_argument("--detector", choices=["hog", "yolo"], default="hog")
    a.add_argument("--weights", default="yolov8n.pt")
    a.add_argument("--pose", action="store_true", help="启用姿态估计（需要 rtmlib）")
    a.add_argument("--players", help="球员信息 JSON：{\"1\": {\"name\": \"…\", \"gender\": \"M\", \"side\": \"near\"}}")
    a.add_argument("--shot-model", help="训练好的击球分类模型（train-shots 生成）")
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--end", type=int)
    a.add_argument("--title", default="")
    a.add_argument("--annotate", action="store_true", help="输出叠加标注的视频")
    a.add_argument("--out", default="outputs/match")
    a.set_defaults(func=cmd_analyze)

    o = sub.add_parser("analyze-observations", help="分析已有的感知结果 JSON")
    o.add_argument("observations")
    o.add_argument("--discipline", choices=disciplines, required=True)
    o.add_argument("--fps", type=float, default=30.0)
    o.add_argument("--calibration")
    o.add_argument("--players")
    o.add_argument("--shot-model")
    o.add_argument("--title", default="")
    o.add_argument("--tactics-board", action="store_true")
    o.add_argument("--out", default="outputs/match")
    o.set_defaults(func=cmd_analyze_observations)

    e = sub.add_parser("export-clips", help="按标签从原视频剪出教学片段")
    e.add_argument("video")
    e.add_argument("index", help="clips.json")
    e.add_argument("--tag", help="标签前缀，如 shot:smash、end:winner、rally:long")
    e.add_argument("--limit", type=int)
    e.add_argument("--out", default="outputs/clips")
    e.set_defaults(func=cmd_export_clips)

    t = sub.add_parser("train-shots", help="用教练标注数据训练击球分类器")
    t.add_argument("data")
    t.add_argument("--out", default="shot_model.pkl")
    t.set_defaults(func=cmd_train_shots)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
