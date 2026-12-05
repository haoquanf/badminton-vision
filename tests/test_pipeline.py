import json

import cv2
import numpy as np

from badminton_vision.cli import main
from badminton_vision.config import Config
from badminton_vision.pipeline import Pipeline
from badminton_vision.synthetic import generate_match, synthetic_swing
from badminton_vision.teaching import build_clip_index, find, render_tactics_board, write_report
from badminton_vision.types import Discipline, MatchMeta, Observations


def test_observations_roundtrip(singles_match):
    obs = singles_match.observations
    again = Observations.from_dict(json.loads(json.dumps(obs.to_dict())))
    assert again.num_frames == obs.num_frames
    assert again.track_ids() == obs.track_ids()
    assert sum(s.visible for s in again.shuttle) == sum(s.visible for s in obs.shuttle)


def test_meta_roundtrip(mixed_match):
    d = mixed_match.meta.to_dict()
    again = MatchMeta.from_dict(json.loads(json.dumps(d)))
    assert again.discipline == Discipline.XD
    assert {p.gender for p in again.players.values()} == {"M", "F"}


def test_config_roundtrip(tmp_path):
    cfg = Config()
    cfg.hit.min_travel = 1.2
    cfg.save(tmp_path / "c.json")
    assert Config.load(tmp_path / "c.json").hit.min_travel == 1.2
    try:
        Config.from_dict({"hit": {"nope": 1}})
    except KeyError:
        pass
    else:
        raise AssertionError("未知配置项应报错")


def test_full_pipeline_report_and_review(mixed_match, tmp_path):
    m = mixed_match
    res = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    out = res.save(tmp_path)
    report = write_report(res, m.observations, tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "混双分工" in text and "待教练审核" in text
    assert (tmp_path / "figures" / "formation_timeline.png").exists()
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    assert review and all(r["status"] == "待审核" for r in review)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert len(result["rallies"]) == len(m.truth)


def test_clip_index(singles_match):
    m = singles_match
    res = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    clips = build_clip_index(res.rallies, m.meta.fps)
    assert find(clips, "shot:")
    assert len(find(clips, "end:")) == len(res.rallies)
    for c in clips:
        assert c.start_frame <= c.end_frame


def test_tactics_board_video(doubles_match, tmp_path):
    m = doubles_match
    res = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    path = render_tactics_board(m.observations, res.rallies[0], tmp_path / "board.mp4", m.meta.fps)
    cap = cv2.VideoCapture(path)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == res.rallies[0].end_frame - res.rallies[0].start_frame + 1


def test_single_camera_mode():
    """只有图像坐标（单机位）：靠标定把落点投影到地面，仍能切分回合、判定大部分结果。"""
    m = generate_match(Discipline.MD, n_rallies=10, seed=21)
    for s in m.observations.shuttle:
        s.court_xy = None
    res = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    assert len(res.rallies) == len(m.truth)
    ok = sum(r.winner_side == t.winner_side for r, t in zip(res.rallies, m.truth))
    assert ok / len(m.truth) >= 0.6


def test_technique_in_pipeline(singles_match):
    """给杀球击球者加上骨骼关键点后，流水线会输出发力链分析。"""
    m = generate_match(Discipline.MS, n_rallies=8, seed=31)
    pipe = Pipeline(m.meta, calibration=m.calibration)
    rallies = pipe.detect_rallies(m.observations)
    swing = synthetic_swing(n=31)
    n = 0
    for r in rallies:
        for h in r.hits:
            if h.shot_type.value == "smash":
                for k, f in enumerate(range(h.frame - 24, h.frame + 7)):
                    for o in m.observations.players.get(f, []):
                        if o.track_id == h.hitter_id:
                            o.keypoints = swing[k]
                n += 1
    res = pipe.analyze(m.observations)
    if n:
        t = next(iter(res.technique.values()))
        assert t["analyzed"] >= 1 and t["proximal_to_distal"] == t["analyzed"]


def test_cli_demo(tmp_path):
    out = tmp_path / "demo"
    assert main(["demo", "--discipline", "WD", "--rallies", "6", "--out", str(out), "--no-video"]) == 0
    assert (out / "report.md").exists() and (out / "observations.json").exists()
    assert main(["analyze-observations", str(out / "observations.json"), "--discipline", "WD", "--out", str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "review.json").exists()


def test_cli_calibrate_image(tmp_path):
    from badminton_vision.court.calibration import draw_court_overlay
    from badminton_vision.synthetic import SYNTHETIC_CORNERS, synthetic_calibration

    frame = draw_court_overlay(np.zeros((1080, 1920, 3), np.uint8), synthetic_calibration(), (255, 255, 255), 3)
    img = tmp_path / "frame.png"
    cv2.imwrite(str(img), frame)
    corners = ";".join(f"{x},{y}" for x, y in SYNTHETIC_CORNERS)
    assert main(["calibrate", str(img), "--corners", corners, "--out", str(tmp_path / "c.json")]) == 0
    assert (tmp_path / "c.check.jpg").exists()
    assert main(["calibrate", str(img), "--out", str(tmp_path / "c2.json")]) == 0
    assert (tmp_path / "c2.lines.jpg").exists()
