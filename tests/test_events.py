import numpy as np
import pytest

from badminton_vision.events.hits import detect_hits
from badminton_vision.events.rally import judge_rally
from badminton_vision.events.shots import (
    LearnedShotClassifier, RuleShotClassifier, accuracy, assign_shot_types, shot_features,
)
from badminton_vision.events.trajectory import interpolate_gaps, remove_outliers
from badminton_vision.synthetic import generate_match
from badminton_vision.types import Discipline, Rally, ShotType
from badminton_vision.video.segment import segment_rallies


def _run(match):
    fps = match.meta.fps
    segs = segment_rallies(match.observations.shuttle, fps)
    rallies = []
    for i, (a, b) in enumerate(segs):
        hits, traj = detect_hits(match.observations, a, b, fps)
        r = Rally(i, a, b, hits)
        judge_rally(r, traj, match.meta.discipline, fps)
        assign_shot_types(hits)
        rallies.append(r)
    return rallies


@pytest.mark.parametrize("name", ["singles_match", "mixed_match", "doubles_match"])
def test_rally_segmentation(name, request):
    m = request.getfixturevalue(name)
    segs = segment_rallies(m.observations.shuttle, m.meta.fps)
    assert len(segs) == len(m.truth)
    for (a, b), t in zip(segs, m.truth):
        assert abs(a - t.start_frame) <= 3


@pytest.mark.parametrize("name", ["singles_match", "mixed_match", "doubles_match"])
def test_hits_hitters_and_outcomes(name, request):
    m = request.getfixturevalue(name)
    rallies = _run(m)
    frame_ok = hitter_ok = total = 0
    pred, truth = [], []
    outcome_ok = 0
    for r, t in zip(rallies, m.truth):
        outcome_ok += r.winner_side == t.winner_side and r.end_reason == t.end_reason
        assert len(r.hits) == len(t.hits)
        for h, th in zip(r.hits, t.hits):
            total += 1
            frame_ok += abs(h.frame - th.frame) <= 3
            hitter_ok += h.hitter_id == th.hitter_id
            pred.append(h.shot_type)
            truth.append(th.shot_type)
    assert frame_ok / total >= 0.95
    assert hitter_ok / total >= 0.95
    assert outcome_ok / len(rallies) >= 0.9
    assert accuracy(pred, truth) >= 0.85


def test_rule_classifier_basic_cases():
    clf = RuleShotClassifier()
    base = {"lateral_change": 0.5, "hit_height": np.nan}
    assert clf.classify_one({**base, "hit_dist_to_net": 2.4, "target_dist_to_net": 2.3, "flight_time": 0.8, "is_first": 1}) == ShotType.SERVE_SHORT
    assert clf.classify_one({**base, "hit_dist_to_net": 5.5, "target_dist_to_net": 3.5, "flight_time": 0.45, "is_first": 0}) == ShotType.SMASH
    assert clf.classify_one({**base, "hit_dist_to_net": 5.5, "target_dist_to_net": 1.2, "flight_time": 1.0, "is_first": 0}) == ShotType.DROP
    assert clf.classify_one({**base, "hit_dist_to_net": 1.0, "target_dist_to_net": 5.8, "flight_time": 1.4, "is_first": 0}) == ShotType.LIFT
    assert clf.classify_one({**base, "hit_dist_to_net": 1.0, "target_dist_to_net": 1.0, "flight_time": 0.9, "is_first": 0}) == ShotType.NET
    # 有击球高度时，低点快球是平抽
    assert clf.classify_one({**base, "hit_dist_to_net": 5.0, "target_dist_to_net": 3.5, "flight_time": 0.5, "is_first": 0, "hit_height": 1.4}) == ShotType.DRIVE


def test_learned_classifier_trains_on_labels(tmp_path):
    feats, labels = [], []
    for seed in range(4):
        m = generate_match(Discipline.MS, n_rallies=15, seed=100 + seed)
        for r, t in zip(_run(m), m.truth):
            for i, (h, th) in enumerate(zip(r.hits[:-1], t.hits[:-1])):  # 最后一拍目标点不完整，跳过
                feats.append(shot_features(h, i == 0))
                labels.append(th.shot_type)
    split = int(len(feats) * 0.8)
    clf = LearnedShotClassifier(n_estimators=100).fit(feats[:split], labels[:split])
    pred = [clf.classify_one(f) for f in feats[split:]]
    assert accuracy(pred, labels[split:]) >= 0.85
    clf.save(tmp_path / "m.pkl")
    again = LearnedShotClassifier.load(tmp_path / "m.pkl")
    assert again.classify_one(feats[0]) == clf.classify_one(feats[0])


def test_trajectory_cleaning():
    arr = np.array([[0, 0], [0, 0.1], [9, 9], [0, 0.3], [np.nan, np.nan], [np.nan, np.nan], [0, 0.6]], float)
    clean = remove_outliers(arr, max_step=0.5)
    assert np.isnan(clean[2, 0])
    filled = interpolate_gaps(clean, max_gap=3)
    assert filled[5, 1] == pytest.approx(0.5)
