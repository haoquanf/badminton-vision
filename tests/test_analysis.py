import numpy as np
import pytest

from badminton_vision.analysis import compare_to_reference, dtw, key_frames, kinetic_chain
from badminton_vision.analysis.doubles import FRONT_BACK, SIDE_BY_SIDE, UNCLEAR, _stabilize, classify_formation
from badminton_vision.pipeline import Pipeline
from badminton_vision.synthetic import synthetic_swing


def test_singles_analysis(singles_match):
    m = singles_match
    res = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations)
    a = res.analysis
    assert a["type"] == "singles"
    assert a["rally_stats"]["rallies"] == len(m.truth)
    assert sum(a["points"].values()) == len(m.truth)
    for p in a["players"].values():
        assert p["distance_m"] > 10
        assert 0 <= p["attack_ratio"] <= 1
        assert sum(p["straight_cross"].values()) > 0
        assert np.sum(p["heatmap"]) > 0


def test_formation_classification():
    assert classify_formation((3.0, 5.5), (3.2, 2.0), 1.0) == FRONT_BACK
    assert classify_formation((1.5, 3.0), (4.5, 3.2), 1.0) == SIDE_BY_SIDE
    assert classify_formation((3.0, 3.0), (3.3, 3.2), 1.0) == UNCLEAR
    assert _stabilize(["a"] * 10 + ["b"] * 2 + ["a"] * 10, 5) == ["a"] * 22


def test_doubles_analysis(doubles_match):
    m = doubles_match
    a = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations).analysis
    assert a["type"] == "doubles"
    assert set(a["sides"]) == {"near", "far"}
    for s in a["sides"].values():
        assert s["front_back_share"] + s["side_by_side_share"] == pytest.approx(1.0, abs=1e-3)
        assert s["transitions"] > 0
    assert a["first_three"]["top_combos"]
    assert "mixed" not in a


def test_mixed_roles(mixed_match):
    m = mixed_match
    a = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations).analysis
    for side in ("near", "far"):
        roles = a["mixed"][side]
        assert roles["female_front_share"] > 0.7  # 模拟数据里混双前后站位时女前男后
        assert roles["female_back_court_hit_share"] < 0.3


def test_patterns(singles_match):
    m = singles_match
    p = Pipeline(m.meta, calibration=m.calibration).analyze(m.observations).patterns
    for row in p["transitions"].values():
        assert sum(row.values()) == pytest.approx(1.0, abs=0.01)
    assert len(p["style_profiles"]) == 2


def test_kinetic_chain_order():
    good = kinetic_chain(synthetic_swing(), 30)
    bad = kinetic_chain(synthetic_swing(elbow_lag=-12), 30)
    assert good["proximal_to_distal"]
    assert good["observed_order"] == ["right_knee", "trunk", "right_shoulder", "right_elbow"]
    assert not bad["proximal_to_distal"]


def test_compare_to_reference_finds_elbow():
    ref = synthetic_swing()
    student = synthetic_swing(elbow_lag=-12, n=46)
    res = compare_to_reference(student, ref)
    assert res["worst_joints"][0]["joint"] == "right_elbow"
    same = compare_to_reference(ref, ref)
    assert same["dtw_mean_distance"] == pytest.approx(0.0, abs=1e-6)


def test_dtw_handles_tempo_change():
    a = np.sin(np.linspace(0, 3, 30))[:, None]
    b = np.sin(np.linspace(0, 3, 45))[:, None]
    score, path = dtw(a, b)
    assert score < 0.05
    assert path[0] == (0, 0) and path[-1] == (29, 44)


def test_key_frames():
    kf = key_frames(synthetic_swing(), 30)
    assert kf["deepest_knee_bend"] < kf["contact"]
