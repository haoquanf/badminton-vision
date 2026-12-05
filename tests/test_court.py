import numpy as np
import pytest

from badminton_vision.court import CourtCalibration, DEFAULT_COURT, parse_points
from badminton_vision.court.calibration import line_intersection
from badminton_vision.synthetic import SYNTHETIC_CORNERS
from badminton_vision.types import Discipline


def test_dimensions():
    kp = DEFAULT_COURT.keypoints()
    assert kp["far_right"] == (6.10, 13.40)
    assert DEFAULT_COURT.net_y == pytest.approx(6.70)
    assert kp["near_short_service_left"][1] == pytest.approx(6.70 - 1.98)


def test_calibration_roundtrip(tmp_path):
    calib = CourtCalibration.from_corners(SYNTHETIC_CORNERS)
    assert calib.reprojection_error < 1e-6
    for name, p in DEFAULT_COURT.keypoints().items():
        img = calib.court_to_image(p)
        back = calib.image_to_court(img)
        assert np.allclose(back, p, atol=1e-6), name
    path = tmp_path / "calib.json"
    calib.save(path)
    loaded = CourtCalibration.load(path)
    assert np.allclose(loaded.H, calib.H)


def test_calibration_with_named_points():
    calib = CourtCalibration.from_corners(SYNTHETIC_CORNERS)
    names = ["near_left", "near_right", "far_right", "far_left", "near_short_service_center"]
    img = [tuple(calib.court_to_image(DEFAULT_COURT.keypoints()[n])) for n in names]
    calib2 = CourtCalibration.from_points(img, names)
    assert calib2.reprojection_error < 1e-3


def test_needs_four_points():
    with pytest.raises(ValueError):
        CourtCalibration.from_points([(0, 0), (1, 0), (1, 1)], ["near_left", "near_right", "far_right"])


def test_in_out_singles_vs_doubles():
    alley = (0.2, 3.0)  # 双打边线与单打边线之间
    assert DEFAULT_COURT.is_in(alley, Discipline.MD)
    assert not DEFAULT_COURT.is_in(alley, Discipline.MS)
    assert not DEFAULT_COURT.is_in((3.0, 13.6), Discipline.MD)


def test_zone_left_right_flip_for_far_side():
    assert DEFAULT_COURT.zone((0.5, 12.5)) == ("back", "right")  # 远端球员视角
    assert DEFAULT_COURT.zone((0.5, 1.0)) == ("back", "left")
    assert DEFAULT_COURT.zone((3.0, 6.0))[0] == "front"


def test_parse_points_and_intersection():
    assert parse_points("1,2; 3,4;") == [(1.0, 2.0), (3.0, 4.0)]
    assert line_intersection((0, 0, 2, 2), (0, 2, 2, 0)) == pytest.approx((1.0, 1.0))
    assert line_intersection((0, 0, 1, 0), (0, 1, 1, 1)) is None
