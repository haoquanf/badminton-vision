import numpy as np

from badminton_vision.perception import (
    CourtTracker, Detection, HeatmapShuttleDetector, HOGPlayerDetector, MotionShuttleDetector,
    filter_on_court, match_poses_to_boxes, merge_short_tracks, select_players,
)
from badminton_vision.synthetic import synthetic_calibration


def test_tracker_keeps_identity_through_missed_frame():
    tr = CourtTracker()
    a, b = np.array([3.0, 2.0]), np.array([3.0, 11.0])
    ids = {}
    for f in range(30):
        pa, pb = a + [0.05 * f, 0], b - [0.05 * f, 0]
        dets = [tuple(pa), tuple(pb)] if f != 10 else [tuple(pa)]  # 第 10 帧远端漏检
        for j, tid in tr.update(dets):
            ids.setdefault(j if f != 10 else 0, set()).add(tid)
    assert ids[0] == {1}
    assert ids[1] == {2}


def test_tracker_does_not_swap_across_net():
    tr = CourtTracker(max_distance=5.0)
    tr.update([(3.0, 6.0), (3.0, 7.4)])
    out = dict((j, t) for j, t in tr.update([(3.0, 7.3), (3.0, 6.1)]))  # 顺序颠倒
    assert out[0] == 2 and out[1] == 1


def test_merge_short_tracks():
    tracks = {
        1: [(f, (3.0, 2.0)) for f in range(0, 100)],
        2: [(f, (3.0, 11.0)) for f in range(0, 100)],
        3: [(f, (3.1, 2.1)) for f in range(105, 120)],  # 近端断开后的短轨迹
    }
    mapping = merge_short_tracks(tracks, per_side=1)
    assert mapping[3] == 1 and mapping[2] == 2


def test_court_filter_and_select():
    calib = synthetic_calibration()
    def det(x, y, s):
        fx, fy = calib.court_to_image((x, y))
        return Detection((fx - 20, fy - 100, fx + 20, fy), s)
    dets = [det(3, 2, 0.9), det(3, 11, 0.8), det(3, 3, 0.5), det(-5, 6, 0.99)]  # 最后一个是场外观众
    on = filter_on_court(dets, calib)
    assert len(on) == 3
    sel = select_players(on, calib, per_side=1)
    assert [d.score for d in sel] == [0.9, 0.8]


def test_motion_shuttle_detector_follows_small_blob():
    det = MotionShuttleDetector()
    found = []
    for f in range(40):
        frame = np.full((240, 320, 3), 60, np.uint8)
        x, y = 40 + 5 * f, 120
        frame[y - 2:y + 2, x - 2:x + 2] = 255
        p = det.detect(frame)
        if f > 5 and p is not None:
            found.append(abs(p[0] - x) < 4 and abs(p[1] - y) < 4)
    assert found and np.mean(found) > 0.9


def test_heatmap_detector_scales_peak():
    def model(frames):
        h = np.zeros((90, 160))
        h[45, 80] = 0.9
        return h
    det = HeatmapShuttleDetector(model)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert det.detect(frame) is None and det.detect(frame) is None
    x, y = det.detect(frame)
    assert abs(x - 644) < 1 and abs(y - 364) < 1


def test_hog_runs_on_empty_frame():
    assert HOGPlayerDetector().detect(np.zeros((480, 640, 3), np.uint8)) == []


def test_match_poses_to_boxes():
    p1 = [(10.0, 10.0, 0.9)] * 17
    p2 = [(110.0, 110.0, 0.9)] * 17
    out = match_poses_to_boxes([p2, p1], [(0, 0, 50, 50), (100, 100, 150, 150), (300, 300, 310, 310)])
    assert out[0] is p1 and out[1] is p2 and out[2] is None
