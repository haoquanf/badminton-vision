"""击球类型识别。

提供两种分类器，接口相同：
- `RuleShotClassifier`：基于击球位置、落点、飞行时间的规则，不需要训练数据，适合冷启动；
- `LearnedShotClassifier`：scikit-learn 随机森林，用教练标注过的数据训练后替换规则。

击球类型的标签体系由教练定义（见 docs/labeling_guide.md），这里给出的是常用的一套。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np

from ..config import ShotRuleConfig
from ..court.model import DEFAULT_COURT, CourtModel
from ..types import Hit, ShotType

FEATURE_NAMES = [
    "hit_dist_to_net",
    "target_dist_to_net",
    "flight_time",
    "lateral_change",
    "is_first",
    "hit_height",
]


def shot_features(hit: Hit, is_first: bool, court: CourtModel = DEFAULT_COURT) -> Dict[str, float]:
    d_hit = court.distance_to_net(hit.position)
    d_tgt = court.distance_to_net(hit.target) if hit.target else np.nan
    lat = abs(hit.target[0] - hit.position[0]) if hit.target else np.nan
    return {
        "hit_dist_to_net": float(d_hit),
        "target_dist_to_net": float(d_tgt),
        "flight_time": float(hit.flight_time) if hit.flight_time else np.nan,
        "lateral_change": float(lat),
        "is_first": 1.0 if is_first else 0.0,
        "hit_height": float(hit.features.get("hit_height", np.nan)),
    }


class RuleShotClassifier:
    def __init__(self, cfg: ShotRuleConfig = ShotRuleConfig()):
        self.cfg = cfg

    def classify_one(self, f: Dict[str, float]) -> ShotType:
        c = self.cfg
        d_hit, d_tgt, t = f["hit_dist_to_net"], f["target_dist_to_net"], f["flight_time"]
        if f["is_first"]:
            if np.isnan(d_tgt):
                return ShotType.UNKNOWN
            return ShotType.SERVE_SHORT if d_tgt < c.short_serve_max else ShotType.SERVE_LONG
        if np.isnan(d_tgt):
            return ShotType.UNKNOWN  # 最后一拍，没有下一拍可推断目标（可用落点补充）
        fast = not np.isnan(t) and t < c.fast_flight
        if d_hit < c.front_zone:  # 前场
            if d_tgt < c.front_zone + 0.5:
                return ShotType.NET
            if d_tgt > c.back_zone:
                return ShotType.LIFT
            return ShotType.PUSH
        # 中后场
        if d_tgt > c.back_zone and not fast:
            return ShotType.CLEAR
        if fast:
            height = f.get("hit_height", np.nan)
            if not np.isnan(height):  # 有击球高度时直接区分杀球与平抽
                return ShotType.SMASH if height > 2.2 else ShotType.DRIVE
            return ShotType.SMASH if d_hit > c.back_zone - 0.5 else ShotType.DRIVE
        if d_tgt < c.front_zone + 0.8:
            return ShotType.DROP
        return ShotType.DRIVE

    def classify(self, hits: Sequence[Hit], court: CourtModel = DEFAULT_COURT) -> List[ShotType]:
        return [self.classify_one(shot_features(h, i == 0, court)) for i, h in enumerate(hits)]


class LearnedShotClassifier:
    """随机森林击球分类器。训练数据 = 特征 + 教练标注的击球类型。"""

    def __init__(self, n_estimators: int = 200, random_state: int = 0):
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        self.fitted = False

    @staticmethod
    def to_matrix(features: Sequence[Dict[str, float]]) -> np.ndarray:
        X = np.array([[f.get(k, np.nan) for k in FEATURE_NAMES] for f in features], dtype=float)
        return np.nan_to_num(X, nan=-1.0)

    def fit(self, features: Sequence[Dict[str, float]], labels: Sequence[ShotType]) -> "LearnedShotClassifier":
        self.model.fit(self.to_matrix(features), [ShotType(l).value for l in labels])
        self.fitted = True
        return self

    def classify_one(self, f: Dict[str, float]) -> ShotType:
        return ShotType(self.model.predict(self.to_matrix([f]))[0])

    def classify(self, hits: Sequence[Hit], court: CourtModel = DEFAULT_COURT) -> List[ShotType]:
        if not hits:
            return []
        feats = [shot_features(h, i == 0, court) for i, h in enumerate(hits)]
        return [ShotType(v) for v in self.model.predict(self.to_matrix(feats))]

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self.model, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LearnedShotClassifier":
        obj = cls()
        with open(path, "rb") as fh:
            obj.model = pickle.load(fh)
        obj.fitted = True
        return obj


def assign_shot_types(hits: Sequence[Hit], classifier=None, court: CourtModel = DEFAULT_COURT) -> None:
    """就地写入 hit.shot_type 和 hit.features。"""
    classifier = classifier or RuleShotClassifier()
    types = classifier.classify(hits, court)
    for i, (h, t) in enumerate(zip(hits, types)):
        h.features.update({k: v for k, v in shot_features(h, i == 0, court).items() if not np.isnan(v)})
        h.shot_type = t


def accuracy(pred: Sequence[ShotType], truth: Sequence[ShotType]) -> float:
    pairs = [(p, t) for p, t in zip(pred, truth) if t != ShotType.UNKNOWN]
    if not pairs:
        return 0.0
    return sum(p == t for p, t in pairs) / len(pairs)


def confusion(pred: Sequence[ShotType], truth: Sequence[ShotType]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for p, t in zip(pred, truth):
        out.setdefault(t.value, {}).setdefault(p.value, 0)
        out[t.value][p.value] += 1
    return out
