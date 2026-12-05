"""模式挖掘：击球序列规律、得分套路、风格画像。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import Rally, ShotType

SHOT_ORDER = [s for s in ShotType if s != ShotType.UNKNOWN]


def transition_matrix(rallies: Sequence[Rally], hitter: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """一阶马尔可夫转移：对方打出 A 之后，下一拍回 B 的概率。hitter 指定时只统计该球员的回球。"""
    counts: Dict[str, Counter] = defaultdict(Counter)
    for r in rallies:
        for a, b in zip(r.hits[:-1], r.hits[1:]):
            if hitter is not None and b.hitter_id != hitter:
                continue
            if ShotType.UNKNOWN in (a.shot_type, b.shot_type):
                continue
            counts[a.shot_type.value][b.shot_type.value] += 1
    return {a: {b: round(n / sum(c.values()), 3) for b, n in c.items()} for a, c in counts.items()}


def scoring_patterns(rallies: Sequence[Rally], n: int = 3, top: int = 10) -> List[Tuple[str, int]]:
    """主动得分回合中，最后 n 拍的击球组合（得分方的套路）。"""
    c: Counter = Counter()
    for r in rallies:
        if r.end_reason == "winner" and len(r.hits) >= n:
            c[" → ".join(h.shot_type.value for h in r.hits[-n:])] += 1
    return c.most_common(top)


def error_patterns(rallies: Sequence[Rally], top: int = 10) -> List[Tuple[str, int]]:
    """失误回合：最后一拍的击球类型与失误方式。"""
    c: Counter = Counter()
    for r in rallies:
        if r.end_reason in ("out", "net") and r.hits:
            c[f"{r.hits[-1].shot_type.value}:{r.end_reason}"] += 1
    return c.most_common(top)


def style_profile(rallies: Sequence[Rally], track_id: int) -> np.ndarray:
    """风格向量：各类击球占比 + 进攻比例 + 平均击球深度 + 平均回合拍数。可用于球员/组合之间相似度比较、聚类。"""
    hits = [h for r in rallies for h in r.hits if h.hitter_id == track_id and not h.shot_type.is_serve]
    if not hits:
        return np.zeros(len(SHOT_ORDER) + 3)
    dist = np.array([sum(h.shot_type == s for h in hits) for s in SHOT_ORDER], float) / len(hits)
    attack = np.mean([h.shot_type.is_attacking for h in hits])
    depth = np.mean([h.features.get("hit_dist_to_net", np.nan) for h in hits])
    rl = np.mean([len(r.hits) for r in rallies if any(h.hitter_id == track_id for h in r.hits)])
    return np.concatenate([dist, [attack, np.nan_to_num(depth) / 6.7, rl / 20.0]])


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def analyze_patterns(rallies: Sequence[Rally], track_ids: Sequence[int]) -> Dict:
    return {
        "transitions": transition_matrix(rallies),
        "transitions_by_player": {str(t): transition_matrix(rallies, t) for t in track_ids},
        "scoring_patterns": scoring_patterns(rallies),
        "error_patterns": error_patterns(rallies),
        "style_profiles": {str(t): [round(float(v), 3) for v in style_profile(rallies, t)] for t in track_ids},
        "style_dimensions": [s.value for s in SHOT_ORDER] + ["attack_ratio", "mean_hit_depth", "mean_rally_len"],
    }
