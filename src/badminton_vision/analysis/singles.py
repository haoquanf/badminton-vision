"""单打分析（男单、女单）：步法、击球分布、线路与落点、节奏。"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..court.model import DEFAULT_COURT, CourtModel
from ..types import Hit, MatchMeta, Observations, Rally, other_side
from . import common


def readiness(obs: Observations, rallies: Sequence[Rally], track_id: int, side: str, court: CourtModel) -> float:
    """回中能力：对手击球瞬间，本方球员离中心位置的平均距离（米）。越小说明回位越及时。"""
    base = np.asarray(court.base_position(side))
    ds = []
    for r in rallies:
        for h in r.hits:
            if h.side == other_side(side):
                for o in obs.players.get(h.frame, []):
                    if o.track_id == track_id:
                        ds.append(float(np.linalg.norm(np.asarray(o.court_xy) - base)))
    return float(np.mean(ds)) if ds else float("nan")


def analyze_singles(
    meta: MatchMeta, obs: Observations, rallies: Sequence[Rally], court: CourtModel = DEFAULT_COURT
) -> Dict:
    all_hits: List[Hit] = [h for r in rallies for h in r.hits]
    players = {}
    for tid in obs.track_ids():
        hits = [h for h in all_hits if h.hitter_id == tid]
        info = meta.players.get(tid)
        side = info.side if info and info.side else (hits[0].side if hits else "near")
        players[tid] = {
            "name": info.name if info else f"球员{tid}",
            "side": side,
            "distance_m": round(common.distance_covered(obs, tid, rallies), 1),
            "readiness_m": round(readiness(obs, rallies, tid, side, court), 2),
            "heatmap": common.position_heatmap(obs, tid, rallies, court=court),
            "shots": common.shot_counts(hits),
            "landing_zones": common.landing_zones(hits, court),
            "straight_cross": common.straight_cross(hits),
            "attack_ratio": round(common.attack_ratio(hits), 3),
            "outcomes": common.point_outcomes(rallies, tid),
        }
    return {
        "type": "singles",
        "discipline": meta.discipline.value,
        "rally_stats": common.rally_length_stats(rallies, meta.fps),
        "points": common.points_by_side(rallies),
        "players": players,
    }
