"""双打分析（男双、女双、混双）：站位与轮转、搭档配合、前三拍、混双分工。"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import DoublesConfig
from ..court.model import DEFAULT_COURT, CourtModel
from ..types import Discipline, Hit, MatchMeta, Observations, Rally, side_of
from . import common

FRONT_BACK = "front_back"  # 前后站位（进攻）
SIDE_BY_SIDE = "side_by_side"  # 左右站位（防守）
UNCLEAR = "unclear"
FORMATION_ZH = {FRONT_BACK: "前后站位（进攻）", SIDE_BY_SIDE: "左右站位（防守）", UNCLEAR: "过渡"}


def classify_formation(p1: Sequence[float], p2: Sequence[float], min_gap: float, court: CourtModel = DEFAULT_COURT) -> str:
    dy = abs(court.distance_to_net(p1) - court.distance_to_net(p2))
    dx = abs(p1[0] - p2[0])
    if max(dx, dy) < min_gap:
        return UNCLEAR
    return FRONT_BACK if dy >= dx else SIDE_BY_SIDE


def side_players(obs: Observations, meta: MatchMeta) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {"near": [], "far": []}
    for tid in obs.track_ids():
        info = meta.players.get(tid)
        if info and info.side:
            out[info.side].append(tid)
        else:
            track = obs.player_track(tid)
            ys = [o.court_xy[1] for o in track]
            out[side_of(float(np.median(ys)))].append(tid)
    return out


def _stabilize(labels: List[str], min_len: int) -> List[str]:
    """去掉持续时间过短的阵型片段（并入前一段），避免抖动被算成轮转。"""
    if not labels:
        return labels
    runs: List[Tuple[str, int]] = []
    for l in labels:
        if runs and runs[-1][0] == l:
            runs[-1] = (l, runs[-1][1] + 1)
        else:
            runs.append((l, 1))
    out: List[str] = []
    prev: Optional[str] = None
    for l, n in runs:
        if (n < min_len or l == UNCLEAR) and prev is not None:
            out.extend([prev] * n)
        else:
            out.extend([l] * n)
            prev = l
    return out


def formation_timeline(
    obs: Observations, rally: Rally, pair: Sequence[int], cfg: DoublesConfig, fps: float,
    court: CourtModel = DEFAULT_COURT,
) -> List[str]:
    a = common.smooth_positions(common.player_positions(obs, pair[0], range(rally.start_frame, rally.end_frame + 1)))
    b = common.smooth_positions(common.player_positions(obs, pair[1], range(rally.start_frame, rally.end_frame + 1)))
    labels = []
    for p, q in zip(a, b):
        labels.append(UNCLEAR if np.isnan(p[0]) or np.isnan(q[0]) else classify_formation(p, q, cfg.formation_min_gap, court))
    return _stabilize(labels, max(1, int(cfg.formation_min_seconds * fps)))


def _last_hit_before(hits: Sequence[Hit], frame: int) -> Optional[Hit]:
    prev = [h for h in hits if h.frame <= frame]
    return prev[-1] if prev else None


def analyze_side(
    obs: Observations, rallies: Sequence[Rally], pair: List[int], side: str, cfg: DoublesConfig, fps: float,
    court: CourtModel = DEFAULT_COURT,
) -> Dict:
    counts: Counter = Counter()
    transitions = 0
    to_attack_triggers: Counter = Counter()
    to_defense_triggers: Counter = Counter()
    partner_dist: List[float] = []
    for r in rallies:
        tl = formation_timeline(obs, r, pair, cfg, fps, court)
        counts.update(tl)
        for i in range(1, len(tl)):
            if tl[i] != tl[i - 1] and UNCLEAR not in (tl[i], tl[i - 1]):
                transitions += 1
                trig = _last_hit_before(r.hits, r.start_frame + i)
                key = trig.shot_type.value if trig else "none"
                (to_attack_triggers if tl[i] == FRONT_BACK else to_defense_triggers)[key] += 1
        a = common.player_positions(obs, pair[0], range(r.start_frame, r.end_frame + 1))
        b = common.player_positions(obs, pair[1], range(r.start_frame, r.end_frame + 1))
        d = np.linalg.norm(a - b, axis=1)
        partner_dist.extend(d[~np.isnan(d)].tolist())
    total = sum(counts[k] for k in (FRONT_BACK, SIDE_BY_SIDE)) or 1
    return {
        "players": pair,
        "front_back_share": round(counts[FRONT_BACK] / total, 3),
        "side_by_side_share": round(counts[SIDE_BY_SIDE] / total, 3),
        "transitions": transitions,
        "transitions_per_rally": round(transitions / max(len(rallies), 1), 2),
        "to_attack_triggers": dict(to_attack_triggers),  # 转为进攻站位前，最近一拍是什么球
        "to_defense_triggers": dict(to_defense_triggers),
        "mean_partner_distance_m": round(float(np.mean(partner_dist)), 2) if partner_dist else None,
        "middle": middle_balls(obs, rallies, pair, side, cfg, court),
    }


def middle_balls(
    obs: Observations, rallies: Sequence[Rally], pair: List[int], side: str, cfg: DoublesConfig,
    court: CourtModel = DEFAULT_COURT,
) -> Dict:
    """中路球：本方左右站位时，对方打到两人之间的球。统计谁接、以及丢在中路的分。"""
    taken: Counter = Counter()
    lost_in_middle = 0
    total = 0
    for r in rallies:
        balls = [h for h in r.hits if h.side != side and h.target is not None]
        for h in balls:
            a = _pos_at(obs, pair[0], h.frame)
            b = _pos_at(obs, pair[1], h.frame)
            if a is None or b is None:
                continue
            if classify_formation(a, b, cfg.formation_min_gap, court) != SIDE_BY_SIDE:
                continue
            lo, hi = sorted((a[0], b[0]))
            margin = (hi - lo) * 0.25
            if not (lo + margin <= h.target[0] <= hi - margin):
                continue
            total += 1
            nxt = [x for x in r.hits if x.frame > h.frame]
            if nxt and nxt[0].side == side:
                taken[nxt[0].hitter_id] += 1
            elif h is r.hits[-1] and r.end_reason == "winner":
                lost_in_middle += 1
    return {"total": total, "taken_by": {str(k): v for k, v in taken.items()}, "lost": lost_in_middle}


def _pos_at(obs: Observations, tid: int, frame: int) -> Optional[Tuple[float, float]]:
    for o in obs.players.get(frame, []):
        if o.track_id == tid:
            return o.court_xy
    return None


def first_three(rallies: Sequence[Rally]) -> Dict:
    """前三拍：发球、接发球、第三拍。统计常见组合，以及第三拍主动进攻时发球方的得分率。"""
    combos: Counter = Counter()
    third_attack = {"rallies": 0, "server_won": 0}
    third_other = {"rallies": 0, "server_won": 0}
    for r in rallies:
        if len(r.hits) < 3:
            continue
        combos[" → ".join(h.shot_type.value for h in r.hits[:3])] += 1
        bucket = third_attack if r.hits[2].shot_type.is_attacking else third_other
        bucket["rallies"] += 1
        bucket["server_won"] += int(r.winner_side == r.server_side)
    for b in (third_attack, third_other):
        b["server_win_rate"] = round(b["server_won"] / b["rallies"], 3) if b["rallies"] else None
    return {"top_combos": combos.most_common(8), "third_shot_attack": third_attack, "third_shot_other": third_other}


def mixed_roles(
    obs: Observations, meta: MatchMeta, rallies: Sequence[Rally], pairs: Dict[str, List[int]], cfg: DoublesConfig,
    court: CourtModel = DEFAULT_COURT,
) -> Dict:
    """混双分工：女前男后的比例，女选手被逼到后场击球、男选手被调到网前击球的比例。"""
    out = {}
    for side, pair in pairs.items():
        genders = {tid: (meta.players.get(tid).gender if meta.players.get(tid) else None) for tid in pair}
        female = [t for t, g in genders.items() if g == "F"]
        male = [t for t, g in genders.items() if g == "M"]
        if len(female) != 1 or len(male) != 1:
            continue
        f, m = female[0], male[0]
        fb_frames = female_front = 0
        for r in rallies:
            for fr in range(r.start_frame, r.end_frame + 1):
                pf, pm = _pos_at(obs, f, fr), _pos_at(obs, m, fr)
                if pf is None or pm is None:
                    continue
                if classify_formation(pf, pm, cfg.formation_min_gap, court) == FRONT_BACK:
                    fb_frames += 1
                    female_front += court.distance_to_net(pf) < court.distance_to_net(pm)
        hits = [h for r in rallies for h in r.hits if not h.shot_type.is_serve]
        fh = [h for h in hits if h.hitter_id == f]
        mh = [h for h in hits if h.hitter_id == m]
        out[side] = {
            "female_id": f,
            "male_id": m,
            "female_front_share": round(female_front / fb_frames, 3) if fb_frames else None,
            "female_back_court_hit_share": round(
                sum(court.distance_to_net(h.position) > cfg.back_court_dist for h in fh) / len(fh), 3
            ) if fh else None,
            "male_front_court_hit_share": round(
                sum(court.distance_to_net(h.position) < 2.2 for h in mh) / len(mh), 3
            ) if mh else None,
        }
    return out


def analyze_doubles(
    meta: MatchMeta, obs: Observations, rallies: Sequence[Rally], cfg: DoublesConfig = DoublesConfig(),
    court: CourtModel = DEFAULT_COURT,
) -> Dict:
    pairs = side_players(obs, meta)
    all_hits = [h for r in rallies for h in r.hits]
    players = {}
    for side, pair in pairs.items():
        for tid in pair:
            hits = [h for h in all_hits if h.hitter_id == tid]
            info = meta.players.get(tid)
            players[tid] = {
                "name": info.name if info else f"球员{tid}",
                "gender": info.gender if info else None,
                "side": side,
                "distance_m": round(common.distance_covered(obs, tid, rallies), 1),
                "heatmap": common.position_heatmap(obs, tid, rallies, court=court),
                "shots": common.shot_counts(hits),
                "landing_zones": common.landing_zones(hits, court),
                "attack_ratio": round(common.attack_ratio(hits), 3),
                "outcomes": common.point_outcomes(rallies, tid),
            }
    result = {
        "type": "doubles",
        "discipline": meta.discipline.value,
        "rally_stats": common.rally_length_stats(rallies, meta.fps),
        "points": common.points_by_side(rallies),
        "sides": {
            side: analyze_side(obs, rallies, pair, side, cfg, meta.fps, court)
            for side, pair in pairs.items()
            if len(pair) == 2
        },
        "first_three": first_three(rallies),
        "players": players,
    }
    if meta.discipline == Discipline.XD:
        result["mixed"] = mixed_roles(obs, meta, rallies, pairs, cfg, court)
    return result
