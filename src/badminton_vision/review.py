"""把自动分析的结果整理成"待教练审核"的结论清单。

机器能回答"发生了什么"（位置、频率、顺序），"好不好、为什么"要由教练判断。
每条结论都附上证据（回合、帧号），状态默认是"待审核"；教练在 review.json 里改成
"确认"/"修改"/"否决"并写备注，只有确认过的结论才编入教材。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

from .types import SHOT_LABELS_ZH, ShotType

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import MatchResult

PENDING = "待审核"


def _shot_zh(v: str) -> str:
    try:
        return SHOT_LABELS_ZH[ShotType(v)]
    except ValueError:
        return v


def _seq_zh(seq: str) -> str:
    return " → ".join(_shot_zh(s.strip()) for s in seq.split("→"))


def build_review(result: "MatchResult") -> List[Dict]:
    items: List[Dict] = []

    def add(category: str, finding: str, evidence: Dict) -> None:
        items.append({
            "id": f"R{len(items) + 1:03d}",
            "category": category,
            "finding": finding,
            "evidence": evidence,
            "status": PENDING,
            "coach_note": "",
        })

    a = result.analysis
    rs = a.get("rally_stats", {})
    if rs:
        add("节奏", f"共 {rs['rallies']} 个回合，平均每回合 {rs['mean_shots']:.1f} 拍，10 拍以上多拍相持占 {rs['long_rally_share']:.0%}。",
            {"rally_stats": rs})

    for tid, p in a.get("players", {}).items():
        name = p.get("name", tid)
        shots = {k: v for k, v in p.get("shots", {}).items() if not k.startswith("serve")}
        total = sum(shots.values())
        if total:
            top = max(shots, key=shots.get)
            add("击球分布", f"{name} 回合中最常用的是{_shot_zh(top)}（{shots[top]}/{total}），进攻性击球占 {p['attack_ratio']:.0%}。",
                {"player": tid, "shots": p["shots"]})
        zones = p.get("landing_zones", {})
        zt = sum(zones.values())
        if zt >= 8:
            z = max(zones, key=zones.get)
            share = zones[z] / zt
            if share >= 0.3:
                d, l = z.split("_")
                dz = {"front": "前场", "mid": "中场", "back": "后场"}[d]
                lz = {"left": "左侧", "center": "中路", "right": "右侧"}[l]
                add("线路", f"{name} 的落点集中在对方{dz}{lz}（{share:.0%}），线路可能偏单一，需结合录像判断是战术选择还是习惯。",
                    {"player": tid, "landing_zones": zones})
        r = p.get("readiness_m")
        if r is not None and r == r and r > 1.6:
            add("步法", f"{name} 在对手击球瞬间平均离中心位置 {r:.1f} 米，回中可能不够及时。", {"player": tid, "readiness_m": r})
        oc = p.get("outcomes", {})
        errs = oc.get("out_errors", 0) + oc.get("net_errors", 0)
        if errs >= 3 and errs > oc.get("winners", 0):
            add("失误", f"{name} 主动失误 {errs} 次（出界 {oc.get('out_errors', 0)}、下网 {oc.get('net_errors', 0)}），多于主动得分 {oc.get('winners', 0)} 次。",
                {"player": tid, "outcomes": oc})

    for side, s in a.get("sides", {}).items():
        side_zh = "近端" if side == "near" else "远端"
        add("站位轮转", f"{side_zh}组合前后站位（进攻）占 {s['front_back_share']:.0%}，左右站位（防守）占 {s['side_by_side_share']:.0%}，平均每回合轮转 {s['transitions_per_rally']} 次。",
            {"side": side, **{k: s[k] for k in ('front_back_share', 'side_by_side_share', 'transitions')}})
        if s["to_defense_triggers"]:
            k = max(s["to_defense_triggers"], key=s["to_defense_triggers"].get)
            add("站位轮转", f"{side_zh}组合由进攻转为防守，最常发生在一拍{_shot_zh(k)}之后。",
                {"side": side, "to_defense_triggers": s["to_defense_triggers"]})
        mid = s.get("middle", {})
        if mid.get("lost", 0) >= 1:
            add("搭档配合", f"{side_zh}组合左右站位时有 {mid['lost']} 分丢在两人中间，需确认中路球的归属。", {"side": side, "middle": mid})

    ft = a.get("first_three")
    if ft:
        t3, t0 = ft["third_shot_attack"], ft["third_shot_other"]
        if t3["rallies"] and t0["rallies"]:
            add("前三拍", f"第三拍主动进攻时发球方得分率 {t3['server_win_rate']:.0%}（{t3['rallies']} 分），否则为 {t0['server_win_rate']:.0%}（{t0['rallies']} 分）。",
                {"first_three": ft})

    for side, m in a.get("mixed", {}).items():
        side_zh = "近端" if side == "near" else "远端"
        if m.get("female_front_share") is not None:
            add("混双分工", f"{side_zh}组合前后站位时女选手在前的比例为 {m['female_front_share']:.0%}；女选手在后场击球占其击球的 {m['female_back_court_hit_share'] or 0:.0%}。",
                {"side": side, **m})

    sp = result.patterns.get("scoring_patterns", [])
    if sp:
        seq, n = sp[0]
        add("得分套路", f"最常见的得分前最后三拍：{_seq_zh(seq)}（{n} 次）。", {"scoring_patterns": sp[:5]})

    for tid, t in result.technique.items():
        if t["analyzed"]:
            ok = t["proximal_to_distal"] / t["analyzed"]
            add("技术", f"{tid}号球员 {t['analyzed']} 次杀球/高远球中，发力链顺序（膝→躯干→肩→肘）正确的占 {ok:.0%}。",
                {"player": tid, **t})
    return items
