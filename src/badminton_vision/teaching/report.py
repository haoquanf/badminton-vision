"""生成教材初稿（Markdown + 配图）。初稿里所有自动结论都标注"待审核"，由教练确认后再定稿。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

from ..analysis.doubles import formation_timeline, side_players
from ..config import DoublesConfig
from ..types import SHOT_LABELS_ZH, Observations, ShotType
from . import plots
from .clips import summary

if TYPE_CHECKING:  # pragma: no cover
    from ..pipeline import MatchResult

END_ZH = {"winner": "得分", "out": "出界", "net": "下网", "unknown": "未知"}


def _shot_zh(v: str) -> str:
    try:
        return SHOT_LABELS_ZH[ShotType(v)]
    except ValueError:
        return v


def _table(headers: List[str], rows: List[List]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(result: "MatchResult", obs: Observations, out_dir: Union[str, Path],
                 doubles_cfg: Optional[DoublesConfig] = None) -> Path:
    out = Path(out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta, a = result.meta, result.analysis
    md: List[str] = []
    title = meta.title or f"{meta.discipline.label_zh}比赛分析"
    md.append(f"# {title}\n")
    md.append("> 本文档由程序自动生成，是教材初稿。所有结论均为**待审核**状态，请教练在 `review.json` 中逐条确认、修改或否决后再定稿。\n")

    # ---- 概览
    rs = a.get("rally_stats", {})
    pts = a.get("points", {})
    md.append("## 一、比赛概览\n")
    md.append(_table(["项目", "回合数", "近端得分", "远端得分", "平均拍数", "最长回合", "平均时长（秒）", "10 拍以上占比"], [[
        meta.discipline.label_zh, rs.get("rallies", 0), pts.get("near", 0), pts.get("far", 0),
        f"{rs.get('mean_shots', 0):.1f}", rs.get("max_shots", 0), f"{rs.get('mean_seconds', 0):.1f}",
        f"{rs.get('long_rally_share', 0):.0%}",
    ]]))
    md.append("")
    p = plots.plot_rally_lengths(result.rallies, "回合拍数分布", fig_dir / "rally_lengths.png")
    md.append(f"![回合拍数分布](figures/{Path(p).name})\n")

    # ---- 球员
    md.append("## 二、球员技战术统计\n")
    rows = []
    for tid, pl in a.get("players", {}).items():
        shots = pl.get("shots", {})
        top = sorted(((k, v) for k, v in shots.items()), key=lambda x: -x[1])[:3]
        oc = pl.get("outcomes", {})
        rows.append([
            pl.get("name", tid), "近端" if pl.get("side") == "near" else "远端", f"{pl.get('distance_m', 0):.0f}",
            "、".join(f"{_shot_zh(k)} {v}" for k, v in top), f"{pl.get('attack_ratio', 0):.0%}",
            oc.get("winners", 0), oc.get("out_errors", 0) + oc.get("net_errors", 0),
        ])
    md.append(_table(["球员", "半场", "跑动（米）", "最常用击球", "进攻占比", "主动得分", "主动失误"], rows))
    md.append("")
    for tid, pl in a.get("players", {}).items():
        name = pl.get("name", tid)
        md.append(f"### {name}\n")
        h = plots.plot_heatmap(pl["heatmap"], f"{name} 跑动热区", fig_dir / f"heatmap_{tid}.png")
        l = plots.plot_landings(result.rallies, int(tid), f"{name} 击球线路", fig_dir / f"landings_{tid}.png")
        z = plots.plot_zone_grid(pl["landing_zones"], f"{name} 落点九宫格", fig_dir / f"zones_{tid}.png")
        md.append(f"![跑动热区](figures/{Path(h).name}) ![击球线路](figures/{Path(l).name}) ![落点](figures/{Path(z).name})\n")
        if "readiness_m" in pl:
            md.append(f"- 回中：对手击球瞬间平均离中心位置 **{pl['readiness_m']} 米**")
        if "straight_cross" in pl:
            sc = pl["straight_cross"]
            md.append(f"- 直线 / 对角：{sc['straight']} / {sc['cross']}")
        md.append("")

    # ---- 双打
    if a.get("type") == "doubles":
        md.append("## 三、双打站位与配合\n")
        rows = []
        for side, s in a.get("sides", {}).items():
            mid = s.get("middle", {})
            rows.append(["近端" if side == "near" else "远端", f"{s['front_back_share']:.0%}", f"{s['side_by_side_share']:.0%}",
                         s["transitions_per_rally"], s.get("mean_partner_distance_m"), mid.get("total", 0), mid.get("lost", 0)])
        md.append(_table(["组合", "前后站位", "左右站位", "每回合轮转", "两人平均间距（米）", "中路球", "中路失分"], rows))
        md.append("")
        if result.rallies:
            longest = max(result.rallies, key=lambda r: len(r.hits))
            pairs = side_players(obs, meta)
            cfg = doubles_cfg or DoublesConfig()
            tls = {("近端" if s == "near" else "远端"): formation_timeline(obs, longest, pair, cfg, meta.fps)
                   for s, pair in pairs.items() if len(pair) == 2}
            f = plots.plot_formation_timeline(tls, meta.fps, f"第 {longest.index + 1} 分（{len(longest.hits)} 拍）阵型变化",
                                              fig_dir / "formation_timeline.png")
            md.append(f"![阵型时间线](figures/{Path(f).name})\n")
        ft = a.get("first_three", {})
        if ft.get("top_combos"):
            md.append("**前三拍常见组合**\n")
            md.append(_table(["发球 → 接发 → 第三拍", "次数"],
                             [[" → ".join(_shot_zh(x.strip()) for x in c.split("→")), n] for c, n in ft["top_combos"]]))
            md.append("")
        if a.get("mixed"):
            md.append("**混双分工**\n")
            md.append(_table(["组合", "前后站位时女前比例", "女选手后场击球占比", "男选手网前击球占比"], [
                ["近端" if s == "near" else "远端", _pct(m.get("female_front_share")), _pct(m.get("female_back_court_hit_share")),
                 _pct(m.get("male_front_court_hit_share"))] for s, m in a["mixed"].items()
            ]))
            md.append("")

    # ---- 模式
    md.append("## 四、得分与失误模式\n")
    sp = result.patterns.get("scoring_patterns", [])
    if sp:
        md.append(_table(["得分前最后三拍", "次数"], [[" → ".join(_shot_zh(x.strip()) for x in s.split("→")), n] for s, n in sp]))
        md.append("")
    ep = result.patterns.get("error_patterns", [])
    if ep:
        md.append(_table(["失误（最后一拍：方式）", "次数"],
                         [[f"{_shot_zh(e.split(':')[0])}：{END_ZH.get(e.split(':')[1], e)}", n] for e, n in ep]))
        md.append("")

    # ---- 技术
    if result.technique:
        md.append("## 五、技术动作（发力链）\n")
        md.append(_table(["球员", "分析次数", "顺序正确", "问题示例（回合/帧/实际顺序）"], [
            [tid, t["analyzed"], t["proximal_to_distal"],
             "；".join(f"第{e['rally'] + 1}分 帧{e['frame']} {'→'.join(e['order'])}" for e in t["examples"])]
            for tid, t in result.technique.items()
        ]))
        md.append("")

    # ---- 审核
    md.append("## 待教练审核的结论\n")
    md.append(_table(["编号", "类别", "结论", "状态"], [[i["id"], i["category"], i["finding"], i["status"]] for i in result.review]))
    md.append("")

    # ---- 片段
    md.append("## 教学片段索引\n")
    md.append("完整索引见 `clips.json`，可用 `badminton-vision export-clips` 从原视频中剪出。\n")
    md.append(_table(["标签", "片段数"], [[k, v] for k, v in summary(result.clips).items()]))
    md.append("")

    path = out / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"
