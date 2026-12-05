"""教材用图：俯视球场、跑动热区、落点分布、双打阵型时间线、回合长度分布。"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from ..court.model import DEFAULT_COURT, CourtModel  # noqa: E402
from ..types import Rally, ShotType  # noqa: E402

CJK_FONTS = [
    "Noto Sans CJK SC", "Noto Sans CJK TC", "Source Han Sans SC", "SimHei", "Microsoft YaHei",
    "PingFang SC", "Heiti SC", "WenQuanYi Micro Hei", "Arial Unicode MS",
]

SHOT_COLORS = {
    ShotType.SERVE_SHORT: "#7f7f7f", ShotType.SERVE_LONG: "#bcbd22", ShotType.CLEAR: "#1f77b4",
    ShotType.DROP: "#2ca02c", ShotType.SMASH: "#d62728", ShotType.DRIVE: "#ff7f0e",
    ShotType.NET: "#9467bd", ShotType.PUSH: "#8c564b", ShotType.LIFT: "#17becf", ShotType.UNKNOWN: "#cccccc",
}


def setup_chinese_font() -> Optional[str]:
    """选一个系统里有的中文字体，避免图里的中文显示成方块。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn("没有找到中文字体，图中的中文可能无法显示。可安装 Noto Sans CJK。")
    return None


setup_chinese_font()


def draw_court(ax, court: CourtModel = DEFAULT_COURT, color: str = "#2e7d32") -> None:
    """俯视球场。color 为空时不画底色（叠加在热力图上）。"""
    if color:
        ax.add_patch(plt.Rectangle((0, 0), court.width, court.length, color=color, alpha=0.15, zorder=0))
    for (x1, y1), (x2, y2) in court.lines():
        is_net = abs(y1 - court.net_y) < 1e-6 and abs(y2 - court.net_y) < 1e-6
        ax.plot([x1, x2], [y1, y2], color="black" if is_net else "#555555", lw=2.5 if is_net else 0.8, zorder=1)
    ax.set_xlim(-0.6, court.width + 0.6)
    ax.set_ylim(-0.6, court.length + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_heatmap(heatmap: List[List[int]], title: str, path: Union[str, Path], court: CourtModel = DEFAULT_COURT) -> str:
    fig, ax = plt.subplots(figsize=(3.6, 7))
    H = np.asarray(heatmap, float)
    if H.max() > 0:
        H = H / H.max()
    H = np.ma.masked_equal(H, 0)  # 没去过的格子留白
    ax.imshow(H, origin="lower", extent=(0, court.width, 0, court.length), cmap="magma_r", alpha=0.75, zorder=0)
    draw_court(ax, court, color="")
    ax.set_title(title, fontsize=11)
    return _save(fig, path)


def plot_landings(rallies: Sequence[Rally], hitter_id: int, title: str, path: Union[str, Path],
                  court: CourtModel = DEFAULT_COURT) -> str:
    """某球员每一拍的击球点 → 落点连线，颜色表示击球类型。"""
    fig, ax = plt.subplots(figsize=(4.2, 7.5))
    draw_court(ax, court)
    seen = set()
    for r in rallies:
        for h in r.hits:
            if h.hitter_id != hitter_id or h.target is None:
                continue
            c = SHOT_COLORS.get(h.shot_type, "#333333")
            ax.annotate("", xy=h.target, xytext=h.position,
                        arrowprops=dict(arrowstyle="->", color=c, lw=0.9, alpha=0.7), zorder=2)
            label = h.shot_type.label_zh if h.shot_type not in seen else None
            seen.add(h.shot_type)
            ax.scatter(*h.target, color=c, s=14, zorder=3, label=label)
    if seen:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    ax.set_title(title, fontsize=11)
    return _save(fig, path)


def plot_formation_timeline(timelines: Dict[str, List[str]], fps: float, title: str, path: Union[str, Path]) -> str:
    """双打阵型时间线：每一行是一方，红色 = 前后站位（进攻），蓝色 = 左右站位（防守）。"""
    colors = {"front_back": "#d62728", "side_by_side": "#1f77b4", "unclear": "#dddddd"}
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.5 * len(timelines)))
    for row, (name, tl) in enumerate(timelines.items()):
        start = 0
        for i in range(1, len(tl) + 1):
            if i == len(tl) or tl[i] != tl[start]:
                ax.barh(row, (i - start) / fps, left=start / fps, color=colors.get(tl[start], "#999"), height=0.6)
                start = i
    ax.set_yticks(range(len(timelines)))
    ax.set_yticklabels(list(timelines))
    ax.set_xlabel("秒")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ("front_back", "side_by_side")]
    ax.legend(handles, ["前后站位（进攻）", "左右站位（防守）"], loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=2, fontsize=8, frameon=False)
    ax.set_title(title, fontsize=11, loc="left")
    return _save(fig, path)


def plot_rally_lengths(rallies: Sequence[Rally], title: str, path: Union[str, Path]) -> str:
    fig, ax = plt.subplots(figsize=(6, 3))
    lens = [len(r.hits) for r in rallies]
    if lens:
        ax.hist(lens, bins=range(1, max(lens) + 2), color="#1f77b4", edgecolor="white", align="left")
    ax.set_xlabel("每回合拍数")
    ax.set_ylabel("回合数")
    ax.set_title(title, fontsize=11)
    return _save(fig, path)


def plot_zone_grid(zones: Dict[str, int], title: str, path: Union[str, Path]) -> str:
    """落点九宫格（对方半场，从击球者视角看：上方为后场）。"""
    depths = ["back", "mid", "front"]
    lats = ["left", "center", "right"]
    M = np.array([[zones.get(f"{d}_{l}", 0) for l in lats] for d in depths], float)
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(M, cmap="Oranges")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=12)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["左", "中", "右"])
    ax.set_yticks(range(3))
    ax.set_yticklabels(["后场", "中场", "前场"])
    ax.set_title(title, fontsize=11)
    return _save(fig, path)


def _save(fig, path: Union[str, Path]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)
