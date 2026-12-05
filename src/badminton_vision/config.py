"""可调参数。所有阈值集中在这里，便于按机位、分辨率和项目调整。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Union


@dataclass
class RallyConfig:
    max_gap_seconds: float = 1.5  # 羽毛球消失超过这个时长，视为回合结束
    min_rally_seconds: float = 1.0  # 短于这个时长的片段丢弃（误检）
    scene_cut_threshold: float = 0.5  # 镜头切换检测：相邻帧直方图相关系数低于该值视为切换


@dataclass
class HitConfig:
    smooth_window: int = 5  # 羽毛球轨迹平滑窗口（帧）
    min_hit_interval: float = 0.25  # 两次击球最短间隔（秒）
    min_travel: float = 0.8  # 方向反转前后至少移动的距离（米，场地坐标）
    min_travel_px: float = 40.0  # 同上，只有图像坐标时（像素）
    max_step: float = 2.0  # 相邻帧最大位移，超出视为误检（米）
    max_step_px: float = 150.0  # 同上（像素）
    max_hitter_distance: float = 2.5  # 击球时球员与球的最大距离（米），超出则认为不可靠


@dataclass
class ShotRuleConfig:
    front_zone: float = 2.2  # 距网小于该距离为前场（米）
    back_zone: float = 4.5  # 距网大于该距离为后场
    short_serve_max: float = 3.0  # 发球落点距网小于该值为发短球
    fast_flight: float = 0.75  # 飞行时间小于该值（秒）视为快速球（杀球/平抽）


@dataclass
class DoublesConfig:
    formation_min_gap: float = 1.0  # 两人前后/左右至少错开这个距离才判定阵型
    formation_min_seconds: float = 0.4  # 阵型持续至少这个时长才计为一次转换
    back_court_dist: float = 4.0  # 混双分析：距网超过该值视为后场


@dataclass
class Config:
    rally: RallyConfig = field(default_factory=RallyConfig)
    hit: HitConfig = field(default_factory=HitConfig)
    shot: ShotRuleConfig = field(default_factory=ShotRuleConfig)
    doubles: DoublesConfig = field(default_factory=DoublesConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        for f in fields(cls):
            if f.name in d:
                sub = getattr(cfg, f.name)
                for k, v in d[f.name].items():
                    if not hasattr(sub, k):
                        raise KeyError(f"未知配置项: {f.name}.{k}")
                    setattr(sub, k, v)
        return cfg

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
