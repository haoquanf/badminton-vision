"""badminton_vision：羽毛球比赛视频 → 战术与技术分析 → 教学教材。

流程分三段（与项目白板一致）：

1. 共用识别流程：视频预处理与场地标定 → 感知层（球员/羽毛球/姿态）→ 事件层（击球、击球类型、回合结果）
2. 分析：单打（男单、女单）与双打（男双、女双、混双）两条线
3. 汇总：模式挖掘 → 教练审核 → 教材输出
"""

from .types import Discipline, Hit, MatchMeta, Observations, PlayerInfo, PlayerObs, Rally, ShotType, ShuttleObs

__all__ = [
    "Discipline",
    "Hit",
    "MatchMeta",
    "Observations",
    "PlayerInfo",
    "PlayerObs",
    "Rally",
    "ShotType",
    "ShuttleObs",
]

__version__ = "0.1.0"
