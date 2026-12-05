"""模拟比赛数据生成器。

用途：在没有真实视频和深度模型的情况下跑通整条流程、做单元测试和演示。
生成的是"感知层输出"（球员与羽毛球的逐帧位置）以及对应的真值（击球帧、击球者、击球类型、回合结果）。

模拟遵循基本的羽毛球规律：
- 击球类型决定落点深度和飞行时间（如杀球快且落在中场，高远球慢且落在后场）；
- 双打接到挑球/高远球时成前后站位（进攻），接到杀球/吊球/平抽时成左右站位（防守）；
- 混双前后站位时女选手在前、男选手在后。
数值是为了让流程可测而设的合理范围，不代表真实比赛统计。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .court.calibration import CourtCalibration
from .court.model import CENTER_X, DEFAULT_COURT, SIDE_ALLEY
from .types import (
    Discipline, MatchMeta, Observations, PlayerInfo, PlayerObs, ShotType, ShuttleObs, other_side,
)

NET = DEFAULT_COURT.net_y

# 各类击球：(目标距网范围, 飞行时间范围, 击球高度范围)
SHOT_SPEC = {
    ShotType.SERVE_SHORT: ((2.05, 2.6), (0.75, 0.95), (1.0, 1.1)),
    ShotType.SERVE_LONG: ((5.5, 6.3), (1.4, 1.8), (1.0, 1.1)),
    ShotType.NET: ((0.6, 1.8), (0.8, 1.1), (0.8, 1.4)),
    ShotType.PUSH: ((3.0, 4.2), (0.55, 0.7), (1.3, 1.7)),
    ShotType.LIFT: ((5.2, 6.3), (1.2, 1.6), (0.6, 1.2)),
    ShotType.CLEAR: ((5.2, 6.3), (1.3, 1.8), (2.4, 2.8)),
    ShotType.DROP: ((0.8, 2.2), (0.9, 1.2), (2.4, 2.8)),
    ShotType.SMASH: ((2.9, 4.3), (0.35, 0.6), (2.5, 2.9)),
    ShotType.DRIVE: ((2.9, 4.3), (0.4, 0.65), (1.3, 1.7)),
}

# 默认的合成机位：1920x1080 画面，场地四角对应的像素位置
SYNTHETIC_CORNERS = [(330.0, 1000.0), (1590.0, 1000.0), (1230.0, 310.0), (690.0, 310.0)]


@dataclass
class TruthHit:
    frame: int
    hitter_id: int
    shot_type: ShotType


@dataclass
class TruthRally:
    start_frame: int
    end_frame: int
    hits: List[TruthHit] = field(default_factory=list)
    winner_side: str = ""
    end_reason: str = ""
    landing: Tuple[float, float] = (0.0, 0.0)


@dataclass
class SyntheticMatch:
    meta: MatchMeta
    observations: Observations
    truth: List[TruthRally]
    calibration: CourtCalibration


def synthetic_calibration() -> CourtCalibration:
    return CourtCalibration.from_corners(SYNTHETIC_CORNERS)


def _y_at(side: str, dist: float) -> float:
    return NET - dist if side == "near" else NET + dist


def _dist(p: Tuple[float, float]) -> float:
    return abs(p[1] - NET)


class _Generator:
    def __init__(self, discipline: Discipline, fps: float, seed: int):
        self.d = discipline
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.calib = synthetic_calibration()
        if discipline.is_doubles:
            self.ids = {"near": [1, 2], "far": [3, 4]}
        else:
            self.ids = {"near": [1], "far": [2]}
        self.gender: Dict[int, str] = {}
        for side in ("near", "far"):
            for k, pid in enumerate(self.ids[side]):
                if discipline in (Discipline.MS, Discipline.MD):
                    self.gender[pid] = "M"
                elif discipline in (Discipline.WS, Discipline.WD):
                    self.gender[pid] = "F"
                else:
                    self.gender[pid] = "M" if k == 0 else "F"
        x_lo = 0.3 if discipline.is_doubles else SIDE_ALLEY + 0.3
        self.x_range = (x_lo, DEFAULT_COURT.width - x_lo)
        self.keys: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {p: [] for s in self.ids.values() for p in s}
        self.shuttle_pts: Dict[int, Tuple[Tuple[float, float], float]] = {}  # frame -> (xy, 高度)

    # ---------- 选择击球 ----------
    def choose_shot(self, first: bool, hit_pos: Tuple[float, float]) -> ShotType:
        r = self.rng.random()
        if first:
            if self.d.is_doubles:
                return ShotType.SERVE_SHORT if r < 0.85 else ShotType.SERVE_LONG
            return ShotType.SERVE_LONG if r < 0.7 else ShotType.SERVE_SHORT
        d = _dist(hit_pos)
        if d < 2.2:
            opts, p = [ShotType.NET, ShotType.PUSH, ShotType.LIFT], [0.35, 0.3, 0.35]
        elif d > 4.5:
            opts, p = [ShotType.CLEAR, ShotType.DROP, ShotType.SMASH], [0.3, 0.3, 0.4]
        elif d <= 4.0:
            opts, p = [ShotType.DRIVE, ShotType.DROP, ShotType.CLEAR], [0.45, 0.3, 0.25]
        else:
            opts, p = [ShotType.SMASH, ShotType.DROP, ShotType.CLEAR], [0.4, 0.3, 0.3]
        return ShotType(self.rng.choice([o.value for o in opts], p=p))

    def target_for(self, shot: ShotType, hitter_side: str) -> Tuple[Tuple[float, float], float, float]:
        (d0, d1), (t0, t1), _ = SHOT_SPEC[shot]
        dist = self.rng.uniform(d0, d1)
        x = self.rng.uniform(*self.x_range)
        tgt = (x, _y_at(other_side(hitter_side), dist))
        return tgt, self.rng.uniform(t0, t1), dist

    def hit_height(self, shot: ShotType) -> float:
        return float(self.rng.uniform(*SHOT_SPEC[shot][2]))

    # ---------- 双打站位 ----------
    def doubles_positions(
        self, side: str, hitter_pos: Tuple[float, float], received: ShotType, last: Dict[int, Tuple[float, float]]
    ) -> Tuple[int, Dict[int, Tuple[float, float]]]:
        """返回 (击球者 id, 本方两人的位置)。"""
        a, b = self.ids[side]
        d_hit = _dist(hitter_pos)
        if received in (ShotType.SMASH, ShotType.DROP, ShotType.DRIVE):
            formation = "side"
        else:
            formation = "front_back"
        if formation == "front_back":
            partner_d = 1.8 if d_hit > 3.3 else 4.8
            partner_pos = (CENTER_X + self.rng.uniform(-0.4, 0.4), _y_at(side, partner_d))
            hitter_front = d_hit <= 3.3
            if self.d == Discipline.XD:
                female = a if self.gender[a] == "F" else b
                male = b if female == a else a
                hitter = female if hitter_front else male
            else:
                # 谁离击球点近谁打
                hitter = min((a, b), key=lambda p: np.hypot(*(np.subtract(last[p], hitter_pos))))
        else:
            px = DEFAULT_COURT.width - hitter_pos[0]
            if abs(px - hitter_pos[0]) < 1.8:
                px = hitter_pos[0] + (1.8 if hitter_pos[0] < CENTER_X else -1.8)
            partner_pos = (float(np.clip(px, 0.4, DEFAULT_COURT.width - 0.4)), _y_at(side, max(2.5, d_hit)))
            hitter = min((a, b), key=lambda p: abs(last[p][0] - hitter_pos[0]))
        partner = b if hitter == a else a
        return hitter, {hitter: hitter_pos, partner: partner_pos}

    # ---------- 生成一个回合 ----------
    def rally(self, start: int, server_side: str, last_pos: Dict[int, Tuple[float, float]]) -> Tuple[TruthRally, int]:
        rng = self.rng
        fps = self.fps
        truth = TruthRally(start_frame=start, end_frame=start)
        n_shots = int(rng.integers(3, 15))
        # 发球前持球 0.5 秒
        serve_x = CENTER_X + rng.choice([-0.9, 0.9])
        serve_d = 2.4 if self.d.is_doubles else 3.0
        hitter_pos = (float(serve_x), _y_at(server_side, serve_d))
        server = self.ids[server_side][0]
        positions = dict(last_pos)
        positions[server] = hitter_pos
        if self.d.is_doubles:
            partner = self.ids[server_side][1]
            positions[partner] = (CENTER_X, _y_at(server_side, 4.6))
            recv = self.ids[other_side(server_side)]
            positions[recv[0]] = (float(DEFAULT_COURT.width - serve_x), _y_at(other_side(server_side), 2.4))
            positions[recv[1]] = (CENTER_X, _y_at(other_side(server_side), 4.6))
        else:
            recv = self.ids[other_side(server_side)][0]
            positions[recv] = (float(DEFAULT_COURT.width - serve_x), _y_at(other_side(server_side), 3.0))
        for pid, p in positions.items():
            self.keys[pid].append((start, p))
        hold = int(0.5 * fps)
        for f in range(start, start + hold):
            self.shuttle_pts[f] = (hitter_pos, 1.05)
        f = start + hold
        side = server_side
        hitter = server
        received: Optional[ShotType] = None
        h_height = 1.05
        for i in range(n_shots):
            shot = self.choose_shot(i == 0, hitter_pos)
            if i > 0:
                h_height = self.hit_height(shot)
            target, flight, _ = self.target_for(shot, side)
            last_shot = i == n_shots - 1
            truth.hits.append(TruthHit(frame=f, hitter_id=hitter, shot_type=shot))
            n = max(2, int(round(flight * fps)))
            if last_shot:
                # 结束方式：得分 / 出界 / 下网
                r = rng.random()
                if r < 0.6:
                    land, reason = target, "winner"
                    truth.winner_side = side
                elif r < 0.85:
                    over = rng.uniform(0.25, 0.6)
                    if rng.random() < 0.5:
                        back = DEFAULT_COURT.length + over if other_side(side) == "far" else -over
                        land = (target[0], back)
                    else:
                        lo, hi = (0.0, DEFAULT_COURT.width) if self.d.is_doubles else (SIDE_ALLEY, DEFAULT_COURT.width - SIDE_ALLEY)
                        land = (lo - over if target[0] < CENTER_X else hi + over, target[1])
                    reason = "out"
                    truth.winner_side = other_side(side)
                else:
                    land = (target[0], _y_at(side, rng.uniform(0.2, 0.7)))
                    n = max(2, int(round(0.4 * fps)))
                    reason = "net"
                    truth.winner_side = other_side(side)
                truth.end_reason = reason
                truth.landing = (float(land[0]), float(land[1]))
                self._fly(f, n, hitter_pos, land, h_height, 0.0, shot)
                f_land = f + n
                for k in range(int(0.6 * fps)):  # 球落地后静止一段时间
                    self.shuttle_pts[f_land + k] = (land, 0.0)
                end = f_land + int(0.6 * fps) - 1
                truth.end_frame = end
                # 双方回位
                for pid, p in positions.items():
                    self.keys[pid].append((end, p))
                return truth, end
            # 下一拍的击球者与站位
            recv_side = other_side(side)
            if self.d.is_doubles:
                nxt, new_pos = self.doubles_positions(recv_side, target, shot, positions)
                positions.update(new_pos)
                for pid, p in new_pos.items():
                    self.keys[pid].append((f + n, p))
            else:
                nxt = self.ids[recv_side][0]
                positions[nxt] = target
                self.keys[nxt].append((f + n, target))
                # 击球者击球后回中
                base = DEFAULT_COURT.base_position(side)
                mid = (0.4 * np.asarray(hitter_pos) + 0.6 * np.asarray(base)).tolist()
                self.keys[hitter].append((f + n // 2 + 1, (mid[0], mid[1])))
            # 预先确定下一拍的击球高度，使轨迹连续
            nshot_guess = self.choose_shot(False, target) if i + 1 < n_shots else ShotType.CLEAR
            next_height = self.hit_height(nshot_guess)
            self._fly(f, n, hitter_pos, target, h_height, next_height, shot)
            h_height = next_height
            f += n
            side, hitter, hitter_pos, received = recv_side, nxt, target, shot
        raise RuntimeError("unreachable")

    def _fly(self, f0: int, n: int, a, b, h0: float, h1: float, shot: ShotType) -> None:
        apex = {ShotType.CLEAR: 6.0, ShotType.LIFT: 5.5, ShotType.SERVE_LONG: 5.5}.get(shot, max(h0, h1) + 0.5)
        for k in range(n):
            t = k / n
            xy = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            h = (1 - t) * h0 + t * h1 + 4 * t * (1 - t) * (apex - max(h0, h1))
            self.shuttle_pts[f0 + k] = (xy, float(max(h, 0.0)))

    # ---------- 组装 ----------
    def player_pos(self, pid: int, frame: int) -> Tuple[float, float]:
        keys = self.keys[pid]
        if frame <= keys[0][0]:
            return keys[0][1]
        for (fa, pa), (fb, pb) in zip(keys[:-1], keys[1:]):
            if fa <= frame <= fb:
                t = 0.0 if fb == fa else (frame - fa) / (fb - fa)
                return (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
        return keys[-1][1]


def generate_match(
    discipline: Discipline = Discipline.MS, n_rallies: int = 12, fps: float = 30.0, seed: int = 0,
    shuttle_noise: float = 0.02, drop_rate: float = 0.03, player_noise: float = 0.03,
) -> SyntheticMatch:
    g = _Generator(discipline, fps, seed)
    rng = g.rng
    truth: List[TruthRally] = []
    last_pos: Dict[int, Tuple[float, float]] = {}
    for side in ("near", "far"):
        for pid in g.ids[side]:
            last_pos[pid] = DEFAULT_COURT.base_position(side)
    frame = int(fps)  # 开头空 1 秒
    server = "near"
    for _ in range(n_rallies):
        for pid in g.keys:
            g.keys[pid] = [k for k in g.keys[pid] if k[0] < frame]
        t, end = g.rally(frame, server, last_pos)
        truth.append(t)
        for pid in g.keys:
            last_pos[pid] = g.keys[pid][-1][1] if g.keys[pid] else last_pos[pid]
        server = t.winner_side  # 赢球方发球
        frame = end + int(3 * fps)  # 回合之间 3 秒（羽毛球不在画面里）
    num_frames = frame

    # 球员观测：每帧都有，加一点噪声；为每个球员生成图像中的检测框
    calib = g.calib
    players: Dict[int, List[PlayerObs]] = {}
    all_keys = {pid: sorted(k) for pid, k in g.keys.items()}
    for pid in all_keys:
        g.keys[pid] = all_keys[pid]
    for f in range(num_frames):
        obs = []
        for pid in all_keys:
            x, y = g.player_pos(pid, f)
            x += rng.normal(0, player_noise)
            y += rng.normal(0, player_noise)
            fx, fy = calib.court_to_image((x, y))
            scale = 0.5 + 0.5 * (fy - 310) / (1000 - 310)
            h = 260 * scale
            bbox = (float(fx - 0.2 * h), float(fy - h), float(fx + 0.2 * h), float(fy))
            obs.append(PlayerObs(frame=f, track_id=pid, court_xy=(float(x), float(y)), bbox=bbox))
        players[f] = obs

    shuttle: List[ShuttleObs] = []
    for f in range(num_frames):
        if f in g.shuttle_pts and rng.random() > drop_rate:
            (x, y), h = g.shuttle_pts[f]
            x += rng.normal(0, shuttle_noise)
            y += rng.normal(0, shuttle_noise)
            ix, iy = calib.court_to_image((x, y))
            iy -= h * 45.0  # 高度在图像上表现为向上偏移（粗略）
            shuttle.append(ShuttleObs(frame=f, visible=True, image_xy=(float(ix), float(iy)), court_xy=(float(x), float(y)), height=h))
        else:
            shuttle.append(ShuttleObs(frame=f, visible=False))

    meta = MatchMeta(
        discipline=discipline,
        fps=fps,
        title=f"模拟比赛（{discipline.label_zh}）",
        players={
            pid: PlayerInfo(pid, name=f"{'近端' if pid in g.ids['near'] else '远端'}{pid}号", gender=g.gender[pid],
                            side="near" if pid in g.ids["near"] else "far")
            for pid in all_keys
        },
    )
    return SyntheticMatch(meta, Observations(players, shuttle, num_frames), truth, calib)


def synthetic_swing(
    n: int = 40, fps: float = 30.0, elbow_lag: int = 0, knee_bend: float = 1.0, noise: float = 0.0, seed: int = 0,
) -> List[List[Tuple[float, float, float]]]:
    """生成一个简化的杀球挥拍动作（COCO-17 关键点，图像坐标），用于技术分析的测试与演示。

    elbow_lag: 肘关节伸展相对标准动作推迟的帧数；取负数表示提前伸肘（模拟发力链顺序错误）
    knee_bend: 屈膝幅度系数（< 1 表示蹬地不充分）
    """
    rng = np.random.default_rng(seed)
    seq = []
    for k in range(n):
        t = k / (n - 1)
        hip_y, sh_y = 300.0, 200.0
        knee_ang = np.deg2rad(160 - 40 * knee_bend * np.exp(-((t - 0.3) / 0.12) ** 2))
        trunk = np.deg2rad(30 * np.tanh((t - 0.45) / 0.08))  # 转体
        te = t - elbow_lag / n
        elbow_ang = np.deg2rad(90 + 80 / (1 + np.exp(-(te - 0.6) / 0.04)))  # 肘由屈到伸
        shoulder_ang = np.deg2rad(150 * (1 / (1 + np.exp(-(t - 0.55) / 0.05))))
        cx = 200.0
        l_sh = (cx - 40 * np.cos(trunk), sh_y)
        r_sh = (cx + 40 * np.cos(trunk), sh_y)
        l_hip = (cx - 25, hip_y)
        r_hip = (cx + 25, hip_y)
        upper = 60.0
        r_el = (r_sh[0] + upper * np.sin(shoulder_ang), r_sh[1] + upper * np.cos(shoulder_ang))
        fore_dir = shoulder_ang + (np.pi - elbow_ang)
        r_wr = (r_el[0] + 55 * np.sin(fore_dir), r_el[1] + 55 * np.cos(fore_dir))
        l_el = (l_sh[0] - 30, l_sh[1] + 50)
        l_wr = (l_el[0] - 10, l_el[1] + 50)
        thigh, shin = 80.0, 80.0
        kneeflex = np.pi - knee_ang
        r_kn = (r_hip[0] + thigh * np.sin(kneeflex / 2), r_hip[1] + thigh * np.cos(kneeflex / 2))
        r_an = (r_kn[0] - shin * np.sin(kneeflex / 2), r_kn[1] + shin * np.cos(kneeflex / 2))
        l_kn = (l_hip[0] + thigh * np.sin(kneeflex / 2), l_hip[1] + thigh * np.cos(kneeflex / 2))
        l_an = (l_kn[0] - shin * np.sin(kneeflex / 2), l_kn[1] + shin * np.cos(kneeflex / 2))
        head = (cx, sh_y - 50)
        pts = [head, head, head, head, head, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hip, r_hip, l_kn, r_kn, l_an, r_an]
        seq.append([(float(x + rng.normal(0, noise)), float(y + rng.normal(0, noise)), 0.95) for x, y in pts])
    return seq
