"""按标签检索教学片段：把分析结果变成"所有杀球得分""所有中路失分"这样的片段索引。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Union

from ..types import Rally
from ..video.io import VideoReader, VideoWriter


@dataclass
class Clip:
    tag: str
    start_frame: int
    end_frame: int
    rally_index: int
    description: str = ""


def build_clip_index(rallies: Sequence[Rally], fps: float, pre: float = 1.0, post: float = 1.0) -> List[Clip]:
    """为每一拍和每个回合结果生成带标签的片段。"""
    clips: List[Clip] = []
    p, q = int(pre * fps), int(post * fps)
    for r in rallies:
        for i, h in enumerate(r.hits):
            clips.append(Clip(
                tag=f"shot:{h.shot_type.value}",
                start_frame=max(r.start_frame, h.frame - p),
                end_frame=min(r.end_frame, h.frame + q),
                rally_index=r.index,
                description=f"第{r.index + 1}分第{i + 1}拍，{h.hitter_id}号{h.shot_type.label_zh}",
            ))
        if r.hits and r.end_reason in ("winner", "out", "net"):
            last = r.hits[-1]
            clips.append(Clip(
                tag=f"end:{r.end_reason}:{last.shot_type.value}",
                start_frame=max(r.start_frame, last.frame - 2 * p),
                end_frame=r.end_frame,
                rally_index=r.index,
                description=f"第{r.index + 1}分，{last.hitter_id}号{last.shot_type.label_zh}"
                            + {"winner": "得分", "out": "出界", "net": "下网"}[r.end_reason],
            ))
        if len(r.hits) >= 10:
            clips.append(Clip("rally:long", r.start_frame, r.end_frame, r.index, f"第{r.index + 1}分，{len(r.hits)}拍多拍相持"))
    return clips


def find(clips: Sequence[Clip], prefix: str) -> List[Clip]:
    return [c for c in clips if c.tag.startswith(prefix)]


def save_index(clips: Sequence[Clip], path: Union[str, Path]) -> None:
    Path(path).write_text(json.dumps([asdict(c) for c in clips], ensure_ascii=False, indent=2), encoding="utf-8")


def export_clips(video_path: Union[str, Path], clips: Sequence[Clip], out_dir: Union[str, Path]) -> List[str]:
    """把片段从原视频里剪出来，每个标签一个子文件夹。"""
    out_dir = Path(out_dir)
    paths = []
    with VideoReader(video_path) as reader:
        for k, c in enumerate(clips):
            sub = out_dir / c.tag.replace(":", "_")
            path = sub / f"rally{c.rally_index + 1:03d}_{k:04d}.mp4"
            with VideoWriter(path, reader.fps, (reader.width, reader.height)) as w:
                for _, frame in reader.frames(c.start_frame, c.end_frame + 1):
                    w.write(frame)
            paths.append(str(path))
    return paths


def summary(clips: Sequence[Clip]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in clips:
        out[c.tag] = out.get(c.tag, 0) + 1
    return dict(sorted(out.items()))
