# 数据格式

## 场地坐标

单位：米。x 轴沿球场宽度方向（0 ~ 6.10），y 轴沿长度方向（0 ~ 13.40）。
y < 6.70 为近端（`near`，靠近机位），y > 6.70 为远端（`far`），球网在 y = 6.70。

## observations.json（感知层输出）

事件层和分析层只依赖这个文件。深度模型可以在任何地方运行，只要按这个格式导出即可。

```json
{
  "num_frames": 5400,
  "players": [
    {"frame": 0, "track_id": 1, "court_xy": [3.05, 2.1],
     "bbox": [812, 640, 900, 905],
     "keypoints": [[850, 660, 0.93], "… 共 17 个 COCO 关键点 (x, y, score)"]}
  ],
  "shuttle": [
    {"frame": 0, "visible": true, "image_xy": [960, 420], "court_xy": null, "height": null}
  ]
}
```

- `players.court_xy`：检测框底边中点（脚下）经标定映射到场地坐标。
- `players.bbox`、`players.keypoints`：可选。没有 `keypoints` 时不做技术动作分析。
- `shuttle.image_xy`：单机位时只需要这个。
- `shuttle.court_xy`、`shuttle.height`：多机位重建 3D 轨迹时填写，击球检测会明显更准。

## players.json（球员信息）

```json
{
  "1": {"name": "张三", "gender": "M", "side": "near"},
  "2": {"name": "李四", "gender": "F", "side": "near"}
}
```

编号与 `observations.json` 中的 `track_id` 对应。`side` 为开局所在半场。

## review.json（待教练审核）

```json
[
  {"id": "R007", "category": "站位轮转",
   "finding": "近端组合前后站位（进攻）占 46%，左右站位（防守）占 54%，平均每回合轮转 2.0 次。",
   "evidence": {"side": "near", "front_back_share": 0.46},
   "status": "待审核", "coach_note": ""}
]
```

教练把 `status` 改为 `确认`、`修改` 或 `否决`，在 `coach_note` 中写明理由。只有确认过的结论才编入正式教材。

## clips.json（教学片段索引）

```json
[{"tag": "end:winner:smash", "start_frame": 1520, "end_frame": 1610, "rally_index": 6,
  "description": "第7分，3号杀球得分"}]
```

标签前缀：`shot:<击球类型>`、`end:<winner|out|net>:<最后一拍类型>`、`rally:long`（10 拍以上）。
