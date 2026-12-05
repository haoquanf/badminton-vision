# badminton-vision

从羽毛球比赛视频中提取战术与技术细节，生成教学教材初稿的计算机视觉与机器学习工具链。
覆盖五个项目：男单、女单、男双、女双、混双。

> 机器负责回答"发生了什么"（位置、击球、频率、顺序），"好不好、为什么"由教练判断。
> 所以本项目的输出是**教材初稿 + 待审核结论清单**，教练确认后才定稿。

## 整体流程

```mermaid
flowchart TD
    V[比赛视频] --> P[预处理与场地标定<br/>回合切分 · 镜头切换 · 单应性映射]
    P --> S[感知层<br/>球员检测与跟踪 · 羽毛球轨迹 · 骨骼关键点]
    S --> E[事件层<br/>击球时刻 · 击球者 · 击球类型 · 回合结果]
    E --> A1[单打分析：男单 · 女单<br/>步法 · 击球动作 · 线路与落点]
    E --> A2[双打分析：男双 · 女双 · 混双<br/>站位轮转 · 搭档配合 · 前三拍 · 混双分工]
    A1 --> M[模式挖掘与评估<br/>击球序列 · 得分套路 · 风格画像]
    A2 --> M
    M --> R[教练审核<br/>review.json]
    R --> T[教材产出<br/>报告 · 配图 · 战术板动画 · 片段库]
```

| 项目 | 分析重点 |
|---|---|
| 男单、女单 | 跑动距离与热区、回中能力、击球类型分布、落点九宫格（四方球）、直线/对角、进攻占比、失误类型；男女分开统计 |
| 男双、女双 | 前后站位（进攻）/左右站位（防守）占比、攻防转换次数与触发球、两人间距、中路球归属与中路失分、前三拍组合与第三拍抢攻得分率 |
| 混双 | 在双打基础上增加：前后站位时女前男后的比例、女选手被逼到后场击球的比例、男选手被调到网前击球的比例 |
| 技术动作 | 关节角度、杀球发力链顺序（膝 → 躯干 → 肩 → 肘）、与示范动作的 DTW 对齐比较、教学关键帧 |

## 安装

```bash
git clone https://github.com/haoquanf/badminton-vision.git
cd badminton-vision
pip install -e ".[dev]"          # 基础依赖：numpy、scipy、opencv、scikit-learn、matplotlib
pip install -e ".[deep]"         # 可选：YOLO 球员检测、RTMPose 姿态估计（需要 PyTorch / ONNX Runtime）
```

需要 Python 3.9 及以上。图中的中文需要系统里有中文字体（如 Noto Sans CJK）。

## 快速开始：用模拟数据跑通全流程

不需要视频和 GPU，几秒钟就能看到完整输出：

```bash
badminton-vision demo --discipline XD --rallies 20 --out outputs/demo_xd
```

输出目录：

| 文件 | 内容 |
|---|---|
| `report.md` | 教材初稿：比赛概览、球员统计、双打站位、得分与失误模式、待审核结论、片段索引 |
| `figures/` | 跑动热区、击球线路、落点九宫格、阵型时间线、回合拍数分布 |
| `review.json` | 待教练审核的结论清单，每条带证据和状态（待审核 / 确认 / 修改 / 否决） |
| `clips.json` | 按标签索引的教学片段（如 `shot:smash`、`end:winner:drop`、`rally:long`） |
| `result.json` | 全部回合、击球、分析数据 |
| `tactics_rally*.mp4` | 最长一分的俯视战术板动画 |

`--discipline` 可选 `MS`（男单）、`WS`（女单）、`MD`（男双）、`WD`（女双）、`XD`（混双）。

## 分析真实比赛视频

**1. 场地标定**（同一机位只需做一次）

```bash
# 先检测白线，生成一张标好线段的图，帮助读出四个角的像素坐标
badminton-vision calibrate match.mp4 --frame 300 --out calib.json
# 按 近左;近右;远右;远左 的顺序传入双打外角坐标
badminton-vision calibrate match.mp4 --frame 300 --corners "412,980;1508,980;1236,318;684,318" --out calib.json
```

打开生成的 `calib.check.jpg`，确认投影回去的场地线与画面里的白线对齐。

**2. 分析**

```bash
badminton-vision analyze match.mp4 --discipline MD --calibration calib.json \
    --detector yolo --players players.json --annotate --out outputs/md_final
```

- `--detector hog` 是 OpenCV 自带的行人检测，无需深度学习依赖，但精度有限；正式使用请用 `--detector yolo`。
- `--pose` 启用 RTMPose 骨骼关键点，才会输出发力链等技术分析。
- `--players` 指定球员姓名和性别（混双分工需要），格式见 `examples/players_xd.json`。
- `--annotate` 输出叠加了球员框、骨骼、羽毛球轨迹和俯视小地图的视频。

**3. 剪辑教学片段**

```bash
badminton-vision export-clips match.mp4 outputs/md_final/clips.json --tag end:winner:smash --out clips/smash_winners
```

**在 GPU 机器上跑模型，在本项目里做分析**：感知层的输出是一个简单的 JSON（格式见 `docs/data_format.md`）。
可以在别处用任意模型（如 TrackNet 跟踪羽毛球）生成，再用：

```bash
badminton-vision analyze-observations observations.json --discipline XD --calibration calib.json --out outputs/xd
```

## 用教练标注提升击球分类

默认的击球分类是基于位置、落点、飞行时间的规则（`RuleShotClassifier`）。有了教练标注后，可以训练随机森林替换：

```bash
badminton-vision train-shots labeled_hits.json --out shot_model.pkl
badminton-vision analyze match.mp4 ... --shot-model shot_model.pkl
```

标注规范见 `docs/labeling_guide.md`。

## 代码结构

```
src/badminton_vision/
├── types.py              数据结构：项目、击球类型、观测、击球、回合
├── config.py             所有可调阈值
├── video/                ① 视频读写、镜头切换检测、回合切分
├── court/                ① 场地几何（BWF 尺寸）、单应性标定、白线检测
├── perception/           ① 球员检测（HOG / YOLO）、羽毛球检测（背景差分 / 热力图模型）、姿态估计（RTMPose）、跟踪
├── events/               ① 轨迹清洗、击球检测与击球者识别、击球类型分类（规则 / 随机森林）、回合结果判定
├── analysis/
│   ├── singles.py        ② 单打：跑动、回中、击球分布、落点、直线对角
│   ├── doubles.py        ② 双打：阵型识别、攻防转换、中路球、前三拍、混双分工
│   ├── technique.py      ② 技术：关节角度、发力链、DTW 对比、关键帧
│   └── patterns.py       ③ 模式挖掘：转移矩阵、得分套路、失误模式、风格画像
├── review.py             ③ 生成待教练审核的结论
├── teaching/             ③ 报告、配图、战术板动画、视频叠加标注、片段索引与导出
├── pipeline.py           串起整条流程
├── synthetic.py          模拟比赛数据（测试与演示用）
└── cli.py                命令行
```

## 当前局限与下一步

- **羽毛球跟踪**：内置的背景差分检测只适合固定机位、背景干净的画面。转播视频请接入 TrackNet 类模型（`HeatmapShuttleDetector` 已留好接口）。
- **单机位的击球检测**：只有图像坐标时，羽毛球高度会干扰方向判断，击球检测和结果判定的准确率明显低于有场地坐标时（模拟数据上约六到七成的回合结果判对）。建议用多机位重建 3D 轨迹，或训练专门的击球检测模型。
- **击球类型**：规则分类在模拟数据上准确率约 95%，真实比赛会低得多，需要教练标注数据训练。杀球与平抽在没有击球高度时容易混淆。
- **双打遮挡**：两人交叉跑位时，内置的跟踪器可能换 ID，可替换为 ByteTrack / BoT-SORT + ReID。
- **技术分析**：2D 关键点得到的是投影角度，学员与示范动作需在相同机位拍摄，或使用 3D 姿态估计。
- **模拟数据**：`synthetic.py` 的数值只为让流程可测，不代表真实比赛的统计规律。

## 测试

```bash
pytest
```

测试用模拟比赛数据检查：回合切分、击球帧与击球者识别、击球分类准确率、回合结果、单打/双打/混双统计、发力链与 DTW、报告生成和命令行。
