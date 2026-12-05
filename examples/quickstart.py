"""用 Python API 跑一遍流程（模拟数据）。运行：python examples/quickstart.py"""

from badminton_vision.analysis import compare_to_reference, kinetic_chain
from badminton_vision.pipeline import Pipeline
from badminton_vision.synthetic import generate_match, synthetic_swing
from badminton_vision.teaching import render_tactics_board, write_report
from badminton_vision.types import Discipline

# 1. 感知层输出（这里用模拟数据；真实比赛用 Pipeline.perceive 从视频得到）
match = generate_match(Discipline.MD, n_rallies=15, seed=7)

# 2. 事件层 + 分析
result = Pipeline(match.meta, calibration=match.calibration).analyze(match.observations)
print(f"{len(result.rallies)} 个回合，{sum(len(r.hits) for r in result.rallies)} 拍")
for side, s in result.analysis["sides"].items():
    print(side, "前后站位", s["front_back_share"], "左右站位", s["side_by_side_share"], "轮转", s["transitions"])

# 3. 待审核结论与教材
for item in result.review[:5]:
    print(item["id"], item["category"], item["finding"])
result.save("outputs/quickstart")
write_report(result, match.observations, "outputs/quickstart")
render_tactics_board(match.observations, result.rallies[0], "outputs/quickstart/rally1.mp4", match.meta.fps)

# 4. 技术动作：学员杀球（提前伸肘、蹬地不足）对比示范动作
reference = synthetic_swing()
student = synthetic_swing(elbow_lag=-12, knee_bend=0.5, n=46)
print("示范发力链：", kinetic_chain(reference, 30)["observed_order"])
print("学员发力链：", kinetic_chain(student, 30)["observed_order"])
print("偏差最大的关节：", compare_to_reference(student, reference)["worst_joints"])
