import logging

# 启用日志，显示处理进度
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

from demo_parser import TrajectoryProcessor, Config

# 配置
config = Config.from_file("config.yaml")

# 处理轨迹（自动包含子任务分割）
processor = TrajectoryProcessor(config)
trajectory = processor.process_recording(
    recording_path="./example",
    instruction="在企业微信上预定一个2小时的会议"
)

# 访问结果
print(f"\n总步骤数: {len(trajectory.traj)}")
print(f"子任务数: {len(trajectory.subtasks)}")

for subtask in trajectory.subtasks:
    print(f"\n[Subtask {subtask.subtask_id}] {subtask.sub_instruction}")
    print(f"  意图: {subtask.intent_summary}")
    print(f"  步骤: {subtask.step_range}")
    for step in subtask.steps:
        print(f"    - Step {step.step_id}: {step.value.planner_layer.intent}")

# 保存
trajectory.save("trajectory_with_subtasks.json")
