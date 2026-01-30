"""
子任务分割相关的 Prompt 模板

用于 LLM 分割策略，将扁平的步骤序列划分为逻辑子任务。
"""

SEGMENTATION_SYSTEM_PROMPT = """你是一个任务分析专家。你的职责是分析 GUI 操作轨迹，将其划分为逻辑上相关的子任务。

你会收到：
1. 总任务指令：用户想要完成的目标
2. 操作步骤详情：每个步骤包含屏幕状态描述(observation)和执行操作(action_description)

你需要输出一个 JSON 对象，包含划分好的子任务列表。"""


SEGMENTATION_USER_PROMPT_TEMPLATE = """## 总任务指令
{task_instruction}

## 操作步骤详情
每个步骤包含：屏幕状态描述(observation) 和 执行操作(action_description)

---
{steps_text}
---

## 分割规则
1. 每个子任务应该有明确的子目标
2. 子任务之间应该有逻辑上的边界（如页面跳转、功能切换）
3. 子任务的 sub_instruction 应该是可执行的自然语言指令
4. 相邻的重复或相似操作应归入同一子任务
5. 根据 observation 的变化判断是否进入新的子任务阶段

## subtask_complete_flag 字段说明
描述什么样的状态代表该子任务已完成，作为子任务级别的验证规则。
- 应具体描述可观察的界面状态变化
- 类似于 step 级别的 post_verification_rule

## 输出格式 (JSON)
请严格按照以下格式输出，不要包含任何其他内容：
```json
{{
  "subtasks": [
    {{
      "subtask_id": 0,
      "sub_instruction": "子任务指令（做什么）",
      "subtask_complete_flag": "完成条件（什么样的界面状态代表完成）",
      "intent_summary": "意图总结（为什么需要这个子任务）",
      "step_ids": [0, 1, 2],
      "confidence": 0.95
    }}
  ]
}}
```"""


def build_steps_text(steps_summaries: list[dict]) -> str:
    """
    构建步骤文本

    Args:
        steps_summaries: 步骤摘要列表，每个元素包含 step_id, observation, action_description

    Returns:
        格式化的步骤文本
    """
    lines = []
    for step in steps_summaries:
        lines.append(f"步骤 {step['step_id']}:")
        lines.append(f"  - 屏幕状态: {step['observation']}")
        lines.append(f"  - 执行操作: {step['action_description']}")
        lines.append("")
    return "\n".join(lines)


def build_segmentation_prompt(
    task_instruction: str,
    steps_summaries: list[dict]
) -> str:
    """
    构建分割 prompt

    Args:
        task_instruction: 总任务指令
        steps_summaries: 步骤摘要列表

    Returns:
        完整的用户 prompt
    """
    steps_text = build_steps_text(steps_summaries)
    return SEGMENTATION_USER_PROMPT_TEMPLATE.format(
        task_instruction=task_instruction,
        steps_text=steps_text
    )
