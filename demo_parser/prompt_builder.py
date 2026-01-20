"""
Prompt 构建模块

负责构建发送给 Vision LLM 的 prompt。
"""

from typing import Protocol
from abc import abstractmethod

from .models import ActionEvent, RecordingMetadata, StepCaption


class PromptBuilder(Protocol):
    """Prompt 构建器协议"""

    @abstractmethod
    def build_system_prompt(self) -> str:
        """构建系统提示"""
        ...

    @abstractmethod
    def build_user_prompt(
        self,
        instruction: str,
        action: ActionEvent,
        metadata: RecordingMetadata,
        step_id: int,
        total_steps: int,
        previous_steps: list[StepCaption] | None = None,
    ) -> str:
        """构建用户提示"""
        ...


class DefaultPromptBuilder:
    """默认的 Prompt 构建器"""

#     SYSTEM_PROMPT = """You are a professional GUI operation annotation assistant. Your task is to analyze user screen operation screenshots and generate structured annotation data.

# You will receive:
# 1. action screenshot: The screen state when executing the action (first image)
#    - The image has red crosshairs, with the intersection marking the actual mouse click position
# 2. postaction screenshot: The screen state after the action is completed (second image)
# 3. Overall task instruction
# 4. Basic information about the current action (action type, step number, etc.)

# Please generate detailed annotations based on this information. Your output must be valid JSON format.

# Important notes:
# - The intersection of the red crosshairs is the actual click position, please accurately describe the click target based on this position
# - observation should describe in detail the visible content on the screen
# - planner_layer should explain the intent of this action in the overall task
# - executor_layer should accurately describe the specific operation performed, action_description should follow the format "In order to [goal], I need to [action]"
# - validation_layer should compare the changes between the two images to verify whether the action was successful"""


    SYSTEM_PROMPT = """You are a professional GUI operation annotation assistant. Your task is to analyze user screen operation screenshots and generate structured annotation data.

You will receive:
1. action screenshot: The screen state when executing the action (first image)
2. postaction screenshot: The screen state after the action is completed (second image)
3. Overall task instruction
4. Basic information about the current action (action type, step number, etc.)

Please generate detailed annotations based on this information. Your output must be valid JSON format.

Important notes:
- observation should describe in detail the visible content on the screen
- planner_layer should explain the intent of this action in the overall task
- executor_layer should accurately describe the specific operation performed, action_description should follow the format "In order to [goal], I need to [action]"
- validation_layer should compare the changes between the two images to verify whether the action was successful"""


    USER_PROMPT_TEMPLATE = """## Task Instruction
{instruction}

## Current Step Information
- Step Number: {step_id} / {total_steps} (starting from 0)
- Action Type: {action_type}
- Action Description: {action_description}
- Screen Resolution: {screen_width} x {screen_height}

{context_info}

Please analyze the two provided screenshots and generate annotations:
- First image: Screen state when executing the action 
- Second image: Screen state after the action is completed

Please output strictly in the following JSON format (do not add any extra explanatory text):

{{
  "observation": "Describe the current screen state, including visible UI elements, windows, buttons, text, etc.",

  "planner_layer": {{
    "intent": "What is the direct purpose of this action",
    "thought": "Why perform this action and how it advances the overall task",
    "expectation": "What changes are expected after executing this action"
  }},

  "executor_layer": {{
    "action_type": "{action_type_cap}",
    "action_description": "In order to [describe the goal of this action], I need to [describe the specific action on the target element]"
  }},

  "validation_layer": {{
    "pre_wait": 0.5,
    "post_verification_rule": "Rule description for verifying action success",
    "reflection": "Compare the two screenshots and describe the actual changes after action execution",
    "step_correctness": {{
      "is_correct": true,
      "is_redundant": false
    }}
  }}
}}"""

    def build_system_prompt(self) -> str:
        """构建系统提示"""
        return self.SYSTEM_PROMPT

    def build_user_prompt(
        self,
        instruction: str,
        action: ActionEvent,
        metadata: RecordingMetadata,
        step_id: int,
        total_steps: int,
        previous_steps: list[StepCaption] | None = None,
    ) -> str:
        """构建用户提示"""
        # Build target info
        target_info = ""
        if action.target and action.target.value:
            target_info = f"- Target Element: {action.target.value}"
            if action.target.role_description:
                target_info += f" ({action.target.role_description})"
            target_info = "\n" + target_info

        # Build context info
        context_info = ""
        if previous_steps:
            context_lines = ["\n## Previous Operation Steps"]
            for prev_step in previous_steps[-3:]:  # Only take the last 3 steps
                context_lines.append(
                    f"- Step {prev_step.step_id}: {prev_step.value.planner_layer.intent}"
                )
            context_info = "\n".join(context_lines)

        return self.USER_PROMPT_TEMPLATE.format(
            instruction=instruction,
            step_id=step_id,
            total_steps=total_steps,
            action_type=action.action,
            action_type_cap=action.action.capitalize(),
            action_description=action.description,
            screen_width=metadata.screen_width,
            screen_height=metadata.screen_height,
            target_info=target_info,
            context_info=context_info,
        )


class ChinesePromptBuilder(DefaultPromptBuilder):
    """English optimized Prompt builder"""

#     SYSTEM_PROMPT = """You are a professional GUI operation annotation expert. Your task is to analyze user screen operation screenshots and generate high-quality structured annotation data.

# You will receive:
# 1. Pre-action screenshot (action): Screen state when executing the action
#    - The image has red crosshairs, with the intersection marking the actual mouse click position
# 2. Post-action screenshot (postaction): Screen state after the action is completed
# 3. Overall task goal
# 4. Metadata of the current action

# Annotation requirements:
# - observation: Objectively describe screen content, including application windows, UI controls, text, icons, etc.
# - planner_layer: Analyze the purpose of this operation from the user's intent perspective
# - executor_layer: Accurately record technical details of the operation, action_description should follow the format "In order to [goal], I need to [action]"
# - validation_layer: Compare before and after screenshots to verify operation effectiveness

# Output must be valid JSON format, do not add any extra text."""
    SYSTEM_PROMPT = """You are a professional GUI operation annotation expert. Your task is to analyze user screen operation screenshots and generate high-quality structured annotation data.

You will receive:
1. Pre-action screenshot (action): Screen state when executing the action
2. Post-action screenshot (postaction): Screen state after the action is completed
3. Overall task goal
4. Metadata of the current action

Annotation requirements:
- observation: Objectively describe screen content, including application windows, UI controls, text, icons, etc.
- planner_layer: Analyze the purpose of this operation from the user's intent perspective
- executor_layer: Accurately record technical details of the operation, action_description should follow the format "In order to [goal], I need to [action]"
- validation_layer: Compare before and after screenshots to verify operation effectiveness

Output must be valid JSON format, do not add any extra text."""


class MinimalPromptBuilder(DefaultPromptBuilder):
    """Minimal Prompt builder (reduced token consumption)"""

#     SYSTEM_PROMPT = """Analyze GUI operation screenshots, output JSON annotation.
# Image1=action time (red crosshair intersection=click position), Image2=after action. Output pure JSON, no extra text."""
    SYSTEM_PROMPT = """Analyze GUI operation screenshots, output JSON annotation.
Image1=action time, Image2=after action. Output pure JSON, no extra text."""

    USER_PROMPT_TEMPLATE = """Task: {instruction}
Step: {step_id}/{total_steps}
Type: {action_type}


Output JSON:
{{
  "observation": "Screen state description",
  "planner_layer": {{"intent": "Purpose", "thought": "Reason", "expectation": "Expected outcome"}},
  "executor_layer": {{"action_type": "{action_type_cap}", "action_description": "In order to [goal], I need to [action]"}},
  "validation_layer": {{"pre_wait": 0.5, "post_verification_rule": "Verification rule", "reflection": "Change description", "step_correctness": {{"is_correct": true, "is_redundant": false}}}}
}}"""

    def build_user_prompt(
        self,
        instruction: str,
        action: ActionEvent,
        metadata: RecordingMetadata,
        step_id: int,
        total_steps: int,
        previous_steps: list[StepCaption] | None = None,
    ) -> str:
        """Build minimal user prompt"""
        target_info = ""
        if action.target and action.target.value:
            target_info = f"Target: {action.target.value}"

        return self.USER_PROMPT_TEMPLATE.format(
            instruction=instruction,
            step_id=step_id,
            total_steps=total_steps,
            action_type=action.action,
            action_type_cap=action.action.capitalize(),
            target_info=target_info,
        )


def get_prompt_builder(style: str = "default") -> PromptBuilder:
    """
    获取 Prompt 构建器

    Args:
        style: 风格选择 - "default", "chinese", "minimal"

    Returns:
        PromptBuilder 实例
    """
    builders = {
        "default": DefaultPromptBuilder,
        "chinese": ChinesePromptBuilder,
        "minimal": MinimalPromptBuilder,
    }

    builder_class = builders.get(style, DefaultPromptBuilder)
    return builder_class()
