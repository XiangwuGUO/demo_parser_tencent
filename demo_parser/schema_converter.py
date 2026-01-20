"""
Schema 转换模块

负责将 LLM 响应转换为最终的 schema.json 格式。
"""

import uuid
from typing import Optional
from pathlib import Path

from .models import (
    ActionEvent,
    RecordingMetadata,
    LLMCaptionResponse,
    StepCaption,
    StepValue,
    TimeInfo,
    TaskMeta,
    TaskStatus,
    TrajectoryOutput,
    PlannerLayer,
    ExecutorLayer,
    ExecutorParameters,
    GroundingLayer,
    VisualFeature,
    ValidationLayer,
    StepCorrectness,
)


class SchemaConverter:
    """Schema 转换器"""

    def __init__(self, metadata: RecordingMetadata):
        """
        初始化转换器

        Args:
            metadata: 录制元数据
        """
        self.metadata = metadata

    def convert_step(
        self,
        action: ActionEvent,
        llm_response: LLMCaptionResponse,
        step_id: int,
    ) -> StepCaption:
        """
        将单步 LLM 响应转换为 StepCaption

        Args:
            action: 原始动作事件
            llm_response: LLM 响应
            step_id: 步骤 ID

        Returns:
            StepCaption 实例
        """
        # 计算时间信息
        time_info = TimeInfo(
            start_timestamp=action.start_time,
            action_timestamp=(action.start_time + action.end_time) / 2,
            end_timestamp=action.end_time,
        )

        # 图片文件名
        image_filename = f"action_{step_id:03d}_{action.action}.png"

        # 创建 grounding_layer placeholder
        grounding_layer_placeholder = GroundingLayer(
            dom_selector=None,
            visual_feature=VisualFeature(
                text_content=None,
                icon_context=None,
                description=None,
            ),
        )

        # 从 action 中提取 parameters（而不是从 LLM 响应）
        coords = [0.0, 0.0]
        coordinate_system = "normalized_xy"
        click_count = 1
        if action.coordinate:
            x, y = action.coordinate.x, action.coordinate.y
            coords = [x, y]
            # 通过判断是否大于1来确定坐标系统类型
            if x > 1 or y > 1:
                coordinate_system = "absolute_xy"
        # 从原始数据获取 click_count
        raw_click_count = getattr(action, 'click_type', None) or getattr(action, 'click_count', None)
        if raw_click_count:
            click_count = raw_click_count

        # 创建带有从数据提取的 parameters 的 executor_layer
        executor_layer = ExecutorLayer(
            action_type=llm_response.executor_layer.action_type,
            action_description=llm_response.executor_layer.action_description,
            parameters=ExecutorParameters(
                coordinate_system=coordinate_system,
                coords=coords,
                click_count=click_count,
            ),
        )

        # 构建 StepValue
        value = StepValue(
            observation=llm_response.observation,
            planner_layer=llm_response.planner_layer,
            executor_layer=executor_layer,
            grounding_layer=grounding_layer_placeholder,
            validation_layer=llm_response.validation_layer,
        )

        return StepCaption(
            step_id=step_id,
            image=image_filename,
            time_info=time_info,
            value=value,
        )

    def create_fallback_step(
        self,
        action: ActionEvent,
        step_id: int,
        error_message: str,
    ) -> StepCaption:
        """
        创建处理失败时的回退步骤

        Args:
            action: 原始动作事件
            step_id: 步骤 ID
            error_message: 错误信息

        Returns:
            带有基本信息的 StepCaption
        """
        time_info = TimeInfo(
            start_timestamp=action.start_time,
            action_timestamp=(action.start_time + action.end_time) / 2,
            end_timestamp=action.end_time,
        )

        image_filename = f"action_{step_id:03d}_{action.action}.png"

        # 从 action 数据提取基本信息
        target_desc = "Unknown target"
        if action.target and action.target.value:
            target_desc = action.target.value

        # 从 action 中提取 parameters
        coords = [0.0, 0.0]
        coordinate_system = "normalized_xy"
        click_count = 1
        if action.coordinate:
            x, y = action.coordinate.x, action.coordinate.y
            coords = [x, y]
            # 通过判断是否大于1来确定坐标系统类型
            if x > 1 or y > 1:
                coordinate_system = "absolute_xy"
        # 从原始数据获取 click_count
        raw_click_count = getattr(action, 'click_type', None) or getattr(action, 'click_count', None)
        if raw_click_count:
            click_count = raw_click_count

        value = StepValue(
            observation=f"[处理失败] {error_message}",
            planner_layer=PlannerLayer(
                intent=f"执行 {action.action} 操作",
                thought="LLM 处理失败，使用基本信息填充",
                expectation="待人工补充",
            ),
            executor_layer=ExecutorLayer(
                action_type=action.action.capitalize(),
                action_description=f"In order to complete the task, I need to {action.action} on {target_desc}",
                parameters=ExecutorParameters(
                    coordinate_system=coordinate_system,
                    coords=coords,
                    click_count=click_count,
                ),
            ),
            grounding_layer=GroundingLayer(
                dom_selector=None,
                visual_feature=VisualFeature(
                    text_content=None,
                    icon_context=None,
                    description=None,
                ),
            ),
            validation_layer=ValidationLayer(
                pre_wait=0.5,
                post_verification_rule="待人工补充",
                reflection=f"处理失败: {error_message}",
                step_correctness=StepCorrectness(
                    is_correct=False,
                    is_redundant=False,
                ),
            ),
        )

        return StepCaption(
            step_id=step_id,
            image=image_filename,
            time_info=time_info,
            value=value,
        )


def create_task_meta(
    instruction: str,
    recording_path: str | Path,
    metadata: RecordingMetadata,
    app_context: str = "",
) -> TaskMeta:
    """
    创建任务元数据

    Args:
        instruction: 任务指令
        recording_path: 录制路径
        metadata: 录制元数据
        app_context: 应用上下文

    Returns:
        TaskMeta 实例
    """
    # 从录制路径提取 ID
    recording_path = Path(recording_path)
    task_id = recording_path.name
    if not task_id:
        task_id = str(uuid.uuid4())

    # 如果录制有时间戳，添加到 task_id
    if metadata.start_time:
        timestamp = metadata.start_time.replace(" ", "_").replace(":", "-")
        task_id = f"{timestamp}_{task_id}"

    return TaskMeta(
        task_id=task_id,
        app_context=app_context,
        instruction=instruction,
        natural_language_task=instruction,
        status=TaskStatus(
            completed=False,
            difficulty=3,
            alignment_score=7,
            efficiency_score=6,
        ),
    )


def create_trajectory_output(
    task_meta: TaskMeta,
    steps: list[StepCaption],
) -> TrajectoryOutput:
    """
    创建完整的轨迹输出

    Args:
        task_meta: 任务元数据
        steps: 步骤列表

    Returns:
        TrajectoryOutput 实例
    """
    return TrajectoryOutput(
        task_meta=task_meta,
        traj=steps,
    )
