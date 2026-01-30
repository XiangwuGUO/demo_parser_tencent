"""
数据模型定义

使用 Pydantic 定义输入输出的数据结构，确保类型安全和数据验证。
"""

from typing import Optional, Any
from pydantic import BaseModel, Field


# ============== 输入数据模型 ==============

class TargetInfo(BaseModel):
    """目标元素信息"""
    value: Optional[str] = None
    role_description: Optional[str] = None
    mark: bool = False


class Coordinate(BaseModel):
    """坐标信息"""
    x: float
    y: float


class ActionEvent(BaseModel):
    """从 reduced_events_vis.jsonl 加载的动作事件"""
    id: int
    action: str
    description: str
    start_time: float
    end_time: float
    depth: int = 0
    target: Optional[TargetInfo] = None
    axtree: Optional[Any] = None
    past_frame_target: Optional[TargetInfo] = None
    # 坐标信息（从 reduced_events_complete.jsonl 合并）
    coordinate: Optional[Coordinate] = None
    coordinates: Optional[list[Coordinate]] = None

    class Config:
        extra = "allow"  # 允许额外字段

    def get_click_coordinate(self) -> Optional[tuple[float, float]]:
        """获取点击坐标 (x, y)"""
        if self.coordinate:
            return (self.coordinate.x, self.coordinate.y)
        if self.coordinates and len(self.coordinates) > 0:
            return (self.coordinates[0].x, self.coordinates[0].y)
        return None


class RecordingMetadata(BaseModel):
    """录制元数据"""
    system: Optional[str] = None
    release: Optional[str] = None
    machine: Optional[str] = None
    screen_width: int = 1920
    screen_height: int = 1080
    start_time: Optional[str] = None
    stop_time: Optional[str] = None
    video_start_timestamp: Optional[float] = None

    class Config:
        extra = "allow"


# ============== 输出数据模型 (schema.json 格式) ==============

class TimeInfo(BaseModel):
    """时间信息"""
    start_timestamp: float
    action_timestamp: float
    end_timestamp: float


class PlannerLayer(BaseModel):
    """规划层 - 描述动作意图和思考过程"""
    intent: str = Field(..., description="这个动作的目的")
    thought: str = Field(..., description="为什么执行这个动作，以及它在整体任务中的作用")
    expectation: str = Field(..., description="执行这个动作后预期会发生什么")


class ExecutorParameters(BaseModel):
    """执行参数"""
    coordinate_system: str = "normalized_xy"
    coords: list[float] = Field(default_factory=list)
    click_count: int = 1
    text: Optional[str] = None  # 用于输入类型动作


class ExecutorLayer(BaseModel):
    """执行层 - 描述具体的动作执行"""
    action_type: str = Field(..., description="动作类型: Click, Type, Scroll, etc.")
    action_description: str = Field(..., description="动作描述，格式: In order to [goal], I need to [action]")
    parameters: ExecutorParameters = Field(default_factory=ExecutorParameters)


class VisualFeature(BaseModel):
    """视觉特征"""
    text_content: Optional[str] = None
    icon_context: Optional[str] = None
    description: Optional[str] = None


class GroundingLayer(BaseModel):
    """定位层 - 描述如何定位目标元素"""
    dom_selector: Optional[str] = None
    visual_feature: VisualFeature = Field(default_factory=VisualFeature)


class StepCorrectness(BaseModel):
    """步骤正确性"""
    is_correct: bool = True
    is_redundant: bool = False


class ValidationLayer(BaseModel):
    """验证层 - 描述如何验证动作结果"""
    pre_wait: float = 0.5
    post_verification_rule: str = ""
    reflection: str = Field(..., description="对比两张截图，描述动作执行后的实际变化")
    step_correctness: StepCorrectness = Field(default_factory=StepCorrectness)


class StepValue(BaseModel):
    """单步的完整标注值"""
    observation: str = Field(..., description="当前屏幕状态描述")
    planner_layer: PlannerLayer
    executor_layer: ExecutorLayer
    grounding_layer: GroundingLayer
    validation_layer: ValidationLayer


class StepCaption(BaseModel):
    """单步轨迹标注"""
    step_id: int
    image: str
    time_info: TimeInfo
    value: StepValue


class TaskStatus(BaseModel):
    """任务状态"""
    completed: bool = False
    difficulty: int = Field(default=3, ge=1, le=5)
    alignment_score: int = Field(default=7, ge=1, le=10)
    efficiency_score: int = Field(default=6, ge=1, le=10)


class TaskMeta(BaseModel):
    """任务元数据"""
    task_id: str
    app_context: str = ""
    instruction: str
    natural_language_task: str = ""
    status: TaskStatus = Field(default_factory=TaskStatus)


class TrajectoryOutput(BaseModel):
    """完整的轨迹输出"""
    task_meta: TaskMeta
    traj: list[StepCaption] = Field(default_factory=list)

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        """转换为 JSON 字符串"""
        return self.model_dump_json(indent=indent, exclude_none=True)

    def save(self, path: str) -> None:
        """保存到文件"""
        import json
        from pathlib import Path

        Path(path).write_text(
            json.dumps(self.model_dump(exclude_none=True), indent=2, ensure_ascii=False),
            encoding="utf-8"
        )


# ============== 子任务分割模型 ==============

class Subtask(BaseModel):
    """子任务"""
    subtask_id: int = Field(..., description="子任务序号，从0开始")
    sub_instruction: str = Field(..., description="子任务的自然语言指令")
    subtask_complete_flag: str = Field(
        ...,
        description="子任务完成条件的描述，说明什么样的状态代表该子任务已完成"
    )
    intent_summary: str = Field(..., description="子任务的意图总结")
    step_range: tuple[int, int] = Field(..., description="包含的step范围 [start, end]")
    confidence: float = Field(default=1.0, ge=0, le=1, description="分割置信度")
    steps: list[StepCaption] = Field(default_factory=list, description="子任务包含的步骤列表")


class SegmentationMeta(BaseModel):
    """分割元信息"""
    method: str = Field(default="llm", description="分割方法: llm/heuristic/hybrid")
    model: Optional[str] = Field(default=None, description="使用的模型")
    total_subtasks: int = Field(..., description="子任务总数")
    total_steps: int = Field(..., description="步骤总数")


class TrajectoryOutputV2(BaseModel):
    """增强版轨迹输出，包含子任务分割（所有步骤存储在 subtasks 中）"""
    task_meta: TaskMeta
    subtasks: list[Subtask] = Field(default_factory=list)
    segmentation_meta: Optional[SegmentationMeta] = None

    @property
    def traj(self) -> list[StepCaption]:
        """返回扁平化的步骤列表（从 subtasks 中提取，按 step_id 排序）"""
        all_steps = []
        for subtask in self.subtasks:
            all_steps.extend(subtask.steps)
        return sorted(all_steps, key=lambda s: s.step_id)

    def get_subtask_steps(self, subtask_id: int) -> list[StepCaption]:
        """获取指定子任务的步骤"""
        if 0 <= subtask_id < len(self.subtasks):
            return self.subtasks[subtask_id].steps
        return []

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        """转换为 JSON 字符串"""
        return self.model_dump_json(indent=indent, exclude_none=True)

    def save(self, path: str) -> None:
        """保存到文件"""
        import json
        from pathlib import Path

        Path(path).write_text(
            json.dumps(self.model_dump(exclude_none=True), indent=2, ensure_ascii=False),
            encoding="utf-8"
        )


# ============== API 响应模型 ==============

class LLMExecutorLayer(BaseModel):
    """LLM 返回的执行层（只包含 VLM 输出的字段，parameters 从数据中提取）"""
    action_type: str = Field(..., description="动作类型: Click, Type, Scroll, etc.")
    action_description: str = Field(..., description="动作描述，格式: In order to [goal], I need to [action]")


class LLMCaptionResponse(BaseModel):
    """LLM 返回的标注响应（不包含 grounding_layer 和 parameters，后续自动添加）"""
    observation: str
    planner_layer: PlannerLayer
    executor_layer: LLMExecutorLayer
    validation_layer: ValidationLayer

    @classmethod
    def from_dict(cls, data: dict) -> "LLMCaptionResponse":
        """从字典创建，处理可能的嵌套结构"""
        # 移除 grounding_layer（如果 LLM 返回了的话）
        data.pop("grounding_layer", None)
        # 移除 executor_layer 中的 parameters（如果 LLM 返回了的话，应从数据中提取）
        if "executor_layer" in data and isinstance(data["executor_layer"], dict):
            data["executor_layer"].pop("parameters", None)
            data["executor_layer"].pop("executable_code", None)
            # 兼容旧格式：如果有 target_description，转换为 action_description
            if "target_description" in data["executor_layer"] and "action_description" not in data["executor_layer"]:
                data["executor_layer"]["action_description"] = data["executor_layer"].pop("target_description")
        return cls(**data)
