"""
Demo Parser - Trajectory Caption Generator

使用 Vision LLM 为 GUI 操作轨迹生成结构化标注数据。
"""

from .processor import TrajectoryProcessor
from .config import Config
from .models import (
    ActionEvent,
    StepCaption,
    TrajectoryOutput,
    TrajectoryOutputV2,
    TaskMeta,
    Subtask,
)
from .subtask_segmenter import SubtaskSegmenter

__version__ = "0.1.0"
__all__ = [
    "TrajectoryProcessor",
    "Config",
    "ActionEvent",
    "StepCaption",
    "TrajectoryOutput",
    "TrajectoryOutputV2",
    "TaskMeta",
    "Subtask",
    "SubtaskSegmenter",
]
