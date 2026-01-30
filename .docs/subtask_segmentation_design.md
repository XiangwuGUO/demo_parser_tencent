# Subtask Segmentation Module 设计方案

## 1. 概述

### 1.1 背景

当前 `demo_parser` 生成的轨迹数据是扁平的 step 列表结构：

```
task_instruction → [step_0, step_1, step_2, ..., step_n]
```

在复杂任务中，用户通常会按照多个子目标来完成任务。例如"在企业微信上预定一个2小时的会议"可能包含：
- 打开工作台
- 进入会议预定功能
- 填写会议信息
- 确认并保存

### 1.2 目标

设计一个 **Subtask Segmentation Module**，将扁平的 step 序列划分为层次化的子任务结构：

```
task_instruction
  └── subtask_0 (sub_instruction_0)
        └── [step_0, step_1, step_2]
  └── subtask_1 (sub_instruction_1)
        └── [step_3, step_4]
  └── subtask_2 (sub_instruction_2)
        └── [step_5, step_6, step_7, step_8]
  ...
```

---

## 2. 数据结构设计

### 2.1 当前输出结构

```json
{
  "task_meta": {
    "task_id": "...",
    "instruction": "在企业微信上预定一个2小时的会议",
    "status": {...}
  },
  "traj": [
    {"step_id": 0, "value": {...}},
    {"step_id": 1, "value": {...}},
    ...
  ]
}
```

### 2.2 新输出结构 (方案 A: 嵌套结构)

```json
{
  "task_meta": {
    "task_id": "...",
    "instruction": "在企业微信上预定一个2小时的会议",
    "status": {...}
  },
  "subtasks": [
    {
      "subtask_id": 0,
      "sub_instruction": "打开企业微信工作台",
      "subtask_complete_flag": "界面从聊天窗口切换到工作台页面，显示应用卡片列表",
      "intent_summary": "进入工作台以访问会议预定功能",
      "step_range": [0, 2],
      "steps": [
        {"step_id": 0, "value": {...}},
        {"step_id": 1, "value": {...}},
        {"step_id": 2, "value": {...}}
      ]
    },
    {
      "subtask_id": 1,
      "sub_instruction": "进入会议预定功能",
      "subtask_complete_flag": "进入会议预定页面，显示会议表单或预定选项",
      "intent_summary": "定位并打开会议预定入口",
      "step_range": [3, 5],
      "steps": [
        {"step_id": 3, "value": {...}},
        {"step_id": 4, "value": {...}},
        {"step_id": 5, "value": {...}}
      ]
    },
    ...
  ],
  "traj": [...]  // 保留原始扁平结构以保持向后兼容
}
```


---

## 3. Pydantic 数据模型

### 3.1 新增模型定义

```python
# demo_parser/models.py 新增

from typing import List, Optional
from pydantic import BaseModel, Field

class SubtaskMeta(BaseModel):
    """子任务元信息"""
    subtask_id: int = Field(..., description="子任务序号，从0开始")
    sub_instruction: str = Field(..., description="子任务的自然语言指令")
    subtask_complete_flag: str = Field(
        ...,
        description="子任务完成条件的描述，说明什么样的状态代表该子任务已完成（类似于 step 级别的 post_verification_rule）"
    )
    intent_summary: str = Field(..., description="子任务的意图总结")
    step_range: tuple[int, int] = Field(..., description="包含的step范围 [start, end]")
    confidence: float = Field(default=1.0, ge=0, le=1, description="分割置信度")

class Subtask(SubtaskMeta):
    """完整的子任务，包含步骤列表"""
    steps: List["StepCaption"] = Field(default_factory=list)

class SubtaskSegmentationResult(BaseModel):
    """分割结果"""
    subtasks: List[Subtask]
    segmentation_method: str = Field(default="llm", description="分割方法: llm/heuristic/hybrid")
    total_subtasks: int
    total_steps: int

class TrajectoryOutputV2(BaseModel):
    """增强版轨迹输出，包含子任务分割"""
    task_meta: TaskMeta
    subtasks: List[Subtask]
    traj: List[StepCaption]  # 保留向后兼容

    @property
    def flat_steps(self) -> List[StepCaption]:
        """返回扁平化的步骤列表"""
        return self.traj

    def get_subtask_steps(self, subtask_id: int) -> List[StepCaption]:
        """获取指定子任务的步骤"""
        return self.subtasks[subtask_id].steps
```

---

## 4. 分割策略设计

### 4.1 策略接口

```python
# demo_parser/subtask_segmenter.py

from abc import ABC, abstractmethod
from typing import List
from .models import TrajectoryOutput, SubtaskSegmentationResult, StepCaption

class SegmentationStrategy(ABC):
    """子任务分割策略基类"""

    @abstractmethod
    def segment(
        self,
        steps: List[StepCaption],
        task_instruction: str
    ) -> SubtaskSegmentationResult:
        """
        执行分割

        Args:
            steps: 步骤列表
            task_instruction: 总任务指令

        Returns:
            SubtaskSegmentationResult: 分割结果
        """
        pass
```

### 4.2 基于 LLM 的分割策略 (推荐)

**设计原则：纯文本输入**

为了控制输入 token 数量，分割模块采用**纯文本输入**，不使用图片。每个 step 只提取两个关键字段：
- `observation`: 当前屏幕状态描述
- `action_description`: 执行的操作描述

这两个字段足以让 LLM 理解每一步的语义，从而进行准确的子任务分割。

```python
class LLMSegmentationStrategy(SegmentationStrategy):
    """使用 LLM 进行纯文本语义分割（无图片输入）"""

    def __init__(self, llm_client: LLMClient, config: SegmentationConfig):
        self.llm_client = llm_client
        self.config = config

    def segment(
        self,
        steps: List[StepCaption],
        task_instruction: str
    ) -> SubtaskSegmentationResult:
        # 1. 提取每个 step 的关键文本信息 (observation + action_description)
        step_summaries = self._extract_step_summaries(steps)

        # 2. 构建纯文本 prompt
        prompt = self._build_segmentation_prompt(task_instruction, step_summaries)

        # 3. 调用 LLM 进行分割（纯文本，无图片）
        response = self.llm_client.call(prompt)

        # 4. 解析分割结果
        return self._parse_segmentation_response(response, steps)

    def _extract_step_summaries(self, steps: List[StepCaption]) -> List[dict]:
        """提取每个 step 的 observation 和 action_description"""
        summaries = []
        for step in steps:
            summaries.append({
                "step_id": step.step_id,
                "observation": step.value.observation,
                "action_description": step.value.executor_layer.action_description
            })
        return summaries
```

**LLM Prompt 设计 (纯文本):**

```
## 任务
你是一个任务分析专家。请分析以下 GUI 操作轨迹，将其划分为逻辑上相关的子任务。

## 总任务指令
{task_instruction}

## 操作步骤详情
每个步骤包含：屏幕状态描述(observation) 和 执行操作(action_description)

---
步骤 0:
  - 屏幕状态: {step_0.observation}
  - 执行操作: {step_0.action_description}

步骤 1:
  - 屏幕状态: {step_1.observation}
  - 执行操作: {step_1.action_description}

步骤 2:
  - 屏幕状态: {step_2.observation}
  - 执行操作: {step_2.action_description}
...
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
{
  "subtasks": [
    {
      "subtask_id": 0,
      "sub_instruction": "子任务指令",
      "subtask_complete_flag": "描述完成时的界面状态，如：进入XX页面，显示XX内容",
      "intent_summary": "为什么需要这个子任务",
      "step_ids": [0, 1, 2],
      "confidence": 0.95
    },
    ...
  ]
}
```

**输入示例:**

```
步骤 0:
  - 屏幕状态: 当前屏幕显示企业微信主界面，位于某个聊天会话窗口中。左侧为会话列表，中间是聊天内容区域。
  - 执行操作: 点击左侧导航栏中的工作台入口

步骤 1:
  - 屏幕状态: 界面已切换到工作台页面，显示多个应用卡片，包括日程、会议、审批等功能入口。
  - 执行操作: 点击"会议"应用卡片

步骤 2:
  - 屏幕状态: 进入会议功能页面，显示"预定会议"和"加入会议"两个选项。
  - 执行操作: 点击"预定会议"按钮
```

---

## 5. 模块架构

### 5.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                    DEMO_PARSER PIPELINE (Enhanced)              │
└─────────────────────────────────────────────────────────────────┘

                    ┌──────────────────────┐
                    │    Recording Data    │
                    │  (events + images)   │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │    data_loader.py    │
                    │  (RecordingLoader)   │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │    processor.py      │
                    │(TrajectoryProcessor) │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  schema_converter.py │
                    │  (TrajectoryOutput)  │
                    └──────────┬───────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                 │
              ▼                                 ▼
   ┌─────────────────────┐          ┌─────────────────────┐
   │  Without Subtask    │          │  With Subtask       │
   │  Segmentation       │          │  Segmentation       │
   │                     │          │  (NEW MODULE)       │
   │  trajectory.json    │          │                     │
   └─────────────────────┘          └──────────┬──────────┘
                                               │
                                    ┌──────────▼──────────┐
                                    │subtask_segmenter.py │
                                    │                     │
                                    │ ┌─────────────────┐ │
                                    │ │ Strategy:       │ │
                                    │ │ - LLM           │ │
                                    │ │ - Heuristic     │ │
                                    │ │ - Hybrid        │ │
                                    │ └─────────────────┘ │
                                    └──────────┬──────────┘
                                               │
                                    ┌──────────▼──────────┐
                                    │  TrajectoryOutputV2 │
                                    │  trajectory_v2.json │
                                    └─────────────────────┘
```

### 5.2 新增文件

```
demo_parser/
├── demo_parser/
│   ├── ...existing files...
│   ├── subtask_segmenter.py      # NEW: 分割器主模块
│   ├── segmentation_strategies/  # NEW: 策略实现
│   │   ├── __init__.py
│   │   ├── base.py              # 策略基类
│   │   ├── llm_strategy.py      # LLM 分割策略
│   │   ├── heuristic_strategy.py # 启发式策略
│   │   └── hybrid_strategy.py   # 混合策略
│   └── segmentation_prompts.py   # NEW: 分割相关的 prompt 模板
```

---

## 6. API 设计

### 6.1 SubtaskSegmenter 主类

```python
# demo_parser/subtask_segmenter.py

from typing import Optional, Union
from .models import TrajectoryOutput, TrajectoryOutputV2, SubtaskSegmentationResult
from .segmentation_strategies import (
    SegmentationStrategy,
    LLMSegmentationStrategy,
    HeuristicSegmentationStrategy,
    HybridSegmentationStrategy
)
from .config import SegmentationConfig

class SubtaskSegmenter:
    """子任务分割器"""

    def __init__(
        self,
        strategy: Union[str, SegmentationStrategy] = "llm",
        config: Optional[SegmentationConfig] = None
    ):
        """
        初始化分割器

        Args:
            strategy: 分割策略，可选 "llm", "heuristic", "hybrid" 或自定义策略实例
            config: 分割配置
        """
        self.config = config or SegmentationConfig()
        self.strategy = self._init_strategy(strategy)

    def _init_strategy(self, strategy) -> SegmentationStrategy:
        if isinstance(strategy, SegmentationStrategy):
            return strategy

        strategy_map = {
            "llm": LLMSegmentationStrategy,
            "heuristic": HeuristicSegmentationStrategy,
            "hybrid": HybridSegmentationStrategy
        }

        return strategy_map[strategy](self.config)

    def segment(
        self,
        trajectory: TrajectoryOutput
    ) -> TrajectoryOutputV2:
        """
        对轨迹进行子任务分割

        Args:
            trajectory: 原始轨迹输出

        Returns:
            TrajectoryOutputV2: 包含子任务分割的增强版轨迹
        """
        # 1. 执行分割
        segmentation_result = self.strategy.segment(
            steps=trajectory.traj,
            task_instruction=trajectory.task_meta.instruction
        )

        # 2. 构建增强版输出
        return self._build_enhanced_output(trajectory, segmentation_result)

    def _build_enhanced_output(
        self,
        original: TrajectoryOutput,
        segmentation: SubtaskSegmentationResult
    ) -> TrajectoryOutputV2:
        return TrajectoryOutputV2(
            task_meta=original.task_meta,
            subtasks=segmentation.subtasks,
            traj=original.traj  # 保留原始步骤列表
        )
```

### 6.2 配置扩展

```python
# demo_parser/config.py 新增

class SegmentationConfig(BaseModel):
    """子任务分割配置"""

    # 策略选择
    strategy: str = Field(
        default="llm",
        description="分割策略: llm, heuristic, hybrid"
    )

    # LLM 策略配置
    llm_model: str = Field(
        default="gpt-4-vision-preview",
        description="用于分割的 LLM 模型"
    )

    # 启发式策略配置
    min_subtask_steps: int = Field(
        default=2,
        description="子任务最少包含的步骤数"
    )
    max_subtask_steps: int = Field(
        default=10,
        description="子任务最多包含的步骤数"
    )

    # 混合策略配置
    confidence_threshold: float = Field(
        default=0.8,
        description="LLM 精调的置信度阈值"
    )

    # 输出配置
    output_filename: str = Field(
        default="trajectory_with_subtasks.json",
        description="分割后的输出文件名"
    )
```

### 6.3 CLI 扩展

```python
# demo_parser/main.py 新增命令

@app.command()
def segment(
    recording_path: Path,
    strategy: str = typer.Option("llm", help="分割策略: llm, heuristic, hybrid"),
    output: Optional[Path] = None
):
    """
    对已处理的轨迹进行子任务分割

    Example:
        demo_parser segment ./recording --strategy llm
    """
    # 1. 加载已处理的轨迹
    trajectory_path = recording_path / "trajectory_captioned.json"
    trajectory = TrajectoryOutput.parse_file(trajectory_path)

    # 2. 执行分割
    segmenter = SubtaskSegmenter(strategy=strategy)
    enhanced = segmenter.segment(trajectory)

    # 3. 保存结果
    output_path = output or recording_path / "trajectory_with_subtasks.json"
    enhanced.save(output_path)

    console.print(f"[green]分割完成，输出: {output_path}[/green]")
    console.print(f"共 {len(enhanced.subtasks)} 个子任务")


@app.command()
def process_with_subtasks(
    recording_path: Path,
    strategy: str = typer.Option("llm", help="分割策略"),
    ...  # 原有参数
):
    """
    处理轨迹并进行子任务分割 (一站式)
    """
    # 1. 原有处理流程
    processor = TrajectoryProcessor(config)
    trajectory = processor.process_recording(recording_path, instruction)

    # 2. 子任务分割
    segmenter = SubtaskSegmenter(strategy=strategy)
    enhanced = segmenter.segment(trajectory)

    # 3. 保存
    enhanced.save(output_path)
```

### 6.4 Python API 使用示例

```python
from demo_parser import TrajectoryProcessor, SubtaskSegmenter, Config

# 配置
config = Config.from_file("config.yaml")

# 1. 处理轨迹
processor = TrajectoryProcessor(config)
trajectory = processor.process_recording(
    recording_path="./recording",
    instruction="在企业微信上预定一个2小时的会议"
)

# 2. 子任务分割
segmenter = SubtaskSegmenter(strategy="llm")
enhanced_trajectory = segmenter.segment(trajectory)

# 3. 访问结果
print(f"总步骤数: {len(enhanced_trajectory.traj)}")
print(f"子任务数: {len(enhanced_trajectory.subtasks)}")

for subtask in enhanced_trajectory.subtasks:
    print(f"\n[Subtask {subtask.subtask_id}] {subtask.sub_instruction}")
    print(f"  意图: {subtask.intent_summary}")
    print(f"  步骤: {subtask.step_range}")
    for step in subtask.steps:
        print(f"    - Step {step.step_id}: {step.value.planner_layer.intent}")

# 4. 保存
enhanced_trajectory.save("trajectory_with_subtasks.json")
```

---

## 7. 输出示例

### 7.1 完整输出 JSON

```json
{
  "task_meta": {
    "task_id": "2026-01-18_15-40-25_c4a9faf7-d148-451c-a142-a153516feceb",
    "app_context": "企业微信",
    "instruction": "在企业微信上预定一个2小时的会议",
    "natural_language_task": "在企业微信上预定一个2小时的会议",
    "status": {
      "completed": true,
      "difficulty": 3,
      "alignment_score": 8,
      "efficiency_score": 7
    }
  },
  "subtasks": [
    {
      "subtask_id": 0,
      "sub_instruction": "打开企业微信工作台",
      "subtask_complete_flag": "界面从聊天窗口切换到工作台页面，显示多个应用卡片入口",
      "intent_summary": "从聊天界面切换到工作台，以便访问会议预定功能",
      "step_range": [0, 2],
      "confidence": 0.95,
      "steps": [
        {
          "step_id": 0,
          "image": "action_000_click.png",
          "time_info": {
            "start_timestamp": 443521.701743541,
            "action_timestamp": 443521.76072464546,
            "end_timestamp": 443521.81970575
          },
          "value": {
            "observation": "当前屏幕显示企业微信主界面，位于某个聊天会话窗口中...",
            "planner_layer": {
              "intent": "进入企业微信的应用/工作台页面",
              "thought": "需要先进入工作台才能找到会议预定功能",
              "expectation": "界面切换到工作台首页"
            },
            "executor_layer": {
              "action_type": "Click",
              "action_description": "点击左侧导航栏中的工作台入口",
              "parameters": {
                "coordinate_system": "absolute_xy",
                "coords": [462.921875, 746.85546875],
                "click_count": 1
              }
            },
            "grounding_layer": {
              "visual_feature": {}
            },
            "validation_layer": {
              "pre_wait": 0.5,
              "post_verification_rule": "界面显示工作台页面",
              "reflection": "执行点击后，界面从聊天窗口切换为工作台首页",
              "step_correctness": {
                "is_correct": true,
                "is_redundant": false
              }
            }
          }
        },
        {
          "step_id": 1,
          "...": "..."
        },
        {
          "step_id": 2,
          "...": "..."
        }
      ]
    },
    {
      "subtask_id": 1,
      "sub_instruction": "进入会议预定功能",
      "subtask_complete_flag": "进入会议预定页面，显示会议表单包含主题、时间、时长等输入项",
      "intent_summary": "在工作台中找到并打开会议预定入口",
      "step_range": [3, 5],
      "confidence": 0.92,
      "steps": [...]
    },
    {
      "subtask_id": 2,
      "sub_instruction": "填写会议基本信息",
      "subtask_complete_flag": "会议主题、开始时间、时长(2小时)等必填字段已填写完成",
      "intent_summary": "设置会议主题、时间、时长等必填项",
      "step_range": [6, 12],
      "confidence": 0.88,
      "steps": [...]
    },
    {
      "subtask_id": 3,
      "sub_instruction": "添加与会人员",
      "subtask_complete_flag": "参会人员列表中已添加至少一名与会者",
      "intent_summary": "选择需要参加会议的同事",
      "step_range": [13, 18],
      "confidence": 0.90,
      "steps": [...]
    },
    {
      "subtask_id": 4,
      "sub_instruction": "确认并保存会议",
      "subtask_complete_flag": "会议创建成功，显示会议详情页或返回会议列表并出现新创建的会议",
      "intent_summary": "检查会议信息无误后提交预定",
      "step_range": [19, 21],
      "confidence": 0.95,
      "steps": [...]
    }
  ],
  "traj": [
    {"step_id": 0, "...": "..."},
    {"step_id": 1, "...": "..."},
    "..."
  ],
  "segmentation_meta": {
    "method": "llm",
    "model": "gpt-4-vision-preview",
    "total_subtasks": 5,
    "total_steps": 22,
    "processing_time_seconds": 3.5
  }
}
```

---

## 8. 实现路线图

### Phase 1: 基础框架 (Week 1)
- [ ] 定义数据模型 (`SubtaskMeta`, `Subtask`, `TrajectoryOutputV2`)
- [ ] 实现策略接口 (`SegmentationStrategy`)
- [ ] 实现 `SubtaskSegmenter` 主类
- [ ] 添加配置支持 (`SegmentationConfig`)

### Phase 2: 策略实现 (Week 2)
- [ ] 实现启发式分割策略 (`HeuristicSegmentationStrategy`)
- [ ] 设计并实现 LLM 分割 prompt
- [ ] 实现 LLM 分割策略 (`LLMSegmentationStrategy`)
- [ ] 实现混合策略 (`HybridSegmentationStrategy`)

### Phase 3: 集成与测试 (Week 3)
- [ ] 扩展 CLI 命令 (`segment`, `process_with_subtasks`)
- [ ] 更新 Python API 导出
- [ ] 编写单元测试
- [ ] 编写集成测试
- [ ] 性能优化

### Phase 4: 文档与发布 (Week 4)
- [ ] 更新 README
- [ ] 编写使用文档
- [ ] 更新 schema.json
- [ ] 版本发布

---

## 9. 注意事项

### 9.1 向后兼容性
- 保留 `traj` 字段，确保旧版消费方可继续使用
- 新增字段使用 Optional，不强制要求

### 9.2 性能考虑
- 启发式策略: O(n) 时间复杂度，适合大批量处理
- LLM 策略: 需要额外 API 调用，考虑批处理优化
- 混合策略: 平衡准确性和效率

### 9.3 输入精简设计
为控制 LLM 输入 token 数量，分割模块采用**纯文本输入**策略：
- **不使用图片**: 避免 vision token 消耗
- **仅提取关键字段**: 每个 step 只提取 `observation` 和 `action_description`
- **省略冗余信息**: 不包含坐标、时间戳、grounding_layer 等分割无关信息

**估算 token 消耗:**
- 平均每 step: ~100 tokens (observation ~60 + action_description ~40)
- 30 步轨迹: ~3000 tokens 输入
- 相比 vision 方案节省 90%+ token

### 9.4 边界情况
- 单步任务: 整个任务作为一个子任务
- 超长轨迹: 考虑分段处理
- 失败步骤: 标记但不影响分割

### 9.5 可扩展性
- 策略模式支持自定义分割逻辑
- 配置驱动，支持不同场景调优
- 预留 hook 点供未来扩展

---

## 10. 总结

本方案设计了一个模块化、可扩展的子任务分割系统，主要特点：

1. **清晰的数据结构**: `task → subtask → step` 三层结构
2. **完整的子任务定义**: 包含 `sub_instruction`(做什么) + `subtask_complete_flag`(完成条件)
3. **轻量级输入**: 纯文本输入，仅使用 `observation` 和 `action_description`，节省 90%+ token
4. **灵活的策略**: 支持 LLM、启发式、混合三种分割方式
5. **良好的兼容性**: 保留原有输出格式，新增增强字段
6. **完整的工具链**: CLI 命令 + Python API + 配置系统

通过这个模块，demo_parser 将能够生成更具语义结构的轨迹数据，为下游的任务理解、复现、学习提供更好的支持。
