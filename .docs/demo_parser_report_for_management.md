# Demo Parser（GUI Trajectory Caption Generator）阶段汇报（用于上级汇报）

## 1. 我做了什么（项目目标）

我实现了一个 **Demo Parser** 工具，用 **Vision LLM** 自动把“GUI 操作录制轨迹（actions + 截图）”转成**可用于训练/评估 Computer Agent 的结构化标注数据**。

核心思想：对每一步操作同时看 **action 截图**与 **postaction 截图**，再结合任务指令与事件信息，生成可机器消费的分层标注（可回放、可审计、可评估）。

## 2. 输入与输出（交付物）

### 输入（录制目录）

- `reduced_events_vis.jsonl`：动作事件（动作类型、目标信息、时间等）
- `reduced_events_complete.jsonl`：完整事件（包含坐标，用于绘制点击十字准线）
- `images/`：截图（`action_XXX_*.png` 与 `postaction_XXX_*.png`）
- `instruction`：任务指令（如“在企业微信上预定一个2小时的会议”）

### 输出（结构化轨迹 JSON）

输出文件：`trajectory_captioned.json`  
结构包含：

- `task_meta`：任务信息与粗评估（completed/difficulty/alignment/efficiency）
- `traj[]`：每一步的结构化标注，主要字段：
  - `observation`：界面与关键 UI 变化描述（对比前后图）
  - `planner_layer`：意图/思考/预期
  - `executor_layer`：动作类型、目标描述、归一化坐标、可执行脚本（如 `pyautogui.click(...)`）
  - `grounding_layer`：定位/可解释的视觉特征（可扩展）
  - `validation_layer`：验证规则、反思、正确性判断

## 3. 关键能力（实现亮点）

- **红色十字准线标记点击点**：在 action 截图上自动绘制红色十字线，精确标注真实点击坐标，降低模型对“点击目标”的歧义。
- **多模型/多厂商支持**：支持 OpenAI / Azure OpenAI / Anthropic / 自定义兼容 API。
- **Prompt 模板可配置**：支持 `default/chinese/minimal` 风格，平衡质量与成本。
- **CLI + Python API**：可命令行批处理，也可作为库集成到数据流水线。
- **自动重试与错误兜底**：API 失败可重试，保障批量处理稳定性。

## 4. 本次 Demo 结果（可复现样例）

样例数据输出位于：

- `Demo_parser/c4a9faf7-d148-451c-a142-a153516feceb/trajectory_captioned.json`

任务指令：

- “在企业微信上预定一个2小时的会议”

轨迹结果概览（共 8 步）：

- Step 0：从聊天界面进入工作台/应用页
- Step 1：点击进入“会议”应用
- Step 2：点击“预定会议”进入创建表单
- Step 3：打开“时长”下拉菜单（原为 1 小时）
- Step 4：选择“2小时”
- Step 5：点击“保存会议”（结果中记录为“未观察到明确保存成功反馈”，便于后续复核）
- Step 6：切回录制/标注工具窗口（Agent Annotator）
- Step 7：停止录制

该样例展示了：**从真实 GUI 行为到可用训练数据**的端到端闭环，同时包含“验证规则 + 反思”字段，便于自动化质量控制与人工抽检。

## 5. 价值与可用于公司内部的落地点

- **数据生产提效**：把人工写 caption/label 的工作自动化为“模型生成 + 抽检/修订”模式。
- **可追溯与可评估**：每步包含验证规则与反思，可做自动一致性检查、发现失败步骤与低质量样本。
- **可回放/可执行**：产出包含可执行动作代码与坐标参数，便于复现与对齐。
- **支持规模化**：结构化 schema 便于进入后续训练管线、检索与分析。

## 6. 当前状态与下一步

### 当前状态

- Demo Parser 已实现并可运行；本次样例已产出完整 `trajectory_captioned.json`。

### 下一步建议（按优先级）

- **质量评估与抽检流程**：引入规则/打分与人工审阅闭环，建立“可用数据”标准。
- **并行与批量处理**：提升吞吐，支撑批量录制目录处理。
- **grounding_layer 丰富化**：补充 UI 元素文本、相对位置、可能的 selector/path，增强可解释性与可执行稳定性。
- **失败步骤处理**：对“保存未生效/无反馈”类步骤增加更强的判定与重试策略。



