# Demo Parser - Trajectory Caption Generator

使用 Vision LLM 为 GUI 操作轨迹生成结构化标注数据。

## 功能特性

- 自动分析屏幕截图，生成 observation、planner_layer、executor_layer、validation_layer 标注
- **红色十字准线标记**：在 action 截图上自动绘制红色十字线，精确标记鼠标实际点击位置
- 支持多种 LLM 提供商：OpenAI、Azure OpenAI、Anthropic Claude、自定义 API
- 灵活的 Prompt 模板系统，支持自定义
- 完整的 CLI 工具和 Python API
- 自动重试和错误处理

## 安装

```bash
# 使用 uv 安装依赖（推荐）
uv sync

# 如需先从视频提取 action/postaction 截图（extract_action_screenshots.py）
uv pip install opencv-python
```

## 快速开始

### 1. 设置内部 API 环境变量

```bash
# 内部 API（必需）
export INTERNAL_API_BASE="http://trpc-gpt-eval.production.polaris:8080"
export INTERNAL_API_USER="your-app-id"
export INTERNAL_API_KEY="your-app-key"

# 模型标识（可选，不设置则默认 gpt-5.2）
export LLM_MODEL="api_azure_openai_gpt-5.2-chat-latest"
```

也可以把 `INTERNAL_API_BASE / INTERNAL_API_USER / INTERNAL_API_KEY` 写到 `config.yaml`（推荐，便于复用配置；注意不要提交到仓库）。
CLI 会**自动读取当前目录的 `config.yaml`**；也可以用 `--config` 指定配置文件路径。

### 2. 先提取截图（必须先有 images/ 才能进行 parser）

如果你的录制文件夹里**只有视频和 jsonl 事件**，还没有 `images/` 截图目录，请先运行截图提取脚本生成：

```bash
uv run python extract_action_screenshots.py <recording_folder>
```

该脚本会读取：
- `reduced_events_complete.jsonl`（用于 action 时间戳与坐标）
- 录制目录下的一个视频文件（`.mp4/.mkv/.avi`）

并输出到：
- `<recording_folder>/images/`（生成 `action_XXX_*.png` 和 `postaction_XXX_*.png`）

如果你的 `images/` 已经存在且截图齐全，可跳过此步。

### 3. 命令行使用（Parser）

```bash
# 处理单个录制
uv run python -m demo_parser process ./recording_folder \
    -i "在企业微信上预定一个2小时的会议" \
    --model api_azure_openai_gpt-5.2-chat-latest

# 指定输出路径
uv run python -m demo_parser process ./recording_folder \
    -i "任务指令" \
    -o ./output.json

# 验证数据完整性
uv run python -m demo_parser validate ./recording_folder

# 查看录制信息
uv run python -m demo_parser info ./recording_folder

# 生成配置文件模板
uv run python -m demo_parser init-config -o config.yaml
```

示例（Windows 路径）：

```bash
uv run python -m demo_parser process "C:\Users\zihangjiang\workspace\Demo_parser\example" -i "在企业微信上预定一个2小时的会议" --prompt-style default
```

### 4. Python API 使用

```python
from demo_parser import TrajectoryProcessor, Config

# 方式一：使用默认配置（从环境变量读取 API key）
processor = TrajectoryProcessor()
output = processor.process_recording(
    recording_path="./recording_folder",
    instruction="在企业微信上预定一个2小时的会议",
)
output.save("output.json")

# 方式二：从配置文件加载（推荐）
config = Config.from_file("config.yaml")
processor = TrajectoryProcessor(config=config)
```

### 5. 带进度回调

```python
def on_progress(current: int, total: int, message: str):
    print(f"[{current}/{total}] {message}")

processor.process_and_save(
    recording_path="./recording_folder",
    instruction="任务指令",
    progress_callback=on_progress,
)
```

## 输入数据格式

录制文件夹需要包含以下文件：

```
recording_folder/
├── reduced_events_vis.jsonl      # 动作事件数据（必需）
├── reduced_events_complete.jsonl # 完整事件数据，包含坐标（用于绘制十字线）
├── metadata.json                 # 录制元数据（可选）
└── images/                       # 截图目录（必需）
    ├── action_000_click.png      # 动作时截图
    ├── postaction_000_click.png  # 动作后截图
    ├── action_001_click.png
    ├── postaction_001_click.png
    └── ...
```

如果你还没有 `images/`，可以先用 `extract_action_screenshots.py` 从视频自动生成（见上面的“先提取截图”步骤）。

### 红色十字准线

处理时会自动在 action 截图上绘制红色十字线，标记鼠标实际点击位置：
- 坐标从 `reduced_events_complete.jsonl` 的 `coordinate` 字段读取
- 十字线为 1 像素宽的红色线条，横竖交叉于点击坐标
- 帮助 LLM 准确识别用户点击的目标元素

### reduced_events_vis.jsonl 格式

```json
{"id": 0, "action": "click", "description": "Single left Click", "start_time": 443521.70, "end_time": 443521.82, "target": {"value": "会议", "role_description": "文本", "mark": true}}
{"id": 1, "action": "click", "description": "Single left Click", "start_time": 443527.73, "end_time": 443527.82, "target": {"value": "预定会议", "role_description": "文本", "mark": true}}
```

### reduced_events_complete.jsonl 格式（包含坐标）

```json
{"id": 0, "action": "click", "coordinate": {"x": 462.92, "y": 746.86}, ...}
{"id": 1, "action": "click", "coordinate": {"x": 325.50, "y": 512.30}, ...}
```

## 输出数据格式

```json
{
  "task_meta": {
    "task_id": "2026-01-18_15-40-25_c4a9faf7-d148-451c-a142-a153516feceb",
    "app_context": "企业微信",
    "instruction": "在企业微信上预定一个2小时的会议",
    "natural_language_task": "在企业微信上预定一个2小时的会议",
    "status": {
      "completed": false,
      "difficulty": 3,
      "alignment_score": 7,
      "efficiency_score": 6
    }
  },
  "traj": [
    {
      "step_id": 0,
      "image": "action_000_click.png",
      "time_info": {
        "start_timestamp": 443521.701743541,
        "action_timestamp": 443521.76072464546,
        "end_timestamp": 443521.81970575
      },
      "value": {
        "observation": "当前屏幕显示企业微信主界面，位于某个聊天会话窗口中。左侧为会话列表，中间是聊天内容区域，顶部有企业微信的导航栏。界面尚未进入应用或工作台页面。",
        "planner_layer": {
          "intent": "进入企业微信的应用/工作台页面",
          "thought": "要预定会议，需要先从聊天界面进入工作台或应用入口，才能找到会议预定功能",
          "expectation": "界面从聊天窗口切换到企业微信的工作台/应用首页，显示各类应用图标"
        },
        "executor_layer": {
          "action_type": "Click",
          "action_description": "为了进入企业微信的工作台页面，我需要单击左侧导航栏中的“工作台/应用”入口",
          "parameters": {
            "coordinate_system": "absolute_xy",
            "coords": [
              462.921875,
              746.85546875
            ],
            "click_count": 1
          }
        },
        "grounding_layer": {
          "visual_feature": {}
        },
        "validation_layer": {
          "pre_wait": 0.5,
          "post_verification_rule": "界面不再显示聊天内容，而是显示包含多个应用卡片或图标的工作台页面",
          "reflection": "执行点击后，界面从聊天窗口切换为工作台首页，中央区域显示多个应用入口卡片，说明已成功进入应用/工作台页面",
          "step_correctness": {
            "is_correct": true,
            "is_redundant": false
          }
        }
      }
    }
  ]
}
```

## 配置说明

### 配置文件示例 (config.yaml)

```yaml
api:
  provider: internal
  model: api_azure_openai_gpt-5.2-chat-latest
  api_base: "http://trpc-gpt-eval.production.polaris:8080"  # 内部 API host
  api_user: "your-app-id"                                  # 内部 API user / APP_ID
  api_key: "your-app-key"                                  # 内部 API key / APP_KEY（请勿提交到仓库）
  max_tokens: 2000
  temperature: 0.3
  timeout: 60
  max_retries: 3
  retry_delay: 2.0

processing:
  batch_size: 1
  context_window: 3         # 提供给模型的历史步骤数
  include_raw_response: false
  save_intermediate: false
  skip_existing: true

output:
  format: json
  indent: 2
  ensure_ascii: false
  output_filename: trajectory_captioned.json
```

### 环境变量

| 变量名 | 说明 |
|--------|------|
| `INTERNAL_API_BASE` | 内部 API host（例如 `http://host:8080`） |
| `INTERNAL_API_USER` | 内部 API 的 user / APP_ID |
| `INTERNAL_API_KEY` | 内部 API 的 apikey / APP_KEY |
| `LLM_MODEL` | 模型标识（默认 `api_azure_openai_gpt-5.2-chat-latest`） |

## Prompt 风格

支持三种 Prompt 风格：

- `default` - 标准详细版，适合大多数场景
- `chinese` - 中文优化版，针对中文 GUI 优化
- `minimal` - 精简版，减少 token 消耗

```bash
uv run python -m demo_parser process "C:\Users\zihangjiang\workspace\Demo_parser\example" -i "在企业微信上预定一个2小时的会议" --prompt-style default
```

## 扩展开发

### 自定义 Prompt Builder

```python
from demo_parser.prompt_builder import PromptBuilder

class MyPromptBuilder(PromptBuilder):
    def build_system_prompt(self) -> str:
        return "你的自定义系统提示..."

    def build_user_prompt(self, instruction, action, metadata, step_id, total_steps, previous_steps=None) -> str:
        return "你的自定义用户提示..."

# 使用自定义 builder
processor = TrajectoryProcessor(prompt_builder=MyPromptBuilder())
```

### 自定义 Vision API Client

```python
from demo_parser.vision_api import VisionAPIClient

class MyVisionClient(VisionAPIClient):
    def call(self, system_prompt, user_prompt, images_base64):
        # 自定义 API 调用逻辑
        return {"observation": "...", ...}
```

## 模块结构

```
demo_parser/
├── __init__.py          # 模块入口
├── __main__.py          # CLI 入口点
├── config.py            # 配置管理
├── models.py            # Pydantic 数据模型
├── data_loader.py       # 数据加载
├── prompt_builder.py    # Prompt 构建
├── vision_api.py        # Vision API 封装
├── schema_converter.py  # Schema 转换
├── processor.py         # 主处理逻辑
├── main.py              # CLI 实现
└── requirements.txt     # 依赖
```

## 常见问题

### Q: API 调用失败怎么办？

A: 程序会自动重试 3 次（可配置）。如果仍然失败，该步骤会使用回退数据填充，并在 observation 中标记错误信息。

### Q: 如何减少 API 成本？

A:
1. 使用 `--prompt-style minimal` 减少 token
2. 降低 `context_window` 配置
3. 使用更便宜的模型

### Q: 支持哪些图片格式？

A: 目前支持 PNG 格式。图片会被转换为 base64 发送给 API。

## License

MIT
