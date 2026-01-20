# Trajectory Caption Generation 方案

## 1. 概述

本方案使用 GPT-5.1 (或兼容的 Vision API) 为 trajectory 中的每个 action 生成结构化的 caption，包括 observation、planner_layer、executor_layer 和 validation_layer。

## 2. 数据流

```
输入:
├── recording_folder/
│   ├── reduced_events_vis.jsonl         # 原始事件数据（坐标、时间、action类型等）
│   ├── metadata.json                    # 录制元数据
│   └── images/
│       ├── action_000_click.png         # 动作执行时的截图
│       ├── postaction_000_click.png     # 动作完成后的截图
│       └── ...
└── instruction                          # 任务指令（如"在企业微信上预定一个2小时的会议"）

输出:
└── output.json                          # 符合 schema.json 格式的完整 trajectory
```

## 3. 输出 Schema 结构

```json
{
  "task_meta": {
    "task_id": "uuid",
    "app_context": "应用名称",
    "instruction": "任务指令",
    "natural_language_task": "自然语言描述",
    "status": {
      "completed": true/false,
      "difficulty": 1-5,
      "alignment_score": 1-10,
      "efficiency_score": 1-10
    }
  },
  "traj": [
    {
      "step_id": 0,
      "image": "action_000_click.png",
      "time_info": {...},
      "value": {
        "observation": "...",
        "planner_layer": {...},
        "executor_layer": {...},
        "grounding_layer": {...},
        "validation_layer": {...}
      }
    }
  ]
}
```

## 4. GPT-5.1 Prompt 设计

### 4.1 System Prompt

```
你是一个专业的 GUI 操作标注助手。你的任务是分析用户的屏幕操作截图，并生成结构化的标注数据。

你会收到：
1. action 截图：执行动作时的屏幕状态
2. postaction 截图：动作完成后的屏幕状态
3. 整体任务指令
4. 当前动作的基本信息（动作类型、坐标、步骤序号等）

请根据这些信息生成详细的标注。
```

### 4.2 User Prompt 模板

```
## 任务指令
{instruction}

## 当前步骤信息
- 步骤序号: {step_id} / {total_steps}
- 动作类型: {action_type}
- 点击坐标: ({x}, {y})
- 屏幕分辨率: {screen_width} x {screen_height}

## 上下文
{previous_actions_summary}

请分析以下两张截图并生成标注：
- 第一张图: 执行动作时的屏幕状态
- 第二张图: 动作完成后的屏幕状态

请输出以下 JSON 格式的标注：

{
  "observation": "描述当前屏幕状态，包括可见的UI元素、窗口、按钮等",

  "planner_layer": {
    "intent": "这个动作的目的是什么",
    "thought": "为什么要执行这个动作，以及它在整体任务中的作用",
    "expectation": "执行这个动作后预期会发生什么"
  },

  "executor_layer": {
    "action_type": "{action_type}",
    "target_description": "点击目标的描述（按钮名称、图标、文字等）",
    "parameters": {
      "coordinate_system": "normalized_xy",
      "coords": [{normalized_x}, {normalized_y}],
      "click_count": 1
    },
    "executable_code": "pyautogui.click(x={normalized_x}, y={normalized_y})"
  },

  "grounding_layer": {
    "dom_selector": "可能的DOM选择器或UI层级路径",
    "visual_feature": {
      "text_content": "目标元素上的文字（如果有）",
      "icon_context": "图标类型描述（如果是图标）",
      "description": "目标元素的视觉描述"
    }
  },

  "validation_layer": {
    "pre_wait": 0.5,
    "post_verification_rule": "验证动作是否成功的规则",
    "reflection": "对比两张截图，描述动作执行后的实际变化",
    "step_correctness": {
      "is_correct": true/false,
      "is_redundant": true/false
    }
  }
}
```

## 5. 实现架构

### 5.1 模块划分

```
caption_generator/
├── __init__.py
├── main.py                 # 主入口
├── config.py              # 配置管理（API key, model settings）
├── data_loader.py         # 加载 recording 数据
├── prompt_builder.py      # 构建 GPT prompt
├── vision_api.py          # GPT-5.1 API 调用封装
├── schema_converter.py    # 将 API 输出转换为 schema.json 格式
└── utils.py               # 工具函数
```

### 5.2 核心流程

```python
# 伪代码
def process_recording(recording_path: str, instruction: str):
    # 1. 加载数据
    actions = load_reduced_events_vis(recording_path)
    metadata = load_metadata(recording_path)

    # 2. 初始化输出结构
    output = {
        "task_meta": build_task_meta(instruction, metadata),
        "traj": []
    }

    # 3. 遍历每个 action
    for i, action in enumerate(actions):
        # 加载图片
        action_img = load_image(f"action_{i:03d}_{action['action']}.png")
        postaction_img = load_image(f"postaction_{i:03d}_{action['action']}.png")

        # 构建 prompt
        prompt = build_prompt(
            instruction=instruction,
            step_id=i,
            total_steps=len(actions),
            action=action,
            metadata=metadata,
            previous_steps=output["traj"][-3:]  # 提供上下文
        )

        # 调用 GPT-5.1 Vision API
        response = call_vision_api(
            images=[action_img, postaction_img],
            prompt=prompt
        )

        # 解析响应并转换格式
        step_data = parse_and_convert(response, action, i)
        output["traj"].append(step_data)

    # 4. 保存结果
    save_output(output, recording_path)
    return output
```

## 6. API 调用设计

### 6.1 OpenAI 兼容接口

```python
import openai
import base64

def call_vision_api(images: list, prompt: str) -> dict:
    """
    调用 GPT-5.1 Vision API

    Args:
        images: [action_image_path, postaction_image_path]
        prompt: 完整的 prompt 文本

    Returns:
        解析后的 JSON 响应
    """
    client = openai.OpenAI(api_key=API_KEY)

    # 准备图片消息
    image_contents = []
    for img_path in images:
        with open(img_path, "rb") as f:
            base64_image = base64.b64encode(f.read()).decode('utf-8')
        image_contents.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{base64_image}",
                "detail": "high"
            }
        })

    response = client.chat.completions.create(
        model="gpt-5.1",  # 或你使用的模型
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *image_contents
                ]
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=2000
    )

    return json.loads(response.choices[0].message.content)
```

## 7. 配置文件设计

```yaml
# config.yaml
api:
  provider: "openai"  # 或 "azure", "anthropic" 等
  model: "gpt-5.1"
  api_key_env: "OPENAI_API_KEY"
  max_tokens: 2000
  temperature: 0.3

processing:
  batch_size: 5          # 并行处理数
  retry_attempts: 3
  retry_delay: 2

output:
  format: "json"
  include_raw_response: false
```

## 8. 使用方式

### 8.1 命令行

```bash
# 处理单个 recording
python -m caption_generator.main \
    --recording-path ./c4a9faf7-d148-451c-a142-a153516feceb \
    --instruction "在企业微信上预定一个2小时的会议" \
    --output ./output.json

# 批量处理
python -m caption_generator.main \
    --recordings-dir ./recordings \
    --instructions-file ./instructions.json \
    --output-dir ./outputs
```

### 8.2 Python API

```python
from caption_generator import process_recording

result = process_recording(
    recording_path="./c4a9faf7-d148-451c-a142-a153516feceb",
    instruction="在企业微信上预定一个2小时的会议"
)
```

## 9. 错误处理

1. **API 失败重试**: 自动重试 3 次，指数退避
2. **JSON 解析错误**: 提取 JSON 块或请求重新生成
3. **图片缺失**: 跳过该 step 并记录警告
4. **Rate Limit**: 自动等待并重试

## 10. 成本估算

假设每个 action 需要处理 2 张图片 + ~1000 tokens prompt：
- 输入: ~1500 tokens (文本) + 2 张高清图片 (~1700 tokens/张) ≈ 4900 tokens
- 输出: ~500 tokens

对于 8 个 actions 的 recording:
- 总输入: ~39,200 tokens
- 总输出: ~4,000 tokens

## 11. 实现状态

已完成实现，代码位于 `demo_parser/` 目录：

```
demo_parser/
├── __init__.py          # 模块入口，导出主要类
├── __main__.py          # 支持 python -m demo_parser 调用
├── config.py            # 配置管理（支持多 provider）
├── models.py            # Pydantic 数据模型
├── data_loader.py       # 录制数据加载
├── prompt_builder.py    # Prompt 构建（支持多种风格）
├── vision_api.py        # Vision API 调用（OpenAI/Azure/Anthropic/Custom）
├── schema_converter.py  # 输出格式转换
├── processor.py         # 主处理逻辑
├── main.py              # CLI 入口
└── requirements.txt     # 依赖
```

## 12. 快速开始

### 安装依赖

```bash
cd demo_parser
pip install -r requirements.txt
```

### 命令行使用

```bash
# 设置 API key
export OPENAI_API_KEY="your-api-key"

# 处理录制
python -m demo_parser process \
    ./c4a9faf7-d148-451c-a142-a153516feceb \
    -i "在企业微信上预定一个2小时的会议" \
    --model gpt-4o

# 验证数据完整性
python -m demo_parser validate ./c4a9faf7-d148-451c-a142-a153516feceb

# 查看录制信息
python -m demo_parser info ./c4a9faf7-d148-451c-a142-a153516feceb
```

### Python API 使用

```python
from demo_parser import TrajectoryProcessor, Config

# 使用默认配置
processor = TrajectoryProcessor()

# 处理录制
output = processor.process_recording(
    recording_path="./c4a9faf7-d148-451c-a142-a153516feceb",
    instruction="在企业微信上预定一个2小时的会议",
)

# 保存结果
output.save("output.json")

# 或者一步完成
processor.process_and_save(
    recording_path="./c4a9faf7-d148-451c-a142-a153516feceb",
    instruction="在企业微信上预定一个2小时的会议",
    output_path="output.json",
)
```

### 自定义配置

```python
from demo_parser import Config, TrajectoryProcessor
from demo_parser.config import APIProvider

config = Config()
config.api.provider = APIProvider.OPENAI
config.api.model = "gpt-4o"
config.api.api_key = "your-api-key"
config.processing.context_window = 5  # 提供更多历史上下文

processor = TrajectoryProcessor(config=config)
```

## 13. 下一步优化

1. [ ] 添加异步并行处理支持
2. [ ] 测试 prompt 效果并迭代优化
3. [ ] 添加批量录制处理功能
4. [ ] 添加结果校验和人工审核流程
5. [ ] 添加单元测试
