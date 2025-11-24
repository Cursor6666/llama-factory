# Template 评测工具 - 快速开始指南

## ✅ 已解决：Template 导入问题

脚本现在内置了 `midasbuy-intent`, `qwen`, `default` 三个常用模板，**无需安装完整的 LLaMA-Factory 依赖即可使用**！

## 🚀 快速开始

### 1. 使用 midasbuy-intent 模板评测

```bash
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/intent-new_sharegpt.json \
    --output_dir ./eval_results \
    --max_samples 100
```

### 2. 使用 DeepSeek-V3 模型

```bash
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --model deepseek-v3 \
    --dataset_path data/intent-new_sharegpt.json \
    --output_dir ./eval_results/deepseek_v3 \
    --max_samples 100
```

### 3. 查看结果

```bash
# 评测指标
cat eval_results/predict_results.json

# 评测配置
cat eval_results/eval_config.json

# 详细预测（前3条）
head -3 eval_results/generated_predictions.jsonl | jq .
```

## 📊 输出示例

### predict_results.json
```json
{
  "predict_bleu-4": 87.9975,
  "predict_rouge-1": 89.77305000000001,
  "predict_rouge-2": 85.41069999999999,
  "predict_rouge-l": 93.8345,
  "predict_model_preparation_time": 0.0,
  "predict_runtime": 12.6616,
  "predict_samples_per_second": 0.158,
  "predict_steps_per_second": 0.158
}
```

### eval_config.json
```json
{
  "model": "deepseek-chat",
  "template": "midasbuy-intent",
  "system_message": null,
  "temperature": 0.7,
  "max_tokens": 2048,
  "num_samples": 2
}
```

### generated_predictions.jsonl
每行一个 JSON 对象，包含：
- `prompt`: 格式化后的完整 prompt（包含系统消息）
- `predict`: 模型生成的回答
- `label`: 参考答案

## 🎯 内置模板说明

### 1. midasbuy-intent
专为 Midasbuy 客服意图识别设计的模板。

**格式示例**：
```
<|im_start|>system
你是一名专业的Midasbuy平台智能客服助手Mira...
<|im_end|>
<|im_start|>user
用户的问题
<|im_end|>
<|im_start|>assistant
```

**默认系统消息**：
```
你是一名专业的Midasbuy平台智能客服助手Mira，专注于解决用户关于活动、订单、平台使用的问题。
请根据对话历史和当前查询准确识别用户意图，并处理多轮对话中的上下文维护和意图切换。

意图分类与识别原则：
1. 活动推荐：用户询问当前可参与的优惠、折扣或充值活动...
2. 支付订单客诉：用户反馈订单问题，如未到账、退款、查询记录等...
3. 帮助中心：用户咨询账户、支付、积分、错误码查询或功能使用等问题...
4. 闲聊：非业务相关对话，如问候、无关话题或测试输入...
5. 商品推荐：查询当前游戏/Midas平台的游戏币充值档位推荐...

多轮对话处理机制：
1. 上下文维护：识别指代关系（如'这个'、'那个'、'上次的活动'）...
2. 意图切换检测：当用户明显切换话题...
3. 模糊处理：当意图置信度低于0.7或缺失关键实体时，触发 fallback=1...
4. 实体提取：实时捕获并记录 game_name, app_id, trans_id, err_code 等参数...
```

### 2. qwen
Qwen 模型标准模板。

**格式示例**：
```
<|im_start|>system
You are a helpful assistant.
<|im_end|>
<|im_start|>user
用户的问题
<|im_end|>
<|im_start|>assistant
```

### 3. default
基础默认模板。

**格式示例**：
```
### Instruction:
用户的问题

### Response:
```

## 💡 高级用法

### 1. 自定义系统消息（覆盖模板默认值）

```bash
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --system_message "你是一个测试版客服助手" \
    --api_key YOUR_API_KEY \
    --dataset_path data/test.json \
    --max_samples 50
```

### 2. 不使用模板（标准 API 格式）

```bash
python scripts/eval_deepseek_api_with_template.py \
    --api_key YOUR_API_KEY \
    --dataset_path data/test.json \
    --max_samples 50
# 不指定 --template 参数即可
```

### 3. 比较不同模板效果

```bash
#!/bin/bash
export API_KEY="YOUR_DEEPSEEK_API_KEY"

# 使用 midasbuy-intent 模板
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --api_key $API_KEY \
    --dataset_path data/test.json \
    --output_dir ./eval_results/midasbuy \
    --max_samples 100

# 使用 qwen 模板
python scripts/eval_deepseek_api_with_template.py \
    --template qwen \
    --api_key $API_KEY \
    --dataset_path data/test.json \
    --output_dir ./eval_results/qwen \
    --max_samples 100

# 不使用模板
python scripts/eval_deepseek_api_with_template.py \
    --api_key $API_KEY \
    --dataset_path data/test.json \
    --output_dir ./eval_results/no_template \
    --max_samples 100

# 比较结果
echo "Midasbuy Template:"
cat eval_results/midasbuy/predict_results.json
echo -e "\nQwen Template:"
cat eval_results/qwen/predict_results.json
echo -e "\nNo Template:"
cat eval_results/no_template/predict_results.json
```

### 4. 使用不同 DeepSeek 模型

```bash
# DeepSeek Chat
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --model deepseek-chat \
    --api_key $API_KEY \
    --dataset_path data/test.json \
    --output_dir ./eval_results/chat

# DeepSeek V3
python scripts/eval_deepseek_api_with_template.py \
    --template midasbuy-intent \
    --model deepseek-v3 \
    --api_key $API_KEY \
    --dataset_path data/test.json \
    --output_dir ./eval_results/v3
```

## 📝 支持的数据格式

脚本自动识别以下格式：

### 1. ShareGPT 格式 (messages)
```json
{
    "messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"}
    ]
}
```

### 2. ShareGPT 格式 (conversations)
```json
{
    "conversations": [
        {"from": "human", "value": "你好"},
        {"from": "gpt", "value": "你好！"}
    ]
}
```

### 3. Alpaca 格式
```json
{
    "instruction": "将以下句子翻译成英文",
    "input": "你好世界",
    "output": "Hello world"
}
```

### 4. Prompt-Response 格式
```json
{
    "prompt": "解释深度学习",
    "response": "深度学习是..."
}
```

## 🔧 参数完整列表

| 参数 | 说明 | 默认值 | 必需 |
|------|------|--------|------|
| `--api_key` | DeepSeek API 密钥 | - | ✅ |
| `--dataset_path` | 数据集文件路径 | - | ✅ |
| `--template` | 模板名称 | `None` | ❌ |
| `--model` | 模型名称 | `deepseek-chat` | ❌ |
| `--system_message` | 自定义系统消息 | `None` | ❌ |
| `--output_dir` | 输出目录 | `./eval_results` | ❌ |
| `--max_samples` | 最大样本数 | `None`(全部) | ❌ |
| `--temperature` | 生成温度 | `0.7` | ❌ |
| `--max_tokens` | 最大生成长度 | `2048` | ❌ |

## ❓ 常见问题

### Q1: 为什么显示"无法导入完整 LLaMA-Factory template 系统"？

A: 这是正常的！脚本内置了常用模板，不需要安装完整依赖即可使用。如果你看到：
```
⚠️  无法导入完整 LLaMA-Factory template 系统: No module named 'peft'
✅ 使用内置模板: ['midasbuy-intent', 'qwen', 'default']
```
说明内置模板已经可以使用，不影响功能。

### Q2: 如何查看 prompt 是否正确格式化？

A: 查看 `generated_predictions.jsonl` 文件中的 `prompt` 字段：
```bash
head -1 eval_results/generated_predictions.jsonl | jq .prompt
```

### Q3: 评测结果很低怎么办？

A: 检查以下几点：
1. 数据集是否包含正确的标签（label/output/response 字段）
2. 模板是否适合你的任务
3. 温度参数是否合适（降低温度可以提高一致性）
4. 查看 `generated_predictions.jsonl` 确认生成质量

### Q4: 可以添加自己的模板吗？

A: 可以！在脚本中的 `BUILTIN_TEMPLATES` 字典添加你的模板：
```python
BUILTIN_TEMPLATES = {
    "my-template": {
        "format_user": "User: {content}\n",
        "format_assistant": "Assistant: {content}\n",
        "format_system": "System: {content}\n",
        "default_system": "你是一个AI助手",
        "stop_words": []
    },
    # ... 其他模板
}
```

## 📚 相关文档

- [完整 Template 评测指南](TEMPLATE_EVAL_GUIDE.md)
- [基础评测指南](EVAL_GUIDE.md)
- [快速开始](QUICKSTART_EVAL.md)

---

**提示**: 如果遇到任何问题，欢迎查看详细文档或提 Issue！

**最后更新**: 2025-01-19
