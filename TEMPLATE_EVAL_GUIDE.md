# 使用 DeepSeek API 和 LLaMA-Factory Template 进行评测

## 📋 概述

这个增强版评测工具支持：
- ✅ DeepSeek API 调用（包括 deepseek-chat, deepseek-v3 等模型）
- ✅ LLaMA-Factory Template 系统（如 midasbuy-intent, qwen 等）
- ✅ 自定义系统消息
- ✅ 完全兼容原项目的评测指标计算

## 🚀 快速开始

### 1. 使用 midasbuy-intent 模板评测

```bash
python scripts/eval_deepseek_api_with_template.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --model deepseek-chat \
    --output_dir ./eval_results \
    --max_samples 100
```

### 2. 使用 DeepSeek-V3 模型

```bash
python scripts/eval_deepseek_api_with_template.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --model deepseek-v3 \
    --output_dir ./eval_results/deepseek_v3 \
    --max_samples 100
```

## 🎯 Template 系统说明

### 什么是 Template？

LLaMA-Factory 的 Template 系统定义了如何格式化对话消息。每个 template 包含：

1. **format_user**: 用户消息格式
2. **format_assistant**: 助手消息格式
3. **format_system**: 系统消息格式
4. **default_system**: 默认系统提示词
5. **stop_words**: 停止词列表

### midasbuy-intent 模板说明

这是一个专门为 Midasbuy 平台客服设计的模板：

**格式示例**：
```
<|im_start|>system
你是一名专业的Midasbuy平台智能客服助手Mira，专注于解决用户关于活动、订单、平台使用的问题...
<|im_end|>
<|im_start|>user
用户的问题
<|im_end|>
<|im_start|>assistant
助手的回答<|im_end|>
```

**默认系统消息**（可通过 `--system_message` 覆盖）：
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
1. 上下文维护：识别指代关系...
2. 意图切换检测：当用户明显切换话题...
3. 模糊处理：当意图置信度低于0.7...
4. 实体提取：实时捕获并记录 game_name, app_id, trans_id, err_code 等参数...
```

## 📝 参数详解

### 必需参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--api_key` | DeepSeek API 密钥 | `sk-xxx` |
| `--dataset_path` | 数据集路径 | `data/alpaca_zh_demo.json` |

### 核心参数

| 参数 | 说明 | 默认值 | 示例 |
|------|------|--------|------|
| `--model` | 模型名称 | `deepseek-chat` | `deepseek-v3` |
| `--template` | 模板名称 | `None` | `midasbuy-intent` |
| `--system_message` | 自定义系统消息 | `None` | "你是一个AI助手" |
| `--output_dir` | 输出目录 | `./eval_results` | `./my_eval` |

### 生成参数

| 参数 | 说明 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `--temperature` | 生成温度 | `0.7` | `0.3-0.9` |
| `--max_tokens` | 最大生成长度 | `2048` | `512-4096` |
| `--max_samples` | 最大样本数 | `None`(全部) | `10-1000` |

### API 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--base_url` | API 端点 | `https://api.deepseek.com` |

## 🔍 查看可用模板

运行以下命令查看所有可用模板：

```python
python -c "
from src.llamafactory.data.template import TEMPLATES
print('可用模板数量:', len(TEMPLATES))
print('模板列表:')
for name in sorted(TEMPLATES.keys()):
    template = TEMPLATES[name]
    system_preview = template.default_system[:50] + '...' if template.default_system else 'None'
    print(f'  - {name:20s} | 系统消息: {system_preview}')
"
```

常用模板：
- `midasbuy-intent` - Midasbuy 客服意图识别模板
- `qwen` - Qwen 模型标准模板
- `chatglm3` - ChatGLM3 模型模板
- `llama3` - Llama3 模型模板
- `default` - 默认模板
- `empty` - 空模板（无特殊格式）

## 💡 使用场景

### 场景1: 评测 Midasbuy 客服模型

```bash
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/midasbuy_customer_service.json \
    --template midasbuy-intent \
    --model deepseek-v3 \
    --output_dir ./eval_results/midasbuy_cs \
    --temperature 0.3 \
    --max_samples 500
```

### 场景2: 比较不同模板的效果

```bash
# 使用 midasbuy-intent 模板
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/test_data.json \
    --template midasbuy-intent \
    --output_dir ./eval_results/template_midasbuy \
    --max_samples 100

# 使用 qwen 模板
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/test_data.json \
    --template qwen \
    --output_dir ./eval_results/template_qwen \
    --max_samples 100

# 不使用模板
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/test_data.json \
    --output_dir ./eval_results/no_template \
    --max_samples 100

# 比较结果
echo "Midasbuy Template:" && cat eval_results/template_midasbuy/predict_results.json
echo "Qwen Template:" && cat eval_results/template_qwen/predict_results.json
echo "No Template:" && cat eval_results/no_template/predict_results.json
```

### 场景3: 覆盖默认系统消息

```bash
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --system_message "你是一个测试版本的客服助手，请简短回答。" \
    --output_dir ./eval_results/custom_system \
    --max_samples 50
```

### 场景4: 使用不同 DeepSeek 模型

```bash
# DeepSeek Chat
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/test.json \
    --model deepseek-chat \
    --template midasbuy-intent \
    --output_dir ./eval_results/deepseek_chat

# DeepSeek V3（支持更长上下文）
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/test.json \
    --model deepseek-v3 \
    --template midasbuy-intent \
    --output_dir ./eval_results/deepseek_v3
```

## 📊 输出文件说明

评测完成后会生成三个文件：

### 1. `predict_results.json` - 评测指标
```json
{
  "predict_bleu-4": 45.23,
  "predict_rouge-1": 67.89,
  "predict_rouge-2": 54.32,
  "predict_rouge-l": 71.45,
  "predict_model_preparation_time": 0.0001,
  "predict_runtime": 123.45,
  "predict_samples_per_second": 0.81,
  "predict_steps_per_second": 0.81
}
```

### 2. `eval_config.json` - 评测配置
```json
{
  "model": "deepseek-v3",
  "template": "midasbuy-intent",
  "system_message": null,
  "temperature": 0.7,
  "max_tokens": 2048,
  "num_samples": 100
}
```

### 3. `generated_predictions.jsonl` - 详细预测
每行一个 JSON 对象：
```json
{
  "prompt": "<|im_start|>system\n你是一名专业的...<|im_end|>\n<|im_start|>user\n...",
  "predict": "模型生成的回答",
  "label": "参考答案"
}
```

## 🔧 高级用法

### 1. 创建自定义数据集

创建符合格式的 JSON 文件：

```json
[
  {
    "instruction": "用户询问订单状态",
    "input": "我的订单怎么还没到账？订单号是12345",
    "output": "您好，我来帮您查询订单状态。请稍等..."
  },
  {
    "messages": [
      {"role": "user", "content": "有什么活动吗？"},
      {"role": "assistant", "content": "目前有以下活动..."}
    ]
  }
]
```

### 2. 批量评测脚本

```bash
#!/bin/bash
export DEEPSEEK_API_KEY="sk-xxx"

# 定义要测试的模板列表
templates=("midasbuy-intent" "qwen" "default")

for template in "${templates[@]}"; do
    echo "评测模板: $template"
    python scripts/eval_deepseek_api_with_template.py \
        --api_key $DEEPSEEK_API_KEY \
        --dataset_path data/test_data.json \
        --template $template \
        --output_dir ./eval_results/compare_$template \
        --max_samples 50
done

# 汇总结果
echo -e "\n评测结果汇总:"
for template in "${templates[@]}"; do
    echo -e "\n=== $template ==="
    cat ./eval_results/compare_$template/predict_results.json
done
```

### 3. Python 代码调用

```python
from scripts.eval_deepseek_api_with_template import evaluate

# 基本评测
results = evaluate(
    api_key="sk-xxx",
    dataset_path="data/alpaca_zh_demo.json",
    template="midasbuy-intent",
    model="deepseek-v3",
    output_dir="./eval_results",
    max_samples=100
)

print(f"BLEU-4: {results['predict_bleu-4']:.2f}")
print(f"ROUGE-L: {results['predict_rouge-l']:.2f}")

# 使用自定义系统消息
results = evaluate(
    api_key="sk-xxx",
    dataset_path="data/test.json",
    template="midasbuy-intent",
    system_message="你是一个简洁的AI助手",
    model="deepseek-chat",
    output_dir="./eval_results/custom"
)
```

## ⚙️ Template vs 标准格式对比

| 特性 | 使用 Template | 不使用 Template |
|------|--------------|----------------|
| **Prompt 格式** | 按模板定义格式化 | 标准 OpenAI 格式 |
| **系统消息** | 使用模板默认值 | 可自定义 |
| **停止词** | 模板定义的停止词 | 默认停止词 |
| **适用场景** | 特定领域/任务 | 通用任务 |
| **兼容性** | 需要 LLaMA-Factory | 完全兼容 |

**示例对比**：

使用 midasbuy-intent 模板：
```
<|im_start|>system
你是一名专业的Midasbuy平台智能客服助手Mira...<|im_end|>
<|im_start|>user
我的订单怎么还没到账？<|im_end|>
<|im_start|>assistant
```

不使用模板（标准格式）：
```json
[
  {"role": "user", "content": "我的订单怎么还没到账？"}
]
```

## 🐛 故障排查

### 问题1: 模板不存在

**错误信息**：
```
⚠️  模板 'xxx' 不存在
```

**解决方案**：
1. 检查模板名称拼写
2. 运行 `python -c "from src.llamafactory.data.template import TEMPLATES; print(list(TEMPLATES.keys()))"` 查看可用模板
3. 如果模板确实不存在，不指定 `--template` 参数使用标准格式

### 问题2: 导入 Template 失败

**错误信息**：
```
⚠️  无法导入 LLaMA-Factory template 系统
```

**解决方案**：
1. 确保在 LLaMA-Factory 项目根目录运行
2. 检查 `src/llamafactory/data/template.py` 文件是否存在
3. 如果导入失败，脚本会自动降级为简单格式化

### 问题3: API 调用失败

**错误信息**：
```
API 调用失败: ...
```

**解决方案**：
1. 检查 API Key 是否正确
2. 检查网络连接
3. 确认模型名称是否正确（deepseek-chat, deepseek-v3 等）
4. 检查是否超过 API 限流

### 问题4: 评测结果为 0

**可能原因**：
1. 数据集没有标签字段
2. 生成的回答为空
3. 格式不匹配

**解决方案**：
查看 `generated_predictions.jsonl` 文件，检查预测内容和标签

## 📚 相关文档

- [快速开始](QUICKSTART_EVAL.md)
- [完整评测指南](EVAL_GUIDE.md)
- [LLaMA-Factory Template 源码](src/llamafactory/data/template.py)
- [DeepSeek API 文档](https://platform.deepseek.com/api-docs/)

## 🎓 最佳实践

1. **选择合适的模板**：根据你的任务类型选择模板
   - 客服对话：`midasbuy-intent`
   - 通用对话：`qwen`, `default`
   - 特定模型：使用对应模型的模板

2. **调整温度参数**：
   - 需要稳定输出：`temperature=0.3`
   - 需要创造性：`temperature=0.7-0.9`

3. **小规模测试**：先用 `--max_samples 10` 测试，确认配置正确后再全量评测

4. **保存配置**：每次评测都会保存 `eval_config.json`，方便复现

5. **比较实验**：使用不同模板/参数进行对比实验，找到最佳配置

---

**开发者**: 基于 LLaMA-Factory 项目开发  
**版本**: 2.0.0（支持 Template）  
**最后更新**: 2025-01-19
