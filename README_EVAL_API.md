# LLaMA-Factory 评测工具：DeepSeek API 版本

## 📋 项目评测流程分析总结

### 1. 原始评测架构

LLaMA-Factory 项目通过以下流程生成 `predict_results.json`：

```
数据加载 → 模型推理 → 生成预测 → 计算指标 → 保存结果
    ↓           ↓           ↓          ↓          ↓
Dataset → Trainer.predict() → predictions → ComputeSimilarity → predict_results.json
```

**核心文件**：
- `src/llamafactory/train/sft/workflow.py`: 评测工作流
- `src/llamafactory/train/sft/trainer.py`: 保存预测结果
- `src/llamafactory/train/sft/metric.py`: 计算 BLEU 和 ROUGE 指标
- `scripts/eval_bleu_rouge.py`: 后处理评测脚本

**评测指标计算**（来自 `metric.py` 的 `ComputeSimilarity` 类）：
```python
# 使用 jieba 分词
hypothesis = list(jieba.cut(predict))
reference = list(jieba.cut(label))

# 计算 ROUGE (rouge-1, rouge-2, rouge-l)
rouge = Rouge()
scores = rouge.get_scores(" ".join(hypothesis), " ".join(reference))

# 计算 BLEU-4
bleu_score = sentence_bleu([list(label)], list(predict), 
                          smoothing_function=SmoothingFunction().method3)

# 转换为百分比
result = {
    "bleu-4": round(bleu_score * 100, 4),
    "rouge-1": round(scores["rouge-1"]["f"] * 100, 4),
    "rouge-2": round(scores["rouge-2"]["f"] * 100, 4),
    "rouge-l": round(scores["rouge-l"]["f"] * 100, 4),
}
```

**输出格式**：
```json
{
    "predict_bleu-4": 86.55028125,
    "predict_rouge-1": 89.5710734375,
    "predict_rouge-2": 87.8699796875,
    "predict_rouge-l": 92.48537265625001,
    "predict_model_preparation_time": 0.0028,
    "predict_runtime": 252.959,
    "predict_samples_per_second": 0.506,
    "predict_steps_per_second": 0.253
}
```

### 2. 新增：DeepSeek API 评测工具

基于以上分析，我创建了 `scripts/eval_deepseek_api.py`，实现了**完全相同的评测流程和指标计算方法**，但使用 API 调用代替本地模型推理。

## 🚀 快速开始

### 步骤 1: 安装依赖

```bash
pip install openai jieba rouge-chinese nltk fire datasets tqdm
```

或使用项目已有的依赖：

```bash
pip install -e ".[metrics]"  # 安装 LLaMA-Factory 的评测依赖
pip install openai fire      # 额外安装 API 相关依赖
```

### 步骤 2: 获取 API Key

访问 [DeepSeek 开放平台](https://platform.deepseek.com/) 获取 API Key。

### 步骤 3: 运行评测

```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results \
    --max_samples 100
```

### 步骤 4: 查看结果

```bash
# 查看评测指标
cat eval_results/predict_results.json

# 查看详细预测
head -n 3 eval_results/generated_predictions.jsonl
```

## 📁 新增文件说明

| 文件 | 说明 |
|------|------|
| `scripts/eval_deepseek_api.py` | **核心评测脚本**，使用 DeepSeek API 进行评测 |
| `EVAL_GUIDE.md` | **完整评测指南**，包含原理分析和详细用法 |
| `QUICKSTART_EVAL.md` | **快速开始文档**，最简使用说明 |
| `eval_config_example.sh` | **示例配置脚本**，包含多个评测案例 |
| `test_eval.py` | **测试脚本**，验证评测工具功能 |
| `README_EVAL_API.md` | 本文件，总览文档 |

## 📊 支持的数据格式

工具自动识别以下数据格式（与 LLaMA-Factory 保持一致）：

### 1. Alpaca 格式
```json
{
    "instruction": "将以下句子翻译成英文",
    "input": "你好世界",
    "output": "Hello world"
}
```

### 2. ShareGPT 格式 (messages)
```json
{
    "messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
    ]
}
```

### 3. ShareGPT 格式 (conversations)
```json
{
    "conversations": [
        {"from": "human", "value": "你好"},
        {"from": "gpt", "value": "你好！有什么可以帮助你的吗？"}
    ]
}
```

### 4. Prompt-Response 格式
```json
{
    "prompt": "解释深度学习",
    "response": "深度学习是机器学习的一个子领域"
}
```

## 🔧 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--api_key` | DeepSeek API 密钥 | **必需** |
| `--dataset_path` | 本地数据集路径 | None |
| `--dataset_name` | HuggingFace 数据集名称 | None |
| `--output_dir` | 结果保存目录 | `./eval_results` |
| `--model` | 模型名称 | `deepseek-chat` |
| `--max_samples` | 最大评测样本数 | None (全部) |
| `--temperature` | 生成温度 | 0.7 |
| `--max_tokens` | 最大生成长度 | 2048 |
| `--base_url` | API base URL | `https://api.deepseek.com` |

## 📈 评测指标说明

### BLEU-4
- **含义**: 评估生成文本与参考文本的 4-gram 重叠度
- **范围**: 0-100，越高越好
- **适用**: 机器翻译、文本生成

### ROUGE-1/2/L
- **含义**: 评估生成文本与参考文本的召回率
  - ROUGE-1: 单词级别
  - ROUGE-2: 双词组级别
  - ROUGE-L: 最长公共子序列
- **范围**: 0-100，越高越好
- **适用**: 文本摘要、对话生成

### 性能指标
- `predict_runtime`: 总评测时间（秒）
- `predict_samples_per_second`: 吞吐量
- `predict_model_preparation_time`: 模型准备时间

## 💡 使用示例

### 示例 1: 评测中文数据集

```bash
python scripts/eval_deepseek_api.py \
    --api_key sk-xxx \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results/alpaca_zh \
    --max_samples 100
```

### 示例 2: 评测英文数据集

```bash
python scripts/eval_deepseek_api.py \
    --api_key sk-xxx \
    --dataset_path data/alpaca_en_demo.json \
    --output_dir ./eval_results/alpaca_en \
    --max_samples 50
```

### 示例 3: 使用 HuggingFace 数据集

```bash
python scripts/eval_deepseek_api.py \
    --api_key sk-xxx \
    --dataset_name llamafactory/alpaca_zh \
    --output_dir ./eval_results/hf_dataset \
    --max_samples 100
```

### 示例 4: 批量评测

```bash
#!/bin/bash
export DEEPSEEK_API_KEY="sk-xxx"

for dataset in data/alpaca_zh_demo.json data/alpaca_en_demo.json; do
    name=$(basename $dataset .json)
    python scripts/eval_deepseek_api.py \
        --api_key $DEEPSEEK_API_KEY \
        --dataset_path $dataset \
        --output_dir ./eval_results/$name \
        --max_samples 50
done
```

### 示例 5: Python 代码调用

```python
from scripts.eval_deepseek_api import evaluate

results = evaluate(
    api_key="sk-xxx",
    dataset_path="data/alpaca_zh_demo.json",
    output_dir="./eval_results",
    max_samples=100,
    temperature=0.7
)

print(f"BLEU-4: {results['predict_bleu-4']:.2f}")
print(f"ROUGE-L: {results['predict_rouge-l']:.2f}")
```

## 🔍 结果分析

评测完成后，会生成两个文件：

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

### 2. `generated_predictions.jsonl` - 详细预测

每行一个 JSON 对象：
```json
{
    "prompt": "[{\"role\": \"user\", \"content\": \"你好\"}]",
    "predict": "你好！有什么可以帮助你的吗？",
    "label": "你好！我能为你做什么？"
}
```

## 🆚 对比：本地模型 vs API 评测

| 特性 | 本地模型评测 | DeepSeek API 评测 |
|------|------------|------------------|
| **硬件要求** | 需要 GPU | 只需网络连接 |
| **部署难度** | 较高 | 很低 |
| **评测速度** | 取决于硬件 | 取决于 API 限流 |
| **成本** | 硬件成本 | 按 token 计费 |
| **灵活性** | 完全控制 | 受 API 限制 |
| **适用场景** | 大规模评测 | 快速验证、小规模评测 |
| **评测指标** | ✅ BLEU-4, ROUGE | ✅ BLEU-4, ROUGE（完全相同） |

## 🛠️ 测试工具

运行测试脚本验证功能（需要先安装依赖）：

```bash
python test_eval.py
```

测试内容：
- ✅ 指标计算函数
- ✅ 数据格式转换
- ✅ 数据集加载
- ✅ 端到端流程模拟

## 📚 文档导航

- **快速上手**: [QUICKSTART_EVAL.md](QUICKSTART_EVAL.md)
- **完整指南**: [EVAL_GUIDE.md](EVAL_GUIDE.md)
- **示例脚本**: [eval_config_example.sh](eval_config_example.sh)
- **核心代码**: [scripts/eval_deepseek_api.py](scripts/eval_deepseek_api.py)

## ❓ 常见问题

### Q1: 评测结果与本地模型不一致？

A: 这是正常的，因为：
1. DeepSeek API 使用的是不同的模型
2. 评测的是模型性能，不是工具准确性
3. 指标计算方法完全一致，差异来自模型本身

### Q2: 如何降低评测成本？

A: 
- 使用 `--max_samples` 限制样本数
- 减少 `--max_tokens` 限制生成长度
- 批量评测时使用较小的测试集

### Q3: 支持其他 API 吗？

A: 可以！修改 `base_url` 参数即可：
```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_KEY \
    --base_url https://api.openai.com/v1 \  # OpenAI API
    --model gpt-3.5-turbo \
    --dataset_path data/alpaca_zh_demo.json
```

### Q4: 如何添加自定义评测指标？

A: 编辑 `scripts/eval_deepseek_api.py` 中的 `compute_metrics` 函数，添加你的指标计算逻辑。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

Apache License 2.0（与 LLaMA-Factory 项目保持一致）

---

**开发者**: 基于 LLaMA-Factory 项目评测模块开发  
**版本**: 1.0.0  
**最后更新**: 2025-01-19
