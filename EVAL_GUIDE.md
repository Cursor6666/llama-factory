# LLaMA-Factory 评测流程说明

## 项目原始评测流程分析

### 1. 评测架构概述

LLaMA-Factory 支持两种主要的评测方式：

#### 1.1 基准测试评测 (`evaluator.py`)
- 用于标准化基准测试（如 MMLU、C-Eval 等）
- 位置：`src/llamafactory/eval/evaluator.py`
- 特点：选择题形式，计算准确率

#### 1.2 生成式评测 (`sft/trainer.py`)
- 用于生成任务的评测（对话、摘要等）
- 位置：`src/llamafactory/train/sft/trainer.py` 和 `metric.py`
- 特点：生成文本，计算 BLEU 和 ROUGE 指标

### 2. 生成式评测详细流程

#### 2.1 核心组件

**训练/评测工作流** (`src/llamafactory/train/sft/workflow.py`):
```python
if training_args.do_predict:
    predict_results = trainer.predict(
        dataset_module["eval_dataset"], 
        metric_key_prefix="predict", 
        **gen_kwargs
    )
    trainer.log_metrics("predict", predict_results.metrics)
    trainer.save_metrics("predict", predict_results.metrics)  # 生成 predict_results.json
    trainer.save_predictions(dataset_module["eval_dataset"], predict_results, ...)
```

**指标计算** (`src/llamafactory/train/sft/metric.py`):
- `ComputeSimilarity`: 计算 BLEU-4 和 ROUGE (rouge-1, rouge-2, rouge-l)
- `ComputeAccuracy`: 计算准确率

**结果保存** (`src/llamafactory/train/sft/trainer.py`):
```python
def save_predictions(self, dataset, predict_results, skip_special_tokens=True):
    # 保存到 generated_predictions.jsonl
    # 格式: {"prompt": ..., "predict": ..., "label": ...}
```

#### 2.2 评测指标

生成的 `predict_results.json` 包含以下字段：

```json
{
    "predict_bleu-4": 86.55028125,           // BLEU-4 分数
    "predict_rouge-1": 89.5710734375,        // ROUGE-1 F1 分数
    "predict_rouge-2": 87.8699796875,        // ROUGE-2 F1 分数
    "predict_rouge-l": 92.48537265625001,    // ROUGE-L F1 分数
    "predict_model_preparation_time": 0.0028, // 模型准备时间
    "predict_runtime": 252.959,               // 总运行时间
    "predict_samples_per_second": 0.506,      // 每秒处理样本数
    "predict_steps_per_second": 0.253         // 每秒步数
}
```

**指标计算细节** (来自 `metric.py`):
1. 使用 `jieba` 进行中文分词
2. 使用 `rouge-chinese` 库计算 ROUGE 指标
3. 使用 `nltk` 的 `sentence_bleu` 计算 BLEU-4 分数
4. 所有分数都转换为百分比（×100）

#### 2.3 运行评测的方式

**方式1: 命令行训练时评测**
```bash
llamafactory-cli train \
    --model_name_or_path path/to/model \
    --dataset your_dataset \
    --do_predict true \
    --predict_with_generate true \
    --output_dir ./output
```

**方式2: 使用脚本后处理**
如果已有预测文件，使用 `scripts/eval_bleu_rouge.py`:
```bash
python scripts/eval_bleu_rouge.py generated_predictions.jsonl
```

这会读取 JSONL 格式的预测文件并计算指标。

---

## 使用 DeepSeek API 进行评测

### 1. 安装依赖

```bash
pip install openai jieba rouge-chinese nltk fire datasets
```

### 2. 准备数据集

#### 2.1 使用项目内置数据集

项目包含多个演示数据集，在 `data/` 目录下：
- `alpaca_zh_demo.json`: 中文 Alpaca 格式数据
- `alpaca_en_demo.json`: 英文 Alpaca 格式数据
- `dpo_zh_demo.json`: 中文 ShareGPT 格式数据

#### 2.2 ShareGPT 格式数据集

可以在 `data/dataset_info.json` 中配置自己的 ShareGPT 数据集。支持的格式：

**格式1: messages 字段**
```json
{
    "messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
    ]
}
```

**格式2: conversations 字段**
```json
{
    "conversations": [
        {"from": "human", "value": "你好"},
        {"from": "gpt", "value": "你好！有什么可以帮助你的吗？"}
    ]
}
```

**格式3: Alpaca 格式**
```json
{
    "instruction": "翻译以下句子",
    "input": "Hello world",
    "output": "你好世界"
}
```

### 3. 运行评测

#### 3.1 基本用法

```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results \
    --max_samples 100
```

#### 3.2 完整参数说明

```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \              # DeepSeek API 密钥（必需）
    --dataset_path data/alpaca_zh_demo.json \      # 数据集路径
    --output_dir ./eval_results \                   # 结果保存目录
    --model deepseek-chat \                         # 模型名称
    --max_samples 100 \                             # 最大评测样本数（None=全部）
    --temperature 0.7 \                             # 生成温度
    --max_tokens 2048 \                             # 最大生成长度
    --base_url https://api.deepseek.com            # API base URL
```

#### 3.3 使用 HuggingFace 数据集

```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_name llamafactory/alpaca_zh \
    --output_dir ./eval_results
```

### 4. 评测结果

运行完成后，会在 `output_dir` 生成以下文件：

#### 4.1 `predict_results.json`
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

#### 4.2 `generated_predictions.jsonl`
每一行包含一个预测样本：
```json
{"prompt": "[{\"role\": \"user\", \"content\": \"你好\"}]", "predict": "你好！有什么可以帮助你的吗？", "label": "你好！我能为你做什么？"}
```

### 5. 评测指标说明

- **BLEU-4**: 衡量生成文本与参考文本的 n-gram 重叠度（4-gram）
  - 范围：0-100，越高越好
  - 适用于翻译、文本生成等任务

- **ROUGE-1/2/L**: 衡量生成文本与参考文本的召回率
  - ROUGE-1: 单词级别重叠
  - ROUGE-2: 双词组重叠
  - ROUGE-L: 最长公共子序列
  - 范围：0-100，越高越好
  - 适用于摘要、对话等任务

### 6. 进阶用法

#### 6.1 批量评测多个数据集

```bash
for dataset in data/*_demo.json; do
    python scripts/eval_deepseek_api.py \
        --api_key $DEEPSEEK_API_KEY \
        --dataset_path $dataset \
        --output_dir ./eval_results/$(basename $dataset .json) \
        --max_samples 50
done
```

#### 6.2 自定义评测数据

创建自己的 JSONL 文件：
```jsonl
{"instruction": "问题1", "output": "答案1"}
{"instruction": "问题2", "output": "答案2"}
```

然后运行评测：
```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_API_KEY \
    --dataset_path my_custom_data.jsonl \
    --output_dir ./my_eval
```

### 7. 注意事项

1. **API 费用**: DeepSeek API 按 token 计费，评测会产生费用
2. **速率限制**: 脚本已包含延迟（0.1秒/请求）避免触发限流
3. **数据格式**: 确保数据集包含标准答案字段（output/response/label）
4. **中文分词**: 使用 jieba 分词，首次运行会下载词典

### 8. 故障排查

**问题1: API 调用失败**
- 检查 API key 是否正确
- 检查网络连接
- 确认 base_url 是否正确

**问题2: 指标为 0**
- 检查数据集是否包含标签字段
- 检查生成的预测是否为空
- 查看 `generated_predictions.jsonl` 确认预测内容

**问题3: 内存不足**
- 使用 `--max_samples` 限制评测数量
- 分批次评测

---

## 对比：本地模型 vs API 评测

| 特性 | 本地模型评测 | DeepSeek API 评测 |
|------|------------|------------------|
| 速度 | 取决于硬件 | 取决于 API 限流 |
| 成本 | 硬件成本 | 按 token 计费 |
| 灵活性 | 完全控制 | 受 API 限制 |
| 部署 | 需要 GPU | 只需网络 |
| 适用场景 | 大规模评测 | 快速验证、小规模评测 |

---

## 参考资料

- LLaMA-Factory 文档: [README_zh.md](README_zh.md)
- 数据集格式: [data/README_zh.md](data/README_zh.md)
- DeepSeek API: https://platform.deepseek.com/api-docs/
- ROUGE 评测: https://github.com/pltrdy/rouge
- BLEU 评测: https://www.nltk.org/api/nltk.translate.bleu_score.html
