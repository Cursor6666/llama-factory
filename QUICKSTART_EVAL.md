# 快速开始：使用 DeepSeek API 评测

## 一、安装依赖

```bash
pip install openai jieba rouge-chinese nltk fire datasets tqdm
```

## 二、准备 API Key

1. 访问 [DeepSeek 开放平台](https://platform.deepseek.com/)
2. 注册并获取 API Key
3. 设置环境变量：
   ```bash
   export DEEPSEEK_API_KEY="sk-your-api-key-here"
   ```

## 三、运行评测

### 方法1: 使用示例脚本

```bash
# 编辑 eval_config_example.sh，替换你的 API Key
vim eval_config_example.sh

# 运行评测
./eval_config_example.sh
```

### 方法2: 直接命令行

```bash
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results \
    --max_samples 100
```

### 方法3: Python 代码调用

```python
from scripts.eval_deepseek_api import evaluate

results = evaluate(
    api_key="YOUR_DEEPSEEK_API_KEY",
    dataset_path="data/alpaca_zh_demo.json",
    output_dir="./eval_results",
    max_samples=100
)

print(results)
```

## 四、查看结果

评测完成后，检查输出目录：

```bash
# 查看评测指标
cat eval_results/predict_results.json

# 查看详细预测（前3条）
head -n 3 eval_results/generated_predictions.jsonl | jq .
```

输出示例：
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

## 五、自定义数据集评测

### 1. 准备你的数据（JSONL 格式）

创建 `my_data.jsonl`:
```jsonl
{"instruction": "将以下句子翻译成英文：你好世界", "output": "Hello world"}
{"instruction": "解释什么是机器学习", "output": "机器学习是人工智能的一个分支..."}
```

### 2. 运行评测

```bash
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path my_data.jsonl \
    --output_dir ./my_eval_results
```

## 六、常见问题

### Q1: 如何评测 ShareGPT 格式数据？

A: 脚本自动识别格式，直接使用即可：
```bash
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/dpo_zh_demo.json \
    --output_dir ./eval_results
```

### Q2: 评测速度太慢怎么办？

A: 可以限制样本数量：
```bash
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --max_samples 50  # 只评测前50个样本
```

### Q3: 如何评测不同的模型？

A: 使用 `--model` 参数：
```bash
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --model deepseek-chat  # 或其他支持的模型
```

### Q4: API 调用失败怎么办？

A: 检查以下几点：
1. API Key 是否正确
2. 网络连接是否正常
3. 是否超过 API 限流
4. 账户余额是否足够

### Q5: 如何解读评测结果？

A: 
- **BLEU-4**: 越高越好，通常 > 40 表示质量较好
- **ROUGE-1/2/L**: 越高越好，通常 > 50 表示与参考答案相似度高
- 这些指标仅供参考，实际质量还需人工评估

## 七、进阶用法

### 批量评测多个数据集

```bash
#!/bin/bash
for dataset in data/*_demo.json; do
    name=$(basename $dataset .json)
    echo "评测: $name"
    python scripts/eval_deepseek_api.py \
        --api_key $DEEPSEEK_API_KEY \
        --dataset_path $dataset \
        --output_dir ./eval_results/$name \
        --max_samples 50
done
```

### 调整生成参数

```bash
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --temperature 0.3 \      # 降低随机性
    --max_tokens 1024 \      # 减少生成长度
    --output_dir ./eval_results
```

## 八、下一步

- 查看完整文档：[EVAL_GUIDE.md](EVAL_GUIDE.md)
- 了解项目评测流程：查看 `src/llamafactory/train/sft/metric.py`
- 自定义评测指标：修改 `scripts/eval_deepseek_api.py`

## 九、获取帮助

```bash
# 查看所有参数
python scripts/eval_deepseek_api.py --help
```

祝评测顺利！ 🚀
