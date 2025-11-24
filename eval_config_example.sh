#!/bin/bash
# DeepSeek API 评测配置示例

# 设置 API Key（请替换为你的实际 API Key）
export DEEPSEEK_API_KEY="sk-your-api-key-here"

# 示例1: 评测中文 Alpaca 数据集（前100个样本）
echo "=== 示例1: 评测中文 Alpaca 数据集 ==="
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results/alpaca_zh \
    --max_samples 100 \
    --model deepseek-chat \
    --temperature 0.7 \
    --max_tokens 2048

# 示例2: 评测英文 Alpaca 数据集（前50个样本）
echo "=== 示例2: 评测英文 Alpaca 数据集 ==="
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_en_demo.json \
    --output_dir ./eval_results/alpaca_en \
    --max_samples 50 \
    --model deepseek-chat

# 示例3: 评测 DPO 中文数据集
echo "=== 示例3: 评测 DPO 中文数据集 ==="
python scripts/eval_deepseek_api.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/dpo_zh_demo.json \
    --output_dir ./eval_results/dpo_zh \
    --max_samples 30

# 示例4: 从 HuggingFace 加载数据集评测
# echo "=== 示例4: 使用 HuggingFace 数据集 ==="
# python scripts/eval_deepseek_api.py \
#     --api_key $DEEPSEEK_API_KEY \
#     --dataset_name llamafactory/alpaca_zh \
#     --output_dir ./eval_results/hf_alpaca_zh \
#     --max_samples 50

echo "=== 评测完成 ==="
echo "查看结果："
echo "  - eval_results/alpaca_zh/predict_results.json"
echo "  - eval_results/alpaca_en/predict_results.json"
echo "  - eval_results/dpo_zh/predict_results.json"
