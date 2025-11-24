#!/bin/bash
# DeepSeek API 评测示例 - 支持 LLaMA-Factory Template

# 设置 API Key
export DEEPSEEK_API_KEY="sk-your-api-key-here"

echo "================================================"
echo "  DeepSeek API 评测 - 支持 Template"
echo "================================================"

# 示例1: 使用 midasbuy-intent 模板评测
echo -e "\n=== 示例1: 使用 midasbuy-intent 模板 ==="
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --model deepseek-chat \
    --output_dir ./eval_results/midasbuy_intent \
    --max_samples 10 \
    --temperature 0.7

# 示例2: 使用 deepseek-v3 模型 + qwen 模板
echo -e "\n=== 示例2: DeepSeek-V3 + Qwen 模板 ==="
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template qwen \
    --model deepseek-v3 \
    --output_dir ./eval_results/deepseek_v3_qwen \
    --max_samples 10

# 示例3: 使用自定义系统消息覆盖模板默认值
echo -e "\n=== 示例3: 自定义系统消息 ==="
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --system_message "你是一个专业的AI助手，请认真回答用户的问题。" \
    --model deepseek-chat \
    --output_dir ./eval_results/custom_system \
    --max_samples 10

# 示例4: 不使用模板（标准格式）
echo -e "\n=== 示例4: 不使用模板（标准格式）==="
python scripts/eval_deepseek_api_with_template.py \
    --api_key $DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_en_demo.json \
    --model deepseek-chat \
    --output_dir ./eval_results/no_template \
    --max_samples 10

echo -e "\n================================================"
echo "  评测完成！"
echo "================================================"
echo ""
echo "查看结果："
echo "  - eval_results/midasbuy_intent/predict_results.json"
echo "  - eval_results/midasbuy_intent/eval_config.json"
echo "  - eval_results/midasbuy_intent/generated_predictions.jsonl"
echo ""
echo "可用的模板列表，运行以下命令查看："
echo "  python -c 'from src.llamafactory.data.template import TEMPLATES; print(list(TEMPLATES.keys()))'"
echo ""
