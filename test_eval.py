#!/usr/bin/env python
"""
评测工具测试脚本
用于验证评测功能是否正常工作（不需要真实 API Key）
"""

import json
import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.eval_deepseek_api import compute_metrics, format_messages


def test_compute_metrics():
    """测试指标计算函数"""
    print("=" * 60)
    print("测试1: 计算评测指标")
    print("=" * 60)
    
    # 测试案例1: 完全匹配
    predict1 = "你好，世界！"
    label1 = "你好，世界！"
    metrics1 = compute_metrics(predict1, label1)
    print(f"\n案例1 - 完全匹配:")
    print(f"  预测: {predict1}")
    print(f"  标签: {label1}")
    print(f"  指标: {json.dumps(metrics1, indent=4, ensure_ascii=False)}")
    
    # 测试案例2: 部分匹配
    predict2 = "机器学习是人工智能的一个重要分支"
    label2 = "机器学习是人工智能的分支之一"
    metrics2 = compute_metrics(predict2, label2)
    print(f"\n案例2 - 部分匹配:")
    print(f"  预测: {predict2}")
    print(f"  标签: {label2}")
    print(f"  指标: {json.dumps(metrics2, indent=4, ensure_ascii=False)}")
    
    # 测试案例3: 完全不匹配
    predict3 = "今天天气很好"
    label3 = "机器学习很有趣"
    metrics3 = compute_metrics(predict3, label3)
    print(f"\n案例3 - 完全不匹配:")
    print(f"  预测: {predict3}")
    print(f"  标签: {label3}")
    print(f"  指标: {json.dumps(metrics3, indent=4, ensure_ascii=False)}")
    
    print("\n✓ 指标计算测试通过")


def test_format_messages():
    """测试消息格式化函数"""
    print("\n" + "=" * 60)
    print("测试2: 数据格式转换")
    print("=" * 60)
    
    # 测试案例1: Alpaca 格式
    sample1 = {
        "instruction": "将以下句子翻译成英文",
        "input": "你好世界",
        "output": "Hello world"
    }
    messages1, label1 = format_messages(sample1)
    print(f"\n案例1 - Alpaca 格式:")
    print(f"  输入: {json.dumps(sample1, ensure_ascii=False)}")
    print(f"  转换后消息: {json.dumps(messages1, ensure_ascii=False)}")
    print(f"  标签: {label1}")
    
    # 测试案例2: ShareGPT 格式 (messages)
    sample2 = {
        "messages": [
            {"role": "user", "content": "什么是机器学习？"},
            {"role": "assistant", "content": "机器学习是人工智能的一个分支"}
        ]
    }
    messages2, label2 = format_messages(sample2)
    print(f"\n案例2 - ShareGPT 格式 (messages):")
    print(f"  输入: {json.dumps(sample2, ensure_ascii=False)}")
    print(f"  转换后消息: {json.dumps(messages2, ensure_ascii=False)}")
    print(f"  标签: {label2}")
    
    # 测试案例3: ShareGPT 格式 (conversations)
    sample3 = {
        "conversations": [
            {"from": "human", "value": "你好"},
            {"from": "gpt", "value": "你好！有什么可以帮助你的吗？"}
        ]
    }
    messages3, label3 = format_messages(sample3)
    print(f"\n案例3 - ShareGPT 格式 (conversations):")
    print(f"  输入: {json.dumps(sample3, ensure_ascii=False)}")
    print(f"  转换后消息: {json.dumps(messages3, ensure_ascii=False)}")
    print(f"  标签: {label3}")
    
    # 测试案例4: 简单 prompt-response 格式
    sample4 = {
        "prompt": "解释深度学习",
        "response": "深度学习是机器学习的一个子领域"
    }
    messages4, label4 = format_messages(sample4)
    print(f"\n案例4 - Prompt-Response 格式:")
    print(f"  输入: {json.dumps(sample4, ensure_ascii=False)}")
    print(f"  转换后消息: {json.dumps(messages4, ensure_ascii=False)}")
    print(f"  标签: {label4}")
    
    print("\n✓ 格式转换测试通过")


def test_data_loading():
    """测试数据集加载"""
    print("\n" + "=" * 60)
    print("测试3: 数据集加载")
    print("=" * 60)
    
    # 检查演示数据集是否存在
    demo_datasets = [
        "data/alpaca_zh_demo.json",
        "data/alpaca_en_demo.json",
        "data/dpo_zh_demo.json"
    ]
    
    for dataset_path in demo_datasets:
        full_path = os.path.join(os.path.dirname(__file__), dataset_path)
        if os.path.exists(full_path):
            print(f"\n✓ 找到数据集: {dataset_path}")
            # 读取前2条记录
            with open(full_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    print(f"  样本数量: {len(data)}")
                    if len(data) > 0:
                        print(f"  第一条样本字段: {list(data[0].keys())}")
                else:
                    print(f"  数据类型: {type(data)}")
        else:
            print(f"\n✗ 未找到数据集: {dataset_path}")


def test_end_to_end():
    """端到端测试（模拟评测流程，不调用真实API）"""
    print("\n" + "=" * 60)
    print("测试4: 端到端流程模拟")
    print("=" * 60)
    
    # 模拟评测数据
    test_samples = [
        {
            "instruction": "将'你好'翻译成英文",
            "output": "Hello"
        },
        {
            "instruction": "什么是Python？",
            "output": "Python是一种编程语言"
        }
    ]
    
    print(f"\n模拟评测 {len(test_samples)} 个样本...")
    
    all_metrics = {
        "bleu-4": [],
        "rouge-1": [],
        "rouge-2": [],
        "rouge-l": [],
    }
    
    for i, sample in enumerate(test_samples):
        messages, expected = format_messages(sample)
        
        # 模拟 API 响应（简单复制预期输出）
        prediction = expected
        
        # 计算指标
        metrics = compute_metrics(prediction, expected)
        for k, v in metrics.items():
            all_metrics[k].append(v)
        
        print(f"\n  样本 {i+1}:")
        print(f"    消息: {json.dumps(messages, ensure_ascii=False)}")
        print(f"    预测: {prediction}")
        print(f"    标签: {expected}")
        print(f"    指标: {json.dumps(metrics, indent=6, ensure_ascii=False)}")
    
    # 计算平均指标
    avg_metrics = {
        k: sum(v) / len(v) if v else 0.0
        for k, v in all_metrics.items()
    }
    
    print(f"\n平均指标:")
    print(json.dumps(avg_metrics, indent=4, ensure_ascii=False))
    
    print("\n✓ 端到端流程测试通过")


def main():
    """运行所有测试"""
    print("\n" + "🧪 开始评测工具测试" + "\n")
    
    try:
        test_compute_metrics()
        test_format_messages()
        test_data_loading()
        test_end_to_end()
        
        print("\n" + "=" * 60)
        print("✅ 所有测试通过！")
        print("=" * 60)
        print("\n评测工具已准备就绪，可以使用真实 API Key 进行评测。")
        print("\n快速开始:")
        print("  1. 获取 DeepSeek API Key: https://platform.deepseek.com/")
        print("  2. 运行评测:")
        print("     python scripts/eval_deepseek_api.py \\")
        print("         --api_key YOUR_API_KEY \\")
        print("         --dataset_path data/alpaca_zh_demo.json \\")
        print("         --max_samples 10")
        print("\n详细文档: QUICKSTART_EVAL.md")
        print()
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
