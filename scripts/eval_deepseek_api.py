#!/usr/bin/env python
# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
使用 DeepSeek API 在 ShareGPT 格式数据集上进行评测
生成类似 predict_results.json 的评测结果

使用方法:
python scripts/eval_deepseek_api.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --output_dir ./eval_results \
    --max_samples 100
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import fire
from datasets import load_dataset
from tqdm import tqdm

try:
    import jieba
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from rouge_chinese import Rouge

    jieba.setLogLevel(logging.CRITICAL)
    jieba.initialize()
except ImportError:
    print("请先安装依赖: pip install jieba rouge-chinese nltk")
    raise

try:
    from openai import OpenAI
except ImportError:
    print("请先安装 openai 库: pip install openai")
    raise


@dataclass
class EvalConfig:
    """评测配置"""
    
    api_key: str = field(
        metadata={"help": "DeepSeek API 密钥"}
    )
    dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "数据集路径，支持本地 JSON/JSONL 文件或 HuggingFace 数据集名称"}
    )
    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "HuggingFace 数据集名称（如 alpaca_zh_demo）"}
    )
    output_dir: str = field(
        default="./eval_results",
        metadata={"help": "评测结果保存目录"}
    )
    model: str = field(
        default="deepseek-chat",
        metadata={"help": "DeepSeek 模型名称"}
    )
    max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "最大评测样本数量，None 表示评测全部"}
    )
    batch_size: int = field(
        default=1,
        metadata={"help": "批处理大小（API 调用时不支持真正的批处理，但可以控制并发）"}
    )
    temperature: float = field(
        default=0.7,
        metadata={"help": "生成温度"}
    )
    max_tokens: int = field(
        default=2048,
        metadata={"help": "最大生成 token 数"}
    )
    base_url: str = field(
        default="https://api.deepseek.com",
        metadata={"help": "API base URL"}
    )


def compute_metrics(predict: str, label: str) -> dict[str, float]:
    """计算 BLEU 和 ROUGE 指标"""
    hypothesis = list(jieba.cut(predict))
    reference = list(jieba.cut(label))
    
    # 计算 BLEU-4
    bleu_score = sentence_bleu(
        [list(label)],
        list(predict),
        smoothing_function=SmoothingFunction().method3,
    )
    
    # 计算 ROUGE
    if len(" ".join(hypothesis).split()) == 0 or len(" ".join(reference).split()) == 0:
        rouge_scores = {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
    else:
        rouge = Rouge()
        rouge_scores = rouge.get_scores(" ".join(hypothesis), " ".join(reference))[0]
    
    # 格式化结果（转换为百分比）
    metric_result = {
        "bleu-4": round(bleu_score * 100, 4),
        "rouge-1": round(rouge_scores["rouge-1"]["f"] * 100, 4),
        "rouge-2": round(rouge_scores["rouge-2"]["f"] * 100, 4),
        "rouge-l": round(rouge_scores["rouge-l"]["f"] * 100, 4),
    }
    
    return metric_result


def load_eval_dataset(config: EvalConfig):
    """加载评测数据集"""
    if config.dataset_path:
        # 从本地文件加载
        if config.dataset_path.endswith('.jsonl'):
            dataset = load_dataset('json', data_files=config.dataset_path, split='train')
        elif config.dataset_path.endswith('.json'):
            dataset = load_dataset('json', data_files=config.dataset_path, split='train')
        else:
            raise ValueError(f"不支持的文件格式: {config.dataset_path}")
    elif config.dataset_name:
        # 从 HuggingFace 加载
        dataset = load_dataset(config.dataset_name, split='train')
    else:
        raise ValueError("必须指定 dataset_path 或 dataset_name")
    
    if config.max_samples:
        dataset = dataset.select(range(min(config.max_samples, len(dataset))))
    
    return dataset


def format_messages(sample: dict) -> tuple[list[dict], str]:
    """
    将数据集样本转换为 API 消息格式
    返回: (messages, expected_response)
    """
    # 处理不同的数据格式
    if "messages" in sample:
        # ShareGPT 格式
        messages = sample["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)
        # 提取最后一条助手回复作为标签
        assistant_msgs = [msg for msg in messages if msg.get("role") == "assistant"]
        if assistant_msgs:
            expected = assistant_msgs[-1].get("content", "")
            # 移除最后一条助手消息，只保留到最后一条用户消息
            input_messages = []
            for msg in messages:
                if msg.get("role") != "assistant" or msg != assistant_msgs[-1]:
                    input_messages.append(msg)
                if msg == assistant_msgs[-1]:
                    break
            return input_messages[:-1] if input_messages and input_messages[-1] == assistant_msgs[-1] else input_messages, expected
    
    if "conversations" in sample:
        # 另一种 ShareGPT 格式
        conversations = sample["conversations"]
        if isinstance(conversations, str):
            conversations = json.loads(conversations)
        messages = []
        expected = ""
        for conv in conversations:
            role = conv.get("from", conv.get("role", ""))
            content = conv.get("value", conv.get("content", ""))
            if role in ["human", "user"]:
                messages.append({"role": "user", "content": content})
            elif role in ["gpt", "assistant"]:
                expected = content  # 最后一条助手回复作为标签
                if len(messages) > 0:  # 只有当前面有用户消息时才添加
                    break
        return messages, expected
    
    # Alpaca 格式
    if "instruction" in sample:
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output_text = sample.get("output", "")
        
        if input_text:
            prompt = f"{instruction}\n\n{input_text}"
        else:
            prompt = instruction
        
        messages = [{"role": "user", "content": prompt}]
        return messages, output_text
    
    # 简单的 prompt-response 格式
    if "prompt" in sample and "response" in sample:
        messages = [{"role": "user", "content": sample["prompt"]}]
        return messages, sample["response"]
    
    raise ValueError(f"无法识别的数据格式，样本字段: {list(sample.keys())}")


def call_deepseek_api(client: OpenAI, messages: list[dict], config: EvalConfig) -> str:
    """调用 DeepSeek API"""
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API 调用失败: {e}")
        return ""


def evaluate(
    api_key: str,
    dataset_path: Optional[str] = None,
    dataset_name: Optional[str] = None,
    output_dir: str = "./eval_results",
    model: str = "deepseek-chat",
    max_samples: Optional[int] = None,
    batch_size: int = 1,
    temperature: float = 0.7,
    max_tokens: int = 8192,
    base_url: str = "https://api.deepseek.com",
):
    """
    主评测函数
    
    Args:
        api_key: DeepSeek API 密钥
        dataset_path: 数据集文件路径
        dataset_name: HuggingFace 数据集名称
        output_dir: 结果保存目录
        model: 模型名称
        max_samples: 最大评测样本数
        batch_size: 批处理大小
        temperature: 生成温度
        max_tokens: 最大生成长度
        base_url: API base URL
    """
    # 创建配置
    config = EvalConfig(
        api_key=api_key,
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        output_dir=output_dir,
        model=model,
        max_samples=max_samples,
        batch_size=batch_size,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=base_url,
    )
    
    # 创建输出目录
    os.makedirs(config.output_dir, exist_ok=True)
    
    # 初始化 OpenAI 客户端（兼容 DeepSeek API）
    client = OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )
    
    # 加载数据集
    print(f"加载数据集...")
    dataset = load_eval_dataset(config)
    print(f"数据集大小: {len(dataset)}")
    
    # 评测
    predictions = []
    all_metrics = {
        "bleu-4": [],
        "rouge-1": [],
        "rouge-2": [],
        "rouge-l": [],
    }
    
    start_time = time.time()
    model_prep_start = time.time()
    model_prep_time = time.time() - model_prep_start  # API 模式下准备时间基本为0
    
    print(f"开始评测...")
    for i, sample in enumerate(tqdm(dataset, desc="评测进度")):
        try:
            # 格式化消息
            messages, expected_response = format_messages(sample)
            
            # 调用 API
            prediction = call_deepseek_api(client, messages, config)
            
            # 计算指标
            if expected_response and prediction:
                metrics = compute_metrics(prediction, expected_response)
                for k, v in metrics.items():
                    all_metrics[k].append(v)
            
            # 保存预测结果
            predictions.append({
                "prompt": json.dumps(messages, ensure_ascii=False),
                "predict": prediction,
                "label": expected_response,
            })
            
            # 避免请求过快
            time.sleep(0.1)
            
        except Exception as e:
            print(f"\n处理样本 {i} 时出错: {e}")
            continue
    
    # 计算平均指标
    runtime = time.time() - start_time
    num_samples = len(predictions)
    
    # 生成 predict_results.json 格式的结果
    predict_results = {
        "predict_bleu-4": sum(all_metrics["bleu-4"]) / len(all_metrics["bleu-4"]) if all_metrics["bleu-4"] else 0.0,
        "predict_rouge-1": sum(all_metrics["rouge-1"]) / len(all_metrics["rouge-1"]) if all_metrics["rouge-1"] else 0.0,
        "predict_rouge-2": sum(all_metrics["rouge-2"]) / len(all_metrics["rouge-2"]) if all_metrics["rouge-2"] else 0.0,
        "predict_rouge-l": sum(all_metrics["rouge-l"]) / len(all_metrics["rouge-l"]) if all_metrics["rouge-l"] else 0.0,
        "predict_model_preparation_time": round(model_prep_time, 4),
        "predict_runtime": round(runtime, 4),
        "predict_samples_per_second": round(num_samples / runtime, 3),
        "predict_steps_per_second": round(num_samples / runtime, 3),
    }
    
    # 保存结果
    results_file = os.path.join(config.output_dir, "predict_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(predict_results, f, indent=2, ensure_ascii=False)
    
    # 保存详细预测
    predictions_file = os.path.join(config.output_dir, "generated_predictions.jsonl")
    with open(predictions_file, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    
    # 打印结果
    print("\n" + "="*50)
    print("评测结果:")
    print("="*50)
    for key, value in predict_results.items():
        print(f"{key}: {value}")
    print("="*50)
    print(f"\n结果已保存到: {config.output_dir}")
    print(f"  - {results_file}")
    print(f"  - {predictions_file}")
    
    return predict_results


if __name__ == "__main__":
    fire.Fire(evaluate)
