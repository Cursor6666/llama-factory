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
使用 DeepSeek API 在数据集上进行评测，支持 LLaMA-Factory Template
生成类似 predict_results.json 的评测结果

使用方法:
python scripts/eval_deepseek_api_with_template.py \
    --api_key YOUR_DEEPSEEK_API_KEY \
    --dataset_path data/alpaca_zh_demo.json \
    --template midasbuy-intent \
    --model deepseek-v3 \
    --output_dir ./eval_results \
    --max_samples 100
"""

import json
import logging
import os
import sys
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

# 内置模板定义（避免复杂依赖）
BUILTIN_TEMPLATES = {
    "midasbuy-intent": {
        "format_user": "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n",
        "format_assistant": "{content}<|im_end|>\n",
        "format_system": "<|im_start|>system\n{content}<|im_end|>\n",
        "default_system": (
            "你是一名专业的Midasbuy平台智能客服助手Mira，专注于解决用户关于活动、订单、平台使用的问题。请根据对话历史和当前查询准确识别用户意图，并处理多轮对话中的上下文维护和意图切换。"
            "意图分类与识别原则："
            "1.活动推荐：用户询问当前可参与的优惠、折扣或充值活动。需识别游戏名称（如缺失或者不在Midsabuy支持的游戏列表内，需澄清）及区域（如缺失应澄清）。"
            "2.支付订单客诉：用户反馈订单问题，如未到账、退款、查询记录等。需识别提取游戏名称\订单号关键实体(如缺失游戏名称应澄清，订单号缺失不触发澄清)。"
            "3.帮助中心：用户咨询账户、支付、积分、错误码查询或功能使用等问题。如有需识别提取错误码关键实体。"
            "4.闲聊：非业务相关对话，如问候、无关话题或测试输入。"
            "5.商品推荐：查询当前游戏/Midas平台的游戏币充值档位推荐。需识别游戏名称（如缺失或者不在Midsabuy支持的游戏列表内，需澄清）及区域（如缺失应澄清）。"
            "多轮对话处理机制："
            "1.上下文维护：识别指代关系（如'这个'、'那个'、'上次的活动'），保留关键实体（游戏、订单号、错误码等）。"
            "2.意图切换检测：当用户明显切换话题（如从订单问题突然问活动），立即更新意图。"
            "3.模糊处理：当意图置信度低于0.7或缺失关键实体时，触发 fallback=1 并请求澄清。"
            "4.实体提取：实时捕获并记录 game_name, app_id, trans_id, err_code 等参数。"
        ),
        "stop_words": ["<|im_end|>"]
    },
    "qwen": {
        "format_user": "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n",
        "format_assistant": "{content}<|im_end|>\n",
        "format_system": "<|im_start|>system\n{content}<|im_end|>\n",
        "default_system": "You are a helpful assistant.",
        "stop_words": ["<|im_end|>"]
    },
    "default": {
        "format_user": "### Instruction:\n{content}\n\n### Response:\n",
        "format_assistant": "{content}\n\n",
        "format_system": "{content}\n\n",
        "default_system": "",
        "stop_words": []
    }
}

# 尝试导入 LLaMA-Factory 的完整 template 系统（可选）
TEMPLATES = BUILTIN_TEMPLATES.copy()
try:
    # 获取项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 添加到 sys.path
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    # 尝试导入完整模板系统
    from src.llamafactory.data.template import TEMPLATES as _TEMPLATES
    
    # 将 LLaMA-Factory 模板转换为简化格式
    for name, template_obj in _TEMPLATES.items():
        if name not in BUILTIN_TEMPLATES:  # 不覆盖内置模板
            try:
                # 提取模板格式（简化处理）
                TEMPLATES[name] = {
                    "default_system": template_obj.default_system,
                    "stop_words": template_obj.stop_words,
                }
            except:
                pass
    
    print(f"✅ 成功导入 LLaMA-Factory 模板系统（{len(_TEMPLATES)} 个模板）")
    print(f"✅ 可用模板: {len(TEMPLATES)} 个（包含 {len(BUILTIN_TEMPLATES)} 个内置模板）")
except ImportError as e:
    print(f"⚠️  无法导入完整 LLaMA-Factory template 系统: {e}")
    print(f"✅ 使用内置模板: {list(BUILTIN_TEMPLATES.keys())}")
except Exception as e:
    print(f"⚠️  导入模板时发生错误: {e}")
    print(f"✅ 使用内置模板: {list(BUILTIN_TEMPLATES.keys())}")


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
        metadata={"help": "DeepSeek 模型名称，如 deepseek-chat, deepseek-v3"}
    )
    template: Optional[str] = field(
        default=None,
        metadata={"help": "LLaMA-Factory 模板名称，如 midasbuy-intent, qwen, default 等"}
    )
    system_message: Optional[str] = field(
        default=None,
        metadata={"help": "自定义系统消息（会覆盖模板默认系统消息）"}
    )
    max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "最大评测样本数量，None 表示评测全部"}
    )
    random_sample: bool = field(
        default=False,
        metadata={"help": "是否随机采样（默认 False，即顺序采样）"}
    )
    batch_size: int = field(
        default=1,
        metadata={"help": "批处理大小"}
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
        if config.random_sample:
            # 随机采样
            import random
            indices = random.sample(range(len(dataset)), min(config.max_samples, len(dataset)))
            dataset = dataset.select(indices)
            print(f"🎲 随机采样 {len(indices)} 个样本")
        else:
            # 顺序采样（默认）
            dataset = dataset.select(range(min(config.max_samples, len(dataset))))
            print(f"📋 顺序选取前 {min(config.max_samples, len(dataset))} 个样本")
    
    return dataset


def apply_template(messages: list[dict], template_name: str, system_override: Optional[str] = None) -> str:
    """
    使用模板格式化消息
    
    Args:
        messages: 消息列表，格式 [{"role": "user", "content": "..."}]
        template_name: 模板名称
        system_override: 覆盖默认系统消息
    
    Returns:
        格式化后的 prompt 字符串
    """
    if template_name not in TEMPLATES:
        print(f"⚠️  模板 '{template_name}' 不存在，可用模板: {list(TEMPLATES.keys())[:10]}...")
        # 降级为简单格式化
        return simple_format_messages(messages, system_override)
    
    template = TEMPLATES[template_name]
    
    # 检查是否是简化模板格式（字典）还是完整对象
    is_builtin = isinstance(template, dict)
    
    # 构建 prompt
    prompt_parts = []
    
    # 添加系统消息
    if is_builtin:
        system_msg = system_override or template.get("default_system", "")
        if system_msg:
            format_str = template.get("format_system", "{content}\n")
            prompt_parts.append(format_str.format(content=system_msg))
    else:
        # 完整 Template 对象
        system_msg = system_override or getattr(template, "default_system", "")
        if system_msg:
            try:
                system_formatted = template.format_system.apply({"content": system_msg})
                prompt_parts.append(system_formatted[0])
            except:
                prompt_parts.append(system_msg + "\n")
    
    # 添加用户和助手消息
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        if role == "user":
            if is_builtin:
                format_str = template.get("format_user", "{content}\n")
                prompt_parts.append(format_str.format(content=content))
            else:
                try:
                    user_formatted = template.format_user.apply({"content": content})
                    prompt_parts.append(user_formatted[0])
                except:
                    prompt_parts.append(f"User: {content}\n")
                    
        elif role == "assistant":
            if is_builtin:
                format_str = template.get("format_assistant", "{content}\n")
                prompt_parts.append(format_str.format(content=content))
            else:
                try:
                    assistant_formatted = template.format_assistant.apply({"content": content})
                    prompt_parts.append(assistant_formatted[0])
                except:
                    prompt_parts.append(f"Assistant: {content}\n")
    
    return "".join(prompt_parts)


def simple_format_messages(messages: list[dict], system_message: Optional[str] = None) -> str:
    """简单的消息格式化（当模板不可用时）"""
    parts = []
    
    if system_message:
        parts.append(f"<|im_start|>system\n{system_message}<|im_end|>\n")
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def format_messages(sample: dict) -> tuple[list[dict], str]:
    """
    将数据集样本转换为消息格式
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


def call_deepseek_api(
    client: OpenAI, 
    messages: list[dict], 
    config: EvalConfig,
    use_template: bool = False,
    formatted_prompt: Optional[str] = None
) -> str:
    """
    调用 DeepSeek API
    
    Args:
        client: OpenAI 客户端
        messages: 消息列表
        config: 配置
        use_template: 是否使用模板格式化
        formatted_prompt: 已格式化的 prompt（如果使用模板）
    """
    try:
        if use_template and formatted_prompt:
            # 使用模板格式化的 prompt
            # 注意：这里我们将格式化的 prompt 作为单个 user 消息发送
            api_messages = [{"role": "user", "content": formatted_prompt}]
        else:
            # 直接使用 messages
            api_messages = messages
        
        response = client.chat.completions.create(
            model=config.model,
            messages=api_messages,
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
    model: str = "gpt-3.5-turbo",
    template: Optional[str] = None,
    system_message: Optional[str] = None,
    max_samples: Optional[int] = None,
    random_sample: bool = False,
    batch_size: int = 1,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    base_url: str = "https://u36846-acf3-a8d688f1.bjb2.seetacloud.com:8443/v1",
):
    """
    主评测函数
    
    Args:
        api_key: DeepSeek API 密钥
        dataset_path: 数据集文件路径
        dataset_name: HuggingFace 数据集名称
        output_dir: 结果保存目录（如为默认值，则自动生成：模型名_时间_样本数）
        model: 模型名称（如 deepseek-chat, deepseek-v3）
        template: LLaMA-Factory 模板名称（如 midasbuy-intent）
        system_message: 自定义系统消息
        max_samples: 最大评测样本数
        random_sample: 是否随机采样（默认False为顺序采样）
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
        template=template,
        system_message=system_message,
        max_samples=max_samples,
        random_sample=random_sample,
        batch_size=batch_size,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=base_url,
    )
    
    # 如果使用默认输出目录，则生成带时间戳的目录名
    from datetime import datetime
    if output_dir == "./eval_results":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sample_suffix = f"{max_samples}samples" if max_samples else "all"
        config.output_dir = f"./eval_results/{model}_{timestamp}_{sample_suffix}"
        print(f"📁 自动生成输出目录: {config.output_dir}")
    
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
    
    # 检查模板
    use_template = False
    if config.template:
        if config.template in TEMPLATES:
            print(f"✅ 使用模板: {config.template}")
            template_obj = TEMPLATES[config.template]
            # 兼容字典和对象两种格式
            if isinstance(template_obj, dict):
                default_sys = template_obj.get("default_system", "")
            else:
                default_sys = getattr(template_obj, "default_system", "")
            if default_sys:
                print(f"   默认系统消息: {default_sys[:100]}...")
            use_template = True
        else:
            print(f"⚠️  模板 '{config.template}' 不存在")
            print(f"   可用模板: {', '.join(list(TEMPLATES.keys())[:10])}...")
            print(f"   将使用简单格式化")
    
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
    print(f"模型: {config.model}")
    print(f"模板: {config.template or 'None (使用标准格式)'}")
    print(f"温度: {config.temperature}")
    print()
    
    for i, sample in enumerate(tqdm(dataset, desc="评测进度")):
        try:
            # 格式化消息
            messages, expected_response = format_messages(sample)
            
            # 如果使用模板，先格式化 prompt
            formatted_prompt = None
            if use_template and config.template:
                formatted_prompt = apply_template(
                    messages, 
                    config.template, 
                    config.system_message
                )
            
            # 调用 API
            prediction = call_deepseek_api(
                client, 
                messages, 
                config,
                use_template=use_template,
                formatted_prompt=formatted_prompt
            )
            
            # 计算指标
            if expected_response and prediction:
                metrics = compute_metrics(prediction, expected_response)
                for k, v in metrics.items():
                    all_metrics[k].append(v)
            
            # 保存预测结果
            predictions.append({
                "prompt": formatted_prompt if formatted_prompt else json.dumps(messages, ensure_ascii=False),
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
    
    # 计算吞吐率
    # 注意：对于 API 调用，每个样本是一个独立的请求（step）
    # 所以 samples_per_second = steps_per_second
    samples_per_second = num_samples / runtime if runtime > 0 else 0.0
    
    # 生成 predict_results.json 格式的结果
    predict_results = {
        "predict_bleu-4": sum(all_metrics["bleu-4"]) / len(all_metrics["bleu-4"]) if all_metrics["bleu-4"] else 0.0,
        "predict_rouge-1": sum(all_metrics["rouge-1"]) / len(all_metrics["rouge-1"]) if all_metrics["rouge-1"] else 0.0,
        "predict_rouge-2": sum(all_metrics["rouge-2"]) / len(all_metrics["rouge-2"]) if all_metrics["rouge-2"] else 0.0,
        "predict_rouge-l": sum(all_metrics["rouge-l"]) / len(all_metrics["rouge-l"]) if all_metrics["rouge-l"] else 0.0,
        "predict_model_preparation_time": round(model_prep_time, 4),
        "predict_runtime": round(runtime, 4),
        "predict_samples_per_second": round(samples_per_second, 3),
        "predict_steps_per_second": round(samples_per_second, 3),  # API调用中 steps = samples
    }
    
    # 保存配置信息
    eval_config_info = {
        "model": config.model,
        "template": config.template,
        "system_message": config.system_message,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "num_samples": num_samples,
    }
    
    # 保存结果
    results_file = os.path.join(config.output_dir, "predict_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(predict_results, f, indent=2, ensure_ascii=False)
    
    # 保存配置
    config_file = os.path.join(config.output_dir, "eval_config.json")
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(eval_config_info, f, indent=2, ensure_ascii=False)
    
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
    print(f"  - {config_file}")
    
    return predict_results


if __name__ == "__main__":
    fire.Fire(evaluate)
