# Copyright 2025 the LlamaFactory team.
#
# This code implements custom reward functions for GRPO training.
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

import json
import re
import torch
from typing import Optional, Dict, Callable, Any
from transformers import PreTrainedTokenizer


def default_reward_function(values: torch.Tensor) -> torch.Tensor:
    """
    默认奖励函数: 使用 value head 的预测值
    
    Args:
        values: (batch_size, group_size, seq_len) value head 输出
    
    Returns:
        rewards: (batch_size, group_size) 奖励分数
    """
    # 取最后一个 token 的 value
    return values[:, :, -1]


def intent_correctness_reward(
    responses: torch.Tensor,
    labels: Optional[torch.Tensor],
    tokenizer: PreTrainedTokenizer,
    intent_vocab: Dict[str, int],
) -> torch.Tensor:
    """
    基于意图正确性的奖励函数
    
    奖励设计:
    - 完全正确: +1.0
    - 部分正确 (有效但错误): +0.3
    - 完全错误 (无效意图): -1.0
    - 格式错误: -1.0
    
    Args:
        responses: (batch_size, group_size, seq_len) 生成的回答 token ids
        labels: (batch_size,) 正确的意图标签
        tokenizer: 分词器
        intent_vocab: 意图词汇表 {意图名称: id}
    
    Returns:
        rewards: (batch_size, group_size) 奖励分数
    """
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    intent_names = list(intent_vocab.keys())
    
    for i in range(batch_size):
        correct_intent = intent_names[labels[i].item()] if labels is not None else None
        
        for j in range(group_size):
            try:
                response_text = tokenizer.decode(
                    responses[i, j], 
                    skip_special_tokens=True
                )
                
                # 尝试解析 JSON
                result = json.loads(response_text)
                predicted_intent = result.get("intent", "").lower().strip()
                
                if correct_intent and predicted_intent == correct_intent.lower():
                    # 完全正确
                    rewards[i, j] = 1.0
                elif predicted_intent in [name.lower() for name in intent_names]:
                    # 部分正确 (至少是有效的意图)
                    rewards[i, j] = 0.3
                else:
                    # 完全错误 (无效意图)
                    rewards[i, j] = -1.0
                    
            except (json.JSONDecodeError, AttributeError):
                # 格式错误
                rewards[i, j] = -1.0
    
    return rewards


def confidence_reward(
    responses: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    min_confidence: float = 0.3,
) -> torch.Tensor:
    """
    基于置信度分数的奖励函数
    
    鼓励模型给出高置信度的预测
    
    Args:
        responses: (batch_size, group_size, seq_len) 生成的回答
        tokenizer: 分词器
        min_confidence: 最低置信度阈值
    
    Returns:
        rewards: (batch_size, group_size) 奖励分数, 范围 [-1, 1]
    """
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            try:
                response_text = tokenizer.decode(
                    responses[i, j], 
                    skip_special_tokens=True
                )
                result = json.loads(response_text)
                confidence = result.get("confidence", 0.0)
                
                # 奖励 = (confidence - min_confidence) / (1 - min_confidence) * 2 - 1
                # 范围: [-1, 1]
                if confidence >= min_confidence:
                    rewards[i, j] = (confidence - min_confidence) / (1 - min_confidence)
                else:
                    rewards[i, j] = -1.0 + (confidence / min_confidence) * 0.0
                    
            except (json.JSONDecodeError, AttributeError):
                rewards[i, j] = -1.0
    
    return rewards


def format_correctness_reward(
    responses: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    required_fields: Optional[list] = None,
) -> torch.Tensor:
    """
    基于回答格式正确性的奖励函数
    
    检查是否包含所有必需字段
    
    Args:
        responses: (batch_size, group_size, seq_len) 生成的回答
        tokenizer: 分词器
        required_fields: 必需字段列表, 默认为 ["intent", "confidence"]
    
    Returns:
        rewards: (batch_size, group_size) 奖励分数, 范围 [-1, 1]
    """
    if required_fields is None:
        required_fields = ["intent", "confidence", "entities"]
    
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            try:
                response_text = tokenizer.decode(
                    responses[i, j], 
                    skip_special_tokens=True
                )
                result = json.loads(response_text)
                
                # 计算有多少字段存在
                num_fields = sum(1 for field in required_fields if field in result)
                completeness = num_fields / len(required_fields)
                
                # 奖励 = completeness * 2 - 1 (范围: [-1, 1])
                rewards[i, j] = completeness * 2.0 - 1.0
                
            except (json.JSONDecodeError, AttributeError):
                rewards[i, j] = -1.0
    
    return rewards


def combined_reward(
    responses: torch.Tensor,
    labels: Optional[torch.Tensor],
    values: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    intent_vocab: Dict[str, int],
    weights: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    多目标组合奖励函数
    
    总奖励 = w1*准确度 + w2*置信度 + w3*格式 + w4*value
    
    Args:
        responses: (batch_size, group_size, seq_len) 生成的回答
        labels: (batch_size,) 正确的意图标签
        values: (batch_size, group_size, seq_len) value head 输出
        tokenizer: 分词器
        intent_vocab: 意图词汇表
        weights: 权重字典, 默认为均匀分布
    
    Returns:
        rewards: (batch_size, group_size) 综合奖励分数
    """
    if weights is None:
        weights = {
            "accuracy": 0.5,      # 最重要
            "confidence": 0.2,
            "format": 0.15,
            "value": 0.15,
        }
    
    batch_size, group_size = responses.shape[:2]
    
    # 计算各部分奖励
    r_accuracy = intent_correctness_reward(responses, labels, tokenizer, intent_vocab)
    r_confidence = confidence_reward(responses, tokenizer)
    r_format = format_correctness_reward(responses, tokenizer)
    r_value = values[:, :, -1]
    
    # 标准化到 [0, 1] 范围
    r_accuracy = (r_accuracy + 1.0) / 2.0
    r_confidence = (r_confidence + 1.0) / 2.0
    r_format = (r_format + 1.0) / 2.0
    r_value = torch.sigmoid(r_value)
    
    # 加权组合
    rewards = (
        weights["accuracy"] * r_accuracy +
        weights["confidence"] * r_confidence +
        weights["format"] * r_format +
        weights["value"] * r_value
    )
    
    # 标准化回 [-1, 1]
    rewards = rewards * 2.0 - 1.0
    
    return rewards


def custom_reward_function(
    reward_type: str,
    responses: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    values: Optional[torch.Tensor] = None,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    intent_vocab: Optional[Dict[str, int]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    统一的奖励函数接口
    
    Args:
        reward_type: 奖励类型
            - "default": 使用 value head
            - "intent": 基于意图正确性
            - "confidence": 基于置信度
            - "format": 基于格式正确性
            - "combined": 多目标组合
        其他参数根据 reward_type 选择性使用
    
    Returns:
        rewards: (batch_size, group_size) 奖励分数
    """
    if reward_type == "default":
        if values is None:
            raise ValueError("values 不能为 None")
        return default_reward_function(values)
    
    elif reward_type == "intent":
        if tokenizer is None or intent_vocab is None:
            raise ValueError("tokenizer 和 intent_vocab 不能为 None")
        return intent_correctness_reward(responses, labels, tokenizer, intent_vocab)
    
    elif reward_type == "confidence":
        if tokenizer is None:
            raise ValueError("tokenizer 不能为 None")
        return confidence_reward(responses, tokenizer)
    
    elif reward_type == "format":
        if tokenizer is None:
            raise ValueError("tokenizer 不能为 None")
        return format_correctness_reward(responses, tokenizer)
    
    elif reward_type == "combined":
        if tokenizer is None or intent_vocab is None or values is None:
            raise ValueError("tokenizer, intent_vocab 和 values 不能为 None")
        return combined_reward(
            responses, labels, values, tokenizer, intent_vocab, weights
        )
    
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")
