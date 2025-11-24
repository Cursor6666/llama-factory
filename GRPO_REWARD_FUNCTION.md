# GRPO 奖励函数设计指南

## 📊 当前实现的奖励函数

### 1. **默认奖励函数 (Value Head-based)**

当前 GRPO 实现使用的是 **Value Head 预测的奖励**：

```python
# 位置: src/llamafactory/train/grpo/trainer.py 第 206 行
rewards = values[:, -1].cpu()  # 取最后一个 token 的 value
```

**工作原理**：
- 模型最后一层包含 `value head` (线性层)
- 对生成的回答进行前向传播
- 取最后一个 token 位置的 value 作为奖励分数
- 范围: 通常在 [-1, 1] 或 [0, 1] 之间

**优点**：
- ✅ 无需训练奖励模型
- ✅ 训练速度快
- ✅ 显存占用小
- ✅ 自适应学习

**缺点**：
- ❌ 需要随机初始化
- ❌ 可能不够稳定
- ❌ 信号可能不够明确


### 2. **Group-Wise 相对优势函数**

```python
# 位置: src/llamafactory/train/grpo/trainer.py 第 218-234 行

def _compute_group_advantages(rewards, values):
    """
    GRPO 的关键创新
    """
    # 1. 计算 baseline (组内平均奖励)
    baseline = rewards.mean(dim=1, keepdim=True)
    
    # 2. 相对优势 = 单个奖励 - 组平均
    advantages = rewards - baseline
    
    # 3. 标准化 (可选)
    if whiten_rewards:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    return advantages
```

**示例**：
```
假设 group_size=4, 奖励分数为:
rewards = [0.5, 0.3, 0.8, 0.2]

baseline = mean([0.5, 0.3, 0.8, 0.2]) = 0.45

advantages = [0.5-0.45, 0.3-0.45, 0.8-0.45, 0.2-0.45]
           = [+0.05, -0.15, +0.35, -0.25]

✓ 高质量回答 (0.8) → 正优势 (+0.35)
✗ 低质量回答 (0.2) → 负优势 (-0.25)
```

---

## 🎯 针对意图识别的自定义奖励函数

### 方案 1: **基于分类置信度的奖励**

```python
def compute_intent_classification_reward(
    responses: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
) -> torch.Tensor:
    """
    基于回答中的置信度分数计算奖励
    
    假设模型返回格式:
    {
        "intent": "order_query",
        "confidence": 0.95,
        "entities": {...}
    }
    """
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            # 解码回答
            response_text = tokenizer.decode(
                responses[i, j], 
                skip_special_tokens=True
            )
            
            try:
                # 解析 JSON 格式的输出
                import json
                result = json.loads(response_text)
                
                # 奖励 = 置信度 (0-1 范围)
                confidence = result.get("confidence", 0.0)
                
                # 额外奖励: 是否包含所有必要字段
                has_intent = "intent" in result
                has_entities = "entities" in result
                bonus = 0.1 * (has_intent + has_entities)
                
                rewards[i, j] = confidence + bonus
                
            except json.JSONDecodeError:
                # 格式错误的回答, 给负奖励
                rewards[i, j] = -0.5
    
    return rewards
```

### 方案 2: **基于意图正确性的奖励**

```python
def compute_intent_correctness_reward(
    responses: torch.Tensor,
    labels: torch.Tensor,  # 正确的意图标签
    tokenizer: PreTrainedTokenizer,
    intent_vocab: dict,  # intent -> id 的映射
) -> torch.Tensor:
    """
    基于预测的意图是否正确计算奖励
    
    奖励设计:
    - 完全正确: +1.0
    - 部分正确: +0.3
    - 完全错误: -1.0
    """
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            response_text = tokenizer.decode(responses[i, j])
            
            try:
                import json
                result = json.loads(response_text)
                predicted_intent = result.get("intent", "")
                
                # 获取正确意图
                correct_intent = list(intent_vocab.keys())[labels[i]]
                
                if predicted_intent == correct_intent:
                    # 完全正确
                    rewards[i, j] = 1.0
                elif predicted_intent in intent_vocab:
                    # 至少是有效的意图 (可能分类有误)
                    rewards[i, j] = 0.3
                else:
                    # 无效意图
                    rewards[i, j] = -1.0
                    
            except:
                rewards[i, j] = -1.0
    
    return rewards
```

### 方案 3: **多目标组合奖励**

```python
def compute_combined_reward(
    responses: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    intent_vocab: dict,
) -> torch.Tensor:
    """
    多个奖励信号加权组合
    
    总奖励 = w1*准确度 + w2*置信度 + w3*格式正确性
    """
    batch_size, group_size = responses.shape[:2]
    
    # 三个子奖励
    accuracy_rewards = torch.zeros(batch_size, group_size)
    confidence_rewards = torch.zeros(batch_size, group_size)
    format_rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            response_text = tokenizer.decode(responses[i, j])
            
            try:
                import json
                result = json.loads(response_text)
                
                # 1. 准确度奖励
                predicted = result.get("intent", "")
                correct = list(intent_vocab.keys())[labels[i]]
                accuracy_rewards[i, j] = 1.0 if predicted == correct else 0.0
                
                # 2. 置信度奖励 (鼓励明确的预测)
                confidence = result.get("confidence", 0.0)
                confidence_rewards[i, j] = max(0, confidence - 0.5) * 2
                
                # 3. 格式正确性奖励
                has_required_fields = (
                    "intent" in result and 
                    "confidence" in result and
                    "entities" in result
                )
                format_rewards[i, j] = 1.0 if has_required_fields else -0.5
                
            except json.JSONDecodeError:
                accuracy_rewards[i, j] = 0.0
                confidence_rewards[i, j] = 0.0
                format_rewards[i, j] = -0.5
    
    # 加权组合 (可调整权重)
    weights = {
        "accuracy": 0.6,      # 最重要
        "confidence": 0.2,
        "format": 0.2,
    }
    
    rewards = (
        weights["accuracy"] * accuracy_rewards +
        weights["confidence"] * confidence_rewards +
        weights["format"] * format_rewards
    )
    
    return rewards
```

---

## 🔧 集成自定义奖励函数

### 步骤 1: 创建奖励函数文件

```bash
cat > src/llamafactory/train/grpo/reward_functions.py << 'EOF'
"""自定义奖励函数库"""

import json
import torch
from typing import Optional, Dict, Callable
from transformers import PreTrainedTokenizer


def default_reward_function(
    values: torch.Tensor,  # (batch_size, group_size)
) -> torch.Tensor:
    """默认: 使用 value head 的预测值"""
    return values[:, :, -1]  # 取最后 token 的 value


def intent_correctness_reward(
    responses: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    intent_vocab: Dict[str, int],
) -> torch.Tensor:
    """基于意图正确性"""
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
                predicted = result.get("intent", "")
                correct = list(intent_vocab.keys())[labels[i]]
                
                if predicted == correct:
                    rewards[i, j] = 1.0
                elif predicted in intent_vocab:
                    rewards[i, j] = 0.3
                else:
                    rewards[i, j] = -1.0
            except:
                rewards[i, j] = -1.0
    
    return rewards


def confidence_reward(
    responses: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
) -> torch.Tensor:
    """基于置信度分数"""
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
                rewards[i, j] = confidence
            except:
                rewards[i, j] = -0.5
    
    return rewards


def combined_reward(
    responses: torch.Tensor,
    labels: torch.Tensor,
    values: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    intent_vocab: Dict[str, int],
    weights: Dict[str, float] = None,
) -> torch.Tensor:
    """多目标组合奖励"""
    if weights is None:
        weights = {
            "accuracy": 0.6,
            "confidence": 0.2,
            "value": 0.2,
        }
    
    batch_size, group_size = responses.shape[:2]
    
    # 计算各部分奖励
    r_accuracy = intent_correctness_reward(
        responses, labels, tokenizer, intent_vocab
    )
    r_confidence = confidence_reward(responses, tokenizer)
    r_value = values[:, :, -1]
    
    # 标准化到 [0, 1]
    r_accuracy = (r_accuracy + 1.0) / 2.0
    r_confidence = torch.clamp(r_confidence, 0, 1)
    r_value = torch.sigmoid(r_value)
    
    # 组合
    rewards = (
        weights["accuracy"] * r_accuracy +
        weights["confidence"] * r_confidence +
        weights["value"] * r_value
    )
    
    return rewards
EOF
```

### 步骤 2: 修改 Trainer 使用自定义奖励

```python
# 在 src/llamafactory/train/grpo/trainer.py 中修改 _generate_and_score 方法

def _generate_and_score(self, batch: dict[str, torch.Tensor]) -> tuple:
    """为每个 prompt 生成多个候选回答并评分"""
    
    # ... 生成代码保持不变 ...
    
    # 修改: 选择奖励函数
    if self.finetuning_args.grpo_reward_type == "default":
        rewards = values[:, -1].cpu()
    
    elif self.finetuning_args.grpo_reward_type == "intent_correctness":
        from .reward_functions import intent_correctness_reward
        rewards = intent_correctness_reward(
            responses, 
            batch.get("labels"),
            self.tokenizer,
            self.model_args.intent_vocab,
        )
    
    elif self.finetuning_args.grpo_reward_type == "combined":
        from .reward_functions import combined_reward
        rewards = combined_reward(
            responses,
            batch.get("labels"),
            values,
            self.tokenizer,
            self.model_args.intent_vocab,
        )
    
    return queries, responses, rewards, old_logprobs, values
```

### 步骤 3: 配置文件中指定奖励函数

```yaml
# examples/train_lora/intent_grpo.yaml

### method
stage: grpo
grpo_group_size: 4
grpo_reward_type: combined  # 选择: default, intent_correctness, combined

### 奖励权重 (可选)
grpo_reward_weights: |
  {
    "accuracy": 0.6,
    "confidence": 0.2,
    "value": 0.2
  }
```

---

## 📈 奖励函数效果对比

| 函数 | 准确度 | 收敛速度 | 稳定性 | 推荐场景 |
|------|--------|---------|--------|---------|
| Value Head | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 快速原型 |
| Correctness | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | 分类任务 |
| Confidence | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | 不确定性 |
| Combined | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **推荐** |

---

## 💡 设计建议

### 对于意图识别任务:

1. **初始阶段** (0-500 步):
   使用 `default` 或 `confidence`
   - 简单快速
   - 给训练一个基础

2. **中期** (500-5000 步):
   切换到 `combined`
   - 多信号指导
   - 性能稳定提升

3. **后期** (5000+ 步):
   微调权重
   - 精细优化
   - 根据验证集调整

### 关键指标:

```
监控这三个指标来评估奖励函数:

loss ↓ (下降)        → 学习有效
reward ↑ (上升)      → 生成质量改进
accuracy ↑ (上升)    → 意图识别改进

理想曲线:
Step    Loss    Reward    Accuracy
10      1.20    0.30      0.50
100     0.80    0.65      0.72
500     0.50    0.85      0.85
1000    0.35    0.92      0.90 ✅
```

---

## 🎯 快速开始

### 使用默认值开始:

```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

### 后切换到组合奖励 (推荐):

修改配置:
```yaml
grpo_reward_type: combined
```

然后继续训练。

---

## 📚 相关文件

- 实现: `src/llamafactory/train/grpo/trainer.py`
- 配置: `examples/train_lora/intent_grpo.yaml`
- 自定义函数: `src/llamafactory/train/grpo/reward_functions.py` (待创建)
