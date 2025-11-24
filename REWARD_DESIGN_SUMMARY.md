# 🎯 GRPO 奖励函数设计总结

## 核心概念

**当前实现**: 使用 **Value Head 预测 + Group-Wise 相对优势**

### 工作流程

```
┌─────────────────────────────────────────────────────┐
│ 1. 为每个 prompt 生成多个候选回答 (group_size=4)   │
│    Prompt → 模型 → [回答1, 回答2, 回答3, 回答4]     │
└─────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────┐
│ 2. 通过奖励函数评分                               │
│    回答 → 奖励函数 → [分数1, 分数2, 分数3, 分数4]  │
│                                                   │
│    支持的函数:                                    │
│    • Default: value head 预测                     │
│    • Intent: 意图准确性                          │
│    • Confidence: 置信度                          │
│    • Format: 格式完整性                          │
│    • Combined: 多目标组合 ⭐ 推荐                │
└─────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────┐
│ 3. 计算相对优势                                    │
│    advantage = reward - mean(rewards_in_group)    │
│                                                   │
│    例: rewards = [1.0, -1.0, 0.5, -0.5]          │
│         mean = 0.0                               │
│         advantage = [1.0, -1.0, 0.5, -0.5]       │
└─────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────┐
│ 4. PPO 策略更新                                    │
│    根据 advantage 函数更新模型参数                │
│    loss = -min(ratio*adv, clip(ratio)*adv)       │
└─────────────────────────────────────────────────────┘
```

---

## 五种奖励函数详解

### 1️⃣ Default (Value Head 预测)

**实现**:
```python
rewards = values[:, :, -1]  # 取最后 token 的 value
```

**工作原理**:
- 模型最后一层有 value head (线性层)
- 对生成的回答执行前向传播
- 取最后位置的 value 作为奖励

**优点**:
- ✅ 无需训练奖励模型
- ✅ 无需额外数据标签
- ✅ 自适应学习

**缺点**:
- ❌ 初期随机初始化, 信号弱
- ❌ 需要足够的训练步数才能稳定
- ❌ 可能导致局部最优

**适用场景**: 快速原型验证, 没有标签的场景

**示例**:
```
回答1 → value head → 0.5
回答2 → value head → 0.2

奖励: [0.5, 0.2]
相对优势: [0.2, -0.1]
```

---

### 2️⃣ Intent (意图准确性)

**实现**:
```python
def intent_correctness_reward(responses, labels, tokenizer, intent_vocab):
    for response, label in zip(responses, labels):
        predicted_intent = json.loads(response)["intent"]
        correct_intent = intent_vocab[label]
        
        if predicted_intent == correct_intent:
            return 1.0    # 完全正确
        elif predicted_intent in intent_vocab:
            return 0.3    # 有效但错误
        else:
            return -1.0   # 无效或完全错误
```

**工作原理**:
- 解析模型输出的 JSON 格式
- 提取预测的意图
- 与正确标签比对

**优点**:
- ✅ 直接明确的监督信号
- ✅ 快速收敛
- ✅ 可解释性强

**缺点**:
- ❌ 需要标签数据
- ❌ 可能过早收敛到局部最优
- ❌ 不考虑置信度等其他因素

**适用场景**: 意图分类任务 (你的使用场景)

**示例**:
```
输入: "我要查询订单"
正确意图: order_query

回答1: {"intent": "order_query", "confidence": 0.95}
       → 预测正确 → +1.0

回答2: {"intent": "payment", "confidence": 0.70}
       → 预测错误但有效 → +0.3

回答3: {"intent": "unknown_intent", "confidence": 0.5}
       → 无效意图 → -1.0

奖励: [1.0, 0.3, -1.0]
平均: 0.43
相对优势: [0.57, -0.13, -0.43]
```

---

### 3️⃣ Confidence (置信度)

**实现**:
```python
def confidence_reward(responses, tokenizer, min_confidence=0.3):
    for response in responses:
        confidence = json.loads(response)["confidence"]
        # 鼓励高置信度, 惩罚低置信度
        if confidence >= min_confidence:
            return (confidence - min_confidence) / (1 - min_confidence)
        else:
            return -1.0
```

**工作原理**:
- 提取模型输出的置信度分数
- 线性转换到 [-1, 1] 范围
- 鼓励高置信度的预测

**优点**:
- ✅ 简单直接
- ✅ 鼓励模型给出明确的预测
- ✅ 可调节敏感度

**缺点**:
- ❌ 不考虑准确性
- ❌ 可能鼓励错误但高置信的预测
- ❌ 容易过拟合到形式

**适用场景**: 需要高置信度的不确定性估计任务

**示例**:
```
回答1: confidence = 0.95 → +0.93 (高置信, 鼓励)
回答2: confidence = 0.50 → +0.29 (中置信, 鼓励)
回答3: confidence = 0.20 → -1.0  (低置信, 惩罚)

奖励: [0.93, 0.29, -1.0]
```

---

### 4️⃣ Format (格式完整性)

**实现**:
```python
def format_correctness_reward(responses, tokenizer, required_fields=None):
    if required_fields is None:
        required_fields = ["intent", "confidence", "entities"]
    
    for response in responses:
        result = json.loads(response)
        num_fields = sum(1 for f in required_fields if f in result)
        completeness = num_fields / len(required_fields)
        return completeness * 2.0 - 1.0  # [-1, 1]
```

**工作原理**:
- 解析 JSON 输出
- 检查必需字段是否存在
- 根据完整性给分

**优点**:
- ✅ 简单可控
- ✅ 强制结构化输出
- ✅ 容易实现

**缺点**:
- ❌ 不检查内容质量
- ❌ 空值也算作完整
- ❌ 不分化质量

**适用场景**: 结构化输出任务, 作为约束条件

**示例**:
```
回答1: 有 intent/confidence/entities (3/3) → 1.0
回答2: 有 intent/confidence (2/3) → 0.33
回答3: 只有 intent (1/3) → -0.33

奖励: [1.0, 0.33, -0.33]
```

---

### 5️⃣ Combined (多目标组合) ⭐ 推荐

**实现**:
```python
def combined_reward(responses, labels, values, tokenizer, intent_vocab, weights=None):
    if weights is None:
        weights = {
            "accuracy": 0.5,      # 最重要
            "confidence": 0.2,
            "format": 0.15,
            "value": 0.15,
        }
    
    r_accuracy = intent_correctness_reward(...)
    r_confidence = confidence_reward(...)
    r_format = format_correctness_reward(...)
    r_value = values[:, :, -1]
    
    # 标准化到 [0, 1]
    r_accuracy = (r_accuracy + 1.0) / 2.0
    r_confidence = (r_confidence + 1.0) / 2.0
    r_format = (r_format + 1.0) / 2.0
    r_value = sigmoid(r_value)
    
    # 加权组合
    rewards = (
        weights["accuracy"] * r_accuracy +
        weights["confidence"] * r_confidence +
        weights["format"] * r_format +
        weights["value"] * r_value
    )
    
    # 转换回 [-1, 1]
    return rewards * 2.0 - 1.0
```

**工作原理**:
- 计算四个子奖励
- 标准化到统一范围
- 加权组合

**优点**:
- ✅ 全面考虑多个因素
- ✅ 平衡不同目标
- ✅ 更稳定更鲁棒
- ✅ 最终性能更优

**缺点**:
- ❌ 需要调参
- ❌ 计算成本略高
- ❌ 配置更复杂

**适用场景**: 生产环境, 复杂任务, 需要最优性能

**示例**:
```
权重: accuracy=0.5, confidence=0.2, format=0.15, value=0.15

回答1: 正确, 高置信, 格式完整, 值高
  准确度: +1.0 → 1.0 → ×0.5 = 0.50
  置信度: +0.8 → 0.9 → ×0.2 = 0.18
  格式:   +1.0 → 1.0 → ×0.15 = 0.15
  值:     +0.5 → 0.62 → ×0.15 = 0.09
  ────────────────────────────────────
  总计:                         0.92

回答2: 错误, 中置信, 格式不完整, 值低
  准确度: -1.0 → 0.0 → ×0.5 = 0.00
  置信度: +0.3 → 0.65 → ×0.2 = 0.13
  格式:   -0.3 → 0.35 → ×0.15 = 0.05
  值:     -0.5 → 0.38 → ×0.15 = 0.06
  ────────────────────────────────────
  总计:                         0.24

综合奖励: [0.92, 0.24]
```

---

## 🎯 对于意图识别任务的建议

### 阶段 1: 快速验证 (第 1-2 天)

```yaml
grpo_reward_type: intent
max_samples: 100
num_train_epochs: 1
```

**目标**: 验证想法可行性
**预期**: 快速收敛, loss 大幅下降

### 阶段 2: 系统训练 (第 3-7 天)

```yaml
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.5,
    "confidence": 0.2,
    "format": 0.15,
    "value": 0.15
  }
max_samples: 5000
num_train_epochs: 3
```

**目标**: 获得基线性能
**预期**: 稳定上升, 准确度 > 85%

### 阶段 3: 精调优化 (第 8-14 天)

```yaml
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.6,      # ↑ 提高
    "confidence": 0.15,   # ↓ 降低
    "format": 0.15,
    "value": 0.1
  }
num_train_epochs: 5
ppo_whiten_rewards: true
learning_rate: 1.0e-6
```

**目标**: 最优性能
**预期**: 准确度 > 90%

---

## 📊 监控指标

训练时重点关注:

```
Step 100:
  loss = 0.85        ✓ 下降
  reward = 0.50      ✓ 上升
  advantage = 0.08   ✓ 非零
  accuracy = 62%     ✓ 改进

Step 500:
  loss = 0.55        ✓ 继续下降
  reward = 0.72      ✓ 继续上升
  advantage = 0.15   ✓ 增大
  accuracy = 80%     ✓ 显著改进

Step 1000:
  loss = 0.38        ✓ 最终收敛
  reward = 0.85      ✓ 稳定高位
  advantage = 0.22   ✓ 充分分化
  accuracy = 92%     ✓ 达到目标
```

---

## 🔧 快速调试

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| Loss 不下降 | 奖励信号太弱 | 增加 accuracy 权重, 或切换到 intent |
| 过早收敛 | 信号过强 | 降低 accuracy 权重, 增加 confidence 权重 |
| 不稳定 | 奖励波动太大 | 启用 ppo_whiten_rewards: true |
| 准确度低 | 学习率太高 | 降低 learning_rate |
| 显存爆炸 | group_size 太大 | 减小 group_size: 4 → 2 |

---

## 📁 相关文件

**核心实现**:
- `src/llamafactory/train/grpo/trainer.py` - 主训练器
- `src/llamafactory/train/grpo/reward_functions.py` - 奖励函数库 (新建)

**配置**:
- `examples/train_lora/intent_grpo.yaml` - 配置模板

**文档**:
- `GRPO_REWARD_FUNCTION.md` - 详细实现指南
- `REWARD_FUNCTION_COMPARISON.md` - 对比和选择指南
- `REWARD_FUNCTION_SUMMARY.txt` - 快速参考

---

## 🚀 立即开始

```bash
# 使用推荐配置训练
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

关键配置:
```yaml
stage: grpo
grpo_reward_type: combined      # 推荐
grpo_group_size: 4
max_samples: 5000
num_train_epochs: 3
```

---

**完成!** 你现在完全理解了 GRPO 奖励函数的设计和实现。

选择 `combined` 并开始训练吧! 🎉
