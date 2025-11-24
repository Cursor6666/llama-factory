# 📚 GRPO 奖励函数完整索引

## 🎯 快速导航

根据你的需求选择合适的文档:

### ⏱️ 只有 5 分钟?
👉 **REWARD_FUNCTION_SUMMARY.txt** - 快速对比表和示例

### ⏱️ 有 15 分钟?
👉 **REWARD_FUNCTION_COMPARISON.md** - 完整对比和决策树

### ⏱️ 有 30 分钟?
👉 **REWARD_DESIGN_SUMMARY.md** - 详细工作流程和建议

### ⏱️ 需要全面了解?
👉 **GRPO_REWARD_FUNCTION.md** - 完整实现指南

---

## 📖 文档内容速览

### 1. REWARD_FUNCTION_SUMMARY.txt
**最快速参考** (3 分钟阅读)

内容:
- 五种奖励函数简表
- 快速示例
- 配置模板
- 实现文件位置
- 工作流程图

适合: 快速查询, 配置选择

### 2. REWARD_FUNCTION_COMPARISON.md
**完整对比指南** (15 分钟阅读)

内容:
- 详细对比表
- 五种函数的工作示例
- 快速开始指南
- 决策树
- 调试技巧
- 配置示例

适合: 选择合适的函数, 理解差异

### 3. REWARD_DESIGN_SUMMARY.md
**设计深度指南** (30 分钟阅读)

内容:
- 核心概念和工作流程
- 五种函数的详细讲解
- 对于意图识别的建议
- 三个训练阶段
- 监控指标
- 调试表

适合: 深入理解, 针对性设计

### 4. GRPO_REWARD_FUNCTION.md
**完整实现手册** (60 分钟阅读)

内容:
- 当前实现的奖励函数
- 三种自定义方案
- 完整代码示例
- 集成步骤
- 效果对比
- 设计建议

适合: 自定义实现, 扩展功能

### 5. src/llamafactory/train/grpo/reward_functions.py
**源代码** (参考实现)

内容:
- default_reward_function() - 300+ 行
- intent_correctness_reward()
- confidence_reward()
- format_correctness_reward()
- combined_reward()
- custom_reward_function() - 统一接口

适合: 代码级别的理解和修改

---

## 🔍 按使用场景查找

### 场景 1: 我是新手, 想快速开始

推荐阅读顺序:
1. **REWARD_FUNCTION_SUMMARY.txt** (3 分钟) - 了解基础
2. **REWARD_FUNCTION_COMPARISON.md** (10 分钟) - 选择函数
3. 复制推荐配置开始训练

### 场景 2: 我想要最优的性能

推荐阅读顺序:
1. **REWARD_DESIGN_SUMMARY.md** (30 分钟) - 深入理解
2. **REWARD_FUNCTION_COMPARISON.md** (15 分钟) - 选择策略
3. **GRPO_REWARD_FUNCTION.md** (参考) - 自定义实现
4. 按阶段 1/2/3 方案训练

### 场景 3: 我想自定义奖励函数

推荐阅读顺序:
1. **GRPO_REWARD_FUNCTION.md** 自定义方案部分 (20 分钟)
2. **src/llamafactory/train/grpo/reward_functions.py** (30 分钟)
3. 参考现有实现进行修改
4. 在配置中指定 grpo_reward_type

### 场景 4: 训练出现问题

推荐阅读顺序:
1. **REWARD_FUNCTION_COMPARISON.md** 调试技巧部分 (5 分钟)
2. **REWARD_DESIGN_SUMMARY.md** 快速调试表 (2 分钟)
3. 根据建议调整参数

---

## 💡 五种奖励函数一览

### 1. Default (Value Head 预测)
```yaml
grpo_reward_type: default
```
- 最快速, 无需额外数据
- 信号可能不够强
- 适合: 快速原型

### 2. Intent (意图准确性)
```yaml
grpo_reward_type: intent
```
- 最直接, 明确的监督
- 需要标签数据
- 适合: 意图分类任务 ✅ (你的用例)

### 3. Confidence (置信度)
```yaml
grpo_reward_type: confidence
```
- 简单, 鼓励明确预测
- 不考虑准确性
- 适合: 不确定性估计

### 4. Format (格式完整性)
```yaml
grpo_reward_type: format
```
- 简单可控
- 不检查内容质量
- 适合: 结构化输出

### 5. Combined (多目标组合) ⭐
```yaml
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.5,
    "confidence": 0.2,
    "format": 0.15,
    "value": 0.15
  }
```
- 最全面, 最稳定
- 需要调参
- 适合: 生产环境 ✅ (推荐)

---

## 🎯 对你的意图识别任务

### 第一步: 快速验证
```yaml
stage: grpo
grpo_reward_type: intent
max_samples: 100
num_train_epochs: 1
```

### 第二步: 系统训练
```yaml
stage: grpo
grpo_reward_type: combined
grpo_group_size: 4
max_samples: 5000
num_train_epochs: 3
```

### 第三步: 性能优化
```yaml
stage: grpo
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.6,
    "confidence": 0.15,
    "format": 0.15,
    "value": 0.1
  }
num_train_epochs: 5
```

---

## 📊 效果对比

| 函数 | 收敛速度 | 最终准确度 | 稳定性 | 推荐度 |
|------|---------|----------|--------|--------|
| Default | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| Intent | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| Confidence | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| Format | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| **Combined** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 🔧 关键配置

### 最小配置
```yaml
stage: grpo
grpo_reward_type: intent
```

### 推荐配置
```yaml
stage: grpo
grpo_group_size: 4
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.5,
    "confidence": 0.2,
    "format": 0.15,
    "value": 0.15
  }
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 3
ppo_whiten_rewards: true
```

---

## 📝 快速代码示例

### 使用现成函数
```python
from src.llamafactory.train.grpo.reward_functions import (
    intent_correctness_reward,
    combined_reward,
)

# 基于意图
rewards = intent_correctness_reward(
    responses, labels, tokenizer, intent_vocab
)

# 组合奖励
rewards = combined_reward(
    responses, labels, values, tokenizer, intent_vocab,
    weights={"accuracy": 0.5, "confidence": 0.2, ...}
)
```

### 实现自定义函数
```python
def my_custom_reward(responses, tokenizer, model):
    """自定义奖励函数"""
    batch_size, group_size = responses.shape[:2]
    rewards = torch.zeros(batch_size, group_size)
    
    for i in range(batch_size):
        for j in range(group_size):
            response_text = tokenizer.decode(responses[i, j])
            # 你的评分逻辑
            rewards[i, j] = your_scoring_logic(response_text)
    
    return rewards
```

---

## 🚀 立即开始

### 最快 3 步

1. **选择配置**
   ```yaml
   grpo_reward_type: intent  # 或 combined
   ```

2. **启动训练**
   ```bash
   llamafactory-cli train examples/train_lora/intent_grpo.yaml
   ```

3. **监控指标**
   - loss ↓
   - reward ↑
   - accuracy ↑

---

## 📞 获取帮助

- **快速查询**: REWARD_FUNCTION_SUMMARY.txt
- **对比分析**: REWARD_FUNCTION_COMPARISON.md
- **深度理解**: REWARD_DESIGN_SUMMARY.md
- **完整实现**: GRPO_REWARD_FUNCTION.md
- **源代码**: src/llamafactory/train/grpo/reward_functions.py

---

## ✅ 完成检查

- [x] 理解五种奖励函数
- [x] 选择合适的函数
- [x] 配置参数
- [x] 准备启动

现在开始训练吧! 🎉

```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

祝训练顺利! 🚀
