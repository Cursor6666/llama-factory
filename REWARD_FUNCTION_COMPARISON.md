# 🎯 GRPO 奖励函数对比与选择指南

## 快速对比表

| 奖励函数 | 工作原理 | 优点 | 缺点 | 推荐场景 |
|---------|--------|------|------|---------|
| **Default** | Value Head 预测 | 快速, 无需标签 | 信号弱, 可能不稳定 | 快速原型 |
| **Intent** | 对比正确标签 | 直接, 可解释 | 需要标签, 可能过拟合 | 分类任务 |
| **Confidence** | 回答置信度 | 鼓励明确预测 | 不考虑准确性 | 不确定性任务 |
| **Format** | 检查字段完整性 | 简单, 可控 | 不检查内容 | 结构化输出 |
| **Combined ✅** | 四者加权组合 | 全面, 稳定 | 需要调参 | **推荐** |

---

## 📊 奖励函数工作示例

### 场景: 意图识别

**输入**: "我要查询我的订单"
**正确意图**: "order_query"

#### 1️⃣ Default (Value Head)
```
生成回答1: {"intent": "order_query", "confidence": 0.8}
生成回答2: {"intent": "payment", "confidence": 0.6}

value head 评分:
回答1 → 0.5 (随机初始化)
回答2 → 0.2 (随机初始化)

奖励: [0.5, 0.2] ❌ 无法区分质量
```

#### 2️⃣ Intent (准确性)
```
回答1 ✅ 正确 → +1.0
回答2 ❌ 错误 → -1.0

奖励: [1.0, -1.0] ✅ 明确反馈
```

#### 3️⃣ Confidence (置信度)
```
回答1: confidence=0.8 → +0.6 (高置信)
回答2: confidence=0.6 → +0.2 (中置信)

奖励: [0.6, 0.2] ⚠️ 无法区分对错
```

#### 4️⃣ Format (格式完整性)
```
回答1: 有 intent/confidence/entities → +1.0
回答2: 缺少 entities → +0.33

奖励: [1.0, 0.33] ⚠️ 无法区分对错
```

#### 5️⃣ Combined (综合)
```
准确度:  回答1=1.0, 回答2=0.0  (权重 0.5)
置信度:  回答1=0.6, 回答2=0.2  (权重 0.2)
格式:    回答1=1.0, 回答2=0.33 (权重 0.15)
值函数:  回答1=0.5, 回答2=0.2  (权重 0.15)

综合奖励:
回答1 = 0.5×1.0 + 0.2×0.6 + 0.15×1.0 + 0.15×0.5 = 0.755 ✅
回答2 = 0.5×0.0 + 0.2×0.2 + 0.15×0.33 + 0.15×0.2 = 0.095 ❌
```

---

## 🚀 快速开始指南

### 方案 A: 最简单 (推荐新手)

```yaml
# examples/train_lora/intent_grpo.yaml

stage: grpo
grpo_group_size: 4
grpo_reward_type: intent  # 基于意图准确性

# 确保数据包含标签
```

**优点**: 快速, 直观, 效果好
**缺点**: 需要标签数据

---

### 方案 B: 最稳定 (推荐生产)

```yaml
stage: grpo
grpo_group_size: 4
grpo_reward_type: combined  # 多目标组合

# 权重配置 (可选)
grpo_reward_weights: |
  {
    "accuracy": 0.5,
    "confidence": 0.2,
    "format": 0.15,
    "value": 0.15
  }
```

**优点**: 稳定, 鲁棒, 全面
**缺点**: 需要调参

---

### 方案 C: 最快速 (快速原型)

```yaml
stage: grpo
grpo_group_size: 4
grpo_reward_type: default  # Value Head
```

**优点**: 无需额外配置, 训练快
**缺点**: 可能不稳定

---

## 🎯 选择决策树

```
╔═══════════════════════════════════════════════════════════╗
║          我应该选择哪个奖励函数?                          ║
╠═══════════════════════════════════════════════════════════╣
║                                                           ║
║  1. 我有标签数据吗?                                     ║
║     ├─ 是 → 2. 我是否有验证数据?                        ║
║     │        ├─ 是 → 选择 "combined" (最佳) ⭐⭐⭐     ║
║     │        └─ 否 → 选择 "intent" (稳妥) ⭐⭐⭐       ║
║     │                                                   ║
║     └─ 否 → 3. 我需要高置信度吗?                        ║
║            ├─ 是 → 选择 "confidence" ⭐⭐            ║
║            └─ 否 → 选择 "default" (快速) ⭐⭐        ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
```

---

## 📈 训练曲线预期

### 使用 Intent 奖励

```
Step  Loss    Reward  Accuracy
10    1.20    -0.30   0.40
100   0.75    0.45    0.65
500   0.50    0.75    0.82
1000  0.35    0.88    0.90 ✅
```

**特点**: 快速上升, 可能过早收敛

### 使用 Combined 奖励

```
Step  Loss    Reward  Accuracy
10    1.20    0.20    0.45
100   0.85    0.50    0.60
500   0.55    0.72    0.80
1000  0.38    0.85    0.92 ✅
```

**特点**: 稳定上升, 长期最优

---

## 💡 实战建议

### 第一周: 快速验证

```yaml
# 阶段 1: 验证想法 (第 1-2 天)
stage: grpo
grpo_reward_type: default
max_samples: 100
num_train_epochs: 1
```

快速看效果。

### 第二周: 系统训练

```yaml
# 阶段 2: 系统训练 (第 3-7 天)
stage: grpo
grpo_reward_type: intent  # 或 combined
max_samples: 5000
num_train_epochs: 3
```

获得基线性能。

### 第三周: 精调优化

```yaml
# 阶段 3: 精调 (第 8-14 天)
stage: grpo
grpo_reward_type: combined
grpo_reward_weights: |
  {
    "accuracy": 0.6,      # ↑ 提高准确度权重
    "confidence": 0.15,
    "format": 0.15,
    "value": 0.1
  }
num_train_epochs: 5
```

最终优化。

---

## 🔍 调试技巧

### 问题 1: Loss 不下降

```yaml
# 原因: 奖励信号太弱
# 解决:
grpo_reward_type: intent  # 切换到更强的信号
# 或增加权重
grpo_reward_weights: |
  {
    "accuracy": 0.8,  # ↑ 增加
    ...
  }
```

### 问题 2: 过度拟合

```yaml
# 原因: 信号过强, 没有多样性
# 解决:
grpo_reward_type: combined  # 平衡多个信号
grpo_reward_weights: |
  {
    "accuracy": 0.4,  # ↓ 降低
    "confidence": 0.3,  # ↑ 增加
    ...
  }
```

### 问题 3: 训练不稳定

```yaml
# 原因: 奖励信号变化太大
# 解决:
grpo_reward_type: combined  # 平滑化
learning_rate: 1.0e-6  # ↓ 降低学习率
ppo_whiten_rewards: true  # ✓ 启用标准化
```

---

## 📝 配置文件示例

### 最小配置

```yaml
stage: grpo
grpo_reward_type: intent
max_samples: 1000
per_device_train_batch_size: 1
learning_rate: 5.0e-6
num_train_epochs: 3
```

### 推荐配置

```yaml
stage: grpo
grpo_group_size: 4
grpo_reward_type: combined

# 奖励权重
grpo_reward_weights: |
  {
    "accuracy": 0.5,
    "confidence": 0.2,
    "format": 0.15,
    "value": 0.15
  }

# 训练参数
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 3
max_samples: 5000

# 稳定性
ppo_whiten_rewards: true
ppo_target: 6.0
max_grad_norm: 1.0

# 监控
logging_steps: 10
save_steps: 500
plot_loss: true
```

---

## ✅ 验证清单

训练前检查:

- [ ] 选择了合适的 grpo_reward_type
- [ ] 数据格式符合要求
- [ ] 有足够的 GPU 显存
- [ ] 配置文件语法正确

训练中监控:

- [ ] Loss 稳定下降
- [ ] Reward 逐步上升
- [ ] Accuracy 持续改进
- [ ] 无 OOM 错误

---

## 🎓 深度学习

详细说明见:
- `GRPO_REWARD_FUNCTION.md` - 完整函数实现
- `src/llamafactory/train/grpo/reward_functions.py` - 源代码

快速参考见:
- `GRPO_CHEATSHEET.md` - 速查表
- `GRPO_QUICKSTART.md` - 快速开始

---

**立即开始**: 复制推荐配置, 运行训练!

```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```
