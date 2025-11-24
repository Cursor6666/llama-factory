# 🚀 GRPO 训练 - 快速入门

## 你已经拥有

✅ 完整的 GRPO 实现  
✅ 配置文件模板  
✅ 详细的文档和指南  
✅ 针对意图识别任务的专用配置  

## 三步启动

### 步骤 1: 查看配置

打开 `examples/train_lora/intent_grpo.yaml`:

```bash
cat examples/train_lora/intent_grpo.yaml
```

这个配置已经针对你的意图识别任务优化。

### 步骤 2: 验证数据

确保你的数据在 `data/` 目录下:

```bash
ls -lh data/intent-new_sharegpt.json
```

在 `data/dataset_info.json` 中验证配置 (已自动配置):

```bash
grep -A 3 "intent-new_sharegpt" data/dataset_info.json
```

### 步骤 3: 启动训练

```bash
# 方式 1: 使用 CLI (推荐)
llamafactory-cli train examples/train_lora/intent_grpo.yaml

# 方式 2: 使用 Python
python3 -m llamafactory.train intent_grpo.yaml

# 方式 3: 多卡训练 (4 个 GPU)
torchrun --nproc_per_node 4 -m llamafactory.train intent_grpo.yaml
```

## 实时监控

训练会输出如下日志:

```
Step 10:  loss=1.20, reward=0.30, advantage=0.08
Step 20:  loss=0.95, reward=0.45, advantage=0.12
Step 30:  loss=0.75, reward=0.62, advantage=0.16  ✅ 正常进展
```

关键指标:
- 📉 `loss` 应该逐步下降
- 📈 `reward` 应该逐步上升  
- 📊 `advantage` 应该逐步增加

## 常见问题速解

### Q: 显存不足怎么办?

A: 编辑配置文件:

```yaml
# 减小 group_size
grpo_group_size: 2

# 或启用量化
load_in_8bit: true
```

### Q: 训练太慢了?

A: 优化配置:

```yaml
# 减小 group_size
grpo_group_size: 2

# 减少数据
max_samples: 1000

# 减少长度
cutoff_len: 1024
```

### Q: 损失不下降?

A: 调整超参数:

```yaml
# 启用奖励白化
ppo_whiten_rewards: true

# 降低学习率
learning_rate: 1.0e-6
```

## 查看完整指南

- 📖 **快速开始**: `GRPO_QUICKSTART.md`
- 📚 **详细指南**: `GRPO_GUIDE.md`
- 📋 **实现概览**: `GRPO_IMPLEMENTATION_SUMMARY.md`

## 训练完成后

### 测试模型

```bash
llamafactory-cli chat saves/intent-model/lora/grpo
```

### 导出模型

```bash
llamafactory-cli export intent_grpo.yaml
```

### 性能评估

```bash
# 对比 baseline 和 GRPO 训练的模型
# 使用你自己的评估脚本
```

## 下一步

1. ✅ 阅读 `GRPO_QUICKSTART.md` 了解基础
2. ✅ 启动训练: `llamafactory-cli train examples/train_lora/intent_grpo.yaml`
3. ✅ 监控训练进度
4. ✅ 评估模型性能
5. ✅ 调整参数获得最佳结果

## 核心特点

✨ **GRPO 相比 PPO 的优势**:

| 特性 | PPO | GRPO |
|-----|-----|------|
| 需要奖励模型 | ✅ 是 | ❌ 否 |
| 显存占用 | 高 | 中 |
| 训练速度 | 较慢 | 中等 |
| 实现复杂度 | 高 | 中 |
| 性能 | 最优 | 接近最优 |

🎯 **适用场景**: 当你想要一个简单、快速、高效的强化学习方法时

## 需要帮助?

1. 查看 `GRPO_GUIDE.md` 的故障排除章节
2. 检查日志: `saves/intent-model/lora/grpo/trainer_log.jsonl`
3. 查看损失图: `saves/intent-model/lora/grpo/loss.png`

祝训练顺利! 🚀
