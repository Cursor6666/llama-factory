# 🎯 GRPO 速查表 (Cheat Sheet)

## ⚡ 一行启动

```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

## 📝 最小化配置

```yaml
stage: grpo
dataset: intent-new_sharegpt
template: llama3
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct

# GRPO 参数
grpo_group_size: 4
use_ref_model: false
ppo_whiten_rewards: true

# 训练参数
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 3

# 输出
output_dir: saves/intent-model/lora/grpo
max_samples: 5000
```

## 📊 指标速查

| 指标 | 目标 | 异常信号 | 解决方案 |
|------|------|--------|--------|
| loss | ↓ 下降 | 平坦/上升 | ↑ 学习率或检查数据 |
| reward | ↑ 上升 | 不变 | 检查模型/数据质量 |
| advantage | ↑ 增加 | 接近 0 | ↑ group_size |

## ⚙️ 参数速查

### 显存优化
```yaml
grpo_group_size: 2              # ↓ 减小
load_in_8bit: true              # ✅ 量化
cutoff_len: 1024                # ↓ 减小
per_device_train_batch_size: 1  # (已最小)
```

### 性能优化
```yaml
grpo_group_size: 8              # ↑ 增大
ppo_whiten_rewards: true        # ✅ 白化
learning_rate: 5.0e-7           # ↓ 减小
num_train_epochs: 5             # ↑ 增加
```

### 速度优化
```yaml
grpo_group_size: 2              # ↓ 减小
max_samples: 1000               # ↓ 减少
max_new_tokens: 256             # ↓ 减小
logging_steps: 100              # ↑ 增大
```

## 🔍 快速诊断

### 问题: 显存不足
```bash
# 快速修复
sed -i 's/grpo_group_size: 4/grpo_group_size: 2/' your_config.yaml
sed -i 's/load_in_8bit: false/load_in_8bit: true/' your_config.yaml
```

### 问题: Loss 不下降
```yaml
# 检查清单
learning_rate: 5.0e-5           # ↑ 增加 10 倍
warmup_ratio: 0.1               # ✅ 添加预热
```

### 问题: 训练太慢
```yaml
# 检查清单
grpo_group_size: 2              # ↓ 减小
max_samples: 1000               # ↓ 减少数据
logging_steps: 100              # ↑ 减少输出
```

### 问题: 显存占用多
```yaml
# 检查清单
grpo_group_size: 2              # ↓ 减小
load_in_8bit: true              # ✅ 量化
gradient_checkpointing: true    # ✅ 梯度检查点
```

## 📈 三种常用配置

### 快速测试 (5-10 分钟)
```yaml
grpo_group_size: 2
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 1
max_samples: 100
```

### 标准训练 (1-2 小时)
```yaml
grpo_group_size: 4              # ← 推荐值
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 3
max_samples: 5000
```

### 高质量训练 (3-5 小时)
```yaml
grpo_group_size: 8
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.0e-6
num_train_epochs: 5
ppo_whiten_rewards: true
max_samples: 10000
```

## 🚀 常用命令

```bash
# 启动训练
llamafactory-cli train your_config.yaml

# 多卡训练
torchrun --nproc_per_node 4 -m llamafactory.train your_config.yaml

# 交互测试
llamafactory-cli chat saves/intent-model/lora/grpo

# 导出模型
llamafactory-cli export your_config.yaml

# 查看日志
tail -f saves/intent-model/lora/grpo/trainer_log.jsonl

# 查看损失图
open saves/intent-model/lora/grpo/loss.png

# 编辑配置
vim examples/train_lora/intent_grpo.yaml
```

## 💾 显存参考表

| 模型 | group=2 | group=4 | group=8 |
|------|---------|---------|---------|
| 7B   | 8GB     | 12GB    | 24GB    |
| 13B  | 12GB    | 20GB    | 32GB    |
| 34B  | 24GB    | 40GB    | 60GB+   |

## 📋 预检查清单

启动训练前检查:

- [ ] 数据文件存在: `data/intent-new_sharegpt.json`
- [ ] 数据集配置: `data/dataset_info.json` 中有 `intent-new_sharegpt`
- [ ] 配置文件: 修改了 `model_name_or_path` (使用你的模型)
- [ ] GPU 可用: `nvidia-smi` 检查显存
- [ ] 空间充足: 输出目录有足够空间 (~50GB)

## 🎛️ 一句改参

```bash
# 修改 group_size
sed -i 's/grpo_group_size: 4/grpo_group_size: 2/' config.yaml

# 修改学习率
sed -i 's/learning_rate: 5.0e-6/learning_rate: 1.0e-5/' config.yaml

# 修改样本数
sed -i 's/max_samples: 5000/max_samples: 1000/' config.yaml

# 启用量化
sed -i 's/load_in_8bit: false/load_in_8bit: true/' config.yaml

# 启用奖励白化
sed -i 's/ppo_whiten_rewards: false/ppo_whiten_rewards: true/' config.yaml
```

## 🔗 快速链接

| 资源 | 链接 |
|------|------|
| 快速开始 | `GRPO_START.md` |
| 快速指南 | `GRPO_QUICKSTART.md` |
| 完整指南 | `GRPO_GUIDE.md` |
| 实现概览 | `GRPO_IMPLEMENTATION_SUMMARY.md` |
| 完成总结 | `GRPO_COMPLETION_SUMMARY.txt` |
| 本速查表 | `GRPO_CHEATSHEET.md` |

## 📞 SOS (紧急求助)

**Q: 显存爆炸了！**
```bash
# 立即救援方案
sed -i 's/grpo_group_size: 4/grpo_group_size: 2/' config.yaml
sed -i 's/per_device_train_batch_size: 1/per_device_train_batch_size: 1/' config.yaml
sed -i 's/load_in_8bit: false/load_in_8bit: true/' config.yaml
```

**Q: Loss 不下降，急！**
```yaml
# 应急调整
learning_rate: 1.0e-4       # 增加 20 倍
warmup_ratio: 0.2           # 增加预热
ppo_whiten_rewards: true    # 启用白化
```

**Q: 训练太慢了！**
```yaml
# 加速方案
grpo_group_size: 2          # 减小
max_samples: 1000           # 用小数据集测试
logging_steps: 100          # 减少输出
```

## ✅ 验证检查

```bash
# 验证 GRPO 是否可用
python3 << EOF
from llamafactory.train.grpo import run_grpo
from llamafactory.extras.constants import TRAINING_STAGES
assert "GRPO" in TRAINING_STAGES
print("✅ GRPO 已正确安装")
EOF
```

---

**提示**: 保存此文件为浏览器书签，训练时随时查阅！

📌 最常用命令:
```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

🎯 最重要的三个参数:
- `grpo_group_size`: 4 (平衡)
- `learning_rate`: 5.0e-6 (标准)
- `num_train_epochs`: 3 (推荐)
