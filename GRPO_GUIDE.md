# GRPO (Group Relative Policy Optimization) 使用指南

## 概述

GRPO (Group Relative Policy Optimization) 是一种创新的强化学习方法，相比 PPO 具有以下优势：

1. **无需奖励模型**: GRPO 不需要单独训练奖励模型，直接使用模型生成的多个候选回答进行相对优化
2. **更高效**: 通过 group-wise 的相对优势计算，提高了样本效率
3. **更简单**: 减少了训练流程的复杂性
4. **更稳定**: 相对排名比绝对分数更稳定

## GRPO 工作流程

### 核心算法

1. **候选生成阶段**: 对每个 prompt 生成 `group_size` 个候选回答
2. **评分阶段**: 使用模型的 value head 对候选进行评分
3. **优势计算**: 在 group 内使用相对排名计算优势函数
   - `Advantage = Reward - mean(Rewards in group)`
4. **策略更新**: 使用 PPO-style 梯度更新

### 与其他方法的比较

| 方法 | 数据格式 | 是否需要奖励模型 | 计算效率 | 训练复杂度 |
|-----|---------|-----------------|---------|----------|
| SFT | prompt -> response | ❌ | 高 | 低 |
| DPO | prompt -> [chosen, rejected] | ❌ | 高 | 中 |
| PPO | prompt -> response | ✅ | 中 | 高 |
| GRPO | prompt -> response | ❌ | 中-高 | 中 |

## 快速开始

### 前置条件

- 安装 LLaMA-Factory
- 准备训练数据（使用普通的 SFT 格式）

### 基础使用

1. **准备数据**

使用标准的 ShareGPT 格式数据：

```json
[
  {
    "conversations": [
      {
        "from": "human",
        "value": "What is machine learning?"
      },
      {
        "from": "gpt",
        "value": "Machine learning is a branch of AI..."
      }
    ]
  }
]
```

在 `data/dataset_info.json` 中配置：

```json
{
  "my_dataset": {
    "file_name": "my_data.json",
    "formatting": "sharegpt"
  }
}
```

2. **创建训练配置文件**

基于 `examples/train_lora/llama3_lora_grpo.yaml` 创建你的配置：

```yaml
### model
model_name_or_path: your-base-model
trust_remote_code: true

### method
stage: grpo
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: all

### dataset
dataset: my_dataset
template: llama3
cutoff_len: 2048

### GRPO specific
grpo_group_size: 4  # 每个 prompt 生成 4 个候选

### training
per_device_train_batch_size: 1
learning_rate: 5.0e-6
num_train_epochs: 3.0
output_dir: saves/my_model/lora/grpo
```

3. **启动训练**

```bash
llamafactory-cli train your_grpo_config.yaml
```

## 参数说明

### 核心参数

#### `grpo_group_size` (默认: 4)
- **含义**: 每个 prompt 生成的候选回答数量
- **范围**: 2-8 (推荐)
- **影响**: 
  - 更大的 group_size -> 更稳定的优势计算，但计算成本更高
  - 更小的 group_size -> 更快的训练，但方差更大

```yaml
grpo_group_size: 4  # 生成 4 个候选
```

#### `ppo_target` (默认: 6.0)
- **含义**: KL 散度控制参数 (当使用参考模型时)
- **范围**: 1.0 - 10.0
- **影响**:
  - 更大的值 -> 允许策略偏离参考模型更多
  - 更小的值 -> 保持与参考模型更接近

```yaml
ppo_target: 6.0
```

#### `ppo_whiten_rewards` (默认: False)
- **含义**: 是否标准化优势函数
- **影响**:
  - True -> 更稳定的梯度，更好的训练动态
  - False -> 保留原始奖励尺度

```yaml
ppo_whiten_rewards: true
```

#### `use_ref_model` (默认: True)
- **含义**: 是否使用参考模型
- **选项**:
  - True -> 使用参考模型，计算 KL 散度
  - False -> 仅使用 group 内平均作为 baseline (更快)

```yaml
use_ref_model: false  # GRPO 推荐不使用参考模型
```

### 生成参数

```yaml
max_new_tokens: 512      # 最大生成长度
temperature: 1.0         # 温度参数 (越高越随机)
top_p: 0.9              # nucleus sampling 参数
top_k: 0                # top-k sampling (0 = 禁用)
```

## 高级用法

### 1. 使用参考模型

如果你想保持与原始模型的相似性：

```yaml
use_ref_model: true
ref_model: path/to/base/model  # 可选，默认使用基础模型
ppo_target: 3.0  # KL 系数，较小值保持更接近
```

### 2. 调整 Group 大小

根据显存和时间限制调整：

```yaml
# GPU 显存充足，追求最佳性能
grpo_group_size: 8
per_device_train_batch_size: 1

# GPU 显存有限，追求速度
grpo_group_size: 2
per_device_train_batch_size: 2
```

### 3. 多机多卡训练

```bash
# 使用 4 个 GPU
torchrun --nproc_per_node 4 -m llamafactory.train your_grpo_config.yaml
```

### 4. 调试模式

创建一个小规模的测试配置：

```yaml
max_samples: 100        # 只用 100 个样本
logging_steps: 5        # 每 5 步输出日志
save_steps: 50          # 每 50 步保存一次
num_train_epochs: 1     # 只训练 1 个 epoch
```

### 5. 继续训练

```yaml
resume_from_checkpoint: saves/my_model/lora/grpo/checkpoint-1000
```

## 实践建议

### 数据准备

1. **数据质量**
   - GRPO 对数据质量敏感，使用高质量的指令数据
   - 确保提示和回答的多样性

2. **数据量**
   - 最少 1000 个样本
   - 推荐 10000+ 个样本以获得最佳效果

3. **数据格式**
   ```json
   [
     {
       "conversations": [
         {"from": "human", "value": "指令"},
         {"from": "gpt", "value": "高质量回答"}
       ]
     }
   ]
   ```

### 超参数调优

#### 对于不同模型大小

**小模型 (1-7B)**
```yaml
grpo_group_size: 2
learning_rate: 1.0e-5
per_device_train_batch_size: 2
```

**中型模型 (7-13B)**
```yaml
grpo_group_size: 4
learning_rate: 5.0e-6
per_device_train_batch_size: 1
```

**大型模型 (13B+)**
```yaml
grpo_group_size: 4
learning_rate: 1.0e-6
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

#### 对于不同场景

**质量优先**
```yaml
grpo_group_size: 8
learning_rate: 1.0e-6
num_train_epochs: 5
```

**速度优先**
```yaml
grpo_group_size: 2
learning_rate: 1.0e-4
num_train_epochs: 1
```

**平衡**
```yaml
grpo_group_size: 4
learning_rate: 5.0e-6
num_train_epochs: 3
```

## 故障排除

### 问题 1: 显存不足

**症状**: CUDA out of memory

**解决方案**:
```yaml
# 减少 group_size
grpo_group_size: 2

# 减少 batch size
per_device_train_batch_size: 1

# 增加梯度累积
gradient_accumulation_steps: 16

# 启用 8-bit 量化
load_in_8bit: true
```

### 问题 2: 训练不稳定

**症状**: 损失函数振荡，奖励不稳定

**解决方案**:
```yaml
# 启用奖励白化
ppo_whiten_rewards: true

# 减小学习率
learning_rate: 1.0e-6

# 增加预热步数
warmup_ratio: 0.2

# 增加 group_size
grpo_group_size: 8
```

### 问题 3: 性能没有提升

**症状**: 训练后模型效果没有改善

**解决方案**:
```yaml
# 增加训练 epoch
num_train_epochs: 5

# 使用参考模型保持一致性
use_ref_model: true

# 减小学习率，更平稳地优化
learning_rate: 1.0e-6
```

### 问题 4: 生成速度慢

**症状**: 每个 step 需要很长时间

**解决方案**:
```yaml
# 减少候选数量
grpo_group_size: 2

# 减少最大生成长度
max_new_tokens: 256

# 使用更快的采样策略
top_k: 50  # 限制 top-k 大小
top_p: 0.8

# 增加 batch size (如果显存允许)
per_device_train_batch_size: 2
```

## 监控和评估

### 关键指标

1. **loss**: 策略损失，应该逐渐下降
2. **reward**: 平均奖励分数，应该逐渐上升
3. **advantage**: 平均优势函数，反映候选质量差异

### 日志分析

训练日志示例：
```
Step 100: loss=0.45, reward=0.82, advantage=0.12
Step 200: loss=0.38, reward=0.95, advantage=0.18
Step 300: loss=0.32, reward=1.08, advantage=0.22
```

- ✅ loss 下降 -> 策略在改进
- ✅ reward 上升 -> 生成质量在提高
- ✅ advantage 增加 -> 候选之间差异更大

### 生成质量评估

使用 LLaMA-Factory 的评估工具：

```bash
llamafactory-cli chat saved_model_path
```

## 完整示例

### 你的意图识别任务

```yaml
### model
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct
trust_remote_code: true

### method
stage: grpo
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: all

### dataset
dataset: intent-new_sharegpt
template: llama3
cutoff_len: 2048
max_samples: 5000

### output
output_dir: saves/intent-model/lora/grpo
logging_steps: 50
save_steps: 500
plot_loss: true

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-5
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true

### generate
max_new_tokens: 512
top_p: 0.9
temperature: 0.7

### GRPO
grpo_group_size: 4
ppo_whiten_rewards: true
use_ref_model: false
```

启动训练：
```bash
llamafactory-cli train intent_grpo.yaml
```

## 参考资源

- 论文: https://arxiv.org/abs/2402.03300
- TRL 文档: https://huggingface.co/docs/trl
- LLaMA-Factory 文档: https://github.com/hiyouga/LLaMA-Factory

## 常见问题

**Q: GRPO 比 PPO 快多少?**
A: GRPO 避免了训练单独的奖励模型，通常快 20-30%。

**Q: 能和 DPO 结合使用吗?**
A: 可以先用 DPO 做初始对齐，再用 GRPO 优化。

**Q: 需要多少 GPU 显存?**
A: 8GB 显存可以训练 7B 模型，`group_size=2`，`batch_size=1`。

**Q: 对长序列有效吗?**
A: 是的，GRPO 支持各种长度的序列。
