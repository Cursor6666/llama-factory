# GRPO 快速开始指南

## 什么是 GRPO?

GRPO (Group Relative Policy Optimization) 是一种无需奖励模型的强化学习方法：
- ✅ 不需要训练奖励模型 
- ✅ 比 PPO 更简单、更快
- ✅ 使用 group 内的相对排名进行优化
- ✅ 内存占用更小

## 三步快速上手

### 第 1 步: 准备数据

确保你有 ShareGPT 格式的数据文件，例如 `intent-new_sharegpt.json`

在 `data/dataset_info.json` 中配置:

```json
{
  "intent-new_sharegpt": {
    "file_name": "intent-new_sharegpt.json",
    "formatting": "sharegpt"
  }
}
```

### 第 2 步: 创建配置文件

复制并编辑 `examples/train_lora/intent_grpo.yaml`:

```bash
cp examples/train_lora/llama3_lora_grpo.yaml my_grpo_config.yaml
```

关键参数:
```yaml
stage: grpo                          # ✅ 使用 GRPO 阶段
dataset: your-dataset-name          # ✅ 你的数据集
grpo_group_size: 4                  # ✅ 每个 prompt 生成 4 个候选
```

### 第 3 步: 启动训练

```bash
llamafactory-cli train my_grpo_config.yaml
```

## 实际例子: 意图识别任务

### 假设你的数据结构如下:

```json
[
  {
    "conversations": [
      {
        "from": "human",
        "value": "用户历史对话: [...]\n用户当前问题: Hi"
      },
      {
        "from": "gpt",
        "value": "{\"intent\": \"闲聊\", \"confidence\": 0.9, ...}"
      }
    ]
  }
]
```

### 完整训练流程

**1. 注册数据集** (`data/dataset_info.json`):
```json
{
  "intent_sharegpt": {
    "file_name": "intent-new_sharegpt.json",
    "formatting": "sharegpt"
  }
}
```

**2. 创建配置** (`intent_grpo_train.yaml`):
```yaml
### model
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct

### method
stage: grpo
do_train: true
finetuning_type: lora
lora_rank: 8

### dataset
dataset: intent_sharegpt
template: llama3
cutoff_len: 2048
max_samples: 1000  # 先用 1000 个样本测试

### output
output_dir: saves/intent/lora/grpo
logging_steps: 10
save_steps: 100

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-5
num_train_epochs: 2.0
bf16: true

### generate
max_new_tokens: 512
temperature: 0.7
top_p: 0.9

### GRPO
grpo_group_size: 4
ppo_whiten_rewards: true
use_ref_model: false
```

**3. 开始训练**:
```bash
llamafactory-cli train intent_grpo_train.yaml
```

**4. 监控训练**:
```
Step 10: loss=0.85, reward=0.42, advantage=0.08
Step 20: loss=0.76, reward=0.58, advantage=0.12
Step 30: loss=0.68, reward=0.72, advantage=0.15  ✅ 正常进展
```

**5. 测试模型**:
```bash
llamafactory-cli chat saves/intent/lora/grpo
```

## 常见参数配置

### 1️⃣ 最小化配置 (快速测试)

```yaml
stage: grpo
dataset: your_dataset
template: llama3
grpo_group_size: 2              # 更快
per_device_train_batch_size: 1
gradient_accumulation_steps: 4  # 较小
learning_rate: 1.0e-4           # 较大
num_train_epochs: 1
max_samples: 100                # 小样本集
```

预期: 训练 5-10 分钟完成

### 2️⃣ 标准配置 (推荐)

```yaml
stage: grpo
dataset: your_dataset
template: llama3
grpo_group_size: 4              # 平衡
per_device_train_batch_size: 1
gradient_accumulation_steps: 8  # 标准
learning_rate: 5.0e-6           # 标准
num_train_epochs: 3
max_samples: 5000
```

预期: 训练 1-2 小时完成

### 3️⃣ 高质量配置 (优先质量)

```yaml
stage: grpo
dataset: your_dataset
template: llama3
grpo_group_size: 8              # 更稳定
per_device_train_batch_size: 1
gradient_accumulation_steps: 16 # 更大
learning_rate: 1.0e-6           # 更小
num_train_epochs: 5
max_samples: 10000              # 全数据集
ppo_whiten_rewards: true
```

预期: 训练 3-5 小时完成，质量最优

## 显存需求参考

| 模型大小 | group_size=2 | group_size=4 | group_size=8 |
|---------|-------------|-------------|-------------|
| 7B      | 8GB         | 12GB        | 24GB        |
| 13B     | 12GB        | 20GB        | 32GB        |
| 34B     | 24GB        | 40GB        | 60GB+       |

如果不足，尝试:
- ✅ 减小 `grpo_group_size`
- ✅ 减小 `per_device_train_batch_size`
- ✅ 启用 `load_in_8bit: true`

## 训练监控

### 关键指标

**loss 指标**: 应该单调下降
```
Step 10:  loss=1.20  ✅ 正常
Step 50:  loss=0.85  ✅ 下降
Step 100: loss=0.65  ✅ 持续下降
```

**reward 指标**: 应该单调上升
```
Step 10:  reward=0.30  ✅ 正常
Step 50:  reward=0.55  ✅ 上升
Step 100: reward=0.78  ✅ 持续上升
```

**advantage 指标**: 应该逐步增加
```
Step 10:  advantage=0.08  ✅ 正常
Step 50:  advantage=0.15  ✅ 增加
Step 100: advantage=0.22  ✅ 持续增加
```

### 异常情况

❌ **loss 不下降**: 学习率过小或数据不匹配
```yaml
# 解决: 增加学习率
learning_rate: 1.0e-4
```

❌ **reward 不上升**: 模型没有学到目标
```yaml
# 解决: 启用奖励白化，减小学习率
ppo_whiten_rewards: true
learning_rate: 5.0e-7
```

❌ **内存不足**: 显存爆炸
```yaml
# 解决: 减小 group_size
grpo_group_size: 2
```

## 对比: GRPO vs 其他方法

### 对于意图识别任务

| 指标 | DPO | PPO | GRPO |
|-----|-----|-----|------|
| 数据格式 | chosen/rejected | response | response |
| 奖励模型 | ❌ | ✅ | ❌ |
| 训练时间 | 最快 | 最慢 | 中等 |
| 性能 | 中等 | 最优 | 接近最优 |
| 显存占用 | 低 | 高 | 中等 |
| 实现复杂度 | 低 | 高 | 中等 |

**推荐**: 
- 如果有偏好数据 → 使用 DPO
- 如果追求最优性能且资源充足 → 使用 PPO
- 如果想要平衡性能和效率 → **使用 GRPO** ✅

## 完整工作流

### 阶段 1: 准备 (5 分钟)

```bash
# 1. 准备数据文件
cp data/intent-new_sharegpt.json data/

# 2. 配置数据集
vim data/dataset_info.json  # 添加数据集配置

# 3. 创建训练配置
cp examples/train_lora/llama3_lora_grpo.yaml intent_grpo.yaml
vim intent_grpo.yaml  # 编辑配置
```

### 阶段 2: 测试 (10 分钟)

```bash
# 1. 小规模测试
sed -i 's/max_samples: 5000/max_samples: 100/' intent_grpo.yaml

# 2. 启动训练
llamafactory-cli train intent_grpo.yaml

# 3. 验证是否正常运行
# 观察是否有 OOM 错误或其他问题
```

### 阶段 3: 全量训练 (1-3 小时)

```bash
# 1. 恢复完整数据量
sed -i 's/max_samples: 100/max_samples: 5000/' intent_grpo.yaml

# 2. 启动完整训练
llamafactory-cli train intent_grpo.yaml

# 3. 训练完成后自动保存到 output_dir
```

### 阶段 4: 评估 (5 分钟)

```bash
# 1. 交互式测试
llamafactory-cli chat saves/intent/lora/grpo

# 2. 批量测试
llamafactory-cli eval intent_grpo.yaml
```

## 获取帮助

1. **查看详细指南**: `GRPO_GUIDE.md`
2. **查看配置示例**: `examples/train_lora/llama3_lora_grpo.yaml`
3. **查看日志**: `saves/intent/lora/grpo/trainer_log.jsonl`
4. **查看损失图**: `saves/intent/lora/grpo/loss.png`

## 下一步

✅ GRPO 训练完成后，你可以:

1. **对比性能**:
   ```bash
   # 对比不同方法
   # - SFT 基础模型
   # - DPO 优化模型
   # - GRPO 优化模型
   ```

2. **进一步微调**:
   ```bash
   # 使用 GRPO 训练的模型继续微调
   model_name_or_path: saves/intent/lora/grpo
   stage: sft  # 或继续 grpo
   ```

3. **部署上线**:
   ```bash
   # 合并 LoRA 权重
   llamafactory-cli export intent_grpo.yaml
   ```

祝训练顺利! 🚀
