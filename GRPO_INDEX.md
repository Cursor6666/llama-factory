# 📑 GRPO 完整索引

> 快速找到你需要的信息

## 🎯 我想...

### 立即开始训练
👉 **阅读**: [`GRPO_START.md`](./GRPO_START.md)
- 3 步启动
- 常见问题快速解决

```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

---

### 了解 GRPO 是什么
👉 **阅读**: [`README_GRPO.md`](./README_GRPO.md) 第 1-2 节
- GRPO 的核心特性
- 与 PPO/DPO 对比

---

### 快速配置和启动
👉 **阅读**: [`GRPO_QUICKSTART.md`](./GRPO_QUICKSTART.md)
- 3 种配置模板
- 完整工作流示例
- 显存需求参考

---

### 深入学习所有细节
👉 **阅读**: [`GRPO_GUIDE.md`](./GRPO_GUIDE.md)
- 完整算法说明
- 所有参数详解
- 高级用法
- 故障排除

---

### 查找特定参数说明
👉 **参考**: [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 参数说明章节

| 参数 | 说明位置 |
|------|--------|
| `grpo_group_size` | GRPO_GUIDE.md → 参数说明 |
| `ppo_target` | GRPO_GUIDE.md → 参数说明 |
| `ppo_whiten_rewards` | GRPO_GUIDE.md → 参数说明 |
| `use_ref_model` | GRPO_GUIDE.md → 参数说明 |

---

### 遇到问题需要快速解决
👉 **参考**: [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md)
- 常见问题速解
- 一句命令修复

或者 [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 故障排除章节
- 详细问题分析
- 系统解决方案

---

### 了解实现细节
👉 **阅读**: [`GRPO_IMPLEMENTATION_SUMMARY.md`](./GRPO_IMPLEMENTATION_SUMMARY.md)
- 实现概览
- 文件结构
- 集成方式
- 已知限制

---

### 查看完成清单
👉 **阅读**: [`GRPO_FILES_CHECKLIST.md`](./GRPO_FILES_CHECKLIST.md)
- 完整的文件清单
- 修改的系统文件
- 文档阅读顺序

---

### 查找参数速查表
👉 **参考**: [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md)
- 最小化配置
- 三种常用配置
- 常用命令
- 显存参考表

---

### 验证 GRPO 是否正确安装
👉 **参考**: [`GRPO_FILES_CHECKLIST.md`](./GRPO_FILES_CHECKLIST.md) - 快速验证

```bash
# 验证文件
ls -l src/llamafactory/train/grpo/*.py

# 验证配置已添加
grep "GRPO" src/llamafactory/extras/constants.py

# 验证路由已配置
grep "stage == \"grpo\"" src/llamafactory/train/tuner.py
```

---

## 📚 文档全览

### 必读文档 (按优先级)

| # | 文档 | 用途 | 阅读时间 |
|---|------|------|--------|
| 1️⃣ | [`README_GRPO.md`](./README_GRPO.md) | 完整概览 | 15 分钟 |
| 2️⃣ | [`GRPO_START.md`](./GRPO_START.md) | 快速启动 | 5 分钟 |
| 3️⃣ | [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) | 速查表 | 5 分钟 |

### 深入学习文档

| 文档 | 内容 | 阅读时间 |
|------|------|--------|
| [`GRPO_QUICKSTART.md`](./GRPO_QUICKSTART.md) | 快速开始+配置 | 10 分钟 |
| [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) | 详细指南 | 30 分钟 |
| [`GRPO_IMPLEMENTATION_SUMMARY.md`](./GRPO_IMPLEMENTATION_SUMMARY.md) | 实现细节 | 15 分钟 |

### 参考文档

| 文档 | 用途 |
|------|------|
| [`GRPO_FILES_CHECKLIST.md`](./GRPO_FILES_CHECKLIST.md) | 完整清单 |
| [`GRPO_COMPLETION_SUMMARY.txt`](./GRPO_COMPLETION_SUMMARY.txt) | 完成总结 |
| [`GRPO_INDEX.md`](./GRPO_INDEX.md) | 本索引 |

---

## 🚀 快速路径

### 路径 1️⃣: 我想立即看到训练效果 (20 分钟)

1. 阅读: [`GRPO_START.md`](./GRPO_START.md) (5 分钟)
2. 运行: `llamafactory-cli train examples/train_lora/intent_grpo.yaml` (10 分钟)
3. 参考: [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) (5 分钟)

✅ 你会看到: 训练进度和指标

---

### 路径 2️⃣: 我想完全理解 GRPO (1 小时)

1. 阅读: [`README_GRPO.md`](./README_GRPO.md) (15 分钟)
2. 阅读: [`GRPO_QUICKSTART.md`](./GRPO_QUICKSTART.md) (10 分钟)
3. 阅读: [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 前 3 节 (20 分钟)
4. 参考: [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) (5 分钟)

✅ 你会获得: 完整的 GRPO 理解

---

### 路径 3️⃣: 我想优化训练性能 (1.5 小时)

1. 运行: 基础训练配置 (30 分钟)
2. 阅读: [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 高级用法章节 (20 分钟)
3. 调整: 参数优化 (30 分钟)
4. 对比: 性能差异 (10 分钟)

✅ 你会获得: 最优化的训练结果

---

### 路径 4️⃣: 我想解决训练问题 (15 分钟)

1. 查找: [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) - 快速诊断 (5 分钟)
2. 查找: [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 故障排除 (10 分钟)

✅ 你会获得: 具体的解决方案

---

## 🔍 按主题查找

### 配置相关

| 主题 | 位置 |
|------|------|
| 最小化配置 | [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) |
| 三种标准配置 | [`GRPO_QUICKSTART.md`](./GRPO_QUICKSTART.md) |
| 完整配置示例 | [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) |
| 参数详解 | [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 参数说明 |

### 训练相关

| 主题 | 位置 |
|------|------|
| 单卡训练 | [`GRPO_START.md`](./GRPO_START.md) |
| 多卡训练 | [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 高级用法 |
| 显存优化 | [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) |
| 断点续训 | [`GRPO_QUICKSTART.md`](./GRPO_QUICKSTART.md) |

### 问题解决

| 问题 | 位置 |
|------|------|
| 快速解决 | [`GRPO_START.md`](./GRPO_START.md) |
| 一句修复 | [`GRPO_CHEATSHEET.md`](./GRPO_CHEATSHEET.md) |
| 详细分析 | [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) - 故障排除 |

### 概念理解

| 主题 | 位置 |
|------|------|
| GRPO 是什么 | [`README_GRPO.md`](./README_GRPO.md) |
| GRPO 算法 | [`GRPO_GUIDE.md`](./GRPO_GUIDE.md) |
| GRPO vs PPO | [`README_GRPO.md`](./README_GRPO.md) |
| 实现细节 | [`GRPO_IMPLEMENTATION_SUMMARY.md`](./GRPO_IMPLEMENTATION_SUMMARY.md) |

---

## 📋 命令速查

```bash
# 启动训练 (最常用)
llamafactory-cli train examples/train_lora/intent_grpo.yaml

# 多卡训练
torchrun --nproc_per_node 4 -m llamafactory.train intent_grpo.yaml

# 交互测试
llamafactory-cli chat saves/intent-model/lora/grpo

# 导出模型
llamafactory-cli export intent_grpo.yaml

# 查看日志
tail -f saves/intent-model/lora/grpo/trainer_log.jsonl
```

---

## 💡 常见场景

### 场景 1: "我想现在就开始"
```
GRPO_START.md → 3 步启动 → 运行命令 → 完成！
```

### 场景 2: "我想学习 GRPO"
```
README_GRPO.md → GRPO_QUICKSTART.md → GRPO_GUIDE.md → 掌握！
```

### 场景 3: "显存不足"
```
GRPO_CHEATSHEET.md → 快速诊断 → 一句修复 → 继续训练！
```

### 场景 4: "Loss 不下降"
```
GRPO_CHEATSHEET.md 或 GRPO_GUIDE.md → 找到原因 → 应用解决方案 → 再试！
```

### 场景 5: "我想最优性能"
```
GRPO_GUIDE.md → 高级调优 → 参数优化 → 重新训练 → 对比结果！
```

---

## 🎓 学习路线图

```
第 1 天:
├─ 早上: README_GRPO.md (15 分钟)
├─ 上午: GRPO_START.md + 首次训练 (1 小时)
└─ 下午: 监控和基础调整 (1 小时)

第 2 天:
├─ 早上: GRPO_QUICKSTART.md (15 分钟)
├─ 上午: 尝试不同配置 (2 小时)
└─ 下午: 性能对比 (1 小时)

第 3 天+:
├─ GRPO_GUIDE.md 深度学习 (2 小时)
├─ 高级参数优化 (2 小时)
└─ 源代码研究 (可选)
```

---

## 🔗 文件关系图

```
README_GRPO.md (核心导航)
    ├─ GRPO_START.md (3步启动)
    ├─ GRPO_QUICKSTART.md (配置模板)
    ├─ GRPO_GUIDE.md (详细指南)
    │   ├─ 算法原理
    │   ├─ 参数说明
    │   ├─ 高级用法
    │   └─ 故障排除
    ├─ GRPO_CHEATSHEET.md (速查表)
    ├─ GRPO_IMPLEMENTATION_SUMMARY.md (实现细节)
    ├─ GRPO_FILES_CHECKLIST.md (完整清单)
    ├─ GRPO_COMPLETION_SUMMARY.txt (完成总结)
    └─ GRPO_INDEX.md (本文件)
```

---

## ✅ 验证清单

开始前检查:

- [ ] 已阅读 README_GRPO.md 或 GRPO_START.md
- [ ] 数据文件存在: `data/intent-new_sharegpt.json`
- [ ] 配置文件就绪: `examples/train_lora/intent_grpo.yaml`
- [ ] GPU 显存充足: `nvidia-smi`
- [ ] 硬盘空间充足: ~50GB

---

## 🎯 我的下一步

```
1. 阅读 GRPO_START.md (5 分钟)
   ↓
2. 运行: llamafactory-cli train examples/train_lora/intent_grpo.yaml
   ↓
3. 监控训练进度
   ↓
4. 根据需要查看相应文档
   ↓
5. 完成训练和评估
```

---

## 📞 需要帮助?

| 问题类型 | 推荐文档 |
|--------|--------|
| 快速上手 | GRPO_START.md |
| 参数说明 | GRPO_CHEATSHEET.md 或 GRPO_GUIDE.md |
| 问题诊断 | GRPO_CHEATSHEET.md - 快速诊断 |
| 详细解决 | GRPO_GUIDE.md - 故障排除 |
| 概念理解 | README_GRPO.md 或 GRPO_GUIDE.md |
| 实现细节 | GRPO_IMPLEMENTATION_SUMMARY.md |

---

**现在就开始吧！** 🚀

最快的方式:
```bash
llamafactory-cli train examples/train_lora/intent_grpo.yaml
```

有问题? 查看 [`GRPO_START.md`](./GRPO_START.md)

需要更多信息? 查看本索引!
