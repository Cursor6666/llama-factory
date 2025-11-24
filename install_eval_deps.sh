#!/bin/bash
# DeepSeek API 评测工具依赖安装脚本

echo "================================================"
echo "  安装 DeepSeek API 评测工具依赖"
echo "================================================"

# 检查 Python 版本
echo -e "\n[1/5] 检查 Python 版本..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
elif command -v python &> /dev/null; then
    PYTHON_CMD=python
else
    echo "❌ 错误: 未找到 Python，请先安装 Python 3.8+"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
echo "✅ 找到 Python: $PYTHON_VERSION"

# 检查 pip
echo -e "\n[2/5] 检查 pip..."
if ! $PYTHON_CMD -m pip --version &> /dev/null; then
    echo "❌ 错误: pip 未安装，请先安装 pip"
    exit 1
fi
echo "✅ pip 已安装"

# 安装核心依赖
echo -e "\n[3/5] 安装核心依赖..."
echo "  - openai (DeepSeek API 客户端)"
echo "  - fire (命令行工具)"
echo "  - datasets (数据集加载)"
echo "  - tqdm (进度条)"
$PYTHON_CMD -m pip install openai fire datasets tqdm -q
if [ $? -eq 0 ]; then
    echo "✅ 核心依赖安装成功"
else
    echo "❌ 核心依赖安装失败"
    exit 1
fi

# 安装评测指标依赖
echo -e "\n[4/5] 安装评测指标依赖..."
echo "  - jieba (中文分词)"
echo "  - rouge-chinese (ROUGE 指标)"
echo "  - nltk (BLEU 指标)"
$PYTHON_CMD -m pip install jieba rouge-chinese nltk -q
if [ $? -eq 0 ]; then
    echo "✅ 评测指标依赖安装成功"
else
    echo "❌ 评测指标依赖安装失败"
    exit 1
fi

# 下载 NLTK 数据
echo -e "\n[5/5] 下载 NLTK 数据..."
$PYTHON_CMD -c "
import nltk
import ssl

# 解决 SSL 证书问题
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# 下载必要的数据包
try:
    nltk.download('punkt', quiet=True)
    print('✅ NLTK 数据下载成功')
except Exception as e:
    print(f'⚠️  NLTK 数据下载失败: {e}')
    print('   (这不会影响评测功能)')
"

# 验证安装
echo -e "\n================================================"
echo "  验证安装"
echo "================================================"

$PYTHON_CMD -c "
import sys
errors = []

try:
    from openai import OpenAI
    print('✅ openai')
except ImportError as e:
    errors.append('openai')
    print(f'❌ openai: {e}')

try:
    import fire
    print('✅ fire')
except ImportError as e:
    errors.append('fire')
    print(f'❌ fire: {e}')

try:
    import datasets
    print('✅ datasets')
except ImportError as e:
    errors.append('datasets')
    print(f'❌ datasets: {e}')

try:
    import tqdm
    print('✅ tqdm')
except ImportError as e:
    errors.append('tqdm')
    print(f'❌ tqdm: {e}')

try:
    import jieba
    print('✅ jieba')
except ImportError as e:
    errors.append('jieba')
    print(f'❌ jieba: {e}')

try:
    from rouge_chinese import Rouge
    print('✅ rouge-chinese')
except ImportError as e:
    errors.append('rouge-chinese')
    print(f'❌ rouge-chinese: {e}')

try:
    from nltk.translate.bleu_score import sentence_bleu
    print('✅ nltk')
except ImportError as e:
    errors.append('nltk')
    print(f'❌ nltk: {e}')

if errors:
    print(f'\n❌ 以下依赖安装失败: {', '.join(errors)}')
    sys.exit(1)
else:
    print('\n✅ 所有依赖验证成功！')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "  🎉 安装完成！"
    echo "================================================"
    echo ""
    echo "下一步:"
    echo "  1. 获取 DeepSeek API Key: https://platform.deepseek.com/"
    echo "  2. 运行测试: python3 test_eval.py"
    echo "  3. 开始评测:"
    echo "     python3 scripts/eval_deepseek_api.py \\"
    echo "         --api_key YOUR_API_KEY \\"
    echo "         --dataset_path data/alpaca_zh_demo.json \\"
    echo "         --max_samples 10"
    echo ""
    echo "📚 查看文档: QUICKSTART_EVAL.md"
    echo ""
else
    echo ""
    echo "================================================"
    echo "  ❌ 安装失败"
    echo "================================================"
    echo ""
    echo "请手动安装依赖:"
    echo "  pip install openai fire datasets tqdm jieba rouge-chinese nltk"
    echo ""
    exit 1
fi
