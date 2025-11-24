#!/usr/bin/env python
"""
列出所有可用的 LLaMA-Factory 模板

Usage:
    python scripts/list_templates.py
    python scripts/list_templates.py --detailed
    python scripts/list_templates.py --name midasbuy-intent
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from src.llamafactory.data.template import TEMPLATES
except ImportError:
    print("❌ 无法导入 LLaMA-Factory template 系统")
    print("   请确保在 LLaMA-Factory 项目根目录运行此脚本")
    sys.exit(1)

import argparse


def truncate_text(text: str, max_length: int = 80) -> str:
    """截断文本"""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."


def show_template_list():
    """显示模板列表"""
    print(f"\n{'='*80}")
    print(f"  LLaMA-Factory 可用模板列表")
    print(f"{'='*80}\n")
    print(f"共找到 {len(TEMPLATES)} 个模板:\n")
    
    # 按名称排序
    sorted_templates = sorted(TEMPLATES.items())
    
    for i, (name, template) in enumerate(sorted_templates, 1):
        system_preview = template.default_system[:60] + "..." if template.default_system else "无"
        print(f"{i:3d}. {name:25s} | 系统消息: {system_preview}")
    
    print(f"\n{'='*80}")
    print(f"使用 --name <模板名> 查看模板详情")
    print(f"使用 --detailed 查看所有模板的详细信息")
    print(f"{'='*80}\n")


def show_template_details(name: str):
    """显示模板详细信息"""
    if name not in TEMPLATES:
        print(f"❌ 模板 '{name}' 不存在")
        print(f"   可用模板: {', '.join(list(TEMPLATES.keys())[:10])}...")
        return
    
    template = TEMPLATES[name]
    
    print(f"\n{'='*80}")
    print(f"  模板详情: {name}")
    print(f"{'='*80}\n")
    
    print(f"📋 基本信息:")
    print(f"  - 模板名称: {name}")
    print(f"  - 高效 EOS: {template.efficient_eos}")
    print(f"  - 替换 EOS: {template.replace_eos}")
    
    print(f"\n💬 格式化器:")
    print(f"  - User 格式: {template.format_user.__class__.__name__}")
    print(f"  - Assistant 格式: {template.format_assistant.__class__.__name__}")
    print(f"  - System 格式: {template.format_system.__class__.__name__}")
    
    print(f"\n🛑 停止词:")
    if template.stop_words:
        for stop_word in template.stop_words:
            print(f"  - {repr(stop_word)}")
    else:
        print(f"  无")
    
    print(f"\n📝 默认系统消息:")
    if template.default_system:
        # 分行显示，每行80字符
        system_msg = template.default_system
        lines = [system_msg[i:i+76] for i in range(0, len(system_msg), 76)]
        for line in lines:
            print(f"  {line}")
    else:
        print(f"  无")
    
    print(f"\n🔍 格式示例:")
    print(f"  用户消息格式:")
    try:
        user_example = template.format_user.apply({"content": "你好"})
        print(f"    {repr(user_example[0])}")
    except:
        print(f"    无法生成示例")
    
    print(f"\n  助手消息格式:")
    try:
        assistant_example = template.format_assistant.apply({"content": "你好！"})
        print(f"    {repr(assistant_example[0])}")
    except:
        print(f"    无法生成示例")
    
    print(f"\n  系统消息格式:")
    try:
        system_example = template.format_system.apply({"content": "你是一个AI助手"})
        print(f"    {repr(system_example[0])}")
    except:
        print(f"    无法生成示例")
    
    print(f"\n{'='*80}")
    print(f"💡 使用示例:")
    print(f"{'='*80}\n")
    print(f"python scripts/eval_deepseek_api_with_template.py \\")
    print(f"    --api_key YOUR_API_KEY \\")
    print(f"    --dataset_path data/alpaca_zh_demo.json \\")
    print(f"    --template {name} \\")
    print(f"    --model deepseek-chat \\")
    print(f"    --output_dir ./eval_results/{name} \\")
    print(f"    --max_samples 100")
    print()


def show_all_details():
    """显示所有模板的详细信息"""
    sorted_templates = sorted(TEMPLATES.items())
    
    for name, _ in sorted_templates:
        show_template_details(name)
        print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="列出 LLaMA-Factory 可用模板",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 列出所有模板
  python scripts/list_templates.py
  
  # 查看特定模板详情
  python scripts/list_templates.py --name midasbuy-intent
  
  # 查看所有模板详情
  python scripts/list_templates.py --detailed
        """
    )
    
    parser.add_argument(
        "--name",
        type=str,
        help="查看特定模板的详细信息"
    )
    
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="显示所有模板的详细信息"
    )
    
    args = parser.parse_args()
    
    if args.name:
        show_template_details(args.name)
    elif args.detailed:
        show_all_details()
    else:
        show_template_list()


if __name__ == "__main__":
    main()
