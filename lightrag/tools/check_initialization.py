#!/usr/bin/env python3
"""LightRAG 初始化状态诊断工具

【文件作用】
本文件是一个诊断工具，帮助开发者检查 LightRAG 实例是否正确初始化。
最常见的错误是忘记调用 await rag.initialize_storages()，
本工具可以检测这类问题并给出修复建议。

【什么是初始化？】
LightRAG 创建后不能直接使用，必须先初始化存储后端。
就像数据库连接需要先“连接”才能“查询”一样。

【使用方法】
    # 在你的代码中使用：
    rag = LightRAG(...)
    await rag.initialize_storages()
    await check_lightrag_setup(rag, verbose=True)  # 检查是否初始化成功

    # 命令行演示：
    python -m lightrag.tools.check_initialization --demo

【检查项目】
- 存储状态是否为 INITIALIZED
- 10 个存储组件是否都存在
- 管道状态是否已初始化
"""

import asyncio  # 异步编程库（LightRAG 全部使用异步操作）
import sys      # 系统模块，用于修改导入路径
from pathlib import Path  # 路径操作工具

# 将项目根目录添加到 Python 导入路径
# 这样可以直接运行本文件而不需要先安装包
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lightrag import LightRAG  # LightRAG 主类
from lightrag.base import StoragesStatus  # 存储状态枚举（UNINITIALIZED/INITIALIZED）


async def check_lightrag_setup(rag_instance: LightRAG, verbose: bool = False) -> bool:
    """检查 LightRAG 实例是否正确初始化

    【检查流程】
    1. 检查 _storages_status 是否为 INITIALIZED
    2. 检查 10 个存储组件是否都存在且已初始化
    3. 检查管道状态是否可用

    参数：
        rag_instance: 要检查的 LightRAG 实例
        verbose: 是否显示详细信息（True=显示每个组件状态）
    返回值：
        True = 初始化正确，False = 存在问题
    """
    issues = []    # 严重问题列表（导致无法使用）
    warnings = []  # 警告列表（可能正常）

    print("🔍 Checking LightRAG initialization status...\n")

    # 第1步：检查存储初始化状态
    if not hasattr(rag_instance, "_storages_status"):
        # 连状态属性都没有，说明实例创建有问题
        issues.append("LightRAG instance missing _storages_status attribute")
    elif rag_instance._storages_status != StoragesStatus.INITIALIZED:
        # 状态不是 INITIALIZED，说明没调用 initialize_storages()
        issues.append(
            f"Storages not initialized (status: {rag_instance._storages_status.name})"
        )
    else:
        print("✅ Storage status: INITIALIZED")

    # Check individual storage components
    storage_components = [
        ("full_docs", "Document storage"),
        ("text_chunks", "Text chunks storage"),
        ("entities_vdb", "Entity vector database"),
        ("relationships_vdb", "Relationship vector database"),
        ("chunks_vdb", "Chunks vector database"),
        ("doc_status", "Document status tracker"),
        ("llm_response_cache", "LLM response cache"),
        ("full_entities", "Entity storage"),
        ("full_relations", "Relation storage"),
        ("chunk_entity_relation_graph", "Graph storage"),
    ]

    if verbose:
        print("\n📦 Storage Components:")

    for component, description in storage_components:
        if not hasattr(rag_instance, component):
            issues.append(f"Missing storage component: {component} ({description})")
        else:
            storage = getattr(rag_instance, component)
            if storage is None:
                warnings.append(f"Storage {component} is None (might be optional)")
            elif hasattr(storage, "_storage_lock"):
                if storage._storage_lock is None:
                    issues.append(f"Storage {component} not initialized (lock is None)")
                elif verbose:
                    print(f"  ✅ {description}: Ready")
            elif verbose:
                print(f"  ✅ {description}: Ready")

    # Check pipeline status
    try:
        from lightrag.kg.shared_storage import get_namespace_data

        get_namespace_data("pipeline_status", workspace=rag_instance.workspace)
        print("✅ Pipeline status: INITIALIZED")
    except KeyError:
        issues.append(
            "Pipeline status not initialized - call rag.initialize_storages() first"
        )
    except Exception as e:
        issues.append(f"Error checking pipeline status: {str(e)}")

    # Print results
    print("\n" + "=" * 50)

    if issues:
        print("❌ Issues found:\n")
        for issue in issues:
            print(f"  • {issue}")

        print("\n📝 To fix, run this initialization sequence:\n")
        print("  await rag.initialize_storages()")
        print(
            "\n📚 Documentation: https://github.com/HKUDS/LightRAG#important-initialization-requirements"
        )

        if warnings and verbose:
            print("\n⚠️  Warnings (might be normal):")
            for warning in warnings:
                print(f"  • {warning}")

        return False
    else:
        print("✅ LightRAG is properly initialized and ready to use!")

        if warnings and verbose:
            print("\n⚠️  Warnings (might be normal):")
            for warning in warnings:
                print(f"  • {warning}")

        return True


async def demo():
    """Demonstrate the diagnostic tool with a test instance."""
    from lightrag.llm.openai import openai_embed, gpt_4o_mini_complete

    print("=" * 50)
    print("LightRAG Initialization Diagnostic Tool")
    print("=" * 50)

    # Create test instance
    rag = LightRAG(
        working_dir="./test_diagnostic",
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
    )

    print("\n🔄 Initializing storages...\n")
    await rag.initialize_storages()  # Auto-initializes pipeline_status

    print("\n🔍 Checking initialization status:\n")
    await check_lightrag_setup(rag, verbose=True)

    # Cleanup
    import shutil

    shutil.rmtree("./test_diagnostic", ignore_errors=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check LightRAG initialization status")
    parser.add_argument(
        "--demo", action="store_true", help="Run a demonstration with a test instance"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed diagnostic information",
    )

    args = parser.parse_args()

    if args.demo:
        asyncio.run(demo())
    else:
        print("Run with --demo to see the diagnostic tool in action")
        print("Or import this module and use check_lightrag_setup() with your instance")
