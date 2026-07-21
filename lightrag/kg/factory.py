"""存储后端类工厂 —— 根据名称找到对应的存储实现类

【文件作用】
这是一个"工厂函数"，根据存储后端的名称（如 "JsonKVStorage"）
找到并返回对应的 Python 类。

【工厂模式】
工厂模式是一种设计模式，用于根据参数创建不同类型的对象。
就像工厂根据订单生产不同型号的产品一样，
这个函数根据名称返回不同的存储类。

【延迟加载策略】
- 4 个默认后端（Json、NetworkX、NanoVectorDB、JsonDocStatus）直接导入
  因为它们是默认配置，总是需要的
- 其他后端通过 STORAGES 注册表动态导入
  只有用户配置了才会加载，避免导入未安装的依赖
"""

from __future__ import annotations  # 支持新式类型注解

import importlib  # 动态导入模块
from typing import Any, Callable  # 类型提示

# 存储类名 → 模块路径的映射表
from lightrag.kg import STORAGES


def get_storage_class(storage_name: str) -> Callable[..., Any]:
    """根据存储后端名称返回对应的实现类

    【工作流程】
    1. 先检查是否是 4 个默认后端（直接导入，最可靠）
    2. 如果不是，通过 STORAGES 注册表动态导入

    参数:
        storage_name: 存储后端名称（如 "JsonKVStorage"、"PGVectorStorage"）

    返回:
        Callable: 存储后端的类（不是实例，是类本身）

    异常:
        KeyError: 存储名称未在 STORAGES 中注册
    """
    # --- 默认后端：直接导入（不依赖 STORAGES 注册表） ---
    # 这 4 个是 LightRAG 的默认存储后端，无需外部服务
    if storage_name == "JsonKVStorage":
        from lightrag.kg.json_kv_impl import JsonKVStorage
        return JsonKVStorage

    if storage_name == "NanoVectorDBStorage":
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
        return NanoVectorDBStorage

    if storage_name == "NetworkXStorage":
        from lightrag.kg.networkx_impl import NetworkXStorage
        return NetworkXStorage

    if storage_name == "JsonDocStatusStorage":
        from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage
        return JsonDocStatusStorage

    # --- 其他后端：通过注册表动态导入 ---
    # STORAGES 中的值是相对路径（如 ".kg.postgres_impl"）
    # 以 "lightrag" 包为锚点进行导入
    import_path = STORAGES[storage_name]  # 获取模块路径
    # importlib.import_module: 根据字符串路径导入模块
    # package="lightrag": 解析相对导入的锚点包
    module = importlib.import_module(import_path, package="lightrag")
    # getattr: 从模块中获取指定名称的类
    return getattr(module, storage_name)
