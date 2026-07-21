"""
namespace.py - LightRAG 存储命名空间定义

【文件作用】
本文件定义了 LightRAG 中所有存储的命名空间常量。
命名空间用于区分不同类型的存储数据，类似于文件夹的名称。

【什么是命名空间？】
命名空间是一种"命名隔离"机制，防止不同数据混淆。
例如："full_docs" 命名空间存储完整文档，"text_chunks" 存储文本块，
它们虽然可能在同一个数据库中，但通过命名空间区分。

【重要】命名空间的值一旦确定就不能更改，因为已有数据依赖这些名称。
"""

# 启用延迟注解求值（允许在类型提示中使用前向引用）
from __future__ import annotations

# 导入 Iterable 类型 - 表示"可迭代对象"（如列表、元组、集合等可以逐个遍历的对象）
from typing import Iterable


# ==================== 存储命名空间常量类 ====================
# 【注意】所有命名空间值不应更改！已有数据依赖这些名称。
class NameSpace:
    """LightRAG 存储命名空间常量

    【什么是类常量？】
    类常量是属于类本身的固定值（不是实例属性）。
    通过 NameSpace.KV_STORE_FULL_DOCS 访问，无需创建实例。
    """

    # --- 键值存储（KV Storage）命名空间 ---
    # 【什么是键值存储？】
    # 键值存储就像一本字典：每个"键"(key)对应一个"值"(value)。
    # 例如：文档ID → 文档内容

    KV_STORE_FULL_DOCS = "full_docs"              # 完整文档存储（原始文档内容）
    KV_STORE_TEXT_CHUNKS = "text_chunks"          # 文本块存储（分块后的文本）
    KV_STORE_LLM_RESPONSE_CACHE = "llm_response_cache"  # LLM 响应缓存（避免重复调用）
    KV_STORE_FULL_ENTITIES = "full_entities"      # 完整实体存储（实体的所有信息）
    KV_STORE_FULL_RELATIONS = "full_relations"    # 完整关系存储（关系的所有信息）
    KV_STORE_ENTITY_CHUNKS = "entity_chunks"      # 实体-文本块关联（实体来自哪些文本块）
    KV_STORE_RELATION_CHUNKS = "relation_chunks"  # 关系-文本块关联（关系来自哪些文本块）

    # --- 向量存储（Vector Storage）命名空间 ---
    # 【什么是向量存储？】
    # 向量存储保存文本的数值向量表示，用于相似度搜索。
    # 查询时将问题也转为向量，然后找最接近的实体/关系/文本块。

    VECTOR_STORE_ENTITIES = "entities"            # 实体向量（用于按语义搜索实体）
    VECTOR_STORE_RELATIONSHIPS = "relationships"  # 关系向量（用于按语义搜索关系）
    VECTOR_STORE_CHUNKS = "chunks"                # 文本块向量（用于按语义搜索文本块）

    # --- 图存储（Graph Storage）命名空间 ---
    # 【什么是图存储？】
    # 图存储保存知识图谱的结构：节点（实体）和边（关系）。
    # 例如：(北京) --[是首都]--> (中国) 就是一条边。

    GRAPH_STORE_CHUNK_ENTITY_RELATION = "chunk_entity_relation"  # 文本块-实体-关系图

    # --- 文档状态存储命名空间 ---
    DOC_STATUS = "doc_status"  # 文档处理状态（PENDING/PROCESSING/PROCESSED/FAILED）


def is_namespace(namespace: str, base_namespace: str | Iterable[str]):
    """判断一个命名空间是否匹配指定的基础命名空间

    【工作原理】
    实际的命名空间可能带有前缀（如 "workspace_full_docs"），
    此函数通过检查是否"以...结尾"来判断是否属于某个基础命名空间。

    参数:
        namespace: 要检查的完整命名空间字符串
        base_namespace: 基础命名空间（可以是单个字符串或字符串集合）

    返回:
        bool: 如果 namespace 以 base_namespace 结尾则返回 True
    """
    # 如果 base_namespace 是单个字符串，直接检查是否以其结尾
    if isinstance(base_namespace, str):
        return namespace.endswith(base_namespace)
    # 如果是集合，检查是否以其中任何一个结尾（递归调用）
    return any(is_namespace(namespace, ns) for ns in base_namespace)
