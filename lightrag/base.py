"""LightRAG 基础定义 —— 核心数据结构和抽象接口

【文件作用】
本文件定义了 LightRAG 的核心数据结构和抽象接口：
- QueryParam: 查询参数配置（检索模式、Token 限制等）
- StorageNameSpace: 存储基类（所有存储后端的公共接口）
- BaseVectorStorage: 向量存储抽象基类
- BaseKVStorage: 键值存储抽象基类
- BaseGraphStorage: 图存储抽象基类
- BaseDocStatusStorage: 文档状态存储抽象基类

【什么是抽象基类？】
抽象基类定义了"接口规范"，就像 USB 接口标准：
- 规定了必须实现哪些方法
- 不关心具体怎么实现
- 所有存储后端（JSON、PostgreSQL、Neo4j 等）都实现这些接口
"""

# ==================== 导入依赖 ====================
from __future__ import annotations  # 支持新式类型注解

from abc import ABC, abstractmethod  # 抽象基类和抽象方法
from enum import Enum                # 枚举类型
import os                            # 操作系统接口
from dotenv import load_dotenv       # 环境变量加载
from dataclasses import dataclass, field  # 数据类
from typing import (
    Any,            # 任意类型
    Literal,        # 字面量类型（限制可选值）
    TypedDict,      # 类型化字典
    TypeVar,        # 类型变量（泛型）
    Optional,       # 可选类型
    Dict,           # 字典类型
    List,           # 列表类型
    AsyncIterator,  # 异步迭代器
)
from .utils import EmbeddingFunc      # 嵌入函数包装器
from .types import KnowledgeGraph     # 知识图谱类型
# 默认常量
from .constants import (
    DEFAULT_TOP_K,                    # 默认 Top-K
    DEFAULT_CHUNK_TOP_K,              # 默认文本块 Top-K
    DEFAULT_MAX_ENTITY_TOKENS,        # 默认实体最大 Token
    DEFAULT_MAX_RELATION_TOKENS,      # 默认关系最大 Token
    DEFAULT_MAX_TOTAL_TOKENS,         # 默认总最大 Token
    DEFAULT_OLLAMA_MODEL_NAME,        # 默认 Ollama 模型名
    DEFAULT_OLLAMA_MODEL_TAG,         # 默认 Ollama 模型标签
    DEFAULT_OLLAMA_MODEL_SIZE,        # 默认 Ollama 模型大小
    DEFAULT_OLLAMA_CREATED_AT,        # 默认 Ollama 创建时间
    DEFAULT_OLLAMA_DIGEST,            # 默认 Ollama 摘要
)

# 加载 .env 环境变量文件
load_dotenv(dotenv_path=".env", override=False)


# ==================== Ollama 服务器信息 ====================


class OllamaServerInfos:
    """Ollama 服务器信息 —— 用于 Ollama 兼容 API

    【作用】
    LightRAG 提供了 Ollama 兼容的 API 接口，
    这个类存储了模拟 Ollama 服务器所需的信息（模型名、标签等）。
    这样用户可以用 Ollama 客户端连接 LightRAG。
    """

    def __init__(self, name=None, tag=None):
        # 模型名称（从环境变量或默认值）
        self._lightrag_name = name or os.getenv(
            "OLLAMA_EMULATING_MODEL_NAME", DEFAULT_OLLAMA_MODEL_NAME
        )
        # 模型标签（如 "latest"）
        self._lightrag_tag = tag or os.getenv(
            "OLLAMA_EMULATING_MODEL_TAG", DEFAULT_OLLAMA_MODEL_TAG
        )
        self.LIGHTRAG_SIZE = DEFAULT_OLLAMA_MODEL_SIZE        # 模型大小
        self.LIGHTRAG_CREATED_AT = DEFAULT_OLLAMA_CREATED_AT  # 创建时间
        self.LIGHTRAG_DIGEST = DEFAULT_OLLAMA_DIGEST          # 摘要哈希

    # 【@property 装饰器】
    # 让方法像属性一样访问：obj.LIGHTRAG_NAME 而不是 obj.LIGHTRAG_NAME()
    @property
    def LIGHTRAG_NAME(self):
        return self._lightrag_name

    @LIGHTRAG_NAME.setter
    def LIGHTRAG_NAME(self, value):
        self._lightrag_name = value

    @property
    def LIGHTRAG_TAG(self):
        return self._lightrag_tag

    @LIGHTRAG_TAG.setter
    def LIGHTRAG_TAG(self, value):
        self._lightrag_tag = value

    @property
    def LIGHTRAG_MODEL(self):
        # 返回完整的模型标识（如 "lightrag:latest"）
        return f"{self._lightrag_name}:{self._lightrag_tag}"


# ==================== 文本块数据结构 ====================


# 【TypedDict 是什么？】
# TypedDict 定义了一个字典的"形状"，规定它必须有哪些键和值类型。
# 与普通 dict 不同，TypedDict 让 IDE 能检查键名是否正确。
class TextChunkSchema(TypedDict):
    """文本块的数据结构

    【什么是文本块？】
    文档被分割成多个小片段（块），每个块包含：
    - tokens: Token 数量（用于计算上下文窗口）
    - content: 文本内容
    - full_doc_id: 所属文档的 ID
    - chunk_order_index: 在文档中的顺序位置
    """
    tokens: int           # Token 数量
    content: str          # 文本内容
    full_doc_id: str      # 所属文档 ID
    chunk_order_index: int  # 块在文档中的顺序


# 类型变量（用于泛型函数）
T = TypeVar("T")


# ==================== 查询参数配置 ====================


@dataclass
class QueryParam:
    """查询参数配置 —— 控制 LightRAG 的检索和生成行为

    【作用】
    这个数据类包含了执行查询时的所有配置选项：
    - 检索模式（local/global/hybrid/naive/mix）
    - Token 限制（控制上下文大小）
    - 输出格式（流式/非流式）
    - 重排序设置

    【使用示例】
    ```python
    result = await rag.aquery(
        "你的问题",
        param=QueryParam(mode="hybrid", top_k=60)
    )
    ```
    """

    # --- 检索模式 ---
    # 【Literal 类型】限制只能是指定的几个值之一
    mode: Literal["local", "global", "hybrid", "naive", "mix", "bypass"] = "mix"
    """检索模式：
    - "local": 局部检索，关注特定实体的上下文
    - "global": 全局检索，利用社区/摘要的广泛知识
    - "hybrid": 混合检索，结合 local 和 global
    - "naive": 朴素检索，直接向量搜索（不用图谱）
    - "mix": 混合检索，整合知识图谱和向量检索（推荐）
    - "bypass": 跳过检索，直接发送给 LLM
    """

    # --- 输出控制 ---
    only_need_context: bool = False
    """如果为 True，只返回检索到的上下文，不生成回答"""

    only_need_prompt: bool = False
    """如果为 True，只返回生成的 prompt，不发送请求"""

    response_type: str = "Multiple Paragraphs"
    """回答格式：'Multiple Paragraphs'、'Single Paragraph'、'Bullet Points' 等"""

    stream: bool = False
    """如果为 True，启用流式输出（逐字显示）"""

    # --- 检索数量控制 ---
    top_k: int = int(os.getenv("TOP_K", str(DEFAULT_TOP_K)))
    """从知识图谱检索的实体/关系数量"""

    chunk_top_k: int = int(os.getenv("CHUNK_TOP_K", str(DEFAULT_CHUNK_TOP_K)))
    """从向量搜索检索的文本块数量"""

    # --- Token 限制（控制上下文窗口大小） ---
    max_entity_tokens: int = int(
        os.getenv("MAX_ENTITY_TOKENS", str(DEFAULT_MAX_ENTITY_TOKENS))
    )
    """实体上下文的最大 Token 数"""

    max_relation_tokens: int = int(
        os.getenv("MAX_RELATION_TOKENS", str(DEFAULT_MAX_RELATION_TOKENS))
    )
    """关系上下文的最大 Token 数"""

    max_total_tokens: int = int(
        os.getenv("MAX_TOTAL_TOKENS", str(DEFAULT_MAX_TOTAL_TOKENS))
    )
    """总上下文的最大 Token 数（实体 + 关系 + 文本块 + 系统提示）"""

    # --- 关键词（用于检索优化） ---
    hl_keywords: list[str] = field(default_factory=list)
    """高层关键词（用于全局检索）"""

    ll_keywords: list[str] = field(default_factory=list)
    """低层关键词（用于局部检索）"""

    # --- 对话历史 ---
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    """对话历史记录，格式: [{"role": "user/assistant", "content": "消息"}]"""

    # --- 用户自定义提示 ---
    user_prompt: str | None = None
    """用户自定义提示词，会注入到 prompt 模板中"""

    # --- 重排序 ---
    enable_rerank: bool = os.getenv("RERANK_BY_DEFAULT", "true").lower() == "true"
    """是否启用重排序（提高检索精度，需要配置重排序模型）"""

    # --- 引用信息 ---
    include_references: bool = False
    """是否在响应中包含引用信息"""


# ==================== 存储抽象基类 ====================
# 【什么是抽象基类？】
# 抽象基类定义了所有存储后端必须实现的接口。
# 就像 USB 接口标准：不管你是 U 盘、移动硬盘还是键盘，
# 只要符合 USB 标准就能连接电脑。
# 同样，不管你是 JSON 文件、PostgreSQL 还是 Neo4j，
# 只要实现了这些接口就能被 LightRAG 使用。


@dataclass
class StorageNameSpace(ABC):
    """存储命名空间基类 —— 所有存储后端的公共父类

    【作用】
    定义了所有存储后端共有的属性和方法：
    - namespace: 命名空间（区分不同类型的存储）
    - workspace: 工作区（用于数据隔离）
    - global_config: 全局配置
    - initialize(): 初始化存储
    - finalize(): 关闭存储
    - index_done_callback(): 索引完成后的回调
    - drop(): 删除所有数据
    """

    namespace: str              # 命名空间（如 "kv_store"、"vector_store"）
    workspace: str              # 工作区名称（用于数据隔离）
    global_config: dict[str, Any]  # 全局配置字典

    async def initialize(self):
        """初始化存储（子类可重写）"""
        pass

    async def finalize(self):
        """关闭存储（子类可重写）"""
        pass

    @abstractmethod
    async def index_done_callback(self) -> None:
        """索引完成后的回调（子类必须实现）

        在一批文档处理完成后调用，用于：
        - 将缓存的数据写入磁盘
        - 提交数据库事务
        """

    async def drop_pending_index_ops(self) -> None:
        """丢弃未刷新的缓存索引操作

        当批次因内部错误中止时调用，清除缓存中的未完成记录。
        这些记录属于失败的文档，下次会重新处理。
        """
        return None

    @abstractmethod
    async def drop(self) -> dict[str, str]:
        """删除所有数据并清理资源（子类必须实现）

        返回:
            dict: {"status": "success"/"error", "message": "描述信息"}
        """


# ==================== 向量存储抽象基类 ====================


@dataclass
class BaseVectorStorage(StorageNameSpace, ABC):
    """向量存储抽象基类 —— 所有向量数据库的公共接口

    【什么是向量存储？】
    向量存储将文本转换为数字向量（嵌入），
    然后可以通过计算向量之间的距离来找到相似的文本。
    这是 RAG 系统的核心组件之一。

    【子类示例】
    - NanoVectorDBStorage: 轻量级本地向量库
    - MilvusVectorDBStorage: Milvus 分布式向量数据库
    - PGVectorStorage: PostgreSQL + pgvector 扩展
    """

    embedding_func: EmbeddingFunc  # 嵌入函数（将文本转为向量）
    cosine_better_than_threshold: float = field(default=0.2)  # 余弦相似度阈值
    meta_fields: set[str] = field(default_factory=set)  # 元数据字段集合

    def _validate_embedding_func(self):
        """验证嵌入函数是否已提供

        所有向量存储实现的 __post_init__ 中应调用此方法。
        """
        if self.embedding_func is None:
            raise ValueError(
                "embedding_func is required for vector storage. "
                "Please provide a valid EmbeddingFunc instance."
            )

    def _generate_collection_suffix(self) -> str | None:
        """Generates collection/table suffix from embedding_func.

        Return suffix if model_name exists in embedding_func, otherwise return None.
        Note: embedding_func is guaranteed to exist (validated in __post_init__).

        Returns:
            str | None: Suffix string e.g. "text_embedding_3_large_3072d", or None if model_name not available
        """
        import re

        # Check if model_name exists (model_name is optional in EmbeddingFunc)
        model_name = getattr(self.embedding_func, "model_name", None)
        if not isinstance(model_name, str):
            return None

        model_name = model_name.strip()
        if not model_name:
            return None

        # embedding_dim is required in EmbeddingFunc
        embedding_dim = self.embedding_func.embedding_dim

        # Generate suffix: clean model name and append dimension
        safe_model_name = re.sub(r"[^a-zA-Z0-9_]", "_", model_name.lower())
        return f"{safe_model_name}_{embedding_dim}d"

    @abstractmethod
    async def query(
        self, query: str, top_k: int, query_embedding: list[float] = None
    ) -> list[dict[str, Any]]:
        """Query the vector storage and retrieve top_k results.

        Args:
            query: The query string to search for
            top_k: Number of top results to return
            query_embedding: Optional pre-computed embedding for the query.
                           If provided, skips embedding computation for better performance.
        """

    @abstractmethod
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Insert or update vectors in the storage.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note:
            Backends that buffer writes in process memory (e.g.
            OpenSearchVectorDBStorage as of #3043) keep the buffer
            process-local. In a multi-worker deployment (e.g.
            lightrag-gunicorn) other workers will not observe these writes
            until the writing worker has called index_done_callback().
            Callers that depend on cross-worker read-after-write visibility
            must explicitly await index_done_callback() before relying on
            reads from another worker.
        """

    @abstractmethod
    async def delete_entity(self, entity_name: str) -> None:
        """Delete a single entity by its name.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.
        """

    @abstractmethod
    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete relations for a given entity.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- backends may prune their
        in-process buffer in addition to issuing a server-side delete,
        so cross-worker visibility still follows the index_done_callback
        contract.
        """

    @abstractmethod
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get vector data by its ID

        Args:
            id: The unique identifier of the vector

        Returns:
            The vector data if found, or None if not found
        """
        pass

    @abstractmethod
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector data by their IDs

        Args:
            ids: List of unique identifiers

        Returns:
            List of vector data objects that were found
        """
        pass

    @abstractmethod
    async def delete(self, ids: list[str]):
        """Delete vectors with specified IDs

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.

        Args:
            ids: List of vector IDs to be deleted
        """

    @abstractmethod
    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vectors by their IDs, returning only ID and vector data for efficiency

        Args:
            ids: List of unique identifiers

        Returns:
            Dictionary mapping IDs to their vector embeddings
            Format: {id: [vector_values], ...}
        """
        pass


@dataclass
class BaseKVStorage(StorageNameSpace, ABC):
    embedding_func: EmbeddingFunc

    @abstractmethod
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get value by id"""

    @abstractmethod
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get values by ids"""

    @abstractmethod
    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Return un-exist keys"""

    @abstractmethod
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Upsert data

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. update flags to notify other processes that data persistence is needed

        Multi-worker note:
            Backends that buffer writes in process memory (e.g.
            OpenSearchKVStorage as of the KV-batching change derived from
            #2822) keep the buffer process-local. In a multi-worker
            deployment (e.g. lightrag-gunicorn) other workers will not
            observe these writes until the writing worker has called
            index_done_callback(). Callers that depend on cross-worker
            read-after-write visibility must explicitly await
            index_done_callback() before relying on reads from another
            worker.
        """

    @abstractmethod
    async def delete(self, ids: list[str]) -> None:
        """Delete specific records from storage by their IDs

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. update flags to notify other processes that data persistence is needed

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.

        Args:
            ids (list[str]): List of document IDs to be deleted from storage

        Returns:
            None
        """

    @abstractmethod
    async def is_empty(self) -> bool:
        """Check if the storage is empty

        Returns:
            bool: True if storage contains no data, False otherwise
        """


@dataclass
class BaseGraphStorage(StorageNameSpace, ABC):
    """All operations related to edges in graph should be undirected."""

    embedding_func: EmbeddingFunc

    @abstractmethod
    async def has_node(self, node_id: str) -> bool:
        """Check if a node exists in the graph.

        Args:
            node_id: The ID of the node to check

        Returns:
            True if the node exists, False otherwise
        """

    @abstractmethod
    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """Check if an edge exists between two nodes.

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node

        Returns:
            True if the edge exists, False otherwise
        """

    @abstractmethod
    async def node_degree(self, node_id: str) -> int:
        """Get the degree (number of connected edges) of a node.

        Args:
            node_id: The ID of the node

        Returns:
            The number of edges connected to the node
        """

    @abstractmethod
    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """Get the total degree of an edge (sum of degrees of its source and target nodes).

        Args:
            src_id: The ID of the source node
            tgt_id: The ID of the target node

        Returns:
            The sum of the degrees of the source and target nodes
        """

    @abstractmethod
    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """Get node by its ID, returning only node properties.

        Args:
            node_id: The ID of the node to retrieve

        Returns:
            A dictionary of node properties if found, None otherwise
        """

    @abstractmethod
    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """Get edge properties between two nodes.

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node

        Returns:
            A dictionary of edge properties if found, None otherwise
        """

    @abstractmethod
    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """Get all edges connected to a node.

        Args:
            source_node_id: The ID of the node to get edges for

        Returns:
            A list of (source_id, target_id) tuples representing edges,
            or None if the node doesn't exist
        """

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """Get nodes as a batch using UNWIND

        Default implementation fetches nodes one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for node_id in node_ids:
            node = await self.get_node(node_id)
            if node is not None:
                result[node_id] = node
        return result

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        """Node degrees as a batch using UNWIND

        Default implementation fetches node degrees one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for node_id in node_ids:
            degree = await self.node_degree(node_id)
            result[node_id] = degree
        return result

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """Edge degrees as a batch using UNWIND also uses node_degrees_batch

        Default implementation calculates edge degrees one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for src_id, tgt_id in edge_pairs:
            degree = await self.edge_degree(src_id, tgt_id)
            result[(src_id, tgt_id)] = degree
        return result

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        """Get edges as a batch using UNWIND

        Default implementation fetches edges one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for pair in pairs:
            src_id = pair["src"]
            tgt_id = pair["tgt"]
            edge = await self.get_edge(src_id, tgt_id)
            if edge is not None:
                result[(src_id, tgt_id)] = edge
        return result

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        """Get nodes edges as a batch using UNWIND

        Default implementation fetches node edges one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for node_id in node_ids:
            edges = await self.get_node_edges(node_id)
            result[node_id] = edges if edges is not None else []
        return result

    @abstractmethod
    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """Insert a new node or update an existing node in the graph.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            node_id: The ID of the node to insert or update
            node_data: A dictionary of node properties
        """

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """Insert or update multiple nodes in a single batch call.

        Default implementation falls back to calling upsert_node() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            nodes: List of (node_id, node_data) tuples.
        """
        for node_id, node_data in nodes:
            await self.upsert_node(node_id, node_data=node_data)

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """Check existence of multiple nodes in a single batch call.

        Default implementation falls back to calling has_node() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            node_ids: List of node IDs to check.

        Returns:
            Set of node_ids that exist in the graph.
        """
        existing: set[str] = set()
        for node_id in node_ids:
            if await self.has_node(node_id):
                existing.add(node_id)
        return existing

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Insert or update multiple edges in a single batch call.

        Default implementation falls back to calling upsert_edge() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            edges: List of (source_node_id, target_node_id, edge_data) tuples.
        """
        for source_node_id, target_node_id, edge_data in edges:
            await self.upsert_edge(source_node_id, target_node_id, edge_data=edge_data)

    @abstractmethod
    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """Insert a new edge or update an existing edge in the graph.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node
            edge_data: A dictionary of edge properties
        """

    @abstractmethod
    async def delete_node(self, node_id: str) -> None:
        """Delete a node from the graph.

        Importance notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            node_id: The ID of the node to delete
        """

    @abstractmethod
    async def remove_nodes(self, nodes: list[str]):
        """Delete multiple nodes

        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            nodes: List of node IDs to be deleted
        """

    @abstractmethod
    async def remove_edges(self, edges: list[tuple[str, str]]):
        """Delete multiple edges

        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            edges: List of edges to be deleted, each edge is a (source, target) tuple
        """

    @abstractmethod
    async def get_all_labels(self) -> list[str]:
        """Get all labels(entity names) in the graph.
        Do not use this method for large graph, use get_popular_labels or search_labels instead.

        Returns:
            A list of all node labels in the graph, sorted alphabetically
        """

    @abstractmethod
    async def get_knowledge_graph(
        self, node_label: str, max_depth: int = 3, max_nodes: int = 1000
    ) -> KnowledgeGraph:
        """
        Retrieve a connected subgraph of nodes where the label includes the specified `node_label`.

        Args:
            node_label: Label(entity name) of the starting node，* means all nodes
            max_depth: Maximum depth of the subgraph, Defaults to 3
            max_nodes: Maxiumu nodes to return, Defaults to 1000（BFS if possible)

        Returns:
            KnowledgeGraph object containing nodes and edges, with an is_truncated flag
            indicating whether the graph was truncated due to max_nodes limit
        """

    @abstractmethod
    async def get_all_nodes(self) -> list[dict]:
        """Get all nodes in the graph.

        Returns:
            A list of all nodes, where each node is a dictionary of its properties
            (Edge is bidirectional for some storage implementation; deduplication must be handled by the caller)
        """

    @abstractmethod
    async def get_all_edges(self) -> list[dict]:
        """Get all edges in the graph.

        Returns:
            A list of all edges, where each edge is a dictionary of its properties
        """

    @abstractmethod
    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """Get popular labels(entity names) by node degree (most connected entities)

        Args:
            limit: Maximum number of labels to return

        Returns:
            List of labels sorted by degree (highest first)
        """

    @abstractmethod
    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """Search labels(entity names) with fuzzy matching

        Args:
            query: Search query string
            limit: Maximum number of results to return

        Returns:
            List of matching labels sorted by relevance
        """


class DocStatus(str, Enum):
    """Document processing status.
    Pipeline order: PENDING -> PARSING -> ANALYZING (optional) -> PROCESSING -> PROCESSED | FAILED.
    PREPROCESSED is deprecated, kept for backward compatibility.
    """

    PENDING = "pending"
    PARSING = "parsing"  # Phase 1: content extraction (parse_native/mineru/docling)
    ANALYZING = "analyzing"  # Phase 2: multimodal analysis (VLM)
    PROCESSING = "processing"  # Phase 3: entity/relation extraction
    PREPROCESSED = "preprocessed"  # Deprecated: use ANALYZING in new pipeline
    PROCESSED = "processed"
    FAILED = "failed"


@dataclass
class DocProcessingStatus:
    """Document processing status data structure"""

    content_summary: str
    """First 100 chars of document content, used for preview"""
    content_length: int
    """Total length of document"""
    file_path: str
    """Canonical basename of the document.

    Always a hint-stripped basename (e.g. ``abc.docx``) or the literal
    ``"unknown_source"`` sentinel; never carries directory components or
    parser ``[hint]`` segments. UI display, filename-based dedup, and
    citation paths all share this value.
    """
    status: DocStatus
    """Current processing status"""
    created_at: str
    """ISO format timestamp when document was created"""
    updated_at: str
    """ISO format timestamp when document was last updated"""
    track_id: str | None = None
    """Tracking ID for monitoring progress"""
    chunks_count: int | None = None
    """Number of chunks after splitting, used for processing"""
    chunks_list: list[str] | None = field(default_factory=list)
    """List of chunk IDs associated with this document, used for deletion"""
    error_msg: str | None = None
    """Error message if failed"""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Additional metadata"""
    multimodal_processed: bool | None = field(default=None, repr=False)
    content_hash: str | None = None
    """MD5 hash of the underlying document content (raw text or source file).

    Used together with file_path basename for duplicate detection. Empty for
    pending_parse records whose content has not been extracted yet.
    """
    """Internal field: indicates if multimodal processing is complete. Not shown in repr() but accessible for debugging."""

    def __post_init__(self):
        """
        Handle status conversion based on multimodal_processed field.

        Business rules:
        - If multimodal_processed is False and status is PROCESSED,
          then change status to PREPROCESSED
        - The multimodal_processed field is kept (with repr=False) for internal use and debugging
        """
        # Apply status conversion logic
        if self.multimodal_processed is not None:
            if (
                self.multimodal_processed is False
                and self.status == DocStatus.PROCESSED
            ):
                self.status = DocStatus.PREPROCESSED


@dataclass
class DocStatusStorage(BaseKVStorage, ABC):
    """Base class for document status storage"""

    @staticmethod
    def resolve_status_filter_values(
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
    ) -> set[str] | None:
        """Normalize single- and multi-status filters into comparable values.

        `status_filters` takes precedence over `status_filter`. Empty multi-status
        filters are treated as no filter for backward-compatible request handling.
        """
        if status_filters:
            return {status.value for status in status_filters}
        if status_filter is not None:
            return {status_filter.value}
        return None

    @abstractmethod
    async def get_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status"""

    @abstractmethod
    async def get_docs_by_status(
        self, status: DocStatus
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents with a specific status"""

    @abstractmethod
    async def get_docs_by_statuses(
        self, statuses: list[DocStatus]
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents matching any of the given statuses"""

    @abstractmethod
    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents with a specific track_id"""

    @abstractmethod
    async def get_docs_paginated(
        self,
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
        page: int = 1,
        page_size: int = 50,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> tuple[list[tuple[str, DocProcessingStatus]], int]:
        """Get documents with pagination support

        Args:
            status_filter: Legacy single-status filter, ignored when status_filters is set
            status_filters: Filter by multiple document statuses, None for all statuses
            page: Page number (1-based)
            page_size: Number of documents per page (10-200)
            sort_field: Field to sort by ('created_at', 'updated_at', 'id')
            sort_direction: Sort direction ('asc' or 'desc')

        Returns:
            Tuple of (list of (doc_id, DocProcessingStatus) tuples, total_count)
        """

    @abstractmethod
    async def get_all_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status for all documents

        Returns:
            Dictionary mapping status names to counts
        """

    @abstractmethod
    async def get_doc_by_file_path(self, file_path: str) -> dict[str, Any] | None:
        """Get document by file path

        Args:
            file_path: The file path to search for

        Returns:
            dict[str, Any] | None: Document data if found, None otherwise
            Returns the same format as get_by_ids method
        """

    @abstractmethod
    async def get_doc_by_file_basename(
        self, basename: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Get document by canonical file basename.

        Used for filename-based deduplication. Callers must pass the canonical
        basename; storage implementations only compare against the canonical
        ``file_path`` persisted by the business layer.

        Args:
            basename: The filename basename to search for (e.g. "report.pdf").

        Returns:
            (doc_id, doc_data) when a matching record exists, otherwise None.
        """

    @abstractmethod
    async def get_doc_by_content_hash(
        self, content_hash: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Get document by content_hash field.

        Used for content-hash deduplication of full documents.

        Args:
            content_hash: The content hash value to search for.

        Returns:
            (doc_id, doc_data) when a matching record exists, otherwise None.
        """


class StoragesStatus(str, Enum):
    """Storages status"""

    NOT_CREATED = "not_created"
    CREATED = "created"
    INITIALIZED = "initialized"
    FINALIZED = "finalized"


@dataclass
class DeletionResult:
    """Represents the result of a deletion operation."""

    status: Literal["success", "not_found", "not_allowed", "fail"]
    doc_id: str
    message: str
    status_code: int = 200
    file_path: str | None = None


# Unified Query Result Data Structures for Reference List Support


@dataclass
class QueryResult:
    """
    Unified query result data structure for all query modes.

    Attributes:
        content: Text content for non-streaming responses
        response_iterator: Streaming response iterator for streaming responses
        raw_data: Complete structured data including references and metadata
        is_streaming: Whether this is a streaming result
    """

    content: Optional[str] = None
    response_iterator: Optional[AsyncIterator[str]] = None
    raw_data: Optional[Dict[str, Any]] = None
    is_streaming: bool = False

    @property
    def reference_list(self) -> List[Dict[str, str]]:
        """
        Convenient property to extract reference list from raw_data.

        Returns:
            List[Dict[str, str]]: Reference list in format:
            [{"reference_id": "1", "file_path": "/path/to/file.pdf"}, ...]
        """
        if self.raw_data:
            return self.raw_data.get("data", {}).get("references", [])
        return []

    @property
    def metadata(self) -> Dict[str, Any]:
        """
        Convenient property to extract metadata from raw_data.

        Returns:
            Dict[str, Any]: Query metadata including query_mode, keywords, etc.
        """
        if self.raw_data:
            return self.raw_data.get("metadata", {})
        return {}


@dataclass
class QueryContextResult:
    """
    Unified query context result data structure.

    Attributes:
        context: LLM context string
        raw_data: Complete structured data including reference_list
    """

    context: str
    raw_data: Dict[str, Any]

    @property
    def reference_list(self) -> List[Dict[str, str]]:
        """Convenient property to extract reference list from raw_data."""
        return self.raw_data.get("data", {}).get("references", [])
